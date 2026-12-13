// @gelatin/engine/gltf — Zero-dependency, browser-safe glTF 2.0 / GLB binary importer & exporter.
// Supports full accessor types/strides/sparse overrides, morph targets, PBR + KHR extensions,
// embedded textures, EXT_mesh_gpu_instancing scatter layers, skins, and animation clips.

import {
  mat4,
  eulerToQuat,
  computeBounds,
  stablePickId,
  sourceTag,
  packCompactScatter,
  COMPACT_SCATTER_BYTES,
} from '../core/index.mjs';
import {
  computeNormals,
  computeSurfaceDerivatives,
  computeTriplanarUVs,
} from '../geom/derivatives.mjs';
import {
  decodeMeshoptVertexBuffer,
  decodeMeshoptIndexBuffer,
  decodeMeshoptIndexSequence,
  applyMeshoptFilter,
  encodeMeshoptVertexBuffer,
  encodeMeshoptIndexBuffer,
  encodeMeshoptIndexSequence,
} from './meshopt.mjs';
import {
  KTX2_MAGIC,
  KTX2_SUPERCOMPRESSION,
  KTX2_DF_MODEL,
  KTX2_DF_TRANSFER,
  KTX2_VK_FORMATS,
  isKTX2,
  parseKTX2Sync,
  parseKTX2,
  encodeKTX2RGBA8,
} from './ktx2.mjs';

export {
  decodeMeshoptVertexBuffer,
  decodeMeshoptIndexBuffer,
  decodeMeshoptIndexSequence,
  applyMeshoptFilter,
  encodeMeshoptVertexBuffer,
  encodeMeshoptIndexBuffer,
  encodeMeshoptIndexSequence,
  KTX2_MAGIC,
  KTX2_SUPERCOMPRESSION,
  KTX2_DF_MODEL,
  KTX2_DF_TRANSFER,
  KTX2_VK_FORMATS,
  isKTX2,
  parseKTX2Sync,
  parseKTX2,
  encodeKTX2RGBA8,
};

export const SUPPORTED_EXTENSIONS = Object.freeze([
  'KHR_mesh_quantization',
  'EXT_meshopt_compression',
  'KHR_texture_basisu',
  'EXT_texture_webp',
  'EXT_texture_avif',
  'KHR_materials_transmission',
  'KHR_materials_ior',
  'KHR_materials_clearcoat',
  'KHR_materials_volume',
  'KHR_materials_emissive_strength',
  'KHR_materials_unlit',
  'KHR_materials_anisotropy',
  'KHR_materials_dispersion',
  'KHR_materials_pbrSpecularGlossiness',
  'KHR_lights_punctual',
  'EXT_mesh_gpu_instancing',
  'KHR_texture_transform',
]);

const SUPPORTED_EXT_SET = new Set(SUPPORTED_EXTENSIONS);

// ============================================================================
// glTF 2.0 / GLB Constants
// ============================================================================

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

export const COMPONENT_BYTE_SIZES = Object.freeze({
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

const TARGET_ARRAY_BUFFER = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER = 34963;

const IS_LITTLE_ENDIAN = (() => {
  const b = new ArrayBuffer(2);
  new DataView(b).setInt16(0, 0x0102, true);
  return new Uint8Array(b)[0] === 0x02;
})();

const textDecoder = new TextDecoder('utf-8');
const textEncoder = new TextEncoder();

// ============================================================================
// Math, Color, Base64 & Runtime Helpers
// ============================================================================

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

function toUint8View(input) {
  if (input instanceof Uint8Array && input.constructor === Uint8Array) return input;
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  throw new TypeError('Expected ArrayBuffer or ArrayBufferView');
}

function decodeBase64(b64) {
  const clean = b64.replace(/\s+/g, '');
  if (typeof atob === 'function') {
    const bin = atob(clean);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const lookup = new Int16Array(128).fill(-1);
  for (let i = 0; i < 64; i++) lookup[alphabet.charCodeAt(i)] = i;
  let pad = 0;
  if (clean.endsWith('==')) pad = 2;
  else if (clean.endsWith('=')) pad = 1;
  const outLen = ((clean.length * 3) >> 2) - pad;
  const out = new Uint8Array(outLen);
  let p = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const a = lookup[clean.charCodeAt(i)] & 63;
    const b = lookup[clean.charCodeAt(i + 1)] & 63;
    const c = i + 2 < clean.length && clean[i + 2] !== '=' ? (lookup[clean.charCodeAt(i + 2)] & 63) : 0;
    const d = i + 3 < clean.length && clean[i + 3] !== '=' ? (lookup[clean.charCodeAt(i + 3)] & 63) : 0;
    const triple = (a << 18) | (b << 12) | (c << 6) | d;
    if (p < outLen) out[p++] = (triple >> 16) & 0xff;
    if (p < outLen) out[p++] = (triple >> 8) & 0xff;
    if (p < outLen) out[p++] = triple & 0xff;
  }
  return out;
}

function decodeDataUri(uri) {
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

function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function parseLinearRGB(input, fallback = [1, 1, 1], allowHdr = false) {
  if (input === undefined || input === null) return [fallback[0], fallback[1], fallback[2]];
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    let r = Number.isFinite(input[0]) ? Number(input[0]) : fallback[0];
    let g = Number.isFinite(input[1]) ? Number(input[1]) : fallback[1];
    let b = Number.isFinite(input[2]) ? Number(input[2]) : fallback[2];
    if (!allowHdr && (r > 1.01 || g > 1.01 || b > 1.01)) {
      r = srgbToLinear(clamp01(r / 255));
      g = srgbToLinear(clamp01(g / 255));
      b = srgbToLinear(clamp01(b / 255));
    }
    return [r, g, b];
  }
  if (typeof input === 'number') {
    return [
      srgbToLinear(((input >> 16) & 255) / 255),
      srgbToLinear(((input >> 8) & 255) / 255),
      srgbToLinear((input & 255) / 255),
    ];
  }
  if (typeof input === 'string') {
    const hex = input.trim().replace(/^#/, '');
    if (hex.length === 3) {
      return [
        srgbToLinear(parseInt(hex[0] + hex[0], 16) / 255),
        srgbToLinear(parseInt(hex[1] + hex[1], 16) / 255),
        srgbToLinear(parseInt(hex[2] + hex[2], 16) / 255),
      ];
    }
    if (hex.length >= 6) {
      return [
        srgbToLinear(parseInt(hex.slice(0, 2), 16) / 255),
        srgbToLinear(parseInt(hex.slice(2, 4), 16) / 255),
        srgbToLinear(parseInt(hex.slice(4, 6), 16) / 255),
      ];
    }
  }
  if (typeof input === 'object' && 'r' in input) {
    return [input.r ?? fallback[0], input.g ?? fallback[1], input.b ?? fallback[2]];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

// Column-major 4x4 matrix inversion (returns Float32Array(16), identity if singular)
function invertMat4(m) {
  const out = new Float32Array(16);
  const a00 = m[0],  a01 = m[1],  a02 = m[2],  a03 = m[3];
  const a10 = m[4],  a11 = m[5],  a12 = m[6],  a13 = m[7];
  const a20 = m[8],  a21 = m[9],  a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) {
    out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  }
  det = 1 / det;

  out[0]  = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1]  = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2]  = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3]  = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4]  = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5]  = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6]  = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7]  = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8]  = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9]  = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

// Shortest-arc unit quaternion rotating glTF default light forward [0, 0, -1] to desired unit direction
function quatFromNegZToDir(dir) {
  const len = Math.hypot(dir[0], dir[1], dir[2]);
  if (len < 1e-8) return [0, 0, 0, 1];
  const dx = dir[0] / len;
  const dy = dir[1] / len;
  const dz = dir[2] / len;
  const dot = -dz; // dot([0,0,-1], [dx,dy,dz])
  if (dot >= 1 - 1e-6) return [0, 0, 0, 1];
  if (dot <= -1 + 1e-6) return [0, 1, 0, 0];
  // cross([0,0,-1], [dx,dy,dz]) = [dy, -dx, 0]
  return normalizeQuat([dy, -dx, 0, 1 + dot]);
}

// Zero-dependency synchronous PNG encoder (stored DEFLATE blocks) for embedding inline rgba/bitmap textures in exportGLB
const PNG_CRC_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    tbl[n] = c >>> 0;
  }
  return tbl;
})();

function pngCrc32(bytes, start, len) {
  let c = 0xffffffff;
  for (let i = start; i < start + len; i++) {
    c = PNG_CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function encodePNGRGBA8(width, height, rgba) {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const src = toUint8View(rgba);
  const rowStride = w * 4;
  const rawLen = h * (rowStride + 1);
  const raw = new Uint8Array(rawLen);
  for (let y = 0; y < h; y++) {
    const dstOff = y * (rowStride + 1);
    raw[dstOff] = 0; // filter None
    const srcOff = y * rowStride;
    if (srcOff + rowStride <= src.byteLength) {
      raw.set(src.subarray(srcOff, srcOff + rowStride), dstOff + 1);
    }
  }

  // Adler-32 checksum over raw scanlines
  let s1 = 1;
  let s2 = 0;
  for (let i = 0; i < rawLen; i++) {
    s1 = (s1 + raw[i]) % 65521;
    s2 = (s2 + s1) % 65521;
  }
  const adler = ((s2 << 16) | s1) >>> 0;

  // Uncompressed zlib stream: 2-byte header + N stored deflate blocks (max 65535 bytes each) + 4-byte Adler32
  const maxBlock = 65535;
  const blockCount = Math.max(1, Math.ceil(rawLen / maxBlock));
  const zlibLen = 2 + rawLen + blockCount * 5 + 4;
  const zlibBuf = new Uint8Array(zlibLen);
  zlibBuf[0] = 0x78;
  zlibBuf[1] = 0x01;
  let zp = 2;
  let rp = 0;
  for (let b = 0; b < blockCount; b++) {
    const blen = Math.min(maxBlock, rawLen - rp);
    const isFinal = b === blockCount - 1 ? 1 : 0;
    zlibBuf[zp++] = isFinal;
    zlibBuf[zp++] = blen & 0xff;
    zlibBuf[zp++] = (blen >>> 8) & 0xff;
    const nlen = (~blen) & 0xffff;
    zlibBuf[zp++] = nlen & 0xff;
    zlibBuf[zp++] = (nlen >>> 8) & 0xff;
    if (blen > 0) {
      zlibBuf.set(raw.subarray(rp, rp + blen), zp);
      zp += blen;
      rp += blen;
    }
  }
  zlibBuf[zp++] = (adler >>> 24) & 0xff;
  zlibBuf[zp++] = (adler >>> 16) & 0xff;
  zlibBuf[zp++] = (adler >>> 8) & 0xff;
  zlibBuf[zp++] = adler & 0xff;

  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, w, false);
  idv.setUint32(4, h, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;

  const makeChunk = (typeStr, data) => {
    const chunk = new Uint8Array(12 + data.byteLength);
    const cdv = new DataView(chunk.buffer);
    cdv.setUint32(0, data.byteLength, false);
    for (let i = 0; i < 4; i++) chunk[4 + i] = typeStr.charCodeAt(i);
    chunk.set(data, 8);
    cdv.setUint32(8 + data.byteLength, pngCrc32(chunk, 4, 4 + data.byteLength), false);
    return chunk;
  };

  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const cIHDR = makeChunk('IHDR', ihdr);
  const cIDAT = makeChunk('IDAT', zlibBuf);
  const cIEND = makeChunk('IEND', new Uint8Array(0));
  const pngOut = new Uint8Array(sig.length + cIHDR.length + cIDAT.length + cIEND.length);
  let p = 0;
  pngOut.set(sig, p); p += sig.length;
  pngOut.set(cIHDR, p); p += cIHDR.length;
  pngOut.set(cIDAT, p); p += cIDAT.length;
  pngOut.set(cIEND, p);
  return pngOut;
}

function isDrawableImage(v) {
  if (!v || typeof v !== 'object') return false;
  return (
    (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap) ||
    (typeof HTMLImageElement !== 'undefined' && v instanceof HTMLImageElement) ||
    (typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) ||
    (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas)
  );
}

function extractDrawableToPNG(drawable) {
  const w = Math.max(1, (drawable.width || drawable.naturalWidth || 0) | 0);
  const h = Math.max(1, (drawable.height || drawable.naturalHeight || 0) | 0);
  if (!w || !h) return null;
  let canvas = null;
  if (typeof OffscreenCanvas !== 'undefined') {
    canvas = new OffscreenCanvas(w, h);
  } else if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
  }
  if (!canvas) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(drawable, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  return encodePNGRGBA8(w, h, imgData.data);
}

function detectImageMimeType(bytes, uri, fallback = 'application/octet-stream') {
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

// Local track sampler so imported GltfAsset animation clips implement AnimationClip.sampleTrack() with zero coupling to /anim
const TRACK_PATH_CODE = Object.freeze({ translation: 0, rotation: 1, scale: 2, weights: 3 });
const TRACK_INTERP_CODE = Object.freeze({ LINEAR: 0, STEP: 1, CUBICSPLINE: 2 });

function sampleGltfTrack(track, time, out = null, outOff = 0) {
  const times = track.times;
  const values = track.values;
  const stride = track.stride;
  const n = times.length;
  const dst = out ?? new Float32Array(stride);
  if (n === 0 || stride === 0) return dst;
  const isRot = track._pathCode === 1;
  const interp = track._interpCode;

  const normQ = () => {
    const len = Math.hypot(dst[outOff], dst[outOff + 1], dst[outOff + 2], dst[outOff + 3]);
    if (len > 1e-8) {
      const inv = 1 / len;
      dst[outOff] *= inv; dst[outOff + 1] *= inv; dst[outOff + 2] *= inv; dst[outOff + 3] *= inv;
    } else {
      dst[outOff] = 0; dst[outOff + 1] = 0; dst[outOff + 2] = 0; dst[outOff + 3] = 1;
    }
  };

  if (n === 1 || time <= times[0]) {
    const off = interp === 2 ? stride : 0;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[off + k];
    if (isRot) normQ();
    return dst;
  }
  const last = n - 1;
  if (time >= times[last]) {
    const off = interp === 2 ? (last * 3 + 1) * stride : last * stride;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[off + k];
    if (isRot) normQ();
    return dst;
  }
  let lo = 0, hi = last;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= time) lo = mid; else hi = mid;
  }
  const i0 = lo, i1 = lo + 1, dt = times[i1] - times[i0];
  if (interp === 1 || dt <= 1e-12) {
    const off = interp === 2 ? (i0 * 3 + 1) * stride : i0 * stride;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[off + k];
    if (isRot) normQ();
    return dst;
  }
  const s = (time - times[i0]) / dt;
  if (interp === 0) {
    const o0 = i0 * stride, o1 = i1 * stride;
    if (isRot) {
      let ax = values[o0], ay = values[o0 + 1], az = values[o0 + 2], aw = values[o0 + 3];
      let bx = values[o1], by = values[o1 + 1], bz = values[o1 + 2], bw = values[o1 + 3];
      let dot = ax * bx + ay * by + az * bz + aw * bw;
      if (dot < 0) { dot = -dot; bx = -bx; by = -by; bz = -bz; bw = -bw; }
      if (dot > 0.9995) {
        dst[outOff] = ax + (bx - ax) * s; dst[outOff + 1] = ay + (by - ay) * s;
        dst[outOff + 2] = az + (bz - az) * s; dst[outOff + 3] = aw + (bw - aw) * s;
      } else {
        const theta = Math.acos(Math.min(1, dot));
        const sinT = Math.sin(theta) || 1;
        const s0 = Math.sin((1 - s) * theta) / sinT, s1 = Math.sin(s * theta) / sinT;
        dst[outOff] = s0 * ax + s1 * bx; dst[outOff + 1] = s0 * ay + s1 * by;
        dst[outOff + 2] = s0 * az + s1 * bz; dst[outOff + 3] = s0 * aw + s1 * bw;
      }
      normQ();
    } else {
      for (let k = 0; k < stride; k++) dst[outOff + k] = values[o0 + k] + (values[o1 + k] - values[o0 + k]) * s;
    }
    return dst;
  }
  const s2 = s * s, s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1, h10 = (s3 - 2 * s2 + s) * dt, h01 = -2 * s3 + 3 * s2, h11 = (s3 - s2) * dt;
  const v0Off = (i0 * 3 + 1) * stride, b0Off = (i0 * 3 + 2) * stride;
  const a1Off = (i1 * 3 + 0) * stride, v1Off = (i1 * 3 + 1) * stride;
  for (let k = 0; k < stride; k++) {
    dst[outOff + k] = h00 * values[v0Off + k] + h10 * values[b0Off + k] + h01 * values[v1Off + k] + h11 * values[a1Off + k];
  }
  if (isRot) normQ();
  return dst;
}

// Attach non-enumerable live aliases to imported materials so `albedo` is the single canonical
// enumerable color property copied by `{ ...m }` in renderer.mjs (GLTF-19), while reading/writing
// `baseColor`, `color`, `baseColorFactor`, or `*Factor` always stays synchronized live.
function attachLiveMaterialAliases(mat) {
  Object.defineProperties(mat, {
    baseColor: {
      enumerable: false,
      configurable: true,
      get() { return this.albedo; },
      set(v) { this.albedo = v; },
    },
    color: {
      enumerable: false,
      configurable: true,
      get() { return this.albedo; },
      set(v) { this.albedo = v; },
    },
    baseColorFactor: {
      enumerable: false,
      configurable: true,
      get() {
        const rgb = parseLinearRGB(this.albedo, [1, 1, 1]);
        return [rgb[0], rgb[1], rgb[2], this.opacity ?? 1];
      },
      set(v) {
        if (v && v.length >= 3) {
          this.albedo = [v[0], v[1], v[2]];
          if (v.length >= 4) this.opacity = v[3];
        }
      },
    },
    metallicFactor: {
      enumerable: false,
      configurable: true,
      get() { return this.metallic; },
      set(v) { this.metallic = v; },
    },
    roughnessFactor: {
      enumerable: false,
      configurable: true,
      get() { return this.roughness; },
      set(v) { this.roughness = v; },
    },
    emissiveFactor: {
      enumerable: false,
      configurable: true,
      get() { return this.emissive; },
      set(v) { this.emissive = v; },
    },
    transmissionFactor: {
      enumerable: false,
      configurable: true,
      get() { return this.transmission; },
      set(v) { this.transmission = v; },
    },
    clearcoatFactor: {
      enumerable: false,
      configurable: true,
      get() { return this.clearcoat; },
      set(v) { this.clearcoat = v; },
    },
    clearcoatRoughnessFactor: {
      enumerable: false,
      configurable: true,
      get() { return this.clearcoatRoughness; },
      set(v) { this.clearcoatRoughness = v; },
    },
  });
  return mat;
}

function normalizeQuat(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len < 1e-10) return [0, 0, 0, 1];
  const inv = 1 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

// Convert unit quaternion [x,y,z,w] to YXZ Euler [rx,ry,rz] matching core/index.mjs eulerToQuat
function quatToEuler(q) {
  const [x, y, z, w] = normalizeQuat(q);
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;

  const r00 = 1 - (yy + zz);
  const r10 = xy + wz;
  const r20 = xz - wy;
  const r11 = 1 - (xx + zz);
  const r02 = xz + wy;
  const r12 = yz - wx;
  const r22 = 1 - (xx + yy);

  const sinX = Math.max(-1, Math.min(1, -r12));
  const rx = Math.asin(sinX);
  let ry, rz;
  if (Math.abs(sinX) < 0.999999) {
    ry = Math.atan2(r02, r22);
    rz = Math.atan2(r10, r11);
  } else {
    ry = Math.atan2(-r20, r00);
    rz = 0;
  }
  return [rx, ry, rz];
}

// Decompose column-major 4x4 affine matrix into { translation, rotation (quat), scale }
function decomposeMatrix(m) {
  const tx = m[12], ty = m[13], tz = m[14];
  let sx = Math.hypot(m[0], m[1], m[2]);
  const sy = Math.hypot(m[4], m[5], m[6]);
  const sz = Math.hypot(m[8], m[9], m[10]);

  const det =
    m[0] * (m[5] * m[10] - m[6] * m[9]) -
    m[4] * (m[1] * m[10] - m[2] * m[9]) +
    m[8] * (m[1] * m[6] - m[2] * m[5]);
  if (det < 0) sx = -sx;

  const invSx = Math.abs(sx) > 1e-10 ? 1 / sx : 0;
  const invSy = Math.abs(sy) > 1e-10 ? 1 / sy : 0;
  const invSz = Math.abs(sz) > 1e-10 ? 1 / sz : 0;

  const r00 = m[0] * invSx, r10 = m[1] * invSx, r20 = m[2] * invSx;
  const r01 = m[4] * invSy, r11 = m[5] * invSy, r21 = m[6] * invSy;
  const r02 = m[8] * invSz, r12 = m[9] * invSz, r22 = m[10] * invSz;

  const trace = r00 + r11 + r22;
  let qx, qy, qz, qw;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (r21 - r12) * s;
    qy = (r02 - r20) * s;
    qz = (r10 - r01) * s;
  } else if (r00 > r11 && r00 > r22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r00 - r11 - r22));
    qw = (r21 - r12) / s;
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r11 - r00 - r22));
    qw = (r02 - r20) / s;
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
  } else {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r22 - r00 - r11));
    qw = (r10 - r01) / s;
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
  }

  return {
    translation: [tx, ty, tz],
    rotation: normalizeQuat([qx, qy, qz, qw]),
    scale: [sx, sy, sz],
  };
}

function isNearVec3(a, bx, by, bz, eps = 1e-6) {
  return Math.abs(a[0] - bx) <= eps && Math.abs(a[1] - by) <= eps && Math.abs(a[2] - bz) <= eps;
}

function isNearIdentityQuat(q, eps = 1e-6) {
  const sign = q[3] < 0 ? -1 : 1;
  return (
    Math.abs(q[0] * sign) <= eps &&
    Math.abs(q[1] * sign) <= eps &&
    Math.abs(q[2] * sign) <= eps &&
    Math.abs(q[3] * sign - 1) <= eps
  );
}

function isNearIdentityMatrix(m, eps = 1e-6) {
  for (let i = 0; i < 16; i++) {
    const expected = (i % 5 === 0) ? 1 : 0;
    if (Math.abs(m[i] - expected) > eps) return false;
  }
  return true;
}

function matricesClose(a, b, eps = 1e-4) {
  for (let i = 0; i < 16; i++) {
    if (Math.abs(a[i] - b[i]) > eps) return false;
  }
  return true;
}

function unpackCompactScatterBuffer(raw) {
  let buf, byteOffset = 0, byteLength = 0;
  if (raw instanceof ArrayBuffer) {
    buf = raw;
    byteLength = raw.byteLength;
  } else if (ArrayBuffer.isView(raw)) {
    buf = raw.buffer;
    byteOffset = raw.byteOffset;
    byteLength = raw.byteLength;
  } else {
    return [];
  }
  const count = Math.floor(byteLength / COMPACT_SCATTER_BYTES);
  const dv = new DataView(buf, byteOffset, count * COMPACT_SCATTER_BYTES);
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    const o = i * COMPACT_SCATTER_BYTES;
    const px = dv.getFloat32(o, true);
    const py = dv.getFloat32(o + 4, true);
    const pz = dv.getFloat32(o + 8, true);
    const sc = dv.getFloat32(o + 12, true);
    const qx = dv.getInt16(o + 16, true) / 32767;
    const qy = dv.getInt16(o + 18, true) / 32767;
    const qz = dv.getInt16(o + 20, true) / 32767;
    const qw = dv.getInt16(o + 22, true) / 32767;
    out[i] = {
      pos: [px, py, pz],
      scale: sc,
      quat: normalizeQuat([qx, qy, qz, qw]),
    };
  }
  return out;
}

// ============================================================================
// glTF 2.0 Accessor Reader (5120..5126, normalized, byteStride, sparse, MAT*)
// ============================================================================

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

function createAccessorReader(json, resolvedBuffers) {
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
    if (off + len > srcBuf.byteLength) {
      throw new Error(`EXT_meshopt_compression bufferView[${bvIndex}] out of bounds (${off + len} > ${srcBuf.byteLength})`);
    }
    const src = srcBuf.subarray(off, off + len);
    const count = ext.count;
    const byteStride = ext.byteStride;
    const mode = ext.mode;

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

    const meshoptExt = bv.extensions?.EXT_meshopt_compression;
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
    if (offset + length > buf.byteLength) {
      throw new Error(`glTF bufferView[${bvIndex}] out of bounds (${offset + length} > ${buf.byteLength})`);
    }
    return {
      bv,
      bytes: buf.subarray(offset, offset + length),
      dv: new DataView(buf.buffer, buf.byteOffset + offset, length),
    };
  }

  function readAccessor(accessorIndex, forceFloat = false) {
    const acc = accessors[accessorIndex];
    if (!acc) throw new Error(`Missing glTF accessor at index ${accessorIndex}`);

    const count = acc.count ?? 0;
    const componentType = acc.componentType;
    const normalized = Boolean(acc.normalized);
    const layout = getElementLayout(acc.type, componentType);
    const totalComps = count * layout.numComps;
    const asFloat = forceFloat || normalized || componentType === 5126;
    const out = asFloat
      ? new Float32Array(totalComps)
      : createTypedArrayForComponentType(componentType, totalComps);

    // Base bufferView (optional per glTF 2.0 spec; omitted => zero-initialized)
    if (acc.bufferView !== undefined && count > 0) {
      const { bv, bytes, dv } = getBufferViewSlice(acc.bufferView);
      const baseOff = acc.byteOffset ?? 0;
      const stride = bv.byteStride ?? layout.elemByteSize;
      if (baseOff < 0 || stride < layout.elemByteSize) {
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

    return {
      data: out,
      count,
      type: acc.type,
      componentType,
      normalized,
      numComponents: layout.numComps,
      min: acc.min ?? null,
      max: acc.max ?? null,
    };
  }

  function readFloat32(accessorIndex) {
    const r = readAccessor(accessorIndex, true);
    return r.data instanceof Float32Array ? r.data : new Float32Array(r.data);
  }

  function readUint16(accessorIndex) {
    const r = readAccessor(accessorIndex, false);
    if (r.data instanceof Uint16Array) return r.data;
    const out = new Uint16Array(r.data.length);
    for (let i = 0; i < r.data.length; i++) out[i] = r.data[i];
    return out;
  }

  function readUint32(accessorIndex) {
    const r = readAccessor(accessorIndex, false);
    if (r.data instanceof Uint32Array) return r.data;
    const out = new Uint32Array(r.data.length);
    for (let i = 0; i < r.data.length; i++) out[i] = r.data[i];
    return out;
  }

  return {
    getBufferViewSlice,
    readAccessor,
    readFloat32,
    readUint16,
    readUint32,
  };
}

// ============================================================================
// Scene Factory (Compatible with Gelatin 4 createScene & viewer.setScene)
// ============================================================================

function inferObjectLayer(matObj, explicitLayer) {
  if (explicitLayer) return explicitLayer;
  if (!matObj) return 'opaque';
  if (matObj.layer) return matObj.layer;
  if (matObj.kind === 'water') return 'water';
  if (matObj.kind === 'glass' || (matObj.transmission ?? 0) > 0.05) return 'glass';
  if (matObj.alphaMode === 'MASK' || (matObj.alphaCutout ?? 0) > 0) return 'cutout';
  if (matObj.alphaMode === 'BLEND' || matObj.transparent) return 'wboit';
  return 'opaque';
}

function createCompatibleScene({
  environment = undefined,
  objects = [],
  materials = [],
  skins = [],
  animations = [],
  textures = [],
  images = [],
  nodes = [],
  scatterLayers = [],
  lights = [],
} = {}) {
  const matIndexById = new Map();
  for (let i = 0; i < materials.length; i++) {
    if (materials[i]?.id) matIndexById.set(materials[i].id, i);
  }

  function addMaterial(matDesc) {
    const id = matDesc.id ?? `mat_${materials.length}`;
    if (matIndexById.has(id)) return matIndexById.get(id);
    const idx = materials.length;
    materials.push({ ...matDesc, id });
    matIndexById.set(id, idx);
    return idx;
  }

  function add(id, mesh, material, opts = {}) {
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const transform = {
      pos: opts.pos ?? [0, 0, 0],
      rot: opts.rot ?? [0, 0, 0],
      scale: opts.scale ?? [1, 1, 1],
      quat: opts.quat ?? null,
    };
    const matrix = opts.matrix ?? mat4.fromTRS(transform.pos, transform.rot, transform.scale, transform.quat);
    const matObj = materials[materialIndex] ?? {};
    const inferredLayer = inferObjectLayer(matObj, opts.layer);

    const entry = {
      id,
      name: opts.name ?? id,
      pickId: opts.pickId ?? stablePickId(id),
      mesh,
      material: matObj,
      materialIndex,
      transform,
      matrix,
      layer: inferredLayer,
      castShadow: opts.castShadow ?? (inferredLayer !== 'water' && inferredLayer !== 'wboit'),
      receiveShadow: opts.receiveShadow ?? true,
      visible: opts.visible ?? true,
      sourceTag: opts.sourceTag ?? sourceTag(id, { kind: 'mesh' }),
    };
    if (opts.nodeIndex !== undefined) entry.nodeIndex = opts.nodeIndex;
    if (opts.meshIndex !== undefined) entry.meshIndex = opts.meshIndex;
    if (opts.primitiveIndex !== undefined) entry.primitiveIndex = opts.primitiveIndex;
    if (opts.skinIndex !== undefined && opts.skinIndex !== null) {
      entry.skinIndex = opts.skinIndex;
      if (skins[opts.skinIndex]) entry.skin = skins[opts.skinIndex];
    }
    objects.push(entry);
    return entry;
  }

  function addScatter(id, mesh, material, compact32Buffer, count, opts = {}) {
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const entry = {
      id,
      pickId: opts.pickId ?? stablePickId(id),
      mesh,
      materialIndex,
      material: materials[materialIndex],
      compact32: compact32Buffer,
      records: compact32Buffer,
      buffer: compact32Buffer,
      count,
      boundsRadius: opts.boundsRadius ?? (mesh.bounds?.radius ?? 1.0),
      maxDistance: opts.maxDistance ?? 220,
      castShadow: opts.castShadow ?? true,
      alphaCutout: opts.alphaCutout ?? (materials[materialIndex]?.alphaCutout ?? 0),
    };
    if (opts.instanceTransforms) entry.instanceTransforms = opts.instanceTransforms;
    if (opts.nodeIndex !== undefined) entry.nodeIndex = opts.nodeIndex;
    scatterLayers.push(entry);
    return entry;
  }

  function addLight(light) {
    lights.push(light);
    return lights.length - 1;
  }

  return {
    environment,
    objects,
    materials,
    skins,
    animations,
    textures,
    images,
    nodes,
    scatterLayers,
    lights,
    addMaterial,
    add,
    addScatter,
    addLight,
  };
}

// ============================================================================
// glTF 2.0 Importer: parseGLTF & parseGLB & loadGLB
// ============================================================================

function convertIndicesForMode(rawIndices, vertexCount, mode) {
  const m = mode ?? PRIMITIVE_MODES.TRIANGLES;
  if (m === PRIMITIVE_MODES.TRIANGLES) {
    if (rawIndices) return { indices: rawIndices, topology: 'triangle-list', isTriangle: true };
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return { indices: seq, topology: 'triangle-list', isTriangle: true };
  }
  const srcCount = rawIndices ? rawIndices.length : vertexCount;
  const idxAt = (k) => (rawIndices ? rawIndices[k] : k);

  if (m === PRIMITIVE_MODES.TRIANGLE_STRIP) {
    if (srcCount < 3) return { indices: new Uint32Array(0), topology: 'triangle-list', isTriangle: true };
    const out = new Uint32Array((srcCount - 2) * 3);
    let w = 0;
    for (let i = 0; i < srcCount - 2; i++) {
      if ((i & 1) === 0) {
        out[w++] = idxAt(i);
        out[w++] = idxAt(i + 1);
        out[w++] = idxAt(i + 2);
      } else {
        out[w++] = idxAt(i + 1);
        out[w++] = idxAt(i);
        out[w++] = idxAt(i + 2);
      }
    }
    return { indices: out, topology: 'triangle-list', isTriangle: true };
  }
  if (m === PRIMITIVE_MODES.TRIANGLE_FAN) {
    if (srcCount < 3) return { indices: new Uint32Array(0), topology: 'triangle-list', isTriangle: true };
    const out = new Uint32Array((srcCount - 2) * 3);
    const root = idxAt(0);
    let w = 0;
    for (let i = 1; i < srcCount - 1; i++) {
      out[w++] = root;
      out[w++] = idxAt(i);
      out[w++] = idxAt(i + 1);
    }
    return { indices: out, topology: 'triangle-list', isTriangle: true };
  }
  if (m === PRIMITIVE_MODES.POINTS) {
    if (rawIndices) return { indices: rawIndices, topology: 'point-list', isTriangle: false };
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return { indices: seq, topology: 'point-list', isTriangle: false };
  }
  if (m === PRIMITIVE_MODES.LINES) {
    if (rawIndices) return { indices: rawIndices, topology: 'line-list', isTriangle: false };
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return { indices: seq, topology: 'line-list', isTriangle: false };
  }
  if (m === PRIMITIVE_MODES.LINE_LOOP) {
    if (srcCount < 2) return { indices: new Uint32Array(0), topology: 'line-list', isTriangle: false };
    const out = new Uint32Array(srcCount * 2);
    for (let i = 0; i < srcCount; i++) {
      out[i * 2] = idxAt(i);
      out[i * 2 + 1] = idxAt((i + 1) % srcCount);
    }
    return { indices: out, topology: 'line-list', isTriangle: false };
  }
  if (m === PRIMITIVE_MODES.LINE_STRIP) {
    if (rawIndices) return { indices: rawIndices, topology: 'line-strip', isTriangle: false };
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return { indices: seq, topology: 'line-strip', isTriangle: false };
  }
  return null;
}

// Compute flat face normals per glTF 2.0 section 3.7.2.1 when NORMAL is omitted.
// Preserves original vertex/index layout when all faces sharing a vertex have the same normal
// (e.g. coplanar quads/strips); un-indexes only when shared vertices have conflicting face normals.
function generateFlatNormals(positions, indices, extraAttrs, morphTargets) {
  const vertexCount = (positions.length / 3) | 0;
  const triCount = (indices.length / 3) | 0;
  const faceNormals = new Float32Array(triCount * 3);
  const faceValid = new Uint8Array(triCount);
  const vertNormal = new Float32Array(vertexCount * 3);
  const vertHasNormal = new Uint8Array(vertexCount);
  let needsUnindex = false;

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3];
    const i1 = indices[t * 3 + 1];
    const i2 = indices[t * 3 + 2];
    const p0 = i0 * 3, p1 = i1 * 3, p2 = i2 * 3;
    const e1x = positions[p1] - positions[p0];
    const e1y = positions[p1 + 1] - positions[p0 + 1];
    const e1z = positions[p1 + 2] - positions[p0 + 2];
    const e2x = positions[p2] - positions[p0];
    const e2y = positions[p2 + 1] - positions[p0 + 1];
    const e2z = positions[p2 + 2] - positions[p0 + 2];
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(cx, cy, cz);
    if (len > 0) {
      const inv = 1 / len;
      const nx = cx * inv, ny = cy * inv, nz = cz * inv;
      faceNormals[t * 3] = nx;
      faceNormals[t * 3 + 1] = ny;
      faceNormals[t * 3 + 2] = nz;
      faceValid[t] = 1;
      for (let c = 0; c < 3; c++) {
        const vi = indices[t * 3 + c];
        if (!vertHasNormal[vi]) {
          vertHasNormal[vi] = 1;
          vertNormal[vi * 3] = nx;
          vertNormal[vi * 3 + 1] = ny;
          vertNormal[vi * 3 + 2] = nz;
        } else if (!needsUnindex) {
          const dot = vertNormal[vi * 3] * nx + vertNormal[vi * 3 + 1] * ny + vertNormal[vi * 3 + 2] * nz;
          if (dot < 0.9999) needsUnindex = true;
        }
      }
    } else {
      faceNormals[t * 3] = 0;
      faceNormals[t * 3 + 1] = 1;
      faceNormals[t * 3 + 2] = 0;
    }
  }

  if (!needsUnindex) {
    for (let v = 0; v < vertexCount; v++) {
      if (!vertHasNormal[v]) {
        vertNormal[v * 3] = 0;
        vertNormal[v * 3 + 1] = 1;
        vertNormal[v * 3 + 2] = 0;
      }
    }
    return { positions, normals: vertNormal, indices, extraAttrs, morphTargets };
  }

  const newVertCount = triCount * 3;
  const remapFloat = (arr, stride) => {
    if (!arr) return null;
    const out = new Float32Array(newVertCount * stride);
    for (let i = 0; i < newVertCount; i++) {
      const s = indices[i] * stride;
      const d = i * stride;
      for (let k = 0; k < stride; k++) out[d + k] = arr[s + k];
    }
    return out;
  };
  const remapU16 = (arr, stride) => {
    if (!arr) return null;
    const out = new Uint16Array(newVertCount * stride);
    for (let i = 0; i < newVertCount; i++) {
      const s = indices[i] * stride;
      const d = i * stride;
      for (let k = 0; k < stride; k++) out[d + k] = arr[s + k];
    }
    return out;
  };

  const newPositions = remapFloat(positions, 3);
  const newNormals = new Float32Array(newVertCount * 3);
  const newIndices = new Uint32Array(newVertCount);
  for (let t = 0; t < triCount; t++) {
    const nx = faceNormals[t * 3], ny = faceNormals[t * 3 + 1], nz = faceNormals[t * 3 + 2];
    for (let c = 0; c < 3; c++) {
      const vi = t * 3 + c;
      newIndices[vi] = vi;
      newNormals[vi * 3] = nx;
      newNormals[vi * 3 + 1] = ny;
      newNormals[vi * 3 + 2] = nz;
    }
  }

  const colorStride = extraAttrs.colorsIn && vertexCount > 0
    ? Math.max(3, Math.round(extraAttrs.colorsIn.length / vertexCount))
    : 4;
  const newExtra = {
    uvsIn: remapFloat(extraAttrs.uvsIn, 2),
    uvs1In: remapFloat(extraAttrs.uvs1In, 2),
    tangentsIn: remapFloat(extraAttrs.tangentsIn, 4),
    jointsIn: remapU16(extraAttrs.jointsIn, 4),
    weightsIn: remapFloat(extraAttrs.weightsIn, 4),
    colorsIn: remapFloat(extraAttrs.colorsIn, colorStride),
  };

  const newTargets = morphTargets
    ? morphTargets.map((t) => ({
      positionDeltas: remapFloat(t.positionDeltas, 3),
      normalDeltas: remapFloat(t.normalDeltas, 3),
      ...(t.tangentDeltas ? { tangentDeltas: remapFloat(t.tangentDeltas, 3) } : {}),
    }))
    : null;

  return { positions: newPositions, normals: newNormals, indices: newIndices, extraAttrs: newExtra, morphTargets: newTargets };
}

function sameUvTransform(a, b) {
  if (!a || !b) return a === b;
  return (
    Math.abs((a.offset?.[0] ?? 0) - (b.offset?.[0] ?? 0)) < 1e-6 &&
    Math.abs((a.offset?.[1] ?? 0) - (b.offset?.[1] ?? 0)) < 1e-6 &&
    Math.abs((a.scale?.[0] ?? 1) - (b.scale?.[0] ?? 1)) < 1e-6 &&
    Math.abs((a.scale?.[1] ?? 1) - (b.scale?.[1] ?? 1)) < 1e-6 &&
    Math.abs((a.rotation ?? 0) - (b.rotation ?? 0)) < 1e-6
  );
}

function isIdentityUvTransform(t) {
  if (!t) return true;
  return (
    Math.abs(t.offset?.[0] ?? 0) < 1e-6 &&
    Math.abs(t.offset?.[1] ?? 0) < 1e-6 &&
    Math.abs((t.scale?.[0] ?? 1) - 1) < 1e-6 &&
    Math.abs((t.scale?.[1] ?? 1) - 1) < 1e-6 &&
    Math.abs(t.rotation ?? 0) < 1e-6
  );
}

function applyUvTransform(uvs, t) {
  const ox = t.offset?.[0] ?? 0;
  const oy = t.offset?.[1] ?? 0;
  const sx = t.scale?.[0] ?? 1;
  const sy = t.scale?.[1] ?? 1;
  const rot = t.rotation ?? 0;
  const c = Math.cos(rot);
  const s = Math.sin(rot);
  const out = new Float32Array(uvs.length);
  for (let i = 0; i < uvs.length; i += 2) {
    const u = uvs[i];
    const v = uvs[i + 1];
    out[i]     =  u * c * sx + v * s * sy + ox;
    out[i + 1] = -u * s * sx + v * c * sy + oy;
  }
  return out;
}

const HANDLED_MATERIAL_EXTS = new Set([
  'KHR_materials_transmission',
  'KHR_materials_ior',
  'KHR_materials_clearcoat',
  'KHR_materials_volume',
  'KHR_materials_emissive_strength',
  'KHR_materials_unlit',
  'KHR_materials_anisotropy',
  'KHR_materials_dispersion',
  'KHR_materials_pbrSpecularGlossiness',
]);

function parseMaterial(glMat, idx, textures, warnOnce) {
  const pbr = glMat.pbrMetallicRoughness ?? {};
  const ext = glMat.extensions ?? {};
  const specGloss = ext.KHR_materials_pbrSpecularGlossiness ?? null;

  let bcf = pbr.baseColorFactor ?? [1, 1, 1, 1];
  let metallicFactor = pbr.metallicFactor ?? 1.0;
  let roughnessFactor = pbr.roughnessFactor ?? 1.0;
  if (specGloss) {
    if (specGloss.diffuseFactor) bcf = specGloss.diffuseFactor;
    const gloss = specGloss.glossinessFactor ?? 1.0;
    roughnessFactor = clamp01(1.0 - gloss);
    metallicFactor = 0.0;
    if (specGloss.specularGlossinessTexture) {
      warnOnce?.('specgloss_tex', 'KHR_materials_pbrSpecularGlossiness specularGlossinessTexture is approximated via diffuse/glossiness factors.');
    }
  }
  const baseColorFactor = [
    bcf[0] ?? 1,
    bcf[1] ?? 1,
    bcf[2] ?? 1,
    bcf[3] ?? 1,
  ];
  const ef = glMat.emissiveFactor ?? [0, 0, 0];
  const emissiveFactor = [ef[0] ?? 0, ef[1] ?? 0, ef[2] ?? 0];
  const emissiveStrength = ext.KHR_materials_emissive_strength?.emissiveStrength ?? 1.0;

  const alphaMode = glMat.alphaMode ?? 'OPAQUE';
  // GLTF-1: only apply alphaCutoff when alphaMode === 'MASK', otherwise 0
  const alphaCutoff = alphaMode === 'MASK' ? (glMat.alphaCutoff ?? 0.5) : 0;
  const doubleSided = Boolean(glMat.doubleSided);

  const transmissionExt = ext.KHR_materials_transmission ?? null;
  const transmissionFactor = transmissionExt?.transmissionFactor ?? 0.0;

  const iorExt = ext.KHR_materials_ior ?? null;
  const ior = iorExt?.ior ?? 1.5;

  const clearcoatExt = ext.KHR_materials_clearcoat ?? null;
  const clearcoatFactor = clearcoatExt?.clearcoatFactor ?? 0.0;
  const clearcoatRoughnessFactor = clearcoatExt?.clearcoatRoughnessFactor ?? 0.0;

  const volumeExt = ext.KHR_materials_volume ?? null;
  const anisoExt = ext.KHR_materials_anisotropy ?? null;
  const dispExt = ext.KHR_materials_dispersion ?? null;

  const id = glMat.name ? `${glMat.name}` : `material_${idx}`;
  // GLTF-3: omit `layer: 'opaque'` so untextured opaque materials never fall back to procedural plaster
  const nonOpaqueLayer =
    transmissionFactor > 0.05 ? 'glass'
      : alphaMode === 'MASK' ? 'cutout'
      : alphaMode === 'BLEND' ? 'wboit'
      : null;

  const slotRefs = [];
  const mapTexRef = (ref) => {
    if (!ref || ref.index === undefined) return null;
    const t = textures[ref.index] ?? null;
    const tt = ref.extensions?.KHR_texture_transform ?? null;
    const texCoord = tt?.texCoord ?? ref.texCoord ?? 0;
    if (texCoord > 0) {
      warnOnce?.('texcoord_1', `Material "${id}" references texCoord ${texCoord}; the GPU renderer currently samples TEXCOORD_0.`);
    }
    if (t?.sampler) {
      const ws = t.sampler.wrapS;
      const wt = t.sampler.wrapT;
      if ((ws !== undefined && ws !== 10497) || (wt !== undefined && wt !== 10497)) {
        warnOnce?.('sampler_wrap', `Texture "${t.name}" uses non-REPEAT sampler wrap mode (wrapS=${ws ?? 10497}, wrapT=${wt ?? 10497}); the GPU renderer uses REPEAT.`);
      }
    }
    const mapped = {
      index: ref.index,
      texCoord,
      ...(ref.scale !== undefined ? { scale: ref.scale } : {}),
      ...(ref.strength !== undefined ? { strength: ref.strength } : {}),
      ...(t ? { textureName: t.name, mimeType: t.mimeType } : {}),
    };
    if (tt) {
      mapped.uvTransform = {
        offset: tt.offset ? [tt.offset[0] ?? 0, tt.offset[1] ?? 0] : [0, 0],
        scale: tt.scale ? [tt.scale[0] ?? 1, tt.scale[1] ?? 1] : [1, 1],
        rotation: tt.rotation ?? 0,
      };
    }
    slotRefs.push(mapped);
    return mapped;
  };

  const mat = {
    id,
    name: glMat.name ?? id,
    // Canonical live PBR fields (GLTF-19: aliases baseColor/color/*Factor are live non-enumerable accessors)
    albedo: [baseColorFactor[0], baseColorFactor[1], baseColorFactor[2]],
    opacity: (glMat.alphaMode ?? 'OPAQUE') === 'OPAQUE' ? 1 : baseColorFactor[3],
    metallic: clamp01(metallicFactor),
    roughness: clamp01(roughnessFactor),
    emissive: [emissiveFactor[0], emissiveFactor[1], emissiveFactor[2]],
    emissiveIntensity: emissiveStrength,
    alphaMode,
    alphaCutoff,
    alphaCutout: alphaMode === 'MASK' ? alphaCutoff : 0,
    transparent: alphaMode === 'BLEND',
    doubleSided,
    transmission: clamp01(transmissionFactor),
    ior,
    clearcoat: clamp01(clearcoatFactor),
    clearcoatRoughness: clamp01(clearcoatRoughnessFactor),
    // GLTF-3: disable procedural edge wear & cavity darkening on imported glTF assets
    edgeWear: 0,
    cavityDarken: 0,
  };
  if (nonOpaqueLayer) mat.layer = nonOpaqueLayer;

  if (volumeExt) {
    if (volumeExt.thicknessFactor !== undefined) mat.thickness = volumeExt.thicknessFactor;
    if (volumeExt.thicknessTexture) mat.thicknessTexture = mapTexRef(volumeExt.thicknessTexture);
    const attColor = volumeExt.attenuationColor
      ? [volumeExt.attenuationColor[0] ?? 1, volumeExt.attenuationColor[1] ?? 1, volumeExt.attenuationColor[2] ?? 1]
      : [1, 1, 1];
    const attDist = volumeExt.attenuationDistance;
    if (volumeExt.attenuationColor) mat.attenuationColor = [...attColor];
    if (attDist !== undefined) mat.attenuationDistance = attDist;
    // GLTF-14: convert Beer-Lambert attenuationColor/attenuationDistance to absorption = -ln(color) / distance
    if (typeof attDist === 'number' && Number.isFinite(attDist) && attDist > 0) {
      mat.absorption = [
        -Math.log(Math.max(attColor[0], 1e-6)) / attDist,
        -Math.log(Math.max(attColor[1], 1e-6)) / attDist,
        -Math.log(Math.max(attColor[2], 1e-6)) / attDist,
      ];
    }
  }
  if (anisoExt) {
    mat.anisotropy = clamp01(anisoExt.anisotropyStrength ?? 0);
    if (anisoExt.anisotropyRotation !== undefined) mat.anisoAngle = anisoExt.anisotropyRotation;
    if (anisoExt.anisotropyTexture) {
      mat.anisotropyTexture = mapTexRef(anisoExt.anisotropyTexture);
      warnOnce?.('aniso_tex', `Material "${id}" uses KHR_materials_anisotropy texture (scalar strength/angle is applied).`);
    }
  }
  if (dispExt && dispExt.dispersion !== undefined) {
    mat.dispersion = dispExt.dispersion;
  }
  if (ext.KHR_materials_unlit !== undefined) mat.unlit = true;

  // Preserve unsupported material extensions in metadata and warn once per extension (GLTF-23)
  let preservedExts = null;
  for (const extName of Object.keys(ext)) {
    if (HANDLED_MATERIAL_EXTS.has(extName)) continue;
    if (!preservedExts) preservedExts = {};
    preservedExts[extName] = ext[extName];
    warnOnce?.(`mat_ext_${extName}`, `Material extension "${extName}" is not natively shaded; preserved on material.extensions.`);
  }
  if (preservedExts) mat.extensions = preservedExts;

  const bcSrc = pbr.baseColorTexture ?? specGloss?.diffuseTexture ?? null;
  if (bcSrc) mat.baseColorTexture = mapTexRef(bcSrc);
  if (pbr.metallicRoughnessTexture) mat.metallicRoughnessTexture = mapTexRef(pbr.metallicRoughnessTexture);
  if (glMat.normalTexture) mat.normalTexture = mapTexRef(glMat.normalTexture);
  if (glMat.occlusionTexture) mat.occlusionTexture = mapTexRef(glMat.occlusionTexture);
  if (glMat.emissiveTexture) mat.emissiveTexture = mapTexRef(glMat.emissiveTexture);
  if (transmissionExt?.transmissionTexture) mat.transmissionTexture = mapTexRef(transmissionExt.transmissionTexture);
  if (clearcoatExt?.clearcoatTexture) {
    mat.clearcoatTexture = mapTexRef(clearcoatExt.clearcoatTexture);
    warnOnce?.('clearcoat_tex', `Material "${id}" uses KHR_materials_clearcoat texture maps which are not sampled by the GPU shader.`);
  }
  if (clearcoatExt?.clearcoatRoughnessTexture) {
    mat.clearcoatRoughnessTexture = mapTexRef(clearcoatExt.clearcoatRoughnessTexture);
    warnOnce?.('clearcoat_tex', `Material "${id}" uses KHR_materials_clearcoat texture maps which are not sampled by the GPU shader.`);
  }
  if (clearcoatExt?.clearcoatNormalTexture) {
    mat.clearcoatNormalTexture = mapTexRef(clearcoatExt.clearcoatNormalTexture);
    warnOnce?.('clearcoat_tex', `Material "${id}" uses KHR_materials_clearcoat texture maps which are not sampled by the GPU shader.`);
  }

  // GLTF-3: prevent untextured non-opaque layers (cutout/wboit/glass) from falling back to procedural plaster
  const hasAnyExternalTex = Boolean(
    mat.baseColorTexture || mat.metallicRoughnessTexture || mat.normalTexture || mat.occlusionTexture || mat.emissiveTexture,
  );
  if (!hasAnyExternalTex) {
    mat.texture = 'none';
  }

  // GLTF-10: detect shared vs per-slot KHR_texture_transform
  const withTransform = slotRefs.filter((r) => r.uvTransform && !isIdentityUvTransform(r.uvTransform));
  if (withTransform.length > 0) {
    const first = withTransform[0].uvTransform;
    const allMatch = slotRefs.every(
      (r) => (r.texCoord ?? 0) === 0 && r.uvTransform && sameUvTransform(r.uvTransform, first),
    );
    mat.uvTransform = { offset: [...first.offset], scale: [...first.scale], rotation: first.rotation };
    if (allMatch) {
      Object.defineProperty(mat, '_sharedUvTransform', { value: first, enumerable: true, configurable: true });
    } else {
      warnOnce?.(
        'uv_transform_multi',
        `Material "${id}" uses different KHR_texture_transform settings across texture slots; uvTransform metadata is attached per slot.`,
      );
    }
  }

  return attachLiveMaterialAliases(mat);
}

function resolveGltfBuffers(json, binBuffers, opts) {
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
    } else if (bDesc.extensions?.EXT_meshopt_compression?.fallback) {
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

function toFloat32Attr(v) {
  if (!v) return null;
  return v instanceof Float32Array ? v : new Float32Array(v);
}

function toUint32Attr(v) {
  if (!v) return null;
  return v instanceof Uint32Array ? v : Uint32Array.from(v);
}

function toUint16Attr(v) {
  if (!v) return null;
  return v instanceof Uint16Array ? v : Uint16Array.from(v);
}

/**
 * Parse a glTF 2.0 JSON document + resolved binary buffers into Gelatin 4 meshes,
 * materials, textures, nodes, skins, animations, scatter layers, and a ready-to-render `scene`.
 *
 * @param {object} json - Parsed glTF 2.0 JSON object
 * @param {Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView} [binBuffers=[]]
 * @param {object} [opts={}]
 */
export function parseGLTF(json, binBuffers = [], opts = {}) {
  if (!json || typeof json !== 'object') {
    throw new Error('parseGLTF requires a valid glTF 2.0 JSON object');
  }
  const versionStr = String(json.asset?.version ?? '');
  if (versionStr && !versionStr.startsWith('2.')) {
    throw new Error(`Unsupported glTF asset version "${versionStr}" (expected 2.x)`);
  }

  const warnings = [];
  const warnedKeys = new Set();
  function warnOnce(key, msg) {
    if (warnedKeys.has(key)) return;
    warnedKeys.add(key);
    warnings.push(msg);
    console.warn(`[Gelatin4/gltf] ${msg}`);
  }

  const extensionsUsed = Array.isArray(json.extensionsUsed) ? [...json.extensionsUsed] : [];
  const extensionsRequired = Array.isArray(json.extensionsRequired) ? [...json.extensionsRequired] : [];
  let warnedDraco = false;
  for (const extName of extensionsRequired) {
    if (SUPPORTED_EXT_SET.has(extName)) continue;
    if (extName === 'KHR_draco_mesh_compression') {
      if (typeof opts.dracoDecoder !== 'function' && !opts._predecodedDraco) {
        warnOnce('draco_required', 'glTF requires KHR_draco_mesh_compression; pass opts.dracoDecoder to decode compressed primitives.');
        warnedDraco = true;
      }
      continue;
    }
    if (!opts.ignoreUnsupportedExtensions) {
      throw new Error(`Unsupported required glTF extension: ${extName}`);
    }
  }
  for (const extName of extensionsUsed) {
    if (SUPPORTED_EXT_SET.has(extName) || extName === 'KHR_draco_mesh_compression') continue;
    warnOnce(`ext_used_${extName}`, `glTF uses unsupported extension "${extName}"; related features may be ignored or approximated.`);
  }

  // 1. Resolve buffers
  const resolvedBuffers = resolveGltfBuffers(json, binBuffers, opts);
  const reader = createAccessorReader(json, resolvedBuffers);
  const explicitComputeDerivs = opts.computeDerivatives;

  // 2. Extract embedded & pre-resolved external images & textures (KTX2, WebP, AVIF, PNG, JPEG)
  const resolvedImageMap = opts._resolvedImages instanceof Map ? opts._resolvedImages : null;
  const images = (json.images ?? []).map((img, i) => {
    let bytes = null;
    let mimeType = img.mimeType ?? null;
    let uri = img.uri ?? null;

    if (img.bufferView !== undefined) {
      const slice = reader.getBufferViewSlice(img.bufferView);
      bytes = new Uint8Array(slice.bytes.byteLength);
      bytes.set(slice.bytes);
    } else if (typeof img.uri === 'string' && img.uri.startsWith('data:')) {
      const decoded = decodeDataUri(img.uri);
      bytes = decoded.bytes;
      if (!mimeType) mimeType = decoded.mimeType;
    } else if (resolvedImageMap && resolvedImageMap.has(i)) {
      const extImg = resolvedImageMap.get(i);
      bytes = extImg.bytes;
      if (!mimeType && extImg.mimeType) mimeType = extImg.mimeType;
    }

    mimeType = mimeType || detectImageMimeType(bytes, uri, 'application/octet-stream');

    const entry = {
      index: i,
      name: img.name ?? `image_${i}`,
      mimeType,
      bytes,
      uri,
    };

    if (!bytes) {
      warnOnce(
        `missing_image_${i}`,
        `Image[${i}] (${uri ?? entry.name}) has no bytes; pass opts.baseUrl or load via loadGLB(url) to fetch external images.`,
      );
    } else if (mimeType === 'image/ktx2' || isKTX2(bytes)) {
      entry.mimeType = 'image/ktx2';
      const ktx2 = parseKTX2Sync(bytes);
      entry.width = ktx2.width;
      entry.height = ktx2.height;
      entry.srgb = ktx2.srgb;
      entry.ktx2 = ktx2;
      Object.defineProperty(entry, '_rawBytes', { value: bytes, enumerable: false, configurable: true });
      if (ktx2.rgba) {
        entry.rgba = ktx2.rgba;
      } else if (!opts._deferKtx2Warning) {
        const fmtDesc = ktx2.basisFormat ?? ktx2.gpuFormat ?? `vkFormat=${ktx2.vkFormat}`;
        warnOnce(
          `ktx2_no_rgba_${i}`,
          `KTX2 image[${i}] ("${entry.name}", ${fmtDesc}) cannot be decoded synchronously without RGBA pixels; use loadGLB()/loadGLTF() with opts.ktx2Transcoder.`,
        );
        entry.bytes = null;
      }
    }

    return entry;
  });

  const glTextures = json.textures ?? [];
  const samplers = json.samplers ?? [];
  const attachImageFields = (target, img) => {
    if (!img) return target;
    if (img.width) target.width = img.width;
    if (img.height) target.height = img.height;
    if (img.rgba) target.rgba = img.rgba;
    if (img.srgb !== undefined) target.srgb = img.srgb;
    if (img.ktx2) target.ktx2 = img.ktx2;
    if (img._rawBytes) {
      Object.defineProperty(target, '_rawBytes', { value: img._rawBytes, enumerable: false, configurable: true });
    }
    return target;
  };

  let textures;
  if (glTextures.length > 0) {
    textures = glTextures.map((tex, ti) => {
      // GLTF-13: support KHR_texture_basisu, EXT_texture_webp, EXT_texture_avif, and standard source
      const sourceIdx =
        tex.extensions?.KHR_texture_basisu?.source ??
        tex.extensions?.EXT_texture_webp?.source ??
        tex.extensions?.EXT_texture_avif?.source ??
        tex.source;
      const img = sourceIdx !== undefined ? (images[sourceIdx] ?? null) : null;
      return attachImageFields({
        index: ti,
        name: tex.name ?? img?.name ?? `texture_${ti}`,
        mimeType: img?.mimeType ?? 'application/octet-stream',
        bytes: img?.bytes ?? null,
        uri: img?.uri ?? null,
        imageIndex: sourceIdx ?? null,
        sampler: tex.sampler !== undefined ? (samplers[tex.sampler] ?? null) : null,
      }, img);
    });
  } else {
    textures = images.map((img, i) => attachImageFields({
      index: i,
      name: img.name,
      mimeType: img.mimeType,
      bytes: img.bytes,
      uri: img.uri,
      imageIndex: i,
      sampler: null,
    }, img));
  }

  // 3. Parse PBR Metallic-Roughness materials (+ KHR extensions)
  const materials = (json.materials ?? []).map((m, i) => parseMaterial(m, i, textures, warnOnce));

  // Ensure unique material IDs
  const seenMatIds = new Set();
  for (let i = 0; i < materials.length; i++) {
    let id = materials[i].id;
    if (seenMatIds.has(id)) {
      id = `${id}_${i}`;
      materials[i].id = id;
    }
    seenMatIds.add(id);
  }

  let defaultMaterialIndex = null;
  function getDefaultMaterialIndex() {
    if (defaultMaterialIndex === null) {
      defaultMaterialIndex = materials.length;
      // GLTF-1, GLTF-3, GLTF-19, GLTF-28: glTF 2.0 spec default material (metallic 1, roughness 1, alphaCutoff 0, no plaster/wear)
      materials.push(attachLiveMaterialAliases({
        id: 'gltf_default',
        name: 'gltf_default',
        albedo: [1, 1, 1],
        opacity: 1,
        metallic: 1.0,
        roughness: 1.0,
        emissive: [0, 0, 0],
        emissiveIntensity: 1.0,
        alphaMode: 'OPAQUE',
        alphaCutoff: 0,
        alphaCutout: 0,
        transparent: false,
        doubleSided: false,
        transmission: 0,
        ior: 1.5,
        clearcoat: 0,
        clearcoatRoughness: 0,
        edgeWear: 0,
        cavityDarken: 0,
        texture: 'none',
      }));
    }
    return defaultMaterialIndex;
  }

  // 4. Parse meshes & primitives
  const meshes = (json.meshes ?? []).map((glMesh, mi) => {
    const meshName = glMesh.name ?? `mesh_${mi}`;
    const defaultWeights = glMesh.weights ? Float32Array.from(glMesh.weights) : null;
    const primitives = [];

    for (let pi = 0; pi < (glMesh.primitives ?? []).length; pi++) {
      const prim = glMesh.primitives[pi];
      const mode = prim.mode ?? PRIMITIVE_MODES.TRIANGLES;

      const attrs = prim.attributes ?? {};
      const dracoExt = prim.extensions?.KHR_draco_mesh_compression ?? null;

      let positions = null;
      let rawIndices = null;
      let normalsIn = null;
      let uvsIn = null;
      let uvs1In = null;
      let tangentsIn = null;
      let jointsIn = null;
      let weightsIn = null;
      let colorsIn = null;

      if (dracoExt) {
        const dracoKey = `${mi}:${pi}`;
        let decoded = opts._predecodedDraco?.get(dracoKey) ?? null;
        if (!decoded && typeof opts.dracoDecoder === 'function') {
          const slice = reader.getBufferViewSlice(dracoExt.bufferView);
          const maybeRes = opts.dracoDecoder(slice.bytes, dracoExt, prim, json);
          if (maybeRes && typeof maybeRes.then === 'function') {
            throw new Error('Async opts.dracoDecoder requires loadGLB() or loadGLTF() (not synchronous parseGLB/parseGLTF)');
          }
          decoded = maybeRes;
        }
        if (!decoded) {
          if (!warnedDraco) {
            warnOnce('draco_skip', 'Skipping primitive using KHR_draco_mesh_compression (pass opts.dracoDecoder to decode).');
            warnedDraco = true;
          }
          continue;
        }
        const da = decoded.attributes ?? decoded;
        positions = toFloat32Attr(da.POSITION ?? decoded.positions);
        if (!positions) continue;
        rawIndices = toUint32Attr(decoded.indices);
        normalsIn = toFloat32Attr(da.NORMAL ?? decoded.normals);
        uvsIn = toFloat32Attr(da.TEXCOORD_0 ?? decoded.uvs);
        uvs1In = toFloat32Attr(da.TEXCOORD_1 ?? decoded.uvs1);
        tangentsIn = toFloat32Attr(da.TANGENT ?? decoded.tangents);
        jointsIn = toUint16Attr(da.JOINTS_0 ?? decoded.joints);
        weightsIn = toFloat32Attr(da.WEIGHTS_0 ?? decoded.weights);
        colorsIn = toFloat32Attr(da.COLOR_0 ?? decoded.colors);
      } else {
        if (attrs.POSITION === undefined) continue;
        positions = reader.readFloat32(attrs.POSITION);
        rawIndices = prim.indices !== undefined ? reader.readUint32(prim.indices) : null;
        if (attrs.NORMAL !== undefined) normalsIn = reader.readFloat32(attrs.NORMAL);
        if (attrs.TEXCOORD_0 !== undefined) uvsIn = reader.readFloat32(attrs.TEXCOORD_0);
        if (attrs.TEXCOORD_1 !== undefined) uvs1In = reader.readFloat32(attrs.TEXCOORD_1);
        if (attrs.TANGENT !== undefined) tangentsIn = reader.readFloat32(attrs.TANGENT);
        if (attrs.JOINTS_0 !== undefined) jointsIn = reader.readUint16(attrs.JOINTS_0);
        if (attrs.WEIGHTS_0 !== undefined) weightsIn = reader.readFloat32(attrs.WEIGHTS_0);
        if (attrs.COLOR_0 !== undefined) colorsIn = reader.readFloat32(attrs.COLOR_0);
      }

      let vertexCount = (positions.length / 3) | 0;

      // GLTF-29: validate every index against vertexCount with clear error naming mesh & accessor
      if (rawIndices) {
        for (let k = 0; k < rawIndices.length; k++) {
          const idx = rawIndices[k];
          if (idx >= vertexCount) {
            const accDesc = prim.indices !== undefined ? `indices accessor[${prim.indices}]` : 'draco indices';
            throw new Error(
              `glTF mesh[${mi}] ("${meshName}") primitive[${pi}] index ${idx} out of range [0, ${vertexCount}) (${accDesc})`,
            );
          }
        }
      }

      const topo = convertIndicesForMode(rawIndices, vertexCount, mode);
      if (!topo) {
        warnOnce(`prim_mode_${mode}`, `Skipping unsupported glTF primitive mode ${mode} on mesh "${meshName}".`);
        continue;
      }
      if (!topo.isTriangle) {
        warnOnce(
          `prim_topo_${topo.topology}`,
          `Mesh "${meshName}" uses non-triangle primitive mode ${mode} (${topo.topology}); preserved with mesh.topology.`,
        );
      }
      let indices = topo.indices;

      // Read morph targets before potential flat-normal un-indexing so deltas stay aligned
      let morphTargets = null;
      if (Array.isArray(prim.targets) && prim.targets.length > 0) {
        if (prim.targets.length > 4) {
          warnOnce(
            'morph_gt_4',
            `Mesh "${meshName}" has ${prim.targets.length} morph targets; all targets are parsed, GPU shader evaluates up to 4 simultaneously.`,
          );
        }
        morphTargets = prim.targets.map((t) => {
          const targetObj = {
            positionDeltas: t.POSITION !== undefined ? reader.readFloat32(t.POSITION) : null,
            normalDeltas: t.NORMAL !== undefined ? reader.readFloat32(t.NORMAL) : null,
          };
          if (t.TANGENT !== undefined) {
            targetObj.tangentDeltas = reader.readFloat32(t.TANGENT);
          }
          return targetObj;
        });
      }

      // GLTF-27: when NORMAL is omitted on triangles, generate flat face normals per glTF 2.0 spec 3.7.2.1
      let normals;
      if (normalsIn) {
        normals = normalsIn;
      } else if (topo.isTriangle && indices.length >= 3) {
        const flat = generateFlatNormals(
          positions,
          indices,
          { uvsIn, uvs1In, tangentsIn, jointsIn, weightsIn, colorsIn },
          morphTargets,
        );
        positions = flat.positions;
        normals = flat.normals;
        indices = flat.indices;
        uvsIn = flat.extraAttrs.uvsIn;
        uvs1In = flat.extraAttrs.uvs1In;
        tangentsIn = flat.extraAttrs.tangentsIn;
        jointsIn = flat.extraAttrs.jointsIn;
        weightsIn = flat.extraAttrs.weightsIn;
        colorsIn = flat.extraAttrs.colorsIn;
        morphTargets = flat.morphTargets;
        vertexCount = (positions.length / 3) | 0;
      } else {
        normals = new Float32Array(vertexCount * 3);
        for (let v = 0; v < vertexCount; v++) normals[v * 3 + 1] = 1;
      }

      const bounds = computeBounds(positions);
      let uvs = uvsIn ?? computeTriplanarUVs(positions, normals, bounds);

      const materialIndex = prim.material !== undefined ? prim.material : getDefaultMaterialIndex();
      const primMat = materials[materialIndex];

      // GLTF-10: if all textured slots on this primitive's material share a single KHR_texture_transform, bake into UVs
      let rawUvsForExport = null;
      if (primMat?._sharedUvTransform && uvs) {
        rawUvsForExport = uvs;
        uvs = applyUvTransform(uvs, primMat._sharedUvTransform);
      }

      // GLTF-30: skip expensive O(V) surface derivative Sets/Maps unless explicitly requested or material uses wear/cavity
      const wantDerivs = explicitComputeDerivs === true || (
        explicitComputeDerivs === undefined &&
        ((primMat?.edgeWear ?? 0) > 0 || (primMat?.cavityDarken ?? 0) > 0)
      );
      let attributes;
      if (wantDerivs && topo.isTriangle && vertexCount > 0 && indices.length >= 3) {
        attributes = computeSurfaceDerivatives(positions, normals, indices);
      } else {
        attributes = new Float32Array(vertexCount * 4);
        for (let v = 0; v < vertexCount; v++) {
          attributes[v * 4] = 0;
          attributes[v * 4 + 1] = 1;
          attributes[v * 4 + 2] = 0;
          attributes[v * 4 + 3] = 1;
        }
      }

      const meshData = {
        name: glMesh.primitives.length > 1 ? `${meshName}_prim${pi}` : meshName,
        positions,
        normals,
        uvs,
        indices,
        attributes,
        bounds,
        vertexCount,
        indexCount: indices.length,
      };
      if (!topo.isTriangle) {
        meshData.topology = topo.topology;
        meshData.primitiveMode = mode;
      }
      if (rawUvsForExport) {
        Object.defineProperty(meshData, '_rawUvs', { value: rawUvsForExport, enumerable: false, configurable: true });
        Object.defineProperty(meshData, '_uvTransformBaked', { value: true, enumerable: false, configurable: true });
      }

      if (uvs1In) meshData.uvs1 = uvs1In;
      if (tangentsIn) meshData.tangents = tangentsIn;
      if (jointsIn) meshData.joints = jointsIn;
      if (weightsIn) meshData.weights = weightsIn;
      if (colorsIn) meshData.colors = colorsIn;

      if (morphTargets) {
        meshData.targets = morphTargets;
        if (defaultWeights) meshData.morphWeights = new Float32Array(defaultWeights);
      }

      primitives.push({
        primitiveIndex: pi,
        materialIndex,
        mesh: meshData,
      });
    }

    return {
      index: mi,
      name: meshName,
      weights: defaultWeights,
      primitives,
    };
  });

  // 5. Build node hierarchy & world transforms (iterative to avoid stack overflow on 20,000-deep chains)
  const glNodes = json.nodes ?? [];
  const parentOf = new Int32Array(glNodes.length).fill(-1);
  for (let i = 0; i < glNodes.length; i++) {
    const children = glNodes[i].children;
    if (Array.isArray(children)) {
      for (const c of children) {
        if (c >= 0 && c < glNodes.length) parentOf[c] = i;
      }
    }
  }

  const nodes = glNodes.map((glNode, i) => {
    let translation, rotation, scale, localMatrix;
    const hasMatrix = Array.isArray(glNode.matrix) && glNode.matrix.length === 16;
    if (hasMatrix) {
      localMatrix = Float32Array.from(glNode.matrix);
      const dec = decomposeMatrix(localMatrix);
      translation = dec.translation;
      rotation = dec.rotation;
      scale = dec.scale;
    } else {
      translation = glNode.translation ? [glNode.translation[0], glNode.translation[1], glNode.translation[2]] : [0, 0, 0];
      rotation = glNode.rotation ? normalizeQuat(glNode.rotation) : [0, 0, 0, 1];
      scale = glNode.scale ? [glNode.scale[0], glNode.scale[1], glNode.scale[2]] : [1, 1, 1];
      localMatrix = mat4.fromTRS(translation, [0, 0, 0], scale, rotation);
    }

    // GLTF-31: emit meshIndex/skinIndex matching GltfNode types, plus non-enumerable mesh/skin back-compat aliases
    const nodeObj = {
      index: i,
      name: glNode.name ?? `node_${i}`,
      parent: parentOf[i],
      children: Array.isArray(glNode.children) ? [...glNode.children] : [],
      translation,
      rotation,
      scale,
      localMatrix,
      worldMatrix: new Float32Array(16),
      hasMatrix,
      meshIndex: glNode.mesh ?? null,
      skinIndex: glNode.skin ?? null,
      camera: glNode.camera ?? null,
      weights: glNode.weights ? Float32Array.from(glNode.weights) : null,
      extensions: glNode.extensions ?? null,
      extras: glNode.extras ?? null,
    };
    Object.defineProperties(nodeObj, {
      mesh: {
        enumerable: false,
        configurable: true,
        get() { return this.meshIndex; },
        set(v) { this.meshIndex = v; },
      },
      skin: {
        enumerable: false,
        configurable: true,
        get() { return this.skinIndex; },
        set(v) { this.skinIndex = v; },
      },
    });
    return nodeObj;
  });

  const visited = new Uint8Array(nodes.length);
  function computeWorldIterative(startIdx) {
    const stack = [[startIdx, null]];
    while (stack.length > 0) {
      const [nodeIdx, parentWorld] = stack.pop();
      if (nodeIdx < 0 || nodeIdx >= nodes.length || visited[nodeIdx]) continue;
      visited[nodeIdx] = 1;
      const node = nodes[nodeIdx];
      if (parentWorld) {
        mat4.multiply(parentWorld, node.localMatrix, node.worldMatrix);
      } else {
        node.worldMatrix.set(node.localMatrix);
      }
      const ch = node.children;
      for (let c = ch.length - 1; c >= 0; c--) {
        stack.push([ch[c], node.worldMatrix]);
      }
    }
  }

  for (let i = 0; i < nodes.length; i++) {
    if (nodes[i].parent < 0) computeWorldIterative(i);
  }
  // Fallback for any cyclic/orphan nodes
  for (let i = 0; i < nodes.length; i++) {
    if (!visited[i]) computeWorldIterative(i);
  }

  // 6. Parse Skins — GLTF-5 / ANIM-01 / ANIM-05 / ANIM-07 / GLTF-16 / GLTF-31 / DOC-1
  const skinPrimaryMeshNode = new Map();
  for (let i = 0; i < nodes.length; i++) {
    const si = nodes[i].skinIndex;
    if (si !== null && si >= 0 && !skinPrimaryMeshNode.has(si)) {
      skinPrimaryMeshNode.set(si, i);
    }
  }

  const skins = (json.skins ?? []).map((glSkin, si) => {
    const jointNodeIndices = Array.isArray(glSkin.joints) ? [...glSkin.joints] : [];
    const jointCount = jointNodeIndices.length;
    const nodeToSkinJoint = new Map();
    for (let j = 0; j < jointCount; j++) {
      nodeToSkinJoint.set(jointNodeIndices[j], j);
    }

    let inverseBindMatrices;
    if (glSkin.inverseBindMatrices !== undefined) {
      inverseBindMatrices = reader.readFloat32(glSkin.inverseBindMatrices);
    } else {
      inverseBindMatrices = new Float32Array(jointCount * 16);
      for (let j = 0; j < jointCount; j++) {
        inverseBindMatrices[j * 16 + 0] = 1;
        inverseBindMatrices[j * 16 + 5] = 1;
        inverseBindMatrices[j * 16 + 10] = 1;
        inverseBindMatrices[j * 16 + 15] = 1;
      }
    }

    // Primary skinned mesh node's inverse worldMatrix (so object.matrix * jointMatrix = jointWorld * IBM)
    const meshNodeIdx = skinPrimaryMeshNode.get(si);
    const meshNode = meshNodeIdx !== undefined ? nodes[meshNodeIdx] : null;
    const invMeshMatrix = meshNode && !isNearIdentityMatrix(meshNode.worldMatrix)
      ? invertMat4(meshNode.worldMatrix)
      : null;

    // Detect non-skin parent worldMatrix for skeleton roots (so createSkeleton(skin.joints) reproduces exact world pose)
    let firstRootParentWorld = null;
    let allRootsShareParent = true;
    let firstRootParentIdx = -2;

    const joints = new Array(jointCount);
    const jointNames = new Array(jointCount);
    const jointMatrices = new Float32Array(jointCount * 16);
    const tmpJointMat = new Float32Array(16);

    for (let j = 0; j < jointCount; j++) {
      const ni = jointNodeIndices[j];
      const n = nodes[ni];
      const jName = n?.name ?? `node_${ni}`;
      jointNames[j] = jName;
      const rawParent = n ? n.parent : -1;
      const parentJointIdx = rawParent >= 0 && nodeToSkinJoint.has(rawParent)
        ? nodeToSkinJoint.get(rawParent)
        : -1;

      let parentWorldMatrix = null;
      if (parentJointIdx < 0) {
        if (firstRootParentIdx === -2) {
          firstRootParentIdx = rawParent;
          if (rawParent >= 0 && nodes[rawParent] && !isNearIdentityMatrix(nodes[rawParent].worldMatrix)) {
            firstRootParentWorld = new Float32Array(nodes[rawParent].worldMatrix);
          }
        } else if (rawParent !== firstRootParentIdx) {
          allRootsShareParent = false;
        }
        if (rawParent >= 0 && nodes[rawParent] && !isNearIdentityMatrix(nodes[rawParent].worldMatrix)) {
          parentWorldMatrix = new Float32Array(nodes[rawParent].worldMatrix);
        }
      }

      const desc = {
        index: j,
        name: jName,
        parent: parentJointIdx,
        pos: n ? [n.translation[0], n.translation[1], n.translation[2]] : [0, 0, 0],
        rot: n ? [n.rotation[0], n.rotation[1], n.rotation[2], n.rotation[3]] : [0, 0, 0, 1],
        scale: n ? [n.scale[0], n.scale[1], n.scale[2]] : [1, 1, 1],
        nodeIndex: ni,
        inverseBindMatrix: inverseBindMatrices.subarray(j * 16, j * 16 + 16),
      };
      if (parentWorldMatrix) desc.parentWorldMatrix = parentWorldMatrix;
      joints[j] = desc;

      // Compute glTF 2.0 rest-pose skinning matrix: inv(meshWorld) * jointWorld * IBM
      const ibmSlice = inverseBindMatrices.subarray(j * 16, j * 16 + 16);
      if (n) {
        mat4.multiply(n.worldMatrix, ibmSlice, tmpJointMat);
      } else {
        tmpJointMat.set(ibmSlice);
      }
      if (invMeshMatrix) {
        mat4.multiply(invMeshMatrix, tmpJointMat, jointMatrices.subarray(j * 16, j * 16 + 16));
      } else {
        jointMatrices.set(tmpJointMat, j * 16);
      }
    }

    const rootMatrix = allRootsShareParent ? firstRootParentWorld : null;
    // Attach non-enumerable metadata onto `joints` array so `createSkeleton(asset.skins[0].joints)`
    // automatically preserves rootMatrix & invMeshMatrix without changing array enumeration or types.
    Object.defineProperties(joints, {
      _rootMatrix: { value: rootMatrix, enumerable: false, configurable: true },
      _invMeshMatrix: { value: invMeshMatrix, enumerable: false, configurable: true },
    });

    const skinObj = {
      index: si,
      name: glSkin.name ?? `skin_${si}`,
      skeletonRoot: glSkin.skeleton ?? null,
      jointNodeIndices,
      joints,
      jointNames,
      jointCount,
      inverseBindMatrices,
      jointMatrices,
      initialJointMatrices: jointMatrices,
      rootMatrix,
      invMeshMatrix,
    };
    Object.defineProperty(skinObj, 'skeleton', {
      enumerable: false,
      configurable: true,
      get() { return this.skeletonRoot; },
      set(v) { this.skeletonRoot = v; },
    });
    return skinObj;
  });

  // 7. Parse Animations — GLTF-5 / ANIM-01 / DOC-1 (emits ready-to-bind AnimationClips with target, stride, _pathCode, _interpCode, sampleTrack)
  const animations = (json.animations ?? []).map((glAnim, ai) => {
    const samplers = glAnim.samplers ?? [];
    const channels = glAnim.channels ?? [];
    const tracks = [];
    let duration = 0;

    for (const ch of channels) {
      if (!ch.target || ch.target.node === undefined || !ch.target.path) continue;
      const sampler = samplers[ch.sampler];
      if (!sampler || sampler.input === undefined || sampler.output === undefined) continue;

      const path = ch.target.path;
      const pathCode = TRACK_PATH_CODE[path];
      if (pathCode === undefined) {
        warnOnce(`anim_path_${path}`, `Skipping unsupported animation channel path "${path}".`);
        continue;
      }

      const times = reader.readFloat32(sampler.input);
      const values = reader.readFloat32(sampler.output);
      for (let k = 0; k < times.length; k++) {
        if (times[k] > duration) duration = times[k];
      }

      const interpolation = (sampler.interpolation ?? 'LINEAR').toUpperCase();
      const interpCode = TRACK_INTERP_CODE[interpolation] ?? 0;
      const mult = interpCode === 2 ? 3 : 1;
      let stride;
      if (pathCode === 0 || pathCode === 2) stride = 3;
      else if (pathCode === 1) stride = 4;
      else stride = times.length > 0 ? Math.max(1, Math.round(values.length / (times.length * mult))) : 0;

      const targetNodeName = nodes[ch.target.node]?.name ?? `node_${ch.target.node}`;
      tracks.push({
        target: targetNodeName,
        targetNode: ch.target.node,
        targetNodeName,
        path,
        interpolation,
        times,
        values,
        stride,
        _pathCode: pathCode,
        _interpCode: interpCode,
      });
    }

    return {
      index: ai,
      name: glAnim.name ?? `animation_${ai}`,
      duration,
      tracks,
      sampleTrack(trackOrIndex, time, out = null, outOff = 0) {
        const tr = typeof trackOrIndex === 'number' ? tracks[trackOrIndex] : trackOrIndex;
        if (!tr) return out;
        return sampleGltfTrack(tr, time, out, outOff);
      },
    };
  });

  // 8. Parse optional KHR_lights_punctual and Cameras
  const punctualDefs = json.extensions?.KHR_lights_punctual?.lights ?? [];
  const cameras = (json.cameras ?? []).map((cam, ci) => ({
    index: ci,
    name: cam.name ?? `camera_${ci}`,
    type: cam.type,
    perspective: cam.perspective ?? null,
    orthographic: cam.orthographic ?? null,
  }));

  // 9. Populate ready-to-render Gelatin scene from active glTF scene roots
  const defaultSceneIdx = json.scene ?? 0;
  const glScenes = Array.isArray(json.scenes) && json.scenes.length > 0
    ? json.scenes
    : [{ name: 'default', nodes: nodes.filter((n) => n.parent < 0).map((n) => n.index) }];

  const activeSceneDef = glScenes[defaultSceneIdx] ?? glScenes[0];
  // GLTF-18: leave scene.environment undefined unless opts.environment is explicitly passed
  const scene = createCompatibleScene({
    environment: opts.environment,
    materials,
    skins,
    animations,
    textures,
    images,
    nodes,
  });

  const usedObjIds = new Set();
  function allocUniqueId(base) {
    let candidate = base;
    let suffix = 1;
    while (usedObjIds.has(candidate)) {
      candidate = `${base}_${suffix++}`;
    }
    usedObjIds.add(candidate);
    return candidate;
  }

  const processedNodes = new Set();
  function collectSceneRoot(startIdx) {
    const stack = [startIdx];
    while (stack.length > 0) {
      const nodeIdx = stack.pop();
      if (nodeIdx < 0 || nodeIdx >= nodes.length || processedNodes.has(nodeIdx)) continue;
      processedNodes.add(nodeIdx);
      const node = nodes[nodeIdx];

      // KHR_lights_punctual on node
      const lightRef = node.extensions?.KHR_lights_punctual?.light;
      if (lightRef !== undefined && punctualDefs[lightRef]) {
        const def = punctualDefs[lightRef];
        const wm = node.worldMatrix;
        // glTF lights point down local -Z
        const dir = [-wm[8], -wm[9], -wm[10]];
        const dirLen = Math.hypot(dir[0], dir[1], dir[2]) || 1;
        const lType = def.type ?? 'point';
        const lIntensity = def.intensity ?? 1.0;
        const hasExplicitRange = def.range !== undefined && def.range !== null;
        // GLTF-20: derive a generous physically-based range when KHR_lights_punctual omits `range` (infinite by spec)
        const derivedRange = hasExplicitRange
          ? def.range
          : (lType === 'directional' ? 1e6 : Math.max(45, Math.sqrt(Math.max(1, lIntensity) / 0.005)));
        const lightObj = {
          id: def.name ?? node.name,
          type: lType,
          color: def.color ? [...def.color] : [1, 1, 1],
          intensity: lIntensity,
          range: derivedRange,
          pos: [wm[12], wm[13], wm[14]],
          direction: [dir[0] / dirLen, dir[1] / dirLen, dir[2] / dirLen],
          spot: def.spot ?? null,
          nodeIndex: nodeIdx,
        };
        Object.defineProperty(lightObj, '_explicitRange', { value: hasExplicitRange, enumerable: false, configurable: true });
        scene.addLight(lightObj);
      }

      // Mesh on node (either EXT_mesh_gpu_instancing scatter/objects OR regular renderable object)
      if (node.meshIndex !== null && meshes[node.meshIndex]) {
        const glMesh = meshes[node.meshIndex];
        const gpuInst = node.extensions?.EXT_mesh_gpu_instancing;

        if (gpuInst && gpuInst.attributes) {
          const instAttrs = gpuInst.attributes;
          const tData = instAttrs.TRANSLATION !== undefined ? reader.readFloat32(instAttrs.TRANSLATION) : null;
          const rData = instAttrs.ROTATION !== undefined ? reader.readFloat32(instAttrs.ROTATION) : null;
          const sData = instAttrs.SCALE !== undefined ? reader.readFloat32(instAttrs.SCALE) : null;

          const instCount = tData
            ? (tData.length / 3) | 0
            : rData
              ? (rData.length / 4) | 0
              : sData
                ? (sData.length / 3) | 0
                : 0;

          if (instCount > 0) {
            const hasNodeTransform = !isNearIdentityMatrix(node.worldMatrix);
            const worldTranslations = new Float32Array(instCount * 3);
            const worldRotations = new Float32Array(instCount * 4);
            const worldScales = new Float32Array(instCount * 3);
            const worldMatricesList = new Array(instCount);
            const tmpLocal = new Float32Array(16);
            let allUniformPositive = true;

            for (let k = 0; k < instCount; k++) {
              let pos = tData ? [tData[k * 3], tData[k * 3 + 1], tData[k * 3 + 2]] : [0, 0, 0];
              let quat = rData ? normalizeQuat([rData[k * 4], rData[k * 4 + 1], rData[k * 4 + 2], rData[k * 4 + 3]]) : [0, 0, 0, 1];
              let scl = sData ? [sData[k * 3], sData[k * 3 + 1], sData[k * 3 + 2]] : [1, 1, 1];

              const instWorld = new Float32Array(16);
              if (hasNodeTransform) {
                mat4.fromTRS(pos, [0, 0, 0], scl, quat, tmpLocal);
                mat4.multiply(node.worldMatrix, tmpLocal, instWorld);
                const dec = decomposeMatrix(instWorld);
                pos = dec.translation;
                quat = dec.rotation;
                scl = dec.scale;
              } else {
                mat4.fromTRS(pos, [0, 0, 0], scl, quat, instWorld);
              }
              worldMatricesList[k] = instWorld;

              worldTranslations[k * 3] = pos[0];
              worldTranslations[k * 3 + 1] = pos[1];
              worldTranslations[k * 3 + 2] = pos[2];
              worldRotations[k * 4] = quat[0];
              worldRotations[k * 4 + 1] = quat[1];
              worldRotations[k * 4 + 2] = quat[2];
              worldRotations[k * 4 + 3] = quat[3];
              worldScales[k * 3] = scl[0];
              worldScales[k * 3 + 1] = scl[1];
              worldScales[k * 3 + 2] = scl[2];

              if (allUniformPositive) {
                const maxS = Math.max(1, Math.abs(scl[0]), Math.abs(scl[1]), Math.abs(scl[2]));
                if (
                  scl[0] < 0 || scl[1] < 0 || scl[2] < 0 ||
                  Math.abs(scl[0] - scl[1]) > 1e-4 * maxS ||
                  Math.abs(scl[1] - scl[2]) > 1e-4 * maxS
                ) {
                  allUniformPositive = false;
                }
              }
            }

            if (allUniformPositive) {
              for (let pi = 0; pi < glMesh.primitives.length; pi++) {
                const prim = glMesh.primitives[pi];
                const records = new Array(instCount);
                for (let k = 0; k < instCount; k++) {
                  records[k] = {
                    pos: [worldTranslations[k * 3], worldTranslations[k * 3 + 1], worldTranslations[k * 3 + 2]],
                    quat: [worldRotations[k * 4], worldRotations[k * 4 + 1], worldRotations[k * 4 + 2], worldRotations[k * 4 + 3]],
                    scale: worldScales[k * 3],
                    materialId: prim.materialIndex,
                    archetypeId: pi,
                    seed: k & 0xffff,
                  };
                }
                const compact32 = packCompactScatter(records);
                const scatterId = allocUniqueId(
                  glMesh.primitives.length > 1 ? `${node.name}_scatter_${pi}` : `${node.name}_scatter`,
                );
                scene.addScatter(scatterId, prim.mesh, prim.materialIndex, compact32, instCount, {
                  nodeIndex: nodeIdx,
                  instanceTransforms: {
                    translations: worldTranslations,
                    rotations: worldRotations,
                    scales: worldScales,
                  },
                });
              }
            } else {
              // GLTF-26: non-uniform or negative per-instance scales require full 4x4 matrices (GPU auto-instances them)
              for (let pi = 0; pi < glMesh.primitives.length; pi++) {
                const prim = glMesh.primitives[pi];
                for (let k = 0; k < instCount; k++) {
                  const pos = [worldTranslations[k * 3], worldTranslations[k * 3 + 1], worldTranslations[k * 3 + 2]];
                  const quat = [worldRotations[k * 4], worldRotations[k * 4 + 1], worldRotations[k * 4 + 2], worldRotations[k * 4 + 3]];
                  const scl = [worldScales[k * 3], worldScales[k * 3 + 1], worldScales[k * 3 + 2]];
                  const baseName = glMesh.primitives.length > 1 ? `${node.name}_p${pi}_i${k}` : `${node.name}_i${k}`;
                  const objId = allocUniqueId(baseName);
                  const entry = scene.add(objId, prim.mesh, prim.materialIndex, {
                    name: baseName,
                    pos,
                    rot: quatToEuler(quat),
                    scale: scl,
                    quat,
                    matrix: worldMatricesList[k],
                    nodeIndex: nodeIdx,
                    meshIndex: node.meshIndex,
                    primitiveIndex: prim.primitiveIndex,
                    skinIndex: node.skinIndex,
                  });
                  if (node.weights) entry.morphWeights = new Float32Array(node.weights);
                  else if (prim.mesh.morphWeights) entry.morphWeights = new Float32Array(prim.mesh.morphWeights);
                }
              }
            }
          }
        } else {
          const worldDec = decomposeMatrix(node.worldMatrix);
          const worldRot = quatToEuler(worldDec.rotation);

          for (let pi = 0; pi < glMesh.primitives.length; pi++) {
            const prim = glMesh.primitives[pi];
            const baseName = glMesh.primitives.length > 1 ? `${node.name}_p${pi}` : node.name;
            const objId = allocUniqueId(baseName);
            const entry = scene.add(objId, prim.mesh, prim.materialIndex, {
              name: baseName,
              pos: worldDec.translation,
              rot: worldRot,
              scale: worldDec.scale,
              quat: worldDec.rotation,
              matrix: new Float32Array(node.worldMatrix),
              nodeIndex: nodeIdx,
              meshIndex: node.meshIndex,
              primitiveIndex: prim.primitiveIndex,
              skinIndex: node.skinIndex,
            });
            if (node.weights) entry.morphWeights = new Float32Array(node.weights);
            else if (prim.mesh.morphWeights) entry.morphWeights = new Float32Array(prim.mesh.morphWeights);
          }
        }
      }

      const ch = node.children;
      for (let c = ch.length - 1; c >= 0; c--) {
        stack.push(ch[c]);
      }
    }
  }

  for (const rootIdx of (activeSceneDef?.nodes ?? [])) {
    collectSceneRoot(rootIdx);
  }

  return {
    asset: json.asset ?? { version: '2.0' },
    scene,
    objects: scene.objects,
    meshes,
    materials: scene.materials,
    nodes,
    skins,
    animations,
    textures,
    images,
    scatterLayers: scene.scatterLayers,
    lights: scene.lights,
    cameras,
    warnings,
    extensionsUsed,
    extensionsRequired,
    json,
  };
}

function isGLBBytes(bytes) {
  if (bytes.byteLength < 12) return false;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, 4);
  return dv.getUint32(0, true) === GLB_MAGIC;
}

function isJsonGltfBytes(bytes) {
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

function deriveBaseUrl(input) {
  if (typeof Response !== 'undefined' && input instanceof Response) {
    if (input.url) return deriveBaseUrl(input.url);
    return { baseUrl: null, isNodeLocal: false };
  }
  if (input instanceof URL) {
    if (input.protocol === 'blob:' || input.protocol === 'data:') return { baseUrl: null, isNodeLocal: false };
    return { baseUrl: new URL('./', input).href, isNodeLocal: input.protocol === 'file:' && isNodeRuntime() };
  }
  if (typeof input === 'string') {
    if (/^(data:|blob:)/i.test(input)) return { baseUrl: null, isNodeLocal: false };
    if (/^https?:/i.test(input)) {
      return { baseUrl: new URL('./', input).href, isNodeLocal: false };
    }
    if (/^file:/i.test(input)) {
      return { baseUrl: new URL('./', input).href, isNodeLocal: isNodeRuntime() };
    }
    if (isNodeRuntime()) {
      const idx = Math.max(input.lastIndexOf('/'), input.lastIndexOf('\\'));
      return { baseUrl: idx >= 0 ? input.slice(0, idx + 1) : '.', isNodeLocal: true };
    }
    if (typeof location !== 'undefined' && location.href) {
      try {
        return { baseUrl: new URL('./', new URL(input, location.href)).href, isNodeLocal: false };
      } catch {}
    }
    const slash = input.lastIndexOf('/');
    return { baseUrl: slash >= 0 ? input.slice(0, slash + 1) : '', isNodeLocal: false };
  }
  return { baseUrl: null, isNodeLocal: false };
}

async function fetchExternalResourceBytes(uri, baseUrl, isNodeLocal) {
  if (typeof uri !== 'string' || uri.length === 0) return null;
  if (uri.startsWith('data:')) {
    const d = decodeDataUri(uri);
    return { bytes: d.bytes, mimeType: d.mimeType };
  }

  const isAbsoluteHttp = /^(https?:|blob:)/i.test(uri);
  const isFileUrl = /^file:/i.test(uri);

  if (isFileUrl && isNodeRuntime()) {
    const fsSpec = 'node:fs/promises';
    const urlSpec = 'node:url';
    const [{ readFile }, { fileURLToPath }] = await Promise.all([
      import(/* @vite-ignore */ fsSpec),
      import(/* @vite-ignore */ urlSpec),
    ]);
    const buf = await readFile(fileURLToPath(new URL(uri)));
    return { bytes: toUint8View(buf), mimeType: detectImageMimeType(toUint8View(buf), uri, null) };
  }

  if (isAbsoluteHttp) {
    if (typeof fetch !== 'function') return null;
    const res = await fetch(uri);
    if (!res.ok) throw new Error(`Failed to fetch external glTF resource "${uri}" (${res.status})`);
    const u8 = new Uint8Array(await res.arrayBuffer());
    const ct = res.headers?.get?.('content-type')?.split(';')[0]?.trim() || null;
    return { bytes: u8, mimeType: ct || detectImageMimeType(u8, uri, null) };
  }

  if (!baseUrl) return null;

  const baseIsFileUrl = /^file:/i.test(baseUrl);
  const baseIsHttp = /^(https?:|blob:)/i.test(baseUrl);

  if ((isNodeLocal || baseIsFileUrl) && !baseIsHttp && isNodeRuntime()) {
    const fsSpec = 'node:fs/promises';
    const pathSpec = 'node:path';
    const urlSpec = 'node:url';
    const [{ readFile }, pathMod] = await Promise.all([
      import(/* @vite-ignore */ fsSpec),
      import(/* @vite-ignore */ pathSpec),
    ]);
    let baseDir = baseUrl;
    if (baseIsFileUrl) {
      const { fileURLToPath } = await import(/* @vite-ignore */ urlSpec);
      baseDir = fileURLToPath(new URL(baseUrl));
    }
    const targetPath = pathMod.resolve(baseDir, decodeURIComponent(uri));
    const buf = await readFile(targetPath);
    const u8 = toUint8View(buf);
    return { bytes: u8, mimeType: detectImageMimeType(u8, uri, null) };
  }

  if (typeof fetch === 'function') {
    let resolvedUrl;
    try {
      resolvedUrl = new URL(uri, baseUrl).href;
    } catch {
      resolvedUrl = baseUrl.endsWith('/') ? `${baseUrl}${uri}` : `${baseUrl}/${uri}`;
    }
    const res = await fetch(resolvedUrl);
    if (!res.ok) throw new Error(`Failed to fetch external glTF resource "${resolvedUrl}" (${res.status})`);
    const u8 = new Uint8Array(await res.arrayBuffer());
    const ct = res.headers?.get?.('content-type')?.split(';')[0]?.trim() || null;
    return { bytes: u8, mimeType: ct || detectImageMimeType(u8, uri, null) };
  }

  return null;
}

function extractGLB(input) {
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

function gltfNeedsAsyncDecode(json, assetOrNull, opts) {
  if (typeof opts.dracoDecoder === 'function') {
    for (const m of (json.meshes ?? [])) {
      for (const p of (m.primitives ?? [])) {
        if (p.extensions?.KHR_draco_mesh_compression) return true;
      }
    }
  }
  if (assetOrNull) {
    for (const img of assetOrNull.images) {
      if (!img.rgba && img.ktx2) {
        if (img.ktx2.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB) return true;
        if ((img.ktx2.needsTranscoder || img.ktx2.compressed) && typeof opts.ktx2Transcoder === 'function') return true;
      }
    }
  }
  return false;
}

async function decodeAsyncKtx2Images(asset, opts) {
  let warnedKtx2 = false;
  for (const img of asset.images) {
    if (!img.ktx2 || img.rgba) continue;
    const rawBytes = img._rawBytes ?? img.bytes;
    const needZlib = img.ktx2.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB;
    const needTranscode = (img.ktx2.needsTranscoder || img.ktx2.compressed) && typeof opts.ktx2Transcoder === 'function';

    if (rawBytes && (needZlib || needTranscode)) {
      const decoded = await parseKTX2(rawBytes, opts);
      img.width = decoded.width;
      img.height = decoded.height;
      img.srgb = decoded.srgb;
      img.ktx2 = decoded;
      if (decoded.rgba) {
        img.rgba = decoded.rgba;
        img.bytes = rawBytes;
      }
    }

    // GLTF-12: if KTX2 still has no RGBA pixels (e.g. BasisU/BC7/ETC2/ASTC without ktx2Transcoder),
    // warn clearly naming ktx2Transcoder and avoid handing raw KTX2 bytes to createImageBitmap!
    if (!img.rgba) {
      const fmtDesc = img.ktx2.basisFormat ?? img.ktx2.gpuFormat ?? `vkFormat=${img.ktx2.vkFormat}`;
      const msg = `KTX2 image[${img.index}] ("${img.name}", ${fmtDesc}) has no decoded RGBA pixels; pass opts.ktx2Transcoder to decode compressed KTX2 textures.`;
      if (!asset.warnings.includes(msg)) asset.warnings.push(msg);
      if (!warnedKtx2) {
        console.warn(`[Gelatin4/gltf] ${msg}`);
        warnedKtx2 = true;
      }
      img.bytes = null;
    }

    for (const tex of asset.textures) {
      if (tex.imageIndex === img.index) {
        tex.width = img.width;
        tex.height = img.height;
        tex.srgb = img.srgb;
        tex.ktx2 = img.ktx2;
        if (img.rgba) {
          tex.rgba = img.rgba;
          if (img.bytes) tex.bytes = img.bytes;
        } else {
          tex.bytes = null;
        }
      }
    }
  }
  return asset;
}

/**
 * Asynchronously parse a glTF 2.0 JSON document + binary buffers, supporting external
 * `buffer.uri` / `image.uri` fetching (via `opts.baseUrl` or absolute URIs), async
 * KTX2 Zlib inflation, optional `opts.ktx2Transcoder` (BasisLZ/UASTC), and optional
 * `opts.dracoDecoder` (`KHR_draco_mesh_compression`) in addition to `EXT_meshopt_compression`
 * and `KHR_mesh_quantization`.
 *
 * @param {object} json
 * @param {Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView} [binBuffers=[]]
 * @param {object} [opts={}]
 */
export async function loadGLTF(json, binBuffers = [], opts = {}) {
  const inputBins = Array.isArray(binBuffers)
    ? [...binBuffers]
    : (binBuffers ? [binBuffers] : []);
  const baseUrl = opts.baseUrl ?? null;
  const isNodeLocal = Boolean(opts._isNodeLocal ?? (typeof baseUrl === 'string' && !/^(https?:|blob:|data:)/i.test(baseUrl) && isNodeRuntime()));

  // GLTF-7: asynchronously fetch any unresolved external buffers referenced by buffer.uri
  const glBuffers = json?.buffers ?? [];
  for (let i = 0; i < glBuffers.length; i++) {
    if (inputBins[i] !== undefined && inputBins[i] !== null) continue;
    if (opts.buffers && opts.buffers[i]) continue;
    const bDesc = glBuffers[i];
    if (!bDesc || typeof bDesc.uri !== 'string' || bDesc.uri.startsWith('data:')) continue;
    if (bDesc.extensions?.EXT_meshopt_compression?.fallback) continue;
    const fetched = await fetchExternalResourceBytes(bDesc.uri, baseUrl, isNodeLocal);
    if (fetched) inputBins[i] = fetched.bytes;
  }

  // GLTF-7: asynchronously fetch any external images referenced by image.uri (absolute/blob or relative to baseUrl)
  const glImages = json?.images ?? [];
  let resolvedImages = null;
  for (let i = 0; i < glImages.length; i++) {
    const img = glImages[i];
    if (!img || img.bufferView !== undefined || typeof img.uri !== 'string' || img.uri.startsWith('data:')) continue;
    try {
      const fetched = await fetchExternalResourceBytes(img.uri, baseUrl, isNodeLocal);
      if (fetched) {
        if (!resolvedImages) resolvedImages = new Map();
        resolvedImages.set(i, fetched);
      }
    } catch (err) {
      console.warn(`[Gelatin4/gltf] Failed to load external image[${i}] ("${img.uri}"): ${err.message}`);
    }
  }

  let parseOpts = { ...opts, _deferKtx2Warning: true };
  if (resolvedImages) parseOpts._resolvedImages = resolvedImages;

  if (typeof opts.dracoDecoder === 'function') {
    const resolvedBuffers = resolveGltfBuffers(json, inputBins, parseOpts);
    const reader = createAccessorReader(json, resolvedBuffers);
    const predecoded = new Map();
    const glMeshes = json.meshes ?? [];
    for (let mi = 0; mi < glMeshes.length; mi++) {
      const prims = glMeshes[mi]?.primitives ?? [];
      for (let pi = 0; pi < prims.length; pi++) {
        const prim = prims[pi];
        const dracoExt = prim?.extensions?.KHR_draco_mesh_compression;
        if (!dracoExt) continue;
        const slice = reader.getBufferViewSlice(dracoExt.bufferView);
        const decoded = await opts.dracoDecoder(slice.bytes, dracoExt, prim, json);
        if (decoded) predecoded.set(`${mi}:${pi}`, decoded);
      }
    }
    if (predecoded.size > 0) {
      parseOpts._predecodedDraco = predecoded;
    }
  }

  const asset = parseGLTF(json, inputBins, parseOpts);
  return decodeAsyncKtx2Images(asset, opts);
}

/**
 * Synchronously parse a GLB 2.0 binary container from an ArrayBuffer or ArrayBufferView.
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @param {object} [opts={}]
 */
export function parseGLB(input, opts = {}) {
  const { json, binChunks } = extractGLB(input);
  return parseGLTF(json, binChunks, opts);
}

/**
 * Load a GLB 2.0 binary or `.gltf` JSON asset from an ArrayBuffer, ArrayBufferView (Uint8Array),
 * file path string, URL, Blob, or Response.
 *
 * - For GLB binary inputs (ArrayBuffer / ArrayBufferView): parses synchronously when no async
 *   KTX2 Zlib/transcoder or async Draco decoder is required (always works with `await`).
 * - For `.gltf` JSON, string / URL / Blob / Response inputs (or async KTX2/Draco): returns a Promise.
 *
 * @param {ArrayBuffer | ArrayBufferView | string | URL | Blob | Response} input
 * @param {object} [opts={}]
 */
export function loadGLB(input, opts = {}) {
  if (input && typeof input.then === 'function') {
    return input.then((resolved) => loadGLB(resolved, opts));
  }
  if (input instanceof ArrayBuffer || ArrayBuffer.isView(input)) {
    const bytes = toUint8View(input);
    // GLTF-7: detect JSON .gltf bytes when not GLB magic
    if (!isGLBBytes(bytes) && isJsonGltfBytes(bytes)) {
      const json = JSON.parse(textDecoder.decode(bytes));
      return loadGLTF(json, [], opts);
    }
    const { json, binChunks } = extractGLB(bytes);
    if (gltfNeedsAsyncDecode(json, null, opts)) {
      return loadGLTF(json, binChunks, opts);
    }
    const asset = parseGLTF(json, binChunks, { ...opts, _deferKtx2Warning: true });
    if (gltfNeedsAsyncDecode(json, asset, opts)) {
      return decodeAsyncKtx2Images(asset, opts);
    }
    // Finalize any untranscoded KTX2 warnings synchronously for GLB binary inputs
    for (const img of asset.images) {
      if (img.ktx2 && !img.rgba) {
        const fmtDesc = img.ktx2.basisFormat ?? img.ktx2.gpuFormat ?? `vkFormat=${img.ktx2.vkFormat}`;
        const msg = `KTX2 image[${img.index}] ("${img.name}", ${fmtDesc}) has no decoded RGBA pixels; pass opts.ktx2Transcoder to decode compressed KTX2 textures.`;
        asset.warnings.push(msg);
        console.warn(`[Gelatin4/gltf] ${msg}`);
        img.bytes = null;
        for (const tex of asset.textures) {
          if (tex.imageIndex === img.index) tex.bytes = null;
        }
      }
    }
    return asset;
  }

  return (async () => {
    let rawBin;
    let derived = deriveBaseUrl(input);
    if (typeof Blob !== 'undefined' && input instanceof Blob) {
      rawBin = await input.arrayBuffer();
    } else if (typeof Response !== 'undefined' && input instanceof Response) {
      if (!input.ok) throw new Error(`Failed to load GLB (${input.status} ${input.statusText})`);
      rawBin = await input.arrayBuffer();
    } else if (typeof input === 'string' || input instanceof URL) {
      const str = input instanceof URL ? input.href : input;

      if (str.startsWith('data:')) {
        rawBin = decodeDataUri(str).bytes;
      } else {
        const isHttpLike = /^(https?:|blob:)/i.test(str);
        if (!isHttpLike && isNodeRuntime()) {
          // Dynamic specifier prevents browser bundlers from resolving Node builtins statically.
          const fsSpec = 'node:fs/promises';
          const urlSpec = 'node:url';
          const { readFile } = await import(/* @vite-ignore */ fsSpec);
          let filePath = input;
          if (input instanceof URL || str.startsWith('file:')) {
            const { fileURLToPath } = await import(/* @vite-ignore */ urlSpec);
            filePath = fileURLToPath(input instanceof URL ? input : new URL(str));
          }
          rawBin = await readFile(filePath);
        } else if (typeof fetch === 'function') {
          const res = await fetch(input);
          if (!res.ok) throw new Error(`Failed to fetch GLB "${str}" (${res.status})`);
          if (res.url) derived = deriveBaseUrl(res.url);
          rawBin = await res.arrayBuffer();
        } else {
          throw new Error(`Cannot load GLB from "${str}" in this runtime`);
        }
      }
    } else {
      throw new TypeError('loadGLB expects ArrayBuffer, ArrayBufferView, file path string, URL, Blob, or Response');
    }

    const rawBytes = toUint8View(rawBin);
    const loadOpts = opts.baseUrl !== undefined
      ? opts
      : { ...opts, baseUrl: derived.baseUrl, _isNodeLocal: derived.isNodeLocal };

    // GLTF-7: parse as JSON .gltf when bytes start with '{' instead of GLB magic
    if (!isGLBBytes(rawBytes) && isJsonGltfBytes(rawBytes)) {
      const json = JSON.parse(textDecoder.decode(rawBytes));
      return loadGLTF(json, [], loadOpts);
    }

    const { json, binChunks } = extractGLB(rawBytes);
    return loadGLTF(json, binChunks, loadOpts);
  })();
}

// ============================================================================
// glTF 2.0 / GLB Binary Exporter: exportGLB
// ============================================================================

class BinaryBufferBuilder {
  constructor() {
    this.chunks = [];
    this.byteLength = 0;
    this.bufferViews = [];
    this.accessors = [];
  }

  align(alignment = 4) {
    const rem = this.byteLength % alignment;
    if (rem !== 0) {
      const pad = alignment - rem;
      this.chunks.push(new Uint8Array(pad));
      this.byteLength += pad;
    }
  }

  appendRawBytes(u8, alignment = 4) {
    this.align(alignment);
    const byteOffset = this.byteLength;
    const copy = new Uint8Array(u8.byteLength);
    copy.set(u8);
    this.chunks.push(copy);
    this.byteLength += copy.byteLength;
    return { byteOffset, byteLength: copy.byteLength };
  }

  appendTypedArray(typedArray, alignment = 4) {
    this.align(alignment);
    const byteOffset = this.byteLength;
    const byteLength = typedArray.byteLength;
    let bytes;
    if (IS_LITTLE_ENDIAN) {
      bytes = new Uint8Array(byteLength);
      bytes.set(new Uint8Array(typedArray.buffer, typedArray.byteOffset, byteLength));
    } else {
      bytes = new Uint8Array(byteLength);
      const dv = new DataView(bytes.buffer);
      const bpe = typedArray.BYTES_PER_ELEMENT;
      for (let i = 0; i < typedArray.length; i++) {
        const o = i * bpe;
        if (typedArray instanceof Float32Array) dv.setFloat32(o, typedArray[i], true);
        else if (typedArray instanceof Uint32Array) dv.setUint32(o, typedArray[i], true);
        else if (typedArray instanceof Uint16Array) dv.setUint16(o, typedArray[i], true);
        else if (typedArray instanceof Int16Array) dv.setInt16(o, typedArray[i], true);
        else if (typedArray instanceof Int8Array) dv.setInt8(o, typedArray[i]);
        else dv.setUint8(o, typedArray[i]);
      }
    }
    this.chunks.push(bytes);
    this.byteLength += byteLength;
    return { byteOffset, byteLength };
  }

  addBufferViewFromBytes(u8, { target = undefined, name = undefined, align = 4 } = {}) {
    const { byteOffset, byteLength } = this.appendRawBytes(u8, align);
    const bv = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    if (name) bv.name = name;
    const idx = this.bufferViews.length;
    this.bufferViews.push(bv);
    return idx;
  }

  addAccessor(typedArray, {
    componentType,
    type,
    target = undefined,
    normalized = false,
    includeMinMax = false,
    name = undefined,
  }) {
    const numComps = TYPE_COMPONENTS[type];
    const count = Math.floor(typedArray.length / numComps);
    const { byteOffset, byteLength } = this.appendTypedArray(typedArray, 4);

    const bv = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    const bvIdx = this.bufferViews.length;
    this.bufferViews.push(bv);

    const acc = {
      bufferView: bvIdx,
      componentType,
      count,
      type,
    };
    if (normalized) acc.normalized = true;
    if (name) acc.name = name;

    if (includeMinMax && count > 0) {
      const min = new Array(numComps).fill(Infinity);
      const max = new Array(numComps).fill(-Infinity);
      for (let i = 0; i < count; i++) {
        const base = i * numComps;
        for (let c = 0; c < numComps; c++) {
          const v = typedArray[base + c];
          if (v < min[c]) min[c] = v;
          if (v > max[c]) max[c] = v;
        }
      }
      acc.min = min;
      acc.max = max;
    }

    const idx = this.accessors.length;
    this.accessors.push(acc);
    return idx;
  }

  finalize() {
    this.align(4);
    const out = new Uint8Array(this.byteLength);
    let off = 0;
    for (const chunk of this.chunks) {
      out.set(chunk, off);
      off += chunk.byteLength;
    }
    return out;
  }
}

function flattenInverseBindMatrices(ibmInput, jointCount) {
  if (!ibmInput) return null;
  if (ibmInput instanceof Float32Array) return ibmInput;
  if (Array.isArray(ibmInput)) {
    if (ibmInput.length > 0 && (Array.isArray(ibmInput[0]) || ArrayBuffer.isView(ibmInput[0]))) {
      const out = new Float32Array(ibmInput.length * 16);
      for (let i = 0; i < ibmInput.length; i++) {
        out.set(ibmInput[i], i * 16);
      }
      return out;
    }
    return Float32Array.from(ibmInput);
  }
  if (ArrayBuffer.isView(ibmInput)) {
    return new Float32Array(ibmInput);
  }
  if (jointCount > 0) {
    const out = new Float32Array(jointCount * 16);
    for (let j = 0; j < jointCount; j++) {
      out[j * 16] = out[j * 16 + 5] = out[j * 16 + 10] = out[j * 16 + 15] = 1;
    }
    return out;
  }
  return null;
}

function writeTransformToGltfNode(glNode, { pos, rot, quat, scale, matrix }, forceTRS = false) {
  let t = pos ? [pos[0], pos[1], pos[2]] : null;
  let r = quat ? normalizeQuat(quat) : (rot ? normalizeQuat(eulerToQuat(rot[0], rot[1], rot[2])) : null);
  let s = scale ? [scale[0], scale[1], scale[2]] : null;

  if (matrix) {
    const trsMat = mat4.fromTRS(t ?? [0, 0, 0], [0, 0, 0], s ?? [1, 1, 1], r ?? [0, 0, 0, 1]);
    if (!t && !r && !s || !matricesClose(matrix, trsMat, 1e-4)) {
      const dec = decomposeMatrix(matrix);
      const recon = mat4.fromTRS(dec.translation, [0, 0, 0], dec.scale, dec.rotation);
      if (!forceTRS && !matricesClose(matrix, recon, 1e-4)) {
        if (!isNearIdentityMatrix(matrix)) {
          glNode.matrix = Array.from(matrix);
        }
        return;
      }
      t = dec.translation;
      r = dec.rotation;
      s = dec.scale;
    }
  }

  if (t && !isNearVec3(t, 0, 0, 0)) glNode.translation = [t[0], t[1], t[2]];
  if (r && !isNearIdentityQuat(r)) glNode.rotation = [r[0], r[1], r[2], r[3]];
  if (s && !isNearVec3(s, 1, 1, 1)) glNode.scale = [s[0], s[1], s[2]];
}

/**
 * Export a Gelatin 4 scene (from `createScene` or `loadGLB`) OR `{ objects, materials, skins, animations }`
 * into a spec-compliant, 4-byte-aligned GLB 2.0 binary `Uint8Array`.
 *
 * @param {object} sceneOrAsset
 * @param {object} [opts={}]
 * @returns {Uint8Array}
 */
export function exportGLB(sceneOrAsset, opts = {}) {
  if (!sceneOrAsset || typeof sceneOrAsset !== 'object') {
    throw new TypeError('exportGLB requires a Gelatin scene or asset descriptor');
  }

  // Unwrap loadGLB() result or accept bare mesh / scene descriptor
  const src = sceneOrAsset.scene && Array.isArray(sceneOrAsset.scene.objects)
    ? sceneOrAsset.scene
    : sceneOrAsset;

  const isBareMesh = Boolean(src.positions && !Array.isArray(src.objects));
  const inputObjects = isBareMesh
    ? [{ id: src.name ?? 'mesh_0', mesh: src, materialIndex: 0 }]
    : (src.objects ?? []);
  const inputMaterials = Array.isArray(src.materials) ? [...src.materials] : [];
  const inputSkins = Array.isArray(src.skins) ? [...src.skins] : (Array.isArray(sceneOrAsset.skins) ? [...sceneOrAsset.skins] : []);
  const inputAnimations = Array.isArray(src.animations) ? [...src.animations] : (Array.isArray(sceneOrAsset.animations) ? [...sceneOrAsset.animations] : []);
  const inputTextures = Array.isArray(src.textures) ? [...src.textures] : (Array.isArray(sceneOrAsset.textures) ? [...sceneOrAsset.textures] : []);
  const inputNodes = Array.isArray(src.nodes) ? src.nodes : (Array.isArray(sceneOrAsset.nodes) ? sceneOrAsset.nodes : null);
  const inputScatter = Array.isArray(src.scatterLayers) ? src.scatterLayers : (Array.isArray(src.scatters) ? src.scatters : []);
  const inputLights = Array.isArray(src.lights) ? src.lights : (Array.isArray(sceneOrAsset.lights) ? sceneOrAsset.lights : []);
  const inputCameras = Array.isArray(src.cameras) ? src.cameras : (Array.isArray(sceneOrAsset.cameras) ? sceneOrAsset.cameras : []);

  const builder = new BinaryBufferBuilder();
  const extensionsUsed = new Set();

  // 1. Export embedded & inline textures/images (GLTF-13, GLTF-21)
  const glImages = [];
  const glTextures = [];
  const glSamplers = [];
  const imageBytesCache = new Map();
  const inlineTexCache = new Map();
  const textureIndexRemap = new Map();

  function addTextureFromRawBytes(rawBytes, mimeType, { name = undefined, sampler = undefined, cacheKey = undefined } = {}) {
    const u8 = toUint8View(rawBytes);
    const resolvedMime = mimeType ?? detectImageMimeType(u8, undefined, 'image/png');
    const isKtx2Img = resolvedMime === 'image/ktx2' || isKTX2(u8);
    const isWebpImg = resolvedMime === 'image/webp';
    const isAvifImg = resolvedMime === 'image/avif';

    const key = cacheKey ?? u8;
    let imgIdx = imageBytesCache.get(key);
    if (imgIdx === undefined) {
      const bvIdx = builder.addBufferViewFromBytes(u8, { align: 4 });
      imgIdx = glImages.length;
      const imgEntry = {
        bufferView: bvIdx,
        mimeType: isKtx2Img ? 'image/ktx2' : resolvedMime,
      };
      if (name) imgEntry.name = name;
      glImages.push(imgEntry);
      imageBytesCache.set(key, imgIdx);
    }

    let texEntry;
    if (isKtx2Img) {
      texEntry = { extensions: { KHR_texture_basisu: { source: imgIdx } } };
      extensionsUsed.add('KHR_texture_basisu');
    } else if (isWebpImg) {
      texEntry = { extensions: { EXT_texture_webp: { source: imgIdx } } };
      extensionsUsed.add('EXT_texture_webp');
    } else if (isAvifImg) {
      texEntry = { extensions: { EXT_texture_avif: { source: imgIdx } } };
      extensionsUsed.add('EXT_texture_avif');
    } else {
      texEntry = { source: imgIdx };
    }
    if (name) texEntry.name = name;
    if (sampler && typeof sampler === 'object') {
      const sIdx = glSamplers.length;
      glSamplers.push({ ...sampler });
      texEntry.sampler = sIdx;
    }
    const newTexIdx = glTextures.length;
    glTextures.push(texEntry);
    return newTexIdx;
  }

  function resolveInlineTextureBytes(srcObj) {
    if (!srcObj || typeof srcObj !== 'object') return null;
    const rawBin = srcObj.bytes ?? srcObj._rawBytes ?? null;
    if (rawBin && (rawBin instanceof ArrayBuffer || ArrayBuffer.isView(rawBin)) && rawBin.byteLength > 0) {
      const u8 = toUint8View(rawBin);
      const mimeType = srcObj.mimeType ?? detectImageMimeType(u8, srcObj.uri, 'image/png');
      return { bytes: u8, mimeType, cacheKey: rawBin };
    }
    const rgbaBuf = srcObj.rgba ?? srcObj.data ?? null;
    if (rgbaBuf && srcObj.width > 0 && srcObj.height > 0) {
      const pngBytes = encodePNGRGBA8(srcObj.width, srcObj.height, rgbaBuf);
      return { bytes: pngBytes, mimeType: 'image/png', cacheKey: rgbaBuf };
    }
    const drawable = srcObj.bitmap ?? (isDrawableImage(srcObj) ? srcObj : (isDrawableImage(srcObj.image) ? srcObj.image : null));
    if (drawable) {
      const pngBytes = extractDrawableToPNG(drawable);
      if (pngBytes) {
        return { bytes: pngBytes, mimeType: 'image/png', cacheKey: drawable };
      }
      console.warn('[Gelatin4/gltf] exportGLB: unable to rasterize inline drawable texture (no 2D canvas available in this runtime).');
    }
    return null;
  }

  function embedInlineTexture(ref) {
    if (!ref || typeof ref !== 'object') return null;
    if (inlineTexCache.has(ref)) return inlineTexCache.get(ref);
    const resolved = resolveInlineTextureBytes(ref);
    if (!resolved) return null;
    if (inlineTexCache.has(resolved.cacheKey)) {
      const existing = inlineTexCache.get(resolved.cacheKey);
      inlineTexCache.set(ref, existing);
      return existing;
    }
    const newTexIdx = addTextureFromRawBytes(resolved.bytes, resolved.mimeType, {
      name: ref.textureName ?? ref.name,
      sampler: ref.sampler,
      cacheKey: resolved.cacheKey,
    });
    inlineTexCache.set(resolved.cacheKey, newTexIdx);
    inlineTexCache.set(ref, newTexIdx);
    return newTexIdx;
  }

  for (let i = 0; i < inputTextures.length; i++) {
    const tex = inputTextures[i];
    if (!tex) continue;
    const resolved = resolveInlineTextureBytes(tex);
    if (!resolved) continue;
    const newTexIdx = addTextureFromRawBytes(resolved.bytes, resolved.mimeType, {
      name: tex.name,
      sampler: tex.sampler,
      cacheKey: resolved.cacheKey,
    });
    textureIndexRemap.set(i, newTexIdx);
  }

  // 2. Collect & export materials (including inline object materials not in inputMaterials)
  const materialMap = new Map();
  const allMaterials = [];

  function registerMaterial(matObj) {
    if (!matObj || typeof matObj !== 'object') {
      if (allMaterials.length === 0) {
        allMaterials.push({ name: 'default', albedo: [1, 1, 1], metallic: 1, roughness: 1 });
      }
      return 0;
    }
    if (materialMap.has(matObj)) return materialMap.get(matObj);
    const idx = allMaterials.length;
    allMaterials.push(matObj);
    materialMap.set(matObj, idx);
    return idx;
  }

  for (const m of inputMaterials) registerMaterial(m);

  function resolveObjectMaterialIndex(obj) {
    if (typeof obj.materialIndex === 'number' && obj.materialIndex >= 0 && obj.materialIndex < allMaterials.length) {
      return obj.materialIndex;
    }
    if (typeof obj.material === 'number' && obj.material >= 0 && obj.material < allMaterials.length) {
      return obj.material;
    }
    if (obj.material && typeof obj.material === 'object') {
      return registerMaterial(obj.material);
    }
    return registerMaterial(null);
  }

  // Ensure every visible object & scatter material is registered before exporting glMaterials
  const objectMatIndices = inputObjects.map((obj) => (
    obj && (obj.visible !== false || opts.includeHidden) ? resolveObjectMaterialIndex(obj) : -1
  ));
  const scatterMatIndices = inputScatter.map(resolveObjectMaterialIndex);

  const glMaterials = allMaterials.map((m, i) => {
    // GLTF-19 & GLTF-21: read live fields first (not stale *Factor) and normalize [0..255] sRGB arrays
    const rawColor = m.baseColor ?? m.color ?? m.albedo ?? m.baseColorFactor;
    const rgb = parseLinearRGB(rawColor, [1, 1, 1], false);
    const fallbackAlpha = Array.isArray(m.baseColorFactor) && m.baseColorFactor.length >= 4
      ? Number(m.baseColorFactor[3])
      : 1.0;
    const alpha = m.opacity ?? m.alpha ?? fallbackAlpha;
    const baseColorFactor = [rgb[0], rgb[1], rgb[2], clamp01(alpha)];

    const metallicFactor = clamp01(m.metallic ?? m.metalness ?? m.metallicFactor ?? 0.0);
    const roughnessFactor = clamp01(m.roughness ?? m.roughnessFactor ?? 0.5);

    const pbr = {
      baseColorFactor,
      metallicFactor,
      roughnessFactor,
    };

    const remapTexInfo = (ref, extraKeys = [], fallbackUvScale = null) => {
      if (!ref || typeof ref !== 'object') return null;
      let mapped;
      if (ref.index !== undefined && textureIndexRemap.has(ref.index)) {
        mapped = textureIndexRemap.get(ref.index);
      } else {
        mapped = embedInlineTexture(ref);
      }
      if (mapped === undefined || mapped === null) return null;
      const out = { index: mapped };
      if (ref.texCoord) out.texCoord = ref.texCoord;
      for (const k of extraKeys) {
        if (ref[k] !== undefined) out[k] = ref[k];
      }
      // GLTF-10: preserve KHR_texture_transform on texture slots
      let uvTr = ref.uvTransform ?? ref.extensions?.KHR_texture_transform ?? null;
      if (!uvTr && fallbackUvScale !== null && fallbackUvScale !== undefined) {
        if (typeof fallbackUvScale === 'number' && Math.abs(fallbackUvScale - 1) > 1e-6) {
          uvTr = { scale: [fallbackUvScale, fallbackUvScale] };
        } else if (Array.isArray(fallbackUvScale) && (Math.abs((fallbackUvScale[0] ?? 1) - 1) > 1e-6 || Math.abs((fallbackUvScale[1] ?? 1) - 1) > 1e-6)) {
          uvTr = { scale: [fallbackUvScale[0] ?? 1, fallbackUvScale[1] ?? 1] };
        }
      }
      if (uvTr && !isIdentityUvTransform(uvTr)) {
        const khr = {};
        if (uvTr.offset && (Math.abs(uvTr.offset[0] ?? 0) > 1e-6 || Math.abs(uvTr.offset[1] ?? 0) > 1e-6)) {
          khr.offset = [uvTr.offset[0] ?? 0, uvTr.offset[1] ?? 0];
        }
        if (uvTr.scale && (Math.abs((uvTr.scale[0] ?? 1) - 1) > 1e-6 || Math.abs((uvTr.scale[1] ?? 1) - 1) > 1e-6)) {
          khr.scale = [uvTr.scale[0] ?? 1, uvTr.scale[1] ?? 1];
        }
        if (uvTr.rotation && Math.abs(uvTr.rotation) > 1e-6) {
          khr.rotation = uvTr.rotation;
        }
        if (Object.keys(khr).length > 0) {
          out.extensions = { KHR_texture_transform: khr };
          extensionsUsed.add('KHR_texture_transform');
        }
      }
      return out;
    };

    const bcTex = remapTexInfo(m.baseColorTexture ?? m.albedoTexture, [], m.uvScale);
    if (bcTex) pbr.baseColorTexture = bcTex;
    const mrTex = remapTexInfo(m.metallicRoughnessTexture ?? m.ormTexture, [], m.uvScale);
    if (mrTex) pbr.metallicRoughnessTexture = mrTex;

    const glMat = {
      name: m.name ?? m.id ?? `material_${i}`,
      pbrMetallicRoughness: pbr,
    };

    const nrmTex = remapTexInfo(m.normalTexture, ['scale'], m.uvScale);
    if (nrmTex) glMat.normalTexture = nrmTex;
    const occTex = remapTexInfo(m.occlusionTexture, ['strength'], m.uvScale);
    if (occTex) glMat.occlusionTexture = occTex;
    const emTex = remapTexInfo(m.emissiveTexture, [], m.uvScale);
    if (emTex) glMat.emissiveTexture = emTex;

    // GLTF-21: warn when unexportable procedural fieldGraph or procedural texture preset is present
    if (m.fieldGraph) {
      console.warn(`[Gelatin4/gltf] exportGLB: material "${glMat.name}" uses a procedural fieldGraph; exporting sampled PBR constants only.`);
    }
    const procTex = m.texture ?? m.textureLayer ?? m.pbrLayer;
    if (typeof procTex === 'string' && procTex !== '' && procTex !== 'none' && procTex !== 'solid' && !bcTex) {
      console.warn(`[Gelatin4/gltf] exportGLB: material "${glMat.name}" uses procedural texture preset "${procTex}"${m.uvScale ? ` (uvScale=${m.uvScale})` : ''}, which has no native glTF representation.`);
    }

    const matExtensions = {};

    // Emissive factor (+ KHR_materials_emissive_strength if HDR > 1)
    const emRgb = parseLinearRGB(m.emissive ?? m.emissiveFactor, [0, 0, 0], true);
    const emInt = m.emissiveIntensity ?? m.emissiveStrength ?? 1.0;
    const emScaled = [emRgb[0] * emInt, emRgb[1] * emInt, emRgb[2] * emInt];
    const maxEm = Math.max(emScaled[0], emScaled[1], emScaled[2]);
    if (maxEm > 1e-6) {
      if (maxEm > 1.0001) {
        glMat.emissiveFactor = [emScaled[0] / maxEm, emScaled[1] / maxEm, emScaled[2] / maxEm];
        matExtensions.KHR_materials_emissive_strength = { emissiveStrength: maxEm };
        extensionsUsed.add('KHR_materials_emissive_strength');
      } else {
        glMat.emissiveFactor = emScaled;
      }
    }

    // Alpha mode & cutoff (upgrade OPAQUE if user edited opacity < 1 or alphaCutoff > 0)
    const cutoffVal = m.alphaCutoff ?? m.alphaCutout ?? 0;
    let alphaMode = m.alphaMode
      ?? ((cutoffVal > 0 || m.layer === 'cutout') ? 'MASK'
      : (m.transparent || m.layer === 'wboit' || baseColorFactor[3] < 0.999) ? 'BLEND'
      : 'OPAQUE');
    if (alphaMode === 'OPAQUE') {
      if (m.transparent || baseColorFactor[3] < 0.999) alphaMode = 'BLEND';
      else if (cutoffVal > 0) alphaMode = 'MASK';
    }

    if (alphaMode !== 'OPAQUE') {
      glMat.alphaMode = alphaMode;
      if (alphaMode === 'MASK') {
        glMat.alphaCutoff = clamp01(cutoffVal > 0 ? cutoffVal : 0.5);
      }
    }

    if (m.doubleSided) glMat.doubleSided = true;

    // KHR_materials_transmission (GLTF-19: live field wins)
    const transmission = clamp01(m.transmission ?? m.transmissionFactor ?? 0.0);
    if (transmission > 0) {
      const trExt = { transmissionFactor: transmission };
      const trTex = remapTexInfo(m.transmissionTexture);
      if (trTex) trExt.transmissionTexture = trTex;
      matExtensions.KHR_materials_transmission = trExt;
      extensionsUsed.add('KHR_materials_transmission');
    }

    // KHR_materials_ior
    const ior = m.ior;
    if (typeof ior === 'number' && Number.isFinite(ior) && Math.abs(ior - 1.5) > 1e-5) {
      matExtensions.KHR_materials_ior = { ior };
      extensionsUsed.add('KHR_materials_ior');
    }

    // KHR_materials_volume (GLTF-14, GLTF-21: export thickness & inverse Beer-Lambert absorption)
    const thickness = m.thickness ?? m.thicknessFactor ?? 0;
    const absVec = Array.isArray(m.absorption ?? m.beerLambert) ? (m.absorption ?? m.beerLambert) : null;
    const hasAbsorption = Boolean(absVec && (absVec[0] > 1e-6 || absVec[1] > 1e-6 || absVec[2] > 1e-6));
    const hasExplicitAtten = Array.isArray(m.attenuationColor) || (typeof m.attenuationDistance === 'number' && Number.isFinite(m.attenuationDistance) && m.attenuationDistance > 0);
    const thickTex = remapTexInfo(m.thicknessTexture);
    if (thickness > 0 || hasAbsorption || hasExplicitAtten || thickTex) {
      const volExt = {};
      if (thickness > 0) volExt.thicknessFactor = thickness;
      if (thickTex) volExt.thicknessTexture = thickTex;
      if (hasAbsorption) {
        let preserved = false;
        if (Array.isArray(m.attenuationColor) && typeof m.attenuationDistance === 'number' && Number.isFinite(m.attenuationDistance) && m.attenuationDistance > 0) {
          const d = m.attenuationDistance;
          const ar = -Math.log(Math.max(1e-6, clamp01(m.attenuationColor[0]))) / d;
          const ag = -Math.log(Math.max(1e-6, clamp01(m.attenuationColor[1]))) / d;
          const ab = -Math.log(Math.max(1e-6, clamp01(m.attenuationColor[2]))) / d;
          if (Math.abs(ar - absVec[0]) < 1e-2 && Math.abs(ag - absVec[1]) < 1e-2 && Math.abs(ab - absVec[2]) < 1e-2) {
            volExt.attenuationColor = [
              clamp01(m.attenuationColor[0]),
              clamp01(m.attenuationColor[1]),
              clamp01(m.attenuationColor[2]),
            ];
            volExt.attenuationDistance = d;
            preserved = true;
          }
        }
        if (!preserved) {
          const ar = Math.max(0, Number(absVec[0]) || 0);
          const ag = Math.max(0, Number(absVec[1]) || 0);
          const ab = Math.max(0, Number(absVec[2]) || 0);
          const maxA = Math.max(ar, ag, ab);
          const d = maxA > 4 ? (4 / maxA) : 1.0;
          volExt.attenuationDistance = d;
          volExt.attenuationColor = [
            clamp01(Math.exp(-ar * d)),
            clamp01(Math.exp(-ag * d)),
            clamp01(Math.exp(-ab * d)),
          ];
        }
      } else if (hasExplicitAtten) {
        if (Array.isArray(m.attenuationColor)) {
          volExt.attenuationColor = [
            clamp01(m.attenuationColor[0]),
            clamp01(m.attenuationColor[1]),
            clamp01(m.attenuationColor[2]),
          ];
        }
        if (typeof m.attenuationDistance === 'number' && Number.isFinite(m.attenuationDistance) && m.attenuationDistance > 0) {
          volExt.attenuationDistance = m.attenuationDistance;
        }
      }
      matExtensions.KHR_materials_volume = volExt;
      extensionsUsed.add('KHR_materials_volume');
    }

    // KHR_materials_dispersion (GLTF-21, GLTF-23)
    if (typeof m.dispersion === 'number' && Number.isFinite(m.dispersion) && m.dispersion > 0) {
      matExtensions.KHR_materials_dispersion = { dispersion: m.dispersion };
      extensionsUsed.add('KHR_materials_dispersion');
    }

    // KHR_materials_anisotropy (GLTF-23)
    if (typeof m.anisotropy === 'number' && Number.isFinite(m.anisotropy) && m.anisotropy > 0) {
      const anisoExt = { anisotropyStrength: clamp01(m.anisotropy) };
      const anisoRot = m.anisoAngle ?? m.anisotropyRotation;
      if (typeof anisoRot === 'number' && Number.isFinite(anisoRot) && Math.abs(anisoRot) > 1e-6) {
        anisoExt.anisotropyRotation = anisoRot;
      }
      const anisoTex = remapTexInfo(m.anisotropyTexture);
      if (anisoTex) anisoExt.anisotropyTexture = anisoTex;
      matExtensions.KHR_materials_anisotropy = anisoExt;
      extensionsUsed.add('KHR_materials_anisotropy');
    }

    // KHR_materials_clearcoat (GLTF-19: live field wins)
    const clearcoat = clamp01(m.clearcoat ?? m.clearcoatFactor ?? 0.0);
    if (clearcoat > 0) {
      const ccExt = {
        clearcoatFactor: clearcoat,
        clearcoatRoughnessFactor: clamp01(m.clearcoatRoughness ?? m.clearcoatRoughnessFactor ?? 0.0),
      };
      const ccTex = remapTexInfo(m.clearcoatTexture);
      if (ccTex) ccExt.clearcoatTexture = ccTex;
      const ccRoughTex = remapTexInfo(m.clearcoatRoughnessTexture);
      if (ccRoughTex) ccExt.clearcoatRoughnessTexture = ccRoughTex;
      const ccNrmTex = remapTexInfo(m.clearcoatNormalTexture, ['scale']);
      if (ccNrmTex) ccExt.clearcoatNormalTexture = ccNrmTex;
      matExtensions.KHR_materials_clearcoat = ccExt;
      extensionsUsed.add('KHR_materials_clearcoat');
    }

    if (m.unlit) {
      matExtensions.KHR_materials_unlit = {};
      extensionsUsed.add('KHR_materials_unlit');
    }

    if (Object.keys(matExtensions).length > 0) {
      glMat.extensions = matExtensions;
    }
    return glMat;
  });

  // 3. Mesh primitive accessor packer (caches geometry accessors per mesh instance)
  const meshAccessorsCache = new Map();

  function buildPrimitiveFromMesh(mesh, materialIndex) {
    let cached = meshAccessorsCache.get(mesh);
    if (!cached) {
      const pos = mesh.positions instanceof Float32Array ? mesh.positions : new Float32Array(mesh.positions);
      const vertexCount = (pos.length / 3) | 0;
      const attributes = {};

      attributes.POSITION = builder.addAccessor(pos, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'VEC3',
        target: TARGET_ARRAY_BUFFER,
        includeMinMax: true,
      });

      if (mesh.normals && mesh.normals.length >= vertexCount * 3) {
        const nrm = mesh.normals instanceof Float32Array ? mesh.normals : new Float32Array(mesh.normals);
        attributes.NORMAL = builder.addAccessor(nrm, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC3',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      // GLTF-10: write unbaked _rawUvs when KHR_texture_transform was baked for GPU preview
      const uvSrc = (mesh._uvTransformBaked && mesh._rawUvs) ? mesh._rawUvs : mesh.uvs;
      if (uvSrc && uvSrc.length >= vertexCount * 2) {
        const uv = uvSrc instanceof Float32Array ? uvSrc : new Float32Array(uvSrc);
        attributes.TEXCOORD_0 = builder.addAccessor(uv, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC2',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.uvs1 && mesh.uvs1.length >= vertexCount * 2) {
        const uv1 = mesh.uvs1 instanceof Float32Array ? mesh.uvs1 : new Float32Array(mesh.uvs1);
        attributes.TEXCOORD_1 = builder.addAccessor(uv1, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC2',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.tangents && mesh.tangents.length >= vertexCount * 4) {
        const tan = mesh.tangents instanceof Float32Array ? mesh.tangents : new Float32Array(mesh.tangents);
        attributes.TANGENT = builder.addAccessor(tan, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC4',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.colors && mesh.colors.length >= vertexCount * 3) {
        const col = mesh.colors instanceof Float32Array ? mesh.colors : new Float32Array(mesh.colors);
        const colType = col.length >= vertexCount * 4 ? 'VEC4' : 'VEC3';
        attributes.COLOR_0 = builder.addAccessor(col, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: colType,
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.joints && mesh.joints.length >= vertexCount * 4) {
        const jnt = mesh.joints instanceof Uint16Array ? mesh.joints : Uint16Array.from(mesh.joints);
        attributes.JOINTS_0 = builder.addAccessor(jnt, {
          componentType: COMPONENT_TYPES.UNSIGNED_SHORT,
          type: 'VEC4',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.weights && mesh.weights.length >= vertexCount * 4) {
        const wgt = mesh.weights instanceof Float32Array ? mesh.weights : new Float32Array(mesh.weights);
        attributes.WEIGHTS_0 = builder.addAccessor(wgt, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC4',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      let indicesAccessor;
      if (mesh.indices && mesh.indices.length > 0) {
        let maxIdx = 0;
        for (let k = 0; k < mesh.indices.length; k++) {
          if (mesh.indices[k] > maxIdx) maxIdx = mesh.indices[k];
        }
        // Per glTF 2.0 spec, 0xFFFF (65535) is reserved as primitive restart in UNSIGNED_SHORT
        if (maxIdx < 65535) {
          const idx16 = mesh.indices instanceof Uint16Array ? mesh.indices : Uint16Array.from(mesh.indices);
          indicesAccessor = builder.addAccessor(idx16, {
            componentType: COMPONENT_TYPES.UNSIGNED_SHORT,
            type: 'SCALAR',
            target: TARGET_ELEMENT_ARRAY_BUFFER,
          });
        } else {
          const idx32 = mesh.indices instanceof Uint32Array ? mesh.indices : Uint32Array.from(mesh.indices);
          indicesAccessor = builder.addAccessor(idx32, {
            componentType: COMPONENT_TYPES.UNSIGNED_INT,
            type: 'SCALAR',
            target: TARGET_ELEMENT_ARRAY_BUFFER,
          });
        }
      }

      // GLTF-21: accept both `mesh.targets` (glTF importer) and `mesh.morphTargets` (hand-built)
      const rawTargets = (Array.isArray(mesh.targets) && mesh.targets.length > 0)
        ? mesh.targets
        : (Array.isArray(mesh.morphTargets) && mesh.morphTargets.length > 0 ? mesh.morphTargets : null);
      let targets = null;
      if (rawTargets) {
        targets = rawTargets.map((t) => {
          const gt = {};
          const pdSrc = t.positionDeltas ?? t.positions;
          if (pdSrc) {
            const pd = pdSrc instanceof Float32Array ? pdSrc : new Float32Array(pdSrc);
            gt.POSITION = builder.addAccessor(pd, {
              componentType: COMPONENT_TYPES.FLOAT,
              type: 'VEC3',
              target: TARGET_ARRAY_BUFFER,
              includeMinMax: true,
            });
          }
          const ndSrc = t.normalDeltas ?? t.normals;
          if (ndSrc) {
            const nd = ndSrc instanceof Float32Array ? ndSrc : new Float32Array(ndSrc);
            gt.NORMAL = builder.addAccessor(nd, {
              componentType: COMPONENT_TYPES.FLOAT,
              type: 'VEC3',
              target: TARGET_ARRAY_BUFFER,
            });
          }
          const tdSrc = t.tangentDeltas ?? t.tangents;
          if (tdSrc) {
            const td = tdSrc instanceof Float32Array ? tdSrc : new Float32Array(tdSrc);
            gt.TANGENT = builder.addAccessor(td, {
              componentType: COMPONENT_TYPES.FLOAT,
              type: 'VEC3',
              target: TARGET_ARRAY_BUFFER,
            });
          }
          return gt;
        });
      }

      let mode = PRIMITIVE_MODES.TRIANGLES;
      if (typeof mesh.primitiveMode === 'number') {
        mode = mesh.primitiveMode;
      } else if (mesh.topology === 'point-list') {
        mode = PRIMITIVE_MODES.POINTS;
      } else if (mesh.topology === 'line-list') {
        mode = PRIMITIVE_MODES.LINES;
      } else if (mesh.topology === 'line-strip') {
        mode = PRIMITIVE_MODES.LINE_STRIP;
      }

      cached = { attributes, indicesAccessor, targets, mode };
      meshAccessorsCache.set(mesh, cached);
    }

    const prim = {
      attributes: { ...cached.attributes },
      mode: cached.mode,
    };
    if (cached.indicesAccessor !== undefined) prim.indices = cached.indicesAccessor;
    if (materialIndex !== undefined && materialIndex !== null && materialIndex >= 0) prim.material = materialIndex;
    if (cached.targets) prim.targets = cached.targets;
    return prim;
  }

  // 4. Determine which node indices are targeted by animations (must use TRS, never `matrix`)
  const animatedNodeSet = new Set();
  for (const anim of inputAnimations) {
    for (const track of (anim.tracks ?? [])) {
      const tRef = track.targetNode ?? track.target;
      if (typeof tRef === 'number') animatedNodeSet.add(tRef);
    }
  }

  // 5. Build glTF Meshes & Nodes
  const glMeshes = [];
  const glNodes = [];
  const nodeNameToIndex = new Map();

  if (inputNodes && inputNodes.length > 0) {
    // Preserve exact node hierarchy & indices (crucial for skins & animation targetNode round-tripping!)
    const objectsByNode = new Map();
    const unattachedObjects = [];
    for (let i = 0; i < inputObjects.length; i++) {
      const obj = inputObjects[i];
      if (!obj || !obj.mesh) continue;
      if (obj.visible === false && !opts.includeHidden) {
        console.warn(`[Gelatin4/gltf] exportGLB: omitting hidden object "${obj.id ?? obj.name ?? i}" (visible: false; pass opts.includeHidden: true to export).`);
        continue;
      }
      if (typeof obj.nodeIndex === 'number' && obj.nodeIndex >= 0 && obj.nodeIndex < inputNodes.length) {
        if (!objectsByNode.has(obj.nodeIndex)) objectsByNode.set(obj.nodeIndex, []);
        objectsByNode.get(obj.nodeIndex).push({ obj, matIdx: objectMatIndices[i] });
      } else {
        unattachedObjects.push({ obj, matIdx: objectMatIndices[i] });
      }
    }

    for (let i = 0; i < inputNodes.length; i++) {
      const n = inputNodes[i];
      const glNode = {};
      if (n.name) {
        glNode.name = n.name;
        if (!nodeNameToIndex.has(n.name)) nodeNameToIndex.set(n.name, i);
      }
      if (Array.isArray(n.children) && n.children.length > 0) {
        glNode.children = [...n.children];
      }

      const nSkin = n.skinIndex ?? n.skin;
      const attached = objectsByNode.get(i);
      let useObjTransform = false;
      let attachedObj = null;
      const isRootNode = n.parent === null || n.parent === undefined || n.parent < 0;
      if (attached && attached.length > 0) {
        attachedObj = attached[0].obj;
        if (isRootNode && nSkin == null && attachedObj.skinIndex == null) {
          const objMat = attachedObj.matrix ?? (attachedObj.transform
            ? mat4.fromTRS(attachedObj.transform.pos, attachedObj.transform.rot, attachedObj.transform.scale, attachedObj.transform.quat)
            : null);
          if (objMat && !matricesClose(objMat, n.worldMatrix, 1e-4)) {
            useObjTransform = true;
          }
        }
      }

      if (useObjTransform && attachedObj) {
        writeTransformToGltfNode(
          glNode,
          {
            pos: attachedObj.transform?.pos,
            rot: attachedObj.transform?.rot,
            quat: attachedObj.transform?.quat,
            scale: attachedObj.transform?.scale,
            matrix: attachedObj.matrix,
          },
          animatedNodeSet.has(i),
        );
      } else {
        writeTransformToGltfNode(
          glNode,
          {
            pos: n.translation,
            quat: n.rotation,
            scale: n.scale,
            matrix: n.hasMatrix ? n.localMatrix : null,
          },
          animatedNodeSet.has(i),
        );
      }

      if (attached && attached.length > 0) {
        const primitives = attached.map(({ obj, matIdx }) => buildPrimitiveFromMesh(obj.mesh, matIdx));
        const glMesh = {
          name: n.name ?? attached[0].obj.id ?? `mesh_${glMeshes.length}`,
          primitives,
        };
        const mw = attached[0].obj.mesh.morphWeights;
        if (mw && mw.length > 0) glMesh.weights = Array.from(mw);
        const meshIdx = glMeshes.length;
        glMeshes.push(glMesh);
        glNode.mesh = meshIdx;

        const explicitSkin = attached[0].obj.skinIndex ?? nSkin;
        if (typeof explicitSkin === 'number' && explicitSkin >= 0) glNode.skin = explicitSkin;
      } else if (typeof nSkin === 'number' && nSkin >= 0) {
        glNode.skin = nSkin;
      }

      if (typeof n.camera === 'number' && n.camera >= 0) {
        glNode.camera = n.camera;
      }

      if (n.weights && n.weights.length > 0) {
        glNode.weights = Array.from(n.weights);
      }

      glNodes.push(glNode);
    }

    for (const { obj, matIdx } of unattachedObjects) {
      const prim = buildPrimitiveFromMesh(obj.mesh, matIdx);
      const glMesh = { name: obj.id ?? obj.name ?? `mesh_${glMeshes.length}`, primitives: [prim] };
      if (obj.mesh.morphWeights?.length) glMesh.weights = Array.from(obj.mesh.morphWeights);
      const meshIdx = glMeshes.length;
      glMeshes.push(glMesh);

      const nodeIdx = glNodes.length;
      const glNode = { name: obj.id ?? obj.name ?? `node_${nodeIdx}`, mesh: meshIdx };
      writeTransformToGltfNode(
        glNode,
        {
          pos: obj.transform?.pos,
          rot: obj.transform?.rot,
          quat: obj.transform?.quat,
          scale: obj.transform?.scale,
          matrix: obj.matrix,
        },
        animatedNodeSet.has(nodeIdx),
      );
      if (typeof obj.skinIndex === 'number' && obj.skinIndex >= 0) glNode.skin = obj.skinIndex;
      if (glNode.name && !nodeNameToIndex.has(glNode.name)) nodeNameToIndex.set(glNode.name, nodeIdx);
      glNodes.push(glNode);
    }
  } else {
    // Build glTF nodes directly from scene objects
    for (let i = 0; i < inputObjects.length; i++) {
      const obj = inputObjects[i];
      if (!obj || !obj.mesh) continue;
      if (obj.visible === false && !opts.includeHidden) {
        console.warn(`[Gelatin4/gltf] exportGLB: omitting hidden object "${obj.id ?? obj.name ?? i}" (visible: false; pass opts.includeHidden: true to export).`);
        continue;
      }

      const prim = buildPrimitiveFromMesh(obj.mesh, objectMatIndices[i]);
      const glMesh = { name: obj.id ?? obj.name ?? `mesh_${glMeshes.length}`, primitives: [prim] };
      if (obj.mesh.morphWeights?.length) glMesh.weights = Array.from(obj.mesh.morphWeights);
      const meshIdx = glMeshes.length;
      glMeshes.push(glMesh);

      const nodeIdx = glNodes.length;
      const glNode = {
        name: obj.id ?? obj.name ?? `node_${nodeIdx}`,
        mesh: meshIdx,
      };

      writeTransformToGltfNode(
        glNode,
        {
          pos: obj.transform?.pos,
          rot: obj.transform?.rot,
          quat: obj.transform?.quat,
          scale: obj.transform?.scale,
          matrix: obj.matrix,
        },
        animatedNodeSet.has(nodeIdx),
      );

      if (typeof obj.skinIndex === 'number' && obj.skinIndex >= 0) {
        glNode.skin = obj.skinIndex;
      } else if (typeof obj.skin === 'number' && obj.skin >= 0) {
        glNode.skin = obj.skin;
      } else if (obj.skin && typeof obj.skin === 'object') {
        let sIdx = inputSkins.indexOf(obj.skin);
        if (sIdx === -1) {
          sIdx = inputSkins.length;
          inputSkins.push(obj.skin);
        }
        glNode.skin = sIdx;
      } else if (obj.mesh.joints && inputSkins.length === 1) {
        glNode.skin = 0;
      }

      if (obj.morphWeights?.length) glNode.weights = Array.from(obj.morphWeights);
      if (glNode.name && !nodeNameToIndex.has(glNode.name)) nodeNameToIndex.set(glNode.name, nodeIdx);
      glNodes.push(glNode);
    }
  }

  // 6. Export scatter layers via EXT_mesh_gpu_instancing
  for (let s = 0; s < inputScatter.length; s++) {
    const sl = inputScatter[s];
    if (!sl || !sl.mesh) continue;
    let translations = sl.instanceTransforms?.translations ?? null;
    let rotations = sl.instanceTransforms?.rotations ?? null;
    let scales = sl.instanceTransforms?.scales ?? null;

    if (!translations) {
      const rawBuf = sl.compact32 ?? sl.records ?? sl.buffer;
      const recs = Array.isArray(rawBuf) ? rawBuf : unpackCompactScatterBuffer(rawBuf);
      const count = recs.length;
      if (count === 0) continue;
      translations = new Float32Array(count * 3);
      rotations = new Float32Array(count * 4);
      scales = new Float32Array(count * 3);
      for (let k = 0; k < count; k++) {
        const r = recs[k];
        const p = r.pos ?? [0, 0, 0];
        const q = r.quat ?? (r.rot ? eulerToQuat(r.rot[0], r.rot[1], r.rot[2]) : [0, 0, 0, 1]);
        const sc = r.scale ?? 1.0;
        translations[k * 3] = p[0]; translations[k * 3 + 1] = p[1]; translations[k * 3 + 2] = p[2];
        rotations[k * 4] = q[0]; rotations[k * 4 + 1] = q[1]; rotations[k * 4 + 2] = q[2]; rotations[k * 4 + 3] = q[3];
        scales[k * 3] = sc; scales[k * 3 + 1] = sc; scales[k * 3 + 2] = sc;
      }
    }

    const prim = buildPrimitiveFromMesh(sl.mesh, scatterMatIndices[s]);
    const meshIdx = glMeshes.length;
    glMeshes.push({ name: sl.id ?? `scatter_mesh_${s}`, primitives: [prim] });

    const instAttrs = {
      TRANSLATION: builder.addAccessor(
        translations instanceof Float32Array ? translations : new Float32Array(translations),
        { componentType: COMPONENT_TYPES.FLOAT, type: 'VEC3' },
      ),
    };
    if (rotations) {
      instAttrs.ROTATION = builder.addAccessor(
        rotations instanceof Float32Array ? rotations : new Float32Array(rotations),
        { componentType: COMPONENT_TYPES.FLOAT, type: 'VEC4' },
      );
    }
    if (scales) {
      instAttrs.SCALE = builder.addAccessor(
        scales instanceof Float32Array ? scales : new Float32Array(scales),
        { componentType: COMPONENT_TYPES.FLOAT, type: 'VEC3' },
      );
    }

    extensionsUsed.add('EXT_mesh_gpu_instancing');
    const nodeIdx = glNodes.length;
    const glNode = {
      name: sl.id ?? `scatter_${s}`,
      mesh: meshIdx,
      extensions: {
        EXT_mesh_gpu_instancing: { attributes: instAttrs },
      },
    };
    const hostParent = inputNodes?.[sl.nodeIndex]?.parent;
    if (
      typeof sl.nodeIndex === 'number' &&
      sl.nodeIndex >= 0 &&
      sl.nodeIndex < glNodes.length &&
      glNodes[sl.nodeIndex].mesh === undefined &&
      (!inputNodes || hostParent === null || hostParent === undefined || hostParent < 0)
    ) {
      // Instance transforms are stored in world space, so ensure the host scatter node is identity
      delete glNodes[sl.nodeIndex].translation;
      delete glNodes[sl.nodeIndex].rotation;
      delete glNodes[sl.nodeIndex].scale;
      delete glNodes[sl.nodeIndex].matrix;
      glNodes[sl.nodeIndex].mesh = meshIdx;
      glNodes[sl.nodeIndex].extensions = glNode.extensions;
    } else {
      glNodes.push(glNode);
      if (!nodeNameToIndex.has(glNode.name)) nodeNameToIndex.set(glNode.name, nodeIdx);
    }
  }

  // Helper to ensure referenced node indices exist (supports scenes created without explicit `scene.nodes`)
  function ensureNodeIndex(ref, fallbackNamePrefix = 'joint') {
    if (typeof ref === 'number' && Number.isInteger(ref) && ref >= 0) {
      while (glNodes.length <= ref) {
        const idx = glNodes.length;
        const name = `${fallbackNamePrefix}_${idx}`;
        glNodes.push({ name });
        if (!nodeNameToIndex.has(name)) nodeNameToIndex.set(name, idx);
      }
      return ref;
    }
    if (typeof ref === 'string') {
      if (nodeNameToIndex.has(ref)) return nodeNameToIndex.get(ref);
      const idx = glNodes.length;
      glNodes.push({ name: ref });
      nodeNameToIndex.set(ref, idx);
      return idx;
    }
    if (ref && typeof ref === 'object') {
      const idx = glNodes.length;
      const name = ref.name ?? `${fallbackNamePrefix}_${idx}`;
      const glNode = { name };
      const rotIsQuat = Array.isArray(ref.rot) || ArrayBuffer.isView(ref.rot) ? ref.rot.length === 4 : false;
      writeTransformToGltfNode(
        glNode,
        {
          pos: ref.translation ?? ref.pos,
          rot: rotIsQuat ? null : ref.rot,
          quat: ref.rotation ?? ref.quat ?? (rotIsQuat ? ref.rot : null),
          scale: ref.scale,
          matrix: ref.localMatrix ?? ref.matrix,
        },
        true,
      );
      glNodes.push(glNode);
      if (!nodeNameToIndex.has(name)) nodeNameToIndex.set(name, idx);
      return idx;
    }
    return null;
  }

  // 7. Export Skins (GLTF-22: reuse imported node indices & wire joint.parent -> children for hand-built rigs)
  const glSkins = [];
  const isImportedHierarchy = Boolean(inputNodes && inputNodes.length > 0);
  for (let si = 0; si < inputSkins.length; si++) {
    const skin = inputSkins[si];
    if (!skin || !Array.isArray(skin.joints) || skin.joints.length === 0) continue;

    const jointIndices = skin.joints.map((j, ji) => {
      let idx;
      if (isImportedHierarchy && j && typeof j === 'object' && typeof j.nodeIndex === 'number' && j.nodeIndex >= 0 && j.nodeIndex < glNodes.length) {
        idx = j.nodeIndex;
      } else if (isImportedHierarchy && Array.isArray(skin.jointNodeIndices) && typeof skin.jointNodeIndices[ji] === 'number' && skin.jointNodeIndices[ji] >= 0 && skin.jointNodeIndices[ji] < glNodes.length) {
        idx = skin.jointNodeIndices[ji];
      } else {
        idx = ensureNodeIndex(j, 'joint');
      }
      if (skin.jointNames?.[ji] && glNodes[idx] && (!glNodes[idx].name || glNodes[idx].name.startsWith('joint_'))) {
        glNodes[idx].name = skin.jointNames[ji];
        nodeNameToIndex.set(skin.jointNames[ji], idx);
      }
      return idx;
    });

    // Wire JointDescriptor.parent into glTF node `children` arrays so hierarchy is preserved (GLTF-22)
    if (!isImportedHierarchy) {
      for (let ji = 0; ji < skin.joints.length; ji++) {
        const j = skin.joints[ji];
        if (!j || typeof j !== 'object') continue;
        const pLocal = j.parent;
        if (typeof pLocal === 'number' && pLocal >= 0 && pLocal < jointIndices.length && pLocal !== ji) {
          const parentNodeIdx = jointIndices[pLocal];
          const childNodeIdx = jointIndices[ji];
          const pNode = glNodes[parentNodeIdx];
          if (pNode) {
            if (!Array.isArray(pNode.children)) pNode.children = [];
            if (!pNode.children.includes(childNodeIdx)) pNode.children.push(childNodeIdx);
          }
        }
      }
    }

    const glSkin = {
      name: skin.name ?? `skin_${si}`,
      joints: jointIndices,
    };

    const skelRef = skin.skeletonRoot ?? skin.skeleton;
    if (skelRef !== undefined && skelRef !== null && (typeof skelRef !== 'number' || skelRef >= 0)) {
      const skelIdx = (isImportedHierarchy && typeof skelRef === 'number' && skelRef < glNodes.length)
        ? skelRef
        : ensureNodeIndex(skelRef, 'skeleton');
      if (skelIdx !== null) glSkin.skeleton = skelIdx;
    }

    let rawIbm = skin.inverseBindMatrices;
    if (!rawIbm && skin.joints.every((j) => j && typeof j === 'object' && j.inverseBindMatrix)) {
      rawIbm = skin.joints.map((j) => j.inverseBindMatrix);
    }
    const ibm = flattenInverseBindMatrices(rawIbm, jointIndices.length);
    if (ibm && ibm.length >= jointIndices.length * 16) {
      glSkin.inverseBindMatrices = builder.addAccessor(ibm, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'MAT4',
      });
    }

    glSkins.push(glSkin);
  }

  // 8. Export Animations (GLTF-22: map hand-built joint-index targets through glSkins[0].joints)
  const glAnimations = [];
  for (let ai = 0; ai < inputAnimations.length; ai++) {
    const anim = inputAnimations[ai];
    if (!anim || !Array.isArray(anim.tracks) || anim.tracks.length === 0) continue;

    const samplers = [];
    const channels = [];

    for (const track of anim.tracks) {
      if (!track || !track.path || !track.times || !track.values) continue;
      let targetNodeIdx = null;
      if (typeof track.targetNode === 'number' && track.targetNode >= 0) {
        targetNodeIdx = ensureNodeIndex(track.targetNode, 'node');
      } else if (
        !isImportedHierarchy &&
        typeof track.target === 'number' &&
        track.path !== 'weights' &&
        glSkins.length > 0 &&
        track.target >= 0 &&
        track.target < glSkins[0].joints.length
      ) {
        targetNodeIdx = glSkins[0].joints[track.target];
      } else {
        targetNodeIdx = ensureNodeIndex(track.target ?? track.targetNodeName, 'node');
      }
      if (targetNodeIdx === null) continue;

      const times = track.times instanceof Float32Array ? track.times : Float32Array.from(track.times);
      const values = track.values instanceof Float32Array ? track.values : Float32Array.from(track.values);
      if (times.length === 0 || values.length === 0) continue;

      const valueType =
        track.path === 'rotation' ? 'VEC4'
          : track.path === 'weights' ? 'SCALAR'
          : 'VEC3';

      const inputAcc = builder.addAccessor(times, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'SCALAR',
        includeMinMax: true,
      });

      const outputAcc = builder.addAccessor(values, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: valueType,
      });

      const samplerIdx = samplers.length;
      samplers.push({
        input: inputAcc,
        interpolation: track.interpolation ?? 'LINEAR',
        output: outputAcc,
      });

      channels.push({
        sampler: samplerIdx,
        target: {
          node: targetNodeIdx,
          path: track.path,
        },
      });
    }

    if (channels.length > 0) {
      glAnimations.push({
        name: anim.name ?? `animation_${ai}`,
        channels,
        samplers,
      });
    }
  }

  // 9. Export optional KHR_lights_punctual lights (GLTF-20, GLTF-21: spot cones + direction rotation)
  const glLights = [];
  for (let li = 0; li < inputLights.length; li++) {
    const light = inputLights[li];
    if (!light) continue;
    const type = light.type ?? 'point';
    if (type !== 'directional' && type !== 'point' && type !== 'spot') continue;

    const lightDef = {
      name: light.id ?? light.name ?? `light_${li}`,
      type,
      color: parseLinearRGB(light.color, [1, 1, 1], false),
      intensity: light.intensity ?? 1.0,
    };
    if (light.range !== undefined && light.range !== null && light._explicitRange !== false) {
      lightDef.range = light.range;
    }
    if (type === 'spot') {
      const inner = light.spot?.innerConeAngle ?? light.innerCone ?? light.innerConeAngle;
      const outer = light.spot?.outerConeAngle ?? light.outerCone ?? light.outerConeAngle ?? light.angle;
      const spotObj = {};
      if (typeof inner === 'number' && Number.isFinite(inner)) spotObj.innerConeAngle = inner;
      if (typeof outer === 'number' && Number.isFinite(outer)) spotObj.outerConeAngle = outer;
      if (Object.keys(spotObj).length > 0) lightDef.spot = spotObj;
    }
    const lightIdx = glLights.length;
    glLights.push(lightDef);
    extensionsUsed.add('KHR_lights_punctual');

    const attachNode = typeof light.nodeIndex === 'number' && glNodes[light.nodeIndex]
      ? glNodes[light.nodeIndex]
      : null;
    if (attachNode) {
      attachNode.extensions = { ...(attachNode.extensions ?? {}), KHR_lights_punctual: { light: lightIdx } };
    } else {
      const lNode = {
        name: lightDef.name,
        extensions: { KHR_lights_punctual: { light: lightIdx } },
      };
      const pos = light.pos ?? light.position;
      if (pos) lNode.translation = [pos[0], pos[1], pos[2]];
      const dir = light.dir ?? light.direction;
      if ((type === 'spot' || type === 'directional') && Array.isArray(dir) && dir.length >= 3) {
        const q = quatFromNegZToDir(dir);
        if (!isNearIdentityQuat(q)) lNode.rotation = [q[0], q[1], q[2], q[3]];
      }
      glNodes.push(lNode);
    }
  }

  // 9b. Export optional cameras
  const glCameras = [];
  for (let ci = 0; ci < inputCameras.length; ci++) {
    const cam = inputCameras[ci];
    if (!cam) continue;
    if (cam.type === 'orthographic' && (cam.orthographic || (cam.xmag !== undefined && cam.ymag !== undefined))) {
      const o = cam.orthographic ?? cam;
      glCameras.push({
        ...(cam.name ? { name: cam.name } : {}),
        type: 'orthographic',
        orthographic: {
          xmag: o.xmag ?? 1,
          ymag: o.ymag ?? 1,
          znear: o.znear ?? 0.01,
          zfar: o.zfar ?? 1000,
        },
      });
    } else if (cam.type === 'perspective' || cam.perspective || cam.yfov !== undefined) {
      const p = cam.perspective ?? cam;
      const persp = {
        yfov: p.yfov ?? 0.7853981633974483,
        znear: p.znear ?? 0.01,
      };
      if (p.aspectRatio !== undefined && p.aspectRatio !== null) persp.aspectRatio = p.aspectRatio;
      if (p.zfar !== undefined && p.zfar !== null) persp.zfar = p.zfar;
      glCameras.push({
        ...(cam.name ? { name: cam.name } : {}),
        type: 'perspective',
        perspective: persp,
      });
    }
  }

  // 10. Determine scene root nodes (all nodes not referenced as a child of another node)
  const childSet = new Set();
  for (const n of glNodes) {
    if (Array.isArray(n.children)) {
      for (const c of n.children) childSet.add(c);
    }
  }
  const rootNodes = [];
  for (let i = 0; i < glNodes.length; i++) {
    if (!childSet.has(i)) rootNodes.push(i);
  }

  // 11. Assemble glTF 2.0 JSON + 4-byte-aligned GLB container
  const binBytes = builder.finalize();
  const gltf = {
    asset: {
      version: '2.0',
      generator: opts.generator ?? 'Gelatin 4 glTF 2.0 Exporter',
    },
    scene: 0,
    scenes: [{ name: opts.sceneName ?? 'Scene', nodes: rootNodes }],
  };

  if (glNodes.length > 0) gltf.nodes = glNodes;
  if (glMeshes.length > 0) gltf.meshes = glMeshes;
  if (glMaterials.length > 0) gltf.materials = glMaterials;
  if (glTextures.length > 0) gltf.textures = glTextures;
  if (glImages.length > 0) gltf.images = glImages;
  if (glSamplers.length > 0) gltf.samplers = glSamplers;
  if (glSkins.length > 0) gltf.skins = glSkins;
  if (glAnimations.length > 0) gltf.animations = glAnimations;
  if (glCameras.length > 0) gltf.cameras = glCameras;
  if (builder.accessors.length > 0) gltf.accessors = builder.accessors;
  if (builder.bufferViews.length > 0) gltf.bufferViews = builder.bufferViews;
  if (binBytes.byteLength > 0) gltf.buffers = [{ byteLength: binBytes.byteLength }];
  if (glLights.length > 0) {
    gltf.extensions = { KHR_lights_punctual: { lights: glLights } };
  }
  if (extensionsUsed.size > 0) {
    gltf.extensionsUsed = Array.from(extensionsUsed);
  }

  const jsonRaw = textEncoder.encode(JSON.stringify(gltf));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const jsonChunkLen = jsonRaw.byteLength + jsonPad;
  const hasBin = binBytes.byteLength > 0;
  const totalLen = 12 + 8 + jsonChunkLen + (hasBin ? 8 + binBytes.byteLength : 0);

  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);

  // 12-byte GLB header
  dv.setUint32(0, GLB_MAGIC, true);
  dv.setUint32(4, GLB_VERSION, true);
  dv.setUint32(8, totalLen, true);

  // JSON chunk (padded with 0x20 space per glTF 2.0 spec)
  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, GLB_CHUNK_JSON, true);
  out.set(jsonRaw, 20);
  for (let p = 0; p < jsonPad; p++) {
    out[20 + jsonRaw.byteLength + p] = 0x20;
  }

  // BIN chunk (already 4-byte aligned with 0x00 padding)
  if (hasBin) {
    const binOff = 20 + jsonChunkLen;
    dv.setUint32(binOff, binBytes.byteLength, true);
    dv.setUint32(binOff + 4, GLB_CHUNK_BIN, true);
    out.set(binBytes, binOff + 8);
  }

  return out;
}
