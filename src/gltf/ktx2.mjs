// @gelatin/engine/gltf/ktx2 — Zero-dependency, browser- and Node-22-safe native KTX2
// container parser, uncompressed RGBA8/RGB8/RG8/R8/RGBA16F decoder, Zlib supercompression
// inflater (via native DecompressionStream), optional BasisLZ/UASTC transcoder hook,
// and spec-compliant KTX2 RGBA8 encoder.

export const KTX2_MAGIC = new Uint8Array([
  0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a,
]);

export const KTX2_SUPERCOMPRESSION = Object.freeze({
  NONE: 0,
  BASIS_LZ: 1,
  ZSTANDARD: 2,
  ZLIB: 3,
});

export const KTX2_DF_MODEL = Object.freeze({
  RGBSDA: 1,
  ETC1S: 163,
  UASTC: 166,
});

export const KTX2_DF_TRANSFER = Object.freeze({
  UNSPECIFIED: 0,
  LINEAR: 1,
  SRGB: 2,
});

export const KTX2_VK_FORMATS = Object.freeze({
  UNDEFINED: 0,
  R8_UNORM: 9,
  R8G8_UNORM: 16,
  R8G8B8_UNORM: 23,
  R8G8B8_SRGB: 29,
  R8G8B8A8_UNORM: 37,
  R8G8B8A8_SRGB: 43,
  B8G8R8A8_UNORM: 44,
  B8G8R8A8_SRGB: 50,
  R16G16B16A16_SFLOAT: 97,
  BC1_RGB_UNORM_BLOCK: 131,
  BC1_RGB_SRGB_BLOCK: 132,
  BC1_RGBA_UNORM_BLOCK: 133,
  BC1_RGBA_SRGB_BLOCK: 134,
  BC3_UNORM_BLOCK: 137,
  BC3_SRGB_BLOCK: 138,
  BC7_UNORM_BLOCK: 145,
  BC7_SRGB_BLOCK: 146,
  ETC2_R8G8B8_UNORM_BLOCK: 147,
  ETC2_R8G8B8_SRGB_BLOCK: 148,
  ETC2_R8G8B8A1_UNORM_BLOCK: 149,
  ETC2_R8G8B8A1_SRGB_BLOCK: 150,
  ETC2_R8G8B8A8_UNORM_BLOCK: 151,
  ETC2_R8G8B8A8_SRGB_BLOCK: 152,
  ASTC_4x4_UNORM_BLOCK: 157,
  ASTC_4x4_SRGB_BLOCK: 158,
});

// [gpuFormat, srgb, compressed, decodeKind]
const VK_FORMAT_TABLE = new Map([
  [9, ['r8unorm', false, false, 'r8']],
  [16, ['rg8unorm', false, false, 'rg8']],
  [23, ['rgba8unorm', false, false, 'rgb8']],
  [29, ['rgba8unorm-srgb', true, false, 'rgb8']],
  [37, ['rgba8unorm', false, false, 'rgba8']],
  [43, ['rgba8unorm-srgb', true, false, 'rgba8']],
  [44, ['bgra8unorm', false, false, 'bgra8']],
  [50, ['bgra8unorm-srgb', true, false, 'bgra8']],
  [97, ['rgba16float', false, false, 'rgba16f']],
  [131, ['bc1-rgba-unorm', false, true, 'bc1-rgb']],
  [132, ['bc1-rgba-unorm-srgb', true, true, 'bc1-rgb']],
  [133, ['bc1-rgba-unorm', false, true, 'bc1-rgba']],
  [134, ['bc1-rgba-unorm-srgb', true, true, 'bc1-rgba']],
  [137, ['bc3-rgba-unorm', false, true, 'bc3']],
  [138, ['bc3-rgba-unorm-srgb', true, true, 'bc3']],
  [145, ['bc7-rgba-unorm', false, true, null]],
  [146, ['bc7-rgba-unorm-srgb', true, true, null]],
  [147, ['etc2-rgb8unorm', false, true, null]],
  [148, ['etc2-rgb8unorm-srgb', true, true, null]],
  [149, ['etc2-rgb8a1unorm', false, true, null]],
  [150, ['etc2-rgb8a1unorm-srgb', true, true, null]],
  [151, ['etc2-rgba8unorm', false, true, null]],
  [152, ['etc2-rgba8unorm-srgb', true, true, null]],
  [157, ['astc-4x4-unorm', false, true, null]],
  [158, ['astc-4x4-unorm-srgb', true, true, null]],
]);

const MAX_SIDE = 16384; // no GPU takes a larger 2D texture

const textDecoder = new TextDecoder('utf-8');

function toU8(input) {
  if (input instanceof Uint8Array && input.constructor === Uint8Array) return input;
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  throw new TypeError('ktx2: expected ArrayBuffer or ArrayBufferView');
}

function readU64LE(dv, offset) {
  const lo = dv.getUint32(offset, true);
  const hi = dv.getUint32(offset + 4, true);
  return lo + hi * 0x100000000;
}

function writeU64LE(dv, offset, value) {
  const lo = value >>> 0;
  const hi = Math.floor(value / 0x100000000) >>> 0;
  dv.setUint32(offset, lo, true);
  dv.setUint32(offset + 4, hi, true);
}

function float16ToFloat32(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const frac = h & 0x03ff;
  if (exp === 0) {
    return sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

function decodeBC1BlockColor(dv, off, forceOpaque4Color, allowPunchthroughAlpha, palR, palG, palB, palA) {
  const c0 = dv.getUint16(off, true);
  const c1 = dv.getUint16(off + 2, true);
  let r0 = (c0 >>> 11) & 31; r0 = (r0 << 3) | (r0 >>> 2);
  let g0 = (c0 >>> 5) & 63;  g0 = (g0 << 2) | (g0 >>> 4);
  let b0 = c0 & 31;          b0 = (b0 << 3) | (b0 >>> 2);
  let r1 = (c1 >>> 11) & 31; r1 = (r1 << 3) | (r1 >>> 2);
  let g1 = (c1 >>> 5) & 63;  g1 = (g1 << 2) | (g1 >>> 4);
  let b1 = c1 & 31;          b1 = (b1 << 3) | (b1 >>> 2);

  palR[0] = r0; palG[0] = g0; palB[0] = b0; palA[0] = 255;
  palR[1] = r1; palG[1] = g1; palB[1] = b1; palA[1] = 255;
  if (forceOpaque4Color || c0 > c1) {
    palR[2] = ((2 * r0 + r1 + 1) / 3) | 0;
    palG[2] = ((2 * g0 + g1 + 1) / 3) | 0;
    palB[2] = ((2 * b0 + b1 + 1) / 3) | 0;
    palA[2] = 255;
    palR[3] = ((r0 + 2 * r1 + 1) / 3) | 0;
    palG[3] = ((g0 + 2 * g1 + 1) / 3) | 0;
    palB[3] = ((b0 + 2 * b1 + 1) / 3) | 0;
    palA[3] = 255;
  } else {
    palR[2] = (r0 + r1) >>> 1;
    palG[2] = (g0 + g1) >>> 1;
    palB[2] = (b0 + b1) >>> 1;
    palA[2] = 255;
    palR[3] = 0; palG[3] = 0; palB[3] = 0;
    palA[3] = allowPunchthroughAlpha ? 0 : 255;
  }
}

function decodeBC1ToRGBA8(data, width, height, allowPunchthroughAlpha) {
  const bxCount = Math.max(1, (width + 3) >>> 2);
  const byCount = Math.max(1, (height + 3) >>> 2);
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const out = new Uint8Array(width * height * 4);
  const palR = new Uint8Array(4);
  const palG = new Uint8Array(4);
  const palB = new Uint8Array(4);
  const palA = new Uint8Array(4);

  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const off = (by * bxCount + bx) * 8;
      decodeBC1BlockColor(dv, off, false, allowPunchthroughAlpha, palR, palG, palB, palA);
      const bits = dv.getUint32(off + 4, true);
      for (let py = 0; py < 4; py++) {
        const y = (by << 2) + py;
        if (y >= height) break;
        for (let px = 0; px < 4; px++) {
          const x = (bx << 2) + px;
          if (x >= width) break;
          const idx = (bits >>> (((py << 2) + px) << 1)) & 3;
          const d = (y * width + x) << 2;
          out[d] = palR[idx];
          out[d + 1] = palG[idx];
          out[d + 2] = palB[idx];
          out[d + 3] = palA[idx];
        }
      }
    }
  }
  return out;
}

function decodeBC3ToRGBA8(data, width, height) {
  const bxCount = Math.max(1, (width + 3) >>> 2);
  const byCount = Math.max(1, (height + 3) >>> 2);
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const out = new Uint8Array(width * height * 4);
  const palR = new Uint8Array(4);
  const palG = new Uint8Array(4);
  const palB = new Uint8Array(4);
  const palA = new Uint8Array(4);
  const aPal = new Uint8Array(8);

  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const off = (by * bxCount + bx) * 16;
      const a0 = data[off];
      const a1 = data[off + 1];
      aPal[0] = a0;
      aPal[1] = a1;
      if (a0 > a1) {
        aPal[2] = ((6 * a0 + 1 * a1 + 3) / 7) | 0;
        aPal[3] = ((5 * a0 + 2 * a1 + 3) / 7) | 0;
        aPal[4] = ((4 * a0 + 3 * a1 + 3) / 7) | 0;
        aPal[5] = ((3 * a0 + 4 * a1 + 3) / 7) | 0;
        aPal[6] = ((2 * a0 + 5 * a1 + 3) / 7) | 0;
        aPal[7] = ((1 * a0 + 6 * a1 + 3) / 7) | 0;
      } else {
        aPal[2] = ((4 * a0 + 1 * a1 + 2) / 5) | 0;
        aPal[3] = ((3 * a0 + 2 * a1 + 2) / 5) | 0;
        aPal[4] = ((2 * a0 + 3 * a1 + 2) / 5) | 0;
        aPal[5] = ((1 * a0 + 4 * a1 + 2) / 5) | 0;
        aPal[6] = 0;
        aPal[7] = 255;
      }
      // 48-bit little-endian alpha index table across bytes off+2..off+7 (24 bits lo + 24 bits hi)
      const aLo = data[off + 2] | (data[off + 3] << 8) | (data[off + 4] << 16);
      const aHi = data[off + 5] | (data[off + 6] << 8) | (data[off + 7] << 16);

      decodeBC1BlockColor(dv, off + 8, true, false, palR, palG, palB, palA);
      const bits = dv.getUint32(off + 12, true);
      for (let py = 0; py < 4; py++) {
        const y = (by << 2) + py;
        if (y >= height) break;
        for (let px = 0; px < 4; px++) {
          const x = (bx << 2) + px;
          if (x >= width) break;
          const pIdx = (py << 2) + px;
          const cIdx = (bits >>> (pIdx << 1)) & 3;
          const alphaCode = pIdx < 8 ? ((aLo >>> (pIdx * 3)) & 7) : ((aHi >>> ((pIdx - 8) * 3)) & 7);
          const d = (y * width + x) << 2;
          out[d] = palR[cIdx];
          out[d + 1] = palG[cIdx];
          out[d + 2] = palB[cIdx];
          out[d + 3] = aPal[alphaCode];
        }
      }
    }
  }
  return out;
}

const PIXEL_BYTES = { rgba8: 4, bgra8: 4, rgb8: 3, rg8: 2, r8: 1, rgba16f: 8 };
const BLOCK_BYTES = { 'bc1-rgb': 8, 'bc1-rgba': 8, bc3: 16 };

function decodeUncompressedToRGBA8(data, width, height, decodeKind) {
  const pixelCount = width * height;
  const needed = BLOCK_BYTES[decodeKind]
    ? Math.ceil(width / 4) * Math.ceil(height / 4) * BLOCK_BYTES[decodeKind]
    : pixelCount * PIXEL_BYTES[decodeKind];
  if (data.byteLength < needed) {
    throw new Error(`Invalid KTX2: a ${width}x${height} ${decodeKind} image needs ${needed} bytes, the file has ${data.byteLength}`);
  }

  if (decodeKind === 'bc1-rgb') return decodeBC1ToRGBA8(data, width, height, false);
  if (decodeKind === 'bc1-rgba') return decodeBC1ToRGBA8(data, width, height, true);
  if (decodeKind === 'bc3') return decodeBC3ToRGBA8(data, width, height);

  if (decodeKind === 'rgba8') return data.slice(0, needed);

  const out = new Uint8Array(pixelCount * 4);

  if (decodeKind === 'bgra8') {
    for (let i = 0; i < pixelCount; i++) {
      const o = i << 2;
      out[o] = data[o + 2];
      out[o + 1] = data[o + 1];
      out[o + 2] = data[o];
      out[o + 3] = data[o + 3];
    }
    return out;
  }

  if (decodeKind === 'rgb8') {
    for (let i = 0; i < pixelCount; i++) {
      const s = i * 3;
      const d = i << 2;
      out[d] = data[s];
      out[d + 1] = data[s + 1];
      out[d + 2] = data[s + 2];
      out[d + 3] = 255;
    }
    return out;
  }

  if (decodeKind === 'rg8') {
    for (let i = 0; i < pixelCount; i++) {
      const s = i << 1;
      const d = i << 2;
      out[d] = data[s];
      out[d + 1] = data[s + 1];
      out[d + 2] = 0;
      out[d + 3] = 255;
    }
    return out;
  }

  if (decodeKind === 'r8') {
    for (let i = 0; i < pixelCount; i++) {
      const v = data[i];
      const d = i << 2;
      out[d] = v;
      out[d + 1] = v;
      out[d + 2] = v;
      out[d + 3] = 255;
    }
    return out;
  }

  if (decodeKind === 'rgba16f') {
    const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < pixelCount * 4; i++) {
      const f = float16ToFloat32(dv.getUint16(i << 1, true));
      const c = Number.isFinite(f) ? (f <= 0 ? 0 : f >= 1 ? 1 : f) : 0;
      out[i] = Math.round(c * 255);
    }
    return out;
  }
}

// Stops as soon as the data grows past `maxBytes`, the size the file claims for it.
async function inflateZlib(bytes, maxBytes) {
  if (typeof DecompressionStream !== 'function') {
    throw new Error('ktx2: Zlib supercompression requires DecompressionStream("deflate")');
  }
  const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate')).getReader();
  const chunks = [];
  let total = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      throw new Error(`Invalid KTX2: Zlib level inflates past its claimed ${maxBytes} bytes`);
    }
    chunks.push(value);
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function parseDFD(bytes, dv, offset, length) {
  if (!offset || length < 28 || offset + length > bytes.byteLength) {
    return null;
  }
  const totalSize = dv.getUint32(offset, true);
  const w0 = dv.getUint32(offset + 4, true);
  const w1 = dv.getUint32(offset + 8, true);
  const vendorId = w0 & 0x1ffff;
  const descriptorType = (w0 >>> 17) & 0x7fff;
  const versionNumber = w1 & 0xffff;
  const descriptorBlockSize = (w1 >>> 16) & 0xffff;

  const colorModel = bytes[offset + 12];
  const colorPrimaries = bytes[offset + 13];
  const transferFunction = bytes[offset + 14];
  const flags = bytes[offset + 15];
  const texelBlockDimension = [
    bytes[offset + 16] + 1,
    bytes[offset + 17] + 1,
    bytes[offset + 18] + 1,
    bytes[offset + 19] + 1,
  ];
  const bytesPlane = Array.from(bytes.subarray(offset + 20, offset + 28));

  const sampleCount = descriptorBlockSize >= 24 ? Math.floor((descriptorBlockSize - 24) / 16) : 0;
  const samples = [];
  for (let s = 0; s < sampleCount; s++) {
    const so = offset + 28 + s * 16;
    if (so + 16 > offset + length) break;
    samples.push({
      bitOffset: dv.getUint16(so, true),
      bitLength: bytes[so + 2] + 1,
      channelType: bytes[so + 3],
      sampleLower: dv.getUint32(so + 8, true),
      sampleUpper: dv.getUint32(so + 12, true),
    });
  }

  return {
    totalSize,
    vendorId,
    descriptorType,
    versionNumber,
    descriptorBlockSize,
    colorModel,
    colorPrimaries,
    transferFunction,
    flags,
    alphaPremultiplied: Boolean(flags & 1),
    texelBlockDimension,
    bytesPlane,
    samples,
  };
}

function parseKVD(bytes, dv, offset, length) {
  const kvd = {};
  if (!offset || !length || offset + length > bytes.byteLength) return kvd;
  let pos = offset;
  const end = offset + length;
  while (pos + 4 <= end) {
    const kvLen = dv.getUint32(pos, true);
    pos += 4;
    if (kvLen === 0 || pos + kvLen > end) break;
    const entry = bytes.subarray(pos, pos + kvLen);
    const nul = entry.indexOf(0);
    if (nul > 0) {
      const key = textDecoder.decode(entry.subarray(0, nul));
      const valBytes = entry.subarray(nul + 1);
      if (valBytes.length > 0 && valBytes[valBytes.length - 1] === 0) {
        kvd[key] = textDecoder.decode(valBytes.subarray(0, valBytes.length - 1));
      } else {
        kvd[key] = new Uint8Array(valBytes);
      }
    }
    pos += (kvLen + 3) & ~3;
  }
  return kvd;
}

/**
 * Check whether a binary buffer starts with the 12-byte KTX2 file identifier.
 *
 * @param {unknown} input
 * @returns {boolean}
 */
export function isKTX2(input) {
  if (!input) return false;
  let bytes;
  if (input instanceof Uint8Array) bytes = input;
  else if (ArrayBuffer.isView(input)) bytes = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  else if (input instanceof ArrayBuffer) bytes = new Uint8Array(input);
  else return false;
  if (bytes.byteLength < 12) return false;
  for (let i = 0; i < 12; i++) {
    if (bytes[i] !== KTX2_MAGIC[i]) return false;
  }
  return true;
}

/**
 * Synchronously parse a KTX2 container header, level index, DFD, KVD, and (when
 * uncompressed with supercompressionScheme === 0) decode mip 0 to RGBA8.
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 */
export function parseKTX2Sync(input) {
  const bytes = toU8(input);
  if (bytes.byteLength < 80 || !isKTX2(bytes)) {
    throw new Error('Invalid KTX2: missing magic identifier or truncated 80-byte header');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const vkFormat = dv.getUint32(12, true);
  const typeSize = dv.getUint32(16, true);
  const pixelWidth = dv.getUint32(20, true);
  const pixelHeight = dv.getUint32(24, true);
  const pixelDepth = dv.getUint32(28, true);
  const layerCount = dv.getUint32(32, true);
  const faceCount = dv.getUint32(36, true);
  const rawLevelCount = dv.getUint32(40, true);
  const levelCount = Math.max(1, rawLevelCount);
  const supercompressionScheme = dv.getUint32(44, true);
  const dfdByteOffset = dv.getUint32(48, true);
  const dfdByteLength = dv.getUint32(52, true);
  const kvdByteOffset = dv.getUint32(56, true);
  const kvdByteLength = dv.getUint32(60, true);
  const sgdByteOffset = readU64LE(dv, 64);
  const sgdByteLength = readU64LE(dv, 72);

  if (pixelWidth === 0 || pixelWidth > MAX_SIDE || pixelHeight > MAX_SIDE) {
    throw new Error(`Invalid KTX2: image is ${pixelWidth}x${pixelHeight} pixels (each side must be 1 to ${MAX_SIDE})`);
  }
  if (80 + levelCount * 24 > bytes.byteLength) {
    throw new Error(`Invalid KTX2: truncated level index (${levelCount} levels)`);
  }

  const mipLevels = new Array(levelCount);
  for (let i = 0; i < levelCount; i++) {
    const lo = 80 + i * 24;
    const byteOffset = readU64LE(dv, lo);
    const byteLength = readU64LE(dv, lo + 8);
    const uncompressedByteLength = readU64LE(dv, lo + 16);
    if (byteOffset + byteLength > bytes.byteLength) {
      throw new Error(`Invalid KTX2: mip level ${i} out of bounds`);
    }
    const w = Math.max(1, pixelWidth >>> i);
    const h = Math.max(1, (pixelHeight || 1) >>> i);
    mipLevels[i] = {
      level: i,
      width: w,
      height: h,
      byteOffset,
      byteLength,
      uncompressedByteLength,
      data: bytes.subarray(byteOffset, byteOffset + byteLength),
    };
  }

  const dfd = parseDFD(bytes, dv, dfdByteOffset, dfdByteLength);
  const kvd = parseKVD(bytes, dv, kvdByteOffset, kvdByteLength);

  const fmtEntry = VK_FORMAT_TABLE.get(vkFormat) ?? null;
  let gpuFormat = fmtEntry ? fmtEntry[0] : null;
  let srgb = fmtEntry ? fmtEntry[1] : (dfd?.transferFunction === KTX2_DF_TRANSFER.SRGB);
  let compressed = fmtEntry ? fmtEntry[2] : false;
  const decodeKind = fmtEntry ? fmtEntry[3] : null;

  let basisFormat = null;
  if (supercompressionScheme === KTX2_SUPERCOMPRESSION.BASIS_LZ || dfd?.colorModel === KTX2_DF_MODEL.ETC1S) {
    basisFormat = 'etc1s';
    compressed = true;
  } else if (dfd?.colorModel === KTX2_DF_MODEL.UASTC) {
    basisFormat = 'uastc';
    compressed = true;
  }

  const width = pixelWidth;
  const height = pixelHeight || 1;
  let rgba = null;
  let needsTranscoder = false;

  if (basisFormat !== null || supercompressionScheme === KTX2_SUPERCOMPRESSION.ZSTANDARD) {
    needsTranscoder = true;
  } else if (supercompressionScheme === KTX2_SUPERCOMPRESSION.NONE && decodeKind) {
    rgba = decodeUncompressedToRGBA8(mipLevels[0].data, width, height, decodeKind);
  }

  return {
    bytes,
    width,
    height,
    pixelWidth,
    pixelHeight,
    pixelDepth,
    layerCount,
    faceCount,
    levelCount,
    typeSize,
    vkFormat,
    gpuFormat,
    srgb,
    compressed,
    supercompressionScheme,
    dfdByteOffset,
    dfdByteLength,
    kvdByteOffset,
    kvdByteLength,
    sgdByteOffset,
    sgdByteLength,
    dfd,
    kvd,
    mipLevels,
    rgba,
    basisFormat,
    needsTranscoder,
  };
}

/**
 * Parse a KTX2 binary container (supports uncompressed RGBA8/RGB8/RG8/R8/BGRA8/RGBA16F,
 * GPU block-compressed BC1/BC3/BC7/ETC2/ASTC metadata, Zlib supercompression via native
 * `DecompressionStream('deflate')`, and BasisLZ/UASTC via optional `opts.ktx2Transcoder`).
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @param {object} [opts={}]
 * @param {Function} [opts.ktx2Transcoder] - Optional async `(parsed, rawBytes) => { width?, height?, rgba?, gpuFormat?, compressed?, mipLevels? }`
 */
export async function parseKTX2(input, opts = {}) {
  const rawBytes = toU8(input);
  const parsed = parseKTX2Sync(rawBytes);
  const decodeKind = VK_FORMAT_TABLE.get(parsed.vkFormat)?.[3] ?? null;

  // Inflate Zlib supercompression natively
  if (parsed.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB) {
    for (let i = 0; i < parsed.mipLevels.length; i++) {
      const inflated = await inflateZlib(parsed.mipLevels[i].data, parsed.mipLevels[i].uncompressedByteLength);
      parsed.mipLevels[i] = {
        ...parsed.mipLevels[i],
        data: inflated,
      };
    }
    if (decodeKind) {
      parsed.rgba = decodeUncompressedToRGBA8(parsed.mipLevels[0].data, parsed.width, parsed.height, decodeKind);
    }
  }

  // Optional BasisLZ / UASTC / Zstd / block-compressed transcoder callback
  if (
    !parsed.rgba &&
    (parsed.basisFormat !== null || parsed.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZSTANDARD || parsed.compressed) &&
    typeof opts.ktx2Transcoder === 'function'
  ) {
    const res = await opts.ktx2Transcoder(parsed, rawBytes);
    if (res && typeof res === 'object') {
      if (res.width) parsed.width = res.width;
      if (res.height) parsed.height = res.height;
      if (res.rgba) parsed.rgba = toU8(res.rgba);
      if (res.gpuFormat !== undefined) parsed.gpuFormat = res.gpuFormat;
      if (res.compressed !== undefined) parsed.compressed = Boolean(res.compressed);
      if (res.srgb !== undefined) parsed.srgb = Boolean(res.srgb);
      if (Array.isArray(res.mipLevels)) parsed.mipLevels = res.mipLevels;
      parsed.needsTranscoder = false;
    }
  }

  return parsed;
}

/**
 * Encode an uncompressed RGBA8 image into a 100% Khronos KTX 2.0 spec-compliant binary.
 *
 * @param {number} width
 * @param {number} height
 * @param {Uint8Array | Uint8ClampedArray | ArrayBuffer} rgba
 * @param {object} [opts={}]
 * @param {boolean} [opts.srgb=true]
 * @param {boolean} [opts.premultipliedAlpha=false]
 * @returns {Uint8Array}
 */
export function encodeKTX2RGBA8(width, height, rgba, opts = {}) {
  const w = width | 0;
  const h = height | 0;
  if (w <= 0 || h <= 0) {
    throw new Error(`encodeKTX2RGBA8: invalid dimensions ${width}x${height}`);
  }
  const pixels = toU8(rgba);
  const pixelBytes = w * h * 4;
  if (pixels.byteLength < pixelBytes) {
    throw new Error(`encodeKTX2RGBA8: pixel buffer too small (${pixels.byteLength} < ${pixelBytes})`);
  }

  const srgb = opts.srgb !== false;
  const premultiplied = Boolean(opts.premultipliedAlpha);
  const vkFormat = srgb ? KTX2_VK_FORMATS.R8G8B8A8_SRGB : KTX2_VK_FORMATS.R8G8B8A8_UNORM;

  // Header (80) + 1 level index record (24) + Basic DFD with 4 RGBA samples (4 + 24 + 64 = 92) = 196 bytes (4-byte aligned)
  const dfdOffset = 80 + 24;
  const dfdLength = 92;
  const levelDataOffset = dfdOffset + dfdLength;
  const totalBytes = levelDataOffset + pixelBytes;

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);

  // 1. 12-byte magic identifier
  out.set(KTX2_MAGIC, 0);

  // 2. 80-byte KTX2 header
  dv.setUint32(12, vkFormat, true);
  dv.setUint32(16, 1, true); // typeSize = 1 for R8G8B8A8
  dv.setUint32(20, w, true); // pixelWidth
  dv.setUint32(24, h, true); // pixelHeight
  dv.setUint32(28, 0, true); // pixelDepth
  dv.setUint32(32, 0, true); // layerCount
  dv.setUint32(36, 1, true); // faceCount
  dv.setUint32(40, 1, true); // levelCount
  dv.setUint32(44, KTX2_SUPERCOMPRESSION.NONE, true);
  dv.setUint32(48, dfdOffset, true);
  dv.setUint32(52, dfdLength, true);
  dv.setUint32(56, 0, true); // kvdByteOffset
  dv.setUint32(60, 0, true); // kvdByteLength
  writeU64LE(dv, 64, 0);     // sgdByteOffset
  writeU64LE(dv, 72, 0);     // sgdByteLength

  // 3. Level 0 index entry (offset 80..103)
  writeU64LE(dv, 80, levelDataOffset);
  writeU64LE(dv, 88, pixelBytes);
  writeU64LE(dv, 96, pixelBytes);

  // 4. Khronos Basic Data Format Descriptor (offset 104..195)
  dv.setUint32(dfdOffset, dfdLength, true);           // dfdTotalSize = 92
  dv.setUint32(dfdOffset + 4, 0, true);               // vendorId = 0, descriptorType = 0
  dv.setUint32(dfdOffset + 8, 2 | (88 << 16), true);  // versionNumber = 2, descriptorBlockSize = 88
  out[dfdOffset + 12] = KTX2_DF_MODEL.RGBSDA;         // colorModel = 1
  out[dfdOffset + 13] = 1;                            // colorPrimaries = BT709
  out[dfdOffset + 14] = srgb ? KTX2_DF_TRANSFER.SRGB : KTX2_DF_TRANSFER.LINEAR;
  out[dfdOffset + 15] = premultiplied ? 1 : 0;        // flags
  // texelBlockDimension = 0,0,0,0 (1x1x1x1)
  out[dfdOffset + 20] = 4;                            // bytesPlane0 = 4 bytes per pixel

  // 4 RGBA sample descriptors (R=0, G=1, B=2, A=15; Alpha has LINEAR flag 0x10 for sRGB per KTX2 spec)
  const channelIds = [0, 1, 2, 15];
  for (let c = 0; c < 4; c++) {
    const so = dfdOffset + 28 + c * 16;
    dv.setUint16(so, c * 8, true); // bitOffset
    out[so + 2] = 7;               // bitLength = 8 - 1
    out[so + 3] = channelIds[c] | (c === 3 && srgb ? 0x10 : 0);
    // samplePosition0..3 = 0
    dv.setUint32(so + 8, 0, true);    // sampleLower = 0
    dv.setUint32(so + 12, 255, true); // sampleUpper = 255
  }

  // 5. Pixel payload
  out.set(pixels.subarray(0, pixelBytes), levelDataOffset);
  return out;
}
