// @gelatin/engine/gltf/ktx2 — Zero-dependency, browser- and Node-22-safe native KTX2
// container parser, uncompressed RGBA8/RGB8/RG8/R8/BGRA8/RGBA16F(HDR) & BC1/BC3/BC4/BC5 decoder,
// native GPU compressed passthrough, Zlib/Zstd inflation, lazy BasisLZ/UASTC decoding,
// and persistent cancellable Transferable worker-pool off-thread transcoding (`transcodeKtx2Async`).

import { createWorkerPool, isWorkerSupported, registerSharedWorkerPool } from '../wasm/worker.mjs';

const KTX2_MAGIC = new Uint8Array([
  0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a,
]);

export const KTX2_SUPERCOMPRESSION = Object.freeze({
  NONE: 0,
  BASIS_LZ: 1,
  ZSTANDARD: 2,
  ZLIB: 3,
});

const KTX2_DF_MODEL = Object.freeze({
  RGBSDA: 1,
  ETC1S: 163,
  UASTC: 166,
});

const KTX2_DF_TRANSFER = Object.freeze({
  UNSPECIFIED: 0,
  LINEAR: 1,
  SRGB: 2,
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
  [109, ['rgba32float', false, false, 'rgba32f']],
  [131, ['bc1-rgba-unorm', false, true, 'bc1-rgb']],
  [132, ['bc1-rgba-unorm-srgb', true, true, 'bc1-rgb']],
  [133, ['bc1-rgba-unorm', false, true, 'bc1-rgba']],
  [134, ['bc1-rgba-unorm-srgb', true, true, 'bc1-rgba']],
  [137, ['bc3-rgba-unorm', false, true, 'bc3']],
  [138, ['bc3-rgba-unorm-srgb', true, true, 'bc3']],
  [139, ['bc4-r-unorm', false, true, 'bc4']],
  [140, ['bc4-r-snorm', false, true, 'bc4-snorm']],
  [141, ['bc5-rg-unorm', false, true, 'bc5']],
  [142, ['bc5-rg-snorm', false, true, 'bc5-snorm']],
  [143, ['bc6h-rgb-ufloat', false, true, null]],
  [144, ['bc6h-rgb-float', false, true, null]],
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
  [165, ['astc-6x6-unorm', false, true, null]],
  [166, ['astc-6x6-unorm-srgb', true, true, null]],
  [171, ['astc-8x8-unorm', false, true, null]],
  [172, ['astc-8x8-unorm-srgb', true, true, null]],
]);

const MAX_SIDE = 16384; // no GPU takes a larger 2D texture

const textDecoder = new TextDecoder('utf-8');

export function toUint8View(input) {
  if (input instanceof Uint8Array && input.constructor === Uint8Array) return input;
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  throw new TypeError('Expected ArrayBuffer or ArrayBufferView');
}

function readU64LE(dv, offset) {
  const lo = dv.getUint32(offset, true);
  const hi = dv.getUint32(offset + 4, true);
  return lo + hi * 0x100000000;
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

function fillBC4Palette(data, off, pal, signed) {
  const a0 = signed ? ((data[off] << 24) >> 24) : data[off];
  const a1 = signed ? ((data[off + 1] << 24) >> 24) : data[off + 1];
  const toU8 = (v) => (signed ? Math.round(((Math.max(v, -127) / 127) * 0.5 + 0.5) * 255) : v);
  pal[0] = toU8(a0);
  pal[1] = toU8(a1);
  if (a0 > a1) {
    for (let i = 1; i <= 6; i++) pal[i + 1] = toU8(Math.round(((7 - i) * a0 + i * a1) / 7));
  } else {
    for (let i = 1; i <= 4; i++) pal[i + 1] = toU8(Math.round(((5 - i) * a0 + i * a1) / 5));
    pal[6] = signed ? 0 : 0;
    pal[7] = 255;
  }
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
      fillBC4Palette(data, off, aPal, false);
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

function decodeBC45ToRGBA8(data, width, height, channels, signed) {
  const bxCount = Math.max(1, (width + 3) >>> 2);
  const byCount = Math.max(1, (height + 3) >>> 2);
  const out = new Uint8Array(width * height * 4);
  const rPal = new Uint8Array(8);
  const gPal = new Uint8Array(8);
  const blkBytes = channels === 2 ? 16 : 8;
  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const off = (by * bxCount + bx) * blkBytes;
      fillBC4Palette(data, off, rPal, signed);
      const rLo = data[off + 2] | (data[off + 3] << 8) | (data[off + 4] << 16);
      const rHi = data[off + 5] | (data[off + 6] << 8) | (data[off + 7] << 16);
      let gLo = 0, gHi = 0;
      if (channels === 2) {
        fillBC4Palette(data, off + 8, gPal, signed);
        gLo = data[off + 10] | (data[off + 11] << 8) | (data[off + 12] << 16);
        gHi = data[off + 13] | (data[off + 14] << 8) | (data[off + 15] << 16);
      }
      for (let py = 0; py < 4; py++) {
        const y = (by << 2) + py;
        if (y >= height) break;
        for (let px = 0; px < 4; px++) {
          const x = (bx << 2) + px;
          if (x >= width) break;
          const pIdx = (py << 2) + px;
          const rc = pIdx < 8 ? ((rLo >>> (pIdx * 3)) & 7) : ((rHi >>> ((pIdx - 8) * 3)) & 7);
          const rv = rPal[rc];
          const d = (y * width + x) << 2;
          out[d] = rv;
          if (channels === 2) {
            const gc = pIdx < 8 ? ((gLo >>> (pIdx * 3)) & 7) : ((gHi >>> ((pIdx - 8) * 3)) & 7);
            out[d + 1] = gPal[gc];
            out[d + 2] = 0;
          } else {
            out[d + 1] = rv;
            out[d + 2] = rv;
          }
          out[d + 3] = 255;
        }
      }
    }
  }
  return out;
}

const PIXEL_BYTES = { rgba8: 4, bgra8: 4, rgb8: 3, rg8: 2, r8: 1, rgba16f: 8, rgba32f: 16 };
const BLOCK_BYTES = { 'bc1-rgb': 8, 'bc1-rgba': 8, bc3: 16, bc4: 8, 'bc4-snorm': 8, bc5: 16, 'bc5-snorm': 16 };

function makeKtx2Spender(opts) {
  if (typeof opts?._spend === 'function') return opts._spend;
  const max = opts?.maxDecodedBytes;
  if (!(max > 0)) return null;
  let spent = 0;
  return (bytes, what) => {
    if (!(bytes >= 0)) throw new Error(`${what} has an invalid size`);
    spent += bytes;
    if (spent > max) {
      throw new Error(`${what} needs ${bytes} bytes, which exceeds maxDecodedBytes (${max}).`);
    }
  };
}

function decodeOutputBytes(width, height, decodeKind) {
  const px = width * height;
  if (decodeKind === 'rgba16f') return px * (typeof Float16Array === 'function' ? 36 : 28);
  if (decodeKind === 'rgba32f') return px * 20;
  return px * 4;
}

function expectedKtx2LevelBytes(parsed, w, h, levelIndex) {
  let bw = 0, bh = 0, bpb = 0;
  if (parsed.basisFormat === 'uastc') {
    bw = 4; bh = 4; bpb = 16;
  } else if (parsed.basisFormat === 'etc1s') {
    bw = 4; bh = 4; bpb = (parsed.dfd?.samples?.length ?? 0) >= 2 ? 16 : 8;
  } else {
    const gf = parsed.gpuFormat;
    const vf = parsed.vkFormat;
    if (vf === 9) { bw = 1; bh = 1; bpb = 1; }
    else if (vf === 16) { bw = 1; bh = 1; bpb = 2; }
    else if (vf === 23 || vf === 29) { bw = 1; bh = 1; bpb = 3; }
    else if (vf === 37 || vf === 43 || vf === 44 || vf === 50) { bw = 1; bh = 1; bpb = 4; }
    else if (vf === 97) { bw = 1; bh = 1; bpb = 8; }
    else if (vf === 109) { bw = 1; bh = 1; bpb = 16; }
    else if (gf && (gf.startsWith('bc1-') || gf.startsWith('bc4-') || gf.startsWith('etc2-rgb8'))) { bw = 4; bh = 4; bpb = 8; }
    else if (gf && (gf.startsWith('bc3-') || gf.startsWith('bc5-') || gf.startsWith('bc6h-') || gf.startsWith('bc7-') || gf.startsWith('etc2-rgba8') || gf.startsWith('astc-4x4'))) { bw = 4; bh = 4; bpb = 16; }
    else if (gf && gf.startsWith('astc-6x6')) { bw = 6; bh = 6; bpb = 16; }
    else if (gf && gf.startsWith('astc-8x8')) { bw = 8; bh = 8; bpb = 16; }
    else if (parsed.dfd?.texelBlockDimension && parsed.dfd.bytesPlane?.[0] > 0) {
      bw = parsed.dfd.texelBlockDimension[0];
      bh = parsed.dfd.texelBlockDimension[1];
      bpb = parsed.dfd.bytesPlane[0];
    }
  }
  if (!(bw > 0 && bh > 0 && bpb > 0)) return 0;
  const slices = Math.max(1, parsed.layerCount || 1) * Math.max(1, parsed.faceCount || 1) * Math.max(1, (parsed.pixelDepth || 1) >>> levelIndex);
  return Math.ceil(w / bw) * Math.ceil(h / bh) * bpb * slices;
}

function decodeMipLevel(data, width, height, decodeKind) {
  const pixelCount = width * height;
  const needed = BLOCK_BYTES[decodeKind]
    ? Math.ceil(width / 4) * Math.ceil(height / 4) * BLOCK_BYTES[decodeKind]
    : pixelCount * PIXEL_BYTES[decodeKind];
  if (data.byteLength < needed) {
    throw new Error(`Invalid KTX2: a ${width}x${height} ${decodeKind} image needs ${needed} bytes, the file has ${data.byteLength}`);
  }

  if (decodeKind === 'bc1-rgb') return { rgba: decodeBC1ToRGBA8(data, width, height, false) };
  if (decodeKind === 'bc1-rgba') return { rgba: decodeBC1ToRGBA8(data, width, height, true) };
  if (decodeKind === 'bc3') return { rgba: decodeBC3ToRGBA8(data, width, height) };
  if (decodeKind === 'bc4') return { rgba: decodeBC45ToRGBA8(data, width, height, 1, false) };
  if (decodeKind === 'bc4-snorm') return { rgba: decodeBC45ToRGBA8(data, width, height, 1, true) };
  if (decodeKind === 'bc5') return { rgba: decodeBC45ToRGBA8(data, width, height, 2, false) };
  if (decodeKind === 'bc5-snorm') return { rgba: decodeBC45ToRGBA8(data, width, height, 2, true) };
  if (decodeKind === 'rgba8') return { rgba: data.slice(0, needed) };

  const out = new Uint8Array(pixelCount * 4);

  if (decodeKind === 'bgra8') {
    for (let i = 0; i < pixelCount; i++) {
      const o = i << 2;
      out[o] = data[o + 2];
      out[o + 1] = data[o + 1];
      out[o + 2] = data[o];
      out[o + 3] = data[o + 3];
    }
    return { rgba: out };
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
    return { rgba: out };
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
    return { rgba: out };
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
    return { rgba: out };
  }

  if (decodeKind === 'rgba16f') {
    const count = pixelCount * 4;
    const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const rawFloat16 = new Uint16Array(count);
    const float32 = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const h = dv.getUint16(i << 1, true);
      rawFloat16[i] = h;
      const f = float16ToFloat32(h);
      float32[i] = f;
      const c = Number.isFinite(f) ? (f <= 0 ? 0 : f >= 1 ? 1 : f) : 0;
      out[i] = Math.round(c * 255);
    }
    const float16 = typeof Float16Array === 'function' ? Float16Array.from(float32) : null;
    return {
      rgba: out,
      hdr: true,
      floatData: float16 ?? float32,
      float32,
      ...(float16 ? { float16 } : {}),
      rawFloat16,
    };
  }

  if (decodeKind === 'rgba32f') {
    const count = pixelCount * 4;
    const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const float32 = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const f = dv.getFloat32(i << 2, true);
      float32[i] = f;
      const c = Number.isFinite(f) ? (f <= 0 ? 0 : f >= 1 ? 1 : f) : 0;
      out[i] = Math.round(c * 255);
    }
    return { rgba: out, hdr: true, floatData: float32, float32 };
  }
  return {};
}

// Stops as soon as the data grows past `maxBytes`, the size the file claims for it.
async function inflateZlib(bytes, maxBytes) {
  if (typeof DecompressionStream !== 'function' || typeof Blob !== 'function') {
    if (typeof process !== 'undefined' && Boolean(process.versions?.node)) {
      const zlibSpec = 'node:zlib';
      const { inflateSync } = await import(/* @vite-ignore */ zlibSpec);
      const limit = Math.max(1, Math.floor(maxBytes));
      let out;
      try {
        out = inflateSync(bytes, { maxOutputLength: limit });
      } catch (err) {
        if (err?.code === 'ERR_BUFFER_TOO_LARGE') {
          throw new Error(`Invalid KTX2: Zlib level inflates past its claimed ${maxBytes} bytes`);
        }
        throw err;
      }
      if (out.byteLength > maxBytes) {
        throw new Error(`Invalid KTX2: Zlib level inflates past its claimed ${maxBytes} bytes`);
      }
      return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
    }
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
export function parseKTX2Sync(input, opts = {}) {
  const spend = makeKtx2Spender(opts);
  const bytes = toUint8View(input);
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
  let hdr = decodeKind === 'rgba16f' || decodeKind === 'rgba32f' || vkFormat === 143 || vkFormat === 144;
  let decodedExtras = null;
  let needsTranscoder = false;

  if (
    basisFormat !== null ||
    supercompressionScheme === KTX2_SUPERCOMPRESSION.ZSTANDARD ||
    supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB
  ) {
    needsTranscoder = true;
  } else if (supercompressionScheme === KTX2_SUPERCOMPRESSION.NONE && decodeKind) {
    spend?.(decodeOutputBytes(width, height, decodeKind), `KTX2 ${width}x${height} ${decodeKind}`);
    decodedExtras = decodeMipLevel(mipLevels[0].data, width, height, decodeKind);
    rgba = decodedExtras.rgba ?? null;
    if (decodedExtras.hdr) hdr = true;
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
    hdr,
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
    ...(decodedExtras?.floatData ? { floatData: decodedExtras.floatData, float32: decodedExtras.float32 } : {}),
    ...(decodedExtras?.float16 ? { float16: decodedExtras.float16 } : {}),
    ...(decodedExtras?.rawFloat16 ? { rawFloat16: decodedExtras.rawFloat16 } : {}),
    basisFormat,
    needsTranscoder,
  };
}

/**
 * Parse a KTX2 binary container (supports uncompressed RGBA8/RGB8/RG8/R8/BGRA8/RGBA16F(HDR),
 * GPU block-compressed BC1/BC3/BC4/BC5 decode + BC7/ETC2/ASTC native passthrough, Zlib & Zstd
 * supercompression, built-in lazy Basis Universal UASTC/ETC1S decoder, and optional `opts.ktx2Transcoder`).
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @param {object} [opts={}]
 * @param {Function} [opts.ktx2Transcoder] - Optional async `(parsed, rawBytes) => { width?, height?, rgba?, gpuFormat?, compressed?, mipLevels? }`
 */
export async function parseKTX2(input, opts = {}) {
  const spend = makeKtx2Spender(opts);
  const rawBytes = toUint8View(input);
  const parsed = parseKTX2Sync(rawBytes, spend ? { _spend: spend } : opts);
  const decodeKind = VK_FORMAT_TABLE.get(parsed.vkFormat)?.[3] ?? null;

  // Custom transcoder hook takes precedence when supplied
  if (
    !parsed.rgba &&
    (parsed.basisFormat !== null || parsed.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZSTANDARD || parsed.compressed) &&
    typeof opts.ktx2Transcoder === 'function'
  ) {
    const res = await opts.ktx2Transcoder(parsed, rawBytes);
    if (res && typeof res === 'object') {
      if (res.width) parsed.width = res.width;
      if (res.height) parsed.height = res.height;
      if (res.rgba) parsed.rgba = toUint8View(res.rgba);
      if (res.floatData) parsed.floatData = res.floatData;
      if (res.float32) parsed.float32 = res.float32;
      if (res.hdr !== undefined) parsed.hdr = Boolean(res.hdr);
      if (res.gpuFormat !== undefined) parsed.gpuFormat = res.gpuFormat;
      if (res.compressed !== undefined) parsed.compressed = Boolean(res.compressed);
      if (res.srgb !== undefined) parsed.srgb = Boolean(res.srgb);
      if (Array.isArray(res.mipLevels)) parsed.mipLevels = res.mipLevels;
      parsed.needsTranscoder = false;
      return parsed;
    }
  }

  // Inflate Zlib supercompression natively
  if (parsed.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB) {
    for (let i = 0; i < parsed.mipLevels.length; i++) {
      const lvl = parsed.mipLevels[i];
      const exp = expectedKtx2LevelBytes(parsed, lvl.width, lvl.height, i);
      if (exp > 0 && lvl.uncompressedByteLength > exp) {
        throw new Error(`Invalid KTX2: Zlib mip level ${i} uncompressedByteLength (${lvl.uncompressedByteLength}) exceeds expected ${exp} bytes`);
      }
      const maxLen = exp > 0 && lvl.uncompressedByteLength > 0 ? Math.min(lvl.uncompressedByteLength, exp) : (exp || lvl.uncompressedByteLength);
      if (maxLen > 0) spend?.(maxLen, `KTX2 Zlib mip[${i}]`);
      const inflated = await inflateZlib(lvl.data, maxLen);
      parsed.mipLevels[i] = { ...lvl, data: inflated };
    }
    if (decodeKind) {
      spend?.(decodeOutputBytes(parsed.width, parsed.height, decodeKind), `KTX2 ${parsed.width}x${parsed.height} ${decodeKind}`);
      Object.assign(parsed, decodeMipLevel(parsed.mipLevels[0].data, parsed.width, parsed.height, decodeKind));
    }
    if (parsed.basisFormat === null) parsed.needsTranscoder = false;
  }

  // Lazy-load Zstandard / Basis Universal (UASTC & ETC1S/BasisLZ) decoder on demand
  if (parsed.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZSTANDARD || parsed.basisFormat !== null) {
    const basisu = await import('./basisu.mjs');
    if (parsed.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZSTANDARD) {
      for (let i = 0; i < parsed.mipLevels.length; i++) {
        const lvl = parsed.mipLevels[i];
        const exp = expectedKtx2LevelBytes(parsed, lvl.width, lvl.height, i);
        if (exp > 0 && lvl.uncompressedByteLength !== exp) {
          throw new Error(`Invalid KTX2: Zstd mip level ${i} uncompressedByteLength (${lvl.uncompressedByteLength}) does not match expected ${exp} bytes`);
        }
        const maxLen = exp > 0 ? exp : lvl.uncompressedByteLength;
        if (!(maxLen > 0)) {
          throw new Error(`Invalid KTX2: Zstd mip level ${i} has invalid uncompressedByteLength ${lvl.uncompressedByteLength}`);
        }
        spend?.(maxLen, `KTX2 Zstd mip[${i}]`);
        const inflated = await basisu.decompressZstd(lvl.data, maxLen);
        if (exp > 0 && inflated.byteLength !== exp) {
          throw new Error(`Invalid KTX2: Zstd mip level ${i} inflated to ${inflated.byteLength} bytes, expected ${exp}`);
        }
        parsed.mipLevels[i] = { ...lvl, data: inflated };
      }
      if (decodeKind) {
        spend?.(decodeOutputBytes(parsed.width, parsed.height, decodeKind), `KTX2 ${parsed.width}x${parsed.height} ${decodeKind}`);
        Object.assign(parsed, decodeMipLevel(parsed.mipLevels[0].data, parsed.width, parsed.height, decodeKind));
      }
      if (parsed.basisFormat === null) parsed.needsTranscoder = false;
    }
    if (parsed.basisFormat !== null) {
      const decoded = basisu.decodeBasisKTX2(parsed, rawBytes, { spend });
      if (decoded) {
        if (decoded.rgba) parsed.rgba = decoded.rgba;
        if (decoded.gpuFormat !== undefined) parsed.gpuFormat = decoded.gpuFormat;
        if (decoded.compressed !== undefined) parsed.compressed = decoded.compressed;
        parsed.needsTranscoder = false;
      }
    }
  }

  return parsed;
}

const KTX2_WORKER_CODE = `
let cachedParse = null;
let cachedUrl = null;
self.onmessage = async (ev) => {
  const { id, bytes, moduleUrl } = ev.data;
  try {
    if (!cachedParse || (moduleUrl && moduleUrl !== cachedUrl)) {
      cachedUrl = moduleUrl;
      try {
        const mod = await import(moduleUrl);
        cachedParse = mod.parseKTX2;
      } catch (importErr) {
        self.postMessage({ id, ok: true, result: { __needsInlineFallback: true, reason: String(importErr), bytes } }, [bytes.buffer]);
        return;
      }
    }
    const res = await cachedParse(bytes);
    const seen = new Set();
    const xfer = [];
    const addBuf = (v) => {
      if (ArrayBuffer.isView(v) && v.buffer instanceof ArrayBuffer && !seen.has(v.buffer)) {
        seen.add(v.buffer);
        xfer.push(v.buffer);
      }
    };
    addBuf(res.bytes);
    addBuf(res.rgba);
    addBuf(res.floatData);
    addBuf(res.float32);
    addBuf(res.float16);
    addBuf(res.rawFloat16);
    if (Array.isArray(res.mipLevels)) {
      for (let i = 0; i < res.mipLevels.length; i++) addBuf(res.mipLevels[i]?.data);
    }
    self.postMessage({ id, ok: true, result: res }, xfer);
  } catch (err) {
    self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};`;

let sharedKtx2Pool = null;

function getSharedKtx2WorkerPool() {
  if (!sharedKtx2Pool || sharedKtx2Pool.stats().disposed) {
    sharedKtx2Pool = registerSharedWorkerPool(
      createWorkerPool(KTX2_WORKER_CODE, {
        type: 'module',
        name: 'gelatin-ktx2-pool',
        defaultTimeoutMs: 30_000,
        unwrapResult: true,
      }),
    );
  }
  return sharedKtx2Pool;
}

function makeAbortErr(signal) {
  const msg = signal?.reason ? String(signal.reason) : 'KTX2 transcode was aborted.';
  if (typeof DOMException === 'function') return new DOMException(msg, 'AbortError');
  const err = new Error(msg);
  err.name = 'AbortError';
  return err;
}

/**
 * Parse / transcode a KTX2 container off-thread using Gelatin's persistent cancellable
 * Transferable worker pool (zero SharedArrayBuffer / COOP-COEP required), with automatic
 * inline fallback on SSR, Node, strict CSP, or when a custom `opts.ktx2Transcoder` callback is supplied.
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @param {{
 *   signal?: AbortSignal | null,
 *   timeoutMs?: number | null,
 *   priority?: number,
 *   pool?: ReturnType<typeof createWorkerPool> | null,
 *   transferInput?: boolean,
 *   ktx2Transcoder?: Function,
 * }} [opts={}]
 */
export async function transcodeKtx2Async(input, opts = {}) {
  const {
    signal = null,
    timeoutMs = 30_000,
    priority = 0,
    pool = null,
    transferInput = false,
  } = opts ?? {};
  if (signal?.aborted) throw makeAbortErr(signal);

  const rawBytes = toUint8View(input);

  // Custom JS transcoder functions cannot be structured-cloned across Worker boundaries; run inline.
  if (typeof opts.ktx2Transcoder === 'function' || (!pool && !isWorkerSupported())) {
    const res = await parseKTX2(rawBytes, opts);
    if (signal?.aborted) throw makeAbortErr(signal);
    return res;
  }

  const workerPool = pool ?? getSharedKtx2WorkerPool();
  const canTransferDirect = transferInput && rawBytes.byteOffset === 0 && rawBytes.byteLength === rawBytes.buffer.byteLength;
  const payloadBytes = canTransferDirect ? rawBytes : rawBytes.slice();
  const moduleUrl = new URL('./ktx2.mjs', import.meta.url).href;

  const res = await workerPool.submit(
    { bytes: payloadBytes, moduleUrl },
    {
      priority,
      signal,
      timeoutMs,
      transferables: [payloadBytes.buffer],
      // An input that was handed over is gone after a crash; the pool's payload then says so
      fallback: (task) => parseKTX2(canTransferDirect ? task.bytes : rawBytes, opts),
    },
  );
  if (res?.__needsInlineFallback) {
    if (canTransferDirect && !res.bytes) {
      throw new Error(`KTX2 worker could not load its decoder (${res.reason ?? 'unknown'}) and did not return the transferred input. Call transcodeKtx2Async without transferInput.`);
    }
    return parseKTX2(canTransferDirect ? res.bytes : rawBytes, opts);
  }
  return res;
}
