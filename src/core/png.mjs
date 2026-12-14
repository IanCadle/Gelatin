// RGBA8 PNG writer with adaptive Paeth/Sub scanline filtering.
// Sync path uses Node's zlib when available (falling back to stored deflate blocks);
// async path uses browser CompressionStream('deflate') with Node zlib / stored fallback.

let crcTable = null;
function crc32(bytes) {
  crcTable ??= Uint32Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
    return n;
  });
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function storedZlib(raw) {
  const MAX = 65535, blocks = Math.ceil(raw.length / MAX);
  const out = new Uint8Array(2 + raw.length + blocks * 5 + 4);
  const view = new DataView(out.buffer);
  out.set([0x78, 0x01]);
  let at = 2;
  for (let b = 0; b < blocks; b++) {
    const part = raw.subarray(b * MAX, (b + 1) * MAX);
    out[at] = b === blocks - 1 ? 1 : 0;
    view.setUint16(at + 1, part.length, true);
    view.setUint16(at + 3, ~part.length & 0xffff, true);
    out.set(part, at + 5);
    at += 5 + part.length;
  }
  let s1 = 1, s2 = 0;
  for (let i = 0; i < raw.length;) {
    // 5552 bytes is the most that can be summed before the 32-bit totals could overflow.
    for (const end = Math.min(raw.length, i + 5552); i < end; i++) { s1 += raw[i]; s2 += s1; }
    s1 %= 65521; s2 %= 65521;
  }
  view.setUint32(at, ((s2 << 16) | s1) >>> 0);
  return out;
}

function getNodeZlib() {
  // process.getBuiltinModule keeps bundlers from trying to resolve a Node module for the browser.
  return typeof process !== 'undefined' ? process.getBuiltinModule?.('node:zlib') ?? null : null;
}

function deflateSync(raw) {
  const zlib = getNodeZlib();
  return zlib ? zlib.deflateSync(raw) : storedZlib(raw);
}

async function deflateAsync(raw) {
  if (typeof CompressionStream !== 'undefined') {
    try {
      const cs = new CompressionStream('deflate');
      const writer = cs.writable.getWriter();
      const writeDone = writer.write(raw).then(() => writer.close());
      const reader = cs.readable.getReader();
      const chunks = [];
      let total = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        total += value.byteLength;
      }
      await writeDone;
      const out = new Uint8Array(total);
      let off = 0;
      for (let i = 0; i < chunks.length; i++) { out.set(chunks[i], off); off += chunks[i].byteLength; }
      return out;
    } catch {
      // Fall back cleanly if CompressionStream('deflate') is unsupported in this runtime.
    }
  }
  return deflateSync(raw);
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = p >= a ? p - a : a - p;
  const pb = p >= b ? p - b : b - p;
  const pc = p >= c ? p - c : c - p;
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

function scoreSigned(buf) {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = buf[i];
    sum += v < 128 ? v : 256 - v;
  }
  return sum;
}

function filterScanlines(src, width, height, mode) {
  const row = width * 4;
  const stride = row + 1;
  const raw = new Uint8Array(height * stride);
  if (mode === 'none') {
    for (let y = 0; y < height; y++) raw.set(src.subarray(y * row, (y + 1) * row), y * stride + 1);
    return raw;
  }
  const subBuf = new Uint8Array(row);
  const paethBuf = new Uint8Array(row);
  for (let y = 0; y < height; y++) {
    const curOff = y * row;
    const prevOff = (y - 1) * row;
    const outOff = y * stride;
    if (mode === 'sub') {
      raw[outOff] = 1;
      for (let x = 0; x < row; x++) raw[outOff + 1 + x] = (src[curOff + x] - (x >= 4 ? src[curOff + x - 4] : 0)) & 0xff;
      continue;
    }
    if (mode === 'paeth') {
      raw[outOff] = 4;
      for (let x = 0; x < row; x++) {
        const a = x >= 4 ? src[curOff + x - 4] : 0;
        const b = y > 0 ? src[prevOff + x] : 0;
        const c = y > 0 && x >= 4 ? src[prevOff + x - 4] : 0;
        raw[outOff + 1 + x] = (src[curOff + x] - paethPredictor(a, b, c)) & 0xff;
      }
      continue;
    }
    // Adaptive 'auto': pick minimum-entropy filter among None (0), Sub (1), and Paeth (4).
    const rowView = src.subarray(curOff, curOff + row);
    let bestType = 0;
    let bestScore = scoreSigned(rowView);
    let bestBuf = rowView;

    for (let x = 0; x < row; x++) subBuf[x] = (src[curOff + x] - (x >= 4 ? src[curOff + x - 4] : 0)) & 0xff;
    const subScore = scoreSigned(subBuf);
    if (subScore < bestScore) { bestType = 1; bestScore = subScore; bestBuf = subBuf; }

    if (y > 0) {
      for (let x = 0; x < row; x++) {
        const a = x >= 4 ? src[curOff + x - 4] : 0;
        const b = src[prevOff + x];
        const c = x >= 4 ? src[prevOff + x - 4] : 0;
        paethBuf[x] = (src[curOff + x] - paethPredictor(a, b, c)) & 0xff;
      }
      const paethScore = scoreSigned(paethBuf);
      if (paethScore < bestScore) { bestType = 4; bestBuf = paethBuf; }
    }
    raw[outOff] = bestType;
    raw.set(bestBuf, outOff + 1);
  }
  return raw;
}

function chunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}

function validatePngInput(rgba, width, height) {
  if (!(Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0)) {
    throw new Error(`[Gelatin4] encodePNG: invalid size ${width}x${height}.`);
  }
  const src = rgba instanceof ArrayBuffer ? new Uint8Array(rgba)
    : ArrayBuffer.isView(rgba) ? new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength) : Uint8Array.from(rgba);
  const row = width * 4;
  if (src.length < row * height) throw new Error(`[Gelatin4] encodePNG: ${width}x${height} needs ${row * height} bytes, got ${src.length}.`);
  return src;
}

function assemblePng(width, height, idatData) {
  const ihdr = new Uint8Array(13);
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  ihdr.set([8, 6], 8); // 8 bits per channel, RGBA
  const parts = [
    Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10),
    chunk('IHDR', ihdr), chunk('IDAT', idatData), chunk('IEND', new Uint8Array(0)),
  ];
  const png = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { png.set(p, at); at += p.length; }
  return png;
}

/**
 * Encode tightly packed RGBA8 pixels (bytes, any view, or ArrayBuffer), top row first, as a PNG file.
 * Uses adaptive Paeth/Sub scanline filtering when compressing via Node zlib; falls back cleanly to stored deflate.
 */
export function encodePNG(rgba, width, height, opts = null) {
  const src = validatePngInput(rgba, width, height);
  const filter = opts?.filter ?? (getNodeZlib() ? 'auto' : 'none');
  const raw = filterScanlines(src, width, height, filter);
  return assemblePng(width, height, deflateSync(raw));
}

/**
 * Async PNG encoder using browser `CompressionStream('deflate')` + adaptive Paeth/Sub filtering,
 * with clean Node zlib and stored-deflate fallbacks.
 */
export async function encodePNGAsync(rgba, width, height, opts = null) {
  const src = validatePngInput(rgba, width, height);
  const filter = opts?.filter ?? 'auto';
  const raw = filterScanlines(src, width, height, filter);
  return assemblePng(width, height, await deflateAsync(raw));
}
