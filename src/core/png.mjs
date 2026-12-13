// RGBA8 PNG writer. Uses Node's zlib when there is one, otherwise stored (uncompressed) deflate blocks.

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

function deflate(raw) {
  // process.getBuiltinModule keeps bundlers from trying to resolve a Node module for the browser.
  const zlib = typeof process !== 'undefined' ? process.getBuiltinModule?.('node:zlib') : null;
  return zlib ? zlib.deflateSync(raw) : storedZlib(raw);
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

/** Encode tightly packed RGBA8 pixels (bytes, any view, or ArrayBuffer), top row first, as a PNG file. */
export function encodePNG(rgba, width, height) {
  if (!(Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0)) {
    throw new Error(`[Gelatin4] encodePNG: invalid size ${width}x${height}.`);
  }
  const src = rgba instanceof ArrayBuffer ? new Uint8Array(rgba)
    : ArrayBuffer.isView(rgba) ? new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength) : Uint8Array.from(rgba);
  const row = width * 4;
  if (src.length < row * height) throw new Error(`[Gelatin4] encodePNG: ${width}x${height} needs ${row * height} bytes, got ${src.length}.`);
  const raw = new Uint8Array(height * (row + 1)); // each row starts with filter type 0
  for (let y = 0; y < height; y++) raw.set(src.subarray(y * row, (y + 1) * row), y * (row + 1) + 1);

  const ihdr = new Uint8Array(13);
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  ihdr.set([8, 6], 8); // 8 bits per channel, RGBA

  const parts = [
    Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10),
    chunk('IHDR', ihdr), chunk('IDAT', deflate(raw)), chunk('IEND', new Uint8Array(0)),
  ];
  const png = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { png.set(p, at); at += p.length; }
  return png;
}
