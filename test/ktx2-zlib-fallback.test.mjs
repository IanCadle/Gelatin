// Verify KTX2 Zlib supercompression `node:zlib` fallback when `DecompressionStream` is absent,
// including zip-bomb `maxBytes` enforcement and browser-safe bundling.

import test from 'node:test';
import assert from 'node:assert/strict';
import { deflateSync } from 'node:zlib';

import { KTX2_SUPERCOMPRESSION, parseKTX2 } from '../src/gltf/ktx2.mjs';
import { encodeKTX2RGBA8 } from './helpers/compress.mjs';

function makeZlibKtx2(width, height, rgba, claimedUncompressedLength = rgba.byteLength) {
  const compressed = new Uint8Array(deflateSync(rgba));
  const baseHdr = encodeKTX2RGBA8(width, height, new Uint8Array(width * height * 4)).subarray(0, 196);
  const out = new Uint8Array(196 + compressed.byteLength);
  out.set(baseHdr, 0);
  out.set(compressed, 196);
  const dv = new DataView(out.buffer);
  dv.setUint32(44, KTX2_SUPERCOMPRESSION.ZLIB, true);
  dv.setUint32(88, compressed.byteLength, true);
  dv.setUint32(96, claimedUncompressedLength, true);
  return out;
}

test('KTX2 Zlib supercompression falls back cleanly to lazy node:zlib when DecompressionStream is unavailable', async () => {
  const width = 4;
  const height = 4;
  const pixels = new Uint8Array(width * height * 4);
  for (let i = 0; i < pixels.length; i += 4) {
    pixels[i] = (i * 13) & 255;
    pixels[i + 1] = (i * 29 + 7) & 255;
    pixels[i + 2] = (i * 53 + 19) & 255;
    pixels[i + 3] = 255;
  }
  const ktx2 = makeZlibKtx2(width, height, pixels);

  const origDecompressionStream = globalThis.DecompressionStream;
  try {
    globalThis.DecompressionStream = undefined;
    const parsed = await parseKTX2(ktx2);
    assert.equal(parsed.width, width);
    assert.equal(parsed.height, height);
    assert.ok(parsed.rgba instanceof Uint8Array);
    assert.deepEqual(parsed.rgba, pixels);
  } finally {
    globalThis.DecompressionStream = origDecompressionStream;
  }
});

test('KTX2 Zlib node:zlib fallback rejects payloads inflating past claimed uncompressedByteLength', async () => {
  const width = 8;
  const height = 8;
  const pixels = new Uint8Array(width * height * 4).fill(42); // 256 bytes uncompressed
  const bomb = makeZlibKtx2(width, height, pixels, 32); // claims only 32 bytes

  const origDecompressionStream = globalThis.DecompressionStream;
  try {
    globalThis.DecompressionStream = undefined;
    await assert.rejects(
      () => parseKTX2(bomb),
      /Invalid KTX2: Zlib level inflates past its claimed 32 bytes/,
    );
  } finally {
    globalThis.DecompressionStream = origDecompressionStream;
  }
});
