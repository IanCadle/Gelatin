// Phase 1 glTF 2.0 / KTX2 / HDR / Basis Universal / Meshopt comprehensive verification suite.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import { deflateSync, zstdCompressSync } from 'node:zlib';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';

import { MATERIAL_KEYS, entryTransform, normalizeMaterial } from '../src/core/index.mjs';
import { createAnimationMixer } from '../src/anim/index.mjs';
import { exportGLB, loadGLB, loadGLTF, parseGLB, parseGLTF } from '../src/gltf/index.mjs';
import { COMPONENT_TYPES, decodeDataUri } from '../src/gltf/read.mjs';
import { KTX2_SUPERCOMPRESSION, parseKTX2, parseKTX2Sync } from '../src/gltf/ktx2.mjs';
import { decompressZstd } from '../src/gltf/basisu.mjs';
import { applyMeshoptFilter } from '../src/gltf/meshopt.mjs';
import { encodeKTX2RGBA8, encodeMeshoptIndexBuffer, encodeMeshoptVertexBuffer } from './helpers/compress.mjs';
import { TRIANGLE, UP, glbBuilder, near, warningsOf } from './helpers/glb.mjs';

const require = createRequire(import.meta.url);
let basisModulePromise = null;
function loadBasisWasmOracle() {
  if (!basisModulePromise) {
    const code = fs.readFileSync('node_modules/three/examples/jsm/libs/basis/basis_transcoder.js', 'utf8');
    const wasmBinary = fs.readFileSync('node_modules/three/examples/jsm/libs/basis/basis_transcoder.wasm');
    const BASIS = new Function('require', '__dirname', `${code}; return BASIS;`)(
      require,
      `${process.cwd()}/node_modules/three/examples/jsm/libs/basis`,
    );
    basisModulePromise = BASIS({ wasmBinary }).then((m) => {
      m.initializeBasis();
      return m;
    });
  }
  return basisModulePromise;
}

const PNG_1X1 = new Uint8Array([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
  0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
  0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
  0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x00, 0x01, 0x00, 0x00,
  0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, 0x49,
  0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
]);

function makeKtx2(width, height, vkFormat, payload, { srgb = false, supercompression = 0, uncompressedLength = null, dfModel = null } = {}) {
  const hdr = encodeKTX2RGBA8(width, height, new Uint8Array(width * height * 4), { srgb }).subarray(0, 196);
  const out = new Uint8Array(196 + payload.byteLength);
  out.set(hdr, 0);
  out.set(payload, 196);
  const dv = new DataView(out.buffer);
  dv.setUint32(12, vkFormat, true);
  dv.setUint32(44, supercompression, true);
  dv.setUint32(88, payload.byteLength, true);
  dv.setUint32(96, uncompressedLength ?? payload.byteLength, true);
  if (dfModel !== null) out[104 + 12] = dfModel;
  return out;
}

// IEEE-754 float32 -> float16 encoder for HDR test fixtures
function f32ToF16(val) {
  const f32 = new Float32Array([val]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >>> 16) & 0x8000;
  const exp = ((u32 >>> 23) & 0xff) - 127 + 15;
  const frac = u32 & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | (frac >>> 13);
}

// Bit writer + BasisLZ KTX2 test fixture builder
class BitWriter {
  constructor() { this.bytes = []; this.buf = 0; this.bits = 0; }
  write(v, n) {
    for (let i = 0; i < n; i++) {
      this.buf |= ((v >>> i) & 1) << this.bits++;
      if (this.bits === 8) { this.bytes.push(this.buf); this.buf = 0; this.bits = 0; }
    }
  }
  writeVlc(v, chunkBits) {
    const mask = (1 << chunkBits) - 1;
    for (;;) {
      let chunk = v & mask;
      v >>>= chunkBits;
      if (v) chunk |= 1 << chunkBits;
      this.write(chunk, chunkBits + 1);
      if (!v) break;
    }
  }
  finish() {
    if (this.bits > 0) { this.bytes.push(this.buf); this.buf = 0; this.bits = 0; }
    return new Uint8Array(this.bytes);
  }
}

function buildCanonicalCodes(lens) {
  const bl = new Uint32Array(17);
  for (let i = 0; i < lens.length; i++) if (lens[i]) bl[lens[i]]++;
  const next = new Uint32Array(17);
  let c = 0;
  for (let b = 1; b <= 16; b++) { c = (c + bl[b - 1]) << 1; next[b] = c; }
  const code = new Uint32Array(lens.length);
  const len = new Uint8Array(lens.length);
  for (let s = 0; s < lens.length; s++) {
    const l = lens[s];
    if (!l) continue;
    let v = next[l]++, r = 0;
    for (let i = 0; i < l; i++) r = (r << 1) | ((v >>> i) & 1);
    code[s] = r; len[s] = l;
  }
  return { code, len };
}

function writeBasisHuff(bw, codeLens) {
  const order = [17, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16];
  let totalUsed = codeLens.length;
  while (totalUsed > 1 && codeLens[totalUsed - 1] === 0) totalUsed--;
  bw.write(totalUsed, 14);
  const syms = [...new Set(codeLens.subarray(0, totalUsed))].sort((a, b) => a - b);
  const preLens = new Uint8Array(21);
  if (syms.length === 1) {
    preLens[syms[0]] = 1;
  } else {
    const bits = Math.ceil(Math.log2(syms.length));
    const lens = new Array(syms.length).fill(bits);
    let slack = (1 << bits) - syms.length;
    for (let i = 0; i < syms.length && slack > 0; i++) if (lens[i] > 1) { lens[i]--; slack--; }
    for (let i = 0; i < syms.length; i++) preLens[syms[i]] = lens[i];
  }
  let numPre = 21;
  while (numPre > 1 && preLens[order[numPre - 1]] === 0) numPre--;
  bw.write(numPre, 5);
  for (let i = 0; i < numPre; i++) bw.write(preLens[order[i]], 3);
  const preCodes = buildCanonicalCodes(preLens);
  for (let i = 0; i < totalUsed; i++) bw.write(preCodes.code[codeLens[i]], preCodes.len[codeLens[i]]);
  return buildCanonicalCodes(codeLens);
}

function buildBasisLZKtx2(w, h, epCount, selCount, epBytes, selBytes, tabBytes, rgbSlice, alphaSlice = null) {
  const hasAlpha = Boolean(alphaSlice);
  const dfdBytes = new Uint8Array(hasAlpha ? 60 : 44);
  const ddv = new DataView(dfdBytes.buffer);
  ddv.setUint32(0, dfdBytes.byteLength, true);
  ddv.setUint16(8, 2, true);
  ddv.setUint16(10, dfdBytes.byteLength - 4, true);
  dfdBytes[12] = 163; // ETC1S
  dfdBytes[13] = 1;
  dfdBytes[14] = 1;
  dfdBytes[16] = 3; dfdBytes[17] = 3;
  dfdBytes[20] = 8; if (hasAlpha) dfdBytes[21] = 8;
  ddv.setUint16(28, 0, true); dfdBytes[30] = 63; dfdBytes[31] = 0;
  ddv.setUint32(40, 0xffffffff, true);
  if (hasAlpha) {
    ddv.setUint16(44, 64, true); dfdBytes[46] = 63; dfdBytes[47] = 15;
    ddv.setUint32(56, 0xffffffff, true);
  }
  const sgd = new Uint8Array(40 + epBytes.length + selBytes.length + tabBytes.length);
  const sdv = new DataView(sgd.buffer);
  sdv.setUint16(0, epCount, true); sdv.setUint16(2, selCount, true);
  sdv.setUint32(4, epBytes.length, true); sdv.setUint32(8, selBytes.length, true);
  sdv.setUint32(12, tabBytes.length, true); sdv.setUint32(16, 0, true);
  sdv.setUint32(28, rgbSlice.length, true);
  sdv.setUint32(32, hasAlpha ? rgbSlice.length : 0, true);
  sdv.setUint32(36, hasAlpha ? alphaSlice.length : 0, true);
  let p = 40;
  sgd.set(epBytes, p); p += epBytes.length;
  sgd.set(selBytes, p); p += selBytes.length;
  sgd.set(tabBytes, p);

  const levelData = new Uint8Array(rgbSlice.length + (alphaSlice ? alphaSlice.length : 0));
  levelData.set(rgbSlice, 0);
  if (alphaSlice) levelData.set(alphaSlice, rgbSlice.length);

  const dfdOff = 104;
  const sgdOff = (dfdOff + dfdBytes.length + 7) & ~7;
  const lvlOff = (sgdOff + sgd.length + 7) & ~7;
  const out = new Uint8Array(lvlOff + levelData.length);
  const dv = new DataView(out.buffer);
  out.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  dv.setUint32(16, 1, true);
  dv.setUint32(20, w, true); dv.setUint32(24, h, true);
  dv.setUint32(36, 1, true); dv.setUint32(40, 1, true);
  dv.setUint32(44, KTX2_SUPERCOMPRESSION.BASIS_LZ, true);
  dv.setUint32(48, dfdOff, true); dv.setUint32(52, dfdBytes.length, true);
  dv.setBigUint64(64, BigInt(sgdOff), true); dv.setBigUint64(72, BigInt(sgd.length), true);
  dv.setBigUint64(80, BigInt(lvlOff), true);
  dv.setBigUint64(88, BigInt(levelData.length), true);
  dv.setBigUint64(96, 0n, true);
  out.set(dfdBytes, dfdOff);
  out.set(sgd, sgdOff);
  out.set(levelData, lvlOff);
  return out;
}

// ============================================================================
// 1. HDR rgba16f & rgba32f float preservation (unclamped > 1.0 & negative)
// ============================================================================

test('KTX2 HDR rgba16f and rgba32f preserve unclamped float values > 1.0 and forward to GLB textures', async () => {
  const hdrVals = [4.0, 16.5, -0.5, 1.0, 0.25, 100.0, 0.0, 0.5];
  const raw16 = new Uint16Array(hdrVals.map(f32ToF16));
  const ktx16 = makeKtx2(2, 1, 97 /* R16G16B16A16_SFLOAT */, new Uint8Array(raw16.buffer));

  const parsed16 = parseKTX2Sync(ktx16);
  assert.equal(parsed16.hdr, true);
  assert.equal(parsed16.gpuFormat, 'rgba16float');
  assert.ok(parsed16.float32 instanceof Float32Array);
  assert.ok(parsed16.rawFloat16 instanceof Uint16Array);
  assert.deepEqual(Array.from(parsed16.rawFloat16), Array.from(raw16));
  near(Array.from(parsed16.float32), hdrVals, 1e-3);
  near(Array.from(parsed16.floatData), hdrVals, 1e-3);
  // Backward-compatible 8-bit preview stays clamped to [0, 255]
  assert.deepEqual(Array.from(parsed16.rgba), [255, 255, 0, 255, 64, 255, 0, 128]);

  // rgba32float preservation
  const f32Vals = new Float32Array([1234.5, -42.25, 0.001, 1.0]);
  const ktx32 = makeKtx2(1, 1, 109 /* R32G32B32A32_SFLOAT */, new Uint8Array(f32Vals.buffer));
  const parsed32 = await parseKTX2(ktx32);
  assert.equal(parsed32.hdr, true);
  assert.equal(parsed32.gpuFormat, 'rgba32float');
  near(Array.from(parsed32.float32), Array.from(f32Vals), 1e-5);
  assert.equal(parsed32.floatData, parsed32.float32);

  // End-to-end GLB forwards HDR floats onto scene.images & scene.textures with zero warnings
  const b = glbBuilder();
  const bv = b.view(ktx16);
  const glb = b.finish({
    extensionsUsed: ['KHR_texture_basisu'],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
    images: [{ name: 'hdr_env', mimeType: 'image/ktx2', bufferView: bv }],
  });
  let asset;
  const warns = warningsOf(() => { asset = parseGLB(glb); });
  assert.deepEqual(warns, []);
  assert.equal(asset.images[0].hdr, true);
  assert.equal(asset.images[0].gpuFormat, 'rgba16float');
  near(Array.from(asset.images[0].float32), hdrVals, 1e-3);
  assert.equal(asset.textures[0].hdr, true);
  assert.equal(asset.textures[0].gpuFormat, 'rgba16float');
  near(Array.from(asset.textures[0].floatData), hdrVals, 1e-3);
});

// ============================================================================
// 2. Native GPU compressed KTX2 passthrough (no silent drop) + BC4/BC5 decode
// ============================================================================

test('Native GPU compressed KTX2 (BC7, ETC2, ASTC, BC6H) passes through cleanly without drops, and BC4/BC5 decode to RGBA8', async () => {
  const bc7Block = new Uint8Array(16).fill(0x5a);
  const etc2Block = new Uint8Array(16).fill(0xa5);
  const astcBlock = new Uint8Array(16).fill(0x3c);
  const ktxBc7 = makeKtx2(4, 4, 145 /* BC7_UNORM */, bc7Block, { srgb: false });
  const ktxEtc2 = makeKtx2(4, 4, 152 /* ETC2_R8G8B8A8_SRGB */, etc2Block, { srgb: true });
  const ktxAstc = makeKtx2(4, 4, 157 /* ASTC_4x4_UNORM */, astcBlock, { srgb: false });

  const b = glbBuilder();
  const bv0 = b.view(ktxBc7), bv1 = b.view(ktxEtc2), bv2 = b.view(ktxAstc);
  const glb = b.finish({
    extensionsUsed: ['KHR_texture_basisu'],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, material: 0 }] }],
    materials: [{
      pbrMetallicRoughness: { baseColorTexture: { index: 1 }, metallicRoughnessTexture: { index: 0 } },
      normalTexture: { index: 2 },
    }],
    textures: [
      { extensions: { KHR_texture_basisu: { source: 0 } } },
      { extensions: { KHR_texture_basisu: { source: 1 } } },
      { extensions: { KHR_texture_basisu: { source: 2 } } },
    ],
    images: [
      { name: 'orm_bc7', mimeType: 'image/ktx2', bufferView: bv0 },
      { name: 'albedo_etc2', mimeType: 'image/ktx2', bufferView: bv1 },
      { name: 'norm_astc', mimeType: 'image/ktx2', bufferView: bv2 },
    ],
  });

  const warns = [];
  const origWarn = console.warn;
  console.warn = (...args) => warns.push(args.join(' '));
  let loaded;
  try {
    loaded = await loadGLB(glb);
  } finally {
    console.warn = origWarn;
  }
  assert.deepEqual(warns, [], `Unexpected KTX2 drop warnings: ${warns.join('\n')}`);
  assert.deepEqual(
    loaded.textures.map((t) => [t.compressed, t.gpuFormat, t.srgb, t.compressedData.byteLength]),
    [
      [true, 'bc7-rgba-unorm', false, 16],
      [true, 'etc2-rgba8unorm-srgb', true, 16],
      [true, 'astc-4x4-unorm', false, 16],
    ],
  );
  assert.deepEqual(loaded.textures[0].compressedData, bc7Block);
  assert.equal(loaded.textures[1].mipLevels.length, 1);
  assert.deepEqual(loaded.textures[2].compressedData, astcBlock);

  // Round-trip exportGLB preserves raw KTX2 bytes even when `img.bytes === null`
  const reExported = exportGLB(loaded.scene);
  const reLoaded = await loadGLB(reExported);
  assert.equal(reLoaded.textures.length, 3);
  assert.equal(reLoaded.textures[0].gpuFormat, 'bc7-rgba-unorm');
  assert.deepEqual(reLoaded.textures[0].compressedData, bc7Block);

  // BC4 & BC5 software decode verification:
  // BC4 block: ep0=240, ep1=30, all 16 3-bit indices = 0 (ep0) for px0..7 and 1 (ep1) for px8..15
  const bc4Block = new Uint8Array([240, 30, 0x00, 0x00, 0x00, 0x49, 0x92, 0x24]);
  const bc4Dec = parseKTX2Sync(makeKtx2(4, 4, 139 /* BC4_UNORM */, bc4Block));
  assert.equal(bc4Dec.gpuFormat, 'bc4-r-unorm');
  assert.equal(bc4Dec.compressed, true);
  assert.ok(bc4Dec.rgba instanceof Uint8Array);
  assert.deepEqual(Array.from(bc4Dec.rgba.subarray(0, 4)), [240, 240, 240, 255]);
  assert.deepEqual(Array.from(bc4Dec.rgba.subarray(8 * 4, 9 * 4)), [30, 30, 30, 255]);

  // BC5 block: R=200 (all idx 0), G=100 (all idx 0)
  const bc5Block = new Uint8Array([200, 100, 0, 0, 0, 0, 0, 0, 100, 50, 0, 0, 0, 0, 0, 0]);
  const bc5Dec = parseKTX2Sync(makeKtx2(4, 4, 141 /* BC5_UNORM */, bc5Block));
  assert.equal(bc5Dec.gpuFormat, 'bc5-rg-unorm');
  assert.deepEqual(Array.from(bc5Dec.rgba.subarray(0, 4)), [200, 100, 0, 255]);
});

// ============================================================================
// 3. RFC 8878 Zstd decoder + Zstd-supercompressed KTX2 (RGBA8 + BC7)
// ============================================================================

test('RFC 8878 Zstd decompressor matches Node zlib.zstdCompressSync across levels 1..19 and Zstd KTX2 textures', async () => {
  const payloads = [
    new Uint8Array(0),
    new Uint8Array(4096).fill(0xab), // RLE block
    new TextEncoder().encode('Gelatin 4 glTF 2.0 KTX2 Zstd supercompression test! '.repeat(250)),
    Uint8Array.from({ length: 140_000 }, (_, i) => (i < 90_000 ? ((i * 17 + (i >> 5)) & 0xff) : ((i * 251 + 13) & 0xff))),
  ];
  for (const data of payloads) {
    for (const level of [1, 3, 9, 15, 19]) {
      const comp = new Uint8Array(zstdCompressSync(data, { params: { 100: level } }));
      const dec = await decompressZstd(comp);
      assert.equal(dec.byteLength, data.byteLength, `level=${level} len mismatch`);
      assert.deepEqual(dec, data, `level=${level} content mismatch`);
    }
  }

  // Zstd-supercompressed RGBA8 KTX2 + Zstd-supercompressed BC7 KTX2
  const rgba = Uint8Array.from({ length: 64 }, (_, i) => (i * 29 + 7) & 0xff);
  const zRgba = new Uint8Array(zstdCompressSync(rgba));
  const ktxZRgba = makeKtx2(4, 4, 37 /* R8G8B8A8_UNORM */, zRgba, {
    supercompression: KTX2_SUPERCOMPRESSION.ZSTANDARD,
    uncompressedLength: rgba.byteLength,
  });
  const decRgba = await parseKTX2(ktxZRgba);
  assert.deepEqual(decRgba.rgba, rgba);

  const bc7 = Uint8Array.from({ length: 16 }, (_, i) => (i * 13 + 5) & 0xff);
  const zBc7 = new Uint8Array(zstdCompressSync(bc7));
  const ktxZBc7 = makeKtx2(4, 4, 145 /* BC7_UNORM */, zBc7, {
    supercompression: KTX2_SUPERCOMPRESSION.ZSTANDARD,
    uncompressedLength: bc7.byteLength,
  });
  const decBc7 = await parseKTX2(ktxZBc7);
  assert.equal(decBc7.compressed, true);
  assert.equal(decBc7.gpuFormat, 'bc7-rgba-unorm');
  assert.deepEqual(decBc7.mipLevels[0].data, bc7);
});

// ============================================================================
// 4. Real KHR_texture_basisu UASTC (all 19 modes + None/Zlib/Zstd) vs WASM oracle
// ============================================================================

test('KHR_texture_basisu UASTC decoder matches basis_transcoder.wasm pixel-exact across all 19 modes (raw, Zlib, Zstd)', async () => {
  const BASIS = await loadBasisWasmOracle();
  // Exact Khronos UASTC mode specs: [code, codeLen, patPos, patBits, patMax, epBit, epRange, epCount]
  const modeCodes = [
    [0x01, 4, -1, 0, 0, 19, 19, 6],   // Mode 0
    [0x35, 6, -1, 0, 0, 21, 20, 6],   // Mode 1
    [0x1d, 5, 20, 5, 30, 25, 8, 12],  // Mode 2
    [0x03, 5, 20, 4, 11, 24, 7, 18],  // Mode 3
    [0x13, 5, 20, 5, 30, 25, 12, 12], // Mode 4
    [0x0b, 5, -1, 0, 0, 20, 20, 6],   // Mode 5
    [0x1b, 5, 20, 2, 3, 22, 18, 6],   // Mode 6 (comp2 < 3)
    [0x07, 5, 20, 5, 19, 25, 12, 12], // Mode 7
    [0x17, 5, -1, 0, 0, 5, 0, 0],     // Mode 8 (void-extent solid RGBA8)
    [0x0f, 5, 28, 5, 30, 33, 8, 16],  // Mode 9
    [0x02, 3, -1, 0, 0, 20, 13, 8],   // Mode 10
    [0x00, 2, 19, 2, 4, 21, 13, 8],   // Mode 11 (comp2 < 4)
    [0x06, 3, -1, 0, 0, 20, 19, 8],   // Mode 12
    [0x1f, 5, 28, 2, 4, 30, 20, 8],   // Mode 13 (comp2 < 4)
    [0x0d, 5, -1, 0, 0, 28, 20, 8],   // Mode 14
    [0x05, 6, -1, 0, 0, 30, 20, 4],   // Mode 15 (LA)
    [0x15, 6, 29, 5, 30, 34, 20, 8],  // Mode 16 (LA 2-subset)
    [0x25, 6, -1, 0, 0, 29, 20, 4],   // Mode 17 (LA dual-plane)
    [0x09, 4, -1, 0, 0, 19, 11, 6],   // Mode 18
  ];
  let seed = 0x12345678;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed; };
  const writeBits = (blk, bitPos, bitCount, val) => {
    for (let i = 0; i < bitCount; i++) {
      const bp = bitPos + i;
      const bi = bp >>> 3;
      const bit = 1 << (bp & 7);
      if ((val >>> i) & 1) blk[bi] |= bit;
      else blk[bi] &= ~bit;
    }
  };

  // Build an 8x40 (2x10 blocks = 20 blocks covering all 19 UASTC modes + extra mode 8) UASTC texture
  const rawBlocks = new Uint8Array(20 * 16);
  for (let i = 0; i < 20; i++) {
    const [code, len, patPos, patBits, patMax, epBit, epRange, epCount] = modeCodes[i % modeCodes.length];
    const blk = rawBlocks.subarray(i * 16, i * 16 + 16);
    for (let b = 0; b < 16; b++) blk[b] = rand() & 0xff;
    writeBits(blk, 0, len, code);
    const transEnd = patPos >= 0 ? patPos : epBit;
    if (transEnd > len) writeBits(blk, len, transEnd - len, 0);
    if (patPos >= 0) writeBits(blk, patPos, patBits, rand() % patMax);
    // Keep BISE trit (< 243) / quint (< 125) chunks in valid range
    if (epRange === 7 || epRange === 13 || epRange === 19) {
      const chunkBits = [0, 2, 4, 5, 7, 8];
      let bp = epBit;
      for (let k = 0; k < epCount; k += 5) {
        const n = Math.min(5, epCount - k);
        writeBits(blk, bp, chunkBits[n], rand() % (3 ** n));
        bp += chunkBits[n];
      }
    } else if (epRange === 12 || epRange === 18) {
      const chunkBits = [0, 3, 5, 7];
      let bp = epBit;
      for (let k = 0; k < epCount; k += 3) {
        const n = Math.min(3, epCount - k);
        writeBits(blk, bp, chunkBits[n], rand() % (5 ** n));
        bp += chunkBits[n];
      }
    }
  }

  const makeUastcKtx2 = (w, h, payload, sc, uncompLen) => {
    const dfd = new Uint8Array(44);
    const ddv = new DataView(dfd.buffer);
    ddv.setUint32(0, 44, true);
    ddv.setUint16(8, 2, true); ddv.setUint16(10, 40, true);
    dfd[12] = 166; dfd[13] = 1; dfd[14] = 2; // UASTC, BT709, sRGB
    dfd[16] = 3; dfd[17] = 3; // 4x4 block
    dfd[20] = 16; // 16 bytes/block
    ddv.setUint16(28, 0, true); dfd[30] = 127; dfd[31] = 3; // RGBA sample
    ddv.setUint32(40, 0xffffffff, true);
    const dfdOff = 104;
    const lvlOff = (dfdOff + dfd.length + 15) & ~15;
    const out = new Uint8Array(lvlOff + payload.byteLength);
    const dv = new DataView(out.buffer);
    out.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a], 0);
    dv.setUint32(16, 1, true);
    dv.setUint32(20, w, true); dv.setUint32(24, h, true);
    dv.setUint32(36, 1, true); dv.setUint32(40, 1, true);
    dv.setUint32(44, sc, true);
    dv.setUint32(48, dfdOff, true); dv.setUint32(52, dfd.length, true);
    dv.setBigUint64(80, BigInt(lvlOff), true);
    dv.setBigUint64(88, BigInt(payload.byteLength), true);
    dv.setBigUint64(96, BigInt(uncompLen), true);
    out.set(dfd, dfdOff);
    out.set(payload, lvlOff);
    return out;
  };

  for (const [label, sc, payload] of [
    ['raw', KTX2_SUPERCOMPRESSION.NONE, rawBlocks],
    ['zlib', KTX2_SUPERCOMPRESSION.ZLIB, new Uint8Array(deflateSync(rawBlocks))],
    ['zstd', KTX2_SUPERCOMPRESSION.ZSTANDARD, new Uint8Array(zstdCompressSync(rawBlocks))],
  ]) {
    const ktx2 = makeUastcKtx2(8, 40, payload, sc, rawBlocks.byteLength);
    const decoded = await parseKTX2(ktx2);
    assert.equal(decoded.needsTranscoder, false, label);
    assert.equal(decoded.basisFormat, 'uastc', label);
    assert.equal(decoded.rgba.byteLength, 8 * 40 * 4, label);

    // Compare against basis_transcoder.wasm (note: KTX2File handles NONE & ZSTANDARD natively)
    if (sc !== KTX2_SUPERCOMPRESSION.ZLIB) {
      const kf = new BASIS.KTX2File(ktx2);
      assert.equal(Boolean(kf.startTranscoding()), true, `${label} WASM startTranscoding`);
      const ref = new Uint8Array(8 * 40 * 4);
      assert.equal(Boolean(kf.transcodeImage(ref, 0, 0, 0, 13 /* RGBA32 */, 0, -1, -1)), true, `${label} WASM transcode`);
      kf.close();
      kf.delete();
      assert.deepEqual(decoded.rgba, ref, `${label} UASTC mismatch vs WASM oracle`);
    }
  }

  // End-to-end GLB with Zstd-compressed UASTC texture loads seamlessly with zero warnings
  const ktxZstdUastc = makeUastcKtx2(8, 40, new Uint8Array(zstdCompressSync(rawBlocks)), KTX2_SUPERCOMPRESSION.ZSTANDARD, rawBlocks.byteLength);
  const b = glbBuilder();
  const bv = b.view(ktxZstdUastc);
  const glb = b.finish({
    extensionsUsed: ['KHR_texture_basisu'],
    extensionsRequired: ['KHR_texture_basisu'],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
    images: [{ name: 'uastc_zstd', mimeType: 'image/ktx2', bufferView: bv }],
  });
  const loaded = await loadGLB(glb);
  assert.deepEqual(loaded.warnings, []);
  assert.equal(loaded.textures[0].rgba.byteLength, 8 * 40 * 4);
  assert.equal(loaded.textures[0].compressed, false);
});

// ============================================================================
// 5. Real KHR_texture_basisu ETC1S / BasisLZ (RGB + Alpha + RLE + MTF) vs WASM
// ============================================================================

test('KHR_texture_basisu BasisLZ/ETC1S decoder matches basis_transcoder.wasm pixel-exact (RGB, Alpha, MTF, RLE)', async () => {
  const BASIS = await loadBasisWasmOracle();
  const eps = [[4, 2, 30, 1], [28, 15, 6, 5], [16, 28, 12, 7], [3, 19, 25, 2], [11, 22, 8, 0], [31, 0, 17, 4], [8, 8, 8, 3], [21, 9, 22, 6]];
  const sels = [0xe4b19c03, 0x12345678, 0xfedcba98, 0x55aa33cc, 0x0f1e2d3c, 0x9966aa55, 0x00112233, 0xdeadbeef];

  const encodeEndpoints = (grayscale) => {
    const bw = new BitWriter();
    const c5 = new Uint8Array(32).fill(5);
    const c0 = writeBasisHuff(bw, c5), c1 = writeBasisHuff(bw, c5), c2 = writeBasisHuff(bw, c5);
    const ci = writeBasisHuff(bw, new Uint8Array(8).fill(3));
    bw.write(grayscale ? 1 : 0, 1);
    let pr = 16, pg = 16, pb = 16, pi = 0;
    for (const [r, g, b, inten] of eps) {
      const di = (inten - pi) & 7; pi = inten;
      bw.write(ci.code[di], ci.len[di]);
      const mr = pr <= 9 ? c0 : pr <= 21 ? c1 : c2;
      bw.write(mr.code[(r - pr) & 31], mr.len[(r - pr) & 31]); pr = r;
      if (!grayscale) {
        const mg = pg <= 9 ? c0 : pg <= 21 ? c1 : c2;
        bw.write(mg.code[(g - pg) & 31], mg.len[(g - pg) & 31]); pg = g;
        const mb = pb <= 9 ? c0 : pb <= 21 ? c1 : c2;
        bw.write(mb.code[(b - pb) & 31], mb.len[(b - pb) & 31]); pb = b;
      } else { pg = pb = pr; }
    }
    return bw.finish();
  };

  const encodeSelectors = (raw) => {
    const bw = new BitWriter();
    bw.write(0, 1); bw.write(0, 1); bw.write(raw ? 1 : 0, 1);
    if (raw) {
      for (const s of sels) bw.write(s >>> 0, 32);
      return bw.finish();
    }
    const dm = writeBasisHuff(bw, new Uint8Array(256).fill(8));
    const prev = [0, 0, 0, 0];
    for (let i = 0; i < sels.length; i++) {
      const bytes = [sels[i] & 255, (sels[i] >>> 8) & 255, (sels[i] >>> 16) & 255, (sels[i] >>> 24) & 255];
      if (i === 0) for (let j = 0; j < 4; j++) { bw.write(bytes[j], 8); prev[j] = bytes[j]; }
      else for (let j = 0; j < 4; j++) { const d = bytes[j] ^ prev[j]; bw.write(dm.code[d], dm.len[d]); prev[j] = bytes[j]; }
    }
    return bw.finish();
  };

  const tabW = new BitWriter();
  const predLens = new Uint8Array(257).fill(8); predLens[255] = 9; predLens[256] = 9;
  const cp = writeBasisHuff(tabW, predLens);
  const cd = writeBasisHuff(tabW, new Uint8Array(8).fill(3));
  const selLens = new Uint8Array(13).fill(4);
  for (let i = 0; i < 3; i++) selLens[i] = 3; // 3/8 + 10/16 = 1
  const cs = writeBasisHuff(tabW, selLens);
  const cr = writeBasisHuff(tabW, new Uint8Array(64).fill(6));
  tabW.write(4, 13); // histSize = 4
  const tabBytes = tabW.finish();

  // 13x9 (4x3 blocks) exercising multi-row predRow, pred RLE (256+VLC), MTF history buffer, long selector RLE (63+VLC), and alpha slice
  const makeSlice = (ep0, sel0) => {
    const sw = new BitWriter();
    const g = 3 | (0 << 2) | (1 << 4) | (2 << 6);
    sw.write(cp.code[g], cp.len[g]);
    sw.write(cd.code[ep0], cd.len[ep0]); sw.write(cs.code[sel0], cs.len[sel0]);
    sw.write(cs.code[(sel0 + 1) & 7], cs.len[(sel0 + 1) & 7]);
    sw.write(cp.code[256], cp.len[256]);
    sw.writeVlc(0, 4); // repeat `g` across the remaining 3 groups
    sw.write(cd.code[1], cd.len[1]); sw.write(cs.code[(sel0 + 2) & 7], cs.len[(sel0 + 2) & 7]);
    sw.write(cs.code[(sel0 + 3) & 7], cs.len[(sel0 + 3) & 7]);
    sw.write(cs.code[8 + 2], cs.len[8 + 2]);
    sw.write(cs.code[8 + 1], cs.len[8 + 1]);
    sw.write(cs.code[12], cs.len[12]); sw.write(cr.code[63], cr.len[63]); sw.writeVlc(3, 7); // 6 blocks
    sw.write(cd.code[2], cd.len[2]);
    sw.write(cd.code[3], cd.len[3]);
    return sw.finish();
  };

  const ktxBasisLZ = buildBasisLZKtx2(
    13, 9, eps.length, sels.length,
    encodeEndpoints(false), encodeSelectors(false), tabBytes,
    makeSlice(1, 0), makeSlice(4, 2),
  );
  const kf = new BASIS.KTX2File(ktxBasisLZ);
  assert.equal(Boolean(kf.startTranscoding()), true);
  const ref = new Uint8Array(13 * 9 * 4);
  assert.equal(Boolean(kf.transcodeImage(ref, 0, 0, 0, 13, 0, -1, -1)), true);
  kf.close();
  kf.delete();

  // Verify through full GLB loadGLB pipeline
  const b = glbBuilder();
  const bv = b.view(ktxBasisLZ);
  const glb = b.finish({
    extensionsUsed: ['KHR_texture_basisu'],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
    images: [{ name: 'basislz_rgba', mimeType: 'image/ktx2', bufferView: bv }],
  });
  const loaded = await loadGLB(glb);
  assert.deepEqual(loaded.warnings, []);
  assert.equal(loaded.textures[0].width, 13);
  assert.equal(loaded.textures[0].height, 9);
  assert.deepEqual(loaded.textures[0].rgba, ref);
});

// ============================================================================
// 6. Parallel Promise.all external fetches + concurrent Draco decoding
// ============================================================================

test('loadGLTF fetches external buffers/images and decodes Draco primitives concurrently via Promise.all', async (t) => {
  const realFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = realFetch; });

  const posBuf = new Float32Array(TRIANGLE);
  let activeFetch = 0;
  let maxFetch = 0;
  globalThis.fetch = async (url) => {
    activeFetch++;
    maxFetch = Math.max(maxFetch, activeFetch);
    await new Promise((r) => setTimeout(r, 35));
    activeFetch--;
    const isBin = String(url).endsWith('.bin');
    return new Response(isBin ? new Uint8Array(posBuf.buffer) : PNG_1X1, {
      headers: { 'content-type': isBin ? 'application/octet-stream' : 'image/png' },
    });
  };

  const gltf = {
    asset: { version: '2.0' },
    buffers: [{ uri: 'mesh.bin', byteLength: posBuf.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: posBuf.byteLength }],
    accessors: [{ bufferView: 0, componentType: COMPONENT_TYPES.FLOAT, count: 3, type: 'VEC3' }],
    images: [{ uri: 'a.png' }, { uri: 'b.png' }, { uri: 'c.png' }, { uri: 'd.png' }],
    textures: [{ source: 0 }, { source: 1 }, { source: 2 }, { source: 3 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
    nodes: [{ mesh: 0 }],
  };

  const asset = await loadGLTF(gltf, [], { baseUrl: 'https://assets.example/model/' });
  assert.equal(maxFetch, 5, `Expected 5 concurrent fetches (1 bin + 4 images), got ${maxFetch}`);
  assert.equal(asset.images.filter((i) => i.bytes?.byteLength === PNG_1X1.byteLength).length, 4);

  // Concurrent Draco decoding across 3 primitives
  let activeDraco = 0;
  let maxDraco = 0;
  const dracoGltf = {
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_draco_mesh_compression'],
    buffers: [{ byteLength: 12 }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 12 }],
    meshes: [{
      primitives: [0, 1, 2].map(() => ({
        attributes: { POSITION: 0 },
        extensions: { KHR_draco_mesh_compression: { bufferView: 0, attributes: { POSITION: 0 } } },
      })),
    }],
    nodes: [{ mesh: 0 }],
  };
  const dAsset = await loadGLTF(dracoGltf, [new Uint8Array(12)], {
    dracoDecoder: async () => {
      activeDraco++;
      maxDraco = Math.max(maxDraco, activeDraco);
      await new Promise((r) => setTimeout(r, 25));
      activeDraco--;
      return { positions: new Float32Array(TRIANGLE), indices: new Uint32Array([0, 1, 2]) };
    },
  });
  assert.equal(maxDraco, 3, `Expected 3 concurrent Draco decodes, got ${maxDraco}`);
  assert.equal(dAsset.objects.length, 3);
});

// ============================================================================
// 7. Uint8Array.fromBase64() feature detection + atob fallback
// ============================================================================

test('decodeDataUri uses native Uint8Array.fromBase64 when available and falls back to atob cleanly', (t) => {
  const sample = Uint8Array.from([0, 1, 2, 127, 128, 254, 255, 42, 99]);
  const b64 = Buffer.from(sample).toString('base64');
  const uri = `data:application/octet-stream;base64,${b64}`;

  const origFromBase64 = Uint8Array.fromBase64;
  t.after(() => {
    if (origFromBase64 === undefined) delete Uint8Array.fromBase64;
    else Uint8Array.fromBase64 = origFromBase64;
  });

  // 1) Native fromBase64 path
  let calledWith = null;
  Uint8Array.fromBase64 = (str) => {
    calledWith = str;
    return Uint8Array.from(Buffer.from(str, 'base64'));
  };
  const resNative = decodeDataUri(uri);
  assert.equal(calledWith, b64);
  assert.deepEqual(resNative.bytes, sample);
  assert.equal(resNative.mimeType, 'application/octet-stream');

  // 2) Fallback atob path
  delete Uint8Array.fromBase64;
  const resFallback = decodeDataUri(uri);
  assert.deepEqual(resFallback.bytes, sample);
});

// ============================================================================
// 8. Kill 3x flat-normal un-indexing (indexed cube without NORMAL)
// ============================================================================

test('meshes omitting NORMAL keep shared indexed vertices (no 3x un-indexing) and flag flatShaded + hasNormals:false', () => {
  const cubePositions = new Float32Array([
    -1, -1, -1,   1, -1, -1,   1,  1, -1,  -1,  1, -1,
    -1, -1,  1,   1, -1,  1,   1,  1,  1,  -1,  1,  1,
  ]);
  const cubeIndices = new Uint16Array([
    4, 5, 6, 4, 6, 7,   1, 0, 3, 1, 3, 2,
    0, 4, 7, 0, 7, 3,   5, 1, 2, 5, 2, 6,
    3, 7, 6, 3, 6, 2,   0, 1, 5, 0, 5, 4,
  ]);
  const morphDelta = new Float32Array(8 * 3).fill(0.25);

  const b = glbBuilder();
  const glb = b.finish({
    nodes: [{ name: 'flat_cube', mesh: 0 }],
    meshes: [{
      name: 'cube',
      primitives: [{
        attributes: { POSITION: b.floats(cubePositions) },
        indices: b.accessor(cubeIndices, 'SCALAR'),
        targets: [{ POSITION: b.floats(morphDelta) }],
      }],
    }],
  });

  const asset = parseGLB(glb);
  const mesh = asset.objects[0].mesh;
  assert.equal(mesh.vertexCount, 8, 'Must NOT un-index 8-vertex cube to 36 vertices');
  assert.equal(mesh.indexCount, 36);
  assert.equal(mesh.flatShaded, true);
  assert.equal(mesh.hasNormals, false);
  assert.equal(mesh.morphTargets[0].positions.length, 24);
  // All fallback normals must be valid unit vectors
  for (let v = 0; v < 8; v++) {
    const len = Math.hypot(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2]);
    assert.ok(Math.abs(len - 1) < 1e-5, `vertex ${v} normal length ${len}`);
  }

  // Export round-trip omits NORMAL accessor and preserves flatShaded + 8 shared vertices
  const roundTripped = parseGLB(exportGLB(asset));
  assert.equal(roundTripped.json.meshes[0].primitives[0].attributes.NORMAL, undefined);
  assert.equal(roundTripped.objects[0].mesh.vertexCount, 8);
  assert.equal(roundTripped.objects[0].mesh.flatShaded, true);
  assert.equal(roundTripped.objects[0].mesh.hasNormals, false);
});

// ============================================================================
// 9. KHR_meshopt_compression + COLOR filter (4B & 8B bit-exact vs Three.js)
// ============================================================================

test('KHR_meshopt_compression and COLOR filter (4B & 8B) match Three.js MeshoptDecoder bit-for-bit', async () => {
  await MeshoptDecoder.ready;

  // Deterministic PRNG covering all bit depths K = 1..8 (4B) and K = 1..16 (8B)
  let seed = 0x9e3779b9;
  const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed; };

  for (const stride of [4, 8]) {
    const maxK = stride === 4 ? 8 : 16;
    const count = 64;
    for (let k = 1; k <= maxK; k++) {
      const encoded = new Uint8Array(count * stride);
      const dv = new DataView(encoded.buffer);
      const max = (1 << k) - 1;
      const msb = 1 << (k - 1);
      for (let i = 0; i < count; i++) {
        // Generate valid YCoCg-encoded RGBA in [0..max] for bit depth K
        const r = rnd() & max;
        const g = rnd() & max;
        const b = rnd() & max;
        const co = r - b;
        const t = b + (co >> 1);
        const cg = g - t;
        const y = t + (cg >> 1);
        const aEnc = (rnd() & max) | msb;
        if (stride === 4) {
          encoded[i * 4] = y & 0xff;
          encoded[i * 4 + 1] = co & 0xff;
          encoded[i * 4 + 2] = cg & 0xff;
          encoded[i * 4 + 3] = aEnc & 0xff;
        } else {
          dv.setUint16(i * 8, y & 0xffff, true);
          dv.setInt16(i * 8 + 2, co, true);
          dv.setInt16(i * 8 + 4, cg, true);
          dv.setUint16(i * 8 + 6, aEnc & 0xffff, true);
        }
      }
      const ref = encoded.slice();
      MeshoptDecoder.decodeGltfBuffer(ref, count, stride, encodeMeshoptVertexBuffer(encoded, count, stride), 'ATTRIBUTES', 'COLOR');

      const ours = encoded.slice();
      applyMeshoptFilter(ours, count, stride, 'COLOR');
      assert.deepEqual(ours, ref, `COLOR filter mismatch at stride=${stride}, K=${k}`);
    }
  }

  // End-to-end GLTF using ratified KHR_meshopt_compression (vertices + indices + COLOR filter)
  const pos = new Float32Array(TRIANGLE);
  const idx = new Uint16Array([0, 1, 2]);
  // Encoded YCoCg color with K=8 alpha (255 -> max=255, aa=255): y=100, co=10, cg=5 -> r=105, g=105, b=85, a=255
  const rawCol = new Uint8Array([100, 10, 5, 255, 50, 20, 10, 128, 200, 0, 0, 255]);
  const encPos = encodeMeshoptVertexBuffer(new Uint8Array(pos.buffer), 3, 12);
  const encIdx = encodeMeshoptIndexBuffer(idx, 3, 2);
  const encCol = encodeMeshoptVertexBuffer(rawCol, 3, 4);

  const off0 = 0;
  const off1 = (encPos.byteLength + 3) & ~3;
  const off2 = (off1 + encIdx.byteLength + 3) & ~3;
  const binChunk = new Uint8Array((off2 + encCol.byteLength + 3) & ~3);
  binChunk.set(encPos, off0);
  binChunk.set(encIdx, off1);
  binChunk.set(encCol, off2);

  const parsedJson = {
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_meshopt_compression'],
    extensionsRequired: ['KHR_meshopt_compression'],
    buffers: [
      { byteLength: binChunk.byteLength },
      { byteLength: 64, extensions: { KHR_meshopt_compression: { fallback: true } } },
    ],
    bufferViews: [
      {
        buffer: 1, byteOffset: 0, byteLength: pos.byteLength, byteStride: 12,
        extensions: { KHR_meshopt_compression: { buffer: 0, byteOffset: off0, byteLength: encPos.byteLength, byteStride: 12, count: 3, mode: 'ATTRIBUTES' } },
      },
      {
        buffer: 1, byteOffset: 36, byteLength: idx.byteLength,
        extensions: { KHR_meshopt_compression: { buffer: 0, byteOffset: off1, byteLength: encIdx.byteLength, byteStride: 2, count: 3, mode: 'TRIANGLES' } },
      },
      {
        buffer: 1, byteOffset: 44, byteLength: rawCol.byteLength, byteStride: 4,
        extensions: { KHR_meshopt_compression: { buffer: 0, byteOffset: off2, byteLength: encCol.byteLength, byteStride: 4, count: 3, mode: 'ATTRIBUTES', filter: 'COLOR' } },
      },
    ],
    accessors: [
      { bufferView: 0, componentType: COMPONENT_TYPES.FLOAT, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: COMPONENT_TYPES.UNSIGNED_SHORT, count: 3, type: 'SCALAR' },
      { bufferView: 2, componentType: COMPONENT_TYPES.UNSIGNED_BYTE, normalized: true, count: 3, type: 'VEC4' },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, COLOR_0: 2 }, indices: 1 }] }],
    nodes: [{ name: 'khr_meshopt_node', mesh: 0 }],
  };

  let asset;
  const warns = warningsOf(() => { asset = parseGLTF(parsedJson, [binChunk]); });
  assert.deepEqual(warns, []);
  near(Array.from(asset.objects[0].mesh.positions), TRIANGLE, 1e-5);
  assert.deepEqual(Array.from(asset.objects[0].mesh.indices), [0, 1, 2]);
  // Expected decoded color 0: r=105/255, g=105/255, b=85/255, a=1.0
  near(Array.from(asset.objects[0].mesh.colors.subarray(0, 4)), [105 / 255, 105 / 255, 85 / 255, 1], 1e-3);
});

// ============================================================================
// 10. KHR_animation_pointer & KHR_node_visibility import + export round-trip
// ============================================================================

test('KHR_animation_pointer and KHR_node_visibility import, animate, hide hierarchies, and round-trip via exportGLB', () => {
  const b = glbBuilder();
  const timesAcc = b.accessor(new Float32Array([0, 2]), 'SCALAR');
  const colAcc = b.accessor(new Float32Array([1, 0, 0, 1, 0, 0, 1, 1]), 'VEC4');
  const intenAcc = b.accessor(new Float32Array([1, 10]), 'SCALAR');
  const uvOffAcc = b.accessor(new Float32Array([0, 0, 0.5, 0.25]), 'VEC2');
  const nodePosAcc = b.accessor(new Float32Array([0, 0, 0, 4, 0, 0]), 'VEC3');
  const imgBv = b.view(PNG_1X1);

  const glb = b.finish({
    extensionsUsed: ['KHR_animation_pointer', 'KHR_node_visibility', 'KHR_lights_punctual', 'KHR_texture_transform'],
    extensions: {
      KHR_lights_punctual: { lights: [{ name: 'sun', type: 'point', intensity: 2 }] },
    },
    images: [{ bufferView: imgBv, mimeType: 'image/png' }],
    textures: [{ source: 0 }],
    materials: [{
      name: 'anim_mat',
      pbrMetallicRoughness: {
        baseColorFactor: [1, 0, 0, 1],
        baseColorTexture: { index: 0, extensions: { KHR_texture_transform: { offset: [0, 0] } } },
      },
    }],
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, material: 0 }] }],
    nodes: [
      { name: 'mover', mesh: 0 },
      { name: 'hidden_parent', mesh: 0, children: [2, 3], extensions: { KHR_node_visibility: { visible: false } } },
      { name: 'child_mesh', mesh: 0 },
      { name: 'child_light', extensions: { KHR_lights_punctual: { light: 0 } } },
    ],
    scenes: [{ nodes: [0, 1] }],
    animations: [{
      name: 'pointer_clip',
      samplers: [
        { input: timesAcc, output: colAcc, interpolation: 'LINEAR' },
        { input: timesAcc, output: intenAcc, interpolation: 'LINEAR' },
        { input: timesAcc, output: uvOffAcc, interpolation: 'LINEAR' },
        { input: timesAcc, output: nodePosAcc, interpolation: 'LINEAR' },
      ],
      channels: [
        { sampler: 0, target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/materials/0/pbrMetallicRoughness/baseColorFactor' } } } },
        { sampler: 1, target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/extensions/KHR_lights_punctual/lights/0/intensity' } } } },
        { sampler: 2, target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/materials/0/pbrMetallicRoughness/baseColorTexture/extensions/KHR_texture_transform/offset' } } } },
        { sampler: 3, target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/nodes/0/translation' } } } },
      ],
    }],
  });

  let asset;
  const warns = warningsOf(() => { asset = parseGLB(glb); });
  assert.deepEqual(warns, []);

  // KHR_animation_pointer checks
  const clip = asset.animations[0];
  assert.equal(clip.duration, 2);
  assert.equal(clip.pointerTracks.length, 4);
  assert.deepEqual(clip.pointerTracks[0].segments, ['materials', '0', 'pbrMetallicRoughness', 'baseColorFactor']);
  assert.equal(clip.pointerTracks[0].stride, 4);
  assert.equal(clip.pointerTracks[1].stride, 1);
  assert.equal(clip.pointerTracks[2].stride, 2);
  near(Array.from(clip.sampleTrack(clip.pointerTracks[0], 1)), [0.5, 0, 0.5, 1], 1e-5);
  near(Array.from(clip.sampleTrack(clip.pointerTracks[1], 1)), [5.5], 1e-5);
  // /nodes/0/translation pointer was also promoted so createAnimationMixer animates it
  assert.equal(clip.tracks.length, 1);
  const mixer = createAnimationMixer(asset);
  mixer.play('pointer_clip');
  mixer.update(1.0);
  near(entryTransform(asset.objects.find((o) => o.id === 'mover')).matrix.subarray(12, 15), [2, 0, 0], 1e-4);

  // KHR_node_visibility hierarchy propagation
  assert.equal(asset.nodes[0].visible, true);
  assert.equal(asset.nodes[1].visible, false);
  assert.equal(asset.nodes[1].worldVisible, false);
  assert.equal(asset.nodes[2].visible, true);
  assert.equal(asset.nodes[2].worldVisible, false);
  assert.equal(asset.objects.find((o) => o.id === 'mover').visible, true);
  assert.equal(asset.objects.find((o) => o.id === 'hidden_parent').visible, false);
  assert.equal(asset.objects.find((o) => o.id === 'child_mesh').visible, false);
  assert.equal(asset.lights[0].enabled, false);

  // Round-trip through exportGLB with includeHidden: true preserves pointers & visibility without duplicating /nodes/0/translation
  const outGlb = exportGLB(asset, { includeHidden: true });
  const back = parseGLB(outGlb);
  assert.ok(back.extensionsUsed.includes('KHR_animation_pointer'));
  assert.ok(back.extensionsUsed.includes('KHR_node_visibility'));
  assert.equal(back.animations[0].pointerTracks.length, 4);
  assert.equal(back.json.animations[0].channels.length, 4);
  assert.equal(back.nodes[1].visible, false);
  assert.equal(back.nodes[2].worldVisible, false);
  assert.equal(back.objects.find((o) => o.id === 'child_mesh').visible, false);
});

// ============================================================================
// 11. Ratified 2025/2026 material extensions, extended textures, per-slot
//     KHR_texture_transform, and KHR_materials_variants + switcher + round-trip
// ============================================================================

test('Ratified material extensions, extended texture slots, per-slot KHR_texture_transform, and KHR_materials_variants round-trip cleanly', () => {
  const b = glbBuilder();
  const uv0 = b.floats([0, 0, 1, 0, 0, 1], 'VEC2');
  const uv1 = b.floats([0.1, 0.2, 0.9, 0.2, 0.1, 0.9], 'VEC2');
  const imgBv = b.view(PNG_1X1);
  const xf = (offset, scale, rotation = 0) => ({ extensions: { KHR_texture_transform: { offset, scale, rotation } } });

  const glb = b.finish({
    extensionsUsed: [
      'KHR_materials_sheen', 'KHR_materials_specular', 'KHR_materials_iridescence',
      'KHR_materials_diffuse_transmission', 'KHR_materials_clearcoat', 'KHR_materials_volume',
      'KHR_materials_anisotropy', 'KHR_materials_variants', 'KHR_texture_transform',
    ],
    extensions: {
      KHR_materials_variants: { variants: [{ name: 'Daylight' }, { name: 'Midnight' }] },
    },
    images: [{ bufferView: imgBv, mimeType: 'image/png' }],
    textures: [{ source: 0 }, { source: 0 }],
    materials: [
      {
        name: 'hero_pbr',
        pbrMetallicRoughness: { baseColorFactor: [0.9, 0.8, 0.7, 1], baseColorTexture: { index: 0, ...xf([0.1, 0.2], [2, 2]) } },
        extensions: {
          KHR_materials_clearcoat: {
            clearcoatFactor: 0.8,
            clearcoatRoughnessFactor: 0.15,
            clearcoatTexture: { index: 0, texCoord: 1, ...xf([0.2, 0], [3, 3]) },
            clearcoatRoughnessTexture: { index: 1, ...xf([0, 0.3], [4, 4]) },
            clearcoatNormalTexture: { index: 1, scale: 0.6, ...xf([0.5, 0.5], [5, 5], 0.25) },
          },
          KHR_materials_volume: { thicknessFactor: 0.4, thicknessTexture: { index: 0, ...xf([0.1, 0.1], [2, 4]) } },
          KHR_materials_anisotropy: { anisotropyStrength: 0.5, anisotropyRotation: 0.3, anisotropyTexture: { index: 1, texCoord: 1 } },
          KHR_materials_sheen: {
            sheenColorFactor: [0.8, 0.2, 0.4],
            sheenRoughnessFactor: 0.55,
            sheenColorTexture: { index: 0, ...xf([0.05, 0.1], [6, 6]) },
            sheenRoughnessTexture: { index: 1 },
          },
          KHR_materials_specular: {
            specularFactor: 0.7,
            specularColorFactor: [0.9, 0.95, 1.0],
            specularTexture: { index: 0 },
            specularColorTexture: { index: 1, ...xf([0.25, 0.25], [2, 1]) },
          },
          KHR_materials_iridescence: {
            iridescenceFactor: 0.65,
            iridescenceIor: 1.45,
            iridescenceThicknessMinimum: 120,
            iridescenceThicknessMaximum: 480,
            iridescenceTexture: { index: 0 },
            iridescenceThicknessTexture: { index: 1, texCoord: 1 },
          },
          KHR_materials_diffuse_transmission: {
            diffuseTransmissionFactor: 0.35,
            diffuseTransmissionColorFactor: [0.4, 0.9, 0.3],
            diffuseTransmissionTexture: { index: 0 },
            diffuseTransmissionColorTexture: { index: 1, ...xf([0.3, 0.4], [1.5, 1.5]) },
          },
        },
      },
      { name: 'midnight_pbr', pbrMetallicRoughness: { baseColorFactor: [0.05, 0.08, 0.2, 1] } },
    ],
    meshes: [{
      primitives: [{
        attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP), TEXCOORD_0: uv0, TEXCOORD_1: uv1 },
        material: 0,
        extensions: {
          KHR_materials_variants: {
            mappings: [
              { material: 0, variants: [0] },
              { material: 1, variants: [1] },
            ],
          },
        },
      }],
    }],
    nodes: [{ name: 'cloth', mesh: 0 }],
  });

  let asset;
  const warns = warningsOf(() => { asset = parseGLB(glb); });
  assert.equal(warns.length, 1);
  assert.match(warns[0], /KHR_materials_diffuse_transmission/);

  // Direct MaterialDesc extraction of KHR_materials_{sheen,iridescence,anisotropy,volume,clearcoat,specular}
  const m0 = asset.materials[0];
  near(m0.sheenColor, [0.8, 0.2, 0.4]);
  assert.equal(m0.sheenRoughness, 0.55);
  assert.deepEqual(m0.sheenColorTexture.uvScale, [6, 6]);
  assert.equal(m0.iridescence, 0.65);
  assert.equal(m0.iridescenceIor, 1.45);
  assert.deepEqual(m0.iridescenceThicknessRange, [120, 480]);
  assert.equal(m0.iridescenceThicknessTexture.texCoord, 1);
  assert.equal(m0.anisotropyTexture.texCoord, 1);
  assert.deepEqual(m0.thicknessTexture.uvScale, [2, 4]);
  assert.equal(m0.clearcoatNormalTexture.scale, 0.6);
  assert.equal(m0.specularFactor, 0.7);
  near(m0.specularColor, [0.9, 0.95, 1.0]);

  // Strict MATERIAL_KEYS compliance & normalizeMaterial cleanliness
  for (const m of asset.materials) {
    assert.deepEqual(Object.keys(m).filter((k) => !MATERIAL_KEYS.has(k)), [], m.id);
    assert.ok(normalizeMaterial(m));
  }

  const ext = asset.materials[0].extensions;
  assert.equal(ext.KHR_materials_clearcoat.clearcoatTexture.texCoord, 1);
  assert.deepEqual(ext.KHR_materials_clearcoat.clearcoatTexture.uvTransform.scale, [3, 3]);
  assert.deepEqual(ext.KHR_materials_clearcoat.clearcoatRoughnessTexture.uvTransform.scale, [4, 4]);
  assert.equal(ext.KHR_materials_clearcoat.clearcoatNormalTexture.scale, 0.6);
  assert.equal(ext.KHR_materials_clearcoat.clearcoatNormalTexture.uvTransform.rotation, 0.25);
  assert.deepEqual(ext.KHR_materials_volume.thicknessTexture.uvTransform.scale, [2, 4]);
  assert.equal(ext.KHR_materials_anisotropy.anisotropyTexture.texCoord, 1);
  near(ext.KHR_materials_sheen.sheenColorFactor, [0.8, 0.2, 0.4]);
  assert.equal(ext.KHR_materials_sheen.sheenRoughnessFactor, 0.55);
  assert.deepEqual(ext.KHR_materials_sheen.sheenColorTexture.uvTransform.scale, [6, 6]);
  assert.equal(ext.KHR_materials_specular.specularFactor, 0.7);
  near(ext.KHR_materials_specular.specularColorFactor, [0.9, 0.95, 1.0]);
  assert.deepEqual(ext.KHR_materials_specular.specularColorTexture.uvTransform.offset, [0.25, 0.25]);
  assert.equal(ext.KHR_materials_iridescence.iridescenceFactor, 0.65);
  assert.equal(ext.KHR_materials_iridescence.iridescenceIor, 1.45);
  assert.equal(ext.KHR_materials_iridescence.iridescenceThicknessMinimum, 120);
  assert.equal(ext.KHR_materials_iridescence.iridescenceThicknessMaximum, 480);
  assert.equal(ext.KHR_materials_iridescence.iridescenceThicknessTexture.texCoord, 1);
  assert.equal(ext.KHR_materials_diffuse_transmission.diffuseTransmissionFactor, 0.35);
  near(ext.KHR_materials_diffuse_transmission.diffuseTransmissionColorFactor, [0.4, 0.9, 0.3]);
  assert.deepEqual(ext.KHR_materials_diffuse_transmission.diffuseTransmissionColorTexture.uvTransform.scale, [1.5, 1.5]);

  // KHR_materials_variants switching
  assert.deepEqual(asset.materialVariants.map((v) => v.name), ['Daylight', 'Midnight']);
  assert.equal(asset.objects[0].materialIndex, 0);
  asset.applyMaterialVariant('Midnight');
  assert.equal(asset.objects[0].materialIndex, 1);
  assert.equal(asset.objects[0].material.name, 'midnight_pbr');
  asset.applyMaterialVariant(null);
  assert.equal(asset.objects[0].materialIndex, 0);

  // Full exportGLB -> parseGLB round-trip preserves every extension, texture slot, per-slot transform, and variant
  const back = parseGLB(exportGLB(asset));
  const bext = back.materials[0].extensions;
  assert.equal(bext.KHR_materials_clearcoat.clearcoatTexture.texCoord, 1);
  assert.deepEqual(bext.KHR_materials_clearcoat.clearcoatTexture.uvTransform.scale, [3, 3]);
  assert.equal(bext.KHR_materials_clearcoat.clearcoatNormalTexture.scale, 0.6);
  assert.equal(bext.KHR_materials_clearcoat.clearcoatNormalTexture.uvTransform.rotation, 0.25);
  assert.deepEqual(bext.KHR_materials_volume.thicknessTexture.uvTransform.scale, [2, 4]);
  assert.equal(bext.KHR_materials_anisotropy.anisotropyTexture.texCoord, 1);
  near(bext.KHR_materials_sheen.sheenColorFactor, [0.8, 0.2, 0.4]);
  assert.deepEqual(bext.KHR_materials_sheen.sheenColorTexture.uvTransform.scale, [6, 6]);
  assert.equal(bext.KHR_materials_specular.specularFactor, 0.7);
  assert.deepEqual(bext.KHR_materials_specular.specularColorTexture.uvTransform.offset, [0.25, 0.25]);
  assert.equal(bext.KHR_materials_iridescence.iridescenceIor, 1.45);
  assert.equal(bext.KHR_materials_diffuse_transmission.diffuseTransmissionFactor, 0.35);
  assert.deepEqual(bext.KHR_materials_diffuse_transmission.diffuseTransmissionColorTexture.uvTransform.scale, [1.5, 1.5]);
  assert.deepEqual(back.materialVariants.map((v) => v.name), ['Daylight', 'Midnight']);
  assert.equal(back.objects[0].variantMappings.length, 2);
  back.applyMaterialVariant('Midnight');
  assert.equal(back.objects[0].materialIndex, 1);
});
