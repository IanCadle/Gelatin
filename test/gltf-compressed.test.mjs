import test from 'node:test';
import { entryTransform } from '../src/core/index.mjs';
import assert from 'node:assert/strict';
import { deflateSync } from 'node:zlib';

import { loadGLB, parseGLB, exportGLB } from '../src/gltf/index.mjs';
import { COMPONENT_TYPES, GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, GLB_VERSION, PRIMITIVE_MODES } from '../src/gltf/read.mjs';
import { KTX2_SUPERCOMPRESSION, isKTX2, parseKTX2, parseKTX2Sync } from '../src/gltf/ktx2.mjs';
import { applyMeshoptFilter, decodeMeshoptIndexBuffer, decodeMeshoptIndexSequence, decodeMeshoptVertexBuffer } from '../src/gltf/meshopt.mjs';
import { encodeKTX2RGBA8, encodeMeshoptIndexBuffer, encodeMeshoptIndexSequence, encodeMeshoptVertexBuffer } from './helpers/compress.mjs';
import { resolveExternalTexSource } from '../src/gpu/texture-source.mjs';

// Numbers of the KTX2 format
const VK_FORMAT = { R8_UNORM: 9, R8G8_UNORM: 16, R8G8B8_UNORM: 23, R16G16B16A16_SFLOAT: 97, BC7_UNORM_BLOCK: 145 };
const DF_MODEL_UASTC = 166;

const textEncoder = new TextEncoder();

/** Assemble a spec-compliant 4-byte-aligned GLB 2.0 binary from JSON + raw BIN payload. */
function buildRawGLB(gltfJson, binBytes) {
  const jsonRaw = textEncoder.encode(JSON.stringify(gltfJson));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const jsonChunkLen = jsonRaw.byteLength + jsonPad;

  const binPad = binBytes ? (4 - (binBytes.byteLength % 4)) % 4 : 0;
  const binChunkLen = binBytes ? binBytes.byteLength + binPad : 0;
  const hasBin = binChunkLen > 0;

  const totalLen = 12 + 8 + jsonChunkLen + (hasBin ? 8 + binChunkLen : 0);
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);

  dv.setUint32(0, GLB_MAGIC, true);
  dv.setUint32(4, GLB_VERSION, true);
  dv.setUint32(8, totalLen, true);

  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, GLB_CHUNK_JSON, true);
  out.set(jsonRaw, 20);
  for (let i = 0; i < jsonPad; i++) out[20 + jsonRaw.byteLength + i] = 0x20;

  if (hasBin) {
    const binOff = 20 + jsonChunkLen;
    dv.setUint32(binOff, binChunkLen, true);
    dv.setUint32(binOff + 4, GLB_CHUNK_BIN, true);
    out.set(binBytes, binOff + 8);
  }
  return out;
}

/** Concatenate Uint8Array slices on 4-byte alignment, returning { bin, offsets }. */
function packChunksAligned(chunks) {
  const offsets = [];
  let total = 0;
  for (const c of chunks) {
    total = (total + 3) & ~3;
    offsets.push(total);
    total += c.byteLength;
  }
  total = (total + 3) & ~3;
  const bin = new Uint8Array(total);
  for (let i = 0; i < chunks.length; i++) {
    bin.set(chunks[i], offsets[i]);
  }
  return { bin, offsets };
}

function sameWinding(a, b) {
  return (
    (a[0] === b[0] && a[1] === b[1] && a[2] === b[2]) ||
    (a[0] === b[1] && a[1] === b[2] && a[2] === b[0]) ||
    (a[0] === b[2] && a[1] === b[0] && a[2] === b[1])
  );
}

// ============================================================================
// 1. EXT_meshopt_compression: Vertex Buffer Codec (v0 & v1)
// ============================================================================

test('EXT_meshopt_compression: vertex buffer v0 encode/decode byte-for-byte across strides 4, 8, 12, 16, 36', () => {
  let seed = 0x9e3779b9;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed;
  };

  for (const stride of [4, 8, 12, 16, 36]) {
    for (const count of [1, 7, 16, 17, 64, 280]) {
      const src = new Uint8Array(count * stride);
      for (let i = 0; i < count; i++) {
        for (let k = 0; k < stride; k++) {
          if (k % 4 === 0) src[i * stride + k] = (i * 2) & 0xff;       // small deltas (mode 1)
          else if (k % 4 === 1) src[i * stride + k] = 123;              // constant (mode 0)
          else if (k % 4 === 2) src[i * stride + k] = (i * 5) & 0xff;   // 4-bit deltas (mode 2)
          else src[i * stride + k] = nextRand() & 0xff;                 // random (mode 3 + sentinels)
        }
      }
      const encoded = encodeMeshoptVertexBuffer(src, count, stride);
      assert.equal(encoded[0], 0xa0);
      const decoded = decodeMeshoptVertexBuffer(encoded, count, stride);
      assert.deepEqual(decoded, src, `Vertex mismatch for stride=${stride}, count=${count}`);
    }
  }

  // Reject bad header / stride
  assert.throws(() => decodeMeshoptVertexBuffer(new Uint8Array(40), 4, 4), /invalid header/);
  assert.throws(() => decodeMeshoptVertexBuffer(new Uint8Array([0xa0, ...new Uint8Array(40)]), 4, 6), /invalid stride/);
});

test('EXT_meshopt_compression: vertex buffer v1 (1/2/4/8-bit, sentinels, delta8, delta16, XOR+rotation)', () => {
  // Hand-crafted spec-compliant v1 stream (16 verts, stride 12 = 3 x 4-byte attrs: delta8, delta16, xor+rot(4))
  const count = 16;
  const stride = 12;
  const body = [
    // Block channel control bytes (3 bytes for 12 byte-channels):
    // attr0 (ch0..3): ch0=m0(0), ch1=m2(zero), ch2=m3(lit), ch3=m2(zero) => 0x00 | (2<<2) | (3<<4) | (2<<6) = 0xb8
    0xb8,
    // attr1 (ch4..7): ch4=m0(0), ch5=m2(zero), ch6=m2(zero), ch7=m2(zero) => 0x00 | (2<<2) | (2<<4) | (2<<6) = 0xa8
    0xa8,
    // attr2 (ch8..11): ch8=m1(1), ch9=m2(zero), ch10=m2(zero), ch11=m2(zero) => 0x01 | (2<<2) | (2<<4) | (2<<6) = 0xa9
    0xa9,
    // ch0 (m0): 1 group -> hdr=0x01 (1-bit mask), mask=[0x03, 0x00] (idx 0 & 1 set), literals=[2, 4] (unzigzag: +1, +2)
    0x01, 0x03, 0x00, 0x02, 0x04,
    // ch2 (m3 literal): 16 raw zigzag8 deltas (all +1 = 0x02)
    ...new Array(16).fill(0x02),
    // ch4 (m0): 1 group -> hdr=0x03 (4-bit), 8 packed bytes: nibble0=2 (+1), rest 0
    0x03, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    // ch8 (m1): 1 group -> hdr=0x01 (2-bit), 4 packed bytes: val0=3 (sentinel -> literal 0x10), rest 0
    0x01, 0xc0, 0x00, 0x00, 0x00, 0x10,
  ];
  const tailSize = Math.max(24, stride + stride / 4);
  const src = new Uint8Array(1 + body.length + tailSize);
  src[0] = 0xa1; // v1 header
  src.set(body, 1);

  const chOff = src.length - 3;
  const lvOff = chOff - stride;
  // lastVertex: attr0=[10, 20, 30, 40], attr1=[0xff, 0x00, 0x00, 0x00] (uint16 255 -> +1 carries to 256!), attr2=[0,0,0,0]
  src.set([10, 20, 30, 40, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], lvOff);
  // channel descriptors: attr0=delta8 (0x00), attr1=delta16 (0x01), attr2=xor+rot4 (0x42)
  src[chOff] = 0x00;
  src[chOff + 1] = 0x01;
  src[chOff + 2] = 0x42;

  const out = decodeMeshoptVertexBuffer(src, count, stride);
  // Vertex 0:
  // attr0: [10+1=11, 20, 30+1=31, 40]
  assert.deepEqual(Array.from(out.slice(0, 4)), [11, 20, 31, 40]);
  // attr1 (16-bit carry!): 0x00ff + 1 = 0x0100 => [0, 1, 0, 0]
  assert.deepEqual(Array.from(out.slice(4, 8)), [0, 1, 0, 0]);
  // attr2 (XOR + ror32(0x10, 4) = 0x01): 0 ^ 1 = [1, 0, 0, 0]
  assert.deepEqual(Array.from(out.slice(8, 12)), [1, 0, 0, 0]);
  // Vertex 1: attr0 ch0 += 2 => 13, ch2 += 1 => 32
  assert.deepEqual(Array.from(out.slice(12, 16)), [13, 20, 32, 40]);
});

// ============================================================================
// 2. EXT_meshopt_compression: Index Buffer (16/32-bit) & Index Sequence
// ============================================================================

test('EXT_meshopt_compression: 16-bit & 32-bit index buffers and index sequences', () => {
  // 16-bit triangle grid + disconnected island
  const tris = [];
  const W = 10;
  for (let y = 0; y < W - 1; y++) {
    for (let x = 0; x < W - 1; x++) {
      const i = y * W + x;
      tris.push(i, i + 1, i + W, i + 1, i + W + 1, i + W);
    }
  }
  tris.push(200, 201, 202, 200, 202, 203, 5, 190, 99);
  const idx16 = Uint16Array.from(tris);
  const enc16 = encodeMeshoptIndexBuffer(idx16, idx16.length, 2);
  assert.equal(enc16[0], 0xe0);
  const dec16 = new Uint16Array(decodeMeshoptIndexBuffer(enc16, idx16.length, 2).buffer);
  assert.equal(dec16.length, idx16.length);
  for (let t = 0; t < idx16.length; t += 3) {
    assert.ok(
      sameWinding([idx16[t], idx16[t + 1], idx16[t + 2]], [dec16[t], dec16[t + 1], dec16[t + 2]]),
      `Triangle ${t / 3} winding mismatch`,
    );
  }

  // 32-bit index buffer with indices > 65535
  const idx32 = Uint32Array.from([
    0, 1, 2, 0, 2, 3,
    80000, 80001, 80002, 80000, 80002, 80003,
    120000, 2, 95000,
  ]);
  const enc32 = encodeMeshoptIndexBuffer(idx32, idx32.length, 4);
  const dec32 = new Uint32Array(decodeMeshoptIndexBuffer(enc32, idx32.length, 4).buffer);
  assert.equal(dec32.length, idx32.length);
  for (let t = 0; t < idx32.length; t += 3) {
    assert.ok(
      sameWinding([idx32[t], idx32[t + 1], idx32[t + 2]], [dec32[t], dec32[t + 1], dec32[t + 2]]),
    );
  }

  // Index sequence (16-bit & 32-bit, dual-baseline strip/line pattern)
  const seq16 = Uint16Array.from([0, 50, 1, 51, 2, 52, 3, 53, 1000, 54]);
  const encSeq16 = encodeMeshoptIndexSequence(seq16, seq16.length, 2);
  assert.equal(encSeq16[0], 0xd0);
  const decSeq16 = new Uint16Array(decodeMeshoptIndexSequence(encSeq16, seq16.length, 2).buffer);
  assert.deepEqual(decSeq16, seq16);

  const seq32 = Uint32Array.from([0, 70000, 1, 70001, 2, 70002, 200000, 3]);
  const encSeq32 = encodeMeshoptIndexSequence(seq32, seq32.length, 4);
  const decSeq32 = new Uint32Array(decodeMeshoptIndexSequence(encSeq32, seq32.length, 4).buffer);
  assert.deepEqual(decSeq32, seq32);
});

// ============================================================================
// 3. EXT_meshopt_compression Filters: OCTAHEDRAL, QUATERNION, EXPONENTIAL
// ============================================================================

test('EXT_meshopt_compression: OCTAHEDRAL (4B/8B), QUATERNION (8B), and EXPONENTIAL filters', () => {
  // OCTAHEDRAL 4-byte (i8 x 4)
  const oct4 = new Int8Array([0, 0, 127, 127, 64, 0, 127, 0, 100, 100, 127, -127]);
  const oct4Bytes = new Uint8Array(oct4.buffer.slice(0));
  applyMeshoptFilter(oct4Bytes, 3, 4, 'OCTAHEDRAL');
  const oct4Out = new Int8Array(oct4Bytes.buffer);
  assert.deepEqual(Array.from(oct4Out.slice(0, 4)), [0, 0, 127, 127]);
  assert.deepEqual(Array.from(oct4Out.slice(4, 8)), [91, 0, 89, 0]);
  assert.deepEqual(Array.from(oct4Out.slice(8, 12)), [42, 42, -113, -127]);

  // OCTAHEDRAL 8-byte (i16 x 4)
  const oct8 = new Int16Array([0, 0, 32767, 32767, -16384, 16384, 32767, -32767]);
  const oct8Bytes = new Uint8Array(oct8.buffer.slice(0));
  applyMeshoptFilter(oct8Bytes, 2, 8, 'OCTAHEDRAL');
  const oct8Out = new Int16Array(oct8Bytes.buffer);
  assert.deepEqual(Array.from(oct8Out.slice(0, 4)), [0, 0, 32767, 32767]);
  assert.deepEqual(Array.from(oct8Out.slice(4, 8)), [-23170, 23170, -1, -32767]);

  // QUATERNION 8-byte (i16 x 4) across all 4 max-component indices qc=0..3
  const qIn = new Int16Array([
    1000, 2000, 3000, 32764 | 0,
    1000, 2000, 3000, 32764 | 1,
    1000, 2000, 3000, 32764 | 2,
    1000, 2000, 3000, 32764 | 3,
  ]);
  const qBytes = new Uint8Array(qIn.buffer.slice(0));
  applyMeshoptFilter(qBytes, 4, 8, 'QUATERNION');
  const qOut = new Int16Array(qBytes.buffer);
  assert.deepEqual(Array.from(qOut.slice(0, 4)), [32660, 707, 1414, 2121]);
  assert.deepEqual(Array.from(qOut.slice(4, 8)), [2121, 32660, 707, 1414]);
  assert.deepEqual(Array.from(qOut.slice(8, 12)), [1414, 2121, 32660, 707]);
  assert.deepEqual(Array.from(qOut.slice(12, 16)), [707, 1414, 2121, 32660]);
  for (let i = 0; i < 4; i++) {
    const len = Math.hypot(qOut[i * 4], qOut[i * 4 + 1], qOut[i * 4 + 2], qOut[i * 4 + 3]) / 32767;
    assert.ok(Math.abs(len - 1.0) < 1e-3, `Expected unit quaternion, got length ${len}`);
  }

  // EXPONENTIAL filter (4B per float)
  const expIn = new Int32Array([
    (0 << 24) | 1,
    ((-8 & 0xff) << 24) | 256,
    (2 << 24) | 3,
    ((-10 & 0xff) << 24) | (-512 & 0xffffff),
  ]);
  const expBytes = new Uint8Array(expIn.buffer.slice(0));
  applyMeshoptFilter(expBytes, 1, 16, 'EXPONENTIAL');
  const expOut = new Float32Array(expBytes.buffer);
  assert.deepEqual(Array.from(expOut), [1, 1, 12, -0.5]);
});

// ============================================================================
// 4. End-to-End GLB 2.0 with EXT_meshopt_compression + KHR_mesh_quantization
// ============================================================================

test('GLB 2.0 end-to-end: EXT_meshopt_compression + KHR_mesh_quantization with OCTAHEDRAL normals', async () => {
  // Quad with 4 vertices (2 triangles):
  // Interleaved vertex buffer (stride 16):
  //   0..5:   POSITION (SHORT VEC3 normalized)
  //   6..7:   padding
  //   8..11:  TEXCOORD_0 (UNSIGNED_SHORT VEC2 normalized)
  //   12..15: COLOR_0 (UNSIGNED_BYTE VEC4 normalized)
  // Separate NORMAL buffer (stride 4, OCTAHEDRAL filter, BYTE VEC3 normalized)
  // Separate INDICES buffer (TRIANGLES, Uint16)
  const vertCount = 4;
  const vbuf = new Uint8Array(vertCount * 16);
  const vdv = new DataView(vbuf.buffer);
  const expectedPos = [
    [-1.0, -0.5, 0.0],
    [1.0, -0.5, 0.0],
    [1.0, 0.5, 0.0],
    [-1.0, 0.5, 0.0],
  ];
  const expectedUv = [
    [0.0, 0.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
  ];
  for (let i = 0; i < vertCount; i++) {
    const o = i * 16;
    vdv.setInt16(o, Math.round(expectedPos[i][0] * 32767), true);
    vdv.setInt16(o + 2, Math.round(expectedPos[i][1] * 32767), true);
    vdv.setInt16(o + 4, Math.round(expectedPos[i][2] * 32767), true);
    vdv.setUint16(o + 8, Math.round(expectedUv[i][0] * 65535), true);
    vdv.setUint16(o + 10, Math.round(expectedUv[i][1] * 65535), true);
    vbuf[o + 12] = 255;
    vbuf[o + 13] = 128;
    vbuf[o + 14] = 0;
    vbuf[o + 15] = 255;
  }

  // Octahedral encoded normals pointing +Z: (0, 0, 127, 0) -> decoded (0, 0, 127) -> float (0, 0, 1)
  const nbuf = new Uint8Array(new Int8Array([
    0, 0, 127, 0,
    0, 0, 127, 0,
    0, 0, 127, 0,
    0, 0, 127, 0,
  ]).buffer);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);

  const encVerts = encodeMeshoptVertexBuffer(vbuf, vertCount, 16);
  const encNorms = encodeMeshoptVertexBuffer(nbuf, vertCount, 4);
  const encIndices = encodeMeshoptIndexBuffer(indices, indices.length, 2);

  const { bin, offsets } = packChunksAligned([encVerts, encNorms, encIndices]);

  const gltf = {
    asset: { version: '2.0', generator: 'Gelatin4 Test' },
    extensionsUsed: ['EXT_meshopt_compression', 'KHR_mesh_quantization'],
    extensionsRequired: ['EXT_meshopt_compression', 'KHR_mesh_quantization'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: 'compressed_quad', mesh: 0 }],
    meshes: [{
      name: 'quad_mesh',
      primitives: [{
        attributes: { POSITION: 0, TEXCOORD_0: 1, COLOR_0: 2, NORMAL: 3 },
        indices: 4,
      }],
    }],
    accessors: [
      { bufferView: 0, byteOffset: 0, componentType: COMPONENT_TYPES.SHORT, normalized: true, count: vertCount, type: 'VEC3' },
      { bufferView: 0, byteOffset: 8, componentType: COMPONENT_TYPES.UNSIGNED_SHORT, normalized: true, count: vertCount, type: 'VEC2' },
      { bufferView: 0, byteOffset: 12, componentType: COMPONENT_TYPES.UNSIGNED_BYTE, normalized: true, count: vertCount, type: 'VEC4' },
      { bufferView: 1, byteOffset: 0, componentType: COMPONENT_TYPES.BYTE, normalized: true, count: vertCount, type: 'VEC3' },
      { bufferView: 2, byteOffset: 0, componentType: COMPONENT_TYPES.UNSIGNED_SHORT, count: 6, type: 'SCALAR' },
    ],
    bufferViews: [
      {
        buffer: 1,
        byteOffset: 0,
        byteLength: vertCount * 16,
        byteStride: 16,
        extensions: {
          EXT_meshopt_compression: {
            buffer: 0,
            byteOffset: offsets[0],
            byteLength: encVerts.byteLength,
            byteStride: 16,
            count: vertCount,
            mode: 'ATTRIBUTES',
            filter: 'NONE',
          },
        },
      },
      {
        buffer: 1,
        byteOffset: vertCount * 16,
        byteLength: vertCount * 4,
        byteStride: 4,
        extensions: {
          EXT_meshopt_compression: {
            buffer: 0,
            byteOffset: offsets[1],
            byteLength: encNorms.byteLength,
            byteStride: 4,
            count: vertCount,
            mode: 'ATTRIBUTES',
            filter: 'OCTAHEDRAL',
          },
        },
      },
      {
        buffer: 1,
        byteOffset: vertCount * 20,
        byteLength: 12,
        extensions: {
          EXT_meshopt_compression: {
            buffer: 0,
            byteOffset: offsets[2],
            byteLength: encIndices.byteLength,
            byteStride: 2,
            count: 6,
            mode: 'TRIANGLES',
          },
        },
      },
    ],
    buffers: [
      { byteLength: bin.byteLength },
      { byteLength: vertCount * 20 + 12, extensions: { EXT_meshopt_compression: { fallback: true } } },
    ],
  };

  const glb = buildRawGLB(gltf, bin);
  const loaded = await loadGLB(glb);

  assert.equal(loaded.objects.length, 1);
  assert.deepEqual(loaded.extensionsRequired, ['EXT_meshopt_compression', 'KHR_mesh_quantization']);
  const mesh = loaded.objects[0].mesh;
  assert.equal(mesh.vertexCount, 4);
  assert.equal(mesh.indexCount, 6);

  for (let i = 0; i < vertCount; i++) {
    for (let c = 0; c < 3; c++) {
      assert.ok(Math.abs(mesh.positions[i * 3 + c] - expectedPos[i][c]) < 1e-4);
    }
    assert.ok(Math.abs(mesh.normals[i * 3 + 0]) < 1e-4);
    assert.ok(Math.abs(mesh.normals[i * 3 + 1]) < 1e-4);
    assert.ok(Math.abs(mesh.normals[i * 3 + 2] - 1.0) < 1e-4);
    assert.ok(Math.abs(mesh.uvs[i * 2 + 0] - expectedUv[i][0]) < 1e-4);
    assert.ok(Math.abs(mesh.uvs[i * 2 + 1] - expectedUv[i][1]) < 1e-4);
    assert.ok(Math.abs(mesh.colors[i * 4 + 0] - 1.0) < 1e-4);
    assert.ok(Math.abs(mesh.colors[i * 4 + 1] - 128 / 255) < 1e-4);
  }
  for (let t = 0; t < 6; t += 3) {
    assert.ok(
      sameWinding(
        [indices[t], indices[t + 1], indices[t + 2]],
        [mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]],
      ),
    );
  }
});

// ============================================================================
// 5. KHR_mesh_quantization: Normalized & Unnormalized Integer Attributes
// ============================================================================

test('KHR_mesh_quantization: SHORT normalized POSITION/NORMAL, UNSIGNED_SHORT UV, BYTE TANGENT, and unnormalized SHORT POSITION', async () => {
  // Mesh 0: normalized SHORT POSITION (including -32768 clamp to -1.0), normalized SHORT NORMAL,
  //         normalized UNSIGNED_SHORT TEXCOORD_0, normalized BYTE TANGENT (with -128 clamp to -1.0)
  const posShort = new Int16Array([
    -32768, 0, 32767, 0,
    16384, -16384, 0, 0,
    0, 32767, -32767, 0,
  ]); // stride 8 (VEC3 SHORT + 2B pad)
  const nrmShort = new Int16Array([
    0, 32767, 0, 0,
    0, 32767, 0, 0,
    0, 32767, 0, 0,
  ]);
  const uvUShort = new Uint16Array([0, 0, 65535, 32768, 32768, 65535]);
  const tanByte = new Int8Array([127, 0, 0, -128, 127, 0, 0, 127, -128, 0, 0, 127]);

  // Mesh 1: unnormalized SHORT POSITION paired with node scale [0.01, 0.01, 0.01]
  const rawShortPos = new Int16Array([0, 0, 0, 0, 100, 0, 0, 0, 0, 200, 0, 0]);

  const { bin, offsets } = packChunksAligned([
    new Uint8Array(posShort.buffer),
    new Uint8Array(nrmShort.buffer),
    new Uint8Array(uvUShort.buffer),
    new Uint8Array(tanByte.buffer),
    new Uint8Array(rawShortPos.buffer),
  ]);

  const gltf = {
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_mesh_quantization'],
    extensionsRequired: ['KHR_mesh_quantization'],
    scene: 0,
    scenes: [{ nodes: [0, 1] }],
    nodes: [
      { name: 'quant_norm', mesh: 0 },
      { name: 'quant_unnorm', mesh: 1, scale: [0.01, 0.01, 0.01] },
    ],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, TANGENT: 3 } }] },
      { primitives: [{ attributes: { POSITION: 4 } }] },
    ],
    accessors: [
      { bufferView: 0, componentType: COMPONENT_TYPES.SHORT, normalized: true, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: COMPONENT_TYPES.SHORT, normalized: true, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: COMPONENT_TYPES.UNSIGNED_SHORT, normalized: true, count: 3, type: 'VEC2' },
      { bufferView: 3, componentType: COMPONENT_TYPES.BYTE, normalized: true, count: 3, type: 'VEC4' },
      { bufferView: 4, componentType: COMPONENT_TYPES.SHORT, normalized: false, count: 3, type: 'VEC3' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: offsets[0], byteLength: posShort.byteLength, byteStride: 8 },
      { buffer: 0, byteOffset: offsets[1], byteLength: nrmShort.byteLength, byteStride: 8 },
      { buffer: 0, byteOffset: offsets[2], byteLength: uvUShort.byteLength },
      { buffer: 0, byteOffset: offsets[3], byteLength: tanByte.byteLength },
      { buffer: 0, byteOffset: offsets[4], byteLength: rawShortPos.byteLength, byteStride: 8 },
    ],
    buffers: [{ byteLength: bin.byteLength }],
  };

  const loaded = await loadGLB(buildRawGLB(gltf, bin));
  assert.equal(loaded.objects.length, 2);

  const m0 = loaded.objects[0].mesh;
  assert.ok(m0.positions instanceof Float32Array);
  assert.equal(m0.positions[0], -1.0); // max(-32768 / 32767, -1) === -1.0
  assert.equal(m0.positions[1], 0.0);
  assert.equal(m0.positions[2], 1.0);
  assert.ok(Math.abs(m0.positions[3] - 16384 / 32767) < 1e-5);
  assert.ok(Math.abs(m0.positions[4] - (-16384 / 32767)) < 1e-5);
  assert.equal(m0.normals[1], 1.0);
  assert.equal(m0.uvs[2], 1.0);
  assert.ok(Math.abs(m0.uvs[3] - 32768 / 65535) < 1e-5);
  assert.equal(m0.tangents[0], 1.0);
  assert.equal(m0.tangents[3], -1.0); // max(-128 / 127, -1) === -1.0
  assert.equal(m0.tangents[8], -1.0);

  const m1 = loaded.objects[1].mesh;
  assert.ok(m1.positions instanceof Float32Array);
  assert.deepEqual(Array.from(m1.positions), [0, 0, 0, 100, 0, 0, 0, 200, 0]);
  assert.ok(Math.abs(entryTransform(loaded.objects[1]).matrix[0] - 0.01) < 1e-6);
});

// ============================================================================
// 6. KTX2 Container Parser/Encoder & KHR_texture_basisu GLB Loading
// ============================================================================

test('KTX2: encodeKTX2RGBA8 -> isKTX2 -> parseKTX2 (sRGB, linear, Zlib, BC7, UASTC transcoder)', async () => {
  const w = 4;
  const h = 4;
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4 + 0] = (i * 17) & 0xff;
    rgba[i * 4 + 1] = (255 - i * 11) & 0xff;
    rgba[i * 4 + 2] = (i * 31 + 7) & 0xff;
    rgba[i * 4 + 3] = 255;
  }

  // sRGB & linear round-trip
  for (const srgb of [true, false]) {
    const ktx = encodeKTX2RGBA8(w, h, rgba, { srgb });
    assert.equal(isKTX2(ktx), true);
    assert.equal(isKTX2(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0, 0, 0, 0, 0])), false);

    const parsed = await parseKTX2(ktx);
    assert.equal(parsed.width, w);
    assert.equal(parsed.height, h);
    assert.equal(parsed.srgb, srgb);
    assert.equal(parsed.compressed, false);
    assert.equal(parsed.needsTranscoder, false);
    assert.equal(parsed.gpuFormat, srgb ? 'rgba8unorm-srgb' : 'rgba8unorm');
    assert.deepEqual(parsed.rgba, rgba);

    const syncParsed = parseKTX2Sync(ktx);
    assert.deepEqual(syncParsed.rgba, rgba);
  }

  // Zlib supercompression (scheme 3) via native DecompressionStream('deflate')
  {
    const base = encodeKTX2RGBA8(w, h, rgba, { srgb: true });
    const deflated = new Uint8Array(deflateSync(rgba));
    const zKtx = new Uint8Array(196 + deflated.byteLength);
    zKtx.set(base.subarray(0, 196), 0);
    zKtx.set(deflated, 196);
    const dv = new DataView(zKtx.buffer);
    dv.setUint32(44, KTX2_SUPERCOMPRESSION.ZLIB, true);
    dv.setUint32(88, deflated.byteLength, true);
    dv.setUint32(96, rgba.byteLength, true);

    const parsed = await parseKTX2(zKtx);
    assert.equal(parsed.supercompressionScheme, KTX2_SUPERCOMPRESSION.ZLIB);
    assert.deepEqual(parsed.rgba, rgba);
  }

  // GPU block-compressed BC7 metadata
  {
    const base = encodeKTX2RGBA8(4, 4, new Uint8Array(64), { srgb: false });
    const bc7 = new Uint8Array(196 + 16);
    bc7.set(base.subarray(0, 196), 0);
    bc7.fill(0x5a, 196);
    const dv = new DataView(bc7.buffer);
    dv.setUint32(12, VK_FORMAT.BC7_UNORM_BLOCK, true);
    dv.setUint32(88, 16, true);
    dv.setUint32(96, 16, true);

    const parsed = await parseKTX2(bc7);
    assert.equal(parsed.gpuFormat, 'bc7-rgba-unorm');
    assert.equal(parsed.compressed, true);
    assert.equal(parsed.srgb, false);
    assert.equal(parsed.mipLevels[0].data.byteLength, 16);
  }

  // UASTC sync metadata, native async decode, and opts.ktx2Transcoder override
  {
    const base = encodeKTX2RGBA8(4, 4, new Uint8Array(64), { srgb: true });
    const uastc = new Uint8Array(196 + 16);
    uastc.set(base.subarray(0, 196), 0);
    // Mode 8 void-extent solid RGBA8 block (5-bit code 0x17, then R=120, G=180, B=60, A=255)
    const blk = uastc.subarray(196, 212);
    blk[0] = 0x17 | ((120 & 7) << 5);
    blk[1] = (120 >>> 3) | ((180 & 7) << 5);
    blk[2] = (180 >>> 3) | ((60 & 7) << 5);
    blk[3] = (60 >>> 3) | ((255 & 7) << 5);
    blk[4] = 255 >>> 3;
    const dv = new DataView(uastc.buffer);
    dv.setUint32(12, 0, true);
    uastc[104 + 12] = DF_MODEL_UASTC;
    dv.setUint32(88, 16, true);
    dv.setUint32(96, 16, true);

    const syncMeta = parseKTX2Sync(uastc);
    assert.equal(syncMeta.needsTranscoder, true);
    assert.equal(syncMeta.basisFormat, 'uastc');

    const nativeDec = await parseKTX2(uastc);
    assert.equal(nativeDec.needsTranscoder, false);
    assert.equal(nativeDec.basisFormat, 'uastc');
    assert.equal(nativeDec.rgba.byteLength, 64);
    assert.deepEqual(Array.from(nativeDec.rgba.subarray(0, 4)), [120, 180, 60, 255]);

    const withTrans = await parseKTX2(uastc, {
      ktx2Transcoder: async (meta) => ({
        width: meta.width,
        height: meta.height,
        rgba,
        gpuFormat: 'rgba8unorm-srgb',
        compressed: false,
      }),
    });
    assert.equal(withTrans.needsTranscoder, false);
    assert.deepEqual(withTrans.rgba, rgba);
  }
});

test('GLB 2.0 end-to-end: KHR_texture_basisu embedded KTX2 PBR texture + exportGLB round-trip', async () => {
  const w = 2;
  const h = 2;
  const pixels = new Uint8Array([
    255, 20, 20, 255,   20, 255, 20, 255,
    20, 20, 255, 255,   240, 240, 20, 255,
  ]);
  const ktxBytes = encodeKTX2RGBA8(w, h, pixels, { srgb: true });

  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const uvs = new Float32Array([0, 0, 1, 0, 0, 1]);
  const { bin, offsets } = packChunksAligned([
    new Uint8Array(positions.buffer),
    new Uint8Array(uvs.buffer),
    ktxBytes,
  ]);

  const gltf = {
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_texture_basisu'],
    extensionsRequired: ['KHR_texture_basisu'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: 'ktx_tri', mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
    materials: [{
      name: 'ktx_pbr',
      pbrMetallicRoughness: {
        baseColorFactor: [1, 1, 1, 1],
        baseColorTexture: { index: 0 },
      },
    }],
    textures: [{
      name: 'albedo_ktx2',
      extensions: { KHR_texture_basisu: { source: 0 } },
    }],
    images: [{
      name: 'albedo_img',
      mimeType: 'image/ktx2',
      bufferView: 2,
    }],
    accessors: [
      { bufferView: 0, componentType: COMPONENT_TYPES.FLOAT, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: COMPONENT_TYPES.FLOAT, count: 3, type: 'VEC2' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: offsets[0], byteLength: positions.byteLength },
      { buffer: 0, byteOffset: offsets[1], byteLength: uvs.byteLength },
      { buffer: 0, byteOffset: offsets[2], byteLength: ktxBytes.byteLength },
    ],
    buffers: [{ byteLength: bin.byteLength }],
  };

  const glb = buildRawGLB(gltf, bin);
  const loaded = await loadGLB(glb);

  assert.equal(loaded.scene.images.length, 1);
  assert.equal(loaded.scene.images[0].mimeType, 'image/ktx2');
  assert.equal(loaded.scene.images[0].width, w);
  assert.equal(loaded.scene.images[0].height, h);
  assert.equal(loaded.scene.images[0].srgb, true);
  assert.deepEqual(loaded.scene.images[0].rgba, pixels);

  assert.equal(loaded.scene.textures.length, 1);
  assert.deepEqual(loaded.scene.textures[0].rgba, pixels);

  const mat = loaded.materials[0];
  assert.ok(mat.baseColorTexture);
  assert.equal(mat.baseColorTexture.index, 0);
  assert.equal(mat.baseColorTexture.mimeType, 'image/ktx2');

  // Round-trip exportGLB -> loadGLB preserves KTX2 & KHR_texture_basisu
  const reExported = exportGLB(loaded.scene);
  const reLoaded = parseGLB(reExported);
  assert.ok(reLoaded.extensionsUsed.includes('KHR_texture_basisu'));
  assert.deepEqual(reLoaded.scene.images[0].rgba, pixels);
  assert.equal(reLoaded.materials[0].baseColorTexture.index, 0);

  // Verify Gelatin GPU/WebGL2 resolveExternalTexSource resolves KTX2 rgba directly!
  const gpuTex = resolveExternalTexSource(loaded.materials[0].baseColorTexture, loaded.scene);
  assert.ok(gpuTex);
  assert.equal(gpuTex.width, w);
  assert.equal(gpuTex.height, h);
  assert.equal(gpuTex.srgb, true);
  assert.deepEqual(gpuTex.rgba, pixels);
});

test('GLB 2.0 async KTX2 Zlib inflation + RGB8/RG8/R8/RGBA16F formats + INDICES sequence + extensionsRequired validation', async () => {
  const pixels = new Uint8Array([
    200, 100, 50, 255,   10, 220, 180, 255,
    30, 40, 250, 255,    255, 255, 255, 255,
  ]);
  const baseKtx = encodeKTX2RGBA8(2, 2, pixels, { srgb: true });
  const deflated = new Uint8Array(deflateSync(pixels));
  const zlibKtx = new Uint8Array(196 + deflated.byteLength);
  zlibKtx.set(baseKtx.subarray(0, 196), 0);
  zlibKtx.set(deflated, 196);
  const zdv = new DataView(zlibKtx.buffer);
  zdv.setUint32(44, KTX2_SUPERCOMPRESSION.ZLIB, true);
  zdv.setUint32(88, deflated.byteLength, true);
  zdv.setUint32(96, pixels.byteLength, true);

  // Build GLB with Zlib-compressed KTX2 texture + EXT_meshopt_compression INDICES sequence (TRIANGLE_STRIP)
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]);
  const stripSeq = new Uint16Array([0, 1, 2, 3]);
  const encSeq = encodeMeshoptIndexSequence(stripSeq, stripSeq.length, 2);
  const { bin, offsets } = packChunksAligned([
    new Uint8Array(positions.buffer),
    encSeq,
    zlibKtx,
  ]);

  const gltf = {
    asset: { version: '2.0' },
    extensionsUsed: ['EXT_meshopt_compression', 'KHR_texture_basisu'],
    extensionsRequired: ['EXT_meshopt_compression', 'KHR_texture_basisu'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: 'strip_ktx_zlib', mesh: 0 }],
    meshes: [{
      primitives: [{
        mode: PRIMITIVE_MODES.TRIANGLE_STRIP,
        attributes: { POSITION: 0 },
        indices: 1,
        material: 0,
      }],
    }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
    images: [{ mimeType: 'image/ktx2', bufferView: 2 }],
    accessors: [
      { bufferView: 0, componentType: COMPONENT_TYPES.FLOAT, count: 4, type: 'VEC3' },
      { bufferView: 1, componentType: COMPONENT_TYPES.UNSIGNED_SHORT, count: 4, type: 'SCALAR' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: offsets[0], byteLength: positions.byteLength },
      {
        buffer: 1,
        byteOffset: 0,
        byteLength: 8,
        extensions: {
          EXT_meshopt_compression: {
            buffer: 0,
            byteOffset: offsets[1],
            byteLength: encSeq.byteLength,
            byteStride: 2,
            count: 4,
            mode: 'INDICES',
          },
        },
      },
      { buffer: 0, byteOffset: offsets[2], byteLength: zlibKtx.byteLength },
    ],
    buffers: [
      { byteLength: bin.byteLength },
      { byteLength: 8, extensions: { EXT_meshopt_compression: { fallback: true } } },
    ],
  };

  const loaded = await loadGLB(buildRawGLB(gltf, bin));
  assert.deepEqual(loaded.scene.images[0].rgba, pixels);
  assert.deepEqual(loaded.scene.textures[0].rgba, pixels);
  // TRIANGLE_STRIP [0,1,2,3] converts to 2 triangles [0,1,2, 2,1,3]
  assert.deepEqual(Array.from(loaded.objects[0].mesh.indices), [0, 1, 2, 2, 1, 3]);

  // Verify RGB8, RG8, R8, RGBA16F KTX2 decoding
  const makeUncompKtx = (vkFormat, payload) => {
    const hdr = encodeKTX2RGBA8(1, 1, new Uint8Array(4), { srgb: false }).subarray(0, 196);
    const out = new Uint8Array(196 + payload.byteLength);
    out.set(hdr, 0);
    out.set(payload, 196);
    const d = new DataView(out.buffer);
    d.setUint32(12, vkFormat, true);
    d.setUint32(88, payload.byteLength, true);
    d.setUint32(96, payload.byteLength, true);
    return out;
  };
  assert.deepEqual(Array.from((await parseKTX2(makeUncompKtx(VK_FORMAT.R8G8B8_UNORM, new Uint8Array([12, 34, 56])))).rgba), [12, 34, 56, 255]);
  assert.deepEqual(Array.from((await parseKTX2(makeUncompKtx(VK_FORMAT.R8G8_UNORM, new Uint8Array([77, 88])))).rgba), [77, 88, 0, 255]);
  assert.deepEqual(Array.from((await parseKTX2(makeUncompKtx(VK_FORMAT.R8_UNORM, new Uint8Array([99])))).rgba), [99, 99, 99, 255]);
  // float16: 1.0 = 0x3c00, 0.5 = 0x3800, 0.0 = 0x0000, 1.0 = 0x3c00
  const f16 = new Uint16Array([0x3c00, 0x3800, 0x0000, 0x3c00]);
  const f16Parsed = await parseKTX2(makeUncompKtx(VK_FORMAT.R16G16B16A16_SFLOAT, new Uint8Array(f16.buffer)));
  assert.deepEqual(Array.from(f16Parsed.rgba), [255, 128, 0, 255]);

  // Unknown required extension throws cleanly
  const badGlb = buildRawGLB({
    asset: { version: '2.0' },
    extensionsRequired: ['EXT_totally_unknown_ext'],
  }, null);
  assert.throws(() => parseGLB(badGlb), /Unsupported required glTF extension/);
});

// ============================================================================
// 7. Optional KHR_draco_mesh_compression Hook
// ============================================================================

test('KHR_draco_mesh_compression: graceful skip without decoder and async decode with opts.dracoDecoder', async () => {
  const dracoPayload = new Uint8Array([0x44, 0x52, 0x41, 0x43, 0x4f, 0x01, 0x02, 0x03]);
  const gltf = {
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_draco_mesh_compression'],
    extensionsRequired: ['KHR_draco_mesh_compression'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: 'draco_node', mesh: 0 }],
    meshes: [{
      primitives: [{
        attributes: { POSITION: 0 },
        extensions: {
          KHR_draco_mesh_compression: { bufferView: 0, attributes: { POSITION: 0 } },
        },
      }],
    }],
    accessors: [{ componentType: COMPONENT_TYPES.FLOAT, count: 3, type: 'VEC3' }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: dracoPayload.byteLength }],
    buffers: [{ byteLength: dracoPayload.byteLength }],
  };
  const glb = buildRawGLB(gltf, dracoPayload);

  // Without decoder: does not throw
  const skipped = await loadGLB(glb);
  assert.equal(skipped.objects.length, 0);

  // With async opts.dracoDecoder: decodes cleanly
  const decoded = await loadGLB(glb, {
    dracoDecoder: async (bytes, ext) => {
      assert.deepEqual(bytes, dracoPayload);
      assert.equal(ext.bufferView, 0);
      return {
        positions: new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0]),
        indices: new Uint32Array([0, 1, 2]),
      };
    },
  });
  assert.equal(decoded.objects.length, 1);
  assert.equal(decoded.objects[0].mesh.vertexCount, 3);
  assert.equal(decoded.objects[0].mesh.positions[3], 2);
});
