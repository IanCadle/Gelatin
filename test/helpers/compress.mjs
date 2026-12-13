// Writes the compressed data the importer reads: meshopt v0 buffers and an uncompressed RGBA8 KTX2 file. The engine only reads
// these formats; tests and the pixel checks make their own input with this.

const VERTEX_HEADER = 0xa0;
const INDEX_HEADER = 0xe0;
const SEQUENCE_HEADER = 0xd0;

const DEFAULT_CODEAUX_TABLE = new Uint8Array([
  0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86,
  0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
]);

const toU8 = (input) => (ArrayBuffer.isView(input) ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength) : new Uint8Array(input));

function zigzag8(delta) {
  const s = (delta << 24) >> 24;
  return ((s << 1) ^ (s >> 7)) & 0xff;
}

function zigzag32(delta) {
  const s = delta | 0;
  return ((s << 1) ^ (s >> 31)) >>> 0;
}

function pushVByte(out, v) {
  let u = v >>> 0;
  while (u >= 128) {
    out.push((u & 127) | 128);
    u >>>= 7;
  }
  out.push(u);
}

/**
 * Encode raw vertex bytes into a valid meshoptimizer v0 (`0xa0`) EXT_meshopt_compression buffer.
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @param {number} count
 * @param {number} stride - Multiple of 4, 4..256
 * @returns {Uint8Array}
 */
export function encodeMeshoptVertexBuffer(input, count, stride) {
  const src = toU8(input);
  if (stride <= 0 || stride > 256 || (stride & 3) !== 0) {
    throw new Error(`meshopt encode vertex: invalid stride ${stride}`);
  }
  if (src.byteLength < count * stride) {
    throw new Error('meshopt encode vertex: source buffer shorter than count * stride');
  }

  const firstVertex = new Uint8Array(stride);
  if (count > 0) firstVertex.set(src.subarray(0, stride));
  const lastVertex = new Uint8Array(firstVertex);
  const blockSize = Math.min(Math.floor(8192 / stride) & ~15, 256);
  const out = [VERTEX_HEADER];
  const deltas = new Uint8Array(blockSize);

  for (let vOff = 0; vOff < count; vOff += blockSize) {
    const blockCount = Math.min(blockSize, count - vOff);
    const aligned = (blockCount + 15) & ~15;
    const groups = aligned >>> 4;
    const hdrSize = (groups + 3) >>> 2;

    for (let k = 0; k < stride; k++) {
      let prev = lastVertex[k];
      for (let i = 0; i < blockCount; i++) {
        const cur = src[(vOff + i) * stride + k];
        deltas[i] = zigzag8((cur - prev) & 0xff);
        prev = cur;
      }
      deltas.fill(0, blockCount, aligned);
      lastVertex[k] = prev;

      const hdrStart = out.length;
      for (let h = 0; h < hdrSize; h++) out.push(0);

      for (let g = 0; g < groups; g++) {
        const gOff = g << 4;
        let allZero = true;
        let sent2 = 0;
        let sent4 = 0;
        for (let i = 0; i < 16; i++) {
          const v = deltas[gOff + i];
          if (v !== 0) allZero = false;
          if (v >= 3) sent2++;
          if (v >= 15) sent4++;
        }

        let mode = 3;
        if (allZero) mode = 0;
        else if (4 + sent2 <= 8 + sent4 && 4 + sent2 <= 16) mode = 1;
        else if (8 + sent4 <= 16) mode = 2;

        out[hdrStart + (g >>> 2)] |= mode << ((g & 3) * 2);

        if (mode === 1) {
          const literals = [];
          for (let i = 0; i < 4; i++) {
            let b = 0;
            for (let j = 0; j < 4; j++) {
              let v = deltas[gOff + i * 4 + j];
              if (v >= 3) {
                literals.push(v);
                v = 3;
              }
              b = (b << 2) | v;
            }
            out.push(b);
          }
          for (let i = 0; i < literals.length; i++) out.push(literals[i]);
        } else if (mode === 2) {
          const literals = [];
          for (let i = 0; i < 8; i++) {
            let hi = deltas[gOff + i * 2];
            let lo = deltas[gOff + i * 2 + 1];
            if (hi >= 15) { literals.push(hi); hi = 15; }
            if (lo >= 15) { literals.push(lo); lo = 15; }
            out.push((hi << 4) | lo);
          }
          for (let i = 0; i < literals.length; i++) out.push(literals[i]);
        } else if (mode === 3) {
          for (let i = 0; i < 16; i++) out.push(deltas[gOff + i]);
        }
      }
    }
  }

  const tailSize = stride < 32 ? 32 : stride;
  for (let i = 0; i < tailSize - stride; i++) out.push(0);
  for (let i = 0; i < stride; i++) out.push(firstVertex[i]);

  return Uint8Array.from(out);
}

function readInputIndices(indices, count, indexSize) {
  if (indices instanceof Uint16Array || indices instanceof Uint32Array || Array.isArray(indices)) {
    return indices;
  }
  const bytes = toU8(indices);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const arr = new Uint32Array(count);
  if (indexSize === 2) {
    for (let i = 0; i < count; i++) arr[i] = dv.getUint16(i << 1, true);
  } else {
    for (let i = 0; i < count; i++) arr[i] = dv.getUint32(i << 2, true);
  }
  return arr;
}

/**
 * Encode triangle indices into a valid meshoptimizer v0 (`0xe0`) EXT_meshopt_compression buffer.
 *
 * @param {Uint16Array | Uint32Array | Uint8Array | ArrayBuffer | number[]} indices
 * @param {number} count - Number of indices (multiple of 3)
 * @param {number} [indexSize=4] - 2 or 4 (used when `indices` is raw bytes)
 * @returns {Uint8Array}
 */
export function encodeMeshoptIndexBuffer(indices, count, indexSize = 4) {
  if (count % 3 !== 0) throw new Error(`meshopt encode index: count ${count} must be multiple of 3`);
  const idx = readInputIndices(indices, count, indexSize);
  const numTris = count / 3;

  const codes = new Uint8Array(numTris);
  const data = [];
  const edgeFifo = new Uint32Array(32).fill(0xffffffff);
  const vertexFifo = new Uint32Array(16).fill(0xffffffff);
  let efOff = 0;
  let vfOff = 0;
  let next = 0;
  let last = 0;

  const pushEdge = (a, b) => {
    edgeFifo[efOff << 1] = a;
    edgeFifo[(efOff << 1) + 1] = b;
    efOff = (efOff + 1) & 15;
  };
  const pushVertex = (v) => {
    vertexFifo[vfOff] = v;
    vfOff = (vfOff + 1) & 15;
  };
  const findEdge = (a, b) => {
    for (let i = 0; i < 15; i++) {
      const eIdx = (efOff - 1 - i) & 15;
      if (edgeFifo[eIdx << 1] === a && edgeFifo[(eIdx << 1) + 1] === b) return i;
    }
    return -1;
  };
  const findVertexEdge = (v) => {
    for (let d = 1; d <= 14; d++) {
      if (vertexFifo[(vfOff - 1 - d) & 15] === v) return d;
    }
    return -1;
  };
  const findVertexFresh = (v) => {
    for (let d = 1; d <= 14; d++) {
      if (vertexFifo[(vfOff - d) & 15] === v) return d;
    }
    return -1;
  };
  const emitIdx = (v) => {
    const delta = (v - last) | 0;
    pushVByte(data, zigzag32(delta));
    last = v >>> 0;
  };

  for (let t = 0; t < numTris; t++) {
    let a = idx[t * 3] >>> 0;
    let b = idx[t * 3 + 1] >>> 0;
    let c = idx[t * 3 + 2] >>> 0;

    let fe = findEdge(a, b);
    if (fe < 0) {
      fe = findEdge(b, c);
      if (fe >= 0) { const tmp = a; a = b; b = c; c = tmp; }
      else {
        fe = findEdge(c, a);
        if (fe >= 0) { const tmp = c; c = b; b = a; a = tmp; }
      }
    }

    if (fe >= 0) {
      if (c === next) {
        codes[t] = fe << 4;
        next++;
        pushVertex(c);
      } else {
        const d = findVertexEdge(c);
        if (d > 0) {
          codes[t] = (fe << 4) | d;
        } else {
          codes[t] = (fe << 4) | 15;
          emitIdx(c);
          pushVertex(c);
        }
      }
      pushEdge(c, b);
      pushEdge(a, c);
    } else {
      // Rotate so `next` is in `a` if present
      if (b === next) { const tmp = a; a = b; b = c; c = tmp; }
      else if (c === next) { const tmp = c; c = b; b = a; a = tmp; }

      const isNextA = a === next;
      const savedNext = next;
      if (isNextA) next++;

      let fb;
      if (b === next) { fb = 0; next++; }
      else {
        const d = findVertexFresh(b);
        fb = d > 0 ? d : 15;
      }

      let fc;
      if (c === next) { fc = 0; next++; }
      else {
        const d = findVertexFresh(c);
        fc = d > 0 ? d : 15;
      }

      // Guard: on 0xfe/0xff, codeaux === 0x00 resets `next = 0`!
      // When isNextA && fb === 0 && fc === 0, DEFAULT_CODEAUX_TABLE[0] === 0x00 => uses 0xf0 cleanly!
      if (!isNextA && fb === 0 && fc === 0 && savedNext !== 0) {
        fb = 15;
        fc = 15;
        next = savedNext;
      }

      const codeaux = (fb << 4) | fc;
      let tableIdx = -1;
      if (isNextA && fb < 15 && fc < 15) {
        for (let i = 0; i < 14; i++) {
          if (DEFAULT_CODEAUX_TABLE[i] === codeaux) { tableIdx = i; break; }
        }
      }

      if (tableIdx >= 0) {
        codes[t] = 0xf0 | tableIdx;
      } else {
        codes[t] = isNextA ? 0xfe : 0xff;
        data.push(codeaux);
        if (!isNextA) emitIdx(a);
        if (fb === 15) emitIdx(b);
        if (fc === 15) emitIdx(c);
      }

      pushVertex(a);
      if (fb === 0 || fb === 15) pushVertex(b);
      if (fc === 0 || fc === 15) pushVertex(c);
      pushEdge(b, a);
      pushEdge(c, b);
      pushEdge(a, c);
    }
  }

  const out = new Uint8Array(1 + numTris + data.length + DEFAULT_CODEAUX_TABLE.length);
  out[0] = INDEX_HEADER;
  out.set(codes, 1);
  out.set(data, 1 + numTris);
  out.set(DEFAULT_CODEAUX_TABLE, 1 + numTris + data.length);
  return out;
}

/**
 * Encode an index sequence into a valid meshoptimizer v0 (`0xd0`) EXT_meshopt_compression buffer.
 *
 * @param {Uint16Array | Uint32Array | Uint8Array | ArrayBuffer | number[]} indices
 * @param {number} count
 * @param {number} [indexSize=4]
 * @returns {Uint8Array}
 */
export function encodeMeshoptIndexSequence(indices, count, indexSize = 4) {
  const idx = readInputIndices(indices, count, indexSize);
  const out = [SEQUENCE_HEADER];
  let last0 = 0;
  let last1 = 0;

  for (let i = 0; i < count; i++) {
    const v = idx[i] >>> 0;
    const d0 = (v - last0) | 0;
    const d1 = (v - last1) | 0;
    const z0 = zigzag32(d0);
    const z1 = zigzag32(d1);
    if (z0 <= z1) {
      pushVByte(out, (z0 << 1) >>> 0);
      last0 = v;
    } else {
      pushVByte(out, ((z1 << 1) | 1) >>> 0);
      last1 = v;
    }
  }

  out.push(0, 0, 0, 0);
  return Uint8Array.from(out);
}

/** An RGBA8 image as a KTX2 file with one level and no supercompression. */
export function encodeKTX2RGBA8(width, height, rgba, { srgb = true } = {}) {
  const pixels = toU8(rgba);
  const dfd = 104, data = dfd + 92;
  const out = new Uint8Array(data + width * height * 4);
  const dv = new DataView(out.buffer);
  const u64 = (at, v) => dv.setBigUint64(at, BigInt(v), true);
  out.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
  // VkFormat (R8G8B8A8 sRGB or unorm), type size, width, height, depth, layers, faces, levels, supercompression, data descriptor
  [srgb ? 43 : 37, 1, width, height, 0, 0, 1, 1, 0, dfd, 92].forEach((v, i) => dv.setUint32(12 + i * 4, v, true));
  u64(80, data); // level 0: offset, stored size, unpacked size
  u64(88, width * height * 4);
  u64(96, width * height * 4);
  dv.setUint32(dfd, 92, true);
  dv.setUint32(dfd + 8, 2 | (88 << 16), true); // descriptor version and size
  out.set([1, 1, srgb ? 2 : 1], dfd + 12); // RGBSDA, BT.709, transfer function
  out[dfd + 20] = 4; // bytes per pixel
  [0, 1, 2, 15].forEach((channel, i) => {
    const at = dfd + 28 + i * 16;
    dv.setUint16(at, i * 8, true);
    out[at + 2] = 7; // bits - 1
    out[at + 3] = channel | (channel === 15 && srgb ? 0x10 : 0); // alpha stays linear
    dv.setUint32(at + 12, 255, true);
  });
  out.set(pixels.subarray(0, width * height * 4), data);
  return out;
}
