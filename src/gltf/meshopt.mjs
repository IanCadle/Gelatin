// @gelatin/engine/gltf/meshopt — Zero-dependency, bit-exact KHR/EXT_meshopt_compression
// decoder implementing meshoptimizer v0.22+/v1.x vertex (v0/v1), index (v0/v1), index sequence
// (v0/v1), and OCTAHEDRAL / QUATERNION / EXPONENTIAL / COLOR post-decompression filters.

const VERTEX_HEADER = 0xa0;
const INDEX_HEADER = 0xe0;
const SEQUENCE_HEADER = 0xd0;

const VERTEX_BLOCK_SIZE_BYTES = 8192;
const VERTEX_BLOCK_MAX_SIZE = 256;
const BYTE_GROUP_SIZE = 16;
const TAIL_MIN_V0 = 32;
const TAIL_MIN_V1 = 24;
const INDEX_CODEAUX_SIZE = 16;
const SEQUENCE_TAIL_SIZE = 4;

const DEFAULT_CODEAUX_TABLE = new Uint8Array([
  0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86,
  0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
]);

function getVertexBlockSize(stride) {
  const result = Math.floor(VERTEX_BLOCK_SIZE_BYTES / stride) & ~(BYTE_GROUP_SIZE - 1);
  return result < VERTEX_BLOCK_MAX_SIZE ? result : VERTEX_BLOCK_MAX_SIZE;
}

function unzigzag8(v) {
  return ((v >>> 1) ^ -(v & 1)) & 0xff;
}

function unzigzag16(v) {
  return ((v >>> 1) ^ -(v & 1)) & 0xffff;
}

function unzigzag32(v) {
  return ((v >>> 1) ^ -(v & 1)) | 0;
}

// ============================================================================
// Vertex Buffer Decoder (meshoptimizer vertexcodec.cpp v0 & v1)
// ============================================================================

function decodeBytesGroup(src, pos, dataEnd, out, outOff, mode) {
  if (mode === 0) {
    out.fill(0, outOff, outOff + 16);
    return pos;
  }
  if (mode === 1) {
    // 1-bit mask (2 bytes, LSB-first): bit 1 => read literal byte
    if (pos + 2 > dataEnd) throw new Error('meshopt vertex: truncated 1-bit group');
    const b0 = src[pos];
    const b1 = src[pos + 1];
    let p = pos + 2;
    for (let i = 0; i < 8; i++) {
      if ((b0 >>> i) & 1) {
        if (p >= dataEnd) throw new Error('meshopt vertex: truncated 1-bit literal');
        out[outOff + i] = src[p++];
      } else {
        out[outOff + i] = 0;
      }
    }
    for (let i = 0; i < 8; i++) {
      if ((b1 >>> i) & 1) {
        if (p >= dataEnd) throw new Error('meshopt vertex: truncated 1-bit literal');
        out[outOff + 8 + i] = src[p++];
      } else {
        out[outOff + 8 + i] = 0;
      }
    }
    return p;
  }
  if (mode === 2) {
    // 2-bit packed (4 bytes, MSB-first): value 3 => read literal byte
    if (pos + 4 > dataEnd) throw new Error('meshopt vertex: truncated 2-bit group');
    let p = pos + 4;
    for (let i = 0; i < 4; i++) {
      const byte = src[pos + i];
      const base = outOff + i * 4;
      for (let j = 0; j < 4; j++) {
        const v = (byte >>> (6 - j * 2)) & 3;
        if (v === 3) {
          if (p >= dataEnd) throw new Error('meshopt vertex: truncated 2-bit sentinel literal');
          out[base + j] = src[p++];
        } else {
          out[base + j] = v;
        }
      }
    }
    return p;
  }
  if (mode === 3) {
    // 4-bit packed (8 bytes, MSB-first): value 15 => read literal byte
    if (pos + 8 > dataEnd) throw new Error('meshopt vertex: truncated 4-bit group');
    let p = pos + 8;
    for (let i = 0; i < 8; i++) {
      const byte = src[pos + i];
      const hi = byte >>> 4;
      const lo = byte & 0x0f;
      if (hi === 15) {
        if (p >= dataEnd) throw new Error('meshopt vertex: truncated 4-bit sentinel literal');
        out[outOff + i * 2] = src[p++];
      } else {
        out[outOff + i * 2] = hi;
      }
      if (lo === 15) {
        if (p >= dataEnd) throw new Error('meshopt vertex: truncated 4-bit sentinel literal');
        out[outOff + i * 2 + 1] = src[p++];
      } else {
        out[outOff + i * 2 + 1] = lo;
      }
    }
    return p;
  }
  // mode === 4: 8-bit raw literals (16 bytes)
  if (pos + 16 > dataEnd) throw new Error('meshopt vertex: truncated 8-bit group');
  out.set(src.subarray(pos, pos + 16), outOff);
  return pos + 16;
}

// V0 group codes: 0->0bit(0), 1->2bit(2), 2->4bit(3), 3->8bit(4)
const V0_MODE_MAP = new Uint8Array([0, 2, 3, 4]);

function decodeBytesChannel(src, pos, dataEnd, out, alignedCount, version, hbits) {
  const groups = alignedCount >>> 4;
  const headerSize = (groups + 3) >>> 2;
  if (pos + headerSize > dataEnd) {
    throw new Error('meshopt vertex: truncated channel header');
  }
  const hdrStart = pos;
  let p = pos + headerSize;
  for (let g = 0; g < groups; g++) {
    const rawCode = (src[hdrStart + (g >>> 2)] >>> ((g & 3) * 2)) & 3;
    const mode = version === 0 ? V0_MODE_MAP[rawCode] : rawCode + hbits;
    p = decodeBytesGroup(src, p, dataEnd, out, g << 4, mode);
  }
  return p;
}

/**
 * Decode an EXT_meshopt_compression ATTRIBUTES buffer (meshoptimizer v0 & v1).
 *
 * @param {Uint8Array} src
 * @param {number} count - Number of vertices
 * @param {number} stride - Vertex byte stride (multiple of 4, 4..256)
 * @returns {Uint8Array}
 */
export function decodeMeshoptVertexBuffer(src, count, stride) {
  if (stride <= 0 || stride > 256 || (stride & 3) !== 0) {
    throw new Error(`meshopt vertex: invalid stride ${stride} (expected multiple of 4 in 4..256)`);
  }
  if (src.byteLength < 1) {
    throw new Error('meshopt vertex: empty input buffer');
  }
  const header = src[0];
  if ((header & 0xf0) !== VERTEX_HEADER) {
    throw new Error(`meshopt vertex: invalid header 0x${header.toString(16)} (expected 0xa0/0xa1)`);
  }
  const version = header & 0x0f;
  if (version > 1) {
    throw new Error(`meshopt vertex: unsupported version ${version}`);
  }

  checkCount('vertex', count);
  // A vertex takes at least 2 bits per 16 values (v0), or a control byte per 256x4 values (v1).
  if (count * stride > src.byteLength * (version === 0 ? 64 : 1024)) {
    throw new Error(`meshopt vertex: ${src.byteLength} bytes cannot hold ${count} vertices of ${stride} bytes`);
  }

  const channelCount = stride >>> 2;
  const tailSize = version === 0
    ? (stride < TAIL_MIN_V0 ? TAIL_MIN_V0 : stride)
    : Math.max(TAIL_MIN_V1, stride + channelCount);

  if (src.byteLength < 1 + tailSize) {
    throw new Error(`meshopt vertex: buffer too short (${src.byteLength} < ${1 + tailSize})`);
  }

  const out = new Uint8Array(count * stride);
  if (count === 0) return out;

  const dataEnd = src.byteLength - tailSize;
  const lastVertex = new Uint8Array(stride);
  let channels = null;

  if (version === 0) {
    lastVertex.set(src.subarray(src.byteLength - stride, src.byteLength));
  } else {
    const chStart = src.byteLength - channelCount;
    lastVertex.set(src.subarray(chStart - stride, chStart));
    channels = src.subarray(chStart, src.byteLength);
    for (let c = 0; c < channelCount; c++) {
      if ((channels[c] & 3) === 3) {
        throw new Error(`meshopt vertex v1: invalid channel encoding mode 3 at attr ${c}`);
      }
    }
  }

  const blockSize = getVertexBlockSize(stride);
  const chanBuf = version === 0 ? new Uint8Array(blockSize) : new Uint8Array(blockSize * stride);
  let pos = 1;

  for (let vOff = 0; vOff < count; vOff += blockSize) {
    const blockCount = Math.min(blockSize, count - vOff);
    const aligned = (blockCount + 15) & ~15;
    const outBase = vOff * stride;

    if (version === 0) {
      for (let k = 0; k < stride; k++) {
        pos = decodeBytesChannel(src, pos, dataEnd, chanBuf, aligned, 0, 0);
        let prev = lastVertex[k];
        for (let i = 0; i < blockCount; i++) {
          prev = (prev + unzigzag8(chanBuf[i])) & 0xff;
          out[outBase + i * stride + k] = prev;
        }
        lastVertex[k] = prev;
      }
    } else {
      if (pos + channelCount > dataEnd) {
        throw new Error('meshopt vertex v1: truncated block channel control');
      }
      const ctrlStart = pos;
      pos += channelCount;

      for (let k = 0; k < stride; k++) {
        const chMode = (src[ctrlStart + (k >>> 2)] >>> ((k & 3) * 2)) & 3;
        const chOff = k * blockSize;
        if (chMode === 0) {
          pos = decodeBytesChannel(src, pos, dataEnd, chanBuf.subarray(chOff, chOff + aligned), aligned, 1, 0);
        } else if (chMode === 1) {
          pos = decodeBytesChannel(src, pos, dataEnd, chanBuf.subarray(chOff, chOff + aligned), aligned, 1, 1);
        } else if (chMode === 2) {
          chanBuf.fill(0, chOff, chOff + blockCount);
        } else {
          if (pos + blockCount > dataEnd) {
            throw new Error('meshopt vertex v1: truncated literal channel');
          }
          chanBuf.set(src.subarray(pos, pos + blockCount), chOff);
          pos += blockCount;
        }
      }

      for (let a = 0; a < channelCount; a++) {
        const tb = channels[a];
        const encMode = tb & 3;
        const k0 = a << 2;
        const o0 = k0 * blockSize;
        const o1 = (k0 + 1) * blockSize;
        const o2 = (k0 + 2) * blockSize;
        const o3 = (k0 + 3) * blockSize;

        if (encMode === 0) {
          let p0 = lastVertex[k0];
          let p1 = lastVertex[k0 + 1];
          let p2 = lastVertex[k0 + 2];
          let p3 = lastVertex[k0 + 3];
          for (let i = 0; i < blockCount; i++) {
            p0 = (p0 + unzigzag8(chanBuf[o0 + i])) & 0xff;
            p1 = (p1 + unzigzag8(chanBuf[o1 + i])) & 0xff;
            p2 = (p2 + unzigzag8(chanBuf[o2 + i])) & 0xff;
            p3 = (p3 + unzigzag8(chanBuf[o3 + i])) & 0xff;
            const dst = outBase + i * stride + k0;
            out[dst] = p0;
            out[dst + 1] = p1;
            out[dst + 2] = p2;
            out[dst + 3] = p3;
          }
          lastVertex[k0] = p0;
          lastVertex[k0 + 1] = p1;
          lastVertex[k0 + 2] = p2;
          lastVertex[k0 + 3] = p3;
        } else if (encMode === 1) {
          let lo = lastVertex[k0] | (lastVertex[k0 + 1] << 8);
          let hi = lastVertex[k0 + 2] | (lastVertex[k0 + 3] << 8);
          for (let i = 0; i < blockCount; i++) {
            const dLo = chanBuf[o0 + i] | (chanBuf[o1 + i] << 8);
            const dHi = chanBuf[o2 + i] | (chanBuf[o3 + i] << 8);
            lo = (lo + unzigzag16(dLo)) & 0xffff;
            hi = (hi + unzigzag16(dHi)) & 0xffff;
            const dst = outBase + i * stride + k0;
            out[dst] = lo & 0xff;
            out[dst + 1] = lo >>> 8;
            out[dst + 2] = hi & 0xff;
            out[dst + 3] = hi >>> 8;
          }
          lastVertex[k0] = lo & 0xff;
          lastVertex[k0 + 1] = lo >>> 8;
          lastVertex[k0 + 2] = hi & 0xff;
          lastVertex[k0 + 3] = hi >>> 8;
        } else {
          // encMode === 2: 32-bit XOR + right bit rotation
          const rot = tb >>> 4;
          let prev = (
            lastVertex[k0] |
            (lastVertex[k0 + 1] << 8) |
            (lastVertex[k0 + 2] << 16) |
            (lastVertex[k0 + 3] << 24)
          ) >>> 0;
          for (let i = 0; i < blockCount; i++) {
            const d = (
              chanBuf[o0 + i] |
              (chanBuf[o1 + i] << 8) |
              (chanBuf[o2 + i] << 16) |
              (chanBuf[o3 + i] << 24)
            ) >>> 0;
            const r = rot !== 0 ? (((d >>> rot) | (d << (32 - rot))) >>> 0) : d;
            prev = (prev ^ r) >>> 0;
            const dst = outBase + i * stride + k0;
            out[dst] = prev & 0xff;
            out[dst + 1] = (prev >>> 8) & 0xff;
            out[dst + 2] = (prev >>> 16) & 0xff;
            out[dst + 3] = (prev >>> 24) & 0xff;
          }
          lastVertex[k0] = prev & 0xff;
          lastVertex[k0 + 1] = (prev >>> 8) & 0xff;
          lastVertex[k0 + 2] = (prev >>> 16) & 0xff;
          lastVertex[k0 + 3] = (prev >>> 24) & 0xff;
        }
      }
    }
  }

  if (pos !== dataEnd) {
    throw new Error(`meshopt vertex: unexpected trailing bytes (read ${pos}, expected ${dataEnd})`);
  }

  return out;
}

// ============================================================================
// Index Buffer & Index Sequence Decoders (meshoptimizer indexcodec.cpp v0 & v1)
// ============================================================================

function checkCount(what, count) {
  if (!Number.isInteger(count) || count < 0) throw new Error(`meshopt ${what}: invalid count ${count}`);
}

function decodeVByte(src, state, dataEnd) {
  if (state.pos >= dataEnd) throw new Error('meshopt index: truncated VByte');
  const lead = src[state.pos++];
  if (lead < 128) return lead;
  let result = lead & 127;
  let shift = 7;
  for (let i = 0; i < 4; i++) {
    if (state.pos >= dataEnd) throw new Error('meshopt index: truncated VByte');
    const group = src[state.pos++];
    result |= (group & 127) << shift;
    shift += 7;
    if (group < 128) break;
  }
  return result >>> 0;
}

function writeIndexLE(out, idx, value, indexSize) {
  if (indexSize === 2) {
    const o = idx << 1;
    out[o] = value & 0xff;
    out[o + 1] = (value >>> 8) & 0xff;
  } else {
    const o = idx << 2;
    out[o] = value & 0xff;
    out[o + 1] = (value >>> 8) & 0xff;
    out[o + 2] = (value >>> 16) & 0xff;
    out[o + 3] = (value >>> 24) & 0xff;
  }
}

/**
 * Decode an EXT_meshopt_compression TRIANGLES index buffer (meshoptimizer v0 & v1).
 *
 * @param {Uint8Array} src
 * @param {number} count - Number of indices (multiple of 3)
 * @param {number} indexSize - 2 (Uint16) or 4 (Uint32)
 * @returns {Uint8Array}
 */
export function decodeMeshoptIndexBuffer(src, count, indexSize) {
  if (indexSize !== 2 && indexSize !== 4) {
    throw new Error(`meshopt index: invalid indexSize ${indexSize} (expected 2 or 4)`);
  }
  checkCount('index', count);
  if (count % 3 !== 0) {
    throw new Error(`meshopt index: count ${count} must be a multiple of 3`);
  }
  if (src.byteLength < 1 + INDEX_CODEAUX_SIZE) {
    throw new Error('meshopt index: buffer too short');
  }

  const header = src[0];
  if ((header & 0xf0) !== INDEX_HEADER) {
    throw new Error(`meshopt index: invalid header 0x${header.toString(16)} (expected 0xe0/0xe1)`);
  }
  const version = header & 0x0f;
  if (version > 1) {
    throw new Error(`meshopt index: unsupported version ${version}`);
  }

  const numTris = count / 3;
  const dataEnd = src.byteLength - INDEX_CODEAUX_SIZE;
  if (1 + numTris > dataEnd) {
    throw new Error('meshopt index: buffer too short for triangle codes');
  }

  const out = new Uint8Array(count * indexSize);
  if (count === 0) return out;

  const codeauxTable = src.subarray(dataEnd, src.byteLength);
  const edgeFifo = new Uint32Array(32).fill(0xffffffff);
  const vertexFifo = new Uint32Array(16).fill(0xffffffff);
  let efOff = 0;
  let vfOff = 0;
  let next = 0;
  let last = 0;

  const state = { pos: 1 + numTris };

  const pushEdge = (a, b) => {
    edgeFifo[efOff << 1] = a;
    edgeFifo[(efOff << 1) + 1] = b;
    efOff = (efOff + 1) & 15;
  };
  const pushVertex = (v) => {
    vertexFifo[vfOff] = v;
    vfOff = (vfOff + 1) & 15;
  };
  const decodeIdx = () => {
    const v = decodeVByte(src, state, dataEnd);
    last = (last + unzigzag32(v)) >>> 0;
    return last;
  };

  for (let t = 0; t < numTris; t++) {
    const code = src[1 + t];
    const fe = code >>> 4;
    const fec = code & 0x0f;

    let a, b, c;
    if (fe < 15) {
      const eIdx = (efOff - 1 - fe) & 15;
      a = edgeFifo[eIdx << 1];
      b = edgeFifo[(eIdx << 1) + 1];

      if (fec === 0) {
        c = next++;
        pushVertex(c);
      } else if (fec < (version >= 1 ? 13 : 15)) {
        c = vertexFifo[(vfOff - 1 - fec) & 15];
      } else {
        c = fec === 15 ? decodeIdx() : (last = (last + (fec === 13 ? -1 : 1)) >>> 0);
        pushVertex(c);
      }

      pushEdge(c, b);
      pushEdge(a, c);
    } else {
      let codeaux;
      if (fec < 14) {
        codeaux = codeauxTable[fec];
        a = next++;
        const fb = codeaux >>> 4;
        const fc = codeaux & 0x0f;
        b = fb === 0 ? next++ : vertexFifo[(vfOff - fb) & 15];
        c = fc === 0 ? next++ : vertexFifo[(vfOff - fc) & 15];

        pushVertex(a);
        if (fb === 0) pushVertex(b);
        if (fc === 0) pushVertex(c);
      } else {
        if (state.pos >= dataEnd) throw new Error('meshopt index: truncated codeaux');
        codeaux = src[state.pos++];
        if (codeaux === 0) next = 0;

        a = fec === 14 ? next++ : decodeIdx();
        const fb = codeaux >>> 4;
        const fc = codeaux & 0x0f;

        if (fb === 0) b = next++;
        else if (fb < 15) b = vertexFifo[(vfOff - fb) & 15];
        else b = decodeIdx();

        if (fc === 0) c = next++;
        else if (fc < 15) c = vertexFifo[(vfOff - fc) & 15];
        else c = decodeIdx();

        pushVertex(a);
        if (fb === 0 || fb === 15) pushVertex(b);
        if (fc === 0 || fc === 15) pushVertex(c);
      }

      pushEdge(b, a);
      pushEdge(c, b);
      pushEdge(a, c);
    }

    const base = t * 3;
    writeIndexLE(out, base, a, indexSize);
    writeIndexLE(out, base + 1, b, indexSize);
    writeIndexLE(out, base + 2, c, indexSize);
  }

  if (state.pos !== dataEnd) {
    throw new Error(`meshopt index: unexpected trailing bytes (read ${state.pos}, expected ${dataEnd})`);
  }

  return out;
}

/**
 * Decode an EXT_meshopt_compression INDICES sequence (meshoptimizer v0 & v1).
 *
 * @param {Uint8Array} src
 * @param {number} count - Number of indices
 * @param {number} indexSize - 2 (Uint16) or 4 (Uint32)
 * @returns {Uint8Array}
 */
export function decodeMeshoptIndexSequence(src, count, indexSize) {
  if (indexSize !== 2 && indexSize !== 4) {
    throw new Error(`meshopt sequence: invalid indexSize ${indexSize} (expected 2 or 4)`);
  }
  if (src.byteLength < 1 + SEQUENCE_TAIL_SIZE) {
    throw new Error('meshopt sequence: buffer too short');
  }

  const header = src[0];
  if ((header & 0xf0) !== SEQUENCE_HEADER) {
    throw new Error(`meshopt sequence: invalid header 0x${header.toString(16)} (expected 0xd0/0xd1)`);
  }
  const version = header & 0x0f;
  if (version > 1) {
    throw new Error(`meshopt sequence: unsupported version ${version}`);
  }

  const dataEnd = src.byteLength - SEQUENCE_TAIL_SIZE;
  checkCount('sequence', count);
  if (1 + count > dataEnd) {
    throw new Error(`meshopt sequence: ${src.byteLength} bytes cannot hold ${count} indices`);
  }
  const out = new Uint8Array(count * indexSize);
  const state = { pos: 1 };
  let last0 = 0;
  let last1 = 0;

  for (let i = 0; i < count; i++) {
    const v = decodeVByte(src, state, dataEnd);
    const delta = unzigzag32(v >>> 1);
    let idx;
    if ((v & 1) === 0) {
      last0 = (last0 + delta) >>> 0;
      idx = last0;
    } else {
      last1 = (last1 + delta) >>> 0;
      idx = last1;
    }
    writeIndexLE(out, i, idx, indexSize);
  }

  if (state.pos !== dataEnd) {
    throw new Error(`meshopt sequence: unexpected trailing bytes (read ${state.pos}, expected ${dataEnd})`);
  }

  return out;
}

// ============================================================================
// Vertex Post-Decompression Filters (meshoptimizer vertexfilter.cpp)
// ============================================================================

// IEEE-754 round-to-nearest-even matching WASM f32.nearest / SSE cvtps2dq in meshoptimizer SIMD
function nearestEven(x) {
  const fl = Math.floor(x);
  const fr = x - fl;
  if (fr > 0.5) return fl + 1;
  if (fr < 0.5) return fl;
  return (fl & 1) === 0 ? fl : fl + 1;
}

const QUAT_SCALE_CONST_F32 = Math.fround(32767.0 / Math.fround(Math.SQRT2));

/**
 * Apply a KHR/EXT_meshopt_compression post-decompression filter in-place.
 *
 * @param {Uint8Array} bytes - Decoded vertex bytes (modified in-place)
 * @param {number} count - Number of elements
 * @param {number} stride - Element byte stride
 * @param {'NONE' | 'OCTAHEDRAL' | 'QUATERNION' | 'EXPONENTIAL' | 'COLOR' | undefined | null} filter
 * @returns {Uint8Array}
 */
export function applyMeshoptFilter(bytes, count, stride, filter) {
  if (!filter || filter === 'NONE' || count === 0) return bytes;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const f32 = Math.fround;

  if (filter === 'OCTAHEDRAL') {
    if (stride === 4) {
      for (let i = 0; i < count; i++) {
        const o = i << 2;
        const one = f32(dv.getInt8(o + 2));
        let x = f32(dv.getInt8(o));
        let y = f32(dv.getInt8(o + 1));
        const z = f32(one - f32(Math.abs(x) + Math.abs(y)));
        const t = z < 0 ? z : 0;
        x = f32(x + (x >= 0 ? t : -t));
        y = f32(y + (y >= 0 ? t : -t));
        const len = f32(Math.sqrt(f32(f32(x * x) + f32(f32(y * y) + f32(z * z)))));
        const h = len > 0 ? f32(127.0 / len) : 0;
        dv.setInt8(o, nearestEven(f32(x * h)));
        dv.setInt8(o + 1, nearestEven(f32(y * h)));
        dv.setInt8(o + 2, nearestEven(f32(z * h)));
      }
      return bytes;
    }
    if (stride === 8) {
      for (let i = 0; i < count; i++) {
        const o = i << 3;
        const one = f32(dv.getInt16(o + 4, true));
        let x = f32(dv.getInt16(o, true));
        let y = f32(dv.getInt16(o + 2, true));
        const z = f32(one - f32(Math.abs(x) + Math.abs(y)));
        const t = z < 0 ? z : 0;
        x = f32(x + (x >= 0 ? t : -t));
        y = f32(y + (y >= 0 ? t : -t));
        const len = f32(Math.sqrt(f32(f32(x * x) + f32(f32(y * y) + f32(z * z)))));
        const h = len > 0 ? f32(32767.0 / len) : 0;
        dv.setInt16(o, nearestEven(f32(x * h)), true);
        dv.setInt16(o + 2, nearestEven(f32(y * h)), true);
        dv.setInt16(o + 4, nearestEven(f32(z * h)), true);
      }
      return bytes;
    }
    throw new Error(`meshopt OCTAHEDRAL filter requires stride 4 or 8 (got ${stride})`);
  }

  if (filter === 'QUATERNION') {
    if (stride !== 8) {
      throw new Error(`meshopt QUATERNION filter requires stride 8 (got ${stride})`);
    }
    const q = new Int16Array(4);
    for (let i = 0; i < count; i++) {
      const o = i << 3;
      const ix = dv.getInt16(o, true);
      const iy = dv.getInt16(o + 2, true);
      const iz = dv.getInt16(o + 4, true);
      const iw = dv.getInt16(o + 6, true);

      const qc = iw & 3;
      const denom = f32(iw | 3);
      const scale = denom !== 0 ? f32(QUAT_SCALE_CONST_F32 / denom) : 0;
      const fx = f32(ix);
      const fy = f32(iy);
      const fz = f32(iz);
      const sumSq = f32(f32(fx * fx) + f32(f32(fy * fy) + f32(fz * fz)));
      const wSq = f32(f32(2.0 * f32(denom * denom)) - sumSq);
      const fw = f32(Math.sqrt(wSq > 0 ? wSq : 0));

      q[qc] = nearestEven(f32(fw * scale));
      q[(qc + 1) & 3] = nearestEven(f32(fx * scale));
      q[(qc + 2) & 3] = nearestEven(f32(fy * scale));
      q[(qc + 3) & 3] = nearestEven(f32(fz * scale));

      dv.setInt16(o, q[0], true);
      dv.setInt16(o + 2, q[1], true);
      dv.setInt16(o + 4, q[2], true);
      dv.setInt16(o + 6, q[3], true);
    }
    return bytes;
  }

  if (filter === 'EXPONENTIAL') {
    if ((stride & 3) !== 0) {
      throw new Error(`meshopt EXPONENTIAL filter requires stride multiple of 4 (got ${stride})`);
    }
    const totalFloats = count * (stride >>> 2);
    for (let i = 0; i < totalFloats; i++) {
      const o = i << 2;
      const v = dv.getInt32(o, true);
      const exp = v >> 24;
      const mantissa = (v << 8) >> 8;
      dv.setFloat32(o, Math.pow(2, exp) * mantissa, true);
    }
    return bytes;
  }

  if (filter === 'COLOR') {
    if (stride === 4) {
      for (let i = 0; i < count; i++) {
        const o = i << 2;
        const y = bytes[o];
        const co = (bytes[o + 1] << 24) >> 24;
        const cg = (bytes[o + 2] << 24) >> 24;
        const a = bytes[o + 3];
        const max = a ? (1 << (32 - Math.clz32(a))) - 1 : 0;
        const scale = max ? f32(255.0 / f32(max)) : 0;
        const r = y + co - cg;
        const g = y + cg;
        const b = y - co - cg;
        const aa = ((a << 1) | (a & 1)) & max;
        bytes[o] = nearestEven(f32(f32(r) * scale)) & 0xff;
        bytes[o + 1] = nearestEven(f32(f32(g) * scale)) & 0xff;
        bytes[o + 2] = nearestEven(f32(f32(b) * scale)) & 0xff;
        bytes[o + 3] = nearestEven(f32(f32(aa) * scale)) & 0xff;
      }
      return bytes;
    }
    if (stride === 8) {
      for (let i = 0; i < count; i++) {
        const o = i << 3;
        const y = dv.getUint16(o, true);
        const co = dv.getInt16(o + 2, true);
        const cg = dv.getInt16(o + 4, true);
        const a = dv.getUint16(o + 6, true);
        const max = a ? (1 << (32 - Math.clz32(a))) - 1 : 0;
        const scale = max ? f32(65535.0 / f32(max)) : 0;
        const r = y + co - cg;
        const g = y + cg;
        const b = y - co - cg;
        const aa = ((a << 1) | (a & 1)) & max;
        dv.setUint16(o, nearestEven(f32(f32(r) * scale)) & 0xffff, true);
        dv.setUint16(o + 2, nearestEven(f32(f32(g) * scale)) & 0xffff, true);
        dv.setUint16(o + 4, nearestEven(f32(f32(b) * scale)) & 0xffff, true);
        dv.setUint16(o + 6, nearestEven(f32(f32(aa) * scale)) & 0xffff, true);
      }
      return bytes;
    }
    throw new Error(`meshopt COLOR filter requires stride 4 or 8 (got ${stride})`);
  }

  throw new Error(`meshopt: unknown filter "${filter}"`);
}
