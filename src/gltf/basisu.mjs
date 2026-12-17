// @gelatin/engine/gltf/basisu — Zero-dependency pure-JS RFC 8878 Zstandard frame decoder,
// Khronos UASTC LDR 4x4 (all 19 modes) decoder, and BasisLZ / ETC1S KTX2 decoder.
// Lazy-imported by `src/gltf/ktx2.mjs` so the base `@gelatin/engine/gltf` bundle stays < 40 KB Brotli.

// ============================================================================
// 1. RFC 8878 Zstandard Frame Decoder
// ============================================================================

const ZSTD_MAGIC = 0xfd2fb528;
const ZSTD_SKIP_MASK = 0xfffffff0;
const ZSTD_SKIP_MAGIC = 0x184d2a50;

const ZSTD_LL_DEFAULT = new Int8Array([
  4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
]);
const ZSTD_ML_DEFAULT = new Int8Array([
  1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
]);
const ZSTD_OF_DEFAULT = new Int8Array([
  1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
]);

const ZSTD_LL_BASE = new Int32Array([
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
  16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
]);
const ZSTD_LL_BITS = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
]);

const ZSTD_ML_BASE = new Int32Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
  19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
  35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539,
]);
const ZSTD_ML_BITS = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
]);

let zstdPredefCache = null;

function buildFseTable(norm, count, log) {
  const size = 1 << log;
  const mask = size - 1;
  const step = (size >>> 1) + (size >>> 3) + 3;
  const sym = new Uint8Array(size);
  const bits = new Uint8Array(size);
  const base = new Uint16Array(size);
  const next = new Uint16Array(count);

  let high = size;
  for (let s = 0; s < count; s++) {
    const n = norm[s];
    if (n === -1) {
      sym[--high] = s;
      next[s] = 1;
    } else if (n > 0) {
      next[s] = n;
    }
  }
  let pos = 0;
  for (let s = 0; s < count; s++) {
    const n = norm[s];
    for (let i = 0; i < n; i++) {
      sym[pos] = s;
      do { pos = (pos + step) & mask; } while (pos >= high);
    }
  }
  for (let i = 0; i < size; i++) {
    const s = sym[i];
    const ns = next[s]++;
    const nb = log - (31 - Math.clz32(ns));
    bits[i] = nb;
    base[i] = (ns << nb) - size;
  }
  return { log, sym, bits, base };
}

function makeRleFseTable(symbol) {
  return {
    log: 0,
    sym: new Uint8Array([symbol]),
    bits: new Uint8Array([0]),
    base: new Uint16Array([0]),
  };
}

function getPredefFseTables() {
  if (!zstdPredefCache) {
    zstdPredefCache = {
      ll: buildFseTable(ZSTD_LL_DEFAULT, 36, 6),
      of: buildFseTable(ZSTD_OF_DEFAULT, 29, 5),
      ml: buildFseTable(ZSTD_ML_DEFAULT, 53, 6),
    };
  }
  return zstdPredefCache;
}

function readFseDistribution(src, startPos, endPos, maxSymbol, maxLog) {
  let bitPos = 0;
  const maxBits = (endPos - startPos) * 8;
  const peek = (n) => {
    const byteOff = startPos + (bitPos >>> 3);
    const shift = bitPos & 7;
    let v = (src[byteOff] ?? 0) | ((src[byteOff + 1] ?? 0) << 8) | ((src[byteOff + 2] ?? 0) << 16) | ((src[byteOff + 3] ?? 0) << 24);
    v >>>= shift;
    return n === 32 ? (v >>> 0) : (v & ((1 << n) - 1));
  };
  const log = peek(4) + 5;
  bitPos += 4;
  if (log > maxLog) throw new Error(`zstd: FSE accuracy log ${log} exceeds ${maxLog}`);
  const norm = new Int16Array(maxSymbol + 1);
  let remaining = (1 << log) + 1;
  let threshold = 1 << log;
  let nbBits = log + 1;
  let sym = 0;
  let prevZero = false;

  while (remaining > 1 && sym <= maxSymbol) {
    if (prevZero) {
      let rep;
      do {
        rep = peek(2);
        bitPos += 2;
        sym += rep;
      } while (rep === 3);
      prevZero = false;
      if (sym > maxSymbol) break;
    }
    const maxVal = 2 * threshold - 1 - remaining;
    let val = peek(nbBits - 1);
    if (val < maxVal) {
      bitPos += nbBits - 1;
    } else {
      val = peek(nbBits);
      bitPos += nbBits;
      if (val >= threshold) val -= maxVal;
    }
    const count = val - 1;
    norm[sym++] = count;
    remaining -= count < 0 ? 1 : count;
    prevZero = count === 0;
    while (remaining < threshold) {
      nbBits--;
      threshold >>>= 1;
    }
    if (bitPos > maxBits + 8) throw new Error('zstd: truncated FSE table');
  }
  if (remaining !== 1) throw new Error('zstd: corrupted FSE distribution');
  const bytesRead = (bitPos + 7) >>> 3;
  return { table: buildFseTable(norm, sym, log), bytesRead };
}

function createBackwardBitReader(src, start, end) {
  if (end <= start) throw new Error('zstd: empty bitstream');
  const lastByte = src[end - 1];
  if (lastByte === 0) throw new Error('zstd: missing bitstream sentinel');
  const padBits = 31 - Math.clz32(lastByte);
  // bitPos counts bits remaining from `start * 8` up to the sentinel bit (exclusive).
  let remBits = (end - start - 1) * 8 + padBits;
  const read = (n) => {
    if (n === 0) return 0;
    remBits -= n;
    if (remBits < 0) {
      const avail = n + remBits;
      if (avail <= 0) return 0;
      const v = readAt(0, avail);
      return (v << (-remBits)) >>> 0;
    }
    return readAt(remBits, n);
  };
  const readAt = (bitIndex, n) => {
    const byteOff = start + (bitIndex >>> 3);
    const shift = bitIndex & 7;
    let v = (src[byteOff] ?? 0) | ((src[byteOff + 1] ?? 0) << 8) | ((src[byteOff + 2] ?? 0) << 16) | ((src[byteOff + 3] ?? 0) << 24);
    v >>>= shift;
    if (shift + n > 32) {
      const hi = src[byteOff + 4] ?? 0;
      v = (v | (hi << (32 - shift))) >>> 0;
    }
    return n === 32 ? (v >>> 0) : (v & ((1 << n) - 1));
  };
  return { read, remaining: () => remBits };
}

function buildZstdHuffman(weights, numWeights) {
  let weightSum = 0;
  for (let i = 0; i < numWeights; i++) {
    if (weights[i] > 0) weightSum += 1 << (weights[i] - 1);
  }
  const maxBits = 32 - Math.clz32(weightSum);
  if (maxBits > 11) throw new Error(`zstd: Huffman maxBits ${maxBits} > 11`);
  const left = (1 << maxBits) - weightSum;
  if (left <= 0 || (left & (left - 1)) !== 0) throw new Error('zstd: invalid Huffman weight sum');
  const lastWeight = 32 - Math.clz32(left);
  const totalSyms = numWeights + 1;
  const wArr = new Uint8Array(totalSyms);
  wArr.set(weights.subarray(0, numWeights), 0);
  wArr[numWeights] = lastWeight;

  const rankCount = new Uint16Array(maxBits + 2);
  for (let s = 0; s < totalSyms; s++) rankCount[wArr[s]]++;

  const tableSize = 1 << maxBits;
  const sym = new Uint8Array(tableSize);
  const bits = new Uint8Array(tableSize);
  const rankStart = new Uint16Array(maxBits + 2);
  let cur = 0;
  for (let w = 1; w <= maxBits; w++) {
    rankStart[w] = cur;
    cur += rankCount[w] * (1 << (w - 1));
  }
  for (let s = 0; s < totalSyms; s++) {
    const w = wArr[s];
    if (w === 0) continue;
    const len = maxBits + 1 - w;
    const span = 1 << (w - 1);
    const start = rankStart[w];
    for (let k = 0; k < span; k++) {
      sym[start + k] = s;
      bits[start + k] = len;
    }
    rankStart[w] = start + span;
  }
  return { maxBits, sym, bits };
}

function readZstdHuffmanTree(src, pos, end) {
  const hdr = src[pos++];
  const weights = new Uint8Array(256);
  let numWeights = 0;
  if (hdr >= 128) {
    numWeights = hdr - 127;
    const byteCount = (numWeights + 1) >>> 1;
    if (pos + byteCount > end) throw new Error('zstd: truncated direct Huffman weights');
    for (let i = 0; i < numWeights; i++) {
      const b = src[pos + (i >>> 1)];
      weights[i] = (i & 1) === 0 ? (b >>> 4) : (b & 0x0f);
    }
    pos += byteCount;
  } else {
    const compSize = hdr;
    const compEnd = pos + compSize;
    if (compEnd > end) throw new Error('zstd: truncated FSE Huffman weights');
    const { table, bytesRead } = readFseDistribution(src, pos, compEnd, 12, 6);
    const br = createBackwardBitReader(src, pos + bytesRead, compEnd);
    let s1 = br.read(table.log);
    let s2 = br.read(table.log);
    while (numWeights < 255) {
      weights[numWeights++] = table.sym[s1];
      const b1 = table.bits[s1];
      if (br.remaining() < b1) {
        weights[numWeights++] = table.sym[s2];
        break;
      }
      s1 = table.base[s1] + br.read(b1);
      weights[numWeights++] = table.sym[s2];
      const b2 = table.bits[s2];
      if (br.remaining() < b2) {
        weights[numWeights++] = table.sym[s1];
        break;
      }
      s2 = table.base[s2] + br.read(b2);
    }
    pos = compEnd;
  }
  return { huff: buildZstdHuffman(weights, numWeights), nextPos: pos };
}

function decodeHuffStream(src, start, end, huff, out, outOff, outLen) {
  const br = createBackwardBitReader(src, start, end);
  const { maxBits, sym, bits } = huff;
  const mask = (1 << maxBits) - 1;
  let state = br.read(maxBits);
  for (let i = 0; i < outLen; i++) {
    const idx = state & mask;
    out[outOff + i] = sym[idx];
    const nb = bits[idx];
    state = ((state << nb) | br.read(nb)) & mask;
  }
}

function decompressZstdSync(src, maxBytes) {
  const len = src.byteLength;
  const dv = new DataView(src.buffer, src.byteOffset, len);
  const limit = maxBytes > 0 ? maxBytes : 256 * 1024 * 1024;
  const chunks = [];
  let totalOut = 0;
  let pos = 0;

  while (pos < len) {
    if (pos + 4 > len) throw new Error('zstd: truncated frame magic');
    const magic = dv.getUint32(pos, true);
    pos += 4;
    if ((magic & ZSTD_SKIP_MASK) === ZSTD_SKIP_MAGIC) {
      if (pos + 4 > len) throw new Error('zstd: truncated skippable frame');
      const skipLen = dv.getUint32(pos, true);
      pos += 4 + skipLen;
      continue;
    }
    if (magic !== ZSTD_MAGIC) {
      throw new Error(`zstd: invalid frame magic 0x${magic.toString(16)}`);
    }

    const fhd = src[pos++];
    const fcsFlag = (fhd >>> 6) & 3;
    const singleSegment = (fhd >>> 5) & 1;
    const checksumFlag = (fhd >>> 2) & 1;
    const dictIdFlag = fhd & 3;
    if (!singleSegment) pos++; // window descriptor
    const dictIdSize = dictIdFlag === 3 ? 4 : dictIdFlag;
    if (dictIdSize > 0) {
      pos += dictIdSize;
      throw new Error('zstd: external dictionaries are not supported');
    }

    let fcs = -1;
    if (fcsFlag === 0) {
      if (singleSegment) fcs = src[pos++];
    } else if (fcsFlag === 1) {
      fcs = dv.getUint16(pos, true) + 256;
      pos += 2;
    } else if (fcsFlag === 2) {
      fcs = dv.getUint32(pos, true);
      pos += 4;
    } else {
      fcs = dv.getUint32(pos, true) + dv.getUint32(pos + 4, true) * 0x100000000;
      pos += 8;
    }
    const remLimit = limit - totalOut;
    if (fcs > 0 && fcs > remLimit) {
      throw new Error(`zstd: frame size ${fcs} exceeds limit ${limit}`);
    }

    let outCap = Math.min(remLimit, Math.max(256, Math.min(len * 8, 65536)));
    if (fcs >= 0 && fcs < outCap) outCap = fcs;
    let frameOut = new Uint8Array(outCap);
    let outPos = 0;

    const ensureCap = (add) => {
      const need = outPos + add;
      if (need > remLimit) throw new Error(`zstd: output exceeds limit ${limit}`);
      if (need <= outCap) return;
      let nextCap = Math.max(outCap, 256);
      while (nextCap < need) nextCap = Math.min(remLimit, nextCap * 2);
      outCap = nextCap;
      const nextBuf = new Uint8Array(outCap);
      nextBuf.set(frameOut.subarray(0, outPos));
      frameOut = nextBuf;
    };

    let prevHuff = null;
    let prevLL = null;
    let prevOF = null;
    let prevML = null;
    const rep = [1, 4, 8];

    for (;;) {
      if (pos + 3 > len) throw new Error('zstd: truncated block header');
      const bh = src[pos] | (src[pos + 1] << 8) | (src[pos + 2] << 16);
      pos += 3;
      const lastBlock = bh & 1;
      const blockType = (bh >>> 1) & 3;
      const blockSize = bh >>> 3;

      if (blockType === 0) {
        if (pos + blockSize > len) throw new Error('zstd: truncated raw block');
        ensureCap(blockSize);
        frameOut.set(src.subarray(pos, pos + blockSize), outPos);
        outPos += blockSize;
        pos += blockSize;
      } else if (blockType === 1) {
        if (pos >= len) throw new Error('zstd: truncated RLE block');
        const v = src[pos++];
        ensureCap(blockSize);
        frameOut.fill(v, outPos, outPos + blockSize);
        outPos += blockSize;
      } else if (blockType === 2) {
        const blockEnd = pos + blockSize;
        if (blockEnd > len) throw new Error('zstd: truncated compressed block');
        let p = pos;

        // 1. Literals section
        const lhb = src[p];
        const litType = lhb & 3;
        const sizeFmt = (lhb >>> 2) & 3;
        let literals;
        if (litType === 0 || litType === 1) {
          let regenSize;
          if (sizeFmt === 0 || sizeFmt === 2) {
            regenSize = lhb >>> 3;
            p += 1;
          } else if (sizeFmt === 1) {
            regenSize = (lhb >>> 4) | (src[p + 1] << 4);
            p += 2;
          } else {
            regenSize = (lhb >>> 4) | (src[p + 1] << 4) | (src[p + 2] << 12);
            p += 3;
          }
          if (litType === 0) {
            literals = src.subarray(p, p + regenSize);
            p += regenSize;
          } else {
            literals = new Uint8Array(regenSize).fill(src[p++]);
          }
        } else {
          let regenSize, compSize, streams;
          if (sizeFmt === 0 || sizeFmt === 1) {
            streams = sizeFmt === 0 ? 1 : 4;
            const h24 = src[p] | (src[p + 1] << 8) | (src[p + 2] << 16);
            regenSize = (h24 >>> 4) & 0x3ff;
            compSize = (h24 >>> 14) & 0x3ff;
            p += 3;
          } else if (sizeFmt === 2) {
            streams = 4;
            const h32 = (src[p] | (src[p + 1] << 8) | (src[p + 2] << 16) | (src[p + 3] << 24)) >>> 0;
            regenSize = (h32 >>> 4) & 0x3fff;
            compSize = (h32 >>> 18) & 0x3fff;
            p += 4;
          } else {
            streams = 4;
            const lo = (src[p] | (src[p + 1] << 8) | (src[p + 2] << 16) | (src[p + 3] << 24)) >>> 0;
            const hi = src[p + 4];
            regenSize = (lo >>> 4) & 0x3ffff;
            compSize = ((lo >>> 22) | (hi << 10)) & 0x3ffff;
            p += 5;
          }
          const litEnd = p + compSize;
          if (litEnd > blockEnd) throw new Error('zstd: truncated Huffman literals');
          let huff = prevHuff;
          if (litType === 2) {
            const parsedTree = readZstdHuffmanTree(src, p, litEnd);
            huff = parsedTree.huff;
            prevHuff = huff;
            p = parsedTree.nextPos;
          } else if (!huff) {
            throw new Error('zstd: treeless literals without prior Huffman tree');
          }
          literals = new Uint8Array(regenSize);
          if (streams === 1) {
            decodeHuffStream(src, p, litEnd, huff, literals, 0, regenSize);
          } else {
            const s1 = src[p] | (src[p + 1] << 8);
            const s2 = src[p + 2] | (src[p + 3] << 8);
            const s3 = src[p + 4] | (src[p + 5] << 8);
            const sBase = p + 6;
            const s4Start = sBase + s1 + s2 + s3;
            if (s4Start > litEnd) throw new Error('zstd: invalid 4-stream Huffman jump table');
            const seg = (regenSize + 3) >>> 2;
            decodeHuffStream(src, sBase, sBase + s1, huff, literals, 0, seg);
            decodeHuffStream(src, sBase + s1, sBase + s1 + s2, huff, literals, seg, seg);
            decodeHuffStream(src, sBase + s1 + s2, s4Start, huff, literals, seg * 2, seg);
            decodeHuffStream(src, s4Start, litEnd, huff, literals, seg * 3, regenSize - seg * 3);
          }
          p = litEnd;
        }

        // 2. Sequences section
        let numSeq = src[p++];
        if (numSeq >= 128) {
          if (numSeq < 255) numSeq = ((numSeq - 128) << 8) + src[p++];
          else { numSeq = (src[p] | (src[p + 1] << 8)) + 0x7f00; p += 2; }
        }

        let litPos = 0;
        if (numSeq > 0) {
          const modes = src[p++];
          const predef = getPredefFseTables();
          const loadTable = (mode, pre, prev, maxSym, maxLog) => {
            if (mode === 0) return pre;
            if (mode === 1) return makeRleFseTable(src[p++]);
            if (mode === 2) {
              const r = readFseDistribution(src, p, blockEnd, maxSym, maxLog);
              p += r.bytesRead;
              return r.table;
            }
            if (!prev) throw new Error('zstd: repeat FSE table without prior table');
            return prev;
          };
          const llTab = prevLL = loadTable((modes >>> 6) & 3, predef.ll, prevLL, 35, 9);
          const ofTab = prevOF = loadTable((modes >>> 4) & 3, predef.of, prevOF, 31, 8);
          const mlTab = prevML = loadTable((modes >>> 2) & 3, predef.ml, prevML, 52, 9);

          const br = createBackwardBitReader(src, p, blockEnd);
          let llState = br.read(llTab.log);
          let ofState = br.read(ofTab.log);
          let mlState = br.read(mlTab.log);

          for (let i = 0; i < numSeq; i++) {
            const ofCode = ofTab.sym[ofState];
            const mlCode = mlTab.sym[mlState];
            const llCode = llTab.sym[llState];

            // RFC 8878 order: Offset, MatchLength, LiteralLength extra bits
            const rawOf = ((1 << ofCode) >>> 0) + br.read(ofCode);
            const mlVal = ZSTD_ML_BASE[mlCode] + br.read(ZSTD_ML_BITS[mlCode]);
            const llVal = ZSTD_LL_BASE[llCode] + br.read(ZSTD_LL_BITS[llCode]);

            if (i < numSeq - 1) {
              llState = llTab.base[llState] + br.read(llTab.bits[llState]);
              mlState = mlTab.base[mlState] + br.read(mlTab.bits[mlState]);
              ofState = ofTab.base[ofState] + br.read(ofTab.bits[ofState]);
            }

            let offset;
            if (ofCode > 1) {
              offset = rawOf - 3;
              rep[2] = rep[1];
              rep[1] = rep[0];
              rep[0] = offset;
            } else {
              const idx = rawOf - 1 + (llVal === 0 ? 1 : 0);
              if (idx === 0) {
                offset = rep[0];
              } else if (idx === 1) {
                offset = rep[1];
                rep[1] = rep[0];
                rep[0] = offset;
              } else if (idx === 2) {
                offset = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = offset;
              } else {
                offset = rep[0] - 1;
                if (offset <= 0) throw new Error('zstd: invalid repeat offset 0');
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = offset;
              }
            }

            ensureCap(llVal + mlVal);
            if (llVal > 0) {
              frameOut.set(literals.subarray(litPos, litPos + llVal), outPos);
              litPos += llVal;
              outPos += llVal;
            }
            if (mlVal > 0) {
              if (offset > outPos) throw new Error(`zstd: match offset ${offset} exceeds output ${outPos}`);
              let mSrc = outPos - offset;
              for (let m = 0; m < mlVal; m++) frameOut[outPos++] = frameOut[mSrc++];
            }
          }
        }

        const remLit = literals.byteLength - litPos;
        if (remLit > 0) {
          ensureCap(remLit);
          frameOut.set(literals.subarray(litPos), outPos);
          outPos += remLit;
        }
        pos = blockEnd;
      } else {
        throw new Error('zstd: reserved block type 3');
      }

      if (lastBlock) break;
    }

    if (checksumFlag) pos += 4;
    if (fcs >= 0 && outPos !== fcs) {
      throw new Error(`zstd: frame size mismatch (header claimed ${fcs}, decoded ${outPos})`);
    }
    chunks.push(outPos === frameOut.byteLength ? frameOut : frameOut.slice(0, outPos));
    totalOut += outPos;
  }

  if (chunks.length === 1) return chunks[0];
  const merged = new Uint8Array(totalOut);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.byteLength; }
  return merged;
}

/** Decompress a Zstandard frame (uses native `DecompressionStream('zstd')` if present, else pure-JS RFC 8878). */
export async function decompressZstd(bytes, maxBytes = 0) {
  if (typeof DecompressionStream === 'function') {
    let ds = null;
    try {
      ds = new DecompressionStream('zstd');
    } catch {
      ds = null;
    }
    if (ds) {
      const reader = new Blob([bytes]).stream().pipeThrough(ds).getReader();
      const chunks = [];
      let total = 0;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        total += value.byteLength;
        if (maxBytes > 0 && total > maxBytes) {
          await reader.cancel();
          throw new Error(`Invalid KTX2: Zstd level inflates past its claimed ${maxBytes} bytes`);
        }
        chunks.push(value);
      }
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) { out.set(c, off); off += c.byteLength; }
      return out;
    }
  }
  return decompressZstdSync(bytes, maxBytes);
}

// ============================================================================
// 2. Khronos UASTC LDR 4x4 Decoder (all 19 modes, modes 0..18)
// ============================================================================

// 6-bit prefix lookup table mapping bits [0..5] of byte 0 -> mode 0..18.
const UASTC_MODE_SPECS = [
  // [code, codeLen, subsets, planes, comps, epRange, wtBits, patOrComp2Bit, patBits, epBit, wtBit]
  [0x01, 4, 1, 1, 3, 19, 4, -1, 0, 19, 65], // Mode 0
  [0x35, 6, 1, 1, 3, 20, 2, -1, 0, 21, 69], // Mode 1
  [0x1d, 5, 2, 1, 3, 8,  3, 20, 5, 25, 73], // Mode 2
  [0x03, 5, 3, 1, 3, 7,  2, 20, 4, 24, 89], // Mode 3
  [0x13, 5, 2, 1, 3, 12, 2, 20, 5, 25, 89], // Mode 4
  [0x0b, 5, 1, 1, 3, 20, 3, -1, 0, 20, 68], // Mode 5
  [0x1b, 5, 1, 2, 3, 18, 2, 20, 2, 22, 66], // Mode 6
  [0x07, 5, 2, 1, 3, 12, 2, 20, 5, 25, 89], // Mode 7 (19 patterns)
  [0x17, 5, 0, 0, 4, 0,  0, -1, 0, 5,  -1], // Mode 8 (void-extent solid RGBA8)
  [0x0f, 5, 2, 1, 4, 8,  2, 28, 5, 33, 97], // Mode 9
  [0x02, 3, 1, 1, 4, 13, 4, -1, 0, 20, 65], // Mode 10
  [0x00, 2, 1, 2, 4, 13, 2, 19, 2, 21, 66], // Mode 11
  [0x06, 3, 1, 1, 4, 19, 3, -1, 0, 20, 81], // Mode 12
  [0x1f, 5, 1, 2, 4, 20, 1, 28, 2, 30, 94], // Mode 13
  [0x0d, 5, 1, 1, 4, 20, 2, -1, 0, 28, 92], // Mode 14
  [0x05, 6, 1, 1, 2, 20, 4, -1, 0, 30, 62], // Mode 15 (LA)
  [0x15, 6, 2, 1, 2, 20, 2, 29, 5, 34, 98], // Mode 16 (LA 2-subset)
  [0x25, 6, 1, 2, 2, 20, 2, -1, 0, 29, 61], // Mode 17 (LA dual-plane)
  [0x09, 4, 1, 1, 3, 11, 5, -1, 0, 19, 49], // Mode 18
];

const UASTC_PAT2 = new Uint16Array([
  52428, 34952, 4369, 60616, 14207, 65260, 311, 4991, 51200, 19, 65152, 6143, 23, 255, 65520,
  4095, 65393, 36607, 2254, 140, 29456, 52991, 29489, 2188, 52975, 26214, 61455, 21845, 3855, 14025,
]);
const UASTC_PAT7 = new Uint16Array([
  240, 17476, 307, 52352, 61695, 8738, 65480, 52430, 15363, 238, 30464, 12291, 206, 65408, 28671, 4915, 4607, 4972, 239,
]);
const UASTC_PAT3 = new Uint32Array([
  2779054080, 2852148565, 2852126805, 43605, 623191333, 2492765332, 1482184792, 1448477186, 2459079314, 1437204565, 2689618080,
]);

const UASTC_WEIGHT_TABLES = {
  1: new Uint8Array([0, 64]),
  2: new Uint8Array([0, 21, 43, 64]),
  3: new Uint8Array([0, 9, 18, 27, 37, 46, 55, 64]),
  4: new Uint8Array([0, 4, 8, 12, 17, 21, 25, 29, 35, 39, 43, 47, 52, 56, 60, 64]),
  5: new Uint8Array([
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
  ]),
};

let uastcTables = null;

function getUastcTables() {
  if (uastcTables) return uastcTables;
  const modeLut = new Int8Array(64).fill(-1);
  for (let m = 0; m < UASTC_MODE_SPECS.length; m++) {
    const [code, len] = UASTC_MODE_SPECS[m];
    const mask = (1 << len) - 1;
    for (let i = 0; i < 64; i++) if ((i & mask) === code) modeLut[i] = m;
  }
  // UASTC ETQ base-3 (8-bit -> 5 trits) and base-5 (7-bit -> 3 quints) tables
  const trits5 = new Uint8Array(256 * 5);
  for (let T = 0; T < 256; T++) {
    let v = T;
    const o = T * 5;
    for (let k = 0; k < 5; k++) { trits5[o + k] = v % 3; v = (v / 3) | 0; }
  }
  const quints3 = new Uint8Array(128 * 3);
  for (let Q = 0; Q < 128; Q++) {
    let v = Q;
    const o = Q * 3;
    for (let k = 0; k < 3; k++) { quints3[o + k] = v % 5; v = (v / 5) | 0; }
  }
  // ASTC BISE endpoint unquantization tables (Khronos ASTC spec Table C.2.16)
  // Exact ASTC unquantize_color_endpoint for ranges 7, 8, 11, 12, 13, 18, 19, 20:
  const unquant = {};
  const makeUnquant = (range) => {
    // [trits, quints, bits, count]
    const cfg = {
      7: [1, 0, 2, 12], 8: [0, 0, 4, 16], 11: [0, 0, 5, 32], 12: [0, 1, 3, 40],
      13: [1, 0, 4, 48], 18: [0, 1, 5, 160], 19: [1, 0, 6, 192], 20: [0, 0, 8, 256],
    }[range];
    const [tr, qu, bits, count] = cfg;
    const lut = new Uint8Array(count);
    for (let v = 0; v < count; v++) {
      if (range === 8) { lut[v] = (v << 4) | v; continue; }
      if (range === 11) { lut[v] = (v << 3) | (v >>> 2); continue; }
      if (range === 20) { lut[v] = v; continue; }
      const b = v & ((1 << bits) - 1);
      const tq = v >>> bits;
      const A = (b & 1) ? 0x1ff : 0;
      const x = b >>> 1;
      // Exact Khronos ASTC / UASTC color endpoint unquantization
      let C = 0;
      let B = 0;
      if (range === 7) { C = 93; B = x ? 278 : 0; }
      else if (range === 12) { C = 26; B = x * 130; }
      else if (range === 13) { C = 22; B = (x << 6) | x; }
      else if (range === 18) { C = 6; B = x << 5; }
      else if (range === 19) { C = 3; B = (x << 4) | 2; }
      let T = (tq * C + B) ^ A;
      lut[v] = ((A & 0x80) | (T >>> 2)) & 0xff;
    }
    return lut;
  };
  for (const r of [7, 8, 11, 12, 13, 18, 19, 20]) unquant[r] = makeUnquant(r);

  // Compute anchor indices: texel 0 anchors its own subset, and the first texel of each other subset anchors that subset.
  const anchor2 = new Uint8Array(UASTC_PAT2.length);
  for (let p = 0; p < UASTC_PAT2.length; p++) {
    const s0 = UASTC_PAT2[p] & 1;
    for (let i = 1; i < 16; i++) if (((UASTC_PAT2[p] >>> i) & 1) !== s0) { anchor2[p] = i; break; }
  }
  const anchor7 = new Uint8Array(UASTC_PAT7.length);
  for (let p = 0; p < UASTC_PAT7.length; p++) {
    const s0 = UASTC_PAT7[p] & 1;
    for (let i = 1; i < 16; i++) if (((UASTC_PAT7[p] >>> i) & 1) !== s0) { anchor7[p] = i; break; }
  }
  const anchor3a = new Uint8Array(UASTC_PAT3.length);
  const anchor3b = new Uint8Array(UASTC_PAT3.length);
  for (let p = 0; p < UASTC_PAT3.length; p++) {
    const s0 = UASTC_PAT3[p] & 3;
    let seen = 1 << s0;
    let foundA = 0;
    for (let i = 1; i < 16; i++) {
      const s = (UASTC_PAT3[p] >>> (i * 2)) & 3;
      if (!(seen & (1 << s))) {
        seen |= 1 << s;
        if (!foundA) { anchor3a[p] = i; foundA = 1; }
        else { anchor3b[p] = i; break; }
      }
    }
  }
  uastcTables = { modeLut, trits5, quints3, unquant, anchor2, anchor7, anchor3a, anchor3b };
  return uastcTables;
}

function readBlockBits(blk, blkOff, bitPos, count) {
  let val = 0;
  let shift = 0;
  let rem = count;
  let bp = bitPos;
  while (rem > 0) {
    const byteIdx = blkOff + (bp >>> 3);
    const bitInByte = bp & 7;
    const take = Math.min(rem, 8 - bitInByte);
    val |= ((blk[byteIdx] >>> bitInByte) & ((1 << take) - 1)) << shift;
    bp += take;
    shift += take;
    rem -= take;
  }
  return val >>> 0;
}

function decodeBiseEndpoints(blk, blkOff, bitPos, count, range, out, tables) {
  const lut = tables.unquant[range];
  if (range === 8 || range === 11 || range === 20) {
    const bits = range === 8 ? 4 : range === 11 ? 5 : 8;
    for (let i = 0; i < count; i++) {
      out[i] = lut[readBlockBits(blk, blkOff, bitPos, bits)];
      bitPos += bits;
    }
    return;
  }
  const tq = new Uint8Array(count);
  if (range === 7 || range === 13 || range === 19) {
    const bits = range === 7 ? 2 : range === 13 ? 4 : 6;
    const chunkBits = [0, 2, 4, 5, 7, 8];
    let idx = 0;
    while (idx < count) {
      const n = Math.min(5, count - idx);
      const nb = chunkBits[n];
      const T = readBlockBits(blk, blkOff, bitPos, nb);
      bitPos += nb;
      const to = T * 5;
      for (let k = 0; k < n; k++) tq[idx++] = tables.trits5[to + k];
    }
    for (let i = 0; i < count; i++) {
      const b = readBlockBits(blk, blkOff, bitPos, bits);
      bitPos += bits;
      out[i] = lut[(tq[i] << bits) | b];
    }
    return;
  }
  // range 12 (3b + quint) or 18 (5b + quint)
  const bits = range === 12 ? 3 : 5;
  const chunkBits = [0, 3, 5, 7];
  let idx = 0;
  while (idx < count) {
    const n = Math.min(3, count - idx);
    const nb = chunkBits[n];
    const Q = readBlockBits(blk, blkOff, bitPos, nb);
    bitPos += nb;
    const qo = Q * 3;
    for (let k = 0; k < n; k++) tq[idx++] = tables.quints3[qo + k];
  }
  for (let i = 0; i < count; i++) {
    const b = readBlockBits(blk, blkOff, bitPos, bits);
    bitPos += bits;
    out[i] = lut[(tq[i] << bits) | b];
  }
}

function decodeUASTCBlock(blk, blkOff, out, width, height, bx, by, tables) {
  const mode = tables.modeLut[blk[blkOff] & 63];
  const spec = UASTC_MODE_SPECS[mode];
  if (!spec) {
    // Illegal block: fill solid magenta per Khronos spec
    for (let py = 0; py < 4; py++) {
      const y = (by << 2) + py; if (y >= height) break;
      for (let px = 0; px < 4; px++) {
        const x = (bx << 2) + px; if (x >= width) break;
        const d = (y * width + x) << 2;
        out[d] = 255; out[d + 1] = 0; out[d + 2] = 255; out[d + 3] = 255;
      }
    }
    return;
  }

  // Mode 8: void-extent solid RGBA8 directly at bits 5..36
  if (mode === 8) {
    const r = readBlockBits(blk, blkOff, 5, 8);
    const g = readBlockBits(blk, blkOff, 13, 8);
    const b = readBlockBits(blk, blkOff, 21, 8);
    const a = readBlockBits(blk, blkOff, 29, 8);
    for (let py = 0; py < 4; py++) {
      const y = (by << 2) + py; if (y >= height) break;
      for (let px = 0; px < 4; px++) {
        const x = (bx << 2) + px; if (x >= width) break;
        const d = (y * width + x) << 2;
        out[d] = r; out[d + 1] = g; out[d + 2] = b; out[d + 3] = a;
      }
    }
    return;
  }

  const [, , subsets, planes, comps, epRange, wtBits, patOrComp2Bit, patBits, epBit, wtBit] = spec;
  let pat = 0;
  let comp2 = comps === 2 ? 3 : 0; // Mode 17 LA dual-plane: plane 1 is alpha (channel 3)
  if (subsets > 1) {
    pat = readBlockBits(blk, blkOff, patOrComp2Bit, patBits);
    const maxPat = subsets === 3 ? UASTC_PAT3.length : (mode === 7 ? UASTC_PAT7.length : UASTC_PAT2.length);
    if (pat >= maxPat) pat = 0;
  } else if (planes === 2 && patOrComp2Bit >= 0) {
    comp2 = readBlockBits(blk, blkOff, patOrComp2Bit, patBits);
  }

  const totalEpVals = subsets * comps * 2;
  const eps = new Uint8Array(24);
  decodeBiseEndpoints(blk, blkOff, epBit, totalEpVals, epRange, eps, tables);

  // Decode endpoints into RGBA pairs per subset (UASTC direct endpoints, no blue contraction)
  const e0 = new Uint8Array(12);
  const e1 = new Uint8Array(12);
  for (let s = 0; s < subsets; s++) {
    const eo = s * comps * 2;
    const d = s * 4;
    if (comps === 2) {
      const l0 = eps[eo], l1 = eps[eo + 1], a0 = eps[eo + 2], a1 = eps[eo + 3];
      e0[d] = e0[d + 1] = e0[d + 2] = l0; e0[d + 3] = a0;
      e1[d] = e1[d + 1] = e1[d + 2] = l1; e1[d + 3] = a1;
    } else {
      e0[d] = eps[eo]; e0[d + 1] = eps[eo + 2]; e0[d + 2] = eps[eo + 4]; e0[d + 3] = comps === 4 ? eps[eo + 6] : 255;
      e1[d] = eps[eo + 1]; e1[d + 1] = eps[eo + 3]; e1[d + 2] = eps[eo + 5]; e1[d + 3] = comps === 4 ? eps[eo + 7] : 255;
    }
  }

  // Determine subset & anchor mask per texel
  const wtLut = UASTC_WEIGHT_TABLES[wtBits];
  let anchorMask = 1; // texel 0 is always subset 0 anchor
  let patMask = 0;
  if (subsets === 2) {
    patMask = mode === 7 ? UASTC_PAT7[pat] : UASTC_PAT2[pat];
    anchorMask |= 1 << (mode === 7 ? tables.anchor7[pat] : tables.anchor2[pat]);
  } else if (subsets === 3) {
    patMask = UASTC_PAT3[pat];
    anchorMask |= (1 << tables.anchor3a[pat]) | (1 << tables.anchor3b[pat]);
  }

  let wp = wtBit;
  for (let i = 0; i < 16; i++) {
    const isAnchor = (anchorMask >>> i) & 1;
    const nb = wtBits - isAnchor;
    const w0 = wtLut[nb > 0 ? readBlockBits(blk, blkOff, wp, nb) : 0];
    wp += nb;
    let w1 = w0;
    if (planes === 2) {
      w1 = wtLut[nb > 0 ? readBlockBits(blk, blkOff, wp, nb) : 0];
      wp += nb;
    }

    const px = i & 3;
    const py = i >>> 2;
    const x = (bx << 2) + px;
    const y = (by << 2) + py;
    if (x >= width || y >= height) continue;

    const sub = subsets === 1 ? 0 : (subsets === 2 ? ((patMask >>> i) & 1) : ((patMask >>> (i * 2)) & 3));
    const sd = sub * 4;
    const dst = (y * width + x) << 2;
    for (let c = 0; c < 4; c++) {
      const w = (planes === 2 && c === comp2) ? w1 : w0;
      const c0 = (e0[sd + c] << 8) | e0[sd + c];
      const c1 = (e1[sd + c] << 8) | e1[sd + c];
      out[dst + c] = ((c0 * (64 - w) + c1 * w + 32) >>> 6) >>> 8;
    }
  }
}

/** Decode raw 16-byte/block UASTC 4x4 mip data into RGBA8. */
export function decodeUASTC(data, width, height, spend = null) {
  const bxCount = Math.max(1, (width + 3) >>> 2);
  const byCount = Math.max(1, (height + 3) >>> 2);
  const needed = bxCount * byCount * 16;
  if (data.byteLength < needed) {
    throw new Error(`Invalid KTX2 UASTC: ${width}x${height} needs ${needed} bytes, got ${data.byteLength}`);
  }
  spend?.(width * height * 4, `KTX2 UASTC ${width}x${height} RGBA`);
  const tables = getUastcTables();
  const out = new Uint8Array(width * height * 4);
  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      decodeUASTCBlock(data, (by * bxCount + bx) * 16, out, width, height, bx, by, tables);
    }
  }
  return out;
}

// ============================================================================
// 3. BasisLZ & ETC1S Decoder (KTX2 Supercompression Scheme 1 + raw ETC1S)
// ============================================================================

const ETC1_MOD_TABLE = [
  [2, 8], [5, 17], [9, 29], [13, 42], [18, 60], [24, 80], [33, 106], [47, 183],
];

const BASIS_HUFF_CODE_ORDER = [
  17, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16,
];

function clampU8(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function expandETC1SBlock(r5, g5, b5, inten, selBits, out, width, height, bx, by, alphaOnly) {
  const r8 = (r5 << 3) | (r5 >>> 2);
  const g8 = (g5 << 3) | (g5 >>> 2);
  const b8 = (b5 << 3) | (b5 >>> 2);
  const mod = ETC1_MOD_TABLE[inten & 7];
  // Basis selector mapping (0..3 -> -hi, -lo, +lo, +hi)
  const deltas = [-mod[1], -mod[0], mod[0], mod[1]];
  for (let py = 0; py < 4; py++) {
    const y = (by << 2) + py;
    if (y >= height) break;
    for (let px = 0; px < 4; px++) {
      const x = (bx << 2) + px;
      if (x >= width) break;
      const sel = (selBits >>> (((py << 2) + px) << 1)) & 3;
      const delta = deltas[sel];
      const dst = (y * width + x) << 2;
      if (alphaOnly) {
        out[dst + 3] = clampU8(g8 + delta);
      } else {
        out[dst] = clampU8(r8 + delta);
        out[dst + 1] = clampU8(g8 + delta);
        out[dst + 2] = clampU8(b8 + delta);
        out[dst + 3] = 255;
      }
    }
  }
}

/** Decode raw 8-byte (RGB) or 16-byte (RGB+Alpha) ETC1S 4x4 blocks to RGBA8. */
export function decodeETC1SBlocks(data, width, height, hasAlpha = false, spend = null) {
  const bxCount = Math.max(1, (width + 3) >>> 2);
  const byCount = Math.max(1, (height + 3) >>> 2);
  const blkSize = hasAlpha ? 16 : 8;
  const needed = bxCount * byCount * blkSize;
  if (data.byteLength < needed) {
    throw new Error(`Invalid KTX2 ETC1S: ${width}x${height} needs ${needed} bytes, got ${data.byteLength}`);
  }
  spend?.(width * height * 4, `KTX2 ETC1S ${width}x${height} RGBA`);
  const out = new Uint8Array(width * height * 4);
  const decodeOne = (off, bx, by, alphaOnly) => {
    const r5 = (data[off] >>> 3) & 31;
    const g5 = (data[off + 1] >>> 3) & 31;
    const b5 = (data[off + 2] >>> 3) & 31;
    const inten = (data[off + 3] >>> 5) & 7;
    const msb = (data[off + 4] << 8) | data[off + 5];
    const lsb = (data[off + 6] << 8) | data[off + 7];
    // Convert ETC1 column-major (msb,lsb) bits into Basis row-major 2-bit selectors (0=-hi,1=-lo,2=+lo,3=+hi)
    // ETC1: msb=1,lsb=1 -> -hi (0); msb=1,lsb=0 -> -lo (1); msb=0,lsb=0 -> +lo (2); msb=0,lsb=1 -> +hi (3)
    const mapEtcToBasis = [2, 3, 1, 0];
    let selBits = 0;
    for (let py = 0; py < 4; py++) {
      for (let px = 0; px < 4; px++) {
        const bitIdx = px * 4 + py;
        const etcCode = (((msb >>> bitIdx) & 1) << 1) | ((lsb >>> bitIdx) & 1);
        selBits |= mapEtcToBasis[etcCode] << (((py << 2) + px) << 1);
      }
    }
    expandETC1SBlock(r5, g5, b5, inten, selBits >>> 0, out, width, height, bx, by, alphaOnly);
  };
  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const off = (by * bxCount + bx) * blkSize;
      decodeOne(off, bx, by, false);
      if (hasAlpha) decodeOne(off + 8, bx, by, true);
    }
  }
  return out;
}

function createLsbBitReader(bytes, start = 0, end = bytes.byteLength, strictEof = false) {
  let bytePos = start;
  let bitBuf = 0;
  let bitCount = 0;
  const totalBits = Math.max(0, end - start) * 8;
  let bitsRead = 0;
  const fill = () => {
    while (bitCount <= 24 && bytePos < end) {
      bitBuf = (bitBuf | (bytes[bytePos++] << bitCount)) >>> 0;
      bitCount += 8;
    }
  };
  const read = (n) => {
    if (n === 0) return 0;
    if (n > 24) {
      const lo = read(16);
      const hi = read(n - 16);
      return (lo | (hi << 16)) >>> 0;
    }
    bitsRead += n;
    if (strictEof && bitsRead > totalBits) throw new Error('Invalid KTX2 BasisLZ: truncated slice bitstream');
    if (bitCount < n) fill();
    const v = bitBuf & ((1 << n) - 1);
    bitBuf >>>= n;
    bitCount = Math.max(0, bitCount - n);
    return v >>> 0;
  };
  const peek = (n) => {
    if (bitCount < n) fill();
    return (bitBuf & ((1 << n) - 1)) >>> 0;
  };
  const skip = (n) => {
    bitsRead += n;
    if (strictEof && bitsRead > totalBits) throw new Error('Invalid KTX2 BasisLZ: truncated slice bitstream');
    bitBuf >>>= n;
    bitCount = Math.max(0, bitCount - n);
  };
  return { read, peek, skip };
}

function buildBasisHuffTable(codeLens, numSyms) {
  const maxBits = 16;
  const blCount = new Uint16Array(maxBits + 1);
  let maxLen = 0;
  let minLen = 99;
  for (let i = 0; i < numSyms; i++) {
    const l = codeLens[i];
    if (l > 0) {
      blCount[l]++;
      if (l > maxLen) maxLen = l;
      if (l < minLen) minLen = l;
    }
  }
  if (minLen === 99) minLen = 0;
  const nextCode = new Uint32Array(maxBits + 1);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const fastBits = Math.min(10, Math.max(1, maxLen));
  const fastSize = 1 << fastBits;
  const fastSym = new Int32Array(fastSize).fill(-1);
  const fastLen = new Uint8Array(fastSize);
  const slowCodes = [];
  const reverseBits = (v, n) => {
    let r = 0;
    for (let i = 0; i < n; i++) r = (r << 1) | ((v >>> i) & 1);
    return r;
  };
  for (let s = 0; s < numSyms; s++) {
    const len = codeLens[s];
    if (len === 0) continue;
    const rev = reverseBits(nextCode[len]++, len);
    if (len <= fastBits) {
      const step = 1 << len;
      for (let i = rev; i < fastSize; i += step) {
        fastSym[i] = s;
        fastLen[i] = len;
      }
    } else {
      slowCodes.push([rev, len, s]);
    }
  }
  const decode = (br) => {
    const p = br.peek(fastBits);
    const sym = fastSym[p];
    if (sym >= 0) {
      br.skip(fastLen[p]);
      return sym;
    }
    const p16 = br.peek(16);
    for (let i = 0; i < slowCodes.length; i++) {
      const [rev, len, s] = slowCodes[i];
      if ((p16 & ((1 << len) - 1)) === rev) {
        br.skip(len);
        return s;
      }
    }
    throw new Error('BasisLZ: invalid Huffman code');
  };
  return { decode, numSyms, minLen, hasSym: (s) => s >= 0 && s < numSyms && codeLens[s] > 0 };
}

function readBasisHuffTable(br) {
  const totalSyms = br.read(14);
  if (totalSyms === 0) return null;
  const totalCodeSizes = br.read(5);
  if (totalCodeSizes === 0) return null;
  if (totalCodeSizes > 21) throw new Error(`BasisLZ: invalid Huffman code-size count ${totalCodeSizes}`);
  const preLens = new Uint8Array(21);
  for (let i = 0; i < totalCodeSizes; i++) preLens[BASIS_HUFF_CODE_ORDER[i]] = br.read(3);
  const preTable = buildBasisHuffTable(preLens, 21);

  const symLens = new Uint8Array(totalSyms);
  let cur = 0;
  let prevLen = 0;
  while (cur < totalSyms) {
    const c = preTable.decode(br);
    if (c <= 16) {
      symLens[cur++] = c;
      if (c > 0) prevLen = c;
    } else if (c === 17) {
      cur += 3 + br.read(3);
    } else if (c === 18) {
      cur += 11 + br.read(7);
    } else if (c === 19) {
      const rep = 3 + br.read(2);
      for (let k = 0; k < rep && cur < totalSyms; k++) symLens[cur++] = prevLen;
    } else if (c === 20) {
      const rep = 7 + br.read(7);
      for (let k = 0; k < rep && cur < totalSyms; k++) symLens[cur++] = prevLen;
    }
  }
  return buildBasisHuffTable(symLens, totalSyms);
}

function decodeBasisVlc(br, chunkBits) {
  const chunkSize = 1 << chunkBits;
  const chunkMask = chunkSize - 1;
  let v = 0;
  let ofs = 0;
  for (;;) {
    const s = br.read(chunkBits + 1);
    v |= (s & chunkMask) << ofs;
    ofs += chunkBits;
    if ((s & chunkSize) === 0 || ofs >= 32) break;
  }
  return v >>> 0;
}

function decodeBasisLZEndpoints(epBytes, count) {
  const br = createLsbBitReader(epBytes);
  const color5Model0 = readBasisHuffTable(br);
  const color5Model1 = readBasisHuffTable(br);
  const color5Model2 = readBasisHuffTable(br);
  const intenModel = readBasisHuffTable(br);
  const isGrayscale = br.read(1);
  const endpoints = new Uint32Array(count); // packed (r5 | g5<<5 | b5<<10 | inten<<15)
  let prevR = 16, prevG = 16, prevB = 16, prevI = 0;
  const stepColor = (prev) => {
    const model = prev <= 9 ? color5Model0 : prev <= 21 ? color5Model1 : color5Model2;
    const d = model ? model.decode(br) : 0;
    return (prev + d) & 31;
  };
  for (let i = 0; i < count; i++) {
    const dI = intenModel ? intenModel.decode(br) : 0;
    prevI = (prevI + dI) & 7;
    prevR = stepColor(prevR);
    if (isGrayscale) {
      prevG = prevB = prevR;
    } else {
      prevG = stepColor(prevG);
      prevB = stepColor(prevB);
    }
    endpoints[i] = prevR | (prevG << 5) | (prevB << 10) | (prevI << 15);
  }
  return endpoints;
}

function decodeBasisLZSelectors(selBytes, count) {
  const br = createLsbBitReader(selBytes);
  const globalMode = br.read(1);
  const selectors = new Uint32Array(count);
  if (globalMode) {
    throw new Error('BasisLZ: global selector codebook mode is not supported');
  }
  const hybrid = br.read(1);
  const raw = br.read(1);
  if (raw) {
    for (let i = 0; i < count; i++) selectors[i] = br.read(32);
    return selectors;
  }
  const deltaModel = readBasisHuffTable(br);
  const cur = new Uint8Array(4);
  for (let i = 0; i < count; i++) {
    const usesGlobal = hybrid ? br.read(1) : 0;
    if (usesGlobal) {
      throw new Error('BasisLZ: hybrid global selector codebook is not supported');
    }
    if (i === 0) {
      for (let b = 0; b < 4; b++) cur[b] = br.read(8);
    } else {
      for (let b = 0; b < 4; b++) {
        const d = deltaModel ? deltaModel.decode(br) : 0;
        cur[b] ^= d;
      }
    }
    selectors[i] = (cur[0] | (cur[1] << 8) | (cur[2] << 16) | (cur[3] << 24)) >>> 0;
  }
  return selectors;
}

function decodeBasisLZSlice(sliceBytes, width, height, endpoints, selectors, tables, out, alphaOnly) {
  const bxCount = Math.max(1, (width + 3) >>> 2);
  const byCount = Math.max(1, (height + 3) >>> 2);
  const br = createLsbBitReader(sliceBytes, 0, sliceBytes.byteLength, true);
  const { epPredModel, deltaEpModel, selModel, selHistRleModel, histSize } = tables;
  const numEndpoints = endpoints.length;
  const numSelectors = selectors.length;
  const rleSymIdx = numSelectors + histSize;

  const epGrid = new Int32Array(bxCount * byCount);
  const predRow = new Uint16Array((bxCount + 1) >>> 1);
  // BasisLZ approx_move_to_front history buffer
  const histBuf = new Int32Array(histSize);
  let histRover = histSize >>> 1;
  let prevEp = 0;
  let prevPredSym = 0;
  let predRepeatCount = 0;
  let selRleCount = 0;

  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const gx = bx >>> 1;
      if ((bx & 1) === 0 && (by & 1) === 0) {
        let pSym;
        if (predRepeatCount > 0) {
          pSym = prevPredSym;
          predRepeatCount--;
        } else {
          pSym = epPredModel ? epPredModel.decode(br) : 0xff;
          if (pSym === 256) {
            predRepeatCount = decodeBasisVlc(br, 4) + 3 - 1;
            pSym = prevPredSym;
          } else {
            prevPredSym = pSym;
          }
        }
        predRow[gx] = pSym;
      }
      const subIdx = ((by & 1) << 1) | (bx & 1);
      const pCode = (predRow[gx] >>> (subIdx * 2)) & 3;

      let epIdx;
      const gIdx = by * bxCount + bx;
      if (pCode === 0 && bx > 0) epIdx = epGrid[gIdx - 1];
      else if (pCode === 1 && by > 0) epIdx = epGrid[gIdx - bxCount];
      else if (pCode === 2 && bx > 0 && by > 0) epIdx = epGrid[gIdx - bxCount - 1];
      else {
        const dEp = deltaEpModel ? deltaEpModel.decode(br) : 0;
        epIdx = (prevEp + dEp) % numEndpoints;
      }
      epGrid[gIdx] = epIdx;
      prevEp = epIdx;

      let selIdx;
      if (selRleCount > 0) {
        selIdx = histBuf[0];
        selRleCount--;
      } else {
        const sSym = selModel ? selModel.decode(br) : 0;
        if (sSym < numSelectors) {
          selIdx = sSym;
          if (histSize > 0) {
            histBuf[histRover++] = selIdx;
            if (histRover === histSize) histRover = histSize >>> 1;
          }
        } else if (sSym === rleSymIdx) {
          const runSym = selHistRleModel ? selHistRleModel.decode(br) : 0;
          selRleCount = (runSym === 63 ? decodeBasisVlc(br, 7) : runSym) + 3;
          selIdx = histBuf[0];
          selRleCount--;
        } else {
          const hIdx = sSym - numSelectors;
          selIdx = histBuf[hIdx];
          if (hIdx > 0) {
            const half = hIdx >>> 1;
            const tmp = histBuf[half];
            histBuf[half] = selIdx;
            histBuf[hIdx] = tmp;
          }
        }
      }

      const ep = endpoints[epIdx] ?? 0;
      const sel = selectors[selIdx] ?? 0;
      expandETC1SBlock(
        ep & 31, (ep >>> 5) & 31, (ep >>> 10) & 31, (ep >>> 15) & 7,
        sel, out, width, height, bx, by, alphaOnly,
      );
    }
  }
}

function minBasisLZSliceBytes(numBlocks, superBlocks, tables, selectorCount) {
  let minBits = 0;
  const { epPredModel, selModel, selHistRleModel, histSize } = tables;
  const rleSymIdx = selectorCount + histSize;
  if (epPredModel && epPredModel.minLen > 0) {
    if (!epPredModel.hasSym(256)) {
      minBits += superBlocks * epPredModel.minLen;
    } else {
      minBits += epPredModel.minLen + (superBlocks > 1 ? Math.ceil(Math.log2(superBlocks) / 4) * 5 : 0);
    }
  }
  if (selModel && selModel.minLen > 0) {
    if (!selModel.hasSym(rleSymIdx)) {
      minBits += numBlocks * selModel.minLen;
    } else {
      const rleMin = selHistRleModel?.minLen || 0;
      const vlcBits = numBlocks > 65 ? Math.ceil(Math.log2(numBlocks) / 7) * 8 : 0;
      minBits += selModel.minLen + (numBlocks > 1 ? rleMin + vlcBits : 0);
    }
  }
  return Math.max(1, Math.ceil(minBits / 8));
}

function decodeBasisLZ(parsed, rawBytes, spend = null) {
  const { sgdByteOffset, sgdByteLength, width, height, mipLevels } = parsed;
  if (!sgdByteOffset || sgdByteLength < 40 || sgdByteOffset + sgdByteLength > rawBytes.byteLength) {
    throw new Error('Invalid KTX2 BasisLZ: missing or truncated supercompressionGlobalData');
  }
  const sgd = rawBytes.subarray(sgdByteOffset, sgdByteOffset + sgdByteLength);
  const dv = new DataView(sgd.buffer, sgd.byteOffset, sgd.byteLength);

  const endpointCount = dv.getUint16(0, true);
  const selectorCount = dv.getUint16(2, true);
  if (endpointCount === 0 || selectorCount === 0) {
    throw new Error(`Invalid KTX2 BasisLZ: empty codebook (endpoints=${endpointCount}, selectors=${selectorCount})`);
  }
  const endpointsByteLength = dv.getUint32(4, true);
  const selectorsByteLength = dv.getUint32(8, true);
  const tablesByteLength = dv.getUint32(12, true);
  const extendedByteLength = dv.getUint32(16, true);

  const layers = Math.max(1, parsed.layerCount || 1);
  const faces = Math.max(1, parsed.faceCount || 1);
  let totalImages = 0;
  for (let l = 0; l < parsed.levelCount; l++) {
    totalImages += layers * faces * Math.max(1, (parsed.pixelDepth || 1) >>> l);
  }
  const descEnd = 20 + totalImages * 20;
  if (descEnd + endpointsByteLength + selectorsByteLength + tablesByteLength + extendedByteLength > sgd.byteLength) {
    throw new Error('Invalid KTX2 BasisLZ: SGD payload exceeds sgdByteLength');
  }

  // Mip 0 image descriptor is at index 0 (offset 20)
  const rgbOff = dv.getUint32(24, true);
  const rgbLen = dv.getUint32(28, true);
  const alphaOff = dv.getUint32(32, true);
  const alphaLen = dv.getUint32(36, true);

  const levelData = mipLevels[0].data;
  if (rgbLen === 0 || rgbOff + rgbLen > levelData.byteLength) {
    throw new Error(`Invalid KTX2 BasisLZ: RGB slice empty or out of bounds (${rgbLen} B)`);
  }
  if (alphaLen > 0 && alphaOff + alphaLen > levelData.byteLength) {
    throw new Error('Invalid KTX2 BasisLZ: alpha slice out of bounds');
  }

  const epStart = descEnd;
  const selStart = epStart + endpointsByteLength;
  const tabStart = selStart + selectorsByteLength;

  const endpoints = decodeBasisLZEndpoints(sgd.subarray(epStart, selStart), endpointCount);
  const selectors = decodeBasisLZSelectors(sgd.subarray(selStart, tabStart), selectorCount);
  const tbr = createLsbBitReader(sgd, tabStart, tabStart + tablesByteLength);
  const tables = {
    epPredModel: readBasisHuffTable(tbr),
    deltaEpModel: readBasisHuffTable(tbr),
    selModel: readBasisHuffTable(tbr),
    selHistRleModel: readBasisHuffTable(tbr),
    histSize: tbr.read(13),
  };

  const bxCount = Math.max(1, (width + 3) >>> 2);
  const byCount = Math.max(1, (height + 3) >>> 2);
  const numBlocks = bxCount * byCount;
  const superBlocks = ((bxCount + 1) >>> 1) * ((byCount + 1) >>> 1);
  const minSliceBytes = minBasisLZSliceBytes(numBlocks, superBlocks, tables, selectorCount);
  if (rgbLen < minSliceBytes) {
    throw new Error(`Invalid KTX2 BasisLZ: RGB slice (${rgbLen} B) is too small for ${width}x${height} (${numBlocks} blocks, need >= ${minSliceBytes} B)`);
  }
  if (alphaLen > 0 && alphaLen < minSliceBytes) {
    throw new Error(`Invalid KTX2 BasisLZ: alpha slice (${alphaLen} B) is too small for ${width}x${height} (${numBlocks} blocks, need >= ${minSliceBytes} B)`);
  }

  spend?.(width * height * 4 + numBlocks * 4, `KTX2 BasisLZ ${width}x${height} RGBA`);
  const out = new Uint8Array(width * height * 4);
  decodeBasisLZSlice(levelData.subarray(rgbOff, rgbOff + rgbLen), width, height, endpoints, selectors, tables, out, false);
  if (alphaLen > 0) {
    decodeBasisLZSlice(levelData.subarray(alphaOff, alphaOff + alphaLen), width, height, endpoints, selectors, tables, out, true);
  }
  return out;
}

/**
 * Decode a Basis Universal KTX2 texture (UASTC or ETC1S/BasisLZ) into RGBA8 pixels.
 *
 * @param {object} parsed - Result from `parseKTX2Sync` (with Zlib/Zstd already inflated on `mipLevels`)
 * @param {Uint8Array} rawBytes - Complete KTX2 file bytes
 * @param {object} [opts={}] - Optional `{ spend }` budget callback
 */
export function decodeBasisKTX2(parsed, rawBytes, opts = {}) {
  const spend = typeof opts?.spend === 'function' ? opts.spend : null;
  const gpuFormat = parsed.srgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
  if (parsed.basisFormat === 'uastc') {
    const rgba = decodeUASTC(parsed.mipLevels[0].data, parsed.width, parsed.height, spend);
    return { rgba, gpuFormat, compressed: false };
  }
  if (parsed.basisFormat === 'etc1s') {
    const hasAlpha = (parsed.dfd?.samples?.length ?? 0) >= 2;
    const rgba = parsed.supercompressionScheme === 1
      ? decodeBasisLZ(parsed, rawBytes, spend)
      : decodeETC1SBlocks(parsed.mipLevels[0].data, parsed.width, parsed.height, hasAlpha, spend);
    return { rgba, gpuFormat, compressed: false };
  }
  return null;
}
