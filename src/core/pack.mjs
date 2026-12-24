// Binary layouts shared with the GPU: vertices, instances and 32-byte scatter records.
import { linearToSrgb, parseColorLinear, readColor } from './color.mjs';
import { ANYTHING, numberFrom, readOptions, TRIPLE, warnOnce } from './names.mjs';

const Q10_SCALE = 1023 * Math.SQRT1_2; // maps [-1/sqrt(2), +1/sqrt(2)] -> [-511.5, +511.5]
const Q10_INV = Math.SQRT2 / 1023;

/**
 * Pack a unit quaternion `[x, y, z, w]` into 32 bits (smallest-three 10-10-10-2 format).
 * Bits [31:30] store the index of the largest-magnitude component (reconstructed >= 0);
 * bits [29:20], [19:10], [9:0] store the remaining three components quantized over `[-1/sqrt(2), +1/sqrt(2)]`.
 */
export function packQuat1010102(q, off = 0) {
  let x = q[off] ?? 0, y = q[off + 1] ?? 0, z = q[off + 2] ?? 0, w = q[off + 3] ?? 1;
  const len = Math.hypot(x, y, z, w);
  if (len > 1e-12) { const inv = 1 / len; x *= inv; y *= inv; z *= inv; w *= inv; } else { x = 0; y = 0; z = 0; w = 1; }
  const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z), aw = Math.abs(w);
  let idx = 3, maxAbs = aw, sign = w < 0 ? -1 : 1;
  if (ax > maxAbs) { idx = 0; maxAbs = ax; sign = x < 0 ? -1 : 1; }
  if (ay > maxAbs) { idx = 1; maxAbs = ay; sign = y < 0 ? -1 : 1; }
  if (az > maxAbs) { idx = 2; sign = z < 0 ? -1 : 1; }
  x *= sign; y *= sign; z *= sign; w *= sign;
  let a, b, c;
  if (idx === 0) { a = y; b = z; c = w; }
  else if (idx === 1) { a = x; b = z; c = w; }
  else if (idx === 2) { a = x; b = y; c = w; }
  else { a = x; b = y; c = z; }
  const qa = Math.min(1023, Math.max(0, Math.round(a * Q10_SCALE + 511.5)));
  const qb = Math.min(1023, Math.max(0, Math.round(b * Q10_SCALE + 511.5)));
  const qc = Math.min(1023, Math.max(0, Math.round(c * Q10_SCALE + 511.5)));
  return ((idx << 30) | (qc << 20) | (qb << 10) | qa) >>> 0;
}

/** Unpack a 32-bit smallest-three 10-10-10-2 quaternion into `out[outOff .. outOff+3]` and return `out`. */
export function unpackQuat1010102(packed, out = [0, 0, 0, 1], outOff = 0) {
  const idx = (packed >>> 30) & 3;
  const a = (packed & 1023) * Q10_INV - Math.SQRT1_2;
  const b = ((packed >>> 10) & 1023) * Q10_INV - Math.SQRT1_2;
  const c = ((packed >>> 20) & 1023) * Q10_INV - Math.SQRT1_2;
  const rem = Math.sqrt(Math.max(0, 1 - (a * a + b * b + c * c)));
  if (idx === 0) { out[outOff] = rem; out[outOff + 1] = a; out[outOff + 2] = b; out[outOff + 3] = c; }
  else if (idx === 1) { out[outOff] = a; out[outOff + 1] = rem; out[outOff + 2] = b; out[outOff + 3] = c; }
  else if (idx === 2) { out[outOff] = a; out[outOff + 1] = b; out[outOff + 2] = rem; out[outOff + 3] = c; }
  else { out[outOff] = a; out[outOff + 1] = b; out[outOff + 2] = c; out[outOff + 3] = rem; }
  return out;
}

export const VERTEX_STRIDE_FLOATS = 12; // pos(3) + normal(3) + uv(2) + attr(4: curvature, cavityAO, wind, thickness)
export const VERTEX_STRIDE_BYTES = 48;
export const RENDER_INSTANCE_BYTES = 64; // 3x4 affine rows (48 B) + meshSliceId + materialId + flagsLod + stablePickId
export const COMPACT_SCATTER_BYTES = 32; // pos.xyz + scale (16 B) + quat_snorm16[4] (8 B) + archMat (4 B) + seedBend (4 B)

// --- CompactScatterRecord (32 B) packer ---
const SCATTER_SNORM16 = 32767;
const SCATTER_BEND_MAX = 32767;

const qN = (v, m) => (v <= 0 || !Number.isFinite(v) ? 0 : v >= 1 ? m : Math.round(v * m));
const packRgb555 = (r, g, b) => ((0x8000 | (qN(r, 31) << 10) | (qN(g, 31) << 5) | qN(b, 31)) << 16) >>> 0;
const packBendHi = (b) => (qN(b, SCATTER_BEND_MAX) << 16) >>> 0;
const packBend8 = (b) => qN(b, 255);
const packSeed = (seed, fallback, maxSeed, intSeeds) => {
  if (seed === undefined || seed === null) return (fallback | 0) & maxSeed;
  if (!Number.isFinite(seed) || seed <= 0) return 0;
  if (seed < 1 || (!intSeeds && seed === 1)) return Math.round(seed * maxSeed);
  return (Math.round(seed) | 0) & maxSeed;
};
const HEX6 = /^\s*(?:#|0x)?[0-9a-f]{6}\s*$/i;
const HEX3 = /^\s*[0-9a-f]{3}\s*$/i;
/** The upper 16 bits of a tinted record, or 0 (no tint) for what is not a colour. `named` keeps the strings read so far, since a million records share a few. */
function packTint555(t, named) {
  if (typeof t !== 'number' && typeof t !== 'string') return packRgb555(t[0] ?? 1, t[1] ?? 1, t[2] ?? 1);
  const n = typeof t === 'number' ? t : HEX6.test(t) ? parseInt(t.trim().slice(-6), 16) : NaN;
  if (!Number.isNaN(n)) return packRgb555(((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255);
  let bits = named.get(t);
  if (bits === undefined) {
    const c = readColor(HEX3.test(t) ? `#${t.trim()}` : t);
    named.set(t, bits = c ? packRgb555(linearToSrgb(c[0]), linearToSrgb(c[1]), linearToSrgb(c[2])) : 0);
  }
  return bits;
}

const NUMBER = /* @__PURE__ */ numberFrom();
const FOUR = [(v) => v?.length >= 4 && [0, 1, 2, 3].every((i) => Number.isFinite(v[i])), 'four numbers'];
const RECORD = /* @__PURE__ */ (() => ({ pos: TRIPLE, scale: NUMBER, quat: FOUR, rot: TRIPLE, materialId: NUMBER, archetypeId: NUMBER, bend: NUMBER, seed: NUMBER, tint: ANYTHING }))();
const FLAT = /* @__PURE__ */ (() => Object.fromEntries(['count', 'positions', 'scales', 'quats', 'rotY', 'materialId', 'archetypeId', 'bends', 'seeds', 'tints'].map((k) => [k, ANYTHING])))();

/** Says once, for each place, that there is a number in packed records that is not one. */
function checkPacked(f32, where) {
  for (let i = 0; i < f32.length; i += 8) {
    if (Number.isFinite(f32[i] + f32[i + 1] + f32[i + 2] + f32[i + 3])) continue;
    warnOnce(`${where}: record ${i >> 3} has a position or scale that is not a number, so it is not drawn.`);
    return;
  }
}

export function packCompactScatter(records) {
  // ponytail: only the first record's settings are checked, since records are made by one piece of code; checking a million takes longer than packing them.
  if (records.length) readOptions(records[0], RECORD, 'packCompactScatter', { position: 'pos', rotation: 'rot', quaternion: 'quat' });
  const count = records.length;
  const buf = new ArrayBuffer(count * COMPACT_SCATTER_BYTES);
  const f32 = new Float32Array(buf);
  const i16 = new Int16Array(buf);
  const u32 = new Uint32Array(buf);
  const sin = Math.sin;
  const cos = Math.cos;
  const sqrt = Math.sqrt;

  let warnedMatWrap = false;
  const named = new Map();
  let badTint;
  let intSeeds = false;
  for (let i = 0; i < count; i++) { if (records[i]?.seed > 1) { intSeeds = true; break; } }
  let fOff = 0;
  let sOff = 8;
  for (let i = 0; i < count; i++) {
    const r = records[i] || {};
    const p = r.pos;
    f32[fOff] = p ? (p[0] ?? 0) : 0;
    f32[fOff + 1] = p ? (p[1] ?? 0) : 0;
    f32[fOff + 2] = p ? (p[2] ?? 0) : 0;
    const sc = r.scale;
    if (sc != null && !Number.isFinite(sc)) warnOnce(`packCompactScatter: scale of record ${i} is not one number; 1 is used.`);
    f32[fOff + 3] = Number.isFinite(sc) ? sc : 1;

    const q = r.quat;
    if (q !== undefined && q !== null) {
      const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
      const lenSq = qx * qx + qy * qy + qz * qz + qw * qw;
      if (lenSq > 1e-12) {
        const inv = SCATTER_SNORM16 / sqrt(lenSq);
        const sx = qx * inv;
        const sy = qy * inv;
        const sz = qz * inv;
        const sw = qw * inv;
        i16[sOff]     = sx > SCATTER_SNORM16 ? SCATTER_SNORM16 : sx < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sx | 0);
        i16[sOff + 1] = sy > SCATTER_SNORM16 ? SCATTER_SNORM16 : sy < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sy | 0);
        i16[sOff + 2] = sz > SCATTER_SNORM16 ? SCATTER_SNORM16 : sz < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sz | 0);
        i16[sOff + 3] = sw > SCATTER_SNORM16 ? SCATTER_SNORM16 : sw < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sw | 0);
      } else {
        i16[sOff] = 0;
        i16[sOff + 1] = 0;
        i16[sOff + 2] = 0;
        i16[sOff + 3] = SCATTER_SNORM16;
      }
    } else {
      const rot = r.rot;
      if (rot === undefined || rot === null) {
        i16[sOff] = 0;
        i16[sOff + 1] = 0;
        i16[sOff + 2] = 0;
        i16[sOff + 3] = SCATTER_SNORM16;
      } else {
        const rx = rot[0] || 0;
        const ry = rot[1] || 0;
        const rz = rot[2] || 0;
        if (rx === 0 && rz === 0) {
          // Fast Y-axis yaw path: 2 trig calls, zero allocation, exact unit length
          const hy = ry * 0.5;
          i16[sOff] = 0;
          i16[sOff + 1] = (sin(hy) * SCATTER_SNORM16) | 0;
          i16[sOff + 2] = 0;
          i16[sOff + 3] = (cos(hy) * SCATTER_SNORM16) | 0;
        } else {
          const hx = rx * 0.5, hy = ry * 0.5, hz = rz * 0.5;
          const cx = cos(hx), sx = sin(hx);
          const cy = cos(hy), sy = sin(hy);
          const cz = cos(hz), sz = sin(hz);
          const qx = (sx * cy * cz + cx * sy * sz) * SCATTER_SNORM16;
          const qy = (cx * sy * cz - sx * cy * sz) * SCATTER_SNORM16;
          const qz = (cx * cy * sz - sx * sy * cz) * SCATTER_SNORM16;
          const qw = (cx * cy * cz + sx * sy * sz) * SCATTER_SNORM16;
          i16[sOff]     = qx > SCATTER_SNORM16 ? SCATTER_SNORM16 : qx < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qx | 0);
          i16[sOff + 1] = qy > SCATTER_SNORM16 ? SCATTER_SNORM16 : qy < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qy | 0);
          i16[sOff + 2] = qz > SCATTER_SNORM16 ? SCATTER_SNORM16 : qz < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qz | 0);
          i16[sOff + 3] = qw > SCATTER_SNORM16 ? SCATTER_SNORM16 : qw < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qw | 0);
        }
      }
    }

    const matId = r.materialId;
    const archId = r.archetypeId;
    if (!warnedMatWrap && ((matId !== undefined && (matId < 0 || matId > 65535)) || (archId !== undefined && (archId < 0 || archId > 65535)))) {
      warnedMatWrap = true;
      console?.warn?.(`[Gelatin] packCompactScatter: materialId/archetypeId exceeds uint16 range (0..65535) and will wrap.`);
    }
    u32[fOff + 6] = (((matId !== undefined ? matId : 0) & 0xffff) << 16) | ((archId !== undefined ? archId : 0) & 0xffff);
    const bend = r.bend;
    const seed = r.seed;
    const tint = r.tint != null ? packTint555(r.tint, named) : 0;
    if (tint) {
      const b8 = bend === undefined || bend === null ? 0 : packBend8(bend);
      u32[fOff + 7] = (tint | (b8 << 8) | packSeed(seed, i, 255, intSeeds)) >>> 0;
    } else {
      badTint ??= r.tint;
      const hiShift = bend === undefined || bend === null ? (16384 << 16) : packBendHi(bend);
      u32[fOff + 7] = (hiShift | packSeed(seed, i, 65535, intSeeds)) >>> 0;
    }

    fOff += 8;
    sOff += 16;
  }
  parseColorLinear(badTint, null, 'packCompactScatter: tint'); // names the first one only: a million records can have a million different ones
  checkPacked(f32, 'packCompactScatter');
  return buf;
}

/** The records packCompactScatter() wrote, from its ArrayBuffer or a typed array over one. Unfinished bytes at the end are left out. */
export function unpackCompactScatter(records) {
  const [buffer, start] = ArrayBuffer.isView(records) ? [records.buffer, records.byteOffset] : [records, 0];
  const view = new DataView(buffer, start, records.byteLength);
  return Array.from({ length: Math.floor(records.byteLength / COMPACT_SCATTER_BYTES) }, (_, i) => {
    const at = i * COMPACT_SCATTER_BYTES, f32 = (n) => view.getFloat32(at + n * 4, true), u16 = (n) => view.getUint16(at + n * 2, true);
    const q = [8, 9, 10, 11].map((n) => view.getInt16(at + n * 2, true)), length = Math.hypot(...q) || 1;
    const w7 = view.getUint32(at + 28, true), hasTint = (w7 & 0x80000000) !== 0;
    return {
      pos: [f32(0), f32(1), f32(2)], scale: f32(3), quat: q.map((v) => v / length),
      archetypeId: u16(12), materialId: u16(13),
      seed: hasTint ? (w7 & 255) : (w7 & 65535),
      bend: hasTint ? (((w7 >>> 8) & 255) / 255) : (((w7 >>> 16) & 32767) / SCATTER_BEND_MAX),
      ...(hasTint ? { tint: [((w7 >>> 26) & 31) / 31, ((w7 >>> 21) & 31) / 31, ((w7 >>> 16) & 31) / 31] } : null),
    };
  });
}

// --- Zero-Object Typed-Array Fast Path for CompactScatterRecord (32 B) ---
export function packCompactScatterFlat(settings = {}) {
  readOptions(settings, FLAT, 'packCompactScatterFlat');
  const { count, positions, scales = null, quats = null, rotY = null, materialId = 0, archetypeId = 0, bends = null, seeds = null, tints = null } = settings;
  const rawN = count !== undefined ? (count | 0) : (positions ? ((positions.length / 3) | 0) : 0);
  const posLen = positions ? positions.length : 0;
  const n = Math.max(0, rawN);
  const buf = new ArrayBuffer(n * COMPACT_SCATTER_BYTES);
  if (n <= 0) return buf;

  const f32 = new Float32Array(buf);
  const i16 = new Int16Array(buf);
  const u32 = new Uint32Array(buf);
  const sin = Math.sin;
  const cos = Math.cos;
  const sqrt = Math.sqrt;

  const hasScalesArr = scales !== null && scales !== undefined && typeof scales !== 'number';
  const constScale = typeof scales === 'number' ? scales : 1.0;
  const hasMatArr = materialId !== null && materialId !== undefined && typeof materialId !== 'number';
  const hasArchArr = archetypeId !== null && archetypeId !== undefined && typeof archetypeId !== 'number';
  const constArchMat = (!hasMatArr && !hasArchArr)
    ? ((((materialId || 0) & 0xffff) << 16) | ((archetypeId || 0) & 0xffff))
    : 0;
  const hasBendsArr = bends !== null && bends !== undefined && typeof bends !== 'number';
  const hasConstBend = typeof bends === 'number';
  const constBendShift = hasConstBend ? packBendHi(bends) : (16384 << 16);
  const constBend8 = hasConstBend ? packBend8(bends) : 0;
  const tinted = Math.floor((tints?.length ?? 0) / 3);
  if (tints != null && tinted < n) warnOnce('packCompactScatterFlat: tints needs three numbers for each record; the records after its end are untinted.');
  const tintInv = (tints instanceof Uint8Array || tints instanceof Uint8ClampedArray) ? (1 / 255) : 1;
  const hasSeedsArr = seeds !== null && seeds !== undefined;
  let intSeeds = false;
  if (hasSeedsArr) for (let i = 0; i < n; i++) { if (seeds[i] > 1) { intSeeds = true; break; } }
  const packFlatW7 = (i) => {
    const s = hasSeedsArr ? seeds[i] : undefined;
    if (i < tinted) {
      const b8 = hasBendsArr ? packBend8(bends[i]) : constBend8;
      return (packRgb555(tints[i * 3] * tintInv, tints[i * 3 + 1] * tintInv, tints[i * 3 + 2] * tintInv) | (b8 << 8) | packSeed(s, i, 255, intSeeds)) >>> 0;
    }
    return ((hasBendsArr ? packBendHi(bends[i]) : constBendShift) | packSeed(s, i, 65535, intSeeds)) >>> 0;
  };

  let pOff = 0;
  let fOff = 0;
  let sOff = 8;

  if (quats !== null && quats !== undefined) {
    let qOff = 0;
    for (let i = 0; i < n; i++) {
      f32[fOff]     = pOff + 2 < posLen ? positions[pOff] : 0;
      f32[fOff + 1] = pOff + 2 < posLen ? positions[pOff + 1] : 0;
      f32[fOff + 2] = pOff + 2 < posLen ? positions[pOff + 2] : 0;
      f32[fOff + 3] = hasScalesArr ? (scales[i] ?? 1.0) : constScale;

      const qx = quats[qOff], qy = quats[qOff + 1], qz = quats[qOff + 2], qw = quats[qOff + 3];
      const lenSq = qx * qx + qy * qy + qz * qz + qw * qw;
      if (lenSq > 1e-12) {
        const inv = SCATTER_SNORM16 / sqrt(lenSq);
        const sx = qx * inv, sy = qy * inv, sz = qz * inv, sw = qw * inv;
        i16[sOff]     = sx > SCATTER_SNORM16 ? SCATTER_SNORM16 : sx < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sx | 0);
        i16[sOff + 1] = sy > SCATTER_SNORM16 ? SCATTER_SNORM16 : sy < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sy | 0);
        i16[sOff + 2] = sz > SCATTER_SNORM16 ? SCATTER_SNORM16 : sz < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sz | 0);
        i16[sOff + 3] = sw > SCATTER_SNORM16 ? SCATTER_SNORM16 : sw < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sw | 0);
      } else {
        i16[sOff] = 0; i16[sOff + 1] = 0; i16[sOff + 2] = 0; i16[sOff + 3] = SCATTER_SNORM16;
      }

      u32[fOff + 6] = (!hasMatArr && !hasArchArr)
        ? constArchMat
        : ((((hasMatArr ? materialId[i] : (materialId || 0)) & 0xffff) << 16) | ((hasArchArr ? archetypeId[i] : (archetypeId || 0)) & 0xffff));
      u32[fOff + 7] = packFlatW7(i);

      pOff += 3;
      qOff += 4;
      fOff += 8;
      sOff += 16;
    }
  } else if (rotY !== null && rotY !== undefined) {
    for (let i = 0; i < n; i++) {
      f32[fOff]     = pOff + 2 < posLen ? positions[pOff] : 0;
      f32[fOff + 1] = pOff + 2 < posLen ? positions[pOff + 1] : 0;
      f32[fOff + 2] = pOff + 2 < posLen ? positions[pOff + 2] : 0;
      f32[fOff + 3] = hasScalesArr ? (scales[i] ?? 1.0) : constScale;

      const hy = rotY[i] * 0.5;
      i16[sOff] = 0;
      i16[sOff + 1] = (sin(hy) * SCATTER_SNORM16) | 0;
      i16[sOff + 2] = 0;
      i16[sOff + 3] = (cos(hy) * SCATTER_SNORM16) | 0;

      u32[fOff + 6] = (!hasMatArr && !hasArchArr)
        ? constArchMat
        : ((((hasMatArr ? materialId[i] : (materialId || 0)) & 0xffff) << 16) | ((hasArchArr ? archetypeId[i] : (archetypeId || 0)) & 0xffff));
      u32[fOff + 7] = packFlatW7(i);

      pOff += 3;
      fOff += 8;
      sOff += 16;
    }
  } else {
    for (let i = 0; i < n; i++) {
      f32[fOff]     = pOff + 2 < posLen ? positions[pOff] : 0;
      f32[fOff + 1] = pOff + 2 < posLen ? positions[pOff + 1] : 0;
      f32[fOff + 2] = pOff + 2 < posLen ? positions[pOff + 2] : 0;
      f32[fOff + 3] = hasScalesArr ? (scales[i] ?? 1.0) : constScale;

      i16[sOff] = 0;
      i16[sOff + 1] = 0;
      i16[sOff + 2] = 0;
      i16[sOff + 3] = SCATTER_SNORM16;

      u32[fOff + 6] = (!hasMatArr && !hasArchArr)
        ? constArchMat
        : ((((hasMatArr ? materialId[i] : (materialId || 0)) & 0xffff) << 16) | ((hasArchArr ? archetypeId[i] : (archetypeId || 0)) & 0xffff));
      u32[fOff + 7] = packFlatW7(i);

      pOff += 3;
      fOff += 8;
      sOff += 16;
    }
  }

  checkPacked(f32, 'packCompactScatterFlat');
  return buf;
}

