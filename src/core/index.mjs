// @gelatin/engine/core — Zero-dependency math, deterministic PRNG, SourceTag, and gelatin.scene.v2 SoA binary packer.

export const SCENE_V2_MAGIC = 0x4E544C47; // "GLTN" little-endian
export const SCENE_V2_VERSION = 2;
export const VERTEX_STRIDE_FLOATS = 12; // pos(3) + normal(3) + uv(2) + attr(4: curvature, cavityAO, wind, thickness)
export const VERTEX_STRIDE_BYTES = 48;
export const RENDER_INSTANCE_BYTES = 64; // 3x4 affine rows (48 B) + meshSliceId + materialId + flagsLod + stablePickId
export const BOUNDS_SPHERE_BYTES = 16;   // center.xyz + radius
export const COMPACT_SCATTER_BYTES = 32; // pos.xyz + scale (16 B) + quat_snorm16[4] (8 B) + archMat (4 B) + seedBend (4 B)

// --- Deterministic Seeded PRNG (SplitMix32 / Mulberry32) ---
export function createPRNG(seed = 42) {
  let state = ((Number.isInteger(seed) ? seed : hashString(String(seed))) >>> 0) || 0x9e3779b9;
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    range(min, max) { return min + (max - min) * next(); },
    int(min, max) { return Math.floor(min + (max - min + 1) * next()); },
    signed() { return next() * 2 - 1; },
    fork(salt) { return createPRNG(hashString(String(salt), state)); },
  };
}

export function hashString(str, seed = 2166136261) {
  const s = String(str ?? '');
  let h = seed >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

export function stablePickId(semanticId) {
  return (hashString(String(semanticId ?? '')) & 0x00ffffff) || 1;
}

export function resolveUniquePickId(semanticId, usedSet = null, explicitPickId = null) {
  let pid = explicitPickId != null ? ((explicitPickId >>> 0) || 1) : stablePickId(semanticId);
  if (usedSet) {
    if (explicitPickId == null && usedSet.has(pid)) {
      let probe = pid;
      do {
        probe = (probe & 0x00ffffff) + 1;
        if (probe > 0x00ffffff) probe = 1;
      } while (usedSet.has(probe));
      pid = probe;
    }
    usedSet.add(pid);
  }
  return pid;
}

export function canonicalJsonHash(obj) {
  const canonical = stableStringify(obj, true);
  let h1 = 0xdeadbeef ^ canonical.length;
  let h2 = 0x41c6ce57 ^ canonical.length;
  for (let i = 0; i < canonical.length; i++) {
    const ch = canonical.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return 'g4h:' + (h2 >>> 0).toString(16).padStart(8, '0') + (h1 >>> 0).toString(16).padStart(8, '0');
}

export function stableStringify(val, tagSpecial = false) {
  if (val === undefined) return 'undefined';
  if (typeof val === 'number') {
    if (tagSpecial && !Number.isFinite(val)) return Number.isNaN(val) ? '"$NaN"' : (val > 0 ? '"$Inf"' : '"$-Inf"');
    return JSON.stringify(val);
  }
  if (val === null || typeof val !== 'object') return JSON.stringify(val);
  if (val instanceof Date) return JSON.stringify(tagSpecial ? `$Date:${val.toISOString()}` : val.toISOString());
  if (val instanceof Map) {
    const entries = Array.from(val.entries()).map(([k, v]) => `[${stableStringify(k, tagSpecial)},${v === undefined ? 'null' : stableStringify(v, tagSpecial)}]`);
    return `{"$map":[${entries.join(',')}]}`;
  }
  if (val instanceof Set) {
    const items = Array.from(val.values()).map((v) => (v === undefined ? 'null' : stableStringify(v, tagSpecial)));
    return `{"$set":[${items.join(',')}]}`;
  }
  if (Array.isArray(val)) return '[' + val.map((v) => (v === undefined ? 'null' : stableStringify(v, tagSpecial))).join(',') + ']';
  const keys = Object.keys(val).sort();
  const parts = [];
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (val[k] === undefined) continue;
    parts.push(JSON.stringify(k) + ':' + stableStringify(val[k], tagSpecial));
  }
  return '{' + parts.join(',') + '}';
}

// --- Shared Unknown-Key Diagnostics (Levenshtein Closest-Match Suggestions) ---
const _warnedUnknownKeys = new Set();
function _levenshtein(a, b) {
  const m = a.length, n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Uint16Array(n + 1);
  let cur = new Uint16Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    cur[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      const del = prev[j] + 1;
      const ins = cur[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      cur[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[n];
}

export function warnUnknownKeys(obj, knownKeys, where = 'options') {
  if (!obj || typeof obj !== 'object') return [];
  const known = knownKeys instanceof Set ? knownKeys : new Set(knownKeys);
  const unknown = [];
  for (const key of Object.keys(obj)) {
    if (key.charCodeAt(0) === 95 || known.has(key)) continue;
    unknown.push(key);
    const tag = `${where}:${key}`;
    if (_warnedUnknownKeys.has(tag)) continue;
    _warnedUnknownKeys.add(tag);
    let best = null, bestDist = Infinity;
    const kLo = key.toLowerCase();
    for (const cand of known) {
      const cLo = cand.toLowerCase();
      let d = _levenshtein(kLo, cLo);
      if (kLo.length >= 4 && (cLo.startsWith(kLo) || kLo.startsWith(cLo) || cLo.includes(kLo) || kLo.includes(cLo))) {
        d = Math.min(d, 2);
      }
      if (d < bestDist) { bestDist = d; best = cand; }
    }
    const maxDist = Math.max(2, Math.floor(Math.max(key.length, best ? best.length : 0) * 0.45));
    const hint = best && bestDist <= maxDist ? ` Did you mean "${best}"?` : '';
    console?.warn?.(`[Gelatin4] Unknown key "${key}" in ${where}.${hint}`);
  }
  return unknown;
}

// --- Shared CSS / Hex / RGB / HSL / Linear Color Parser ---
const _srgbToLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const _clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const _warnedColors = new Set();

const CSS_COLORS = Object.freeze({
  aliceblue: 0xf0f8ff, antiquewhite: 0xfaebd7, aqua: 0x00ffff, aquamarine: 0x7fffd4, azure: 0xf0ffff,
  beige: 0xf5f5dc, bisque: 0xffe4c4, black: 0x000000, blanchedalmond: 0xffebcd, blue: 0x0000ff,
  blueviolet: 0x8a2be2, brown: 0xa52a2a, burlywood: 0xdeb887, cadetblue: 0x5f9ea0, chartreuse: 0x7fff00,
  chocolate: 0xd2691e, coral: 0xff7f50, cornflowerblue: 0x6495ed, cornsilk: 0xfff8dc, crimson: 0xdc143c,
  cyan: 0x00ffff, darkblue: 0x00008b, darkcyan: 0x008b8b, darkgoldenrod: 0xb8860b, darkgray: 0xa9a9a9,
  darkgreen: 0x006400, darkgrey: 0xa9a9a9, darkkhaki: 0xbdb76b, darkmagenta: 0x8b008b, darkolivegreen: 0x556b2f,
  darkorange: 0xff8c00, darkorchid: 0x9932cc, darkred: 0x8b0000, darksalmon: 0xe9967a, darkseagreen: 0x8fbc8f,
  darkslateblue: 0x483d8b, darkslategray: 0x2f4f4f, darkslategrey: 0x2f4f4f, darkturquoise: 0x00ced1, darkviolet: 0x9400d3,
  deeppink: 0xff1493, deepskyblue: 0x00bfff, dimgray: 0x696969, dimgrey: 0x696969, dodgerblue: 0x1e90ff,
  firebrick: 0xb22222, floralwhite: 0xfffaf0, forestgreen: 0x228b22, fuchsia: 0xff00ff, gainsboro: 0xdcdcdc,
  ghostwhite: 0xf8f8ff, gold: 0xffd700, goldenrod: 0xdaa520, gray: 0x808080, green: 0x008000,
  greenyellow: 0xadff2f, grey: 0x808080, honeydew: 0xf0fff0, hotpink: 0xff69b4, indianred: 0xcd5c5c,
  indigo: 0x4b0082, ivory: 0xfffff0, khaki: 0xf0e68c, lavender: 0xe6e6fa, lavenderblush: 0xfff0f5,
  lawngreen: 0x7cfc00, lemonchiffon: 0xfffacd, lightblue: 0xadd8e6, lightcoral: 0xf08080, lightcyan: 0xe0ffff,
  lightgoldenrodyellow: 0xfafad2, lightgray: 0xd3d3d3, lightgreen: 0x90ee90, lightgrey: 0xd3d3d3, lightpink: 0xffb6c1,
  lightsalmon: 0xffa07a, lightseagreen: 0x20b2aa, lightskyblue: 0x87cefa, lightslategray: 0x778899, lightslategrey: 0x778899,
  lightsteelblue: 0xb0c4de, lightyellow: 0xffffe0, lime: 0x00ff00, limegreen: 0x32cd32, linen: 0xfaf0e6,
  magenta: 0xff00ff, maroon: 0x800000, mediumaquamarine: 0x66cdaa, mediumblue: 0x0000cd, mediumorchid: 0xba55d3,
  mediumpurple: 0x9370db, mediumseagreen: 0x3cb371, mediumslateblue: 0x7b68ee, mediumspringgreen: 0x00fa9a, mediumturquoise: 0x48d1cc,
  mediumvioletred: 0xc71585, midnightblue: 0x191970, mintcream: 0xf5fffa, mistyrose: 0xffe4e1, moccasin: 0xffe4b5,
  navajowhite: 0xffdead, navy: 0x000080, oldlace: 0xfdf5e6, olive: 0x808000, olivedrab: 0x6b8e23,
  orange: 0xffa500, orangered: 0xff4500, orchid: 0xda70d6, palegoldenrod: 0xeee8aa, palegreen: 0x98fb98,
  paleturquoise: 0xafeeee, palevioletred: 0xdb7093, papayawhip: 0xffefd5, peachpuff: 0xffdab9, peru: 0xcd853f,
  pink: 0xffc0cb, plum: 0xdda0dd, powderblue: 0xb0e0e6, purple: 0x800080, rebeccapurple: 0x663399,
  red: 0xff0000, rosybrown: 0xbc8f8f, royalblue: 0x4169e1, saddlebrown: 0x8b4513, salmon: 0xfa8072,
  sandybrown: 0xf4a460, seagreen: 0x2e8b57, seashell: 0xfff5ee, sienna: 0xa0522d, silver: 0xc0c0c0,
  skyblue: 0x87ceeb, slateblue: 0x6a5acd, slategray: 0x708090, slategrey: 0x708090, snow: 0xfffafa,
  springgreen: 0x00ff7f, steelblue: 0x4682b4, tan: 0xd2b48c, teal: 0x008080, thistle: 0xd8bfd8,
  tomato: 0xff6347, turquoise: 0x40e0d0, violet: 0xee82ee, wheat: 0xf5deb3, white: 0xffffff,
  whitesmoke: 0xf5f5f5, yellow: 0xffff00, yellowgreen: 0x9acd32,
});

function _hslToRgb(h, s, l) {
  h = ((h % 360) + 360) % 360;
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c * 0.5;
  let r = 0, g = 0, b = 0;
  if (h < 60) { r = c; g = x; }
  else if (h < 120) { r = x; g = c; }
  else if (h < 180) { g = c; b = x; }
  else if (h < 240) { g = x; b = c; }
  else if (h < 300) { r = x; b = c; }
  else { r = c; b = x; }
  return [r + m, g + m, b + m];
}

export function parseColorLinear(input, fallback = [0.75, 0.75, 0.75], allowHdr = false) {
  if (input == null) return fallback;
  if (typeof input === 'number' && Number.isFinite(input)) {
    const n = input >>> 0;
    return [_srgbToLin(((n >> 16) & 255) / 255), _srgbToLin(((n >> 8) & 255) / 255), _srgbToLin((n & 255) / 255)];
  }
  if (typeof input === 'object' && input.length >= 3) {
    let r = Number(input[0]), g = Number(input[1]), b = Number(input[2]);
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return fallback;
    if (!allowHdr && (r > 1.01 || g > 1.01 || b > 1.01)) {
      r = _srgbToLin(_clamp01(r / 255)); g = _srgbToLin(_clamp01(g / 255)); b = _srgbToLin(_clamp01(b / 255));
    }
    return [r, g, b];
  }
  if (typeof input === 'string') {
    const s = input.trim().toLowerCase();
    if (!s) return fallback;
    if (Object.hasOwn(CSS_COLORS, s)) return parseColorLinear(CSS_COLORS[s], fallback, allowHdr);
    if (s.startsWith('0x') && /^0x[0-9a-f]{6}$/.test(s)) {
      return parseColorLinear(parseInt(s.slice(2), 16), fallback, allowHdr);
    }
    const hexMatch = /^#?([0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})$/.exec(s);
    if (hexMatch) {
      const h = hexMatch[1];
      if (h.length === 3 || h.length === 4) {
        return [
          _srgbToLin(parseInt(h[0] + h[0], 16) / 255),
          _srgbToLin(parseInt(h[1] + h[1], 16) / 255),
          _srgbToLin(parseInt(h[2] + h[2], 16) / 255),
        ];
      }
      return [
        _srgbToLin(parseInt(h.slice(0, 2), 16) / 255),
        _srgbToLin(parseInt(h.slice(2, 4), 16) / 255),
        _srgbToLin(parseInt(h.slice(4, 6), 16) / 255),
      ];
    }
    const rgbMatch = /^rgba?\(\s*([+-]?\d*\.?\d+%?)\s*[,\s]\s*([+-]?\d*\.?\d+%?)\s*[,\s]\s*([+-]?\d*\.?\d+%?)(?:\s*[,/]\s*[+-]?\d*\.?\d+%?)?\s*\)$/.exec(s);
    if (rgbMatch) {
      const ch = (tok) => tok.endsWith('%') ? _clamp01(parseFloat(tok) / 100) : _clamp01(parseFloat(tok) / 255);
      return [_srgbToLin(ch(rgbMatch[1])), _srgbToLin(ch(rgbMatch[2])), _srgbToLin(ch(rgbMatch[3]))];
    }
    const hslMatch = /^hsla?\(\s*([+-]?\d*\.?\d+)(?:deg)?\s*[,\s]\s*([+-]?\d*\.?\d+)%\s*[,\s]\s*([+-]?\d*\.?\d+)%(?:\s*[,/]\s*[+-]?\d*\.?\d+%?)?\s*\)$/.exec(s);
    if (hslMatch) {
      const [r, g, b] = _hslToRgb(parseFloat(hslMatch[1]), _clamp01(parseFloat(hslMatch[2]) / 100), _clamp01(parseFloat(hslMatch[3]) / 100));
      return [_srgbToLin(r), _srgbToLin(g), _srgbToLin(b)];
    }
    if (!_warnedColors.has(s)) {
      _warnedColors.add(s);
      console?.warn?.(`[Gelatin4] Unrecognized color string "${input}"; using fallback.`);
    }
  }
  return fallback;
}

// --- SourceTag for source-mapped AI diagnostics (stripped in release) ---
export function sourceTag(semanticId, meta = {}) {
  return { semanticId, file: meta.file ?? null, line: meta.line ?? null, kind: meta.kind ?? 'node' };
}

// --- Vector & Matrix Math (Column-major mat4, right-handed Y-up metres) ---
export const vec3 = {
  create: (x = 0, y = 0, z = 0) => [x, y, z],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  dist: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
  normalize(a) {
    const l = Math.hypot(a[0], a[1], a[2]);
    return l > 1e-30 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 1, 0];
  },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
};

export const mat4 = {
  identity(out = new Float32Array(16)) {
    out.fill(0);
    out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  },
  multiply(a, b, out = new Float32Array(16)) {
    const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
    const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
    const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
    const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
    for (let i = 0; i < 4; i++) {
      const b0 = b[i * 4], b1 = b[i * 4 + 1], b2 = b[i * 4 + 2], b3 = b[i * 4 + 3];
      out[i * 4]     = b0 * a00 + b1 * a10 + b2 * a20 + b3 * a30;
      out[i * 4 + 1] = b0 * a01 + b1 * a11 + b2 * a21 + b3 * a31;
      out[i * 4 + 2] = b0 * a02 + b1 * a12 + b2 * a22 + b3 * a32;
      out[i * 4 + 3] = b0 * a03 + b1 * a13 + b2 * a23 + b3 * a33;
    }
    return out;
  },
  fromTRS(pos = [0, 0, 0], rot = [0, 0, 0], scale = [1, 1, 1], quat = null, out = new Float32Array(16)) {
    const p = pos ?? [0, 0, 0];
    const r = rot ?? [0, 0, 0];
    let qx, qy, qz, qw;
    if (quat) {
      qx = quat[0] ?? 0; qy = quat[1] ?? 0; qz = quat[2] ?? 0; qw = quat[3] ?? 1;
    } else {
      const rx = r[0] ?? 0, ry = r[1] ?? 0, rz = r[2] ?? 0;
      const cx = Math.cos(rx * 0.5), sx0 = Math.sin(rx * 0.5);
      const cy = Math.cos(ry * 0.5), sy0 = Math.sin(ry * 0.5);
      const cz = Math.cos(rz * 0.5), sz0 = Math.sin(rz * 0.5);
      // YXZ intrinsic / XYZ extrinsic standard
      qx = sx0 * cy * cz + cx * sy0 * sz0;
      qy = cx * sy0 * cz - sx0 * cy * sz0;
      qz = cx * cy * sz0 - sx0 * sy0 * cz;
      qw = cx * cy * cz + sx0 * sy0 * sz0;
    }
    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;
    let sx, sy, sz;
    if (typeof scale === 'number') {
      sx = sy = sz = scale;
    } else if (scale != null) {
      sx = scale[0] ?? 1; sy = scale[1] ?? 1; sz = scale[2] ?? 1;
    } else {
      sx = sy = sz = 1;
    }
    out[0] = (1 - (yy + zz)) * sx;
    out[1] = (xy + wz) * sx;
    out[2] = (xz - wy) * sx;
    out[3] = 0;
    out[4] = (xy - wz) * sy;
    out[5] = (1 - (xx + zz)) * sy;
    out[6] = (yz + wx) * sy;
    out[7] = 0;
    out[8] = (xz + wy) * sz;
    out[9] = (yz - wx) * sz;
    out[10] = (1 - (xx + yy)) * sz;
    out[11] = 0;
    out[12] = p[0] ?? 0;
    out[13] = p[1] ?? 0;
    out[14] = p[2] ?? 0;
    out[15] = 1;
    return out;
  },
  // WebGPU Reversed-Z Perspective (depth 1 at near, 0 at far -> infinite precision far away!)
  perspectiveReversedZ(fovYRad, aspect, near, far, out = new Float32Array(16)) {
    const f = 1.0 / Math.tan(fovYRad * 0.5);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = near / (far - near);
    out[11] = -1;
    out[14] = (far * near) / (far - near);
    return out;
  },
  // Standard WebGL2 Perspective (-1..1 NDC)
  perspectiveGL(fovYRad, aspect, near, far, out = new Float32Array(16)) {
    const f = 1.0 / Math.tan(fovYRad * 0.5);
    const nf = 1 / (near - far);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  },
  // WebGPU Orthographic (0..1 depth for CSM shadow maps)
  ortho01(left, right, bottom, top, near, far, out = new Float32Array(16)) {
    const lr = 1 / (left - right);
    const bt = 1 / (bottom - top);
    const nf = 1 / (near - far);
    out.fill(0);
    out[0] = -2 * lr;
    out[5] = -2 * bt;
    out[10] = nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = near * nf;
    out[15] = 1;
    return out;
  },
  orthoGL(left, right, bottom, top, near, far, out = new Float32Array(16)) {
    const lr = 1 / (left - right);
    const bt = 1 / (bottom - top);
    const nf = 1 / (near - far);
    out.fill(0);
    out[0] = -2 * lr;
    out[5] = -2 * bt;
    out[10] = 2 * nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = (far + near) * nf;
    out[15] = 1;
    return out;
  },
  lookAt(eye, target, up = [0, 1, 0], out = new Float32Array(16)) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz);
    if (len < 1e-8) { zz = 1; len = 1; }
    zx /= len; zy /= len; zz /= len;
    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz);
    if (len < 1e-8) { xx = 1; xy = 0; xz = 0; } else { xx /= len; xy /= len; xz /= len; }
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
    out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
    out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  },
  invert(m, out = new Float32Array(16)) {
    const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
    const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
    const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
    const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10;
    const b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31;
    const b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    const t0 = b00 * b11, t1 = b01 * b10, t2 = b02 * b09, t3 = b03 * b08, t4 = b04 * b07, t5 = b05 * b06;
    let det = t0 - t1 + t2 + t3 - t4 + t5;
    const termMax = Math.max(Math.abs(t0), Math.abs(t1), Math.abs(t2), Math.abs(t3), Math.abs(t4), Math.abs(t5));
    if (!Number.isFinite(det) || det === 0 || (termMax > 0 && Math.abs(det) < termMax * 1e-13)) return mat4.identity(out);
    det = 1 / det;
    out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return out;
  },
  transformPoint(m, p) {
    return [
      m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
      m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
      m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ];
  },
};

export function eulerToQuat(rx, ry, rz) {
  const cx = Math.cos(rx * 0.5), sx = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5), sy = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5), sz = Math.sin(rz * 0.5);
  return [
    sx * cy * cz + cx * sy * sz,
    cx * sy * cz - sx * cy * sz,
    cx * cy * sz - sx * sy * cz,
    cx * cy * cz + sx * sy * sz,
  ];
}

// --- Bounds Helpers ---
export function computeBounds(positions) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  if (!Number.isFinite(minX)) {
    return { min: [0, 0, 0], max: [0, 0, 0], center: [0, 0, 0], radius: 0, size: [0, 0, 0] };
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  let r2 = 0;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const dx = x - cx, dy = y - cy, dz = z - cz;
    const d = dx * dx + dy * dy + dz * dz;
    if (d > r2) r2 = d;
  }
  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center: [cx, cy, cz],
    size: [maxX - minX, maxY - minY, maxZ - minZ],
    radius: Math.sqrt(r2),
  };
}

export function transformBounds(bounds, m) {
  const [x0, y0, z0] = bounds.min;
  const [x1, y1, z1] = bounds.max;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let ix = 0; ix < 2; ix++) {
    const x = ix ? x1 : x0;
    for (let iy = 0; iy < 2; iy++) {
      const y = iy ? y1 : y0;
      for (let iz = 0; iz < 2; iz++) {
        const z = iz ? z1 : z0;
        const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
        const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
        const wz = m[2] * x + m[6] * y + m[10] * z + m[14];
        if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
        if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
        if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
      }
    }
  }
  const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5, cz = (minZ + maxZ) * 0.5;
  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center: [cx, cy, cz],
    size: [maxX - minX, maxY - minY, maxZ - minZ],
    radius: Math.hypot(maxX - cx, maxY - cy, maxZ - cz),
  };
}

// --- CompactScatterRecord (32 B) packer ---
const SCATTER_SNORM16 = 32767;
const SCATTER_UNORM16 = 65535;

export function packCompactScatter(records) {
  const count = records.length;
  const buf = new ArrayBuffer(count * COMPACT_SCATTER_BYTES);
  const f32 = new Float32Array(buf);
  const i16 = new Int16Array(buf);
  const u32 = new Uint32Array(buf);
  const sin = Math.sin;
  const cos = Math.cos;
  const sqrt = Math.sqrt;

  let warnedMatWrap = false;
  let fOff = 0;
  let sOff = 8;
  for (let i = 0; i < count; i++) {
    const r = records[i] || {};
    const p = r.pos;
    f32[fOff] = p ? (p[0] ?? 0) : 0;
    f32[fOff + 1] = p ? (p[1] ?? 0) : 0;
    f32[fOff + 2] = p ? (p[2] ?? 0) : 0;
    const sc = r.scale;
    f32[fOff + 3] = (sc !== undefined && Number.isFinite(sc)) ? sc : 1.0;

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
      console?.warn?.(`[Gelatin4] packCompactScatter: materialId/archetypeId exceeds uint16 range (0..65535) and will wrap.`);
    }
    u32[fOff + 6] = (((matId !== undefined ? matId : 0) & 0xffff) << 16) | ((archId !== undefined ? archId : 0) & 0xffff);
    const bend = r.bend;
    const bU16 = bend === undefined ? 32768 : (bend <= 0 ? 0 : bend >= 1 ? SCATTER_UNORM16 : ((bend * SCATTER_UNORM16) | 0));
    const seed = r.seed;
    u32[fOff + 7] = (bU16 << 16) | ((seed !== undefined ? seed : i) & 0xffff);

    fOff += 8;
    sOff += 16;
  }
  return buf;
}

// --- Zero-Object Typed-Array Fast Path for CompactScatterRecord (32 B) ---
export function packCompactScatterFlat({
  count,
  positions,
  scales = null,
  quats = null,
  rotY = null,
  materialId = 0,
  archetypeId = 0,
  bends = null,
  seeds = null,
} = {}) {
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
  const constBendShift = typeof bends === 'number'
    ? ((bends <= 0 ? 0 : bends >= 1 ? SCATTER_UNORM16 : ((bends * SCATTER_UNORM16) | 0)) << 16)
    : (32768 << 16);
  const hasSeedsArr = seeds !== null && seeds !== undefined;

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
      let bendShift = constBendShift;
      if (hasBendsArr) {
        const b = bends[i];
        bendShift = (b <= 0 ? 0 : b >= 1 ? SCATTER_UNORM16 : ((b * SCATTER_UNORM16) | 0)) << 16;
      }
      u32[fOff + 7] = bendShift | ((hasSeedsArr ? seeds[i] : i) & 0xffff);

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
      let bendShift = constBendShift;
      if (hasBendsArr) {
        const b = bends[i];
        bendShift = (b <= 0 ? 0 : b >= 1 ? SCATTER_UNORM16 : ((b * SCATTER_UNORM16) | 0)) << 16;
      }
      u32[fOff + 7] = bendShift | ((hasSeedsArr ? seeds[i] : i) & 0xffff);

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
      let bendShift = constBendShift;
      if (hasBendsArr) {
        const b = bends[i];
        bendShift = (b <= 0 ? 0 : b >= 1 ? SCATTER_UNORM16 : ((b * SCATTER_UNORM16) | 0)) << 16;
      }
      u32[fOff + 7] = bendShift | ((hasSeedsArr ? seeds[i] : i) & 0xffff);

      pOff += 3;
      fOff += 8;
      sOff += 16;
    }
  }

  return buf;
}

// --- gelatin.scene.v2 SoA Binary Packer (GLTN header + Mega-Buffers + 64B RenderInstanceGpu + 16B BoundsSphereGpu) ---
export function packSceneV2(sceneObjects) {
  let totalVerts = 0;
  let totalIndices = 0;
  const meshSlices = [];
  const meshMap = new Map();

  for (const obj of sceneObjects) {
    if (!meshMap.has(obj.mesh)) {
      const m = obj.mesh;
      const sliceId = meshSlices.length;
      const vCnt = m.vertexCount ?? (m.positions ? ((m.positions.length / 3) | 0) : 0);
      const iCnt = m.indexCount ?? (m.indices ? m.indices.length : vCnt);
      meshMap.set(obj.mesh, sliceId);
      meshSlices.push({
        sliceId,
        firstIndex: totalIndices,
        indexCount: iCnt,
        baseVertex: totalVerts,
        vertexCount: vCnt,
        bounds: m.bounds ?? computeBounds(m.positions ?? []),
        mesh: m,
      });
      totalVerts += vCnt;
      totalIndices += iCnt;
    }
  }

  const vertices = new Float32Array(totalVerts * VERTEX_STRIDE_FLOATS);
  const indices = new Uint32Array(totalIndices);
  for (const s of meshSlices) {
    const m = s.mesh;
    const pos = m.positions, nrm = m.normals, uv = m.uvs;
    const attr = m.attributes ?? m.attrs;
    for (let v = 0; v < s.vertexCount; v++) {
      const dst = (s.baseVertex + v) * VERTEX_STRIDE_FLOATS;
      vertices[dst]     = pos[v * 3];
      vertices[dst + 1] = pos[v * 3 + 1];
      vertices[dst + 2] = pos[v * 3 + 2];
      vertices[dst + 3] = nrm ? nrm[v * 3] : 0;
      vertices[dst + 4] = nrm ? nrm[v * 3 + 1] : 1;
      vertices[dst + 5] = nrm ? nrm[v * 3 + 2] : 0;
      vertices[dst + 6] = uv ? uv[v * 2] : 0;
      vertices[dst + 7] = uv ? uv[v * 2 + 1] : 0;
      if (attr) {
        vertices[dst + 8]  = attr[v * 4];
        vertices[dst + 9]  = attr[v * 4 + 1];
        vertices[dst + 10] = attr[v * 4 + 2];
        vertices[dst + 11] = attr[v * 4 + 3];
      } else {
        vertices[dst + 8] = 0;
        vertices[dst + 9] = 1;
        vertices[dst + 10] = 0;
        vertices[dst + 11] = 1;
      }
    }
    if (m.indices) {
      indices.set(m.indices, s.firstIndex);
    } else {
      for (let k = 0; k < s.indexCount; k++) indices[s.firstIndex + k] = k;
    }
  }

  const instCount = sceneObjects.length;
  const instanceBuf = new ArrayBuffer(instCount * RENDER_INSTANCE_BYTES);
  const instF32 = new Float32Array(instanceBuf);
  const instU32 = new Uint32Array(instanceBuf);
  const boundsBuf = new ArrayBuffer(instCount * BOUNDS_SPHERE_BYTES);
  const boundsF32 = new Float32Array(boundsBuf);

  const layerCode = { opaque: 0, cutout: 1, water: 2, glass: 3, wboit: 4, transparent: 4, blend: 4 };
  const usedPickIds = new Set();

  for (let i = 0; i < instCount; i++) {
    const obj = sceneObjects[i];
    const m = obj.matrix ?? mat4.fromTRS(obj.transform?.pos, obj.transform?.rot, obj.transform?.scale, obj.transform?.quat);
    const sliceId = meshMap.get(obj.mesh);
    const fOff = i * 16;
    // Row-major 3x4 affine rows extracted from column-major mat4
    instF32[fOff + 0] = m[0]; instF32[fOff + 1] = m[4]; instF32[fOff + 2]  = m[8];  instF32[fOff + 3]  = m[12];
    instF32[fOff + 4] = m[1]; instF32[fOff + 5] = m[5]; instF32[fOff + 6]  = m[9];  instF32[fOff + 7]  = m[13];
    instF32[fOff + 8] = m[2]; instF32[fOff + 9] = m[6]; instF32[fOff + 10] = m[10]; instF32[fOff + 11] = m[14];
    instU32[fOff + 12] = sliceId;
    instU32[fOff + 13] = obj.materialIndex ?? 0;
    const rawLayer = obj.layer ?? 'opaque';
    let lCode = layerCode[rawLayer];
    if (lCode === undefined) {
      warnUnknownKeys({ [rawLayer]: 1 }, Object.keys(layerCode), 'packSceneV2.layer');
      lCode = 0;
    }
    const vis = obj.visible === false ? 0 : 1;
    const cast = obj.castShadow === false ? 0 : 2;
    const recv = obj.receiveShadow === false ? 0 : 4;
    const s0 = Math.hypot(m[0], m[1], m[2]), s1 = Math.hypot(m[4], m[5], m[6]), s2 = Math.hypot(m[8], m[9], m[10]);
    const maxS = Math.max(s0, s1, s2, 1e-8);
    const orth = Math.abs(m[0] * m[4] + m[1] * m[5] + m[2] * m[6]) + Math.abs(m[0] * m[8] + m[1] * m[9] + m[2] * m[10]) + Math.abs(m[4] * m[8] + m[5] * m[9] + m[6] * m[10]);
    const uniformScale = (Math.abs(s0 - s1) <= maxS * 1e-4 && Math.abs(s1 - s2) <= maxS * 1e-4 && orth <= maxS * maxS * 1e-3) ? (1 << 16) : 0;
    const det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);
    const negDet = det < 0 ? (1 << 17) : 0;
    instU32[fOff + 14] = vis | cast | recv | (lCode << 8) | uniformScale | negDet;
    let pid = (obj.pickId ?? stablePickId(obj.id ?? `obj_${i}`)) >>> 0;
    if (pid === 0) pid = 1;
    if (!obj.sharedPickId && usedPickIds.has(pid)) {
      let probe = pid;
      do {
        probe = (probe & 0x00ffffff) + 1;
        if (probe > 0x00ffffff) probe = 1;
      } while (usedPickIds.has(probe));
      pid = probe;
    }
    usedPickIds.add(pid);
    instU32[fOff + 15] = pid;

    const wb = transformBounds(meshSlices[sliceId].bounds, m);
    boundsF32[i * 4 + 0] = wb.center[0];
    boundsF32[i * 4 + 1] = wb.center[1];
    boundsF32[i * 4 + 2] = wb.center[2];
    boundsF32[i * 4 + 3] = obj.visible === false ? -1 : wb.radius;
  }

  // Pack contiguous binary blob with 64-byte GLTN header
  const headerBytes = 64;
  const vertBytes = vertices.byteLength;
  const idxBytes = indices.byteLength;
  const totalBytes = headerBytes + vertBytes + idxBytes + instanceBuf.byteLength + boundsBuf.byteLength;
  const binary = new ArrayBuffer(totalBytes);
  const hU32 = new Uint32Array(binary, 0, 16);
  hU32[0] = SCENE_V2_MAGIC;
  hU32[1] = SCENE_V2_VERSION;
  hU32[2] = totalVerts;
  hU32[3] = totalIndices;
  hU32[4] = instCount;
  hU32[5] = meshSlices.length;
  hU32[6] = headerBytes;
  hU32[7] = headerBytes + vertBytes;
  hU32[8] = headerBytes + vertBytes + idxBytes;
  hU32[9] = headerBytes + vertBytes + idxBytes + instanceBuf.byteLength;

  const u8 = new Uint8Array(binary);
  u8.set(new Uint8Array(vertices.buffer), hU32[6]);
  u8.set(new Uint8Array(indices.buffer), hU32[7]);
  u8.set(new Uint8Array(instanceBuf), hU32[8]);
  u8.set(new Uint8Array(boundsBuf), hU32[9]);

  return {
    binary,
    vertices,
    indices,
    instanceBuffer: instanceBuf,
    boundsBuffer: boundsBuf,
    meshSlices: meshSlices.map(({ mesh, ...rest }) => rest),
    stats: {
      totalVertices: totalVerts,
      totalTriangles: totalIndices / 3,
      instanceCount: instCount,
      meshCount: meshSlices.length,
      byteLength: totalBytes,
    },
  };
}

export function unpackSceneV2Header(binary) {
  if (!binary || binary.byteLength < 64) {
    throw new Error(`Invalid gelatin.scene.v2 binary header: buffer too small (${binary?.byteLength ?? 0} bytes, expected >= 64)`);
  }
  const h = new Uint32Array(binary, 0, 16);
  if (h[0] !== SCENE_V2_MAGIC || h[1] !== SCENE_V2_VERSION) {
    throw new Error(`Invalid gelatin.scene.v2 binary header (magic=0x${h[0].toString(16)}, ver=${h[1]})`);
  }
  return {
    version: h[1],
    totalVertices: h[2],
    totalIndices: h[3],
    instanceCount: h[4],
    meshCount: h[5],
    vertexOffset: h[6],
    indexOffset: h[7],
    instanceOffset: h[8],
    boundsOffset: h[9],
  };
}

const SCENE_ADD_KNOWN_KEYS = new Set([
  'pos', 'position', 'rot', 'rotation', 'scale', 'quat', 'quaternion', 'matrix',
  'layer', 'castShadow', 'receiveShadow', 'visible', 'pickId', 'sharedPickId',
  'sourceTag', 'name', 'skinIndex', 'morphWeights', 'bounds', 'tags', 'meta', 'userData',
]);

// Convenience declarative scene builder (exported from @gelatin/engine/core so lightweight apps avoid importing the full barrel)
export function createScene(environment = {}) {
  const objects = [];
  const materials = [];
  const scatterLayers = [];
  const lights = [];
  const matIndexById = new Map();
  const usedPickIds = new Set();

  function addMaterial(matDesc) {
    const id = matDesc.id ?? `mat_${materials.length}`;
    if (matIndexById.has(id)) return matIndexById.get(id);
    const idx = materials.length;
    materials.push({ ...matDesc, id });
    matIndexById.set(id, idx);
    return idx;
  }

  function add(id, mesh, material, opts = {}) {
    if (opts && typeof opts === 'object') warnUnknownKeys(opts, SCENE_ADD_KNOWN_KEYS, `scene.add("${id}")`);
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const rawScale = opts.scale ?? [1, 1, 1];
    const normScale = typeof rawScale === 'number' ? [rawScale, rawScale, rawScale] : rawScale;
    const transform = {
      pos: opts.pos ?? opts.position ?? [0, 0, 0],
      rot: opts.rot ?? opts.rotation ?? [0, 0, 0],
      scale: normScale,
      quat: opts.quat ?? opts.quaternion ?? null,
    };
    const matrix = opts.matrix ?? mat4.fromTRS(transform.pos, transform.rot, transform.scale, transform.quat);
    for (let k = 0; k < 16; k++) {
      if (!Number.isFinite(matrix[k])) {
        throw new Error(`[Gelatin4] scene.add("${id}") produced non-finite transform matrix (element ${k} = ${matrix[k]}). Check pos/rot/scale/quat/matrix.`);
      }
    }
    const matObj = materials[materialIndex] ?? {};
    const cutoff = matObj.alphaCutoff ?? matObj.alphaCutout ?? 0;
    const isTrans = Boolean(matObj.transparent) || (matObj.opacity != null && matObj.opacity < 0.999);
    const inferredLayer = opts.layer
      ?? (matObj.kind === 'water' ? 'water'
      : (matObj.kind === 'glass' || (matObj.transmission ?? 0) > 0.05) ? 'glass'
      : cutoff > 0 ? 'cutout'
      : isTrans ? 'wboit' : 'opaque');

    const entry = {
      id,
      pickId: resolveUniquePickId(id, usedPickIds, opts.pickId ?? null),
      mesh,
      material: matObj,
      materialIndex,
      transform,
      matrix,
      layer: inferredLayer,
      castShadow: opts.castShadow ?? (inferredLayer !== 'water' && inferredLayer !== 'wboit'),
      receiveShadow: opts.receiveShadow ?? true,
      visible: opts.visible ?? true,
      sourceTag: opts.sourceTag ?? sourceTag(id, { kind: 'mesh' }),
    };
    objects.push(entry);
    return entry;
  }

  function addScatter(id, mesh, material, compact32Buffer, count, opts = {}) {
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const matObj = materials[materialIndex];
    const entry = {
      id,
      pickId: resolveUniquePickId(id, usedPickIds, opts.pickId ?? null),
      mesh,
      materialIndex,
      material: matObj,
      compact32: compact32Buffer,
      records: compact32Buffer,
      buffer: compact32Buffer,
      count,
      boundsRadius: opts.boundsRadius ?? (mesh.bounds?.radius ?? 1.0),
      maxDistance: opts.maxDistance ?? opts.maxDrawDist ?? 0,
      castShadow: opts.castShadow ?? true,
      alphaCutout: opts.alphaCutout ?? opts.alphaCutoff ?? (matObj?.alphaCutout ?? matObj?.alphaCutoff ?? 0),
    };
    scatterLayers.push(entry);
    return entry;
  }

  function addLight(light) {
    lights.push(light);
    return lights.length - 1;
  }

  return {
    environment,
    objects,
    materials,
    scatterLayers,
    lights,
    addMaterial,
    add,
    addScatter,
    addLight,
  };
}
