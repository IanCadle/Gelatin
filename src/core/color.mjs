// The one colour reader. Everything comes out as linear-light [r, g, b].
import { clamp } from './math.mjs';
import { closestName, tell } from './names.mjs';

export const srgbToLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
export const linearToSrgb = (c) => (c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055);

const CSS_COLORS = /* @__PURE__ */ Object.freeze({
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

const bytes = (n) => [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((c) => srgbToLinear(c / 255));

const hslChannel = (n, h, s, l) => {
  const k = (n + (((h % 360) + 360) % 360) / 30) % 12;
  return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1));
};

// Returns [r, g, b, alpha | null], or null for anything that is not a colour.
function read(input) {
  if (typeof input === 'number') {
    if (!(input >= 0)) return null;
    if (input <= 100 || (!Number.isInteger(input) && input < Infinity)) return [input, input, input, null];
    return input <= 0xffffff ? [...bytes(input), null] : null;
  }
  if (typeof input === 'string') {
    const s = input.trim().toLowerCase();
    if (Object.hasOwn(CSS_COLORS, s)) return [...bytes(CSS_COLORS[s]), null];
    let h = /^(?:#|0x)?([0-9a-f]+)$/.exec(s)?.[1];
    if (h && (h.length === 3 || h.length === 4)) h = h.replace(/./g, '$&$&');
    if (h && (h.length === 6 || h.length === 8)) {
      return [...bytes(parseInt(h.slice(0, 6), 16)), h.length === 8 ? parseInt(h.slice(6), 16) / 255 : null];
    }
    const fn = /^(rgb|hsl)a?\(([^)]*)\)$/.exec(s);
    if (!fn) return null;
    const tok = fn[2].trim().split(/[\s,/]+/);
    if (tok.length < 3 || tok.length > 4 || !tok.every((t) => /^[+-]?(\d+\.?\d*|\.\d+)(%|deg)?$/.test(t))) return null;
    const unit = (t, full) => clamp(parseFloat(t) / (t.endsWith('%') ? 100 : full), 0, 1);
    const alpha = tok.length === 4 ? unit(tok[3], 1) : null;
    if (fn[1] === 'rgb') return [...tok.slice(0, 3).map((t) => srgbToLinear(unit(t, 255))), alpha];
    const hue = parseFloat(tok[0]), sat = unit(tok[1], 100), light = unit(tok[2], 100);
    return [...[0, 8, 4].map((n) => srgbToLinear(hslChannel(n, hue, sat, light))), alpha];
  }
  if (!input || typeof input !== 'object') return null;
  const [r, g, b, a] = input.length >= 3 ? input : [input.r, input.g, input.b, input.a];
  if (![r, g, b].every((c) => Number.isFinite(c) && c >= 0)) return null;
  return [r, g, b, Number.isFinite(a) ? clamp(a, 0, 1) : null];
}

/**
 * Read any colour as linear [r, g, b].
 *
 * - Strings are sRGB: '#rgb', '#rgba', '#rrggbb', '#rrggbbaa', '0xrrggbb', CSS names, 'rgb()', 'hsl()'.
 * - Arrays, typed arrays and {r, g, b} are linear light. 1 is full reflectance; above 1 is brightness, never a 0..255 byte.
 * - A number from 0 to 100, or any fraction, is that much linear grey light (so `emissive: 2` and `2.5` both glow).
 *   A whole number from 101 to 0xffffff is an sRGB 0xRRGGBB code. Whole numbers from 16 to 100 warn: they are more often a code
 *   such as 0x000033 than a brightness.
 * - null and undefined give `fallback` quietly. Anything else (NaN, negatives, unknown words) gives `fallback` and one warning.
 */
export function parseColorLinear(input, fallback = null, where = 'color') {
  if (input == null) return fallback;
  const c = read(input);
  if (c) {
    // 0x000033 is the number 51, so the zero-padded codes cannot be told from a brightness. Nobody lights a scene by 16 or more.
    if (Number.isInteger(input) && input >= 16 && input <= 100) {
      tell(where, 'AMBIGUOUS_COLOR', `${input} is read as ${input} times white. For the colour code write "#${input.toString(16).padStart(6, '0')}"; for that much light write [${input}, ${input}, ${input}].`);
    }
    return c.slice(0, 3);
  }
  const near = typeof input === 'string' ? closestName(input, Object.keys(CSS_COLORS)) : null;
  const shown = typeof input === 'object' ? `[${Array.from(input)}]` : typeof input === 'string' ? `"${input}"` : String(input);
  tell(where, 'INVALID_COLOR', `${shown} is not a colour.${near ? ` Did you mean "${near}"?` : ''}`);
  return fallback;
}

/** Warn when a surface colour reflects more light than falls on it, which is nearly always 0..255 bytes. Names the fix. */
export function warnAboveWhite(linear, input, where) {
  if (!linear.some((v) => v > 1) || (Number.isInteger(input) && input >= 16)) return; // the second case was already reported
  tell(where, 'RANGE', `[${linear}] is above 1, brighter than white. Arrays are linear 0..1; write bytes as "rgb(255 128 0)" or "#ff8000".`);
}

/** The alpha a colour carries ('#rrggbbaa', 'rgb(r g b / a)', [r, g, b, a]), or null when it has none. */
export const parseColorAlpha = (input) => read(input)?.[3] ?? null;
