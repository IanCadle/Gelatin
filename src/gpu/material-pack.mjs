// Colours and material descriptions -> the numbers the shaders read.
import { resolveTextureLayer } from './pbr-baker.mjs';

const srgbToLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
export const clampV = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

// Standard CSS Level 4 named colors (GPU-9)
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
  mediumpurple: 0x9370db, mediumseagreen: 0x3cb371, mediumslateblue: 0x7b68ee, mediumspringgreen: 0x00fa9a,
  mediumturquoise: 0x48d1cc, mediumvioletred: 0xc71585, midnightblue: 0x191970, mintcream: 0xf5fffa, mistyrose: 0xffe4e1,
  moccasin: 0xffe4b5, navajowhite: 0xffdead, navy: 0x000080, oldlace: 0xfdf5e6, olive: 0x808000,
  olivedrab: 0x6b8e23, orange: 0xffa500, orangered: 0xff4500, orchid: 0xda70d6, palegoldenrod: 0xeee8aa,
  palegreen: 0x98fb98, paleturquoise: 0xafeeee, palevioletred: 0xdb7093, papayawhip: 0xffefd5, peachpuff: 0xffdab9,
  peru: 0xcd853f, pink: 0xffc0cb, plum: 0xdda0dd, powderblue: 0xb0e0e6, purple: 0x800080,
  rebeccapurple: 0x663399, red: 0xff0000, rosybrown: 0xbc8f8f, royalblue: 0x4169e1, saddlebrown: 0x8b4513,
  salmon: 0xfa8072, sandybrown: 0xf4a460, seagreen: 0x2e8b57, seashell: 0xfff5ee, sienna: 0xa0522d,
  silver: 0xc0c0c0, skyblue: 0x87ceeb, slateblue: 0x6a5acd, slategray: 0x708090, slategrey: 0x708090,
  snow: 0xfffafa, springgreen: 0x00ff7f, steelblue: 0x4682b4, tan: 0xd2b48c, teal: 0x008080,
  thistle: 0xd8bfd8, tomato: 0xff6347, turquoise: 0x40e0d0, violet: 0xee82ee, wheat: 0xf5deb3,
  white: 0xffffff, whitesmoke: 0xf5f5f5, yellow: 0xffff00, yellowgreen: 0x9acd32,
});

const _warnedColors = new Set();

function hslToRgb(h, s, l) {
  h = ((h % 360) + 360) % 360;
  const c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs(((h / 60) % 2) - 1)), m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return [srgbToLin(clampV(r + m, 0, 1)), srgbToLin(clampV(g + m, 0, 1)), srgbToLin(clampV(b + m, 0, 1))];
}

export function parseColorLinear(input, fallback = [0.75, 0.75, 0.75], allowHdr = false) {
  if (input == null) return fallback;
  if (typeof input === 'object') {
    if (input.length >= 3) {
      let r = input[0] ?? fallback[0], g = input[1] ?? fallback[1], b = input[2] ?? fallback[2];
      if (!allowHdr && (r > 1.01 || g > 1.01 || b > 1.01)) {
        r = srgbToLin(clampV(r, 0, 255) / 255); g = srgbToLin(clampV(g, 0, 255) / 255); b = srgbToLin(clampV(b, 0, 255) / 255);
      }
      return [r, g, b];
    }
    if ('r' in input && 'g' in input && 'b' in input) {
      return parseColorLinear([input.r, input.g, input.b], fallback, allowHdr);
    }
  }
  if (typeof input === 'number' && Number.isFinite(input)) {
    return [srgbToLin(((input >> 16) & 255) / 255), srgbToLin(((input >> 8) & 255) / 255), srgbToLin((input & 255) / 255)];
  }
  if (typeof input === 'string') {
    const raw = input.trim(), lo = raw.toLowerCase();
    if (Object.hasOwn(CSS_COLORS, lo)) {
      const hex = CSS_COLORS[lo];
      return [srgbToLin(((hex >> 16) & 255) / 255), srgbToLin(((hex >> 8) & 255) / 255), srgbToLin((hex & 255) / 255)];
    }
    if (lo.startsWith('0x') && /^0x[0-9a-f]{6}$/.test(lo)) {
      const hex = parseInt(lo.slice(2), 16);
      return [srgbToLin(((hex >> 16) & 255) / 255), srgbToLin(((hex >> 8) & 255) / 255), srgbToLin((hex & 255) / 255)];
    }
    if (raw.charCodeAt(0) === 35 || /^[0-9a-f]{3}$|^[0-9a-f]{4}$|^[0-9a-f]{6}$|^[0-9a-f]{8}$/i.test(raw)) {
      const s = raw.charCodeAt(0) === 35 ? raw.slice(1) : raw;
      if (/^[0-9a-f]+$/i.test(s)) {
        if (s.length === 3 || s.length === 4) {
          return [srgbToLin(parseInt(s[0] + s[0], 16) / 255), srgbToLin(parseInt(s[1] + s[1], 16) / 255), srgbToLin(parseInt(s[2] + s[2], 16) / 255)];
        }
        if (s.length === 6 || s.length === 8) {
          return [srgbToLin(parseInt(s.slice(0, 2), 16) / 255), srgbToLin(parseInt(s.slice(2, 4), 16) / 255), srgbToLin(parseInt(s.slice(4, 6), 16) / 255)];
        }
      }
    }
    const rgbM = /^rgba?\(\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)(?:\s*[,/]\s*[0-9.]+%?)?\s*\)$/.exec(lo);
    if (rgbM) {
      const pCh = (v) => v.endsWith('%') ? clampV(parseFloat(v) / 100, 0, 1) : clampV(parseFloat(v) / 255, 0, 1);
      return [srgbToLin(pCh(rgbM[1])), srgbToLin(pCh(rgbM[2])), srgbToLin(pCh(rgbM[3]))];
    }
    const hslM = /^hsla?\(\s*([+-]?[0-9.]+)(?:deg)?\s*[,\s]\s*([0-9.]+)%\s*[,\s]\s*([0-9.]+)%(?:\s*[,/]\s*[0-9.]+%?)?\s*\)$/.exec(lo);
    if (hslM) {
      return hslToRgb(parseFloat(hslM[1]), clampV(parseFloat(hslM[2]) / 100, 0, 1), clampV(parseFloat(hslM[3]) / 100, 0, 1));
    }
    if (!_warnedColors.has(raw)) {
      _warnedColors.add(raw);
      console.warn(`[Gelatin4] Unrecognized color "${raw}" — using fallback.`);
    }
  }
  return fallback;
}

export function writeColorFast(input, out, i, dr, dg, db, allowHdr) {
  if (input == null) { out[i] = dr; out[i + 1] = dg; out[i + 2] = db; return; }
  if (typeof input === 'object' && input.length >= 3) {
    const r = input[0], g = input[1], b = input[2];
    if (allowHdr || (r <= 1.01 && g <= 1.01 && b <= 1.01)) { out[i] = r; out[i + 1] = g; out[i + 2] = b; return; }
    out[i] = srgbToLin(clampV(r, 0, 255) / 255); out[i + 1] = srgbToLin(clampV(g, 0, 255) / 255); out[i + 2] = srgbToLin(clampV(b, 0, 255) / 255);
    return;
  }
  if (typeof input === 'number' && Number.isFinite(input)) {
    out[i] = srgbToLin(((input >> 16) & 255) / 255); out[i + 1] = srgbToLin(((input >> 8) & 255) / 255); out[i + 2] = srgbToLin((input & 255) / 255);
    return;
  }
  const c = parseColorLinear(input, [dr, dg, db], allowHdr);
  out[i] = c[0]; out[i + 1] = c[1]; out[i + 2] = c[2];
}

function resolveAnisoMode(m) {
  if (!m) return 0;
  if (typeof m === 'number') return m;
  const s = String(m).toLowerCase();
  return (s === 'radial' || s === 'sunburst') ? 1 : (s === 'lathe' || s === 'cylindrical' || s === 'ring') ? 2 : 0;
}

function resolveWrapCode(w) {
  if (w == null) return 0;
  if (w === 33071 || w === 'clamp' || w === 'clamp-to-edge') return 1;
  if (w === 33648 || w === 'mirror' || w === 'mirrored-repeat') return 2;
  return 0;
}

function parseHexAlpha(input) {
  if (typeof input !== 'string') return undefined;
  const s = input.trim().replace(/^#/, '');
  if (/^[0-9a-f]{4}$/i.test(s)) return parseInt(s[3] + s[3], 16) / 255;
  if (/^[0-9a-f]{8}$/i.test(s)) return parseInt(s.slice(6, 8), 16) / 255;
  return undefined;
}

export function packMaterialGpu(desc, out, o = 0, customLayerMap = null) {
  const m = desc || {};
  const colSrc = m.baseColor ?? m.color ?? m.albedo;
  writeColorFast(colSrc, out, o, 0.78, 0.78, 0.78, false);
  const r0 = out[o], g0 = out[o + 1], b0 = out[o + 2];
  out[o + 3] = clampV(m.roughness ?? 0.55, 0.02, 1);
  out[o + 4] = clampV(m.metallic ?? m.metalness ?? 0, 0, 1);
  out[o + 5] = clampV(m.clearcoat ?? 0, 0, 1);
  out[o + 6] = clampV(m.clearcoatRoughness ?? 0.08, 0.02, 1);
  out[o + 7] = Math.max(1, m.ior ?? 1.5);
  const em = m.emissive;
  if (em != null) writeColorFast(em, out, o + 8, 0, 0, 0, true);
  else { const v = m.emissiveTexture != null ? 1 : 0; out[o + 8] = v; out[o + 9] = v; out[o + 10] = v; }
  out[o + 11] = m.emissiveIntensity ?? m.emissiveStrength ?? (em != null || m.emissiveTexture != null ? 1 : 0);

  let flags = ((m.flags ?? 0) | (m._extFlags ?? 0)) & 0xff;
  const isExt = (flags & 1) !== 0;
  if (m.unlit) flags |= 4;
  // GLTF-3: Never fall back to m.layer (render layer name) as a texture name!
  const texRef = m._extLayer ?? m.texture ?? m.textureLayer ?? m.pbrLayer;
  const texLayer = resolveTextureLayer(texRef, customLayerMap);
  const hasProcTex = !isExt && texLayer >= 0;

  // Opacity: pack 12-bit precision into flags bits 8..19 (exact in f32 <= 2^24)
  const arrAlpha = (Array.isArray(m.baseColorFactor) && m.baseColorFactor.length >= 4 ? m.baseColorFactor[3] : undefined)
    ?? (Array.isArray(colSrc) && colSrc.length >= 4 ? colSrc[3] : undefined)
    ?? parseHexAlpha(colSrc);
  const rawOp = m.opacity ?? m.alpha ?? arrAlpha ?? 1;
  const opacity = clampV(Number.isFinite(Number(rawOp)) ? Number(rawOp) : 1, 0, 1);
  if (opacity < 0.9999) {
    flags |= 8 | (Math.round(opacity * 4095) << 8);
  }

  out[o + 12] = texLayer;
  out[o + 13] = Array.isArray(m.uvScale) ? (m.uvScale[0] ?? 1) : (m.uvScale ?? m.tiling ?? 1);
  const tri = m.triplanar;
  out[o + 14] = typeof tri === 'boolean' ? (tri ? 1 : 0) : (m.triplanarWeight ?? tri ?? 0);
  out[o + 15] = m.normalStrength ?? m.bumpStrength ?? m.normalTexture?.scale ?? 1;
  // GPU-31 & GLTF-3: Default edgeWear & cavityDarken to 0 unless procedural texture active or explicitly set
  out[o + 16] = m.edgeWear ?? m.edgeWearStrength ?? m.curvatureWear ?? (hasProcTex ? 0.3 : 0);
  out[o + 17] = m.cavityDarken ?? m.cavityStrength ?? m.cavityAO ?? (hasProcTex ? 0.6 : 0);
  out[o + 18] = m.edgeWearRoughDelta ?? -0.16;
  out[o + 19] = m.aoStrength ?? m.occlusionTexture?.strength ?? (isExt ? 1.0 : 0.85);
  writeColorFast(m.edgeWearColor ?? m.wearColor, out, o + 20, Math.min(1, r0 * 1.32 + 0.1), Math.min(1, g0 * 1.32 + 0.1), Math.min(1, b0 * 1.32 + 0.1), false);
  out[o + 23] = clampV(m.anisotropy ?? 0, -0.95, 0.95);
  out[o + 24] = resolveAnisoMode(m.anisoMode ?? m.brushedMode ?? 0);
  out[o + 25] = m.anisoAngle ?? m.anisoAngleRad ?? 0;
  out[o + 26] = m.shorelineWetness ?? m.wetness ?? 0;
  out[o + 27] = m.moss ?? m.mossTop ?? m.mossAmount ?? 0;
  const trans = clampV(m.transmission ?? 0, 0, 1);
  out[o + 28] = trans;
  out[o + 29] = Math.max(0.001, m.thickness ?? 0.05);
  out[o + 30] = clampV(m.dispersion ?? (trans > 0.1 ? 0.025 : 0), 0, 0.18);
  // GPU-13 & GLTF-1: Read both alphaCutoff and alphaCutout, ignore when alphaMode explicitly !== 'MASK'
  const cutoff = (m.alphaMode && m.alphaMode !== 'MASK') ? 0 : clampV(m.alphaCutoff ?? m.alphaCutout ?? 0, 0, 1);
  out[o + 31] = cutoff;
  // GLTF-14: Support KHR_materials_volume attenuationColor + attenuationDistance -> Beer-Lambert absorption
  let abs = m.absorption ?? m.beerLambert;
  if (abs == null && (m.attenuationColor != null || (m.attenuationDistance != null && Number.isFinite(m.attenuationDistance) && m.attenuationDistance > 0))) {
    const ac = parseColorLinear(m.attenuationColor, [1, 1, 1], false);
    const ad = Number.isFinite(m.attenuationDistance) && m.attenuationDistance > 0 ? m.attenuationDistance : 1e6;
    abs = [-Math.log(Math.max(ac[0], 1e-4)) / ad, -Math.log(Math.max(ac[1], 1e-4)) / ad, -Math.log(Math.max(ac[2], 1e-4)) / ad];
  }
  if (abs != null) writeColorFast(abs, out, o + 32, 0, 0, 0, true);
  else if (trans > 0.1) { out[o + 32] = 0.05; out[o + 33] = 0.025; out[o + 34] = 0.02; }
  else { out[o + 32] = 0; out[o + 33] = 0; out[o + 34] = 0; }
  out[o + 35] = clampV(m.sss ?? m.sssWrap ?? m.subsurface ?? 0, 0, 1);
  out[o + 36] = m.wind ?? m.windAmp ?? 0;
  out[o + 37] = m.windFreq ?? 1.25;
  out[o + 38] = m.doubleSided ? 1 : 0;
  out[o + 39] = flags;
  return out;
}

export function packMaterialExt(desc, out, o = 0) {
  const m = desc || {};
  const xf = m._sharedUvTransform ? null : m.uvTransform ?? m._uvTransform
    ?? m.baseColorTexture?.uvTransform ?? m.baseColorTexture?.extensions?.KHR_texture_transform
    ?? m.albedoTexture?.uvTransform ?? m.normalTexture?.uvTransform ?? m.metallicRoughnessTexture?.uvTransform ?? null;
  const offU = xf?.offset?.[0] ?? m.uvOffset?.[0] ?? 0;
  const offV = xf?.offset?.[1] ?? m.uvOffset?.[1] ?? 0;
  const baseS = Array.isArray(m.uvScale) ? [m.uvScale[0] ?? 1, m.uvScale[1] ?? 1] : [m.uvScale ?? m.tiling ?? 1, m.uvScale ?? m.tiling ?? 1];
  const scaleU = (xf?.scale?.[0] ?? 1) * baseS[0];
  const scaleV = (xf?.scale?.[1] ?? 1) * baseS[1];
  const rot = xf?.rotation ?? m.uvRotation ?? 0;
  const wS = resolveWrapCode(m.wrapS ?? m._wrapS ?? m.baseColorTexture?.wrapS ?? m.baseColorTexture?.sampler?.wrapS);
  const wT = resolveWrapCode(m.wrapT ?? m._wrapT ?? m.baseColorTexture?.wrapT ?? m.baseColorTexture?.sampler?.wrapT);
  out[o] = offU; out[o + 1] = offV; out[o + 2] = scaleU; out[o + 3] = scaleV;
  out[o + 4] = Math.cos(rot); out[o + 5] = Math.sin(rot); out[o + 6] = (wS & 3) | ((wT & 3) << 2); out[o + 7] = 0;
  return out;
}
