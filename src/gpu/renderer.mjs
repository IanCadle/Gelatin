// @gelatin/engine/gpu/renderer — WebGpuCinemaRenderer (Baseline WebGPU 1.0)
import {
  VERTEX_STRIDE_FLOATS, VERTEX_STRIDE_BYTES, RENDER_INSTANCE_BYTES, COMPACT_SCATTER_BYTES,
  vec3, mat4, computeBounds, transformBounds, packSceneV2, packCompactScatter, stablePickId,
} from '../core/index.mjs';
import {
  bakeProceduralMaterialArrays, resolveTextureLayer, resolveExternalTexSource,
  createExternalMaterialArrays, extractFieldUniforms, PBR_BASE_LAYER_COUNT,
} from './pbr-baker.mjs';
import { createDefaultHdriFallback, createHdriEnvironment } from './hdri.mjs';
import {
  FRAME_UNIFORM_BYTES, MATERIAL_GPU_BYTES, CULL_UNIFORM_BYTES, BLOOM_UNIFORM_BYTES,
  SSAO_BLUR_UNIFORM_BYTES, SKIN_META_BYTES, MAX_CLUSTER_LIGHTS, CLUSTER_COUNT, CLUSTER_MAX_LIGHTS,
  AOV_MODES, ENV_MODES, SHADOW_WGSL, SHADOW_SKINNED_WGSL, SHADOW_SCATTER_WGSL, SKY_WGSL,
  PBR_MESH_WGSL, PBR_MESH_SKINNED_WGSL, PBR_SCATTER_WGSL, WATER_WGSL, GLASS_WGSL, GLASS_SKINNED_WGSL,
  CLUSTER_LIGHTS_WGSL, CULL_COMPUTE_WGSL, DEPTH_RESOLVE_WGSL, SSAO_GEN_WGSL, SSAO_BLUR_WGSL,
  SSR_WGSL, TAA_WGSL, BLOOM_WGSL, COMPOSITE_AGX_WGSL, PICK_MESH_WGSL, PICK_SKINNED_WGSL, PICK_SCATTER_WGSL,
  buildCustomFieldPbrWgsl,
} from './shaders.mjs';

const HALTON_X = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625, 0.3125, 0.8125, 0.1875, 0.6875, 0.4375, 0.9375, 0.03125];
const HALTON_Y = [0.333333, 0.666667, 0.111111, 0.444444, 0.777778, 0.222222, 0.555556, 0.888889, 0.037037, 0.37037, 0.703704, 0.148148, 0.481481, 0.814815, 0.259259, 0.592593];

const MAX_U_LIGHTS = 8;
const MAX_LOCAL_SHADOWS = 12;
const LOCAL_SHADOW_SIZE = 512;
const SKIN_VB_BYTES = 24;
const MAT_EXT_FLOATS = 8;
const MAT_EXT_BYTES = 32;

const VB_STD = Object.freeze({
  arrayStride: VERTEX_STRIDE_BYTES, stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x2' },
    { shaderLocation: 3, offset: 32, format: 'float32x4' },
  ],
});
const VB_COL = Object.freeze({
  arrayStride: 4, stepMode: 'vertex',
  attributes: [{ shaderLocation: 4, offset: 0, format: 'unorm8x4' }],
});
const VB_SKIN = Object.freeze({
  arrayStride: SKIN_VB_BYTES, stepMode: 'vertex',
  attributes: [
    { shaderLocation: 4, offset: 0, format: 'uint16x4' },
    { shaderLocation: 5, offset: 8, format: 'float32x4' },
  ],
});
const VB_COL_SK = Object.freeze({
  arrayStride: 4, stepMode: 'vertex',
  attributes: [{ shaderLocation: 6, offset: 0, format: 'unorm8x4' }],
});

const srgbToLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const clampV = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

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

function writeColorFast(input, out, i, dr, dg, db, allowHdr) {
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

function packMaterialExt(desc, out, o = 0) {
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

const sunDirFromAngles = (el, az) => {
  const e = el * (Math.PI / 180), a = az * (Math.PI / 180), ce = Math.cos(e);
  return vec3.normalize([ce * Math.sin(a), Math.sin(e), ce * Math.cos(a)]);
};

const BOXES = [
  { dir: [0.22, 0.92, 0.32], color: [1, 0.98, 0.95], intensity: 3.4, width: 0.34 },
  { dir: [-0.82, 0.38, -0.42], color: [0.76, 0.88, 1], intensity: 2.6, width: 0.22 },
  { dir: [0.78, 0.26, -0.56], color: [1, 0.88, 0.74], intensity: 1.8, width: 0.3 },
];

const mkEnv = (mode, sunElevation, sunAzimuth, sunColor, sunIntensity, ambientIntensity, skyZenith, skyHorizon, groundColor, cloudCoverage, fogDensity, fogHeightFalloff, waterLevel, windSpeed, windDir, exposure, bloomStrength, bloomThreshold, vignette, shadowStrength) => ({
  mode, sunElevation, sunAzimuth, sunColor, sunIntensity, ambientIntensity, skyZenith, skyHorizon, groundColor,
  cloudCoverage, fogDensity, fogHeightFalloff, waterLevel, windSpeed, windDir, exposure, bloomStrength, bloomThreshold, vignette, shadowStrength, softboxes: BOXES,
});

export const ENVIRONMENT_PRESETS = Object.freeze({
  coastal: mkEnv(ENV_MODES.coastal, 28, 42, [1, 0.9, 0.74], 4.2, 0.95, [0.065, 0.22, 0.56], [0.58, 0.74, 0.88], [0.1, 0.16, 0.22], 0.42, 0.0022, 0.035, 0, 8.5, [0.85, 0.52], 1.08, 0.22, 1.15, 0.1, 1),
  outdoor: mkEnv(ENV_MODES.coastal, 44, 50, [1, 0.94, 0.84], 3.8, 0.88, [0.09, 0.26, 0.62], [0.62, 0.76, 0.90], [0.16, 0.16, 0.14], 0.32, 0.002, 0.03, -1000, 6.0, [0.85, 0.52], 1.05, 0.2, 1.15, 0.08, 1),
  dusk: mkEnv(ENV_MODES.dusk, 6.5, 245, [1, 0.46, 0.18], 3.1, 0.72, [0.045, 0.075, 0.22], [0.88, 0.42, 0.22], [0.05, 0.07, 0.12], 0.52, 0.0036, 0.04, 0, 10.5, [0.78, 0.62], 1.12, 0.3, 1, 0.14, 0.95),
  sunset: mkEnv(ENV_MODES.dusk, 10, 255, [1, 0.54, 0.22], 3.6, 0.68, [0.08, 0.12, 0.32], [0.94, 0.48, 0.24], [0.12, 0.09, 0.08], 0.44, 0.0032, 0.038, -1000, 7.0, [0.9, 0.43], 1.08, 0.28, 1.05, 0.12, 0.95),
  dawn: mkEnv(ENV_MODES.dawn, 11, 85, [1, 0.68, 0.44], 3.4, 0.85, [0.09, 0.18, 0.42], [0.86, 0.62, 0.54], [0.09, 0.12, 0.16], 0.38, 0.0032, 0.045, 0, 6, [0.86, 0.5], 1.08, 0.24, 1.05, 0.11, 0.95),
  night: mkEnv(ENV_MODES.night, 32, 210, [0.46, 0.62, 0.92], 0.65, 0.36, [0.008, 0.016, 0.048], [0.032, 0.055, 0.11], [0.01, 0.02, 0.04], 0.28, 0.0028, 0.035, 0, 7.5, [0.82, 0.57], 1.25, 0.34, 0.85, 0.16, 0.85),
  alpine: mkEnv(ENV_MODES.alpine, 42, 135, [1, 0.96, 0.9], 4.8, 1.05, [0.04, 0.16, 0.52], [0.56, 0.78, 0.96], [0.16, 0.18, 0.2], 0.25, 0.0014, 0.025, 0, 6.5, [0.9, 0.43], 1.02, 0.18, 1.25, 0.08, 1),
  overcast: mkEnv(ENV_MODES.coastal, 52, 35, [0.92, 0.94, 0.98], 1.8, 1.05, [0.34, 0.38, 0.44], [0.62, 0.66, 0.71], [0.2, 0.2, 0.2], 0.92, 0.0045, 0.03, -1000, 6.5, [0.6, 0.8], 1.04, 0.12, 1.3, 0.08, 0.65),
  studio: mkEnv(ENV_MODES.studio, 55, 35, [1, 0.98, 0.95], 1.65, 0.85, [0.02, 0.024, 0.032], [0.048, 0.055, 0.072], [0.015, 0.018, 0.024], 0, 0, 0.01, -1000, 0, [1, 0], 1.15, 0.22, 1.15, 0.12, 0.85),
});

const KNOWN_ENV_KEYS = new Set([
  'preset', 'mode', 'modeName', 'sunDir', 'sunDirection', 'sunElevation', 'sunAzimuth', 'sunColor',
  'sunIntensity', 'sunPower', 'ambientIntensity', 'skyZenith', 'zenithColor', 'skyHorizon', 'horizonColor',
  'groundColor', 'fogColor', 'cloudCoverage', 'fogDensity', 'fogHeightFalloff', 'waterLevel', 'windSpeed',
  'windStrength', 'wind', 'windDir', 'windDirection', 'exposure', 'bloomStrength', 'bloomIntensity',
  'bloomThreshold', 'vignette', 'shadowStrength', 'shadowRange', 'ssaoStrength', 'ssgiStrength', 'ssaoRadius',
  'ssrStrength', 'hdri', 'hdriIntensity', 'hdriRotation', 'hdriBackground', 'softboxes', 'lights', 'cyclorama',
  'intensity', 'rotation', 'background', 'size', 'mipCount', 'samples', 'irradianceSamples',
]);

const KNOWN_INIT_KEYS = new Set([
  'quality', 'shadowSize', 'softwareMaxDim', 'environment', 'antialias', 'powerPreference',
  'extraFieldMaterials', 'msaa', 'ssao', 'ssgi', 'ssr', 'taa', 'shadows', 'pbrTexSize', 'pbrLayers',
  'preserveDrawingBuffer', 'prewarmPipelines', 'gpu', 'alphaMode', 'width', 'height', 'onDeviceLost',
  'onDeviceRestored', 'picking', 'debug', 'maxDpr',
]);

const BLEND = {
  additive: { color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } },
  alpha: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
  premultiplied: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
};
const resBlend = (b) => (!b || b === 'none' ? undefined : typeof b === 'object' ? b : BLEND[b]);

export function extractReversedZFrustumPlanes(vp, out) {
  const wp = (i, a, b, c, d) => {
    const iv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out[o] = a * iv; out[o + 1] = b * iv; out[o + 2] = c * iv; out[o + 3] = d * iv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  wp(4, vp[2], vp[6], vp[10], vp[14]);
  wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
}

function perspective01(fovY, aspect, near, far, out) {
  const f = 1 / Math.tan(fovY * 0.5), nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect; out[5] = f; out[10] = far * nf; out[11] = -1; out[14] = near * far * nf;
  return out;
}

function det3RowMajor(r00, r01, r02, r10, r11, r12, r20, r21, r22) {
  return r00 * (r11 * r22 - r12 * r21) - r01 * (r10 * r22 - r12 * r20) + r02 * (r10 * r21 - r11 * r20);
}

function det3ColMajor(m) {
  return m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]);
}

function packVertexColors(mesh, dstU8, baseVert, vertCount) {
  const cols = mesh?.colors ?? mesh?.color;
  if (!cols || !cols.length) {
    dstU8.fill(255, baseVert * 4, (baseVert + vertCount) * 4);
    return;
  }
  const stride = cols.length >= vertCount * 4 ? 4 : 3;
  for (let v = 0; v < vertCount; v++) {
    const s = v * stride, d = (baseVert + v) * 4;
    dstU8[d] = clampV(Math.round((cols[s] ?? 1) * 255), 0, 255);
    dstU8[d + 1] = clampV(Math.round((cols[s + 1] ?? 1) * 255), 0, 255);
    dstU8[d + 2] = clampV(Math.round((cols[s + 2] ?? 1) * 255), 0, 255);
    dstU8[d + 3] = stride === 4 ? clampV(Math.round((cols[s + 3] ?? 1) * 255), 0, 255) : 255;
  }
}

function fillFieldUniformBuf(fields, overrides, outF32) {
  outF32.fill(0);
  const ov = overrides || {};
  for (let k = 0; k < Math.min(fields.length, 16); k++) {
    const fl = fields[k];
    const val = ov[fl.name] !== undefined ? ov[fl.name] : (ov[fl.wgslField] !== undefined ? ov[fl.wgslField] : fl.defaultValue);
    const o = k * 4;
    if (fl.type === 'bool') outF32[o] = val ? 1 : 0;
    else if (fl.type === 'f32') outF32[o] = Number(Array.isArray(val) ? val[0] : (val ?? 0)) || 0;
    else if (Array.isArray(val) || ArrayBuffer.isView(val)) {
      outF32[o] = Number(val[0] ?? 0) || 0; outF32[o + 1] = Number(val[1] ?? 0) || 0;
      outF32[o + 2] = Number(val[2] ?? 0) || 0; outF32[o + 3] = Number(val[3] ?? 0) || 0;
    } else if (typeof val === 'number') {
      outF32[o] = outF32[o + 1] = outF32[o + 2] = outF32[o + 3] = val;
    }
  }
}

const destroyAll = (l) => { for (const x of l) try { x?.destroy?.(); } catch {} };

const CUBE_FACES = [
  [[1, 0, 0], [0, 1, 0]], [[-1, 0, 0], [0, 1, 0]],
  [[0, 1, 0], [0, 0, -1]], [[0, -1, 0], [0, 0, 1]],
  [[0, 0, 1], [0, 1, 0]], [[0, 0, -1], [0, 1, 0]],
];

export class WebGpuCinemaRenderer {
  constructor(opts = {}) {
    this.opts = opts;
    this.swapFormat = 'bgra8unorm';
    this.width = this.height = 1;
    this.initialized = this.disposed = false;
    this._ownsDevice = false;
    this._deviceLost = false;
    this._recovering = false;
    this._msaa = (opts.antialias === false || opts.msaa === 1) ? 1 : 4;
    this._ssao = opts.ssao !== false;
    this._ssgi = opts.ssgi !== false;
    this._ssr = opts.ssr === true;
    this._taa = opts.taa === true;
    this._shadows = opts.shadows !== false;
    this._shSz = Math.max(256, Number(opts.shadowSize) || 1536);
    this._rt = {}; this._bgl = {}; this._pl = {}; this._pipelines = {}; this._bg = {};
    this._compByFmt = new Map();
    this._sGen = 0; this._texP = Promise.resolve();
    this._texCache = new Map();
    this._loadErrors = [];
    this._hdriFallback = null; this._hdriEnv = null; this._hdriP = Promise.resolve(); this._hdriGen = 0;
    this._hdriIntensity = 1; this._hdriRotation = 0; this._hdriBg = true; this._lastHdri = null;
    this._taaReset = true; this._taaIdx = 0; this._prevDepthValid = false; this._extDepthReq = 0;
    this._prevVpM = new Float32Array(16); this._unjitVpM = new Float32Array(16); this._hasPrevVp = false;
    this._skins = []; this._skinIdMap = new Map(); this._mMap = new Map(); this._cfp = new Map();
    this._cfUnis = new Map();
    this._scene = null; this._objects = []; this._trsCache = []; this._objRadii = []; this._objBoundsLocal = [];
    this._objIdToIdx = new Map(); this._matIdToIdx = new Map(); this._items = [];
    this._mCache = []; this._slices = []; this._meshToSlice = new WeakMap(); this._freeSlots = []; this._freeMatSlots = [];
    this._scatterLayers = []; this._centers = [];
    this._idMap = new Map(); this._idxMap = new Map();
    this._shBnd = { center: [0, 0, 0], radius: 35 }; this._lastFarR = 35;
    this._cp = new Map(); this._rp = new Map(); this._sp = new Map(); this._pkp = new Map();
    this._savedPassDescs = { cp: new Map(), rp: new Map(), sp: new Map(), pkp: new Map() };
    this._pickQueue = Promise.resolve();
    this._bO = []; this._bOCW = []; this._bC = []; this._bCCW = []; this._bW = [];
    this._bLine = []; this._bLineStrip = []; this._bPoint = [];
    this._bSO = []; this._bSOCW = []; this._bSC = [];
    this._bPO = []; this._bPOCW = []; this._bPC = [];
    this._dSO = []; this._dSOCW = []; this._dSC = []; this._dSCCW = [];
    this._dSPO = []; this._dSPOCW = []; this._dSPC = [];
    this._dCF = []; this._dG = []; this._dB = [];
    this._env = { ...ENVIRONMENT_PRESETS.coastal, sunDir: sunDirFromAngles(28, 42) };
    this._lights = []; this._lCnt = 0; this._lDirty = true;
    this._lSt = new Float32Array(MAX_CLUSTER_LIGHTS * 16);
    this._localShJobs = []; this._localShMats = new Float32Array(MAX_LOCAL_SHADOWS * 16);
    this._aovMode = AOV_MODES.beauty;
    this._fi = this._lt = 0;
    this._fBuf = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._fF = new Float32Array(this._fBuf); this._fU = new Uint32Array(this._fBuf);
    this._mSt = new Float32Array(MATERIAL_GPU_BYTES / 4); this._mExtSt = new Float32Array(MAT_EXT_FLOATS);
    this._rSt = new Float32Array(12);
    this._cBuf = new ArrayBuffer(CULL_UNIFORM_BYTES);
    this._cF = new Float32Array(this._cBuf); this._cU = new Uint32Array(this._cBuf);
    this._bSt = new ArrayBuffer(5 * 256); this._sbSt = new ArrayBuffer(512);
    this._mwBuf = new ArrayBuffer(SKIN_META_BYTES);
    this._mwF = new Float32Array(this._mwBuf); this._mwU = new Uint32Array(this._mwBuf);
    this._vM = new Float32Array(16); this._pM = new Float32Array(16); this._vpM = new Float32Array(16);
    this._ivpM = new Float32Array(16); this._svM = new Float32Array(16); this._spM = new Float32Array(16);
    this._s0M = new Float32Array(16); this._s1M = new Float32Array(16); this._tM = new Float32Array(16);
    this._frustumPlanes = new Float32Array(24);
    this._shPlanes = [new Float32Array(24), new Float32Array(24)];
    this._ft = new Float32Array(60); this._ftC = this._ftN = this._ftS = 0;
    this._vS = this._vR = this._vP = 0;
    this._telemetry = {
      backend: 'webgpu', fps: 0, frameMsP50: 0, frameMsP95: 0, cpuSubmitMs: 0,
      drawCalls: 0, triangles: 0, totalInstances: 0, culledInstances: 0, customPasses: 0,
      vramEstimateMB: 0, aovMode: 'beauty', msaa: this._msaa, ssao: this._ssao, ssgi: this._ssgi,
      ssr: this._ssr, taa: this._taa, hdri: false, shadowCascades: 2,
    };
  }

  _buf(size, usage, data) { const b = this.device.createBuffer({ size: Math.max(4, Math.ceil(size / 4) * 4), usage }); if (data) this.device.queue.writeBuffer(b, 0, data); return b; }
  _tex(w, h, format, usage, sampleCount = 1, layers = 1) { return this.device.createTexture({ size: [w, h, layers], format, sampleCount, usage }); }
  _bgOf(layout, res) { return this.device.createBindGroup({ layout, entries: res.map((resource, binding) => ({ binding, resource })) }); }

  capabilities() {
    return {
      backend: 'webgpu', instancing: true, shadows: true, shadowCascades: 2, shadowSize: this._shSz,
      msaa: this._msaa, ssao: this._ssao, ssgi: this._ssgi, ssr: true, taa: true, hdri: true,
      computePasses: true, skinning: true, liveFieldMaterials: true, clusteredLighting: true,
      maxLights: MAX_CLUSTER_LIGHTS, externalTextures: true, autoInstancing: true, aovModes: Object.keys(AOV_MODES),
      spotShadows: true, pointShadows: true, alphaBlend: true, renderTarget: true, viewports: true,
    };
  }

  getMainSceneBindGroupLayout() { return this._bgl?.mainScene ?? null; }
  getMainSceneBindGroup() { return this._bg?.mainScene ?? null; }
  getFrameBuffer() { return this._frameBuffer ?? null; }
  getMsaaCount() { return this._msaa; }
  whenTexturesReady() { return this._texP ?? Promise.resolve(); }
  whenHdriReady() { return this._hdriP ?? Promise.resolve(); }
  getLoadErrors() { return this._loadErrors.slice(); }
  requestDepthResolve(enable = true) { this._extDepthReq = Math.max(0, this._extDepthReq + (enable ? 1 : -1)); }
  getResolvedDepthView() { return this._rt?.odv ?? null; }
  getPrevViewProj() { return this._prevVpM; }
  hasValidPrevDepth() { return Boolean(this._prevDepthValid && this._rt?.odv); }
  resetTAA() { this._taaReset = true; }

  expandShadowBounds(center, radius) {
    if (!center || !Number.isFinite(radius) || radius <= 0 || !Number.isFinite(center[0]) || !Number.isFinite(center[1]) || !Number.isFinite(center[2])) return;
    if (!this._shBndCustom) {
      this._shBnd = { center: [center[0], center[1], center[2]], radius: Math.max(0.05, radius) };
      this._shBndCustom = true; return;
    }
    const a = this._shBnd, dx = center[0] - a.center[0], dy = center[1] - a.center[1], dz = center[2] - a.center[2];
    const d = Math.hypot(dx, dy, dz);
    if (d + radius <= a.radius) return;
    if (d + a.radius <= radius) { a.center = [center[0], center[1], center[2]]; a.radius = radius; return; }
    const nr = (d + a.radius + radius) * 0.5, t = d > 1e-6 ? (nr - a.radius) / d : 0;
    a.center = [a.center[0] + dx * t, a.center[1] + dy * t, a.center[2] + dz * t];
    a.radius = nr;
  }

  setTAA(enabled) {
    const next = Boolean(enabled);
    if (next === this._taa) return Promise.resolve();
    this._taa = next; this._taaReset = true; this._telemetry.taa = next;
    if (next && this.device) {
      this._ensurePostRt(); this._rebuildBgs();
      return this._ensurePipes(this._msaa > 1 ? ['taa', 'dRes'] : ['taa']);
    }
    return Promise.resolve();
  }

  setSSR(enabled, strength) {
    const next = Boolean(enabled);
    if (strength !== undefined) this._env.ssrStrength = Number(strength);
    if (next === this._ssr) return Promise.resolve();
    this._ssr = next; this._telemetry.ssr = next;
    if (next && this.device) {
      this._ensurePostRt(); this._rebuildBgs();
      return this._ensurePipes(this._msaa > 1 ? ['ssr', 'dRes'] : ['ssr']);
    }
    return Promise.resolve();
  }

  setHDRI(source, opts = {}) {
    const gen = ++this._hdriGen;
    if (opts.hdriIntensity !== undefined) this._hdriIntensity = Number(opts.hdriIntensity);
    else if (opts.intensity !== undefined) this._hdriIntensity = Number(opts.intensity);
    if (opts.hdriRotation !== undefined) this._hdriRotation = Number(opts.hdriRotation);
    else if (opts.rotation !== undefined) this._hdriRotation = Number(opts.rotation);
    if (opts.hdriBackground !== undefined) this._hdriBg = Boolean(opts.hdriBackground);
    else if (opts.background !== undefined) this._hdriBg = Boolean(opts.background);
    if (!source) {
      this._lastHdri = null;
      try { this._hdriEnv?.destroy(); } catch {}
      this._hdriEnv = null; this._telemetry.hdri = false;
      this._rebuildBgs(); return (this._hdriP = Promise.resolve(null));
    }
    this._lastHdri = { source, opts: { ...opts } };
    if (!this.device) { this._pendingHdri = { source, opts }; return (this._hdriP = Promise.resolve(null)); }
    this._hdriP = createHdriEnvironment(this.device, source, { keepBg: true, ...opts }).then((env) => {
      if (this.disposed || gen !== this._hdriGen) { try { env?.destroy(); } catch {} return null; }
      try { this._hdriEnv?.destroy(); } catch {}
      this._hdriEnv = env; this._telemetry.hdri = true;
      this._rebuildBgs(); this._taaReset = true;
      return env;
    }).catch((e) => { console.warn('[Gelatin4] HDRI load failed:', e); return null; });
    return this._hdriP;
  }

  async init(canvas, opts = {}) {
    if (this.initialized) return this._initInfo;
    if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU unavailable');
    this.canvas = canvas; this.opts = { ...this.opts, ...opts };
    for (const k of Object.keys(this.opts)) {
      if (!KNOWN_INIT_KEYS.has(k) && this.opts[k] !== undefined) console.warn(`[Gelatin4] Unknown WebGPU renderer option "${k}" ignored.`);
    }
    this._msaa = (this.opts.antialias === false || this.opts.msaa === 1) ? 1 : 4;
    this._ssao = this.opts.ssao !== false; this._ssgi = this.opts.ssgi !== false;
    this._ssr = this.opts.ssr === true; this._taa = this.opts.taa === true;
    this._shadows = this.opts.shadows !== false;
    this._inFlight = 0; this._benchMode = false; this._deviceLost = false;
    this._telemetry.msaa = this._msaa; this._telemetry.ssao = this._ssao; this._telemetry.ssgi = this._ssgi;
    this._telemetry.ssr = this._ssr; this._telemetry.taa = this._taa;

    const preGpu = this.opts.gpu ? await this.opts.gpu : null;
    if (preGpu?.adapter && preGpu?.device) {
      this.adapter = preGpu.adapter; this.device = preGpu.device; this._ownsDevice = false;
    } else {
      const isWin = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
      this.adapter = (await navigator.gpu.requestAdapter(isWin ? undefined : { powerPreference: this.opts.powerPreference ?? 'high-performance' }))
        ?? (isWin ? null : await navigator.gpu.requestAdapter());
      if (!this.adapter) throw new Error('No WebGPU adapter');
      const al = this.adapter.limits, reqLimits = {};
      if (al?.maxTextureArrayLayers > 256) reqLimits.maxTextureArrayLayers = Math.min(2048, al.maxTextureArrayLayers);
      if (al?.maxTextureDimension2D > 8192) reqLimits.maxTextureDimension2D = Math.min(8192, al.maxTextureDimension2D);
      if (al?.maxStorageBufferBindingSize > 134217728) reqLimits.maxStorageBufferBindingSize = Math.min(1073741824, al.maxStorageBufferBindingSize);
      if (al?.maxBufferSize > 268435456) reqLimits.maxBufferSize = Math.min(2147483648, al.maxBufferSize);
      this.device = await this.adapter.requestDevice(Object.keys(reqLimits).length ? { requiredLimits: reqLimits } : {});
      this._ownsDevice = true;
    }
    const devRef = this.device;
    devRef.lost.then((info) => {
      if (this.disposed || this.device !== devRef) return;
      this._deviceLost = true; this.initialized = false;
      console.warn('[Gelatin4] WebGPU device lost:', info.reason, info.message);
      this.opts.onDeviceLost?.(info);
      this._recoverDevice();
    });

    const maxDim = this.device.limits?.maxTextureDimension2D ?? 8192;
    if (this._shadows) {
      const reqSh = Number(this.opts.shadowSize);
      const rawSh = Number.isFinite(reqSh) && reqSh > 0 ? reqSh : 1536;
      if (rawSh > maxDim) console.warn(`[Gelatin4] shadowSize ${rawSh} exceeds device maxTextureDimension2D (${maxDim}); clamping.`);
      this._shSz = clampV(rawSh, 256, maxDim);
    } else this._shSz = 64;

    this.context = canvas.getContext('webgpu');
    if (!this.context) throw new Error('No WebGPU context');
    this.swapFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.swapFormat, alphaMode: this.opts.alphaMode ?? 'opaque' });

    const bakeP = bakeProceduralMaterialArrays(this.device, this.opts.extraFieldMaterials ?? [], {
      size: this.opts.pbrTexSize, layers: this.opts.pbrLayers,
    });
    this._hdriFallback = createDefaultHdriFallback(this.device);

    const d = this.device, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this._sRep = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 });
    this._sClm = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this._sCmp = d.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    this._frameBuffer = this._buf(FRAME_UNIFORM_BYTES, U);
    const cd = new ArrayBuffer((2 + MAX_LOCAL_SHADOWS) * 256);
    for (let s = 0; s < 2 + MAX_LOCAL_SHADOWS; s++) new Uint32Array(cd, s * 256, 1)[0] = s;
    this._cUbf = this._buf(cd.byteLength, U, cd);
    this._sbUbf = this._buf(512, U); this._bUbf = this._buf(5 * 256, U);
    this._localShMatBuf = this._buf(MAX_LOCAL_SHADOWS * 64, U);
    this._dum = [this._buf(RENDER_INSTANCE_BYTES, S), this._buf(32, S)];
    this._dumVCol = this._buf(4, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, new Uint8Array([255, 255, 255, 255]));
    const mkDumArr = (rgba) => {
      const t = d.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture: t }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      return { t, v: t.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1 }) };
    };
    this._dumExtA = mkDumArr([255, 255, 255, 255]);
    this._dumExtN = mkDumArr([128, 128, 255, 255]);
    this._dumExtO = mkDumArr([255, 255, 255, 255]);
    this._ptShDummy = this._tex(1, 1, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, 1);
    this._ptShDummyV = this._ptShDummy.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1 });
    this._ptShT = null; this._ptShAV = null; this._ptShLV = null;

    this._clL = this._buf(MAX_CLUSTER_LIGHTS * 64, S);
    this._clG = this._buf(CLUSTER_COUNT * 8, GPUBufferUsage.STORAGE);
    this._clI = this._buf(CLUSTER_COUNT * CLUSTER_MAX_LIGHTS * 4, GPUBufferUsage.STORAGE);

    this._shT = this._tex(this._shSz, this._shSz, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, 2);
    this._shAV = this._shT.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 2 });
    this._shLV = [0, 1].map((l) => this._shT.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }));

    this._mkBgls();
    this._initPipeDefs();
    const boot = ['sky', 'pO', 'bBr', 'bDn', 'bUp', 'comp'];
    if (this._shadows) boot.push('shO');
    if (this._msaa > 1 && (this._ssao || this._ssgi || this._ssr || this._taa)) boot.push('dRes');
    if (this._ssao || this._ssgi) boot.push('sGen', 'sBlr');
    if (this._ssr) boot.push('ssr');
    if (this._taa) boot.push('taa');
    if (Array.isArray(this.opts.prewarmPipelines)) for (const k of this.opts.prewarmPipelines) if (!boot.includes(k)) boot.push(k);
    const [baker] = await Promise.all([bakeP, this._ensurePipes(boot)]);
    this.pbrBaker = baker;
    this._vP = Math.round(3 * baker.size * baker.size * 4 * 1.334 * this.pbrBaker.layerCount);
    packMaterialGpu({}, this._mSt, 0, this.pbrBaker.customLayerMap);
    packMaterialExt({}, this._mExtSt, 0);
    this._materialBuffer = this._buf(MATERIAL_GPU_BYTES, S | GPUBufferUsage.COPY_SRC, this._mSt);
    this._matExtBuffer = this._buf(MAT_EXT_BYTES, S | GPUBufferUsage.COPY_SRC, this._mExtSt);
    this._matCap = 1;
    this._mCache = [{}];
    this.resize(Math.max(1, opts.width ?? canvas.width ?? canvas.clientWidth ?? 1280), Math.max(1, opts.height ?? canvas.height ?? canvas.clientHeight ?? 720));
    if (this._pendingHdri) { const ph = this._pendingHdri; this._pendingHdri = null; this.setHDRI(ph.source, ph.opts); }
    else if (this.opts.environment?.hdri) this.setHDRI(this.opts.environment.hdri, this.opts.environment);
    this.initialized = true; this._updVram();
    return (this._initInfo = {
      backend: 'webgpu', swapFormat: this.swapFormat, bakeTimeMs: this.pbrBaker.bakeTimeMs,
      materialLayers: this.pbrBaker.layerCount, msaa: this._msaa, ssao: this._ssao, ssgi: this._ssgi,
      shadowCascades: 2, adapterInfo: this.adapter.info ?? null,
    });
  }

  async _recoverDevice() {
    if (this._recovering || this.disposed || !this.canvas) return;
    this._recovering = true;
    const saved = {
      scene: this._scene, env: { ...this._env }, lights: this._lights.slice(),
      hdri: this._lastHdri, w: this.width, h: this.height, aov: this._aovMode, cam: this._lastCam,
      cp: [...this._savedPassDescs.cp.values()], rp: [...this._savedPassDescs.rp.values()],
      sp: [...this._savedPassDescs.sp.values()], pkp: [...this._savedPassDescs.pkp.values()],
    };
    try {
      this._freeScene(); this._freeRt(); this._cfp.clear(); this._compByFmt.clear();
      for (const bm of this._texCache.values()) try { bm?.close?.(); } catch {}
      this._texCache.clear();
      this._pipelines = {}; this._pPend?.clear(); this._bg = {};
      this.pbrBaker = null; this._hdriEnv = null; this._hdriFallback = null;
      this._ptShT = this._ptShAV = this._ptShLV = this._pkRB = null;
      this.opts = { ...this.opts, gpu: null };
      this.device = this.adapter = null;
      await this.init(this.canvas, { width: saved.w, height: saved.h });
      if (this.disposed) return;
      this.setAOVMode(saved.aov);
      this.setEnvironment(saved.env);
      if (saved.scene) { await this.setScene(saved.scene); await this.whenTexturesReady(); }
      if (saved.lights.length) this.setLights(saved.lights);
      if (saved.hdri) await this.setHDRI(saved.hdri.source, saved.hdri.opts);
      for (const d of saved.cp) this.addComputePass(d);
      for (const d of saved.rp) this.addRenderPass(d);
      for (const d of saved.sp) this.addShadowPass(d);
      for (const d of saved.pkp) this.addPickPass(d);
      this._deviceLost = false;
      this.opts.onDeviceRestored?.();
      if (saved.cam) this.render(saved.cam, this._lt, { force: true });
    } catch (e) {
      console.error('[Gelatin4] WebGPU device recovery failed:', e);
    } finally {
      this._recovering = false;
    }
  }

  _mkBgls() {
    const d = this.device, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F, C = GPUShaderStage.COMPUTE;
    const bU = { buffer: { type: 'uniform' } }, bR = { buffer: { type: 'read-only-storage' } }, bS = { buffer: { type: 'storage' } };
    const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } }, tA = { texture: { sampleType: 'float', viewDimension: '2d-array' } };
    const d2 = { texture: { sampleType: 'depth', viewDimension: '2d' } }, dA = { texture: { sampleType: 'depth', viewDimension: '2d-array' } };
    const dM = { texture: { sampleType: 'depth', viewDimension: '2d', multisampled: true } };
    const sF = { sampler: { type: 'filtering' } }, sC = { sampler: { type: 'comparison' } };
    const mk = (l) => d.createBindGroupLayout({ entries: l.map(([visibility, sp], binding) => ({ binding, visibility, ...sp })) });
    this._bgl = {
      frameOnly: mk([[VF, bU]]),
      sky: mk([[VF, bU], [F, t2], [F, sF]]),
      sh: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [V, bU], [V, bU], [F, tA], [F, bR]]),
      mainScene: mk([
        [VF, bU], [VF, bR], [F, tA], [F, tA], [F, tA], [F, sF], [F, dA], [F, sC],
        [F, bR], [F, bR], [F, bR], [F, t2], [F, t2], [F, sF],
        [F, tA], [F, tA], [F, tA], [F, bR], [F, bU], [F, dA],
      ]),
      tr: mk([
        [VF, bU], [VF, bR], [F, t2], [F, d2], [F, sF], [F, dA], [F, sC], [F, t2], [F, sF],
        [F, bR], [F, bR], [F, bR], [F, tA], [F, tA], [F, sF], [F, tA], [F, tA], [F, bR], [F, bU], [F, dA],
      ]),
      mi: mk([[V, bR]]), ms: mk([[V, bR], [V, bR], [V, bR], [V, bU]]), sc: mk([[V, bR], [V, bR]]),
      fUni: mk([[F, bU]]),
      cl: mk([[C, bU], [C, bR], [C, bS], [C, bS]]), dr: mk([[F, dM]]),
      sg: mk([[F, bU], [F, d2], [F, t2], [F, sF]]), sb: mk([[F, bU], [F, t2], [F, d2], [F, bU], [F, sF]]),
      ssr: mk([[F, bU], [F, t2], [F, d2], [F, sF]]),
      taa: mk([[F, bU], [F, t2], [F, t2], [F, d2], [F, t2], [F, sF]]),
      bl: mk([[F, bU], [F, t2], [F, sF]]), cp: mk([[F, bU], [F, t2], [F, t2], [F, sF], [F, t2], [F, t2]]),
      pk: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [F, tA], [F, bR]]),
    };
  }

  _initPipeDefs() {
    const d = this.device, msaa = { count: this._msaa };
    const vb1 = [VB_STD], vbC = [VB_STD, VB_COL], vbS = [VB_STD, VB_SKIN], vbSC = [VB_STD, VB_SKIN, VB_COL_SK];
    const mods = new Map(), mod = (code) => { let m = mods.get(code); if (!m) { m = d.createShaderModule({ code }); mods.set(code, m); } return m; };
    const pl = (...l) => d.createPipelineLayout({ bindGroupLayouts: l }), b = this._bgl;
    const plSh = pl(b.sh, b.mi), plShS = pl(b.sh, b.ms);
    const plP = pl(b.mainScene, b.mi), plPS = pl(b.mainScene, b.ms), plPSc = pl(b.mainScene, b.sc);
    const plPU = pl(b.mainScene, b.mi, b.fUni), plPSU = pl(b.mainScene, b.ms, b.fUni), plPScU = pl(b.mainScene, b.sc, b.fUni);
    const plTr = pl(b.tr, b.mi), plTrS = pl(b.tr, b.ms), plBl = pl(b.bl), plCl = pl(b.cl);
    const plPk = pl(b.pk, b.mi), plPkS = pl(b.pk, b.ms), plPkSc = pl(b.pk, b.sc);
    this._pl = { p: plP, s: plPS, c: plPSc, pU: plPU, sU: plPSU, cU: plPScU };

    const dsSh = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 };
    const dsM = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' };
    const dsR = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' };
    const dsEq = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' };
    const dsA = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' };
    const hdr = [{ format: 'rgba16float' }], hdrBl = [{ format: 'rgba16float', blend: BLEND.alpha }], pkT = [{ format: 'r32uint' }];
    const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
    const upB = { color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' } };
    const rp = (layout, code, vs, fs, o = {}) => () => ({
      layout, vertex: { module: mod(code), entryPoint: vs, buffers: o.vb ?? [] },
      ...(fs ? { fragment: { module: mod(code), entryPoint: fs, targets: o.t ?? hdr } } : {}),
      primitive: { topology: o.top ?? 'triangle-list', cullMode: o.c ?? 'none', frontFace: o.ff ?? 'ccw' },
      ...(o.ds ? { depthStencil: o.ds } : {}), ...(o.m ? { multisample: msaa } : {}),
    });
    const cp = (layout, code, entryPoint) => () => ({ _c: 1, layout, compute: { module: mod(code), entryPoint } });

    this._compMod = () => mod(COMPOSITE_AGX_WGSL);
    this._pPend = new Map();
    this._pDef = {
      shO: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', null, { vb: vb1, c: 'back', ds: dsSh }),
      shOCW: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', null, { vb: vb1, c: 'back', ff: 'cw', ds: dsSh }),
      shC: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', 'fs_shadow_cutout', { vb: vb1, t: [], ds: dsSh }),
      shSO: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbS, c: 'back', ds: dsSh }),
      shSOCW: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbS, c: 'back', ff: 'cw', ds: dsSh }),
      shSC: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', 'fs_shadow_cutout', { vb: vbS, t: [], ds: dsSh }),
      shScO: rp(plSh, SHADOW_SCATTER_WGSL, 'vs_shadow_scatter', null, { vb: vb1, c: 'back', ds: dsSh }),
      shScC: rp(plSh, SHADOW_SCATTER_WGSL, 'vs_shadow_scatter', 'fs_shadow_cutout', { vb: vb1, t: [], ds: dsSh }),
      sky: rp(pl(b.sky), SKY_WGSL, 'vs_sky', 'fs_sky', { ds: dsEq, m: 1 }),
      pO: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, c: 'back', ds: dsM, m: 1 }),
      pOCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
      pC: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, ds: dsM, m: 1 }),
      pCCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, ff: 'cw', ds: dsM, m: 1 }),
      pTr: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, c: 'back', t: hdrBl, ds: dsR, m: 1 }),
      pTrCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, c: 'back', ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
      pTrDS: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, t: hdrBl, ds: dsR, m: 1 }),
      pTrDSCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
      pSO: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ds: dsM, m: 1 }),
      pSOCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
      pSC: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ds: dsM, m: 1 }),
      pSCCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ff: 'cw', ds: dsM, m: 1 }),
      pSTr: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', t: hdrBl, ds: dsR, m: 1 }),
      pSTrCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
      pSTrDS: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, t: hdrBl, ds: dsR, m: 1 }),
      pSTrDSCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
      pScO: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vb1, c: 'back', ds: dsM, m: 1 }),
      pScC: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vb1, ds: dsM, m: 1 }),
      pLine: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'line-list', ds: dsM, m: 1 }),
      pLineStrip: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'line-strip', ds: dsM, m: 1 }),
      pPoint: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'point-list', ds: dsM, m: 1 }),
      w: rp(plTr, WATER_WGSL, 'vs_water', 'fs_water', { vb: vb1, ds: dsM, m: 1 }),
      gB: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
      gBCW: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
      gF: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ds: dsR, m: 1 }),
      gFCW: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ff: 'cw', ds: dsR, m: 1 }),
      gSB: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
      gSBCW: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
      gSF: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ds: dsR, m: 1 }),
      gSFCW: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ff: 'cw', ds: dsR, m: 1 }),
      cull: cp(plCl, CULL_COMPUTE_WGSL, 'cs_cull_scatter'),
      cl: cp(plCl, CLUSTER_LIGHTS_WGSL, 'cs_cluster_lights'),
      dRes: rp(pl(b.dr), DEPTH_RESOLVE_WGSL, 'vs_resolve_depth', 'fs_resolve_depth', { t: [], ds: dsA }),
      sGen: rp(pl(b.sg), SSAO_GEN_WGSL, 'vs_post', 'fs_ssao_gen'),
      sBlr: rp(pl(b.sb), SSAO_BLUR_WGSL, 'vs_post', 'fs_ssao_blur'),
      ssr: rp(pl(b.ssr), SSR_WGSL, 'vs_post', 'fs_ssr'),
      taa: rp(pl(b.taa), TAA_WGSL, 'vs_post', 'fs_taa'),
      bBr: rp(plBl, BLOOM_WGSL, 'vs_post', 'fs_bloom_bright'),
      bDn: rp(plBl, BLOOM_WGSL, 'vs_post', 'fs_bloom_down'),
      bUp: rp(plBl, BLOOM_WGSL, 'vs_post', 'fs_bloom_up', { t: [{ format: 'rgba16float', blend: upB }] }),
      comp: rp(pl(b.cp), COMPOSITE_AGX_WGSL, 'vs_post', 'fs_composite', { t: [{ format: this.swapFormat }] }),
      pk: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', t: pkT, ds: dsM }),
      pkCW: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', ff: 'cw', t: pkT, ds: dsM }),
      pkC: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick_cutout', { vb: vbC, t: pkT, ds: dsM }),
      pkS: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', t: pkT, ds: dsM }),
      pkSCW: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', ff: 'cw', t: pkT, ds: dsM }),
      pkSC: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick_cutout', { vb: vbSC, t: pkT, ds: dsM }),
      pkScO: rp(plPkSc, PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick', { vb: vb1, c: 'back', t: pkT, ds: dsM }),
      pkScC: rp(plPkSc, PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick_cutout', { vb: vb1, t: pkT, ds: dsM }),
    };
  }

  _compPipeFor(format) {
    if (!format || format === this.swapFormat) return this._pipe('comp');
    let p = this._compByFmt.get(format);
    if (!p) {
      const m = this._compMod();
      p = this.device.createRenderPipeline({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this._bgl.cp] }),
        vertex: { module: m, entryPoint: 'vs_post' },
        fragment: { module: m, entryPoint: 'fs_composite', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
      });
      this._compByFmt.set(format, p);
    }
    return p;
  }

  _ensurePipes(keys) {
    const ps = [];
    for (const k of keys) {
      if (this._pipelines[k]) continue;
      let p = this._pPend.get(k);
      if (!p) {
        const fn = this._pDef?.[k]; if (!fn) continue;
        const desc = fn(), isC = desc._c; delete desc._c;
        p = (isC ? this.device.createComputePipelineAsync(desc) : this.device.createRenderPipelineAsync(desc))
          .then((res) => { this._pipelines[k] = res; this._pPend.delete(k); return res; });
        this._pPend.set(k, p);
      }
      ps.push(p);
    }
    return ps.length ? Promise.all(ps) : Promise.resolve();
  }

  _pipe(k) {
    if (this._pipelines[k]) return this._pipelines[k];
    const fn = this._pDef?.[k]; if (!fn) return null;
    const desc = fn(), isC = desc._c; delete desc._c;
    return (this._pipelines[k] = isC ? this.device.createComputePipeline(desc) : this.device.createRenderPipeline(desc));
  }

  _fieldPipe(fg, mode = 'mesh', matId = '') {
    if (!this.device || !fg?.wgsl) return null;
    const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
    const key = `${m}:${this._msaa}:${fg.hash || fg.wgsl}`;
    if (this._cfp.has(key)) {
      const cached = this._cfp.get(key);
      return cached && !cached.invalid ? cached : null;
    }
    const fields = extractFieldUniforms(fg), hasU = fields.length > 0;
    const d = this.device;
    const code = buildCustomFieldPbrWgsl(fg.wgsl, m, { useUniformGroup: hasU, uniforms: fields, ast: fg.ast });
    d.pushErrorScope?.('validation');
    try {
      const module = d.createShaderModule({ code });
      const layout = hasU
        ? (m === 'skinned' ? this._pl.sU : m === 'scatter' ? this._pl.cU : this._pl.pU)
        : (m === 'skinned' ? this._pl.s : m === 'scatter' ? this._pl.c : this._pl.p);
      const buffers = m === 'skinned' ? [VB_STD, VB_SKIN, VB_COL_SK] : m === 'scatter' ? [VB_STD] : [VB_STD, VB_COL];
      const entryPoint = m === 'skinned' ? 'vs_pbr_mesh_skinned' : m === 'scatter' ? 'vs_pbr_scatter' : 'vs_pbr_mesh';
      const base = { layout, vertex: { module, entryPoint, buffers }, fragment: { module, entryPoint: 'fs_pbr', targets: [{ format: 'rgba16float' }] }, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' }, multisample: { count: this._msaa } };
      const baseBl = { layout, vertex: { module, entryPoint, buffers }, fragment: { module, entryPoint: 'fs_pbr_blend', targets: [{ format: 'rgba16float', blend: BLEND.alpha }] }, depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' }, multisample: { count: this._msaa } };
      const pair = {
        hasU, fields, invalid: false,
        opaque: d.createRenderPipeline({ ...base, primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' } }),
        opaqueCW: d.createRenderPipeline({ ...base, primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'cw' } }),
        cutout: d.createRenderPipeline({ ...base, primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' } }),
        cutoutCW: d.createRenderPipeline({ ...base, primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'cw' } }),
        blend: d.createRenderPipeline({ ...baseBl, primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' } }),
        blendCW: d.createRenderPipeline({ ...baseBl, primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'cw' } }),
        blendDS: d.createRenderPipeline({ ...baseBl, primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' } }),
        blendDSCW: d.createRenderPipeline({ ...baseBl, primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'cw' } }),
        validP: null,
      };
      const scopeP = d.popErrorScope ? d.popErrorScope() : Promise.resolve(null);
      const compP = typeof module.getCompilationInfo === 'function' ? module.getCompilationInfo().catch(() => null) : Promise.resolve(null);
      pair.validP = Promise.all([scopeP, compP]).then(([err, info]) => {
        const compErrs = info?.messages?.filter((msg) => msg.type === 'error') ?? [];
        if (err || compErrs.length) {
          pair.invalid = true;
          const detail = compErrs.map((x) => `L${x.lineNum}:${x.linePos} ${x.message}`).join('; ') || err?.message || 'WGSL validation error';
          console.error(`[Gelatin4] Field shader failed for material "${matId || key}": ${detail}`);
          if (!this.disposed) this._rebuildDrawLists();
        }
      });
      this._cfp.set(key, pair);
      return pair;
    } catch (e) {
      d.popErrorScope?.().catch(() => {});
      console.error(`[Gelatin4] defineMaterial failed for "${matId || key}":`, e);
      this._cfp.set(key, { invalid: true });
      return null;
    }
  }

  _ensureFieldUniform(matIdx, fields, overrides) {
    if (!this.device || !fields?.length) return null;
    let rec = this._cfUnis.get(matIdx);
    const f32 = new Float32Array(64);
    fillFieldUniformBuf(fields, overrides, f32);
    if (!rec) {
      const buf = this._buf(256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, f32);
      const bg = this._bgOf(this._bgl.fUni, [{ buffer: buf, offset: 0, size: 256 }]);
      rec = { buf, bg, fields };
      this._cfUnis.set(matIdx, rec);
    } else {
      rec.fields = fields;
      this.device.queue.writeBuffer(rec.buf, 0, f32);
    }
    return rec;
  }

  _ensureLocalShadowTargets() {
    if (this._ptShT || !this.device) return;
    this._ptShT = this._tex(LOCAL_SHADOW_SIZE, LOCAL_SHADOW_SIZE, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, MAX_LOCAL_SHADOWS);
    this._ptShAV = this._ptShT.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: MAX_LOCAL_SHADOWS });
    this._ptShLV = Array.from({ length: MAX_LOCAL_SHADOWS }, (_, l) => this._ptShT.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }));
    this._rebuildBgs();
  }

  _rebuildBgs() {
    const rt = this._rt;
    if (!this.device || !rt.hv) return;
    const b = this._bgl, f = { buffer: this._frameBuffer }, m = { buffer: this._materialBuffer }, me = { buffer: this._matExtBuffer };
    const inst = { buffer: this._instanceBuffer ?? this._dum[0] };
    const sep = Boolean(this._useSeparateExt && this._extMatArrays);
    const mv = (!sep && this._extMatArrays) ? this._extMatArrays : this.pbrBaker;
    const eA = sep ? this._extMatArrays.albedoView : this._dumExtA.v;
    const eN = sep ? this._extMatArrays.normalView : this._dumExtN.v;
    const eO = sep ? this._extMatArrays.ormView : this._dumExtO.v;
    const cl = { buffer: this._clL }, cg = { buffer: this._clG }, ci = { buffer: this._clI };
    const lsm = { buffer: this._localShMatBuf }, lsv = this._ptShAV ?? this._ptShDummyV;
    const hd = this._hdriEnv ?? this._hdriFallback;
    const ssrV = rt.ssrv ?? rt.sAv;
    const mkBl = (slot, view) => this._bgOf(b.bl, [{ buffer: this._bUbf, offset: slot * 256, size: BLOOM_UNIFORM_BYTES }, view, this._sClm]);
    const mkSh = (slot) => this._bgOf(b.sh, [f, m, mv.albedoView, this._sRep, { buffer: this._cUbf, offset: slot * 256, size: 16 }, lsm, eA, me]);
    const shLoc = [];
    for (let s = 0; s < MAX_LOCAL_SHADOWS; s++) shLoc.push(mkSh(2 + s));
    this._bg = {
      frameOnly: this._bgOf(b.frameOnly, [f]),
      sky: this._bgOf(b.sky, [f, hd.bgView ?? hd.envView, hd.sampler]),
      sh0: mkSh(0), sh1: mkSh(1), shLoc,
      mainScene: this._bgOf(b.mainScene, [
        f, m, mv.albedoView, mv.normalView, mv.ormView, this._sRep, this._shAV, this._sCmp,
        cl, cg, ci, hd.envView, hd.irrView, hd.sampler, eA, eN, eO, me, lsm, lsv,
      ]),
      cl: this._bgOf(b.cl, [f, cl, cg, ci]),
      tr: this._bgOf(b.tr, [
        f, m, rt.ocv, rt.odv, this._sClm, this._shAV, this._sCmp, hd.envView, hd.sampler,
        cl, cg, ci, mv.albedoView, mv.ormView, this._sRep, eA, eO, me, lsm, lsv,
      ]),
      mi: this._bgOf(b.mi, [inst]),
      pk: this._bgOf(b.pk, [f, m, mv.albedoView, this._sRep, eA, me]),
      dRes: this._msaa > 1 ? this._bgOf(b.dr, [rt.dv]) : null,
      sgO: this._bgOf(b.sg, [f, rt.odv, rt.ocv, this._sClm]),
      sgH: this._bgOf(b.sg, [f, rt.odv, rt.hv, this._sClm]),
      sbH: this._bgOf(b.sb, [f, rt.sAv, rt.odv, { buffer: this._sbUbf, offset: 0, size: SSAO_BLUR_UNIFORM_BYTES }, this._sClm]),
      sbV: this._bgOf(b.sb, [f, rt.sBv, rt.odv, { buffer: this._sbUbf, offset: 256, size: SSAO_BLUR_UNIFORM_BYTES }, this._sClm]),
      ssr: rt.ssrv ? this._bgOf(b.ssr, [f, rt.hv, rt.odv, this._sClm]) : null,
      taa0: rt.tAv ? this._bgOf(b.taa, [f, rt.hv, rt.tAv, rt.odv, ssrV, this._sClm]) : null,
      taa1: rt.tBv ? this._bgOf(b.taa, [f, rt.hv, rt.tBv, rt.odv, ssrV, this._sClm]) : null,
      b0: mkBl(0, rt.hv), b0A: rt.tAv ? mkBl(0, rt.tAv) : null, b0B: rt.tBv ? mkBl(0, rt.tBv) : null,
      b1: mkBl(1, rt.b0v), b2: mkBl(2, rt.b1v), b3: mkBl(3, rt.b2v), b4: mkBl(4, rt.b1v),
      comp: this._bgOf(b.cp, [f, rt.hv, rt.b0v, this._sClm, rt.sAv, ssrV]),
      compA: rt.tAv ? this._bgOf(b.cp, [f, rt.tAv, rt.b0v, this._sClm, rt.sAv, ssrV]) : null,
      compB: rt.tBv ? this._bgOf(b.cp, [f, rt.tBv, rt.b0v, this._sClm, rt.sAv, ssrV]) : null,
    };
  }

  _ensurePostRt() {
    if (!this.device || !this._dims) return;
    const rt = this._rt, RT = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING;
    const mk = (k, tw, th) => { const t = this._tex(tw, th, 'rgba16float', RT | TB); rt[k] = t; rt[`${k}v`] = t.createView(); };
    if (this._ssr && !rt.ssr) mk('ssr', this._dims[0], this._dims[1]);
    if (this._taa && !rt.tA) { mk('tA', this.width, this.height); mk('tB', this.width, this.height); }
  }

  resize(width, height) {
    const w = Math.max(1, Math.floor(width)), h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height && this._rt.h) return;
    this.width = w; this.height = h;
    if (this.canvas) { if (this.canvas.width !== w) this.canvas.width = w; if (this.canvas.height !== h) this.canvas.height = h; }
    if (!this.device) return;
    this._freeRt();
    const RT = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING, CS = GPUTextureUsage.COPY_SRC, CD = GPUTextureUsage.COPY_DST;
    const rt = this._rt, mk = (k, tw, th, fmt, usg, ms = 1) => { const t = this._tex(tw, th, fmt, usg, ms); rt[k] = t; rt[`${k}v`] = t.createView(); };
    if (this._msaa > 1) mk('hm', w, h, 'rgba16float', RT, this._msaa);
    mk('h', w, h, 'rgba16float', RT | TB | CS | CD);
    mk('oc', w, h, 'rgba16float', RT | TB | CD);
    mk('d', w, h, 'depth32float', RT | TB | (this._msaa === 1 ? CS : 0), this._msaa);
    mk('od', w, h, 'depth32float', RT | TB | CD);
    const w1 = Math.max(1, w >> 1), h1 = Math.max(1, h >> 1), w2 = Math.max(1, w >> 2), h2 = Math.max(1, h >> 2), w3 = Math.max(1, w >> 3), h3 = Math.max(1, h >> 3);
    this._dims = [w1, h1, w2, h2, w3, h3];
    mk('sA', w1, h1, 'rgba16float', RT | TB | CD); mk('sB', w1, h1, 'rgba16float', RT | TB | CD);
    mk('b0', w1, h1, 'rgba16float', RT | TB); mk('b1', w2, h2, 'rgba16float', RT | TB); mk('b2', w3, h3, 'rgba16float', RT | TB);
    this._ensurePostRt();
    this._taaReset = true; this._prevDepthValid = false;
    this._writePost();
    this._vR = (this._msaa > 1 ? w * h * 8 * this._msaa : 0) + w * h * (4 * this._msaa + 20 + (this._taa ? 16 : 0)) + (w1 * h1 + w2 * h2 + w3 * h3) * 8 + w1 * h1 * (16 + (this._ssr ? 8 : 0)) + this._shSz * this._shSz * 8;
    this._rebuildBgs(); this._updVram();
  }

  _writePost() {
    if (!this.device || !this._dims) return;
    const [w1, h1, w2, h2, w3, h3] = this._dims, th = this._env.bloomThreshold ?? 1.15;
    const sl = [[1 / this.width, 1 / this.height, 1], [1 / w1, 1 / h1, 1], [1 / w2, 1 / h2, 1], [1 / w3, 1 / h3, 0.75], [1 / w2, 1 / h2, 0.75]];
    for (let i = 0; i < 5; i++) new Float32Array(this._bSt, i * 256, 8).set([sl[i][0], sl[i][1], 0, 0, th, 0.55, sl[i][2], 0]);
    this.device.queue.writeBuffer(this._bUbf, 0, this._bSt);
    new Float32Array(this._sbSt, 0, 4).set([1 / w1, 0, 0, 0]);
    new Float32Array(this._sbSt, 256, 4).set([0, 1 / h1, 0, 0]);
    this.device.queue.writeBuffer(this._sbUbf, 0, this._sbSt);
  }

  _freeRt() {
    const rt = this._rt;
    destroyAll([rt.hm, rt.h, rt.oc, rt.d, rt.od, rt.sA, rt.sB, rt.ssr, rt.tA, rt.tB, rt.b0, rt.b1, rt.b2, rt.pk, rt.pd]);
    this._rt = {};
  }

  _freeScene() {
    destroyAll([this._vertexBuffer, this._indexBuffer, this._vColBuf, this._instanceBuffer, this._skVB, this._skJB, this._mDB, this._skMB]);
    for (const u of this._cfUnis.values()) try { u.buf?.destroy(); } catch {}
    this._cfUnis.clear();
    try { this._extMatArrays?.destroy(); } catch {}
    this._extMatArrays = this._vertexBuffer = this._indexBuffer = this._vColBuf = this._instanceBuffer = this._skVB = this._skJB = this._mDB = this._skMB = null;
    this._useSeparateExt = false;
    this._extSpecs = [];
    for (const s of this._scatterLayers) destroyAll([s.rB, s.vB, s.inB, s.iaB, s.cB, s.rbB]);
    this._scatterLayers = []; this._skins = []; this._skinIdMap.clear(); this._mMap.clear();
    this._bO = []; this._bOCW = []; this._bC = []; this._bCCW = []; this._bW = [];
    this._bLine = []; this._bLineStrip = []; this._bPoint = [];
    this._bSO = []; this._bSOCW = []; this._bSC = [];
    this._bPO = []; this._bPOCW = []; this._bPC = [];
    this._dSO = []; this._dSOCW = []; this._dSC = []; this._dSCCW = [];
    this._dSPO = []; this._dSPOCW = []; this._dSPC = [];
    this._dCF = []; this._dG = []; this._dB = [];
    this._centers = []; this._objects = []; this._trsCache = []; this._objRadii = []; this._objBoundsLocal = [];
    this._items = []; this._freeSlots = []; this._freeMatSlots = []; this._slices = []; this._meshToSlice = new WeakMap();
    this._idMap.clear(); this._idxMap.clear(); this._objIdToIdx.clear(); this._matIdToIdx.clear();
    this._objToSlot = null; this._instU32 = null; this._instF32 = null; this._skSlots = [];
    this._vCap = this._iCap = this._instCap = this._usedV = this._usedI = this._usedInst = 0;
  }

  _classifyMaterialLayer(baseLy, md) {
    let ly = baseLy;
    const trans = md.transmission ?? 0;
    const isGlass = ly === 3 || md.kind === 'glass' || trans > 0.05;
    const isWater = ly === 2 || md.kind === 'water';
    const rawOp = md.opacity ?? md.alpha ?? (Array.isArray(md.baseColorFactor) && md.baseColorFactor.length >= 4 ? md.baseColorFactor[3] : undefined) ?? 1;
    const isBlend = ly === 4 || md.transparent === true || md.alphaMode === 'BLEND' || (Number.isFinite(rawOp) && rawOp < 0.999);
    const cutoff = (md.alphaMode && md.alphaMode !== 'MASK') ? 0 : (md.alphaCutoff ?? md.alphaCutout ?? 0);
    if (isWater) ly = 2;
    else if (isGlass) ly = 3;
    else if (isBlend) ly = 4;
    else if (ly === 0 && (cutoff > 0.01 || md.doubleSided)) ly = 1;
    return { ly, ds: Boolean(md.doubleSided), cutoff };
  }

  _rebuildDrawLists() {
    this._bO = []; this._bOCW = []; this._bC = []; this._bCCW = []; this._bW = [];
    this._bLine = []; this._bLineStrip = []; this._bPoint = [];
    this._bSO = []; this._bSOCW = []; this._bSC = [];
    this._bPO = []; this._bPOCW = []; this._bPC = [];
    this._dSO = []; this._dSOCW = []; this._dSC = []; this._dSCCW = [];
    this._dSPO = []; this._dSPOCW = []; this._dSPC = [];
    this._dCF = []; this._dG = []; this._dB = [];

    const pushB = (list, sl, slot) => {
      const last = list[list.length - 1];
      if (last && last.fi === sl.firstIndex && last.ic === sl.indexCount && last.bv === sl.baseVertex && last.fI + last.n === slot) last.n++;
      else list.push({ ic: sl.indexCount, fi: sl.firstIndex, bv: sl.baseVertex, fI: slot, n: 1 });
    };
    const cfMap = new Map();
    const getCF = (pipe, isSk, isC, isBl, uniBg) => {
      const k = `${isSk ? 1 : 0}:${isBl ? 1 : 0}:${uniBg ? 'u' : 'n'}`;
      let map = cfMap.get(pipe);
      if (!map) { map = new Map(); cfMap.set(pipe, map); }
      const subKey = uniBg ?? k;
      let b = map.get(subKey);
      if (!b) { b = { p: pipe, sk: isSk, c: isC, bl: isBl, uBg: uniBg ?? null, d: [], b: [] }; map.set(subKey, b); this._dCF.push(b); }
      return b;
    };

    let totTris = 0;
    for (let k = 0; k < this._items.length; k++) {
      const it = this._items[k];
      if (!it || it.removed || !it.vis || !it.sl) continue;
      const sl = it.sl, md = this._mCache[it.mid] ?? {};
      const { ly, ds, cutoff } = this._classifyMaterialLayer(it.baseLy, md);
      it.ly = ly; it.ds = ds;
      const neg = it.negDet;
      const topo = it.topo;
      if (topo === 'line-list') { pushB(this._bLine, sl, it.slot); continue; }
      if (topo === 'line-strip') { pushB(this._bLineStrip, sl, it.slot); continue; }
      if (topo === 'point-list') { pushB(this._bPoint, sl, it.slot); continue; }
      totTris += sl.indexCount / 3;

      let cfPair = null, cfUniBg = null;
      if (ly !== 2 && ly !== 3 && md.fieldGraph?.wgsl) {
        const pair = this._fieldPipe(md.fieldGraph, it.isSk ? 'skinned' : 'mesh', md.id ?? `mat_${it.mid}`);
        if (pair && !pair.invalid) {
          cfPair = pair;
          if (pair.hasU) cfUniBg = this._ensureFieldUniform(it.mid, pair.fields, md.uniforms)?.bg ?? null;
        }
      }

      if (it.isSk) {
        const dr = { oi: it.i, slot: it.slot, fi: sl.firstIndex, ic: sl.indexCount, bv: sl.baseVertex, cSh: it.cSh, neg, ds, bg: this._skSlots[it.ss]?.bg };
        if (ly === 1 || ds || cutoff > 0.01) this._dSPC.push(dr);
        else (neg ? this._dSPOCW : this._dSPO).push(dr);

        if (ly === 3) {
          this._dG.push({ ...dr, isSk: true, d2: 0 });
        } else if (ly === 4) {
          const pk = cfPair
            ? (ds ? (neg ? cfPair.blendDSCW : cfPair.blendDS) : (neg ? cfPair.blendCW : cfPair.blend))
            : (ds ? (neg ? 'pSTrDSCW' : 'pSTrDS') : (neg ? 'pSTrCW' : 'pSTr'));
          this._dB.push({ ...dr, isSk: true, pipe: pk, uBg: cfUniBg, d2: 0 });
        } else if (cfPair) {
          const p = ly === 1 ? (neg ? cfPair.cutoutCW : cfPair.cutout) : (neg ? cfPair.opaqueCW : cfPair.opaque);
          getCF(p, true, ly === 1, false, cfUniBg).d.push(dr);
        } else {
          if (ly === 1) (neg ? this._dSCCW : this._dSC).push(dr);
          else (neg ? this._dSOCW : this._dSO).push(dr);
        }
      } else {
        if (ly === 1 || ds || cutoff > 0.01) pushB(this._bPC, sl, it.slot);
        else pushB(neg ? this._bPOCW : this._bPO, sl, it.slot);

        if (ly === 2) pushB(this._bW, sl, it.slot);
        else if (ly === 3) this._dG.push({ oi: it.i, slot: it.slot, fi: sl.firstIndex, ic: sl.indexCount, bv: sl.baseVertex, neg, isSk: false, d2: 0 });
        else if (ly === 4) {
          const pk = cfPair
            ? (ds ? (neg ? cfPair.blendDSCW : cfPair.blendDS) : (neg ? cfPair.blendCW : cfPair.blend))
            : (ds ? (neg ? 'pTrDSCW' : 'pTrDS') : (neg ? 'pTrCW' : 'pTr'));
          this._dB.push({ oi: it.i, slot: it.slot, fi: sl.firstIndex, ic: sl.indexCount, bv: sl.baseVertex, neg, ds, isSk: false, pipe: pk, uBg: cfUniBg, d2: 0 });
        } else {
          if (it.cSh) {
            if (ly === 1) pushB(this._bSC, sl, it.slot);
            else pushB(neg ? this._bSOCW : this._bSO, sl, it.slot);
          }
          if (cfPair) {
            const p = ly === 1 ? (neg ? cfPair.cutoutCW : cfPair.cutout) : (neg ? cfPair.opaqueCW : cfPair.opaque);
            pushB(getCF(p, false, ly === 1, false, cfUniBg).b, sl, it.slot);
          } else {
            if (ly === 1) pushB(neg ? this._bCCW : this._bC, sl, it.slot);
            else pushB(neg ? this._bOCW : this._bO, sl, it.slot);
          }
        }
      }
    }
    this._bTris = Math.round(totTris);
  }

  _collectNeededPipes() {
    const need = [];
    if (this._bSOCW.length) need.push('shOCW');
    if (this._bSC.length) need.push('shC');
    if (this._bOCW.length) need.push('pOCW');
    if (this._bC.length) need.push('pC');
    if (this._bCCW.length) need.push('pCCW');
    if (this._bLine.length) need.push('pLine');
    if (this._bLineStrip.length) need.push('pLineStrip');
    if (this._bPoint.length) need.push('pPoint');
    if (this._dSO.length || this._dCF.some((b) => b.sk && !b.c)) need.push('shSO', 'pSO');
    if (this._dSOCW.length) need.push('shSOCW', 'pSOCW');
    if (this._dSC.length || this._dCF.some((b) => b.sk && b.c)) need.push('shSC', 'pSC');
    if (this._dSCCW.length) need.push('shSC', 'pSCCW');
    for (const d of this._dB) if (typeof d.pipe === 'string') need.push(d.pipe);
    if (this._scatterLayers.length) {
      need.push('cull');
      for (const s of this._scatterLayers) { if (s.cSh) need.push(s.isC ? 'shScC' : 'shScO'); if (!s.cp) need.push(s.isC ? 'pScC' : 'pScO'); }
    }
    if (this._bW.length) need.push('w');
    for (const d of this._dG) {
      if (d.isSk) need.push(d.neg ? 'gSBCW' : 'gSB', d.neg ? 'gSFCW' : 'gSF');
      else need.push(d.neg ? 'gBCW' : 'gB', d.neg ? 'gFCW' : 'gF');
    }
    if (this._lCnt > MAX_U_LIGHTS) need.push('cl');
    return [...new Set(need)];
  }

  setScene(sceneInput) {
    if (!this.initialized || !this.device) throw new Error('setScene before init');
    const gen = ++this._sGen;
    this._freeScene();
    this._loadErrors = [];

    // GPU-19: Normalize null, array of objects, or bare MeshData cleanly
    let scene;
    if (sceneInput == null) scene = { objects: [], materials: [], lights: [] };
    else if (Array.isArray(sceneInput)) scene = { objects: sceneInput, materials: [] };
    else if (sceneInput.positions && !sceneInput.objects && !sceneInput.nodes && !sceneInput.vertices) {
      const m = sceneInput.indices ? sceneInput : { ...sceneInput, indices: Uint32Array.from({ length: sceneInput.positions.length / 3 }, (_, i) => i) };
      scene = { objects: [{ id: 'mesh_0', mesh: m, materialIndex: 0 }], materials: [{}] };
    } else scene = sceneInput;
    this._scene = scene;

    const rawMats = scene.materials, matList = [], matMap = new Map();
    if (Array.isArray(rawMats)) {
      for (let i = 0; i < rawMats.length; i++) {
        const m = rawMats[i] || {}; matList.push({ ...m });
        if (m.id !== undefined) matMap.set(String(m.id), i);
        if (m.name !== undefined) matMap.set(String(m.name), i);
      }
    } else if (rawMats && typeof rawMats === 'object') {
      for (const [k, v] of Object.entries(rawMats)) { matMap.set(k, matList.length); matList.push({ ...(v || {}), id: v?.id ?? k }); }
    }
    const resM = (ref, idx) => {
      if (typeof idx === 'number' && Number.isFinite(idx)) return idx;
      if (typeof ref === 'number' && Number.isFinite(ref)) return ref;
      if (typeof ref === 'string') return matMap.get(ref) ?? 0;
      if (ref && typeof ref === 'object') {
        const mi = matList.length; matList.push({ ...ref });
        if (ref.id !== undefined) matMap.set(String(ref.id), mi);
        if (ref.name !== undefined) matMap.set(String(ref.name), mi);
        return mi;
      }
      return 0;
    };

    let packed, rawObjects;
    if (scene.vertices && scene.indices && scene.instanceBuffer && scene.meshSlices) { packed = scene; rawObjects = scene.objects ?? null; }
    else {
      const srcObjs = scene.objects ?? scene.nodes ?? [];
      rawObjects = srcObjs.map((o) => {
        if (!o) return o;
        let mesh = o.mesh;
        if (mesh && (!mesh.normals || !mesh.indices)) {
          const vc = mesh.vertexCount ?? (mesh.positions.length / 3);
          const nrm = mesh.normals ?? (() => { const a = new Float32Array(vc * 3); for (let v = 0; v < vc; v++) a[v * 3 + 1] = 1; return a; })();
          const idx = mesh.indices ?? Uint32Array.from({ length: vc }, (_, i) => i);
          mesh = { ...mesh, normals: nrm, indices: idx, vertexCount: vc, indexCount: idx.length };
        }
        const mi = resM(o.material, o.materialIndex);
        return (mi === o.materialIndex && mesh === o.mesh) ? o : { ...o, mesh, materialIndex: mi };
      });
      packed = rawObjects.length ? packSceneV2(rawObjects) : { vertices: new Float32Array(0), indices: new Uint32Array(0), instanceBuffer: new ArrayBuffer(0), boundsBuffer: new ArrayBuffer(0), meshSlices: [] };
    }
    const inScat = (scene.scatterLayers ?? scene.scatter ?? []).map((l) => (l && l.materialIndex === undefined && l.material !== undefined ? { ...l, materialIndex: resM(l.material) } : l));
    if (!matList.length) matList.push({});
    this._matIdToIdx = matMap;

    // External PBR textures (native resolution, deduplicated by underlying source key, cached across setScene!)
    const maxLayers = this.device.limits?.maxTextureArrayLayers ?? 256;
    const maxDim = Math.min(2048, this.device.limits?.maxTextureDimension2D ?? 2048);
    const hasBuiltIn = this.pbrBaker.layerCount > PBR_BASE_LAYER_COUNT || matList.some((m) => {
      const hasExtSlot = Boolean(m.baseColorTexture ?? m.albedoTexture ?? m.normalTexture ?? m.metallicRoughnessTexture ?? m.ormTexture ?? m.occlusionTexture ?? m.emissiveTexture ?? m.transmissionTexture);
      if (hasExtSlot) return false;
      const r = m.texture ?? m.textureLayer ?? m.pbrLayer;
      return r != null && r !== 'none' && r !== 'solid' && resolveTextureLayer(r, this.pbrBaker.customLayerMap) >= 0;
    });

    const resolveSlot = (m, mi, slotName, rawRef) => {
      if (rawRef == null) return null;
      const res = resolveExternalTexSource(rawRef, scene);
      if (!res) {
        const msg = `Unrecognized texture source on material "${m.id ?? mi}" slot "${slotName}"`;
        console.warn(`[Gelatin4] ${msg}`);
        this._loadErrors.push({ materialId: m.id ?? `mat_${mi}`, slot: slotName, url: null, error: msg });
      }
      return res;
    };

    const rawExtList = [];
    for (let mi = 0; mi < matList.length; mi++) {
      const m = matList[mi];
      const bc = resolveSlot(m, mi, 'baseColorTexture', m.baseColorTexture ?? m.albedoTexture);
      const nrm = resolveSlot(m, mi, 'normalTexture', m.normalTexture);
      const mr = resolveSlot(m, mi, 'metallicRoughnessTexture', m.metallicRoughnessTexture ?? m.ormTexture);
      const isOrm = !m.metallicRoughnessTexture && Boolean(m.ormTexture);
      const occ = resolveSlot(m, mi, 'occlusionTexture', m.occlusionTexture);
      const em = resolveSlot(m, mi, 'emissiveTexture', m.emissiveTexture);
      const trans = resolveSlot(m, mi, 'transmissionTexture', m.transmissionTexture);
      if (!bc && !nrm && !mr && !occ && !em && !trans) continue;
      // Propagate UV transform & wrap modes from resolved texture refs
      const firstRef = bc ?? nrm ?? mr ?? occ ?? em ?? trans;
      if (firstRef?.uvTransform && !m._uvTransform) m._uvTransform = firstRef.uvTransform;
      if (firstRef?.wrapS !== undefined && m._wrapS === undefined) m._wrapS = firstRef.wrapS;
      if (firstRef?.wrapT !== undefined && m._wrapT === undefined) m._wrapT = firstRef.wrapT;
      rawExtList.push({ m, mi, bc, nrm, mr, isOrm, occ, em, trans });
    }

    // Estimate max external image dimension for native resolution sizing (MAIN-1)
    let maxExtDim = 0;
    for (const r of rawExtList) {
      for (const src of [r.bc, r.nrm, r.mr, r.occ, r.em, r.trans]) {
        if (!src) continue;
        const cb = src._key != null ? this._texCache.get(src._key) : null;
        const w = (cb?.width || src.width || src.bitmap?.width || src.bitmap?.naturalWidth || 0) | 0;
        const h = (cb?.height || src.height || src.bitmap?.height || src.bitmap?.naturalHeight || 0) | 0;
        if (w > maxExtDim) maxExtDim = w;
        if (h > maxExtDim) maxExtDim = h;
      }
    }
    let extSize = this.pbrBaker.size;
    if (maxExtDim > 0) {
      let p2 = 64; while (p2 < maxExtDim && p2 < maxDim) p2 <<= 1;
      extSize = Math.min(p2, maxDim);
    }

    // Decide whether external textures share @binding(2..4) or use dedicated @binding(14..16)
    const useSeparateExt = Boolean(hasBuiltIn && rawExtList.length > 0 && extSize > 1024);
    const includeBase = Boolean(hasBuiltIn && !useSeparateExt);
    this._useSeparateExt = useSeparateExt;
    const baseOffset = includeBase ? this.pbrBaker.layerCount : 0;

    const extSpecs = []; let nextL = baseOffset;
    const srcMeta = new Map();
    const keyEq = (a, b) => (a?._key ?? a ?? null) === (b?._key ?? b ?? null) && (a?.srgb !== false) === (b?.srgb !== false);
    for (const r of rawExtList) {
      const { m, mi, bc, nrm, mr, isOrm, occ, em, trans } = r;
      let sp = extSpecs.find((s) => keyEq(s.baseColor, bc) && keyEq(s.normal, nrm) && keyEq(s.mr, mr) && keyEq(s.occ, occ) && keyEq(s.emissive, em) && keyEq(s.trans, trans) && s.isOrm === isOrm);
      if (!sp) {
        const needL = em ? 2 : 1;
        const clampedLayer = nextL + needL <= maxLayers ? nextL : Math.max(baseOffset, maxLayers - needL);
        if (nextL + needL > maxLayers) {
          console.error(`[Gelatin4] External textures exceed device maxTextureArrayLayers (${maxLayers}); clamping material "${m.id ?? mi}".`);
        }
        sp = { baseLayer: clampedLayer, hasEmissive: Boolean(em), baseColor: bc, normal: nrm, mr, isOrm, occ, emissive: em, trans, matIds: [m.id ?? `mat_${mi}`] };
        extSpecs.push(sp);
        if (nextL + needL <= maxLayers) nextL += needL;
      } else {
        sp.matIds.push(m.id ?? `mat_${mi}`);
      }
      for (const [sn, src] of [['baseColorTexture', bc], ['normalTexture', nrm], ['metallicRoughnessTexture', mr], ['occlusionTexture', occ], ['emissiveTexture', em], ['transmissionTexture', trans]]) {
        if (src && !srcMeta.has(src)) srcMeta.set(src, { materialId: m.id ?? `mat_${mi}`, slot: sn });
      }
      m._extLayer = sp.baseLayer;
      m._extFlags = 1 | (em ? 2 : 0) | (useSeparateExt ? 16 : 0) | (trans ? 32 : 0);
      m._extSpec = sp;
    }
    this._extSpecs = extSpecs;

    // Smart VRAM cap if hundreds of layers at high resolution
    const estLayers = baseOffset + extSpecs.reduce((a, s) => a + (s.hasEmissive ? 2 : 1), 0);
    while (estLayers > 32 && extSize > 256 && estLayers * extSize * extSize * 16 > 512 * 1024 * 1024) extSize >>= 1;

    if (extSpecs.length) {
      const spareLayers = Math.min(8, Math.max(0, maxLayers - estLayers));
      let ext = createExternalMaterialArrays(this.device, this.pbrBaker, extSpecs, {
        size: extSize, includeBase, spareLayers, maxLayers, decodedCache: this._texCache,
      });
      this._extMatArrays = ext;
      this._texP = ext.pendingAsync.length ? (async () => {
        const dec = new Map(), byKey = new Map();
        let decMaxDim = 0;
        await Promise.all(ext.pendingAsync.map(async (src) => {
          const info = srcMeta.get(src) ?? { materialId: 'unknown', slot: 'texture' };
          try {
            if (src.isKtx2 && !src.rgba) {
              const msg = `KTX2 compressed texture on material "${info.materialId}" requires a ktx2Transcoder option in loadGLB() to decode GPU blocks.`;
              console.error(`[Gelatin4] ${msg}`);
              this._loadErrors.push({ materialId: info.materialId, slot: info.slot, url: src.url ?? null, error: msg });
              return;
            }
            if (src.bitmap?.decode) {
              await src.bitmap.decode();
              dec.set(src, src.bitmap);
              decMaxDim = Math.max(decMaxDim, src.bitmap.naturalWidth || src.bitmap.width || 0, src.bitmap.naturalHeight || src.bitmap.height || 0);
            } else if (src.url) {
              let p = byKey.get(src._key);
              if (!p) {
                p = (async () => {
                  const resp = await fetch(src.url);
                  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching "${src.url}"`);
                  const blob = await resp.blob();
                  return createImageBitmap(blob);
                })();
                byKey.set(src._key, p);
              }
              const bm = await p;
              if (bm) {
                dec.set(src, bm);
                if (src._key != null) this._texCache.set(src._key, bm);
                decMaxDim = Math.max(decMaxDim, bm.width || 0, bm.height || 0);
              }
            } else if (src.bytes && typeof createImageBitmap === 'function' && typeof Blob !== 'undefined') {
              let p = byKey.get(src._key);
              if (!p) { p = createImageBitmap(new Blob([src.bytes], { type: src.mimeType || 'image/png' })); byKey.set(src._key, p); }
              const bm = await p;
              if (bm) {
                dec.set(src, bm);
                if (src._key != null) this._texCache.set(src._key, bm);
                decMaxDim = Math.max(decMaxDim, bm.width || 0, bm.height || 0);
              }
            }
          } catch (e) {
            const msg = `Texture load failed for material "${info.materialId}" (${src.url ?? info.slot}): ${e?.message ?? e}`;
            console.error(`[Gelatin4] ${msg}`);
            this._loadErrors.push({ materialId: info.materialId, slot: info.slot, url: src.url ?? null, error: msg });
          }
        }));
        if (!this.disposed && gen === this._sGen && this._extMatArrays === ext && dec.size > 0) {
          // Upgrade external texture array resolution if decoded images exceed initial size (MAIN-1 for URLs/GLBs!)
          let targetSz = ext.size;
          if (decMaxDim > ext.size && ext.size < maxDim) {
            let p2 = 64; while (p2 < decMaxDim && p2 < maxDim) p2 <<= 1;
            targetSz = Math.min(p2, maxDim);
            while (estLayers > 32 && targetSz > 256 && estLayers * targetSz * targetSz * 16 > 512 * 1024 * 1024) targetSz >>= 1;
          }
          if (targetSz > ext.size) {
            const nextExt = createExternalMaterialArrays(this.device, this.pbrBaker, extSpecs, {
              size: targetSz, includeBase, spareLayers, maxLayers, decodedCache: this._texCache,
            });
            nextExt.applyDecoded(dec);
            try { ext.destroy(); } catch {}
            ext = this._extMatArrays = nextExt;
            this._vP = Math.round(3 * ext.size * ext.size * 4 * 1.334 * ext.layerCount);
            this._updVram();
          } else {
            ext.applyDecoded(dec);
          }
          this._rebuildBgs();
          await this.device.queue.onSubmittedWorkDone();
        }
      })() : Promise.resolve();
    } else this._texP = Promise.resolve();

    const activeTexArr = this._extMatArrays ?? this.pbrBaker;
    this._vP = Math.round(3 * activeTexArr.size * activeTexArr.size * 4 * 1.334 * activeTexArr.layerCount);
    const usedLayers = matList.map((m) => m.texture ?? m.textureLayer ?? m.pbrLayer).filter((v) => v != null && v !== 'none' && v !== 'solid');
    const bakeNeedP = usedLayers.length ? this.pbrBaker.ensureLayers?.(usedLayers) : null;

    this._mCache = matList;
    this._matCap = Math.max(8, matList.length * 2);
    const matData = new Float32Array(this._matCap * (MATERIAL_GPU_BYTES / 4));
    const matExtData = new Float32Array(this._matCap * MAT_EXT_FLOATS);
    for (let i = 0; i < matList.length; i++) {
      packMaterialGpu(matList[i], matData, i * (MATERIAL_GPU_BYTES / 4), this.pbrBaker.customLayerMap);
      packMaterialExt(matList[i], matExtData, i * MAT_EXT_FLOATS);
    }
    try { this._materialBuffer?.destroy(); } catch {}
    try { this._matExtBuffer?.destroy(); } catch {}
    this._materialBuffer = this._buf(matData.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, matData);
    this._matExtBuffer = this._buf(matExtData.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, matExtData);

    // Mega vertex/index/color buffers (+ scatter meshes, with 2x headroom for live addObject/updateMesh!)
    const scatMeta = []; let eV = 0, eI = 0;
    const bv0 = packed.vertices.length / VERTEX_STRIDE_FLOATS, bi0 = packed.indices.length;
    for (const layer of inScat) {
      if (!layer?.mesh) continue;
      const m = layer.mesh, vc = m.vertexCount ?? (m.positions.length / 3), ic = m.indexCount ?? m.indices.length;
      scatMeta.push({ layer, baseVertex: bv0 + eV, firstIndex: bi0 + eI, vertexCount: vc, indexCount: ic, bounds: m.bounds ?? computeBounds(m.positions) });
      eV += vc; eI += ic;
    }
    const totV = bv0 + eV, totI = bi0 + eI;
    this._usedV = totV; this._usedI = totI;
    this._vCap = Math.max(4096, Math.ceil(totV * 1.5) + 1024);
    this._iCap = Math.max(16384, Math.ceil(totI * 1.5) + 4096);
    const mV = new Float32Array(this._vCap * VERTEX_STRIDE_FLOATS), mI = new Uint32Array(this._iCap);
    const vCol = new Uint8Array(this._vCap * 4); vCol.fill(255);
    if (packed.vertices.length) mV.set(packed.vertices, 0);
    if (packed.indices.length) mI.set(packed.indices, 0);
    for (const sm of scatMeta) {
      const m = sm.layer.mesh, pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes;
      for (let v = 0; v < sm.vertexCount; v++) {
        const d = (sm.baseVertex + v) * VERTEX_STRIDE_FLOATS;
        mV[d] = pos[v * 3]; mV[d + 1] = pos[v * 3 + 1]; mV[d + 2] = pos[v * 3 + 2];
        mV[d + 3] = nrm[v * 3]; mV[d + 4] = nrm[v * 3 + 1]; mV[d + 5] = nrm[v * 3 + 2];
        mV[d + 6] = uv ? uv[v * 2] : 0; mV[d + 7] = uv ? uv[v * 2 + 1] : 0;
        mV[d + 8] = attr ? attr[v * 4] : 0; mV[d + 9] = attr ? attr[v * 4 + 1] : 1; mV[d + 10] = attr ? attr[v * 4 + 2] : 0; mV[d + 11] = attr ? attr[v * 4 + 3] : 1;
      }
      mI.set(m.indices, sm.firstIndex);
    }

    const instCount = packed.instanceBuffer.byteLength / RENDER_INSTANCE_BYTES;
    this._slices = packed.meshSlices.map((s) => ({ ...s, capVerts: s.vertexCount, capIndices: s.indexCount }));
    const instF32 = new Float32Array(packed.instanceBuffer), instU32 = new Uint32Array(packed.instanceBuffer);
    const bF32 = packed.boundsBuffer ? new Float32Array(packed.boundsBuffer) : null;

    // Pack vertex colors (GLTF-8) & track mesh->slice mapping
    const slMesh = new Map(); let hasSk = false;
    if (rawObjects) for (let i = 0; i < instCount; i++) {
      const obj = rawObjects[i], m = obj?.mesh; if (!m) continue;
      const sid = instU32[i * 16 + 12];
      if (!slMesh.has(sid)) {
        slMesh.set(sid, m);
        this._meshToSlice.set(m, sid);
        const sl = this._slices[sid]; if (sl) sl.mesh = m;
        if (sl) packVertexColors(m, vCol, sl.baseVertex, sl.vertexCount);
      }
      if (m.joints || m.morphTargets?.length || m.targets?.length) hasSk = true;
    }

    this._vertexBuffer = this._buf(mV.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, mV);
    this._indexBuffer = this._buf(mI.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, mI);
    this._vColBuf = this._buf(vCol.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, vCol);

    // GPU Skinning (>64 joints, GLTF-16) & Arbitrary Morph Targets (GPU-29 / GLTF-17)
    let skVram = 0; const skSlots = [], skByObj = new Map();
    if (hasSk) {
      const svb = new ArrayBuffer(Math.max(1, totV) * SKIN_VB_BYTES), su16 = new Uint16Array(svb), sf32 = new Float32Array(svb);
      const slMB = new Map(), mSl = []; let totMV = 0;
      for (const [sid, m] of slMesh) {
        const sl = this._slices[sid]; if (!sl) continue;
        if (m.joints) {
          const j = m.joints, w = m.weights;
          for (let v = 0; v < sl.vertexCount; v++) {
            const gv = sl.baseVertex + v, uo = gv * 12, fo = gv * 6, j4 = v * 4;
            su16[uo] = j[j4] ?? 0; su16[uo + 1] = j[j4 + 1] ?? 0; su16[uo + 2] = j[j4 + 2] ?? 0; su16[uo + 3] = j[j4 + 3] ?? 0;
            sf32[fo + 2] = w ? (w[j4] ?? 0) : 1; sf32[fo + 3] = w ? (w[j4 + 1] ?? 0) : 0; sf32[fo + 4] = w ? (w[j4 + 2] ?? 0) : 0; sf32[fo + 5] = w ? (w[j4 + 3] ?? 0) : 0;
          }
        }
        const mt = m.morphTargets ?? m.targets;
        if (mt?.length) {
          // Upload ALL morph targets (no 4-target cap!)
          const mc = mt.length;
          slMB.set(sid, { c: mc, b: totMV });
          mSl.push({ sl, t: mt, b: totMV });
          totMV += mc * sl.vertexCount * 2;
        }
      }
      this._skVB = this._buf(svb.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, svb); skVram += svb.byteLength;
      if (totMV > 0) {
        const mf = new Float32Array(totMV * 4);
        for (const ms of mSl) for (let t = 0; t < ms.t.length; t++) {
          const tg = ms.t[t], dp = tg?.positions ?? tg?.positionDeltas ?? tg, dn = tg?.normals ?? tg?.normalDeltas;
          for (let v = 0; v < ms.sl.vertexCount; v++) {
            const dst = (ms.b + (t * ms.sl.vertexCount + v) * 2) * 4;
            if (dp) { mf[dst] = dp[v * 3] ?? 0; mf[dst + 1] = dp[v * 3 + 1] ?? 0; mf[dst + 2] = dp[v * 3 + 2] ?? 0; }
            if (dn) { mf[dst + 4] = dn[v * 3] ?? 0; mf[dst + 5] = dn[v * 3 + 1] ?? 0; mf[dst + 6] = dn[v * 3 + 2] ?? 0; }
          }
        }
        this._mDB = this._buf(mf.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, mf); skVram += mf.byteLength;
      }
      const rSk = scene.skins?.length ? scene.skins : [{ jointMatrices: new Float32Array(64 * 16) }];
      let tJB = 0;
      const spList = rSk.map((sk, idx) => {
        const src = sk?.jointMatrices ?? (ArrayBuffer.isView(sk) ? sk : null);
        // GLTF-16: Use sk.jointCount ?? sk.joints?.length ?? src.length/16 ?? 64
        const jc = Math.max(1, sk?.jointCount ?? sk?.joints?.length ?? (src ? Math.floor(src.length / 16) : 64));
        const bl = jc * 64, o = tJB;
        if (sk?.id !== undefined) this._skinIdMap.set(String(sk.id), idx);
        if (sk?.name !== undefined) this._skinIdMap.set(String(sk.name), idx);
        tJB += Math.ceil(bl / 256) * 256; return { offsetBytes: o, jointCount: jc, byteLength: bl, src };
      });
      const jd = new Float32Array(tJB / 4);
      for (const sp of spList) {
        const bf = sp.offsetBytes / 4;
        if (sp.src?.length) jd.set(sp.src.subarray(0, Math.min(sp.src.length, sp.jointCount * 16)), bf);
        else for (let j = 0; j < sp.jointCount; j++) { const o = bf + j * 16; jd[o] = jd[o + 5] = jd[o + 10] = jd[o + 15] = 1; }
      }
      this._skJB = this._buf(tJB, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, jd);
      this._skins = spList.map(({ offsetBytes, jointCount, byteLength }) => ({ offsetBytes, jointCount, byteLength })); skVram += tJB;
      for (let i = 0; i < instCount; i++) {
        const obj = rawObjects[i], m = obj?.mesh; if (!m || (!m.joints && !m.morphTargets?.length && !m.targets?.length)) continue;
        const sid = instU32[i * 16 + 12], sl = this._slices[sid]; if (!sl) continue;
        const si = skSlots.length, mi = slMB.get(sid) ?? { c: 0, b: 0 };
        const mw = obj.morphWeights ?? obj.weights ?? m.morphWeights ?? [];
        skSlots.push({ i, si, sk: clampV(Number(obj.skinIndex ?? obj.skin ?? 0) | 0, 0, this._skins.length - 1), totalTargets: mi.c, bv: sl.baseVertex, vc: sl.vertexCount, mb: mi.b, initW: mw });
        skByObj.set(i, si);
      }
      if (skSlots.length) {
        const mb = skSlots.length * 256, ma = new ArrayBuffer(mb);
        for (const s of skSlots) {
          this._packMorphSlot(s.initW, s.totalTargets, s.bv, s.vc, s.mb, new Float32Array(ma, s.si * 256, 20), new Uint32Array(ma, s.si * 256, 20));
          this._mMap.set(s.i, { off: s.si * 256, totalTargets: s.totalTargets, bv: s.bv, vc: s.vc, mb: s.mb });
        }
        this._skMB = this._buf(mb, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, ma); skVram += mb;
      }
    }
    this._skSlots = skSlots;

    // Auto-Instance Reordering + Coalesced Batching + Negative Determinant & ReceiveShadow
    let mnX = Infinity, mnY = Infinity, mnZ = Infinity, mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
    const pOrd = new Map(), rawItems = [];
    this._objects = new Array(instCount);
    this._trsCache = new Array(instCount);
    this._objRadii = new Array(instCount);
    this._objBoundsLocal = new Array(instCount);
    const fieldValidPs = [];

    for (let i = 0; i < instCount; i++) {
      const obj = rawObjects?.[i] ?? null;
      this._objects[i] = obj;
      const uo = i * 16, sid = instU32[uo + 12], mid = instU32[uo + 13], pid = instU32[uo + 15];
      let fl = instU32[uo + 14];
      // GPU-10: bit 2 (4) of ids.z = receiveShadow (matches packSceneV2: 4 = receive, 0 = no-receive)
      if (obj?.receiveShadow === false) { fl &= ~4; instU32[uo + 14] = fl; }
      else if (obj) { fl |= 4; instU32[uo + 14] = fl; }

      const sl = this._slices[sid];
      const cx = bF32 ? bF32[i * 4] : instF32[uo + 3], cy = bF32 ? bF32[i * 4 + 1] : instF32[uo + 7], cz = bF32 ? bF32[i * 4 + 2] : instF32[uo + 11];
      const rad = bF32 ? Math.max(Math.abs(bF32[i * 4 + 3]), 0.05) : 1;
      this._centers[i] = [cx, cy, cz];
      this._objRadii[i] = rad;
      this._objBoundsLocal[i] = sl?.bounds ?? { center: [0, 0, 0], radius: 1 };
      const oid = obj?.id ?? `obj_${i}`;
      this._idMap.set(pid, oid); this._idxMap.set(pid, i);
      if (obj?.id !== undefined) this._objIdToIdx.set(String(obj.id), i);
      if (obj?.name !== undefined && !this._objIdToIdx.has(String(obj.name))) this._objIdToIdx.set(String(obj.name), i);
      this._trsCache[i] = {
        pos: obj?.transform?.pos ? [...obj.transform.pos] : [instF32[uo + 3], instF32[uo + 7], instF32[uo + 11]],
        rot: obj?.transform?.rot ? [...obj.transform.rot] : [0, 0, 0],
        scale: obj?.transform?.scale ? [...obj.transform.scale] : [1, 1, 1],
        quat: obj?.transform?.quat ? [...obj.transform.quat] : null,
      };

      const det = det3RowMajor(instF32[uo], instF32[uo + 1], instF32[uo + 2], instF32[uo + 4], instF32[uo + 5], instF32[uo + 6], instF32[uo + 8], instF32[uo + 9], instF32[uo + 10]);
      const negDet = det < 0;
      const vis = Boolean(sl) && (fl & 1) !== 0, cSh = (fl & 2) !== 0, md = this._mCache[mid] ?? {};
      const baseLy = (fl >> 8) & 255;
      const { ly, ds } = this._classifyMaterialLayer(baseLy, md);
      const ss = skByObj.get(i), isSk = ss !== undefined;
      const topo = obj?.topology ?? obj?.mesh?.topology ?? 'triangle-list';
      let po = 0;
      if (vis && ly !== 2 && ly !== 3 && md.fieldGraph?.wgsl) {
        const pair = this._fieldPipe(md.fieldGraph, isSk ? 'skinned' : 'mesh', md.id ?? `mat_${mid}`);
        if (pair) {
          if (pair.validP) fieldValidPs.push(pair.validP);
          if (!pair.invalid) {
            const p = ly === 1 ? (negDet ? pair.cutoutCW : pair.cutout) : (negDet ? pair.opaqueCW : pair.opaque);
            po = pOrd.get(p); if (!po) { po = pOrd.size + 1; pOrd.set(p, po); }
          }
        }
      }
      const grp = !vis ? 2 : isSk ? 1 : 0;
      const sg = (ly === 2 ? 8 : ly === 3 ? 10 : ly === 4 ? 12 : ly === 1 ? (cSh ? 4 : 6) : (cSh ? 0 : 2)) + (negDet ? 1 : 0);
      rawItems.push({ i, sid, sl, mid, vis, cSh, baseLy, ly, ds, negDet, isSk, ss, po, grp, sg, pid, topo, slot: 0, removed: false });
      if (vis && cSh && ly !== 2) {
        mnX = Math.min(mnX, cx - rad); mxX = Math.max(mxX, cx + rad);
        mnY = Math.min(mnY, cy - rad); mxY = Math.max(mxY, cy + rad);
        mnZ = Math.min(mnZ, cz - rad); mxZ = Math.max(mxZ, cz + rad);
      }
    }

    rawItems.sort((a, b) => (a.grp - b.grp) || (a.sid - b.sid) || (a.sg - b.sg) || (a.po - b.po) || (a.i - b.i));
    this._usedInst = instCount;
    this._instCap = Math.max(32, Math.ceil(instCount * 1.5) + 32);
    this._objToSlot = new Int32Array(this._instCap).fill(-1);
    const instBufAB = new ArrayBuffer(this._instCap * RENDER_INSTANCE_BYTES);
    this._instU32 = new Uint32Array(instBufAB);
    this._instF32 = new Float32Array(instBufAB);
    for (let slot = 0; slot < rawItems.length; slot++) {
      const it = rawItems[slot], o = it.i;
      it.slot = slot;
      this._objToSlot[o] = slot;
      this._instU32.set(instU32.subarray(o * 16, o * 16 + 16), slot * 16);
    }
    this._items = rawItems;
    this._instanceBuffer = this._buf(instBufAB.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, instBufAB);

    if (skSlots.length) {
      const ib = this._instanceBuffer ?? this._dum[0], mb = this._mDB ?? this._dum[1];
      for (const s of skSlots) {
        const sp = this._skins[s.sk];
        s.bg = this._bgOf(this._bgl.ms, [{ buffer: ib }, { buffer: this._skJB, offset: sp.offsetBytes, size: sp.byteLength }, { buffer: mb }, { buffer: this._skMB, offset: s.si * 256, size: SKIN_META_BYTES }]);
      }
    }

    this._rebuildDrawLists();

    // Scatter layers (+ live defineMaterial(), maxDistance GPU-11)
    let scTot = 0, scVram = 0; const S_CD = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    for (const sm of scatMeta) {
      const ly = sm.layer, raw = ly.records ?? ly.compact32 ?? ly.buffer;
      let rb;
      if (raw instanceof ArrayBuffer) rb = raw;
      else if (ArrayBuffer.isView(raw)) rb = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
      else if (Array.isArray(raw)) rb = packCompactScatter(ly.materialIndex !== undefined ? raw.map((r) => (r.materialId === undefined ? { ...r, materialId: ly.materialIndex } : r)) : raw);
      else continue;
      const count = Math.floor(rb.byteLength / COMPACT_SCATTER_BYTES); if (count <= 0) continue;
      if (ly.materialIndex > 0 && (new Uint32Array(rb)[6] >>> 16) === 0) {
        rb = rb.slice(0); const u = new Uint32Array(rb), mi = ly.materialIndex << 16;
        for (let k = 0; k < count; k++) if ((u[k * 8 + 6] >>> 16) === 0) u[k * 8 + 6] = (u[k * 8 + 6] & 0xffff) | mi;
      }
      scTot += count;
      if (ly.castShadow !== false) {
        const rf = new Float32Array(rb), br = sm.bounds.radius || 1;
        for (let k = 0; k < count; k++) {
          const x = rf[k * 8], y = rf[k * 8 + 1], z = rf[k * 8 + 2], r = br * Math.abs(rf[k * 8 + 3]);
          mnX = Math.min(mnX, x - r); mxX = Math.max(mxX, x + r); mnY = Math.min(mnY, y - r); mxY = Math.max(mxY, y + r); mnZ = Math.min(mnZ, z - r); mxZ = Math.max(mxZ, z + r);
        }
      }
      const smi = ly.materialIndex ?? (new Uint32Array(rb)[6] >>> 16);
      const sMat = this._mCache[smi] ?? (typeof ly.material === 'object' ? ly.material : null);
      const isC = ly.layer === 'cutout' || Boolean(ly.alphaCutoff || ly.alphaCutout || (sMat?.alphaCutoff ?? sMat?.alphaCutout ?? 0) > 0.01 || sMat?.doubleSided);
      const fp = sMat?.fieldGraph?.wgsl ? this._fieldPipe(sMat.fieldGraph, 'scatter', sMat.id ?? `scat_${smi}`) : null;
      if (fp?.validP) fieldValidPs.push(fp.validP);
      const fpUBg = (fp && !fp.invalid && fp.hasU) ? (this._ensureFieldUniform(smi, fp.fields, sMat?.uniforms)?.bg ?? null) : null;
      const ia = new Int32Array([sm.indexCount, 0, sm.firstIndex, sm.baseVertex, 0]);
      const rB = this._buf(rb.byteLength, S_CD, rb), vB = this._buf(count * 4, GPUBufferUsage.STORAGE);
      const iaB = this._buf(20, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, ia);
      const inB = this._buf(20, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, ia);
      const rbB = this._buf(20, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const cB = this._buf(CULL_UNIFORM_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const rawMd = ly.maxDistance ?? ly.maxDrawDist;
      const md = (rawMd != null && Number.isFinite(rawMd) && rawMd > 0) ? rawMd : 0;
      this._scatterLayers.push({
        count, ic: sm.indexCount, fi: sm.firstIndex, bv: sm.baseVertex, bounds: sm.bounds,
        md, cSh: ly.castShadow !== false, isC,
        cp: fp && !fp.invalid ? (isC ? fp.cutout : fp.opaque) : null, fpPair: fp, uBg: fpUBg,
        rB, vB, iaB, inB, rbB, cB, vis: count,
        cBg: this._bgOf(this._bgl.cl, [{ buffer: cB }, { buffer: rB }, { buffer: vB }, { buffer: inB }]),
        dBg: this._bgOf(this._bgl.sc, [{ buffer: rB }, { buffer: vB }]),
        sBg: this._bgOf(this._bgl.mi, [{ buffer: rB }]),
      });
      scVram += rb.byteLength + count * 4 + 256;
    }

    this._shBndCustom = Number.isFinite(mnX);
    this._shBnd = this._shBndCustom
      ? { center: [(mnX + mxX) * 0.5, (mnY + mxY) * 0.5, (mnZ + mxZ) * 0.5], radius: Math.max(0.05, Math.hypot((mxX - mnX) * 0.5, (mxY - mnY) * 0.5, (mxZ - mnZ) * 0.5)) }
      : { center: [0, 0, 0], radius: 30 };
    this._taaReset = true; this._prevDepthValid = false;
    this._vS = mV.byteLength + mI.byteLength + vCol.byteLength + instBufAB.byteLength + matData.byteLength + scVram + skVram;
    this._telemetry.totalInstances = instCount + scTot;
    if (scene.environment) this.setEnvironment(scene.environment);
    // GPU-38: Always reset lights when scene.lights is omitted!
    this.setLights(Array.isArray(scene.lights) ? scene.lights : []);
    this._rebuildBgs(); this._updVram();

    const need = this._collectNeededPipes();
    const ps = [];
    if (need.length) ps.push(this._ensurePipes(need));
    if (bakeNeedP) ps.push(bakeNeedP);
    if (fieldValidPs.length) ps.push(Promise.all(fieldValidPs));
    return ps.length ? Promise.all(ps).then(() => undefined) : undefined;
  }

  _packMorphSlot(wts, totalTargets, bv, vc, mb, f32, u32) {
    f32.fill(0, 0, 8); u32.fill(0, 8, 16);
    const active = [];
    const len = totalTargets > 0 ? Math.min(wts?.length ?? 0, totalTargets) : 0;
    for (let t = 0; t < len; t++) {
      const w = Number(wts[t]);
      if (Number.isFinite(w) && Math.abs(w) > 1e-5) active.push([t, w]);
    }
    if (active.length > 8) {
      if (!this._warnedMorphLimit) {
        this._warnedMorphLimit = true;
        console.warn(`[Gelatin4] ${active.length} morph targets simultaneously active; using top 8 by magnitude.`);
      }
      active.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
      active.length = 8;
    }
    for (let k = 0; k < active.length; k++) {
      f32[k] = active[k][1];
      u32[8 + k] = active[k][0] >>> 0;
    }
    u32[16] = active.length >>> 0;
    u32[17] = bv >>> 0;
    u32[18] = vc >>> 0;
    u32[19] = mb >>> 0;
  }

  _resolveObjIdx(idOrIdx) {
    if (typeof idOrIdx === 'number') {
      return (Number.isInteger(idOrIdx) && idOrIdx >= 0 && idOrIdx < this._objects.length && this._objects[idOrIdx] !== null) ? idOrIdx : -1;
    }
    if (typeof idOrIdx === 'string') {
      const i = this._objIdToIdx.get(idOrIdx);
      return (i !== undefined && this._objects[i] !== null) ? i : -1;
    }
    return -1;
  }

  _resolveMatIdx(idOrIdx) {
    if (typeof idOrIdx === 'number') {
      return (Number.isInteger(idOrIdx) && idOrIdx >= 0 && idOrIdx < this._mCache.length) ? idOrIdx : -1;
    }
    if (typeof idOrIdx === 'string') {
      if (this._matIdToIdx.has(idOrIdx)) return this._matIdToIdx.get(idOrIdx);
      const oi = this._objIdToIdx.get(idOrIdx);
      if (oi !== undefined) {
        const it = this._items.find((x) => x && !x.removed && x.i === oi);
        if (it) return it.mid;
        const mi = this._objects[oi]?.materialIndex;
        if (typeof mi === 'number' && mi >= 0 && mi < this._mCache.length) return mi;
      }
    }
    return -1;
  }

  updateSkinMatrices(idOrIdx, jm) {
    if (!this.device || !this._skJB || !jm) return false;
    const idx = typeof idOrIdx === 'string' ? (this._skinIdMap.get(idOrIdx) ?? -1) : idOrIdx;
    const sk = this._skins[idx];
    if (!sk) { console.warn(`[Gelatin4] Unknown skin "${idOrIdx}" in updateSkinMatrices.`); return false; }
    const src = jm instanceof Float32Array ? jm : new Float32Array(jm);
    if (src.byteLength <= 0) return false;
    if (src.byteLength > sk.byteLength) {
      console.warn(`[Gelatin4] Skin "${idOrIdx}" received ${src.length / 16} joints, exceeding allocated ${sk.jointCount}.`);
      return false;
    }
    this.device.queue.writeBuffer(this._skJB, sk.offsetBytes, src.buffer, src.byteOffset, src.byteLength);
    return true;
  }

  updateMorphWeights(objIdOrIdx, wts) {
    if (!this.device || !this._skMB || !wts) return false;
    const idx = this._resolveObjIdx(objIdOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown object "${objIdOrIdx}" in updateMorphWeights.`); return false; }
    const info = this._mMap.get(idx);
    if (!info) return false;
    this._packMorphSlot(wts, info.totalTargets, info.bv, info.vc, info.mb, this._mwF, this._mwU);
    this.device.queue.writeBuffer(this._skMB, info.off, this._mwBuf);
    if (this._objects[idx]) this._objects[idx].morphWeights = Array.from(wts);
    if (this._scene?.objects?.[idx]) this._scene.objects[idx].morphWeights = Array.from(wts);
    return true;
  }

  updateMaterial(idOrIdx, desc) {
    if (!this.device || !this._materialBuffer || !desc || typeof desc !== 'object') return false;
    const idx = this._resolveMatIdx(idOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown material/object "${idOrIdx}" in updateMaterial.`); return false; }
    const m = this._mCache[idx];
    const prevKey = `${m.layer ?? ''}:${m.doubleSided ?? false}:${m.transmission ?? 0}:${m.kind ?? ''}:${m.transparent ?? false}:${m.opacity ?? m.alpha ?? 1}:${m.alphaCutoff ?? m.alphaCutout ?? 0}:${m.alphaMode ?? ''}:${m.fieldGraph?.hash ?? ''}`;
    Object.assign(m, desc);
    // Sync color/PBR aliases (GLTF-19)
    if (desc.baseColor !== undefined || desc.color !== undefined || desc.albedo !== undefined) {
      const c = desc.baseColor ?? desc.color ?? desc.albedo;
      m.baseColor = m.albedo = m.color = c;
    }
    if (desc.metallic !== undefined || desc.metalness !== undefined) m.metallic = m.metalness = desc.metallic ?? desc.metalness;
    if (desc.opacity !== undefined || desc.alpha !== undefined) m.opacity = m.alpha = desc.opacity ?? desc.alpha;
    if (desc.alphaCutoff !== undefined || desc.alphaCutout !== undefined) m.alphaCutoff = m.alphaCutout = desc.alphaCutoff ?? desc.alphaCutout;
    if (desc.albedoTexture !== undefined && desc.baseColorTexture === undefined) m.baseColorTexture = desc.albedoTexture;

    // MAIN-4: Write back to scene.materials
    const sm = this._scene?.materials;
    if (Array.isArray(sm) && sm[idx]) {
      Object.assign(sm[idx], desc);
      if (desc.baseColor !== undefined || desc.color !== undefined || desc.albedo !== undefined) {
        const c = desc.baseColor ?? desc.color ?? desc.albedo;
        sm[idx].baseColor = sm[idx].albedo = sm[idx].color = c;
      }
    } else if (sm && typeof sm === 'object' && m.id && sm[m.id]) {
      Object.assign(sm[m.id], desc);
    }

    // Check texture slot updates (GPU-14)
    const texSlots = ['baseColorTexture', 'albedoTexture', 'normalTexture', 'metallicRoughnessTexture', 'ormTexture', 'occlusionTexture', 'emissiveTexture', 'transmissionTexture'];
    for (const sk of texSlots) {
      if (Object.hasOwn(desc, sk)) {
        const canonical = sk === 'albedoTexture' ? 'baseColorTexture' : sk === 'ormTexture' ? 'metallicRoughnessTexture' : sk;
        this.updateTexture(idx, canonical, desc[sk]);
      }
    }

    // Check custom field uniforms update (FIELD-3)
    if (desc.uniforms && m.fieldGraph?.wgsl) {
      const fields = extractFieldUniforms(m.fieldGraph);
      if (fields.length) this._ensureFieldUniform(idx, fields, m.uniforms);
    }

    // Check if layer / pipeline classification changed (GPU-14)
    const nextKey = `${m.layer ?? ''}:${m.doubleSided ?? false}:${m.transmission ?? 0}:${m.kind ?? ''}:${m.transparent ?? false}:${m.opacity ?? m.alpha ?? 1}:${m.alphaCutoff ?? m.alphaCutout ?? 0}:${m.alphaMode ?? ''}:${m.fieldGraph?.hash ?? ''}`;
    if (nextKey !== prevKey) {
      this._rebuildDrawLists();
      const need = this._collectNeededPipes();
      if (need.length) this._ensurePipes(need);
    }

    packMaterialGpu(m, this._mSt, 0, this.pbrBaker?.customLayerMap);
    packMaterialExt(m, this._mExtSt, 0);
    this.device.queue.writeBuffer(this._materialBuffer, idx * MATERIAL_GPU_BYTES, this._mSt);
    this.device.queue.writeBuffer(this._matExtBuffer, idx * MAT_EXT_BYTES, this._mExtSt);
    return true;
  }

  // FIELD-3: Live GPU uniform update for defineMaterial() uniform() parameters (zero shader recompile!)
  setUniform(matIdOrIdx, nameOrMap, value) {
    if (!this.device) return false;
    const idx = this._resolveMatIdx(matIdOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown material/object "${matIdOrIdx}" in setUniform.`); return false; }
    const m = this._mCache[idx];
    if (!m) return false;
    const patch = (typeof nameOrMap === 'object' && nameOrMap !== null) ? nameOrMap : { [String(nameOrMap)]: value };
    m.uniforms = { ...(m.uniforms || {}), ...patch };
    const sm = this._scene?.materials;
    if (Array.isArray(sm) && sm[idx]) sm[idx].uniforms = { ...(sm[idx].uniforms || {}), ...patch };
    else if (sm && typeof sm === 'object' && m.id && sm[m.id]) sm[m.id].uniforms = { ...(sm[m.id].uniforms || {}), ...patch };
    const existing = this._cfUnis.get(idx);
    const fields = existing?.fields ?? (m.fieldGraph?.wgsl ? extractFieldUniforms(m.fieldGraph) : []);
    if (!fields.length) return false;
    this._ensureFieldUniform(idx, fields, m.uniforms);
    return true;
  }

  updateTransform(idOrIdx, tm) {
    if (!this.device || !this._instanceBuffer || !tm) return false;
    const idx = this._resolveObjIdx(idOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown object "${idOrIdx}" in updateTransform.`); return false; }
    const slot = this._objToSlot ? this._objToSlot[idx] : idx;
    if (slot === undefined || slot < 0) return false;

    let m;
    if (ArrayBuffer.isView(tm) || Array.isArray(tm)) {
      if (tm.length < 16) return false;
      m = tm;
      for (let k = 0; k < 16; k++) if (!Number.isFinite(m[k])) { console.warn(`[Gelatin4] Non-finite transform matrix ignored for "${idOrIdx}".`); return false; }
    } else {
      // GPU-15: Merge partial transform with cached TRS!
      const prev = this._trsCache[idx] ?? { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1], quat: null };
      const pos = tm.pos ?? prev.pos;
      const scale = typeof tm.scale === 'number' ? [tm.scale, tm.scale, tm.scale] : tm.scale ?? prev.scale;
      let rot = prev.rot, quat = prev.quat;
      if (tm.quat !== undefined) { quat = tm.quat; if (tm.rot !== undefined) rot = tm.rot; }
      else if (tm.rot !== undefined) { rot = tm.rot; quat = null; }
      for (let k = 0; k < 3; k++) {
        if (!Number.isFinite(pos[k]) || !Number.isFinite(scale[k]) || !Number.isFinite(rot[k])) {
          console.warn(`[Gelatin4] Non-finite transform TRS ignored for "${idOrIdx}".`); return false;
        }
      }
      if (quat) for (let k = 0; k < 4; k++) if (!Number.isFinite(quat[k])) { console.warn(`[Gelatin4] Non-finite quaternion ignored for "${idOrIdx}".`); return false; }
      this._trsCache[idx] = { pos: [pos[0], pos[1], pos[2]], rot: [rot[0], rot[1], rot[2]], scale: [scale[0], scale[1], scale[2]], quat: quat ? [quat[0], quat[1], quat[2], quat[3]] : null };
      m = mat4.fromTRS(pos, rot, scale, quat, this._tM);
      for (let k = 0; k < 16; k++) if (!Number.isFinite(m[k])) { console.warn(`[Gelatin4] Non-finite transform ignored for "${idOrIdx}".`); return false; }
    }

    const r = this._rSt;
    r[0] = m[0]; r[1] = m[4]; r[2] = m[8]; r[3] = m[12];
    r[4] = m[1]; r[5] = m[5]; r[6] = m[9]; r[7] = m[13];
    r[8] = m[2]; r[9] = m[6]; r[10] = m[10]; r[11] = m[14];
    this._instF32?.set(r, slot * 16);
    this.device.queue.writeBuffer(this._instanceBuffer, slot * RENDER_INSTANCE_BYTES, r);

    // MAIN-4: Write back to live object & scene.objects
    const obj = this._objects[idx], scObj = null;
    const trsCopy = this._trsCache[idx];
    const matCopy = new Float32Array(m);
    if (obj) { obj.matrix = matCopy; if (trsCopy) obj.transform = { pos: [...trsCopy.pos], rot: [...trsCopy.rot], scale: [...trsCopy.scale], quat: trsCopy.quat ? [...trsCopy.quat] : null }; }
    if (scObj && scObj !== obj) { scObj.matrix = matCopy; if (trsCopy) scObj.transform = { pos: [...trsCopy.pos], rot: [...trsCopy.rot], scale: [...trsCopy.scale], quat: trsCopy.quat ? [...trsCopy.quat] : null }; }

    // GPU-12: Update world center & expand shadow bounds!
    const lb = this._objBoundsLocal[idx] ?? { center: [0, 0, 0], radius: 1 };
    const wb = transformBounds(lb, m);
    const c = this._centers[idx];
    if (c) { c[0] = wb.center[0]; c[1] = wb.center[1]; c[2] = wb.center[2]; }
    else this._centers[idx] = [wb.center[0], wb.center[1], wb.center[2]];
    this._objRadii[idx] = Math.max(wb.radius, 0.05);
    this.expandShadowBounds(wb.center, wb.radius);

    // GPU-6: Check if determinant sign flipped
    const neg = det3ColMajor(m) < 0;
    const at = this._items[idx], it = at?.i === idx && !at.removed ? at : this._items.find((x) => x && !x.removed && x.i === idx);
    if (it && it.negDet !== neg) {
      it.negDet = neg;
      this._rebuildDrawLists();
      const need = this._collectNeededPipes();
      if (need.length) this._ensurePipes(need);
    }
    return true;
  }
  updateObjectTransform(i, tm) { return this.updateTransform(i, tm); }

  // GPU-17: Fast incremental visibility toggle (< 0.1 ms, 0 GPU allocations)
  setVisible(idOrIdx, visible) {
    if (!this.device || !this._instanceBuffer) return false;
    const idx = this._resolveObjIdx(idOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown object "${idOrIdx}" in setVisible.`); return false; }
    const vis = Boolean(visible);
    const it = this._items.find((x) => x && !x.removed && x.i === idx);
    if (!it) return false;
    it.vis = vis;
    if (this._objects[idx]) this._objects[idx].visible = vis;
    const uo = it.slot * 16 + 14;
    if (this._instU32) {
      this._instU32[uo] = vis ? (this._instU32[uo] | 1) : (this._instU32[uo] & ~1);
      this.device.queue.writeBuffer(this._instanceBuffer, it.slot * RENDER_INSTANCE_BYTES + 56, this._instU32.subarray(uo, uo + 1));
    }
    this._rebuildDrawLists();
    return true;
  }

  _growBuffer(oldBuf, oldBytes, newBytes, usage) {
    const nb = this._buf(newBytes, usage);
    if (oldBuf && oldBytes > 0) {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(oldBuf, 0, nb, 0, Math.min(oldBytes, newBytes));
      this.device.queue.submit([enc.finish()]);
      this.device.queue.onSubmittedWorkDone().then(() => { try { oldBuf.destroy(); } catch {} });
    }
    return nb;
  }

  _ensureVertIndexCap(needV, needI) {
    let grew = false;
    if (needV > this._vCap) {
      const oldCap = this._vCap;
      this._vCap = Math.max(needV, this._vCap * 2, 128);
      this._vertexBuffer = this._growBuffer(this._vertexBuffer, oldCap * VERTEX_STRIDE_BYTES, this._vCap * VERTEX_STRIDE_BYTES, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      this._vColBuf = this._growBuffer(this._vColBuf, oldCap * 4, this._vCap * 4, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      grew = true;
    }
    if (needI > this._iCap) {
      const oldCap = this._iCap;
      this._iCap = Math.max(needI, this._iCap * 2, 384);
      this._indexBuffer = this._growBuffer(this._indexBuffer, oldCap * 4, this._iCap * 4, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      grew = true;
    }
    return grew;
  }

  _uploadMeshData(mesh, baseV, firstI) {
    const pos = mesh.positions, nrm = mesh.normals, uv = mesh.uvs, attr = mesh.attributes;
    const vc = mesh.vertexCount ?? (pos.length / 3);
    const ic = mesh.indexCount ?? (mesh.indices ? mesh.indices.length : vc);
    const verts = new Float32Array(vc * VERTEX_STRIDE_FLOATS);
    for (let v = 0; v < vc; v++) {
      const d = v * VERTEX_STRIDE_FLOATS;
      verts[d] = pos[v * 3]; verts[d + 1] = pos[v * 3 + 1]; verts[d + 2] = pos[v * 3 + 2];
      verts[d + 3] = nrm ? nrm[v * 3] : 0; verts[d + 4] = nrm ? nrm[v * 3 + 1] : 1; verts[d + 5] = nrm ? nrm[v * 3 + 2] : 0;
      verts[d + 6] = uv ? uv[v * 2] : 0; verts[d + 7] = uv ? uv[v * 2 + 1] : 0;
      verts[d + 8] = attr ? attr[v * 4] : 0; verts[d + 9] = attr ? attr[v * 4 + 1] : 1; verts[d + 10] = attr ? attr[v * 4 + 2] : 0; verts[d + 11] = attr ? attr[v * 4 + 3] : 1;
    }
    const idxs = mesh.indices instanceof Uint32Array ? mesh.indices : (mesh.indices ? new Uint32Array(mesh.indices) : Uint32Array.from({ length: vc }, (_, i) => i));
    const vCol = new Uint8Array(vc * 4);
    packVertexColors(mesh, vCol, 0, vc);
    this.device.queue.writeBuffer(this._vertexBuffer, baseV * VERTEX_STRIDE_BYTES, verts);
    this.device.queue.writeBuffer(this._vColBuf, baseV * 4, vCol);
    this.device.queue.writeBuffer(this._indexBuffer, firstI * 4, idxs);
    return { vc, ic, bounds: mesh.bounds ?? computeBounds(pos) };
  }

  // GPU-17: Fast incremental addObject (< 0.5 ms, reuses buffers & mesh slices!)
  addObject(obj) {
    if (!this.initialized || !this.device || !obj?.mesh) return -1;
    // Resolve or append material
    let mid = 0;
    if (typeof obj.materialIndex === 'number' && obj.materialIndex >= 0 && obj.materialIndex < this._mCache.length) mid = obj.materialIndex;
    else if (typeof obj.material === 'number' && obj.material >= 0 && obj.material < this._mCache.length) mid = obj.material;
    else if (typeof obj.material === 'string' && this._matIdToIdx.has(obj.material)) mid = this._matIdToIdx.get(obj.material);
    else if (obj.material && typeof obj.material === 'object') {
      const m = { ...obj.material };
      if (this._freeMatSlots.length) {
        mid = this._freeMatSlots.pop();
        this._mCache[mid] = m;
        if (Array.isArray(this._scene?.materials)) this._scene.materials[mid] = m;
      } else {
        mid = this._mCache.length;
        this._mCache.push(m);
        if (Array.isArray(this._scene?.materials)) this._scene.materials.push(m);
      }
      (this._addedMats ??= new Set()).add(m);
      if (m.id !== undefined) this._matIdToIdx.set(String(m.id), mid);
      if (m.name !== undefined) this._matIdToIdx.set(String(m.name), mid);
      if (this._mCache.length > this._matCap) {
        const oldCap = this._matCap;
        this._matCap = Math.max(this._mCache.length * 2, 16);
        this._materialBuffer = this._growBuffer(this._materialBuffer, oldCap * MATERIAL_GPU_BYTES, this._matCap * MATERIAL_GPU_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
        this._matExtBuffer = this._growBuffer(this._matExtBuffer, oldCap * MAT_EXT_BYTES, this._matCap * MAT_EXT_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
        this._rebuildBgs();
      }
      const texRef = m.baseColorTexture ?? m.albedoTexture;
      if (texRef) this.updateTexture(mid, 'baseColorTexture', texRef);
      packMaterialGpu(m, this._mSt, 0, this.pbrBaker?.customLayerMap);
      packMaterialExt(m, this._mExtSt, 0);
      this.device.queue.writeBuffer(this._materialBuffer, mid * MATERIAL_GPU_BYTES, this._mSt);
      this.device.queue.writeBuffer(this._matExtBuffer, mid * MAT_EXT_BYTES, this._mExtSt);
    }

    // Resolve or append mesh slice
    const mesh = obj.mesh;
    let sid = this._meshToSlice.get(mesh);
    if (sid === undefined) {
      const vc = mesh.vertexCount ?? (mesh.positions.length / 3);
      const ic = mesh.indexCount ?? (mesh.indices ? mesh.indices.length : vc);
      // Try reusing an orphaned slice of matching/larger capacity (prevents growth in spawn_despawn_leak!)
      const usedSids = new Set();
      for (const it of this._items) if (it && !it.removed) usedSids.add(it.sid);
      let reuseIdx = -1;
      for (let s = 0; s < this._slices.length; s++) {
        if (!usedSids.has(s) && this._slices[s].capVerts >= vc && this._slices[s].capIndices >= ic) { reuseIdx = s; break; }
      }
      if (reuseIdx >= 0) {
        const sl = this._slices[reuseIdx];
        this._meshToSlice.delete(sl.mesh);
        const info = this._uploadMeshData(mesh, sl.baseVertex, sl.firstIndex);
        sl.vertexCount = info.vc; sl.indexCount = info.ic; sl.bounds = info.bounds;
        sid = reuseIdx;
      } else {
        this._ensureVertIndexCap(this._usedV + vc, this._usedI + ic);
        const baseVertex = this._usedV, firstIndex = this._usedI;
        const info = this._uploadMeshData(mesh, baseVertex, firstIndex);
        this._usedV += info.vc; this._usedI += info.ic;
        sid = this._slices.length;
        this._slices.push({ baseVertex, firstIndex, vertexCount: info.vc, indexCount: info.ic, capVerts: info.vc, capIndices: info.ic, bounds: info.bounds });
      }
      this._meshToSlice.set(mesh, sid);
      this._slices[sid].mesh = mesh;
    }
    const sl = this._slices[sid];

    // Allocate object index & instance slot (reuse free slots first!)
    const objIdx = this._objects.length;
    let slot;
    if (this._freeSlots.length) slot = this._freeSlots.pop();
    else {
      slot = this._usedInst++;
      if (this._usedInst > this._instCap) {
        const oldCap = this._instCap;
        this._instCap = Math.max(this._usedInst * 2, 32);
        this._instanceBuffer = this._growBuffer(this._instanceBuffer, oldCap * RENDER_INSTANCE_BYTES, this._instCap * RENDER_INSTANCE_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
        const nextAB = new ArrayBuffer(this._instCap * RENDER_INSTANCE_BYTES);
        const nU32 = new Uint32Array(nextAB);
        if (this._instU32) nU32.set(this._instU32.subarray(0, oldCap * 16));
        this._instU32 = nU32; this._instF32 = new Float32Array(nextAB);
        const nextMap = new Int32Array(this._instCap).fill(-1);
        if (this._objToSlot) nextMap.set(this._objToSlot);
        this._objToSlot = nextMap;
        this._rebuildBgs();
      }
    }
    if (objIdx >= this._objToSlot.length) {
      const nextMap = new Int32Array(Math.max(objIdx + 1, this._objToSlot.length * 2)).fill(-1);
      nextMap.set(this._objToSlot); this._objToSlot = nextMap;
    }
    this._objToSlot[objIdx] = slot;

    const pos = obj.pos ?? obj.transform?.pos ?? [0, 0, 0];
    const rot = obj.rot ?? obj.transform?.rot ?? [0, 0, 0];
    const scale = obj.scale ?? obj.transform?.scale ?? [1, 1, 1];
    const quat = obj.quat ?? obj.transform?.quat ?? null;
    const m = obj.matrix ?? mat4.fromTRS(pos, rot, scale, quat, this._tM);
    const layerMap = { opaque: 0, cutout: 1, water: 2, glass: 3, wboit: 4 };
    const baseLy = layerMap[obj.layer ?? 'opaque'] ?? 0;
    const vis = obj.visible !== false, cSh = obj.castShadow !== false, rSh = obj.receiveShadow !== false;
    const oid = obj.id ?? `obj_${objIdx}`;
    const pid = obj.pickId ?? stablePickId(oid);
    const fl = (vis ? 1 : 0) | (cSh ? 2 : 0) | (rSh ? 4 : 0) | (baseLy << 8);

    const fOff = slot * 16;
    this._instF32[fOff] = m[0]; this._instF32[fOff + 1] = m[4]; this._instF32[fOff + 2] = m[8]; this._instF32[fOff + 3] = m[12];
    this._instF32[fOff + 4] = m[1]; this._instF32[fOff + 5] = m[5]; this._instF32[fOff + 6] = m[9]; this._instF32[fOff + 7] = m[13];
    this._instF32[fOff + 8] = m[2]; this._instF32[fOff + 9] = m[6]; this._instF32[fOff + 10] = m[10]; this._instF32[fOff + 11] = m[14];
    this._instU32[fOff + 12] = sid; this._instU32[fOff + 13] = mid; this._instU32[fOff + 14] = fl; this._instU32[fOff + 15] = pid;
    this.device.queue.writeBuffer(this._instanceBuffer, slot * RENDER_INSTANCE_BYTES, this._instU32.subarray(fOff, fOff + 16));

    const entryObj = { ...obj, id: oid, pickId: pid, materialIndex: mid, matrix: new Float32Array(m), transform: { pos: [...pos], rot: [...rot], scale: [...scale], quat: quat ? [...quat] : null } };
    this._objects[objIdx] = entryObj;
    if (Array.isArray(this._scene?.objects)) this._scene.objects.push(entryObj);
    this._trsCache[objIdx] = { pos: [...pos], rot: [...rot], scale: [...scale], quat: quat ? [...quat] : null };
    this._objBoundsLocal[objIdx] = sl.bounds;
    const wb = transformBounds(sl.bounds, m);
    this._centers[objIdx] = [wb.center[0], wb.center[1], wb.center[2]];
    this._objRadii[objIdx] = Math.max(wb.radius, 0.05);
    if (vis && cSh) this.expandShadowBounds(wb.center, wb.radius);
    this._idMap.set(pid, oid); this._idxMap.set(pid, objIdx);
    this._objIdToIdx.set(String(oid), objIdx);
    if (obj.name !== undefined) this._objIdToIdx.set(String(obj.name), objIdx);

    const md = this._mCache[mid] ?? {};
    const { ly, ds } = this._classifyMaterialLayer(baseLy, md);
    this._items.push({
      i: objIdx, slot, sid, sl, mid, vis, cSh, baseLy, ly, ds, negDet: det3ColMajor(m) < 0,
      isSk: false, ss: undefined, pid, topo: obj.topology ?? mesh.topology ?? 'triangle-list', removed: false,
    });
    this._rebuildDrawLists();
    const need = this._collectNeededPipes();
    if (need.length) this._ensurePipes(need);
    this._telemetry.totalInstances++;
    return objIdx;
  }

  // GPU-17: Fast incremental removeObject (< 0.1 ms, frees instance slot for reuse)
  removeObject(idOrIdx) {
    if (!this.device) return false;
    const idx = this._resolveObjIdx(idOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown object "${idOrIdx}" in removeObject.`); return false; }
    const it = this._items.find((x) => x && !x.removed && x.i === idx);
    if (!it) return false;
    it.vis = false; it.removed = true;
    this._freeSlots.push(it.slot);
    if (it.mid > 0 && !this._items.some((x) => x && !x.removed && x.mid === it.mid)) {
      const deadM = this._mCache[it.mid];
      if (deadM && this._addedMats?.has(deadM) && !deadM._extSpec && !deadM.fieldGraph) {
        if (deadM.id !== undefined) this._matIdToIdx.delete(String(deadM.id));
        if (deadM.name !== undefined) this._matIdToIdx.delete(String(deadM.name));
        if (!this._freeMatSlots.includes(it.mid)) this._freeMatSlots.push(it.mid);
      }
    }
    if (this._objToSlot) this._objToSlot[idx] = -1;
    const obj = this._objects[idx];
    if (obj?.id !== undefined) this._objIdToIdx.delete(String(obj.id));
    if (obj?.name !== undefined) this._objIdToIdx.delete(String(obj.name));
    this._idMap.delete(it.pid); this._idxMap.delete(it.pid);
    this._objects[idx] = null;
    if (Array.isArray(this._scene?.objects)) {
      const si = this._scene.objects.findIndex((x) => x && (x === obj || x.id === obj?.id));
      if (si >= 0) this._scene.objects.splice(si, 1);
    }
    this._rebuildDrawLists();
    this._telemetry.totalInstances = Math.max(0, this._telemetry.totalInstances - 1);
    return true;
  }

  // GPU-17: Fast incremental mesh update (< 0.5 ms, reuses slice in-place when possible!)
  updateMesh(idOrIdx, mesh) {
    if (!this.device || !mesh?.positions) return false;
    const idx = this._resolveObjIdx(idOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown object "${idOrIdx}" in updateMesh.`); return false; }
    const it = this._items.find((x) => x && !x.removed && x.i === idx);
    if (!it) return false;

    const vc = mesh.vertexCount ?? (mesh.positions.length / 3);
    const ic = mesh.indexCount ?? (mesh.indices ? mesh.indices.length : vc);
    const curSl = it.sl;
    const shared = this._items.some((x) => x && !x.removed && x !== it && x.sid === it.sid);

    let sl = curSl;
    if (!shared && curSl && vc <= curSl.capVerts && ic <= curSl.capIndices) {
      this._meshToSlice.delete(this._objects[idx]?.mesh);
      const info = this._uploadMeshData(mesh, curSl.baseVertex, curSl.firstIndex);
      curSl.vertexCount = info.vc; curSl.indexCount = info.ic; curSl.bounds = info.bounds;
    } else {
      this._ensureVertIndexCap(this._usedV + vc, this._usedI + ic);
      const baseVertex = this._usedV, firstIndex = this._usedI;
      const info = this._uploadMeshData(mesh, baseVertex, firstIndex);
      this._usedV += info.vc; this._usedI += info.ic;
      const sid = this._slices.length;
      sl = { baseVertex, firstIndex, vertexCount: info.vc, indexCount: info.ic, capVerts: info.vc, capIndices: info.ic, bounds: info.bounds };
      this._slices.push(sl);
      it.sid = sid; it.sl = sl;
      if (this._instU32) {
        this._instU32[it.slot * 16 + 12] = sid;
        this.device.queue.writeBuffer(this._instanceBuffer, it.slot * RENDER_INSTANCE_BYTES + 48, this._instU32.subarray(it.slot * 16 + 12, it.slot * 16 + 13));
      }
    }
    this._meshToSlice.set(mesh, it.sid);
    it.sl.mesh = mesh;
    if (this._objects[idx]) this._objects[idx].mesh = mesh;
    this._objBoundsLocal[idx] = sl.bounds;
    this._rebuildDrawLists();
    return true;
  }
  setMesh(idOrIdx, mesh) { return this.updateMesh(idOrIdx, mesh); }

  // GPU-17 / GPU-14: Fast incremental single-layer texture update (< 0.5 ms!)
  updateTexture(matIdOrIdx, slotOrSrc, maybeSrc) {
    if (!this.initialized || !this.device) return false;
    const idx = this._resolveMatIdx(matIdOrIdx);
    if (idx < 0) { console.warn(`[Gelatin4] Unknown material/object "${matIdOrIdx}" in updateTexture.`); return false; }
    let slot = 'baseColorTexture', rawSrc = slotOrSrc;
    if (typeof slotOrSrc === 'string' && maybeSrc !== undefined) { slot = slotOrSrc; rawSrc = maybeSrc; }
    else if (typeof slotOrSrc === 'string' && ['baseColorTexture', 'albedoTexture', 'normalTexture', 'metallicRoughnessTexture', 'ormTexture', 'occlusionTexture', 'emissiveTexture', 'transmissionTexture'].includes(slotOrSrc)) {
      slot = slotOrSrc; rawSrc = maybeSrc;
    }

    const m = this._mCache[idx];
    const src = resolveExternalTexSource(rawSrc, this._scene);
    m[slot] = rawSrc;
    if (Array.isArray(this._scene?.materials) && this._scene.materials[idx]) this._scene.materials[idx][slot] = rawSrc;

    const fieldMap = { baseColorTexture: 'baseColor', albedoTexture: 'baseColor', normalTexture: 'normal', metallicRoughnessTexture: 'mr', ormTexture: 'mr', occlusionTexture: 'occ', emissiveTexture: 'emissive', transmissionTexture: 'trans' };
    const fKey = fieldMap[slot] ?? 'baseColor';

    const applyToExt = (ext, spec, dec = null) => {
      ext.updateSpec(spec, dec);
      m._extLayer = spec.baseLayer;
      m._extFlags = 1 | (spec.hasEmissive ? 2 : 0) | (this._useSeparateExt ? 16 : 0) | (spec.trans ? 32 : 0);
      m._extSpec = spec;
      packMaterialGpu(m, this._mSt, 0, this.pbrBaker?.customLayerMap);
      packMaterialExt(m, this._mExtSt, 0);
      this.device.queue.writeBuffer(this._materialBuffer, idx * MATERIAL_GPU_BYTES, this._mSt);
      this.device.queue.writeBuffer(this._matExtBuffer, idx * MAT_EXT_BYTES, this._mExtSt);
    };

    const finishSrc = (ext, spec) => {
      if (src && !src.bitmap && !src.rgba && !src.gpuTexture && (src.url || src.bytes) && !(src._key != null && this._texCache.has(src._key))) {
        (async () => {
          try {
            let bm = null;
            if (src.url) { const r = await fetch(src.url); if (!r.ok) throw new Error(`HTTP ${r.status}`); bm = await createImageBitmap(await r.blob()); }
            else if (src.bytes) bm = await createImageBitmap(new Blob([src.bytes], { type: src.mimeType || 'image/png' }));
            if (bm && !this.disposed && this._extMatArrays === ext) {
              if (src._key != null) this._texCache.set(src._key, bm);
              applyToExt(ext, spec, new Map([[src, bm]]));
            }
          } catch (e) { console.error(`[Gelatin4] updateTexture failed for "${m.id ?? idx}":`, e); }
        })();
      } else {
        applyToExt(ext, spec, null);
      }
    };

    // Fast path: reuse existing dedicated layer OR allocate spare layer in-place!
    const ext = this._extMatArrays;
    const srcW = src ? Math.max(src.width || src.bitmap?.width || 0, src.height || src.bitmap?.height || 0) : 0;
    if (ext && (srcW <= ext.size || ext.size >= 2048)) {
      let sp = m._extSpec;
      const shared = sp && this._mCache.some((other, oi) => oi !== idx && other?._extSpec === sp);
      if (sp && !shared && (fKey !== 'emissive' || sp.hasEmissive)) {
        sp[fKey] = src;
        if (slot === 'ormTexture') sp.isOrm = true;
        finishSrc(ext, sp);
        return true;
      }
      const needL = (fKey === 'emissive' || sp?.hasEmissive) ? 2 : 1;
      const alloc = ext.allocateLayers(needL);
      if (alloc >= 0) {
        const nextSpec = sp ? { ...sp, baseLayer: alloc, hasEmissive: needL === 2, [fKey]: src } : { baseLayer: alloc, hasEmissive: needL === 2, baseColor: null, normal: null, mr: null, isOrm: slot === 'ormTexture', occ: null, emissive: null, trans: null, [fKey]: src };
        this._extSpecs.push(nextSpec);
        finishSrc(ext, nextSpec);
        return true;
      }
    }

    // Fallback: create or expand external material arrays
    const maxDim = Math.min(2048, this.device.limits?.maxTextureDimension2D ?? 2048);
    const maxLayers = this.device.limits?.maxTextureArrayLayers ?? 256;
    let p2 = 64; while (p2 < Math.max(srcW, ext?.size ?? 256) && p2 < maxDim) p2 <<= 1;
    const includeBase = ext ? ext.baseCount > 0 : true;
    const nextSpecs = [...(this._extSpecs || [])];
    const baseLayer = (ext ? ext.usedLayers : (includeBase ? this.pbrBaker.layerCount : 0));
    const needL = fKey === 'emissive' ? 2 : 1;
    const sp = { baseLayer, hasEmissive: needL === 2, baseColor: null, normal: null, mr: null, isOrm: slot === 'ormTexture', occ: null, emissive: null, trans: null, [fKey]: src };
    nextSpecs.push(sp);
    const nextExt = createExternalMaterialArrays(this.device, this.pbrBaker, nextSpecs, {
      size: Math.min(p2, maxDim), includeBase, spareLayers: Math.min(8, Math.max(0, maxLayers - baseLayer - needL)), maxLayers, decodedCache: this._texCache,
    });
    try { ext?.destroy(); } catch {}
    this._extMatArrays = nextExt;
    this._extSpecs = nextSpecs;
    finishSrc(nextExt, sp);
    this._rebuildBgs();
    return true;
  }
  setTexture(matIdOrIdx, slotOrSrc, maybeSrc) { return this.updateTexture(matIdOrIdx, slotOrSrc, maybeSrc); }

  setEnvironment(env = {}) {
    if (typeof env === 'string') env = { preset: env };
    if (!env || typeof env !== 'object') return;
    for (const k of Object.keys(env)) {
      if (!KNOWN_ENV_KEYS.has(k) && env[k] !== undefined) console.warn(`[Gelatin4] Unknown environment key "${k}" ignored.`);
    }
    const pk = env.preset ?? env.modeName ?? (typeof env.mode === 'string' ? env.mode : null);
    if (pk && !Object.hasOwn(ENVIRONMENT_PRESETS, pk)) {
      console.warn(`[Gelatin4] Unknown environment preset "${pk}" (valid: ${Object.keys(ENVIRONMENT_PRESETS).join(', ')}).`);
    }
    const base = (pk && ENVIRONMENT_PRESETS[pk]) ? ENVIRONMENT_PRESETS[pk] : this._env;
    const nx = { ...base, ...env };
    if (typeof nx.mode === 'string') nx.mode = ENV_MODES[nx.mode] ?? 0;
    else if (pk && ENV_MODES[pk] !== undefined) nx.mode = ENV_MODES[pk];
    // DOC-6 aliases
    if (env.sunPower !== undefined && env.sunIntensity === undefined) nx.sunIntensity = env.sunPower;
    if (env.bloomIntensity !== undefined && env.bloomStrength === undefined) nx.bloomStrength = env.bloomIntensity;
    if (env.fogColor && !env.skyHorizon) nx.skyHorizon = env.fogColor;
    const rawSunDir = env.sunDir ?? env.sunDirection;
    if (rawSunDir) nx.sunDir = vec3.normalize(rawSunDir);
    else if (env.sunElevation !== undefined || env.sunAzimuth !== undefined || pk) nx.sunDir = sunDirFromAngles(nx.sunElevation ?? 28, nx.sunAzimuth ?? 42);
    for (const k of ['sunColor', 'skyZenith', 'skyHorizon', 'groundColor']) if (env[k] || (k === 'skyHorizon' && env.fogColor)) nx[k] = parseColorLinear(env[k] ?? env.fogColor, base[k], true);
    if (Array.isArray(env.lights)) this.setLights(env.lights);
    if (env.hdri !== undefined) this.setHDRI(env.hdri, env);
    else {
      if (env.hdriIntensity !== undefined) this._hdriIntensity = Number(env.hdriIntensity);
      if (env.hdriRotation !== undefined) this._hdriRotation = Number(env.hdriRotation);
      if (env.hdriBackground !== undefined) this._hdriBg = Boolean(env.hdriBackground);
    }
    this._env = nx; this._writePost();
  }

  setLights(lights = []) {
    this._lights = Array.isArray(lights) ? lights : [];
    if (this._lights.length > MAX_CLUSTER_LIGHTS) {
      console.warn(`[Gelatin4] ${this._lights.length} lights provided; only the first ${MAX_CLUSTER_LIGHTS} are supported.`);
    }
    this._lCnt = Math.min(this._lights.length, MAX_CLUSTER_LIGHTS);
    this._lDirty = true;
    if (this._lCnt > MAX_U_LIGHTS && this._pDef) this._ensurePipes(['cl']);
  }
  updateLights(a, b) { if (typeof a === 'number') return this.updateLight(a, b); this.setLights(a); }
  updateLight(i, d) { if (i >= 0 && i < MAX_CLUSTER_LIGHTS) { this._lights[i] = { ...(this._lights[i] || {}), ...d }; if (i + 1 > this._lCnt) this._lCnt = i + 1; this._lDirty = true; } }

  _packLights() {
    const f = this._lSt, n = this._lCnt, list = this._lights;
    const jobs = [];
    let nextSlice = 0;
    const tmpV = new Float32Array(16), tmpP = new Float32Array(16), tmpVP = new Float32Array(16);

    for (let li = 0; li < n; li++) {
      const o = li * 16, lt = list[li];
      if (!lt || lt.enabled === false) { f[o + 15] = 0; continue; }
      const rawType = lt.type ? String(lt.type).toLowerCase() : null;
      if (rawType && rawType !== 'point' && rawType !== 'spot' && rawType !== 'directional') {
        console.warn(`[Gelatin4] Unsupported light type "${lt.type}" — skipping (supported: point, spot, directional).`);
        f[o + 15] = 0; continue;
      }
      const power = lt.intensity ?? lt.power ?? 10;
      writeColorFast(lt.color, f, o + 4, 1, 0.85, 0.55, true);
      f[o + 7] = power;

      // GLTF-20 / GPU-24: Proper directional light support (position-independent, infinite range)
      if (rawType === 'directional') {
        const ld = lt.dir ?? lt.direction ?? [0, -1, 0];
        const iv = 1 / (Math.hypot(ld[0], ld[1], ld[2]) || 1);
        f[o] = 0; f[o + 1] = 0; f[o + 2] = 0; f[o + 3] = 1e6;
        f[o + 8] = ld[0] * iv; f[o + 9] = ld[1] * iv; f[o + 10] = ld[2] * iv;
        f[o + 11] = -2; f[o + 12] = -2; f[o + 13] = 0.25; f[o + 14] = 0; f[o + 15] = 2;
        continue;
      }

      const lp = lt.pos ?? lt.position ?? [0, 5, 0];
      // GLTF-20: Derive default range from intensity instead of hard 45m cutoff!
      const rng = (lt.range != null && Number.isFinite(lt.range) && lt.range > 0)
        ? lt.range
        : Math.max(45, Math.min(5000, Math.sqrt(Math.max(power, 0.1) / 0.002)));
      f[o] = lp[0]; f[o + 1] = lp[1]; f[o + 2] = lp[2]; f[o + 3] = rng;

      const isSpot = rawType === 'spot' || (!rawType && Boolean(lt.dir || lt.direction || lt.spot));
      let shCode = 0;
      const wantSh = Boolean(lt.castShadow || lt.shadow) && this._shadows;

      if (isSpot) {
        const ld = lt.dir ?? lt.direction ?? [0, -1, 0];
        const iv = 1 / (Math.hypot(ld[0], ld[1], ld[2]) || 1);
        const dx = ld[0] * iv, dy = ld[1] * iv, dz = ld[2] * iv;
        // GPU-24: Read outerAngle / innerAngle aliases alongside outerCone / innerCone
        const outA = lt.outerCone ?? lt.outerAngle ?? lt.spot?.outerConeAngle ?? lt.angle ?? 0.45;
        const innA = lt.innerCone ?? lt.innerAngle ?? lt.spot?.innerConeAngle ?? outA * 0.65;
        f[o + 8] = dx; f[o + 9] = dy; f[o + 10] = dz; f[o + 11] = Math.cos(outA); f[o + 12] = Math.cos(innA);
        if (wantSh && nextSlice < MAX_LOCAL_SHADOWS) {
          const sl = nextSlice++;
          const up = Math.abs(dy) > 0.96 ? [0, 0, 1] : [0, 1, 0];
          mat4.lookAt(lp, [lp[0] + dx, lp[1] + dy, lp[2] + dz], up, tmpV);
          perspective01(clampV(outA * 2 + 0.08, 0.2, 2.95), 1, Math.max(0.1, Math.min(0.5, rng * 0.01)), rng, tmpP);
          mat4.multiply(tmpP, tmpV, tmpVP);
          this._localShMats.set(tmpVP, sl * 16);
          jobs.push(sl);
          shCode = sl + 1; // positive = spot shadow slice
        }
      } else {
        f[o + 8] = 0; f[o + 9] = -1; f[o + 10] = 0; f[o + 11] = -2; f[o + 12] = -2;
        if (wantSh && nextSlice + 6 <= MAX_LOCAL_SHADOWS) {
          const base = nextSlice; nextSlice += 6;
          perspective01(Math.PI * 0.5, 1, Math.max(0.1, Math.min(0.5, rng * 0.01)), rng, tmpP);
          for (let fc = 0; fc < 6; fc++) {
            const [dir, up] = CUBE_FACES[fc];
            mat4.lookAt(lp, [lp[0] + dir[0], lp[1] + dir[1], lp[2] + dir[2]], up, tmpV);
            mat4.multiply(tmpP, tmpV, tmpVP);
            this._localShMats.set(tmpVP, (base + fc) * 16);
            jobs.push(base + fc);
          }
          shCode = -(base + 1); // negative = point 6-face cubemap base slice
        }
      }
      f[o + 13] = lt.radius ?? 0.25; f[o + 14] = shCode; f[o + 15] = 1;
    }
    for (let li = n; li < MAX_U_LIGHTS; li++) f[li * 16 + 15] = 0;
    this._localShJobs = jobs;
    if (jobs.length && this.device) {
      this._ensureLocalShadowTargets();
      this.device.queue.writeBuffer(this._localShMatBuf, 0, this._localShMats);
    }
    if (n > MAX_U_LIGHTS && this.device && this._clL) this.device.queue.writeBuffer(this._clL, 0, f.buffer, 0, n * 64);
    this._lDirty = false;
  }

  setAOVMode(mode) {
    if (typeof mode === 'string') {
      const k = Object.hasOwn(AOV_MODES, mode) ? mode : Object.keys(AOV_MODES).find((x) => x.toLowerCase() === mode.toLowerCase());
      if (!k) {
        console.warn(`[Gelatin4] Unknown AOV mode "${mode}" (valid: ${Object.keys(AOV_MODES).join(', ')}).`);
        return;
      }
      this._aovMode = AOV_MODES[k];
    } else {
      this._aovMode = clampV(Number(mode) | 0, 0, 7);
    }
    this._telemetry.aovMode = Object.keys(AOV_MODES).find((k) => AOV_MODES[k] === this._aovMode) ?? 'beauty';
  }

  _resCtx(pipeline, bindGroupLayout) {
    return {
      device: this.device, queue: this.device.queue, pipeline, bindGroupLayout,
      frameUniformBuffer: this._frameBuffer, mainSceneBindGroupLayout: this._bgl.mainScene,
      mainSceneBindGroup: this._bg.mainScene, msaa: this._msaa, renderer: this,
    };
  }

  _guardCustomPass(entry, module, kind, id) {
    const scopeP = this.device.popErrorScope ? this.device.popErrorScope() : Promise.resolve(null);
    const compP = typeof module?.getCompilationInfo === 'function' ? module.getCompilationInfo().catch(() => null) : Promise.resolve(null);
    entry.validP = Promise.all([scopeP, compP]).then(([err, info]) => {
      const compErrs = info?.messages?.filter((m) => m.type === 'error') ?? [];
      if (err || compErrs.length) {
        entry.invalid = true;
        const detail = compErrs.map((x) => `L${x.lineNum}:${x.linePos} ${x.message}`).join('; ') || err?.message || 'WGSL validation error';
        console.error(`[Gelatin4] Custom ${kind} pass "${id}" WGSL error (pass skipped): ${detail}`);
      }
    });
  }

  addComputePass(dOrId, opts) {
    if (!this.device) throw new Error('addComputePass before init');
    const d = typeof dOrId === 'string' ? { ...(opts || {}), id: dOrId } : dOrId;
    if (!d?.id || !d?.wgsl) throw new Error('addComputePass requires {id,wgsl}');
    if (this._cp.has(d.id)) this.removeCustomPass(d.id);
    this._savedPassDescs.cp.set(d.id, d);
    this.device.pushErrorScope?.('validation');
    const module = this.device.createShaderModule({ code: d.wgsl });
    let bgl = null, layout = 'auto';
    if (Array.isArray(d.bindGroupLayoutEntries)) { bgl = this.device.createBindGroupLayout({ entries: d.bindGroupLayoutEntries }); layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }); }
    const pipeline = this.device.createComputePipeline({ layout, compute: { module, entryPoint: d.entryPoint ?? 'main' } });
    if (!bgl) try { bgl = pipeline.getBindGroupLayout(0); } catch {}
    const entry = {
      id: d.id, kind: 'compute', pipeline, bindGroupLayout: bgl, invalid: false,
      workgroups: d.workgroups ?? [1, 1, 1],
      updateUniforms: d.updateUniforms ?? null, beforeDispatch: d.beforeDispatch ?? null, dispatch: d.dispatch ?? null,
      resources: d.createResources?.(this._resCtx(pipeline, bgl)) ?? {},
    };
    this._guardCustomPass(entry, module, 'compute', d.id);
    this._cp.set(d.id, entry); this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size + this._pkp.size; return entry;
  }

  addRenderPass(dOrId, opts) {
    if (!this.device) throw new Error('addRenderPass before init');
    const d = typeof dOrId === 'string' ? { ...(opts || {}), id: dOrId } : dOrId;
    if (!d?.id || !d?.wgsl) throw new Error('addRenderPass requires {id,wgsl}');
    if (this._rp.has(d.id)) this.removeCustomPass(d.id);
    this._savedPassDescs.rp.set(d.id, d);
    this.device.pushErrorScope?.('validation');
    const module = this.device.createShaderModule({ code: d.wgsl });
    let bgl = Array.isArray(d.bindGroupLayoutEntries) ? this.device.createBindGroupLayout({ entries: d.bindGroupLayoutEntries }) : null;
    const g0 = d.includeMainSceneBindGroup ? this._bgl.mainScene : d.includeFrameBindGroup ? this._bgl.frameOnly : null;
    const layout = g0 ? this.device.createPipelineLayout({ bindGroupLayouts: bgl ? [g0, bgl] : [g0] }) : bgl ? this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }) : 'auto';
    const pipeline = this.device.createRenderPipeline({
      layout,
      vertex: { module, entryPoint: d.vertexEntry ?? 'vs_main', buffers: d.vertexBuffers ?? [] },
      fragment: { module, entryPoint: d.fragmentEntry ?? 'fs_main', targets: [{ format: 'rgba16float', blend: resBlend(d.blend) }] },
      primitive: { topology: d.topology ?? 'triangle-list', cullMode: d.cullMode ?? 'none', frontFace: d.frontFace ?? 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: d.depthWrite ?? false, depthCompare: d.depthCompare ?? 'greater-equal' },
      multisample: d.multisample ?? { count: this._msaa },
    });
    if (!bgl) try { bgl = pipeline.getBindGroupLayout(g0 ? 1 : 0); } catch {}
    const entry = {
      id: d.id, kind: 'render', stage: d.stage === 'transparent' ? 'transparent' : 'postOpaque', depthWrite: Boolean(d.depthWrite),
      pipeline, bindGroupLayout: bgl, invalid: false,
      incF: Boolean(d.includeFrameBindGroup), incM: Boolean(d.includeMainSceneBindGroup),
      includeFrameBindGroup: Boolean(d.includeFrameBindGroup), includeMainSceneBindGroup: Boolean(d.includeMainSceneBindGroup),
      updateUniforms: d.updateUniforms ?? null, draw: d.draw ?? null,
      resources: d.createResources?.(this._resCtx(pipeline, bgl)) ?? {},
    };
    this._guardCustomPass(entry, module, 'render', d.id);
    this._rp.set(d.id, entry); this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size + this._pkp.size; return entry;
  }

  addShadowPass(dOrId, opts) {
    if (!this.device) throw new Error('addShadowPass before init');
    const d = typeof dOrId === 'string' ? { ...(opts || {}), id: dOrId } : dOrId;
    if (!d?.id || !d?.wgsl) throw new Error('addShadowPass requires {id,wgsl}');
    if (this._sp.has(d.id)) this.removeCustomPass(d.id);
    this._savedPassDescs.sp.set(d.id, d);
    this.device.pushErrorScope?.('validation');
    const module = this.device.createShaderModule({ code: d.wgsl });
    let bgl = Array.isArray(d.bindGroupLayoutEntries) ? this.device.createBindGroupLayout({ entries: d.bindGroupLayoutEntries }) : null;
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: bgl ? [this._bgl.sh, bgl] : [this._bgl.sh] });
    const pipeline = this.device.createRenderPipeline({
      layout,
      vertex: { module, entryPoint: d.vertexEntry ?? 'vs_shadow', buffers: d.vertexBuffers ?? [] },
      ...(d.fragmentEntry ? { fragment: { module, entryPoint: d.fragmentEntry, targets: [] } } : {}),
      primitive: { topology: d.topology ?? 'triangle-list', cullMode: d.cullMode ?? 'back', frontFace: d.frontFace ?? 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 },
    });
    if (!bgl) try { bgl = pipeline.getBindGroupLayout(1); } catch {}
    const entry = {
      id: d.id, kind: 'shadow', pipeline, bindGroupLayout: bgl, invalid: false,
      draw: d.draw ?? null, resources: d.createResources?.(this._resCtx(pipeline, bgl)) ?? {},
    };
    this._guardCustomPass(entry, module, 'shadow', d.id);
    this._sp.set(d.id, entry); this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size + this._pkp.size; return entry;
  }

  // GPU-5 / pick_meshlet: Allow meshlet & custom passes to render pick IDs into pickAt()
  addPickPass(dOrId, opts) {
    if (!this.device) throw new Error('addPickPass before init');
    const d = typeof dOrId === 'string' ? { ...(opts || {}), id: dOrId } : dOrId;
    if (!d?.id) throw new Error('addPickPass requires {id, draw}');
    if (this._pkp.has(d.id)) this.removePickPass(d.id);
    this._savedPassDescs.pkp.set(d.id, d);
    let pipeline = d.pipeline ?? null, bgl = null, module = null;
    if (d.wgsl && !pipeline) {
      this.device.pushErrorScope?.('validation');
      module = this.device.createShaderModule({ code: d.wgsl });
      bgl = Array.isArray(d.bindGroupLayoutEntries) ? this.device.createBindGroupLayout({ entries: d.bindGroupLayoutEntries }) : null;
      const g0 = d.includeMainSceneBindGroup ? this._bgl.mainScene : d.includeFrameBindGroup !== false ? this._bgl.frameOnly : null;
      const layout = g0 ? this.device.createPipelineLayout({ bindGroupLayouts: bgl ? [g0, bgl] : [g0] }) : bgl ? this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }) : 'auto';
      pipeline = this.device.createRenderPipeline({
        layout,
        vertex: { module, entryPoint: d.vertexEntry ?? 'vs_pick', buffers: d.vertexBuffers ?? [] },
        fragment: { module, entryPoint: d.fragmentEntry ?? 'fs_pick', targets: [{ format: 'r32uint' }] },
        primitive: { topology: d.topology ?? 'triangle-list', cullMode: d.cullMode ?? 'back', frontFace: d.frontFace ?? 'ccw' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
      });
      if (!bgl) try { bgl = pipeline.getBindGroupLayout(g0 ? 1 : 0); } catch {}
    }
    const entry = {
      id: d.id, kind: 'pick', pipeline, bindGroupLayout: bgl, invalid: false,
      incF: d.includeFrameBindGroup !== false && !d.includeMainSceneBindGroup,
      incM: Boolean(d.includeMainSceneBindGroup),
      draw: d.draw ?? null,
      resources: d.createResources?.(this._resCtx(pipeline, bgl)) ?? {},
    };
    if (module) this._guardCustomPass(entry, module, 'pick', d.id);
    this._pkp.set(d.id, entry); this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size + this._pkp.size; return entry;
  }

  removePickPass(id) {
    const e = this._pkp.get(id);
    if (!e) return;
    if (e.resources) {
      if (typeof e.resources.destroy === 'function') try { e.resources.destroy(); } catch {}
      else { destroyAll(e.resources.buffers ?? []); destroyAll(e.resources.textures ?? []); }
    }
    this._pkp.delete(id); this._savedPassDescs.pkp.delete(id);
    this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size + this._pkp.size;
  }

  removeCustomPass(id) {
    const clean = (e) => { if (!e?.resources) return; if (typeof e.resources.destroy === 'function') try { e.resources.destroy(); } catch {} else { destroyAll(e.resources.buffers ?? []); destroyAll(e.resources.textures ?? []); } };
    for (const [m, sm] of [[this._cp, this._savedPassDescs.cp], [this._rp, this._savedPassDescs.rp], [this._sp, this._savedPassDescs.sp], [this._pkp, this._savedPassDescs.pkp]]) {
      if (m.has(id)) { clean(m.get(id)); m.delete(id); sm.delete(id); }
    }
    this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size + this._pkp.size;
  }
  clearCustomPasses() { for (const id of [...this._cp.keys(), ...this._rp.keys(), ...this._sp.keys(), ...this._pkp.keys()]) this.removeCustomPass(id); }

  _snapVP(c, r, sd, up, zp, zn, zf, out) {
    mat4.lookAt([c[0] + sd[0] * zp, c[1] + sd[1] * zp, c[2] + sd[2] * zp], c, up, this._svM);
    mat4.ortho01(-r, r, -r, r, zn, zf, this._spM); mat4.multiply(this._spM, this._svM, out);
    const hm = this._shSz * 0.5;
    out[12] += (Math.round(out[12] * hm) - out[12] * hm) / hm; out[13] += (Math.round(out[13] * hm) - out[13] * hm) / hm;
  }

  _updFrame(cam, t, vpOverride = null) {
    const cp = cam.pos ?? cam.position ?? cam.eye ?? [0, 3, 10], ct = cam.target ?? cam.lookAt ?? [0, 0, 0], cu = cam.up ?? [0, 1, 0];
    const rf = cam.fovY ?? cam.fov ?? 48, fov = rf > 3.2 ? rf * (Math.PI / 180) : rf;
    const vwW = vpOverride ? Math.max(1, vpOverride[2]) : this.width;
    const vwH = vpOverride ? Math.max(1, vpOverride[3]) : this.height;
    const asp = vwW / Math.max(1, vwH), np = cam.near ?? 0.05, fp = cam.far ?? 1500;
    if (this._hasPrevVp) this._prevVpM.set(this._unjitVpM);
    const svp = cam.viewProjReversedZ ?? cam.viewProj;
    let jx = 0, jy = 0;
    const taaOn = this._taa && this._aovMode === 0 && !vpOverride;
    if (svp) {
      this._unjitVpM.set(svp);
    } else {
      const vw = cam.view ? (this._vM.set(cam.view), this._vM) : mat4.lookAt(cp, ct, cu, this._vM);
      const sp = cam.projReversedZ ?? cam.proj;
      const pm = sp ? (this._pM.set(sp), this._pM) : mat4.perspectiveReversedZ(fov, asp, np, fp, this._pM);
      mat4.multiply(pm, vw, this._unjitVpM);
    }
    // GPU-21: Apply Halton sub-pixel jitter even when viewProjReversedZ is supplied by caller!
    if (taaOn) {
      const hi = this._fi & 15;
      jx = (HALTON_X[hi] - 0.5) * (2 / Math.max(1, this.width));
      jy = (HALTON_Y[hi] - 0.5) * (2 / Math.max(1, this.height));
      const uM = this._unjitVpM, vM = this._vpM;
      for (let c = 0; c < 4; c++) {
        const b = c * 4;
        vM[b] = uM[b] + jx * uM[b + 3];
        vM[b + 1] = uM[b + 1] + jy * uM[b + 3];
        vM[b + 2] = uM[b + 2];
        vM[b + 3] = uM[b + 3];
      }
    } else {
      this._vpM.set(this._unjitVpM);
    }
    if (!this._hasPrevVp) { this._prevVpM.set(this._unjitVpM); this._hasPrevVp = true; }
    mat4.invert(this._vpM, this._ivpM);

    const fwd = vec3.normalize(vec3.sub(ct, cp)), rU = vec3.normalize(vec3.cross(fwd, cu)), uU = vec3.cross(rU, fwd), th = Math.tan(fov * 0.5);
    const e = this._env, sd = vec3.normalize(e.sunDir ?? [0.4, 0.6, 0.65]);
    const shStr = this._shadows ? (e.shadowStrength ?? 1) : 0;

    // GPU-12: Camera-frustum-adaptive Sun CSM (works at any world distance, respects shadowRange)
    const viewDist = Math.max(0.2, vec3.dist(cp, ct));
    const sceneR = Math.max(0.08, this._shBnd.radius);
    const camToScene = vec3.dist(cp, this._shBnd.center);
    let nearR, farR, fDist, farCenter;
    if (e.shadowRange > 0) {
      farR = Math.max(0.08, e.shadowRange * 1.4);
      nearR = Math.max(0.05, e.shadowRange * 0.5);
      fDist = viewDist <= farR * 1.6 ? Math.min(viewDist, Math.max(nearR * 0.72, viewDist - nearR * 0.35)) : Math.min(viewDist, nearR * 0.72);
      farCenter = this._shBnd.center;
    } else if (sceneR <= 120 && camToScene + viewDist <= 145) {
      const distTarget = vec3.dist(this._shBnd.center, ct);
      farCenter = this._shBnd.center;
      farR = Math.max(sceneR * 1.15, distTarget + Math.max(viewDist * 0.55, 4), 0.08);
      nearR = farR > 2.5 ? Math.min(farR * 0.5, Math.max(10, viewDist * 0.6)) : farR * 0.45;
      fDist = Math.min(viewDist, Math.max(nearR * 0.72, viewDist - nearR * 0.35));
    } else {
      // Large scene or camera far from origin: track camera frustum focus!
      farR = clampV(Math.max(viewDist * 1.85, 70), 20, 180);
      nearR = clampV(Math.max(viewDist * 0.45, 10), 4, 38);
      fDist = Math.min(viewDist, nearR * 0.75);
      const farOff = Math.min(viewDist, farR * 0.65);
      farCenter = [cp[0] + fwd[0] * farOff, cp[1] + fwd[1] * farOff, cp[2] + fwd[2] * farOff];
    }
    this._lastFarR = farR;

    if (shStr > 0.001) {
      const lUp = Math.abs(sd[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
      const zp0 = Math.max(farR * 2.5, nearR * 4.5);
      const zp1 = Math.max(farR * 2.6, Math.min(sceneR * 1.5, 450));
      this._snapVP([cp[0] + fwd[0] * fDist, cp[1] + fwd[1] * fDist, cp[2] + fwd[2] * fDist], nearR, sd, lUp, zp0, Math.max(0.02, zp0 * 0.04), zp0 * 2.25, this._s0M);
      this._snapVP(farCenter, farR, sd, lUp, zp1, Math.max(0.05, zp1 * 0.05), zp1 * 2.5, this._s1M);
      extractReversedZFrustumPlanes(this._s0M, this._shPlanes[0]);
      extractReversedZFrustumPlanes(this._s1M, this._shPlanes[1]);
    }
    extractReversedZFrustumPlanes(this._unjitVpM, this._frustumPlanes);

    const f = this._fF, u = this._fU, wd = e.windDir ?? [0.85, 0.52], wl = Math.hypot(wd[0], wd[1]) || 1;
    f.set(this._vpM, 0); f.set(this._ivpM, 16); f.set(this._s0M, 32);
    f.set([
      cp[0], cp[1], cp[2], t, rU[0] * th * asp, rU[1] * th * asp, rU[2] * th * asp, np,
      uU[0] * th, uU[1] * th, uU[2] * th, fp, fwd[0], fwd[1], fwd[2], fov,
      this.width, this.height, 1 / this.width, 1 / this.height,
      sd[0], sd[1], sd[2], e.sunIntensity ?? 4, e.sunColor[0], e.sunColor[1], e.sunColor[2], e.ambientIntensity ?? 0.9,
      e.skyZenith[0], e.skyZenith[1], e.skyZenith[2], e.cloudCoverage ?? 0.4,
      e.skyHorizon[0], e.skyHorizon[1], e.skyHorizon[2], e.fogDensity ?? 0.002,
      e.groundColor[0], e.groundColor[1], e.groundColor[2], e.fogHeightFalloff ?? 0.035,
      e.waterLevel ?? 0, e.windSpeed ?? 8, wd[0] / wl, wd[1] / wl,
      e.exposure ?? 1.08, e.bloomStrength ?? 0.22, e.bloomThreshold ?? 1.15, e.vignette ?? 0.1,
    ], 48);
    u[96] = e.mode ?? 0; u[97] = this._aovMode; u[98] = this._lCnt; u[99] = this._fi >>> 0;
    // GPU-38: Honor empty softboxes: [] cleanly!
    if ((e.mode ?? 0) === 5) {
      const boxes = Array.isArray(e.softboxes) ? e.softboxes : BOXES;
      for (let b = 0; b < 3; b++) {
        const bx = boxes[b];
        if (!bx) {
          f.set([0, 1, 0, 0, 0, 0, 0, 0.28], 100 + b * 8);
        } else {
          const bd = vec3.normalize(bx.dir ?? [0, 1, 0]), bc = parseColorLinear(bx.color, [1, 1, 1], true);
          f.set([bd[0], bd[1], bd[2], bx.intensity ?? 2, bc[0], bc[1], bc[2], bx.width ?? 0.28], 100 + b * 8);
        }
      }
    }
    f.set([this._shSz, clampV(nearR * 0.0018, 0.00012, 0.036), 0.00055, shStr], 124);
    if (this._lDirty) this._packLights();
    f.set(this._lSt.subarray(0, 128), 128);
    f.set(this._s0M, 256); f.set(this._s1M, 272);
    f.set([
      fDist + nearR * 0.85, clampV(farR * 0.002, 0.00015, 0.068), 0.00075, nearR * 0.3,
      (this._ssao || this._ssgi) && this._aovMode === 0 ? 1 : 0,
      this._ssao ? (e.ssaoStrength ?? 0.72) : 0, this._ssgi ? (e.ssgiStrength ?? 0.28) : 0, e.ssaoRadius ?? 0.045,
    ], 288);
    f.set(this._prevVpM, 296);
    // GPU-38: Track HDRI active in hdriParams.w (0=none, 1=IBL only, 2=IBL+bg) separately from intensity!
    const hAct = Boolean(this._hdriEnv?.isActive);
    f.set([
      hAct ? this._hdriIntensity : 0,
      this._hdriRotation,
      hAct ? Math.max(0, (this._hdriEnv.mipCount || 6) - 1) : 0,
      hAct ? (this._hdriBg ? 2 : 1) : 0,
      this._ssr && this._aovMode === 0 ? (e.ssrStrength ?? 0.85) : 0,
      taaOn ? (this._taaReset ? 1.0 : 0.10) : 0,
      jx, jy,
    ], 312);
    this.device.queue.writeBuffer(this._frameBuffer, 0, this._fBuf);
    return cp;
  }

  _drawB(p, list, pipe, useCol = true, uBg = null) {
    if (!list.length) return 0;
    if (useCol && this._vColBuf) p.setVertexBuffer(1, this._vColBuf);
    p.setBindGroup(1, this._bg.mi);
    if (uBg) p.setBindGroup(2, uBg);
    p.setPipeline(typeof pipe === 'string' ? this._pipe(pipe) : pipe);
    for (let i = 0; i < list.length; i++) { const b = list[i]; p.drawIndexed(b.ic, b.n, b.fi, b.bv, b.fI); }
    return list.length;
  }

  _drawSk(p, list, pipe, shOnly = false, useCol = true, uBg = null) {
    if (!list.length || !this._skVB) return 0;
    p.setVertexBuffer(1, this._skVB);
    if (useCol && this._vColBuf) p.setVertexBuffer(2, this._vColBuf);
    if (uBg) p.setBindGroup(2, uBg);
    p.setPipeline(typeof pipe === 'string' ? this._pipe(pipe) : pipe);
    let dc = 0;
    for (let i = 0; i < list.length; i++) {
      const d = list[i]; if (shOnly && !d.cSh) continue;
      p.setBindGroup(1, d.bg); p.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot); dc++;
    }
    return dc;
  }

  _fs(enc, view, pipe, bg, loadOp = 'clear', viewport = null) {
    const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    if (viewport) {
      const [vx, vy, vw, vh] = viewport;
      p.setViewport(vx, vy, vw, vh, 0, 1);
      p.setScissorRect(Math.max(0, Math.floor(vx)), Math.max(0, Math.floor(vy)), Math.max(1, Math.floor(vw)), Math.max(1, Math.floor(vh)));
    }
    p.setPipeline(typeof pipe === 'string' ? this._pipe(pipe) : pipe); p.setBindGroup(0, bg); p.draw(3, 1, 0, 0); p.end();
  }

  _shPass(enc, li, depthView, bg, hasG, ctx, isLocal = false) {
    let dc = 0;
    const sp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: depthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    sp.setBindGroup(0, bg);
    const farTexel = (2 * this._lastFarR) / Math.max(this._shSz, 256);
    if (hasG) {
      sp.setVertexBuffer(0, this._vertexBuffer); sp.setIndexBuffer(this._indexBuffer, 'uint32');
      dc += this._drawB(sp, this._bSO, 'shO', false)
        + this._drawB(sp, this._bSOCW, 'shOCW', false)
        + this._drawB(sp, this._bSC, 'shC', false)
        + this._drawSk(sp, this._dSO, 'shSO', true, false)
        + this._drawSk(sp, this._dSOCW, 'shSOCW', true, false)
        + this._drawSk(sp, this._dSC, 'shSC', true, false)
        + this._drawSk(sp, this._dSCCW, 'shSC', true, false);
      for (const b of this._dCF) if (b.sk) dc += this._drawSk(sp, b.d, b.c ? 'shSC' : 'shSO', true, false);
      for (const s of this._scatterLayers) {
        // GPU-11: Skip far cascade only when mesh radius is smaller than half a shadow texel
        if (!s.cSh || (!isLocal && li === 1 && s.bounds.radius < farTexel * 0.5)) continue;
        sp.setPipeline(this._pipe(s.isC ? 'shScC' : 'shScO')); sp.setBindGroup(1, s.sBg); sp.drawIndexed(s.ic, s.count, s.fi, s.bv, 0); dc++;
      }
    }
    if (!isLocal) {
      const shVp = li === 0 ? this._s0M : this._s1M;
      const shPl = this._shPlanes[li];
      for (const s of this._sp.values()) {
        if (s.invalid) continue;
        sp.setPipeline(s.pipeline);
        s.draw?.(sp, { ...ctx, cascadeIndex: li, shadowViewProj: shVp, shadowFrustumPlanes: shPl, pipeline: s.pipeline, resources: s.resources }); dc++;
      }
    }
    sp.end(); return dc;
  }

  render(camera, timeSec = 0, renderOpts = {}) {
    if (!this.initialized || this.disposed || this._deviceLost) return false;
    // MAIN-13: Honor renderOpts.force and return boolean indicating whether frame was submitted!
    if (!this._benchMode && !renderOpts?.force && this._inFlight >= 2) return false;
    this._lastCam = camera;
    const t0 = performance.now(), dt = this._fi === 0 ? 1 / 60 : clampV(timeSec - this._lt, 0.0001, 0.1);
    this._lt = timeSec;
    const vpOpt = Array.isArray(renderOpts?.viewport) && renderOpts.viewport.length >= 4 ? renderOpts.viewport : null;
    const camPos = this._updFrame(camera, timeSec, vpOpt), rt = this._rt, bg = this._bg;
    for (const s of this._scatterLayers) {
      this._cF.set(this._frustumPlanes, 0);
      this._cU.set([s.count, s.ic, s.fi, s.bv >>> 0], 24);
      this._cF.set([camPos[0], camPos[1], camPos[2], s.md, s.bounds.center[0], s.bounds.center[1], s.bounds.center[2], s.bounds.radius], 28);
      this.device.queue.writeBuffer(s.cB, 0, this._cBuf);
    }
    const ctx = {
      device: this.device, queue: this.device.queue, renderer: this, time: timeSec, dt, camera, frameIndex: this._fi,
      width: this.width, height: this.height, msaa: this._msaa, frustumPlanes: this._frustumPlanes,
      shadowViewProj0: this._s0M, shadowViewProj1: this._s1M,
      shadowFrustumPlanes0: this._shPlanes[0], shadowFrustumPlanes1: this._shPlanes[1],
      mainSceneBindGroup: bg.mainScene, frameBindGroup: bg.frameOnly, frameUniformBuffer: this._frameBuffer,
    };
    for (const c of this._cp.values()) if (!c.invalid) c.updateUniforms?.({ ...ctx, resources: c.resources });
    for (const r of this._rp.values()) if (!r.invalid) r.updateUniforms?.({ ...ctx, resources: r.resources });

    const enc = this.device.createCommandEncoder();
    let dc = 0, tris = this._bTris ?? 0;

    for (const c of this._cp.values()) {
      if (c.invalid) continue;
      if (c.beforeDispatch) {
        // GPU-34: Support both beforeDispatch(ctx) with ctx.encoder/ctx.renderer AND beforeDispatch(enc) / beforeDispatch(enc, ctx)!
        const bCtx = {
          ...ctx, encoder: enc, resources: c.resources,
          beginComputePass: (...a) => enc.beginComputePass(...a),
          beginRenderPass: (...a) => enc.beginRenderPass(...a),
          copyBufferToBuffer: (...a) => enc.copyBufferToBuffer(...a),
          copyTextureToTexture: (...a) => enc.copyTextureToTexture(...a),
          copyTextureToBuffer: (...a) => enc.copyTextureToBuffer(...a),
          copyBufferToTexture: (...a) => enc.copyBufferToTexture(...a),
          clearBuffer: (...a) => enc.clearBuffer(...a),
        };
        if (c.beforeDispatch.length >= 2) c.beforeDispatch(enc, bCtx);
        else c.beforeDispatch(bCtx);
      }
      const p = enc.beginComputePass(); p.setPipeline(c.pipeline);
      if (c.resources?.bindGroups) c.resources.bindGroups.forEach((g, bi) => g && p.setBindGroup(bi, g));
      else if (c.resources?.bindGroup) p.setBindGroup(0, c.resources.bindGroup);
      if (c.dispatch) c.dispatch(p, { ...ctx, resources: c.resources });
      else { const wg = typeof c.workgroups === 'function' ? c.workgroups({ ...ctx, resources: c.resources }) : c.workgroups; p.dispatchWorkgroups(wg[0] ?? 1, wg[1] ?? 1, wg[2] ?? 1); }
      p.end();
    }
    if (this._lCnt > MAX_U_LIGHTS) {
      const lp = enc.beginComputePass(); lp.setPipeline(this._pipe('cl')); lp.setBindGroup(0, bg.cl); lp.dispatchWorkgroups(36, 1, 1); lp.end();
    }
    if (this._scatterLayers.length) {
      for (const s of this._scatterLayers) enc.copyBufferToBuffer(s.iaB, 0, s.inB, 0, 20);
      const cp = enc.beginComputePass(); cp.setPipeline(this._pipe('cull'));
      for (const s of this._scatterLayers) { cp.setBindGroup(0, s.cBg); cp.dispatchWorkgroups(Math.ceil(s.count / 64), 1, 1); }
      cp.end();
    }

    const hasG = Boolean(this._vertexBuffer && this._indexBuffer);
    const hasSp = [...this._sp.values()].some((s) => !s.invalid);
    const runSh = this._shadows && (this._env.shadowStrength ?? 1) > 0.001 && (hasG || hasSp);
    if (runSh) {
      dc += this._shPass(enc, 0, this._shLV[0], bg.sh0, hasG, ctx, false)
        + this._shPass(enc, 1, this._shLV[1], bg.sh1, hasG, ctx, false);
    }
    // Spot & Point light shadow maps!
    if (this._shadows && this._localShJobs.length && this._ptShLV && hasG) {
      for (let j = 0; j < this._localShJobs.length; j++) {
        const sl = this._localShJobs[j];
        dc += this._shPass(enc, 2 + sl, this._ptShLV[sl], bg.shLoc[sl], hasG, ctx, true);
      }
    }

    const hasTr = [...this._rp.values()].some((r) => !r.invalid && r.stage === 'transparent');
    const needTr = this._bW.length > 0 || this._dG.length > 0 || this._dB.length > 0 || hasTr;
    const runAo = (this._ssao || this._ssgi) && this._aovMode === 0, msaa = this._msaa > 1;
    const runSsr = this._ssr && this._aovMode === 0 && Boolean(rt.ssrv);
    const runTaa = this._taa && this._aovMode === 0 && !vpOpt && Boolean(rt.tAv && rt.tBv);
    const needDepth = needTr || runAo || runSsr || runTaa || this._extDepthReq > 0;
    const runCustomRp = (pass, stg, dwFilter = null) => {
      for (const r of this._rp.values()) {
        if (r.invalid || r.stage !== stg) continue;
        if (dwFilter !== null && r.depthWrite !== dwFilter) continue;
        pass.setPipeline(r.pipeline);
        if (r.incM) pass.setBindGroup(0, bg.mainScene); else if (r.incF) pass.setBindGroup(0, bg.frameOnly);
        r.draw?.(pass, { ...ctx, pipeline: r.pipeline, resources: r.resources }); dc++;
      }
    };

    {
      const ca = msaa
        ? { view: rt.hmv, resolveTarget: needTr ? rt.ocv : rt.hv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: needTr ? 'store' : 'discard' }
        : { view: rt.hv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' };
      const mp = enc.beginRenderPass({ colorAttachments: [ca], depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: needDepth ? 'store' : 'discard' } });
      if (hasG) {
        mp.setVertexBuffer(0, this._vertexBuffer); mp.setIndexBuffer(this._indexBuffer, 'uint32'); mp.setBindGroup(0, bg.mainScene);
        dc += this._drawB(mp, this._bO, 'pO')
          + this._drawB(mp, this._bOCW, 'pOCW')
          + this._drawB(mp, this._bC, 'pC')
          + this._drawB(mp, this._bCCW, 'pCCW')
          + this._drawB(mp, this._bLine, 'pLine')
          + this._drawB(mp, this._bLineStrip, 'pLineStrip')
          + this._drawB(mp, this._bPoint, 'pPoint')
          + this._drawSk(mp, this._dSO, 'pSO')
          + this._drawSk(mp, this._dSOCW, 'pSOCW')
          + this._drawSk(mp, this._dSC, 'pSC')
          + this._drawSk(mp, this._dSCCW, 'pSCCW');
        for (const b of this._dCF) dc += b.sk ? this._drawSk(mp, b.d, b.p, false, true, b.uBg) : this._drawB(mp, b.b, b.p, true, b.uBg);
        for (const s of this._scatterLayers) {
          const spipe = (s.cp && !s.fpPair?.invalid) ? s.cp : this._pipe(s.isC ? 'pScC' : 'pScO');
          mp.setPipeline(spipe); mp.setBindGroup(1, s.dBg);
          if (s.uBg && s.cp && !s.fpPair?.invalid) mp.setBindGroup(2, s.uBg);
          mp.drawIndexedIndirect(s.inB, 0);
          dc++; tris += Math.round((s.ic / 3) * s.vis);
        }
      }
      runCustomRp(mp, 'postOpaque', true);
      mp.setPipeline(this._pipe('sky')); mp.setBindGroup(0, bg.sky); mp.draw(3, 1, 0, 0); dc++;
      runCustomRp(mp, 'postOpaque', false);
      mp.end();
    }

    if (needDepth) {
      if (msaa) {
        const dp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
        dp.setPipeline(this._pipe('dRes')); dp.setBindGroup(0, bg.dRes); dp.draw(3, 1, 0, 0); dp.end(); dc++;
      } else enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, [this.width, this.height, 1]);
      this._prevDepthValid = true;
    }

    if (runAo) {
      if (!msaa && needTr) enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, [this.width, this.height, 1]);
      this._fs(enc, rt.sAv, 'sGen', needTr ? bg.sgO : bg.sgH);
      this._fs(enc, rt.sBv, 'sBlr', bg.sbH); this._fs(enc, rt.sAv, 'sBlr', bg.sbV); dc += 3;
    }

    if (needTr) {
      if (!msaa && !runAo) enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, [this.width, this.height, 1]);
      const tp = enc.beginRenderPass({
        colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: rt.hv, loadOp: 'load', storeOp: 'discard' } : { view: rt.hv, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: rt.dv, depthLoadOp: 'load', depthStoreOp: 'discard' },
      });
      if (hasG) {
        tp.setVertexBuffer(0, this._vertexBuffer); tp.setIndexBuffer(this._indexBuffer, 'uint32');
        if (this._bW.length || this._dG.length) {
          tp.setBindGroup(0, bg.tr); tp.setBindGroup(1, bg.mi);
          dc += this._drawB(tp, this._bW, 'w', false);
          if (this._dG.length) {
            for (const d of this._dG) { const c = this._centers[d.oi] ?? [0, 0, 0]; d.d2 = (c[0] - camPos[0]) ** 2 + (c[1] - camPos[1]) ** 2 + (c[2] - camPos[2]) ** 2; }
            if (this._dG.length > 1) this._dG.sort((a, b) => b.d2 - a.d2);
            for (const d of this._dG) {
              if (d.isSk && this._skVB) {
                tp.setVertexBuffer(1, this._skVB); if (this._vColBuf) tp.setVertexBuffer(2, this._vColBuf);
                tp.setBindGroup(1, d.bg);
                tp.setPipeline(this._pipe(d.neg ? 'gSBCW' : 'gSB')); tp.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot);
                tp.setPipeline(this._pipe(d.neg ? 'gSFCW' : 'gSF')); tp.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot);
              } else {
                if (this._vColBuf) tp.setVertexBuffer(1, this._vColBuf);
                tp.setBindGroup(1, bg.mi);
                tp.setPipeline(this._pipe(d.neg ? 'gBCW' : 'gB')); tp.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot);
                tp.setPipeline(this._pipe(d.neg ? 'gFCW' : 'gF')); tp.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot);
              }
              dc += 2;
            }
          }
        }
        // GPU-1 / GLTF-4: Back-to-front sorted alpha-blended meshes (opaque + skinned + mirrored + doubleSided!)
        if (this._dB.length) {
          tp.setBindGroup(0, bg.mainScene);
          for (const d of this._dB) { const c = this._centers[d.oi] ?? [0, 0, 0]; d.d2 = (c[0] - camPos[0]) ** 2 + (c[1] - camPos[1]) ** 2 + (c[2] - camPos[2]) ** 2; }
          if (this._dB.length > 1) this._dB.sort((a, b) => b.d2 - a.d2);
          for (const d of this._dB) {
            const p = typeof d.pipe === 'string' ? this._pipe(d.pipe) : d.pipe;
            tp.setPipeline(p);
            if (d.uBg) tp.setBindGroup(2, d.uBg);
            if (d.isSk && this._skVB) {
              tp.setVertexBuffer(1, this._skVB); if (this._vColBuf) tp.setVertexBuffer(2, this._vColBuf);
              tp.setBindGroup(1, d.bg);
            } else {
              if (this._vColBuf) tp.setVertexBuffer(1, this._vColBuf);
              tp.setBindGroup(1, bg.mi);
            }
            tp.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot); dc++;
          }
        }
      }
      runCustomRp(tp, 'transparent'); tp.end();
    }

    if (runSsr) { this._fs(enc, rt.ssrv, 'ssr', bg.ssr); dc++; }

    let b0Bg = bg.b0, compBg = bg.comp;
    if (runTaa) {
      const writeB = this._taaIdx === 0;
      this._fs(enc, writeB ? rt.tBv : rt.tAv, 'taa', writeB ? bg.taa0 : bg.taa1); dc++;
      b0Bg = writeB ? bg.b0B : bg.b0A; compBg = writeB ? bg.compB : bg.compA;
      this._taaIdx ^= 1; this._taaReset = false;
    }

    if (this._aovMode === 0 && (this._env.bloomStrength ?? 0.22) > 0.001) {
      this._fs(enc, rt.b0v, 'bBr', b0Bg); this._fs(enc, rt.b1v, 'bDn', bg.b1); this._fs(enc, rt.b2v, 'bDn', bg.b2);
      this._fs(enc, rt.b1v, 'bUp', bg.b3, 'load'); this._fs(enc, rt.b0v, 'bUp', bg.b4, 'load'); dc += 5;
    }

    // Support renderOpts.targetTexture (render-to-texture) and renderOpts.viewport/clear (two_views)
    let outView, compPipe = this._pipe('comp');
    if (renderOpts?.targetTexture) {
      const tt = renderOpts.targetTexture;
      if (typeof tt.createView === 'function') { outView = tt.createView(); compPipe = this._compPipeFor(tt.format); }
      else { outView = tt; compPipe = this._compPipeFor(renderOpts.targetFormat ?? this.swapFormat); }
    } else {
      outView = this.context.getCurrentTexture().createView();
    }
    const compLoadOp = renderOpts?.clear === false ? 'load' : 'clear';
    this._fs(enc, outView, compPipe, compBg, compLoadOp, vpOpt); dc++;

    const doRb = this._scatterLayers.length > 0 && !this._rbPend && (this._fi % 30 === 0);
    if (doRb) for (const s of this._scatterLayers) enc.copyBufferToBuffer(s.inB, 0, s.rbB, 0, 20);
    this.device.queue.submit([enc.finish()]);
    if (!this._benchMode) {
      this._inFlight++;
      this.device.queue.onSubmittedWorkDone().then(() => { this._inFlight = Math.max(0, this._inFlight - 1); }, () => { this._inFlight = Math.max(0, this._inFlight - 1); });
    }
    if (doRb) {
      this._rbPend = true;
      Promise.all(this._scatterLayers.slice().map(async (s) => {
        try { await s.rbB.mapAsync(GPUMapMode.READ); const v = new Uint32Array(s.rbB.getMappedRange(0, 20))[1]; s.rbB.unmap(); s.vis = v; return Math.max(0, s.count - v); } catch { return 0; }
      })).then((cs) => { if (!this.disposed) this._telemetry.culledInstances = cs.reduce((a, b) => a + b, 0); this._rbPend = false; });
    }

    const t1 = performance.now();
    this._telemetry.cpuSubmitMs = t1 - t0; this._telemetry.drawCalls = dc; this._telemetry.triangles = tris;
    if (this._ftS > 0) {
      this._ft[this._ftC] = t1 - this._ftS; this._ftC = (this._ftC + 1) % 60; if (this._ftN < 60) this._ftN++;
      const s = Array.from(this._ft.subarray(0, this._ftN)).sort((a, b) => a - b), p50 = s[this._ftN >> 1], p95 = s[Math.min(this._ftN - 1, Math.floor(this._ftN * 0.95))];
      this._telemetry.frameMsP50 = Number(p50.toFixed(2)); this._telemetry.frameMsP95 = Number(p95.toFixed(2)); this._telemetry.fps = p50 > 0.01 ? Math.round(1000 / p50) : 0;
    }
    this._ftS = t1; this._fi++;
    return true;
  }

  // GPU-5 / GPU-35 / pick_meshlet: Serialized pick queue, cutout + backface culling + custom pick passes!
  pickAt(x, y) {
    const run = async () => {
      const hasG = Boolean(this._vertexBuffer && this._indexBuffer);
      const hasCustomPk = [...this._pkp.values()].some((e) => !e.invalid);
      if (!this.initialized || this.disposed || this._deviceLost || (!hasG && !hasCustomPk)) {
        return { hit: false, pickId: 0, objectId: null, id: null, name: null, objectIndex: -1, x: Math.floor(x || 0), y: Math.floor(y || 0) };
      }
      const px = clampV(Math.floor(x), 0, this.width - 1), py = clampV(Math.floor(y), 0, this.height - 1), rt = this._rt;
      if (!rt.pk) {
        rt.pk = this._tex(this.width, this.height, 'r32uint', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC); rt.pkv = rt.pk.createView();
        rt.pd = this._tex(this.width, this.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT); rt.pdv = rt.pd.createView();
      }
      if (!this._pkRB) this._pkRB = this._buf(256, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const pkK = [];
      if (this._bPO.length) pkK.push('pk');
      if (this._bPOCW.length) pkK.push('pkCW');
      if (this._bPC.length) pkK.push('pkC');
      if (this._dSPO.length) pkK.push('pkS');
      if (this._dSPOCW.length) pkK.push('pkSCW');
      if (this._dSPC.length) pkK.push('pkSC');
      if (this._scatterLayers.length) pkK.push('pkScO', 'pkScC');
      if (pkK.length) await this._ensurePipes(pkK);
      const enc = this.device.createCommandEncoder();
      const p = enc.beginRenderPass({ colorAttachments: [{ view: rt.pkv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }], depthStencilAttachment: { view: rt.pdv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      if (hasG) {
        p.setVertexBuffer(0, this._vertexBuffer); p.setIndexBuffer(this._indexBuffer, 'uint32'); p.setBindGroup(0, this._bg.pk);
        this._drawB(p, this._bPO, 'pk');
        this._drawB(p, this._bPOCW, 'pkCW');
        this._drawB(p, this._bPC, 'pkC');
        this._drawSk(p, this._dSPO, 'pkS');
        this._drawSk(p, this._dSPOCW, 'pkSCW');
        this._drawSk(p, this._dSPC, 'pkSC');
        for (const s of this._scatterLayers) { p.setPipeline(this._pipe(s.isC ? 'pkScC' : 'pkScO')); p.setBindGroup(1, s.dBg); p.drawIndexedIndirect(s.inB, 0); }
      }
      if (hasCustomPk) {
        const pkCtx = {
          device: this.device, queue: this.device.queue, encoder: enc, renderer: this,
          width: this.width, height: this.height, camera: this._lastCam,
          frameBindGroup: this._bg.frameOnly, mainSceneBindGroup: this._bg.mainScene,
          pickColorFormat: 'r32uint', pickDepthFormat: 'depth32float',
        };
        for (const pk of this._pkp.values()) {
          if (pk.invalid) continue;
          if (pk.pipeline) {
            p.setPipeline(pk.pipeline);
            if (pk.incM) p.setBindGroup(0, this._bg.mainScene);
            else if (pk.incF) p.setBindGroup(0, this._bg.frameOnly);
          }
          pk.draw?.(p, { ...pkCtx, pipeline: pk.pipeline, resources: pk.resources });
        }
      }
      p.end();
      enc.copyTextureToBuffer({ texture: rt.pk, origin: [px, py, 0] }, { buffer: this._pkRB, bytesPerRow: 256 }, [1, 1, 1]);
      this.device.queue.submit([enc.finish()]);
      let pickId = 0;
      try {
        await this._pkRB.mapAsync(GPUMapMode.READ);
        pickId = new Uint32Array(this._pkRB.getMappedRange(0, 4))[0];
      } finally {
        try { this._pkRB.unmap(); } catch {}
      }
      const objId = this._idMap.get(pickId) ?? null;
      const objIdx = this._idxMap.get(pickId) ?? -1;
      return { hit: pickId !== 0, pickId, objectId: objId, id: objId, name: objId, objectIndex: objIdx, x: px, y: py };
    };
    const next = this._pickQueue.then(run, run);
    this._pickQueue = next.catch(() => {});
    return next;
  }

  _updVram() { this._telemetry.vramEstimateMB = Number(((this._vP + this._vR + this._vS) / 1048576).toFixed(2)); }
  getTelemetry() { return { ...this._telemetry, cpuSubmitMs: Number(this._telemetry.cpuSubmitMs.toFixed(2)) }; }

  async runGpuBenchmark(frames = 120, camera = null) {
    const n = Math.max(1, Number(frames) | 0);
    if (!this.initialized || this.disposed || !this.device) return { frames: 0, wallMsPerFrame: 0, uncappedFps: 0 };
    const cam = camera ?? this._lastCam ?? { eye: [0, 3, 10], target: [0, 0, 0] }, tb = this._lt || 0;
    this._benchMode = true;
    try {
      this.render(cam, tb); this.render(cam, tb + 1 / 60); await this.device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let i = 0; i < n; i++) this.render(cam, tb + (i + 2) / 60);
      await this.device.queue.onSubmittedWorkDone();
      const ms = Math.max(0.001, performance.now() - t0), w = ms / n;
      return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number(w.toFixed(3)), uncappedFps: Number((1000 / w).toFixed(1)) };
    } finally { this._benchMode = false; this._inFlight = 0; }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true; this.initialized = false;
    this.clearCustomPasses(); this._freeScene(); this._freeRt(); this._cfp.clear(); this._compByFmt.clear(); this._pPend?.clear(); this._pDef = null;
    for (const bm of this._texCache.values()) try { bm?.close?.(); } catch {}
    this._texCache.clear();
    try { this.pbrBaker?.destroy(); } catch {}
    try { this._hdriEnv?.destroy(); } catch {}
    try { this._hdriFallback?.destroy(); } catch {}
    destroyAll([
      this._shT, this._ptShT, this._ptShDummy, this._frameBuffer, this._cUbf, this._sbUbf, this._bUbf,
      this._materialBuffer, this._matExtBuffer, this._localShMatBuf, this._clL, this._clG, this._clI,
      ...(this._dum ?? []), this._dumVCol, this._dumExtA?.t, this._dumExtN?.t, this._dumExtO?.t, this._pkRB,
    ]);
    try { this.context?.unconfigure(); } catch {}
    // GPU-26: Never destroy a caller-supplied GPUDevice!
    if (this._ownsDevice) { try { this.device?.destroy(); } catch {} }
    this.device = this.context = null;
  }
}
