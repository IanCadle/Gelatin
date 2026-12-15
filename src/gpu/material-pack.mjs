// A resolved material (what normalizeMaterial() returns) -> the numbers the shaders read.
import { resolveTextureLayer, TEXTURE_SLOTS } from '../core/index.mjs';

/** Byte size of one `matExt` entry (14 vec4f = 56 floats = 224 bytes): 6 per-slot UV transforms + sheen + iridescence. */
export const MAT_EXT_FLOATS = 56;
export const MAT_EXT_BYTES = MAT_EXT_FLOATS * 4;

/**
 * Write the 160 bytes of `m` at `out[o]`. `images` says where its pictures are: `{ layer, flags }`, with flags 1 pictures,
 * 2 emissive picture, 16 in the separate arrays, 32 transmission map, 64 no normal picture, 128 no metal, roughness or occlusion picture,
 * 1048576 anisotropy map, 2097152 thickness map; null when it has none.
 */
export function packMaterialGpu(m, out, o = 0, { images = null, customLayerMap = null } = {}) {
  // Opacity sits in bits 8..19 of the flags: 12 bits are exact in a 32-bit float.
  const opacity = m.opacity < 0.9999 ? 8 | (Math.round(m.opacity * 4095) << 8) : 0;
  const shC = m.sheenColor ?? m.extensions?.KHR_materials_sheen?.sheenColorFactor ?? [0, 0, 0];
  const shMax = Math.max(shC[0] || 0, shC[1] || 0, shC[2] || 0);
  const irid = Math.max(0, Math.min(1, Number(m.iridescence ?? m.extensions?.KHR_materials_iridescence?.iridescenceFactor ?? 0) || 0));
  out.set(m.color, o);
  out[o + 3] = Math.max(0.02, m.roughness);
  out[o + 4] = m.metallic;
  out[o + 5] = m.clearcoat;
  out[o + 6] = Math.max(0.02, m.clearcoatRoughness);
  out[o + 7] = m.ior;
  out.set(m.emissive, o + 8);
  out[o + 11] = m.emissiveIntensity;
  out[o + 12] = images ? images.layer : resolveTextureLayer(m.texture, customLayerMap);
  out[o + 13] = m.uvScale[0];
  out[o + 14] = m.triplanar;
  out[o + 15] = m.normalStrength;
  out[o + 16] = m.edgeWear;
  out[o + 17] = m.cavityDarken;
  out[o + 18] = m.edgeWearRoughDelta;
  out[o + 19] = m.aoStrength;
  out.set(m.edgeWearColor, o + 20);
  out[o + 23] = Math.max(-0.95, Math.min(0.95, m.anisotropy));
  out[o + 24] = m.anisoMode;
  out[o + 25] = m.anisoAngle;
  out[o + 26] = irid;
  out[o + 27] = shMax;
  out[o + 28] = m.transmission;
  out[o + 29] = Math.max(0, m.thickness);
  out[o + 30] = Math.min(0.18, m.dispersion);
  out[o + 31] = m.alphaCutoff;
  out.set(m.absorption, o + 32);
  out[o + 35] = m.sss;
  out[o + 36] = m.wind;
  out[o + 37] = m.windFreq;
  // Pack doubleSided (bit0), hashedAlpha (bit1), bakedVertexLight (bit2), lightmapUv1 (bit3) & 8-bit sheen (bits 8..15).
  const sheen = Math.max(0, Math.min(1, Number(m.sheen ?? m.extensions?.KHR_materials_sheen?.sheenFactor ?? shMax) || 0));
  out[o + 38] = Number(m.doubleSided) | (m.hashedAlpha ? 2 : 0) | (m.bakedVertexLight ? 4 : 0) | (m.lightmapUv1 ? 8 : 0) | (Math.round(sheen * 255) << 8);
  out[o + 39] = (images?.flags ?? 0) | (m.unlit ? 4 : 0) | opacity;
  return out;
}

function slotXf(m, key) {
  const t = m[key];
  if (t && (t.uvOffset != null || t.uvScale != null || t.uvRotation != null)) {
    const off = t.uvOffset ?? [0, 0];
    const sc = typeof t.uvScale === 'number' ? [t.uvScale, t.uvScale] : (t.uvScale ?? [1, 1]);
    const r = t.uvRotation ?? 0;
    return [off[0] || 0, off[1] || 0, sc[0] ?? 1, sc[1] ?? 1, Math.cos(r), Math.sin(r)];
  }
  if (t && t.index !== undefined && (key === 'anisotropyTexture' || key === 'thicknessTexture')) return [0, 0, 1, 1, 1, 0];
  return [m.uvOffset[0], m.uvOffset[1], m.uvScale[0], m.uvScale[1], Math.cos(m.uvRotation), Math.sin(m.uvRotation)];
}

/** Write per-slot texture transforms, wrap modes, UV set bits, sheen & iridescence: 224 bytes (56 floats) at `out[o]`. */
export function packMaterialExt(m, out, o = 0) {
  const s0 = slotXf(m, 'baseColorTexture');
  const slots = [
    s0,
    slotXf(m, 'normalTexture'),
    slotXf(m, 'metallicRoughnessTexture'),
    slotXf(m, 'occlusionTexture'),
    slotXf(m, 'emissiveTexture'),
    slotXf(m, m.layer === 'glass' ? (m.thicknessTexture ? 'thicknessTexture' : 'transmissionTexture') : (m.anisotropyTexture ? 'anisotropyTexture' : 'transmissionTexture')),
  ];
  let diff = 0;
  for (let i = 1; i < 6 && !diff; i++) for (let k = 0; k < 6; k++) if (Math.abs(slots[i][k] - s0[k]) > 1e-6) { diff = 65536; break; }
  const uvBits = TEXTURE_SLOTS.reduce((bits, k, i) => bits | (Number(m[k]?.texCoord === 1) << i), 0) | diff;
  out[o] = s0[0]; out[o + 1] = s0[1]; out[o + 2] = s0[2]; out[o + 3] = s0[3];
  out[o + 4] = s0[4]; out[o + 5] = s0[5]; out[o + 6] = m.wrapS | (m.wrapT << 2); out[o + 7] = uvBits;
  if (out.length < o + MAT_EXT_FLOATS) return out;
  for (let i = 1; i < 6; i++) {
    const s = slots[i], k = o + i * 8;
    out[k] = s[0]; out[k + 1] = s[1]; out[k + 2] = s[2]; out[k + 3] = s[3];
    out[k + 4] = s[4]; out[k + 5] = s[5]; out[k + 6] = 0; out[k + 7] = 0;
  }
  const shC = m.sheenColor ?? m.extensions?.KHR_materials_sheen?.sheenColorFactor ?? [0, 0, 0];
  const shR = Number(m.sheenRoughness ?? m.extensions?.KHR_materials_sheen?.sheenRoughnessFactor ?? 0) || 0;
  out[o + 48] = shC[0] || 0; out[o + 49] = shC[1] || 0; out[o + 50] = shC[2] || 0; out[o + 51] = shR;
  const irExt = m.extensions?.KHR_materials_iridescence;
  const irid = Math.max(0, Math.min(1, Number(m.iridescence ?? irExt?.iridescenceFactor ?? 0) || 0));
  const irIor = Math.max(1, Number(m.iridescenceIor ?? irExt?.iridescenceIor ?? 1.3) || 1.3);
  const irRng = m.iridescenceThicknessRange ?? [irExt?.iridescenceThicknessMinimum ?? 100, irExt?.iridescenceThicknessMaximum ?? 400];
  out[o + 52] = irid; out[o + 53] = irIor; out[o + 54] = irRng[0] ?? 100; out[o + 55] = irRng[1] ?? 400;
  return out;
}
