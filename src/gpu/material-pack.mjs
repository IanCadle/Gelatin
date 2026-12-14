// A resolved material (what normalizeMaterial() returns) -> the numbers the shaders read.
import { resolveTextureLayer, TEXTURE_SLOTS } from '../core/index.mjs';

/**
 * Write the 160 bytes of `m` at `out[o]`. `images` says where its pictures are: `{ layer, flags }`, with flags 1 pictures,
 * 2 emissive picture, 16 in the separate arrays, 32 transmission map, 64 no normal picture, 128 no metal, roughness or occlusion picture; null when it has none.
 */
export function packMaterialGpu(m, out, o = 0, { images = null, customLayerMap = null } = {}) {
  // Opacity sits in bits 8..19 of the flags: 12 bits are exact in a 32-bit float.
  const opacity = m.opacity < 0.9999 ? 8 | (Math.round(m.opacity * 4095) << 8) : 0;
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
  out[o + 26] = out[o + 27] = 0;
  out[o + 28] = m.transmission;
  out[o + 29] = Math.max(0.001, m.thickness);
  out[o + 30] = Math.min(0.18, m.dispersion);
  out[o + 31] = m.alphaCutoff;
  out.set(m.absorption, o + 32);
  out[o + 35] = m.sss;
  out[o + 36] = m.wind;
  out[o + 37] = m.windFreq;
  // Pack doubleSided (bit0), hashedAlpha (bit1), bakedVertexLight (bit2), lightmapUv1 (bit3) & 8-bit sheen (bits 8..15).
  const sheen = Math.max(0, Math.min(1, Number(m.sheen ?? m.extensions?.KHR_materials_sheen?.sheenFactor ?? 0) || 0));
  out[o + 38] = Number(m.doubleSided) | (m.hashedAlpha ? 2 : 0) | (m.bakedVertexLight ? 4 : 0) | (m.lightmapUv1 ? 8 : 0) | (Math.round(sheen * 255) << 8);
  out[o + 39] = (images?.flags ?? 0) | (m.unlit ? 4 : 0) | opacity;
  return out;
}

/** Write the texture transform of `m`, its wrap modes and which pictures read `mesh.uvs1`: 32 bytes at `out[o]`. */
export function packMaterialExt(m, out, o = 0) {
  out.set(m.uvOffset, o);
  out.set(m.uvScale, o + 2);
  out[o + 4] = Math.cos(m.uvRotation); out[o + 5] = Math.sin(m.uvRotation);
  out[o + 6] = m.wrapS | (m.wrapT << 2); out[o + 7] = TEXTURE_SLOTS.reduce((bits, k, i) => bits | (Number(m[k]?.texCoord === 1) << i), 0);
  return out;
}
