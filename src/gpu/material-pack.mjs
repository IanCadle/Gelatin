// A resolved material (what normalizeMaterial() returns) -> the numbers the shaders read.
import { clamp, resolveTextureLayer, TEXTURE_SLOTS } from '../core/index.mjs';

/** Byte size of one `matExt` entry (16 vec4f = 64 floats = 256 bytes): 6 per-slot UV transforms + sheen + iridescence + specular + KHR texture flags. */
export const MAT_EXT_FLOATS = 64;
export const MAT_EXT_BYTES = MAT_EXT_FLOATS * 4;

/**
 * Write the 160 bytes of `m` at `out[o]`. `images` says where its pictures are: `{ layer, flags }`, with flags 1 pictures,
 * 2 emissive picture, 16 in the separate arrays, 32 transmission map, 64 no normal picture, 128 no metal, roughness or occlusion picture,
 * 1048576 anisotropy map, 2097152 thickness map, 4194304 clearcoat normal map; null when it has none.
 */
export function packMaterialGpu(m, out, o = 0, { images = null, customLayerMap = null, clipMask = 0 } = {}) {
  const opacity = m.opacity < 0.9999 ? 8 | (Math.round(m.opacity * 4095) << 8) : 0;
  const ex = m.extensions, shX = ex?.KHR_materials_sheen, shC = m.sheenColor ?? shX?.sheenColorFactor ?? [0, 0, 0];
  const shMax = Math.max(shC[0] || 0, shC[1] || 0, shC[2] || 0);
  const irid = clamp(Number(m.iridescence ?? ex?.KHR_materials_iridescence?.iridescenceFactor ?? 0) || 0, 0, 1);
  const sheen = clamp(Number(m.sheen ?? shX?.sheenFactor ?? shMax) || 0, 0, 1);
  const cm = ((Number(clipMask || m.clipMask || 0) & 63) << 16) | (m.clipIntersection ? (1 << 22) : 0);
  out.set([
    m.color[0], m.color[1], m.color[2], m.layer === 'glass' ? Math.max(0, m.roughness) : Math.max(0.02, m.roughness), m.metallic, m.clearcoat, Math.max(0.02, m.clearcoatRoughness), m.ior,
    m.emissive[0], m.emissive[1], m.emissive[2], m.emissiveIntensity,
    images ? images.layer : resolveTextureLayer(m.texture, customLayerMap), m.uvScale[0], m.triplanar, m.normalStrength,
    m.edgeWear, m.cavityDarken, m.edgeWearRoughDelta, m.aoStrength,
    m.edgeWearColor[0], m.edgeWearColor[1], m.edgeWearColor[2], clamp(m.anisotropy, -0.95, 0.95),
    m.anisoMode, m.anisoAngle, irid, shMax, m.transmission, Math.max(0, m.thickness), Math.min(0.18, m.dispersion), m.alphaCutoff,
    m.absorption[0], m.absorption[1], m.absorption[2], m.sss, m.wind, m.windFreq,
    Number(m.doubleSided) | (m.hashedAlpha ? 2 : 0) | (m.bakedVertexLight ? 4 : 0) | (m.lightmapUv1 ? 8 : 0) | (m.geometricAA === false ? 16 : 0) | (m.clearcoatMode === 'additive' ? 32 : 0) | (m.ssss ? 64 : 0) | (m.scatterCollapse ? 128 : 0) | (Math.round(sheen * 255) << 8) | cm | (m.vertexIrradiance && !m.wind && !m.scatterCollapse ? 8388608 : 0),
    // The last exactly representable flag in an f32. Respect authored ORM.
    // Bit 8 is the first opacity bit. Only reuse it when bit 3 is clear.
    (images?.flags ?? 0) | (m.unlit ? 4 : 0) | (opacity || (images?.scanRelief ? 256 : 0)) |
      (m.deriveRoughness && (images?.flags & 193) === 129 ? 8388608 : 0),
  ], o);
  return out;
}

function slotXf(m, key) {
  const t = m[key];
  if (t && (t.uvOffset != null || t.uvScale != null || t.uvRotation != null)) {
    const off = t.uvOffset ?? [0, 0], sc = typeof t.uvScale === 'number' ? [t.uvScale, t.uvScale] : (t.uvScale ?? [1, 1]), r = t.uvRotation ?? 0;
    return [off[0] || 0, off[1] || 0, sc[0] ?? 1, sc[1] ?? 1, Math.cos(r), Math.sin(r)];
  }
  if (t && t.index !== undefined && (key === 'anisotropyTexture' || key === 'thicknessTexture' || key === 'sheenColorTexture' || key === 'sheenRoughnessTexture' || key === 'iridescenceTexture' || key === 'iridescenceThicknessTexture')) return [0, 0, 1, 1, 1, 0];
  return [m.uvOffset[0], m.uvOffset[1], m.uvScale[0], m.uvScale[1], Math.cos(m.uvRotation), Math.sin(m.uvRotation)];
}

/** Write per-slot texture transforms, wrap modes, UV set bits, lightmap, sprite, sheen, iridescence & specular: 256 bytes (64 floats) at `out[o]`. */
export function packMaterialExt(m, out, o = 0, { images = null } = {}) {
  const slot5Key = m.layer === 'glass'
    ? (m.thicknessTexture ? 'thicknessTexture' : m.iridescenceTexture ? 'iridescenceTexture' : m.iridescenceThicknessTexture ? 'iridescenceThicknessTexture' : 'transmissionTexture')
    : (m.anisotropyTexture ? 'anisotropyTexture'
      : m.clearcoatNormalTexture ? 'clearcoatNormalTexture'
      : m.sheenColorTexture ? 'sheenColorTexture'
      : m.sheenRoughnessTexture ? 'sheenRoughnessTexture'
      : m.iridescenceTexture ? 'iridescenceTexture'
      : m.iridescenceThicknessTexture ? 'iridescenceThicknessTexture'
      : 'transmissionTexture');
  const slot5Owner = (slot5Key === 'sheenColorTexture' || slot5Key === 'sheenRoughnessTexture') ? 'sheen'
    : (slot5Key === 'iridescenceTexture' || slot5Key === 'iridescenceThicknessTexture') ? 'irid' : '';
  const slots = [
    'baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture',
    slot5Key,
  ].map((k) => slotXf(m, k));
  const s0 = slots[0];
  let diff = 0;
  for (let i = 1; i < 6 && !diff; i++) for (let k = 0; k < 6; k++) if (Math.abs(slots[i][k] - s0[k]) > 1e-6) { diff = 65536; break; }
  const ccScRaw = m.clearcoatNormalTexture?.scale;
  const ccScQ = ccScRaw != null && Math.abs(Number(ccScRaw) - 1) > 1e-4 ? (clamp(Math.round(clamp(Number(ccScRaw), 0, 2) * 63) + 1, 1, 127) << 17) : 0;
  const uvBits = TEXTURE_SLOTS.reduce((bits, k, i) => bits | (Number(m[k]?.texCoord === 1) << i), 0) | diff | ccScQ;
  const ccIor = clamp(Number(m.clearcoatIor ?? 1.5) || 1.5, 1, 3);
  const ccIorQ = Math.abs(ccIor - 1.5) < 1e-6 ? 0 : (clamp(Math.round((ccIor - 1) * 32767) + 1, 1, 65535) << 4);
  out.set([...s0, (m.wrapS | (m.wrapT << 2)) | ccIorQ, uvBits], o);
  if (out.length < o + MAT_EXT_FLOATS) return out;
  for (let i = 1; i < 6; i++) { const k = o + i * 8; out.set(slots[i], k); out[k + 6] = out[k + 7] = 0; }
  const lmT = m.lightmapTexture, lmOff = images?.lightmapOffset ?? (lmT ? (m.emissiveTexture ? 2 : 1) : 0);
  const lmO = m.lightmapUvOffset ?? lmT?.uvOffset, lmS = m.lightmapUvScale ?? lmT?.uvScale;
  const sc = m.spriteCenter, ex = m.extensions, shX = ex?.KHR_materials_sheen, irX = ex?.KHR_materials_iridescence;
  out[o + 14] = lmOff > 0 ? (Number(m.lightmapIntensity ?? 1) || 0) : 0;
  out[o + 15] = lmOff > 0 ? ((lmOff & 3) | ((m.lightmapTexCoord ?? lmT?.texCoord) === 0 ? 4 : 0) | (m.lightmapReplacesAmbient ? 8 : 0)) : 0;
  out[o + 22] = m.ssss ? Math.max(0, Number(m.ssssRadius ?? 0.015)) : (sc?.[0] ?? 0.5);
  out[o + 23] = m.ssss ? clamp(Number(m.ssssStrength ?? 1), 0, 1) : (sc?.[1] ?? 0.5);
  out[o + 30] = Number(m.spriteRotation) || 0;
  out[o + 31] = Number(m.lightmapUvRotation ?? lmT?.uvRotation) || 0;
  out[o + 38] = lmO?.[0] || 0; out[o + 39] = lmO?.[1] || 0;
  out[o + 46] = (typeof lmS === 'number' ? lmS : lmS?.[0]) ?? 1; out[o + 47] = (typeof lmS === 'number' ? lmS : lmS?.[1]) ?? 1;
  const shC = m.sheenColor ?? shX?.sheenColorFactor ?? [0, 0, 0], shR = Number(m.sheenRoughness ?? shX?.sheenRoughnessFactor ?? 0) || 0;
  const irRng = m.iridescenceThicknessRange ?? [irX?.iridescenceThicknessMinimum ?? 100, irX?.iridescenceThicknessMaximum ?? 400];
  const spX = ex?.KHR_materials_specular, spC = m.specularColor ?? spX?.specularColorFactor;
  const spFRaw = m.specularFactor ?? spX?.specularFactor;
  const spF = clamp(Number.isFinite(spFRaw) ? Number(spFRaw) : 1, 0, 1);
  const spCR = Number.isFinite(spC?.[0]) ? Math.max(0, Number(spC[0])) : 1;
  const spCG = Number.isFinite(spC?.[1]) ? Math.max(0, Number(spC[1])) : 1;
  const spCB = Number.isFinite(spC?.[2]) ? Math.max(0, Number(spC[2])) : 1;
  const shOff = images?.sheenOffset ?? 0, irOff = images?.iridOffset ?? 0;
  const khrTexFlags = (shOff & 3) | ((irOff & 3) << 2)
    | (images?.hasSheenColor ? 16 : 0) | (images?.hasSheenRough ? 32 : 0)
    | (images?.hasIridTex ? 64 : 0) | (images?.hasIridThick ? 128 : 0)
    | (slot5Owner === 'sheen' ? 256 : 0) | (slot5Owner === 'irid' ? 512 : 0);
  out.set([
    shC[0] || 0, shC[1] || 0, shC[2] || 0, shR,
    clamp(Number(m.iridescence ?? irX?.iridescenceFactor ?? 0) || 0, 0, 1),
    Math.max(1, Number(m.iridescenceIor ?? irX?.iridescenceIor ?? 1.3) || 1.3),
    irRng[0] ?? 100, irRng[1] ?? 400,
    spCR, spCG, spCB, spF,
    khrTexFlags, 0, 0, 0,
  ], o + 48);
  return out;
}
