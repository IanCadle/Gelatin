// Materials: the one list of setting names, the one set of defaults, and the one rule for the draw layer.
import { parseColorAlpha, parseColorLinear, warnAboveWhite } from './color.mjs';
import { clamp } from './math.mjs';
import { didYouMean, tell, warnUnknownKeys } from './names.mjs';

/** Draw layers, in the order of their codes in packed instance flags. */
export const RENDER_LAYERS = /* @__PURE__ */ Object.freeze(['opaque', 'cutout', 'water', 'glass', 'wboit', 'shadow-catcher']);

/** The settings of a material that hold a picture. */
export const TEXTURE_SLOTS = /* @__PURE__ */ 'baseColorTexture normalTexture metallicRoughnessTexture occlusionTexture emissiveTexture transmissionTexture anisotropyTexture thicknessTexture clearcoatNormalTexture sheenColorTexture sheenRoughnessTexture iridescenceTexture iridescenceThicknessTexture lightmapTexture'.split(' ');

/** Every setting a material accepts. One name per setting. */
export const MATERIAL_KEYS = /* @__PURE__ */ new Set([
  ...TEXTURE_SLOTS,
  ...'id name layer alphaMode alphaCutoff opacity doubleSided unlit shadowCatcher color roughness metallic clearcoat clearcoatRoughness clearcoatIor clearcoatMode geometricAA deriveRoughness surfaceMicro terrainClip scatterCollapse vertexIrradiance emissive emissiveIntensity lightmapIntensity lightmapTexCoord lightmapReplacesAmbient lightmapUvOffset lightmapUvScale lightmapUvRotation ior transmission thickness dispersion absorption sheenColor sheenRoughness iridescence iridescenceIor iridescenceThicknessRange specularFactor specularColor texture uvScale uvOffset uvRotation wrapS wrapT triplanar normalStrength aoStrength edgeWear edgeWearColor edgeWearRoughDelta cavityDarken anisotropy anisoMode anisoAngle sss ssss ssssRadius ssssStrength wind windFreq depthTest depthWrite colorWrite blending blend polygonOffset polygonOffsetFactor polygonOffsetUnits wireframe wireframeWidth wireframeLineWidth wireframeColor clipPlanes clipIntersection stencil pointSize sizeAttenuation pointShape lineWidth lineWorldUnits lineDash lineDashSize lineGapSize billboard spriteCenter spriteRotation relief uniforms fieldGraph sourceTag extensions extras'.split(' '),
]);

// Only defineMaterial() writes these, next to the fieldGraph they describe.
const FIELD_KEYS = ['kind', 'height', 'hash', 'isDynamic', 'estimatedCost', 'normalSpace', 'heightUnits', 'bandLimit', 'relief'];
/** The keys `m` may have: those of a material, and for a defineMaterial() result its own as well. */
export const materialKeysFor = (m) => (m?.fieldGraph != null ? new Set([...MATERIAL_KEYS, ...FIELD_KEYS]) : MATERIAL_KEYS);

const ABSORB_MSG = 'Use "absorption": -ln(attenuationColor) / attenuationDistance per channel.';
const REBUILD = 'It is no longer built in. Build the effect with defineMaterial().';
const UNDRAWN = 'Nothing draws it. Remove it.';

/** Names that used to be accepted: the name to use now, or a sentence when there is none. */
export const REMOVED_MATERIAL_KEYS = /* @__PURE__ */ Object.freeze({
  baseColor: 'color', albedo: 'color', baseColorFactor: 'color',
  roughnessFactor: 'roughness', metalness: 'metallic', metallicFactor: 'metallic', clearcoatRough: 'clearcoatRoughness',
  clearcoatFactor: 'clearcoat', clearcoatRoughnessFactor: 'clearcoatRoughness', transmissionFactor: 'transmission',
  emissiveFactor: 'emissive', emissiveStrength: 'emissiveIntensity',
  textureLayer: 'texture', pbrLayer: 'texture', albedoTexture: 'baseColorTexture',
  ormTexture: 'Set "metallicRoughnessTexture" and "occlusionTexture" to the same image.',
  tiling: 'uvScale', uvTransform: 'Use "uvOffset", "uvScale" and "uvRotation".', triplanarWeight: 'triplanar', bumpStrength: 'normalStrength',
  edgeWearStrength: 'edgeWear', curvatureWear: 'edgeWear', edgeColor: 'edgeWearColor', wearColor: 'edgeWearColor',
  cavityDarkening: 'cavityDarken', cavityStrength: 'cavityDarken', cavityAO: 'cavityDarken', ao: 'aoStrength',
  anisotropyMode: 'anisoMode', brushedMode: 'anisoMode', anisoAngleRad: 'anisoAngle', anisotropyRotation: 'anisoAngle',
  beerLambert: 'absorption', tint: 'absorption', absorptionColor: 'absorption',
  attenuationColor: ABSORB_MSG,
  attenuationDistance: ABSORB_MSG,
  alphaCutout: 'alphaCutoff', alpha: 'opacity', transparent: 'Use alphaMode: "BLEND".',
  sssWrap: 'sss', subsurface: 'sss', windAmp: 'wind',
  kind: 'Use "layer" to choose how a material is drawn.',
  moss: REBUILD, mossTop: REBUILD, mossAmount: REBUILD, shorelineWetness: REBUILD, wetness: REBUILD,
  flags: UNDRAWN, bakePreset: UNDRAWN, label: UNDRAWN, baked: UNDRAWN, textureBaked: UNDRAWN,
  bark: UNDRAWN, canopy: UNDRAWN, height: UNDRAWN,
  sheen: 'Use "sheenColor" and "sheenRoughness".',
  specular: 'Use "specularFactor" and "specularColor".',
  clearcoatTexture: UNDRAWN, clearcoatRoughnessTexture: UNDRAWN,
});

/** Why `values` cannot be given to the uniforms of a defineMaterial() graph, or null. */
export function uniformProblem(graph, values) {
  const uniforms = graph?.uniforms ?? [], names = uniforms.map((u) => u.name);
  for (const [name, v] of Object.entries(values)) {
    const type = uniforms.find((u) => u.name === name)?.type, got = `got ${typeof v === 'number' ? v : JSON.stringify(v)}.`;
    if (!type) return `there is no uniform "${name}" (it has: ${names.join(', ') || 'none'}).${didYouMean(name, names)}`;
    if (type === 'bool') { if (typeof v !== 'boolean') return `uniform "${name}" is true or false, ${got}`; continue; }
    const n = type === 'f32' ? 1 : Number(type.slice(3)), list = Array.isArray(v) || ArrayBuffer.isView(v);
    const ok = typeof v === 'number' ? Number.isFinite(v) : n > 1 && list && v.length === n && Array.prototype.every.call(v, Number.isFinite);
    if (!ok) return `uniform "${name}" takes ${n === 1 ? 'a finite number' : `${n} finite numbers`}, ${got}`;
  }
  return null;
}

// Where a problem with one setting goes: to the console under the material's name, or to `report`.
const places = (m, report) => (key) => (report ? (code, text) => report({ code, key, text }) : `material "${m.id ?? m.name ?? 'unnamed'}" ${key}`);

const oneOf = (value, names, where, code = 'INVALID_NAME') => {
  if (value == null || names.includes(value)) return value ?? null;
  tell(where, code, `"${value}" does not exist (valid: ${names.join(', ')}).${didYouMean(value, names)}`);
  return null;
};

const ALPHA_MAP = { OPAQUE: 'opaque', MASK: 'cutout', BLEND: 'wboit' };
const ALPHA_MODES = /* @__PURE__ */ Object.keys(ALPHA_MAP);

export function materialLayer(desc, report = null) {
  const m = desc ?? {};
  if (m.layer != null) {
    if (RENDER_LAYERS.includes(m.layer)) return m.layer;
    oneOf(m.layer, RENDER_LAYERS, places(m, report)('layer'), 'INVALID_LAYER');
  }
  if (m.shadowCatcher) return 'shadow-catcher';
  if (m.transmission > 0.05) return 'glass';
  if (m.alphaMode != null) {
    if (Object.hasOwn(ALPHA_MAP, m.alphaMode)) return ALPHA_MAP[m.alphaMode];
    oneOf(m.alphaMode, ALPHA_MODES, places(m, report)('alphaMode'));
  }
  return m.alphaCutoff > 0 ? 'cutout' : (m.opacity ?? parseColorAlpha(m.color) ?? 1) < 1 ? 'wboit' : 'opaque';
}

const ANISO_MODES = { straight: 0, linear: 0, radial: 1, sunburst: 1, tangential: 2, lathe: 2, cylindrical: 2, ring: 2 };
const WRAP_MODES = { repeat: 0, 10497: 0, clamp: 1, 'clamp-to-edge': 1, 33071: 1, mirror: 2, 'mirrored-repeat': 2, 33648: 2 };
const BLEND_MODES = /* @__PURE__ */ 'normal additive multiply subtractive premultiplied custom'.split(' ');
const POINT_SHAPES = /* @__PURE__ */ 'disc soft square ring'.split(' ');
const ST_CMP = /* @__PURE__ */ 'never less equal less-equal greater not-equal greater-equal always'.split(' ');
const ST_OP = /* @__PURE__ */ 'keep zero replace invert increment-clamp decrement-clamp increment-wrap decrement-wrap'.split(' ');

const I = Infinity, fin = Number.isFinite;
function normClipPlanes(raw, w) {
  if (!Array.isArray(raw) || !raw.length) return null;
  const out = [];
  for (let i = 0; i < raw.length && out.length < 6; i++) {
    const p = raw[i], a = p?.normal ?? p, x = +(a?.[0] ?? a?.x ?? p?.nx), y = +(a?.[1] ?? a?.y ?? p?.ny), z = +(a?.[2] ?? a?.z ?? p?.nz), d = +(p?.constant ?? p?.d ?? p?.[3] ?? 0), l = Math.hypot(x, y, z);
    if (l > 1e-8 && fin(d)) out.push([x / l, y / l, z / l, d / l]);
    else tell(w, 'NON_FINITE_VALUE', `invalid clipPlanes[${i}]`);
  }
  return out.length ? out : null;
}

function normStencil(s, w) {
  if (!s || typeof s !== 'object') return null;
  const op = (q, k, t = ST_OP, d = 'keep') => oneOf(q?.[k] ?? s[k] ?? d, t, w) ?? d;
  const f = (q) => ({ compare: op(q, 'compare', ST_CMP, 'always'), failOp: op(q, 'failOp'), depthFailOp: op(q, 'depthFailOp'), passOp: op(q, 'passOp') });
  return { front: f(s.front), back: f(s.back), readMask: (s.readMask ?? 255) & 255, writeMask: (s.writeMask ?? 255) & 255, reference: (s.reference ?? s.ref ?? 0) & 255 };
}

const code = (value, table, where) => {
  if (value == null) return 0;
  const key = String(value).toLowerCase();
  if (Object.hasOwn(table, key)) return table[key];
  oneOf(value, Object.keys(table), where);
  return 0;
};

/**
 * Resolve a material to plain numbers, with the same keys a description uses, so every backend packs the same thing.
 * Pure: the input is not changed. Bad keys and values warn once with the material id, and the default is used.
 *
 * color, emissive, edgeWearColor and absorption become linear [r, g, b]; uvScale and uvOffset become [u, v];
 * wrapS/wrapT become 0 repeat, 1 clamp, 2 mirror; anisoMode becomes 0 straight, 1 radial, 2 ring; triplanar becomes 0..1.
 * alphaMode folds into `layer` + `alphaCutoff`: a texel is cut when texture alpha * opacity < alphaCutoff, and cutoff is 0 on
 * every layer but cutout. Opacity is 1 on the opaque layer.
 *
 * With `report`, nothing is printed: it gets { code, key, text } for each problem. The codes are UNKNOWN, NON_FINITE_VALUE, RANGE,
 * INVALID_COLOR, AMBIGUOUS_COLOR, INVALID_NAME, INVALID_LAYER and INVALID_UNIFORM.
 */
export function normalizeMaterial(desc = {}, report = null) {
  const m = desc ?? {}, at = places(m, report);
  warnUnknownKeys(m, materialKeysFor(m), report ? (code, text, key) => at(key)(code, text) : at('').trim(), REMOVED_MATERIAL_KEYS);

  const num = (key, dflt, lo = 0, hi = 1) => {
    const v = m[key];
    if (v == null) return dflt;
    if (typeof v !== 'number' || Number.isNaN(v)) {
      tell(at(key), 'NON_FINITE_VALUE', `must be a number, got ${typeof v === 'string' ? `"${v}"` : String(v)}; using ${dflt}.`);
      return dflt;
    }
    if (v < lo || v > hi) tell(at(key), 'RANGE', `${v} is outside ${lo}..${hi}; clamped.`);
    return clamp(v, lo, hi);
  };
  const pair = (key, dflt, nonNeg = false) => {
    const v = m[key], d = Array.isArray(dflt) ? dflt : [dflt, dflt];
    if (v == null) return [d[0], d[1]];
    const p = typeof v === 'number' ? [v, v] : v;
    if (fin(p?.[0]) && fin(p?.[1])) {
      if (nonNeg && (p[0] < 0 || p[1] < 0)) tell(at(key), 'RANGE', `${JSON.stringify([p[0], p[1]])} must be >= 0; clamped.`);
      return nonNeg ? [Math.max(0, p[0]), Math.max(0, p[1])] : [p[0], p[1]];
    }
    tell(at(key), 'NON_FINITE_VALUE', `must be a number or [${nonNeg ? 'min, max' : 'u, v'}]; using ${nonNeg ? `[${d[0]}, ${d[1]}]` : d[0]}.`);
    return [d[0], d[1]];
  };
  const color = (key, dflt) => parseColorLinear(m[key], dflt, at(key));
  const reflectance = (key, dflt) => {
    const c = color(key, dflt);
    warnAboveWhite(c, m[key], at(key));
    return c.map((v) => Math.min(v, 1));
  };

  // Uniforms that the graph cannot take are left out, so it uses its own defaults.
  const uniforms = m.uniforms && m.fieldGraph ? Object.fromEntries(Object.entries(m.uniforms).filter(([key, v]) => {
    const bad = uniformProblem(m.fieldGraph, { [key]: v });
    if (bad) tell(at('uniforms'), 'INVALID_UNIFORM', `${bad} The default is used.`);
    return !bad;
  })) : null;

  const layer = materialLayer(m, report);
  const glass = layer === 'glass', water = layer === 'water';
  const transmission = num('transmission', glass ? 0.85 : 0);
  const opacity = num('opacity', parseColorAlpha(m.color) ?? 1);
  const base = reflectance('color', [0.78, 0.78, 0.78]);
  const images = TEXTURE_SLOTS.some((k) => m[k] != null);
  const texture = m.texture == null || m.texture === 'none' || m.texture === 'solid' ? null : m.texture;
  const procedural = texture !== null && !images;

  const pick = (k, list, dflt) => (m[k] == null ? dflt : (oneOf(String(m[k]).toLowerCase(), list, at(k)) ?? dflt)), ld = m.lineDash;
  const out = {
    id: m.id ?? null, name: m.name ?? m.id ?? null, layer,
    alphaCutoff: layer === 'cutout' ? num('alphaCutoff', 0.5) : 0,
    opacity: layer === 'opaque' ? 1 : opacity,
    shadowCatcher: !!(m.shadowCatcher || layer === 'shadow-catcher'),
    color: base, transmission, texture,
    clearcoatMode: pick('clearcoatMode', ['layered', 'additive'], 'layered'),
    lightmapTexCoord: (m.lightmapTexCoord ?? m.lightmapTexture?.texCoord) === 0 ? 0 : 1,
    triplanar: typeof m.triplanar === 'boolean' ? +m.triplanar : num('triplanar', 0),
    anisoMode: typeof m.anisoMode === 'number' ? num('anisoMode', 0, 0, 2) : code(m.anisoMode, ANISO_MODES, at('anisoMode')),
    depthWrite: typeof m.depthWrite === 'boolean' ? m.depthWrite : null,
    blending: m.blending == null ? (m.blend ? 'custom' : 'normal') : pick('blending', BLEND_MODES, 'normal'),
    blend: m.blend && typeof m.blend === 'object' ? { color: m.blend.color ?? null, alpha: m.blend.alpha ?? null } : null,
    wireframeWidth: num(m.wireframeWidth != null ? 'wireframeWidth' : 'wireframeLineWidth', 1.25, 0.25, 32),
    wireframeColor: m.wireframeColor != null ? color('wireframeColor', [1, 1, 1]) : null,
    clipPlanes: normClipPlanes(m.clipPlanes, at('clipPlanes')),
    stencil: normStencil(m.stencil, at('stencil')),
    sizeAttenuation: typeof m.sizeAttenuation === 'boolean' ? m.sizeAttenuation : !!m.billboard,
    pointShape: pick('pointShape', POINT_SHAPES, 'disc'),
    lineDash: Array.isArray(ld) && fin(ld[0]) && fin(ld[1]) ? [Math.max(1e-4, ld[0]), Math.max(0, ld[1])] : (ld === true || m.lineDashSize != null ? [num('lineDashSize', 0.2, 1e-4, I), num('lineGapSize', 0.1, 0, I)] : null),
    billboard: m.billboard === 'cylindrical' ? 'cylindrical' : !!m.billboard,
    relief: pick('relief', ['none', 'pom'], m.fieldGraph?.relief === 'pom' ? 'pom' : 'none'),
    uniforms, fieldGraph: m.fieldGraph ?? null,
    ...(m.fieldGraph != null ? {
      normalSpace: pick('normalSpace', ['tangent', 'world'], m.fieldGraph?.normalSpace === 'world' ? 'world' : 'tangent'),
      heightUnits: pick('heightUnits', ['normalized', 'metres'], m.fieldGraph?.heightUnits === 'metres' ? 'metres' : 'normalized'),
    } : null),
  };
  for (const [k, d] of [['emissive', m.emissiveTexture ? [1, 1, 1] : [0, 0, 0]], ['absorption', transmission > 0.1 ? [0.05, 0.025, 0.02] : [0, 0, 0]], ['specularColor', [1, 1, 1]]]) out[k] = color(k, d);
  for (const [k, d] of [['sheenColor', [0, 0, 0]], ['edgeWearColor', base.map((c) => Math.min(1, c * 1.32 + 0.1))]]) out[k] = reflectance(k, d);
  for (const [k, d, nn] of [['iridescenceThicknessRange', [100, 400], true], ['uvScale', 1], ['uvOffset', 0], ['spriteCenter', 0.5]]) out[k] = pair(k, d, nn);
  for (const [k, d] of [['lightmapUvOffset', 0], ['lightmapUvScale', 1]]) out[k] = m[k] == null ? null : pair(k, d);
  for (const k of ['wrapS', 'wrapT']) out[k] = code(m[k] ?? m.baseColorTexture?.[k], WRAP_MODES, at(k));
  for (const k of 'geometricAA depthTest colorWrite'.split(' ')) out[k] = m[k] !== false;
  for (const k of 'doubleSided unlit deriveRoughness surfaceMicro terrainClip scatterCollapse vertexIrradiance lightmapReplacesAmbient polygonOffset wireframe clipIntersection lineWorldUnits ssss'.split(' ')) out[k] = !!m[k];
  for (const [k, d, lo, hi] of [
    ['roughness', glass ? 0.06 : water ? 0.08 : 0.55], ['metallic', 0], ['clearcoat', 0], ['clearcoatRoughness', 0.08], ['clearcoatIor', 1.5, 1, 3],
    ['emissiveIntensity', 1, 0, I], ['lightmapIntensity', 1, 0, I], ['lightmapUvRotation', 0, -I, I], ['ior', water ? 1.333 : 1.5, 1, I],
    ['thickness', 0.05, 0, I], ['dispersion', transmission > 0.1 ? 0.025 : 0, 0, I], ['sheenRoughness', 0], ['iridescence', 0],
    ['iridescenceIor', 1.3, 1, I], ['specularFactor', 1], ['uvRotation', 0, -I, I], ['normalStrength', m.normalTexture?.scale ?? 1, -I, I],
    ['aoStrength', m.occlusionTexture?.strength ?? (images ? 1 : 0.85)], ['edgeWear', procedural ? 0.3 : 0, 0, I],
    ['edgeWearRoughDelta', -0.16, -1, 1], ['cavityDarken', procedural ? 0.6 : 0], ['anisotropy', 0, -1, 1], ['anisoAngle', 0, -I, I],
    ['sss', 0], ['ssssRadius', 0.015, 0, I], ['ssssStrength', 1, 0, I], ['wind', 0, 0, I], ['windFreq', 1.25, 0, I], ['polygonOffsetFactor', 0, -1e4, 1e4], ['polygonOffsetUnits', 0, -1e4, 1e4],
    ['pointSize', 4, 0.25, 1024], ['lineWidth', 1.75, 0.25, 1024], ['spriteRotation', 0, -I, I],
  ]) out[k] = num(k, d, lo, hi);
  for (const k of TEXTURE_SLOTS) out[k] = m[k] ?? null;
  return out;
}
