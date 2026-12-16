// Materials: the one list of setting names, the one set of defaults, and the one rule for the draw layer.
import { parseColorAlpha, parseColorLinear, warnAboveWhite } from './color.mjs';
import { clamp } from './math.mjs';
import { didYouMean, tell, warnUnknownKeys } from './names.mjs';

/** Draw layers, in the order of their codes in packed instance flags. */
export const RENDER_LAYERS = /* @__PURE__ */ Object.freeze(['opaque', 'cutout', 'water', 'glass', 'wboit', 'shadow-catcher']);

/** Every setting a material accepts. One name per setting. */
export const MATERIAL_KEYS = /* @__PURE__ */ new Set([
  'id', 'name', 'layer', 'alphaMode', 'alphaCutoff', 'opacity', 'doubleSided', 'unlit', 'shadowCatcher',
  'color', 'roughness', 'metallic', 'clearcoat', 'clearcoatRoughness', 'emissive', 'emissiveIntensity',
  'ior', 'transmission', 'thickness', 'dispersion', 'absorption',
  'sheenColor', 'sheenRoughness', 'iridescence', 'iridescenceIor', 'iridescenceThicknessRange',
  'specularFactor', 'specularColor',
  'texture', 'baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture', 'transmissionTexture',
  'anisotropyTexture', 'thicknessTexture', 'clearcoatNormalTexture', 'sheenColorTexture', 'sheenRoughnessTexture', 'iridescenceTexture', 'iridescenceThicknessTexture',
  'uvScale', 'uvOffset', 'uvRotation', 'wrapS', 'wrapT', 'triplanar', 'normalStrength', 'aoStrength',
  'edgeWear', 'edgeWearColor', 'edgeWearRoughDelta', 'cavityDarken',
  'anisotropy', 'anisoMode', 'anisoAngle', 'sss', 'wind', 'windFreq',
  'uniforms', 'fieldGraph', 'sourceTag', 'extensions', 'extras',
]);

/** The settings of a material that hold a picture. */
export const TEXTURE_SLOTS = [
  'baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture', 'transmissionTexture',
  'anisotropyTexture', 'thicknessTexture', 'clearcoatNormalTexture', 'sheenColorTexture', 'sheenRoughnessTexture', 'iridescenceTexture', 'iridescenceThicknessTexture',
];

// Only defineMaterial() writes these, next to the fieldGraph they describe.
const FIELD_KEYS = ['kind', 'height', 'hash', 'isDynamic', 'estimatedCost'];
/** The keys `m` may have: those of a material, and for a defineMaterial() result its own as well. */
export const materialKeysFor = (m) => (m?.fieldGraph != null ? new Set([...MATERIAL_KEYS, ...FIELD_KEYS]) : MATERIAL_KEYS);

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
  attenuationColor: 'Use "absorption": -ln(attenuationColor) / attenuationDistance per channel.',
  attenuationDistance: 'Use "absorption": -ln(attenuationColor) / attenuationDistance per channel.',
  alphaCutout: 'alphaCutoff', alpha: 'opacity', transparent: 'Use alphaMode: "BLEND".',
  sssWrap: 'sss', subsurface: 'sss', windAmp: 'wind',
  kind: 'Use "layer" to choose how a material is drawn.',
  moss: REBUILD, mossTop: REBUILD, mossAmount: REBUILD, shorelineWetness: REBUILD, wetness: REBUILD,
  depthWrite: 'The layer decides it. Remove it.', flags: UNDRAWN, bakePreset: UNDRAWN, label: UNDRAWN, baked: UNDRAWN, textureBaked: UNDRAWN,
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

const ALPHA_MODES = /* @__PURE__ */ Object.freeze(['OPAQUE', 'MASK', 'BLEND']);

/**
 * The layer a material is drawn in. First match wins: an explicit `layer`; transmission above 0.05 is glass;
 * `alphaMode`; an `alphaCutoff` above 0 is cutout; opacity (or colour alpha) below 1 is see-through; otherwise opaque.
 */
export function materialLayer(desc, report = null) {
  const m = desc ?? {};
  if (m.layer != null) {
    if (RENDER_LAYERS.includes(m.layer)) return m.layer;
    oneOf(m.layer, RENDER_LAYERS, places(m, report)('layer'), 'INVALID_LAYER');
  }
  if (m.shadowCatcher) return 'shadow-catcher';
  if (m.transmission > 0.05) return 'glass';
  if (m.alphaMode != null) {
    if (m.alphaMode === 'MASK') return 'cutout';
    if (m.alphaMode === 'BLEND') return 'wboit';
    if (m.alphaMode === 'OPAQUE') return 'opaque';
    oneOf(m.alphaMode, ALPHA_MODES, places(m, report)('alphaMode'));
  }
  if (m.alphaCutoff > 0) return 'cutout';
  const alpha = m.opacity ?? parseColorAlpha(m.color) ?? 1;
  return alpha < 1 ? 'wboit' : 'opaque';
}

const ANISO_MODES = { straight: 0, linear: 0, radial: 1, sunburst: 1, tangential: 2, lathe: 2, cylindrical: 2, ring: 2 };
const WRAP_MODES = { repeat: 0, 10497: 0, clamp: 1, 'clamp-to-edge': 1, 33071: 1, mirror: 2, 'mirrored-repeat': 2, 33648: 2 };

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
  const pair = (key, dflt) => {
    const v = m[key], p = typeof v === 'number' ? [v, v] : v ?? [dflt, dflt];
    if (Number.isFinite(p[0]) && Number.isFinite(p[1])) return [p[0], p[1]];
    tell(at(key), 'NON_FINITE_VALUE', `must be a number or [u, v]; using ${dflt}.`);
    return [dflt, dflt];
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
  const rangePair = (key, dflt) => {
    const v = m[key];
    if (v == null) return [dflt[0], dflt[1]];
    const p = typeof v === 'number' ? [v, v] : v;
    if (Number.isFinite(p?.[0]) && Number.isFinite(p?.[1])) {
      if (p[0] < 0 || p[1] < 0) tell(at(key), 'RANGE', `${JSON.stringify([p[0], p[1]])} must be >= 0; clamped.`);
      return [Math.max(0, p[0]), Math.max(0, p[1])];
    }
    tell(at(key), 'NON_FINITE_VALUE', `must be a number or [min, max]; using [${dflt[0]}, ${dflt[1]}].`);
    return [dflt[0], dflt[1]];
  };
  const images = TEXTURE_SLOTS.some((k) => m[k] != null);
  const texture = m.texture == null || m.texture === 'none' || m.texture === 'solid' ? null : m.texture;
  const procedural = texture !== null && !images;

  return {
    id: m.id ?? null,
    name: m.name ?? m.id ?? null,
    layer,
    alphaCutoff: layer === 'cutout' ? num('alphaCutoff', 0.5) : 0,
    opacity: layer === 'opaque' ? 1 : opacity,
    doubleSided: Boolean(m.doubleSided),
    unlit: Boolean(m.unlit),
    shadowCatcher: Boolean(m.shadowCatcher || layer === 'shadow-catcher'),

    color: base,
    roughness: num('roughness', glass ? 0.06 : water ? 0.08 : 0.55),
    metallic: num('metallic', 0),
    clearcoat: num('clearcoat', 0),
    clearcoatRoughness: num('clearcoatRoughness', 0.08),
    emissive: color('emissive', m.emissiveTexture ? [1, 1, 1] : [0, 0, 0]),
    emissiveIntensity: num('emissiveIntensity', 1, 0, Infinity),

    ior: num('ior', water ? 1.333 : 1.5, 1, Infinity),
    transmission,
    thickness: num('thickness', 0.05, 0, Infinity),
    dispersion: num('dispersion', transmission > 0.1 ? 0.025 : 0, 0, Infinity),
    absorption: color('absorption', transmission > 0.1 ? [0.05, 0.025, 0.02] : [0, 0, 0]),

    sheenColor: reflectance('sheenColor', [0, 0, 0]),
    sheenRoughness: num('sheenRoughness', 0),
    iridescence: num('iridescence', 0),
    iridescenceIor: num('iridescenceIor', 1.3, 1, Infinity),
    iridescenceThicknessRange: rangePair('iridescenceThicknessRange', [100, 400]),
    specularFactor: num('specularFactor', 1),
    specularColor: color('specularColor', [1, 1, 1]),

    texture,
    baseColorTexture: m.baseColorTexture ?? null,
    normalTexture: m.normalTexture ?? null,
    metallicRoughnessTexture: m.metallicRoughnessTexture ?? null,
    occlusionTexture: m.occlusionTexture ?? null,
    emissiveTexture: m.emissiveTexture ?? null,
    transmissionTexture: m.transmissionTexture ?? null,
    anisotropyTexture: m.anisotropyTexture ?? null,
    thicknessTexture: m.thicknessTexture ?? null,
    clearcoatNormalTexture: m.clearcoatNormalTexture ?? null,
    sheenColorTexture: m.sheenColorTexture ?? null,
    sheenRoughnessTexture: m.sheenRoughnessTexture ?? null,
    iridescenceTexture: m.iridescenceTexture ?? null,
    iridescenceThicknessTexture: m.iridescenceThicknessTexture ?? null,
    uvScale: pair('uvScale', 1),
    uvOffset: pair('uvOffset', 0),
    uvRotation: num('uvRotation', 0, -Infinity, Infinity),
    wrapS: code(m.wrapS ?? m.baseColorTexture?.wrapS, WRAP_MODES, at('wrapS')),
    wrapT: code(m.wrapT ?? m.baseColorTexture?.wrapT, WRAP_MODES, at('wrapT')),
    triplanar: typeof m.triplanar === 'boolean' ? Number(m.triplanar) : num('triplanar', 0),
    normalStrength: num('normalStrength', m.normalTexture?.scale ?? 1, -Infinity, Infinity),
    aoStrength: num('aoStrength', m.occlusionTexture?.strength ?? (images ? 1 : 0.85)),

    edgeWear: num('edgeWear', procedural ? 0.3 : 0, 0, Infinity),
    edgeWearColor: reflectance('edgeWearColor', base.map((c) => Math.min(1, c * 1.32 + 0.1))),
    edgeWearRoughDelta: num('edgeWearRoughDelta', -0.16, -1, 1),
    cavityDarken: num('cavityDarken', procedural ? 0.6 : 0),

    anisotropy: num('anisotropy', 0, -1, 1),
    anisoMode: typeof m.anisoMode === 'number' ? num('anisoMode', 0, 0, 2) : code(m.anisoMode, ANISO_MODES, at('anisoMode')),
    anisoAngle: num('anisoAngle', 0, -Infinity, Infinity),
    sss: num('sss', 0),
    wind: num('wind', 0, 0, Infinity),
    windFreq: num('windFreq', 1.25, 0, Infinity),

    uniforms,
    fieldGraph: m.fieldGraph ?? null,
  };
}
