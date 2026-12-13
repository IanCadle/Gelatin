// What is wrong with a material, in words an author can act on. The rules are those of core's normalizeMaterial: what it
// takes without a warning has no problem here, and what it would clamp or replace has one. Planning and checking both use
// this, so a patch that is approved does not fail the next check.
import { materialLayer, parseColorLinear, RENDER_LAYERS } from '../core/index.mjs';
import { didYouMean, isObject, problem } from './util.mjs';

const RANGES = Object.fromEntries([
  [[0, 1], ['opacity', 'alphaCutoff', 'roughness', 'metallic', 'clearcoat', 'clearcoatRoughness', 'transmission', 'aoStrength', 'cavityDarken', 'sss']],
  [[-1, 1], ['anisotropy', 'edgeWearRoughDelta']],
  [[1, Infinity], ['ior']],
  [[0, Infinity], ['emissiveIntensity', 'thickness', 'dispersion', 'edgeWear', 'wind', 'windFreq']],
  [[-Infinity, Infinity], ['uvRotation', 'normalStrength', 'anisoAngle']],
].flatMap(([range, keys]) => keys.map((key) => [key, range])));
const COLORS = ['color', 'edgeWearColor', 'emissive', 'absorption'];
const REFLECTANCE = ['color', 'edgeWearColor']; // these cannot reflect more light than they receive
const WRAPS = ['repeat', 'clamp', 'clamp-to-edge', 'mirror', 'mirrored-repeat', '10497', '33071', '33648'];
const NAMES = {
  layer: RENDER_LAYERS,
  alphaMode: ['OPAQUE', 'MASK', 'BLEND'],
  anisoMode: ['radial', 'sunburst', 'lathe', 'cylindrical', 'ring'],
  wrapS: WRAPS,
  wrapT: WRAPS,
};
const ANY_CASE = ['anisoMode', 'wrapS', 'wrapT'];

/** Error-level problems of the material on object `id`. */
export function materialProblems(mat, id) {
  if (!isObject(mat)) return [];
  const out = [];
  const bad = (code, key, text, fixHint) => out.push({ ...problem(code, id, `Material "${key}" on "${id}" ${text}`, fixHint), property: key });

  for (const [key, [lo, hi]] of Object.entries(RANGES)) {
    const value = mat[key];
    if (value === undefined || value === null) continue;
    if (typeof value !== 'number' || Number.isNaN(value)) bad('NON_FINITE_VALUE', key, `must be a number, got ${JSON.stringify(value) ?? typeof value}`, `Set ${key} to a number from ${lo} to ${hi}`);
    else if (value < lo || value > hi) bad('RANGE', key, `is ${value}, outside ${lo}..${hi}`, `Set ${key} to a number from ${lo} to ${hi}`);
  }
  for (const key of COLORS) {
    if (mat[key] === undefined || mat[key] === null) continue;
    const rgb = parseColorLinear(mat[key], null, `material on "${id}" ${key}`);
    if (!rgb) bad('INVALID_COLOR', key, `is not a color: ${[mat[key]].flat().map(String).join(', ')}`, 'Use "#RRGGBB", a CSS color name or linear [r, g, b]');
    else if (REFLECTANCE.includes(key) && rgb.some((c) => c > 1)) bad('RANGE', key, `is [${rgb}]; linear color channels go from 0 to 1`, 'Write bytes as "rgb(255 128 0)" or "#ff8000"');
  }
  for (const key of ['uvScale', 'uvOffset']) {
    const pair = typeof mat[key] === 'number' ? [mat[key], mat[key]] : mat[key] ?? [0, 0];
    if (!Number.isFinite(pair[0]) || !Number.isFinite(pair[1])) bad('NON_FINITE_VALUE', key, 'must be a number or [u, v]', `Set ${key}: [1, 1]`);
  }
  const { triplanar = 0 } = mat;
  if (typeof triplanar !== 'boolean' && triplanar !== null && !(typeof triplanar === 'number' && triplanar >= 0 && triplanar <= 1)) {
    bad('RANGE', 'triplanar', `is ${JSON.stringify(triplanar)}`, 'Set triplanar to true, false or a number from 0 to 1');
  }
  for (const [key, names] of Object.entries(NAMES)) {
    const value = mat[key];
    if (value === undefined || value === null || names.includes(ANY_CASE.includes(key) ? String(value).toLowerCase() : value)) continue;
    if (key === 'anisoMode' && typeof value === 'number' && value >= 0 && value <= 2) continue;
    bad(key === 'layer' ? 'INVALID_LAYER' : 'INVALID_NAME', key, `is "${value}", which does not exist${didYouMean(value, names)}`, `Use one of: ${names.join(', ')}`);
  }
  return out;
}

/** The layer a material is drawn in. An unknown layer name has already been reported, so it is left out here. */
export const layerOf = (mat) => materialLayer(isObject(mat) ? { ...mat, layer: RENDER_LAYERS.includes(mat.layer) ? mat.layer : undefined } : null);
