// Material values that can never draw correctly. Planning and checking both use this, so a patch that is approved
// does not fail the next check. Matters of taste (too dark, unusual ior) are warnings and live in the linter.
import { parseColorLinear } from '../core/index.mjs';
import { isObject, problem, didYouMean, nonFinitePath } from './util.mjs';

const RANGES = Object.fromEntries([
  ['anisotropy', [-1, 1]],
  ...['emissiveIntensity', 'emissiveStrength', 'thickness', 'attenuationDistance'].map((key) => [key, [0, Infinity]]),
  ...[
    'roughness', 'roughnessFactor', 'metallic', 'metallicFactor', 'metalness', 'clearcoat', 'clearcoatRoughness',
    'transmission', 'opacity', 'alpha', 'alphaCutoff', 'sss', 'subsurface',
  ].map((key) => [key, [0, 1]]),
]);
const COLORS = ['color', 'albedo', 'baseColor', 'baseColorFactor', 'emissive', 'emissiveFactor', 'edgeWearColor', 'attenuationColor'];
export const LAYERS = ['opaque', 'cutout', 'water', 'glass', 'wboit'];

/** The linear RGB of any colour the engine accepts, or null. HDR values are allowed for `emissive`. */
export function readColor(value, hdr = false) {
  const rgb = value === null || value === undefined ? null : parseColorLinear(value, null, hdr);
  return rgb && rgb.every(Number.isFinite) ? rgb : null;
}

export const isTransparent = (mat, layer) =>
  layer === 'glass' || layer === 'wboit' || mat.transmission > 0.05 || mat.opacity < 0.98 || mat.transparent === true;

/** Error-level problems of the material on object `id`, drawn in `layer` unless the material names its own. */
export function materialProblems(mat, id, layer = 'opaque') {
  if (!isObject(mat)) return [];
  const out = [];
  const bad = (code, key, message, fixHint) => out.push({ ...problem(code, id, message, fixHint), property: key });
  const on = `on "${id}"`;

  for (const [key, value] of Object.entries(mat)) {
    if (value === undefined) continue;
    const range = RANGES[key];
    if (range || (typeof value === 'number' && !COLORS.includes(key))) {
      const within = range ? ` in [${range.join(', ')}]` : '';
      const unlimited = value === Infinity && key === 'attenuationDistance';
      if (typeof value !== 'number' || (!Number.isFinite(value) && !unlimited)) {
        bad('NON_FINITE_VALUE', key, `Material "${key}" ${on} must be a finite number, got ${String(value)}`, `Set "${key}" to a finite number${within}`);
      } else if (range && (value < range[0] || value > range[1])) {
        bad('RANGE', key, `Material "${key}" = ${value} ${on} is out of range`, `Keep "${key}"${within}`);
      }
    }
    if (COLORS.includes(key) && value !== null) {
      if (typeof value === 'object' && nonFinitePath(value, key)) {
        bad('NON_FINITE_VALUE', key, `Material "${key}" ${on} contains NaN/Infinity`, 'Use finite RGB values');
        continue;
      }
      const rgb = readColor(value, key.startsWith('emissive'));
      if (!rgb) {
        bad('INVALID_COLOR', key, `Material "${key}" = ${JSON.stringify(value)} ${on} is not a valid color`, 'Use "#RRGGBB", a CSS color name, 0xRRGGBB or linear [r, g, b]');
      } else if (rgb.some((c) => c < 0)) {
        bad('RANGE', key, `Material "${key}" ${on} has a negative color component`, 'Keep color channels >= 0');
      }
    }
  }
  if (mat.layer !== undefined && !LAYERS.includes(mat.layer)) {
    bad('INVALID_LAYER', 'layer', `Material layer "${mat.layer}" ${on} does not exist${didYouMean(mat.layer, LAYERS)}`, `Use one of: ${LAYERS.join(', ')}`);
  }
  if (mat.depthWrite === true && isTransparent(mat, mat.layer ?? layer)) {
    bad('GLASS_DEPTH_WRITE', 'depthWrite', `Transparent material ${on} sets depthWrite: true, which breaks refraction and sorting behind glass`, `Set depthWrite: false and layer: 'glass' on "${id}"`);
  }
  return out;
}
