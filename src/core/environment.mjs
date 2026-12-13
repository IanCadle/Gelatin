// Sky, sun, fog and post settings: presets, names, defaults.
import { parseColorLinear } from './color.mjs';
import { vec3 } from './math.mjs';
import { didYouMean, tell, warnOnce, warnUnknownKeys } from './names.mjs';

/** Most lights a scene can have; the WebGPU clustered-light buffer is sized for it. */
export const MAX_CLUSTER_LIGHTS = 256;

/** Shader code of the sky drawn for each preset. */
export const ENV_MODES = /* @__PURE__ */ Object.freeze({ coastal: 0, outdoor: 0, overcast: 0, dusk: 1, sunset: 1, dawn: 2, night: 3, alpine: 4, studio: 5 });

/** What a renderer can show: the finished picture, or one of its ingredients. The numbers are the shaders' codes. */
export const AOV_MODES = /* @__PURE__ */ Object.freeze({ beauty: 0, albedo: 1, normal: 2, roughness: 3, curvature: 4, cavity: 5, depth: 6, pickId: 7 });

/** The AOV_MODES name that `mode` (a name in any case, or a number) stands for, or null after a warning. */
export function aovName(mode) {
  const names = Object.keys(AOV_MODES), name = names[mode] ?? names.find((n) => n.toLowerCase() === String(mode).toLowerCase());
  if (!name) warnOnce(`Unknown AOV mode "${mode}" (valid: ${names.join(', ')}).${didYouMean(mode, names)}`);
  return name ?? null;
}

/** Unit vector towards the sun. Elevation is degrees above the horizon; azimuth 0 is +Z and 90 is +X. */
export function sunDirFromAngles(elevation, azimuth) {
  const e = elevation * Math.PI / 180, a = azimuth * Math.PI / 180;
  return vec3.normalize([Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a)]);
}

const SOFTBOXES = [
  { dir: [0.22, 0.92, 0.32], color: [1, 0.98, 0.95], intensity: 3.4, width: 0.34 },
  { dir: [-0.82, 0.38, -0.42], color: [0.76, 0.88, 1], intensity: 2.6, width: 0.22 },
  { dir: [0.78, 0.26, -0.56], color: [1, 0.88, 0.74], intensity: 1.8, width: 0.3 },
];

const preset = (name, sunElevation, sunAzimuth, sunColor, sunIntensity, ambientIntensity, skyZenith, skyHorizon, groundColor, cloudCoverage, fogDensity, fogHeightFalloff, waterLevel, windSpeed, windDir, exposure, bloomStrength, bloomThreshold, vignette, shadowStrength) => Object.freeze({
  preset: name, sunElevation, sunAzimuth, sunColor, sunIntensity, ambientIntensity, skyZenith, skyHorizon, groundColor,
  cloudCoverage, fogDensity, fogHeightFalloff, waterLevel, windSpeed, windDir, exposure, bloomStrength, bloomThreshold, vignette, shadowStrength,
  softboxes: SOFTBOXES,
});

/** Full settings of each preset, using only names an environment accepts, so `{ ...ENVIRONMENT_PRESETS.dusk, exposure: 1 }` works. */
export const ENVIRONMENT_PRESETS = /* @__PURE__ */ (() => Object.freeze({
  coastal: preset('coastal', 28, 42, [1, 0.9, 0.74], 4.2, 0.95, [0.065, 0.22, 0.56], [0.58, 0.74, 0.88], [0.1, 0.16, 0.22], 0.42, 0.0022, 0.035, 0, 8.5, [0.85, 0.52], 1.08, 0.22, 1.15, 0.1, 1),
  outdoor: preset('outdoor', 44, 50, [1, 0.94, 0.84], 3.8, 0.88, [0.09, 0.26, 0.62], [0.62, 0.76, 0.90], [0.16, 0.16, 0.14], 0.32, 0.002, 0.03, -1000, 6.0, [0.85, 0.52], 1.05, 0.2, 1.15, 0.08, 1),
  dusk: preset('dusk', 6.5, 245, [1, 0.46, 0.18], 3.1, 0.72, [0.045, 0.075, 0.22], [0.88, 0.42, 0.22], [0.05, 0.07, 0.12], 0.52, 0.0036, 0.04, 0, 10.5, [0.78, 0.62], 1.12, 0.3, 1, 0.14, 0.95),
  sunset: preset('sunset', 10, 255, [1, 0.54, 0.22], 3.6, 0.68, [0.08, 0.12, 0.32], [0.94, 0.48, 0.24], [0.12, 0.09, 0.08], 0.44, 0.0032, 0.038, -1000, 7.0, [0.9, 0.43], 1.08, 0.28, 1.05, 0.12, 0.95),
  dawn: preset('dawn', 11, 85, [1, 0.68, 0.44], 3.4, 0.85, [0.09, 0.18, 0.42], [0.86, 0.62, 0.54], [0.09, 0.12, 0.16], 0.38, 0.0032, 0.045, 0, 6, [0.86, 0.5], 1.08, 0.24, 1.05, 0.11, 0.95),
  night: preset('night', 32, 210, [0.46, 0.62, 0.92], 0.65, 0.36, [0.008, 0.016, 0.048], [0.032, 0.055, 0.11], [0.01, 0.02, 0.04], 0.28, 0.0028, 0.035, 0, 7.5, [0.82, 0.57], 1.25, 0.34, 0.85, 0.16, 0.85),
  alpine: preset('alpine', 42, 135, [1, 0.96, 0.9], 4.8, 1.05, [0.04, 0.16, 0.52], [0.56, 0.78, 0.96], [0.16, 0.18, 0.2], 0.25, 0.0014, 0.025, 0, 6.5, [0.9, 0.43], 1.02, 0.18, 1.25, 0.08, 1),
  overcast: preset('overcast', 52, 35, [0.92, 0.94, 0.98], 1.8, 1.05, [0.34, 0.38, 0.44], [0.62, 0.66, 0.71], [0.2, 0.2, 0.2], 0.92, 0.0045, 0.03, -1000, 6.5, [0.6, 0.8], 1.04, 0.12, 1.3, 0.08, 0.65),
  studio: preset('studio', 55, 35, [1, 0.98, 0.95], 1.65, 0.85, [0.02, 0.024, 0.032], [0.048, 0.055, 0.072], [0.015, 0.018, 0.024], 0, 0, 0.01, -1000, 0, [1, 0], 1.15, 0.22, 1.15, 0.12, 0.85),
}))();

const DEFAULT_PRESET = 'outdoor';

// Settings no preset changes. shadowRange 0 fits the shadows to what the camera sees.
const COMMON = { shadowRange: 0, ssaoStrength: 0.72, ssaoRadius: 0.045, ssgiStrength: 0.28, ssrStrength: 0.85, hdri: null, hdriIntensity: 1, hdriRotation: 0, hdriBackground: true };

/** Every setting an environment accepts. One name per setting. */
export const ENVIRONMENT_KEYS = /* @__PURE__ */ new Set([
  'preset', 'sunElevation', 'sunAzimuth', 'sunDir', 'sunColor', 'sunIntensity', 'ambientIntensity',
  'skyZenith', 'skyHorizon', 'groundColor', 'cloudCoverage', 'fogDensity', 'fogHeightFalloff', 'waterLevel', 'windSpeed', 'windDir',
  'exposure', 'bloomStrength', 'bloomThreshold', 'vignette', 'shadowStrength', 'shadowRange',
  'ssaoStrength', 'ssaoRadius', 'ssgiStrength', 'ssrStrength', 'hdri', 'hdriIntensity', 'hdriRotation', 'hdriBackground', 'softboxes',
]);

/** Names that used to be accepted: the name to use now, or a sentence when there is none. */
export const REMOVED_ENVIRONMENT_KEYS = /* @__PURE__ */ Object.freeze({
  mode: 'preset', modeName: 'preset', sunDirection: 'sunDir', sunPower: 'sunIntensity', zenithColor: 'skyZenith', horizonColor: 'skyHorizon',
  fogColor: 'Fog fades to "skyHorizon". Set that.',
  wind: 'Use "windSpeed" in metres per second.', windStrength: 'Use "windSpeed" in metres per second.', windDirection: 'windDir', bloomIntensity: 'bloomStrength',
  cyclorama: 'The "studio" preset draws the backdrop. Remove it.',
  lights: 'Add lights with scene.addLight().',
  intensity: 'hdriIntensity', rotation: 'hdriRotation', background: 'hdriBackground',
});

const NUMBERS = ['sunIntensity', 'ambientIntensity', 'cloudCoverage', 'fogDensity', 'fogHeightFalloff', 'waterLevel', 'windSpeed', 'exposure',
  'bloomStrength', 'bloomThreshold', 'vignette', 'shadowStrength', 'shadowRange', 'ssaoStrength', 'ssaoRadius', 'ssgiStrength', 'ssrStrength',
  'hdriIntensity', 'hdriRotation'];

/**
 * Resolve an environment (a preset name or settings) to a value for every key in ENVIRONMENT_KEYS.
 *
 * A scene's environment starts from its preset, or from 'outdoor' when it names none: call this with one argument whenever a
 * scene is set, so nothing carries over. Only a live edit passes `current`, the last result; naming a preset there starts fresh.
 * Colours come out linear, `sunDir` and `windDir` ([x, z]) unit length. An explicit `sunDir` wins over the angles and sets them.
 * The output is itself valid input. Bad keys and values warn once and leave the base value.
 * With `report`, nothing is printed: it gets { code, key, text } for each problem. The codes are UNKNOWN, NON_FINITE_VALUE,
 * INVALID_COLOR, AMBIGUOUS_COLOR, INVALID_ENVIRONMENT and UNUSED.
 */
export function normalizeEnvironment(input = null, current = null, report = null) {
  const e = typeof input === 'string' ? { preset: input } : input ?? {};
  const at = (key) => (report ? (code, text) => report({ code, key, text }) : `environment ${key}`);
  warnUnknownKeys(e, ENVIRONMENT_KEYS, report ? (code, text, key) => at(key)(code, text) : 'environment', REMOVED_ENVIRONMENT_KEYS);
  let name = e.preset ?? null;
  if (name !== null && !Object.hasOwn(ENVIRONMENT_PRESETS, name)) {
    const names = Object.keys(ENVIRONMENT_PRESETS);
    tell(at('preset'), 'INVALID_ENVIRONMENT', `"${name}" does not exist (valid: ${names.join(', ')}).${didYouMean(name, names)}`);
    name = null;
  }
  const base = name === null && current ? current : { ...COMMON, ...ENVIRONMENT_PRESETS[name ?? DEFAULT_PRESET] };

  const check = (key, dflt, ok, what, code = 'INVALID_ENVIRONMENT') => {
    if (e[key] == null) return dflt;
    if (ok(e[key])) return e[key];
    tell(at(key), code, `must be ${what}, got ${typeof e[key] === 'object' ? JSON.stringify(e[key]) : String(e[key])}; ignored.`);
    return dflt;
  };
  const number = (key) => check(key, base[key], Number.isFinite, 'a finite number', 'NON_FINITE_VALUE');
  const direction = (key, size) => check(key, null, (v) => v.length >= size && Array.from(v).every(Number.isFinite) && Math.hypot(...v) > 0, `a direction of ${size} numbers`);
  const color = (key) => [...parseColorLinear(e[key], base[key], at(key))];

  const out = { preset: base.preset };
  for (const key of NUMBERS) out[key] = number(key);
  for (const key of ['sunColor', 'skyZenith', 'skyHorizon', 'groundColor']) out[key] = color(key);

  const sun = direction('sunDir', 3) ?? (e.sunElevation == null && e.sunAzimuth == null ? base.sunDir : null);
  if (sun) {
    out.sunDir = vec3.normalize(sun);
    out.sunElevation = Math.asin(out.sunDir[1]) * 180 / Math.PI;
    out.sunAzimuth = Math.atan2(out.sunDir[0], out.sunDir[2]) * 180 / Math.PI;
  } else {
    out.sunElevation = number('sunElevation');
    out.sunAzimuth = number('sunAzimuth');
    out.sunDir = sunDirFromAngles(out.sunElevation, out.sunAzimuth);
  }

  // Wind is horizontal: take [x, z], or x and z of a 3D direction.
  const w = direction('windDir', 2) ?? base.windDir, wz = w.length > 2 ? w[2] : w[1], wl = Math.hypot(w[0], wz) || 1;
  out.windDir = [w[0] / wl, wz / wl];

  out.hdri = e.hdri !== undefined ? e.hdri : base.hdri;
  out.hdriBackground = Boolean(e.hdriBackground ?? base.hdriBackground);

  const boxes = check('softboxes', base.softboxes, Array.isArray, 'an array');
  const read = (list) => list.slice(0, 3).map((b) => ({
    dir: vec3.normalize(b.dir ?? [0, 1, 0]),
    color: parseColorLinear(b.color, [1, 1, 1], at('softboxes')),
    intensity: b.intensity ?? 2,
    width: b.width ?? 0.28,
  }));
  const plain = (list) => JSON.stringify(list, (_, v) => (typeof v === 'number' ? Number(v.toFixed(4)) : v));
  out.softboxes = read(boxes);
  // Every preset has the usual boxes, so that naming "studio" later finds them; only other ones are worth a word.
  if (e.softboxes?.length && out.preset !== 'studio' && plain(out.softboxes) !== plain(read(base.softboxes))) tell(at('softboxes'), 'UNUSED', 'are drawn by the "studio" preset only.');
  else if (boxes.length > 3) tell(at('softboxes'), 'UNUSED', `has ${boxes.length} boxes; only the first 3 are drawn.`);
  if (out.preset === 'studio' && out.fogDensity > 0 && out.fogDensity !== base.fogDensity) tell(at('fogDensity'), 'UNUSED', 'does nothing in the "studio" preset.');
  return out;
}
