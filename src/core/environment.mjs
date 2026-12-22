// Sky, sun, fog and post settings: presets, names, defaults.
import { parseColorLinear } from './color.mjs';
import { vec3 } from './math.mjs';
import { didYouMean, ENVIRONMENT_KEYS, tell, warnOnce, warnUnknownKeys } from './names.mjs';
export { ENVIRONMENT_KEYS };

/** Most lights a scene can have; the WebGPU clustered-light buffer is sized for it. */
export const MAX_CLUSTER_LIGHTS = 256;

/** Shader code of the sky drawn for each preset. */
export const ENV_MODES = /* @__PURE__ */ Object.freeze({ coastal: 0, outdoor: 0, overcast: 0, dusk: 1, sunset: 1, dawn: 2, night: 3, alpine: 4, studio: 5 });

/** What a renderer can show: the finished picture, or one of its ingredients. The numbers are the shaders' codes. */
export const AOV_MODES = /* @__PURE__ */ Object.freeze({
  beauty: 0, albedo: 1, normal: 2, roughness: 3, curvature: 4, cavity: 5, depth: 6, pickId: 7,
  diffuse: 8, specular: 9, motion: 10,
});

/** Ordered list of AOV mode names indexed by `AOV_MODES` code. */
export const AOV_NAMES = /* @__PURE__ */ Object.freeze(Object.keys(AOV_MODES));

/** The AOV_MODES name that `mode` (a name in any case, or a number) stands for, or null after a warning. */
export function aovName(mode) {
  const name = AOV_NAMES[mode] ?? AOV_NAMES.find((n) => n.toLowerCase() === String(mode).toLowerCase());
  if (!name) warnOnce(`Unknown AOV mode "${mode}" (valid: ${AOV_NAMES.join(', ')}).${didYouMean(mode, AOV_NAMES)}`);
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
const COMMON = { shadowRange: 0, shadowNormalBias: null, shadowBounds: null, shadowAutoUpdate: true, ssaoStrength: 0.72, ssaoRadius: 0.045, ssgiStrength: 0.28, ssrStrength: 0.85, hdri: null, hdriIntensity: 1, hdriRotation: 0, hdriBackground: true, backgroundColor: null };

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
const SUN_KEYS = ['sunDir', 'sunElevation', 'sunAzimuth', 'sunColor', 'sunIntensity'];

/** True when an environment input explicitly specifies any sun parameter (direction, angles, colour, or strength). */
export function hasExplicitSun(input) {
  if (!input || typeof input !== 'object') return false;
  for (let i = 0; i < SUN_KEYS.length; i++) if (input[SUN_KEYS[i]] != null) return true;
  return false;
}

/** Return a normalized environment updated with an extracted HDRI sun (rotated by `-hdriRotation`, scaled by `hdriIntensity`). */
export function applyExtractedHdriSun(env, sun) {
  if (!sun?.dir) return env;
  const rot = env.hdriRotation || 0, c = Math.cos(rot), s = Math.sin(rot);
  const [sx, sy, sz] = sun.dir;
  return normalizeEnvironment({
    sunDir: [sx * c + sz * s, sy, -sx * s + sz * c],
    sunColor: sun.color,
    sunIntensity: sun.intensity * (env.hdriIntensity ?? 1),
  }, env);
}

/**
 * Resolve an environment (a preset name or settings) to a value for every key in ENVIRONMENT_KEYS.
 *
 * A scene's environment starts from its preset, or from 'outdoor' when it names none: call this with one argument whenever a
 * scene is set, so nothing carries over. Only a live edit passes `current`, the last result; naming a preset there resets
 * preset-owned atmosphere keys while preserving any active HDRI (`hdri`, `hdriIntensity`, `hdriRotation`, `hdriBackground`)
 * unless `hdri` is explicitly provided (`hdri: null` clears it).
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
  const keepHdri = Boolean(current) && e.hdri === undefined;
  const base = name === null && current ? current : {
    ...COMMON,
    ...ENVIRONMENT_PRESETS[name ?? DEFAULT_PRESET],
    ...(keepHdri ? {
      hdri: current.hdri ?? COMMON.hdri,
      hdriIntensity: current.hdriIntensity ?? COMMON.hdriIntensity,
      hdriRotation: current.hdriRotation ?? COMMON.hdriRotation,
      hdriBackground: current.hdriBackground ?? COMMON.hdriBackground,
    } : null),
  };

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
  out.shadowNormalBias = e.shadowNormalBias === null ? null : check('shadowNormalBias', base.shadowNormalBias, (v) => Number.isFinite(v) && v >= 0, 'a non-negative finite number', 'NON_FINITE_VALUE');
  out.shadowAutoUpdate = Boolean(e.shadowAutoUpdate ?? base.shadowAutoUpdate);
  out.shadowBounds = e.shadowBounds === null ? null : (e.shadowBounds && typeof e.shadowBounds === 'object' ? e.shadowBounds : base.shadowBounds);
  if (e.backgroundColor === null) out.backgroundColor = null;
  else if (e.backgroundColor !== undefined) {
    const bg = parseColorLinear(e.backgroundColor, base.backgroundColor, at('backgroundColor'));
    out.backgroundColor = bg ? [...bg] : null;
  } else {
    out.backgroundColor = base.backgroundColor ? [...base.backgroundColor] : null;
  }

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

const mix = (a, b, t) => a + (b - a) * t;
const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const clamp01 = (v) => (v <= 0 ? 0 : v >= 1 ? 1 : v);

/**
 * Smoothly interpolate between two environments (preset names, partial inputs, or resolved environments).
 * Uses linear-light RGB interpolation, shortest-arc solar azimuth interpolation, and renormalized `sunDir`/`windDir`.
 */
export function lerpEnvironment(a, b, t = 0.5) {
  const ea = normalizeEnvironment(a), eb = normalizeEnvironment(b);
  const u = clamp01(Number.isFinite(t) ? t : 0);
  const out = { preset: u < 0.5 ? ea.preset : eb.preset };
  for (const key of NUMBERS) out[key] = mix(ea[key], eb[key], u);
  for (const key of ['sunColor', 'skyZenith', 'skyHorizon', 'groundColor']) out[key] = mix3(ea[key], eb[key], u);

  out.sunElevation = mix(ea.sunElevation, eb.sunElevation, u);
  const dAz = ((((eb.sunAzimuth - ea.sunAzimuth) % 360) + 540) % 360) - 180;
  out.sunAzimuth = ((ea.sunAzimuth + dAz * u) % 360 + 360) % 360;
  out.sunDir = sunDirFromAngles(out.sunElevation, out.sunAzimuth);

  const wx = mix(ea.windDir[0], eb.windDir[0], u), wz = mix(ea.windDir[1], eb.windDir[1], u);
  const wl = Math.hypot(wx, wz);
  out.windDir = wl > 1e-6 ? [wx / wl, wz / wl] : [...(u < 0.5 ? ea.windDir : eb.windDir)];

  const pick = u < 0.5 ? ea : eb;
  out.hdri = pick.hdri;
  out.hdriBackground = pick.hdriBackground;
  out.shadowNormalBias = ea.shadowNormalBias != null && eb.shadowNormalBias != null
    ? mix(ea.shadowNormalBias, eb.shadowNormalBias, u)
    : pick.shadowNormalBias;
  out.shadowAutoUpdate = pick.shadowAutoUpdate;
  out.shadowBounds = pick.shadowBounds;
  out.backgroundColor = ea.backgroundColor && eb.backgroundColor
    ? mix3(ea.backgroundColor, eb.backgroundColor, u)
    : (pick.backgroundColor ? [...pick.backgroundColor] : null);

  const boxCount = Math.max(ea.softboxes.length, eb.softboxes.length);
  out.softboxes = [];
  for (let i = 0; i < boxCount; i++) {
    const ba = ea.softboxes[i] ?? eb.softboxes[i], bb = eb.softboxes[i] ?? ea.softboxes[i];
    const d = mix3(ba.dir, bb.dir, u);
    out.softboxes.push({
      dir: Math.hypot(d[0], d[1], d[2]) > 1e-6 ? vec3.normalize(d) : [...ba.dir],
      color: mix3(ba.color, bb.color, u),
      intensity: mix(ba.intensity, bb.intensity, u),
      width: mix(ba.width, bb.width, u),
    });
  }
  return out;
}

// Compact 24-hour solar arc keyframes: [hour, preset, sunEl, sunAz, sunRGB(3), sunInt, ambInt, zenRGB(3), horRGB(3), gndRGB(3), clouds, fog, fogH, exp, bloom, bloomT, vig, sh]
const TOD_MIDNIGHT = [0, 'night', 28, 205, 0.44, 0.60, 0.94, 0.62, 0.34, 0.008, 0.015, 0.046, 0.030, 0.052, 0.105, 0.010, 0.018, 0.038, 0.28, 0.0008, 0.035, 1.24, 0.33, 0.86, 0.16, 0.82];
const TOD_FRAMES = /* @__PURE__ */ Object.freeze([
  TOD_MIDNIGHT,
  [4.5, 'night', 5.5, 72, 0.64, 0.56, 0.72, 0.82, 0.44, 0.018, 0.032, 0.090, 0.24, 0.19, 0.32, 0.024, 0.028, 0.052, 0.34, 0.0010, 0.040, 1.18, 0.30, 0.94, 0.14, 0.85],
  [6.0, 'dawn', 8.5, 82, 1.0, 0.62, 0.36, 3.15, 0.80, 0.082, 0.165, 0.40, 0.89, 0.59, 0.48, 0.085, 0.115, 0.155, 0.38, 0.0010, 0.044, 1.09, 0.26, 1.04, 0.11, 0.94],
  [8.5, 'coastal', 30, 108, 1.0, 0.91, 0.77, 4.15, 0.94, 0.068, 0.22, 0.56, 0.58, 0.74, 0.88, 0.105, 0.155, 0.21, 0.40, 0.0006, 0.035, 1.07, 0.22, 1.15, 0.10, 1.0],
  [12.5, 'outdoor', 68, 180, 1.0, 0.97, 0.92, 4.55, 0.98, 0.064, 0.235, 0.63, 0.60, 0.77, 0.92, 0.14, 0.16, 0.17, 0.32, 0.0005, 0.030, 1.02, 0.18, 1.20, 0.08, 1.0],
  [16.5, 'coastal', 28, 242, 1.0, 0.87, 0.68, 4.1, 0.90, 0.068, 0.20, 0.52, 0.67, 0.72, 0.82, 0.11, 0.14, 0.18, 0.42, 0.00065, 0.036, 1.06, 0.23, 1.12, 0.10, 0.98],
  [18.2, 'sunset', 9.5, 262, 1.0, 0.54, 0.22, 3.6, 0.70, 0.075, 0.12, 0.32, 0.95, 0.48, 0.23, 0.10, 0.085, 0.085, 0.45, 0.0009, 0.038, 1.09, 0.29, 1.04, 0.12, 0.95],
  [19.6, 'dusk', 4.5, 274, 0.95, 0.42, 0.20, 1.85, 0.56, 0.032, 0.055, 0.175, 0.64, 0.30, 0.24, 0.042, 0.055, 0.095, 0.48, 0.0010, 0.040, 1.15, 0.31, 0.98, 0.14, 0.88],
  [21.2, 'night', 22, 225, 0.46, 0.62, 0.92, 0.68, 0.36, 0.010, 0.018, 0.052, 0.038, 0.062, 0.12, 0.012, 0.020, 0.042, 0.30, 0.0008, 0.035, 1.24, 0.33, 0.86, 0.16, 0.82],
  [24.0, ...TOD_MIDNIGHT.slice(1)],
].map((r) => Object.freeze(r)));

/** Lean numeric 24-hour solar arc generator (no color-table dependency; used by `viewer.setTimeOfDay` and `environmentAtTimeOfDay`). */
export function timeOfDayPatch(hour = 12, opts = null) {
  const h = (((Number.isFinite(hour) ? hour : 12) % 24) + 24) % 24;
  let a = TOD_FRAMES[0], b = TOD_FRAMES[1];
  for (let i = 0; i < TOD_FRAMES.length - 1; i++) {
    if (h >= TOD_FRAMES[i][0] && h <= TOD_FRAMES[i + 1][0]) { a = TOD_FRAMES[i]; b = TOD_FRAMES[i + 1]; break; }
  }
  const rawT = clamp01((h - a[0]) / Math.max(1e-6, b[0] - a[0]));
  const u = rawT * rawT * (3 - 2 * rawT);
  const m = (i) => a[i] + (b[i] - a[i]) * u;
  let sunElevation = m(2);
  const dAz = ((((b[3] - a[3]) % 360) + 540) % 360) - 180;
  let sunAzimuth = ((a[3] + dAz * u) % 360 + 360) % 360;
  if (opts && typeof opts === 'object') {
    if (Number.isFinite(opts.azimuthOffset) && opts.azimuthOffset !== 0) {
      sunAzimuth = ((sunAzimuth + opts.azimuthOffset) % 360 + 360) % 360;
    }
    if (opts.latitude != null && Number.isFinite(opts.latitude) && h >= 5.2 && h <= 19.8) {
      const latScale = Math.max(0.25, Math.min(1.25, (90 - Math.min(80, Math.abs(opts.latitude))) / 55));
      sunElevation = Math.max(2, Math.min(85, sunElevation * latScale));
    }
  }
  return {
    preset: u < 0.5 ? a[1] : b[1],
    sunElevation,
    sunAzimuth,
    sunDir: sunDirFromAngles(sunElevation, sunAzimuth),
    sunColor: [m(4), m(5), m(6)],
    sunIntensity: m(7),
    ambientIntensity: m(8),
    skyZenith: [m(9), m(10), m(11)],
    skyHorizon: [m(12), m(13), m(14)],
    groundColor: [m(15), m(16), m(17)],
    cloudCoverage: m(18),
    fogDensity: m(19),
    fogHeightFalloff: m(20),
    waterLevel: 0,
    windSpeed: 7.5,
    windDir: [0.85, 0.5268],
    exposure: m(21),
    bloomStrength: m(22),
    bloomThreshold: m(23),
    vignette: m(24),
    shadowStrength: m(25),
    shadowRange: COMMON.shadowRange,
    ssaoStrength: COMMON.ssaoStrength,
    ssaoRadius: COMMON.ssaoRadius,
    ssgiStrength: COMMON.ssgiStrength,
    ssrStrength: COMMON.ssrStrength,
    softboxes: SOFTBOXES.map((s) => ({ dir: [...s.dir], color: [...s.color], intensity: s.intensity, width: s.width })),
  };
}

/**
 * Physically-tuned continuous 24-hour solar arc environment (0..24, wrapping modulo 24).
 * Covers midnight -> dawn -> morning -> noon -> afternoon -> golden hour -> dusk -> night with
 * smooth Hermite blending and optional `azimuthOffset`, `latitude`, and `EnvironmentInput` overrides.
 */
export function environmentAtTimeOfDay(hour = 12, opts = null) {
  const base = { ...COMMON, ...timeOfDayPatch(hour, opts) };
  if (opts && typeof opts === 'object') {
    const { azimuthOffset: _a, latitude: _l, ...rest } = opts;
    if (Object.keys(rest).length > 0) return normalizeEnvironment(rest, base);
  }
  return base;
}
