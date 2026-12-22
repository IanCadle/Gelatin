// Name checking shared by every module that takes options: closest match, one-time warnings, unknown keys.

/** Every setting an environment accepts. One name per setting. */
export const ENVIRONMENT_KEYS = /* @__PURE__ */ new Set([
  'preset', 'sunElevation', 'sunAzimuth', 'sunDir', 'sunColor', 'sunIntensity', 'ambientIntensity',
  'skyZenith', 'skyHorizon', 'groundColor', 'backgroundColor', 'cloudCoverage', 'fogDensity', 'fogHeightFalloff', 'waterLevel', 'windSpeed', 'windDir',
  'exposure', 'bloomStrength', 'bloomThreshold', 'vignette', 'shadowStrength', 'shadowRange', 'shadowNormalBias', 'shadowBounds', 'shadowAutoUpdate',
  'ssaoStrength', 'ssaoRadius', 'ssgiStrength', 'ssrStrength', 'hdri', 'hdriIntensity', 'hdriRotation', 'hdriBackground', 'softboxes',
]);

/** Optional WebGPU Policy-R1 features probed on the adapter unless `forceBaseline` is set. */
export const R1_FEATURES = /* @__PURE__ */ Object.freeze([
  'texture-compression-bc', 'texture-compression-etc2', 'texture-compression-astc', 'subgroups', 'shader-f16', 'primitive-index',
]);
const GPU_LIMITS = /* @__PURE__ */ Object.freeze([
  ['maxTextureArrayLayers', 256, 2048],
  ['maxSampledTexturesPerShaderStage', 16, 32],
  ['maxStorageBufferBindingSize', 134217728, 1073741824], ['maxBufferSize', 268435456, 2147483648],
]);

/** Build a WebGPU `requestDevice()` descriptor clamped to `adapter.limits` (or `{}` under `forceBaseline`). */
export function buildGpuDeviceDesc(adapter, forceBaseline = false) {
  if (forceBaseline || !adapter) return {};
  const has = adapter.limits ?? {}, lim = {};
  for (const [k, lo, hi] of GPU_LIMITS) if (has[k] > lo) lim[k] = Math.min(hi, has[k]);
  const feat = R1_FEATURES.filter((f) => adapter.features?.has?.(f));
  const desc = {};
  if (Object.keys(lim).length) desc.requiredLimits = lim;
  if (feat.length) desc.requiredFeatures = feat;
  return desc;
}

/** Per-instance one-time warning emitter (bounded Set so distinct viewers never silence each other). */
export function createWarnOnce(sink = null) {
  const seen = new Set();
  return (message) => {
    if (seen.has(message)) return;
    if (seen.size < 2048) seen.add(message);
    if (typeof sink === 'function') sink(message);
    else console?.warn?.(`[Gelatin] ${message}`);
  };
}

/** Console warning with the engine prefix, printed once per distinct text. */
export const warnOnce = /* @__PURE__ */ createWarnOnce();

/** Normalize texture sampler anisotropy (`4 | 8 | 16`, default `4` in 1.x). Invalid values warn once and clamp to the nearest allowed tier. */
export function normalizeAnisotropy(value, warn = warnOnce) {
  if (value === undefined || value === null) return 4;
  if (value === 4 || value === 8 || value === 16) return value;
  const clamped = typeof value === 'number' && Number.isFinite(value)
    ? (value <= 6 ? 4 : value <= 12 ? 8 : 16)
    : 4;
  warn?.(`anisotropy: expected 4, 8, or 16 (got ${typeof value === 'string' ? JSON.stringify(value) : value}); using ${clamped}.`);
  return clamped;
}

/**
 * Report a problem. `where` is normally the words a console warning starts with. A function there is called with (code, text)
 * instead, which is how the scene checker collects the same findings without printing them.
 */
export function tell(where, code, text) {
  if (typeof where === 'function') where(code, text);
  else warnOnce(`${where}: ${text}`);
}

function editDistance(a, b) {
  const row = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let diag = row[0];
    row[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const up = row[j];
      row[j] = a[i - 1] === b[j - 1] ? diag : 1 + Math.min(diag, up, row[j - 1]);
      diag = up;
    }
  }
  return row[b.length];
}

/** The candidate most like `name` (case ignored), or null when nothing is close enough to be a likely typo. */
export function closestName(name, candidates) {
  const low = String(name).toLowerCase();
  let best = null, bestDist = Infinity;
  for (const cand of candidates) {
    if (cand == null) continue;
    const c = String(cand).toLowerCase();
    let d = editDistance(low, c);
    if (low.length >= 4 && c.length >= 4 && (c.includes(low) || low.includes(c))) d = Math.min(d, 2);
    if (d < bestDist) { bestDist = d; best = cand; }
  }
  // Half of a short name may be wrong at most, or every short name would be "close" to every other.
  const length = Math.max(low.length, String(best).length);
  return best !== null && bestDist <= Math.min(length >> 1, Math.max(2, Math.floor(length * 0.45))) ? best : null;
}

/** ` Did you mean "x"?` for the closest of `candidates`, ready to follow the end of a sentence, or an empty string. */
export function didYouMean(name, candidates) {
  const near = typeof name === 'string' ? closestName(name, candidates) : null;
  return near === null ? '' : ` Did you mean "${near}"?`;
}

/**
 * Warn once per key of `obj` that is not in `knownKeys`, and return those keys. Keys starting with `_` are private and skipped.
 * `removed` maps an old name to the name that replaced it, or to a whole sentence when nothing did.
 * `where` may be a function, called with ('UNKNOWN', text, key) for each.
 */
export function warnUnknownKeys(obj, knownKeys, where = 'options', removed = null) {
  if (!obj || typeof obj !== 'object') return [];
  const known = knownKeys instanceof Set ? knownKeys : new Set(knownKeys);
  let unknown = null;
  for (const k in obj) {
    if (Object.hasOwn(obj, k) && k.charCodeAt(0) !== 95 && !known.has(k)) {
      if (!unknown) unknown = [];
      unknown.push(k);
    }
  }
  if (!unknown) return [];
  const loc = typeof where === 'function' ? where : String(where);
  for (let i = 0; i < unknown.length; i++) {
    const key = unknown[i];
    const old = removed && Object.hasOwn(removed, key) ? removed[key] : null;
    const hint = old ? (old.includes(' ') ? ` ${old}` : ` Use "${old}".`) : didYouMean(key, known);
    if (typeof loc === 'function') loc('UNKNOWN', `is not a known setting.${hint}`, key);
    else warnOnce(`Unknown key "${key}" in ${loc}.${hint}`);
  }
  return unknown;
}

// Rules for readOptions(): what a value must be, as a test and as words that follow "needs".
export const ANYTHING = /* @__PURE__ */ Object.freeze([() => true, '']);
export const TRIPLE = /* @__PURE__ */ Object.freeze([(v) => v?.length >= 3 && [0, 1, 2].every((i) => Number.isFinite(v[i])), 'three numbers']);
export const DIRECTION = /* @__PURE__ */ Object.freeze([(v) => TRIPLE[0](v) && Math.hypot(v[0], v[1], v[2]) > 0, 'three numbers that are not all 0']);
export function numberFrom(min = -Infinity, max = Infinity) {
  const range = min === -Infinity ? '' : max === Infinity ? ` of at least ${min}` : ` from ${min} to ${max}`;
  return [(v) => Number.isFinite(v) && v >= min && v <= max, `a number${range}`];
}
export const oneOf = (names) => [(v) => names.includes(v), `one of ${names.join(', ')}`, names];

const shown = (v) => {
  if (typeof v === 'string') return `"${v}"`;
  if (Array.isArray(v) || ArrayBuffer.isView(v)) return `[${Array.from(v).slice(0, 4).join(', ')}]`;
  return v && typeof v === 'object' ? 'an object' : String(v);
};

/**
 * The settings in `obj` that can be used. `rules` has one rule per known key. Every other key, and every value that its rule
 * refuses, is named once with `say` and left out, so that the default or the value before it stays. So is undefined and null.
 */
export function readOptions(obj, rules, where, removed = null, say = warnOnce) {
  const good = {};
  if (obj == null) return good;
  if (typeof obj !== 'object') { say(`${where} needs an object, got ${shown(obj)}.`); return good; }
  warnUnknownKeys(obj, Object.keys(rules), (_code, text, key) => say(`${where}: "${key}" ${text}`), removed);
  for (const [key, [fits, words, names]] of Object.entries(rules)) {
    const value = obj[key];
    if (value == null) continue;
    if (fits(value)) good[key] = value;
    else say(`${where}: ${key} needs ${words}, got ${shown(value)}. This is ignored.${names ? didYouMean(value, names) : ''}`);
  }
  return good;
}
