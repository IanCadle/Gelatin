// Name checking shared by every module that takes options: closest match, one-time warnings, unknown keys.

// ponytail: grows by one short string per distinct warning; cap it if a page ever makes millions of them.
const warned = /* @__PURE__ */ new Set();

/** Console warning with the engine prefix, printed once per distinct text. */
export function warnOnce(message) {
  if (warned.has(message)) return;
  warned.add(message);
  console?.warn?.(`[Gelatin4] ${message}`);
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
  const unknown = Object.keys(obj).filter((k) => k[0] !== '_' && !known.has(k));
  for (const key of unknown) {
    const old = removed && Object.hasOwn(removed, key) ? removed[key] : null;
    const hint = old ? (old.includes(' ') ? ` ${old}` : ` Use "${old}".`) : didYouMean(key, known);
    if (typeof where === 'function') where('UNKNOWN', `is not a known setting.${hint}`, key);
    else warnOnce(`Unknown key "${key}" in ${where}.${hint}`);
  }
  return unknown;
}
