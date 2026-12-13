// Argument checks shared by the geometry generators and the WASM kernels.

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Throw when `opts` is not an options object, or has a key the function does not know. */
export function validateOpts(fnName, opts, allowed, suggestions = {}) {
  if (opts === undefined || opts === null) return;
  if (typeof opts !== 'object' || Array.isArray(opts)) {
    throw new TypeError(`${fnName}: options must be one object such as { ${[...allowed].slice(0, 2).join(', ')} }, got ${JSON.stringify(opts) ?? typeof opts}`);
  }
  for (const k of Object.keys(opts)) {
    if (!allowed.has(k)) {
      const hint = suggestions[k] ? ` (did you mean "${suggestions[k]}"?)` : '';
      throw new TypeError(`${fnName}: unknown option "${k}"${hint}. Valid options: ${[...allowed].join(', ')}`);
    }
  }
}
