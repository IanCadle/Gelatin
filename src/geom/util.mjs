import { closestName } from '../core/index.mjs';

/** Throw when `opts` is not an options object, or has a key the function does not know. */
export function validateOpts(fnName, opts, allowed) {
  if (opts === undefined || opts === null) return;
  if (typeof opts !== 'object' || Array.isArray(opts)) {
    throw new TypeError(`${fnName}: options must be one object such as { ${[...allowed].slice(0, 2).join(', ')} }, got ${JSON.stringify(opts) ?? typeof opts}`);
  }
  for (const k of Object.keys(opts)) {
    if (allowed.has(k)) continue;
    const near = closestName(k, allowed);
    throw new TypeError(`${fnName}: unknown option "${k}"${near ? ` (did you mean "${near}"?)` : ''}. Valid options: ${[...allowed].join(', ')}`);
  }
}
