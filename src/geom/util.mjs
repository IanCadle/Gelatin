import { closestName } from '../core/index.mjs';

/**
 * Throw when `opts` is not an options object, has a key the function does not know, a number that
 * is not finite (only the `limits` may be infinite), or a word that is not among the `choices` of
 * that option.
 */
export function validateOpts(fnName, opts, allowed, choices = {}, limits = []) {
  if (opts === undefined || opts === null) return;
  if (typeof opts !== 'object' || Array.isArray(opts)) {
    throw new TypeError(`${fnName}: options must be one object such as { ${[...allowed].slice(0, 2).join(', ')} }, got ${JSON.stringify(opts) ?? typeof opts}`);
  }
  for (const k of Object.keys(opts)) {
    if (typeof opts[k] === 'number' && !Number.isFinite(opts[k]) && (Number.isNaN(opts[k]) || !limits.includes(k))) throw new RangeError(`${fnName}: ${k} must be a finite number, got ${opts[k]}`);
    if (choices[k] && opts[k] != null && !choices[k].includes(opts[k])) {
      throw new RangeError(`${fnName}: ${k} must be ${choices[k].map((c) => `'${c}'`).join(' or ')}, got ${JSON.stringify(opts[k])}`);
    }
    if (allowed.has(k)) continue;
    const near = closestName(k, allowed);
    throw new TypeError(`${fnName}: unknown option "${k}"${near ? ` (did you mean "${near}"?)` : ''}. Valid options: ${[...allowed].join(', ')}`);
  }
}
