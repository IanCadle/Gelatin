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

const MAX_VERTICES = 4194304; // about 8 million triangles, and seconds of work
export const MAX_OUTLINE = 65536; // filling an outline takes time with the square of its points

/** Throw when the named settings ask for more `what` than a page can make without freezing: mostly a typo. */
export function checkAmount(fnName, settings, amount, limit = MAX_VERTICES, what = 'vertices') {
  if (amount <= limit) return;
  const given = Object.entries(settings).map(([k, v]) => `${k} ${v}`).join(' and ');
  throw new RangeError(`${fnName}: ${given} would make about ${amount} ${what}, and the limit is ${limit}. Use less detail, or split the shape into several meshes.`);
}
