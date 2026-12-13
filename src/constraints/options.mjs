// Reading what the caller wrote: option values, misspelled names and references to nodes.

import { closestName, splitDottedId } from '../core/index.mjs';

export const NUMBER = { type: 'number' };
export const POSITIVE = { type: 'number', above: 0 };
export const NOT_NEGATIVE = { type: 'number', min: 0 };
export const BOOLEAN = { type: 'boolean' };
export const STRING = { type: 'string' };
export const VEC2 = { type: 'numbers', length: 2 };
export const VEC3 = { type: 'numbers', length: 3 };
export const oneOf = (...values) => ({ type: 'choice', values });
export const listOf = (...values) => ({ type: 'choices', values });

export const isNumber = (v) => typeof v === 'number' && Number.isFinite(v);
export const isNumbers = (v, length) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === length
  && Array.prototype.every.call(v, isNumber);

export function didYouMean(word, names) {
  const near = closestName(word, names);
  return near === null ? '' : ` Did you mean "${near}"?`;
}

// null when the value is fine, otherwise what it should have been
function wantedValue(spec, value) {
  switch (spec.type) {
    case 'number':
      if (isNumber(value) && !(value <= spec.above) && !(value < spec.min)) return null;
      return spec.above === 0 ? 'a number above 0' : spec.min === 0 ? 'a number of 0 or more' : 'a finite number';
    case 'numbers':
      return isNumbers(value, spec.length) ? null : `an array of ${spec.length} finite numbers`;
    case 'choice':
      return spec.values.includes(value) ? null : `one of: ${spec.values.join(', ')}.${didYouMean(value, spec.values)}`;
    case 'choices': {
      const list = `a list of: ${spec.values.join(', ')}`;
      if (!Array.isArray(value) || value.length === 0) return list;
      const bad = value.find((v) => !spec.values.includes(v));
      return bad === undefined ? null : `${list}.${didYouMean(bad, spec.values)}`;
    }
    default:
      return typeof value === spec.type ? null : `a ${spec.type}`;
  }
}

/**
 * Report every unknown key and bad value in `given`. Returns false when a value is unusable.
 * An unknown key is reported but leaves the rest usable.
 */
export function checkOptions(given, options, otherKeys, label, report) {
  let usable = true;
  for (const [key, value] of Object.entries(given)) {
    if (value === undefined || key.startsWith('_') || otherKeys.includes(key)) continue;
    if (!Object.hasOwn(options, key)) {
      const names = Object.keys(options);
      report({
        option: key,
        message: `${label} has an unknown option "${key}".${didYouMean(key, names)} Options: ${names.join(', ')}`,
      });
      continue;
    }
    const wanted = wantedValue(options[key], value);
    if (wanted === null) continue;
    usable = false;
    report({
      option: key,
      message: `${label} has an invalid ${key} ${typeof value === 'number' ? value : JSON.stringify(value)}: use ${wanted}`,
    });
  }
  return usable;
}

/**
 * Read a reference the way the solver does. `ids` is a Map or Set of node ids.
 * A string is tried as a whole id first, then as "id.socket" with the longest id that exists, so ids may hold dots.
 */
export function resolveReference(ref, ids) {
  const found = (nodeId, socket, point) => ({ ok: true, nodeId, socket, point, reason: null });
  const fail = (reason) => ({ ok: false, nodeId: null, socket: null, point: null, reason });
  const missing = (id) => fail(`unknown node "${id}".${didYouMean(id, ids.keys())}`);
  if (typeof ref === 'string') {
    const at = splitDottedId(ref, (id) => ids.has(id));
    return at ? found(at.id, at.part, null) : missing(ref);
  }
  // A missing height means "on the ground there".
  if (isNumbers(ref, 2)) return found(null, null, [ref[0], null, ref[1]]);
  if (isNumbers(ref, 3)) return found(null, null, [ref[0], ref[1], ref[2]]);
  if (ref && typeof ref === 'object') {
    if (ref.node !== undefined) return ids.has(ref.node) ? found(ref.node, ref.socket ?? null, null) : missing(ref.node);
    if (isNumber(ref.x) && isNumber(ref.z) && (ref.y === undefined || isNumber(ref.y))) {
      return found(null, null, [ref.x, ref.y ?? null, ref.z]);
    }
  }
  return fail(ref === undefined || ref === null
    ? 'a node id, "id.socket" or position is missing'
    : `${JSON.stringify(ref)} is not a node id, "id.socket" or position`);
}
