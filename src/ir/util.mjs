// Small helpers shared by the IR files.
import { closestName } from '../core/index.mjs';

export const isObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v) && !ArrayBuffer.isView(v);

/** Deep copy of a JSON-like value. Typed arrays become arrays, undefined keys are dropped, functions are kept. */
export function clone(v) {
  if (v === null || typeof v !== 'object') return v;
  if (ArrayBuffer.isView(v)) return Array.from(v);
  if (Array.isArray(v)) return v.map(clone);
  const out = {};
  for (const k of Object.keys(v)) if (v[k] !== undefined) out[k] = clone(v[k]);
  return out;
}

export function didYouMean(word, candidates) {
  const near = closestName(word, candidates);
  return near ? ` (did you mean "${near}"?)` : '';
}

/** One finding about a document or a scene. `fixHint` says what to change. */
export function problem(code, semanticId, message, fixHint, severity = 'error') {
  return { severity, code, semanticId, message, fixHint };
}

/** Path of the first NaN or infinite number inside `v`, or null. */
export function nonFinitePath(v, path) {
  if (typeof v === 'number') return Number.isFinite(v) ? null : path;
  if (v === null || typeof v !== 'object') return null;
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    for (let i = 0; i < v.length; i++) {
      const hit = nonFinitePath(v[i], `${path}[${i}]`);
      if (hit) return hit;
    }
    return null;
  }
  for (const k of Object.keys(v)) {
    const hit = nonFinitePath(v[k], `${path}.${k}`);
    if (hit) return hit;
  }
  return null;
}
