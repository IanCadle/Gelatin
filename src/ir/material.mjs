// What is wrong with the settings of a material or an environment. Core decides that while it reads them; this only turns its
// findings into problems an author can act on, so planning, checking and drawing always agree.
import { materialLayer, normalizeEnvironment, normalizeMaterial } from '../core/index.mjs';
import { isObject, problem } from './util.mjs';

const COLOR = 'Use "#RRGGBB", "rgb(255 128 0)", a CSS color name, or linear [r, g, b] from 0 to 1';
const FIXES = {
  UNKNOWN: (key) => `Use the name given here, or remove "${key}"; nothing reads it`,
  UNUSED: (key) => `Shorten "${key}"`,
  NON_FINITE_VALUE: (key) => `Set "${key}" to a number`,
  RANGE: (key) => (/color/i.test(key) ? COLOR : `Set "${key}" to a number in that range`),
  INVALID_COLOR: () => COLOR,
  AMBIGUOUS_COLOR: () => COLOR,
};
const WARNINGS = ['UNKNOWN', 'UNUSED', 'AMBIGUOUS_COLOR'];

const collect = (read, what, id) => {
  const out = [];
  read(({ code, key, text }) => {
    const fix = FIXES[code]?.(key) ?? `Set "${key}" to one of the values given here`;
    out.push({ ...problem(code, id, `${what(key)}: ${text}`, fix, WARNINGS.includes(code) ? 'warn' : 'error'), property: key });
  });
  return out;
};

/** Problems of the material on object `id`. */
export const materialProblems = (mat, id) => (isObject(mat) ? collect((report) => normalizeMaterial(mat, report), (key) => `Material "${key}" on "${id}"`, id) : []);

/** Problems of a scene's environment, which may be a preset name. */
export const environmentProblems = (env) => collect((report) => normalizeEnvironment(env, null, report), (key) => `Environment "${key}"`, null);

/** The layer a material is drawn in. Bad names are left to materialProblems(). */
export const layerOf = (mat) => materialLayer(isObject(mat) ? mat : null, () => {});
