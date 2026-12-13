import test from 'node:test';
import assert from 'node:assert/strict';
import { compileField, createBuilderContext } from '../src/field/index.mjs';
import { testWithKnownFaults } from './helpers/known-faults.mjs';
import { FIELDS, POINTS, firstDifference, inputsAt, onCpu } from './shared/fields.mjs';

const NOISE = ['noise', 'noise3D', 'fbm', 'ridged', 'voronoi'];

test('every field function has a field in the table, which the shared tests also compile for both backends', () => {
  const numbersOnly = ['srgbToLinear', 'linearToSrgb'], context = createBuilderContext();
  const missing = Object.keys(context).filter((k) => typeof context[k] === 'function' && !FIELDS[k] && !numbersOnly.includes(k));
  assert.deepEqual(missing, []);
});

for (const [name, [build, js]] of Object.entries(FIELDS)) {
  test(`field ${name}: the processor version ${js ? 'gives the same numbers as plain JavaScript' : 'stays between 0 and 1 and varies'}`, () => {
    const is = onCpu(compileField(build));
    if (js) return assert.equal(firstDifference(is, POINTS.map((p) => [js(p, inputsAt(p))].flat())), null);
    assert.ok(NOISE.includes(name));
    const values = is.map(([v]) => v);
    assert.ok(values.every((v) => v >= 0 && v <= 1), `${values}`);
    assert.ok(new Set(values.map((v) => v.toFixed(3))).size > 12 && Math.max(...values) - Math.min(...values) > 0.15, `${values}`);
  });
}

testWithKnownFaults({
  'a tag with line breaks in its name stays inside its shader comment': 'only \\r and \\n are taken out; WGSL also ends a comment at \\v \\f U+0085 U+2028 U+2029',
})('a tag with line breaks in its name stays inside its shader comment', () => {
  const { wgsl, glsl } = compileField(FIELDS.tag[0]);
  for (const code of [wgsl, glsl]) {
    assert.match(code, /@tag/);
    assert.doesNotMatch(code, /[\r\v\f\u0085\u2028\u2029]/);
  }
});
