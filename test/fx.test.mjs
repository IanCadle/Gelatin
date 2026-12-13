import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createParticleSystem } from '../src/fx/index.mjs';
import { parseColorLinear } from '../src/core/index.mjs';

const warnings = (fn) => {
  const said = [], warn = console.warn;
  console.warn = (m) => said.push(String(m));
  try { fn(); } finally { console.warn = warn; }
  return said.join('\n');
};

test('fx: particle colours follow the one rule in core', () => {
  for (const c of ['#ff8800', 'orange', 'hsl(20 80% 50%)', 2, [3, 2, 1], { r: 1, g: 0.5, b: 0 }]) {
    assert.deepEqual(createParticleSystem(null, { colorStart: c }).getState().colorStart, parseColorLinear(c));
  }
  const ps = createParticleSystem(null, {});
  const before = ps.getState().colorStart;
  assert.match(warnings(() => ps.updateOptions({ colorStart: 'ornage' })), /updateOptions.*colorStart.*ornage.*orange/);
  assert.deepEqual(ps.getState().colorStart, before, 'a bad colour leaves the old one');
});

test('fx: unknown particle options are reported with the nearest name', () => {
  assert.match(warnings(() => createParticleSystem(null, { hdrgain: 2 })), /"hdrgain".*"hdrGain"/);
  assert.match(warnings(() => createParticleSystem(null, {}).updateOptions({ lifemax: 2 })), /"lifemax".*"lifeMax"/);
  assert.equal(warnings(() => createParticleSystem(null, { id: 'a', preset: 'smoke', count: 100, seed: 'x', floorY: 0, blend: 'alpha', autoAttach: false })), '');
});
