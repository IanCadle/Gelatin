import test from 'node:test';
import assert from 'node:assert/strict';
import { makeDevice } from './helpers/fake-gpu.mjs';
import { KEY_SPAN, Pipelines } from '../src/gpu/pipelines.mjs';
import { traitBits } from '../src/gpu/pbr-include.mjs';

const HDRI_BIT = traitBits({ HDRI: true });
const SKY_BIT = traitBits({ SKY: true });

const makePipes = () => new Pipelines(makeDevice(), { msaa: 1, swapFormat: 'bgra8unorm' });

test('Pipelines._key distinguishes every trait bit 0..31 except HDRI (including 22nd..32nd bits) and keeps HDRI stripped for non-lean shaders', () => {
  const pipes = makePipes();
  const base = pipes._key('pO', 0);
  const untrimmed = pipes._key('pO', -1);

  assert.ok(Number.isSafeInteger(base), 'base key is a safe integer');
  assert.ok(Number.isSafeInteger(untrimmed), 'untrimmed (-1) key is a safe integer');
  assert.notEqual(untrimmed, base, 'traits < 0 differs from traits = 0');

  // HDRI (bit 3) is stripped on non-lean pO so setHDRI() hits the compiled pipeline in 0 ms
  assert.equal(HDRI_BIT, 8);
  assert.equal(pipes._key('pO', HDRI_BIT), base, 'non-lean pO strips HDRI bit (setHDRI zero-recompile)');
  assert.equal(pipes._key('pO', SKY_BIT | HDRI_BIT), pipes._key('pO', SKY_BIT), 'non-lean pO strips HDRI alongside SKY');

  const seen = new Map([[base, 'base (0)'], [untrimmed, 'untrimmed (-1)']]);
  for (let bit = 0; bit < 32; bit++) {
    const mask = 2 ** bit;
    const key = pipes._key('pO', mask);
    assert.ok(Number.isSafeInteger(key), `bit ${bit} key is a safe integer`);
    if (mask === HDRI_BIT) {
      assert.equal(key, base, 'HDRI bit matches base key on non-lean pO');
      continue;
    }
    assert.notEqual(key, base, `trait bit ${bit} (mask=${mask}) must change _key`);
    assert.notEqual(key, untrimmed, `trait bit ${bit} (mask=${mask}) must not collide with traits < 0`);
    assert.equal(seen.has(key), false, `trait bit ${bit} collided with ${seen.get(key)}`);
    seen.set(key, `bit ${bit}`);

    // Adding HDRI to any high/low trait bit on non-lean pO must still strip HDRI cleanly
    assert.equal(
      pipes._key('pO', mask + HDRI_BIT),
      key,
      `non-lean pO strips HDRI alongside trait bit ${bit} (mask=${mask})`,
    );
  }

  // Multi-bit combinations across 21-bit boundary (bits 21..31) stay distinct and strip HDRI on non-lean pO
  const combos = [
    0x1fffff,
    0x1fffff + (2 ** 21),
    (2 ** 21) + (2 ** 22),
    (2 ** 21) + (2 ** 27),
    0x0fffffff,
    0x7fffffff,
    0xffffffff,
  ];
  for (const mask of combos) {
    const stripped = (mask & HDRI_BIT) ? mask - HDRI_BIT : mask;
    const k = pipes._key('pO', mask);
    assert.ok(Number.isSafeInteger(k), `combo 0x${mask.toString(16)} key is a safe integer`);
    assert.equal(pipes._key('pO', stripped), k, `non-lean pO strips HDRI from 0x${mask.toString(16)}`);
    assert.equal(seen.has(k), false, `combo 0x${mask.toString(16)} collided with ${seen.get(k)}`);
    seen.set(k, `combo 0x${mask.toString(16)}`);
  }
});

test('Pipelines._key is collision-free across name, _sunVisActive, isLean, simpleFlags, high trait bits, and traits < 0', () => {
  const pipes = makePipes();
  const seen = new Map();

  const names = ['pO', 'pODirect', 'skyDirect', 'shO', 'pC'];
  const traitSamples = [
    -1,
    0,
    SKY_BIT,
    SKY_BIT | HDRI_BIT,
    traitBits({ CLIP: true, LIGHTMAP: true, LIGHT_EXT: true }),
    0x1fffff,
    2 ** 21,
    2 ** 22,
    2 ** 25,
    2 ** 27,
    2 ** 30,
    2 ** 31,
    0xffffffff,
  ];

  for (const name of names) {
    for (const sv of [false, true]) {
      pipes.setSunVisActive(sv);
      for (let sf = 0; sf < 8; sf++) {
        pipes.simpleFlags = sf;
        for (const t of traitSamples) {
          const isLean = pipes._isLeanCandidate(name, t);
          const eff = pipes._effTraits(name, t);
          const k = pipes._key(name, t);
          const nid = pipes._nameIds.get(name);
          assert.ok(Number.isSafeInteger(k), `safe integer key for ${name} sv=${sv} sf=${sf} t=${t}`);
          assert.ok(k >= nid * KEY_SPAN && k < (nid + 1) * KEY_SPAN, `key within [nid*KEY_SPAN, (nid+1)*KEY_SPAN) for ${name} sv=${sv} sf=${sf} t=${t}`);

          // Canonical tuple that defines key identity (eff < 0 ignores simpleFlags & isLean)
          const tuple = eff < 0
            ? `${name}|sv=${+sv}|untrimmed`
            : `${name}|sv=${+sv}|sf=${sf}|lean=${+isLean}|eff=${eff}`;
          if (seen.has(k)) {
            assert.equal(seen.get(k), tuple, `unexpected key collision: ${tuple} collided with ${seen.get(k)}`);
          } else {
            seen.set(k, tuple);
          }
        }
      }
    }
  }

  // Explicit regression: lean shO with simpleFlags=7 and all trait bits set must NOT collide with shO traits=-1
  pipes.setSunVisActive(false);
  pipes.simpleFlags = 7;
  assert.equal(pipes._isLeanCandidate('shO', 0x1fffff), true);
  assert.notEqual(pipes._key('shO', 0x1fffff), pipes._key('shO', -1), 'lean shO (0x1fffff, sf=7) must not collide with traits=-1');
  assert.notEqual(pipes._key('shO', 0xffffffff), pipes._key('shO', -1), 'lean shO (0xffffffff, sf=7) must not collide with traits=-1');

  // Explicit check: lean direct shaders do NOT strip HDRI (lean SKY vs non-lean SKY|HDRI must differ)
  pipes.simpleFlags = 0;
  assert.notEqual(pipes._key('pODirect', SKY_BIT), pipes._key('pODirect', SKY_BIT | HDRI_BIT), 'lean pODirect stays distinct from HDRI pODirect');
  assert.notEqual(pipes._key('skyDirect', SKY_BIT), pipes._key('skyDirect', SKY_BIT | HDRI_BIT), 'lean skyDirect stays distinct from HDRI skyDirect');

  // Explicit check: _sunVisActive flips key for both traits >= 0 and traits < 0
  pipes.setSunVisActive(false);
  const kSvOff0 = pipes._key('pO', 2 ** 21);
  const kSvOffNeg = pipes._key('pO', -1);
  pipes.setSunVisActive(true);
  assert.notEqual(pipes._key('pO', 2 ** 21), kSvOff0, '_sunVisActive changes key for high trait bits');
  assert.notEqual(pipes._key('pO', -1), kSvOffNeg, '_sunVisActive changes key for traits < 0');
});

test('Pipelines._evictFieldKey evicts widened high-trait and untrimmed keys within KEY_SPAN without touching neighbors', () => {
  const pipes = makePipes();
  const prevKey = pipes._key('neighbor_before', 0xffffffff);
  const vk = 'field_widened opaque';
  pipes.simpleFlags = 7;
  pipes.setSunVisActive(false);
  const fkLow = pipes._key(vk, 2 ** 21);
  const fkHigh = pipes._key(vk, 0xffffffff);
  const fkNeg = pipes._key(vk, -1);
  pipes.setSunVisActive(true);
  const fkSvHigh = pipes._key(vk, 2 ** 31);
  const fkSvNeg = pipes._key(vk, -1);
  const nextKey = pipes._key('neighbor_after', 0);

  const nid = pipes._nameIds.get(vk);
  for (const fk of [fkLow, fkHigh, fkNeg, fkSvHigh, fkSvNeg]) {
    assert.ok(fk >= nid * KEY_SPAN && fk < (nid + 1) * KEY_SPAN, 'field key stays strictly within KEY_SPAN band');
    pipes.small.set(fk, { fk });
  }
  pipes.small.set(prevKey, { neighbor: 'before' });
  pipes.small.set(nextKey, { neighbor: 'after' });
  pipes.fields.set('field_widened', { id: 'field_widened', variantKeys: [vk], lastUsedFrame: 0 });

  pipes._evictFieldKey('field_widened');
  for (const fk of [fkLow, fkHigh, fkNeg, fkSvHigh, fkSvNeg]) {
    assert.equal(pipes.small.has(fk), false, 'evicted widened field key removed from small');
  }
  assert.equal(pipes.small.has(prevKey), true, 'previous neighbor untouched');
  assert.equal(pipes.small.has(nextKey), true, 'next neighbor untouched');

  // Keys stay exact safe integers even after thousands of distinct pipeline names
  for (let i = 0; i < 4096; i++) pipes._key(`bulk_pipe_${i}`, 0);
  pipes.simpleFlags = 7;
  pipes.setSunVisActive(true);
  const bulkMax = pipes._key('bulk_pipe_4095', 0xffffffff);
  const bulkNeg = pipes._key('bulk_pipe_4095', -1);
  assert.ok(Number.isSafeInteger(bulkMax), 'high nameId + 32-bit traits remains safe integer');
  assert.ok(Number.isSafeInteger(bulkNeg), 'high nameId + untrimmed remains safe integer');
});
