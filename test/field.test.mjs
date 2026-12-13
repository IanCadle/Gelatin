import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createBuilderContext, compileField, defineMaterial, field, color } from '../src/field/index.mjs';
import { materialLayer, normalizeMaterial, parseColorLinear } from '../src/core/index.mjs';
import { FIELD_SAMPLES, NASTY_TAGS } from './helpers/field-samples.mjs';

const warnings = (fn) => {
  const said = [], warn = console.warn;
  console.warn = (m) => said.push(String(m));
  try { fn(); } finally { console.warn = warn; }
  return said;
};

// Words a shader may not use as a name: WGSL keywords and reserved words, then GLSL ES 3.00.
const WGSL_RESERVED = new Set(('alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override requires return struct switch true var while ' +
  'NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require resource restrict self set shared sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with writeonly yield').split(' '));
const GLSL_RESERVED = new Set(('const uniform layout centroid flat smooth break continue do for while switch case default if else in out inout float int void bool true false invariant discard return lowp mediump highp precision struct uint ' +
  'attribute varying coherent volatile restrict readonly writeonly resource atomic_uint noperspective patch sample subroutine common partition active asm class union enum typedef template this goto inline noinline volatile public static extern external interface long short double half fixed unsigned superp input output hvec2 hvec3 hvec4 dvec2 dvec3 dvec4 fvec2 fvec3 fvec4 sampler3DRect filter image1D image2D image3D sizeof cast namespace using').split(' '));
const declared = {
  wgsl: (code) => [...code.matchAll(/\b(?:let|var|fn|const|struct)\s+(\w+)|\b(\w+)\s*:\s*(?:vec|f32|i32|u32|bool|mat)/g)].map((m) => m[1] ?? m[2]),
  glsl: (code) => [...code.matchAll(/\b(?:float|int|uint|bool|[iub]?vec[234]|mat[234]|struct)\s+(\w+)/g)].map((m) => m[1]),
};

test('field: every function of the builder has a sample, and its shader uses no reserved word', () => {
  const ctx = createBuilderContext();
  const skip = new Set(['srgbToLinear', 'linearToSrgb', 'position', 'pos', 'uv', 'x', 'y', 'z', 'xy', 'xz', 'yz', 'xyz']); // plain numbers, or used by the others
  for (const name of Object.keys(ctx)) if (!name.startsWith('__') && !skip.has(name)) assert.ok(FIELD_SAMPLES[name], `field function "${name}" has no sample`);
  for (const [name, make] of Object.entries(FIELD_SAMPLES)) {
    const { wgsl, glsl } = compileField((f) => ({ color: make(f) }));
    for (const id of declared.wgsl(wgsl)) assert.ok(!WGSL_RESERVED.has(id), `${name}: "${id}" is reserved in WGSL`);
    for (const id of declared.glsl(glsl)) assert.ok(!GLSL_RESERVED.has(id), `${name}: "${id}" is reserved in GLSL`);
  }
});

test('field: a tag name cannot leave its shader comment', () => {
  for (const label of NASTY_TAGS) {
    const plain = compileField((f) => ({ color: f.sin(f.pos).tag('x', 'y.mjs', 1) }));
    const { wgsl, glsl } = compileField((f) => ({ color: f.sin(f.pos).tag(label, label, 1) }));
    for (const [code, was] of [[wgsl, plain.wgsl], [glsl, plain.glsl]]) {
      const lines = code.split(/[\n\r\v\f\u0085\u2028\u2029]/);
      assert.equal(lines.length, was.split('\n').length, `${JSON.stringify(label)} added a line`);
      assert.deepEqual(lines.filter((l) => !l.includes('@tag')), was.split('\n').filter((l) => !l.includes('@tag')));
      assert.doesNotMatch(code, /\\|\0/, 'a trailing backslash continues a GLSL comment onto the next line');
    }
  }
  assert.match(compileField((f) => ({ color: f.sin(f.pos).tag('木材') })).wgsl, /@tag 木材/, 'other alphabets are kept');
});

test('field: colours follow the one rule in core', () => {
  for (const c of ['#369', 'tomato', 'rgb(10 20 30)', 0.5, 0xff8800, [0.1, 0.2, 0.3]]) assert.deepEqual(color(c).value, parseColorLinear(c));
  assert.deepEqual(color(1, 2, 3).value, [1, 2, 3]);
  assert.throws(() => color('tomatoe'), /tomatoe/);
  assert.equal(field.color([field.time, 0, 0]).type, 'vec3');
  const said = warnings(() => defineMaterial(() => ({ color: [255, 128, 0] })));
  assert.match(said.join('\n'), /defineMaterial color.*above 1/);
});

test('field: defineMaterial speaks the core material names and says what it does not use', () => {
  const plain = defineMaterial('plain', ({ fbm, pos }) => ({ color: fbm(pos) }));
  for (const gone of ['baseColor', 'alphaCutout', 'layer', 'ior', 'transmission']) assert.ok(!(gone in plain), `${gone} is not written`);
  assert.equal(materialLayer(plain), 'opaque');

  // Settings used to be dropped, and a fixed layer: 'opaque' overruled transmission.
  const glassy = defineMaterial('glassy', ({ pos }) => ({ color: pos, transmission: 0.9 }), { thickness: 0.2, anisotropy: 0.5, opacity: 0.4 });
  assert.equal(materialLayer(glassy), 'glass');
  assert.equal(glassy.thickness, 0.2);
  assert.equal(glassy.anisotropy, 0.5);
  assert.deepEqual(warnings(() => normalizeMaterial(glassy)), [], 'the result is a valid material');

  assert.throws(() => defineMaterial(({ pos }) => ({ albedo: pos })), /Unknown material channel "albedo"\. Use "color"/);
  assert.throws(() => defineMaterial(({ pos }) => ({ color: pos, rougness: 1 })), /Did you mean "roughness"/);
  assert.throws(() => defineMaterial(() => ({})), /at least one PBR channel/);
  const said = warnings(() => defineMaterial('m', ({ pos }) => ({ color: pos, texture: 'brass' }), { alphaCutout: 0.5, opactiy: 1 })).join('\n');
  assert.match(said, /"alphaCutout".*Use "alphaCutoff"/);
  assert.match(said, /"opactiy".*Did you mean "opacity"/);
  assert.match(said, /"texture".*field functions/);
});

test('field: the sampled channels stay inside what a material accepts', () => {
  const m = defineMaterial('wild', ({ vec3, time }) => ({ color: vec3(4, time.sub(3), 0.5), roughness: time.add(7), emissive: vec3(-1, 2, 0) }));
  assert.deepEqual([m.color, m.roughness, m.emissive], [[1, 0, 0.5], 1, [0, 2, 0]]);
  assert.deepEqual(warnings(() => normalizeMaterial(m)), []);
});
