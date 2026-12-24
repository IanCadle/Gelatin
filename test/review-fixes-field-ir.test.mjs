// Regression tests for the defects D33 to D37 of the review: material hashes, live relief ranges and IR edits.
import test from 'node:test';
import assert from 'node:assert/strict';

import { compileMaterial, defineMaterial } from '../src/field/index.mjs';
import { applyPatch, createIR, evaluateIR, materializeIRToScene, planPatch, registerGenerator, undoPatch, unregisterGenerator } from '../src/ir/index.mjs';
import { createScene, geom, renderSoftware } from '../src/index.mjs';
import { buildCustomFieldPbrWgsl, withLiveUniforms } from '../src/gpu/extra-shaders.mjs';
import { extractFieldUniforms } from '../src/gpu/field-uniforms.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy } from '../src/meshlet/index.mjs';
import { buildMeshletFieldRenderWgsl, compileMeshletFieldEval } from '../src/meshlet/stats.mjs';
import { canvas, install } from './helpers/fake-gpu.mjs';

const bumps = (amp, opts = { relief: 'pom' }) => defineMaterial(({ pos, fbm, uniform }) => ({
  color: [0.5, 0.5, 0.5], height: fbm(pos.mul(4), 2).mul(uniform('amp', 'f32', amp)),
}), { name: 'bumps', ...opts });

// Three octaves added up in a Loop, so the range has to follow the uniform through variables.
const loopBumps = (amp) => defineMaterial((f) => {
  const h = f.Var(f.float(0)), a = f.Var(f.uniform('amp', 'f32', amp));
  f.Loop(3, ({ i }) => {
    h.addAssign(f.noise(f.pos.mul(4).add(f.toFloat(i))).mul(a));
    a.mulAssign(0.5);
  });
  return { color: [0.5, 0.5, 0.5], height: h };
}, { name: 'loop', relief: 'pom' });

/** The shader as it is cached: uniform values come from a buffer, so the declared defaults do not count. */
const cachedShader = ({ fieldGraph }) => withLiveUniforms(fieldGraph.wgsl, extractFieldUniforms(fieldGraph))
  .replace(/const g4uDefaults = .*/, '').replace(/(fn g4_declared_uniforms[^{]*)\{[^}]*\}/, '$1');

test('D33: materials whose shader differs do not share a hash, also when only a uniform default differs', () => {
  const small = bumps(0.2), large = bumps(2);
  assert.notEqual(cachedShader(small), cachedShader(large), 'the relief range is written into the shader');
  assert.notEqual(small.hash, large.hash);
  assert.notEqual(small.fieldGraph.hash, large.fieldGraph.hash);
  assert.notEqual(bumps(0).hash, small.hash);
  const compiled = (amp) => compileMaterial(({ pos, fbm, uniform }) => ({ height: fbm(pos, 2).mul(uniform('amp', 'f32', amp)) }), { relief: 'pom' });
  assert.notEqual(compiled(0.2).hash, compiled(2).hash);

  // Where the default is not part of the shader, one shader still serves both.
  assert.equal(bumps(0.2).hash, small.hash);
  const flat = [bumps(0.2, {}), bumps(2, {})];
  assert.equal(cachedShader(flat[0]), cachedShader(flat[1]));
  assert.equal(flat[0].hash, flat[1].hash);
  const tinted = (tint) => defineMaterial(({ pos, fbm, uniform }) => ({ color: uniform('tint', 'vec3', tint), height: fbm(pos, 2).mul(0.1) }), { relief: 'pom' });
  assert.equal(tinted([1, 0, 0]).hash, tinted([0, 0, 1]).hash);
});

// ---------------------------------------------------------------------------
// D36
// ---------------------------------------------------------------------------
/** Runs the emitted range function with the uniforms of a live edit. It is plain arithmetic in both shader languages, in 32 bits. */
function shaderRange({ glsl, wgsl }, target, uniforms) {
  const body = /\bg4_pom_range\([^)]*\)[^{]*\{([^}]*)\}/.exec(target === 'glsl' ? glsl : wgsl)[1];
  const js = body.replaceAll('vec2<f32>', 'vec2').replace(/\b(?:let|float) (\w+) = ([^;]*);/g, 'const $1 = f32($2);');
  const f32 = Math.fround;
  const math = {
    min: Math.min, max: Math.max, abs: Math.abs, sqrt: Math.sqrt, sign: Math.sign, pow: (x, y) => f32(x ** y), f32, float: f32,
    clamp: (x, a, b) => Math.min(Math.max(x, a), b), step: (edge, x) => (x < f32(edge) ? 0 : 1), mix: (a, b, t) => f32(a + f32(f32(b - a) * t)),
    vec2: (...v) => v, select: (no, yes, when) => (when ? yes : no),
  };
  const u = Object.fromEntries(Object.entries(uniforms).map(([k, v]) => [`u_${k}`, Array.isArray(v) ? { x: f32(v[0]), y: f32(v[1]), z: f32(v[2]) } : f32(v)]));
  return new Function(...Object.keys(math), 'u', js)(...Object.values(math), u);
}

const near = (a, b, label) => a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) <= 1e-6 * Math.max(1, Math.abs(b[i])), `${label}: [${a}] is not [${b}]`));

test('D36: the relief range follows a height uniform that changes at run time, also from a default of 0', () => {
  for (const [name, make, top] of [['graph', bumps, 1], ['loop', loopBumps, 1.75]]) {
    for (const declared of [0, 0.2]) {
      const { fieldGraph } = make(declared);
      assert.equal(fieldGraph.hasPom, true, `${name}: relief is compiled in with a default of ${declared}`);
      assert.deepEqual(fieldGraph.heightRange, declared ? [0, fieldGraph.heightRangeAt()[1]] : [0, 0]);
      for (const amp of [0, 0.2, 3, -1.5]) {
        const want = [Math.min(0, top * amp), Math.max(0, top * amp)];
        near(fieldGraph.heightRangeAt({ amp }), want, `${name} on the processor at ${amp}`);
        for (const target of ['wgsl', 'glsl']) near(shaderRange(fieldGraph, target, { amp }), want, `${name} in ${target} at ${amp}`);
      }
    }
  }
});

test('D36: every operation of the range agrees between the processor and the shader, and holds the real heights', () => {
  const heights = {
    offset: (f, a, b) => f.fbm(f.pos, 2).mul(a).add(b),
    difference: (f, a, b) => f.sub(b, f.noise(f.pos).mul(a)),
    vector: (f) => f.dot(f.vec3(f.noise(f.pos), 1, 0), f.vec3(1, 0, 0)).mul(0).add(f.noise(f.pos).mul(f.uniform('v', 'vec3', [0, 0.1, 0]).y)),
    ratio: (f, a, b) => f.noise(f.pos).mul(a).div(f.noise(f.pos.add(9)).add(b)),
    limits: (f, a, b) => f.clamp(f.noise(f.pos).mul(a), b.neg(), b),
    power: (f, a, b) => f.pow(f.noise(f.pos).mul(a), b),
    root: (f, a, b) => f.sqrt(f.abs(f.noise(f.pos).sub(0.5).mul(a))).add(b),
    blend: (f, a, b) => f.mix(f.min(f.noise(f.pos), a), f.max(b, f.noise(f.pos.mul(3))), f.noise(f.pos.mul(7))),
    unbounded: (f, a) => f.pos.x.mul(a),
  };
  for (const [name, height] of Object.entries(heights)) {
    const { fieldGraph } = defineMaterial((f) => ({
      color: [0.5, 0.5, 0.5], height: height(f, f.uniform('a', 'f32', 0), f.uniform('b', 'f32', 0.5)),
    }), { name, relief: 'pom' });
    assert.equal(fieldGraph.hasPom, true, name);
    for (const [a, b] of [[0, 0.5], [0.3, 0.5], [2, 0.25], [4, 2]]) {
      const uniforms = { a, b, v: [9, a, 9] };
      const [lo, hi] = fieldGraph.heightRangeAt(uniforms);
      for (const target of ['wgsl', 'glsl']) near(shaderRange(fieldGraph, target, uniforms), [lo, hi], `${name} in ${target} at ${a}, ${b}`);
      if (name === 'unbounded') { assert.deepEqual([lo, hi], a ? [0, 1] : [0, 0]); continue; }
      for (let i = 0; i < 60; i++) {
        const h = fieldGraph.heightCpu({ pos: [i * 0.37, i * 0.71, i * 0.13], uniforms });
        assert.ok(h >= lo - 1e-5 && h <= hi + 1e-5, `${name}: height ${h} is inside [${lo}, ${hi}]`);
      }
    }
  }
});

/** The range on the processor and in both shaders, with 0.5 declared and `a` set. */
function liveRanges(height, a) {
  const { fieldGraph } = defineMaterial((f) => ({ color: [0.5, 0.5, 0.5], height: height(f, f.uniform('a', 'f32', 0.5)) }), { relief: 'pom' });
  return { processor: fieldGraph.heightRangeAt({ a }), wgsl: shaderRange(fieldGraph, 'wgsl', { a }), glsl: shaderRange(fieldGraph, 'glsl', { a }) };
}

test('D36: a height without bounds is marched from 0 to 1 in the shader too, not taken for flat', () => {
  for (const [name, height] of Object.entries({
    position: (f, a) => f.pos.x.mul(a), length: (f, a) => f.length(f.pos).mul(a), dot: (f, a) => f.dot(f.pos, f.vec3(1, 2, 3)).mul(a),
    distance: (f, a) => f.distance(f.pos, f.vec3(1, 2, 3)).mul(a), floor: (f, a) => f.floor(f.pos.x).mul(a), exp: (f, a) => f.exp(f.pos.x).mul(a),
  })) {
    for (const a of [0.001, 0.7, -3]) assert.deepEqual(liveRanges(height, a), { processor: [0, 1], wgsl: [0, 1], glsl: [0, 1] }, `${name} at ${a}`);
    for (const range of Object.values(liveRanges(height, 0))) near(range, [0, 0], `${name} at 0`);
  }
});

test('D36: a root or a power of a height without bounds has no bounds either, and a power of 0 is 0', () => {
  const both = (height, a, want, label) => { for (const [where, range] of Object.entries(liveRanges(height, a))) near(range, want, `${label} on ${where} at ${a}`); };
  for (const [name, height] of Object.entries({
    'three roots': (f, a) => f.sqrt(f.sqrt(f.sqrt(f.abs(f.pos.x.mul(a))))), 'a low power': (f, a) => f.pow(f.abs(f.pos.x.mul(a)), 0.15),
    'a power times a uniform': (f, a) => f.pow(f.abs(f.pos.x), 0.5).mul(a), 'a square': (f, a) => f.pow(f.abs(f.pos.x.mul(a)), 2),
  })) {
    for (const a of [0.001, 0.7, 3]) both(height, a, [0, 1], name);
    both(height, 0, [0, 0], name);
  }
  const low = (f, a) => f.pow(f.pow(f.noise(f.pos).mul(a), 0.1), 0.1);
  both(low, 0, [0, 0], 'a power of a power');
  both(low, 0.7, [0, 0.7 ** 0.01], 'a power of a power');
  // A noise reaches 0, where a negative power is infinite; one more than that does not.
  both((f, a) => f.pow(f.noise(f.pos).mul(a), -0.5), 0.7, [0, 1], 'a negative power');
  both((f, a) => f.pow(f.noise(f.pos).mul(a).add(1), -0.5), 3, [0.5, 1], 'a negative power');
});

test('D36: a power of a uniform below 0 has no bounds in the shader either', () => {
  for (const [name, height] of Object.entries({
    factor: (f, a) => f.saturate(f.length(f.fract(f.pos))).mul(f.pow(a, 2)), term: (f, a) => f.noise(f.pos).mul(0.2).add(f.pow(a, 2)),
  })) {
    assert.deepEqual(liveRanges(height, -0.95), { processor: [0, 1], wgsl: [0, 1], glsl: [0, 1] }, name);
    const { processor, wgsl, glsl } = liveRanges(height, 0.6);
    near(processor, name === 'factor' ? [0, 0.36] : [0.36, 0.56], name);
    near(wgsl, processor, `${name} in wgsl`);
    near(glsl, processor, `${name} in glsl`);
  }
});

test('D36: a height without relief stays without it, and one without uniforms keeps a fixed range', () => {
  const relief = (height) => defineMaterial((f) => ({ color: [0.5, 0.5, 0.5], height: height(f) }), { relief: 'pom' }).fieldGraph;
  for (const level of [
    (f) => f.uniform('amp', 'f32', 0.3), (f) => f.clamp(f.uniform('amp', 'f32', 0.3).abs().sub(1), 0, 1), (f) => f.noise(f.pos).mul(0),
  ]) assert.equal(relief(level).hasPom, false, 'a height that is the same everywhere needs no relief');
  const fixed = relief((f) => f.fbm(f.pos, 2).mul(0.08));
  assert.deepEqual([fixed.hasPom, fixed.heightRange, fixed.heightRangeAt({ amp: 5 })], [true, [0, 0.08], [0, 0.08]]);
  assert.doesNotMatch(fixed.wgsl + fixed.glsl, /g4_pom_range/);
});

test('D36: a relief raised at run time draws the same picture as one declared that high', () => {
  const draw = (declared, uniforms = null) => {
    const material = defineMaterial(({ pos, uniform }) => ({
      color: [0.6, 0.5, 0.3], roughness: 0.7, height: pos.x.mul(9).sin().mul(pos.z.mul(9).sin()).mul(uniform('amp', 'f32', declared)),
    }), { relief: 'pom', heightUnits: 'metres' });
    const scene = createScene({});
    scene.add('floor', geom.plane(4, 4, 1, 1), uniforms ? { ...material, uniforms } : material);
    return renderSoftware(scene, { eye: [0, 1.1, 2.4], target: [0, 0, 0], fovDeg: 45 }, { width: 64, height: 48 }).rgba;
  };
  const high = draw(0.15);
  assert.notDeepEqual(draw(0), high, 'the height shows');
  assert.deepEqual(draw(0, { amp: 0.15 }), high, 'raised from 0');
  assert.deepEqual(draw(0.02, { amp: 0.15 }), high, 'raised from 0.02');
});

test('D36: the WebGPU surface shader marches the live range, and the fixed one when no uniform moves it', () => {
  const live = buildCustomFieldPbrWgsl(withLiveUniforms(bumps(0).fieldGraph.wgsl, extractFieldUniforms(bumps(0).fieldGraph)), 'mesh');
  const at = live.indexOf('g4_pom_range(g4u)');
  assert.ok(at > 0 && at < live.indexOf('let pSpan='), 'the live range is read before the march');
  assert.ok(live.lastIndexOf('var g4u:', at) > 0, 'after the live uniforms are');
  const fixed = defineMaterial(({ pos, fbm }) => ({ color: [0.5, 0.5, 0.5], height: fbm(pos, 2).mul(0.08) }), { relief: 'pom' }).fieldGraph;
  assert.doesNotMatch(buildCustomFieldPbrWgsl(fixed.wgsl, 'mesh'), /g4_pom_range/);
});

// ---------------------------------------------------------------------------
// D34
// ---------------------------------------------------------------------------
test('D34: a custom generator that reads its entry gets its own result, one that does not still shares it', () => {
  const builds = { byId: 0, plain: 0 };
  registerGenerator('reviewById', {
    build: (_, { entry }) => {
      builds.byId++;
      return { objects: [{ mesh: geom.bevelBox(1, 1, 1, 0), material: { color: entry.id === 'A' ? '#ff0000' : '#0000ff' } }] };
    },
  });
  registerGenerator('reviewPlain', { build: ({ size }) => { builds.plain++; return geom.bevelBox(size, size, size, 0); } });
  try {
    const ir = createIR({
      base: {
        A: { generator: 'reviewById' }, B: { generator: 'reviewById', pos: [5, 0, 0] },
        C: { generator: 'reviewPlain', params: { size: 1 }, pos: [10, 0, 0] }, D: { generator: 'reviewPlain', params: { size: 1 }, pos: [15, 0, 0] },
      },
    });
    const colors = Object.fromEntries(materializeIRToScene(ir).objects.map((o) => [o.id, String(o.material.color)]));
    assert.notEqual(colors.A, colors.B, 'B is drawn in its own colour');
    assert.deepEqual(builds, { byId: 2, plain: 1 });

    // The same document again comes from the cache.
    evaluateIR(ir);
    assert.deepEqual(builds, { byId: 2, plain: 1 });

    // A plan names the objects whose mesh is built again. The id stays when an object moves.
    const plan = planPatch(ir, { ops: [{ op: 'set_param', target: 'B', pos: [6, 0, 0] }, { op: 'set_param', target: 'D', pos: [16, 0, 0] }] });
    assert.deepEqual(plan.geometryRebuilt, []);
  } finally {
    unregisterGenerator('reviewById');
    unregisterGenerator('reviewPlain');
  }
});

/** Registers a generator for the length of `run`, which gets the number of builds so far. */
function withGenerator(name, build, run) {
  let builds = 0;
  registerGenerator(name, { build: (params, context) => { builds++; return build(params, context); } });
  try { run(() => builds); } finally { unregisterGenerator(name); }
}
const cube = (color = '#ff0000') => ({ objects: [{ mesh: geom.bevelBox(1, 1, 1, 0), material: { color } }] });
const colorOf = (ir, id) => String(materializeIRToScene(ir).objects.find((o) => o.id === id).material.color);
const change = (ir, op) => { const done = applyPatch(ir, op); assert.equal(done.ok, true, JSON.stringify(done.conflicts)); return done; };

test('D34: an entry builds its mesh again only when a field changes that its generator reads', () => {
  withGenerator('reviewUnused', (_, { entry }) => { void entry; return geom.bevelBox(1, 1, 1, 0); }, (builds) => {
    evaluateIR(createIR({ base: Object.fromEntries(Array.from({ length: 50 }, (_, i) => [`n${i}`, { generator: 'reviewUnused', pos: [i * 2, 0, 0] }])) }));
    assert.equal(builds(), 1, 'an entry that is taken but not read makes no difference');
  });
  withGenerator('reviewName', (_, { entry }) => cube(entry.material?.name === 'blue' ? '#0000ff' : '#ff0000'), (builds) => {
    let ir = createIR({ base: { A: { generator: 'reviewName' } } });
    const red = colorOf(ir, 'A');
    for (let i = 1; i <= 40; i++) {
      const moved = change(ir, { op: 'set_param', target: 'A', pos: [i, 0, 0] });
      assert.deepEqual(moved.plan.geometryRebuilt, []);
      ir = moved.ir;
    }
    evaluateIR(ir);
    assert.ok(builds() <= 2, `${builds()} builds while the object only moved`);
    const blue = change(ir, { op: 'set_material', target: 'A', material: { name: 'blue' } });
    assert.deepEqual(blue.plan.geometryRebuilt, ['A']);
    assert.notEqual(colorOf(blue.ir, 'A'), red);
  });
  withGenerator('reviewPlace', (_, { entry }) => geom.bevelBox(1, 1 + entry.pos[0], 1, 0), () => {
    const ir = createIR({ base: { A: { generator: 'reviewPlace', pos: [0, 0, 0] } } });
    evaluateIR(ir);
    assert.deepEqual(change(ir, { op: 'set_param', target: 'A', pos: [2, 0, 0] }).plan.geometryRebuilt, ['A'], 'its height comes from the position');
  });
});

test('D34: a generator that takes the whole entry apart sees a field that is added later', () => {
  for (const [name, take] of Object.entries({
    spread: (e) => ({ ...e }), structuredClone: (e) => structuredClone(e), JSON: (e) => JSON.parse(JSON.stringify(e)),
    entries: (e) => Object.fromEntries(Object.entries(e)), in: (e) => ('material' in e ? e : {}),
  })) {
    withGenerator('reviewWhole', (_, { entry }) => cube(take(entry).material?.name === 'blue' ? '#0000ff' : '#ff0000'), () => {
      const ir = createIR({ base: { A: { generator: 'reviewWhole' } } }), red = colorOf(ir, 'A');
      const blue = change(ir, { op: 'set_material', target: 'A', material: { name: 'blue' } });
      assert.notEqual(colorOf(blue.ir, 'A'), red, name);
      assert.equal(colorOf(undoPatch(blue.ir, blue.inversePatch).ir, 'A'), red, name);
    });
  }
});

test('D34: a generator can ask whether the entry has a field, and only what it asks for counts', () => {
  const asked = [];
  withGenerator('reviewAsk', (_, { entry }) => {
    asked.push(['pos', 'rot', 'quat', 'scale'].map((key) => key in entry || Object.hasOwn(entry, key)));
    return geom.bevelBox(1, 1, 'scale' in entry ? entry.scale[0] : 1, 0);
  }, () => {
    const ir = createIR({ base: { A: { generator: 'reviewAsk', pos: [0, 0, 0] } } });
    evaluateIR(ir);
    assert.deepEqual(asked[0], [true, false, false, false]);
    const saves = [{ id: 'save1', anchorId: 'A' }];
    const { plan } = change(ir, { op: 'set_material', target: 'A', material: { color: '#ff0000' } });
    assert.deepEqual(plan.geometryRebuilt, [], 'a colour is no new shape');
    assert.deepEqual(planPatch(ir, { op: 'set_material', target: 'A', material: { color: '#ff0000' } }, { saves }).savesAffected, []);
    assert.deepEqual(change(ir, { op: 'set_param', target: 'A', scale: [2, 2, 2] }).plan.geometryRebuilt, ['A'], 'it asked for the scale');
  });
});

test('D34: an entry that a generator keeps in its result is a plain object that no longer counts as read', () => {
  withGenerator('reviewKeep', (_, { entry }) => {
    const part = cube();
    part.objects[0].material.userData = { source: entry };
    return part;
  }, (builds) => {
    let ir = createIR({ base: { A: { generator: 'reviewKeep', pos: [0, 0, 0] } } });
    const { material } = materializeIRToScene(ir).objects[0];
    assert.deepEqual(structuredClone(material).userData.source, ir.base.A);
    assert.deepEqual(JSON.parse(JSON.stringify(material)).userData.source, ir.base.A);
    for (let i = 1; i <= 5; i++) {
      const moved = change(ir, { op: 'set_param', target: 'A', pos: [i, 0, 0] });
      assert.deepEqual(moved.plan.geometryRebuilt, []);
      ir = moved.ir;
    }
    assert.equal(builds(), 1);
  });
  withGenerator('reviewTry', (_, { entry }) => {
    let copy = null;
    try { copy = structuredClone(entry); } catch { /* the colour below says so */ }
    return cube(!copy ? '#00ff00' : copy.id === 'A' ? '#ff0000' : '#0000ff');
  }, () => {
    const ir = createIR({ base: { A: { generator: 'reviewTry' }, B: { generator: 'reviewTry', pos: [5, 0, 0] } } });
    assert.deepEqual([colorOf(ir, 'A'), colorOf(ir, 'B')], ['#ff0000', '#0000ff']);
  });
});

test('D34: a generator may put an entry of its own in the context, as before', () => {
  withGenerator('reviewAssign', ({ size = 1 }, context) => {
    context.entry = { ...context.entry, id: 'own' };
    return geom.bevelBox(size, size, size, 0);
  }, () => {
    const { conflicts, resolvedNodes } = evaluateIR(createIR({ base: { A: { generator: 'reviewAssign' } } }));
    assert.deepEqual(conflicts, []);
    assert.equal(resolvedNodes.A.id, 'A');
  });
});

// ---------------------------------------------------------------------------
// D35
// ---------------------------------------------------------------------------
const threeRules = () => createIR({
  base: Object.fromEntries(['A', 'B', 'C'].map((id, i) => [id, { generator: 'box', params: { size: [1, 1, 1] }, pos: [i * 4, 0.5, 0] }])),
  layout: { constraints: [{ id: 'c1', kind: 'ground', subject: 'A' }, { id: 'c2', kind: 'ground', subject: 'B' }, { id: 'c3', kind: 'align', subject: 'A', target: 'C', axes: ['z'] }] },
});
const ruleIds = (ir) => ir.layout.constraints.map((c) => c.id);

test('D35: constraintId alone picks the constraint, and what is given next to it has to agree', () => {
  const ir = threeRules();
  const remove = (ref) => applyPatch(ir, { op: 'remove_constraint', ...ref });
  assert.throws(() => remove({ constraintId: 'nope', subject: 'A' }), /no constraint matches/);
  assert.throws(() => remove({ constraintId: 'nope' }), /no constraint matches/);
  assert.throws(() => remove({ constraintId: 'c2', subject: 'A' }), /no constraint matches/);
  assert.throws(() => remove({ constraintId: 'c3', subject: 'A', kind: 'ground' }), /no constraint matches/);
  assert.throws(() => remove({ index: 1, constraintId: 'c1' }), /no constraint matches/);
  assert.throws(() => remove({ index: 9 }), /no constraint matches/);
  assert.throws(() => remove({ kind: 'ground' }), /no constraint matches|needs/);
  assert.throws(() => remove({}), /no constraint matches|needs/);

  // c3 has the subject of c1, which stands before it.
  assert.deepEqual(ruleIds(remove({ constraintId: 'c3', subject: 'A' }).ir), ['c1', 'c2']);
  assert.deepEqual(ruleIds(remove({ constraintId: 'c3' }).ir), ['c1', 'c2']);
  assert.deepEqual(ruleIds(remove({ index: 1, subject: 'B' }).ir), ['c1', 'c3']);
  assert.deepEqual(ruleIds(remove({ subject: 'A' }).ir), ['c2', 'c3']);
  assert.deepEqual(ruleIds(remove({ subject: 'A', kind: 'align' }).ir), ['c1', 'c2']);

  const updated = applyPatch(ir, { op: 'update_constraint', constraintId: 'c3', subject: 'A', changes: { axes: ['x', 'z'] } });
  assert.deepEqual(updated.plan.candidateIR.layout.constraints[2].axes, ['x', 'z']);
  assert.deepEqual(updated.plan.candidateIR.layout.constraints[0], ir.layout.constraints[0], 'c1 is untouched');

  const removed = remove({ constraintId: 'c3', subject: 'A' });
  assert.deepEqual(undoPatch(removed.ir, removed.inversePatch).ir, ir);
});

test('D35: a null next to the constraint that is meant says nothing, like a key that is left out', () => {
  const ir = threeRules();
  const left = (ref) => ruleIds(applyPatch(ir, { op: 'remove_constraint', ...ref }).ir);
  assert.deepEqual(left({ constraintId: 'c3', index: null, subject: null, kind: null }), ['c1', 'c2']);
  assert.deepEqual(left({ index: 1, constraintId: null, subject: null }), ['c1', 'c3']);
  assert.deepEqual(left({ subject: 'A', kind: null, constraintId: null }), ['c2', 'c3']);
  assert.throws(() => left({ index: null, constraintId: null, subject: null }), /needs an "index"/);
});

// ---------------------------------------------------------------------------
// D37
// ---------------------------------------------------------------------------
test('D37: set_pin with a position turns a socket pin into a world pin, and with a socket the other way round', () => {
  const box = (pos) => ({ generator: 'box', params: { size: [1, 1, 1] }, pos });
  const ir = createIR({
    base: { house: { ...box([0, 0.5, 0]), sockets: { top: { pos: [0, 0.5, 0], normal: [0, 1, 0] } } }, lamp: box([0, 1.5, 0]) },
    pins: { p: { target: 'lamp', socket: 'house.top', clearanceRadius: 0.1 } },
  });
  assert.equal(ir.pins.p.space, 'socket');
  const set = (doc, fields) => applyPatch(doc, { op: 'set_pin', pinId: 'p', ...fields });

  const world = set(ir, { worldPos: [1, 2.5, 3] });
  assert.equal(world.ok, true, JSON.stringify(world.conflicts));
  assert.deepEqual(world.ir.pins.p, { id: 'p', target: 'lamp', space: 'world', worldPos: [1, 2.5, 3], clearanceRadius: 0.1 });
  assert.deepEqual(evaluateIR(world.ir).resolvedNodes.lamp.pos, [1, 2.5, 3], 'the lamp is held at the position');
  assert.deepEqual(undoPatch(world.ir, world.inversePatch).ir, ir);

  const back = set(world.ir, { socket: 'house.top' });
  assert.equal(back.ok, true, JSON.stringify(back.conflicts));
  assert.deepEqual(back.ir.pins.p, ir.pins.p);

  // What is not about the place leaves it alone.
  assert.deepEqual(set(ir, { clearanceRadius: 0.2 }).ir.pins.p, { ...ir.pins.p, clearanceRadius: 0.2 });
  assert.deepEqual(set(world.ir, { clearanceRadius: 0.2 }).ir.pins.p, { ...world.ir.pins.p, clearanceRadius: 0.2 });

  for (const both of [
    { worldPos: [1, 2, 3], socket: 'house.top' }, { space: 'socket', worldPos: [1, 2, 3] }, { space: 'world', socket: 'house.top' },
  ]) assert.throws(() => set(ir, both), /set_pin.*(worldPos|socket)/, JSON.stringify(both));

  // A null says nothing, like a key that is left out.
  for (const nulls of [{ worldPos: [1, 2.5, 3], socket: null }, { worldPos: [1, 2.5, 3], space: null }]) assert.deepEqual(set(ir, nulls).ir.pins.p, world.ir.pins.p, JSON.stringify(nulls));
  for (const nulls of [{ socket: 'house.top', worldPos: null }, { socket: 'house.top', space: null }]) assert.deepEqual(set(world.ir, nulls).ir.pins.p, ir.pins.p, JSON.stringify(nulls));
  assert.deepEqual(set(world.ir, { clearanceRadius: 0.2, space: null, socket: null, worldPos: null }).ir.pins.p, { ...world.ir.pins.p, clearanceRadius: 0.2 });
});

// ---------------------------------------------------------------------------
// Older defects
// ---------------------------------------------------------------------------
test('Extra: a pin that is loaded with a socket and a position says which one is left out', (t) => {
  const warnings = [];
  t.mock.method(console, 'warn', (...text) => warnings.push(text.join(' ')));
  const box = (pos) => ({ generator: 'box', params: { size: [1, 1, 1] }, pos });
  const load = (pins) => createIR({ base: { house: { ...box([0, 0.5, 0]), sockets: { top: { pos: [0, 0.5, 0], normal: [0, 1, 0] } } }, lamp: box([0, 1.5, 0]) }, pins });
  const place = { target: 'lamp', socket: 'house.top', worldPos: [1, 2, 3] };
  const ir = load({ reviewOnSocket: place, reviewInWorld: { ...place, space: 'world' } });
  assert.deepEqual([ir.pins.reviewOnSocket.socket, ir.pins.reviewOnSocket.worldPos], ['house.top', undefined]);
  assert.deepEqual([ir.pins.reviewInWorld.socket, ir.pins.reviewInWorld.worldPos], [undefined, [1, 2, 3]]);
  assert.equal(warnings.length, 2, warnings.join('\n'));
  assert.match(warnings[0], /"reviewOnSocket".*"worldPos" is left out/);
  assert.match(warnings[1], /"reviewInWorld".*"socket" is left out/);

  // A pin with one place, and a patch that moves a pin from one to the other, lose nothing.
  const one = load({ reviewOne: { target: 'lamp', socket: 'house.top', worldPos: null } });
  const moved = applyPatch(one, { op: 'set_pin', pinId: 'reviewOne', worldPos: [1, 2.5, 3] });
  undoPatch(moved.ir, moved.inversePatch);
  assert.equal(warnings.length, 2, warnings.join('\n'));
});

test('Extra: meshlets of a defineMaterial() material start from the uniform values it has, not from the declared ones', () => {
  const material = defineMaterial((f) => ({
    color: f.uniform('tint', 'vec3', [1, 0, 0]), roughness: f.uniform('rough', 'f32', 0.5), height: f.noise(f.pos).mul(f.uniform('amp', 'f32', 0.1)),
  }), { relief: 'pom' });
  const shader = (uniforms) => buildMeshletFieldRenderWgsl(material.fieldGraph.wgsl, '', '', '', { ...material, uniforms });
  const set = shader({ tint: [0, 1, 0.25], rough: 0.5, amp: 0.75 });
  assert.match(set, /g4u\.u_tint=vec3<f32>\(0f,1f,0\.25f\);/);
  assert.match(set, /g4u\.u_amp=f32\(0\.75f\);/);
  assert.doesNotMatch(set, /g4u\.u_rough=/, 'it has the declared value');
  assert.match(set, /u_amp=[^;]*;let pRg=g4_pom_range\(g4u\);let G4_POM_MIN=pRg\.x;let G4_POM_MAX=pRg\.y;/, 'the relief is marched as deep as that');
  assert.equal(shader(material.uniforms), shader(undefined), 'with the declared values the shader is the same');
  assert.doesNotMatch(shader(undefined), /g4u\.u_\w+=[^=]/);

  // The material alone is enough, as it is where both kinds of meshlet pass get their shading code.
  assert.match(compileMeshletFieldEval({ ...material, uniforms: { amp: 2 } }).body, /g4u\.u_amp=f32\(2f\);/);
  const flag = defineMaterial((f) => { const h = f.Var(f.noise(f.pos)); f.If(f.uniform('on', 'bool', true), () => { h.mulAssign(0.5); }); return { color: [0.5, 0.5, 0.5], height: h }; });
  assert.match(compileMeshletFieldEval({ ...flag, uniforms: { on: false } }).body, /g4u\.u_on=\w+\(0f\);/);
});

test('Extra: a meshlet uniform that is too large for 32 bits is written as the largest number there is', () => {
  const material = defineMaterial((f) => ({ color: f.uniform('tint', 'vec3', [1, 0, 0]), roughness: f.pos.length().div(f.uniform('far', 'f32', 10)) }));
  const { body } = compileMeshletFieldEval({ ...material, uniforms: { far: Number.MAX_VALUE, tint: [-1e39, 0, 1] } });
  assert.match(body, /g4u\.u_far=f32\(3\.4028234663852886e\+38f\);/);
  assert.match(body, /g4u\.u_tint=vec3<f32>\(-3\.4028234663852886e\+38f,0f,1f\);/);
  assert.doesNotMatch(body, /Infinity|NaN/);
});

/** Meshlets on a fake device that wear `materials`, an object with each. `about()` has the warnings about uniforms that are not drawn. */
async function meshletsWith(t, id, materials) {
  const warnings = [];
  t.mock.method(console, 'warn', (...text) => warnings.push(text.join(' ')));
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false, ssao: false, ssr: false, taa: false });
  await r.init(canvas(128, 96));
  const scene = createScene({});
  materials.forEach((m, i) => scene.add(`ball${i}`, geom.sphere(1, 12, 8), m));
  await r.setScene(scene);
  const asset = buildMeshletHierarchy(geom.sphere(1, 20, 14), { forceJs: true });
  const instances = materials.map((_, i) => ({ pos: [i, 0, 0], materialIndex: i }));
  const rt = attachMeshletRuntime(r, { id, assets: [asset], instances, materials: null, visBuffer: false });
  t.after(() => { rt.dispose(); r.dispose(); });
  // Two frames in a row, as an export draws them, and again after what they have queued
  const frames = async () => {
    for (let i = 0; i < 2; i++) {
      for (let k = 0; k < 2; k++) r.render({ eye: [0, 3, 6 + k], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });
      await new Promise((done) => setTimeout(done, 10));
    }
  };
  await new Promise((done) => setTimeout(done, 20));
  await frames();
  return { r, frames, about: () => warnings.filter((w) => w.includes(id) && w.includes('uniform values')) };
}
const tinted = (id, uniforms) => ({ ...defineMaterial(({ uniform }) => ({ color: uniform('tint', 'vec3', [1, 0, 0]), roughness: uniform('rough', 'f32', 0.5) }), { id }), uniforms });

test('Extra: a uniform set after its meshlets were attached warns once that they do not show it', async (t) => {
  for (const [id, uniforms] of [['reviewTint', { tint: [0, 1, 0] }], ['reviewBare', undefined]]) {
    const { r, frames, about } = await meshletsWith(t, id, [tinted('paint', uniforms)]);
    assert.deepEqual(about(), [], 'nothing was set later');
    assert.equal(r.setUniform('ball0', 'tint', [0, 0, 1]), true);
    await frames();
    assert.equal(about().length, 1, id);
  }
});

test('Extra: meshlets that show the uniform values of their materials do not warn about them', async (t) => {
  const same = await meshletsWith(t, 'reviewSame', [
    tinted('all', { tint: [1, 0, 0], rough: 0.5 }), tinted('one', { tint: [1, 0, 0] }), tinted('none', undefined),
    tinted('array', { rough: 0.5, tint: new Float32Array([1, 0, 0]) }),
  ]);
  same.r.setUniform('ball0', 'tint', new Float32Array([1, 0, 0]));
  await same.frames();
  assert.deepEqual(same.about(), [], 'the same values, written in another way');

  const { r, frames, about } = await meshletsWith(t, 'reviewSwap', [tinted('paint', { tint: [0, 1, 0] })]);
  r.updateMaterial('ball0', { doubleSided: true, uniforms: { tint: [0, 0, 1] } });
  await frames();
  r.updateMaterial('ball0', defineMaterial(({ uniform }) => ({ color: uniform('tint', 'vec3', [0, 1, 1]), roughness: 0.25 })));
  await frames();
  assert.deepEqual(about(), [], 'a change that builds the shader again takes the new values with it');
  r.setUniform('ball0', 'tint', [1, 1, 0]);
  await frames();
  assert.equal(about().length, 1, 'the next one that does not is still said');
});
