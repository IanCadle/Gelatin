// The gelatin.ir.v1 pipeline: reading, planning, checking and building must agree with each other.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { createPRNG } from '../src/core/index.mjs';
import { CANONICAL_GENERATORS, GENERATOR_LIMITS, buildEntryMesh, resolveGeneratorName } from '../src/ir/generators.mjs';
import {
  applyPatch, createIR, evaluateIR, hashIR, IR_PATCH_OPS, isIRDocument, materializeIRToScene, planPatch, undoPatch,
} from '../src/ir/index.mjs';
import { lintScene } from '../src/agent/index.mjs';

const near = (a, b, message, eps = 1e-4) => {
  assert.equal(a.length, b.length, message);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= eps, `${message}: [${[...a]}] is not [${[...b]}]`));
};
const box = (width, height, length, more = {}) => ({ generator: 'bevelBox', params: { width, height, length, bevel: 0 }, ...more });
const check = (ir) => lintScene(ir, { checkFraming: false });
const errorsOf = (ir) => check(ir).diagnostics.filter((d) => d.severity === 'error');
const codes = (list) => list.map((c) => c.code);
const objectIn = (scene, id) => scene.objects.find((o) => o.id === id);

/** Every step of the pipeline must reach the same size. Returns the plan. */
function sameEverywhere(ir, patch, id, size) {
  const plan = planPatch(ir, patch);
  assert.equal(plan.ok, true, JSON.stringify(plan.conflicts));
  const planned = plan.resolvedScene.resolvedNodes[id];
  const drawn = objectIn(materializeIRToScene(plan.candidateIR), id);
  near(planned.worldBounds.size, drawn.worldBounds.size, `planned and drawn size of ${id}`);
  near(planned.size, drawn.mesh.bounds.size, `solved size and mesh of ${id}`);
  if (size) near(drawn.worldBounds.size, size, `size of ${id}`, 1e-3);
  assert.deepEqual(errorsOf(plan.candidateIR), []);
  return plan;
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------
const circle = (n, r, y) => Array.from({ length: n }, (_, i) => [r * Math.cos((i / n) * 2 * Math.PI), y, r * Math.sin((i / n) * 2 * Math.PI)]);
const SQUARE = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
const SAMPLES = {
  bevelBox: [{ width: 2, height: 0.5, length: 3 }, [2, 0.5, 3]],
  sphere: [{ radius: 0.75 }, [1.5, 1.5, 1.5]],
  cylinder: [{ radius: 0.5, height: 2, segs: 32 }, [1, 2, 1]],
  torus: [{ majorR: 1, minorR: 0.25 }, null],
  plane: [{ width: 4, depth: 6 }, [4, 0, 6]],
  panel: [{ width: 3, height: 2, thickness: 0.2 }, [3, 2, 0.2]],
  lathe: [{ profile2D: [[0.5, 0], [0.8, 0.5], [0.5, 1]], segs: 32 }, [1.6, 1, 1.6]],
  extrude2D: [{ points2D: SQUARE, depth: 0.5, bevelSize: 0 }, [2, 2, 0.5]],
  loftSpline: [{ rings3D: [circle(16, 1, 0), circle(16, 0.5, 2)], creaseAngleDeg: 40 }, [2, 2, 2]],
  tubeSpline: [{ pathPoints3D: [[0, 0, 0], [0, 1, 0], [0, 2, 0.5]], radius: 0.1, smooth: true, subdivisions: 3, miterLimit: 2 }, null],
  sweep: [{ profile2D: [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]], pathPoints3D: [[0, 0, 0], [0, 1, 0], [1, 1, 0]] }, null],
  convexHull3D: [{ points: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]] }, [1, 1, 1]],
  involuteGear: [{ teeth: 12, module: 0.1 }, null],
  sdfMesh: [{ primitives: [{ prim: 'sphere', params: [0.5] }], bounds: { min: [-1, -1, -1], max: [1, 1, 1] }, resolution: 20 }, null],
  terrainMesh: [{ side: 9 }, null],
  text3D: [{ text: 'Go' }, null],
  raw: [{ positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2] }, [1, 1, 0]],
};

test('every generator has the same size when planned, built and checked', () => {
  assert.deepEqual(Object.keys(SAMPLES).sort(), [...CANONICAL_GENERATORS].sort(), 'add a sample for each generator');
  for (const [generator, [params, size]] of Object.entries(SAMPLES)) {
    const node = { generator, params, pos: [0, 1, 0], floatingAllowed: true };
    sameEverywhere(createIR({}), { op: 'add_base', target: generator, node }, generator, size);
  }
});

test('options of the geometry functions are accepted, misspelled ones are not', () => {
  const build = (generator, params) => materializeIRToScene({ base: { a: { generator, params } } }).objects[0].mesh;
  const path = [[0, 0, 0], [0, 1, 0], [1, 1, 0]];
  const plain = build('tubeSpline', { pathPoints3D: path, radius: 0.1 });
  const smooth = build('tubeSpline', { pathPoints3D: path, radius: 0.1, smooth: true, subdivisions: 8 });
  assert.ok(smooth.positions.length > plain.positions.length, 'smooth and subdivisions reach tubeSpline');
  build('tubeSpline', { pathPoints3D: path, radius: 0.1, miterLimit: 1.5 });
  build('loftSpline', { rings3D: [circle(8, 1, 0), circle(8, 1, 1)], creaseAngleDeg: 10 });
  build('extrude2D', { points2D: SQUARE, depth: 1, computeDerivatives: false });

  for (const [generator, params, name] of [
    ['tubeSpline', { pathPoints3D: path, radius: 0.1, smoooth: true }, 'smooth'],
    ['bevelBox', { width: 1, heigth: 1 }, 'height'],
    ['sphere', { raduis: 1 }, 'radius'],
  ]) {
    assert.throws(() => build(generator, params), (err) => err.message.includes('"a"') && err.message.includes(name), `${generator} names ${name}`);
    assert.equal(errorsOf({ base: { a: { generator, params } } }).length, 1);
  }
  assert.throws(() => build('bevelBoks', {}), /IR_UNKNOWN_GENERATOR.*did you mean "bevelBox"/i);
  assert.throws(() => build('sphere', { radius: 1, widthSegs: GENERATOR_LIMITS.maxSegments + 1 }), /BUDGET_PARAM_EXCEEDED.*widthSegs/);
});

test('aliases and compound sizes are read into one value, and contradictions are refused', () => {
  const ir = createIR({ base: { a: { generator: 'box', params: { size: [2, 1, 4], bevel: 0 } }, b: box(2, 1, 4) } });
  assert.deepEqual(ir.base.a.params, ir.base.b.params);
  const width = (key) => hashIR({ base: { a: { generator: 'bevelBox', params: { [key]: 2 } } } });
  assert.equal(width('w'), width('width'));
  assert.throws(() => createIR({ base: { a: { generator: 'bevelBox', params: { w: 2, width: 3 } } } }), /set the same value/);
  assert.throws(() => createIR({ base: { a: { generator: 'sphere', size: [1, 1, 1] } } }), /"size" has no effect on sphere/);
});

// ---------------------------------------------------------------------------
// SDF documents
// ---------------------------------------------------------------------------
const sdfSize = (primitives) => materializeIRToScene({
  base: { s: { generator: 'sdfMesh', params: { primitives, bounds: { min: [-2, -2, -2], max: [2, 2, 2] }, resolution: 40 } } },
}).objects[0].mesh.bounds.size;

test('sdf primitives can be turned, and an unknown combine is refused', () => {
  const beam = { prim: 'box', params: [1.5, 0.3, 0.3] };
  const [x0, y0] = sdfSize([beam]);
  const [x1, y1] = sdfSize([{ ...beam, rot: [0, 0, Math.PI / 2] }]);
  assert.ok(x0 > 2.5 && y0 < 1, `beam is ${x0} x ${y0}`);
  assert.ok(x1 < 1 && y1 > 2.5, `turned beam is ${x1} x ${y1}`);

  const parts = (combine) => [{ prim: 'sphere', params: [1] }, { prim: 'sphere', params: [1], pos: [0.8, 0, 0], combine, ...(combine.startsWith('smooth') ? { smoothK: 0.01 } : {}) }];
  const widths = ['union', 'intersect', 'smoothIntersect'].map((combine) => sdfSize(parts(combine))[0]);
  assert.ok(widths[0] > 2.6 && widths[1] < 1.4 && widths[2] < 1.5, `widths: ${widths}`);
  assert.throws(() => sdfSize(parts('subtrct')), /subtrct/);
  assert.throws(() => sdfSize([{ prim: 'spere' }]), /spere.*did you mean "sphere"/i);
  assert.ok(sdfSize([{ prim: 'capsule' }])[1] > 1, 'every shape of the geometry module works');
});

// ---------------------------------------------------------------------------
// Planning with real sizes
// ---------------------------------------------------------------------------
const room = () => createIR({
  base: {
    floor: box(8, 0.2, 8, { pos: [0, -0.1, 0], isGround: true }),
    wall: box(0.3, 3, 8, { pos: [3, 1.5, 0] }),
    chair: { generator: 'extrude2D', params: { points2D: [[-0.3, 0], [0.3, 0], [0.3, 0.9], [-0.3, 0.9]], depth: 0.6, bevelSize: 0 } },
  },
});

test('a chair cannot be moved into a wall, however the patch is written', () => {
  const ir = room();
  assert.deepEqual(errorsOf(ir), []);
  const pos = [2.9, 0, 0];
  for (const op of [
    { op: 'set_param', target: 'chair', pos },
    { op: 'set_param', target: 'chair', params: { pos } },
  ]) {
    const result = applyPatch(ir, op);
    assert.equal(result.ok, false);
    assert.deepEqual(codes(result.conflicts), ['OBB_OVERLAP']);
    assert.equal(result.ir, ir, 'a refused patch returns the document it was given');
  }
  assert.equal(planPatch(ir, { op: 'set_param', target: 'chair', pos: [2.5, 0, 0] }).ok, true, 'next to the wall is fine');
});

test('shapes that only overlap by their boxes do not conflict', () => {
  const ir = createIR({
    base: {
      ring: { generator: 'torus', params: { majorR: 1, minorR: 0.1 }, pos: [0, 1, 0] },
      post: { generator: 'cylinder', params: { radius: 0.2, height: 2 }, pos: [5, 1, 0] },
    },
  });
  const plan = planPatch(ir, { op: 'set_param', target: 'post', pos: [0, 1, 0] });
  assert.deepEqual([plan.ok, plan.conflicts], [true, []]);
});

test('a patch is not blocked by old errors, but by errors it makes worse', () => {
  const ir = createIR({ base: { a: box(1, 1, 1), b: box(1, 1, 1, { pos: [0.8, 0, 0] }), c: box(1, 1, 1, { pos: [5, 0, 0] }) } });
  const other = planPatch(ir, { op: 'set_param', target: 'c', pos: [6, 0, 0] });
  assert.equal(other.ok, true);
  assert.equal(other.conflicts[0].preExisting, true);
  const deeper = planPatch(ir, { op: 'set_param', target: 'b', pos: [0.4, 0, 0] });
  assert.equal(deeper.ok, false);
  assert.equal(deeper.conflicts[0].worsened, true);
});

// ---------------------------------------------------------------------------
// Spans are drawn at the solved size
// ---------------------------------------------------------------------------
const ENDS = { from: [-5, 1, 0], to: [5, 1, 0] };
const bridge = (deck, span = {}) => ({ base: { deck }, layout: { constraints: [{ kind: 'span', subject: 'deck', ...ENDS, ...span }] } });

test('a spanning deck is planned, checked and drawn at the size the solver gives it', () => {
  const doc = createIR(bridge({ generator: 'bevelBox', params: { bevel: 0 } }, { width: 3, deckThickness: 0.4 }));
  const { resolvedNodes: { deck }, conflicts } = evaluateIR(doc);
  assert.deepEqual(conflicts, []);
  near(deck.size, [3, 0.4, 10], 'solved size');
  const { mesh, worldBounds } = objectIn(materializeIRToScene(doc), 'deck');
  near(mesh.bounds.size, [3, 0.4, 10], 'mesh size');
  near(worldBounds.size, [10, 0.4, 3], 'drawn size'); // it runs along x
  const along = Array.from(mesh.positions).filter((_, i) => i % 3 === 2);
  near([Math.min(...along), Math.max(...along)], [-5, 5], 'the vertices themselves reach both ends');
  assert.deepEqual(errorsOf(doc), []);

  sameEverywhere(doc, { op: 'set_param', target: 'deck', params: { width: 5 } }, 'deck', [10, 0.4, 5]);
  const plan = sameEverywhere(doc, { op: 'update_constraint', subject: 'deck', changes: { to: [9, 1, 0] } }, 'deck', [14, 0.4, 3]);
  assert.deepEqual(plan.geometryRebuilt, ['deck'], 'a new length is new geometry');
});

test('a span between sockets is drawn from one to the other', () => {
  const end = (x) => box(2, 1, 2, { pos: [x, 0.5, 0], sockets: { deck: { pos: [0, 0.5, 0], normal: [0, 1, 0] } } });
  const doc = createIR({
    base: { 'bank.west': end(-6), 'bank.east': end(6), deck: { generator: 'bevelBox', params: { width: 1, height: 0.2, bevel: 0 } } },
    layout: [{ kind: 'span', subject: 'deck', from: 'bank.west.deck', to: 'bank.east.deck' }],
  });
  assert.deepEqual(errorsOf(doc), []);
  near(objectIn(materializeIRToScene(doc), 'deck').worldBounds.size, [12, 0.2, 1], 'deck');
});

test('an extrusion can span along its depth; other shapes say that they cannot', () => {
  const size = { width: 2, deckThickness: 2 };
  const beam = createIR(bridge({ generator: 'extrude2D', params: { points2D: SQUARE, bevelSize: 0 } }));
  const drawn = objectIn(materializeIRToScene(beam), 'deck');
  near(drawn.mesh.bounds.size, evaluateIR(beam).resolvedNodes.deck.size, 'extruded beam', 1e-3);
  near(drawn.worldBounds.size, [10, 2, 2], 'extruded beam', 1e-3);
  assert.deepEqual(errorsOf(beam), []);

  for (const deck of [
    { generator: 'cylinder', params: { radius: 0.5, height: 3 } },
    { generator: 'sphere', params: { radius: 0.5 } },
    { generator: 'plane', params: { width: 2, depth: 1 } },
    { generator: 'involuteGear', params: { teeth: 12 } },
  ]) {
    const start = createIR({ base: { deck } });
    const constraint = { kind: 'span', subject: 'deck', ...ENDS };
    const plan = planPatch(start, { op: 'add_constraint', constraint });
    assert.equal(plan.ok, false, deck.generator);
    assert.match(plan.conflicts.find((c) => c.code === 'SPAN_CANNOT_STRETCH')?.message ?? '', new RegExp(`"deck" must span 10.000m, but a ${deck.generator}`));
    const doc = { base: start.base, layout: [constraint] };
    assert.ok(codes(errorsOf(doc)).includes('SPAN_CANNOT_STRETCH'));
    if (deck.generator !== 'plane') assert.ok(codes(materializeIRToScene(doc).conflicts).includes('SPAN_CANNOT_STRETCH'));
  }
  assert.ok(errorsOf(bridge({ generator: 'cylinder', params: { radius: 1 } }, size)).length > 0);
});

test('the size of a span has one owner, so the history of edits does not matter', () => {
  const start = createIR(bridge(box(2, 0.2, 1)));
  const viaParam = applyPatch(start, { op: 'set_param', target: 'deck', params: { width: 4 } }).ir;
  const viaRule = applyPatch(start, { op: 'update_constraint', subject: 'deck', changes: { width: 4 } }).ir;
  const ruleLast = applyPatch(
    applyPatch(start, { op: 'set_param', target: 'deck', params: { width: 9 } }).ir,
    { op: 'update_constraint', subject: 'deck', changes: { width: 4 } },
  ).ir;
  const direct = createIR(bridge(box(4, 0.2, 1)));
  for (const ir of [viaParam, viaRule, ruleLast, direct]) {
    near(evaluateIR(ir).resolvedNodes.deck.size, [4, 0.2, 10], 'deck size');
    assert.deepEqual([ir.base, ir.layout], [direct.base, direct.layout]);
  }
  assert.throws(() => createIR(bridge(box(4, 0.2, 1), { width: 3 })), /disagree/);
});

test('a scale the span ignores is reported', () => {
  assert.ok(codes(check(bridge(box(1, 0.2, 1, { scale: [2, 1, 1] }))).diagnostics).includes('SPAN_IGNORES_SCALE'));
});

// ---------------------------------------------------------------------------
// Ids with dots
// ---------------------------------------------------------------------------
const dotted = () => createIR({
  base: {
    'house.v2': box(4, 1, 4, { pos: [0, 0.5, 0], sockets: { 'lamp.hook': { pos: [1, 0.5, 1], normal: [0, 1, 0] } } }),
    'lamp.left': box(0.2, 0.4, 0.2),
    'cat.1': box(0.3, 0.3, 0.3, { pos: [-1, 1.15, -1] }),
    tree: box(1, 3, 1, { pos: [8, 1.5, 0] }),
    'bush.1': box(1, 1, 1, { pos: [8, 0.5, 4] }),
  },
  layout: {
    constraints: [
      { kind: 'on', subject: 'lamp.left', target: 'house.v2', socket: 'lamp.hook' },
      { kind: 'facing', subject: 'tree', target: 'lamp.left' },
      { kind: 'facing', subject: 'bush.1', target: 'house.v2.lamp.hook' },
    ],
  },
  pins: { 'cat.1': { space: 'world', worldPos: [-1, 1.15, -1] } },
});

test('ids and sockets may hold dots in rules, pins and patches', () => {
  const ir = dotted();
  const { resolvedNodes, conflicts } = evaluateIR(ir);
  assert.deepEqual(conflicts, []);
  near(resolvedNodes['lamp.left'].pos, [1, 1.2, 1], 'the lamp stands on its socket');
  assert.deepEqual(errorsOf(ir), []);
  assert.equal(ir.pins['cat.1'].target, 'cat.1');

  const pin = { op: 'set_pin', pinId: 'cat.1', target: 'cat.1', space: 'socket', socket: 'house.v2.lamp.hook', offset: [0, 2, 0] };
  const pinned = applyPatch(ir, pin);
  assert.equal(pinned.ok, true, JSON.stringify(pinned.conflicts));
  const house = applyPatch(ir, { op: 'set_param', target: 'house.v2', pos: [0, 1.5, 0] }).plan;
  near(house.resolvedScene.resolvedNodes['lamp.left'].pos, [1, 2.2, 1], 'the lamp follows');
});

test('the repair after a delete removes exactly the rules that lost their object', () => {
  const ir = dotted();
  const plan = planPatch(ir, { op: 'delete_base', target: 'lamp.left' });
  assert.equal(plan.ok, false);
  assert.ok(codes(plan.conflicts).includes('UNKNOWN_REFERENCE'));
  assert.equal(plan.remediations.length, 1);
  const [{ constraintIndices, pinIds, suggestedPatch }] = plan.remediations;
  assert.deepEqual([...constraintIndices].sort(), [0, 1]);
  assert.deepEqual(pinIds, []);

  const repaired = applyPatch(ir, suggestedPatch);
  assert.equal(repaired.ok, true);
  assert.deepEqual(repaired.ir.layout.constraints, [ir.layout.constraints[2]], 'the healthy rule stays');
  assert.deepEqual(repaired.ir.pins, ir.pins, 'the healthy pin stays');
  assert.deepEqual(errorsOf(repaired.ir), []);
});

test('a repair leaves rules alone that were already broken before the edit', () => {
  const doc = createIR({
    base: { a: box(1, 1, 1), b: box(1, 1, 1, { pos: [3, 0, 0] }) },
    layout: [{ kind: 'facing', subject: 'a', target: 'ghost' }, { kind: 'facing', subject: 'a', target: 'b', yawOffset: 1 }],
  });
  const [remedy] = planPatch(doc, { op: 'delete_base', target: 'b' }).remediations;
  assert.deepEqual(remedy.constraintIndices, [1]);
});

// ---------------------------------------------------------------------------
// References: the solver decides
// ---------------------------------------------------------------------------
test('whatever the solver accepts as a reference passes planning and checking, and only that', () => {
  const base = {
    a: box(0.5, 0.5, 0.5, { pos: [0, 0.25, 0] }),
    b: box(1, 1, 1, { pos: [4, 0.5, 2], sockets: { eye: { pos: [0, 0.4, 0], normal: [0, 0, 1] } } }),
  };
  const start = createIR({ base });
  for (const target of ['b', 'b.eye', [4, 0.5, 2], { node: 'b' }, { node: 'b', socket: 'eye' }]) {
    const { ok, ir, conflicts } = applyPatch(start, { op: 'add_constraint', constraint: { kind: 'facing', subject: 'a', target } });
    assert.equal(ok, true, `${JSON.stringify(target)}: ${JSON.stringify(conflicts)}`);
    assert.deepEqual(errorsOf(ir), []);
    assert.ok(Math.abs(objectIn(materializeIRToScene(ir), 'a').transform.rot[1]) > 0.5, 'it has turned');
  }
  for (const target of ['bb', 'b.nose', { node: 'c' }, 5, undefined]) {
    const constraint = { kind: 'facing', subject: 'a', target };
    assert.equal(planPatch(start, { op: 'add_constraint', constraint }).ok, false, JSON.stringify(target));
    assert.ok(errorsOf({ base, layout: [constraint] }).length > 0, JSON.stringify(target));
  }
});

test('a wrong rule is a conflict with a suggestion, not an exception', () => {
  const base = { a: box(1, 1, 1), b: box(1, 1, 1, { pos: [3, 0, 0] }) };
  const found = (constraint) => evaluateIR({ base, layout: [constraint] }).conflicts.map((c) => `${c.code} ${c.message}`).join();
  assert.match(found({ kind: 'grond', subject: 'a' }), /UNKNOWN_KIND.*ground/);
  assert.match(found({ kind: 'on', subject: 'a', target: 'b', alignYav: true }), /INVALID_OPTION.*alignYaw/);
  assert.match(found({ kind: 'on', subject: 'a', target: 'b', offset: [0, NaN, 0] }), /INVALID_OPTION.*offset/);
});

// ---------------------------------------------------------------------------
// Reading documents and patches
// ---------------------------------------------------------------------------
test('unknown keys, wrong types and NaN are refused with the place and the nearest name', () => {
  const cube = box(1, 1, 1);
  for (const [doc, pattern] of [
    [{ base: { a: { ...cube, colidable: false } } }, /Unknown key "colidable" on base entry "a".*collidable/],
    [{ base: { a: { ...cube, collidable: 'no' } } }, /"collidable" of base entry "a" must be true or false/],
    [{ base: { a: { ...cube, pos: [0, NaN, 0] } } }, /"a"/],
    [{ base: { a: { ...cube, position: [0, 1, 0] } } }, /Unknown key "position"/],
    [{ base: { a: box(1, NaN, 1) } }, /a\.params\.height is not a finite number/],
    [{ base: { a: { ...cube, layer: 'glas' } } }, /layer "glas".*glass/],
    [{ base: { a: { ...cube, version: 'one' } } }, /semver/],
    [{ base: { a: cube }, pinz: {} }, /Unknown key "pinz".*pins/],
    [{ base: [cube] }, /base\["0"\] must be an object with a string "id"/],
    [{ base: { a: { ...cube, id: 'b' } } }, /different id "b"/],
    [{ base: {}, schema: 'gelatin.ir.v9' }, /Invalid IR schema/],
  ]) {
    assert.throws(() => createIR(doc), pattern);
    assert.match(errorsOf(doc).map((d) => d.message).join(), pattern);
  }
  assert.equal(isIRDocument({ base: {} }), true);
  assert.equal(isIRDocument({ objects: [] }), false);
});

test('patches are checked like documents', () => {
  const ir = createIR({ base: { a: box(1, 1, 1) } });
  for (const [patch, pattern] of [
    [{ op: 'set_param', target: 'a', params: { width: NaN } }, /a\.params\.width is not a finite number/],
    [{ op: 'set_param', target: 'a', pos: [0, Infinity, 0] }, /"a"/],
    [{ op: 'set_param', target: 'a', prams: { width: 1 } }, /Unknown key "prams".*params/],
    [{ op: 'set_param', target: 'a' }, /changes nothing/],
    [{ op: 'set_param', target: 'aa', params: { width: 1 } }, /"aa" does not exist.*"a"/],
    [{ op: 'set_parm', target: 'a', params: { width: 1 } }, /Unsupported IR patch op "set_parm".*set_param/],
    [{ operations: [] }, /Did you mean "ops"/],
    [{ ops: [] }, /non-empty/],
    [{ op: 'add_base', target: 'a', node: box(1, 1, 1) }, /already exists/],
    ...['__restore_base', '__raw', 'constructor', 'toString'].map((op) => [{ op, target: 'a', value: {} }, /Unsupported IR patch op/]),
  ]) assert.throws(() => planPatch(ir, patch), pattern, JSON.stringify(patch));
  assert.ok(IR_PATCH_OPS.every((op) => !op.startsWith('_')));
  assert.equal(planPatch(ir, { op: 'set_param', target: 'a', params: { width: -1 } }).ok, false, 'geometry refuses it');
  assert.equal(planPatch(ir, { baseRevision: 7, op: 'set_param', target: 'a', params: { width: 2 } }).conflicts[0].code, 'REVISION_MISMATCH');
});

test('two pins that pull one object to different places are a conflict', () => {
  const base = { a: box(1, 1, 1) };
  const one = { target: 'a', worldPos: [0, 0, 0] };
  const two = { target: 'a', worldPos: [0, 0, 9] };
  assert.deepEqual(errorsOf({ base, pins: { one } }), []);
  const plan = planPatch({ base, pins: { one } }, { op: 'set_pin', pinId: 'two', ...two });
  assert.equal(plan.ok, false, JSON.stringify(plan.conflicts));
  assert.ok(errorsOf({ base, pins: { one, two } }).length > 0);
});

test('a layout conflict does not stop a drawing, an unbuildable object does', () => {
  const overlapping = materializeIRToScene({ base: { a: box(1, 1, 1), b: box(1, 1, 1, { pos: [0.5, 0, 0] }) } });
  assert.deepEqual([overlapping.objects.length, codes(overlapping.conflicts)], [2, ['OBB_OVERLAP']]);
  assert.throws(() => materializeIRToScene({ base: { a: box(1, 1, 1), bad: { generator: 'sphere', params: { radius: -1 } } } }), /bad/);
});

test('a document that asks for too much work is refused before it is built', () => {
  const gear = (i) => [`g${i}`, { generator: 'involuteGear', params: { teeth: 2048, module: 0.001 * (i + 1) } }];
  const doc = { base: Object.fromEntries(Array.from({ length: 40 }, (_, i) => gear(i))) };
  const start = process.cpuUsage();
  assert.throws(() => evaluateIR(doc, { maxWork: 10_000_000 }), (err) => err.code === 'WORK_LIMIT_EXCEEDED' && /"g\d+"/.test(err.message));
  assert.ok(process.cpuUsage(start).user < 1_000_000, 'the refusal itself is quick');
});

test('built meshes are reused by content, and an edit in place is seen', () => {
  const entry = { generator: 'sphere', params: { radius: 1 } };
  const first = buildEntryMesh(entry);
  assert.equal(buildEntryMesh({ generator: 'sphere', params: { radius: 1 } }).mesh, first.mesh);
  entry.params.radius = 2;
  near(buildEntryMesh(entry).mesh.bounds.size, [4, 4, 4], 'size after the edit', 1e-3);
  assert.equal(resolveGeneratorName('GEAR'), 'involuteGear');
});

// ---------------------------------------------------------------------------
// Properties, on seeded random documents
// ---------------------------------------------------------------------------
const SEEDS = 60;
const ID = ['a', 'b', 'c.1', 'd.e.f', 'g'];
const pick = (rnd, list) => list[Math.floor(rnd() * list.length)];
const shuffled = (rnd, list) => list.map((v) => [rnd(), v]).sort((a, b) => a[0] - b[0]).map(([, v]) => v);
const metres = (rnd, lo, hi) => Number((lo + rnd() * (hi - lo)).toFixed(2));

function randomEntry(rnd) {
  const shape = pick(rnd, [
    () => box(metres(rnd, 0.3, 2), metres(rnd, 0.3, 2), metres(rnd, 0.3, 2)),
    () => ({ generator: 'sphere', params: { radius: metres(rnd, 0.2, 1), widthSegs: 8, heightSegs: 6 } }),
    () => ({ generator: 'cylinder', params: { radius: metres(rnd, 0.2, 1), height: metres(rnd, 0.3, 2), segs: 8 } }),
  ])();
  const turned = rnd() < 0.3 ? { rot: [0, metres(rnd, -3, 3), 0] } : {};
  return { ...shape, ...turned, pos: [metres(rnd, -6, 6), metres(rnd, 0, 2), metres(rnd, -6, 6)] };
}

function randomRule(rnd) {
  const [subject, target] = shuffled(rnd, ID);
  return pick(rnd, [
    { kind: 'on', subject, target },
    { kind: 'against', subject, target, side: pick(rnd, ['+x', '-x', '+z', '-z']) },
    { kind: 'facing', subject, target },
    { kind: 'ground', subject },
    { kind: 'align', subject, target, axes: ['x'] },
    { kind: 'clearance', subject, target, minDistance: 0.5 },
    { kind: 'span', subject, from: [metres(rnd, -9, -7), 1, 8], to: [metres(rnd, 7, 9), 1, 8] },
  ]);
}

const randomDocument = (rnd) => createIR({
  base: Object.fromEntries(ID.map((id) => [id, randomEntry(rnd)])),
  layout: Array.from({ length: Math.floor(rnd() * 3) }, () => randomRule(rnd)),
});

const randomOp = (rnd) => pick(rnd, [
  () => ({ op: 'set_param', target: pick(rnd, ID), pos: [metres(rnd, -8, 8), metres(rnd, 0, 3), metres(rnd, -8, 8)] }),
  () => ({ op: 'set_param', target: pick(rnd, ID), rot: [0, metres(rnd, -3, 3), 0] }),
  () => ({ op: 'set_param', target: pick(rnd, ID), params: { height: metres(rnd, 0.3, 4) } }),
  () => ({ op: 'set_material', target: pick(rnd, ID), material: { roughness: metres(rnd, 0, 1.2) } }),
  () => ({ op: 'add_constraint', constraint: randomRule(rnd) }),
  () => ({ op: 'delete_base', target: pick(rnd, ID) }),
  () => ({ op: 'add_base', target: 'new.one', node: randomEntry(rnd) }),
  () => ({ op: 'set_pin', pinId: 'p', target: pick(rnd, ID), worldPos: [metres(rnd, -6, 6), 1, metres(rnd, -6, 6)], clearanceRadius: metres(rnd, 0, 1) }),
])();

const layoutOf = (ir) => {
  const { resolvedNodes, conflicts } = evaluateIR(ir);
  const nodes = Object.entries(resolvedNodes).map(([id, n]) => [id, [...n.matrix, ...n.worldBounds.size]]);
  return { nodes: Object.fromEntries(nodes), conflicts: codes(conflicts).sort() };
};

test('property: what applyPatch accepts passes the check, and undo restores it exactly', () => {
  let accepted = 0;
  let refused = 0;
  for (let seed = 1; seed <= SEEDS; seed++) {
    const rnd = createPRNG(seed).next;
    let ir = randomDocument(rnd);
    if (evaluateIR(ir).conflicts.length > 0) continue; // old errors do not block an edit, so begin without any
    for (let step = 0; step < 4; step++) {
      const patch = { ops: Array.from({ length: 1 + Math.floor(rnd() * 2) }, () => randomOp(rnd)) };
      let result;
      try {
        result = applyPatch(ir, patch);
      } catch (err) {
        assert.match(err.message, /does not exist|already exists/, `seed ${seed}: ${JSON.stringify(patch)}`);
        continue; // an operation on an object that an earlier one deleted
      }
      if (!result.ok) {
        refused++;
        for (const { suggestedPatch } of result.remediations) {
          const fixed = applyPatch(ir, suggestedPatch);
          assert.equal(fixed.ok, true, `seed ${seed}: a suggested fix works`);
          assert.deepEqual(errorsOf(fixed.ir), []);
        }
        continue;
      }
      accepted++;
      assert.deepEqual(errorsOf(result.ir), [], `seed ${seed}: ${JSON.stringify(patch)}`);
      const undone = undoPatch(result.ir, JSON.parse(JSON.stringify(result.inversePatch)));
      assert.equal(undone.exactMatch, true);
      assert.deepEqual(undone.ir, ir);
      assert.equal(hashIR(undone.ir), hashIR(ir));
      ir = result.ir;
    }
  }
  assert.ok(accepted > 30 && refused > 20, `the documents are varied: ${accepted} accepted, ${refused} refused`);
});

test('undo refuses a document that is not the one the patch produced', () => {
  const ir = createIR({ base: { a: box(1, 1, 1) } });
  const { ir: next, inversePatch } = applyPatch(ir, { op: 'set_param', target: 'a', params: { width: 2 } });
  assert.match(undoPatch(ir, inversePatch).error, /revision/);
  const edited = structuredClone(next);
  edited.base.a.params.width = 3;
  assert.deepEqual([undoPatch(edited, inversePatch).ok, undoPatch(next, inversePatch).ok], [false, true]);
  assert.throws(() => undoPatch(next, {}), TypeError);
});

test('property: the order of objects, rules and pins does not change the layout', () => {
  for (let seed = 1; seed <= SEEDS; seed++) {
    const rnd = createPRNG(1000 + seed).next;
    const { base, layout } = randomDocument(rnd);
    const pins = { p: { target: 'a', worldPos: [0, 2, 0] }, q: { target: 'b', worldPos: [4, 1, 4], clearanceRadius: 0.5 } };
    const shuffle = (map) => Object.fromEntries(shuffled(rnd, Object.entries(map)));
    const expected = layoutOf({ base, layout, pins });
    for (let i = 0; i < 3; i++) {
      const doc = { base: shuffle(base), layout: shuffled(rnd, layout.constraints), pins: shuffle(pins) };
      assert.deepEqual(layoutOf(doc), expected, `seed ${seed}`);
    }
  }
});

test('property: edits of different values give the same layout in any order', () => {
  for (let seed = 1; seed <= SEEDS; seed++) {
    const rnd = createPRNG(2000 + seed).next;
    const ir = randomDocument(rnd);
    const ops = [
      { op: 'set_param', target: 'a', pos: [metres(rnd, 20, 30), 1, 0] },
      { op: 'set_param', target: 'b', params: { rot: [0, metres(rnd, -3, 3), 0] } },
      { op: 'set_param', target: 'c.1', scale: metres(rnd, 1, 2) },
      { op: 'add_constraint', constraint: { kind: 'facing', subject: 'd.e.f', target: 'g' } },
      { op: 'set_pin', pinId: 'p', target: 'g', worldPos: [metres(rnd, -30, -20), 1, 0] },
    ];
    const oneByOne = (order) => layoutOf(order.reduce((doc, op) => planPatch(doc, op).candidateIR, ir));
    const expected = oneByOne(ops);
    assert.deepEqual(oneByOne([...ops].reverse()), expected, `seed ${seed}`);
    assert.deepEqual(layoutOf(planPatch(ir, { ops: shuffled(rnd, ops) }).candidateIR), expected, `seed ${seed}: in one patch`);
  }
});
