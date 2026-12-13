// lintScene: what it reports, what it leaves alone, and that it agrees with the engine on what is valid.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { formatCompactResult, lintScene } from '../src/agent/index.mjs';
import {
  createScene, ENVIRONMENT_KEYS, ENVIRONMENT_PRESETS, MATERIAL_KEYS, MAX_CLUSTER_LIGHTS, normalizeEnvironment, normalizeMaterial,
  packCompactScatter, REMOVED_ENVIRONMENT_KEYS, REMOVED_MATERIAL_KEYS,
} from '../src/core/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { FIELD_SAMPLES } from './helpers/field-samples.mjs';
import { bevelBox, cylinder, torus } from '../src/geom/index.mjs';

const GREY = { color: '#808080' };
const CUBE = bevelBox(1, 1, 1, 0);
const lint = (scene, opts) => lintScene(scene, { checkFraming: false, ...opts });
const found = (result, code) => result.diagnostics.filter((d) => d.code === code);
const codes = (result) => result.diagnostics.map((d) => d.code);
/** A scene of [id, mesh, options] parts. */
const sceneOf = (...parts) => {
  const scene = createScene();
  for (const [id, mesh, opts, material = GREY] of parts) scene.add(id, mesh, material, opts);
  return scene;
};

// ---------------------------------------------------------------------------
// The engine decides what is valid
// ---------------------------------------------------------------------------
let serial = 0;
/** Whether `run` warns. The engine warns once per text, so `run` gets a new name each time. */
function warns(t, run) {
  const spy = t.mock.method(console, 'warn', () => {});
  try {
    run(`probe_${serial++}`);
    return spy.mock.callCount() > 0;
  } finally {
    spy.mock.restore();
  }
}

const VALUES = [
  0, 0.5, 1, 1.5, 3, -0.5, -2, 500, NaN, Infinity, 'red', '#ff8000', '#zzz', 'glass', 'repeat', 'radial', 'MASK', '', true, false, null,
  [0.2, 0.4, 0.6], [2, 0, 0], [0, NaN, 0], [1, 2], [7], {},
];
// Values the engine passes on without reading them, or that name things only the caller can judge.
const FREE_KEYS = ['id', 'name', 'doubleSided', 'unlit', 'texture', 'uniforms', 'fieldGraph', 'sourceTag', 'extensions', 'extras', 'hdri', 'hdriBackground', 'alphaMode'];

test('a material passes the check exactly when the engine takes it without a warning', (t) => {
  const names = [...MATERIAL_KEYS, ...Object.keys(REMOVED_MATERIAL_KEYS), 'rougness', 'shininess'];
  const different = [];
  for (const key of names) {
    if (FREE_KEYS.includes(key) || key.endsWith('Texture')) continue;
    for (const value of VALUES) {
      // The engine reads alphaCutoff on cutout materials only.
      const material = { ...(key === 'alphaCutoff' ? { layer: 'cutout' } : {}), [key]: value };
      const engine = warns(t, (id) => normalizeMaterial({ id, ...material }));
      const result = lint({ objects: [{ id: 'part', mesh: CUBE, material }] });
      const tool = result.diagnostics.some((d) => d.severity === 'error' || d.code === 'UNKNOWN');
      if (engine !== tool) different.push(`${key} = ${JSON.stringify(value) ?? value}: engine ${engine}, check ${tool}`);
    }
  }
  assert.deepEqual(different, []);
});

test('an environment passes the check exactly when the engine takes it without a warning', (t) => {
  const names = [...ENVIRONMENT_KEYS, ...Object.keys(REMOVED_ENVIRONMENT_KEYS), 'sunIntensty'];
  const different = [];
  const compare = (environment) => {
    // The engine goes first: the check reads the environment too, and the engine says the same thing only once.
    const key = JSON.stringify(environment, (_, v) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v));
    const engine = warns(t, () => normalizeEnvironment(environment));
    const result = lint({ environment, objects: [{ id: 'part', mesh: CUBE, material: GREY }] });
    const tool = result.diagnostics.some((d) => d.sourceTag?.semanticId === 'environment' && d.code !== 'LIGHT');
    if (engine !== tool) different.push(`${key}: engine ${engine}, check ${tool}`);
  };
  for (const key of names) {
    if (FREE_KEYS.includes(key)) continue;
    const seen = new Set(Object.hasOwn(REMOVED_ENVIRONMENT_KEYS, key) || key === 'sunIntensty' ? [VALUES[0]] : VALUES);
    for (const value of seen) {
      if (key === 'softboxes' && Array.isArray(value)) continue; // a list of numbers instead of boxes
      compare({ [key]: value });
    }
  }
  Object.keys(ENVIRONMENT_PRESETS).forEach((preset) => compare(preset));
  compare('outdor');
  assert.deepEqual(different, []);
});

test('every environment preset and a default scene are clean', () => {
  for (const preset of Object.keys(ENVIRONMENT_PRESETS)) {
    const scene = createScene(preset);
    scene.add('part', CUBE, GREY, { pos: [0, 0.5, 0] });
    assert.deepEqual(lint(scene).diagnostics, [], preset);
  }
});

// ---------------------------------------------------------------------------
// Overlaps
// ---------------------------------------------------------------------------
test('a wheel on its axle is a hint in a scene and in a document; copies in one place are an error', () => {
  const axle = cylinder(0.1, 0.1, 2, 16);
  const wheel = cylinder(0.5, 0.5, 0.2, 24);
  const scene = sceneOf(['axle', axle, { pos: [0, 1, 0] }], ['wheel', wheel, { pos: [0, 0.2, 0] }]);
  const doc = {
    base: {
      axle: { generator: 'cylinder', params: { radius: 0.1, height: 2, segs: 16 }, pos: [0, 1, 0] },
      wheel: { generator: 'cylinder', params: { radius: 0.5, height: 0.2, segs: 24 }, pos: [0, 0.2, 0] },
    },
  };
  for (const input of [scene, doc]) {
    const result = lint(input);
    assert.deepEqual(result.diagnostics.map((d) => `${d.severity} ${d.code}`), ['hint OBB_INTERPENETRATION']);
    assert.equal(result.status, 'ok');
  }
  const twice = lint(sceneOf(['a', CUBE, { pos: [0, 0.5, 0] }], ['b', CUBE, { pos: [0, 0.5, 0] }]));
  assert.equal(found(twice, 'OBB_INTERPENETRATION')[0].severity, 'error');
});

test('a ring around a post does not overlap it', () => {
  const scene = sceneOf(['post', cylinder(0.2, 0.2, 2, 16), { pos: [0, 1, 0] }], ['ring', torus(1, 0.1, 24, 8), { pos: [0, 1, 0], floatingAllowed: true }]);
  assert.deepEqual(codes(lint(scene)), []);
});

test('notes of the solver about a layout are hints', () => {
  const box = (more) => ({ generator: 'bevelBox', params: { bevel: 0 }, ...more });
  const rule = { kind: 'against', subject: 'a', target: 'b', side: '+x' };
  const doc = (more) => ({ base: { a: box({ pos: [4, 0.5, 0], rot: [0, 0.4, 0] }), b: box({ pos: [0, 0.5, 0] }) }, layout: [{ ...rule, ...more }] });
  const result = lint(doc());
  assert.deepEqual([result.status, codes(result)], ['ok', ['AGAINST_NOT_FLUSH']]);
  assert.match(result.diagnostics[0].fixHint, /alignYaw/);
  assert.deepEqual(codes(lint(doc({ alignYaw: true }))), []);
  const uneven = { base: { deck: box() }, layout: [{ kind: 'span', subject: 'deck', from: [-5, 1, 0], to: [5, 2, 0] }] };
  assert.deepEqual(codes(lint(uneven)), ['SPAN_ABUTMENT_DELTA_Y']);
});

// ---------------------------------------------------------------------------
// Ground and support: options decide, names do not
// ---------------------------------------------------------------------------
test('a name never makes an object ground or airborne', () => {
  for (const id of ['cloud', 'bird_1', 'lantern', 'underground_pipe', 'ground', 'floating_island', 'part']) {
    const high = lint(sceneOf([id, CUBE, { pos: [0, 5, 0] }]));
    assert.deepEqual(codes(high), ['FLOATING_GEOMETRY'], id);
    assert.deepEqual(codes(lint(sceneOf([id, CUBE, { pos: [0, 5, 0], floatingAllowed: true }]))), [], id);
    assert.deepEqual(codes(lint(sceneOf([id, CUBE, { pos: [0, -5, 0] }]))), ['BURIED_OBJECT'], id);
  }
});

test('objects stand on whatever is marked as ground, in scenes and documents', () => {
  const slab = bevelBox(10, 1, 10, 0);
  const on = (isGround) => lint(sceneOf(['slab', slab, { pos: [0, 4, 0], isGround, floatingAllowed: true }], ['cup', CUBE, { pos: [0, 5.2, 0] }]));
  assert.match(found(on(true), 'FLOATING_GEOMETRY')[0].message, /0\.200m above the ground/);
  assert.match(found(on(false), 'FLOATING_GEOMETRY')[0].message, /4\.700m above the ground/);

  const box = (params, more) => ({ generator: 'bevelBox', params: { ...params, bevel: 0 }, ...more });
  const doc = (isGround) => ({
    base: {
      slab: box({ width: 10, height: 1, length: 10 }, { pos: [0, 4, 0], isGround, floatingAllowed: true }),
      cup: box({}, { pos: [0, 5, 0] }),
    },
  });
  assert.deepEqual(codes(lint(doc(true))), []);
  const stacked = sceneOf(['base', CUBE, { pos: [0, 0.5, 0] }], ['top', CUBE, { pos: [0, 1.5, 0] }]);
  assert.deepEqual(codes(lint(stacked)), [], 'a stack is supported');
});

// ---------------------------------------------------------------------------
// Scatter layers and lights
// ---------------------------------------------------------------------------
const scatter = (records, more = {}) => {
  const scene = sceneOf(['slab', bevelBox(10, 0.2, 10, 0), { pos: [0, -0.1, 0], isGround: true }]);
  scene.scatterLayers.push({ id: 'grass', mesh: CUBE, material: GREY, records: packCompactScatter(records), count: records.length, ...more });
  return scene;
};

test('scatter layers are checked: NaN, counts, materials and height above the ground', () => {
  const good = [{ pos: [0, 0.5, 0], scale: 1 }, { pos: [2, 0.5, 2], scale: 1 }];
  assert.deepEqual(codes(lint(scatter(good))), []);
  const errors = (scene) => lint(scene).diagnostics.filter((d) => d.severity === 'error').map((d) => `${d.code} ${d.semanticId}`);
  assert.deepEqual(errors(scatter([good[0], { pos: [0, NaN, 0], scale: 1 }])), ['NON_FINITE_VALUE grass']);
  assert.deepEqual(errors(scatter(good, { count: 5 })), ['INVALID_SCATTER grass']);
  assert.deepEqual(errors(scatter(good, { records: null })), ['INVALID_SCATTER grass']);
  assert.deepEqual(errors(scatter(good, { material: { roughness: NaN } })), ['NON_FINITE_VALUE grass']);
  assert.deepEqual(errors(scatter(good, { mesh: { positions: new Float32Array([0, NaN, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 2]) } })), ['NON_FINITE_GEOMETRY grass']);
  assert.match(found(lint(scatter([...good, { pos: [0, 3, 0], scale: 1 }])), 'FLOATING_GEOMETRY')[0].message, /1 of 3 copies of "grass"/);
});

test('lights are checked', () => {
  const withLight = (light) => {
    const scene = sceneOf(['part', CUBE, { pos: [0, 0.5, 0] }]);
    scene.lights = [light].flat();
    return lint(scene).diagnostics.map((d) => d.code);
  };
  const lamp = { id: 'lamp', type: 'point', pos: [0, 3, 0], color: '#ffffff', intensity: 5 };
  assert.deepEqual(withLight(lamp), []);
  assert.deepEqual(withLight({ ...lamp, pos: [0, NaN, 0] }), ['NON_FINITE_VALUE']);
  assert.deepEqual(withLight({ ...lamp, intensity: NaN }), ['NON_FINITE_VALUE']);
  assert.deepEqual(withLight({ ...lamp, intensity: -1 }), ['RANGE']);
  assert.deepEqual(withLight({ ...lamp, color: 'lightish' }), ['INVALID_COLOR']);
  assert.deepEqual(withLight({ ...lamp, type: 'pont' }), ['INVALID_LIGHT']);
  assert.deepEqual(withLight({ ...lamp, intensty: 1 }), ['UNKNOWN']);
  assert.deepEqual(withLight(Array.from({ length: MAX_CLUSTER_LIGHTS + 1 }, () => lamp)), ['BUDGET_LIGHTS_EXCEEDED']);
});

// ---------------------------------------------------------------------------
// Objects and materials
// ---------------------------------------------------------------------------
test('broken objects are named, and the others are still checked', () => {
  const broken = { positions: new Float32Array([0, NaN, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 2]) };
  const result = lint({
    objects: [
      { id: 'nan', mesh: broken, material: GREY },
      { id: 'far', mesh: { ...CUBE, indices: new Uint32Array([0, 1, 9999]) }, material: GREY },
      { id: 'flat', mesh: CUBE, material: GREY, transform: { scale: [1, 0, 1] } },
      { id: 'lost', mesh: CUBE, material: GREY, transform: { pos: [0, NaN, 0] } },
      { id: 'same', mesh: CUBE, material: GREY, transform: { pos: [0, 0.5, 0] } },
      { id: 'same', mesh: CUBE, material: { roughness: 2 }, transform: { pos: [5, 0.5, 0] } },
    ],
  }, { checkGrounding: false, checkOverlaps: false });
  const errors = result.diagnostics.filter((d) => d.severity === 'error').map((d) => d.semanticId);
  assert.deepEqual([...new Set(errors)].sort(), ['far', 'flat', 'lost', 'nan', 'same']);
  assert.equal(found(result, 'RANGE').length, 1, 'the second object with the same id has its own material');
});

test('materials that will look wrong are warned about, plain glass is not', () => {
  const look = (material) => codes(lint(sceneOf(['part', CUBE, { pos: [0, 0.5, 0] }, material])));
  assert.deepEqual(look({ color: '#000000' }), ['ALBEDO_BLACK_CRUSH']);
  assert.deepEqual(look({ color: '#ffffff' }), ['ALBEDO_HIGHLIGHT_CLIP']);
  assert.deepEqual(look({ color: '#ffffff', layer: 'glass', transmission: 0.9 }), []);
  assert.deepEqual(look({ color: '#ffffff', layer: 'opaque', transmission: 0.9 }), ['GLASS_WRONG_LAYER']);
  assert.deepEqual(look({ color: '#000000', emissive: '#ffffff', emissiveIntensity: 4 }), []);
});

test('what defineMaterial() makes passes without a warning, whatever it computes', () => {
  for (const [name, build] of Object.entries(FIELD_SAMPLES)) {
    const material = defineMaterial(name, (f) => {
      const value = build(f);
      return value.type === 'vec3' ? { color: value } : { color: [0.4, 0.4, 0.4], roughness: value };
    });
    const { diagnostics } = lint(sceneOf(['part', CUBE, { pos: [0, 0.5, 0] }, material]));
    assert.deepEqual(diagnostics.filter((d) => d.severity !== 'hint'), [], name);
  }
  const black = defineMaterial('black', () => ({ color: '#000000' }));
  assert.deepEqual(codes(lint(sceneOf(['part', CUBE, { pos: [0, 0.5, 0] }, black]))), ['ALBEDO_BLACK_CRUSH']);
});

test('an expensive static field is worth baking', () => {
  const material = defineMaterial('rock', ({ fbm, pos }) => ({ color: [0.2, 0.3, 0.4], roughness: fbm(pos) }));
  const result = lint(sceneOf(['part', CUBE, { pos: [0, 0.5, 0] }, material]));
  const [first, ...others] = found(result, 'UNBAKED_STATIC_FIELD');
  assert.deepEqual([first?.semanticId, others.length], ['part', 0]);
  assert.equal(found(lint(sceneOf(['part', CUBE, { pos: [0, 0.5, 0] }, material]), { hoistThreshold: 1e6 }), 'UNBAKED_STATIC_FIELD').length, 0);
});

// ---------------------------------------------------------------------------
// Camera, options, input
// ---------------------------------------------------------------------------
test('the framing check says what the camera sees', () => {
  const scene = sceneOf(['part', CUBE, { pos: [0, 0.5, 0] }]);
  const see = (camera) => lintScene(scene, { camera, renderWidth: 64, renderHeight: 48 });
  const good = see({ eye: [3, 2, 3], target: [0, 0.5, 0], fovDeg: 45 });
  assert.deepEqual(codes(good), []);
  assert.ok(good.coverage.sceneCoveragePercent > 1);
  assert.ok(codes(see({ eye: [3, 2, 3], target: [9, 9, 9], fovDeg: 45 })).includes('CAMERA_EMPTY_FRAME'));
  const broken = see({ eye: [0, 0, 0], target: [0, 0, 0] });
  assert.deepEqual([codes(broken), broken.status, broken.coverage], [['CAMERA'], 'error', null]);
});

test('input that is no scene, and misspelled options, are named', () => {
  assert.throws(() => lintScene({ objects: [] }, { checkFrame: false }), /checkFrame.*checkFraming/);
  assert.throws(() => lintScene({ base: {} }, { buildContext: { envv: {} } }), /envv.*env/);
  for (const [input, code] of [[null, 'IR_INVALID_ROOT'], [5, 'IR_INVALID_ROOT'], [{}, 'EMPTY_SCENE'], [{ meshes: [] }, 'INVALID_SCENE_SHAPE'], [{ objects: [null] }, 'INVALID_SCENE_SHAPE'], [{ base: {} }, 'EMPTY_SCENE']]) {
    const result = lint(input);
    assert.equal(result.status, 'error');
    assert.equal(result.diagnostics[0].code, code, JSON.stringify(input));
  }
});

test('the compact result stays within its lines', () => {
  const scene = sceneOf(...Array.from({ length: 40 }, (_, i) => [`part_${i}`, CUBE, { pos: [i * 3, 5, 0] }]));
  const result = lint(scene);
  assert.equal(result.diagnostics.length, 40);
  const text = formatCompactResult(result, { maxLines: 20 });
  assert.ok(text.split('\n').length <= 20);
  const parsed = JSON.parse(text);
  assert.equal(parsed.diagnostics.length + parsed.truncated, 40);
});
