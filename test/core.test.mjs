// The shared core: colours, materials, environment, scene, transforms, lookups, maths, PNG.
import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import * as core from '../src/core/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { geom } from '../src/geom/index.mjs';

const near = (a, b, eps = 1e-5, msg = '') => {
  assert.equal(a.length, b.length, msg);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) <= eps, `${msg} [${i}] ${a[i]} vs ${b[i]}`);
};
const warnings = (fn) => {
  const said = [], original = console.warn;
  console.warn = (m) => said.push(String(m));
  try { fn(); } finally { console.warn = original; }
  return said;
};
const box = () => geom.bevelBox(1, 1, 1, 0.05);

test('colour: every accepted form of the same orange agrees', () => {
  const orange = [1, core.srgbToLinear(128 / 255), 0];
  for (const c of ['#ff8000', 'ff8000', '0xff8000', 0xff8000, 'rgb(255,128,0)', 'rgb(255 128 0)', 'rgba(255, 128, 0, 0.5)', '#ff8000cc',
    orange, new Float32Array(orange), new Float64Array(orange), { r: orange[0], g: orange[1], b: orange[2] }]) {
    near(core.parseColorLinear(c), orange, 1e-6, String(c));
  }
  near(core.parseColorLinear('#f80'), core.parseColorLinear('#ff8800'));
  near(core.parseColorLinear('RebeccaPurple'), core.parseColorLinear('#663399'));
  near(core.parseColorLinear('hsl(120deg 100% 25%)'), core.parseColorLinear('rgb(0% 50% 0%)'));
  near(core.parseColorLinear('hsl(-60, 100%, 50%)'), [1, 0, 1]);
});

test('colour: small numbers are brightness, large whole numbers are hex, arrays above 1 stay bright', () => {
  for (const n of [0, 0.5, 1, 2, 2.5, 16, 100]) near(core.parseColorLinear(n), [n, n, n]);
  near(core.parseColorLinear(0x0000ff), [0, 0, 1]);
  near(core.parseColorLinear([4, 2, 0]), [4, 2, 0]);
  near(core.parseColorLinear([255, 0, 0]), [255, 0, 0]);
});

test('colour: junk gives the fallback and one warning; missing is quiet', () => {
  for (const junk of [NaN, Infinity, -1, 0x1000000, '', 'oranje', '#12345', 'rgb(1,2)', 'rgb(a,b,c)', [1, NaN, 0], [1, 2], {}, true]) {
    let got;
    const said = warnings(() => { got = core.parseColorLinear(junk, undefined, `junk ${typeof junk} ${junk}`); core.parseColorLinear(junk, undefined, `junk ${typeof junk} ${junk}`); });
    assert.equal(got, null, String(junk));
    assert.equal(said.length, 1, String(junk));
  }
  assert.match(warnings(() => core.parseColorLinear('oragne', [0, 0, 0], 'material "lamp" color'))[0], /material "lamp" color: "oragne" is not a colour\. Did you mean "orange"/);
  assert.deepEqual(warnings(() => assert.deepEqual(core.parseColorLinear(undefined, [1, 2, 3]), [1, 2, 3])), []);
});

test('colour: alpha is read from every form that carries one', () => {
  for (const c of ['#ff000080', 'rgb(255 0 0 / 50.2%)', 'rgba(255,0,0,0.502)', [1, 0, 0, 0.502]]) near([core.parseColorAlpha(c)], [0.502], 1e-3, String(c));
  assert.equal(core.parseColorAlpha('#ff0000'), null);
  assert.equal(core.parseColorAlpha(0xff0000), null);
});

test('material: one set of defaults, and the output never needs a default again', () => {
  const m = core.normalizeMaterial();
  assert.equal(m.layer, 'opaque');
  assert.deepEqual([m.roughness, m.metallic, m.opacity, m.alphaCutoff, m.doubleSided, m.ior], [0.55, 0, 1, 0, false, 1.5]);
  for (const desc of [{}, { layer: 'glass' }, { layer: 'water' }, { texture: 'brass' }, { alphaMode: 'MASK' }]) {
    for (const [k, v] of Object.entries(core.normalizeMaterial(desc))) {
      assert.notEqual(v, undefined, k);
      if (typeof v === 'number') assert.ok(Number.isFinite(v), k);
    }
  }
  assert.equal(core.normalizeMaterial({ texture: 'brass' }).edgeWear, 0.3);
  assert.equal(core.normalizeMaterial({ texture: 'brass', baseColorTexture: 'a.png' }).edgeWear, 0);
  assert.equal(core.normalizeMaterial({ texture: 'none' }).texture, null);
});

test('material: the output reads back to itself', () => {
  for (const desc of [{ color: '#c08040' }, { layer: 'glass', color: '#eef' }, { alphaMode: 'MASK', opacity: 0.7 }, { opacity: 0.4, uvScale: [2, 3], wrapS: 'mirror', anisoMode: 'ring' }]) {
    const once = core.normalizeMaterial(desc);
    const { wrapS, wrapT, ...rest } = once; // resolved wrap codes are for packing; names are for describing
    const said = warnings(() => { const { wrapS: _, wrapT: __, ...again } = core.normalizeMaterial(rest); assert.deepEqual(again, rest); });
    assert.deepEqual(said, []);
  }
});

test('material: the draw layer follows one rule, and only cutout cuts', () => {
  const cases = [
    [{}, 'opaque'], [{ opacity: 0.5 }, 'wboit'], [{ color: '#ffffff80' }, 'wboit'], [{ color: [1, 1, 1, 0.5] }, 'wboit'],
    [{ alphaMode: 'MASK' }, 'cutout'], [{ alphaCutoff: 0.2 }, 'cutout'], [{ alphaMode: 'BLEND' }, 'wboit'],
    [{ opacity: 0.5, alphaMode: 'OPAQUE' }, 'opaque'], [{ opacity: 0.5, layer: 'opaque' }, 'opaque'], [{ opacity: 0.5, alphaMode: 'MASK' }, 'cutout'],
    [{ transmission: 0.9 }, 'glass'], [{ transmission: 0.9, layer: 'opaque' }, 'opaque'],
  ];
  for (const [desc, layer] of cases) {
    assert.equal(core.materialLayer(desc), layer, JSON.stringify(desc));
    assert.equal(core.normalizeMaterial(desc).layer, layer, JSON.stringify(desc));
  }
  assert.equal(core.normalizeMaterial({ alphaMode: 'MASK' }).alphaCutoff, 0.5);
  assert.equal(core.normalizeMaterial({ alphaMode: 'BLEND', alphaCutoff: 0.5 }).alphaCutoff, 0);
  assert.equal(core.normalizeMaterial({ alphaMode: 'OPAQUE', opacity: 0.2 }).opacity, 1);
});

test('material: emissive 2 and 2.5 both glow', () => {
  near(core.normalizeMaterial({ emissive: 2 }).emissive, [2, 2, 2]);
  near(core.normalizeMaterial({ emissive: 2.5 }).emissive, [2.5, 2.5, 2.5]);
  near(core.normalizeMaterial({ emissiveTexture: 'glow.png' }).emissive, [1, 1, 1]);
});

test('material: old names are refused with the name to use', () => {
  const hint = (key) => {
    const said = warnings(() => core.normalizeMaterial({ id: `old-${key}`, [key]: 1 }));
    assert.equal(said.length, 1, key);
    assert.ok(said[0].includes(`"${key}" in material "old-${key}"`), said[0]);
    return said[0];
  };
  for (const key of Object.keys(core.REMOVED_MATERIAL_KEYS)) {
    assert.equal(core.MATERIAL_KEYS.has(key), false, key);
    const to = core.REMOVED_MATERIAL_KEYS[key];
    if (!to.includes(' ')) assert.ok(core.MATERIAL_KEYS.has(to), `${key} points at unknown "${to}"`);
    const said = hint(key);
    if (key === 'albedo') assert.match(said, /Use "color"/);
    if (key === 'moss') assert.match(said, /defineMaterial/);
  }
  near(core.normalizeMaterial({ id: 'old-albedo', albedo: '#f00' }).color, [0.78, 0.78, 0.78]);
  assert.match(hint('roughnes'), /Did you mean "roughness"/);
});

test('material: bad values warn with the id and the default is used', () => {
  const take = (desc) => { let m; const said = warnings(() => { m = core.normalizeMaterial(desc); }); return [m, said]; };
  let [m, said] = take({ id: 'bad1', roughness: NaN, metallic: '0.5', layer: 'glas', color: 'nope' });
  assert.deepEqual([m.roughness, m.metallic, m.layer], [0.55, 0, 'opaque']);
  assert.equal(said.length, 4, said.join('\n'));
  assert.ok(said.every((s) => s.includes('material "bad1"')));
  [m, said] = take({ id: 'bad2', color: [255, 128, 0], roughness: 40 });
  assert.deepEqual([m.color, m.roughness], [[1, 1, 0], 1]);
  assert.equal(said.length, 2, said.join('\n'));
});

test('material: defineMaterial output carries its field data without being called unknown', () => {
  const mat = defineMaterial('field-ok', ({ fbm, pos }) => ({ color: [0.2, 0.3, 0.4], roughness: fbm(pos) }));
  const said = warnings(() => core.normalizeMaterial(mat));
  assert.ok(!said.some((s) => /"(kind|height|hash|isDynamic|estimatedCost|fieldGraph|uniforms)"/.test(s)), said.join('\n'));
  assert.equal(core.normalizeMaterial(mat).fieldGraph, mat.fieldGraph);
});

test('environment: nothing carries over, and every preset is complete and self-consistent', () => {
  const plain = core.normalizeEnvironment();
  assert.equal(plain.preset, 'outdoor');
  core.normalizeEnvironment({ preset: 'night', bloomStrength: 2, softboxes: [] });
  assert.deepEqual(core.normalizeEnvironment({}), plain);
  for (const name of Object.keys(core.ENVIRONMENT_PRESETS)) {
    const env = core.normalizeEnvironment(name);
    assert.deepEqual(new Set(Object.keys(env)), core.ENVIRONMENT_KEYS);
    assert.ok(name in core.ENV_MODES);
    const said = warnings(() => {
      assert.deepEqual(core.normalizeEnvironment({ ...core.ENVIRONMENT_PRESETS[name] }), env);
      const again = core.normalizeEnvironment(env);
      near(again.sunDir, env.sunDir, 1e-9);
      near([again.exposure, again.fogDensity, ...again.windDir], [env.exposure, env.fogDensity, ...env.windDir], 1e-12);
    });
    assert.deepEqual(said, []);
  }
});

test('environment: a live edit keeps what it does not name; a new preset starts fresh', () => {
  const dusk = core.normalizeEnvironment({ preset: 'dusk', exposure: 2 });
  const edited = core.normalizeEnvironment({ bloomStrength: 0.9 }, dusk);
  assert.deepEqual([edited.preset, edited.exposure, edited.bloomStrength], ['dusk', 2, 0.9]);
  near(edited.sunDir, dusk.sunDir, 1e-9);
  const turned = core.normalizeEnvironment({ sunElevation: 30 }, edited);
  near([turned.sunAzimuth % 360], [dusk.sunAzimuth - 360], 1e-6);
  near(turned.sunDir, core.sunDirFromAngles(30, 245), 1e-9);
  assert.equal(core.normalizeEnvironment({ preset: 'dawn' }, edited).exposure, core.ENVIRONMENT_PRESETS.dawn.exposure);
});

test('environment: explicit values, empty softboxes and bad input', () => {
  const env = core.normalizeEnvironment({ sunDir: [0, 2, 0], windDir: [3, 9, 4], softboxes: [], skyHorizon: '#fff' });
  near(env.sunDir, [0, 1, 0]);
  near([env.sunElevation], [90]);
  near(env.windDir, [0.6, 0.8]);
  assert.deepEqual(env.softboxes, []);
  near(env.skyHorizon, [1, 1, 1]);
  const said = warnings(() => {
    const bad = core.normalizeEnvironment({ preset: 'nigth', exposure: NaN, sunDir: [0, 0, 0], fogColor: '#fff', cyclorama: true });
    assert.equal(bad.preset, 'outdoor');
    assert.equal(bad.exposure, core.ENVIRONMENT_PRESETS.outdoor.exposure);
  }).join('\n');
  assert.match(said, /"nigth".*Did you mean "night"/);
  assert.match(said, /exposure: must be a finite number/);
  assert.match(said, /sunDir: must be/);
  assert.match(said, /"fogColor".*"skyHorizon"/);
  assert.match(said, /"cyclorama".*"studio"/);
  for (const [key, to] of Object.entries(core.REMOVED_ENVIRONMENT_KEYS)) {
    assert.equal(core.ENVIRONMENT_KEYS.has(key), false, key);
    if (!to.includes(' ')) assert.ok(core.ENVIRONMENT_KEYS.has(to), `${key} points at unknown "${to}"`);
  }
});

test('scene: addMaterial never hands back a different material', () => {
  const s = core.createScene();
  const red = s.addMaterial({ id: 'mat_1', color: 'red' });
  const blue = s.addMaterial({ color: 'blue' });
  const green = s.addMaterial({ color: 'green' });
  assert.deepEqual([red, blue, green].map((i) => s.materials[i].color), ['red', 'blue', 'green']);
  assert.equal(new Set(s.materials.map((m) => m.id)).size, 3);
  assert.equal(s.addMaterial({ id: 'mat_1', color: 'red' }), red);
  assert.throws(() => s.addMaterial({ id: 'mat_1', color: 'pink' }), /"mat_1" is already used.*allowRename/);
  let other;
  const said = warnings(() => { other = s.addMaterial({ id: 'mat_1', color: 'pink' }, { allowRename: true }); });
  assert.equal(s.materials[other].color, 'pink');
  assert.match(said[0], /"mat_1" is already used.*"mat_1_2"/);
  assert.throws(() => s.addMaterial('red'), /addMaterial/);
  assert.throws(() => s.add('x', box(), 99), /no material 99/);
});

test('scene: field materials are compared by content, so adding the same one twice reuses it', () => {
  const make = (r) => defineMaterial('rock', ({ fbm, pos }) => ({ color: [r, 0.3, 0.4], roughness: fbm(pos) }));
  const s = core.createScene();
  assert.equal(s.addMaterial(make(0.2)), s.addMaterial(make(0.2)));
  assert.throws(() => s.addMaterial(make(0.9)), /"rock" is already used/);
  let other;
  warnings(() => { other = s.addMaterial(make(0.9), { allowRename: true }); });
  assert.equal(other, 1);
});

test('scene: a ready material list keeps its positions and gets unique ids', () => {
  const s = core.createScene(null, { materials: [{ id: 'a', color: 'red' }, { id: 'a', color: 'red' }, { color: 'blue' }] });
  assert.equal(s.environment, null);
  assert.deepEqual(s.materials.map((m) => m.id), ['a', 'a_2', 'mat_2']);
});

test('scene.add stores every option it accepts and names the ones it does not', () => {
  const s = core.createScene(), mesh = box(), mat = s.addMaterial({ id: 'm' });
  const opts = { name: 'Arm', sharedPickId: true, pickId: 7, skinIndex: 0, morphWeights: [0.5], userData: { hp: 3 }, nodeIndex: 4, meshIndex: 5, primitiveIndex: 6, allowOverlap: true };
  const e = s.add('arm', mesh, mat, opts);
  for (const [k, v] of Object.entries(opts)) assert.deepEqual(k === 'morphWeights' ? [...e[k]] : e[k], v, k);
  assert.equal(s.add('plain', mesh, mat).name, 'plain');
  const said = warnings(() => s.add('extra', mesh, mat, { tags: ['a'], bounds: {}, visble: false })).join('\n');
  assert.match(said, /"tags" in scene\.add\("extra"\)\. Use "userData"/);
  assert.match(said, /"bounds".*mesh\.bounds/);
  assert.match(said, /"visble".*Did you mean "visible"/);
  assert.match(warnings(() => s.add('arm', mesh, mat))[0], /already used/);
  assert.match(warnings(() => assert.equal(s.add('l', mesh, mat, { layer: 'glas' }).layer, 'opaque'))[0], /Did you mean "glass"/);
});

test('scene: half-transparent objects are see-through unless told otherwise', () => {
  const s = core.createScene(), mesh = box();
  assert.equal(s.add('a', mesh, { opacity: 0.5 }).layer, 'wboit');
  assert.equal(s.add('b', mesh, { opacity: 0.5, alphaMode: 'OPAQUE' }).layer, 'opaque');
  assert.equal(s.add('c', mesh, { opacity: 0.5 }, { layer: 'cutout' }).layer, 'cutout');
  assert.equal(s.add('d', mesh, { id: 'sea', layer: 'water' }).layer, 'water');
  const sc = s.addScatter('grass', mesh, { id: 'g', alphaMode: 'MASK' }, core.packCompactScatter([{ pos: [0, 0, 0] }]), 1);
  assert.deepEqual([sc.layer, sc.maxDistance, sc.name], ['cutout', 0, 'grass']);
});

test('transform: every accepted form, and partial edits on top of an earlier one', () => {
  const q = core.eulerToQuat(0.3, -0.8, 1.1);
  const a = core.normalizeTransform({ pos: new Float32Array([1, 2, 3]), rot: [0.3, -0.8, 1.1], scale: 2 });
  assert.deepEqual([a.pos, a.scale, a.quat], [[1, 2, 3], [2, 2, 2], null]);
  for (const t of [{ quat: q }, { rot: q }, { quat: q.map((v) => v * 3) }, { matrix: a.matrix }]) {
    const b = core.normalizeTransform(t.matrix ? t : { pos: [1, 2, 3], scale: [2, 2, 2], ...t });
    near(b.matrix, a.matrix, 1e-5, Object.keys(t)[0]);
    near(b.rot, a.rot, 1e-5);
    near(b.scale, a.scale, 1e-5);
  }
  const moved = core.normalizeTransform({ pos: [9, 0, 0] }, core.normalizeTransform({ quat: q, scale: 2 }));
  near(moved.quat, q);
  near(moved.scale, [2, 2, 2]);
  const turned = core.normalizeTransform({ rot: [0, 1, 0] }, moved);
  assert.equal(turned.quat, null);
  near(turned.pos, [9, 0, 0]);
  // A matrix given alone must survive a later partial edit.
  near(core.normalizeTransform({ pos: [1, 2, 3] }, core.normalizeTransform({ matrix: a.matrix })).matrix, a.matrix, 1e-5);
});

test('transform: refuses non-finite numbers, wrong lengths and old names, naming the object', () => {
  const s = core.createScene(), mesh = box();
  for (const bad of [{ pos: [0, NaN, 0] }, { pos: [1, 2] }, { rot: [0, Infinity, 0] }, { scale: NaN }, { scale: [1, 1] }, { quat: [0, 0, 0, 0] }, { matrix: [1] }]) {
    assert.throws(() => s.add('ship', mesh, {}, bad), /scene\.add\("ship"\): (pos|rot|scale|quat|matrix)/, JSON.stringify(bad));
  }
  for (const [old, key] of [['position', 'pos'], ['rotation', 'rot'], ['quaternion', 'quat']]) {
    assert.throws(() => warnings(() => s.add('ship', mesh, {}, { [old]: [0, 0, 0] })), new RegExp(`use "${key}", not "${old}"`));
  }
  assert.equal(s.objects.length, 0);
});

test('lookup: whole ids first, object before material, numbers never mean a position', () => {
  const s = core.createScene(), mesh = box();
  const gold = s.addMaterial({ id: 'gold' }), iron = s.addMaterial({ id: 'iron', name: 'Iron' });
  const first = s.add('arm', mesh, gold), dotted = s.add('arm.tip', mesh, iron), clash = s.add('gold', mesh, iron, { name: 'Trophy' });
  assert.equal(core.findObject(s, 'arm.tip'), dotted);
  assert.equal(core.findObject(s, 'Trophy'), clash);
  assert.equal(core.findObject(s, 'nope'), null);
  assert.equal(core.findObject(s, 1), null);
  assert.equal(core.findObject(s, dotted.pickId), dotted);
  assert.equal(core.findMaterial(s, 'gold').id, 'iron'); // the object called gold wears iron
  assert.equal(core.findMaterial(s, 'Iron').id, 'iron');
  assert.equal(core.findMaterial(s, gold).id, 'gold');
  s.objects.shift();
  assert.equal(core.findObject(s, dotted.pickId), dotted);
  assert.equal(core.findObject(s, first), null);
  assert.equal(core.findObject(s, dotted), dotted);
});

test('lookup: dotted references try the whole id, then the longest id that exists', () => {
  const ids = new Set(['arm', 'arm.left', 'v1.2']);
  const split = (ref) => core.splitDottedId(ref, (id) => ids.has(id));
  assert.deepEqual(split('v1.2'), { id: 'v1.2', part: null });
  assert.deepEqual(split('v1.2.top'), { id: 'v1.2', part: 'top' });
  assert.deepEqual(split('arm.left.tip'), { id: 'arm.left', part: 'tip' });
  assert.deepEqual(split('arm.right.tip'), { id: 'arm', part: 'right.tip' });
  assert.equal(split('leg.tip'), null);
});

test('random: every kind of seed works, and a stream can be saved and replayed', () => {
  const firsts = [0, 1, 0.5, 0.25, 'a', 'b', -3].map((seed) => core.createPRNG(seed).next());
  assert.equal(new Set(firsts).size, firsts.length);
  assert.equal(core.createPRNG(0.5).next(), firsts[2]);
  const r = core.createPRNG('replay');
  r.next();
  const saved = r.state, run = [r.next(), r.int(1, 6), r.pick(['x', 'y', 'z'])];
  r.state = saved;
  assert.deepEqual([r.next(), r.int(1, 6), r.pick(['x', 'y', 'z'])], run);
  assert.equal(core.createPRNG('replay').next(), core.createPRNG(core.seedToU32('replay')).next());
});

test('maths: inverse works at any scale, in place, and inside a packed buffer', () => {
  const identity = core.mat4.identity();
  for (const scale of [1e-6, 1e-3, 1, 1e4, [1e-3, 1, 10]]) {
    const size = typeof scale === 'number' ? scale : 1;
    const m = core.mat4.fromTRS([size, 2 * size, 3 * size], [0.4, 0.5, 0.6], scale);
    near(core.mat4.multiply(core.mat4.invert(m), m), identity, 2e-2, `scale ${scale}`);
    const packed = new Float32Array(48);
    packed.set(m, 16);
    core.mat4.invert(packed, packed, 16, 32);
    near(packed.slice(32), core.mat4.invert(m), 0);
    core.mat4.multiply(packed, packed, packed, 32, 16, 0);
    near(packed.slice(0, 16), identity, 2e-2);
  }
  near(core.mat4.invert(new Float32Array(16)), identity, 0);
});

test('maths: decompose and Euler round trips, including mirrored and straight-up cases', () => {
  const r = core.createPRNG(9), v = () => [r.range(-3, 3), r.range(-3, 3), r.range(-3, 3)];
  for (let i = 0; i < 500; i++) {
    const scale = v().map((s) => Math.sign(s) * (Math.abs(s) + 0.2));
    const rot = i % 10 === 0 ? [Math.PI / 2, r.range(-3, 3), r.range(-3, 3)] : v();
    const m = core.mat4.fromTRS(v(), rot, scale);
    const d = core.mat4.decompose(m);
    near(core.mat4.fromTRS(d.pos, null, d.scale, d.quat), m, 1e-4);
    near(core.mat4.fromTRS(d.pos, core.quatToEuler(d.quat), d.scale), m, 5e-3);
  }
  near(core.quatSlerp([0, 0, 0, 1], [0, 0, 0, -1], 0.5), [0, 0, 0, 1]);
  assert.equal(core.polygonArea([[0, 0], [2, 0], [2, 2], [0, 2]]), 4);
  assert.equal(core.polygonArea([[0, 2], [2, 2], [2, 0], [0, 0]]), -4);
});

test('tracks: linear, step, cubic and rotation sampling, clamped at both ends', () => {
  const at = (t, time) => [...core.sampleTrack({ path: 'translation', stride: 1, interpolation: 'LINEAR', times: [1, 2, 4], values: [10, 20, 40], ...t }, time)];
  assert.deepEqual([0, 1, 1.5, 3, 4, 9].map((t) => at({}, t)[0]), [10, 10, 15, 30, 40, 40]);
  assert.deepEqual([0, 1.9, 2, 4].map((t) => at({ interpolation: 'STEP' }, t)[0]), [10, 10, 20, 40]);
  // Hermite with slope 1 everywhere through y = t is the straight line.
  const cubic = { interpolation: 'CUBICSPLINE', values: [1, 1, 1, 1, 2, 1, 1, 4, 1] };
  near([0, 1.25, 3, 9].map((t) => at(cubic, t)[0]), [1, 1.25, 3, 4]);
  const q = core.eulerToQuat(0, 1, 0);
  const out = new Float32Array(6);
  core.sampleTrack({ path: 'rotation', stride: 4, interpolation: 'LINEAR', times: [0, 1], values: [0, 0, 0, 1, ...q.map((v) => -v)] }, 0.5, out, 1);
  near(out, [0, ...core.eulerToQuat(0, 0.5, 0), 0], 1e-6);
});

test('closest name: typos are found, unrelated and short contained names are not', () => {
  assert.equal(core.closestName('roughnes', core.MATERIAL_KEYS), 'roughness');
  assert.equal(core.closestName('Emissive', core.MATERIAL_KEYS), 'emissive');
  assert.equal(core.closestName('zzzzzzzz', core.MATERIAL_KEYS), null);
  assert.equal(core.closestName('anything', []), null);
  // Short names: one slip is a typo, but two letters that share nothing are not.
  assert.equal(core.closestName('onn', ['on', 'span']), 'on');
  assert.equal(core.closestName('lmap', ['lamp', 'table']), 'lamp');
  for (const [word, names] of [['5', ['on']], ['zz', ['on', 'a']], ['q', ['a', 'b']], ['xyz', ['on', 'a']]]) assert.equal(core.closestName(word, names), null, word);
});

const unfilterPng = (raw, width, height) => {
  const row = width * 4, stride = row + 1, out = new Uint8Array(height * row);
  const paeth = (a, b, c) => {
    const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  for (let y = 0; y < height; y++) {
    const type = raw[y * stride], dstOff = y * row, prevOff = (y - 1) * row;
    for (let x = 0; x < row; x++) {
      const f = raw[y * stride + 1 + x];
      const a = x >= 4 ? out[dstOff + x - 4] : 0;
      const b = y > 0 ? out[prevOff + x] : 0;
      const c = y > 0 && x >= 4 ? out[prevOff + x - 4] : 0;
      out[dstOff + x] = (f + (type === 1 ? a : type === 2 ? b : type === 3 ? ((a + b) >> 1) : type === 4 ? paeth(a, b, c) : 0)) & 0xff;
    }
  }
  return out;
};

const decodePng = (png) => {
  const view = new DataView(png.buffer, png.byteOffset);
  const width = view.getUint32(16), height = view.getUint32(20);
  const idat = png.subarray(8 + 25 + 8, 8 + 25 + 8 + view.getUint32(33));
  const raw = zlib.inflateSync(idat);
  return { width, height, raw, pixels: unfilterPng(raw, width, height) };
};

test('png: pixels survive, with and without zlib', () => {
  const w = 130, h = 140, rgba = Uint8Array.from({ length: w * h * 4 }, (_, i) => (i * 31) & 255); // over 64 KB: several stored blocks
  const check = (png) => {
    const d = decodePng(png);
    assert.deepEqual([d.width, d.height], [w, h]);
    assert.ok(Buffer.from(rgba).equals(Buffer.from(d.pixels)));
  };
  check(core.encodePNG(rgba, w, h));
  check(core.encodePNG(rgba.buffer, w, h));
  const getBuiltin = process.getBuiltinModule;
  process.getBuiltinModule = undefined;
  let stored;
  try { stored = core.encodePNG(rgba, w, h); } finally { process.getBuiltinModule = getBuiltin; }
  check(stored);
  assert.equal(zlib.crc32?.(stored.subarray(12, 29)) ?? null, zlib.crc32 ? new DataView(stored.buffer).getUint32(29) : null);
  assert.throws(() => core.encodePNG(rgba, 0, 4), /invalid size/);
  assert.throws(() => core.encodePNG(rgba, w, h + 1), /needs/);
});

test('core loads nothing else and stays tree-shakeable', () => {
  const build = (code) => execFileSync(process.execPath, ['--input-type=module', '-e', `
    import { build } from 'esbuild';
    const r = await build({ stdin: { contents: ${JSON.stringify(code)}, resolveDir: process.cwd() }, bundle: true, format: 'esm', minify: true, write: false, metafile: true });
    console.log(JSON.stringify({ bytes: r.outputFiles[0].contents.length, inputs: Object.keys(r.metafile.inputs) }));`], { cwd: new URL('..', import.meta.url), encoding: 'utf8' });
  const one = JSON.parse(build(`export { clamp } from './src/core/index.mjs';`));
  assert.ok(one.bytes < 600, `importing clamp alone costs ${one.bytes} bytes`);
  assert.ok(one.inputs.every((f) => f === '<stdin>' || f.startsWith('src/core/')), one.inputs.join());
});

test('colour: a zero-padded colour code read as a brightness says so, with the text to write instead', () => {
  const said = (fn) => warnings(fn).join('\n');
  assert.match(said(() => core.normalizeMaterial({ id: 'navy', color: 0x000033 })), /material "navy" color: 51 is read as 51 times white.*"#000033".*\[51, 51, 51\]/);
  assert.match(said(() => core.normalizeEnvironment({ skyZenith: 0x000040 })), /environment skyZenith: 64 .*"#000040"/);
  assert.match(said(() => core.normalizeMaterial({ id: 'bytes', color: [255, 128, 0] })), /material "bytes" color: \[255,128,0\] is above 1/);
  assert.match(said(() => core.normalizeMaterial({ id: 'three', color: 3 })), /material "three" color: \[3,3,3\] is above 1/);
  assert.equal(said(() => core.normalizeMaterial({ id: 'lamp', emissive: 5, color: 1, edgeWearColor: 0xff8000 })), '');
  assert.equal(said(() => core.normalizeMaterial({ id: 'sun', emissive: [51, 51, 51] })), '');
});

test('bundles: importing one small name brings in nothing else', async () => {
  for (const [file, name] of [['core', 'clamp'], ['field', 'srgbToLinear']]) {
    const out = await build({
      stdin: { contents: `import { ${name} } from './src/${file}/index.mjs'; globalThis.x = ${name};`, resolveDir: fileURLToPath(new URL('..', import.meta.url)) },
      bundle: true, write: false, minify: true, format: 'esm',
    });
    assert.ok(out.outputFiles[0].text.length < 100, `${file}: ${out.outputFiles[0].text.length} bytes for ${name}`);
  }
});

test('bundles: a page downloads no WebGPU shader before it asks for WebGPU', async () => {
  const out = await build({
    stdin: { contents: "export { mountViewer, createScene, geom, sampleOceanHeight } from './src/index.mjs';", resolveDir: fileURLToPath(new URL('..', import.meta.url)) },
    bundle: true, write: false, minify: true, format: 'esm', external: ['node:*'],
    plugins: [{ name: 'late', setup: ({ onResolve }) => onResolve({ filter: /^\./ }, ({ kind, path }) => (kind === 'dynamic-import' ? { path, external: true } : null)) }],
  });
  assert.doesNotMatch(out.outputFiles[0].text, /@(vertex|fragment|compute|group)\b/);
});

test('a report callback gets every problem of a material or an environment, and the console gets none', () => {
  const found = [], report = (p) => found.push(`${p.code} ${p.key}`);
  const list = warnings(() => {
    core.normalizeMaterial({ id: 'reported', rougness: 1, metallic: 2, color: '#zzz', emissive: 51, layer: 'glas', wrapS: 'tile', ior: NaN, uvScale: 'x' }, report);
    core.normalizeEnvironment({ preset: 'mars', exposur: 1, exposure: NaN, sunDir: [0, 0, 0], skyZenith: 'blu', softboxes: [{}, {}, {}, {}] }, null, report);
  });
  assert.deepEqual(list, []);
  assert.deepEqual(found.sort(), [
    'AMBIGUOUS_COLOR emissive', 'INVALID_COLOR color', 'INVALID_COLOR skyZenith', 'INVALID_ENVIRONMENT preset', 'INVALID_ENVIRONMENT sunDir',
    'INVALID_LAYER layer', 'INVALID_NAME wrapS', 'NON_FINITE_VALUE exposure', 'NON_FINITE_VALUE ior', 'NON_FINITE_VALUE uvScale', 'RANGE metallic',
    'UNKNOWN exposur', 'UNKNOWN rougness', 'UNUSED softboxes',
  ]);
});

test('scene.add and addScatter keep what the scene checker reads', () => {
  const scene = core.createScene(), mesh = { positions: new Float32Array(9), indices: new Uint32Array([0, 1, 2]) };
  const list = warnings(() => {
    const part = scene.add('part', mesh, {}, { collidable: false, ignorePinClearance: true });
    assert.deepEqual([part.collidable, part.ignorePinClearance], [false, true]);
    assert.equal(scene.addScatter('leaves', mesh, {}, core.packCompactScatter([{ pos: [0, 0, 0] }]), 1, { floatingAllowed: true }).floatingAllowed, true);
  });
  assert.deepEqual(list, []);
});

test('scatter records read back as they were packed, also from the middle of a larger buffer', () => {
  const packed = core.packCompactScatter([{ pos: [1, 2, 3], scale: 2, rot: [0, 1, 0], materialId: 5, archetypeId: 7, seed: 9, bend: 0.25 }]);
  const larger = new Uint8Array(40);
  larger.set(new Uint8Array(packed), 4);
  for (const source of [packed, larger.subarray(4)]) {
    const [r] = core.unpackCompactScatter(source);
    assert.deepEqual([r.pos, r.scale, r.materialId, r.archetypeId, r.seed], [[1, 2, 3], 2, 5, 7, 9]);
    assert.ok(Math.abs(r.bend - 0.25) < 1e-4 && Math.abs(r.quat[1] - Math.sin(0.5)) < 1e-3);
  }
  assert.deepEqual(core.unpackCompactScatter(new Uint8Array(31)), []);
});

test('didYouMean: a whole sentence for a likely typo, and nothing for anything else', () => {
  assert.equal(core.didYouMean('wodo', ['wood', null, 'stone']), ' Did you mean "wood"?');
  for (const name of ['zzzzzz', 7, undefined, null, {}]) assert.equal(core.didYouMean(name, ['wood', '7']), '');
});

test('wornMaterial: the object itself, then materialIndex, then an id, name or index, then the first of the scene', () => {
  const [red, blue] = [{ id: 'red' }, { id: 'b', name: 'blue' }], s = { materials: [red, blue] }, own = { color: 'lime' };
  const worn = (entry) => core.wornMaterial(s, entry);
  assert.deepEqual([worn({ material: own, materialIndex: 1 }), worn({ materialIndex: 1 }), worn({ material: 'blue' }), worn({ material: 1 }), worn({})], [own, blue, blue, blue, red]);
  assert.deepEqual([worn({ material: 'nope' }), worn({ materialIndex: 9 }), core.wornMaterial({}, {})], [null, null, null]);
});

test('uniformProblem: names what a graph cannot take, and lets the rest through', () => {
  const { fieldGraph } = defineMaterial(({ uniform, vec3 }) => ({ color: vec3(uniform('heat', 1), 0, 0), emissive: uniform('tint', [1, 0, 0]) }));
  assert.equal(core.uniformProblem(fieldGraph, { heat: 2, tint: [0, 1, 0] }), null);
  assert.match(core.uniformProblem(fieldGraph, { heet: 2 }), /no uniform "heet".*Did you mean "heat"/);
  assert.match(core.uniformProblem(fieldGraph, { heat: NaN }), /"heat" takes a finite number, got NaN/);
  assert.match(core.uniformProblem(fieldGraph, { tint: [0, 1] }), /"tint" takes 3 finite numbers, got \[0,1\]/);
  assert.match(core.uniformProblem(undefined, { heat: 1 }), /it has: none/);
});

test('aovName: a name in any case or a number, else null with the list', () => {
  assert.deepEqual([core.aovName('PICKID'), core.aovName(1), core.aovName('beauty')], ['pickId', 'albedo', 'beauty']);
  assert.match(warnings(() => assert.equal(core.aovName('normle'), null))[0], /Unknown AOV mode "normle" \(valid: beauty.*Did you mean "normal"/);
});

test('scene.add finds a material by its id, and names the likely one when there is none', () => {
  const s = core.createScene(null, { materials: [{ id: 'grey' }, { id: 'red', color: 'red' }] }), mesh = { positions: new Float32Array(9), indices: new Uint32Array(3) };
  assert.equal(s.add('a', mesh, 'red').materialIndex, 1);
  assert.throws(() => s.add('b', mesh, 'rad'), /no material "rad"\. Did you mean "red"/);
});
