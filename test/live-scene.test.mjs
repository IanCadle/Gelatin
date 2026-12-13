// The rule for editing a scene that is on screen, which every renderer follows. No renderer is needed to check it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, defineMaterial, geom, packCompactScatter } from '../src/index.mjs';
import { LiveScene } from '../src/gpu/live-scene.mjs';

const BOX = geom.bevelBox(1, 1, 1), open = (scene) => { const w = new LiveScene(scene); w.fill(); return w; };
function warnings(fn) {
  const list = [], real = console.warn;
  console.warn = (...a) => list.push(a.join(' '));
  try { fn(); } finally { console.warn = real; }
  return list;
}

test('a material id changes everything wearing it, an object id changes only that object', () => {
  const s = createScene(), red = s.addMaterial({ id: 'red', color: 'red' });
  s.addMaterial({ id: 'other' });
  const a = s.add('a', BOX, red), b = s.add('b', BOX, red), records = packCompactScatter([{ pos: [0, 0, 0], materialId: 0 }, { pos: [1, 0, 0], materialId: 1 }]);
  const grass = s.addScatter('grass', BOX, red, records, 2), w = open(s);

  assert.equal(w.updateMaterial('red', { roughness: 0.1 }), true);
  assert.deepEqual([a, b, grass].map((e) => e.material.roughness), [0.1, 0.1, 0.1]);

  w.updateMaterial('a', { color: 'blue', transmission: 0.9 });
  assert.deepEqual([a.material.id, a.material.color, a.layer, a.materialIndex], ['red/a', 'blue', 'glass', undefined]);
  assert.deepEqual([b.material.color, b.layer, s.materials[red].transmission], ['red', 'opaque', undefined]);
  const own = a.material;
  w.updateMaterial('a', { color: 'green' });
  assert.equal(a.material, own, 'it already has a material to itself');

  w.updateMaterial('grass', { color: 'lime' });
  assert.deepEqual([grass.material.id, grass.material.color, b.material.color], ['red/grass', 'lime', 'red']);
  assert.deepEqual([6, 14].map((k) => new Uint32Array(grass.records)[k] >>> 16), [0, 1], '0 is the material of the layer, others keep theirs');
  assert.equal(s.materials.length, 2, 'a copy belongs to the one that wears it, not to the list');
});

test('scatter records that name the material of their layer get its copy too, and the records the caller gave stay', () => {
  const s = createScene(), records = packCompactScatter([{ pos: [0, 0, 0], materialId: 1 }]);
  s.addMaterial({ id: 'none' }); s.addMaterial({ id: 'red' });
  s.add('a', BOX, 1);
  const grass = s.addScatter('grass', BOX, 1, records, 1), w = open(s);
  w.updateMaterial('grass', { color: 'lime' });
  assert.deepEqual([new Uint32Array(grass.records)[6] >>> 16, new Uint32Array(records)[6] >>> 16], [0, 1]);
});

test('a copy goes with the object it was made for', () => {
  const s = createScene();
  s.add('a', BOX, { id: 'red' }); s.add('b', BOX, 0);
  const w = open(s);
  for (let i = 0; i < 50; i++) {
    assert.equal(w.add({ id: 'c', mesh: BOX, material: 'red' }), true);
    assert.equal(w.updateMaterial('c', { color: 'blue' }), true);
    assert.equal(w.findMaterial('red/c').source.color, 'blue');
    w.remove(w.records.find('c'));
  }
  assert.equal(w.findMaterial('red/c'), undefined);
  assert.deepEqual([s.materials.length, w.bySource.size, s.objects.length], [1, 1, 2]);
});

test('a frozen material can be edited: the scene gets a copy, and the frozen one stays as it was', () => {
  const ice = Object.freeze({ id: 'ice', color: 'white' }), s = { materials: [ice], objects: ['a', 'b'].map((id) => ({ id, mesh: BOX, material: 'ice' })) }, w = open(s);
  assert.equal(w.updateMaterial('ice', { roughness: 0.3 }), true);
  assert.deepEqual([s.materials[0].roughness, s.objects[0].material, s.objects[1].material], [0.3, s.materials[0], s.materials[0]]);
  assert.equal(w.updateMaterial('a', { color: 'blue' }), true);
  assert.deepEqual([s.objects[0].material.color, s.objects[1].material.color, ice.color, ice.roughness], ['blue', 'white', 'white', undefined]);
});

test('an object without a material can be given one, and the next object without one is still plain', () => {
  const s = { objects: [{ id: 'a', mesh: BOX }] }, w = open(s);
  assert.equal(w.updateMaterial('a', { color: 'blue' }), true);
  w.add({ id: 'b', mesh: BOX });
  assert.deepEqual([s.objects[0].material.color, s.objects[1].material.color], ['blue', undefined]);
});

test('uniforms are merged, and a name or value the material cannot take changes nothing', () => {
  const s = createScene(), lava = defineMaterial(({ uniform }) => ({ color: [1, 0, 0], roughness: uniform('heat', 1), metallic: uniform('flow', 0) }));
  const rock = s.add('rock', BOX, { ...lava, id: 'lava', uniforms: { heat: 0.5 } }), w = open(s);
  assert.equal(w.updateMaterial('rock', { uniforms: { flow: 2 } }), true);
  assert.deepEqual(rock.material.uniforms, { heat: 0.5, flow: 2 });
  const said = warnings(() => {
    assert.equal(w.updateMaterial('rock', { uniforms: { heet: 3, flow: 1 } }, 'setUniform'), false);
    assert.equal(w.updateMaterial('rock', { uniforms: { heat: [1, 2] } }, 'setUniform'), false);
  });
  assert.match(said[0], /setUniform, material "lava": there is no uniform "heet".*Did you mean "heat"\? Nothing was changed/);
  assert.match(said[1], /takes a finite number, got \[1,2\]/);
  assert.deepEqual(rock.material.uniforms, { heat: 0.5, flow: 2 });
});

test('an edit says so when the graph of a material decides the value, and names old and unknown keys', () => {
  const s = createScene(), lava = () => ({ ...defineMaterial(({ uniform }) => ({ color: [1, 0, 0], roughness: uniform('heat', 1) })), id: 'lava' });
  s.add('rock', BOX, lava()); s.add('tile', BOX, { id: 'red' });
  const w = open(s), said = (ref, patch) => warnings(() => w.updateMaterial(ref, patch));
  assert.match(said('rock', { clearcoat: 1, roughness: 0.2 })[0], /"lava" comes from defineMaterial\(\).*roughness, clearcoat.*setUniform/);
  assert.deepEqual(said('rock', { clearcoatRoughness: 0.2, uniforms: { heat: 0.3 } }), []);
  assert.deepEqual(said('rock', lava()), []);
  assert.deepEqual(said('tile', { metalness: 1 }).map((t) => /"metalness" in updateMaterial\("tile"\)\. Use "metallic"/.test(t)), [true], 'once');
  assert.match(said('redd', { color: 'red' })[0], /Unknown material or object "redd".*Did you mean "red"/);
});

test('what cannot be drawn is named at load, and does not stop the rest', () => {
  const s = { objects: [null, { id: 'bad', mesh: BOX, pos: [NaN, 0, 0] }, { id: 'group' }, { id: 'a', mesh: BOX, material: 'nope' }] };
  let w;
  const said = warnings(() => { w = open(s); });
  assert.deepEqual(s.objects.map((o) => o.id), ['group', 'a'], 'one without a place in the scene leaves the list');
  assert.equal(w.records.size, 1);
  for (const about of [/"bad".*pos.*not drawn/, /"group" has no mesh/, /"a": unknown material "nope"/]) assert.ok(said.some((t) => about.test(t)), String(about));
});
