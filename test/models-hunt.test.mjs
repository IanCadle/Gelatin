// Faults found by comparing import, export and playback with three.js, and by feeding the loader broken files.
import test from 'node:test';
import assert from 'node:assert/strict';
import { applyTwoBoneIK, createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import { createScene, entryTransform, mat4, packCompactScatter, transformBounds } from '../src/core/index.mjs';
import { geom } from '../src/geom/index.mjs';
import { exportGLB, loadGLB, parseGLB, parseGLTF } from '../src/gltf/index.mjs';
import { resolveExternalTexSource } from '../src/gpu/texture-source.mjs';
import { TRIANGLE, UP, channel, glbBuilder, near, warningsOf } from './helpers/glb.mjs';

const box = geom.bevelBox(1, 1, 1, 0);
const quietly = (fn) => { let out; warningsOf(() => { out = fn(); }); return out; };
const reload = (scene, opts) => quietly(() => parseGLB(exportGLB(scene, opts)));
const at = (m) => [m[12], m[13], m[14]];

test('a line loop survives an export', () => {
  const b = glbBuilder();
  const asset = quietly(() => parseGLB(b.finish({ nodes: [{ mesh: 0 }], meshes: [{ primitives: [{ mode: 2, attributes: { POSITION: b.floats(TRIANGLE) } }] }] })));
  assert.deepEqual([...asset.objects[0].mesh.indices], [0, 1, 1, 2, 2, 0]);
  const again = reload(asset).objects[0].mesh;
  assert.deepEqual([[...again.indices], again.topology], [[0, 1, 1, 2, 2, 0], 'line-list']);
});

test('morph weights set after loading are exported, but not those of a clip that is playing', () => {
  const model = (animated) => {
    const b = glbBuilder(), animation = { channels: [], samplers: [] };
    if (animated) channel(b, animation, 0, 'weights', [0, 1]);
    const prim = { attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, targets: [{ POSITION: b.floats(UP) }] };
    return parseGLB(b.finish({ nodes: [{ mesh: 0, weights: [0.25] }], meshes: [{ primitives: [prim] }], ...(animated ? { animations: [animation] } : {}) }));
  };
  const edited = model(false);
  edited.objects[0].morphWeights = Float32Array.of(0.75);
  near(reload(edited).nodes[0].weights, [0.75]);
  const playing = model(true), mixer = createAnimationMixer(playing);
  mixer.play(playing.animations[0].name);
  mixer.update(0.5);
  near(playing.objects[0].morphWeights, [0.5]);
  near(reload(playing).nodes[0].weights, [0.25]);
});

test('a skinned object built in code is exported where it stands', () => {
  const count = box.positions.length / 3;
  const mesh = { ...box, joints: new Uint16Array(count * 4), weights: Float32Array.from({ length: count * 4 }, (_, i) => (i % 4 ? 0 : 1)) };
  const scene = createScene();
  scene.add('body', mesh, {}, { pos: [5, 0, 0], skinIndex: 0 });
  scene.skins = [createSkeleton([{ name: 'root' }, { name: 'tip', parent: 'root', pos: [0, 0.5, 0] }])];
  const { skins } = reload(scene);
  near(at(mat4.multiply(mat4.invert(skins[0].invMeshMatrix), skins[0].jointMatrices.subarray(0, 16))), [5, 0, 0]);

  scene.add('twin', mesh, {}, { pos: [0, 0, 9], skinIndex: 0 });
  assert.match(warningsOf(() => exportGLB(scene)).join(), /"twin" shares its skeleton/);
});

test('an export uses the material each object and each scatter record is drawn with', () => {
  const colours = (asset) => Object.fromEntries([...asset.objects, ...asset.scatterLayers].map((o) => [o.id, asset.materials[o.materialIndex].name]));
  assert.deepEqual(colours(reload({ objects: [{ id: 'a', mesh: box, material: { name: 'red' } }, { id: 'b', mesh: box }] })), { a: 'red', b: 'default' });
  const listed = { materials: [{ id: 'red' }, { id: 'blue' }] };
  assert.deepEqual(colours(reload({ ...listed, objects: [{ id: 'a', mesh: box, material: 'blue' }, { id: 'b', mesh: box }] })), { a: 'blue', b: 'red' });
  assert.match(warningsOf(() => exportGLB({ ...listed, objects: [{ id: 'a', mesh: box, material: 'bleu' }] })).join(), /object "a" uses material "bleu"/);

  const scene = createScene();
  scene.addMaterial({ id: 'red' });
  scene.addMaterial({ id: 'blue' });
  scene.addScatter('rocks', box, 0, packCompactScatter([0, 1, 1].map((materialId, i) => ({ pos: [i, 0, 0], materialId }))), 3);
  const layers = reload(scene).scatterLayers;
  assert.deepEqual(layers.map((l) => [l.material.name, l.count]), [['red', 1], ['blue', 2]]);
});

test('hidden scatter layers are left out of an export like hidden objects', () => {
  const scene = createScene();
  scene.addScatter('rocks', box, {}, packCompactScatter([{ pos: [1, 2, 3] }]), 1, { visible: false });
  assert.match(warningsOf(() => assert.equal(parseGLB(exportGLB(scene)).scatterLayers.length, 0)).join(), /omitting hidden scatter layer "rocks"/);
  assert.equal(reload(scene, { includeHidden: true }).scatterLayers.length, 1);
});

test('lights are exported as they are drawn', () => {
  const scene = createScene();
  scene.addLight({ id: 'lamp' });
  scene.addLight({ id: 'beam', dir: new Float32Array([0, 0, 2]), intensity: 4, outerCone: 0.5 });
  scene.addLight({ id: 'off', enabled: false });
  const asset = reload(scene);
  const [lamp, beam] = asset.lights;
  assert.equal(asset.lights.length, 2);
  assert.deepEqual([lamp.type, lamp.intensity, lamp.color, lamp.pos], ['point', 10, [1, 0.85, 0.55], [0, 5, 0]]);
  assert.deepEqual([beam.type, beam.intensity, beam.innerCone, beam.outerCone], ['spot', 4, 0.325, 0.5]);
  near(beam.dir, [0, 0, 1]);
  lamp.pos = [7, 8, 9];
  near(reload(asset).lights.find((l) => l.id === 'lamp').pos, [7, 8, 9]);
});

test('a glTF spot light without cone angles gets those of the format', () => {
  const asset = parseGLTF({
    asset: { version: '2.0' }, nodes: [{ extensions: { KHR_lights_punctual: { light: 0 } } }], extensions: { KHR_lights_punctual: { lights: [{ type: 'spot' }] } },
  });
  assert.deepEqual([asset.lights[0].innerCone, asset.lights[0].outerCone], [0, Math.PI / 4]);
});

test('an export refuses what would make a broken file, by name', () => {
  assert.throws(() => exportGLB({}), /nothing to export/);
  assert.throws(() => exportGLB({ objects: [{ id: 'x', mesh: {} }] }), /object "x" has no list of positions/);
  assert.throws(() => exportGLB({ objects: [{ id: 'x', mesh: { positions: [0, 0, NaN] } }] }), /object "x" has a position that is not a number/);
  assert.throws(() => exportGLB({ objects: [{ id: 'x', mesh: { positions: TRIANGLE, indices: [0, 1, 3] } }] }), /object "x" has index 3/);
  assert.match(warningsOf(() => exportGLB(box, { includehidden: true })).join(), /"includehidden" in exportGLB options.*includeHidden/);
  const sheared = { objects: [{ id: 'x', mesh: box, matrix: [1, 0, 0, 0, 0.5, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }] };
  assert.match(warningsOf(() => exportGLB(sheared)).join(), /node "x" is sheared/);
});

test('the copyright option reaches the file', () => {
  assert.equal(parseGLB(exportGLB(box, { copyright: 'CC0' })).asset.copyright, 'CC0');
});

test('broken lists and numbers in a file are named', () => {
  const load = (json) => () => quietly(() => parseGLTF({ asset: { version: '2.0' }, ...json }));
  assert.throws(load({ nodes: 5 }), /"nodes" must be a list of objects/);
  assert.throws(load({ nodes: [null] }), /entry 0 is null/);
  assert.throws(load({ nodes: [{ translation: [1, 'x', 2] }] }), /node\[0\] translation must be a list of 3 finite numbers/);
  assert.throws(load({ nodes: [{ matrix: [1, 0, 0] }] }), /node\[0\] matrix must be a list of 16/);
  assert.throws(load({ nodes: [{ weights: [1e39] }] }), /node\[0\] weights/);
  assert.throws(load({ materials: [{ emissiveFactor: 3 }] }), /"material_0" emissiveFactor/);
  assert.throws(load({ nodes: [{}], skins: [{ joints: [] }] }), /has no joints/);
  assert.match(warningsOf(() => parseGLTF({ asset: { version: '2.0' }, scenes: [{ nodes: [4] }] })).join(), /lists node 4/);
  assert.match(warningsOf(() => parseGLTF({ asset: { version: '2.0' } }, [], { baseURL: './' })).join(), /"baseURL" in loadGLB options.*baseUrl/);
});

test('joints a skin does not have are reported and clamped, while a second set of joints populates CSR skin buffers', () => {
  const b = glbBuilder();
  const joints0 = b.accessor(Uint16Array.from([0, 1, 2, 3, 7, 1, 2, 3, 0, 1, 2, 3]), 'VEC4');
  const joints1 = b.accessor(Uint16Array.from([4, 5, 0, 0, 4, 5, 0, 0, 4, 5, 0, 0]), 'VEC4');
  const weights0 = b.floats([0.3, 0.2, 0.15, 0.15, 0.3, 0.2, 0.15, 0.15, 0.3, 0.2, 0.15, 0.15], 'VEC4');
  const weights1 = b.floats([0.1, 0.1, 0, 0, 0.1, 0.1, 0, 0, 0.1, 0.1, 0, 0], 'VEC4');
  let asset;
  const said = warningsOf(() => {
    asset = parseGLB(b.finish({
      nodes: [{ mesh: 0, skin: 0 }, {}, {}, {}, {}, {}, {}], skins: [{ joints: [1, 2, 3, 4, 5, 6] }],
      meshes: [{ name: 'arm', primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP), JOINTS_0: joints0, WEIGHTS_0: weights0, JOINTS_1: joints1, WEIGHTS_1: weights1 } }] }],
    }));
  }).join();
  const m = asset.objects[0].mesh;
  assert.match(said, /"arm" follows joints that skin "skin_0" does not have/);
  assert.ok(m.skinOffsets instanceof Uint32Array && m.skinOffsets[3] === 18, 'all 6 influences per vertex preserved in CSR');
  assert.ok(m.skinJointIds.every((j) => j < 6), 'out-of-range joint 7 clamped in CSR skinJointIds');
  assert.ok(m.joints.every((j) => j < 6), 'out-of-range joint 7 clamped in top-4 fallback joints');
});

test('indices left over after the last triangle are dropped', () => {
  const b = glbBuilder();
  const asset = parseGLB(b.finish({
    nodes: [{ mesh: 0 }], meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, indices: b.accessor(Uint16Array.of(0, 1, 2, 0), 'SCALAR') }] }],
  }));
  assert.deepEqual([...asset.objects[0].mesh.indices], [0, 1, 2]);
});

test('a clip can drive the morph targets of a mesh made in code', () => {
  const scene = createScene();
  const face = scene.add('face', { ...box, morphTargets: [{ positions: new Float32Array(box.positions.length) }] }, {});
  const mixer = createAnimationMixer(scene.objects);
  mixer.addClip(createAnimationClip('smile', [{ target: 'face', path: 'weights', times: [0, 1], values: [0, 1] }]));
  mixer.play('smile');
  mixer.update(0.5);
  near(face.morphWeights, [0.5]);
});

test('a mixer names unknown options and bad numbers instead of using them', () => {
  const door = { id: 'door', pos: [0, 0, 0] }, mixer = createAnimationMixer([door]);
  mixer.addClip(createAnimationClip('open', [{ target: 'door', path: 'translation', times: [0, 1], values: [0, 0, 0, 2, 0, 0] }]));
  for (const [act, message] of [
    [() => mixer.play('open', { weight: NaN }), /play: weight must be a finite number, got NaN/], [() => mixer.play('open', { speed: '2' }), /play: speed must be/],
    [() => mixer.crossFadeTo('open', { duration: 1 }), /seconds must be a finite number, got {"duration":1}/], [() => mixer.crossFadeTo('open', 1, { time: NaN }), /crossFadeTo: time/],
    [() => mixer.setWeight('open', undefined), /setWeight: weight/], [() => mixer.setTimeScale('fast'), /setTimeScale: scale/], [() => mixer.update(NaN), /dt must be a finite number/],
    [() => createAnimationMixer([{ id: 'x', position: [1, 2, 3] }]), /target "x" has "position". Use "pos"/], [() => createSkeleton([{ name: 'hip', translation: [0, 1, 0] }]), /joint "hip" has "translation". Use "pos"/],
    [() => createSkeleton([{ name: 'hip' }]).setJointPose('hop', { rot: [0, 1, 0] }), /no joint "hop". Did you mean "hip"/],
    [() => createAnimationClip('c', [{ target: 'door', path: 'pos', times: [0], values: [0, 0, 0] }]), /unsupported path \(expected translation/],
  ]) assert.throws(act, message);
  assert.deepEqual(door.pos, [0, 0, 0]);
  assert.match(warningsOf(() => mixer.play('open', { lop: 'once' })).join(), /"lop" in play options. Did you mean "loop"/);
  assert.match(warningsOf(() => createAnimationMixer({ targets: [door], morphWeigths: [0] })).join(), /"morphWeigths" in createAnimationMixer options/);
});

test('a scene can be animated by the ids of its objects', () => {
  const scene = createScene(), door = scene.add('door', box, {});
  const mixer = createAnimationMixer(scene);
  mixer.addClip(createAnimationClip('open', [{ target: 'door', path: 'translation', times: [0, 1], values: [0, 0, 0, 2, 0, 0] }]));
  mixer.play('open');
  mixer.update(0.5);
  near(at(entryTransform(door).matrix), [1, 0, 0]);
});

test('a picture beside a .gltf file is loaded once, from where the file is', async (t) => {
  const png = Uint8Array.from(Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==', 'base64'));
  const model = JSON.stringify({ asset: { version: '2.0' }, images: [{ uri: 'skin.png' }], textures: [{ source: 0 }], materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }] });
  const asked = [], real = globalThis.fetch;
  t.after(() => { globalThis.fetch = real; });
  globalThis.fetch = async (url) => { asked.push(String(url)); return new Response(String(url).endsWith('.png') ? png : model, { headers: { 'content-type': String(url).endsWith('.png') ? 'image/png' : 'model/gltf+json' } }); };
  const asset = await loadGLB('https://models.test/car/car.gltf');
  assert.deepEqual(asked, ['https://models.test/car/car.gltf', 'https://models.test/car/skin.png']);
  const source = resolveExternalTexSource(asset.scene.materials[0].baseColorTexture, asset.scene);
  assert.deepEqual([source.bytes.length, source.url], [png.length, null]);
});

test('the matrix and mesh of a skinned object give its real place and size, whatever node holds it', () => {
  const b = glbBuilder(), holder = 0.01;
  const joints = b.accessor(new Uint16Array(12), 'VEC4'), weights = b.floats([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 'VEC4');
  // As from Mixamo: the mesh is in metres, its node and its bones stand under a scale that the bind matrix takes out again
  const bind = b.accessor(mat4.fromTRS([0, 0, 0], [0, 0, 0], 1 / holder), 'MAT4');
  const { objects: [object] } = parseGLB(b.finish({
    nodes: [{ scale: [holder, holder, holder], children: [1, 2] }, { mesh: 0, skin: 0 }, { translation: [500, 0, 0] }], skins: [{ joints: [2], inverseBindMatrices: bind }],
    scenes: [{ nodes: [0] }], scene: 0,
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP), JOINTS_0: joints, WEIGHTS_0: weights } }] }],
  }));
  const box = transformBounds(object.mesh.bounds, entryTransform(object).matrix);
  near([...box.min, ...box.max], [5, 0, 0, 6, 1, 0]);
});

test('inverse kinematics refuses a target that is no place and joints that are no chain', () => {
  const leg = () => createSkeleton([{ name: 'hip', parent: -1, pos: [0, 1, 0] }, { name: 'knee', parent: 'hip', pos: [0, -0.4, 0] }, { name: 'foot', parent: 'knee', pos: [0, -0.4, 0] }]);
  for (const bad of [undefined, [NaN, 0, 0], [1, 2], { x: 1, y: 0, z: 0 }]) assert.throws(() => applyTwoBoneIK(leg(), 'hip', 'knee', 'foot', bad), /targetPos must be \[x, y, z\]/);
  assert.throws(() => applyTwoBoneIK(leg(), 'hip', 'knee', 'foot', [0.2, 0.4, 0], [0, NaN, 0]), /polePos must be/);
  assert.throws(() => applyTwoBoneIK(leg(), 'hip', 'foot', 'knee', [0.2, 0.4, 0]), /must hang below/);
  assert.equal(applyTwoBoneIK(leg(), 'hip', 'knee', 'foot', [0.2, 0.4, 0]).reached, true);
});

test('exportGLB writes the pixels behind `image`, and names the material whose picture it cannot read', () => {
  const rgba = new Uint8Array(16).fill(200), used = (baseColorTexture) => ({ objects: [{ id: 'a', mesh: box, material: 'm' }], materials: [{ id: 'm', baseColorTexture }] });
  assert.equal(parseGLB(quietly(() => exportGLB(used({ image: { rgba, width: 2, height: 2 } })))).textures.length, 1);
  for (const [i, picture] of [new Blob([rgba]), { url: 'https://example.com/a.png' }].entries()) {
    const scene = used(picture);
    scene.materials[0].id = scene.objects[0].material = `paint${i}`;
    assert.match(warningsOf(() => exportGLB(scene)).join(), new RegExp(`picture of material "paint${i}" is left out`));
  }
});
