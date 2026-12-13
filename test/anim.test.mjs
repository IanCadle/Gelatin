// Animation: whole imported models, skeletons, plain targets, clip checks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { entryTransform, eulerToQuat, mat4 } from '../src/core/index.mjs';
import { createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import { parseGLB } from '../src/gltf/index.mjs';
import { TRIANGLE, UP, channel, fakeViewer, glbBuilder, near, warningsOf } from './helpers/glb.mjs';
import { skinPositions } from './helpers/rig.mjs';

const HALF = Math.SQRT1_2;
const at = (m) => [m[12], m[13], m[14]];
const apply = (m, p) => mat4.transformPoint(m, p);

// A hub that turns, a blade on it, and a fixed base. Nothing has a skeleton.
function fan() {
  const b = glbBuilder();
  const mesh = { primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) } }] };
  const spin = { name: 'Spin', channels: [], samplers: [] };
  channel(b, spin, 0, 'rotation', [0, 0, 0, 1, 0, 0, 1, 0]);
  const slide = { name: 'Slide', channels: [], samplers: [] };
  channel(b, slide, 0, 'translation', [0, 0, 0, 0, 4, 0]);
  return b.finish({
    scenes: [{ nodes: [0, 2] }],
    nodes: [
      { name: 'hub', mesh: 0, children: [1], translation: [0, 2, 0] },
      { name: 'blade', mesh: 0, translation: [3, 0, 0] },
      { name: 'base', mesh: 0, translation: [0, -1, 0] },
    ],
    meshes: [mesh],
    animations: [spin, slide],
  });
}

test('a clip moves rigid parts and their children, in the scene and in the viewer', () => {
  const asset = parseGLB(fan());
  const viewer = fakeViewer();
  const mixer = createAnimationMixer(asset);
  assert.deepEqual(mixer.clipNames, ['Spin', 'Slide']);
  mixer.play('Spin', { loop: 'once' });
  mixer.update(0.5, viewer); // a quarter turn: the blade is now above the hub

  const blade = asset.objects.find((o) => o.id === 'blade');
  near(at(entryTransform(blade).matrix), [0, 5, 0], 1e-5, 'blade matrix');
  near(blade.transform.pos, [0, 5, 0], 1e-5, 'blade transform');
  near(at(viewer.calls.transforms.get('blade')), [0, 5, 0], 1e-5, 'blade on screen');
  near(eulerToQuat(...asset.objects.find((o) => o.id === 'hub').transform.rot), [0, 0, HALF, HALF], 1e-5, 'hub turn');

  // The node hierarchy, not the clip alone, decides where a part is.
  mixer.setRootMatrix(mat4.fromTRS([10, 0, 0]));
  mixer.update(0, viewer);
  near(at(entryTransform(blade).matrix), [10, 5, 0], 1e-5, 'moved model');
  near(at(entryTransform(asset.objects.find((o) => o.id === 'base')).matrix), [10, -1, 0], 1e-5, 'part without a track');

  const before = viewer.calls.count;
  mixer.update(0, viewer);
  assert.equal(viewer.calls.count, before, 'nothing moved, so nothing is sent');
});

test('clips blend with each other and with the rest pose', () => {
  const asset = parseGLB(fan());
  const mixer = createAnimationMixer(asset.scene);
  mixer.play('Slide', { loop: 'once', weight: 0.5 });
  mixer.update(1);
  near(at(entryTransform(asset.objects[0]).matrix), [0, 3, 0], 1e-5, 'half of y 4 and half of the rest y 2');
});

// One skin used by two meshes under different nodes. glTF ignores where those nodes are.
function skinned() {
  const b = glbBuilder();
  const positions = b.floats(TRIANGLE), normals = b.floats(UP);
  const joints = b.accessor(new Uint16Array(12), 'VEC4');
  const weights = b.floats([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 'VEC4');
  const primitive = { attributes: { POSITION: positions, NORMAL: normals, JOINTS_0: joints, WEIGHTS_0: weights } };
  const walk = { name: 'Walk', channels: [], samplers: [] };
  channel(b, walk, 2, 'translation', [0, 1, 0, 0, 5, 0]);
  return b.finish({
    scenes: [{ nodes: [0, 1, 2] }],
    nodes: [
      { name: 'body', mesh: 0, skin: 0, translation: [7, 0, 0], scale: [2, 2, 2] },
      { name: 'hat', mesh: 0, skin: 0, translation: [0, 0, 9] },
      { name: 'bone', translation: [0, 1, 0] },
    ],
    meshes: [{ primitives: [primitive] }],
    skins: [{ joints: [2], inverseBindMatrices: b.floats(mat4.fromTRS([0, -1, 0]), 'MAT4') }],
    animations: [walk],
  });
}

test('every mesh of a shared skin follows the joints, wherever its node is', () => {
  const asset = parseGLB(skinned());
  const viewer = fakeViewer();
  const mixer = createAnimationMixer(asset);
  const where = (obj) => apply(entryTransform(obj).matrix, skinPositions(obj.mesh, asset.skins[0].jointMatrices).slice(0, 3));
  for (const obj of asset.objects) near(where(obj), [0, 0, 0], 1e-5, `${obj.id} at rest`);
  mixer.play('Walk', { loop: 'once' });
  mixer.update(1, viewer);
  for (const obj of asset.objects) near(where(obj), [0, 4, 0], 1e-5, `${obj.id} after walking`);
  near(viewer.calls.skins.get(0), asset.skins[0].jointMatrices, 0, 'matrices on screen');

  // The same pose from the skin alone, without the model.
  const alone = createAnimationMixer(createSkeleton(asset.skins[0]));
  alone.addClip(asset.animations[0]);
  alone.play('Walk', { loop: 'once' });
  near(alone.update(1).jointMatrices, asset.skins[0].jointMatrices, 1e-5, 'skeleton pose');
});

test('each object gets the morph weights of its own node', () => {
  const b = glbBuilder();
  const positions = b.floats(TRIANGLE), normals = b.floats(UP), delta = b.floats([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const face = { weights: [0.25], primitives: [{ attributes: { POSITION: positions, NORMAL: normals }, targets: [{ POSITION: delta }] }] };
  const smile = { name: 'Smile', channels: [], samplers: [] };
  channel(b, smile, 0, 'weights', [0, 1]);
  const asset = parseGLB(b.finish({ nodes: [{ name: 'a', mesh: 0 }, { name: 'b', mesh: 0 }], meshes: [face], animations: [smile] }));
  const viewer = fakeViewer();
  const mixer = createAnimationMixer(asset);
  mixer.play('Smile', { loop: 'once' });
  mixer.update(0.5, viewer);
  near(asset.objects[0].morphWeights, [0.5]);
  near(asset.objects[1].morphWeights, [0.25]);
  near(viewer.calls.morphs.get('a'), [0.5]);
  assert.equal(viewer.calls.morphs.has('b'), false);
});

test('a clip that matches only partly says so and names the nearest target', () => {
  const clip = createAnimationClip('Wave', [
    { target: 'arm', path: 'translation', times: [0], values: [1, 0, 0] },
    { target: 'hnad', path: 'translation', times: [0], values: [1, 0, 0] },
  ]);
  const mixer = createAnimationMixer(createSkeleton([{ name: 'arm' }, { name: 'hand', parent: 'arm' }]));
  const said = warningsOf(() => mixer.addClip(clip));
  assert.equal(said.length, 1);
  assert.match(said[0], /"Wave" bound 1\/2 tracks.*"hnad".*Did you mean "hand"/);
  assert.throws(() => mixer.play('Wvae'), /"Wvae".*Did you mean "Wave"/);

  // The old recipe, with only the first skin, cannot move the rest of a model.
  const asset = parseGLB(fan());
  const partial = createAnimationMixer(createSkeleton([{ name: 'elsewhere' }]));
  assert.match(warningsOf(() => partial.addClip(asset.animations[0]))[0], /bound 0\/1 tracks.*createAnimationMixer\(asset\)/);
});

test('lights and instanced layers on a moving node are reported, since the mixer leaves them in place', () => {
  const b = glbBuilder();
  const go = { name: 'Go', channels: [], samplers: [] };
  channel(b, go, 0, 'translation', [0, 0, 0, 1, 0, 0]);
  const glb = b.finish({
    extensionsUsed: ['KHR_lights_punctual'],
    extensions: { KHR_lights_punctual: { lights: [{ name: 'lamp', type: 'point' }] } },
    nodes: [{ name: 'arm', children: [1] }, { name: 'lampNode', extensions: { KHR_lights_punctual: { light: 0 } } }],
    scenes: [{ nodes: [0] }],
    animations: [go],
  });
  const said = warningsOf(() => createAnimationMixer(parseGLB(glb)));
  assert.equal(said.filter((m) => /"Go".*light "lamp"/.test(m)).length, 1);
});

test('tiny models keep their shape: inverses do not fall back to identity', () => {
  const scale = 1e-5;
  const skeleton = createSkeleton([{ name: 'root', scale: [scale, scale, scale] }, { name: 'tip', parent: 'root', pos: [0, 1, 0] }]);
  for (let j = 0; j < 2; j++) near(skeleton.jointMatrices.subarray(j * 16, j * 16 + 16), mat4.identity(), 1e-4, `joint ${j} at rest`);
});

test('skeletons reject parents that do not exist', () => {
  assert.throws(() => createSkeleton([{ name: 'spine' }, { name: 'head', parent: 'spnie' }]), /"head".*"spnie".*Did you mean "spine"/);
  assert.throws(() => createSkeleton([{ name: 'spine', parent: 4 }]), /"spine".*4/);
});

test('clips with bad data are rejected when they are made', () => {
  const clip = (track) => () => createAnimationClip('C', [{ target: 'n', path: 'translation', times: [0, 1], values: [0, 0, 0, 1, 1, 1], ...track }]);
  assert.doesNotThrow(clip({}));
  assert.throws(clip({ path: 'colour' }), /"n" colour.*unsupported path/);
  assert.throws(clip({ interpolation: 'SMOOTH' }), /unsupported interpolation/);
  assert.throws(clip({ values: [0, 0, 0] }), /3 values for 2 keyframes/);
  assert.throws(clip({ times: [1, 0] }), /keyframe 1/);
  assert.throws(clip({ values: [0, 0, 0, 1, NaN, 1] }), /non-finite/);
});

test('tracks are plain data, so a copied or edited clip still plays', () => {
  const clip = createAnimationClip('Turn', [{ target: 'door', path: 'rotation', times: [0, 1], values: [0, 0, 0, 1, 0, 1, 0, 0] }]);
  const copy = { ...clip, tracks: structuredClone(clip.tracks) };
  const door = { id: 'door', pos: [0, 0, 0], quat: [0, 0, 0, 1] };
  const mixer = createAnimationMixer([door]);
  mixer.addClip(copy);
  mixer.play('Turn', { loop: 'once' });
  mixer.update(0.5);
  near(door.quat, [0, HALF, 0, HALF]);
  copy.tracks[0].interpolation = 'STEP';
  mixer.update(0);
  near(door.quat, [0, 0, 0, 1], 1e-5, 'after switching to steps');
});

test('objects without a track are left alone', () => {
  const a = { id: 'a', pos: [0, 0, 0] }, b = { id: 'b', pos: [1, 2, 3] };
  const mixer = createAnimationMixer({ targets: [a, b] });
  mixer.addClip(createAnimationClip('m', [{ target: 'a', path: 'translation', times: [0], values: [5, 0, 0] }]));
  mixer.play('m');
  mixer.update(0);
  near(a.pos, [5, 0, 0]);
  assert.deepEqual(b, { id: 'b', pos: [1, 2, 3] });
});
