// Regressions found in review: what a glTF export writes after edits, and shapes that lost data when moved, joined or laid out.
import test from 'node:test';
import assert from 'node:assert/strict';

import { createAnimationMixer } from '../src/anim/index.mjs';
import { encodePNG, entryTransform, mat4, normalizeMaterial } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { exportGLB, parseGLB } from '../src/gltf/index.mjs';
import { TRIANGLE, UP, channel, fakeViewer, glbBuilder, near, warningsOf } from './helpers/glb.mjs';

const quiet = (fn) => { let out; warningsOf(() => { out = fn(); }); return out; };
const reload = (scene, opts) => quiet(() => parseGLB(exportGLB(scene, opts)));

/** A file with three pictures and one triangle for each material. */
function withMaterials(materials) {
  const b = glbBuilder();
  const images = [1, 2, 3].map((v) => ({ bufferView: b.view(encodePNG(Uint8Array.of(v, 0, 0, 255), 1, 1)), mimeType: 'image/png' }));
  const attributes = { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP), TEXCOORD_0: b.floats([0, 0, 1, 0, 0, 1], 'VEC2') };
  return quiet(() => parseGLB(b.finish({
    images, textures: images.map((_, source) => ({ source })), materials,
    meshes: materials.map((_, material) => ({ primitives: [{ attributes, material }] })),
    nodes: materials.map((_, mesh) => ({ mesh })),
    scenes: [{ nodes: materials.map((_, i) => i) }],
  })));
}

/** The material extensions an export of `asset` writes, with each texture's picture (1, 2 or 3) in place of its index. */
function exportedExtensions(asset, i = 0) {
  const { json, images } = reload(asset);
  const pictures = images.map((img) => [1, 2, 3].find((v) => Buffer.from(encodePNG(Uint8Array.of(v, 0, 0, 255), 1, 1)).equals(Buffer.from(img.bytes))));
  const ext = structuredClone(json.materials[i].extensions ?? {});
  for (const e of Object.values(ext)) for (const [k, v] of Object.entries(e)) if (k.endsWith('Texture')) e[k] = pictures[json.textures[v.index].source];
  return ext;
}

const closeTo = (actual, expected, what) => near([actual].flat(), [expected].flat(), 1e-6, what);

// Every extension the exporter has settings for: what is on the material, a stale copy, and what has to be in the file.
const HANDLED = {
  KHR_materials_transmission: [{ transmission: 0.5 }, { transmissionFactor: 1 }, { transmissionFactor: 0.5 }],
  KHR_materials_ior: [{ ior: 1.2 }, { ior: 1.9 }, { ior: 1.2 }],
  KHR_materials_clearcoat: [{ clearcoat: 0.4, clearcoatRoughness: 0.3 }, { clearcoatFactor: 1, clearcoatRoughnessFactor: 1 }, { clearcoatFactor: 0.4, clearcoatRoughnessFactor: 0.3 }],
  KHR_materials_volume: [
    { transmission: 0.5, thickness: 0.7, absorption: [0, Math.LN2, 0] },
    { thicknessFactor: 9, attenuationDistance: 9, attenuationColor: [0, 0, 1] },
    { thicknessFactor: 0.7, attenuationDistance: 1, attenuationColor: [1, 0.5, 1] },
  ],
  KHR_materials_emissive_strength: [{ emissive: [1, 1, 1], emissiveIntensity: 4 }, { emissiveStrength: 9 }, { emissiveStrength: 4 }],
  KHR_materials_anisotropy: [{ anisotropy: 0.6, anisoAngle: 0.2 }, { anisotropyStrength: 0.1, anisotropyRotation: 1 }, { anisotropyStrength: 0.6, anisotropyRotation: 0.2 }],
  KHR_materials_dispersion: [{ transmission: 0.5, dispersion: 0.3 }, { dispersion: 0.9 }, { dispersion: 0.3 }],
  KHR_materials_sheen: [{ sheenColor: '#00ff00', sheenRoughness: 0.8 }, { sheenColorFactor: [1, 0, 0], sheenRoughnessFactor: 0.1 }, { sheenColorFactor: [0, 1, 0], sheenRoughnessFactor: 0.8 }],
  KHR_materials_iridescence: [
    { iridescence: 0.7, iridescenceIor: 1.8, iridescenceThicknessRange: [200, 300] },
    { iridescenceFactor: 0.1, iridescenceIor: 1.1, iridescenceThicknessMinimum: 1, iridescenceThicknessMaximum: 2 },
    { iridescenceFactor: 0.7, iridescenceIor: 1.8, iridescenceThicknessMinimum: 200, iridescenceThicknessMaximum: 300 },
  ],
  KHR_materials_specular: [{ specularFactor: 0.2, specularColor: [0, 0.5, 1] }, { specularFactor: 0.9, specularColorFactor: [1, 0, 0] }, { specularFactor: 0.2, specularColorFactor: [0, 0.5, 1] }],
};

test('D16: a setting on the material wins over the copy kept in its extensions, for every extension the exporter handles', () => {
  for (const [name, [settings, stale, expected]] of Object.entries(HANDLED)) {
    const mesh = geom.bevelBox(1, 1, 1, 0.05);
    const written = exportedExtensions({ objects: [{ id: 'a', mesh, material: 'm' }], materials: [{ id: 'm', ...settings, extensions: { [name]: stale } }] })[name];
    assert.deepEqual(Object.keys(written).sort(), Object.keys(expected).sort(), name);
    for (const [key, value] of Object.entries(expected)) closeTo(written[key], value, `${name}.${key}`);
  }
});

const IMPORTED = {
  name: 'cloth',
  extensions: {
    KHR_materials_sheen: { sheenColorFactor: [1, 0, 0], sheenRoughnessFactor: 0.2, sheenColorTexture: { index: 0 }, sheenRoughnessTexture: { index: 0 } },
    KHR_materials_specular: { specularFactor: 0.7, specularColorFactor: [1, 0, 0], specularTexture: { index: 1 } },
    KHR_materials_iridescence: { iridescenceFactor: 0.6, iridescenceIor: 1.5, iridescenceTexture: { index: 0 }, iridescenceThicknessTexture: { index: 0 } },
    KHR_materials_clearcoat: { clearcoatFactor: 1, clearcoatTexture: { index: 1 }, clearcoatNormalTexture: { index: 0, scale: 0.6 } },
    KHR_materials_anisotropy: { anisotropyStrength: 0.5, anisotropyTexture: { index: 0 } },
    KHR_materials_volume: { thicknessFactor: 0.4, thicknessTexture: { index: 0 } },
    KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: 0.35 },
    VENDOR_paint: { thicknessFactor: 3, flakes: true },
  },
};
const LIVE_TEXTURES = {
  KHR_materials_sheen: ['sheenColorTexture', 'sheenRoughnessTexture'],
  KHR_materials_iridescence: ['iridescenceTexture', 'iridescenceThicknessTexture'],
  KHR_materials_clearcoat: ['clearcoatNormalTexture'],
  KHR_materials_anisotropy: ['anisotropyTexture'],
  KHR_materials_volume: ['thicknessTexture'],
};

test('D16: edits to an imported material come back out of an export, and what has no setting is kept', () => {
  const asset = withMaterials([IMPORTED]), [m] = asset.materials;
  Object.assign(m, { sheenColor: [0, 1, 0], specularFactor: 0.3, specularColor: [0, 0, 1], iridescence: 0.9, iridescenceIor: 1.9 });
  for (const key of Object.values(LIVE_TEXTURES).flat()) m[key] = { ...m[key], index: 2 };
  const written = exportedExtensions(asset);
  near(written.KHR_materials_sheen.sheenColorFactor, [0, 1, 0]);
  assert.equal(written.KHR_materials_sheen.sheenRoughnessFactor, 0.2);
  assert.equal(written.KHR_materials_specular.specularFactor, 0.3);
  near(written.KHR_materials_specular.specularColorFactor, [0, 0, 1]);
  assert.equal(written.KHR_materials_iridescence.iridescenceFactor, 0.9);
  assert.equal(written.KHR_materials_iridescence.iridescenceIor, 1.9);
  for (const [name, keys] of Object.entries(LIVE_TEXTURES)) for (const key of keys) assert.equal(written[name][key], 3, `${name}.${key} is the new picture`);
  // Nothing on a material stands for these.
  assert.equal(written.KHR_materials_specular.specularTexture, 2);
  assert.equal(written.KHR_materials_clearcoat.clearcoatTexture, 2);
  assert.equal(written.KHR_materials_diffuse_transmission.diffuseTransmissionFactor, 0.35);
  assert.deepEqual(written.VENDOR_paint, { thicknessFactor: 3, flakes: true });
  assert.equal(reload(asset).materials[0].clearcoatNormalTexture.scale, 0.6);
});

test('D16: what is switched off on an imported material stays off in an export', () => {
  const asset = withMaterials([IMPORTED]), [m] = asset.materials;
  Object.assign(m, { sheenColor: [0, 0, 0], sheenRoughness: 0, specularFactor: 1, specularColor: [1, 1, 1], iridescence: 0, anisotropy: 0, clearcoat: 0, thickness: 0 });
  for (const key of Object.values(LIVE_TEXTURES).flat()) m[key] = null;
  const written = exportedExtensions(asset);
  assert.deepEqual(Object.keys(written).sort(), ['KHR_materials_clearcoat', 'KHR_materials_diffuse_transmission', 'KHR_materials_specular', 'VENDOR_paint']);
  assert.deepEqual(written.KHR_materials_specular, { specularTexture: 2 });
  assert.deepEqual(written.KHR_materials_clearcoat, { clearcoatTexture: 2 });
});

const byHand = (settings) => ({ objects: [{ id: 'a', mesh: geom.bevelBox(1, 1, 1, 0.05), material: 'm' }], materials: [{ id: 'm', ...settings }] });

/** Checks that a clip that moves `member` of a material to `end` gives the same picture before and after an export. */
function fadeSurvives(material, member, end) {
  const pointer = `/materials/0/${member}`, start = member.split('/').reduce((at, key) => at?.[key], material);
  const b = glbBuilder(), values = [start, end].flat(), type = Array.isArray(end) ? 'VEC3' : 'SCALAR';
  const input = b.floats([0, 1], 'SCALAR'), output = b.floats(values, type);
  const asset = quiet(() => parseGLB(b.finish({
    materials: [{ name: 'm', ...material }],
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, material: 0 }] }],
    nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }],
    animations: [{ name: 'fade', samplers: [{ input, output }], channels: [{ sampler: 0, target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer } } } }] }],
  })));
  const back = reload(asset);
  assert.notEqual(member.split('/').reduce((at, key) => at?.[key], back.json.materials[0]), undefined, `${pointer} is in the file`);
  const [before, after] = [asset, back].map((a) => {
    const mixer = createAnimationMixer(a);
    mixer.play('fade', { loop: false });
    mixer.update(0.75);
    return normalizeMaterial(a.materials[0]);
  });
  for (const [key, value] of Object.entries(before)) {
    if (typeof value === 'number' || Array.isArray(value)) near([after[key]].flat(), [value].flat(), 1e-4, `${key} while ${pointer} moves`);
  }
}

test('D16: an extension that a clip fades in is exported with its other settings', () => {
  const iridescence = { iridescenceFactor: 0, iridescenceIor: 1.8, iridescenceThicknessMinimum: 200, iridescenceThicknessMaximum: 300 };
  fadeSurvives({ extensions: { KHR_materials_iridescence: iridescence } }, 'extensions/KHR_materials_iridescence/iridescenceFactor', 1);
  fadeSurvives({ extensions: { KHR_materials_sheen: { sheenColorFactor: [0, 0, 0], sheenRoughnessFactor: 0 } } }, 'extensions/KHR_materials_sheen/sheenColorFactor', [1, 0, 0]);
  fadeSurvives({ extensions: { KHR_materials_specular: { specularFactor: 1 } } }, 'extensions/KHR_materials_specular/specularFactor', 0);
});

test('Extra: clearcoat, anisotropy, glass, the index of refraction and glow survive an export when a clip fades them in', () => {
  const volume = { KHR_materials_volume: { thicknessFactor: 0.7, attenuationColor: [1, 0.4, 1], attenuationDistance: 2 } };
  fadeSurvives({ extensions: { KHR_materials_clearcoat: { clearcoatFactor: 0, clearcoatRoughnessFactor: 0.3 } } }, 'extensions/KHR_materials_clearcoat/clearcoatFactor', 1);
  fadeSurvives({ extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0, anisotropyRotation: 0.4 } } }, 'extensions/KHR_materials_anisotropy/anisotropyStrength', 1);
  fadeSurvives({ extensions: { KHR_materials_transmission: { transmissionFactor: 0 }, ...volume } }, 'extensions/KHR_materials_transmission/transmissionFactor', 1);
  fadeSurvives({ extensions: { KHR_materials_transmission: { transmissionFactor: 1 }, ...volume, KHR_materials_dispersion: { dispersion: 0 } } }, 'extensions/KHR_materials_dispersion/dispersion', 0.2);
  fadeSurvives({ extensions: { KHR_materials_ior: { ior: 1.5 } } }, 'extensions/KHR_materials_ior/ior', 2);
  // The colour and the strength of a glow stay apart when one of them moves, also from black and from zero.
  const glow = (emissiveFactor, emissiveStrength) => ({ emissiveFactor, extensions: { KHR_materials_emissive_strength: { emissiveStrength } } });
  for (const strength of [0, 1, 3]) fadeSurvives(glow([0.5, 0.25, 0], strength), 'extensions/KHR_materials_emissive_strength/emissiveStrength', 6);
  fadeSurvives(glow([0.1, 0.1, 0.1], 5), 'emissiveFactor', [1, 0.5, 0]);
});

test('D16: a clip that fades a material to glass ends on the same thickness, tint and dispersion after an export', () => {
  const pointer = '/materials/0/extensions/KHR_materials_transmission/transmissionFactor';
  const fade = { name: 'fade', duration: 1, tracks: [], pointerTracks: [{ pointer, path: 'pointer', interpolation: 'LINEAR', times: Float32Array.of(0, 1), values: Float32Array.of(0, 1), stride: 1 }] };
  const atEnd = (scene) => {
    const mixer = createAnimationMixer(scene);
    if (!scene.nodes) mixer.addClip(fade);
    mixer.play('fade', { loop: false });
    mixer.update(1);
    return normalizeMaterial(scene.materials[0]);
  };
  // What the material leaves open gets a default, which is another one for glass.
  for (const settings of [{}, { transmission: 0 }, { thickness: 0.4 }, { absorption: [1, 0.2, 0] }, { dispersion: 0.1, thickness: 0 }, { thickness: 0.4, absorption: [0, 0, 0], dispersion: 0 }]) {
    const scene = () => ({ ...byHand({ roughness: 0.1, ...settings }), animations: [fade] });
    const back = reload(scene()), before = atEnd(scene()), after = atEnd(back);
    assert.equal(back.json.materials[0].extensions.KHR_materials_transmission.transmissionFactor, 0);
    for (const key of ['transmission', 'thickness', 'absorption', 'dispersion', 'roughness']) closeTo(after[key], before[key], `${key} with ${JSON.stringify(settings)}`);
  }
  // Without the clip there is nothing to write.
  assert.deepEqual(exportedExtensions(byHand({ roughness: 0.1 })), {});
});

test('D16: a setting deleted from an imported material does not come back from the copy kept at import', () => {
  const asset = withMaterials([IMPORTED]), [m] = asset.materials;
  delete m.sheenColor;
  for (const key of Object.values(LIVE_TEXTURES).flat()) delete m[key];
  let written = exportedExtensions(asset);
  assert.deepEqual(written.KHR_materials_sheen, { sheenColorFactor: [0, 0, 0], sheenRoughnessFactor: 0.2 });
  for (const [name, keys] of Object.entries(LIVE_TEXTURES)) for (const key of keys) assert.equal(written[name][key], undefined, `${name}.${key}`);
  // Nothing on a material stands for these, so they are not deleted.
  assert.equal(written.KHR_materials_specular.specularTexture, 2);
  assert.equal(written.KHR_materials_clearcoat.clearcoatTexture, 2);
  // What the user put in the copy is not from the import.
  m.extensions.KHR_materials_sheen.sheenColorTexture = { index: 2 };
  written = exportedExtensions(asset);
  assert.equal(written.KHR_materials_sheen.sheenColorTexture, 3);
});

test('D16: volume and dispersion are exported from the settings of a material without transmission', () => {
  const exported = (settings) => exportedExtensions(byHand(settings));
  const volume = { thicknessFactor: 0.7, attenuationColor: [1, 0.5, 1], attenuationDistance: 1 };
  const written = exported({ thickness: 0.7, absorption: [0, Math.LN2, 0], extensions: { KHR_materials_volume: volume } }).KHR_materials_volume;
  for (const [key, value] of Object.entries(volume)) closeTo(written[key], value, key);
  assert.deepEqual(exported({ dispersion: 0.2, extensions: { KHR_materials_dispersion: { dispersion: 0.2 } } }).KHR_materials_dispersion, { dispersion: 0.2 });
});

test('D16: an extension written by hand keeps the members that the material has no setting for', () => {
  const exported = (settings) => exportedExtensions(byHand(settings));
  assert.deepEqual(
    exported({ clearcoatRoughness: 0.3, extensions: { KHR_materials_clearcoat: { clearcoatFactor: 1, clearcoatRoughnessFactor: 0.9 } } }).KHR_materials_clearcoat,
    { clearcoatFactor: 1, clearcoatRoughnessFactor: 0.3 },
  );
  assert.deepEqual(
    exported({ clearcoat: 0.5, extensions: { KHR_materials_clearcoat: { clearcoatFactor: 1, clearcoatRoughnessFactor: 0.9 } } }).KHR_materials_clearcoat,
    { clearcoatFactor: 0.5, clearcoatRoughnessFactor: 0.9 },
  );
});

test('D16: the specular colour of a specular-glossiness extension is not taken for the setting specularFactor', () => {
  const specGloss = { diffuseFactor: [1, 0, 0, 1], specularFactor: [0.2, 0.2, 0.2], glossinessFactor: 0.7 };
  const written = exportedExtensions(byHand({ specularFactor: 0.5, extensions: { KHR_materials_pbrSpecularGlossiness: specGloss } }));
  assert.deepEqual(written.KHR_materials_pbrSpecularGlossiness, specGloss);
});

test('Extra: an imported volume without transmission is exported again', () => {
  const asset = withMaterials([{ extensions: {
    KHR_materials_volume: { thicknessFactor: 0.7, attenuationColor: [1, 0.4, 1], attenuationDistance: 1 },
    KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: 0.5 },
  } }]);
  const written = exportedExtensions(asset).KHR_materials_volume;
  closeTo(written.thicknessFactor, 0.7, 'thicknessFactor');
  closeTo(written.attenuationColor, [1, 0.4, 1], 'attenuationColor');
});

/** A file of triangles: node i has the primitives, children and extensions of `nodes[i]`. */
function withNodes(nodes, extra = {}) {
  const b = glbBuilder();
  const attributes = { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) };
  const childOf = new Set(nodes.flatMap((n) => n.children ?? []));
  const { material = {}, ...rest } = extra;
  return quiet(() => parseGLB(b.finish({
    meshes: nodes.map(({ primitives = 1 }) => ({ primitives: Array.from({ length: primitives }, () => ({ attributes, ...material })) })),
    nodes: nodes.map(({ primitives, ...n }, mesh) => (primitives === 0 ? n : { ...n, mesh })),
    scenes: [{ nodes: nodes.map((_, i) => i).filter((i) => !childOf.has(i)) }],
    ...rest,
  })));
}
const HIDDEN = { extensions: { KHR_node_visibility: { visible: false } } };
const visibility = (asset) => Object.fromEntries(asset.scene.objects.map((o) => [o.id, o.visible]));

test('D17: an object hidden in an imported scene is exported hidden, and nothing else with it', () => {
  const alone = withNodes([{ name: 'a' }]);
  alone.scene.objects[0].visible = false;
  const back = reload(alone, { includeHidden: true });
  assert.deepEqual(visibility(back), { a: false });
  assert.equal(back.nodes.length, 1);

  // glTF hides a whole branch, so a parent with a child, and half of a mesh, need more than a flag on their node.
  const family = withNodes([{ name: 'parent', children: [1], translation: [1, 2, 3] }, { name: 'child' }, { name: 'pair', primitives: 2 }]);
  const hide = (id) => { family.scene.objects.find((o) => o.id === id).visible = false; };
  hide('parent');
  hide('pair_p1');
  const again = reload(family, { includeHidden: true }).scene.objects;
  assert.equal(again.length, 4);
  assert.deepEqual(again.filter((o) => o.visible === false).map((o) => o.id).sort(), ['pair_p1', 'parent']);
  near(entryTransform(again.find((o) => o.id === 'parent')).matrix.slice(12, 15), [1, 2, 3]);

  // A lamp on the same node keeps shining.
  const lamp = withNodes([{ name: 'a', extensions: { KHR_lights_punctual: { light: 0 } } }], { extensions: { KHR_lights_punctual: { lights: [{ type: 'point', name: 'lamp' }] } } });
  lamp.scene.objects[0].visible = false;
  const lit = reload(lamp, { includeHidden: true });
  assert.deepEqual(visibility(lit), { a: false });
  assert.notEqual(lit.lights[0].enabled, false);
});

test('D17: an object shown again after import is exported visible, and the rest of its hidden branch stays hidden', () => {
  const asset = withNodes([{ name: 'group', primitives: 0, children: [1, 2], ...HIDDEN }, { name: 'a' }, { name: 'b' }]);
  assert.deepEqual(visibility(asset), { a: false, b: false });
  assert.deepEqual(visibility(reload(asset, { includeHidden: true })), { a: false, b: false });
  asset.scene.objects[0].visible = true;
  assert.deepEqual(visibility(reload(asset)), { a: true });
  assert.deepEqual(visibility(reload(asset, { includeHidden: true })), { a: true, b: false });
});

/** The morph weights each object of `asset` gets when its clip "smile" is played for `time` seconds. */
function weightsAt(asset, time) {
  const viewer = fakeViewer(), mixer = createAnimationMixer(asset);
  mixer.play('smile', { loop: false });
  mixer.update(time, viewer);
  return Object.fromEntries(asset.objects.map((o) => [o.id, viewer.calls.morphs.get(o.id)]));
}

/** A node "face" at rest at 0.25, whose weight a clip takes from 0 to 1 in a second. */
function smiling(primitives, asPointer = false) {
  const b = glbBuilder(), animation = { name: 'smile', samplers: [], channels: [] };
  const attributes = { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, targets = [{ POSITION: b.floats([0, 0, 1, 0, 0, 1, 0, 0, 1]) }];
  channel(b, animation, 0, 'weights', [0, 1]);
  if (asPointer) animation.channels[0].target = { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/nodes/0/weights' } } };
  return quiet(() => parseGLB(b.finish({
    meshes: [{ primitives: Array.from({ length: primitives }, () => ({ attributes, targets })) }],
    nodes: [{ name: 'face', mesh: 0, weights: [0.25] }], animations: [animation], scenes: [{ nodes: [0] }],
  })));
}

test('D17: a morph clip also moves the part of a mesh that is exported hidden', () => {
  for (const asPointer of [false, true]) {
    const asset = smiling(2, asPointer);
    asset.objects[1].visible = false;
    weightsAt(asset, 1); // the pose of the moment is not the one at rest
    const back = reload(asset, { includeHidden: true });
    assert.deepEqual(back.objects.map((o) => [o.visible, [...o.morphWeights]]), [[true, [0.25]], [false, [0.25]]]);
    assert.deepEqual(Object.values(weightsAt(back, 0.5)), [[0.5], [0.5]]);
  }
});

test('Extra: a morph clip still moves an object that was moved before the export', () => {
  for (const asPointer of [false, true]) {
    const asset = smiling(1, asPointer);
    asset.objects[0].transform = { matrix: mat4.fromTRS([1, 0, 0], [0, 0, 0]) };
    const back = reload(asset);
    assert.deepEqual(Object.values(weightsAt(back, 0.5)), [[0.5]]);
    near(entryTransform(back.objects[0]).matrix.slice(12, 15), [1, 0, 0]);
    // glTF allows weights only on a node with a mesh.
    for (const { target } of back.json.animations[0].channels) {
      const node = target.node ?? target.extensions.KHR_animation_pointer.pointer.split('/')[2];
      assert.notEqual(back.json.nodes[node].mesh, undefined);
    }
  }
});

test('D17: a moved object is exported with its own morph weights, also when a clip animates them', () => {
  for (const clip of [true, false]) {
    for (const [own, expected] of [[[0.7], [0.7]], [null, undefined], [undefined, undefined], [[], undefined]]) {
      const asset = smiling(1), [face] = asset.objects;
      if (!clip) asset.scene.animations = [];
      if (own === undefined) delete face.morphWeights;
      else face.morphWeights = own;
      face.transform = { matrix: mat4.fromTRS([1, 0, 0], [0, 0, 0]) };
      const { json } = reload(asset), node = json.nodes.find((n) => n.mesh !== undefined);
      assert.equal(node.weights?.length, expected?.length, `weights ${own}, ${clip ? 'with' : 'without'} a clip`);
      if (expected) near(node.weights, expected);
    }
  }
  // One that is only hidden beside something shown goes with its node: the other half of a mesh, or a lamp.
  const hidden = (primitives, clip) => {
    const asset = smiling(primitives);
    if (!clip) asset.scene.animations = [];
    if (primitives === 1) asset.scene.lights = [{ type: 'point', name: 'lamp', pos: [0, 0, 0], nodeIndex: 0 }];
    Object.assign(asset.objects.at(-1), { visible: false, morphWeights: [0.7] });
    const back = reload(asset, { includeHidden: true });
    assert.equal(back.nodes.filter((n) => n.name !== 'lamp').length, 2, 'the hidden object has a node of its own');
    return back.objects.map((o) => o.morphWeights[0]);
  };
  near(hidden(2, true), [0.25, 0.25]);
  near(hidden(2, false), [0.25, 0.25]);
  near(hidden(1, true), [0.25]);
  near(hidden(1, false), [0.7]);
});

const VARIANTS = {
  materials: [{ name: 'a' }, { name: 'b' }, { name: 'c' }],
  extensions: { KHR_materials_variants: { variants: [{ name: 'red' }, { name: 'blue' }] } },
  material: { material: 0, extensions: { KHR_materials_variants: { mappings: [{ material: 1, variants: [0] }, { material: 2, variants: [1] }] } } },
};

test('D18: an export made while a material variant is on keeps the default material', () => {
  const defaultOf = (asset) => {
    const back = reload(asset);
    back.applyMaterialVariant('red');
    assert.equal(back.objects[0].material.name, 'b', 'the variants are still there');
    back.applyMaterialVariant(null);
    return back.objects[0].material.name;
  };
  const asset = withNodes([{ name: 'shoe' }], VARIANTS), [shoe] = asset.objects;
  asset.applyMaterialVariant('red');
  assert.equal(defaultOf(asset), 'a');
  asset.applyMaterialVariant('blue');
  assert.equal(defaultOf(asset), 'a');

  // A material put on by hand is the choice of the user, also when it is that of another variant.
  shoe.material = asset.materials[1];
  assert.equal(defaultOf(asset), 'b');
  asset.applyMaterialVariant(null);
  assert.equal(defaultOf(asset), 'a');
  shoe.material = asset.materials[2];
  assert.equal(defaultOf(asset), 'c');
});

test('D18: an instanced mesh keeps its default material too', () => {
  const b = glbBuilder();
  const asset = quiet(() => parseGLB(b.finish({
    materials: VARIANTS.materials, extensions: VARIANTS.extensions,
    meshes: [{ primitives: [{ attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP) }, ...VARIANTS.material }] }],
    nodes: [{ name: 'field', mesh: 0, extensions: { EXT_mesh_gpu_instancing: { attributes: { TRANSLATION: b.floats([0, 0, 0, 5, 0, 0]) } } } }],
    scenes: [{ nodes: [0] }],
  })));
  asset.applyMaterialVariant('red');
  assert.equal(asset.scatterLayers[0].material.name, 'b');
  const { json } = reload(asset);
  assert.equal(json.materials[json.meshes[0].primitives[0].material].name, 'a');
});

test('D18: variant mappings that cannot be used are left out of an export, with a warning', () => {
  const good = { materialIndex: 1, variants: [0] };
  const said = warningsOf(() => {
    for (const [variantMappings, kept] of [[[{ materialIndex: 1 }], undefined], [[null, good], [{ material: 1, variants: [0] }]], [{}, undefined]]) {
      const scene = byHand({});
      Object.assign(scene.objects[0], { variantMappings, activeVariant: 0 });
      scene.materials.push({ id: 'n' });
      const { json } = parseGLB(exportGLB({ ...scene, materialVariants: [{ name: 'red' }] }));
      assert.deepEqual(json.meshes[0].primitives[0].extensions?.KHR_materials_variants.mappings, kept);
      assert.equal(json.meshes[0].primitives[0].material, 0);
    }
  });
  assert.match(said.join(), /an entry of variantMappings is left out/);
});

test('D19: leaving out a skin without joints does not shift the skins after it', () => {
  const mesh = {
    positions: Float32Array.from(TRIANGLE), normals: Float32Array.from(UP), indices: Uint32Array.of(0, 1, 2),
    joints: new Uint16Array(12), weights: Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0),
  };
  const joint = (name) => ({ name, pos: [0, 0, 0], inverseBindMatrix: mat4.identity() });
  const objects = [{ id: 'none', mesh, skinIndex: 0 }, { id: 'arm', mesh, skinIndex: 1 }, { id: 'leg', mesh, skinIndex: 2 }];
  let glb;
  const said = warningsOf(() => { glb = exportGLB({ objects, skins: [{ joints: [] }, { name: 'armRig', joints: [joint('armBone')] }, { name: 'legRig', joints: [joint('legBone')] }] }); });
  const { json } = quiet(() => parseGLB(glb));
  const skinOf = (name) => json.skins[json.nodes.find((n) => n.name === name).skin]?.name;
  assert.deepEqual(json.skins.map((s) => s.name), ['armRig', 'legRig']);
  assert.deepEqual([skinOf('arm'), skinOf('leg')], ['armRig', 'legRig']);
  assert.equal(json.nodes.find((n) => n.name === 'none').skin, undefined);
  assert.match(said.join(), /"none" uses skin 0, which has no joints/);
});

/** A triangle whose vertex 1 moves by `d` and turns its normal by `n`, as sparse (CSR) and as dense morph data. */
const sparse = (d, n) => ({ morphOffsets: Uint32Array.of(0, 0, 1, 1), morphTargetIds: Uint32Array.of(0), morphPosDeltas: Float32Array.from(d), morphNormDeltas: Float32Array.from(n) });
const dense = (d, n) => ({ morphTargets: [{ positions: Float32Array.of(0, 0, 0, ...d, 0, 0, 0), normals: Float32Array.of(0, 0, 0, ...n, 0, 0, 0) }] });
const still = () => ({ positions: Float32Array.from(TRIANGLE), normals: Float32Array.from(UP), uvs: new Float32Array(6), attributes: new Float32Array(12), indices: Uint32Array.of(0, 1, 2) });

test('D25: transformMesh turns sparse morph deltas the way it turns dense ones', () => {
  const quarter = geom.transformMesh({ ...still(), ...sparse([1, 0, 0], [0, 0.5, 0]) }, mat4.fromTRS([4, 5, 6], [0, 0, Math.PI / 2]));
  near(quarter.morphPosDeltas, [0, 1, 0]);
  near(quarter.morphNormDeltas, [-0.5, 0, 0]);

  const d = [0.3, -0.7, 0.2], n = [0.1, 0.4, -0.3];
  for (const matrix of [mat4.fromTRS([1, 2, 3], [0.4, 0.2, 1], [2, 0.5, 3]), mat4.fromTRS([0, 0, 0], [0.3, 0, 0.9], [-1, 2, 1])]) {
    const source = { ...still(), ...sparse(d, n) };
    const out = geom.transformMesh(source, matrix), [target] = geom.transformMesh({ ...still(), ...dense(d, n) }, matrix).morphTargets;
    near(out.morphPosDeltas, target.positions.slice(3, 6));
    near(out.morphNormDeltas, target.normals.slice(3, 6));
    near(source.morphPosDeltas, d, 1e-6, 'the source is not changed');
  }
});

test('D26: mergeMeshes keeps the weights and names of dense morph targets', () => {
  const part = (weights, extra = {}) => ({ ...still(), ...dense([1, 0, 0], [0, 0, 0]), ...(weights ? { morphWeights: weights } : {}), ...extra });
  const merged = geom.mergeMeshes([part([0.5], { morphTargetNames: ['smile'] }), part([0.5], { morphTargetNames: ['smile'] })]);
  assert.deepEqual([...(merged.morphWeights ?? [])], [0.5]);
  assert.deepEqual(merged.morphTargetNames, ['smile']);
  // Weights that differ: those of the first mesh that has any, the same as for sparse morphs.
  near(geom.mergeMeshes([part(null), part([0.25]), part([0.75])]).morphWeights, [0.25]);
  const csr = (w) => ({ ...still(), ...sparse([1, 0, 0], [0, 0, 0]), ...(w ? { morphWeights: w } : {}) });
  near(geom.mergeMeshes([csr(null), csr([0.25]), csr([0.75])]).morphWeights, [0.25]);
  assert.equal(geom.mergeMeshes([part(null), part(null)]).morphWeights, undefined);
  // Without targets there is nothing to weigh.
  assert.equal(quiet(() => geom.mergeMeshes([part([0.5]), still()])).morphWeights, undefined);
});

test('D27: MeshBuilder works out the normals and UVs that addVertex() was not given', () => {
  const b = new geom.MeshBuilder();
  const first = geom.sphere(1);
  b.addMesh(first);
  const at = [[0, 0, 5], [1, 0, 5], [0, 1, 5]].map((p) => b.addVertex(...p));
  b.addTriangle(...at);
  b.addVertex(0, 0, 6, 1, 0, 0, 0.25, 0.75); // given, so it stays
  b.addMesh({ positions: Float32Array.of(0, 0, 7, 0, 1, 7, 0, 0, 8), indices: Uint32Array.of(0, 1, 2) });
  const out = b.build(), from = at[0];
  assert.deepEqual(out.normals.slice(0, from * 3), first.normals);
  assert.deepEqual(out.uvs.slice(0, from * 2), first.uvs);
  near(out.normals.slice(from * 3), [0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]);
  const uv = [...out.uvs.slice(from * 2, from * 2 + 6)];
  assert.ok(uv[2] > uv[0] && uv[5] !== uv[1], `the triangle has a picture laid on it, got UVs ${uv}`);
  near(out.uvs.slice(from * 2 + 6, from * 2 + 8), [0.25, 0.75]);

  // A triangle may join vertices with a normal to vertices without one, in any order.
  const mixed = new geom.MeshBuilder();
  mixed.addVertex(0, 0, 0);
  mixed.addVertex(1, 0, 0, 0, 0, 1);
  mixed.addVertex(0, 1, 0);
  mixed.addTriangle(0, 1, 2);
  near(mixed.build().normals, UP);
});

test('D28: trailing spaces do not move a line of text3D', () => {
  const span = (text, align) => { const { min, max } = geom.text3D(text, { align }).bounds; return [min[0], max[0]]; };
  for (const align of ['left', 'center', 'right']) {
    near(span('HI    ', align), span('HI', align), 1e-6, align);
    near(span('HI \t\nHELLO', align), span('HI\nHELLO', align), 1e-6, align);
  }
  // Spaces in front of and between letters still take room.
  const width = ([a, b]) => b - a;
  assert.ok(width(span('H I', 'center')) > width(span('HI', 'center')));
  assert.ok(span('  HI', 'left')[0] > span('HI', 'left')[0]);
});
