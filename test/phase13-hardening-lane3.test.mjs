// Wave 12 Lane 3 hardening unit tests:
// - KHR_animation_pointer runtime evaluation & procedural morphWeights auto-upload
// - rain / snow / embers / dust GPU particle presets (all 11 presets)
// - scene.addSkin() & scene.skins
// - normalizeMaterial() sheen / iridescence / anisotropyTexture / thicknessTexture / per-slot UV transforms
// - lintScene() valid UNBAKED_STATIC_FIELD recommendation (no removed bakeProceduralMaterialArrays)
import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, cylinder, defineMaterial } from '../src/index.mjs';
import { normalizeMaterial } from '../src/core/index.mjs';
import { createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import { createParticleSystem } from '../src/fx/index.mjs';
import { lintScene } from '../src/agent/index.mjs';

test('Wave 12 Lane 3: KHR_animation_pointer evaluates material, UV transform, light, and visibility tracks live', () => {
  const mat0 = {
    id: 'mat0',
    color: [0.2, 0.2, 0.2],
    metallic: 0.1,
    roughness: 0.8,
    emissive: [0, 0, 0],
    emissiveIntensity: 1,
    transmission: 0,
    sheenColor: [0, 0, 0],
    sheenRoughness: 0,
    iridescence: 0,
    iridescenceIor: 1.3,
    iridescenceThicknessRange: [100, 400],
    baseColorTexture: { index: 0, uvOffset: [0, 0], uvScale: [1, 1], uvRotation: 0 },
    normalTexture: { index: 1, uvOffset: [0, 0], uvScale: [1, 1], uvRotation: 0 },
  };
  const light0 = { id: 'l0', type: 'point', pos: [0, 2, 0], color: [1, 1, 1], intensity: 10 };
  const obj0 = { id: 'box0', nodeIndex: 0, visible: true, mesh: cylinder(0.2, 0.2, 0.4, 8) };
  const model = {
    nodes: [{ index: 0, name: 'box0', parent: -1, children: [], translation: [0, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1], localMatrix: new Float32Array(16), worldMatrix: new Float32Array(16), visible: true }],
    objects: [obj0],
    materials: [mat0],
    lights: [light0],
    skins: [],
    animations: [{
      name: 'ptrClip',
      duration: 1.0,
      tracks: [],
      pointerTracks: [
        { pointer: '/materials/0/pbrMetallicRoughness/baseColorFactor', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([0.2, 0.2, 0.2, 1, 0.8, 0.4, 0.2, 1]), stride: 4 },
        { pointer: '/materials/0/pbrMetallicRoughness/metallicFactor', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([0.1, 0.9]), stride: 1 },
        { pointer: '/materials/0/pbrMetallicRoughness/baseColorTexture/extensions/KHR_texture_transform/offset', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([0, 0, 0.5, 0.25]), stride: 2 },
        { pointer: '/materials/0/normalTexture/extensions/KHR_texture_transform/rotation', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([0, 1.0]), stride: 1 },
        { pointer: '/materials/0/extensions/KHR_materials_emissive_strength/emissiveStrength', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([1, 5]), stride: 1 },
        { pointer: '/materials/0/extensions/KHR_materials_sheen/sheenRoughnessFactor', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([0, 0.8]), stride: 1 },
        { pointer: '/materials/0/extensions/KHR_materials_iridescence/iridescenceFactor', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([0, 1.0]), stride: 1 },
        { pointer: '/lights/0/intensity', path: 'pointer', interpolation: 'LINEAR', times: new Float32Array([0, 1]), values: new Float32Array([10, 50]), stride: 1 },
        { pointer: '/nodes/0/extensions/KHR_node_visibility/visible', path: 'pointer', interpolation: 'STEP', times: new Float32Array([0, 0.4]), values: new Float32Array([1, 0]), stride: 1 },
      ],
    }],
  };

  const mixer = createAnimationMixer(model);
  mixer.play('ptrClip');
  const matPatches = [];
  const lightUpdates = [];
  const visUpdates = [];
  const fakeViewer = {
    updateTransform() {},
    updateSkinMatrices() {},
    updateMorphWeights() {},
    updateMaterial(ref, patch) { matPatches.push({ ref, patch }); },
    updateLights(idx, patch) { lightUpdates.push({ idx, patch }); },
    setVisible(id, vis) { visUpdates.push({ id, vis }); },
  };

  mixer.update(0.5, fakeViewer);
  assert.equal(matPatches.length, 1, 'batched into one updateMaterial call per material');
  assert.equal(matPatches[0].ref, 'mat0');
  assert.ok(Math.abs(mat0.color[0] - 0.5) < 1e-4);
  assert.ok(Math.abs(mat0.metallic - 0.5) < 1e-4);
  assert.ok(Math.abs(mat0.uvOffset[0] - 0.25) < 1e-4);
  assert.ok(Math.abs(mat0.baseColorTexture.uvOffset[0] - 0.25) < 1e-4);
  assert.ok(Math.abs(mat0.normalTexture.uvRotation - 0.5) < 1e-4);
  assert.ok(Math.abs(mat0.emissiveIntensity - 3.0) < 1e-4);
  assert.ok(Math.abs(mat0.sheenRoughness - 0.4) < 1e-4);
  assert.ok(Math.abs(mat0.iridescence - 0.5) < 1e-4);
  assert.equal(lightUpdates.length, 1);
  assert.ok(Math.abs(light0.intensity - 30) < 1e-4);
  assert.equal(visUpdates.length, 1);
  assert.equal(visUpdates[0].id, 'box0');
  assert.equal(visUpdates[0].vis, false);
});

test('Wave 12 Lane 3: scene.addSkin() and procedural morphWeights auto-upload in createAnimationMixer()', () => {
  const scene = createScene({ preset: 'studio' });
  assert.ok(Array.isArray(scene.skins) && scene.skins.length === 0);

  const mesh = {
    ...cylinder(0.2, 0.2, 1, 8),
    morphTargets: [{ positions: new Float32Array(cylinder(0.2, 0.2, 1, 8).positions.length) }],
  };
  const skel0 = createSkeleton([{ name: 'root', parent: -1 }, { name: 'tip', parent: 0, pos: [0, 0.5, 0] }]);
  const skel1 = createSkeleton([{ name: 'root', parent: -1 }, { name: 'tip', parent: 0, pos: [0, 0.5, 0] }]);
  const idx0 = scene.addSkin(skel0);
  const idx1 = scene.addSkin(skel1);
  assert.equal(idx0, 0);
  assert.equal(idx1, 1);
  assert.equal(scene.addSkin(skel1), 1, 'idempotent on duplicate skin');
  assert.equal(skel1.skinIndex, 1, 'addSkin updates Skeleton.skinIndex automatically');

  const obj1 = scene.add('char-1', mesh, { id: 'm1', color: '#cccccc' }, { skinIndex: idx1, morphWeights: [0] });
  const clip = createAnimationClip('pulse', [
    { target: 'tip', path: 'rotation', times: [0, 1], values: [0, 0, 0, 1, 0, 0, Math.sin(0.3), Math.cos(0.3)] },
    { target: 'char-1', path: 'weights', times: [0, 1], values: [0, 0.8] },
  ]);
  const mixer = createAnimationMixer({ skeleton: skel1, targets: [obj1], morphTarget: obj1 });
  mixer.addClip(clip);
  mixer.play('pulse');

  const uploadedSkins = [];
  const uploadedMorphs = [];
  const fakeViewer = {
    updateTransform() {},
    updateSkinMatrices(idx, mats) { uploadedSkins.push({ idx, len: mats.length }); },
    updateMorphWeights(id, w) { uploadedMorphs.push({ id, w: Array.from(w) }); },
  };
  mixer.update(0.5, fakeViewer);
  assert.equal(uploadedSkins.length, 1);
  assert.equal(uploadedSkins[0].idx, 1);
  assert.equal(uploadedMorphs.length, 1);
  assert.equal(uploadedMorphs[0].id, 'char-1');
  assert.ok(Math.abs(uploadedMorphs[0].w[0] - 0.4) < 1e-4);
});

test('Wave 12 Lane 3: all 11 GPU particle presets (including rain, snow, embers, dust) construct cleanly', () => {
  const presets = ['sparks', 'fireflies', 'fountain', 'smoke', 'aurora', 'mist', 'marineSnow', 'rain', 'snow', 'embers', 'dust'];
  for (const preset of presets) {
    const sys = createParticleSystem(null, { preset, count: 256 });
    const st = sys.getState();
    assert.equal(st.preset, preset);
    assert.ok(sys.wgsl.compute.includes('mode == 5u'), 'WGSL includes rain mode');
    assert.ok(sys.wgsl.render.includes('mode == 6u'), 'WGSL includes snow mode');
    if (preset === 'rain') {
      assert.equal(st.mode, 5);
      assert.ok(st.speedMin >= 10, 'rain spawns already at falling terminal speed');
      assert.ok(st.stretch >= 10, 'rain is velocity-stretched');
      assert.ok(st.gravity[1] < -10);
      assert.equal(st.depthFade, false, 'rain skips per-pixel depthFade textureLoad');
    }
    if (preset === 'snow') {
      assert.equal(st.mode, 6);
      assert.ok(st.gravity[1] < 0 && st.gravity[1] > -2);
      assert.ok(st.nearFadeEnd > st.nearFadeStart);
    }
    if (preset === 'embers') {
      assert.equal(st.blend, 'additive');
      assert.ok(st.gravity[1] > 0, 'embers rise buoyantly');
    }
    if (preset === 'dust') {
      assert.equal(st.blend, 'alpha');
      assert.ok(st.nearFadeEnd > st.nearFadeStart);
    }
    sys.dispose();
  }
});

test('Wave 12 Lane 3: normalizeMaterial passes through sheen, iridescence, specular, and extra texture slots without warnings', () => {
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  let norm;
  try {
    const texA = { index: 0, uvOffset: [0.1, 0.2], uvScale: [2, 3], uvRotation: 0.5 };
    const texB = { index: 1, uvOffset: [0, 0], uvScale: [7, 7], uvRotation: 0 };
    norm = normalizeMaterial({
      id: 'khr-full',
      color: '#d97757',
      sheenColor: [0.9, 0.3, 0.1],
      sheenRoughness: 0.75,
      sheenColorTexture: { index: 2 },
      sheenRoughnessTexture: { index: 3 },
      iridescence: 0.85,
      iridescenceIor: 1.8,
      iridescenceThicknessRange: [200, 450],
      iridescenceTexture: { index: 4 },
      iridescenceThicknessTexture: { index: 5 },
      anisotropy: 0.8,
      anisotropyTexture: { index: 6 },
      thickness: 0.5,
      thicknessTexture: { index: 7 },
      clearcoat: 0.4,
      clearcoatNormalTexture: { index: 8 },
      specularFactor: 0.7,
      specularColor: [0.9, 0.95, 1.0],
      baseColorTexture: texA,
      normalTexture: texB,
    });
  } finally {
    console.warn = origWarn;
  }
  assert.deepEqual(warns, [], `unexpected warnings: ${warns.join('\n')}`);
  assert.deepEqual(norm.sheenColor, [0.9, 0.3, 0.1]);
  assert.equal(norm.sheenRoughness, 0.75);
  assert.equal(norm.iridescence, 0.85);
  assert.equal(norm.iridescenceIor, 1.8);
  assert.deepEqual(norm.iridescenceThicknessRange, [200, 450]);
  assert.equal(norm.specularFactor, 0.7);
  assert.deepEqual(norm.specularColor, [0.9, 0.95, 1.0]);
  assert.deepEqual(norm.baseColorTexture.uvScale, [2, 3]);
  assert.deepEqual(norm.normalTexture.uvScale, [7, 7]);
  assert.equal(norm.anisotropyTexture.index, 6);
  assert.equal(norm.thicknessTexture.index, 7);
  assert.equal(norm.clearcoatNormalTexture.index, 8);
});

test('Wave 12 Lane 3: lintScene UNBAKED_STATIC_FIELD never recommends unexported bakeProceduralMaterialArrays()', () => {
  const scene = createScene({ preset: 'studio' });
  const heavyMat = defineMaterial(({ pos, fbm, ridged, voronoi, mix, color }) => {
    const a = fbm(pos.mul(2), 6).add(ridged(pos.mul(4), 6)).add(voronoi(pos.mul(3))).add(fbm(pos.mul(8), 6));
    return { color: mix(color('#333333'), color('#999999'), a.clamp(0, 1)), roughness: 0.5, metallic: 0 };
  }, { id: 'heavy' });
  scene.add('slab', cylinder(1, 1, 0.2, 8), heavyMat, { pos: [0, 0.1, 0], isGround: true });
  const report = lintScene(scene, { hoistThreshold: 1 });
  const hits = report.diagnostics.filter((d) => d.code === 'UNBAKED_STATIC_FIELD');
  assert.ok(hits.length > 0, 'expected UNBAKED_STATIC_FIELD hint');
  for (const h of hits) {
    const advice = String(h.fixHint ?? '');
    assert.ok(!advice.includes('bakeProceduralMaterialArrays'), `stale fix string: ${advice}`);
    assert.ok(advice.includes('extraFieldMaterials'), `expected actionable extraFieldMaterials guidance: ${advice}`);
  }
});
