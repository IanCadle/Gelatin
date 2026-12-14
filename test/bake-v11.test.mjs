// v1.1.0 .g4pack bake/load warning & guard tests (fieldGraph stripping, includeGeometry: false, clodAssets guard).
import test from 'node:test';
import assert from 'node:assert/strict';

import { bakeSceneSnapshot, loadSceneSnapshot } from '../src/bake/public.mjs';
import { createScene } from '../src/core/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { bevelBox, sphere } from '../src/geom/index.mjs';

function captureWarnings(fn) {
  const said = [];
  const orig = console.warn;
  console.warn = (...args) => said.push(args.map(String).join(' '));
  return Promise.resolve()
    .then(fn)
    .then(
      (value) => { console.warn = orig; return { value, said }; },
      (err) => { console.warn = orig; throw err; },
    );
}

test('bake v1.1.0: bakeSceneSnapshot warns explicitly when procedural fieldGraph is stripped', async () => {
  const scene = createScene({ preset: 'studio' });
  const procMat = defineMaterial(({ pos, fbm, vec3 }) => ({
    color: vec3(fbm(pos), 0.4, 0.2),
    roughness: 0.6,
  }), { id: 'proc_rock_v11' });
  scene.add('rock', bevelBox(1, 1, 1, 0.05), procMat);

  const { value: baked, said } = await captureWarnings(() => bakeSceneSnapshot(scene));
  assert.ok(Array.isArray(baked.warnings) && baked.warnings.length >= 1, 'Expected bake warnings array');
  assert.ok(
    baked.warnings.some((w) => /fieldGraph/i.test(w) && /proc_rock_v11/.test(w)),
    `Expected fieldGraph strip warning naming proc_rock_v11, got: ${JSON.stringify(baked.warnings)}`,
  );
  assert.ok(said.some((w) => /fieldGraph/i.test(w)), 'Expected console.warn for stripped fieldGraph');
  assert.ok(baked.manifest.materials[0].bakedFieldMeta, 'Expected bakedFieldMeta preserved');
});

test('bake v1.1.0: includeGeometry: false warns on both bake and load (with and without meshlets)', async () => {
  const scene = createScene({ preset: 'studio' });
  scene.add('orb', sphere(0.5, 16, 12), { id: 'm', color: '#4488cc' });

  // Case 1: includeGeometry: false without meshlets -> unrenderable snap.scene warning
  const { value: bakedNoGeom, said: bakeWarn1 } = await captureWarnings(() =>
    bakeSceneSnapshot(scene, { includeGeometry: false, meshlets: false }),
  );
  assert.ok(bakedNoGeom.warnings.some((w) => /includeGeometry is false/i.test(w)));
  assert.ok(bakeWarn1.some((w) => /includeGeometry is false/i.test(w)));

  const { value: loadedNoGeom, said: loadWarn1 } = await captureWarnings(() =>
    loadSceneSnapshot(bakedNoGeom.bytes),
  );
  assert.ok(loadedNoGeom.warnings.some((w) => /includeGeometry: false/i.test(w)));
  assert.ok(loadWarn1.some((w) => /includeGeometry: false/i.test(w)));

  // Case 2: includeGeometry: false WITH meshlets -> warns that snap.clodAssets must be attached via attachMeshletRuntime()
  const { value: bakedMeshlets } = await captureWarnings(() =>
    bakeSceneSnapshot(scene, { includeGeometry: false, meshlets: true }),
  );
  assert.ok(bakedMeshlets.warnings.some((w) => /attachMeshletRuntime/i.test(w)));

  const { value: loadedMeshlets } = await captureWarnings(() =>
    loadSceneSnapshot(bakedMeshlets.bytes),
  );
  assert.ok(loadedMeshlets.clodAssets.length === 1);
  assert.ok(loadedMeshlets.warnings.some((w) => /attachMeshletRuntime/i.test(w)));
  assert.equal(loadedMeshlets.scene.clodAssets.length, 1);
});
