import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';

const CAM = { pos: [0, 3, 10], target: [0, 0, 0], fovY: 48 };

function makePlainScene(id = 'box') {
  const sc = createScene();
  sc.add(id, geom.bevelBox(1, 1, 1, 0), { color: '#9aa4b2', roughness: 0.5 }, { pos: [0, 0.5, 0] });
  return sc;
}

function makeRichScene() {
  const sc = makePlainScene('rich-box');
  sc.addAreaLight({ id: 'al-scene-a', type: 'rect', pos: [0, 3, 0], width: 2, height: 1, intensity: 12 });
  sc.addDecal({ id: 'decal-scene-a', pos: [0, 0.05, 0], halfExtents: [0.5, 0.1, 0.5], color: [0.2, 0.3, 0.4] });
  sc.setStyle({ mode: 'toon', bands: 3, outlineWidth: 2 });
  return sc;
}

async function flushExt(r, expectActive = false) {
  if (r._extLoading) await r._extLoading;
  for (let i = 0; i < 40; i++) {
    await new Promise((res) => setTimeout(res, 10));
    if (!expectActive || (r._ext?.state?.areaLights && r._ext?.state?.decals && r._ext?.state?.style)) break;
  }
  await r._pipes?.idle?.();
}

test('1.3a: setScene(sceneB) clears areaLights, decals, and style set by sceneA', async () => {
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  try {
    await r.setScene(makeRichScene());
    await flushExt(r, true);
    r.render(CAM, 0.1, { force: true });
    assert.equal(r._ext?.state?.areaLights?.count, 1, 'scene A activates its area light');
    assert.equal(r._ext?.state?.decals?.count, 1, 'scene A activates its decal');
    assert.ok(r._ext?.state?.style, 'scene A activates its toon style');

    await r.setScene(makePlainScene('scene-b'));
    await flushExt(r);
    r.render(CAM, 0.2, { force: true });

    assert.equal(r._ext?.state?.areaLights?.count ?? 0, 0, 'scene B must not inherit scene A areaLights');
    assert.equal(r._ext?.state?.decals?.count ?? 0, 0, 'scene B must not inherit scene A decals');
    assert.equal(Boolean(r._ext?.state?.style), false, 'scene B must not inherit scene A style');
    assert.equal(r._live.ext.has('areaLights'), false, 'areaLights cleared from _live.ext');
    assert.equal(r._live.ext.has('decals'), false, 'decals cleared from _live.ext');
    assert.equal(r._live.ext.has('style'), false, 'style cleared from _live.ext');
    assert.deepEqual(log.errors, [], 'zero WebGPU errors across scene switch');
  } finally {
    r.dispose();
  }
});

test('1.3b: start-up options (areaLights, decals, style, reflectionProbes) survive first setScene and are restored after a scene override', async () => {
  install();
  log.errors.length = 0;
  const initAreaLights = [{ id: 'init-al', type: 'disk', pos: [0, 4, 0], radius: 1, intensity: 8 }];
  const initDecals = [{ id: 'init-decal', pos: [0, 0.05, 0], halfExtents: [0.4, 0.1, 0.4], color: [0.6, 0.2, 0.2] }];
  const initStyle = { mode: 'toon', bands: 4, outlineWidth: 1.5 };
  const initProbes = [{ id: 'init-probe', center: [0, 1, 0], boxMin: [-4, -1, -4], boxMax: [4, 4, 4] }];

  const r = new WebGpuCinemaRenderer({
    msaa: 1, ssao: false, ssgi: false, shadows: false,
    areaLights: initAreaLights,
    decals: initDecals,
    style: initStyle,
    reflectionProbes: initProbes,
  });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  await flushExt(r);

  // First setScene with a plain scene must keep every start-up option
  await r.setScene(makePlainScene('plain-1'));
  await flushExt(r);
  r.render(CAM, 0.1, { force: true });

  assert.equal(r._ext?.state?.areaLights?.count, 1, 'start-up areaLights survive first setScene');
  assert.equal(r._ext?.state?.areaLights?.lights?.[0]?.id, 'init-al');
  assert.equal(r._ext?.state?.decals?.count, 1, 'start-up decals survive first setScene');
  assert.ok(r._ext?.state?.decals?.getDecal('init-decal'), 'start-up decal id preserved');
  assert.ok(r._ext?.state?.style, 'start-up style survives first setScene');
  assert.equal(r._live.ext.get('style')?.bands, 4, 'start-up style bands preserved');
  assert.equal(r._ext?.state?.reflectionProbes?.count, 1, 'start-up reflectionProbes survive first setScene');
  assert.ok(r._ext?.state?.reflectionProbes?.descs?.has('init-probe'), 'start-up probe id preserved');

  // Switch to scene A that overrides areaLights, decals, and style
  await r.setScene(makeRichScene());
  await flushExt(r);
  r.render(CAM, 0.2, { force: true });

  assert.equal(r._ext?.state?.areaLights?.lights?.[0]?.id, 'al-scene-a', 'scene A overrides areaLights');
  assert.ok(r._ext?.state?.decals?.getDecal('decal-scene-a'), 'scene A overrides decals');
  assert.equal(r._live.ext.get('style')?.bands, 3, 'scene A overrides style');
  assert.equal(r._ext?.state?.reflectionProbes?.count, 1, 'reflectionProbes survive scene A override');

  // Switch to plain scene B -> must restore start-up options and keep reflectionProbes
  await r.setScene(makePlainScene('plain-2'));
  await flushExt(r);
  r.render(CAM, 0.3, { force: true });

  assert.equal(r._ext?.state?.areaLights?.count, 1, 'start-up areaLights restored after scene A');
  assert.equal(r._ext?.state?.areaLights?.lights?.[0]?.id, 'init-al', 'restored areaLight matches start-up option');
  assert.equal(r._ext?.state?.decals?.count, 1, 'start-up decals restored after scene A');
  assert.ok(r._ext?.state?.decals?.getDecal('init-decal'), 'restored decal matches start-up option');
  assert.ok(r._ext?.state?.style, 'start-up style restored after scene A');
  assert.equal(r._live.ext.get('style')?.bands, 4, 'restored style matches start-up option');
  assert.equal(r._ext?.state?.reflectionProbes?.count, 1, 'reflectionProbes never cleared on scene switch');
  assert.ok(r._ext?.state?.reflectionProbes?.descs?.has('init-probe'));
  assert.deepEqual(log.errors, [], 'zero WebGPU errors');

  r.dispose();
});

test('1.3c: imperative renderer settings not set by previous scene and reflectionProbes are never cleared by setScene', async () => {
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  await r.setScene(makePlainScene('first'));
  await r.setReflectionProbes([{ id: 'user-probe', center: [0, 1, 0], boxMin: [-3, -1, -3], boxMax: [3, 3, 3] }]);
  await r.setAreaLights([{ id: 'user-al', type: 'rect', pos: [0, 3, 0], width: 1, height: 1, intensity: 5 }]);
  await r.setDecals([{ id: 'user-decal', pos: [0, 0.05, 0], halfExtents: [0.3, 0.1, 0.3] }]);
  await r.setStyle({ mode: 'toon', bands: 5, outlineWidth: 1 });
  await flushExt(r);

  // Switching from plain scene ('first', which set none of these) keeps all imperative settings
  await r.setScene(makePlainScene('second'));
  await flushExt(r);
  assert.equal(r._ext?.state?.reflectionProbes?.count, 1, 'imperative reflectionProbes survive setScene');
  assert.equal(r._ext?.state?.areaLights?.lights?.[0]?.id, 'user-al', 'imperative areaLights survive setScene');
  assert.ok(r._ext?.state?.decals?.getDecal('user-decal'), 'imperative decals survive setScene');
  assert.equal(r._live.ext.get('style')?.bands, 5, 'imperative style survives setScene');

  // Now switch to a scene that ONLY sets decals, then back to a plain scene: only decals reset
  const decalOnlyScene = makePlainScene('decal-only');
  decalOnlyScene.addDecal({ id: 'scene-decal', pos: [1, 0.05, 0], halfExtents: [0.4, 0.1, 0.4] });
  await r.setScene(decalOnlyScene);
  await flushExt(r);
  assert.ok(r._ext?.state?.decals?.getDecal('scene-decal'), 'decal-only scene sets decals');
  assert.equal(r._ext?.state?.areaLights?.lights?.[0]?.id, 'user-al', 'areaLights untouched by decal-only scene');
  assert.equal(r._live.ext.get('style')?.bands, 5, 'style untouched by decal-only scene');

  await r.setScene(makePlainScene('third'));
  await flushExt(r);
  assert.equal(r._ext?.state?.decals?.count ?? 0, 0, 'scene-owned decals cleared when switching to plain scene');
  assert.equal(r._ext?.state?.areaLights?.lights?.[0]?.id, 'user-al', 'imperative areaLights still preserved');
  assert.equal(r._live.ext.get('style')?.bands, 5, 'imperative style still preserved');
  assert.equal(r._ext?.state?.reflectionProbes?.count, 1, 'reflectionProbes never cleared');
  assert.deepEqual(log.errors, [], 'zero WebGPU errors');

  r.dispose();
});
