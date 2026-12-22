import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';

function makeFourLamps(shiftX = 0) {
  return [
    { id: 'lamp0', type: 'spot', pos: [-4 + shiftX, 6, 4], dir: [0.3, -1, -0.3], range: 20, intensity: 40, outerCone: 0.6, castShadow: true },
    { id: 'lamp1', type: 'spot', pos: [4, 6, 4], dir: [-0.3, -1, -0.3], range: 20, intensity: 40, outerCone: 0.6, castShadow: true },
    { id: 'lamp2', type: 'spot', pos: [-4, 6, -4], dir: [0.3, -1, 0.3], range: 20, intensity: 40, outerCone: 0.6, castShadow: true },
    { id: 'lamp3', type: 'spot', pos: [4, 6, -4], dir: [-0.3, -1, 0.3], range: 20, intensity: 40, outerCone: 0.6, castShadow: true },
  ];
}

function localShadowPassLabels(calls) {
  const labels = new Set();
  for (const c of calls) {
    if (c.pass?.label?.startsWith('local-shadow-')) labels.add(c.pass.label);
  }
  return [...labels].sort();
}

test('four still shadow-casting lamps with no sun shadow redraw 0 local shadows after the first frame (F12)', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(320, 180));

  const scene = createScene({ sunIntensity: 0, shadowStrength: 0 });
  scene.add('floor', geom.bevelBox(16, 0.5, 16, 0.02, 1), { color: '#777' }, { pos: [0, -0.25, 0] });
  scene.add('pillar', geom.bevelBox(1.5, 3, 1.5, 0.05, 1), { color: '#999' }, { pos: [0, 1.5, 0] });
  for (const l of makeFourLamps()) scene.addLight(l);

  await r.setScene(scene);
  await r.whenTexturesReady();

  const cam = { pos: [0, 5, 12], target: [0, 1, 0], up: [0, 1, 0] };

  // Frame 1: all four local lamp shadows render once; no sun shadow renders.
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(cam, 0.0, { force: true });
  assert.equal(log.errors.length, 0, `unexpected GPU errors on frame 1: ${log.errors.join('; ')}`);
  assert.equal(r._localShadows, 4, 'all 4 shadow-casting lamps should be active');
  assert.equal(log.calls.some((c) => c.pass?.label?.startsWith('sun-shadow-')), false, 'sun shadows must not render when shadowStrength is 0');
  assert.deepEqual(localShadowPassLabels(log.calls), ['local-shadow-0', 'local-shadow-1', 'local-shadow-2', 'local-shadow-3']);
  assert.equal(r._shadowStats.localDraws, 4, 'frame 1 draws all 4 local shadows');
  assert.equal(r._shadowStats.localCacheHits, 0, 'frame 1 has 0 cache hits');

  // Frames 2..6: nothing moved -> 0 local shadow redraws and 4 cache hits per frame!
  for (let f = 1; f <= 5; f++) {
    log.calls.length = 0;
    r.render(cam, f * 0.016, { force: true });
    assert.equal(log.errors.length, 0, `unexpected GPU errors on frame ${f + 1}: ${log.errors.join('; ')}`);
    assert.deepEqual(localShadowPassLabels(log.calls), [], `frame ${f + 1} must redraw 0 local shadows`);
  }
  assert.equal(r._shadowStats.localDraws, 4, 'total localDraws stays 4 across 5 still frames');
  assert.equal(r._shadowStats.localCacheHits, 20, '5 still frames produce 20 local shadow cache hits');

  // Moving a shadow caster invalidates and redraws once, then caches again.
  r.updateTransforms([{ id: 'pillar', pos: [0.5, 1.5, 0] }]);
  log.calls.length = 0;
  r.render(cam, 0.2, { force: true });
  assert.equal(localShadowPassLabels(log.calls).length, 4, 'moving caster redraws all 4 lamps');
  assert.equal(r._shadowStats.localDraws, 8);
  log.calls.length = 0;
  r.render(cam, 0.216, { force: true });
  assert.deepEqual(localShadowPassLabels(log.calls), [], 'frame after caster move reuses cached shadows');
  assert.equal(r._shadowStats.localDraws, 8);

  // Moving one lamp redraws only that lamp, then caches again.
  r.setLights(makeFourLamps(1.0));
  log.calls.length = 0;
  r.render(cam, 0.3, { force: true });
  assert.deepEqual(localShadowPassLabels(log.calls), ['local-shadow-0'], 'moving only lamp0 redraws only local-shadow-0');
  assert.equal(r._shadowStats.localDraws, 9);
  log.calls.length = 0;
  r.render(cam, 0.316, { force: true });
  assert.deepEqual(localShadowPassLabels(log.calls), [], 'frame after lamp move reuses cached shadows');
  assert.equal(r._shadowStats.localDraws, 9);

  // Explicit invalidation (e.g. clip planes / invalidateSunShadow) redraws all 4 once, then caches again.
  r.invalidateSunShadow();
  log.calls.length = 0;
  r.render(cam, 0.4, { force: true });
  assert.equal(localShadowPassLabels(log.calls).length, 4, 'explicit invalidation redraws all 4 lamps');
  assert.equal(r._shadowStats.localDraws, 13);
  log.calls.length = 0;
  r.render(cam, 0.416, { force: true });
  assert.deepEqual(localShadowPassLabels(log.calls), [], 'frame after explicit invalidation reuses cached shadows');
  assert.equal(r._shadowStats.localDraws, 13);

  // Enabling clip planes at night while shOClip compiles asynchronously must NOT falsely latch an empty cache!
  r.setClipPlanes([[0, 1, 0, -1]]);
  assert.equal(r._pipes.use('shOClip'), null, 'shOClip is not compiled yet before first clipped frame');
  log.calls.length = 0;
  r.render(cam, 0.5, { force: true });
  assert.deepEqual(localShadowPassLabels(log.calls), [], 'first clipped frame skips casters while shOClip compiles async');
  await r._pipes.idle();
  assert.ok(r._pipes.use('shOClip'), 'shOClip finished async compile');

  log.calls.length = 0;
  r.render(cam, 0.516, { force: true });
  assert.deepEqual(
    localShadowPassLabels(log.calls),
    ['local-shadow-0', 'local-shadow-1', 'local-shadow-2', 'local-shadow-3'],
    'frame after shOClip compiles must redraw all 4 clipped local shadows',
  );
  log.calls.length = 0;
  r.render(cam, 0.532, { force: true });
  assert.deepEqual(localShadowPassLabels(log.calls), [], 'subsequent clipped night frames reuse cached shadows');

  r.dispose();
});
