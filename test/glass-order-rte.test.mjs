import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';

function transparentDrawOrder(calls, matchEntry) {
  const out = [];
  for (const c of calls) {
    if (c.pass?.label !== 'hdr-transparent' || c.kind !== 'drawIndexed') continue;
    const frag = c.pipeline?.d?.fragment?.entryPoint ?? '';
    if (matchEntry && !matchEntry(frag)) continue;
    const [count, instances = 1, , , firstInstance = 0] = c.args;
    if (!count || !instances) continue;
    const instRes = c.groups[1]?.entries?.find((e) => e.binding === 0)?.resource;
    if (!instRes?.buffer) continue;
    const off = (instRes.offset ?? 0) + firstInstance * 64;
    const u32 = new Uint32Array(instRes.buffer.mem.slice(off, off + 64).buffer);
    out.push(u32[15]); // pickId
  }
  return out;
}

function makePickMap(renderer) {
  const map = new Map();
  for (const rec of renderer._world.records) map.set(rec.pickId, rec.id);
  return map;
}

test('glass, blend, and overlay panes sort back-to-front far from origin in both view directions (F11)', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(320, 180));

  const paneMesh = geom.bevelBox(2, 2, 0.05, 0.01, 1);
  const scene = createScene();
  const zCoords = [595, 600, 605];

  for (const z of zCoords) {
    scene.add(`glass-${z}`, paneMesh, { color: '#88ccff', transmission: 0.9, roughness: 0.05 }, { pos: [0, 1, z] });
    scene.add(`blend-${z}`, paneMesh, { color: '#ff8844', opacity: 0.5, blending: 'premultiplied', roughness: 0.4 }, { pos: [4, 1, z] });
    scene.add(`overlay-${z}`, paneMesh, { color: '#66ff88', opacity: 0.5, depthTest: false, roughness: 0.4 }, { pos: [-4, 1, z], renderOrder: 1 });
  }

  await r.setScene(scene);
  assert.equal(r._world.lists.glass.length, 3, 'three glass items in lists.glass');
  assert.equal(r._world.lists.blend.length, 3, 'three blend items in lists.blend');
  assert.equal(r._world.lists.overlay.length, 3, 'three overlay items in lists.overlay');

  const camBack = { pos: [0, 1, 615], target: [0, 1, 600], up: [0, 1, 0] };
  const camAway = { pos: [0, 1, 585], target: [0, 1, 600], up: [0, 1, 0] };
  for (let i = 0; i < 3; i++) {
    r.render(camBack, 0, { force: true });
    await r.whenTexturesReady();
    await new Promise((done) => setTimeout(done, 1));
  }

  const pickToId = makePickMap(r);
  const renderAndCollect = (cam) => {
    log.calls.length = 0;
    log.errors.length = 0;
    r.render(cam, 0, { force: true });
    assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
    assert.equal(r._rteActive, true, 'RTE floating origin should be active at z ~ 600');
    const glassFront = transparentDrawOrder(log.calls, (e) => e === 'fs_glass_front').map((id) => pickToId.get(id));
    const glassBack = transparentDrawOrder(log.calls, (e) => e === 'fs_glass_back').map((id) => pickToId.get(id));
    const blendDraws = transparentDrawOrder(log.calls, (e) => e === 'fs_pbr_blend').map((id) => pickToId.get(id));
    return {
      glassFront,
      glassBack,
      blend: blendDraws.filter((id) => id?.startsWith('blend-')),
      overlay: blendDraws.filter((id) => id?.startsWith('overlay-')),
    };
  };

  // Camera at z = 615 looking back toward the origin (-Z): farthest pane is z = 595, nearest is z = 605.
  const lookingBack = renderAndCollect(camBack);
  assert.deepEqual(lookingBack.glassFront, ['glass-595', 'glass-600', 'glass-605'], 'glass front back-to-front looking toward origin');
  assert.deepEqual(lookingBack.glassBack, ['glass-595', 'glass-600', 'glass-605'], 'glass back back-to-front looking toward origin');
  assert.deepEqual(lookingBack.blend, ['blend-595', 'blend-600', 'blend-605'], 'blend back-to-front looking toward origin');
  assert.deepEqual(lookingBack.overlay, ['overlay-595', 'overlay-600', 'overlay-605'], 'overlay back-to-front looking toward origin');

  // Camera at z = 585 looking away from the origin (+Z): farthest pane is z = 605, nearest is z = 595.
  const lookingAway = renderAndCollect(camAway);
  assert.deepEqual(lookingAway.glassFront, ['glass-605', 'glass-600', 'glass-595'], 'glass front back-to-front looking away from origin');
  assert.deepEqual(lookingAway.glassBack, ['glass-605', 'glass-600', 'glass-595'], 'glass back back-to-front looking away from origin');
  assert.deepEqual(lookingAway.blend, ['blend-605', 'blend-600', 'blend-595'], 'blend back-to-front looking away from origin');
  assert.deepEqual(lookingAway.overlay, ['overlay-605', 'overlay-600', 'overlay-595'], 'overlay back-to-front looking away from origin');

  r.dispose();
});
