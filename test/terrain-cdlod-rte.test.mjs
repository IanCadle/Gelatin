import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { createFloatingOrigin } from '../src/world/index.mjs';
import { createCdlodTerrain } from '../src/world/terrain-cdlod.mjs';

function readPostGpuPos(calls, renderer, id) {
  let targetPickId = -1;
  for (const rec of renderer._world.records) {
    if (rec.id === id) { targetPickId = rec.pickId; break; }
  }
  assert.ok(targetPickId >= 0, `post "${id}" must exist in renderer world`);
  for (const c of calls) {
    if (c.kind !== 'drawIndexed') continue;
    const vs = c.pipeline?.d?.vertex?.entryPoint ?? '';
    if (!vs.startsWith('vs_pbr')) continue;
    const instRes = c.groups[1]?.entries?.find((e) => e.binding === 0)?.resource;
    if (!instRes?.buffer) continue;
    const [, instances = 1, , , firstInstance = 0] = c.args;
    for (let i = 0; i < instances; i++) {
      const off = (instRes.offset ?? 0) + (firstInstance + i) * 64;
      const slice = instRes.buffer.mem.slice(off, off + 64).buffer;
      const u32 = new Uint32Array(slice);
      if (u32[15] === targetPickId) {
        const f32 = new Float32Array(slice);
        return [f32[3], f32[7], f32[11]];
      }
    }
  }
  return null;
}

function readTerrainGroundGpuPos(calls, terrain, worldX, worldZ) {
  const draw = calls.find((c) => c.kind === 'drawIndexed' && c.pipeline?.d?.vertex?.entryPoint === 'vs_terrain');
  assert.ok(draw, 'terrain render pass (vs_terrain) must draw');
  const patchRes = draw.groups[1]?.entries?.find((e) => e.binding === 1)?.resource;
  assert.ok(patchRes?.buffer, 'terrain patch storage buffer must be bound');
  const count = draw.args[1] ?? 0;
  const f32 = new Float32Array(patchRes.buffer.mem.slice(patchRes.offset ?? 0, (patchRes.offset ?? 0) + count * 48).buffer);
  const patches = terrain._lastPatches;
  for (let i = 0; i < Math.min(count, patches.length); i++) {
    const p = patches[i];
    if (worldX >= p.originX64 && worldX <= p.originX64 + p.size && worldZ >= p.originZ64 && worldZ <= p.originZ64 + p.size) {
      const oxRte = f32[i * 12 + 0];
      const ozRte = f32[i * 12 + 1];
      const scale = f32[i * 12 + 2];
      const oyRte = f32[i * 12 + 3];
      const u = (worldX - p.originX64) / p.size;
      const v = (worldZ - p.originZ64) / p.size;
      return [oxRte + u * scale, terrain.getHeightAt(worldX, worldZ) - oyRte, ozRte + v * scale];
    }
  }
  return null;
}

async function runScenario(rendererOpts = {}) {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, ...rendererOpts });
  await r.init(canvas(320, 180));

  const heightAt = (x, z) => 2 + Math.sin(x * 0.02) * 0.5 + Math.cos(z * 0.02) * 0.5;
  const terrain = createCdlodTerrain(r, {
    worldSize: 2048,
    lodLevels: 5,
    tileResolution: 17,
    heightSource: heightAt,
  });
  await terrain.whenReady();

  const postMesh = geom.bevelBox(0.4, 2, 0.4, 0.02, 1);
  const scene = createScene({ preset: 'outdoor' });
  const spots = [
    ['post-pos', 20, 20],
    ['post-neg-x', -20, 0],
    ['post-neg-z', 0, -20],
    ['post-far', 300, 0],
    ['post-walk', 258, 0],
  ];
  for (const [id, x, z] of spots) {
    scene.add(id, postMesh, { color: '#cc5533' }, { pos: [x, heightAt(x, z), z] });
  }
  await r.setScene(scene);
  await r.whenReady();

  const checkSpot = (id, wx, wz, label) => {
    const cam = { pos: [wx, heightAt(wx, wz) + 6, wz + 12], target: [wx, heightAt(wx, wz), wz], up: [0, 1, 0] };
    terrain.update(cam.pos);
    log.calls.length = 0;
    log.errors.length = 0;
    r.render(cam, 0, { force: true });
    assert.equal(log.errors.length, 0, `${label}: GPU errors: ${log.errors.join('; ')}`);
    const postGpu = readPostGpuPos(log.calls, r, id);
    const groundGpu = readTerrainGroundGpuPos(log.calls, terrain, wx, wz);
    assert.ok(postGpu, `${label}: post "${id}" must be drawn`);
    assert.ok(groundGpu, `${label}: terrain patch must cover (${wx}, ${wz})`);
    const dx = groundGpu[0] - postGpu[0];
    const dy = groundGpu[1] - postGpu[1];
    const dz = groundGpu[2] - postGpu[2];
    const sep = Math.hypot(dx, dy, dz);
    assert.ok(sep < 1e-2, `${label}: post and ground at (${wx}, ${wz}) separated by ${sep.toFixed(3)} m (post=${postGpu.map((n) => n.toFixed(2))}, ground=${groundGpu.map((n) => n.toFixed(2))})`);
  };

  // 1. Check all 4 quadrants & far sector (x=20, x=-20, z=-20, x=300)
  checkSpot('post-pos', 20, 20, 'spot x=20,z=20');
  checkSpot('post-neg-x', -20, 0, 'spot x=-20,z=0');
  // Second frame at x=-20 must NOT let terrain.update() mutate the renderer-owned floatingOrigin
  const epochBefore = r.getFloatingOrigin().epoch;
  terrain.update([-20, heightAt(-20, 0) + 6, 12]);
  assert.equal(r.getFloatingOrigin().epoch, epochBefore, 'terrain.update() must not mutate renderer-owned floatingOrigin');
  r.render({ pos: [-20, heightAt(-20, 0) + 6, 12], target: [-20, heightAt(-20, 0), 0], up: [0, 1, 0] }, 0.016, { force: true });
  if (!rendererOpts.floatingOrigin) {
    assert.equal(r._rteShifted, false, 'still frame at x=-20 must not shift RTE origin or thrash sun shadows');
  }
  checkSpot('post-neg-z', 0, -20, 'spot x=0,z=-20');
  checkSpot('post-far', 300, 0, 'spot x=300,z=0');

  // 2. Walk every frame from x = 200 to x = 300 across the 256 m RTE boundary (0 single-frame separation!)
  // First reset below hysteresis (< 128 m) so RTE starts inactive before the 200 -> 300 walk
  checkSpot('post-pos', 20, 20, 'reset before walk');
  assert.equal(r._rteActive, false, 'RTE should be inactive before walking from x=200 to x=300');

  for (let x = 200; x <= 300; x += 5) {
    const cam = { pos: [x, heightAt(x, 0) + 6, 12], target: [x, heightAt(x, 0), 0], up: [0, 1, 0] };
    terrain.update(cam.pos);
    log.calls.length = 0;
    log.errors.length = 0;
    r.render(cam, x * 0.016, { force: true });
    assert.equal(log.errors.length, 0, `walk x=${x}: GPU errors: ${log.errors.join('; ')}`);
    const postGpu = readPostGpuPos(log.calls, r, 'post-walk');
    const groundGpu = readTerrainGroundGpuPos(log.calls, terrain, 258, 0);
    assert.ok(postGpu && groundGpu, `walk x=${x}: post and terrain must both draw`);
    const sep = Math.hypot(groundGpu[0] - postGpu[0], groundGpu[1] - postGpu[1], groundGpu[2] - postGpu[2]);
    assert.ok(sep < 1e-2, `walk frame x=${x} (rteActive=${r._rteActive}): post and ground separated by ${sep.toFixed(3)} m`);
  }
  assert.equal(r._rteActive, true, 'RTE should be active at x=300');

  // 3. Walk back across the 128 m hysteresis reset (x = 135 -> 120) with 0 single-frame separation
  for (let x = 135; x >= 120; x -= 5) {
    const cam = { pos: [x, heightAt(x, 0) + 6, 12], target: [x, heightAt(x, 0), 0], up: [0, 1, 0] };
    terrain.update(cam.pos);
    log.calls.length = 0;
    r.render(cam, 10 + (135 - x) * 0.016, { force: true });
    const postGpu = readPostGpuPos(log.calls, r, 'post-pos');
    const groundGpu = readTerrainGroundGpuPos(log.calls, terrain, 20, 20);
    assert.ok(postGpu && groundGpu, `return walk x=${x}: post and terrain must both draw`);
    const sep = Math.hypot(groundGpu[0] - postGpu[0], groundGpu[1] - postGpu[1], groundGpu[2] - postGpu[2]);
    assert.ok(sep < 1e-2, `return walk frame x=${x} (rteActive=${r._rteActive}): post and ground separated by ${sep.toFixed(3)} m`);
  }
  assert.equal(r._rteActive, false, 'RTE should deactivate below 128 m hysteresis threshold');

  terrain.dispose();
  r.dispose();
}

test('streaming CDLOD terrain stays aligned with scene posts at x=20, -20, z=-20, 300 and across every frame of a 200->300 walk (F38)', async () => {
  await runScenario();
});

test('streaming CDLOD terrain stays aligned when renderer uses an explicit FloatingOrigin64 instance (F38)', async () => {
  await runScenario({ floatingOrigin: createFloatingOrigin({ sectorSize: 256 }) });
});
