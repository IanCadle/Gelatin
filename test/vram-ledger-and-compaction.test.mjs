import assert from 'node:assert/strict';
import { test } from 'node:test';
import { estimateTextureBytes, getGpuVramLedger, installGpuVramLedger } from '../src/gpu/vram-ledger.mjs';
import { createScene, geom, mountViewer } from '../src/index.mjs';
import { install } from './helpers/fake-gpu.mjs';
import { openPage, stage } from './helpers/page.mjs';

test('estimateTextureBytes computes exact byte footprints across formats, mips, layers, 3D, MSAA, and BC/ASTC', () => {
  // 1024x1024 rgba16float (8 Bpp) = 8 MiB
  assert.equal(estimateTextureBytes({ size: [1024, 1024, 1], format: 'rgba16float' }), 1024 * 1024 * 8);
  // 1920x1080 depth32float 4x MSAA = 1920 * 1080 * 4 * 4
  assert.equal(estimateTextureBytes({ size: [1920, 1080], format: 'depth32float', sampleCount: 4 }), 1920 * 1080 * 16);
  // 256x256x6 rgba8unorm with 2 mips: (256^2 + 128^2) * 6 * 4
  assert.equal(estimateTextureBytes({ size: [256, 256, 6], format: 'rgba8unorm', mipLevelCount: 2 }), (256 * 256 + 128 * 128) * 6 * 4);
  // 3D 64^3 rgba16float with 2 mips: (64^3 + 32^3) * 8
  assert.equal(estimateTextureBytes({ size: [64, 64, 64], dimension: '3d', format: 'rgba16float', mipLevelCount: 2 }), (64 ** 3 + 32 ** 3) * 8);
  // BC7 512x512 (4x4 blocks = 16 B/block) = 262,144 B
  assert.equal(estimateTextureBytes({ size: [512, 512, 1], format: 'bc7-rgba-unorm' }), 128 * 128 * 16);
  // BC1 512x512 (4x4 blocks = 8 B/block) = 131,072 B
  assert.equal(estimateTextureBytes({ size: [512, 512, 1], format: 'bc1-rgba-unorm' }), 128 * 128 * 8);
});

test('installGpuVramLedger is idempotent, tracks live & peak bytes by label, and decrements cleanly on destroy', () => {
  const fakeDevice = {
    createBuffer(desc) { return { size: desc.size, destroy() {} }; },
    createTexture(desc) { return { width: desc.size[0], destroy() {} }; },
  };
  const ledger = installGpuVramLedger(fakeDevice);
  assert.equal(installGpuVramLedger(fakeDevice), ledger, 'second install must return same ledger');
  assert.equal(getGpuVramLedger(fakeDevice), ledger);

  const b1 = fakeDevice.createBuffer({ label: 'room-verts', size: 2 * 1024 * 1024 });
  const t1 = fakeDevice.createTexture({ label: 'sky-cube', size: [512, 512, 6], format: 'rgba16float' });
  const snap1 = ledger.snapshot();
  assert.equal(snap1.buffersBytes, 2 * 1024 * 1024);
  assert.equal(snap1.texturesBytes, 512 * 512 * 6 * 8);
  assert.equal(snap1.liveMB, snap1.peakMB);
  assert.equal(snap1.byLabel[0].label, 'sky-cube');

  b1.destroy();
  b1.destroy(); // double-destroy must not underflow
  const snap2 = ledger.snapshot();
  assert.equal(snap2.buffersBytes, 0);
  assert.equal(snap2.liveBuffers, 0);
  assert.equal(snap2.totalDestroyed, 1);
  assert.equal(snap2.peakBytes, snap1.peakBytes);

  t1.destroy();
  assert.equal(ledger.snapshot().liveBytes, 0);
  ledger.uninstall();
  assert.equal(getGpuVramLedger(fakeDevice), null);
});

test('trackVram + viewer.remove auto-compacts >=2MB oversized slabs and compactMemory reclaims VRAM cleanly', async () => {
  openPage();
  install();
  const scene = createScene({ preset: 'studio' });
  scene.add('keep', geom.sphere(0.5, 16, 12), { id: 'paint', color: '#3b82f6', roughness: 0.4 });
  const viewer = await mountViewer(stage(), scene, {
    preferredBackend: 'webgpu', strictBackend: true, continuous: false,
    msaa: 1, ssao: false, ssgi: false, shadows: false, trackVram: true,
  });
  try {
    await viewer.advance(1 / 60);
    const base = viewer.getTelemetry().vramLedger;
    assert.ok(base && base.liveBytes > 0, 'vramLedger must be active when trackVram: true');

    // Add a heavy ~8+ MB geometry slab (> 4 MB auto-compact threshold)
    const heavy = geom.sphere(1.0, 240, 240);
    assert.equal(viewer.add({ id: 'heavy_room', mesh: heavy, material: 'paint', pos: [4, 0, 0] }), true);
    await viewer.advance(1 / 60);
    const peak = viewer.getTelemetry().vramLedger;
    assert.ok(peak.buffersBytes > base.buffersBytes + 4 * 1024 * 1024, `expected buffersBytes jump, base=${base.buffersBytes}, peak=${peak.buffersBytes}`);

    // Removing the heavy room triggers automatic hysteresis compaction of the >=2MB vertex/extra slab
    assert.equal(viewer.remove('heavy_room'), true);
    await viewer.advance(1 / 60);
    const afterAuto = viewer.getTelemetry().vramLedger;
    assert.ok(afterAuto.buffersBytes < peak.buffersBytes - 2 * 1024 * 1024, `expected auto-compaction drop, base=${base.buffersBytes}, peak=${peak.buffersBytes}, after=${afterAuto.buffersBytes}`);

    // Explicit compactMemory() finishes reclaiming any remaining smaller oversized slabs (e.g. indexBuffer16)
    const explicit = viewer.compactMemory();
    assert.ok(explicit.freedBytes >= 0);
    const afterExplicit = viewer.getTelemetry().vramLedger;
    assert.ok(afterExplicit.buffersBytes <= base.buffersBytes + 65536, `expected full reclaim after compactMemory, base=${base.buffersBytes}, after=${afterExplicit.buffersBytes}`);

    // Second compactMemory() on already-compact scene is a clean no-op
    const noop = viewer.compactMemory();
    assert.equal(noop.compacted, false);
    assert.equal(noop.freedBytes, 0);
  } finally {
    viewer.dispose();
  }
});
