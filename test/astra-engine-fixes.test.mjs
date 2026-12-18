import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { createScene, geom, mountViewer } from '../src/index.mjs';
import { install } from './helpers/fake-gpu.mjs';
import { openPage, stage } from './helpers/page.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

test('E-02: src/meshlet/stream.mjs uses @vite-ignore indirection for optional node:zlib import', () => {
  const src = fs.readFileSync(path.join(ROOT, 'src', 'meshlet', 'stream.mjs'), 'utf8');
  assert.equal(/import\(\s*['"]node:zlib['"]\s*\)/.test(src), false, 'bare import("node:zlib") triggers Vite warnings');
  assert.match(src, /@vite-ignore/);
});

test('A-06: rt.sm swap-format MSAA target is destroyed once HDR rt.h and composite pipeline are active', async () => {
  openPage();
  install();
  const scene = createScene({ preset: 'studio' });
  scene.add('box', geom.bevelBox(1, 1, 1), { id: 'p', color: '#8899aa', roughness: 0.4 });
  const viewer = await mountViewer(stage(), scene, {
    preferredBackend: 'webgpu', strictBackend: true, continuous: false,
    msaa: 4, ssao: true, shadows: false, trackVram: true,
  });
  try {
    await viewer.whenReady();
    await viewer.advance(1 / 60);
    await viewer.advance(1 / 60);
    const ledger = viewer.getTelemetry().vramLedger;
    const smLive = ledger.byLabel.filter((e) => e.label === 'rt-sm');
    assert.equal(smLive.length, 0, `rt.sm must be freed once HDR rt.h is active, found: ${JSON.stringify(smLive)}`);
  } finally {
    viewer.dispose();
  }
});

test('G-02 & G-03: public setMsaaCount(1|4) rebuilds custom passes & preserves profiler; getLastSubmissionPromise shares queue promise', async () => {
  openPage();
  install();
  const scene = createScene({ preset: 'studio' });
  scene.add('s', geom.sphere(0.5, 16, 12), { id: 'p', color: '#3b82f6', roughness: 0.35 });
  const viewer = await mountViewer(stage(), scene, {
    preferredBackend: 'webgpu', strictBackend: true, continuous: false,
    msaa: 4, ssao: false, shadows: false,
  });
  try {
    let buildCount = 0;
    const seenMsaa = [];
    viewer.addComputePass({
      id: 'msaa_probe',
      stage: 'preShadow',
      createResources(ctx) {
        buildCount++;
        seenMsaa.push(ctx.msaa);
        return {};
      },
      execute() {},
    });
    await viewer.whenReady();
    assert.equal(viewer.getMsaaCount(), 4);
    assert.equal(buildCount, 1);

    assert.equal(viewer.setMsaaCount(1), 1);
    assert.equal(viewer.getMsaaCount(), 1);
    assert.equal(buildCount, 2, 'custom pass must rebuild on MSAA change');
    assert.deepEqual(seenMsaa, [4, 1]);

    // Switching back to 4x when TAA was enabled cleanly disables TAA
    await viewer.renderer.setTAA(true);
    assert.equal(viewer.setMsaaCount(4), 4);
    assert.equal(viewer.getTelemetry().msaa, 4);
    assert.equal(viewer.getTelemetry().taa, false);

    // G-03: getLastSubmissionPromise returns the exact same Promise instance until the next submit
    await viewer.advance(1 / 60);
    const p1 = viewer.getLastSubmissionPromise();
    const p2 = viewer.getLastSubmissionPromise();
    assert.equal(p1, p2, 'repeated calls between submits must share one completion promise');
    await p1;
    await viewer.advance(1 / 60);
    const p3 = viewer.getLastSubmissionPromise();
    assert.notEqual(p3, p1, 'subsequent frame submit produces a fresh shared completion promise');
    await p3;
  } finally {
    viewer.dispose();
  }
});

test('G-01: 3-slot timestamp profiler ring tracks custom passes, frame span, frameId, and droppedSamples honestly', async () => {
  openPage();
  install({ features: ['timestamp-query'] });
  const scene = createScene({ preset: 'studio' });
  scene.add('s', geom.sphere(0.5, 16, 12), { id: 'p', color: '#3b82f6', roughness: 0.4 });
  const viewer = await mountViewer(stage(), scene, {
    preferredBackend: 'webgpu', strictBackend: true, continuous: false,
    msaa: 1, ssao: false, shadows: false, timestampQueries: true,
  });
  try {
    // Patch fake-gpu buffers with deterministic BigUint64 timestamps (ns) and controllable mapAsync gating
    const device = viewer.renderer.device;
    let gateMaps = false;
    const heldResolvers = [];
    const origCreateBuf = device.createBuffer.bind(device);
    let customSlotAcquired = null;

    // Trigger MSAA rebuild to confirm profiler survives MSAA toggles too!
    assert.equal(viewer.setMsaaCount(4), 4);
    assert.equal(viewer.setMsaaCount(1), 1);

    // Verify profiler telemetry fields exist immediately and ring buffers are active
    const t0 = viewer.getTelemetry();
    assert.equal(typeof t0.gpuDroppedSamples, 'number');
    assert.ok(t0.passTimingsMs && 'custom' in t0.passTimingsMs, 'passTimingsMs must include custom');

    viewer.addComputePass({
      id: 'custom_fft_sim',
      stage: 'preShadow',
      execute(enc, ctx) {
        const slot = ctx.acquireTimestampSlot?.();
        if (slot) customSlotAcquired = slot;
        const p = enc.beginComputePass(slot ? {
          timestampWrites: { querySet: slot.querySet, beginningOfPassWriteIndex: slot.beginIndex, endOfPassWriteIndex: slot.endIndex },
        } : undefined);
        p.end();
      },
    });

    // Inject synthetic timestamps into the 3 ring readback buffers on mapAsync
    const prof = viewer.renderer._tsProf;
    assert.ok(prof && prof.ring.length === 3, 'timestamp profiler must allocate a 3-slot readback ring');
    let frameTick = 0;
    for (const entry of prof.ring) {
      entry.buf.mapAsync = () => new Promise((resolve) => {
        const finish = () => {
          frameTick++;
          const arr = new BigUint64Array(32);
          // customPreShadow (slot 8 -> indices 16, 17): 1.0 ms -> 2.5 ms (1.5 ms duration)
          arr[16] = 1_000_000n; arr[17] = 2_500_000n;
          // opaque (slot 4 -> indices 8, 9): 3.0 ms -> 5.0 ms (2.0 ms duration; total span = 4.0 ms!)
          arr[8] = 3_000_000n; arr[9] = 5_000_000n;
          entry.buf.getMappedRange = () => arr.buffer;
          entry.buf.unmap = () => {};
          resolve();
        };
        if (gateMaps) heldResolvers.push(finish);
        else queueMicrotask(finish);
      });
    }

    await viewer.advance(1 / 60);
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(customSlotAcquired && customSlotAcquired.beginIndex === 16 && customSlotAcquired.endIndex === 17);

    const tel = viewer.getTelemetry();
    assert.equal(tel.passTimingsMs.custom, 1.5, `expected custom=1.5 ms, got ${JSON.stringify(tel.passTimingsMs)}`);
    assert.equal(tel.passTimingsMs.opaque, 2.0, `expected opaque=2.0 ms, got ${JSON.stringify(tel.passTimingsMs)}`);
    assert.equal(tel.gpuFrameMs, 3.5, `expected gpuFrameMs=3.5 ms (sum incl. custom), got ${tel.gpuFrameMs}`);
    assert.equal(tel.gpuFrameSpanMs, 4.0, `expected gpuFrameSpanMs=4.0 ms (first-to-last span), got ${tel.gpuFrameSpanMs}`);
    assert.ok(typeof tel.gpuSampleFrameId === 'number' && tel.gpuSampleFrameId >= 0);
    assert.equal(tel.gpuDroppedSamples, 0);

    // Exhaust all 3 ring slots simultaneously -> 4th submit must increment gpuDroppedSamples honestly
    gateMaps = true;
    await viewer.advance(1 / 60); // slot 0 in-flight
    await viewer.advance(1 / 60); // slot 1 in-flight
    await viewer.advance(1 / 60); // slot 2 in-flight
    assert.equal(viewer.getTelemetry().gpuDroppedSamples, 0, '3 in-flight frames must fit in 3-slot ring with 0 drops');
    await viewer.advance(1 / 60); // 4th frame overflows 3-slot ring
    assert.equal(viewer.getTelemetry().gpuDroppedSamples, 1, '4th simultaneous frame must report 1 dropped sample');

    // Release held mappings cleanly
    while (heldResolvers.length) heldResolvers.shift()();
    await new Promise((r) => setTimeout(r, 10));
    void origCreateBuf;
  } finally {
    viewer.dispose();
  }
});
