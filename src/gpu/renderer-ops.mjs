// @gelatin/engine/gpu/renderer-ops — Lazy-loaded async GPU operations (picking, scatter readback, GPU benchmark, exponential-backoff TDR recovery)

const DEFAULT_BACKOFF_MS = [200, 600, 1500];

export async function runRecover(ops) {
  const delays = Array.isArray(ops.backoffMs) && ops.backoffMs.length ? ops.backoffMs : DEFAULT_BACKOFF_MS;
  let lastError = null;
  for (let attempt = 0; attempt < delays.length && ops.isLost() && !ops.isDisposed(); attempt++) {
    await ops.sleep(delays[attempt]);
    if (ops.isDisposed() || !ops.isLost()) return;
    try {
      await ops.restoreOnce();
      if (ops.isLost() || ops.isDisposed()) continue;
      return;
    } catch (e) {
      if (ops.isDisposed()) { ops.free(); return; }
      lastError = e;
      ops.markLost();
      console.error(`[Gelatin4] WebGPU device recovery attempt ${attempt + 1}/${delays.length} failed:`, e);
    }
  }
  if (ops.isLost() && !ops.isDisposed()) {
    ops.onPermanentLoss(lastError ?? new Error('WebGPU device recovery exhausted'));
  }
}

export async function runReadScatter(ops) {
  const world = ops.world;
  if (!world?.scatter?.length || ops.isReadingBack() || !ops.device || ops.isLost()) return;
  ops.setReadingBack(true);
  try {
    const enc = ops.device.createCommandEncoder();
    for (const c of world.scatter) enc.copyBufferToBuffer(c.draw, 0, c.readback, 0, 20);
    ops.device.queue.submit([enc.finish()]);
    let culled = 0;
    await Promise.all(world.scatter.map(async (s) => {
      try { await s.readback.mapAsync(GPUMapMode.READ); } catch { return; /* scene replaced or device lost */ }
      s.visible = new Uint32Array(s.readback.getMappedRange(0, 20))[1]; s.readback.unmap(); culled += Math.max(0, s.count - s.visible);
    }));
    ops.commitCulled(world, culled);
  } finally { ops.setReadingBack(false); }
}

export async function runPick(ops, x, y) {
  if (ops.blocked()) return ops.miss(ops.blocked());
  ops.sync();
  await ops.startPickPipes();
  if (ops.blocked()) return ops.miss(ops.blocked());
  ops.sync();
  const { device: d, rt, world: w, pickBuffer: buffer, bg, passes, camera, frustum, width, height, renderer } = ops.pickContext();
  const enc = d.createCommandEncoder();
  const p = enc.beginRenderPass({
    colorAttachments: [{ view: rt.pkv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: rt.pdv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  p.setBindGroup(0, bg.pk);
  ops.draw(p, w.lists.pick);
  ops.drawScatter(p, (s) => s.pick, (s) => { p.setBindGroup(1, s.drawGroup); p.drawIndexedIndirect(s.draw, 0); });
  for (const c of passes) {
    if (c.pipeline) {
      p.setPipeline(c.pipeline);
      if (c.includeMainSceneBindGroup) p.setBindGroup(0, bg.mainScene); else if (c.includeFrameBindGroup) p.setBindGroup(0, bg.frameOnly);
    }
    c.draw?.(p, {
      device: d, queue: d.queue, encoder: enc, renderer, width, height, camera, frustumPlanes: frustum,
      frameBindGroup: bg.frameOnly, mainSceneBindGroup: bg.mainScene, pickColorFormat: 'r32uint', pickDepthFormat: 'depth32float', pipeline: c.pipeline, resources: c.resources,
    });
  }
  p.end();
  enc.copyTextureToBuffer({ texture: rt.pk, origin: [x, y, 0] }, { buffer, bytesPerRow: 256 }, [1, 1, 1]);
  d.queue.submit([enc.finish()]);
  try { await buffer.mapAsync(GPUMapMode.READ); } catch { return ops.miss(ops.blocked() ?? 'the graphics card is lost'); }
  const pickId = new Uint32Array(buffer.getMappedRange(0, 4))[0];
  buffer.unmap();
  if (!pickId) return ops.miss();
  let found = w.picked(pickId);
  for (const c of passes) found ??= c.resolvePick?.(pickId) ?? null;
  return ops.hit(pickId, found);
}

export async function runBenchmark(ops, frames, camera) {
  const n = Math.max(1, Number(frames) | 0);
  if (!ops.initialized) return { frames: 0, totalMs: 0, wallMsPerFrame: 0, uncappedFps: 0 };
  const cam = camera ?? ops.camera ?? { eye: [0, 3, 10], target: [0, 0, 0] }, t = ops.time, q = ops.device.queue;
  ops.setBenchmarking(true);
  try {
    ops.render(cam, t); ops.render(cam, t + 1 / 60); await q.onSubmittedWorkDone();
    const start = performance.now();
    for (let k = 0; k < n; k++) ops.render(cam, t + (k + 2) / 60);
    await q.onSubmittedWorkDone();
    const ms = Math.max(0.001, performance.now() - start);
    return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number((ms / n).toFixed(3)), uncappedFps: Number(((1000 * n) / ms).toFixed(1)) };
  } finally { ops.setBenchmarking(false); }
}
