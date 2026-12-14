// Runs in the page of the speed tests (and usable in Node unit tests with mock WebGPU objects).
// A speed is total time divided by a number of frames, so every frame must really be drawn:
// a render() that refuses, or that sends nothing to the graphics card, stops the test.
//
// Also provides:
//   - timeWindow(): timed sample windows (>= 2s in gate mode) with bounded GPU chunks (TDR-safe)
//   - timeRaf(): rAF-presented frame timing (p50/p95/p99)
//   - createSharedGpuHarness() / installTimestampProfiler(): neutral harness-only WebGPU timestamp-query
//     wrapping beginRenderPass / beginComputePass for both engines on one shared GPUDevice (Policy R4).

import { summarize } from '../bench/stats.mjs';

const round3 = (n) => (n == null || !Number.isFinite(n) ? null : Number(n.toFixed(3)));

const encoderProfilers = new WeakMap();
let protoWrapped = false;

function ensureEncoderPrototypeWrapped(EncoderCtor = globalThis.GPUCommandEncoder) {
  if (protoWrapped || !EncoderCtor?.prototype) return;
  protoWrapped = true;
  const origRender = EncoderCtor.prototype.beginRenderPass;
  const origCompute = EncoderCtor.prototype.beginComputePass;

  EncoderCtor.prototype.beginRenderPass = function (descriptor) {
    const profiler = encoderProfilers.get(this);
    if (profiler && descriptor && !descriptor.timestampWrites) {
      const tw = profiler.allocatePass('render');
      if (tw) return origRender.call(this, { ...descriptor, timestampWrites: tw });
    }
    return origRender.call(this, descriptor);
  };

  EncoderCtor.prototype.beginComputePass = function (descriptor) {
    const profiler = encoderProfilers.get(this);
    if (profiler && !descriptor?.timestampWrites) {
      const tw = profiler.allocatePass('compute');
      if (tw) return origCompute.call(this, { ...(descriptor ?? {}), timestampWrites: tw });
    }
    return origCompute.call(this, descriptor);
  };
}

/**
 * Installs a neutral pass-level `timestamp-query` profiler on a single harness-owned `GPUDevice`.
 * Neither engine requests `timestamp-query`; this wraps `beginRenderPass`/`beginComputePass`
 * identically for whichever engine is currently drawing on `device`.
 */
export function installTimestampProfiler(
  device,
  { maxQueries = 4096, EncoderCtor = globalThis.GPUCommandEncoder } = {},
) {
  const hasTimestamps = Boolean(device?.features?.has?.('timestamp-query') && typeof device.createQuerySet === 'function');
  if (!hasTimestamps) {
    return {
      hasTimestamps: false,
      beginFrame() {},
      endFrame() {},
      async resolveChunk() {},
      reset() {},
      summary() {
        return { hasTimestamps: false, gpuMsPerFrame: null, gpuSpanMsPerFrame: null, gpuPassesPerFrame: null, timestampedFrames: 0 };
      },
      dispose() {},
    };
  }

  ensureEncoderPrototypeWrapped(EncoderCtor);

  // WebGPU spec guarantees up to 4096 queries per QuerySet; keep count even.
  const capacity = Math.max(64, Math.min(4096, maxQueries & ~1));
  const querySet = device.createQuerySet({ type: 'timestamp', count: capacity });
  const byteSize = capacity * 8;
  const usageBuf = globalThis.GPUBufferUsage ?? { QUERY_RESOLVE: 0x200, COPY_SRC: 0x4, COPY_DST: 0x8, MAP_READ: 0x1 };
  const mapMode = globalThis.GPUMapMode ?? { READ: 1 };
  const resolveBuf = device.createBuffer({ size: byteSize, usage: usageBuf.QUERY_RESOLVE | usageBuf.COPY_SRC });
  const readBuf = device.createBuffer({ size: byteSize, usage: usageBuf.COPY_DST | usageBuf.MAP_READ });

  const rawCreateCommandEncoder = device.createCommandEncoder.bind(device);
  let active = false;
  let usedSlots = 0;
  let frameStartSlot = 0;
  let frameOverflowed = false;
  let chunkFrames = []; // [{ startSlot, endSlot }]
  let totalPassNs = 0;
  let totalSpanNs = 0;
  let totalPasses = 0;
  let totalFrames = 0;
  let disposed = false;

  const state = {
    allocatePass() {
      if (!active || disposed) return null;
      if (usedSlots + 2 > capacity) {
        frameOverflowed = true;
        return null;
      }
      const begin = usedSlots;
      usedSlots += 2;
      return { querySet, beginningOfPassWriteIndex: begin, endOfPassWriteIndex: begin + 1 };
    },
  };

  device.createCommandEncoder = function (...args) {
    const enc = rawCreateCommandEncoder(...args);
    if (active && !disposed) encoderProfilers.set(enc, state);
    return enc;
  };

  const reset = () => {
    active = false;
    usedSlots = 0;
    frameStartSlot = 0;
    frameOverflowed = false;
    chunkFrames = [];
    totalPassNs = 0;
    totalSpanNs = 0;
    totalPasses = 0;
    totalFrames = 0;
  };

  return {
    hasTimestamps: true,
    capacity,
    get usedSlots() { return usedSlots; },
    beginFrame() {
      if (disposed) return;
      frameStartSlot = usedSlots;
      frameOverflowed = false;
      active = true;
    },
    endFrame() {
      if (!active) return;
      active = false;
      if (!frameOverflowed && usedSlots > frameStartSlot) {
        chunkFrames.push({ startSlot: frameStartSlot, endSlot: usedSlots });
      }
    },
    async resolveChunk() {
      active = false;
      const slots = usedSlots;
      const frames = chunkFrames;
      usedSlots = 0;
      chunkFrames = [];
      if (disposed || slots === 0 || frames.length === 0) return;

      try {
        const enc = rawCreateCommandEncoder();
        enc.resolveQuerySet(querySet, 0, slots, resolveBuf, 0);
        enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, slots * 8);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        await readBuf.mapAsync(mapMode.READ, 0, slots * 8);
        const raw = new BigUint64Array(readBuf.getMappedRange(0, slots * 8));
        const MAX_VALID_NS = 10_000_000_000n; // 10s guard against disjoint GPU clock jumps

        for (const f of frames) {
          let framePassNs = 0n;
          let minBegin = null;
          let maxEnd = null;
          let passCount = 0;
          let valid = true;
          for (let s = f.startSlot; s < f.endSlot; s += 2) {
            const b = raw[s];
            const e = raw[s + 1];
            if (e < b || (e - b) > MAX_VALID_NS) {
              valid = false;
              break;
            }
            framePassNs += (e - b);
            if (minBegin === null || b < minBegin) minBegin = b;
            if (maxEnd === null || e > maxEnd) maxEnd = e;
            passCount++;
          }
          if (valid && passCount > 0) {
            totalPassNs += Number(framePassNs);
            const span = maxEnd >= minBegin && (maxEnd - minBegin) <= MAX_VALID_NS ? Number(maxEnd - minBegin) : Number(framePassNs);
            totalSpanNs += span;
            totalPasses += passCount;
            totalFrames++;
          }
        }
        readBuf.unmap();
      } catch {
        // Device lost or query resolution unsupported in current context; leave GPU ms null/partial safely.
        try { readBuf.unmap(); } catch { /* buffer was not mapped */ }
      }
    },
    reset,
    summary() {
      if (!totalFrames) {
        return { hasTimestamps: true, gpuMsPerFrame: null, gpuSpanMsPerFrame: null, gpuPassesPerFrame: null, timestampedFrames: 0 };
      }
      return {
        hasTimestamps: true,
        gpuMsPerFrame: round3(totalPassNs / 1e6 / totalFrames),
        gpuSpanMsPerFrame: round3(totalSpanNs / 1e6 / totalFrames),
        gpuPassesPerFrame: round3(totalPasses / totalFrames),
        timestampedFrames: totalFrames,
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      active = false;
      device.createCommandEncoder = rawCreateCommandEncoder;
      try { querySet.destroy?.(); } catch { /* querySet already destroyed */ }
      try { resolveBuf.destroy?.(); } catch { /* resolveBuf already destroyed */ }
      try { readBuf.destroy?.(); } catch { /* readBuf already destroyed */ }
    },
  };
}

// Standard optional features that Three.js r187 WebGPUBackend requests when available.
// Requesting `core-features-and-limits` is essential so Three.js does not drop into compatibility mode (`samples = 0`).
const SHARED_HARNESS_FEATURES = [
  'core-features-and-limits',
  'timestamp-query',
  'depth-clip-control',
  'depth32float-stencil8',
  'texture-compression-bc',
  'texture-compression-bc-sliced-3d',
  'texture-compression-etc2',
  'texture-compression-astc',
  'texture-compression-astc-sliced-3d',
  'indirect-first-instance',
  'shader-f16',
  'rg11b10ufloat-renderable',
  'bgra8unorm-storage',
  'float32-filterable',
  'float32-blendable',
  'clip-distances',
  'dual-source-blending',
  'subgroups',
];

/**
 * Creates one shared WebGPU `GPUAdapter` + `GPUDevice` with harness-only `timestamp-query`
 * (Policy R4). Pass `{ adapter, device }` to Gelatin (`gpu` option) and `device` to Three.js.
 */
export async function createSharedGpuHarness({
  enableTimestamps = true,
  forceBaseline = false,
  maxQueries = 4096,
} = {}) {
  const isWin = typeof navigator !== 'undefined' && (navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || ''));
  const adapter = (await navigator.gpu.requestAdapter(isWin ? undefined : { powerPreference: 'high-performance' }))
    ?? (isWin ? null : await navigator.gpu.requestAdapter());
  if (!adapter) throw new Error('No WebGPU adapter available for shared benchmark harness');

  const candidateFeatures = forceBaseline
    ? ['core-features-and-limits', ...(enableTimestamps ? ['timestamp-query'] : [])]
    : SHARED_HARNESS_FEATURES.filter((f) => enableTimestamps || f !== 'timestamp-query');
  const requiredFeatures = candidateFeatures.filter((f) => adapter.features?.has?.(f));

  const has = adapter.limits ?? {};
  const requiredLimits = {};
  for (const [name, standard, most] of [
    ['maxTextureArrayLayers', 256, 2048],
    ['maxTextureDimension2D', 8192, 8192],
    ['maxStorageBufferBindingSize', 134217728, 1073741824],
    ['maxBufferSize', 268435456, 2147483648],
  ]) {
    if (has[name] > standard && most > standard) requiredLimits[name] = Math.min(most, has[name]);
  }

  const descriptor = {};
  if (requiredFeatures.length) descriptor.requiredFeatures = requiredFeatures;
  if (Object.keys(requiredLimits).length) descriptor.requiredLimits = requiredLimits;

  const device = await adapter.requestDevice(descriptor);
  const profiler = installTimestampProfiler(device, { maxQueries });

  return {
    adapter,
    device,
    profiler,
    hasTimestamps: profiler.hasTimestamps,
    features: requiredFeatures,
    dispose() {
      profiler.dispose();
      try { device.destroy(); } catch { /* device already destroyed */ }
    },
  };
}

const wrappedQueues = new WeakMap();

export function frameCounter(Queue = globalThis.GPUQueue) {
  let state = Queue?.prototype ? wrappedQueues.get(Queue.prototype) : null;
  if (!state) {
    state = { sent: 0 };
    if (Queue?.prototype?.submit) {
      const { submit } = Queue.prototype;
      Queue.prototype.submit = function (...args) {
        state.sent++;
        return submit.apply(this, args);
      };
      wrappedQueues.set(Queue.prototype, state);
    }
  }
  const getSent = () => state.sent;

  const draw = (render) => {
    const before = getSent();
    if (render() === false) throw new Error('render() skipped a frame');
    if (getSent() === before) throw new Error('render() returned, but sent nothing to the graphics card');
  };

  return {
    draw,
    get sent() { return getSent(); },
    /** Draws `count` frames and waits until the card has finished them. Returns the number drawn and the time per frame. */
    async time(queue, count, render) {
      let drawn = 0;
      const start = performance.now();
      for (; drawn < count; drawn++) draw(() => render(drawn));
      await queue.onSubmittedWorkDone();
      const ms = Math.max(0.001, (performance.now() - start) / drawn);
      return { frames: drawn, wallMsPerFrame: Number(ms.toFixed(3)), uncappedFps: Number((1000 / ms).toFixed(1)) };
    },
    /**
     * Draws frames in TDR-safe bounded chunks for at least `minMs` milliseconds (default 2000 ms in gate mode)
     * and `minFrames` frames, reporting raw wall ms, CPU encode/JS ms (mean/median/IQR/p95/p99), and
     * pass-level WebGPU timestamp GPU ms when `profiler` is supplied.
     */
    async timeWindow(
      queue,
      render,
      {
        minMs = 2000,
        minFrames = 10,
        maxFrames = 60000,
        chunkMs = 180,
        maxChunkFrames = 512,
        profiler = null,
      } = {},
    ) {
      // Quick probe to size bounded GPU chunks (~chunkMs per submit drain so Windows TDR never trips).
      const probeCount = 2;
      const p0 = performance.now();
      for (let i = 0; i < probeCount; i++) draw(() => render(i));
      await queue.onSubmittedWorkDone();
      const probeMs = Math.max(0.05, (performance.now() - p0) / probeCount);

      let chunkFrames = Math.max(1, Math.min(maxChunkFrames, Math.floor(chunkMs / probeMs)));
      if (probeMs > 80) chunkFrames = Math.min(chunkFrames, 4);

      profiler?.reset();
      let totalFrames = 0;
      let totalWallMs = 0;
      let chunks = 0;
      const cpuSamples = [];

      while ((totalWallMs < minMs || totalFrames < minFrames) && totalFrames < maxFrames) {
        const remaining = maxFrames - totalFrames;
        const batch = Math.min(chunkFrames, remaining);
        const cStart = performance.now();
        for (let i = 0; i < batch; i++) {
          const frameIdx = totalFrames + i;
          profiler?.beginFrame();
          const t0 = performance.now();
          draw(() => render(frameIdx));
          cpuSamples.push(performance.now() - t0);
          profiler?.endFrame();
        }
        await queue.onSubmittedWorkDone();
        totalWallMs += Math.max(0.001, performance.now() - cStart);
        totalFrames += batch;
        chunks++;

        // Resolve timestamp queries OUTSIDE the wall-time clock so mapAsync never pollutes throughput.
        if (profiler?.hasTimestamps) {
          await profiler.resolveChunk();
        }
      }

      const wallMsPerFrame = Math.max(0.001, totalWallMs / totalFrames);
      const cpuStats = summarize(cpuSamples);
      const gpuStats = profiler ? profiler.summary() : { hasTimestamps: false, gpuMsPerFrame: null, gpuSpanMsPerFrame: null, gpuPassesPerFrame: null, timestampedFrames: 0 };

      return {
        frames: totalFrames,
        chunks,
        elapsedMs: round3(totalWallMs),
        wallMsPerFrame: round3(wallMsPerFrame),
        uncappedFps: Number((1000 / wallMsPerFrame).toFixed(1)),
        cpuMsPerFrame: round3(cpuStats.mean),
        cpuMedianMs: round3(cpuStats.median),
        cpuIqrMs: round3(cpuStats.iqr),
        cpuP95Ms: round3(cpuStats.p95),
        cpuP99Ms: round3(cpuStats.p99),
        gpuMsPerFrame: gpuStats.gpuMsPerFrame,
        gpuSpanMsPerFrame: gpuStats.gpuSpanMsPerFrame,
        gpuPassesPerFrame: gpuStats.gpuPassesPerFrame,
        timestampedFrames: gpuStats.timestampedFrames,
      };
    },
    /**
     * Measures rAF-presented frame times (p50/p95/p99/IQR) under uncapped Chrome
     * (`--disable-gpu-vsync --disable-frame-rate-limit`).
     */
    async timeRaf(render, { minMs = 1000, minFrames = 30, maxFrames = 600, warmupFrames = 6 } = {}) {
      const raf = () => new Promise((r) => requestAnimationFrame(r));
      for (let i = 0; i < warmupFrames; i++) {
        draw(() => render(i));
        await raf();
      }
      const deltas = [];
      let prev = performance.now();
      const start = prev;
      for (let i = 0; i < maxFrames; i++) {
        draw(() => render(warmupFrames + i));
        await raf();
        const now = performance.now();
        deltas.push(Math.max(0.001, now - prev));
        prev = now;
        if (deltas.length >= minFrames && (now - start) >= minMs) break;
      }
      const s = summarize(deltas);
      return {
        frames: deltas.length,
        p50: round3(s.median),
        p95: round3(s.p95),
        p99: round3(s.p99),
        iqr: round3(s.iqr),
        mean: round3(s.mean),
        min: round3(s.min),
        max: round3(s.max),
      };
    },
    /** Draws for `ms` milliseconds. A card lowers its clock when it has nothing to do, such as while shaders are built, and takes a while to raise it. */
    async warmUp(queue, render, ms = 1000) {
      if (ms <= 0) return;
      for (const end = performance.now() + ms; performance.now() < end;) await this.time(queue, 8, render);
    },
  };
}
