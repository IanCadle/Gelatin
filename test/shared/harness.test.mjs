// Unit tests for Phase 0A harness components:
//   - Cross-process GPU mutex lock (mutual exclusion, stale-PID reclamation, clean release)
//   - Statistical utilities (quantile, summarize, ABBA order, paired bootstrap 95% CI, Policy R4)
//   - Neutral pass-level WebGPU timestamp-query profiler & timed-window frameCounter
//   - Neutral hookGpu() VRAM accounting (accurate format bytes, mipmaps, asset vs renderTarget split)
//   - Offline --gate CI evaluator & pinned Three.js version check (no npm network calls)
//   - bench/agent-eval.mjs 30-prompt scaffolding & rubric scoring
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

import { acquireGpuLock, withGpuLock, isPidAlive, ROOT } from '../../scripts/chrome.mjs';
import { frameCounter, installTimestampProfiler } from '../../scripts/frames.mjs';
import { quantile, summarize, abbaPairs, pairedSpeedupBootstrapCI, evaluatePolicyR4 } from '../../bench/stats.mjs';
import { evaluateGateReport, formatGateMarkdown, checkPinnedThreeVersion, parseThreeVersion } from '../../bench/gate.mjs';
import { AGENT_EVAL_PROMPTS, runDryRun, scoreSubmission, evaluateAgentBenchmark } from '../../bench/agent-eval.mjs';
import { estimateTextureBytes, classifyTexture, hookGpu, gpu } from './lib.mjs';

const execFileAsync = promisify(execFile);

// ============================================================================
// 1. Cross-Process GPU Mutex Lock (`scripts/chrome.mjs`)
// ============================================================================
test('GPU mutex: acquires, blocks concurrent contender until released, and cleans lockfile', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-lock-test-'));
  const lockPath = path.join(dir, 'gpu.lock');
  try {
    const lock1 = await acquireGpuLock({ lockPath, label: 'holder-1', pollMs: 15, timeoutMs: 2000 });
    assert.equal(fs.existsSync(lockPath), true);
    assert.equal(lock1.pid, process.pid);

    // Second waiter should block until lock1 releases
    let acquiredAt = 0;
    const t0 = Date.now();
    const waiter = acquireGpuLock({ lockPath, label: 'holder-2', pollMs: 15, timeoutMs: 2000 }).then((l) => {
      acquiredAt = Date.now() - t0;
      return l;
    });

    await new Promise((r) => setTimeout(r, 90));
    assert.equal(acquiredAt, 0, 'second contender must wait while lock1 is held');
    lock1.release();
    assert.equal(lock1.released, true);

    const lock2 = await waiter;
    assert.ok(acquiredAt >= 70, `expected wait >= 70 ms, got ${acquiredAt} ms`);
    lock2.release();
    assert.equal(fs.existsSync(lockPath), false, 'lockfile must be removed after final release');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('GPU mutex: reclaims stale lock left by a dead PID', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-stale-lock-'));
  const lockPath = path.join(dir, 'gpu.lock');
  try {
    // Pick a PID guaranteed dead by spawning a short-lived Node process and waiting for it to exit
    const { stdout } = await execFileAsync(process.execPath, ['-e', 'console.log(process.pid)']);
    const deadPid = Number(stdout.trim());
    assert.equal(isPidAlive(deadPid), false);

    fs.writeFileSync(lockPath, JSON.stringify({ pid: deadPid, token: 'dead-token', createdAt: Date.now(), label: 'crashed-proc' }));
    const lock = await acquireGpuLock({ lockPath, label: 'reclaimer', pollMs: 15, timeoutMs: 2000 });
    try {
      assert.equal(lock.pid, process.pid);
      const onDisk = JSON.parse(fs.readFileSync(lockPath, 'utf8'));
      assert.equal(onDisk.pid, process.pid);
      assert.equal(onDisk.label, 'reclaimer');
    } finally {
      lock.release();
    }
    assert.equal(fs.existsSync(lockPath), false);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('GPU mutex: withGpuLock releases lock even when callback throws', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-with-lock-'));
  const lockPath = path.join(dir, 'gpu.lock');
  try {
    await assert.rejects(
      () => withGpuLock(async () => { throw new Error('boom'); }, { lockPath, label: 'thrower' }),
      /boom/,
    );
    assert.equal(fs.existsSync(lockPath), false);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('GPU mutex: cross-process serialization across two Node child processes', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-xproc-lock-'));
  const lockPath = path.join(dir, 'gpu.lock');
  const logPath = path.join(dir, 'events.log');
  const chromeUrl = new URL('../../scripts/chrome.mjs', import.meta.url).href;
  const workerCode = `
    import fs from 'node:fs';
    import { withGpuLock, sleep } from ${JSON.stringify(chromeUrl)};
    const id = process.argv[1];
    await withGpuLock(async () => {
      fs.appendFileSync(${JSON.stringify(logPath)}, id + ':enter\\n');
      await sleep(120);
      fs.appendFileSync(${JSON.stringify(logPath)}, id + ':exit\\n');
    }, { lockPath: ${JSON.stringify(lockPath)}, pollMs: 15, timeoutMs: 5000, label: id });
  `;
  try {
    await Promise.all([
      execFileAsync(process.execPath, ['--input-type=module', '-e', workerCode, 'W1']),
      execFileAsync(process.execPath, ['--input-type=module', '-e', workerCode, 'W2']),
    ]);
    const events = fs.readFileSync(logPath, 'utf8').trim().split('\n');
    assert.equal(events.length, 4);
    // Strict mutual exclusion: whichever entered first MUST exit before the second enters
    assert.equal(events[0].split(':')[0], events[1].split(':')[0], `interleaved locks: ${events.join(', ')}`);
    assert.equal(events[2].split(':')[0], events[3].split(':')[0], `interleaved locks: ${events.join(', ')}`);
    assert.equal(fs.existsSync(lockPath), false);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// ============================================================================
// 2. Statistical Engine & Policy R4 (`bench/stats.mjs`)
// ============================================================================
test('stats: summarize, abbaPairs, and paired bootstrap 95% CI', () => {
  assert.equal(quantile([1, 2, 3, 4, 5], 0.5), 3);
  const s = summarize([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
  assert.equal(s.n, 10);
  assert.equal(s.median, 55);
  assert.ok(Math.abs(s.iqr - 45) < 1e-6);
  assert.ok(s.p95 > 90 && s.p99 > s.p95);

  const pairs = abbaPairs(4);
  assert.deepEqual(pairs, [
    ['gelatin', 'three'],
    ['three', 'gelatin'],
    ['gelatin', 'three'],
    ['three', 'gelatin'],
  ]);

  // 10 paired observations where Three is ~3.0x slower than Gelatin with slight drift
  const three = [3.0, 3.3, 3.6, 3.9, 4.2, 4.5, 4.8, 5.1, 5.4, 5.7];
  const gelatin = three.map((v, i) => v / (2.9 + (i % 3) * 0.1));
  const ci = pairedSpeedupBootstrapCI(three, gelatin, { resamples: 2000, seed: 42 });
  assert.equal(ci.n, 10);
  assert.ok(ci.medianRatio >= 2.95 && ci.medianRatio <= 3.05, `unexpected medianRatio ${ci.medianRatio}`);
  assert.ok(ci.ci95[0] >= 2.85 && ci.ci95[1] <= 3.15, `unexpected CI ${JSON.stringify(ci.ci95)}`);
});

test('Policy R4: enforces substantive, near-floor, first-frame, and VRAM rules with NO floor subtraction', () => {
  // Substantive: >= 2.5x median and >= 2.25x CI lower bound
  assert.equal(evaluatePolicyR4({ kind: 'substantive', ok: true, wallRatio: 2.8, wallCi95: [2.4, 3.2] }).status, 'green');
  assert.equal(evaluatePolicyR4({ kind: 'substantive', ok: true, wallRatio: 2.6, wallCi95: [2.1, 3.1] }).status, 'yellow');
  assert.equal(evaluatePolicyR4({ kind: 'substantive', ok: true, wallRatio: 0.9, wallCi95: [0.8, 1.0] }).status, 'red');

  // Near-floor (P-10, P-12): CPU >= 2.5x + GPU ROP parity (<= 1.05x Three) + raw wall win
  const nfPass = evaluatePolicyR4({ kind: 'near-floor', ok: true, wallRatio: 1.15, cpuRatio: 3.1, cpuCi95: [2.7, 3.5], gpuRatio: 0.98 });
  assert.equal(nfPass.status, 'green');
  const nfSlowGpu = evaluatePolicyR4({ kind: 'near-floor', ok: true, wallRatio: 1.15, cpuRatio: 3.1, gpuRatio: 0.8 });
  assert.equal(nfSlowGpu.status, 'yellow');
  const nfSlowerWall = evaluatePolicyR4({ kind: 'near-floor', ok: true, wallRatio: 0.95, cpuRatio: 3.1, gpuRatio: 1.0 });
  assert.equal(nfSlowerWall.status, 'red');

  // VRAM (P-25): asset >= 2.0x smaller AND total <= 0.75x Three (ratio >= 1.333)
  assert.equal(evaluatePolicyR4({ kind: 'vram', ok: true, assetRatio: 2.4, totalRatio: 1.5 }).status, 'green');
  assert.equal(evaluatePolicyR4({ kind: 'vram', ok: true, assetRatio: 2.4, totalRatio: 1.1 }).status, 'yellow');
});

// ============================================================================
// 3. Neutral Timestamp Profiler & Bounded-Chunk FrameCounter (`scripts/frames.mjs`)
// ============================================================================
test('frames.mjs: installTimestampProfiler wraps beginRenderPass/beginComputePass & resolves GPU ms cleanly', async () => {
  class MockEncoder {
    constructor() { this.writes = []; }
    beginRenderPass(desc) { this.writes.push({ kind: 'render', tw: desc.timestampWrites }); return { end() {} }; }
    beginComputePass(desc) { this.writes.push({ kind: 'compute', tw: desc?.timestampWrites }); return { end() {} }; }
    resolveQuerySet(qs, first, count, buf) { this._resolved = { qs, first, count, buf }; }
    copyBufferToBuffer() {}
    finish() { return this; }
  }
  class MockQueue {
    submit(cmds) { this._submitted = (this._submitted ?? 0) + cmds.length; }
    async onSubmittedWorkDone() {}
  }

  let mappedData = null;
  const mockDevice = {
    features: new Set(['timestamp-query']),
    queue: new MockQueue(),
    createQuerySet(d) { return { ...d, destroy() {} }; },
    createBuffer(d) {
      const ab = new ArrayBuffer(d.size);
      // Pre-populate deterministic pass timestamps: each pass takes 250,000 ns (0.25 ms)
      const u64 = new BigUint64Array(ab);
      for (let i = 0; i < u64.length; i += 2) {
        u64[i] = BigInt(i * 500_000);
        u64[i + 1] = BigInt(i * 500_000 + 250_000);
      }
      return {
        ...d,
        async mapAsync() { mappedData = ab; },
        getMappedRange(off, len) { return mappedData.slice(off, off + len); },
        unmap() { mappedData = null; },
        destroy() {},
      };
    },
    createCommandEncoder() { return new MockEncoder(); },
  };

  const profiler = installTimestampProfiler(mockDevice, { maxQueries: 256, EncoderCtor: MockEncoder });
  const counter = frameCounter(MockQueue);
  assert.equal(profiler.hasTimestamps, true);

  const res = await counter.timeWindow(
    mockDevice.queue,
    () => {
      const enc = mockDevice.createCommandEncoder();
      enc.beginComputePass();
      enc.beginRenderPass({ colorAttachments: [] });
      mockDevice.queue.submit([enc.finish()]);
    },
    { minMs: 25, minFrames: 8, maxFrames: 64, chunkMs: 10, maxChunkFrames: 16, profiler },
  );

  assert.ok(res.frames >= 8);
  assert.equal(res.timestampedFrames, res.frames);
  // 2 passes per frame * 0.25 ms = 0.500 ms active GPU time per frame!
  assert.equal(res.gpuMsPerFrame, 0.5);
  assert.equal(res.gpuPassesPerFrame, 2);
  assert.ok(res.wallMsPerFrame > 0 && res.cpuMsPerFrame >= 0);
  profiler.dispose();
});

// ============================================================================
// 4. Neutral VRAM Accounting (`test/shared/lib.mjs` — P-25)
// ============================================================================
test('hookGpu & VRAM estimation: accurate format/mip sizes and asset vs renderTarget split', () => {
  // 256x256 rgba8unorm with 1 mip = 262,144 B
  assert.equal(estimateTextureBytes({ size: [256, 256, 1], format: 'rgba8unorm', mipLevelCount: 1 }), 256 * 256 * 4);
  // 1920x1080 rgba16float 4x MSAA = 1920 * 1080 * 8 * 4
  assert.equal(estimateTextureBytes({ size: [1920, 1080, 1], format: 'rgba16float', sampleCount: 4 }), 1920 * 1080 * 8 * 4);
  // 256x256 bc1-rgba-unorm = (64 * 64) * 8 = 32,768 B (0.5 B/px)
  assert.equal(estimateTextureBytes({ size: [256, 256, 1], format: 'bc1-rgba-unorm' }), 64 * 64 * 8);
  // Classification: depth / MSAA / RT-only -> renderTarget; sampled COPY_DST / STORAGE -> asset
  assert.equal(classifyTexture({ format: 'depth32float', usage: 0x10 }), 'renderTarget');
  assert.equal(classifyTexture({ format: 'rgba8unorm', sampleCount: 4, usage: 0x10 }), 'renderTarget');
  assert.equal(classifyTexture({ format: 'rgba8unorm', usage: 0x06 }), 'asset'); // TEXTURE_BINDING | COPY_DST

  class FakeBuffer { destroy() {} }
  class FakeTexture { destroy() {} }
  class FakeDevice {
    createBuffer() { return new FakeBuffer(); }
    createTexture() { return new FakeTexture(); }
    destroy() {}
  }

  hookGpu({ DeviceCtor: FakeDevice, BufferCtor: FakeBuffer, TextureCtor: FakeTexture, force: true });
  const base = gpu.snapshot();
  gpu.resetPeak();

  const dev = new FakeDevice();
  const buf = dev.createBuffer({ size: 2 * 1048576 });
  const assetTex = dev.createTexture({ size: [512, 512, 1], format: 'rgba8unorm', usage: 0x06 }); // 1 MB asset
  const rtTex = dev.createTexture({ size: [512, 512, 1], format: 'depth32float', usage: 0x10 }); // 1 MB RT

  const delta = gpu.deltaFrom(base);
  assert.equal(delta.assetMB, 3);
  assert.equal(delta.renderTargetMB, 1);
  assert.equal(delta.totalMB, 4);

  buf.destroy(); assetTex.destroy(); rtTex.destroy();
  const afterFree = gpu.deltaFrom(base);
  assert.equal(afterFree.totalMB, 0);
  assert.equal(afterFree.peakTotalMB, 4);
  assert.equal(afterFree.peakAssetMB, 3);
});

// ============================================================================
// 5. Offline CI `--gate` Evaluator & Pinned Three.js Check (`bench/gate.mjs`)
// ============================================================================
test('gate.mjs: parses pinned Three.js version offline and evaluates Policy R4 reports', () => {
  assert.equal(parseThreeVersion('^0.187.0').revision, 187);
  assert.equal(parseThreeVersion('r187').revision, 187);

  const matchCheck = checkPinnedThreeVersion({ threeVersion: 'r187' }, ROOT);
  assert.equal(matchCheck.pinnedRevision, 187);
  assert.equal(matchCheck.match, true);

  const mismatchCheck = checkPinnedThreeVersion({ threeVersion: 'r180' }, ROOT);
  assert.equal(mismatchCheck.match, false);

  const mockReport = {
    timestamp: '2026-12-14T18:00:00Z',
    resolution: '1920x1080',
    runs: 10,
    windowMs: 2000,
    threeVersion: 'r187',
    rows: {
      'P-01': { ok: true, gelatinMs: 1.0, threeMs: 3.0, wallRatio: 3.0, wallCi95: [2.8, 3.2] },
      'P-10': { ok: true, gelatinMs: 0.20, threeMs: 0.25, wallRatio: 1.25, cpuRatio: 3.2, cpuCi95: [2.9, 3.5], gpuRatio: 1.0 },
      'P-25': { ok: true, gelatinAssetMB: 20, gelatinTotalMB: 60, threeAssetMB: 55, threeTotalMB: 95, assetRatio: 2.75, totalRatio: 1.58 },
    },
  };
  const ev = evaluateGateReport(mockReport, { rootDir: ROOT });
  assert.equal(ev.passed, true);
  assert.equal(ev.counts.green, 3);
  const md = formatGateMarkdown(ev, mockReport);
  assert.match(md, /P-01/);
  assert.match(md, /P-10/);
  assert.match(md, /P-25/);
});

// ============================================================================
// 6. Agent Authoring Eval Scaffolding (`bench/agent-eval.mjs`)
// ============================================================================
test('agent-eval.mjs: 30 prompts validate cleanly and dry-run scoring aggregates correctly', () => {
  assert.equal(AGENT_EVAL_PROMPTS.length, 30);
  const dry = runDryRun();
  assert.equal(dry.validPrompts, 30);
  assert.equal(dry.summary.promptCount, 30);
  assert.equal(dry.summary.gelatin.firstTryPassRate, 1);

  const cmp = evaluateAgentBenchmark([
    {
      gelatin: scoreSubmission({ id: 'A-01', engine: 'gelatin', code: 'a\nb\n', tokensIn: 100, tokensOut: 100, retries: 0, lintOk: true, stillOk: true }),
      three: scoreSubmission({ id: 'A-01', engine: 'three', code: 'a\nb\nc\nd\n', tokensIn: 200, tokensOut: 300, retries: 1, lintOk: true, stillOk: true }),
    },
  ]);
  assert.equal(cmp.tokenEfficiencyRatio, 2.5);
  assert.equal(cmp.locEfficiencyRatio, 2);
});
