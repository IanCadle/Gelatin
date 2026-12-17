/**
 * @module @gelatin/engine/frames
 * Neutral GPU frame timing, TDR-safe `timeWindow` / `timeRaf` benchmark harnesses,
 * shared WebGPU `GPUDevice` harness, and pass-level `timestamp-query` profiler (`scripts/frames.mjs`).
 */

import type { GPUAdapter, GPUCommandEncoder, GPUDevice, GPUQueue } from './webgpu.js';

export interface TimestampProfilerOptions {
  /** Maximum query slots per chunk (clamped to `[64, 4096]`, even). Default `4096`. */
  maxQueries?: number;
  /** Optional `GPUCommandEncoder` constructor override (useful in Node mock tests). */
  EncoderCtor?: { prototype: Pick<GPUCommandEncoder, 'beginRenderPass' | 'beginComputePass'> };
}

export interface TimestampProfilerSummary {
  hasTimestamps: boolean;
  gpuMsPerFrame: number | null;
  gpuSpanMsPerFrame: number | null;
  gpuPassesPerFrame: number | null;
  timestampedFrames: number;
}

export interface TimestampProfiler {
  readonly hasTimestamps: boolean;
  readonly capacity?: number;
  readonly usedSlots?: number;
  beginFrame(): void;
  endFrame(): void;
  resolveChunk(): Promise<void>;
  reset(): void;
  summary(): TimestampProfilerSummary;
  dispose(): void;
}

/** Installs a neutral pass-level `timestamp-query` profiler on a harness-owned `GPUDevice`. */
export declare function installTimestampProfiler(
  device: GPUDevice,
  opts?: TimestampProfilerOptions,
): TimestampProfiler;

export interface SharedGpuHarnessOptions {
  /** Request `timestamp-query` when supported by the adapter. Default `true`. */
  enableTimestamps?: boolean;
  /** Restrict features to WebGPU 1.0 baseline (`core-features-and-limits` + optional `timestamp-query`). Default `false`. */
  forceBaseline?: boolean;
  /** Maximum query slots allocated by the attached timestamp profiler. Default `4096`. */
  maxQueries?: number;
}

export interface SharedGpuHarness {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly profiler: TimestampProfiler;
  readonly hasTimestamps: boolean;
  readonly features: string[];
  dispose(): void;
}

/** Creates one shared WebGPU `GPUAdapter` + `GPUDevice` with harness-only `timestamp-query` profiling. */
export declare function createSharedGpuHarness(opts?: SharedGpuHarnessOptions): Promise<SharedGpuHarness>;

export interface FrameTimeResult {
  frames: number;
  wallMsPerFrame: number;
  uncappedFps: number;
}

export interface TimeWindowOptions {
  minMs?: number;
  minFrames?: number;
  maxFrames?: number;
  chunkMs?: number;
  maxChunkFrames?: number;
  profiler?: TimestampProfiler | null;
}

export interface TimeWindowResult {
  frames: number;
  chunks: number;
  elapsedMs: number | null;
  wallMsPerFrame: number | null;
  uncappedFps: number;
  cpuMsPerFrame: number | null;
  cpuMedianMs: number | null;
  cpuIqrMs: number | null;
  cpuP95Ms: number | null;
  cpuP99Ms: number | null;
  gpuMsPerFrame: number | null;
  gpuSpanMsPerFrame: number | null;
  gpuPassesPerFrame: number | null;
  timestampedFrames: number;
}

export interface TimeRafOptions {
  minMs?: number;
  minFrames?: number;
  maxFrames?: number;
  warmupFrames?: number;
}

export interface TimeRafResult {
  frames: number;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  iqr: number | null;
  mean: number | null;
  min: number | null;
  max: number | null;
}

export interface FrameCounterHandle {
  draw(render: () => unknown): void;
  readonly sent: number;
  time(queue: Pick<GPUQueue, 'onSubmittedWorkDone'>, count: number, render: (frameIndex: number) => unknown): Promise<FrameTimeResult>;
  timeWindow(queue: Pick<GPUQueue, 'onSubmittedWorkDone'>, render: (frameIndex: number) => unknown, opts?: TimeWindowOptions): Promise<TimeWindowResult>;
  timeRaf(render: (frameIndex: number) => unknown, opts?: TimeRafOptions): Promise<TimeRafResult>;
  warmUp(queue: Pick<GPUQueue, 'onSubmittedWorkDone'>, render: (frameIndex: number) => unknown, ms?: number): Promise<void>;
}

/** Instruments `GPUQueue.prototype.submit` and measures wall, CPU encode, GPU timestamp, and rAF frame timings. */
export declare function frameCounter(Queue?: { prototype: Pick<GPUQueue, 'submit'> }): FrameCounterHandle;
