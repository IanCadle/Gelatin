/**
 * @module @gelatin/engine/testing
 * Headless Chrome launcher, cross-process GPU mutex lock, and local static test server (`scripts/chrome.mjs`).
 */

import type { GPUDevice } from './webgpu.js';

/** Absolute path to the `@gelatin/engine` package root directory. */
export declare const ROOT: string;

/** Default filesystem path for the cross-process GPU mutex lockfile. */
export declare const DEFAULT_GPU_LOCK_PATH: string;

/** Case-insensitive pattern matching CPU/software WebGPU & WebGL 2 adapters (`swiftshader`, `basic render`, `warp`, `llvmpipe`). */
export declare const SOFTWARE_ADAPTER_RE: RegExp;

/** Resolves after `ms` milliseconds. */
export declare function sleep(ms: number): Promise<void>;

/** Returns true when `process.argv` includes `name`. */
export declare function flag(name: string): boolean;

/** Reads the value following CLI flag `name` in `process.argv`, or returns `fallback` when absent. */
export declare function option(name: string): string | undefined;
export declare function option(name: string, fallback: string): string;
export declare function option(name: string, fallback?: string): string | undefined;

/** Returns true when `pid` refers to a currently live OS process. */
export declare function isPidAlive(pid: number): boolean;

export interface GpuLockOptions {
  /** Override lockfile path (defaults to `GELATIN_GPU_LOCK_PATH` or `DEFAULT_GPU_LOCK_PATH`). */
  lockPath?: string;
  /** Maximum milliseconds to wait for the GPU mutex before throwing. Default `600_000`. */
  timeoutMs?: number;
  /** Polling interval in milliseconds while waiting for the lock. Default `100`. */
  pollMs?: number;
  /** Age in milliseconds after which an unrefreshed lockfile is considered stale. Default `1_800_000`. */
  staleMs?: number;
  /** Diagnostic label stored inside the lockfile. Default `'gpu'`. */
  label?: string;
}

export interface GpuLockHandle {
  readonly lockPath: string;
  readonly pid: number;
  readonly token: string;
  readonly label: string;
  readonly acquiredAt: number;
  readonly released: boolean;
  release(): void;
}

/**
 * Acquires a cross-process filesystem mutex using atomic `wx` lockfile creation,
 * with stale-PID detection and automatic cleanup on process exit.
 */
export declare function acquireGpuLock(opts?: GpuLockOptions): Promise<GpuLockHandle>;

/** Runs `fn(lock)` while holding the cross-process GPU mutex, always releasing on completion or error. */
export declare function withGpuLock<T>(
  fn: (lock: GpuLockHandle) => Promise<T> | T,
  opts?: GpuLockOptions,
): Promise<T>;

export interface ServeOptions {
  /** TCP port on `127.0.0.1` (`0` selects an ephemeral port). Default `0`. */
  port?: number;
  /** In-memory virtual responses keyed by pathname (e.g. `'/index.html'`). */
  pages?: Record<string, string | Uint8Array>;
  /** Additional filesystem directory mounts keyed by URL prefix. */
  folders?: Record<string, string>;
  /** Emit COOP/COEP/CORP headers for local high-resolution benchmark pages (Policy R2). Default `false`. */
  coopCoep?: boolean;
  /** Additional HTTP response headers merged into every response. */
  headers?: Record<string, string>;
}

export interface ServeHandle {
  readonly url: string;
  close(): void;
}

/** Serves files and in-memory pages on `127.0.0.1`. */
export declare function serve(opts?: ServeOptions): Promise<ServeHandle>;

export interface GpuVramLedgerEntry {
  label: string;
  kind: 'texture' | 'buffer';
  count: number;
  bytes: number;
  mb: number;
}

export interface GpuVramLedgerSnapshot {
  liveBytes: number;
  peakBytes: number;
  texturesBytes: number;
  buffersBytes: number;
  liveMB: number;
  peakMB: number;
  texturesMB: number;
  buffersMB: number;
  liveTextures: number;
  liveBuffers: number;
  totalCreated: number;
  totalDestroyed: number;
  byLabel: GpuVramLedgerEntry[];
}

export interface GpuVramLedgerHandle {
  snapshot(topN?: number): GpuVramLedgerSnapshot;
  resetPeak(): void;
  uninstall(): void;
}

export interface GpuTextureDescriptorLike {
  size: readonly number[] | { width: number; height?: number; depthOrArrayLayers?: number };
  format?: string;
  dimension?: '1d' | '2d' | '3d';
  mipLevelCount?: number;
  sampleCount?: number;
  label?: string;
}

/** Exact minimum byte footprint of a `GPUTextureDescriptor` (format, mips, array/3D layers, and MSAA samples). */
export declare function estimateTextureBytes(desc: GpuTextureDescriptorLike | null | undefined): number;

/** Idempotently installs a device-level WebGPU allocation ledger wrapping `createBuffer` / `createTexture` / `.destroy()`. */
export declare function installGpuVramLedger(device: GPUDevice): GpuVramLedgerHandle | null;

/** Returns the installed WebGPU allocation ledger on `device`, or `null` when not installed. */
export declare function getGpuVramLedger(device: GPUDevice): GpuVramLedgerHandle | null;

export interface OpenChromeOptions {
  /** Use CPU software rendering (SwiftShader / WARP) instead of the hardware GPU. Default `false`. */
  cpu?: boolean;
  /** Throw a descriptive error in `goto()` if WebGPU or WebGL 2 resolves to a software or missing adapter. Default `false`. */
  requireHardware?: boolean;
  /** Viewport width in CSS pixels. Default `1280`. */
  width?: number;
  /** Viewport height in CSS pixels. Default `720`. */
  height?: number;
  /** Device pixel ratio (`Emulation.setDeviceMetricsOverride` `deviceScaleFactor`) for HiDPI testing. Default `1`. */
  dpr?: number;
  /** Disable vsync and frame-rate limiting (`--disable-gpu-vsync`, `--disable-frame-rate-limit`). Default `false`. */
  uncapped?: boolean;
  /** Enable `--enable-webgpu-developer-features` for unquantized timestamp queries. Default `false`. */
  developerFeatures?: boolean;
  /** Disable GPU shader/program/HTTP disk caches for cold-start measurements. Default `false`. */
  disableShaderCache?: boolean;
  /** Persistent Chrome profile directory (caller owns cleanup when provided). Default `null` (temp dir). */
  userDataDir?: string | null;
  /** Acquire the cross-process GPU mutex automatically. Default `!cpu`. */
  gpuLock?: boolean;
  /** Override lockfile path when `gpuLock` is enabled. */
  lockPath?: string;
  /** Override lock wait timeout in milliseconds. */
  lockTimeoutMs?: number;
  /** Diagnostic label stored in the GPU lockfile. */
  lockLabel?: string;
  /** Additional Chromium command-line flags. */
  extraArgs?: readonly string[];
}

export interface ChromeLogEntry {
  type: string;
  text: string;
}

export interface ChromeSession {
  readonly logs: ChromeLogEntry[];
  evaluate<T = unknown>(expression: string): Promise<T>;
  close(): Promise<void>;
  adapters: Record<string, string> | null;
  readonly userDir: string;
  readonly gpuLock: GpuLockHandle | null;
  said(): string;
  goto(url: string, ready?: string, timeout?: number): Promise<void>;
  screenshot(file?: string): Promise<string>;
}

/** Launches headless Chrome with CDP evaluation and automatic GPU-mutex serialization. */
export declare function openChrome(opts?: OpenChromeOptions): Promise<ChromeSession>;
