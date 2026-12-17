/**
 * @module @gelatin/engine/stats
 * Pure-JS statistical summaries, ABBA trial pairing, paired bootstrap 95% confidence intervals,
 * and Policy R4 gate evaluation (`bench/stats.mjs`).
 */

export interface SampleSummary {
  n: number;
  median: number | null;
  mean: number | null;
  iqr: number | null;
  q25: number | null;
  q75: number | null;
  p95: number | null;
  p99: number | null;
  min: number | null;
  max: number | null;
}

export interface BootstrapCIOptions {
  /** Number of bootstrap resamples. Default `10000`. */
  resamples?: number;
  /** Two-sided significance level (`0.05` = 95% CI). Default `0.05`. */
  alpha?: number;
  /** Deterministic Mulberry32 seed. Default `0x5eed1234`. */
  seed?: number;
}

export interface PairedSpeedupResult {
  n: number;
  medianRatio: number | null;
  ratioOfMedians: number | null;
  ci95: [number, number] | null;
  pairedRatios: number[];
}

export interface PairedMetricAggregate {
  gelatin: SampleSummary;
  three: SampleSummary;
  medianRatio: number | null;
  ratioOfMedians: number | null;
  ci95: [number, number] | null;
  n: number;
}

export type PolicyR4Kind = 'substantive' | 'near-floor' | 'first-frame' | 'vram' | 'bundle';

export interface PolicyR4Row {
  id?: string;
  kind?: PolicyR4Kind;
  unmeasured?: boolean;
  ok?: boolean;
  error?: string;
  wallRatio?: number | null;
  ratio?: number | null;
  cpuRatio?: number | null;
  gpuRatio?: number | null;
  assetRatio?: number | null;
  totalRatio?: number | null;
  wallCi95?: readonly [number, number] | null;
  cpuCi95?: readonly [number, number] | null;
  gelatinMs?: number | null;
  targetMs?: number;
}

export interface PolicyR4Options {
  /** Enforce strict lower CI floor (`2.5x` vs `2.25x`). Default `false`. */
  strictCi?: boolean;
}

export interface PolicyR4Verdict {
  status: 'unmeasured' | 'green' | 'yellow' | 'red';
  icon: string;
  passed: boolean;
  strictGpu25x?: boolean;
  reason: string;
}

/** R-7 linear-interpolated quantile on an already-sorted ascending numeric array. */
export declare function quantile(sorted: ArrayLike<number>, p: number): number;

/** Summarizes a numeric sample array: median, IQR, p95, p99, mean, min, and max. */
export declare function summarize(samples: Iterable<number> | null | undefined): SampleSummary;

/** Generates `runs` interleaved ABBA pairs cancelling monotonic thermal/clock drift. */
export declare function abbaPairs<A = string, B = string>(runs: number, a?: A, b?: B): Array<[A, B] | [B, A]>;

/** Computes paired speedup ratio (`baseline / candidate`) and deterministic bootstrap 95% CI. */
export declare function pairedSpeedupBootstrapCI(
  baselineSamples: ArrayLike<number> | null | undefined,
  candidateSamples: ArrayLike<number> | null | undefined,
  opts?: BootstrapCIOptions,
): PairedSpeedupResult;

/** Aggregates paired ABBA trial arrays for Three.js and Gelatin into summaries + bootstrap CI. */
export declare function aggregatePairedMetric(
  threeSamples: ArrayLike<number> | null | undefined,
  gelatinSamples: ArrayLike<number> | null | undefined,
  opts?: BootstrapCIOptions,
): PairedMetricAggregate;

/** Evaluates a benchmark row against Policy R4 speedup / parity gates. */
export declare function evaluatePolicyR4(row: PolicyR4Row | null | undefined, opts?: PolicyR4Options): PolicyR4Verdict;
