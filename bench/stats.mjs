// Pure-JS statistical & Policy R4 gate evaluation utilities (usable in both Node and browser).
// No floor subtraction is performed anywhere (Policy R4).

/** R-7 linear-interpolated quantile on an already-sorted ascending numeric array. */
export function quantile(sorted, p) {
  const n = sorted.length;
  if (!n) return NaN;
  if (n === 1) return sorted[0];
  const clamped = Math.max(0, Math.min(1, p));
  const pos = (n - 1) * clamped;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** Summarizes a numeric sample array: median, IQR, p95, p99, mean, min, max. */
export function summarize(samples) {
  const clean = [];
  for (const v of samples ?? []) {
    if (typeof v === 'number' && Number.isFinite(v)) clean.push(v);
  }
  const n = clean.length;
  if (!n) {
    return { n: 0, median: null, mean: null, iqr: null, q25: null, q75: null, p95: null, p99: null, min: null, max: null };
  }
  const sorted = clean.slice().sort((a, b) => a - b);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += sorted[i];
  const q25 = quantile(sorted, 0.25);
  const median = quantile(sorted, 0.5);
  const q75 = quantile(sorted, 0.75);
  return {
    n,
    median,
    mean: sum / n,
    iqr: q75 - q25,
    q25,
    q75,
    p95: quantile(sorted, 0.95),
    p99: quantile(sorted, 0.99),
    min: sorted[0],
    max: sorted[n - 1],
  };
}

/**
 * Generates `runs` interleaved ABBA pairs:
 *   run 0 -> [a, b], run 1 -> [b, a], run 2 -> [a, b], run 3 -> [b, a], ...
 * Yields exact paired observations cancelling monotonic thermal/clock drift.
 */
export function abbaPairs(runs, a = 'gelatin', b = 'three') {
  const count = Math.max(1, Math.floor(runs));
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = (i & 1) === 0 ? [a, b] : [b, a];
  }
  return out;
}

/** Deterministic Mulberry32 PRNG for reproducible bootstrap confidence intervals. */
function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Computes paired speedup ratio (baseline / candidate, where lower is better so >1 means candidate is faster)
 * along with a paired bootstrap 95% CI over the median paired ratio.
 */
export function pairedSpeedupBootstrapCI(
  baselineSamples,
  candidateSamples,
  { resamples = 10000, alpha = 0.05, seed = 0x5eed1234 } = {},
) {
  const len = Math.min(baselineSamples?.length ?? 0, candidateSamples?.length ?? 0);
  const base = [];
  const cand = [];
  const ratios = [];
  for (let i = 0; i < len; i++) {
    const b = baselineSamples[i];
    const c = candidateSamples[i];
    if (typeof b === 'number' && Number.isFinite(b) && typeof c === 'number' && Number.isFinite(c) && b > 0 && c > 0) {
      base.push(b);
      cand.push(c);
      ratios.push(b / c);
    }
  }
  const n = ratios.length;
  if (!n) {
    return { n: 0, medianRatio: null, ratioOfMedians: null, ci95: null, pairedRatios: [] };
  }

  const sortedRatios = ratios.slice().sort((a, b) => a - b);
  const medianRatio = quantile(sortedRatios, 0.5);
  const baseMed = quantile(base.slice().sort((a, b) => a - b), 0.5);
  const candMed = quantile(cand.slice().sort((a, b) => a - b), 0.5);
  const ratioOfMedians = baseMed / Math.max(1e-9, candMed);

  if (n === 1) {
    return { n: 1, medianRatio, ratioOfMedians, ci95: [medianRatio, medianRatio], pairedRatios: ratios };
  }

  const rng = mulberry32(seed);
  const boot = new Float64Array(resamples);
  const draw = new Float64Array(n);
  for (let r = 0; r < resamples; r++) {
    for (let i = 0; i < n; i++) {
      draw[i] = ratios[Math.floor(rng() * n)];
    }
    draw.sort();
    boot[r] = quantile(draw, 0.5);
  }
  boot.sort();
  const lo = quantile(boot, alpha / 2);
  const hi = quantile(boot, 1 - alpha / 2);
  return {
    n,
    medianRatio,
    ratioOfMedians,
    ci95: [lo, hi],
    pairedRatios: ratios,
  };
}

/**
 * Aggregates paired ABBA trial arrays for Gelatin and Three.js into full summary + bootstrap CIs
 * for wall ms, CPU encode/JS ms, GPU timestamp ms, and rAF p50/p95/p99.
 */
export function aggregatePairedMetric(threeSamples, gelatinSamples, opts = {}) {
  const three = summarize(threeSamples);
  const gelatin = summarize(gelatinSamples);
  const speedup = pairedSpeedupBootstrapCI(threeSamples, gelatinSamples, opts);
  return {
    gelatin,
    three,
    medianRatio: speedup.medianRatio,
    ratioOfMedians: speedup.ratioOfMedians,
    ci95: speedup.ci95,
    n: speedup.n,
  };
}

/**
 * Policy R4 gate evaluation (v4.0 — NO floor subtraction!).
 *
 * `kind`:
 *   - 'substantive': medianRatio >= 2.5 and ci95[0] >= (strictCi ? 2.5 : 2.25)
 *   - 'near-floor' (P-10, P-12): CPU encode/JS >= 2.5x AND GPU ROP parity (gelatin <= 1.05x Three, i.e. gpuRatio >= 1/1.05) AND raw wall strictly faster (wallRatio > 1.0)
 *   - 'first-frame' (P-16a, P-16b): wallRatio >= 2.5x OR (wallRatio >= 1.8x with CPU >= 2.5x / GPU ROP parity, or beating target latency cap)
 *   - 'vram' (P-25): assetRatio >= 2.0x (target 2.5x) AND totalRatio >= 1/0.75 (total peak <= 0.75x Three)
 *   - 'bundle' (P-24): ratio >= 2.5x
 */
export function evaluatePolicyR4(row, { strictCi = false } = {}) {
  const ciFloor = strictCi ? 2.5 : 2.25;
  if (!row || row.unmeasured) {
    return { status: 'unmeasured', icon: '⬜', passed: false, reason: 'not measured' };
  }
  if (row.ok === false) {
    return { status: 'red', icon: '🔴', passed: false, reason: row.error || 'run failed' };
  }

  const kind = row.kind ?? 'substantive';

  if (kind === 'near-floor') {
    const wallR = row.wallRatio;
    const cpuR = row.cpuRatio;
    const gpuR = row.gpuRatio;
    if (!(wallR > 0)) return { status: 'unmeasured', icon: '⬜', passed: false, reason: 'missing wall timing' };
    const cpuOk = cpuR != null && cpuR >= 2.5 && (!row.cpuCi95 || row.cpuCi95[0] >= ciFloor);
    const gpuParityOk = gpuR != null ? gpuR >= (1 / 1.05) : true;
    const strictGpuOk = gpuR != null && gpuR >= 2.5;
    const rawWin = wallR > 1.0;
    if (cpuOk && gpuParityOk && rawWin) {
      return {
        status: 'green',
        icon: '🟢',
        passed: true,
        strictGpu25x: strictGpuOk,
        reason: `R4 pass: CPU ${cpuR.toFixed(2)}x, GPU ${gpuR != null ? gpuR.toFixed(2) + 'x' : 'n/a'} (ROP parity), raw wall ${wallR.toFixed(2)}x`,
      };
    }
    if (rawWin) {
      return {
        status: 'yellow',
        icon: '🟡',
        passed: false,
        strictGpu25x: strictGpuOk,
        reason: `R4 partial: raw wall ${wallR.toFixed(2)}x, CPU ${cpuR != null ? cpuR.toFixed(2) + 'x' : 'n/a'}, GPU ${gpuR != null ? gpuR.toFixed(2) + 'x' : 'n/a'}`,
      };
    }
    return {
      status: 'red',
      icon: '🔴',
      passed: false,
      strictGpu25x: strictGpuOk,
      reason: `slower than Three.js (raw wall ${wallR.toFixed(2)}x)`,
    };
  }

  if (kind === 'first-frame') {
    const wallR = row.wallRatio;
    if (!(wallR > 0)) return { status: 'unmeasured', icon: '⬜', passed: false, reason: 'missing first-frame timing' };
    const ciOk = !row.wallCi95 || row.wallCi95[0] >= (strictCi ? 1.8 : 1.6);
    const targetCapMs = row.targetMs ?? (row.id === 'P-16a' ? 25 : 12);
    const underCap = row.gelatinMs != null && row.gelatinMs <= targetCapMs;
    if (wallR >= 2.5 && (!row.wallCi95 || row.wallCi95[0] >= ciFloor)) {
      return { status: 'green', icon: '🟢', passed: true, reason: `first-frame ${wallR.toFixed(2)}x faster` };
    }
    if (wallR >= 1.8 && ciOk && underCap) {
      return { status: 'green', icon: '🟢', passed: true, reason: `R4 first-frame ${wallR.toFixed(2)}x faster and ${row.gelatinMs.toFixed(1)} ms <= ${targetCapMs} ms cap` };
    }
    if (wallR > 1.0) {
      return { status: 'yellow', icon: '🟡', passed: false, reason: `faster (${wallR.toFixed(2)}x) but below R4 first-frame bar` };
    }
    return { status: 'red', icon: '🔴', passed: false, reason: `slower than Three.js (${wallR.toFixed(2)}x)` };
  }

  if (kind === 'vram') {
    const assetR = row.assetRatio;
    const totalR = row.totalRatio;
    if (!(assetR > 0) || !(totalR > 0)) {
      return { status: 'unmeasured', icon: '⬜', passed: false, reason: 'missing VRAM measurements' };
    }
    if (assetR >= 2.0 && totalR >= (1 / 0.75)) {
      return { status: 'green', icon: '🟢', passed: true, reason: `asset VRAM ${assetR.toFixed(2)}x smaller, total VRAM ${(1 / totalR).toFixed(2)}x of Three` };
    }
    if (assetR > 1.0 || totalR > 1.0) {
      return { status: 'yellow', icon: '🟡', passed: false, reason: `asset ${assetR.toFixed(2)}x, total ${totalR.toFixed(2)}x (need asset>=2.0x & total<=0.75x)` };
    }
    return { status: 'red', icon: '🔴', passed: false, reason: `more VRAM than Three.js (asset ${assetR.toFixed(2)}x, total ${totalR.toFixed(2)}x)` };
  }

  if (kind === 'bundle') {
    const r = row.wallRatio ?? row.ratio;
    if (!(r > 0)) return { status: 'unmeasured', icon: '⬜', passed: false, reason: 'missing bundle size' };
    if (r >= 2.5) return { status: 'green', icon: '🟢', passed: true, reason: `${r.toFixed(2)}x smaller` };
    if (r > 1.0) return { status: 'yellow', icon: '🟡', passed: false, reason: `${r.toFixed(2)}x smaller (< 2.5x)` };
    return { status: 'red', icon: '🔴', passed: false, reason: `larger than Three.js (${r.toFixed(2)}x)` };
  }

  // Substantive speed row
  const r = row.wallRatio;
  if (!(r > 0)) return { status: 'unmeasured', icon: '⬜', passed: false, reason: 'missing timing' };
  const ciLo = row.wallCi95 ? row.wallCi95[0] : r;
  if (r >= 2.5 && ciLo >= ciFloor) {
    return { status: 'green', icon: '🟢', passed: true, reason: `${r.toFixed(2)}x (95% CI [${ciLo.toFixed(2)}, ${(row.wallCi95?.[1] ?? r).toFixed(2)}])` };
  }
  if (r > 1.0) {
    return { status: 'yellow', icon: '🟡', passed: false, reason: `${r.toFixed(2)}x (CI lo ${ciLo.toFixed(2)}x; need >= 2.5x & CI >= ${ciFloor}x)` };
  }
  return { status: 'red', icon: '🔴', passed: false, reason: `slower than Three.js (${r.toFixed(2)}x)` };
}
