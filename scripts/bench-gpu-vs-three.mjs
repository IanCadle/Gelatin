#!/usr/bin/env node
// Gelatin vs Three.js — Statistically Sound WebGPU Head-to-Head Benchmark & Policy R4 CI Gate
//
// Features (Phase 0A):
//   - Interleaved ABBA runs (--runs 10 default in gate mode; --quick for 2 runs / 400ms windows)
//   - Timed sample windows (>= 2000ms in gate mode) in TDR-safe bounded GPU chunks
//   - Median, IQR, p95/p99, and paired bootstrap 95% CI of speedup ratios (bench/stats.mjs)
//   - Shared-device harness-only WebGPU timestamp-query (--enable-webgpu-developer-features) neutrally
//     wrapping beginRenderPass / beginComputePass for both engines -> GPU ms + CPU encode/JS ms +
//     raw wall ms + rAF-presented p50/p95/p99 (Policy R4 — NO floor subtraction!)
//   - Cold (P-16a, fresh user-data-dir + disabled shader cache) vs Warm (P-16b) first-frame timing (no rAF jitter)
//   - No pre-warmed Three.js meshopt WASM before tColdT0 (separate lazy meshlet chunk)
//   - Three.js counterpart for Occluded City (P-17), 5 live-edit rows (P-18..P-22), P-23 (10k moving),
//     P-25 neutral hookGpu() VRAM (asset VRAM vs total VRAM), and P-27 (TAA moving on textured background)
//   - Offline --gate CI mode reading committed JSON & comparing pinned package.json Three.js version (no npm network check)
//   - Cross-process GPU mutex lock via scripts/chrome.mjs (@gelatin/engine/testing)
//
// Usage:
//   node scripts/bench-gpu-vs-three.mjs [--quick] [--prod] [--runs 10] [--window-ms 2000] [--res 1920x1080]
//     [--only build,ladder,scene2,shadows,city,moving,edits,firstframe,taa] [--no-raf] [--no-timestamps] [--cpu]
//   node scripts/bench-gpu-vs-three.mjs --gate [dist/gpu-bench-report.json] [--strict-ci] [--report-only] [--markdown out.md]

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { brotliCompressSync, inflateSync, constants as zlibConstants } from 'node:zlib';
import { build } from 'esbuild';
import { ROOT, flag, openChrome, option, serve } from './chrome.mjs';
import { abbaPairs, aggregatePairedMetric, quantile, summarize } from '../bench/stats.mjs';
import { evaluateGateReport, formatGateMarkdown } from '../bench/gate.mjs';
import { computeV1Metrics, evaluateVisualParity } from '../bench/visual-metrics.mjs';

const DIST_DIR = path.join(ROOT, 'dist');
const SHOTS_DIR = path.join(DIST_DIR, 'shots');

// ============================================================================
// 0A. Pure-Node Visual Parity (PNG Decode + 5-Scale MS-SSIM + 16x16 Tile-Min)
//     + Production Bundle Builder (`--prod`) + Git/CLI Provenance
// ============================================================================

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const MS_SSIM_WEIGHTS = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
}

/** Pure-Node zero-dependency 8-bit PNG decoder (RGB/RGBA/Gray/GrayA, filter types 0..4). */
export function decodePngRgba(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 33) throw new Error('Invalid PNG: truncated header');
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIG[i]) throw new Error('Invalid PNG: bad signature');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 8;
  let width = 0, height = 0, bitDepth = 0, colorType = 0, interlace = 0;
  const idatChunks = [];
  let idatBytes = 0;

  while (pos + 12 <= bytes.byteLength) {
    const len = dv.getUint32(pos, false);
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const dataStart = pos + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > bytes.byteLength) throw new Error(`Invalid PNG: truncated ${type} chunk`);
    if (type === 'IHDR') {
      width = dv.getUint32(dataStart, false);
      height = dv.getUint32(dataStart + 4, false);
      bitDepth = bytes[dataStart + 8];
      colorType = bytes[dataStart + 9];
      interlace = bytes[dataStart + 12];
    } else if (type === 'IDAT') {
      idatChunks.push(bytes.subarray(dataStart, dataEnd));
      idatBytes += len;
    } else if (type === 'IEND') {
      break;
    }
    pos = dataEnd + 4;
  }

  if (!(width > 0 && height > 0)) throw new Error('Invalid PNG: missing IHDR dimensions');
  if (bitDepth !== 8 || interlace !== 0) {
    throw new Error(`Unsupported PNG format: bitDepth=${bitDepth}, interlace=${interlace}`);
  }
  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 4 ? 2 : colorType === 0 ? 1 : 0;
  if (!channels) throw new Error(`Unsupported PNG colorType=${colorType}`);

  const compressed = new Uint8Array(idatBytes);
  let off = 0;
  for (const ch of idatChunks) { compressed.set(ch, off); off += ch.byteLength; }
  const stride = width * channels;
  const expectedRaw = height * (stride + 1);
  const inflated = inflateSync(compressed, { maxOutputLength: expectedRaw + 64 });
  if (inflated.byteLength < expectedRaw) {
    throw new Error(`Invalid PNG: inflated ${inflated.byteLength} < expected ${expectedRaw} bytes`);
  }

  const recon = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const srcOff = y * (stride + 1);
    const filter = inflated[srcOff];
    const rowOff = y * stride;
    const prevOff = (y - 1) * stride;
    for (let x = 0; x < stride; x++) {
      const raw = inflated[srcOff + 1 + x];
      const a = x >= channels ? recon[rowOff + x - channels] : 0;
      const b = y > 0 ? recon[prevOff + x] : 0;
      const c = (x >= channels && y > 0) ? recon[prevOff + x - channels] : 0;
      let val;
      if (filter === 0) val = raw;
      else if (filter === 1) val = (raw + a) & 0xff;
      else if (filter === 2) val = (raw + b) & 0xff;
      else if (filter === 3) val = (raw + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) val = (raw + paethPredictor(a, b, c)) & 0xff;
      else throw new Error(`Invalid PNG scanline filter ${filter}`);
      recon[rowOff + x] = val;
    }
  }

  const rgba = new Uint8Array(width * height * 4);
  if (channels === 4) {
    rgba.set(recon);
  } else {
    for (let i = 0; i < width * height; i++) {
      const s = i * channels, d = i * 4;
      if (channels === 3) {
        rgba[d] = recon[s]; rgba[d + 1] = recon[s + 1]; rgba[d + 2] = recon[s + 2]; rgba[d + 3] = 255;
      } else if (channels === 2) {
        rgba[d] = rgba[d + 1] = rgba[d + 2] = recon[s]; rgba[d + 3] = recon[s + 1];
      } else {
        rgba[d] = rgba[d + 1] = rgba[d + 2] = recon[s]; rgba[d + 3] = 255;
      }
    }
  }
  return { width, height, data: rgba };
}

function rgbaToLuma(img) {
  const { width, height, data } = img;
  const n = width * height;
  const lum = new Float32Array(n);
  const isFloat = data instanceof Float32Array || data instanceof Float64Array;
  const inv = isFloat ? 1 : (1 / 255);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    lum[i] = (0.2126 * data[o] + 0.7152 * data[o + 1] + 0.0722 * data[o + 2]) * inv;
  }
  return lum;
}

function downsampleLuma2x(src, w, h) {
  const nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1);
  const dst = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const y0 = y * 2, y1 = Math.min(h - 1, y0 + 1);
    for (let x = 0; x < nw; x++) {
      const x0 = x * 2, x1 = Math.min(w - 1, x0 + 1);
      dst[y * nw + x] = 0.25 * (src[y0 * w + x0] + src[y0 * w + x1] + src[y1 * w + x0] + src[y1 * w + x1]);
    }
  }
  return { lum: dst, w: nw, h: nh };
}

function ssimRegionStats(a, b, width, x0, y0, rw, rh) {
  const area = Math.max(1, rw * rh);
  let ma = 0, mb = 0;
  for (let y = y0; y < y0 + rh; y++) {
    const row = y * width;
    for (let x = x0; x < x0 + rw; x++) { ma += a[row + x]; mb += b[row + x]; }
  }
  ma /= area; mb /= area;
  let va = 0, vb = 0, cov = 0;
  for (let y = y0; y < y0 + rh; y++) {
    const row = y * width;
    for (let x = x0; x < x0 + rw; x++) {
      const da = a[row + x] - ma, db = b[row + x] - mb;
      va += da * da; vb += db * db; cov += da * db;
    }
  }
  va /= area; vb /= area; cov /= area;
  const C1 = 0.01 * 0.01, C2 = 0.03 * 0.03;
  const l = (2 * ma * mb + C1) / (ma * ma + mb * mb + C1);
  const cs = (2 * cov + C2) / (va + vb + C2);
  return { l: Math.max(0, l), cs: Math.max(0, cs), ssim: l * cs };
}

function scaleMeanSsim(a, b, w, h, win = 8) {
  const step = Math.max(1, Math.min(win, Math.min(w, h)));
  let lSum = 0, csSum = 0, count = 0;
  for (let y = 0; y <= h - step; y += step) {
    for (let x = 0; x <= w - step; x += step) {
      const st = ssimRegionStats(a, b, w, x, y, step, step);
      lSum += st.l; csSum += st.cs; count++;
    }
  }
  if (!count) return ssimRegionStats(a, b, w, 0, 0, w, h);
  return { l: lSum / count, cs: csSum / count };
}

/**
 * Compute Wang et al. (2003) 5-scale MS-SSIM and 16x16 tile-grid worst-tile (tile-min & tile-p5) SSIM
 * so localized culling/shading bugs cannot hide behind global averages or 64x36 `filled()` checks.
 */
export function computeMsSsimAndTileMin(imgA, imgB, { gridSize = 16 } = {}) {
  if (imgA.width !== imgB.width || imgA.height !== imgB.height) {
    throw new Error(`Image size mismatch: ${imgA.width}x${imgA.height} vs ${imgB.width}x${imgB.height}`);
  }
  const { width, height } = imgA;
  let lumA = rgbaToLuma(imgA);
  let lumB = rgbaToLuma(imgB);

  // 16x16 tile-grid SSIM on full-resolution luminance
  const cols = Math.max(1, Math.min(gridSize, width));
  const rows = Math.max(1, Math.min(gridSize, height));
  const tileScores = [];
  let tileMinSsim = Infinity;
  let worstTile = { col: 0, row: 0, ssim: 1 };

  for (let r = 0; r < rows; r++) {
    const y0 = Math.floor((r * height) / rows);
    const y1 = Math.max(y0 + 1, Math.floor(((r + 1) * height) / rows));
    for (let c = 0; c < cols; c++) {
      const x0 = Math.floor((c * width) / cols);
      const x1 = Math.max(x0 + 1, Math.floor(((c + 1) * width) / cols));
      const { ssim } = ssimRegionStats(lumA, lumB, width, x0, y0, x1 - x0, y1 - y0);
      tileScores.push(ssim);
      if (ssim < tileMinSsim) {
        tileMinSsim = ssim;
        worstTile = { col: c, row: r, ssim: Number(ssim.toFixed(5)) };
      }
    }
  }
  const sortedTiles = [...tileScores].sort((a, b) => a - b);
  const tileP5Ssim = quantile(sortedTiles, 0.05);

  // 5-scale MS-SSIM
  let curW = width, curH = height;
  let prod = 1;
  let weightSum = 0;
  for (let s = 0; s < MS_SSIM_WEIGHTS.length; s++) {
    const { l, cs } = scaleMeanSsim(lumA, lumB, curW, curH, 8);
    const w = MS_SSIM_WEIGHTS[s];
    const term = s === MS_SSIM_WEIGHTS.length - 1 ? Math.max(1e-6, l * cs) : Math.max(1e-6, cs);
    prod *= Math.pow(term, w);
    weightSum += w;
    if (s + 1 < MS_SSIM_WEIGHTS.length && curW >= 4 && curH >= 4) {
      const dA = downsampleLuma2x(lumA, curW, curH);
      const dB = downsampleLuma2x(lumB, curW, curH);
      lumA = dA.lum; lumB = dB.lum; curW = dA.w; curH = dA.h;
    } else if (s + 1 < MS_SSIM_WEIGHTS.length) {
      // Small image: evaluate remaining weight on coarsest scale cleanly
      const remW = MS_SSIM_WEIGHTS.slice(s + 1).reduce((a, b) => a + b, 0);
      prod *= Math.pow(Math.max(1e-6, l * cs), remW);
      weightSum += remW;
      break;
    }
  }
  const msSsim = Math.max(0, Math.min(1, weightSum > 0 ? Math.pow(prod, 1 / weightSum) : prod));
  return {
    msSsim: Number(msSsim.toFixed(5)),
    tileMinSsim: Number(tileMinSsim.toFixed(5)),
    tileP5Ssim: Number((tileP5Ssim ?? tileMinSsim).toFixed(5)),
    tileCount: tileScores.length,
    worstTile,
  };
}

function loadBenchImage(input) {
  if (typeof input === 'string') return decodePngRgba(fs.readFileSync(input));
  if (input instanceof Uint8Array || Buffer.isBuffer(input)) return decodePngRgba(input);
  if (input && typeof input === 'object' && input.width && input.height && input.data) return input;
  throw new TypeError('Expected PNG path, PNG Uint8Array/Buffer, or { width, height, data } image');
}

/**
 * Evaluate objective visual parity between a paired Gelatin vs Three.js screenshot using
 * `bench/visual-metrics.mjs` (`computeV1Metrics` + `evaluateVisualParity`) and 5-scale MS-SSIM + 16x16 tile-min SSIM.
 */
export function evaluateBenchPairVisualParity(gelatinInput, threeInput, opts = {}) {
  const gImg = loadBenchImage(gelatinInput);
  const tImg = loadBenchImage(threeInput);
  const v1 = computeV1Metrics(gImg, tImg, opts);
  const struct = computeMsSsimAndTileMin(gImg, tImg, opts);
  const minMsSsim = opts.minMsSsim ?? 0.75;
  const minTileMinSsim = opts.minTileMinSsim ?? 0.35;
  const parityCheck = evaluateVisualParity(
    v1,
    opts.referenceV1 ?? { flipLike: { mean: 0 } },
    {
      maxAbsoluteFlipDelta: opts.maxAbsoluteFlipDelta ?? 0.25,
      maxRelativeRegression: opts.maxRelativeRegression ?? 0.05,
      omittedFeatures: opts.omittedFeatures ?? [],
    },
  );
  const passed = Boolean(parityCheck.passed && struct.msSsim >= minMsSsim && struct.tileMinSsim >= minTileMinSsim);
  return {
    passed,
    width: gImg.width,
    height: gImg.height,
    msSsim: struct.msSsim,
    tileMinSsim: struct.tileMinSsim,
    tileP5Ssim: struct.tileP5Ssim,
    worstTile: struct.worstTile,
    ssim: v1.ssim,
    psnr: v1.psnr,
    flipLike: v1.flipLike,
    oklabDeltaE: v1.oklabDeltaE,
    parityGate: parityCheck,
  };
}

/** Resolve dev ESM vs `--prod` minified `dist/bundles/*.min.mjs` entry URLs. */
export function resolveBenchImports(prod = false) {
  return prod
    ? {
        indexUrl: '/dist/bundles/gelatin.min.mjs',
        gpuUrl: '/dist/bundles/gelatin-gpu.min.mjs',
        meshletUrl: '/dist/bundles/gelatin-meshlet.min.mjs',
      }
    : {
        indexUrl: '/src/index.mjs',
        gpuUrl: '/src/gpu/index.mjs',
        meshletUrl: '/src/meshlet/index.mjs',
      };
}

/**
 * Build minified ESM production bundles (`dist/bundles/*.min.mjs`) for `--prod` benchmarking
 * separately from unminified dev ESM `/src/*.mjs`.
 */
export async function buildGelatinProdBundles({
  rootDir = ROOT,
  outDir = path.join(rootDir, 'dist', 'bundles'),
} = {}) {
  fs.mkdirSync(outDir, { recursive: true });
  const res = await build({
    absWorkingDir: rootDir,
    entryPoints: {
      gelatin: path.join(rootDir, 'src/index.mjs'),
      'gelatin-gpu': path.join(rootDir, 'src/gpu/index.mjs'),
      'gelatin-meshlet': path.join(rootDir, 'src/meshlet/index.mjs'),
    },
    outdir: outDir,
    entryNames: '[name].min',
    chunkNames: 'chunk-[hash].min',
    outExtension: { '.js': '.mjs' },
    bundle: true,
    splitting: true,
    minify: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    external: ['node:*'],
    metafile: true,
  });

  const files = {};
  let totalRawBytes = 0;
  let totalBrotliBytes = 0;
  for (const outRel of Object.keys(res.metafile.outputs)) {
    if (!outRel.endsWith('.mjs')) continue;
    const abs = path.resolve(rootDir, outRel);
    const buf = fs.readFileSync(abs);
    const br = brotliCompressSync(buf, { params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 } });
    const name = path.basename(abs);
    files[name] = {
      rawKB: Number((buf.length / 1024).toFixed(2)),
      brotliKB: Number((br.length / 1024).toFixed(2)),
    };
    totalRawBytes += buf.length;
    totalBrotliBytes += br.length;
  }

  return {
    outDir,
    entries: resolveBenchImports(true),
    files,
    totalRawKB: Number((totalRawBytes / 1024).toFixed(2)),
    totalBrotliKB: Number((totalBrotliBytes / 1024).toFixed(2)),
  };
}

/** Capture exact git commit SHA (`git rev-parse HEAD`), dirty state, and full CLI invocation for benchmark reports. */
export function collectBenchProvenance({
  rootDir = ROOT,
  argv = process.argv,
  prod = false,
} = {}) {
  let gitCommit = null;
  let gitDirty = null;
  try {
    gitCommit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: rootDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim() || null;
    const porcelain = execFileSync('git', ['status', '--porcelain'], { cwd: rootDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
    gitDirty = porcelain.trim().length > 0;
  } catch {
    // Allow running cleanly from a release tarball without .git metadata.
  }
  const safeArgv = Array.isArray(argv) ? argv.map(String) : [];
  return {
    gitCommit,
    gitDirty,
    cliInvocation: safeArgv.join(' '),
    cliArgs: safeArgv.slice(2),
    bundleMode: prod ? 'prod' : 'dev',
    minified: Boolean(prod),
    nodeVersion: process.version,
    platform: `${process.platform}-${process.arch}`,
  };
}

// ============================================================================
// 0B. Offline CI Gate Mode (`--gate [reportPath]`)
// ============================================================================
function runGateMode() {
  const gateIdx = process.argv.indexOf('--gate');
  const nextArg = process.argv[gateIdx + 1];
  const reportArg = nextArg && !nextArg.startsWith('--') ? nextArg : option('--report', path.join('dist', 'gpu-bench-report.json'));
  const reportPath = path.resolve(ROOT, reportArg);
  if (!fs.existsSync(reportPath)) {
    console.error(`Gate report not found: ${reportPath}`);
    process.exit(1);
  }
  const report = JSON.parse(fs.readFileSync(reportPath, 'utf8'));
  const perfPath = path.join(DIST_DIR, 'shared', 'perf.json');
  const perfReport = fs.existsSync(perfPath) ? JSON.parse(fs.readFileSync(perfPath, 'utf8')) : null;
  const evaluation = evaluateGateReport(report, {
    rootDir: ROOT,
    perfReport,
    strictCi: flag('--strict-ci'),
    requireAllMeasured: flag('--require-all'),
  });
  const md = formatGateMarkdown(evaluation, report);
  console.log(md);
  const mdOut = option('--markdown', null);
  if (mdOut) {
    const outFile = path.resolve(ROOT, mdOut);
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, md, 'utf8');
    console.log(`Markdown tracker written to ${outFile}`);
  }
  if (!evaluation.passed && !flag('--report-only')) {
    console.error(`GATE FAILED: ${evaluation.counts.green}/${evaluation.totalRows} green (${evaluation.counts.yellow} yellow, ${evaluation.counts.red} red, ${evaluation.counts.unmeasured} unmeasured); Three.js pinned match=${evaluation.versionCheck.match}.`);
    process.exitCode = 1;
  }
  process.exit(process.exitCode ?? 0);
}

// ============================================================================
// 1. Split Three.js Bundles (Core vs Lazy Meshlets -> NO pre-warmed WASM!)
// ============================================================================
async function buildThreeVirtualFiles({ minify = false } = {}) {
  const res = await build({
    absWorkingDir: ROOT,
    entryPoints: {
      three_core: path.join(ROOT, 'node_modules/three/build/three.webgpu.js'),
      three_tsl: path.join(ROOT, 'node_modules/three/build/three.tsl.js'),
      three_bloom: path.join(ROOT, 'node_modules/three/examples/jsm/tsl/display/BloomNode.js'),
      three_ao: path.join(ROOT, 'node_modules/three/examples/jsm/tsl/display/GTAONode.js'),
      three_traa: path.join(ROOT, 'node_modules/three/examples/jsm/tsl/display/TRAANode.js'),
      three_meshlets: path.join(ROOT, 'node_modules/three/examples/jsm/utils/MeshletGeometryUtils.js'),
      three_meshlet_pipe: path.join(ROOT, 'node_modules/three/examples/jsm/pipelines/MeshletDrawingPipeline.js'),
    },
    outdir: 'virtual_three',
    bundle: true,
    splitting: true,
    minify: Boolean(minify),
    write: false,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
  });
  const pages = {};
  for (const f of res.outputFiles) {
    const rel = path.relative(path.join(ROOT, 'virtual_three'), f.path).replace(/\\/g, '/');
    pages[`/__three/${rel}`] = Buffer.from(f.contents);
  }
  return pages;
}

// ============================================================================
// 2. Dedicated First-Frame Page (`/__firstframe.html`) for P-16a (Cold) & P-16b (Warm)
//    Zero `await raf()` phase jitter — times mount through first `onSubmittedWorkDone()`.
// ============================================================================
export function buildFirstFrameHtml({ width = 1280, height = 720, prod = false } = {}) {
  const { indexUrl } = resolveBenchImports(prod);
  return `<!doctype html>
<html><head><meta charset="utf-8">
<style>html,body,#stage{margin:0;padding:0;width:${width}px;height:${height}px;overflow:hidden;background:#070a10;}canvas{width:100%;height:100%;display:block;}</style>
</head>
<body><div id="stage"></div>
<script type="module">
const q = new URLSearchParams(location.search);
const engine = q.get('engine');
const stage = document.getElementById('stage');
const W = Number(q.get('w') || ${width}), H = Number(q.get('h') || ${height});
stage.style.width = W + 'px'; stage.style.height = H + 'px';

try {
  if (engine === 'gelatin') {
    const t0 = performance.now();
    const { mountViewer, createScene, geom } = await import('${indexUrl}');
    const tImport = performance.now();
    const sc = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0, waterLevel: -10000, sunDir: [0.3, 0.8, 0.5], sunIntensity: 3, ambientIntensity: 0.6, shadowStrength: 1 });
    const floorM = sc.addMaterial({ color: [0.8, 0.8, 0.8], roughness: 0.8 });
    const ballM = sc.addMaterial({ color: [0.8, 0.02, 0.02], roughness: 0.4 });
    sc.add('f', geom.plane(40, 40, 1, 1), floorM, { pos: [0, 0, 0], castShadow: false });
    sc.add('a', geom.sphere(1, 48, 32), ballM, { pos: [0, 1, 0] });
    const v = await mountViewer(stage, sc, { preferredBackend: 'webgpu', strictBackend: true, maxDpr: 1, continuous: false, autoFrame: false, pauseWhenHidden: false, msaa: 4, ssao: false, ssgi: false, shadowSize: 2048 });
    v.setCamera({ eye: [0, 3, 8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenTexturesReady();
    const tDraw0 = performance.now();
    await v.advance(1 / 60, { waitGpu: false });
    await v.renderer.device.queue.onSubmittedWorkDone();
    const tEnd = performance.now();
    window.__firstFrameResult = {
      ok: true,
      engine: 'gelatin',
      totalMs: Number((tEnd - t0).toFixed(3)),
      mountToPixelMs: Number((tEnd - tImport).toFixed(3)),
      importMs: Number((tImport - t0).toFixed(3)),
      firstDrawMs: Number((tEnd - tDraw0).toFixed(3)),
    };
    v.dispose();
  } else if (engine === 'three') {
    const t0 = performance.now();
    const THREE = await import('/__three/three_core.js');
    const tImport = performance.now();
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    stage.appendChild(canvas);
    const r = new THREE.WebGPURenderer({ canvas, antialias: true });
    r.setPixelRatio(1); r.setSize(W, H, false);
    r.toneMapping = THREE.AgXToneMapping;
    r.shadowMap.enabled = true;
    await r.init();
    const s = new THREE.Scene();
    s.background = new THREE.Color(0.25, 0.3, 0.4);
    const L = new THREE.DirectionalLight(0xffffff, 3);
    L.position.set(18, 48, 30); L.castShadow = true; L.shadow.mapSize.set(2048, 2048);
    s.add(L, new THREE.AmbientLight(0xffffff, 0.6));
    const fl = new THREE.Mesh(new THREE.PlaneGeometry(40, 40).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0xcccccc, roughness: 0.8 }));
    fl.position.set(0, 0, 0); fl.receiveShadow = true;
    const sp = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), new THREE.MeshStandardMaterial({ color: 0xcc0505, roughness: 0.4 }));
    sp.position.set(0, 1, 0); sp.castShadow = true; sp.receiveShadow = true;
    s.add(fl, sp);
    const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 200);
    cam.position.set(0, 3, 8); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
    const tDraw0 = performance.now();
    r.render(s, cam);
    await r.backend.device.queue.onSubmittedWorkDone();
    const tEnd = performance.now();
    window.__firstFrameResult = {
      ok: true,
      engine: 'three',
      totalMs: Number((tEnd - t0).toFixed(3)),
      mountToPixelMs: Number((tEnd - tImport).toFixed(3)),
      importMs: Number((tImport - t0).toFixed(3)),
      firstDrawMs: Number((tEnd - tDraw0).toFixed(3)),
    };
    await r.dispose();
  } else {
    window.__firstFrameResult = { ok: false, error: 'Unknown engine: ' + engine };
  }
} catch (e) {
  window.__firstFrameResult = { ok: false, engine, error: e?.message || String(e) };
}
window.__firstFrameDone = true;
</script></body></html>`;
}

// ============================================================================
// 3. Main Headless Chrome Benchmark Page (`/__bench.html`)
// ============================================================================
export function buildBenchHtml({ width = 1280, height = 720, prod = false, windowMs = 2000, minFrames = 10 } = {}) {
  const { indexUrl, gpuUrl, meshletUrl } = resolveBenchImports(prod);
  return `<!doctype html>
<html><head><meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; width: ${width}px; height: ${height}px; overflow: hidden; background: #070a10; }
  #stage { width: ${width}px; height: ${height}px; position: relative; }
  canvas { width: ${width}px; height: ${height}px; display: block; }
</style>
</head>
<body>
<div id="stage"></div>
<script type="module">
// Install neutral VRAM tracking BEFORE any GPUDevice or engine initializes (P-25).
import { hookGpu, gpu, box as neutralBox, quad as neutralQuad } from '/test/shared/lib.mjs';
hookGpu();

import * as THREE from '/__three/three_core.js';
import * as TSL from '/__three/three_tsl.js';
import { bloom } from '/__three/three_bloom.js';
import { ao } from '/__three/three_ao.js';
import { traa } from '/__three/three_traa.js';
import { frameCounter, createSharedGpuHarness } from '/scripts/frames.mjs';
import { summarize } from '/bench/stats.mjs';
import {
  createScene, geom, mountViewer, ENVIRONMENT_PRESETS,
  createPRNG, packCompactScatterFlat, erodeHeightfieldWasm,
  loadTerrainWasm, computeNormals, computeSurfaceDerivatives,
} from '${indexUrl}';
import { WebGpuCinemaRenderer } from '${gpuUrl}';
import { createHighPolyMeshletDemoMesh } from '/test/helpers/dense-mesh.mjs';

const stage = document.getElementById('stage');
const counter = frameCounter();
const query = new URLSearchParams(location.search);
const W = Number(query.get('w') || ${width});
const H = Number(query.get('h') || ${height});
const ENABLE_TS = query.get('ts') === '1';
const FORCE_BASELINE = query.get('baseline') === '1';
const IS_CPU = query.get('cpu') === '1';

// Lazy meshlet modules — NOT imported at page load so Three.js meshopt WASM is NEVER pre-warmed before tColdT0!
let gelatinMeshletMod = null;
let threeMeshletsMod = null;
let threeMeshletPipeMod = null;
let cachedGelatinAsset = null;

// One shared harness-owned GPUDevice with neutral pass-level timestamp-query (Policy R4)
let sharedGpu = null;
async function getSharedGpu() {
  if (sharedGpu) return sharedGpu;
  sharedGpu = await createSharedGpuHarness({ enableTimestamps: ENABLE_TS, forceBaseline: FORCE_BASELINE });
  return sharedGpu;
}

function makeCanvas() {
  stage.innerHTML = '';
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  stage.appendChild(c);
  return c;
}

const raf = () => new Promise((r) => requestAnimationFrame(r));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const round2 = (n) => Number(Number(n).toFixed(2));
const round3 = (n) => (n == null || !Number.isFinite(n) ? null : Number(n.toFixed(3)));

const SCULPTURE_MESH = createHighPolyMeshletDemoMesh({
  segmentsU: 256, segmentsV: 245, radius: 1.15, tube: 0.42, detailAmp: 0.09,
});

const PICTURE = new Uint8Array(256 * 256 * 4);
for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
  const v = 165 + (((x ^ y) & 31) * 2);
  PICTURE.set([v, Math.round(v * 0.85), Math.round(v * 0.52), 255], (y * 256 + x) * 4);
}

const CHECKER_TEX = new Uint8Array(256 * 256 * 4);
for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
  const c = ((x >> 4) ^ (y >> 4)) & 1 ? [210, 215, 225, 255] : [45, 58, 78, 255];
  CHECKER_TEX.set(c, (y * 256 + x) * 4);
}

const toGelatinRaw = (m) => geom.raw({
  positions: m.P,
  normals: m.N,
  uvs: m.U.map((v, i) => (i & 1) ? 1 - v : v),
  indices: m.I,
});
const makeGelBox = (w, h, d) => toGelatinRaw(neutralBox(w, h, d));
const makeGelQuad = (w, h, n = 1) => toGelatinRaw(neutralQuad(w, h, n));

function toThreeGeometry(mesh) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(mesh.positions), 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(mesh.normals), 3));
  if (mesh.uvs) geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(mesh.uvs), 2));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(mesh.indices), 1));
  geo.computeBoundingSphere();
  geo.computeBoundingBox();
  return geo;
}

function makeGridPositions(count, cols, spacing = 4.2) {
  const rows = Math.ceil(count / cols);
  const halfX = ((cols - 1) * spacing) * 0.5;
  const halfZ = ((rows - 1) * spacing) * 0.5;
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = col * spacing - halfX;
    const z = row * spacing - halfZ;
    const yaw = ((col * 7 + row * 13) % 12) * (Math.PI / 6);
    out[i] = { pos: [x, 0, z], rot: [0, yaw, 0], scale: [1, 1, 1] };
  }
  return out;
}

const TIERS = {
  '2M': {
    label: '2M tris (16 instances, 4x4 gallery)', count: 16, cols: 4, spacing: 4.2,
    views: {
      close: { eye: [0.0, 2.2, 9.6], target: [0.0, 0.0, 2.1], fov: 48, near: 0.1, far: 1500 },
      mid:   { eye: [0.0, 12.5, 19.5], target: [0.0, 0.0, 0.0], fov: 48, near: 0.1, far: 1500 },
      far:   { eye: [0.0, 28.0, 56.0], target: [0.0, 0.0, 0.0], fov: 48, near: 0.1, far: 1500 },
    },
  },
  '25M': {
    label: '25M tris (200 instances, 20x10 field)', count: 200, cols: 20, spacing: 4.2,
    views: { overview: { eye: [0.0, 14.0, 34.0], target: [0.0, 0.0, -6.0], fov: 48, near: 0.1, far: 1500 } },
  },
  '100M': {
    label: '100M tris (800 instances, 40x20 expanse)', count: 800, cols: 40, spacing: 4.2,
    views: { overview: { eye: [0.0, 20.0, 62.0], target: [0.0, 0.0, -14.0], fov: 48, near: 0.1, far: 1500 } },
  },
  '500M': {
    label: '500M tris (4,000 instances, 64x64 megalith city)', count: 4000, cols: 64, spacing: 4.2,
    views: { overview: { eye: [0.0, 28.0, 152.0], target: [0.0, 0.0, -18.0], fov: 48, near: 0.1, far: 2500 } },
  },
  '1B': {
    label: '1.0B tris (8,000 instances, 100x80 expanse)', count: 8000, cols: 100, spacing: 4.2,
    views: { overview: { eye: [0.0, 36.0, 200.0], target: [0.0, 0.0, -25.0], fov: 48, near: 0.2, far: 3000 } },
  },
  '10B': {
    label: '10.0B tris (80,000 instances, 320x250 megastructure)', count: 80000, cols: 320, spacing: 4.2,
    views: { overview: { eye: [0.0, 68.0, 560.0], target: [0.0, 0.0, -40.0], fov: 48, near: 0.5, far: 4500 } },
  },
};

let activeCleanup = null;
async function cleanUp(...steps) {
  for (const step of steps) await Promise.resolve().then(step).catch(() => { /* cleanup error after prior failure */ });
}
function clearActive() {
  if (activeCleanup) { activeCleanup(); activeCleanup = null; }
  stage.innerHTML = '';
}

let cachedScene2Data = null;
async function getScene2Data() {
  if (cachedScene2Data) return cachedScene2Data;
  await Promise.allSettled([loadTerrainWasm()]);
  const SIDE = 129, WORLD = 112.0;
  const rawHf = new Float32Array(SIDE * SIDE);
  for (let iz = 0; iz < SIDE; iz++) {
    const z = (iz / (SIDE - 1) - 0.5) * WORLD;
    for (let ix = 0; ix < SIDE; ix++) {
      const x = (ix / (SIDE - 1) - 0.5) * WORLD;
      const r2 = (x * x + z * z) / (38 * 38);
      rawHf[iz * SIDE + ix] = Math.exp(-r2) * 9.5 - 1.5 + Math.sin(x * 0.11) * Math.cos(z * 0.10) * 2.4 + Math.sin((x - z) * 0.21) * 0.85;
    }
  }
  const eroded = erodeHeightfieldWasm(rawHf, SIDE, { cellSize: WORLD / (SIDE - 1), steps: 20, worldSize: WORLD });
  const height = eroded.height;
  const terrainMesh = geom.terrainMesh(height, eroded.moisture, eroded.curvature, { size: WORLD, side: SIDE });
  const sampleH = (x, z) => {
    const maxI = SIDE - 1;
    const u = Math.max(0, Math.min(1, x / WORLD + 0.5)) * maxI;
    const v = Math.max(0, Math.min(1, z / WORLD + 0.5)) * maxI;
    const x0 = Math.min(SIDE - 2, Math.floor(u)), z0 = Math.min(SIDE - 2, Math.floor(v));
    const fx = u - x0, fz = v - z0, r0 = z0 * SIDE + x0, r1 = r0 + SIDE;
    const h0 = height[r0] + (height[r0 + 1] - height[r0]) * fx;
    const h1 = height[r1] + (height[r1 + 1] - height[r1]) * fx;
    return h0 + (h1 - h0) * fz;
  };
  const rockRaw = geom.sphere(0.65, 16, 11);
  const rPos = new Float32Array(rockRaw.positions);
  for (let v = 0; v < rockRaw.vertexCount; v++) {
    const x = rPos[v * 3], y = rPos[v * 3 + 1], z = rPos[v * 3 + 2];
    const n = 1.0 + 0.18 * Math.sin(x * 5.2 + z * 3.7) * Math.cos(y * 4.8) + 0.08 * Math.cos(x * 11.3 - y * 9.1 + z * 7.4);
    rPos[v * 3] = x * n * 1.15; rPos[v * 3 + 1] = y * n * 0.78; rPos[v * 3 + 2] = z * n * 1.08;
  }
  const rNorms = computeNormals(rPos, rockRaw.indices);
  const rAttrs = computeSurfaceDerivatives(rPos, rNorms, rockRaw.indices);
  const rockMesh = { ...rockRaw, positions: rPos, normals: rNorms, attributes: rAttrs, attrs: rAttrs };
  const grassMesh = (() => {
    const rng = createPRNG(7), a = rng.range(0, 6.283), dx = Math.cos(a), dz = Math.sin(a), h = 0.65;
    const P = [], N = [], UV = [], A = [], I = [0, 1, 3, 0, 3, 2, 2, 3, 4];
    for (let i = 0; i < 2; i++) { const t = i * 0.5, w = h * 0.045 * (1 - t * 0.6); for (const s of [-1, 1]) { P.push(dx * h * 0.35 * t * t - dz * w * s, h * t, dz * h * 0.35 * t * t + dx * w * s); N.push(-dx * 0.6, 0.8, -dz * 0.6); UV.push((s + 1) / 2, t); A.push(0.3, 0.3 + 0.7 * t, t ** 1.6, 0.2); } }
    P.push(dx * h * 0.35, h, dz * h * 0.35); N.push(-dx * 0.6, 0.8, -dz * 0.6); UV.push(0.5, 1); A.push(0.5, 1, 1, 0.1);
    return geom.raw({ positions: P, normals: N, uvs: UV, attributes: A, indices: I, computeDerivatives: false });
  })();
  const rng = createPRNG(4242);
  const ROCK_COUNT = Number(query.get('rocks') ?? 400);
  const rocks = new Array(ROCK_COUNT);
  for (let i = 0; i < ROCK_COUNT; i++) {
    const x = rng.range(-40, 40), z = rng.range(-42, 26), s = rng.range(0.55, 1.85);
    rocks[i] = { pos: [x, sampleH(x, z) + s * 0.18, z], rot: [rng.range(-0.25, 0.25), rng.range(0, Math.PI * 2), rng.range(-0.25, 0.25)], scale: [s * rng.range(0.85, 1.25), s * rng.range(0.75, 1.15), s * rng.range(0.85, 1.25)] };
  }
  const GRASS_COUNT = Number(query.get('grass') ?? 25000);
  const gPos = new Float32Array(GRASS_COUNT * 3), gScale = new Float32Array(GRASS_COUNT), gYaw = new Float32Array(GRASS_COUNT), gSeed = new Uint16Array(GRASS_COUNT);
  for (let i = 0; i < GRASS_COUNT; i++) {
    const x = rng.range(-44, 44), z = rng.range(-44, 30);
    gPos[i * 3] = x; gPos[i * 3 + 1] = sampleH(x, z) - 0.03; gPos[i * 3 + 2] = z;
    gScale[i] = rng.range(0.7, 1.45); gYaw[i] = rng.range(0, Math.PI * 2); gSeed[i] = i & 0xffff;
  }
  const grassCompact = packCompactScatterFlat({ count: GRASS_COUNT, positions: gPos, scales: gScale, rotY: gYaw, seeds: gSeed, bends: 0.85 });
  cachedScene2Data = {
    terrainMesh, rockMesh, grassMesh, rocks, grassCount: GRASS_COUNT, gPos, gScale, gYaw, grassCompact,
    camera: { eye: [0, 14.5, 36.0], target: [0, 2.0, -6.0], fov: 48, near: 0.1, far: 1500 },
    stats: {
      terrainTris: terrainMesh.indexCount / 3,
      rockTrisPerMesh: rockMesh.indexCount / 3,
      rockTotalTris: ROCK_COUNT * (rockMesh.indexCount / 3),
      grassTrisPerBlade: grassMesh.indexCount / 3,
      grassTotalTris: GRASS_COUNT * (grassMesh.indexCount / 3),
      totalTris: (terrainMesh.indexCount / 3) + ROCK_COUNT * (rockMesh.indexCount / 3) + GRASS_COUNT * (grassMesh.indexCount / 3),
    },
  };
  return cachedScene2Data;
}

async function settleGelatin(renderer, queue, draw, warmMs) {
  counter.draw(() => draw(0));
  await renderer.whenTexturesReady();
  await counter.warmUp(queue, draw, warmMs);
}

async function measureLoop(queue, draw, opts = {}) {
  const shared = await getSharedGpu();
  const minMs = opts.windowMs ?? ${windowMs};
  const minFrames = opts.frames ?? ${minFrames};
  const timed = minMs > 0
    ? await counter.timeWindow(queue, draw, { minMs, minFrames, profiler: shared.profiler })
    : await counter.time(queue, minFrames, draw);
  let rafStats = null;
  if (opts.doRaf) {
    rafStats = await counter.timeRaf(draw, { minMs: Math.min(1000, Math.max(400, minMs / 2)), minFrames: 24, maxFrames: 400 });
  }
  return { ...timed, raf: rafStats };
}

window.__bench = {
  async getGpuInfo() {
    const shared = await getSharedGpu();
    const info = shared.adapter.info ?? {};
    const limits = shared.adapter.limits ?? {};
    return {
      vendor: info.vendor || 'unknown',
      architecture: info.architecture || 'unknown',
      device: info.device || 'unknown',
      description: info.description || 'unknown',
      threeRevision: THREE.REVISION,
      hasTimestampQuery: shared.hasTimestamps,
      features: shared.features,
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxBufferSize: limits.maxBufferSize,
      maxComputeWorkgroupsPerDimension: limits.maxComputeWorkgroupsPerDimension,
      sculptureTrianglesPerInstance: SCULPTURE_MESH.indexCount / 3,
      sculptureVerticesPerInstance: SCULPTURE_MESH.vertexCount,
    };
  },

  // --------------------------------------------------------------------------
  // P-14: Preprocess Meshlet Build — NO pre-warmed Three.js WASM before tColdT0!
  // --------------------------------------------------------------------------
  async benchPreprocessBuild(warmRuns = 5) {
    const threeGeo = toThreeGeometry(SCULPTURE_MESH);

    // Cold Gelatin: includes first module load + SIMD128 meshlet.wasm instantiation + first hierarchy build
    // (exact parity with Three.js's lazy meshoptimizer WASM ready + createMeshlets below!)
    const gColdT0 = performance.now();
    gelatinMeshletMod ??= await import('${meshletUrl}');
    const gelatinWasmLoaded = Boolean(await gelatinMeshletMod.primeMeshletWasm?.());
    const gAsset0 = gelatinMeshletMod.buildMeshletHierarchy(SCULPTURE_MESH);
    const gColdMs = performance.now() - gColdT0;
    cachedGelatinAsset = gAsset0;

    // Cold Three.js: includes lazy meshopt WASM instantiation (clusterProcessingReady) + first createMeshlets!
    const tColdT0 = performance.now();
    threeMeshletsMod ??= await import('/__three/three_meshlets.js');
    await threeMeshletsMod.ready;
    const tAsset0 = threeMeshletsMod.createMeshlets(threeGeo);
    const tColdMs = performance.now() - tColdT0;

    // Interleaved ABBA warm runs
    const gRuns = [], tRuns = [];
    for (let i = 0; i < warmRuns; i++) {
      const order = (i & 1) === 0 ? ['g', 't'] : ['t', 'g'];
      for (const who of order) {
        if (who === 'g') {
          const a0 = performance.now();
          gelatinMeshletMod.buildMeshletHierarchy(SCULPTURE_MESH);
          gRuns.push(performance.now() - a0);
        } else {
          const b0 = performance.now();
          threeMeshletsMod.createMeshlets(threeGeo);
          tRuns.push(performance.now() - b0);
        }
      }
    }
    threeGeo.dispose();

    const gSt = summarize(gRuns);
    const tSt = summarize(tRuns);
    return {
      sourceTriangles: SCULPTURE_MESH.indexCount / 3,
      sourceVertices: SCULPTURE_MESH.vertexCount,
      gelatin: {
        coldMs: round2(gColdMs),
        medianMs: round2(gSt.median),
        iqrMs: round2(gSt.iqr),
        p95Ms: round2(gSt.p95),
        samples: gRuns.map(round2),
        wasmLoaded: gelatinWasmLoaded,
        lodLevels: gAsset0.stats.lodLevels,
        lod0Meshlets: gAsset0.stats.lod0Meshlets,
        totalMeshlets: gAsset0.stats.totalMeshlets,
      },
      threejs: {
        coldMs: round2(tColdMs),
        medianMs: round2(tSt.median),
        iqrMs: round2(tSt.iqr),
        p95Ms: round2(tSt.p95),
        samples: tRuns.map(round2),
        lodLevels: tAsset0.lodCount,
        lod0Meshlets: tAsset0.maxChunks,
        totalMeshlets: tAsset0.chunkCount,
      },
      coldSpeedup: round2(tColdMs / Math.max(0.01, gColdMs)),
      medianSpeedup: round2(tSt.median / Math.max(0.01, gSt.median)),
    };
  },

  // --------------------------------------------------------------------------
  // Benchmark 1A & 3A — Gelatin Meshlet Tier (shared device + VRAM + timestamps)
  // --------------------------------------------------------------------------
  async runGelatinMeshletTier(tierKey, opts = {}) {
    clearActive();
    gelatinMeshletMod ??= await import('${meshletUrl}');
    const { buildMeshletHierarchy, attachMeshletRuntime } = gelatinMeshletMod;
    const shared = await getSharedGpu();
    const tier = TIERS[tierKey];
    const cinema = Boolean(opts.cinema);
    const msaa = opts.msaa ?? (cinema ? 4 : 1);
    const withShadows = Boolean(opts.shadows);
    const withTextures = Boolean(opts.textured);
    const occlusionCulling = Boolean(opts.occlusionCulling);
    const captureView = opts.captureView ?? null;
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);

    if (!cachedGelatinAsset) {
      await gelatinMeshletMod.primeMeshletWasm?.();
      cachedGelatinAsset = buildMeshletHierarchy(SCULPTURE_MESH);
    }
    if (msaa <= 1 && opts.visBuffer !== false) await gelatinMeshletMod.loadVisBufferModule?.();
    const meshletMats = opts.materials ?? [
      { color: [0.831, 0.667, 0.361], metallic: 0.86, roughness: 0.25 },
    ];
    const matCount = meshletMats.length;
    const instances = makeGridPositions(tier.count, tier.cols, tier.spacing).map((t, i) => ({
      assetIndex: 0, pos: t.pos, rot: t.rot, scale: t.scale,
      materialId: i % matCount, ...(withTextures ? { materialIndex: 0 } : {}), pickId: i + 1,
    }));

    const vramBase = gpu.snapshot();
    gpu.resetPeak();

    const canvas = makeCanvas();
    const renderer = new WebGpuCinemaRenderer({
      msaa, ssao: cinema, ssgi: cinema, shadows: withShadows, shadowSize: 1536,
      gpu: { adapter: shared.adapter, device: shared.device },
    });
    await renderer.init(canvas, { width: W, height: H });
    const sc = createScene({
      ...ENVIRONMENT_PRESETS.studio,
      sunElevation: 42, sunAzimuth: 38, sunIntensity: 3.0, ambientIntensity: 0.72,
      bloomStrength: cinema ? 0.22 : 0.0, shadowStrength: withShadows ? 1.0 : 0.0,
      exposure: 1.08, ...(cinema ? {} : { softboxes: [] }),
    });
    if (withTextures) {
      sc.addMaterial({ color: '#d4aa5c', metallic: 0.86, roughness: 0.25, baseColorTexture: { rgba: PICTURE, width: 256, height: 256 } });
      if (withShadows) {
        const floorM = sc.addMaterial({ color: '#8e9199', roughness: 0.82 });
        sc.add('shadow_floor', geom.bevelBox(180, 0.4, 180, 0.05, 1), floorM, { pos: [0, -1.6, 0], castShadow: false });
      }
    }
    await renderer.setScene(sc);

    const device = renderer.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    let meshletRt = null;
    try {
      meshletRt = attachMeshletRuntime(renderer, {
        assets: [cachedGelatinAsset], instances,
        materials: withTextures ? undefined : meshletMats,
        useSceneMaterials: withTextures, castShadow: withShadows, occlusionCulling,
        errorThresholdPx: 1.5, vizMode: 'beauty',
        ...(opts.visBuffer !== undefined ? { visBuffer: opts.visBuffer } : {}),
      });
      // Let already-loaded lazy VisBuffer controller finish microtask registration before frame 0.
      if (msaa <= 1 && opts.visBuffer !== false) await Promise.resolve();

      const viewsResult = {};
      for (const [vName, cam] of Object.entries(tier.views)) {
        const draw = (f) => renderer.render(cam, f / 60, { force: true });
        await settleGelatin(renderer, device.queue, draw, warmMs);
        const timed = await measureLoop(device.queue, (f) => draw(f + 10), opts);
        const stats = await meshletRt.readStats();
        viewsResult[vName] = { ...timed, stats };
      }

      const vram = gpu.deltaFrom(vramBase);
      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;

      if (captureView && tier.views[captureView]) {
        const capCam = tier.views[captureView];
        meshletRt.setVizMode('beauty');
        counter.draw(() => renderer.render(capCam, 0.2, { force: true }));
        await device.queue.onSubmittedWorkDone();
        await raf();
        window.__setGelatinViz = async (mode) => {
          meshletRt.setVizMode(mode);
          counter.draw(() => renderer.render(capCam, 0.2, { force: true }));
          await device.queue.onSubmittedWorkDone();
          await raf();
        };
        activeCleanup = () => { window.__setGelatinViz = null; meshletRt?.dispose(); renderer.dispose(); };
      } else {
        meshletRt?.dispose();
        renderer.dispose();
      }

      return {
        ok: !gpuError, gpuError, tier: tierKey,
        mode: cinema ? 'cinema_4xMSAA_GTAO_SSGI_Bloom' : (msaa <= 1 ? 'matched_1x_visbuffer_directPBR' : 'matched_4xMSAA_directPBR'),
        msaa,
        instances: tier.count,
        sourceTriangles: tier.count * (SCULPTURE_MESH.indexCount / 3),
        vram,
        views: viewsResult,
      };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope());
      await cleanUp(() => meshletRt?.dispose(), () => renderer.dispose());
      return { ok: false, error: e?.message || String(e), tier: tierKey, instances: tier.count };
    }
  },

  // --------------------------------------------------------------------------
  // Benchmark 1B & 3B — Three.js Meshlet Tier (shared device + VRAM + timestamps)
  // --------------------------------------------------------------------------
  async runThreeMeshletTier(tierKey, opts = {}) {
    clearActive();
    threeMeshletsMod ??= await import('/__three/three_meshlets.js');
    threeMeshletPipeMod ??= await import('/__three/three_meshlet_pipe.js');
    await threeMeshletsMod.ready;
    const { MeshletDrawingPipeline } = threeMeshletPipeMod;

    const shared = await getSharedGpu();
    const tier = TIERS[tierKey];
    const antialias = opts.antialias ?? false;
    const occlusionCulling = opts.occlusionCulling !== false;
    const withShadows = Boolean(opts.shadows);
    const withTextures = Boolean(opts.textured);
    const captureView = opts.captureView ?? null;
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);

    const vramBase = gpu.snapshot();
    gpu.resetPeak();

    const canvas = makeCanvas();
    const renderer = new THREE.WebGPURenderer({ canvas, antialias, device: shared.device });
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    renderer.shadowMap.enabled = withShadows;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.info.autoReset = false;
    await renderer.init();

    const stepThreeFrame = () => {
      renderer.info.reset();
      renderer._nodes.nodeFrame.update();
      renderer.info.frame = renderer._nodes.nodeFrame.frameId;
      renderer.render(scene, camera);
    };

    const device = renderer.backend.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    const pipeline = new MeshletDrawingPipeline({
      lodThreshold: 1.5, occlusionCulling, coarseScreenRadius: 12, minScreenRadius: 0.45, debug: false,
    });
    renderer.drawingPipeline = pipeline;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f18);
    const sun = new THREE.DirectionalLight(0xfff5e8, 3.0);
    sun.position.set(18, 26, 22);
    if (withShadows) {
      sun.castShadow = true;
      sun.shadow.mapSize.set(1536, 1536);
      sun.shadow.camera.near = 1; sun.shadow.camera.far = 160;
      sun.shadow.camera.left = -65; sun.shadow.camera.right = 65;
      sun.shadow.camera.top = 65; sun.shadow.camera.bottom = -65;
    }
    scene.add(sun, new THREE.HemisphereLight(0xbcd4f5, 0x202632, 0.95));

    const geo = toThreeGeometry(SCULPTURE_MESH);
    let texMap = null;
    if (withTextures) {
      texMap = new THREE.DataTexture(PICTURE, 256, 256, THREE.RGBAFormat);
      texMap.wrapS = texMap.wrapT = THREE.RepeatWrapping;
      texMap.colorSpace = THREE.SRGBColorSpace;
      texMap.needsUpdate = true;
    }
    const mat = new THREE.MeshStandardMaterial({ color: 0xd4aa5c, metalness: 0.86, roughness: 0.25, ...(texMap ? { map: texMap } : {}) });
    let flMesh = null;
    if (withShadows) {
      flMesh = new THREE.Mesh(new THREE.BoxGeometry(180, 0.4, 180), new THREE.MeshStandardMaterial({ color: 0x8e9199, roughness: 0.82 }));
      flMesh.position.set(0, -1.6, 0); flMesh.receiveShadow = true;
      scene.add(flMesh);
    }

    const bundleGroup = new THREE.BundleGroup();
    const transforms = makeGridPositions(tier.count, tier.cols, tier.spacing);
    let instMesh = null;
    if (tier.count >= 8000) {
      instMesh = new THREE.InstancedMesh(geo, mat, tier.count);
      instMesh.castShadow = withShadows; instMesh.receiveShadow = withShadows;
      const dm = new THREE.Matrix4(), dp = new THREE.Vector3(), dq = new THREE.Quaternion(), de = new THREE.Euler(), ds = new THREE.Vector3(1, 1, 1);
      for (let i = 0; i < tier.count; i++) {
        const t = transforms[i];
        dp.set(t.pos[0], t.pos[1], t.pos[2]); de.set(t.rot[0], t.rot[1], t.rot[2]); dq.setFromEuler(de);
        dm.compose(dp, dq, ds); instMesh.setMatrixAt(i, dm);
      }
      instMesh.instanceMatrix.needsUpdate = true;
      instMesh.frustumCulled = false;
      bundleGroup.add(instMesh);
    } else {
      for (let i = 0; i < tier.count; i++) {
        const t = transforms[i];
        const m = new THREE.Mesh(geo, mat);
        m.castShadow = withShadows; m.receiveShadow = withShadows;
        m.position.set(t.pos[0], t.pos[1], t.pos[2]); m.rotation.set(t.rot[0], t.rot[1], t.rot[2]);
        m.updateMatrix(); m.matrixAutoUpdate = false;
        bundleGroup.add(m);
      }
    }
    scene.add(bundleGroup);

    const firstCamCfg = Object.values(tier.views)[0];
    const camera = new THREE.PerspectiveCamera(firstCamCfg.fov, W / H, firstCamCfg.near, firstCamCfg.far);
    camera.position.set(...firstCamCfg.eye); camera.lookAt(...firstCamCfg.target); camera.updateMatrixWorld();

    const disposeThree = () => {
      instMesh?.dispose(); texMap?.dispose();
      flMesh?.geometry?.dispose(); flMesh?.material?.dispose();
      geo.dispose(); mat.dispose(); renderer.dispose();
    };

    try {
      await renderer.compileAsync(scene, camera);
      const viewsResult = {};
      for (const [vName, c] of Object.entries(tier.views)) {
        camera.fov = c.fov; camera.near = c.near; camera.far = c.far; camera.updateProjectionMatrix();
        camera.position.set(...c.eye); camera.lookAt(...c.target); camera.updateMatrixWorld();
        await counter.warmUp(device.queue, stepThreeFrame, warmMs);
        const timed = await measureLoop(device.queue, stepThreeFrame, opts);
        const lastDrawCalls = renderer.info.render.drawCalls ?? 0;
        await sleep(20);
        viewsResult[vName] = {
          ...timed,
          pipelineInfo: { clusters: pipeline.info.clusters, triangles: pipeline.info.triangles },
          drawCalls: lastDrawCalls,
        };
      }

      const vram = gpu.deltaFrom(vramBase);
      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;

      if (captureView && tier.views[captureView]) {
        const c = tier.views[captureView];
        camera.position.set(...c.eye); camera.lookAt(...c.target); camera.updateMatrixWorld();
        pipeline.debug = false;
        for (let w = 0; w < 6; w++) stepThreeFrame();
        await device.queue.onSubmittedWorkDone();
        await raf();
        window.__setThreeDebug = async (dbg) => {
          pipeline.debug = Boolean(dbg);
          for (let w = 0; w < 6; w++) stepThreeFrame();
          await device.queue.onSubmittedWorkDone();
          await raf();
        };
        activeCleanup = () => { window.__setThreeDebug = null; disposeThree(); };
      } else {
        disposeThree();
      }

      return {
        ok: !gpuError, gpuError, tier: tierKey, antialias, occlusionCulling,
        instances: tier.count, sourceTriangles: tier.count * (SCULPTURE_MESH.indexCount / 3),
        vram, views: viewsResult,
      };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope());
      await cleanUp(disposeThree);
      return { ok: false, error: e?.message || String(e), tier: tierKey, occlusionCulling, instances: tier.count };
    }
  },

  // --------------------------------------------------------------------------
  // Benchmark 2A & 2B — Matched Scene (P-08 effects ON, P-12 effects OFF [R4])
  // --------------------------------------------------------------------------
  async runScene2Gelatin(postEffectsOn, opts = {}) {
    clearActive();
    const shared = await getSharedGpu();
    const d = await getScene2Data();
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);
    const vramBase = gpu.snapshot(); gpu.resetPeak();

    const scene = createScene({
      ...ENVIRONMENT_PRESETS.coastal,
      bloomStrength: postEffectsOn ? 0.22 : 0.0,
      shadowStrength: postEffectsOn ? 1.0 : 0.0,
      cloudCoverage: postEffectsOn ? 0.4 : 0.0,
      exposure: 1.08, fogDensity: 0,
    });
    const terrainMat = scene.addMaterial({ id: 'terrain', color: '#3b4248', roughness: 0.82, metallic: 0.02 });
    scene.add('terrain', d.terrainMesh, terrainMat, { pos: [0, 0, 0], castShadow: postEffectsOn });
    const rockMat = scene.addMaterial({ id: 'rock', color: '#575c61', roughness: 0.76, metallic: 0.04 });
    for (let i = 0; i < d.rocks.length; i++) {
      const r = d.rocks[i];
      scene.add('rock_' + i, d.rockMesh, rockMat, { pos: r.pos, rot: r.rot, scale: r.scale, castShadow: postEffectsOn });
    }
    const grassMat = scene.addMaterial({ id: 'grass_foliage', color: [0.22, 0.44, 0.14], roughness: 0.65, metallic: 0.0, sss: 0.35, wind: 0.45, doubleSided: true });
    scene.addScatter('grass_25k', d.grassMesh, grassMat, d.grassCompact, d.grassCount, { castShadow: postEffectsOn, maxDistance: 160 });

    const canvas = makeCanvas();
    const renderer = new WebGpuCinemaRenderer({
      msaa: postEffectsOn ? 4 : 1, ssao: postEffectsOn, ssgi: postEffectsOn, shadows: postEffectsOn, shadowSize: 1536,
      gpu: { adapter: shared.adapter, device: shared.device },
    });
    await renderer.init(canvas, { width: W, height: H });
    await renderer.setScene(scene);

    const device = renderer.device;
    device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');

    const draw = (f) => renderer.render(d.camera, f / 60, { force: true });
    await settleGelatin(renderer, device.queue, draw, warmMs);
    const timed = await measureLoop(device.queue, (f) => draw(f + 8), opts);
    const { drawCalls } = renderer.getTelemetry();
    const vram = gpu.deltaFrom(vramBase);

    const oomErr = await device.popErrorScope();
    const valErr = await device.popErrorScope();
    const gpuError = oomErr?.message || valErr?.message || null;
    if (opts.keepForCapture) { await raf(); activeCleanup = () => renderer.dispose(); }
    else renderer.dispose();

    return { ok: !gpuError, gpuError, config: 'gelatin_auto_instanced', postEffectsOn, ...timed, drawCalls, vram, sceneStats: d.stats };
  },

  async runScene2Three(tuned, postEffectsOn, opts = {}) {
    clearActive();
    const shared = await getSharedGpu();
    const d = await getScene2Data();
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);
    const vramBase = gpu.snapshot(); gpu.resetPeak();

    const canvas = makeCanvas();
    const renderer = new THREE.WebGPURenderer({ canvas, antialias: postEffectsOn, device: shared.device });
    renderer.setPixelRatio(1); renderer.setSize(W, H, false);
    renderer.shadowMap.enabled = postEffectsOn; renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.AgXToneMapping; renderer.toneMappingExposure = 1.08;
    renderer.info.autoReset = false;
    await renderer.init();

    const device = renderer.backend.device;
    device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');

    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x6e98c4);
    const sun = new THREE.DirectionalLight(0xffe6bd, 3.6); sun.position.set(38, 32, 30);
    if (postEffectsOn) {
      sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
      sun.shadow.camera.near = 2; sun.shadow.camera.far = 160;
      const ext = 52; sun.shadow.camera.left = -ext; sun.shadow.camera.right = ext; sun.shadow.camera.top = ext; sun.shadow.camera.bottom = -ext;
      sun.shadow.bias = -0.0005;
    }
    scene.add(sun, new THREE.HemisphereLight(0x94beeb, 0x243038, 0.95));

    const terrainGeo = toThreeGeometry(d.terrainMesh);
    const terrainMat = new THREE.MeshStandardMaterial({ color: 0x3b4248, roughness: 0.82, metalness: 0.02 });
    const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
    terrainMesh.receiveShadow = postEffectsOn; terrainMesh.castShadow = postEffectsOn;
    scene.add(terrainMesh);

    const rockGeo = toThreeGeometry(d.rockMesh);
    const rockMat = new THREE.MeshStandardMaterial({ color: 0x575c61, roughness: 0.76, metalness: 0.04 });
    const dummyM = new THREE.Matrix4(), dummyP = new THREE.Vector3(), dummyQ = new THREE.Quaternion(), dummyE = new THREE.Euler(), dummyS = new THREE.Vector3();

    let rockInst = null;
    if (tuned) {
      rockInst = new THREE.InstancedMesh(rockGeo, rockMat, d.rocks.length);
      for (let i = 0; i < d.rocks.length; i++) {
        const r = d.rocks[i];
        dummyP.set(...r.pos); dummyE.set(...r.rot); dummyQ.setFromEuler(dummyE); dummyS.set(...r.scale);
        dummyM.compose(dummyP, dummyQ, dummyS); rockInst.setMatrixAt(i, dummyM);
      }
      rockInst.instanceMatrix.needsUpdate = true; rockInst.castShadow = postEffectsOn; rockInst.receiveShadow = postEffectsOn;
      scene.add(rockInst);
    } else {
      for (let i = 0; i < d.rocks.length; i++) {
        const r = d.rocks[i], m = new THREE.Mesh(rockGeo, rockMat);
        m.position.set(...r.pos); m.rotation.set(...r.rot); m.scale.set(...r.scale);
        m.castShadow = postEffectsOn; m.receiveShadow = postEffectsOn; scene.add(m);
      }
    }

    const grassGeo = toThreeGeometry(d.grassMesh);
    const grassMat = new THREE.MeshStandardMaterial({ color: 0x387024, roughness: 0.65, metalness: 0.0, side: THREE.DoubleSide });
    const grassInst = new THREE.InstancedMesh(grassGeo, grassMat, d.grassCount);
    for (let i = 0; i < d.grassCount; i++) {
      dummyP.set(d.gPos[i * 3], d.gPos[i * 3 + 1], d.gPos[i * 3 + 2]);
      dummyE.set(0, d.gYaw[i], 0); dummyQ.setFromEuler(dummyE); dummyS.setScalar(d.gScale[i]);
      dummyM.compose(dummyP, dummyQ, dummyS); grassInst.setMatrixAt(i, dummyM);
    }
    grassInst.instanceMatrix.needsUpdate = true; grassInst.castShadow = postEffectsOn; grassInst.receiveShadow = postEffectsOn;
    scene.add(grassInst);

    const camera = new THREE.PerspectiveCamera(d.camera.fov, W / H, d.camera.near, d.camera.far);
    camera.position.set(...d.camera.eye); camera.lookAt(...d.camera.target); camera.updateMatrixWorld();

    let renderPipeline = null;
    if (postEffectsOn) {
      renderPipeline = new THREE.RenderPipeline(renderer);
      const scenePass = TSL.pass(scene, camera);
      const scenePassColor = scenePass.getTextureNode('output');
      const scenePassDepth = scenePass.getTextureNode('depth');
      const aoPass = ao(scenePassDepth, null, camera);
      aoPass.resolutionScale = 0.5; aoPass.samples.value = 8;
      const aoTex = aoPass.getTextureNode();
      const bloomPass = bloom(scenePassColor, 0.22, 0.55, 1.15);
      renderPipeline.outputNode = TSL.vec4(scenePassColor.rgb.mul(aoTex.r), 1.0).add(bloomPass);
    }

    const cleanup = () => {
      renderPipeline?.dispose(); terrainGeo.dispose(); terrainMat.dispose();
      rockGeo.dispose(); rockMat.dispose(); grassGeo.dispose(); grassMat.dispose();
      rockInst?.dispose(); grassInst.dispose(); renderer.dispose();
    };

    try {
      const doFrame = () => {
        renderer.info.reset();
        renderer._nodes.nodeFrame.update();
        renderer.info.frame = renderer._nodes.nodeFrame.frameId;
        if (renderPipeline) renderPipeline.render();
        else renderer.render(scene, camera);
      };
      await counter.warmUp(device.queue, doFrame, warmMs);
      const timed = await measureLoop(device.queue, doFrame, opts);
      const drawCalls = renderer.info.render.drawCalls ?? 0;
      const vram = gpu.deltaFrom(vramBase);
      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;
      if (opts.keepForCapture) { await raf(); activeCleanup = cleanup; } else cleanup();
      return { ok: !gpuError, gpuError, config: tuned ? 'three_r187_tuned_instanced' : 'three_r187_untuned_400mesh', postEffectsOn, ...timed, drawCalls, vram };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope(), cleanup);
      return { ok: false, error: e?.message || String(e), config: tuned ? 'three_r187_tuned_instanced' : 'three_r187_untuned_400mesh', postEffectsOn };
    }
  },

  // --------------------------------------------------------------------------
  // Benchmark 4 (P-17) — Occluded City (25M tris behind foreground wall) BOTH engines!
  // --------------------------------------------------------------------------
  async runOccludedCityGelatin(occlusionCulling, opts = {}) {
    clearActive();
    gelatinMeshletMod ??= await import('${meshletUrl}');
    const { buildMeshletHierarchy, attachMeshletRuntime } = gelatinMeshletMod;
    const shared = await getSharedGpu();
    const msaa = opts.msaa ?? 1;
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);
    if (!cachedGelatinAsset) {
      await gelatinMeshletMod.primeMeshletWasm?.();
      cachedGelatinAsset = buildMeshletHierarchy(SCULPTURE_MESH);
    }
    if (msaa <= 1 && opts.visBuffer !== false) await gelatinMeshletMod.loadVisBufferModule?.();

    const sc = createScene({ ...ENVIRONMENT_PRESETS.studio, bloomStrength: 0.0, shadowStrength: 0.0, softboxes: [] });
    const mWall = sc.addMaterial({ color: [0.22, 0.25, 0.30], roughness: 0.7 });
    sc.add('occluder_wall', geom.bevelBox(36, 18, 0.8, 0.04, 1), mWall, { pos: [0, 2, 4], castShadow: false });
    const insts = [];
    for (let r = 0; r < 10; r++) for (let c = 0; c < 20; c++) {
      insts.push({ assetIndex: 0, pos: [(c - 9.5) * 1.6, (r % 3) * 1.6, -2.5 - r * 3.0], scale: [0.85, 0.85, 0.85], materialId: 0 });
    }

    const canvas = makeCanvas();
    const renderer = new WebGpuCinemaRenderer({ msaa, ssao: false, ssgi: false, shadows: false, gpu: { adapter: shared.adapter, device: shared.device } });
    await renderer.init(canvas, { width: W, height: H });
    await renderer.setScene(sc);
    const device = renderer.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    let rt = null;
    try {
      rt = attachMeshletRuntime(renderer, { assets: [cachedGelatinAsset], instances: insts, castShadow: false, occlusionCulling, errorThresholdPx: 1.5 });
      if (msaa <= 1 && opts.visBuffer !== false) await Promise.resolve();
      const cam = { eye: [0, 2.5, 11.5], target: [0, 1.5, -15], fov: 50, near: 0.1, far: 300 };
      const draw = (f) => renderer.render(cam, f / 60, { force: true });
      await settleGelatin(renderer, device.queue, draw, warmMs);
      const timed = await measureLoop(device.queue, (f) => draw(f + 8), opts);
      const stats = await rt.readStats();
      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;
      rt.dispose(); renderer.dispose();
      return { ok: !gpuError, gpuError, msaa, occlusionCulling, ...timed, stats };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope(), () => rt?.dispose(), () => renderer.dispose());
      return { ok: false, error: e?.message || String(e), msaa, occlusionCulling };
    }
  },

  async runOccludedCityThree(occlusionCulling, opts = {}) {
    clearActive();
    threeMeshletsMod ??= await import('/__three/three_meshlets.js');
    threeMeshletPipeMod ??= await import('/__three/three_meshlet_pipe.js');
    await threeMeshletsMod.ready;
    const { MeshletDrawingPipeline } = threeMeshletPipeMod;
    const shared = await getSharedGpu();
    const antialias = opts.antialias ?? false;
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);

    const canvas = makeCanvas();
    const renderer = new THREE.WebGPURenderer({ canvas, antialias, device: shared.device });
    renderer.setPixelRatio(1); renderer.setSize(W, H, false);
    renderer.toneMapping = THREE.AgXToneMapping; renderer.toneMappingExposure = 1.08;
    renderer.info.autoReset = false;
    await renderer.init();

    const device = renderer.backend.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    const pipeline = new MeshletDrawingPipeline({ lodThreshold: 1.5, occlusionCulling, coarseScreenRadius: 12, minScreenRadius: 0.45, debug: false });
    renderer.drawingPipeline = pipeline;

    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0f18);
    const sun = new THREE.DirectionalLight(0xfff5e8, 3.0); sun.position.set(18, 26, 22);
    scene.add(sun, new THREE.HemisphereLight(0xbcd4f5, 0x202632, 0.95));

    const wallGeo = new THREE.BoxGeometry(36, 18, 0.8);
    const wallMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.22, 0.25, 0.30), roughness: 0.7 });
    const wall = new THREE.Mesh(wallGeo, wallMat); wall.position.set(0, 2, 4);
    scene.add(wall);

    const geo = toThreeGeometry(SCULPTURE_MESH);
    const mat = new THREE.MeshStandardMaterial({ color: 0xd4aa5c, metalness: 0.86, roughness: 0.25 });
    const bundleGroup = new THREE.BundleGroup();
    for (let r = 0; r < 10; r++) for (let c = 0; c < 20; c++) {
      const m = new THREE.Mesh(geo, mat);
      m.position.set((c - 9.5) * 1.6, (r % 3) * 1.6, -2.5 - r * 3.0);
      m.scale.set(0.85, 0.85, 0.85);
      m.updateMatrix(); m.matrixAutoUpdate = false;
      bundleGroup.add(m);
    }
    scene.add(bundleGroup);

    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 300);
    camera.position.set(0, 2.5, 11.5); camera.lookAt(0, 1.5, -15); camera.updateMatrixWorld();

    const stepThreeFrame = () => {
      renderer.info.reset();
      renderer._nodes.nodeFrame.update();
      renderer.info.frame = renderer._nodes.nodeFrame.frameId;
      renderer.render(scene, camera);
    };

    try {
      await renderer.compileAsync(scene, camera);
      await counter.warmUp(device.queue, stepThreeFrame, warmMs);
      const timed = await measureLoop(device.queue, stepThreeFrame, opts);
      await sleep(20);
      const pipelineInfo = { clusters: pipeline.info.clusters, triangles: pipeline.info.triangles };
      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;
      wallGeo.dispose(); wallMat.dispose(); geo.dispose(); mat.dispose(); renderer.dispose();
      return { ok: !gpuError, gpuError, antialias, occlusionCulling, ...timed, pipelineInfo };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope(), () => { wallGeo.dispose(); wallMat.dispose(); geo.dispose(); mat.dispose(); renderer.dispose(); });
      return { ok: false, antialias, occlusionCulling, error: e?.message || String(e) };
    }
  },

  // --------------------------------------------------------------------------
  // Benchmark 5 — Shared Micro/Scale Scenes: P-10 (1 ball), P-01 (1k moving), P-23 (10k moving), P-05 (256 lights)
  // --------------------------------------------------------------------------
  async runMovingOrLightScene(kind, engine, opts = {}) {
    clearActive();
    const shared = await getSharedGpu();
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);
    const count = kind === 'P-23' ? 10000 : kind === 'P-01' ? 1000 : 1;
    const cols = kind === 'P-23' ? 100 : 40;
    const half = cols / 2;

    if (engine === 'gelatin') {
      const sc = createScene({
        preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0, waterLevel: -10000,
        sunDir: [0.3, 0.8, 0.5], sunIntensity: kind === 'P-05' ? 0 : 3, ambientIntensity: kind === 'P-05' ? 0 : 0.6,
        shadowStrength: kind === 'P-10' ? 1 : 0, skyZenith: kind === 'P-05' ? [0, 0, 0] : [0.25, 0.3, 0.4],
        skyHorizon: kind === 'P-05' ? [0, 0, 0] : [0.25, 0.3, 0.4], groundColor: [0.2, 0.2, 0.25],
      });
      let cam = { eye: [0, 0, 5], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 300 };
      const ids = [];
      if (kind === 'P-10') {
        const m = sc.addMaterial({ color: [0.8, 0.02, 0.02], roughness: 0.4 });
        sc.add('ball', geom.sphere(1, 48, 32), m, { pos: [0, 0, 0] });
      } else if (kind === 'P-05') {
        const fm = sc.addMaterial({ color: [0.8, 0.8, 0.8], roughness: 0.8 });
        sc.add('floor', makeGelBox(30, 0.2, 30), fm, { pos: [0, -0.1, 0], castShadow: false });
        sc.lights = [];
        for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
          sc.lights.push({ type: 'point', pos: [(i - 7.5) * 1.4, 0.6, (j - 7.5) * 1.4], color: [1, 0.1, 0.1], intensity: 1.5, range: 1.6 });
        }
        cam = { eye: [0, 30, 0.01], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 200 };
      } else {
        const gBox = makeGelBox(0.38, 0.38, 0.38);
        const fm = sc.addMaterial({ color: [0.8, 0.8, 0.8], roughness: 0.8 });
        sc.add('floor', makeGelBox(cols * 1.4, 0.2, cols * 1.4), fm, { pos: [0, -2, 0], castShadow: false });
        const mats = [
          sc.addMaterial({ color: [0.8, 0.2, 0.2], roughness: 0.6 }),
          sc.addMaterial({ color: [0.2, 0.7, 0.3], roughness: 0.6 }),
          sc.addMaterial({ color: [0.2, 0.3, 0.8], roughness: 0.6 }),
          sc.addMaterial({ color: [0.8, 0.7, 0.2], roughness: 0.6 }),
        ];
        for (let i = 0; i < count; i++) {
          const id = 'o' + i;
          ids.push(id);
          sc.add(id, gBox, mats[i & 3], { pos: [(i % cols) - half, 0, Math.floor(i / cols) - half], castShadow: false });
        }
        cam = kind === 'P-23'
          ? { eye: [0, 48, 72], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 400 }
          : { eye: [0, 20, 30], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 300 };
      }

      const v = await mountViewer(stage, sc, {
        preferredBackend: 'webgpu', strictBackend: true, maxDpr: 1, continuous: false, autoFrame: false, pauseWhenHidden: false,
        msaa: 4, ssao: false, ssgi: false, shadowSize: 2048,
        gpu: { adapter: shared.adapter, device: shared.device },
      });
      v.setCamera(cam, { immediate: true });
      await v.whenTexturesReady();

      const xyz = (kind === 'P-01' || kind === 'P-23') ? new Float32Array(count * 3) : null;
      const tPose = { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] };
      const draw = (f) => {
        if (kind === 'P-01' || kind === 'P-23') {
          if (typeof v.updatePositions === 'function') {
            for (let i = 0; i < count; i++) {
              const o = i * 3;
              xyz[o] = (i % cols) - half;
              xyz[o + 1] = Math.sin(f * 0.1 + i * 0.37);
              xyz[o + 2] = Math.floor(i / cols) - half;
            }
            v.updatePositions(ids, xyz);
          } else {
            for (let i = 0; i < count; i++) {
              tPose.pos[0] = (i % cols) - half;
              tPose.pos[1] = Math.sin(f * 0.1 + i * 0.37);
              tPose.pos[2] = Math.floor(i / cols) - half;
              v.updateTransform(ids[i], tPose);
            }
          }
        }
        v.advance(1 / 60, { waitGpu: false });
      };
      await counter.warmUp(shared.device.queue, draw, warmMs);
      const timed = await measureLoop(shared.device.queue, draw, opts);
      v.dispose();
      return { ok: true, kind, engine, ...timed };
    }

    // Tuned Three.js counterpart (InstancedMesh for P-01 & P-23; real PointLights for P-05)
    const canvas = makeCanvas();
    const r = new THREE.WebGPURenderer({ canvas, antialias: true, device: shared.device });
    r.setPixelRatio(1); r.setSize(W, H, false);
    r.toneMapping = THREE.AgXToneMapping; r.shadowMap.enabled = kind === 'P-10';
    r.info.autoReset = false;
    await r.init();

    const s = new THREE.Scene();
    s.background = new THREE.Color(kind === 'P-05' ? 0x000000 : 0x404c66);
    if (kind !== 'P-05') {
      const L = new THREE.DirectionalLight(0xffffff, 3); L.position.set(18, 48, 30);
      L.castShadow = kind === 'P-10'; if (kind === 'P-10') L.shadow.mapSize.set(2048, 2048);
      s.add(L, new THREE.AmbientLight(0xffffff, 0.6));
    }

    const disposables = [];
    let inst = null;
    let cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 300);
    if (kind === 'P-10') {
      const g = new THREE.SphereGeometry(1, 48, 32), m = new THREE.MeshStandardMaterial({ color: 0xcc0505, roughness: 0.4 });
      disposables.push(g, m);
      s.add(new THREE.Mesh(g, m));
      cam.position.set(0, 0, 5); cam.lookAt(0, 0, 0);
    } else if (kind === 'P-05') {
      const fg = new THREE.BoxGeometry(30, 0.2, 30), fm = new THREE.MeshStandardMaterial({ color: 0xcccccc, roughness: 0.8 });
      disposables.push(fg, fm);
      const fl = new THREE.Mesh(fg, fm); fl.position.set(0, -0.1, 0); s.add(fl);
      for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
        const p = new THREE.PointLight(0xff1a1a, 1.5, 1.6, 2);
        p.position.set((i - 7.5) * 1.4, 0.6, (j - 7.5) * 1.4);
        s.add(p);
      }
      cam.position.set(0, 30, 0.01); cam.lookAt(0, 0, 0);
    } else {
      const fg = new THREE.BoxGeometry(cols * 1.4, 0.2, cols * 1.4), fm = new THREE.MeshStandardMaterial({ color: 0xcccccc, roughness: 0.8 });
      const bg = new THREE.BoxGeometry(0.38, 0.38, 0.38), bm = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6 });
      disposables.push(fg, fm, bg, bm);
      const fl = new THREE.Mesh(fg, fm); fl.position.set(0, -2, 0); s.add(fl);
      inst = new THREE.InstancedMesh(bg, bm, count);
      const col = new THREE.Color(), palette = [0xcc3333, 0x33b34d, 0x334dcc, 0xccb333];
      for (let i = 0; i < count; i++) { col.setHex(palette[i & 3]); inst.setColorAt(i, col); }
      inst.instanceColor.needsUpdate = true;
      inst.frustumCulled = false;
      s.add(inst);
      cam = new THREE.PerspectiveCamera(45, W / H, 0.1, kind === 'P-23' ? 400 : 300);
      if (kind === 'P-23') cam.position.set(0, 48, 72); else cam.position.set(0, 20, 30);
      cam.lookAt(0, 0, 0);
    }
    cam.updateMatrixWorld();

    const mat4 = new THREE.Matrix4();
    const stepThree = (f) => {
      if (inst) {
        const arr = inst.instanceMatrix.array;
        for (let i = 0; i < count; i++) {
          const o = i * 16;
          arr[o] = 1; arr[o + 1] = 0; arr[o + 2] = 0; arr[o + 3] = 0;
          arr[o + 4] = 0; arr[o + 5] = 1; arr[o + 6] = 0; arr[o + 7] = 0;
          arr[o + 8] = 0; arr[o + 9] = 0; arr[o + 10] = 1; arr[o + 11] = 0;
          arr[o + 12] = (i % cols) - half;
          arr[o + 13] = Math.sin(f * 0.1 + i * 0.37);
          arr[o + 14] = Math.floor(i / cols) - half;
          arr[o + 15] = 1;
        }
        inst.instanceMatrix.needsUpdate = true;
      }
      r.info.reset();
      r._nodes.nodeFrame.update();
      r.info.frame = r._nodes.nodeFrame.frameId;
      r.render(s, cam);
    };

    try {
      await r.compileAsync(s, cam);
      await counter.warmUp(shared.device.queue, stepThree, warmMs);
      const timed = await measureLoop(shared.device.queue, stepThree, opts);
      inst?.dispose(); disposables.forEach((d) => d.dispose()); r.dispose();
      return { ok: true, kind, engine, ...timed };
    } catch (e) {
      await cleanUp(() => { inst?.dispose(); disposables.forEach((d) => d.dispose()); r.dispose(); });
      return { ok: false, kind, engine, error: e?.message || String(e) };
    }
  },

  // --------------------------------------------------------------------------
  // Benchmark 6 (P-18..P-22) — 5 Live-Edit Costs vs Three.js Counterparts (COOP/COEP 5us timer)
  // --------------------------------------------------------------------------
  async runLiveEdit(opId, engine, iterations = 12) {
    clearActive();
    const shared = await getSharedGpu();
    const texA = new Uint8Array(256 * 256 * 4);
    const texB = new Uint8Array(256 * 256 * 4);
    for (let i = 0; i < 256 * 256; i++) {
      texA.set([220, 40, 40, 255], i * 4);
      texB.set([40, 200, 60, 255], i * 4);
    }

    const totalMs = [], cpuMs = [];
    if (engine === 'gelatin') {
      const sp = geom.sphere(0.3, 24, 16);
      const qMesh0 = makeGelQuad(1, 1, 40);
      const sc = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0, waterLevel: -10000, sunIntensity: 0, ambientIntensity: 1.5, shadowStrength: 0 });
      const baseM = sc.addMaterial({ color: [1, 1, 1], roughness: 0.7 });
      const texM = sc.addMaterial({ color: [1, 1, 1], roughness: 0.7, baseColorTexture: { rgba: PICTURE, width: 256, height: 256, srgb: true } });
      for (let i = 0; i < 300; i++) {
        sc.add('o' + i, sp, i < 8 ? texM : baseM, { pos: [(i % 20) - 10, Math.floor(i / 20) - 7, -6], castShadow: false });
      }
      if (opId === 'P-21') sc.add('target', makeGelQuad(2, 2, 1), sc.addMaterial({ color: [1, 1, 1], baseColorTexture: { rgba: texA, width: 256, height: 256, srgb: true } }), { pos: [0, 0, 4] });
      if (opId === 'P-22') sc.add('target', qMesh0, sc.addMaterial({ color: [0.8, 0.1, 0.1] }), { pos: [0, 0, 4] });

      const v = await mountViewer(stage, sc, {
        preferredBackend: 'webgpu', strictBackend: true, maxDpr: 1, continuous: false, autoFrame: false, pauseWhenHidden: false,
        msaa: 4, ssao: false, ssgi: false, shadows: false, gpu: { adapter: shared.adapter, device: shared.device },
      });
      v.setCamera({ eye: [0, 0, 14], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenTexturesReady();
      for (let w = 0; w < 4; w++) { v.advance(1 / 60, { waitGpu: false }); await shared.device.queue.onSubmittedWorkDone(); }

      const addMesh = geom.sphere(0.5, 24, 16);
      const deformMeshes = opId === 'P-22' ? Array.from({ length: iterations }, (_, k) => makeGelQuad(1 + k * 0.1, 1, 40)) : [];

      for (let i = 0; i < iterations; i++) {
        const t0 = performance.now();
        if (opId === 'P-18') v.add({ id: 'new_' + i, mesh: addMesh, material: { color: [0.8, 0.05, 0.05] }, transform: { pos: [0, 0, 3], scale: [1, 1, 1] }, castShadow: false });
        else if (opId === 'P-19') v.remove('o' + i);
        else if (opId === 'P-20') v.setVisible('o' + i, false);
        else if (opId === 'P-21') { v.setTexture('target', 'baseColorTexture', { rgba: (i & 1) ? texA : texB, width: 256, height: 256, srgb: true }); await v.whenTexturesReady(); }
        else if (opId === 'P-22') v.setMesh('target', deformMeshes[i]);
        const cMs = performance.now() - t0;
        v.advance(1 / 60, { waitGpu: false });
        await shared.device.queue.onSubmittedWorkDone();
        totalMs.push(performance.now() - t0);
        cpuMs.push(cMs);
      }
      v.dispose();
    } else {
      const canvas = makeCanvas();
      const r = new THREE.WebGPURenderer({ canvas, antialias: true, device: shared.device });
      r.setPixelRatio(1); r.setSize(W, H, false); r.toneMapping = THREE.AgXToneMapping; r.info.autoReset = false;
      await r.init();
      const s = new THREE.Scene(); s.background = new THREE.Color(0.25, 0.3, 0.4);
      s.add(new THREE.AmbientLight(0xffffff, 1.5));
      const spGeo = new THREE.SphereGeometry(0.3, 24, 16);
      const baseMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.7 });
      const picTex = new THREE.DataTexture(PICTURE, 256, 256, THREE.RGBAFormat); picTex.colorSpace = THREE.SRGBColorSpace; picTex.needsUpdate = true;
      const texMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.7, map: picTex });
      const byId = new Map();
      for (let i = 0; i < 300; i++) {
        const m = new THREE.Mesh(spGeo, i < 8 ? texMat : baseMat);
        m.position.set((i % 20) - 10, Math.floor(i / 20) - 7, -6);
        s.add(m); byId.set('o' + i, m);
      }
      let targetMesh = null;
      if (opId === 'P-21') {
        const t0Tex = new THREE.DataTexture(texA, 256, 256, THREE.RGBAFormat); t0Tex.colorSpace = THREE.SRGBColorSpace; t0Tex.needsUpdate = true;
        targetMesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2, 1, 1), new THREE.MeshStandardMaterial({ map: t0Tex }));
        targetMesh.position.set(0, 0, 4); s.add(targetMesh);
      } else if (opId === 'P-22') {
        targetMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1, 40, 40), new THREE.MeshStandardMaterial({ color: 0xcc1a1a }));
        targetMesh.position.set(0, 0, 4); s.add(targetMesh);
      }
      const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 200);
      cam.position.set(0, 0, 14); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
      const step = () => { r._nodes.nodeFrame.update(); r.render(s, cam); };
      for (let w = 0; w < 4; w++) { step(); await shared.device.queue.onSubmittedWorkDone(); }

      const addGeo = new THREE.SphereGeometry(0.5, 24, 16);
      const addMat = new THREE.MeshStandardMaterial({ color: 0xcc0c0c });
      const deformGeos = opId === 'P-22' ? Array.from({ length: iterations }, (_, k) => new THREE.PlaneGeometry(1 + k * 0.1, 1, 40, 40)) : [];

      for (let i = 0; i < iterations; i++) {
        const t0 = performance.now();
        if (opId === 'P-18') { const m = new THREE.Mesh(addGeo, addMat); m.position.set(0, 0, 3); s.add(m); }
        else if (opId === 'P-19') { const m = byId.get('o' + i); s.remove(m); byId.delete('o' + i); }
        else if (opId === 'P-20') { byId.get('o' + i).visible = false; }
        else if (opId === 'P-21') {
          targetMesh.material.map?.dispose();
          const nt = new THREE.DataTexture((i & 1) ? texA : texB, 256, 256, THREE.RGBAFormat);
          nt.colorSpace = THREE.SRGBColorSpace; nt.generateMipmaps = true; nt.needsUpdate = true;
          targetMesh.material.map = nt; targetMesh.material.needsUpdate = true;
        } else if (opId === 'P-22') {
          targetMesh.geometry.dispose();
          targetMesh.geometry = deformGeos[i];
        }
        const cMs = performance.now() - t0;
        step();
        await shared.device.queue.onSubmittedWorkDone();
        totalMs.push(performance.now() - t0);
        cpuMs.push(cMs);
      }
      spGeo.dispose(); baseMat.dispose(); texMat.dispose(); picTex.dispose(); addGeo.dispose(); addMat.dispose();
      targetMesh?.geometry?.dispose(); targetMesh?.material?.map?.dispose(); targetMesh?.material?.dispose();
      r.dispose();
    }

    const st = summarize(totalMs);
    const cst = summarize(cpuMs);
    return {
      ok: true, opId, engine, iterations,
      wallMsPerFrame: round3(st.median),
      iqrMs: round3(st.iqr),
      p95Ms: round3(st.p95),
      p99Ms: round3(st.p99),
      cpuMsPerFrame: round3(cst.median),
    };
  },

  // --------------------------------------------------------------------------
  // Benchmark 8 (P-27) — Moving Object under TAA on High-Contrast Textured Background
  // --------------------------------------------------------------------------
  async runTaaTextured(engine, opts = {}) {
    clearActive();
    const shared = await getSharedGpu();
    const warmMs = opts.warmMs ?? (IS_CPU ? 0 : 400);

    const grabShot = (cv) => {
      const c = new OffscreenCanvas(W, H), x = c.getContext('2d', { willReadFrequently: true });
      x.drawImage(cv, 0, 0, W, H);
      return x.getImageData(0, 0, W, H).data;
    };
    const countGhosts = (refData, curData, ballPxX, ballPxY) => {
      let n = 0;
      const r2 = 52 * 52;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const dx = x - ballPxX, dy = y - ballPxY;
        if (dx * dx + dy * dy <= r2) continue;
        const o = (y * W + x) * 4;
        if (Math.max(Math.abs(curData[o] - refData[o]), Math.abs(curData[o + 1] - refData[o + 1]), Math.abs(curData[o + 2] - refData[o + 2])) > 24) n++;
      }
      return n;
    };

    if (engine === 'gelatin') {
      const mkScene = (withBall) => {
        const sc = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0, waterLevel: -10000, sunIntensity: 0, ambientIntensity: 1.5, shadowStrength: 0 });
        const bgM = sc.addMaterial({ color: [1, 1, 1], roughness: 0.9, baseColorTexture: { rgba: CHECKER_TEX, width: 256, height: 256, srgb: true } });
        sc.add('bg', makeGelQuad(16, 10, 1), bgM, { pos: [0, 0, -2], castShadow: false });
        if (withBall) {
          const bm = sc.addMaterial({ color: [0, 0, 0], emissive: [1, 0, 0], emissiveIntensity: 1 });
          sc.add('ball', geom.sphere(0.6, 32, 24), bm, { pos: [-3, 0, 0], castShadow: false });
        }
        return sc;
      };
      const v = await mountViewer(stage, mkScene(false), {
        preferredBackend: 'webgpu', strictBackend: true, maxDpr: 1, continuous: false, autoFrame: false, pauseWhenHidden: false,
        msaa: 1, taa: true, ssao: false, ssgi: false, shadows: false, gpu: { adapter: shared.adapter, device: shared.device },
      });
      v.setCamera({ eye: [0, 0, 8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenTexturesReady();
      for (let i = 0; i < 10; i++) { v.advance(1 / 60, { waitGpu: false }); await raf(); }
      await shared.device.queue.onSubmittedWorkDone();
      const refData = grabShot(v.canvas);

      await v.setScene(mkScene(true), { autoFrame: false });
      await v.whenTexturesReady();
      for (let i = 0; i < 10; i++) { v.advance(1 / 60, { waitGpu: false }); await raf(); }
      for (let i = 0; i < 24; i++) {
        v.updateTransform('ball', { pos: [-3 + i * 0.2, 0, 0], scale: [1, 1, 1] });
        v.advance(1 / 60, { waitGpu: false });
        await raf();
      }
      await shared.device.queue.onSubmittedWorkDone();
      const curData = grabShot(v.canvas);
      const proj = v.project('ball');
      const ghostPixels = countGhosts(refData, curData, proj.x, proj.y);

      const draw = (f) => {
        v.updateTransform('ball', { pos: [-3 + ((f % 48) * 0.125), 0, 0], scale: [1, 1, 1] });
        v.advance(1 / 60, { waitGpu: false });
      };
      await counter.warmUp(shared.device.queue, draw, warmMs);
      const timed = await measureLoop(shared.device.queue, draw, opts);
      v.dispose();
      return { ok: true, engine, ghostPixels, ...timed };
    }

    // Three.js TRAANode counterpart on textured background
    const canvas = makeCanvas();
    const r = new THREE.WebGPURenderer({ canvas, antialias: false, device: shared.device });
    r.setPixelRatio(1); r.setSize(W, H, false); r.toneMapping = THREE.AgXToneMapping; r.info.autoReset = false;
    await r.init();
    const s = new THREE.Scene(); s.background = new THREE.Color(0.25, 0.3, 0.4);
    s.add(new THREE.AmbientLight(0xffffff, 1.5));
    const chk = new THREE.DataTexture(CHECKER_TEX, 256, 256, THREE.RGBAFormat); chk.colorSpace = THREE.SRGBColorSpace; chk.needsUpdate = true;
    const bgGeo = new THREE.PlaneGeometry(16, 10), bgMat = new THREE.MeshStandardNodeMaterial({ map: chk, roughness: 0.9 });
    const bg = new THREE.Mesh(bgGeo, bgMat); bg.position.set(0, 0, -2); s.add(bg);
    const ballGeo = new THREE.SphereGeometry(0.6, 32, 24), ballMat = new THREE.MeshStandardNodeMaterial({ color: 0x000000, emissive: 0xff0000 });
    const ball = new THREE.Mesh(ballGeo, ballMat); ball.position.set(-3, 0, 0); ball.visible = false; s.add(ball);

    const cam = new THREE.PerspectiveCamera(45, W / H, 0.1, 200);
    cam.position.set(0, 0, 8); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();

    const pipe = new THREE.RenderPipeline(r);
    const sp = TSL.pass(s, cam);
    sp.setMRT(TSL.mrt({ output: TSL.output, velocity: TSL.velocity }));
    pipe.outputNode = traa(sp.getTextureNode('output'), sp.getTextureNode('depth'), sp.getTextureNode('velocity'), cam);
    const step = () => { r._nodes.nodeFrame.update(); pipe.render(); };

    for (let i = 0; i < 10; i++) { step(); await raf(); }
    await shared.device.queue.onSubmittedWorkDone();
    const refData = grabShot(canvas);

    ball.visible = true;
    for (let i = 0; i < 10; i++) { step(); await raf(); }
    for (let i = 0; i < 24; i++) { ball.position.set(-3 + i * 0.2, 0, 0); step(); await raf(); }
    await shared.device.queue.onSubmittedWorkDone();
    const curData = grabShot(canvas);
    const ndc = ball.position.clone().project(cam);
    const ghostPixels = countGhosts(refData, curData, (ndc.x * 0.5 + 0.5) * W, (0.5 - ndc.y * 0.5) * H);

    const draw = (f) => { ball.position.set(-3 + ((f % 48) * 0.125), 0, 0); step(); };
    await counter.warmUp(shared.device.queue, draw, warmMs);
    const timed = await measureLoop(shared.device.queue, draw, opts);

    pipe.dispose(); chk.dispose(); bgGeo.dispose(); bgMat.dispose(); ballGeo.dispose(); ballMat.dispose(); r.dispose();
    return { ok: true, engine, ghostPixels, ...timed };
  },

  clearActive,
};

window.__benchReady = true;
</script>
</body></html>`;
}

// ============================================================================
// 4. ABBA Interleaved Runner & Aggregation Helpers
// ============================================================================
function extractMetric(runResult, viewKey = null) {
  if (!runResult?.ok) return null;
  const v = viewKey ? runResult.views?.[viewKey] : runResult;
  if (!v) return null;
  return {
    wall: v.wallMsPerFrame,
    cpu: v.cpuMsPerFrame ?? null,
    gpu: v.gpuMsPerFrame ?? null,
    rafP50: v.raf?.p50 ?? null,
    rafP95: v.raf?.p95 ?? null,
    rafP99: v.raf?.p99 ?? null,
    vram: runResult.vram ?? null,
    ghostPixels: runResult.ghostPixels ?? null,
  };
}

function buildPairedRow(id, gList, tList, { viewKey = null, extra = {} } = {}) {
  const gMetrics = gList.map((r) => extractMetric(r, viewKey)).filter(Boolean);
  const tMetrics = tList.map((r) => extractMetric(r, viewKey)).filter(Boolean);
  const n = Math.min(gMetrics.length, tMetrics.length);
  if (!n) {
    const err = gList.find((r) => r && !r.ok)?.error || gList.find((r) => r && !r.ok)?.gpuError
      || tList.find((r) => r && !r.ok)?.error || tList.find((r) => r && !r.ok)?.gpuError || 'no valid samples';
    return { id, ok: false, error: err, ...extra };
  }

  const wall = aggregatePairedMetric(tMetrics.slice(0, n).map((m) => m.wall), gMetrics.slice(0, n).map((m) => m.wall));
  const cpuT = tMetrics.slice(0, n).map((m) => m.cpu), cpuG = gMetrics.slice(0, n).map((m) => m.cpu);
  const cpu = cpuT.every((v) => v > 0) && cpuG.every((v) => v > 0) ? aggregatePairedMetric(cpuT, cpuG) : null;
  const gpuT = tMetrics.slice(0, n).map((m) => m.gpu), gpuG = gMetrics.slice(0, n).map((m) => m.gpu);
  const gpuAgg = gpuT.every((v) => v > 0) && gpuG.every((v) => v > 0) ? aggregatePairedMetric(gpuT, gpuG) : null;
  const rafP50G = summarize(gMetrics.map((m) => m.rafP50));
  const rafP95G = summarize(gMetrics.map((m) => m.rafP95));
  const rafP99G = summarize(gMetrics.map((m) => m.rafP99));
  const rafP50T = summarize(tMetrics.map((m) => m.rafP50));
  const rafP95T = summarize(tMetrics.map((m) => m.rafP95));
  const rafP99T = summarize(tMetrics.map((m) => m.rafP99));

  const round2 = (v) => (v == null ? null : Number(v.toFixed(2)));
  const round3 = (v) => (v == null ? null : Number(v.toFixed(3)));
  const roundCi = (ci) => (ci ? [Number(ci[0].toFixed(2)), Number(ci[1].toFixed(2))] : null);

  return {
    id,
    ok: true,
    runs: n,
    gelatinMs: round3(wall.gelatin.median),
    gelatinIqrMs: round3(wall.gelatin.iqr),
    gelatinP95Ms: round3(wall.gelatin.p95),
    gelatinP99Ms: round3(wall.gelatin.p99),
    threeMs: round3(wall.three.median),
    threeIqrMs: round3(wall.three.iqr),
    threeP95Ms: round3(wall.three.p95),
    threeP99Ms: round3(wall.three.p99),
    wallRatio: round2(wall.medianRatio),
    wallRatioOfMedians: round2(wall.ratioOfMedians),
    wallCi95: roundCi(wall.ci95),
    gelatinCpuMs: round3(cpu?.gelatin.median),
    threeCpuMs: round3(cpu?.three.median),
    cpuRatio: round2(cpu?.medianRatio),
    cpuCi95: roundCi(cpu?.ci95),
    gelatinGpuMs: round3(gpuAgg?.gelatin.median),
    threeGpuMs: round3(gpuAgg?.three.median),
    gpuRatio: round2(gpuAgg?.medianRatio),
    gpuCi95: roundCi(gpuAgg?.ci95),
    gelatinRafP50: round3(rafP50G.median),
    gelatinRafP95: round3(rafP95G.median),
    gelatinRafP99: round3(rafP99G.median),
    threeRafP50: round3(rafP50T.median),
    threeRafP95: round3(rafP95T.median),
    threeRafP99: round3(rafP99T.median),
    ...extra,
  };
}

async function runABBA(runs, runG, runT) {
  const gResults = [];
  const tResults = [];
  const pairs = abbaPairs(runs);
  for (let i = 0; i < pairs.length; i++) {
    for (const who of pairs[i]) {
      if (who === 'gelatin') gResults.push(await runG(i));
      else tResults.push(await runT(i));
    }
  }
  return { gResults, tResults };
}

// ============================================================================
// 5. CLI Main Runner (Dev ESM vs `--prod` Minified Bundles + Visual Parity)
// ============================================================================
async function main() {
  if (flag('--gate')) {
    runGateMode();
    return;
  }

  const CPU = flag('--cpu');
  const QUICK = flag('--quick');
  const PROD = flag('--prod');
  const ALL_PARTS = ['build', 'ladder', 'scene2', 'shadows', 'city', 'moving', 'edits', 'firstframe', 'taa'];
  const PARTS = new Set(option('--only', CPU ? 'scene2' : ALL_PARTS.join(',')).split(',').filter(Boolean));
  const RUNS = Math.max(1, Number(option('--runs', CPU ? 1 : QUICK ? 2 : 10)));
  const WINDOW_MS = Math.max(0, Number(option('--window-ms', CPU ? 0 : QUICK ? 400 : 2000)));
  const MIN_FRAMES = Math.max(1, Number(option('--frames', CPU ? 3 : QUICK ? 6 : 10)));
  const DO_RAF = !CPU && !QUICK && !flag('--no-raf');
  const TIMESTAMPS = !CPU && !flag('--no-timestamps');
  const FORCE_BASELINE = flag('--force-baseline');
  const SKIP_10B = QUICK && !flag('--all-tiers');
  const RES_STR = option('--res', CPU ? '640x360' : QUICK ? '1280x720' : '1920x1080');
  const [WIDTH, HEIGHT] = RES_STR.split('x').map((n) => Math.max(64, Number(n) || 1280));

  const pkgJson = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
  const PINNED_THREE = pkgJson.devDependencies?.three ?? pkgJson.dependencies?.three ?? 'unknown';
  const provenance = collectBenchProvenance({ rootDir: ROOT, argv: process.argv, prod: PROD });
  const prodBundles = PROD ? await buildGelatinProdBundles({ rootDir: ROOT }) : null;

  const threePages = await buildThreeVirtualFiles({ minify: PROD });
  const server = await serve({
    coopCoep: true,
    pages: {
      '/__bench.html': buildBenchHtml({ width: WIDTH, height: HEIGHT, prod: PROD, windowMs: WINDOW_MS, minFrames: MIN_FRAMES }),
      '/__firstframe.html': buildFirstFrameHtml({ width: WIDTH, height: HEIGHT, prod: PROD }),
      ...threePages,
    },
  });

  const benchUrl = `${server.url}__bench.html?w=${WIDTH}&h=${HEIGHT}&ts=${TIMESTAMPS ? 1 : 0}&baseline=${FORCE_BASELINE ? 1 : 0}&cpu=${CPU ? 1 : 0}${CPU ? '&rocks=20&grass=500' : ''}`;
  const runOpts = { windowMs: WINDOW_MS, frames: MIN_FRAMES, doRaf: DO_RAF };

  const rows = {};
  const visualParity = {};
  let gpuInfo = null;
  let preprocess = null;
  const ladder = {};
  let scene2 = null;
  let shadows = null;
  let city = null;
  let moving = null;
  let edits = null;
  let firstFrame = null;
  let taa = null;
  let consoleErrors = [];
  let consoleWarnings = [];

  const compareShots = (key, gelatinFile, threeFile) => {
    const gPath = path.join(SHOTS_DIR, gelatinFile);
    const tPath = path.join(SHOTS_DIR, threeFile);
    if (!fs.existsSync(gPath) || !fs.existsSync(tPath)) return null;
    try {
      const vp = evaluateBenchPairVisualParity(gPath, tPath);
      visualParity[key] = vp;
      return vp;
    } catch (err) {
      visualParity[key] = { passed: false, error: err?.message ?? String(err) };
      return visualParity[key];
    }
  };

  const chrome = await openChrome({
    cpu: CPU, width: WIDTH, height: HEIGHT, uncapped: true,
    developerFeatures: TIMESTAMPS, lockLabel: 'bench:gpu',
  });

  try {
    const snap = (filename) => chrome.screenshot(path.join(SHOTS_DIR, filename));
    const run = (name, ...args) => chrome.evaluate(`window.__bench.${name}(${args.map((x) => JSON.stringify(x)).join(', ')})`);

    // Single getImageData(0, 0, 64, 36) call for fast blank-frame rejection (paired shots also undergo full MS-SSIM/tile-min parity!)
    const filled = (filename) => chrome.evaluate(`(async () => {
      const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,${fs.readFileSync(path.join(SHOTS_DIR, filename)).toString('base64')}')).blob());
      const c = new OffscreenCanvas(64, 36).getContext('2d', { willReadFrequently: true });
      c.drawImage(bitmap, 0, 0, 64, 36);
      const d = c.getImageData(0, 0, 64, 36).data;
      let lo = 255, hi = 0;
      for (let i = 0; i < d.length; i += 4) {
        const v = Math.max(d[i], d[i + 1], d[i + 2]);
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      return hi - lo > 40;
    })()`);

    const shoot = async (filename, result) => {
      if (result?.ok) {
        await snap(filename);
        if (!await filled(filename)) Object.assign(result, { ok: false, error: `${filename} is empty, so the times mean nothing` });
      }
      await run('clearActive');
      return result;
    };

    await chrome.goto(benchUrl, 'window.__benchReady', 120000);
    gpuInfo = await run('getGpuInfo');

    // --- P-14: Preprocess Build (NO pre-warmed Three.js WASM before tColdT0) ---
    if (PARTS.has('build')) {
      preprocess = await run('benchPreprocessBuild', Math.max(3, RUNS));
      const agg = aggregatePairedMetric(preprocess.threejs.samples, preprocess.gelatin.samples);
      rows['P-14'] = {
        id: 'P-14', ok: true, runs: agg.n,
        gelatinMs: preprocess.gelatin.medianMs, threeMs: preprocess.threejs.medianMs,
        gelatinColdMs: preprocess.gelatin.coldMs, threeColdMs: preprocess.threejs.coldMs,
        gelatinWasmLoaded: preprocess.gelatin.wasmLoaded,
        wallRatio: Number(agg.medianRatio.toFixed(2)),
        wallCi95: agg.ci95.map((x) => Number(x.toFixed(2))),
      };
    }

    // --- Benchmark 1: Multi-Scale Nanite Stress Ladder (ABBA interleaved) ---
    if (PARTS.has('ladder')) {
      const tierIds = SKIP_10B ? ['2M', '25M', '100M', '500M', '1B'] : ['2M', '25M', '100M', '500M', '1B', '10B'];
      for (const tier of tierIds) {
        const slug = tier.toLowerCase();
        const capView = tier === '2M' ? 'mid' : 'overview';
        const { gResults, tResults } = await runABBA(
          RUNS,
          async (i) => {
            const r = await run('runGelatinMeshletTier', tier, { ...runOpts, cinema: false, captureView: i === 0 ? capView : null });
            if (i === 0) {
              if (tier === '2M' && r.ok) {
                await snap('bench-2m-gelatin-beauty.png');
                await chrome.evaluate(`window.__setGelatinViz('clusters')`);
                await shoot('bench-2m-gelatin-clusters.png', r);
              } else {
                await shoot(`bench-${slug}-gelatin.png`, r);
              }
            }
            return r;
          },
          async (i) => {
            const r = await run('runThreeMeshletTier', tier, { ...runOpts, occlusionCulling: false, captureView: i === 0 ? capView : null });
            if (i === 0) {
              if (tier === '2M' && r.ok) {
                await snap('bench-2m-three-beauty.png');
                await chrome.evaluate('window.__setThreeDebug(true)');
                await shoot('bench-2m-three-clusters.png', r);
              } else {
                await shoot(`bench-${slug}-three.png`, r);
              }
            }
            return r;
          },
        );
        const vp = tier === '2M'
          ? compareShots('2M', 'bench-2m-gelatin-beauty.png', 'bench-2m-three-beauty.png')
          : compareShots(tier, `bench-${slug}-gelatin.png`, `bench-${slug}-three.png`);
        ladder[tier] = { gelatinMatched: gResults[0], threeOccOff: tResults[0], runs: { gelatin: gResults, three: tResults }, ...(vp ? { visualParity: vp } : {}) };
        if (tier === '2M') {
          rows['P-13'] = buildPairedRow('P-13', gResults, tResults, { viewKey: 'close', extra: vp ? { visualParity: vp } : {} });
          rows['P-07'] = buildPairedRow('P-07', gResults, tResults, { viewKey: 'mid', extra: vp ? { visualParity: vp } : {} });
          rows['P-06'] = buildPairedRow('P-06', gResults, tResults, { viewKey: 'far', extra: vp ? { visualParity: vp } : {} });
        } else {
          const map = { '25M': 'P-11', '100M': 'P-09', '500M': 'P-04', '1B': 'P-02', '10B': 'P-03' };
          rows[map[tier]] = buildPairedRow(map[tier], gResults, tResults, { viewKey: 'overview', extra: vp ? { visualParity: vp } : {} });
        }
      }
    }

    // --- Benchmark 2: Matched Scene (P-08 effects ON, P-12 effects OFF [R4]) ---
    if (PARTS.has('scene2')) {
      const post = await runABBA(
        RUNS,
        async (i) => {
          const r = await run('runScene2Gelatin', true, { ...runOpts, keepForCapture: i === 0 });
          if (i === 0) await shoot('bench-scene2-gelatin-post.png', r);
          return r;
        },
        async (i) => {
          const r = await run('runScene2Three', true, true, { ...runOpts, keepForCapture: i === 0 });
          if (i === 0) await shoot('bench-scene2-three-post.png', r);
          return r;
        },
      );
      const noPost = await runABBA(
        RUNS,
        () => run('runScene2Gelatin', false, runOpts),
        () => run('runScene2Three', true, false, runOpts),
      );
      const vp = compareShots('P-08', 'bench-scene2-gelatin-post.png', 'bench-scene2-three-post.png');
      scene2 = {
        withPostEffects: { gelatin: post.gResults[0], threeTuned: post.tResults[0], runs: post, ...(vp ? { visualParity: vp } : {}) },
        noPostEffects: { gelatin: noPost.gResults[0], threeTuned: noPost.tResults[0], runs: noPost },
      };
      rows['P-08'] = buildPairedRow('P-08', post.gResults, post.tResults, { extra: vp ? { visualParity: vp } : {} });
      rows['P-12'] = buildPairedRow('P-12', noPost.gResults, noPost.tResults);
    }

    // --- Benchmark 3 (P-15 & P-25 VRAM): 25M Shadowed + Textured Meshlets ---
    if (PARTS.has('shadows')) {
      const sh = await runABBA(
        RUNS,
        async (i) => {
          const r = await run('runGelatinMeshletTier', '25M', { ...runOpts, shadows: true, textured: true, captureView: i === 0 ? 'overview' : null });
          if (i === 0) await shoot('bench-25m-shadow-tex-gelatin.png', r);
          return r;
        },
        async (i) => {
          const r = await run('runThreeMeshletTier', '25M', { ...runOpts, occlusionCulling: false, shadows: true, textured: true, captureView: i === 0 ? 'overview' : null });
          if (i === 0) await shoot('bench-25m-shadow-tex-three.png', r);
          return r;
        },
      );
      const vp = compareShots('P-15', 'bench-25m-shadow-tex-gelatin.png', 'bench-25m-shadow-tex-three.png');
      shadows = { gelatin: sh.gResults[0], threejs: sh.tResults[0], runs: sh, ...(vp ? { visualParity: vp } : {}) };
      rows['P-15'] = buildPairedRow('P-15', sh.gResults, sh.tResults, { viewKey: 'overview', extra: vp ? { visualParity: vp } : {} });

      // P-25: Neutral hookGpu() VRAM accounting (asset VRAM vs total peak VRAM reported separately!)
      const gVram = sh.gResults.find((r) => r?.ok && r.vram)?.vram;
      const tVram = sh.tResults.find((r) => r?.ok && r.vram)?.vram;
      if (gVram && tVram && gVram.peakTotalMB > 0 && tVram.peakTotalMB > 0) {
        rows['P-25'] = {
          id: 'P-25', ok: true,
          gelatinAssetMB: gVram.peakAssetMB, gelatinTotalMB: gVram.peakTotalMB, gelatinRenderTargetMB: gVram.peakRenderTargetMB,
          threeAssetMB: tVram.peakAssetMB, threeTotalMB: tVram.peakTotalMB, threeRenderTargetMB: tVram.peakRenderTargetMB,
          assetRatio: Number((tVram.peakAssetMB / Math.max(0.01, gVram.peakAssetMB)).toFixed(2)),
          totalRatio: Number((tVram.peakTotalMB / Math.max(0.01, gVram.peakTotalMB)).toFixed(2)),
        };
      }
    }

    // --- Benchmark 4 (P-17): Occluded City 25M (Gelatin vs Three.js, Hi-Z ON) ---
    if (PARTS.has('city')) {
      const hizOn = await runABBA(
        RUNS,
        () => run('runOccludedCityGelatin', true, runOpts),
        () => run('runOccludedCityThree', true, runOpts),
      );
      const hizOffG = await run('runOccludedCityGelatin', false, { ...runOpts, doRaf: false });
      const hizOffT = await run('runOccludedCityThree', false, { ...runOpts, doRaf: false });
      city = { hizOn: hizOn.gResults[0], threeHizOn: hizOn.tResults[0], hizOff: hizOffG, threeHizOff: hizOffT, runs: hizOn };
      rows['P-17'] = buildPairedRow('P-17', hizOn.gResults, hizOn.tResults);
    }

    // --- Benchmark 5: P-10 (One Ball [R4]), P-01 (1k Moving), P-05 (256 Lights), P-23 (10k Moving) ---
    if (PARTS.has('moving')) {
      moving = {};
      for (const id of ['P-10', 'P-01', 'P-05', 'P-23']) {
        const res = await runABBA(
          RUNS,
          () => run('runMovingOrLightScene', id, 'gelatin', runOpts),
          () => run('runMovingOrLightScene', id, 'three', runOpts),
        );
        moving[id] = res;
        rows[id] = buildPairedRow(id, res.gResults, res.tResults);
      }
    }

    // --- Benchmark 6 (P-18..P-22): 5 Live-Edit Costs vs Three.js Counterparts ---
    if (PARTS.has('edits')) {
      edits = {};
      const iters = QUICK ? 6 : 12;
      for (const id of ['P-18', 'P-19', 'P-20', 'P-21', 'P-22']) {
        const res = await runABBA(
          RUNS,
          () => run('runLiveEdit', id, 'gelatin', iters),
          () => run('runLiveEdit', id, 'three', iters),
        );
        edits[id] = res;
        rows[id] = buildPairedRow(id, res.gResults, res.tResults);
      }
    }

    // --- Benchmark 8 (P-27): Moving Object under TAA on Textured Background ---
    if (PARTS.has('taa')) {
      const res = await runABBA(
        RUNS,
        () => run('runTaaTextured', 'gelatin', runOpts),
        () => run('runTaaTextured', 'three', runOpts),
      );
      taa = res;
      rows['P-27'] = buildPairedRow('P-27', res.gResults, res.tResults, {
        extra: {
          gelatinGhostPixels: res.gResults[0]?.ghostPixels ?? null,
          threeGhostPixels: res.tResults[0]?.ghostPixels ?? null,
        },
      });
    }

    consoleErrors = chrome.logs.filter((l) => l.type !== 'warning').map((l) => l.text);
    consoleWarnings = chrome.logs.filter((l) => l.type === 'warning').map((l) => l.text);
  } finally {
    await chrome.close();
  }

  // --- Benchmark 7 (P-16a Cold vs P-16b Warm First Frame) — runs sequentially under our GPU mutex! ---
  if (PARTS.has('firstframe') && !CPU) {
    const ffRuns = QUICK ? 2 : RUNS;
    const runFirstFrameOnce = async (engine, { cold, userDataDir }) => {
      const c = await openChrome({
        cpu: false, width: WIDTH, height: HEIGHT, uncapped: true,
        disableShaderCache: cold, userDataDir: cold ? null : userDataDir,
        lockLabel: `bench:firstframe:${cold ? 'cold' : 'warm'}:${engine}`,
      });
      try {
        await c.goto(`${server.url}__firstframe.html?engine=${engine}&w=${WIDTH}&h=${HEIGHT}`, 'window.__firstFrameDone', 60000);
        return await c.evaluate('window.__firstFrameResult');
      } finally {
        await c.close();
      }
    };

    // P-16a: Cold shader cache (fresh profile + disabled GPU shader disk cache every run)
    const cold = await runABBA(
      ffRuns,
      () => runFirstFrameOnce('gelatin', { cold: true }),
      () => runFirstFrameOnce('three', { cold: true }),
    );

    // P-16b: Warm shader cache (persistent profile warmed once per engine, then interleaved ABBA)
    const warmDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-warm-cache-'));
    let warm = { gResults: [], tResults: [] };
    try {
      await runFirstFrameOnce('gelatin', { cold: false, userDataDir: warmDir });
      await runFirstFrameOnce('three', { cold: false, userDataDir: warmDir });
      warm = await runABBA(
        ffRuns,
        () => runFirstFrameOnce('gelatin', { cold: false, userDataDir: warmDir }),
        () => runFirstFrameOnce('three', { cold: false, userDataDir: warmDir }),
      );
    } finally {
      try { fs.rmSync(warmDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); } catch { /* temp warm profile cleanup */ }
    }

    firstFrame = { cold, warm };
    const toWall = (list) => list.map((r) => (r?.ok ? { ok: true, wallMsPerFrame: r.mountToPixelMs, cpuMsPerFrame: r.mountToPixelMs } : r));
    rows['P-16a'] = buildPairedRow('P-16a', toWall(cold.gResults), toWall(cold.tResults));
    rows['P-16b'] = buildPairedRow('P-16b', toWall(warm.gResults), toWall(warm.tResults));
  }

  server.close();

  // ============================================================================
  // 6. Persist Report & Print Policy R4 Summary Table
  // ============================================================================
  const report = {
    schemaVersion: 5,
    timestamp: new Date().toISOString(),
    gitCommit: provenance.gitCommit,
    gitDirty: provenance.gitDirty,
    cliInvocation: provenance.cliInvocation,
    cliArgs: provenance.cliArgs,
    bundleMode: provenance.bundleMode,
    minified: provenance.minified,
    provenance,
    ...(prodBundles ? { prodBundles } : {}),
    resolution: `${WIDTH}x${HEIGHT}`,
    runs: RUNS,
    windowMs: WINDOW_MS,
    doRaf: DO_RAF,
    timestampsEnabled: TIMESTAMPS,
    forceBaseline: FORCE_BASELINE,
    softwareRendering: CPU,
    threeVersion: gpuInfo?.threeRevision ? `r${gpuInfo.threeRevision}` : PINNED_THREE,
    pinnedThree: PINNED_THREE,
    gpu: gpuInfo,
    rows,
    visualParity,
    preprocessBuild: preprocess,
    benchmark1_naniteLadder: ladder,
    benchmark2_matchedScene: scene2,
    benchmark3_shadowedTexturedMeshlets25M: shadows,
    benchmark4_occludedCity25M: city,
    benchmark5_movingAndLights: moving,
    benchmark6_liveEdits: edits,
    benchmark7_firstFrame: firstFrame,
    benchmark8_taaTextured: taa,
    consoleErrors,
    consoleWarnings,
  };

  const defaultOutName = CPU
    ? 'gpu-bench-report-cpu.json'
    : PROD
      ? 'gpu-bench-report-prod.json'
      : 'gpu-bench-report.json';
  const reportPath = path.resolve(ROOT, option('--out', path.join('dist', defaultOutName)));
  fs.mkdirSync(path.dirname(reportPath), { recursive: true });
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n', 'utf8');

  const evaluation = evaluateGateReport(report, { rootDir: ROOT });
  console.log('\n' + formatGateMarkdown(evaluation, report));
  console.log(`Bundle mode:    ${provenance.bundleMode} (git ${provenance.gitCommit ? provenance.gitCommit.slice(0, 10) : 'unknown'})`);
  console.log(`Report written: ${reportPath}`);
  console.log(`Screenshots:    ${SHOTS_DIR}`);
  console.log(`Console errors: ${consoleErrors.length}   Warnings: ${consoleWarnings.length}`);
  for (const text of new Set([...consoleErrors, ...consoleWarnings])) console.log(`  ${text}`);

  const failedRows = Object.values(rows).filter((r) => r && r.ok === false);
  for (const f of failedRows) console.error(`FAILED ${f.id}: ${f.error}`);
  if (failedRows.length || consoleErrors.length) process.exitCode = 1;
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  await main();
}
