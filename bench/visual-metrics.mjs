#!/usr/bin/env node
// Pure-JS, zero-dependency Objective Visual Metrics & Iso-Quality Pareto Front Runner (Phase 0B / v4.0 §3.3).
//
// Implements:
//   - V1 Reference Fidelity: perceptual FLIP-inspired (CSF-filtered OKLab ΔE + Sobel spatial feature error),
//     OKLab ΔE, CIELAB ΔE, PSNR, windowed SSIM, 2-seed Cycles convergence check, plus optional external `flip`/`cvvdp` CLI hooks.
//   - V2 Temporal Stability: reference-relative motion-compensated temporal error |(I_t - W(I_{t-1})) - (R_t - W(R_{t-1}))|
//     with disocclusion masking + textured-background moving-object ghosting counter (P-27).
//   - V3 Aliasing: 16x16 stratified sub-pixel jitter + Blackman-Harris SSAA resolver + edge aliasing error.
//   - V6 Iso-Quality Pareto Front: non-dominated frontier extraction & strict >= 2.5x dominance verification.
//   - Policy R5 Visual Parity / Non-Inferiority check for P-xx speed rows & effect-size comparison for S-xx rows.

import { execFile } from 'node:child_process';
import path from 'node:path';
import { promisify } from 'node:util';
import { quantile, summarize } from './stats.mjs';

const execFileAsync = promisify(execFile);

// ============================================================================
// 1. Color Spaces, Tone Mappers & Image Normalization
// ============================================================================

export function srgbToLinear(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

/** Khronos PBR Neutral (May 2024) exact reference tone mapper on linear RGB -> display linear [0, 1]. */
export function toneMapPbrNeutral(r, g, b) {
  const startCompression = 0.8 - 0.04;
  const desaturation = 0.15;
  const x = Math.min(r, g, b);
  const offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  let cr = Math.max(0, r - offset), cg = Math.max(0, g - offset), cb = Math.max(0, b - offset);
  const peak = Math.max(cr, cg, cb);
  if (peak < startCompression) return [cr, cg, cb];
  const d = 1.0 - startCompression;
  const newPeak = 1.0 - (d * d) / (peak + d - startCompression);
  const scale = newPeak / peak;
  cr *= scale; cg *= scale; cb *= scale;
  const gDesat = 1.0 / (desaturation * (peak - newPeak) + 1.0);
  return [
    newPeak + (cr - newPeak) * gDesat,
    newPeak + (cg - newPeak) * gDesat,
    newPeak + (cb - newPeak) * gDesat,
  ];
}

/** Compact AgX-inspired inset + sigmoid tone mapper for linear HDR evaluation when external OCIO LUT is absent. */
export function toneMapAgx(r, g, b) {
  // Inset matrix (Blender 4.x AgX default inset)
  let x = Math.max(1e-10, 0.842479062253094 * r + 0.0784335999999992 * g + 0.0792237451477643 * b);
  let y = Math.max(1e-10, 0.0423282422610123 * r + 0.878468636469772 * g + 0.0791661274605434 * b);
  let z = Math.max(1e-10, 0.0423756549057051 * r + 0.0784336 * g + 0.879142973793104 * b);
  const logEncode = (v) => {
    const lv = Math.max(-12.47393, Math.min(4.026069, Math.log2(v)));
    const t = (lv + 12.47393) / 16.5;
    // 6th-order AgX default contrast curve (Troy Sobotka / Filament)
    return Math.max(0, Math.min(1,
      15.5 * Math.pow(t, 6) - 40.14 * Math.pow(t, 5) + 31.96 * Math.pow(t, 4) - 6.868 * Math.pow(t, 3) + 0.4298 * t * t + 0.1191 * t - 0.00232,
    ));
  };
  x = logEncode(x); y = logEncode(y); z = logEncode(z);
  // Outset matrix
  const or = 1.19687900512017 * x - 0.0980208811401368 * y - 0.0990297440797205 * z;
  const og = -0.0528968517574562 * x + 1.15190312990417 * y - 0.0989611768448433 * z;
  const ob = -0.0529716355144438 * x - 0.0980434501171241 * y + 1.15107367264116 * z;
  return [srgbToLinear(or), srgbToLinear(og), srgbToLinear(ob)];
}

export function applyToneMap(r, g, b, mode = 'agx', exposure = 1.0) {
  const er = Math.max(0, r * exposure), eg = Math.max(0, g * exposure), eb = Math.max(0, b * exposure);
  if (mode === 'pbr-neutral') return toneMapPbrNeutral(er, eg, eb);
  if (mode === 'none') return [Math.min(1, er), Math.min(1, eg), Math.min(1, eb)];
  return toneMapAgx(er, eg, eb);
}

/** Exact Björn Ottosson (2020) linear sRGB -> OKLab [L, a, b]. */
export function linearRgbToOklab(r, g, b) {
  const l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
  const m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
  const s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
  const l3 = Math.cbrt(Math.max(0, l));
  const m3 = Math.cbrt(Math.max(0, m));
  const s3 = Math.cbrt(Math.max(0, s));
  return [
    0.2104542553 * l3 + 0.7936177850 * m3 - 0.0040720468 * s3,
    1.9779984951 * l3 - 2.4285922050 * m3 + 0.4505937099 * s3,
    0.0259040371 * l3 + 0.7827717662 * m3 - 0.8086757660 * s3,
  ];
}

/** Linear sRGB -> D65 CIE L*a*b* [L*, a*, b*]. */
export function linearRgbToCielab(r, g, b) {
  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000;
  const z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(Math.max(0, x)), fy = f(Math.max(0, y)), fz = f(Math.max(0, z));
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

/**
 * Normalizes an image `{ width, height, data, linear? }` into display-referred linear RGB,
 * display sRGB [0..1], OKLab planes, and Rec.709 luminance.
 */
function prepareImage(img, { toneMapping = 'agx', exposure = 1.0 } = {}) {
  const { width, height, data } = img;
  const n = width * height;
  const isFloat = data instanceof Float32Array || data instanceof Float64Array || Boolean(img.linear);
  const srgb = new Float32Array(n * 3);
  const lin = new Float32Array(n * 3);
  const okL = new Float32Array(n);
  const okA = new Float32Array(n);
  const okB = new Float32Array(n);
  const lum = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    let lr, lg, lb, sr, sg, sb;
    if (isFloat) {
      [lr, lg, lb] = applyToneMap(data[o], data[o + 1], data[o + 2], toneMapping, exposure);
      sr = linearToSrgb(lr); sg = linearToSrgb(lg); sb = linearToSrgb(lb);
    } else {
      sr = data[o] / 255; sg = data[o + 1] / 255; sb = data[o + 2] / 255;
      lr = srgbToLinear(sr); lg = srgbToLinear(sg); lb = srgbToLinear(sb);
    }
    const p3 = i * 3;
    lin[p3] = lr; lin[p3 + 1] = lg; lin[p3 + 2] = lb;
    srgb[p3] = sr; srgb[p3 + 1] = sg; srgb[p3 + 2] = sb;
    const [L, a, b] = linearRgbToOklab(lr, lg, lb);
    okL[i] = L; okA[i] = a; okB[i] = b;
    lum[i] = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
  }
  return { width, height, n, srgb, lin, okL, okA, okB, lum };
}

/** Separable 1D Gaussian blur for CSF spatial filtering (ppd-scaled sigma). */
function gaussianBlurPlane(plane, width, height, sigma) {
  if (sigma < 0.25) return plane.slice();
  const radius = Math.max(1, Math.min(8, Math.ceil(sigma * 2.5)));
  const kernel = new Float32Array(radius * 2 + 1);
  let sum = 0;
  for (let k = -radius; k <= radius; k++) {
    const w = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + radius] = w;
    sum += w;
  }
  for (let k = 0; k < kernel.length; k++) kernel[k] /= sum;

  const tmp = new Float32Array(width * height);
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.max(0, Math.min(width - 1, x + k));
        acc += plane[row + sx] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = Math.max(0, Math.min(height - 1, y + k));
        acc += tmp[sy * width + x] * kernel[k + radius];
      }
      out[row + x] = acc;
    }
  }
  return out;
}

/** Computes Sobel gradient magnitude [gx, gy] on a scalar luminance plane. */
function sobelGradient(plane, width, height) {
  const gx = new Float32Array(width * height);
  const gy = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1) * width;
    const y0 = y * width;
    const yp = Math.min(height - 1, y + 1) * width;
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const i = y0 + x;
      gx[i] = (-plane[ym + xm] + plane[ym + xp] - 2 * plane[y0 + xm] + 2 * plane[y0 + xp] - plane[yp + xm] + plane[yp + xp]) * 0.25;
      gy[i] = (-plane[ym + xm] - 2 * plane[ym + x] - plane[ym + xp] + plane[yp + xm] + 2 * plane[yp + x] + plane[yp + xp]) * 0.25;
    }
  }
  return { gx, gy };
}

// ============================================================================
// 2. V1 Reference Fidelity (FLIP-like, OKLab/CIELAB ΔE, PSNR, SSIM, Cycles 2-Seed)
// ============================================================================

function computeWindowedSsim(lumA, lumB, width, height, win = 8) {
  const C1 = 0.01 * 0.01;
  const C2 = 0.03 * 0.03;
  const step = Math.max(1, Math.min(win, Math.min(width, height)));
  let total = 0, count = 0;
  for (let y = 0; y <= height - step; y += step) {
    for (let x = 0; x <= width - step; x += step) {
      let ma = 0, mb = 0;
      const area = step * step;
      for (let j = 0; j < step; j++) {
        const row = (y + j) * width + x;
        for (let i = 0; i < step; i++) {
          ma += lumA[row + i];
          mb += lumB[row + i];
        }
      }
      ma /= area; mb /= area;
      let va = 0, vb = 0, cov = 0;
      for (let j = 0; j < step; j++) {
        const row = (y + j) * width + x;
        for (let i = 0; i < step; i++) {
          const da = lumA[row + i] - ma;
          const db = lumB[row + i] - mb;
          va += da * da; vb += db * db; cov += da * db;
        }
      }
      va /= area; vb /= area; cov /= area;
      const num = (2 * ma * mb + C1) * (2 * cov + C2);
      const den = (ma * ma + mb * mb + C1) * (va + vb + C2);
      total += num / (den || 1);
      count++;
    }
  }
  return count ? total / count : 1.0;
}

/**
 * Computes full V1 Reference Fidelity metrics between `candidate` and `reference` images
 * (`{ width, height, data: Uint8Array | Float32Array, linear?: boolean }`).
 */
export function computeV1Metrics(
  candidate,
  reference,
  { ppd = 40, toneMapping = 'agx', exposure = 1.0, returnMap = false } = {},
) {
  if (candidate.width !== reference.width || candidate.height !== reference.height) {
    throw new Error(`Dimension mismatch: candidate ${candidate.width}x${candidate.height} vs reference ${reference.width}x${reference.height}`);
  }
  const A = prepareImage(candidate, { toneMapping, exposure });
  const B = prepareImage(reference, { toneMapping, exposure });
  const { width, height, n } = A;

  // CSF-scaled Gaussian blur (luminance sharper than chrominance, calibrated to pixels-per-degree)
  const lumSigma = Math.max(0.4, ppd / 60);
  const chrSigma = Math.max(0.8, ppd / 28);
  const fLA = gaussianBlurPlane(A.okL, width, height, lumSigma);
  const fLB = gaussianBlurPlane(B.okL, width, height, lumSigma);
  const fAA = gaussianBlurPlane(A.okA, width, height, chrSigma);
  const fAB = gaussianBlurPlane(B.okA, width, height, chrSigma);
  const fBA = gaussianBlurPlane(A.okB, width, height, chrSigma);
  const fBB = gaussianBlurPlane(B.okB, width, height, chrSigma);

  // Spatial feature (edge) gradients
  const gradA = sobelGradient(A.lum, width, height);
  const gradB = sobelGradient(B.lum, width, height);

  const flipErrors = new Float32Array(n);
  const oklabErrors = new Float32Array(n);
  const cielabErrors = new Float32Array(n);
  let mse = 0;

  for (let i = 0; i < n; i++) {
    const p3 = i * 3;
    const dr = A.srgb[p3] - B.srgb[p3];
    const dg = A.srgb[p3 + 1] - B.srgb[p3 + 1];
    const db = A.srgb[p3 + 2] - B.srgb[p3 + 2];
    mse += (dr * dr + dg * dg + db * db) / 3;

    // Raw OKLab & CIELAB ΔE
    const dOk = Math.hypot(A.okL[i] - B.okL[i], A.okA[i] - B.okA[i], A.okB[i] - B.okB[i]);
    oklabErrors[i] = dOk;

    const labA = linearRgbToCielab(A.lin[p3], A.lin[p3 + 1], A.lin[p3 + 2]);
    const labB = linearRgbToCielab(B.lin[p3], B.lin[p3 + 1], B.lin[p3 + 2]);
    cielabErrors[i] = Math.hypot(labA[0] - labB[0], labA[1] - labB[1], labA[2] - labB[2]);

    // FLIP-like color error mapped cleanly to [0, 1] via perceptual JND normalization
    const csfDelta = Math.hypot(fLA[i] - fLB[i], (fAA[i] - fAB[i]) * 1.35, (fBA[i] - fBB[i]) * 1.35);
    const dEc = Math.min(1.0, Math.pow(Math.min(1.0, csfDelta / 0.35), 0.72));

    // FLIP-like spatial feature error (Sobel gradient vector difference)
    const dGrad = Math.hypot(gradA.gx[i] - gradB.gx[i], gradA.gy[i] - gradB.gy[i]);
    const dEf = Math.min(1.0, Math.pow(Math.min(1.0, dGrad / 0.75), 0.5));

    // Andersson et al. (2020) combination: dEc^(1 - dEf) modulated cleanly so 0 error stays 0
    flipErrors[i] = (dEc === 0 && dEf === 0) ? 0 : Math.min(1.0, dEc > 0 ? Math.pow(dEc, 1.0 - 0.55 * dEf) : dEf * 0.5);
  }

  mse /= Math.max(1, n);
  const psnr = mse <= 1e-12 ? 99.0 : Math.min(99.0, 10 * Math.log10(1.0 / mse));
  const ssim = computeWindowedSsim(A.lum, B.lum, width, height);

  const flipStats = summarize(flipErrors);
  const okStats = summarize(oklabErrors);
  const labStats = summarize(cielabErrors);

  return {
    width,
    height,
    ppd,
    psnr: Number(psnr.toFixed(3)),
    ssim: Number(ssim.toFixed(5)),
    flipLike: {
      mean: Number(flipStats.mean.toFixed(5)),
      median: Number(flipStats.median.toFixed(5)),
      p95: Number(flipStats.p95.toFixed(5)),
      p99: Number(flipStats.p99.toFixed(5)),
      max: Number(flipStats.max.toFixed(5)),
    },
    oklabDeltaE: {
      mean: Number(okStats.mean.toFixed(5)),
      p95: Number(okStats.p95.toFixed(5)),
      max: Number(okStats.max.toFixed(5)),
    },
    cielabDeltaE: {
      mean: Number(labStats.mean.toFixed(3)),
      p95: Number(labStats.p95.toFixed(3)),
      max: Number(labStats.max.toFixed(3)),
    },
    ...(returnMap ? { errorMap: flipErrors } : {}),
  };
}

/**
 * 2-seed Cycles reference convergence check (v4.0 §3.3):
 * Requires FLIP(refSeed1, refSeed2) < 20% of the smaller engine's error so MC noise never masks differences.
 */
export function checkCyclesConvergence(refSeed1, refSeed2, smallerEngineError, opts = {}) {
  const m = computeV1Metrics(refSeed1, refSeed2, opts);
  const threshold = smallerEngineError * 0.2;
  const converged = m.flipLike.mean < threshold;
  return {
    converged,
    refNoiseFlip: m.flipLike.mean,
    threshold: Number(threshold.toFixed(5)),
    ratio: smallerEngineError > 0 ? Number((m.flipLike.mean / smallerEngineError).toFixed(4)) : Infinity,
  };
}

// ============================================================================
// 3. External CLI Tool Hooks (`flip`, `cvvdp`) — optional, graceful when absent
// ============================================================================

async function probeBinary(cmd, args = ['--version']) {
  try {
    await execFileAsync(cmd, args, { timeout: 3000 });
    return true;
  } catch (e) {
    // ENOENT means binary is not on PATH; non-zero exit with output still means binary exists.
    return e?.code !== 'ENOENT';
  }
}

export async function detectExternalVisualTools() {
  const [flip, cvvdp] = await Promise.all([
    probeBinary('flip', ['-h']),
    probeBinary('cvvdp', ['--help']),
  ]);
  return { flip, cvvdp };
}

export async function runExternalFlip(referencePath, testPath, { ppd = 40 } = {}) {
  try {
    const { stdout } = await execFileAsync('flip', ['-r', referencePath, '-t', testPath, '--pixels-per-degree', String(ppd)], { timeout: 60000 });
    const meanMatch = /Mean:\s*([0-9.]+)/i.exec(stdout);
    const p95Match = /95th\s+percentile:\s*([0-9.]+)/i.exec(stdout);
    return {
      available: true,
      mean: meanMatch ? Number(meanMatch[1]) : null,
      p95: p95Match ? Number(p95Match[1]) : null,
      raw: stdout.trim(),
    };
  } catch (e) {
    if (e?.code === 'ENOENT') return { available: false, reason: 'flip CLI not found on PATH' };
    throw e;
  }
}

export async function runExternalCvvdp(referencePath, testPath, { display = 'standard_4k' } = {}) {
  try {
    const { stdout } = await execFileAsync('cvvdp', ['--ref', referencePath, '--test', testPath, '--display', display], { timeout: 120000 });
    const jodMatch = /JOD[:\s=]+([0-9.]+)/i.exec(stdout);
    return {
      available: true,
      jod: jodMatch ? Number(jodMatch[1]) : null,
      raw: stdout.trim(),
    };
  } catch (e) {
    if (e?.code === 'ENOENT') return { available: false, reason: 'cvvdp CLI not found on PATH' };
    throw e;
  }
}

// ============================================================================
// 4. V2 Temporal Stability (Reference-Relative Warped Error + Textured Ghosting)
// ============================================================================

function sampleBilinearRgb(rgb, width, height, x, y, out) {
  const cx = Math.max(0, Math.min(width - 1, x));
  const cy = Math.max(0, Math.min(height - 1, y));
  const x0 = Math.floor(cx), y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1), y1 = Math.min(height - 1, y0 + 1);
  const fx = cx - x0, fy = cy - y0;
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  const i00 = (y0 * width + x0) * 3, i10 = (y0 * width + x1) * 3;
  const i01 = (y1 * width + x0) * 3, i11 = (y1 * width + x1) * 3;
  out[0] = rgb[i00] * w00 + rgb[i10] * w10 + rgb[i01] * w01 + rgb[i11] * w11;
  out[1] = rgb[i00 + 1] * w00 + rgb[i10 + 1] * w10 + rgb[i01 + 1] * w01 + rgb[i11 + 1] * w11;
  out[2] = rgb[i00 + 2] * w00 + rgb[i10 + 2] * w10 + rgb[i01 + 2] * w01 + rgb[i11 + 2] * w11;
}

/**
 * Reference-relative temporal error (Lai 2018 / TecoGAN 2020, v4.0 §3.3):
 *   e_t(p) = |(I_t(p) - W(I_{t-1})(p)) - (R_t(p) - W(R_{t-1})(p))|
 * Excludes disoccluded pixels via `disocclusionMasks[t]` (1 = disoccluded) or out-of-bounds warp.
 */
export function computeV2TemporalMetrics(
  seqTest,
  seqRef,
  { flows = null, disocclusionMasks = null, toneMapping = 'agx', exposure = 1.0 } = {},
) {
  const frames = Math.min(seqTest.length, seqRef.length);
  if (frames < 2) throw new Error('computeV2TemporalMetrics requires at least 2 frames in both sequences');

  const testPrepped = seqTest.slice(0, frames).map((f) => prepareImage(f, { toneMapping, exposure }));
  const refPrepped = seqRef.slice(0, frames).map((f) => prepareImage(f, { toneMapping, exposure }));
  const { width, height, n } = testPrepped[0];

  const perFrameErrors = [];
  const allValidPixelErrors = [];
  let totalValid = 0, totalPixels = 0;
  const warpI = [0, 0, 0], warpR = [0, 0, 0];

  for (let t = 1; t < frames; t++) {
    const It = testPrepped[t].srgb, Iprev = testPrepped[t - 1].srgb;
    const Rt = refPrepped[t].srgb, Rprev = refPrepped[t - 1].srgb;
    const flow = flows?.[t] ?? null;
    const mask = disocclusionMasks?.[t] ?? null;

    let frameSum = 0, valid = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        totalPixels++;
        if (mask && mask[idx]) continue;

        let prevX = x, prevY = y;
        if (flow) {
          prevX = x - flow[idx * 2];
          prevY = y - flow[idx * 2 + 1];
          if (prevX < 0 || prevY < 0 || prevX > width - 1 || prevY > height - 1) continue;
        }

        const p3 = idx * 3;
        if (flow) {
          sampleBilinearRgb(Iprev, width, height, prevX, prevY, warpI);
          sampleBilinearRgb(Rprev, width, height, prevX, prevY, warpR);
        } else {
          warpI[0] = Iprev[p3]; warpI[1] = Iprev[p3 + 1]; warpI[2] = Iprev[p3 + 2];
          warpR[0] = Rprev[p3]; warpR[1] = Rprev[p3 + 1]; warpR[2] = Rprev[p3 + 2];
        }

        const er = Math.abs((It[p3] - warpI[0]) - (Rt[p3] - warpR[0]));
        const eg = Math.abs((It[p3 + 1] - warpI[1]) - (Rt[p3 + 1] - warpR[1]));
        const eb = Math.abs((It[p3 + 2] - warpI[2]) - (Rt[p3 + 2] - warpR[2]));
        const err = (er + eg + eb) / 3;
        frameSum += err;
        valid++;
        totalValid++;
        allValidPixelErrors.push(err);
      }
    }
    perFrameErrors.push(valid ? Number((frameSum / valid).toFixed(5)) : 0);
  }

  const st = summarize(allValidPixelErrors);
  return {
    frames,
    transitions: frames - 1,
    meanTemporalError: Number((st.mean ?? 0).toFixed(5)),
    p95TemporalError: Number((st.p95 ?? 0).toFixed(5)),
    maxFrameError: perFrameErrors.length ? Math.max(...perFrameErrors) : 0,
    perFrameErrors,
    validPixelFraction: totalPixels ? Number((totalValid / totalPixels).toFixed(4)) : 0,
  };
}

/**
 * Counts moving-object TAA ghosting pixels against a textured background reference (`P-27`),
 * excluding pixels inside `(maskCenter, maskRadius)` where the moving object currently sits.
 */
export function measureTexturedGhosting(
  frame,
  bgReference,
  maskCenter,
  maskRadius,
  { deltaEThreshold = 0.06, rgbThreshold = 24 } = {},
) {
  const A = prepareImage(frame);
  const B = prepareImage(bgReference);
  const { width, height } = A;
  const [cx, cy] = maskCenter;
  const r2 = maskRadius * maskRadius;
  let ghostPixels = 0, testedPixels = 0, sumDeltaE = 0, maxDeltaE = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dx = x - cx, dy = y - cy;
      if (dx * dx + dy * dy <= r2) continue;
      testedPixels++;
      const i = y * width + x;
      const dE = Math.hypot(A.okL[i] - B.okL[i], A.okA[i] - B.okA[i], A.okB[i] - B.okB[i]);
      const p3 = i * 3;
      const maxRgb255 = Math.max(
        Math.abs(A.srgb[p3] - B.srgb[p3]),
        Math.abs(A.srgb[p3 + 1] - B.srgb[p3 + 1]),
        Math.abs(A.srgb[p3 + 2] - B.srgb[p3 + 2]),
      ) * 255;
      if (dE > deltaEThreshold && maxRgb255 > rgbThreshold) {
        ghostPixels++;
        sumDeltaE += dE;
        if (dE > maxDeltaE) maxDeltaE = dE;
      }
    }
  }
  return {
    ghostPixels,
    testedPixels,
    ghostFraction: testedPixels ? Number((ghostPixels / testedPixels).toFixed(6)) : 0,
    meanGhostDeltaE: ghostPixels ? Number((sumDeltaE / ghostPixels).toFixed(5)) : 0,
    maxGhostDeltaE: Number(maxDeltaE.toFixed(5)),
  };
}

// ============================================================================
// 5. V3 Aliasing (16x16 Stratified Blackman-Harris SSAA & Edge Aliasing Error)
// ============================================================================

/** 4-term Blackman-Harris window weight for normalized offset u in [-0.5, 0.5] (filter width 1.5 px). */
export function blackmanHarrisWeight(dx, dy, filterRadius = 0.75) {
  const eval1D = (u) => {
    const t = (u / (2 * filterRadius)) + 0.5;
    if (t <= 0 || t >= 1) return 0;
    const p = 2 * Math.PI * t;
    return 0.35875 - 0.48829 * Math.cos(p) + 0.14128 * Math.cos(2 * p) - 0.01168 * Math.cos(3 * p);
  };
  return eval1D(dx) * eval1D(dy);
}

/** Deterministic 16x16 stratified sub-pixel jitter offsets in [-0.5, 0.5]^2 (256 samples, shared identically by both engines). */
export function generateStratified16x16Offsets(seed = 0x1616a11a) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const offsets = [];
  for (let sy = 0; sy < 16; sy++) {
    for (let sx = 0; sx < 16; sx++) {
      const dx = (sx + next()) / 16 - 0.5;
      const dy = (sy + next()) / 16 - 0.5;
      offsets.push({ dx, dy, weight: blackmanHarrisWeight(dx, dy) });
    }
  }
  return offsets;
}

/** Resolves a list of sub-pixel jittered renders into a Blackman-Harris filtered SSAA reference image. */
export function resolveStratifiedSSAA(samples, width, height, offsets = null) {
  if (!samples.length) throw new Error('resolveStratifiedSSAA requires at least 1 sample');
  const n = width * height;
  const accum = new Float64Array(n * 3);
  let wSum = 0;

  for (let s = 0; s < samples.length; s++) {
    const w = offsets?.[s]?.weight ?? 1.0;
    wSum += w;
    const img = samples[s];
    const isFloat = img.data instanceof Float32Array || img.data instanceof Float64Array || Boolean(img.linear);
    for (let i = 0; i < n; i++) {
      const o = i * 4, p3 = i * 3;
      const r = isFloat ? img.data[o] : srgbToLinear(img.data[o] / 255);
      const g = isFloat ? img.data[o + 1] : srgbToLinear(img.data[o + 1] / 255);
      const b = isFloat ? img.data[o + 2] : srgbToLinear(img.data[o + 2] / 255);
      accum[p3] += r * w; accum[p3 + 1] += g * w; accum[p3 + 2] += b * w;
    }
  }

  const out = new Uint8Array(n * 4);
  const inv = 1 / (wSum || 1);
  for (let i = 0; i < n; i++) {
    const o = i * 4, p3 = i * 3;
    out[o] = Math.round(linearToSrgb(accum[p3] * inv) * 255);
    out[o + 1] = Math.round(linearToSrgb(accum[p3 + 1] * inv) * 255);
    out[o + 2] = Math.round(linearToSrgb(accum[p3 + 2] * inv) * 255);
    out[o + 3] = 255;
  }
  return { width, height, data: out };
}

/** V3 Aliasing score comparing an engine's real-time output against its own 16x16 stratified SSAA reference. */
export function computeV3AliasingMetrics(outputImage, ssaaRef, opts = {}) {
  const v1 = computeV1Metrics(outputImage, ssaaRef, opts);
  const A = prepareImage(outputImage, opts);
  const B = prepareImage(ssaaRef, opts);
  const gA = sobelGradient(A.lum, A.width, A.height);
  const gB = sobelGradient(B.lum, B.width, B.height);
  const edgeDiffs = [];
  for (let i = 0; i < A.n; i++) {
    const magB = Math.hypot(gB.gx[i], gB.gy[i]);
    if (magB < 0.05) continue;
    const magA = Math.hypot(gA.gx[i], gA.gy[i]);
    edgeDiffs.push(Math.abs(magA - magB));
  }
  const edgeSt = summarize(edgeDiffs);
  return {
    flipLike: v1.flipLike,
    ssim: v1.ssim,
    psnr: v1.psnr,
    edgePixelCount: edgeDiffs.length,
    edgeMeanError: Number((edgeSt.mean ?? 0).toFixed(5)),
    edgeP95Error: Number((edgeSt.p95 ?? 0).toFixed(5)),
  };
}

// ============================================================================
// 6. V6 Iso-Quality Pareto Front & Dominance Evaluation
// ============================================================================

function toErrorPoint(pt, higherIsBetter = false) {
  const ms = Number(pt.ms);
  const rawErr = pt.error !== undefined ? Number(pt.error) : (higherIsBetter ? -Number(pt.quality) : Number(pt.quality));
  return { ...pt, ms, error: rawErr };
}

/**
 * Computes the exact non-dominated lower-left Pareto frontier (minimizing both `ms` and `error`).
 * Points are returned sorted by ascending `ms` with strictly decreasing `error`.
 */
export function computeParetoFront(points, { higherIsBetter = false } = {}) {
  const clean = (points ?? [])
    .map((p) => toErrorPoint(p, higherIsBetter))
    .filter((p) => Number.isFinite(p.ms) && p.ms > 0 && Number.isFinite(p.error))
    .sort((a, b) => (a.ms !== b.ms ? a.ms - b.ms : a.error - b.error));

  const front = [];
  let bestErr = Infinity;
  for (const p of clean) {
    if (p.error < bestErr - 1e-12) {
      front.push(p);
      bestErr = p.error;
    }
  }
  return front;
}

/**
 * Evaluates V6 Iso-Quality Pareto Dominance:
 * For every point `(t_ms, t_err)` on Three.js's Pareto frontier, finds the minimum Gelatin `ms`
 * achieving equal-or-better quality (`g_err <= t_err`, optionally piecewise-linearly interpolated
 * along Gelatin's frontier) and verifies speedup `t_ms / g_ms >= requiredSpeedup` (default 2.5x).
 */
export function evaluateParetoDominance(
  gelatinPoints,
  threePoints,
  { requiredSpeedup = 2.5, higherIsBetter = false, interpolate = true } = {},
) {
  const gelatinFront = computeParetoFront(gelatinPoints, { higherIsBetter });
  const threeFront = computeParetoFront(threePoints, { higherIsBetter });
  if (!gelatinFront.length || !threeFront.length) {
    return {
      dominates: false,
      requiredSpeedup,
      minSpeedup: null,
      medianSpeedup: null,
      maxSpeedup: null,
      matchedAllThreePoints: false,
      comparisons: [],
      gelatinFront,
      threeFront,
      reason: 'Missing Pareto samples for one or both engines',
    };
  }

  const comparisons = [];
  let matchedAll = true;

  for (const tp of threeFront) {
    // Find first Gelatin frontier point achieving error <= tp.error (fastest such point since front is sorted by ms)
    const idx = gelatinFront.findIndex((gp) => gp.error <= tp.error + 1e-12);
    if (idx < 0) {
      matchedAll = false;
      comparisons.push({
        threePreset: tp.preset ?? null,
        threeMs: tp.ms,
        threeError: tp.error,
        gelatinMatchedMs: null,
        speedup: null,
        passed: false,
        reason: `Gelatin best error (${gelatinFront[gelatinFront.length - 1].error}) worse than Three (${tp.error})`,
      });
      continue;
    }

    let gMs = gelatinFront[idx].ms;
    // Piecewise-linear conservative interpolation between faster (idx-1, higher error) and (idx, lower error)
    if (interpolate && idx > 0) {
      const prev = gelatinFront[idx - 1];
      const curr = gelatinFront[idx];
      if (prev.error > tp.error && curr.error < prev.error) {
        const frac = (prev.error - tp.error) / (prev.error - curr.error);
        gMs = prev.ms + (curr.ms - prev.ms) * frac;
      }
    }

    const speedup = tp.ms / Math.max(1e-9, gMs);
    comparisons.push({
      threePreset: tp.preset ?? null,
      threeMs: Number(tp.ms.toFixed(3)),
      threeError: Number(tp.error.toFixed(5)),
      gelatinMatchedMs: Number(gMs.toFixed(3)),
      speedup: Number(speedup.toFixed(3)),
      passed: speedup >= requiredSpeedup,
    });
  }

  const speedups = comparisons.map((c) => c.speedup).filter((v) => v != null).sort((a, b) => a - b);
  const minSpeedup = speedups.length ? speedups[0] : null;
  const medianSpeedup = speedups.length ? quantile(speedups, 0.5) : null;
  const maxSpeedup = speedups.length ? speedups[speedups.length - 1] : null;
  const dominates = matchedAll && comparisons.every((c) => c.passed);

  return {
    dominates,
    requiredSpeedup,
    minSpeedup: minSpeedup != null ? Number(minSpeedup.toFixed(2)) : null,
    medianSpeedup: medianSpeedup != null ? Number(medianSpeedup.toFixed(2)) : null,
    maxSpeedup: maxSpeedup != null ? Number(maxSpeedup.toFixed(2)) : null,
    matchedAllThreePoints: matchedAll,
    comparisons,
    gelatinFront,
    threeFront,
    reason: dominates
      ? `Gelatin Pareto front dominates Three.js across all ${comparisons.length} points (min ${minSpeedup.toFixed(2)}x >= ${requiredSpeedup}x)`
      : !matchedAll
        ? 'Gelatin failed to reach Three.js quality on at least one frontier point'
        : `Min iso-quality speedup ${minSpeedup.toFixed(2)}x below ${requiredSpeedup}x bar`,
  };
}

// ============================================================================
// 7. Policy R5 Visual Parity / Non-Inferiority (P-xx) & Objective Effect Size (S-xx)
// ============================================================================

/**
 * Policy R5 Visual Parity / Non-Inferiority gate for `P-xx` speed rows:
 * Passes when Gelatin has zero omitted required features and is within non-inferiority bounds
 * of Three.js (<= 5% relative FLIP regression OR <= 0.02 absolute FLIP delta).
 */
export function evaluateVisualParity(
  gelatinV1,
  threeV1,
  { maxRelativeRegression = 0.05, maxAbsoluteFlipDelta = 0.02, omittedFeatures = [] } = {},
) {
  const gErr = gelatinV1?.flipLike?.mean ?? gelatinV1?.flipMean;
  const tErr = threeV1?.flipLike?.mean ?? threeV1?.flipMean;
  if (!(gErr >= 0) || !(tErr >= 0)) {
    return { passed: false, status: 'unmeasured', reason: 'Missing visual parity metrics' };
  }
  if (omittedFeatures.length > 0) {
    return { passed: false, status: 'fail', omittedFeatures, reason: `Omitted required features: ${omittedFeatures.join(', ')}` };
  }
  const absDelta = gErr - tErr;
  const relDelta = tErr > 1e-6 ? absDelta / tErr : absDelta;
  const nonInferior = absDelta <= maxAbsoluteFlipDelta || relDelta <= maxRelativeRegression;
  return {
    passed: nonInferior,
    status: nonInferior ? 'pass' : 'fail',
    gelatinFlip: Number(gErr.toFixed(5)),
    threeFlip: Number(tErr.toFixed(5)),
    absDelta: Number(absDelta.toFixed(5)),
    relDelta: Number(relDelta.toFixed(4)),
    reason: nonInferior
      ? `Non-inferiority pass (Gelatin ${gErr.toFixed(4)} vs Three ${tErr.toFixed(4)}, Δ=${absDelta >= 0 ? '+' : ''}${absDelta.toFixed(4)})`
      : `Visual regression exceeds R5 non-inferiority margin (Gelatin ${gErr.toFixed(4)} vs Three ${tErr.toFixed(4)})`,
  };
}

/**
 * Objective multi-view comparison for Core `S-xx` hero scenes enforcing minimum meaningful effect sizes
 * (v4.0 §3.3: >= 5% relative FLIP reduction or >= 0.25 JOD gain; ties do not fail when V5 passes).
 */
export function compareObjectiveVisual(
  gelatinViews,
  threeViews,
  { minRelFlipGain = 0.05, minJodGain = 0.25 } = {},
) {
  const n = Math.min(gelatinViews.length, threeViews.length);
  if (!n) return { winner: 'unmeasured', significant: false, reason: 'No viewpoints compared' };

  const gFlips = gelatinViews.slice(0, n).map((v) => v.flipLike?.mean ?? v.flipMean);
  const tFlips = threeViews.slice(0, n).map((v) => v.flipLike?.mean ?? v.flipMean);
  const gMean = summarize(gFlips).mean;
  const tMean = summarize(tFlips).mean;
  const relGain = tMean > 1e-6 ? (tMean - gMean) / tMean : 0;

  const hasJod = gelatinViews.every((v) => typeof v.jod === 'number') && threeViews.every((v) => typeof v.jod === 'number');
  const jodGain = hasJod ? summarize(gelatinViews.map((v) => v.jod)).mean - summarize(threeViews.map((v) => v.jod)).mean : null;

  let winner = 'tie';
  let significant = false;
  if (relGain >= minRelFlipGain || (jodGain != null && jodGain >= minJodGain)) {
    winner = 'gelatin'; significant = true;
  } else if (relGain <= -minRelFlipGain || (jodGain != null && jodGain <= -minJodGain)) {
    winner = 'three'; significant = true;
  }

  return {
    viewpoints: n,
    winner,
    significant,
    meanGelatinFlip: Number(gMean.toFixed(5)),
    meanThreeFlip: Number(tMean.toFixed(5)),
    relativeFlipImprovement: Number(relGain.toFixed(4)),
    jodGain: jodGain != null ? Number(jodGain.toFixed(3)) : null,
    reason: winner === 'gelatin'
      ? `Gelatin wins by ${(relGain * 100).toFixed(1)}% lower FLIP error`
      : winner === 'three'
        ? `Three.js wins by ${(-relGain * 100).toFixed(1)}% lower FLIP error`
        : `Objective tie within ${(minRelFlipGain * 100).toFixed(0)}% effect-size band`,
  };
}

// CLI probe (zero side effects when imported as a module)
const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
if (isMain) {
  const tools = await detectExternalVisualTools();
  console.log('Phase 0B Objective Visual Metrics Runner (pure-JS + optional external CLIs)');
  console.log('External CLI tools on PATH:', JSON.stringify(tools));
}
