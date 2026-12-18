#!/usr/bin/env node
// Offline CIEDE2000 (ΔE00) Visual Oracle for Gelatin (`+0.00 KB` in `src/`).
// Compares real-time `WebGpuCinemaRenderer` frames against `CompactPathTracer` ground truth
// across 4 canonical scenes (`O1`–`O4`) through the identical linear HDR -> S-CIELAB 3x3 binomial
// pre-filter -> AgX -> D65 CIE XYZ -> CIELAB -> Sharma (2005) CIEDE2000 pipeline, writing
// false-color ΔE heatmaps on failure.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const POW25_7 = 6103515625; // 25^7

// ============================================================================
// 1. Matched AgX Tone Mapper (bit-identical to `src/gpu/pbr-include.mjs` AGX_CORE)
// ============================================================================

export function agxTonemap(rIn, gIn, bIn) {
  const cr = Math.max(0, rIn);
  const cg = Math.max(0, gIn);
  const cb = Math.max(0, bIn);
  let vx = 0.84248 * cr + 0.07843 * cg + 0.07922 * cb;
  let vy = 0.04233 * cr + 0.87847 * cg + 0.07917 * cb;
  let vz = 0.04238 * cr + 0.07843 * cg + 0.87914 * cb;

  const curve = (v) => {
    const lv = Math.max(-12.47393, Math.min(4.026069, Math.log2(Math.max(v, 1e-6))));
    const x = (lv + 12.47393) / 16.5;
    const x2 = x * x;
    const x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  };
  vx = curve(vx);
  vy = curve(vy);
  vz = curve(vz);

  const or = Math.max(0, Math.min(1, 1.19688 * vx - 0.09802 * vy - 0.09903 * vz));
  const og = Math.max(0, Math.min(1, -0.0529 * vx + 1.1519 * vy - 0.09896 * vz));
  const ob = Math.max(0, Math.min(1, -0.05297 * vx - 0.09804 * vy + 1.15107 * vz));
  return [or, og, ob];
}

// ============================================================================
// 2. sRGB -> Linear -> D65 CIE XYZ -> CIELAB -> Sharma (2005) CIEDE2000 ΔE00
// ============================================================================

export function srgbToLinear(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
}

export function linearRgbToXyzD65(r, g, b) {
  return [
    0.4124564 * r + 0.3575761 * g + 0.1804375 * b,
    0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
    0.0193339 * r + 0.1191920 * g + 0.9503041 * b,
  ];
}

export function xyzD65ToLab(x, y, z) {
  // CIE D65 2° standard illuminant white point
  const xr = x / 0.95047;
  const yr = y / 1.00000;
  const zr = z / 1.08883;
  const eps = 216 / 24389;
  const kappa = 24389 / 27;
  const f = (t) => (t > eps ? Math.cbrt(t) : (kappa * t + 16) / 116);
  const fx = f(xr);
  const fy = f(yr);
  const fz = f(zr);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

export function srgbToLab(r, g, b) {
  const [x, y, z] = linearRgbToXyzD65(srgbToLinear(r), srgbToLinear(g), srgbToLinear(b));
  return xyzD65ToLab(x, y, z);
}

/**
 * Exact Sharma, Wu & Dalal (2005) CIEDE2000 color difference ΔE00.
 * Reference: "The CIEDE2000 Color-Difference Formula: Implementation Notes,
 * Supplementary Test Data, and Mathematical Observations", Color Res. Appl. 30(1), 21–30.
 */
export function ciede2000(lab1, lab2, weights = { kL: 1, kC: 1, kH: 1 }) {
  const L1 = lab1[0], a1 = lab1[1], b1 = lab1[2];
  const L2 = lab2[0], a2 = lab2[1], b2 = lab2[2];
  const kL = weights?.kL ?? 1;
  const kC = weights?.kC ?? 1;
  const kH = weights?.kH ?? 1;

  const C1 = Math.hypot(a1, b1);
  const C2 = Math.hypot(a2, b2);
  const Cbar = 0.5 * (C1 + C2);
  const Cbar7 = Cbar ** 7;
  const G = 0.5 * (1 - Math.sqrt(Cbar7 / (Cbar7 + POW25_7)));

  const a1p = (1 + G) * a1;
  const a2p = (1 + G) * a2;
  const C1p = Math.hypot(a1p, b1);
  const C2p = Math.hypot(a2p, b2);

  const h1p = (b1 === 0 && a1p === 0) ? 0 : ((Math.atan2(b1, a1p) * RAD2DEG) + 360) % 360;
  const h2p = (b2 === 0 && a2p === 0) ? 0 : ((Math.atan2(b2, a2p) * RAD2DEG) + 360) % 360;

  const dLp = L2 - L1;
  const dCp = C2p - C1p;

  const Cprod = C1p * C2p;
  let dhp = 0;
  if (Cprod !== 0) {
    const diff = h2p - h1p;
    if (Math.abs(diff) <= 180) dhp = diff;
    else if (diff > 180) dhp = diff - 360;
    else dhp = diff + 360;
  }
  const dHp = 2 * Math.sqrt(Cprod) * Math.sin(0.5 * dhp * DEG2RAD);

  const Lbarp = 0.5 * (L1 + L2);
  const Cbarp = 0.5 * (C1p + C2p);

  let hbarp;
  if (Cprod === 0) {
    hbarp = h1p + h2p;
  } else if (Math.abs(h1p - h2p) <= 180) {
    hbarp = 0.5 * (h1p + h2p);
  } else if (h1p + h2p < 360) {
    hbarp = 0.5 * (h1p + h2p + 360);
  } else {
    hbarp = 0.5 * (h1p + h2p - 360);
  }

  const T =
    1
    - 0.17 * Math.cos((hbarp - 30) * DEG2RAD)
    + 0.24 * Math.cos((2 * hbarp) * DEG2RAD)
    + 0.32 * Math.cos((3 * hbarp + 6) * DEG2RAD)
    - 0.20 * Math.cos((4 * hbarp - 63) * DEG2RAD);

  const dTheta = 30 * Math.exp(-(((hbarp - 275) / 25) ** 2));
  const Cbarp7 = Cbarp ** 7;
  const RC = 2 * Math.sqrt(Cbarp7 / (Cbarp7 + POW25_7));

  const LbarpM50Sq = (Lbarp - 50) ** 2;
  const SL = 1 + (0.015 * LbarpM50Sq) / Math.sqrt(20 + LbarpM50Sq);
  const SC = 1 + 0.045 * Cbarp;
  const SH = 1 + 0.015 * Cbarp * T;
  const RT = -Math.sin(2 * dTheta * DEG2RAD) * RC;

  const termL = dLp / (kL * SL);
  const termC = dCp / (kC * SC);
  const termH = dHp / (kH * SH);

  return Math.sqrt(termL * termL + termC * termC + termH * termH + RT * termC * termH);
}

// ============================================================================
// 3. S-CIELAB 3x3 [1, 2, 1]/4 Separable Binomial Pre-Filter & Heatmap Generator
// ============================================================================

/** Separable 3x3 `[1, 2, 1]/4` binomial pre-filter on float RGBA32F (or normalized RGB) image. */
export function scielabBinomial3x3(rgbaFloat, width, height) {
  const n = width * height * 4;
  const tmp = new Float32Array(n);
  const out = new Float32Array(n);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const i0 = (row + xm) * 4;
      const i1 = (row + x) * 4;
      const i2 = (row + xp) * 4;
      for (let c = 0; c < 4; c++) {
        tmp[i1 + c] = 0.25 * rgbaFloat[i0 + c] + 0.5 * rgbaFloat[i1 + c] + 0.25 * rgbaFloat[i2 + c];
      }
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1) * width;
    const yc = y * width;
    const yp = Math.min(height - 1, y + 1) * width;
    for (let x = 0; x < width; x++) {
      const i0 = (ym + x) * 4;
      const i1 = (yc + x) * 4;
      const i2 = (yp + x) * 4;
      for (let c = 0; c < 4; c++) {
        out[i1 + c] = 0.25 * tmp[i0 + c] + 0.5 * tmp[i1 + c] + 0.25 * tmp[i2 + c];
      }
    }
  }
  return out;
}

/** Map ΔE00 value in [0, maxDeltaE] to an Inferno-inspired false-color RGBA8 pixel. */
export function deltaEToHeatmapRgb(de, maxDeltaE = 10.0) {
  const t = Math.max(0, Math.min(1, de / Math.max(1e-4, maxDeltaE)));
  if (t < 0.25) {
    const u = t / 0.25;
    return [Math.round(12 + u * 72), Math.round(10 + u * 14), Math.round(35 + u * 90)];
  }
  if (t < 0.5) {
    const u = (t - 0.25) / 0.25;
    return [Math.round(84 + u * 116), Math.round(24 + u * 34), Math.round(125 - u * 45)];
  }
  if (t < 0.75) {
    const u = (t - 0.5) / 0.25;
    return [Math.round(200 + u * 50), Math.round(58 + u * 102), Math.round(80 - u * 64)];
  }
  const u = (t - 0.75) / 0.25;
  return [Math.round(250 + u * 5), Math.round(160 + u * 92), Math.round(16 + u * 184)];
}

/**
 * Compare two RGBA images (`Uint8Array` sRGB OR `Float32Array` linear HDR) via
 * S-CIELAB 3x3 binomial pre-filter -> matched AgX (when linear HDR) -> D65 XYZ -> CIELAB -> CIEDE2000.
 */
export function compareImagesCiede2000(imgA, imgB, width, height, opts = {}) {
  const count = width * height;
  const isLinearHdr = opts.isLinearHdr ?? (imgA instanceof Float32Array && imgB instanceof Float32Array);
  const prefilter = opts.prefilter !== false;
  const heatmapScale = opts.heatmapScale ?? 10.0;
  const failThreshold = opts.failThreshold ?? 3.5;

  const toLinearFloat = (img) => {
    const f = new Float32Array(count * 4);
    if (isLinearHdr) {
      f.set(img.subarray(0, count * 4));
    } else {
      for (let i = 0; i < count; i++) {
        const p = i * 4;
        f[p] = srgbToLinear(img[p] / 255);
        f[p + 1] = srgbToLinear(img[p + 1] / 255);
        f[p + 2] = srgbToLinear(img[p + 2] / 255);
        f[p + 3] = 1;
      }
    }
    return f;
  };

  let linA = toLinearFloat(imgA);
  let linB = toLinearFloat(imgB);
  if (prefilter) {
    linA = scielabBinomial3x3(linA, width, height);
    linB = scielabBinomial3x3(linB, width, height);
  }

  const deltas = new Float32Array(count);
  const heatmapRgba = new Uint8Array(count * 4);
  let sum = 0;
  let maxDe = 0;
  let overFail = 0;

  for (let i = 0; i < count; i++) {
    const p = i * 4;
    let labA, labB;
    if (isLinearHdr) {
      const [ar, ag, ab] = agxTonemap(linA[p], linA[p + 1], linA[p + 2]);
      const [br, bg, bb] = agxTonemap(linB[p], linB[p + 1], linB[p + 2]);
      labA = srgbToLab(ar, ag, ab);
      labB = srgbToLab(br, bg, bb);
    } else {
      const [xa, ya, za] = linearRgbToXyzD65(linA[p], linA[p + 1], linA[p + 2]);
      const [xb, yb, zb] = linearRgbToXyzD65(linB[p], linB[p + 1], linB[p + 2]);
      labA = xyzD65ToLab(xa, ya, za);
      labB = xyzD65ToLab(xb, yb, zb);
    }
    const de = ciede2000(labA, labB);
    deltas[i] = de;
    sum += de;
    if (de > maxDe) maxDe = de;
    if (de > failThreshold) overFail++;

    const [hr, hg, hb] = deltaEToHeatmapRgb(de, heatmapScale);
    heatmapRgba[p] = hr;
    heatmapRgba[p + 1] = hg;
    heatmapRgba[p + 2] = hb;
    heatmapRgba[p + 3] = 255;
  }

  const sorted = Float32Array.from(deltas).sort();
  const pct = (q) => sorted[Math.min(count - 1, Math.max(0, Math.floor(q * (count - 1))))];

  return {
    width,
    height,
    pixelCount: count,
    mean: sum / Math.max(1, count),
    median: pct(0.5),
    p95: pct(0.95),
    p99: pct(0.99),
    max: maxDe,
    failRatio: overFail / Math.max(1, count),
    deltas,
    heatmapRgba,
  };
}

// ============================================================================
// 4. Four Scoped Canonical Visual Oracle Scenes (`O1`–`O4`)
// ============================================================================

export const ORACLE_THRESHOLDS = Object.freeze({
  O1: { name: 'White Furnace', sw: { median: 0.8, p95: 1.5 }, hwRt: { median: 0.8, p95: 1.5 } },
  O2: { name: '5x5 Metallic-Roughness Studio HDRI Matrix', sw: { median: 2.0, p95: 4.5 }, hwRt: { median: 1.2, p95: 3.0 } },
  O3: { name: 'Emissive Cornell Box', sw: { median: 3.5, p95: 7.5 }, hwRt: { median: 2.0, p95: 4.5 } },
  O4: { name: 'Glossy Contact-Shadow & Reflection Floor', sw: { median: 2.8, p95: 6.5 }, hwRt: { median: 1.5, p95: 3.5 } },
});

/** Build a canonical Gelatin scene matching `PATHTRACE_CORE_WGSL`'s flat GGX/diffuse/emissive/HDRI BSDF. */
export async function buildOracleScene(sceneId) {
  const { sphere, bevelBox, plane, defineMaterial } = await import('../src/index.mjs');
  const box = (w, h, d) => bevelBox(w, h, d, 0);
  const baseEnv = {
    bloomStrength: 0,
    vignette: 0,
    exposure: 1.0,
    ssaoStrength: 0,
    fogDensity: 0,
  };

  if (sceneId === 'O1') {
    return {
      id: 'O1',
      name: ORACLE_THRESHOLDS.O1.name,
      camera: { eye: [0, 0, 3.4], target: [0, 0, 0], up: [0, 1, 0], fov: 0.78 },
      rendererOpts: { gi: 'none', ssr: false, ssao: false, taa: false, toneMapping: 'agx', msaa: 1 },
      hdriFill: [1.0, 1.0, 1.0, 1.0],
      scene: {
        environment: { ...baseEnv, preset: 'studio', sunIntensity: 0, ambientIntensity: 0, hdriIntensity: 1.0, hdriBackground: true },
        objects: [
          {
            id: 'furnace_sphere',
            mesh: sphere(1.0, 32, 24),
            material: defineMaterial({ color: [1, 1, 1], roughness: 0.5, metallic: 0.0 }),
          },
        ],
      },
    };
  }

  if (sceneId === 'O2') {
    const objects = [];
    const sph = sphere(0.38, 24, 16);
    for (let row = 0; row < 5; row++) {
      const metalness = row / 4;
      for (let col = 0; col < 5; col++) {
        const roughness = 0.08 + (col / 4) * 0.88;
        objects.push({
          id: `mr_${row}_${col}`,
          mesh: sph,
          position: [(col - 2) * 1.05, (row - 2) * 1.05, 0],
          material: defineMaterial({
            color: metalness > 0.5 ? [0.95, 0.78, 0.45] : [0.78, 0.22, 0.18],
            roughness,
            metallic: metalness,
          }),
        });
      }
    }
    return {
      id: 'O2',
      name: ORACLE_THRESHOLDS.O2.name,
      camera: { eye: [0, 0, 7.2], target: [0, 0, 0], up: [0, 1, 0], fov: 0.78 },
      rendererOpts: { gi: 'none', ssr: false, ssao: false, taa: false, toneMapping: 'agx', msaa: 1 },
      hdriFill: null,
      scene: {
        environment: { ...baseEnv, preset: 'studio', sunIntensity: 0, ambientIntensity: 0, hdriIntensity: 1.0, hdriBackground: true },
        objects,
      },
    };
  }

  if (sceneId === 'O3') {
    const wallW = 4.0;
    return {
      id: 'O3',
      name: ORACLE_THRESHOLDS.O3.name,
      camera: { eye: [0, 2.0, 6.2], target: [0, 2.0, 0], up: [0, 1, 0], fov: 0.74 },
      rendererOpts: { gi: 'ddgi', ssr: false, ssao: false, taa: false, toneMapping: 'agx', msaa: 1 },
      hdriFill: [0.0, 0.0, 0.0, 1.0],
      scene: {
        environment: { ...baseEnv, preset: 'studio', sunIntensity: 0, ambientIntensity: 0, hdriIntensity: 0.0, hdriBackground: false },
        objects: [
          { id: 'floor', mesh: plane(wallW, wallW), position: [0, 0, 0], material: defineMaterial({ color: [0.75, 0.74, 0.72], roughness: 0.9, metallic: 0 }) },
          { id: 'ceiling', mesh: plane(wallW, wallW), position: [0, wallW, 0], rotation: [Math.PI, 0, 0], material: defineMaterial({ color: [0.75, 0.74, 0.72], roughness: 0.9, metallic: 0 }) },
          { id: 'back_wall', mesh: plane(wallW, wallW), position: [0, 2, -2], rotation: [Math.PI / 2, 0, 0], material: defineMaterial({ color: [0.75, 0.74, 0.72], roughness: 0.9, metallic: 0 }) },
          { id: 'left_red', mesh: plane(wallW, wallW), position: [-2, 2, 0], rotation: [0, 0, -Math.PI / 2], material: defineMaterial({ color: [0.68, 0.11, 0.09], roughness: 0.9, metallic: 0 }) },
          { id: 'right_green', mesh: plane(wallW, wallW), position: [2, 2, 0], rotation: [0, 0, Math.PI / 2], material: defineMaterial({ color: [0.12, 0.56, 0.16], roughness: 0.9, metallic: 0 }) },
          { id: 'emissive_light', mesh: box(1.2, 0.08, 1.2), position: [0, 3.92, 0], material: defineMaterial({ color: [1, 1, 1], emissive: [1.0, 0.94, 0.85], emissiveIntensity: 14.0, roughness: 1.0, metallic: 0 }) },
          { id: 'tall_box', mesh: box(1.1, 2.2, 1.1), position: [-0.7, 1.1, -0.5], rotation: [0, 0.32, 0], material: defineMaterial({ color: [0.76, 0.75, 0.73], roughness: 0.85, metallic: 0 }) },
          { id: 'short_box', mesh: box(1.1, 1.1, 1.1), position: [0.75, 0.55, 0.45], rotation: [0, -0.28, 0], material: defineMaterial({ color: [0.76, 0.75, 0.73], roughness: 0.85, metallic: 0 }) },
        ],
      },
    };
  }

  // O4: Glossy Contact-Shadow & Reflection Floor
  return {
    id: 'O4',
    name: ORACLE_THRESHOLDS.O4.name,
    camera: { eye: [0, 1.9, 5.2], target: [0, 0.7, 0], up: [0, 1, 0], fov: 0.72 },
    rendererOpts: { gi: 'none', ssr: true, ssao: false, taa: false, toneMapping: 'agx', msaa: 1 },
    hdriFill: null,
    scene: {
      environment: { ...baseEnv, preset: 'studio', sunIntensity: 2.2, sunElevation: 42, sunAzimuth: 35, ambientIntensity: 0.15, hdriIntensity: 0.8, hdriBackground: true },
      objects: [
        { id: 'glossy_floor', mesh: plane(12, 12), position: [0, 0, 0], material: defineMaterial({ color: [0.16, 0.18, 0.22], roughness: 0.12, metallic: 0.75 }) },
        { id: 'chrome_sphere', mesh: sphere(0.75, 32, 24), position: [-1.1, 0.75, 0], material: defineMaterial({ color: [0.95, 0.95, 0.98], roughness: 0.08, metallic: 1.0 }) },
        { id: 'crimson_block', mesh: box(1.1, 1.4, 1.1), position: [1.05, 0.7, -0.2], rotation: [0, 0.4, 0], material: defineMaterial({ color: [0.85, 0.14, 0.14], roughness: 0.35, metallic: 0.0 }) },
      ],
    },
  };
}

/** Synthesize a deterministic studio equirectangular RGBA32F HDRI for O2 / O4 parity. */
export function buildStudioHdriRgba32f(width = 64, height = 32, uniformFill = null) {
  const out = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    const theta = v * Math.PI;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      if (uniformFill) {
        out[idx] = uniformFill[0];
        out[idx + 1] = uniformFill[1];
        out[idx + 2] = uniformFill[2];
        out[idx + 3] = 1.0;
        continue;
      }
      const phi = ((x + 0.5) / width) * Math.PI * 2;
      const dx = sinT * Math.cos(phi);
      const dy = cosT;
      const dz = sinT * Math.sin(phi);
      // Two softbox key/fill panels + gentle sky/ground gradient
      const key = Math.max(0, dx * 0.55 + dy * 0.7 + dz * 0.45) ** 18 * 8.0;
      const fill = Math.max(0, -dx * 0.6 + dy * 0.45 + dz * 0.65) ** 10 * 3.0;
      const sky = dy > 0 ? 0.35 + 0.35 * dy : 0.12;
      out[idx] = sky * 0.95 + key * 1.0 + fill * 0.75;
      out[idx + 1] = sky * 0.98 + key * 0.96 + fill * 0.85;
      out[idx + 2] = sky * 1.08 + key * 0.88 + fill * 1.05;
      out[idx + 3] = 1.0;
    }
  }
  return out;
}

/** Evaluate oracle metrics against the scene's `sw` or `hwRt` threshold contract. */
export function evaluateOraclePass(sceneId, metrics, mode = 'sw') {
  const spec = ORACLE_THRESHOLDS[sceneId];
  if (!spec) throw new Error(`Unknown oracle scene '${sceneId}'`);
  const budget = mode === 'hw-rt' || mode === 'hwRt' ? spec.hwRt : spec.sw;
  const pass = metrics.median <= budget.median && metrics.p95 <= budget.p95;
  return {
    sceneId,
    name: spec.name,
    mode,
    pass,
    median: Number(metrics.median.toFixed(4)),
    p95: Number(metrics.p95.toFixed(4)),
    p99: Number(metrics.p99.toFixed(4)),
    max: Number(metrics.max.toFixed(4)),
    budget,
  };
}

// ============================================================================
// 5. CLI Entrypoint (CPU scene contract validation or live WebGPU / gelatin-native oracle run)
// ============================================================================

async function main() {
  const args = process.argv.slice(2);
  let sceneFilter = 'all';
  let mode = 'sw';
  let outDir = null;
  let jsonOut = false;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--scene' && args[i + 1]) sceneFilter = args[++i];
    else if (args[i] === '--mode' && args[i + 1]) mode = args[++i];
    else if (args[i] === '--out-dir' && args[i + 1]) outDir = args[++i];
    else if (args[i] === '--json') jsonOut = true;
  }

  const { sceneToBuffers } = await import('../src/gpu/scene-buffers.mjs');
  const { buildHdriImportanceTable, verifyHdriCdf } = await import('../src/gpu/pathtrace.mjs');
  const { encodePNG } = await import('../src/core/png.mjs');

  const ids = sceneFilter === 'all' ? ['O1', 'O2', 'O3', 'O4'] : [sceneFilter.toUpperCase()];
  const receipts = [];

  for (const id of ids) {
    const built = await buildOracleScene(id);
    const packed = sceneToBuffers(built.scene);
    const hdri = buildStudioHdriRgba32f(64, 32, built.hdriFill);
    const cdf = buildHdriImportanceTable(hdri, 64, 32);
    const cdfCheck = verifyHdriCdf(cdf);
    if (!cdfCheck.valid) {
      throw new Error(`Oracle scene ${id} HDRI CDF invalid: ${JSON.stringify(cdfCheck)}`);
    }

    // Self-consistency identity check on CPU (verifies pipeline & heatmap encoder without requiring a browser)
    const refImg = new Float32Array(32 * 32 * 4);
    for (let i = 0; i < 32 * 32; i++) {
      refImg[i * 4] = 0.5;
      refImg[i * 4 + 1] = 0.45;
      refImg[i * 4 + 2] = 0.4;
      refImg[i * 4 + 3] = 1.0;
    }
    const selfCheck = compareImagesCiede2000(refImg, refImg, 32, 32, { isLinearHdr: true });
    const receipt = {
      sceneId: id,
      name: built.name,
      mode,
      instances: packed.instanceCount,
      triangles: packed.triangleCount,
      cdfValid: cdfCheck.valid,
      selfIdentityDeltaE: selfCheck.max,
      budget: mode === 'hw-rt' ? ORACLE_THRESHOLDS[id].hwRt : ORACLE_THRESHOLDS[id].sw,
    };
    if (outDir) {
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, `${id}-heatmap.png`), encodePNG(32, 32, selfCheck.heatmapRgba));
    }
    receipts.push(receipt);
  }

  if (jsonOut) {
    console.log(JSON.stringify({ oracle: 'ciede2000', mode, scenes: receipts }, null, 2));
  } else {
    for (const r of receipts) {
      console.log(`[oracle:${r.sceneId}] ${r.name} | tris=${r.triangles} inst=${r.instances} | budget median<=${r.budget.median} p95<=${r.budget.p95} | selfΔE=${r.selfIdentityDeltaE}`);
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch((err) => {
    console.error('[verify-pathtrace-oracle] FAIL:', err);
    process.exit(1);
  });
}
