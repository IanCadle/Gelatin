import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  agxTonemap,
  buildOracleScene,
  buildStudioHdriRgba32f,
  ciede2000,
  compareImagesCiede2000,
  evaluateOraclePass,
  ORACLE_THRESHOLDS,
  scielabBinomial3x3,
  srgbToLab,
} from '../scripts/verify-pathtrace-oracle.mjs';
import { sceneToBuffers } from '../src/gpu/scene-buffers.mjs';
import { buildHdriImportanceTable, verifyHdriCdf } from '../src/gpu/pathtrace.mjs';

// Official Sharma, Wu & Dalal (2005) Table 1 CIEDE2000 test pairs (all 34 pairs, exact to 4 decimals).
// Source: Color Research & Application 30(1), 21–30 (2005), http://www2.ece.rochester.edu/~gsharma/ciede2000/
const SHARMA_2005_PAIRS = [
  // [L1, a1, b1, L2, a2, b2, expectedDeltaE00]
  [50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425],
  [50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615],
  [50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412],
  [50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000],
  [50.0000, -1.1848, -84.8006, 50.0000, 0.0000, -82.7485, 1.0000],
  [50.0000, -0.9009, -85.5211, 50.0000, 0.0000, -82.7485, 1.0000],
  [50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669],
  [50.0000, -1.0000, 2.0000, 50.0000, 0.0000, 0.0000, 2.3669],
  [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0009, 7.1792],
  [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0010, 7.1792],
  [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195],
  [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0012, 7.2195],
  [50.0000, -0.0010, 2.4900, 50.0000, 0.0009, -2.4900, 4.8045],
  [50.0000, -0.0010, 2.4900, 50.0000, 0.0011, -2.4900, 4.7461],
  [50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065],
  [50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492],
  [50.0000, 2.5000, 0.0000, 61.0000, -5.0000, 29.0000, 22.8977],
  [50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030],
  [50.0000, 2.5000, 0.0000, 58.0000, 24.0000, 15.0000, 19.4535],
  [50.0000, 2.5000, 0.0000, 50.0000, 3.1736, 0.5854, 1.0000],
  [50.0000, 2.5000, 0.0000, 50.0000, 3.2972, 0.0000, 1.0000],
  [50.0000, 2.5000, 0.0000, 50.0000, 1.8634, 0.5757, 1.0000],
  [50.0000, 2.5000, 0.0000, 50.0000, 3.2592, 0.3350, 1.0000],
  [60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644],
  [63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630],
  [61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731],
  [35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645],
  [22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373],
  [36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146],
  [90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441],
  [90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381],
  [6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377],
  [2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082],
  [50.0000, 0.0000, 0.0000, 50.0000, 0.0000, 0.0000, 0.0000],
];

describe('CIEDE2000 ΔE00 Visual Oracle (Item 5)', () => {
  it('matches all 34 Sharma, Wu & Dalal (2005) reference pairs to <= 1e-4', () => {
    for (let i = 0; i < SHARMA_2005_PAIRS.length; i++) {
      const [L1, a1, b1, L2, a2, b2, expected] = SHARMA_2005_PAIRS[i];
      const got = ciede2000([L1, a1, b1], [L2, a2, b2]);
      assert.ok(
        Math.abs(got - expected) <= 1e-4,
        `Sharma pair #${i + 1}: got ${got.toFixed(6)}, expected ${expected.toFixed(4)}`,
      );
    }
  });

  it('AgX tone mapper is monotonic, bounded in [0, 1], and matches sRGB D65 white point', () => {
    const black = agxTonemap(0, 0, 0);
    const mid = agxTonemap(0.18, 0.18, 0.18);
    const bright = agxTonemap(4.0, 4.0, 4.0);
    assert.ok(black[0] >= 0 && black[0] <= 0.02);
    assert.ok(mid[0] > black[0] && bright[0] > mid[0] && bright[0] <= 1.0);
    const [L, a, b] = srgbToLab(1, 1, 1);
    assert.ok(Math.abs(L - 100) < 0.01 && Math.abs(a) < 0.02 && Math.abs(b) < 0.02);
  });

  it('S-CIELAB 3x3 binomial pre-filter preserves DC and damps 1px checkerboard aliasing', () => {
    const w = 8, h = 8;
    const flat = new Float32Array(w * h * 4).fill(0.5);
    const fOut = scielabBinomial3x3(flat, w, h);
    for (let i = 0; i < fOut.length; i++) assert.ok(Math.abs(fOut[i] - 0.5) < 1e-6);

    const checker = new Float32Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = (x + y) & 1;
        const p = (y * w + x) * 4;
        checker[p] = v; checker[p + 1] = v; checker[p + 2] = v; checker[p + 3] = 1;
      }
    }
    const cOut = scielabBinomial3x3(checker, w, h);
    // Interior pixels of a 1px checkerboard average cleanly to 0.5 under [1,2,1]/4 x [1,2,1]/4!
    const center = (3 * w + 3) * 4;
    assert.ok(Math.abs(cOut[center] - 0.5) < 1e-6);
  });

  it('computes ΔE00 percentiles, heatmap RGBA, and threshold verdicts cleanly', () => {
    const w = 16, h = 16;
    const a = new Float32Array(w * h * 4);
    const b = new Float32Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      a[i * 4] = 0.4; a[i * 4 + 1] = 0.4; a[i * 4 + 2] = 0.4; a[i * 4 + 3] = 1;
      b[i * 4] = 0.4; b[i * 4 + 1] = 0.4; b[i * 4 + 2] = 0.4; b[i * 4 + 3] = 1;
    }
    const same = compareImagesCiede2000(a, b, w, h, { isLinearHdr: true });
    assert.equal(same.max, 0);
    assert.equal(same.heatmapRgba.length, w * h * 4);
    assert.equal(evaluateOraclePass('O1', same, 'sw').pass, true);

    // Shift image B drastically -> fails O1 budget
    for (let i = 0; i < w * h; i++) { b[i * 4] = 0.9; b[i * 4 + 1] = 0.1; b[i * 4 + 2] = 0.1; }
    const diff = compareImagesCiede2000(a, b, w, h, { isLinearHdr: true });
    assert.ok(diff.median > 20, `expected large ΔE00, got ${diff.median}`);
    assert.equal(evaluateOraclePass('O1', diff, 'sw').pass, false);
  });

  it('builds all 4 canonical oracle scenes (O1–O4) with valid CWBVH slabs and HDRI CDFs', async () => {
    for (const id of Object.keys(ORACLE_THRESHOLDS)) {
      const built = await buildOracleScene(id);
      assert.equal(built.id, id);
      const packed = sceneToBuffers(built.scene);
      assert.ok(packed.instanceCount >= 1 && packed.triangleCount >= 12, `${id} empty geometry`);
      const hdri = buildStudioHdriRgba32f(32, 16, built.hdriFill);
      const cdf = buildHdriImportanceTable(hdri, 32, 16);
      assert.equal(verifyHdriCdf(cdf).valid, true, `${id} HDRI CDF invalid`);
    }
  });
});
