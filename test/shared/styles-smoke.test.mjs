// Pure-Node verification suite for Phase 0B-Stills:
//   - All 7 Core Flagship Hero Style Scenes (S-01..S-05, S-09, S-10) & matched Gelatin/Three.js r187 builders
//   - V1 Reference Fidelity (FLIP-like, OKLab/CIELAB ΔE, PSNR, SSIM, HDR, 2-seed Cycles convergence)
//   - V2 Temporal Stability (warped reference-relative error, disocclusion mask, P-27 textured ghosting)
//   - V3 Aliasing (16x16 stratified Blackman-Harris SSAA & edge aliasing error)
//   - V6 Iso-Quality Pareto Front & >= 2.5x dominance evaluator
//   - Policy R5 Visual Parity / Non-Inferiority (P-xx) & Objective Effect Size (S-xx)
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  CORE_STYLE_IDS,
  QUALITY_PRESETS,
  STYLE_SCENES,
  getStyleScene,
  buildGelatinStyleScene,
  buildThreeStyleScene,
  createReferenceManifest,
} from '../../bench/styles/index.mjs';
import {
  computeV1Metrics,
  checkCyclesConvergence,
  detectExternalVisualTools,
  computeV2TemporalMetrics,
  measureTexturedGhosting,
  generateStratified16x16Offsets,
  blackmanHarrisWeight,
  resolveStratifiedSSAA,
  computeV3AliasingMetrics,
  computeParetoFront,
  evaluateParetoDominance,
  evaluateVisualParity,
  compareObjectiveVisual,
  linearRgbToOklab,
  linearRgbToCielab,
  applyToneMap,
} from '../../bench/visual-metrics.mjs';

function makeSolidImage(w, h, r, g, b) {
  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = r; data[i * 4 + 1] = g; data[i * 4 + 2] = b; data[i * 4 + 3] = 255;
  }
  return { width: w, height: h, data };
}

function makePatternImage(w, h, fn) {
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b] = fn(x, y);
      const o = (y * w + x) * 4;
      data[o] = Math.max(0, Math.min(255, Math.round(r)));
      data[o + 1] = Math.max(0, Math.min(255, Math.round(g)));
      data[o + 2] = Math.max(0, Math.min(255, Math.round(b)));
      data[o + 3] = 255;
    }
  }
  return { width: w, height: h, data };
}

// ============================================================================
// 1. 7 Core Flagship Style Scene Definitions & Matched Engine Builders
// ============================================================================
test('Core 7 style scenes: metadata, tone mappers, locked exposure, viewpoints, and manifest', () => {
  assert.deepEqual(CORE_STYLE_IDS, ['S-01', 'S-02', 'S-03', 'S-04', 'S-05', 'S-09', 'S-10']);

  for (const id of CORE_STYLE_IDS) {
    const spec = getStyleScene(id);
    assert.equal(spec.gateTier, 'core');
    assert.equal(spec.autoExposure, false, `${id} must lock autoExposure off`);
    assert.ok(spec.exposure > 0, `${id} must have locked positive exposure`);
    assert.ok(['agx', 'pbr-neutral', 'none'].includes(spec.toneMapping), `${id} invalid toneMapping ${spec.toneMapping}`);
    assert.deepEqual(spec.resolutions.primary, { width: 1920, height: 1080 });
    assert.deepEqual(spec.resolutions.secondary, { width: 1280, height: 720 });
    const vps = Object.keys(spec.viewpoints);
    assert.ok(vps.length >= 3, `${id} needs >= 3 dev Cycles viewpoints, got ${vps.length}`);
    const m0 = spec.motionPath(0, 60);
    const m30 = spec.motionPath(30, 60);
    assert.equal(m0.eye.length, 3);
    assert.equal(m30.eye.length, 3);
  }

  // Per-style tone mapper discipline: NPR/flat styles must NOT force AgX
  assert.equal(STYLE_SCENES['S-04'].toneMapping, 'pbr-neutral');
  assert.equal(STYLE_SCENES['S-05'].toneMapping, 'pbr-neutral');
  assert.equal(STYLE_SCENES['S-01'].toneMapping, 'agx');
  assert.equal(STYLE_SCENES['S-04'].styleSpec.toonBands, 3);

  const manifest = createReferenceManifest({ baseUrl: 'https://assets.example/cycles/' });
  assert.equal(Object.keys(manifest.scenes).length, 7);
  assert.ok(manifest.scenes['S-01'].viewpoints.includes('hero'));
});

test('Matched Gelatin 4 & tuned Three.js r187 builders construct all 7 scenes symmetrically in Node', () => {
  for (const id of CORE_STYLE_IDS) {
    const g = buildGelatinStyleScene(id, { quality: 'high', resolution: 'primary', viewpoint: 'hero' });
    const t = buildThreeStyleScene(id, { quality: 'high', resolution: 'primary', viewpoint: 'hero' });
    try {
      // Identical camera, exposure, tone mapping, resolution
      assert.deepEqual(g.camera.eye, [t.camera.position.x, t.camera.position.y, t.camera.position.z]);
      assert.equal(g.camera.fovDeg, t.camera.fov);
      assert.equal(g.rendererOptions.exposure, t.rendererConfig.toneMappingExposure);
      assert.equal(g.rendererOptions.toneMapping, t.rendererConfig.toneMappingName);
      assert.equal(g.resolution.width, 1920);
      assert.equal(t.resolution.width, 1920);
      assert.equal(g.rendererOptions.autoExposure, false);

      // Tuned Three.js caches static shadow maps when staticShadows === true
      assert.equal(t.rendererConfig.shadowMapAutoUpdate, !g.spec.staticShadows);

      // Scene objects populated on both engines
      assert.ok(g.scene.objects.length > 0, `${id} Gelatin scene has objects`);
      assert.ok(t.scene.children.length > 0, `${id} Three scene has children`);

      // Style-specific structural checks
      if (id === 'S-01') {
        assert.ok(g.hdri && g.hdri.data instanceof Float32Array);
        assert.ok(t.scene.environment, 'S-01 Three scene has studio HDRI environment');
      }
      if (id === 'S-02') {
        assert.ok((g.scene.giVolumes?.length ?? 0) >= 2, 'S-02 has room-bounded GI volumes');
        assert.equal(g.scene.lights.length, 16);
      }
      if (id === 'S-03') {
        assert.ok(t.stats.totalInstances > 1000, 'S-03 Three uses InstancedMesh for foliage + boulders');
      }
      if (id === 'S-09') {
        assert.equal(g.scene.lights.length, 32);
      }
    } finally {
      t.dispose();
    }
  }

  // Verify all 4 V6 quality presets build cleanly
  for (const q of Object.keys(QUALITY_PRESETS)) {
    const g = buildGelatinStyleScene('S-01', { quality: q, resolution: 'secondary' });
    const t = buildThreeStyleScene('S-01', { quality: q, resolution: 'secondary' });
    assert.equal(g.resolution.width, 1280);
    assert.equal(t.resolution.width, 1280);
    t.dispose();
  }
});

// ============================================================================
// 2. V1 Reference Fidelity & Color Spaces (`bench/visual-metrics.mjs`)
// ============================================================================
test('V1 metrics: zero error on identical images, monotonic error on perturbations, HDR support & Cycles convergence', async () => {
  const [L, a, b] = linearRgbToOklab(1, 1, 1);
  assert.ok(Math.abs(L - 1) < 1e-4 && Math.abs(a) < 1e-4 && Math.abs(b) < 1e-4);
  const labWhite = linearRgbToCielab(1, 1, 1);
  assert.ok(Math.abs(labWhite[0] - 100) < 0.05);

  // HDR tone mappers handle >1.0 linear radiance without NaN
  for (const mode of ['agx', 'pbr-neutral', 'none']) {
    const [r, g, bl] = applyToneMap(8.0, 2.5, 0.5, mode, 1.0);
    assert.ok(Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(bl));
    assert.ok(r >= 0 && r <= 1.001);
  }

  const ref = makePatternImage(32, 32, (x, y) => [((x * 8) % 256), ((y * 8) % 256), ((x + y) * 4) % 256]);
  const identical = computeV1Metrics(ref, ref);
  assert.equal(identical.flipLike.mean, 0);
  assert.equal(identical.oklabDeltaE.mean, 0);
  assert.equal(identical.ssim, 1);
  assert.equal(identical.psnr, 99);

  const slight = makePatternImage(32, 32, (x, y) => [((x * 8) % 256) + 6, ((y * 8) % 256) + 4, ((x + y) * 4) % 256]);
  const heavy = makePatternImage(32, 32, (x, y) => [255 - ((x * 8) % 256), 255 - ((y * 8) % 256), 120]);
  const mSlight = computeV1Metrics(slight, ref);
  const mHeavy = computeV1Metrics(heavy, ref);
  assert.ok(mSlight.flipLike.mean > 0 && mSlight.flipLike.mean < mHeavy.flipLike.mean);
  assert.ok(mSlight.oklabDeltaE.mean < mHeavy.oklabDeltaE.mean);
  assert.ok(mSlight.ssim > mHeavy.ssim);
  assert.ok(mSlight.psnr > mHeavy.psnr);

  // Linear Float32 HDR comparison
  const hdrRef = { width: 16, height: 16, linear: true, data: new Float32Array(16 * 16 * 4).fill(2.5) };
  const hdrSame = computeV1Metrics(hdrRef, hdrRef, { toneMapping: 'pbr-neutral' });
  assert.equal(hdrSame.flipLike.mean, 0);

  // 2-seed Cycles convergence check: tiny seed noise vs larger engine error passes; noisy seed fails
  const refSeed2Clean = makePatternImage(32, 32, (x, y) => [((x * 8) % 256) + 1, ((y * 8) % 256), ((x + y) * 4) % 256]);
  const convPass = checkCyclesConvergence(ref, refSeed2Clean, 0.25);
  assert.equal(convPass.converged, true);
  const convFail = checkCyclesConvergence(ref, heavy, 0.25);
  assert.equal(convFail.converged, false);

  // External tool probe returns booleans cleanly without throwing
  const tools = await detectExternalVisualTools();
  assert.equal(typeof tools.flip, 'boolean');
  assert.equal(typeof tools.cvvdp, 'boolean');
});

// ============================================================================
// 3. V2 Temporal Stability & Textured-Background Ghosting (P-27)
// ============================================================================
test('V2 temporal metrics: warped reference-relative error, disocclusion mask, and textured ghosting', () => {
  // Moving vertical white stripe shifting +2 px/frame along X
  const makeFrame = (cx, jitter = 0) => makePatternImage(32, 16, (x) => (Math.abs(x - cx) <= 2 ? [240 + jitter, 240 + jitter, 240 + jitter] : [30, 40, 55]));
  const seqRef = [makeFrame(10), makeFrame(12), makeFrame(14)];
  const seqPerfect = [makeFrame(10), makeFrame(12), makeFrame(14)];
  const seqFlicker = [makeFrame(10, 0), makeFrame(12, -90), makeFrame(14, 0)];

  const flowShift2 = new Float32Array(32 * 16 * 2);
  for (let i = 0; i < 32 * 16; i++) { flowShift2[i * 2] = 2; flowShift2[i * 2 + 1] = 0; }
  const flows = [null, flowShift2, flowShift2];

  const mPerf = computeV2TemporalMetrics(seqPerfect, seqRef, { flows });
  const mFlick = computeV2TemporalMetrics(seqFlicker, seqRef, { flows });
  assert.equal(mPerf.meanTemporalError, 0);
  assert.ok(mFlick.meanTemporalError > 0.01, `expected flicker error > 0.01, got ${mFlick.meanTemporalError}`);

  // Masking out the flickering pixels via disocclusionMask drops error to 0
  const maskAll = new Uint8Array(32 * 16).fill(1);
  const mMasked = computeV2TemporalMetrics(seqFlicker, seqRef, { flows, disocclusionMasks: [null, maskAll, maskAll] });
  assert.equal(mMasked.validPixelFraction, 0);
  assert.equal(mMasked.meanTemporalError, 0);

  // P-27 textured-background moving-object ghosting
  const bg = makePatternImage(40, 24, (x, y) => (((x >> 2) ^ (y >> 2)) & 1 ? [210, 215, 225] : [45, 58, 78]));
  // Clean frame: red ball at (28, 12) radius 4, no ghost trail behind it
  const cleanFrame = makePatternImage(40, 24, (x, y) => {
    if (Math.hypot(x - 28, y - 12) <= 4) return [240, 20, 20];
    return ((x >> 2) ^ (y >> 2)) & 1 ? [210, 215, 225] : [45, 58, 78];
  });
  // Ghosted frame: leftover red smear at x in [12..20], y in [10..14]
  const ghostedFrame = makePatternImage(40, 24, (x, y) => {
    if (Math.hypot(x - 28, y - 12) <= 4) return [240, 20, 20];
    if (x >= 12 && x <= 20 && y >= 10 && y <= 14) return [210, 80, 80];
    return ((x >> 2) ^ (y >> 2)) & 1 ? [210, 215, 225] : [45, 58, 78];
  });
  const gClean = measureTexturedGhosting(cleanFrame, bg, [28, 12], 5);
  const gGhost = measureTexturedGhosting(ghostedFrame, bg, [28, 12], 5);
  assert.equal(gClean.ghostPixels, 0);
  assert.ok(gGhost.ghostPixels >= 35, `expected ghost smear detection >= 35 px, got ${gGhost.ghostPixels}`);
});

// ============================================================================
// 4. V3 Aliasing (16x16 Stratified Blackman-Harris SSAA)
// ============================================================================
test('V3 aliasing: 16x16 stratified offsets, Blackman-Harris weights, SSAA resolve & edge aliasing score', () => {
  const offsets = generateStratified16x16Offsets();
  assert.equal(offsets.length, 256);
  for (const o of offsets) {
    assert.ok(o.dx >= -0.5 && o.dx <= 0.5 && o.dy >= -0.5 && o.dy <= 0.5);
    assert.ok(o.weight > 0);
  }
  assert.ok(blackmanHarrisWeight(0, 0) > blackmanHarrisWeight(0.45, 0.45));

  // Resolving 16 identical solid frames reproduces exact color
  const solid = makeSolidImage(16, 16, 180, 90, 45);
  const resolved = resolveStratifiedSSAA([solid, solid, solid, solid], 16, 16, offsets.slice(0, 4));
  assert.ok(Math.abs(resolved.data[0] - 180) <= 1 && Math.abs(resolved.data[1] - 90) <= 1);

  // Smooth AA diagonal edge vs hard-aliased edge against smooth SSAA reference
  const smoothRef = makePatternImage(24, 24, (x, y) => {
    const t = Math.max(0, Math.min(1, (x - y + 1.5) / 3));
    return [t * 255, t * 255, t * 255];
  });
  const goodAa = makePatternImage(24, 24, (x, y) => {
    const t = Math.max(0, Math.min(1, (x - y + 1.2) / 2.4));
    return [t * 255, t * 255, t * 255];
  });
  const aliased = makePatternImage(24, 24, (x, y) => (x >= y ? [255, 255, 255] : [0, 0, 0]));
  const v3Good = computeV3AliasingMetrics(goodAa, smoothRef);
  const v3Bad = computeV3AliasingMetrics(aliased, smoothRef);
  assert.ok(v3Good.flipLike.mean < v3Bad.flipLike.mean);
  assert.ok(v3Good.edgeMeanError < v3Bad.edgeMeanError);
});

// ============================================================================
// 5. V6 Iso-Quality Pareto Front & Policy R5 Visual Parity
// ============================================================================
test('V6 Pareto dominance & Policy R5 visual parity / effect-size comparisons', () => {
  // Strip dominated point (ms=5, error=0.20 is dominated by ms=4, error=0.15)
  const front = computeParetoFront([
    { preset: 'low', ms: 2.0, error: 0.25 },
    { preset: 'med', ms: 4.0, error: 0.15 },
    { preset: 'dominated', ms: 5.0, error: 0.20 },
    { preset: 'high', ms: 8.0, error: 0.08 },
  ]);
  assert.deepEqual(front.map((p) => p.preset), ['low', 'med', 'high']);

  // Gelatin >= 2.5x faster at every iso-quality point -> dominates === true
  const gFast = [
    { preset: 'low', ms: 0.6, error: 0.22 },
    { preset: 'med', ms: 1.2, error: 0.12 },
    { preset: 'high', ms: 2.5, error: 0.05 },
  ];
  const tBase = [
    { preset: 'low', ms: 2.0, error: 0.24 },
    { preset: 'med', ms: 4.0, error: 0.14 },
    { preset: 'high', ms: 8.0, error: 0.06 },
  ];
  const domPass = evaluateParetoDominance(gFast, tBase, { requiredSpeedup: 2.5 });
  assert.equal(domPass.dominates, true);
  assert.ok(domPass.minSpeedup >= 2.5);

  // Gelatin faster by only 1.8x -> fails 2.5x Pareto dominance
  const gTooClose = gFast.map((p) => ({ ...p, ms: p.ms * 2.0 }));
  const domSlow = evaluateParetoDominance(gTooClose, tBase, { requiredSpeedup: 2.5 });
  assert.equal(domSlow.dominates, false);

  // Gelatin cannot match Three.js's best quality -> fails dominance even if fast
  const gLowQual = [{ preset: 'low', ms: 0.2, error: 0.20 }];
  const domQualFail = evaluateParetoDominance(gLowQual, tBase, { requiredSpeedup: 2.5 });
  assert.equal(domQualFail.dominates, false);
  assert.equal(domQualFail.matchedAllThreePoints, false);

  // Policy R5 Visual Parity / Non-Inferiority on P-xx rows
  assert.equal(evaluateVisualParity({ flipMean: 0.051 }, { flipMean: 0.050 }).passed, true);
  assert.equal(evaluateVisualParity({ flipMean: 0.051 }, { flipMean: 0.050 }, { omittedFeatures: ['shadows'] }).passed, false);
  assert.equal(evaluateVisualParity({ flipMean: 0.12 }, { flipMean: 0.05 }).passed, false);

  // Multi-view objective effect-size comparison on S-xx hero rows
  const cmpWin = compareObjectiveVisual(
    [{ flipMean: 0.06 }, { flipMean: 0.07 }, { flipMean: 0.05 }],
    [{ flipMean: 0.10 }, { flipMean: 0.11 }, { flipMean: 0.09 }],
  );
  assert.equal(cmpWin.winner, 'gelatin');
  assert.equal(cmpWin.significant, true);

  const cmpTie = compareObjectiveVisual([{ flipMean: 0.098 }], [{ flipMean: 0.100 }]);
  assert.equal(cmpTie.winner, 'tie');
  assert.equal(cmpTie.significant, false);
});
