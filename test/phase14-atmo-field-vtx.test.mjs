// Regression tests for Track 3 Huge Worlds v1.4 Lane D:
//   - Pillar 5C: src/gpu/planet-atmo.mjs (Orbital Hillaire 2020 Multi-Scattering LUTs, 0 m -> 500 km LEO)
//   - Pillar 6B: src/field/vertex-control.mjs (Programmable Vertex positionOffset + AD vertexNormal + Var/If/Loop)
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import {
  PLANET_ATMO_DEFAULTS,
  PLANET_ATMO_UNIFORM_BYTES,
  PLANET_TRANSMITTANCE_WGSL,
  PLANET_MULTISCATTER_WGSL,
  PLANET_SKYVIEW_WGSL,
  PLANET_AERIAL_WGSL,
  PLANET_ATMO_SAMPLE_INCLUDE_WGSL,
  PLANET_ATMO_SAMPLE_STANDALONE_WGSL,
  computeAerialMaxRangeKm,
  computeHorizonCosF64,
  intersectSphereF64,
  computeOrbitalPlanetFrame,
  skyViewDirToUvF64,
  skyViewUvToDirF64,
  evaluateTransmittanceCpu,
  evaluateSkyRayCpu,
  packPlanetAtmoUniforms,
  createPlanetaryAtmosphereSystem,
} from '../src/gpu/planet-atmo.mjs';

import {
  MAX_LOOP_ITERATIONS,
  compileVertexField,
  defineVertexMaterial,
  buildDisplacedVertexWgsl,
} from '../src/field/vertex-control.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_LOADER = path.resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');

function assertWebGpu10Limits(name, wgsl) {
  assert.ok(!/atomic\s*<\s*u64\s*>/.test(wgsl), `${name} must not use atomic<u64>`);
  const storageBufs = (wgsl.match(/var<\s*storage\b/g) ?? []).length;
  const sampledTexs = (wgsl.match(/\btexture_(?:1d|2d|2d_array|3d|cube|cube_array|depth_2d|depth_2d_array)\b/g) ?? []).length;
  const storageTexs = (wgsl.match(/\btexture_storage_/g) ?? []).length;
  assert.ok(storageBufs <= 8, `${name} storage buffers ${storageBufs} > 8`);
  assert.ok(sampledTexs <= 16, `${name} sampled textures ${sampledTexs} > 16`);
  assert.ok(storageTexs <= 4, `${name} storage textures ${storageTexs} > 4`);
}

function finiteDiffDeformedNormal(compiled, ctx, eps = 1e-5) {
  const p = ctx.pos;
  const n = ctx.normal;
  const nLen = Math.hypot(n[0], n[1], n[2]);
  const N = [n[0] / nLen, n[1] / nLen, n[2] / nLen];
  // Construct right-handed tangent frame (T, B, N) with T x B = N
  const ref = Math.abs(N[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let tx = ref[1] * N[2] - ref[2] * N[1];
  let ty = ref[2] * N[0] - ref[0] * N[2];
  let tz = ref[0] * N[1] - ref[1] * N[0];
  const tLen = Math.hypot(tx, ty, tz);
  tx /= tLen; ty /= tLen; tz /= tLen;
  const bx = N[1] * tz - N[2] * ty;
  const by = N[2] * tx - N[0] * tz;
  const bz = N[0] * ty - N[1] * tx;

  const evalP = (dx, dy, dz) => compiled.evalVertexCpu({
    ...ctx,
    pos: [p[0] + dx, p[1] + dy, p[2] + dz],
  }).displacedPosition;

  const ptPlus = evalP(tx * eps, ty * eps, tz * eps);
  const ptMinus = evalP(-tx * eps, -ty * eps, -tz * eps);
  const pbPlus = evalP(bx * eps, by * eps, bz * eps);
  const pbMinus = evalP(-bx * eps, -by * eps, -bz * eps);

  const dT = [(ptPlus[0] - ptMinus[0]) / (2 * eps), (ptPlus[1] - ptMinus[1]) / (2 * eps), (ptPlus[2] - ptMinus[2]) / (2 * eps)];
  const dB = [(pbPlus[0] - pbMinus[0]) / (2 * eps), (pbPlus[1] - pbMinus[1]) / (2 * eps), (pbPlus[2] - pbMinus[2]) / (2 * eps)];
  const cx = dT[1] * dB[2] - dT[2] * dB[1];
  const cy = dT[2] * dB[0] - dT[0] * dB[2];
  const cz = dT[0] * dB[1] - dT[1] * dB[0];
  const cLen = Math.hypot(cx, cy, cz);
  return [cx / cLen, cy / cLen, cz / cLen];
}

// ===========================================================================
// Pillar 5C — Orbital Hillaire 2020 Multi-Scattering Planetary Atmosphere
// ===========================================================================

describe('Pillar 5C — Orbital Planetary Atmosphere WGSL & Naga 31.0.1 Validation', () => {
  it('enforces baseline WebGPU 1.0 limits across all 5 planetary atmosphere WGSL shaders', () => {
    for (const [name, wgsl] of [
      ['PLANET_TRANSMITTANCE_WGSL', PLANET_TRANSMITTANCE_WGSL],
      ['PLANET_MULTISCATTER_WGSL', PLANET_MULTISCATTER_WGSL],
      ['PLANET_SKYVIEW_WGSL', PLANET_SKYVIEW_WGSL],
      ['PLANET_AERIAL_WGSL', PLANET_AERIAL_WGSL],
      ['PLANET_ATMO_SAMPLE_STANDALONE_WGSL', PLANET_ATMO_SAMPLE_STANDALONE_WGSL],
    ]) {
      assertWebGpu10Limits(name, wgsl);
    }
    assert.ok(PLANET_ATMO_SAMPLE_INCLUDE_WGSL.includes('samplePlanetSkyView'));
    assert.ok(PLANET_ATMO_SAMPLE_INCLUDE_WGSL.includes('samplePlanetAerialPerspective'));
    assert.ok(PLANET_ATMO_SAMPLE_INCLUDE_WGSL.includes('applyPlanetAerialPerspective'));
  });

  it('validates ALL 5 planetary atmosphere WGSL modules live through Rust naga 31.0.1 (0 errors)', async (t) => {
    if (!fs.existsSync(BRIDGE_LOADER)) {
      t.skip('Sibling gelatin-three-bridge Naga WASM validator not present in this checkout');
      return;
    }
    const { validateWgsl } = await import(pathToFileURL(BRIDGE_LOADER).href);
    for (const [name, wgsl] of [
      ['PLANET_TRANSMITTANCE_WGSL', PLANET_TRANSMITTANCE_WGSL],
      ['PLANET_MULTISCATTER_WGSL', PLANET_MULTISCATTER_WGSL],
      ['PLANET_SKYVIEW_WGSL', PLANET_SKYVIEW_WGSL],
      ['PLANET_AERIAL_WGSL', PLANET_AERIAL_WGSL],
      ['PLANET_ATMO_SAMPLE_STANDALONE_WGSL', PLANET_ATMO_SAMPLE_STANDALONE_WGSL],
    ]) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `${name} failed Naga 31.0.1 validation: ${res.error || JSON.stringify(res)}`);
    }
  });
});

describe('Pillar 5C — Orbital Physics Math (0 m -> 8 km -> 100 km -> 500 km LEO)', () => {
  const RG = PLANET_ATMO_DEFAULTS.planetRadiusKm; // 6360 km
  const RT = PLANET_ATMO_DEFAULTS.atmoTopKm;      // 6460 km

  it('computes exact horizon dip, vacuum flag, and adaptive aerial range across 0 m -> 500 km+', () => {
    const sea = computeOrbitalPlanetFrame({ eye64: [0, 0, 0] });
    const mtn = computeOrbitalPlanetFrame({ eye64: [0, 8_000, 0] });
    const karman = computeOrbitalPlanetFrame({ eye64: [0, 100_000, 0] });
    const leo = computeOrbitalPlanetFrame({ eye64: [0, 500_000, 0] });
    const highOrbit = computeOrbitalPlanetFrame({ eye64: [0, 1_000_000, 0] });

    assert.equal(sea.inVacuum, false);
    assert.ok(Math.abs(sea.aerialMaxRangeKm - 32.0) < 0.01);
    assert.ok(sea.horizonCos <= 0 && sea.horizonCos > -0.005);

    assert.equal(mtn.inVacuum, false);
    assert.ok(Math.abs(mtn.aerialMaxRangeKm - (32 + 2.2 * 8)) < 1e-6);
    assert.ok(Math.abs(mtn.horizonCos - (-Math.sqrt(1 - (RG / (RG + 8)) ** 2))) < 1e-12);

    assert.equal(karman.inVacuum, false); // right at 6460 km boundary
    assert.ok(Math.abs(karman.aerialMaxRangeKm - (32 + 2.2 * 100)) < 1e-6);

    assert.equal(leo.inVacuum, true);
    assert.ok(Math.abs(leo.r0Km - (RG + 500)) < 1e-9);
    assert.ok(Math.abs(leo.aerialMaxRangeKm - (32 + 2.2 * 500)) < 1e-6);
    assert.ok(leo.horizonCos < -0.37 && leo.horizonCos > -0.38, `500 km horizonCos=${leo.horizonCos}`);

    assert.equal(highOrbit.inVacuum, true);
    assert.equal(highOrbit.aerialMaxRangeKm, 1200);
    assert.equal(computeAerialMaxRangeKm(500), 1132);
  });

  it('guarantees exact Hillaire §4.2 horizon-split Sky-View bijectivity and limb texel concentration', () => {
    for (const altKm of [0.005, 8.0, 100.0, 500.0]) {
      const r0 = RG + altKm;
      const hCos = computeHorizonCosF64(r0, RG);

      // v = 0.5 MUST map to exact geometric horizon cosine at EVERY altitude!
      const mid = skyViewUvToDirF64(0.5, 0.5, r0, RG);
      assert.ok(Math.abs(mid.mu - hCos) < 1e-12, `alt=${altKm}km: v=0.5 mu=${mid.mu} != hCos=${hCos}`);

      // Round-trip dir -> uv -> dir across nadir, horizon, and zenith
      for (const mu of [-0.99, hCos - 0.1, hCos, hCos + 0.01, 0.0, 0.5, 0.99]) {
        const clampedMu = Math.max(-0.9999, Math.min(0.9999, mu));
        const az = 0.85;
        const uv = skyViewDirToUvF64(clampedMu, az, r0, RG);
        assert.ok(Number.isFinite(uv.u) && Number.isFinite(uv.v));
        assert.ok(uv.v >= 0 && uv.v <= 1);
        const back = skyViewUvToDirF64(uv.u, uv.v, r0, RG);
        assert.ok(Math.abs(back.mu - clampedMu) < 1e-11, `alt=${altKm}km mu=${clampedMu} err=${Math.abs(back.mu - clampedMu)}`);
        assert.ok(Math.abs(back.azRad - az) < 1e-11, `az roundtrip err`);
      }

      // Verify quadratic texel concentration near the horizon limb (v=0.50..0.52 vs zenith v=0.96..0.98)
      const dLatHorizon = Math.abs(
        skyViewUvToDirF64(0.5, 0.52, r0, RG).lat - skyViewUvToDirF64(0.5, 0.50, r0, RG).lat
      );
      const dLatZenith = Math.abs(
        skyViewUvToDirF64(0.5, 0.98, r0, RG).lat - skyViewUvToDirF64(0.5, 0.96, r0, RG).lat
      );
      assert.ok(
        dLatHorizon < dLatZenith * 0.06,
        `alt=${altKm}km: horizon step (${dLatHorizon}) must be >16x finer than zenith (${dLatZenith})`
      );
    }
  });

  it('produces monotonic Beer-Lambert transmittance and NaN-free vacuum-entry sky rays at 0 m, 8 km, 100 km, and 500 km', () => {
    const sunDir = [0.6, 0.5, 0.6245];

    // Monotonic transmittance at sea level (zenith > mid > grazing; Rayleigh R > G > B)
    const tZenith = evaluateTransmittanceCpu(RG + 0.005, 1.0);
    const tMid = evaluateTransmittanceCpu(RG + 0.005, 0.3);
    const tGraze = evaluateTransmittanceCpu(RG + 0.005, 0.02);
    for (let c = 0; c < 3; c++) {
      assert.ok(tZenith[c] > tMid[c] && tMid[c] > tGraze[c], `Channel ${c} not monotonic`);
      assert.ok(tGraze[c] > 0 && tZenith[c] <= 1);
    }
    assert.ok(tZenith[0] > tZenith[1] && tZenith[1] > tZenith[2], 'Rayleigh R > G > B transmittance');

    // Sweep all 4 altitudes across full viewing hemisphere -> zero NaN/Inf anywhere
    for (const altKm of [0.005, 8.0, 100.0, 500.0]) {
      const r0 = RG + altKm;
      const hCos = computeHorizonCosF64(r0, RG);
      const testMus = [-1.0, hCos - 0.15, hCos - 0.002, hCos + 0.004, hCos + 0.03, 0.0, 0.5, 1.0];
      for (const mu of testMus) {
        const clamped = Math.max(-1, Math.min(1, mu));
        const sinT = Math.sqrt(Math.max(0, 1 - clamped * clamped));
        const res = evaluateSkyRayCpu({ r0Km: r0, rayDir: [sinT, clamped, 0], sunDir });
        for (let c = 0; c < 3; c++) {
          assert.ok(Number.isFinite(res.radiance[c]) && res.radiance[c] >= 0, `alt=${altKm} mu=${clamped} rad[${c}]=${res.radiance[c]}`);
          assert.ok(Number.isFinite(res.transmittance[c]) && res.transmittance[c] >= 0 && res.transmittance[c] <= 1);
        }
      }
    }

    // Specific 500 km LEO vacuum-entry physics checks:
    const rLeo = RG + 500.0;
    const hCosLeo = computeHorizonCosF64(rLeo, RG);

    // 1. Deep space ray misses outer atmosphere sphere cleanly (tStart=tEnd=0, rad=0, trans=1)
    const spaceRay = evaluateSkyRayCpu({ r0Km: rLeo, rayDir: [0, 1, 0], sunDir });
    assert.equal(spaceRay.hitsAtmosphere, false);
    assert.deepEqual(spaceRay.radiance, [0, 0, 0]);
    assert.equal(spaceRay.meanTransmittance, 1);

    // 2. Grazing planetary limb ray enters R_TOP from vacuum and exits R_TOP -> crisp blue Rayleigh limb!
    const muLimb = hCosLeo + 0.008;
    const limbRay = evaluateSkyRayCpu({
      r0Km: rLeo,
      rayDir: [Math.sqrt(1 - muLimb * muLimb), muLimb, 0],
      sunDir,
    });
    assert.equal(limbRay.hitsAtmosphere, true);
    assert.equal(limbRay.hitsGround, false);
    assert.ok(limbRay.tStartKm > 1000, `Expected vacuum jump >1000 km to outer shell, got ${limbRay.tStartKm}`);
    assert.ok(limbRay.tEndKm > limbRay.tStartKm + 1000, `Expected >1000 km limb chord, got ${limbRay.tEndKm - limbRay.tStartKm}`);
    assert.ok(limbRay.radiance[2] > limbRay.radiance[0] && limbRay.radiance[0] > 0, `Expected bright blue limb, got ${limbRay.radiance}`);

    // 3. Nadir ray enters R_TOP at exact 400 km (500 - 100 km) and hits sunlit ground at exact 500 km!
    const nadirRay = evaluateSkyRayCpu({ r0Km: rLeo, rayDir: [0, -1, 0], sunDir });
    assert.equal(nadirRay.hitsAtmosphere, true);
    assert.equal(nadirRay.hitsGround, true);
    assert.ok(Math.abs(nadirRay.tStartKm - (rLeo - RT)) < 1e-6, `Expected tStart=400 km, got ${nadirRay.tStartKm}`);
    assert.ok(Math.abs(nadirRay.tEndKm - 500.0) < 1e-6, `Expected tEnd=500 km, got ${nadirRay.tEndKm}`);
    assert.ok(nadirRay.radiance[0] > 0 && nadirRay.radiance[2] > 0, 'Sunlit planet disk should have positive radiance');

    // 4. Factored ray-sphere precision near sea level (no f32 r^2 - R^2 cancellation!)
    const hitSea = intersectSphereF64(RG + 0.001, 0, RG);
    assert.equal(hitSea.hit, false);
    const hitAtmo = intersectSphereF64(RG + 0.001, 0, RT);
    assert.equal(hitAtmo.hit, true);
    assert.ok(Math.abs(hitAtmo.t1 - Math.sqrt(RT * RT - (RG + 0.001) ** 2)) < 1e-9);
  });

  it('tracks dirty state, packs 192-byte uniforms accurately, and disposes cleanly in PlanetaryAtmosphereSystem', () => {
    const sys = createPlanetaryAtmosphereSystem(null);
    assert.equal(sys.uniformData.byteLength, PLANET_ATMO_UNIFORM_BYTES);

    // Initial encode runs static + dynamic LUTs
    const r0 = sys.encodeLutPasses(null);
    assert.deepEqual(r0, { transmittance: true, multiScat: true, skyView: true, aerial: true });

    // Second encode with identical state runs 0 passes
    const r1 = sys.encodeLutPasses(null);
    assert.deepEqual(r1, { transmittance: false, multiScat: false, skyView: false, aerial: false });

    // Climb to 500 km LEO -> re-runs skyView + aerial ONLY (static transmittance & multiscatter stay cached!)
    sys.updatePlanetFrame({ eye64: [0, 500_000, 0], sunDir: [0.3, 0.7, 0.6] });
    const r2 = sys.encodeLutPasses(null);
    assert.deepEqual(r2, { transmittance: false, multiScat: false, skyView: true, aerial: true });

    const stats = sys.getStats();
    assert.equal(stats.inVacuum, true);
    assert.ok(Math.abs(stats.altitudeKm - 500) < 1e-6);
    assert.equal(stats.aerialMaxRangeKm, 1132);
    assert.equal(stats.dispatchCounts.transmittance, 1);
    assert.equal(stats.dispatchCounts.skyView, 2);

    const packed = packPlanetAtmoUniforms(sys.frameState);
    assert.equal(packed[11], Math.fround(RG + 500)); // planetUpR0.w == r0Km
    assert.equal(packed[15], 1132);                  // planetParams.w == aerialMaxRangeKm

    sys.dispose();
    assert.equal(sys.getStats().disposed, true);
    assert.deepEqual(sys.encodeLutPasses(null), { transmittance: false, multiScat: false, skyView: false, aerial: false });
  });
});

// ===========================================================================
// Pillar 6B — Programmable Vertex + Control-Flow FieldGraph
// ===========================================================================

describe('Pillar 6B — FieldGraph Vertex Channels, Control Flow, AD Normals & TDR Guard', () => {
  it('compiles 4-octave Loop + Var wave material with exact AD vertexNormal (< 1e-6 vs central finite-diff)', () => {
    const waveMat = defineVertexMaterial((f) => {
      const wave = f.Var(f.float(0));
      f.Loop(4, ({ i }) => {
        const freq = f.pow(2.0, f.toFloat(i)).mul(0.35);
        wave.addAssign(
          f.sin(f.pos.x.mul(freq).add(f.pos.z.mul(freq.mul(0.7))).add(f.time.mul(1.8))).div(freq)
        );
      });
      return {
        positionOffset: f.vec3(0, wave.mul(0.4), 0),
        color: f.mix([0.02, 0.12, 0.22], [0.85, 0.95, 1.0], f.smoothstep(0.5, 1.1, wave)),
        roughness: 0.08,
      };
    });

    assert.equal(waveMat.hasVertexStage, true);
    assert.equal(waveMat.hasSurfaceStage, true);
    assert.equal(waveMat.hasControlFlow, true);
    assert.equal(waveMat.autoDerivedNormal, true);
    assert.equal(waveMat.usesAnalyticalAd, true);
    assert.equal(waveMat.usesTime, true);
    assert.equal(waveMat.maxDisplacementSource, 'interval-arithmetic');
    assert.ok(waveMat.maxDisplacement > 2.0 && waveMat.maxDisplacement < 3.0, `auto maxDisp=${waveMat.maxDisplacement}`);

    // Verify analytical AD normal vs central finite-difference normal across flat AND curved normals!
    const testCases = [
      { pos: [1.2, 0.0, -0.7], normal: [0, 1, 0], time: 0.5, prevTime: 0.483 },
      { pos: [-2.4, 0.5, 3.1], normal: [0, 1, 0], time: 1.7, prevTime: 1.68 },
      { pos: [0.6, 0.8, 0.4], normal: [0.3, 0.9, -0.316], time: 2.2, prevTime: 2.18 },
      { pos: [4.1, -1.2, 2.3], normal: [-0.4, 0.8, 0.447], time: 0.0, prevTime: 0.0 },
    ];
    for (const tc of testCases) {
      const res = waveMat.evalVertexCpu(tc);
      const fdNorm = finiteDiffDeformedNormal(waveMat, tc, 1e-6);
      const err = Math.hypot(
        res.vertexNormal[0] - fdNorm[0],
        res.vertexNormal[1] - fdNorm[1],
        res.vertexNormal[2] - fdNorm[2]
      );
      assert.ok(err < 1e-6, `AD normal mismatch (${err}): AD=${res.vertexNormal} vs FD=${fdNorm}`);
      assert.ok(Math.hypot(...res.positionOffset) <= waveMat.maxDisplacement + 1e-9, 'Displacement must respect auto maxDisplacement');
      if (tc.time !== tc.prevTime) {
        assert.notEqual(res.positionOffset[1], res.prevPositionOffset[1], 'prevPositionOffset should track prevTime for TAA');
      }
    }

    // Surface evaluation works cleanly in Float64 CPU too
    const surf = waveMat.evalSurfaceCpu({ pos: [1.2, 0.0, -0.7], time: 0.5 });
    assert.equal(surf.roughness, 0.08);
    assert.equal(surf.color.length, 3);
  });

  it('propagates exact analytical AD through Var mutations, If/ElseIf/Else branches, and Loop with Break/Continue', () => {
    const complexMat = compileVertexField((f) => {
      const disp = f.Var(f.vec3(0, 0, 0));
      const amp = f.Var(f.float(0.35));

      f.If(f.pos.x.gt(1.0), () => {
        // Branch 1: 3D twist + bulge
        disp.addAssign(f.vec3(
          f.sin(f.pos.z.mul(1.3)).mul(amp),
          f.cos(f.pos.x.mul(1.1).add(f.pos.z.mul(0.8))).mul(0.25),
          f.pos.y.mul(0.15)
        ));
        amp.mulAssign(0.5);
      }).ElseIf(f.pos.x.lt(-1.0), () => {
        // Branch 2: damped radial ripple via Loop + Continue + Break
        const acc = f.Var(f.float(0));
        f.Loop(6, ({ i, Break, Continue }) => {
          f.If(i.eq(1), () => { Continue(); });
          f.If(i.ge(4), () => { Break(); });
          const k = f.toFloat(i).add(1.0);
          acc.addAssign(f.cos(f.pos.x.mul(k).sub(f.pos.z.mul(0.5))).div(k));
        });
        disp.assign(f.vec3(0, acc.mul(0.2), f.sin(f.pos.x.mul(0.7)).mul(0.1)));
      }).Else(() => {
        // Branch 3: smooth sway with compound *= and /=
        const sway = f.Var(f.sin(f.pos.y.mul(1.5).add(f.time)));
        sway.mulAssign(f.pos.y.mul(0.2).add(0.4));
        sway.divAssign(f.float(2.0));
        disp.assign(f.vec3(sway, 0, sway.mul(0.5)));
      });

      // Surface color using textureSample inside non-uniform If & Loop (auto-hoisted to textureSampleGrad!)
      const tint = f.Var(f.vec3(0.4, 0.5, 0.6));
      f.If(f.pos.x.gt(0.0), () => {
        tint.assign(f.sampleTexture(f.uv.mul(2.0)).xyz);
      }).Else(() => {
        f.Loop(2, ({ i }) => {
          const offsetUv = f.uv.add(f.vec2(f.toFloat(i).mul(0.25), 0.0));
          tint.addAssign(f.sampleTexture(offsetUv).xyz.mul(0.25));
        });
      });

      return {
        positionOffset: disp,
        maxDisplacement: 1.5,
        color: tint,
      };
    });

    assert.equal(complexMat.usesAnalyticalAd, true);
    assert.equal(complexMat.maxDisplacement, 1.5);
    assert.equal(complexMat.maxDisplacementSource, 'explicit');

    // Check non-uniform textureSample auto-lowering in WGSL & GLSL!
    assert.ok(complexMat.hoistedNonUniformTextureIds.length === 2);
    assert.ok(complexMat.wgsl.includes('textureSampleGrad('), 'Non-uniform WGSL sample must lower to textureSampleGrad');
    assert.ok(complexMat.wgsl.includes('dpdx(') && complexMat.wgsl.includes('dpdy('), 'WGSL must hoist dpdx/dpdy');
    assert.ok(!/textureSample\s*\(/.test(complexMat.wgsl), 'No bare textureSample() allowed inside non-uniform control flow');
    assert.ok(complexMat.glsl.includes('textureGrad('), 'Non-uniform GLSL sample must lower to textureGrad');
    assert.ok(complexMat.glsl.includes('dFdx(') && complexMat.glsl.includes('dFdy('), 'GLSL must hoist dFdx/dFdy');

    // Verify exact AD vertexNormal across ALL 3 branches (x > 1, x < -1, -1 <= x <= 1) on curved normals!
    const branchTests = [
      { label: 'If branch (x=2.2)', pos: [2.2, 0.6, -1.1], normal: [0.25, 0.9, 0.357], time: 0.4 },
      { label: 'ElseIf Loop+Break+Continue (x=-2.3)', pos: [-2.3, 0.4, 1.4], normal: [-0.3, 0.85, 0.433], time: 0.4 },
      { label: 'Else compound mul/div (x=0.3)', pos: [0.3, 1.1, -0.5], normal: [0.5, 0.7, 0.509], time: 0.9 },
    ];
    for (const bt of branchTests) {
      const res = complexMat.evalVertexCpu(bt);
      const fd = finiteDiffDeformedNormal(complexMat, bt, 1e-6);
      const err = Math.hypot(
        res.vertexNormal[0] - fd[0],
        res.vertexNormal[1] - fd[1],
        res.vertexNormal[2] - fd[2]
      );
      assert.ok(err < 1e-5, `${bt.label}: AD normal err=${err} (AD=${res.vertexNormal}, FD=${fd})`);
    }
  });

  it('enforces TDR loop safety ceiling (<= 256) strictly and supports explicit clamping', () => {
    assert.equal(MAX_LOOP_ITERATIONS, 256);

    // Static count > 256 rejected!
    assert.throws(
      () => compileVertexField((f) => {
        const s = f.Var(0);
        f.Loop(257, ({ i }) => { s.addAssign(f.toFloat(i)); });
        return { positionOffset: f.vec3(0, s, 0) };
      }),
      /TDR loop bound exceeded/
    );

    // Dynamic maxIterations > 256 rejected!
    assert.throws(
      () => compileVertexField((f) => {
        const s = f.Var(0);
        const n = f.uniform('iters', 10);
        f.Loop(n, { maxIterations: 512 }, ({ i }) => { s.addAssign(f.toFloat(i)); });
        return { positionOffset: f.vec3(0, s, 0) };
      }),
      /TDR loop bound exceeded/
    );

    // Break outside Loop rejected!
    assert.throws(
      () => compileVertexField((f) => {
        f.Break();
        return { positionOffset: f.vec3(0, 0, 0) };
      }),
      /only valid inside f\.Loop/
    );

    // Explicit clampIterations: true clamps to 256 with warning diagnostic!
    const clamped = compileVertexField((f) => {
      const s = f.Var(0);
      f.Loop(500, { clampIterations: true }, () => { s.addAssign(0.01); });
      return { positionOffset: f.vec3(0, s, 0) };
    });
    assert.equal(clamped.diagnostics.length, 1);
    assert.equal(clamped.diagnostics[0].code, 'TDR_LOOP_CLAMPED');
    assert.ok(clamped.wgsl.includes('< 256;'), 'Clamped WGSL loop must stop at 256');
    const out = clamped.evalVertexCpu({ pos: [0, 0, 0] });
    assert.ok(Math.abs(out.positionOffset[1] - 2.56) < 1e-9);
  });

  it('validates ALL emitted WGSL passes (PBR, Depth, VSM, Pick, VisBuffer) & GLSL 300 es live through Rust naga 31.0.1', async (t) => {
    if (!fs.existsSync(BRIDGE_LOADER)) {
      t.skip('Sibling gelatin-three-bridge Naga WASM validator not present in this checkout');
      return;
    }
    const { validateWgsl, compileGlslToWgsl } = await import(pathToFileURL(BRIDGE_LOADER).href);

    // Shader 1: 4-octave Loop + Var + Uniform + World-space displacement + Surface channels
    const oceanMat = defineVertexMaterial((f) => {
      const amp = f.uniform('amp', 0.4);
      const wave = f.Var(f.float(0));
      f.Loop(4, ({ i }) => {
        const freq = f.pow(2.0, f.toFloat(i)).mul(0.35);
        wave.addAssign(f.sin(f.pos.x.mul(freq).add(f.time.mul(1.8))).div(freq));
      });
      return {
        positionOffset: f.vec3(0, wave.mul(amp), 0),
        displacementSpace: 'world',
        maxDisplacement: 1.5,
        color: f.mix([0.02, 0.12, 0.22], [0.85, 0.95, 1.0], f.smoothstep(0.5, 1.1, wave)),
        roughness: 0.08,
      };
    });

    // Shader 2: If/ElseIf/Else + Dynamic Bounded Loop + Non-Uniform textureSample -> textureSampleGrad!
    const branchTexMat = defineVertexMaterial((f) => {
      const count = f.uniform('octaves', 3.0);
      const h = f.Var(f.float(0));
      f.Loop(count, { maxIterations: 8 }, ({ i, Break }) => {
        f.If(i.ge(6), () => { Break(); });
        const sc = f.toFloat(i).add(1.0);
        h.addAssign(f.noise2D(f.pos.xz.mul(sc)).div(sc));
      });
      const col = f.Var(f.vec3(0.2, 0.3, 0.4));
      f.If(h.gt(0.4), () => {
        // Uniform UV expr -> hoisted exact dpdx(inp.uv * 4.0)
        col.assign(f.sampleTexture(f.uv.mul(4.0)).xyz);
      }).Else(() => {
        // Loop-local UV expr -> hoisted fallback dpdx(inp.uv)
        f.Loop(2, ({ i }) => {
          col.addAssign(f.sampleTexture(f.uv.add(f.vec2(f.toFloat(i).mul(0.1), 0.0))).xyz.mul(0.25));
        });
      });
      return {
        positionOffset: f.vec3(0, h.mul(0.5), 0),
        color: col,
      };
    });

    // Validate all 5 geometry passes for BOTH materials live through Naga 31.0.1!
    for (const [matName, mat] of [['oceanMat', oceanMat], ['branchTexMat', branchTexMat]]) {
      for (const pass of ['pbr', 'depth', 'vsm', 'pick', 'visbuffer']) {
        const wgsl = buildDisplacedVertexWgsl(mat, { pass, includeFragment: true });
        assertWebGpu10Limits(`${matName}:${pass}`, wgsl);
        const res = await validateWgsl(wgsl);
        assert.equal(res.ok, true, `${matName}:${pass} failed Naga 31.0.1: ${res.error || JSON.stringify(res)}`);
      }
    }

    // Validate emitted GLSL ES 3.00 live through Naga 31.0.1 GLSL frontend!
    const glslVertHarness = `${oceanMat.glsl}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
out vec3 vNormal;
void main() {
  G4FieldVertexIn inp = G4FieldVertexIn(aPos, aNormal, vec4(1.0, 0.0, 0.0, 1.0), aUv, 1.0, 0.98, 0.0, vec4(1.0));
  G4FieldUniforms u = g4_default_vertex_uniforms();
  G4FieldVertexOut vo = g4_eval_vertex(inp, u);
  vNormal = vo.vertexNormal;
  gl_Position = vec4(aPos + vo.positionOffset, 1.0);
}
`;
    const glslFragHarness = `#version 300 es
precision highp float;
in vec3 vNormal;
out vec4 fragColor;
void main() {
  fragColor = vec4(vNormal * 0.5 + 0.5, 1.0);
}
`;
    const glslRes = await compileGlslToWgsl({
      vertexGlsl: glslVertHarness,
      fragmentGlsl: glslFragHarness,
    });
    assert.equal(glslRes.ok, true, `oceanMat GLSL 300 es failed Naga 31.0.1 compilation: ${glslRes.error || JSON.stringify(glslRes)}`);

    // Also validate branchTexMat GLSL 300 es (dynamic Loop + Break + noise2D + hoisted dFdx/dFdy + textureGrad in fragment!)
    const glslBranchVert = `${branchTexMat.glsl.replace('#version 300 es', '#version 300 es\nuniform sampler2D u_fieldTex;')}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
out vec3 vPos;
out vec3 vNormal;
out vec2 vUv;
void main() {
  G4FieldVertexIn inp = G4FieldVertexIn(aPos, aNormal, vec4(1.0, 0.0, 0.0, 1.0), aUv, 1.0, 0.98, 0.0, vec4(1.0));
  G4FieldUniforms u = g4_default_vertex_uniforms();
  G4FieldVertexOut vo = g4_eval_vertex(inp, u);
  vPos = aPos + vo.positionOffset;
  vNormal = vo.vertexNormal;
  vUv = aUv;
  gl_Position = vec4(vPos, 1.0);
}
`;
    const glslBranchFrag = `${branchTexMat.glsl.replace('#version 300 es', '#version 300 es\nuniform sampler2D u_fieldTex;')}
in vec3 vPos;
in vec3 vNormal;
in vec2 vUv;
out vec4 fragColor;
void main() {
  G4FieldVertexIn inp = G4FieldVertexIn(vPos, normalize(vNormal), vec4(1.0, 0.0, 0.0, 1.0), vUv, 1.0, 0.98, 0.0, vec4(1.0));
  G4FieldUniforms u = g4_default_vertex_uniforms();
  G4SurfaceOut s = g4_eval_surface(inp, u);
  fragColor = vec4(s.color, 1.0);
}
`;
    const glslBranchRes = await compileGlslToWgsl({
      vertexGlsl: glslBranchVert,
      fragmentGlsl: glslBranchFrag,
    });
    assert.equal(glslBranchRes.ok, true, `branchTexMat GLSL 300 es failed Naga 31.0.1 compilation: ${glslBranchRes.error || JSON.stringify(glslBranchRes)}`);
  });
});
