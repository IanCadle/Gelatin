import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import * as froxelMod from '../src/gpu/froxel-fog.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildLeanDirectPbrWgsl, traitBits } from '../src/gpu/pbr-include.mjs';
import { LEAF_SCATTER_WGSL } from '../src/gpu/extra-shaders.mjs';
import { WATER_WGSL } from '../src/gpu/trans-shaders.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { canvas, install, log, makeDevice, memory } from './helpers/fake-gpu.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const NAGA_LOADER = [
  resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
].find((p) => existsSync(p));

const CAM = { eye: [0, 3, 12], target: [0, 1, 0], fovDeg: 45, near: 0.1, far: 1000 };

test('6.5 (F19): Froxel fog removes extra 1/(4*pi) ambient division and duplicate skyHorizon fogColor so endless fog matches horizon', async () => {
  // 1. WGSL must NOT multiply ambientColor by INV_FOUR_PI
  assert.doesNotMatch(
    froxelMod.FROXEL_INJECT_WGSL,
    /ambientColor\.rgb\s*\*\s*INV_FOUR_PI/,
    'FROXEL_INJECT_WGSL must not divide isotropic ambient sky radiance by 4*pi (F19)'
  );

  // 2. Pure radiative-transfer CPU mirror: endless uniform fog under an even sky matches horizon within 1%
  assert.equal(typeof froxelMod.evalFroxelColumnCpu, 'function', 'evalFroxelColumnCpu must be exported');
  const horizon = [0.62, 0.76, 0.90];
  const thick = froxelMod.evalFroxelColumnCpu({
    density: 0.25,
    maxDistance: 120,
    heightFalloff: 0,
    wispStrength: 0,
    ambientColor: horizon,
    sunPower: 0,
    sunColor: [0, 0, 0],
  });
  assert.ok(thick.transmittance < 1e-4, `endless fog should be optically thick, got T=${thick.transmittance}`);
  for (let c = 0; c < 3; c++) {
    const finalCol = 0.0 * thick.transmittance + thick.inScatter[c];
    assert.ok(
      Math.abs(finalCol - horizon[c]) < 0.01,
      `channel ${c}: endless fog (${finalCol.toFixed(4)}) must match horizon (${horizon[c].toFixed(4)}) within 1%`
    );
  }

  // 3. Renderer wires neutral white scattering albedo [1,1,1] (NOT env.skyHorizon a second time!)
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90));
  const sc = createScene({ preset: 'outdoor', fogDensity: 0.004 });
  sc.add('floor', geom.plane(40, 40), { id: 'fl', color: '#777777', roughness: 0.8 });
  await r.setScene(sc);
  const ff = await r.setFroxelFog({ density: 0.03, maxDistance: 80 });
  r.render(CAM, 0, { force: true });

  const uF32 = new Float32Array(ff.uniData);
  const skyH = r._settings.environment.skyHorizon;
  // ambientColor (floats 44..46) receives skyHorizon; fogColorDensity.rgb (floats 48..50) must be neutral [1,1,1]
  for (let c = 0; c < 3; c++) {
    assert.ok(Math.abs(uF32[44 + c] - skyH[c]) < 1e-4, `ambientColor[${c}] must carry skyHorizon`);
    assert.ok(Math.abs(uF32[48 + c] - 1.0) < 1e-4, `fogColor[${c}] must default to 1.0 albedo (got ${uF32[48 + c]}), not double-multiply skyHorizon`);
  }
  assert.deepEqual(log.errors, [], `fake-gpu errors: ${log.errors.join('; ')}`);
  r.dispose();
});

test('6.5: CSM sun shadows and nearby point/spot lamps shape froxel fog within strict WebGPU 1.0 16/8/12 limits with zero leaks', async () => {
  // 1. Shader must sample CSM sun shadows AND evaluate nearby scene lamps
  assert.match(froxelMod.FROXEL_INJECT_WGSL, /\btexture_depth_2d_array\b/, 'FROXEL_INJECT_WGSL must bind CSM shadowMap');
  assert.match(froxelMod.FROXEL_INJECT_WGSL, /\btextureSampleCompareLevel\s*\(/, 'FROXEL_INJECT_WGSL must compare-sample shadows');
  assert.match(froxelMod.FROXEL_INJECT_WGSL, /\bfogLights\b/, 'FROXEL_INJECT_WGSL must evaluate nearby lamps');

  // 2. Radiative-transfer proof: shadowed froxels receive less sun scatter than sunlit; point & spot lamps illuminate fog
  assert.equal(typeof froxelMod.evalFroxelColumnCpu, 'function');
  const sunlit = froxelMod.evalFroxelColumnCpu({
    density: 0.03,
    maxDistance: 60,
    heightFalloff: 0,
    wispStrength: 0,
    ambientColor: [0.2, 0.25, 0.3],
    sunDir: [0, 0.2, -0.98],
    rayDir: [0, 0.1, -0.995],
    sunPower: 5.0,
    sunColor: [1.0, 0.92, 0.8],
    anisotropy: 0.65,
    sunVisibilityFn: () => 1.0,
  });
  const shadowed = froxelMod.evalFroxelColumnCpu({
    density: 0.03,
    maxDistance: 60,
    heightFalloff: 0,
    wispStrength: 0,
    ambientColor: [0.2, 0.25, 0.3],
    sunDir: [0, 0.2, -0.98],
    rayDir: [0, 0.1, -0.995],
    sunPower: 5.0,
    sunColor: [1.0, 0.92, 0.8],
    anisotropy: 0.65,
    sunVisibilityFn: () => 0.0,
  });
  assert.ok(
    sunlit.inScatter[0] > shadowed.inScatter[0] * 1.8,
    `Sunlit froxel column (${sunlit.inScatter[0].toFixed(4)}) must be much brighter than shadowed (${shadowed.inScatter[0].toFixed(4)})`
  );

  // Point lamp near ray (0, 2, -6) lights up dark fog
  const darkBase = froxelMod.evalFroxelColumnCpu({
    density: 0.04,
    maxDistance: 40,
    heightFalloff: 0,
    wispStrength: 0,
    camPos: [0, 2, 0],
    rayDir: [0, 0, -1],
    ambientColor: [0.02, 0.03, 0.05],
    sunPower: 0,
    lights: [],
  });
  const withPoint = froxelMod.evalFroxelColumnCpu({
    density: 0.04,
    maxDistance: 40,
    heightFalloff: 0,
    wispStrength: 0,
    camPos: [0, 2, 0],
    rayDir: [0, 0, -1],
    ambientColor: [0.02, 0.03, 0.05],
    sunPower: 0,
    lights: [{ type: 'point', pos: [0.5, 2, -6], color: [1.0, 0.7, 0.3], intensity: 40, range: 15 }],
  });
  assert.ok(
    withPoint.inScatter[0] > darkBase.inScatter[0] * 3.0,
    `Nearby point lamp must brighten fog (${withPoint.inScatter[0].toFixed(4)} vs ${darkBase.inScatter[0].toFixed(4)})`
  );

  // Spot lamp aimed across ray vs aimed away (and zero leakage behind cone)
  const spotNone = froxelMod.evalFroxelColumnCpu({
    density: 0.04,
    maxDistance: 40,
    heightFalloff: 0,
    wispStrength: 0,
    camPos: [0, 2, 0],
    rayDir: [0, 0, -1],
    ambientColor: [0.01, 0.01, 0.02],
    sunPower: 0,
    lights: [],
  });
  const spotIn = froxelMod.evalFroxelColumnCpu({
    density: 0.04,
    maxDistance: 40,
    heightFalloff: 0,
    wispStrength: 0,
    camPos: [0, 2, 0],
    rayDir: [0, 0, -1],
    ambientColor: [0.01, 0.01, 0.02],
    sunPower: 0,
    lights: [{ type: 'spot', pos: [0, 6, -6], dir: [0, -1, 0], color: [1, 0.9, 0.7], intensity: 60, range: 18, innerCone: 0.25, outerCone: 0.45 }],
  });
  const spotAway = froxelMod.evalFroxelColumnCpu({
    density: 0.04,
    maxDistance: 40,
    heightFalloff: 0,
    wispStrength: 0,
    camPos: [0, 2, 0],
    rayDir: [0, 0, -1],
    ambientColor: [0.01, 0.01, 0.02],
    sunPower: 0,
    lights: [{ type: 'spot', pos: [0, 6, -6], dir: [0, 1, 0], color: [1, 0.9, 0.7], intensity: 60, range: 18, innerCone: 0.25, outerCone: 0.45 }],
  });
  assert.ok(
    Math.abs(spotAway.inScatter[0] - spotNone.inScatter[0]) < 1e-6,
    `Spot aimed away must contribute zero extra scatter (${spotAway.inScatter[0].toFixed(6)} vs ${spotNone.inScatter[0].toFixed(6)})`
  );
  assert.ok(
    spotIn.inScatter[0] > spotAway.inScatter[0] * 2.5 && (spotIn.inScatter[0] - spotAway.inScatter[0]) > 0.01,
    `Spot beam aimed into fog (${spotIn.inScatter[0].toFixed(4)}) must far exceed spot aimed away (${spotAway.inScatter[0].toFixed(4)})`
  );

  // 3. Full live WebGpuCinemaRenderer integration with shadows + point + shadow-casting spot lamp under strict fake-gpu
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(160, 90));
  const sc = createScene({ preset: 'outdoor', fogDensity: 0.003 });
  sc.add('floor', geom.plane(40, 40), { id: 'fl', color: '#808080', roughness: 0.8 });
  sc.add('pillar', geom.bevelBox(1.5, 6, 1.5, 0.05), { id: 'pil', color: '#555555', roughness: 0.6 }, { pos: [0, 3, 0] });
  sc.addLight({ type: 'point', pos: [3, 2.5, 2], color: '#ffaa44', intensity: 25, range: 14 });
  sc.addLight({ type: 'spot', pos: [-3, 5, 2], dir: [0.2, -1, -0.2], color: '#88ccff', intensity: 40, range: 18, castShadow: true });
  await r.setScene(sc);
  const ff = await r.setFroxelFog({ density: 0.025, maxDistance: 75 });
  r.render(CAM, 0.1, { force: true });
  const bg0 = ff.bgInject[0];
  r.render(CAM, 0.2, { force: true });
  assert.ok(ff.bgInject[0] === bg0, 'FroxelFogPass must cache bgInject across frames with zero per-frame bindGroup churn');

  const uF32 = new Float32Array(ff.uniData);
  const uU32 = new Uint32Array(ff.uniData);
  assert.equal(uU32[55], 2, 'gridDims.w must pack 2 active scene lamps for froxel injection');
  assert.ok(uF32[63] > 0.5, `blendJitter.w (sun shadowStrength) must be active (>0.5), got ${uF32[63]}`);
  assert.ok(uF32[107] >= 1, `rteOrigin.w (localShadowCount) must report >= 1 shadow-casting spot, got ${uF32[107]}`);
  assert.deepEqual(log.errors, [], `strict fake-gpu reported errors: ${log.errors.join('; ')}`);
  r.dispose();

  // 4. Standalone FroxelFogPass zero-leak lifecycle
  const dev = makeDevice();
  log.errors.length = 0;
  const solo = new froxelMod.FroxelFogPass(dev);
  const enc = dev.createCommandEncoder();
  solo.execute(enc, {
    invViewProj: new Float32Array(16),
    prevViewProj: new Float32Array(16),
    camPos: [0, 2, 5],
    lights: [{ pos: [0, 3, 0], color: [1, 0.8, 0.5], intensity: 20, range: 12 }],
  });
  dev.queue.submit([enc.finish()]);
  assert.deepEqual(log.errors, [], `standalone FroxelFogPass errors: ${log.errors.join('; ')}`);
  solo.destroy();
  assert.equal(memory(dev).bytes, 0, 'FroxelFogPass.destroy() must release 100% of GPU memory');
});

test('6.5: Froxel fog joins smoothly to ordinary distance haze at maxDistance instead of switching haze off', async () => {
  // 1. Renderer keeps skyHorizon.w (fogDensity) active and sets hazeParams0.x = maxDistance on main view
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90));
  const sc = createScene({ preset: 'outdoor', fogDensity: 0.004 });
  sc.add('floor', geom.plane(40, 40), { id: 'fl', color: '#777777', roughness: 0.8 });
  await r.setScene(sc);
  await r.setFroxelFog({ density: 0.02, maxDistance: 75 });
  r.render(CAM, 0, { force: true });

  assert.ok(Math.abs(r._fF[83] - 0.004) < 1e-6, `u_frame.skyHorizon.w must keep fogDensity (0.004), got ${r._fF[83]}`);
  assert.equal(r._fF[396], 75, `u_frame.hazeParams0.x must carry froxel maxDistance (75), got ${r._fF[396]}`);

  // RTT side view skips froxel post-pass, so hazeParams0.x must be 0 during RTT (full distance haze in RTT/mirrors)
  const rttTex = r.device.createTexture({ size: [64, 64], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  r.renderToTexture(CAM, 0, { targetTexture: rttTex, width: 64, height: 64, format: 'rgba16float' });
  assert.equal(r._fF[396], 0, 'RTT/mirror aside view must set hazeParams0.x = 0 so ordinary haze covers full depth');
  rttTex.destroy();

  // Disabling froxelFog resets hazeParams0.x to 0 while keeping fogDensity intact
  await r.setFroxelFog(false);
  r.render(CAM, 0.1, { force: true });
  assert.ok(Math.abs(r._fF[83] - 0.004) < 1e-6);
  assert.equal(r._fF[396], 0, 'disabling froxelFog must reset hazeParams0.x to 0');
  assert.deepEqual(log.errors, [], `fake-gpu errors: ${log.errors.join('; ')}`);
  r.dispose();

  // 2. applyAerialFog and WATER_WGSL must reference hazeParams0.x
  assert.match(PBR_MESH_WGSL, /f\.hazeParams0\.x/, 'applyAerialFog must start ordinary haze at f.hazeParams0.x');
  assert.match(WATER_WGSL, /u_frame\.hazeParams0\.x/, 'WATER_WGSL aerial haze must respect u_frame.hazeParams0.x');

  // 3. Mathematical continuity & beyond-maxDistance haze proof
  assert.equal(typeof froxelMod.evalJoinedFogHazeCpu, 'function', 'evalJoinedFogHazeCpu must be exported');
  const horizon = [0.62, 0.76, 0.90];
  const darkHill = [0.08, 0.10, 0.07];
  const opts = {
    froxelDensity: 0.012,
    hazeDensity: 0.005,
    maxDistance: 75,
    horizonColor: horizon,
    surfaceColor: darkHill,
  };
  const justInside = froxelMod.evalJoinedFogHazeCpu({ ...opts, distance: 74.99 });
  const justOutside = froxelMod.evalJoinedFogHazeCpu({ ...opts, distance: 75.01 });
  const farHill = froxelMod.evalJoinedFogHazeCpu({ ...opts, distance: 450 });
  const veryFar = froxelMod.evalJoinedFogHazeCpu({ ...opts, distance: 2500 });

  for (let c = 0; c < 3; c++) {
    assert.ok(
      Math.abs(justInside[c] - justOutside[c]) < 0.002,
      `Join at maxDistance must be continuous on ch ${c}: inside=${justInside[c].toFixed(4)} vs outside=${justOutside[c].toFixed(4)}`
    );
    assert.ok(
      farHill[c] > justOutside[c] + 0.10,
      `Distant hill at 450 m (${farHill[c].toFixed(4)}) must gain ordinary haze beyond maxDistance (${justOutside[c].toFixed(4)})`
    );
    assert.ok(
      Math.abs(veryFar[c] - horizon[c]) < 0.04,
      `Very distant hill (${veryFar[c].toFixed(4)}) must approach horizon (${horizon[c].toFixed(4)})`
    );
  }
});

test('6.5: Live Rust Naga 31.0.1 validates all froxel & aerial-haze WGSL shaders, patchers stay intact, and startup shader stays <= 9,000 chars', async () => {
  const leanDirect = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(leanDirect.length <= 9000, `Cold-boot startup shader must stay <= 9000 chars, got ${leanDirect.length}`);

  const patchedPbr = injectSunVisWgsl(injectSsssDiffWgsl(injectLightExtWgsl(PBR_MESH_WGSL)));
  const shaders = [
    ['FROXEL_INJECT_WGSL', froxelMod.FROXEL_INJECT_WGSL],
    ['FROXEL_INTEGRATE_WGSL', froxelMod.FROXEL_INTEGRATE_WGSL],
    ['FROXEL_APPLY_WGSL', froxelMod.FROXEL_APPLY_WGSL],
    ['PBR_MESH_WGSL', PBR_MESH_WGSL],
    ['PBR_MESH_PATCHED', patchedPbr],
    ['WATER_WGSL', WATER_WGSL],
    ['LEAF_SCATTER_WGSL', LEAF_SCATTER_WGSL],
  ];

  if (NAGA_LOADER) {
    const { validateWgsl } = await import(`file://${NAGA_LOADER.replace(/\\/g, '/')}`);
    for (const [label, wgsl] of shaders) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error}`);
    }
  }
});
