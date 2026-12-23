// Stage 7 Item 7.1 (Fixes F1 & F14):
// Surface-shader Heitz LTC area lights (rect/disk/tube): real material response,
// exact upper-hemisphere horizon clipping (underside of a table gets 0 light),
// full option compliance (color text, dir/direction/right, enabled, range, twoSided, castShadow),
// soft shadows sharing the 12 local lamp shadow slots, 1 uniform block (<= 64 lights) + 1 packed LUT texture,
// WebGPU 1.0 16-slot shedding without dropping defineMaterial shaders, and WebGL 2 honest warning.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, devices, install, log } from './helpers/fake-gpu.mjs';
import { createScene, defineMaterial, geom, srgbToLinear } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  LTC_AREA_LIGHT_WGSL,
  LtcAreaLightManager,
  packAreaLights,
} from '../src/gpu/ltc-decals.mjs';
import * as ltcMod from '../src/gpu/ltc-decals.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { BACKEND_SUPPORT, warnScene } from '../src/viewer/fallback.mjs';

install();

const CAM = { eye: [0, 1.8, 5.5], target: [0, 0.5, 0], fov: 48 };

async function settle(r, n = 2) {
  for (let i = 0; i < n; i++) {
    r.render(CAM, 0.016 * (i + 1), { force: true });
    await r.whenReady();
    await r._pipes?.idle?.();
  }
}

test('7.1a (F14): scene.addAreaLight & packAreaLights honour color text, direction, right, enabled, range, twoSided, castShadow', () => {
  const sc = createScene();
  const entry = sc.addAreaLight({
    id: 'key-panel',
    shape: 'rect',
    pos: [2, 3, -1],
    direction: [1, 0, 0],
    right: [0, 0, 1],
    width: 2.4,
    height: 1.2,
    color: '#ff8800',
    intensity: 14,
    range: 7.5,
    twoSided: false,
    castShadow: true,
    enabled: false,
  });

  // 1. Hex color parsed to linear RGB (not raw string or [1,1,1])
  assert.ok(Array.isArray(entry.color), `entry.color must be parsed linear RGB array, got ${JSON.stringify(entry.color)}`);
  assert.ok(Math.abs(entry.color[0] - 1.0) < 1e-4, `linear R expected 1.0, got ${entry.color[0]}`);
  assert.ok(Math.abs(entry.color[1] - srgbToLinear(0x88 / 255)) < 1e-3, `linear G expected ~0.2462, got ${entry.color[1]}`);
  assert.ok(Math.abs(entry.color[2] - 0.0) < 1e-4, `linear B expected 0.0, got ${entry.color[2]}`);

  // 2. direction alias & explicit right preserved with right-handed orthonormal frame (cross(right, up) == dir)
  assert.deepEqual(entry.dir.map((v) => Math.round(v * 1000) / 1000), [1, 0, 0], 'direction alias must set dir=[1,0,0]');
  assert.ok(Array.isArray(entry.right), 'explicit right axis must be preserved on AreaLightEntry');
  assert.deepEqual(entry.right.map((v) => Math.round(v * 1000) / 1000), [0, 0, 1], 'right=[0,0,1] preserved');
  // cross([0,0,1], [0,-1,0]) = [1,0,0]
  const cx = entry.right[1] * entry.up[2] - entry.right[2] * entry.up[1];
  const cy = entry.right[2] * entry.up[0] - entry.right[0] * entry.up[2];
  const cz = entry.right[0] * entry.up[1] - entry.right[1] * entry.up[0];
  assert.ok(Math.hypot(cx - entry.dir[0], cy - entry.dir[1], cz - entry.dir[2]) < 1e-5, 'cross(right, up) must equal dir');
  assert.equal(entry.enabled, false);
  assert.equal(entry.range, 7.5);
  assert.equal(entry.twoSided, false);
  assert.equal(entry.castShadow, true);

  // 3. enabled: false MUST be skipped by packAreaLights!
  const disabledPack = packAreaLights([entry]);
  assert.equal(disabledPack.count, 0, 'enabled: false area light must not be emitted into GPU buffer');

  // 4. Direct un-normalized descriptor into packAreaLights must ALSO honour hex color, direction, right, range, twoSided!
  const rawPack = packAreaLights([
    {
      shape: 'rect',
      pos: [1, 2, 3],
      direction: [1, 0, 0],
      right: [0, 0, 1],
      color: '#ff8800',
      width: 2,
      height: 1,
      intensity: 10,
      range: 6,
      twoSided: true,
    },
  ]);
  assert.equal(rawPack.count, 1);
  assert.ok(Math.abs(rawPack.f32[4] - 1.0) < 1e-4 && Math.abs(rawPack.f32[5] - srgbToLinear(0x88 / 255)) < 1e-3 && rawPack.f32[6] < 1e-4,
    `packAreaLights must parse '#ff8800' to linear RGB, got [${rawPack.f32[4]}, ${rawPack.f32[5]}, ${rawPack.f32[6]}]`);
  assert.ok(Math.abs(rawPack.f32[8] - 0) < 1e-4 && Math.abs(rawPack.f32[9] - 0) < 1e-4 && Math.abs(rawPack.f32[10] - 1) < 1e-4,
    `packAreaLights must honour right=[0,0,1], got [${rawPack.f32[8]}, ${rawPack.f32[9]}, ${rawPack.f32[10]}]`);

  // 5. Surface UBO packer supports up to 64 lights in <= 16 KB guaranteed uniform buffer size
  assert.equal(typeof ltcMod.packSurfaceAreaLights, 'function', 'packSurfaceAreaLights must be exported');
  assert.equal(ltcMod.MAX_SURFACE_AREA_LIGHTS, 64, 'must support up to 64 surface area lights');
  assert.ok(ltcMod.SURFACE_AREA_LIGHTS_UNIFORM_BYTES <= 16384, `uniform block (${ltcMod.SURFACE_AREA_LIGHTS_UNIFORM_BYTES} B) must fit inside WebGPU 1.0 16 KB limit`);
  const many = Array.from({ length: 70 }, (_, k) => ({
    shape: k % 3 === 1 ? 'disk' : k % 3 === 2 ? 'tube' : 'rect',
    pos: [k, 3, 0],
    direction: [0, -1, 0],
    color: '#ff8800',
    intensity: 8,
    range: 12,
    twoSided: k % 2 === 0,
  }));
  const packed64 = ltcMod.packSurfaceAreaLights(many);
  assert.equal(packed64.count, 64, 'clamps to MAX_SURFACE_AREA_LIGHTS = 64');
  assert.equal(packed64.buffer.byteLength, ltcMod.SURFACE_AREA_LIGHTS_UNIFORM_BYTES);
});

test('7.1b (F1): exact Heitz horizon clipping gives exact 0 light on the underside of a table and respects twoSided & range', () => {
  // Verify CPU horizon-clipped LTC evaluator exists and matches exact geometry
  assert.equal(typeof ltcMod.evaluateAreaLightCpu, 'function', 'evaluateAreaLightCpu reference helper must be exported');
  const overhead = {
    shape: 'rect',
    pos: [0, 3, 0],
    dir: [0, -1, 0],
    width: 2,
    height: 2,
    color: [1, 1, 1],
    intensity: 10,
    twoSided: false,
  };

  // Tabletop facing UP (N = [0,1,0]) directly beneath the overhead panel -> strongly lit
  const topLit = ltcMod.evaluateAreaLightCpu(overhead, {
    pos: [0, 1, 0],
    normal: [0, 1, 0],
    view: [0, 0.707, 0.707],
    albedo: [0.8, 0.8, 0.8],
    roughness: 0.5,
    metallic: 0.0,
  });
  assert.ok(topLit[0] > 0.5, `tabletop should be strongly lit, got ${topLit[0]}`);

  // Underside of table facing DOWN (N = [0,-1,0]) below the overhead panel -> EXACT 0.0!
  const underLit = ltcMod.evaluateAreaLightCpu(overhead, {
    pos: [0, 0.9, 0],
    normal: [0, -1, 0],
    view: [0, -0.707, 0.707],
    albedo: [0.8, 0.8, 0.8],
    roughness: 0.5,
    metallic: 0.0,
  });
  assert.equal(underLit[0], 0, `underside of table MUST receive exact 0 light (R), got ${underLit[0]}`);
  assert.equal(underLit[1], 0, `underside of table MUST receive exact 0 light (G), got ${underLit[1]}`);
  assert.equal(underLit[2], 0, `underside of table MUST receive exact 0 light (B), got ${underLit[2]}`);

  // Even when twoSided: true on the panel, the underside of the table still faces AWAY from the panel -> EXACT 0.0!
  const underTwoSided = ltcMod.evaluateAreaLightCpu({ ...overhead, twoSided: true }, {
    pos: [0, 0.9, 0],
    normal: [0, -1, 0],
    view: [0, -0.707, 0.707],
    albedo: [0.8, 0.8, 0.8],
    roughness: 0.5,
    metallic: 0.0,
  });
  assert.equal(underTwoSided[0], 0, `underside of table must still receive 0 even with twoSided: true, got ${underTwoSided[0]}`);

  // Ceiling ABOVE the single-sided downward panel (facing down toward it) gets 0 when twoSided:false, >0 when twoSided:true!
  const ceilSingle = ltcMod.evaluateAreaLightCpu(overhead, {
    pos: [0, 4.5, 0],
    normal: [0, -1, 0],
    view: [0, -0.707, 0.707],
    albedo: [0.8, 0.8, 0.8],
    roughness: 0.5,
    metallic: 0.0,
  });
  const ceilDouble = ltcMod.evaluateAreaLightCpu({ ...overhead, twoSided: true }, {
    pos: [0, 4.5, 0],
    normal: [0, -1, 0],
    view: [0, -0.707, 0.707],
    albedo: [0.8, 0.8, 0.8],
    roughness: 0.5,
    metallic: 0.0,
  });
  assert.equal(ceilSingle[0], 0, 'surface behind single-sided panel must receive 0 light');
  assert.ok(ceilDouble[0] > 0.2, `surface behind twoSided:true panel must receive light, got ${ceilDouble[0]}`);

  // Range cutoff: surface beyond range receives exact 0 light
  const outOfRange = ltcMod.evaluateAreaLightCpu({ ...overhead, range: 1.5 }, {
    pos: [0, 1.0, 0],
    normal: [0, 1, 0],
    view: [0, 0.707, 0.707],
    albedo: [0.8, 0.8, 0.8],
    roughness: 0.5,
    metallic: 0.0,
  });
  assert.equal(outOfRange[0], 0, 'surface beyond range=1.5 (distance 2.0) must receive 0 light');

  // Material response: smooth gold metal vs rough matte dielectric respond differently!
  const goldMirror = ltcMod.evaluateAreaLightCpu(overhead, {
    pos: [0, 1.0, 0],
    normal: [0, 1, 0],
    view: [0, 1.0, 0],
    albedo: [1.0, 0.76, 0.33],
    roughness: 0.08,
    metallic: 1.0,
  });
  const roughMatte = ltcMod.evaluateAreaLightCpu(overhead, {
    pos: [0, 1.0, 0],
    normal: [0, 1, 0],
    view: [0, 1.0, 0],
    albedo: [0.5, 0.5, 0.5],
    roughness: 0.9,
    metallic: 0.0,
  });
  assert.ok(goldMirror[0] > goldMirror[2] * 2.0, `gold metal specular must be tinted by metallic F0, got ${JSON.stringify(goldMirror)}`);
  assert.ok(goldMirror[0] > roughMatte[0] * 1.5, `smooth metal reflecting panel head-on (${goldMirror[0]}) must beat rough matte (${roughMatte[0]})`);

  // WGSL surface injector MUST use horizon clipping (not unclipped ltcFormFactor) and compose with light-cookies + strands + SSSS!
  assert.equal(typeof ltcMod.injectAreaLightWgsl, 'function', 'injectAreaLightWgsl must be exported');
  const wgslLut = ltcMod.injectAreaLightWgsl(PBR_MESH_WGSL, true);
  assert.ok(wgslLut.includes('@group(3)@binding(9)var<uniform>u_areaLights'), 'surface WGSL binds u_areaLights at @group(3)@binding(9)');
  assert.ok(wgslLut.includes('@group(3)@binding(10)var t_ltcTable:texture_2d_array<f32>'), 'surface WGSL binds single packed t_ltcTable at @group(3)@binding(10)');
  assert.ok(!wgslLut.includes('@group(3)@binding(8)'), 'must reserve @group(3)@binding(8) for contact shadows');
  assert.ok(wgslLut.includes('ltcClipHorizon'), 'surface WGSL must perform upper-hemisphere horizon clipping');

  // Verify analytical fallback (no t_ltcTable) binds ONLY @binding(9)
  const wgslAnalytic = ltcMod.injectAreaLightWgsl(PBR_MESH_WGSL, false);
  assert.ok(wgslAnalytic.includes('@group(3)@binding(9)var<uniform>u_areaLights'), 'analytical fallback binds u_areaLights at @binding(9)');
  assert.ok(!wgslAnalytic.includes('t_ltcTable'), 'analytical fallback uses 0 extra sampled textures');

  // Verify exact patcher composition: light-cookies + strands + areaLights + SSSS
  const composed = injectSsssDiffWgsl(ltcMod.injectAreaLightWgsl(injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL)), true));
  assert.ok(composed.includes('evalLightExtMod(') && composed.includes('evalLightVis(') && composed.includes('evalSurfaceAreaLights(') && composed.includes('g4_thinBack'),
    'light-cookies, strand DOM, surface area lights, and SSSS must compose together');
});

test('7.1c (GPU): area lights run inside surface shader (0 post-area-lights pass), share 12 local shadow slots, and shed LUT on 16-slot overflow without dropping defineMaterial', async () => {
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, forceBaseline: true });
  await r.init(canvas(240, 160), { width: 240, height: 160 });

  const sc = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  sc.add('table', geom.bevelBox(3, 0.15, 3, 0.02), { color: '#888888', roughness: 0.7 }, { pos: [0, 1.0, 0] });
  sc.add('chrome', geom.sphere(0.4, 24, 16), { color: '#ffffff', roughness: 0.08, metallic: 1.0 }, { pos: [-0.8, 1.5, 0] });
  sc.add('floor', geom.plane(10, 10), { color: '#666666', roughness: 0.8 }, { pos: [0, 0, 0] });
  sc.addAreaLight({
    id: 'softbox',
    shape: 'rect',
    pos: [0, 3.0, 0],
    direction: [0, -1, 0],
    width: 2.0,
    height: 1.0,
    color: '#ff8800',
    intensity: 12,
    range: 10,
    twoSided: false,
    castShadow: true,
  });

  await r.setScene(sc);
  await settle(r, 2);

  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAM, 0.05, { force: true });
  assert.deepEqual(log.errors, [], `zero WebGPU validation errors: ${log.errors.join('; ')}`);

  // 1. ZERO post-area-lights overlay passes!
  const passLabels = new Set(log.calls.map((c) => c.pass?.label).filter(Boolean));
  assert.equal(passLabels.has('post-area-lights'), false, `must NOT emit legacy post-area-lights overlay pass (got: ${[...passLabels].join(', ')})`);

  // 2. Main surface draws bind @group(3) with u_areaLights (@binding(9)) and t_ltcTable (@binding(10))
  const surfDraws = log.calls.filter((c) => c.kind === 'drawIndexed' && (c.pass?.label === 'direct-opaque' || c.pass?.label === 'hdr-opaque'));
  assert.ok(surfDraws.length > 0, 'surface draws executed');
  const alDraw = surfDraws.find((c) => c.groups[3]?.entries?.some((e) => e.binding === 9) && c.groups[3]?.entries?.some((e) => e.binding === 10));
  assert.ok(alDraw, 'surface draw must bind @group(3) @binding(9) u_areaLights and @binding(10) t_ltcTable');
  assert.equal(r._pipes.layouts.mainScene.entries.filter((e) => e.texture).length, 12, 'mainScene keeps 12 sampled textures (leaving 3 free with 1 LTC table on 16-slot device)');

  // 3. Soft shadow uses 1 of the 12 existing local lamp shadow slices and caches when static!
  assert.equal(r.localShadowCount, 1, 'shadow-casting area light must claim 1 slice from the 12 local lamp shadow slots');
  const drawsBefore = r._shadowStats.localDraws;
  r.render(CAM, 0.07, { force: true });
  assert.equal(r._shadowStats.localDraws, drawsBefore, 'static area-light shadow slice must reuse cached shadow map (0 redraws)');

  // 4. §1.4 Rule 2: 4-texture defineMaterial on a strict 16-slot device MUST NOT drop the material shader!
  const fourTexMat = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 't0' }).xyz
      .add(f.sampleTexture(f.uv, { texture: 't1' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 't2' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 't3' }).xyz)
      .mul(0.25),
    roughness: 0.4,
  }), {
    id: 'four-tex-mat',
    textures: { t0: { dimension: '2d' }, t1: { dimension: '2d' }, t2: { dimension: '2d' }, t3: { dimension: '2d' } },
  });
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    sc.add('rich', geom.plane(1, 1), fourTexMat, { pos: [1.5, 1.1, 0] });
    await r.setScene(sc);
    await settle(r, 3);
  } finally {
    console.warn = origWarn;
  }
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAM, 0.1, { force: true });
  assert.deepEqual(log.errors, [], `zero WebGPU validation errors with 4-tex defineMaterial + area lights on 16-slot device: ${log.errors.join('; ')}`);
  const richField = [...r._pipes.fields.values()].find((f) => f.extTextures?.length === 4);
  assert.ok(richField && !richField.broken, '4-texture defineMaterial shader MUST NOT be dropped when area lights are active on a 16-slot device');
  const analyticDraw = log.calls.find((c) => c.kind === 'drawIndexed' && c.groups[2]?.entries?.length >= 4 && c.groups[3]?.entries?.some((e) => e.binding === 9) && !c.groups[3]?.entries?.some((e) => e.binding === 10));
  assert.ok(analyticDraw, '4-texture material must shed t_ltcTable (@binding(10)) and shade with analytical LTC (@binding(9) only)');
  assert.ok(warns.some((w) => /area light/i.test(w) && /table|lut|texture/i.test(w)), `shedding t_ltcTable must emit one clear warning, got: ${warns.join(' | ')}`);

  // 5. Coexistence with spot lamp shadow (sharing 12 local slots), water (0 extra textures), RTT/mirror, and clean OFF restore
  sc.addLight({ type: 'spot', pos: [-2, 3, 2], dir: [0.4, -1, -0.4], color: '#ffffff', intensity: 10, outerCone: 0.5, castShadow: true });
  sc.add('pond', geom.plane(4, 4), { layer: 'water', color: '#114466' }, { pos: [0, -0.5, 0] });
  await r.setScene(sc);
  await settle(r, 2);
  assert.equal(r.localShadowCount, 2, '1 spot lamp shadow + 1 area light shadow must share the 12 local shadow slots cleanly');
  const waterPipe = r._pipes.use('w');
  if (waterPipe) {
    assert.equal(r._pipes.group3LayoutOf(waterPipe), null, 'water pipeline must add 0 area-light @group(3) textures or buffers');
  }

  // RTT capture draws with surface area lights bound!
  const rttTex = r.device.createTexture({ size: [64, 64, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAM, 0.14, { force: true, targetTexture: rttTex });
  assert.deepEqual(log.errors, [], `zero WebGPU errors in RTT capture with area lights: ${log.errors.join('; ')}`);
  assert.ok(log.calls.some((c) => c.kind === 'drawIndexed' && c.groups[3]?.entries?.some((e) => e.binding === 9)), 'RTT / reflection capture must shade with surface area lights');
  rttTex.destroy();

  // Turning area lights OFF restores _areaLightsActive === false and 0 area shadow slots
  await r.setAreaLights([]);
  assert.equal(r._areaLightsActive, false, 'disabling area lights turns off surface area-light injection');
  assert.equal(r.localShadowCount, 1, 'disabling area lights frees its local shadow slot while preserving spot lamp shadow');

  r.dispose();
});

test('7.1d (WebGL 2): fallback warns once honestly when scene contains areaLights', () => {
  assert.ok(BACKEND_SUPPORT.areaLights, 'BACKEND_SUPPORT must declare areaLights');
  assert.equal(BACKEND_SUPPORT.areaLights[0], false, 'WebGL 2 does not draw areaLights');
  assert.equal(BACKEND_SUPPORT.areaLights[1], false, 'Software does not draw areaLights');
  const sc = createScene();
  sc.addAreaLight({ id: 'a0', pos: [0, 3, 0], width: 2, height: 1, intensity: 10 });
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    warnScene('webgl2', sc);
    warnScene('webgl2', sc);
  } finally {
    console.warn = origWarn;
  }
  const hits = warns.filter((w) => w.includes('areaLights'));
  assert.equal(hits.length, 1, `WebGL 2 must warn once about areaLights, got: ${warns.join(' | ')}`);
});
