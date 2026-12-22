import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { shadowSphere, sunAreas } from '../src/gpu/sun-shadow.mjs';
import {
  buildLeanDirectPbrWgsl,
  buildLeanShadowOpaqueWgsl,
  PBR_SHADING_INCLUDE_WGSL,
  traitBits,
} from '../src/gpu/pbr-include.mjs';
import { FRAME_UNIFORM_BYTES, PBR_MESH_WGSL, SHADOW_OPAQUE_WGSL, SHADOW_WGSL } from '../src/gpu/shaders-core.mjs';
import { SHADOW_CLIP_WGSL } from '../src/gpu/extra-shaders.mjs';
import { CDLOD_TERRAIN_SHADOW_WGSL, CDLOD_TERRAIN_WGSL } from '../src/gpu/terrain-cdlod.mjs';
import { MESHLET_SHADOW_WGSL } from '../src/meshlet/index.mjs';
import { cutoutWgsl } from '../src/meshlet/stats.mjs';
import { STRAND_MAIN_WGSL } from '../src/gpu/strands.mjs';
import { WATER_WGSL } from '../src/gpu/trans-shaders.mjs';
import { createGelatinReact } from '../src/react/index.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const CAM_LARGE = { pos: [0, 4, 12], target: [0, 1, 0], up: [0, 1, 0], fovY: 48 };

function makeLargeScene(envOpts = {}) {
  const scene = createScene({ preset: 'outdoor', sunElevation: 45, sunAzimuth: 35, shadowStrength: 1, ...envOpts });
  scene.add('ground', geom.plane(200, 200, 1, 1), { color: '#999999', roughness: 0.85 }, { pos: [0, 0, 0], castShadow: true });
  scene.add('nearBox', geom.bevelBox(1, 2, 1, 0.05, 1), { color: '#886644' }, { pos: [0, 1, 0], castShadow: true });
  scene.add('midBox', geom.bevelBox(2, 6, 2, 0.05, 1), { color: '#668844' }, { pos: [0, 3, -35], castShadow: true });
  scene.add('farA', geom.bevelBox(2, 12, 2, 0.05, 1), { color: '#777777' }, { pos: [-95, 6, -95], castShadow: true });
  scene.add('farB', geom.bevelBox(2, 12, 2, 0.05, 1), { color: '#777777' }, { pos: [95, 6, 95], castShadow: true });
  return scene;
}

function sunPassLabels(calls) {
  const labels = new Set();
  for (const c of calls) {
    if (c.pass?.label?.startsWith('sun-shadow-c')) labels.add(c.pass.label);
  }
  return [...labels].sort();
}

test('6.2: default remains 2 sun cascades with depth16unorm, 1664 B FrameUniforms, and cold startup shader < 9,000 chars', async () => {
  install();
  assert.equal(FRAME_UNIFORM_BYTES, 1664, 'FrameUniforms must remain 1,664 B');
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true });
  try {
    await r.init(canvas(320, 180));
    await r.setScene(makeLargeScene());
    await r.whenReady();
    assert.equal(r.getSunCascades(), 2, 'default sunCascades must stay 2 in 1.x');
    assert.equal(r.capabilities().shadowCascades, 2);
    assert.equal(r._sunShadow.depthOrArrayLayers ?? r._sunShadow.layers, 2);
    assert.equal(r._sunShadow.format, 'depth16unorm');
    log.calls.length = 0;
    log.errors.length = 0;
    r.render(CAM_LARGE, 0.1, { force: true });
    assert.deepEqual(log.errors, []);
    assert.equal(r.activeSunCascades, 2);
    assert.deepEqual(sunPassLabels(log.calls), ['sun-shadow-c0', 'sun-shadow-c1']);
    const f = new Float32Array(r._frameBuffer.mem.buffer);
    assert.equal(f[388], 0, 'default 2-cascade mode keeps shadowExtra.x = 0');
  } finally {
    r.dispose();
  }

  const cold = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(cold.length < 9000, `cold startup shader must stay < 9,000 chars, got ${cold.length}`);
});

test('6.2: opt-in sunCascades: 3 and 4 allocate 3/4 depth16unorm layers, pack reserved 1664 B slots, draw cleanly with lamps, and report 128 MiB at 4x4096', async () => {
  install();
  for (const count of [3, 4]) {
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true, sunCascades: count });
    try {
      await r.init(canvas(320, 180));
      const scene = makeLargeScene();
      await r.setScene(scene);
      r.setLights([{ type: 'spot', pos: [0, 6, 4], dir: [0, -1, -0.4], range: 20, intensity: 40, outerCone: 0.6, castShadow: true }]);
      r.render(CAM_LARGE, 0.05, { force: true });
      await r.whenReady();
      r.invalidateSunShadow();

      assert.equal(r.getSunCascades(), count);
      assert.equal(r.capabilities().shadowCascades, count);
      assert.equal(r._sunShadow.depthOrArrayLayers ?? r._sunShadow.layers, count);
      assert.equal(r._sunShadow.format, 'depth16unorm');

      log.calls.length = 0;
      log.errors.length = 0;
      r.render(CAM_LARGE, 0.1, { force: true });
      assert.deepEqual(log.errors, [], `zero GPU errors with sunCascades=${count}: ${log.errors.join('; ')}`);
      assert.equal(r.activeSunCascades, count);
      assert.equal(r.getTelemetry().shadowCascades, count);

      const expectedPasses = Array.from({ length: count }, (_, i) => `sun-shadow-c${i}`);
      assert.deepEqual(sunPassLabels(log.calls), expectedPasses, `all ${count} sun cascades must render`);
      assert.ok(log.calls.some((c) => c.pass?.label === 'local-shadow-0'), 'local lamp shadow pass must still render cleanly alongside 4 sun cascades');

      const f = new Float32Array(r._frameBuffer.mem.buffer);
      const split0 = f[288], fade0 = f[291];
      const split1 = f[388], fade1 = f[389], split2 = f[390], fade2 = f[391];
      const nb0 = f[125], nb1 = f[289], nb2 = f[392], db2 = f[393], nb3 = f[394], db3 = f[395];

      assert.ok(split0 > 0 && split0 < 1e8, `split0 finite (${split0})`);
      assert.ok(split1 > split0 && split1 < 1e8, `split1 (${split1}) must exceed split0 (${split0})`);
      assert.ok(fade0 > 0 && fade1 > 0, `positive blend bands (${fade0}, ${fade1})`);
      assert.ok(split1 - fade1 >= split0 - 1e-4, `blend band 1..2 must not overlap band 0..1 (${split1 - fade1} vs ${split0})`);
      assert.ok(nb2 > nb1 && nb1 > nb0 && db2 > 0, `per-cascade scaled biases strictly grow (${nb0}, ${nb1}, ${nb2}; db2=${db2})`);
      // shadowViewProj2 must be populated (non-zero matrix)
      assert.ok(f.slice(356, 372).some((v) => Math.abs(v) > 1e-6), 'shadowViewProj2 must be packed in reserved f[356..371]');

      if (count === 3) {
        assert.ok(split2 >= 1e8, `3-cascade mode sets split2 >= 1e8, got ${split2}`);
      } else {
        assert.ok(split2 > split1 && split2 < 1e8, `split2 (${split2}) must exceed split1 (${split1})`);
        assert.ok(fade2 > 0 && split2 - fade2 >= split1 - 1e-4, `blend band 2..3 must be clean (${split2 - fade2} vs ${split1})`);
        assert.ok(nb3 > nb2 && db3 > 0, `cascade 3 scaled biases populated (${nb3}, ${db3})`);
        assert.ok(f.slice(372, 388).some((v) => Math.abs(v) > 1e-6), 'shadowViewProj3 must be packed in reserved f[372..387]');
      }

      // Author shadowNormalBias overrides all cascades including 2 and 3
      r.setEnvironment({ shadowNormalBias: 0.031 });
      r.render(CAM_LARGE, 0.2, { force: true });
      const fo = new Float32Array(r._frameBuffer.mem.buffer);
      assert.ok(Math.abs(fo[125] - 0.031) < 1e-6 && Math.abs(fo[289] - 0.031) < 1e-6 && Math.abs(fo[392] - 0.031) < 1e-6);
      if (count === 4) assert.ok(Math.abs(fo[394] - 0.031) < 1e-6);
    } finally {
      r.dispose();
    }
  }

  // Runtime setSunCascades(4) reallocates texture cleanly and 4x4096 reports 128 MiB
  const r4k = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true, shadowSize: 4096, sunCascades: 2 });
  try {
    await r4k.init(canvas(320, 180));
    await r4k.setScene(makeLargeScene());
    await r4k.whenReady();
    assert.equal(r4k._sunShadow.depthOrArrayLayers ?? r4k._sunShadow.layers, 2);
    assert.equal(r4k.setSunCascades(4), 4);
    assert.equal(r4k._sunShadow.depthOrArrayLayers ?? r4k._sunShadow.layers, 4);
    assert.equal(r4k._sunShadow.width, 4096);
    assert.equal(r4k._sunShadow.format, 'depth16unorm');
    const tel = r4k.getTelemetry();
    assert.ok(Math.abs(tel.vramBreakdownMB.shadows - 128) < 0.05, `4 x 4096 x 16-bit shadow maps must report 128 MiB, got ${tel.vramBreakdownMB.shadows}`);
  } finally {
    r4k.dispose();
  }
});

test('6.2: explicit shadowBounds keeps exact caller maps and small scenes keep single-cascade shortcut even with sunCascades: 4', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true, sunCascades: 4 });
  try {
    await r.init(canvas(320, 180));

    // 1. Explicit single shadowBounds -> stays 1 cascade
    const drawn = [];
    const origDrawShadow = r._drawShadow.bind(r);
    r._drawShadow = (enc, slot, ...rest) => { drawn.push(slot); return origDrawShadow(enc, slot, ...rest); };

    await r.setScene(makeLargeScene({ shadowBounds: { center: [0, 0, 0], radius: 24 } }));
    await r.whenReady();
    drawn.length = 0;
    r.render(CAM_LARGE, 0.1, { force: true });
    assert.equal(r.activeSunCascades, 1, 'explicit shadowBounds must keep exact 1-map layout');
    assert.deepEqual(drawn, [0]);
    assert.equal(r._fF[288], 1e9);
    assert.equal(r._fF[388], 0);

    // 2. Explicit shadowBounds + landscape -> stays exact 2-map layout
    const landscape = { center: [0, 0, 0], radius: 400, back: 500, near: 1, far: 1000 };
    r.setEnvironment({ shadowBounds: { center: [0, 0, 0], radius: 24, focus: [0, 0, 18], landscape } });
    drawn.length = 0;
    r.render(CAM_LARGE, 0.2, { force: true });
    assert.equal(r.activeSunCascades, 2, 'explicit shadowBounds.landscape must keep exact 2-map layout');
    assert.deepEqual(drawn, [0, 1]);
    assert.equal(r._fF[288], -400);
    assert.equal(r._fF[388], 0);

    // 3. Small scene (automatic bounds) -> keeps single-cascade shortcut even when sunCascades: 4
    const small = createScene({ preset: 'outdoor', shadowStrength: 1 });
    small.add('floor', geom.plane(6, 6, 1, 1), { color: '#aaa' }, { pos: [0, 0, 0], castShadow: true });
    small.add('cube', geom.bevelBox(1, 1, 1, 0.05, 1), { color: '#888' }, { pos: [0, 0.5, 0], castShadow: true });
    await r.setScene(small);
    await r.whenReady();
    drawn.length = 0;
    r.render({ pos: [0, 2, 6], target: [0, 0.5, 0], up: [0, 1, 0] }, 0.3, { force: true });
    assert.equal(r.activeSunCascades, 1, 'small scene must keep single-cascade shortcut even with sunCascades: 4');
    assert.deepEqual(drawn, [0]);
    assert.equal(r._fF[288], 1e9);
  } finally {
    r.dispose();
  }
});

test('6.2: sunAreas geometry covers every join band, solar angular radius is 0.2665 deg (0.533 deg wide), and React forwards sunCascades', () => {
  const sph = shadowSphere({ lo: [-100, 0, -100], hi: [100, 15, 100] });
  for (const sr of [0, 0.5, 1, 20, 200]) {
    for (const c of [3, 4]) {
      const a = sunAreas(sph, [0, 4, 12], [0, 1, 0], sr, { cascades: c });
      assert.equal(a.length, c, `shadowRange=${sr} cascades=${c}`);
      for (let k = 1; k < c; k++) {
        assert.ok(a[k].radius > a[k - 1].radius, `sr=${sr} c=${c}: cascade ${k} radius must exceed cascade ${k - 1}`);
      }
      for (let k = 0; k < c - 1; k++) {
        assert.ok(a[k].split > 0 && a[k].fade > 0, `sr=${sr} c=${c}: cascade ${k} must expose positive split & fade`);
        if (k > 0) {
          assert.ok(a[k].split > a[k - 1].split, `sr=${sr} c=${c}: cascade splits must strictly advance`);
          assert.ok(a[k].split - a[k].fade >= a[k - 1].split - 1e-4, `sr=${sr} c=${c}: join band ${k} must not overlap join band ${k - 1}`);
          assert.ok(a[k].ahead - a[k].radius <= a[k - 1].split - a[k - 1].fade + 1e-4, `sr=${sr} c=${c}: cascade ${k} must cover cascade ${k - 1} blend band`);
        }
      }
    }
  }

  // Physical sun angular radius: tan(0.2665 deg) = 0.0046513...
  const expectedTan = Math.tan(0.2665 * Math.PI / 180);
  const m = PBR_SHADING_INCLUDE_WGSL.match(/(\d*\.00465\d*)\s*\*\s*metres/);
  assert.ok(m, 'PBR_SHADING_INCLUDE_WGSL must compute solar penumbra from sun angular radius 0.2665 deg (0.533 deg diameter)');
  assert.ok(Math.abs(Number(m[1]) - expectedTan) < 1e-5, `expected tan(0.2665 deg) ~ ${expectedTan.toFixed(7)}, got ${m[1]}`);
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('max(tx,fs*clamp('), 'default 2-cascade penumbra expression must remain intact');
  // #991 regressions: solar penumbra must run across cascades 1..3 when opt-in sunCascades > 2 (no jump at c0->c1) with 8*tx search radius,
  // and water/strands must stop at layer 0 when single-cascade mode (shadowCascade.x >= 1e8) is active.
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('if(ly>0&&!solarPen){return sPcf4('), 'sPcf must run solar penumbra across cascades 1..3 when solarPen is active');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('let sr=select(fs*1.5,8.,u_frame.shadowExtra.x>0.)*tx;'), 'solar penumbra blocker search radius must match 8*tx cap');
  assert.ok(WATER_WGSL.includes('if(i0||u_frame.shadowCascade.x>=1e8){'), 'wSh must not sample unrendered layer 1 in single-cascade mode');
  assert.ok(STRAND_MAIN_WGSL.includes('if(i0||u_frame.shadowCascade.x>=1e8){'), 'strandSunSh must not sample unrendered layer 1 in single-cascade mode');

  // React GelatinCanvas forwards sunCascades without leaking onto <div>
  const react = {
    createElement: (type, props, ...children) => ({ type, props: props ?? {}, children }),
    useState: (init) => [typeof init === 'function' ? init() : init, () => {}],
    useRef: (init) => ({ current: init }),
    useEffect: () => {},
  };
  const { GelatinCanvas } = createGelatinReact(react);
  const origDoc = globalThis.document;
  globalThis.document = {};
  try {
    const el = GelatinCanvas({ sunCascades: 4, scene: { objects: [] }, mount: async () => ({}) });
    assert.equal(Object.hasOwn(el.props, 'sunCascades'), false, 'sunCascades must not leak onto DOM <div>');
  } finally {
    globalThis.document = origDoc;
  }

  // WebGL 2 stays on its single sun map and warns once when sunCascades > 2 is requested
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    const glr = new WebGl2FallbackRenderer(null, { sunCascades: 4 });
    assert.equal(glr.getSunCascades(), 1);
    assert.equal(glr.setSunCascades(4), 1);
    assert.equal(warns.filter((w) => /sunCascades/.test(w)).length, 1, 'WebGL 2 should warn once for sunCascades > 2');
  } finally {
    console.warn = origWarn;
  }
});

test('6.2: live Rust Naga 31.0.1 validates all 2/3/4-cascade WGSL shaders', async () => {
  const baseTraits = traitBits({ SKY: 1, SHADOW: 1 });
  const cold2 = buildLeanDirectPbrWgsl(baseTraits, false, { simpleMat: true, agxOnly: true });
  const lean4 = buildLeanDirectPbrWgsl(baseTraits, false, { simpleMat: true, agxOnly: true, multiCascade: true });
  const leanSh = buildLeanShadowOpaqueWgsl();
  assert.ok(cold2.length < 9000, `cold 2-cascade startup shader must stay < 9,000 chars, got ${cold2.length}`);
  assert.ok(lean4.includes('shadowViewProj2') && lean4.includes('shadowViewProj3'), '4-cascade lean shader must reference shadowViewProj2/3');

  const bridgePath = [
    resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
    resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  ].find((p) => fs.existsSync(p));
  if (!bridgePath) return;
  const { validateWgsl } = await import(pathToFileURL(bridgePath).href);
  for (const [label, wgsl] of [
    ['coldLeanPbr2', cold2],
    ['leanPbr4', lean4],
    ['leanShadow', leanSh],
    ['PBR_MESH_WGSL', PBR_MESH_WGSL],
    ['SHADOW_OPAQUE_WGSL', SHADOW_OPAQUE_WGSL],
    ['SHADOW_WGSL', SHADOW_WGSL],
    ['SHADOW_CLIP_WGSL', SHADOW_CLIP_WGSL],
    ['CDLOD_TERRAIN_WGSL', CDLOD_TERRAIN_WGSL],
    ['CDLOD_TERRAIN_SHADOW_WGSL', CDLOD_TERRAIN_SHADOW_WGSL],
    ['MESHLET_SHADOW_WGSL', MESHLET_SHADOW_WGSL],
    ['MESHLET_CUTOUT_SHADOW_WGSL', cutoutWgsl(0)],
    ['STRAND_MAIN_WGSL', STRAND_MAIN_WGSL],
    ['WATER_WGSL', WATER_WGSL],
  ]) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error ?? JSON.stringify(res)}`);
  }
});
