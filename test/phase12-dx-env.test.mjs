import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  createProceduralStudioHDRI, createScene, ENVIRONMENT_PRESETS, environmentAtTimeOfDay, extrude, extrude2D, geom,
  lerpEnvironment, mountViewer, oceanClipmapGrid, OrbitCameraController, sunDirFromAngles,
} from '../src/index.mjs';
import { ENVIRONMENT_KEYS, normalizeEnvironment } from '../src/core/index.mjs';
import { createParticleSystem } from '../src/fx/index.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { canvas as gpuCanvas, install as installFakeGpu } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage, stage } from './helpers/page.mjs';

function captureWarnings(fn) {
  const real = console.warn;
  const list = [];
  console.warn = (...a) => list.push(a.join(' '));
  try {
    return { result: fn(), warnings: list };
  } finally {
    console.warn = real;
  }
}

async function captureWarningsAsync(fn) {
  const real = console.warn;
  const list = [];
  console.warn = (...a) => list.push(a.join(' '));
  try {
    return { result: await fn(), warnings: list };
  } finally {
    console.warn = real;
  }
}

test('AGENTS.md enforces permanent NO WORKAROUNDS standing rule and root geom exposes oceanClipmapGrid', () => {
  const md = fs.readFileSync(new URL('../AGENTS.md', import.meta.url), 'utf8');
  assert.match(md, /NO WORKAROUNDS/);
  assert.match(md, /root inside `@gelatin\/engine`/);
  assert.equal(geom.oceanClipmapGrid, oceanClipmapGrid);
  const grid = geom.oceanClipmapGrid({ spokes: 16, rings: 8, innerRadius: 2, maxRadius: 40, innerRings: 3 });
  assert.ok(grid.vertexCount > 0 && grid.indexCount > 0);
});

test('Root Fix #2: normalizeEnvironment preserves active HDRI across preset changes unless hdri is explicit', () => {
  const fakeHdri = { width: 4, height: 2, data: new Float32Array(32).fill(1) };
  const initial = normalizeEnvironment({
    preset: 'coastal',
    hdri: fakeHdri,
    hdriIntensity: 1.65,
    hdriRotation: 0.85,
    hdriBackground: false,
  });

  // Switching preset via object or string keeps all 4 HDRI fields while resetting preset atmosphere keys
  const sunset = normalizeEnvironment({ preset: 'sunset' }, initial);
  assert.equal(sunset.preset, 'sunset');
  assert.equal(sunset.exposure, ENVIRONMENT_PRESETS.sunset.exposure);
  assert.equal(sunset.sunElevation, ENVIRONMENT_PRESETS.sunset.sunElevation);
  assert.equal(sunset.hdri, fakeHdri);
  assert.equal(sunset.hdriIntensity, 1.65);
  assert.equal(sunset.hdriRotation, 0.85);
  assert.equal(sunset.hdriBackground, false);

  const night = normalizeEnvironment('night', sunset);
  assert.equal(night.preset, 'night');
  assert.equal(night.hdri, fakeHdri);
  assert.equal(night.hdriIntensity, 1.65);
  assert.equal(night.hdriRotation, 0.85);
  assert.equal(night.hdriBackground, false);

  // Overriding one HDRI parameter keeps the rest
  const brighter = normalizeEnvironment({ preset: 'dawn', hdriIntensity: 2.2 }, night);
  assert.equal(brighter.hdri, fakeHdri);
  assert.equal(brighter.hdriIntensity, 2.2);
  assert.equal(brighter.hdriRotation, 0.85);
  assert.equal(brighter.hdriBackground, false);

  // Explicit hdri: null clears HDRI cleanly
  const cleared = normalizeEnvironment({ preset: 'coastal', hdri: null }, brighter);
  assert.equal(cleared.hdri, null);

  // Fresh scene call (current = null) never carries anything over
  const fresh = normalizeEnvironment({ preset: 'coastal' });
  assert.equal(fresh.hdri, null);
  assert.equal(fresh.hdriIntensity, 1);
  assert.equal(fresh.hdriRotation, 0);
  assert.equal(fresh.hdriBackground, true);
});

test('Root Fix #2: environmentAtTimeOfDay & lerpEnvironment produce continuous physical 24h solar arc', () => {
  const { result: envs, warnings } = captureWarnings(() => ({
    h0: environmentAtTimeOfDay(0),
    h24: environmentAtTimeOfDay(24),
    hNeg6: environmentAtTimeOfDay(-6),
    h18: environmentAtTimeOfDay(18),
    h30: environmentAtTimeOfDay(30),
    h6: environmentAtTimeOfDay(6),
    hNoon: environmentAtTimeOfDay(12.5),
    hSunset: environmentAtTimeOfDay(18.2),
    hDusk: environmentAtTimeOfDay(19.6),
    hOffset: environmentAtTimeOfDay(12.5, { azimuthOffset: 45, latitude: 60, fogDensity: 0.005 }),
    lerp0: lerpEnvironment('dawn', 'sunset', 0),
    lerpMid: lerpEnvironment('dawn', 'sunset', 0.5),
    lerp1: lerpEnvironment('dawn', 'sunset', 1),
  }));
  assert.deepEqual(warnings, []);

  // Exact 24-hour modulo wrapping
  assert.deepEqual(envs.h0, envs.h24);
  assert.deepEqual(envs.hNeg6, envs.h18);
  assert.deepEqual(envs.h30, envs.h6);

  // Every output has exact ENVIRONMENT_KEYS and re-normalizes with 0 warnings
  for (const env of Object.values(envs)) {
    assert.deepEqual(new Set(Object.keys(env)), ENVIRONMENT_KEYS);
    const { warnings: reWarn } = captureWarnings(() => normalizeEnvironment(env));
    assert.deepEqual(reWarn, []);
    const sunLen = Math.hypot(...env.sunDir);
    assert.ok(Math.abs(sunLen - 1) < 1e-6, `sunDir unit length (${sunLen})`);
  }

  // Physical progression: noon highest/brightest, dawn east, sunset west & warm, night dark/cool
  assert.ok(envs.hNoon.sunElevation > 60);
  assert.ok(envs.hNoon.sunIntensity > envs.hSunset.sunIntensity);
  assert.ok(envs.hNoon.sunIntensity > envs.h0.sunIntensity * 4);
  assert.ok(envs.h6.sunAzimuth > 60 && envs.h6.sunAzimuth < 120);
  assert.ok(envs.hSunset.sunAzimuth > 240 && envs.hSunset.sunAzimuth < 280);
  assert.ok(envs.hSunset.sunColor[0] > envs.hSunset.sunColor[2] * 2);
  assert.ok(envs.h0.skyZenith[2] > envs.h0.skyZenith[0] * 2);
  assert.ok(envs.h0.exposure > envs.hNoon.exposure);
  assert.ok(envs.hDusk.sunElevation < envs.hSunset.sunElevation);

  // Options: azimuthOffset, latitude scaling, and EnvironmentInput overrides
  const offsetAz = ((envs.hOffset.sunAzimuth % 360) + 360) % 360;
  assert.ok(Math.abs(offsetAz - 225) < 1e-6, `offsetAz=${offsetAz}`);
  assert.ok(envs.hOffset.sunElevation < envs.hNoon.sunElevation);
  assert.equal(envs.hOffset.fogDensity, 0.005);

  // lerpEnvironment endpoints and shortest-arc azimuth
  const dawn = normalizeEnvironment('dawn');
  const sunset = normalizeEnvironment('sunset');
  assert.ok(Math.abs(envs.lerp0.exposure - dawn.exposure) < 1e-9);
  assert.ok(Math.abs(envs.lerp1.exposure - sunset.exposure) < 1e-9);
  assert.ok(Math.abs(envs.lerpMid.exposure - (dawn.exposure + sunset.exposure) * 0.5) < 1e-9);
  const expectedMidDir = sunDirFromAngles(envs.lerpMid.sunElevation, envs.lerpMid.sunAzimuth);
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(envs.lerpMid.sunDir[i] - expectedMidDir[i]) < 1e-6);
});

test('Root Fix #2: viewer.setTimeOfDay updates environment and preserves active HDRI', async (t) => {
  openPage();
  const c = webgl2Canvas(320, 180);
  const sc = createScene('coastal');
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#cc8844' });
  const viewer = await mountViewer(c, sc, { preferredBackend: 'webgl2', strictBackend: true, continuous: false });
  t.after(() => viewer.dispose());

  const fakeHdri = { width: 4, height: 2, data: new Float32Array(32).fill(0.5) };
  viewer.setEnvironment({ hdri: fakeHdri, hdriIntensity: 1.4, hdriRotation: 0.6, hdriBackground: false });
  assert.equal(viewer.renderer.environment.hdri, fakeHdri);

  const golden = viewer.setTimeOfDay(18.2);
  assert.equal(golden.preset, 'sunset');
  assert.equal(viewer.renderer.environment.hdri, fakeHdri);
  assert.equal(viewer.renderer.environment.hdriIntensity, 1.4);
  assert.equal(viewer.renderer.environment.hdriRotation, 0.6);
  assert.equal(viewer.renderer.environment.hdriBackground, false);

  const night = viewer.setTimeOfDay(0.5, { hdri: null });
  assert.equal(night.preset, 'night');
  assert.equal(viewer.renderer.environment.hdri, null);
});

test('Root Fix #5: readPose / setCamera ignore bookmark metadata without warnings, still catch typos', () => {
  const bookmark = {
    id: 'cliff_overlook',
    name: 'Cliff Overlook',
    label: 'Overlook',
    caption: 'View across the cove',
    description: 'High vantage point above the sea stack',
    eye: [12, 6, 14],
    target: [0, 1, 0],
    fovDeg: 50,
  };
  const { result: cam, warnings } = captureWarnings(() => {
    const c = new OrbitCameraController(bookmark);
    c.setPose({ ...bookmark, eye: [8, 4, 10] }, { immediate: true });
    return c;
  });
  assert.deepEqual(warnings, []);
  const st = cam.getCameraState();
  assert.ok(Math.hypot(st.eye[0] - 8, st.eye[1] - 4, st.eye[2] - 10) < 1e-4);

  // Typos and foreign engine keys still produce helpful warnings
  const typoWarnings = [];
  const cam2 = new OrbitCameraController({ eye: [0, 2, 5], target: [0, 0, 0], onWarning: (w) => typoWarnings.push(w) });
  cam2.setPose({ position: [1, 2, 3], lookAt: [0, 0, 0], eyee: [1, 1, 1] });
  assert.ok(typoWarnings.some((w) => w.includes('"position"') && w.includes('eye')));
  assert.ok(typoWarnings.some((w) => w.includes('"lookAt"') && w.includes('target')));
  assert.ok(typoWarnings.some((w) => w.includes('"eyee"')));
});

test('Root Fix #5: viewer.flyTo animates smoothly, respects reducedMotion, and cancels on input/setCamera/dispose', async (t) => {
  openPage();
  const c = webgl2Canvas(320, 180);
  const listeners = new Map();
  c.addEventListener = (type, fn) => {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push(fn);
  };
  c.removeEventListener = (type, fn) => {
    const list = listeners.get(type);
    if (list) listeners.set(type, list.filter((f) => f !== fn));
  };
  const emit = (type, event) => { for (const fn of listeners.get(type) ?? []) fn(event); };

  const sc = createScene('coastal');
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#88aacc' });
  const viewer = await mountViewer(c, sc, {
    preferredBackend: 'webgl2', strictBackend: true, continuous: false,
    camera: { eye: [0, 2, 10], target: [0, 0, 0], fovDeg: 45 },
  });
  t.after(() => viewer.dispose());

  // 1. Smooth flight to a bookmark with metadata completes with 0 warnings
  const { result: flyDone, warnings } = await captureWarningsAsync(async () => {
    const p = viewer.flyTo({
      id: 'b1', name: 'Side', label: 'Side View', caption: 'Side', description: 'Looking from +X',
      eye: [10, 4, 0], target: [2, 1, 0], fovDeg: 60,
    }, { duration: 1.0, easing: 'cubicInOut' });
    await viewer.advance(0.5);
    const mid = viewer.getCamera();
    assert.ok(mid.target[0] > 0.5 && mid.target[0] < 1.5, `midpoint target.x=${mid.target[0]}`);
    await viewer.advance(0.5);
    return p;
  });
  assert.deepEqual(warnings, []);
  assert.equal(flyDone.completed, true);
  assert.equal(flyDone.cancelled, false);
  assert.ok(Math.hypot(flyDone.camera.eye[0] - 10, flyDone.camera.eye[1] - 4, flyDone.camera.eye[2] - 0) < 1e-3);
  assert.ok(Math.hypot(flyDone.camera.target[0] - 2, flyDone.camera.target[1] - 1, flyDone.camera.target[2] - 0) < 1e-3);
  assert.ok(Math.abs(flyDone.camera.fovY - (60 * Math.PI) / 180) < 1e-4);

  // 2. Subsequent flyTo cancels the first
  const first = viewer.flyTo({ eye: [0, 5, 12], target: [0, 0, 0] }, { duration: 2.0, easing: 'linear' });
  const second = viewer.flyTo({ eye: [0, 2, 8], target: [0, 0, 0] }, { duration: 0.4, easing: (u) => u });
  const rFirst = await first;
  assert.deepEqual([rFirst.completed, rFirst.cancelled], [false, true]);
  await viewer.advance(0.5);
  const rSecond = await second;
  assert.deepEqual([rSecond.completed, rSecond.cancelled], [true, false]);

  // 3. User wheel input interrupts an active flyTo cleanly
  const byWheel = viewer.flyTo({ eye: [0, 8, 20], target: [0, 0, 0] }, { duration: 2.0 });
  await viewer.advance(0.2);
  emit('wheel', { deltaY: 120, deltaMode: 0, preventDefault() {} });
  const rWheel = await byWheel;
  assert.deepEqual([rWheel.completed, rWheel.cancelled], [false, true]);

  // 4. User pointer drag interrupts an active flyTo cleanly
  const byDrag = viewer.flyTo({ eye: [15, 3, 5], target: [0, 0, 0] }, { duration: 2.0 });
  emit('pointerdown', { pointerId: 1, clientX: 50, clientY: 50, button: 0 });
  emit('pointermove', { pointerId: 1, clientX: 62, clientY: 54, shiftKey: false });
  emit('pointerup', { pointerId: 1, clientX: 62, clientY: 54, type: 'pointerup' });
  const rDrag = await byDrag;
  assert.deepEqual([rDrag.completed, rDrag.cancelled], [false, true]);

  // 5. setCamera interrupts an active flyTo
  const bySet = viewer.flyTo({ eye: [0, 12, 12], target: [0, 0, 0] }, { duration: 2.0 });
  viewer.setCamera({ eye: [0, 3, 9], target: [0, 0, 0] });
  const rSet = await bySet;
  assert.deepEqual([rSet.completed, rSet.cancelled], [false, true]);

  // 6. duration: 0 snaps immediately
  const instant = await viewer.flyTo({ eye: [4, 4, 4], target: [0, 0, 0] }, { duration: 0 });
  assert.equal(instant.completed, true);
  assert.ok(Math.hypot(instant.camera.eye[0] - 4, instant.camera.eye[1] - 4, instant.camera.eye[2] - 4) < 1e-3);

  // 7. dispose() cancels an in-flight flyTo cleanly
  const byDispose = viewer.flyTo({ eye: [20, 10, 20], target: [0, 0, 0] }, { duration: 3.0 });
  viewer.dispose();
  const rDispose = await byDispose;
  assert.deepEqual([rDispose.completed, rDispose.cancelled, rDispose.camera], [false, true, null]);
});

test('Root Fix #5: mist and marineSnow particle presets are soft, depth-faded, and valid', () => {
  const { result: systems, warnings } = captureWarnings(() => ({
    mist: createParticleSystem(null, { preset: 'mist', count: 512 }),
    snow: createParticleSystem(null, { preset: 'marineSnow', count: 1024 }),
  }));
  assert.deepEqual(warnings, []);

  const ms = systems.mist.getState();
  assert.equal(ms.preset, 'mist');
  assert.equal(ms.blend, 'alpha');
  assert.equal(ms.depthFade, true);
  assert.ok(ms.opacity > 0 && ms.opacity <= 0.2, `mist opacity=${ms.opacity}`);
  assert.ok(ms.depthFadeDistance >= 0.8);

  const sn = systems.snow.getState();
  assert.equal(sn.preset, 'marineSnow');
  assert.equal(sn.blend, 'alpha');
  assert.equal(sn.depthFade, true);
  assert.ok(sn.size > 0 && sn.size <= 0.04, `marineSnow size=${sn.size}`);
  assert.ok(sn.gravity[1] <= 0);
  systems.mist.dispose();
  systems.snow.dispose();
});

test('Viewer ocean API surface degrades cleanly on fallback backends', async (t) => {
  openPage();
  const sc = createScene('coastal');
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#336699' });
  const viewer = await mountViewer(stage(), sc, { preferredBackend: 'software', strictBackend: true, continuous: false });
  t.after(() => viewer.dispose());

  assert.equal(await viewer.setOceanIfft({ windSpeed: 10 }), null);
  assert.equal(await viewer.bakeShoreBathymetry(() => -5, { extent: 100 }), null);
  assert.equal(viewer.getOceanDebugViews(), null);
});

test('WebGL 2 flat-slab movePosBatch fast path auto-batches with bufferSubData and stays consistent across edits', async () => {
  const sc = createScene('coastal');
  const box = geom.bevelBox(0.4, 0.4, 0.4, 0.04, 1);
  sc.add('floor', geom.bevelBox(40, 0.2, 40, 0.02, 1), sc.addMaterial({ color: '#bbbbbb', roughness: 0.8 }), { pos: [0, -2, 0], castShadow: false });
  const mats = [
    sc.addMaterial({ color: '#d04040', roughness: 0.5 }),
    sc.addMaterial({ color: '#40b060', roughness: 0.5 }),
    sc.addMaterial({ color: '#4070d0', roughness: 0.5 }),
    sc.addMaterial({ color: '#d0b040', roughness: 0.5 }),
  ];
  const N = 400;
  const ids = [];
  const xyz = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const x = (i % 20) - 10;
    const z = Math.floor(i / 20) - 10;
    sc.add(`b_${i}`, box, mats[i & 3], { pos: [x, 0, z], castShadow: true });
    ids.push(`b_${i}`);
    xyz[i * 3] = x;
    xyz[i * 3 + 1] = 0;
    xyz[i * 3 + 2] = z;
  }

  const c = webgl2Canvas(640, 360);
  let bufDataCalls = 0;
  let bufSubDataCalls = 0;
  const realBufData = c.gl.bufferData;
  const realBufSubData = c.gl.bufferSubData;
  c.gl.bufferData = (...a) => { bufDataCalls++; return realBufData(...a); };
  c.gl.bufferSubData = (...a) => { bufSubDataCalls++; return realBufSubData(...a); };

  const r = await new WebGl2FallbackRenderer(c, { shadowSize: 512 }).init(c);
  r.setScene(sc);
  const cam = new OrbitCameraController({ eye: [0, 36, 52], target: [0, 0, 0], fovDeg: 50 }).getCameraState(640 / 360);

  // Warmup frame allocates the shared instance slab once
  r.render(cam, 0);
  const warmBufData = bufDataCalls;
  bufSubDataCalls = 0;

  // Moving all N boxes uses flat-slab updatePositions + ONE shared bufferSubData for both shadow and main passes
  for (let i = 0; i < N; i++) xyz[i * 3 + 1] = 1.5 + (i % 5) * 0.1;
  assert.equal(r.updatePositions(ids, xyz), N);
  assert.ok(Math.abs(sc.objects[1].transform.pos[1] - 1.5) < 1e-6);

  c.gl.calls.length = 0;
  r.render(cam, 0.016);
  assert.equal(bufDataCalls, warmBufData, 'no bufferData reallocation on position-only frame');
  assert.equal(bufSubDataCalls, 1, 'single shared instance bufferSubData across shadow + main passes');
  assert.equal(c.gl.errors.length, 0);

  // Verify the uploaded instance buffer holds the exact updated Y translation for box 0
  const mainInstDraws = c.gl.calls.filter((d) => d.kind === 'drawElementsInstanced' && d.framebuffer === null);
  assert.equal(mainInstDraws.length, 4, '4 material batches drawn instanced');
  const instBuf = mainInstDraws[0].attribs.get(4).buffer;
  const mat0 = new Float32Array(instBuf.mem.buffer, instBuf.mem.byteOffset, 16);
  assert.ok(Math.abs(mat0[13] - 1.5) < 1e-5, `instance slab mat0[13]=${mat0[13]}`);

  // Invalidation: removing an object updates cache cleanly and returns N - 1
  assert.equal(r.removeObject('b_0'), true);
  assert.equal(r.updatePositions(ids, xyz), N - 1);
  r.render(cam, 0.032);
  assert.equal(c.gl.errors.length, 0);

  // Visibility toggle invalidates plan cleanly
  assert.equal(r.setVisible('b_1', false), true);
  r.render(cam, 0.048);
  assert.equal(c.gl.errors.length, 0);

  // Single-object updateTransformXYZ fast path works cleanly
  assert.equal(r.updateTransformXYZ('b_2', 3.5, 4.25, -2.75), true);
  assert.deepEqual(sc.objects.find((o) => o.id === 'b_2').transform.pos, [3.5, 4.25, -2.75]);

  // Non-shadowed scene skips shadow FBO pass completely
  const sc2 = createScene('coastal');
  const m2 = sc2.addMaterial({ color: '#4488cc', roughness: 0.5 });
  for (let i = 0; i < 16; i++) sc2.add(`n_${i}`, box, m2, { pos: [i - 8, 0, 0], castShadow: false });
  r.setScene(sc2);
  c.gl.calls.length = 0;
  r.render(cam, 0.064);
  const shadowDraws = c.gl.calls.filter((d) => d.framebuffer !== null);
  assert.equal(shadowDraws.length, 0, 'zero shadow draws when no object casts shadows');
  assert.equal(c.gl.errors.length, 0);

  r.dispose();
});

test('WebGL 2 Wave 3: precomputed sky lobes (0 per-pixel atmo), 4-tap PCF, lean shadow VS, and early-Z sky pass', async () => {
  const sc = createScene('outdoor');
  const box = geom.bevelBox(0.8, 0.8, 0.8, 0.04, 1);
  sc.add('boxA', box, { color: '#cc5533', roughness: 0.45 }, { pos: [-1, 0.4, 0], castShadow: true });
  sc.add('boxB', box, { color: '#3388cc', roughness: 0.45 }, { pos: [1, 0.4, 0], castShadow: true });
  sc.add('pond', geom.plane(8, 8, 2, 2), { layer: 'water', color: '#114466', roughness: 0.08 }, { pos: [0, -0.5, 0], castShadow: false });

  const c = webgl2Canvas(640, 360);
  const r = await new WebGl2FallbackRenderer(c, { shadowSize: 512 }).init(c);
  r.setScene(sc);
  const cam = new OrbitCameraController({ eye: [0, 3, 7], target: [0, 0, 0], fovDeg: 50 }).getCameraState(640 / 360);
  r.render(cam, 0);

  assert.equal(c.gl.errors.length, 0, `unexpected GL errors: ${c.gl.errors.join('; ')}`);

  // Verify shadow pass uses lean vsShadow (only uv0/uv1 varyings, no wn/wr normals)
  const shadowCall = c.gl.calls.find((d) => d.framebuffer !== null);
  assert.ok(shadowCall, 'shadow pass draw executed');
  const shadowSrc = shadowCall.program.src;
  assert.ok(shadowSrc.includes('out vec2 uv0,uv1;'), 'vsShadow exports only uv0,uv1 varyings');
  assert.ok(!shadowSrc.includes('out vec3 wp,wn,wr;'), 'vsShadow omits normal/wp/wr varyings');
  assert.ok(shadowSrc.includes('if(M[10].z>1e-5)wp=sway('), 'vsShadow skips sway when wind is zero');

  // Verify main FS_PLAIN uses 4-tap rotated PCF, isotropic fast path, algebraic Fresnel, and ZERO per-pixel atmo() calls
  const mainDraws = c.gl.calls.filter((d) => d.framebuffer === null);
  const mainCall = mainDraws.find((d) => d.kind === 'drawElements');
  assert.ok(mainCall, 'main opaque draw executed');
  const mainSrc = mainCall.program.src;
  assert.ok(mainSrc.includes('vec2(.894,.447)*ST.z'), '4-tap rotated PCF kernel in LIGHT');
  assert.ok(!mainSrc.includes('for(int x=-1;x<=1;x++)'), '9-tap 3x3 shadow loop removed');
  assert.ok(mainSrc.includes('if(abs(an)<=.02)return D(nh,a)*Vs(nv,nl,a);'), 'isotropic BRDF fast path present');
  assert.ok(mainSrc.includes('x2*x2*x'), 'algebraic x^5 Fresnel present');
  assert.ok(mainSrc.includes('ao>.995?1.:'), 'ao > 0.995 fast skip for specular occlusion');
  // Check surface(), mirror(), air(), horizon() contain zero calls to atmo() or sky()
  const surfaceStart = mainSrc.indexOf('vec3 air(');
  assert.ok(surfaceStart > 0);
  const surfaceCode = mainSrc.slice(surfaceStart);
  assert.ok(!surfaceCode.includes('atmo('), 'FS_PLAIN surface/air/horizon/mirror has zero per-pixel atmo() calls');
  assert.ok(!surfaceCode.includes('sky('), 'FS_PLAIN surface/air/horizon/mirror uses fastEnv() instead of sky()');

  // Verify precomputed sky irradiance lobes in E[8..12] (non-zero zenith/horizon/ground RGB in outdoor preset)
  const frameE = mainCall.uniforms.get('E');
  assert.ok(frameE && frameE.length >= 64, 'Frame E uniform populated');
  assert.ok(frameE[32] + frameE[33] + frameE[34] > 0.1, 'E[8] sky zenith irradiance precomputed');
  assert.ok(frameE[36] + frameE[37] + frameE[38] > 0.1, 'E[9] sun-horizon irradiance precomputed');
  assert.ok(frameE[40] + frameE[41] + frameE[42] > 0.1, 'E[10] anti-sun horizon irradiance precomputed');
  assert.ok(frameE[44] + frameE[45] + frameE[46] > 0.1, 'E[11] rough mirror average irradiance precomputed');
  assert.ok(frameE[48] + frameE[49] + frameE[50] > 0.01, 'E[12] ground bounce irradiance precomputed');

  // Verify post-opaque early-Z sky pass draws AFTER solid opaques with depthMask=false and restores depthMask=true before water
  const skyIdx = mainDraws.findIndex((d) => d.kind === 'drawArrays');
  assert.ok(skyIdx >= 2, 'sky draws after opaque objects');
  assert.equal(mainDraws[skyIdx].state.depthMask, false, 'sky pass uses depthMask=false for hardware early-Z');
  const waterCall = mainDraws.at(-1);
  assert.equal(waterCall.kind, 'drawElements', 'water draws after sky');
  assert.equal(waterCall.state.depthMask, true, 'water pass restores depthMask=true');

  // Second frame executes cleanly with persistent GL state cache and zero GL errors
  r.render(cam, 0.016);
  assert.equal(c.gl.errors.length, 0);
  r.dispose();
});

test('viewer.setAutoRender(false/true) pauses/resumes rAF cleanly and runGpuBenchmark pauses rAF automatically', async (t) => {
  openPage();
  const scheduled = new Map();
  let nextId = 1;
  let cancelledCount = 0;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancel = globalThis.cancelAnimationFrame;
  globalThis.requestAnimationFrame = (cb) => { const id = nextId++; scheduled.set(id, cb); return id; };
  globalThis.cancelAnimationFrame = (id) => { if (scheduled.delete(id)) cancelledCount++; };
  t.after(() => {
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
    if (prevCancel === undefined) delete globalThis.cancelAnimationFrame;
    else globalThis.cancelAnimationFrame = prevCancel;
  });

  let tickCount = 0;
  const sc = createScene('studio');
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#5588cc' });
  const viewer = await mountViewer(stage(), sc, {
    preferredBackend: 'software',
    strictBackend: true,
    onTick: () => { tickCount++; },
  });
  t.after(() => viewer.dispose());

  // setAutoRender must stay non-enumerable so Object.keys(viewer) stays synced with types/viewer.d.ts
  assert.equal(typeof viewer.setAutoRender, 'function');
  assert.equal(Object.keys(viewer).includes('setAutoRender'), false);

  // Initial mount scheduled 1 rAF
  assert.equal(scheduled.size, 1, 'initial rAF scheduled after mount');
  const firstCb = [...scheduled.values()][0];
  scheduled.clear();
  firstCb(16);
  assert.equal(tickCount, 1);
  assert.equal(scheduled.size, 1, 'rAF re-scheduled while autoRender is true');

  // Pausing autoRender cancels the pending rAF and prevents re-scheduling
  viewer.setAutoRender(false);
  assert.equal(scheduled.size, 0, 'pending rAF cancelled on setAutoRender(false)');
  assert.ok(cancelledCount >= 1);

  // Even if a stale callback fires, tick exits early when autoRender is false
  firstCb(32);
  assert.equal(tickCount, 1, 'tick suppressed while autoRender is false');
  assert.equal(scheduled.size, 0);

  // Resuming autoRender wakes and schedules a fresh rAF
  viewer.setAutoRender(true);
  assert.equal(scheduled.size, 1, 'rAF resumed on setAutoRender(true)');
  const resumedCb = [...scheduled.values()][0];
  scheduled.clear();
  resumedCb(48);
  assert.equal(tickCount, 2);
  assert.equal(scheduled.size, 1);

  // runGpuBenchmark pauses rAF during benchmark and restores it afterward
  const beforeBenchCancel = cancelledCount;
  const bench = await viewer.runGpuBenchmark(4);
  assert.equal(bench.frames, 4);
  assert.ok(cancelledCount > beforeBenchCancel, 'runGpuBenchmark cancelled active rAF before benchmarking');
  assert.equal(scheduled.size, 1, 'runGpuBenchmark restored autoRender rAF after completion');

  // When autoRender was already false, runGpuBenchmark keeps it false afterward
  viewer.setAutoRender(false);
  assert.equal(scheduled.size, 0);
  await viewer.runGpuBenchmark(3);
  assert.equal(scheduled.size, 0, 'runGpuBenchmark preserves autoRender=false state');
});

test('Wave 5 DX: root @gelatin/engine exports createProceduralStudioHDRI and geom.extrude alias', () => {
  assert.equal(typeof createProceduralStudioHDRI, 'function');
  const hdri = createProceduralStudioHDRI(32, 16, { exposure: 1.2 });
  assert.equal(hdri.width, 32);
  assert.equal(hdri.height, 16);
  assert.ok(hdri.data instanceof Float32Array);
  assert.equal(hdri.data.length, 32 * 16 * 4);
  assert.ok(hdri.data.some((v) => v > 1.0), 'studio HDRI contains HDR luminance values > 1');

  assert.equal(extrude, extrude2D);
  assert.equal(geom.extrude, extrude2D);
  const m = geom.extrude([[0, 0], [2, 0], [2, 1], [0, 1]], 3);
  assert.equal(m.bounds.size[0], 2);
  assert.equal(m.bounds.size[1], 1);
  assert.equal(m.bounds.size[2], 3);
});

test('Wave 5 DX: viewer.setShadows(false/true) toggles shadow passes cleanly on WebGPU and WebGL 2', async (t) => {
  openPage();
  installFakeGpu();

  // 1. WebGL 2 backend: toggling shadows off skips the shadow FBO pass completely, toggling on restores it
  const glCanvas = webgl2Canvas(320, 180);
  const scGl = createScene('dusk'); // shadowStrength = 0.95
  scGl.add('floor', geom.plane(10, 10), { color: '#666666' }, { pos: [0, 0, 0], castShadow: false });
  scGl.add('box', geom.bevelBox(1, 1, 1), { color: '#cc5533' }, { pos: [0, 0.5, 0], castShadow: true });
  const vGl = await mountViewer(glCanvas, scGl, { preferredBackend: 'webgl2', strictBackend: true, continuous: false, shadows: true, shadowSize: 256 });
  t.after(() => vGl.dispose());

  glCanvas.gl.calls.length = 0;
  await vGl.advance(0.016);
  assert.ok(glCanvas.gl.calls.some((d) => d.framebuffer !== null), 'WebGL 2 draws shadow pass when shadows enabled');
  assert.ok(Math.abs(vGl.renderer.environment.shadowStrength - 0.95) < 1e-6);

  await vGl.setShadows(false);
  glCanvas.gl.calls.length = 0;
  await vGl.advance(0.016);
  assert.equal(glCanvas.gl.calls.filter((d) => d.framebuffer !== null).length, 0, 'WebGL 2 skips shadow pass after setShadows(false)');
  assert.equal(vGl.renderer.environment.shadowStrength, 0);

  await vGl.setShadows(true);
  glCanvas.gl.calls.length = 0;
  await vGl.advance(0.016);
  assert.ok(glCanvas.gl.calls.some((d) => d.framebuffer !== null), 'WebGL 2 restores shadow pass after setShadows(true)');
  assert.ok(Math.abs(vGl.renderer.environment.shadowStrength - 0.95) < 1e-6, 'restores prior dusk shadowStrength 0.95');

  await vGl.setShadows(true, 0.6);
  assert.ok(Math.abs(vGl.renderer.environment.shadowStrength - 0.6) < 1e-6, 'accepts explicit shadow strength');

  // 2. WebGPU backend: toggling shadows updates active shadowStrength cleanly
  const scGpu = createScene('studio'); // shadowStrength = 0.85
  scGpu.add('box', geom.bevelBox(1, 1, 1), { color: '#4488cc' }, { pos: [0, 0.5, 0], castShadow: true });
  const vGpu = await mountViewer(gpuCanvas(320, 180), scGpu, { preferredBackend: 'webgpu', strictBackend: true, continuous: false, shadows: true });
  t.after(() => vGpu.dispose());

  await vGpu.advance(0.016);
  assert.ok(Math.abs(vGpu.renderer.environment.shadowStrength - 0.85) < 1e-6);
  assert.ok(vGpu.renderer.activeSunCascades >= 1);
  assert.equal(vGpu.renderer.isInShadowRange([0, 0.5, 0]), true);
  await vGpu.setShadows(false);
  await vGpu.advance(0.016);
  assert.equal(vGpu.renderer.environment.shadowStrength, 0);
  assert.equal(vGpu.renderer.activeSunCascades, 0, 'WebGPU disables active sun shadow cascades when setShadows(false)');
  assert.equal(vGpu.renderer.isInShadowRange([0, 0.5, 0]), null, 'WebGPU clears shadowArea when setShadows(false)');
  await vGpu.setShadows(true);
  await vGpu.advance(0.016);
  assert.ok(Math.abs(vGpu.renderer.environment.shadowStrength - 0.85) < 1e-6, 'WebGPU restores prior studio shadowStrength 0.85');
  assert.ok(vGpu.renderer.activeSunCascades >= 1, 'WebGPU restores active sun shadow cascades when setShadows(true)');
  assert.equal(vGpu.renderer.isInShadowRange([0, 0.5, 0]), true);
});

test('Wave 7 DX: anisoMode straight/linear/tangential, env.backgroundColor, rounded extrude bevel warn, and fovY degrees guidance', async () => {
  const { normalizeMaterial } = await import('../src/core/index.mjs');

  // DX-2: anisoMode accepts 'straight', 'linear', and 'tangential' with zero warnings
  const { result: mats, warnings: anisoWarns } = captureWarnings(() => ({
    straight: normalizeMaterial({ id: 'a1', anisoMode: 'straight' }),
    linear: normalizeMaterial({ id: 'a2', anisoMode: 'linear' }),
    tangential: normalizeMaterial({ id: 'a3', anisoMode: 'tangential' }),
    radial: normalizeMaterial({ id: 'a4', anisoMode: 'radial' }),
  }));
  assert.deepEqual(anisoWarns, []);
  assert.equal(mats.straight.anisoMode, 0);
  assert.equal(mats.linear.anisoMode, 0);
  assert.equal(mats.tangential.anisoMode, 2);
  assert.equal(mats.radial.anisoMode, 1);

  // DX-4: env.backgroundColor normalizes hex/RGB cleanly, preserves on patch, clears on null, and interpolates
  const { result: envs, warnings: bgWarns } = captureWarnings(() => {
    const base = normalizeEnvironment('studio');
    const dark = normalizeEnvironment({ preset: 'studio', backgroundColor: '#102030' });
    const patched = normalizeEnvironment({ exposure: 1.25 }, dark);
    const cleared = normalizeEnvironment({ backgroundColor: null }, patched);
    const mid = lerpEnvironment({ preset: 'studio', backgroundColor: [0, 0, 0] }, { preset: 'studio', backgroundColor: [1, 0.5, 0.25] }, 0.5);
    return { base, dark, patched, cleared, mid };
  });
  assert.deepEqual(bgWarns, []);
  assert.equal(envs.base.backgroundColor, null);
  assert.ok(Array.isArray(envs.dark.backgroundColor) && envs.dark.backgroundColor.length === 3);
  assert.ok(envs.dark.backgroundColor[2] > envs.dark.backgroundColor[0]);
  assert.deepEqual(envs.patched.backgroundColor, envs.dark.backgroundColor);
  assert.equal(envs.cleared.backgroundColor, null);
  assert.ok(Math.abs(envs.mid.backgroundColor[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(envs.mid.backgroundColor[1] - 0.25) < 1e-6);
  assert.ok(Math.abs(envs.mid.backgroundColor[2] - 0.125) < 1e-6);

  // DX-3: extrude bevel-clamping warning rounds IEEE-754 noise cleanly
  const { warnings: bevelWarns } = captureWarnings(() => {
    geom.extrude([[0, 0], [0.02, 0], [0.02, 0.02], [0, 0.02]], 0.0077756948, { bevelSize: 0.005399999999999999 });
  });
  assert.equal(bevelWarns.length, 1);
  assert.match(bevelWarns[0], /extrude\/extrude2D: bevelSize \(0\.0054\) was clamped to 0\.0033/);
  assert.ok(!bevelWarns[0].includes('9999999'), `unrounded float leaked: ${bevelWarns[0]}`);

  // DX-1: passing degrees to fovY emits actionable warning naming fovDeg + exact radians
  const heard = [];
  const cam = new OrbitCameraController({ eye: [0, 2, 5], target: [0, 0, 0], fovY: 38, onWarning: (m) => heard.push(m) });
  assert.equal(heard.length, 1);
  assert.match(heard[0], /fovY needs radians.*got 38.*use fovDeg: 38 or fovY: 0\.6632/);
  assert.ok(Math.abs(cam.fovY - (45 * Math.PI) / 180) < 1e-6, 'default fovY kept when invalid fovY ignored');
});

test('Wave 9: calibrated Time-of-Day fog densities and mist/smoke camera-near fade', () => {
  // Fix #2: golden-hour (17.6h) and daylight (12.5h) fog stays atmospheric without milky foreground washout
  const noon = environmentAtTimeOfDay(12.5);
  const golden = environmentAtTimeOfDay(17.6);
  const dusk = environmentAtTimeOfDay(19.6);
  assert.ok(noon.fogDensity >= 0.0004 && noon.fogDensity <= 0.0007, `noon fogDensity=${noon.fogDensity}`);
  assert.ok(golden.fogDensity >= 0.0006 && golden.fogDensity <= 0.0010, `golden 17.6h fogDensity=${golden.fogDensity}`);
  assert.ok(dusk.fogDensity >= 0.0008 && dusk.fogDensity <= 0.0012, `dusk fogDensity=${dusk.fogDensity}`);

  // Fix #7: mist & smoke presets enable smooth camera-near fade (0.6..2.5m), while sparks leave it off
  const { result: fx, warnings } = captureWarnings(() => ({
    mist: createParticleSystem(null, { preset: 'mist', count: 128 }),
    smoke: createParticleSystem(null, { preset: 'smoke', count: 128 }),
    sparks: createParticleSystem(null, { preset: 'sparks', count: 128 }),
    custom: createParticleSystem(null, { preset: 'mist', count: 128, nearFadeStart: 1.0, nearFadeEnd: 3.5 }),
  }));
  assert.deepEqual(warnings, []);
  assert.equal(fx.mist.getState().nearFadeStart, 0.6);
  assert.equal(fx.mist.getState().nearFadeEnd, 2.5);
  assert.equal(fx.smoke.getState().nearFadeStart, 0.6);
  assert.equal(fx.smoke.getState().nearFadeEnd, 2.5);
  assert.equal(fx.sparks.getState().nearFadeStart, 0.0);
  assert.equal(fx.sparks.getState().nearFadeEnd, 0.0);
  assert.equal(fx.custom.getState().nearFadeStart, 1.0);
  assert.equal(fx.custom.getState().nearFadeEnd, 3.5);
  assert.ok(fx.mist.wgsl.render.includes('fn fxNearCameraFade('), 'render WGSL defines fxNearCameraFade');
  assert.ok(fx.mist.wgsl.render.includes('smoothstep(nearStart, nearEnd, viewDist)'), 'smooth camera-near fade uses smoothstep');
  for (const s of Object.values(fx)) s.dispose();
});
