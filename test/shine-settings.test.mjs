// Item 5.5 (F32): specularFactor, specularColor, sheenColorTexture, sheenRoughnessTexture,
// iridescenceTexture, and iridescenceThicknessTexture across WebGPU, Meshlet, WebGL 2, and Software.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createScene, normalizeMaterial } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { MAT_EXT_BYTES, MAT_EXT_FLOATS, packMaterialExt, packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { materialTraits, traitBits } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { GLASS_WGSL } from '../src/gpu/trans-shaders.mjs';
import { buildPbrMrtWgsl } from '../src/gpu/extra-shaders.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy, MESHLET_RENDER_WGSL } from '../src/meshlet/index.mjs';
import { VISBUF_RESOLVE_WGSL } from '../src/meshlet/visbuffer.mjs';
import { exportGLB, parseGLB } from '../src/gltf/index.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { BACKEND_SUPPORT, collectOmittedFeatures } from '../src/viewer/fallback.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { packGlMat } from '../src/viewer/viewer-io.mjs';
import { canvas as makeGpuCanvas, install, log } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const CAMERA = { eye: [0, 1.5, 4.5], target: [0, 0.5, 0], fovDeg: 45, near: 0.1, far: 100 };

function solidRgba(r, g, b, a = 255, size = 4) {
  const rgba = new Uint8Array(size * size * 4);
  for (let i = 0; i < rgba.length; i += 4) { rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = a; }
  return { rgba, width: size, height: size };
}

async function renderOneMaterial(matDesc, opts = {}) {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, ...opts });
  await r.init(makeGpuCanvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'coastal', bloomStrength: 0, cloudCoverage: 0, fogDensity: 0, shadowStrength: 0 });
  sc.add('ball', geom.sphere(1, 16, 12), matDesc, { pos: [0, 0.5, 0] });
  await r.setScene(sc);
  await r.whenTexturesReady();
  r.render(CAMERA, 0, { force: true });
  const matSlot = [...r._world.bySource.values()].find((m) => m.users > 0);
  const extStart = (matSlot.slot * MAT_EXT_BYTES) / 4;
  const extSlice = Array.from(r._world.materialExt.f32.slice(extStart, extStart + MAT_EXT_FLOATS));
  const gpuStart = (matSlot.slot * 160) / 4;
  const gpuSlice = Array.from(r._world.materials.f32.slice(gpuStart, gpuStart + 40));
  const texViews = r._world.textures.views();
  const activeArr = texViews.ext ?? texViews.main;
  const albContent = activeArr?.albedoArray?.content ? new Map(activeArr.albedoArray.content) : new Map();
  const ormContent = activeArr?.ormArray?.content ? new Map(activeArr.ormArray.content) : new Map();
  const errors = [...log.errors];
  const traits = r._world.traits;
  const simple = r._world.hasSimpleMaterials();
  const images = matSlot.images ? { ...matSlot.images } : null;
  const texSet = matSlot.textures ? { size: matSlot.textures.size, baseLayer: matSlot.textures.baseLayer } : null;
  r.dispose();
  return { extSlice, gpuSlice, albContent, ormContent, errors, traits, simple, images, texSet };
}

test('5.5a: specularFactor and specularColor pack into matExt, trigger KHR_EXT, keep default lean path unchanged, and pass strict fake-gpu', async () => {
  const def = await renderOneMaterial({ color: [0.5, 0.5, 0.5], roughness: 0.2 });
  assert.deepEqual(def.errors, []);
  assert.equal(def.simple, true, 'default specularFactor=1 / specularColor=[1,1,1] keeps hasSimpleMaterials() true');
  assert.equal(def.traits & traitBits({ KHR_EXT: true }), 0, 'default specular does not enable KHR_EXT');

  const dull = await renderOneMaterial({ color: [0.5, 0.5, 0.5], roughness: 0.2, specularFactor: 0 });
  assert.deepEqual(dull.errors, []);
  assert.equal(dull.simple, false, 'specularFactor=0 leaves simple scalar path so shader reads matExt');
  assert.notEqual(dull.traits & traitBits({ KHR_EXT: true }), 0, 'specularFactor=0 enables KHR_EXT');
  assert.notDeepEqual(dull.extSlice, def.extSlice, 'specularFactor=0 must change matExt GPU buffer');

  const tinted = await renderOneMaterial({ color: [0.5, 0.5, 0.5], roughness: 0.2, specularColor: [1, 0.15, 0.05] });
  assert.deepEqual(tinted.errors, []);
  assert.equal(tinted.simple, false, 'non-white specularColor leaves simple scalar path');
  assert.notEqual(tinted.traits & traitBits({ KHR_EXT: true }), 0, 'non-white specularColor enables KHR_EXT');
  assert.notDeepEqual(tinted.extSlice, def.extSlice, 'specularColor must change matExt GPU buffer');
  assert.notDeepEqual(tinted.extSlice, dull.extSlice, 'specularColor and specularFactor produce distinct matExt buffers');

  // Verify shader formulas read specularColor/specularFactor and scale both F0 and F90
  assert.match(PBR_MESH_WGSL, /matExt\[eB\+14u\]/, 'PBR shader reads specularColor + specularFactor from matExt[eB+14u]');
  assert.match(PBR_MESH_WGSL, /fn fSch90\(/, 'PBR shader uses F90-aware Fresnel so specularFactor=0 eliminates grazing shine');
  assert.match(PBR_MESH_WGSL, /fn specE90\(/, 'PBR shader uses F90-aware directional albedo');
  assert.match(GLASS_WGSL, /matExt\[eB\+14u\]/, 'Glass shader honors specularColor + specularFactor');
});

test('5.5b: each of the 4 sheen & iridescence textures uploads into existing material arrays (zero extra slots) and changes matExt + texture content', async () => {
  const cases = [
    { name: 'sheenColorTexture', base: { color: [0.2, 0.2, 0.2], roughness: 0.7, sheenColor: [1, 1, 1], sheenRoughness: 0.4 }, dark: solidRgba(20, 20, 20, 255), light: solidRgba(240, 80, 120, 255) },
    { name: 'sheenRoughnessTexture', base: { color: [0.2, 0.2, 0.2], roughness: 0.7, sheenColor: [0.9, 0.7, 0.6], sheenRoughness: 0.9 }, dark: solidRgba(255, 255, 255, 30), light: solidRgba(255, 255, 255, 240) },
    { name: 'iridescenceTexture', base: { color: [0.3, 0.3, 0.3], roughness: 0.25, iridescence: 1.0, iridescenceIor: 1.4, iridescenceThicknessRange: [120, 520] }, dark: solidRgba(20, 255, 255, 255), light: solidRgba(240, 255, 255, 255) },
    { name: 'iridescenceThicknessTexture', base: { color: [0.3, 0.3, 0.3], roughness: 0.25, iridescence: 1.0, iridescenceIor: 1.4, iridescenceThicknessRange: [120, 520] }, dark: solidRgba(255, 20, 255, 255), light: solidRgba(255, 240, 255, 255) },
  ];

  for (const tc of cases) {
    const plain = await renderOneMaterial(tc.base);
    const withDark = await renderOneMaterial({ ...tc.base, [tc.name]: tc.dark });
    const withLight = await renderOneMaterial({ ...tc.base, [tc.name]: tc.light });

    assert.deepEqual(withDark.errors, [], `${tc.name} (dark) must pass strict fake-gpu 16/8/12 limits with 0 errors`);
    assert.deepEqual(withLight.errors, [], `${tc.name} (light) must pass strict fake-gpu 16/8/12 limits with 0 errors`);
    assert.ok(withDark.images != null, `${tc.name} must attach an atlas layer set`);
    assert.ok(withDark.texSet.size >= 2, `${tc.name} must allocate its aux slice in existing texture arrays`);
    assert.notDeepEqual(withDark.extSlice, plain.extSlice, `${tc.name} must encode texture flags/offset into matExt`);
    const isSheen = tc.name.startsWith('sheen');
    const sliceIdx = withDark.texSet.baseLayer + (isSheen ? withDark.images.sheenOffset : withDark.images.iridOffset);
    const darkHash = (isSheen ? withDark.albContent : withDark.ormContent).get(`${sliceIdx}/0`);
    const lightHash = (isSheen ? withLight.albContent : withLight.ormContent).get(`${sliceIdx}/0`);
    assert.ok(darkHash && lightHash, `${tc.name} must upload pixel content to existing ${isSheen ? 'albedoArray' : 'ormArray'} layer ${sliceIdx}`);
    assert.notEqual(darkHash, lightHash, `${tc.name} dark vs light textures must upload distinct GPU texel data`);
    assert.notEqual(withDark.traits & traitBits({ KHR_EXT: true }), 0, `${tc.name} enables KHR_EXT`);
    assert.notEqual(withDark.traits & traitBits({ PICTURES: true }), 0, `${tc.name} enables PICTURES`);
  }

  // Verify ALL aux maps together allocate non-overlapping slices and pass strict fake-gpu!
  const allAux = await renderOneMaterial({
    color: [0.6, 0.6, 0.6],
    roughness: 0.4,
    clearcoat: 0.6,
    anisotropy: 0.5,
    sheenColor: [0.9, 0.5, 0.3],
    sheenRoughness: 0.5,
    iridescence: 0.8,
    iridescenceThicknessRange: [120, 500],
    specularFactor: 0.6,
    specularColor: [0.9, 0.95, 1.0],
    baseColorTexture: solidRgba(200, 180, 160, 255),
    normalTexture: solidRgba(128, 128, 255, 255),
    metallicRoughnessTexture: solidRgba(255, 128, 0, 255),
    emissiveTexture: solidRgba(40, 20, 10, 255),
    lightmapTexture: solidRgba(180, 170, 160, 255),
    anisotropyTexture: solidRgba(200, 128, 255, 255),
    clearcoatNormalTexture: solidRgba(128, 128, 255, 255),
    sheenColorTexture: { ...solidRgba(220, 100, 140, 255), texCoord: 0 },
    sheenRoughnessTexture: { ...solidRgba(255, 255, 255, 140), texCoord: 1 },
    iridescenceTexture: { ...solidRgba(200, 255, 255, 255), texCoord: 0 },
    iridescenceThicknessTexture: { ...solidRgba(255, 100, 255, 255), texCoord: 1 },
  });
  assert.deepEqual(allAux.errors, [], 'all aux textures combined must pass strict 16/8/12 limits with 0 errors');
  assert.equal(allAux.images.lightmapOffset, 2, 'emissive=+1, lightmap=+2');
  assert.equal(allAux.images.sheenOffset, 3, 'sheen sits at +3 without colliding with emissive or lightmap');
  assert.equal(allAux.images.iridOffset, 2, 'iridescence sits at +2 in ormArray without colliding with aniso or ccNormal');
  assert.equal(allAux.texSet.size, 4, 'total slices = max(4, 3) = 4');
});

test('5.5c: glTF KHR_materials_{specular,sheen,iridescence} round-trip uploads all 6 settings into WebGPU renderer', async () => {
  const sc = createScene({ preset: 'coastal', bloomStrength: 0, shadowStrength: 0 });
  const t1 = solidRgba(210, 90, 130, 160);
  const t2 = solidRgba(180, 110, 255, 255);
  sc.add('velvet', geom.sphere(0.8, 12, 8), {
    color: [0.4, 0.3, 0.35],
    roughness: 0.5,
    specularFactor: 0.45,
    specularColor: [0.8, 0.9, 1.0],
    sheenColor: [0.9, 0.6, 0.5],
    sheenRoughness: 0.55,
    sheenColorTexture: t1,
    sheenRoughnessTexture: t1,
    iridescence: 0.75,
    iridescenceIor: 1.42,
    iridescenceThicknessRange: [140, 480],
    iridescenceTexture: t2,
    iridescenceThicknessTexture: t2,
  });
  const glb = await exportGLB(sc);
  const parsed = parseGLB(glb);
  const mat = parsed.materials[0];
  assert.ok(Math.abs(mat.specularFactor - 0.45) < 1e-4);
  assert.ok(mat.sheenColorTexture && mat.sheenRoughnessTexture && mat.iridescenceTexture && mat.iridescenceThicknessTexture);
  // Node has no createImageBitmap; verify PNG bytes survived GLB round-trip, then swap in raw RGBA pixels for fake-gpu upload.
  assert.ok(Array.isArray(parsed.textures) && parsed.textures.length >= 2);
  for (const tex of parsed.textures) assert.ok(tex.bytes?.length > 8 && tex.mimeType === 'image/png');
  parsed.textures = parsed.textures.map((_, idx) => (idx === 0 ? t1 : t2));

  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(makeGpuCanvas(160, 90), { width: 160, height: 90 });
  await r.setScene(parsed);
  await r.whenTexturesReady();
  assert.deepEqual(r._world.textures.errors, [], 'all glTF sheen & iridescence textures load with 0 texture errors');
  r.render(CAMERA, 0, { force: true });
  const slot = [...r._world.bySource.values()].find((m) => m.users > 0);
  const extStart = (slot.slot * MAT_EXT_BYTES) / 4;
  const ext = r._world.materialExt.f32.slice(extStart, extStart + MAT_EXT_FLOATS);
  assert.ok(Math.abs(ext[59] - 0.45) < 1e-4, `glTF specularFactor packed in matExt[+59], got ${ext[59]}`);
  assert.ok(Math.abs(ext[56] - 0.8) < 1e-4 && Math.abs(ext[57] - 0.9) < 1e-4, 'glTF specularColor packed in matExt[+56..58]');
  const kf = Math.round(ext[60]);
  assert.ok((kf & 3) > 0 && ((kf >> 2) & 3) > 0, 'glTF sheen & iridescence texture slices packed in matExt[+60]');
  assert.equal(kf & (16 | 32 | 64 | 128), 16 | 32 | 64 | 128, 'all 4 glTF texture presence bits set');
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('5.5d: meshlet forward & VisBuffer shaders honour specularFactor/specularColor and sheen/iridescence textures with 0 extra texture bindings', async () => {
  assert.match(MESHLET_RENDER_WGSL, /g4_shMap/, 'meshlet forward samples sheen texture into g4_shMap');
  assert.match(MESHLET_RENDER_WGSL, /g4_irMap/, 'meshlet forward samples iridescence texture into g4_irMap');
  assert.match(VISBUF_RESOLVE_WGSL, /g4_shMap/, 'VisBuffer resolve samples sheen texture into g4_shMap');
  assert.match(VISBUF_RESOLVE_WGSL, /g4_irMap/, 'VisBuffer resolve samples iridescence texture into g4_irMap');

  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(makeGpuCanvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'coastal', bloomStrength: 0, shadowStrength: 0 });
  sc.add('base', geom.plane(10, 10, 1, 1), {
    id: 'shMat',
    color: [0.4, 0.4, 0.4],
    roughness: 0.25,
    specularFactor: 0.3,
    specularColor: [1, 0.4, 0.2],
    sheenColor: [0.8, 0.6, 0.5],
    sheenRoughness: 0.5,
    sheenColorTexture: solidRgba(200, 120, 140, 255),
    iridescence: 0.7,
    iridescenceTexture: solidRgba(180, 255, 255, 255),
  });
  await r.setScene(sc);
  await r.whenTexturesReady();
  const sphere = geom.sphere(0.7, 24, 16);
  const hier = buildMeshletHierarchy(sphere);
  const rt = attachMeshletRuntime(r, { assets: [hier], instances: [{ assetIndex: 0, matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1], materialIndex: 0 }] });
  r.render(CAMERA, 0, { force: true });
  assert.deepEqual(log.errors, [], 'meshlet forward scene material with all 6 settings must pass strict 16/8/12 slot limits');
  rt.dispose();

  const rtVis = attachMeshletRuntime(r, { assets: [hier], instances: [{ assetIndex: 0, matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1], materialIndex: 0 }], visBuffer: true, visBufferMinClusters: 0 });
  await Promise.resolve(); await Promise.resolve();
  r.render(CAMERA, 0, { force: true });
  assert.deepEqual(log.errors, [], 'meshlet VisBuffer scene material with all 6 settings must pass strict 16/8/12 slot limits');
  rtVis.dispose();
  r.dispose();
});

test('5.5e: Software & WebGL 2 honour specularFactor/specularColor and warn once for sheen/iridescence textures', async () => {
  // Software: specularFactor=0 kills specular highlight on glossy dark dielectric; specularColor tints it
  const makeQuadScene = (mat) => {
    const sc = createScene({ preset: 'outdoor', sunDir: [0, 0, 1], sunColor: [1, 1, 1], sunIntensity: 5, ambientIntensity: 0.05 });
    sc.add('q', geom.plane(4, 4, 1, 1), mat, { pos: [0, 0, 0], rot: [Math.PI / 2, 0, 0] });
    return sc;
  };
  const cam = { eye: [0, 0, 2.2], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 50 };
  const centerPx = (sc) => {
    const img = renderSoftware(sc, cam, { width: 32, height: 32 });
    const o = (16 * 32 + 16) * 4;
    return [img.rgba[o], img.rgba[o + 1], img.rgba[o + 2]];
  };

  const pxDefault = centerPx(makeQuadScene({ color: [0.02, 0.02, 0.02], roughness: 0.12 }));
  const pxExplicitDefault = centerPx(makeQuadScene({ color: [0.02, 0.02, 0.02], roughness: 0.12, specularFactor: 1, specularColor: [1, 1, 1] }));
  assert.deepEqual(pxExplicitDefault, pxDefault, 'Software: default specularFactor=1 / specularColor=[1,1,1] is bit-identical');

  const pxZeroSpec = centerPx(makeQuadScene({ color: [0.02, 0.02, 0.02], roughness: 0.12, specularFactor: 0 }));
  assert.ok(pxDefault[0] > pxZeroSpec[0] + 20, `Software: specularFactor=0 must remove specular highlight (${pxDefault[0]} -> ${pxZeroSpec[0]})`);

  const pxRedSpec = centerPx(makeQuadScene({ color: [0.01, 0.01, 0.01], roughness: 0.12, specularFactor: 1, specularColor: [1, 0, 0] }));
  const pxBlueSpec = centerPx(makeQuadScene({ color: [0.01, 0.01, 0.01], roughness: 0.12, specularFactor: 1, specularColor: [0, 0, 1] }));
  assert.ok(pxRedSpec[0] > pxRedSpec[2] + 15, `Software: red specularColor must tint highlight red (${JSON.stringify(pxRedSpec)})`);
  assert.ok(pxBlueSpec[2] > pxBlueSpec[0] + 15, `Software: blue specularColor must tint highlight blue (${JSON.stringify(pxBlueSpec)})`);

  // WebGL 2: uSpec uniform uploaded & M[23] stride preserved; sheen/irid textures warn once via BACKEND_SUPPORT
  const mGl = normalizeMaterial({ color: [0.4, 0.4, 0.4], roughness: 0.2, specularFactor: 0.35, specularColor: [0.9, 0.3, 0.2] });
  assert.equal(packGlMat(mGl, []).length, 92, 'packGlMat keeps exact M[23] 92-float stride');

  const glCanvas = webgl2Canvas(120, 80);
  const rGl = new WebGl2FallbackRenderer(glCanvas, { shadows: false });
  await rGl.init(glCanvas);
  const scGl = createScene({ preset: 'coastal', shadowStrength: 0 });
  scGl.add('b', geom.sphere(0.8, 12, 8), { color: [0.4, 0.4, 0.4], roughness: 0.2, specularFactor: 0.35, specularColor: [0.9, 0.3, 0.2] });
  rGl.setScene(scGl);
  rGl.render(CAMERA, 0);
  const drawCall = glCanvas.gl.calls.find((c) => c.uniforms?.has('uSpec'));
  assert.ok(drawCall, 'WebGL 2 uploads uSpec uniform');
  const uSpec = drawCall.uniforms.get('uSpec');
  assert.ok(Math.abs(uSpec[0] - 0.9) < 1e-4 && Math.abs(uSpec[1] - 0.3) < 1e-4 && Math.abs(uSpec[2] - 0.2) < 1e-4 && Math.abs(uSpec[3] - 0.35) < 1e-4, `WebGL 2 uSpec values match (${JSON.stringify(uSpec)})`);
  rGl.dispose();

  // BACKEND_SUPPORT & one-time warnings on WebGL 2 and Software for the 4 textures
  for (const slot of ['sheenColorTexture', 'sheenRoughnessTexture', 'iridescenceTexture', 'iridescenceThicknessTexture']) {
    assert.ok(slot in BACKEND_SUPPORT, `BACKEND_SUPPORT lists ${slot}`);
    assert.deepEqual(BACKEND_SUPPORT[slot].slice(0, 2), [false, false], `${slot} marked omitted on webgl2 & software`);
  }
  const texScene = createScene({ preset: 'coastal', shadowStrength: 0 });
  texScene.add('v', geom.sphere(0.5, 8, 6), {
    color: '#888',
    sheenColor: '#fff',
    sheenRoughness: 0.5,
    sheenColorTexture: solidRgba(200, 100, 100, 255),
    sheenRoughnessTexture: solidRgba(255, 255, 255, 128),
    iridescence: 0.8,
    iridescenceTexture: solidRgba(200, 255, 255, 255),
    iridescenceThicknessTexture: solidRgba(255, 120, 255, 255),
  });
  assert.deepEqual(collectOmittedFeatures('webgpu', texScene), []);
  for (const backend of ['webgl2', 'software']) {
    const omitted = collectOmittedFeatures(backend, texScene);
    for (const slot of ['sheenColorTexture', 'sheenRoughnessTexture', 'iridescenceTexture', 'iridescenceThicknessTexture']) {
      assert.ok(omitted.includes(slot), `collectOmittedFeatures(${backend}) includes ${slot}`);
    }
  }

  // Verify one-time warning fires on software render
  const warned = [];
  const origWarn = console.warn;
  console.warn = (...a) => warned.push(a.join(' '));
  try {
    renderSoftware(texScene, cam, { width: 16, height: 16 });
    renderSoftware(texScene, cam, { width: 16, height: 16 });
  } finally {
    console.warn = origWarn;
  }
  for (const slot of ['sheenColorTexture', 'sheenRoughnessTexture', 'iridescenceTexture', 'iridescenceThicknessTexture']) {
    assert.equal(warned.filter((m) => m.includes(`"${slot}"`)).length, 1, `exactly 1 warning emitted for ${slot} on software`);
  }
});

test('5.5f: SSSS, Light-Cookies, Strands exact-text shader patches and Naga WGSL validation stay intact', async () => {
  const ssssCode = injectSsssDiffWgsl(PBR_MESH_WGSL);
  assert.ok(ssssCode.includes('g4_spAcc') && ssssCode.includes('spL=sp*g4_m.z*nl;'), 'injectSsssDiffWgsl matches specE90/evalBrdfFast anchor');
  assert.ok(ssssCode.includes('let ssssEb=i.materialId*16u;'), 'injectSsssDiffWgsl uses updated 16-vec4 matExt stride');

  const lxCode = injectLightExtWgsl(PBR_MESH_WGSL);
  assert.ok(lxCode.includes('evalLightExtMod'), 'injectLightExtWgsl matches PBR_MESH_WGSL anchors');

  const domCode = injectSunVisWgsl(PBR_MESH_WGSL);
  assert.ok(domCode.includes('evalLightVis'), 'injectDomSunVisWgsl matches PBR_MESH_WGSL anchors');

  const mrtCode = buildPbrMrtWgsl(['beauty', 'normal', 'albedo', 'depth']);
  assert.match(mrtCode, /g4_shMap/, 'MRT shader samples sheen texture');
  assert.match(mrtCode, /g4_irMap/, 'MRT shader samples iridescence texture');

  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of [['pbr', PBR_MESH_WGSL], ['ssss', ssssCode], ['glass', GLASS_WGSL], ['mrt', mrtCode], ['meshlet', MESHLET_RENDER_WGSL], ['visbuf', VISBUF_RESOLVE_WGSL]]) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga WGSL validation failed for ${name}: ${res.error}`);
  }
});
