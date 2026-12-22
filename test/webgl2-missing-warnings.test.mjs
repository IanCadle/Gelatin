import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, defineMaterial, geom, mountViewer, packCompactScatter } from '../src/index.mjs';
import { BACKEND_SUPPORT, collectOmittedFeatures, supports } from '../src/viewer/fallback.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage } from './helpers/page.mjs';

openPage();

function captureWarnings(fn) {
  const list = [];
  const orig = console.warn;
  console.warn = (...a) => list.push(a.join(' '));
  try {
    const out = fn();
    if (out && typeof out.then === 'function') {
      return out.then(
        (res) => { console.warn = orig; return { res, list }; },
        (err) => { console.warn = orig; throw err; },
      );
    }
    console.warn = orig;
    return { res: out, list };
  } catch (err) {
    console.warn = orig;
    throw err;
  }
}

const SOLID_TEX = { width: 2, height: 2, rgba: new Uint8Array(16).fill(200) };
const CAM = { eye: [0, 1, 5], target: [0, 0, 0], fovDeg: 45 };

test('7.9: plain default scene and disabled/default options emit 0 warnings on WebGL 2', async () => {
  const { list } = await captureWarnings(async () => {
    const sc = createScene('studio');
    sc.add('plain', geom.sphere(0.6, 12, 8), {
      color: '#998877',
      roughness: 0.5,
      metallic: 0,
      shadowCatcher: false,
      clipPlanes: [],
      polygonOffset: false,
      deriveRoughness: false,
      surfaceMicro: false,
      terrainClip: false,
      triplanar: false,
    });
    const c1 = webgl2Canvas();
    const r = new WebGl2FallbackRenderer(c1, {
      shadows: true,
      sunCascades: 2,
      gpuCull: false,
      compactTextures: false,
      shadowRefreshMs: 0,
      opaqueOnly: false,
      edgeSmoothing: false,
      contactShadows: false,
      froxelFog: false,
      ssrVndf: false,
      gi: 'off',
    });
    await r.init(c1);
    r.setScene(sc);
    r.setClipPlanes([]);
    r.setGI('off');
    r.setFroxelFog(false);
    r.setSunCascades(2);
    assert.equal(r.getSunCascades(), 1, 'WebGL 2 uses a single sun shadow map');
    r.dispose();

    for (const quality of ['high', 'medium', 'mobile']) {
      const cv = webgl2Canvas();
      const v = await mountViewer(cv, sc, {
        preferredBackend: 'webgl2',
        strictBackend: true,
        continuous: false,
        autoFrame: false,
        quality,
        camera: CAM,
      });
      await v.advance(0);
      v.dispose();
    }
  });
  assert.deepEqual(list, [], `Plain default scene/profiles must emit 0 WebGL 2 warnings, got:\n${list.join('\n')}`);
});

test('7.9: each unsupported material feature emits exactly 1 warning on WebGL 2 (incl. triplanar, positionOffset, scatter inline)', async () => {
  const cases = [
    ['lightmapTexture', () => ({ color: '#ccc', lightmapTexture: SOLID_TEX }), { lightmapTexture: SOLID_TEX }],
    ['shadowCatcher', () => ({ color: '#ccc', shadowCatcher: true }), { layer: 'shadow-catcher' }],
    ['clipPlanes', () => ({ color: '#ccc', clipPlanes: [[0, 1, 0, 0]] }), { clipPlanes: [[1, 0, 0, -0.5]] }],
    ['polygonOffset', () => ({ color: '#ccc', polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }), { polygonOffset: true }],
    ['positionOffset', () => defineMaterial((f) => ({ color: f.vec3(0.6, 0.5, 0.4), positionOffset: f.vec3(0, f.sin(f.time), 0) })), null],
    ['triplanar', () => ({ color: '#ccc', baseColorTexture: SOLID_TEX, triplanar: true }), { triplanar: 0.5 }],
    ['deriveRoughness', () => ({ color: '#ccc', baseColorTexture: SOLID_TEX, deriveRoughness: true }), { deriveRoughness: true }],
    ['surfaceMicro', () => ({ color: '#ccc', normalTexture: SOLID_TEX, surfaceMicro: true }), { surfaceMicro: true }],
    ['terrainClip', () => ({ color: '#ccc', terrainClip: true }), { terrainClip: true }],
  ];

  for (const [feature, makeMat, patch] of cases) {
    assert.ok(feature in BACKEND_SUPPORT, `BACKEND_SUPPORT must declare "${feature}"`);
    assert.equal(supports('webgl2', feature), false, `supports('webgl2', '${feature}') must be false`);

    const sc = createScene('studio');
    sc.add('a', geom.sphere(0.5, 10, 8), makeMat());
    sc.add('b', geom.sphere(0.5, 10, 8), makeMat(), { pos: [2, 0, 0] });

    assert.deepEqual(collectOmittedFeatures('webgpu', sc), [], `WebGPU must not omit "${feature}"`);
    assert.ok(collectOmittedFeatures('webgl2', sc).includes(feature), `collectOmittedFeatures('webgl2') must include "${feature}"`);

    const { list } = await captureWarnings(async () => {
      const cv = webgl2Canvas();
      const r = new WebGl2FallbackRenderer(cv, {});
      await r.init(cv);
      r.setScene(sc);
      r.setScene(sc); // repeated setScene must not duplicate
      if (patch) r.updateMaterial('a', patch);
      if (feature === 'clipPlanes') r.setClipPlanes([[0, 1, 0, 0]]);
      r.dispose();
    });
    const hits = list.filter((w) => w.includes('WebGL 2') && w.includes(`"${feature}"`));
    assert.equal(hits.length, 1, `"${feature}" must emit exactly 1 WebGL 2 warning, got ${hits.length}: ${list.join(' | ')}`);
    assert.equal(list.length, 1, `"${feature}" test scene must not emit unrelated/duplicate warnings, got ${list.length}: ${list.join(' | ')}`);
  }

  // Inline scatter layer materials must also be reported by collectOmittedFeatures
  const scScat = createScene('studio');
  scScat.addScatter('grass', geom.sphere(0.2, 6, 4), { color: '#584', lightmapTexture: SOLID_TEX }, packCompactScatter([{ pos: [0, 0, 0] }]), 1);
  assert.ok(collectOmittedFeatures('webgl2', scScat).includes('lightmapTexture'), 'collectOmittedFeatures must inspect inline scatter materials');
});

test('7.9: each Stage 0/5/6 WebGPU-only renderer/viewer option emits exactly 1 warning on WebGL 2 when opted in', async () => {
  const optCases = [
    ['compactTextures', { compactTextures: true }],
    ['maxExternalTextureSize', { maxExternalTextureSize: 512 }],
    ['shadowRefreshMs', { shadowRefreshMs: 50 }],
    ['gpuCull', { gpuCull: true }, { gpuCull: 'bounds' }],
    ['edgeSmoothing', { edgeSmoothing: true }],
    ['contactShadows', { contactShadows: true }],
    ['taaMotionWeight', { taaMotionWeight: 0.35 }],
    ['taaJitterScale', { taaJitterScale: 0.75 }],
    ['sunCascades', { sunCascades: 4 }, { sunCascades: 3 }, (r) => r.setSunCascades(4)],
    ['froxelFog', { froxelFog: true }, { froxelFog: { maxDistance: 80 } }, (r) => r.setFroxelFog(true)],
    ['ssrVndf', { ssrVndf: true }, { ssrVndf: { samples: 4 } }],
    ['gi', { gi: 'ddgi' }, { gi: true }, (r) => r.setGI('ddgi')],
  ];

  const plainScene = createScene('studio');
  plainScene.add('ball', geom.sphere(0.5, 10, 8), { color: '#999' });

  for (const [feature, opt1, opt2, extraCall] of optCases) {
    assert.ok(feature in BACKEND_SUPPORT, `BACKEND_SUPPORT must declare "${feature}"`);
    assert.equal(supports('webgl2', feature), false, `supports('webgl2', '${feature}') must be false`);
    assert.deepEqual(collectOmittedFeatures('webgpu', plainScene, opt1), [], `WebGPU must not omit "${feature}"`);
    assert.ok(collectOmittedFeatures('webgl2', plainScene, opt1).includes(feature), `collectOmittedFeatures('webgl2') must include "${feature}"`);

    const { list } = await captureWarnings(async () => {
      const c1 = webgl2Canvas();
      const r1 = new WebGl2FallbackRenderer(c1, opt1);
      await r1.init(c1);
      r1.setScene(plainScene);
      if (extraCall) await extraCall(r1);
      r1.dispose();

      // Passing via mountViewer and alternate truthy form must still deduplicate to exactly 1 warning total
      const c2 = webgl2Canvas();
      const v = await mountViewer(c2, plainScene, {
        preferredBackend: 'webgl2',
        strictBackend: true,
        continuous: false,
        autoFrame: false,
        camera: CAM,
        ...(opt2 ?? opt1),
      });
      await v.advance(0);
      v.dispose();
    });

    const hits = list.filter((w) => w.includes('WebGL 2') && w.includes(`"${feature}"`));
    assert.equal(hits.length, 1, `option "${feature}" must emit exactly 1 WebGL 2 warning, got ${hits.length}: ${list.join(' | ')}`);
    assert.equal(list.length, 1, `option "${feature}" must not emit extra/unknown-key warnings, got ${list.length}: ${list.join(' | ')}`);
  }

  // opaqueOnly on renderToTexture under WebGL 2 must emit exactly 1 warning
  assert.ok('opaqueOnly' in BACKEND_SUPPORT, 'BACKEND_SUPPORT must declare "opaqueOnly"');
  assert.ok(collectOmittedFeatures('webgl2', plainScene, { opaqueOnly: true }).includes('opaqueOnly'));
  const { list: rttList } = await captureWarnings(async () => {
    const cv = webgl2Canvas();
    const v = await mountViewer(cv, plainScene, {
      preferredBackend: 'webgl2',
      strictBackend: true,
      continuous: false,
      autoFrame: false,
      camera: CAM,
    });
    v.renderToTexture(CAM, { width: 32, height: 32, opaqueOnly: true });
    v.renderToTexture(CAM, { width: 32, height: 32, opaqueOnly: true });
    v.dispose();
  });
  const rttHits = rttList.filter((w) => w.includes('WebGL 2') && w.includes('"opaqueOnly"'));
  assert.equal(rttHits.length, 1, `renderToTexture({ opaqueOnly: true }) must emit exactly 1 WebGL 2 warning, got ${rttHits.length}: ${rttList.join(' | ')}`);
});

test('7.9: WebGL 2 scatter preserves authored vertex colours (vc=ac, attrib 8) with 0 warnings and 0 GL errors', async () => {
  const sc = createScene('studio');
  const mesh = geom.raw({
    positions: [0, 0, 0, 1, 0, 0, 0, 1, 0],
    indices: [0, 1, 2],
    colors: new Float32Array([0.2, 0.8, 0.3, 0.2, 0.8, 0.3, 0.2, 0.8, 0.3]),
  });
  sc.addScatter('colored_leaves', mesh, { color: '#fff' }, packCompactScatter([{ pos: [0, 0, 0] }]), 1);
  const { list } = await captureWarnings(async () => {
    const cv = webgl2Canvas();
    const v = await mountViewer(cv, sc, {
      preferredBackend: 'webgl2',
      strictBackend: true,
      continuous: false,
      autoFrame: false,
      camera: CAM,
    });
    await v.advance(0);
    const draw = cv.gl.calls.find((c) => c.kind === 'drawElementsInstanced' && !c.framebuffer);
    assert.ok(draw, 'scatter layer must draw');
    assert.ok(draw.attribs.has(8), 'scatter mesh VAO must bind vertex color attribute at location 8');
    assert.ok(draw.program.src.includes('vc=ac;'), 'WebGL 2 scatter vertex shader must pass vertex colors via vc=ac');
    assert.doesNotMatch(draw.program.src, /vc=vec4\(1\.\)/, 'WebGL 2 scatter vertex shader must not hardcode vc=vec4(1.)');
    assert.deepEqual(cv.gl.errors, []);
    v.dispose();
  });
  assert.deepEqual(list, [], `scatter vertex colors on WebGL 2 must work with 0 warnings, got: ${list.join(' | ')}`);
});
