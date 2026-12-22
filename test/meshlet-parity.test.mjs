import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';

const CAM = { pos: [0, 2, 6], target: [0, 0, 0], fovY: 48 };

function makeSolidTex(r, g, b, a = 255) {
  return { data: new Uint8Array([r, g, b, a]), width: 1, height: 1, srgb: false };
}

function makeAsset(segs = 12) {
  const m = geom.sphere(0.6, segs, segs, { computeDerivatives: false });
  return buildMeshletHierarchy(m, { maxTrisPerMeshlet: 64, maxLodLevels: 3, forceJs: true });
}

function findCalls(entryRe) {
  return log.calls.filter((c) => entryRe.test(c.pipeline?.d?.fragment?.entryPoint ?? ''));
}

async function settleRender(r, t0 = 0.1, frames = 2) {
  for (let i = 0; i < frames; i++) {
    log.calls.length = 0;
    r.render(CAM, t0 + i * 0.05, { force: true });
    await r._pipes?.idle?.();
    await new Promise((res) => setTimeout(res, 15));
  }
  log.calls.length = 0;
  r.render(CAM, t0 + frames * 0.05, { force: true });
  await r._pipes?.idle?.();
}

test('1.5a: meshlet honours polygonOffset, depthWrite: false, and colorWrite: false identically to an ordinary object', async () => {
  install();
  const asset = makeAsset(10);
  const denseAsset = makeAsset(28); // >= 256 clusters when instanced to verify VisBuffer bypass

  for (const [label, matPatch, check] of [
    [
      'polygonOffset',
      { color: '#c48a5a', roughness: 0.5, polygonOffset: true, polygonOffsetFactor: 2.5, polygonOffsetUnits: 4 },
      (ord, mesh) => {
        assert.equal(ord.depthStencil?.depthBias, -4, 'ordinary object has Reversed-Z depthBias -4');
        assert.equal(ord.depthStencil?.depthBiasSlopeScale, -2.5, 'ordinary object has Reversed-Z slope -2.5');
        assert.equal(mesh.depthStencil?.depthBias, ord.depthStencil.depthBias, 'meshlet depthBias matches ordinary object');
        assert.equal(mesh.depthStencil?.depthBiasSlopeScale, ord.depthStencil.depthBiasSlopeScale, 'meshlet depthBiasSlopeScale matches ordinary object');
      },
    ],
    [
      'depthWrite: false',
      { color: '#5a8ac4', roughness: 0.5, depthWrite: false },
      (ord, mesh) => {
        assert.equal(ord.depthStencil?.depthWriteEnabled, false, 'ordinary object disables depthWrite');
        assert.equal(mesh.depthStencil?.depthWriteEnabled, ord.depthStencil.depthWriteEnabled, 'meshlet depthWriteEnabled matches ordinary object');
      },
    ],
    [
      'colorWrite: false',
      { color: '#8ac45a', roughness: 0.5, colorWrite: false },
      (ord, mesh) => {
        const ordMask = ord.fragment?.targets?.[0]?.writeMask ?? 15;
        const meshMask = mesh.fragment?.targets?.[0]?.writeMask ?? 15;
        assert.equal(ordMask, 0, 'ordinary object sets writeMask 0');
        assert.equal(meshMask, ordMask, 'meshlet writeMask matches ordinary object');
      },
    ],
  ]) {
    log.errors.length = 0;
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
    await r.init(canvas(160, 90), { width: 160, height: 90 });
    try {
      const sc = createScene();
      sc.add('ord', geom.bevelBox(1, 1, 1, 0), matPatch, { pos: [-1.5, 0, 0] });
      await r.setScene(sc);
      const rt = attachMeshletRuntime(r, asset, {
        id: `ml_${label.replace(/\W+/g, '_')}`,
        instances: [{ pos: [1.5, 0, 0], materialIndex: 0 }],
        visBuffer: false,
      });
      await settleRender(r, 0.1, 2);

      const ordCalls = findCalls(/^fs_pbr/);
      const meshCalls = findCalls(/^fs_meshlet/);
      assert.ok(ordCalls.length > 0, `${label}: ordinary object drew`);
      assert.ok(meshCalls.length > 0, `${label}: meshlet object drew`);
      check(ordCalls[0].pipeline.d, meshCalls[0].pipeline.d);
      assert.deepEqual(log.errors, [], `${label}: zero WebGPU errors`);
      rt.dispose();

      // Verify desktop VisBuffer does not hijack polygonOffset / depthWrite: false / colorWrite: false
      const rtDense = attachMeshletRuntime(r, denseAsset, {
        id: `ml_dense_${label.replace(/\W+/g, '_')}`,
        instances: Array.from({ length: 8 }, (_, k) => ({ pos: [k * 2, 0, 0], materialIndex: 0 })),
        visBufferMinClusters: 1,
      });
      await rtDense.whenTexturesReady();
      await settleRender(r, 0.4, 2);
      assert.equal(rtDense.getState().visBufferActive, false, `${label}: VisBuffer bypassed so custom render state is honoured`);
      const denseMeshCalls = findCalls(/^fs_meshlet/);
      assert.ok(denseMeshCalls.length > 0, `${label}: dense meshlet drew on forward path`);
      check(ordCalls[0].pipeline.d, denseMeshCalls[0].pipeline.d);
      assert.deepEqual(log.errors, [], `${label} (dense): zero WebGPU errors`);
      rtDense.dispose();
    } finally {
      r.dispose();
    }
  }
});

test('1.5b: meshlet honours lightmapTexture identically to an ordinary object (scene material, own material, and VisBuffer)', async () => {
  install();
  log.errors.length = 0;
  const asset = makeAsset(10);
  const lm = makeSolidTex(220, 180, 120, 255);
  const lmMat = { color: '#cccccc', roughness: 0.5, lightmapTexture: lm, lightmapIntensity: 1.5, lightmapReplacesAmbient: true };

  // 1. Scene material shared by ordinary object and forward meshlet
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  try {
    const sc = createScene();
    sc.add('ord-lm', geom.bevelBox(1, 1, 1, 0), lmMat, { pos: [-1.5, 0, 0] });
    await r.setScene(sc);
    await r.whenReady();
    const rt = attachMeshletRuntime(r, asset, {
      id: 'ml_scene_lm',
      instances: [{ pos: [1.5, 0, 0], materialIndex: 0 }],
      visBuffer: false,
    });
    await settleRender(r, 0.1, 2);

    const ordPipe = findCalls(/^fs_pbr/)[0]?.pipeline?.d;
    const meshPipe = findCalls(/^fs_meshlet/)[0]?.pipeline?.d;
    assert.ok(ordPipe && meshPipe, 'both ordinary and meshlet drew');
    const ordCode = ordPipe.fragment.module.code;
    const meshCode = meshPipe.fragment.module.code;
    assert.equal(ordCode.includes('/*G4_LIGHTMAP*/'), false, 'ordinary WGSL replaces lightmap placeholder');
    assert.equal(ordPipe.fragment.constants?.G4_LIGHTMAP, 1, 'ordinary pipeline enables G4_LIGHTMAP override');
    assert.equal(meshCode.includes('/*G4_LIGHTMAP*/'), false, 'meshlet WGSL replaces lightmap placeholder');
    assert.ok(meshCode.includes('if(G4_LIGHTMAP)'), 'meshlet WGSL contains active lightmap sampling block');
    assert.equal(meshPipe.fragment.constants?.G4_LIGHTMAP, 1, 'meshlet pipeline enables G4_LIGHTMAP override');
    assert.deepEqual(log.errors, [], 'scene-material lightmap: zero WebGPU errors');
    rt.dispose();

    // 2. Own material with lightmapTexture on meshlet
    const rtOwn = attachMeshletRuntime(r, asset, {
      id: 'ml_own_lm',
      instances: [{ pos: [1.5, 0, 0], materialIndex: 0 }],
      materials: [lmMat],
      visBuffer: false,
    });
    await rtOwn.whenTexturesReady();
    await settleRender(r, 0.4, 2);
    const ownPipe = findCalls(/^fs_meshlet/)[0]?.pipeline?.d;
    assert.ok(ownPipe, 'own-material meshlet drew');
    const ownCode = ownPipe.fragment.module.code;
    assert.equal(ownCode.includes('/*G4_LIGHTMAP*/'), false, 'own-material meshlet replaces lightmap placeholder');
    assert.ok(ownCode.includes('oA') && ownCode.includes('if(G4_LIGHTMAP)'), 'own-material meshlet samples own albedo array for lightmap');
    assert.equal(ownPipe.fragment.constants?.G4_LIGHTMAP, 1, 'own-material meshlet enables G4_LIGHTMAP override');
    assert.deepEqual(log.errors, [], 'own-material lightmap: zero WebGPU errors');
    rtOwn.dispose();

    // 3. Desktop VisBuffer with scene lightmap material
    const rtVis = attachMeshletRuntime(r, asset, {
      id: 'ml_vis_lm',
      instances: [{ pos: [1.5, 0, 0], materialIndex: 0 }],
      visBuffer: true,
      visBufferMinClusters: 1,
    });
    await rtVis.whenTexturesReady();
    await settleRender(r, 0.7, 2);
    assert.equal(rtVis.getState().visBufferActive, true, 'VisBuffer active for plain lightmap material');
    const visPipe = findCalls(/^fs_visbuf_resolve/)[0]?.pipeline?.d;
    assert.ok(visPipe, 'VisBuffer resolve drew');
    assert.equal(visPipe.fragment.module.code.includes('/*G4_LIGHTMAP*/'), false, 'VisBuffer resolve WGSL replaces lightmap placeholder');
    assert.equal(visPipe.fragment.constants?.G4_LIGHTMAP, 1, 'VisBuffer resolve enables G4_LIGHTMAP override');
    assert.deepEqual(log.errors, [], 'VisBuffer lightmap: zero WebGPU errors');
    rtVis.dispose();
  } finally {
    r.dispose();
  }
});

test('1.5c: meshlet sets stencilLoadOp/stencilStoreOp on pass-2 Hi-Z rescue and honours stencil when pass has stencil', async () => {
  install();
  log.errors.length = 0;
  const asset = makeAsset(12);
  const stencilCfg = { compare: 'always', passOp: 'replace', writeMask: 1, reference: 1 };

  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  try {
    const sc = createScene();
    sc.add('ord-st', geom.bevelBox(1, 1, 1, 0), { color: '#9aa4b2', stencil: stencilCfg }, { pos: [-1.5, 0, 0] });
    await r.setScene(sc);
    await r.whenReady();

    // Attach meshlet with occlusionCulling: true so pass-2 Hi-Z rescue opens its own render pass on depth24plus-stencil8
    const rt = attachMeshletRuntime(r, asset, {
      id: 'ml_stencil_p2',
      instances: [{ pos: [1.5, 0, 0], materialIndex: 0 }],
      occlusionCulling: true,
      visBuffer: false,
    });
    // Frame 1 establishes previous depth; Frame 2 moves camera slightly so Hi-Z pass-2 rescue runs on depth24plus-stencil8
    r.render(CAM, 0.1, { force: true });
    await r._pipes?.idle?.();
    log.calls.length = 0;
    log.errors.length = 0;
    r.render({ ...CAM, pos: [0.2, 2, 6] }, 0.2, { force: true });
    await r._pipes?.idle?.();

    const ordPipe = findCalls(/^fs_pbr/)[0]?.pipeline?.d;
    const meshCalls = findCalls(/^fs_meshlet/);
    assert.ok(ordPipe, 'ordinary stencil object drew');
    assert.ok(meshCalls.length >= 2, `expected pass-1 and pass-2 meshlet draws (got ${meshCalls.length})`);

    const pass2Call = meshCalls.find((c) => c.args?.[1] === 16);
    assert.ok(pass2Call, 'meshlet pass-2 Hi-Z rescue render pass ran');
    const dsAtt = pass2Call.pass?.depthStencilAttachment;
    assert.equal(dsAtt?.view?.tex?.format, 'depth24plus-stencil8', 'pass-2 uses depth24plus-stencil8 attachment');
    assert.equal(dsAtt?.stencilLoadOp, 'load', 'pass-2 sets stencilLoadOp: "load"');
    assert.equal(dsAtt?.stencilStoreOp, 'store', 'pass-2 sets stencilStoreOp: "store"');
    assert.equal(meshCalls[0].pipeline.d.depthStencil?.format, 'depth24plus-stencil8', 'meshlet pipeline format matches depth24plus-stencil8');
    assert.equal(meshCalls[0].pipeline.d.depthStencil?.stencilFront?.passOp, ordPipe.depthStencil?.stencilFront?.passOp, 'meshlet stencilFront matches ordinary object');
    assert.equal(meshCalls[0].pipeline.d.depthStencil?.stencilWriteMask, ordPipe.depthStencil?.stencilWriteMask, 'meshlet stencilWriteMask matches ordinary object');
    assert.deepEqual(log.errors, [], 'zero WebGPU stencil/pass errors under strict fake-gpu');
    rt.dispose();
  } finally {
    r.dispose();
  }
});

test('1.5d: meshlet picks up DDGI (setGI("ddgi")) switched on after attachMeshletRuntime()', async () => {
  install();
  log.errors.length = 0;
  const asset = makeAsset(10);

  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  try {
    const sc = createScene();
    sc.add('ord-ddgi', geom.bevelBox(1, 1, 1, 0), { color: '#cccccc', roughness: 0.5 }, { pos: [-1.5, 0, 0] });
    await r.setScene(sc);
    const rt = attachMeshletRuntime(r, asset, {
      id: 'ml_late_ddgi',
      instances: [{ pos: [1.5, 0, 0], materialIndex: 0 }],
      visBuffer: false,
    });

    // Render before DDGI is turned on
    await settleRender(r, 0.1, 2);
    const beforePipe = findCalls(/^fs_meshlet/)[0]?.pipeline?.d;
    assert.ok(beforePipe, 'meshlet drew before DDGI');
    assert.equal(beforePipe.fragment.module.code.includes('ddgiSampleTwoCascades'), false, 'DDGI helper absent before setGI("ddgi")');

    // Switch on DDGI AFTER attachMeshletRuntime()
    await r.setGI('ddgi');
    await settleRender(r, 0.4, 2);

    const ordPipe = findCalls(/^fs_pbr/)[0]?.pipeline?.d;
    const afterPipe = findCalls(/^fs_meshlet/)[0]?.pipeline?.d;
    assert.ok(ordPipe && afterPipe, 'both ordinary and meshlet drew after setGI("ddgi")');
    assert.ok(ordPipe.fragment.module.code.includes('ddgiSampleTwoCascades'), 'ordinary object has DDGI WGSL');
    assert.equal(ordPipe.fragment.constants?.G4_DDGI, 1, 'ordinary object enables G4_DDGI override');
    assert.ok(afterPipe.fragment.module.code.includes('ddgiSampleTwoCascades'), 'meshlet picks up DDGI WGSL switched on after attaching');
    assert.equal(afterPipe.fragment.constants?.G4_DDGI, 1, 'meshlet enables G4_DDGI override');
    assert.deepEqual(log.errors, [], 'late DDGI: zero WebGPU errors');
    rt.dispose();
  } finally {
    r.dispose();
  }
});
