// Stage 1 Item 1.4 — InstanceCuller shader & pipeline parity with Pipelines._desc()
// Covers F3 (culled depth format / stencil Pass-2 rejection), F49 (lost clip/lightExt/lightmap/DDGI/custom states),
// and part of F6 (draw settings parity & shared pipeline cache clearing).
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';

install();
const geom = await import('../src/geom/index.mjs');
const { WebGpuCinemaRenderer } = await import('../src/gpu/renderer.mjs');

const CAM = {
  position: [0, 3, 14],
  target: [0, 0, 0],
  up: [0, 1, 0],
  fov: 50,
  near: 0.1,
  far: 200,
};

function make600Objects(baseMaterial = { color: '#9ab0c8', roughness: 0.45 }) {
  // 20 distinct meshes x 30 instances = 600 instances across 20 batches (>= 512 instances & >= 16 batches -> auto GPU cull).
  const meshes = [];
  for (let b = 0; b < 20; b++) {
    const s = 0.28 + b * 0.012;
    meshes.push(geom.bevelBox(s, s, s, 0.02, 1));
  }
  const objects = [];
  for (let i = 0; i < 600; i++) {
    const b = i % 20;
    const col = i % 25;
    const row = Math.floor(i / 25);
    objects.push({
      id: `o_${i}`,
      mesh: meshes[b],
      material: baseMaterial,
      pos: [(col - 12) * 0.7, (row - 12) * 0.4, -2 - (b % 5) * 0.6],
    });
  }
  return objects;
}

async function settle(r, frames = 5, t0 = 0.016) {
  let t = t0;
  for (let i = 0; i < frames; i++) {
    r.render(CAM, t, { force: true });
    t += 0.016;
    await r.whenReady();
    if (r._cullerLoading) await r._cullerLoading;
    if (r._culler?._pendingDraw?.size) await Promise.allSettled([...r._culler._pendingDraw.values()]);
    if (r._culler?._pendingDepth?.size) await Promise.allSettled([...r._culler._pendingDepth.values()]);
    if (r._lightCookiesLoading) await r._lightCookiesLoading;
    if (r._ssssLoading) await r._ssssLoading;
    await new Promise((res) => setTimeout(res, 0));
  }
}

async function mountPair(opts, setupFn) {
  const results = [];
  for (const gpuCull of [undefined, false]) {
    log.errors.length = 0;
    log.calls.length = 0;
    log.draws.length = 0;
    const r = new WebGpuCinemaRenderer({
      environment: 'studio',
      shadows: false,
      ssao: true,
      msaa: 1,
      ...opts,
      ...(gpuCull === false ? { gpuCull: false } : null),
    });
    await r.init(canvas(320, 180));
    await setupFn(r);
    await settle(r, 5);
    // Capture a clean steady-state frame (after _hasDepth is primed so Pass-2 Hi-Z runs too).
    log.errors.length = 0;
    log.calls.length = 0;
    r.render(CAM, 0.25, { force: true });
    const errors = [...log.errors];
    const calls = [...log.calls];
    results.push({ r, errors, calls, gpuCull });
  }
  return results;
}

function opaqueCalls(calls, kind, passLabel = null) {
  return calls.filter((c) => {
    const lbl = c.pass?.label ?? '';
    const passOk = passLabel ? lbl === passLabel : (lbl === 'hdr-opaque' || lbl === 'direct-opaque');
    return passOk && c.kind === kind && /^fs_pbr/.test(c.pipeline?.d?.fragment?.entryPoint ?? '');
  });
}

function summarizePipe(p) {
  const d = p.d;
  return {
    depthFormat: d.depthStencil?.format ?? null,
    depthWrite: d.depthStencil?.depthWriteEnabled ?? null,
    depthCompare: d.depthStencil?.depthCompare ?? null,
    colorFormat: d.fragment?.targets?.[0]?.format ?? null,
    sampleCount: d.multisample?.count ?? 1,
    alphaToCoverage: Boolean(d.multisample?.alphaToCoverageEnabled),
    bindGroupCount: d.layout?.bindGroupLayouts?.length ?? 0,
    group3Layout: d.layout?.bindGroupLayouts?.[3] ?? null,
    constants: d.fragment?.constants ?? null,
    code: d.fragment?.module?.code ?? '',
  };
}

test('1.4a1: 600-object auto GPU culling matches ordinary pipeline for clip planes', async () => {
  const [culled, plain] = await mountPair({}, async (r) => {
    await r.setScene({ objects: make600Objects() });
    r.setClipPlanes([[0, 1, 0, 0]]);
  });
  try {
    assert.deepEqual(culled.errors, [], `clip planes culled errors: ${culled.errors.join('; ')}`);
    assert.deepEqual(plain.errors, [], `clip planes plain errors: ${plain.errors.join('; ')}`);
    const cDraws = opaqueCalls(culled.calls, 'drawIndexedIndirect');
    const pDraws = opaqueCalls(plain.calls, 'drawIndexed');
    assert.ok(cDraws.length >= 16, `expected >= 16 culled indirect draws, got ${cDraws.length}`);
    assert.ok(pDraws.length >= 16, `expected >= 16 plain draws, got ${pDraws.length}`);
    const cp = summarizePipe(cDraws[0].pipeline), pp = summarizePipe(pDraws[0].pipeline);
    assert.equal(cp.depthFormat, pp.depthFormat);
    assert.equal(cp.colorFormat, pp.colorFormat);
    assert.equal(cp.sampleCount, pp.sampleCount);
    assert.equal(cp.code.includes('fn evalClip('), true, 'culled shader must include clip-plane WGSL');
    assert.equal(pp.code.includes('fn evalClip('), true);
    assert.equal(cp.constants?.G4_CLIP, 1, 'culled pipeline must enable G4_CLIP override');
    assert.equal(cp.constants?.G4_CLIP, pp.constants?.G4_CLIP);
  } finally {
    culled.r.dispose();
    plain.r.dispose();
  }
});

test('1.4a2: 600-object auto GPU culling matches ordinary pipeline for lamp cookies (@group(3) in Pass 1 & Pass 2)', async () => {
  const cookie = { width: 2, height: 2, rgba: new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]) };
  const [culled, plain] = await mountPair({}, async (r) => {
    await r.setScene({
      objects: make600Objects(),
      lights: [{ type: 'spot', pos: [0, 6, 4], dir: [0, -1, -0.4], color: [1, 1, 1], intensity: 12, range: 30, cookie }],
    });
  });
  try {
    assert.deepEqual(culled.errors, [], `cookie culled errors: ${culled.errors.join('; ')}`);
    assert.deepEqual(plain.errors, [], `cookie plain errors: ${plain.errors.join('; ')}`);
    const cPass1 = opaqueCalls(culled.calls, 'drawIndexedIndirect', 'hdr-opaque');
    const cPass2 = opaqueCalls(culled.calls, 'drawIndexedIndirect', 'hdr-opaque-pass2');
    const pPass1 = opaqueCalls(plain.calls, 'drawIndexed', 'hdr-opaque');
    assert.ok(cPass1.length >= 16, `expected Pass-1 culled draws, got ${cPass1.length}`);
    assert.ok(cPass2.length >= 16, `expected Pass-2 Hi-Z culled draws, got ${cPass2.length}`);
    const cp = summarizePipe(cPass1[0].pipeline), pp = summarizePipe(pPass1[0].pipeline);
    assert.equal(cp.bindGroupCount, 4, 'culled pipeline with lamp cookie must have 4 bind group layouts');
    assert.equal(cp.bindGroupCount, pp.bindGroupCount);
    assert.equal(cp.group3Layout, culled.r._pipes.layouts.lightExt, 'culled @group(3) layout must match lightExt');
    assert.equal(culled.r._pipes.group3LayoutOf(cPass1[0].pipeline), culled.r._pipes.layouts.lightExt, 'culled pipeline must be tagged for 1.1 bindPipelineGroups23');
    assert.equal(cp.code.includes('evPtFastExt'), true, 'culled shader must include lightExt WGSL');
    assert.equal(cp.constants?.G4_LIGHT_EXT, 1, 'culled pipeline must enable G4_LIGHT_EXT');
    assert.ok(cPass1[0].groups[2], 'Pass-1 culled draw must bind @group(2)');
    assert.ok(cPass1[0].groups[3], 'Pass-1 culled draw must bind @group(3)');
    assert.ok(cPass2[0].groups[2], 'Pass-2 culled draw must bind @group(2)');
    assert.ok(cPass2[0].groups[3], 'Pass-2 culled draw must bind @group(3)');
  } finally {
    culled.r.dispose();
    plain.r.dispose();
  }
});

test('1.4a3: 600-object auto GPU culling matches ordinary pipeline for baked lightmaps', async () => {
  const lm = { width: 2, height: 2, rgba: new Uint8Array(16).fill(210) };
  const [culled, plain] = await mountPair({}, async (r) => {
    await r.setScene({ objects: make600Objects({ color: '#cccccc', roughness: 0.5, lightmapTexture: lm, lightmapIntensity: 1.5 }) });
  });
  try {
    assert.deepEqual(culled.errors, [], `lightmap culled errors: ${culled.errors.join('; ')}`);
    assert.deepEqual(plain.errors, [], `lightmap plain errors: ${plain.errors.join('; ')}`);
    const cDraws = opaqueCalls(culled.calls, 'drawIndexedIndirect');
    const pDraws = opaqueCalls(plain.calls, 'drawIndexed');
    assert.ok(cDraws.length >= 16);
    const cp = summarizePipe(cDraws[0].pipeline), pp = summarizePipe(pDraws[0].pipeline);
    assert.equal(cp.code.includes('if(G4_LIGHTMAP)'), true, 'culled shader must include lightmap WGSL');
    assert.equal(pp.code.includes('if(G4_LIGHTMAP)'), true);
    assert.equal(cp.constants?.G4_LIGHTMAP, 1, 'culled pipeline must enable G4_LIGHTMAP');
    assert.equal(cp.constants?.G4_LIGHTMAP, pp.constants?.G4_LIGHTMAP);
  } finally {
    culled.r.dispose();
    plain.r.dispose();
  }
});

test('1.4a4: 600-object auto GPU culling picks up late DDGI bounced light after shared pipeline cache clear', async () => {
  const [culled, plain] = await mountPair({}, async (r) => {
    await r.setScene({ objects: make600Objects() });
  });
  try {
    const before = opaqueCalls(culled.calls, 'drawIndexedIndirect');
    assert.ok(before.length >= 16, 'culler must be active before enabling DDGI');
    assert.equal(before[0].pipeline.d.fragment.module.code.includes('ddgiSampleTwoCascades'), false);

    await culled.r.setGI('ddgi');
    await plain.r.setGI('ddgi');
    await settle(culled.r, 4, 0.35);
    await settle(plain.r, 4, 0.35);

    log.errors.length = 0; log.calls.length = 0;
    culled.r.render(CAM, 0.6, { force: true });
    const cErr = [...log.errors], cAfter = opaqueCalls(log.calls, 'drawIndexedIndirect');

    log.errors.length = 0; log.calls.length = 0;
    plain.r.render(CAM, 0.6, { force: true });
    const pErr = [...log.errors], pAfter = opaqueCalls(log.calls, 'drawIndexed');

    assert.deepEqual(cErr, [], `late DDGI culled errors: ${cErr.join('; ')}`);
    assert.deepEqual(pErr, [], `late DDGI plain errors: ${pErr.join('; ')}`);
    assert.ok(cAfter.length >= 16);
    const cp = summarizePipe(cAfter[0].pipeline), pp = summarizePipe(pAfter[0].pipeline);
    assert.equal(cp.code.includes('ddgiSampleTwoCascades'), true, 'culled shader must pick up late DDGI injection after cache clear');
    assert.equal(pp.code.includes('ddgiSampleTwoCascades'), true);
    assert.equal(cp.constants?.G4_DDGI, 1, 'culled pipeline must enable G4_DDGI');
    assert.equal(cp.constants?.G4_DDGI, pp.constants?.G4_DDGI);
  } finally {
    culled.r.dispose();
    plain.r.dispose();
  }
});

test('1.4b: custom draw states (polygonOffset, depthWrite:false, colorWrite:false, stencil) route down ordinary path alongside culled batches', async () => {
  const customObjects = [
    { id: 'po_obj', mesh: geom.bevelBox(0.8, 0.8, 0.8, 0.02, 1), material: { color: '#ff4444', polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 4 }, pos: [-3, 0, 2] },
    { id: 'dw_obj', mesh: geom.bevelBox(0.8, 0.8, 0.8, 0.02, 1), material: { color: '#44ff44', depthWrite: false }, pos: [-1, 0, 2] },
    { id: 'cw_obj', mesh: geom.bevelBox(0.8, 0.8, 0.8, 0.02, 1), material: { color: '#4444ff', colorWrite: false }, pos: [1, 0, 2] },
    {
      id: 'st_obj',
      mesh: geom.bevelBox(0.8, 0.8, 0.8, 0.02, 1),
      material: {
        color: '#ffff44',
        stencil: { front: { compare: 'always', passOp: 'replace' }, back: { compare: 'always', passOp: 'replace' }, writeMask: 0x04, readMask: 0xff, reference: 4 },
      },
      pos: [3, 0, 2],
    },
  ];
  const [culled, plain] = await mountPair({}, async (r) => {
    await r.setScene({ objects: [...make600Objects(), ...customObjects] });
  });
  try {
    assert.deepEqual(culled.errors, [], `custom-state culled errors: ${culled.errors.join('; ')}`);
    assert.deepEqual(plain.errors, [], `custom-state plain errors: ${plain.errors.join('; ')}`);

    const cIndirect = opaqueCalls(culled.calls, 'drawIndexedIndirect', 'hdr-opaque');
    const cOrdinary = opaqueCalls(culled.calls, 'drawIndexed', 'hdr-opaque');
    const pOrdinary = opaqueCalls(plain.calls, 'drawIndexed', 'hdr-opaque');

    assert.ok(cIndirect.length >= 16, `600 plain objects must stay GPU-culled, got ${cIndirect.length}`);
    assert.equal(cIndirect[0].pipeline.d.depthStencil?.format, 'depth24plus-stencil8', 'culled batches must match active stencil depth format');
    assert.ok(cOrdinary.length >= 4, `all 4 custom-state objects must route down ordinary path, got ${cOrdinary.length}`);

    const hasPolyOffset = (arr) => arr.some((c) => c.pipeline.d.depthStencil?.depthBias === -4 && c.pipeline.d.depthStencil?.depthBiasSlopeScale === -2);
    const hasNoDepthWrite = (arr) => arr.some((c) => c.pipeline.d.depthStencil?.depthWriteEnabled === false);
    const hasNoColorWrite = (arr) => arr.some((c) => c.pipeline.d.fragment?.targets?.[0]?.writeMask === 0);
    const hasStencilWrite = (arr) => arr.some((c) => c.pipeline.d.depthStencil?.stencilWriteMask === 0x04 && c.pipeline.d.depthStencil?.stencilFront?.passOp === 'replace');

    assert.equal(hasPolyOffset(cOrdinary), true, 'polygonOffset object routed with matching depthBias/slopeScale');
    assert.equal(hasNoDepthWrite(cOrdinary), true, 'depthWrite:false object routed with depthWriteEnabled:false');
    assert.equal(hasNoColorWrite(cOrdinary), true, 'colorWrite:false object routed with writeMask:0');
    assert.equal(hasStencilWrite(cOrdinary), true, 'stencil object routed with stencilFront/stencilWriteMask');

    assert.equal(hasPolyOffset(pOrdinary), true);
    assert.equal(hasNoDepthWrite(pOrdinary), true);
    assert.equal(hasNoColorWrite(pOrdinary), true);
    assert.equal(hasStencilWrite(pOrdinary), true);
  } finally {
    culled.r.dispose();
    plain.r.dispose();
  }
});

test('1.4c: large scene with 1 skin (SSSS) + 1 stencil object at 1x MSAA runs Pass 1, Pass 2, and SSSS with 0 validation errors (HDR + direct)', async () => {
  // --- HDR path: 600 objects + 1 skin (ssss:true) + 1 stencil object at msaa: 1 ---
  {
    const [culled] = await mountPair({ msaa: 1, ssao: true }, async (r) => {
      await r.setScene({
        objects: [
          ...make600Objects(),
          { id: 'skin_head', mesh: geom.sphere(0.6, 12, 8), material: { color: '#dfb19a', roughness: 0.45, ssss: true }, pos: [-1.2, 0.5, 3] },
          {
            id: 'stencil_mask',
            mesh: geom.bevelBox(0.8, 0.8, 0.8, 0.02, 1),
            material: {
              color: '#55ccff',
              stencil: { front: { compare: 'always', passOp: 'replace' }, writeMask: 0x02, reference: 2 },
            },
            pos: [1.2, 0.5, 3],
          },
        ],
      });
    });
    try {
      assert.deepEqual(culled.errors, [], `HDR skin+stencil large-scene errors: ${culled.errors.join('; ')}`);
      const labels = [...new Set(culled.calls.map((c) => c.pass?.label))];
      assert.ok(labels.includes('hdr-opaque'), 'hdr-opaque must execute');
      assert.ok(labels.includes('hdr-opaque-pass2'), `hdr-opaque-pass2 must execute (seen: ${labels.join(', ')})`);
      assert.ok(labels.includes('ssss-diffuse-prepass'), `SSSS must execute (seen: ${labels.join(', ')})`);

      const p1 = culled.calls.find((c) => c.pass?.label === 'hdr-opaque')?.pass;
      const p2 = culled.calls.find((c) => c.pass?.label === 'hdr-opaque-pass2')?.pass;
      assert.equal(p1.depthStencilAttachment.stencilStoreOp, 'store', 'hdr-opaque must store stencil when Pass 2 / SSSS follows');
      assert.equal(p2.depthStencilAttachment.stencilLoadOp, 'load', 'hdr-opaque-pass2 must load stencil');
      assert.equal(p2.depthStencilAttachment.stencilStoreOp, 'store', 'hdr-opaque-pass2 must preserve stencil for SSSS');
    } finally {
      culled.r.dispose();
    }
  }

  // --- Direct path: 600 objects + 1 stencil object at msaa: 1 (no SSAO/SSGI/bloom/shadows) ---
  {
    log.errors.length = 0;
    log.calls.length = 0;
    const r = new WebGpuCinemaRenderer({
      environment: { preset: 'studio', bloomStrength: 0 },
      shadows: false,
      ssao: false,
      ssgi: false,
      msaa: 1,
    });
    await r.init(canvas(320, 180));
    try {
      await r.setScene({
        environment: { preset: 'studio', bloomStrength: 0 },
        objects: [
          ...make600Objects(),
          {
            id: 'direct_st',
            mesh: geom.bevelBox(0.8, 0.8, 0.8, 0.02, 1),
            material: {
              color: '#ffcc33',
              stencil: { front: { compare: 'always', passOp: 'replace' }, writeMask: 0x02, reference: 2 },
            },
            pos: [0, 0, 3],
          },
        ],
      });
      r.requestDepthResolve(true);
      await settle(r, 5);
      // One more frame after _hasDepth is set so direct-opaque-pass2 runs!
      log.errors.length = 0;
      log.calls.length = 0;
      r.render(CAM, 0.3, { force: true });
      const errors = [...log.errors];
      const calls = [...log.calls];
      assert.deepEqual(errors, [], `Direct stencil large-scene errors: ${errors.join('; ')}`);
      const labels = [...new Set(calls.map((c) => c.pass?.label))];
      assert.ok(labels.includes('direct-opaque'), `direct-opaque must execute (seen: ${labels.join(', ')})`);
      assert.ok(labels.includes('direct-opaque-pass2'), `direct-opaque-pass2 must execute (seen: ${labels.join(', ')})`);
      const p1 = calls.find((c) => c.pass?.label === 'direct-opaque')?.pass;
      const p2 = calls.find((c) => c.pass?.label === 'direct-opaque-pass2')?.pass;
      assert.equal(p1.depthStencilAttachment.stencilStoreOp, 'store', 'direct-opaque must store stencil when Pass 2 follows');
      assert.equal(p2.depthStencilAttachment.stencilLoadOp, 'load', 'direct-opaque-pass2 must load stencil');
      assert.ok(p2.depthStencilAttachment.stencilStoreOp, 'direct-opaque-pass2 must set stencilStoreOp');
    } finally {
      r.dispose();
    }
  }
});

test('1.4d: MSAA=4 & canvas format parity on direct path (including cutout alphaToCoverage)', async () => {
  const cutoutMat = { color: '#88cc88', alphaMode: 'MASK', alphaCutoff: 0.5 };
  const [culled, plain] = await mountPair({ msaa: 4, ssao: false, ssgi: false, environment: { preset: 'studio', bloomStrength: 0 }, shadows: false }, async (r) => {
    const objs = make600Objects();
    objs.push({ id: 'cutout_leaf', mesh: geom.bevelBox(0.5, 0.5, 0.5, 0.02, 1), material: cutoutMat, pos: [0, 1, 2] });
    await r.setScene({ environment: { preset: 'studio', bloomStrength: 0 }, objects: objs });
  });
  try {
    assert.deepEqual(culled.errors, [], `MSAA=4 direct culled errors: ${culled.errors.join('; ')}`);
    assert.deepEqual(plain.errors, [], `MSAA=4 direct plain errors: ${plain.errors.join('; ')}`);
    const cDraws = opaqueCalls(culled.calls, 'drawIndexedIndirect', 'direct-opaque');
    const pDraws = opaqueCalls(plain.calls, 'drawIndexed', 'direct-opaque');
    assert.ok(cDraws.length >= 16);
    const cCut = cDraws.find((c) => c.pipeline.d.fragment?.entryPoint === 'fs_pbr_cutout_direct');
    const pCut = pDraws.find((c) => c.pipeline.d.fragment?.entryPoint === 'fs_pbr_cutout_direct');
    assert.ok(cCut && pCut, 'both paths must draw the cutout batch');
    assert.equal(summarizePipe(cCut.pipeline).sampleCount, 4);
    assert.equal(summarizePipe(cCut.pipeline).alphaToCoverage, summarizePipe(pCut.pipeline).alphaToCoverage);
    assert.equal(summarizePipe(cCut.pipeline).colorFormat, summarizePipe(pCut.pipeline).colorFormat);
  } finally {
    culled.r.dispose();
    plain.r.dispose();
  }
});
