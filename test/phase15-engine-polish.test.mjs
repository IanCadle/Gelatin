import test from 'node:test';
import assert from 'node:assert/strict';
import {
  bevelBox, compileVertexField, createScene, defineMaterial, environmentAtTimeOfDay, lerpEnvironment, mountViewer, packCompactScatter, sphere,
} from '../src/index.mjs';
import { ENVIRONMENT_KEYS, normalizeEnvironment } from '../src/core/index.mjs';
import { buildDisplacedVertexWgsl } from '../src/field/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { extractFieldUniforms } from '../src/gpu/field-uniforms.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { buildCustomFieldBakeWgsl } from '../src/gpu/pbr-baker.mjs';
import { FallbackRenderer } from '../src/viewer/fallback.mjs';
import { canvas as gpuCanvas, install as installFakeGpu, log as gpuLog } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage, stage } from './helpers/page.mjs';

function resetFakeGpu() {
  gpuLog.submits = 0;
  gpuLog.errors.length = 0;
  gpuLog.shaderLayers.length = 0;
  gpuLog.draws.length = 0;
  gpuLog.calls.length = 0;
}

function captureWarnings(fn) {
  const real = console.warn;
  const list = [];
  console.warn = (...a) => list.push(a.join(' '));
  try { return { result: fn(), warnings: list }; }
  finally { console.warn = real; }
}

async function captureWarningsAsync(fn) {
  const real = console.warn;
  const list = [];
  console.warn = (...a) => list.push(a.join(' '));
  try { return { result: await fn(), warnings: list }; }
  finally { console.warn = real; }
}

function makeHeavyFieldScene(customField) {
  const scene = createScene('outdoor', { bloomStrength: 0.25 });
  for (let i = 0; i < 25; i++) {
    // Distinct mesh per object keeps 25 separate batches (lists.main.length >= 24, >= 40k tris).
    const hiMesh = sphere(1 + i * 0.01, 32, 28); // ~1792 tris * 25 = 44,800 >= 40,000 tris
    const mat = customField
      ? defineMaterial((f) => ({ color: f.mix([0.2, 0.5, 0.8], [0.8, 0.4, 0.2], f.uv.x), roughness: 0.45, height: f.uv.x.mul(0.5) }), { relief: 'pom' })
      : { color: '#6688aa', roughness: 0.45 };
    scene.add(`obj_${i}`, hiMesh, mat, { pos: [(i % 5) * 2.5, 0, Math.floor(i / 5) * 2.5] });
  }
  return scene;
}

test('1. Empty zPre skip: HDR scene with >=24 POM fieldGraph meshes opens 0 empty depth-only passes, while opaque pO still runs zPre', async () => {
  resetFakeGpu();
  installFakeGpu();
  try {
    // Case A: 25 heavy custom fieldGraph meshes (none use pO/pOCW/pD)
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
    await r.init(gpuCanvas(320, 180));
    await r.setScene(makeHeavyFieldScene(true));
    await r.whenReady();

    let emptyDepthPasses = 0;
    let totalDepthOnlyPasses = 0;
    const origCreateEnc = r.device.createCommandEncoder.bind(r.device);
    r.device.createCommandEncoder = () => {
      const enc = origCreateEnc();
      const origBegin = enc.beginRenderPass.bind(enc);
      enc.beginRenderPass = (desc) => {
        const isMainDepthOnly = (desc.colorAttachments?.length ?? 0) === 0 && desc.depthStencilAttachment?.view === r._rt.dv;
        if (isMainDepthOnly) totalDepthOnlyPasses++;
        let drawCount = 0;
        const p = origBegin(desc);
        return new Proxy(p, {
          get(t, k) {
            if (k === 'draw' || k === 'drawIndexed' || k === 'drawIndirect' || k === 'drawIndexedIndirect' || k === 'executeBundles') {
              return (...a) => { drawCount++; return t[k](...a); };
            }
            if (k === 'end') {
              return () => { if (isMainDepthOnly && drawCount === 0) emptyDepthPasses++; return t.end(); };
            }
            return t[k];
          },
        });
      };
      return enc;
    };

    r.render({ pos: [5, 5, 16], target: [5, 0, 5] }, 0.1);
    assert.equal(totalDepthOnlyPasses, 0, 'custom-field-only HDR scene should not open a zPre pass');
    assert.equal(emptyDepthPasses, 0, 'must never open an empty depth-only render pass');
    assert.equal(r._pipes.ready.has('zPreO'), false, 'must not compile unused zPreO pipeline');
    assert.deepEqual(gpuLog.errors, []);
    r.dispose();

    // Case B: 25 heavy standard pO meshes SHOULD still run zPre normally (incl. RenderBundle encode-before-finish order!)
    const r2 = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
    await r2.init(gpuCanvas(320, 180));
    let bundleFinishedBeforeDraw = false;
    let bundleDrawCount = 0;
    r2.device.createRenderBundleEncoder = () => {
      let finished = false;
      const b = {
        setBindGroup() { if (finished) bundleFinishedBeforeDraw = true; },
        setVertexBuffer() { if (finished) bundleFinishedBeforeDraw = true; },
        setIndexBuffer() { if (finished) bundleFinishedBeforeDraw = true; },
        setPipeline() { if (finished) bundleFinishedBeforeDraw = true; },
        drawIndexed() { if (finished) bundleFinishedBeforeDraw = true; bundleDrawCount++; },
        finish() { finished = true; return { kind: 'bundle' }; },
      };
      return b;
    };
    await r2.setScene(makeHeavyFieldScene(false));
    await r2.whenReady();
    // First frame schedules zPreO, wait for it to finish, then verify second frame executes zPreO with >0 draws
    r2.render({ pos: [5, 5, 16], target: [5, 0, 5] }, 0.1);
    await r2.whenReady();

    let pODepthPasses = 0;
    let pODepthDraws = 0;
    const origCreateEnc2 = r2.device.createCommandEncoder.bind(r2.device);
    r2.device.createCommandEncoder = () => {
      const enc = origCreateEnc2();
      const origBegin = enc.beginRenderPass.bind(enc);
      enc.beginRenderPass = (desc) => {
        const isMainDepthOnly = (desc.colorAttachments?.length ?? 0) === 0 && desc.depthStencilAttachment?.view === r2._rt.dv;
        if (isMainDepthOnly) pODepthPasses++;
        const p = origBegin(desc);
        return new Proxy(p, {
          get(t, k) {
            if (isMainDepthOnly && (k === 'drawIndexed' || k === 'executeBundles')) {
              return (...a) => { pODepthDraws++; return t[k](...a); };
            }
            return t[k];
          },
        });
      };
      return enc;
    };
    r2.render({ pos: [5, 5, 16], target: [5, 0, 5] }, 0.2);
    assert.equal(pODepthPasses, 1, 'heavy standard pO scene should run zPre pass');
    assert.ok(pODepthDraws > 0, 'zPre pass on standard pO scene should record draws');
    assert.equal(bundleFinishedBeforeDraw, false, 'RenderBundleEncoder must record draws BEFORE calling finish()');
    assert.ok(bundleDrawCount > 0, 'RenderBundleEncoder must encode drawIndexed calls');
    assert.deepEqual(gpuLog.errors, []);
    r2.dispose();
  } finally {
    resetFakeGpu();
  }
});

test('2. createScene(preset, overrides) merges env overrides, style, lights, materials & preserves null environment', () => {
  const s1 = createScene('studio', { bloomStrength: 0, sunIntensity: 2.5, exposure: 1.4 });
  assert.deepEqual(s1.environment, { preset: 'studio', bloomStrength: 0, sunIntensity: 2.5, exposure: 1.4 });
  const { result: env1, warnings: w1 } = captureWarnings(() => normalizeEnvironment(s1.environment));
  assert.deepEqual(w1, []);
  assert.equal(env1.preset, 'studio');
  assert.equal(env1.bloomStrength, 0);
  assert.equal(env1.sunIntensity, 2.5);
  assert.equal(env1.exposure, 1.4);

  const s2 = createScene(
    { preset: 'coastal', fogDensity: 0.01 },
    {
      fogDensity: 0.002,
      style: { mode: 'toon', bands: 4 },
      lights: [{ type: 'point', pos: [1, 2, 3], color: '#ffaa66', intensity: 4 }],
      materials: [{ color: '#ff0000' }],
      customMeta: 'kept',
    },
  );
  assert.equal(s2.environment.preset, 'coastal');
  assert.equal(s2.environment.fogDensity, 0.002);
  assert.equal(s2.style.mode, 'toon');
  assert.equal(s2.lights.length, 1);
  assert.equal(s2.materials.length, 1);
  assert.equal(s2.customMeta, 'kept');

  // Nested overrides.environment + flat env keys
  const s3 = createScene('dusk', { environment: { bloomStrength: 0.05 }, vignette: 0 });
  assert.equal(s3.environment.preset, 'dusk');
  assert.equal(s3.environment.bloomStrength, 0.05);
  assert.equal(s3.environment.vignette, 0);

  // Explicit null environment with non-env options preserves null environment
  const sNull = createScene(null, { materials: [{ color: '#00ff00' }] });
  assert.equal(sNull.environment, null);
  assert.equal(sNull.materials.length, 1);
});

test('3. mountViewer forwards toneMapping with 0 warnings and exposes whenReady() across WebGPU, WebGL2 & Software', async () => {
  const scene = createScene('studio', { bloomStrength: 0 });
  scene.add('ball', sphere(1), { color: '#4488cc' });

  // WebGPU
  resetFakeGpu();
  installFakeGpu();
  openPage();
  let v;
  try {
    const el = stage();
    const { result, warnings } = await captureWarningsAsync(() => mountViewer(el, scene, {
      preferredBackend: 'webgpu', toneMapping: 'none', quality: 'low', continuous: false,
    }));
    v = result;
    const unknownWarnings = warnings.filter((m) => m.includes('Unknown'));
    assert.deepEqual(unknownWarnings, [], `mountViewer should accept toneMapping with 0 unknown warnings, got: ${warnings.join('; ')}`);
    assert.equal(v.backend, 'webgpu');
    assert.equal(typeof v.whenReady, 'function');
    await v.whenReady();
    assert.equal(v.renderer._toneMode, 2, 'toneMapping: "none" sets renderer._toneMode = 2 (agx=0, pbrNeutral=1, none=2)');
  } finally {
    v?.dispose();
    resetFakeGpu();
  }

  // WebGL 2
  openPage();
  v = null;
  try {
    const gl = webgl2Canvas(320, 200);
    v = await mountViewer(gl, scene, { preferredBackend: 'webgl2', toneMapping: 'pbrNeutral', continuous: false });
    assert.equal(v.backend, 'webgl2');
    assert.equal(typeof v.whenReady, 'function');
    await v.whenReady();
  } finally {
    v?.dispose();
  }

  // Software
  openPage();
  v = null;
  try {
    const el = stage();
    v = await mountViewer(el, scene, { preferredBackend: 'software', toneMapping: 'agx', continuous: false });
    assert.equal(v.backend, 'software');
    assert.equal(typeof v.whenReady, 'function');
    await v.whenReady();
    assert.equal(typeof FallbackRenderer.prototype.whenReady, 'function');
  } finally {
    v?.dispose();
  }
});

test('4. addRenderPass/addShadowPass support prebuilt pipeline, directBindGroupLayout, and customNeedsDepth dRes', async () => {
  resetFakeGpu();
  installFakeGpu();
  try {
    const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, ssr: false, taa: false });
    await r.init(gpuCanvas(256, 160));
    const scene = createScene('studio', { bloomStrength: 0, vignette: 0 });
    scene.add('box', bevelBox(1, 1, 1), { color: '#aa6633' });
    await r.setScene(scene);

    // 4a. Prebuilt pipeline on addRenderPass without wgsl
    const prebuiltPipe = r.device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: r.device.createShaderModule({ code: '@vertex fn v() -> @builtin(position) vec4f { return vec4f(0.0); }' }), entryPoint: 'v' },
      fragment: { module: r.device.createShaderModule({ code: '@fragment fn f() -> @location(0) vec4f { return vec4f(1.0); }' }), entryPoint: 'f', targets: [{ format: 'rgba16float' }] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
      multisample: { count: 4 },
    });
    let seenPrebuilt = null;
    let seenIsDirect = null;
    const hPre = r.addRenderPass({
      id: 'prebuilt-pass',
      stage: 'postOpaque',
      pipeline: prebuiltPipe,
      draw(pass, ctx) {
        seenPrebuilt = ctx.pipeline;
        seenIsDirect = ctx.isDirect;
        pass.draw(3);
      },
    });
    assert.equal(hPre.pipeline, prebuiltPipe);

    // 4b. Prebuilt pipeline on addShadowPass without wgsl
    const prebuiltShadow = r.device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: r.device.createShaderModule({ code: '@vertex fn vs_shadow() -> @builtin(position) vec4f { return vec4f(0.0); }' }), entryPoint: 'vs_shadow' },
      depthStencil: { format: 'depth16unorm', depthWriteEnabled: true, depthCompare: 'less' },
    });
    let shadowDraws = 0;
    const hSh = r.addShadowPass({
      id: 'prebuilt-shadow',
      pipeline: prebuiltShadow,
      draw(pass) { shadowDraws++; pass.draw(3); },
    });
    assert.equal(hSh.pipeline, prebuiltShadow);

    // 4c. directFragmentEntry + layout:'auto' + @group(1) when caller reads directBindGroupLayout -> keeps supportsDirect = true, 0 warnings
    const directWgsl = `
@group(1) @binding(0) var<uniform> u_p: vec4f;
@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(0.0, 0.0, 0.5, 1.0); }
@fragment fn fs_main() -> @location(0) vec4f { return u_p; }
@fragment fn fs_direct() -> @location(0) vec4f { return u_p; }
`;
    const { result: hGoodDirect, warnings: wGood } = captureWarnings(() => r.addRenderPass({
      id: 'auto-direct-good',
      stage: 'postOpaque',
      wgsl: directWgsl,
      directFragmentEntry: 'fs_direct',
      createResources(ctx) {
        assert.ok(ctx.directPipeline, 'directPipeline exposed in createResources');
        assert.ok(ctx.directBindGroupLayout, 'directBindGroupLayout exposed in createResources');
        return { directBindGroup: null };
      },
      draw() {},
    }));
    assert.equal(hGoodDirect.supportsDirect, true);
    assert.deepEqual(wGood, []);

    // 4d. directFragmentEntry + layout:'auto' + @group(1) when caller IGNORES directBindGroupLayout -> warns & falls back to HDR (supportsDirect = false)
    const { result: hBadDirect, warnings: wBad } = captureWarnings(() => r.addRenderPass({
      id: 'auto-direct-ignored',
      stage: 'postOpaque',
      wgsl: directWgsl,
      directFragmentEntry: 'fs_direct',
      createResources({ bindGroupLayout }) {
        assert.ok(bindGroupLayout);
        return { bg: null };
      },
      draw() {},
    }));
    assert.equal(hBadDirect.supportsDirect, false, 'must disable direct path when caller ignores directBindGroupLayout');
    assert.ok(wBad.some((m) => m.includes('directBindGroupLayout')), `expected warning mentioning directBindGroupLayout, got: ${wBad.join('; ')}`);

    // 4e. Explicit bindGroupLayoutEntries + directFragmentEntry keeps supportsDirect = true with 0 warnings
    const { result: hExplicit, warnings: wExplicit } = captureWarnings(() => r.addRenderPass({
      id: 'explicit-direct',
      stage: 'postOpaque',
      wgsl: directWgsl,
      directFragmentEntry: 'fs_direct',
      bindGroupLayoutEntries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
      createResources({ bindGroupLayout }) { return { bindGroupLayout }; },
      draw() {},
    }));
    assert.equal(hExplicit.supportsDirect, true);
    assert.deepEqual(wExplicit, []);

    // 4f. customNeedsDepth requests dRes pipeline during setScene() when msaa > 1
    r.addRenderPass({
      id: 'needs-depth-pass',
      stage: 'transparent',
      needsDepth: true,
      wgsl: '@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(0.0); }\n@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0); }',
      draw() {},
    });
    await r.setScene(scene);
    await r.whenReady();
    assert.equal(r._pipes.ready.has('dRes'), true, 'setScene() must compile dRes when a custom pass has needsDepth: true under MSAA');

    r.render({ pos: [0, 2, 5], target: [0, 0, 0] }, 0.1);
    assert.equal(seenPrebuilt, prebuiltPipe);
    assert.equal(typeof seenIsDirect, 'boolean');
    assert.ok(shadowDraws > 0, 'prebuilt shadow pass should draw during shadow map update');
    assert.deepEqual(gpuLog.errors, []);
    r.dispose();
  } finally {
    resetFakeGpu();
  }
});

test('5. whenReady() awaits both textures and pending async pipelines, and works before setScene()', async () => {
  resetFakeGpu();
  installFakeGpu();
  try {
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
    await r.init(gpuCanvas(160, 120));

    // Before setScene() (!r._world): must still resolve cleanly
    await r.whenReady();

    const scene = createScene('studio', { bloomStrength: 0 });
    scene.add('s', sphere(1), { color: '#44aa88' });
    await r.setScene(scene);

    let texDone = false;
    let pipeDone = false;
    r._textures.ready = new Promise((res) => setTimeout(() => { texDone = true; res(); }, 15));
    const pendingPipe = new Promise((res) => setTimeout(() => { pipeDone = true; r._pipes.building.delete('_testPending'); res(); }, 25));
    r._pipes.building.set('_testPending', pendingPipe);

    await r.whenReady();
    assert.equal(texDone, true, 'whenReady must await material textures');
    assert.equal(pipeDone, true, 'whenReady must await pending async pipelines');
    assert.equal(r._pipes.building.size, 0);
    r.dispose();
  } finally {
    resetFakeGpu();
  }
});

test('6. shadowNormalBias normalizes, interpolates, keeps ENVIRONMENT_KEYS, and overrides frame buffer slots f[125] & f[289]', async () => {
  const { result: eDefault, warnings: w0 } = captureWarnings(() => normalizeEnvironment('outdoor'));
  assert.deepEqual(w0, []);
  assert.equal(eDefault.shadowNormalBias, null);
  assert.deepEqual(new Set(Object.keys(eDefault)), ENVIRONMENT_KEYS);

  const { result: eZero, warnings: wZero } = captureWarnings(() => normalizeEnvironment({ shadowNormalBias: 0 }));
  assert.deepEqual(wZero, []);
  assert.equal(eZero.shadowNormalBias, 0);

  const { result: eSet, warnings: wSet } = captureWarnings(() => normalizeEnvironment({ shadowNormalBias: 0.08 }));
  assert.deepEqual(wSet, []);
  assert.equal(eSet.shadowNormalBias, 0.08);

  const { result: eNeg, warnings: wNeg } = captureWarnings(() => normalizeEnvironment({ shadowNormalBias: -0.05 }));
  assert.equal(eNeg.shadowNormalBias, null);
  assert.ok(wNeg.length > 0, 'negative shadowNormalBias should warn and be ignored');

  const lerped = lerpEnvironment({ shadowNormalBias: 0.02 }, { shadowNormalBias: 0.10 }, 0.5);
  assert.ok(Math.abs(lerped.shadowNormalBias - 0.06) < 1e-6);
  assert.deepEqual(new Set(Object.keys(lerped)), ENVIRONMENT_KEYS);

  const tod = environmentAtTimeOfDay(12);
  assert.equal(tod.shadowNormalBias, null);
  assert.deepEqual(new Set(Object.keys(tod)), ENVIRONMENT_KEYS);

  // Verify WebGPU renderer writes shadowNormalBias to f[125] and f[289]
  resetFakeGpu();
  installFakeGpu();
  try {
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
    await r.init(gpuCanvas(256, 160));
    const scene = createScene('outdoor', { shadowNormalBias: 0.075 });
    scene.add('b', bevelBox(2, 2, 2), { color: '#cccccc' });
    await r.setScene(scene);
    r.render({ pos: [0, 3, 8], target: [0, 0, 0] }, 0.1);

    const frameF32 = new Float32Array(r._frameBuffer.mem.buffer);
    assert.ok(Math.abs(frameF32[125] - 0.075) < 1e-6, `f[125] should equal shadowNormalBias (0.075), got ${frameF32[125]}`);
    assert.ok(Math.abs(frameF32[289] - 0.075) < 1e-6, `f[289] should equal shadowNormalBias (0.075), got ${frameF32[289]}`);

    // Resetting to null restores adaptive scaling (f[289] > f[125] > 0)
    r.setEnvironment({ shadowNormalBias: null });
    r.render({ pos: [0, 3, 8], target: [0, 0, 0] }, 0.2);
    const adaptiveF32 = new Float32Array(r._frameBuffer.mem.buffer);
    assert.ok(adaptiveF32[125] > 0 && adaptiveF32[289] > adaptiveF32[125], `adaptive shadowNormalBias should differ across cascades (${adaptiveF32[125]}, ${adaptiveF32[289]})`);
    r.dispose();
  } finally {
    resetFakeGpu();
  }
});

test('7. setVisible() controls scatter layers (incl. visible: false) and skips shadowVersion bumps for castShadow: false', async () => {
  resetFakeGpu();
  installFakeGpu();
  try {
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
    await r.init(gpuCanvas(256, 160));
    const scene = createScene('outdoor', { bloomStrength: 0 });
    scene.add('cast_obj', bevelBox(1, 1, 1), { color: '#cc8844' }, { castShadow: true });
    scene.add('nocast_obj', bevelBox(1, 1, 1), { color: '#4488cc' }, { pos: [3, 0, 0], castShadow: false });
    scene.addScatter('grass', bevelBox(0.2, 0.5, 0.2), { color: '#33aa44' }, packCompactScatter([{ pos: [0, 0, 0] }, { pos: [1, 0, 0] }]), 2, { castShadow: true });
    scene.addScatter('petals', bevelBox(0.1, 0.1, 0.1), { color: '#ff88bb' }, packCompactScatter([{ pos: [0, 1, 0] }]), 1, { castShadow: false });
    scene.addScatter('hidden_rocks', bevelBox(0.5, 0.5, 0.5), { color: '#777777' }, packCompactScatter([{ pos: [2, 0, 0] }]), 1, { visible: false, castShadow: true });

    await r.setScene(scene);
    await r.whenReady();
    const w = r._world;
    const sGrass = w.scatter.find((s) => s.id === 'grass');
    const sPetals = w.scatter.find((s) => s.id === 'petals');
    const sRocks = w.scatter.find((s) => s.id === 'hidden_rocks');
    assert.equal(sGrass.hidden, false);
    assert.equal(sPetals.hidden, false);
    assert.equal(sRocks.hidden, true, 'scatter layer with visible: false starts hidden');

    // Toggle castShadow: false scatter -> scatterVersion bumps, shadowVersion does NOT
    const sh0 = w.shadowVersion;
    const sc0 = w.scatterVersion;
    assert.equal(r.setVisible('petals', false), true);
    assert.equal(sPetals.hidden, true);
    assert.equal(w.scatterVersion, sc0 + 1);
    assert.equal(w.shadowVersion, sh0, 'hiding castShadow: false scatter must NOT bump shadowVersion');
    assert.equal(r.setVisible('petals', true), true);
    assert.equal(sPetals.hidden, false);
    assert.equal(w.shadowVersion, sh0, 'showing castShadow: false scatter must NOT bump shadowVersion');

    // Toggle castShadow: false mesh -> shadowVersion does NOT bump
    assert.equal(r.setVisible('nocast_obj', false), true);
    assert.equal(w.shadowVersion, sh0, 'hiding castShadow: false mesh must NOT bump shadowVersion');
    assert.equal(r.setVisible('nocast_obj', true), true);
    assert.equal(w.shadowVersion, sh0, 'showing castShadow: false mesh must NOT bump shadowVersion');

    // setMesh on castShadow: false mesh -> shadowVersion does NOT bump
    assert.equal(r.setMesh('nocast_obj', sphere(0.6)), true);
    assert.equal(w.shadowVersion, sh0, 'setMesh on castShadow: false mesh must NOT bump shadowVersion');

    // Toggle castShadow: true scatter -> bumps BOTH scatterVersion and shadowVersion
    assert.equal(r.setVisible('grass', false), true);
    assert.equal(sGrass.hidden, true);
    assert.equal(w.shadowVersion, sh0 + 1, 'hiding castShadow: true scatter must bump shadowVersion');
    assert.equal(r.setVisible('hidden_rocks', true), true);
    assert.equal(sRocks.hidden, false);
    assert.equal(w.shadowVersion, sh0 + 2, 'showing initially hidden castShadow: true scatter must bump shadowVersion');

    // Render with hidden scatter layer -> no errors and hidden scatter draw buffer not dispatched
    r.render({ pos: [0, 3, 8], target: [0, 0, 0] }, 0.1);
    const drawnBuffers = new Set(gpuLog.calls.filter((c) => c.kind === 'drawIndexedIndirect').map((c) => c.args[0]));
    assert.equal(drawnBuffers.has(sGrass.draw), false, 'hidden scatter layer must not be drawn');
    assert.equal(drawnBuffers.has(sRocks.draw), true, 'unhidden scatter layer must be drawn');
    assert.deepEqual(gpuLog.errors, []);
    r.dispose();
  } finally {
    resetFakeGpu();
  }
});

test('8. extractFieldUniforms strips // and /* */ comments containing colons, commas, and braces', () => {
  const wgsl = `
struct G4FieldUniforms {
  // comment with fake field: vec3<f32>, and brace }
  u_speed: f32, /* block comment: fake: vec4<f32>, } */
  /* multiline
     u_fake: f32,
  */
  u_tint: vec3<f32>, // trailing comment
};
fn g4_default_uniforms() -> G4FieldUniforms {
  // comment with comma, paren ) and fake default 99.0,
  return G4FieldUniforms(
    /* speed */ 2.5, // line comment, with comma
    vec3<f32>(0.1, /* mid */ 0.2, 0.3),
  );
}
`;
  const fields = extractFieldUniforms({ wgsl });
  assert.equal(fields.length, 2);
  assert.equal(fields[0].name, 'speed');
  assert.equal(fields[0].type, 'f32');
  assert.equal(fields[0].defaultValue, 2.5);
  assert.equal(fields[1].name, 'tint');
  assert.equal(fields[1].type, 'vec3');
  assert.deepEqual(fields[1].defaultValue, [0.1, 0.2, 0.3]);
});

test('9. evalCfCore passes i.vCol / i.vCol.rgb and defineMaterial wires f.vertexColor cleanly', () => {
  // Default (no G4FieldInput struct in user wgsl) -> includes vCol: vec4f and passes i.vCol
  const defaultPbr = buildCustomFieldPbrWgsl(
    'fn g4_eval_material(inp: G4FieldInput) -> G4MaterialOut { return G4MaterialOut(inp.vCol.rgb, 0.5, 0.0, 0.0, 0.0, vec3f(0.0)); }',
  );
  assert.match(defaultPbr, /vCol:\s*vec4f/);
  assert.match(defaultPbr, /G4FieldInput\([^)]*i\.vCol\)/);

  // Explicit struct with vec3 vCol -> passes i.vCol.rgb in PBR and vec3f(1.0) in Baker
  const vec3Field = `
struct G4FieldInput {
  pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>, time: f32,
  curvature: f32, cavity: f32, thickness: f32, viewDir: vec3<f32>, cameraPos: vec3<f32>,
  vCol: vec3<f32>,
};
struct G4MaterialOut { color: vec3<f32>, roughness: f32, metallic: f32, height: f32, clearcoat: f32, emissive: vec3<f32>, };
fn g4_eval_material(inp: G4FieldInput) -> G4MaterialOut { return G4MaterialOut(inp.vCol, 0.5, 0.0, 0.0, 0.0, vec3<f32>(0.0)); }
`;
  assert.match(buildCustomFieldPbrWgsl(vec3Field), /G4FieldInput\([^\n;]*i\.vCol\.rgb\)/);
  assert.match(buildCustomFieldBakeWgsl(vec3Field), /G4FieldInput\([^\n;]*vec3f\(1\.0\)\)/);

  // Classic 9-field G4FieldInput (no vCol) -> stays 9-arg call without i.vCol
  const classicField = `
struct G4FieldInput {
  pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>, time: f32,
  curvature: f32, cavity: f32, thickness: f32, viewDir: vec3<f32>, cameraPos: vec3<f32>,
};
struct G4MaterialOut { color: vec3<f32>, roughness: f32, metallic: f32, height: f32, clearcoat: f32, emissive: vec3<f32>, };
fn g4_eval_material(inp: G4FieldInput) -> G4MaterialOut { return G4MaterialOut(vec3<f32>(0.5), 0.5, 0.0, 0.0, 0.0, vec3<f32>(0.0)); }
`;
  assert.doesNotMatch(buildCustomFieldPbrWgsl(classicField), /G4FieldInput\([^\n;]*i\.vCol/);

  // defineMaterial using f.vertexColor routes through vertex-control and wires inp.vCol end-to-end
  const mat = defineMaterial((f) => ({ color: f.vertexColor.rgb, roughness: 0.35 }));
  assert.match(mat.fieldGraph.wgsl, /vCol:\s*vec4<f32>/);
  assert.match(mat.fieldGraph.wgsl, /G4FieldVertexIn\([^\n;]*inp\.vCol\)/);
  const fullWgsl = buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl);
  assert.match(fullWgsl, /G4FieldInput\([^)]*i\.vCol\)/);
  const cpuSample = mat.fieldGraph.cpu({ vertexColor: [0.2, 0.6, 0.9, 1.0] });
  assert.deepEqual(cpuSample.color, [0.2, 0.6, 0.9]);
});

test('10. FieldGraph sampleTexture supports vec3 coords for 3D and cube textures (uniform, divergent grad hoist, CPU & pass bindings)', () => {
  const compiled = compileVertexField((f) => {
    const out = f.Var(f.vec3(0, 0, 0), 'out');
    const cDirect = f.sampleTexture(f.pos, { texture: 'u_vol', dimension: '3d' });
    out.assign(cDirect.rgb);
    f.If(f.uv.x.gt(0.5), () => {
      const cCube = f.sampleTexture(f.normal, { texture: 'u_env', dimension: 'cube' });
      const localCoord = f.Var(f.pos.mul(0.5), 'lc');
      const cLocal3d = f.sampleTexture(localCoord, { texture: 'u_vol', dimension: '3d' });
      out.assign(cCube.rgb.add(cLocal3d.rgb));
    });
    return { color: out };
  }, {
    textures: {
      u_vol: { dimension: '3d' },
      u_env: { dimension: 'cube' },
    },
  });

  // Uniform 3D sample
  assert.match(compiled.wgsl, /textureSample\(u_vol,\s*u_vol_smp,/);
  // Divergent cube sample with direct hoisted vec3 dpdx/dpdy
  assert.match(compiled.wgsl, /let _g4_ddx_1 : vec3<f32> = dpdx\(/);
  assert.match(compiled.wgsl, /textureSampleGrad\(u_env,\s*u_env_smp,[^)]*_g4_ddx_1,\s*_g4_ddy_1\)/);
  // Divergent local-state 3D sample with fallback vec3 dpdx/dpdy on inp.pos
  assert.match(compiled.wgsl, /let _g4_base_ddx3 : vec3<f32> = dpdx\(inp\.pos\);/);
  assert.match(compiled.wgsl, /textureSampleGrad\(u_vol,\s*u_vol_smp,[^)]*_g4_base_ddx3,\s*_g4_base_ddy3\)/);

  // CPU evaluator forwards (texName, x, y, z)
  const calls = [];
  const res = compiled.evalSurfaceCpu({
    pos: [1, 2, 3],
    normal: [0, 1, 0],
    uv: [0.8, 0.5],
    sampleTexture(name, x, y, z) {
      calls.push([name, x, y, z]);
      return [0.25, 0.5, 0.75, 1.0];
    },
  });
  assert.equal(calls.length, 3);
  assert.deepEqual(calls[0], ['u_vol', 1, 2, 3]);
  assert.deepEqual(calls[1], ['u_env', 0, 1, 0]);
  assert.deepEqual(calls[2], ['u_vol', 0.5, 1, 1.5]);
  assert.deepEqual(res.color, [0.5, 1.0, 1.5]);

  // buildDisplacedVertexWgsl declares texture_3d<f32> and texture_cube<f32>
  const passWgsl = buildDisplacedVertexWgsl(compiled, { pass: 'pbr' });
  assert.match(passWgsl, /var u_vol : texture_3d<f32>;/);
  assert.match(passWgsl, /var u_env : texture_cube<f32>;/);

  // defineMaterial auto-routes sampleTexture-only builders & infers 3d/cube from opts.textures
  const mat3d = defineMaterial((f) => ({
    color: f.sampleTexture(f.pos, { texture: 'u_noise3d' }).rgb,
    roughness: 0.5,
  }), {
    textures: { u_noise3d: { dimension: '3d', texture: null } },
  });
  assert.match(mat3d.fieldGraph.wgsl, /textureSample\(u_noise3d,\s*u_noise3d_smp,/);
  assert.equal(mat3d.fieldGraph.textures.u_noise3d.dimension, '3d');
});

test('11. Fixed shadowBounds, shadowAutoUpdate: false, 1-frame allReady latch, and invalidateSunShadow()', async () => {
  // Environment normalization & interpolation preserve shadowBounds & shadowAutoUpdate with zero warnings
  const { result: envFixed, warnings } = captureWarnings(() => normalizeEnvironment({
    preset: 'studio',
    sunDir: [0.55, 0.245, -0.8],
    shadowAutoUpdate: false,
    shadowBounds: { left: -46, right: 46, bottom: -22, top: 24, near: 2, far: 223, back: 128 },
  }));
  assert.deepEqual(warnings, []);
  assert.equal(envFixed.shadowAutoUpdate, false);
  assert.deepEqual(envFixed.shadowBounds, { left: -46, right: 46, bottom: -22, top: 24, near: 2, far: 223, back: 128 });
  assert.equal(ENVIRONMENT_KEYS.has('shadowBounds'), true);
  assert.equal(ENVIRONMENT_KEYS.has('shadowAutoUpdate'), true);
  const envDefault = normalizeEnvironment('outdoor');
  assert.equal(envDefault.shadowAutoUpdate, true);
  assert.equal(envDefault.shadowBounds, null);
  assert.equal(lerpEnvironment(envFixed, envDefault, 0.2).shadowAutoUpdate, false);
  assert.equal(lerpEnvironment(envFixed, envDefault, 0.8).shadowAutoUpdate, true);

  resetFakeGpu();
  installFakeGpu();
  try {
    const scene = createScene(envFixed);
    scene.add('box', bevelBox(2, 2, 2, 0.1, 1), { color: '#ccaa88', roughness: 0.5 }, { castShadow: true });
    scene.add('mover', sphere(0.5, 8, 8), { color: '#4488cc', roughness: 0.4 }, { castShadow: false });

    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true, shadowSize: 1024 });
    await r.init(gpuCanvas(320, 180));
    await r.setScene(scene);
    await r.whenReady();

    let shadowPasses = 0;
    const origCreateEnc = r.device.createCommandEncoder.bind(r.device);
    r.device.createCommandEncoder = () => {
      const enc = origCreateEnc();
      const origBegin = enc.beginRenderPass.bind(enc);
      enc.beginRenderPass = (desc) => {
        if ((desc.colorAttachments?.length ?? 0) === 0 && r._sunSlices?.includes(desc.depthStencilAttachment?.view)) {
          shadowPasses++;
        }
        return origBegin(desc);
      };
      return enc;
    };

    // Frame 0: bakes SINGLE fixed-bounds cascade once and latches in 1 ready frame (not 8!)
    r.render({ pos: [0, 2, 10], target: [0, 1, 0] }, 0.0, { force: true });
    assert.equal(shadowPasses, 1, 'fixed shadowBounds defaults to singleCascade: true (1 shadow pass)');
    assert.equal(r._activeSunCascades, 1);

    // Frames 1..10: camera moves + castShadow:false object moves -> 0 shadow passes!
    shadowPasses = 0;
    for (let i = 1; i <= 10; i++) {
      r.updateTransformXYZ('mover', i * 0.5, 0, 0);
      r.render({ pos: [i * 0.4, 2, 10 - i * 0.5], target: [i * 0.1, 1, -i] }, i / 60, { force: true });
    }
    assert.equal(shadowPasses, 0, 'moving camera with fixed shadowBounds + shadowAutoUpdate:false must render 0 shadow passes');
    assert.equal(r.isSunShadowDirty(), false);

    // Explicit invalidateSunShadow() triggers exactly 1 shadow pass then latches again!
    r.invalidateSunShadow();
    r.render({ pos: [4, 2, 5], target: [0, 1, -10] }, 0.2, { force: true });
    assert.equal(shadowPasses, 1, 'invalidateSunShadow() re-renders shadow map once');
    r.render({ pos: [4.5, 2, 4.5], target: [0, 1, -11] }, 0.25, { force: true });
    assert.equal(shadowPasses, 1, 'subsequent moving frame stays cached after 1 ready frame');

    // Changing sunDir automatically re-renders once
    r.setEnvironment({ sunDir: [0.7, 0.9, 0.5] });
    r.render({ pos: [5, 2, 4], target: [0, 1, -12] }, 0.3, { force: true });
    assert.equal(shadowPasses, 2, 'sunDir change triggers 1 shadow update');
    r.render({ pos: [5.5, 2, 3.5], target: [0, 1, -13] }, 0.35, { force: true });
    assert.equal(shadowPasses, 2, 'caches again immediately after sunDir update');

    // shadowAutoUpdate: false WITHOUT shadowBounds freezes matrices cleanly while camera walks
    r.setEnvironment({ shadowBounds: null, shadowAutoUpdate: false, shadowRange: 30 });
    shadowPasses = 0;
    r.render({ pos: [0, 3, 12], target: [0, 0, 0] }, 0.4, { force: true });
    assert.equal(shadowPasses, 2, 'dual-cascade CSM bakes once when shadowBounds is null');
    const frozenMat0 = Float32Array.from(r._sunMatrices[0]);
    r.render({ pos: [6, 3, 6], target: [2, 0, -4] }, 0.45, { force: true });
    assert.equal(shadowPasses, 2, 'shadowAutoUpdate:false without shadowBounds renders 0 shadow passes on camera move');
    assert.deepEqual(Array.from(r._sunMatrices[0]), Array.from(frozenMat0), 'frozen shadowViewProj0 stays locked to baked shadow map');
    assert.deepEqual(gpuLog.errors, []);
    r.dispose();

    // mountViewer exposes viewer.invalidateSunShadow() cleanly
    openPage();
    const viewer = await mountViewer(stage(), scene, { preferredBackend: 'webgpu', msaa: 1, shadows: true, continuous: false });
    try {
      assert.equal(typeof viewer.invalidateSunShadow, 'function');
      viewer.invalidateSunShadow();
    } finally {
      viewer.dispose();
    }
  } finally {
    resetFakeGpu();
  }
});

test('12. msaa:1 HDR path skips unused rt.h->rt.oc and rt.d->rt.od copies when only lists.blend + postProcess depth pass are active', async () => {
  resetFakeGpu();
  installFakeGpu();
  try {
    // Scene with opaque + BLEND (no water/glass) + postProcess render pass requesting depth only
    const scene = createScene('studio', { bloomStrength: 0 });
    scene.add('opaque', bevelBox(2, 2, 2, 0.1, 1), { color: '#8899aa', roughness: 0.5 });
    scene.add('tinted', bevelBox(1, 1, 0.1, 0.02, 1), { color: '#224466', opacity: 0.5, alphaMode: 'BLEND', layer: 'wboit' }, { pos: [0, 0, 2] });

    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false });
    await r.init(gpuCanvas(320, 180));
    await r.setScene(scene);

    let seenDepthView = null;
    r.addRenderPass('custom-post-depth', {
      stage: 'postProcess',
      needsOpaqueColor: false,
      needsDepth: true,
      execute(_enc, ctx) { seenDepthView = ctx.resolvedDepthView; },
    });
    await r.whenReady();

    let texCopies = 0;
    const origCreateEnc = r.device.createCommandEncoder.bind(r.device);
    r.device.createCommandEncoder = () => {
      const enc = origCreateEnc();
      const origCopy = enc.copyTextureToTexture.bind(enc);
      enc.copyTextureToTexture = (...a) => { texCopies++; return origCopy(...a); };
      return enc;
    };

    r.render({ pos: [0, 1, 6], target: [0, 0, 0] }, 0.1, { force: true });
    assert.equal(texCopies, 0, 'msaa:1 blend + postProcess(needsDepth:true, needsOpaqueColor:false) must perform 0 copyTextureToTexture blits');
    assert.equal(seenDepthView, r._rt.dv, 'postProcess receives live rt.dv directly as resolvedDepthView');
    assert.equal(r.getResolvedDepthView(), r._rt.dv, 'getResolvedDepthView() returns live rt.dv when depth copy is skipped');

    // Adding a refractive glass object requires both opaque-color and depth copies so bg.tr never aliases rt.dv
    r.addObject({ id: 'pane', mesh: bevelBox(1, 1, 0.05, 0.01, 1), material: { color: '#eef8ff', layer: 'glass', transmission: 0.9, roughness: 0.05 }, pos: [1.5, 0, 1] });
    await r.whenReady();
    texCopies = 0;
    r.render({ pos: [0, 1, 6], target: [0, 0, 0] }, 0.2, { force: true });
    assert.equal(texCopies, 2, 'refractive glass scene still copies both rt.d->rt.od and rt.h->rt.oc');
    assert.equal(seenDepthView, r._rt.odv);
    assert.deepEqual(gpuLog.errors, []);
    r.dispose();
  } finally {
    resetFakeGpu();
  }
});
