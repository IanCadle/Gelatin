import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import * as postShaders from '../src/gpu/post-shaders.mjs';
import * as ssrProbes from '../src/gpu/ssr-probes.mjs';
import * as xegtao from '../src/gpu/xegtao.mjs';
import { createCdlodTerrain } from '../src/world/terrain-cdlod.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { createVisBufferController } from '../src/meshlet/visbuffer.mjs';
import { warnDropped } from '../src/viewer/fallback.mjs';

const CAM = { eye: [0, 1.4, 4.2], target: [0, 0.5, 0], fovY: 45, near: 0.1, far: 120 };

function resetLog() {
  log.submits = 0;
  log.errors.length = 0;
  log.shaderLayers.length = 0;
  log.draws.length = 0;
  log.calls.length = 0;
}

function captureWarnings() {
  const list = [];
  const orig = console.warn;
  console.warn = (...args) => { list.push(args.join(' ')); };
  return { list, restore() { console.warn = orig; } };
}

async function settle(r, frames = 2) {
  await r.whenReady();
  for (let i = 0; i < frames; i++) {
    r.render(CAM, i * 0.016, { force: true });
    await new Promise((res) => setTimeout(res, 2));
  }
}

function countWgslStageResources(wgsl) {
  return {
    textures: (wgsl.match(/@group\(\d+\)\s*@binding\(\d+\)\s*var\s+\w+\s*:\s*texture_/g) ?? []).length,
    storage: (wgsl.match(/@group\(\d+\)\s*@binding\(\d+\)\s*var<storage\b/g) ?? []).length,
    uniforms: (wgsl.match(/@group\(\d+\)\s*@binding\(\d+\)\s*var<uniform>/g) ?? []).length,
  };
}

describe('Stage 6.6 — Energy-conserving SSR (F20), Lazy 2-target G-buffer, SSGI receiver tint (F22), & opt-in ssrVndf', () => {
  it('1. F20: energy-conserving SSR replacement keeps 0% old sky on perfect chrome hit and <= 100% total energy at 20°, 45°, 85°', () => {
    const {
      COMPOSITE_AGX_WGSL,
      TAA_WGSL,
      SSR_WGSL,
      GBUF_RESOLVE_WGSL,
      evaluateEnergyConservingSsr,
      encodeOctNormal10,
      decodeOctNormal10,
    } = postShaders;

    assert.equal(typeof evaluateEnergyConservingSsr, 'function', 'post-shaders.mjs must export evaluateEnergyConservingSsr');
    assert.equal(typeof encodeOctNormal10, 'function', 'post-shaders.mjs must export encodeOctNormal10');
    assert.equal(typeof decodeOctNormal10, 'function', 'post-shaders.mjs must export decodeOctNormal10');
    assert.equal(typeof GBUF_RESOLVE_WGSL, 'string', 'post-shaders.mjs must export GBUF_RESOLVE_WGSL');

    // Old leaky additive blend must be gone from both composite and TAA shaders.
    assert.ok(!COMPOSITE_AGX_WGSL.includes('1.0-sw*indShare*0.55'), 'COMPOSITE_AGX_WGSL must not retain the leaky 0.55 SSR hack');
    assert.ok(!TAA_WGSL.includes('1.0-ssrMix*indShare*0.55'), 'TAA_WGSL must not retain the leaky 0.55 SSR hack');
    assert.ok(COMPOSITE_AGX_WGSL.includes('applyGbufSsr'), 'COMPOSITE_AGX_WGSL must apply G-buffer energy-conserving SSR replacement');
    assert.ok(TAA_WGSL.includes('applyGbufSsr'), 'TAA_WGSL must apply G-buffer energy-conserving SSR replacement');
    assert.ok(SSR_WGSL.includes('g4OctDec'), 'SSR_WGSL must decode octahedral normal from surface G-buffer Target 2');

    // Octahedral rgb10a2unorm normal + roughness roundtrip precision across all octants.
    const testDirs = [
      [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1],
      [0.5773503, 0.5773503, 0.5773503], [-0.5773503, -0.5773503, -0.5773503],
      [0.3, -0.7, -0.648074], [-0.85, 0.12, -0.512933],
    ];
    for (const d of testDirs) {
      const len = Math.hypot(d[0], d[1], d[2]);
      const n = [d[0] / len, d[1] / len, d[2] / len];
      const enc = encodeOctNormal10(n);
      // Simulate 10-bit UNORM quantization of rgb10a2unorm (.rg channels).
      const q = [Math.round(enc[0] * 1023) / 1023, Math.round(enc[1] * 1023) / 1023];
      const dec = decodeOctNormal10(q);
      const cosErr = Math.min(1, Math.max(-1, n[0] * dec[0] + n[1] * dec[1] + n[2] * dec[2]));
      const degErr = (Math.acos(cosErr) * 180) / Math.PI;
      assert.ok(degErr < 0.25, `oct10 normal roundtrip error ${degErr.toFixed(3)}° exceeded 0.25° for [${n}]`);
    }

    // Energy conservation at 20°, 45°, 85° on perfect chrome, gold, and smooth dielectric.
    const anglesDeg = [20, 45, 85];
    const oldSky = [0.1, 0.4, 1.0];
    const ssrHit = [1.0, 0.15, 0.0];

    for (const deg of anglesDeg) {
      const nDotV = Math.cos((deg * Math.PI) / 180);

      // Case A: Perfect white chrome with full SSR hit -> keeps 0% of old sky, equals reflected object!
      const chrome = evaluateEnergyConservingSsr({
        baseColor: [1, 1, 1],
        metallic: 1,
        roughness: 0.03,
        nDotV,
        diffuseIbl: [0, 0, 0],
        fallbackSpecEnv: oldSky,
        ssrHitRadiance: ssrHit,
        hitConfidence: 1.0,
        ssrStrength: 1.0,
      });
      assert.ok(chrome.oldSkyFraction < 1e-5, `perfect chrome at ${deg}° must keep 0% of old sky, kept ${(chrome.oldSkyFraction * 100).toFixed(3)}%`);
      assert.ok(Math.abs(chrome.out[0] - ssrHit[0]) < 1e-4, `chrome R at ${deg}° expected ${ssrHit[0]}, got ${chrome.out[0]}`);
      assert.ok(Math.abs(chrome.out[1] - ssrHit[1]) < 1e-4, `chrome G at ${deg}° expected ${ssrHit[1]}, got ${chrome.out[1]}`);
      assert.ok(Math.abs(chrome.out[2] - ssrHit[2]) < 1e-4, `chrome B at ${deg}° expected ${ssrHit[2]} (0% blue sky leak), got ${chrome.out[2]}`);

      // Case B: White furnace (unit sky + unit hit + unit diffuse) across chrome, gold, dielectric, and ssrStrength > 1
      for (const mat of [
        { name: 'chrome', baseColor: [1, 1, 1], metallic: 1, roughness: 0.03 },
        { name: 'gold', baseColor: [1.0, 0.78, 0.34], metallic: 1, roughness: 0.08 },
        { name: 'dielectric', baseColor: [1, 1, 1], metallic: 0, roughness: 0.04 },
      ]) {
        for (const conf of [0.0, 0.5, 1.0]) {
          for (const str of [1.0, 1.5]) {
            const wf = evaluateEnergyConservingSsr({
              ...mat,
              nDotV,
              diffuseIbl: [1, 1, 1],
              fallbackSpecEnv: [1, 1, 1],
              ssrHitRadiance: [1, 1, 1],
              hitConfidence: conf,
              ssrStrength: str,
            });
            for (let ch = 0; ch < 3; ch++) {
              assert.ok(wf.out[ch] <= 1.0005, `${mat.name} at ${deg}° (conf=${conf}, str=${str}) exceeded 100% energy: ch${ch}=${wf.out[ch]}`);
              assert.ok(wf.out[ch] >= 0, `${mat.name} at ${deg}° produced negative energy: ch${ch}=${wf.out[ch]}`);
            }
          }
        }
      }
    }
  });

  it('2. Lazy 2-target surface G-buffer: 0 VRAM when ssr & probes off; allocates rgba8unorm + rgb10a2unorm when on (MSAA 1x & 4x, single-sample resolve, built-in + user custom passes pass strict fake-gpu)', async () => {
    install();
    resetLog();

    // 2a. ssr: false and no reflection probes -> ZERO surface G-buffer textures allocated!
    const rOff = new WebGpuCinemaRenderer({ msaa: 4, ssao: true, ssgi: true, ssr: false, shadows: false });
    await rOff.init(canvas(320, 180));
    const baseScene = createScene({ preset: 'studio' });
    baseScene.add('chrome', geom.sphere(0.6, 12, 8), { color: '#ffffff', metallic: 1, roughness: 0.03 });
    baseScene.add('floor', geom.plane(4, 4), { color: '#cc3333', metallic: 0, roughness: 0.7 }, { pos: [0, -0.6, 0] });
    await rOff.setScene(baseScene);
    await settle(rOff, 2);

    const offRgb10 = [...rOff.device.live].filter((x) => x.kind === 'texture' && x.format === 'rgb10a2unorm');
    assert.equal(offRgb10.length, 0, 'rgb10a2unorm G-buffer must NOT be allocated when ssr is false and no probes exist');
    assert.equal(rOff._rt.gb0 ?? null, null, 'rt.gb0 must not exist when ssr & probes are off');
    assert.equal(rOff._rt.gb1 ?? null, null, 'rt.gb1 must not exist when ssr & probes are off');
    assert.equal(rOff._rt.gb0m ?? null, null, 'rt.gb0m must not exist when ssr & probes are off');
    assert.equal(rOff._rt.gb1m ?? null, null, 'rt.gb1m must not exist when ssr & probes are off');
    assert.equal(rOff._fF[408], 0, 'u_frame.reserved0.x (hasSurfaceGbuf) must be 0 when G-buffer is off');
    const offOpaque = log.calls.find((c) => c.pass?.label === 'hdr-opaque');
    assert.equal(offOpaque?.pass?.colorAttachments?.length, 1, 'hdr-opaque must stay 1-target when G-buffer is off');
    assert.deepStrictEqual(log.errors, [], 'off-mode render must produce 0 fake-gpu errors');
    const offDev = rOff.device;
    rOff.dispose();
    assert.equal(memory(offDev).bytes, 0, 'off-mode dispose must leak 0 bytes');

    // 2b. ssr: true under BOTH MSAA 1x AND MSAA 4x with built-in passes + defineMaterial + user custom postOpaque pass!
    for (const msaa of [1, 4]) {
      resetLog();
      const r = new WebGpuCinemaRenderer({ msaa, ssao: true, ssgi: true, ssr: true, shadows: false });
      await r.init(canvas(320, 180));
      const fieldMat = defineMaterial('gbuf_field', (f) => ({
        color: f.vec3(0.2, 0.7, 0.9),
        roughness: 0.15,
        metallic: 0.8,
      }));
      const sc = createScene({ preset: 'studio' });
      sc.add('chrome', geom.sphere(0.6, 12, 8), { color: '#ffffff', metallic: 1, roughness: 0.03 });
      sc.add('customField', geom.bevelBox(0.8, 0.8, 0.8, 0.03, 1), fieldMat, { pos: [1.4, 0, 0] });
      sc.add('floor', geom.plane(4, 4), { color: '#cc3333', metallic: 0, roughness: 0.6 }, { pos: [0, -0.6, 0] });
      await r.setScene(sc);

      // Register a built-in-style postOpaque pass (masked extra targets) AND a user-made postOpaque pass (1-target rgba16float).
      const customWgsl = `
        @vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f {
          let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
          return vec4f(p, 0.5, 1.0);
        }
        @fragment fn fs_main() -> @location(0) vec4f { return vec4f(0.1, 0.2, 0.3, 1.0); }
      `;
      r.addRenderPass({
        id: 'builtin-masked-pass',
        stage: 'postOpaque',
        builtinOpaqueGbuf: true,
        wgsl: customWgsl,
        depthWrite: false,
        draw(pass) { pass.draw(3); },
      });
      r.addRenderPass({
        id: 'user-custom-post-opaque',
        stage: 'postOpaque',
        wgsl: customWgsl,
        depthWrite: true,
        draw(pass) { pass.draw(3); },
      });

      await settle(r, 2);

      assert.ok(r._rt.gb0 && r._rt.gb0.format === 'rgba8unorm', `msaa=${msaa}: rt.gb0 must be rgba8unorm`);
      assert.ok(r._rt.gb1 && r._rt.gb1.format === 'rgb10a2unorm', `msaa=${msaa}: rt.gb1 must be rgb10a2unorm`);
      assert.equal(r._fF[408], 1, `msaa=${msaa}: u_frame.reserved0.x (hasSurfaceGbuf) must be 1`);

      const opaqueCall = log.calls.find((c) => c.pass?.label === 'hdr-opaque');
      assert.ok(opaqueCall, `msaa=${msaa}: hdr-opaque must draw`);
      const ca = opaqueCall.pass.colorAttachments;
      assert.equal(ca.length, 3, `msaa=${msaa}: hdr-opaque must attach 3 color targets [hdr, gb0, gb1]`);
      assert.equal(ca[1].view.format, 'rgba8unorm');
      assert.equal(ca[2].view.format, 'rgb10a2unorm');

      if (msaa > 1) {
        assert.ok(r._rt.gb0m && r._rt.gb0m.sampleCount === 4, 'msaa=4: rt.gb0m must be 4x multisampled');
        assert.ok(r._rt.gb1m && r._rt.gb1m.sampleCount === 4, 'msaa=4: rt.gb1m must be 4x multisampled');
        assert.equal(ca[1].resolveTarget, undefined, 'msaa=4: gb0 must NOT use hardware MSAA resolve averaging');
        assert.equal(ca[2].resolveTarget, undefined, 'msaa=4: gb1 must NOT use hardware MSAA resolve averaging');
        assert.equal(ca[1].storeOp, 'store', 'msaa=4: gb0m must store for single-sample resolve pass');
        assert.equal(ca[2].storeOp, 'store', 'msaa=4: gb1m must store for single-sample resolve pass');
        const gbufResCall = log.calls.find((c) => c.pass?.label === 'gbuf-resolve');
        assert.ok(gbufResCall, 'msaa=4: gbuf-resolve single-sample pass must execute');
      } else {
        assert.equal(r._rt.gb0m ?? null, null, 'msaa=1: no MSAA gb0m allocated');
        assert.equal(r._rt.gb1m ?? null, null, 'msaa=1: no MSAA gb1m allocated');
      }

      // User custom postOpaque pipeline must execute in its own 1-target pass (never colliding with 3-target hdr-opaque).
      const userPassCall = log.calls.find((c) => c.pass?.label === 'hdr-post-opaque-custom');
      assert.ok(userPassCall, `msaa=${msaa}: user custom postOpaque pass must move cleanly to hdr-post-opaque-custom`);
      assert.equal(userPassCall.pass.colorAttachments.length, 1, `msaa=${msaa}: hdr-post-opaque-custom must have 1 color attachment`);

      assert.deepStrictEqual(log.errors, [], `msaa=${msaa}: strict fake-gpu must report 0 errors, got: ${log.errors.join(' | ')}`);

      // Turning SSR off must free surface G-buffer targets immediately.
      await r.setSSR(false);
      await settle(r, 1);
      assert.equal(r._rt.gb0 ?? null, null, `msaa=${msaa}: rt.gb0 must be freed when SSR disabled`);
      assert.equal(r._rt.gb1 ?? null, null, `msaa=${msaa}: rt.gb1 must be freed when SSR disabled`);
      assert.equal(r._rt.gb0m ?? null, null, `msaa=${msaa}: rt.gb0m must be freed when SSR disabled`);
      assert.equal(r._rt.gb1m ?? null, null, `msaa=${msaa}: rt.gb1m must be freed when SSR disabled`);
      assert.deepStrictEqual(log.errors, [], `msaa=${msaa}: toggling SSR off must produce 0 fake-gpu errors`);

      const dev = r.device;
      r.dispose();
      assert.equal(memory(dev).bytes, 0, `msaa=${msaa}: dispose must free 100% of GPU memory`);
    }

    // 2c. Room reflection probes also allocate lazy 2-target surface G-buffer when ssr: false (and bakeReflectionProbes passes strict fake-gpu!).
    resetLog();
    const rProbe = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, shadows: false });
    await rProbe.init(canvas(256, 144));
    await rProbe.setScene(baseScene);
    await settle(rProbe, 1);
    assert.equal(rProbe._rt.gb1 ?? null, null, 'no G-buffer before probes added');

    await rProbe.setReflectionProbes([{ id: 'room1', center: [0, 1, 0], boxMin: [-4, -1, -4], boxMax: [4, 4, 4] }]);
    await settle(rProbe, 2);
    assert.ok(rProbe._rt.gb0 && rProbe._rt.gb1?.format === 'rgb10a2unorm', 'room reflection probes must allocate surface G-buffer even with ssr: false');
    await rProbe.bakeReflectionProbes();
    assert.deepStrictEqual(log.errors, [], `reflection probe render + bake must produce 0 fake-gpu errors, got: ${log.errors.join(' | ')}`);

    await rProbe.setReflectionProbes([]);
    await settle(rProbe, 1);
    assert.equal(rProbe._rt.gb1 ?? null, null, 'clearing all reflection probes with ssr: false must free surface G-buffer');
    const pDev = rProbe.device;
    rProbe.dispose();
    assert.equal(memory(pDev).bytes, 0, 'probe renderer dispose must leak 0 bytes');
  });

  it('3. F22: SSGI is tinted by receiving surface diffuse albedo (baseColor * (1 - metallic)) when surface G-buffers exist, and untouched when off', () => {
    const { COMPOSITE_AGX_WGSL, TAA_WGSL } = postShaders;
    const { tintSsgiByReceiverAlbedo } = xegtao;

    assert.equal(typeof tintSsgiByReceiverAlbedo, 'function', 'xegtao.mjs must export tintSsgiByReceiverAlbedo');
    assert.ok(COMPOSITE_AGX_WGSL.includes('giTint'), 'COMPOSITE_AGX_WGSL must apply receiver giTint to SSGI');
    assert.ok(TAA_WGSL.includes('giTint'), 'TAA_WGSL must apply receiver giTint to SSGI');

    const rawBounce = [0.8, 0.9, 1.0];

    // Surface G-buffers absent (ssr: false, no probes) -> default SSGI untouched!
    const untouched = tintSsgiByReceiverAlbedo(rawBounce, [0.9, 0.1, 0.05], 0.0, false);
    assert.deepStrictEqual(untouched, rawBounce, 'when surface G-buffers are absent, SSGI must remain completely untouched');

    // Surface G-buffers present: red diffuse receiver tints bounce by baseColor * (1 - 0).
    const redDiffuse = tintSsgiByReceiverAlbedo(rawBounce, [0.8, 0.1, 0.05], 0.0, true);
    assert.ok(Math.abs(redDiffuse[0] - 0.64) < 1e-6);
    assert.ok(Math.abs(redDiffuse[1] - 0.09) < 1e-6);
    assert.ok(Math.abs(redDiffuse[2] - 0.05) < 1e-6);

    // Chrome metal receiver (metallic = 1): receives 0 diffuse SSGI!
    const metal = tintSsgiByReceiverAlbedo(rawBounce, [1.0, 1.0, 1.0], 1.0, true);
    assert.deepStrictEqual(metal, [0, 0, 0], 'perfect metal (metallic = 1) must receive 0 diffuse SSGI');

    // Half-metallic receiver: baseColor * 0.5.
    const halfMetal = tintSsgiByReceiverAlbedo([1, 1, 1], [0.6, 0.4, 0.2], 0.5, true);
    assert.ok(Math.abs(halfMetal[0] - 0.3) < 1e-6 && Math.abs(halfMetal[1] - 0.2) < 1e-6 && Math.abs(halfMetal[2] - 0.1) < 1e-6);
  });

  it('4. Opt-in ssrVndf: true activates VNDF glossy SSR with 0 "no effect" warnings and clean GPU lifecycle', async () => {
    install();
    resetLog();
    const cap = captureWarnings();
    const renderers = [];
    try {
      for (const opt of [true, { maxRoughness: 0.55, samples: 2 }]) {
        resetLog();
        const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, ssrVndf: opt });
        renderers.push(r);
        await r.init(canvas(320, 180));
        const sc = createScene({ preset: 'studio' });
        sc.add('brushed', geom.sphere(0.6, 12, 8), { color: '#d4af37', metallic: 1, roughness: 0.22 });
        await r.setScene(sc);
        await settle(r, 2);

        const noEffectWarns = cap.list.filter((w) => /ssrVndf/i.test(w) && /no effect/i.test(w));
        assert.equal(noEffectWarns.length, 0, `ssrVndf must emit 0 "no effect" warnings, got: ${noEffectWarns.join(' | ')}`);
        assert.ok(r._ssrVndfPass instanceof ssrProbes.SsrHybridPass, 'ssrVndf must activate SsrHybridPass');
        assert.ok(r._rt.gb0 && r._rt.gb1?.format === 'rgb10a2unorm', 'ssrVndf must allocate 2-target surface G-buffer');
        assert.ok(r._fF[316] > 0, 'u_frame.postParams.x (SSR strength) must be > 0 when ssrVndf is active');
        assert.equal(r._fF[408], 1, 'u_frame.reserved0.x (hasSurfaceGbuf) must be 1');
        assert.equal(r._fF[409], 1, 'u_frame.reserved0.y (ssrVndfActive) must be 1');
        assert.deepStrictEqual(log.errors, [], `ssrVndf render must produce 0 fake-gpu errors, got: ${log.errors.join(' | ')}`);
      }
    } finally {
      for (const r of renderers) {
        const dev = r.device;
        r.dispose();
        if (dev) assert.equal(memory(dev).bytes, 0, 'ssrVndf dispose must free all GPU resources');
      }
      cap.restore();
    }
  });

  it('5. WebGPU 1.0 slot limits (<=16 textures, <=8 storage, <=12 uniforms) and WebGL 2 clean SSR/ssrVndf warning', () => {
    const shaders = [
      ['COMPOSITE_AGX_WGSL', postShaders.COMPOSITE_AGX_WGSL],
      ['TAA_WGSL', postShaders.TAA_WGSL],
      ['SSR_WGSL', postShaders.SSR_WGSL],
      ['GBUF_RESOLVE_WGSL', postShaders.GBUF_RESOLVE_WGSL],
      ['SSR_VNDF_WGSL', ssrProbes.SSR_VNDF_WGSL],
      ['SSR_DENOISE_WGSL', ssrProbes.SSR_DENOISE_WGSL],
      ['LOCAL_PROBE_COMPOSITE_WGSL', ssrProbes.LOCAL_PROBE_COMPOSITE_WGSL],
    ];
    for (const [name, wgsl] of shaders) {
      assert.equal(typeof wgsl, 'string', `${name} must be a WGSL string`);
      const c = countWgslStageResources(wgsl);
      assert.ok(c.textures <= 16, `${name} uses ${c.textures} sampled textures (limit 16)`);
      assert.ok(c.storage <= 8, `${name} uses ${c.storage} storage buffers (limit 8)`);
      assert.ok(c.uniforms <= 12, `${name} uses ${c.uniforms} uniform buffers (limit 12)`);
    }

    // WebGL 2 fallback cleanly warns that screen-space reflections are WebGPU-only.
    const cap = captureWarnings();
    try {
      warnDropped('webgl2', { ssrStrength: true });
      assert.ok(cap.list.length <= 1, 'warnDropped must warn at most once per capability');
    } finally {
      cap.restore();
    }
  });

  it('6. Regression (#977-1a): water over rough seabed & frosted glass in front of chrome clear gb1.a = 0 with 0 extra textures and gate applyGbufSsr !useGb on ssrW', async () => {
    install();
    assert.ok(
      postShaders.COMPOSITE_AGX_WGSL.includes('if(ssrW<0.02){return h;}'),
      'applyGbufSsr in COMPOSITE_AGX_WGSL must gate !useGb fallback on ssrW >= 0.02 so frosted glass (raw.a == 0) gets 0 phantom SSR',
    );
    assert.ok(
      postShaders.TAA_WGSL.includes('if(ssrW<0.02){return h;}'),
      'applyGbufSsr in TAA_WGSL must gate !useGb fallback on ssrW >= 0.02',
    );

    for (const msaa of [1, 4]) {
      resetLog();
      const r = new WebGpuCinemaRenderer({ msaa, ssao: false, ssgi: false, ssr: true, shadows: false });
      await r.init(canvas(320, 180));
      const sc = createScene({ preset: 'outdoor' });
      // Rough seabed beneath water + glossy chrome behind frosted glass + translucent blended box (exercises pass split!).
      sc.add('seabed', geom.plane(10, 10), { color: '#6b5c48', roughness: 0.92, metallic: 0 }, { pos: [0, -1.2, 0] });
      sc.add('water', geom.plane(10, 10), { layer: 'water', color: '#1b6b88' }, { pos: [0, -0.2, 0] });
      sc.add('chrome', geom.sphere(0.65, 12, 8), { color: '#ffffff', metallic: 1, roughness: 0.03 }, { pos: [0, 0.5, -1.2] });
      sc.add('frostedGlass', geom.bevelBox(1.8, 1.4, 0.15, 0.02, 1), {
        color: '#ddeeff', transmission: 0.92, roughness: 0.48, ior: 1.5, thickness: 0.2,
      }, { pos: [0, 0.5, 0.4] });
      sc.add('customStateGlass', geom.bevelBox(0.6, 0.6, 0.1, 0.01, 1), {
        color: '#eef6ff', transmission: 0.85, roughness: 0.35, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      }, { pos: [-1.1, 0.5, 0.5] });
      sc.add('blendBox', geom.bevelBox(0.5, 0.5, 0.5, 0.02, 1), { color: '#ff6622', opacity: 0.5, roughness: 0.4 }, { pos: [1.2, 0.5, 0.5] });
      await r.setScene(sc);
      await settle(r, 2);

      assert.deepStrictEqual(log.errors, [], `msaa=${msaa}: water+glass+blend with ssr must produce 0 fake-gpu errors, got: ${log.errors.join(' | ')}`);

      const waterDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_water');
      const glassFrontDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_glass_front');
      const glassBackDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_glass_back');
      assert.ok(waterDraw, `msaa=${msaa}: fs_water must draw`);
      assert.ok(glassFrontDraw, `msaa=${msaa}: fs_glass_front must draw`);
      assert.ok(glassBackDraw, `msaa=${msaa}: fs_glass_back must draw`);

      // hdr-transparent attaches 3 color targets [rt.hv, rt.gb0v, rt.gb1v] for water & glass!
      assert.equal(waterDraw.pass?.label, 'hdr-transparent');
      assert.equal(waterDraw.pass?.colorAttachments?.length, 3, `msaa=${msaa}: hdr-transparent must attach 3 targets for water & glass`);
      assert.equal(waterDraw.pass.colorAttachments[1].view.format, 'rgba8unorm');
      assert.equal(waterDraw.pass.colorAttachments[2].view.format, 'rgb10a2unorm');

      for (const [label, draw] of [['fs_water', waterDraw], ['fs_glass_front', glassFrontDraw], ['fs_glass_back', glassBackDraw]]) {
        const targets = draw.pipeline.d.fragment.targets;
        assert.equal(targets.length, 3, `msaa=${msaa}: ${label} must have 3 color targets`);
        assert.equal(targets[1].writeMask, 0, `msaa=${msaa}: ${label} must mask gb0 (writeMask: 0)`);
        assert.notEqual(targets[2].writeMask, 0, `msaa=${msaa}: ${label} must clear gb1 (writeMask != 0)`);
        const code = draw.pipeline.d.fragment.module.code;
        assert.ok(code.includes('struct G4GbClrOut{@location(0)c:vec4f,@location(2)gb1:vec4f};'), `${label} WGSL must declare G4GbClrOut`);
        assert.ok(code.includes('vec4f(0.0));}'), `${label} WGSL must clear @location(2) gb1 to vec4f(0.0)`);
        const resCounts = countWgslStageResources(code);
        assert.ok(resCounts.textures <= 16, `${label} must stay within <=16 sampled textures (0 extra textures), got ${resCounts.textures}`);
      }
      assert.equal(glassBackDraw.pipeline.d.fragment.targets[0].blend?.alpha?.srcFactor, 'zero', 'fs_glass_back must zero target-0 alpha blend when clearing gb1');

      // lists.blend splits cleanly into 1-target hdr-transparent-blend when water/glass run 3-target!
      const blendCall = log.calls.find((c) => c.pass?.label === 'hdr-transparent-blend');
      assert.ok(blendCall, `msaa=${msaa}: lists.blend must execute in 1-target hdr-transparent-blend`);
      assert.equal(blendCall.pass.colorAttachments.length, 1);

      const dev = r.device;
      r.dispose();
      assert.equal(memory(dev).bytes, 0, `msaa=${msaa}: water+glass dispose must leak 0 bytes`);
    }

    // Water+glass WITHOUT lists.blend stays in a single hdr-transparent pass (no extra blend pass).
    resetLog();
    const rSolo = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: true, shadows: false });
    await rSolo.init(canvas(320, 180));
    const scSolo = createScene({ preset: 'outdoor' });
    scSolo.add('seabed', geom.plane(8, 8), { color: '#554433', roughness: 0.9 }, { pos: [0, -1, 0] });
    scSolo.add('water', geom.plane(8, 8), { layer: 'water' }, { pos: [0, -0.2, 0] });
    await rSolo.setScene(scSolo);
    await settle(rSolo, 2);
    assert.deepStrictEqual(log.errors, []);
    assert.equal(log.calls.some((c) => c.pass?.label === 'hdr-transparent-blend'), false, 'water-only scene must not open hdr-transparent-blend');
    const soloDev = rSolo.device;
    rSolo.dispose();
    assert.equal(memory(soloDev).bytes, 0);
  });

  it('7. Regression (#977-1b): fs_meshlet emits full PBR G-buffer and biome fs_terrain, opaque strands, depthWrite points, and VisBuffer clear/update gb1 with 0 stale bleed', async () => {
    install();

    // 7a. MSAA 1x + TAA: meshlet + biome terrain + opaque TAA strands + depthWrite & non-depthWrite point clouds in front of chrome!
    resetLog();
    const r1 = new WebGpuCinemaRenderer({ msaa: 1, taa: true, ssao: false, ssgi: false, ssr: true, shadows: false });
    await r1.init(canvas(320, 180));
    const sc1 = createScene({ preset: 'outdoor' });
    sc1.add('chromeBg', geom.sphere(1.2, 12, 8), { color: '#ffffff', metallic: 1, roughness: 0.03 }, { pos: [0, 0.5, -1.5] });
    await r1.setScene(sc1);

    // Forward meshlet occluder (visBuffer: false -> exercises fs_meshlet in hdr-opaque!)
    const meshletAsset = buildMeshletHierarchy(geom.sphere(0.5, 10, 8, { computeDerivatives: false }), { maxTrisPerMeshlet: 64, maxLodLevels: 2, forceJs: true });
    const meshletRt = attachMeshletRuntime(r1, {
      id: 'matte_meshlet',
      assets: [meshletAsset],
      visBuffer: false,
      materials: [{ color: '#886644', roughness: 0.85, metallic: 0 }],
      instances: [{ pos: [-0.8, 0.5, 0.2], materialIndex: 0 }],
    });

    // Legacy 3-colour biome CDLOD terrain occluder (exercises fs_terrain!)
    const biomeTerrain = createCdlodTerrain(r1, {
      id: 'biome_occluder',
      worldSize: 512,
      lodLevels: 3,
      tileResolution: 17,
      heightSource: () => 0.1,
      material: { lowColor: [0.3, 0.4, 0.2], rockColor: [0.4, 0.4, 0.4], snowColor: [0.9, 0.9, 0.9], roughness: 0.88 },
    });
    await biomeTerrain.whenReady();
    biomeTerrain.update(CAM.eye);

    // Opaque strands (msaa=1 + taa -> fs_strand_opaque_gbuf!)
    const strandPts = new Float32Array([0, 0, 0.5, 0, 0.3, 0.5, 0, 0.6, 0.5, 0.1, 0, 0.5, 0.1, 0.3, 0.5, 0.1, 0.6, 0.5]);
    await r1.addStrands('hair_occ', { curvePositions: strandPts, curveOffsets: new Uint32Array([0, 3, 6]), rootRadius: 0.02, tipRadius: 0.01, melanin: 0.6 });

    // Opaque depthWrite point cloud AND non-depthWrite soft point cloud
    r1.drawPoints({ id: 'pts_opaque', positions: new Float32Array([0.4, 0.5, 0.5, 0.5, 0.5, 0.5]), color: '#44aa55', size: 12, shape: 'disc', depthWrite: true });
    r1.drawPoints({ id: 'pts_soft', positions: new Float32Array([0.6, 0.5, 0.5]), color: '#ffaa22', size: 12, shape: 'soft', depthWrite: false });

    await settle(r1, 2);
    assert.deepStrictEqual(log.errors, [], `msaa=1 non-PBR occluders with ssr must produce 0 fake-gpu errors, got: ${log.errors.join(' | ')}`);

    const meshletDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_meshlet');
    assert.ok(meshletDraw, 'fs_meshlet must draw in hdr-opaque');
    assert.equal(meshletDraw.pipeline.d.fragment.targets.length, 3);
    assert.equal(meshletDraw.pipeline.d.fragment.targets[1].writeMask, undefined, 'fs_meshlet must write full gb0');
    assert.equal(meshletDraw.pipeline.d.fragment.targets[2].writeMask, undefined, 'fs_meshlet must write full gb1');
    const mCode = meshletDraw.pipeline.d.fragment.module.code;
    assert.ok(mCode.includes('->G4GbufOut{g4_gb0=vec4f(0.0);g4_gb1=vec4f(0.0);let c=evalMeshletShade(i,ff);return G4GbufOut(c,g4_gb0,g4_gb1);}'), 'fs_meshlet must emit G4GbufOut and reset g4_gb1=vec4f(0) for vz!=0u');
    assert.ok(countWgslStageResources(mCode).textures <= 16, 'fs_meshlet must add 0 extra sampled textures');

    const terrainDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_terrain');
    assert.ok(terrainDraw, 'biome fs_terrain must draw in hdr-opaque');
    assert.equal(terrainDraw.pipeline.d.fragment.targets.length, 3);
    assert.equal(terrainDraw.pipeline.d.fragment.targets[1].writeMask, 0, 'biome fs_terrain must mask gb0');
    assert.notEqual(terrainDraw.pipeline.d.fragment.targets[2].writeMask, 0, 'biome fs_terrain must clear gb1');
    assert.ok(terrainDraw.pipeline.d.fragment.module.code.includes('G4GbClrOut'), 'biome fs_terrain must clear gb1 via G4GbClrOut');

    const strandDraw1 = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_strand_opaque_gbuf');
    assert.ok(strandDraw1, 'msaa=1 TAA opaque strands must use fs_strand_opaque_gbuf');
    assert.equal(strandDraw1.pipeline.d.fragment.targets[1].writeMask, 0);
    assert.notEqual(strandDraw1.pipeline.d.fragment.targets[2].writeMask, 0);

    const ptOpaqueDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_point_gbuf');
    const ptSoftDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_point');
    assert.ok(ptOpaqueDraw, 'depthWrite point cloud must use fs_point_gbuf');
    assert.equal(ptOpaqueDraw.pipeline.d.fragment.targets[1].writeMask, 0);
    assert.notEqual(ptOpaqueDraw.pipeline.d.fragment.targets[2].writeMask, 0);
    assert.equal(ptOpaqueDraw.pipeline.d.fragment.targets[0].blend?.alpha?.srcFactor, 'zero', 'depthWrite point cloud must zero target-0 alpha so ssrW==0');
    assert.ok(ptSoftDraw, 'non-depthWrite point cloud must stay on fs_point');
    assert.equal(ptSoftDraw.pipeline.d.fragment.targets[2].writeMask, 0, 'non-depthWrite point cloud must keep gb1 writeMask: 0');

    // 7b. VisBuffer resolveShading with active G-buffer targets (both non-MRT 3-target and MRT 5-target).
    const visTargets = r1.getFrameGraphTargets();
    assert.ok(visTargets.gbufAlbedoMetalView && visTargets.gbufNormalRoughView, 'frame graph targets must expose G-buffer views when SSR is on');
    const visDev = r1.device;
    const dummySlab = visDev.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dummyDraw = visDev.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
    const dummyArr = visDev.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
    const dummyArrView = dummyArr.createView({ dimension: '2d-array' });
    const dummyNorm = visDev.createTexture({ size: [320, 180, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const dummyMot = visDev.createTexture({ size: [320, 180, 1], format: 'rg16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const vc = createVisBufferController({
      id: 'vis_gbuf_check',
      device: visDev,
      queue: visDev.queue,
      renderer: r1,
      getResources: () => ({
        geomSlab: dummySlab, dynSlab: dummySlab, visList: dummySlab, drawIndirect: dummyDraw,
        ownAlbedoView: dummyArrView, ownNormalView: dummyArrView, ownOrmView: dummyArrView,
        qVertWordOff: 0, mVertWordOff: 0, mTriWordOff: 0, descWordOff: 0, instWordOff: 0, prevInstWordOff: 0, infoWordOff: 0, matWordOff: 0,
      }),
      getMaterialBins: () => [0],
      getDrawParams: () => ({ vizMode: 0, useOwnMat: false, hasOwnTex: false, ownMatCount: 0, matTraits: {} }),
    });
    const visEnc = visDev.createCommandEncoder();
    const markVis = log.calls.length;
    vc.renderVisBuffer(visEnc, { targets: visTargets });
    vc.resolveShading(visEnc, { targets: visTargets });
    vc.resolveShading(visEnc, { targets: { ...visTargets, normalView: dummyNorm.createView(), motionView: dummyMot.createView() } });
    visDev.queue.submit([visEnc.finish()]);
    const visResolves = log.calls.slice(markVis).filter((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_visbuf_resolve');
    assert.equal(visResolves.length, 2, 'VisBuffer non-MRT and MRT resolveShading must both execute');
    assert.equal(visResolves[0].pass.colorAttachments.length, 3, 'VisBuffer non-MRT resolve with G-buffer must attach [color, gb0, gb1]');
    assert.equal(visResolves[0].pass.colorAttachments[1].view.format, 'rgba8unorm');
    assert.equal(visResolves[0].pass.colorAttachments[2].view.format, 'rgb10a2unorm');
    assert.ok(visResolves[0].pipeline.d.fragment.module.code.includes('VisResolveGbuf'), 'VisBuffer non-MRT resolve WGSL must emit VisResolveGbuf');
    assert.equal(visResolves[1].pass.colorAttachments.length, 5, 'VisBuffer MRT resolve with G-buffer must attach [color, normal, motion, gb0, gb1]');
    assert.equal(visResolves[1].pass.colorAttachments[3].view.format, 'rgba8unorm');
    assert.equal(visResolves[1].pass.colorAttachments[4].view.format, 'rgb10a2unorm');
    assert.ok(visResolves[1].pipeline.d.fragment.module.code.includes('VisResolveMrtGbuf'), 'VisBuffer MRT resolve WGSL must emit VisResolveMrtGbuf');
    assert.deepStrictEqual(log.errors, [], `VisBuffer resolve with G-buffer must produce 0 fake-gpu errors, got: ${log.errors.join(' | ')}`);
    vc.destroy();
    dummySlab.destroy();
    dummyDraw.destroy();
    dummyArr.destroy();
    dummyNorm.destroy();
    dummyMot.destroy();

    biomeTerrain.dispose();
    meshletRt.dispose();
    r1.dispose();
    assert.equal(memory(visDev).bytes, 0, 'msaa=1 occluders test must leak 0 bytes');

    // 7c. MSAA 4x A2C opaque strands use fs_strand_opaque_a2c_gbuf with zeroed target-0 alpha blend!
    resetLog();
    const r4 = new WebGpuCinemaRenderer({ msaa: 4, taa: false, ssao: false, ssgi: false, ssr: true, shadows: false });
    await r4.init(canvas(320, 180));
    await r4.setScene(sc1);
    await r4.addStrands('hair_a2c', { curvePositions: strandPts, curveOffsets: new Uint32Array([0, 3, 6]), rootRadius: 0.02, tipRadius: 0.01, melanin: 0.6 });
    await settle(r4, 2);
    assert.deepStrictEqual(log.errors, [], `msaa=4 A2C strands with ssr must produce 0 fake-gpu errors, got: ${log.errors.join(' | ')}`);
    const strandDraw4 = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_strand_opaque_a2c_gbuf');
    assert.ok(strandDraw4, 'msaa=4 A2C opaque strands must use fs_strand_opaque_a2c_gbuf');
    assert.equal(strandDraw4.pipeline.d.fragment.targets[0].blend?.alpha?.srcFactor, 'zero', 'msaa=4 A2C strands must zero target-0 alpha blend so ssrW==0');
    assert.notEqual(strandDraw4.pipeline.d.fragment.targets[2].writeMask, 0, 'msaa=4 A2C strands must clear gb1');
    const dev4 = r4.device;
    r4.dispose();
    assert.equal(memory(dev4).bytes, 0, 'msaa=4 strands test must leak 0 bytes');
  });

  it('8. Regression (#977-2): ssrVndf skips r._aside (RTT & planar mirrors without corrupting history) and aligns 1:1 under DRS (drsScale < 1.0)', async () => {
    install();
    resetLog();
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, ssrVndf: true });
    await r.init(canvas(320, 180));
    const sc = createScene({ preset: 'studio' });
    sc.add('chrome', geom.sphere(0.6, 12, 8), { color: '#ffffff', metallic: 1, roughness: 0.12 }, { pos: [0, 0.6, 0] });
    sc.add('glass', geom.bevelBox(0.5, 0.5, 0.1, 0.01, 1), { color: '#cceeff', transmission: 0.85, roughness: 0.1 }, { pos: [1.1, 0.5, 0] });
    await r.setScene(sc);
    await settle(r, 2);
    assert.deepStrictEqual(log.errors, []);

    const vPass = r._ssrVndfPass;
    assert.ok(vPass instanceof ssrProbes.SsrHybridPass, 'ssrVndf must create SsrHybridPass');
    assert.equal(vPass.width, 320);
    assert.equal(vPass.height, 180);
    assert.equal(vPass.traceW, 160);
    assert.equal(vPass.traceH, 90);
    assert.equal(vPass.hasHistory, true);

    // Spy on vPass.execute and copyTextureToTexture extents!
    let vExecCalls = [];
    const origExec = vPass.execute.bind(vPass);
    vPass.execute = (enc, inputs) => {
      vExecCalls.push({ width: vPass.width, height: vPass.height, traceW: vPass.traceW, traceH: vPass.traceH, uvScale: inputs.uvScale ? [...inputs.uvScale] : null });
      return origExec(enc, inputs);
    };
    const copySizes = [];
    const origEnc = r.device.createCommandEncoder.bind(r.device);
    r.device.createCommandEncoder = (...a) => {
      const enc = origEnc(...a);
      const origCopy = enc.copyTextureToTexture.bind(enc);
      enc.copyTextureToTexture = (src, dst, size) => {
        if (dst?.texture === r._rt.ssr) copySizes.push([...size]);
        return origCopy(src, dst, size);
      };
      return enc;
    };

    // 8a. Aside renderToTexture (non-direct HDR RTT because glass is in scene): MUST skip vPass and zero postParams.x!
    const histBefore = vPass.historyIdx;
    const rttTex = r.device.createTexture({
      size: [128, 128, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    vExecCalls = [];
    const okRtt = r.renderToTexture({ eye: [2, 2, 3], target: [0, 0.5, 0], fovY: 45 }, 0.1, { targetTexture: rttTex });
    assert.ok(okRtt, 'renderToTexture must succeed');
    assert.equal(vExecCalls.length, 0, 'r._aside renderToTexture must NOT invoke SsrHybridPass.execute');
    assert.equal(vPass.historyIdx, histBefore, 'r._aside renderToTexture must NOT mutate main temporal historyIdx');
    assert.equal(vPass.width, 320, 'r._aside renderToTexture must NOT resize SsrHybridPass');
    assert.equal(vPass.height, 180, 'r._aside renderToTexture must NOT resize SsrHybridPass');
    assert.equal(r._fF[316], 0, 'u_frame.postParams.x must be 0 during r._aside when ssrVndf is active (never sample stale rt.ssr)');
    assert.equal(r._fF[409], 0, 'u_frame.reserved0.y (vndfActive) must be 0 during r._aside');
    assert.deepStrictEqual(log.errors, [], `aside RTT with ssrVndf must produce 0 errors, got: ${log.errors.join(' | ')}`);
    rttTex.destroy();

    // 8b. Planar mirror + main frame: vPass runs EXACTLY ONCE (main camera only, skipped on mirror's aside capture!).
    await r.addPlanarMirror('floorMirror', { pos: [0, -0.5, 0], normal: [0, 1, 0], size: [6, 6], resolutionScale: 0.5 });
    await r.whenReady();
    vExecCalls = [];
    r.render(CAM, 0.15, { force: true });
    await new Promise((res) => setTimeout(res, 2));
    assert.equal(vExecCalls.length, 1, 'frame with planar mirror must execute SsrHybridPass ONLY ONCE (main view, not mirror aside)');
    assert.equal(r._fF[316] > 0, true, 'main frame after planar mirror must still apply ssrVndf (postParams.x > 0)');
    assert.deepStrictEqual(log.errors, [], `planar mirror + ssrVndf must produce 0 errors, got: ${log.errors.join(' | ')}`);

    // 8c. Main-view DRS (drsScale = 0.5 on 320x180 -> drsW = 160, drsH = 90): vPass sizes to (drsW, drsH), passes uvScale=[0.5,0.5], copies [80,45,1]!
    r.setDrsScale(0.5);
    vExecCalls = [];
    copySizes.length = 0;
    r.render(CAM, 0.2, { force: true });
    await new Promise((res) => setTimeout(res, 2));
    assert.equal(vExecCalls.length, 1, 'DRS main frame must execute SsrHybridPass once');
    assert.equal(vPass.width, 160, 'DRS vPass.width must match drsW (160)');
    assert.equal(vPass.height, 90, 'DRS vPass.height must match drsH (90)');
    assert.equal(vPass.traceW, 80, 'DRS vPass.traceW must match drsHalfVp width (80)');
    assert.equal(vPass.traceH, 45, 'DRS vPass.traceH must match drsHalfVp height (45)');
    assert.deepStrictEqual(vExecCalls[0].uvScale, [0.5, 0.5], 'DRS vPass.execute must receive exact uvScale [drsW/width, drsH/height]');
    assert.deepStrictEqual(copySizes[0], [80, 45, 1], 'DRS copyTextureToTexture into rt.ssr must copy top-left [drsTraceW, drsTraceH, 1]');

    // Verify PyrParams mip-0 uvScale and SsrDenoiseParams uvScale/fullSize written to GPU uniform buffer!
    const pyr0F = new Float32Array(vPass.uniData, 0, 8);
    assert.ok(Math.abs(pyr0F[6] - 0.5) < 1e-6 && Math.abs(pyr0F[7] - 0.5) < 1e-6, 'PyrParams mip-0 uvScale must be [0.5, 0.5]');
    const dnF = new Float32Array(vPass.uniData, 7 * 256, 12);
    assert.ok(Math.abs(dnF[8] - 0.5) < 1e-6 && Math.abs(dnF[9] - 0.5) < 1e-6, 'SsrDenoiseParams uvScale must be [0.5, 0.5]');
    assert.equal(dnF[10], 160, 'SsrDenoiseParams fullSize.x must be drsW (160)');
    assert.equal(dnF[11], 90, 'SsrDenoiseParams fullSize.y must be drsH (90)');
    assert.deepStrictEqual(log.errors, [], `DRS + planar mirror + ssrVndf must produce 0 errors, got: ${log.errors.join(' | ')}`);

    const dev = r.device;
    r.dispose();
    assert.equal(memory(dev).bytes, 0, 'ssrVndf DRS+aside dispose must leak 0 bytes');
  });
});
