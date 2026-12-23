// Local reflection probes follow each surface (surface-shader probes on ordinary PBR meshes
// + G-buffer energy-conserving fallback on lamp-cookie, scatter, meshlet, and 4-tex custom meshes).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { canvas, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom, defineMaterial, packCompactScatter } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import * as pbrInclude from '../src/gpu/pbr-include.mjs';
import * as shadersCore from '../src/gpu/shaders-core.mjs';
import * as extraShaders from '../src/gpu/extra-shaders.mjs';
import * as ssrProbes from '../src/gpu/ssr-probes.mjs';
import { injectGbufWgsl } from '../src/gpu/post-shaders.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectAreaLightWgsl, injectSurfaceDecalsWgsl } from '../src/gpu/ltc-decals.mjs';
import { injectContactShadowWgsl, resolveOptionalTextureSlots } from '../src/gpu/pipelines.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { BACKEND_SUPPORT, warnScene } from '../src/viewer/fallback.mjs';

install();

const CAMERA = { eye: [0, 2.2, 5.5], target: [0, 0.5, 0] };

test('4.3a: exports LOCAL_PROBES_BIT, injectLocalProbeWgsl, evaluateLocalProbeSurface, and skips surface-shaded pixels in fs_local_probes with energy-conserving specular replacement', () => {
  // 1. Trait bit & lean forbidden coordination
  assert.equal(pbrInclude.LOCAL_PROBES_BIT, 1 << 24, 'LOCAL_PROBES_BIT must be 1 << 24 (16777216)');
  assert.ok((pbrInclude.LEAN_DIRECT_FORBIDDEN & pbrInclude.LOCAL_PROBES_BIT) !== 0, 'LOCAL_PROBES_BIT must be in LEAN_DIRECT_FORBIDDEN');

  // 2. Surface injector & CPU reference must exist
  assert.equal(typeof ssrProbes.injectLocalProbeWgsl, 'function', 'ssr-probes.mjs must export injectLocalProbeWgsl');
  assert.equal(typeof ssrProbes.evaluateLocalProbeSurface, 'function', 'ssr-probes.mjs must export evaluateLocalProbeSurface');

  // 3. Full-screen G-buffer pass must skip pixels already shaded by surface probes (gb1.a in (0.5, 0.85))
  //    and replace only fallback specular IBL (never alpha-blending away direct sun/diffuse light!)
  assert.ok(ssrProbes.LOCAL_PROBE_COMPOSITE_WGSL.includes('0.85'), 'fs_local_probes must distinguish surface-shaded gb1.a (~2/3) from fallback gb1.a (1.0) to prevent double-reflection');
  assert.ok(ssrProbes.LOCAL_PROBE_COMPOSITE_WGSL.includes('discard'), 'fs_local_probes must discard pixels already shaded by surface probes or outside probes');
  assert.ok(ssrProbes.LOCAL_PROBE_COMPOSITE_WGSL.includes('skyMirror'), 'fs_local_probes must replace fallback specular IBL energy-conservingly');

  // 4. CPU reference verifies per-surface roughness mip, metallic F0 tint, normal perturbation,
  //    direct-lighting preservation, and zero double-application
  const probe = {
    center: [0, 2, 0],
    boxMin: [-5, 0, -5],
    boxMax: [5, 5, 5],
    blendDistance: 0.5,
    intensity: 1.0,
    maxMip: 5,
  };
  const polished = ssrProbes.evaluateLocalProbeSurface({
    worldPos: [0, 0.5, 0],
    normal: [0, 1, 0],
    viewDir: [0, 0.7071, 0.7071],
    albedo: [0.9, 0.9, 0.9],
    metallic: 0.0,
    roughness: 0.05,
    directLight: [0.8, 0.8, 0.8],
    diffuseIbl: [0.1, 0.1, 0.1],
    fallbackSpecEnv: [0.1, 0.2, 0.5],
    probeSample: (_dir, mip) => (mip < 1 ? [2.0, 0.2, 0.2] : [0.5, 0.5, 0.5]),
    probe,
  });
  const rough = ssrProbes.evaluateLocalProbeSurface({
    worldPos: [0, 0.5, 0],
    normal: [0, 1, 0],
    viewDir: [0, 0.7071, 0.7071],
    albedo: [0.9, 0.9, 0.9],
    metallic: 0.0,
    roughness: 0.85,
    directLight: [0.8, 0.8, 0.8],
    diffuseIbl: [0.1, 0.1, 0.1],
    fallbackSpecEnv: [0.1, 0.2, 0.5],
    probeSample: (_dir, mip) => (mip < 1 ? [2.0, 0.2, 0.2] : [0.5, 0.5, 0.5]),
    probe,
  });
  assert.ok(rough.mip > polished.mip + 3.0, `roughness must drive probe mip level (polished=${polished.mip}, rough=${rough.mip})`);
  assert.ok(polished.out[0] > rough.out[0] + 0.04, 'polished surface must reflect sharper probe highlight than rough surface');
  assert.ok(rough.out[0] >= 0.8, 'direct sunlight must be preserved (never wiped out by probe alpha blend)');

  const goldMetal = ssrProbes.evaluateLocalProbeSurface({
    worldPos: [0, 0.5, 0],
    normal: [0, 1, 0],
    viewDir: [0, 1, 0],
    albedo: [1.0, 0.75, 0.25],
    metallic: 1.0,
    roughness: 0.08,
    directLight: [0.5, 0.5, 0.5],
    diffuseIbl: [0, 0, 0],
    fallbackSpecEnv: [0, 0, 0],
    probeSample: () => [1.0, 1.0, 1.0],
    probe,
  });
  assert.ok(goldMetal.out[0] > goldMetal.out[2] + 0.5, 'metallic surface must tint local probe reflection by F0 = albedo');
  assert.ok(goldMetal.out[0] >= 1.3, 'metallic surface preserves directLight + adds full probe specular');

  const tilted = ssrProbes.evaluateLocalProbeSurface({
    worldPos: [0, 0.5, 0],
    normal: [0.5, 0.866, 0],
    viewDir: [0, 1, 0],
    albedo: [1, 1, 1],
    metallic: 1.0,
    roughness: 0.05,
    directLight: [0, 0, 0],
    diffuseIbl: [0, 0, 0],
    fallbackSpecEnv: [0, 0, 0],
    probeSample: (dir) => [Math.max(0, dir[0]), Math.max(0, dir[1]), Math.max(0, dir[2])],
    probe,
  });
  assert.ok(tilted.correctedDir[0] > 0.5, `bumped normal must tilt parallax-corrected reflection direction (got [${tilted.correctedDir}])`);

  // Zero double-reflection: if surface shader already applied probes, full-screen pass adds 0
  const secondPass = ssrProbes.evaluateLocalProbeSurface({
    worldPos: [0, 0.5, 0],
    normal: [0, 1, 0],
    viewDir: [0, 1, 0],
    albedo: [1, 1, 1],
    metallic: 1.0,
    roughness: 0.05,
    directLight: [0.5, 0.5, 0.5],
    diffuseIbl: [0, 0, 0],
    fallbackSpecEnv: [0, 0, 0],
    probeSample: () => [1.0, 1.0, 1.0],
    probe,
    alreadyAppliedInSurface: true,
  });
  assert.equal(secondPass.applied, false, 'full-screen pass must skip pixels already shaded by surface probes');
});

test('4.3b: ordinary PBR meshes bind @group(3) @binding(12..13) with gb1.a=2/3 while scatter, meshlet, lamp-cookie, and 4-tex defineMaterial skip surface probes cleanly within WebGPU 1.0 limits', async () => {
  // Slot shedding check on 16-slot WebGPU 1.0 devices
  const s3 = resolveOptionalTextureSlots(16, 3, { localProbes: true }, 12);
  assert.equal(s3.localProbes, true, '3-texture defineMaterial + surface local probes fits in 16 slots (12+3+1=16)');
  const s4 = resolveOptionalTextureSlots(16, 4, { localProbes: true }, 12);
  assert.equal(s4.localProbes, false, '4-texture defineMaterial sheds surface local probes first (never drops material shader!)');
  assert.equal(s4.total, 16);

  log.calls.length = 0;
  log.errors.length = 0;

  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  const sc = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  sc.add('floor_polished', geom.plane(8, 8), { color: '#cccccc', roughness: 0.05, metallic: 0.9 }, { pos: [0, 0, 0] });
  sc.add('floor_rough', geom.bevelBox(2, 0.2, 2), { color: '#cccccc', roughness: 0.85, metallic: 0.0 }, { pos: [2, 0.1, 0] });
  sc.addScatter('grass', geom.bevelBox(0.2, 0.4, 0.2), { color: '#448844', roughness: 0.7 }, packCompactScatter([{ pos: [-1, 0.2, 0], scale: 1 }]), 1);
  const fourTexMat = defineMaterial(({ sampleTexture, uv, float }) => {
    const a = sampleTexture(uv, { texture: 't0' }).rgb;
    const b = sampleTexture(uv, { texture: 't1' }).rgb;
    const c = sampleTexture(uv, { texture: 't2' }).rgb;
    const d = sampleTexture(uv, { texture: 't3' }).rgb;
    return {
      color: a.add(b).add(c).add(d).mul(0.25),
      roughness: float(0.3),
      metallic: float(0.2),
    };
  }, {
    name: 'four_tex_probe_mat',
    textures: {
      t0: { dimension: '2d' }, t1: { dimension: '2d' }, t2: { dimension: '2d' }, t3: { dimension: '2d' },
    },
  });
  sc.add('four_tex_box', geom.bevelBox(1, 1, 1), fourTexMat, { pos: [-2.5, 0.5, 0] });

  await r.setScene(sc);
  const meshAsset = buildMeshletHierarchy(geom.sphere(0.8, 16, 12), { forceJs: true });
  const rtFwd = attachMeshletRuntime(r, { id: 'pr_mfwd', assets: [meshAsset], instances: [{ pos: [0, 1, -1] }], visBuffer: false });

  await r.setReflectionProbes([{ id: 'room', center: [0, 1.5, 0], boxMin: [-6, -1, -6], boxMax: [6, 5, 6], blendDistance: 0.5 }]);
  await r.whenReady();

  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.05, { force: true });
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.07, { force: true });

  assert.deepEqual(log.errors, [], `zero fake-GPU errors with surface local probes + fallback routes (got: ${log.errors.join('; ')})`);

  const calls = [...log.calls];
  const hasLpBindings = (c) => Boolean(
    c.pipeline?.d?.layout?.bindGroupLayouts?.[3]?.entries?.some((e) => e.binding === 12)
    && c.pipeline?.d?.layout?.bindGroupLayouts?.[3]?.entries?.some((e) => e.binding === 13)
    && c.groups?.[3]?.entries?.some((e) => e.binding === 12)
    && c.groups?.[3]?.entries?.some((e) => e.binding === 13),
  );
  const hasLpWgsl = (c) => (c.pipeline?.d?.fragment?.module?.code || '').includes('fn evalSurfLocalProbes(');

  // Ordinary PBR mesh gets surface-shader probes at @group(3) @binding(12..13) and writes gb1.a = 2/3!
  const ordDraw = calls.find((c) => c.pass?.label === 'hdr-opaque' && c.pipeline?.d?.vertex?.entryPoint === 'vs_pbr_mesh' && !c.pipeline?.d?.fragment?.module?.code?.includes('evalCfCore'));
  assert.ok(ordDraw, 'ordinary PBR mesh drew in hdr-opaque');
  assert.equal(hasLpBindings(ordDraw), true, 'ordinary PBR mesh binds t_localProbes (@12) and b_localProbes (@13) on @group(3)');
  assert.equal(hasLpWgsl(ordDraw), true, 'ordinary PBR mesh injects evalSurfLocalProbes');
  assert.ok((ordDraw.pipeline?.d?.fragment?.module?.code || '').includes('0.6666667'), 'surface-probe shader marks gb1.a = 2/3 so fs_local_probes skips it');

  // Scattered mesh skips surface-shader probes (handled by fs_local_probes via G-buffer gb1.a = 1.0)
  const scDraw = calls.find((c) => c.pipeline?.d?.vertex?.entryPoint === 'vs_pbr_scatter');
  assert.ok(scDraw, 'scatter mesh drew');
  assert.equal(hasLpBindings(scDraw), false, 'scatter mesh skips @group(3) @binding(12..13)');
  assert.equal(hasLpWgsl(scDraw), false, 'scatter mesh skips surface-shader probes and uses G-buffer pass');

  // Forward meshlet skips surface-shader probes (0 extra textures/buffers on meshlets!)
  const mDraw = calls.find((c) => c.pipeline?.d?.fragment?.entryPoint?.startsWith('fs_meshlet'));
  assert.ok(mDraw, 'forward meshlet drew');
  assert.equal(hasLpBindings(mDraw), false, 'meshlet skips @group(3) @binding(12..13)');
  assert.equal(hasLpWgsl(mDraw), false, 'meshlet skips surface-shader probes');

  // 4-texture defineMaterial sheds surface-shader probes cleanly (never drops shader!)
  const cf4Draw = calls.find((c) => (c.pipeline?.d?.fragment?.module?.code || '').includes('evalCfCore'));
  assert.ok(cf4Draw, '4-texture defineMaterial drew cleanly without being dropped');
  assert.equal(hasLpBindings(cf4Draw), false, '4-texture defineMaterial sheds surface-shader probes cleanly');

  // Full-screen probe pass still runs for fallback routes (scatter / meshlet / 4-tex)
  const probePostDraw = calls.find((c) => c.pass?.label === 'post-local-reflection-probes');
  assert.ok(probePostDraw, 'post-local-reflection-probes runs for fallback surfaces');

  // Re-baking probes suppresses surface-probe recursion cleanly with 0 errors
  log.errors.length = 0;
  await r.bakeReflectionProbes();
  assert.deepEqual(log.errors, [], `bakeReflectionProbes produces 0 fake-GPU errors (got: ${log.errors.join('; ')})`);

  // Verify every drawn pipeline obeys strict WebGPU 1.0 limits (<= 16 sampled textures, <= 8 storage buffers)
  let checkedLayouts = 0;
  for (const c of calls) {
    const bgls = c.pipeline?.d?.layout?.bindGroupLayouts;
    if (!Array.isArray(bgls)) continue;
    checkedLayouts++;
    let fTex = 0, fSto = 0;
    for (const bgl of bgls) {
      for (const e of bgl?.entries ?? []) {
        if ((e.visibility & GPUShaderStage.FRAGMENT) === 0) continue;
        if (e.texture) fTex++;
        if (e.buffer?.type === 'read-only-storage' || e.buffer?.type === 'storage') fSto++;
      }
    }
    assert.ok(fTex <= 16, `fragment sampled textures (${fTex}) must be <= 16 on ${c.pipeline?.d?.fragment?.entryPoint}`);
    assert.ok(fSto <= 8, `fragment storage buffers (${fSto}) must be <= 8 on ${c.pipeline?.d?.fragment?.entryPoint}`);
  }
  assert.ok(checkedLayouts > 0, 'must inspect live pipeline layouts for WebGPU 1.0 slot limits');

  // Lamp-cookie scene (`lightExt` active): ordinary PBR skips surface probes cleanly (uses G-buffer pass!)
  const cookieTex = { rgba: new Uint8Array(16).fill(255), width: 2, height: 2 };
  const scCookie = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  scCookie.add('floor', geom.plane(8, 8), { color: '#ccc', roughness: 0.2 });
  scCookie.addLight({ type: 'spot', pos: [0, 4, 0], dir: [0, -1, 0], intensity: 8, range: 12, cookie: cookieTex });
  await r.setScene(scCookie);
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.09, { force: true });
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.11, { force: true });
  assert.deepEqual(log.errors, [], `zero fake-GPU errors when lamp cookies + reflection probes are both active (got: ${log.errors.join('; ')})`);
  const cookieOrdDraw = log.calls.find((c) => c.pass?.label === 'hdr-opaque' && c.pipeline?.d?.vertex?.entryPoint === 'vs_pbr_mesh');
  assert.ok(cookieOrdDraw, 'cookie-lit ordinary PBR mesh drew');
  assert.equal(hasLpBindings(cookieOrdDraw), false, 'lamp-cookie mesh skips surface-shader local probes and uses G-buffer pass');

  // Also verify 4x MSAA + SSR + reflectionProbes runs with 0 fake-GPU errors
  await r.setSSR(true, 1.0);
  r.setMsaaCount(4);
  await r.whenReady();
  log.errors.length = 0;
  r.render(CAMERA, 0.13, { force: true });
  await r.whenReady();
  r.render(CAMERA, 0.14, { force: true });
  assert.deepEqual(log.errors, [], `zero fake-GPU errors with 4x MSAA + SSR + reflectionProbes (got: ${log.errors.join('; ')})`);
  await r.setSSR(false);
  r.setMsaaCount(1);
  await r.whenReady();

  // Clearing probes restores lean cold shader (<= 9,000 chars) and frees 100% GPU memory on dispose
  rtFwd.dispose();
  await r.setReflectionProbes([]);
  const coldSc = createScene({ preset: 'outdoor', fogDensity: 0, cloudCoverage: 0, bloomStrength: 0, vignette: 0, shadowStrength: 0 });
  coldSc.add('ball', geom.sphere(1), { color: '#cc6633', roughness: 0.4 });
  await r.setScene(coldSc);
  await r.whenReady();
  log.calls.length = 0;
  r.render(CAMERA, 0.15, { force: true });
  const coldDraw = log.calls.find((c) => c.pass?.label === 'direct-opaque');
  assert.ok(coldDraw, 'clearing probes restores direct-opaque fast path');
  const coldCode = coldDraw.pipeline?.d?.fragment?.module?.code || '';
  assert.ok(coldCode.length <= 9000, `cold startup shader without probes must stay <= 9000 chars (got ${coldCode.length})`);
  assert.equal(coldCode.includes('evalSurfLocalProbes'), false, 'cold startup shader must NOT contain probe code');

  const dev = r.device;
  r.dispose();
  assert.equal(memory(dev).bytes, 0, 'dispose must free 100% of GPU memory');

  // WebGL 2 / Software fallback honesty check
  assert.ok(BACKEND_SUPPORT.reflectionProbes, 'BACKEND_SUPPORT must declare reflectionProbes');
  assert.equal(BACKEND_SUPPORT.reflectionProbes[0], false, 'WebGL 2 does not draw local reflection probes');
  assert.equal(BACKEND_SUPPORT.reflectionProbes[1], false, 'Software does not draw local reflection probes');
  const warned = [];
  const origWarn = console.warn;
  console.warn = (...a) => warned.push(a.join(' '));
  try {
    warnScene('webgl2', { objects: [], reflectionProbes: [{ id: 'p0', center: [0, 1, 0], boxMin: [-2, 0, -2], boxMax: [2, 3, 2] }] });
  } finally {
    console.warn = origWarn;
  }
  assert.ok(warned.some((w) => w.includes('reflectionProbes')), 'WebGL 2 fallback must warn honestly when reflectionProbes are present');
});

test('4.3c: patcher composition (6.3 + 6.6 + 7.1 + 7.2 + strands + SSSS + localProbes) and LOCAL_PROBE_COMPOSITE_WGSL validate cleanly on live Rust Naga 31.0.1', () => {
  const lpInject = ssrProbes.injectLocalProbeWgsl;
  assert.equal(typeof lpInject, 'function');

  const fieldMat = defineMaterial(({ vec3 }) => ({ color: vec3(0.5, 0.5, 0.5), roughness: 0.25, metallic: 0.4 }), { name: 'lp_f' });
  const fieldWgsl = extraShaders.buildCustomFieldPbrWgsl(fieldMat.fieldGraph.wgsl, 'mesh');

  const pbrLp = lpInject(shadersCore.PBR_MESH_WGSL);
  const pbrLpGb = injectGbufWgsl(pbrLp);
  const skinnedLpGb = injectGbufWgsl(lpInject(extraShaders.PBR_MESH_SKINNED_WGSL));
  const fieldLpGb = injectGbufWgsl(lpInject(fieldWgsl));
  const fullChainGb = injectGbufWgsl(lpInject(injectAreaLightWgsl(injectSurfaceDecalsWgsl(injectContactShadowWgsl(injectSunVisWgsl(shadersCore.PBR_MESH_WGSL))), true)));
  const fullChainSsss = injectSsssDiffWgsl(lpInject(injectAreaLightWgsl(injectSurfaceDecalsWgsl(injectContactShadowWgsl(injectSunVisWgsl(shadersCore.PBR_MESH_WGSL))), true)));
  // Also verify light-cookies + SSSS + G-buffer (without surface probes) stays intact
  const cookieChainGb = injectGbufWgsl(injectAreaLightWgsl(injectSurfaceDecalsWgsl(injectContactShadowWgsl(injectSunVisWgsl(injectLightExtWgsl(shadersCore.PBR_MESH_WGSL)))), true));

  assert.ok(fullChainSsss.includes('fn evalSurfLocalProbes('), 'SSSS chain retains surface local probes');
  assert.ok(fullChainSsss.includes('G4SsssOut'), 'SSSS diff anchor remains intact with surface local probes');
  assert.ok(fullChainGb.includes('0.6666667'), 'G-buffer injection after localProbes marks gb1.a = 2/3');
  assert.ok(!cookieChainGb.includes('0.6666667') && cookieChainGb.includes(',1.0);'), 'G-buffer injection without localProbes keeps gb1.a = 1.0');

  const variants = [
    ['local_probe_composite', ssrProbes.LOCAL_PROBE_COMPOSITE_WGSL],
    ['pbr_mesh_lp', pbrLp],
    ['pbr_mesh_lp_gbuf', pbrLpGb],
    ['pbr_skinned_lp_gbuf', skinnedLpGb],
    ['field_mesh_lp_gbuf', fieldLpGb],
    ['chain_sv_cs_dc_al_lp_gbuf', fullChainGb],
    ['chain_sv_cs_dc_al_lp_ssss', fullChainSsss],
    ['chain_lx_sv_cs_dc_al_gbuf', cookieChainGb],
  ];

  const nagaBin = path.join(os.homedir(), '.gelatin-cache', 'naga', 'bin', process.platform === 'win32' ? 'naga.exe' : 'naga');
  if (fs.existsSync(nagaBin)) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'g4-lp-naga-'));
    try {
      for (const [name, src] of variants) {
        const f = path.join(tmpDir, `${name}.wgsl`);
        fs.writeFileSync(f, src, 'utf8');
        try {
          execFileSync(nagaBin, [f], { stdio: 'pipe' });
        } catch (err) {
          assert.fail(`Naga rejected ${name}.wgsl:\n${err.stderr?.toString() || err.message}`);
        }
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
});
