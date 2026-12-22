import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import * as f from '../src/field/index.mjs';
const { defineMaterial } = f;
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { Pipelines } from '../src/gpu/pipelines.mjs';
import { PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import {
  PBR_MESH_SKINNED_WGSL,
  PBR_SCATTER_WGSL,
  PBR_SCATTER_DIRECT_WGSL,
  LEAF_SCATTER_WGSL,
  buildCustomFieldPbrWgsl,
  registerExtraDescribed,
} from '../src/gpu/extra-shaders.mjs';
import { injectGbufWgsl } from '../src/gpu/post-shaders.mjs';
import { InstanceCuller, PBR_MESH_CULLED_WGSL, PBR_MESH_CULLED_DIRECT_WGSL } from '../src/gpu/cull-instances.mjs';
import { PreSkinSystem } from '../src/gpu/pre-skin.mjs';
import { SsssPass } from '../src/gpu/ssss.mjs';
import { traitBits } from '../src/gpu/pbr-include.mjs';
import { install, makeDevice, canvas, log } from './helpers/fake-gpu.mjs';

function makeCutoutFieldGraph(opts = {}) {
  const mat = defineMaterial({
    color: f.vec3(0.2, 0.7, 0.3),
    roughness: 0.45,
    opacity: f.smoothstep(0.25, 0.75, f.uv.x),
    ...(opts.relief ? { height: f.sin(f.uv.x.mul(12)) } : {}),
  }, opts.relief ? { relief: opts.relief } : undefined);
  return mat.fieldGraph ?? mat;
}

// Reference JS mirror of WGSL `cutCov` + `cutMask4` for exact mathematical checks.
function refCutCov(cut, alpha, fw) {
  if (cut <= 0.001) return 1.0;
  const maxS = Math.max(2.0 * Math.min(cut, 1.0 - cut), 1e-4);
  const s = Math.min(Math.max(fw, 1e-4), maxS);
  return Math.min(Math.max((alpha - cut) / s + 0.5, 0.0), 1.0);
}
function refCutMask4(cov, x, y, frame, photoMode) {
  const masks = [0, 1, 9, 13, 15];
  if (photoMode) {
    const fract = (v) => v - Math.floor(v);
    const h = fract(52.982919 * fract(x * 0.06711056 + y * 0.00583715 + (frame & 63) * 0.618034));
    const n = Math.min(Math.max(Math.floor(cov * 4.0 + h), 0), 4);
    const m0 = masks[n];
    const r = Math.floor(h * 4.0) & 3;
    return (((m0 << r) | (m0 >>> (4 - r))) & 15) >>> 0;
  }
  const n = Math.min(Math.max(Math.floor(cov * 4.0 + 0.5), 0), 4);
  return masks[n];
}

test('4.2a: direct-to-swapchain cutout shaders return real sharpened coverage alpha (not hardcoded 1.0)', () => {
  const dirCutRe = /@fragment\s+fn\s+fs_pbr_cutout_direct\s*\((?:[^()]|\([^)]*\))*\)\s*->\s*@location\(0\)\s*vec4f\s*\{([^}]*)\}/;
  const m = dirCutRe.exec(PBR_DIRECT_MESH_WGSL);
  assert.ok(m, 'PBR_DIRECT_MESH_WGSL must define fs_pbr_cutout_direct');
  assert.doesNotMatch(m[1], /,\s*1\.0\s*\)\s*;/, 'fs_pbr_cutout_direct must NOT hardcode 1.0 alpha (breaks hardware A2C)');
  assert.match(m[1], /\bg4_cutCov\b/, 'fs_pbr_cutout_direct must return sharpened g4_cutCov as alpha');
  assert.match(PBR_DIRECT_MESH_WGSL, /@fragment\s+fn\s+fs_pbr_cutout_direct1\b/, '1x MSAA direct fallback fs_pbr_cutout_direct1 must exist');

  const leafDirRe = /@fragment\s+fn\s+fs_leaf_direct\s*\([^)]*\)\s*->\s*@location\(0\)\s*vec4f\s*\{([^}]*)\}/;
  const lm = leafDirRe.exec(LEAF_SCATTER_WGSL);
  assert.ok(lm, 'LEAF_SCATTER_WGSL must define fs_leaf_direct');
  assert.match(lm[1], /\bleafCoverage\b/, 'fs_leaf_direct must return real leafCoverage as alpha (not hardcoded 1.)');
});

test('4.2b: HDR 4x MSAA cutout WGSL defines @builtin(sample_mask) fixed masks on EVERY route and NEVER enables hardware A2C on HDR', async () => {
  install();
  const dev = makeDevice();
  const pipes4 = new Pipelines(dev, { msaa: 4, swapFormat: 'bgra8unorm' });
  const pipes1 = new Pipelines(dev, { msaa: 1, swapFormat: 'bgra8unorm' });
  await pipes4.ensure(['pSC', 'pSCCW', 'pScC', 'pScCDirect', 'pScLeaf', 'pScLeafDirect']);
  await pipes1.ensure(['pSC', 'pSCCW', 'pScC', 'pScCDirect', 'pScLeaf', 'pScLeafDirect']);

  // 1. Shader modules expose fs_pbr_cutout4 with @builtin(sample_mask), fixed masks (0,1,9,13,15), and photo-mode-only random masks
  for (const [name, src] of [
    ['ordinary', PBR_MESH_WGSL],
    ['skinned', PBR_MESH_SKINNED_WGSL],
    ['scatter', PBR_SCATTER_WGSL],
    ['culled', PBR_MESH_CULLED_WGSL],
  ]) {
    assert.match(src, /@fragment\s+fn\s+fs_pbr_cutout4\b/, `${name}: must define fs_pbr_cutout4`);
    assert.match(src, /@builtin\s*\(\s*sample_mask\s*\)/, `${name}: must write @builtin(sample_mask)`);
    assert.match(src, /array<u32,5>\(0u,1u,9u,13u,15u\)/, `${name}: must use fixed 4x sample masks (0,1,9,13,15)`);
    assert.match(src, /u_frame\.photoParams\.x\s*>\s*0\.5/, `${name}: random sample masks must be gated strictly on photoParams.x`);
    assert.match(src, /\bfwidth\s*\(\s*alpha\s*\)/, `${name}: must sharpen coverage with fwidth(alpha)`);
  }

  // 2. HDR 4x MSAA pipelines use fs_pbr_cutout4 and NEVER enable alphaToCoverageEnabled (rt.h.a carries coded data)
  for (const key of ['pC', 'pCCW', 'pSC', 'pSCCW', 'pScC']) {
    const d4 = pipes4.described[key]();
    assert.equal(d4.fragment.entryPoint, 'fs_pbr_cutout4', `4x MSAA HDR ${key} must use fs_pbr_cutout4`);
    assert.equal(d4.multisample.count, 4, `4x MSAA HDR ${key} sampleCount=4`);
    assert.equal(Boolean(d4.multisample.alphaToCoverageEnabled), false, `HDR ${key} must NEVER turn on hardware alphaToCoverageEnabled`);

    const d1 = pipes1.described[key]();
    assert.equal(d1.fragment.entryPoint, 'fs_pbr_cutout', `1x MSAA HDR ${key} must keep hard fs_pbr_cutout`);
    assert.equal(d1.multisample.count, 1);
    assert.equal(Boolean(d1.multisample.alphaToCoverageEnabled), false);
  }

  // 3. Direct 4x MSAA cutouts enable A2C with fs_pbr_cutout_direct / fs_leaf_direct; 1x MSAA uses direct1 with A2C off
  for (const key of ['pCDirect', 'pCCWDirect', 'pScCDirect']) {
    const d4 = pipes4.described[key]();
    assert.equal(d4.fragment.entryPoint, 'fs_pbr_cutout_direct', `4x MSAA direct ${key} uses fs_pbr_cutout_direct`);
    assert.equal(d4.multisample.alphaToCoverageEnabled, true, `4x MSAA direct ${key} enables hardware A2C`);
    const d1 = pipes1.described[key]();
    assert.equal(d1.fragment.entryPoint, 'fs_pbr_cutout_direct1', `1x MSAA direct ${key} uses hard fs_pbr_cutout_direct1`);
    assert.equal(Boolean(d1.multisample.alphaToCoverageEnabled), false, `1x MSAA direct ${key} keeps A2C off`);
  }
  assert.equal(pipes4.described.pScLeaf().fragment.entryPoint, 'fs_leaf4');
  assert.equal(Boolean(pipes4.described.pScLeaf().multisample.alphaToCoverageEnabled), false);
  assert.equal(pipes4.described.pScLeafDirect().fragment.entryPoint, 'fs_leaf_direct');
  assert.equal(pipes4.described.pScLeafDirect().multisample.alphaToCoverageEnabled, true);
  assert.equal(pipes1.described.pScLeafDirect().fragment.entryPoint, 'fs_leaf_direct1');
  assert.equal(Boolean(pipes1.described.pScLeafDirect().multisample.alphaToCoverageEnabled), false);
});

test('4.2c: GPU-culled, clipped, pre-skinned, and defineMaterial() cutouts all smooth edges at 4x MSAA without HDR A2C', async () => {
  install();
  const dev = makeDevice();
  const pipes4 = new Pipelines(dev, { msaa: 4, swapFormat: 'bgra8unorm' });
  const pipes1 = new Pipelines(dev, { msaa: 1, swapFormat: 'bgra8unorm' });
  pipes4.setGbufInjector(injectGbufWgsl);
  await pipes4.ensure(['pSC', 'pSCCW', 'pScC']);
  await pipes1.ensure(['pSC', 'pSCCW', 'pScC']);

  // 1. GPU-culled cutouts (HDR + direct, 4x + 1x)
  const culler4 = new InstanceCuller(dev, { msaa: 4, swapFormat: 'bgra8unorm', mainSceneLayout: pipes4.layouts.mainScene });
  const culler1 = new InstanceCuller(dev, { msaa: 1, swapFormat: 'bgra8unorm', mainSceneLayout: pipes1.layouts.mainScene });
  // Sync path via createRenderPipeline fallback by wrapping device without createRenderPipelineAsync
  const syncDev = Object.create(dev);
  syncDev.createRenderPipelineAsync = undefined;
  culler4.device = syncDev;
  culler1.device = syncDev;

  const clipTraits = traitBits({ CLIP: true, PICTURES: true });
  const cHdr4 = culler4.getDrawPipeline('pC', false, null, clipTraits, true, pipes4);
  assert.equal(cHdr4.d.fragment.entryPoint, 'fs_pbr_cutout4', '4x culled HDR cutout must use fs_pbr_cutout4');
  assert.equal(Boolean(cHdr4.d.multisample.alphaToCoverageEnabled), false, '4x culled HDR cutout must NOT enable A2C');
  assert.match(cHdr4.d.fragment.module.code, /evalClip\(/, '4x culled HDR clipped cutout keeps evalClip discard');

  const cDir4 = culler4.getDrawPipeline('pC', true, null, clipTraits, true, pipes4);
  assert.equal(cDir4.d.fragment.entryPoint, 'fs_pbr_cutout_direct', '4x culled direct cutout uses fs_pbr_cutout_direct');
  assert.equal(cDir4.d.multisample.alphaToCoverageEnabled, true, '4x culled direct cutout enables hardware A2C');

  const cHdr1 = culler1.getDrawPipeline('pC', false, null, clipTraits, true, pipes1);
  assert.equal(cHdr1.d.fragment.entryPoint, 'fs_pbr_cutout', '1x culled HDR cutout uses hard fs_pbr_cutout');
  const cDir1 = culler1.getDrawPipeline('pC', true, null, clipTraits, true, pipes1);
  assert.equal(cDir1.d.fragment.entryPoint, 'fs_pbr_cutout_direct1', '1x culled direct cutout uses hard fs_pbr_cutout_direct1');
  assert.equal(Boolean(cDir1.d.multisample.alphaToCoverageEnabled), false);

  // Culled depth prepass still excludes cutouts
  assert.equal(culler4.getDepthPipeline('pC', false, pipes4), null);
  assert.equal(culler4.getDepthPipeline('pCCW', true, pipes4), null);

  // 2. Clipped ordinary HDR cutout + G-buffer MRT composition
  const pCClipDesc = pipes4._desc(pipes4.described.pC, clipTraits, false, false, true, false);
  assert.equal(pCClipDesc.fragment.entryPoint, 'fs_pbr_cutout4');
  assert.equal(pCClipDesc.fragment.targets.length, 3, '4x HDR cutout with G-buffer emits all 3 MRT targets');
  assert.equal(Boolean(pCClipDesc.multisample.alphaToCoverageEnabled), false);
  assert.match(pCClipDesc._code, /struct G4GbufCutOut\{[^}]*@builtin\(sample_mask\)/, 'G-buffer cutout struct includes @builtin(sample_mask)');
  assert.match(pCClipDesc._code, /evalClip\(/, 'G-buffer clipped cutout preserves evalClip');

  // 3. defineMaterial() cutout (mesh, skinned, scatter, and POM)
  const fg = makeCutoutFieldGraph();
  for (const mode of ['mesh', 'skinned', 'scatter']) {
    const wgsl = buildCustomFieldPbrWgsl(fg.wgsl, mode);
    assert.match(wgsl, /@fragment\s+fn\s+fs_pbr_cutout4\b/, `defineMaterial(${mode}) must emit fs_pbr_cutout4`);
    assert.match(wgsl, /@builtin\s*\(\s*sample_mask\s*\)/, `defineMaterial(${mode}) must emit @builtin(sample_mask)`);
    assert.match(wgsl, /\bfwidth\s*\(\s*cfA\s*\)/, `defineMaterial(${mode}) non-POM must use fwidth(cfA)`);
    const gbufWgsl = injectGbufWgsl(wgsl);
    assert.match(gbufWgsl, /->G4GbufCutOut\{/, `defineMaterial(${mode}) G-buffer injection patches fs_pbr_cutout4 -> G4GbufCutOut`);
  }
  const fgPom = makeCutoutFieldGraph({ relief: 'pom' });
  const pomWgsl = buildCustomFieldPbrWgsl(fgPom.wgsl, 'mesh', { ast: fgPom.ast });
  const coreStart = pomWgsl.indexOf('fn evalCfCore(');
  const coreEnd = pomWgsl.indexOf('struct WboitOut');
  const pomCore = pomWgsl.slice(coreStart, coreEnd);
  const marchIdx = pomCore.indexOf('g4_eval_material_height(');
  assert.ok(marchIdx > 0);
  assert.doesNotMatch(pomCore.slice(marchIdx), /\b(fwidth|dpdx|dpdy)\b/, 'POM defineMaterial cutout keeps zero derivatives after march');
  assert.match(pomWgsl, /@fragment\s+fn\s+fs_pbr_cutout4\b/, 'POM defineMaterial still emits fs_pbr_cutout4');

  const own4 = pipes4.field(fg, 'mesh', 'cut-field', () => {});
  const own1 = pipes1.field(fg, 'mesh', 'cut-field', () => {});
  await Promise.all([own4.ready, own1.ready]);
  const fCut4 = pipes4.described[own4.name('cutout')]();
  assert.equal(fCut4.fragment.entryPoint, 'fs_pbr_cutout4', '4x MSAA defineMaterial cutout pipeline uses fs_pbr_cutout4');
  assert.equal(Boolean(fCut4.multisample.alphaToCoverageEnabled), false, '4x MSAA defineMaterial cutout NEVER enables A2C');
  const fCut4Gb = pipes4._desc(pipes4.described[own4.name('cutout')], clipTraits, false, false, true, false);
  assert.equal(fCut4Gb.fragment.targets.length, 3, '4x MSAA defineMaterial cutout supports 3-target G-buffer MRT');
  assert.match(fCut4Gb._code, /->G4GbufCutOut\{/);
  const fCut1 = pipes1.described[own1.name('cutout')]();
  assert.equal(fCut1.fragment.entryPoint, 'fs_pbr', '1x MSAA defineMaterial cutout pipeline stays on hard fs_pbr');

  // 4. PreSkinSystem, rtt(), stateVariant(), and SsssPass downgrade cleanly at 1x MSAA and preserve fs_pbr_cutout4 at 4x MSAA
  const preSkin = new PreSkinSystem(dev);
  const ps4 = preSkin.getDrawPipeline(pipes4, 'pSC', null, { ms: 4 });
  assert.equal(ps4.d.fragment.entryPoint, 'fs_pbr_cutout4', 'PreSkin 4x cutout uses fs_pbr_cutout4');
  const ps1 = preSkin.getDrawPipeline(pipes4, 'pSC', 'rgba16float', { ms: 1 });
  assert.equal(ps1.d.fragment.entryPoint, 'fs_pbr_cutout', 'PreSkin 1x RTT cutout downgrades to hard fs_pbr_cutout');

  const rttHdr = pipes4.rtt('pC', 'rgba16float');
  assert.equal(rttHdr.d.fragment.entryPoint, 'fs_pbr_cutout', 'rtt() 1x HDR cutout downgrades fs_pbr_cutout4 -> fs_pbr_cutout');
  assert.equal(rttHdr.d.multisample.count, 1);
  const rttSdr = pipes4.rtt('pC', 'rgba8unorm');
  assert.equal(rttSdr.d.fragment.entryPoint, 'fs_pbr_cutout_direct1', 'rtt() 1x SDR cutout downgrades to fs_pbr_cutout_direct1');
  assert.equal(Boolean(rttSdr.d.multisample.alphaToCoverageEnabled), false);

  const sv4 = pipes4.stateVariant('pC', { depthWrite: false }, { sampleCount: 4 });
  assert.equal(sv4.d.fragment.entryPoint, 'fs_pbr_cutout4');
  const sv1 = pipes4.stateVariant('pC', { depthWrite: false }, { sampleCount: 1 });
  assert.equal(sv1.d.fragment.entryPoint, 'fs_pbr_cutout', 'stateVariant 1x downgrades fs_pbr_cutout4 -> fs_pbr_cutout');

  const ssss = new SsssPass(dev);
  const ssssMask = ssss.getMsaaMaskPipe(pipes4, 'pC', null, false, 4);
  assert.equal(ssssMask.d.fragment?.entryPoint, 'fs_pbr_cutout4', 'SSSS 4x MSAA stencil mask matches cutout sample_mask');
  assert.deepEqual(ssssMask.d.fragment?.targets, []);
  const ssssDiff = ssss.getDiffPipe(pipes4, 'pC', null, false, 'equal', false);
  assert.equal(ssssDiff.d.fragment?.entryPoint, 'fs_pbr_cutout', 'SSSS 1x diffuse pass downgrades to fs_pbr_cutout');
  assert.match(ssssDiff.d.fragment.module.code, /->G4SsssOut\{/);

  culler4.destroy();
  culler1.destroy();
  preSkin.destroy();
  ssss.destroy();
});

test('4.2d: coverage math avoids halos/pinholes for any alphaCutoff and uses fixed masks outside photo mode', () => {
  // Zero dark halo at alpha=0 and zero pinhole at alpha=1 across low, mid, and high cutoffs
  for (const cut of [0.1, 0.3, 0.5, 0.7, 0.9]) {
    assert.equal(refCutCov(cut, 0.0, 1.0), 0.0, `cut=${cut}: alpha=0 must yield 0 coverage`);
    assert.equal(refCutCov(cut, 1.0, 1.0), 1.0, `cut=${cut}: alpha=1 must yield 1 coverage`);
    assert.ok(Math.abs(refCutCov(cut, cut, 0.25) - 0.5) < 1e-6, `cut=${cut}: alpha==cut yields 0.5 coverage`);
  }
  // Sub-pixel edge ramp across cut=0.5 yields all 5 fixed MSAA coverage masks deterministically
  const ramp = [0.35, 0.4375, 0.5, 0.5625, 0.65].map((a) => refCutMask4(refCutCov(0.5, a, 0.25), 10, 20, 0, false));
  assert.deepEqual(ramp, [0, 1, 9, 13, 15], '5-step ramp maps cleanly to fixed masks (0,1,9,13,15)');
  // Fixed masks are 100% deterministic across frames when photoMode=false
  for (let frame = 0; frame < 16; frame++) {
    assert.equal(refCutMask4(0.5, 7, 13, frame, false), 9);
    assert.equal(refCutMask4(0.25, 7, 13, frame, false), 1);
    assert.equal(refCutMask4(0.75, 7, 13, frame, false), 13);
  }
  // Photo mode rotates sample masks across frames while converging to true continuous coverage
  let bitsSum = 0;
  const distinct = new Set();
  const N = 64;
  for (let frame = 0; frame < N; frame++) {
    const m = refCutMask4(0.5, 7, 13, frame, true);
    distinct.add(m);
    bitsSum += ((m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)) / 4;
  }
  assert.ok(distinct.size >= 2, 'photo mode rotates 4-sample masks across frames');
  assert.ok(Math.abs(bitsSum / N - 0.5) < 0.08, `photo mode mean coverage converges to 0.5 (got ${bitsSum / N})`);
});

test('4.2e: full WebGpuCinemaRenderer 4x MSAA HDR + SSR + clip + defineMaterial + direct render emits smooth cutout pipelines cleanly', async () => {
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssr: true, shadows: false, ssao: false, gpuCull: 'bounds' });
  await r.init(canvas(128, 96), { width: 128, height: 96 });
  const sc = createScene({ preset: 'coastal', bloomStrength: 0 });
  sc.add('plainCut', geom.plane(2, 2, 1, 1), { id: 'plainCutMat', color: '#4c8', layer: 'cutout', alphaCutoff: 0.5 }, { pos: [-2, 1, 0] });
  sc.add('fieldCut', geom.plane(2, 2, 1, 1), { id: 'fieldCutMat', layer: 'cutout', alphaCutoff: 0.5, fieldGraph: makeCutoutFieldGraph() }, { pos: [2, 1, 0] });
  r.setClipPlanes([{ normal: [0, 1, 0], constant: 10 }]);
  await r.setScene(sc);
  await r._pipes.idle();
  r.render({ eye: [0, 1, 6], target: [0, 1, 0], fov: 50 }, 0);
  await r._pipes.idle();
  log.calls.length = 0;
  r.render({ eye: [0, 1, 6], target: [0, 1, 0], fov: 50 }, 0.016);

  const cut4Draws = log.calls.filter((d) => d.pipeline?.d?.fragment?.entryPoint === 'fs_pbr_cutout4');
  assert.ok(cut4Draws.length >= 2, `expected >= 2 fs_pbr_cutout4 draw calls (ordinary/culled + defineMaterial), got ${cut4Draws.length}`);
  for (const d of cut4Draws) {
    assert.equal(Boolean(d.pipeline.d.multisample?.alphaToCoverageEnabled), false, 'HDR fs_pbr_cutout4 pipeline must NEVER enable hardware A2C');
    assert.equal(d.pipeline.d.multisample?.count, 4);
    assert.equal(d.pipeline.d.fragment.targets.length, 3, 'SSR G-buffer active: 4x cutout emits 3 MRT targets');
  }
  assert.deepEqual(log.errors, [], 'zero fake-gpu validation errors on 4x MSAA HDR + SSR + clip + culled + defineMaterial cutouts');
  r.dispose();

  // Direct-to-swapchain 4x MSAA cutout path
  log.errors.length = 0;
  const rDir = new WebGpuCinemaRenderer({ msaa: 4, ssr: false, ssao: false, ssgi: false, taa: false, shadows: false });
  await rDir.init(canvas(128, 96), { width: 128, height: 96 });
  const scDir = createScene({ preset: 'coastal', bloomStrength: 0 });
  scDir.add('dirCut', geom.plane(2, 2, 1, 1), { id: 'dirCutMat', color: '#4c8', layer: 'cutout', alphaCutoff: 0.5 });
  await rDir.setScene(scDir);
  await rDir._pipes.idle();
  log.calls.length = 0;
  rDir.render({ eye: [0, 1, 4], target: [0, 0, 0], fov: 50 }, 0);
  const dirCutDraws = log.calls.filter((d) => d.pipeline?.d?.fragment?.entryPoint === 'fs_pbr_cutout_direct');
  assert.ok(dirCutDraws.length >= 1, 'direct 4x MSAA cutout uses fs_pbr_cutout_direct');
  assert.equal(dirCutDraws[0].pipeline.d.multisample?.alphaToCoverageEnabled, true, 'direct 4x MSAA cutout enables hardware A2C');
  assert.deepEqual(log.errors, [], 'zero fake-gpu validation errors on 4x MSAA direct cutout');
  rDir.dispose();
});
