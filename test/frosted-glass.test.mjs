import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, memory, V3 } from './helpers/fake-gpu.mjs';

const { createScene, geom } = await import(V3 + 'src/index.mjs');
const { normalizeMaterial } = await import(V3 + 'src/core/index.mjs');
const { WebGpuCinemaRenderer } = await import(V3 + 'src/gpu/renderer.mjs');
const { packMaterialGpu } = await import(V3 + 'src/gpu/material-pack.mjs');
const { GLASS_WGSL, GLASS_SKINNED_WGSL, WATER_WGSL } = await import(V3 + 'src/gpu/trans-shaders.mjs');
const { EXT_PACK_WGSL } = await import(V3 + 'src/gpu/pbr-baker.mjs');
const hdrFrameMod = await import(V3 + 'src/gpu/hdr-frame.mjs');
const { GL_GLASS_FS, copyGlBg } = await import(V3 + 'src/viewer/viewer-io.mjs');

const CAM = { eye: [0, 0.8, 4.5], target: [0, 0.5, 0], up: [0, 1, 0], fov: Math.PI / 4, near: 0.1, far: 100 };
const px = (r, g, b, a = 255) => ({ rgba: new Uint8Array([r, g, b, a]), width: 1, height: 1 });

function makeCheckeredWallAndGlass(glassMat, extraObjects = []) {
  const sc = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  sc.add('wall', geom.bevelBox(4, 4, 0.1, 0), { id: 'wallMat', color: [0.9, 0.9, 0.9], roughness: 0.7 }, { pos: [0, 0.5, -1.5] });
  sc.add('pane', geom.bevelBox(2, 2, 0.08, 0), { id: 'glassMat', layer: 'glass', transmission: 1, ior: 1.5, thickness: 0.1, ...glassMat }, { pos: [0, 0.5, 0] });
  for (const o of extraObjects) sc.add(o.id, o.mesh, o.mat, o.opts);
  return sc;
}

function countStageResources(pipelineLayout, stageBit) {
  let sampled = 0, storage = 0, uniform = 0;
  for (const bgl of pipelineLayout?.bindGroupLayouts ?? []) {
    for (const e of bgl?.entries ?? []) {
      if (!((e.visibility ?? 0) & stageBit)) continue;
      if (e.texture) sampled++;
      if (e.buffer) {
        const t = e.buffer.type ?? 'uniform';
        if (t === 'uniform') uniform++;
        else if (t === 'storage' || t === 'read-only-storage') storage++;
      }
    }
  }
  return { sampled, storage, uniform };
}

test('F30 frosted glass: roughness=0 stays sharp, roughness=0.6 runs blur pyramid & scales LOD with roughness and thickness', async () => {
  // 1. packMaterialGpu preserves exact roughness=0 on glass so blurLod is 0 (sharp), while opaque clamps to 0.02.
  const packedClear = packMaterialGpu(normalizeMaterial({ id: 'g0', layer: 'glass', transmission: 1, roughness: 0 }), new Float32Array(40));
  const packedFrosted = packMaterialGpu(normalizeMaterial({ id: 'g6', layer: 'glass', transmission: 1, roughness: 0.6 }), new Float32Array(40));
  const packedOpaque = packMaterialGpu(normalizeMaterial({ id: 'o0', roughness: 0 }), new Float32Array(40));
  assert.equal(packedClear[3], 0, 'glass roughness=0 is preserved as 0 (not clamped to 0.02)');
  assert.ok(Math.abs(packedFrosted[3] - 0.6) < 1e-6, 'glass roughness=0.6 is preserved');
  assert.ok(Math.abs(packedOpaque[3] - 0.02) < 1e-6, 'opaque roughness=0 keeps existing 0.02 floor');

  // 2. Shader & blur-pyramid contract: GLASS_BLUR_WGSL exists (fragment pass, no illegal storage texture),
  //    and fs_glass_front computes blurLod from roughness + thickness and samples opqTex at blurLod.
  assert.equal(typeof hdrFrameMod.GLASS_BLUR_WGSL, 'string', 'hdr-frame exports GLASS_BLUR_WGSL');
  assert.ok(!/texture_storage_2d/.test(hdrFrameMod.GLASS_BLUR_WGSL), 'GLASS_BLUR_WGSL is WebGPU 1.0 fragment-legal');
  assert.ok(/textureNumLevels\(opqTex\)/.test(GLASS_WGSL), 'fs_glass_front queries opqTex mip pyramid depth');
  assert.ok(/let blurLod\s*=/.test(GLASS_WGSL), 'fs_glass_front computes blurLod from roughness and thickness');
  assert.ok(/textureSampleLevel\(opqTex,linS,trOpqUv\([^)]*\),blurLod\)/.test(GLASS_WGSL), 'fs_glass_front samples opqTex using blurLod');

  // 3. Runtime: roughness=0 allocates mipmapped rt.oc but skips blur passes (stays crisp mip 0).
  install();
  const rClear = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await rClear.init(canvas(320, 180), { width: 320, height: 180 });
  await rClear.setScene(makeCheckeredWallAndGlass({ roughness: 0 }));
  await rClear.whenTexturesReady();
  log.calls.length = 0;
  log.errors.length = 0;
  rClear.render(CAM, 0.1, { force: true });
  assert.equal(log.errors.length, 0, `clear glass errors: ${log.errors.join('; ')}`);
  const clearBlurs = log.calls.filter((c) => c.pass?.label === 'glass-blur');
  assert.equal(clearBlurs.length, 0, 'roughness=0 glass without roughness map skips glass-blur passes');
  assert.ok((rClear._rt.ocMips ?? 1) > 1, 'glass scene allocates mipmapped rt.oc ready for live roughness edits');
  rClear.dispose();

  // 4. Runtime: roughness=0.6 runs glass-blur mip chain AFTER hdr-opaque and BEFORE hdr-transparent.
  install();
  const rFrost = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await rFrost.init(canvas(320, 180), { width: 320, height: 180 });
  await rFrost.setScene(makeCheckeredWallAndGlass({ roughness: 0.6, thickness: 0.25 }));
  await rFrost.whenTexturesReady();
  log.calls.length = 0;
  log.errors.length = 0;
  rFrost.render(CAM, 0.1, { force: true });
  assert.equal(log.errors.length, 0, `frosted glass errors: ${log.errors.join('; ')}`);
  const blurCalls = log.calls.filter((c) => c.pass?.label === 'glass-blur');
  const expectedMips = rFrost._rt.ocMips - 1;
  assert.equal(blurCalls.length, expectedMips, `frosted glass dispatches ${expectedMips} glass-blur mip passes`);
  assert.ok(expectedMips >= 4, `expected >= 4 blur mip levels at 320x180, got ${expectedMips}`);
  const firstBlurIdx = log.calls.findIndex((c) => c.pass?.label === 'glass-blur');
  const lastOpaqueIdx = log.calls.findLastIndex((c) => c.pass?.label === 'hdr-opaque');
  const firstTransIdx = log.calls.findIndex((c) => c.pass?.label === 'hdr-transparent');
  assert.ok(lastOpaqueIdx >= 0 && firstBlurIdx > lastOpaqueIdx && firstBlurIdx < firstTransIdx,
    `glass-blur (${firstBlurIdx}) runs after hdr-opaque (${lastOpaqueIdx}) and before hdr-transparent (${firstTransIdx})`);
  // Verify mip targeting: pass m writes baseMipLevel = m + 1
  for (let m = 0; m < blurCalls.length; m++) {
    const att = blurCalls[m].pass.colorAttachments[0].view;
    assert.equal(att.v?.baseMipLevel, m + 1, `glass-blur pass ${m} writes mip ${m + 1}`);
    assert.equal(att.v?.mipLevelCount, 1, `glass-blur pass ${m} attaches single-mip view`);
  }
  const frostDev = rFrost.device, blurBuf = rFrost._glassBlur.uniBuf;
  rFrost.dispose();
  assert.equal(blurBuf.destroyed, true, 'dispose destroys glass-blur uniform buffer');
  assert.equal(memory(frostDev).bytes, 0, 'dispose frees all frosted glass GPU resources');
});

test('F30 frosted glass: metallicRoughnessTexture modulates glass roughness & blur', async () => {
  // Shader reads ormTex.g / extOrmTex.g gated by (mf & 128u) == 0u for both front & back glass faces.
  assert.ok(/\(mf&128u\)==0u/.test(GLASS_WGSL), 'gSampleTex gates roughness texture sampling on (mf & 128u) == 0u');
  assert.ok(/m\.baseColorRough\.w\*txS\.rg/.test(GLASS_WGSL), 'glass shaders modulate scalar roughness by roughness texture');
  assert.ok(/evalAov\(u_frame\.modeParams\.y,bc,N,rgRaw,/.test(GLASS_WGSL), 'glass AOV reports texture-modulated roughness and perturbed normal');

  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(256, 144), { width: 256, height: 144 });
  const roughMap = px(255, 160, 0, 255); // G = 160/255 ~= 0.63 roughness
  await r.setScene(makeCheckeredWallAndGlass({ roughness: 1.0, metallicRoughnessTexture: roughMap }));
  await r.whenTexturesReady();
  const matRec = r._world.findMaterial('glassMat');
  assert.ok(matRec?.images, 'glass material with metallicRoughnessTexture has atlas images');
  assert.equal(matRec.images.flags & 128, 0, 'metallicRoughnessTexture clears no-ORM bit 128');
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAM, 0.1, { force: true });
  assert.equal(log.errors.length, 0, `roughness-mapped glass errors: ${log.errors.join('; ')}`);
  assert.ok(log.calls.some((c) => c.pass?.label === 'glass-blur'), 'metallicRoughnessTexture triggers frosted blur mip chain');
  r.dispose();
});

test('F30 frosted glass: normalTexture perturbs reflection & refraction with dedicated @group(2) and 0 extra water slots', async () => {
  // 1. WGSL declares @group(2) normalTex / extNormalTex on glass ONLY (not WATER_WGSL!), carries wt tangent, perturbs N before reflection & refraction.
  assert.ok(/@group\(2\)@binding\(0\)var normalTex:texture_2d_array<f32>;/.test(GLASS_WGSL), 'GLASS_WGSL binds normalTex at @group(2)@binding(0)');
  assert.ok(/@group\(2\)@binding\(1\)var extNormalTex:texture_2d_array<f32>;/.test(GLASS_WGSL), 'GLASS_WGSL binds extNormalTex at @group(2)@binding(1)');
  assert.ok(!WATER_WGSL.includes('normalTex'), 'WATER_WGSL does NOT gain normalTex bindings');
  assert.ok(/@location\(9\)wt:vec4f/.test(GLASS_WGSL), 'GO carries world tangent wt at @location(9)');
  assert.ok(/xTan\(n,v\.tangent\)/.test(GLASS_WGSL), 'vs_glass transforms vertex tangent via xTan');
  assert.ok(/xTan\(n,sg\.tan\)/.test(GLASS_SKINNED_WGSL), 'vs_glass_skinned transforms skinned tangent via xTan');
  assert.ok(/\(mf&64u\)==0u/.test(GLASS_WGSL), 'gSampleTex gates normal map sampling on (mf & 64u) == 0u');
  assert.ok(/recN\(/.test(GLASS_WGSL), 'glass reconstructs tangent-space normal Z via recN()');
  assert.ok(/fn gCotF\(/.test(GLASS_WGSL), 'glass includes cotangent-frame fallback gCotF() for meshes without tangents');
  // Perturbed N must be computed before both boRaw (refraction) and gEnv (reflection) in fs_glass_front.
  const fsFront = GLASS_WGSL.slice(GLASS_WGSL.indexOf('fn fs_glass_front('));
  const idxN = fsFront.indexOf('gPerturbN(');
  const idxBo = fsFront.indexOf('let boRaw=');
  const idxEnv = fsFront.indexOf('gEnv(N,V,');
  assert.ok(idxN > 0 && idxN < idxBo && idxN < idxEnv, 'normal map perturbs N BEFORE refraction (boRaw) and reflection (gEnv)');

  // 2. Slot budget verification & water + glass + normalTexture + skinned glass + PreSkin coexistence.
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(320, 180), { width: 320, height: 180 });
  const normMap = px(200, 128, 255, 255); // tilted normal
  const transMap = px(180, 0, 0, 255);    // R = transmission ~0.71
  const sc = makeCheckeredWallAndGlass(
    { roughness: 0.4, normalTexture: normMap, normalStrength: 1.2, transmissionTexture: transMap },
    [
      { id: 'sea', mesh: geom.bevelBox(8, 0.1, 8, 0), mat: { id: 'waterMat', layer: 'water', color: [0.1, 0.3, 0.4] }, opts: { pos: [0, -1, 0] } },
    ],
  );
  await r.setScene(sc);
  await r.whenTexturesReady();

  // Check pipeline layouts strictly obey WebGPU 1.0 16/8/12 limits and water stays at 14 sampled textures.
  const F = GPUShaderStage.FRAGMENT;
  const waterPipe = r._pipes.use('w') ?? r._pipes.get('w');
  const glassFrontPipe = r._pipes.use('gF') ?? r._pipes.get('gF');
  const glassBackPipe = r._pipes.use('gB') ?? r._pipes.get('gB');
  assert.ok(r._pipes.layouts.glass, 'Pipelines defines dedicated layouts.glass');
  assert.ok(waterPipe && glassFrontPipe && glassBackPipe, 'water & glass pipelines compiled');
  const wRes = countStageResources(waterPipe.d.layout, F);
  const gRes = countStageResources(glassFrontPipe.d.layout, F);
  assert.equal(wRes.sampled, 14, `water fragment sampled textures unchanged at 14 (got ${wRes.sampled})`);
  assert.equal(gRes.sampled, 11, `glass fragment sampled textures is 11 <= 16 (got ${gRes.sampled})`);
  assert.ok(gRes.storage <= 8 && gRes.uniform <= 12, `glass storage=${gRes.storage}/8, uniform=${gRes.uniform}/12`);

  // Confirm transmissionTexture flag & channel.
  const matRec = r._world.findMaterial('glassMat');
  assert.equal(matRec.images.flags & 64, 0, 'normalTexture clears no-normal bit 64');
  assert.notEqual(matRec.images.flags & 32, 0, 'transmissionTexture sets bit 32');
  assert.ok(/textureSampleLevel\(cT,sp,uv,0\.0\)\.r,\(u\.fl&16u\)!=0u\);o=vec4f\(.+,a\.g,a\.b,tr\)/.test(EXT_PACK_WGSL),
    'EXT_PACK_WGSL packs transmissionTexture.r into ormArray.a');
  assert.ok(/\(mf&32u\)!=0u\)\{trm=textureSampleGrad\([^)]+\)\.a/.test(GLASS_WGSL),
    'GLASS_WGSL reads transmission factor from ormTex.a / extOrmTex.a');

  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAM, 0.1, { force: true });
  assert.equal(log.errors.length, 0, `water+normal-glass errors: ${log.errors.join('; ')}`);
  const trCalls = log.calls.filter((c) => c.pass?.label === 'hdr-transparent' && c.kind === 'drawIndexed');
  const waterDraw = trCalls.find((c) => c.pipeline === waterPipe);
  const glassDraw = trCalls.find((c) => c.pipeline === glassFrontPipe);
  assert.ok(waterDraw && glassDraw, 'both water and glass drew in hdr-transparent');
  assert.ok(waterDraw.groups[2] === r._bg.water, 'water binds bg.water at @group(2)');
  assert.ok(glassDraw.groups[2] === r._bg.glass, 'glass binds bg.glass at @group(2)');
  r.dispose();

  // 3. Skinned glass + PreSkin glass preserve @group(2) bg.glass with 0 errors and <= 11 textures.
  install();
  const rSk = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await rSk.init(canvas(256, 144), { width: 256, height: 144 });
  const rawMesh = geom.bevelBox(1, 1, 0.08, 0);
  const nv = rawMesh.positions.length / 3;
  const skinnedMesh = {
    ...rawMesh,
    joints: new Uint16Array(nv * 4),
    weights: Float32Array.from({ length: nv * 4 }, (_, k) => (k % 4 === 0 ? 1 : 0)),
    tangents: Float32Array.from({ length: nv * 4 }, (_, k) => (k % 4 === 0 || k % 4 === 3 ? 1 : 0)),
  };
  const scSk = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  const idMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  scSk.skins = [{ joints: 1, inverseBindMatrices: idMat, jointMatrices: idMat }];
  scSk.add('wall', geom.bevelBox(4, 4, 0.1, 0), { id: 'w', color: '#eee' }, { pos: [0, 0.5, -1.5] });
  scSk.add('skGlass', skinnedMesh, { id: 'skG', layer: 'glass', transmission: 1, roughness: 0.5, normalTexture: normMap }, { pos: [0, 0.5, 0], skinIndex: 0 });
  await rSk.setScene(scSk);
  await rSk.whenTexturesReady();
  log.calls.length = 0;
  log.errors.length = 0;
  rSk.render(CAM, 0.1, { force: true });
  assert.equal(log.errors.length, 0, `skinned glass errors: ${log.errors.join('; ')}`);
  const skGlassPipe = rSk._pipes.use('gSF') ?? rSk._pipes.get('gSF');
  assert.ok(skGlassPipe, 'gSF skinned glass pipeline compiled');
  assert.equal(countStageResources(skGlassPipe.d.layout, F).sampled, 11, 'gSF uses 11 sampled textures <= 16');
  const skDraws = log.calls.filter((c) => c.pass?.label === 'hdr-transparent' && c.pipeline === skGlassPipe);
  assert.ok(skDraws.length >= 1 && skDraws[0].groups[2] === rSk._bg.glass, 'skinned glass binds bg.glass at @group(2)');
  rSk.setPreSkin(true);
  log.calls.length = 0;
  log.errors.length = 0;
  rSk.render(CAM, 0.2, { force: true });
  assert.equal(log.errors.length, 0, `PreSkin glass errors: ${log.errors.join('; ')}`);
  const psDraws = log.calls.filter((c) => c.pass?.label === 'hdr-transparent' && c.kind === 'drawIndexed');
  assert.ok(psDraws.length >= 2 && psDraws.every((d) => d.groups[2] === rSk._bg.glass), 'PreSkin glass preserves bg.glass at @group(2)');
  rSk.dispose();
});

test('F30 frosted glass: 4x MSAA uses 1-mip resolveTarget, half-size RTT clamps blur sub-rect, and zero VRAM leaks', async () => {
  // 1. 4x MSAA: hdr-opaque resolveTarget MUST be a 1-mip view while bg.tr binds full-mip rt.ocv.
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(320, 180), { width: 320, height: 180 });
  await r.setScene(makeCheckeredWallAndGlass({ roughness: 0.6, thickness: 0.3 }));
  await r.whenTexturesReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAM, 0.1, { force: true });
  assert.equal(log.errors.length, 0, `4x MSAA frosted glass errors: ${log.errors.join('; ')}`);
  const opaqueCall = log.calls.find((c) => c.pass?.label === 'hdr-opaque');
  assert.ok(opaqueCall, 'hdr-opaque ran under 4x MSAA');
  const resTarget = opaqueCall.pass.colorAttachments[0].resolveTarget;
  assert.ok(resTarget === r._rt.ocv0, '4x MSAA hdr-opaque resolves into 1-mip rt.ocv0');
  assert.equal(resTarget.v?.mipLevelCount, 1, 'resolveTarget view has mipLevelCount === 1 (WebGPU 1.0 legal)');
  assert.equal(r._rt.ocv.v?.mipLevelCount, r._rt.ocMips, 'bg.tr opqTex view exposes full mip pyramid');
  assert.ok(log.calls.some((c) => c.pass?.label === 'glass-blur'), '4x MSAA runs glass-blur mip chain');

  // 2. Half-size RTT capture: glass-blur clamps source UV maxU/maxV to the active half-size sub-rect (< 0.5).
  log.calls.length = 0;
  log.errors.length = 0;
  const rtt = r.renderToTexture(CAM, 0.1, { width: 160, height: 90, format: 'rgba16float' });
  assert.equal(log.errors.length, 0, `half-size RTT frosted glass errors: ${log.errors.join('; ')}`);
  const rttBlurs = log.calls.filter((c) => c.pass?.label === 'glass-blur');
  assert.ok(rttBlurs.length >= 1, 'half-size RTT with frosted glass runs glass-blur');
  const blurBg0 = rttBlurs[0].groups[0];
  const uEntry = blurBg0.entries.find((e) => e.binding === 2);
  const f32 = new Float32Array(uEntry.resource.buffer.mem.buffer, uEntry.resource.offset ?? 0, 4);
  assert.ok(f32[0] > 0.45 && f32[0] < 0.5, `half-size RTT mip-0 blur maxU clamped to active half-rect (got ${f32[0]})`);
  assert.ok(f32[1] > 0.45 && f32[1] < 0.5, `half-size RTT mip-0 blur maxV clamped to active half-rect (got ${f32[1]})`);
  rtt.destroy();

  // 3. Resize + dispose clean up all GPU objects.
  r.resize(400, 224);
  r.render(CAM, 0.2, { force: true });
  assert.equal(log.errors.length, 0, `resized 4x MSAA frosted glass errors: ${log.errors.join('; ')}`);
  const msaaDev = r.device, blurBuf2 = r._glassBlur.uniBuf;
  r.dispose();
  assert.equal(blurBuf2.destroyed, true, 'dispose destroys MSAA glass-blur uniform buffer');
  assert.equal(memory(msaaDev).bytes, 0, 'dispose frees all MSAA + blur GPU resources');
});

test('F30 frosted glass: WebGL 2 GL_GLASS_FS and copyGlBg parity (mip blur, roughness map, normal map, no H shadow)', () => {
  assert.ok(/textureLod\(bg,/.test(GL_GLASS_FS), 'GL_GLASS_FS samples blurred background via textureLod');
  assert.ok(/uOrmMap/.test(GL_GLASS_FS), 'GL_GLASS_FS reads roughness from metallicRoughnessTexture (uOrmMap)');
  assert.ok(/uNormMap/.test(GL_GLASS_FS), 'GL_GLASS_FS reads normalTexture (uNormMap)');
  assert.ok(!/\bvec[234]\s+H\b|,\s*H\s*=/.test(GL_GLASS_FS), 'GL_GLASS_FS never shadows uniform vec4 H[10]');
  const idxN = GL_GLASS_FS.indexOf('uNormMap');
  const idxO = GL_GLASS_FS.indexOf('vec2 o=');
  const idxE = GL_GLASS_FS.indexOf('envG(N,V,');
  assert.ok(idxN > 0 && idxN < idxO && idxN < idxE, 'WebGL 2 normal map perturbs N before refraction and reflection');

  // Verify copyGlBg allocates mipmaps and calls generateMipmap
  const calls = [];
  const fakeGl = {
    drawingBufferWidth: 320, drawingBufferHeight: 180,
    TEXTURE0: 0x84c0, TEXTURE_2D: 0x0de1, RGBA8: 0x8058, RGB8: 0x8051,
    TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803,
    LINEAR: 0x2601, LINEAR_MIPMAP_LINEAR: 0x2703, CLAMP_TO_EDGE: 0x812f,
    activeTexture: () => {},
    bindTexture: () => {},
    bindSampler: () => {},
    texStorage2D: (...a) => calls.push(['texStorage2D', ...a]),
    texParameteri: (...a) => calls.push(['texParameteri', ...a]),
    copyTexSubImage2D: (...a) => calls.push(['copyTexSubImage2D', ...a]),
    generateMipmap: (...a) => calls.push(['generateMipmap', ...a]),
  };
  const s = { st: { u: -1, t: [], tg: [], s: [] }, hasS: false };
  copyGlBg(fakeGl, s, 320, 180, 3, () => {}, () => ({ id: 'bgTex' }));
  const storage = calls.find((c) => c[0] === 'texStorage2D');
  assert.ok(storage && storage[2] > 1, `copyGlBg allocates mip levels (got ${storage?.[2]})`);
  assert.ok(calls.some((c) => c[0] === 'generateMipmap' && c[1] === fakeGl.TEXTURE_2D), 'copyGlBg generates background mipmaps');
  assert.ok(calls.some((c) => c[0] === 'texParameteri' && c[2] === fakeGl.TEXTURE_MIN_FILTER && c[3] === fakeGl.LINEAR_MIPMAP_LINEAR),
    'copyGlBg sets LINEAR_MIPMAP_LINEAR for smooth frosted glass LOD filtering');
});
