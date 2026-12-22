import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { install, canvas, log, memory, devices } from './helpers/fake-gpu.mjs';
import { createScene, geom, defineMaterial, packCompactScatter } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { COMPOSITE_AGX_WGSL, SS_CONTACT_SHADOW_WGSL } from '../src/gpu/post-shaders.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildLeanDirectPbrWgsl, traitBits } from '../src/gpu/pbr-include.mjs';
import {
  buildCustomFieldPbrWgsl,
  LEAF_SCATTER_WGSL,
  PBR_MESH_SKINNED_WGSL,
  PBR_SCATTER_WGSL,
} from '../src/gpu/extra-shaders.mjs';
import { CDLOD_TERRAIN_WGSL, CDLOD_TERRAIN_PBR_WGSL } from '../src/gpu/terrain-cdlod.mjs';
import { SHADOW_CATCHER_WGSL, WATER_WGSL, GLASS_WGSL } from '../src/gpu/trans-shaders.mjs';
import { VISBUF_RESOLVE_WGSL } from '../src/meshlet/visbuffer.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';

const CAM = { eye: [0, 1.5, 4.0], target: [0, 0.3, 0], up: [0, 1, 0], fov: 45, near: 0.1, far: 150 };

function makeSkinnedBox() {
  const m = geom.bevelBox(0.5, 0.5, 0.5, 0.02, 1);
  const vc = m.positions.length / 3;
  return {
    ...m,
    joints: new Uint16Array(vc * 4),
    weights: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)),
  };
}

function makePose() {
  const f = new Float32Array(16 * 4);
  for (let j = 0; j < 4; j++) f[j * 16] = f[j * 16 + 5] = f[j * 16 + 10] = f[j * 16 + 15] = 1;
  return f;
}

async function settle(r, n = 3) {
  for (let i = 0; i < n; i++) {
    r.render(CAM, i * 0.016, { force: true });
    await r.whenReady();
  }
}

test('6.3 (F17): Sun OFF (sunIntensity=0) with contactShadows:true changes nothing — no composite darkening, no forced Z-prepass, no rt.cs', async () => {
  install();
  log.errors.length = 0;
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: true, contactShadows: true });
  await r.init(canvas(240, 135), { width: 240, height: 135 });
  const dev = devices[beforeDev];

  const sc = createScene({ preset: 'night', sunIntensity: 0, bloomStrength: 0 });
  sc.add('floor', geom.plane(10, 10), { id: 'fl', color: '#888888', roughness: 0.7 });
  sc.add('lampBox', geom.bevelBox(0.5, 0.5, 0.5, 0.02), { id: 'glow', color: '#222222', emissive: '#ffaa44', emissiveIntensity: 3.0 }, { pos: [0, 0.3, 0] });
  sc.addLight({ type: 'point', pos: [1.5, 1.5, 1.5], color: '#ffffff', intensity: 12, range: 12 });
  await r.setScene(sc);
  await settle(r, 3);

  log.calls.length = 0;
  r.render(CAM, 0.1, { force: true });
  const passLabels = [...new Set(log.calls.map((c) => c.pass?.label).filter(Boolean))];

  assert.equal((r._fU[99] & (1 << 26)) !== 0, false, 'composite bit 26 MUST NOT be set by contactShadows');
  assert.equal((r._fU[99] & (1 << 21)) !== 0, false, 'surface contact-shadow bit 21 MUST be 0 when sunIntensity=0');
  assert.equal(Boolean(r._pipes._contactShadowActive), false, '_contactShadowActive MUST be false when sun is off');
  assert.equal(r._rt.cs ?? null, null, 'rt.cs MUST NOT be allocated for contactShadows (VSM only)');
  assert.equal(passLabels.includes('contact-shadow'), false, 'obsolete fullscreen post contact-shadow pass MUST NOT run');
  assert.equal(passLabels.includes('hdr-z-prepass'), false, 'early depth pass MUST NOT be forced when sunIntensity=0');
  assert.equal(r._wantHdr(), false, 'sunIntensity=0 with contactShadows:true MUST NOT force HDR when no other HDR effect is enabled');
  assert.deepEqual(log.errors, [], `zero fake-gpu errors when sun is off: ${log.errors.join('; ')}`);

  // Runtime toggle sunIntensity 0 -> 3.5 -> 0 cleanly activates and deactivates surface contact shadows
  r.setEnvironment({ sunIntensity: 3.5 });
  await settle(r, 3);
  assert.equal(Boolean(r._pipes._contactShadowActive), true, 'raising sunIntensity > 0 activates surface contact shadows');
  assert.equal((r._fU[99] & (1 << 21)) !== 0, true, 'bit 21 turns ON once sunIntensity > 0');
  assert.equal((r._fU[99] & (1 << 26)) !== 0, false, 'composite bit 26 stays OFF');
  r.setEnvironment({ sunIntensity: 0 });
  await settle(r, 2);
  assert.equal(Boolean(r._pipes._contactShadowActive), false, 'dropping sunIntensity back to 0 deactivates surface contact shadows');
  assert.equal((r._fU[99] & (1 << 21)) !== 0, false, 'bit 21 turns OFF once sunIntensity returns to 0');
  assert.deepEqual(log.errors, [], `zero fake-gpu errors across runtime sunIntensity toggle: ${log.errors.join('; ')}`);

  r.dispose();
  assert.equal(memory(dev).bytes, 0, 'zero VRAM leaks after dispose');
});

test('6.3 (F17): Sun UP with contactShadows:true runs early depth pass (incl. still defineMaterial, excl. POM/cutout/skinned/scatter), resolves 1x depth for 4x MSAA, binds @group(3) in hdr-opaque, and skips mirrors/side views', async () => {
  install();
  log.errors.length = 0;
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: true, contactShadows: true });
  await r.init(canvas(240, 135), { width: 240, height: 135 });
  const dev = devices[beforeDev];

  const stillFieldMat = defineMaterial(({ float, vec3 }) => ({
    color: vec3(0.55, 0.6, 0.65),
    roughness: float(0.5),
    metallic: float(0.0),
  }), { id: 'still_field' });

  const pomFieldMat = defineMaterial(({ float, vec3, uv }) => ({
    color: vec3(0.6, 0.55, 0.5),
    roughness: float(0.6),
    height: uv.x.mul(0.5),
  }), { id: 'pom_field', relief: 'pom' });

  const dispFieldMat = defineMaterial(({ float, vec3 }) => ({
    color: vec3(0.5, 0.65, 0.55),
    roughness: float(0.5),
    positionOffset: vec3(0, 0.05, 0),
  }), { id: 'disp_field' });

  const sc = createScene({ preset: 'outdoor', sunIntensity: 3.8, bloomStrength: 0 });
  sc.add('floor', geom.plane(12, 12), { id: 'fl', color: '#888888', roughness: 0.7 });
  sc.add('box', geom.bevelBox(0.4, 0.4, 0.4, 0.02), { id: 'bx', color: '#777777', roughness: 0.5 }, { pos: [0, 0.25, 0] });
  sc.add('fieldSolid', geom.bevelBox(0.4, 0.4, 0.4, 0.02), stillFieldMat, { pos: [-1.2, 0.25, 0] });
  sc.add('dispSolid', geom.bevelBox(0.4, 0.4, 0.4, 0.02), dispFieldMat, { pos: [-0.6, 0.25, 0.8] });
  sc.add('clippedBox', geom.bevelBox(0.4, 0.4, 0.4, 0.02), { id: 'clb', color: '#886655', roughness: 0.5, clipPlanes: [[0, 1, 0, -0.1]] }, { pos: [0.8, 0.25, 0.4] });
  sc.add('hiddenBox', geom.bevelBox(0.4, 0.4, 0.4, 0.02), { id: 'hbx', color: '#555555', roughness: 0.5 }, { pos: [0.3, 0.25, 0.9], visible: false });
  sc.add('noDwBox', geom.bevelBox(0.4, 0.4, 0.4, 0.02), { id: 'ndw', color: '#556677', roughness: 0.5, depthWrite: false }, { pos: [-0.3, 0.25, 0.9] });
  sc.add('noDtBox', geom.bevelBox(0.4, 0.4, 0.4, 0.02), { id: 'ndt', color: '#665577', roughness: 0.5, depthTest: false }, { pos: [-0.9, 0.25, 0.9] });
  sc.add('polyOffBox', geom.bevelBox(0.4, 0.4, 0.4, 0.02), { id: 'pob', color: '#776655', roughness: 0.5, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }, { pos: [1.1, 0.25, -0.5] });
  sc.add('pomSlab', geom.plane(3, 3), pomFieldMat, { pos: [1.5, 0.01, 0] });
  sc.add('cutoutCard', geom.plane(0.8, 0.8), { id: 'cut', color: '#44aa44', alphaCutoff: 0.5 }, { pos: [0, 0.6, -1.2] });
  sc.add('glassPane', geom.bevelBox(0.8, 0.8, 0.05, 0.01), { id: 'gl', color: '#ddeeff', layer: 'glass', transmission: 0.9, ior: 1.5, roughness: 0.05 }, { pos: [1.2, 0.6, 0.8] });
  sc.skins = [{ jointMatrices: makePose(), jointCount: 4 }];
  sc.add('hero', makeSkinnedBox(), { id: 'sk', color: '#aa7766', roughness: 0.6 }, { pos: [-1.5, 0.3, -1.0], skinIndex: 0 });
  sc.addScatter('grass', geom.plane(0.1, 0.2), { id: 'gr', color: '#338833', roughness: 0.8 }, packCompactScatter([{ pos: [0.5, 0.1, 0.5], scale: 1 }]));
  await r.setScene(sc);
  const mirror = await r.addPlanarMirror('m1', { pos: [0, 0.02, -3], normal: [0, 0, 1], size: [4, 2], resolutionScale: 0.5, format: 'rgba16float' });
  await settle(r, 4);

  // Capture pass sequence + bit 21 across main render and mirror capture
  const bit21Log = [];
  const origWriteBuf = dev.queue.writeBuffer.bind(dev.queue);
  dev.queue.writeBuffer = (buf, off, data, ...rest) => {
    if (buf === r._frameBuffer && off === 0) {
      const u = new Uint32Array(ArrayBuffer.isView(data) ? data.buffer : data, ArrayBuffer.isView(data) ? data.byteOffset : 0, 100);
      bit21Log.push({ aside: Boolean(r._aside), bit21: (u[99] & (1 << 21)) !== 0, bit26: (u[99] & (1 << 26)) !== 0 });
    }
    return origWriteBuf(buf, off, data, ...rest);
  };

  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAM, 0.2, { force: true });
  dev.queue.writeBuffer = origWriteBuf;

  assert.deepEqual(log.errors, [], `zero strict fake-gpu errors with 4x MSAA contactShadows + mirror: ${log.errors.join('; ')}`);
  assert.equal(Boolean(r._pipes._contactShadowActive), true, '_contactShadowActive MUST be true when sun is up');

  // Verify bit 21 is OFF in mirror (_aside=true) and ON in main view (_aside=false); bit 26 is ALWAYS OFF (no VSM)
  const mirrorFrames = bit21Log.filter((x) => x.aside);
  const mainFrames = bit21Log.filter((x) => !x.aside);
  assert.ok(mirrorFrames.length >= 1, 'planar mirror rendered an aside pass');
  assert.ok(mirrorFrames.every((x) => !x.bit21 && !x.bit26), `mirror aside pass MUST keep bit 21 & bit 26 off: ${JSON.stringify(mirrorFrames)}`);
  assert.ok(mainFrames.length >= 1 && mainFrames.every((x) => x.bit21 && !x.bit26), `main view MUST set bit 21 and keep composite bit 26 off: ${JSON.stringify(mainFrames)}`);

  // Verify early depth pass + 1x depth resolve ran BEFORE hdr-opaque, and obsolete post contact-shadow pass did NOT run
  const orderedLabels = [];
  for (const c of log.calls) {
    const lbl = c.pass?.label;
    if (lbl && orderedLabels[orderedLabels.length - 1] !== lbl) orderedLabels.push(lbl);
  }
  const idxZ = orderedLabels.lastIndexOf('hdr-z-prepass');
  const idxEarlyRes = orderedLabels.lastIndexOf('early-depth-resolve');
  const idxOpaque = orderedLabels.lastIndexOf('hdr-opaque');
  assert.ok(idxZ >= 0, `hdr-z-prepass must run for contactShadows with <=8 lamps & 4x MSAA (got: ${orderedLabels.join(' -> ')})`);
  assert.ok(idxEarlyRes > idxZ && idxEarlyRes < idxOpaque, `early-depth-resolve (dRes) must run between hdr-z-prepass and hdr-opaque (got: ${orderedLabels.join(' -> ')})`);
  assert.equal(orderedLabels.includes('contact-shadow'), false, 'obsolete fullscreen post contact-shadow pass must NOT run');
  assert.equal(r._rt.cs ?? null, null, 'rt.cs must NOT be allocated without VSM');

  // Verify hdr-z-prepass included ordinary solids + still defineMaterial, while excluding POM, cutout, skinned, scatter, glass
  const zDraws = log.calls.filter((c) => c.pass?.label === 'hdr-z-prepass' && c.kind === 'drawIndexed');
  const drawnSlots = new Set();
  for (const c of zDraws) {
    const instCount = c.args?.[1] ?? 1;
    const firstInst = c.args?.[4] ?? 0;
    for (let k = 0; k < instCount; k++) drawnSlots.add(firstInst + k);
  }
  const slotOf = (id) => r._world.records.byId.get(id)?.slot;
  assert.ok(drawnSlots.has(slotOf('floor')), 'ordinary floor included in early depth pass');
  assert.ok(drawnSlots.has(slotOf('box')), 'ordinary box included in early depth pass');
  assert.ok(drawnSlots.has(slotOf('fieldSolid')), 'still solid defineMaterial mesh MUST be included in early depth pass');
  assert.ok(drawnSlots.has(slotOf('dispSolid')), 'displaced defineMaterial mesh MUST use displaced early depth pass (§5.3)');
  assert.ok(drawnSlots.has(slotOf('clippedBox')), 'clipped mesh MUST be included in early depth pass with clip shader (§1.6)');
  const clippedZDraw = zDraws.find((c) => c.args?.[4] === slotOf('clippedBox'));
  assert.equal(clippedZDraw?.pipeline?.d?.fragment?.entryPoint, 'fs_depth_prepass_clip', 'clipped mesh uses clip-aware early depth shader');
  const dispZDraw = zDraws.find((c) => c.args?.[4] === slotOf('dispSolid'));
  assert.ok(dispZDraw?.pipeline?.d?.vertex?.module?.code?.includes('g4_eval_vertex'), 'displaced defineMaterial uses displaced early depth vertex shader (§5.3)');
  assert.equal(drawnSlots.has(slotOf('hiddenBox')), false, 'hidden mesh MUST stay excluded from early depth pass');
  assert.equal(drawnSlots.has(slotOf('noDwBox')), false, 'depthWrite:false mesh MUST stay excluded from early depth pass');
  assert.equal(drawnSlots.has(slotOf('noDtBox')), false, 'depthTest:false mesh MUST stay excluded from early depth pass');
  assert.equal(drawnSlots.has(slotOf('polyOffBox')), false, 'polygonOffset mesh MUST stay excluded from early depth pass');
  assert.equal(drawnSlots.has(slotOf('pomSlab')), false, 'relief: "pom" mesh MUST stay excluded from early depth pass (§5.4)');
  assert.equal(drawnSlots.has(slotOf('cutoutCard')), false, 'cutout mesh MUST stay excluded from early depth pass');
  assert.equal(drawnSlots.has(slotOf('hero')), false, 'skinned mesh MUST stay excluded from early depth pass');
  assert.equal(drawnSlots.has(slotOf('glassPane')), false, 'glass mesh MUST stay excluded from early depth pass');

  // Verify hdr-opaque binds @group(3) carrying early depth (rt.odv) at binding 8 on ordinary/field/POM/skinned/scatter receivers, while glass does NOT
  const opaqueDraws = log.calls.filter((c) => c.pass?.label === 'hdr-opaque' && (c.kind === 'drawIndexed' || c.kind === 'drawIndexedIndirect'));
  let g3WithDepthCount = 0;
  for (const c of opaqueDraws) {
    const g3 = c.groups?.[3];
    if (g3?.entries?.some((e) => e.binding === 8 && e.resource === r._rt.odv)) g3WithDepthCount++;
  }
  assert.ok(g3WithDepthCount >= 6, `hdr-opaque must bind @group(3) binding 8 (rt.odv) on ordinary/field/POM/skinned/scatter receivers (got ${g3WithDepthCount})`);
  const pomOpaqueDraw = opaqueDraws.find((c) => c.kind === 'drawIndexed' && c.args?.[4] === slotOf('pomSlab'));
  assert.ok(pomOpaqueDraw?.groups?.[3]?.entries?.some((e) => e.binding === 8 && e.resource === r._rt.odv), 'relief:"pom" material still RECEIVES contact shadows via @group(3) binding 8');
  const glassDraws = log.calls.filter((c) => c.pass?.label === 'hdr-transparent' && c.kind === 'drawIndexed' && c.args?.[4] === slotOf('glassPane'));
  assert.ok(glassDraws.length >= 1, 'glass pane rendered in hdr-transparent');
  assert.ok(glassDraws.every((c) => !c.groups?.[3]?.entries?.some((e) => e.binding === 8)), 'glass MUST NOT bind contact-shadow depth (returns 1.0)');

  // Verify resize + setMsaaCount(1) + setMsaaCount(4) preserve contact shadows with fresh rt.odv and zero stale-texture errors
  log.errors.length = 0;
  r.resize(320, 180);
  await settle(r, 2);
  r.setMsaaCount(1);
  await r.whenReady();
  await settle(r, 2);
  assert.equal(Boolean(r._pipes._contactShadowActive), true, 'setMsaaCount(1) preserves _contactShadowActive');
  r.setMsaaCount(4);
  await r.whenReady();
  await settle(r, 2);
  assert.equal(Boolean(r._pipes._contactShadowActive), true, 'setMsaaCount(4) preserves _contactShadowActive');
  assert.deepEqual(log.errors, [], `zero fake-gpu errors across resize & MSAA 4x->1x->4x rebuilds: ${log.errors.join('; ')}`);

  mirror?.destroy?.();
  r.dispose();
  assert.equal(memory(dev).bytes, 0, 'zero VRAM leaks after dispose');
});

test('6.3 (§1.4 slot budget): 16-slot fallback drops optional features in exact order (contact shadows -> area light table -> lamp patterns) and NEVER drops the material shader', async () => {
  const { resolveOptionalTextureSlots } = await import('../src/gpu/extra-shaders.mjs');
  assert.equal(typeof resolveOptionalTextureSlots, 'function', 'resolveOptionalTextureSlots must be exported from extra-shaders.mjs');

  // Direct unit checks of exact Plan §1.4 rule 2 drop order on a 16-slot card (12 core PBR)
  const r3 = resolveOptionalTextureSlots(16, 3, { contactShadows: true, areaLights: true, lightCookies: true, strandDom: false });
  assert.equal(r3.contactShadows, false, '3 ext tex + all 3 optional: contact shadows dropped 1st');
  assert.equal(r3.areaLights, false, '3 ext tex + all 3 optional: area light table dropped 2nd');
  assert.equal(r3.lightCookies, true, '3 ext tex + all 3 optional: lamp patterns kept in last slot (12+3+1=16)');
  assert.deepEqual(r3.droppedFeatures, ['contact shadows', 'area light table']);

  const r3NoArea = resolveOptionalTextureSlots(16, 3, { contactShadows: true, areaLights: false, lightCookies: true, strandDom: false });
  assert.equal(r3NoArea.contactShadows, false, '3 ext tex + contact + cookies: drops contact shadows first');
  assert.equal(r3NoArea.lightCookies, true, '3 ext tex + contact + cookies: keeps lamp patterns (12+3+1=16)');
  assert.deepEqual(r3NoArea.droppedFeatures, ['contact shadows']);

  const r4 = resolveOptionalTextureSlots(16, 4, { contactShadows: true, areaLights: true, lightCookies: true, strandDom: false });
  assert.equal(r4.contactShadows, false);
  assert.equal(r4.areaLights, false);
  assert.equal(r4.lightCookies, false);
  assert.deepEqual(r4.droppedFeatures, ['contact shadows', 'area light table', 'lamp patterns']);

  // Live strict fake-gpu (16 sampled textures/stage) with contactShadows:true + lightCookies + 3-tex & 4-tex defineMaterial + water + glass + skinned + scatter
  install();
  log.errors.length = 0;
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, contactShadows: true, forceBaseline: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const mat3 = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 't0' }).xyz
      .add(f.sampleTexture(f.uv, { texture: 't1' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 't2' }).xyz)
      .mul(0.33),
    roughness: 0.5,
  }), { id: 'mat3', textures: { t0: { dimension: '2d' }, t1: { dimension: '2d' }, t2: { dimension: '2d' } } });

  const mat4 = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 'a0' }).xyz
      .add(f.sampleTexture(f.uv, { texture: 'a1' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 'a2' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 'a3' }).xyz)
      .mul(0.25),
    roughness: 0.5,
  }), { id: 'mat4', textures: { a0: { dimension: '2d' }, a1: { dimension: '2d' }, a2: { dimension: '2d' }, a3: { dimension: '2d' } } });

  const sc = createScene({ preset: 'outdoor', sunIntensity: 3.8, bloomStrength: 0 });
  sc.add('plain', geom.plane(6, 6), { id: 'pl', color: '#808080', roughness: 0.7 });
  sc.add('pond', geom.plane(4, 4), { id: 'wt', layer: 'water', color: '#226688' }, { pos: [0, -0.2, 0] });
  sc.add('m3', geom.bevelBox(0.5, 0.5, 0.5, 0.02), mat3, { pos: [-1, 0.3, 0] });
  sc.add('m4', geom.bevelBox(0.5, 0.5, 0.5, 0.02), mat4, { pos: [1, 0.3, 0] });
  sc.skins = [{ jointMatrices: makePose(), jointCount: 4 }];
  sc.add('sk1', makeSkinnedBox(), { id: 'skm', color: '#998877', roughness: 0.6 }, { pos: [0, 0.3, -1], skinIndex: 0 });
  sc.addScatter('sc1', geom.plane(0.1, 0.2), { id: 'scm', color: '#338833', roughness: 0.8 }, packCompactScatter([{ pos: [0.3, 0.1, 0.3], scale: 1 }]));
  sc.addLight({ type: 'spot', pos: [0, 3, 2], dir: [0, -1, 0], color: '#ffffff', intensity: 10, range: 12, cookie: { rgba: new Uint8Array(16).fill(255), width: 2, height: 2 } });
  await r.setScene(sc);
  await settle(r, 3);

  // Verify exact §1.4 fragment-stage texture/storage/uniform counts on compiled pipeline layouts
  const F = GPUShaderStage.FRAGMENT;
  const countStage = (layoutObj) => {
    let tex = 0, sto = 0, uni = 0;
    for (const bgl of layoutObj?.bindGroupLayouts ?? []) {
      for (const e of bgl?.entries ?? []) {
        if ((e.visibility & F) === 0) continue;
        if (e.texture || e.externalTexture) tex++;
        if (e.buffer?.type === 'read-only-storage' || e.buffer?.type === 'storage') sto++;
        if (e.buffer?.type === 'uniform') uni++;
      }
    }
    return { tex, sto, uni };
  };
  const baseCsLayout = r._pipes._extLayoutFor(r._pipes.described.pO().layout, false, false, true);
  const ordCounts = countStage(baseCsLayout);
  assert.equal(ordCounts.tex, 13, `ordinary/skinned/scattered with contactShadows uses exactly 13/16 textures leaving 3 free (got ${ordCounts.tex})`);
  assert.ok(ordCounts.sto <= 8 && ordCounts.uni <= 12, `ordinary stays within 8 storage / 12 uniform limits (${JSON.stringify(ordCounts)})`);
  const waterCounts = countStage(r._pipes.described.w().layout);
  assert.equal(waterCounts.tex, 14, `water MUST stay at 14/16 textures with 0 slots added (got ${waterCounts.tex})`);
  const glassCounts = countStage(r._pipes.described.gF().layout);
  assert.equal(glassCounts.tex, 11, `glass MUST stay at 11/16 textures with 0 slots added (got ${glassCounts.tex})`);
  // Meshlet VisBuffer & forward meshlet passes stay at <= 15/16 textures (0 contact-shadow slots added)
  assert.equal(VISBUF_RESOLVE_WGSL.includes('g4_csDepth'), false, 'meshlet VisBuffer shader adds 0 contact-shadow texture slots');
  const meshletEntry = r.addRenderPass({
    id: 'test-fwd-meshlet-slot-budget',
    stage: 'postOpaque',
    includeMainSceneBindGroup: true,
    wgsl: `${PBR_MESH_WGSL.replace('fn fs_pbr(', 'fn fs_meshlet(')}`,
    vertexEntry: 'vs_pbr_mesh',
    fragmentEntry: 'fs_meshlet',
    traits: () => 0,
    bindGroupLayoutEntries: [
      { binding: 7, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 8, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 9, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    ],
    draw: () => {},
  });
  const meshletNoCookieDesc = r._pipes._desc(meshletEntry.describedFn, r._pipes.traits & ~traitBits({ LIGHT_EXT: true }));
  const meshletNoCookieCounts = countStage(meshletNoCookieDesc.layout);
  assert.equal(meshletNoCookieCounts.tex, 15, `forward meshlet pass without cookies MUST stay at 15/16 textures with 0 contact-shadow slots added (got ${meshletNoCookieCounts.tex})`);
  assert.equal(Boolean(meshletNoCookieDesc._code?.includes('g4_csDepth')), false, 'forward meshlet pass MUST NOT inject g4_csDepth');
  const meshletWithCookieDesc = r._pipes._desc(meshletEntry.describedFn, r._pipes.traits);
  const meshletWithCookieCounts = countStage(meshletWithCookieDesc.layout);
  assert.ok(meshletWithCookieCounts.tex <= 16, `forward meshlet pass with cookies MUST stay <= 16/16 textures (got ${meshletWithCookieCounts.tex})`);
  assert.equal(Boolean(meshletWithCookieDesc._code?.includes('g4_csDepth')), false, 'forward meshlet pass with cookies MUST NOT inject g4_csDepth');
  r.removeCustomPass('test-fwd-meshlet-slot-budget');

  log.errors.length = 0;
  r.render(CAM, 0.1, { force: true });
  assert.deepEqual(log.errors, [], `zero strict 16-slot fake-gpu errors with contactShadows + cookies + 3-tex & 4-tex materials + water + skinned + scatter: ${log.errors.join('; ')}`);

  // Neither custom material shader was dropped!
  for (const [, own] of r._pipes.fields) {
    assert.equal(own.broken, false, `field material ${own.id} MUST NOT be dropped when optional built-in features can be shed`);
  }

  r.dispose();
  assert.equal(memory(dev).bytes, 0, 'zero VRAM leaks after dispose');
});

test('6.3: Live Rust Naga 31.0.1 validates all contact-shadow injected shaders + patcher composition + cold-boot startup shader <= 9,000 chars', async () => {
  const { injectContactShadowWgsl } = await import('../src/gpu/pipelines.mjs');
  assert.equal(typeof injectContactShadowWgsl, 'function', 'injectContactShadowWgsl must be exported from pipelines.mjs');

  const pbrCs = injectContactShadowWgsl(PBR_MESH_WGSL);
  assert.ok(pbrCs.includes('@group(3)@binding(8)var g4_csDepth:texture_depth_2d;'), 'injects @group(3) @binding(8) depth texture');
  assert.ok(pbrCs.includes('evalContactShadow('), 'injects evalContactShadow call');

  // Verify contact shadow multiplies ONLY sun sh (never lamps, emissives, or aerial fog)
  assert.ok(pbrCs.includes('sh=evSh(wp,Ng,i.clip.xy,dx,dy);}'), 'strands.mjs SH_CALL_ORIG anchor stays 100% intact');
  assert.ok(pbrCs.includes('/*G4_LEXT*/'), 'light-cookies.mjs anchor stays intact');

  // Compose ALL 4 patchers together (light-cookies + strands DOM + contact shadows + SSSS)
  const composed = injectSsssDiffWgsl(injectContactShadowWgsl(injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL))));
  assert.ok(composed.includes('evalLightExtMod(') && composed.includes('evalSunVis(') && composed.includes('evalContactShadow(') && composed.includes('->G4SsssOut{'), 'all 4 shader patchers compose cleanly');

  const leafCs = injectContactShadowWgsl(LEAF_SCATTER_WGSL);
  const terrainBiomeCs = injectContactShadowWgsl(CDLOD_TERRAIN_WGSL);
  const terrainPbrCs = injectContactShadowWgsl(CDLOD_TERRAIN_PBR_WGSL);
  const skinnedCs = injectContactShadowWgsl(PBR_MESH_SKINNED_WGSL);
  const scatterCs = injectContactShadowWgsl(PBR_SCATTER_WGSL);
  const shadowCatcherCs = injectContactShadowWgsl(SHADOW_CATCHER_WGSL);
  const fieldMat = defineMaterial(({ float, vec3 }) => ({ color: vec3(0.5, 0.6, 0.7), roughness: float(0.4) }));
  const fieldCs = injectContactShadowWgsl(buildCustomFieldPbrWgsl(fieldMat.fieldGraph.wgsl, 'mesh'));
  const pomMat = defineMaterial(({ float, vec3, uv }) => ({ color: vec3(0.6, 0.5, 0.4), roughness: float(0.5), height: uv.x.mul(0.5) }), { relief: 'pom' });
  const pomCs = injectContactShadowWgsl(buildCustomFieldPbrWgsl(pomMat.fieldGraph.wgsl, 'mesh'));

  assert.ok(leafCs.includes('evalContactShadow('), 'LEAF_SCATTER_WGSL receives contact shadows');
  assert.ok(terrainBiomeCs.includes('evalContactShadow('), 'CDLOD_TERRAIN_WGSL receives contact shadows');
  assert.ok(terrainPbrCs.includes('evalContactShadow('), 'CDLOD_TERRAIN_PBR_WGSL receives contact shadows');
  assert.ok(fieldCs.includes('evalContactShadow('), 'defineMaterial PBR receives contact shadows');
  assert.ok(pomCs.includes('evalContactShadow('), 'defineMaterial relief:"pom" receives contact shadows');
  assert.equal(injectContactShadowWgsl(WATER_WGSL), WATER_WGSL, 'WATER_WGSL MUST NOT be modified by injectContactShadowWgsl');
  assert.equal(injectContactShadowWgsl(GLASS_WGSL), GLASS_WGSL, 'GLASS_WGSL MUST NOT be modified by injectContactShadowWgsl');

  // Cold-boot lean startup shader MUST stay <= 9,000 chars and NOT contain contact shadows
  const leanStudio = buildLeanDirectPbrWgsl(traitBits({ STUDIO: true, BOXES: true }), false, { simpleMat: true, agxOnly: true });
  const leanOutdoor = buildLeanDirectPbrWgsl(traitBits({ SKY: true, SHADOW: true }), false, { simpleMat: true, agxOnly: true });
  assert.ok(leanStudio.length <= 9000, `lean studio startup shader (${leanStudio.length}) must stay <= 9,000 chars`);
  assert.ok(leanOutdoor.length <= 9000, `lean outdoor startup shader (${leanOutdoor.length}) must stay <= 9,000 chars`);
  assert.equal(leanOutdoor.includes('g4_csDepth'), false, 'cold-boot lean shader must stay untouched');

  // Keep SS_CONTACT_SHADOW_WGSL export intact for backwards compatibility
  assert.ok(SS_CONTACT_SHADOW_WGSL.includes('if(sp.x==fp.x&&sp.y==fp.y){continue;}'));
  assert.ok(COMPOSITE_AGX_WGSL.includes('modeParams.w&(1u<<26u)'));

  // Live Rust Naga 31.0.1 validation
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    resolve(here, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
    resolve(here, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  ];
  const bridgePath = candidates.find((p) => existsSync(p));
  if (bridgePath) {
    const { validateWgsl } = await import(pathToFileURL(bridgePath).href);
    for (const [label, wgsl] of [
      ['PBR_MESH + contactShadow', pbrCs],
      ['PBR_MESH + cookies + DOM + contactShadow + SSSS', composed],
      ['PBR_MESH_SKINNED + contactShadow', skinnedCs],
      ['PBR_SCATTER + contactShadow', scatterCs],
      ['LEAF_SCATTER + contactShadow', leafCs],
      ['CDLOD_TERRAIN biome + contactShadow', terrainBiomeCs],
      ['CDLOD_TERRAIN PBR + contactShadow', terrainPbrCs],
      ['SHADOW_CATCHER + contactShadow', shadowCatcherCs],
      ['defineMaterial field + contactShadow', fieldCs],
      ['defineMaterial relief:pom + contactShadow', pomCs],
    ]) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error ?? ''}`);
    }
  }
});
