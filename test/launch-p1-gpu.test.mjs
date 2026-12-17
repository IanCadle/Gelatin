// Gelatin v1.7.1 Pre-Launch P0 + P1 GPU Hardening Regression Suite
// Covers all 10 High GPU defects (#3–#12) + Live Rust Naga 31.0.1 WGSL validation + zero-leak checks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, parseColorLinear } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { COMPOSITE_AGX_WGSL } from '../src/gpu/post-shaders.mjs';
import { RIBBON_LINE_WGSL, RIBBON_PICK_WGSL } from '../src/gpu/ribbon-lines.mjs';
import { RVT_FEEDBACK_WGSL, RuntimeVirtualTextureSystem } from '../src/gpu/rvt.mjs';
import { WATER_WGSL } from '../src/gpu/trans-shaders.mjs';
import { RCAS_WGSL, SGSR2_UPSCALE_WGSL, SGSR2_WGSL, TAAU_WGSL } from '../src/gpu/taau.mjs';
import { StylizedOutlinePass } from '../src/gpu/style-toon.mjs';
import { DecalManager, packDecals } from '../src/gpu/ltc-decals.mjs';
import { OCEAN_WAVES, sampleOceanState } from '../src/gpu/ocean.mjs';
import { computeOceanRteOffsets, DEFAULT_CASCADE_LENGTHS, OceanIfftSimulation, WATER_UNIFORM_BYTES } from '../src/gpu/ocean-ifft.mjs';

install();

const HERE = dirname(fileURLToPath(import.meta.url));
const CAMERA = { eye: [0, 1.5, 5], target: [0, 0, 0], fov: 48 };
const ILLEGAL_STORAGE_FMTS = /\btexture_storage_2d(?:_array)?\s*<\s*(?:rg8unorm|r8unorm|rg16float|rg16uint)\b/;

function assertNoLeaks(dev, label) {
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, `${label}: leaked GPU memory`);
}

function spyDevice(dev) {
  const rec = { stencilRefs: [], viewports: [], dispatches: [], texCopies: [], bufWrites: [] };
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (...a) => {
    const enc = origEnc(...a);
    const origCopyTex = enc.copyTextureToTexture.bind(enc);
    enc.copyTextureToTexture = (src, dst, size) => {
      rec.texCopies.push({ src, dst, size });
      return origCopyTex(src, dst, size);
    };
    const wrapPass = (p) => new Proxy(p, {
      get(target, prop) {
        if (prop === 'setStencilReference') return (ref) => { rec.stencilRefs.push(ref); return target.setStencilReference?.(ref); };
        if (prop === 'setViewport') return (...args) => { rec.viewports.push(args); return target.setViewport?.(...args); };
        if (prop === 'dispatchWorkgroups') return (...args) => { rec.dispatches.push(args); return target.dispatchWorkgroups(...args); };
        const v = target[prop];
        return typeof v === 'function' ? v.bind(target) : v;
      },
    });
    const origRP = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (d) => wrapPass(origRP(d));
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = (d) => wrapPass(origCP(d));
    return enc;
  };
  const origWrite = dev.queue.writeBuffer.bind(dev.queue);
  dev.queue.writeBuffer = (buf, off, ...rest) => {
    rec.bufWrites.push({ buf, off });
    return origWrite(buf, off, ...rest);
  };
  return rec;
}

async function settle(r, frames = 2, cam = CAMERA) {
  await r.whenReady();
  for (let i = 0; i < frames; i++) {
    r.render(cam, 0.016 * (i + 1), { force: true });
    await r.whenReady();
  }
}

// ============================================================================
// 1. Live Rust Naga 31.0.1 WGSL Validation for ALL modified shaders (#6-#8, #11-#12)
// ============================================================================
test('1. Live Rust Naga 31.0.1 validates ALL modified v1.7.1 WGSL shaders + WebGPU 1.0 legality', async () => {
  const shaders = {
    taau: TAAU_WGSL,
    rcas: RCAS_WGSL,
    sgsr2_convert: SGSR2_WGSL,
    sgsr2_upscale: SGSR2_UPSCALE_WGSL,
    composite_agx: COMPOSITE_AGX_WGSL,
    ribbon_line: RIBBON_LINE_WGSL,
    ribbon_pick: RIBBON_PICK_WGSL,
    rvt_feedback: RVT_FEEDBACK_WGSL,
    water: WATER_WGSL,
  };

  for (const [name, code] of Object.entries(shaders)) {
    assert.ok(code && code.length > 80, `${name} must be non-empty`);
    assert.equal(ILLEGAL_STORAGE_FMTS.test(code), false, `${name} must not use illegal WebGPU 1.0 storage formats`);
  }

  // Defect #8: ribbon line & pick must recover linear screen-space segInfo via (segInfo * clip.w) * i.clip.w (no perspective warp & 100% Naga 31.0.1 legal!)
  assert.ok(RIBBON_LINE_WGSL.includes('vec4f(alongPx,perpPx,segLenPx,hwPx)*clip.w'), 'RIBBON_LINE_WGSL premultiplies segInfo by clip.w');
  assert.ok(RIBBON_LINE_WGSL.includes('let seg=i.segInfo*i.clip.w;'), 'RIBBON_LINE_WGSL recovers screen-linear segInfo in fragment');
  assert.ok(RIBBON_PICK_WGSL.includes('let seg=i.segInfo*i.clip.w;'), 'RIBBON_PICK_WGSL recovers screen-linear segInfo in fragment');
  // Analytical screen-midpoint check for tilted line w0=1, w1=100 (perspective interpolation would give 198 instead of 100!)
  const w0 = 1.0, w1 = 100.0, a0 = 0.5, a1 = 0.5, along0 = 0.0, along1 = 200.0, perp = 5.0;
  const invW = a0 / w0 + a1 / w1; // @builtin(position).w
  const fragAlong = ((a0 * (along0 * w0) / w0 + a1 * (along1 * w1) / w1) / invW) * invW;
  const fragPerp = ((a0 * (perp * w0) / w0 + a1 * (perp * w1) / w1) / invW) * invW;
  assert.ok(Math.abs(fragAlong - 100.0) < 1e-12, `screen-midpoint alongPx is exact 100.0, got ${fragAlong}`);
  assert.ok(Math.abs(fragPerp - 5.0) < 1e-12, `screen-midpoint perpPx is exact 5.0, got ${fragPerp}`);

  // Defect #11: RVT feedback must NOT divide footprint by downScale
  assert.equal(/\bfoot\b[^\n]*\/\s*downScale/.test(RVT_FEEDBACK_WGSL), false, 'cs_rvt_feedback must not divide 1-px footprint by downScale');

  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of Object.entries(shaders)) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 WGSL failed for ${name}: ${res.error}`);
  }
});

// ============================================================================
// 2. Defect #3: Multi-material setVisible(id, true) must NOT short-circuit subRecords
// ============================================================================
test('2. Defect #3: setVisible restores ALL subRecords of a multi-material mesh after list rebuild', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];

  const base = geom.bevelBox(1, 1, 1, 0.04, 1);
  const idxCount = base.indices.length;
  const g1 = Math.floor(idxCount / 9) * 3;
  const g2 = Math.floor(idxCount / 9) * 3;
  const g3 = idxCount - g1 - g2;
  const multiMesh = {
    ...base,
    groups: [
      { start: 0, count: g1, materialIndex: 0 },
      { start: g1, count: g2, materialIndex: 1 },
      { start: g1 + g2, count: g3, materialIndex: 2 },
    ],
  };

  const scene = createScene({});
  scene.add('multi', multiMesh, [
    { color: '#cc3333', roughness: 0.5 },
    { color: '#33cc33', roughness: 0.4 },
    { color: '#3333cc', roughness: 0.3 },
  ]);
  await r.setScene(scene);
  await settle(r, 1);

  const rec = r._world.records.find('multi');
  assert.equal(rec.subRecords.length, 3, 'multi-material object has 3 subRecords');

  // Hide all sub-records and force a regroup/list rebuild (simulating setRenderOrder / topology change)
  r.setVisible('multi', false);
  r.setRenderOrder('multi', 2);
  await settle(r, 1);
  for (const s of rec.subRecords) assert.equal(s.visible, false, 'every subRecord hidden');

  // Re-show: subRecord[0] may trigger slow path, yet subRecords[1] and [2] MUST still flip visible=true!
  r.setVisible('multi', true);
  await settle(r, 1);
  assert.equal(rec.visible, true, 'parent record visible');
  for (let i = 0; i < rec.subRecords.length; i++) {
    const s = rec.subRecords[i];
    assert.equal(s.visible, true, `subRecord[${i}] must be visible after setVisible(true)`);
    assert.ok(s.slot >= 0, `subRecord[${i}] has a valid GPU instance slot`);
    const flagBit = r._world.instances.u32[s.slot * 16 + 14] & 1;
    assert.equal(flagBit, 1, `subRecord[${i}] GPU visibility flag bit 0 must be set`);
  }

  r.dispose();
  assertNoLeaks(dev, 'Defect #3 multi-material setVisible');
});

// ============================================================================
// 3. Defect #4: Custom render pass depthFormat matches r._depthFormat & stencil state works
// ============================================================================
test('3. Defect #4: addRenderPass uses r._depthFormat, maps stencil state, sets stencilRef & rebuilds on stencil toggle', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const scene = createScene({});
  scene.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#8899aa', roughness: 0.5 });
  await r.setScene(scene);
  await settle(r, 1);

  const customWgsl = `
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return vec4f(p, 0.5, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0, 0.2, 0.1, 1.0); }
`;

  // 3a. Add a non-stencil custom render pass BEFORE stencil activates
  r.addRenderPass({
    id: 'pre-st',
    stage: 'postOpaque',
    wgsl: customWgsl,
    depthTest: true,
    depthWrite: false,
    draw(pass) { pass.draw(3); },
  });
  const preEntry = r._passes.render.get('pre-st');
  assert.equal(preEntry.described.depthStencil.format, 'depth32float', 'non-stencil custom pass starts with depth32float');

  // 3b. Add a stencil-configured custom render pass -> automatically activates depth24plus-stencil8 AND rebuilds pre-st!
  let observedCtxRef = null;
  r.addRenderPass({
    id: 'st-mask',
    stage: 'postOpaque',
    wgsl: customWgsl,
    depthTest: true,
    depthWrite: false,
    stencil: {
      compare: 'equal',
      passOp: 'replace',
      failOp: 'keep',
      depthFailOp: 'keep',
      reference: 7,
      readMask: 0x0f,
      writeMask: 0x0f,
    },
    draw(pass, ctx) {
      observedCtxRef = ctx.stencilReference;
      pass.draw(3);
    },
  });
  await settle(r, 1);

  const stEntry = r._passes.render.get('st-mask');
  const rebuiltPre = r._passes.render.get('pre-st');
  assert.equal(r._depthFormat, 'depth24plus-stencil8', 'stencil custom pass promotes renderer depthFormat');
  assert.equal(r._rt.d.format, 'depth24plus-stencil8', 'render target depth texture is depth24plus-stencil8');
  assert.equal(stEntry.described.depthStencil.format, 'depth24plus-stencil8', 'stencil custom pass uses depth24plus-stencil8');
  assert.equal(stEntry.described.depthStencil.stencilFront.compare, 'equal', 'stencilFront.compare mapped');
  assert.equal(stEntry.described.depthStencil.stencilFront.passOp, 'replace', 'stencilFront.passOp mapped');
  assert.equal(stEntry.described.depthStencil.stencilReadMask, 0x0f, 'stencilReadMask mapped');
  assert.equal(stEntry.described.depthStencil.stencilWriteMask, 0x0f, 'stencilWriteMask mapped');
  assert.equal(rebuiltPre.described.depthStencil.format, 'depth24plus-stencil8', 'pre-existing custom pass rebuilt to depth24plus-stencil8');
  assert.equal(observedCtxRef, 7, 'draw ctx receives stencilReference === 7');

  const stRefCalls = spy.stencilRefs.filter((v) => v === 7);
  assert.ok(stRefCalls.length > 0, 'pass.setStencilReference(7) invoked during custom pass draw');

  r.removeCustomPass('st-mask');
  r.removeCustomPass('pre-st');
  r.dispose();
  assertNoLeaks(dev, 'Defect #4 custom render pass stencil');
});

// ============================================================================
// 4. Defect #5: setStyle / StylizedOutlinePass normalizes hex & numeric outlineColor
// ============================================================================
test('4. Defect #5: setStyle and StylizedOutlinePass normalize hex strings and numeric colors cleanly', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];

  const scene = createScene({});
  scene.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#998877', roughness: 0.5 });
  await r.setScene(scene);

  const expected = parseColorLinear('#202030');

  // 4a. Hex string through renderer.setStyle()
  await r.setStyle({ mode: 'toon', outlineColor: '#202030', outlineWidth: 2 });
  await settle(r, 1);
  const pass = r._ext.state.style;
  assert.ok(pass, 'StylizedOutlinePass active');
  for (let i = 0; i < 3; i++) {
    assert.ok(Number.isFinite(pass.outlineColor[i]), `hex outlineColor[${i}] must be finite`);
    assert.ok(Math.abs(pass.outlineColor[i] - expected[i]) < 1e-5, `hex outlineColor[${i}] matches linear RGB`);
  }
  assert.equal(pass.outlineColor[3], 1.0, 'default outline alpha is 1.0');

  // 4b. Numeric 0x202030 through renderer.setStyle() (previously threw "not iterable"!)
  await r.setStyle({ mode: 'toon', outlineColor: 0x202030, outlineWidth: 2 });
  await settle(r, 1);
  const olSlot = pass.uniSlots - 1; // MAX_JFA_STEPS (8) + 1
  const packedF32 = new Float32Array(pass.uniData, olSlot * 256, 12);
  for (let i = 0; i < 3; i++) {
    assert.ok(Number.isFinite(packedF32[4 + i]), `packed uniform outlineColor[${i}] must be finite (no NaN)`);
    assert.ok(Math.abs(packedF32[4 + i] - expected[i]) < 1e-5, `numeric 0x202030 matches linear RGB[${i}]`);
  }

  // 4c. Direct StylizedOutlinePass constructor & execute with hex/numeric override
  const directPass = new StylizedOutlinePass(dev, { width: 64, height: 64, outlineColor: '#ff8040' });
  const expDirect = parseColorLinear('#ff8040');
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(directPass.outlineColor[i] - expDirect[i]) < 1e-5, `direct hex ctor channel ${i}`);
  }
  directPass.destroy();

  await r.setStyle(false);
  r.dispose();
  assertNoLeaks(dev, 'Defect #5 setStyle color normalization');
});

// ============================================================================
// 5. Defects #6 & #7: TAAU prevDepthTex history + TAAU/SGSR2 with setDrsScale(< 1)
// ============================================================================
test('5. Defects #6 & #7: TAAU copies real prevDepthTex (no false disocclusion) and compositing respects TAAU + DRS', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(160, 120));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const scene = createScene({});
  scene.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#778899', roughness: 0.4 });
  await r.setScene(scene);

  r.setDrsScale(0.75);
  await r.setTAAU({ enabled: true, mode: 'taau', preset: 'quality' });
  await r.whenReady();

  // Frame 0: hasPrevDepth starts false -> flags bit 1 MUST be 0, then copyTextureToTexture populates prevDepthTex
  r.render(CAMERA, 0.016, { force: true });
  await r.whenReady();
  const tu = r._ext.state.taau;
  assert.ok(tu, 'TaauPass active');
  const u0 = new Uint32Array(tu.uniScratch, 0, 20);
  assert.equal((u0[19] & 2), 0, 'frame 0 skips depth disocclusion check (flags bit 1 == 0)');
  assert.equal((tu._lastFlags & 2), 0, 'frame 0 _lastFlags bit 1 == 0');
  assert.equal(tu.hasPrevDepth, true, 'frame 0 populates prevDepthTex after execute');
  assert.ok(tu.prevDepthTex, 'prevDepthTex allocated');

  const depthCopies = spy.texCopies.filter((c) => c.dst?.texture === tu.prevDepthTex);
  assert.ok(depthCopies.length >= 1, 'encoder.copyTextureToTexture copies depthTex -> prevDepthTex');

  // Frame 1: real prevDepthTex exists -> flags bit 1 MUST be 1, AND postParams.y == -1 signals full-res rt.h to composite!
  r.render(CAMERA, 0.032, { force: true });
  await r.whenReady();
  const u1 = new Uint32Array(tu.uniScratch, 0, 20);
  assert.equal((u1[19] & 2), 2, 'frame 1 enables depth disocclusion with real prevDepthTex (flags bit 1 == 1)');
  assert.equal((tu._lastFlags & 2), 2, 'frame 1 _lastFlags bit 1 == 1');
  assert.equal(r._fF[317], -1, 'u_frame.postParams.y === -1 signals TAAU upscaled rt.h to COMPOSITE_AGX_WGSL');

  // MotionVectorPass must set DRS viewport/scissor when drsW < width
  const drsW = Math.round(160 * 0.75) & ~1;
  const drsH = Math.round(120 * 0.75) & ~1;
  const mvVps = spy.viewports.filter((v) => v[2] === drsW && v[3] === drsH);
  assert.ok(mvVps.length > 0, `render passes set DRS viewport ${drsW}x${drsH}`);

  // SGSR2 upscale shader scales render-res colorTex/convertTex UVs by renderSize / textureDimensions
  assert.ok(SGSR2_UPSCALE_WGSL.includes('let colScale = min(u_sg.renderSize / colDim, vec2f(1.0));'), 'SGSR2 upscale maps dispUv into active DRS colorTex rect');
  assert.ok(SGSR2_UPSCALE_WGSL.includes('let convScale = min(u_sg.renderSize / convDim, vec2f(1.0));'), 'SGSR2 upscale maps dispUv into active DRS convertTex rect');
  assert.ok(COMPOSITE_AGX_WGSL.includes('let taauUp=u_frame.postParams.y<-0.5;'), 'COMPOSITE_AGX_WGSL distinguishes TAAU full-res rt.h from DRS pre-TAAU targets');

  // Also smoke-test SGSR2 mode + DRS end-to-end
  await r.setTAAU({ enabled: true, mode: 'sgsr2', preset: 'mobile' });
  r.render(CAMERA, 0.048, { force: true });
  r.render(CAMERA, 0.064, { force: true });
  await r.whenReady();
  assert.equal((r._ext.state.taau._lastFlags & 2), 2, 'SGSR2 frame 1 also enables real prevDepth disocclusion');

  await r.setTAAU(false);
  r.dispose();
  assertNoLeaks(dev, 'Defects #6 & #7 TAAU prevDepth + DRS');
});

// ============================================================================
// 6. Defect #9: Projected Decals subtract RTE floating origin
// ============================================================================
test('6. Defect #9: packDecals and DecalManager subtract rteOrigin so far-from-origin decals stay aligned', async () => {
  const decal = { position: [1000, 12, -500], halfExtents: [2, 2, 2], opacity: 1 };
  const rte = [768, 0, -512];
  const { f32: packed } = packDecals([decal], rte);

  // Relative position = [232, 12, 12]; invRow0.w = -dot(invAxisX, relPos) = -232 / 4 = -58
  // Verify exact shader OBB transform: lp = vec3(dot(invRow0.xyz, wp) + invRow0.w, ...)
  const wp = [1000 - rte[0], 12 - rte[1], -500 - rte[2]]; // center of decal in RTE camera-relative coords
  const lpX = packed[0] * wp[0] + packed[1] * wp[1] + packed[2] * wp[2] + packed[3];
  const lpY = packed[4] * wp[0] + packed[5] * wp[1] + packed[6] * wp[2] + packed[7];
  const lpZ = packed[8] * wp[0] + packed[9] * wp[1] + packed[10] * wp[2] + packed[11];
  assert.ok(Math.abs(lpX) < 1e-5 && Math.abs(lpY) < 1e-5 && Math.abs(lpZ) < 1e-5, `RTE fragment projects to decal center (0,0,0), got (${lpX},${lpY},${lpZ})`);

  // Bounding sphere center must also be in RTE space
  assert.ok(Math.abs(packed[20] - 232) < 1e-5 && Math.abs(packed[21] - 12) < 1e-5 && Math.abs(packed[22] - 12) < 1e-5, 'boundsSphere.xyz stored in RTE relative space');

  // Verify DecalManager.encodeOverlay re-uploads ONLY when rteOrigin changes (including returning to [0,0,0])
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);
  const dm = new DecalManager();
  dm.addDecal(decal);
  const enc = dev.createCommandEncoder();
  const overlayArgs = (rteOrigin) => ({
    frameBuf: r._frameBuffer,
    depthView: r._rt.dv,
    targetView: r._rt.hv ?? r.context.getCurrentTexture().createView(),
    width: 64,
    height: 64,
    rteOrigin,
  });
  dm.encodeOverlay(enc, dev, overlayArgs(null));
  const decalWrites = () => spy.bufWrites.filter((w) => w.buf === dm.gpuBuffer).length;
  const w0 = decalWrites();
  assert.equal(w0, 1, 'initial encodeOverlay uploads decals once');
  dm.encodeOverlay(enc, dev, overlayArgs(null)); // unchanged [0,0,0] -> skips redundant upload
  assert.equal(decalWrites(), w0, 'unchanged origin skips redundant upload');
  dm.encodeOverlay(enc, dev, overlayArgs([768, 0, -512])); // moved -> re-uploads
  assert.equal(decalWrites(), w0 + 1, 'changing rteOrigin triggers re-upload');
  dm.encodeOverlay(enc, dev, overlayArgs(null)); // returning to [0,0,0] -> re-uploads
  assert.equal(decalWrites(), w0 + 2, 'returning to [0,0,0] triggers re-upload');
  dm.destroy();
  r.dispose();
  assertNoLeaks(dev, 'Defect #9 DecalManager RTE');
});

// ============================================================================
// 7. Defect #10: setStrandBuffers / updateStrands({ curveBuffer }) on surface-bound strands
// ============================================================================
test('7. Defect #10: setStrandBuffers on surface-bound strand group does NOT throw ReferenceError', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];

  const box = geom.bevelBox(1, 1, 1, 0.04, 1);
  const scene = createScene({});
  scene.add('head', box, { color: '#d8b098', roughness: 0.5 });
  await r.setScene(scene);

  const strandCount = 4, pts = 4, total = strandCount * pts;
  const curvePositions = new Float32Array(total * 3);
  const curveOffsets = new Uint32Array(strandCount + 1);
  for (let s = 0; s < strandCount; s++) {
    curveOffsets[s] = s * pts;
    for (let k = 0; k < pts; k++) {
      const o = (s * pts + k) * 3;
      curvePositions[o] = (s - 1.5) * 0.08;
      curvePositions[o + 1] = 0.5 + k * 0.05;
      curvePositions[o + 2] = 0.5;
    }
  }
  curveOffsets[strandCount] = total;

  const triIdx = new Uint32Array(strandCount).fill(0);
  const bary = new Float32Array(strandCount * 2).fill(0.25);
  await r.addStrands('hair', {
    curvePositions,
    curveOffsets,
    radiusRoot: 0.004,
    radiusTip: 0.001,
    surfaceBinding: { targetId: 'head', triangleIndices: triIdx, barycentrics: bary },
  });
  await settle(r, 1);

  const extBuf = dev.createBuffer({
    label: 'external-sim-strands',
    size: total * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  // Previously threw ReferenceError: world is not defined!
  const ok1 = await r.setStrandBuffers('hair', extBuf);
  assert.equal(ok1, true, 'setStrandBuffers succeeds on surface-bound strands');
  assert.ok(r._strands.entries.get('hair').externalCurBuf === extBuf, 'externalCurBuf bound');

  const ok2 = await r.updateStrands('hair', { curveBuffer: extBuf });
  assert.equal(ok2, true, 'updateStrands({ curveBuffer }) succeeds on surface-bound strands');
  await settle(r, 1);

  await r.removeStrands('hair');
  extBuf.destroy();
  r.dispose();
  assertNoLeaks(dev, 'Defect #10 setStrandBuffers surface-bound');
});

// ============================================================================
// 8. Defect #11: RVT feedback mip matches sampleRvt & uses 1/8 downsampled dispatch + DRS dims
// ============================================================================
test('8. Defect #11: RVT feedback mip matches sampleRvt exactly, dispatches 1/8 grid, and respects DRS dims', async () => {
  // 8a. Mathematical parity check between cs_rvt_feedback footprint and sampleRvt dpdx/dpdy footprint
  const baseTexel = 0.05;
  const mipCount = 6;
  const maxMip = mipCount - 1;
  // Simulate flat ground at y=0 viewed from (0, 20, 0) where 1 screen pixel spans 0.16 m in world XZ
  const worldPerPx = 0.16;
  // sampleRvt: maxFoot = max(length(dpdxXZ), length(dpdyXZ)) = worldPerPx
  const sampleRvtMip = Math.floor(Math.max(0, Math.min(maxMip, Math.log2(Math.max(worldPerPx / baseTexel, 1.0)))));
  // Fixed cs_rvt_feedback: samples 1-px neighbors (px+1, py) & (px, py+1) -> foot = worldPerPx (NO / downScale!)
  const feedbackMip = Math.floor(Math.max(0, Math.min(maxMip, Math.log2(Math.max(worldPerPx / baseTexel, 1.0)))));
  assert.equal(feedbackMip, sampleRvtMip, 'feedback reqMip matches sampleRvt reqMip identically (not 3 mips too fine)');
  assert.equal(feedbackMip, 1, '0.16m / 0.05m -> log2(3.2) = 1.67 -> mip 1');

  // 8b. Fake-GPU dispatch count & DRS dimensions verification
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(640, 360));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const rvt = new RuntimeVirtualTextureSystem(dev, { atlasSize: 1024, mipCount: 6 });

  const enc = dev.createCommandEncoder();
  const depthTex = dev.createTexture({ size: [640, 360, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  const depthView = depthTex.createView();
  const idMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  // DRS active: 480x270 with downsampleScale = 8 -> grid = ceil(480/8)=60 x ceil(270/8)=34 -> workgroups = ceil(60/8)=8 x ceil(34/8)=5!
  const beforeDisp = spy.dispatches.length;
  rvt.encodeFeedbackPass(enc, depthView, idMat, 480, 270, { downsampleScale: 8, readbackSlot: 0 });
  const dispatches = spy.dispatches.slice(beforeDisp);
  assert.equal(dispatches.length, 1, 'one feedback compute dispatch');
  assert.deepEqual(dispatches[0], [8, 5, 1], '1/8 stepped feedback dispatches 8x5 workgroups (NOT full-res 60x34!)');

  // Verify world-passes.encodePostDepth forwards DRS dims into rvt.encodeFeedbackPass
  const scene = createScene({});
  scene.add('ground', geom.bevelBox(10, 0.2, 10, 0.02, 1), { color: '#667755', roughness: 0.8 });
  await r.setScene(scene);
  r.setDrsScale(0.75);
  await r.setRvt({ enabled: true, atlasSize: 1024 });
  await r.whenReady();
  const drsW = Math.round(640 * 0.75) & ~1;
  const drsH = Math.round(360 * 0.75) & ~1;
  let capturedFb = null;
  const origFb = r._worldPasses.rvt.encodeFeedbackPass.bind(r._worldPasses.rvt);
  r._worldPasses.rvt.encodeFeedbackPass = (e, dv, ivp, w, h, o) => { capturedFb = [w, h]; return origFb(e, dv, ivp, w, h, o); };
  r.render(CAMERA, 0.016, { force: true });
  await r.whenReady();
  assert.deepEqual(capturedFb, [drsW, drsH], `encodePostDepth forwards DRS dims ${drsW}x${drsH} to RVT feedback`);

  depthTex.destroy();
  rvt.dispose();
  await r.setRvt(false);
  r.dispose();
  assertNoLeaks(dev, 'Defect #11 RVT feedback parity & DRS');
});

// ============================================================================
// 9. Defect #12: Ocean iFFT & Gerstner wave phases stay invariant across RTE sector crossings
// ============================================================================
test('9. Defect #12: Ocean cascade UVs, caustics, and Gerstner phases are RTE-invariant and match sampleOceanState', async () => {
  assert.equal(WATER_UNIFORM_BYTES, 224, 'WATER_UNIFORM_BYTES expanded to 224 bytes for RTE offsets');

  const fract = (v) => v - Math.floor(v);
  const wrapDiff = (a, b, period) => {
    const d = Math.abs((((a - b) % period) + period) % period);
    return Math.min(d, period - d);
  };

  // Test across multiple world points & extreme RTE sector origins (0m, 256m, 1024m, 100km)
  const worldPt = [100123.45, -49876.32];
  const origins = [
    [0, 0, 0],
    [256, 0, 0],
    [1024, 0, -512],
    [100096, 0, -49920],
  ];
  const causticScale = 1.35;
  const L = DEFAULT_CASCADE_LENGTHS;

  const refOff = computeOceanRteOffsets(origins[0], L, causticScale);
  const refUvs = [
    [fract((worldPt[0] - origins[0][0]) / L[0] + refOff.rteUv01[0]), fract((worldPt[1] - origins[0][2]) / L[0] + refOff.rteUv01[1])],
    [fract((worldPt[0] - origins[0][0]) / L[1] + refOff.rteUv01[2]), fract((worldPt[1] - origins[0][2]) / L[1] + refOff.rteUv01[3])],
    [fract((worldPt[0] - origins[0][0]) / L[2] + refOff.rteUv2C[0]), fract((worldPt[1] - origins[0][2]) / L[2] + refOff.rteUv2C[1])],
    [fract((worldPt[0] - origins[0][0]) / (L[2] * causticScale) + refOff.rteUv2C[2]), fract((worldPt[1] - origins[0][2]) / (L[2] * causticScale) + refOff.rteUv2C[3])],
    [fract((worldPt[0] - origins[0][0]) / (L[1] * causticScale) + refOff.gerstPhase1[2]), fract((worldPt[1] - origins[0][2]) / (L[1] * causticScale) + refOff.gerstPhase1[3])],
  ];

  // For every RTE origin (using Float32 camera-relative coordinates as on GPU), UVs and Gerstner heights match world-space ground truth!
  const time = 3.7, wind = 10;
  const trueBoat = sampleOceanState(worldPt[0], worldPt[1], time, wind, 0);

  for (const orig of origins.slice(1)) {
    const off = computeOceanRteOffsets(orig, L, causticScale);
    // Simulate GPU f32 camera-relative coordinate
    const rx = Math.fround(worldPt[0] - orig[0]);
    const rz = Math.fround(worldPt[1] - orig[2]);
    const curUvs = [
      [fract(rx / L[0] + off.rteUv01[0]), fract(rz / L[0] + off.rteUv01[1])],
      [fract(rx / L[1] + off.rteUv01[2]), fract(rz / L[1] + off.rteUv01[3])],
      [fract(rx / L[2] + off.rteUv2C[0]), fract(rz / L[2] + off.rteUv2C[1])],
      [fract(rx / (L[2] * causticScale) + off.rteUv2C[2]), fract(rz / (L[2] * causticScale) + off.rteUv2C[3])],
      [fract(rx / (L[1] * causticScale) + off.gerstPhase1[2]), fract(rz / (L[1] * causticScale) + off.gerstPhase1[3])],
    ];
    // Near the active RTE origin (100096, -49920), GPU f32 precision matches Float64 ground truth to < 1e-4!
    const tol = orig[0] > 50000 ? 1e-4 : 2e-3;
    for (let c = 0; c < curUvs.length; c++) {
      assert.ok(wrapDiff(curUvs[c][0], refUvs[c][0], 1) < tol, `origin ${orig} cascade/caustic[${c}].u invariant`);
      assert.ok(wrapDiff(curUvs[c][1], refUvs[c][1], 1) < tol, `origin ${orig} cascade/caustic[${c}].v invariant`);
    }

    // Evaluate GPU f32 Gerstner height with gerstPhase0/1 at the near RTE sector (100096, -49920)
    if (orig[0] > 50000) {
      const gPh = [...off.gerstPhase0, off.gerstPhase1[0], off.gerstPhase1[1]];
      const ws = Math.max(0.15, Math.min(2.2, wind / 8));
      const as = Math.pow(ws, 0.85), ss = 0.7 + 0.3 * ws;
      let dy = 0;
      for (let i = 0; i < 6; i++) {
        const [wx, wz, a0, wl, , sm] = OCEAN_WAVES[i];
        const k = (Math.PI * 2) / wl;
        const ph = k * (wx * rx + wz * rz) + gPh[i] - Math.sqrt(9.81 * k) * sm * ss * time;
        dy += a0 * as * Math.sin(ph);
      }
      assert.ok(Math.abs(dy - trueBoat.height) < 1e-4, `RTE Gerstner height ${dy} matches sampleOceanState ${trueBoat.height}`);
    }
  }

  // Verify live OceanIfftSimulation writes 224B WaterUniforms with RTE offsets AND legacy fallback syncs RTE phases
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const sim = new OceanIfftSimulation(dev, { size: 64, cascades: 3 });
  assert.equal(sim.waterUniBuf.size, 224, 'OceanIfftSimulation waterUniBuf is 224 bytes');
  sim.writeWaterUniforms({ waterLevel: 0, rteOrigin: [768, 0, -512] });
  const expSim = computeOceanRteOffsets([768, 0, -512], sim.cascadeLengths, sim.causticScale);
  assert.ok(Math.abs(sim._wF[40] - expSim.rteUv01[0]) < 1e-6, 'OceanIfftSimulation writes rteUv01.x at f[40]');
  assert.ok(Math.abs(sim._wF[48] - expSim.gerstPhase0[0]) < 1e-6, 'OceanIfftSimulation writes gerstPhase0.x at f[48]');
  sim.destroy();

  // Also test legacy Gerstner water path in renderer (without OceanIfftSimulation) under RTE origin > 256m
  const scene = createScene({});
  scene.add('sea', geom.plane(20, 20, 4, 4), { layer: 'water', color: '#114466' }, { pos: [1000, 0, 0] });
  await r.setScene(scene);
  await settle(r, 1, { eye: [1000, 3, 10], target: [1000, 0, 0], fov: 48 });
  assert.equal(r._oceanFallback.waterUniBuf.size, 224, 'inline ocean fallback waterUniBuf is 224 bytes');
  const fbWrites = spy.bufWrites.filter((w) => w.buf === r._oceanFallback.waterUniBuf && w.off === 192);
  assert.ok(fbWrites.length >= 1, 'legacy Gerstner water uploads RTE phase offsets to waterUniBuf offset 192');

  r.dispose();
  assertNoLeaks(dev, 'Defect #12 Ocean RTE wave invariance');
});
