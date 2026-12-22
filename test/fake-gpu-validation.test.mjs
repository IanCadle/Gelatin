// Strict WebGPU 1.0 validation contract tests for test/helpers/fake-gpu.mjs (Stage 0 Item 0.2):
//   1. Pipeline layout per-stage resource limits (16 sampled textures, 8 storage buffers, 12 uniform buffers).
//   2. Render pipeline compatibility with active render pass attachments (depthStencil.format, color target formats, multisample.count).
//   3. Canvas context configure({ format }) tracking + swapchain pass format validation.
//   4. Stencil depth texture (depth24plus-stencil8 / depth32float-stencil8) stencilLoadOp/stencilStoreOp requirements.
//   5. Missing or wrong bind group at draw / dispatch time.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, log, makeDevice } from './helpers/fake-gpu.mjs';

const V = GPUShaderStage.VERTEX;
const F = GPUShaderStage.FRAGMENT;
const C = GPUShaderStage.COMPUTE;
const VF = V | F;

test.beforeEach(() => {
  log.errors.length = 0;
  log.draws.length = 0;
  log.calls.length = 0;
});

function makeShader(device, code = '@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0.0); } @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }') {
  return device.createShaderModule({ code });
}

function makeRenderPipe(device, { targets = [{ format: 'rgba16float' }], depthStencil, multisample, layout } = {}) {
  const mod = makeShader(device);
  const pl = layout ?? device.createPipelineLayout({ bindGroupLayouts: [] });
  return device.createRenderPipeline({
    layout: pl,
    vertex: { module: mod, entryPoint: 'vs' },
    ...(targets !== null ? { fragment: { module: mod, entryPoint: 'fs', targets } } : {}),
    ...(depthStencil ? { depthStencil } : {}),
    ...(multisample ? { multisample } : {}),
  });
}

function makeTex(device, format, { sampleCount = 1, usage = GPUTextureUsage.RENDER_ATTACHMENT } = {}) {
  return device.createTexture({ size: [16, 16], format, sampleCount, usage });
}

function makeEntries(count, visibility, resource, startBinding = 0) {
  return Array.from({ length: count }, (_, i) => ({ binding: startBinding + i, visibility, ...resource }));
}

// ============================================================================
// 1. Pipeline layout per-stage resource limits (WebGPU 1.0 baseline)
// ============================================================================
test('Rule 1: pipeline layout enforces 16 sampled textures per shader stage respecting visibility flags', () => {
  const device = makeDevice();
  const tex2d = { texture: { sampleType: 'float', viewDimension: '2d' } };
  const storTex = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };

  // Valid: 12 + 4 = 16 sampled textures in FRAGMENT across two bind group layouts
  const bgl12F = device.createBindGroupLayout({ entries: makeEntries(12, F, tex2d) });
  const bgl4F = device.createBindGroupLayout({ entries: makeEntries(4, F, tex2d) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl12F, bgl4F] });
  assert.deepEqual(log.errors, [], '16 sampled textures in FRAGMENT should pass');

  // Valid: 16 in VERTEX + 16 in FRAGMENT (separate stages) + storageTexture does not count as sampled
  const bgl16V = device.createBindGroupLayout({ entries: makeEntries(16, V, tex2d) });
  const bgl16F = device.createBindGroupLayout({ entries: [...makeEntries(16, F, tex2d), { binding: 16, visibility: F, ...storTex }] });
  device.createPipelineLayout({ bindGroupLayouts: [bgl16V, bgl16F] });
  assert.deepEqual(log.errors, [], '16 sampled textures per distinct stage + storageTexture should pass');

  // Bad: 12 + 5 = 17 sampled textures in FRAGMENT
  const bgl5F = device.createBindGroupLayout({ entries: makeEntries(5, F, tex2d) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl12F, bgl5F] });
  assert.ok(log.errors.some((e) => /fragment/i.test(e) && /sampled texture/i.test(e) && /17/.test(e)), `expected FRAGMENT sampled texture error, got: ${JSON.stringify(log.errors)}`);

  // Bad: 17 sampled textures in VERTEX via combined VERTEX|FRAGMENT + VERTEX
  log.errors.length = 0;
  const bgl10VF = device.createBindGroupLayout({ entries: makeEntries(10, VF, tex2d) });
  const bgl7V = device.createBindGroupLayout({ entries: makeEntries(7, V, tex2d) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl10VF, bgl7V] });
  assert.ok(log.errors.some((e) => /vertex/i.test(e) && /sampled texture/i.test(e) && /17/.test(e)), `expected VERTEX sampled texture error, got: ${JSON.stringify(log.errors)}`);
  assert.ok(!log.errors.some((e) => /fragment/i.test(e)), `FRAGMENT only had 10 textures and should not fail: ${JSON.stringify(log.errors)}`);

  // Bad: 17 sampled textures in COMPUTE
  log.errors.length = 0;
  const bgl17C = device.createBindGroupLayout({ entries: makeEntries(17, C, tex2d) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl17C] });
  assert.ok(log.errors.some((e) => /compute/i.test(e) && /sampled texture/i.test(e) && /17/.test(e)), `expected COMPUTE sampled texture error, got: ${JSON.stringify(log.errors)}`);

  // Valid with explicit raised device limit
  log.errors.length = 0;
  const wideDev = makeDevice({ limits: { maxSampledTexturesPerShaderStage: 32 } });
  const wb0 = wideDev.createBindGroupLayout({ entries: makeEntries(12, F, tex2d) });
  const wb1 = wideDev.createBindGroupLayout({ entries: makeEntries(6, F, tex2d) });
  wideDev.createPipelineLayout({ bindGroupLayouts: [wb0, wb1] });
  assert.deepEqual(log.errors, [], '18 sampled textures should pass when device limit is raised to 32');
});

test('Rule 1: pipeline layout enforces 8 storage buffers and 12 uniform buffers per shader stage', () => {
  const device = makeDevice();
  const bRo = { buffer: { type: 'read-only-storage' } };
  const bRw = { buffer: { type: 'storage' } };
  const bUni = { buffer: { type: 'uniform' } };
  const bDefUni = { buffer: {} }; // WebGPU 1.0 default buffer binding type is 'uniform'

  // Valid: 5 read-only-storage + 3 storage = 8 in FRAGMENT, plus 8 in VERTEX and 8 in COMPUTE
  const bgl5RoF = device.createBindGroupLayout({ entries: makeEntries(5, F, bRo) });
  const bgl3RwF = device.createBindGroupLayout({ entries: makeEntries(3, F, bRw) });
  const bgl8V = device.createBindGroupLayout({ entries: makeEntries(8, V, bRo) });
  const bgl8C = device.createBindGroupLayout({ entries: makeEntries(8, C, bRw) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl5RoF, bgl3RwF, bgl8V, bgl8C] });
  assert.deepEqual(log.errors, [], '8 storage buffers per stage (mixing storage + read-only-storage) should pass');

  // Bad: 6 read-only-storage + 3 storage = 9 in FRAGMENT
  const bgl6RoF = device.createBindGroupLayout({ entries: makeEntries(6, F, bRo) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl6RoF, bgl3RwF] });
  assert.ok(log.errors.some((e) => /fragment/i.test(e) && /storage buffer/i.test(e) && /9/.test(e)), `expected FRAGMENT storage buffer error, got: ${JSON.stringify(log.errors)}`);

  // Bad: 9 storage buffers in COMPUTE
  log.errors.length = 0;
  const bgl9C = device.createBindGroupLayout({ entries: makeEntries(9, C, bRw) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl9C] });
  assert.ok(log.errors.some((e) => /compute/i.test(e) && /storage buffer/i.test(e) && /9/.test(e)), `expected COMPUTE storage buffer error, got: ${JSON.stringify(log.errors)}`);

  // Valid: 12 uniform buffers in FRAGMENT (including omitted buffer.type defaulting to 'uniform') + 12 in VERTEX
  log.errors.length = 0;
  const bgl10UniF = device.createBindGroupLayout({ entries: makeEntries(10, F, bUni) });
  const bgl2DefF = device.createBindGroupLayout({ entries: makeEntries(2, F, bDefUni) });
  const bgl12UniV = device.createBindGroupLayout({ entries: makeEntries(12, V, bUni) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl10UniF, bgl2DefF, bgl12UniV] });
  assert.deepEqual(log.errors, [], '12 uniform buffers per stage should pass');

  // Bad: 13 uniform buffers in FRAGMENT (10 explicit + 3 default)
  const bgl3DefF = device.createBindGroupLayout({ entries: makeEntries(3, F, bDefUni) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl10UniF, bgl3DefF] });
  assert.ok(log.errors.some((e) => /fragment/i.test(e) && /uniform buffer/i.test(e) && /13/.test(e)), `expected FRAGMENT uniform buffer error, got: ${JSON.stringify(log.errors)}`);

  // Bad: 13 uniform buffers in VERTEX via VERTEX|FRAGMENT
  log.errors.length = 0;
  const bgl13VF = device.createBindGroupLayout({ entries: makeEntries(13, VF, bUni) });
  device.createPipelineLayout({ bindGroupLayouts: [bgl13VF] });
  assert.ok(log.errors.some((e) => /vertex/i.test(e) && /uniform buffer/i.test(e)), `expected VERTEX uniform error, got: ${JSON.stringify(log.errors)}`);
  assert.ok(log.errors.some((e) => /fragment/i.test(e) && /uniform buffer/i.test(e)), `expected FRAGMENT uniform error, got: ${JSON.stringify(log.errors)}`);
});

// ============================================================================
// 2. Render pipeline vs active render pass attachment compatibility
// ============================================================================
test('Rule 2: render pass rejects pipeline depthStencil.format mismatches (including presence/absence)', () => {
  const device = makeDevice();
  const colorTex = makeTex(device, 'rgba16float');
  const depth32 = makeTex(device, 'depth32float');
  const depthSt = makeTex(device, 'depth24plus-stencil8');

  const pipeDepth32 = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }], depthStencil: { format: 'depth32float' } });
  const pipeNoDepth = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }] });

  // Valid: matching depth32float
  const encOk = device.createCommandEncoder();
  const pOk = encOk.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depth32.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pOk.setPipeline(pipeDepth32);
  pOk.draw(3);
  pOk.end();
  assert.deepEqual(log.errors, [], 'matching depth32float should pass');

  // Bad: pass has depth24plus-stencil8, pipeline expects depth32float
  const encMismatch = device.createCommandEncoder();
  const pMismatch = encMismatch.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depthSt.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store', stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'store' },
  });
  pMismatch.setPipeline(pipeDepth32);
  pMismatch.draw(3);
  pMismatch.end();
  assert.ok(log.errors.some((e) => /depth/i.test(e) && /depth32float/.test(e) && /depth24plus-stencil8/.test(e)), `expected depth format mismatch error, got: ${JSON.stringify(log.errors)}`);

  // Bad: pass has depth32float, pipeline has no depthStencil
  log.errors.length = 0;
  const encMissingPipeDepth = device.createCommandEncoder();
  const pMissingPipeDepth = encMissingPipeDepth.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depth32.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pMissingPipeDepth.setPipeline(pipeNoDepth);
  pMissingPipeDepth.draw(3);
  pMissingPipeDepth.end();
  assert.ok(log.errors.some((e) => /depth/i.test(e)), `expected missing pipeline depthStencil error, got: ${JSON.stringify(log.errors)}`);

  // Bad: pass has no depthStencilAttachment, pipeline expects depth32float
  log.errors.length = 0;
  const encMissingPassDepth = device.createCommandEncoder();
  const pMissingPassDepth = encMissingPassDepth.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  pMissingPassDepth.setPipeline(pipeDepth32);
  pMissingPassDepth.draw(3);
  pMissingPassDepth.end();
  assert.ok(log.errors.some((e) => /depth/i.test(e)), `expected missing pass depthStencilAttachment error, got: ${JSON.stringify(log.errors)}`);
});

test('Rule 2: render pass rejects pipeline color attachment format and count mismatches', () => {
  const device = makeDevice();
  const hdrTex = makeTex(device, 'rgba16float');
  const sdrTex = makeTex(device, 'bgra8unorm');
  const r8Tex = makeTex(device, 'r8unorm');
  const depth32 = makeTex(device, 'depth32float');

  const pipeHdr = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }] });
  const pipeMrt = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }, { format: 'r8unorm' }] });
  const pipeDepthOnly = makeRenderPipe(device, { targets: null, depthStencil: { format: 'depth32float' } });

  // Valid: MRT match and trailing null ignored per WebGPU 1.0
  const encOk = device.createCommandEncoder();
  const pMrt = encOk.beginRenderPass({
    colorAttachments: [
      { view: hdrTex.createView(), loadOp: 'clear', storeOp: 'store' },
      { view: r8Tex.createView(), loadOp: 'clear', storeOp: 'store' },
    ],
  });
  pMrt.setPipeline(pipeMrt);
  pMrt.draw(3);
  pMrt.end();

  const pTrailNull = encOk.beginRenderPass({
    colorAttachments: [{ view: hdrTex.createView(), loadOp: 'clear', storeOp: 'store' }, null],
  });
  pTrailNull.setPipeline(pipeHdr);
  pTrailNull.draw(3);
  pTrailNull.end();

  const pDepthOnly = encOk.beginRenderPass({
    colorAttachments: [],
    depthStencilAttachment: { view: depth32.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pDepthOnly.setPipeline(pipeDepthOnly);
  pDepthOnly.draw(3);
  pDepthOnly.end();
  assert.deepEqual(log.errors, [], 'matching MRT, trailing null, and depth-only passes should pass');

  // Bad: single color format mismatch (bgra8unorm pass vs rgba16float pipeline)
  const encFmt = device.createCommandEncoder();
  const pFmt = encFmt.beginRenderPass({
    colorAttachments: [{ view: sdrTex.createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  pFmt.setPipeline(pipeHdr);
  pFmt.draw(3);
  pFmt.end();
  assert.ok(log.errors.some((e) => /color/i.test(e) && /rgba16float/.test(e) && /bgra8unorm/.test(e)), `expected color format mismatch error, got: ${JSON.stringify(log.errors)}`);

  // Bad: pass has 1 attachment, pipeline expects 2 targets
  log.errors.length = 0;
  const encCount = device.createCommandEncoder();
  const pCount = encCount.beginRenderPass({
    colorAttachments: [{ view: hdrTex.createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  pCount.setPipeline(pipeMrt);
  pCount.draw(3);
  pCount.end();
  assert.ok(log.errors.some((e) => /color/i.test(e) && /r8unorm/.test(e)), `expected missing second color attachment error, got: ${JSON.stringify(log.errors)}`);

  // Bad: depth-only pass with color-writing pipeline
  log.errors.length = 0;
  const encNoColor = device.createCommandEncoder();
  const pNoColor = encNoColor.beginRenderPass({
    colorAttachments: [],
    depthStencilAttachment: { view: depth32.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  const pipeHdrDepth = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }], depthStencil: { format: 'depth32float' } });
  pNoColor.setPipeline(pipeHdrDepth);
  pNoColor.draw(3);
  pNoColor.end();
  assert.ok(log.errors.some((e) => /color/i.test(e)), `expected depth-only pass vs color pipeline error, got: ${JSON.stringify(log.errors)}`);
});

test('Rule 2: render pass rejects pipeline multisample.count mismatches and mismatched pass attachment sample counts', () => {
  const device = makeDevice();
  const color1x = makeTex(device, 'rgba16float', { sampleCount: 1 });
  const color4x = makeTex(device, 'rgba16float', { sampleCount: 4 });
  const depth1x = makeTex(device, 'depth32float', { sampleCount: 1 });
  const depth4x = makeTex(device, 'depth32float', { sampleCount: 4 });

  const pipe1x = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }] });
  const pipe4x = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }], depthStencil: { format: 'depth32float' }, multisample: { count: 4 } });
  const pipe4xNoDepth = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }], multisample: { count: 4 } });

  // Valid: 4x MSAA color + 4x depth resolving to 1x with 4x pipeline
  const encOk = device.createCommandEncoder();
  const pOk = encOk.beginRenderPass({
    colorAttachments: [{ view: color4x.createView(), resolveTarget: color1x.createView(), loadOp: 'clear', storeOp: 'discard' }],
    depthStencilAttachment: { view: depth4x.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pOk.setPipeline(pipe4x);
  pOk.draw(3);
  pOk.end();
  assert.deepEqual(log.errors, [], '4x MSAA pass with 4x pipeline should pass');

  // Bad: 4x pass with 1x pipeline
  const enc4vs1 = device.createCommandEncoder();
  const p4vs1 = enc4vs1.beginRenderPass({
    colorAttachments: [{ view: color4x.createView(), resolveTarget: color1x.createView(), loadOp: 'clear', storeOp: 'discard' }],
  });
  p4vs1.setPipeline(pipe1x);
  p4vs1.draw(3);
  p4vs1.end();
  assert.ok(log.errors.some((e) => /sample/i.test(e) && /4/.test(e) && /1/.test(e)), `expected sample count mismatch (4 vs 1), got: ${JSON.stringify(log.errors)}`);

  // Bad: 1x pass with 4x pipeline
  log.errors.length = 0;
  const enc1vs4 = device.createCommandEncoder();
  const p1vs4 = enc1vs4.beginRenderPass({
    colorAttachments: [{ view: color1x.createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  p1vs4.setPipeline(pipe4xNoDepth);
  p1vs4.draw(3);
  p1vs4.end();
  assert.ok(log.errors.some((e) => /sample/i.test(e) && /4/.test(e) && /1/.test(e)), `expected sample count mismatch (1 vs 4), got: ${JSON.stringify(log.errors)}`);

  // Bad: 4x color attachment paired with 1x depth attachment in same pass
  log.errors.length = 0;
  const encMixed = device.createCommandEncoder();
  const pMixed = encMixed.beginRenderPass({
    colorAttachments: [{ view: color4x.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depth1x.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pMixed.end();
  assert.ok(log.errors.some((e) => /sample/i.test(e)), `expected mixed attachment sample count error, got: ${JSON.stringify(log.errors)}`);
});

// ============================================================================
// 3. Canvas context configure({ format }) & swapchain render pass format check
// ============================================================================
test('Rule 3: fake canvas remembers configure({ format }) and rejects mismatched canvas render passes', () => {
  const device = makeDevice();
  const c = canvas(160, 90);
  const ctx = c.getContext('webgpu');
  assert.equal(c.getContext('webgpu'), ctx, 'canvas.getContext("webgpu") should return the same context instance');

  ctx.configure({ device, format: 'rgba16float' });
  const swapTex = ctx.getCurrentTexture();
  assert.equal(swapTex.format, 'rgba16float', 'getCurrentTexture() must reflect configured format');

  const pipeHdr = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }] });
  const pipeSdr = makeRenderPipe(device, { targets: [{ format: 'bgra8unorm' }] });

  // Valid: render to rgba16float canvas with rgba16float pipeline
  const encOk = device.createCommandEncoder();
  const pOk = encOk.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  pOk.setPipeline(pipeHdr);
  pOk.draw(3);
  pOk.end();
  assert.deepEqual(log.errors, [], 'matching configured canvas format should pass');

  // Bad: render to rgba16float canvas with bgra8unorm pipeline
  const encBad = device.createCommandEncoder();
  const pBad = encBad.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  pBad.setPipeline(pipeSdr);
  pBad.draw(3);
  pBad.end();
  assert.ok(log.errors.some((e) => /bgra8unorm/.test(e) && /rgba16float/.test(e)), `expected canvas format mismatch error, got: ${JSON.stringify(log.errors)}`);

  // Bad: MSAA bgra8unorm color attachment resolving to rgba16float swapchain
  log.errors.length = 0;
  const msaaSdr = makeTex(device, 'bgra8unorm', { sampleCount: 4 });
  const pipeMsaaSdr = makeRenderPipe(device, { targets: [{ format: 'bgra8unorm' }], multisample: { count: 4 } });
  const encResolve = device.createCommandEncoder();
  const pResolve = encResolve.beginRenderPass({
    colorAttachments: [{ view: msaaSdr.createView(), resolveTarget: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'discard' }],
  });
  pResolve.setPipeline(pipeMsaaSdr);
  pResolve.draw(3);
  pResolve.end();
  assert.ok(log.errors.some((e) => /resolveTarget/i.test(e) && /rgba16float/.test(e) && /bgra8unorm/.test(e)), `expected MSAA resolveTarget format mismatch error, got: ${JSON.stringify(log.errors)}`);

  // Bad: stale swapchain texture captured before reconfigure used after configure() changes format
  log.errors.length = 0;
  const staleTex = ctx.getCurrentTexture(); // rgba16float
  ctx.configure({ device, format: 'bgra8unorm' });
  assert.equal(ctx.getCurrentTexture().format, 'bgra8unorm');
  const encStale = device.createCommandEncoder();
  const pStale = encStale.beginRenderPass({
    colorAttachments: [{ view: staleTex.createView(), loadOp: 'clear', storeOp: 'store' }],
  });
  pStale.setPipeline(pipeHdr);
  pStale.draw(3);
  pStale.end();
  assert.ok(log.errors.some((e) => /canvas/i.test(e) && /rgba16float/.test(e) && /bgra8unorm/.test(e)), `expected stale canvas texture format mismatch error, got: ${JSON.stringify(log.errors)}`);
});

// ============================================================================
// 4. Stencil depth texture requires stencilLoadOp & stencilStoreOp (unless stencilReadOnly)
// ============================================================================
test('Rule 4: depth24plus-stencil8 pass requires stencilLoadOp & stencilStoreOp unless stencilReadOnly is true', () => {
  const device = makeDevice();
  const colorTex = makeTex(device, 'rgba16float');
  const dsTex = makeTex(device, 'depth24plus-stencil8');
  const ds32Tex = makeTex(device, 'depth32float-stencil8');
  const depthOnlyTex = makeTex(device, 'depth32float');

  // Valid: both stencilLoadOp and stencilStoreOp present
  const encOk = device.createCommandEncoder();
  encOk.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: dsTex.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store', stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'store' },
  }).end();

  // Valid: stencilReadOnly: true without stencilLoadOp / stencilStoreOp
  encOk.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: { view: dsTex.createView(), depthReadOnly: true, stencilReadOnly: true },
  }).end();

  // Valid: non-stencil depth32float without stencil ops
  encOk.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depthOnlyTex.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  }).end();
  assert.deepEqual(log.errors, [], 'valid stencil ops, stencilReadOnly, and depth32float passes should pass');

  // Bad: depth24plus-stencil8 missing both stencilLoadOp and stencilStoreOp
  const encMissingBoth = device.createCommandEncoder();
  encMissingBoth.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: { view: dsTex.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
  }).end();
  assert.ok(log.errors.some((e) => /stencil/i.test(e) && /depth24plus-stencil8/.test(e)), `expected missing stencilLoadOp/stencilStoreOp error, got: ${JSON.stringify(log.errors)}`);

  // Bad: depth24plus-stencil8 missing stencilStoreOp
  log.errors.length = 0;
  const encMissingStore = device.createCommandEncoder();
  encMissingStore.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: { view: dsTex.createView(), depthLoadOp: 'load', depthStoreOp: 'store', stencilLoadOp: 'load' },
  }).end();
  assert.ok(log.errors.some((e) => /stencilStoreOp/i.test(e)), `expected missing stencilStoreOp error, got: ${JSON.stringify(log.errors)}`);

  // Bad: depth24plus-stencil8 missing stencilLoadOp
  log.errors.length = 0;
  const encMissingLoad = device.createCommandEncoder();
  encMissingLoad.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: { view: dsTex.createView(), depthLoadOp: 'load', depthStoreOp: 'store', stencilStoreOp: 'discard' },
  }).end();
  assert.ok(log.errors.some((e) => /stencilLoadOp/i.test(e)), `expected missing stencilLoadOp error, got: ${JSON.stringify(log.errors)}`);

  // Bad: depth32float-stencil8 missing stencil ops
  log.errors.length = 0;
  const enc32 = device.createCommandEncoder();
  enc32.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: ds32Tex.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  }).end();
  assert.ok(log.errors.some((e) => /stencil/i.test(e) && /depth32float-stencil8/.test(e)), `expected depth32float-stencil8 stencil error, got: ${JSON.stringify(log.errors)}`);

  // Bad: stencilReadOnly: true combined with stencilLoadOp/stencilStoreOp
  log.errors.length = 0;
  const encReadOnlyConflict = device.createCommandEncoder();
  encReadOnlyConflict.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'load', storeOp: 'store' }],
    depthStencilAttachment: { view: dsTex.createView(), depthReadOnly: true, stencilReadOnly: true, stencilLoadOp: 'load', stencilStoreOp: 'store' },
  }).end();
  assert.ok(log.errors.some((e) => /stencilReadOnly/i.test(e)), `expected stencilReadOnly conflict error, got: ${JSON.stringify(log.errors)}`);
});

// ============================================================================
// 5. Missing or wrong bind group at draw / dispatch time (fake-gpu.mjs:63)
// ============================================================================
test('Rule 5: draw and dispatch reject missing or wrong-layout bind groups and accept matching ones', () => {
  const device = makeDevice();
  const colorTex = makeTex(device, 'rgba16float');
  const buf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM });

  const bgl0 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: VF | C, buffer: { type: 'uniform' } }] });
  const bgl1 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: F | C, buffer: { type: 'uniform' } }] });
  const bglWrong = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: F | C, buffer: { type: 'uniform' } }] });

  const bg0 = device.createBindGroup({ layout: bgl0, entries: [{ binding: 0, resource: { buffer: buf } }] });
  const bg1 = device.createBindGroup({ layout: bgl1, entries: [{ binding: 0, resource: { buffer: buf } }] });
  const bgWrong = device.createBindGroup({ layout: bglWrong, entries: [{ binding: 0, resource: { buffer: buf } }] });

  const pl = device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] });
  const rPipe = makeRenderPipe(device, { targets: [{ format: 'rgba16float' }], layout: pl });
  const cPipe = device.createComputePipeline({ layout: pl, compute: { module: makeShader(device, '@compute @workgroup_size(1) fn cs() {}'), entryPoint: 'cs' } });

  // Valid render draw
  const encOk = device.createCommandEncoder();
  const pOk = encOk.beginRenderPass({ colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }] });
  pOk.setPipeline(rPipe);
  pOk.setBindGroup(0, bg0);
  pOk.setBindGroup(1, bg1);
  pOk.draw(3);
  pOk.end();
  assert.deepEqual(log.errors, [], 'matching bind groups should draw without errors');

  // Bad: missing bind group 1 at draw time
  const encMissing = device.createCommandEncoder();
  const pMissing = encMissing.beginRenderPass({ colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }] });
  pMissing.setPipeline(rPipe);
  pMissing.setBindGroup(0, bg0);
  pMissing.draw(3);
  pMissing.end();
  assert.ok(log.errors.some((e) => /needs bind group 1/i.test(e)), `expected missing bind group 1 error, got: ${JSON.stringify(log.errors)}`);

  // Bad: wrong bind group layout in slot 1 at draw time
  log.errors.length = 0;
  const encWrong = device.createCommandEncoder();
  const pWrong = encWrong.beginRenderPass({ colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }] });
  pWrong.setPipeline(rPipe);
  pWrong.setBindGroup(0, bg0);
  pWrong.setBindGroup(1, bgWrong);
  pWrong.draw(3);
  pWrong.end();
  assert.ok(log.errors.some((e) => /bind group 1 does not fit/i.test(e)), `expected wrong bind group 1 error, got: ${JSON.stringify(log.errors)}`);

  // Bad: missing & wrong bind groups at compute dispatch time
  log.errors.length = 0;
  const encComp = device.createCommandEncoder();
  const cp = encComp.beginComputePass();
  cp.setPipeline(cPipe);
  cp.setBindGroup(0, bgWrong);
  cp.dispatchWorkgroups(1);
  cp.end();
  assert.ok(log.errors.some((e) => /bind group 0 does not fit/i.test(e)), `expected wrong compute bind group 0 error, got: ${JSON.stringify(log.errors)}`);
  assert.ok(log.errors.some((e) => /needs bind group 1/i.test(e)), `expected missing compute bind group 1 error, got: ${JSON.stringify(log.errors)}`);
});
