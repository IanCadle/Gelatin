// Wave 5 Lane 5B verification: real behavioral tests, mock-GPU execution (msaa:1 & msaa:4 stencil,
// zero-cost-when-off depth32float, Reversed-Z polygonOffset, Float64 RTE clipPlanes, MRT, 2d-array/3d sugar),
// and live Rust Naga 31.0.1 WGSL validation (ZERO string-grep-only tests).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { install, canvas, makeDevice } from './helpers/fake-gpu.mjs';
import { normalizeMaterial, MATERIAL_KEYS, REMOVED_MATERIAL_KEYS } from '../src/core/material.mjs';
import { packMaterialGpu, packMaterialExt, MAT_EXT_FLOATS } from '../src/gpu/material-pack.mjs';
import { materialTraits, traitBits, traitConstants, LEAN_DIRECT_FORBIDDEN, injectClipWgsl, PBR_SHADING_INCLUDE_WGSL } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import {
  PBR_MESH_SKINNED_WGSL, PBR_SCATTER_WGSL,
  PICK_MESH_WGSL, PICK_SKINNED_WGSL, PICK_SCATTER_WGSL,
  SHADOW_CLIP_WGSL, SHADOW_SKINNED_CLIP_WGSL,
  DEPTH_COPY_1X_WGSL, STENCIL_BIT_RESOLVE_WGSL,
  PBR_MRT_WGSL, buildPbrMrtWgsl, buildCustomFieldPbrWgsl,
  normalizeExtTextureSpecs, buildExternalTextureBindingsWgsl, buildFieldGroup2,
} from '../src/gpu/extra-shaders.mjs';
import { BLEND, Pipelines, hasCustomRenderState, resolveBlendState } from '../src/gpu/pipelines.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { MotionVectorPass, MOTION_VECTORS_WGSL } from '../src/gpu/pre-skin.mjs';
import { isVisBufferMaterialEligible, shouldUseVisBuffer, VISBUF_RASTER_WGSL, VISBUF_CLASSIFY_WGSL } from '../src/meshlet/visbuffer.mjs';
import { uploadTexture } from '../src/field/gpu-textures.mjs';
import { defineMaterial, compileVertexField, buildDisplacedVertexWgsl } from '../src/field/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';

const CAM = { eye: [0, 3, 10], target: [0, 0, 0], fovY: Math.PI / 4, near: 0.1, far: 200 };

const BRIDGE_LOADER = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');

function instrumentDevice(base = makeDevice()) {
  const rec = {
    shaderModules: [],
    renderPipelines: [],
    textures: [],
    textureViews: [],
    renderPasses: [],
    texCopies: [],
    bundles: [],
    stencilRefs: [],
    bufferWrites: [],
  };
  const origMod = base.createShaderModule.bind(base);
  base.createShaderModule = (d) => { const m = origMod(d); rec.shaderModules.push({ d, m }); return m; };
  const origRp = base.createRenderPipeline.bind(base);
  base.createRenderPipeline = (d) => { const p = origRp(d); rec.renderPipelines.push({ d, p }); return p; };
  const origRpA = base.createRenderPipelineAsync.bind(base);
  base.createRenderPipelineAsync = async (d) => { const p = await origRpA(d); rec.renderPipelines.push({ d, p }); return p; };
  const origTex = base.createTexture.bind(base);
  base.createTexture = (d) => {
    const t = origTex(d);
    const origView = t.createView.bind(t);
    t.createView = (vd) => {
      const v = origView(vd);
      v._tex = t;
      v._viewDesc = vd ?? {};
      rec.textureViews.push({ texDesc: d, viewDesc: vd ?? {}, v });
      return v;
    };
    rec.textures.push({ d, t });
    return t;
  };
  const origWriteBuf = base.queue.writeBuffer.bind(base.queue);
  base.queue.writeBuffer = (buf, off, data, dataOff, size) => {
    const copy = data instanceof ArrayBuffer
      ? data.slice(0)
      : ArrayBuffer.isView(data)
        ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
        : null;
    rec.bufferWrites.push({ buf, off, bytes: copy });
    return origWriteBuf(buf, off, data, dataOff, size);
  };
  const origBundle = base.createRenderBundleEncoder?.bind(base);
  base.createRenderBundleEncoder = (d) => {
    rec.bundles.push(d);
    if (origBundle) return origBundle(d);
    const noop = () => {};
    return { setPipeline: noop, setBindGroup: noop, setVertexBuffer: noop, setIndexBuffer: noop, draw: noop, drawIndexed: noop, finish: () => ({ kind: 'bundle', d }) };
  };
  const origEnc = base.createCommandEncoder.bind(base);
  base.createCommandEncoder = (ed) => {
    const e = origEnc(ed);
    const origBeginRp = e.beginRenderPass.bind(e);
    e.beginRenderPass = (d) => {
      const p = origBeginRp(d);
      const entry = { label: d?.label ?? '', desc: d, draws: [], stencilRefs: [], executedBundles: 0, pipelines: [] };
      const origSetPipe = p.setPipeline.bind(p);
      p.setPipeline = (pl) => { entry.pipelines.push(pl); return origSetPipe(pl); };
      p.setStencilReference = (ref) => { entry.stencilRefs.push(ref); rec.stencilRefs.push({ label: entry.label, ref }); };
      const origDraw = p.draw.bind(p);
      p.draw = (...a) => { entry.draws.push({ kind: 'draw', a }); return origDraw(...a); };
      const origDrawIdx = p.drawIndexed.bind(p);
      p.drawIndexed = (...a) => { entry.draws.push({ kind: 'drawIndexed', a }); return origDrawIdx(...a); };
      const origExecB = p.executeBundles.bind(p);
      p.executeBundles = (bs) => { entry.executedBundles += bs.length; return origExecB(bs); };
      rec.renderPasses.push(entry);
      return p;
    };
    const origCopyTex = e.copyTextureToTexture.bind(e);
    e.copyTextureToTexture = (src, dst, sz) => {
      rec.texCopies.push({ src, dst, sz });
      return origCopyTex(src, dst, sz);
    };
    return e;
  };
  return { device: base, rec };
}

test('1. Material schema un-removes depthWrite and normalizes all Wave 5 render-state, clip, stencil & primitive keys', () => {
  assert.equal('depthWrite' in REMOVED_MATERIAL_KEYS, false, 'depthWrite must no longer be in REMOVED_MATERIAL_KEYS');
  for (const k of [
    'depthTest', 'depthWrite', 'colorWrite', 'blending', 'blend', 'polygonOffset', 'polygonOffsetFactor', 'polygonOffsetUnits',
    'wireframe', 'wireframeWidth', 'wireframeColor', 'clipPlanes', 'clipIntersection', 'stencil',
    'pointSize', 'sizeAttenuation', 'pointShape', 'lineWidth', 'lineWorldUnits', 'lineDash', 'billboard', 'spriteCenter', 'spriteRotation',
  ]) assert.ok(MATERIAL_KEYS.has(k), `MATERIAL_KEYS missing ${k}`);

  const issues = [];
  const mat = normalizeMaterial({
    color: '#88ccff',
    depthTest: false,
    depthWrite: false,
    colorWrite: false,
    blending: 'additive',
    polygonOffset: true,
    polygonOffsetFactor: 2.5,
    polygonOffsetUnits: 4,
    wireframe: true,
    wireframeWidth: 2.2,
    wireframeColor: '#ff0000',
    clipPlanes: [[0, 3, 4, -10], { normal: { x: 2, y: 0, z: 0 }, constant: -6 }],
    clipIntersection: true,
    stencil: { compare: 'equal', passOp: 'replace', reference: 5, readMask: 0x0f, writeMask: 0x05, back: { compare: 'always', passOp: 'keep' } },
    pointSize: 9,
    pointShape: 'ring',
    lineWidth: 3.5,
    lineWorldUnits: true,
    lineDash: [0.4, 0.2],
    billboard: 'cylindrical',
    spriteCenter: [0.5, 0.0],
    spriteRotation: 0.75,
  }, (it) => issues.push(it));

  assert.deepEqual(issues, [], `Unexpected material warnings: ${JSON.stringify(issues)}`);
  assert.equal(mat.depthTest, false);
  assert.equal(mat.depthWrite, false);
  assert.equal(mat.colorWrite, false);
  assert.equal(mat.blending, 'additive');
  assert.equal(mat.polygonOffset, true);
  assert.equal(mat.polygonOffsetFactor, 2.5);
  assert.equal(mat.polygonOffsetUnits, 4);
  assert.equal(mat.wireframe, true);
  assert.equal(mat.wireframeWidth, 2.2);
  assert.ok(Math.abs(mat.clipPlanes[0][1] - 0.6) < 1e-6 && Math.abs(mat.clipPlanes[0][2] - 0.8) < 1e-6 && Math.abs(mat.clipPlanes[0][3] - -2) < 1e-6);
  assert.ok(Math.abs(mat.clipPlanes[1][0] - 1) < 1e-6 && Math.abs(mat.clipPlanes[1][3] - -3) < 1e-6);
  assert.equal(mat.clipIntersection, true);
  assert.equal(mat.stencil.front.compare, 'equal');
  assert.equal(mat.stencil.front.passOp, 'replace');
  assert.equal(mat.stencil.back.compare, 'always');
  assert.equal(mat.stencil.reference, 5);
  assert.equal(mat.stencil.readMask, 0x0f);
  assert.equal(mat.stencil.writeMask, 0x05);
  assert.equal(mat.pointSize, 9);
  assert.equal(mat.pointShape, 'ring');
  assert.equal(mat.sizeAttenuation, true, 'billboard defaults sizeAttenuation to true');
  assert.equal(mat.billboard, 'cylindrical');
  assert.deepEqual(mat.spriteCenter, [0.5, 0.0]);
  assert.equal(mat.spriteRotation, 0.75);
  assert.deepEqual(mat.lineDash, [0.4, 0.2]);

  // Default plain material keeps null/default states (zero-cost-when-off)
  const plain = normalizeMaterial({ color: '#ffffff' });
  assert.equal(plain.depthTest, true);
  assert.equal(plain.depthWrite, null);
  assert.equal(plain.colorWrite, true);
  assert.equal(plain.blending, 'normal');
  assert.equal(plain.clipPlanes, null);
  assert.equal(plain.stencil, null);
  assert.equal(plain.sizeAttenuation, false);
  assert.equal(hasCustomRenderState(plain), false);

  // Invalid stencil compare & degenerate clip plane report warnings cleanly
  const badIssues = [];
  const bad = normalizeMaterial({ clipPlanes: [[0, 0, 0, 1]], stencil: { compare: 'bogus', passOp: 'nope' } }, (it) => badIssues.push(it));
  assert.equal(bad.clipPlanes, null);
  assert.equal(bad.stencil.front.compare, 'always');
  assert.equal(bad.stencil.front.passOp, 'keep');
  assert.ok(badIssues.some((x) => x.key === 'clipPlanes' && x.code === 'NON_FINITE_VALUE'));
  assert.ok(badIssues.some((x) => x.key === 'stencil' && x.code === 'INVALID_NAME'));
});

test('2. GPU material packing (windFlags.z clipMask bits 16..22, spriteCenter/spriteRotation) & 19-bit G4_CLIP trait', () => {
  const mat = normalizeMaterial({
    color: '#ccc', doubleSided: true, sheenColor: '#fff', clipIntersection: true,
    spriteCenter: [0.25, 0.75], spriteRotation: 1.25,
  });
  const gpu = new Float32Array(40);
  packMaterialGpu(mat, gpu, 0, { clipMask: 0b101011 });
  const xF = Math.round(gpu[38]);
  assert.equal(xF & 1, 1, 'doubleSided bit 0 preserved');
  assert.equal((xF >> 16) & 63, 0b101011, '6-bit clipMask exact in bits 16..21');
  assert.equal((xF >> 22) & 1, 1, 'clipIntersection exact in bit 22');

  const ext = new Float32Array(MAT_EXT_FLOATS);
  packMaterialExt(mat, ext, 0);
  assert.equal(ext[22], 0.25);
  assert.equal(ext[23], 0.75);
  assert.equal(ext[30], 1.25);
  assert.equal(ext[14], 0, 'Wave 6 lightmapIntensity o+14 is 0 when un-lightmapped');
  assert.equal(ext[15], 0, 'Wave 6 lmFlags o+15 is 0 when un-lightmapped');

  const clipBit = traitBits({ CLIP: true });
  assert.equal(clipBit, 1 << 18);
  assert.ok((LEAN_DIRECT_FORBIDDEN & clipBit) !== 0, 'CLIP excluded from LEAN_DIRECT');
  assert.ok((materialTraits(gpu, 0) & clipBit) !== 0, 'materialTraits detects clipMask');
  assert.equal(traitConstants(0).G4_CLIP, 0);
  assert.equal(traitConstants(clipBit).G4_CLIP, 1);
});

test('3. Pipelines: stateVariant shader-module reuse, Reversed-Z negated polygonOffset, 19-bit _key, depth24plus-stencil8 & stencilResolveBit', async () => {
  install();
  const { device, rec } = instrumentDevice(makeDevice());
  const pipes = new Pipelines(device, { msaa: 4, swapFormat: 'bgra8unorm', depthFormat: 'depth24plus-stencil8' });
  pipes.traits = traitBits({ STUDIO: true, SHADOW: true, CLIP: true });

  // 19-bit _key collision proof: CLIP bit + simpleFlags + leanBit + nameId never collide
  const kNoClip = pipes._key('pO', traitBits({ STUDIO: true }));
  const kClip = pipes._key('pO', traitBits({ STUDIO: true, CLIP: true }));
  const kOther = pipes._key('pC', traitBits({ STUDIO: true }));
  assert.notEqual(kNoClip, kClip);
  assert.notEqual(kClip, kOther);

  // Compile 5 distinct render-state variants from pO -> must compile shader module ONCE (0 WGSL recompilation!)
  const modBefore = rec.shaderModules.length;
  const pPoly = pipes.stateVariant('pO', normalizeMaterial({ polygonOffset: true, polygonOffsetFactor: 2.5, polygonOffsetUnits: 4 }));
  const pAdd = pipes.stateVariant('pO', normalizeMaterial({ blending: 'additive', depthWrite: false }));
  const pMul = pipes.stateVariant('pO', normalizeMaterial({ blending: 'multiply' }));
  const pMask = pipes.stateVariant('pO', normalizeMaterial({ colorWrite: false, stencil: { compare: 'always', passOp: 'replace', writeMask: 0x05, reference: 1 } }));
  const pOver = pipes.stateVariant('pO', normalizeMaterial({ depthTest: false }));
  const pPolyAgain = pipes.stateVariant('pO', normalizeMaterial({ polygonOffset: true, polygonOffsetFactor: 2.5, polygonOffsetUnits: 4 }));
  assert.equal(pPolyAgain, pPoly, 'stateVariant cache hit returns identical pipeline');
  assert.equal(rec.shaderModules.length - modBefore, 1, 'all 5 render-state variants reuse 1 compiled GPUShaderModule');

  const descOf = (p) => rec.renderPipelines.find((x) => x.p === p).d;
  // Reversed-Z negation check
  assert.equal(descOf(pPoly).depthStencil.depthBias, -4);
  assert.equal(descOf(pPoly).depthStencil.depthBiasSlopeScale, -2.5);
  assert.equal(descOf(pPoly).depthStencil.format, 'depth24plus-stencil8');
  // Non-triangle topology forces 0 depthBias (WebGPU 1.0 legal)
  const pLineBias = pipes.stateVariant('pLine', normalizeMaterial({ polygonOffset: true, polygonOffsetFactor: 3, polygonOffsetUnits: 5 }));
  assert.equal(descOf(pLineBias).depthStencil.depthBias ?? 0, 0);
  assert.equal(descOf(pLineBias).depthStencil.depthBiasSlopeScale ?? 0, 0);
  // Additive & Multiply blend states switch fs_pbr -> fs_pbr_blend
  assert.equal(descOf(pAdd).fragment.entryPoint, 'fs_pbr_blend');
  assert.deepEqual(descOf(pAdd).fragment.targets[0].blend, BLEND.additive);
  assert.equal(descOf(pAdd).depthStencil.depthWriteEnabled, false);
  assert.deepEqual(descOf(pMul).fragment.targets[0].blend, BLEND.multiply);
  // Stencil & colorWrite: false
  assert.equal(descOf(pMask).fragment.targets[0].writeMask, 0);
  assert.equal(descOf(pMask).depthStencil.stencilFront.passOp, 'replace');
  assert.equal(descOf(pMask).depthStencil.stencilWriteMask, 0x05);
  // depthTest: false -> depthCompare: 'always', depthWriteEnabled: false
  assert.equal(descOf(pOver).depthStencil.depthCompare, 'always');
  assert.equal(descOf(pOver).depthStencil.depthWriteEnabled, false);
  // RTT and pick pipelines stay strictly depth32float even when main depthFormat is depth24plus-stencil8
  await pipes.ensure(['pk', 'dCopy1x', 'dCopyToTd']);
  assert.equal(descOf(pipes.get('pk')).depthStencil.format, 'depth32float');
  assert.equal(descOf(pipes.get('dCopy1x')).depthStencil.format, 'depth32float');
  assert.equal(descOf(pipes.get('dCopyToTd')).depthStencil.format, 'depth24plus-stencil8');
  assert.equal(descOf(pipes.rtt('pO', 'rgba8unorm')).depthStencil.format, 'depth32float');
  // Sparse stencil bit-plane resolve pipeline for bit 2 (mask 0x04)
  const bit2 = pipes.stencilResolveBit(2);
  assert.ok(bit2, 'stencilResolveBit(2) compiled');
  assert.equal(descOf(bit2).depthStencil.format, 'depth24plus-stencil8');
  assert.equal(descOf(bit2).depthStencil.depthWriteEnabled, false);
  assert.equal(descOf(bit2).depthStencil.stencilWriteMask, 4);
  assert.equal(descOf(bit2).fragment.constants.STENCIL_BIT, 4);
  assert.deepEqual(resolveBlendState(normalizeMaterial({ blending: 'subtractive' })), BLEND.subtractive);
});

test('4. Renderer zero-cost-when-off (depth32float) & Float64 RTE clipPlanes precision at 10,000 km', async () => {
  install();
  const { device, rec } = instrumentDevice(makeDevice());
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true, gpu: { device, adapter: { info: {}, limits: device.limits, features: new Set() } } });
  await r.init(canvas(320, 240));
  const mesh = bevelBox(1, 1, 1);
  await r.setScene({ objects: [{ id: 'cube', mesh, material: { color: '#cc6633' }, transform: { pos: [10_000_000, 0, 10_000_000] } }] });
  r.render({ eye: [10_000_000, 3, 10_000_010], target: [10_000_000, 0, 10_000_000], fovY: Math.PI / 4, near: 0.1, far: 200 }, 0, { force: true });

  // Zero-cost-when-off proof
  assert.equal(r.stencilActive, false);
  assert.equal(r.depthFormat, 'depth32float');
  assert.equal(r._rt.d.format, 'depth32float');
  assert.equal(rec.renderPasses.some((p) => p.label.includes('stencil') || p.label === 'depth-copy-1x'), false);

  // Activate Float64 RTE clip plane at x >= 10_000_000.5 -> d_rte must equal exact -0.5!
  r.setClipPlanes([[1, 0, 0, -10_000_000.5]]);
  assert.equal(r.hasClipPlanes, true);
  rec.bufferWrites.length = 0;
  r.render({ eye: [10_000_000, 3, 10_000_010], target: [10_000_000, 0, 10_000_000], fovY: Math.PI / 4, near: 0.1, far: 200 }, 0.016, { force: true });

  const frameWrite = rec.bufferWrites.filter((w) => w.buf === r._frameBuffer && w.bytes).at(-1);
  assert.ok(frameWrite, 'frame uniform buffer written');
  const fU = new Uint32Array(frameWrite.bytes);
  const fF = new Float32Array(frameWrite.bytes);
  assert.equal(fU[324], 1, 'clipMeta.x = activeCount = 1');
  assert.equal(fU[325], 1, 'clipMeta.y = sceneGlobalMask = 0b1');
  assert.equal(fF[328], 1);
  assert.equal(fF[329], 0);
  assert.equal(fF[330], 0);
  // With sectorSize=256, rteOrigin.x = floor(10_000_000 / 256) * 256 = 9_999_872 -> d_rte = -10_000_000.5 + 9_999_872 = -128.5 (exact in f32!)
  const expectedDRte = -10_000_000.5 + r._rteOrigin[0];
  assert.ok(Math.abs(fF[331] - expectedDRte) < 1e-4, `expected RTE-shifted d=${expectedDRte}, got ${fF[331]}`);
  r.dispose();
});

test('5. Renderer opt-in stencil on msaa:1 (dCopy1x, no illegal copyTextureToTexture) and msaa:4 (rt.td + sparse bit-plane resolve + WBOIT stencilReadOnly)', async () => {
  install();
  // (A) msaa: 1 + SSAO + stencil mask + WBOIT pane
  {
    const { device, rec } = instrumentDevice(makeDevice());
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: true, ssgi: false, shadows: false, wboit: true, gpu: { device, adapter: { info: {}, limits: device.limits, features: new Set() } } });
    await r.init(canvas(320, 240));
    const mesh = bevelBox(1, 1, 1);
    await r.setScene({
      objects: [
        { id: 'portal', mesh, material: { color: '#fff', colorWrite: false, stencil: { compare: 'always', passOp: 'replace', writeMask: 1, reference: 1 } } },
        { id: 'pane', mesh, material: { color: '#44aaff', opacity: 0.5, stencil: { compare: 'equal', readMask: 1, writeMask: 0, reference: 1 } } },
      ],
    });
    await r._pipes.idle();
    rec.renderPasses.length = 0; rec.texCopies.length = 0; rec.stencilRefs.length = 0;
    r.render(CAM, 0, { force: true });

    assert.equal(r.stencilActive, true);
    assert.equal(r.depthFormat, 'depth24plus-stencil8');
    assert.equal(r._rt.d.format, 'depth24plus-stencil8');
    assert.equal(r._rt.od.format, 'depth32float', 'rt.od remains depth32float for SSAO/SSR/TAA');
    assert.equal(r._rt.dDepthV._viewDesc.aspect, 'depth-only');
    // Must NEVER call copyTextureToTexture from depth24plus-stencil8
    assert.equal(rec.texCopies.some((c) => c.src?.texture?.format === 'depth24plus-stencil8'), false, 'no illegal copyTextureToTexture on depth24plus-stencil8');
    assert.ok(rec.renderPasses.some((p) => p.label === 'depth-copy-1x'), 'depth-copy-1x pass ran for msaa:1 stencil');
    assert.ok(rec.stencilRefs.some((s) => s.label === 'hdr-opaque' && s.ref === 1), 'setStencilReference(1) called on hdr-opaque');
    const wboitPass = rec.renderPasses.find((p) => p.label === 'hdr-wboit');
    assert.ok(wboitPass, 'hdr-wboit ran');
    assert.equal(wboitPass.desc.depthStencilAttachment.stencilReadOnly, true, 'hdr-wboit sets mandatory stencilReadOnly: true');
    // Reverting to a stencil-free scene restores depth32float
    await r.setScene({ objects: [{ id: 'plain', mesh, material: { color: '#ccc' } }] });
    assert.equal(r.stencilActive, false);
    assert.equal(r.depthFormat, 'depth32float');
    assert.equal(r._rt.d.format, 'depth32float');
    r.dispose();
  }

  // (B) msaa: 4 (cinema default) + sparse 2-bit opaque stencil mask (bits 0 and 2 -> mask 0x05 -> exact 2 resolve draws!) + transparent & WBOIT
  {
    const { device, rec } = instrumentDevice(makeDevice());
    const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: true, ssgi: false, shadows: false, wboit: true, gpu: { device, adapter: { info: {}, limits: device.limits, features: new Set() } } });
    await r.init(canvas(320, 240));
    const mesh = bevelBox(1, 1, 1);
    await r.setScene({
      objects: [
        { id: 'maskA', mesh, material: { color: '#fff', colorWrite: false, stencil: { compare: 'always', passOp: 'replace', writeMask: 0x01, reference: 1 } } },
        { id: 'maskB', mesh, material: { color: '#fff', colorWrite: false, stencil: { compare: 'always', passOp: 'replace', writeMask: 0x04, reference: 4 } } },
        { id: 'glass', mesh, material: { color: '#88ddff', transmission: 0.85, stencil: { compare: 'equal', readMask: 0x05, writeMask: 0, reference: 5 } } },
        { id: 'wboit', mesh, material: { color: '#ffaa44', opacity: 0.4, stencil: { compare: 'equal', readMask: 0x01, writeMask: 0, reference: 1 } } },
      ],
    });
    await r._pipes.idle();
    rec.renderPasses.length = 0; rec.stencilRefs.length = 0;
    r.render(CAM, 0, { force: true });

    assert.equal(r._rt.d.format, 'depth24plus-stencil8');
    assert.equal(r._rt.dStencilV._viewDesc.aspect, 'stencil-only');
    assert.equal(r._rt.od.format, 'depth32float');
    assert.equal(r._rt.td.format, 'depth24plus-stencil8', '4x MSAA stencil allocates 1x rt.td as depth24plus-stencil8');
    assert.equal(r._opaqueStencilMask, 0x05, 'tracks exact sparse opaque stencil writeMask (bits 0 and 2)');
    assert.ok(rec.renderPasses.some((p) => p.label === 'stencil-td-depth-copy'), 'copies rt.odv -> rt.tdv');
    const stResPass = rec.renderPasses.find((p) => p.label === 'stencil-bit-resolve');
    assert.ok(stResPass, 'sparse stencil bit-plane resolve pass ran');
    assert.deepEqual(stResPass.stencilRefs, [1, 4], 'resolved ONLY active bits 0 (ref=1) and 2 (ref=4), skipping inactive bits');
    const trPass = rec.renderPasses.find((p) => p.label === 'hdr-transparent');
    assert.equal(trPass.desc.depthStencilAttachment.view, r._rt.tdv, 'hdr-transparent attaches 1x rt.tdv');
    const wbPass = rec.renderPasses.find((p) => p.label === 'hdr-wboit');
    assert.equal(wbPass.desc.depthStencilAttachment.view, r._rt.tdv, 'hdr-wboit attaches 1x rt.tdv');
    assert.equal(wbPass.desc.depthStencilAttachment.stencilReadOnly, true);
    r.dispose();
  }
});

test('6. MotionVectorPass supports depth24plus-stencil8 + dynamic mesh.prevPosBuf; VisBuffer isolates Wave 5 render states', () => {
  install();
  const { device, rec } = instrumentDevice(makeDevice());
  const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: 3, buffer: { type: 'uniform' } }] });
  const vb = [{ arrayStride: 48, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }];
  const mv = new MotionVectorPass(device, bgl, vb, 'depth24plus-stencil8');
  const enc = device.createCommandEncoder();
  const dummyBuf = device.createBuffer({ size: 256, usage: 0xff });
  const prevPosBuf = device.createBuffer({ size: 144, usage: 0xff });
  const dummyView = device.createTexture({ size: [8, 8, 1], format: 'rg16float', usage: 16 }).createView();
  const depthView = device.createTexture({ size: [8, 8, 1], format: 'depth24plus-stencil8', usage: 16 }).createView();
  const calls = mv.encode(enc, {
    motionView: dummyView, depthView, depthFormat: 'depth24plus-stencil8',
    frameMatBg: device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: dummyBuf } }] }),
    world: {
      instances: { buffer: dummyBuf }, vertexBuffer: dummyBuf, extraBuffer: dummyBuf, indexBuffer: dummyBuf, indexBuffer16: dummyBuf,
      lists: {
        main: [
          { n: 1, sk: false, pipe: 'pO', first: 0, mesh: { count: 3, firstIndex: 0, baseVertex: 0 } },
          { n: 1, sk: false, pipe: 'pO', first: 1, mesh: { count: 6, firstIndex: 3, baseVertex: 4, prevPosBuf } },
        ],
      },
    },
    time: 0.016,
  });
  assert.equal(calls, 2);
  assert.equal(rec.renderPasses[0].desc.depthStencilAttachment.stencilReadOnly, true);
  assert.ok(rec.renderPipelines.some((x) => x.d.vertex.entryPoint === 'vs_motion_dynamic' && x.d.depthStencil.format === 'depth24plus-stencil8'));
  mv.destroy();

  // VisBuffer eligibility isolation
  assert.equal(isVisBufferMaterialEligible(normalizeMaterial({ color: '#ccc' })), true);
  for (const cfg of [
    { wireframe: true }, { stencil: { compare: 'equal' } }, { polygonOffset: true },
    { clipPlanes: [[0, 1, 0, 0]] }, { colorWrite: false }, { blending: 'additive' },
    { billboard: true }, { depthTest: false },
  ]) {
    const m = normalizeMaterial(cfg);
    assert.equal(isVisBufferMaterialEligible(m), false, `VisBuffer must exclude ${JSON.stringify(cfg)}`);
    assert.equal(shouldUseVisBuffer(null, { visBuffer: true, material: m }, 1000), false);
  }
});

test('7. Direct 2d-array & 3d texture sugar: uploadTexture formats/dimension, Field DSL layer sampling & CPU eval', () => {
  install();
  const device = makeDevice();
  for (const [format, bpp] of [['r8unorm', 1], ['rg8unorm', 2], ['rg32float', 8], ['rgba32float', 16]]) {
    const t = uploadTexture(device, { data: new Uint8Array(4 * 4 * 3 * bpp), width: 4, height: 4, depthOrArrayLayers: 3, dimension: '2d-array', format });
    assert.equal(t.dimension, '2d-array');
    assert.equal(t.viewDimension, '2d-array');
    assert.equal(t.format, format);
    assert.equal(t.depthOrArrayLayers, 3);
    t.dispose();
  }

  // Single-layer 2d-array preserves viewDimension === '2d-array'
  const t1 = uploadTexture(device, { data: new Uint8Array(4 * 4 * 4), width: 4, height: 4, depthOrArrayLayers: 1, dimension: '2d-array' });
  assert.equal(t1.viewDimension, '2d-array');
  t1.dispose();

  // Field DSL 2d-array sampling across uniform, non-uniform If (textureSampleGrad), and vertex (textureSampleLevel)
  const compiled = compileVertexField((f) => {
    const h = f.sampleTexture(f.uv, { texture: 'heightSlices', dimension: '2d-array', layer: 2 });
    const col = f.Var(f.vec3(0, 0, 0), 'col');
    f.If(f.uv.x.gt(0.5), () => {
      const s = f.sampleTexture(f.uv, { texture: 'albedoSlices', dimension: '2d-array', layer: f.uv.y.mul(3) });
      col.assign(s.xyz);
    });
    return { positionOffset: f.vec3(0, h.x.mul(0.2), 0), color: col };
  }, { textures: { heightSlices: { dimension: '2d-array' }, albedoSlices: { dimension: '2d-array' } } });

  assert.ok(compiled.wgsl.includes('textureSampleLevel(heightSlices, heightSlices_smp, inp.uv, i32(round(2.0)), 0.0)'));
  assert.ok(compiled.wgsl.includes('textureSampleGrad(albedoSlices, albedoSlices_smp, inp.uv, i32(round('));
  // CPU evaluation forwards exact rounded layer index
  const seen = [];
  const surf = compiled.evalSurfaceCpu({
    uv: [0.75, 0.67],
    sampleTexture: (name, u, v, layer) => { seen.push({ name, u, v, layer }); return [layer * 0.25, 0.5, 0.1, 1]; },
  });
  assert.ok(seen.some((s) => s.name === 'albedoSlices' && s.layer === 2));
  assert.ok(Math.abs(surf.color[0] - 0.5) < 1e-6);

  // External texture specs + WGSL bindings + buildFieldGroup2 fallback for 2d-array
  const mat = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 'slices', layer: 1 }).xyz,
    roughness: f.sampleTexture(f.pos, { texture: 'vol' }).x,
  }), { textures: { slices: { dimension: '2d-array' }, vol: { dimension: '3d' } } });
  const specs = normalizeExtTextureSpecs(mat.fieldGraph.textures, mat.fieldGraph.texturesUsed, 16);
  assert.equal(specs[0].dimension, '2d-array');
  assert.equal(specs[1].dimension, '3d');
  const bindWgsl = buildExternalTextureBindingsWgsl(specs, false);
  assert.ok(bindWgsl.includes('texture_2d_array<f32>') && bindWgsl.includes('texture_3d<f32>'));

  const pipes = new Pipelines(device, { msaa: 1, swapFormat: 'bgra8unorm' });
  const fakeScene = { device, layouts: pipes.layouts, makeBuffer: (sz, usage) => device.createBuffer({ size: sz, usage }) };
  const g2 = buildFieldGroup2(fakeScene, { extTexSpecs: specs, extTexViews: {} });
  assert.ok(g2, 'buildFieldGroup2 constructs fallback 2d-array + 3d bind group');
});

test('8. Live Rust Naga 31.0.1 validation of ALL Wave 5B WGSL shaders (clip, shadow-clip, pick-clip, stencil, MRT, motion, visbuffer, 2d-array)', async (t) => {
  if (!fs.existsSync(BRIDGE_LOADER)) {
    t.skip('Sibling gelatin-three-bridge Naga 31.0.1 WASM validator not present in this checkout');
    return;
  }
  const { validateWgsl } = await import(pathToFileURL(BRIDGE_LOADER).href);

  const arrMat = defineMaterial((f) => {
    const out = f.Var(f.vec3(0, 0, 0), 'out');
    f.If(f.uv.x.gt(0.25), () => {
      out.assign(f.sampleTexture(f.uv, { texture: 'slices', layer: 1 }).xyz);
    });
    return {
      positionOffset: f.vec3(0, f.sampleTexture(f.uv, { texture: 'slices', layer: 0 }).x.mul(0.1), 0),
      color: out,
      roughness: f.sampleTexture(f.pos, { texture: 'vol' }).x,
    };
  }, { textures: { slices: { dimension: '2d-array' }, vol: { dimension: '3d' } } });

  const customFieldWgsl = buildCustomFieldPbrWgsl(arrMat.fieldGraph.wgsl, 'mesh', {
    textures: arrMat.fieldGraph.textures,
    texturesUsed: arrMat.fieldGraph.texturesUsed,
  });
  const displacedWgsl = buildDisplacedVertexWgsl(arrMat, { pass: 'pbr', includeFragment: true });

  assert.equal(PBR_SHADING_INCLUDE_WGSL.includes('discard'), false, 'Early-Z preserved: default PBR_SHADING_INCLUDE_WGSL contains zero discard');
  assert.equal(PBR_SHADING_INCLUDE_WGSL.includes('let f=u_frame;'), false, 'zero 1.4 KB FrameUniforms struct-by-value copy in PBR_SHADING_INCLUDE_WGSL');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('fn sPcf4(') && PBR_SHADING_INCLUDE_WGSL.includes('for(var i=0u;i<4u;i++)') && PBR_SHADING_INCLUDE_WGSL.includes('for(var i=0u;i<8u;i++)'), 'sPcf keeps compile-time constant 4u/8u unrollable shadow loops');
  assert.ok(injectClipWgsl(PBR_MESH_WGSL).includes('evalClip('), 'injectClipWgsl injects evalClip + discard on CLIP-active shaders');
  const shaders = [
    ['PBR_MESH_WGSL', PBR_MESH_WGSL],
    ['PBR_MESH_WGSL_CLIP', injectClipWgsl(PBR_MESH_WGSL)],
    ['PBR_DIRECT_MESH_WGSL', PBR_DIRECT_MESH_WGSL],
    ['PBR_DIRECT_MESH_WGSL_CLIP', injectClipWgsl(PBR_DIRECT_MESH_WGSL)],
    ['PBR_MESH_SKINNED_WGSL', PBR_MESH_SKINNED_WGSL],
    ['PBR_MESH_SKINNED_WGSL_CLIP', injectClipWgsl(PBR_MESH_SKINNED_WGSL)],
    ['PBR_SCATTER_WGSL', PBR_SCATTER_WGSL],
    ['PBR_SCATTER_WGSL_CLIP', injectClipWgsl(PBR_SCATTER_WGSL)],
    ['PICK_MESH_WGSL', PICK_MESH_WGSL],
    ['PICK_SKINNED_WGSL', PICK_SKINNED_WGSL],
    ['PICK_SCATTER_WGSL', PICK_SCATTER_WGSL],
    ['SHADOW_CLIP_WGSL', SHADOW_CLIP_WGSL],
    ['SHADOW_SKINNED_CLIP_WGSL', SHADOW_SKINNED_CLIP_WGSL],
    ['DEPTH_COPY_1X_WGSL', DEPTH_COPY_1X_WGSL],
    ['STENCIL_BIT_RESOLVE_WGSL', STENCIL_BIT_RESOLVE_WGSL],
    ['PBR_MRT_WGSL_DEFAULT', PBR_MRT_WGSL],
    ['PBR_MRT_WGSL_ALL6', buildPbrMrtWgsl(['beauty', 'normal', 'albedo', 'roughness', 'depth', 'pickId'])],
    ['MOTION_VECTORS_WGSL', MOTION_VECTORS_WGSL],
    ['VISBUF_RASTER_WGSL', VISBUF_RASTER_WGSL],
    ['VISBUF_CLASSIFY_WGSL', VISBUF_CLASSIFY_WGSL],
    ['FIELD_2D_ARRAY_3D_PBR', customFieldWgsl],
    ['FIELD_2D_ARRAY_3D_DISPLACED', displacedWgsl],
  ];
  for (const [name, code] of shaders) {
    const res = await validateWgsl(code);
    assert.equal(res.ok, true, `${name} failed Naga 31.0.1 validation: ${res.error || JSON.stringify(res)}`);
  }
});

test('9. Wave 5 live-GPU regressions (#664): shadow bundle stays depth16unorm with polygonOffset, Frame-0 material clipPlanes sets CLIP_BIT in setScene, and _draw forwards pick opts to drawers', async () => {
  install();
  const { device: dev } = instrumentDevice();
  const bundlePipelines = [];
  const origBundle = dev.createRenderBundleEncoder.bind(dev);
  dev.createRenderBundleEncoder = (desc) => {
    const enc = origBundle(desc);
    const origSet = enc.setPipeline.bind(enc);
    enc.setPipeline = (p) => { bundlePipelines.push({ bundle: desc.label, bundleDepth: desc.depthStencilFormat, pipeDepth: p?.d?.depthStencil?.format }); origSet(p); };
    return enc;
  };
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, gpu: Promise.resolve({ adapter: { info: {}, features: new Set(), limits: dev.limits }, device: dev, ownsDevice: false }) });
  await r.init(canvas(128, 128), { width: 128, height: 128 });
  const box = bevelBox(1, 1, 1, 0);

  // (a) Shadow-casting polygonOffset mesh inside bundle-sh-0 MUST use depth16unorm (never stateVariant depth32float)
  const sc1 = {
    environment: { preset: 'studio', bloomStrength: 0, shadowStrength: 0.8 },
    objects: [
      { id: 'floor', mesh: box, material: { color: '#777', roughness: 0.6 }, transform: { pos: [0, -0.5, 0], scale: [4, 0.2, 4] }, castShadow: true },
      { id: 'decal', mesh: box, material: { color: '#f33', polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2 }, transform: { pos: [0, 0.2, 0] }, castShadow: true },
    ],
  };
  await r.setScene(sc1);
  await r.whenTexturesReady();
  r.render({ eye: [0, 2, 5], target: [0, 0, 0] }, 0.1, { force: true });
  const shPipes = bundlePipelines.filter((e) => e.bundle?.startsWith('bundle-sh-'));
  assert.ok(shPipes.length > 0, 'shadow bundle encoded shadow-casting polygonOffset mesh');
  for (const e of shPipes) assert.equal(e.pipeDepth, 'depth16unorm', `shadow bundle ${e.bundle} must only bind depth16unorm pipelines (got ${e.pipeDepth})`);

  // (b) Per-material clipPlanes sets G4_CLIP (CLIP_BIT) immediately during setScene() BEFORE first render()
  const clipBit = traitBits({ CLIP: true });
  const leanPbrBefore = [...r._pipes._leanMods.keys()].filter((k) => k.startsWith('pbr:')).length;
  const sc2 = {
    environment: { preset: 'studio', bloomStrength: 0, shadowStrength: 0 },
    objects: [{ id: 'sliced', mesh: box, material: { color: '#5af', clipPlanes: [[0, 1, 0, 0]] }, transform: { pos: [0, 0, 0] } }],
  };
  await r.setScene(sc2);
  assert.ok((r._world.traits & clipBit) !== 0, 'setScene sets G4_CLIP trait for per-material clipPlanes before frame 0');
  assert.ok((r._pipes.traits & clipBit) !== 0, 'pipes.traits includes G4_CLIP before frame 0');
  assert.equal([...r._pipes._leanMods.keys()].filter((k) => k.startsWith('pbr:')).length, leanPbrBefore, 'frame-0 per-material clipPlanes skips unclipped lean direct PBR shader');
  assert.ok(r._pipes.small.has(r._pipes._key('pODirect', r._world.traits)), 'clipped pODirect compiled synchronously during setScene before frame 0');

  // (c) _draw forwards { pick: true, pickLayout } and format='r32uint' to point/sprite/ribbon drawers
  const seen = [];
  const stubDrawer = (tag) => ({ drawItem(_p, _it, _s, _w, _dr, a, b, c, d) { seen.push({ tag, args: [a, b, c, d] }); return 1; } });
  r._pointCloud = stubDrawer('pt'); r._sprites = stubDrawer('sp'); r._ribbons = stubDrawer('rib');
  const pkLayout = r._pipes.layouts.pk;
  const fakePass = { setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {}, setPipeline() {}, drawIndexed() {} };
  r._draw(fakePass, [
    { n: 1, pipe: 'pPoint', isPoint: true, mesh: { count: 4 }, r: { material: { look: {} } } },
    { n: 1, pipe: 'pSprite', isSprite: true, mesh: { count: 4 }, r: { material: { look: { billboard: true } } } },
    { n: 1, pipe: 'pLine', mesh: { count: 4 }, r: { material: { look: { lineWidth: 3 } } } },
  ], false, null, false, { pick: true, pickLayout: pkLayout, depthFormat: 'depth32float', sampleCount: 1 });
  assert.equal(seen.length, 3, '_draw dispatches pPoint, pSprite, and pLine to drawers in pick mode');
  assert.equal(seen[0].args[0], 'r32uint'); assert.equal(seen[0].args[2].pick, true); assert.equal(seen[0].args[2].pickLayout, pkLayout);
  assert.equal(seen[1].args[0], 'r32uint'); assert.equal(seen[1].args[2].pick, true); assert.equal(seen[1].args[2].pickLayout, pkLayout);
  assert.equal(seen[2].args[1], 'r32uint'); assert.equal(seen[2].args[3].pick, true); assert.equal(seen[2].args[3].pickLayout, pkLayout);

  r.dispose();
});
