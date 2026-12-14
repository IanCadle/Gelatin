// Every bind group layout and pipeline of the WebGPU renderer. A pipeline is compiled when something first needs it.
import { VERTEX_STRIDE_BYTES } from '../core/index.mjs';
import { extractFieldUniforms } from './field-uniforms.mjs';
import { traitConstants } from './pbr-include.mjs';
import {
  SHADOW_WGSL, SHADOW_SKINNED_WGSL, SHADOW_SCATTER_RANGE_WGSL, SKY_WGSL, PBR_MESH_WGSL, PBR_MESH_SKINNED_WGSL, PBR_SCATTER_WGSL,
  WATER_WGSL, GLASS_WGSL, GLASS_SKINNED_WGSL, CLUSTER_LIGHTS_WGSL, CULL_COMPUTE_WGSL, DEPTH_RESOLVE_WGSL, SSAO_GEN_WGSL, SSAO_BLUR_WGSL,
  SSR_WGSL, TAA_WGSL, BLOOM_WGSL, COMPOSITE_AGX_WGSL, PICK_MESH_WGSL, PICK_SKINNED_WGSL, PICK_SCATTER_WGSL, buildCustomFieldPbrWgsl,
} from './shaders.mjs';

const VB_STD = Object.freeze({
  arrayStride: VERTEX_STRIDE_BYTES, stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x2' },
    { shaderLocation: 3, offset: 32, format: 'float32x4' },
  ],
});
const colorUv = (shaderLocation) => Object.freeze({
  arrayStride: 12, stepMode: 'vertex',
  attributes: [{ shaderLocation, offset: 0, format: 'unorm8x4' }, { shaderLocation: shaderLocation + 1, offset: 4, format: 'float32x2' }],
});
const VB_SKIN = Object.freeze({
  arrayStride: 24, stepMode: 'vertex',
  attributes: [
    { shaderLocation: 4, offset: 0, format: 'uint16x4' },
    { shaderLocation: 5, offset: 8, format: 'float32x4' },
  ],
});

export const BLEND = {
  additive: { color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } },
  alpha: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
  premultiplied: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
};

function createLayouts(device) {
  const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F, C = GPUShaderStage.COMPUTE;
  const bU = { buffer: { type: 'uniform' } }, bR = { buffer: { type: 'read-only-storage' } }, bS = { buffer: { type: 'storage' } };
  const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } }, tA = { texture: { sampleType: 'float', viewDimension: '2d-array' } };
  const d2 = { texture: { sampleType: 'depth', viewDimension: '2d' } }, dA = { texture: { sampleType: 'depth', viewDimension: '2d-array' } };
  const dM = { texture: { sampleType: 'depth', viewDimension: '2d', multisampled: true } };
  const sF = { sampler: { type: 'filtering' } }, sC = { sampler: { type: 'comparison' } };
  const mk = (l) => device.createBindGroupLayout({ entries: l.map(([visibility, sp], binding) => ({ binding, visibility, ...sp })) });
  return {
    frameOnly: mk([[VF, bU]]),
    sky: mk([[VF, bU], [F, t2], [F, sF]]),
    sh: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [V, bU], [V, bU], [F, tA], [F, bR]]),
    mainScene: mk([
      [VF, bU], [VF, bR], [F, tA], [F, tA], [F, tA], [F, sF], [F, dA], [F, sC],
      [F, bR], [F, bR], [F, bR], [F, t2], [F, t2], [F, sF],
      [F, tA], [F, tA], [F, tA], [F, bR], [F, bU], [F, dA],
    ]),
    tr: mk([
      [VF, bU], [VF, bR], [F, t2], [F, d2], [F, sF], [F, dA], [F, sC], [F, t2], [F, sF],
      [F, bR], [F, bR], [F, bR], [F, tA], [F, tA], [F, sF], [F, tA], [F, tA], [F, bR], [F, bU], [F, dA],
    ]),
    mi: mk([[V, bR]]), ms: mk([[V, bR], [V, bR], [V, bR], [V, bU]]), sc: mk([[V, bR], [V, bR]]), ss: mk([[V, bR], [V, bU]]),
    fUni: mk([[F, bU]]),
    cl: mk([[C, bU], [C, bR], [C, bS], [C, bS]]), dr: mk([[F, dM]]),
    sg: mk([[F, bU], [F, d2], [F, t2], [F, sF]]), sb: mk([[F, bU], [F, t2], [F, d2], [F, bU], [F, sF]]),
    ssr: mk([[F, bU], [F, t2], [F, d2], [F, sF]]),
    taa: mk([[F, bU], [F, t2], [F, t2], [F, d2], [F, t2], [F, sF]]),
    bl: mk([[F, bU], [F, t2], [F, sF]]), cp: mk([[F, bU], [F, t2], [F, t2], [F, sF], [F, t2], [F, t2]]),
    pk: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [F, tA], [F, bR]]),
  };
}

/** Name -> a function that describes the pipeline. CW: mirrored objects. S: skinned. Sc: scatter. C: cutout. D: both sides, without holes. Tr: see-through. DS: both sides. */
function describePipelines(device, layouts, msaa, swapFormat) {
  const d = device, samples = { count: msaa };
  const vb1 = [VB_STD], vbC = [VB_STD, colorUv(4)], vbSC = [VB_STD, VB_SKIN, colorUv(6)];
  const mods = new Map(), mod = (code) => { let m = mods.get(code); if (!m) { m = d.createShaderModule({ code }); mods.set(code, m); } return m; };
  const pl = (...l) => d.createPipelineLayout({ bindGroupLayouts: l }), b = layouts;
  const plSh = pl(b.sh, b.mi), plShS = pl(b.sh, b.ms), plShSc = pl(b.sh, b.ss);
  const plP = pl(b.mainScene, b.mi), plPS = pl(b.mainScene, b.ms), plPSc = pl(b.mainScene, b.sc);
  const plTr = pl(b.tr, b.mi), plTrS = pl(b.tr, b.ms), plBl = pl(b.bl), plCl = pl(b.cl);
  const plPk = pl(b.pk, b.mi), plPkS = pl(b.pk, b.ms), plPkSc = pl(b.pk, b.sc);

  const dsSh = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 };
  const dsM = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' };
  const dsR = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' };
  const dsEq = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' };
  const dsA = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' };
  const hdr = [{ format: 'rgba16float' }], hdrBl = [{ format: 'rgba16float', blend: BLEND.alpha }], pkT = [{ format: 'r32uint' }];
  const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
  const upB = { color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' } };
  const rp = (layout, code, vs, fs, o = {}) => () => ({
    layout, vertex: { module: mod(code), entryPoint: vs, buffers: o.vb ?? [] },
    ...(fs ? { fragment: { module: mod(code), entryPoint: fs, targets: o.t ?? hdr } } : {}),
    // An indexed draw of a strip is only valid when the pipeline names the type of the indices.
    primitive: { topology: o.top ?? 'triangle-list', cullMode: o.c ?? 'none', frontFace: o.ff ?? 'ccw', ...(o.top === 'line-strip' ? { stripIndexFormat: 'uint32' } : {}) },
    ...(o.ds ? { depthStencil: o.ds } : {}), ...(o.m ? { multisample: samples } : {}),
  });
  const cp = (layout, code, entryPoint) => () => ({ _c: 1, layout, compute: { module: mod(code), entryPoint } });

  return {
    shO: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', null, { vb: vbC, c: 'back', ds: dsSh }),
    shOCW: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', null, { vb: vbC, c: 'back', ff: 'cw', ds: dsSh }),
    shC: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', 'fs_shadow_cutout', { vb: vbC, t: [], ds: dsSh }),
    shD: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', null, { vb: vbC, ds: dsSh }),
    shSO: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, c: 'back', ds: dsSh }),
    shSOCW: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, c: 'back', ff: 'cw', ds: dsSh }),
    shSC: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', 'fs_shadow_cutout', { vb: vbSC, t: [], ds: dsSh }),
    shSD: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, ds: dsSh }),
    shScO: rp(plShSc, SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', null, { vb: vbC, c: 'back', ds: dsSh }),
    shScC: rp(plShSc, SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', 'fs_shadow_cutout', { vb: vbC, t: [], ds: dsSh }),
    shScD: rp(plShSc, SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', null, { vb: vbC, ds: dsSh }),
    sky: rp(pl(b.sky), SKY_WGSL, 'vs_sky', 'fs_sky', { ds: dsEq, m: 1 }),
    pO: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, c: 'back', ds: dsM, m: 1 }),
    pOCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
    pC: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_cutout', { vb: vbC, ds: dsM, m: 1 }),
    pD: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, ds: dsM, m: 1 }),
    pCCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_cutout', { vb: vbC, ff: 'cw', ds: dsM, m: 1 }),
    pDCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, ff: 'cw', ds: dsM, m: 1 }),
    pTr: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, c: 'back', t: hdrBl, ds: dsR, m: 1 }),
    pTrCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, c: 'back', ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
    pTrDS: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, t: hdrBl, ds: dsR, m: 1 }),
    pTrDSCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
    pSO: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ds: dsM, m: 1 }),
    pSOCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
    pSC: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_cutout', { vb: vbSC, ds: dsM, m: 1 }),
    pSD: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ds: dsM, m: 1 }),
    pSCCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_cutout', { vb: vbSC, ff: 'cw', ds: dsM, m: 1 }),
    pSDCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ff: 'cw', ds: dsM, m: 1 }),
    pSTr: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', t: hdrBl, ds: dsR, m: 1 }),
    pSTrCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
    pSTrDS: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, t: hdrBl, ds: dsR, m: 1 }),
    pSTrDSCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, ff: 'cw', t: hdrBl, ds: dsR, m: 1 }),
    pScO: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vbC, c: 'back', ds: dsM, m: 1 }),
    pScC: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr_cutout', { vb: vbC, ds: dsM, m: 1 }),
    pScD: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vbC, ds: dsM, m: 1 }),
    pLine: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'line-list', ds: dsM, m: 1 }),
    pLineStrip: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'line-strip', ds: dsM, m: 1 }),
    pPoint: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'point-list', ds: dsM, m: 1 }),
    w: rp(plTr, WATER_WGSL, 'vs_water', 'fs_water', { vb: vb1, ds: dsM, m: 1 }),
    gB: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
    gBCW: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
    gF: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ds: dsR, m: 1 }),
    gFCW: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ff: 'cw', ds: dsR, m: 1 }),
    gSB: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
    gSBCW: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
    gSF: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ds: dsR, m: 1 }),
    gSFCW: rp(plTrS, GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ff: 'cw', ds: dsR, m: 1 }),
    cull: cp(plCl, CULL_COMPUTE_WGSL, 'cs_cull_scatter'),
    cl: cp(plCl, CLUSTER_LIGHTS_WGSL, 'cs_cluster_lights'),
    dRes: rp(pl(b.dr), DEPTH_RESOLVE_WGSL, 'vs_resolve_depth', 'fs_resolve_depth', { t: [], ds: dsA }),
    sGen: rp(pl(b.sg), SSAO_GEN_WGSL, 'vs_post', 'fs_ssao_gen'),
    sBlr: rp(pl(b.sb), SSAO_BLUR_WGSL, 'vs_post', 'fs_ssao_blur'),
    ssr: rp(pl(b.ssr), SSR_WGSL, 'vs_post', 'fs_ssr'),
    taa: rp(pl(b.taa), TAA_WGSL, 'vs_post', 'fs_taa'),
    bBr: rp(plBl, BLOOM_WGSL, 'vs_post', 'fs_bloom_bright'),
    bDn: rp(plBl, BLOOM_WGSL, 'vs_post', 'fs_bloom_down'),
    bUp: rp(plBl, BLOOM_WGSL, 'vs_post', 'fs_bloom_up', { t: [{ format: 'rgba16float', blend: upB }] }),
    comp: rp(pl(b.cp), COMPOSITE_AGX_WGSL, 'vs_post', 'fs_composite', { t: [{ format: swapFormat }] }),
    pk: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', t: pkT, ds: dsM }),
    pkCW: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', ff: 'cw', t: pkT, ds: dsM }),
    pkC: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick_cutout', { vb: vbC, t: pkT, ds: dsM }),
    pkS: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', t: pkT, ds: dsM }),
    pkSCW: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', ff: 'cw', t: pkT, ds: dsM }),
    pkSC: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick_cutout', { vb: vbSC, t: pkT, ds: dsM }),
    pkScO: rp(plPkSc, PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick', { vb: vbC, c: 'back', t: pkT, ds: dsM }),
    pkScC: rp(plPkSc, PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick_cutout', { vb: vbC, t: pkT, ds: dsM }),
  };
}

/** Compile errors of `module` and of everything since the matching pushErrorScope, as one text, or null. */
export async function shaderProblem(device, module) {
  const [error, info] = await Promise.all([device.popErrorScope?.() ?? null, module?.getCompilationInfo?.().catch(() => null) ?? null]);
  const lines = (info?.messages ?? []).filter((m) => m.type === 'error').map((m) => `L${m.lineNum}:${m.linePos} ${m.message}`);
  return lines.length ? lines.join('; ') : error ? error.message || 'WGSL validation error' : null;
}

/** Let the material shader read its uniforms from a buffer, 16 bytes each, instead of the defaults written into it. */
function withLiveUniforms(wgsl, fields) {
  if (!fields.length) return wgsl;
  const read = { f32: '.x', vec2: '.xy', vec3: '.xyz', vec4: '', bool: '.x>0.5' };
  return `${wgsl.replace(/\bfn\s+g4_default_uniforms\b/, 'fn g4_declared_uniforms')}
@group(2)@binding(0)var<uniform>u_g4f:array<vec4f,${fields.length}>;
fn g4_default_uniforms()->G4FieldUniforms{return G4FieldUniforms(${fields.map((f, k) => `u_g4f[${k}]${read[f.type]}`).join(',')});}`;
}

export class Pipelines {
  /** `onReady` runs when a pipeline that a frame can use has been compiled. */
  constructor(device, { msaa, swapFormat, onReady = () => {} }) {
    this.device = device; this.onReady = onReady; this.msaa = msaa; this.swapFormat = swapFormat;
    this.layouts = createLayouts(device); this.described = describePipelines(device, this.layouts, msaa, swapFormat);
    this.ready = new Map(); this.building = new Map(); this.small = new Map(); this.traits = -1; // -1: everything
    this.composites = new Map(); this.fields = new Map(); this.ownerOf = new Map();
  }

  /** Compile these in the background. Rejects when one fails, after saying so. */
  ensure(names) {
    return Promise.all(names.filter((k) => !this.ready.has(k)).map((k) => {
      let p = this.building.get(k);
      if (!p) {
        const { _c: compute, ...desc } = this.described[k]();
        p = (compute ? this.device.createComputePipelineAsync(desc) : this.device.createRenderPipelineAsync(desc)).then((made) => {
          this.ready.set(k, made); this.building.delete(k); this.onReady();
        }, async (e) => {
          // It stays in `building`, so it is not tried again in every frame.
          const own = this.ownerOf.get(k);
          if (own) { await own.ready; own.fail(e.message); } else console.error(`[Gelatin4] The shader "${k}" does not compile, so what it draws is left out: ${e.message}`);
          throw e;
        });
        this.building.set(k, p);
      }
      return p;
    })).then(() => undefined);
  }

  /** The same for what can be left out of a frame: never rejects. */
  start(names) { return Promise.all(names.map((k) => this.ensure([k]).catch(() => { /* ensure() has said so */ }))).then(() => undefined); }

  /** The pipeline called `k`, or null while it is on its way or when it is broken: leave the draw out then. */
  use(k) {
    const p = this.ready.get(k);
    if (p) return this.trimmed(k, p, this.described[k]);
    if (!this.building.has(k)) this.start([k]);
    return null;
  }

  /**
   * `full` with only what the scene uses of the surface shader (`traits`), or `full` itself until that has been compiled. `name` is
   * its own, and `describe()` says how `full` was made.
   */
  trimmed(name, full, describe) {
    const id = `${name} ${this.traits}`, known = this.small.get(id);
    if (known) return known;
    this.small.set(id, full);
    const desc = describe();
    if (this.traits === -1 || !/^fs_(pbr|sky|meshlet)/.test(desc.fragment?.entryPoint)) return full;
    this.building.set(id, this.device.createRenderPipelineAsync({ ...desc, fragment: { ...desc.fragment, constants: traitConstants(this.traits) } })
      .then((made) => { this.small.set(id, made); this.onReady(); }, (e) => console.warn(`[Gelatin4] The short version of the shader "${name}" does not compile, so the full one stays in use: ${e.message}`))
      .finally(() => this.building.delete(id)));
    return full;
  }

  /** Resolves when nothing is being compiled any more. */
  async idle() { while (this.building.size) { const now = [...this.building.values()]; await Promise.allSettled(now); if (now.length === this.building.size) return; } }

  /** The pipeline called `k` for a step that no frame can do without. Compiled on the spot when it is not there yet. */
  get(k) {
    let p = this.ready.get(k);
    if (!p) { p = this.device.createRenderPipeline(this.described[k]()); this.ready.set(k, p); }
    return p;
  }

  /** The last pass, for a target that is not the canvas. */
  composite(format) {
    if (!format || format === this.swapFormat) return this.get('comp');
    let p = this.composites.get(format);
    if (!p) {
      const desc = this.described.comp();
      p = this.device.createRenderPipeline({ ...desc, fragment: { ...desc.fragment, targets: [{ format }] } });
      this.composites.set(format, p);
    }
    return p;
  }

  /**
   * A defineMaterial() shader for 'mesh', 'skinned' or 'scatter': `name(variant)` is what its pipelines are called. Null when it is
   * broken. It is checked in the background; `onBroken` runs when that fails, and from then on the answer is null.
   */
  // ponytail: kept for as long as the renderer lives; drop unused ones if a page ever makes thousands of different shaders.
  field(graph, mode, label, onBroken) {
    const id = `${mode}:${graph.hash ?? graph.wgsl}`, known = this.fields.get(id);
    if (known) return known.broken ? null : known;
    const made = {
      broken: false, ready: null, name: (variant) => `${id} ${variant}`,
      fail(why) { if (made.broken) return; made.broken = true; console.error(`[Gelatin4] The shader of material "${label}" does not compile, so it is drawn without it: ${why}`); onBroken(); },
    };
    this.fields.set(id, made);
    const d = this.device, l = this.layouts, fields = extractFieldUniforms(graph);
    d.pushErrorScope?.('validation');
    const module = d.createShaderModule({ code: buildCustomFieldPbrWgsl(withLiveUniforms(graph.wgsl, fields), mode, { ast: graph.ast }) });
    made.ready = shaderProblem(d, module).then((why) => { if (why) made.fail(why); });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [l.mainScene, { mesh: l.mi, skinned: l.ms, scatter: l.sc }[mode], ...(fields.length ? [l.fUni] : [])] });
    const like = this.described[{ mesh: 'pO', skinned: 'pSO', scatter: 'pScO' }[mode]], hdr = { format: 'rgba16float' }, see = { ...hdr, blend: BLEND.alpha };
    for (const [variant, entryPoint, target, depthWriteEnabled, cullMode] of [
      ['opaque', 'fs_pbr', hdr, true, 'back'], ['cutout', 'fs_pbr', hdr, true, 'none'], ['blend', 'fs_pbr_blend', see, false, 'back'], ['blendDS', 'fs_pbr_blend', see, false, 'none'],
    ]) for (const [suffix, frontFace] of [['', 'ccw'], ['CW', 'cw']]) {
      const k = made.name(variant + suffix);
      this.ownerOf.set(k, made);
      this.described[k] = () => {
        const base = like();
        return {
          ...base, layout, vertex: { ...base.vertex, module }, fragment: { module, entryPoint, targets: [target] },
          primitive: { topology: 'triangle-list', cullMode, frontFace }, depthStencil: { ...base.depthStencil, depthWriteEnabled },
        };
      };
    }
    return made;
  }
}
