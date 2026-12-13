// @gelatin/engine/gpu/renderer — WebGpuCinemaRenderer
// Reversed-Z 4x MSAA HDR Cinema Render Graph in 100% baseline WebGPU 1.0 (zero optional features, zero COOP/COEP).

import {
  VERTEX_STRIDE_FLOATS,
  VERTEX_STRIDE_BYTES,
  RENDER_INSTANCE_BYTES,
  COMPACT_SCATTER_BYTES,
  vec3,
  mat4,
  computeBounds,
  packSceneV2,
  packCompactScatter,
} from '../core/index.mjs';

import { bakeProceduralMaterialArrays, resolveTextureLayer } from './pbr-baker.mjs';

import {
  FRAME_UNIFORM_BYTES,
  MATERIAL_GPU_BYTES,
  CULL_UNIFORM_BYTES,
  BLOOM_UNIFORM_BYTES,
  SSAO_BLUR_UNIFORM_BYTES,
  SKIN_META_BYTES,
  AOV_MODES,
  ENV_MODES,
  SHADOW_WGSL,
  SHADOW_SKINNED_WGSL,
  SHADOW_SCATTER_WGSL,
  SKY_WGSL,
  PBR_MESH_WGSL,
  PBR_MESH_SKINNED_WGSL,
  PBR_SCATTER_WGSL,
  WATER_WGSL,
  GLASS_WGSL,
  CULL_COMPUTE_WGSL,
  DEPTH_RESOLVE_WGSL,
  SSAO_GEN_WGSL,
  SSAO_BLUR_WGSL,
  BLOOM_WGSL,
  COMPOSITE_AGX_WGSL,
  PICK_MESH_WGSL,
  PICK_SKINNED_WGSL,
  PICK_SCATTER_WGSL,
  buildCustomFieldPbrWgsl,
} from './shaders.mjs';

const DEFAULT_SHADOW_MAP_SIZE = 1536;
const MAX_LIGHTS = 8;
const SKIN_VERTEX_BYTES = 24;

const VERTEX_BUFFER_LAYOUT = Object.freeze({
  arrayStride: VERTEX_STRIDE_BYTES,
  stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x2' },
    { shaderLocation: 3, offset: 32, format: 'float32x4' },
  ],
});

const SKIN_VERTEX_BUFFER_LAYOUT = Object.freeze({
  arrayStride: SKIN_VERTEX_BYTES,
  stepMode: 'vertex',
  attributes: [
    { shaderLocation: 4, offset: 0, format: 'uint16x4' },
    { shaderLocation: 5, offset: 8, format: 'float32x4' },
  ],
});

const srgbToLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const clampV = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

export function parseColorLinear(input, fallback = [0.75, 0.75, 0.75], allowHdr = false) {
  if (input == null) return fallback;
  if (typeof input === 'object' && input.length >= 3) {
    let r = input[0] ?? fallback[0], g = input[1] ?? fallback[1], b = input[2] ?? fallback[2];
    if (!allowHdr && (r > 1.01 || g > 1.01 || b > 1.01)) {
      r = srgbToLin(clampV(r, 0, 255) / 255);
      g = srgbToLin(clampV(g, 0, 255) / 255);
      b = srgbToLin(clampV(b, 0, 255) / 255);
    }
    return [r, g, b];
  }
  if (typeof input === 'number' && Number.isFinite(input)) {
    return [srgbToLin(((input >> 16) & 255) / 255), srgbToLin(((input >> 8) & 255) / 255), srgbToLin((input & 255) / 255)];
  }
  if (typeof input === 'string') {
    let s = input.trim();
    if (s.charCodeAt(0) === 35) s = s.slice(1);
    if (s.length === 3) {
      return [srgbToLin(parseInt(s[0] + s[0], 16) / 255), srgbToLin(parseInt(s[1] + s[1], 16) / 255), srgbToLin(parseInt(s[2] + s[2], 16) / 255)];
    }
    if (s.length >= 6) {
      return [srgbToLin(parseInt(s.slice(0, 2), 16) / 255), srgbToLin(parseInt(s.slice(2, 4), 16) / 255), srgbToLin(parseInt(s.slice(4, 6), 16) / 255)];
    }
  }
  return fallback;
}

// Zero-allocation hot-path color writer into Float32Array staging buffer
function writeColorFast(input, out, i, dr, dg, db, allowHdr) {
  if (input == null) { out[i] = dr; out[i + 1] = dg; out[i + 2] = db; return; }
  if (typeof input === 'object' && input.length >= 3) {
    const r = input[0], g = input[1], b = input[2];
    if (allowHdr || (r <= 1.01 && g <= 1.01 && b <= 1.01)) {
      out[i] = r; out[i + 1] = g; out[i + 2] = b; return;
    }
    out[i] = srgbToLin(clampV(r, 0, 255) * (1 / 255));
    out[i + 1] = srgbToLin(clampV(g, 0, 255) * (1 / 255));
    out[i + 2] = srgbToLin(clampV(b, 0, 255) * (1 / 255));
    return;
  }
  if (typeof input === 'number' && Number.isFinite(input)) {
    out[i] = srgbToLin(((input >> 16) & 255) * (1 / 255));
    out[i + 1] = srgbToLin(((input >> 8) & 255) * (1 / 255));
    out[i + 2] = srgbToLin((input & 255) * (1 / 255));
    return;
  }
  const c = parseColorLinear(input, [dr, dg, db], allowHdr);
  out[i] = c[0]; out[i + 1] = c[1]; out[i + 2] = c[2];
}

function resolveAnisoMode(mode) {
  if (!mode) return 0;
  if (typeof mode === 'number') return mode;
  const s = mode === 'radial' || mode === 'sunburst' || mode === 'lathe' || mode === 'cylindrical' || mode === 'ring' ? mode : String(mode).toLowerCase();
  if (s === 'radial' || s === 'sunburst') return 1;
  if (s === 'lathe' || s === 'cylindrical' || s === 'ring') return 2;
  return 0;
}

/**
 * Packs a Material descriptor into 40 floats (160 B) matching WGSL MaterialGpu.
 * Zero heap allocations on array/TypedArray fast paths (< 0.2 ms / 1,000 updates).
 */
export function packMaterialGpu(desc, out, o = 0, customLayerMap = null) {
  const m = desc || {};
  writeColorFast(m.baseColor ?? m.color ?? m.albedo, out, o, 0.78, 0.78, 0.78, false);
  const r0 = out[o], g0 = out[o + 1], b0 = out[o + 2];
  out[o + 3] = clampV(m.roughness ?? 0.55, 0.02, 1.0);

  out[o + 4] = clampV(m.metallic ?? m.metalness ?? 0.0, 0.0, 1.0);
  out[o + 5] = clampV(m.clearcoat ?? 0.0, 0.0, 1.0);
  out[o + 6] = clampV(m.clearcoatRoughness ?? 0.08, 0.02, 1.0);
  const ior = m.ior ?? 1.5;
  out[o + 7] = ior < 1.0 ? 1.0 : ior;

  const em = m.emissive;
  if (em != null) writeColorFast(em, out, o + 8, 0, 0, 0, true);
  else { out[o + 8] = 0; out[o + 9] = 0; out[o + 10] = 0; }
  out[o + 11] = m.emissiveIntensity ?? m.emissiveStrength ?? (em != null ? 1.0 : 0.0);

  out[o + 12] = resolveTextureLayer(m.texture ?? m.textureLayer ?? m.pbrLayer ?? m.layer, customLayerMap);
  out[o + 13] = m.uvScale ?? m.tiling ?? 1.0;
  const tri = m.triplanar;
  out[o + 14] = typeof tri === 'boolean' ? (tri ? 1.0 : 0.0) : (m.triplanarWeight ?? tri ?? 0.0);
  out[o + 15] = m.normalStrength ?? m.bumpStrength ?? 1.0;

  out[o + 16] = m.edgeWear ?? m.edgeWearStrength ?? m.curvatureWear ?? 0.30;
  out[o + 17] = m.cavityDarken ?? m.cavityStrength ?? m.cavityAO ?? 0.60;
  out[o + 18] = m.edgeWearRoughDelta ?? -0.16;
  out[o + 19] = m.aoStrength ?? 0.85;

  writeColorFast(m.edgeWearColor ?? m.wearColor, out, o + 20, Math.min(1, r0 * 1.32 + 0.1), Math.min(1, g0 * 1.32 + 0.1), Math.min(1, b0 * 1.32 + 0.1), false);
  out[o + 23] = clampV(m.anisotropy ?? 0.0, -0.95, 0.95);

  out[o + 24] = resolveAnisoMode(m.anisoMode ?? m.brushedMode ?? 0);
  out[o + 25] = m.anisoAngle ?? m.anisoAngleRad ?? 0.0;
  out[o + 26] = m.shorelineWetness ?? m.wetness ?? 0.0;
  out[o + 27] = m.moss ?? m.mossTop ?? m.mossAmount ?? 0.0;

  const trans = clampV(m.transmission ?? 0.0, 0.0, 1.0);
  out[o + 28] = trans;
  out[o + 29] = Math.max(0.001, m.thickness ?? 0.05);
  out[o + 30] = clampV(m.dispersion ?? (trans > 0.1 ? 0.025 : 0.0), 0.0, 0.18);
  out[o + 31] = clampV(m.alphaCutoff ?? 0.0, 0.0, 1.0);

  const abs = m.absorption ?? m.beerLambert;
  if (abs != null) writeColorFast(abs, out, o + 32, 0, 0, 0, true);
  else if (trans > 0.1) { out[o + 32] = 0.05; out[o + 33] = 0.025; out[o + 34] = 0.02; }
  else { out[o + 32] = 0; out[o + 33] = 0; out[o + 34] = 0; }
  out[o + 35] = clampV(m.sss ?? m.sssWrap ?? m.subsurface ?? 0.0, 0.0, 1.0);

  out[o + 36] = m.wind ?? m.windAmp ?? 0.0;
  out[o + 37] = m.windFreq ?? 1.25;
  out[o + 38] = m.doubleSided ? 1.0 : 0.0;
  out[o + 39] = m.flags ?? 0.0;
  return out;
}

function sunDirFromAngles(elevDeg, azimDeg) {
  const e = elevDeg * (Math.PI / 180), a = azimDeg * (Math.PI / 180), ce = Math.cos(e);
  return vec3.normalize([ce * Math.sin(a), Math.sin(e), ce * Math.cos(a)]);
}

const DEFAULT_STUDIO_SOFTBOXES = [
  { dir: [0.22, 0.92, 0.32], color: [1.0, 0.98, 0.95], intensity: 3.4, width: 0.34 },
  { dir: [-0.82, 0.38, -0.42], color: [0.76, 0.88, 1.0], intensity: 2.6, width: 0.22 },
  { dir: [0.78, 0.26, -0.56], color: [1.0, 0.88, 0.74], intensity: 1.8, width: 0.30 },
];

export const ENVIRONMENT_PRESETS = Object.freeze({
  coastal: {
    mode: ENV_MODES.coastal, sunElevation: 28, sunAzimuth: 42,
    sunColor: [1.0, 0.90, 0.74], sunIntensity: 4.2, ambientIntensity: 0.95,
    skyZenith: [0.065, 0.22, 0.56], skyHorizon: [0.58, 0.74, 0.88], groundColor: [0.10, 0.16, 0.22],
    cloudCoverage: 0.42, fogDensity: 0.0022, fogHeightFalloff: 0.035,
    waterLevel: 0.0, windSpeed: 8.5, windDir: [0.85, 0.52],
    exposure: 1.08, bloomStrength: 0.22, bloomThreshold: 1.15, vignette: 0.10, shadowStrength: 1.0,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  dusk: {
    mode: ENV_MODES.dusk, sunElevation: 6.5, sunAzimuth: 245,
    sunColor: [1.0, 0.46, 0.18], sunIntensity: 3.1, ambientIntensity: 0.72,
    skyZenith: [0.045, 0.075, 0.22], skyHorizon: [0.88, 0.42, 0.22], groundColor: [0.05, 0.07, 0.12],
    cloudCoverage: 0.52, fogDensity: 0.0036, fogHeightFalloff: 0.04,
    waterLevel: 0.0, windSpeed: 10.5, windDir: [0.78, 0.62],
    exposure: 1.12, bloomStrength: 0.30, bloomThreshold: 1.0, vignette: 0.14, shadowStrength: 0.95,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  dawn: {
    mode: ENV_MODES.dawn, sunElevation: 11, sunAzimuth: 85,
    sunColor: [1.0, 0.68, 0.44], sunIntensity: 3.4, ambientIntensity: 0.85,
    skyZenith: [0.09, 0.18, 0.42], skyHorizon: [0.86, 0.62, 0.54], groundColor: [0.09, 0.12, 0.16],
    cloudCoverage: 0.38, fogDensity: 0.0032, fogHeightFalloff: 0.045,
    waterLevel: 0.0, windSpeed: 6.0, windDir: [0.86, 0.50],
    exposure: 1.08, bloomStrength: 0.24, bloomThreshold: 1.05, vignette: 0.11, shadowStrength: 0.95,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  night: {
    mode: ENV_MODES.night, sunElevation: 32, sunAzimuth: 210,
    sunColor: [0.46, 0.62, 0.92], sunIntensity: 0.65, ambientIntensity: 0.36,
    skyZenith: [0.008, 0.016, 0.048], skyHorizon: [0.032, 0.055, 0.11], groundColor: [0.01, 0.02, 0.04],
    cloudCoverage: 0.28, fogDensity: 0.0028, fogHeightFalloff: 0.035,
    waterLevel: 0.0, windSpeed: 7.5, windDir: [0.82, 0.57],
    exposure: 1.25, bloomStrength: 0.34, bloomThreshold: 0.85, vignette: 0.16, shadowStrength: 0.85,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  alpine: {
    mode: ENV_MODES.alpine, sunElevation: 42, sunAzimuth: 135,
    sunColor: [1.0, 0.96, 0.90], sunIntensity: 4.8, ambientIntensity: 1.05,
    skyZenith: [0.04, 0.16, 0.52], skyHorizon: [0.56, 0.78, 0.96], groundColor: [0.16, 0.18, 0.20],
    cloudCoverage: 0.25, fogDensity: 0.0014, fogHeightFalloff: 0.025,
    waterLevel: 0.0, windSpeed: 6.5, windDir: [0.90, 0.43],
    exposure: 1.02, bloomStrength: 0.18, bloomThreshold: 1.25, vignette: 0.08, shadowStrength: 1.0,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  studio: {
    mode: ENV_MODES.studio, sunElevation: 55, sunAzimuth: 35,
    sunColor: [1.0, 0.98, 0.95], sunIntensity: 1.65, ambientIntensity: 0.85,
    skyZenith: [0.02, 0.024, 0.032], skyHorizon: [0.048, 0.055, 0.072], groundColor: [0.015, 0.018, 0.024],
    cloudCoverage: 0.0, fogDensity: 0.0, fogHeightFalloff: 0.01,
    waterLevel: -1000.0, windSpeed: 0.0, windDir: [1.0, 0.0],
    exposure: 1.15, bloomStrength: 0.22, bloomThreshold: 1.15, vignette: 0.12, shadowStrength: 0.85,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
});

const BLEND_PRESETS = {
  additive: { color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } },
  alpha: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
  premultiplied: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
};
const resolveBlendState = (b) => (!b || b === 'none' ? undefined : typeof b === 'object' ? b : BLEND_PRESETS[b]);

export function extractReversedZFrustumPlanes(vp, out) {
  const r0x = vp[0], r0y = vp[4], r0z = vp[8], r0w = vp[12];
  const r1x = vp[1], r1y = vp[5], r1z = vp[9], r1w = vp[13];
  const r2x = vp[2], r2y = vp[6], r2z = vp[10], r2w = vp[14];
  const r3x = vp[3], r3y = vp[7], r3z = vp[11], r3w = vp[15];
  const wp = (i, a, b, c, d) => {
    const inv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out[o] = a * inv; out[o + 1] = b * inv; out[o + 2] = c * inv; out[o + 3] = d * inv;
  };
  wp(0, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w);
  wp(1, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w);
  wp(2, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w);
  wp(3, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w);
  wp(4, r2x, r2y, r2z, r2w);
  wp(5, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w);
}

const destroyAll = (list) => { for (const x of list) { try { x?.destroy?.(); } catch {} } };

export class WebGpuCinemaRenderer {
  constructor(opts = {}) {
    this.opts = opts;
    this.canvas = this.context = this.adapter = this.device = this.pbrBaker = null;
    this.swapFormat = 'bgra8unorm';
    this.width = this.height = 1;
    this.initialized = this.disposed = false;

    this._msaa = (opts.antialias === false || opts.msaa === 1) ? 1 : 4;
    this._ssaoEnabled = opts.ssao !== false;
    this._ssgiEnabled = opts.ssgi !== false;
    this._shadowSize = clampV(Number(opts.shadowSize) || DEFAULT_SHADOW_MAP_SIZE, 512, 2048);
    this._lastCamera = null;

    this._hdrMsaaTex = this._hdrMsaaView = this._hdrTex = this._hdrView = null;
    this._opaqueCopyTex = this._opaqueCopyView = this._depthTex = this._depthView = null;
    this._opaqueDepthCopyTex = this._opaqueDepthCopyView = this._shadowTex = this._shadowArrayView = null;
    this._shadowLayerViews = [null, null];
    this._ssaoW = this._ssaoH = this._bloomW0 = this._bloomH0 = this._bloomW1 = this._bloomH1 = this._bloomW2 = this._bloomH2 = 1;
    this._ssaoTexA = this._ssaoViewA = this._ssaoTexB = this._ssaoViewB = null;
    this._bloomTex0 = this._bloomView0 = this._bloomTex1 = this._bloomView1 = this._bloomTex2 = this._bloomView2 = null;
    this._pickTex = this._pickView = this._pickDepthTex = this._pickDepthView = this._pickReadbackBuf = null;

    this._linearRepeatSampler = this._linearClampSampler = this._shadowCmpSampler = null;
    this._frameBuffer = this._cascadeUniformBuf = this._ssaoBlurUniformBuf = this._bloomUniformBuf = null;
    this._vertexBuffer = this._indexBuffer = this._instanceBuffer = this._materialBuffer = null;
    this._dummyInstanceBuffer = this._dummyScatterBuffer = this._dummyVisibleBuffer = null;
    this._dummyJointBuffer = this._dummyMorphBuffer = this._dummySkinMetaBuffer = null;
    this._skinVertexBuffer = this._skinJointBuffer = this._morphDeltaBuffer = this._skinMetaBuffer = null;

    this._skins = [];
    this._morphMetaByObject = new Map();
    this._customFieldPipelines = new Map();
    this._materialCache = [];
    this._meshSlices = [];
    this._opaqueDraws = [];
    this._cutoutDraws = [];
    this._skinnedOpaqueDraws = [];
    this._skinnedCutoutDraws = [];
    this._customFieldBatches = [];
    this._waterDraws = [];
    this._glassDraws = [];
    this._allPickDraws = [];
    this._skinnedPickDraws = [];
    this._scatterLayers = [];
    this._objectCenters = [];
    this._pickIdToObjectId = new Map();
    this._pickIdToIndex = new Map();
    this._shadowBounds = { center: [0, 0, 0], radius: 35.0 };

    this._customComputePasses = new Map();
    this._customRenderPasses = new Map();
    this._bgl = {};
    this._pl = {};
    this._pipelines = {};
    this._bg = {};

    this._env = { ...ENVIRONMENT_PRESETS.coastal, sunDir: sunDirFromAngles(28, 42) };
    this._lights = [];
    this._aovMode = AOV_MODES.beauty;
    this._frameIndex = this._lastTime = 0;

    this._frameBuf = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._frameF32 = new Float32Array(this._frameBuf);
    this._frameU32 = new Uint32Array(this._frameBuf);
    this._matStage = new Float32Array(MATERIAL_GPU_BYTES / 4);
    this._matRowStage = new Float32Array(12);
    this._cullBuf = new ArrayBuffer(CULL_UNIFORM_BYTES);
    this._cullF32 = new Float32Array(this._cullBuf);
    this._cullU32 = new Uint32Array(this._cullBuf);
    this._bloomStage = new ArrayBuffer(5 * 256);
    this._ssaoBlurStage = new ArrayBuffer(2 * 256);
    this._morphWeightStage = new Float32Array(4);
    this._viewMat = new Float32Array(16);
    this._projMat = new Float32Array(16);
    this._vpMat = new Float32Array(16);
    this._invVpMat = new Float32Array(16);
    this._shadowView = new Float32Array(16);
    this._shadowProj = new Float32Array(16);
    this._shadowVp0 = new Float32Array(16);
    this._shadowVp1 = new Float32Array(16);
    this._frustumPlanes = new Float32Array(24);
    this._tmpMat4 = new Float32Array(16);

    this._frameTimes = new Float32Array(60);
    this._frameTimeCursor = this._frameTimeCount = this._lastFrameStamp = 0;
    this._cullReadbackPending = false;
    this._vramBytes = this._sceneVramBytes = this._rtVramBytes = this._pbrVramBytes = 0;
    this._telemetry = {
      backend: 'webgpu', fps: 0, frameMsP50: 0, frameMsP95: 0, cpuSubmitMs: 0,
      drawCalls: 0, triangles: 0, totalInstances: 0, culledInstances: 0, customPasses: 0,
      vramEstimateMB: 0, aovMode: 'beauty', msaa: this._msaa, ssao: this._ssaoEnabled,
      ssgi: this._ssgiEnabled, shadowCascades: 2,
    };
  }

  _buf(size, usage, data) {
    const b = this.device.createBuffer({ size, usage });
    if (data) this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  _tex(w, h, format, usage, sampleCount = 1, layers = 1) {
    return this.device.createTexture({ size: [w, h, layers], format, sampleCount, usage });
  }

  _bgOf(layout, resources) {
    return this.device.createBindGroup({
      layout,
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });
  }

  capabilities() {
    return {
      backend: 'webgpu', instancing: true, shadows: true, shadowCascades: 2,
      shadowSize: this._shadowSize, msaa: this._msaa, ssao: this._ssaoEnabled,
      ssgi: this._ssgiEnabled, computePasses: true, skinning: true,
      liveFieldMaterials: true, aovModes: Object.keys(AOV_MODES),
    };
  }

  async init(canvas, opts = {}) {
    if (this.initialized) return this._initInfo;
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU is not available in this browser/environment (navigator.gpu missing).');
    }
    this.canvas = canvas;
    this.opts = { ...this.opts, ...opts };
    this._msaa = (this.opts.antialias === false || this.opts.msaa === 1) ? 1 : 4;
    this._ssaoEnabled = this.opts.ssao !== false;
    this._ssgiEnabled = this.opts.ssgi !== false;
    this._shadowSize = clampV(Number(this.opts.shadowSize) || DEFAULT_SHADOW_MAP_SIZE, 512, 2048);
    this._telemetry.msaa = this._msaa;
    this._telemetry.ssao = this._ssaoEnabled;
    this._telemetry.ssgi = this._ssgiEnabled;

    this.adapter = (await navigator.gpu.requestAdapter({ powerPreference: this.opts.powerPreference ?? 'high-performance' })) ?? (await navigator.gpu.requestAdapter());
    if (!this.adapter) throw new Error('Failed to acquire a WebGPU GPUAdapter.');

    // 100% Baseline WebGPU 1.0: ZERO optional features requested
    this.device = await this.adapter.requestDevice({});
    this.device.lost.then((info) => {
      if (!this.disposed) {
        console.warn('[Gelatin4 WebGpuCinemaRenderer] GPUDevice lost:', info.reason, info.message);
        this.opts.onDeviceLost?.(info);
      }
    });

    this.context = canvas.getContext('webgpu');
    if (!this.context) throw new Error('Failed to obtain WebGPU canvas context.');
    this.swapFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.swapFormat, alphaMode: this.opts.alphaMode ?? 'opaque' });

    this.pbrBaker = await bakeProceduralMaterialArrays(this.device, this.opts.extraFieldMaterials ?? []);
    this._pbrVramBytes = Math.round(3 * 512 * 512 * 4 * 1.334 * this.pbrBaker.layerCount);

    const d = this.device;
    const UNIF = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const STOR = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this._linearRepeatSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 });
    this._linearClampSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this._shadowCmpSampler = d.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    this._frameBuffer = this._buf(FRAME_UNIFORM_BYTES, UNIF);
    const cascData = new ArrayBuffer(512);
    new Uint32Array(cascData, 256, 1)[0] = 1;
    this._cascadeUniformBuf = this._buf(512, UNIF, cascData);
    this._ssaoBlurUniformBuf = this._buf(512, UNIF);
    this._bloomUniformBuf = this._buf(5 * 256, UNIF);

    this._dummyInstanceBuffer = this._buf(RENDER_INSTANCE_BYTES, STOR);
    this._dummyScatterBuffer = this._buf(COMPACT_SCATTER_BYTES, STOR);
    this._dummyVisibleBuffer = this._buf(16, STOR);
    this._dummyJointBuffer = this._buf(64, STOR, mat4.identity());
    this._dummyMorphBuffer = this._buf(32, STOR);
    this._dummySkinMetaBuffer = this._buf(SKIN_META_BYTES, UNIF);

    packMaterialGpu({}, this._matStage, 0, this.pbrBaker.customLayerMap);
    this._materialBuffer = this._buf(MATERIAL_GPU_BYTES, STOR, this._matStage);
    this._materialCache = [{}];

    this._shadowTex = this._tex(this._shadowSize, this._shadowSize, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, 2);
    this._shadowArrayView = this._shadowTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 2 });
    this._shadowLayerViews = [
      this._shadowTex.createView({ dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1 }),
      this._shadowTex.createView({ dimension: '2d', baseArrayLayer: 1, arrayLayerCount: 1 }),
    ];

    this._createBindGroupLayouts();
    await this._createPipelinesAsync();

    this.resize(Math.max(1, opts.width ?? canvas.width ?? canvas.clientWidth ?? 1280), Math.max(1, opts.height ?? canvas.height ?? canvas.clientHeight ?? 720));
    this.initialized = true;
    this._updateVramEstimate();
    this._initInfo = {
      backend: 'webgpu', swapFormat: this.swapFormat, bakeTimeMs: this.pbrBaker.bakeTimeMs,
      materialLayers: this.pbrBaker.layerCount, msaa: this._msaa, ssao: this._ssaoEnabled,
      ssgi: this._ssgiEnabled, shadowCascades: 2, adapterInfo: this.adapter.info ?? null,
    };
    return this._initInfo;
  }

  _createBindGroupLayouts() {
    const d = this.device;
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F, C = GPUShaderStage.COMPUTE;
    const bU = { buffer: { type: 'uniform' } };
    const bR = { buffer: { type: 'read-only-storage' } };
    const bS = { buffer: { type: 'storage' } };
    const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } };
    const tA = { texture: { sampleType: 'float', viewDimension: '2d-array' } };
    const d2 = { texture: { sampleType: 'depth', viewDimension: '2d' } };
    const dA = { texture: { sampleType: 'depth', viewDimension: '2d-array' } };
    const dM = { texture: { sampleType: 'depth', viewDimension: '2d', multisampled: true } };
    const sF = { sampler: { type: 'filtering' } };
    const sC = { sampler: { type: 'comparison' } };
    const mk = (list) => d.createBindGroupLayout({ entries: list.map(([visibility, spec], binding) => ({ binding, visibility, ...spec })) });

    this._bgl = {
      frameOnly: mk([[VF, bU]]),
      shadowScene: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [V, bU]]),
      mainScene: mk([[VF, bU], [VF, bR], [F, tA], [F, tA], [F, tA], [F, sF], [F, dA], [F, sC]]),
      transparentScene: mk([[VF, bU], [VF, bR], [F, t2], [F, d2], [F, sF], [F, dA], [F, sC]]),
      meshInst: mk([[V, bR]]),
      meshSkinnedInst: mk([[V, bR], [V, bR], [V, bR], [V, bU]]),
      scatterShadowInst: mk([[V, bR]]),
      scatterMainInst: mk([[V, bR], [V, bR]]),
      cull: mk([[C, bU], [C, bR], [C, bS], [C, bS]]),
      depthResolve: mk([[F, dM]]),
      ssaoGen: mk([[F, bU], [F, d2], [F, t2], [F, sF]]),
      ssaoBlur: mk([[F, bU], [F, t2], [F, d2], [F, bU], [F, sF]]),
      bloom: mk([[F, bU], [F, t2], [F, sF]]),
      composite: mk([[F, bU], [F, t2], [F, t2], [F, sF], [F, t2]]),
      pickScene: mk([[VF, bU], [VF, bR]]),
    };
  }

  async _createPipelinesAsync() {
    const d = this.device;
    const msaa = { count: this._msaa };
    const vb1 = [VERTEX_BUFFER_LAYOUT];
    const vbSkin = [VERTEX_BUFFER_LAYOUT, SKIN_VERTEX_BUFFER_LAYOUT];
    const mod = (code) => d.createShaderModule({ code });
    const pl = (...bgls) => d.createPipelineLayout({ bindGroupLayouts: bgls });
    const b = this._bgl;

    const mShadow = mod(SHADOW_WGSL), mShadowSk = mod(SHADOW_SKINNED_WGSL), mShadowSc = mod(SHADOW_SCATTER_WGSL);
    const mSky = mod(SKY_WGSL), mPbr = mod(PBR_MESH_WGSL), mPbrSk = mod(PBR_MESH_SKINNED_WGSL), mPbrSc = mod(PBR_SCATTER_WGSL);
    const mWater = mod(WATER_WGSL), mGlass = mod(GLASS_WGSL), mCull = mod(CULL_COMPUTE_WGSL);
    const mDepthRes = mod(DEPTH_RESOLVE_WGSL), mSsaoGen = mod(SSAO_GEN_WGSL), mSsaoBlur = mod(SSAO_BLUR_WGSL);
    const mBloom = mod(BLOOM_WGSL), mComp = mod(COMPOSITE_AGX_WGSL);
    const mPick = mod(PICK_MESH_WGSL), mPickSk = mod(PICK_SKINNED_WGSL), mPickSc = mod(PICK_SCATTER_WGSL);

    const plShadow = pl(b.shadowScene, b.meshInst), plShadowSk = pl(b.shadowScene, b.meshSkinnedInst), plShadowSc = pl(b.shadowScene, b.scatterShadowInst);
    const plPbr = pl(b.mainScene, b.meshInst), plPbrSk = pl(b.mainScene, b.meshSkinnedInst), plPbrSc = pl(b.mainScene, b.scatterMainInst);
    const plTrans = pl(b.transparentScene, b.meshInst), plBloom = pl(b.bloom);
    this._pl = { pbrMesh: plPbr, pbrSkinned: plPbrSk };

    const dsShadow = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 };
    const dsMain = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' };
    const dsRead = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' };
    const dsAlways = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' };
    const hdrT = [{ format: 'rgba16float' }];
    const pickT = [{ format: 'r32uint' }];
    const addBlend = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
    const upBlend = { color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' } };

    const rp = (layout, module, vs, fs, opt = {}) => d.createRenderPipelineAsync({
      layout,
      vertex: { module, entryPoint: vs, buffers: opt.vb ?? [] },
      ...(fs ? { fragment: { module, entryPoint: fs, targets: opt.targets ?? hdrT } } : {}),
      primitive: { topology: 'triangle-list', cullMode: opt.cull ?? 'none', frontFace: 'ccw' },
      ...(opt.ds ? { depthStencil: opt.ds } : {}),
      ...(opt.msaa ? { multisample: msaa } : {}),
    });

    const [
      shadowMeshOpaque, shadowMeshCutout, shadowMeshSkinnedOpaque, shadowMeshSkinnedCutout,
      shadowScatterOpaque, shadowScatterCutout,
      sky, pbrMeshOpaque, pbrMeshCutout, pbrMeshSkinnedOpaque, pbrMeshSkinnedCutout,
      pbrScatterOpaque, pbrScatterCutout, water, glassBack, glassFront,
      cullScatter, depthResolve, ssaoGen, ssaoBlur, bloomBright, bloomDown, bloomUp, composite,
      pickMesh, pickMeshSkinned, pickScatter,
    ] = await Promise.all([
      rp(plShadow, mShadow, 'vs_shadow_mesh', null, { vb: vb1, cull: 'back', ds: dsShadow }),
      rp(plShadow, mShadow, 'vs_shadow_mesh', 'fs_shadow_cutout', { vb: vb1, targets: [], ds: dsShadow }),
      rp(plShadowSk, mShadowSk, 'vs_shadow_mesh_skinned', null, { vb: vbSkin, cull: 'back', ds: dsShadow }),
      rp(plShadowSk, mShadowSk, 'vs_shadow_mesh_skinned', 'fs_shadow_cutout', { vb: vbSkin, targets: [], ds: dsShadow }),
      rp(plShadowSc, mShadowSc, 'vs_shadow_scatter', null, { vb: vb1, cull: 'back', ds: dsShadow }),
      rp(plShadowSc, mShadowSc, 'vs_shadow_scatter', 'fs_shadow_cutout', { vb: vb1, targets: [], ds: dsShadow }),
      rp(pl(b.frameOnly), mSky, 'vs_sky', 'fs_sky', { ds: dsRead, msaa: 1 }),
      rp(plPbr, mPbr, 'vs_pbr_mesh', 'fs_pbr', { vb: vb1, cull: 'back', ds: dsMain, msaa: 1 }),
      rp(plPbr, mPbr, 'vs_pbr_mesh', 'fs_pbr', { vb: vb1, ds: dsMain, msaa: 1 }),
      rp(plPbrSk, mPbrSk, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSkin, cull: 'back', ds: dsMain, msaa: 1 }),
      rp(plPbrSk, mPbrSk, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSkin, ds: dsMain, msaa: 1 }),
      rp(plPbrSc, mPbrSc, 'vs_pbr_scatter', 'fs_pbr', { vb: vb1, cull: 'back', ds: dsMain, msaa: 1 }),
      rp(plPbrSc, mPbrSc, 'vs_pbr_scatter', 'fs_pbr', { vb: vb1, ds: dsMain, msaa: 1 }),
      rp(plTrans, mWater, 'vs_water', 'fs_water', { vb: vb1, ds: dsMain, msaa: 1 }),
      rp(plTrans, mGlass, 'vs_glass', 'fs_glass_back', { vb: vb1, cull: 'front', targets: [{ format: 'rgba16float', blend: addBlend }], ds: dsRead, msaa: 1 }),
      rp(plTrans, mGlass, 'vs_glass', 'fs_glass_front', { vb: vb1, cull: 'back', ds: dsRead, msaa: 1 }),
      d.createComputePipelineAsync({ layout: pl(b.cull), compute: { module: mCull, entryPoint: 'cs_cull_scatter' } }),
      rp(pl(b.depthResolve), mDepthRes, 'vs_resolve_depth', 'fs_resolve_depth', { targets: [], ds: dsAlways }),
      rp(pl(b.ssaoGen), mSsaoGen, 'vs_ssao', 'fs_ssao_gen'),
      rp(pl(b.ssaoBlur), mSsaoBlur, 'vs_ssao_blur', 'fs_ssao_blur'),
      rp(plBloom, mBloom, 'vs_post', 'fs_bloom_bright'),
      rp(plBloom, mBloom, 'vs_post', 'fs_bloom_down'),
      rp(plBloom, mBloom, 'vs_post', 'fs_bloom_up', { targets: [{ format: 'rgba16float', blend: upBlend }] }),
      rp(pl(b.composite), mComp, 'vs_composite', 'fs_composite', { targets: [{ format: this.swapFormat }] }),
      rp(pl(b.pickScene, b.meshInst), mPick, 'vs_pick_mesh', 'fs_pick', { vb: vb1, targets: pickT, ds: dsMain }),
      rp(pl(b.pickScene, b.meshSkinnedInst), mPickSk, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSkin, targets: pickT, ds: dsMain }),
      rp(pl(b.pickScene, b.scatterMainInst), mPickSc, 'vs_pick_scatter', 'fs_pick', { vb: vb1, targets: pickT, ds: dsMain }),
    ]);

    this._pipelines = {
      shadowMeshOpaque, shadowMeshCutout, shadowMeshSkinnedOpaque, shadowMeshSkinnedCutout,
      shadowScatterOpaque, shadowScatterCutout, sky, pbrMeshOpaque, pbrMeshCutout,
      pbrMeshSkinnedOpaque, pbrMeshSkinnedCutout, pbrScatterOpaque, pbrScatterCutout,
      water, glassBack, glassFront, cullScatter, depthResolve, ssaoGen, ssaoBlur,
      bloomBright, bloomDown, bloomUp, composite, pickMesh, pickMeshSkinned, pickScatter,
    };
  }

  _getOrCompileFieldPipeline(fieldGraph, isSkinned = false) {
    if (!this.device || !fieldGraph?.wgsl) return null;
    const key = `${isSkinned ? 's:' : 'm:'}${this._msaa}:${fieldGraph.hash || fieldGraph.wgsl}`;
    if (this._customFieldPipelines.has(key)) return this._customFieldPipelines.get(key);
    try {
      const module = this.device.createShaderModule({ code: buildCustomFieldPbrWgsl(fieldGraph.wgsl, isSkinned) });
      const layout = isSkinned ? this._pl.pbrSkinned : this._pl.pbrMesh;
      const buffers = isSkinned ? [VERTEX_BUFFER_LAYOUT, SKIN_VERTEX_BUFFER_LAYOUT] : [VERTEX_BUFFER_LAYOUT];
      const vertex = { module, entryPoint: isSkinned ? 'vs_pbr_mesh_skinned' : 'vs_pbr_mesh', buffers };
      const fragment = { module, entryPoint: 'fs_pbr', targets: [{ format: 'rgba16float' }] };
      const depthStencil = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' };
      const multisample = { count: this._msaa };
      const pair = {
        opaque: this.device.createRenderPipeline({ layout, vertex, fragment, primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' }, depthStencil, multisample }),
        cutout: this.device.createRenderPipeline({ layout, vertex, fragment, primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' }, depthStencil, multisample }),
      };
      this._customFieldPipelines.set(key, pair);
      return pair;
    } catch (err) {
      console.warn('[Gelatin4 WebGpuCinemaRenderer] Live defineMaterial() shader failed; falling back to standard PBR.', err);
      this._customFieldPipelines.set(key, null);
      return null;
    }
  }

  _rebuildStaticBindGroups() {
    if (!this.device || !this._hdrView) return;
    const b = this._bgl, f = { buffer: this._frameBuffer }, m = { buffer: this._materialBuffer };
    const inst = { buffer: this._instanceBuffer ?? this._dummyInstanceBuffer };
    const mkBloom = (slot, view) => this._bgOf(b.bloom, [{ buffer: this._bloomUniformBuf, offset: slot * 256, size: BLOOM_UNIFORM_BYTES }, view, this._linearClampSampler]);

    this._bg = {
      frameOnly: this._bgOf(b.frameOnly, [f]),
      shadowScene0: this._bgOf(b.shadowScene, [f, m, this.pbrBaker.albedoView, this._linearRepeatSampler, { buffer: this._cascadeUniformBuf, offset: 0, size: 16 }]),
      shadowScene1: this._bgOf(b.shadowScene, [f, m, this.pbrBaker.albedoView, this._linearRepeatSampler, { buffer: this._cascadeUniformBuf, offset: 256, size: 16 }]),
      mainScene: this._bgOf(b.mainScene, [f, m, this.pbrBaker.albedoView, this.pbrBaker.normalView, this.pbrBaker.ormView, this._linearRepeatSampler, this._shadowArrayView, this._shadowCmpSampler]),
      transparentScene: this._bgOf(b.transparentScene, [f, m, this._opaqueCopyView, this._opaqueDepthCopyView, this._linearClampSampler, this._shadowArrayView, this._shadowCmpSampler]),
      meshInst: this._bgOf(b.meshInst, [inst]),
      pickScene: this._bgOf(b.pickScene, [f, m]),
      depthResolve: this._msaa > 1 ? this._bgOf(b.depthResolve, [this._depthView]) : null,
      ssaoGenOpaque: this._bgOf(b.ssaoGen, [f, this._opaqueDepthCopyView, this._opaqueCopyView, this._linearClampSampler]),
      ssaoGenHdr: this._bgOf(b.ssaoGen, [f, this._opaqueDepthCopyView, this._hdrView, this._linearClampSampler]),
      ssaoBlurH: this._bgOf(b.ssaoBlur, [f, this._ssaoViewA, this._opaqueDepthCopyView, { buffer: this._ssaoBlurUniformBuf, offset: 0, size: SSAO_BLUR_UNIFORM_BYTES }, this._linearClampSampler]),
      ssaoBlurV: this._bgOf(b.ssaoBlur, [f, this._ssaoViewB, this._opaqueDepthCopyView, { buffer: this._ssaoBlurUniformBuf, offset: 256, size: SSAO_BLUR_UNIFORM_BYTES }, this._linearClampSampler]),
      bloomBright: mkBloom(0, this._hdrView),
      bloomDown0: mkBloom(1, this._bloomView0),
      bloomDown1: mkBloom(2, this._bloomView1),
      bloomUp1: mkBloom(3, this._bloomView2),
      bloomUp0: mkBloom(4, this._bloomView1),
      composite: this._bgOf(b.composite, [f, this._hdrView, this._bloomView0, this._linearClampSampler, this._ssaoViewA]),
    };
  }

  resize(width, height) {
    const w = Math.max(1, Math.floor(width)), h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height && this._hdrTex) return;
    this.width = w; this.height = h;
    if (this.canvas) { if (this.canvas.width !== w) this.canvas.width = w; if (this.canvas.height !== h) this.canvas.height = h; }
    if (!this.device) return;

    this._destroyRenderTargets();
    const RT = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING;
    const CS = GPUTextureUsage.COPY_SRC, CD = GPUTextureUsage.COPY_DST;

    if (this._msaa > 1) {
      this._hdrMsaaTex = this._tex(w, h, 'rgba16float', RT, this._msaa);
      this._hdrMsaaView = this._hdrMsaaTex.createView();
    }
    this._hdrTex = this._tex(w, h, 'rgba16float', RT | TB | CS | CD);
    this._hdrView = this._hdrTex.createView();
    this._opaqueCopyTex = this._tex(w, h, 'rgba16float', RT | TB | CD);
    this._opaqueCopyView = this._opaqueCopyTex.createView();
    this._depthTex = this._tex(w, h, 'depth32float', RT | TB | (this._msaa === 1 ? CS : 0), this._msaa);
    this._depthView = this._depthTex.createView();
    this._opaqueDepthCopyTex = this._tex(w, h, 'depth32float', RT | TB | CD);
    this._opaqueDepthCopyView = this._opaqueDepthCopyTex.createView();

    this._ssaoW = Math.max(1, w >> 1); this._ssaoH = Math.max(1, h >> 1);
    this._ssaoTexA = this._tex(this._ssaoW, this._ssaoH, 'rgba16float', RT | TB | CD);
    this._ssaoViewA = this._ssaoTexA.createView();
    this._ssaoTexB = this._tex(this._ssaoW, this._ssaoH, 'rgba16float', RT | TB | CD);
    this._ssaoViewB = this._ssaoTexB.createView();

    this._bloomW0 = Math.max(1, w >> 1); this._bloomH0 = Math.max(1, h >> 1);
    this._bloomW1 = Math.max(1, w >> 2); this._bloomH1 = Math.max(1, h >> 2);
    this._bloomW2 = Math.max(1, w >> 3); this._bloomH2 = Math.max(1, h >> 3);
    this._bloomTex0 = this._tex(this._bloomW0, this._bloomH0, 'rgba16float', RT | TB);
    this._bloomView0 = this._bloomTex0.createView();
    this._bloomTex1 = this._tex(this._bloomW1, this._bloomH1, 'rgba16float', RT | TB);
    this._bloomView1 = this._bloomTex1.createView();
    this._bloomTex2 = this._tex(this._bloomW2, this._bloomH2, 'rgba16float', RT | TB);
    this._bloomView2 = this._bloomTex2.createView();

    this._writePostUniforms();
    this._rtVramBytes =
      (this._msaa > 1 ? w * h * 8 * this._msaa : 0) + w * h * (4 * this._msaa + 20) +
      (this._bloomW0 * this._bloomH0 + this._bloomW1 * this._bloomH1 + this._bloomW2 * this._bloomH2) * 8 +
      this._ssaoW * this._ssaoH * 16 + this._shadowSize * this._shadowSize * 8;
    this._rebuildStaticBindGroups();
    this._updateVramEstimate();
  }

  _writePostUniforms() {
    if (!this.device) return;
    const thresh = this._env.bloomThreshold ?? 1.15;
    const slots = [
      [1 / this.width, 1 / this.height, 1.0],
      [1 / this._bloomW0, 1 / this._bloomH0, 1.0],
      [1 / this._bloomW1, 1 / this._bloomH1, 1.0],
      [1 / this._bloomW2, 1 / this._bloomH2, 0.75],
      [1 / this._bloomW1, 1 / this._bloomH1, 0.75],
    ];
    for (let i = 0; i < 5; i++) {
      const f = new Float32Array(this._bloomStage, i * 256, 8);
      f[0] = slots[i][0]; f[1] = slots[i][1]; f[2] = 0; f[3] = 0;
      f[4] = thresh; f[5] = 0.55; f[6] = slots[i][2]; f[7] = 0;
    }
    this.device.queue.writeBuffer(this._bloomUniformBuf, 0, this._bloomStage);
    new Float32Array(this._ssaoBlurStage, 0, 4).set([1 / this._ssaoW, 0, 0, 0]);
    new Float32Array(this._ssaoBlurStage, 256, 4).set([0, 1 / this._ssaoH, 0, 0]);
    this.device.queue.writeBuffer(this._ssaoBlurUniformBuf, 0, this._ssaoBlurStage);
  }

  _destroyRenderTargets() {
    destroyAll([
      this._hdrMsaaTex, this._hdrTex, this._opaqueCopyTex, this._depthTex, this._opaqueDepthCopyTex,
      this._ssaoTexA, this._ssaoTexB, this._bloomTex0, this._bloomTex1, this._bloomTex2,
      this._pickTex, this._pickDepthTex,
    ]);
    this._hdrMsaaTex = this._hdrTex = this._opaqueCopyTex = this._depthTex = this._opaqueDepthCopyTex = null;
    this._ssaoTexA = this._ssaoTexB = this._bloomTex0 = this._bloomTex1 = this._bloomTex2 = this._pickTex = this._pickDepthTex = null;
  }

  _destroySceneBuffers() {
    destroyAll([
      this._vertexBuffer, this._indexBuffer, this._instanceBuffer,
      this._skinVertexBuffer, this._skinJointBuffer, this._morphDeltaBuffer, this._skinMetaBuffer,
    ]);
    this._vertexBuffer = this._indexBuffer = this._instanceBuffer = null;
    this._skinVertexBuffer = this._skinJointBuffer = this._morphDeltaBuffer = this._skinMetaBuffer = null;
    for (const sl of this._scatterLayers) {
      destroyAll([sl.recordsBuf, sl.visibleBuf, sl.indirectBuf, sl.initArgsBuf, sl.cullUniformBuf, sl.readbackBuf]);
    }
    this._scatterLayers = []; this._skins = []; this._morphMetaByObject.clear();
    this._opaqueDraws = []; this._cutoutDraws = []; this._skinnedOpaqueDraws = []; this._skinnedCutoutDraws = [];
    this._customFieldBatches = []; this._waterDraws = []; this._glassDraws = [];
    this._allPickDraws = []; this._skinnedPickDraws = []; this._objectCenters = [];
    this._pickIdToObjectId.clear(); this._pickIdToIndex.clear();
  }

  setScene(scene) {
    if (!this.initialized || !this.device) throw new Error('WebGpuCinemaRenderer.setScene() called before init().');
    this._destroySceneBuffers();

    // 1. Resolve materials
    const rawMats = scene.materials, matList = [], matNameToIdx = new Map();
    if (Array.isArray(rawMats)) {
      for (let i = 0; i < rawMats.length; i++) {
        const m = rawMats[i] || {};
        matList.push({ ...m });
        if (m.id !== undefined) matNameToIdx.set(String(m.id), i);
        if (m.name !== undefined) matNameToIdx.set(String(m.name), i);
      }
    } else if (rawMats && typeof rawMats === 'object') {
      for (const [k, v] of Object.entries(rawMats)) {
        matNameToIdx.set(k, matList.length);
        matList.push({ ...(v || {}), id: v?.id ?? k });
      }
    }
    const resolveMatIndex = (ref, idx) => {
      if (typeof idx === 'number' && Number.isFinite(idx)) return idx;
      if (typeof ref === 'number' && Number.isFinite(ref)) return ref;
      if (typeof ref === 'string') return matNameToIdx.get(ref) ?? 0;
      if (ref && typeof ref === 'object') { matList.push({ ...ref }); return matList.length - 1; }
      return 0;
    };

    // 2. Pack or adopt scene geometry & instances
    let packed, rawObjects;
    if (scene.vertices && scene.indices && scene.instanceBuffer && scene.meshSlices) {
      packed = scene; rawObjects = scene.objects ?? null;
    } else {
      rawObjects = (scene.objects ?? scene.nodes ?? []).map((obj) => {
        if (!obj) return obj;
        const mi = resolveMatIndex(obj.material, obj.materialIndex);
        return mi === obj.materialIndex ? obj : { ...obj, materialIndex: mi };
      });
      packed = rawObjects.length > 0 ? packSceneV2(rawObjects) : {
        vertices: new Float32Array(0), indices: new Uint32Array(0),
        instanceBuffer: new ArrayBuffer(0), boundsBuffer: new ArrayBuffer(0), meshSlices: [],
      };
    }

    const inputScatter = (scene.scatterLayers ?? scene.scatter ?? []).map((l) =>
      l && l.materialIndex === undefined && l.material !== undefined ? { ...l, materialIndex: resolveMatIndex(l.material) } : l
    );

    if (matList.length === 0) matList.push({});
    this._materialCache = matList;
    const matData = new Float32Array(matList.length * (MATERIAL_GPU_BYTES / 4));
    for (let i = 0; i < matList.length; i++) packMaterialGpu(matList[i], matData, i * (MATERIAL_GPU_BYTES / 4), this.pbrBaker.customLayerMap);
    try { this._materialBuffer?.destroy(); } catch {}
    this._materialBuffer = this._buf(Math.max(MATERIAL_GPU_BYTES, matData.byteLength), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, matData);

    // 3. Build mega vertex/index buffers (+ scatter meshes)
    const scatterMeshMeta = [];
    let extraVerts = 0, extraIndices = 0;
    const baseVert0 = packed.vertices.length / VERTEX_STRIDE_FLOATS, baseIdx0 = packed.indices.length;
    for (const layer of inputScatter) {
      if (!layer?.mesh) continue;
      const m = layer.mesh, vc = m.vertexCount ?? (m.positions.length / 3), ic = m.indexCount ?? m.indices.length;
      scatterMeshMeta.push({ layer, baseVertex: baseVert0 + extraVerts, firstIndex: baseIdx0 + extraIndices, vertexCount: vc, indexCount: ic, bounds: m.bounds ?? computeBounds(m.positions) });
      extraVerts += vc; extraIndices += ic;
    }

    const totalVerts = baseVert0 + extraVerts, totalIndices = baseIdx0 + extraIndices;
    const megaVerts = new Float32Array(Math.max(1, totalVerts) * VERTEX_STRIDE_FLOATS);
    const megaIndices = new Uint32Array(Math.max(3, totalIndices));
    if (packed.vertices.length) megaVerts.set(packed.vertices, 0);
    if (packed.indices.length) megaIndices.set(packed.indices, 0);

    for (const sm of scatterMeshMeta) {
      const m = sm.layer.mesh, pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes;
      for (let v = 0; v < sm.vertexCount; v++) {
        const dst = (sm.baseVertex + v) * VERTEX_STRIDE_FLOATS;
        megaVerts[dst] = pos[v * 3]; megaVerts[dst + 1] = pos[v * 3 + 1]; megaVerts[dst + 2] = pos[v * 3 + 2];
        megaVerts[dst + 3] = nrm[v * 3]; megaVerts[dst + 4] = nrm[v * 3 + 1]; megaVerts[dst + 5] = nrm[v * 3 + 2];
        megaVerts[dst + 6] = uv ? uv[v * 2] : 0; megaVerts[dst + 7] = uv ? uv[v * 2 + 1] : 0;
        megaVerts[dst + 8] = attr ? attr[v * 4] : 0; megaVerts[dst + 9] = attr ? attr[v * 4 + 1] : 1;
        megaVerts[dst + 10] = attr ? attr[v * 4 + 2] : 0; megaVerts[dst + 11] = attr ? attr[v * 4 + 3] : 1;
      }
      megaIndices.set(m.indices, sm.firstIndex);
    }

    this._vertexBuffer = this._buf(megaVerts.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, megaVerts);
    this._indexBuffer = this._buf(megaIndices.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, megaIndices);

    const instCount = packed.instanceBuffer.byteLength / RENDER_INSTANCE_BYTES;
    if (instCount > 0) this._instanceBuffer = this._buf(packed.instanceBuffer.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, packed.instanceBuffer);

    this._meshSlices = packed.meshSlices;
    const instF32 = new Float32Array(packed.instanceBuffer), instU32 = new Uint32Array(packed.instanceBuffer);
    const boundsF32 = packed.boundsBuffer ? new Float32Array(packed.boundsBuffer) : null;

    // 3B. GPU Linear-Blend Skinning & Morph Targets
    const sliceMeshMap = new Map();
    let hasSkinOrMorph = false;
    if (rawObjects) {
      for (let i = 0; i < instCount; i++) {
        const m = rawObjects[i]?.mesh;
        if (!m) continue;
        const sid = instU32[i * 16 + 12];
        if (!sliceMeshMap.has(sid)) sliceMeshMap.set(sid, m);
        if (m.joints || m.morphTargets?.length) hasSkinOrMorph = true;
      }
    }

    let skinVramBytes = 0;
    const skinnedMetaSlots = [], skinnedSlotByObject = new Map();
    if (hasSkinOrMorph) {
      const skinVertBuf = new ArrayBuffer(Math.max(1, totalVerts) * SKIN_VERTEX_BYTES);
      const svU16 = new Uint16Array(skinVertBuf), svF32 = new Float32Array(skinVertBuf);
      const sliceMorphBase = new Map(), morphSlices = [];
      let totalMorphVec4s = 0;

      for (const [sid, m] of sliceMeshMap.entries()) {
        const sl = this._meshSlices[sid];
        if (!sl) continue;
        if (m.joints) {
          const j = m.joints, w = m.weights;
          for (let v = 0; v < sl.vertexCount; v++) {
            const gv = sl.baseVertex + v, uo = gv * 12, fo = gv * 6, j4 = v * 4;
            svU16[uo] = j[j4] ?? 0; svU16[uo + 1] = j[j4 + 1] ?? 0; svU16[uo + 2] = j[j4 + 2] ?? 0; svU16[uo + 3] = j[j4 + 3] ?? 0;
            svF32[fo + 2] = w ? (w[j4] ?? 0) : 1; svF32[fo + 3] = w ? (w[j4 + 1] ?? 0) : 0;
            svF32[fo + 4] = w ? (w[j4 + 2] ?? 0) : 0; svF32[fo + 5] = w ? (w[j4 + 3] ?? 0) : 0;
          }
        }
        if (m.morphTargets?.length) {
          const mc = Math.min(4, m.morphTargets.length);
          sliceMorphBase.set(sid, { count: mc, baseVec4: totalMorphVec4s });
          morphSlices.push({ sl, targets: m.morphTargets.slice(0, mc), baseVec4: totalMorphVec4s });
          totalMorphVec4s += mc * sl.vertexCount * 2;
        }
      }

      this._skinVertexBuffer = this._buf(skinVertBuf.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, skinVertBuf);
      skinVramBytes += skinVertBuf.byteLength;

      if (totalMorphVec4s > 0) {
        const mf = new Float32Array(totalMorphVec4s * 4);
        for (const ms of morphSlices) {
          const vc = ms.sl.vertexCount;
          for (let t = 0; t < ms.targets.length; t++) {
            const tgt = ms.targets[t], dp = tgt?.positions ?? tgt, dn = tgt?.normals;
            for (let v = 0; v < vc; v++) {
              const dst = (ms.baseVec4 + (t * vc + v) * 2) * 4;
              if (dp) { mf[dst] = dp[v * 3] ?? 0; mf[dst + 1] = dp[v * 3 + 1] ?? 0; mf[dst + 2] = dp[v * 3 + 2] ?? 0; }
              if (dn) { mf[dst + 4] = dn[v * 3] ?? 0; mf[dst + 5] = dn[v * 3 + 1] ?? 0; mf[dst + 6] = dn[v * 3 + 2] ?? 0; }
            }
          }
        }
        this._morphDeltaBuffer = this._buf(mf.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, mf);
        skinVramBytes += mf.byteLength;
      }

      const rawSkins = scene.skins?.length ? scene.skins : [{ jointMatrices: new Float32Array(64 * 16) }];
      let totalJointBytes = 0;
      const skinSpecs = rawSkins.map((sk) => {
        const src = sk?.jointMatrices ?? (ArrayBuffer.isView(sk) ? sk : null);
        const jointCount = Math.max(1, sk?.jointCount ?? (src ? Math.floor(src.length / 16) : 64));
        const byteLength = jointCount * 64, aligned = Math.ceil(byteLength / 256) * 256;
        const spec = { offsetBytes: totalJointBytes, jointCount, byteLength, src };
        totalJointBytes += aligned;
        return spec;
      });
      const jointData = new Float32Array(totalJointBytes / 4);
      for (const sp of skinSpecs) {
        const bf = sp.offsetBytes / 4;
        if (sp.src?.length) jointData.set(sp.src.subarray(0, Math.min(sp.src.length, sp.jointCount * 16)), bf);
        else for (let j = 0; j < sp.jointCount; j++) { const o = bf + j * 16; jointData[o] = jointData[o + 5] = jointData[o + 10] = jointData[o + 15] = 1; }
      }
      this._skinJointBuffer = this._buf(totalJointBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, jointData);
      this._skins = skinSpecs.map(({ offsetBytes, jointCount, byteLength }) => ({ offsetBytes, jointCount, byteLength }));
      skinVramBytes += totalJointBytes;

      for (let i = 0; i < instCount; i++) {
        const obj = rawObjects[i], m = obj?.mesh;
        if (!m || (!m.joints && !m.morphTargets?.length)) continue;
        const sid = instU32[i * 16 + 12], sl = this._meshSlices[sid];
        if (!sl) continue;
        const slotIdx = skinnedMetaSlots.length;
        const mInfo = sliceMorphBase.get(sid) ?? { count: 0, baseVec4: 0 };
        const mw = obj.morphWeights ?? [0, 0, 0, 0];
        skinnedMetaSlots.push({
          objectIndex: i, slotIdx, skinIdx: clampV(Number(obj.skinIndex ?? obj.skin ?? 0) | 0, 0, this._skins.length - 1),
          morphCount: mInfo.count, baseVertex: sl.baseVertex, vertexCount: sl.vertexCount, morphBase: mInfo.baseVec4,
          weights: [mw[0] ?? 0, mw[1] ?? 0, mw[2] ?? 0, mw[3] ?? 0],
        });
        skinnedSlotByObject.set(i, slotIdx);
      }
      if (skinnedMetaSlots.length) {
        const metaBytes = skinnedMetaSlots.length * 256, metaArr = new ArrayBuffer(metaBytes);
        for (const sl of skinnedMetaSlots) {
          new Float32Array(metaArr, sl.slotIdx * 256, 4).set(sl.weights);
          new Uint32Array(metaArr, sl.slotIdx * 256 + 16, 4).set([sl.morphCount, sl.baseVertex >>> 0, sl.vertexCount >>> 0, sl.morphBase >>> 0]);
          this._morphMetaByObject.set(sl.objectIndex, sl.slotIdx * 256);
        }
        this._skinMetaBuffer = this._buf(metaBytes, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, metaArr);
        skinVramBytes += metaBytes;
        const instBuf = this._instanceBuffer ?? this._dummyInstanceBuffer;
        const morphBuf = this._morphDeltaBuffer ?? this._dummyMorphBuffer;
        for (const sl of skinnedMetaSlots) {
          const sp = this._skins[sl.skinIdx];
          sl.bindGroup = this._bgOf(this._bgl.meshSkinnedInst, [
            { buffer: instBuf },
            { buffer: this._skinJointBuffer, offset: sp.offsetBytes, size: sp.byteLength },
            { buffer: morphBuf },
            { buffer: this._skinMetaBuffer, offset: sl.slotIdx * 256, size: SKIN_META_BYTES },
          ]);
        }
      }
    }

    // 4. Classify draws by layer, skinning, and live defineMaterial() custom field graphs
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity, totalTris = 0;
    const customBatchMap = new Map();

    for (let i = 0; i < instCount; i++) {
      const uo = i * 16, sliceId = instU32[uo + 12], matId = instU32[uo + 13], flags = instU32[uo + 14], pickId = instU32[uo + 15];
      const slice = this._meshSlices[sliceId];
      if (!slice) continue;
      const cx = boundsF32 ? boundsF32[i * 4] : instF32[uo + 3];
      const cy = boundsF32 ? boundsF32[i * 4 + 1] : instF32[uo + 7];
      const cz = boundsF32 ? boundsF32[i * 4 + 2] : instF32[uo + 11];
      const rad = boundsF32 ? Math.max(boundsF32[i * 4 + 3], 0.05) : 1.0;
      this._objectCenters[i] = [cx, cy, cz];
      this._pickIdToObjectId.set(pickId, rawObjects?.[i]?.id ?? `obj_${i}`);
      this._pickIdToIndex.set(pickId, i);
      if ((flags & 1) === 0) continue;

      const matDesc = this._materialCache[matId] ?? {};
      let effLayer = (flags >> 8) & 0xff;
      if (effLayer === 0 && (matDesc.transmission ?? 0) > 0.05) effLayer = 3;
      else if (effLayer === 0 && ((matDesc.alphaCutoff ?? 0) > 0.01 || matDesc.doubleSided)) effLayer = 1;

      const skinSlotIdx = skinnedSlotByObject.get(i), isSkinned = skinSlotIdx !== undefined;
      const drawRec = {
        objectIndex: i, sliceId, materialId: matId, firstIndex: slice.firstIndex, indexCount: slice.indexCount,
        baseVertex: slice.baseVertex, castShadow: (flags & 2) !== 0, pickId, dist2: 0,
        isSkinned, skinBg: isSkinned ? skinnedMetaSlots[skinSlotIdx].bindGroup : null,
      };
      (isSkinned ? this._skinnedPickDraws : this._allPickDraws).push(drawRec);
      totalTris += slice.indexCount / 3;

      const pushStd = () => (isSkinned ? (effLayer === 1 ? this._skinnedCutoutDraws : this._skinnedOpaqueDraws) : (effLayer === 1 ? this._cutoutDraws : this._opaqueDraws)).push(drawRec);
      if (effLayer === 2) this._waterDraws.push(drawRec);
      else if (effLayer === 3) this._glassDraws.push(drawRec);
      else if (matDesc.fieldGraph?.wgsl) {
        const pair = this._getOrCompileFieldPipeline(matDesc.fieldGraph, isSkinned);
        if (pair) {
          const isCutout = effLayer === 1, pipeline = isCutout ? pair.cutout : pair.opaque;
          let batch = customBatchMap.get(pipeline);
          if (!batch) { batch = { pipeline, isSkinned, isCutout, draws: [] }; customBatchMap.set(pipeline, batch); this._customFieldBatches.push(batch); }
          batch.draws.push(drawRec);
        } else pushStd();
      } else pushStd();

      if (drawRec.castShadow && effLayer !== 2) {
        minX = Math.min(minX, cx - rad); maxX = Math.max(maxX, cx + rad);
        minY = Math.min(minY, cy - rad); maxY = Math.max(maxY, cy + rad);
        minZ = Math.min(minZ, cz - rad); maxZ = Math.max(maxZ, cz + rad);
      }
    }

    // 5. Upload scatter layers
    let scatterTotalInstances = 0, scatterVram = 0;
    const S_CD = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    for (const sm of scatterMeshMeta) {
      const layer = sm.layer, raw = layer.records ?? layer.compact32 ?? layer.buffer;
      let recBuf;
      if (raw instanceof ArrayBuffer) recBuf = raw;
      else if (ArrayBuffer.isView(raw)) recBuf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
      else if (Array.isArray(raw)) recBuf = packCompactScatter(layer.materialIndex !== undefined ? raw.map((r) => (r.materialId === undefined ? { ...r, materialId: layer.materialIndex } : r)) : raw);
      else continue;

      const count = Math.floor(recBuf.byteLength / COMPACT_SCATTER_BYTES);
      if (count <= 0) continue;
      scatterTotalInstances += count;

      if (layer.castShadow !== false) {
        const rf = new Float32Array(recBuf), br = sm.bounds.radius || 1.0;
        for (let k = 0; k < count; k++) {
          const x = rf[k * 8], y = rf[k * 8 + 1], z = rf[k * 8 + 2], r = br * Math.abs(rf[k * 8 + 3]);
          minX = Math.min(minX, x - r); maxX = Math.max(maxX, x + r);
          minY = Math.min(minY, y - r); maxY = Math.max(maxY, y + r);
          minZ = Math.min(minZ, z - r); maxZ = Math.max(maxZ, z + r);
        }
      }

      const initArgs = new Int32Array([sm.indexCount, 0, sm.firstIndex, sm.baseVertex, 0]);
      const recordsBuf = this._buf(recBuf.byteLength, S_CD, recBuf);
      const visibleBuf = this._buf(count * 4, GPUBufferUsage.STORAGE);
      const initArgsBuf = this._buf(20, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, initArgs);
      const indirectBuf = this._buf(20, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, initArgs);
      const readbackBuf = this._buf(20, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const cullUniformBuf = this._buf(CULL_UNIFORM_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

      this._scatterLayers.push({
        id: `scatter_${layer.id ?? this._scatterLayers.length}`, count, indexCount: sm.indexCount,
        firstIndex: sm.firstIndex, baseVertex: sm.baseVertex, bounds: sm.bounds,
        maxDrawDist: layer.maxDrawDist ?? 0, castShadow: layer.castShadow !== false,
        isCutout: layer.layer === 'cutout' || Boolean(layer.alphaCutoff),
        recordsBuf, visibleBuf, initArgsBuf, indirectBuf, readbackBuf, cullUniformBuf,
        cullBg: this._bgOf(this._bgl.cull, [{ buffer: cullUniformBuf }, { buffer: recordsBuf }, { buffer: visibleBuf }, { buffer: indirectBuf }]),
        drawBg: this._bgOf(this._bgl.scatterMainInst, [{ buffer: recordsBuf }, { buffer: visibleBuf }]),
        shadowBg: this._bgOf(this._bgl.scatterShadowInst, [{ buffer: recordsBuf }]),
        lastVisibleCount: count,
      });
      scatterVram += recBuf.byteLength + count * 4 + 256;
    }

    this._shadowBounds = Number.isFinite(minX)
      ? { center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5], radius: Math.max(0.05, Math.hypot((maxX - minX) * 0.5, (maxY - minY) * 0.5, (maxZ - minZ) * 0.5)) }
      : { center: [0, 0, 0], radius: 30.0 };

    this._sceneVramBytes = megaVerts.byteLength + megaIndices.byteLength + packed.instanceBuffer.byteLength + matData.byteLength + scatterVram + skinVramBytes;
    this._telemetry.totalInstances = instCount + scatterTotalInstances;
    this._baseSceneTriangles = Math.round(totalTris);

    if (scene.environment) this.setEnvironment(scene.environment);
    if (scene.lights) this.setLights(scene.lights);
    this._rebuildStaticBindGroups();
    this._updateVramEstimate();
  }

  updateSkinMatrices(skinIndex, jointMatricesFloat32) {
    if (!this.device || !this._skinJointBuffer || !jointMatricesFloat32) return false;
    const skin = this._skins[skinIndex];
    if (!skin) return false;
    const src = jointMatricesFloat32 instanceof Float32Array ? jointMatricesFloat32 : new Float32Array(jointMatricesFloat32);
    const len = Math.min(src.byteLength, skin.byteLength);
    if (len <= 0) return false;
    this.device.queue.writeBuffer(this._skinJointBuffer, skin.offsetBytes, src.buffer, src.byteOffset, len);
    return true;
  }

  updateMorphWeights(objectIndex, weights) {
    if (!this.device || !this._skinMetaBuffer || !weights) return false;
    const off = this._morphMetaByObject.get(objectIndex);
    if (off === undefined) return false;
    const w = this._morphWeightStage;
    w[0] = weights[0] ?? 0; w[1] = weights[1] ?? 0; w[2] = weights[2] ?? 0; w[3] = weights[3] ?? 0;
    this.device.queue.writeBuffer(this._skinMetaBuffer, off, w);
    return true;
  }

  updateMaterial(materialIndex, materialDesc) {
    if (!this.device || !this._materialBuffer || materialIndex < 0 || materialIndex >= this._materialCache.length) return;
    const merged = Object.assign(this._materialCache[materialIndex], materialDesc);
    packMaterialGpu(merged, this._matStage, 0, this.pbrBaker?.customLayerMap);
    this.device.queue.writeBuffer(this._materialBuffer, materialIndex * MATERIAL_GPU_BYTES, this._matStage);
  }

  updateTransform(objectIndex, matOrTrs) {
    if (!this.device || !this._instanceBuffer) return;
    const m = (!ArrayBuffer.isView(matOrTrs) && !Array.isArray(matOrTrs))
      ? mat4.fromTRS(matOrTrs.pos, matOrTrs.rot, matOrTrs.scale, matOrTrs.quat, this._tmpMat4) : matOrTrs;
    const r = this._matRowStage;
    r[0] = m[0]; r[1] = m[4]; r[2] = m[8]; r[3] = m[12];
    r[4] = m[1]; r[5] = m[5]; r[6] = m[9]; r[7] = m[13];
    r[8] = m[2]; r[9] = m[6]; r[10] = m[10]; r[11] = m[14];
    this.device.queue.writeBuffer(this._instanceBuffer, objectIndex * RENDER_INSTANCE_BYTES, r);
    const c = this._objectCenters[objectIndex];
    if (c) { c[0] = m[12]; c[1] = m[13]; c[2] = m[14]; }
  }

  setEnvironment(envDesc = {}) {
    if (typeof envDesc === 'string') envDesc = { preset: envDesc };
    const pk = envDesc.preset ?? envDesc.modeName ?? (typeof envDesc.mode === 'string' ? envDesc.mode : null);
    const base = (pk && ENVIRONMENT_PRESETS[pk]) ? ENVIRONMENT_PRESETS[pk] : this._env;
    const next = { ...base, ...envDesc };
    if (typeof next.mode === 'string') next.mode = ENV_MODES[next.mode] ?? ENV_MODES.coastal;
    else if (pk && ENV_MODES[pk] !== undefined) next.mode = ENV_MODES[pk];

    if (envDesc.sunDir) next.sunDir = vec3.normalize(envDesc.sunDir);
    else if (envDesc.sunElevation !== undefined || envDesc.sunAzimuth !== undefined || pk) {
      next.sunDir = sunDirFromAngles(next.sunElevation ?? 28, next.sunAzimuth ?? 42);
    }
    if (envDesc.sunColor) next.sunColor = parseColorLinear(envDesc.sunColor, base.sunColor, true);
    if (envDesc.skyZenith) next.skyZenith = parseColorLinear(envDesc.skyZenith, base.skyZenith, true);
    if (envDesc.skyHorizon) next.skyHorizon = parseColorLinear(envDesc.skyHorizon, base.skyHorizon, true);
    if (envDesc.groundColor) next.groundColor = parseColorLinear(envDesc.groundColor, base.groundColor, true);
    if (Array.isArray(envDesc.lights)) this.setLights(envDesc.lights);
    this._env = next;
    this._writePostUniforms();
  }

  setLights(lights = []) { this._lights = Array.isArray(lights) ? lights.slice(0, MAX_LIGHTS) : []; }

  updateLight(index, lightDesc) {
    if (index >= 0 && index < MAX_LIGHTS) this._lights[index] = { ...(this._lights[index] || {}), ...lightDesc };
  }

  setAOVMode(mode) {
    this._aovMode = typeof mode === 'string'
      ? (AOV_MODES[mode] ?? AOV_MODES[mode.toLowerCase()] ?? 0)
      : clampV(Number(mode) | 0, 0, 7);
    this._telemetry.aovMode = Object.keys(AOV_MODES).find((k) => AOV_MODES[k] === this._aovMode) ?? 'beauty';
  }

  addComputePass(desc) {
    if (!this.device) throw new Error('WebGpuCinemaRenderer.addComputePass() called before init().');
    if (!desc?.id || !desc?.wgsl) throw new Error('addComputePass requires { id, wgsl }.');
    if (this._customComputePasses.has(desc.id)) this.removeCustomPass(desc.id);

    const module = this.device.createShaderModule({ code: desc.wgsl });
    let bindGroupLayout = null, layout = 'auto';
    if (Array.isArray(desc.bindGroupLayoutEntries)) {
      bindGroupLayout = this.device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      layout = this.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    }
    const pipeline = this.device.createComputePipeline({ layout, compute: { module, entryPoint: desc.entryPoint ?? 'main' } });
    if (!bindGroupLayout) { try { bindGroupLayout = pipeline.getBindGroupLayout(0); } catch {} }
    const resources = desc.createResources?.({ device: this.device, queue: this.device.queue, pipeline, bindGroupLayout, frameUniformBuffer: this._frameBuffer, renderer: this }) ?? {};
    const entry = { id: desc.id, kind: 'compute', pipeline, bindGroupLayout, workgroups: desc.workgroups ?? [1, 1, 1], updateUniforms: desc.updateUniforms ?? null, resources };
    this._customComputePasses.set(desc.id, entry);
    this._telemetry.customPasses = this._customComputePasses.size + this._customRenderPasses.size;
    return entry;
  }

  addRenderPass(desc) {
    if (!this.device) throw new Error('WebGpuCinemaRenderer.addRenderPass() called before init().');
    if (!desc?.id || !desc?.wgsl) throw new Error('addRenderPass requires { id, wgsl }.');
    if (this._customRenderPasses.has(desc.id)) this.removeCustomPass(desc.id);

    const module = this.device.createShaderModule({ code: desc.wgsl });
    let bindGroupLayout = null, layout = 'auto';
    if (Array.isArray(desc.bindGroupLayoutEntries)) bindGroupLayout = this.device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
    if (desc.includeFrameBindGroup) {
      layout = this.device.createPipelineLayout({ bindGroupLayouts: bindGroupLayout ? [this._bgl.frameOnly, bindGroupLayout] : [this._bgl.frameOnly] });
    } else if (bindGroupLayout) {
      layout = this.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    }

    const pipeline = this.device.createRenderPipeline({
      layout,
      vertex: { module, entryPoint: desc.vertexEntry ?? 'vs_main', buffers: desc.vertexBuffers ?? [] },
      fragment: { module, entryPoint: desc.fragmentEntry ?? 'fs_main', targets: [{ format: 'rgba16float', blend: resolveBlendState(desc.blend) }] },
      primitive: { topology: desc.topology ?? 'triangle-list', cullMode: desc.cullMode ?? 'none', frontFace: desc.frontFace ?? 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: desc.depthWrite ?? false, depthCompare: desc.depthCompare ?? 'greater-equal' },
      multisample: desc.multisample ?? { count: this._msaa },
    });
    if (!bindGroupLayout) { try { bindGroupLayout = pipeline.getBindGroupLayout(desc.includeFrameBindGroup ? 1 : 0); } catch {} }
    const resources = desc.createResources?.({ device: this.device, queue: this.device.queue, pipeline, bindGroupLayout, frameUniformBuffer: this._frameBuffer, renderer: this }) ?? {};
    const entry = {
      id: desc.id, kind: 'render', stage: desc.stage === 'transparent' ? 'transparent' : 'postOpaque',
      pipeline, bindGroupLayout, includeFrameBindGroup: Boolean(desc.includeFrameBindGroup),
      updateUniforms: desc.updateUniforms ?? null, draw: desc.draw ?? null, resources,
    };
    this._customRenderPasses.set(desc.id, entry);
    this._telemetry.customPasses = this._customComputePasses.size + this._customRenderPasses.size;
    return entry;
  }

  removeCustomPass(id) {
    const clean = (e) => {
      if (!e?.resources) return;
      if (typeof e.resources.destroy === 'function') { try { e.resources.destroy(); } catch {} }
      else { destroyAll(e.resources.buffers ?? []); destroyAll(e.resources.textures ?? []); }
    };
    if (this._customComputePasses.has(id)) { clean(this._customComputePasses.get(id)); this._customComputePasses.delete(id); }
    if (this._customRenderPasses.has(id)) { clean(this._customRenderPasses.get(id)); this._customRenderPasses.delete(id); }
    this._telemetry.customPasses = this._customComputePasses.size + this._customRenderPasses.size;
  }

  clearCustomPasses() {
    for (const id of [...this._customComputePasses.keys(), ...this._customRenderPasses.keys()]) this.removeCustomPass(id);
  }

  _buildSnappedShadowVP(center, radius, sunDir, lightUp, zPull, zNear, zFar, outVp) {
    mat4.lookAt([center[0] + sunDir[0] * zPull, center[1] + sunDir[1] * zPull, center[2] + sunDir[2] * zPull], center, lightUp, this._shadowView);
    mat4.ortho01(-radius, radius, -radius, radius, zNear, zFar, this._shadowProj);
    mat4.multiply(this._shadowProj, this._shadowView, outVp);
    const hm = this._shadowSize * 0.5;
    outVp[12] += (Math.round(outVp[12] * hm) - outVp[12] * hm) / hm;
    outVp[13] += (Math.round(outVp[13] * hm) - outVp[13] * hm) / hm;
  }

  _updateFrameUniforms(camera, timeSec) {
    const camPos = camera.pos ?? camera.position ?? camera.eye ?? [0, 3, 10];
    const camTarget = camera.target ?? camera.lookAt ?? [0, 0, 0];
    const camUpIn = camera.up ?? [0, 1, 0];
    const rawFov = camera.fovY ?? camera.fov ?? 48;
    const fovRad = rawFov > 3.2 ? rawFov * (Math.PI / 180) : rawFov;
    const aspect = this.width / Math.max(1, this.height);
    const nearP = camera.near ?? 0.05, farP = camera.far ?? 1500.0;

    const suppliedVP = camera.viewProjReversedZ ?? camera.viewProj;
    if (suppliedVP) this._vpMat.set(suppliedVP);
    else {
      const view = camera.view ? (this._viewMat.set(camera.view), this._viewMat) : mat4.lookAt(camPos, camTarget, camUpIn, this._viewMat);
      const sp = camera.projReversedZ ?? camera.proj;
      const proj = sp ? (this._projMat.set(sp), this._projMat) : mat4.perspectiveReversedZ(fovRad, aspect, nearP, farP, this._projMat);
      mat4.multiply(proj, view, this._vpMat);
    }
    mat4.invert(this._vpMat, this._invVpMat);

    const fwd = vec3.normalize(vec3.sub(camTarget, camPos));
    const rightUnit = vec3.normalize(vec3.cross(fwd, camUpIn));
    const upUnit = vec3.cross(rightUnit, fwd);
    const tanHalf = Math.tan(fovRad * 0.5);

    const env = this._env;
    const sunDir = vec3.normalize(env.sunDir ?? [0.4, 0.6, 0.65]);
    const lightUp = Math.abs(sunDir[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
    const farR = clampV(this._shadowBounds.radius * 1.12, 0.08, 140.0);
    const nearR = farR > 2.5 ? Math.min(farR * 0.25, 14.0) : farR * 0.45;
    const focusDist = Math.min(vec3.dist(camPos, camTarget), nearR * 0.72);
    const c0Center = [camPos[0] + fwd[0] * focusDist, camPos[1] + fwd[1] * focusDist, camPos[2] + fwd[2] * focusDist];
    const zPull0 = Math.max(farR * 2.5, nearR * 4.5);

    this._buildSnappedShadowVP(c0Center, nearR, sunDir, lightUp, zPull0, Math.max(0.02, zPull0 * 0.05), zPull0 * 2.15, this._shadowVp0);
    this._buildSnappedShadowVP(this._shadowBounds.center, farR, sunDir, lightUp, farR * 2.4, farR * 0.1, farR * 5.2, this._shadowVp1);
    extractReversedZFrustumPlanes(this._vpMat, this._frustumPlanes);

    const f = this._frameF32, u = this._frameU32;
    f.set(this._vpMat, 0); f.set(this._invVpMat, 16); f.set(this._shadowVp0, 32);
    f[48] = camPos[0]; f[49] = camPos[1]; f[50] = camPos[2]; f[51] = timeSec;
    f[52] = rightUnit[0] * tanHalf * aspect; f[53] = rightUnit[1] * tanHalf * aspect; f[54] = rightUnit[2] * tanHalf * aspect; f[55] = nearP;
    f[56] = upUnit[0] * tanHalf; f[57] = upUnit[1] * tanHalf; f[58] = upUnit[2] * tanHalf; f[59] = farP;
    f[60] = fwd[0]; f[61] = fwd[1]; f[62] = fwd[2]; f[63] = fovRad;
    f[64] = this.width; f[65] = this.height; f[66] = 1 / this.width; f[67] = 1 / this.height;
    f[68] = sunDir[0]; f[69] = sunDir[1]; f[70] = sunDir[2]; f[71] = env.sunIntensity ?? 4.0;
    f[72] = env.sunColor[0]; f[73] = env.sunColor[1]; f[74] = env.sunColor[2]; f[75] = env.ambientIntensity ?? 0.9;
    f[76] = env.skyZenith[0]; f[77] = env.skyZenith[1]; f[78] = env.skyZenith[2]; f[79] = env.cloudCoverage ?? 0.4;
    f[80] = env.skyHorizon[0]; f[81] = env.skyHorizon[1]; f[82] = env.skyHorizon[2]; f[83] = env.fogDensity ?? 0.002;
    f[84] = env.groundColor[0]; f[85] = env.groundColor[1]; f[86] = env.groundColor[2]; f[87] = env.fogHeightFalloff ?? 0.035;

    const wd = env.windDir ?? [0.85, 0.52], wl = Math.hypot(wd[0], wd[1]) || 1;
    f[88] = env.waterLevel ?? 0; f[89] = env.windSpeed ?? 8; f[90] = wd[0] / wl; f[91] = wd[1] / wl;
    f[92] = env.exposure ?? 1.08; f[93] = env.bloomStrength ?? 0.22; f[94] = env.bloomThreshold ?? 1.15; f[95] = env.vignette ?? 0.10;
    u[96] = env.mode ?? 0; u[97] = this._aovMode; u[98] = Math.min(this._lights.length, MAX_LIGHTS); u[99] = this._frameIndex >>> 0;

    const boxes = env.softboxes ?? DEFAULT_STUDIO_SOFTBOXES;
    for (let b = 0; b < 3; b++) {
      const box = boxes[b] ?? DEFAULT_STUDIO_SOFTBOXES[b], bd = vec3.normalize(box.dir ?? [0, 1, 0]), bc = parseColorLinear(box.color, [1, 1, 1], true), o = 100 + b * 8;
      f[o] = bd[0]; f[o + 1] = bd[1]; f[o + 2] = bd[2]; f[o + 3] = box.intensity ?? 2;
      f[o + 4] = bc[0]; f[o + 5] = bc[1]; f[o + 6] = bc[2]; f[o + 7] = box.width ?? 0.28;
    }

    f[124] = this._shadowSize; f[125] = clampV(nearR * 0.0018, 0.00012, 0.036); f[126] = 0.00055; f[127] = env.shadowStrength ?? 1.0;

    for (let li = 0; li < MAX_LIGHTS; li++) {
      const o = 128 + li * 16, lt = this._lights[li];
      if (!lt || lt.enabled === false) { f[o + 15] = 0; continue; }
      const lp = lt.pos ?? lt.position ?? [0, 5, 0], lc = parseColorLinear(lt.color, [1, 0.85, 0.55], true);
      const isSpot = Boolean(lt.dir || lt.direction || lt.type === 'spot');
      const ld = isSpot ? vec3.normalize(lt.dir ?? lt.direction ?? [0, -1, 0]) : [0, -1, 0];
      const outer = lt.outerCone ?? lt.angle ?? 0.45, inner = lt.innerCone ?? outer * 0.65;
      f[o] = lp[0]; f[o + 1] = lp[1]; f[o + 2] = lp[2]; f[o + 3] = lt.range ?? 45;
      f[o + 4] = lc[0]; f[o + 5] = lc[1]; f[o + 6] = lc[2]; f[o + 7] = lt.intensity ?? lt.power ?? 10;
      f[o + 8] = ld[0]; f[o + 9] = ld[1]; f[o + 10] = ld[2]; f[o + 11] = isSpot ? Math.cos(outer) : -2;
      f[o + 12] = isSpot ? Math.cos(inner) : -2; f[o + 13] = lt.radius ?? 0.25; f[o + 14] = 0; f[o + 15] = 1;
    }

    f.set(this._shadowVp0, 256); f.set(this._shadowVp1, 272);
    f[288] = focusDist + nearR * 0.85; f[289] = clampV(farR * 0.0020, 0.00015, 0.068); f[290] = 0.00075; f[291] = nearR * 0.30;
    f[292] = (this._ssaoEnabled || this._ssgiEnabled) && this._aovMode === 0 ? 1.0 : 0.0;
    f[293] = this._ssaoEnabled ? (env.ssaoStrength ?? 0.52) : 0.0;
    f[294] = this._ssgiEnabled ? (env.ssgiStrength ?? 0.28) : 0.0;
    f[295] = env.ssaoRadius ?? 0.045;

    this.device.queue.writeBuffer(this._frameBuffer, 0, this._frameBuf);
    return camPos;
  }

  _drawList(pass, list, pipe, shadowOnly = false, isSkinned = false) {
    if (!list.length) return 0;
    if (isSkinned) { if (!this._skinVertexBuffer) return 0; pass.setVertexBuffer(1, this._skinVertexBuffer); }
    else pass.setBindGroup(1, this._bg.meshInst);
    pass.setPipeline(pipe);
    let dc = 0;
    for (let i = 0; i < list.length; i++) {
      const d = list[i];
      if (shadowOnly && !d.castShadow) continue;
      if (isSkinned) pass.setBindGroup(1, d.skinBg);
      pass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
      dc++;
    }
    return dc;
  }

  _fsPass(encoder, view, pipe, bg, loadOp = 'clear', clearA = 1) {
    const p = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: clearA } }] });
    p.setPipeline(pipe);
    p.setBindGroup(0, bg);
    p.draw(3, 1, 0, 0);
    p.end();
  }

  _encodeShadowCascade(encoder, layerIdx, shadowBg, hasGeo) {
    let dc = 0;
    const sp = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: this._shadowLayerViews[layerIdx], depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    if (hasGeo) {
      const P = this._pipelines;
      sp.setVertexBuffer(0, this._vertexBuffer);
      sp.setIndexBuffer(this._indexBuffer, 'uint32');
      sp.setBindGroup(0, shadowBg);
      dc += this._drawList(sp, this._opaqueDraws, P.shadowMeshOpaque, true);
      dc += this._drawList(sp, this._cutoutDraws, P.shadowMeshCutout, true);
      dc += this._drawList(sp, this._skinnedOpaqueDraws, P.shadowMeshSkinnedOpaque, true, true);
      dc += this._drawList(sp, this._skinnedCutoutDraws, P.shadowMeshSkinnedCutout, true, true);
      for (const b of this._customFieldBatches) {
        const pipe = b.isSkinned ? (b.isCutout ? P.shadowMeshSkinnedCutout : P.shadowMeshSkinnedOpaque) : (b.isCutout ? P.shadowMeshCutout : P.shadowMeshOpaque);
        dc += this._drawList(sp, b.draws, pipe, true, b.isSkinned);
      }
      for (const sl of this._scatterLayers) {
        if (!sl.castShadow) continue;
        sp.setPipeline(sl.isCutout ? P.shadowScatterCutout : P.shadowScatterOpaque);
        sp.setBindGroup(1, sl.shadowBg);
        sp.drawIndexed(sl.indexCount, sl.count, sl.firstIndex, sl.baseVertex, 0);
        dc++;
      }
    }
    sp.end();
    return dc;
  }

  render(camera, timeSec = 0) {
    if (!this.initialized || this.disposed) return;
    this._lastCamera = camera;
    const tStart = performance.now();
    const dt = this._frameIndex === 0 ? 1 / 60 : clampV(timeSec - this._lastTime, 0.0001, 0.1);
    this._lastTime = timeSec;

    const camPos = this._updateFrameUniforms(camera, timeSec);
    for (const sl of this._scatterLayers) {
      const cf = this._cullF32, cu = this._cullU32;
      cf.set(this._frustumPlanes, 0);
      cu[24] = sl.count; cu[25] = sl.indexCount; cu[26] = sl.firstIndex; cu[27] = sl.baseVertex >>> 0;
      cf[28] = camPos[0]; cf[29] = camPos[1]; cf[30] = camPos[2]; cf[31] = sl.maxDrawDist;
      cf[32] = sl.bounds.center[0]; cf[33] = sl.bounds.center[1]; cf[34] = sl.bounds.center[2]; cf[35] = sl.bounds.radius;
      this.device.queue.writeBuffer(sl.cullUniformBuf, 0, this._cullBuf);
    }

    const passCtx = { device: this.device, queue: this.device.queue, time: timeSec, dt, camera, frameIndex: this._frameIndex, width: this.width, height: this.height };
    for (const cp of this._customComputePasses.values()) cp.updateUniforms?.({ ...passCtx, resources: cp.resources });
    for (const rp of this._customRenderPasses.values()) rp.updateUniforms?.({ ...passCtx, resources: rp.resources });

    const encoder = this.device.createCommandEncoder();
    const P = this._pipelines;
    let drawCalls = 0, triangles = this._baseSceneTriangles ?? 0;

    // 1. Custom Compute Passes
    for (const cp of this._customComputePasses.values()) {
      const p = encoder.beginComputePass();
      p.setPipeline(cp.pipeline);
      if (cp.resources?.bindGroups) cp.resources.bindGroups.forEach((bg, bi) => bg && p.setBindGroup(bi, bg));
      else if (cp.resources?.bindGroup) p.setBindGroup(0, cp.resources.bindGroup);
      const wg = typeof cp.workgroups === 'function' ? cp.workgroups({ ...passCtx, resources: cp.resources }) : cp.workgroups;
      p.dispatchWorkgroups(wg[0] ?? 1, wg[1] ?? 1, wg[2] ?? 1);
      p.end();
    }

    // 2. GPU Frustum Culling
    if (this._scatterLayers.length) {
      for (const sl of this._scatterLayers) encoder.copyBufferToBuffer(sl.initArgsBuf, 0, sl.indirectBuf, 0, 20);
      const cp = encoder.beginComputePass();
      cp.setPipeline(P.cullScatter);
      for (const sl of this._scatterLayers) { cp.setBindGroup(0, sl.cullBg); cp.dispatchWorkgroups(Math.ceil(sl.count / 64), 1, 1); }
      cp.end();
    }

    // 3. 2-Cascade CSM Shadows
    const hasGeo = Boolean(this._vertexBuffer && this._indexBuffer);
    drawCalls += this._encodeShadowCascade(encoder, 0, this._bg.shadowScene0, hasGeo);
    drawCalls += this._encodeShadowCascade(encoder, 1, this._bg.shadowScene1, hasGeo);

    const hasCustomTrans = [...this._customRenderPasses.values()].some((rp) => rp.stage === 'transparent');
    const needsTrans = this._waterDraws.length > 0 || this._glassDraws.length > 0 || hasCustomTrans;
    const runSsao = (this._ssaoEnabled || this._ssgiEnabled) && this._aovMode === 0;
    const isMsaa = this._msaa > 1;

    // 4. Main 4x MSAA HDR Opaque Pass
    {
      const ca = isMsaa
        ? { view: this._hdrMsaaView, resolveTarget: needsTrans ? this._opaqueCopyView : this._hdrView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: needsTrans ? 'store' : 'discard' }
        : { view: this._hdrView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' };
      const mp = encoder.beginRenderPass({
        colorAttachments: [ca],
        depthStencilAttachment: { view: this._depthView, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: (needsTrans || runSsao) ? 'store' : 'discard' },
      });
      mp.setPipeline(P.sky); mp.setBindGroup(0, this._bg.frameOnly); mp.draw(3, 1, 0, 0); drawCalls++;
      if (hasGeo) {
        mp.setVertexBuffer(0, this._vertexBuffer); mp.setIndexBuffer(this._indexBuffer, 'uint32'); mp.setBindGroup(0, this._bg.mainScene);
        drawCalls += this._drawList(mp, this._opaqueDraws, P.pbrMeshOpaque);
        drawCalls += this._drawList(mp, this._cutoutDraws, P.pbrMeshCutout);
        drawCalls += this._drawList(mp, this._skinnedOpaqueDraws, P.pbrMeshSkinnedOpaque, false, true);
        drawCalls += this._drawList(mp, this._skinnedCutoutDraws, P.pbrMeshSkinnedCutout, false, true);
        for (const b of this._customFieldBatches) drawCalls += this._drawList(mp, b.draws, b.pipeline, false, b.isSkinned);
        for (const sl of this._scatterLayers) {
          mp.setPipeline(sl.isCutout ? P.pbrScatterCutout : P.pbrScatterOpaque);
          mp.setBindGroup(1, sl.drawBg);
          mp.drawIndexedIndirect(sl.indirectBuf, 0);
          drawCalls++;
          triangles += Math.round((sl.indexCount / 3) * sl.lastVisibleCount);
        }
      }
      for (const rp of this._customRenderPasses.values()) {
        if (rp.stage !== 'postOpaque') continue;
        mp.setPipeline(rp.pipeline);
        if (rp.includeFrameBindGroup) mp.setBindGroup(0, this._bg.frameOnly);
        rp.draw?.(mp, { ...passCtx, pipeline: rp.pipeline, resources: rp.resources, frameBindGroup: this._bg.frameOnly });
        drawCalls++;
      }
      mp.end();
    }

    // 4.5 Resolve Single-Sample Opaque Depth
    if (needsTrans || runSsao) {
      if (isMsaa) {
        const dp = encoder.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: this._opaqueDepthCopyView, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        dp.setPipeline(P.depthResolve); dp.setBindGroup(0, this._bg.depthResolve); dp.draw(3, 1, 0, 0); dp.end();
        drawCalls++;
      } else {
        encoder.copyTextureToTexture({ texture: this._depthTex }, { texture: this._opaqueDepthCopyTex }, [this.width, this.height, 1]);
      }
    }

    // 5. Unified Half-Res SSAO + SSGI Bounce Light + Separable 5-Tap Bilateral Blur
    if (runSsao) {
      if (!isMsaa && needsTrans) encoder.copyTextureToTexture({ texture: this._hdrTex }, { texture: this._opaqueCopyTex }, [this.width, this.height, 1]);
      this._fsPass(encoder, this._ssaoViewA, P.ssaoGen, needsTrans ? this._bg.ssaoGenOpaque : this._bg.ssaoGenHdr);
      this._fsPass(encoder, this._ssaoViewB, P.ssaoBlur, this._bg.ssaoBlurH);
      this._fsPass(encoder, this._ssaoViewA, P.ssaoBlur, this._bg.ssaoBlurV);
      drawCalls += 3;
    }

    // 6. Water -> Dual-Pass Optical Glass -> Transparent Custom Passes
    if (needsTrans) {
      if (!isMsaa && !runSsao) encoder.copyTextureToTexture({ texture: this._hdrTex }, { texture: this._opaqueCopyTex }, [this.width, this.height, 1]);
      const tp = encoder.beginRenderPass({
        colorAttachments: [isMsaa ? { view: this._hdrMsaaView, resolveTarget: this._hdrView, loadOp: 'load', storeOp: 'discard' } : { view: this._hdrView, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: this._depthView, depthLoadOp: 'load', depthStoreOp: 'discard' },
      });
      if (hasGeo) {
        tp.setVertexBuffer(0, this._vertexBuffer); tp.setIndexBuffer(this._indexBuffer, 'uint32');
        tp.setBindGroup(0, this._bg.transparentScene); tp.setBindGroup(1, this._bg.meshInst);
        drawCalls += this._drawList(tp, this._waterDraws, P.water);
        if (this._glassDraws.length) {
          for (const d of this._glassDraws) {
            const c = this._objectCenters[d.objectIndex];
            d.dist2 = (c[0] - camPos[0]) ** 2 + (c[1] - camPos[1]) ** 2 + (c[2] - camPos[2]) ** 2;
          }
          if (this._glassDraws.length > 1) this._glassDraws.sort((a, b) => b.dist2 - a.dist2);
          for (const d of this._glassDraws) {
            tp.setPipeline(P.glassBack); tp.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            tp.setPipeline(P.glassFront); tp.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            drawCalls += 2;
          }
        }
      }
      for (const rp of this._customRenderPasses.values()) {
        if (rp.stage !== 'transparent') continue;
        tp.setPipeline(rp.pipeline);
        if (rp.includeFrameBindGroup) tp.setBindGroup(0, this._bg.frameOnly);
        rp.draw?.(tp, { ...passCtx, pipeline: rp.pipeline, resources: rp.resources, frameBindGroup: this._bg.frameOnly });
        drawCalls++;
      }
      tp.end();
    }

    // 7. 3-Level Dual-Kawase Bloom Pyramid (half -> quarter -> eighth -> quarter -> half)
    if (this._aovMode === 0 && (this._env.bloomStrength ?? 0.22) > 0.001) {
      this._fsPass(encoder, this._bloomView0, P.bloomBright, this._bg.bloomBright);
      this._fsPass(encoder, this._bloomView1, P.bloomDown, this._bg.bloomDown0);
      this._fsPass(encoder, this._bloomView2, P.bloomDown, this._bg.bloomDown1);
      this._fsPass(encoder, this._bloomView1, P.bloomUp, this._bg.bloomUp1, 'load');
      this._fsPass(encoder, this._bloomView0, P.bloomUp, this._bg.bloomUp0, 'load');
      drawCalls += 5;
    }

    // 8. Final AgX Composite (SSAO + SSGI + Dual-Kawase Bloom) -> Swapchain
    this._fsPass(encoder, this.context.getCurrentTexture().createView(), P.composite, this._bg.composite);
    drawCalls++;

    const doCullReadback = this._scatterLayers.length > 0 && !this._cullReadbackPending && (this._frameIndex % 30 === 0);
    if (doCullReadback) for (const sl of this._scatterLayers) encoder.copyBufferToBuffer(sl.indirectBuf, 0, sl.readbackBuf, 0, 20);
    this.device.queue.submit([encoder.finish()]);

    if (doCullReadback) {
      this._cullReadbackPending = true;
      const snap = this._scatterLayers.slice();
      Promise.all(snap.map(async (sl) => {
        try {
          await sl.readbackBuf.mapAsync(GPUMapMode.READ);
          const vis = new Uint32Array(sl.readbackBuf.getMappedRange(0, 20))[1];
          sl.readbackBuf.unmap();
          sl.lastVisibleCount = vis;
          return Math.max(0, sl.count - vis);
        } catch { return 0; }
      })).then((counts) => {
        if (!this.disposed) this._telemetry.culledInstances = counts.reduce((a, b) => a + b, 0);
        this._cullReadbackPending = false;
      });
    }

    const tEnd = performance.now();
    this._telemetry.cpuSubmitMs = tEnd - tStart;
    this._telemetry.drawCalls = drawCalls;
    this._telemetry.triangles = triangles;
    if (this._lastFrameStamp > 0) {
      this._frameTimes[this._frameTimeCursor] = tEnd - this._lastFrameStamp;
      this._frameTimeCursor = (this._frameTimeCursor + 1) % this._frameTimes.length;
      if (this._frameTimeCount < this._frameTimes.length) this._frameTimeCount++;
      this._computeFramePercentiles();
    }
    this._lastFrameStamp = tEnd;
    this._frameIndex++;
  }

  async pickAt(x, y) {
    if (!this.initialized || this.disposed || !this._vertexBuffer) return { hit: false, pickId: 0, objectId: null, objectIndex: -1 };
    const px = clampV(Math.floor(x), 0, this.width - 1), py = clampV(Math.floor(y), 0, this.height - 1);
    if (!this._pickTex) {
      this._pickTex = this._tex(this.width, this.height, 'r32uint', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
      this._pickView = this._pickTex.createView();
      this._pickDepthTex = this._tex(this.width, this.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT);
      this._pickDepthView = this._pickDepthTex.createView();
    }
    if (!this._pickReadbackBuf) this._pickReadbackBuf = this._buf(256, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    const enc = this.device.createCommandEncoder();
    const p = enc.beginRenderPass({
      colorAttachments: [{ view: this._pickView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: this._pickDepthView, depthClearValue: 0.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    p.setVertexBuffer(0, this._vertexBuffer); p.setIndexBuffer(this._indexBuffer, 'uint32'); p.setBindGroup(0, this._bg.pickScene);
    this._drawList(p, this._allPickDraws, this._pipelines.pickMesh);
    this._drawList(p, this._skinnedPickDraws, this._pipelines.pickMeshSkinned, false, true);
    for (const sl of this._scatterLayers) { p.setPipeline(this._pipelines.pickScatter); p.setBindGroup(1, sl.drawBg); p.drawIndexedIndirect(sl.indirectBuf, 0); }
    p.end();
    enc.copyTextureToBuffer({ texture: this._pickTex, origin: [px, py, 0] }, { buffer: this._pickReadbackBuf, bytesPerRow: 256 }, [1, 1, 1]);
    this.device.queue.submit([enc.finish()]);

    await this._pickReadbackBuf.mapAsync(GPUMapMode.READ);
    const pickId = new Uint32Array(this._pickReadbackBuf.getMappedRange(0, 4))[0];
    this._pickReadbackBuf.unmap();
    return { hit: pickId !== 0, pickId, objectId: this._pickIdToObjectId.get(pickId) ?? null, objectIndex: this._pickIdToIndex.get(pickId) ?? -1 };
  }

  _computeFramePercentiles() {
    const n = this._frameTimeCount;
    if (n <= 0) return;
    const s = Array.from(this._frameTimes.subarray(0, n)).sort((a, b) => a - b);
    const p50 = s[n >> 1], p95 = s[Math.min(n - 1, Math.floor(n * 0.95))];
    this._telemetry.frameMsP50 = Number(p50.toFixed(2));
    this._telemetry.frameMsP95 = Number(p95.toFixed(2));
    this._telemetry.fps = p50 > 0.01 ? Math.round(1000 / p50) : 0;
  }

  _updateVramEstimate() {
    this._vramBytes = this._pbrVramBytes + this._rtVramBytes + this._sceneVramBytes;
    this._telemetry.vramEstimateMB = Number((this._vramBytes / 1048576).toFixed(2));
  }

  getTelemetry() { return { ...this._telemetry, cpuSubmitMs: Number(this._telemetry.cpuSubmitMs.toFixed(2)) }; }

  async runGpuBenchmark(frames = 120, camera = null) {
    const count = Math.max(1, Number(frames) | 0);
    if (!this.initialized || this.disposed || !this.device) return { frames: 0, wallMsPerFrame: 0, uncappedFps: 0 };
    const cam = camera ?? this._lastCamera ?? { eye: [0, 3, 10], target: [0, 0, 0] };
    const tBase = this._lastTime || 0;
    this.render(cam, tBase); this.render(cam, tBase + 1 / 60);
    await this.device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    for (let i = 0; i < count; i++) this.render(cam, tBase + (i + 2) / 60);
    await this.device.queue.onSubmittedWorkDone();
    const totalMs = Math.max(0.001, performance.now() - t0), wallMsPerFrame = totalMs / count;
    return { frames: count, totalMs: Number(totalMs.toFixed(2)), wallMsPerFrame: Number(wallMsPerFrame.toFixed(3)), uncappedFps: Number((1000 / wallMsPerFrame).toFixed(1)) };
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true; this.initialized = false;
    this.clearCustomPasses();
    this._destroySceneBuffers();
    this._destroyRenderTargets();
    this._customFieldPipelines.clear();
    try { this.pbrBaker?.destroy(); } catch {}
    destroyAll([
      this._shadowTex, this._frameBuffer, this._cascadeUniformBuf, this._ssaoBlurUniformBuf,
      this._bloomUniformBuf, this._materialBuffer, this._dummyInstanceBuffer, this._dummyScatterBuffer,
      this._dummyVisibleBuffer, this._dummyJointBuffer, this._dummyMorphBuffer, this._dummySkinMetaBuffer,
      this._pickReadbackBuf,
    ]);
    try { this.context?.unconfigure(); } catch {}
    try { this.device?.destroy(); } catch {}
    this.device = this.context = null;
  }
}
