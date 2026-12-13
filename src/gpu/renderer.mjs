// @gelatin/engine/gpu/renderer — WebGpuCinemaRenderer
// Full Reversed-Z HDR Cinema Render Graph in 100% baseline WebGPU (zero optional features, zero COOP/COEP).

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
  stablePickId,
} from '../core/index.mjs';

import {
  bakeProceduralMaterialArrays,
  resolveTextureLayer,
} from './pbr-baker.mjs';

import {
  FRAME_UNIFORM_BYTES,
  MATERIAL_GPU_BYTES,
  CULL_UNIFORM_BYTES,
  BLOOM_UNIFORM_BYTES,
  AOV_MODES,
  ENV_MODES,
  SHADOW_WGSL,
  SHADOW_SCATTER_WGSL,
  SKY_WGSL,
  PBR_MESH_WGSL,
  PBR_SCATTER_WGSL,
  WATER_WGSL,
  GLASS_WGSL,
  CULL_COMPUTE_WGSL,
  BLOOM_WGSL,
  COMPOSITE_AGX_WGSL,
  PICK_MESH_WGSL,
  PICK_SCATTER_WGSL,
} from './shaders.mjs';

const SHADOW_MAP_SIZE = 2048;
const MAX_LIGHTS = 8;

const VERTEX_BUFFER_LAYOUT = Object.freeze({
  arrayStride: VERTEX_STRIDE_BYTES, // 48 B
  stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0,  format: 'float32x3' }, // position
    { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
    { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
    { shaderLocation: 3, offset: 32, format: 'float32x4' }, // attr [curvature, cavityAO, windFactor, thickness]
  ],
});

// ============================================================================
// Color & Material Packing Helpers (160 B MaterialGpu, zero-alloc hot update!)
// ============================================================================
function srgbChannelToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function parseColorLinear(input, fallback = [0.75, 0.75, 0.75], allowHdr = false) {
  if (input === null || input === undefined) return fallback;
  if (typeof input === 'number' && Number.isFinite(input)) {
    const r = ((input >> 16) & 255) / 255;
    const g = ((input >> 8) & 255) / 255;
    const b = (input & 255) / 255;
    return [srgbChannelToLinear(r), srgbChannelToLinear(g), srgbChannelToLinear(b)];
  }
  if (typeof input === 'string') {
    let s = input.trim();
    if (s.startsWith('#')) s = s.slice(1);
    if (s.length === 3) {
      const r = parseInt(s[0] + s[0], 16) / 255;
      const g = parseInt(s[1] + s[1], 16) / 255;
      const b = parseInt(s[2] + s[2], 16) / 255;
      return [srgbChannelToLinear(r), srgbChannelToLinear(g), srgbChannelToLinear(b)];
    }
    if (s.length >= 6) {
      const r = parseInt(s.slice(0, 2), 16) / 255;
      const g = parseInt(s.slice(2, 4), 16) / 255;
      const b = parseInt(s.slice(4, 6), 16) / 255;
      return [srgbChannelToLinear(r), srgbChannelToLinear(g), srgbChannelToLinear(b)];
    }
    return fallback;
  }
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    let r = Number(input[0] ?? fallback[0]);
    let g = Number(input[1] ?? fallback[1]);
    let b = Number(input[2] ?? fallback[2]);
    if (!allowHdr && (r > 1.01 || g > 1.01 || b > 1.01)) {
      r = srgbChannelToLinear(Math.min(255, Math.max(0, r)) / 255);
      g = srgbChannelToLinear(Math.min(255, Math.max(0, g)) / 255);
      b = srgbChannelToLinear(Math.min(255, Math.max(0, b)) / 255);
    }
    return [r, g, b];
  }
  return fallback;
}

function resolveAnisoMode(mode) {
  if (typeof mode === 'number') return mode;
  if (!mode) return 0;
  const s = String(mode).toLowerCase();
  if (s === 'radial' || s === 'sunburst') return 1;
  if (s === 'lathe' || s === 'cylindrical' || s === 'ring') return 2;
  return 0;
}

/**
 * Packs a Material descriptor into exactly 40 floats (160 bytes) matching WGSL MaterialGpu.
 * Performs ZERO heap allocations when `outF32` is a pre-allocated Float32Array.
 */
export function packMaterialGpu(desc = {}, outF32, offsetFloats = 0, customLayerMap = null) {
  const m = desc || {};
  const baseCol = parseColorLinear(m.baseColor ?? m.color ?? m.albedo, [0.78, 0.78, 0.78], false);
  const rough = Math.max(0.02, Math.min(1.0, m.roughness ?? 0.55));
  const metal = Math.max(0.0, Math.min(1.0, m.metallic ?? m.metalness ?? 0.0));
  const clearcoat = Math.max(0.0, Math.min(1.0, m.clearcoat ?? 0.0));
  const coatRough = Math.max(0.02, Math.min(1.0, m.clearcoatRoughness ?? 0.08));
  const ior = Math.max(1.0, m.ior ?? 1.5);

  const hasEmissive = m.emissive !== undefined && m.emissive !== null;
  const emCol = hasEmissive ? parseColorLinear(m.emissive, [0, 0, 0], true) : [0, 0, 0];
  const emStr = m.emissiveIntensity ?? m.emissiveStrength ?? (hasEmissive ? 1.0 : 0.0);

  const texLayer = resolveTextureLayer(m.texture ?? m.textureLayer ?? m.pbrLayer ?? m.layer, customLayerMap);
  const uvScale = m.uvScale ?? m.tiling ?? 1.0;
  const triW = typeof m.triplanar === 'boolean' ? (m.triplanar ? 1.0 : 0.0) : (m.triplanarWeight ?? m.triplanar ?? 0.0);
  const normalStr = m.normalStrength ?? m.bumpStrength ?? 1.0;

  const edgeWear = m.edgeWear ?? m.edgeWearStrength ?? m.curvatureWear ?? 0.30;
  const cavityDarken = m.cavityDarken ?? m.cavityStrength ?? m.cavityAO ?? 0.60;
  const wearRoughDelta = m.edgeWearRoughDelta ?? -0.16;
  const aoStr = m.aoStrength ?? 0.85;

  const defaultWear = [
    Math.min(1.0, baseCol[0] * 1.32 + 0.10),
    Math.min(1.0, baseCol[1] * 1.32 + 0.10),
    Math.min(1.0, baseCol[2] * 1.32 + 0.10),
  ];
  const wearCol = parseColorLinear(m.edgeWearColor ?? m.wearColor, defaultWear, false);
  const aniso = Math.max(-0.95, Math.min(0.95, m.anisotropy ?? 0.0));
  const anisoMode = resolveAnisoMode(m.anisoMode ?? m.brushedMode ?? 0);
  const anisoAngle = m.anisoAngle ?? m.anisoAngleRad ?? 0.0;
  const shorelineWet = m.shorelineWetness ?? m.wetness ?? 0.0;
  const mossTop = m.moss ?? m.mossTop ?? m.mossAmount ?? 0.0;

  const transmission = Math.max(0.0, Math.min(1.0, m.transmission ?? 0.0));
  const thickness = Math.max(0.001, m.thickness ?? 0.05);
  const dispersion = Math.max(0.0, Math.min(0.18, m.dispersion ?? (transmission > 0.1 ? 0.025 : 0.0)));
  const alphaCutoff = Math.max(0.0, Math.min(1.0, m.alphaCutoff ?? 0.0));

  const absorb = parseColorLinear(
    m.absorption ?? m.beerLambert,
    transmission > 0.1 ? [0.05, 0.025, 0.02] : [0.0, 0.0, 0.0],
    true
  );
  const sssWrap = Math.max(0.0, Math.min(1.0, m.sss ?? m.sssWrap ?? m.subsurface ?? 0.0));

  const windAmp = m.wind ?? m.windAmp ?? 0.0;
  const windFreq = m.windFreq ?? 1.25;
  const doubleSided = m.doubleSided ? 1.0 : 0.0;
  const flags = m.flags ?? 0.0;

  const o = offsetFloats;
  // [0..3] baseColorRough
  outF32[o + 0] = baseCol[0]; outF32[o + 1] = baseCol[1]; outF32[o + 2] = baseCol[2]; outF32[o + 3] = rough;
  // [4..7] metalClearcoat
  outF32[o + 4] = metal; outF32[o + 5] = clearcoat; outF32[o + 6] = coatRough; outF32[o + 7] = ior;
  // [8..11] emissiveStrength
  outF32[o + 8] = emCol[0]; outF32[o + 9] = emCol[1]; outF32[o + 10] = emCol[2]; outF32[o + 11] = emStr;
  // [12..15] texMapping
  outF32[o + 12] = texLayer; outF32[o + 13] = uvScale; outF32[o + 14] = triW; outF32[o + 15] = normalStr;
  // [16..19] wearCavity
  outF32[o + 16] = edgeWear; outF32[o + 17] = cavityDarken; outF32[o + 18] = wearRoughDelta; outF32[o + 19] = aoStr;
  // [20..23] wearColorAniso
  outF32[o + 20] = wearCol[0]; outF32[o + 21] = wearCol[1]; outF32[o + 22] = wearCol[2]; outF32[o + 23] = aniso;
  // [24..27] anisoParams
  outF32[o + 24] = anisoMode; outF32[o + 25] = anisoAngle; outF32[o + 26] = shorelineWet; outF32[o + 27] = mossTop;
  // [28..31] optics
  outF32[o + 28] = transmission; outF32[o + 29] = thickness; outF32[o + 30] = dispersion; outF32[o + 31] = alphaCutoff;
  // [32..35] absorptionSss
  outF32[o + 32] = absorb[0]; outF32[o + 33] = absorb[1]; outF32[o + 34] = absorb[2]; outF32[o + 35] = sssWrap;
  // [36..39] windFlags
  outF32[o + 36] = windAmp; outF32[o + 37] = windFreq; outF32[o + 38] = doubleSided; outF32[o + 39] = flags;
  return outF32;
}

// ============================================================================
// Curated Cinema Environment Presets
// ============================================================================
function sunDirFromAngles(elevDeg, azimDeg) {
  const e = (elevDeg * Math.PI) / 180;
  const a = (azimDeg * Math.PI) / 180;
  const ce = Math.cos(e);
  return vec3.normalize([ce * Math.sin(a), Math.sin(e), ce * Math.cos(a)]);
}

const DEFAULT_STUDIO_SOFTBOXES = [
  { dir: [0.22, 0.92, 0.32],  color: [1.00, 0.98, 0.95], intensity: 3.4, width: 0.34 },
  { dir: [-0.82, 0.38, -0.42], color: [0.76, 0.88, 1.00], intensity: 2.6, width: 0.22 },
  { dir: [0.78, 0.26, -0.56],  color: [1.00, 0.88, 0.74], intensity: 1.8, width: 0.30 },
];

export const ENVIRONMENT_PRESETS = Object.freeze({
  coastal: {
    mode: ENV_MODES.coastal,
    sunElevation: 28,
    sunAzimuth: 42,
    sunColor: [1.0, 0.90, 0.74],
    sunIntensity: 4.2,
    ambientIntensity: 0.95,
    skyZenith: [0.065, 0.22, 0.56],
    skyHorizon: [0.58, 0.74, 0.88],
    groundColor: [0.10, 0.16, 0.22],
    cloudCoverage: 0.42,
    fogDensity: 0.0022,
    fogHeightFalloff: 0.035,
    waterLevel: 0.0,
    windSpeed: 8.5,
    windDir: [0.85, 0.52],
    exposure: 1.08,
    bloomStrength: 0.22,
    bloomThreshold: 1.15,
    vignette: 0.10,
    shadowStrength: 1.0,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  dusk: {
    mode: ENV_MODES.dusk,
    sunElevation: 6.5,
    sunAzimuth: 245,
    sunColor: [1.0, 0.46, 0.18],
    sunIntensity: 3.1,
    ambientIntensity: 0.72,
    skyZenith: [0.045, 0.075, 0.22],
    skyHorizon: [0.88, 0.42, 0.22],
    groundColor: [0.05, 0.07, 0.12],
    cloudCoverage: 0.52,
    fogDensity: 0.0036,
    fogHeightFalloff: 0.04,
    waterLevel: 0.0,
    windSpeed: 10.5,
    windDir: [0.78, 0.62],
    exposure: 1.12,
    bloomStrength: 0.30,
    bloomThreshold: 1.0,
    vignette: 0.14,
    shadowStrength: 0.95,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  dawn: {
    mode: ENV_MODES.dawn,
    sunElevation: 11,
    sunAzimuth: 85,
    sunColor: [1.0, 0.68, 0.44],
    sunIntensity: 3.4,
    ambientIntensity: 0.85,
    skyZenith: [0.09, 0.18, 0.42],
    skyHorizon: [0.86, 0.62, 0.54],
    groundColor: [0.09, 0.12, 0.16],
    cloudCoverage: 0.38,
    fogDensity: 0.0032,
    fogHeightFalloff: 0.045,
    waterLevel: 0.0,
    windSpeed: 6.0,
    windDir: [0.86, 0.50],
    exposure: 1.08,
    bloomStrength: 0.24,
    bloomThreshold: 1.05,
    vignette: 0.11,
    shadowStrength: 0.95,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  night: {
    mode: ENV_MODES.night,
    sunElevation: 32,
    sunAzimuth: 210,
    sunColor: [0.46, 0.62, 0.92],
    sunIntensity: 0.65,
    ambientIntensity: 0.36,
    skyZenith: [0.008, 0.016, 0.048],
    skyHorizon: [0.032, 0.055, 0.11],
    groundColor: [0.01, 0.02, 0.04],
    cloudCoverage: 0.28,
    fogDensity: 0.0028,
    fogHeightFalloff: 0.035,
    waterLevel: 0.0,
    windSpeed: 7.5,
    windDir: [0.82, 0.57],
    exposure: 1.25,
    bloomStrength: 0.34,
    bloomThreshold: 0.85,
    vignette: 0.16,
    shadowStrength: 0.85,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  alpine: {
    mode: ENV_MODES.alpine,
    sunElevation: 42,
    sunAzimuth: 135,
    sunColor: [1.0, 0.96, 0.90],
    sunIntensity: 4.8,
    ambientIntensity: 1.05,
    skyZenith: [0.04, 0.16, 0.52],
    skyHorizon: [0.56, 0.78, 0.96],
    groundColor: [0.16, 0.18, 0.20],
    cloudCoverage: 0.25,
    fogDensity: 0.0014,
    fogHeightFalloff: 0.025,
    waterLevel: 0.0,
    windSpeed: 6.5,
    windDir: [0.90, 0.43],
    exposure: 1.02,
    bloomStrength: 0.18,
    bloomThreshold: 1.25,
    vignette: 0.08,
    shadowStrength: 1.0,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
  studio: {
    mode: ENV_MODES.studio,
    sunElevation: 55,
    sunAzimuth: 35,
    sunColor: [1.0, 0.98, 0.95],
    sunIntensity: 1.65,
    ambientIntensity: 0.85,
    skyZenith: [0.02, 0.024, 0.032],
    skyHorizon: [0.048, 0.055, 0.072],
    groundColor: [0.015, 0.018, 0.024],
    cloudCoverage: 0.0,
    fogDensity: 0.0,
    fogHeightFalloff: 0.01,
    waterLevel: -1000.0,
    windSpeed: 0.0,
    windDir: [1.0, 0.0],
    exposure: 1.15,
    bloomStrength: 0.22,
    bloomThreshold: 1.15,
    vignette: 0.12,
    shadowStrength: 0.85,
    softboxes: DEFAULT_STUDIO_SOFTBOXES,
  },
});

function resolveBlendState(blend) {
  if (!blend || blend === 'none') return undefined;
  if (typeof blend === 'object') return blend;
  if (blend === 'additive') {
    return {
      color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    };
  }
  if (blend === 'alpha') {
    return {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
  }
  if (blend === 'premultiplied') {
    return {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
  }
  return undefined;
}

// Extract 6 normalized frustum planes from Reversed-Z column-major viewProj (z in [0 far .. 1 near])
export function extractReversedZFrustumPlanes(vp, outPlanes) {
  const r0x = vp[0], r0y = vp[4], r0z = vp[8],  r0w = vp[12];
  const r1x = vp[1], r1y = vp[5], r1z = vp[9],  r1w = vp[13];
  const r2x = vp[2], r2y = vp[6], r2z = vp[10], r2w = vp[14];
  const r3x = vp[3], r3y = vp[7], r3z = vp[11], r3w = vp[15];

  const writePlane = (idx, a, b, c, d) => {
    const inv = 1.0 / (Math.hypot(a, b, c) || 1.0);
    const o = idx * 4;
    outPlanes[o + 0] = a * inv;
    outPlanes[o + 1] = b * inv;
    outPlanes[o + 2] = c * inv;
    outPlanes[o + 3] = d * inv;
  };
  writePlane(0, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w); // Left:   x >= -w
  writePlane(1, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w); // Right:  x <=  w
  writePlane(2, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w); // Bottom: y >= -w
  writePlane(3, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w); // Top:    y <=  w
  writePlane(4, r2x,       r2y,       r2z,       r2w);       // Far:    z >=  0 (Reversed-Z!)
  writePlane(5, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w); // Near:   z <=  w (Reversed-Z!)
}

// ============================================================================
// WebGpuCinemaRenderer
// ============================================================================
export class WebGpuCinemaRenderer {
  constructor(opts = {}) {
    this.opts = opts;
    this.canvas = null;
    this.context = null;
    this.adapter = null;
    this.device = null;
    this.swapFormat = 'bgra8unorm';
    this.width = 1;
    this.height = 1;
    this.initialized = false;
    this.disposed = false;

    // Baked PBR texture arrays
    this.pbrBaker = null;

    // Render targets (rebuilt on resize)
    this._hdrTex = null;
    this._hdrView = null;
    this._opaqueCopyTex = null;
    this._opaqueCopyView = null;
    this._depthTex = null;
    this._depthView = null;
    this._opaqueDepthCopyTex = null;
    this._opaqueDepthCopyView = null;
    this._shadowTex = null;
    this._shadowView = null;
    this._bloomTexA = null;
    this._bloomViewA = null;
    this._bloomTexB = null;
    this._bloomViewB = null;
    this._bloomW = 1;
    this._bloomH = 1;
    this._pickTex = null;
    this._pickView = null;
    this._pickDepthTex = null;
    this._pickDepthView = null;
    this._pickReadbackBuf = null;

    // Shared samplers & buffers
    this._linearRepeatSampler = null;
    this._linearClampSampler = null;
    this._shadowCmpSampler = null;
    this._frameBuffer = null;
    this._bloomBrightUniformBuf = null;
    this._bloomBlurHUniformBuf = null;
    this._bloomBlurVUniformBuf = null;

    // Scene GPU resources
    this._vertexBuffer = null;
    this._indexBuffer = null;
    this._instanceBuffer = null;
    this._materialBuffer = null;
    this._dummyInstanceBuffer = null;
    this._dummyScatterBuffer = null;
    this._dummyVisibleBuffer = null;
    this._materialCache = [];
    this._meshSlices = [];
    this._opaqueDraws = [];
    this._cutoutDraws = [];
    this._waterDraws = [];
    this._glassDraws = [];
    this._allPickDraws = [];
    this._scatterLayers = [];
    this._objectCenters = [];
    this._pickIdToObjectId = new Map();
    this._pickIdToIndex = new Map();
    this._shadowBounds = { center: [0, 0, 0], radius: 35.0 };

    // Custom author escape-hatch passes
    this._customComputePasses = new Map();
    this._customRenderPasses = new Map();

    // Bind group layouts & pipelines
    this._bgl = {};
    this._pipelines = {};
    this._bg = {};

    // Environment, lights, AOV
    this._env = { ...ENVIRONMENT_PRESETS.coastal, sunDir: sunDirFromAngles(28, 42) };
    this._lights = [];
    this._aovMode = AOV_MODES.beauty;
    this._frameIndex = 0;
    this._lastTime = 0;

    // Pre-allocated zero-GC staging arrays
    this._frameBuf = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._frameF32 = new Float32Array(this._frameBuf);
    this._frameU32 = new Uint32Array(this._frameBuf);
    this._matStage = new Float32Array(MATERIAL_GPU_BYTES / 4);
    this._matRowStage = new Float32Array(12);
    this._cullBuf = new ArrayBuffer(CULL_UNIFORM_BYTES);
    this._cullF32 = new Float32Array(this._cullBuf);
    this._cullU32 = new Uint32Array(this._cullBuf);
    this._bloomStage = new Float32Array(BLOOM_UNIFORM_BYTES / 4);
    this._viewMat = new Float32Array(16);
    this._projMat = new Float32Array(16);
    this._vpMat = new Float32Array(16);
    this._invVpMat = new Float32Array(16);
    this._shadowView = new Float32Array(16);
    this._shadowProj = new Float32Array(16);
    this._shadowVp = new Float32Array(16);
    this._frustumPlanes = new Float32Array(24);
    this._tmpMat4 = new Float32Array(16);

    // Telemetry state
    this._frameTimes = new Float32Array(60);
    this._frameTimeCursor = 0;
    this._frameTimeCount = 0;
    this._lastFrameStamp = 0;
    this._telemetry = {
      backend: 'webgpu',
      fps: 0,
      frameMsP50: 0,
      frameMsP95: 0,
      cpuSubmitMs: 0,
      drawCalls: 0,
      triangles: 0,
      totalInstances: 0,
      culledInstances: 0,
      customPasses: 0,
      vramEstimateMB: 0,
      aovMode: 'beauty',
    };
    this._cullReadbackPending = false;
    this._vramBytes = 0;
    this._sceneVramBytes = 0;
    this._rtVramBytes = 0;
    this._pbrVramBytes = 0;
  }

  async init(canvas, opts = {}) {
    if (this.initialized) return this._initInfo;
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU is not available in this browser/environment (navigator.gpu missing).');
    }

    this.canvas = canvas;
    this.opts = { ...this.opts, ...opts };

    this.adapter =
      (await navigator.gpu.requestAdapter({ powerPreference: this.opts.powerPreference ?? 'high-performance' })) ??
      (await navigator.gpu.requestAdapter());
    if (!this.adapter) {
      throw new Error('Failed to acquire a WebGPU GPUAdapter.');
    }

    // 100% Baseline WebGPU: ZERO optional features requested!
    this.device = await this.adapter.requestDevice({});
    this.device.lost.then((info) => {
      if (!this.disposed) {
        console.warn('[Gelatin4 WebGpuCinemaRenderer] GPUDevice lost:', info.reason, info.message);
        this.opts.onDeviceLost?.(info);
      }
    });

    this.context = canvas.getContext('webgpu');
    if (!this.context) {
      throw new Error('Failed to obtain WebGPU canvas context.');
    }
    this.swapFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.swapFormat,
      alphaMode: this.opts.alphaMode ?? 'opaque',
    });

    // 1. Bake procedural 512x512 PBR material arrays + compute mipmaps (< 15 ms!)
    this.pbrBaker = await bakeProceduralMaterialArrays(this.device, this.opts.extraFieldMaterials ?? []);
    // 3 arrays * 512*512*4 * ~1.333 mip factor * layerCount
    this._pbrVramBytes = Math.round(3 * 512 * 512 * 4 * 1.334 * this.pbrBaker.layerCount);

    // 2. Shared samplers & core buffers
    this._linearRepeatSampler = this.device.createSampler({
      label: 'gelatin4.sampler.linearRepeat',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      maxAnisotropy: 8,
    });
    this._linearClampSampler = this.device.createSampler({
      label: 'gelatin4.sampler.linearClamp',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this._shadowCmpSampler = this.device.createSampler({
      label: 'gelatin4.sampler.shadowCmp',
      compare: 'less-equal',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this._frameBuffer = this.device.createBuffer({
      label: 'gelatin4.uniform.frame',
      size: FRAME_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._bloomBrightUniformBuf = this.device.createBuffer({
      label: 'gelatin4.uniform.bloomBright',
      size: BLOOM_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._bloomBlurHUniformBuf = this.device.createBuffer({
      label: 'gelatin4.uniform.bloomBlurH',
      size: BLOOM_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._bloomBlurVUniformBuf = this.device.createBuffer({
      label: 'gelatin4.uniform.bloomBlurV',
      size: BLOOM_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Safe 1-element fallback buffers for empty scenes
    this._dummyInstanceBuffer = this.device.createBuffer({
      label: 'gelatin4.dummy.instance',
      size: RENDER_INSTANCE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._dummyScatterBuffer = this.device.createBuffer({
      label: 'gelatin4.dummy.scatter',
      size: COMPACT_SCATTER_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._dummyVisibleBuffer = this.device.createBuffer({
      label: 'gelatin4.dummy.visible',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._materialBuffer = this.device.createBuffer({
      label: 'gelatin4.storage.materials.default',
      size: MATERIAL_GPU_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    packMaterialGpu({}, this._matStage, 0, this.pbrBaker.customLayerMap);
    this.device.queue.writeBuffer(this._materialBuffer, 0, this._matStage);
    this._materialCache = [{}];

    // 3. Dedicated 2048x2048 directional shadow map
    this._shadowTex = this.device.createTexture({
      label: 'gelatin4.rt.shadowMap',
      size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._shadowView = this._shadowTex.createView();

    // 4. Create explicit bind group layouts & pre-warm ALL pipelines asynchronously in parallel!
    this._createBindGroupLayouts();
    await this._createPipelinesAsync();

    // 5. Allocate viewport-dependent HDR / depth / copy / bloom render targets
    const initW = Math.max(1, opts.width ?? canvas.width ?? canvas.clientWidth ?? 1280);
    const initH = Math.max(1, opts.height ?? canvas.height ?? canvas.clientHeight ?? 720);
    this.resize(initW, initH);

    this.initialized = true;
    this._updateVramEstimate();

    this._initInfo = {
      backend: 'webgpu',
      swapFormat: this.swapFormat,
      bakeTimeMs: this.pbrBaker.bakeTimeMs,
      materialLayers: this.pbrBaker.layerCount,
      adapterInfo: this.adapter.info ?? null,
    };
    return this._initInfo;
  }

  _createBindGroupLayouts() {
    const d = this.device;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const V  = GPUShaderStage.VERTEX;
    const F  = GPUShaderStage.FRAGMENT;
    const C  = GPUShaderStage.COMPUTE;

    this._bgl.frameOnly = d.createBindGroupLayout({
      label: 'gelatin4.bgl.frameOnly',
      entries: [{ binding: 0, visibility: VF, buffer: { type: 'uniform' } }],
    });

    this._bgl.shadowScene = d.createBindGroupLayout({
      label: 'gelatin4.bgl.shadowScene',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: VF, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: F,  texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 3, visibility: F,  sampler: { type: 'filtering' } },
      ],
    });

    this._bgl.mainScene = d.createBindGroupLayout({
      label: 'gelatin4.bgl.mainScene',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: VF, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: F,  texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 3, visibility: F,  texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 4, visibility: F,  texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 5, visibility: F,  sampler: { type: 'filtering' } },
        { binding: 6, visibility: F,  texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 7, visibility: F,  sampler: { type: 'comparison' } },
      ],
    });

    this._bgl.transparentScene = d.createBindGroupLayout({
      label: 'gelatin4.bgl.transparentScene',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: VF, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: F,  texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: F,  texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 4, visibility: F,  sampler: { type: 'filtering' } },
        { binding: 5, visibility: F,  texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 6, visibility: F,  sampler: { type: 'comparison' } },
      ],
    });

    this._bgl.meshInst = d.createBindGroupLayout({
      label: 'gelatin4.bgl.meshInst',
      entries: [{ binding: 0, visibility: V, buffer: { type: 'read-only-storage' } }],
    });

    this._bgl.scatterShadowInst = d.createBindGroupLayout({
      label: 'gelatin4.bgl.scatterShadowInst',
      entries: [{ binding: 0, visibility: V, buffer: { type: 'read-only-storage' } }],
    });

    this._bgl.scatterMainInst = d.createBindGroupLayout({
      label: 'gelatin4.bgl.scatterMainInst',
      entries: [
        { binding: 0, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
      ],
    });

    this._bgl.cull = d.createBindGroupLayout({
      label: 'gelatin4.bgl.cull',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'storage' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
      ],
    });

    this._bgl.bloom = d.createBindGroupLayout({
      label: 'gelatin4.bgl.bloom',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: F, sampler: { type: 'filtering' } },
      ],
    });

    this._bgl.composite = d.createBindGroupLayout({
      label: 'gelatin4.bgl.composite',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: F, sampler: { type: 'filtering' } },
      ],
    });

    this._bgl.pickScene = d.createBindGroupLayout({
      label: 'gelatin4.bgl.pickScene',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: VF, buffer: { type: 'read-only-storage' } },
      ],
    });
  }

  async _createPipelinesAsync() {
    const d = this.device;

    const modShadowMesh    = d.createShaderModule({ label: 'gelatin4.wgsl.shadowMesh',    code: SHADOW_WGSL });
    const modShadowScatter = d.createShaderModule({ label: 'gelatin4.wgsl.shadowScatter', code: SHADOW_SCATTER_WGSL });
    const modSky           = d.createShaderModule({ label: 'gelatin4.wgsl.sky',           code: SKY_WGSL });
    const modPbrMesh       = d.createShaderModule({ label: 'gelatin4.wgsl.pbrMesh',       code: PBR_MESH_WGSL });
    const modPbrScatter    = d.createShaderModule({ label: 'gelatin4.wgsl.pbrScatter',    code: PBR_SCATTER_WGSL });
    const modWater         = d.createShaderModule({ label: 'gelatin4.wgsl.water',         code: WATER_WGSL });
    const modGlass         = d.createShaderModule({ label: 'gelatin4.wgsl.glass',         code: GLASS_WGSL });
    const modCull          = d.createShaderModule({ label: 'gelatin4.wgsl.cull',          code: CULL_COMPUTE_WGSL });
    const modBloom         = d.createShaderModule({ label: 'gelatin4.wgsl.bloom',         code: BLOOM_WGSL });
    const modComposite     = d.createShaderModule({ label: 'gelatin4.wgsl.composite',     code: COMPOSITE_AGX_WGSL });
    const modPickMesh      = d.createShaderModule({ label: 'gelatin4.wgsl.pickMesh',      code: PICK_MESH_WGSL });
    const modPickScatter   = d.createShaderModule({ label: 'gelatin4.wgsl.pickScatter',   code: PICK_SCATTER_WGSL });

    const plShadowMesh    = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.shadowScene, this._bgl.meshInst] });
    const plShadowScatter = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.shadowScene, this._bgl.scatterShadowInst] });
    const plSky           = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.frameOnly] });
    const plPbrMesh       = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.mainScene, this._bgl.meshInst] });
    const plPbrScatter    = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.mainScene, this._bgl.scatterMainInst] });
    const plTransparent   = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.transparentScene, this._bgl.meshInst] });
    const plCull          = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.cull] });
    const plBloom         = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.bloom] });
    const plComposite     = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.composite] });
    const plPickMesh      = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.pickScene, this._bgl.meshInst] });
    const plPickScatter   = d.createPipelineLayout({ bindGroupLayouts: [this._bgl.pickScene, this._bgl.scatterMainInst] });

    const shadowDepthState = {
      format: 'depth32float',
      depthWriteEnabled: true,
      depthCompare: 'less-equal', // Standard forward-Z for directional shadow map!
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
    };

    const mainDepthWrite = {
      format: 'depth32float',
      depthWriteEnabled: true,
      depthCompare: 'greater-equal', // Reversed-Z!
    };

    const mainDepthReadOnly = {
      format: 'depth32float',
      depthWriteEnabled: false,
      depthCompare: 'greater-equal', // Reversed-Z!
    };

    const [
      shadowMeshOpaque,
      shadowMeshCutout,
      shadowScatterOpaque,
      shadowScatterCutout,
      sky,
      pbrMeshOpaque,
      pbrMeshCutout,
      pbrScatterOpaque,
      pbrScatterCutout,
      water,
      glassBack,
      glassFront,
      cullScatter,
      bloomBright,
      bloomBlur,
      composite,
      pickMesh,
      pickScatter,
    ] = await Promise.all([
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.shadowMeshOpaque',
        layout: plShadowMesh,
        vertex: { module: modShadowMesh, entryPoint: 'vs_shadow_mesh', buffers: [VERTEX_BUFFER_LAYOUT] },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: shadowDepthState,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.shadowMeshCutout',
        layout: plShadowMesh,
        vertex: { module: modShadowMesh, entryPoint: 'vs_shadow_mesh', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modShadowMesh, entryPoint: 'fs_shadow_cutout', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: shadowDepthState,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.shadowScatterOpaque',
        layout: plShadowScatter,
        vertex: { module: modShadowScatter, entryPoint: 'vs_shadow_scatter', buffers: [VERTEX_BUFFER_LAYOUT] },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: shadowDepthState,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.shadowScatterCutout',
        layout: plShadowScatter,
        vertex: { module: modShadowScatter, entryPoint: 'vs_shadow_scatter', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modShadowScatter, entryPoint: 'fs_shadow_cutout', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: shadowDepthState,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.sky',
        layout: plSky,
        vertex: { module: modSky, entryPoint: 'vs_sky' },
        fragment: { module: modSky, entryPoint: 'fs_sky', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: mainDepthReadOnly, // z = 0.0 >= 0.0 clear value, depthWriteEnabled: false!
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.pbrMeshOpaque',
        layout: plPbrMesh,
        vertex: { module: modPbrMesh, entryPoint: 'vs_pbr_mesh', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modPbrMesh, entryPoint: 'fs_pbr', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: mainDepthWrite,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.pbrMeshCutout',
        layout: plPbrMesh,
        vertex: { module: modPbrMesh, entryPoint: 'vs_pbr_mesh', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modPbrMesh, entryPoint: 'fs_pbr', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: mainDepthWrite,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.pbrScatterOpaque',
        layout: plPbrScatter,
        vertex: { module: modPbrScatter, entryPoint: 'vs_pbr_scatter', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modPbrScatter, entryPoint: 'fs_pbr', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: mainDepthWrite,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.pbrScatterCutout',
        layout: plPbrScatter,
        vertex: { module: modPbrScatter, entryPoint: 'vs_pbr_scatter', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modPbrScatter, entryPoint: 'fs_pbr', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: mainDepthWrite,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.water',
        layout: plTransparent,
        vertex: { module: modWater, entryPoint: 'vs_water', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modWater, entryPoint: 'fs_water', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: mainDepthWrite,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.glassBack',
        layout: plTransparent,
        vertex: { module: modGlass, entryPoint: 'vs_glass', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: {
          module: modGlass,
          entryPoint: 'fs_glass_back',
          targets: [{
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'front', frontFace: 'ccw' },
        depthStencil: mainDepthReadOnly,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.glassFront',
        layout: plTransparent,
        vertex: { module: modGlass, entryPoint: 'vs_glass', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modGlass, entryPoint: 'fs_glass_front', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: mainDepthReadOnly,
      }),
      d.createComputePipelineAsync({
        label: 'gelatin4.pipe.cullScatter',
        layout: plCull,
        compute: { module: modCull, entryPoint: 'cs_cull_scatter' },
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.bloomBright',
        layout: plBloom,
        vertex: { module: modBloom, entryPoint: 'vs_post' },
        fragment: { module: modBloom, entryPoint: 'fs_bloom_bright', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.bloomBlur',
        layout: plBloom,
        vertex: { module: modBloom, entryPoint: 'vs_post' },
        fragment: { module: modBloom, entryPoint: 'fs_bloom_blur', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.composite',
        layout: plComposite,
        vertex: { module: modComposite, entryPoint: 'vs_composite' },
        fragment: { module: modComposite, entryPoint: 'fs_composite', targets: [{ format: this.swapFormat }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.pickMesh',
        layout: plPickMesh,
        vertex: { module: modPickMesh, entryPoint: 'vs_pick_mesh', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modPickMesh, entryPoint: 'fs_pick', targets: [{ format: 'r32uint' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: mainDepthWrite,
      }),
      d.createRenderPipelineAsync({
        label: 'gelatin4.pipe.pickScatter',
        layout: plPickScatter,
        vertex: { module: modPickScatter, entryPoint: 'vs_pick_scatter', buffers: [VERTEX_BUFFER_LAYOUT] },
        fragment: { module: modPickScatter, entryPoint: 'fs_pick', targets: [{ format: 'r32uint' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: mainDepthWrite,
      }),
    ]);

    this._pipelines = {
      shadowMeshOpaque,
      shadowMeshCutout,
      shadowScatterOpaque,
      shadowScatterCutout,
      sky,
      pbrMeshOpaque,
      pbrMeshCutout,
      pbrScatterOpaque,
      pbrScatterCutout,
      water,
      glassBack,
      glassFront,
      cullScatter,
      bloomBright,
      bloomBlur,
      composite,
      pickMesh,
      pickScatter,
    };
  }

  _rebuildStaticBindGroups() {
    if (!this.device || !this._hdrView) return;
    const d = this.device;
    const matBuf = this._materialBuffer;
    const instBuf = this._instanceBuffer ?? this._dummyInstanceBuffer;

    this._bg.frameOnly = d.createBindGroup({
      label: 'gelatin4.bg.frameOnly',
      layout: this._bgl.frameOnly,
      entries: [{ binding: 0, resource: { buffer: this._frameBuffer } }],
    });

    this._bg.shadowScene = d.createBindGroup({
      label: 'gelatin4.bg.shadowScene',
      layout: this._bgl.shadowScene,
      entries: [
        { binding: 0, resource: { buffer: this._frameBuffer } },
        { binding: 1, resource: { buffer: matBuf } },
        { binding: 2, resource: this.pbrBaker.albedoView },
        { binding: 3, resource: this._linearRepeatSampler },
      ],
    });

    this._bg.mainScene = d.createBindGroup({
      label: 'gelatin4.bg.mainScene',
      layout: this._bgl.mainScene,
      entries: [
        { binding: 0, resource: { buffer: this._frameBuffer } },
        { binding: 1, resource: { buffer: matBuf } },
        { binding: 2, resource: this.pbrBaker.albedoView },
        { binding: 3, resource: this.pbrBaker.normalView },
        { binding: 4, resource: this.pbrBaker.ormView },
        { binding: 5, resource: this._linearRepeatSampler },
        { binding: 6, resource: this._shadowView },
        { binding: 7, resource: this._shadowCmpSampler },
      ],
    });

    this._bg.transparentScene = d.createBindGroup({
      label: 'gelatin4.bg.transparentScene',
      layout: this._bgl.transparentScene,
      entries: [
        { binding: 0, resource: { buffer: this._frameBuffer } },
        { binding: 1, resource: { buffer: matBuf } },
        { binding: 2, resource: this._opaqueCopyView },
        { binding: 3, resource: this._opaqueDepthCopyView },
        { binding: 4, resource: this._linearClampSampler },
        { binding: 5, resource: this._shadowView },
        { binding: 6, resource: this._shadowCmpSampler },
      ],
    });

    this._bg.meshInst = d.createBindGroup({
      label: 'gelatin4.bg.meshInst',
      layout: this._bgl.meshInst,
      entries: [{ binding: 0, resource: { buffer: instBuf } }],
    });

    this._bg.pickScene = d.createBindGroup({
      label: 'gelatin4.bg.pickScene',
      layout: this._bgl.pickScene,
      entries: [
        { binding: 0, resource: { buffer: this._frameBuffer } },
        { binding: 1, resource: { buffer: matBuf } },
      ],
    });

    this._bg.bloomBright = d.createBindGroup({
      label: 'gelatin4.bg.bloomBright',
      layout: this._bgl.bloom,
      entries: [
        { binding: 0, resource: { buffer: this._bloomBrightUniformBuf } },
        { binding: 1, resource: this._hdrView },
        { binding: 2, resource: this._linearClampSampler },
      ],
    });

    this._bg.bloomBlurH = d.createBindGroup({
      label: 'gelatin4.bg.bloomBlurH',
      layout: this._bgl.bloom,
      entries: [
        { binding: 0, resource: { buffer: this._bloomBlurHUniformBuf } },
        { binding: 1, resource: this._bloomViewA },
        { binding: 2, resource: this._linearClampSampler },
      ],
    });

    this._bg.bloomBlurV = d.createBindGroup({
      label: 'gelatin4.bg.bloomBlurV',
      layout: this._bgl.bloom,
      entries: [
        { binding: 0, resource: { buffer: this._bloomBlurVUniformBuf } },
        { binding: 1, resource: this._bloomViewB },
        { binding: 2, resource: this._linearClampSampler },
      ],
    });

    this._bg.composite = d.createBindGroup({
      label: 'gelatin4.bg.composite',
      layout: this._bgl.composite,
      entries: [
        { binding: 0, resource: { buffer: this._frameBuffer } },
        { binding: 1, resource: this._hdrView },
        { binding: 2, resource: this._bloomViewA },
        { binding: 3, resource: this._linearClampSampler },
      ],
    });
  }

  resize(width, height) {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height && this._hdrTex) return;
    this.width = w;
    this.height = h;
    if (this.canvas) {
      if (this.canvas.width !== w) this.canvas.width = w;
      if (this.canvas.height !== h) this.canvas.height = h;
    }
    if (!this.device) return;

    this._destroyRenderTargets();

    const d = this.device;
    const hdrUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    const copyUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    const depthUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;

    this._hdrTex = d.createTexture({ label: 'gelatin4.rt.hdr', size: [w, h, 1], format: 'rgba16float', usage: hdrUsage });
    this._hdrView = this._hdrTex.createView();

    this._opaqueCopyTex = d.createTexture({ label: 'gelatin4.rt.opaqueCopy', size: [w, h, 1], format: 'rgba16float', usage: copyUsage });
    this._opaqueCopyView = this._opaqueCopyTex.createView();

    this._depthTex = d.createTexture({ label: 'gelatin4.rt.depthRz', size: [w, h, 1], format: 'depth32float', usage: depthUsage });
    this._depthView = this._depthTex.createView();

    this._opaqueDepthCopyTex = d.createTexture({ label: 'gelatin4.rt.opaqueDepthCopy', size: [w, h, 1], format: 'depth32float', usage: copyUsage });
    this._opaqueDepthCopyView = this._opaqueDepthCopyTex.createView();

    this._bloomW = Math.max(1, Math.floor(w / 2));
    this._bloomH = Math.max(1, Math.floor(h / 2));
    const bloomUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this._bloomTexA = d.createTexture({ label: 'gelatin4.rt.bloomA', size: [this._bloomW, this._bloomH, 1], format: 'rgba16float', usage: bloomUsage });
    this._bloomViewA = this._bloomTexA.createView();
    this._bloomTexB = d.createTexture({ label: 'gelatin4.rt.bloomB', size: [this._bloomW, this._bloomH, 1], format: 'rgba16float', usage: bloomUsage });
    this._bloomViewB = this._bloomTexB.createView();

    // Update static bloom uniforms
    this._writeBloomUniforms();

    // Estimate RT VRAM bytes: hdr(8B) + opaqueCopy(8B) + depth(4B) + depthCopy(4B) + 2*bloom(8B/4) + shadow(2048^2*4B)
    this._rtVramBytes =
      w * h * (8 + 8 + 4 + 4) +
      this._bloomW * this._bloomH * 16 +
      SHADOW_MAP_SIZE * SHADOW_MAP_SIZE * 4;

    this._rebuildStaticBindGroups();
    this._updateVramEstimate();
  }

  _writeBloomUniforms() {
    if (!this.device) return;
    const s = this._bloomStage;
    const thresh = this._env.bloomThreshold ?? 1.15;

    // Bright pass (reads full-res HDR)
    s[0] = 1 / this.width; s[1] = 1 / this.height; s[2] = 0; s[3] = 0;
    s[4] = thresh; s[5] = 0.55; s[6] = 1.0; s[7] = 0;
    this.device.queue.writeBuffer(this._bloomBrightUniformBuf, 0, s);

    // Blur H (reads half-res A)
    s[0] = 1 / this._bloomW; s[1] = 1 / this._bloomH; s[2] = 1.0; s[3] = 0.0;
    s[4] = thresh; s[5] = 0.55; s[6] = 1.25; s[7] = 0;
    this.device.queue.writeBuffer(this._bloomBlurHUniformBuf, 0, s);

    // Blur V (reads half-res B)
    s[0] = 1 / this._bloomW; s[1] = 1 / this._bloomH; s[2] = 0.0; s[3] = 1.0;
    s[4] = thresh; s[5] = 0.55; s[6] = 1.25; s[7] = 0;
    this.device.queue.writeBuffer(this._bloomBlurVUniformBuf, 0, s);
  }

  _destroyRenderTargets() {
    for (const t of [
      this._hdrTex,
      this._opaqueCopyTex,
      this._depthTex,
      this._opaqueDepthCopyTex,
      this._bloomTexA,
      this._bloomTexB,
      this._pickTex,
      this._pickDepthTex,
    ]) {
      try { t?.destroy(); } catch {}
    }
    this._hdrTex = this._opaqueCopyTex = this._depthTex = this._opaqueDepthCopyTex = null;
    this._bloomTexA = this._bloomTexB = this._pickTex = this._pickDepthTex = null;
  }

  _destroySceneBuffers() {
    for (const b of [this._vertexBuffer, this._indexBuffer, this._instanceBuffer]) {
      try { b?.destroy(); } catch {}
    }
    this._vertexBuffer = this._indexBuffer = this._instanceBuffer = null;
    for (const sl of this._scatterLayers) {
      try { sl.recordsBuf?.destroy(); } catch {}
      try { sl.visibleBuf?.destroy(); } catch {}
      try { sl.indirectBuf?.destroy(); } catch {}
      try { sl.initArgsBuf?.destroy(); } catch {}
      try { sl.cullUniformBuf?.destroy(); } catch {}
      try { sl.readbackBuf?.destroy(); } catch {}
    }
    this._scatterLayers = [];
    this._opaqueDraws = [];
    this._cutoutDraws = [];
    this._waterDraws = [];
    this._glassDraws = [];
    this._allPickDraws = [];
    this._objectCenters = [];
    this._pickIdToObjectId.clear();
    this._pickIdToIndex.clear();
  }

  /**
   * Uploads a full scene to GPU mega-buffers:
   * Accepts either raw `{ objects, materials, scatterLayers, lights, environment }`
   * OR pre-packed `packSceneV2(...)` output `{ vertices, indices, instanceBuffer, boundsBuffer, meshSlices, materials, scatterLayers, ... }`.
   */
  setScene(scene) {
    if (!this.initialized || !this.device) {
      throw new Error('WebGpuCinemaRenderer.setScene() called before init().');
    }
    this._destroySceneBuffers();

    // 1. Resolve materials (supports Array, named Map/Object, and inline object materials!)
    const rawMats = scene.materials;
    const matList = [];
    const matNameToIdx = new Map();
    if (Array.isArray(rawMats)) {
      for (let i = 0; i < rawMats.length; i++) {
        const m = rawMats[i] || {};
        matList.push({ ...m });
        if (m.id !== undefined) matNameToIdx.set(String(m.id), i);
        if (m.name !== undefined) matNameToIdx.set(String(m.name), i);
      }
    } else if (rawMats && typeof rawMats === 'object') {
      for (const [k, v] of Object.entries(rawMats)) {
        const idx = matList.length;
        matList.push({ ...(v || {}), id: v?.id ?? k });
        matNameToIdx.set(k, idx);
      }
    }
    const resolveMatIndex = (matRef, explicitIdx) => {
      if (typeof explicitIdx === 'number' && Number.isFinite(explicitIdx)) return explicitIdx;
      if (typeof matRef === 'number' && Number.isFinite(matRef)) return matRef;
      if (typeof matRef === 'string') return matNameToIdx.get(matRef) ?? 0;
      if (matRef && typeof matRef === 'object') {
        const idx = matList.length;
        matList.push({ ...matRef });
        return idx;
      }
      return 0;
    };

    // 2. Pack or adopt standard scene geometry & instances
    let packed = null;
    let rawObjects = null;
    if (scene.vertices && scene.indices && scene.instanceBuffer && scene.meshSlices) {
      packed = scene;
      rawObjects = scene.objects ?? null;
    } else {
      rawObjects = (scene.objects ?? scene.nodes ?? []).map((obj) => {
        if (!obj) return obj;
        const mi = resolveMatIndex(obj.material, obj.materialIndex);
        return mi === obj.materialIndex ? obj : { ...obj, materialIndex: mi };
      });
      if (rawObjects.length > 0) {
        packed = packSceneV2(rawObjects);
      } else {
        packed = {
          vertices: new Float32Array(0),
          indices: new Uint32Array(0),
          instanceBuffer: new ArrayBuffer(0),
          boundsBuffer: new ArrayBuffer(0),
          meshSlices: [],
        };
      }
    }

    // Resolve scatter layer material references before uploading final material table
    const inputScatter = (scene.scatterLayers ?? scene.scatter ?? []).map((layer) => {
      if (!layer) return layer;
      if (layer.materialIndex === undefined && layer.material !== undefined) {
        return { ...layer, materialIndex: resolveMatIndex(layer.material, undefined) };
      }
      return layer;
    });

    if (matList.length === 0) matList.push({});
    this._materialCache = matList;
    const matCount = this._materialCache.length;
    const matData = new Float32Array(matCount * (MATERIAL_GPU_BYTES / 4));
    for (let i = 0; i < matCount; i++) {
      packMaterialGpu(this._materialCache[i], matData, i * (MATERIAL_GPU_BYTES / 4), this.pbrBaker.customLayerMap);
    }
    try { this._materialBuffer?.destroy(); } catch {}
    this._materialBuffer = this.device.createBuffer({
      label: 'gelatin4.storage.materials',
      size: Math.max(MATERIAL_GPU_BYTES, matData.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this._materialBuffer, 0, matData);

    // 3. Collect scatter layers and concatenate their archetype meshes into the same mega-buffers!
    const scatterMeshMeta = [];
    let extraVerts = 0;
    let extraIndices = 0;
    const baseVertOffset0 = packed.vertices.length / VERTEX_STRIDE_FLOATS;
    const baseIdxOffset0 = packed.indices.length;

    for (let s = 0; s < inputScatter.length; s++) {
      const layer = inputScatter[s];
      if (!layer || !layer.mesh) continue;
      const m = layer.mesh;
      const vCount = m.vertexCount ?? (m.positions.length / 3);
      const iCount = m.indexCount ?? m.indices.length;
      scatterMeshMeta.push({
        layer,
        baseVertex: baseVertOffset0 + extraVerts,
        firstIndex: baseIdxOffset0 + extraIndices,
        vertexCount: vCount,
        indexCount: iCount,
        bounds: m.bounds ?? computeBounds(m.positions),
      });
      extraVerts += vCount;
      extraIndices += iCount;
    }

    const totalVerts = baseVertOffset0 + extraVerts;
    const totalIndices = baseIdxOffset0 + extraIndices;
    const megaVerts = new Float32Array(Math.max(1, totalVerts) * VERTEX_STRIDE_FLOATS);
    const megaIndices = new Uint32Array(Math.max(3, totalIndices));
    if (packed.vertices.length > 0) megaVerts.set(packed.vertices, 0);
    if (packed.indices.length > 0) megaIndices.set(packed.indices, 0);

    for (const sm of scatterMeshMeta) {
      const m = sm.layer.mesh;
      const pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes;
      for (let v = 0; v < sm.vertexCount; v++) {
        const dst = (sm.baseVertex + v) * VERTEX_STRIDE_FLOATS;
        megaVerts[dst + 0] = pos[v * 3];
        megaVerts[dst + 1] = pos[v * 3 + 1];
        megaVerts[dst + 2] = pos[v * 3 + 2];
        megaVerts[dst + 3] = nrm[v * 3];
        megaVerts[dst + 4] = nrm[v * 3 + 1];
        megaVerts[dst + 5] = nrm[v * 3 + 2];
        megaVerts[dst + 6] = uv ? uv[v * 2] : 0;
        megaVerts[dst + 7] = uv ? uv[v * 2 + 1] : 0;
        if (attr) {
          megaVerts[dst + 8]  = attr[v * 4];
          megaVerts[dst + 9]  = attr[v * 4 + 1];
          megaVerts[dst + 10] = attr[v * 4 + 2];
          megaVerts[dst + 11] = attr[v * 4 + 3];
        } else {
          megaVerts[dst + 8]  = 0;
          megaVerts[dst + 9]  = 1;
          megaVerts[dst + 10] = 0;
          megaVerts[dst + 11] = 1;
        }
      }
      megaIndices.set(m.indices, sm.firstIndex);
    }

    // Upload mega vertex & index buffers
    this._vertexBuffer = this.device.createBuffer({
      label: 'gelatin4.mega.vertices',
      size: megaVerts.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this._vertexBuffer, 0, megaVerts);

    this._indexBuffer = this.device.createBuffer({
      label: 'gelatin4.mega.indices',
      size: megaIndices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this._indexBuffer, 0, megaIndices);

    // Upload instance buffer
    const instCount = packed.instanceBuffer.byteLength / RENDER_INSTANCE_BYTES;
    if (instCount > 0) {
      this._instanceBuffer = this.device.createBuffer({
        label: 'gelatin4.mega.instances',
        size: packed.instanceBuffer.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(this._instanceBuffer, 0, packed.instanceBuffer);
    }

    this._meshSlices = packed.meshSlices;
    const instF32 = new Float32Array(packed.instanceBuffer);
    const instU32 = new Uint32Array(packed.instanceBuffer);
    const boundsF32 = packed.boundsBuffer ? new Float32Array(packed.boundsBuffer) : null;

    // Classify draws by layer & compute tight shadow-caster scene bounding sphere
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let totalTris = 0;

    for (let i = 0; i < instCount; i++) {
      const uOff = i * 16;
      const sliceId = instU32[uOff + 12];
      const matId = instU32[uOff + 13];
      const flags = instU32[uOff + 14];
      const pickId = instU32[uOff + 15];
      const visible = (flags & 1) !== 0;
      const castShadow = (flags & 2) !== 0;
      const layerCode = (flags >> 8) & 0xff;
      const slice = this._meshSlices[sliceId];
      if (!slice) continue;

      const cx = boundsF32 ? boundsF32[i * 4 + 0] : instF32[uOff + 3];
      const cy = boundsF32 ? boundsF32[i * 4 + 1] : instF32[uOff + 7];
      const cz = boundsF32 ? boundsF32[i * 4 + 2] : instF32[uOff + 11];
      const rad = boundsF32 ? Math.max(boundsF32[i * 4 + 3], 0.05) : 1.0;
      this._objectCenters[i] = [cx, cy, cz];

      const objId = rawObjects?.[i]?.id ?? `obj_${i}`;
      this._pickIdToObjectId.set(pickId, objId);
      this._pickIdToIndex.set(pickId, i);

      if (!visible) continue;

      // Determine effective layer (also auto-route transmissive/alphaCutoff/doubleSided materials!)
      const matDesc = this._materialCache[matId] ?? {};
      let effLayer = layerCode;
      if (effLayer === 0 && (matDesc.transmission ?? 0) > 0.05) effLayer = 3; // glass
      else if (effLayer === 0 && ((matDesc.alphaCutoff ?? 0) > 0.01 || matDesc.doubleSided)) effLayer = 1; // cutout/double-sided

      const drawRec = {
        objectIndex: i,
        sliceId,
        materialId: matId,
        firstIndex: slice.firstIndex,
        indexCount: slice.indexCount,
        baseVertex: slice.baseVertex,
        castShadow,
        pickId,
        dist2: 0,
      };
      this._allPickDraws.push(drawRec);
      totalTris += slice.indexCount / 3;

      if (effLayer === 2) {
        this._waterDraws.push(drawRec);
      } else if (effLayer === 3) {
        this._glassDraws.push(drawRec);
      } else if (effLayer === 1) {
        this._cutoutDraws.push(drawRec);
      } else {
        this._opaqueDraws.push(drawRec);
      }

      // Shadow bounds exclude huge ocean planes so shadows stay razor sharp on hero geometry!
      if (castShadow && effLayer !== 2) {
        if (cx - rad < minX) minX = cx - rad;
        if (cy - rad < minY) minY = cy - rad;
        if (cz - rad < minZ) minZ = cz - rad;
        if (cx + rad > maxX) maxX = cx + rad;
        if (cy + rad > maxY) maxY = cy + rad;
        if (cz + rad > maxZ) maxZ = cz + rad;
      }
    }

    // 4. Upload scatter layers (32-byte CompactScatterRecord + GPU frustum cull indirect buffers!)
    let scatterTotalInstances = 0;
    let scatterVram = 0;
    for (const sm of scatterMeshMeta) {
      const layer = sm.layer;
      const rawRecords = layer.records ?? layer.compact32 ?? layer.buffer;
      let recBuf;
      if (rawRecords instanceof ArrayBuffer) {
        recBuf = rawRecords;
      } else if (ArrayBuffer.isView(rawRecords)) {
        recBuf = rawRecords.buffer.slice(rawRecords.byteOffset, rawRecords.byteOffset + rawRecords.byteLength);
      } else if (Array.isArray(rawRecords)) {
        // Auto-apply layer.materialIndex if individual records omitted it
        const recs = layer.materialIndex !== undefined
          ? rawRecords.map((r) => (r.materialId === undefined ? { ...r, materialId: layer.materialIndex } : r))
          : rawRecords;
        recBuf = packCompactScatter(recs);
      } else {
        continue;
      }

      const count = Math.floor(recBuf.byteLength / COMPACT_SCATTER_BYTES);
      if (count <= 0) continue;
      scatterTotalInstances += count;

      // Expand shadow bounds using scatter positions if shadow-casting
      if (layer.castShadow !== false) {
        const rf = new Float32Array(recBuf);
        const br = sm.bounds.radius || 1.0;
        for (let k = 0; k < count; k++) {
          const x = rf[k * 8 + 0], y = rf[k * 8 + 1], z = rf[k * 8 + 2], sc = Math.abs(rf[k * 8 + 3]);
          const r = br * sc;
          if (x - r < minX) minX = x - r; if (x + r > maxX) maxX = x + r;
          if (y - r < minY) minY = y - r; if (y + r > maxY) maxY = y + r;
          if (z - r < minZ) minZ = z - r; if (z + r > maxZ) maxZ = z + r;
        }
      }

      const recordsBuf = this.device.createBuffer({
        label: `gelatin4.scatter.records.${layer.id ?? this._scatterLayers.length}`,
        size: recBuf.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(recordsBuf, 0, recBuf);

      const visibleBuf = this.device.createBuffer({
        label: `gelatin4.scatter.visible.${layer.id ?? this._scatterLayers.length}`,
        size: count * 4,
        usage: GPUBufferUsage.STORAGE,
      });

      // Indirect args: [indexCount, instanceCount=0, firstIndex, baseVertex, firstInstance=0]
      const initArgs = new Int32Array([sm.indexCount, 0, sm.firstIndex, sm.baseVertex, 0]);
      const initArgsBuf = this.device.createBuffer({
        label: `gelatin4.scatter.initArgs.${layer.id ?? this._scatterLayers.length}`,
        size: 20,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(initArgsBuf, 0, initArgs);

      const indirectBuf = this.device.createBuffer({
        label: `gelatin4.scatter.indirect.${layer.id ?? this._scatterLayers.length}`,
        size: 20,
        usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.device.queue.writeBuffer(indirectBuf, 0, initArgs);

      const readbackBuf = this.device.createBuffer({
        label: `gelatin4.scatter.readback.${layer.id ?? this._scatterLayers.length}`,
        size: 20,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const cullUniformBuf = this.device.createBuffer({
        label: `gelatin4.scatter.cullUniform.${layer.id ?? this._scatterLayers.length}`,
        size: CULL_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const cullBg = this.device.createBindGroup({
        layout: this._bgl.cull,
        entries: [
          { binding: 0, resource: { buffer: cullUniformBuf } },
          { binding: 1, resource: { buffer: recordsBuf } },
          { binding: 2, resource: { buffer: visibleBuf } },
          { binding: 3, resource: { buffer: indirectBuf } },
        ],
      });

      const drawBg = this.device.createBindGroup({
        layout: this._bgl.scatterMainInst,
        entries: [
          { binding: 0, resource: { buffer: recordsBuf } },
          { binding: 1, resource: { buffer: visibleBuf } },
        ],
      });

      const shadowBg = this.device.createBindGroup({
        layout: this._bgl.scatterShadowInst,
        entries: [{ binding: 0, resource: { buffer: recordsBuf } }],
      });

      const isCutout = layer.layer === 'cutout' || Boolean(layer.alphaCutoff);
      this._scatterLayers.push({
        id: layer.id ?? `scatter_${this._scatterLayers.length}`,
        count,
        indexCount: sm.indexCount,
        firstIndex: sm.firstIndex,
        baseVertex: sm.baseVertex,
        bounds: sm.bounds,
        maxDrawDist: layer.maxDrawDist ?? 0,
        castShadow: layer.castShadow !== false,
        isCutout,
        recordsBuf,
        visibleBuf,
        initArgsBuf,
        indirectBuf,
        readbackBuf,
        cullUniformBuf,
        cullBg,
        drawBg,
        shadowBg,
        lastVisibleCount: count,
      });

      scatterVram += recBuf.byteLength + count * 4 + 256;
    }

    // Finalize tight shadow bounding sphere
    if (Number.isFinite(minX)) {
      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      const cz = (minZ + maxZ) * 0.5;
      const r = Math.max(0.05, Math.hypot(maxX - cx, maxY - cy, maxZ - cz));
      this._shadowBounds = { center: [cx, cy, cz], radius: r };
    } else {
      this._shadowBounds = { center: [0, 0, 0], radius: 30.0 };
    }

    this._sceneVramBytes =
      megaVerts.byteLength +
      megaIndices.byteLength +
      packed.instanceBuffer.byteLength +
      matData.byteLength +
      scatterVram;

    this._telemetry.totalInstances = instCount + scatterTotalInstances;
    this._baseSceneTriangles = Math.round(totalTris);

    if (scene.environment) this.setEnvironment(scene.environment);
    if (scene.lights) this.setLights(scene.lights);

    this._rebuildStaticBindGroups();
    this._updateVramEstimate();
  }

  /**
   * Zero-allocation, single-writeBuffer (< 0.05 ms) material live hot-update!
   */
  updateMaterial(materialIndex, materialDesc) {
    if (!this.device || !this._materialBuffer) return;
    if (materialIndex < 0 || materialIndex >= this._materialCache.length) return;
    const merged = Object.assign(this._materialCache[materialIndex], materialDesc);
    packMaterialGpu(merged, this._matStage, 0, this.pbrBaker?.customLayerMap);
    this.device.queue.writeBuffer(this._materialBuffer, materialIndex * MATERIAL_GPU_BYTES, this._matStage);
  }

  /**
   * Single 48-byte writeBuffer transform hot-update for animated gears, watch hands, lighthouse beacon!
   * Accepts a 16-float column-major mat4 OR `{ pos, rot, scale, quat }`.
   */
  updateTransform(objectIndex, matOrTrs) {
    if (!this.device || !this._instanceBuffer) return;
    let m = matOrTrs;
    if (!ArrayBuffer.isView(m) && !Array.isArray(m)) {
      m = mat4.fromTRS(matOrTrs.pos, matOrTrs.rot, matOrTrs.scale, matOrTrs.quat, this._tmpMat4);
    }
    const r = this._matRowStage;
    r[0] = m[0]; r[1] = m[4]; r[2]  = m[8];  r[3]  = m[12];
    r[4] = m[1]; r[5] = m[5]; r[6]  = m[9];  r[7]  = m[13];
    r[8] = m[2]; r[9] = m[6]; r[10] = m[10]; r[11] = m[14];
    this.device.queue.writeBuffer(this._instanceBuffer, objectIndex * RENDER_INSTANCE_BYTES, r);
    if (this._objectCenters[objectIndex]) {
      this._objectCenters[objectIndex][0] = m[12];
      this._objectCenters[objectIndex][1] = m[13];
      this._objectCenters[objectIndex][2] = m[14];
    }
  }

  setEnvironment(envDesc = {}) {
    if (typeof envDesc === 'string') {
      envDesc = { preset: envDesc };
    }
    const presetKey = envDesc.preset ?? envDesc.modeName ?? (typeof envDesc.mode === 'string' ? envDesc.mode : null);
    const base = (presetKey && ENVIRONMENT_PRESETS[presetKey]) ? ENVIRONMENT_PRESETS[presetKey] : this._env;

    const next = {
      ...base,
      ...envDesc,
    };

    if (typeof next.mode === 'string') {
      next.mode = ENV_MODES[next.mode] ?? ENV_MODES.coastal;
    } else if (presetKey && ENV_MODES[presetKey] !== undefined) {
      next.mode = ENV_MODES[presetKey];
    }

    if (envDesc.sunDir) {
      next.sunDir = vec3.normalize(envDesc.sunDir);
    } else if (envDesc.sunElevation !== undefined || envDesc.sunAzimuth !== undefined || presetKey) {
      next.sunDir = sunDirFromAngles(next.sunElevation ?? 28, next.sunAzimuth ?? 42);
    }

    if (envDesc.sunColor) next.sunColor = parseColorLinear(envDesc.sunColor, base.sunColor, true);
    if (envDesc.skyZenith) next.skyZenith = parseColorLinear(envDesc.skyZenith, base.skyZenith, true);
    if (envDesc.skyHorizon) next.skyHorizon = parseColorLinear(envDesc.skyHorizon, base.skyHorizon, true);
    if (envDesc.groundColor) next.groundColor = parseColorLinear(envDesc.groundColor, base.groundColor, true);

    if (Array.isArray(envDesc.lights)) {
      this.setLights(envDesc.lights);
    }

    this._env = next;
    this._writeBloomUniforms();
  }

  setLights(lights = []) {
    this._lights = Array.isArray(lights) ? lights.slice(0, MAX_LIGHTS) : [];
  }

  updateLight(index, lightDesc) {
    if (index < 0 || index >= MAX_LIGHTS) return;
    this._lights[index] = { ...(this._lights[index] || {}), ...lightDesc };
  }

  setAOVMode(mode) {
    if (typeof mode === 'string') {
      const m = AOV_MODES[mode] ?? AOV_MODES[mode.toLowerCase()];
      this._aovMode = m !== undefined ? m : 0;
    } else {
      this._aovMode = Math.max(0, Math.min(7, Number(mode) | 0));
    }
    const names = Object.keys(AOV_MODES);
    this._telemetry.aovMode = names.find((k) => AOV_MODES[k] === this._aovMode) ?? 'beauty';
  }

  // ==========================================================================
  // Author Programmability Escape Hatches (Arbitrary WGSL Compute & Render!)
  // ==========================================================================
  addComputePass(desc) {
    if (!this.device) throw new Error('WebGpuCinemaRenderer.addComputePass() called before init().');
    if (!desc || !desc.id || !desc.wgsl) {
      throw new Error('addComputePass requires { id, wgsl }.');
    }
    if (this._customComputePasses.has(desc.id)) {
      this.removeCustomPass(desc.id);
    }

    const module = this.device.createShaderModule({
      label: desc.label ?? `gelatin4.custom.compute.${desc.id}`,
      code: desc.wgsl,
    });

    let bindGroupLayout = null;
    let layout = 'auto';
    if (Array.isArray(desc.bindGroupLayoutEntries)) {
      bindGroupLayout = this.device.createBindGroupLayout({
        label: `gelatin4.custom.computeBgl.${desc.id}`,
        entries: desc.bindGroupLayoutEntries,
      });
      layout = this.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    }

    const pipeline = this.device.createComputePipeline({
      label: desc.label ?? `gelatin4.custom.computePipe.${desc.id}`,
      layout,
      compute: { module, entryPoint: desc.entryPoint ?? 'main' },
    });

    if (!bindGroupLayout) {
      try { bindGroupLayout = pipeline.getBindGroupLayout(0); } catch {}
    }

    const resources = desc.createResources
      ? desc.createResources({
          device: this.device,
          queue: this.device.queue,
          pipeline,
          bindGroupLayout,
          frameUniformBuffer: this._frameBuffer,
          renderer: this,
        })
      : {};

    const entry = {
      id: desc.id,
      kind: 'compute',
      pipeline,
      bindGroupLayout,
      workgroups: desc.workgroups ?? [1, 1, 1],
      updateUniforms: desc.updateUniforms ?? null,
      resources,
    };
    this._customComputePasses.set(desc.id, entry);
    this._telemetry.customPasses = this._customComputePasses.size + this._customRenderPasses.size;
    return entry;
  }

  addRenderPass(desc) {
    if (!this.device) throw new Error('WebGpuCinemaRenderer.addRenderPass() called before init().');
    if (!desc || !desc.id || !desc.wgsl) {
      throw new Error('addRenderPass requires { id, wgsl }.');
    }
    if (this._customRenderPasses.has(desc.id)) {
      this.removeCustomPass(desc.id);
    }

    const stage = desc.stage === 'transparent' ? 'transparent' : 'postOpaque';
    const module = this.device.createShaderModule({
      label: desc.label ?? `gelatin4.custom.render.${desc.id}`,
      code: desc.wgsl,
    });

    let bindGroupLayout = null;
    let layout = 'auto';
    if (desc.includeFrameBindGroup) {
      const bgls = [this._bgl.frameOnly];
      if (Array.isArray(desc.bindGroupLayoutEntries)) {
        bindGroupLayout = this.device.createBindGroupLayout({
          label: `gelatin4.custom.renderBgl.${desc.id}`,
          entries: desc.bindGroupLayoutEntries,
        });
        bgls.push(bindGroupLayout);
      }
      layout = this.device.createPipelineLayout({ bindGroupLayouts: bgls });
    } else if (Array.isArray(desc.bindGroupLayoutEntries)) {
      bindGroupLayout = this.device.createBindGroupLayout({
        label: `gelatin4.custom.renderBgl.${desc.id}`,
        entries: desc.bindGroupLayoutEntries,
      });
      layout = this.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    }

    const blend = resolveBlendState(desc.blend);
    const pipeline = this.device.createRenderPipeline({
      label: desc.label ?? `gelatin4.custom.renderPipe.${desc.id}`,
      layout,
      vertex: {
        module,
        entryPoint: desc.vertexEntry ?? 'vs_main',
        buffers: desc.vertexBuffers ?? [],
      },
      fragment: {
        module,
        entryPoint: desc.fragmentEntry ?? 'fs_main',
        targets: [{ format: 'rgba16float', blend }],
      },
      primitive: {
        topology: desc.topology ?? 'triangle-list',
        cullMode: desc.cullMode ?? 'none',
        frontFace: desc.frontFace ?? 'ccw',
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: desc.depthWrite ?? false,
        depthCompare: desc.depthCompare ?? 'greater-equal',
      },
    });

    if (!bindGroupLayout) {
      const grpIdx = desc.includeFrameBindGroup ? 1 : 0;
      try { bindGroupLayout = pipeline.getBindGroupLayout(grpIdx); } catch {}
    }

    const resources = desc.createResources
      ? desc.createResources({
          device: this.device,
          queue: this.device.queue,
          pipeline,
          bindGroupLayout,
          frameUniformBuffer: this._frameBuffer,
          renderer: this,
        })
      : {};

    const entry = {
      id: desc.id,
      kind: 'render',
      stage,
      pipeline,
      bindGroupLayout,
      includeFrameBindGroup: Boolean(desc.includeFrameBindGroup),
      updateUniforms: desc.updateUniforms ?? null,
      draw: desc.draw ?? null,
      resources,
    };
    this._customRenderPasses.set(desc.id, entry);
    this._telemetry.customPasses = this._customComputePasses.size + this._customRenderPasses.size;
    return entry;
  }

  removeCustomPass(id) {
    const destroyRes = (entry) => {
      if (!entry?.resources) return;
      if (typeof entry.resources.destroy === 'function') {
        try { entry.resources.destroy(); } catch {}
      } else {
        for (const list of [entry.resources.buffers, entry.resources.textures]) {
          if (Array.isArray(list)) {
            for (const item of list) { try { item?.destroy?.(); } catch {} }
          }
        }
      }
    };
    if (this._customComputePasses.has(id)) {
      destroyRes(this._customComputePasses.get(id));
      this._customComputePasses.delete(id);
    }
    if (this._customRenderPasses.has(id)) {
      destroyRes(this._customRenderPasses.get(id));
      this._customRenderPasses.delete(id);
    }
    this._telemetry.customPasses = this._customComputePasses.size + this._customRenderPasses.size;
  }

  clearCustomPasses() {
    for (const id of [...this._customComputePasses.keys()]) this.removeCustomPass(id);
    for (const id of [...this._customRenderPasses.keys()]) this.removeCustomPass(id);
  }

  // ==========================================================================
  // Per-Frame Uniform Packing & Full 7-Stage Cinema Render Graph Execution
  // ==========================================================================
  _updateFrameUniforms(camera, timeSec) {
    const camPos = camera.pos ?? camera.position ?? camera.eye ?? [0, 3, 10];
    const camTarget = camera.target ?? camera.lookAt ?? [0, 0, 0];
    const camUpIn = camera.up ?? [0, 1, 0];
    const rawFov = camera.fovY ?? camera.fov ?? 48;
    const fovRad = rawFov > 3.2 ? (rawFov * Math.PI) / 180 : rawFov;
    const aspect = this.width / Math.max(1, this.height);
    const nearP = camera.near ?? 0.05;
    const farP = camera.far ?? 1500.0;

    const suppliedVP = camera.viewProjReversedZ ?? camera.viewProj;
    if (suppliedVP) {
      this._vpMat.set(suppliedVP);
    } else {
      const view = camera.view ? (this._viewMat.set(camera.view), this._viewMat) : mat4.lookAt(camPos, camTarget, camUpIn, this._viewMat);
      const suppliedProj = camera.projReversedZ ?? camera.proj;
      const proj = suppliedProj ? (this._projMat.set(suppliedProj), this._projMat) : mat4.perspectiveReversedZ(fovRad, aspect, nearP, farP, this._projMat);
      mat4.multiply(proj, view, this._vpMat);
    }
    mat4.invert(this._vpMat, this._invVpMat);

    // Exact camera world basis for analytical sky & glass refraction
    const fwd = vec3.normalize(vec3.sub(camTarget, camPos));
    const rightUnit = vec3.normalize(vec3.cross(fwd, camUpIn));
    const upUnit = vec3.cross(rightUnit, fwd);
    const tanHalf = Math.tan(fovRad * 0.5);

    // Texel-snapped directional shadow map VP tightly enclosing shadow-casting scene bounds
    const env = this._env;
    const sunDir = vec3.normalize(env.sunDir ?? [0.4, 0.6, 0.65]);
    const sbCenter = this._shadowBounds.center;
    const fitR = Math.max(0.08, Math.min(140.0, this._shadowBounds.radius * 1.12));
    const lightUp = Math.abs(sunDir[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
    const lightEye = [
      sbCenter[0] + sunDir[0] * fitR * 2.4,
      sbCenter[1] + sunDir[1] * fitR * 2.4,
      sbCenter[2] + sunDir[2] * fitR * 2.4,
    ];
    mat4.lookAt(lightEye, sbCenter, lightUp, this._shadowView);
    mat4.ortho01(-fitR, fitR, -fitR, fitR, fitR * 0.1, fitR * 5.2, this._shadowProj);
    mat4.multiply(this._shadowProj, this._shadowView, this._shadowVp);

    // Shadow texel snapping in NDC space to eliminate shadow swimming during camera motion!
    const halfMap = SHADOW_MAP_SIZE * 0.5;
    const ox = this._shadowVp[12] * halfMap;
    const oy = this._shadowVp[13] * halfMap;
    this._shadowVp[12] += (Math.round(ox) - ox) / halfMap;
    this._shadowVp[13] += (Math.round(oy) - oy) / halfMap;

    extractReversedZFrustumPlanes(this._vpMat, this._frustumPlanes);

    const f = this._frameF32;
    const u = this._frameU32;

    // [0..15] viewProj, [16..31] invViewProj, [32..47] shadowViewProj
    f.set(this._vpMat, 0);
    f.set(this._invVpMat, 16);
    f.set(this._shadowVp, 32);

    // [48..51] camPosTime
    f[48] = camPos[0]; f[49] = camPos[1]; f[50] = camPos[2]; f[51] = timeSec;
    // [52..55] camRightNear
    f[52] = rightUnit[0] * tanHalf * aspect;
    f[53] = rightUnit[1] * tanHalf * aspect;
    f[54] = rightUnit[2] * tanHalf * aspect;
    f[55] = nearP;
    // [56..59] camUpFar
    f[56] = upUnit[0] * tanHalf;
    f[57] = upUnit[1] * tanHalf;
    f[58] = upUnit[2] * tanHalf;
    f[59] = farP;
    // [60..63] camFwdFov
    f[60] = fwd[0]; f[61] = fwd[1]; f[62] = fwd[2]; f[63] = fovRad;
    // [64..67] viewport
    f[64] = this.width; f[65] = this.height; f[66] = 1 / this.width; f[67] = 1 / this.height;
    // [68..71] sunDirPower
    f[68] = sunDir[0]; f[69] = sunDir[1]; f[70] = sunDir[2]; f[71] = env.sunIntensity ?? 4.0;
    // [72..75] sunColorAmb
    f[72] = env.sunColor[0]; f[73] = env.sunColor[1]; f[74] = env.sunColor[2]; f[75] = env.ambientIntensity ?? 0.9;
    // [76..79] skyZenith + cloudCoverage
    f[76] = env.skyZenith[0]; f[77] = env.skyZenith[1]; f[78] = env.skyZenith[2]; f[79] = env.cloudCoverage ?? 0.4;
    // [80..83] skyHorizon + fogDensity
    f[80] = env.skyHorizon[0]; f[81] = env.skyHorizon[1]; f[82] = env.skyHorizon[2]; f[83] = env.fogDensity ?? 0.002;
    // [84..87] groundFog + fogHeightFalloff
    f[84] = env.groundColor[0]; f[85] = env.groundColor[1]; f[86] = env.groundColor[2]; f[87] = env.fogHeightFalloff ?? 0.035;
    // [88..91] waterWind
    const wDir = env.windDir ?? [0.85, 0.52];
    const wLen = Math.hypot(wDir[0], wDir[1]) || 1.0;
    f[88] = env.waterLevel ?? 0.0;
    f[89] = env.windSpeed ?? 8.0;
    f[90] = wDir[0] / wLen;
    f[91] = wDir[1] / wLen;
    // [92..95] renderParams
    f[92] = env.exposure ?? 1.08;
    f[93] = env.bloomStrength ?? 0.22;
    f[94] = env.bloomThreshold ?? 1.15;
    f[95] = env.vignette ?? 0.10;
    // [96..99] modeParams (u32!)
    u[96] = env.mode ?? 0;
    u[97] = this._aovMode;
    u[98] = Math.min(this._lights.length, MAX_LIGHTS);
    u[99] = this._frameIndex >>> 0;

    // [100..123] 3 Analytic Studio Softboxes
    const boxes = env.softboxes ?? DEFAULT_STUDIO_SOFTBOXES;
    for (let b = 0; b < 3; b++) {
      const box = boxes[b] ?? DEFAULT_STUDIO_SOFTBOXES[b];
      const bd = vec3.normalize(box.dir ?? [0, 1, 0]);
      const bc = parseColorLinear(box.color, [1, 1, 1], true);
      const off = 100 + b * 8;
      f[off + 0] = bd[0]; f[off + 1] = bd[1]; f[off + 2] = bd[2]; f[off + 3] = box.intensity ?? 2.0;
      f[off + 4] = bc[0]; f[off + 5] = bc[1]; f[off + 6] = bc[2]; f[off + 7] = box.width ?? 0.28;
    }

    // [124..127] shadowParams (auto-scaled bias works from 4cm watch to 100m lighthouse!)
    f[124] = SHADOW_MAP_SIZE;
    f[125] = Math.max(0.00015, Math.min(0.065, fitR * 0.0018));
    f[126] = 0.00065;
    f[127] = env.shadowStrength ?? 1.0;

    // [128..255] Up to 8 Dynamic Point / Spot Lights (16 floats each)
    for (let li = 0; li < MAX_LIGHTS; li++) {
      const off = 128 + li * 16;
      const lt = this._lights[li];
      if (!lt || lt.enabled === false) {
        f[off + 15] = 0.0;
        continue;
      }
      const lp = lt.pos ?? lt.position ?? [0, 5, 0];
      const lc = parseColorLinear(lt.color, [1.0, 0.85, 0.55], true);
      const power = lt.intensity ?? lt.power ?? 10.0;
      const range = lt.range ?? 45.0;
      const isSpot = Boolean(lt.dir || lt.direction || lt.type === 'spot');
      const ld = isSpot ? vec3.normalize(lt.dir ?? lt.direction ?? [0, -1, 0]) : [0, -1, 0];
      const outerRad = lt.outerCone ?? lt.angle ?? 0.45;
      const innerRad = lt.innerCone ?? (outerRad * 0.65);

      f[off + 0] = lp[0]; f[off + 1] = lp[1]; f[off + 2] = lp[2]; f[off + 3] = range;
      f[off + 4] = lc[0]; f[off + 5] = lc[1]; f[off + 6] = lc[2]; f[off + 7] = power;
      f[off + 8] = ld[0]; f[off + 9] = ld[1]; f[off + 10] = ld[2]; f[off + 11] = isSpot ? Math.cos(outerRad) : -2.0;
      f[off + 12] = isSpot ? Math.cos(innerRad) : -2.0;
      f[off + 13] = lt.radius ?? 0.25;
      f[off + 14] = 0.0;
      f[off + 15] = 1.0;
    }

    this.device.queue.writeBuffer(this._frameBuffer, 0, this._frameBuf);
    return camPos;
  }

  render(camera, timeSec = 0) {
    if (!this.initialized || this.disposed) return;

    const tStart = performance.now();
    const dt = this._frameIndex === 0 ? 1 / 60 : Math.max(0.0001, Math.min(0.1, timeSec - this._lastTime));
    this._lastTime = timeSec;

    // 0. Upload frame uniforms (camera, Reversed-Z VP, shadow VP, atmosphere, 8 lights)
    const camPos = this._updateFrameUniforms(camera, timeSec);

    // Update scatter cull uniforms
    for (let i = 0; i < this._scatterLayers.length; i++) {
      const sl = this._scatterLayers[i];
      const cf = this._cullF32;
      const cu = this._cullU32;
      cf.set(this._frustumPlanes, 0);
      cu[24] = sl.count;
      cu[25] = sl.indexCount;
      cu[26] = sl.firstIndex;
      cu[27] = sl.baseVertex >>> 0;
      cf[28] = camPos[0]; cf[29] = camPos[1]; cf[30] = camPos[2]; cf[31] = sl.maxDrawDist;
      cf[32] = sl.bounds.center[0]; cf[33] = sl.bounds.center[1]; cf[34] = sl.bounds.center[2]; cf[35] = sl.bounds.radius;
      this.device.queue.writeBuffer(sl.cullUniformBuf, 0, this._cullBuf);
    }

    // Update author custom pass uniforms before command encoding
    const passCtx = {
      device: this.device,
      queue: this.device.queue,
      time: timeSec,
      dt,
      camera,
      frameIndex: this._frameIndex,
      width: this.width,
      height: this.height,
    };
    for (const cp of this._customComputePasses.values()) {
      cp.updateUniforms?.({ ...passCtx, resources: cp.resources });
    }
    for (const rp of this._customRenderPasses.values()) {
      rp.updateUniforms?.({ ...passCtx, resources: rp.resources });
    }

    const encoder = this.device.createCommandEncoder({ label: 'gelatin4.frameEncoder' });
    let drawCalls = 0;
    let triangles = this._baseSceneTriangles ?? 0;

    // ------------------------------------------------------------------------
    // Stage 1: Author Custom Compute Passes (e.g., 100k curl-field particles!)
    // ------------------------------------------------------------------------
    if (this._customComputePasses.size > 0) {
      for (const cp of this._customComputePasses.values()) {
        const pass = encoder.beginComputePass({ label: `gelatin4.custom.cs.${cp.id}` });
        pass.setPipeline(cp.pipeline);
        if (cp.resources?.bindGroups) {
          for (let bi = 0; bi < cp.resources.bindGroups.length; bi++) {
            if (cp.resources.bindGroups[bi]) pass.setBindGroup(bi, cp.resources.bindGroups[bi]);
          }
        } else if (cp.resources?.bindGroup) {
          pass.setBindGroup(0, cp.resources.bindGroup);
        }
        const wg = typeof cp.workgroups === 'function'
          ? cp.workgroups({ ...passCtx, resources: cp.resources })
          : cp.workgroups;
        pass.dispatchWorkgroups(wg[0] ?? 1, wg[1] ?? 1, wg[2] ?? 1);
        pass.end();
      }
    }

    // ------------------------------------------------------------------------
    // Stage 2: GPU Compute Frustum Culling + Indirect Draw Compaction
    // ------------------------------------------------------------------------
    if (this._scatterLayers.length > 0) {
      for (const sl of this._scatterLayers) {
        // Reset indirect args to [indexCount, 0, firstIndex, baseVertex, 0] (firstInstance = 0!)
        encoder.copyBufferToBuffer(sl.initArgsBuf, 0, sl.indirectBuf, 0, 20);
      }
      const cullPass = encoder.beginComputePass({ label: 'gelatin4.cullScatter' });
      cullPass.setPipeline(this._pipelines.cullScatter);
      for (const sl of this._scatterLayers) {
        cullPass.setBindGroup(0, sl.cullBg);
        cullPass.dispatchWorkgroups(Math.ceil(sl.count / 64), 1, 1);
      }
      cullPass.end();
    }

    // ------------------------------------------------------------------------
    // Stage 3: Directional Shadow Map Pass (2048x2048 depth32float, forward-Z)
    // ------------------------------------------------------------------------
    const hasGeo = Boolean(this._vertexBuffer && this._indexBuffer);
    {
      const spass = encoder.beginRenderPass({
        label: 'gelatin4.pass.shadow',
        colorAttachments: [],
        depthStencilAttachment: {
          view: this._shadowView,
          depthClearValue: 1.0, // Forward-Z shadow map!
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      if (hasGeo) {
        spass.setVertexBuffer(0, this._vertexBuffer);
        spass.setIndexBuffer(this._indexBuffer, 'uint32');
        spass.setBindGroup(0, this._bg.shadowScene);

        if (this._opaqueDraws.length > 0) {
          spass.setPipeline(this._pipelines.shadowMeshOpaque);
          spass.setBindGroup(1, this._bg.meshInst);
          for (let i = 0; i < this._opaqueDraws.length; i++) {
            const d = this._opaqueDraws[i];
            if (!d.castShadow) continue;
            spass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            drawCalls++;
          }
        }
        if (this._cutoutDraws.length > 0) {
          spass.setPipeline(this._pipelines.shadowMeshCutout);
          spass.setBindGroup(1, this._bg.meshInst);
          for (let i = 0; i < this._cutoutDraws.length; i++) {
            const d = this._cutoutDraws[i];
            if (!d.castShadow) continue;
            spass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            drawCalls++;
          }
        }
        // Scatter shadow casters draw all records directly so off-screen trees still cast shadows into view!
        for (let i = 0; i < this._scatterLayers.length; i++) {
          const sl = this._scatterLayers[i];
          if (!sl.castShadow) continue;
          spass.setPipeline(sl.isCutout ? this._pipelines.shadowScatterCutout : this._pipelines.shadowScatterOpaque);
          spass.setBindGroup(1, sl.shadowBg);
          spass.drawIndexed(sl.indexCount, sl.count, sl.firstIndex, sl.baseVertex, 0);
          drawCalls++;
        }
      }
      spass.end();
    }

    // ------------------------------------------------------------------------
    // Stage 4: Main HDR Pass (rgba16float + Reversed-Z depth32float clear 0.0!)
    //   Sky Dome -> Opaque Meshes -> Cutout -> GPU-Culled Scatter -> postOpaque Custom Passes
    // ------------------------------------------------------------------------
    {
      const mpass = encoder.beginRenderPass({
        label: 'gelatin4.pass.mainHdr',
        colorAttachments: [{
          view: this._hdrView,
          clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: this._depthView,
          depthClearValue: 0.0, // Reversed-Z!
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });

      // 4A. Physical Sky Dome / Studio Cyclorama (z = 0.0, greater-equal, depthWrite: false)
      mpass.setPipeline(this._pipelines.sky);
      mpass.setBindGroup(0, this._bg.frameOnly);
      mpass.draw(3, 1, 0, 0);
      drawCalls++;

      if (hasGeo) {
        mpass.setVertexBuffer(0, this._vertexBuffer);
        mpass.setIndexBuffer(this._indexBuffer, 'uint32');
        mpass.setBindGroup(0, this._bg.mainScene);

        // 4B. Opaque Standard Meshes
        if (this._opaqueDraws.length > 0) {
          mpass.setPipeline(this._pipelines.pbrMeshOpaque);
          mpass.setBindGroup(1, this._bg.meshInst);
          for (let i = 0; i < this._opaqueDraws.length; i++) {
            const d = this._opaqueDraws[i];
            mpass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            drawCalls++;
          }
        }

        // 4C. Cutout Foliage / Double-Sided Standard Meshes
        if (this._cutoutDraws.length > 0) {
          mpass.setPipeline(this._pipelines.pbrMeshCutout);
          mpass.setBindGroup(1, this._bg.meshInst);
          for (let i = 0; i < this._cutoutDraws.length; i++) {
            const d = this._cutoutDraws[i];
            mpass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            drawCalls++;
          }
        }

        // 4D. GPU-Culled Scatter Layers via drawIndexedIndirect (firstInstance = 0!)
        for (let i = 0; i < this._scatterLayers.length; i++) {
          const sl = this._scatterLayers[i];
          mpass.setPipeline(sl.isCutout ? this._pipelines.pbrScatterCutout : this._pipelines.pbrScatterOpaque);
          mpass.setBindGroup(1, sl.drawBg);
          mpass.drawIndexedIndirect(sl.indirectBuf, 0);
          drawCalls++;
          triangles += Math.round((sl.indexCount / 3) * sl.lastVisibleCount);
        }
      }

      // 4E. Author postOpaque Custom Render Passes
      for (const rp of this._customRenderPasses.values()) {
        if (rp.stage !== 'postOpaque') continue;
        mpass.setPipeline(rp.pipeline);
        if (rp.includeFrameBindGroup) mpass.setBindGroup(0, this._bg.frameOnly);
        rp.draw?.(mpass, {
          ...passCtx,
          pipeline: rp.pipeline,
          resources: rp.resources,
          frameBindGroup: this._bg.frameOnly,
        });
        drawCalls++;
      }

      mpass.end();
    }

    // ------------------------------------------------------------------------
    // Stage 5 & 6: Copy Opaque HDR + Depth -> Water -> Optical Glass -> Transparent Custom Passes
    // ------------------------------------------------------------------------
    let hasCustomTrans = false;
    for (const rp of this._customRenderPasses.values()) {
      if (rp.stage === 'transparent') { hasCustomTrans = true; break; }
    }
    const needsTransparentPass = this._waterDraws.length > 0 || this._glassDraws.length > 0 || hasCustomTrans;

    if (needsTransparentPass) {
      // Safari-safe full-subresource copy -> zero read/write feedback hazard!
      encoder.copyTextureToTexture(
        { texture: this._hdrTex },
        { texture: this._opaqueCopyTex },
        [this.width, this.height, 1]
      );
      encoder.copyTextureToTexture(
        { texture: this._depthTex },
        { texture: this._opaqueDepthCopyTex },
        [this.width, this.height, 1]
      );

      const tpass = encoder.beginRenderPass({
        label: 'gelatin4.pass.waterAndGlass',
        colorAttachments: [{
          view: this._hdrView,
          loadOp: 'load',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: this._depthView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
      });

      if (hasGeo) {
        tpass.setVertexBuffer(0, this._vertexBuffer);
        tpass.setIndexBuffer(this._indexBuffer, 'uint32');
        tpass.setBindGroup(0, this._bg.transparentScene);
        tpass.setBindGroup(1, this._bg.meshInst);

        // 6A. Living Procedural Ocean (Gerstner waves + refraction + Beer-Lambert + caustics + foam)
        if (this._waterDraws.length > 0) {
          tpass.setPipeline(this._pipelines.water);
          for (let i = 0; i < this._waterDraws.length; i++) {
            const d = this._waterDraws[i];
            tpass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            drawCalls++;
          }
        }

        // 6B. Optical Glass / Watch Sapphire / Fresnel Lens (sorted back-to-front, back-face -> front-face!)
        if (this._glassDraws.length > 0) {
          for (let i = 0; i < this._glassDraws.length; i++) {
            const d = this._glassDraws[i];
            const c = this._objectCenters[d.objectIndex];
            const dx = c[0] - camPos[0], dy = c[1] - camPos[1], dz = c[2] - camPos[2];
            d.dist2 = dx * dx + dy * dy + dz * dz;
          }
          if (this._glassDraws.length > 1) {
            this._glassDraws.sort((a, b) => b.dist2 - a.dist2);
          }

          for (let i = 0; i < this._glassDraws.length; i++) {
            const d = this._glassDraws[i];
            tpass.setPipeline(this._pipelines.glassBack);
            tpass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            tpass.setPipeline(this._pipelines.glassFront);
            tpass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
            drawCalls += 2;
          }
        }
      }

      // 6C. Author transparent Custom Render Passes (e.g., glowing HDR particles, volumetric beams!)
      for (const rp of this._customRenderPasses.values()) {
        if (rp.stage !== 'transparent') continue;
        tpass.setPipeline(rp.pipeline);
        if (rp.includeFrameBindGroup) tpass.setBindGroup(0, this._bg.frameOnly);
        rp.draw?.(tpass, {
          ...passCtx,
          pipeline: rp.pipeline,
          resources: rp.resources,
          frameBindGroup: this._bg.frameOnly,
        });
        drawCalls++;
      }

      tpass.end();
    }

    // ------------------------------------------------------------------------
    // Stage 7: Half-Res Karis Bloom (Bright -> Blur H -> Blur V) + AgX Composite
    // ------------------------------------------------------------------------
    if (this._aovMode === 0 && (this._env.bloomStrength ?? 0.22) > 0.001) {
      const bBright = encoder.beginRenderPass({
        label: 'gelatin4.pass.bloomBright',
        colorAttachments: [{ view: this._bloomViewA, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      bBright.setPipeline(this._pipelines.bloomBright);
      bBright.setBindGroup(0, this._bg.bloomBright);
      bBright.draw(3, 1, 0, 0);
      bBright.end();

      const bH = encoder.beginRenderPass({
        label: 'gelatin4.pass.bloomBlurH',
        colorAttachments: [{ view: this._bloomViewB, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      bH.setPipeline(this._pipelines.bloomBlur);
      bH.setBindGroup(0, this._bg.bloomBlurH);
      bH.draw(3, 1, 0, 0);
      bH.end();

      const bV = encoder.beginRenderPass({
        label: 'gelatin4.pass.bloomBlurV',
        colorAttachments: [{ view: this._bloomViewA, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      bV.setPipeline(this._pipelines.bloomBlur);
      bV.setBindGroup(0, this._bg.bloomBlurV);
      bV.draw(3, 1, 0, 0);
      bV.end();
      drawCalls += 3;
    }

    // Final AgX Filmic Punchy Composite -> Swapchain!
    const swapView = this.context.getCurrentTexture().createView();
    const compPass = encoder.beginRenderPass({
      label: 'gelatin4.pass.compositeAgx',
      colorAttachments: [{
        view: swapView,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    compPass.setPipeline(this._pipelines.composite);
    compPass.setBindGroup(0, this._bg.composite);
    compPass.draw(3, 1, 0, 0);
    compPass.end();
    drawCalls++;

    // Periodic non-blocking GPU cull count readback (every 30 frames, zero stall!)
    const doCullReadback =
      this._scatterLayers.length > 0 &&
      !this._cullReadbackPending &&
      (this._frameIndex % 30 === 0);
    if (doCullReadback) {
      for (const sl of this._scatterLayers) {
        encoder.copyBufferToBuffer(sl.indirectBuf, 0, sl.readbackBuf, 0, 20);
      }
    }

    this.device.queue.submit([encoder.finish()]);

    if (doCullReadback) {
      this._cullReadbackPending = true;
      const layersSnapshot = this._scatterLayers.slice();
      Promise.all(
        layersSnapshot.map(async (sl) => {
          try {
            await sl.readbackBuf.mapAsync(GPUMapMode.READ);
            const u32 = new Uint32Array(sl.readbackBuf.getMappedRange(0, 20));
            const vis = u32[1];
            sl.readbackBuf.unmap();
            sl.lastVisibleCount = vis;
            return Math.max(0, sl.count - vis);
          } catch {
            return 0;
          }
        })
      ).then((culledCounts) => {
        if (!this.disposed) {
          this._telemetry.culledInstances = culledCounts.reduce((a, b) => a + b, 0);
        }
        this._cullReadbackPending = false;
      });
    }

    // Update CPU telemetry metrics
    const tEnd = performance.now();
    this._telemetry.cpuSubmitMs = tEnd - tStart;
    this._telemetry.drawCalls = drawCalls;
    this._telemetry.triangles = triangles;

    if (this._lastFrameStamp > 0) {
      const fms = tEnd - this._lastFrameStamp;
      this._frameTimes[this._frameTimeCursor] = fms;
      this._frameTimeCursor = (this._frameTimeCursor + 1) % this._frameTimes.length;
      if (this._frameTimeCount < this._frameTimes.length) this._frameTimeCount++;
      this._computeFramePercentiles();
    }
    this._lastFrameStamp = tEnd;
    this._frameIndex++;
  }

  /**
   * On-demand exact GPU pixel picking (`r32uint` stablePickId readback).
   */
  async pickAt(x, y) {
    if (!this.initialized || this.disposed || !this._vertexBuffer) {
      return { hit: false, pickId: 0, objectId: null, objectIndex: -1 };
    }
    const px = Math.max(0, Math.min(this.width - 1, Math.floor(x)));
    const py = Math.max(0, Math.min(this.height - 1, Math.floor(y)));

    // Lazily create pick targets on first pickAt() call
    if (!this._pickTex) {
      this._pickTex = this.device.createTexture({
        label: 'gelatin4.rt.pickId',
        size: [this.width, this.height, 1],
        format: 'r32uint',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      this._pickView = this._pickTex.createView();
      this._pickDepthTex = this.device.createTexture({
        label: 'gelatin4.rt.pickDepth',
        size: [this.width, this.height, 1],
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this._pickDepthView = this._pickDepthTex.createView();
    }
    if (!this._pickReadbackBuf) {
      this._pickReadbackBuf = this.device.createBuffer({
        label: 'gelatin4.pick.readback',
        size: 256, // WebGPU bytesPerRow minimum alignment is 256 bytes!
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }

    const encoder = this.device.createCommandEncoder({ label: 'gelatin4.pickEncoder' });
    const pass = encoder.beginRenderPass({
      label: 'gelatin4.pass.pick',
      colorAttachments: [{
        view: this._pickView,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this._pickDepthView,
        depthClearValue: 0.0, // Reversed-Z!
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    pass.setVertexBuffer(0, this._vertexBuffer);
    pass.setIndexBuffer(this._indexBuffer, 'uint32');
    pass.setBindGroup(0, this._bg.pickScene);

    if (this._allPickDraws.length > 0) {
      pass.setPipeline(this._pipelines.pickMesh);
      pass.setBindGroup(1, this._bg.meshInst);
      for (let i = 0; i < this._allPickDraws.length; i++) {
        const d = this._allPickDraws[i];
        pass.drawIndexed(d.indexCount, 1, d.firstIndex, d.baseVertex, d.objectIndex);
      }
    }
    for (let i = 0; i < this._scatterLayers.length; i++) {
      const sl = this._scatterLayers[i];
      pass.setPipeline(this._pipelines.pickScatter);
      pass.setBindGroup(1, sl.drawBg);
      pass.drawIndexedIndirect(sl.indirectBuf, 0);
    }
    pass.end();

    encoder.copyTextureToBuffer(
      { texture: this._pickTex, origin: [px, py, 0] },
      { buffer: this._pickReadbackBuf, bytesPerRow: 256 },
      [1, 1, 1]
    );
    this.device.queue.submit([encoder.finish()]);

    await this._pickReadbackBuf.mapAsync(GPUMapMode.READ);
    const pickId = new Uint32Array(this._pickReadbackBuf.getMappedRange(0, 4))[0];
    this._pickReadbackBuf.unmap();

    return {
      hit: pickId !== 0,
      pickId,
      objectId: this._pickIdToObjectId.get(pickId) ?? null,
      objectIndex: this._pickIdToIndex.get(pickId) ?? -1,
    };
  }

  _computeFramePercentiles() {
    const n = this._frameTimeCount;
    if (n <= 0) return;
    const sorted = Array.from(this._frameTimes.subarray(0, n)).sort((a, b) => a - b);
    const p50 = sorted[Math.floor(n * 0.5)];
    const p95 = sorted[Math.min(n - 1, Math.floor(n * 0.95))];
    this._telemetry.frameMsP50 = Number(p50.toFixed(2));
    this._telemetry.frameMsP95 = Number(p95.toFixed(2));
    this._telemetry.fps = p50 > 0.01 ? Math.round(1000 / p50) : 0;
  }

  _updateVramEstimate() {
    this._vramBytes = this._pbrVramBytes + this._rtVramBytes + this._sceneVramBytes;
    this._telemetry.vramEstimateMB = Number((this._vramBytes / (1024 * 1024)).toFixed(2));
  }

  getTelemetry() {
    return {
      ...this._telemetry,
      cpuSubmitMs: Number(this._telemetry.cpuSubmitMs.toFixed(2)),
    };
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.initialized = false;
    this.clearCustomPasses();
    this._destroySceneBuffers();
    this._destroyRenderTargets();
    try { this.pbrBaker?.destroy(); } catch {}
    for (const res of [
      this._shadowTex,
      this._frameBuffer,
      this._bloomBrightUniformBuf,
      this._bloomBlurHUniformBuf,
      this._bloomBlurVUniformBuf,
      this._materialBuffer,
      this._dummyInstanceBuffer,
      this._dummyScatterBuffer,
      this._dummyVisibleBuffer,
      this._pickReadbackBuf,
    ]) {
      try { res?.destroy(); } catch {}
    }
    try { this.context?.unconfigure(); } catch {}
    try { this.device?.destroy(); } catch {}
    this.device = null;
    this.context = null;
  }
}
