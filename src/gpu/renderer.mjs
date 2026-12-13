// @gelatin/engine/gpu/renderer — WebGpuCinemaRenderer (Baseline WebGPU 1.0)
import {
  VERTEX_STRIDE_FLOATS, VERTEX_STRIDE_BYTES, RENDER_INSTANCE_BYTES, COMPACT_SCATTER_BYTES,
  vec3, mat4, computeBounds, packSceneV2, packCompactScatter,
} from '../core/index.mjs';
import {
  bakeProceduralMaterialArrays, resolveTextureLayer, resolveExternalTexSource, createExternalMaterialArrays,
} from './pbr-baker.mjs';
import { createDefaultHdriFallback, createHdriEnvironment } from './hdri.mjs';
import {
  FRAME_UNIFORM_BYTES, MATERIAL_GPU_BYTES, CULL_UNIFORM_BYTES, BLOOM_UNIFORM_BYTES,
  SSAO_BLUR_UNIFORM_BYTES, SKIN_META_BYTES, MAX_CLUSTER_LIGHTS, CLUSTER_COUNT, CLUSTER_MAX_LIGHTS,
  AOV_MODES, ENV_MODES, SHADOW_WGSL, SHADOW_SKINNED_WGSL, SHADOW_SCATTER_WGSL, SKY_WGSL,
  PBR_MESH_WGSL, PBR_MESH_SKINNED_WGSL, PBR_SCATTER_WGSL, WATER_WGSL, GLASS_WGSL,
  CLUSTER_LIGHTS_WGSL, CULL_COMPUTE_WGSL, DEPTH_RESOLVE_WGSL, SSAO_GEN_WGSL, SSAO_BLUR_WGSL,
  SSR_WGSL, TAA_WGSL, BLOOM_WGSL, COMPOSITE_AGX_WGSL, PICK_MESH_WGSL, PICK_SKINNED_WGSL, PICK_SCATTER_WGSL,
  buildCustomFieldPbrWgsl,
} from './shaders.mjs';

const HALTON_X = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625, 0.3125, 0.8125, 0.1875, 0.6875, 0.4375, 0.9375, 0.03125];
const HALTON_Y = [0.333333, 0.666667, 0.111111, 0.444444, 0.777778, 0.222222, 0.555556, 0.888889, 0.037037, 0.37037, 0.703704, 0.148148, 0.481481, 0.814815, 0.259259, 0.592593];

const MAX_U_LIGHTS = 8;
const SKIN_VB_BYTES = 24;
const VB_STD = Object.freeze({
  arrayStride: VERTEX_STRIDE_BYTES, stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x2' },
    { shaderLocation: 3, offset: 32, format: 'float32x4' },
  ],
});
const VB_SKIN = Object.freeze({
  arrayStride: SKIN_VB_BYTES, stepMode: 'vertex',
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
      r = srgbToLin(clampV(r, 0, 255) / 255); g = srgbToLin(clampV(g, 0, 255) / 255); b = srgbToLin(clampV(b, 0, 255) / 255);
    }
    return [r, g, b];
  }
  if (typeof input === 'number' && Number.isFinite(input)) {
    return [srgbToLin(((input >> 16) & 255) / 255), srgbToLin(((input >> 8) & 255) / 255), srgbToLin((input & 255) / 255)];
  }
  if (typeof input === 'string') {
    let s = input.trim();
    if (s.charCodeAt(0) === 35) s = s.slice(1);
    if (s.length === 3) return [srgbToLin(parseInt(s[0] + s[0], 16) / 255), srgbToLin(parseInt(s[1] + s[1], 16) / 255), srgbToLin(parseInt(s[2] + s[2], 16) / 255)];
    if (s.length >= 6) return [srgbToLin(parseInt(s.slice(0, 2), 16) / 255), srgbToLin(parseInt(s.slice(2, 4), 16) / 255), srgbToLin(parseInt(s.slice(4, 6), 16) / 255)];
  }
  return fallback;
}

function writeColorFast(input, out, i, dr, dg, db, allowHdr) {
  if (input == null) { out[i] = dr; out[i + 1] = dg; out[i + 2] = db; return; }
  if (typeof input === 'object' && input.length >= 3) {
    const r = input[0], g = input[1], b = input[2];
    if (allowHdr || (r <= 1.01 && g <= 1.01 && b <= 1.01)) { out[i] = r; out[i + 1] = g; out[i + 2] = b; return; }
    out[i] = srgbToLin(clampV(r, 0, 255) / 255); out[i + 1] = srgbToLin(clampV(g, 0, 255) / 255); out[i + 2] = srgbToLin(clampV(b, 0, 255) / 255);
    return;
  }
  if (typeof input === 'number' && Number.isFinite(input)) {
    out[i] = srgbToLin(((input >> 16) & 255) / 255); out[i + 1] = srgbToLin(((input >> 8) & 255) / 255); out[i + 2] = srgbToLin((input & 255) / 255);
    return;
  }
  const c = parseColorLinear(input, [dr, dg, db], allowHdr);
  out[i] = c[0]; out[i + 1] = c[1]; out[i + 2] = c[2];
}

function resolveAnisoMode(m) {
  if (!m) return 0;
  if (typeof m === 'number') return m;
  const s = String(m).toLowerCase();
  return (s === 'radial' || s === 'sunburst') ? 1 : (s === 'lathe' || s === 'cylindrical' || s === 'ring') ? 2 : 0;
}

export function packMaterialGpu(desc, out, o = 0, customLayerMap = null) {
  const m = desc || {};
  writeColorFast(m.baseColor ?? m.color ?? m.albedo, out, o, 0.78, 0.78, 0.78, false);
  const r0 = out[o], g0 = out[o + 1], b0 = out[o + 2];
  out[o + 3] = clampV(m.roughness ?? 0.55, 0.02, 1);
  out[o + 4] = clampV(m.metallic ?? m.metalness ?? 0, 0, 1);
  out[o + 5] = clampV(m.clearcoat ?? 0, 0, 1);
  out[o + 6] = clampV(m.clearcoatRoughness ?? 0.08, 0.02, 1);
  out[o + 7] = Math.max(1, m.ior ?? 1.5);
  const em = m.emissive;
  if (em != null) writeColorFast(em, out, o + 8, 0, 0, 0, true);
  else { const v = m.emissiveTexture != null ? 1 : 0; out[o + 8] = v; out[o + 9] = v; out[o + 10] = v; }
  out[o + 11] = m.emissiveIntensity ?? m.emissiveStrength ?? (em != null || m.emissiveTexture != null ? 1 : 0);
  const flags = (m.flags ?? 0) | (m._extFlags ?? 0), isExt = (flags & 1) !== 0;
  out[o + 12] = resolveTextureLayer(m._extLayer ?? m.texture ?? m.textureLayer ?? m.pbrLayer ?? m.layer, customLayerMap);
  out[o + 13] = m.uvScale ?? m.tiling ?? 1;
  const tri = m.triplanar;
  out[o + 14] = typeof tri === 'boolean' ? (tri ? 1 : 0) : (m.triplanarWeight ?? tri ?? 0);
  out[o + 15] = m.normalStrength ?? m.bumpStrength ?? m.normalTexture?.scale ?? 1;
  out[o + 16] = m.edgeWear ?? m.edgeWearStrength ?? m.curvatureWear ?? (isExt ? 0 : 0.3);
  out[o + 17] = m.cavityDarken ?? m.cavityStrength ?? m.cavityAO ?? (isExt ? 0 : 0.6);
  out[o + 18] = m.edgeWearRoughDelta ?? -0.16;
  out[o + 19] = m.aoStrength ?? m.occlusionTexture?.strength ?? 0.85;
  writeColorFast(m.edgeWearColor ?? m.wearColor, out, o + 20, Math.min(1, r0 * 1.32 + 0.1), Math.min(1, g0 * 1.32 + 0.1), Math.min(1, b0 * 1.32 + 0.1), false);
  out[o + 23] = clampV(m.anisotropy ?? 0, -0.95, 0.95);
  out[o + 24] = resolveAnisoMode(m.anisoMode ?? m.brushedMode ?? 0);
  out[o + 25] = m.anisoAngle ?? m.anisoAngleRad ?? 0;
  out[o + 26] = m.shorelineWetness ?? m.wetness ?? 0;
  out[o + 27] = m.moss ?? m.mossTop ?? m.mossAmount ?? 0;
  const trans = clampV(m.transmission ?? 0, 0, 1);
  out[o + 28] = trans;
  out[o + 29] = Math.max(0.001, m.thickness ?? 0.05);
  out[o + 30] = clampV(m.dispersion ?? (trans > 0.1 ? 0.025 : 0), 0, 0.18);
  out[o + 31] = clampV(m.alphaCutoff ?? 0, 0, 1);
  const abs = m.absorption ?? m.beerLambert;
  if (abs != null) writeColorFast(abs, out, o + 32, 0, 0, 0, true);
  else if (trans > 0.1) { out[o + 32] = 0.05; out[o + 33] = 0.025; out[o + 34] = 0.02; }
  else { out[o + 32] = 0; out[o + 33] = 0; out[o + 34] = 0; }
  out[o + 35] = clampV(m.sss ?? m.sssWrap ?? m.subsurface ?? 0, 0, 1);
  out[o + 36] = m.wind ?? m.windAmp ?? 0;
  out[o + 37] = m.windFreq ?? 1.25;
  out[o + 38] = m.doubleSided ? 1 : 0;
  out[o + 39] = flags;
  return out;
}

const sunDirFromAngles = (el, az) => {
  const e = el * (Math.PI / 180), a = az * (Math.PI / 180), ce = Math.cos(e);
  return vec3.normalize([ce * Math.sin(a), Math.sin(e), ce * Math.cos(a)]);
};

const BOXES = [
  { dir: [0.22, 0.92, 0.32], color: [1, 0.98, 0.95], intensity: 3.4, width: 0.34 },
  { dir: [-0.82, 0.38, -0.42], color: [0.76, 0.88, 1], intensity: 2.6, width: 0.22 },
  { dir: [0.78, 0.26, -0.56], color: [1, 0.88, 0.74], intensity: 1.8, width: 0.3 },
];

const mkEnv = (mode, sunElevation, sunAzimuth, sunColor, sunIntensity, ambientIntensity, skyZenith, skyHorizon, groundColor, cloudCoverage, fogDensity, fogHeightFalloff, waterLevel, windSpeed, windDir, exposure, bloomStrength, bloomThreshold, vignette, shadowStrength) => ({
  mode, sunElevation, sunAzimuth, sunColor, sunIntensity, ambientIntensity, skyZenith, skyHorizon, groundColor,
  cloudCoverage, fogDensity, fogHeightFalloff, waterLevel, windSpeed, windDir, exposure, bloomStrength, bloomThreshold, vignette, shadowStrength, softboxes: BOXES,
});

export const ENVIRONMENT_PRESETS = Object.freeze({
  coastal: mkEnv(ENV_MODES.coastal, 28, 42, [1, 0.9, 0.74], 4.2, 0.95, [0.065, 0.22, 0.56], [0.58, 0.74, 0.88], [0.1, 0.16, 0.22], 0.42, 0.0022, 0.035, 0, 8.5, [0.85, 0.52], 1.08, 0.22, 1.15, 0.1, 1),
  dusk: mkEnv(ENV_MODES.dusk, 6.5, 245, [1, 0.46, 0.18], 3.1, 0.72, [0.045, 0.075, 0.22], [0.88, 0.42, 0.22], [0.05, 0.07, 0.12], 0.52, 0.0036, 0.04, 0, 10.5, [0.78, 0.62], 1.12, 0.3, 1, 0.14, 0.95),
  dawn: mkEnv(ENV_MODES.dawn, 11, 85, [1, 0.68, 0.44], 3.4, 0.85, [0.09, 0.18, 0.42], [0.86, 0.62, 0.54], [0.09, 0.12, 0.16], 0.38, 0.0032, 0.045, 0, 6, [0.86, 0.5], 1.08, 0.24, 1.05, 0.11, 0.95),
  night: mkEnv(ENV_MODES.night, 32, 210, [0.46, 0.62, 0.92], 0.65, 0.36, [0.008, 0.016, 0.048], [0.032, 0.055, 0.11], [0.01, 0.02, 0.04], 0.28, 0.0028, 0.035, 0, 7.5, [0.82, 0.57], 1.25, 0.34, 0.85, 0.16, 0.85),
  alpine: mkEnv(ENV_MODES.alpine, 42, 135, [1, 0.96, 0.9], 4.8, 1.05, [0.04, 0.16, 0.52], [0.56, 0.78, 0.96], [0.16, 0.18, 0.2], 0.25, 0.0014, 0.025, 0, 6.5, [0.9, 0.43], 1.02, 0.18, 1.25, 0.08, 1),
  studio: mkEnv(ENV_MODES.studio, 55, 35, [1, 0.98, 0.95], 1.65, 0.85, [0.02, 0.024, 0.032], [0.048, 0.055, 0.072], [0.015, 0.018, 0.024], 0, 0, 0.01, -1000, 0, [1, 0], 1.15, 0.22, 1.15, 0.12, 0.85),
});

const BLEND = {
  additive: { color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } },
  alpha: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
  premultiplied: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
};
const resBlend = (b) => (!b || b === 'none' ? undefined : typeof b === 'object' ? b : BLEND[b]);

export function extractReversedZFrustumPlanes(vp, out) {
  const wp = (i, a, b, c, d) => {
    const iv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out[o] = a * iv; out[o + 1] = b * iv; out[o + 2] = c * iv; out[o + 3] = d * iv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  wp(4, vp[2], vp[6], vp[10], vp[14]);
  wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
}

const destroyAll = (l) => { for (const x of l) try { x?.destroy?.(); } catch {} };

export class WebGpuCinemaRenderer {
  constructor(opts = {}) {
    this.opts = opts;
    this.swapFormat = 'bgra8unorm';
    this.width = this.height = 1;
    this.initialized = this.disposed = false;
    this._msaa = (opts.antialias === false || opts.msaa === 1) ? 1 : 4;
    this._ssao = opts.ssao !== false;
    this._ssgi = opts.ssgi !== false;
    this._ssr = opts.ssr === true;
    this._taa = opts.taa === true;
    this._shadows = opts.shadows !== false;
    this._shSz = clampV(Number(opts.shadowSize) || 1536, 512, 2048);
    this._rt = {}; this._bgl = {}; this._pl = {}; this._pipelines = {}; this._bg = {};
    this._sGen = 0; this._texP = Promise.resolve();
    this._hdriFallback = null; this._hdriEnv = null; this._hdriP = Promise.resolve(); this._hdriGen = 0;
    this._hdriIntensity = 1; this._hdriRotation = 0; this._hdriBg = true;
    this._taaReset = true; this._taaIdx = 0; this._prevDepthValid = false; this._extDepthReq = 0;
    this._prevVpM = new Float32Array(16); this._unjitVpM = new Float32Array(16); this._hasPrevVp = false;
    this._skins = []; this._mMap = new Map(); this._cfp = new Map();
    this._mCache = []; this._slices = []; this._scatterLayers = []; this._centers = [];
    this._idMap = new Map(); this._idxMap = new Map();
    this._shBnd = { center: [0, 0, 0], radius: 35 };
    this._cp = new Map(); this._rp = new Map(); this._sp = new Map();
    this._bO = []; this._bC = []; this._bW = []; this._bSO = []; this._bSC = []; this._bP = [];
    this._dSO = []; this._dSC = []; this._dCF = []; this._dG = []; this._dSP = [];
    this._env = { ...ENVIRONMENT_PRESETS.coastal, sunDir: sunDirFromAngles(28, 42) };
    this._lights = []; this._lCnt = 0; this._lDirty = true;
    this._lSt = new Float32Array(MAX_CLUSTER_LIGHTS * 16);
    this._aovMode = AOV_MODES.beauty;
    this._fi = this._lt = 0;
    this._fBuf = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._fF = new Float32Array(this._fBuf); this._fU = new Uint32Array(this._fBuf);
    this._mSt = new Float32Array(MATERIAL_GPU_BYTES / 4); this._rSt = new Float32Array(12);
    this._cBuf = new ArrayBuffer(CULL_UNIFORM_BYTES);
    this._cF = new Float32Array(this._cBuf); this._cU = new Uint32Array(this._cBuf);
    this._bSt = new ArrayBuffer(5 * 256); this._sbSt = new ArrayBuffer(512); this._mwSt = new Float32Array(4);
    this._vM = new Float32Array(16); this._pM = new Float32Array(16); this._vpM = new Float32Array(16);
    this._ivpM = new Float32Array(16); this._svM = new Float32Array(16); this._spM = new Float32Array(16);
    this._s0M = new Float32Array(16); this._s1M = new Float32Array(16); this._tM = new Float32Array(16);
    this._frustumPlanes = new Float32Array(24);
    this._ft = new Float32Array(60); this._ftC = this._ftN = this._ftS = 0;
    this._vS = this._vR = this._vP = 0;
    this._telemetry = {
      backend: 'webgpu', fps: 0, frameMsP50: 0, frameMsP95: 0, cpuSubmitMs: 0,
      drawCalls: 0, triangles: 0, totalInstances: 0, culledInstances: 0, customPasses: 0,
      vramEstimateMB: 0, aovMode: 'beauty', msaa: this._msaa, ssao: this._ssao, ssgi: this._ssgi,
      ssr: this._ssr, taa: this._taa, hdri: false, shadowCascades: 2,
    };
  }

  _buf(size, usage, data) { const b = this.device.createBuffer({ size, usage }); if (data) this.device.queue.writeBuffer(b, 0, data); return b; }
  _tex(w, h, format, usage, sampleCount = 1, layers = 1) { return this.device.createTexture({ size: [w, h, layers], format, sampleCount, usage }); }
  _bgOf(layout, res) { return this.device.createBindGroup({ layout, entries: res.map((resource, binding) => ({ binding, resource })) }); }

  capabilities() {
    return {
      backend: 'webgpu', instancing: true, shadows: true, shadowCascades: 2, shadowSize: this._shSz,
      msaa: this._msaa, ssao: this._ssao, ssgi: this._ssgi, ssr: true, taa: true, hdri: true,
      computePasses: true, skinning: true, liveFieldMaterials: true, clusteredLighting: true,
      maxLights: MAX_CLUSTER_LIGHTS, externalTextures: true, autoInstancing: true, aovModes: Object.keys(AOV_MODES),
    };
  }

  getMainSceneBindGroupLayout() { return this._bgl?.mainScene ?? null; }
  getMainSceneBindGroup() { return this._bg?.mainScene ?? null; }
  getFrameBuffer() { return this._frameBuffer ?? null; }
  getMsaaCount() { return this._msaa; }
  whenTexturesReady() { return this._texP ?? Promise.resolve(); }
  whenHdriReady() { return this._hdriP ?? Promise.resolve(); }
  requestDepthResolve(enable = true) { this._extDepthReq = Math.max(0, this._extDepthReq + (enable ? 1 : -1)); }
  getResolvedDepthView() { return this._rt?.odv ?? null; }
  getPrevViewProj() { return this._prevVpM; }
  hasValidPrevDepth() { return Boolean(this._prevDepthValid && this._rt?.odv); }
  resetTAA() { this._taaReset = true; }

  expandShadowBounds(center, radius) {
    if (!center || !Number.isFinite(radius) || radius <= 0) return;
    if (!this._shBndCustom) {
      this._shBnd = { center: [center[0], center[1], center[2]], radius: Math.max(0.05, radius) };
      this._shBndCustom = true; return;
    }
    const a = this._shBnd, dx = center[0] - a.center[0], dy = center[1] - a.center[1], dz = center[2] - a.center[2];
    const d = Math.hypot(dx, dy, dz);
    if (d + radius <= a.radius) return;
    if (d + a.radius <= radius) { a.center = [center[0], center[1], center[2]]; a.radius = radius; return; }
    const nr = (d + a.radius + radius) * 0.5, t = d > 1e-6 ? (nr - a.radius) / d : 0;
    a.center = [a.center[0] + dx * t, a.center[1] + dy * t, a.center[2] + dz * t];
    a.radius = nr;
  }

  setTAA(enabled) {
    const next = Boolean(enabled);
    if (next === this._taa) return Promise.resolve();
    this._taa = next; this._taaReset = true; this._telemetry.taa = next;
    if (next && this.device) {
      this._ensurePostRt(); this._rebuildBgs();
      return this._ensurePipes(this._msaa > 1 ? ['taa', 'dRes'] : ['taa']);
    }
    return Promise.resolve();
  }

  setSSR(enabled, strength) {
    const next = Boolean(enabled);
    if (strength !== undefined) this._env.ssrStrength = Number(strength);
    if (next === this._ssr) return Promise.resolve();
    this._ssr = next; this._telemetry.ssr = next;
    if (next && this.device) {
      this._ensurePostRt(); this._rebuildBgs();
      return this._ensurePipes(this._msaa > 1 ? ['ssr', 'dRes'] : ['ssr']);
    }
    return Promise.resolve();
  }

  setHDRI(source, opts = {}) {
    const gen = ++this._hdriGen;
    if (opts.hdriIntensity !== undefined) this._hdriIntensity = Number(opts.hdriIntensity);
    else if (opts.intensity !== undefined) this._hdriIntensity = Number(opts.intensity);
    if (opts.hdriRotation !== undefined) this._hdriRotation = Number(opts.hdriRotation);
    else if (opts.rotation !== undefined) this._hdriRotation = Number(opts.rotation);
    if (opts.hdriBackground !== undefined) this._hdriBg = Boolean(opts.hdriBackground);
    else if (opts.background !== undefined) this._hdriBg = Boolean(opts.background);
    if (!source) {
      try { this._hdriEnv?.destroy(); } catch {}
      this._hdriEnv = null; this._telemetry.hdri = false;
      this._rebuildBgs(); return (this._hdriP = Promise.resolve(null));
    }
    if (!this.device) { this._pendingHdri = { source, opts }; return (this._hdriP = Promise.resolve(null)); }
    this._hdriP = createHdriEnvironment(this.device, source, opts).then((env) => {
      if (this.disposed || gen !== this._hdriGen) { try { env?.destroy(); } catch {} return null; }
      try { this._hdriEnv?.destroy(); } catch {}
      this._hdriEnv = env; this._telemetry.hdri = true;
      this._rebuildBgs(); this._taaReset = true;
      return env;
    }).catch((e) => { console.warn('[Gelatin4] HDRI load failed:', e); return null; });
    return this._hdriP;
  }

  async init(canvas, opts = {}) {
    if (this.initialized) return this._initInfo;
    if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU unavailable');
    this.canvas = canvas; this.opts = { ...this.opts, ...opts };
    this._msaa = (this.opts.antialias === false || this.opts.msaa === 1) ? 1 : 4;
    this._ssao = this.opts.ssao !== false; this._ssgi = this.opts.ssgi !== false;
    this._ssr = this.opts.ssr === true; this._taa = this.opts.taa === true;
    this._shadows = this.opts.shadows !== false;
    this._shSz = this._shadows ? clampV(Number(this.opts.shadowSize) || 1536, 512, 2048) : 64;
    this._inFlight = 0; this._benchMode = false;
    this._telemetry.msaa = this._msaa; this._telemetry.ssao = this._ssao; this._telemetry.ssgi = this._ssgi;
    this._telemetry.ssr = this._ssr; this._telemetry.taa = this._taa;

    const preGpu = this.opts.gpu ? await this.opts.gpu : null;
    if (preGpu?.adapter && preGpu?.device) {
      this.adapter = preGpu.adapter; this.device = preGpu.device;
    } else {
      const isWin = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
      this.adapter = (await navigator.gpu.requestAdapter(isWin ? undefined : { powerPreference: this.opts.powerPreference ?? 'high-performance' }))
        ?? (isWin ? null : await navigator.gpu.requestAdapter());
      if (!this.adapter) throw new Error('No WebGPU adapter');
      this.device = await this.adapter.requestDevice({});
    }
    this.device.lost.then((i) => { if (!this.disposed) { console.warn('[Gelatin4] Device lost:', i.reason, i.message); this.opts.onDeviceLost?.(i); } });

    this.context = canvas.getContext('webgpu');
    if (!this.context) throw new Error('No WebGPU context');
    this.swapFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.swapFormat, alphaMode: this.opts.alphaMode ?? 'opaque' });

    const bakeP = bakeProceduralMaterialArrays(this.device, this.opts.extraFieldMaterials ?? [], {
      size: this.opts.pbrTexSize,
      layers: this.opts.pbrLayers,
    });
    this._hdriFallback = createDefaultHdriFallback(this.device);

    const d = this.device, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this._sRep = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 });
    this._sClm = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this._sCmp = d.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    this._frameBuffer = this._buf(FRAME_UNIFORM_BYTES, U);
    const cd = new ArrayBuffer(512); new Uint32Array(cd, 256, 1)[0] = 1;
    this._cUbf = this._buf(512, U, cd); this._sbUbf = this._buf(512, U); this._bUbf = this._buf(5 * 256, U);
    this._dum = [this._buf(RENDER_INSTANCE_BYTES, S), this._buf(32, S)];

    this._clL = this._buf(MAX_CLUSTER_LIGHTS * 64, S);
    this._clG = this._buf(CLUSTER_COUNT * 8, GPUBufferUsage.STORAGE);
    this._clI = this._buf(CLUSTER_COUNT * CLUSTER_MAX_LIGHTS * 4, GPUBufferUsage.STORAGE);

    this._shT = this._tex(this._shSz, this._shSz, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, 2);
    this._shAV = this._shT.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 2 });
    this._shLV = [0, 1].map((l) => this._shT.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }));

    this._mkBgls();
    this._initPipeDefs();
    const boot = ['sky', 'pO', 'bBr', 'bDn', 'bUp', 'comp'];
    if (this._shadows) boot.push('shO');
    if (this._msaa > 1 && (this._ssao || this._ssgi || this._ssr || this._taa)) boot.push('dRes');
    if (this._ssao || this._ssgi) boot.push('sGen', 'sBlr');
    if (this._ssr) boot.push('ssr');
    if (this._taa) boot.push('taa');
    if (Array.isArray(this.opts.prewarmPipelines)) for (const k of this.opts.prewarmPipelines) if (!boot.includes(k)) boot.push(k);
    const [baker] = await Promise.all([bakeP, this._ensurePipes(boot)]);
    this.pbrBaker = baker;
    this._vP = Math.round(3 * baker.size * baker.size * 4 * 1.334 * this.pbrBaker.layerCount);
    packMaterialGpu({}, this._mSt, 0, this.pbrBaker.customLayerMap);
    this._materialBuffer = this._buf(MATERIAL_GPU_BYTES, S, this._mSt);
    this._mCache = [{}];
    this.resize(Math.max(1, opts.width ?? canvas.width ?? canvas.clientWidth ?? 1280), Math.max(1, opts.height ?? canvas.height ?? canvas.clientHeight ?? 720));
    if (this._pendingHdri) { const ph = this._pendingHdri; this._pendingHdri = null; this.setHDRI(ph.source, ph.opts); }
    else if (this.opts.environment?.hdri) this.setHDRI(this.opts.environment.hdri, this.opts.environment);
    this.initialized = true; this._updVram();
    return (this._initInfo = {
      backend: 'webgpu', swapFormat: this.swapFormat, bakeTimeMs: this.pbrBaker.bakeTimeMs,
      materialLayers: this.pbrBaker.layerCount, msaa: this._msaa, ssao: this._ssao, ssgi: this._ssgi,
      shadowCascades: 2, adapterInfo: this.adapter.info ?? null,
    });
  }

  _mkBgls() {
    const d = this.device, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F, C = GPUShaderStage.COMPUTE;
    const bU = { buffer: { type: 'uniform' } }, bR = { buffer: { type: 'read-only-storage' } }, bS = { buffer: { type: 'storage' } };
    const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } }, tA = { texture: { sampleType: 'float', viewDimension: '2d-array' } };
    const d2 = { texture: { sampleType: 'depth', viewDimension: '2d' } }, dA = { texture: { sampleType: 'depth', viewDimension: '2d-array' } };
    const dM = { texture: { sampleType: 'depth', viewDimension: '2d', multisampled: true } };
    const sF = { sampler: { type: 'filtering' } }, sC = { sampler: { type: 'comparison' } };
    const mk = (l) => d.createBindGroupLayout({ entries: l.map(([visibility, sp], binding) => ({ binding, visibility, ...sp })) });
    this._bgl = {
      frameOnly: mk([[VF, bU]]),
      sky: mk([[VF, bU], [F, t2], [F, sF]]),
      sh: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [V, bU]]),
      mainScene: mk([[VF, bU], [VF, bR], [F, tA], [F, tA], [F, tA], [F, sF], [F, dA], [F, sC], [F, bR], [F, bR], [F, bR], [F, t2], [F, t2], [F, sF]]),
      tr: mk([[VF, bU], [VF, bR], [F, t2], [F, d2], [F, sF], [F, dA], [F, sC], [F, t2], [F, sF]]),
      mi: mk([[V, bR]]), ms: mk([[V, bR], [V, bR], [V, bR], [V, bU]]), sc: mk([[V, bR], [V, bR]]),
      cl: mk([[C, bU], [C, bR], [C, bS], [C, bS]]), dr: mk([[F, dM]]),
      sg: mk([[F, bU], [F, d2], [F, t2], [F, sF]]), sb: mk([[F, bU], [F, t2], [F, d2], [F, bU], [F, sF]]),
      ssr: mk([[F, bU], [F, t2], [F, d2], [F, sF]]),
      taa: mk([[F, bU], [F, t2], [F, t2], [F, d2], [F, t2], [F, sF]]),
      bl: mk([[F, bU], [F, t2], [F, sF]]), cp: mk([[F, bU], [F, t2], [F, t2], [F, sF], [F, t2], [F, t2]]), pk: mk([[VF, bU], [VF, bR]]),
    };
  }

  _initPipeDefs() {
    const d = this.device, msaa = { count: this._msaa }, vb1 = [VB_STD], vbS = [VB_STD, VB_SKIN];
    const mods = new Map(), mod = (code) => { let m = mods.get(code); if (!m) { m = d.createShaderModule({ code }); mods.set(code, m); } return m; };
    const pl = (...l) => d.createPipelineLayout({ bindGroupLayouts: l }), b = this._bgl;
    const plSh = pl(b.sh, b.mi), plShS = pl(b.sh, b.ms), plP = pl(b.mainScene, b.mi), plPS = pl(b.mainScene, b.ms), plPSc = pl(b.mainScene, b.sc), plTr = pl(b.tr, b.mi), plBl = pl(b.bl), plCl = pl(b.cl);
    this._pl = { p: plP, s: plPS, c: plPSc };

    const dsSh = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 };
    const dsM = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' };
    const dsR = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' };
    const dsEq = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' };
    const dsA = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' };
    const hdr = [{ format: 'rgba16float' }], pkT = [{ format: 'r32uint' }];
    const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
    const upB = { color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' } };
    const rp = (layout, code, vs, fs, o = {}) => () => ({
      layout, vertex: { module: mod(code), entryPoint: vs, buffers: o.vb ?? [] },
      ...(fs ? { fragment: { module: mod(code), entryPoint: fs, targets: o.t ?? hdr } } : {}),
      primitive: { topology: 'triangle-list', cullMode: o.c ?? 'none', frontFace: 'ccw' },
      ...(o.ds ? { depthStencil: o.ds } : {}), ...(o.m ? { multisample: msaa } : {}),
    });
    const cp = (layout, code, entryPoint) => () => ({ _c: 1, layout, compute: { module: mod(code), entryPoint } });

    this._pPend = new Map();
    this._pDef = {
      shO: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', null, { vb: vb1, c: 'back', ds: dsSh }),
      shC: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', 'fs_shadow_cutout', { vb: vb1, t: [], ds: dsSh }),
      shSO: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbS, c: 'back', ds: dsSh }),
      shSC: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', 'fs_shadow_cutout', { vb: vbS, t: [], ds: dsSh }),
      shScO: rp(plSh, SHADOW_SCATTER_WGSL, 'vs_shadow_scatter', null, { vb: vb1, c: 'back', ds: dsSh }),
      shScC: rp(plSh, SHADOW_SCATTER_WGSL, 'vs_shadow_scatter', 'fs_shadow_cutout', { vb: vb1, t: [], ds: dsSh }),
      sky: rp(pl(b.sky), SKY_WGSL, 'vs_sky', 'fs_sky', { ds: dsEq, m: 1 }),
      pO: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vb1, c: 'back', ds: dsM, m: 1 }),
      pC: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vb1, ds: dsM, m: 1 }),
      pSO: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbS, c: 'back', ds: dsM, m: 1 }),
      pSC: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbS, ds: dsM, m: 1 }),
      pScO: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vb1, c: 'back', ds: dsM, m: 1 }),
      pScC: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vb1, ds: dsM, m: 1 }),
      w: rp(plTr, WATER_WGSL, 'vs_water', 'fs_water', { vb: vb1, ds: dsM, m: 1 }),
      gB: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vb1, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 1 }),
      gF: rp(plTr, GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vb1, c: 'back', ds: dsR, m: 1 }),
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
      comp: rp(pl(b.cp), COMPOSITE_AGX_WGSL, 'vs_post', 'fs_composite', { t: [{ format: this.swapFormat }] }),
      pk: rp(pl(b.pk, b.mi), PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vb1, t: pkT, ds: dsM }),
      pkS: rp(pl(b.pk, b.ms), PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbS, t: pkT, ds: dsM }),
      pkSc: rp(pl(b.pk, b.sc), PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick', { vb: vb1, t: pkT, ds: dsM }),
    };
  }

  _ensurePipes(keys) {
    const ps = [];
    for (const k of keys) {
      if (this._pipelines[k]) continue;
      let p = this._pPend.get(k);
      if (!p) {
        const fn = this._pDef?.[k]; if (!fn) continue;
        const desc = fn(), isC = desc._c; delete desc._c;
        p = (isC ? this.device.createComputePipelineAsync(desc) : this.device.createRenderPipelineAsync(desc))
          .then((res) => { this._pipelines[k] = res; this._pPend.delete(k); return res; });
        this._pPend.set(k, p);
      }
      ps.push(p);
    }
    return ps.length ? Promise.all(ps) : Promise.resolve();
  }

  _pipe(k) {
    if (this._pipelines[k]) return this._pipelines[k];
    const fn = this._pDef?.[k]; if (!fn) return null;
    const desc = fn(), isC = desc._c; delete desc._c;
    return (this._pipelines[k] = isC ? this.device.createComputePipeline(desc) : this.device.createRenderPipeline(desc));
  }

  _fieldPipe(fg, mode = 'mesh') {
    if (!this.device || !fg?.wgsl) return null;
    const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
    const key = `${m}:${this._msaa}:${fg.hash || fg.wgsl}`;
    if (this._cfp.has(key)) return this._cfp.get(key);
    try {
      const module = this.device.createShaderModule({ code: buildCustomFieldPbrWgsl(fg.wgsl, m) });
      const layout = m === 'skinned' ? this._pl.s : m === 'scatter' ? this._pl.c : this._pl.p;
      const buffers = m === 'skinned' ? [VB_STD, VB_SKIN] : [VB_STD];
      const entryPoint = m === 'skinned' ? 'vs_pbr_mesh_skinned' : m === 'scatter' ? 'vs_pbr_scatter' : 'vs_pbr_mesh';
      const base = { layout, vertex: { module, entryPoint, buffers }, fragment: { module, entryPoint: 'fs_pbr', targets: [{ format: 'rgba16float' }] }, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' }, multisample: { count: this._msaa } };
      const pair = {
        opaque: this.device.createRenderPipeline({ ...base, primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' } }),
        cutout: this.device.createRenderPipeline({ ...base, primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' } }),
      };
      this._cfp.set(key, pair); return pair;
    } catch (e) { console.warn('[Gelatin4] defineMaterial failed:', e); this._cfp.set(key, null); return null; }
  }

  _rebuildBgs() {
    const rt = this._rt;
    if (!this.device || !rt.hv) return;
    const b = this._bgl, f = { buffer: this._frameBuffer }, m = { buffer: this._materialBuffer };
    const inst = { buffer: this._instanceBuffer ?? this._dum[0] }, mv = this._extMatArrays ?? this.pbrBaker;
    const cl = { buffer: this._clL }, cg = { buffer: this._clG }, ci = { buffer: this._clI };
    const hd = this._hdriEnv ?? this._hdriFallback;
    const ssrV = rt.ssrv ?? rt.sAv;
    const mkBl = (slot, view) => this._bgOf(b.bl, [{ buffer: this._bUbf, offset: slot * 256, size: BLOOM_UNIFORM_BYTES }, view, this._sClm]);
    this._bg = {
      frameOnly: this._bgOf(b.frameOnly, [f]),
      sky: this._bgOf(b.sky, [f, hd.envView, hd.sampler]),
      sh0: this._bgOf(b.sh, [f, m, mv.albedoView, this._sRep, { buffer: this._cUbf, offset: 0, size: 16 }]),
      sh1: this._bgOf(b.sh, [f, m, mv.albedoView, this._sRep, { buffer: this._cUbf, offset: 256, size: 16 }]),
      mainScene: this._bgOf(b.mainScene, [f, m, mv.albedoView, mv.normalView, mv.ormView, this._sRep, this._shAV, this._sCmp, cl, cg, ci, hd.envView, hd.irrView, hd.sampler]),
      cl: this._bgOf(b.cl, [f, cl, cg, ci]),
      tr: this._bgOf(b.tr, [f, m, rt.ocv, rt.odv, this._sClm, this._shAV, this._sCmp, hd.envView, hd.sampler]),
      mi: this._bgOf(b.mi, [inst]),
      pk: this._bgOf(b.pk, [f, m]),
      dRes: this._msaa > 1 ? this._bgOf(b.dr, [rt.dv]) : null,
      sgO: this._bgOf(b.sg, [f, rt.odv, rt.ocv, this._sClm]),
      sgH: this._bgOf(b.sg, [f, rt.odv, rt.hv, this._sClm]),
      sbH: this._bgOf(b.sb, [f, rt.sAv, rt.odv, { buffer: this._sbUbf, offset: 0, size: SSAO_BLUR_UNIFORM_BYTES }, this._sClm]),
      sbV: this._bgOf(b.sb, [f, rt.sBv, rt.odv, { buffer: this._sbUbf, offset: 256, size: SSAO_BLUR_UNIFORM_BYTES }, this._sClm]),
      ssr: rt.ssrv ? this._bgOf(b.ssr, [f, rt.hv, rt.odv, this._sClm]) : null,
      taa0: rt.tAv ? this._bgOf(b.taa, [f, rt.hv, rt.tAv, rt.odv, ssrV, this._sClm]) : null,
      taa1: rt.tBv ? this._bgOf(b.taa, [f, rt.hv, rt.tBv, rt.odv, ssrV, this._sClm]) : null,
      b0: mkBl(0, rt.hv), b0A: rt.tAv ? mkBl(0, rt.tAv) : null, b0B: rt.tBv ? mkBl(0, rt.tBv) : null,
      b1: mkBl(1, rt.b0v), b2: mkBl(2, rt.b1v), b3: mkBl(3, rt.b2v), b4: mkBl(4, rt.b1v),
      comp: this._bgOf(b.cp, [f, rt.hv, rt.b0v, this._sClm, rt.sAv, ssrV]),
      compA: rt.tAv ? this._bgOf(b.cp, [f, rt.tAv, rt.b0v, this._sClm, rt.sAv, ssrV]) : null,
      compB: rt.tBv ? this._bgOf(b.cp, [f, rt.tBv, rt.b0v, this._sClm, rt.sAv, ssrV]) : null,
    };
  }

  _ensurePostRt() {
    if (!this.device || !this._dims) return;
    const rt = this._rt, RT = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING;
    const mk = (k, tw, th) => { const t = this._tex(tw, th, 'rgba16float', RT | TB); rt[k] = t; rt[`${k}v`] = t.createView(); };
    if (this._ssr && !rt.ssr) mk('ssr', this._dims[0], this._dims[1]);
    if (this._taa && !rt.tA) { mk('tA', this.width, this.height); mk('tB', this.width, this.height); }
  }

  resize(width, height) {
    const w = Math.max(1, Math.floor(width)), h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height && this._rt.h) return;
    this.width = w; this.height = h;
    if (this.canvas) { if (this.canvas.width !== w) this.canvas.width = w; if (this.canvas.height !== h) this.canvas.height = h; }
    if (!this.device) return;
    this._freeRt();
    const RT = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING, CS = GPUTextureUsage.COPY_SRC, CD = GPUTextureUsage.COPY_DST;
    const rt = this._rt, mk = (k, tw, th, fmt, usg, ms = 1) => { const t = this._tex(tw, th, fmt, usg, ms); rt[k] = t; rt[`${k}v`] = t.createView(); };
    if (this._msaa > 1) mk('hm', w, h, 'rgba16float', RT, this._msaa);
    mk('h', w, h, 'rgba16float', RT | TB | CS | CD);
    mk('oc', w, h, 'rgba16float', RT | TB | CD);
    mk('d', w, h, 'depth32float', RT | TB | (this._msaa === 1 ? CS : 0), this._msaa);
    mk('od', w, h, 'depth32float', RT | TB | CD);
    const w1 = Math.max(1, w >> 1), h1 = Math.max(1, h >> 1), w2 = Math.max(1, w >> 2), h2 = Math.max(1, h >> 2), w3 = Math.max(1, w >> 3), h3 = Math.max(1, h >> 3);
    this._dims = [w1, h1, w2, h2, w3, h3];
    mk('sA', w1, h1, 'rgba16float', RT | TB | CD); mk('sB', w1, h1, 'rgba16float', RT | TB | CD);
    mk('b0', w1, h1, 'rgba16float', RT | TB); mk('b1', w2, h2, 'rgba16float', RT | TB); mk('b2', w3, h3, 'rgba16float', RT | TB);
    this._ensurePostRt();
    this._taaReset = true; this._prevDepthValid = false;
    this._writePost();
    this._vR = (this._msaa > 1 ? w * h * 8 * this._msaa : 0) + w * h * (4 * this._msaa + 20 + (this._taa ? 16 : 0)) + (w1 * h1 + w2 * h2 + w3 * h3) * 8 + w1 * h1 * (16 + (this._ssr ? 8 : 0)) + this._shSz * this._shSz * 8;
    this._rebuildBgs(); this._updVram();
  }

  _writePost() {
    if (!this.device || !this._dims) return;
    const [w1, h1, w2, h2, w3, h3] = this._dims, th = this._env.bloomThreshold ?? 1.15;
    const sl = [[1 / this.width, 1 / this.height, 1], [1 / w1, 1 / h1, 1], [1 / w2, 1 / h2, 1], [1 / w3, 1 / h3, 0.75], [1 / w2, 1 / h2, 0.75]];
    for (let i = 0; i < 5; i++) new Float32Array(this._bSt, i * 256, 8).set([sl[i][0], sl[i][1], 0, 0, th, 0.55, sl[i][2], 0]);
    this.device.queue.writeBuffer(this._bUbf, 0, this._bSt);
    new Float32Array(this._sbSt, 0, 4).set([1 / w1, 0, 0, 0]);
    new Float32Array(this._sbSt, 256, 4).set([0, 1 / h1, 0, 0]);
    this.device.queue.writeBuffer(this._sbUbf, 0, this._sbSt);
  }

  _freeRt() {
    const rt = this._rt;
    destroyAll([rt.hm, rt.h, rt.oc, rt.d, rt.od, rt.sA, rt.sB, rt.ssr, rt.tA, rt.tB, rt.b0, rt.b1, rt.b2, rt.pk, rt.pd]);
    this._rt = {};
  }

  _freeScene() {
    destroyAll([this._vertexBuffer, this._indexBuffer, this._instanceBuffer, this._skVB, this._skJB, this._mDB, this._skMB]);
    try { this._extMatArrays?.destroy(); } catch {}
    this._extMatArrays = this._vertexBuffer = this._indexBuffer = this._instanceBuffer = this._skVB = this._skJB = this._mDB = this._skMB = null;
    for (const s of this._scatterLayers) destroyAll([s.rB, s.vB, s.inB, s.iaB, s.cB, s.rbB]);
    this._scatterLayers = []; this._skins = []; this._mMap.clear();
    this._bO = []; this._bC = []; this._bW = []; this._bSO = []; this._bSC = []; this._bP = [];
    this._dSO = []; this._dSC = []; this._dCF = []; this._dG = []; this._dSP = [];
    this._centers = []; this._idMap.clear(); this._idxMap.clear(); this._objToSlot = null;
  }

  setScene(scene) {
    if (!this.initialized || !this.device) throw new Error('setScene before init');
    const gen = ++this._sGen;
    this._freeScene();

    const rawMats = scene.materials, matList = [], matMap = new Map();
    if (Array.isArray(rawMats)) {
      for (let i = 0; i < rawMats.length; i++) {
        const m = rawMats[i] || {}; matList.push({ ...m });
        if (m.id !== undefined) matMap.set(String(m.id), i);
        if (m.name !== undefined) matMap.set(String(m.name), i);
      }
    } else if (rawMats && typeof rawMats === 'object') {
      for (const [k, v] of Object.entries(rawMats)) { matMap.set(k, matList.length); matList.push({ ...(v || {}), id: v?.id ?? k }); }
    }
    const resM = (ref, idx) => {
      if (typeof idx === 'number' && Number.isFinite(idx)) return idx;
      if (typeof ref === 'number' && Number.isFinite(ref)) return ref;
      if (typeof ref === 'string') return matMap.get(ref) ?? 0;
      if (ref && typeof ref === 'object') { matList.push({ ...ref }); return matList.length - 1; }
      return 0;
    };

    let packed, rawObjects;
    if (scene.vertices && scene.indices && scene.instanceBuffer && scene.meshSlices) { packed = scene; rawObjects = scene.objects ?? null; }
    else {
      rawObjects = (scene.objects ?? scene.nodes ?? []).map((o) => {
        if (!o) return o;
        const mi = resM(o.material, o.materialIndex);
        return mi === o.materialIndex ? o : { ...o, materialIndex: mi };
      });
      packed = rawObjects.length ? packSceneV2(rawObjects) : { vertices: new Float32Array(0), indices: new Uint32Array(0), instanceBuffer: new ArrayBuffer(0), boundsBuffer: new ArrayBuffer(0), meshSlices: [] };
    }
    const inScat = (scene.scatterLayers ?? scene.scatter ?? []).map((l) => (l && l.materialIndex === undefined && l.material !== undefined ? { ...l, materialIndex: resM(l.material) } : l));
    if (!matList.length) matList.push({});

    // External PBR textures (glTF/GLB & custom images)
    const extSpecs = []; let nextL = this.pbrBaker.layerCount;
    for (const m of matList) {
      const bc = resolveExternalTexSource(m.baseColorTexture ?? m.albedoTexture, scene);
      const nrm = resolveExternalTexSource(m.normalTexture, scene);
      const mr = resolveExternalTexSource(m.metallicRoughnessTexture ?? m.ormTexture, scene);
      const isOrm = !m.metallicRoughnessTexture && Boolean(m.ormTexture);
      const occ = resolveExternalTexSource(m.occlusionTexture, scene);
      const em = resolveExternalTexSource(m.emissiveTexture, scene);
      if (!bc && !nrm && !mr && !occ && !em) continue;
      let sp = extSpecs.find((s) => s.baseColor === bc && s.normal === nrm && s.mr === mr && s.occ === occ && s.emissive === em && s.isOrm === isOrm);
      if (!sp) { sp = { baseLayer: nextL, hasEmissive: Boolean(em), baseColor: bc, normal: nrm, mr, isOrm, occ, emissive: em }; extSpecs.push(sp); nextL += em ? 2 : 1; }
      m._extLayer = sp.baseLayer; m._extFlags = 1 | (em ? 2 : 0);
    }
    if (extSpecs.length) {
      const ext = createExternalMaterialArrays(this.device, this.pbrBaker, extSpecs);
      this._extMatArrays = ext;
      this._texP = ext.pendingAsync.length ? (async () => {
        const dec = new Map(), bms = [], byB = new Map();
        await Promise.all(ext.pendingAsync.map(async (src) => {
          try {
            if (src.bitmap?.decode) { await src.bitmap.decode(); dec.set(src, src.bitmap); }
            else if (src.bytes && typeof createImageBitmap === 'function' && typeof Blob !== 'undefined') {
              let p = byB.get(src.bytes);
              if (!p) { p = createImageBitmap(new Blob([src.bytes], { type: src.mimeType || 'image/png' })); byB.set(src.bytes, p); }
              const bm = await p; if (bm) { dec.set(src, bm); if (!bms.includes(bm)) bms.push(bm); }
            }
          } catch (e) { console.warn('[Gelatin4] Tex decode failed:', e); }
        }));
        if (!this.disposed && gen === this._sGen && this._extMatArrays === ext) {
          ext.applyDecoded(dec); this._rebuildBgs(); await this.device.queue.onSubmittedWorkDone();
        }
        for (const bm of bms) try { bm.close?.(); } catch {}
      })() : Promise.resolve();
    } else this._texP = Promise.resolve();
    this._vP = Math.round(3 * this.pbrBaker.size * this.pbrBaker.size * 4 * 1.334 * (this._extMatArrays?.layerCount ?? this.pbrBaker.layerCount));
    const usedLayers = matList.map((m) => m.texture ?? m.textureLayer ?? m.pbrLayer).filter((v) => v != null && v !== 'none' && v !== 'solid');
    const bakeNeedP = usedLayers.length ? this.pbrBaker.ensureLayers?.(usedLayers) : null;

    this._mCache = matList;
    const matData = new Float32Array(matList.length * (MATERIAL_GPU_BYTES / 4));
    for (let i = 0; i < matList.length; i++) packMaterialGpu(matList[i], matData, i * (MATERIAL_GPU_BYTES / 4), this.pbrBaker.customLayerMap);
    try { this._materialBuffer?.destroy(); } catch {}
    this._materialBuffer = this._buf(Math.max(MATERIAL_GPU_BYTES, matData.byteLength), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, matData);

    // Mega vertex/index buffers (+ scatter meshes)
    const scatMeta = []; let eV = 0, eI = 0;
    const bv0 = packed.vertices.length / VERTEX_STRIDE_FLOATS, bi0 = packed.indices.length;
    for (const layer of inScat) {
      if (!layer?.mesh) continue;
      const m = layer.mesh, vc = m.vertexCount ?? (m.positions.length / 3), ic = m.indexCount ?? m.indices.length;
      scatMeta.push({ layer, baseVertex: bv0 + eV, firstIndex: bi0 + eI, vertexCount: vc, indexCount: ic, bounds: m.bounds ?? computeBounds(m.positions) });
      eV += vc; eI += ic;
    }
    const totV = bv0 + eV, totI = bi0 + eI;
    const mV = new Float32Array(Math.max(1, totV) * VERTEX_STRIDE_FLOATS), mI = new Uint32Array(Math.max(3, totI));
    if (packed.vertices.length) mV.set(packed.vertices, 0);
    if (packed.indices.length) mI.set(packed.indices, 0);
    for (const sm of scatMeta) {
      const m = sm.layer.mesh, pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes;
      for (let v = 0; v < sm.vertexCount; v++) {
        const d = (sm.baseVertex + v) * VERTEX_STRIDE_FLOATS;
        mV[d] = pos[v * 3]; mV[d + 1] = pos[v * 3 + 1]; mV[d + 2] = pos[v * 3 + 2];
        mV[d + 3] = nrm[v * 3]; mV[d + 4] = nrm[v * 3 + 1]; mV[d + 5] = nrm[v * 3 + 2];
        mV[d + 6] = uv ? uv[v * 2] : 0; mV[d + 7] = uv ? uv[v * 2 + 1] : 0;
        mV[d + 8] = attr ? attr[v * 4] : 0; mV[d + 9] = attr ? attr[v * 4 + 1] : 1; mV[d + 10] = attr ? attr[v * 4 + 2] : 0; mV[d + 11] = attr ? attr[v * 4 + 3] : 1;
      }
      mI.set(m.indices, sm.firstIndex);
    }
    this._vertexBuffer = this._buf(mV.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, mV);
    this._indexBuffer = this._buf(mI.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, mI);

    const instCount = packed.instanceBuffer.byteLength / RENDER_INSTANCE_BYTES;
    this._slices = packed.meshSlices;
    const instF32 = new Float32Array(packed.instanceBuffer), instU32 = new Uint32Array(packed.instanceBuffer);
    const bF32 = packed.boundsBuffer ? new Float32Array(packed.boundsBuffer) : null;

    // GPU Skinning & Morph Targets
    const slMesh = new Map(); let hasSk = false;
    if (rawObjects) for (let i = 0; i < instCount; i++) {
      const m = rawObjects[i]?.mesh; if (!m) continue;
      const sid = instU32[i * 16 + 12]; if (!slMesh.has(sid)) slMesh.set(sid, m);
      if (m.joints || m.morphTargets?.length || m.targets?.length) hasSk = true;
    }
    let skVram = 0; const skSlots = [], skByObj = new Map();
    if (hasSk) {
      const svb = new ArrayBuffer(Math.max(1, totV) * SKIN_VB_BYTES), su16 = new Uint16Array(svb), sf32 = new Float32Array(svb);
      const slMB = new Map(), mSl = []; let totMV = 0;
      for (const [sid, m] of slMesh) {
        const sl = this._slices[sid]; if (!sl) continue;
        if (m.joints) {
          const j = m.joints, w = m.weights;
          for (let v = 0; v < sl.vertexCount; v++) {
            const gv = sl.baseVertex + v, uo = gv * 12, fo = gv * 6, j4 = v * 4;
            su16[uo] = j[j4] ?? 0; su16[uo + 1] = j[j4 + 1] ?? 0; su16[uo + 2] = j[j4 + 2] ?? 0; su16[uo + 3] = j[j4 + 3] ?? 0;
            sf32[fo + 2] = w ? (w[j4] ?? 0) : 1; sf32[fo + 3] = w ? (w[j4 + 1] ?? 0) : 0; sf32[fo + 4] = w ? (w[j4 + 2] ?? 0) : 0; sf32[fo + 5] = w ? (w[j4 + 3] ?? 0) : 0;
          }
        }
        const mt = m.morphTargets ?? m.targets;
        if (mt?.length) { const mc = Math.min(4, mt.length); slMB.set(sid, { c: mc, b: totMV }); mSl.push({ sl, t: mt.slice(0, mc), b: totMV }); totMV += mc * sl.vertexCount * 2; }
      }
      this._skVB = this._buf(svb.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, svb); skVram += svb.byteLength;
      if (totMV > 0) {
        const mf = new Float32Array(totMV * 4);
        for (const ms of mSl) for (let t = 0; t < ms.t.length; t++) {
          const tg = ms.t[t], dp = tg?.positions ?? tg?.positionDeltas ?? tg, dn = tg?.normals ?? tg?.normalDeltas;
          for (let v = 0; v < ms.sl.vertexCount; v++) {
            const dst = (ms.b + (t * ms.sl.vertexCount + v) * 2) * 4;
            if (dp) { mf[dst] = dp[v * 3] ?? 0; mf[dst + 1] = dp[v * 3 + 1] ?? 0; mf[dst + 2] = dp[v * 3 + 2] ?? 0; }
            if (dn) { mf[dst + 4] = dn[v * 3] ?? 0; mf[dst + 5] = dn[v * 3 + 1] ?? 0; mf[dst + 6] = dn[v * 3 + 2] ?? 0; }
          }
        }
        this._mDB = this._buf(mf.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, mf); skVram += mf.byteLength;
      }
      const rSk = scene.skins?.length ? scene.skins : [{ jointMatrices: new Float32Array(64 * 16) }];
      let tJB = 0;
      const spList = rSk.map((sk) => {
        const src = sk?.jointMatrices ?? (ArrayBuffer.isView(sk) ? sk : null);
        const jc = Math.max(1, sk?.jointCount ?? (src ? Math.floor(src.length / 16) : 64)), bl = jc * 64, o = tJB;
        tJB += Math.ceil(bl / 256) * 256; return { offsetBytes: o, jointCount: jc, byteLength: bl, src };
      });
      const jd = new Float32Array(tJB / 4);
      for (const sp of spList) {
        const bf = sp.offsetBytes / 4;
        if (sp.src?.length) jd.set(sp.src.subarray(0, Math.min(sp.src.length, sp.jointCount * 16)), bf);
        else for (let j = 0; j < sp.jointCount; j++) { const o = bf + j * 16; jd[o] = jd[o + 5] = jd[o + 10] = jd[o + 15] = 1; }
      }
      this._skJB = this._buf(tJB, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, jd);
      this._skins = spList.map(({ offsetBytes, jointCount, byteLength }) => ({ offsetBytes, jointCount, byteLength })); skVram += tJB;
      for (let i = 0; i < instCount; i++) {
        const obj = rawObjects[i], m = obj?.mesh; if (!m || (!m.joints && !m.morphTargets?.length && !m.targets?.length)) continue;
        const sid = instU32[i * 16 + 12], sl = this._slices[sid]; if (!sl) continue;
        const si = skSlots.length, mi = slMB.get(sid) ?? { c: 0, b: 0 }, mw = obj.morphWeights ?? [0, 0, 0, 0];
        skSlots.push({ i, si, sk: clampV(Number(obj.skinIndex ?? obj.skin ?? 0) | 0, 0, this._skins.length - 1), mc: mi.c, bv: sl.baseVertex, vc: sl.vertexCount, mb: mi.b, w: [mw[0] ?? 0, mw[1] ?? 0, mw[2] ?? 0, mw[3] ?? 0] });
        skByObj.set(i, si);
      }
      if (skSlots.length) {
        const mb = skSlots.length * 256, ma = new ArrayBuffer(mb);
        for (const s of skSlots) {
          new Float32Array(ma, s.si * 256, 4).set(s.w);
          new Uint32Array(ma, s.si * 256 + 16, 4).set([s.mc, s.bv >>> 0, s.vc >>> 0, s.mb >>> 0]);
          this._mMap.set(s.i, s.si * 256);
        }
        this._skMB = this._buf(mb, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, ma); skVram += mb;
      }
    }

    // Auto-Instance Reordering + Coalesced Batching
    let mnX = Infinity, mnY = Infinity, mnZ = Infinity, mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity, totTris = 0;
    const cfMap = new Map(), pOrd = new Map(), items = [];
    for (let i = 0; i < instCount; i++) {
      const uo = i * 16, sid = instU32[uo + 12], mid = instU32[uo + 13], fl = instU32[uo + 14], pid = instU32[uo + 15];
      const sl = this._slices[sid], cx = bF32 ? bF32[i * 4] : instF32[uo + 3], cy = bF32 ? bF32[i * 4 + 1] : instF32[uo + 7], cz = bF32 ? bF32[i * 4 + 2] : instF32[uo + 11];
      const rad = bF32 ? Math.max(bF32[i * 4 + 3], 0.05) : 1;
      this._centers[i] = [cx, cy, cz]; this._idMap.set(pid, rawObjects?.[i]?.id ?? `obj_${i}`); this._idxMap.set(pid, i);
      const vis = Boolean(sl) && (fl & 1) !== 0, cSh = (fl & 2) !== 0, md = this._mCache[mid] ?? {};
      let ly = (fl >> 8) & 255;
      if (ly === 0 && (md.transmission ?? 0) > 0.05) ly = 3;
      else if (ly === 0 && ((md.alphaCutoff ?? 0) > 0.01 || md.doubleSided)) ly = 1;
      const ss = skByObj.get(i), isSk = ss !== undefined;
      let cp = null, po = 0;
      if (vis && ly !== 2 && ly !== 3 && md.fieldGraph?.wgsl) {
        const pair = this._fieldPipe(md.fieldGraph, isSk ? 'skinned' : 'mesh');
        if (pair) { cp = ly === 1 ? pair.cutout : pair.opaque; po = pOrd.get(cp); if (!po) { po = pOrd.size + 1; pOrd.set(cp, po); } }
      }
      const grp = !vis ? 2 : isSk ? 1 : 0;
      const sg = ly === 2 ? 4 : ly === 3 ? 5 : ly === 1 ? (cSh ? 2 : 3) : (cSh ? 0 : 1);
      items.push({ i, sid, sl, vis, cSh, ly, isSk, ss, cp, po, grp, sg, pid });
      if (vis) {
        totTris += sl.indexCount / 3;
        if (cSh && ly !== 2) { mnX = Math.min(mnX, cx - rad); mxX = Math.max(mxX, cx + rad); mnY = Math.min(mnY, cy - rad); mxY = Math.max(mxY, cy + rad); mnZ = Math.min(mnZ, cz - rad); mxZ = Math.max(mxZ, cz + rad); }
      }
    }
    items.sort((a, b) => (a.grp - b.grp) || (a.sid - b.sid) || (a.sg - b.sg) || (a.po - b.po) || (a.i - b.i));
    this._objToSlot = new Int32Array(instCount);
    if (instCount > 0) {
      const reord = new ArrayBuffer(instCount * RENDER_INSTANCE_BYTES), dU32 = new Uint32Array(reord);
      for (let slot = 0; slot < items.length; slot++) { const o = items[slot].i; this._objToSlot[o] = slot; dU32.set(instU32.subarray(o * 16, o * 16 + 16), slot * 16); }
      this._instanceBuffer = this._buf(reord.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, reord);
    }
    if (skSlots.length) {
      const ib = this._instanceBuffer ?? this._dum[0], mb = this._mDB ?? this._dum[1];
      for (const s of skSlots) {
        const sp = this._skins[s.sk];
        s.bg = this._bgOf(this._bgl.ms, [{ buffer: ib }, { buffer: this._skJB, offset: sp.offsetBytes, size: sp.byteLength }, { buffer: mb }, { buffer: this._skMB, offset: s.si * 256, size: SKIN_META_BYTES }]);
      }
    }
    const pushB = (list, sl, slot) => {
      const last = list[list.length - 1];
      if (last && last.fi === sl.firstIndex && last.ic === sl.indexCount && last.bv === sl.baseVertex && last.fI + last.n === slot) last.n++;
      else list.push({ ic: sl.indexCount, fi: sl.firstIndex, bv: sl.baseVertex, fI: slot, n: 1 });
    };
    const getCF = (pipe, isSk, isC) => {
      let b = cfMap.get(pipe);
      if (!b) { b = { p: pipe, sk: isSk, c: isC, d: [], b: [] }; cfMap.set(pipe, b); this._dCF.push(b); }
      return b;
    };
    for (let slot = 0; slot < items.length; slot++) {
      const it = items[slot]; if (!it.vis) continue;
      const sl = it.sl;
      if (it.isSk) {
        const dr = { oi: it.i, slot, fi: sl.firstIndex, ic: sl.indexCount, bv: sl.baseVertex, cSh: it.cSh, bg: skSlots[it.ss].bg };
        this._dSP.push(dr);
        if (it.cp) getCF(it.cp, true, it.ly === 1).d.push(dr);
        else (it.ly === 1 ? this._dSC : this._dSO).push(dr);
      } else {
        pushB(this._bP, sl, slot);
        if (it.ly === 2) pushB(this._bW, sl, slot);
        else if (it.ly === 3) this._dG.push({ oi: it.i, slot, fi: sl.firstIndex, ic: sl.indexCount, bv: sl.baseVertex, d2: 0 });
        else {
          if (it.cSh) pushB(it.ly === 1 ? this._bSC : this._bSO, sl, slot);
          if (it.cp) pushB(getCF(it.cp, false, it.ly === 1).b, sl, slot);
          else pushB(it.ly === 1 ? this._bC : this._bO, sl, slot);
        }
      }
    }

    // Scatter layers (+ live defineMaterial())
    let scTot = 0, scVram = 0; const S_CD = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    for (const sm of scatMeta) {
      const ly = sm.layer, raw = ly.records ?? ly.compact32 ?? ly.buffer;
      let rb;
      if (raw instanceof ArrayBuffer) rb = raw;
      else if (ArrayBuffer.isView(raw)) rb = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
      else if (Array.isArray(raw)) rb = packCompactScatter(ly.materialIndex !== undefined ? raw.map((r) => (r.materialId === undefined ? { ...r, materialId: ly.materialIndex } : r)) : raw);
      else continue;
      const count = Math.floor(rb.byteLength / COMPACT_SCATTER_BYTES); if (count <= 0) continue;
      if (ly.materialIndex > 0 && (new Uint32Array(rb)[6] >>> 16) === 0) {
        rb = rb.slice(0); const u = new Uint32Array(rb), mi = ly.materialIndex << 16;
        for (let k = 0; k < count; k++) if ((u[k * 8 + 6] >>> 16) === 0) u[k * 8 + 6] = (u[k * 8 + 6] & 0xffff) | mi;
      }
      scTot += count;
      if (ly.castShadow !== false) {
        const rf = new Float32Array(rb), br = sm.bounds.radius || 1;
        for (let k = 0; k < count; k++) {
          const x = rf[k * 8], y = rf[k * 8 + 1], z = rf[k * 8 + 2], r = br * Math.abs(rf[k * 8 + 3]);
          mnX = Math.min(mnX, x - r); mxX = Math.max(mxX, x + r); mnY = Math.min(mnY, y - r); mxY = Math.max(mxY, y + r); mnZ = Math.min(mnZ, z - r); mxZ = Math.max(mxZ, z + r);
        }
      }
      const smi = ly.materialIndex ?? (new Uint32Array(rb)[6] >>> 16);
      const sMat = this._mCache[smi] ?? (typeof ly.material === 'object' ? ly.material : null);
      const isC = ly.layer === 'cutout' || Boolean(ly.alphaCutoff || ly.alphaCutout || (sMat?.alphaCutoff ?? 0) > 0.01 || sMat?.doubleSided);
      const fp = sMat?.fieldGraph?.wgsl ? this._fieldPipe(sMat.fieldGraph, 'scatter') : null;
      const ia = new Int32Array([sm.indexCount, 0, sm.firstIndex, sm.baseVertex, 0]);
      const rB = this._buf(rb.byteLength, S_CD, rb), vB = this._buf(count * 4, GPUBufferUsage.STORAGE);
      const iaB = this._buf(20, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, ia);
      const inB = this._buf(20, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, ia);
      const rbB = this._buf(20, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const cB = this._buf(CULL_UNIFORM_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      this._scatterLayers.push({
        count, ic: sm.indexCount, fi: sm.firstIndex, bv: sm.baseVertex, bounds: sm.bounds,
        md: ly.maxDrawDist ?? 0, cSh: ly.castShadow !== false, isC, cp: fp ? (isC ? fp.cutout : fp.opaque) : null,
        rB, vB, iaB, inB, rbB, cB, vis: count,
        cBg: this._bgOf(this._bgl.cl, [{ buffer: cB }, { buffer: rB }, { buffer: vB }, { buffer: inB }]),
        dBg: this._bgOf(this._bgl.sc, [{ buffer: rB }, { buffer: vB }]),
        sBg: this._bgOf(this._bgl.mi, [{ buffer: rB }]),
      });
      scVram += rb.byteLength + count * 4 + 256;
    }

    this._shBndCustom = Number.isFinite(mnX);
    this._shBnd = this._shBndCustom
      ? { center: [(mnX + mxX) * 0.5, (mnY + mxY) * 0.5, (mnZ + mxZ) * 0.5], radius: Math.max(0.05, Math.hypot((mxX - mnX) * 0.5, (mxY - mnY) * 0.5, (mxZ - mnZ) * 0.5)) }
      : { center: [0, 0, 0], radius: 30 };
    this._taaReset = true; this._prevDepthValid = false;
    this._vS = mV.byteLength + mI.byteLength + packed.instanceBuffer.byteLength + matData.byteLength + scVram + skVram;
    this._telemetry.totalInstances = instCount + scTot;
    this._bTris = Math.round(totTris);
    if (scene.environment) this.setEnvironment(scene.environment);
    if (scene.lights) this.setLights(scene.lights);
    this._rebuildBgs(); this._updVram();
    const need = [];
    if (this._bSC.length) need.push('shC');
    if (this._bC.length) need.push('pC');
    if (this._dSO.length || this._dCF.some((b) => b.sk && !b.c)) need.push('shSO', 'pSO');
    if (this._dSC.length || this._dCF.some((b) => b.sk && b.c)) need.push('shSC', 'pSC');
    if (this._scatterLayers.length) {
      need.push('cull');
      for (const s of this._scatterLayers) { if (s.cSh) need.push(s.isC ? 'shScC' : 'shScO'); if (!s.cp) need.push(s.isC ? 'pScC' : 'pScO'); }
    }
    if (this._bW.length) need.push('w');
    if (this._dG.length) need.push('gB', 'gF');
    if (this._lCnt > MAX_U_LIGHTS) need.push('cl');
    const ps = [];
    if (need.length) ps.push(this._ensurePipes(need));
    if (bakeNeedP) ps.push(bakeNeedP);
    return ps.length ? Promise.all(ps).then(() => undefined) : undefined;
  }

  updateSkinMatrices(idx, jm) {
    if (!this.device || !this._skJB || !jm) return false;
    const sk = this._skins[idx]; if (!sk) return false;
    const src = jm instanceof Float32Array ? jm : new Float32Array(jm), len = Math.min(src.byteLength, sk.byteLength);
    if (len <= 0) return false;
    this.device.queue.writeBuffer(this._skJB, sk.offsetBytes, src.buffer, src.byteOffset, len);
    return true;
  }

  updateMorphWeights(objIdx, wts) {
    if (!this.device || !this._skMB || !wts) return false;
    const off = this._mMap.get(objIdx); if (off === undefined) return false;
    this._mwSt.set([wts[0] ?? 0, wts[1] ?? 0, wts[2] ?? 0, wts[3] ?? 0]);
    this.device.queue.writeBuffer(this._skMB, off, this._mwSt);
    return true;
  }

  updateMaterial(idx, desc) {
    if (!this.device || !this._materialBuffer || idx < 0 || idx >= this._mCache.length) return;
    packMaterialGpu(Object.assign(this._mCache[idx], desc), this._mSt, 0, this.pbrBaker?.customLayerMap);
    this.device.queue.writeBuffer(this._materialBuffer, idx * MATERIAL_GPU_BYTES, this._mSt);
  }

  updateTransform(idx, tm) {
    if (!this.device || !this._instanceBuffer) return;
    const slot = this._objToSlot ? this._objToSlot[idx] : idx;
    if (slot === undefined || slot < 0) return;
    const m = (!ArrayBuffer.isView(tm) && !Array.isArray(tm)) ? mat4.fromTRS(tm.pos, tm.rot, tm.scale, tm.quat, this._tM) : tm;
    const r = this._rSt;
    r[0] = m[0]; r[1] = m[4]; r[2] = m[8]; r[3] = m[12];
    r[4] = m[1]; r[5] = m[5]; r[6] = m[9]; r[7] = m[13];
    r[8] = m[2]; r[9] = m[6]; r[10] = m[10]; r[11] = m[14];
    this.device.queue.writeBuffer(this._instanceBuffer, slot * RENDER_INSTANCE_BYTES, r);
    const c = this._centers[idx]; if (c) { c[0] = m[12]; c[1] = m[13]; c[2] = m[14]; }
  }
  updateObjectTransform(i, tm) { return this.updateTransform(i, tm); }

  setEnvironment(env = {}) {
    if (typeof env === 'string') env = { preset: env };
    const pk = env.preset ?? env.modeName ?? (typeof env.mode === 'string' ? env.mode : null);
    const base = (pk && ENVIRONMENT_PRESETS[pk]) ? ENVIRONMENT_PRESETS[pk] : this._env;
    const nx = { ...base, ...env };
    if (typeof nx.mode === 'string') nx.mode = ENV_MODES[nx.mode] ?? 0;
    else if (pk && ENV_MODES[pk] !== undefined) nx.mode = ENV_MODES[pk];
    if (env.sunDir) nx.sunDir = vec3.normalize(env.sunDir);
    else if (env.sunElevation !== undefined || env.sunAzimuth !== undefined || pk) nx.sunDir = sunDirFromAngles(nx.sunElevation ?? 28, nx.sunAzimuth ?? 42);
    for (const k of ['sunColor', 'skyZenith', 'skyHorizon', 'groundColor']) if (env[k]) nx[k] = parseColorLinear(env[k], base[k], true);
    if (Array.isArray(env.lights)) this.setLights(env.lights);
    if (env.hdri !== undefined) this.setHDRI(env.hdri, env);
    else {
      if (env.hdriIntensity !== undefined) this._hdriIntensity = Number(env.hdriIntensity);
      if (env.hdriRotation !== undefined) this._hdriRotation = Number(env.hdriRotation);
      if (env.hdriBackground !== undefined) this._hdriBg = Boolean(env.hdriBackground);
    }
    this._env = nx; this._writePost();
  }

  setLights(lights = []) { this._lights = Array.isArray(lights) ? lights : []; this._lCnt = Math.min(this._lights.length, MAX_CLUSTER_LIGHTS); this._lDirty = true; if (this._lCnt > MAX_U_LIGHTS && this._pDef) this._ensurePipes(['cl']); }
  updateLights(a, b) { if (typeof a === 'number') return this.updateLight(a, b); this.setLights(a); }
  updateLight(i, d) { if (i >= 0 && i < MAX_CLUSTER_LIGHTS) { this._lights[i] = { ...(this._lights[i] || {}), ...d }; if (i + 1 > this._lCnt) this._lCnt = i + 1; this._lDirty = true; } }

  _packLights() {
    const f = this._lSt, n = this._lCnt, list = this._lights;
    for (let li = 0; li < n; li++) {
      const o = li * 16, lt = list[li];
      if (!lt || lt.enabled === false) { f[o + 15] = 0; continue; }
      const lp = lt.pos ?? lt.position;
      f[o] = lp ? lp[0] : 0; f[o + 1] = lp ? lp[1] : 5; f[o + 2] = lp ? lp[2] : 0; f[o + 3] = lt.range ?? 45;
      writeColorFast(lt.color, f, o + 4, 1, 0.85, 0.55, true); f[o + 7] = lt.intensity ?? lt.power ?? 10;
      if (lt.type === 'spot' || (lt.type !== 'point' && Boolean(lt.dir || lt.direction || lt.spot))) {
        const ld = lt.dir ?? lt.direction, dx = ld ? ld[0] : 0, dy = ld ? ld[1] : -1, dz = ld ? ld[2] : 0, iv = 1 / (Math.hypot(dx, dy, dz) || 1);
        const out = lt.outerCone ?? lt.spot?.outerConeAngle ?? lt.angle ?? 0.45, inn = lt.innerCone ?? lt.spot?.innerConeAngle ?? out * 0.65;
        f[o + 8] = dx * iv; f[o + 9] = dy * iv; f[o + 10] = dz * iv; f[o + 11] = Math.cos(out); f[o + 12] = Math.cos(inn);
      } else { f[o + 8] = 0; f[o + 9] = -1; f[o + 10] = 0; f[o + 11] = -2; f[o + 12] = -2; }
      f[o + 13] = lt.radius ?? 0.25; f[o + 14] = 0; f[o + 15] = 1;
    }
    for (let li = n; li < MAX_U_LIGHTS; li++) f[li * 16 + 15] = 0;
    if (n > MAX_U_LIGHTS && this.device && this._clL) this.device.queue.writeBuffer(this._clL, 0, f.buffer, 0, n * 64);
    this._lDirty = false;
  }

  setAOVMode(mode) {
    this._aovMode = typeof mode === 'string' ? (AOV_MODES[mode] ?? AOV_MODES[mode.toLowerCase()] ?? 0) : clampV(Number(mode) | 0, 0, 7);
    this._telemetry.aovMode = Object.keys(AOV_MODES).find((k) => AOV_MODES[k] === this._aovMode) ?? 'beauty';
  }

  _resCtx(pipeline, bindGroupLayout) {
    return {
      device: this.device, queue: this.device.queue, pipeline, bindGroupLayout,
      frameUniformBuffer: this._frameBuffer, mainSceneBindGroupLayout: this._bgl.mainScene,
      mainSceneBindGroup: this._bg.mainScene, msaa: this._msaa, renderer: this,
    };
  }

  addComputePass(dOrId, opts) {
    if (!this.device) throw new Error('addComputePass before init');
    const d = typeof dOrId === 'string' ? { ...(opts || {}), id: dOrId } : dOrId;
    if (!d?.id || !d?.wgsl) throw new Error('addComputePass requires {id,wgsl}');
    if (this._cp.has(d.id)) this.removeCustomPass(d.id);
    const module = this.device.createShaderModule({ code: d.wgsl });
    let bgl = null, layout = 'auto';
    if (Array.isArray(d.bindGroupLayoutEntries)) { bgl = this.device.createBindGroupLayout({ entries: d.bindGroupLayoutEntries }); layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }); }
    const pipeline = this.device.createComputePipeline({ layout, compute: { module, entryPoint: d.entryPoint ?? 'main' } });
    if (!bgl) try { bgl = pipeline.getBindGroupLayout(0); } catch {}
    const entry = {
      id: d.id, kind: 'compute', pipeline, bindGroupLayout: bgl, workgroups: d.workgroups ?? [1, 1, 1],
      updateUniforms: d.updateUniforms ?? null, beforeDispatch: d.beforeDispatch ?? null, dispatch: d.dispatch ?? null,
      resources: d.createResources?.(this._resCtx(pipeline, bgl)) ?? {},
    };
    this._cp.set(d.id, entry); this._telemetry.customPasses = this._cp.size + this._rp.size; return entry;
  }

  addRenderPass(dOrId, opts) {
    if (!this.device) throw new Error('addRenderPass before init');
    const d = typeof dOrId === 'string' ? { ...(opts || {}), id: dOrId } : dOrId;
    if (!d?.id || !d?.wgsl) throw new Error('addRenderPass requires {id,wgsl}');
    if (this._rp.has(d.id)) this.removeCustomPass(d.id);
    const module = this.device.createShaderModule({ code: d.wgsl });
    let bgl = Array.isArray(d.bindGroupLayoutEntries) ? this.device.createBindGroupLayout({ entries: d.bindGroupLayoutEntries }) : null;
    const g0 = d.includeMainSceneBindGroup ? this._bgl.mainScene : d.includeFrameBindGroup ? this._bgl.frameOnly : null;
    const layout = g0 ? this.device.createPipelineLayout({ bindGroupLayouts: bgl ? [g0, bgl] : [g0] }) : bgl ? this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }) : 'auto';
    const pipeline = this.device.createRenderPipeline({
      layout,
      vertex: { module, entryPoint: d.vertexEntry ?? 'vs_main', buffers: d.vertexBuffers ?? [] },
      fragment: { module, entryPoint: d.fragmentEntry ?? 'fs_main', targets: [{ format: 'rgba16float', blend: resBlend(d.blend) }] },
      primitive: { topology: d.topology ?? 'triangle-list', cullMode: d.cullMode ?? 'none', frontFace: d.frontFace ?? 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: d.depthWrite ?? false, depthCompare: d.depthCompare ?? 'greater-equal' },
      multisample: d.multisample ?? { count: this._msaa },
    });
    if (!bgl) try { bgl = pipeline.getBindGroupLayout(g0 ? 1 : 0); } catch {}
    const entry = {
      id: d.id, kind: 'render', stage: d.stage === 'transparent' ? 'transparent' : 'postOpaque', depthWrite: Boolean(d.depthWrite),
      pipeline, bindGroupLayout: bgl,
      incF: Boolean(d.includeFrameBindGroup), incM: Boolean(d.includeMainSceneBindGroup),
      updateUniforms: d.updateUniforms ?? null, draw: d.draw ?? null,
      resources: d.createResources?.(this._resCtx(pipeline, bgl)) ?? {},
    };
    this._rp.set(d.id, entry); this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size; return entry;
  }

  addShadowPass(dOrId, opts) {
    if (!this.device) throw new Error('addShadowPass before init');
    const d = typeof dOrId === 'string' ? { ...(opts || {}), id: dOrId } : dOrId;
    if (!d?.id || !d?.wgsl) throw new Error('addShadowPass requires {id,wgsl}');
    if (this._sp.has(d.id)) this.removeCustomPass(d.id);
    const module = this.device.createShaderModule({ code: d.wgsl });
    let bgl = Array.isArray(d.bindGroupLayoutEntries) ? this.device.createBindGroupLayout({ entries: d.bindGroupLayoutEntries }) : null;
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: bgl ? [this._bgl.sh, bgl] : [this._bgl.sh] });
    const pipeline = this.device.createRenderPipeline({
      layout,
      vertex: { module, entryPoint: d.vertexEntry ?? 'vs_shadow', buffers: d.vertexBuffers ?? [] },
      ...(d.fragmentEntry ? { fragment: { module, entryPoint: d.fragmentEntry, targets: [] } } : {}),
      primitive: { topology: d.topology ?? 'triangle-list', cullMode: d.cullMode ?? 'back', frontFace: d.frontFace ?? 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 },
    });
    if (!bgl) try { bgl = pipeline.getBindGroupLayout(1); } catch {}
    const entry = {
      id: d.id, kind: 'shadow', pipeline, bindGroupLayout: bgl,
      draw: d.draw ?? null, resources: d.createResources?.(this._resCtx(pipeline, bgl)) ?? {},
    };
    this._sp.set(d.id, entry); this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size; return entry;
  }

  removeCustomPass(id) {
    const clean = (e) => { if (!e?.resources) return; if (typeof e.resources.destroy === 'function') try { e.resources.destroy(); } catch {} else { destroyAll(e.resources.buffers ?? []); destroyAll(e.resources.textures ?? []); } };
    for (const m of [this._cp, this._rp, this._sp]) if (m.has(id)) { clean(m.get(id)); m.delete(id); }
    this._telemetry.customPasses = this._cp.size + this._rp.size + this._sp.size;
  }
  clearCustomPasses() { for (const id of [...this._cp.keys(), ...this._rp.keys(), ...this._sp.keys()]) this.removeCustomPass(id); }

  _snapVP(c, r, sd, up, zp, zn, zf, out) {
    mat4.lookAt([c[0] + sd[0] * zp, c[1] + sd[1] * zp, c[2] + sd[2] * zp], c, up, this._svM);
    mat4.ortho01(-r, r, -r, r, zn, zf, this._spM); mat4.multiply(this._spM, this._svM, out);
    const hm = this._shSz * 0.5;
    out[12] += (Math.round(out[12] * hm) - out[12] * hm) / hm; out[13] += (Math.round(out[13] * hm) - out[13] * hm) / hm;
  }

  _updFrame(cam, t) {
    const cp = cam.pos ?? cam.position ?? cam.eye ?? [0, 3, 10], ct = cam.target ?? cam.lookAt ?? [0, 0, 0], cu = cam.up ?? [0, 1, 0];
    const rf = cam.fovY ?? cam.fov ?? 48, fov = rf > 3.2 ? rf * (Math.PI / 180) : rf;
    const asp = this.width / Math.max(1, this.height), np = cam.near ?? 0.05, fp = cam.far ?? 1500;
    if (this._hasPrevVp) this._prevVpM.set(this._unjitVpM);
    const svp = cam.viewProjReversedZ ?? cam.viewProj;
    let jx = 0, jy = 0;
    const taaOn = this._taa && this._aovMode === 0;
    if (svp) {
      this._unjitVpM.set(svp); this._vpM.set(svp);
    } else {
      const vw = cam.view ? (this._vM.set(cam.view), this._vM) : mat4.lookAt(cp, ct, cu, this._vM);
      const sp = cam.projReversedZ ?? cam.proj;
      const pm = sp ? (this._pM.set(sp), this._pM) : mat4.perspectiveReversedZ(fov, asp, np, fp, this._pM);
      mat4.multiply(pm, vw, this._unjitVpM);
      if (taaOn) {
        const hi = this._fi & 15;
        jx = (HALTON_X[hi] - 0.5) * (2 / Math.max(1, this.width));
        jy = (HALTON_Y[hi] - 0.5) * (2 / Math.max(1, this.height));
        pm[8] += jx; pm[9] += jy;
        mat4.multiply(pm, vw, this._vpM);
      } else this._vpM.set(this._unjitVpM);
    }
    if (!this._hasPrevVp) { this._prevVpM.set(this._unjitVpM); this._hasPrevVp = true; }
    mat4.invert(this._vpM, this._ivpM);
    const fwd = vec3.normalize(vec3.sub(ct, cp)), rU = vec3.normalize(vec3.cross(fwd, cu)), uU = vec3.cross(rU, fwd), th = Math.tan(fov * 0.5);
    const e = this._env, sd = vec3.normalize(e.sunDir ?? [0.4, 0.6, 0.65]);
    const shStr = this._shadows ? (e.shadowStrength ?? 1) : 0;
    const farR = clampV(this._shBnd.radius * 1.12, 0.08, 140), nearR = farR > 2.5 ? Math.min(farR * 0.25, 14) : farR * 0.45;
    const fDist = Math.min(vec3.dist(cp, ct), nearR * 0.72);
    if (shStr > 0.001) {
      const lUp = Math.abs(sd[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0], zp0 = Math.max(farR * 2.5, nearR * 4.5);
      this._snapVP([cp[0] + fwd[0] * fDist, cp[1] + fwd[1] * fDist, cp[2] + fwd[2] * fDist], nearR, sd, lUp, zp0, Math.max(0.02, zp0 * 0.05), zp0 * 2.15, this._s0M);
      this._snapVP(this._shBnd.center, farR, sd, lUp, farR * 2.4, farR * 0.1, farR * 5.2, this._s1M);
    }
    extractReversedZFrustumPlanes(this._unjitVpM, this._frustumPlanes);

    const f = this._fF, u = this._fU, wd = e.windDir ?? [0.85, 0.52], wl = Math.hypot(wd[0], wd[1]) || 1;
    f.set(this._vpM, 0); f.set(this._ivpM, 16); f.set(this._s0M, 32);
    f.set([
      cp[0], cp[1], cp[2], t, rU[0] * th * asp, rU[1] * th * asp, rU[2] * th * asp, np,
      uU[0] * th, uU[1] * th, uU[2] * th, fp, fwd[0], fwd[1], fwd[2], fov,
      this.width, this.height, 1 / this.width, 1 / this.height,
      sd[0], sd[1], sd[2], e.sunIntensity ?? 4, e.sunColor[0], e.sunColor[1], e.sunColor[2], e.ambientIntensity ?? 0.9,
      e.skyZenith[0], e.skyZenith[1], e.skyZenith[2], e.cloudCoverage ?? 0.4,
      e.skyHorizon[0], e.skyHorizon[1], e.skyHorizon[2], e.fogDensity ?? 0.002,
      e.groundColor[0], e.groundColor[1], e.groundColor[2], e.fogHeightFalloff ?? 0.035,
      e.waterLevel ?? 0, e.windSpeed ?? 8, wd[0] / wl, wd[1] / wl,
      e.exposure ?? 1.08, e.bloomStrength ?? 0.22, e.bloomThreshold ?? 1.15, e.vignette ?? 0.1,
    ], 48);
    u[96] = e.mode ?? 0; u[97] = this._aovMode; u[98] = this._lCnt; u[99] = this._fi >>> 0;
    if ((e.mode ?? 0) === 5) {
      const boxes = e.softboxes ?? BOXES;
      for (let b = 0; b < 3; b++) {
        const bx = boxes[b] ?? BOXES[b], bd = vec3.normalize(bx.dir ?? [0, 1, 0]), bc = parseColorLinear(bx.color, [1, 1, 1], true);
        f.set([bd[0], bd[1], bd[2], bx.intensity ?? 2, bc[0], bc[1], bc[2], bx.width ?? 0.28], 100 + b * 8);
      }
    }
    f.set([this._shSz, clampV(nearR * 0.0018, 0.00012, 0.036), 0.00055, shStr], 124);
    if (this._lDirty) this._packLights();
    f.set(this._lSt.subarray(0, 128), 128);
    f.set(this._s0M, 256); f.set(this._s1M, 272);
    f.set([
      fDist + nearR * 0.85, clampV(farR * 0.002, 0.00015, 0.068), 0.00075, nearR * 0.3,
      (this._ssao || this._ssgi) && this._aovMode === 0 ? 1 : 0,
      this._ssao ? (e.ssaoStrength ?? 0.52) : 0, this._ssgi ? (e.ssgiStrength ?? 0.28) : 0, e.ssaoRadius ?? 0.045,
    ], 288);
    f.set(this._prevVpM, 296);
    const hAct = Boolean(this._hdriEnv?.isActive);
    f.set([
      hAct ? this._hdriIntensity : 0, this._hdriRotation, hAct ? Math.max(0, (this._hdriEnv.mipCount || 6) - 1) : 0, hAct && this._hdriBg ? 1 : 0,
      this._ssr && this._aovMode === 0 ? (e.ssrStrength ?? 0.85) : 0,
      taaOn ? (this._taaReset ? 1.0 : 0.10) : 0,
      jx, jy,
    ], 312);
    this.device.queue.writeBuffer(this._frameBuffer, 0, this._fBuf);
    return cp;
  }

  _drawB(p, list, pipe) {
    if (!list.length) return 0;
    p.setBindGroup(1, this._bg.mi); p.setPipeline(typeof pipe === 'string' ? this._pipe(pipe) : pipe);
    for (let i = 0; i < list.length; i++) { const b = list[i]; p.drawIndexed(b.ic, b.n, b.fi, b.bv, b.fI); }
    return list.length;
  }

  _drawSk(p, list, pipe, shOnly = false) {
    if (!list.length || !this._skVB) return 0;
    p.setVertexBuffer(1, this._skVB); p.setPipeline(typeof pipe === 'string' ? this._pipe(pipe) : pipe);
    let dc = 0;
    for (let i = 0; i < list.length; i++) {
      const d = list[i]; if (shOnly && !d.cSh) continue;
      p.setBindGroup(1, d.bg); p.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot); dc++;
    }
    return dc;
  }

  _fs(enc, view, pipe, bg, loadOp = 'clear') {
    const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    p.setPipeline(typeof pipe === 'string' ? this._pipe(pipe) : pipe); p.setBindGroup(0, bg); p.draw(3, 1, 0, 0); p.end();
  }

  _shPass(enc, li, bg, hasG, ctx) {
    let dc = 0; const sp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: this._shLV[li], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    sp.setBindGroup(0, bg);
    if (hasG) {
      sp.setVertexBuffer(0, this._vertexBuffer); sp.setIndexBuffer(this._indexBuffer, 'uint32');
      dc += this._drawB(sp, this._bSO, 'shO') + this._drawB(sp, this._bSC, 'shC') + this._drawSk(sp, this._dSO, 'shSO', true) + this._drawSk(sp, this._dSC, 'shSC', true);
      for (const b of this._dCF) if (b.sk) dc += this._drawSk(sp, b.d, b.c ? 'shSC' : 'shSO', true);
      for (const s of this._scatterLayers) {
        if (!s.cSh || (li === 1 && s.bounds.radius < 0.75)) continue;
        sp.setPipeline(this._pipe(s.isC ? 'shScC' : 'shScO')); sp.setBindGroup(1, s.sBg); sp.drawIndexed(s.ic, s.count, s.fi, s.bv, 0); dc++;
      }
    }
    for (const s of this._sp.values()) {
      sp.setPipeline(s.pipeline);
      s.draw?.(sp, { ...ctx, cascadeIndex: li, pipeline: s.pipeline, resources: s.resources }); dc++;
    }
    sp.end(); return dc;
  }

  render(camera, timeSec = 0) {
    if (!this.initialized || this.disposed) return;
    if (!this._benchMode && this._inFlight >= 2) return;
    this._lastCam = camera;
    const t0 = performance.now(), dt = this._fi === 0 ? 1 / 60 : clampV(timeSec - this._lt, 0.0001, 0.1);
    this._lt = timeSec;
    const camPos = this._updFrame(camera, timeSec), rt = this._rt, P = this._pipelines, bg = this._bg;
    for (const s of this._scatterLayers) {
      this._cF.set(this._frustumPlanes, 0);
      this._cU.set([s.count, s.ic, s.fi, s.bv >>> 0], 24);
      this._cF.set([camPos[0], camPos[1], camPos[2], s.md, s.bounds.center[0], s.bounds.center[1], s.bounds.center[2], s.bounds.radius], 28);
      this.device.queue.writeBuffer(s.cB, 0, this._cBuf);
    }
    const ctx = {
      device: this.device, queue: this.device.queue, time: timeSec, dt, camera, frameIndex: this._fi,
      width: this.width, height: this.height, msaa: this._msaa, frustumPlanes: this._frustumPlanes,
      mainSceneBindGroup: bg.mainScene, frameBindGroup: bg.frameOnly, frameUniformBuffer: this._frameBuffer,
    };
    for (const c of this._cp.values()) c.updateUniforms?.({ ...ctx, resources: c.resources });
    for (const r of this._rp.values()) r.updateUniforms?.({ ...ctx, resources: r.resources });

    const enc = this.device.createCommandEncoder();
    let dc = 0, tris = this._bTris ?? 0;

    for (const c of this._cp.values()) {
      c.beforeDispatch?.(enc, { ...ctx, resources: c.resources });
      const p = enc.beginComputePass(); p.setPipeline(c.pipeline);
      if (c.resources?.bindGroups) c.resources.bindGroups.forEach((g, bi) => g && p.setBindGroup(bi, g));
      else if (c.resources?.bindGroup) p.setBindGroup(0, c.resources.bindGroup);
      if (c.dispatch) c.dispatch(p, { ...ctx, resources: c.resources });
      else { const wg = typeof c.workgroups === 'function' ? c.workgroups({ ...ctx, resources: c.resources }) : c.workgroups; p.dispatchWorkgroups(wg[0] ?? 1, wg[1] ?? 1, wg[2] ?? 1); }
      p.end();
    }
    if (this._lCnt > MAX_U_LIGHTS) {
      const lp = enc.beginComputePass(); lp.setPipeline(this._pipe('cl')); lp.setBindGroup(0, bg.cl); lp.dispatchWorkgroups(36, 1, 1); lp.end();
    }
    if (this._scatterLayers.length) {
      for (const s of this._scatterLayers) enc.copyBufferToBuffer(s.iaB, 0, s.inB, 0, 20);
      const cp = enc.beginComputePass(); cp.setPipeline(this._pipe('cull'));
      for (const s of this._scatterLayers) { cp.setBindGroup(0, s.cBg); cp.dispatchWorkgroups(Math.ceil(s.count / 64), 1, 1); }
      cp.end();
    }

    const hasG = Boolean(this._vertexBuffer && this._indexBuffer);
    const runSh = this._shadows && (this._env.shadowStrength ?? 1) > 0.001 && (hasG || this._sp.size > 0);
    if (runSh) dc += this._shPass(enc, 0, bg.sh0, hasG, ctx) + this._shPass(enc, 1, bg.sh1, hasG, ctx);

    const hasTr = [...this._rp.values()].some((r) => r.stage === 'transparent');
    const needTr = this._bW.length > 0 || this._dG.length > 0 || hasTr;
    const runAo = (this._ssao || this._ssgi) && this._aovMode === 0, msaa = this._msaa > 1;
    const runSsr = this._ssr && this._aovMode === 0 && Boolean(rt.ssrv);
    const runTaa = this._taa && this._aovMode === 0 && Boolean(rt.tAv && rt.tBv);
    const needDepth = needTr || runAo || runSsr || runTaa || this._extDepthReq > 0;
    const runCustomRp = (pass, stg, dwFilter = null) => {
      for (const r of this._rp.values()) {
        if (r.stage !== stg) continue;
        if (dwFilter !== null && r.depthWrite !== dwFilter) continue;
        pass.setPipeline(r.pipeline);
        if (r.incM) pass.setBindGroup(0, bg.mainScene); else if (r.incF) pass.setBindGroup(0, bg.frameOnly);
        r.draw?.(pass, { ...ctx, pipeline: r.pipeline, resources: r.resources }); dc++;
      }
    };

    {
      const ca = msaa
        ? { view: rt.hmv, resolveTarget: needTr ? rt.ocv : rt.hv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: needTr ? 'store' : 'discard' }
        : { view: rt.hv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' };
      const mp = enc.beginRenderPass({ colorAttachments: [ca], depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: needDepth ? 'store' : 'discard' } });
      if (hasG) {
        mp.setVertexBuffer(0, this._vertexBuffer); mp.setIndexBuffer(this._indexBuffer, 'uint32'); mp.setBindGroup(0, bg.mainScene);
        dc += this._drawB(mp, this._bO, 'pO') + this._drawB(mp, this._bC, 'pC') + this._drawSk(mp, this._dSO, 'pSO') + this._drawSk(mp, this._dSC, 'pSC');
        for (const b of this._dCF) dc += b.sk ? this._drawSk(mp, b.d, b.p) : this._drawB(mp, b.b, b.p);
        for (const s of this._scatterLayers) {
          mp.setPipeline(s.cp ?? this._pipe(s.isC ? 'pScC' : 'pScO')); mp.setBindGroup(1, s.dBg); mp.drawIndexedIndirect(s.inB, 0);
          dc++; tris += Math.round((s.ic / 3) * s.vis);
        }
      }
      runCustomRp(mp, 'postOpaque', true);
      // Early-Z Sky: depthCompare 'equal' at z=0.0 skips 100% of pixels covered by opaque meshes & meshlets!
      mp.setPipeline(this._pipe('sky')); mp.setBindGroup(0, bg.sky); mp.draw(3, 1, 0, 0); dc++;
      runCustomRp(mp, 'postOpaque', false);
      mp.end();
    }

    if (needDepth) {
      if (msaa) {
        const dp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
        dp.setPipeline(this._pipe('dRes')); dp.setBindGroup(0, bg.dRes); dp.draw(3, 1, 0, 0); dp.end(); dc++;
      } else enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, [this.width, this.height, 1]);
      this._prevDepthValid = true;
    }

    if (runAo) {
      if (!msaa && needTr) enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, [this.width, this.height, 1]);
      this._fs(enc, rt.sAv, 'sGen', needTr ? bg.sgO : bg.sgH);
      this._fs(enc, rt.sBv, 'sBlr', bg.sbH); this._fs(enc, rt.sAv, 'sBlr', bg.sbV); dc += 3;
    }

    if (needTr) {
      if (!msaa && !runAo) enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, [this.width, this.height, 1]);
      const tp = enc.beginRenderPass({
        colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: rt.hv, loadOp: 'load', storeOp: 'discard' } : { view: rt.hv, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: rt.dv, depthLoadOp: 'load', depthStoreOp: 'discard' },
      });
      if (hasG) {
        tp.setVertexBuffer(0, this._vertexBuffer); tp.setIndexBuffer(this._indexBuffer, 'uint32'); tp.setBindGroup(0, bg.tr); tp.setBindGroup(1, bg.mi);
        dc += this._drawB(tp, this._bW, 'w');
        if (this._dG.length) {
          const gB = this._pipe('gB'), gF = this._pipe('gF');
          for (const d of this._dG) { const c = this._centers[d.oi]; d.d2 = (c[0] - camPos[0]) ** 2 + (c[1] - camPos[1]) ** 2 + (c[2] - camPos[2]) ** 2; }
          if (this._dG.length > 1) this._dG.sort((a, b) => b.d2 - a.d2);
          for (const d of this._dG) { tp.setPipeline(gB); tp.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot); tp.setPipeline(gF); tp.drawIndexed(d.ic, 1, d.fi, d.bv, d.slot); dc += 2; }
        }
      }
      runCustomRp(tp, 'transparent'); tp.end();
    }

    if (runSsr) { this._fs(enc, rt.ssrv, 'ssr', bg.ssr); dc++; }

    let b0Bg = bg.b0, compBg = bg.comp;
    if (runTaa) {
      const writeB = this._taaIdx === 0;
      this._fs(enc, writeB ? rt.tBv : rt.tAv, 'taa', writeB ? bg.taa0 : bg.taa1); dc++;
      b0Bg = writeB ? bg.b0B : bg.b0A; compBg = writeB ? bg.compB : bg.compA;
      this._taaIdx ^= 1; this._taaReset = false;
    }

    if (this._aovMode === 0 && (this._env.bloomStrength ?? 0.22) > 0.001) {
      this._fs(enc, rt.b0v, 'bBr', b0Bg); this._fs(enc, rt.b1v, 'bDn', bg.b1); this._fs(enc, rt.b2v, 'bDn', bg.b2);
      this._fs(enc, rt.b1v, 'bUp', bg.b3, 'load'); this._fs(enc, rt.b0v, 'bUp', bg.b4, 'load'); dc += 5;
    }
    this._fs(enc, this.context.getCurrentTexture().createView(), 'comp', compBg); dc++;

    const doRb = this._scatterLayers.length > 0 && !this._rbPend && (this._fi % 30 === 0);
    if (doRb) for (const s of this._scatterLayers) enc.copyBufferToBuffer(s.inB, 0, s.rbB, 0, 20);
    this.device.queue.submit([enc.finish()]);
    if (!this._benchMode) {
      this._inFlight++;
      this.device.queue.onSubmittedWorkDone().then(() => { this._inFlight = Math.max(0, this._inFlight - 1); }, () => { this._inFlight = Math.max(0, this._inFlight - 1); });
    }
    if (doRb) {
      this._rbPend = true;
      Promise.all(this._scatterLayers.slice().map(async (s) => {
        try { await s.rbB.mapAsync(GPUMapMode.READ); const v = new Uint32Array(s.rbB.getMappedRange(0, 20))[1]; s.rbB.unmap(); s.vis = v; return Math.max(0, s.count - v); } catch { return 0; }
      })).then((cs) => { if (!this.disposed) this._telemetry.culledInstances = cs.reduce((a, b) => a + b, 0); this._rbPend = false; });
    }

    const t1 = performance.now();
    this._telemetry.cpuSubmitMs = t1 - t0; this._telemetry.drawCalls = dc; this._telemetry.triangles = tris;
    if (this._ftS > 0) {
      this._ft[this._ftC] = t1 - this._ftS; this._ftC = (this._ftC + 1) % 60; if (this._ftN < 60) this._ftN++;
      const s = Array.from(this._ft.subarray(0, this._ftN)).sort((a, b) => a - b), p50 = s[this._ftN >> 1], p95 = s[Math.min(this._ftN - 1, Math.floor(this._ftN * 0.95))];
      this._telemetry.frameMsP50 = Number(p50.toFixed(2)); this._telemetry.frameMsP95 = Number(p95.toFixed(2)); this._telemetry.fps = p50 > 0.01 ? Math.round(1000 / p50) : 0;
    }
    this._ftS = t1; this._fi++;
  }

  async pickAt(x, y) {
    if (!this.initialized || this.disposed || !this._vertexBuffer) return { hit: false, pickId: 0, objectId: null, objectIndex: -1 };
    const px = clampV(Math.floor(x), 0, this.width - 1), py = clampV(Math.floor(y), 0, this.height - 1), rt = this._rt;
    if (!rt.pk) {
      rt.pk = this._tex(this.width, this.height, 'r32uint', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC); rt.pkv = rt.pk.createView();
      rt.pd = this._tex(this.width, this.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT); rt.pdv = rt.pd.createView();
    }
    if (!this._pkRB) this._pkRB = this._buf(256, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const pkK = [];
    if (this._bP.length) pkK.push('pk');
    if (this._dSP.length) pkK.push('pkS');
    if (this._scatterLayers.length) pkK.push('pkSc');
    if (pkK.length) await this._ensurePipes(pkK);
    const enc = this.device.createCommandEncoder();
    const p = enc.beginRenderPass({ colorAttachments: [{ view: rt.pkv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }], depthStencilAttachment: { view: rt.pdv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    p.setVertexBuffer(0, this._vertexBuffer); p.setIndexBuffer(this._indexBuffer, 'uint32'); p.setBindGroup(0, this._bg.pk);
    this._drawB(p, this._bP, 'pk'); this._drawSk(p, this._dSP, 'pkS');
    for (const s of this._scatterLayers) { p.setPipeline(this._pipe('pkSc')); p.setBindGroup(1, s.dBg); p.drawIndexedIndirect(s.inB, 0); }
    p.end();
    enc.copyTextureToBuffer({ texture: rt.pk, origin: [px, py, 0] }, { buffer: this._pkRB, bytesPerRow: 256 }, [1, 1, 1]);
    this.device.queue.submit([enc.finish()]);
    await this._pkRB.mapAsync(GPUMapMode.READ);
    const pickId = new Uint32Array(this._pkRB.getMappedRange(0, 4))[0];
    this._pkRB.unmap();
    return { hit: pickId !== 0, pickId, objectId: this._idMap.get(pickId) ?? null, objectIndex: this._idxMap.get(pickId) ?? -1 };
  }

  _updVram() { this._telemetry.vramEstimateMB = Number(((this._vP + this._vR + this._vS) / 1048576).toFixed(2)); }
  getTelemetry() { return { ...this._telemetry, cpuSubmitMs: Number(this._telemetry.cpuSubmitMs.toFixed(2)) }; }

  async runGpuBenchmark(frames = 120, camera = null) {
    const n = Math.max(1, Number(frames) | 0);
    if (!this.initialized || this.disposed || !this.device) return { frames: 0, wallMsPerFrame: 0, uncappedFps: 0 };
    const cam = camera ?? this._lastCam ?? { eye: [0, 3, 10], target: [0, 0, 0] }, tb = this._lt || 0;
    this._benchMode = true;
    try {
      this.render(cam, tb); this.render(cam, tb + 1 / 60); await this.device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let i = 0; i < n; i++) this.render(cam, tb + (i + 2) / 60);
      await this.device.queue.onSubmittedWorkDone();
      const ms = Math.max(0.001, performance.now() - t0), w = ms / n;
      return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number(w.toFixed(3)), uncappedFps: Number((1000 / w).toFixed(1)) };
    } finally { this._benchMode = false; this._inFlight = 0; }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true; this.initialized = false;
    this.clearCustomPasses(); this._freeScene(); this._freeRt(); this._cfp.clear(); this._pPend?.clear(); this._pDef = null;
    try { this.pbrBaker?.destroy(); } catch {}
    try { this._hdriEnv?.destroy(); } catch {}
    try { this._hdriFallback?.destroy(); } catch {}
    destroyAll([this._shT, this._frameBuffer, this._cUbf, this._sbUbf, this._bUbf, this._materialBuffer, this._clL, this._clG, this._clI, ...(this._dum ?? []), this._pkRB]);
    try { this.context?.unconfigure(); } catch {}
    try { this.device?.destroy(); } catch {}
    this.device = this.context = null;
  }
}
