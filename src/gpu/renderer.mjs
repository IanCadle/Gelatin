// WebGpuCinemaRenderer: the frame graph, lazy code-split features, direct-to-swapchain fast path,
// RTE Float64 camera-relative transforms, GPU culling, GPURenderBundle caching, and exponential-backoff TDR recovery.
import { aovName, clamp, ENV_MODES, mat4, MAX_CLUSTER_LIGHTS, normalizeEnvironment, TEXTURE_SLOTS, vec3, warnOnce, warnUnknownKeys } from '../core/index.mjs';
import { extractReversedZFrustumPlanes } from './frustum.mjs';
import { FrameTimes } from './frame-times.mjs';
import { GpuScene } from './gpu-scene.mjs';
import { asScene, SceneEdits } from './live-scene.mjs';
import { homeOf } from './scene-records.mjs';
import { MAX_LOCAL_SHADOWS, MAX_UNIFORM_LIGHTS, packLights } from './light-pack.mjs';
import { BLEND, Pipelines, shaderProblem } from './pipelines.mjs';
import { shadowSphere, sunAreas, sunMatrix } from './sun-shadow.mjs';
import { traitBits, traitConstants } from './pbr-include.mjs';
import { AOV_MODES, CLUSTER_COUNT, CLUSTER_MAX_LIGHTS, CULL_UNIFORM_BYTES, FRAME_UNIFORM_BYTES } from './shaders-core.mjs';

let hdrFrameMod = null, hdrFrameProm = null;
const loadHdrFrame = () => hdrFrameMod ? Promise.resolve(hdrFrameMod) : (hdrFrameProm ??= import('./hdr-frame.mjs').then((m) => (hdrFrameMod = m)));

const HALTON_X = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625, 0.3125, 0.8125, 0.1875, 0.6875, 0.4375, 0.9375, 0.03125];
const HALTON_Y = [0.333333, 0.666667, 0.111111, 0.444444, 0.777778, 0.222222, 0.555556, 0.888889, 0.037037, 0.37037, 0.703704, 0.148148, 0.481481, 0.814815, 0.259259, 0.592593];

const LOCAL_SHADOW_SIZE = 512;
const AOV_NAMES = /* @__PURE__ */ Object.keys(AOV_MODES);
const KINDS = ['compute', 'render', 'shadow', 'pick'];
const R1_FEATURES = ['texture-compression-bc', 'texture-compression-etc2', 'texture-compression-astc', 'subgroups', 'shader-f16', 'primitive-index'];
const AUTO_GPU_CULL_INSTANCES = 512;
const AUTO_GPU_CULL_TRIS = 250000;
const ANISO_COAT_BITS = traitBits({ ANISO: true, COAT: true });
const DIRECT_PIPE_RE = /^(p(O|C|D)(CW)?|pLine|pLineStrip|pPoint)$/;
const DIRECT_SCATTER_RE = /^pSc[OCD]$/;
const EMPTY_ARR = Object.freeze([]);

const TONE_MODES = { agx: 0, 'pbr-neutral': 1, pbrNeutral: 1, none: 2, extended: 2 };
const KNOWN_OPTIONS = /* @__PURE__ */ new Set([
  'shadowSize', 'environment', 'antialias', 'powerPreference', 'extraFieldMaterials', 'msaa', 'ssao', 'ssgi', 'ssr', 'taa',
  'shadows', 'pbrTexSize', 'pbrLayers', 'preserveDrawingBuffer', 'prewarmPipelines', 'gpu', 'alphaMode', 'width', 'height',
  'onDeviceLost', 'onDeviceRestored', 'onDeviceLostPermanent', 'onNeedsFrame',
  'forceBaseline', 'gpuCull', 'recoveryBackoffMs', 'maxFieldPipelines',
  'toneMapping', 'autoExposure', 'taau', 'xegtao', 'froxelFog', 'gi', 'pathTrace', 'decals', 'areaLights', 'dof',
  'reflectionProbes', 'ssrVndf', 'preSkin', 'style', 'oceanIfft', 'wboit', 'preLightingHook', 'localShadowAtlas',
  'cameraExposure', 'contactShadows',
]);

const destroyAll = (list) => { for (const x of list) x?.destroy?.(); };
const distance2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;

function freePass(entry) {
  const made = entry.resources;
  if (typeof made?.destroy === 'function') made.destroy();
  else destroyAll([...(made?.buffers ?? []), ...(made?.textures ?? [])]);
}

/** Tiny inline 1x1 black HDRI fallback so minimal 1-ball scenes never fetch hdri.mjs. */
function makeInlineHdriFallback(device) {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const zero = new Uint16Array(4);
  const mk = () => {
    const t = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
    device.queue.writeTexture({ texture: t }, zero, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
    return t;
  };
  const envTex = mk(), irrTex = mk();
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' });
  return {
    envTex, envView: envTex.createView(), irrTex, irrView: irrTex.createView(), sampler,
    width: 1, height: 1, mipCount: 1, isActive: false,
    destroy() { try { envTex.destroy(); } catch { /* gone */ } try { irrTex.destroy(); } catch { /* gone */ } },
  };
}

/** Tiny inline 1x1 neutral ocean fallback (< 128 B VRAM) so minimal 1-ball scenes never fetch ocean-ifft.mjs. */
function makeInlineOceanFallback(device, anisoSmp) {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const uni = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const arrZero = new Uint16Array(12);
  const mkArr = () => {
    const t = device.createTexture({ size: [1, 1, 3], format: 'rgba16float', usage });
    device.queue.writeTexture({ texture: t }, arrZero, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 3]);
    return t;
  };
  const dispTex = mkArr(), slopeTex = mkArr();
  const foamTex = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage });
  device.queue.writeTexture({ texture: foamTex }, new Uint8Array([0, 0, 128, 128]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
  const shoreTex = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
  // (-60.0m seabedY, +1000.0m offshore SDF, 0, 0) in IEEE-754 float16
  device.queue.writeTexture({ texture: shoreTex }, new Uint16Array([0xd380, 0x63d0, 0, 0]), { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
  const causticTex = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
  // (1.0, 1.0, 1.0, 0.0) neutral flux in IEEE-754 float16
  device.queue.writeTexture({ texture: causticTex }, new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0]), { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
  const linSmp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  return {
    waterUniBuf: uni, linSmp, anisoSmp,
    dispView: dispTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    slopeView: slopeTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    foamView: foamTex.createView({ dimension: '2d' }),
    shoreView: shoreTex.createView({ dimension: '2d' }),
    causticView: causticTex.createView({ dimension: '2d' }),
    destroy() {
      for (const r of [uni, dispTex, slopeTex, foamTex, shoreTex, causticTex]) {
        try { r.destroy(); } catch { /* gone with device */ }
      }
    },
  };
}

/** Float64 camera-relative lookAt + projection multiply for RTE precision (< 0.01 px at 100,000+ m). */
function computeRteViewProj(targetRel, camUp, proj, outVp, v64) {
  let zx = -targetRel[0], zy = -targetRel[1], zz = -targetRel[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let rx = camUp[1] * zz - camUp[2] * zy, ry = camUp[2] * zx - camUp[0] * zz, rz = camUp[0] * zy - camUp[1] * zx;
  let rl = Math.hypot(rx, ry, rz);
  if (rl < 1e-12) { rx = 1; ry = 0; rz = 0; rl = 1; }
  rx /= rl; ry /= rl; rz /= rl;
  const ux = zy * rz - zz * ry, uy = zz * rx - zx * rz, uz = zx * ry - zy * rx;
  // View matrix with camera at relative origin [0, 0, 0] -> zero translation error!
  v64[0] = rx; v64[1] = ux; v64[2] = zx; v64[3] = 0;
  v64[4] = ry; v64[5] = uy; v64[6] = zy; v64[7] = 0;
  v64[8] = rz; v64[9] = uz; v64[10] = zz; v64[11] = 0;
  v64[12] = 0; v64[13] = 0; v64[14] = 0; v64[15] = 1;
  for (let c = 0; c < 4; c++) {
    const c4 = c * 4, b0 = v64[c4], b1 = v64[c4 + 1], b2 = v64[c4 + 2], b3 = v64[c4 + 3];
    for (let r = 0; r < 4; r++) {
      outVp[c4 + r] = proj[r] * b0 + proj[4 + r] * b1 + proj[8 + r] * b2 + proj[12 + r] * b3;
    }
  }
}

export class WebGpuCinemaRenderer extends SceneEdits {
  constructor(opts = {}) {
    super();
    this.swapFormat = 'bgra8unorm';
    this.width = this.height = 1;
    this.canvas = this.context = this.adapter = this.device = this.pbrBaker = null;
    this._settings = { environment: normalizeEnvironment(opts.environment), lights: [], aov: AOV_MODES.beauty, msaa: 4, ssao: true, ssgi: true, ssr: false, taa: false, shadows: true, shadowSize: 1536, contactShadows: false };
    this._preferredMsaa = 4;
    this._toneName = 'agx'; this._toneMode = 0; this._hdrCanvas = false; this._isMobileTbdr = false; this._isTbdr = false; this._hadLights = false;
    this.opts = {};
    this._readOptions(opts);
    this._passes = Object.fromEntries(KINDS.map((k) => [k, new Map()])); this._passCount = 0;
    this._shadowBounds = new Map();
    this._visProviders = new Map();
    this._currentSwapView = null; this._visClearDepthFirst = false;
    this._preLightingHook = typeof opts.preLightingHook === 'function' ? opts.preLightingHook : null;
    this._ext = null; this._extLoading = null;
    this._clipGrids = null;
    this._lastLightCam = '';
    this._scatterCullKey = '';
    this._motionRequests = 0;
    this._textures = this._pipes = null;
    this._rt = {}; this._bg = {}; this._hdrReady = Promise.resolve();
    this._hdri = this._hdriFallback = null; this._hdriLoad = 0; this._hdriOptions = {}; this._hdriReady = Promise.resolve(null);
    this._oceanIfft = this._oceanFallback = this._oceanMod = this._shoreMap = null; this._oceanReq = 0;
    this._skyBaker = null; this._skyLoading = null;
    this._culler = null; this._cullerLoading = null;
    this._ribbons = null; this._ribbonsLoading = null;
    this._bundles = { main: null, mainDirect: null, zPre: null, shadow: [null, null] };
    this._fullWarmed = false;
    this._preferDirect = false;
    this._sunShadowDirty = true; this._sunShadowInvalid = true; this._staticSunCount = 0;
    this._lastSunMat0 = new Float32Array(16); this._lastSunMat1 = new Float32Array(16);
    this._lastShadowVer = -1; this._lastShadowSize = 0;
    this._rttDepth = null; this._rttDepthView = null;
    this._enabledFeatures = [];
    this._depthRequests = 0; this._hasDepth = false; this._taaReset = true; this._taaIndex = 0;
    this._time = this._inFlight = 0; this._benchmarking = false; this._camera = this._lastPose = null;
    this._pickQueue = Promise.resolve(); this._recovery = null; this._backoffTimer = null; this._lostCount = 0; this._pendingScene = null;
    // Pre-allocated typed buffers & scratch arrays (zero per-frame GC allocations).
    this._lightData = new Float32Array(MAX_CLUSTER_LIGHTS * 16); this._lightMatrices = new Float32Array(MAX_LOCAL_SHADOWS * 16);
    this._localShadows = 0;
    this._clusterMetaBuf = new ArrayBuffer(16);
    this._clusterMetaF = new Float32Array(this._clusterMetaBuf); this._clusterMetaU = new Uint32Array(this._clusterMetaBuf);
    this._clusterZBias = 0; this._clusterZFar = 0; this._clusterHasDir = 0;
    this._batchOrder = []; this._batchDists = [];
    this._frameData = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._fF = new Float32Array(this._frameData); this._fU = new Uint32Array(this._frameData);
    this._cullData = new ArrayBuffer(CULL_UNIFORM_BYTES);
    this._cullF = new Float32Array(this._cullData); this._cullI = new Int32Array(this._cullData);
    this._bloomTmp = new Float32Array(5 * 64); this._blurTmp = new Float32Array(128);
    this._view = new Float32Array(16); this._projection = new Float32Array(16);
    this._viewProj = new Float32Array(16); this._steadyViewProj = new Float32Array(16); this._prevViewProj = null; this._invViewProj = new Float32Array(16);
    this._v64 = new Float64Array(16);
    this._rteOrigin = new Float64Array(3);
    this._sunMatrices = [new Float32Array(16), new Float32Array(16)]; this._sunPlanes = [new Float32Array(24), new Float32Array(24)];
    this._activeSunCascades = 2;
    this._frustum = new Float32Array(24);
    this._times = new FrameTimes(); this._readingBack = this._aside = false;
    this._counts = { cpuSubmitMs: 0, drawCalls: 0, triangles: 0, culledInstances: 0 };
    this._cacheRegistry = new Set();
  }

  _readOptions(opts) {
    warnUnknownKeys(Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== undefined)), KNOWN_OPTIONS, 'WebGPU renderer options');
    const s = this._settings;
    this.opts = { ...this.opts, ...opts };
    for (const k of ['ssao', 'ssgi', 'ssr', 'taa', 'shadows', 'contactShadows']) if (opts[k] !== undefined) s[k] = Boolean(opts[k]);
    if (opts.toneMapping !== undefined && opts.toneMapping in TONE_MODES) {
      this._toneName = opts.toneMapping;
      this._toneMode = TONE_MODES[opts.toneMapping];
    }
    if (typeof opts.preLightingHook === 'function' || opts.preLightingHook === null) this._preLightingHook = opts.preLightingHook;
    if (opts.antialias !== undefined || opts.msaa !== undefined) {
      this._preferredMsaa = opts.antialias === false || opts.msaa === 1 ? 1 : 4;
      s.msaa = this._preferredMsaa;
    }
    // Auto-drop MSAA to 1x whenever TAA is active (prevents wasted 4x MSAA + TAA aliasing/bandwidth cost).
    if (s.taa) s.msaa = 1;
    if (opts.shadowSize > 0) s.shadowSize = Number(opts.shadowSize);
    if (opts.environment != null) s.environment = normalizeEnvironment(opts.environment);
  }

  capabilities() {
    const s = this._settings;
    return {
      backend: 'webgpu', instancing: true, shadows: true, shadowCascades: 2, shadowSize: s.shadowSize,
      msaa: s.msaa, ssao: s.ssao, ssgi: s.ssgi, ssr: true, taa: true, hdri: true,
      computePasses: true, skinning: true, liveFieldMaterials: true, clusteredLighting: true,
      maxLights: MAX_CLUSTER_LIGHTS, externalTextures: true, autoInstancing: true, aovModes: AOV_NAMES,
      spotShadows: true, pointShadows: true, alphaBlend: true, renderTarget: true, viewports: true,
      gpuCulling: true, directSwapchain: true, rteFloat64: true, optionalFeatures: [...this._enabledFeatures],
      isMobileTbdr: this._isMobileTbdr, isTbdr: this._isTbdr, adapterInfo: this.adapter?.info ?? null, hdrCanvas: this._hdrCanvas, wboit: true, preSkinning: false, zBinning: false, visBufferHook: true,
    };
  }

  get frameIndex() { return this._frame; }
  get environment() { return this._settings.environment; }
  get shadowsEnabled() { return Boolean(this._settings.shadows); }
  get aovMode() { return this._settings.aov; }
  get opaqueVersion() { return this._world?.shadowVersion ?? 0; }
  get activeSunCascades() { return this._activeSunCascades; }
  get localShadowCount() { return this._localShadows; }
  getMainSceneBindGroupLayout() { return this._pipes?.layouts.mainScene ?? null; }
  getMainSceneBindGroup() { return this._bg.mainScene ?? null; }
  getFrameBuffer() { return this._frameBuffer ?? null; }
  getMsaaCount() { return this._settings.msaa; }
  requestDepthResolve(enable = true) {
    this._depthRequests = Math.max(0, this._depthRequests + (enable ? 1 : -1));
    if (this._depthRequests > 0 && this._settings.msaa > 1) {
      this._ensureOptionalTargets(false);
      this._pipes?.start?.(['dRes']);
    }
  }
  requestMotionVectors(enable = true) {
    this._motionRequests = Math.max(0, this._motionRequests + (enable ? 1 : -1));
    if (this._motionRequests > 0) this._ensureOptionalTargets(true);
  }
  getResolvedDepthView() { return this._rt.odv ?? (this._settings.msaa === 1 ? this._rt.dv ?? null : null); }
  getPrevViewProj() { return this._prevViewProj ?? this._steadyViewProj; }
  hasValidPrevDepth() { return Boolean(this._hasDepth && (this._rt.odv || (this._settings.msaa === 1 && this._rt.dv))); }
  isSunShadowDirty() { return Boolean(this._sunShadowDirty); }
  invalidateSunShadow() { this._sunShadowInvalid = true; this._staticSunCount = 0; }
  resetTAA() { this._taaReset = true; }
  flushPendingPositions() { this._world?.flushPendingPositions?.(); }

  _computeSimpleFlags(world = this._world) {
    const simpleMat = world ? world.hasSimpleMaterials() : true;
    return (simpleMat ? 1 : 0) | (this._toneMode === 0 ? 2 : 0) | (this._localShadows === 0 ? 4 : 0);
  }
  _syncSimpleFlags() {
    if (!this._pipes) return;
    const next = this._computeSimpleFlags();
    if (this._pipes.simpleFlags !== next) {
      this._pipes.simpleFlags = next;
      this._invalidateBundles();
    }
  }

  setPreLightingHook(fn) {
    this._preLightingHook = typeof fn === 'function' ? fn : null;
    if (this._preLightingHook) this._ensureOptionalTargets(true);
  }

  setToneMapping(mode = 'agx') {
    if (!(mode in TONE_MODES)) return false;
    const prevExt = this._toneName === 'extended';
    this._toneName = mode;
    this._toneMode = TONE_MODES[mode];
    this._syncSimpleFlags();
    if (this.context && this.device && (mode === 'extended' || prevExt)) this._configureCanvas();
    return true;
  }

  _activeVisProviders() {
    if (!this._visProviders.size) return EMPTY_ARR;
    const out = [];
    for (const p of this._visProviders.values()) {
      if (p.isActive ? p.isActive() : p.enabled ? p.enabled() : true) out.push(p);
    }
    return out;
  }

  registerVisBufferProvider(provider) {
    if (!provider?.id) throw new Error('[Gelatin4] registerVisBufferProvider requires { id }');
    this._visProviders.set(provider.id, provider);
    const needHdr = !provider.supportsDirectSwapchain || this._settings.msaa > 1 || this._wantHdr();
    this._ensureOptionalTargets(needHdr);
    return () => this.unregisterVisBufferProvider(provider.id);
  }

  unregisterVisBufferProvider(id) {
    const p = this._visProviders.get(id);
    if (!p) return;
    this._visProviders.delete(id);
    try { (p.dispose ?? p.destroy)?.(); } catch { /* provider gone */ }
  }

  getFrameGraphTargets() {
    const rt = this._rt, msaa1 = this._settings.msaa === 1;
    let normalView = rt.nv ?? null, motionView = rt.mvv ?? null;
    for (const p of this._visProviders.values()) {
      if (!normalView && p.getNormalView) normalView = p.getNormalView() ?? null;
      if (!motionView && p.getMotionView) motionView = p.getMotionView() ?? null;
    }
    const directSwap = Boolean(this._currentSwapView);
    return {
      width: this.width, height: this.height, msaa: this._settings.msaa, swapFormat: this.swapFormat,
      isDirectSwapchain: directSwap, swapView: this._currentSwapView, clearDepthFirst: Boolean(this._visClearDepthFirst),
      colorTexture: rt.h ?? null, colorView: this._currentSwapView ?? rt.hv ?? null,
      opaqueColorTexture: rt.oc ?? null, opaqueColorView: rt.ocv ?? null,
      depthTexture: rt.d ?? null, depthView: rt.dv ?? null,
      resolvedDepthTexture: rt.od ?? (msaa1 ? rt.d ?? null : null),
      resolvedDepthView: rt.odv ?? (msaa1 ? rt.dv ?? null : null),
      motionTexture: rt.mv ?? null, motionView,
      normalTexture: rt.n ?? null, normalView,
      reactiveTexture: rt.rx ?? null, reactiveView: rt.rxv ?? null,
      frameUniformBuffer: this._frameBuffer ?? null,
      mainSceneBindGroupLayout: this._pipes?.layouts.mainScene ?? null,
      mainSceneBindGroup: this._bg.mainScene ?? null,
      prevViewProj: this._prevViewProj ?? this._steadyViewProj, viewProj: this._steadyViewProj,
      hasValidPrevDepth: this.hasValidPrevDepth(),
    };
  }

  _configureCanvas() {
    const d = this.device, alphaMode = this.opts.alphaMode ?? 'opaque';
    if (this._toneName === 'extended') {
      try {
        this.context.configure({ device: d, format: 'rgba16float', toneMapping: { mode: 'extended' }, alphaMode });
        this.swapFormat = 'rgba16float'; this._hdrCanvas = true; return;
      } catch { /* fallback to SDR canvas format when extended HDR is unsupported */ }
    }
    this.swapFormat = navigator.gpu.getPreferredCanvasFormat();
    this._hdrCanvas = false;
    this.context.configure({ device: d, format: this.swapFormat, alphaMode });
  }

  _extOp(name, arg) {
    if (this.disposed) return Promise.resolve(null);
    this._extLoading ??= import('./phase3-ext.mjs').then(({ Phase3Extension }) => {
      if (this.disposed) return null;
      this._ext = this._registerCache(new Phase3Extension({
        getDevice: () => this.device,
        getCaps: () => this.capabilities(),
        getTargets: () => this.getFrameGraphTargets(),
        getScene: () => this._world?.scene ?? null,
        getWorld: () => this._world,
        getEnvironment: () => this._settings.environment,
        setExposure: (ev) => this.setEnvironment({ exposure: ev }),
        requestMotionVectors: (en) => this.requestMotionVectors(en),
        onNeedsFrame: () => this.opts.onNeedsFrame?.(),
      }));
      return this._ext;
    });
    return this._extLoading.then((ext) => ext?.configure(name, arg) ?? null);
  }
  _deferredExt(name, label, arg) {
    if (this.disposed) return Promise.resolve(null);
    const active = Array.isArray(arg)
      ? arg.length > 0
      : (name === 'style' ? Boolean(arg && (typeof arg === 'string' ? arg !== 'pbr' : arg.mode && arg.mode !== 'pbr')) : Boolean(arg));
    if (!active) return this._ext ? this._ext.configure(name, arg) : Promise.resolve(null);
    const preview = Boolean(arg && typeof arg === 'object' && !Array.isArray(arg) && (arg.preview || arg.instantiatePreview));
    if (!preview) {
      warnOnce(`${label} is a preview/standalone module scheduled for live forward/post shader wiring in v1.2+ (no live render pass or GPU allocation is activated in v1.1).`);
      return Promise.resolve(null);
    }
    return this._extOp(name, arg);
  }
  setTAAU(opts) { return this._deferredExt('taau', 'setTAAU()', opts); }
  setXeGTAO(opts) { return this._deferredExt('xegtao', 'setXeGTAO()', opts); }
  setFroxelFog(opts) { return this._deferredExt('froxelFog', 'setFroxelFog()', opts); }
  setDecals(list) { return this._deferredExt('decals', 'setDecals() / scene.addDecal()', list); }
  setAreaLights(list) { return this._deferredExt('areaLights', 'setAreaLights() / scene.addAreaLight()', list); }
  setDoF(opts) { return this._deferredExt('dof', 'setDoF()', opts); }
  setReflectionProbes(list) { return this._deferredExt('reflectionProbes', 'setReflectionProbes()', list); }
  setStyle(style) { return this._deferredExt('style', 'setStyle() / scene.setStyle()', style); }
  setGI(opts) { return this._deferredExt('gi', 'setGI() / scene.addGiVolume()', opts); }
  setPreSkin(opts) { return this._deferredExt('preSkin', 'setPreSkin()', opts); }
  renderPathTraced(camera, opts = {}) { return this._extOp('pathTrace', { camera, opts }); }

  /** Enable, hot-update, or disable the live 3-cascade 256^2 JONSWAP/TMA GPU iFFT ocean simulation. */
  async setOceanIfft(opts) {
    if (this.disposed) return null;
    const turn = ++this._oceanReq;
    if (!opts) {
      if (this._oceanIfft) { this._oceanIfft.destroy(); this._oceanIfft = null; this._bind(); this.opts.onNeedsFrame?.(); }
      return null;
    }
    if (!this.device || this.deviceLost) return null;
    const dev = this.device;
    const cfg = typeof opts === 'object' ? opts : {};
    const mod = this._oceanMod ?? (this._oceanMod = await import('./ocean-ifft.mjs'));
    if (this.disposed || this.deviceLost || this.device !== dev || turn !== this._oceanReq) return null;

    const reqSize = cfg.size ?? cfg.resolution;
    const reqCasc = cfg.cascades;
    const canReuse = this._oceanIfft && !this._oceanIfft.disposed
      && (reqSize == null || (1 << Math.max(5, Math.min(8, Math.round(Math.log2(reqSize))))) === this._oceanIfft.size)
      && (reqCasc == null || Math.max(1, Math.min(3, Math.round(reqCasc))) === this._oceanIfft.cascades);

    if (canReuse) {
      this._oceanIfft.configure(cfg);
    } else {
      this._oceanIfft?.destroy();
      const sim = new mod.OceanIfftSimulation(dev, cfg);
      if (this._shoreMap) sim.setShoreInfo(this._shoreMap);
      this._oceanIfft = sim;
    }
    await loadHdrFrame();
    if (this.disposed || this.deviceLost || this.device !== dev || turn !== this._oceanReq) return null;
    this._ensureOptionalTargets(true);
    this._bind();
    this.opts.onNeedsFrame?.();
    return this._oceanIfft;
  }

  /** Bake a 512x512 rgba16float coastal bathymetry + Euclidean shore SDF texture for iFFT shoaling & surf. */
  async bakeShoreBathymetry(source, opts = {}) {
    if (this.disposed || !this.device || this.deviceLost) return null;
    if (!source) {
      this._shoreMap?.destroy();
      this._shoreMap = null;
      this._oceanIfft?.setShoreInfo(null);
      this._bind();
      this.opts.onNeedsFrame?.();
      return null;
    }
    const dev = this.device;
    const mod = this._oceanMod ?? (this._oceanMod = await import('./ocean-ifft.mjs'));
    if (this.disposed || this.deviceLost || this.device !== dev) return null;
    const baked = mod.uploadShoreBathymetry(dev, source, { waterLevel: this._settings.environment.waterLevel, ...opts });
    this._shoreMap?.destroy();
    this._shoreMap = baked;
    this._oceanIfft?.setShoreInfo(baked);
    this._bind();
    this.opts.onNeedsFrame?.();
    return { texture: baked.texture, view: baked.view, extent: baked.extent, resolution: baked.resolution, center: baked.center };
  }

  /** Expose live iFFT ocean GPU texture views & zero-stall CPU spectrum preview sampler for debug PiP HUDs. */
  getOceanDebugViews() {
    const sim = this._oceanIfft;
    if (!sim || sim.disposed) return null;
    return {
      displacementView: sim.dispView,
      slopeView: sim.slopeView,
      foamView: sim.foamView,
      causticView: sim.causticView,
      shoreView: this._shoreMap?.view ?? this._oceanFallback?.shoreView ?? null,
      size: sim.size,
      cascades: sim.cascades,
      cascadeLengths: [...sim.cascadeLengths],
      sampleSpectrumPreview: (outRgba, res, time, cascade) => sim.sampleSpectrumPreview(outRgba, res, time, cascade),
    };
  }

  /** Register a GPU cache/subsystem in the unified dirty/rebuild/dispose lifecycle registry. */
  _registerCache(entry) { this._cacheRegistry.add(entry); return entry; }
  _invalidateBundles() {
    this._bundles.main = this._bundles.mainDirect = this._bundles.zPre = null;
    this._bundles.shadow[0] = this._bundles.shadow[1] = null;
  }
  _destroyCaches() {
    this._invalidateBundles();
    for (const c of this._cacheRegistry) { try { c?.destroy?.(); } catch { /* gone with device */ } }
    this._cacheRegistry.clear();
    this._skyBaker = this._skyLoading = null;
    this._culler = this._cullerLoading = null;
    this._ribbons = this._ribbonsLoading = null;
    this._ext = this._extLoading = null;
  }

  // --- lazy stub PBR baker (saves ~25 ms & ~42 MB VRAM on scenes without built-in textures!) ---

  _makeStubBaker(device) {
    const self = this;
    const reqSize = Number(this.opts.pbrTexSize) || 512;
    let upgradePromise = null;
    const stub = {
      isStub: true,
      albedoArray: null, normalArray: null, ormArray: null,
      albedoView: this._plain.albedo.view, normalView: this._plain.normal.view, ormView: this._plain.orm.view,
      layerCount: 0, mipCount: 1, size: reqSize, customLayerMap: new Map(),
      bakeTimeMs: 0, totalInitMs: 0, _extCtx: null, _mipCtx: null, _mipUniformBuf: null,
      ensureLayers(refs) {
        if (self.disposed || self.device !== device) return Promise.resolve();
        if (!upgradePromise) {
          upgradePromise = import('./pbr-baker.mjs').then(async ({ bakeProceduralMaterialArrays }) => {
            if (self.disposed || self.device !== device) return;
            const real = await bakeProceduralMaterialArrays(device, self.opts.extraFieldMaterials ?? [], { size: self.opts.pbrTexSize, layers: refs ?? [] });
            if (self.disposed || self.device !== device) { real.destroy(); return; }
            const oldExt = stub._extCtx;
            Object.assign(stub, real, { isStub: false });
            if (oldExt && !stub._extCtx) stub._extCtx = oldExt;
            self._bind();
            self.opts.onNeedsFrame?.();
          });
        }
        return upgradePromise.then(() => (stub.isStub ? undefined : stub.ensureLayers(refs)));
      },
      destroy() {
        for (const r of [stub._extCtx?.wTex, stub._extCtx?.nTex, ...(stub._extCtx?.mipCtx?.dummies ?? [])]) { try { r?.destroy(); } catch { /* gone */ } }
      },
    };
    return stub;
  }

  /** Lightweight inline stub for MaterialTextures — dynamically loads material-textures.mjs ONLY when textures are actually used! */
  _makeStubTextures(device, baker) {
    const self = this;
    let upgrade = null;
    const pending = [];
    const needsReal = (m) => m && (m.look.texture != null || TEXTURE_SLOTS.some((k) => m.look[k] != null));
    const stub = {
      isStub: true, arrays: null, errors: [], ready: Promise.resolve(),
      restart() { stub.errors = []; pending.length = 0; stub.ready = Promise.resolve(); },
      detach() {},
      views() { return { main: baker, ext: null }; },
      dispose() { pending.length = 0; },
      attach(mat, scene, again) {
        if (!needsReal(mat)) return;
        pending.push([mat, scene, again]);
        stub._upgrade();
      },
      place(materials) {
        return { replaced: false, changed: [], baked: materials.some(needsReal) ? stub._upgrade() : null };
      },
      _upgrade() {
        if (upgrade) return upgrade;
        upgrade = import('./material-textures.mjs').then(({ MaterialTextures }) => {
          if (self.disposed || self.device !== device) return;
          const real = new MaterialTextures(device, baker, {
            lazyBase: true,
            onReady: () => { if (self._world) { self._world.texturesDirty = true; self._sync(); } self._invalidateBundles(); self.opts.onNeedsFrame?.(); },
          });
          if (stub.errors.length) real.errors.push(...stub.errors);
          self._textures = real;
          if (self._world) self._world.textures = real;
          const seen = new Set();
          for (const [m, sc, again] of pending) { real.attach(m, sc, again); seen.add(m); }
          if (self._world) {
            for (const m of self._world.bySource.values()) if (!seen.has(m) && needsReal(m)) real.attach(m, self._world.scene, false);
            self._world.texturesDirty = true;
            self._sync();
          }
          self.opts.onNeedsFrame?.();
        });
        stub.ready = upgrade.then(() => (self._textures && self._textures !== stub ? self._textures.ready : undefined));
        return upgrade;
      },
    };
    return stub;
  }

  /** Lazily ensure a scene world exists when callers add objects/passes before setScene(). */
  _ensureWorld() {
    if (!this._world && this._pipes) {
      this._world = this._makeWorld({ objects: [] });
      this._sync();
    }
    return this._world;
  }

  // --- start and device loss ---

  async init(canvas, opts = {}) {
    if (this.initialized) return this._info;
    if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU unavailable');
    this.canvas = canvas;
    this._readOptions(opts);
    this.width = Math.max(1, opts.width ?? canvas.width ?? canvas.clientWidth ?? 1280);
    this.height = Math.max(1, opts.height ?? canvas.height ?? canvas.clientHeight ?? 720);
    for (let left = 3; ; left--) {
      this.deviceLost = false;
      try {
        await this._boot();
        this._stillWanted();
        if (!this.deviceLost) break;
        throw new Error('[Gelatin4] The graphics card was lost while the renderer was starting.');
      } catch (e) {
        if (!this.deviceLost || this.disposed || left === 1) { this._free(); throw e; }
        this.opts.gpu = null;
      }
    }
    // No throwaway empty GpuScene allocated in init()! `setScene()` allocates the real scene once.
    this.initialized = true;
    // Auto-apply optional Wave 2 subsystems only if explicitly requested in constructor/init options.
    for (const [opt, fn] of [
      ['taau', 'setTAAU'], ['xegtao', 'setXeGTAO'], ['froxelFog', 'setFroxelFog'], ['gi', 'setGI'],
      ['decals', 'setDecals'], ['areaLights', 'setAreaLights'], ['dof', 'setDoF'], ['reflectionProbes', 'setReflectionProbes'],
      ['preSkin', 'setPreSkin'], ['oceanIfft', 'setOceanIfft'],
    ]) if (this.opts[opt]) this[fn](this.opts[opt]);
    const optStyle = typeof this.opts.style === 'string' ? this.opts.style : this.opts.style?.mode;
    if (optStyle && optStyle !== 'pbr') this.setStyle(this.opts.style);
    if (this.opts.cameraExposure) this._extOp('cameraExposure', this.opts.cameraExposure);
    if (this.opts.autoExposure) this._deferredExt('autoExposure', 'autoExposure', this.opts.autoExposure);
    this._loadHdri();
    return (this._info = {
      backend: 'webgpu', swapFormat: this.swapFormat, bakeTimeMs: this.pbrBaker.bakeTimeMs, materialLayers: this.pbrBaker.layerCount,
      msaa: this._settings.msaa, ssao: this._settings.ssao, ssgi: this._settings.ssgi, shadowCascades: 2, adapterInfo: this.adapter.info ?? null,
    });
  }

  async _openDevice() {
    const given = this.opts.gpu ? await this.opts.gpu : null;
    if (given?.adapter && given?.device) {
      this.adapter = given.adapter; this.device = given.device; this._ownsDevice = Boolean(given.ownsDevice);
      this._enabledFeatures = R1_FEATURES.filter((f) => this.device.features?.has?.(f));
      return;
    }
    if (given?.adapter) {
      this.adapter = given.adapter;
    } else {
      const windows = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
      this.adapter = (await navigator.gpu.requestAdapter(windows ? undefined : { powerPreference: this.opts.powerPreference ?? 'high-performance' }))
        ?? (windows ? null : await navigator.gpu.requestAdapter());
    }
    if (!this.adapter) throw new Error('No WebGPU adapter');
    const has = this.adapter.limits ?? {}, requiredLimits = {};
    for (const [name, standard, most] of [['maxTextureArrayLayers', 256, 2048], ['maxTextureDimension2D', 8192, 8192], ['maxStorageBufferBindingSize', 134217728, 1073741824], ['maxBufferSize', 268435456, 2147483648]]) {
      if (has[name] > standard && most > standard) requiredLimits[name] = Math.min(most, has[name]);
    }
    // Policy R1 feature detection: request optional accelerators ONLY when adapter supports them & !forceBaseline.
    const requiredFeatures = this.opts.forceBaseline ? [] : R1_FEATURES.filter((f) => this.adapter.features?.has?.(f));
    const desc = {};
    if (Object.keys(requiredLimits).length) desc.requiredLimits = requiredLimits;
    if (requiredFeatures.length) desc.requiredFeatures = requiredFeatures;
    this.device = await this.adapter.requestDevice(desc);
    this._enabledFeatures = requiredFeatures.filter((f) => this.device.features?.has?.(f));
    this._ownsDevice = true;
  }

  _stillWanted() { if (this.disposed) throw new Error('[Gelatin4] The renderer was disposed while it was starting.'); }

  /** Everything that lives on the graphics card and does not depend on the scene. Defers heavy pipelines & PBR baking until needed! */
  async _boot() {
    this._textures?.dispose(); this._textures = this._pipes = null;
    this._oceanIfft?.destroy(); this._oceanIfft = null;
    this._shoreMap?.destroy(); this._shoreMap = null;
    this._oceanFallback?.destroy(); this._oceanFallback = null;
    this._destroyCaches(); this._freeTargets(); this._inFlight = 0; this._fullWarmed = false; this._scatterCullKey = '';
    this._sunShadowDirty = this._sunShadowInvalid = true; this._staticSunCount = 0; this._lastShadowVer = -1;
    await this._openDevice();
    this._stillWanted();
    const d = this.device, s = this._settings;
    const ai = this.adapter?.info, infoStr = ai ? `${ai.vendor ?? ''} ${ai.architecture ?? ''} ${ai.device ?? ''} ${ai.description ?? ''}`.trim() : '';
    const ua = typeof navigator !== 'undefined' ? (navigator.userAgent || '') : '';
    this._isMobileTbdr = /mali|adreno|powervr|immortalis/i.test(infoStr) || /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
    this._isTbdr = this._isMobileTbdr || /\bapple\b/i.test(infoStr) || (!infoStr && /Macintosh|Mac OS X/i.test(ua));
    d.lost.then((info) => {
      if (this.disposed || this.device !== d) return;
      this.deviceLost = true; this.initialized = false; this._lostCount++;
      console.warn('[Gelatin4] WebGPU device lost:', info.reason, info.message);
      this.opts.onDeviceLost?.(info);
      if (this._world || this.initialized === false && this._info) {
        this._recovery ??= this._recover().finally(() => { this._recovery = null; });
      }
    });
    const most = d.limits?.maxTextureDimension2D ?? 8192;
    if (s.shadows && s.shadowSize > most) warnOnce(`shadowSize ${s.shadowSize} is more than this graphics card allows; ${most} is used.`);
    this._shadowSize = s.shadows ? clamp(s.shadowSize, 256, most) : 64;

    this.context = this.canvas.getContext('webgpu');
    if (!this.context) throw new Error('No WebGPU context');
    this._configureCanvas();

    const single = (rgba) => {
      const texture = d.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      return { texture, view: texture.createView({ dimension: '2d-array' }) };
    };
    this._plain = { albedo: single([255, 255, 255, 255]), normal: single([128, 128, 255, 255]), orm: single([255, 255, 255, 255]) };

    // Flip pbrLayers default to [] (lazy bake on demand — skips ~25 ms bake & ~42 MB VRAM unless layers/extraFieldMaterials requested!).
    const wantLayers = Array.isArray(this.opts.pbrLayers) ? this.opts.pbrLayers : [];
    const wantExtras = Array.isArray(this.opts.extraFieldMaterials) ? this.opts.extraFieldMaterials : [];
    const baking = (wantLayers.length > 0 || wantExtras.length > 0)
      ? import('./pbr-baker.mjs').then(({ bakeProceduralMaterialArrays }) => bakeProceduralMaterialArrays(d, wantExtras, { size: this.opts.pbrTexSize, layers: wantLayers }))
      : Promise.resolve(this._makeStubBaker(d));

    this._hdriFallback = makeInlineHdriFallback(d); this._hdri = null;

    const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const DEPTH = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, smooth = { magFilter: 'linear', minFilter: 'linear' };
    const clamped = { ...smooth, addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' };
    this._sRep = d.createSampler({ ...smooth, mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 4 });
    this._sClm = d.createSampler({ ...clamped, mipmapFilter: 'linear' });
    this._sCmp = d.createSampler({ ...clamped, compare: 'less-equal' });
    this._oceanFallback = makeInlineOceanFallback(d, this._sRep);

    this._frameBuffer = this._buffer(FRAME_UNIFORM_BYTES, UNIFORM);
    const cascades = new Uint32Array((2 + MAX_LOCAL_SHADOWS) * 64);
    for (let k = 0; k < 2 + MAX_LOCAL_SHADOWS; k++) cascades[k * 64] = k;
    this._cascadeBuffer = this._buffer(cascades.byteLength, UNIFORM, cascades);
    this._blurBuffer = this._buffer(512, UNIFORM); this._bloomBuffer = this._buffer(5 * 256, UNIFORM);
    this._lightMatrixBuffer = this._buffer(MAX_LOCAL_SHADOWS * 64, UNIFORM);
    this._lightBuffer = this._buffer(MAX_CLUSTER_LIGHTS * 64, STORAGE);
    this._clusterBuffer = this._buffer((CLUSTER_COUNT + 2) * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this._clusterList = this._buffer(CLUSTER_COUNT * CLUSTER_MAX_LIGHTS * 4, GPUBufferUsage.STORAGE);
    this._pickBuffer = this._buffer(256, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    // Defer full-size sunShadow allocation if shadows are disabled; depth16unorm halves shadow VRAM & bandwidth (baseline WebGPU 1.0 legal).
    this._sunShadow = this._texture(s.shadows ? this._shadowSize : 1, s.shadows ? this._shadowSize : 1, 'depth16unorm', DEPTH, 1, 2);
    this._localShadow = this._texture(1, 1, 'depth16unorm', DEPTH);
    this._sunSlices = this._slices(this._sunShadow, 2); this._localShadowSlices = null;
    this._lightsDirty = true; this._localShadows = 0; this._prevViewProj = null;

    const pipes = new Pipelines(d, {
      msaa: s.msaa, swapFormat: this.swapFormat, maxFieldPipelines: this.opts.maxFieldPipelines ?? 64,
      onReady: () => { this._invalidateBundles(); this._sunShadowInvalid = true; this._staticSunCount = 0; this.opts.onNeedsFrame?.(); },
    });
    const prewarm = (this.opts.prewarmPipelines ?? []).filter((k) => pipes.hasKnownName(k));
    const eagerHdr = Boolean(s.ssao || s.ssgi || s.ssr || s.taa || s.contactShadows || s.aov !== 0 || (this.opts.environment != null && s.environment.bloomStrength > 0.001));
    const [baker] = await Promise.all([
      baking,
      eagerHdr ? loadHdrFrame() : null,
      eagerHdr ? pipes._ensureDescribed('comp') : null,
      prewarm.length ? pipes.ensure([...new Set(prewarm)]) : Promise.resolve(),
    ]);
    this.pbrBaker = baker;
    this._stillWanted();
    this._pipes = pipes;
    this._textures = this._makeStubTextures(d, baker);
    this.resize(this.width, this.height);
  }

  _makeWorld(scene) {
    return new GpuScene(scene, {
      device: this.device, layouts: this._pipes.layouts, baker: this.pbrBaker, textures: this._textures,
      fieldPipes: (graph, mode, label) => this._pipes.field(graph, mode, label, () => this._world?.regroup()),
      startPipes: (names) => {
        const useDirect = this._preferDirect || (!this._rt.h && !this._wantHdr());
        const mapped = useDirect ? names.map((k) => (DIRECT_PIPE_RE.test(k) || DIRECT_SCATTER_RE.test(k) ? `${k}Direct` : k)) : names;
        const t = this._pipes.traits >= 0 ? (this._pipes.traits |= (this._world?.traits ?? 0)) : -1;
        if (t >= 0) {
          const trim = [], rest = [];
          for (const k of mapped) {
            if (this._pipes.isTrimmable(k)) trim.push(k);
            else rest.push(k);
          }
          return Promise.all([trim.length ? this._pipes.ensureTrimmed(trim, t) : null, rest.length ? this._pipes.start(rest) : null]).then(() => undefined);
        }
        return this._pipes.start(mapped);
      },
      onLinesNeeded: () => this._ensureRibbons(),
      useWboit: Boolean(this.opts.wboit),
    });
  }

  _sleepBackoff(ms) {
    if (!(ms > 0)) return Promise.resolve();
    return new Promise((resolve) => {
      const done = () => { this._backoffTimer = null; resolve(); };
      this._backoffTimer = { cancel: () => { clearTimeout(id); done(); } };
      const id = setTimeout(done, ms);
    });
  }

  /** Exponential-backoff TDR / device-loss recovery delegated to lazy renderer-ops.mjs. */
  async _recover() {
    const { runRecover } = await import('./renderer-ops.mjs');
    return runRecover({
      backoffMs: this.opts.recoveryBackoffMs,
      isLost: () => this.deviceLost, isDisposed: () => this.disposed,
      sleep: (ms) => this._sleepBackoff(ms),
      free: () => this._free(),
      markLost: () => { this.deviceLost = true; },
      onPermanentLoss: (err) => this.opts.onDeviceLostPermanent?.(err),
      restoreOnce: async () => {
        this.opts.gpu = null; this.deviceLost = false;
        const savedScene = this._pendingScene ?? this._world?.scene ?? { objects: [] };
        this._pendingScene = null;
        await this._boot();
        this._world = this._makeWorld(savedScene);
        this._world.traits |= this._computeSceneTraits(this._world);
        this._pipes.traits = this._world.traits;
        this._pipes.simpleFlags = this._computeSimpleFlags(this._world);
        const loading = this._sync(), hdri = this._loadHdri();
        for (const kind of KINDS) for (const { desc } of [...this._passes[kind].values()]) this._addPass(kind, desc);
        await Promise.all([loading, hdri, this._loaded()]);
        if (this.deviceLost || this.disposed) return;
        this.initialized = true;
        if (this._pendingScene) { const late = this._pendingScene; this._pendingScene = null; await this.setScene(late); }
        this.opts.onDeviceRestored?.({ device: this.device, lostCount: this._lostCount, invalidateTextures: true });
        if (this._camera) this.render(this._camera, this._time, { force: true });
      },
    });
  }

  // --- settings ---

  setEnvironment(env = {}) { this._applyEnvironment(normalizeEnvironment(env, this._settings.environment)); }

  _applyEnvironment(env) {
    const before = this._settings.environment.hdri;
    this._settings.environment = env;
    if (env.hdri !== before) { this._hdriOptions = {}; this._loadHdri(); }
    this._skyBaker?.invalidate();
    this._ensureOptionalTargets();
    this._writePost();
  }

  setHDRI(source, opts = {}) {
    const { intensity, rotation, background, ...bake } = opts;
    this._settings.environment = normalizeEnvironment({ hdri: source ?? null, hdriIntensity: intensity, hdriRotation: rotation, hdriBackground: background }, this._settings.environment);
    this._hdriOptions = bake;
    return this._loadHdri();
  }

  _activeTrimPipes(forceHdr = false) {
    const lists = this._world?.lists;
    if (!lists || !this._pipes) return [];
    const direct = !forceHdr && this._canUseDirectPath(lists, this._working('render'), {}, null);
    const out = [direct ? 'skyDirect' : 'sky'];
    for (const it of lists.main) {
      const pn = direct && /^p(O|C|D)(CW)?$/.test(it.pipe) ? `${it.pipe}Direct` : it.pipe;
      if (this._pipes.isTrimmable(pn)) out.push(pn);
    }
    for (const sc of this._world.scatter) {
      const pn = direct && DIRECT_SCATTER_RE.test(sc.pipe) ? `${sc.pipe}Direct` : sc.pipe;
      if (this._pipes.isTrimmable(pn)) out.push(pn);
    }
    return [...new Set(out)];
  }

  _loadHdri() {
    const source = this._settings.environment.hdri, turn = ++this._hdriLoad, device = this.device;
    const use = async (made) => {
      if (this.disposed || turn !== this._hdriLoad || device !== this.device) { made?.destroy(); return null; }
      this._hdri?.destroy(); this._hdri = made; this._taaReset = true; this._bind();
      if (made?.isActive && this._world && this._pipes) {
        this._world.traits |= traitBits({ HDRI: true });
        if (this._pipes.traits !== this._world.traits) {
          this._pipes.traits = this._world.traits;
          this._invalidateBundles();
        }
        const active = this._activeTrimPipes();
        if (active.length) await this._pipes.ensureTrimmed(active, this._world.traits);
      }
      return made;
    };
    if (!this._textures || !source) { if (this._hdri) use(null); return (this._hdriReady = Promise.resolve(null)); }
    return (this._hdriReady = import('./hdri.mjs').then(({ createHdriEnvironment }) => createHdriEnvironment(device, source, { keepBg: true, ...this._hdriOptions })).then(use, (e) => {
      console.error('[Gelatin4] HDRI load failed:', e);
      this._textures?.errors.push({ materialId: '', slot: 'hdri', url: typeof source === 'string' ? source : null, error: `HDRI load failed: ${e.message}` });
      return null;
    }));
  }
  whenHdriReady() { return this._hdriReady; }

  _rebuildForMsaa(nextMsaa) {
    if (this._settings.msaa === nextMsaa) return;
    this._settings.msaa = nextMsaa;
    if (!this.device || this.deviceLost || this.disposed) return;
    const keepLayouts = this._pipes?.layouts ?? null;
    this._destroyCaches();
    this._pipes = new Pipelines(this.device, {
      msaa: nextMsaa, swapFormat: this.swapFormat, layouts: keepLayouts, maxFieldPipelines: this.opts.maxFieldPipelines ?? 64,
      onReady: () => { this._invalidateBundles(); this._sunShadowInvalid = true; this._staticSunCount = 0; this.opts.onNeedsFrame?.(); },
    });
    if (this._world) {
      this._world.layouts = this._pipes.layouts;
      this._pipes.traits = this._world.traits;
      this._pipes.simpleFlags = this._computeSimpleFlags(this._world);
      this._world.regroup();
    }
    for (const kind of KINDS) for (const { desc } of [...this._passes[kind].values()]) this._addPass(kind, desc);
    const w = this.width, h = this.height;
    this._freeTargets();
    this.width = this.height = 0;
    this.resize(w, h);
  }

  async _setPost(name, on) {
    const enabled = Boolean(on);
    this._settings[name] = enabled;
    // Auto-drop MSAA to 1x when TAA activates (prevents redundant 4x MSAA + TAA cost).
    if (name === 'taa' && enabled && this._settings.msaa > 1) this._rebuildForMsaa(1);
    if (!enabled || !this._pipes) return;
    await loadHdrFrame();
    if (this.disposed || this.deviceLost || !this._pipes) return;
    this._ensureOptionalTargets(true); this._bind();
    const need = name === 'taa' ? ['taa', 'taaComp', 'comp'] : name === 'ssr' ? ['ssr', 'ssrBlr', 'comp'] : [name, 'comp'];
    if (this._settings.msaa > 1) need.push('dRes');
    // When switching from direct-to-swapchain into HDR, ensure all active HDR scene pipelines (pO/sky/scatter) compile BEFORE resolving!
    const trimNeed = this._world ? this._activeTrimPipes() : [];
    const extraNeed = [];
    if (this._world?.lists) {
      for (const it of this._world.lists.main) if (!trimNeed.includes(it.pipe)) extraNeed.push(it.pipe);
      for (const sc of this._world.scatter) if (sc.pipe) trimNeed.push(sc.pipe);
    }
    await Promise.all([
      this._pipes.ensure([...new Set([...need, ...extraNeed])]),
      trimNeed.length ? this._pipes.ensureTrimmed([...new Set(trimNeed)], this._world.traits) : null,
    ]);
    this._taaReset = true;
    this._invalidateBundles();
  }
  _has(name) { return this._settings[name] && this._settings.aov === 0 && this._pipes.use(name) !== null; }
  setTAA(enabled) { return this._setPost('taa', enabled); }
  setSSR(enabled, strength) {
    if (strength !== undefined) this.setEnvironment({ ssrStrength: strength });
    return this._setPost('ssr', enabled);
  }

  setLights(lights) {
    super.setLights(lights);
    if (this.lightCount > MAX_UNIFORM_LIGHTS) this._pipes?.start(['cl', 'zPreO', 'zPreOCW', 'zPreD']);
  }

  setAOVMode(mode) {
    const name = aovName(mode);
    if (name) {
      this._settings.aov = AOV_MODES[name];
      if (this._settings.aov !== 0) this._ensureOptionalTargets();
    }
    return Boolean(name);
  }

  // --- lazy GPU helper chunks (sky cubemap, instance culler, ribbon lines) ---

  _ensureSkyBaker() {
    if (this._skyBaker || this._skyLoading || this.disposed || this.deviceLost || !this.device) return;
    const d = this.device;
    this._skyLoading = import('./sky-baker.mjs').then(({ DynamicSkyBaker }) => {
      if (this.disposed || this.device !== d) return;
      this._skyBaker = this._registerCache(new DynamicSkyBaker(d, this._frameBuffer));
      this._bind();
      this.opts.onNeedsFrame?.();
    }).catch((e) => { console.warn('[Gelatin4] Dynamic sky baker unavailable:', e?.message ?? e); });
  }

  _ensureCuller() {
    if (this._culler || this._cullerLoading || this.disposed || this.deviceLost || !this.device || !this._pipes) return;
    const d = this.device;
    this._cullerLoading = import('./cull-instances.mjs').then(({ InstanceCuller }) => {
      if (this.disposed || this.device !== d || !this._pipes) return;
      this._culler = this._registerCache(new InstanceCuller(d, this._pipes.layouts.mainScene, this._pipes.layouts.sc, this._settings.msaa, this.swapFormat, () => {
        this._invalidateBundles();
        this.opts.onNeedsFrame?.();
      }));
      if (this._world) this._world.cullDirty = true;
      this.opts.onNeedsFrame?.();
    }).catch((e) => { console.warn('[Gelatin4] Instance culler unavailable:', e?.message ?? e); });
  }

  _ensureRibbons() {
    if (this._ribbons || this.disposed || this.deviceLost || !this.device || !this._pipes) return Promise.resolve();
    if (this._ribbonsLoading) return this._ribbonsLoading;
    const d = this.device;
    this._ribbonsLoading = import('./ribbon-lines.mjs').then(({ RibbonLineDrawer }) => {
      if (this.disposed || this.device !== d || !this._pipes) return;
      this._ribbons = this._registerCache(new RibbonLineDrawer(d, this._pipes.layouts.mainScene, this._settings.msaa, this.swapFormat));
      this._invalidateBundles();
      this.opts.onNeedsFrame?.();
    }).catch((e) => { console.warn('[Gelatin4] Ribbon line drawer unavailable:', e?.message ?? e); });
    return this._ribbonsLoading;
  }

  // --- the scene ---

  _computeSceneTraits(w) {
    const s = this._settings, e = s.environment, studio = e.preset === 'studio';
    const hdri = Boolean(this._hdri?.isActive || e.hdri);
    const shadow = s.shadows ? e.shadowStrength : 0;
    return (w?.traits ?? 0) | traitBits({
      STUDIO: studio, SKY: !studio, BOXES: studio && e.softboxes.some((b) => b.intensity > 0), HDRI: hdri,
      CLOUDS: e.cloudCoverage > 0, FOG: e.fogDensity > 0, SHADOW: shadow > 0,
      LAMPS: s.lights.length > 0, MANY_LAMPS: s.lights.length > MAX_UNIFORM_LIGHTS,
      LAMP_SHADOWS: this._localShadows > 0 || s.lights.some((l) => l?.castShadow), VIEWS: s.aov !== 0,
    });
  }

  _hasHdrRenderPass() {
    for (const p of this._passes.render.values()) if (!p.broken && !p.supportsDirect) return true;
    return false;
  }

  _wantHdr() {
    const s = this._settings, e = s.environment;
    const visNeedsHdr = this._visProviders.size > 0 && (s.msaa > 1 || this._activeVisProviders().some((p) => !p.supportsDirectSwapchain));
    return Boolean(
      s.ssao || s.ssgi || s.ssr || s.taa || s.contactShadows || e.bloomStrength > 0.001
      || s.aov !== 0 || this._hasHdrRenderPass() || visNeedsHdr
      || this._preLightingHook || this._motionRequests > 0 || this._ext?.needsHdr || this._oceanIfft
    );
  }

  _canUseDirectPath(lists, custom, opts, viewport) {
    const s = this._settings, e = s.environment;
    if (s.aov !== 0 || s.ssao || s.ssgi || s.ssr || s.taa || s.contactShadows || this._motionRequests > 0) return false;
    if (this._preLightingHook || this._ext?.needsHdr || this._oceanIfft) return false;
    const activeVis = this._activeVisProviders();
    if (activeVis.length > 0 && (s.msaa > 1 || activeVis.some((p) => !p.supportsDirectSwapchain))) return false;
    if (e.bloomStrength > 0.001) return false;
    if (custom.some((c) => c.stage !== 'postOpaque' || !c.supportsDirect) || opts.targetTexture !== undefined || viewport || opts.clear === false) return false;
    if (!lists || lists.water.length || lists.glass.length || lists.blend.length || lists.wboit?.length) return false;
    for (const sc of this._world.scatter) {
      if (sc.uniformGroup || !DIRECT_SCATTER_RE.test(sc.pipe)) return false;
    }
    for (const it of lists.main) {
      if (it.sk || it.uniforms || it.back) return false;
      if (!DIRECT_PIPE_RE.test(it.pipe)) return false;
    }
    return true;
  }

  /** Show `input`. Computes traits BEFORE compiling `pO`/`sky` so frame 0 compiles each ONCE! */
  setScene(input) {
    if (this.disposed) throw new Error('setScene after dispose');
    if (!this.initialized && !this._world && !this.deviceLost) throw new Error('setScene before init');
    const scene = asScene(input), env = normalizeEnvironment(scene.environment ?? this.opts.environment);
    if (!this.initialized) {
      this._pendingScene = scene;
      this._applyEnvironment(env); this.setLights(scene.lights);
      return Promise.resolve(this._recovery);
    }
    this._world?.dispose(); this._textures.restart(); this._invalidateBundles();
    this._rteOrigin.fill(0);
    try { this._world = this._makeWorld(scene); } catch (e) { this._world = this._makeWorld({ objects: [] }); this._sync(); throw e; }
    this._applyEnvironment(env); this.setLights(scene.lights);
    // Pass scene traits & simplicity flags BEFORE compiling pO/sky/shO so frame 0 compiles each ONCE!
    this._world.traits = this._computeSceneTraits(this._world);
    this._pipes.traits = this._world.traits;
    this._pipes.simpleFlags = this._computeSimpleFlags(this._world);
    this._scatterCullKey = '';
    this._taaReset = true; this._hasDepth = false; this._fullWarmed = false; this._sunShadowDirty = this._sunShadowInvalid = true; this._staticSunCount = 0; this._lastShadowVer = -1;
    if (this._clipGrids) for (const g of this._clipGrids) g.invalidateAll();
    const sm = typeof scene.style === 'string' ? scene.style : scene.style?.mode;
    if (sm && sm !== 'pbr') this.setStyle(scene.style);
    if (scene.giVolumes?.length) this.setGI({ volumes: scene.giVolumes });
    if (scene.decals?.length) this.setDecals(scene.decals);
    if (scene.areaLights?.length) this.setAreaLights(scene.areaLights);
    // Avoid compiling unused HDR pO during frame-0 direct-to-swapchain boot (P-16a cold compile speed + P-12 direct scatter!).
    const wantDirectBoot = !this._wantHdr() && !this._working('render').length
      && this._world.scatter.every((sc) => !sc.material.look.fieldGraph?.wgsl)
      && [...this._world.records].every((r) => !r.visible || (!r.mesh.deforms && !r.material.look.fieldGraph?.wgsl && (r.layer ?? r.material.look.layer) === 'opaque'));
    this._preferDirect = wantDirectBoot;
    let syncWait;
    try { syncWait = this._sync(); } finally { this._preferDirect = false; }
    // Kick off only the exact pipelines needed for frame 0 (single-pass trimmed compile; defer unused bloom/SSAO/shadow!).
    const s = this._settings, e = s.environment, lists = this._world.lists;
    const direct = this._canUseDirectPath(lists, this._working('render'), {}, null);
    const trimNeed = [direct ? 'skyDirect' : 'sky'];
    const plainNeed = [];
    if (direct) {
      for (const it of lists.main) {
        if (/^p(O|C|D)(CW)?$/.test(it.pipe)) trimNeed.push(`${it.pipe}Direct`);
        else if (DIRECT_PIPE_RE.test(it.pipe)) plainNeed.push(`${it.pipe}Direct`);
      }
      for (const sc of this._world.scatter) {
        if (DIRECT_SCATTER_RE.test(sc.pipe)) { trimNeed.push(`${sc.pipe}Direct`); plainNeed.push('cull'); }
      }
    } else {
      plainNeed.push('comp');
      if (s.msaa > 1 && (s.ssao || s.ssgi || s.ssr || s.taa || lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) > 0)) plainNeed.push('dRes');
      if (lists.wboit?.length > 0) plainNeed.push('wboitRes');
      if (s.contactShadows) plainNeed.push('ssContact');
      if (s.ssao || s.ssgi) plainNeed.push('sGen', 'sBlr');
      if (s.ssr) plainNeed.push('ssr', 'ssrBlr');
      if (s.taa) plainNeed.push('taa', 'taaComp');
      if (e.bloomStrength > 0.001) plainNeed.push('bCsDn', 'bCsUp');
      if (s.lights.length > MAX_UNIFORM_LIGHTS || (s.msaa <= 1 && lists.main.length >= 24 && this._world.triangles >= 40000)) {
        for (const it of lists.main) {
          if (it.pipe === 'pO') plainNeed.push('zPreO');
          else if (it.pipe === 'pOCW') plainNeed.push('zPreOCW');
          else if (it.pipe === 'pD' || it.pipe === 'pDCW') plainNeed.push('zPreD');
        }
      }
    }
    const bootWaits = [syncWait, this._pipes.ensureTrimmed([...new Set(trimNeed)], this._world.traits)];
    if (!direct) {
      bootWaits.push(loadHdrFrame().then(() => {
        if (!this.disposed && !this.deviceLost && this._pipes) { this._ensureOptionalTargets(true); this._bind(); }
      }));
    }
    this._ensureOptionalTargets(!direct);
    if (plainNeed.length) bootWaits.push(this._pipes.start([...new Set(plainNeed)]));
    return Promise.all(bootWaits).then(() => undefined);
  }

  _sync() {
    const w = this._world;
    if (!w) return Promise.resolve();
    const rebind = w.sync();
    if (rebind) this._bind();
    if (w.bundlesDirty) { this._invalidateBundles(); w.bundlesDirty = false; }
    if (!w.waits.size) return Promise.resolve();
    const all = Promise.all(w.waits).then(() => undefined);
    w.waits.clear();
    all.catch((e) => { if (!this.disposed && !this.deviceLost) console.error('[Gelatin4] A part of the scene could not be prepared:', e); });
    return all;
  }

  whenTexturesReady() { return this._recovery ? this._recovery.then(() => this.whenTexturesReady()) : this._loaded(); }
  async _loaded() {
    if (!this._world || !this._pipes || this.deviceLost) return;
    // Converge lazy stub upgrade -> image decode -> baker module load -> external array upload -> material layer indices -> G4_PICTURES pipeline compile.
    for (let pass = 0; pass < 4; pass++) {
      const t0 = this._textures;
      await this._sync();
      if (this.disposed || this.deviceLost) return;
      await t0.ready;
      if (this.disposed || this.deviceLost) return;
      if (this._textures !== t0 || this._world.texturesDirty || this._world.waits.size) continue;
      break;
    }
    if (this.disposed || this.deviceLost || !this._world || !this._pipes) return;
    await this._hdrReady;
    if (this.disposed || this.deviceLost || !this._world || !this._pipes) return;
    this._world.traits |= this._computeSceneTraits(this._world);
    if (this._pipes.traits !== this._world.traits) {
      this._pipes.traits = this._world.traits;
      this._invalidateBundles();
      const active = this._activeTrimPipes();
      if (active.length) await this._pipes.ensureTrimmed(active, this._world.traits);
    }
    if (this._wantHdr()) {
      const hdrTrim = this._activeTrimPipes(true);
      if (hdrTrim.length) await this._pipes.ensureTrimmed(hdrTrim, this._world.traits);
    }
    await this._pipes.idle();
    if (!this.disposed && !this.deviceLost) this._sync();
  }
  getLoadErrors() {
    if (this.initialized) this._sync();
    return this._textures ? [...this._textures.errors] : [];
  }

  // Override SceneEdits helpers so calling addObject/etc. right after init() before setScene() lazily initializes empty world.
  addObject(object) { this._ensureWorld(); const ok = super.addObject(object); if (ok) this._syncSimpleFlags(); return ok; }
  updateMaterial(ref, patch) { const ok = super.updateMaterial(ref, patch); if (ok) this._syncSimpleFlags(); return ok; }

  registerShadowBounds(id, getBounds) { this._shadowBounds.set(id, getBounds); this._sunShadowInvalid = true; this._staticSunCount = 0; }
  unregisterShadowBounds(id) { this._shadowBounds.delete(id); this._sunShadowInvalid = true; this._staticSunCount = 0; }

  // --- targets and bind groups (deferred allocation for optional post-FX!) ---

  _buffer(size, usage, data) {
    const b = this.device.createBuffer({ size: Math.max(4, Math.ceil(size / 4) * 4), usage });
    if (data) this.device.queue.writeBuffer(b, 0, data);
    return b;
  }
  _texture(w, h, format, usage, sampleCount = 1, layers = 1) { return this.device.createTexture({ size: [w, h, layers], format, sampleCount, usage }); }
  _group(layout, resources) { return this.device.createBindGroup({ layout, entries: resources.map((resource, binding) => ({ binding, resource })) }); }
  _slices(texture, n) { return Array.from({ length: n }, (_, k) => texture.createView({ dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 })); }

  _target(name, w, h, format, usage, samples = 1) {
    const t = this._texture(w, h, format, usage, samples);
    this._rt[name] = t; this._rt[`${name}v`] = t.createView();
  }

  /** Lazily allocate only the render targets enabled by active settings/passes (saves VRAM on direct/minimal scenes). */
  _ensureOptionalTargets(needHdr = false, needSeeThrough = false, needTransDepth = false) {
    if (!this._pipes || this.deviceLost || this.disposed || !this._halves) return false;
    const rt = this._rt, s = this._settings, w = this.width, h = this.height, msaa = s.msaa;
    const DRAW = GPUTextureUsage.RENDER_ATTACHMENT, READ = GPUTextureUsage.TEXTURE_BINDING, SRC = GPUTextureUsage.COPY_SRC, DST = GPUTextureUsage.COPY_DST;
    const wantHdr = needHdr || needSeeThrough || (this._world != null ? this._wantHdr() : Boolean(
      s.ssao || s.ssgi || s.ssr || s.taa || s.contactShadows || s.aov !== 0
      || (this.opts.environment != null && s.environment.bloomStrength > 0.001)
      || this._hasHdrRenderPass() || this._preLightingHook || this._motionRequests > 0 || this._ext?.needsHdr || this._oceanIfft
      || (this._visProviders.size > 0 && (msaa > 1 || this._activeVisProviders().some((p) => !p.supportsDirectSwapchain)))
    ));
    let added = false;

    if (!rt.d) { this._target('d', w, h, 'depth32float', DRAW | READ | (msaa === 1 ? SRC : 0), msaa); added = true; }
    if (wantHdr) {
      const hadH = Boolean(rt.h);
      if (hdrFrameMod) {
        const needWboit = Boolean(this._world?.lists?.wboit?.length);
        added ||= hdrFrameMod.ensureHdrTargets({
          rt, settings: s, width: w, height: h, halves: this._halves,
          needWboit, needMotion: this._motionRequests > 0, needContact: Boolean(s.contactShadows), needTransDepth,
          target: (nm, tw, th, fmt, u, sm) => this._target(nm, tw, th, fmt, u, sm),
        });
        if (!hadH && rt.h) {
          const trimNeed = this._world?.lists ? this._activeTrimPipes(true) : [];
          const postNeed = msaa > 1 ? ['comp', 'dRes'] : ['comp'];
          this._hdrReady = Promise.all([
            this._pipes.start(postNeed),
            trimNeed.length ? this._pipes.ensureTrimmed(trimNeed, this._world.traits) : null,
          ]).then(() => undefined);
        }
      } else {
        const trimNeed = this._world?.lists ? this._activeTrimPipes(true) : [];
        const postNeed = msaa > 1 ? ['comp', 'dRes'] : ['comp'];
        this._hdrReady = Promise.all([
          loadHdrFrame().then(() => { if (!this.disposed && !this.deviceLost) { this._ensureOptionalTargets(true, needSeeThrough, needTransDepth); this._writePost(); this._bind(); this.opts.onNeedsFrame?.(); } }),
          this._pipes.start(postNeed),
          trimNeed.length ? this._pipes.ensureTrimmed(trimNeed, this._world.traits) : null,
        ]).then(() => undefined);
      }
    } else if (msaa > 1 && !rt.sm) {
      this._target('sm', w, h, this.swapFormat, DRAW, msaa);
      added = true;
    }
    if (this._depthRequests > 0 && msaa > 1 && !rt.od) {
      this._target('od', w, h, 'depth32float', DRAW | READ | SRC | DST);
      if (!this._pipes.described.dRes) this._pipes.start(['dRes']);
      added = true;
    }
    if (added) { this._writePost(); this._bind(); }
    return added;
  }

  resize(width, height) {
    const most = this.device?.limits?.maxTextureDimension2D ?? 8192, [w, h] = [width, height].map((v) => clamp(Math.floor(v) || 1, 1, most));
    if (Math.max(width, height) > most) warnOnce(`A picture of ${width} x ${height} pixels is more than this graphics card can draw; ${w} x ${h} is used.`);
    if (w === this.width && h === this.height && this._rt.d) return;
    this.width = w; this.height = h;
    if (this.canvas) { if (this.canvas.width !== w) this.canvas.width = w; if (this.canvas.height !== h) this.canvas.height = h; }
    if (!this._pipes || this.deviceLost || this.disposed) return;
    this._freeTargets();
    this._invalidateBundles();
    this._halves = [1, 2, 3].map((k) => [Math.max(1, w >> k), Math.max(1, h >> k)]);
    this._taaReset = true; this._hasDepth = false; this._sunShadowInvalid = true; this._staticSunCount = 0;
    this._ensureOptionalTargets();
    this._writePost(); this._bind();
  }

  _freeTargets() {
    destroyAll(Object.values(this._rt)); this._rt = {};
    this._rttDepth?.destroy(); this._rttDepth = this._rttDepthView = null;
  }

  _writePost() {
    if (!hdrFrameMod || !this._halves || !this.device || this.deviceLost) return;
    hdrFrameMod.writePostUniforms({
      device: this.device, width: this.width, height: this.height, halves: this._halves,
      bloomThreshold: this._settings.environment.bloomThreshold, bloomTmp: this._bloomTmp, blurTmp: this._blurTmp,
      bloomBuffer: this._bloomBuffer, blurBuffer: this._blurBuffer,
    });
  }

  /** Make every bind group again. Needed after a buffer or texture they hold was replaced. */
  _bind() {
    const rt = this._rt, w = this._world;
    if (!this._pipes || !w?.instances.buffer || w.device !== this.device) return;
    const l = this._pipes.layouts, g = (layout, ...resources) => this._group(l[layout], resources), part = (buffer, slot, size) => ({ buffer, offset: slot * 256, size });
    const frame = { buffer: this._frameBuffer }, materials = { buffer: w.materials.buffer }, ext = { buffer: w.materialExt.buffer };
    const { main, ext: apart } = this._textures.views(), plain = this._plain;
    const xA = apart?.albedoView ?? plain.albedo.view, xN = apart?.normalView ?? plain.normal.view, xO = apart?.ormView ?? plain.orm.view;
    const lights = [this._lightBuffer, this._clusterBuffer, this._clusterList].map((buffer) => ({ buffer }));
    const matrices = { buffer: this._lightMatrixBuffer }, rep = this._sRep, clm = this._sClm;
    // Reuse hdriEnvTex/hdriIrrTex slots for dynamic baked sky/clouds cubemap + L2 SH when no user HDRI is active (0 extra bindings!).
    const envSrc = this._hdri ?? this._skyBaker ?? this._hdriFallback;
    const sun = this._sunShadow.createView({ dimension: '2d-array' }), local = this._localShadow.createView({ dimension: '2d-array' });
    const bg = {
      frameOnly: g('frameOnly', frame),
      sky: g('sky', frame, envSrc.bgView ?? envSrc.envView, envSrc.sampler),
      shadow: Array.from({ length: 2 + MAX_LOCAL_SHADOWS }, (_, k) => g('sh', frame, materials, main.albedoView, rep, part(this._cascadeBuffer, k, 16), matrices, xA, ext)),
      mainScene: g('mainScene', frame, materials, main.albedoView, main.normalView, main.ormView, rep, sun, this._sCmp, ...lights, envSrc.envView, envSrc.irrView, envSrc.sampler, xA, xN, xO, ext, matrices, local),
      cl: g('cl', frame, ...lights),
      mi: g('mi', { buffer: w.instances.buffer }),
      pk: g('pk', frame, materials, main.albedoView, rep, xA, ext),
      dRes: this._settings.msaa > 1 && rt.dv ? g('dr', rt.dv) : null,
    };
    if (rt.h && rt.oc && rt.od && hdrFrameMod) {
      const oceanSrc = this._oceanIfft ?? this._oceanFallback;
      const shoreView = this._shoreMap?.view ?? this._oceanFallback?.shoreView ?? null;
      hdrFrameMod.bindHdrGroups({
        rt, g, part, frame, materials, ext, main, xA, xO, lights, matrices, rep, clm, envSrc, sun, local,
        sCmp: this._sCmp, bloomBuffer: this._bloomBuffer, blurBuffer: this._blurBuffer, bg, msaa: this._settings.msaa,
        oceanSrc, shoreView,
      });
    }
    this._bg = bg;
    this._invalidateBundles();
  }

  // --- custom passes ---

  _addPass(kind, idOrDesc, opts) {
    const name = `add${kind[0].toUpperCase()}${kind.slice(1)}Pass`;
    if (!this.initialized && !this._world && !this.deviceLost) throw new Error(`[Gelatin4] ${name} before init`);
    if (this.initialized) this._ensureWorld();
    const desc = typeof idOrDesc === 'string' ? { ...opts, id: idOrDesc } : idOrDesc, d = this.device, l = this._pipes?.layouts;
    if (!desc?.id || (kind !== 'pick' && !desc.wgsl)) throw new Error(`[Gelatin4] ${name} requires {id${kind === 'pick' ? '' : ', wgsl'}}`);
    this._dropPass(kind, desc.id);
    if (!l || this.deviceLost) {
      const waiting = { id: desc.id, kind, desc, broken: true, resources: {} };
      this._passes[kind].set(desc.id, waiting);
      return waiting;
    }
    const stage = desc.stage === 'transparent' ? 'transparent' : 'postOpaque';
    const supportsDirect = kind === 'render' && stage === 'postOpaque' && Boolean(desc.directFragmentEntry || desc.directWgsl);
    if (kind === 'render' && !supportsDirect) this._ensureOptionalTargets(true);
    const all = Boolean(desc.includeMainSceneBindGroup), frame = !all && (kind === 'pick' ? desc.includeFrameBindGroup !== false : Boolean(desc.includeFrameBindGroup));
    const first = kind === 'shadow' ? l.sh : kind === 'compute' ? null : all ? l.mainScene : frame ? l.frameOnly : null;
    let pipeline = desc.pipeline ?? null, directPipeline = null, directDescribed = null, own = null, module = null, problem = null, described = null;
    if (desc.wgsl && !pipeline) {
      d.pushErrorScope?.('validation');
      module = d.createShaderModule({ code: desc.wgsl });
      own = Array.isArray(desc.bindGroupLayoutEntries) ? d.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries }) : null;
      const groups = [first, own].filter(Boolean), layout = groups.length ? d.createPipelineLayout({ bindGroupLayouts: groups }) : 'auto';
      if (kind === 'compute') pipeline = d.createComputePipeline({ layout, compute: { module, entryPoint: desc.entryPoint ?? 'main' } });
      else {
        const blend = typeof desc.blend === 'string' ? BLEND[desc.blend] : desc.blend ?? undefined;
        const depth = kind === 'shadow' ? { depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 }
          : { depthWriteEnabled: kind === 'pick' || Boolean(desc.depthWrite), depthCompare: (kind === 'render' && desc.depthCompare) || 'greater-equal' };
        const entry = { render: ['vs_main', 'fs_main'], shadow: ['vs_shadow', null], pick: ['vs_pick', 'fs_pick'] }[kind], fragment = desc.fragmentEntry ?? entry[1];
        described = {
          layout, vertex: { module, entryPoint: desc.vertexEntry ?? entry[0], buffers: desc.vertexBuffers ?? [] },
          ...(fragment ? { fragment: { module, entryPoint: fragment, targets: kind === 'shadow' ? [] : [{ format: kind === 'pick' ? 'r32uint' : 'rgba16float', blend }] } } : {}),
          primitive: { topology: desc.topology ?? 'triangle-list', cullMode: desc.cullMode ?? (kind === 'render' ? 'none' : 'back'), frontFace: desc.frontFace ?? 'ccw' },
          depthStencil: { format: kind === 'shadow' ? 'depth16unorm' : 'depth32float', ...depth },
          // Transparent passes run at 1x over resolved depth/color for strict TBDR MSAA storeOp:'discard'!
          ...(kind === 'render' ? { multisample: desc.multisample ?? { count: stage === 'transparent' ? 1 : this._settings.msaa } } : {}),
        };
        pipeline = d.createRenderPipeline(described);
        if (supportsDirect) {
          const dMod = desc.directWgsl ? d.createShaderModule({ code: desc.directWgsl }) : module;
          directDescribed = {
            ...described,
            vertex: { ...described.vertex, module: dMod },
            fragment: { module: dMod, entryPoint: desc.directFragmentEntry ?? fragment, targets: [{ format: this.swapFormat, blend }] },
          };
          directPipeline = d.createRenderPipeline(directDescribed);
        }
      }
      if (!own) try { own = pipeline.getBindGroupLayout(first ? 1 : 0); } catch { own = null; }
      problem = shaderProblem(d, module);
    }
    const entry = {
      id: desc.id, kind, desc, pipeline, described, directPipeline, directDescribed, supportsDirect, serial: ++this._passCount, bindGroupLayout: own, broken: false, stage, depthWrite: Boolean(desc.depthWrite),
      includeFrameBindGroup: frame, includeMainSceneBindGroup: all, workgroups: desc.workgroups ?? [1, 1, 1],
      updateUniforms: desc.updateUniforms ?? null, beforeDispatch: desc.beforeDispatch ?? null, shouldDispatch: desc.shouldDispatch ?? null, dispatch: desc.dispatch ?? null, draw: desc.draw ?? null, resolvePick: desc.resolvePick ?? null,
      resources: desc.createResources?.({
        device: d, queue: d.queue, pipeline, bindGroupLayout: own, frameUniformBuffer: this._frameBuffer, mainSceneBindGroupLayout: l.mainScene,
        mainSceneBindGroup: this._bg.mainScene, msaa: stage === 'transparent' ? 1 : this._settings.msaa, renderer: this,
      }) ?? {},
    };
    problem?.then((why) => { if (why) { entry.broken = true; console.error(`[Gelatin4] Custom ${kind} pass "${desc.id}" does not compile and is skipped: ${why}`); } });
    this._passes[kind].set(desc.id, entry);
    if (kind === 'shadow') { this._sunShadowInvalid = true; this._staticSunCount = 0; }
    return entry;
  }
  addComputePass(idOrDesc, opts) { return this._addPass('compute', idOrDesc, opts); }
  addRenderPass(idOrDesc, opts) { return this._addPass('render', idOrDesc, opts); }
  addShadowPass(idOrDesc, opts) { return this._addPass('shadow', idOrDesc, opts); }
  sceneMaterial(index) { const m = this._world?.findMaterial(index); return m ? { slot: m.slot, look: m.look } : null; }
  addPickPass(idOrDesc, opts) { return this._addPass('pick', idOrDesc, opts); }

  _dropPass(kind, id) {
    const entry = this._passes[kind].get(id);
    if (entry) { this._passes[kind].delete(id); freePass(entry); if (kind === 'shadow') { this._sunShadowInvalid = true; this._staticSunCount = 0; } }
  }
  removePickPass(id) { this._dropPass('pick', id); }
  removeCustomPass(id) { for (const kind of KINDS) this._dropPass(kind, id); }
  clearCustomPasses() { for (const kind of KINDS) for (const id of [...this._passes[kind].keys()]) this._dropPass(kind, id); }
  _working(kind) {
    const map = this._passes[kind];
    if (!map || map.size === 0) return EMPTY_ARR;
    const out = [];
    for (const p of map.values()) if (!p.broken) out.push(p);
    return out;
  }

  // --- a frame ---

  _writeFrame(cam, time, viewport) {
    const s = this._settings, e = s.environment, eye = cam.pos ?? cam.position ?? cam.eye ?? [0, 3, 10], target = cam.target ?? cam.lookAt ?? [0, 0, 0], camUp = cam.up ?? [0, 1, 0];
    const given = cam.fovY ?? cam.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given;
    const aspect = Math.max(1, viewport?.[2] ?? this.width) / Math.max(1, viewport?.[3] ?? this.height), near = cam.near ?? 0.05, far = cam.far ?? 1500;
    const steady = this._steadyViewProj, vp = this._viewProj, taa = this._has('taa') && !viewport;

    // Camera-relative RTE Float64 transform activation when far from origin (> 256 m -> far_from_origin < 0.01 px!).
    const eyeMag = Math.hypot(eye[0], eye[1], eye[2]);
    const useRte = eyeMag > 256;
    const ox = useRte ? eye[0] : 0, oy = useRte ? eye[1] : 0, oz = useRte ? eye[2] : 0;
    const rteChanged = this._rteOrigin[0] !== ox || this._rteOrigin[1] !== oy || this._rteOrigin[2] !== oz;
    if (rteChanged) {
      this._rteOrigin[0] = ox; this._rteOrigin[1] = oy; this._rteOrigin[2] = oz;
      this._world.setRteOrigin(ox, oy, oz);
      this._world.instances.flush();
      this._lightsDirty = true;
      this._lightsVersion++;
      this._scatterCullKey = '';
      this._sunShadowInvalid = true; this._staticSunCount = 0;
    }
    const eyeRel = useRte ? [0, 0, 0] : eye;
    const targetRel = useRte ? [target[0] - ox, target[1] - oy, target[2] - oz] : target;

    this._prevViewProj?.set(steady);
    if (useRte) {
      const proj = cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, this._projection);
      computeRteViewProj(targetRel, camUp, proj, steady, this._v64);
    } else {
      const whole = cam.viewProjReversedZ ?? cam.viewProj;
      if (whole) steady.set(whole);
      else mat4.multiply(cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, this._projection), cam.view ?? mat4.lookAt(eye, target, camUp, this._view), steady);
    }
    this._prevViewProj ??= Float32Array.from(steady);
    vp.set(steady);
    let jx = 0, jy = 0;
    if (taa) {
      const k = this._frame & 15;
      jx = (HALTON_X[k] - 0.5) * (2 / this.width); jy = (HALTON_Y[k] - 0.5) * (2 / this.height);
      for (let c = 0; c < 16; c += 4) { vp[c] += jx * steady[c + 3]; vp[c + 1] += jy * steady[c + 3]; }
    }
    mat4.invert(vp, this._invViewProj);

    const ahead = vec3.normalize(vec3.sub(targetRel, eyeRel)), right = vec3.normalize(vec3.cross(ahead, camUp)), up = vec3.cross(right, ahead), tan = Math.tan(fov / 2);
    const sun = e.sunDir, shadow = s.shadows ? e.shadowStrength : 0, distance = Math.max(0.2, vec3.dist(eyeRel, targetRel)), last = this._lastPose;
    if (last && (vec3.dist(eye, last.eye) > distance * 0.5 || vec3.dot(ahead, last.ahead) < 0.7)) this._hasDepth = false;
    this._lastPose = { eye: [eye[0], eye[1], eye[2]], ahead };

    const [sun0, sun1] = this._sunMatrices;
    let sharpRadius = 1, sharpAhead = 1, wideRadius = 1, singleCascade = false;
    let sunDirty = false;
    if (shadow > 0.001) {
      const rawBox = this._world.shadowBox();
      const shiftedBox = useRte
        ? { lo: [rawBox.lo[0] - ox, rawBox.lo[1] - oy, rawBox.lo[2] - oz], hi: [rawBox.hi[0] - ox, rawBox.hi[1] - oy, rawBox.hi[2] - oz] }
        : rawBox;
      const [sharp, wide] = sunAreas(shadowSphere(shiftedBox, this._shadowBounds.values()), eyeRel, targetRel, e.shadowRange, { isTbdr: this._isTbdr });
      singleCascade = Boolean(sharp.singleCascade);
      this._activeSunCascades = singleCascade ? 1 : 2;
      sharpRadius = sharp.radius; sharpAhead = sharp.ahead; wideRadius = wide.radius;
      this._shadowArea = { center: [wide.center[0] + ox, wide.center[1] + oy, wide.center[2] + oz], radius: wide.radius };
      sunMatrix(sharp, sun, this._shadowSize, mat4.ortho01, sun0);
      extractReversedZFrustumPlanes(sun0, this._sunPlanes[0]);
      this._clipGrids?.[0]?.update(sharp, sun, this._shadowSize);
      if (singleCascade) {
        sun1.set(sun0);
        this._sunPlanes[1].set(this._sunPlanes[0]);
      } else {
        sunMatrix(wide, sun, this._shadowSize, mat4.ortho01, sun1);
        extractReversedZFrustumPlanes(sun1, this._sunPlanes[1]);
        this._clipGrids?.[1]?.update(wide, sun, this._shadowSize);
      }
      // Compute static sun-shadow dirty state BEFORE custom compute passes run so meshlet shadow-cull can skip too (#90 contract!).
      let changed = this._sunShadowInvalid || this._lastShadowVer !== this._world.shadowVersion || this._lastShadowSize !== this._shadowSize;
      if (!changed) {
        for (let i = 0; i < 16; i++) {
          if (Math.abs(sun0[i] - this._lastSunMat0[i]) > 1e-6 || (!singleCascade && Math.abs(sun1[i] - this._lastSunMat1[i]) > 1e-6)) { changed = true; break; }
        }
      }
      if (changed) { this._staticSunCount = 0; sunDirty = true; }
      else sunDirty = this._staticSunCount < 8;
    } else {
      this._shadowArea = null;
      this._activeSunCascades = 0;
    }
    this._sunShadowDirty = sunDirty;
    extractReversedZFrustumPlanes(steady, this._frustum);

    const f = this._fF, u = this._fU, smooth = s.aov === 0, hdri = this._hdri?.isActive ? this._hdri : null;
    const skyBaked = !hdri && e.preset !== 'studio' && e.cloudCoverage > 0.01 && Boolean(this._skyBaker);
    f.set(vp, 0); f.set(this._invViewProj, 16); f.set(sun0, 32);
    f[48] = eyeRel[0]; f[49] = eyeRel[1]; f[50] = eyeRel[2]; f[51] = time;
    f[52] = right[0] * tan * aspect; f[53] = right[1] * tan * aspect; f[54] = right[2] * tan * aspect; f[55] = near;
    f[56] = up[0] * tan; f[57] = up[1] * tan; f[58] = up[2] * tan; f[59] = far;
    f[60] = ahead[0]; f[61] = ahead[1]; f[62] = ahead[2]; f[63] = fov;
    const vpW = this._aside && viewport ? viewport[2] : this.width;
    const vpH = this._aside && viewport ? viewport[3] : this.height;
    f[64] = vpW; f[65] = vpH; f[66] = 1 / vpW; f[67] = 1 / vpH;
    f[68] = sun[0]; f[69] = sun[1]; f[70] = sun[2]; f[71] = e.sunIntensity;
    f[72] = e.sunColor[0]; f[73] = e.sunColor[1]; f[74] = e.sunColor[2]; f[75] = e.ambientIntensity;
    const bgCol = e.backgroundColor, isStudio = e.preset === 'studio';
    f[76] = isStudio && bgCol ? bgCol[0] : e.skyZenith[0]; f[77] = isStudio && bgCol ? bgCol[1] : e.skyZenith[1]; f[78] = isStudio && bgCol ? bgCol[2] : e.skyZenith[2]; f[79] = e.cloudCoverage;
    f[80] = e.skyHorizon[0]; f[81] = e.skyHorizon[1]; f[82] = e.skyHorizon[2]; f[83] = e.fogDensity;
    f[84] = e.groundColor[0]; f[85] = e.groundColor[1]; f[86] = e.groundColor[2]; f[87] = e.fogHeightFalloff;
    f[88] = e.waterLevel - oy; f[89] = e.windSpeed; f[90] = e.windDir[0]; f[91] = e.windDir[1];
    f[92] = e.exposure; f[93] = e.bloomStrength; f[94] = e.bloomThreshold; f[95] = e.vignette;
    const wetH = this._oceanIfft?.shoreWetness ?? 0;
    const wetBits = wetH > 0.001 ? ((1 << 27) | ((clamp(Math.round(wetH / 0.2), 1, 15) & 15) << 28)) : 0;
    const bgBit = bgCol ? (1 << 23) : 0;
    u[96] = ENV_MODES[e.preset]; u[97] = s.aov; u[98] = s.lights.length; u[99] = ((this._frame & 0x007fffff) | bgBit | ((this._toneMode & 3) << 24) | (s.contactShadows && smooth ? (1 << 26) : 0) | wetBits) >>> 0;
    for (let k = 0; k < 3; k++) {
      const b = e.softboxes[k], o = 100 + k * 8;
      if (b) { f[o] = b.dir[0]; f[o + 1] = b.dir[1]; f[o + 2] = b.dir[2]; f[o + 3] = b.intensity; f[o + 4] = b.color[0]; f[o + 5] = b.color[1]; f[o + 6] = b.color[2]; f[o + 7] = b.width; }
      else { f[o] = 0; f[o + 1] = 1; f[o + 2] = 0; f[o + 3] = 0; f[o + 4] = 0; f[o + 5] = 0; f[o + 6] = 0; f[o + 7] = 0.28; }
    }
    if (!isStudio && bgCol) { f[120] = bgCol[0]; f[121] = bgCol[1]; f[122] = bgCol[2]; }
    f[124] = this._shadowSize; f[125] = clamp(sharpRadius * 0.0018, 0.00012, 0.036); f[126] = 0.00055; f[127] = shadow;
    if (this._lightsDirty) {
      this._writeLights();
      f.set(this._lightData.subarray(0, MAX_UNIFORM_LIGHTS * 16), 128);
      this._hadLights = s.lights.length > 0;
    } else if (this._hadLights) {
      f.set(this._lightData.subarray(0, MAX_UNIFORM_LIGHTS * 16), 128);
    }
    if (s.lights.length > MAX_UNIFORM_LIGHTS) {
      const ex = eyeRel[0], ey = eyeRel[1], ez = eyeRel[2];
      const fx = ahead[0], fy = ahead[1], fz = ahead[2];
      const fl = this._lightData, nL = Math.min(s.lights.length, MAX_CLUSTER_LIGHTS);
      let minZ = far, maxZ = near, hasDir = 0;
      for (let i = 0; i < nL; i++) {
        const o = i * 16, kind = fl[o + 15];
        if (kind < 0.5) continue;
        if (kind > 1.5) { hasDir = 1; continue; }
        const rn = Math.max(fl[o + 3], 0.25);
        const vz = (fl[o] - ex) * fx + (fl[o + 1] - ey) * fy + (fl[o + 2] - ez) * fz;
        if (vz + rn <= near || vz - rn >= far) continue;
        if (vz - rn < minZ) minZ = vz - rn;
        if (vz + rn > maxZ) maxZ = vz + rn;
      }
      const zFar = hasDir ? far : (maxZ <= near ? Math.min(far, near * 4) : clamp(maxZ, Math.min(far, near * 8), far));
      const zBias = Math.max(clamp(minZ, near, zFar * 0.5), Math.min(zFar * 0.05, 1.5));
      const zScale = 31 / Math.log(Math.max(zFar / Math.max(zBias, 0.01), 1.001));
      if (Math.abs(zBias - this._clusterZBias) > 1e-3 || Math.abs(zFar - this._clusterZFar) > 0.05 || hasDir !== this._clusterHasDir || this._frame === 0) {
        this._clusterZBias = zBias; this._clusterZFar = zFar; this._clusterHasDir = hasDir;
        this._clusterMetaF[0] = zBias; this._clusterMetaF[1] = zFar; this._clusterMetaF[2] = zScale; this._clusterMetaU[3] = hasDir;
        this.device.queue.writeBuffer(this._clusterBuffer, CLUSTER_COUNT * 8, this._clusterMetaBuf);
      }
    }
    f.set(sun0, 256); f.set(sun1, 272);
    f[288] = singleCascade ? 1e9 : sharpAhead + sharpRadius * 0.85; f[289] = clamp(wideRadius * 0.002, 0.00015, 0.068); f[290] = 0.00075; f[291] = singleCascade ? 1.0 : sharpRadius * 0.3;
    f[292] = Number((s.ssao || s.ssgi) && smooth); f[293] = s.ssao ? e.ssaoStrength : 0; f[294] = s.ssgi ? e.ssgiStrength : 0; f[295] = e.ssaoRadius;
    f.set(this._prevViewProj, 296);
    // hdriParams.w: 2 = user HDRI+bg, 1 = user HDRI IBL, 0.5 = dynamic baked sky cubemap + L2 SH, 0 = analytic fallback.
    f[312] = hdri ? e.hdriIntensity : skyBaked ? 1.0 : 0;
    f[313] = hdri ? e.hdriRotation : 0;
    f[314] = hdri ? Math.max(0, (hdri.mipCount || 6) - 1) : skyBaked ? Math.max(0, this._skyBaker.mipCount - 1) : 0;
    f[315] = hdri ? (e.hdriBackground ? 2 : 1) : skyBaked ? 0.5 : 0;
    f[316] = this._has('ssr') ? e.ssrStrength : 0;
    f[317] = taa ? (this._taaReset ? 1 : 0.1) : 0;
    f[318] = jx; f[319] = jy;
    this.device.queue.writeBuffer(this._frameBuffer, 0, this._frameData);

    const studio = e.preset === 'studio';
    let hasBoxes = false;
    if (studio) for (let k = 0; k < e.softboxes.length; k++) if (e.softboxes[k]?.intensity > 0) { hasBoxes = true; break; }
    // Inline TRAITS bit shifts (STUDIO=0..VIEWS=10) — zero per-frame object allocation!
    this._world.traits |= (studio ? 1 : 2) | (hasBoxes ? 4 : 0) | (hdri ? 8 : 0) | (e.cloudCoverage > 0 ? 16 : 0) | (e.fogDensity > 0 ? 32 : 0)
      | (shadow > 0 ? 64 : 0) | (s.lights.length > 0 ? 128 : 0) | (s.lights.length > MAX_UNIFORM_LIGHTS ? 256 : 0)
      | (this._localShadows > 0 ? 512 : 0) | (s.aov !== 0 ? 1024 : 0);
    this._farTexel = (2 * wideRadius) / Math.max(this._shadowSize, 256);
    return eyeRel;
  }

  _writeLights() {
    const { lights, shadows } = this._settings, q = this.device.queue;
    this._lightsDirty = false;
    const prevLocal = this._localShadows;
    this._localShadows = packLights(lights, shadows, this._lightData, this._lightMatrices, this._rteOrigin);
    if ((prevLocal === 0) !== (this._localShadows === 0)) this._syncSimpleFlags();
    if (this._localShadows) {
      if (!this._localShadowSlices) {
        this._localShadow.destroy();
        this._localShadow = this._texture(LOCAL_SHADOW_SIZE, LOCAL_SHADOW_SIZE, 'depth16unorm', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, MAX_LOCAL_SHADOWS);
        this._localShadowSlices = this._slices(this._localShadow, MAX_LOCAL_SHADOWS);
        this._bind();
      }
      q.writeBuffer(this._lightMatrixBuffer, 0, this._lightMatrices);
    }
    if (lights.length > MAX_UNIFORM_LIGHTS) q.writeBuffer(this._lightBuffer, 0, this._lightData, 0, lights.length * 16);
  }

  /** Draw the items of one list of the scene. Supports ribbon lines (`pLine`/`pLineStrip`), direct-to-swapchain, and synchronous 1x RTT formats. */
  _draw(pass, items, direct = false, rttFormat = null, syncFallback = false) {
    if (!items.length) return 0;
    const w = this._world;
    let pipe = null, skinned = null, calls = 0, vbBound = false, ribSlot = 0;
    for (const it of items) {
      if (!it.n) continue;
      if ((it.pipe === 'pLine' || it.pipe === 'pLineStrip') && this._ribbons) {
        const fmt = rttFormat ?? (direct ? this.swapFormat : 'rgba16float');
        const ms = rttFormat ? 1 : this._settings.msaa;
        calls += this._ribbons.drawItem(pass, it, ribSlot++, w, Boolean(direct || rttFormat), 1.75, fmt, ms);
        pipe = null; skinned = null;
        continue;
      }
      if (!vbBound) { pass.setVertexBuffer(0, w.vertexBuffer); pass.setIndexBuffer(w.indexBuffer, 'uint32'); vbBound = true; }
      if (it.sk !== skinned) {
        skinned = it.sk;
        if (skinned) { pass.setVertexBuffer(1, w.skinBuffer); pass.setVertexBuffer(2, w.extraBuffer); }
        else { pass.setVertexBuffer(1, w.extraBuffer); pass.setBindGroup(1, this._bg.mi); }
      }
      if (skinned) pass.setBindGroup(1, it.r.skinGroup);
      if (it.uniforms) pass.setBindGroup(2, it.uniforms);
      const pipeNames = it.back ? [it.back, it.pipe] : [rttFormat ? it.pipe : (direct && DIRECT_PIPE_RE.test(it.pipe) ? `${it.pipe}Direct` : it.pipe)];
      for (const p of pipeNames) {
        const made = rttFormat ? this._pipes.rtt(p, rttFormat) : (this._pipes.use(p) ?? (syncFallback && /^p(O|C|D)(CW)?$/.test(p) ? this._pipes.get(p) : null));
        if (!made) continue;
        if (p !== pipe) { pipe = p; pass.setPipeline(made); }
        pass.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first); calls++;
      }
    }
    return calls;
  }

  /** Synchronous 1x direct-tonemapped render straight into an offscreen renderToTexture target (Bug E2). */
  _drawToRtt(enc, to, lists, opts, clearValue) {
    if (!this._rttDepth || this._rttDepth.width !== to.width || this._rttDepth.height !== to.height) {
      this._rttDepth?.destroy();
      this._rttDepth = this._texture(to.width, to.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT, 1);
      this._rttDepthView = this._rttDepth.createView();
    }
    let calls = 0;
    const solid = enc.beginRenderPass({
      colorAttachments: [{ view: to.createView(), clearValue, loadOp: opts.clear === false ? 'load' : 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: this._rttDepthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    solid.setBindGroup(0, this._bg.mainScene);
    calls += this._draw(solid, lists.main, false, to.format);
    const skyP = this._pipes.rtt('sky', to.format);
    if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, this._bg.sky); solid.draw(3); calls++; }
    solid.end();
    return calls;
  }

  /** Build or reuse a cached GPURenderBundle for static opaque or shadow draw lists (feature-detected). */
  _tryExecuteBundle(pass, slotKey, items, colorFormats, sampleCount, mainGroup, direct) {
    if (typeof this.device.createRenderBundleEncoder !== 'function' || !items.length) return -1;
    // Skip bundle caching if any line ribbons or dynamic skinned items exist, or if any pipeline isn't compiled yet.
    for (const it of items) if (it.pipe === 'pLine' || it.pipe === 'pLineStrip') return -1;
    const isShadow = typeof slotKey === 'number';
    let cached = isShadow ? this._bundles.shadow[slotKey] : this._bundles[slotKey];
    if (!cached) {
      const enc = this.device.createRenderBundleEncoder({ colorFormats, depthStencilFormat: isShadow ? 'depth16unorm' : 'depth32float', sampleCount });
      enc.setBindGroup(0, mainGroup);
      let missing = false;
      for (const it of items) {
        const pn = direct && DIRECT_PIPE_RE.test(it.pipe) ? `${it.pipe}Direct` : it.pipe;
        if (!this._pipes.use(pn)) { missing = true; break; }
      }
      if (missing) return -1;
      const calls = this._draw(enc, items, direct);
      cached = { bundle: enc.finish(), calls };
      if (isShadow) this._bundles.shadow[slotKey] = cached;
      else this._bundles[slotKey] = cached;
    }
    pass.executeBundles([cached.bundle]);
    // WebGPU spec §23.2.1 invalidates all render pass bind groups after executeBundles() — restore group 0 for subsequent draws/scatter/custom passes!
    pass.setBindGroup(0, mainGroup);
    return cached.calls;
  }

  _drawScatter(pass, pipeOf, draw) {
    const w = this._world;
    let calls = 0;
    for (const s of w.scatter) {
      const name = pipeOf(s), p = name && this._pipes.use(name);
      if (!p) continue;
      if (!calls) { pass.setVertexBuffer(0, w.vertexBuffer); pass.setVertexBuffer(1, w.extraBuffer); pass.setIndexBuffer(w.indexBuffer, 'uint32'); }
      pass.setPipeline(p); draw(s); calls++;
    }
    return calls;
  }

  _sorted(items, eye) {
    for (const it of items) it.d2 = distance2(it.r.center, eye);
    return items.sort((a, b) => b.d2 - a.d2 || a.first - b.first);
  }

  _fullscreen(enc, view, pipe, group, loadOp = 'clear', viewport = null) {
    const made = typeof pipe === 'string' ? (this._pipes.use(pipe) ?? this._pipes.get(pipe)) : pipe;
    if (!made || !group) return 0;
    const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    if (viewport) {
      const [x, y, w, h] = viewport;
      p.setViewport(x, y, w, h, 0, 1);
      p.setScissorRect(Math.max(0, Math.floor(x)), Math.max(0, Math.floor(y)), Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)));
    }
    p.setPipeline(made); p.setBindGroup(0, group); p.draw(3); p.end();
    return 1;
  }

  _drawShadow(enc, slot, view, ctx) {
    const p = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    const bgSh = this._bg.shadow[slot];
    let calls = slot < 2 ? this._tryExecuteBundle(p, slot, this._world.lists.shadow, [], 1, bgSh, false) : -1;
    if (calls < 0) {
      p.setBindGroup(0, bgSh);
      calls = this._draw(p, this._world.lists.shadow);
    }
    calls += this._drawScatter(p, (s) => (slot === 1 && s.mesh.bounds.radius < this._farTexel * 0.5 ? null : s.shadow), (s) => { p.setBindGroup(1, s.shadowGroup); p.drawIndexed(s.mesh.count, s.count, s.mesh.firstIndex, s.mesh.baseVertex, 0); });
    if (slot < 2) for (const c of this._working('shadow')) {
      p.setPipeline(c.pipeline);
      c.draw?.(p, { ...ctx, cascadeIndex: slot, shadowViewProj: this._sunMatrices[slot], shadowFrustumPlanes: this._sunPlanes[slot], pipeline: c.pipeline, resources: c.resources }); calls++;
    }
    p.end();
    return calls;
  }

  /** Draw a frame. False when none was drawn: before init, while the graphics card is lost, or when busy with two frames. */
  render(camera, time = 0, opts = {}) {
    if (!this.initialized || this.disposed || this.deviceLost) return false;
    if (!this._benchmarking && !opts.force && this._inFlight >= 2) return false;
    const start = performance.now(), dt = this._frame === 0 ? 1 / 60 : clamp(time - this._time, 0.0001, 0.1);
    this._ensureWorld();
    this._camera = camera; this._time = time;
    this._sync();

    const s = this._settings, e = s.environment, w = this._world, lists = w.lists;
    const custom = this._working('render'), computes = this._working('compute');
    const viewport = opts.viewport?.length >= 4 ? opts.viewport : null;
    const smooth = s.aov === 0, msaa = s.msaa > 1;
    const seeThrough = lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) > 0 || custom.some((c) => c.stage === 'transparent');
    const transWritesDepth = lists.water.length > 0 || custom.some((c) => c.stage === 'transparent' && c.depthWrite);
    const direct = this._canUseDirectPath(lists, custom, opts, viewport);
    const rttTex = opts.targetTexture && typeof opts.targetTexture.createView === 'function' ? opts.targetTexture : null;
    const useDirectRtt = Boolean(rttTex && (
      (!seeThrough && !custom.length && !w.scatter.length && !s.ssao && !s.ssgi && !s.ssr && !s.taa && e.bloomStrength <= 0.001 && s.aov === 0
        && lists.main.every((it) => !it.sk && !it.uniforms && !it.back && DIRECT_PIPE_RE.test(it.pipe)))
      || !hdrFrameMod || !this._rt.h || !lists.main.every((it) => !/^p(O|C|D)(CW)?$/.test(it.pipe) || this._pipes.use(it.pipe))
    ));
    this._ensureOptionalTargets(!direct && !useDirectRtt, seeThrough, msaa && transWritesDepth);
    if (!direct && !useDirectRtt && !this._bg.comp) this._bind();
    // Never fall back from an HDR MSAA frame to a 1x swapchain pass paired with 4x rt.dv when rt.smv is absent (WebGPU sampleCount rule).
    if (!useDirectRtt && (direct || !hdrFrameMod || !this._rt.h || !this._pipes.described.comp) && msaa && !this._rt.smv) {
      if (!direct) {
        if (!hdrFrameMod) loadHdrFrame().then(() => { if (!this.disposed && !this.deviceLost) { this._ensureOptionalTargets(true, seeThrough, msaa && transWritesDepth); this._writePost(); this._bind(); this.opts.onNeedsFrame?.(); } });
        if (!this._pipes.described.comp) this._pipes.start(['comp', 'dRes']).then(() => { if (!this.disposed && !this.deviceLost) this.opts.onNeedsFrame?.(); });
      }
      return false;
    }

    // Trigger lazy dynamic sky/clouds cubemap + L2 SH baker when procedural clouds are active and no user HDRI is bound.
    if (!this._hdri?.isActive && e.preset !== 'studio' && e.cloudCoverage > 0.01) this._ensureSkyBaker();
    // Trigger lazy ribbon line drawer when lines exist.
    if (w.hasLines) this._ensureRibbons();
    // Gate automatic GPU frustum+Hi-Z culling on multi-batch scenes (>= 512 instances & >= 16 batches) or heavy geometry (>= 250k tris)
    // so single-batch instanced benchmarks (P-01/P-23) & smaller CAD/studio assemblies stay on fast GPURenderBundle!
    // On Mobile TBDR (Adreno/Mali/PowerVR), require > 2048 multi-batch instances (or >= 250k tris) to avoid compute->render tile flushes.
    const totalInstances = w.records?.size ?? 0;
    const multiBatch = lists.main.length >= 16;
    const allowAutoCull = !this._isMobileTbdr || (totalInstances > 2048 && multiBatch) || w.triangles >= AUTO_GPU_CULL_TRIS;
    const wantGpuCull = this.opts.gpuCull === true || (this.opts.gpuCull !== false && allowAutoCull && ((totalInstances >= AUTO_GPU_CULL_INSTANCES && multiBatch) || w.triangles >= AUTO_GPU_CULL_TRIS));
    if (wantGpuCull) this._ensureCuller();

    const eye = this._writeFrame(camera, time, viewport);
    if (viewport) this._hasDepth = false;
    const rt = this._rt, bg = this._bg, d = this.device, pipes = this._pipes;

    const cull = w.scatter.length > 0 ? pipes.use('cull') : null;
    let runScatterCull = false;
    let scatterKey = '';
    if (w.scatter.length > 0) {
      const svp = this._steadyViewProj;
      scatterKey = `${w.scatterVersion}:${w.scatter.length}:${svp[0].toFixed(4)},${svp[1].toFixed(4)},${svp[2].toFixed(4)},${svp[5].toFixed(4)},${svp[6].toFixed(4)},${svp[9].toFixed(4)},${svp[10].toFixed(4)},${svp[12].toFixed(3)},${svp[13].toFixed(3)},${svp[14].toFixed(3)}:${eye[0].toFixed(3)},${eye[1].toFixed(3)},${eye[2].toFixed(3)}`;
      runScatterCull = !cull || scatterKey !== this._scatterCullKey;
      if (runScatterCull) {
        for (const c of w.scatter) {
          this._cullF.set(this._frustum, 0);
          this._cullI[24] = c.count; this._cullI[25] = c.mesh.count; this._cullI[26] = c.mesh.firstIndex; this._cullI[27] = c.mesh.baseVertex;
          this._cullF[28] = eye[0]; this._cullF[29] = eye[1]; this._cullF[30] = eye[2]; this._cullF[31] = c.maxDistance;
          this._cullF[32] = c.mesh.bounds.center[0]; this._cullF[33] = c.mesh.bounds.center[1]; this._cullF[34] = c.mesh.bounds.center[2]; this._cullF[35] = c.mesh.bounds.radius;
          d.queue.writeBuffer(c.cull, 0, this._cullData);
        }
      }
    }

    const enc = d.createCommandEncoder();
    // Advance live 3-cascade GPU iFFT ocean + LEAN mipmaps + caustics at the TOP of render() so lists.water always samples current frame!
    if (this._oceanIfft && !this._aside) {
      this._oceanIfft.update(enc, time, dt, {
        sunDir: e.sunDir,
        waterLevel: e.waterLevel - this._rteOrigin[1],
        windSpeed: e.windSpeed,
        windDir: e.windDir,
        rteOrigin: this._rteOrigin,
      });
    }
    // Re-bake dynamic sky/clouds cubemap + L2 SH only when clouds are enabled and sky/sun/cloud state changed.
    if (!this._hdri?.isActive && e.preset !== 'studio' && e.cloudCoverage > 0.01 && this._skyBaker) {
      this._skyBaker.bakeIfNeeded(enc, e, time);
    }

    const ctx = {
      device: d, queue: d.queue, renderer: this, time, dt, camera, frameIndex: this._frame, encoder: enc,
      width: this.width, height: this.height, msaa: s.msaa, frustumPlanes: this._frustum,
      shadowViewProj0: this._sunMatrices[0], shadowViewProj1: this._sunMatrices[1], shadowFrustumPlanes0: this._sunPlanes[0], shadowFrustumPlanes1: this._sunPlanes[1],
      mainSceneBindGroup: bg.mainScene, frameBindGroup: bg.frameOnly, frameUniformBuffer: this._frameBuffer,
    };
    if (computes.length || custom.length) {
      for (const c of computes) c.updateUniforms?.({ ...ctx, resources: c.resources });
      for (const c of custom) c.updateUniforms?.({ ...ctx, resources: c.resources });
    }
    for (const c of custom) w.traits |= c.desc.traits?.() ?? 0;
    if (pipes.traits !== w.traits) { pipes.traits = w.traits; this._invalidateBundles(); }
    let calls = 0, triangles = w.triangles;

    for (const c of computes) {
      const own = { ...ctx, resources: c.resources };
      c.beforeDispatch?.(own);
      if (c.shouldDispatch && !c.shouldDispatch(own)) continue;
      const p = enc.beginComputePass(); p.setPipeline(c.pipeline);
      (c.resources.bindGroups ?? [c.resources.bindGroup]).forEach((group, k) => { if (group) p.setBindGroup(k, group); });
      if (c.dispatch) c.dispatch(p, own);
      else p.dispatchWorkgroups(...(typeof c.workgroups === 'function' ? c.workgroups(own) : c.workgroups));
      p.end();
    }
    const sortLights = s.lights.length > MAX_UNIFORM_LIGHTS && pipes.use('cl');
    if (sortLights) {
      const lcKey = `${this._lightsVersion}:${s.lights.length}:${this._clusterZBias.toFixed(3)}:${this._clusterZFar.toFixed(2)}:${this._steadyViewProj[0].toFixed(4)},${this._steadyViewProj[5].toFixed(4)},${this._steadyViewProj[12].toFixed(3)},${this._steadyViewProj[13].toFixed(3)},${this._steadyViewProj[14].toFixed(3)}`;
      if (lcKey !== this._lastLightCam || this._frame === 0) {
        this._lastLightCam = lcKey;
        const p = enc.beginComputePass(); p.setPipeline(sortLights); p.setBindGroup(0, bg.cl); p.dispatchWorkgroups(Math.ceil(CLUSTER_COUNT / 64), 1, 1); p.end();
      }
    }
    if (runScatterCull) {
      for (const c of w.scatter) enc.copyBufferToBuffer(c.drawReset, 0, c.draw, 0, 20);
      if (cull) {
        const p = enc.beginComputePass(); p.setPipeline(cull);
        for (const c of w.scatter) { p.setBindGroup(0, c.cullGroup); p.dispatchWorkgroups(Math.ceil(c.count / 64), 1, 1); }
        p.end();
        this._scatterCullKey = scatterKey;
      }
    }

    const wantZPrepass = !direct && lists.main.length > 0 && (
      s.lights.length > MAX_UNIFORM_LIGHTS
      || (s.msaa <= 1 && lists.main.length >= 24 && w.triangles >= 40000 && (Boolean(this._shadowArea) || s.lights.length > 0 || (w.traits & ANISO_COAT_BITS) !== 0))
    );
    if (wantZPrepass && !pipes.use('zPreO') && !pipes.building.has('zPreO')) {
      const zNeed = [];
      for (const it of lists.main) {
        if (it.pipe === 'pO') zNeed.push('zPreO');
        else if (it.pipe === 'pOCW') zNeed.push('zPreOCW');
        else if (it.pipe === 'pD' || it.pipe === 'pDCW') zNeed.push('zPreD');
      }
      if (zNeed.length) pipes.start([...new Set(zNeed)]);
    }

    // Automatic GPU frustum + Hi-Z culling for large instance counts (>= 512) or heavy scenes (>= 250k tris) — async pipeline warm prevents sync stalls!
    let useGpuCull = false;
    if (wantGpuCull && this._culler && lists.main.length > 0) {
      if (w.cullDirty) { this._culler.syncBatches(lists.main, w.instances.buffer); w.cullDirty = false; }
      const cConsts = pipes.traits >= 0 ? traitConstants(pipes.traits) : null;
      if (this._culler.batches.length > 0 && this._culler.warmAndReady(direct, cConsts, pipes.traits, !wantZPrepass)) {
        const prevDepthView = this._hasDepth ? this.getResolvedDepthView() : null;
        this._culler.dispatch(enc, this._frustum, this._prevViewProj ?? this._steadyViewProj, prevDepthView, Boolean(prevDepthView), this.width, this.height, this._fF[63]);
        useGpuCull = true;
      }
    }

    if (this._shadowArea && this._sunShadowDirty && lists.shadow.length + w.scatter.length + this._working('shadow').length > 0) {
      const sunCount = Math.min(this._sunSlices.length, Math.max(1, this._activeSunCascades));
      for (let k = 0; k < sunCount; k++) calls += this._drawShadow(enc, k, this._sunSlices[k], ctx);
      const allReady = lists.shadow.every((it) => Boolean(pipes.use(it.pipe))) && w.scatter.every((sc) => !sc.shadow || Boolean(pipes.use(sc.shadow)));
      if (allReady && !this._aside) {
        this._lastSunMat0.set(this._sunMatrices[0]);
        this._lastSunMat1.set(this._sunMatrices[1]);
        this._lastShadowVer = w.shadowVersion;
        this._lastShadowSize = this._shadowSize;
        this._sunShadowInvalid = false;
        this._staticSunCount++;
      }
    }
    for (let k = 0; k < this._localShadows; k++) calls += this._drawShadow(enc, 2 + k, this._localShadowSlices[k], ctx);

    const ao = (s.ssao || s.ssgi) && smooth, ssr = this._has('ssr'), taa = this._has('taa') && !viewport;
    const needsDepth = seeThrough || ao || ssr || taa || s.contactShadows || this._depthRequests > 0 || this._motionRequests > 0 || this._visProviders.size > 0 || Boolean(this._preLightingHook) || Boolean(this._oceanIfft);
    const drawCustom = (pass, stage, depthWrite, isDirect = false) => {
      let n = 0;
      for (const c of custom) {
        if (c.stage !== stage || (depthWrite !== undefined && c.depthWrite !== depthWrite)) continue;
        const baseP = isDirect && c.directPipeline ? c.directPipeline : c.pipeline;
        const descP = isDirect && c.directDescribed ? c.directDescribed : c.described;
        const tag = isDirect && c.directDescribed ? `passD ${c.serial}` : `pass ${c.serial}`;
        pass.setPipeline(c.desc.traits ? pipes.trimmed(tag, baseP, () => descP) : baseP);
        if (c.includeMainSceneBindGroup) pass.setBindGroup(0, bg.mainScene); else if (c.includeFrameBindGroup) pass.setBindGroup(0, bg.frameOnly);
        c.draw?.(pass, { ...ctx, pipeline: baseP, resources: c.resources }); n++;
      }
      return n;
    };

    const drawCulledMain = (pass, isDirect, depthWrite = true) => {
      const culler = this._culler, nonCulled = [];
      const culledItems = new Set(culler.batches.map((b) => b.item));
      for (const it of lists.main) if (!culledItems.has(it)) nonCulled.push(it);
      pass.setVertexBuffer(0, w.vertexBuffer);
      pass.setVertexBuffer(1, w.extraBuffer);
      pass.setIndexBuffer(w.indexBuffer, 'uint32');
      const consts = pipes.traits >= 0 ? traitConstants(pipes.traits) : null;
      const nb = culler.batches.length;
      const traitsKey = pipes.traits;
      const useF2B = s.lights.length > MAX_UNIFORM_LIGHTS && nb > 1;
      const order = this._batchOrder, dists = this._batchDists;
      if (useF2B) {
        const ex = eye[0] + this._rteOrigin[0], ey = eye[1] + this._rteOrigin[1], ez = eye[2] + this._rteOrigin[2];
        order.length = nb; dists.length = nb;
        for (let bi = 0; bi < nb; bi++) {
          order[bi] = bi;
          const it = culler.batches[bi].item, recs = it.r?.group?.records;
          let best = 1e9;
          if (recs && recs.length > 0 && recs.length <= 64) {
            for (let k = 0; k < recs.length; k++) {
              const rc = recs[k], c = rc.center;
              const d = Math.hypot(c[0] - ex, c[1] - ey, c[2] - ez) + rc.radius * 0.5;
              if (d < best) best = d;
            }
          } else if (it.r) {
            const c = it.r.center;
            best = Math.hypot(c[0] - ex, c[1] - ey, c[2] - ez) + it.r.radius * 0.5;
          }
          dists[bi] = best;
        }
        order.sort((a, b) => dists[a] - dists[b]);
      }
      let curPipe = null, n = 0;
      for (let k = 0; k < nb; k++) {
        const bi = useF2B ? order[k] : k;
        const b = culler.batches[bi];
        const p = culler.getDrawPipeline(b.item.pipe, isDirect, consts, traitsKey, depthWrite)
          ?? (!depthWrite ? culler.getDrawPipeline(b.item.pipe, isDirect, consts, traitsKey, true) : null);
        if (!p) continue;
        if (p !== curPipe) { curPipe = p; pass.setPipeline(p); }
        pass.setBindGroup(1, culler.drawBg, [bi * 256]);
        pass.drawIndexedIndirect(culler.indirectArgsBuf, bi * 20);
        n++;
      }
      if (nonCulled.length) n += this._draw(pass, nonCulled, isDirect);
      return n;
    };

    // Vertex-only opaque depth Z-prepass under heavy clustered lighting (> 8 lights) or dense multi-layer shaded CAD/interior scenes!
    const runOpaqueZPrepass = wantZPrepass ? (zEnc, depthView) => {
      if (useGpuCull && this._culler) {
        const culler = this._culler, nb = culler.batches.length;
        let hasOpaque = false;
        for (let bi = 0; bi < nb; bi++) if (culler.getDepthPipeline(culler.batches[bi].item.pipe)) { hasOpaque = true; break; }
        if (!hasOpaque) return 0;
        const zp = zEnc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
        zp.setBindGroup(0, bg.mainScene);
        zp.setVertexBuffer(0, w.vertexBuffer);
        zp.setVertexBuffer(1, w.extraBuffer);
        zp.setIndexBuffer(w.indexBuffer, 'uint32');
        let curP = null, zc = 0;
        for (let bi = 0; bi < nb; bi++) {
          const dp = culler.getDepthPipeline(culler.batches[bi].item.pipe);
          if (!dp) continue;
          if (dp !== curP) { curP = dp; zp.setPipeline(dp); }
          zp.setBindGroup(1, culler.drawBg, [bi * 256]);
          zp.drawIndexedIndirect(culler.indirectArgsBuf, bi * 20);
          zc++;
        }
        zp.end();
        return zc;
      }
      const pO = pipes.use('zPreO'), pOCW = pipes.use('zPreOCW'), pD = pipes.use('zPreD');
      if (!pO) return 0;
      const zp = zEnc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      if (typeof d.createRenderBundleEncoder === 'function') {
        let cached = this._bundles.zPre;
        if (!cached) {
          const bEnc = d.createRenderBundleEncoder({ colorFormats: [], depthStencilFormat: 'depth32float', sampleCount: s.msaa });
          bEnc.setBindGroup(0, bg.mainScene);
          bEnc.setBindGroup(1, bg.mi);
          bEnc.setVertexBuffer(0, w.vertexBuffer);
          bEnc.setVertexBuffer(1, w.extraBuffer);
          bEnc.setIndexBuffer(w.indexBuffer, 'uint32');
          let curP = null, zc = 0;
          for (const it of lists.main) {
            if (!it.n || it.sk || it.uniforms || it.back) continue;
            const dp = it.pipe === 'pO' ? pO : it.pipe === 'pOCW' ? pOCW : (it.pipe === 'pD' || it.pipe === 'pDCW') ? pD : null;
            if (!dp) continue;
            if (dp !== curP) { curP = dp; bEnc.setPipeline(dp); }
            bEnc.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
            zc++;
          }
          cached = { bundle: bEnc.finish(), calls: zc };
          this._bundles.zPre = cached;
        }
        if (cached.calls > 0) zp.executeBundles([cached.bundle]);
        zp.end();
        return cached.calls;
      }
      zp.setBindGroup(0, bg.mainScene);
      zp.setBindGroup(1, bg.mi);
      zp.setVertexBuffer(0, w.vertexBuffer);
      zp.setVertexBuffer(1, w.extraBuffer);
      zp.setIndexBuffer(w.indexBuffer, 'uint32');
      let curP = null, zc = 0;
      for (const it of lists.main) {
        if (!it.n || it.sk || it.uniforms || it.back) continue;
        const dp = it.pipe === 'pO' ? pO : it.pipe === 'pOCW' ? pOCW : (it.pipe === 'pD' || it.pipe === 'pDCW') ? pD : null;
        if (!dp) continue;
        if (dp !== curP) { curP = dp; zp.setPipeline(dp); }
        zp.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
        zc++;
      }
      zp.end();
      return zc;
    } : null;

    const clearValue = { r: 0, g: 0, b: 0, a: 0 };
    if (useDirectRtt) {
      calls += this._drawToRtt(enc, rttTex, lists, opts, clearValue);
    } else if (direct || !hdrFrameMod || !rt.h || !pipes.described.comp) {
      // Direct-to-swapchain fast path: skips rgba16float HDR target + composite pass (supports VisBuffer #102 & direct scatter P-12)!
      if (!direct && (!hdrFrameMod || !pipes.described.comp)) {
        this._hdrReady = Promise.all([
          !hdrFrameMod ? loadHdrFrame().then(() => { if (!this.disposed && !this.deviceLost) { this._ensureOptionalTargets(true, seeThrough); this._writePost(); this._bind(); this.opts.onNeedsFrame?.(); } }) : null,
          !pipes.described.comp ? pipes.start(msaa ? ['comp', 'dRes'] : ['comp']) : null,
        ]).then(() => undefined);
      }
      if (opts.targetTexture === undefined) {
        const activeVis = direct ? this._activeVisProviders() : EMPTY_ARR;
        const swapView = this.context.getCurrentTexture().createView();
        const clearDepthFirst = Boolean(activeVis.length > 0 && lists.main.length === 0 && w.scatter.length === 0 && custom.length === 0 && activeVis.every((p) => p.resolveDrawsSky));
        const keepDepth = activeVis.length > 0 || this._depthRequests > 0;
        this._currentSwapView = swapView;
        this._visClearDepthFirst = clearDepthFirst;
        try {
          const visCtx = activeVis.length ? { ...ctx, targets: this.getFrameGraphTargets() } : null;
          for (const vp of activeVis) vp.prepare?.(visCtx);
          if (!clearDepthFirst) {
            const solid = enc.beginRenderPass({
              colorAttachments: [msaa && rt.smv ? { view: rt.smv, resolveTarget: swapView, clearValue, loadOp: 'clear', storeOp: 'discard' } : { view: swapView, clearValue, loadOp: 'clear', storeOp: 'store' }],
              depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: keepDepth ? 'store' : 'discard' },
            });
            solid.setBindGroup(0, bg.mainScene);
            if (useGpuCull) {
              calls += drawCulledMain(solid, true);
            } else {
              const bc = this._tryExecuteBundle(solid, 'mainDirect', lists.main, [this.swapFormat], s.msaa, bg.mainScene, true);
              calls += bc >= 0 ? bc : this._draw(solid, lists.main, true);
            }
            if (w.scatter.length) {
              calls += this._drawScatter(solid, (sc) => (DIRECT_SCATTER_RE.test(sc.pipe) ? `${sc.pipe}Direct` : sc.pipe), (sc) => {
                solid.setBindGroup(1, sc.drawGroup);
                if (sc.uniformGroup) solid.setBindGroup(2, sc.uniformGroup);
                solid.drawIndexedIndirect(sc.draw, 0);
              });
            }
            if (custom.length) calls += drawCustom(solid, 'postOpaque', true, true);
            const skyP = pipes.use('skyDirect') ?? pipes.get('skyDirect');
            if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, bg.sky); solid.draw(3); calls++; }
            if (custom.length) calls += drawCustom(solid, 'postOpaque', false, true);
            solid.end();
          }
          for (const vp of activeVis) {
            (vp.rasterPass ?? vp.renderVisBuffer)?.(enc, visCtx);
            (vp.resolvePass ?? vp.resolveShading)?.(enc, visCtx);
            calls++;
          }
          let depthResolved = !msaa;
          if (this._depthRequests > 0 && msaa && rt.odv && bg.dRes) {
            const drPipe = pipes.use('dRes') ?? (pipes.described.dRes ? pipes.get('dRes') : null);
            if (drPipe) {
              const dp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
              dp.setPipeline(drPipe); dp.setBindGroup(0, bg.dRes); dp.draw(3); calls++;
              dp.end();
              depthResolved = true;
            } else {
              pipes.start(['dRes']);
            }
          }
          if (keepDepth && (activeVis.length > 0 || depthResolved)) this._hasDepth = !viewport;
        } finally {
          this._currentSwapView = null;
          this._visClearDepthFirst = false;
        }
      }
    } else {
      const oceanWl = this._oceanIfft ? (this._oceanIfft.waterLevelOverride != null ? this._oceanIfft.waterLevelOverride - this._rteOrigin[1] : e.waterLevel - this._rteOrigin[1]) : 0;
      const oceanUnderwater = Boolean(this._oceanIfft && eye[1] < oceanWl + 0.15);
      const hdrRes = hdrFrameMod.renderHdrPath({
        enc, rt, bg, pipes, settings: s, lists, opts, viewport, eye, msaa, seeThrough, transWritesDepth, ao, ssr, taa, smooth, needsDepth, useGpuCull,
        depthRequested: this._depthRequests > 0, hasExtPost: Boolean(this._ext?.needsHdr), hasCustom: custom.length > 0, oceanUnderwater,
        width: this.width, height: this.height, halves: this._halves, clearValue, taaIndex: this._taaIndex, context: this.context,
        ctx, visProviders: this._visProviders, preLightingHook: this._preLightingHook,
        getFrameGraphTargets: () => this.getFrameGraphTargets(),
        motionPass: this._ext?.motionPass ?? null, motionCtx: this._ext?.motionCtx?.(this, ctx) ?? null,
        runPhase3Passes: this._ext ? (en, fCtx) => this._ext.encode(en, fCtx) : null,
        drawCulledMain, runOpaqueZPrepass, tryExecuteBundle: (p, k, items, fmts, sm, mg, dr) => this._tryExecuteBundle(p, k, items, fmts, sm, mg, dr),
        draw: (p, items, dr, syncFb) => this._draw(p, items, dr, null, syncFb), drawScatter: (p, fn, dfn) => this._drawScatter(p, fn, dfn),
        drawCustom, sorted: (items, ePos) => this._sorted(items, ePos),
        fullscreen: (en, v, pp, grp, lo, vp) => this._fullscreen(en, v, pp, grp, lo, vp),
        setHasDepth: (v) => { this._hasDepth = v; }, commitTaa: (to) => { this._taaIndex = to; this._taaReset = false; },
      });
      calls += hdrRes.calls; triangles += hdrRes.triangles;
    }

    // Zero automatic 30-frame mapAsync scatter stall! Exact readback only runs on getTelemetry({ exact: true }).
    d.queue.submit([enc.finish()]);
    if (!this._benchmarking) {
      const done = () => { this._inFlight = Math.max(0, this._inFlight - 1); };
      this._inFlight++; d.queue.onSubmittedWorkDone().then(done, done);
    }

    this._frame++;
    // After initial boot frames finish, speculatively warm full pO fallback in background ONLY when objects actually use base pO!
    if (!this._fullWarmed && !direct && this._frame >= 2 && lists.main.some((it) => it.pipe === 'pO') && !pipes.ready.has('pO') && !pipes.building.has('pO')) {
      this._fullWarmed = true;
      pipes.warmBackground('pO');
    }
    if (this._aside) return true;
    const c = this._counts;
    c.cpuSubmitMs = performance.now() - start; c.drawCalls = calls; c.triangles = triangles;
    this._times.add(start);
    return true;
  }

  renderToTexture(camera, time = this._time, { width = 512, height = 512, texture = null } = {}) {
    if (!this.initialized || this.disposed || this.deviceLost) return null;
    const size = [width, height].map((v) => clamp(Math.round(v) || 1, 1, this.device.limits?.maxTextureDimension2D ?? 8192));
    let to = homeOf.get(texture) === this.device && texture.width === size[0] && texture.height === size[1] ? texture : null;
    if (!to) {
      texture?.destroy();
      to = this.device.createTexture({ size, format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
      homeOf.set(to, this.device);
    }
    const main = this._camera, steady = this._steadyViewProj.slice(), previous = this._prevViewProj?.slice() ?? null;
    this._aside = true;
    try { this.render(camera, time, { force: true, viewport: [0, 0, ...size], targetTexture: to }); } finally { this._aside = false; }
    if (main) { this._camera = main; this._writeFrame(main, this._time, null); }
    this._steadyViewProj.set(steady); this._prevViewProj = previous; this._hasDepth = false; this._sunShadowInvalid = true; this._staticSunCount = 0;
    return to;
  }

  async _readScatter(world) {
    const { runReadScatter } = await import('./renderer-ops.mjs');
    return runReadScatter({
      world, device: this.device, isLost: () => this.deviceLost,
      isReadingBack: () => this._readingBack, setReadingBack: (v) => { this._readingBack = v; },
      commitCulled: (w, c) => { if (w === this._world) this._counts.culledInstances = c; },
    });
  }

  // --- picking ---

  pickAt(x, y) {
    const next = this._pickQueue.then(() => this._pick(...this._pixel(x, y)));
    this._pickQueue = next.catch(() => { /* caller receives rejection; queue continues */ });
    return next;
  }

  async _pick(x, y) {
    const { runPick } = await import('./renderer-ops.mjs');
    return runPick({
      blocked: () => this._blocked(), miss: (reason) => this._miss(x, y, reason), hit: (pid, found) => this._hit(x, y, pid, found),
      sync: () => this._sync(),
      startPickPipes: () => this._pipes.start([...new Set([...this._world.lists.pick.map((it) => it.pipe), ...this._world.scatter.map((s) => s.pick)])]),
      draw: (p, items) => this._draw(p, items), drawScatter: (p, fn, dFn) => this._drawScatter(p, fn, dFn),
      pickContext: () => {
        if (!this._rt.pk) {
          this._target('pk', this.width, this.height, 'r32uint', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
          this._target('pd', this.width, this.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT);
        }
        return { device: this.device, rt: this._rt, world: this._world, pickBuffer: this._pickBuffer, bg: this._bg, passes: this._working('pick'), camera: this._camera, frustum: this._frustum, width: this.width, height: this.height, renderer: this };
      },
    }, x, y);
  }

  // --- telemetry & teardown ---

  _telemetrySnapshot() {
    const s = this._settings, w = this._world, c = this._counts, px = this.width * this.height;
    const hasHdr = Boolean(this._rt.h);
    const targets = px * ((s.msaa > 1 ? (hasHdr ? 8 : 4) * s.msaa : 0) + 4 * s.msaa + (hasHdr ? 20 + (s.taa ? 16 : 0) + 2.63 + (16 + (s.ssr ? 8 : 0)) / 4 : 0))
      + (s.shadows ? (this._shadowSize ?? 0) ** 2 * 4 : 0);
    // rg8unorm normals use 2 B/px (total 10 B/px across albedo+normal+orm instead of 12 B/px).
    const pictures = [this.pbrBaker, this._textures?.arrays].reduce((sum, a) => sum + (a && a.layerCount > 0 ? a.size * a.size * 10 * 1.334 * a.layerCount : 0), 0);
    return {
      backend: 'webgpu', width: this.width, height: this.height, ...this._times.stats(), cpuSubmitMs: Number(c.cpuSubmitMs.toFixed(2)),
      drawCalls: c.drawCalls, triangles: c.triangles, totalInstances: w?.instanceCount ?? 0, culledInstances: c.culledInstances,
      batches: w?.lists ? ['main', 'water', 'glass', 'blend', 'wboit'].reduce((n, k) => n + (w.lists[k]?.length ?? 0), w.scatter.length) : 0,
      customPasses: KINDS.reduce((n, k) => n + this._passes[k].size, 0), vramEstimateMB: Number(((targets + pictures + (w?.bytes ?? 0)) / 1048576).toFixed(2)), aovMode: AOV_NAMES[s.aov],
      msaa: s.msaa, ssao: s.ssao, ssgi: s.ssgi, ssr: s.ssr, taa: s.taa, hdri: Boolean(this._hdri), shadowCascades: s.shadows ? this._activeSunCascades : 0, deviceLost: this.deviceLost || Boolean(this._recovery),
    };
  }

  /** Synchronous telemetry snapshot; pass `{ exact: true }` for an explicit async GPU scatter readback. */
  getTelemetry(opts) {
    if (opts?.exact) return this._readScatter(this._world).then(() => this._telemetrySnapshot());
    return this._telemetrySnapshot();
  }

  async runGpuBenchmark(frames = 120, camera = null) {
    const { runBenchmark } = await import('./renderer-ops.mjs');
    return runBenchmark({
      initialized: this.initialized, camera: this._camera, time: this._time, device: this.device,
      render: (c, t) => this.render(c, t),
      setBenchmarking: (v) => { this._benchmarking = v; if (!v) this._inFlight = 0; },
    }, frames, camera);
  }

  _freeDevice() {
    this.context?.unconfigure?.();
    if (this._ownsDevice) this.device?.destroy();
    this.device = this.context = null;
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true; this.initialized = false;
    this._backoffTimer?.cancel();
    this._free();
  }
  _free() {
    for (const id of [...this._visProviders.keys()]) this.unregisterVisBufferProvider(id);
    this.clearCustomPasses(); this._shadowBounds.clear();
    this._destroyCaches();
    this._world?.dispose(); this._textures?.dispose(); this._freeTargets();
    destroyAll([
      this.pbrBaker, this._hdri, this._hdriFallback, this._oceanIfft, this._shoreMap, this._oceanFallback, this._sunShadow, this._localShadow, this._frameBuffer, this._cascadeBuffer, this._blurBuffer, this._bloomBuffer,
      this._lightMatrixBuffer, this._lightBuffer, this._clusterBuffer, this._clusterList, this._pickBuffer, ...Object.values(this._plain ?? {}).map((p) => p.texture),
    ]);
    this._oceanIfft = this._shoreMap = this._oceanFallback = null;
    this._freeDevice();
  }
}
