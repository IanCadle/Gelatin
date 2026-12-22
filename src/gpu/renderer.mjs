// WebGpuCinemaRenderer: the frame graph, lazy code-split features, direct-to-swapchain fast path,
// RTE Float64 camera-relative transforms, GPU culling, GPURenderBundle caching, and exponential-backoff TDR recovery.
import { aovName, applyExtractedHdriSun, clamp, hasExplicitSun, MAX_CLUSTER_LIGHTS, normalizeAnisotropy, normalizeEnvironment, TEXTURE_SLOTS, warnOnce, warnUnknownKeys } from '../core/index.mjs';
import { visibleBatches } from './batch-cull.mjs';
import { FrameTimes } from './frame-times.mjs';
import { GpuScene } from './gpu-scene.mjs';
import { asScene, SceneEdits } from './live-scene.mjs';
import { homeOf } from './scene-records.mjs';
import { MAX_LOCAL_SHADOWS, MAX_UNIFORM_LIGHTS } from './light-pack.mjs';
import { bindPipelineGroups23, BLEND, hasCustomRenderState, Pipelines, shaderProblem } from './pipelines.mjs';
import { AREA_LIGHTS_BIT, LOCAL_PROBES_BIT, FIXED_SUN_BIT, MULTI_CASCADE_BIT, traitBits, traitConstants, clipShadowPipe } from './pbr-include.mjs';
import { normalizeSunCascades } from './sun-shadow.mjs';
import { AOV_MODES, CLUSTER_COUNT, CLUSTER_MAX_LIGHTS, CULL_UNIFORM_BYTES, FRAME_UNIFORM_BYTES } from './shaders-core.mjs';

let hdrFrameMod = null, hdrFrameProm = null, opsMod = null, opsProm = null;
const loadHdrFrame = () => hdrFrameMod ? Promise.resolve(hdrFrameMod) : (hdrFrameProm ??= import('./hdr-frame.mjs').then((m) => (hdrFrameMod = m), (e) => { hdrFrameProm = null; throw e; }));
const ops = () => opsMod ? Promise.resolve(opsMod) : (opsProm ??= import('./renderer-ops.mjs').then((m) => (opsMod = m), (e) => { opsProm = null; throw e; }));

const LOCAL_SHADOW_SIZE = 512;
const AOV_NAMES = /* @__PURE__ */ Object.keys(AOV_MODES);
const KINDS = ['compute', 'render', 'shadow', 'pick'];
const AUTO_GPU_CULL_INSTANCES = 512;
const AUTO_GPU_CULL_TRIS = 250000;
const DDGI_TRAIT_BIT = traitBits({ DDGI: true });
const CLIP_BIT = traitBits({ CLIP: true });
const LIGHT_EXT_BIT = traitBits({ LIGHT_EXT: true });
const DIRECT_PIPE_RE = /^(p(O|C|D)(CW)?|pLine|pLineStrip|pPoint)$/;
const DIRECT_SCATTER_RE = /^pSc[OCD]$/;
const EMPTY_ARR = Object.freeze([]);
const ZPRE_MAP = { pO: 'zPreO', pOCW: 'zPreOCW', pD: 'zPreD', pDCW: 'zPreD' };

const TONE_MODES = { agx: 0, 'pbr-neutral': 1, pbrNeutral: 1, none: 2, extended: 2 };
const KNOWN_OPTIONS = /* @__PURE__ */ new Set('shadowSize sunCascades environment antialias powerPreference extraFieldMaterials msaa anisotropy ssao ssgi ssr taa shadows pbrTexSize maxExternalTextureSize compactTextures pbrLayers preserveDrawingBuffer prewarmPipelines gpu alphaMode width height onDeviceLost onDeviceRestored onDeviceLostPermanent onNeedsFrame onWarning forceBaseline gpuCull deferMaterialVariants recoveryBackoffMs maxFieldPipelines toneMapping autoExposure taau xegtao froxelFog gi pathTrace decals areaLights dof reflectionProbes ssrVndf preSkin style oceanIfft wboit preLightingHook localShadowAtlas cameraExposure contactShadows rvt atmosphere floatingOrigin swRaster timestampQueries taaMotionWeight taaJitterScale edgeSmoothing shadowRefreshMs trackVram stencil scatterSkyMap'.split(' '));

const destroyAll = (list) => { for (const x of list) x?.destroy?.(); };
const hasBlend = (l) => Boolean(l && ((l.blending && l.blending !== 'normal') || l.blend));
const PBR_BASE_RE = /^p(O|C|D)(CW)?$/;

function freePass(entry) {
  const made = entry.resources;
  if (typeof made?.destroy === 'function') made.destroy();
  else destroyAll([...(made?.buffers ?? []), ...(made?.textures ?? [])]);
}

/** Exact Float64 `prevViewProj64 * T(currOrigin64 - prevOrigin64)` narrowed to `out` (0.000 px jump across 256 m sectors). */
function rebasePrevVp(prev64, prevO, currO, out) {
  const dx = currO[0] - prevO[0], dy = currO[1] - prevO[1], dz = currO[2] - prevO[2];
  for (let i = 0; i < 12; i++) out[i] = prev64[i];
  for (let r = 0; r < 4; r++) out[12 + r] = prev64[r] * dx + prev64[4 + r] * dy + prev64[8 + r] * dz + prev64[12 + r];
  return out;
}

function makeOriginState(opts) {
  if (opts && typeof opts.update === 'function' && opts.rteOrigin64) return opts;
  const s = Number(opts?.sectorSize) > 0 ? Number(opts.sectorSize) : 256;
  const st = {
    sectorSize: s, rteOrigin64: new Float64Array(3), prevRteOrigin64: new Float64Array(3), deltaRte64: new Float64Array(3),
    rteSector: new Int32Array(3), eye64: new Float64Array(3), eyeRel32: new Float32Array(3), trueAltitudeY64: 0, epoch: 0,
    update(eye, useRte = true) {
      let ch = false;
      for (let i = 0; i < 3; i++) {
        const e = Number(eye[i] ?? 0), p = st.rteOrigin64[i], sec = useRte ? Math.floor(e / s) : 0, o = sec * s;
        st.eye64[i] = e; st.prevRteOrigin64[i] = p;
        if (o !== p) { st.rteOrigin64[i] = o; st.rteSector[i] = sec | 0; st.deltaRte64[i] = o - p; ch = true; }
        else st.deltaRte64[i] = 0;
        st.eyeRel32[i] = e - o;
      }
      st.trueAltitudeY64 = st.eye64[1];
      if (ch) st.epoch++;
      return st;
    },
    worldToRelative(p, o = new Float32Array(3)) { for (let i = 0; i < 3; i++) o[i] = (p[i] ?? 0) - st.rteOrigin64[i]; return o; },
    relativeToWorld(p, o = new Float64Array(3)) { for (let i = 0; i < 3; i++) o[i] = (p[i] ?? 0) + st.rteOrigin64[i]; return o; },
    packParticleShiftDelta(o = new Float32Array(4)) { for (let i = 0; i < 3; i++) o[i] = -st.deltaRte64[i]; o[3] = 0; return o; },
    rebasePrevViewProj(prev, o = new Float32Array(16)) { return rebasePrevVp(prev, st.prevRteOrigin64, st.rteOrigin64, o); },
  };
  return st;
}
const liveVal = (o) => (!o || o === 'off' ? null : (typeof o === 'object' ? { ...o } : true));

export class WebGpuCinemaRenderer extends SceneEdits {
  constructor(opts = {}) {
    super();
    this.swapFormat = 'bgra8unorm';
    this.width = this.height = 1;
    this.canvas = this.context = this.adapter = this.device = this.pbrBaker = null;
    this._settings = { environment: normalizeEnvironment(opts.environment), lights: [], aov: AOV_MODES.beauty, msaa: 4, anisotropy: 4, ssao: true, ssgi: true, ssr: false, taa: false, shadows: true, shadowSize: 1536, sunCascades: 2, contactShadows: false };
    this._preferredMsaa = 4;
    this._toneName = 'agx'; this._toneMode = 0; this._hdrCanvas = false; this._isMobileTbdr = false; this._isTbdr = false; this._hadLights = false;
    this._ssrVndfOpt = null;
    this.opts = {};
    this._authorSetSun = false;
    this._readOptions(opts);
    this._passes = Object.fromEntries(KINDS.map((k) => [k, new Map()])); this._passCount = 0;
    this._shadowBounds = new Map();
    this._visProviders = new Map();
    this._currentSwapView = null; this._visClearDepthFirst = false;
    this._preLightingHook = typeof opts.preLightingHook === 'function' ? opts.preLightingHook : null;
    this._clipGrids = null;
    this._lcSnap = new Float64Array(9); this._lcValid = false;
    this._dcSnap = new Float64Array(11); this._dcValid = false; this._decalsInject = null; this._pickMaskVer = -1;
    this._scSnap = new Float64Array(15); this._scValid = false;
    this._zPreNeed = []; this._shVisTmp = [];
    this._localShadowCache = [];
    this._shadowStats = { sunCulled: 0, localCulled: 0, localCacheHits: 0, localDraws: 0 };
    this._drsScale = 1.0;
    this._uploadBytesFrame = 0; this._uploadBytesTotal = 0;
    this._preSkinActive = this._preSkinMotionReq = false;
    this._motionRequests = this._prevInstanceBytes = 0;
    this._textures = this._pipes = null;
    this._rt = {}; this._bg = {}; this._hdrReady = Promise.resolve();
    this._hdri = this._hdriFallback = null; this._hdriLoad = 0; this._hdriOptions = {}; this._hdriReady = Promise.resolve(null);
    this._oceanIfft = this._oceanFallback = this._oceanMod = this._shoreMap = null; this._oceanReq = 0;
    this._nullCaches();
    this._depthFormat = opts.stencil ? 'depth24plus-stencil8' : 'depth32float';
    this._stencilActive = Boolean(opts.stencil); this._opaqueStencilMask = 0; this._clipPlanes = null;
    this._bundles = { main: null, mainDirect: null, zPre: null, shadow: [null, null, null, null], byLayer: null };
    this._camLayerMask = 1; this._activeLayerMask = 1;
    this._localShadowMasks = new Uint32Array(MAX_LOCAL_SHADOWS);
    this._hasLightExt = false; this._lightCookies = this._lightCookiesLoading = this._lightCookiesMod = null;
    this._areaLightsActive = false; this._hasAreaShadowCasters = false; this._areaLightsInject = null;
    this._localProbesActive = false; this._localProbesInject = null; this._bakingProbes = false;
    this._strands = this._strandsLoading = this._strandsMod = this._resetHistoryIds = null; this._resetPrevInstAll = false;
    this._liveTex = this._liveTexLoading = this._planarMirrors = this._selectionPass = this._selectionIds = this._selectionOpts = null;
    this._fullWarmed = false;
    this._preferDirect = false;
    this._sunShadowDirty = true; this._sunShadowInvalid = true; this._localShadowInvalid = true; this._staticSunCount = 0;
    this._lastSunMats = [new Float32Array(16), new Float32Array(16), new Float32Array(16), new Float32Array(16)];
    this._lastSunMat0 = this._lastSunMats[0]; this._lastSunMat1 = this._lastSunMats[1]; this._lastSunDir = new Float32Array(3);
    this._lastShadowVer = -1; this._lastShadowSize = 0; this._depthInDv = false;
    this._rttDepths = [];
    this._enabledFeatures = [];
    this._depthRequests = 0; this._hasDepth = false; this._lastDepthW = 0; this._lastDepthH = 0; this._taaReset = true; this._taaIndex = 0;
    this._time = this._prevTime = this._inFlight = 0; this._benchmarking = false; this._camera = this._lastPose = this._lastSubmitDone = null;
    this._uncapturedErrors = 0; this._lastUncapturedError = null; this._detachDeviceError = null;
    this._live = { gi: null, vsm: null, rvt: null, planetAtmo: null, oceanIfft: null, shoreMap: null, preSkin: null, selection: null, ext: new Map() };
    this._sceneOwned = new Set();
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
    this._bloomTmp = this._blurTmp = null;
    this._view = new Float32Array(16); this._projection = new Float32Array(16);
    this._viewProj = new Float32Array(16); this._steadyViewProj = new Float32Array(16); this._prevViewProj = null; this._invViewProj = new Float32Array(16);
    this._v64 = new Float64Array(16); this._vp64 = new Float64Array(16); this._prevViewProj64 = null;
    this._resetOrigin(opts.floatingOrigin);
    this._trueAltitudeY64 = 0; this._particleShiftDelta = new Float32Array(4);
    this._worldPasses = null; this._worldPassesProm = null; this._oceanDebugFn = null;
    this._sunMatrices = [new Float32Array(16), new Float32Array(16), new Float32Array(16), new Float32Array(16)];
    this._sunPlanes = [new Float32Array(24), new Float32Array(24), new Float32Array(24), new Float32Array(24)];
    this._activeSunCascades = this._settings.sunCascades;
    this._frustum = new Float32Array(24);
    this._times = new FrameTimes(); this._readingBack = this._aside = this._shareRttShadows = false; this._asideExclude = this._part = null;
    this._vramLedger = null;
    this._counts = { cpuSubmitMs: 0, drawCalls: 0, triangles: 0, culledInstances: 0 };
    this._cacheRegistry = new Set();
  }

  _readOptions(opts) {
    warnUnknownKeys(Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== undefined)), KNOWN_OPTIONS, 'WebGPU renderer options');
    const s = this._settings;
    this.opts = { ...this.opts, ...opts };
    for (const k of ['ssao', 'ssgi', 'ssr', 'taa', 'shadows', 'contactShadows']) if (opts[k] !== undefined) s[k] = Boolean(opts[k]);
    if (opts.ssrVndf !== undefined) {
      if (opts.ssrVndf && opts.ssrVndf !== 'off') {
        this._ssrVndfOpt = typeof opts.ssrVndf === 'object' ? { ...opts.ssrVndf } : {};
        if (opts.ssr !== false) s.ssr = true;
      } else {
        this._ssrVndfOpt = null;
      }
    }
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
    if (opts.anisotropy !== undefined) s.anisotropy = normalizeAnisotropy(opts.anisotropy);
    if (opts.shadowSize > 0) s.shadowSize = Number(opts.shadowSize);
    if (opts.sunCascades !== undefined) s.sunCascades = normalizeSunCascades(opts.sunCascades);
    if (opts.environment != null) {
      s.environment = normalizeEnvironment(opts.environment);
      this._authorSetSun = hasExplicitSun(opts.environment);
    }
  }

  capabilities() {
    return opsMod ? opsMod.buildCapabilitiesOp(this, AOV_NAMES, MAX_CLUSTER_LIGHTS) : { backend: 'webgpu', externalTextures: true, reflectionProbes: true, zBinning: false, preSkinning: false };
  }

  get frameIndex() { return this._frame; }
  get environment() { return this._settings.environment; }
  get shadowsEnabled() { return Boolean(this._settings.shadows); }
  get ddgiEnabled() { return Boolean(this._worldPasses?.ddgiActive); }
  _anyMat(fn, w = this._world) {
    if (w?.bySource) for (const me of w.bySource.values()) if ((me.users > 0 || me.declared) && fn(me.look)) return true;
    return false;
  }
  _hasClip(w = this._world) { return Boolean(this._clipPlanes?.length || this._anyMat((l) => l?.clipPlanes?.length, w)); }
  get hasClipPlanes() { return Boolean((this._world?.traits & CLIP_BIT) || this._hasClip()); }
  get stencilActive() { return this._stencilActive; }
  get depthFormat() { return this._depthFormat; }
  getDdgiWgsl() { return this._pipes?.ddgiWgsl || ''; }
  getLightmapInjector() { return this._pipes?._lmInject ?? opsMod?.injectLightmapWgsl ?? null; }
  get aovMode() { return this._settings.aov; }
  get opaqueVersion() { return this._world?.shadowVersion ?? 0; }
  get activeSunCascades() { return this._activeSunCascades; }
  getSunCascades() { return this._settings.sunCascades; }
  setSunCascades(count) {
    const next = normalizeSunCascades(count);
    if (next === this._settings.sunCascades) return next;
    this._settings.sunCascades = next;
    this.opts.sunCascades = next;
    if (this.device && !this.disposed && !this.deviceLost) {
      const DEPTH = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      const sz = this._settings.shadows ? this._shadowSize : 1;
      this._sunShadow?.destroy?.();
      this._sunShadow = this._texture(sz, sz, 'depth16unorm', DEPTH, 1, next, 'sun-shadow-map');
      this._sunSlices = this._slices(this._sunShadow, next);
      this._bakedLandscape = null; this._bakedLandscapeView = null;
      this._bind();
      if (this._world) this._world.traits = this._computeSceneTraits(this._world);
      this.invalidateSunShadow();
    }
    return next;
  }
  get localShadowCount() { return this._localShadows; }
  get drsScale() { return this._drsScale; }
  getDrsScale() { return this._drsScale; }
  setDrsScale(scale, _internal = false) {
    const next = Number.isFinite(Number(scale)) ? clamp(Number(scale), 0.5, 1.0) : 1.0;
    if (!_internal && this._ext) this._ext._taauOwnsDrs = false;
    if (Math.abs(next - this._drsScale) < 1e-4) return this._drsScale;
    this._drsScale = next;
    this._taaReset = true;
    this._hasDepth = false;
    this._lastDepthW = this._lastDepthH = 0;
    if (next < 0.999) this._ensureOptionalTargets(true);
    return this._drsScale;
  }
  _tsWrites(name) { return name && this._tsProf ? this._tsProf.passWrites(name) : null; }
  getFloatingOrigin() { return this._floatingOrigin; }
  getWorldSubsystems() {
    return this._worldPasses?.getState() ?? { ddgi: null, vsm: null, rvt: null, planetAtmo: null, ddgiActive: false, vsmActive: false, rvtActive: false, planetAtmoActive: false };
  }
  _resetOrigin(cfg) {
    const f = (this._floatingOrigin = makeOriginState(cfg));
    this._rteOrigin = f.rteOrigin64; this._prevRteOrigin = f.prevRteOrigin64; this._deltaRte = f.deltaRte64; this._eye64 = f.eye64;
    this._rteActive = this._rteShifted = false;
  }
  getMainSceneBindGroupLayout() { return this._pipes?.layouts.mainScene ?? null; }
  getMainSceneBindGroup() { return this._bg.mainScene ?? null; }
  getFrameBuffer() { return this._frameBuffer ?? null; }
  getMsaaCount() { return this._settings.msaa; }
  getAnisotropy() { return this._settings.anisotropy; }
  setAnisotropy(level) {
    const next = normalizeAnisotropy(level);
    if (this._settings.anisotropy === next) return next;
    this._settings.anisotropy = next;
    this.opts.anisotropy = next;
    if (this.device && !this.disposed && !this.deviceLost && this._sRep) {
      this._sRep = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: next });
      if (this._oceanFallback) this._oceanFallback.anisoSmp = this._sRep;
      this._oceanIfft?.setAnisotropy?.(next);
      this._bind();
      this._invalidateBundles();
      this.opts.onNeedsFrame?.();
    }
    return next;
  }
  requestDepthResolve(enable = true) {
    this._depthRequests = Math.max(0, this._depthRequests + (enable ? 1 : -1));
    if (this._depthRequests > 0 && this._settings.msaa > 1) {
      this._ensureOptionalTargets(false);
      this._pipes?.start?.(['dRes']);
    }
  }
  requestMotionVectors(enable = true) { opsMod ? opsMod.runRequestMotionVectorsOp(this, enable) : (this._motionRequests = Math.max(0, this._motionRequests + (enable ? 1 : -1))); }
  getResolvedDepthView() { const d1 = this._rt.dDepthV ?? this._rt.dv; return (this._depthInDv && this._settings.msaa === 1 && d1) || this._rt.odv || (this._settings.msaa === 1 ? d1 ?? null : null); }
  getPrevViewProj() { return this._prevViewProj ?? this._steadyViewProj; }
  hasValidPrevDepth() { return Boolean(!this._aside && this._hasDepth && (this._rt.odv || (this._settings.msaa === 1 && this._rt.dv))); }
  isSunShadowDirty() { return Boolean(this._sunShadowDirty); }
  invalidateSunShadow() { this._sunShadowInvalid = true; this._localShadowInvalid = true; this._staticSunCount = 0; for (const c of this._localShadowCache) if (c) c.valid = false; }
  resetTAA() { this._taaReset = true; this._ext?.resetHistory?.(); }
  flushPendingPositions() { this._world?.flushPendingPositions?.(); }

  _computeSimpleFlags(world = this._world) {
    const simpleMat = world ? world.hasSimpleMaterials() : true;
    const noLocSh = this._localShadows === 0 && !this._hasAreaShadowCasters && !this._settings.lights.some((l) => l?.castShadow);
    return (simpleMat ? 1 : 0) | (this._toneMode === 0 ? 2 : 0) | (noLocSh ? 4 : 0);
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

  setToneMapping(mode = 'agx') { return opsMod ? opsMod.setToneMappingOp(this, mode, TONE_MODES, KINDS) : (mode in TONE_MODES ? (this._toneName = mode, this._toneMode = TONE_MODES[mode], true) : false); }

  _activeVisProviders() {
    return this._visProviders.size ? [...this._visProviders.values()].filter((p) => (p.isActive ? p.isActive() : p.enabled ? p.enabled() : true)) : EMPTY_ARR;
  }

  registerVisBufferProvider(provider) { return opsMod.registerVisBufferProviderOp(this, provider); }
  unregisterVisBufferProvider(id) { opsMod?.unregisterVisBufferProviderOp(this, id); }
  getFrameGraphTargets() { const t = opsMod ? opsMod.getFrameGraphTargetsOp(this) : null; if (t) { t.depthFormat = this._depthFormat; if (this._stencilActive) t.resolvedDepthView = this.getResolvedDepthView(); } return t; }
  _configureCanvas() { opsMod.configureCanvasOp(this); }

  _reportWarning(code, message, error = null) {
    if (typeof this.opts.onWarning === 'function') this.opts.onWarning({ code, message, error });
    else console.warn(`[Gelatin] (${code}) ${message}`);
  }
  _op(fn, ...a) { return this.disposed ? Promise.resolve(null) : ops().then((m) => m[fn](this, ...a)); }
  _extOp(name, arg) { return this._op('runExtOp', name, arg); }
  _deferredExt(name, arg) { return this._op('runDeferredExt', name, arg, warnOnce); }
  _worldOp(fn, val, ...args) {
    if (this.disposed || ((!val || val === 'off') && !this._worldPasses && !this._worldPassesProm)) return Promise.resolve(null);
    let p = this._worldPassesProm;
    if (!p) {
      p = import('./world-passes.mjs').then(
        (m) => (this.disposed || this._worldPassesProm !== p ? null : (this._worldPasses = this._registerCache(new m.HugeWorldPasses(this)))),
        (e) => { if (this._worldPassesProm === p) this._worldPassesProm = null; this._reportWarning('world-passes-load-failed', e?.message ?? String(e), e); throw e; },
      );
      this._worldPassesProm = p;
    }
    return p.then((w) => (this._worldPassesProm === p ? (w?.[fn]?.(val, ...args) ?? null) : null));
  }
  _syncDdgiState() {
    if (this._world && this._pipes) {
      this._world.traits = this._worldPasses?.ddgiActive ? (this._world.traits | DDGI_TRAIT_BIT) : (this._world.traits & ~DDGI_TRAIT_BIT);
      this._pipes.traits = this._world.traits;
    }
    this._bind();
    for (const c of [...this._passes.render.values()]) c.desc?.onDdgiChanged?.();
    this.opts.onNeedsFrame?.();
  }
  setTAAU(o) { return this._extOp('taau', o); }
  setXeGTAO(o) { return this._extOp('xegtao', o); }
  setFroxelFog(o) { return this._extOp('froxelFog', o); }
  setDecals(o) { this._sceneOwned.delete('decals'); return this._extOp('decals', o); }
  setAreaLights(o) { this._sceneOwned.delete('areaLights'); return this._extOp('areaLights', o); }
  _syncAreaLightsState(mod = null) { return this._op('syncAreaLightsStateOp', mod); }
  setDoF(o) { return this._extOp('dof', o); }
  setAutoExposure(o) { return this._extOp('autoExposure', o); }
  setReflectionProbes(o) { return this._extOp('reflectionProbes', o); }
  bakeReflectionProbes(ids = null) { return this._op('runBakeReflectionProbes', ids); }
  updateMeshVertices(ref, patch, opts = {}) { return opsMod ? opsMod.runUpdateMeshVertices(this, ref, patch, opts) : false; }
  drawPoints(pointsOrOpts, opts = {}) { this._ensureWorld(); return opsMod ? opsMod.runDrawPoints(this, pointsOrOpts, opts) : null; }
  addSprite(id, opts = {}) { this._ensureWorld(); return opsMod ? opsMod.runAddSprite(this, id, opts) : null; }
  setClipPlanes(planes) { const res = opsMod ? opsMod.runSetClipPlanes(this, planes) : null; this.invalidateSunShadow(); return res; }
  renderToCubemap(position, time = this._time, opts = {}) { return opsMod ? opsMod.runRenderToCubemap(this, position, time, opts) : null; }
  setCameraLayerMask(mask = 1) { return (this._camLayerMask = mask == null ? 1 : (mask >>> 0)); }
  getCameraLayerMask() { return this._camLayerMask; }
  createExternalTexture(src, opts) { return this._op('runCreateExternalTexture', src, opts); }
  updateTexture(target, slot) { return this.disposed ? Promise.resolve(false) : ops().then((m) => m.runUpdateTexture(this, target, slot)); }
  createPlanarReflection(opts) { return this._op('runCreatePlanarReflection', opts); }
  addPlanarMirror(id, opts) { this._ensureWorld(); return this._op('runAddPlanarMirror', id, opts); }
  setSelection(ids, opts) { return this._op('runSetSelection', ids, opts); }
  setStyle(o) { this._sceneOwned.delete('style'); return this._extOp('style', o); }
  setGI(mode, opts) {
    if (mode === 'ddgi' || mode === true || mode?.mode === 'ddgi') {
      this._live.gi = { mode: typeof mode === 'object' ? { ...mode } : mode, opts: opts ? { ...opts } : undefined };
      this._live.ext.delete('gi');
      return this._worldOp('setGI', mode, opts);
    }
    this._live.gi = null;
    if (mode === 'off' || !mode) { this._live.ext.delete('gi'); return this._worldOp('setGI', 'off'); }
    return this._deferredExt('gi', mode);
  }
  _wSet(lk, fn, o) { this._live[lk] = liveVal(o); return this._worldOp(fn, o); }
  setVsm(o = true) { return this._wSet('vsm', 'setVsm', o); }
  setRvt(o = true) { return this._wSet('rvt', 'setRvt', o); }
  setPlanetAtmosphere(o = true) { return this._wSet('planetAtmo', 'setPlanetAtmosphere', o); }
  setPreSkin(o = true) { this._live.preSkin = !o ? null : liveVal(o); return this.disposed ? Promise.resolve(null) : ops().then((m) => m.runSetPreSkin(this, o)); }
  renderPathTraced(camera, opts = {}) { return this._extOp('pathTrace', { camera, opts }); }

  /** Enable, hot-update, or disable the live 3-cascade 256^2 JONSWAP/TMA GPU iFFT ocean simulation. */
  setOceanIfft(opts) { this._live.oceanIfft = !opts ? null : liveVal(opts); return ops().then((m) => m.runSetOceanIfft(this, opts, loadHdrFrame)); }
  /** Bake a 512x512 rgba16float coastal bathymetry + Euclidean shore SDF texture for iFFT shoaling & surf. */
  bakeShoreBathymetry(source, opts = {}) { this._live.shoreMap = !source ? null : { source, opts: opts ? { ...opts } : {} }; return ops().then((m) => m.runBakeShore(this, source, opts)); }
  /** Return the currently bound top-down scatter sky-visibility map, or `null`. */
  getScatterSkyMap() { return this._scatterSkyMap ?? null; }
  /** Bind, replace, or clear (`null`) the opt-in top-down sky-visibility map for scattered layers. */
  setScatterSkyMap(map) { this._sceneOwned.delete('scatterSkyMap'); return this._op('runSetScatterSkyMap', map); }
  /** Lazily bake a top-down sky-visibility map from the current scene's solid occluders and bind it to scattered layers. */
  bakeScatterSkyMap(opts = {}) { this._sceneOwned.delete('scatterSkyMap'); return this._op('runBakeScatterSkyMap', opts); }

  /** Expose live iFFT ocean GPU texture views & zero-stall CPU spectrum preview sampler for debug PiP HUDs. */
  getOceanDebugViews() { return this._oceanDebugFn?.() ?? null; }

  /** Register a GPU cache/subsystem in the unified dirty/rebuild/dispose lifecycle registry. */
  _registerCache(entry) { this._cacheRegistry.add(entry); return entry; }
  _invalidateBundles() {
    this._bundles.main = this._bundles.mainDirect = this._bundles.zPre = null;
    for (let k = 0; k < this._bundles.shadow.length; k++) this._bundles.shadow[k] = null;
    this._bundles.byLayer?.clear();
  }
  _nullCaches() {
    this._skyBaker = this._skyLoading = this._culler = this._cullerLoading = this._ribbons = this._ribbonsLoading
      = this._pointCloud = this._sprites = this._pointCloudLoading = this._ext = this._extLoading
      = this._worldPasses = this._worldPassesProm = this._preSkin = this._preSkinLoading = this._motionPass = this._motionPassLoading
      = this._ssss = this._ssssLoading = this._ssrVndfPass = this._ssrVndfLoading = this._tsProf
      = this._lightCookies = this._lightCookiesLoading = this._liveTexLoading = this._selectionPass = this._scatterSkyGpu = null;
  }
  _destroyCaches() {
    this._invalidateBundles();
    this._areaLightsActive = this._hasAreaShadowCasters = this._localProbesActive = this._scatterSkyActive = false;
    for (const c of this._cacheRegistry) { try { c?.destroy?.(); } catch { /* gone with device */ } }
    this._cacheRegistry.clear();
    this._nullCaches();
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

  init(canvas, opts = {}) { return ops().then((m) => m.runInitOp(this, canvas, opts)); }

  _openDevice() { return ops().then((m) => m.openGpuDevice(this)); }

  _stillWanted() { if (this.disposed) throw new Error('[Gelatin] The renderer was disposed while it was starting.'); }

  /** Everything that lives on the graphics card and does not depend on the scene. Defers heavy pipelines & PBR baking until needed! */
  _boot() { return ops().then((m) => m.bootRendererOp(this, loadHdrFrame, TEXTURE_SLOTS)); }

  _makeWorld(scene) {
    return new GpuScene(scene, {
      rteOrigin: this._rteOrigin,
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

  /** Exponential-backoff TDR / device-loss recovery delegated to lazy renderer-ops.mjs. */
  _recover() { return ops().then((m) => m.runRecover(this, KINDS)); }

  // --- settings ---

  setEnvironment(env = {}) {
    if (hasExplicitSun(env)) this._authorSetSun = true;
    this._applyEnvironment(normalizeEnvironment(env, this._settings.environment));
  }

  _applyEnvironment(env) {
    const prev = this._settings.environment, before = prev.hdri;
    let next = env;
    if (next.hdri === before && this._hdri?.extractedSun && !this._authorSetSun
      && (next.hdriRotation !== prev.hdriRotation || next.hdriIntensity !== prev.hdriIntensity)) {
      next = applyExtractedHdriSun(next, this._hdri.extractedSun);
      this._sunShadowInvalid = true; this._staticSunCount = 0;
    }
    this._settings.environment = next;
    if (next.hdri !== before) { this._hdriOptions = {}; this._loadHdri(); }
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

  _activeTrimPipes(forceHdr = false) { return opsMod ? opsMod.activeTrimPipesOp(this, forceHdr, PBR_BASE_RE, DIRECT_SCATTER_RE) : []; }

  _loadHdri() {
    const source = this._settings.environment.hdri, turn = ++this._hdriLoad, device = this.device;
    if (!this._textures || !source) {
      if (this._hdri) { this._hdri.destroy(); this._hdri = null; this._taaReset = true; this._bind(); }
      return (this._hdriReady = Promise.resolve(null));
    }
    return (this._hdriReady = ops().then((m) => m.runLoadHdri(this, source, turn, device, traitBits({ HDRI: true }))));
  }
  whenHdriReady() { return this._hdriReady; }

  _makePipes(layouts = null) {
    const p = new Pipelines(this.device, {
      msaa: this._settings.msaa, swapFormat: this.swapFormat, depthFormat: this._depthFormat, layouts, maxFieldPipelines: this.opts.maxFieldPipelines ?? 64,
      onReady: () => { this._invalidateBundles(); if (this._staticSunCount === 0) this._sunShadowInvalid = true; this.opts.onNeedsFrame?.(); },
    });
    if (this.opts.deferMaterialVariants) p.deferMaterials({
      live: () => this._pipes === p && !this.disposed && !this.deviceLost,
      resumed: () => this._materialVariantsResumed,
      onReady: () => this.opts.onNeedsFrame?.(),
    });
    if (opsMod?.injectLightmapWgsl) p.setLightmapInjector(opsMod.injectLightmapWgsl);
    if (this._lightCookiesMod?.injectLightExtWgsl) p.setLightExtInjector(this._lightCookiesMod.injectLightExtWgsl);
    if (this._areaLightsInject) p.setAreaLightInjector(this._areaLightsInject);
    if (this._localProbesInject) p.setLocalProbeInjector(this._localProbesInject);
    if (this._strandsMod?.injectSunVisWgsl) { p.setSunVisInjector(this._strandsMod.injectSunVisWgsl); if (this._strands?.hasDomCasters) p.setSunVisActive(true); }
    if (this._settings.contactShadows && this._settings.aov === 0 && this._settings.environment.sunIntensity > 1e-4) p.setContactShadowActive(true);
    if (this._decalsInject) { p.setDecalsInjector(this._decalsInject); if (this._ext?.hasActiveDecals) p.setDecalsActive(true); }
    if (this._scatterSkyInject) { p.setScatterSkyInjector(this._scatterSkyInject); if (this._scatterSkyActive) p.setScatterSkyActive(true); }
    return p;
  }

  _rebuildForMsaa(nextMsaa) { opsMod?.rebuildForMsaaOp(this, nextMsaa, KINDS); }
  setMsaaCount(count) { return opsMod ? opsMod.setMsaaCountOp(this, count, KINDS) : (this._settings.msaa = count >= 2 ? 4 : 1); }
  getLastSubmissionPromise() { return this._lastSubmitDone ?? Promise.resolve(); }

  _hdr(fn, ...a) { return hdrFrameMod ? hdrFrameMod[fn](this, ...a) : loadHdrFrame().then((m) => m[fn](this, ...a)); }

  _worldHasSsss(w = this._world) { return this._anyMat((l) => l?.ssss, w); }
  _worldNeedsStencil() {
    if (this.opts.stencil || this._anyMat((l) => l?.stencil || l?.ssss)) return true;
    for (const c of this._passes.render.values()) if (!c.broken && c.desc?.stencil) return true;
    return false;
  }

  _ensureStencilFormat(want) {
    const on = Boolean(want);
    if (this._stencilActive === on) return false;
    this._stencilActive = on; this._depthFormat = on ? 'depth24plus-stencil8' : 'depth32float';
    if (!this.device || this.deviceLost || this.disposed) return true;
    if (opsMod) opsMod.rebuildForStencilOp(this, KINDS);
    else this._hdr('rebuildForStencil', KINDS);
    return true;
  }

  _wantSsrVndf() { return Boolean(this._ssrVndfOpt && this._settings.ssr); }
  _wantSurfaceGbuf() { return Boolean(this._settings.ssr || this._wantSsrVndf() || this._ext?.state?.reflectionProbes?.pool?.count > 0); }
  _syncGbufState() {
    const want = this._wantSurfaceGbuf();
    if (this._pipes && this._pipes._gbufActive !== want) { this._pipes.setGbufActive(want); this._invalidateBundles(); }
    if (!this._wantSsrVndf() && this._ssrVndfPass) {
      try { this._ssrVndfPass.destroy?.(); } catch { /* gone */ }
      this._cacheRegistry.delete(this._ssrVndfPass);
      this._ssrVndfPass = null;
    }
    return want;
  }

  _setPost(name, on) {
    const enabled = Boolean(on);
    this._settings[name] = enabled;
    if (name === 'taa') {
      if (this._world) this._world.motionActive = this._motionRequests > 0 || enabled;
      if (enabled && this._settings.msaa > 1) this._rebuildForMsaa(1);
    }
    if (name === 'ssr') {
      this._syncGbufState();
      if (!enabled && this._pipes) { this._ensureOptionalTargets(); this._bind(); }
    }
    if (name === 'contactShadows' && !enabled && this._pipes) {
      this._pipes.setContactShadowActive?.(false);
      if (this._world) this._world._contactShadowActive = false;
      this._invalidateBundles();
    }
    const post = !enabled || !this._pipes ? Promise.resolve() : this._hdr('runSetPost', name);
    return this._rebuildReady ? this._rebuildReady.then(() => post) : post;
  }
  _has(name) {
    if (!this._settings[name] || this._settings.aov !== 0) return false;
    if (name === 'ssr' && this._wantSsrVndf()) return Boolean(!this._aside && this._ssrVndfPass && !this._ssrVndfPass.disposed);
    return this._pipes.use(name) !== null;
  }
  setTAA(enabled) { return this._setPost('taa', enabled); }
  setSSR(enabled, strength) {
    if (strength !== undefined) this.setEnvironment({ ssrStrength: strength });
    return this._setPost('ssr', enabled);
  }

  setLights(lights) {
    super.setLights(lights);
    if (this.lightCount > MAX_UNIFORM_LIGHTS) this._pipes?.start(['cl', 'zPreO', 'zPreOCW', 'zPreD']);
  }

  setAOVMode(mode) { return opsMod ? opsMod.setAOVModeOp(this, mode, aovName, AOV_MODES) : false; }

  // --- lazy GPU helper chunks (sky cubemap, instance culler, ribbon lines) ---

  _loadOp(k, lk, fn) { return this[k] || this.disposed || this.deviceLost || !this.device || !this._pipes ? Promise.resolve() : (this[lk] ??= ops().then((m) => m[fn](this))); }
  _ensureSkyBaker() { this._loadOp('_skyBaker', '_skyLoading', 'loadSkyBakerOp'); }
  _ensureCuller() { this._loadOp('_culler', '_cullerLoading', 'loadCullerOp'); }
  _ensureRibbons() { return this._loadOp('_ribbons', '_ribbonsLoading', 'loadRibbonsOp'); }
  _ensurePoints() { return this._loadOp('_pointCloud', '_pointCloudLoading', 'loadPointCloudOp'); }

  // --- the scene ---

  _computeSceneTraits(w, e = this._settings.environment, s = this._settings, hdri = Boolean(this._hdri?.isActive || e.hdri), shadow = s.shadows ? e.shadowStrength : 0, clip = this._hasClip(w)) {
    const st = e.preset === 'studio';
    const fixedSun = Boolean(e.shadowBounds && (e.shadowBounds.focus?.[2] > 0 || e.shadowBounds.landscape));
    const multiCascade = Boolean(s.sunCascades > 2 && !e.shadowBounds);
    return ((w?.traits ?? 0) & ~(CLIP_BIT | LIGHT_EXT_BIT | FIXED_SUN_BIT | MULTI_CASCADE_BIT | AREA_LIGHTS_BIT | LOCAL_PROBES_BIT)) | (clip ? CLIP_BIT : 0) | (this._hasLightExt && this._lightCookies?.hasActive ? LIGHT_EXT_BIT : 0) | (fixedSun ? FIXED_SUN_BIT : 0) | (multiCascade ? MULTI_CASCADE_BIT : 0) | (this._areaLightsActive ? AREA_LIGHTS_BIT : 0) | (this._localProbesActive ? LOCAL_PROBES_BIT : 0) | (st ? 1 : 2) | (st && e.softboxes.some((b) => b?.intensity > 0) ? 4 : 0)
      | (hdri ? 8 : 0) | (e.cloudCoverage > 0 ? 16 : 0) | (e.fogDensity > 0 ? 32 : 0) | (shadow > 0 ? 64 : 0) | (s.lights.length > 0 ? 128 : 0)
      | (s.lights.length > MAX_UNIFORM_LIGHTS ? 256 : 0) | (this._localShadows > 0 || this._hasAreaShadowCasters || s.lights.some((l) => l?.castShadow) ? 512 : 0) | (s.aov !== 0 ? 1024 : 0) | (this._worldPasses?.ddgiActive ? DDGI_TRAIT_BIT : 0);
  }

  _hasHdrRenderPass() {
    for (const p of this._passes.render.values()) if (!p.broken && !p.supportsDirect) return true;
    for (const p of this._passes.compute.values()) if (!p.broken && !p.supportsDirect && (p.stage === 'postOpaque' || p.stage === 'postProcess' || p.needsOpaqueColor || p.needsVelocity)) return true;
    return false;
  }

  _wantHdr(checkBloom = true) {
    const s = this._settings, e = s.environment;
    const visNeedsHdr = this._visProviders.size > 0 && (s.msaa > 1 || this._activeVisProviders().some((p) => !p.supportsDirectSwapchain));
    return Boolean(
      s.ssao || s.ssgi || s.ssr || this._wantSsrVndf() || s.taa || (s.contactShadows && e.sunIntensity > 1e-4) || this.opts?.edgeSmoothing || (checkBloom && e.bloomStrength > 0.001)
      || s.aov !== 0 || this._hasHdrRenderPass() || visNeedsHdr || this._drsScale < 0.999
      || this._preLightingHook || this._motionRequests > 0 || this._ext?.needsHdr || this._oceanIfft || this._worldPasses?.vsmActive || this._worldPasses?.rvtActive || Boolean(this._selectionIds?.size) || this._worldHasSsss() || Boolean(this._strands?.hasActive) || (this._preSkinActive && Boolean(this._world?.skinned?.length))
    );
  }

  _canUseDirectPath(lists, custom, opts, viewport) {
    if (this._wantHdr() || (this._stencilActive && this._settings.msaa > 1)) return false;
    if (custom.some((c) => c.stage !== 'postOpaque' || !c.supportsDirect) || opts.targetTexture !== undefined || viewport || opts.clear === false) return false;
    if (!lists || lists.water.length || lists.glass.length || lists.blend.length || lists.wboit?.length) return false;
    if (lists.overlay?.some((it) => hasBlend(it.r?.material?.look))) return false;
    for (const sc of this._world.scatter) if (sc.uniformGroup || !DIRECT_SCATTER_RE.test(sc.pipe)) return false;
    for (const it of lists.main) if (it.sk || it.uniforms || it.back || hasBlend(it.r?.material?.look) || !DIRECT_PIPE_RE.test(it.pipe)) return false;
    return true;
  }

  /** Show `input`. Computes traits BEFORE compiling `pO`/`sky` so frame 0 compiles each ONCE! */
  setScene(input) {
    if (this.disposed) throw new Error('setScene after dispose');
    if (!this.initialized && !this._world && !this.deviceLost) throw new Error('setScene before init');
    const args = { asScene, normalizeEnvironment, loadHdrFrame, DIRECT_PIPE_RE, DIRECT_SCATTER_RE, ZPRE_MAP, MAX_UNIFORM_LIGHTS };
    return opsMod ? opsMod.runSetSceneOp(this, input, args) : ops().then((m) => m.runSetSceneOp(this, input, args));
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
    all.catch((e) => { if (!this.disposed && !this.deviceLost) console.error('[Gelatin] A part of the scene could not be prepared:', e); });
    return all;
  }

  whenTexturesReady() { return this._recovery ? this._recovery.then(() => this.whenTexturesReady()) : this._loaded(); }
  whenReady() { return this.whenTexturesReady(); }
  resumeMaterialVariants() {
    if (!this.opts.deferMaterialVariants || this._materialVariantsResumed || this.disposed) return;
    this._materialVariantsResumed = true;
    this.opts.onNeedsFrame?.();
  }
  _loaded() { return ops().then((m) => m.runWhenLoaded(this)); }
  getLoadErrors() {
    if (this.initialized) this._sync();
    return this._textures ? [...this._textures.errors] : [];
  }

  // Override SceneEdits helpers so calling addObject/etc. right after init() before setScene() lazily initializes empty world.
  addObject(object) { this._ensureWorld(); const ok = super.addObject(object); if (ok) this._syncSimpleFlags(); return ok; }
  removeObject(ref) { const ok = super.removeObject(ref); if (ok) { this._syncSimpleFlags(); opsMod?.maybeAutoCompactOp?.(this); } return ok; }
  compactMemory(opts = null) { return opsMod ? opsMod.runCompactMemoryOp(this, opts) : { compacted: false, freedBytes: 0, freedMB: 0 }; }
  updateMaterial(ref, patch) { const ok = super.updateMaterial(ref, patch); if (ok) this._syncSimpleFlags(); return ok; }
  updateScatter(id, packedSubArray, recordOffset = 0) { return opsMod ? opsMod.runUpdateScatter(this._world, id, packedSubArray, recordOffset, warnOnce) : false; }
  setMaterialTextures(ref, viewsMap) { return opsMod ? opsMod.runSetMaterialTextures(this._world, ref, viewsMap, warnOnce) : false; }
  addStrands(id, desc) { return ops().then((m) => m.runAddStrands(this, id, desc)); }
  updateStrands(id, patch) { return this._strands && opsMod ? opsMod.runUpdateStrands(this, id, patch) : ops().then((m) => m.runUpdateStrands(this, id, patch)); }
  removeStrands(id) { return this._strands && opsMod ? opsMod.runRemoveStrands(this, id) : ops().then((m) => m.runRemoveStrands(this, id)); }
  setStrandBuffers(id, cur, prev = null, opts = null) { return this._strands && opsMod ? Promise.resolve(opsMod.runSetStrandBuffers(this, id, cur, prev, opts)) : ops().then((m) => m.runSetStrandBuffers(this, id, cur, prev, opts)); }
  resetHistory(id = null) {
    if (this.disposed) return false;
    if (opsMod) return opsMod.runResetHistory(this, id);
    if (id == null) { this._resetPrevInstAll = true; this._resetHistoryIds?.clear?.(); }
    else (this._resetHistoryIds ??= new Set()).add(String(id));
    return true;
  }
  _getGroup3Bg() { return opsMod ? opsMod.getGroup3BgOp(this, LIGHT_EXT_BIT) : (this._bg.lightExt && (this._pipes?.traits & LIGHT_EXT_BIT) ? this._bg.lightExt : null); }
  _getGroup3ForLayout(layout, opts = null) {
    if (!layout || !this._pipes) return null;
    if (opsMod) return opsMod.getGroup3ForLayoutOp(this, layout, opts);
    if (layout === this._pipes.layouts.lightExt) {
      if (this._lightCookies?.disposed) return this._pipes.rememberGroup3(layout, null);
      const cur = this._lightCookies?.getBindGroup?.() ?? this._bg?.lightExt ?? null;
      return cur ? this._pipes.rememberGroup3(layout, cur) : this._pipes.getCachedGroup3(layout);
    }
    return this._pipes.getCachedGroup3(layout);
  }
  getDecalState() {
    if (!this._pipes?._decalsActive || !this._decalsInject || !this._ext?.hasActiveDecals) return null;
    const group3Layout = this._pipes.ensureGroup3Layout(32);
    const group3Bg = this._getGroup3ForLayout(group3Layout);
    if (!group3Bg) return null;
    return {
      active: true,
      inject: this._decalsInject,
      emptyLayout: this._pipes.layouts.empty,
      group3Layout,
      emptyBg: this._bg?.empty ?? null,
      group3Bg,
    };
  }
  bindPassGroups23(pass, pipe, g2Bg = null) {
    return bindPipelineGroups23(pass, this._pipes, pipe, g2Bg, this._bg?.empty ?? null, (l) => this._getGroup3ForLayout(l));
  }
  tagPipeline(pipe, layout) { return this._pipes?.tagPipeline?.(pipe, layout) ?? pipe; }

  registerShadowBounds(id, getBounds) { this._shadowBounds.set(id, getBounds); this.invalidateSunShadow(); }
  unregisterShadowBounds(id) { this._shadowBounds.delete(id); this.invalidateSunShadow(); }

  // --- targets and bind groups (deferred allocation for optional post-FX!) ---

  _buffer(size, usage, data, label = '') {
    const b = this.device.createBuffer({ ...(label ? { label } : {}), size: Math.max(4, Math.ceil(size / 4) * 4), usage });
    if (data) { this.device.queue.writeBuffer(b, 0, data); this._uploadBytesTotal += data.byteLength; }
    return b;
  }
  _texture(w, h, format, usage, sampleCount = 1, layers = 1, label = '') { return this.device.createTexture({ ...(label ? { label } : {}), size: [w, h, layers], format, sampleCount, usage }); }
  _group(layout, resources) {
    return this.device.createBindGroup({ layout, entries: resources.map((r, i) => (Array.isArray(r) ? { binding: r[0], resource: r[1] } : { binding: i, resource: r })) });
  }
  _slices(texture, n) { return Array.from({ length: n }, (_, k) => texture.createView({ dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 })); }

  _target(name, w, h, format, usage, samples = 1) {
    const t = this._texture(w, h, format, usage, samples, 1, `rt:${name}`);
    this._rt[name] = t; this._rt[`${name}v`] = t.createView();
  }

  _kickHdr(needSeeThrough = false, needTransDepth = false, withTrim = false) {
    this._hdrReady = this._hdr('kickHdr', needSeeThrough, needTransDepth, withTrim);
  }

  /** Lazily allocate only the render targets enabled by active settings/passes (saves VRAM on direct/minimal scenes). */
  _ensureOptionalTargets(needHdr = false, needSeeThrough = false, needTransDepth = false) {
    return opsMod ? opsMod.ensureOptionalTargetsOp(this, needHdr, needSeeThrough, needTransDepth, hdrFrameMod) : false;
  }

  resize(width, height) {
    if (opsMod) opsMod.resizeOp(this, width, height);
    else { this.width = Math.max(1, Math.floor(width) || 1); this.height = Math.max(1, Math.floor(height) || 1); }
  }

  _freeTargets() {
    if (this._pipes) {
      for (const ln of ['csVis', 'lxCsVis', 'domCsVis', 'lxDomCsVis']) {
        this._pipes.rememberGroup3?.(this._pipes.layouts?.[ln], null);
        if (this._bg) this._bg[ln] = null;
      }
      if (this._bg?._g3Refs) for (const ln of ['csVis', 'lxCsVis', 'domCsVis', 'lxDomCsVis']) delete this._bg._g3Refs[ln];
    }
    destroyAll(Object.values(this._rt)); this._rt = {};
    for (const entry of this._rttDepths) entry.texture.destroy();
    this._rttDepths.length = 0;
    this._lastDepthW = this._lastDepthH = 0;
  }

  _writePost() {
    if (hdrFrameMod && this._halves && this.device && !this.deviceLost) hdrFrameMod.writePostUniforms(this);
  }

  /** Make every bind group again. Needed after a buffer or texture they hold was replaced. */
  _bind() { opsMod?.bindSceneOp(this, hdrFrameMod); }

  // --- custom passes ---

  _addPass(kind, idOrDesc, opts) {
    if (!opsMod) throw new Error(`[Gelatin] add${kind[0].toUpperCase()}${kind.slice(1)}Pass before init`);
    return opsMod.runAddPass(this, kind, idOrDesc, opts, BLEND, shaderProblem);
  }
  addComputePass(idOrDesc, opts) { return this._addPass('compute', idOrDesc, opts); }
  addRenderPass(idOrDesc, opts) { return this._addPass('render', idOrDesc, opts); }
  addShadowPass(idOrDesc, opts) { return this._addPass('shadow', idOrDesc, opts); }
  sceneMaterial(index) { const m = this._world?.findMaterial(index); return m ? { slot: m.slot, look: m.look } : null; }
  addPickPass(idOrDesc, opts) { return this._addPass('pick', idOrDesc, opts); }

  _dropPass(kind, id) { opsMod?.dropPassOp(this, kind, id, freePass); }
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

  _writeFrame(cam, time, viewport, rttTarget) { return opsMod.writeFrameOp(this, cam, time, viewport, rttTarget); }

  _packClipPlanes(ox, oy, oz, useRte) { opsMod?.packClipPlanesOp(this, ox, oy, oz, useRte); }
  _writeLights() { opsMod?.writeLightsOp(this, LOCAL_SHADOW_SIZE); }

  /** Draw the items of one list of the scene. Supports uint16/uint32 indices, instanced skeletal crowds, PreSkin, ribbon lines, point clouds, sprites, wireframe, render-state variants & stencil. */
  _draw(pass, items, direct = false, rttFormat = null, syncFallback = false, passOpts = null) {
    if (!items?.length) return 0;
    const w = this._world, preSkin = this._preSkinActive && !direct ? this._preSkin : null;
    const isShadow = Boolean(passOpts?.isShadow), isPick = Boolean(passOpts?.pick), clipSh = isShadow && this.hasClipPlanes;
    const fmt = isPick ? 'r32uint' : (rttFormat ?? (direct ? this.swapFormat : 'rgba16float')), dr = Boolean(direct || rttFormat);
    const ms = passOpts?.sampleCount ?? (isShadow || isPick || rttFormat ? 1 : this._settings.msaa);
    const dsFmt = passOpts?.depthFormat ?? (isShadow ? 'depth16unorm' : isPick || rttFormat ? 'depth32float' : this._depthFormat);
    const gbufDraw = Boolean(!dr && !isShadow && !isPick && !passOpts?.isTransparent && this._pipes?._gbufActive);
    const dOpt = isPick ? { depthFormat: dsFmt, pick: true, pickLayout: passOpts.pickLayout } : { depthFormat: dsFmt, gbuf: gbufDraw };
    const camMask = (passOpts?.layerMask ?? this._activeLayerMask ?? 1) >>> 0;
    const filterL = Boolean(w.hasCustomLayers || camMask !== 1);
    const getG3 = !isShadow && !isPick ? (l) => this._getGroup3ForLayout(l) : null;
    let pipe = null, skinned = null, calls = 0, vbBound = false, curIdxFmt = null, maskSlot = -1, ribSlot = 0, ptSlot = 0, spSlot = 0;
    const ex = this._asideExclude, inB = Boolean(passOpts?.isBundle);
    const specialize = this.opts.gpuCull === 'bounds' && !dr && !isShadow && !isPick && !inB && !this._oceanIfft;
    const rst = () => { pipe = skinned = curIdxFmt = null; vbBound = false; maskSlot = -1; };
    for (const it of items) {
      if (!it.n || (filterL && (((it.layerMask ?? 1) & camMask) === 0))) continue;
      if (!inB && it.n === 1 && it.r?.visible === false) continue;
      if (ex && it.r && (ex.has(it.r.id) || (it.r.parent && ex.has(it.r.parent.id)) || (it.n > 1 && it.r.group?.records?.every((x) => x.visible === false || ex.has(x.id) || (x.parent && ex.has(x.parent.id)))))) continue;
      const look = it.r?.material?.look;
      if (!isShadow) {
        const sub = (it.pipe === 'pPoint' || it.isPoint) ? [this._pointCloud, ptSlot] : (it.pipe === 'pSprite' || it.isSprite || look?.billboard) ? [this._sprites, spSlot] : null;
        if (sub?.[0]) { calls += sub[0].drawItem(pass, it, sub[0] === this._pointCloud ? ptSlot++ : spSlot++, w, dr, fmt, ms, dOpt); rst(); continue; }
        const isWire = (!isPick && !it.sk && look?.wireframe && !it.pipe?.startsWith('pk') && !it.pipe?.includes(' pk')) || it.pipe === 'pWire';
        const isLine = it.pipe === 'pLine' || it.pipe === 'pLineStrip' || isWire;
        if (this._ribbons && isLine) {
          if (isWire) opsMod?.ensureWireframeIndices?.(w, it.mesh);
          if (!isWire || it.mesh.wireCount > 0) {
            calls += this._ribbons.drawItem(pass, it, ribSlot++, w, dr, isWire ? (look?.wireframeWidth ?? 1.25) : (look?.lineWidth ?? 1.75), fmt, ms, isWire ? { ...dOpt, wireframe: true } : dOpt);
            rst(); continue;
          }
        }
        if (isPick && (sub || isLine)) continue;
      }
      if (preSkin && it.sk) {
        const pc = opsMod ? opsMod.drawPreSkinOp(this, pass, it, w, rttFormat, { look, isShadow, isPick, clipSh, dsFmt, fmt, ms, getGroup3ForLayout: getG3, isTransparent: passOpts?.isTransparent, gbufTrans: passOpts?.gbufTrans }) : -1;
        if (pc >= 0) { calls += pc; rst(); continue; }
      }
      if (!vbBound) { pass.setVertexBuffer(0, w.vertexBuffer); vbBound = true; }
      const idxFmt = it.mesh.indexFormat ?? 'uint32';
      if (idxFmt !== curIdxFmt) { curIdxFmt = idxFmt; pass.setIndexBuffer(idxFmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, idxFmt); }
      if (it.sk !== skinned) {
        skinned = it.sk; maskSlot = -1;
        if (skinned) { pass.setVertexBuffer(1, w.skinBuffer); pass.setVertexBuffer(2, w.extraBuffer); }
        else { pass.setVertexBuffer(1, w.extraBuffer); pass.setBindGroup(1, this._bg.mi); }
      }
      if (skinned) pass.setBindGroup(1, it.crowdSkin ? w.crowdSkinGroup : it.r.skinGroup);
      const rawPipe = clipSh ? clipShadowPipe(it.pipe) : it.pipe;
      const pipeNames = it.back ? [it.back, rawPipe] : [rttFormat ? rawPipe : (direct && DIRECT_PIPE_RE.test(rawPipe) ? `${rawPipe}Direct` : rawPipe)];
      const customState = !isShadow && !isPick && !rttFormat && !rawPipe?.startsWith('pk') && !rawPipe?.includes(' pk') && hasCustomRenderState(look);
      for (const p of pipeNames) {
        let made;
        if (rttFormat) made = this._pipes.rtt(p, rttFormat);
        else if (customState) made = this._pipes.stateVariant(p, look, { sampleCount: ms, depthFormat: dsFmt, colorFormat: fmt, isTransparent: Boolean(passOpts?.isTransparent), gbufTrans: Boolean(passOpts?.gbufTrans) });
        else {
          made = specialize && it.n === 1 && !it.uniforms && /^p[OCD](CW)?$/.test(p)
            ? this._pipes.useMaterial(p, it.r?.material, it.mesh) : this._pipes.use(p);
          if (!made && syncFallback && PBR_BASE_RE.test(p)) made = this._pipes.get(p);
        }
        if (!made) continue;
        if (!bindPipelineGroups23(pass, this._pipes, made, it.uniforms, this._bg.empty, getG3)) {
          if (passOpts && 'skippedG3' in passOpts) passOpts.skippedG3 = true;
          continue;
        }
        if (made !== pipe) { pipe = made; pass.setPipeline(made); }
        if (this._pipes.needsSurfaceMasks?.(made)) {
          const msSlot = skinned ? 3 : 2;
          if (maskSlot !== msSlot) { pass.setVertexBuffer(msSlot, w.ensureSurfaceMasksBuffer()); maskSlot = msSlot; }
        }
        if (customState && look.stencil && dsFmt === 'depth24plus-stencil8') {
          pass.setStencilReference?.((look.stencil.reference ?? 0) & 0xff);
          if (!passOpts?.isTransparent && look.stencil.writeMask) this._opaqueStencilMask |= (look.stencil.writeMask & 0xff);
        }
        pass.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first); calls++;
      }
    }
    return calls;
  }

  /** Build or reuse a cached GPURenderBundle for static opaque or shadow draw lists (feature-detected). */
  _tryExecuteBundle(pass, slotKey, items, colorFormats, sampleCount, mainGroup, direct, layerMask = 1) {
    if (this.opts.gpuCull === 'bounds' && typeof slotKey === 'string') return -1;
    return opsMod ? opsMod.tryExecuteBundleOp(this, pass, slotKey, items, colorFormats, sampleCount, mainGroup, direct, layerMask, DIRECT_PIPE_RE) : -1;
  }

  _drawScatter(pass, pipeOf, draw) {
    const w = this._world;
    let calls = 0, curIdxFmt = null, vbBound = false;
    for (const s of w.scatter) {
      if (s.hidden) continue;
      const name = pipeOf(s);
      const p = name && (this.opts.gpuCull === 'bounds' && !this._oceanIfft && /^pSc[OCD]$/.test(name)
        ? this._pipes.useMaterial(name, s.material, s.mesh) : this._pipes.use(name));
      if (!p) continue;
      if (!vbBound) { pass.setVertexBuffer(0, w.vertexBuffer); pass.setVertexBuffer(1, w.extraBuffer); vbBound = true; }
      const idxFmt = s.mesh.indexFormat ?? 'uint32';
      if (idxFmt !== curIdxFmt) { curIdxFmt = idxFmt; pass.setIndexBuffer(idxFmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, idxFmt); }
      pass.setPipeline(p);
      if (draw(s, p) !== false) calls++;
    }
    return calls;
  }

  _drawShadow(enc, slot, view, ctx, planes = null, prefiltered = null, layerMask = null) {
    return opsMod ? opsMod.drawShadowOp(this, enc, slot, view, ctx, planes, prefiltered, layerMask) : 0;
  }

  /** Draw a frame. False when none was drawn: before init, while the graphics card is lost, or when busy with two frames. */
  render(camera, time = 0, opts = {}) {
    if (!this.initialized || this.disposed || this.deviceLost) return false;
    if (!this._benchmarking && !opts.force && this._inFlight >= 2) return false;
    const start = performance.now(), dt = this._frame === 0 ? 1 / 60 : clamp(time - this._time, 0.0001, 0.1);
    this._ensureWorld();
    this._uploadBytesFrame = 0;
    this._tsProf?.beginFrame(this._frame);
    if (this._pipes) this._pipes.currentFrame = this._frame + 1;
    if (!this._aside) { this._prevTime = this._frame === 0 ? time : this._time; this._camera = camera; this._time = time; }
    this._sync();
    this._ensureStencilFormat(this._worldNeedsStencil());
    opsMod?.syncAutoPhase0Op(this, this._world);
    if (this._liveTex?.count > 0) this._liveTex.tick(this);
    if (this._planarMirrors?.count > 0 && !this._aside) this._planarMirrors.updateAll(camera, time);
    const activeMask = (opts.layerMask ?? camera?.layerMask ?? this._camLayerMask ?? 1) >>> 0;
    const prevMask = this._activeLayerMask;
    this._activeLayerMask = activeMask;
    const s = this._settings, e = s.environment, w = this._world; let lists = w.lists;
    const custom = this._working('render'), computes = this._working('compute');
    const viewport = opts.viewport?.length >= 4 ? opts.viewport : null;
    const smooth = s.aov === 0, msaa = s.msaa > 1;
    const seeThrough = lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) + (lists.overlay?.length ?? 0) > 0 || Boolean(this._strands?.hasSoftTips) || custom.some((c) => c.stage === 'transparent');
    const transWritesDepth = lists.water.length > 0 || custom.some((c) => c.stage === 'transparent' && c.depthWrite) || (seeThrough && this._pipes?.depthOnlyBundles === false);
    const direct = this._canUseDirectPath(lists, custom, opts, viewport);
    const rttTex = opts.targetTexture && typeof opts.targetTexture.createView === 'function' ? opts.targetTexture : null;
    const opaqueHdr = this._aside && opts.opaqueOnly === true && rttTex?.format === 'rgba16float' && !msaa && !this._stencilActive;
    const useDirectRtt = Boolean(rttTex && (
      opaqueHdr || (!seeThrough && !custom.length && w.scatter.every((sc) => !sc.uniformGroup && DIRECT_SCATTER_RE.test(sc.pipe)) && !s.ssao && !s.ssgi && !s.ssr && !s.taa && !(s.contactShadows && e.sunIntensity > 1e-4) && !this.opts?.edgeSmoothing && e.bloomStrength <= 0.001 && s.aov === 0
        && lists.main.every((it) => !it.sk && !it.uniforms && !it.back && DIRECT_PIPE_RE.test(it.pipe)))
      || !hdrFrameMod || !this._rt.h || !lists.main.every((it) => !PBR_BASE_RE.test(it.pipe) || this._pipes.use(it.pipe))
    ));
    this._ensureOptionalTargets(!direct && !useDirectRtt, seeThrough, msaa && transWritesDepth);
    if (!direct && !useDirectRtt && !this._bg.comp) this._bind();
    // Never fall back from an HDR MSAA frame to a 1x swapchain pass paired with 4x rt.dv when rt.smv is absent (WebGPU sampleCount rule).
    if (!useDirectRtt && (direct || !hdrFrameMod || !this._rt.h || !this._pipes.described.comp) && msaa && !this._rt.smv) {
      if (!direct && (!hdrFrameMod || !this._pipes.described.comp)) this._kickHdr(seeThrough, msaa && transWritesDepth);
      this._activeLayerMask = prevMask;
      return false;
    }

    // Trigger lazy dynamic sky/clouds cubemap + L2 SH baker only when procedural clouds are active, no user HDRI is bound, and at least one PBR consumer reads sky IBL.
    const hasSkyConsumer = lists.main.length > 0 || w.scatter.length > 0 || lists.water.length > 0 || lists.glass.length > 0
      || lists.blend.length > 0 || (lists.wboit?.length ?? 0) > 0 || Boolean(this._strands?.hasActive)
      || this._visProviders.size > 0 || custom.some((c) => c.includeMainSceneBindGroup);
    if (!this._hdri?.isActive && e.preset !== 'studio' && e.cloudCoverage > 0.01 && hasSkyConsumer) this._ensureSkyBaker();
    // Trigger lazy ribbon line drawer & point/sprite drawer when needed.
    const hasPt = (arr) => arr?.some((it) => it.pipe === 'pPoint' || it.pipe === 'pSprite' || it.r?.material?.look?.billboard);
    if (w.hasLines || lists.lines?.length || lists.main.some((it) => it.r?.material?.look?.wireframe)) this._ensureRibbons();
    if (w.hasPoints || lists.points?.length || hasPt(lists.overlay) || hasPt(lists.main)) this._ensurePoints();
    this._opaqueStencilMask = 0;
    // Gate automatic GPU frustum+Hi-Z culling on multi-batch scenes (>= 512 instances & >= 16 batches) or heavy geometry (>= 250k tris)
    // so single-batch instanced benchmarks (P-01/P-23) & smaller CAD/studio assemblies stay on fast GPURenderBundle!
    // On Mobile TBDR (Adreno/Mali/PowerVR), require > 2048 multi-batch instances (or >= 250k tris) to avoid compute->render tile flushes.
    const totalInstances = w.records?.size ?? 0;
    const multiBatch = lists.main.length >= 16;
    const allowAutoCull = !this._isMobileTbdr || (totalInstances > 2048 && multiBatch) || w.triangles >= AUTO_GPU_CULL_TRIS;
    const batchCull = this.opts.gpuCull === 'bounds';
    const wantGpuCull = this.opts.gpuCull === true || (!batchCull && this.opts.gpuCull !== false && allowAutoCull && ((totalInstances >= AUTO_GPU_CULL_INSTANCES && multiBatch) || w.triangles >= AUTO_GPU_CULL_TRIS));
    if (wantGpuCull) this._ensureCuller();

    const prevPart = this._part;
    opsMod?.syncContactShadowStateOp(this);
    this._contactShadowBitReady = Boolean(
      !direct && !useDirectRtt && !this._aside && !viewport && !prevPart
      && s.contactShadows && smooth && e.sunIntensity > 1e-4
      && this._pipes?._contactShadowActive
      && hdrFrameMod?.isContactEarlyDepthReady?.(this, lists, ZPRE_MAP),
    );
    const eye = this._writeFrame(camera, time, viewport, useDirectRtt ? null : (rttTex ?? viewport));
    if (this._areaLightsActive && this._ext?.state?.areaLights) opsMod?.syncAreaLightsFrameOp?.(this);
    if (this._hasLightExt && this._lightCookies) {
      const prevLx = this._bg.lightExt;
      this._bg.lightExt = this._lightCookies.sync(s.lights, e, this._rteActive ? this._rteOrigin : null, w);
      if (this._bg.lightExt !== prevLx) {
        this._pipes?.rememberGroup3?.(this._pipes.layouts.lightExt, this._bg.lightExt);
        this._invalidateBundles();
      }
    }
    if (viewport && !this._aside) this._hasDepth = false;
    const rt = this._rt, bg = this._bg, d = this.device, pipes = this._pipes;
    const enc = d.createCommandEncoder({ label: 'frame-encoder' });
    if (this._oceanIfft && !this._aside && hdrFrameMod) hdrFrameMod.updateOceanIfft(this, enc, time, dt);
    if (!this._hdri?.isActive && e.preset !== 'studio' && e.cloudCoverage > 0.01 && hasSkyConsumer && this._skyBaker) {
      this._skyBaker.bakeIfNeeded(enc, e, time, this._trueAltitudeY64);
    }

    const ctx = {
      device: d, queue: d.queue, renderer: this, time, prevTime: this._prevTime, dt, camera, frameIndex: this._frame, encoder: enc,
      width: this.width, height: this.height, msaa: s.msaa, frustumPlanes: this._frustum,
      shadowViewProj0: this._sunMatrices[0], shadowViewProj1: this._sunMatrices[1], shadowViewProj2: this._sunMatrices[2], shadowViewProj3: this._sunMatrices[3],
      shadowFrustumPlanes0: this._sunPlanes[0], shadowFrustumPlanes1: this._sunPlanes[1], shadowFrustumPlanes2: this._sunPlanes[2], shadowFrustumPlanes3: this._sunPlanes[3],
      mainSceneBindGroup: bg.mainScene, frameBindGroup: bg.frameOnly, frameUniformBuffer: this._frameBuffer,
      rteOrigin64: this._rteOrigin, prevRteOrigin64: this._prevRteOrigin, deltaRte64: this._deltaRte,
      rteEpoch: this._floatingOrigin.epoch, rteShifted: this._rteShifted, particleShiftDelta: this._particleShiftDelta,
      trueAltitudeY64: this._trueAltitudeY64, eye64: this._eye64, eyeRel: eye, viewProj: this._steadyViewProj,
    };
    if (this._worldPasses && !this._aside) this._worldPasses.encodePreOpaque(enc, ctx);
    if (computes.length || custom.length) {
      const mkCtx = opsMod?.makePassCtx ?? ((_r, base, ex) => ({ ...base, ...ex }));
      for (const c of computes) if (!this._aside || c.runInRtt) c.updateUniforms?.(mkCtx(this, ctx, { resources: c.resources, pipeline: c.pipeline }));
      for (const c of custom) c.updateUniforms?.(mkCtx(this, ctx, { resources: c.resources, pipeline: c.pipeline }));
    }
    for (const c of custom) if (typeof c.desc.traits === 'function') w.traits |= c.desc.traits() || 0;
    if (pipes.traits !== w.traits) { pipes.traits = w.traits; this._invalidateBundles(); }
    if (w.hasExtFieldTextures && opsMod?.syncFieldExtGroupsOp(this)) lists = w.lists;
    let calls = 0, triangles = w.triangles;

    if (this._preSkinActive && this._preSkin && w.skinned?.length > 0 && !this._aside) {
      this._preSkin.dispatch(enc, w, this._tsWrites('preSkin'));
    }
    if (computes.length && opsMod) calls += opsMod.runStageComputes(this, enc, 'preShadow', ctx);
    if (this._preSkinActive && this._preSkin && !this._aside) this._preSkin.syncNewSlots(enc);
    opsMod?.runScatterAndClusterOp(this, enc, eye, w, s, pipes, bg, MAX_UNIFORM_LIGHTS, CLUSTER_COUNT);

    if (batchCull && !w._dirtyPosPlans?.size) lists = visibleBatches(lists, this._frustum, this._rteOrigin, activeMask);
    const wantZPrepass = Boolean(!direct && !opaqueHdr && hdrFrameMod?.prepZPrepass(this, lists, MAX_UNIFORM_LIGHTS, ZPRE_MAP));

    // Automatic GPU frustum + Hi-Z culling for large instance counts (>= 512) or heavy scenes (>= 250k tris) — async pipeline warm prevents sync stalls!
    let useGpuCull = false;
    if (!opaqueHdr && wantGpuCull && this._culler && lists.main.length > 0) {
      if (w.cullDirty) { this._culler.syncBatches(lists.main, w.instances.buffer); w.cullDirty = false; }
      const cConsts = pipes.traits >= 0 ? traitConstants(pipes.traits) : null;
      if (this._culler.batches.length > 0 && this._culler.warmAndReady(direct, cConsts, pipes.traits, !wantZPrepass, pipes)) {
        // Pass-1 Hi-Z requires Pass-2 rescue (!msaa + 1x depth); otherwise run frustum-only so revealed instances are never stranded.
        const canPass2 = !msaa && !useDirectRtt && Boolean(rt.dDepthV ?? rt.dv);
        const prevDepthView = !this._aside && canPass2 && this._hasDepth ? this.getResolvedDepthView() : null;
        const prevW = this._lastDepthW > 0 ? Math.min(this._lastDepthW, this.width) : this.width;
        const prevH = this._lastDepthH > 0 ? Math.min(this._lastDepthH, this.height) : this.height;
        this._culler.dispatch(enc, this._frustum, this._prevViewProj ?? this._steadyViewProj, prevDepthView, Boolean(prevDepthView), prevW, prevH, this._fF[63], this._fF[55], this._tsWrites('cull'), activeMask);
        useGpuCull = true;
      }
    }

    if (this._hasSunCasters && this._sunShadowDirty && !this._worldPasses?.vsmActive) {
      const sunCount = Math.min(this._sunSlices.length, Math.max(1, this._activeSunCascades));
      for (let k = 0; k < sunCount; k++) {
        if (k === 1 && this._reuseLandscape) continue;
        if (k === 1) this._bakedLandscape = null;
        calls += this._drawShadow(enc, k, this._sunSlices[k], ctx);
      }
      const clipShadows = this.hasClipPlanes;
      const allReady = lists.shadow.every((it) => Boolean((this._preSkinActive && it.sk && this._preSkin?.outCur) || pipes.use(clipShadows ? clipShadowPipe(it.pipe) : it.pipe))) && w.scatter.every((sc) => sc.hidden || !sc.shadow || Boolean(pipes.use(clipShadows ? clipShadowPipe(sc.shadow) : sc.shadow)));
      if (allReady && (!this._aside || this._shareRttShadows)) {
        this._bakedLandscape = sunCount === 2 ? e.shadowBounds?.landscape : null;
        this._bakedLandscapeView = this._sunSlices[1];
        for (let k = 0; k < sunCount; k++) this._lastSunMats[k].set(this._sunMatrices[k]);
        this._lastSunDir.set(e.sunDir);
        this._lastShadowVer = w.shadowVersion;
        this._lastShadowSize = this._shadowSize;
        this._lastShadowTime = this._time;
        this._lastShadowWind = e.windSpeed ?? 0;
        this._sunShadowInvalid = false;
        this._staticSunCount++;
      }
    }
    if (this._localShadows > 0 && opsMod) calls += opsMod.renderLocalShadowsOp(this, enc, ctx);
    else if (this._localShadowCache.length) {
      for (const c of this._localShadowCache) if (c) c.valid = false;
      this._localShadowInvalid = true;
    }
    if (computes.length && opsMod) calls += opsMod.runStageComputes(this, enc, 'preOpaque', ctx);

    const worldDepth = Boolean(this._worldPasses?.needsDepth && !this._aside);
    const drawCustom = (pass, stage, depthWrite, isDirect = false, gbufMode = null) => {
      let n = 0;
      for (const c of custom) {
        if (c.stage !== stage || (depthWrite !== undefined && c.depthWrite !== depthWrite)) continue;
        if (gbufMode === 'builtin' && !c.desc?.builtinOpaqueGbuf) continue;
        if (gbufMode === 'user' && c.desc?.builtinOpaqueGbuf) continue;
        const useGbuf = !isDirect && gbufMode === 'builtin';
        let activeP;
        if (useGbuf && opsMod?.getCustomGbufPipeOp) {
          activeP = opsMod.getCustomGbufPipeOp(this, c);
          if (!activeP) continue;
        } else {
          const baseP = isDirect && c.directPipeline ? c.directPipeline : c.pipeline;
          const descFn = isDirect ? (c.directDescribedFn ?? (c.directDescribed ? () => c.directDescribed : null)) : (c.describedFn ?? (c.described ? () => c.described : null));
          const tag = isDirect && (c.directDescribed || c.directDescribedFn) ? `passD ${c.serial}` : `pass ${c.serial}`;
          activeP = c.desc.traits && descFn ? pipes.trimmed(tag, baseP, descFn) : baseP;
        }
        if (c.includeMainSceneBindGroup && pipes.group3LayoutOf(activeP) && !pipes.ownsGroup2(activeP)) {
          if (!bindPipelineGroups23(pass, pipes, activeP, null, bg.empty, (l) => this._getGroup3ForLayout(l))) continue;
        }
        pass.setPipeline(activeP);
        if (c.stencilRef != null && this._stencilActive) {
          pass.setStencilReference?.(c.stencilRef);
          if (stage === 'postOpaque' && c.stencilWriteMask) this._opaqueStencilMask |= c.stencilWriteMask;
        }
        if (c.includeMainSceneBindGroup) pass.setBindGroup(0, bg.mainScene); else if (c.includeFrameBindGroup) pass.setBindGroup(0, bg.frameOnly);
        c.draw?.(pass, opsMod ? opsMod.makePassCtx(this, ctx, { pipeline: activeP, resources: c.resources, isDirect, isGbuf: useGbuf, stencilReference: c.stencilRef ?? 0 }) : { ...ctx, pipeline: activeP, resources: c.resources, isDirect, isGbuf: useGbuf, stencilReference: c.stencilRef ?? 0 }); n++;
      }
      return n;
    };

    const drawCulledMain = (pass, isDirect, depthWrite = true, onlyCulled = false) => this._culler.drawMain(pass, {
      world: w, mainList: lists.main, pipes, isDirect, depthWrite, onlyCulled, useF2B: s.lights.length > MAX_UNIFORM_LIGHTS,
      eye, rteOrigin: this._rteOrigin, order: this._batchOrder, dists: this._batchDists,
      consts: pipes.traits >= 0 ? traitConstants(pipes.traits) : null,
      getGroup3ForLayout: (l) => this._getGroup3ForLayout(l), emptyBg: bg.empty,
      drawFallback: (p, items, dr) => this._draw(p, items, dr, null, false, { layerMask: activeMask }),
    });

    const clearValue = { r: 0, g: 0, b: 0, a: 0 };
    if (useDirectRtt) {
      calls += opsMod.drawToRtt(this, enc, rttTex, lists, opts, clearValue, opaqueHdr);
    } else if (direct || !hdrFrameMod || !rt.h || !pipes.described.comp) {
      // Direct-to-swapchain fast path: skips rgba16float HDR target + composite pass (supports VisBuffer #102 & direct scatter P-12)!
      if (!direct && (!hdrFrameMod || !pipes.described.comp)) this._kickHdr(seeThrough);
      if (opts.targetTexture === undefined) {
        const activeVis = direct ? this._activeVisProviders() : EMPTY_ARR;
        const swapView = this.context.getCurrentTexture().createView();
        const clearDepthFirst = Boolean(activeVis.length > 0 && lists.main.length === 0 && w.scatter.length === 0 && custom.length === 0 && activeVis.every((p) => p.resolveDrawsSky));
        const hasDirectPostOpq = computes.some((c) => c.stage === 'postOpaque' && c.supportsDirect);
        const wantCullPass2 = Boolean(useGpuCull && !msaa && this._culler?.hasPass2Pending);
        const keepDepth = activeVis.length > 0 || this._depthRequests > 0 || worldDepth || hasDirectPostOpq || wantCullPass2;
        this._currentSwapView = swapView;
        this._visClearDepthFirst = clearDepthFirst;
        try {
          const visCtx = activeVis.length ? { ...ctx, targets: this.getFrameGraphTargets() } : null;
          for (const vp of activeVis) vp.prepare?.(visCtx);
          if (!clearDepthFirst) {
            const solid = enc.beginRenderPass({
              label: 'direct-opaque',
              ...(this._tsWrites('opaque') ?? {}),
              colorAttachments: [msaa && rt.smv ? { view: rt.smv, resolveTarget: swapView, clearValue, loadOp: 'clear', storeOp: 'discard' } : { view: swapView, clearValue, loadOp: 'clear', storeOp: 'store' }],
              depthStencilAttachment: {
                view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: keepDepth ? 'store' : 'discard',
                ...(this._stencilActive ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: (wantCullPass2 || hasDirectPostOpq) ? 'store' : 'discard' } : null),
              },
            });
            solid.setBindGroup(0, bg.mainScene);
            if (useGpuCull) {
              calls += drawCulledMain(solid, true);
            } else {
              const bc = this._tryExecuteBundle(solid, 'mainDirect', lists.main, [this.swapFormat], s.msaa, bg.mainScene, true, activeMask);
              calls += bc >= 0 ? bc : this._draw(solid, lists.main, true, null, false, { layerMask: activeMask });
            }
            if (lists.lines?.length) { solid.setBindGroup(0, bg.mainScene); calls += this._draw(solid, lists.lines, true, null, false, { layerMask: activeMask }); }
            if (lists.points?.length) { solid.setBindGroup(0, bg.mainScene); calls += this._draw(solid, lists.points, true, null, false, { layerMask: activeMask }); }
            if (w.scatter.length) {
              calls += this._drawScatter(solid, (sc) => ((sc.layerMask != null && ((sc.layerMask & activeMask) === 0)) ? null : (DIRECT_SCATTER_RE.test(sc.pipe) ? `${sc.pipe}Direct` : sc.pipe)), (sc, p) => {
                if (!bindPipelineGroups23(solid, pipes, p, sc.uniformGroup, bg.empty, (l) => this._getGroup3ForLayout(l, sc.receiveSkyMap === false ? { scatterSky: false } : null))) return false;
                solid.setBindGroup(1, sc.drawGroup);
                solid.drawIndexedIndirect(sc.draw, 0);
              });
            }
            if (custom.length) calls += drawCustom(solid, 'postOpaque', true, true);
            const skyP = pipes.use('skyDirect') ?? pipes.get('skyDirect');
            if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, bg.sky); solid.draw(3); calls++; }
            if (lists.overlay?.length) { solid.setBindGroup(0, bg.mainScene); calls += this._draw(solid, lists.overlay, true, null, false, { layerMask: activeMask }); }
            if (custom.length) calls += drawCustom(solid, 'postOpaque', false, true);
            solid.end();
          }
          if (wantCullPass2 || activeVis.length || hasDirectPostOpq || worldDepth || (this._depthRequests > 0 && msaa)) {
            calls += opsMod.finishDirectPathOp(this, { enc, ctx, swapView, activeVis, visCtx, wantCullPass2, keepDepth, hasDirectPostOpq, worldDepth, msaa, viewport, drawCulledMain });
          } else if (!this._aside && keepDepth && !msaa) {
            this._hasDepth = !viewport;
            if (!viewport) { this._lastDepthW = this.width; this._lastDepthH = this.height; }
          }
        } finally {
          this._currentSwapView = null;
          this._visClearDepthFirst = false;
        }
      }
    } else {
      const hdrRes = hdrFrameMod.renderHdrPath(this, {
        enc, lists, opts, viewport, eye, msaa, seeThrough, transWritesDepth, smooth, custom, computes,
        useGpuCull, clearValue, ctx, worldDepth, drawCulledMain, wantZPrepass, drawCustom, layerMask: activeMask,
      });
      calls += hdrRes.calls; triangles += hdrRes.triangles;
    }
    this._part = prevPart;
    this._activeLayerMask = prevMask;

    if (this._preSkinActive && this._preSkin && w.skinned?.length > 0 && !this._aside) {
      this._preSkin.snapshotHistory(enc, w.joints?.buffer, w.instances?.buffer);
    }
    this._tsProf?.resolve(enc);
    // Zero automatic 30-frame mapAsync scatter stall! Exact readback only runs on getTelemetry({ exact: true }).
    d.queue.submit([enc.finish()]);
    this._tsProf?.readback();
    for (const m of [w.instances, w.materials, w.materialExt, w.joints, w.morphMeta]) this._uploadBytesFrame += m.uploadBytesLast | 0;
    this._uploadBytesTotal += this._uploadBytesFrame;
    const doneP = d.queue.onSubmittedWorkDone?.() ?? Promise.resolve();
    this._lastSubmitDone = doneP;
    if (!this._benchmarking) {
      const done = () => { this._inFlight = Math.max(0, this._inFlight - 1); };
      this._inFlight++; doneP.then(done, done);
    } else {
      doneP.catch(() => { /* benchmark or caller handles device loss */ });
    }

    if (this._aside) return true;
    this._frame++;
    const c = this._counts;
    c.cpuSubmitMs = performance.now() - start; c.drawCalls = calls; c.triangles = triangles;
    this._times.add(start);
    return true;
  }

  renderToTexture(camera, time = this._time, opts = {}) { return opsMod ? opsMod.runRtt(this, camera, time, opts, homeOf) : null; }

  _readScatter(world) { return ops().then((m) => m.runReadScatter(this, world)); }

  // --- picking ---

  pickAt(x, y, opts = null) {
    const next = this._pickQueue.then(() => this._pick(...this._pixel(x, y), opts));
    this._pickQueue = next.catch(() => { /* caller receives rejection; queue continues */ });
    return next;
  }

  _pick(x, y, opts = null) { return ops().then((m) => m.runPick(this, x, y, opts)); }

  // --- telemetry & teardown ---

  _telemetrySnapshot() {
    return opsMod ? opsMod.buildTelemetryOp(this, AOV_NAMES, KINDS) : { backend: 'webgpu', width: this.width, height: this.height, drsScale: this._drsScale };
  }

  /** Synchronous telemetry snapshot; pass `{ exact: true }` for an explicit async GPU scatter readback. */
  getTelemetry(opts) {
    if (opts?.exact) return this._readScatter(this._world).then(() => this._telemetrySnapshot());
    return this._telemetrySnapshot();
  }

  /** Lightweight timing-only snapshot (`G-04`/`G-05`, zero VRAM ledger work). Pass `{ drain: true }` to consume queued samples. */
  getTimings(opts) {
    const p = this._tsProf;
    const samples = p ? (opts?.drain ? p.recentSamples.splice(0) : p.recentSamples.map((s) => ({ ...s, passTimingsMs: { ...s.passTimingsMs } }))) : [];
    return {
      cpuSubmitMs: Number((this._counts?.cpuSubmitMs ?? 0).toFixed(2)),
      gpuFrameMs: p?.gpuFrameMs ?? null,
      gpuFrameSpanMs: p?.gpuFrameSpanMs ?? null,
      gpuSampleFrameId: p?.sampleFrameId ?? null,
      gpuDroppedSamples: p?.droppedSamples ?? 0,
      passTimingsMs: p ? { ...p.passTimingsMs } : null,
      samples,
    };
  }

  runGpuBenchmark(frames = 120, camera = null) { return ops().then((m) => m.runBenchmark(this, frames, camera)); }

  /** Lazy-loaded static multi-bounce vertex radiosity baker (0 KB cold-boot impact). */
  async bakeLighting(opts = {}) {
    if (this.disposed) return null;
    const scene = opts?.scene ?? this._sourceScene ?? null;
    if (!scene) throw new Error('renderer.bakeLighting: call setScene() first or pass { scene }.');
    const mod = await import('../bake/lighting.mjs');
    const backend = opts?.backend ?? (this.device && !this.deviceLost ? 'gpu' : 'cpu');
    const result = await mod.bakeLighting(scene, {
      ...opts,
      backend,
      device: opts?.device ?? this.device,
    });
    if (opts?.apply !== false && !this.disposed && !this.deviceLost) {
      await this.setScene(scene);
    }
    return result;
  }

  /** Lazy-loaded static surface masks baker (`sceneAO`, `contactProximity`, `rainShelter`; 0 KB cold-boot impact). */
  async bakeSurfaceMasks(opts = {}) {
    if (this.disposed) return null;
    const scene = opts?.scene ?? this._sourceScene ?? null;
    if (!scene) throw new Error('renderer.bakeSurfaceMasks: call setScene() first or pass { scene }.');
    const mod = await import('../bake/lighting.mjs');
    const backend = opts?.backend ?? (this.device && !this.deviceLost ? 'gpu' : 'cpu');
    const result = await mod.bakeSurfaceMasks(scene, {
      ...opts,
      backend,
      device: opts?.device ?? this.device,
    });
    if (opts?.apply !== false && !this.disposed && !this.deviceLost) {
      let needReload = Boolean(result?.clonedMeshes);
      if (!needReload && Array.isArray(result?.entries)) {
        for (let i = 0; i < result.entries.length; i++) {
          const e = result.entries[i], obj = scene.objects?.[e.objectIndex];
          if (obj?.id && obj.mesh?.surfaceMasks) {
            if (!this.updateMeshVertices(obj.id, { surfaceMasks: obj.mesh.surfaceMasks })) { needReload = true; break; }
          }
        }
      }
      if (needReload) await this.setScene(scene);
    }
    return result;
  }

  /** Switch or blend baked sun-bounce layers in-place on GPU without re-baking. */
  async setBakedSunLayer(opts = {}) {
    if (this.disposed) return null;
    const scene = opts?.scene ?? this._sourceScene ?? null;
    if (!scene) return null;
    const mod = await import('../bake/baked-light-codec.mjs');
    const res = mod.setBakedSunLayerSync(scene, opts?.baked ?? scene.bakedLighting, opts);
    if (!this.disposed && !this.deviceLost && res.updatedObjects.length > 0) {
      let needReload = false;
      for (let i = 0; i < res.updatedObjects.length; i++) {
        const obj = res.updatedObjects[i];
        if (obj?.id && obj.mesh?.attributes) {
          if (!this.updateMeshVertices(obj.id, { attributes: obj.mesh.attributes })) {
            needReload = true;
            break;
          }
        }
      }
      if (needReload) await this.setScene(scene);
    }
    return res;
  }

  _freeDevice() {
    this._detachDeviceError?.(); this._detachDeviceError = null;
    this.context?.unconfigure?.();
    if (this._ownsDevice) this.device?.destroy();
    this.device = this.context = null;
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true; this.initialized = false;
    this._sourceScene = null;
    this._backoffTimer?.cancel();
    this._free();
  }
  _free() {
    if (opsMod) opsMod.freeRendererOp(this, destroyAll);
    else this._freeDevice();
  }
}
