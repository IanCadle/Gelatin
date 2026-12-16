// WebGpuCinemaRenderer: the frame graph, lazy code-split features, direct-to-swapchain fast path,
// RTE Float64 camera-relative transforms, GPU culling, GPURenderBundle caching, and exponential-backoff TDR recovery.
import { aovName, applyCameraRoll, clamp, ENV_MODES, mat4, MAX_CLUSTER_LIGHTS, normalizeEnvironment, TEXTURE_SLOTS, vec3, warnOnce, warnUnknownKeys } from '../core/index.mjs';
import { extractReversedZFrustumPlanes } from './frustum.mjs';
import { FrameTimes } from './frame-times.mjs';
import { GpuScene } from './gpu-scene.mjs';
import { asScene, SceneEdits } from './live-scene.mjs';
import { homeOf } from './scene-records.mjs';
import { MAX_LOCAL_SHADOWS, MAX_UNIFORM_LIGHTS, packLights } from './light-pack.mjs';
import { BLEND, hasCustomRenderState, Pipelines, shaderProblem } from './pipelines.mjs';
import { traitBits, traitConstants } from './pbr-include.mjs';
import { AOV_MODES, CLUSTER_COUNT, CLUSTER_MAX_LIGHTS, CULL_UNIFORM_BYTES, FRAME_UNIFORM_BYTES } from './shaders-core.mjs';

let hdrFrameMod = null, hdrFrameProm = null, opsMod = null, opsProm = null;
const loadHdrFrame = () => hdrFrameMod ? Promise.resolve(hdrFrameMod) : (hdrFrameProm ??= import('./hdr-frame.mjs').then((m) => (hdrFrameMod = m), (e) => { hdrFrameProm = null; throw e; }));
const ops = () => opsMod ? Promise.resolve(opsMod) : (opsProm ??= import('./renderer-ops.mjs').then((m) => (opsMod = m), (e) => { opsProm = null; throw e; }));

const HALTON_X = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625, 0.3125, 0.8125, 0.1875, 0.6875, 0.4375, 0.9375, 0.03125];
const HALTON_Y = [0.333333, 0.666667, 0.111111, 0.444444, 0.777778, 0.222222, 0.555556, 0.888889, 0.037037, 0.37037, 0.703704, 0.148148, 0.481481, 0.814815, 0.259259, 0.592593];

const LOCAL_SHADOW_SIZE = 512;
const AOV_NAMES = /* @__PURE__ */ Object.keys(AOV_MODES);
const KINDS = ['compute', 'render', 'shadow', 'pick'];
const AUTO_GPU_CULL_INSTANCES = 512;
const AUTO_GPU_CULL_TRIS = 250000;
const DDGI_TRAIT_BIT = traitBits({ DDGI: true });
const CLIP_BIT = traitBits({ CLIP: true });
const CLIP_SH_RE = /^shS?[OCD](CW)?$/;
const DIRECT_PIPE_RE = /^(p(O|C|D)(CW)?|pLine|pLineStrip|pPoint)$/;
const DIRECT_SCATTER_RE = /^pSc[OCD]$/;
const EMPTY_ARR = Object.freeze([]);
const ZPRE_MAP = { pO: 'zPreO', pOCW: 'zPreOCW', pD: 'zPreD', pDCW: 'zPreD' };

const TONE_MODES = { agx: 0, 'pbr-neutral': 1, pbrNeutral: 1, none: 2, extended: 2 };
const KNOWN_OPTIONS = /* @__PURE__ */ new Set('shadowSize environment antialias powerPreference extraFieldMaterials msaa ssao ssgi ssr taa shadows pbrTexSize pbrLayers preserveDrawingBuffer prewarmPipelines gpu alphaMode width height onDeviceLost onDeviceRestored onDeviceLostPermanent onNeedsFrame onWarning forceBaseline gpuCull recoveryBackoffMs maxFieldPipelines toneMapping autoExposure taau xegtao froxelFog gi pathTrace decals areaLights dof reflectionProbes ssrVndf preSkin style oceanIfft wboit preLightingHook localShadowAtlas cameraExposure contactShadows rvt atmosphere floatingOrigin swRaster timestampQueries stencil'.split(' '));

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
    this._clipGrids = null;
    this._lcSnap = new Float64Array(9); this._lcValid = false;
    this._scSnap = new Float64Array(15); this._scValid = false;
    this._zPreNeed = []; this._shVisTmp = [];
    this._localShadowCache = [];
    this._shadowStats = { sunCulled: 0, localCulled: 0, localCacheHits: 0, localDraws: 0 };
    this._drsScale = 1.0;
    this._uploadBytesFrame = 0; this._uploadBytesTotal = 0;
    this._preSkinActive = false;
    this._motionRequests = 0;
    this._textures = this._pipes = null;
    this._rt = {}; this._bg = {}; this._hdrReady = Promise.resolve();
    this._hdri = this._hdriFallback = null; this._hdriLoad = 0; this._hdriOptions = {}; this._hdriReady = Promise.resolve(null);
    this._oceanIfft = this._oceanFallback = this._oceanMod = this._shoreMap = null; this._oceanReq = 0;
    this._nullCaches();
    this._depthFormat = opts.stencil ? 'depth24plus-stencil8' : 'depth32float';
    this._stencilActive = Boolean(opts.stencil); this._opaqueStencilMask = 0; this._clipPlanes = null;
    this._bundles = { main: null, mainDirect: null, zPre: null, shadow: [null, null] };
    this._fullWarmed = false;
    this._preferDirect = false;
    this._sunShadowDirty = true; this._sunShadowInvalid = true; this._staticSunCount = 0;
    this._lastSunMat0 = new Float32Array(16); this._lastSunMat1 = new Float32Array(16); this._lastSunDir = new Float32Array(3);
    this._lastShadowVer = -1; this._lastShadowSize = 0; this._depthInDv = false;
    this._rttDepth = null; this._rttDepthView = null;
    this._enabledFeatures = [];
    this._depthRequests = 0; this._hasDepth = false; this._taaReset = true; this._taaIndex = 0;
    this._time = this._prevTime = this._inFlight = 0; this._benchmarking = false; this._camera = this._lastPose = null;
    this._uncapturedErrors = 0; this._lastUncapturedError = null; this._detachDeviceError = null;
    this._live = { gi: null, vsm: null, rvt: null, planetAtmo: null, oceanIfft: null, shoreMap: null, preSkin: null, ext: new Map() };
    this._pickQueue = Promise.resolve(); this._recovery = null; this._backoffTimer = null; this._lostCount = 0; this._pendingScene = null;
    // Pre-allocated typed buffers & scratch arrays (zero per-frame GC allocations).
    this._lightData = new Float32Array(MAX_CLUSTER_LIGHTS * 16); this._lightMatrices = new Float32Array(MAX_LOCAL_SHADOWS * 16);
    this._localShadows = 0;
    this._clusterMetaBuf = new ArrayBuffer(16);
    this._clusterMetaF = new Float32Array(this._clusterMetaBuf); this._clusterMetaU = new Uint32Array(this._clusterMetaBuf);
    this._clusterZBias = 0; this._clusterZFar = 0; this._clusterHasDir = 0;
    this._batchOrder = []; this._batchDists = [];
    this._frameData = new ArrayBuffer(FRAME_UNIFORM_BYTES + 128);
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
    return opsMod ? opsMod.buildCapabilitiesOp(this, AOV_NAMES, MAX_CLUSTER_LIGHTS) : { backend: 'webgpu', externalTextures: false, reflectionProbes: true, zBinning: false, preSkinning: false };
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
  get aovMode() { return this._settings.aov; }
  get opaqueVersion() { return this._world?.shadowVersion ?? 0; }
  get activeSunCascades() { return this._activeSunCascades; }
  get localShadowCount() { return this._localShadows; }
  get drsScale() { return this._drsScale; }
  getDrsScale() { return this._drsScale; }
  setDrsScale(scale) {
    const next = Number.isFinite(Number(scale)) ? clamp(Number(scale), 0.5, 1.0) : 1.0;
    if (Math.abs(next - this._drsScale) < 1e-4) return this._drsScale;
    this._drsScale = next;
    this._taaReset = true;
    this._hasDepth = false;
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
    else if (this._rt.mv) { this._rt.mv.destroy(); this._rt.mv = this._rt.mvv = null; this._bind(); }
  }
  getResolvedDepthView() { const d1 = this._rt.dDepthV ?? this._rt.dv; return (this._depthInDv && this._settings.msaa === 1 && d1) || this._rt.odv || (this._settings.msaa === 1 ? d1 ?? null : null); }
  getPrevViewProj() { return this._prevViewProj ?? this._steadyViewProj; }
  hasValidPrevDepth() { return Boolean(!this._aside && this._hasDepth && (this._rt.odv || (this._settings.msaa === 1 && this._rt.dv))); }
  isSunShadowDirty() { return Boolean(this._sunShadowDirty); }
  invalidateSunShadow() { this._sunShadowInvalid = true; this._staticSunCount = 0; for (const c of this._localShadowCache) if (c) c.valid = false; }
  resetTAA() { this._taaReset = true; this._ext?.resetHistory?.(); }
  flushPendingPositions() { this._world?.flushPendingPositions?.(); }

  _computeSimpleFlags(world = this._world) {
    const simpleMat = world ? world.hasSimpleMaterials() : true;
    const noLocSh = this._localShadows === 0 && !this._settings.lights.some((l) => l?.castShadow);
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
    return this._visProviders.size ? [...this._visProviders.values()].filter((p) => (p.isActive ? p.isActive() : p.enabled ? p.enabled() : true)) : EMPTY_ARR;
  }

  registerVisBufferProvider(provider) {
    if (!provider?.id) throw new Error('[Gelatin] registerVisBufferProvider requires { id }');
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

  getFrameGraphTargets() { const t = opsMod ? opsMod.getFrameGraphTargetsOp(this) : null; if (t) { t.depthFormat = this._depthFormat; if (this._stencilActive) t.resolvedDepthView = this.getResolvedDepthView(); } return t; }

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

  _reportWarning(code, message, error = null) {
    if (typeof this.opts.onWarning === 'function') this.opts.onWarning({ code, message, error });
    else console.warn(`[Gelatin] (${code}) ${message}`);
  }
  _extOp(name, arg) { return this.disposed ? Promise.resolve(null) : ops().then((m) => m.runExtOp(this, name, arg)); }
  _deferredExt(name, arg) { return this.disposed ? Promise.resolve(null) : ops().then((m) => m.runDeferredExt(this, name, arg, warnOnce)); }
  _worldOp(fn, val, ...args) {
    if (this.disposed || ((!val || val === 'off') && !this._worldPasses && !this._worldPassesProm)) return Promise.resolve(null);
    this._worldPassesProm ??= import('./world-passes.mjs').then(
      (m) => (this.disposed ? null : (this._worldPasses = this._registerCache(new m.HugeWorldPasses(this)))),
      (e) => { this._worldPassesProm = null; this._reportWarning('world-passes-load-failed', e?.message ?? String(e), e); throw e; },
    );
    return this._worldPassesProm.then((w) => w?.[fn]?.(val, ...args) ?? null);
  }
  _syncDdgiState() {
    if (this._world && this._pipes) {
      this._world.traits = this._worldPasses?.ddgiActive ? (this._world.traits | DDGI_TRAIT_BIT) : (this._world.traits & ~DDGI_TRAIT_BIT);
      this._pipes.traits = this._world.traits;
    }
    this._bind();
    this.opts.onNeedsFrame?.();
  }
  setTAAU(o) { return this._extOp('taau', o); }
  setXeGTAO(o) { return this._extOp('xegtao', o); }
  setFroxelFog(o) { return this._extOp('froxelFog', o); }
  setDecals(o) { return this._extOp('decals', o); }
  setAreaLights(o) { return this._extOp('areaLights', o); }
  setDoF(o) { return this._extOp('dof', o); }
  setAutoExposure(o) { return this._extOp('autoExposure', o); }
  setReflectionProbes(o) { return this._extOp('reflectionProbes', o); }
  bakeReflectionProbes(ids = null) { return this.disposed ? Promise.resolve(0) : ops().then((m) => m.runBakeReflectionProbes(this, ids)); }
  updateMeshVertices(ref, patch, opts = {}) { return opsMod ? opsMod.runUpdateMeshVertices(this, ref, patch, opts) : false; }
  drawPoints(pointsOrOpts, opts = {}) { this._ensureWorld(); return opsMod ? opsMod.runDrawPoints(this, pointsOrOpts, opts) : null; }
  addSprite(id, opts = {}) { this._ensureWorld(); return opsMod ? opsMod.runAddSprite(this, id, opts) : null; }
  setClipPlanes(planes) { const res = opsMod ? opsMod.runSetClipPlanes(this, planes) : null; this.invalidateSunShadow(); return res; }
  renderToCubemap(position, time = this._time, opts = {}) { return opsMod ? opsMod.runRenderToCubemap(this, position, time, opts) : null; }
  setStyle(o) { return this._extOp('style', o); }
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

  /** Expose live iFFT ocean GPU texture views & zero-stall CPU spectrum preview sampler for debug PiP HUDs. */
  getOceanDebugViews() { return this._oceanDebugFn?.() ?? null; }

  /** Register a GPU cache/subsystem in the unified dirty/rebuild/dispose lifecycle registry. */
  _registerCache(entry) { this._cacheRegistry.add(entry); return entry; }
  _invalidateBundles() {
    this._bundles.main = this._bundles.mainDirect = this._bundles.zPre = null;
    this._bundles.shadow[0] = this._bundles.shadow[1] = null;
  }
  _nullCaches() {
    this._skyBaker = this._skyLoading = this._culler = this._cullerLoading = this._ribbons = this._ribbonsLoading
      = this._pointCloud = this._sprites = this._pointCloudLoading = this._ext = this._extLoading
      = this._worldPasses = this._worldPassesProm = this._preSkin = this._tsProf = null;
  }
  _destroyCaches() {
    this._invalidateBundles();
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
        throw new Error('[Gelatin] The graphics card was lost while the renderer was starting.');
      } catch (e) {
        if (!this.deviceLost || this.disposed || left === 1) { this._free(); throw e; }
        this.opts.gpu = null;
      }
    }
    // No throwaway empty GpuScene allocated in init()! `setScene()` allocates the real scene once.
    this.initialized = true;
    opsMod?.applyInitOptions(this);
    this._loadHdri();
    return (this._info = {
      backend: 'webgpu', swapFormat: this.swapFormat, bakeTimeMs: this.pbrBaker.bakeTimeMs, materialLayers: this.pbrBaker.layerCount,
      msaa: this._settings.msaa, ssao: this._settings.ssao, ssgi: this._settings.ssgi, shadowCascades: 2, adapterInfo: this.adapter.info ?? null,
    });
  }

  _openDevice() { return ops().then((m) => m.openGpuDevice(this)); }

  _stillWanted() { if (this.disposed) throw new Error('[Gelatin] The renderer was disposed while it was starting.'); }

  /** Everything that lives on the graphics card and does not depend on the scene. Defers heavy pipelines & PBR baking until needed! */
  async _boot() {
    this._textures?.dispose(); this._textures = this._pipes = null;
    this._oceanIfft?.destroy(); this._oceanIfft = null;
    this._shoreMap?.destroy(); this._shoreMap = null;
    this._oceanFallback?.destroy(); this._oceanFallback = null;
    this._destroyCaches(); this._freeTargets(); this._inFlight = 0; this._fullWarmed = false; this._scValid = this._lcValid = false; this._localShadowCache.length = 0;
    this._sunShadowDirty = this._sunShadowInvalid = true; this._staticSunCount = 0; this._lastShadowVer = -1;
    await this._openDevice();
    this._stillWanted();
    const d = this.device, s = this._settings;
    opsMod.setupDeviceLifecycle(this, d);
    opsMod.initTimestampProfilerOp(this);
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
      : Promise.resolve(opsMod.makeStubBakerOp(this, d));

    this._hdri = null;

    const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const DEPTH = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, smooth = { magFilter: 'linear', minFilter: 'linear' };
    const clamped = { ...smooth, addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' };
    this._sRep = d.createSampler({ ...smooth, mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 4 });
    this._sClm = d.createSampler({ ...clamped, mipmapFilter: 'linear' });
    this._sCmp = d.createSampler({ ...clamped, compare: 'less-equal' });

    for (const [k, sz, u, lb] of [
      ['_frameBuffer', FRAME_UNIFORM_BYTES + 128, UNIFORM, 'frame-uniforms'],
      ['_lightMatrixBuffer', MAX_LOCAL_SHADOWS * 64, UNIFORM, 'local-shadow-mats'], ['_lightBuffer', MAX_CLUSTER_LIGHTS * 64, STORAGE, 'cluster-lights'],
      ['_clusterBuffer', (CLUSTER_COUNT + 2) * 8, STORAGE, 'cluster-grid'], ['_clusterList', CLUSTER_COUNT * CLUSTER_MAX_LIGHTS * 4, GPUBufferUsage.STORAGE, 'cluster-indices'],
      ['_pickBuffer', 256, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'pick-readback'], ['_ddgiFallbackBuf', 144, UNIFORM, 'ddgi-fallback'],
    ]) this[k] = this._buffer(sz, u, null, lb);
    this._blurBuffer = this._bloomBuffer = null;
    const cascades = new Uint32Array((2 + MAX_LOCAL_SHADOWS) * 64);
    for (let k = 0; k < 2 + MAX_LOCAL_SHADOWS; k++) cascades[k * 64] = k;
    this._cascadeBuffer = this._buffer(cascades.byteLength, UNIFORM, cascades, 'shadow-cascades');

    // Defer full-size sunShadow allocation if shadows are disabled; depth16unorm halves shadow VRAM & bandwidth (baseline WebGPU 1.0 legal).
    this._sunShadow = this._texture(s.shadows ? this._shadowSize : 1, s.shadows ? this._shadowSize : 1, 'depth16unorm', DEPTH, 1, 2, 'sun-shadow-map');
    this._localShadow = this._texture(1, 1, 'depth16unorm', DEPTH, 1, 1, 'local-shadow-map');
    this._sunSlices = this._slices(this._sunShadow, 2); this._localShadowSlices = null;
    this._lightsDirty = true; this._localShadows = 0; this._prevViewProj = null;

    const pipes = this._makePipes();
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
    this._hdriFallback = opsMod.makeInlineHdriFallback(d);
    this._pipes = pipes;
    this._textures = opsMod.makeStubTexturesOp(this, d, baker, TEXTURE_SLOTS);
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

  /** Exponential-backoff TDR / device-loss recovery delegated to lazy renderer-ops.mjs. */
  _recover() { return ops().then((m) => m.runRecover(this, KINDS)); }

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
    const l = this._world?.lists, p = this._pipes;
    if (!l || !p) return [];
    const dr = !forceHdr && this._canUseDirectPath(l, this._working('render'), {}, null), o = [dr ? 'skyDirect' : 'sky'];
    const add = (k) => { if (k && p.isTrimmable(k)) o.push(k); };
    for (const it of l.main) add(dr && PBR_BASE_RE.test(it.pipe) ? `${it.pipe}Direct` : it.pipe);
    for (const sc of this._world.scatter) add(dr && DIRECT_SCATTER_RE.test(sc.pipe) ? `${sc.pipe}Direct` : sc.pipe);
    for (const g of l.glass) { add(g.back); add(g.pipe); }
    return [...new Set(o)];
  }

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
    return new Pipelines(this.device, {
      msaa: this._settings.msaa, swapFormat: this.swapFormat, depthFormat: this._depthFormat, layouts, maxFieldPipelines: this.opts.maxFieldPipelines ?? 64,
      onReady: () => { this._invalidateBundles(); this.invalidateSunShadow(); this.opts.onNeedsFrame?.(); },
    });
  }

  _rebuildForMsaa(nextMsaa) { opsMod?.rebuildForMsaaOp(this, nextMsaa, KINDS); }

  _hdr(fn, ...a) { return hdrFrameMod ? hdrFrameMod[fn](this, ...a) : loadHdrFrame().then((m) => m[fn](this, ...a)); }

  _worldNeedsStencil() {
    if (this.opts.stencil || this._anyMat((l) => l?.stencil)) return true;
    for (const c of this._passes.render.values()) if (!c.broken && c.desc?.stencil) return true;
    return false;
  }

  _ensureStencilFormat(want) {
    const on = Boolean(want);
    if (this._stencilActive === on) return false;
    this._stencilActive = on; this._depthFormat = on ? 'depth24plus-stencil8' : 'depth32float';
    if (!this.device || this.deviceLost || this.disposed) return true;
    this._hdr('rebuildForStencil', KINDS);
    return true;
  }

  _setPost(name, on) {
    const enabled = Boolean(on);
    this._settings[name] = enabled;
    if (name === 'taa' && enabled && this._settings.msaa > 1) this._rebuildForMsaa(1);
    return !enabled || !this._pipes ? Promise.resolve() : this._hdr('runSetPost', name);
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

  _loadOp(k, lk, fn) { return this[k] || this.disposed || this.deviceLost || !this.device || !this._pipes ? Promise.resolve() : (this[lk] ??= ops().then((m) => m[fn](this))); }
  _ensureSkyBaker() { this._loadOp('_skyBaker', '_skyLoading', 'loadSkyBakerOp'); }
  _ensureCuller() { this._loadOp('_culler', '_cullerLoading', 'loadCullerOp'); }
  _ensureRibbons() { return this._loadOp('_ribbons', '_ribbonsLoading', 'loadRibbonsOp'); }
  _ensurePoints() { return this._loadOp('_pointCloud', '_pointCloudLoading', 'loadPointCloudOp'); }

  // --- the scene ---

  _computeSceneTraits(w, e = this._settings.environment, s = this._settings, hdri = Boolean(this._hdri?.isActive || e.hdri), shadow = s.shadows ? e.shadowStrength : 0, clip = this._hasClip(w)) {
    const st = e.preset === 'studio';
    return ((w?.traits ?? 0) & ~CLIP_BIT) | (clip ? CLIP_BIT : 0) | (st ? 1 : 2) | (st && e.softboxes.some((b) => b?.intensity > 0) ? 4 : 0)
      | (hdri ? 8 : 0) | (e.cloudCoverage > 0 ? 16 : 0) | (e.fogDensity > 0 ? 32 : 0) | (shadow > 0 ? 64 : 0) | (s.lights.length > 0 ? 128 : 0)
      | (s.lights.length > MAX_UNIFORM_LIGHTS ? 256 : 0) | (this._localShadows > 0 || s.lights.some((l) => l?.castShadow) ? 512 : 0) | (s.aov !== 0 ? 1024 : 0) | (this._worldPasses?.ddgiActive ? DDGI_TRAIT_BIT : 0);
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
      s.ssao || s.ssgi || s.ssr || s.taa || s.contactShadows || (checkBloom && e.bloomStrength > 0.001)
      || s.aov !== 0 || this._hasHdrRenderPass() || visNeedsHdr || this._drsScale < 0.999
      || this._preLightingHook || this._motionRequests > 0 || this._ext?.needsHdr || this._oceanIfft || this._worldPasses?.vsmActive || this._worldPasses?.rvtActive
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
    const scene = asScene(input), env = normalizeEnvironment(scene.environment ?? this.opts.environment);
    if (!this.initialized) {
      this._pendingScene = scene;
      this._applyEnvironment(env); this.setLights(scene.lights);
      return Promise.resolve(this._recovery);
    }
    this._world?.dispose(); this._textures.restart(); this._invalidateBundles();
    this._resetOrigin(this.opts.floatingOrigin?.update ? this.opts.floatingOrigin : { sectorSize: this._floatingOrigin.sectorSize });
    this._prevViewProj64 = null;
    try { this._world = this._makeWorld(scene); } catch (e) { this._world = this._makeWorld({ objects: [] }); this._sync(); throw e; }
    const wantStencil = this._worldNeedsStencil();
    this._ensureStencilFormat(wantStencil);
    this._applyEnvironment(env); this.setLights(scene.lights);
    // Pass scene traits & simplicity flags BEFORE compiling pO/sky/shO so frame 0 compiles each ONCE!
    this._world.traits = this._computeSceneTraits(this._world);
    this._pipes.traits = this._world.traits;
    this._pipes.simpleFlags = this._computeSimpleFlags(this._world);
    this._scValid = this._lcValid = false; this._localShadowCache.length = 0;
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
    const lists = this._world.lists, direct = this._canUseDirectPath(lists, this._working('render'), {}, null);
    const { trimNeed, plainNeed } = opsMod.planBootPipesOp(this, direct, lists, DIRECT_PIPE_RE, DIRECT_SCATTER_RE, ZPRE_MAP, MAX_UNIFORM_LIGHTS);
    const bootWaits = [syncWait, this._pipes.ensureTrimmed([...new Set(trimNeed)], this._world.traits)];
    if (!direct || wantStencil) {
      bootWaits.push(loadHdrFrame().then(() => {
        if (!this.disposed && !this.deviceLost && this._pipes) { this._ensureOptionalTargets(!direct); this._bind(); }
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
    all.catch((e) => { if (!this.disposed && !this.deviceLost) console.error('[Gelatin] A part of the scene could not be prepared:', e); });
    return all;
  }

  whenTexturesReady() { return this._recovery ? this._recovery.then(() => this.whenTexturesReady()) : this._loaded(); }
  whenReady() { return this.whenTexturesReady(); }
  _loaded() { return ops().then((m) => m.runWhenLoaded(this)); }
  getLoadErrors() {
    if (this.initialized) this._sync();
    return this._textures ? [...this._textures.errors] : [];
  }

  // Override SceneEdits helpers so calling addObject/etc. right after init() before setScene() lazily initializes empty world.
  addObject(object) { this._ensureWorld(); const ok = super.addObject(object); if (ok) this._syncSimpleFlags(); return ok; }
  updateMaterial(ref, patch) { const ok = super.updateMaterial(ref, patch); if (ok) this._syncSimpleFlags(); return ok; }
  updateScatter(id, packedSubArray, recordOffset = 0) { return opsMod ? opsMod.runUpdateScatter(this._world, id, packedSubArray, recordOffset, warnOnce) : false; }
  setMaterialTextures(ref, viewsMap) { return opsMod ? opsMod.runSetMaterialTextures(this._world, ref, viewsMap, warnOnce) : false; }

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
    if (!this._pipes || this.deviceLost || this.disposed || !this._halves) return false;
    const rt = this._rt, s = this._settings, w = this.width, h = this.height, msaa = s.msaa;
    const DRAW = GPUTextureUsage.RENDER_ATTACHMENT, READ = GPUTextureUsage.TEXTURE_BINDING, SRC = GPUTextureUsage.COPY_SRC, DST = GPUTextureUsage.COPY_DST;
    const wantHdr = needHdr || needSeeThrough || this._wantHdr(this._world != null || this.opts.environment != null);
    let added = false;

    if (!rt.d) {
      this._target('d', w, h, this._depthFormat, DRAW | READ | (msaa === 1 && !this._stencilActive ? SRC : 0), msaa);
      rt.dDepthV = this._stencilActive ? rt.d.createView({ aspect: 'depth-only' }) : rt.dv;
      rt.dStencilV = this._stencilActive && msaa > 1 ? rt.d.createView({ aspect: 'stencil-only' }) : null;
      added = true;
    }
    if (wantHdr) {
      const hadH = Boolean(rt.h);
      if (hdrFrameMod) {
        added ||= hdrFrameMod.ensureHdrTargets(this, needTransDepth);
        if (!hadH && rt.h) this._kickHdr(needSeeThrough, needTransDepth, true);
      } else {
        this._kickHdr(needSeeThrough, needTransDepth, true);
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
    this._taaReset = true; this._hasDepth = false; this.invalidateSunShadow();
    this._ensureOptionalTargets();
    this._ext?.resize?.(w, h);
    this._writePost(); this._bind();
  }

  _freeTargets() {
    destroyAll(Object.values(this._rt)); this._rt = {};
    this._rttDepth?.destroy(); this._rttDepth = this._rttDepthView = null;
  }

  _writePost() {
    if (hdrFrameMod && this._halves && this.device && !this.deviceLost) hdrFrameMod.writePostUniforms(this);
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
    const dg = this._worldPasses?.getDdgiBindings?.();
    const bg = {
      frameOnly: g('frameOnly', frame),
      sky: g('sky', frame, envSrc.bgView ?? envSrc.envView, envSrc.sampler),
      shadow: Array.from({ length: 2 + MAX_LOCAL_SHADOWS }, (_, k) => g('sh', frame, materials, main.albedoView, rep, part(this._cascadeBuffer, k, 16), matrices, xA, ext)),
      mainScene: g('mainScene', frame, materials, main.albedoView, main.normalView, main.ormView, rep, sun, this._sCmp, ...lights, envSrc.envView, envSrc.irrView, envSrc.sampler, xA, xN, xO, ext, matrices, local, [23, dg?.irrView ?? plain.albedo.view], [24, dg?.distView ?? plain.albedo.view], [25, { buffer: dg?.uniformBuf ?? this._ddgiFallbackBuf }]),
      cl: g('cl', frame, ...lights),
      mi: g('mi', { buffer: w.instances.buffer }),
      pk: g('pk', frame, materials, main.albedoView, rep, xA, ext),
      dRes: this._settings.msaa > 1 && (rt.dDepthV ?? rt.dv) ? g('dr', rt.dDepthV ?? rt.dv) : null,
      dCopy1x: this._stencilActive && this._settings.msaa === 1 && rt.dDepthV ? g('dCopy', rt.dDepthV) : null,
      dCopyToTd: this._stencilActive && this._settings.msaa > 1 && rt.odv ? g('dCopy', rt.odv) : null,
      stRes: this._stencilActive && this._settings.msaa > 1 && rt.dStencilV ? g('stRes', rt.dStencilV) : null,
    };
    if (rt.h && hdrFrameMod) {
      hdrFrameMod.bindHdrGroups(this, { g, part, frame, materials, ext, main, xA, xO, lights, matrices, envSrc, sun, local, bg });
    }
    this._bg = bg;
    this._invalidateBundles();
  }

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

  _dropPass(kind, id) {
    const entry = this._passes[kind].get(id);
    if (entry) {
      this._passes[kind].delete(id);
      if (entry.needsVelocity) this.requestMotionVectors(false);
      if (entry.needsDepth) this.requestDepthResolve(false);
      freePass(entry);
      if (kind === 'shadow') this.invalidateSunShadow();
    }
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
    const s = this._settings, e = s.environment, eye = cam.pos ?? cam.position ?? cam.eye ?? [0, 3, 10], target = cam.target ?? cam.lookAt ?? [0, 0, 0], rawUp = cam.up ?? [0, 1, 0];
    const roll = Number.isFinite(cam.roll) ? cam.roll : 0;
    const camUp = roll && !cam.view ? applyCameraRoll(eye, target, rawUp, roll) : rawUp;
    const principalOffset = cam.principalOffset ?? null;
    const given = cam.fovY ?? cam.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given;
    const aspect = Math.max(1, viewport?.[2] ?? this.width) / Math.max(1, viewport?.[3] ?? this.height), near = cam.near ?? 0.05, far = cam.far ?? 1500;
    const steady = this._steadyViewProj, vp = this._viewProj, taa = this._has('taa') && !viewport;

    const fo = this._floatingOrigin, sSec = fo.sectorSize, prevOx = this._rteOrigin[0], prevOy = this._rteOrigin[1], prevOz = this._rteOrigin[2];
    const maxAbs = Math.max(Math.abs(Number(eye[0] ?? 0)), Math.abs(Number(eye[1] ?? 0)), Math.abs(Number(eye[2] ?? 0)));
    const useRte = this._rteActive ? maxAbs >= sSec * 0.5 : maxAbs >= sSec;
    this._rteActive = useRte;
    const upd = fo.update(eye, useRte);
    const ox = useRte ? upd.rteOrigin64[0] : 0, oy = useRte ? upd.rteOrigin64[1] : 0, oz = useRte ? upd.rteOrigin64[2] : 0;
    const rteChanged = ox !== prevOx || oy !== prevOy || oz !== prevOz;
    this._trueAltitudeY64 = Number(eye[1] ?? 0);
    this._rteShifted = rteChanged;
    if (rteChanged) {
      this._world.setRteOrigin(ox, oy, oz);
      this._world.instances.flush();
      this._lightsDirty = true;
      this._lightsVersion++;
      this._scValid = false;
      this.invalidateSunShadow();
      fo.packParticleShiftDelta(this._particleShiftDelta);
    } else {
      this._particleShiftDelta.fill(0);
    }
    const eyeRel = useRte ? [eye[0] - ox, eye[1] - oy, eye[2] - oz] : eye;
    const targetRel = useRte ? [target[0] - ox, target[1] - oy, target[2] - oz] : target;

    if (this._prevViewProj) {
      if (rteChanged && this._prevViewProj64) rebasePrevVp(this._prevViewProj64, [prevOx, prevOy, prevOz], [ox, oy, oz], this._prevViewProj);
      else this._prevViewProj.set(steady);
    }
    const activeProj = cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, this._projection, principalOffset);
    if (useRte) {
      mat4.lookAt(eyeRel, targetRel, camUp, this._v64);
      mat4.multiply(activeProj, this._v64, this._vp64);
      for (let i = 0; i < 16; i++) steady[i] = this._vp64[i];
    } else {
      const whole = cam.viewProjReversedZ ?? cam.viewProj;
      if (whole) steady.set(whole);
      else mat4.multiply(activeProj, cam.view ?? mat4.lookAt(eye, target, camUp, this._view), steady);
      for (let i = 0; i < 16; i++) this._vp64[i] = steady[i];
    }
    this._prevViewProj ??= Float32Array.from(steady);
    this._prevViewProj64 ??= new Float64Array(16);
    this._prevViewProj64.set(this._vp64);
    vp.set(steady);
    const drsActive = !viewport && !this._aside && this._drsScale < 0.999;
    const drsW = drsActive ? (this.width >= 2 ? Math.max(2, Math.round(this.width * this._drsScale) & ~1) : 1) : this.width;
    const drsH = drsActive ? (this.height >= 2 ? Math.max(2, Math.round(this.height * this._drsScale) & ~1) : 1) : this.height;
    let jx = 0, jy = 0;
    const tu = !viewport ? this._ext?.state?.taau : null;
    if (tu) { const j = tu.getJitter(this._frame); this._taauJitter = j; jx = j.ndcX; jy = j.ndcY; }
    else {
      this._taauJitter = null;
      if (taa) { const k = this._frame & 15; jx = (HALTON_X[k] - 0.5) * (2 / drsW); jy = (HALTON_Y[k] - 0.5) * (2 / drsH); }
    }
    if (jx || jy) for (let c = 0; c < 16; c += 4) { vp[c] += jx * steady[c + 3]; vp[c + 1] += jy * steady[c + 3]; }
    mat4.invert(vp, this._invViewProj);

    const ahead = vec3.normalize(vec3.sub(targetRel, eyeRel)), right = vec3.normalize(vec3.cross(ahead, camUp)), up = vec3.cross(right, ahead), tan = Math.tan(fov / 2);
    const offX = principalOffset ? (Number(principalOffset[0]) || 0) : (activeProj[15] === 0 ? -(activeProj[8] || 0) : 0);
    const offY = principalOffset ? (Number(principalOffset[1]) || 0) : (activeProj[15] === 0 ? -(activeProj[9] || 0) : 0);
    const vsmOn = Boolean(this._worldPasses?.vsmActive);
    const sun = e.sunDir, shadow = s.shadows && !vsmOn ? e.shadowStrength : 0, distance = Math.max(0.2, vec3.dist(eyeRel, targetRel)), last = this._lastPose;
    if (!this._aside) {
      if (last && (vec3.dist(eye, last.eye) > distance * 0.5 || vec3.dot(ahead, last.ahead) < 0.7)) this._hasDepth = false;
      this._lastPose = { eye: [eye[0], eye[1], eye[2]], ahead };
    }

    const [sun0, sun1] = this._sunMatrices;
    let sharpRadius = 1, sharpAhead = 1, wideRadius = 1, singleCascade = false, sunDirty = false;
    if (shadow > 0.001 && opsMod) {
      ({ singleCascade, sharpRadius, sharpAhead, wideRadius, sunDirty } = opsMod.updateSunShadows(this, e, sun, eyeRel, targetRel, useRte, ox, oy, oz));
    } else {
      this._shadowArea = null;
      this._activeSunCascades = 0;
    }
    this._sunShadowDirty = sunDirty;
    extractReversedZFrustumPlanes(steady, this._frustum);

    const f = this._fF, u = this._fU, smooth = s.aov === 0, hdri = this._hdri?.isActive ? this._hdri : null;
    const skyBaked = !hdri && e.preset !== 'studio' && e.cloudCoverage > 0.01 && Boolean(this._skyBaker);
    f.set(vp, 0); f.set(this._invViewProj, 16); f.set(sun0, 32);
    const sx = tan * aspect, rx = right[0] * sx, ry = right[1] * sx, rz = right[2] * sx, ux = up[0] * tan, uy = up[1] * tan, uz = up[2] * tan;
    const vpW = this._aside && viewport ? viewport[2] : drsW, vpH = this._aside && viewport ? viewport[3] : drsH;
    const bgCol = e.backgroundColor, isStudio = e.preset === 'studio', szC = isStudio && bgCol ? bgCol : e.skyZenith;
    f.set([
      eyeRel[0], eyeRel[1], eyeRel[2], time, rx, ry, rz, near, ux, uy, uz, far,
      ahead[0] - offX * rx - offY * ux, ahead[1] - offX * ry - offY * uy, ahead[2] - offX * rz - offY * uz, fov,
      vpW, vpH, 1 / vpW, 1 / vpH, sun[0], sun[1], sun[2], e.sunIntensity,
      e.sunColor[0], e.sunColor[1], e.sunColor[2], e.ambientIntensity,
      szC[0], szC[1], szC[2], e.cloudCoverage,
      e.skyHorizon[0], e.skyHorizon[1], e.skyHorizon[2], this._ext?.froxelFogActive ? 0 : e.fogDensity,
      e.groundColor[0], e.groundColor[1], e.groundColor[2], e.fogHeightFalloff,
      e.waterLevel - oy, e.windSpeed, e.windDir[0], e.windDir[1],
      e.exposure, e.bloomStrength, e.bloomThreshold, e.vignette,
    ], 48);
    const wetH = this._oceanIfft?.shoreWetness ?? 0;
    const wetBits = wetH > 0.001 ? ((1 << 27) | ((clamp(Math.round(wetH / 0.2), 1, 15) & 15) << 28)) : 0;
    u[96] = ENV_MODES[e.preset]; u[97] = s.aov; u[98] = s.lights.length; u[99] = ((this._frame & 0x007fffff) | (bgCol ? (1 << 23) : 0) | ((this._toneMode & 3) << 24) | ((s.contactShadows || vsmOn) && smooth ? (1 << 26) : 0) | wetBits) >>> 0;
    for (let k = 0; k < 3; k++) {
      const b = e.softboxes[k], o = 100 + k * 8;
      f.set(b ? [...b.dir, b.intensity, ...b.color, b.width] : [0, 1, 0, 0, 0, 0, 0, 0.28], o);
    }
    if (!isStudio && bgCol) f.set(bgCol, 120);
    f.set([this._shadowSize, e.shadowNormalBias ?? clamp(sharpRadius * 0.0018, 0.00012, 0.036), 0.00055, shadow], 124);
    const ld = this._lightsDirty;
    if (ld) { this._writeLights(); this._hadLights = s.lights.length > 0; }
    if (ld || this._hadLights) f.set(this._lightData.subarray(0, MAX_UNIFORM_LIGHTS * 16), 128);
    if (s.lights.length > MAX_UNIFORM_LIGHTS) opsMod?.updateClusterZBounds(this, eyeRel, ahead, near, far, MAX_CLUSTER_LIGHTS, CLUSTER_COUNT);
    f.set(sun0, 256); f.set(sun1, 272);
    const xe = this._ext?.state?.xegtao, prevT = this._aside ? time : this._prevTime;
    f.set([
      singleCascade ? 1e9 : sharpAhead + sharpRadius * 0.85, e.shadowNormalBias ?? clamp(wideRadius * 0.002, 0.00015, 0.068), 0.00075, singleCascade ? 1.0 : sharpRadius * 0.3,
      Number((s.ssao || s.ssgi || Boolean(xe)) && smooth), xe ? (e.ssaoStrength || 1.0) : (s.ssao ? e.ssaoStrength : 0), xe ? (xe.aoOnly ? 0 : (xe.giGain ?? 1.0)) : (s.ssgi ? e.ssgiStrength : 0), e.ssaoRadius,
    ], 288);
    f.set(this._prevViewProj, 296);
    f.set([
      hdri ? e.hdriIntensity : skyBaked ? 1.0 : 0, hdri ? e.hdriRotation : 0, hdri ? Math.max(0, (hdri.mipCount || 6) - 1) : skyBaked ? Math.max(0, this._skyBaker.mipCount - 1) : 0, hdri ? (e.hdriBackground ? 2 : 1) : skyBaked ? 0.5 : 0,
      this._has('ssr') ? e.ssrStrength : 0, taa ? (this._taaReset ? 1 : 0.1) : 0, jx, jy,
      prevT, Math.max(0, time - prevT), drsActive ? drsW / this.width : 1.0, drsActive ? drsH / this.height : 1.0,
    ], 312);
    this._packClipPlanes(ox, oy, oz, useRte);
    this.device.queue.writeBuffer(this._frameBuffer, 0, this._frameData);
    this._uploadBytesFrame += this._frameData.byteLength;

    this._world.traits = this._computeSceneTraits(this._world, e, s, Boolean(hdri), shadow, u[324] > 0);
    this._farTexel = (2 * wideRadius) / Math.max(this._shadowSize, 256);
    return eyeRel;
  }

  _packClipPlanes(ox, oy, oz, useRte) {
    const f = this._fF, u = this._fU, cp = this._clipPlanes?.length ? this._clipPlanes.slice(0, 6) : [];
    const sceneMask = cp.length ? (1 << cp.length) - 1 : 0, byS = this._world?.bySource, mf = this._world?.materials?.f32;
    let dirty = false;
    if (byS) for (const me of byS.values()) {
      let mask = 0;
      if ((me.users > 0 || me.declared) && me.look?.clipPlanes?.length) for (const p of me.look.clipPlanes) {
        let i = cp.findIndex((q) => Math.abs(q[0] - p[0]) + Math.abs(q[1] - p[1]) + Math.abs(q[2] - p[2]) + Math.abs(q[3] - p[3]) < 1e-5);
        if (i < 0 && cp.length < 6) i = cp.push(p) - 1;
        if (i >= 0) mask |= 1 << i;
      }
      if (mask !== (me._clipMask ?? 0)) {
        me._clipMask = mask;
        if (me.slot >= 0 && mf) { const o = me.slot * 40 + 38; mf[o] = ((mf[o] | 0) & ~(63 << 16)) | (mask << 16); this._world.materials.touch(me.slot); dirty = true; }
      }
    }
    if (dirty) this._world.materials.flush();
    u[324] = cp.length; u[325] = sceneMask; u[326] = u[327] = 0;
    f.fill(0, 328, 352);
    for (let i = 0; i < cp.length; i++) { const p = cp[i]; f.set([p[0], p[1], p[2], useRte ? p[3] + p[0] * ox + p[1] * oy + p[2] * oz : p[3]], 328 + i * 4); }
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
        this._localShadow = this._texture(LOCAL_SHADOW_SIZE, LOCAL_SHADOW_SIZE, 'depth16unorm', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, MAX_LOCAL_SHADOWS, 'local-shadow-map');
        this._localShadowSlices = this._slices(this._localShadow, MAX_LOCAL_SHADOWS);
        this._bind();
      }
      q.writeBuffer(this._lightMatrixBuffer, 0, this._lightMatrices);
      this._uploadBytesFrame += this._lightMatrices.byteLength;
    }
    if (lights.length > MAX_UNIFORM_LIGHTS) {
      q.writeBuffer(this._lightBuffer, 0, this._lightData, 0, lights.length * 16);
      this._uploadBytesFrame += lights.length * 64;
    }
  }

  /** Draw the items of one list of the scene. Supports uint16/uint32 indices, instanced skeletal crowds, PreSkin, ribbon lines, point clouds, sprites, wireframe, render-state variants & stencil. */
  _draw(pass, items, direct = false, rttFormat = null, syncFallback = false, passOpts = null) {
    if (!items?.length) return 0;
    const w = this._world, preSkin = this._preSkinActive && !direct ? this._preSkin : null;
    const isShadow = Boolean(passOpts?.isShadow), isPick = Boolean(passOpts?.pick), clipSh = isShadow && this.hasClipPlanes;
    const fmt = isPick ? 'r32uint' : (rttFormat ?? (direct ? this.swapFormat : 'rgba16float')), dr = Boolean(direct || rttFormat);
    const ms = passOpts?.sampleCount ?? (isPick || rttFormat ? 1 : this._settings.msaa);
    const dsFmt = passOpts?.depthFormat ?? (isPick || rttFormat ? 'depth32float' : this._depthFormat);
    const dOpt = isPick ? { depthFormat: dsFmt, pick: true, pickLayout: passOpts.pickLayout } : { depthFormat: dsFmt };
    let pipe = null, skinned = null, calls = 0, vbBound = false, curIdxFmt = null, ribSlot = 0, ptSlot = 0, spSlot = 0;
    const rst = () => { pipe = skinned = curIdxFmt = null; vbBound = false; };
    for (const it of items) {
      if (!it.n) continue;
      const look = it.r?.material?.look;
      if (!isShadow) {
        const sub = (it.pipe === 'pPoint' || it.isPoint) ? [this._pointCloud, ptSlot] : (it.pipe === 'pSprite' || it.isSprite || look?.billboard) ? [this._sprites, spSlot] : null;
        if (sub?.[0]) { calls += sub[0].drawItem(pass, it, sub[0] === this._pointCloud ? ptSlot++ : spSlot++, w, dr, fmt, ms, dOpt); rst(); continue; }
        const isWire = (!it.sk && look?.wireframe && !it.pipe?.startsWith('pk')) || it.pipe === 'pWire';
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
      if (preSkin && it.sk && !it.uniforms && !hasCustomRenderState(look)) {
        const pc = preSkin.drawItem(pass, it, w, this._pipes, this._bg.mi, rttFormat);
        if (pc >= 0) { calls += pc; rst(); continue; }
      }
      if (!vbBound) { pass.setVertexBuffer(0, w.vertexBuffer); vbBound = true; }
      const idxFmt = it.mesh.indexFormat ?? 'uint32';
      if (idxFmt !== curIdxFmt) { curIdxFmt = idxFmt; pass.setIndexBuffer(idxFmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, idxFmt); }
      if (it.sk !== skinned) {
        skinned = it.sk;
        if (skinned) { pass.setVertexBuffer(1, w.skinBuffer); pass.setVertexBuffer(2, w.extraBuffer); }
        else { pass.setVertexBuffer(1, w.extraBuffer); pass.setBindGroup(1, this._bg.mi); }
      }
      if (skinned) pass.setBindGroup(1, it.crowdSkin ? w.crowdSkinGroup : it.r.skinGroup);
      if (it.uniforms) pass.setBindGroup(2, it.uniforms);
      const rawPipe = clipSh && CLIP_SH_RE.test(it.pipe) ? `${it.pipe}Clip` : it.pipe;
      const pipeNames = it.back ? [it.back, rawPipe] : [rttFormat ? rawPipe : (direct && DIRECT_PIPE_RE.test(rawPipe) ? `${rawPipe}Direct` : rawPipe)];
      const customState = !isShadow && !isPick && !rttFormat && !rawPipe?.startsWith('pk') && hasCustomRenderState(look);
      for (const p of pipeNames) {
        const made = rttFormat
          ? this._pipes.rtt(p, rttFormat)
          : (customState ? this._pipes.stateVariant(p, look, { sampleCount: ms, depthFormat: dsFmt, colorFormat: fmt }) : (this._pipes.use(p) ?? (syncFallback && PBR_BASE_RE.test(p) ? this._pipes.get(p) : null)));
        if (!made) continue;
        if (made !== pipe) { pipe = made; pass.setPipeline(made); }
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
  _tryExecuteBundle(pass, slotKey, items, colorFormats, sampleCount, mainGroup, direct) {
    if (typeof this.device.createRenderBundleEncoder !== 'function' || !items.length || this._preSkinActive) return -1;
    const isShadow = typeof slotKey === 'number';
    if (isShadow && this.hasClipPlanes) return -1;
    // Skip bundle caching only if an item uses dynamic stencil/ribbon/point/sprite/custom state or isn't compiled yet.
    for (const it of items) {
      const l = it.r?.material?.look;
      if (it.noBundle || it.pipe === 'pLine' || it.pipe === 'pLineStrip' || it.pipe === 'pPoint' || it.pipe === 'pSprite' || (!isShadow && (l?.wireframe || l?.billboard || hasCustomRenderState(l)))) return -1;
    }
    let cached = isShadow ? this._bundles.shadow[slotKey] : this._bundles[slotKey];
    if (!cached) {
      if (items.some((it) => !this._pipes.use(direct && DIRECT_PIPE_RE.test(it.pipe) ? `${it.pipe}Direct` : it.pipe))) return -1;
      const enc = this.device.createRenderBundleEncoder({ label: isShadow ? `bundle-sh-${slotKey}` : `bundle-${slotKey}`, colorFormats, depthStencilFormat: isShadow ? 'depth16unorm' : this._depthFormat, sampleCount });
      enc.setBindGroup(0, mainGroup);
      const calls = this._draw(enc, items, direct, null, false, { isShadow, depthFormat: isShadow ? 'depth16unorm' : this._depthFormat, sampleCount });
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
    let calls = 0, curIdxFmt = null;
    for (const s of w.scatter) {
      if (s.hidden) continue;
      const name = pipeOf(s), p = name && this._pipes.use(name);
      if (!p) continue;
      if (!calls) { pass.setVertexBuffer(0, w.vertexBuffer); pass.setVertexBuffer(1, w.extraBuffer); }
      const idxFmt = s.mesh.indexFormat ?? 'uint32';
      if (idxFmt !== curIdxFmt) { curIdxFmt = idxFmt; pass.setIndexBuffer(idxFmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, idxFmt); }
      pass.setPipeline(p); draw(s); calls++;
    }
    return calls;
  }

  _drawShadow(enc, slot, view, ctx, planes = null, prefiltered = null) {
    const shPlanes = planes ?? (slot < 2 ? this._sunPlanes[slot] : null);
    let drawList = prefiltered, allVisible = false;
    if (!drawList) {
      if (shPlanes && opsMod) {
        const res = opsMod.filterShadowItemsOp(this, this._world.lists.shadow, shPlanes, this._shVisTmp);
        drawList = this._shVisTmp; allVisible = res.allVisible;
        if (slot < 2) this._shadowStats.sunCulled += res.culled;
      } else {
        drawList = this._world.lists.shadow; allVisible = true;
      }
    }
    const p = enc.beginRenderPass({
      label: slot < 2 ? `sun-shadow-c${slot}` : `local-shadow-${slot - 2}`,
      ...(this._tsWrites(slot === 0 ? 'shadow0' : slot === 1 ? 'shadow1' : null) ?? {}),
      colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    const bgSh = this._bg.shadow[slot];
    let calls = slot < 2 && allVisible ? this._tryExecuteBundle(p, slot, this._world.lists.shadow, [], 1, bgSh, false) : -1;
    if (calls < 0) {
      p.setBindGroup(0, bgSh);
      calls = this._draw(p, drawList, false, null, false, { isShadow: true });
    }
    const ox = this._rteActive ? this._rteOrigin[0] : 0, oy = this._rteActive ? this._rteOrigin[1] : 0, oz = this._rteActive ? this._rteOrigin[2] : 0;
    calls += this._drawScatter(
      p,
      (s) => ((slot === 1 && s.mesh.bounds.radius < this._farTexel * 0.5) || (shPlanes && opsMod && !opsMod.scatterInFrustumOp(s, shPlanes, ox, oy, oz)) ? null : s.shadow),
      (s) => { p.setBindGroup(1, s.shadowGroup); p.drawIndexed(s.mesh.count, s.count, s.mesh.firstIndex, s.mesh.baseVertex, 0); },
    );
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
    this._uploadBytesFrame = 0;
    this._tsProf?.beginFrame();
    if (this._pipes) this._pipes.currentFrame = this._frame + 1;
    if (!this._aside) { this._prevTime = this._frame === 0 ? time : this._time; this._camera = camera; this._time = time; }
    this._sync();
    this._ensureStencilFormat(this._worldNeedsStencil());
    const s = this._settings, e = s.environment, w = this._world, lists = w.lists;
    const custom = this._working('render'), computes = this._working('compute');
    const viewport = opts.viewport?.length >= 4 ? opts.viewport : null;
    const smooth = s.aov === 0, msaa = s.msaa > 1;
    const seeThrough = lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) + (lists.overlay?.length ?? 0) > 0 || custom.some((c) => c.stage === 'transparent');
    const transWritesDepth = lists.water.length > 0 || custom.some((c) => c.stage === 'transparent' && c.depthWrite);
    const direct = this._canUseDirectPath(lists, custom, opts, viewport);
    const rttTex = opts.targetTexture && typeof opts.targetTexture.createView === 'function' ? opts.targetTexture : null;
    const useDirectRtt = Boolean(rttTex && (
      (!seeThrough && !custom.length && !w.scatter.length && !s.ssao && !s.ssgi && !s.ssr && !s.taa && e.bloomStrength <= 0.001 && s.aov === 0
        && lists.main.every((it) => !it.sk && !it.uniforms && !it.back && DIRECT_PIPE_RE.test(it.pipe)))
      || !hdrFrameMod || !this._rt.h || !lists.main.every((it) => !PBR_BASE_RE.test(it.pipe) || this._pipes.use(it.pipe))
    ));
    this._ensureOptionalTargets(!direct && !useDirectRtt, seeThrough, msaa && transWritesDepth);
    if (!direct && !useDirectRtt && !this._bg.comp) this._bind();
    // Never fall back from an HDR MSAA frame to a 1x swapchain pass paired with 4x rt.dv when rt.smv is absent (WebGPU sampleCount rule).
    if (!useDirectRtt && (direct || !hdrFrameMod || !this._rt.h || !this._pipes.described.comp) && msaa && !this._rt.smv) {
      if (!direct && (!hdrFrameMod || !this._pipes.described.comp)) this._kickHdr(seeThrough, msaa && transWritesDepth);
      return false;
    }

    // Trigger lazy dynamic sky/clouds cubemap + L2 SH baker when procedural clouds are active and no user HDRI is bound.
    if (!this._hdri?.isActive && e.preset !== 'studio' && e.cloudCoverage > 0.01) this._ensureSkyBaker();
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
    const wantGpuCull = this.opts.gpuCull === true || (this.opts.gpuCull !== false && allowAutoCull && ((totalInstances >= AUTO_GPU_CULL_INSTANCES && multiBatch) || w.triangles >= AUTO_GPU_CULL_TRIS));
    if (wantGpuCull) this._ensureCuller();

    const eye = this._writeFrame(camera, time, viewport);
    if (viewport && !this._aside) this._hasDepth = false;
    const rt = this._rt, bg = this._bg, d = this.device, pipes = this._pipes;
    const enc = d.createCommandEncoder({ label: 'frame-encoder' });
    if (this._oceanIfft && !this._aside && hdrFrameMod) hdrFrameMod.updateOceanIfft(this, enc, time, dt);
    if (!this._hdri?.isActive && e.preset !== 'studio' && e.cloudCoverage > 0.01 && this._skyBaker) {
      this._skyBaker.bakeIfNeeded(enc, e, time, this._trueAltitudeY64);
    }

    const ctx = {
      device: d, queue: d.queue, renderer: this, time, prevTime: this._prevTime, dt, camera, frameIndex: this._frame, encoder: enc,
      width: this.width, height: this.height, msaa: s.msaa, frustumPlanes: this._frustum,
      shadowViewProj0: this._sunMatrices[0], shadowViewProj1: this._sunMatrices[1], shadowFrustumPlanes0: this._sunPlanes[0], shadowFrustumPlanes1: this._sunPlanes[1],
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
    for (const c of custom) w.traits |= c.desc.traits?.() ?? 0;
    if (pipes.traits !== w.traits) { pipes.traits = w.traits; this._invalidateBundles(); }
    let calls = 0, triangles = w.triangles;

    if (this._preSkinActive && this._preSkin && w.skinned?.length > 0 && !this._aside) {
      this._preSkin.dispatch(enc, w, this._tsWrites('preSkin'));
    }
    if (computes.length && opsMod) calls += opsMod.runStageComputes(this, enc, 'preShadow', ctx);
    opsMod?.runScatterAndClusterOp(this, enc, eye, w, s, pipes, bg, MAX_UNIFORM_LIGHTS, CLUSTER_COUNT);

    const wantZPrepass = Boolean(!direct && hdrFrameMod?.prepZPrepass(this, lists, MAX_UNIFORM_LIGHTS, ZPRE_MAP));

    // Automatic GPU frustum + Hi-Z culling for large instance counts (>= 512) or heavy scenes (>= 250k tris) — async pipeline warm prevents sync stalls!
    let useGpuCull = false;
    if (wantGpuCull && this._culler && lists.main.length > 0) {
      if (w.cullDirty) { this._culler.syncBatches(lists.main, w.instances.buffer); w.cullDirty = false; }
      const cConsts = pipes.traits >= 0 ? traitConstants(pipes.traits) : null;
      if (this._culler.batches.length > 0 && this._culler.warmAndReady(direct, cConsts, pipes.traits, !wantZPrepass)) {
        const prevDepthView = this._hasDepth ? this.getResolvedDepthView() : null;
        this._culler.dispatch(enc, this._frustum, this._prevViewProj ?? this._steadyViewProj, prevDepthView, Boolean(prevDepthView), this.width, this.height, this._fF[63], this._fF[55], this._tsWrites('cull'));
        useGpuCull = true;
      }
    }

    if (this._shadowArea && this._sunShadowDirty && !this._worldPasses?.vsmActive && (lists.shadow.length + this._working('shadow').length > 0 || w.scatter.some((sc) => !sc.hidden && sc.castShadow))) {
      const sunCount = Math.min(this._sunSlices.length, Math.max(1, this._activeSunCascades));
      for (let k = 0; k < sunCount; k++) calls += this._drawShadow(enc, k, this._sunSlices[k], ctx);
      const allReady = lists.shadow.every((it) => Boolean(pipes.use(this.hasClipPlanes && CLIP_SH_RE.test(it.pipe) ? `${it.pipe}Clip` : it.pipe))) && w.scatter.every((sc) => sc.hidden || !sc.shadow || Boolean(pipes.use(sc.shadow)));
      if (allReady && !this._aside) {
        this._lastSunMat0.set(this._sunMatrices[0]);
        this._lastSunMat1.set(this._sunMatrices[1]);
        this._lastSunDir.set(e.sunDir);
        this._lastShadowVer = w.shadowVersion;
        this._lastShadowSize = this._shadowSize;
        this._sunShadowInvalid = false;
        this._staticSunCount++;
      }
    }
    if (this._localShadows > 0 && opsMod) calls += opsMod.renderLocalShadowsOp(this, enc, ctx);
    else if (this._localShadowCache.length) for (const c of this._localShadowCache) if (c) c.valid = false;
    if (computes.length && opsMod) calls += opsMod.runStageComputes(this, enc, 'preOpaque', ctx);

    const worldDepth = Boolean(this._worldPasses?.needsDepth && !this._aside);
    const drawCustom = (pass, stage, depthWrite, isDirect = false) => {
      let n = 0;
      for (const c of custom) {
        if (c.stage !== stage || (depthWrite !== undefined && c.depthWrite !== depthWrite)) continue;
        const baseP = isDirect && c.directPipeline ? c.directPipeline : c.pipeline;
        const descP = isDirect && c.directDescribed ? c.directDescribed : c.described;
        const tag = isDirect && c.directDescribed ? `passD ${c.serial}` : `pass ${c.serial}`;
        pass.setPipeline(c.desc.traits ? pipes.trimmed(tag, baseP, () => descP) : baseP);
        if (c.includeMainSceneBindGroup) pass.setBindGroup(0, bg.mainScene); else if (c.includeFrameBindGroup) pass.setBindGroup(0, bg.frameOnly);
        c.draw?.(pass, opsMod ? opsMod.makePassCtx(this, ctx, { pipeline: baseP, resources: c.resources, isDirect }) : { ...ctx, pipeline: baseP, resources: c.resources, isDirect }); n++;
      }
      return n;
    };

    const drawCulledMain = (pass, isDirect, depthWrite = true, onlyCulled = false) => this._culler.drawMain(pass, {
      world: w, mainList: lists.main, pipes, isDirect, depthWrite, onlyCulled, useF2B: s.lights.length > MAX_UNIFORM_LIGHTS,
      eye, rteOrigin: this._rteOrigin, order: this._batchOrder, dists: this._batchDists,
      consts: pipes.traits >= 0 ? traitConstants(pipes.traits) : null,
      drawFallback: (p, items, dr) => this._draw(p, items, dr),
    });

    const clearValue = { r: 0, g: 0, b: 0, a: 0 };
    if (useDirectRtt) {
      calls += opsMod.drawToRtt(this, enc, rttTex, lists, opts, clearValue);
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
                ...(this._stencilActive ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'discard' } : null),
              },
            });
            solid.setBindGroup(0, bg.mainScene);
            if (useGpuCull) {
              calls += drawCulledMain(solid, true);
            } else {
              const bc = this._tryExecuteBundle(solid, 'mainDirect', lists.main, [this.swapFormat], s.msaa, bg.mainScene, true);
              calls += bc >= 0 ? bc : this._draw(solid, lists.main, true);
            }
            if (lists.lines?.length) { solid.setBindGroup(0, bg.mainScene); calls += this._draw(solid, lists.lines, true); }
            if (lists.points?.length) { solid.setBindGroup(0, bg.mainScene); calls += this._draw(solid, lists.points, true); }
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
            if (lists.overlay?.length) { solid.setBindGroup(0, bg.mainScene); calls += this._draw(solid, lists.overlay, true); }
            if (custom.length) calls += drawCustom(solid, 'postOpaque', false, true);
            solid.end();
          }
          if (wantCullPass2 || activeVis.length || hasDirectPostOpq || worldDepth || (this._depthRequests > 0 && msaa)) {
            calls += opsMod.finishDirectPathOp(this, { enc, ctx, swapView, activeVis, visCtx, wantCullPass2, keepDepth, hasDirectPostOpq, worldDepth, msaa, viewport, drawCulledMain });
          } else if (!this._aside && keepDepth && !msaa) {
            this._hasDepth = !viewport;
          }
        } finally {
          this._currentSwapView = null;
          this._visClearDepthFirst = false;
        }
      }
    } else {
      const hdrRes = hdrFrameMod.renderHdrPath(this, {
        enc, lists, opts, viewport, eye, msaa, seeThrough, transWritesDepth, smooth, custom, computes,
        useGpuCull, clearValue, ctx, worldDepth, drawCulledMain, wantZPrepass, drawCustom,
      });
      calls += hdrRes.calls; triangles += hdrRes.triangles;
    }

    if (this._preSkinActive && this._preSkin && w.skinned?.length > 0 && !this._aside) {
      this._preSkin.snapshotHistory(enc, w.joints?.buffer, w.instances?.buffer);
    }
    this._tsProf?.resolve(enc);
    // Zero automatic 30-frame mapAsync scatter stall! Exact readback only runs on getTelemetry({ exact: true }).
    d.queue.submit([enc.finish()]);
    this._tsProf?.readback();
    for (const m of [w.instances, w.materials, w.materialExt, w.joints, w.morphMeta]) this._uploadBytesFrame += m.uploadBytesLast | 0;
    this._uploadBytesTotal += this._uploadBytesFrame;
    if (!this._benchmarking) {
      const done = () => { this._inFlight = Math.max(0, this._inFlight - 1); };
      this._inFlight++; d.queue.onSubmittedWorkDone().then(done, done);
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

  pickAt(x, y) {
    const next = this._pickQueue.then(() => this._pick(...this._pixel(x, y)));
    this._pickQueue = next.catch(() => { /* caller receives rejection; queue continues */ });
    return next;
  }

  _pick(x, y) { return ops().then((m) => m.runPick(this, x, y)); }

  // --- telemetry & teardown ---

  _telemetrySnapshot() {
    return opsMod ? opsMod.buildTelemetryOp(this, AOV_NAMES, KINDS) : { backend: 'webgpu', width: this.width, height: this.height, drsScale: this._drsScale };
  }

  /** Synchronous telemetry snapshot; pass `{ exact: true }` for an explicit async GPU scatter readback. */
  getTelemetry(opts) {
    if (opts?.exact) return this._readScatter(this._world).then(() => this._telemetrySnapshot());
    return this._telemetrySnapshot();
  }

  runGpuBenchmark(frames = 120, camera = null) { return ops().then((m) => m.runBenchmark(this, frames, camera)); }

  _freeDevice() {
    this._detachDeviceError?.(); this._detachDeviceError = null;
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
      this._lightMatrixBuffer, this._lightBuffer, this._clusterBuffer, this._clusterList, this._pickBuffer, this._ddgiFallbackBuf, ...Object.values(this._plain ?? {}).map((p) => p.texture),
    ]);
    this._oceanIfft = this._shoreMap = this._oceanFallback = null;
    this._freeDevice();
  }
}
