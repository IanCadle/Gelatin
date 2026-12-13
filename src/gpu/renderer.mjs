// WebGpuCinemaRenderer: the frame graph, its settings, and the calls that load and change a scene.
// What is in the scene lives in gpu-scene.mjs, pictures in material-textures.mjs, pipelines in pipelines.mjs.
import { clamp, ENV_MODES, mat4, MAX_CLUSTER_LIGHTS, normalizeEnvironment, vec3, warnOnce, warnUnknownKeys } from '../core/index.mjs';
import { bakeProceduralMaterialArrays } from './pbr-baker.mjs';
import { createDefaultHdriFallback, createHdriEnvironment } from './hdri.mjs';
import { extractReversedZFrustumPlanes } from './frustum.mjs';
import { FrameTimes } from './frame-times.mjs';
import { GpuScene } from './gpu-scene.mjs';
import { homeOf, MaterialTextures, TEXTURE_SLOTS } from './material-textures.mjs';
import { MAX_LOCAL_SHADOWS, MAX_UNIFORM_LIGHTS, packLights } from './light-pack.mjs';
import { BLEND, Pipelines, shaderProblem } from './pipelines.mjs';
import { hint } from './scene-records.mjs';
import { AOV_MODES, BLOOM_UNIFORM_BYTES, CLUSTER_COUNT, CLUSTER_MAX_LIGHTS, CULL_UNIFORM_BYTES, FRAME_UNIFORM_BYTES, SSAO_BLUR_UNIFORM_BYTES } from './shaders.mjs';

const HALTON_X = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625, 0.3125, 0.8125, 0.1875, 0.6875, 0.4375, 0.9375, 0.03125];
const HALTON_Y = [0.333333, 0.666667, 0.111111, 0.444444, 0.777778, 0.222222, 0.555556, 0.888889, 0.037037, 0.37037, 0.703704, 0.148148, 0.481481, 0.814815, 0.259259, 0.592593];

const LOCAL_SHADOW_SIZE = 512;
const AOV_NAMES = Object.keys(AOV_MODES);
const KINDS = ['compute', 'render', 'shadow', 'pick'];

const KNOWN_OPTIONS = new Set([
  'quality', 'shadowSize', 'softwareMaxDim', 'environment', 'antialias', 'powerPreference', 'extraFieldMaterials', 'msaa', 'ssao', 'ssgi', 'ssr', 'taa',
  'shadows', 'pbrTexSize', 'pbrLayers', 'preserveDrawingBuffer', 'prewarmPipelines', 'gpu', 'alphaMode', 'width', 'height', 'onDeviceLost',
  'onDeviceRestored', 'onNeedsFrame', 'picking', 'debug', 'maxDpr',
]);

const warn = (text) => { warnOnce(text); return false; };
const destroyAll = (list) => { for (const x of list) x?.destroy?.(); };
const distance2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;

/** A scene from anything `setScene` takes: a scene, a list of objects, one mesh, or nothing. */
function asScene(input) {
  if (input == null) return { objects: [] };
  if (Array.isArray(input)) return { objects: input };
  return input.positions ? { objects: [{ id: 'mesh_0', mesh: input }] } : input;
}

function freePass(entry) {
  const made = entry.resources;
  if (typeof made?.destroy === 'function') made.destroy();
  else destroyAll([...(made?.buffers ?? []), ...(made?.textures ?? [])]);
}

export class WebGpuCinemaRenderer {
  constructor(opts = {}) {
    this.swapFormat = 'bgra8unorm';
    this.width = this.height = 1;
    this.initialized = this.disposed = this.deviceLost = false;
    this.canvas = this.context = this.adapter = this.device = this.pbrBaker = null;
    // Everything a caller can set. Setters only write here, frames read from here, and so does a renderer that lost its graphics card.
    this._settings = { environment: normalizeEnvironment(opts.environment), lights: [], aov: AOV_MODES.beauty, msaa: 4, ssao: true, ssgi: true, ssr: false, taa: false, shadows: true, shadowSize: 1536 };
    this.opts = {};
    this._readOptions(opts);
    this._passes = Object.fromEntries(KINDS.map((k) => [k, new Map()]));
    this._shadowBounds = new Map();
    this._world = this._textures = this._pipes = null;
    this._rt = {}; this._bg = {};
    this._hdri = this._hdriFallback = null; this._hdriLoad = 0; this._hdriOptions = {}; this._hdriReady = Promise.resolve(null);
    this._depthRequests = 0; this._hasDepth = false; this._taaReset = true; this._taaIndex = 0;
    this._frame = this._time = this._inFlight = 0; this._benchmarking = false; this._camera = this._lastPose = this._shadowArea = null;
    this._pickQueue = Promise.resolve(); this._recovery = null;
    this._lightData = new Float32Array(MAX_CLUSTER_LIGHTS * 16); this._lightMatrices = new Float32Array(MAX_LOCAL_SHADOWS * 16);
    this._lightsDirty = true; this._localShadows = 0;
    this._frameData = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._fF = new Float32Array(this._frameData); this._fU = new Uint32Array(this._frameData);
    this._cullData = new ArrayBuffer(CULL_UNIFORM_BYTES);
    this._view = new Float32Array(16); this._projection = new Float32Array(16);
    this._viewProj = new Float32Array(16); this._steadyViewProj = new Float32Array(16); this._prevViewProj = null; this._invViewProj = new Float32Array(16);
    this._sunMatrices = [new Float32Array(16), new Float32Array(16)]; this._sunPlanes = [new Float32Array(24), new Float32Array(24)];
    this._frustum = new Float32Array(24);
    this._times = new FrameTimes(); this._readingBack = this._aside = false;
    this._counts = { cpuSubmitMs: 0, drawCalls: 0, triangles: 0, culledInstances: 0 };
  }

  _readOptions(opts) {
    warnUnknownKeys(Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== undefined)), KNOWN_OPTIONS, 'WebGPU renderer options');
    const s = this._settings;
    this.opts = { ...this.opts, ...opts };
    for (const k of ['ssao', 'ssgi', 'ssr', 'taa', 'shadows']) if (opts[k] !== undefined) s[k] = Boolean(opts[k]);
    if (opts.antialias !== undefined || opts.msaa !== undefined) s.msaa = opts.antialias === false || opts.msaa === 1 ? 1 : 4;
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
    };
  }

  /** Frames drawn so far. */
  get frameIndex() { return this._frame; }
  /** The environment in use, with every setting filled in. */
  get environment() { return this._settings.environment; }
  get lightCount() { return this._settings.lights.length; }
  getMainSceneBindGroupLayout() { return this._pipes?.layouts.mainScene ?? null; }
  getMainSceneBindGroup() { return this._bg.mainScene ?? null; }
  getFrameBuffer() { return this._frameBuffer ?? null; }
  getMsaaCount() { return this._settings.msaa; }
  requestDepthResolve(enable = true) { this._depthRequests = Math.max(0, this._depthRequests + (enable ? 1 : -1)); }
  getResolvedDepthView() { return this._rt.odv ?? null; }
  getPrevViewProj() { return this._prevViewProj ?? this._steadyViewProj; }
  hasValidPrevDepth() { return Boolean(this._hasDepth && this._rt.odv); }
  resetTAA() { this._taaReset = true; }

  // --- start and device loss ---

  async init(canvas, opts = {}) {
    if (this.initialized) return this._info;
    if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU unavailable');
    this.canvas = canvas;
    this._readOptions(opts);
    this.width = Math.max(1, opts.width ?? canvas.width ?? canvas.clientWidth ?? 1280); this.height = Math.max(1, opts.height ?? canvas.height ?? canvas.clientHeight ?? 720);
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
    this._world = this._makeWorld({ objects: [] });
    this._sync();
    this.initialized = true;
    this._loadHdri();
    return (this._info = {
      backend: 'webgpu', swapFormat: this.swapFormat, bakeTimeMs: this.pbrBaker.bakeTimeMs, materialLayers: this.pbrBaker.layerCount,
      msaa: this._settings.msaa, ssao: this._settings.ssao, ssgi: this._settings.ssgi, shadowCascades: 2, adapterInfo: this.adapter.info ?? null,
    });
  }

  async _openDevice() {
    const given = this.opts.gpu ? await this.opts.gpu : null;
    if (given?.adapter && given?.device) { this.adapter = given.adapter; this.device = given.device; this._ownsDevice = false; return; }
    // Chrome on Windows prints a warning for powerPreference and ignores it.
    const windows = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
    this.adapter = (await navigator.gpu.requestAdapter(windows ? undefined : { powerPreference: this.opts.powerPreference ?? 'high-performance' }))
      ?? (windows ? null : await navigator.gpu.requestAdapter());
    if (!this.adapter) throw new Error('No WebGPU adapter');
    const has = this.adapter.limits ?? {}, requiredLimits = {};
    for (const [name, standard, most] of [['maxTextureArrayLayers', 256, 2048], ['maxTextureDimension2D', 8192, 8192], ['maxStorageBufferBindingSize', 134217728, 1073741824], ['maxBufferSize', 268435456, 2147483648]]) {
      if (has[name] > standard && most > standard) requiredLimits[name] = Math.min(most, has[name]);
    }
    this.device = await this.adapter.requestDevice(Object.keys(requiredLimits).length ? { requiredLimits } : {});
    this._ownsDevice = true;
  }

  _stillWanted() { if (this.disposed) throw new Error('[Gelatin4] The renderer was disposed while it was starting.'); }

  /** Everything that lives on the graphics card and does not depend on the scene. Until it is done there are no `_pipes`. */
  async _boot() {
    this._textures?.dispose(); this._textures = this._pipes = null; this._rt = {}; this._inFlight = 0;
    await this._openDevice();
    this._stillWanted();
    const d = this.device, s = this._settings;
    d.lost.then((info) => {
      if (this.disposed || this.device !== d) return;
      this.deviceLost = true; this.initialized = false;
      console.warn('[Gelatin4] WebGPU device lost:', info.reason, info.message);
      this.opts.onDeviceLost?.(info);
      // Without a scene, init() is still at work and starts again itself.
      if (this._world) this._recovery ??= this._recover().finally(() => { this._recovery = null; });
    });
    const most = d.limits?.maxTextureDimension2D ?? 8192;
    if (s.shadows && s.shadowSize > most) warnOnce(`shadowSize ${s.shadowSize} is more than this graphics card allows; ${most} is used.`);
    this._shadowSize = s.shadows ? clamp(s.shadowSize, 256, most) : 64;

    this.context = this.canvas.getContext('webgpu');
    if (!this.context) throw new Error('No WebGPU context');
    this.swapFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: d, format: this.swapFormat, alphaMode: this.opts.alphaMode ?? 'opaque' });
    const baking = bakeProceduralMaterialArrays(d, this.opts.extraFieldMaterials ?? [], { size: this.opts.pbrTexSize, layers: this.opts.pbrLayers });
    this._hdriFallback = createDefaultHdriFallback(d); this._hdri = null;

    const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const DEPTH = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, smooth = { magFilter: 'linear', minFilter: 'linear' };
    const clamped = { ...smooth, addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' };
    this._sRep = d.createSampler({ ...smooth, mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 });
    this._sClm = d.createSampler({ ...clamped, mipmapFilter: 'linear' });
    this._sCmp = d.createSampler({ ...clamped, compare: 'less-equal' });

    this._frameBuffer = this._buffer(FRAME_UNIFORM_BYTES, UNIFORM);
    const cascades = new Uint32Array((2 + MAX_LOCAL_SHADOWS) * 64);
    for (let k = 0; k < 2 + MAX_LOCAL_SHADOWS; k++) cascades[k * 64] = k;
    this._cascadeBuffer = this._buffer(cascades.byteLength, UNIFORM, cascades);
    this._blurBuffer = this._buffer(512, UNIFORM); this._bloomBuffer = this._buffer(5 * 256, UNIFORM);
    this._lightMatrixBuffer = this._buffer(MAX_LOCAL_SHADOWS * 64, UNIFORM);
    this._lightBuffer = this._buffer(MAX_CLUSTER_LIGHTS * 64, STORAGE);
    this._clusterBuffer = this._buffer(CLUSTER_COUNT * 8, GPUBufferUsage.STORAGE);
    this._clusterList = this._buffer(CLUSTER_COUNT * CLUSTER_MAX_LIGHTS * 4, GPUBufferUsage.STORAGE);
    this._pickBuffer = this._buffer(256, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    const single = (rgba) => {
      const texture = d.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      return { texture, view: texture.createView({ dimension: '2d-array' }) };
    };
    this._plain = { albedo: single([255, 255, 255, 255]), normal: single([128, 128, 255, 255]), orm: single([255, 255, 255, 255]) };
    this._sunShadow = this._texture(this._shadowSize, this._shadowSize, 'depth32float', DEPTH, 1, 2);
    this._localShadow = this._texture(1, 1, 'depth32float', DEPTH);
    this._sunSlices = this._slices(this._sunShadow, 2); this._localShadowSlices = null;
    this._lightsDirty = true; this._localShadows = 0; this._prevViewProj = null;

    const pipes = new Pipelines(d, { msaa: s.msaa, swapFormat: this.swapFormat, onReady: () => this.opts.onNeedsFrame?.() });
    const first = ['sky', 'pO', 'bBr', 'bDn', 'bUp', 'comp', ...(this.opts.prewarmPipelines ?? []).filter((k) => k in pipes.described)];
    if (s.shadows) first.push('shO');
    if (s.msaa > 1) first.push('dRes');
    if (s.ssao || s.ssgi) first.push('sGen', 'sBlr');
    if (s.ssr) first.push('ssr');
    if (s.taa) first.push('taa');
    const [baker] = await Promise.all([baking, pipes.ensure([...new Set(first)])]);
    this.pbrBaker = baker;
    this._stillWanted();
    this._pipes = pipes;
    this._textures = new MaterialTextures(d, baker, { lazyBase: Array.isArray(this.opts.pbrLayers), onReady: () => { this._world.texturesDirty = true; this.opts.onNeedsFrame?.(); } });
    this.resize(this.width, this.height);
  }

  _makeWorld(scene) {
    return new GpuScene(scene, {
      device: this.device, layouts: this._pipes.layouts, baker: this.pbrBaker, textures: this._textures,
      fieldPipes: (graph, mode, label) => this._pipes.field(graph, mode, label, () => this._world?.regroup()),
      startPipes: (names) => this._pipes.start(names),
    });
  }

  /**
   * Start again on a new device with everything the old one had. The scene and the settings were never on the card, so edits made
   * while it was away count too.
   */
  async _recover() {
    for (let left = 3; left > 0 && this.deviceLost && !this.disposed; left--) {
      try {
        this.opts.gpu = null; this.deviceLost = false;
        await this._boot();
        this._world = this._makeWorld(this._world.scene);
        const loading = this._sync(), hdri = this._loadHdri();
        for (const kind of KINDS) for (const { desc } of [...this._passes[kind].values()]) this._addPass(kind, desc);
        await Promise.all([loading, hdri, this._loaded()]);
        if (this.deviceLost || this.disposed) continue;
        this.initialized = true;
        this.opts.onDeviceRestored?.();
        if (this._camera) this.render(this._camera, this._time, { force: true });
      } catch (e) {
        if (this.disposed) { this._free(); return; }
        this.deviceLost = true;
        console.error('[Gelatin4] WebGPU device recovery failed:', e);
      }
    }
  }

  // --- settings ---

  /** Change the environment. What `env` leaves out keeps its value; naming a preset starts from that preset. */
  setEnvironment(env = {}) { this._applyEnvironment(normalizeEnvironment(env, this._settings.environment)); }

  _applyEnvironment(env) {
    const before = this._settings.environment.hdri;
    this._settings.environment = env;
    if (env.hdri !== before) { this._hdriOptions = {}; this._loadHdri(); }
    this._writePost();
  }

  /** Light the scene with an HDR picture, or stop doing so with null. Resolves to the loaded environment, or null. */
  setHDRI(source, opts = {}) {
    const { hdriIntensity, hdriRotation, hdriBackground, intensity, rotation, background, ...bake } = opts;
    this._settings.environment = normalizeEnvironment({
      hdri: source ?? null, hdriIntensity: hdriIntensity ?? intensity, hdriRotation: hdriRotation ?? rotation, hdriBackground: hdriBackground ?? background,
    }, this._settings.environment);
    this._hdriOptions = bake;
    return this._loadHdri();
  }

  _loadHdri() {
    const source = this._settings.environment.hdri, turn = ++this._hdriLoad, device = this.device;
    const use = (made) => {
      if (this.disposed || turn !== this._hdriLoad || device !== this.device) { made?.destroy(); return null; }
      this._hdri?.destroy(); this._hdri = made; this._taaReset = true; this._bind();
      return made;
    };
    if (!this._textures || !source) { if (this._hdri) use(null); return (this._hdriReady = Promise.resolve(null)); }
    return (this._hdriReady = createHdriEnvironment(device, source, { keepBg: true, ...this._hdriOptions }).then(use, (e) => {
      console.error('[Gelatin4] HDRI load failed:', e);
      this._textures?.errors.push({ materialId: '', slot: 'hdri', url: typeof source === 'string' ? source : null, error: `HDRI load failed: ${e.message}` });
      return null;
    }));
  }
  whenHdriReady() { return this._hdriReady; }

  _setPost(name, on) {
    this._settings[name] = Boolean(on);
    if (!on || !this._rt.h) return Promise.resolve();
    this._makePostTargets(); this._bind(); this._taaReset = true;
    return this._pipes.ensure([name]);
  }
  /** Whether a frame uses 'taa' or 'ssr': not for a data view, and not before its shader is there. */
  _has(name) { return this._settings[name] && this._settings.aov === 0 && this._pipes.use(name) !== null; }
  setTAA(enabled) { return this._setPost('taa', enabled); }
  setSSR(enabled, strength) {
    if (strength !== undefined) this.setEnvironment({ ssrStrength: strength });
    return this._setPost('ssr', enabled);
  }

  setLights(lights = []) {
    const list = Array.isArray(lights) ? lights : [];
    if (list.length > MAX_CLUSTER_LIGHTS) warnOnce(`The scene has ${list.length} lights; the first ${MAX_CLUSTER_LIGHTS} are used.`);
    this._settings.lights = list.slice(0, MAX_CLUSTER_LIGHTS); this._lightsDirty = true;
    if (list.length > MAX_UNIFORM_LIGHTS) this._pipes?.start(['cl']);
  }
  /** Change light `index`, or add one at the end of the list. */
  updateLight(index, patch) {
    const list = this._settings.lights;
    if (!Number.isInteger(index) || index < 0 || index > list.length || index >= MAX_CLUSTER_LIGHTS) return warn(`updateLight(${index}): the scene has ${list.length} lights.`);
    list[index] = { ...list[index], ...patch }; this._lightsDirty = true;
    return true;
  }
  updateLights(a, b) { return typeof a === 'number' ? this.updateLight(a, b) : this.setLights(a); }

  setAOVMode(mode) {
    const name = typeof mode === 'number' ? AOV_NAMES[clamp(mode | 0, 0, 7)] : AOV_NAMES.find((k) => k.toLowerCase() === String(mode).toLowerCase());
    if (!name) return warn(`Unknown AOV mode "${mode}" (valid: ${AOV_NAMES.join(', ')}).${hint(mode, AOV_NAMES)}`);
    this._settings.aov = AOV_MODES[name];
    return true;
  }

  // --- the scene ---

  /** Show `input`. Resolves when its shaders are compiled; pictures can arrive later, see whenTexturesReady(). */
  setScene(input) {
    if (!this._world || this.disposed) throw new Error(`setScene ${this.disposed ? 'after dispose' : 'before init'}`);
    const scene = asScene(input), env = normalizeEnvironment(scene.environment ?? this.opts.environment);
    if (!this.initialized) {
      // The graphics card is lost. Edits go to this scene from now on, and the next card starts with it.
      this._world = new GpuScene(scene, this._world);
      this._applyEnvironment(env); this.setLights(scene.lights);
      return Promise.resolve(this._recovery);
    }
    this._world.dispose(); this._textures.restart();
    try { this._world = this._makeWorld(scene); } catch (e) { this._world = this._makeWorld({ objects: [] }); this._sync(); throw e; }
    this._applyEnvironment(env); this.setLights(scene.lights);
    this._taaReset = true; this._hasDepth = false;
    return this._sync();
  }

  /** Put every edit made since the last call on the graphics card. Resolves when the shaders and layers it needs are there. */
  _sync() {
    const w = this._world;
    if (w.sync()) this._bind();
    if (!w.waits.size) return Promise.resolve();
    const all = Promise.all(w.waits).then(() => undefined);
    w.waits.clear();
    all.catch((e) => { if (!this.disposed && !this.deviceLost) console.error('[Gelatin4] A part of the scene could not be prepared:', e); });
    return all;
  }

  /** Resolves when every picture and shader the scene needs is there. */
  whenTexturesReady() { return this._recovery ? this._recovery.then(() => this.whenTexturesReady()) : this._loaded(); }
  _loaded() {
    if (!this._world || !this._pipes || this.deviceLost) return Promise.resolve();
    const loading = this._sync();
    return Promise.all([loading, this._textures.ready, this._pipes.idle()]).then(() => { if (!this.disposed) this._sync(); });
  }
  getLoadErrors() {
    if (this.initialized) this._sync();
    return this._textures ? [...this._textures.errors] : [];
  }

  /** The record of an object by pick id, id or name, or undefined after a warning that names `call`. */
  _object(ref, call) {
    const all = this._world?.records, r = all?.find(ref);
    if (!r) warn(all ? `Unknown object "${ref}" in ${call}.${typeof ref === 'number' ? ' A number is a pick id, not a position in the list.' : hint(ref, [...all.byId.keys(), ...all.byName.keys()])}` : `${call} before init.`);
    return r;
  }

  /** Add a copy of `object` to the scene. False, with a warning that says why, when it cannot be added. */
  addObject(object) { return this._world ? this._world.add(object) : warn('addObject before init.'); }
  removeObject(ref) {
    const r = this._object(ref, 'removeObject');
    if (r) this._world.remove(r);
    return Boolean(r);
  }
  /** Move an object: 16 numbers, or any of `{ pos, rot, quat, scale, matrix }`. What is left out keeps its value. */
  updateTransform(ref, transform) {
    const r = this._object(ref, 'updateTransform');
    return r ? this._world.move(r, transform) : false;
  }
  /** Move many objects: `[{ id, pos, rot, quat, scale, matrix }]`. Returns how many were moved. */
  updateTransforms(list) {
    let moved = 0;
    for (const t of list) { const r = this._object(t.id, 'updateTransforms'); if (r && this._world.move(r, t)) moved++; }
    return moved;
  }
  setVisible(ref, visible) {
    const r = this._object(ref, 'setVisible');
    if (r) this._world.show(r, Boolean(visible));
    return Boolean(r);
  }
  setMesh(ref, mesh) {
    const r = this._object(ref, 'setMesh');
    if (!r) return false;
    if (!mesh?.positions?.length) return warn(`setMesh("${ref}") needs a mesh with positions.`);
    this._world.setMesh(r, mesh);
    return true;
  }
  updateMorphWeights(ref, weights) {
    const r = this._object(ref, 'updateMorphWeights');
    return r ? this._world.setMorph(r, weights) : false;
  }
  /** `ref`: a place in `scene.skins`, a skin's id or name, or the id of the object that wears it. */
  updateSkinMatrices(ref, matrices) { return this._world ? this._world.updateSkin(ref, matrices) : warn('updateSkinMatrices before init.'); }

  /** `ref`: an object's id, which changes the material of that object alone, or a material's id, name or index. */
  updateMaterial(ref, patch) { return this._world ? this._world.updateMaterial(ref, patch) : warn('updateMaterial before init.'); }
  setUniform(ref, name, value) {
    return this._world ? this._world.updateMaterial(ref, { uniforms: typeof name === 'object' && name ? name : { [name]: value } }, 'setUniform') : warn('setUniform before init.');
  }
  /** `setTexture(ref, source)` sets the colour map; `setTexture(ref, slot, source)` any map. A null source takes it away. */
  setTexture(ref, slot, source) {
    if (source === undefined) {
      if (TEXTURE_SLOTS.includes(slot)) return warn(`setTexture("${ref}", "${slot}") needs a picture, or null to take the old one away.`);
      source = slot; slot = 'baseColorTexture';
    }
    if (!TEXTURE_SLOTS.includes(slot)) return warn(`setTexture: unknown slot "${slot}" (valid: ${TEXTURE_SLOTS.join(', ')}).${hint(slot, TEXTURE_SLOTS)}`);
    return this._world ? this._world.updateMaterial(ref, { [slot]: source }, 'setTexture') : warn('setTexture before init.');
  }

  // --- shadow area ---

  /** Let the sun's shadows cover things the scene does not know, such as meshlets. `getBounds` returns `{ center, radius }` or null. */
  registerShadowBounds(id, getBounds) { this._shadowBounds.set(id, getBounds); }
  unregisterShadowBounds(id) { this._shadowBounds.delete(id); }

  _shadowSphere() {
    const box = this._world.shadowBox(), lo = [...box.lo], hi = [...box.hi];
    for (const getBounds of this._shadowBounds.values()) {
      const b = getBounds();
      if (b && b.radius > 0) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], b.center[k] - b.radius); hi[k] = Math.max(hi[k], b.center[k] + b.radius); }
    }
    if (!(lo[0] <= hi[0])) return { center: [0, 0, 0], radius: 30 };
    return { center: [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2), radius: Math.max(0.05, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2) };
  }

  /** Whether the sun's shadows reached this point in the last frame; null when there was no frame or no sun shadow. */
  isInShadowRange(point) { return this._shadowArea ? vec3.dist(point, this._shadowArea.center) <= this._shadowArea.radius : null; }

  // --- targets and bind groups ---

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

  _makePostTargets() {
    const rt = this._rt, s = this._settings, usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    if (s.ssr && !rt.ssr) this._target('ssr', this._halves[0][0], this._halves[0][1], 'rgba16float', usage);
    if (s.taa && !rt.tA) for (const k of ['tA', 'tB']) this._target(k, this.width, this.height, 'rgba16float', usage);
  }

  resize(width, height) {
    const most = this.device?.limits?.maxTextureDimension2D ?? 8192, [w, h] = [width, height].map((v) => clamp(Math.floor(v) || 1, 1, most));
    if (Math.max(width, height) > most) warnOnce(`A picture of ${width} x ${height} pixels is more than this graphics card can draw; ${w} x ${h} is used.`);
    if (w === this.width && h === this.height && this._rt.h) return;
    this.width = w; this.height = h;
    if (this.canvas) { if (this.canvas.width !== w) this.canvas.width = w; if (this.canvas.height !== h) this.canvas.height = h; }
    if (!this._pipes || this.deviceLost || this.disposed) return;
    this._freeTargets();
    const DRAW = GPUTextureUsage.RENDER_ATTACHMENT, READ = GPUTextureUsage.TEXTURE_BINDING, SRC = GPUTextureUsage.COPY_SRC, DST = GPUTextureUsage.COPY_DST;
    const msaa = this._settings.msaa;
    this._halves = [1, 2, 3].map((k) => [Math.max(1, w >> k), Math.max(1, h >> k)]);
    if (msaa > 1) this._target('hm', w, h, 'rgba16float', DRAW, msaa);
    this._target('h', w, h, 'rgba16float', DRAW | READ | SRC | DST);
    this._target('oc', w, h, 'rgba16float', DRAW | READ | DST);
    this._target('d', w, h, 'depth32float', DRAW | READ | (msaa === 1 ? SRC : 0), msaa);
    this._target('od', w, h, 'depth32float', DRAW | READ | DST);
    for (const k of ['sA', 'sB']) this._target(k, ...this._halves[0], 'rgba16float', DRAW | READ | DST);
    this._halves.forEach((size, k) => this._target(`b${k}`, ...size, 'rgba16float', DRAW | READ));
    this._makePostTargets();
    this._taaReset = true; this._hasDepth = false;
    this._writePost(); this._bind();
  }

  _freeTargets() { destroyAll(Object.values(this._rt)); this._rt = {}; }

  _writePost() {
    if (!this._rt.h) return;
    const [a, b, c] = this._halves, threshold = this._settings.environment.bloomThreshold, bloom = new Float32Array(5 * 64), blur = new Float32Array(128);
    [[this.width, this.height, 1], [...a, 1], [...b, 1], [...c, 0.75], [...b, 0.75]].forEach(([w, h, strength], k) => bloom.set([1 / w, 1 / h, 0, 0, threshold, 0.55, strength, 0], k * 64));
    blur[0] = 1 / a[0]; blur[65] = 1 / a[1];
    this.device.queue.writeBuffer(this._bloomBuffer, 0, bloom); this.device.queue.writeBuffer(this._blurBuffer, 0, blur);
  }

  /** Make every bind group again. Needed after a buffer or texture they hold was replaced. */
  _bind() {
    const rt = this._rt, w = this._world;
    // While a lost graphics card is replaced, the scene still belongs to the old one.
    if (!rt.h || !w?.instances.buffer || w.device !== this.device) return;
    const l = this._pipes.layouts, g = (layout, ...resources) => this._group(l[layout], resources), part = (buffer, slot, size) => ({ buffer, offset: slot * 256, size });
    const frame = { buffer: this._frameBuffer }, materials = { buffer: w.materials.buffer }, ext = { buffer: w.materialExt.buffer };
    const { main, ext: apart } = this._textures.views(), plain = this._plain;
    const xA = apart?.albedoView ?? plain.albedo.view, xN = apart?.normalView ?? plain.normal.view, xO = apart?.ormView ?? plain.orm.view;
    const lights = [this._lightBuffer, this._clusterBuffer, this._clusterList].map((buffer) => ({ buffer }));
    const matrices = { buffer: this._lightMatrixBuffer }, hdri = this._hdri ?? this._hdriFallback, ssr = rt.ssrv ?? rt.sAv, rep = this._sRep, clm = this._sClm;
    const sun = this._sunShadow.createView({ dimension: '2d-array' }), local = this._localShadow.createView({ dimension: '2d-array' });
    const bloom = (slot, view) => g('bl', part(this._bloomBuffer, slot, BLOOM_UNIFORM_BYTES), view, clm);
    const blur = (slot, view) => g('sb', frame, view, rt.odv, part(this._blurBuffer, slot, SSAO_BLUR_UNIFORM_BYTES), clm);
    this._bg = {
      frameOnly: g('frameOnly', frame), sky: g('sky', frame, hdri.bgView ?? hdri.envView, hdri.sampler),
      shadow: Array.from({ length: 2 + MAX_LOCAL_SHADOWS }, (_, k) => g('sh', frame, materials, main.albedoView, rep, part(this._cascadeBuffer, k, 16), matrices, xA, ext)),
      mainScene: g('mainScene', frame, materials, main.albedoView, main.normalView, main.ormView, rep, sun, this._sCmp, ...lights, hdri.envView, hdri.irrView, hdri.sampler, xA, xN, xO, ext, matrices, local),
      tr: g('tr', frame, materials, rt.ocv, rt.odv, clm, sun, this._sCmp, hdri.envView, hdri.sampler, ...lights, main.albedoView, main.ormView, rep, xA, xO, ext, matrices, local),
      cl: g('cl', frame, ...lights), mi: g('mi', { buffer: w.instances.buffer }), pk: g('pk', frame, materials, main.albedoView, rep, xA, ext),
      dRes: this._settings.msaa > 1 ? g('dr', rt.dv) : null,
      occlusion: { behind: g('sg', frame, rt.odv, rt.ocv, clm), all: g('sg', frame, rt.odv, rt.hv, clm) }, blur: [blur(0, rt.sAv), blur(1, rt.sBv)],
      ssr: rt.ssrv ? g('ssr', frame, rt.hv, rt.odv, clm) : null,
      taa: rt.tAv ? [rt.tAv, rt.tBv].map((history) => g('taa', frame, rt.hv, history, rt.odv, ssr, clm)) : null,
      // Bloom and the last pass read the frame itself, or the smoothed one that was just written.
      bright: [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? bloom(0, v) : null)), bloom: [bloom(1, rt.b0v), bloom(2, rt.b1v), bloom(3, rt.b2v), bloom(4, rt.b1v)],
      comp: [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('cp', frame, v, rt.b0v, clm, rt.sAv, ssr) : null)),
    };
  }

  // --- custom passes ---

  _addPass(kind, idOrDesc, opts) {
    const name = `add${kind[0].toUpperCase()}${kind.slice(1)}Pass`;
    if (!this._world) throw new Error(`[Gelatin4] ${name} before init`);
    const desc = typeof idOrDesc === 'string' ? { ...opts, id: idOrDesc } : idOrDesc, d = this.device, l = this._pipes?.layouts;
    if (!desc?.id || (kind !== 'pick' && !desc.wgsl)) throw new Error(`[Gelatin4] ${name} requires {id${kind === 'pick' ? '' : ', wgsl'}}`);
    this._dropPass(kind, desc.id);
    if (!l) {
      // The graphics card is lost; _recover() makes the pass on the next one.
      const waiting = { id: desc.id, kind, desc, broken: true, resources: {} };
      this._passes[kind].set(desc.id, waiting);
      return waiting;
    }
    const all = Boolean(desc.includeMainSceneBindGroup), frame = !all && (kind === 'pick' ? desc.includeFrameBindGroup !== false : Boolean(desc.includeFrameBindGroup));
    const first = kind === 'shadow' ? l.sh : kind === 'compute' ? null : all ? l.mainScene : frame ? l.frameOnly : null;
    let pipeline = desc.pipeline ?? null, own = null, module = null, problem = null;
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
        pipeline = d.createRenderPipeline({
          layout, vertex: { module, entryPoint: desc.vertexEntry ?? entry[0], buffers: desc.vertexBuffers ?? [] },
          ...(fragment ? { fragment: { module, entryPoint: fragment, targets: kind === 'shadow' ? [] : [{ format: kind === 'pick' ? 'r32uint' : 'rgba16float', blend }] } } : {}),
          primitive: { topology: desc.topology ?? 'triangle-list', cullMode: desc.cullMode ?? (kind === 'render' ? 'none' : 'back'), frontFace: desc.frontFace ?? 'ccw' },
          depthStencil: { format: 'depth32float', ...depth }, ...(kind === 'render' ? { multisample: desc.multisample ?? { count: this._settings.msaa } } : {}),
        });
      }
      // A shader without resources of its own has no such group.
      if (!own) try { own = pipeline.getBindGroupLayout(first ? 1 : 0); } catch { own = null; }
      // Ask now, so that a mistake in createResources() below is not taken for one in the shader.
      problem = shaderProblem(d, module);
    }
    const entry = {
      id: desc.id, kind, desc, pipeline, bindGroupLayout: own, broken: false, stage: desc.stage === 'transparent' ? 'transparent' : 'postOpaque', depthWrite: Boolean(desc.depthWrite),
      includeFrameBindGroup: frame, includeMainSceneBindGroup: all, workgroups: desc.workgroups ?? [1, 1, 1],
      updateUniforms: desc.updateUniforms ?? null, beforeDispatch: desc.beforeDispatch ?? null, dispatch: desc.dispatch ?? null, draw: desc.draw ?? null, resolvePick: desc.resolvePick ?? null,
      resources: desc.createResources?.({
        device: d, queue: d.queue, pipeline, bindGroupLayout: own, frameUniformBuffer: this._frameBuffer, mainSceneBindGroupLayout: l.mainScene,
        mainSceneBindGroup: this._bg.mainScene, msaa: this._settings.msaa, renderer: this,
      }) ?? {},
    };
    problem?.then((why) => { if (why) { entry.broken = true; console.error(`[Gelatin4] Custom ${kind} pass "${desc.id}" does not compile and is skipped: ${why}`); } });
    this._passes[kind].set(desc.id, entry);
    return entry;
  }
  addComputePass(idOrDesc, opts) { return this._addPass('compute', idOrDesc, opts); }
  addRenderPass(idOrDesc, opts) { return this._addPass('render', idOrDesc, opts); }
  addShadowPass(idOrDesc, opts) { return this._addPass('shadow', idOrDesc, opts); }
  /** For custom passes that read the material table: the place of `scene.materials[index]` in it and its settings, or null. */
  sceneMaterial(index) { const m = this._world?.materialAt(index); return m ? { slot: m.slot, look: m.look } : null; }
  /** Let pickAt() see what a custom pass draws. `resolvePick(pickId)` says what an id of its own stands for. */
  addPickPass(idOrDesc, opts) { return this._addPass('pick', idOrDesc, opts); }

  _dropPass(kind, id) {
    const entry = this._passes[kind].get(id);
    if (entry) { this._passes[kind].delete(id); freePass(entry); }
  }
  removePickPass(id) { this._dropPass('pick', id); }
  removeCustomPass(id) { for (const kind of KINDS) this._dropPass(kind, id); }
  clearCustomPasses() { for (const kind of KINDS) for (const id of [...this._passes[kind].keys()]) this._dropPass(kind, id); }
  _working(kind) { return [...this._passes[kind].values()].filter((p) => !p.broken); }

  // --- a frame ---

  /** The matrix of one sun shadow map: a box around `center`, moved in whole texels so that edges do not shimmer. */
  _sunMatrix(center, radius, sun, up, back, near, far, out) {
    mat4.lookAt([center[0] + sun[0] * back, center[1] + sun[1] * back, center[2] + sun[2] * back], center, up, this._view);
    mat4.ortho01(-radius, radius, -radius, radius, near, far, this._projection); mat4.multiply(this._projection, this._view, out);
    const half = this._shadowSize / 2;
    for (const k of [12, 13]) out[k] = Math.round(out[k] * half) / half;
  }

  /** Work out the camera, the sun's shadow boxes and the light list, and upload them. Returns where the camera is. */
  _writeFrame(cam, time, viewport) {
    const s = this._settings, e = s.environment, eye = cam.pos ?? cam.position ?? cam.eye ?? [0, 3, 10], target = cam.target ?? cam.lookAt ?? [0, 0, 0], camUp = cam.up ?? [0, 1, 0];
    const given = cam.fovY ?? cam.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given;
    const aspect = Math.max(1, viewport?.[2] ?? this.width) / Math.max(1, viewport?.[3] ?? this.height), near = cam.near ?? 0.05, far = cam.far ?? 1500;
    const steady = this._steadyViewProj, vp = this._viewProj, taa = this._has('taa') && !viewport;
    this._prevViewProj?.set(steady);
    const whole = cam.viewProjReversedZ ?? cam.viewProj;
    if (whole) steady.set(whole);
    else mat4.multiply(cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, this._projection), cam.view ?? mat4.lookAt(eye, target, camUp, this._view), steady);
    this._prevViewProj ??= Float32Array.from(steady);
    vp.set(steady);
    let jx = 0, jy = 0;
    if (taa) {
      const k = this._frame & 15;
      jx = (HALTON_X[k] - 0.5) * (2 / this.width); jy = (HALTON_Y[k] - 0.5) * (2 / this.height);
      for (let c = 0; c < 16; c += 4) { vp[c] += jx * steady[c + 3]; vp[c + 1] += jy * steady[c + 3]; }
    }
    mat4.invert(vp, this._invViewProj);

    const ahead = vec3.normalize(vec3.sub(target, eye)), right = vec3.normalize(vec3.cross(ahead, camUp)), up = vec3.cross(right, ahead), tan = Math.tan(fov / 2);
    const along = (t) => [eye[0] + ahead[0] * t, eye[1] + ahead[1] * t, eye[2] + ahead[2] * t];
    const sun = e.sunDir, shadow = s.shadows ? e.shadowStrength : 0, distance = Math.max(0.2, vec3.dist(eye, target)), last = this._lastPose;
    // After a jump of the camera, the depth of the frame before says nothing about what is hidden now.
    if (last && (vec3.dist(eye, last.eye) > distance * 0.5 || vec3.dot(ahead, last.ahead) < 0.7)) this._hasDepth = false;
    this._lastPose = { eye: [...eye], ahead };

    // Two sun shadow maps: a sharp one near what the camera looks at, and a wide one over the scene or, when that is large, over the view.
    const { center, radius } = this._shadowSphere();
    // `full` reaches all that casts a shadow and what the camera looks at. `most` is how far the wide map may reach before it gets
    // too coarse for this distance. Between one and two times that, its centre moves from the scene to the view.
    const full = Math.max(radius * 1.15, vec3.dist(center, target) + Math.max(distance * 0.55, 4));
    const most = e.shadowRange > 0 ? Math.max(0.08, e.shadowRange * 1.4) : clamp(distance * 1.85, 70, 180), farR = e.shadowRange > 0 ? most : Math.min(full, most);
    const nearR = Math.min(farR * 0.5, e.shadowRange > 0 ? e.shadowRange * 0.5 : clamp(distance * 0.6, 10, 38));
    const focus = Math.min(distance, farR * 0.65, Math.max(nearR * 0.72, distance - nearR * 0.35)), farCenter = vec3.lerp(center, along(Math.min(distance, farR * 0.65)), clamp(full / most - 1, 0, 1));
    const [sun0, sun1] = this._sunMatrices;
    this._shadowArea = shadow > 0.001 ? { center: farCenter, radius: farR } : null;
    if (this._shadowArea) {
      const side = Math.abs(sun[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0], back0 = Math.max(farR * 2.5, nearR * 4.5), back1 = Math.max(farR * 2.6, Math.min(Math.max(0.08, radius) * 1.5, 450));
      this._sunMatrix(along(focus), nearR, sun, side, back0, Math.max(0.02, back0 * 0.04), back0 * 2.25, sun0);
      this._sunMatrix(farCenter, farR, sun, side, back1, Math.max(0.05, back1 * 0.05), back1 * 2.5, sun1);
      extractReversedZFrustumPlanes(sun0, this._sunPlanes[0]); extractReversedZFrustumPlanes(sun1, this._sunPlanes[1]);
    }
    extractReversedZFrustumPlanes(steady, this._frustum);

    const f = this._fF, u = this._fU, smooth = s.aov === 0, hdri = this._hdri?.isActive ? this._hdri : null;
    f.set(vp, 0); f.set(this._invViewProj, 16); f.set(sun0, 32);
    f.set([
      ...eye, time, right[0] * tan * aspect, right[1] * tan * aspect, right[2] * tan * aspect, near,
      up[0] * tan, up[1] * tan, up[2] * tan, far, ...ahead, fov,
      this.width, this.height, 1 / this.width, 1 / this.height,
      ...sun, e.sunIntensity, ...e.sunColor, e.ambientIntensity, ...e.skyZenith, e.cloudCoverage, ...e.skyHorizon, e.fogDensity,
      ...e.groundColor, e.fogHeightFalloff, e.waterLevel, e.windSpeed, ...e.windDir, e.exposure, e.bloomStrength, e.bloomThreshold, e.vignette,
    ], 48);
    u[96] = ENV_MODES[e.preset]; u[97] = s.aov; u[98] = s.lights.length; u[99] = this._frame;
    for (let k = 0; k < 3; k++) { const b = e.softboxes[k]; f.set(b ? [...b.dir, b.intensity, ...b.color, b.width] : [0, 1, 0, 0, 0, 0, 0, 0.28], 100 + k * 8); }
    f.set([this._shadowSize, clamp(nearR * 0.0018, 0.00012, 0.036), 0.00055, shadow], 124);
    if (this._lightsDirty) this._writeLights();
    f.set(this._lightData.subarray(0, MAX_UNIFORM_LIGHTS * 16), 128);
    f.set(sun0, 256); f.set(sun1, 272);
    f.set([
      focus + nearR * 0.85, clamp(farR * 0.002, 0.00015, 0.068), 0.00075, nearR * 0.3,
      Number((s.ssao || s.ssgi) && smooth), s.ssao ? e.ssaoStrength : 0, s.ssgi ? e.ssgiStrength : 0, e.ssaoRadius,
    ], 288);
    f.set(this._prevViewProj, 296);
    f.set([
      hdri ? e.hdriIntensity : 0, e.hdriRotation, hdri ? Math.max(0, (hdri.mipCount || 6) - 1) : 0, hdri ? (e.hdriBackground ? 2 : 1) : 0,
      this._has('ssr') ? e.ssrStrength : 0, taa ? (this._taaReset ? 1 : 0.1) : 0, jx, jy,
    ], 312);
    this.device.queue.writeBuffer(this._frameBuffer, 0, this._frameData);
    this._farTexel = (2 * farR) / Math.max(this._shadowSize, 256);
    return eye;
  }

  _writeLights() {
    const { lights, shadows } = this._settings, q = this.device.queue;
    this._lightsDirty = false;
    this._localShadows = packLights(lights, shadows, this._lightData, this._lightMatrices);
    if (this._localShadows) {
      if (!this._localShadowSlices) {
        this._localShadow.destroy();
        this._localShadow = this._texture(LOCAL_SHADOW_SIZE, LOCAL_SHADOW_SIZE, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, MAX_LOCAL_SHADOWS);
        this._localShadowSlices = this._slices(this._localShadow, MAX_LOCAL_SHADOWS);
        this._bind();
      }
      q.writeBuffer(this._lightMatrixBuffer, 0, this._lightMatrices);
    }
    if (lights.length > MAX_UNIFORM_LIGHTS) q.writeBuffer(this._lightBuffer, 0, this._lightData, 0, lights.length * 16);
  }

  /** Draw the items of one list of the scene. Group 0 belongs to the caller. Returns how many draw calls it took. */
  _draw(pass, items) {
    if (!items.length) return 0;
    const w = this._world;
    let pipe = null, skinned = null, calls = 0;
    pass.setVertexBuffer(0, w.vertexBuffer); pass.setIndexBuffer(w.indexBuffer, 'uint32');
    for (const it of items) {
      if (it.sk !== skinned) {
        skinned = it.sk;
        if (skinned) { pass.setVertexBuffer(1, w.skinBuffer); pass.setVertexBuffer(2, w.extraBuffer); } else { pass.setVertexBuffer(1, w.extraBuffer); pass.setBindGroup(1, this._bg.mi); }
      }
      if (skinned) pass.setBindGroup(1, it.r.skinGroup);
      if (it.uniforms) pass.setBindGroup(2, it.uniforms);
      for (const p of it.back ? [it.back, it.pipe] : [it.pipe]) {
        const made = this._pipes.use(p);
        if (!made) continue;
        if (p !== pipe) { pipe = p; pass.setPipeline(made); }
        pass.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first); calls++;
      }
    }
    return calls;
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

  /** Far things first, so that see-through ones blend in the right order. */
  _sorted(items, eye) {
    for (const it of items) it.d2 = distance2(it.r.center, eye);
    return items.sort((a, b) => b.d2 - a.d2 || a.first - b.first);
  }

  _fullscreen(enc, view, pipe, group, loadOp = 'clear', viewport = null) {
    const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    if (viewport) {
      const [x, y, w, h] = viewport;
      p.setViewport(x, y, w, h, 0, 1);
      p.setScissorRect(Math.max(0, Math.floor(x)), Math.max(0, Math.floor(y)), Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)));
    }
    p.setPipeline(typeof pipe === 'string' ? this._pipes.get(pipe) : pipe); p.setBindGroup(0, group); p.draw(3); p.end();
    return 1;
  }

  /** Draw shadow map `slot`: 0 and 1 are the sun's, the rest belong to lights. */
  _drawShadow(enc, slot, view, ctx) {
    const p = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    p.setBindGroup(0, this._bg.shadow[slot]);
    let calls = this._draw(p, this._world.lists.shadow);
    // Plants smaller than half a texel of the wide map would only flicker in it.
    calls += this._drawScatter(p, (s) => (slot === 1 && s.mesh.bounds.radius < this._farTexel * 0.5 ? null : s.shadow), (s) => { p.setBindGroup(1, s.shadowGroup); p.drawIndexed(s.mesh.count, s.count, s.mesh.firstIndex, s.mesh.baseVertex, 0); });
    if (slot < 2) for (const c of this._working('shadow')) {
      p.setPipeline(c.pipeline);
      c.draw?.(p, { ...ctx, cascadeIndex: slot, shadowViewProj: this._sunMatrices[slot], shadowFrustumPlanes: this._sunPlanes[slot], pipeline: c.pipeline, resources: c.resources }); calls++;
    }
    p.end();
    return calls;
  }

  /** Draw a frame. False when none was drawn: before init, while the graphics card is lost, or when it is still busy with two frames. */
  render(camera, time = 0, opts = {}) {
    if (!this.initialized || this.disposed || this.deviceLost) return false;
    if (!this._benchmarking && !opts.force && this._inFlight >= 2) return false;
    const start = performance.now(), dt = this._frame === 0 ? 1 / 60 : clamp(time - this._time, 0.0001, 0.1);
    this._camera = camera; this._time = time;
    this._sync();
    const viewport = opts.viewport?.length >= 4 ? opts.viewport : null, eye = this._writeFrame(camera, time, viewport);
    // What hides things from the main camera need not hide them from this one.
    if (viewport) this._hasDepth = false;
    const s = this._settings, e = s.environment, w = this._world, rt = this._rt, bg = this._bg, d = this.device, pipes = this._pipes, lists = w.lists;
    const cullF = new Float32Array(this._cullData), cullU = new Int32Array(this._cullData);
    for (const c of w.scatter) {
      cullF.set(this._frustum, 0); cullU.set([c.count, c.mesh.count, c.mesh.firstIndex, c.mesh.baseVertex], 24);
      cullF.set([...eye, c.maxDistance, ...c.mesh.bounds.center, c.mesh.bounds.radius], 28);
      d.queue.writeBuffer(c.cull, 0, this._cullData);
    }
    const enc = d.createCommandEncoder();
    const ctx = {
      device: d, queue: d.queue, renderer: this, time, dt, camera, frameIndex: this._frame, encoder: enc,
      width: this.width, height: this.height, msaa: s.msaa, frustumPlanes: this._frustum,
      shadowViewProj0: this._sunMatrices[0], shadowViewProj1: this._sunMatrices[1], shadowFrustumPlanes0: this._sunPlanes[0], shadowFrustumPlanes1: this._sunPlanes[1],
      mainSceneBindGroup: bg.mainScene, frameBindGroup: bg.frameOnly, frameUniformBuffer: this._frameBuffer,
    };
    const custom = this._working('render'), computes = this._working('compute');
    for (const c of [...computes, ...custom]) c.updateUniforms?.({ ...ctx, resources: c.resources });
    let calls = 0, triangles = w.triangles;

    for (const c of computes) {
      const own = { ...ctx, resources: c.resources };
      c.beforeDispatch?.(own);
      const p = enc.beginComputePass(); p.setPipeline(c.pipeline);
      (c.resources.bindGroups ?? [c.resources.bindGroup]).forEach((group, k) => { if (group) p.setBindGroup(k, group); });
      if (c.dispatch) c.dispatch(p, own);
      else p.dispatchWorkgroups(...(typeof c.workgroups === 'function' ? c.workgroups(own) : c.workgroups));
      p.end();
    }
    const sortLights = s.lights.length > MAX_UNIFORM_LIGHTS && pipes.use('cl'), cull = w.scatter.length > 0 && pipes.use('cull');
    if (sortLights) {
      const p = enc.beginComputePass(); p.setPipeline(sortLights); p.setBindGroup(0, bg.cl); p.dispatchWorkgroups(36, 1, 1); p.end();
    }
    if (w.scatter.length) {
      for (const c of w.scatter) enc.copyBufferToBuffer(c.drawReset, 0, c.draw, 0, 20);
      if (cull) {
        const p = enc.beginComputePass(); p.setPipeline(cull);
        for (const c of w.scatter) { p.setBindGroup(0, c.cullGroup); p.dispatchWorkgroups(Math.ceil(c.count / 64), 1, 1); }
        p.end();
      }
    }

    if (this._shadowArea) this._sunSlices.forEach((view, k) => { calls += this._drawShadow(enc, k, view, ctx); });
    for (let k = 0; k < this._localShadows; k++) calls += this._drawShadow(enc, 2 + k, this._localShadowSlices[k], ctx);

    const smooth = s.aov === 0, msaa = s.msaa > 1, seeThrough = lists.water.length + lists.glass.length + lists.blend.length > 0 || custom.some((c) => c.stage === 'transparent');
    const ao = (s.ssao || s.ssgi) && smooth, ssr = this._has('ssr'), taa = this._has('taa') && !viewport;
    const needsDepth = seeThrough || ao || ssr || taa || this._depthRequests > 0;
    const drawCustom = (pass, stage, depthWrite) => {
      for (const c of custom) {
        if (c.stage !== stage || (depthWrite !== undefined && c.depthWrite !== depthWrite)) continue;
        pass.setPipeline(c.pipeline);
        if (c.includeMainSceneBindGroup) pass.setBindGroup(0, bg.mainScene); else if (c.includeFrameBindGroup) pass.setBindGroup(0, bg.frameOnly);
        c.draw?.(pass, { ...ctx, pipeline: c.pipeline, resources: c.resources }); calls++;
      }
    };

    const clearValue = { r: 0, g: 0, b: 0, a: 0 };
    const solid = enc.beginRenderPass({
      colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: seeThrough ? rt.ocv : rt.hv, clearValue, loadOp: 'clear', storeOp: seeThrough ? 'store' : 'discard' } : { view: rt.hv, clearValue, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: needsDepth ? 'store' : 'discard' },
    });
    solid.setBindGroup(0, bg.mainScene);
    calls += this._draw(solid, lists.main);
    calls += this._drawScatter(solid, (c) => c.pipe, (c) => {
      solid.setBindGroup(1, c.drawGroup); if (c.uniformGroup) solid.setBindGroup(2, c.uniformGroup);
      solid.drawIndexedIndirect(c.draw, 0); triangles += Math.round((c.mesh.count / 3) * c.visible);
    });
    drawCustom(solid, 'postOpaque', true);
    solid.setPipeline(pipes.get('sky')); solid.setBindGroup(0, bg.sky); solid.draw(3); calls++;
    drawCustom(solid, 'postOpaque', false);
    solid.end();

    const size = [this.width, this.height, 1];
    if (needsDepth) {
      if (msaa) {
        const p = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
        p.setPipeline(pipes.get('dRes')); p.setBindGroup(0, bg.dRes); p.draw(3); p.end(); calls++;
      } else enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, size);
      // Depth of a part of the canvas belongs to another camera, so the next frame cannot use it to hide things.
      this._hasDepth = !viewport;
    }
    if (!msaa && seeThrough) enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, size);
    if (ao) {
      calls += this._fullscreen(enc, rt.sAv, 'sGen', seeThrough ? bg.occlusion.behind : bg.occlusion.all)
        + this._fullscreen(enc, rt.sBv, 'sBlr', bg.blur[0]) + this._fullscreen(enc, rt.sAv, 'sBlr', bg.blur[1]);
    }
    if (seeThrough) {
      const p = enc.beginRenderPass({
        colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: rt.hv, loadOp: 'load', storeOp: 'discard' } : { view: rt.hv, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: rt.dv, depthLoadOp: 'load', depthStoreOp: 'discard' },
      });
      p.setBindGroup(0, bg.tr);
      calls += this._draw(p, lists.water) + this._draw(p, this._sorted(lists.glass, eye));
      p.setBindGroup(0, bg.mainScene);
      calls += this._draw(p, this._sorted(lists.blend, eye));
      drawCustom(p, 'transparent');
      p.end();
    }
    if (ssr) calls += this._fullscreen(enc, rt.ssrv, 'ssr', bg.ssr);

    // Which picture the last passes read: the frame, or the smoothed one written just now.
    let from = 0;
    if (taa) {
      const to = 1 - this._taaIndex;
      calls += this._fullscreen(enc, to ? rt.tBv : rt.tAv, 'taa', bg.taa[this._taaIndex]);
      this._taaIndex = to; this._taaReset = false; from = 1 + to;
    }
    if (smooth && e.bloomStrength > 0.001) {
      calls += this._fullscreen(enc, rt.b0v, 'bBr', bg.bright[from]) + this._fullscreen(enc, rt.b1v, 'bDn', bg.bloom[0]) + this._fullscreen(enc, rt.b2v, 'bDn', bg.bloom[1])
        + this._fullscreen(enc, rt.b1v, 'bUp', bg.bloom[2], 'load') + this._fullscreen(enc, rt.b0v, 'bUp', bg.bloom[3], 'load');
    }
    if (opts.targetTexture !== null) {
      const target = opts.targetTexture ?? this.context.getCurrentTexture(), isTexture = typeof target.createView === 'function';
      const format = opts.targetTexture ? (isTexture ? target.format : opts.targetFormat) : undefined;
      calls += this._fullscreen(enc, isTexture ? target.createView() : target, pipes.composite(format), bg.comp[from], opts.clear === false ? 'load' : 'clear', viewport);
    }

    const readBack = w.scatter.length > 0 && !this._readingBack && this._frame % 30 === 0;
    if (readBack) for (const c of w.scatter) enc.copyBufferToBuffer(c.draw, 0, c.readback, 0, 20);
    d.queue.submit([enc.finish()]);
    if (!this._benchmarking) {
      const done = () => { this._inFlight = Math.max(0, this._inFlight - 1); };
      this._inFlight++; d.queue.onSubmittedWorkDone().then(done, done);
    }
    if (readBack) this._readScatter(w);

    this._frame++;
    if (this._aside) return true;
    const c = this._counts;
    c.cpuSubmitMs = performance.now() - start; c.drawCalls = calls; c.triangles = triangles;
    this._times.add(start);
    return true;
  }

  /**
   * Draw what `camera` sees into a texture, for a mirror, a screen in the scene or a map. Give the texture back as `texture` to draw
   * over it. Returns the texture, which is the caller's to destroy, or null when nothing was drawn.
   */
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
    // The picture on screen goes on as if nothing had been drawn between two of its frames.
    if (main) { this._camera = main; this._writeFrame(main, this._time, null); }
    this._steadyViewProj.set(steady); this._prevViewProj = previous; this._hasDepth = false;
    return to;
  }

  /** How many scatter instances survived culling, for the triangle count. */
  async _readScatter(world) {
    this._readingBack = true;
    let culled = 0;
    await Promise.all(world.scatter.map(async (s) => {
      try { await s.readback.mapAsync(GPUMapMode.READ); } catch { return; /* the scene was replaced meanwhile */ }
      s.visible = new Uint32Array(s.readback.getMappedRange(0, 20))[1]; s.readback.unmap(); culled += Math.max(0, s.count - s.visible);
    }));
    if (world === this._world) this._counts.culledInstances = culled;
    this._readingBack = false;
  }

  // --- picking ---

  /** What was drawn at this pixel. `reason` says why a miss means nothing: no picture was looked at. */
  pickAt(x, y) {
    const next = this._pickQueue.then(() => this._pick(clamp(Math.floor(x) || 0, 0, this.width - 1), clamp(Math.floor(y) || 0, 0, this.height - 1)));
    this._pickQueue = next.catch(() => { /* the caller of this pick is told; the next one goes on */ });
    return next;
  }

  async _pick(x, y) {
    const miss = (reason) => ({ hit: false, pickId: 0, objectId: null, id: null, name: null, layer: null, objectIndex: -1, x, y, ...(reason ? { reason } : {}) });
    const blocked = () => (this.disposed ? 'the renderer is disposed' : this.deviceLost ? 'the graphics card is lost' : !this.initialized ? 'the renderer is not ready' : this._frame === 0 ? 'no frame was drawn yet' : null);
    if (blocked()) return miss(blocked());
    this._sync();
    await this._pipes.start([...new Set([...this._world.lists.pick.map((it) => it.pipe), ...this._world.scatter.map((s) => s.pick)])]);
    if (blocked()) return miss(blocked());
    this._sync();
    const d = this.device, rt = this._rt, w = this._world, buffer = this._pickBuffer;
    if (!rt.pk) {
      this._target('pk', this.width, this.height, 'r32uint', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
      this._target('pd', this.width, this.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT);
    }
    const enc = d.createCommandEncoder();
    const p = enc.beginRenderPass({ colorAttachments: [{ view: rt.pkv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }], depthStencilAttachment: { view: rt.pdv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    p.setBindGroup(0, this._bg.pk);
    this._draw(p, w.lists.pick);
    this._drawScatter(p, (s) => s.pick, (s) => { p.setBindGroup(1, s.drawGroup); p.drawIndexedIndirect(s.draw, 0); });
    const passes = this._working('pick');
    for (const c of passes) {
      if (c.pipeline) {
        p.setPipeline(c.pipeline);
        if (c.includeMainSceneBindGroup) p.setBindGroup(0, this._bg.mainScene); else if (c.includeFrameBindGroup) p.setBindGroup(0, this._bg.frameOnly);
      }
      c.draw?.(p, {
        device: d, queue: d.queue, encoder: enc, renderer: this, width: this.width, height: this.height, camera: this._camera, frustumPlanes: this._frustum,
        frameBindGroup: this._bg.frameOnly, mainSceneBindGroup: this._bg.mainScene, pickColorFormat: 'r32uint', pickDepthFormat: 'depth32float', pipeline: c.pipeline, resources: c.resources,
      });
    }
    p.end();
    enc.copyTextureToBuffer({ texture: rt.pk, origin: [x, y, 0] }, { buffer, bytesPerRow: 256 }, [1, 1, 1]);
    d.queue.submit([enc.finish()]);
    // Only dispose() and the loss of the graphics card can stop this, and the news of a loss may come later.
    try { await buffer.mapAsync(GPUMapMode.READ); } catch { return miss(blocked() ?? 'the graphics card is lost'); }
    const pickId = new Uint32Array(buffer.getMappedRange(0, 4))[0];
    buffer.unmap();
    if (!pickId) return miss();
    let found = w.picked(pickId);
    for (const c of passes) found ??= c.resolvePick?.(pickId) ?? null;
    const id = found?.id ?? null;
    return { hit: true, pickId, name: id, layer: null, objectIndex: -1, ...found, id, objectId: id, x, y };
  }

  // --- numbers and the end ---

  getTelemetry() {
    const s = this._settings, w = this._world, c = this._counts, px = this.width * this.height;
    // Bytes of the targets in resize(), the sun's shadow maps, and the two sets of material pictures (three arrays with mip levels each).
    const targets = px * ((s.msaa > 1 ? 8 * s.msaa : 0) + 4 * s.msaa + 20 + (s.taa ? 16 : 0) + 2.63 + (16 + (s.ssr ? 8 : 0)) / 4) + (this._shadowSize ?? 0) ** 2 * 8;
    const pictures = [this.pbrBaker, this._textures?.arrays].reduce((sum, a) => sum + (a ? 3 * a.size * a.size * 4 * 1.334 * a.layerCount : 0), 0);
    return {
      backend: 'webgpu', width: this.width, height: this.height, ...this._times.stats(), cpuSubmitMs: Number(c.cpuSubmitMs.toFixed(2)),
      drawCalls: c.drawCalls, triangles: c.triangles, totalInstances: w?.instanceCount ?? 0, culledInstances: c.culledInstances,
      batches: w?.lists ? ['main', 'water', 'glass', 'blend'].reduce((n, k) => n + w.lists[k].length, w.scatter.length) : 0,
      customPasses: KINDS.reduce((n, k) => n + this._passes[k].size, 0), vramEstimateMB: Number(((targets + pictures + (w?.bytes ?? 0)) / 1048576).toFixed(2)), aovMode: AOV_NAMES[s.aov],
      msaa: s.msaa, ssao: s.ssao, ssgi: s.ssgi, ssr: s.ssr, taa: s.taa, hdri: Boolean(this._hdri), shadowCascades: 2, deviceLost: this.deviceLost || Boolean(this._recovery),
    };
  }

  async runGpuBenchmark(frames = 120, camera = null) {
    const n = Math.max(1, Number(frames) | 0);
    if (!this.initialized) return { frames: 0, totalMs: 0, wallMsPerFrame: 0, uncappedFps: 0 };
    const cam = camera ?? this._camera ?? { eye: [0, 3, 10], target: [0, 0, 0] }, t = this._time, q = this.device.queue;
    this._benchmarking = true;
    try {
      this.render(cam, t); this.render(cam, t + 1 / 60); await q.onSubmittedWorkDone();
      const start = performance.now();
      for (let k = 0; k < n; k++) this.render(cam, t + (k + 2) / 60);
      await q.onSubmittedWorkDone();
      const ms = Math.max(0.001, performance.now() - start);
      return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number((ms / n).toFixed(3)), uncappedFps: Number(((1000 * n) / ms).toFixed(1)) };
    } finally { this._benchmarking = false; this._inFlight = 0; }
  }

  _freeDevice() {
    this.context?.unconfigure?.();
    // A device the caller gave us is the caller's to destroy.
    if (this._ownsDevice) this.device?.destroy();
    this.device = this.context = null;
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true; this.initialized = false;
    this._free();
  }
  _free() {
    this.clearCustomPasses(); this._shadowBounds.clear();
    this._world?.dispose(); this._textures?.dispose(); this._freeTargets();
    destroyAll([
      this.pbrBaker, this._hdri, this._hdriFallback, this._sunShadow, this._localShadow, this._frameBuffer, this._cascadeBuffer, this._blurBuffer, this._bloomBuffer,
      this._lightMatrixBuffer, this._lightBuffer, this._clusterBuffer, this._clusterList, this._pickBuffer, ...Object.values(this._plain ?? {}).map((p) => p.texture),
    ]);
    this._freeDevice();
  }
}
