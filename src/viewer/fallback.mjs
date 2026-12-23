// What the WebGL 2 and software backends share: the list of what they leave out, how they read a scene, and live editing.
import {
  AOV_MODES, aovName, BUILTIN_TEXTURES, entryTransform, ENVIRONMENT_PRESETS, hasExplicitSun, normalizeEnvironment, normalizeMaterial, normalizeTransform, resolveTextureLayer, stablePickId,
  unpackCompactScatter, vec3, warnOnce, wornMaterial,
} from '../core/index.mjs';
import { FrameTimes } from '../gpu/frame-times.mjs';
import { asScene, LiveScene, SceneEdits } from '../gpu/live-scene.mjs';
import { resolveExternalTexSource } from '../gpu/texture-source.mjs';

const WHAT = 'the plain numbers of the material are used', SMOOTH = 'the surface stays smooth', SKY = 'the sky colours light the scene';

/**
 * Inputs that a fallback does not draw: [WebGL 2, software, what is drawn instead]. WebGPU draws all of them, and whatever is not
 * listed here works everywhere. Keys are the names the input has on a material, an environment, a scene or a viewer.
 */
export const BACKEND_SUPPORT = /* @__PURE__ */ Object.freeze({
  // materials
  texture: [false, false, 'its average colour and roughness are used'],
  normalTexture: [true, false, SMOOTH],
  metallicRoughnessTexture: [true, false, WHAT],
  occlusionTexture: [true, false, 'creases are not darkened'],
  emissiveTexture: [true, false, 'the surface does not glow'],
  transmissionTexture: [false, false, 'light passes evenly'],
  sheenColorTexture: [false, false, 'the plain sheenColor is used'],
  sheenRoughnessTexture: [false, false, 'the plain sheenRoughness is used'],
  iridescenceTexture: [false, false, 'the plain iridescence is used'],
  iridescenceThicknessTexture: [false, false, 'the maximum iridescence thickness is used'],
  lightmapTexture: [false, false, 'baked lightmaps are not applied'],
  shadowCatcher: [false, false, 'the surface is drawn normally instead of catching shadows only'],
  clipPlanes: [false, false, 'the geometry is not clipped'],
  polygonOffset: [false, false, 'coplanar surfaces are not depth-biased'],
  positionOffset: [false, false, 'vertices keep their rest positions'],
  deriveRoughness: [false, false, 'roughness is not derived from texture micro-relief'],
  surfaceMicro: [false, false, 'micro-normal detail is omitted'],
  terrainClip: [false, false, 'terrain clip-map blending is omitted'],
  triplanar: [false, false, 'the texture follows the UVs'],
  dispersion: [true, false, 'colours do not split'],
  anisotropy: [true, false, 'highlights stay round'],
  height: [true, true, SMOOTH],
  // environments
  hdri: [true, false, SKY],
  cloudCoverage: [false, false, 'the sky is clear'],
  bloomStrength: [false, false, 'bright areas do not bleed'],
  vignette: [false, false, 'corners are as bright as the middle'],
  ssaoStrength: [false, false, 'only baked cavities are darkened'],
  ssgiStrength: [false, false, 'light does not bounce'],
  ssrStrength: [false, false, 'only the sky is reflected'],
  shadowStrength: [true, false, 'nothing casts a shadow'],
  shadowRange: [true, false, 'nothing casts a shadow'],
  // scenes and viewers
  lights: [true, false, 'only the sun and the sky light the scene'],
  areaLights: [false, false, 'area lights are ignored'],
  skinning: [true, true, 'the mesh keeps its rest pose'],
  morphWeights: [true, true, 'the mesh keeps its base shape'],
  topology: [true, false, 'lines and points are not shown'],
  shadows: [true, false, 'nothing casts a shadow'],
  views: [true, false, 'only the main view is drawn'],
  ortho: [true, true, 'perspective projection is used'],
  taa: [false, false, 'frames are not blended'],
  compactTextures: [false, false, 'textures are uploaded individually rather than packed into WebGPU arrays'],
  maxExternalTextureSize: [false, false, 'external textures keep their native size'],
  shadowRefreshMs: [false, false, 'shadows are redrawn every frame'],
  opaqueOnly: [false, false, 'offscreen captures draw all layers'],
  gpuCull: [false, false, 'frustum culling runs on the CPU instead of GPU compute'],
  edgeSmoothing: [false, false, 'post-process edge smoothing is omitted'],
  contactShadows: [false, false, 'screen-space contact shadows are omitted'],
  taaMotionWeight: [false, false, 'frames are not blended'],
  taaJitterScale: [false, false, 'frames are not blended'],
  sunCascades: [false, false, 'a single sun shadow map is used'],
  froxelFog: [false, false, 'volumetric fog shafts are omitted'],
  ssrVndf: [false, false, 'only the sky is reflected'],
  gi: [false, false, 'real-time diffuse GI probes are omitted'],
  decals: [false, false, 'projected decals are not drawn'],
  reflectionProbes: [false, false, 'only the sky or HDRI is reflected'],
});

const BACKENDS = ['webgl2', 'software'], TITLES = { webgl2: 'WebGL 2', software: 'software' };

/** Whether a backend draws one of the BACKEND_SUPPORT inputs. */
export const supports = (backend, name) => BACKEND_SUPPORT[name]?.[BACKENDS.indexOf(backend)] ?? true;

const isSet = (v) => v != null && v !== false && v !== 0 && v !== 'none' && v !== 'solid' && v !== 'off' && v.length !== 0
  && !(typeof v === 'object' && !Array.isArray(v) && (v.enabled === false || v.mode === 'off'));

/** Warn, once for each, about what `input` asks for and `backend` leaves out. `usual` holds values nobody needs to hear about. */
export function warnDropped(backend, input, usual = {}) {
  for (const [name, value] of Object.entries(input ?? {})) {
    if (supports(backend, name) || !isSet(value) || value === usual[name]) continue;
    warnOnce(`The ${TITLES[backend]} backend does not draw "${name}": ${BACKEND_SUPPORT[name][2]}. WebGPU draws it.`);
  }
}

const warnEnvironment = (backend, env) => {
  if (env && typeof env === 'object') warnDropped(backend, env, { ...normalizeEnvironment(), ...ENVIRONMENT_PRESETS[env.preset] });
};

function materialFeatures(m) {
  if (!m || typeof m !== 'object') return m;
  const fg = m.fieldGraph, h = fg?.ast?.height;
  const posOff = Boolean(fg && (fg.hasVertexStage || fg.wgslVertex || fg.ast?.positionOffset));
  const sc = Boolean(m.shadowCatcher || m.layer === 'shadow-catcher');
  if (!h && !posOff && !sc) return m;
  return {
    ...m,
    ...(h ? { height: h.op !== 'const' } : null),
    ...(posOff ? { positionOffset: true } : null),
    ...(sc ? { shadowCatcher: true } : null),
  };
}

function optFeatures(opts) {
  if (!opts || typeof opts !== 'object') return null;
  return {
    hdri: opts.hdri,
    taa: opts.taa,
    ssrStrength: opts.ssr,
    shadows: opts.shadows,
    views: opts.views?.length > 1,
    ortho: opts.ortho ?? opts.camera?.ortho,
    compactTextures: opts.compactTextures,
    maxExternalTextureSize: opts.maxExternalTextureSize,
    shadowRefreshMs: Number(opts.shadowRefreshMs) > 0 ? opts.shadowRefreshMs : false,
    opaqueOnly: opts.opaqueOnly,
    gpuCull: opts.gpuCull,
    edgeSmoothing: opts.edgeSmoothing,
    contactShadows: opts.contactShadows,
    taaMotionWeight: opts.taaMotionWeight,
    taaJitterScale: opts.taaJitterScale,
    sunCascades: Number(opts.sunCascades) > 2 ? opts.sunCascades : false,
    froxelFog: opts.froxelFog,
    ssrVndf: opts.ssrVndf,
    gi: opts.gi,
    reflectionProbes: opts.reflectionProbes,
  };
}

/** Whether a `topology` is one of triangles. Lines and points have no area. */
export const isFilled = (topology) => !topology || topology.startsWith('triangle');

const scanScene = (backend, scene, opts, hit) => {
  const env = opts?.environment ?? scene?.environment;
  if (env && typeof env === 'object') hit(env, { ...normalizeEnvironment(), ...ENVIRONMENT_PRESETS[env.preset] });
  hit({
    lights: opts?.lights ?? scene?.lights,
    areaLights: opts?.areaLights ?? scene?.areaLights,
    decals: opts?.decals ?? scene?.decals?.some?.((d) => d?.visible !== false),
    reflectionProbes: opts?.reflectionProbes ?? scene?.reflectionProbes,
    skinning: scene?.skins?.length ? true : scene?.objects?.some((o) => o?.mesh?.joints || o?.mesh?.skinOffsets),
    ...(optFeatures(opts) ?? {}),
  });
  for (const { mesh, morphWeights: w, topology = mesh?.topology } of (scene?.objects ?? []).filter(Boolean)) {
    if (mesh?.morphTargets?.length || mesh?.morphOffsets?.length) hit({ morphWeights: w?.some?.((v) => v !== 0) });
    if (!isFilled(topology)) hit({ topology });
  }
  const mats = new Set(scene?.materials ?? []);
  for (const o of scene?.objects ?? []) {
    if (!o) continue;
    const w = wornMaterial(scene, o);
    for (const m of Array.isArray(w) ? w : [w]) if (m) mats.add(m);
    for (const g of o.groups ?? []) if (g?.material && typeof g.material === 'object') mats.add(g.material);
  }
  for (const layer of scene?.scatterLayers ?? []) {
    if (!layer) continue;
    const w = layer.material ?? wornMaterial(scene, layer);
    for (const m of Array.isArray(w) ? w : [w]) if (m) mats.add(m);
  }
  for (const m of mats) hit(materialFeatures(m));
};

/** Tell the author of a scene what `backend` will leave out. */
export function warnScene(backend, scene) { scanScene(backend, scene, null, (x, u) => warnDropped(backend, x, u)); }

function warnMaterial(backend, m) {
  warnDropped(backend, materialFeatures(m));
}

/** Deterministic sorted list of BACKEND_SUPPORT feature names that `scene`/`opts` use but `backend` omits. */
export function collectOmittedFeatures(backend, scene = null, opts = {}) {
  const out = new Set();
  scanScene(backend, scene, opts, (x, u = {}) => {
    for (const [k, v] of Object.entries(x ?? {})) if (!supports(backend, k) && isSet(v) && v !== u[k]) out.add(k);
  });
  return [...out].sort();
}

/** normalizeMaterial() with a built-in texture folded into the plain numbers the way the WebGPU shader multiplies it in. */
function plainMaterial(raw, layer, keepEmissiveMap = false) {
  const m = normalizeMaterial(layer ? { ...raw, layer } : raw);
  const t = m.texture === null || m.baseColorTexture ? null : BUILTIN_TEXTURES[resolveTextureLayer(m.texture)];
  if (t) {
    m.color = m.color.map((c, i) => c * t.color[i]);
    m.roughness = Math.min(1, m.roughness * (0.65 + 0.7 * t.roughness));
    if (m.metallic > 0.5) m.metallic = Math.min(1, m.metallic * (0.88 + 0.18 * t.metallic));
  }
  const glow = m.emissiveTexture && !keepEmissiveMap ? 0 : m.emissiveIntensity;
  m.emissive = m.emissive.map((c) => c * glow);
  return m;
}

/**
 * Who an object or scatter layer (index below 0) is, and what it looks like. `named` is the place in `scene.materials` that scatter
 * records give, 0 for the layer's own material.
 */
export function describe(scene, entry, index, named = 0, keepEmissiveMap = false) {
  const id = String(entry.id ?? entry.name ?? (index < 0 ? `scatter_${-1 - index}` : `obj_${index}`));
  const w = named ? scene.materials?.[named] : wornMaterial(scene, entry);
  const raw = (Array.isArray(w) ? w[0] : w) ?? {}, material = plainMaterial(raw, entry.layer, keepEmissiveMap);
  return { entry, index, named, id, name: entry.name ?? id, pickId: (entry.pickId >>> 0) || stablePickId(id), raw, material, layer: material.layer, castShadow: entry.castShadow !== false };
}

/** Whether something hides what is behind it. Water, glass and blended layers do not. */
export const isSolid = (item) => item.layer === 'opaque' || item.layer === 'cutout';
/** Whether the inside of something is drawn too. */
export const isTwoSided = (item) => item.material.doubleSided || item.layer === 'cutout' || item.layer === 'water';

/** Everything a backend needs to draw one object of a scene. */
export function readObject(scene, entry, index) {
  return { ...describe(scene, entry, index), matrix: entryTransform(entry, `object "${entry.id ?? index}"`).matrix, receiveShadow: entry.receiveShadow !== false };
}

/** Expand an object into per-group draw items when `entry.groups` or `mesh.groups` assign ranges, materials, or sub-IDs. */
export function readObjectGroups(scene, entry, index) {
  const base = readObject(scene, entry, index), mesh = entry.mesh, mg = mesh?.groups;
  const rawG = entry.groups?.length ? entry.groups : (mg?.length ? mg : null);
  if (!rawG) return [base];
  const indexCount = mesh?.indexCount ?? mesh?.indices?.length ?? Math.floor((mesh?.positions?.length ?? 0) / 3);
  const out = [];
  for (const g of rawG) {
    if (!g) continue;
    const rawStart = (g.firstIndex ?? g.start ?? 0) | 0, rawCnt = (g.count ?? 0) | 0;
    if (rawStart < 0 || rawCnt < 0 || rawStart + rawCnt > indexCount) {
      warnOnce(`Object "${base.id}" group [${rawStart}, ${rawStart + rawCnt}) exceeds index count ${indexCount}; clamping to valid range.`);
    }
    const start = Math.max(0, Math.min(rawStart, indexCount));
    const cnt = Math.max(0, Math.min(rawCnt, indexCount - start));
    if (cnt <= 0) continue;
    const mref = g.material ?? (Array.isArray(entry.material) ? entry.material[g.materialIndex ?? 0] : g.materialIndex);
    const raw = (mref != null ? wornMaterial(scene, typeof mref === 'number' ? { materialIndex: mref } : { material: mref }) : null) ?? base.raw;
    const material = raw === base.raw ? base.material : plainMaterial(raw, g.layer ?? entry.layer);
    const id = g.id != null ? String(g.id) : base.id;
    const pickId = (g.pickId >>> 0) || (g.id != null ? stablePickId(id) : base.pickId);
    out.push({ ...base, id, name: g.name ?? (g.id != null ? id : base.name), pickId, raw, material, layer: material.layer, sliceStart: start, sliceCount: cnt });
  }
  return out;
}

/** The same for a scatter layer: one description for each material its records name, with their instances. */
export function readScatter(scene, entry, index) {
  const groups = new Map();
  let slot = -1;
  for (const r of unpackCompactScatter(entry.records)) {
    slot++;
    // Fixed-capacity scatter buffers use zero scale for unoccupied slots.
    // Their quaternion can be empty too, so skip them before normalisation.
    if (r.scale === 0) continue;
    if (!groups.has(r.materialId)) groups.set(r.materialId, []);
    const { matrix } = normalizeTransform({ pos: r.pos, scale: r.scale, quat: r.quat }, null, `scatter "${entry.id ?? index}"`);
    groups.get(r.materialId).push({ matrix, seed: r.tint ? r.seed / 255 : r.seed / 65535, bend: r.bend, tint: r.tint, slot });
  }
  return [...groups].map(([named, instances]) => ({ ...describe(scene, entry, -1 - index, named), instances, maxDistance: entry.maxDistance ?? 0, minDistance: entry.minDistance ?? 0, rangeFromOrigin: entry.rangeFromOrigin ?? false }));
}

/** The triangles of a mesh. One without indices uses its vertices in order. */
export const indicesOf = (mesh) => mesh.indices ?? Uint32Array.from({ length: mesh.positions.length / 3 }, (_, i) => i);

/** The 3x3 that turns normals with a matrix: they stay at right angles to the surface when it is squashed or mirrored. */
export function normalMatrix(m) {
  const x = [m[0], m[1], m[2]], y = [m[4], m[5], m[6]], z = [m[8], m[9], m[10]], sign = isMirrored(m) ? -1 : 1;
  return Float32Array.from([...vec3.cross(y, z), ...vec3.cross(z, x), ...vec3.cross(x, y)], (v) => v * sign);
}
export const isMirrored = (m) => vec3.dot([m[0], m[1], m[2]], vec3.cross([m[4], m[5], m[6]], [m[8], m[9], m[10]])) < 0;

/**
 * One texture slot of an item, ready to copy (`rgba` or `bitmap`) or still to `load()`. Null when it has none, or none that can be shown.
 * `key` is the same for everything that uses the same image. `errors` collects what went wrong, for getLoadErrors().
 */
export function openTexture(backend, scene, item, errors = null, slot = 'baseColorTexture') {
  const ref = item.material[slot];
  if (ref == null) return null;
  let src = null;
  const label = slot === 'baseColorTexture' ? 'colour texture' : slot;
  const fail = (why) => {
    const error = `The ${label} of "${item.id}" cannot be shown by the ${TITLES[backend]} backend: ${why}. The object is drawn without it.`;
    warnOnce(error);
    if (errors && !errors.some((e) => e.error === error)) errors.push({ materialId: String(item.material.name ?? item.id), slot, url: src?.url ?? null, error });
    return null;
  };
  src = resolveExternalTexSource(ref, scene, fail);
  if (!src) return null;
  if (src.gpuTexture) return fail('it is a WebGPU texture');
  if (src.compressed && !src.rgba) return fail('compressed KTX2 needs an RGBA fallback');
  const { width, height, rgba, bitmap } = src;
  const srgb = src.srgb !== undefined ? Boolean(src.srgb) : (slot === 'baseColorTexture' || slot === 'emissiveTexture');
  return {
    key: src.key, srgb, width, height, fail, rgba,
    bitmap: bitmap && (bitmap.complete ?? true) && width > 0 ? bitmap : null,
    async load() {
      if (bitmap) { await bitmap.decode(); return bitmap; }
      let blob = src.bytes && new Blob([src.bytes], { type: src.mimeType });
      if (!blob) {
        const response = await fetch(src.url);
        if (!response.ok) throw new Error(`HTTP ${response.status} for ${src.url}`);
        blob = await response.blob();
      }
      return createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    },
  };
}

/** The scene of a fallback. It tells its renderer what an edit changed; `what` is the name of the hook in LiveScene. */
class FallbackScene extends LiveScene {
  constructor(scene, tell) {
    super(scene);
    this.fill();
    for (const what of ['dressed', 'reworn', 'posed', 'morphed', 'moved', 'remeshed', 'added', 'removed', 'closeGeometry', 'rescattered']) this[what] = (x, _, patch) => tell(what, x, patch);
  }
  /** Scatter layers are drawn with one id each, so which instance was hit is not known. */
  pickedScatter(id) {
    const s = this.scatter.find((x) => ((x.obj.pickId >>> 0) || stablePickId(x.id)) === id);
    return s ? [s, null] : null;
  }
}

export const TONE_MODES = /* @__PURE__ */ Object.freeze({ agx: 0, 'pbr-neutral': 1, pbrNeutral: 1, none: 2, extended: 2 });

/**
 * The parts of a renderer that both fallbacks share. The calls that edit a scene are those of SceneEdits. What one changes is in the
 * scene itself, so it survives a new frame, a lost context and a capture. A backend with a copy of the scene of its own overrides
 * `_changed` to bring that copy up to date.
 */
const loadSky = () => import('../bake/scatter-sky-map.mjs');

export class FallbackRenderer extends SceneEdits {
  constructor(backend, opts = {}) {
    super();
    this.backend = backend;
    this.opts = opts;
    this.width = this.height = this.dpr = 1;
    this.aovMode = 'beauty';
    this._toneName = opts.toneMapping in TONE_MODES ? opts.toneMapping : 'agx';
    this._toneMode = TONE_MODES[this._toneName] ?? 0;
    this._settings = { lights: [] };
    this._times = new FrameTimes();
    this._counts = { cpuSubmitMs: 0, drawCalls: 0, triangles: 0 };
    this._errors = [];
    this._skyM = opts.scatterSkyMap ?? null;
    this._world = new FallbackScene(asScene(null), () => {});
    this._authorSetSun = hasExplicitSun(opts.environment);
    this.environment = normalizeEnvironment(opts.environment);
    warnEnvironment(backend, opts.environment);
    this._warnOptions(opts);
  }

  _warnOptions(opts) {
    const f = optFeatures(opts);
    if (f) warnDropped(this.backend, f);
  }

  get scene() { return this._world.scene; }

  /** `what` is 'scene' or the name of a hook of LiveScene, `x` what it is called with, `patch` the edit of a material. */
  _changed(_what, _x, _patch) {}

  setScene(input) {
    const scene = asScene(input);
    this._errors = [];
    this._world = new FallbackScene(scene, (what, x, patch) => this._changed(what, x, patch));
    const envInput = scene.environment ?? this.opts.environment;
    this._authorSetSun = hasExplicitSun(envInput);
    this.environment = normalizeEnvironment(envInput);
    super.setLights(scene.lights);
    const scMap = scene.scatterSkyMap ?? (this._skyOwn ? (this.opts.scatterSkyMap ?? null) : this._skyM);
    this._skyOwn = Boolean(scene.scatterSkyMap);
    this._skyM = scMap;
    if (scMap && !this._glSky) this._s?.load?.push(this.setScatterSkyMap(scMap, this._skyOwn));
    warnScene(this.backend, scene);
    this._changed('scene');
  }

  setEnvironment(patch) {
    warnEnvironment(this.backend, patch);
    if (hasExplicitSun(patch)) this._authorSetSun = true;
    this.environment = normalizeEnvironment(patch, this.environment);
  }

  // An edit of something that is not drawn is kept all the same, and the warning says that it does not show.

  addObject(object) {
    const done = super.addObject(object);
    if (done) warnScene(this.backend, { materials: this.scene.materials, objects: this.scene.objects.slice(-1) });
    return done;
  }
  _edit(ref, patch, call) {
    const done = super._edit(ref, patch, call);
    if (done) warnMaterial(this.backend, patch);
    return done;
  }
  setMesh(ref, mesh) {
    const done = super.setMesh(ref, mesh);
    if (done) warnScene(this.backend, { objects: [{ mesh }] });
    return done;
  }
  setLights(lights) {
    warnDropped(this.backend, { lights });
    super.setLights(lights);
  }
  updateLight(index, patch) {
    warnDropped(this.backend, { lights: true });
    return super.updateLight(index, patch);
  }
  setHDRI(source) { warnDropped(this.backend, { hdri: source }); return Promise.resolve(null); }
  setAreaLights(list) { warnDropped(this.backend, { areaLights: list }); return Promise.resolve(null); }
  setReflectionProbes(list) { warnDropped(this.backend, { reflectionProbes: list }); return Promise.resolve(null); }
  bakeReflectionProbes() { return Promise.resolve(0); }
  setTAA(on) { warnDropped(this.backend, { taa: on }); return Promise.resolve(); }
  setSSR(on) { warnDropped(this.backend, { ssrStrength: on }); return Promise.resolve(); }
  setClipPlanes(planes) { warnDropped(this.backend, { clipPlanes: planes }); return null; }
  setGI(mode) { warnDropped(this.backend, { gi: mode }); return Promise.resolve(null); }
  setFroxelFog(on) { warnDropped(this.backend, { froxelFog: on }); return Promise.resolve(null); }
  getScatterSkyMap() { return this._skyM ?? null; }
  async setScatterSkyMap(map, own = false) {
    this._skyOwn = own;
    const g = map ? (await loadSky()).glSky : null;
    if (g) this._glSky = g;
    this._skyM = g ? g.norm(map) : null;
    this._changed('sky');
    this.opts.onNeedsFrame?.();
    return this._skyM;
  }
  async bakeScatterSkyMap(opts) { return this.setScatterSkyMap(await (await loadSky()).glSky.bake(this.scene, opts)); }
  getSunCascades() { return this.backend === 'webgl2' ? 1 : 0; }
  setSunCascades(count) { if (Number(count) > 2) warnDropped(this.backend, { sunCascades: count }); return this.getSunCascades(); }
  /** There are no blended frames to forget. */
  resetTAA() {}

  /** One of AOV_MODES, by name in any case or by number. False for a name that is none of them. */
  setAOVMode(mode) {
    const name = aovName(mode);
    this.aovMode = name ?? this.aovMode;
    return name !== null;
  }

  setToneMapping(mode = 'agx') {
    if (!(mode in TONE_MODES)) return false;
    this._toneName = mode;
    this._toneMode = TONE_MODES[mode];
    return true;
  }

  resize(width, height, dpr = 1) {
    this.width = Math.max(1, Math.round(width));
    this.height = Math.max(1, Math.round(height));
    this.dpr = dpr;
    // Setting a size clears a canvas, even when it is the same size.
    if (this.canvas && this.canvas.width !== this.width) this.canvas.width = this.width;
    if (this.canvas && this.canvas.height !== this.height) this.canvas.height = this.height;
  }

  capabilities() {
    const can = (name) => supports(this.backend, name);
    return {
      backend: this.backend, instancing: true, autoInstancing: this.backend === 'webgl2', computePasses: false, liveFieldMaterials: true,
      shadows: can('shadows'), skinning: can('skinning'), clusteredLighting: can('lights'), lights: can('lights'), maxLights: can('lights') ? 64 : 0,
      hdri: can('hdri'), normalMap: can('normalTexture'), views: can('views'), ortho: can('ortho'),
      bloom: can('bloomStrength'), vignette: can('vignette'), ssao: can('ssaoStrength'), ssgi: can('ssgiStrength'), ssr: can('ssrStrength'), taa: can('taa'),
      pbrTextureSlots: ['baseColorTexture', ...Object.keys(BACKEND_SUPPORT).filter((name) => name.endsWith('Texture') && can(name))], aovModes: Object.keys(AOV_MODES),
    };
  }

  /** Call when a frame was drawn that began at `started`. */
  _drawn(started, drawCalls, triangles) {
    this._frame++;
    this._times.add(started);
    this._counts = { cpuSubmitMs: Number((performance.now() - started).toFixed(2)), drawCalls, triangles };
  }

  getTelemetry() {
    return {
      backend: this.backend, width: this.width, height: this.height, ...this._times.stats(), ...this._counts, totalInstances: this._world.instanceCount,
      aovMode: this.aovMode, deviceLost: this.deviceLost,
    };
  }

  /** What could not be loaded since setScene(): `[{ materialId, slot, url, error }]`. */
  getLoadErrors() { return [...this._errors]; }
  whenReady() { return this.whenTexturesReady ? this.whenTexturesReady() : Promise.resolve(); }
  whenHdriReady() { return Promise.resolve(null); }
}
