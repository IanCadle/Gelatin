// What the WebGL 2 and software backends share: the list of what they leave out, how they read a scene, and live editing.
import {
  AOV_MODES, BUILTIN_TEXTURES, closestName, editMaterial, ENVIRONMENT_PRESETS, findObject, MATERIAL_KEYS, normalizeEnvironment,
  normalizeMaterial, normalizeTransform, resolveTextureLayer, stablePickId, unpackCompactScatter, vec3, warnOnce,
} from '../core/index.mjs';
import { resolveExternalTexSource } from '../gpu/pbr-baker.mjs';

const WHAT = 'the plain numbers of the material are used', SMOOTH = 'the surface stays smooth', SKY = 'the sky colours light the scene';

/**
 * Inputs that a fallback does not draw: [WebGL 2, software, what is drawn instead]. WebGPU draws all of them, and whatever is not
 * listed here works everywhere. Keys are the names the input has on a material, an environment, a scene or a viewer.
 */
export const BACKEND_SUPPORT = /* @__PURE__ */ Object.freeze({
  // materials
  texture: [false, false, 'its average colour and roughness are used'],
  normalTexture: [false, false, SMOOTH],
  metallicRoughnessTexture: [false, false, WHAT],
  occlusionTexture: [false, false, 'creases are not darkened'],
  emissiveTexture: [false, false, 'the surface does not glow'],
  transmissionTexture: [false, false, 'light passes evenly'],
  triplanar: [false, false, 'the texture follows the UVs'],
  dispersion: [true, false, 'colours do not split'],
  anisotropy: [true, false, 'highlights stay round'],
  height: [true, false, SMOOTH],
  // environments
  hdri: [false, false, SKY],
  cloudCoverage: [false, false, 'the sky is clear'],
  bloomStrength: [false, false, 'bright areas do not bleed'],
  vignette: [false, false, 'corners are as bright as the middle'],
  ssaoStrength: [false, false, 'only baked cavities are darkened'],
  ssgiStrength: [false, false, 'light does not bounce'],
  ssrStrength: [false, false, 'only the sky is reflected'],
  shadowStrength: [true, false, 'nothing casts a shadow'],
  shadowRange: [true, false, 'nothing casts a shadow'],
  // scenes and viewers
  lights: [false, false, 'only the sun and the sky light the scene'],
  skinning: [true, false, 'the mesh keeps its rest pose'],
  morphWeights: [true, false, 'the mesh keeps its base shape'],
  shadows: [true, false, 'nothing casts a shadow'],
  taa: [false, false, 'frames are not blended'],
});

const BACKENDS = ['webgl2', 'software'], TITLES = { webgl2: 'WebGL 2', software: 'software' };

/** Whether a backend draws one of the BACKEND_SUPPORT inputs. */
export const supports = (backend, name) => BACKEND_SUPPORT[name]?.[BACKENDS.indexOf(backend)] ?? true;

const isSet = (v) => v != null && v !== false && v !== 0 && v !== 'none' && v !== 'solid' && v.length !== 0;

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

/** A scene, a bare mesh or a list of objects, as something with `objects`. */
export function asScene(input) {
  if (!input) return { objects: [] };
  if (Array.isArray(input)) return { objects: input };
  if (input.positions && input.indices) return { objects: [{ id: input.id ?? 'mesh_0', mesh: input }] };
  if (!input.objects && !input.scatterLayers) {
    warnOnce('The scene has no "objects" list, so nothing is drawn. Pass a scene from createScene(), a mesh, or a list of objects.');
  }
  return input;
}

/** Tell the author of a scene what `backend` will leave out. */
export function warnScene(backend, scene) {
  warnEnvironment(backend, scene.environment);
  warnDropped(backend, { lights: scene.lights, skinning: scene.skins ?? scene.objects?.some((o) => o?.mesh?.joints) });
  for (const o of scene.objects ?? []) if (o?.mesh?.morphTargets ?? o?.mesh?.targets) warnDropped(backend, { morphWeights: o.morphWeights?.some?.((w) => w !== 0) });
  for (const m of new Set([...(scene.materials ?? []), ...(scene.objects ?? []).map((o) => o?.material)])) warnMaterial(backend, m);
}

function warnMaterial(backend, m) {
  const height = m?.fieldGraph?.ast?.height;
  warnDropped(backend, height ? { ...m, height: height.op !== 'const' } : m);
}

/** normalizeMaterial() with a built-in texture folded into the plain numbers the way the WebGPU shader multiplies it in. */
function plainMaterial(raw, layer) {
  const m = normalizeMaterial(layer ? { ...raw, layer } : raw);
  const t = m.texture === null || m.baseColorTexture ? null : BUILTIN_TEXTURES[resolveTextureLayer(m.texture)];
  if (t) {
    m.color = m.color.map((c, i) => c * t.color[i]);
    m.roughness = Math.min(1, m.roughness * (0.65 + 0.7 * t.roughness));
    if (m.metallic > 0.5) m.metallic = Math.min(1, m.metallic * (0.88 + 0.18 * t.metallic));
  }
  const glow = m.emissiveTexture ? 0 : m.emissiveIntensity;
  m.emissive = m.emissive.map((c) => c * glow);
  return m;
}

/** Who an object or scatter layer (index below 0) is, and what it looks like. `recordMaterial` is the one its records name, if any. */
export function describe(scene, entry, index, recordMaterial = null) {
  const id = String(entry.id ?? entry.name ?? (index < 0 ? `scatter_${-1 - index}` : `obj_${index}`));
  const raw = recordMaterial ?? scene.materials?.[entry.materialIndex] ?? entry.material ?? {};
  const material = plainMaterial(raw, entry.layer);
  return { entry, index, recordMaterial, id, name: entry.name ?? id, pickId: (entry.pickId >>> 0) || stablePickId(id), raw, material, layer: material.layer, castShadow: entry.castShadow !== false };
}

/** Whether something hides what is behind it. Water, glass and blended layers do not. */
export const isSolid = (item) => item.layer === 'opaque' || item.layer === 'cutout';
/** Whether the inside of something is drawn too. */
export const isTwoSided = (item) => item.material.doubleSided || item.layer === 'cutout' || item.layer === 'water';

/** Everything a backend needs to draw one object of a scene. */
export function readObject(scene, entry, index) {
  const matrix = Float32Array.from(entry.matrix ?? normalizeTransform(entry.transform, null, `object "${entry.id ?? index}"`).matrix);
  return { ...describe(scene, entry, index), matrix, receiveShadow: entry.receiveShadow !== false };
}

/** The same for a scatter layer: one description for each material its records name, with their instances. */
export function readScatter(scene, entry, index) {
  const list = Array.isArray(entry.records) ? entry.records : unpackCompactScatter(entry.records);
  const groups = new Map();
  for (const r of list) {
    const own = r.materialId ? scene.materials?.[r.materialId] : null;
    if (!groups.has(own)) groups.set(own, []);
    const { matrix } = normalizeTransform({ pos: r.pos, scale: r.scale ?? 1, ...(r.quat ? { quat: r.quat } : { rot: r.rot ?? [0, 0, 0] }) }, null, `scatter "${entry.id ?? index}"`);
    groups.get(own).push({ matrix, seed: (r.seed ?? 0) / 65535, bend: r.bend ?? 0.5 });
  }
  return [...groups].map(([own, instances]) => ({ ...describe(scene, entry, -1 - index, own), instances, maxDistance: entry.maxDistance ?? 0 }));
}

/** The 3x3 that turns normals with a matrix: they stay at right angles to the surface when it is squashed or mirrored. */
export function normalMatrix(m) {
  const x = [m[0], m[1], m[2]], y = [m[4], m[5], m[6]], z = [m[8], m[9], m[10]], sign = isMirrored(m) ? -1 : 1;
  return Float32Array.from([...vec3.cross(y, z), ...vec3.cross(z, x), ...vec3.cross(x, y)], (v) => v * sign);
}
export const isMirrored = (m) => vec3.dot([m[0], m[1], m[2]], vec3.cross([m[4], m[5], m[6]], [m[8], m[9], m[10]])) < 0;

/**
 * The colour image of an item, ready to copy (`rgba` or `bitmap`) or still to `load()`. Null when it has none, or none that can be shown.
 * `key` is the same for everything that uses the same image.
 */
export function openTexture(backend, scene, item) {
  const ref = item.material.baseColorTexture;
  if (ref == null) return null;
  const fail = (why) => {
    warnOnce(`The colour texture of "${item.id}" cannot be shown by the ${TITLES[backend]} backend: ${why}. The object is drawn without it.`);
    return null;
  };
  const src = resolveExternalTexSource(ref, scene);
  if (!src) return fail('it is not an image, a URL, or pixel data');
  if (src.isKtx2) return fail('KTX2 images need WebGPU');
  if (src.gpuTexture) return fail('it is a WebGPU texture');
  const { width, height, rgba, bitmap } = src;
  if (rgba && !(rgba.byteLength >= width * height * 4)) return fail(`${width} x ${height} pixels need ${width * height * 4} bytes, and it has ${rgba.byteLength}`);
  return {
    key: src._key, srgb: src.srgb !== false, width, height, fail,
    rgba: rgba && (rgba instanceof ArrayBuffer ? new Uint8Array(rgba) : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength)),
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

/** The AOV_MODES name that `mode` (a name in any case, or a number) stands for, or null with a warning. */
export function aovName(mode) {
  const names = Object.keys(AOV_MODES), name = names[mode] ?? names.find((n) => n.toLowerCase() === String(mode).trim().toLowerCase());
  if (!name) warnOnce(`Unknown AOV mode ${JSON.stringify(mode)}. Use one of ${names.join(', ')}.`);
  return name ?? null;
}

/**
 * Live editing for a fallback. An edit changes the scene itself, so it is the same on both and survives a new frame, a lost
 * context and a capture. A backend that keeps its own copy of the scene overrides `_changed` to bring that copy up to date.
 */
export class FallbackRenderer {
  constructor(backend, opts = {}) {
    this.backend = backend;
    this.opts = opts;
    this.width = this.height = this.dpr = 1;
    this.aovMode = 'beauty';
    this._frameTimeMs = 0;
    this.scene = asScene(null);
    this.environment = normalizeEnvironment(opts.environment);
    warnEnvironment(backend, opts.environment);
  }

  /**
   * `what` is 'scene', 'material', 'transform', 'mesh', 'visible', 'morph', 'added' or 'removed'. `target` is the changed entry of the
   * scene, or { material, entry } from editMaterial(), with the `patch` that was applied.
   */
  _changed(_what, _target, _patch) {}

  setScene(input) {
    this.scene = asScene(input);
    this.environment = normalizeEnvironment(this.scene.environment ?? this.opts.environment);
    warnScene(this.backend, this.scene);
    this._changed('scene');
  }

  setEnvironment(patch) {
    warnEnvironment(this.backend, patch);
    this.environment = normalizeEnvironment(patch, this.environment);
  }

  _find(ref, where) {
    const entry = findObject(this.scene, ref);
    if (!entry) {
      const near = typeof ref === 'string' ? closestName(ref, (this.scene.objects ?? []).map((o) => o.id).filter(Boolean)) : null;
      warnOnce(`${where}: there is no object ${JSON.stringify(ref)}.${near ? ` Did you mean "${near}"?` : ''}`);
    }
    return entry;
  }

  _edit(ref, patch, where) {
    const hit = editMaterial(this.scene, ref, patch, where);
    if (!hit) return false;
    warnMaterial(this.backend, patch);
    this._changed('material', hit, patch);
    return true;
  }

  updateMaterial(ref, patch) { return this._edit(ref, patch, 'updateMaterial'); }

  setUniform(ref, nameOrMap, value) {
    return this._edit(ref, { uniforms: typeof nameOrMap === 'string' ? { [nameOrMap]: value } : nameOrMap }, 'setUniform');
  }

  /** updateTexture(ref, image) sets the base colour; updateTexture(ref, 'normal' or 'normalTexture', image) names the slot. */
  updateTexture(ref, slot, image) {
    if (image === undefined) return this._edit(ref, { baseColorTexture: slot }, 'updateTexture');
    const key = MATERIAL_KEYS.has(slot) && /texture$/i.test(slot) ? slot : `${slot}Texture`;
    return this._edit(ref, { [key]: image }, 'updateTexture');
  }

  setTexture(ref, slot, image) { return this.updateTexture(ref, slot, image); }

  updateTransform(ref, transform) {
    const entry = transform ? this._find(ref, 'updateTransform') : null;
    if (!entry) return false;
    const input = transform.length >= 16 ? { matrix: transform } : transform;
    const { matrix, ...parts } = normalizeTransform(input, entry.transform, `updateTransform(${JSON.stringify(entry.id)})`);
    entry.transform = parts;
    entry.matrix = matrix;
    this._changed('transform', entry);
    return true;
  }

  updateObjectTransform(ref, transform) { return this.updateTransform(ref, transform); }

  setVisible(ref, visible) {
    const entry = this._find(ref, 'setVisible');
    if (!entry) return false;
    entry.visible = Boolean(visible);
    this._changed('visible', entry);
    return true;
  }

  updateMesh(ref, mesh) {
    const entry = mesh?.positions ? this._find(ref, 'updateMesh') : null;
    if (!entry) return false;
    entry.mesh = mesh;
    this._changed('mesh', entry);
    return true;
  }

  setMesh(ref, mesh) { return this.updateMesh(ref, mesh); }

  /** Add an entry of the same shape as `scene.objects` holds. Returns its position in that list, or -1. */
  addObject(entry) {
    if (!entry?.mesh) return -1;
    const objects = (this.scene.objects ??= []);
    if (!objects.includes(entry)) objects.push(entry);
    warnScene(this.backend, { objects: [entry] });
    this._changed('added', entry);
    return objects.indexOf(entry);
  }

  removeObject(ref) {
    const entry = this._find(ref, 'removeObject');
    if (!entry) return false;
    this.scene.objects.splice(this.scene.objects.indexOf(entry), 1);
    this._changed('removed', entry);
    return true;
  }

  updateMorphWeights(ref, weights) {
    warnDropped(this.backend, { morphWeights: weights });
    const entry = weights ? this._find(ref, 'updateMorphWeights') : null;
    if (!entry || !supports(this.backend, 'morphWeights')) return false;
    entry.morphWeights = Float32Array.from(weights);
    this._changed('morph', entry);
    return true;
  }

  updateSkinMatrices(_skin, _matrices) { warnDropped(this.backend, { skinning: true }); return false; }
  setLights(lights) { warnDropped(this.backend, { lights }); }
  updateLights(lights) { warnDropped(this.backend, { lights: typeof lights === 'number' || lights }); }
  setHDRI(source) { warnDropped(this.backend, { hdri: source }); return Promise.resolve(null); }
  setTAA(on) { warnDropped(this.backend, { taa: on }); return Promise.resolve(); }
  setSSR(on) { warnDropped(this.backend, { ssrStrength: on }); return Promise.resolve(); }
  /** One of AOV_MODES, by name in any case or by number. */
  setAOVMode(mode) { this.aovMode = aovName(mode) ?? this.aovMode; }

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
      backend: this.backend, instancing: true, computePasses: false, liveFieldMaterials: true, shadows: can('shadows'), skinning: can('skinning'),
      clusteredLighting: can('lights'), maxLights: 0, hdri: can('hdri'), bloom: can('bloomStrength'), vignette: can('vignette'),
      ssao: can('ssaoStrength'), ssgi: can('ssgiStrength'), ssr: can('ssrStrength'), taa: can('taa'),
      pbrTextureSlots: ['baseColorTexture', ...Object.keys(BACKEND_SUPPORT).filter((name) => name.endsWith('Texture') && can(name))], aovModes: Object.keys(AOV_MODES),
    };
  }

  getTelemetry() {
    return {
      backend: this.backend, width: this.width, height: this.height, dpr: this.dpr, frameTimeMs: this._frameTimeMs,
      fps: this._frameTimeMs > 0 ? Math.min(120, 1000 / this._frameTimeMs) : 0, aovMode: this.aovMode, capabilities: this.capabilities(),
    };
  }

  /** What pickAt() answers. `item` is undefined where nothing was drawn. */
  _hit(x, y, item, details = null) {
    if (!item) return { hit: false, pickId: 0, id: null, objectId: null, name: null, layer: null, objectIndex: -1, x, y };
    const { pickId, id, name, layer, index } = item;
    return { hit: true, pickId, id, objectId: id, name, layer, objectIndex: index, x, y, ...details };
  }

  whenTexturesReady() { return Promise.resolve(); }
  whenHdriReady() { return Promise.resolve(null); }

  // Parts of the WebGPU renderer's interface that have nothing to do here.
  resetTAA() {}
  expandShadowBounds() {}
  requestDepthResolve() {}
  getResolvedDepthView() { return null; }
  getPrevViewProj() { return null; }
  hasValidPrevDepth() { return false; }
}
