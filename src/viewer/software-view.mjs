// The viewer's last fallback: renderSoftware() shown in a 2D canvas, with the same editing calls as the GPU renderers.
// There is nothing to keep in step here: every call edits the scene itself, and the next frame draws it again from scratch.
import {
  findMaterial, findObject, mat4, MATERIAL_KEYS, materialLayer, normalizeEnvironment, normalizeTransform, REMOVED_MATERIAL_KEYS,
  resolveUniquePickId, vec3, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import { extractFieldUniforms } from '../gpu/pbr-baker.mjs';
import { uniformProblem } from '../gpu/field-uniforms.mjs';
import { FrameTimes } from '../gpu/frame-times.mjs';
import { hint } from '../gpu/scene-records.mjs';
import { AOV_HOTKEY_MODES } from './camera.mjs';
import { renderSoftware } from './software.mjs';

const NOT_DRAWN = ['normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture', 'transmissionTexture'];

const warn = (text) => { warnOnce(text); return false; };
const cannot = (what) => warn(`The software renderer does not draw ${what}; that needs WebGPU.`);
const isMaterial = (m) => Boolean(m) && typeof m === 'object';

export class SoftwareView {
  constructor(opts = {}) {
    this.opts = opts; this.canvas = this.ctx = null;
    this.width = this.renderWidth = 320; this.height = this.renderHeight = 240;
    this.aovMode = 'beauty'; this.environment = normalizeEnvironment(opts.environment);
    this.scene = { objects: [], materials: [] };
    this._result = this._pixels = this._small = null;
    this._times = new FrameTimes(); this._frame = { drawCalls: 0, triangles: 0, frameTimeMs: 0 }; this._disposed = false;
  }

  async init(canvas) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d');
    if (!this.ctx) throw new Error('2D canvas unavailable');
    this.resize(canvas.width || 320, canvas.height || 240);
  }

  capabilities() {
    return {
      backend: 'software', instancing: true, shadows: false, computePasses: false,
      skinning: false, liveFieldMaterials: true, clusteredLighting: false, maxLights: 0,
      hdri: false, bloom: false, vignette: false, ssao: false, ssgi: false, ssr: false, taa: false,
      externalTextures: 'baseColorRgbaOnly', pbrTextureSlots: ['baseColorTexture'],
      aovModes: [...AOV_HOTKEY_MODES],
    };
  }

  resize(w, h) {
    this.width = Math.max(1, Math.round(w)); this.height = Math.max(1, Math.round(h));
    if (this.canvas.width !== this.width) this.canvas.width = this.width;
    if (this.canvas.height !== this.height) this.canvas.height = this.height;
    const s = Math.min(1, (this.opts.softwareMaxDim ?? 480) / Math.max(this.width, this.height));
    this.renderWidth = Math.max(1, Math.round(this.width * s)); this.renderHeight = Math.max(1, Math.round(this.height * s));
    this._pixels = null;
  }

  // --- the scene ---

  setScene(scene) {
    this.scene = scene; scene.objects ??= []; scene.materials ??= [];
    this.environment = normalizeEnvironment(scene.environment ?? this.opts.environment);
    if (this.environment.hdri) cannot('HDR environments');
    this.setLights(scene.lights);
    if (scene.skins?.length) cannot('skinned meshes in motion');
    for (const m of this._materials()) this._check(m);
  }

  /** Every material of the scene: its own list, and those that objects brought along. */
  _materials() { return [...new Set([...this.scene.materials, ...this.scene.objects.map((o) => o.material)])].filter(isMaterial); }
  _check(m) { for (const k of NOT_DRAWN) if (m[k]) cannot(`${k}s`); }

  _object(ref, call) {
    const o = findObject(this.scene, ref);
    if (!o) warn(`Unknown object "${ref}" in ${call}.${typeof ref === 'number' ? ' A number is a pick id, not a position in the list.' : hint(ref, this.scene.objects.map((x) => x.id))}`);
    return o;
  }
  _materialOf(o) { return isMaterial(o.material) ? o.material : findMaterial({ materials: this._materials() }, o.materialIndex ?? o.material) ?? {}; }

  addObject(given) {
    const { objects } = this.scene;
    if (!given?.mesh?.positions?.length) return warn(`add("${given?.id ?? ''}") needs a mesh with positions.`);
    let id = given.id != null ? String(given.id) : `obj_${objects.length}`;
    for (let n = 2; given.id == null && objects.some((o) => o.id === id); n++) id = `obj_${objects.length}#${n}`;
    if (objects.some((o) => o.id === id)) return warn(`add("${id}"): the scene already has an object with this id. Remove it first, or use another id.`);
    const ref = given.material;
    if (typeof ref === 'string' && !findMaterial({ materials: this._materials() }, ref)) return warn(`add("${id}"): unknown material "${ref}".${hint(ref, this._materials().flatMap((m) => [m.id, m.name]).filter(Boolean))}`);
    if (isMaterial(ref)) this._check(ref);
    const { transform, matrix, pos, rot, quat, scale, ...rest } = given;
    let at;
    try { at = normalizeTransform({ ...(transform ?? { pos, rot, quat, scale }), matrix: matrix ?? transform?.matrix }, null, `object "${id}"`); } catch (e) { return warn(`${e.message} The object was not added.`); }
    const { matrix: m, ...parts } = at;
    objects.push({ ...rest, id, pickId: resolveUniquePickId(id, new Set(objects.map((o) => o.pickId)), given.pickId ?? null), transform: parts, matrix: m });
    return true;
  }
  removeObject(ref) {
    const o = this._object(ref, 'removeObject');
    if (o) this.scene.objects.splice(this.scene.objects.indexOf(o), 1);
    return Boolean(o);
  }
  updateTransform(ref, t) {
    const o = this._object(ref, 'updateTransform');
    if (!o) return false;
    try {
      const { id, ...change } = t?.length === 16 ? { matrix: t } : t ?? {};
      const { matrix, ...parts } = normalizeTransform(change, o.transform ?? (o.matrix ? normalizeTransform({ matrix: o.matrix }) : o), `transform of "${o.id}"`);
      o.transform = parts; o.matrix = matrix;
      return true;
    } catch (e) { return warn(`${e.message} The object was not moved.`); }
  }
  updateTransforms(list) { return list.reduce((n, t) => n + Number(this.updateTransform(t.id, t)), 0); }
  setVisible(ref, visible) {
    const o = this._object(ref, 'setVisible');
    if (o) o.visible = Boolean(visible);
    return Boolean(o);
  }
  setMesh(ref, mesh) {
    const o = this._object(ref, 'setMesh');
    if (!o) return false;
    if (!mesh?.positions?.length) return warn(`setMesh("${ref}") needs a mesh with positions.`);
    o.mesh = mesh;
    return true;
  }

  /** An object's id changes the material of that object alone; a material's id, name or index changes it for everyone. */
  updateMaterial(ref, patch, call = 'updateMaterial') {
    const { objects, materials } = this.scene, all = this._materials(), o = typeof ref === 'string' ? objects.find((x) => x.id === ref) : undefined;
    const old = o ? this._materialOf(o) : typeof ref === 'number' ? materials[ref] : findMaterial({ materials: all }, ref);
    if (!old) return warn(`Unknown material or object "${ref}" in ${call}.${hint(ref, [...all.flatMap((m) => [m.id, m.name]), ...objects.map((x) => x.id)].filter(Boolean))}`);
    warnUnknownKeys(patch, MATERIAL_KEYS, `updateMaterial("${ref}")`, REMOVED_MATERIAL_KEYS);
    const bad = patch.uniforms && uniformProblem(extractFieldUniforms(patch.fieldGraph ?? old.fieldGraph), patch.uniforms);
    if (bad) return warn(`${call}, material "${old.name ?? old.id ?? ref}": ${bad} Nothing was changed.`);
    this._check(patch);
    const next = { ...old, ...patch, ...(patch.uniforms ? { uniforms: { ...old.uniforms, ...patch.uniforms } } : {}), ...(old.id != null ? { id: o ? `${old.id}:${o.id}` : old.id } : {}) };
    const before = materialLayer(old), after = materialLayer(next);
    for (const x of o ? [o] : objects.filter((x) => this._materialOf(x) === old)) {
      // An object drawn in its material's own layer follows the material when that changes.
      if (x.layer === before) x.layer = after;
      if (o || x.material === old) x.material = next;
      if (o) delete x.materialIndex;
    }
    if (!o && materials.includes(old)) materials[materials.indexOf(old)] = next;
    return true;
  }
  setUniform(ref, name, value) { return this.updateMaterial(ref, { uniforms: typeof name === 'object' && name ? name : { [name]: value } }, 'setUniform'); }
  setTexture(ref, slot, source) {
    if (source === undefined) { source = slot; slot = 'baseColorTexture'; }
    return slot === 'baseColorTexture' ? this.updateMaterial(ref, { [slot]: source }, 'setTexture') : cannot(`${slot}s`);
  }

  // --- settings ---

  setEnvironment(env) {
    this.environment = normalizeEnvironment(env, this.environment);
    if (this.environment.hdri) cannot('HDR environments');
  }
  setAOVMode(mode) { this.aovMode = mode; }
  setLights(lights) { if (lights?.length) cannot('lights other than the sun'); }
  updateLights() { return cannot('lights other than the sun'); }
  updateSkinMatrices() { return cannot('skinned meshes in motion'); }
  updateMorphWeights() { return cannot('morph targets'); }
  setHDRI(source) { if (source) cannot('HDR environments'); return Promise.resolve(null); }
  setTAA(on) { if (on) cannot('temporal anti-aliasing'); return Promise.resolve(); }
  setSSR(on) { if (on) cannot('screen-space reflections'); return Promise.resolve(); }

  // --- drawing ---

  render(camera, time = 0) {
    if (this._disposed) return false;
    const w = this.renderWidth, h = this.renderHeight, start = performance.now();
    const res = this._result = renderSoftware(this.scene, camera, { width: w, height: h, aov: this.aovMode, environment: this.environment, time });
    const whole = w === this.width && h === this.height;
    if (!whole && !this._small) { this._small = document.createElement('canvas'); }
    const ctx = whole ? this.ctx : this._small.getContext('2d');
    if (!whole && (this._small.width !== w || this._small.height !== h)) { this._small.width = w; this._small.height = h; }
    this._pixels ??= ctx.createImageData(w, h);
    this._pixels.data.set(res.rgba); ctx.putImageData(this._pixels, 0, 0);
    if (!whole) { this.ctx.imageSmoothingEnabled = true; this.ctx.drawImage(this._small, 0, 0, this.width, this.height); }
    this._times.add(start);
    this._frame = { drawCalls: 1, triangles: res.stats.trianglesRasterized, frameTimeMs: res.stats.renderTimeMs };
    return true;
  }

  async pickAt(x, y) {
    const px = Math.floor(x || 0), py = Math.floor(y || 0), r = this._result;
    const miss = { hit: false, pickId: 0, id: null, objectId: null, name: null, layer: null, objectIndex: -1, x: px, y: py };
    if (!r) return { ...miss, reason: 'no frame was drawn yet' };
    const at = (v, size, n) => Math.max(0, Math.min(n - 1, Math.floor((v / size) * n)));
    const sx = at(x, this.width, r.width), sy = at(y, this.height, r.height), i = sy * r.width + sx, pickId = r.pickIds[i];
    if (!pickId) return miss;
    const found = r.idMap.get(pickId), depth = r.depth[i], { eye, forward, viewProjGL } = r.camera;
    const nx = ((sx + 0.5) / r.width) * 2 - 1, ny = 1 - ((sy + 0.5) / r.height) * 2, inv = mat4.invert(viewProjGL);
    const far = vec3.scale(mat4.transformPoint(inv, [nx, ny, 1]), 1 / (inv[3] * nx + inv[7] * ny + inv[11] + inv[15]));
    const dir = vec3.normalize(vec3.sub(far, eye));
    return {
      hit: true, pickId, id: found.id, objectId: found.id, name: found.name, layer: found.layer, objectIndex: Math.max(-1, found.objectIndex), ...(found.isScatter ? { isScatter: true, instanceIndex: null } : {}),
      depth, normal: [r.normals[i * 3], r.normals[i * 3 + 1], r.normals[i * 3 + 2]], worldPos: vec3.add(eye, vec3.scale(dir, depth / Math.max(0.05, vec3.dot(dir, forward)))), x: px, y: py,
    };
  }

  getTelemetry() { return { backend: 'software', width: this.width, height: this.height, renderWidth: this.renderWidth, renderHeight: this.renderHeight, aovMode: this.aovMode, instances: this.scene.objects.length, ...this._frame, ...this._times.stats() }; }

  dispose() { this._disposed = true; this._result = this._pixels = this._small = this.ctx = null; this.scene = { objects: [], materials: [] }; }
}
