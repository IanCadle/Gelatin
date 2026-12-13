// @gelatin/engine/viewer — Unified Viewer (`mountViewer`), Software 2D Canvas Adapter,
// AI-native inspection/projection/deterministic clock APIs, and `<gelatin-viewer>` Custom Element
// with lazy WebGPU -> WebGL 2 -> Software fallback.
import { mat4, vec3, computeBounds, transformBounds, warnUnknownKeys } from '../core/index.mjs';
import { OrbitCameraController, AOV_HOTKEY_MODES, extractFrustumPlanes, resolveBounds } from './camera.mjs';
import {
  ENVIRONMENT_PRESETS,
  normalizeEnvironment,
  normalizeMaterial,
  KNOWN_ENV_KEYS,
  KNOWN_MATERIAL_KEYS,
  resolveProceduralFallback,
} from './software.mjs';

export { OrbitCameraController, AOV_HOTKEY_MODES, extractFrustumPlanes, resolveBounds };
export { renderSoftware, analyzeCoverage, encodePNG, ENVIRONMENT_PRESETS, normalizeEnvironment, normalizeMaterial } from './software.mjs';
export { WebGl2FallbackRenderer, WEBGL2_AOV_MODES } from './webgl2.mjs';

const PROFILES = {
  mobile: { maxDpr: 1.5, shadowSize: 0, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320 },
  low: { maxDpr: 1, shadowSize: 512, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320 },
  medium: { maxDpr: 1.5, shadowSize: 1024, softwareMaxDim: 480 },
  high: { maxDpr: 2, shadowSize: 1536, softwareMaxDim: 640 },
  cinema: { maxDpr: 2, shadowSize: 2048, softwareMaxDim: 640 },
};

const KNOWN_BACKENDS = new Set(['auto', 'webgpu', 'webgl2', 'software']);
const KNOWN_MOUNT_OPTS = new Set([
  'preferredBackend', 'strictBackend', 'quality', 'maxDpr', 'shadowSize', 'softwareMaxDim',
  'environment', 'aov', 'antialias', 'msaa', 'ssao', 'ssgi', 'ssr', 'taa', 'shadows',
  'pbrTexSize', 'pbrLayers', 'preserveDrawingBuffer', 'interactive', 'ignoreAddressBarResize',
  'resizeDebounceMs', 'prewarmPipelines', 'gpu', 'powerPreference', 'extraFieldMaterials',
  'camera', 'autoFrame', 'continuous', 'pauseWhenHidden', 'reducedMotion', 'ariaLabel',
  'debug', 'onPick', 'onAovChange', 'onBackendSelected', 'onTick', 'onDeviceLost',
  'onDeviceRestored', 'alphaMode', 'picking',
]);

function normalizeAovMode(mode) {
  if (typeof mode === 'number' && Number.isFinite(mode)) {
    const idx = Math.max(0, Math.min(AOV_HOTKEY_MODES.length - 1, mode | 0));
    return AOV_HOTKEY_MODES[idx];
  }
  if (typeof mode === 'string') {
    const lo = mode.trim().toLowerCase();
    return AOV_HOTKEY_MODES.find((x) => x.toLowerCase() === lo) ?? null;
  }
  return null;
}

function normalizeSceneInput(raw) {
  if (raw == null) return { objects: [], materials: [], lights: [] };
  if (Array.isArray(raw)) return { objects: raw, materials: [] };
  if (raw.positions && !raw.objects && !raw.nodes && !raw.vertices) {
    const mesh = raw.indices
      ? raw
      : { ...raw, indices: Uint32Array.from({ length: Math.floor(raw.positions.length / 3) }, (_, i) => i) };
    return { objects: [{ id: raw.id ?? 'mesh_0', mesh, materialIndex: 0 }], materials: [{}] };
  }
  return raw;
}

function syncMaterialAliases(target, patch) {
  Object.assign(target, patch);
  if (patch.baseColor !== undefined || patch.color !== undefined || patch.albedo !== undefined) {
    const c = patch.baseColor ?? patch.color ?? patch.albedo;
    target.baseColor = target.color = target.albedo = c;
  }
  if (patch.metallic !== undefined || patch.metalness !== undefined) {
    target.metallic = target.metalness = patch.metallic ?? patch.metalness;
  }
  if (patch.opacity !== undefined || patch.alpha !== undefined) {
    target.opacity = target.alpha = patch.opacity ?? patch.alpha;
  }
  if (patch.alphaCutoff !== undefined || patch.alphaCutout !== undefined) {
    target.alphaCutoff = target.alphaCutout = patch.alphaCutoff ?? patch.alphaCutout;
  }
  if (patch.albedoTexture !== undefined && patch.baseColorTexture === undefined) {
    target.baseColorTexture = patch.albedoTexture;
  }
}

class SoftwareCanvasRenderer {
  constructor(canvas = null, opts = {}, swMod = null) {
    this.canvas = canvas; this.opts = opts; this.backend = 'software'; this.ctx = null; this._sw = swMod;
    this.width = this.renderWidth = 320; this.height = this.renderHeight = 240; this.dpr = 1;
    this.aovMode = 'beauty';
    this.environmentOverride = opts.environment ? normalizeEnvironment(opts.environment) : null;
    this._sc = this._res = this._img = this._off = this._oCtx = this._cam = null;
    this._dead = false;
    this._mxD = opts.softwareMaxDim ?? 480;
    this._warnedFeat = new Set();
    this._tel = { backend: 'software', width: 320, height: 240, dpr: 1, drawCalls: 0, triangles: 0, instances: 0, frameTimeMs: 0, fps: 0, aovMode: 'beauty' };
  }

  _warnOnce(key, msg) {
    if (this._warnedFeat.has(key)) return;
    this._warnedFeat.add(key);
    console?.warn?.(`[Gelatin4 Software] ${msg}`);
  }

  _checkMatWarnings(m) {
    if (!m || typeof m !== 'object') return;
    if (m.normalTexture) this._warnOnce('normalTexture', 'normalTexture is not supported on software fallback (use WebGPU).');
    if (m.metallicRoughnessTexture || m.ormTexture) this._warnOnce('mrTexture', 'metallicRoughnessTexture/ormTexture is not supported on software fallback (use WebGPU).');
    if (m.occlusionTexture) this._warnOnce('occTexture', 'occlusionTexture is not supported on software fallback (use WebGPU).');
    if (m.emissiveTexture) this._warnOnce('emTexture', 'emissiveTexture is not supported on software fallback (use WebGPU).');
    const texRef = m.texture ?? m.textureLayer ?? m.pbrLayer;
    if (texRef && texRef !== 'none' && texRef !== 'solid') {
      this._warnOnce('procTex', `Procedural PBR texture "${texRef}" is approximated by its average albedo/roughness on software fallback (full procedural textures require WebGPU).`);
    }
  }

  async init(canvas = null, opts = {}) {
    if (canvas) this.canvas = canvas;
    this.opts = { ...this.opts, ...opts };
    if (!this._sw) this._sw = await import('./software.mjs');
    if (this.opts.softwareMaxDim) this._mxD = this.opts.softwareMaxDim;
    if (this.canvas?.getContext) {
      this.ctx = this.canvas.getContext('2d');
      if (!this.ctx) throw new Error('2D Canvas unavailable');
      this.width = Math.max(1, this.canvas.width || 320); this.height = Math.max(1, this.canvas.height || 240);
      this._updDim();
    }
    return this;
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

  _updDim() {
    const s = Math.min(1, this._mxD / Math.max(this.width, this.height, 1));
    this.renderWidth = Math.max(1, Math.round(this.width * s)); this.renderHeight = Math.max(1, Math.round(this.height * s));
    this._img = null;
  }

  setScene(sc) {
    this._sc = sc;
    if (sc && typeof sc === 'object' && !Array.isArray(sc)) {
      if (sc.environment || sc.env) {
        this.environmentOverride = normalizeEnvironment(sc.environment ?? sc.env);
        if (sc.environment?.hdri) this._warnOnce('hdri', 'HDRI IBL is not supported on software fallback (use WebGPU).');
      }
      if (Array.isArray(sc.lights) && sc.lights.length) this._warnOnce('lights', 'Dynamic lights are not supported on software fallback (only sun light is shaded; use WebGPU).');
      if (Array.isArray(sc.skins) && sc.skins.length) this._warnOnce('skinning', 'Skeletal skinning is not supported on software fallback (use WebGPU or WebGL 2).');
      const mats = Array.isArray(sc.materials) ? sc.materials : (sc.materials && typeof sc.materials === 'object' ? Object.values(sc.materials) : []);
      for (const m of mats) this._checkMatWarnings(m);
      for (const o of (sc.objects ?? sc.nodes ?? [])) if (o?.material && typeof o.material === 'object') this._checkMatWarnings(o.material);
    }
  }

  whenTexturesReady() { return Promise.resolve(); }
  whenHdriReady() { return Promise.resolve(null); }
  setHDRI(src) {
    if (src) this._warnOnce('hdri', 'HDRI IBL is not supported on software fallback (use WebGPU).');
    return Promise.resolve(null);
  }
  setTAA(en) { if (en) this._warnOnce('taa', 'TAA is not supported on software fallback.'); return Promise.resolve(); }
  setSSR(en) { if (en) this._warnOnce('ssr', 'SSR is not supported on software fallback.'); return Promise.resolve(); }
  resetTAA() {}
  expandShadowBounds() {}
  requestDepthResolve() {}
  getResolvedDepthView() { return null; }
  getPrevViewProj() { return null; }
  hasValidPrevDepth() { return false; }

  setLights(lights = []) {
    if (Array.isArray(lights) && lights.length) this._warnOnce('lights', 'Dynamic lights are not supported on software fallback (use WebGPU).');
  }
  updateLights(a) {
    if ((Array.isArray(a) && a.length) || typeof a === 'number') this._warnOnce('lights', 'Dynamic lights are not supported on software fallback (use WebGPU).');
  }
  updateSkinMatrices() {
    this._warnOnce('skinning', 'Skeletal skinning is not supported on software fallback (use WebGPU or WebGL 2).');
    return false;
  }
  updateMorphWeights() {
    this._warnOnce('morphs', 'Morph targets are not supported on software fallback (use WebGPU or WebGL 2).');
    return false;
  }

  _findMatchingMaterials(idOrIdx) {
    const matches = [];
    if (!this._sc) return matches;
    const sm = Array.isArray(this._sc) ? null : this._sc.materials;
    const objs = Array.isArray(this._sc) ? this._sc : (this._sc.objects ?? this._sc.nodes ?? []);
    if (Array.isArray(sm)) {
      if (typeof idOrIdx === 'number' && sm[idOrIdx]) matches.push({ kind: 'mat', mat: sm[idOrIdx] });
      else if (typeof idOrIdx === 'string') {
        for (const m of sm) if (m && (m.id === idOrIdx || m.name === idOrIdx)) matches.push({ kind: 'mat', mat: m });
      }
    } else if (sm && typeof sm === 'object') {
      if (typeof idOrIdx === 'string' && sm[idOrIdx]) matches.push({ kind: 'mat', mat: sm[idOrIdx] });
      else {
        for (const m of Object.values(sm)) if (m && (m.id === idOrIdx || m.name === idOrIdx)) matches.push({ kind: 'mat', mat: m });
      }
    }
    for (let i = 0; i < objs.length; i++) {
      const o = objs[i];
      if (!o) continue;
      const inlineMat = o.material && typeof o.material === 'object' ? o.material : null;
      const hitObj = o.id === idOrIdx || o.name === idOrIdx || o.materialId === idOrIdx || o.materialIndex === idOrIdx || i === idOrIdx
        || (inlineMat && (inlineMat.id === idOrIdx || inlineMat.name === idOrIdx));
      if (hitObj) {
        if (inlineMat) matches.push({ kind: 'obj', obj: o, mat: inlineMat });
        else if (Array.isArray(sm) && typeof o.materialIndex === 'number' && sm[o.materialIndex]) {
          if (!matches.some((x) => x.mat === sm[o.materialIndex])) matches.push({ kind: 'objMat', obj: o, mat: sm[o.materialIndex] });
        } else {
          o.material = {};
          matches.push({ kind: 'obj', obj: o, mat: o.material });
        }
      }
    }
    return matches;
  }

  updateMaterial(idOrIdx, patch) {
    if (!this._sc || !patch || typeof patch !== 'object') return false;
    warnUnknownKeys(patch, KNOWN_MATERIAL_KEYS, 'updateMaterial');
    this._checkMatWarnings(patch);
    const matches = this._findMatchingMaterials(idOrIdx);
    if (!matches.length) {
      console?.warn?.(`[Gelatin4 Software] Unknown material/object "${idOrIdx}" in updateMaterial.`);
      return false;
    }
    const seen = new Set();
    for (const m of matches) {
      if (!seen.has(m.mat)) {
        seen.add(m.mat);
        syncMaterialAliases(m.mat, patch);
      }
      if (m.obj && patch.layer) m.obj.layer = patch.layer;
      if (m.obj && patch.kind === 'glass') m.obj.layer = 'glass';
    }
    return true;
  }

  setUniform(matIdOrIdx, nameOrMap, value) {
    if (!this._sc) return false;
    const patch = (typeof nameOrMap === 'object' && nameOrMap !== null) ? nameOrMap : { [String(nameOrMap)]: value };
    const matches = this._findMatchingMaterials(matIdOrIdx);
    if (!matches.length) {
      console?.warn?.(`[Gelatin4 Software] Unknown material/object "${matIdOrIdx}" in setUniform.`);
      return false;
    }
    const seen = new Set();
    for (const m of matches) {
      if (seen.has(m.mat)) continue;
      seen.add(m.mat);
      m.mat.uniforms = { ...(m.mat.uniforms || {}), ...patch };
    }
    return true;
  }

  _findObj(idOrIdx) {
    if (!this._sc) return null;
    const objs = Array.isArray(this._sc) ? this._sc : (this._sc.objects ?? this._sc.nodes ?? []);
    if (typeof idOrIdx === 'number') return objs[idOrIdx] ?? null;
    return objs.find((x) => x && (x.id === idOrIdx || x.name === idOrIdx)) ?? null;
  }

  updateTransform(idOrIdx, tm) {
    const o = this._findObj(idOrIdx);
    if (!o || !tm) {
      if (!o) console?.warn?.(`[Gelatin4 Software] Unknown object "${idOrIdx}" in updateTransform.`);
      return false;
    }
    if (ArrayBuffer.isView(tm) || Array.isArray(tm)) {
      if (tm.length < 16) return false;
      o.matrix = new Float32Array(tm);
    } else {
      const prev = o.transform ?? {};
      const pos = tm.pos ?? prev.pos ?? [0, 0, 0];
      const scale = tm.scale !== undefined ? tm.scale : (prev.scale ?? [1, 1, 1]);
      let rot = prev.rot ?? [0, 0, 0], quat = prev.quat ?? null;
      if (tm.quat !== undefined) { quat = tm.quat; if (tm.rot !== undefined) rot = tm.rot; }
      else if (tm.rot !== undefined) { rot = tm.rot; quat = null; }
      o.transform = { pos: [...pos], rot: [...rot], scale: typeof scale === 'number' ? [scale, scale, scale] : [...scale], quat: quat ? [...quat] : null };
      o.matrix = mat4.fromTRS(o.transform.pos, o.transform.rot, o.transform.scale, o.transform.quat);
    }
    return true;
  }

  setVisible(idOrIdx, visible) {
    const o = this._findObj(idOrIdx);
    if (!o) { console?.warn?.(`[Gelatin4 Software] Unknown object "${idOrIdx}" in setVisible.`); return false; }
    o.visible = Boolean(visible);
    return true;
  }

  addObject(obj) {
    if (!obj?.mesh) return -1;
    if (!this._sc) this._sc = { objects: [], materials: [], lights: [] };
    const objs = Array.isArray(this._sc) ? this._sc : (this._sc.objects ?? (this._sc.objects = []));
    const idx = objs.length;
    if (!objs.includes(obj)) objs.push(obj);
    return idx;
  }

  removeObject(idOrIdx) {
    if (!this._sc) return false;
    const objs = Array.isArray(this._sc) ? this._sc : (this._sc.objects ?? this._sc.nodes ?? []);
    const idx = typeof idOrIdx === 'number' ? idOrIdx : objs.findIndex((x) => x && (x.id === idOrIdx || x.name === idOrIdx));
    if (idx < 0 || idx >= objs.length) {
      console?.warn?.(`[Gelatin4 Software] Unknown object "${idOrIdx}" in removeObject.`);
      return false;
    }
    objs.splice(idx, 1);
    return true;
  }

  updateMesh(idOrIdx, mesh) {
    if (!mesh?.positions) return false;
    const o = this._findObj(idOrIdx);
    if (!o) { console?.warn?.(`[Gelatin4 Software] Unknown object "${idOrIdx}" in updateMesh.`); return false; }
    o.mesh = mesh;
    return true;
  }
  setMesh(idOrIdx, mesh) { return this.updateMesh(idOrIdx, mesh); }

  updateTexture(matIdOrIdx, slotOrSrc, maybeSrc) {
    const SLOT_MAP = {
      baseColor: 'baseColorTexture', baseColorTexture: 'baseColorTexture',
      albedo: 'baseColorTexture', albedoTexture: 'baseColorTexture',
      normal: 'normalTexture', normalTexture: 'normalTexture',
      mr: 'metallicRoughnessTexture', orm: 'metallicRoughnessTexture',
      metallicRoughness: 'metallicRoughnessTexture', metallicRoughnessTexture: 'metallicRoughnessTexture', ormTexture: 'metallicRoughnessTexture',
      occ: 'occlusionTexture', occlusion: 'occlusionTexture', occlusionTexture: 'occlusionTexture',
      emissive: 'emissiveTexture', emissiveTexture: 'emissiveTexture',
      trans: 'transmissionTexture', transmission: 'transmissionTexture', transmissionTexture: 'transmissionTexture',
    };
    let slot = 'baseColorTexture', rawSrc = slotOrSrc;
    if (typeof slotOrSrc === 'string' && (maybeSrc !== undefined || Object.hasOwn(SLOT_MAP, slotOrSrc))) {
      slot = SLOT_MAP[slotOrSrc] ?? slotOrSrc;
      rawSrc = maybeSrc;
    }
    if (slot !== 'baseColorTexture') {
      this._warnOnce(slot, `${slot} is not supported on software fallback (use WebGPU).`);
      return false;
    }
    return this.updateMaterial(matIdOrIdx, { baseColorTexture: rawSrc });
  }
  setTexture(matIdOrIdx, slotOrSrc, maybeSrc) { return this.updateTexture(matIdOrIdx, slotOrSrc, maybeSrc); }

  setEnvironment(p) {
    if (p && typeof p === 'object') {
      if (p.hdri) this._warnOnce('hdri', 'HDRI IBL is not supported on software fallback (use WebGPU).');
      if (Array.isArray(p.lights) && p.lights.length) this._warnOnce('lights', 'Dynamic lights are not supported on software fallback (use WebGPU).');
      if (typeof p.bloomStrength === 'number' && p.bloomStrength > 0.001) this._warnOnce('bloom', 'Bloom is not supported on software fallback (use WebGPU).');
      if (typeof p.vignette === 'number' && p.vignette > 0.001) this._warnOnce('vignette', 'Vignette is not supported on software fallback (use WebGPU).');
    }
    const base = this.environmentOverride ?? (this._sc?.environment || this._sc?.env ? normalizeEnvironment(this._sc.environment ?? this._sc.env) : null);
    this.environmentOverride = normalizeEnvironment(p, base);
  }

  setAOVMode(m) {
    const resolved = normalizeAovMode(m);
    if (!resolved) {
      console?.warn?.(`[Gelatin4 Software] Unknown AOV mode "${m}" (valid: ${AOV_HOTKEY_MODES.join(', ')}).`);
      return;
    }
    this.aovMode = resolved;
    this._tel.aovMode = this.aovMode;
  }

  resize(w, h, dpr = 1) {
    this.width = Math.max(1, Math.round(w)); this.height = Math.max(1, Math.round(h)); this.dpr = dpr;
    if (this.canvas) { if (this.canvas.width !== this.width) this.canvas.width = this.width; if (this.canvas.height !== this.height) this.canvas.height = this.height; }
    this._updDim();
    this._tel.width = this.width; this._tel.height = this.height; this._tel.dpr = dpr;
  }

  render(camera, time = 0) {
    if (this._dead || !this._sw) return false;
    this._cam = camera;
    const res = this._sw.renderSoftware(this._sc, camera, { width: this.renderWidth, height: this.renderHeight, aov: this.aovMode, environment: this.environmentOverride, time });
    this._res = res;
    if (this.ctx && this.canvas) {
      if (this.renderWidth === this.width && this.renderHeight === this.height) {
        if (!this._img || this._img.width !== this.width || this._img.height !== this.height) this._img = this.ctx.createImageData(this.width, this.height);
        this._img.data.set(res.rgba); this.ctx.putImageData(this._img, 0, 0);
      } else {
        if (!this._off && typeof document !== 'undefined') { this._off = document.createElement('canvas'); this._oCtx = this._off.getContext('2d'); }
        if (this._off && this._oCtx) {
          if (this._off.width !== this.renderWidth || this._off.height !== this.renderHeight) {
            this._off.width = this.renderWidth; this._off.height = this.renderHeight;
            this._img = this._oCtx.createImageData(this.renderWidth, this.renderHeight);
          }
          this._img.data.set(res.rgba); this._oCtx.putImageData(this._img, 0, 0);
          this.ctx.imageSmoothingEnabled = true; this.ctx.drawImage(this._off, 0, 0, this.width, this.height);
        }
      }
    }
    const ms = res.stats.renderTimeMs;
    this._tel.triangles = res.stats.trianglesRasterized; this._tel.drawCalls = 1;
    this._tel.frameTimeMs = ms; this._tel.fps = ms > 0 ? Math.min(120, 1000 / Math.max(ms, 1)) : 60;
    return true;
  }

  async pickAt(x, y) {
    const px = Math.floor(x || 0), py = Math.floor(y || 0);
    const miss = { hit: false, pickId: 0, id: null, objectId: null, name: null, layer: null, objectIndex: -1, x: px, y: py };
    const r = this._res; if (!r) return miss;
    const sx = Math.max(0, Math.min(r.width - 1, Math.floor((x / Math.max(1, this.width)) * r.width)));
    const sy = Math.max(0, Math.min(r.height - 1, Math.floor((y / Math.max(1, this.height)) * r.height)));
    const idx = sy * r.width + sx, pickId = r.pickIds[idx];
    if (!pickId) return miss;
    const m = r.idMap.get(pickId) ?? { id: `pick_${pickId}`, name: `pick_${pickId}`, layer: 'opaque', objectIndex: -1 };
    const depth = r.depth[idx];
    let worldPos;
    if (r.camera?.viewProjGL && Number.isFinite(depth)) {
      const invVP = mat4.invert(r.camera.viewProjGL);
      const ndcX = ((sx + 0.5) / r.width) * 2 - 1;
      const ndcY = 1 - ((sy + 0.5) / r.height) * 2;
      const rx = invVP[0] * ndcX + invVP[4] * ndcY + invVP[8] + invVP[12];
      const ry = invVP[1] * ndcX + invVP[5] * ndcY + invVP[9] + invVP[13];
      const rz = invVP[2] * ndcX + invVP[6] * ndcY + invVP[10] + invVP[14];
      const rw = invVP[3] * ndcX + invVP[7] * ndcY + invVP[11] + invVP[15];
      const iw = Math.abs(rw) > 1e-9 ? 1 / rw : 1;
      const eye = r.camera.eye;
      const dir = vec3.normalize([rx * iw - eye[0], ry * iw - eye[1], rz * iw - eye[2]]);
      const cosA = Math.max(0.05, vec3.dot(dir, r.camera.forward ?? dir));
      const tRay = depth / cosA;
      worldPos = [eye[0] + dir[0] * tRay, eye[1] + dir[1] * tRay, eye[2] + dir[2] * tRay];
    }
    return {
      hit: true, pickId, id: m.id, objectId: m.id, name: m.name, layer: m.layer, objectIndex: m.objectIndex,
      depth, normal: [r.normals[idx * 3], r.normals[idx * 3 + 1], r.normals[idx * 3 + 2]],
      ...(worldPos ? { worldPos } : {}), x: px, y: py,
    };
  }

  getTelemetry() { return { ...this._tel, renderWidth: this.renderWidth, renderHeight: this.renderHeight, capabilities: this.capabilities() }; }
  dispose() { this._dead = true; this._sc = this._res = this._img = this._off = this._oCtx = this.ctx = this._cam = null; }
}

function resolveContainer(c) {
  if (!c) throw new Error('mountViewer requires a container');
  if (typeof c === 'string') {
    if (typeof document === 'undefined') throw new Error(`No DOM for "${c}"`);
    const el = document.querySelector(c); if (!el) throw new Error(`Container not found: "${c}"`);
    return el;
  }
  return c;
}

function makeCanvas(host, ariaLabel) {
  const c = document.createElement('canvas');
  Object.assign(c.style, { width: '100%', height: '100%', display: 'block', outline: 'none' });
  c.setAttribute('role', 'img'); c.setAttribute('aria-label', ariaLabel || 'Gelatin 4 interactive 3D scene'); c.setAttribute('tabindex', '0');
  host.appendChild(c); return c;
}

// Synchronously snapshots the rendered canvas BEFORE returning a Promise, so rapid back-to-back
// `updateMaterial() + capturePNG()` calls (MAIN-13) and temporary resizes (GPU-28) never read stale pixels!
function snapshotCanvasSync(c, w, h) {
  if (!c) return Promise.resolve(null);
  const tw = Math.max(1, Math.round(w || c.width || 1));
  const th = Math.max(1, Math.round(h || c.height || 1));
  if (typeof OffscreenCanvas !== 'undefined') {
    try {
      const oc = new OffscreenCanvas(tw, th);
      const ctx = oc.getContext('2d');
      if (ctx) {
        ctx.drawImage(c, 0, 0, tw, th);
        if (typeof oc.convertToBlob === 'function') {
          return oc.convertToBlob({ type: 'image/png' }).then((b) => b.arrayBuffer()).then((ab) => new Uint8Array(ab));
        }
      }
    } catch {
      // Fall through to canvas.toDataURL / toBlob
    }
  }
  if (typeof c.toDataURL === 'function') {
    try {
      const dataUrl = c.toDataURL('image/png');
      const b64 = dataUrl.split(',')[1];
      if (b64 && typeof atob === 'function') {
        const bin = atob(b64), out = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
        return Promise.resolve(out);
      }
    } catch {
      // Fall through to toBlob
    }
  }
  if (typeof c.toBlob === 'function') {
    return new Promise((r) => c.toBlob(r, 'image/png')).then((b) => (b ? b.arrayBuffer().then((ab) => new Uint8Array(ab)) : null));
  }
  return Promise.resolve(null);
}

export async function mountViewer(container, sceneOrFactory = null, opts = {}) {
  const host = resolveContainer(container);
  const collectedWarnings = [];
  const recordWarn = (msg) => {
    if (collectedWarnings.length < 50 && !collectedWarnings.includes(msg)) collectedWarnings.push(msg);
  };

  // GPU-33 / DOC-9: Loud validation of mountViewer options, enums, and typos
  if (opts && typeof opts === 'object') {
    const unk = warnUnknownKeys(opts, KNOWN_MOUNT_OPTS, 'mountViewer options');
    for (const k of unk) recordWarn(`Unknown key "${k}" in mountViewer options.`);
  }
  if (opts.quality !== undefined && !Object.hasOwn(PROFILES, opts.quality)) {
    const msg = `[Gelatin4] Unknown quality "${opts.quality}" (valid: ${Object.keys(PROFILES).join(', ')}); falling back to "high".`;
    console?.warn?.(msg); recordWarn(msg);
  }
  const qKey = opts.quality && Object.hasOwn(PROFILES, opts.quality) ? opts.quality : 'high', q = PROFILES[qKey];

  let pref = opts.preferredBackend ?? 'auto';
  if (!KNOWN_BACKENDS.has(pref)) {
    const hint = String(pref).toLowerCase() === 'webgl' ? ' Did you mean "webgl2"?' : '';
    const msg = `[Gelatin4] Unknown preferredBackend "${pref}" (valid: auto, webgpu, webgl2, software).${hint} Falling back to "auto".`;
    console?.warn?.(msg); recordWarn(msg);
    pref = 'auto';
  }

  let initialAov = 'beauty';
  if (opts.aov !== undefined) {
    const resAov = normalizeAovMode(opts.aov);
    if (resAov) initialAov = resAov;
    else {
      const msg = `[Gelatin4] Unknown AOV mode "${opts.aov}" (valid: ${AOV_HOTKEY_MODES.join(', ')}); falling back to "beauty".`;
      console?.warn?.(msg); recordWarn(msg);
    }
  }

  const maxDpr = Math.min(opts.maxDpr ?? q.maxDpr, 2);
  const isCanvas = typeof HTMLCanvasElement !== 'undefined' ? host instanceof HTMLCanvasElement : String(host.tagName || '').toUpperCase() === 'CANVAS';
  let canvas = isCanvas ? host : makeCanvas(host, opts.ariaLabel);
  const ownsCanvas = !isCanvas;

  const resetCanvas = () => {
    if (!ownsCanvas || !canvas?.parentNode) return;
    const rep = makeCanvas(host, opts.ariaLabel); rep.width = canvas.width; rep.height = canvas.height;
    canvas.parentNode.replaceChild(rep, canvas); canvas = rep;
  };
  const measure = () => {
    const r = host.getBoundingClientRect?.() ?? { width: canvas.width || 640, height: canvas.height || 480 };
    const cssW = Math.max(1, Math.round(r.width || canvas.clientWidth || 640)), cssH = Math.max(1, Math.round(r.height || canvas.clientHeight || 480));
    const dpr = Math.max(1, Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, maxDpr));
    return { cssW, cssH, backingW: Math.max(1, Math.round(cssW * dpr)), backingH: Math.max(1, Math.round(cssH * dpr)), dpr };
  };

  let size = measure(); canvas.width = size.backingW; canvas.height = size.backingH;
  const cands = pref === 'software' ? ['software']
    : pref === 'webgl2' ? (opts.strictBackend ? ['webgl2'] : ['webgl2', 'software'])
    : pref === 'webgpu' ? (opts.strictBackend ? ['webgpu'] : ['webgpu', 'webgl2', 'software'])
    : ['webgpu', 'webgl2', 'software'];

  let deviceLost = false;
  let dirty = true;
  let scheduleRef = () => {};

  const rOpts = {
    quality: qKey, shadowSize: opts.shadowSize ?? q.shadowSize, softwareMaxDim: opts.softwareMaxDim ?? q.softwareMaxDim,
    environment: opts.environment, antialias: opts.antialias, powerPreference: opts.powerPreference,
    extraFieldMaterials: opts.extraFieldMaterials, msaa: opts.msaa ?? q.msaa, ssao: opts.ssao ?? q.ssao, ssgi: opts.ssgi ?? q.ssgi,
    ssr: opts.ssr, taa: opts.taa, shadows: opts.shadows ?? q.shadows, pbrTexSize: opts.pbrTexSize ?? q.pbrTexSize,
    pbrLayers: opts.pbrLayers, preserveDrawingBuffer: opts.preserveDrawingBuffer,
    prewarmPipelines: opts.prewarmPipelines, gpu: opts.gpu, alphaMode: opts.alphaMode, picking: opts.picking,
    onDeviceLost: (info) => {
      deviceLost = true;
      recordWarn(`GPU device lost: ${info?.reason ?? 'unknown'}`);
      opts.onDeviceLost?.(info);
    },
    onDeviceRestored: () => {
      deviceLost = false;
      dirty = true;
      opts.onDeviceRestored?.();
      scheduleRef();
    },
  };

  let renderer = null, activeBackend = null, swModCached = null;
  const errs = [];
  for (let i = 0; i < cands.length; i++) {
    const c = cands[i]; if (i > 0) resetCanvas();
    try {
      if (c === 'webgpu') {
        if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('navigator.gpu missing');
        const Ctor = (await import('../gpu/index.mjs')).WebGpuCinemaRenderer;
        if (typeof Ctor !== 'function') throw new Error('WebGpuCinemaRenderer missing');
        const r = new Ctor(rOpts); await r.init(canvas, rOpts); renderer = r;
      } else if (c === 'webgl2') {
        const { WebGl2FallbackRenderer } = await import('./webgl2.mjs');
        const glOpts = { ...rOpts, ownsCanvas };
        const r = new WebGl2FallbackRenderer(canvas, glOpts);
        await r.init(canvas, glOpts); renderer = r;
      } else {
        swModCached = await import('./software.mjs');
        const r = new SoftwareCanvasRenderer(canvas, rOpts, swModCached);
        await r.init(canvas, rOpts); renderer = r;
      }
      activeBackend = c; break;
    } catch (e) {
      errs.push({ backend: c, error: e?.message ?? String(e) });
      if (opts.debug || (pref !== 'auto' && c === pref) || (c === 'webgpu' && typeof navigator !== 'undefined' && Boolean(navigator.gpu))) {
        console?.warn?.(`[Gelatin4] Backend "${c}" unavailable:`, e?.message ?? e);
      }
    }
  }
  if (!renderer) throw new Error(`No viewer backend initialized (${errs.map((e) => `${e.backend}: ${e.error}`).join('; ')})`);

  renderer.resize(size.backingW, size.backingH, size.dpr);
  const camera = new OrbitCameraController({ ...(opts.camera ?? {}), reducedMotion: opts.reducedMotion ?? opts.camera?.reducedMotion, aspect: size.backingW / Math.max(1, size.backingH) });
  let curScene = null, curAov = initialAov, disposed = false, rafId = 0, vis = true;
  let docVis = typeof document === 'undefined' ? true : !document.hidden, lastMs = 0, elapsed = 0;
  let setSceneGen = 0, hasFramedScene = false, deterministicClock = false, advanceFrameIdx = 0;
  let pickQueue = Promise.resolve();

  // GPU-16: Skip auto-frame when ANY of eye, target, or distance is explicitly given
  const hasExplicitCamera = Boolean(opts.camera && (opts.camera.eye != null || opts.camera.target != null || opts.camera.distance != null));
  // GPU-20: Track explicit mount/user environment so imported scenes without explicit override don't clobber it
  const mountEnv = opts.environment !== undefined ? opts.environment : null;
  let explicitEnv = mountEnv;
  let activeSwEnv = mountEnv ? normalizeEnvironment(mountEnv) : null;

  const validateEnv = (env) => {
    if (typeof env === 'string') {
      if (!Object.hasOwn(ENVIRONMENT_PRESETS, env)) {
        const msg = `[Gelatin4] Unknown environment preset "${env}" (valid: ${Object.keys(ENVIRONMENT_PRESETS).join(', ')}).`;
        console?.warn?.(msg); recordWarn(msg);
      }
    } else if (env && typeof env === 'object') {
      const unk = warnUnknownKeys(env, KNOWN_ENV_KEYS, 'environment');
      for (const k of unk) recordWarn(`Unknown key "${k}" in environment.`);
      const pk = env.preset ?? env.modeName ?? (typeof env.mode === 'string' ? env.mode : null);
      if (pk && !Object.hasOwn(ENVIRONMENT_PRESETS, pk)) {
        const msg = `[Gelatin4] Unknown environment preset "${pk}" (valid: ${Object.keys(ENVIRONMENT_PRESETS).join(', ')}).`;
        console?.warn?.(msg); recordWarn(msg);
      }
    }
  };

  const validateSceneDescriptors = (sc) => {
    if (!sc || typeof sc !== 'object') return;
    const checkMat = (m, where) => {
      if (!m || typeof m !== 'object') return;
      const unk = warnUnknownKeys(m, KNOWN_MATERIAL_KEYS, where);
      for (const k of unk) recordWarn(`Unknown key "${k}" in ${where}.`);
      const texRef = m.texture ?? m.textureLayer ?? m.pbrLayer;
      if (typeof texRef === 'string') resolveProceduralFallback(texRef);
    };
    if (Array.isArray(sc.materials)) for (const m of sc.materials) checkMat(m, 'material');
    else if (sc.materials && typeof sc.materials === 'object') for (const m of Object.values(sc.materials)) checkMat(m, 'material');
    for (const o of (sc.objects ?? sc.nodes ?? [])) {
      if (o?.material && typeof o.material === 'object') checkMat(o.material, `material(${o.id ?? 'object'})`);
    }
    if (sc.environment) validateEnv(sc.environment);
  };

  if (curAov) renderer.setAOVMode?.(curAov);
  if (mountEnv != null) {
    validateEnv(mountEnv);
    renderer.setEnvironment?.(mountEnv);
  }

  const aspect = () => size.backingW / Math.max(1, size.backingH);
  const fwdV = (fn) => (...a) => { if (!disposed) { dirty = true; renderer[fn]?.(...a); } };
  const fwdB = (fn) => (...a) => (disposed ? false : (dirty = true, typeof renderer[fn] === 'function' ? Boolean(renderer[fn](...a)) : false));
  const fwdP = (fn) => (...a) => (!disposed && typeof renderer[fn] === 'function' ? (dirty = true, renderer[fn](...a)) : null);

  let resizeTimer = 0;
  const commitResize = () => {
    if (resizeTimer) { clearTimeout(resizeTimer); resizeTimer = 0; }
    if (disposed) return;
    const nx = measure();
    if (opts.ignoreAddressBarResize && nx.cssW === size.cssW && Math.abs(nx.cssH - size.cssH) < 130 && nx.dpr === size.dpr) return;
    if (nx.backingW !== size.backingW || nx.backingH !== size.backingH || nx.dpr !== size.dpr) {
      size = nx; renderer.resize(size.backingW, size.backingH, size.dpr); dirty = true;
    }
  };
  const applyResize = () => {
    if (disposed) return;
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(commitResize, opts.resizeDebounceMs ?? 120);
  };

  const normalizePickHit = (raw, px, py) => {
    if (!raw || raw.hit === false || !raw.pickId) {
      return { hit: false, pickId: 0, id: null, objectId: null, name: null, layer: null, objectIndex: -1, x: Math.floor(px), y: Math.floor(py) };
    }
    let id = raw.id ?? raw.objectId ?? null;
    let name = raw.name ?? id;
    let layer = raw.layer ?? null;
    let objectIndex = raw.objectIndex ?? -1;
    let isScatter = Boolean(raw.isScatter);
    let instanceIndex = raw.instanceIndex;
    const objs = curScene?.objects ?? curScene?.nodes ?? [];
    if (objectIndex >= 0 && objs[objectIndex]) {
      const o = objs[objectIndex];
      if (!id) id = String(o.id ?? o.name ?? `obj_${objectIndex}`);
      if (!name) name = o.name ?? id;
      if (!layer) layer = o.layer ?? o.material?.layer ?? 'opaque';
    } else if (!id && raw.pickId >= 1048576) {
      // Resolve WebGPU scatter pickId (>= 0x100000) to scatter layer id
      const scats = curScene?.scatterLayers ?? curScene?.scatter ?? curScene?.scatters ?? curScene?.foliage ?? [];
      const sc0 = scats[0];
      id = sc0 ? String(sc0.id ?? sc0.name ?? 'scatter_0') : `scatter_${raw.pickId}`;
      name = sc0?.name ?? id;
      layer = sc0?.layer ?? 'cutout';
      isScatter = true;
      instanceIndex = (raw.pickId - 1048576) & 0xffff;
    }
    if (!id) id = `pick_${raw.pickId}`;
    if (!name) name = id;
    if (!layer) layer = 'opaque';
    return {
      ...raw,
      hit: true,
      pickId: raw.pickId,
      id,
      objectId: id,
      name,
      layer,
      objectIndex,
      ...(isScatter ? { isScatter: true } : {}),
      ...(instanceIndex !== undefined ? { instanceIndex } : {}),
      x: raw.x ?? Math.floor(px),
      y: raw.y ?? Math.floor(py),
    };
  };

  const getObjectWorldBounds = (obj) => {
    const mesh = obj?.mesh ?? obj;
    if (!mesh) return null;
    if (obj.worldBounds?.min && obj.worldBounds?.max) return obj.worldBounds;
    const localBounds = mesh.bounds ?? (mesh.positions ? computeBounds(mesh.positions) : null);
    if (!localBounds) return null;
    const m = obj.matrix ?? (obj.transform
      ? mat4.fromTRS(obj.transform.pos, obj.transform.rot, obj.transform.scale, obj.transform.quat)
      : null);
    return m ? transformBounds(localBounds, m) : localBounds;
  };

  let inspectCanvas = null, inspectCtx = null;
  const sampleCanvasStats = () => {
    const sw = 64, sh = 48;
    if (activeBackend === 'software' && renderer._res?.rgba) {
      const r = renderer._res;
      const d = r.rgba, n = r.width * r.height;
      let sumL = 0, maxCh = 0, nonBg = 0;
      const step = Math.max(1, Math.floor(n / (sw * sh)));
      let samples = 0;
      for (let i = 0; i < n; i += step) {
        const o = i * 4;
        const lum = 0.2126 * d[o] + 0.7152 * d[o + 1] + 0.0722 * d[o + 2];
        sumL += lum;
        if (d[o] > maxCh) maxCh = d[o];
        if (d[o + 1] > maxCh) maxCh = d[o + 1];
        if (d[o + 2] > maxCh) maxCh = d[o + 2];
        if (r.pickIds[i] !== 0) nonBg++;
        samples++;
      }
      const meanLuma = samples > 0 ? Number((sumL / samples).toFixed(2)) : 0;
      return { canvasBlack: maxCh <= 2 || meanLuma < 1.0, meanLuma, nonBgPixelPct: samples > 0 ? Number(((nonBg / samples) * 100).toFixed(2)) : 0 };
    }
    if (!canvas) return { canvasBlack: false, meanLuma: 0, nonBgPixelPct: 0 };
    try {
      if (!inspectCanvas) {
        if (typeof OffscreenCanvas !== 'undefined') inspectCanvas = new OffscreenCanvas(sw, sh);
        else if (typeof document !== 'undefined') { inspectCanvas = document.createElement('canvas'); inspectCanvas.width = sw; inspectCanvas.height = sh; }
        inspectCtx = inspectCanvas?.getContext?.('2d', { willReadFrequently: true }) ?? null;
      }
      if (!inspectCtx) return { canvasBlack: false, meanLuma: 0, nonBgPixelPct: 0 };
      inspectCtx.drawImage(canvas, 0, 0, sw, sh);
      const data = inspectCtx.getImageData(0, 0, sw, sh).data;
      const bgR = data[0], bgG = data[1], bgB = data[2];
      let sumL = 0, maxCh = 0, nonBg = 0;
      const total = sw * sh;
      for (let i = 0; i < data.length; i += 4) {
        const r = data[i], g = data[i + 1], b = data[i + 2];
        sumL += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (r > maxCh) maxCh = r;
        if (g > maxCh) maxCh = g;
        if (b > maxCh) maxCh = b;
        if (Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB) > 18) nonBg++;
      }
      const meanLuma = Number((sumL / total).toFixed(2));
      return { canvasBlack: maxCh <= 2 || meanLuma < 1.0, meanLuma, nonBgPixelPct: Number(((nonBg / total) * 100).toFixed(2)) };
    } catch {
      return { canvasBlack: false, meanLuma: 0, nonBgPixelPct: 0 };
    }
  };

  let isInitialMountSetScene = false;

  const handle = {
    backend: activeBackend,
    get canvas() { return canvas; },
    get renderer() { return renderer; },
    capabilities() {
      const base = renderer.capabilities?.() ?? { backend: activeBackend, computePasses: activeBackend === 'webgpu', aovModes: [...AOV_HOTKEY_MODES] };
      return { ...base, fallbackHistory: [...errs] };
    },
    async setScene(next, scOpts = {}) {
      if (disposed) return null;
      const myGen = ++setSceneGen;
      const res = typeof next === 'function' ? await next(handle) : await next;
      if (disposed || myGen !== setSceneGen) return null;
      const norm = normalizeSceneInput(res);
      validateSceneDescriptors(norm);
      if (typeof renderer.setScene === 'function') await renderer.setScene(norm);
      if (disposed || myGen !== setSceneGen) return null;
      curScene = norm;

      // GPU-20: Explicit mount environment wins on initial mount; otherwise preserve explicit env if scene has none
      const sceneHasEnv = Boolean(norm?.environment || norm?.env);
      if (isInitialMountSetScene && mountEnv != null) {
        renderer.setEnvironment?.(mountEnv);
        activeSwEnv = normalizeEnvironment(mountEnv);
      } else if (sceneHasEnv) {
        activeSwEnv = normalizeEnvironment(norm.environment ?? norm.env);
      } else if (explicitEnv != null) {
        renderer.setEnvironment?.(explicitEnv);
        activeSwEnv = normalizeEnvironment(explicitEnv);
      } else {
        activeSwEnv = null;
      }

      // GPU-16 / GPU-17 / DOC-10: Auto-frame only on first non-empty scene unless explicitly requested,
      // and never override explicit camera eye/target/distance.
      const hasContent = Boolean(
        norm.objects?.length || norm.nodes?.length || norm.scatterLayers?.length
        || norm.scatter?.length || norm.scatters?.length || norm.foliage?.length || norm.meshSlices?.length
      );
      const shouldAutoFrame = scOpts.autoFrame !== undefined
        ? Boolean(scOpts.autoFrame)
        : (opts.autoFrame !== false && !hasExplicitCamera && !hasFramedScene && hasContent);
      if (shouldAutoFrame) {
        camera.frameBounds(norm, scOpts.padding ?? 1.25, { aspect: aspect() });
        hasFramedScene = true;
      }
      dirty = true;
      return curScene;
    },

    // GPU-3 / GPU-14 / GPU-15 / MAIN-4 / Task 3 / Task 4: Live incremental scene editing
    updateMaterial(idOrIdx, patch) {
      if (disposed || !patch || typeof patch !== 'object') return false;
      const unk = warnUnknownKeys(patch, KNOWN_MATERIAL_KEYS, 'updateMaterial');
      for (const k of unk) recordWarn(`Unknown key "${k}" in updateMaterial.`);
      const texRef = patch.texture ?? patch.textureLayer ?? patch.pbrLayer;
      if (typeof texRef === 'string') resolveProceduralFallback(texRef);
      dirty = true;
      return typeof renderer.updateMaterial === 'function' ? Boolean(renderer.updateMaterial(idOrIdx, patch)) : false;
    },
    updateTransform(idOrIdx, tm) {
      if (disposed || !tm) return false;
      dirty = true;
      return typeof renderer.updateTransform === 'function' ? Boolean(renderer.updateTransform(idOrIdx, tm)) : false;
    },
    updateObjectTransform(idOrIdx, tm) { return handle.updateTransform(idOrIdx, tm); },
    setUniform(matIdOrIdx, nameOrMap, value) {
      if (disposed) return false;
      dirty = true;
      return typeof renderer.setUniform === 'function' ? Boolean(renderer.setUniform(matIdOrIdx, nameOrMap, value)) : false;
    },
    add(object) { return handle.addObject(object); },
    addObject(object) {
      if (disposed || !object?.mesh) return false;
      if (!curScene) {
        curScene = { objects: [], materials: [], lights: [] };
        renderer.setScene?.(curScene);
      }
      if (typeof renderer.addObject !== 'function') return false;
      const res = renderer.addObject(object);
      const ok = typeof res === 'number' ? res >= 0 : Boolean(res);
      if (ok) {
        if (Array.isArray(curScene.objects) && !curScene.objects.some((o) => o === object || (object.id != null && o?.id === object.id))) {
          curScene.objects.push(object);
        }
        dirty = true;
      }
      return ok;
    },
    remove(idOrIdx) { return handle.removeObject(idOrIdx); },
    removeObject(idOrIdx) {
      if (disposed || typeof renderer.removeObject !== 'function') return false;
      const ok = Boolean(renderer.removeObject(idOrIdx));
      if (ok) dirty = true;
      return ok;
    },
    setVisible(idOrIdx, visible) {
      if (disposed || typeof renderer.setVisible !== 'function') return false;
      const ok = Boolean(renderer.setVisible(idOrIdx, visible));
      if (ok) dirty = true;
      return ok;
    },
    setMesh(idOrIdx, mesh) { return handle.updateMesh(idOrIdx, mesh); },
    updateMesh(idOrIdx, mesh) {
      if (disposed || !mesh) return false;
      const fn = renderer.setMesh ?? renderer.updateMesh;
      if (typeof fn !== 'function') return false;
      const ok = Boolean(fn.call(renderer, idOrIdx, mesh));
      if (ok) dirty = true;
      return ok;
    },
    setTexture(matIdOrIdx, slotOrSrc, maybeSrc) { return handle.updateTexture(matIdOrIdx, slotOrSrc, maybeSrc); },
    updateTexture(matIdOrIdx, slotOrSrc, maybeSrc) {
      if (disposed) return false;
      const fn = renderer.setTexture ?? renderer.updateTexture;
      if (typeof fn !== 'function') return false;
      const SLOT_ALIASES = {
        baseColor: 'baseColorTexture', albedo: 'baseColorTexture',
        normal: 'normalTexture', mr: 'metallicRoughnessTexture', orm: 'metallicRoughnessTexture',
        metallicRoughness: 'metallicRoughnessTexture', occ: 'occlusionTexture', occlusion: 'occlusionTexture',
        emissive: 'emissiveTexture', trans: 'transmissionTexture', transmission: 'transmissionTexture',
      };
      const normSlot = (typeof slotOrSrc === 'string' && maybeSrc !== undefined && Object.hasOwn(SLOT_ALIASES, slotOrSrc))
        ? SLOT_ALIASES[slotOrSrc]
        : slotOrSrc;
      const ok = Boolean(fn.call(renderer, matIdOrIdx, normSlot, maybeSrc));
      if (ok) dirty = true;
      return ok;
    },

    // GPU-5: Serialized picking directly on ViewerHandle across all 3 backends
    pickAt(x, y, pOpts = {}) {
      const run = async () => {
        const px = pOpts?.space === 'css' ? (x * size.dpr) : x;
        const py = pOpts?.space === 'css' ? (y * size.dpr) : y;
        if (disposed || typeof renderer.pickAt !== 'function') {
          return normalizePickHit(null, px, py);
        }
        commitResize();
        const cs = camera.getCameraState(aspect());
        if (dirty) {
          renderer.render?.(cs, elapsed, { force: true });
          dirty = false;
        }
        const raw = await renderer.pickAt(px, py, cs);
        return normalizePickHit(raw, px, py);
      };
      const next = pickQueue.then(run, run);
      pickQueue = next.catch(() => {});
      return next;
    },
    pick(x, y, pOpts = {}) { return handle.pickAt(x, y, pOpts); },

    updateLights: fwdV('updateLights'),
    setLights: fwdV('setLights'),
    whenTexturesReady() { return disposed || !renderer.whenTexturesReady ? Promise.resolve() : renderer.whenTexturesReady().then(() => { dirty = true; }); },
    whenHdriReady() { return disposed || !renderer.whenHdriReady ? Promise.resolve(null) : renderer.whenHdriReady().then((r) => { dirty = true; return r; }); },
    setHDRI(src, hOpts) { if (disposed || !renderer.setHDRI) return Promise.resolve(null); dirty = true; return renderer.setHDRI(src, hOpts).then((r) => { dirty = true; return r; }); },
    setTAA(en) { if (disposed || !renderer.setTAA) return Promise.resolve(); dirty = true; return renderer.setTAA(en); },
    setSSR(en, st) { if (disposed || !renderer.setSSR) return Promise.resolve(); dirty = true; return renderer.setSSR(en, st); },
    resetTAA: fwdV('resetTAA'),
    getMainSceneBindGroupLayout() { return renderer.getMainSceneBindGroupLayout?.() ?? null; },
    getMainSceneBindGroup() { return renderer.getMainSceneBindGroup?.() ?? null; },
    getFrameBuffer() { return renderer.getFrameBuffer?.() ?? null; },
    getMsaaCount() { return renderer.getMsaaCount?.() ?? 1; },
    requestDepthResolve(en = true) { renderer.requestDepthResolve?.(en); },
    getResolvedDepthView() { return renderer.getResolvedDepthView?.() ?? null; },
    getPrevViewProj() { return renderer.getPrevViewProj?.() ?? null; },
    hasValidPrevDepth() { return renderer.hasValidPrevDepth?.() ?? false; },
    expandShadowBounds: fwdV('expandShadowBounds'),
    updateSkinMatrices: fwdB('updateSkinMatrices'),
    updateMorphWeights: fwdB('updateMorphWeights'),
    async runGpuBenchmark(frames = 120) {
      if (disposed) return { frames: 0, wallMsPerFrame: 0, uncappedFps: 0 };
      const cs = camera.getCameraState(aspect());
      if (typeof renderer.runGpuBenchmark === 'function') return renderer.runGpuBenchmark(frames, cs);
      const n = Math.max(1, Number(frames) | 0), t0 = performance.now();
      for (let i = 0; i < n; i++) renderer.render?.(cs, elapsed + i / 60, { force: true });
      renderer.gl?.finish?.();
      const ms = Math.max(0.001, performance.now() - t0), w = ms / n;
      return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number(w.toFixed(3)), uncappedFps: Number((1000 / w).toFixed(1)) };
    },
    setEnvironment(env) {
      if (disposed) return;
      validateEnv(env);
      explicitEnv = env;
      activeSwEnv = normalizeEnvironment(env, activeSwEnv ?? (curScene?.environment || curScene?.env ? normalizeEnvironment(curScene.environment ?? curScene.env) : null));
      renderer.setEnvironment?.(env);
      dirty = true;
    },
    setAOVMode(mode) {
      if (disposed) return;
      const resolved = normalizeAovMode(mode);
      if (!resolved) {
        const msg = `[Gelatin4] Unknown AOV mode "${mode}" (valid: ${AOV_HOTKEY_MODES.join(', ')}).`;
        console?.warn?.(msg); recordWarn(msg);
        return;
      }
      curAov = resolved;
      renderer.setAOVMode?.(curAov);
      dirty = true;
      opts.onAovChange?.(curAov);
    },
    addComputePass: fwdP('addComputePass'),
    addRenderPass: fwdP('addRenderPass'),
    addShadowPass: fwdP('addShadowPass'),
    addPickPass: fwdP('addPickPass'),
    removePickPass: fwdV('removePickPass'),
    removeCustomPass: fwdV('removeCustomPass'),
    clearCustomPasses: fwdV('clearCustomPasses'),
    frame(bOrP = null, pad = 1.25) {
      if (disposed) return null;
      const st = camera.frameBounds(typeof bOrP === 'number' ? curScene : (bOrP || curScene), typeof bOrP === 'number' ? bOrP : pad, { aspect: aspect() });
      hasFramedScene = true;
      dirty = true;
      return st;
    },
    getCamera() { return camera.getCameraState(aspect()); },
    setCamera(pose, pOpts = {}) { if (disposed) return null; camera.setPose(pose, pOpts); dirty = true; return camera.getCameraState(aspect()); },
    getTelemetry() {
      const rTel = renderer.getTelemetry?.() ?? {};
      return {
        ...rTel,
        backend: activeBackend,
        quality: qKey,
        aovMode: curAov,
        width: size.backingW,
        height: size.backingH,
        dpr: size.dpr,
        paused: !(vis && docVis),
        reducedMotion: camera.reducedMotion,
        deviceLost: Boolean(deviceLost || renderer._deviceLost || renderer._lost),
      };
    },

    // Section 7 AI-Native Superpower: Deterministic clock step + render
    async advance(seconds = 1 / 60, aOpts = {}) {
      if (disposed) return { time: elapsed, frameIndex: advanceFrameIdx, rendered: false };
      commitResize();
      deterministicClock = aOpts.resumeRealtime ? false : true;
      const totalDt = Math.max(0, Number(seconds) || 0);
      const maxStep = aOpts.maxStep > 0 ? Number(aOpts.maxStep) : totalDt;
      const steps = totalDt > 0 && maxStep > 0 && totalDt > maxStep ? Math.ceil(totalDt / maxStep) : 1;
      const stepDt = steps > 0 ? totalDt / steps : 0;
      for (let s = 0; s < steps; s++) {
        elapsed += stepDt;
        camera.update(stepDt);
        if (typeof opts.onTick === 'function') {
          try { opts.onTick(stepDt, elapsed, handle); }
          catch (err) { console.error('[Gelatin4] onTick error:', err); }
        }
      }
      const prevFi = renderer._fi;
      const res = renderer.render?.(camera.getCameraState(aspect()), elapsed, { force: true });
      const rendered = res !== false && (typeof prevFi !== 'number' || renderer._fi !== prevFi);
      if (rendered) { dirty = false; advanceFrameIdx++; }
      if (aOpts.waitGpu !== false && renderer.device?.queue?.onSubmittedWorkDone) {
        try { await renderer.device.queue.onSubmittedWorkDone(); } catch {}
      }
      return { time: elapsed, frameIndex: renderer._fi ?? advanceFrameIdx, rendered };
    },

    // Section 7 AI-Native Superpower: Exact world -> screen pixel projection (point or object ID)
    project(idOrPoint, pOpts = {}) {
      const cs = camera.getCameraState(aspect());
      const vp = cs.viewProjGL;
      const isCss = pOpts?.space === 'css';
      const w = isCss ? size.cssW : size.backingW;
      const h = isCss ? size.cssH : size.backingH;
      const dprScale = isCss ? 1 : size.dpr;

      const projPt = (pt) => {
        const cx = vp[0] * pt[0] + vp[4] * pt[1] + vp[8] * pt[2] + vp[12];
        const cy = vp[1] * pt[0] + vp[5] * pt[1] + vp[9] * pt[2] + vp[13];
        const cz = vp[2] * pt[0] + vp[6] * pt[1] + vp[10] * pt[2] + vp[14];
        const cw = vp[3] * pt[0] + vp[7] * pt[1] + vp[11] * pt[2] + vp[15];
        const inFront = cw > 1e-6;
        const iw = Math.abs(cw) > 1e-6 ? 1 / cw : 0;
        const nx = cx * iw, ny = cy * iw, nz = cz * iw;
        const px = (nx * 0.5 + 0.5) * w;
        const py = (0.5 - ny * 0.5) * h;
        const inView = inFront && nx >= -1 && nx <= 1 && ny >= -1 && ny <= 1 && nz >= -1 && nz <= 1;
        return { x: px, y: py, cssX: px / dprScale, cssY: py / dprScale, ndc: [nx, ny, nz], inFront, inView };
      };

      if (Array.isArray(idOrPoint) || ArrayBuffer.isView(idOrPoint)) {
        const r = projPt(idOrPoint);
        return { ...r, visible: r.inView, bboxPx: null };
      }

      const objs = curScene?.objects ?? curScene?.nodes ?? [];
      const obj = typeof idOrPoint === 'number'
        ? objs[idOrPoint]
        : objs.find((o) => o && (o.id === idOrPoint || o.name === idOrPoint));
      if (!obj) {
        return { found: false, x: NaN, y: NaN, cssX: NaN, cssY: NaN, ndc: [NaN, NaN, NaN], inFront: false, inView: false, visible: false, bboxPx: null };
      }
      const wb = getObjectWorldBounds(obj);
      if (!wb) {
        const m = obj.matrix;
        const p = m ? [m[12], m[13], m[14]] : (obj.transform?.pos ?? [0, 0, 0]);
        const r = projPt(p);
        return { found: true, id: obj.id ?? obj.name, ...r, visible: obj.visible !== false && r.inView, bboxPx: null };
      }

      const centerP = projPt(wb.center);
      const [x0, y0, z0] = wb.min, [x1, y1, z1] = wb.max;
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, anyInFront = false;
      for (let ix = 0; ix < 2; ix++) {
        const x = ix ? x1 : x0;
        for (let iy = 0; iy < 2; iy++) {
          const y = iy ? y1 : y0;
          for (let iz = 0; iz < 2; iz++) {
            const z = iz ? z1 : z0;
            const c = projPt([x, y, z]);
            if (c.inFront) {
              anyInFront = true;
              if (c.x < minX) minX = c.x;
              if (c.x > maxX) maxX = c.x;
              if (c.y < minY) minY = c.y;
              if (c.y > maxY) maxY = c.y;
            }
          }
        }
      }
      const bboxPx = anyInFront
        ? { minX, minY, maxX, maxY, width: Math.max(0, maxX - minX), height: Math.max(0, maxY - minY) }
        : null;
      const overlapsScreen = Boolean(bboxPx && bboxPx.maxX >= 0 && bboxPx.minX <= w && bboxPx.maxY >= 0 && bboxPx.minY <= h);
      const inView = centerP.inView || overlapsScreen;
      return {
        found: true,
        id: obj.id ?? obj.name,
        ...centerP,
        inFront: centerP.inFront || anyInFront,
        inView,
        visible: obj.visible !== false && inView,
        bboxPx,
      };
    },

    // Section 7 AI-Native Superpower: Structured GPU-truth scene diagnostic for LLMs (< 15 ms)
    inspect(iOpts = {}) {
      commitResize();
      const cs = camera.getCameraState(aspect());
      if (!disposed && (dirty || (activeBackend === 'webgpu' && iOpts.samplePixels !== false))) {
        renderer.render?.(cs, elapsed, { force: true });
        dirty = false;
      }
      const tel = handle.getTelemetry();
      const objs = curScene?.objects ?? curScene?.nodes ?? [];
      const w = size.backingW, h = size.backingH, totalArea = Math.max(1, w * h);
      const shCenter = renderer._shBnd?.center ?? null;
      const shRange = renderer._lastFarR ?? null;

      const inspectedObjects = [];
      for (let i = 0; i < objs.length; i++) {
        const o = objs[i];
        if (!o) continue;
        const proj = handle.project(i);
        const wb = getObjectWorldBounds(o);
        const center = wb ? wb.center : (o.matrix ? [o.matrix[12], o.matrix[13], o.matrix[14]] : (o.transform?.pos ?? [0, 0, 0]));
        const distance = Number(vec3.dist(cs.eye, center).toFixed(3));
        let screenCoveragePct = 0;
        if (proj.visible && proj.bboxPx) {
          const cx0 = Math.max(0, Math.min(w, proj.bboxPx.minX));
          const cx1 = Math.max(0, Math.min(w, proj.bboxPx.maxX));
          const cy0 = Math.max(0, Math.min(h, proj.bboxPx.minY));
          const cy1 = Math.max(0, Math.min(h, proj.bboxPx.maxY));
          screenCoveragePct = Number((((Math.max(0, cx1 - cx0) * Math.max(0, cy1 - cy0)) / totalArea) * 100).toFixed(2));
        }
        const inShadowRange = (shCenter && shRange) ? (vec3.dist(center, shCenter) <= shRange * 1.25) : true;
        inspectedObjects.push({
          id: String(o.id ?? o.name ?? `obj_${i}`),
          visible: o.visible !== false,
          inView: proj.inView,
          projectedCenter: [Number(proj.x.toFixed(1)), Number(proj.y.toFixed(1))],
          bboxPx: proj.bboxPx ? {
            minX: Number(proj.bboxPx.minX.toFixed(1)),
            minY: Number(proj.bboxPx.minY.toFixed(1)),
            maxX: Number(proj.bboxPx.maxX.toFixed(1)),
            maxY: Number(proj.bboxPx.maxY.toFixed(1)),
            width: Number(proj.bboxPx.width.toFixed(1)),
            height: Number(proj.bboxPx.height.toFixed(1)),
          } : null,
          screenCoveragePct,
          distance,
          inShadowRange,
        });
      }

      const pxStats = iOpts.samplePixels === false
        ? { canvasBlack: null, nonBgPixelPct: null, meanLuma: null }
        : sampleCanvasStats();

      const matCount = Array.isArray(curScene?.materials)
        ? curScene.materials.length
        : (curScene?.materials && typeof curScene.materials === 'object' ? Object.keys(curScene.materials).length : 0);
      const lightCount = Array.isArray(curScene?.lights) ? curScene.lights.length : (renderer._lCnt ?? 0);

      return {
        backend: activeBackend,
        width: w,
        height: h,
        dpr: size.dpr,
        time: Number(elapsed.toFixed(4)),
        camera: {
          eye: cs.eye.map((v) => Number(v.toFixed(3))),
          target: cs.target.map((v) => Number(v.toFixed(3))),
          fovDeg: Number(((cs.fovY * 180) / Math.PI).toFixed(2)),
          near: cs.near,
          far: cs.far,
        },
        telemetry: {
          drawCalls: tel.drawCalls ?? 0,
          triangles: tel.triangles ?? 0,
          frameMsP50: tel.frameMsP50 ?? tel.frameTimeMs ?? 0,
          vramMB: tel.vramEstimateMB ?? tel.vramMB ?? 0,
          fps: tel.fps ?? 0,
          aovMode: curAov,
        },
        objectCount: inspectedObjects.length,
        materialCount: matCount,
        lightCount,
        warnings: [...collectedWarnings],
        loadErrors: renderer.getLoadErrors?.() ?? [],
        canvasBlack: pxStats.canvasBlack,
        nonBgPixelPct: pxStats.nonBgPixelPct,
        meanLuma: pxStats.meanLuma,
        objects: inspectedObjects,
      };
    },

    // MAIN-13 / GPU-28 / GPU-30: Synchronous resize flush, forced render, size/AOV override & restore, software env parity
    capturePNG(cOpts = {}) {
      if (disposed) return Promise.resolve(new Uint8Array(0));
      commitResize();
      const origW = size.backingW, origH = size.backingH, origAov = curAov;
      const reqW = cOpts.width ? Math.max(1, Math.round(cOpts.width)) : origW;
      const reqH = cOpts.height ? Math.max(1, Math.round(cOpts.height)) : origH;
      const reqAov = cOpts.aov !== undefined ? (normalizeAovMode(cOpts.aov) ?? origAov) : origAov;
      const capAspect = reqW / Math.max(1, reqH);
      const cs = camera.getCameraState(capAspect);

      if (activeBackend !== 'software' && !cOpts.useSoftware) {
        const needResize = reqW !== origW || reqH !== origH;
        const needAov = reqAov !== origAov;
        if (needResize) renderer.resize(reqW, reqH, size.dpr);
        if (needAov) renderer.setAOVMode?.(reqAov);
        renderer.render?.(cs, elapsed, { force: true });
        // Synchronously snapshot swapchain pixels BEFORE any await or restore!
        const pngPromise = snapshotCanvasSync(canvas, reqW, reqH);
        if (needAov) renderer.setAOVMode?.(origAov);
        if (needResize) renderer.resize(origW, origH, size.dpr);
        if (needResize || needAov) {
          renderer.render?.(camera.getCameraState(aspect()), elapsed, { force: true });
          dirty = false;
        }
        return pngPromise.then(async (bytes) => {
          if (bytes) return bytes;
          const sw = swModCached ?? (swModCached = await import('./software.mjs'));
          const r = sw.renderSoftware(curScene, cs, { width: reqW, height: reqH, aov: reqAov, time: elapsed, environment: activeSwEnv });
          return sw.encodePNG(r.rgba, r.width, r.height);
        });
      }

      const swEnv = renderer.environmentOverride ?? activeSwEnv;
      if (swModCached) {
        const r = swModCached.renderSoftware(curScene, cs, { width: reqW, height: reqH, aov: reqAov, time: elapsed, environment: swEnv });
        return Promise.resolve(swModCached.encodePNG(r.rgba, r.width, r.height));
      }
      return import('./software.mjs').then((sw) => {
        swModCached = sw;
        const r = sw.renderSoftware(curScene, cs, { width: reqW, height: reqH, aov: reqAov, time: elapsed, environment: swEnv });
        return sw.encodePNG(r.rgba, r.width, r.height);
      });
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      if (rafId && typeof cancelAnimationFrame === 'function') { cancelAnimationFrame(rafId); rafId = 0; }
      if (resizeTimer) { clearTimeout(resizeTimer); resizeTimer = 0; }
      ro?.disconnect(); io?.disconnect();
      if (onWR && typeof window !== 'undefined') window.removeEventListener('resize', onWR);
      if (onVC && typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVC);
      camera.dispose(); renderer.dispose?.();
      if (ownsCanvas && canvas?.parentNode) canvas.parentNode.removeChild(canvas);
      curScene = inspectCanvas = inspectCtx = null;
    },
  };

  if (opts.interactive !== false) {
    camera.attach(canvas, {
      onChange() { dirty = true; },
      async onClick(info) {
        if (disposed || typeof renderer.pickAt !== 'function') return;
        try {
          const hit = await handle.pickAt(info.x * size.dpr, info.y * size.dpr);
          if (!disposed) opts.onPick?.(hit && hit.hit ? hit : null);
        } catch (e) {
          if (opts.debug) console?.debug?.('[Gelatin4] pickAt:', e);
        }
      },
      onAovHotkey(m) { handle.setAOVMode(m); },
    });
  } else if (canvas?.style) {
    canvas.style.touchAction = 'pan-y';
  }

  let ro = null, onWR = null, io = null, onVC = null;
  if (typeof ResizeObserver !== 'undefined') { ro = new ResizeObserver(applyResize); ro.observe(host); }
  else if (typeof window !== 'undefined') { onWR = applyResize; window.addEventListener('resize', onWR); }

  const wake = (wasPaused) => { if (wasPaused && vis && docVis) { lastMs = 0; dirty = true; schedule(); } };
  if (opts.pauseWhenHidden !== false && typeof IntersectionObserver !== 'undefined') {
    io = new IntersectionObserver((es) => { const wp = !(vis && docVis); vis = es[es.length - 1]?.isIntersecting ?? true; wake(wp); }, { threshold: 0.01 });
    io.observe(host);
  }
  if (opts.pauseWhenHidden !== false && typeof document !== 'undefined') {
    onVC = () => { const wp = !(vis && docVis); docVis = !document.hidden; wake(wp); };
    document.addEventListener('visibilitychange', onVC);
  }

  if (sceneOrFactory != null) {
    isInitialMountSetScene = true;
    await handle.setScene(sceneOrFactory);
    isInitialMountSetScene = false;
  }
  opts.onBackendSelected?.(activeBackend, handle.capabilities());

  const isAnim = typeof opts.onTick === 'function' || opts.continuous !== false;
  const tick = (now) => {
    rafId = 0; if (disposed || !(vis && docVis)) return;
    try {
      const dt = lastMs > 0 ? Math.min(0.1, Math.max(0, (now - lastMs) / 1000)) : 1 / 60;
      lastMs = now;
      if (!deterministicClock && !camera.reducedMotion) elapsed += dt;
      const moved = camera.update(dt);
      if (typeof opts.onTick === 'function' && !deterministicClock) {
        try {
          opts.onTick(dt, elapsed, handle);
          dirty = true;
        } catch (err) {
          console.error('[Gelatin4] onTick error:', err);
        }
      }
      const wantDraw = activeBackend === 'software'
        ? (dirty || moved || (typeof opts.onTick === 'function' && !deterministicClock))
        : (dirty || moved || (isAnim && !camera.reducedMotion && !deterministicClock));
      if (wantDraw) {
        const prevFi = renderer._fi;
        const res = renderer.render(camera.getCameraState(aspect()), elapsed);
        // MAIN-13: Only clear dirty when the frame was actually submitted (not skipped by in-flight throttle)
        const drew = res !== false && (typeof prevFi !== 'number' || renderer._fi !== prevFi);
        if (drew) dirty = false;
      }
    } catch (err) {
      console.error('[Gelatin4] render loop error:', err);
    } finally {
      schedule();
    }
  };
  const schedule = () => { if (!disposed && !rafId && vis && docVis && typeof requestAnimationFrame === 'function') rafId = requestAnimationFrame(tick); };
  scheduleRef = schedule;

  if (!disposed) {
    const prevFi = renderer._fi;
    const res = renderer.render(camera.getCameraState(aspect()), elapsed, { force: true });
    const drew = res !== false && (typeof prevFi !== 'number' || renderer._fi !== prevFi);
    if (drew) dirty = false;
    schedule();
  }
  return handle;
}

/**
 * Load a `<gelatin-viewer src="...">` scene URL.
 * Security note: URLs ending in `.json` are fetched as static JSON; any other URL is loaded via
 * dynamic ES module `import()`. Never pass untrusted user input directly to the `src` attribute.
 */
async function loadSceneSrc(src) {
  const s = String(src || '').trim(); if (!s) return null;
  if (/\.json(\?|#|$)/i.test(s)) { const r = await fetch(s); if (!r.ok) throw new Error(`Fetch "${s}" (${r.status})`); return r.json(); }
  const url = typeof window !== 'undefined' && window.location ? new URL(s, window.location.href).href : s;
  const m = await import(/* @vite-ignore */ url);
  return m.default ?? m.buildScene ?? m.createScene ?? m.scene ?? m;
}

let cachedEl = null;

export function defineGelatinElement(tagName = 'gelatin-viewer') {
  if (typeof HTMLElement === 'undefined' || typeof customElements === 'undefined') return null;
  const ex = customElements.get(tagName); if (ex) return ex;
  if (!cachedEl) {
    cachedEl = class GelatinViewerElement extends HTMLElement {
      static get observedAttributes() { return ['src', 'aov', 'quality', 'reduced-motion', 'backend', 'environment']; }
      constructor() {
        super();
        this._v = null;
        this._ps = null;
        this._psOpts = undefined;
        this._psSeq = 0;
        this._psResolvers = [];
        this._pendingEnv = undefined;
        this._pendingCam = undefined;
        this._pendingAov = undefined;
        this._tk = 0;
        const sh = this.attachShadow({ mode: 'open' });
        sh.innerHTML = `<style>:host{display:block;position:relative;width:100%;height:100%;min-height:200px;overflow:hidden;contain:layout style size;background:#0d1016}.stage{width:100%;height:100%;position:relative;outline:none}:host(:focus-within) .stage{outline:2px solid #58a6ff;outline-offset:-2px}.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}</style><div class="stage" part="stage" role="application" aria-roledescription="3D viewport" aria-label="Gelatin 4 interactive 3D viewer"></div><div class="sr-only" aria-live="polite"></div>`;
        this._st = sh.querySelector('.stage'); this._lr = sh.querySelector('.sr-only');
      }
      get viewer() { return this._v; }
      _ann(t) { if (this._lr) this._lr.textContent = t; }
      _em(n, detail) { this.dispatchEvent(new CustomEvent(n, { detail, bubbles: true, composed: true })); }
      _flushQueuedSceneResolvers(winSeq, result) {
        const list = this._psResolvers;
        this._psResolvers = [];
        for (const item of list) item.resolve(item.seq === winSeq ? result : null);
      }
      async connectedCallback() {
        if (!this.hasAttribute('role')) this.setAttribute('role', 'region');
        if (!this.hasAttribute('aria-label')) this.setAttribute('aria-label', '3D Viewport');
        await this._mount();
      }
      async _mount() {
        const tk = ++this._tk; this._v?.dispose(); this._v = null;
        const src = this.getAttribute('src'), rm = this.hasAttribute('reduced-motion') ? ['', 'true', '1', 'reduce'].includes(this.getAttribute('reduced-motion')) : undefined;
        const startSeq = this._psSeq;
        let sc = this._ps;
        if (!sc && src) { try { sc = await loadSceneSrc(src); } catch (e) { if (tk === this._tk) this._em('gelatin-error', { error: e, phase: 'load', src }); return; } }
        if (tk !== this._tk || !this.isConnected) return;
        try {
          const h = await mountViewer(this._st, sc, {
            preferredBackend: this.getAttribute('backend') || 'auto', quality: this.getAttribute('quality') || 'high',
            aov: this.getAttribute('aov') || 'beauty', environment: this.getAttribute('environment') || undefined,
            reducedMotion: rm, ariaLabel: this.getAttribute('aria-label') || 'Gelatin 4 interactive 3D scene',
            onPick: (p) => { if (p) this._ann(`Selected ${p.name || p.id}`); else this._ann(''); this._em('gelatin-pick', p); },
            onAovChange: (m) => { this._ann(`View mode: ${m}`); this._em('gelatin-aov-change', { aov: m }); },
          });
          if (tk !== this._tk || !this.isConnected) { h.dispose(); return; }
          this._v = h;
          // GPU-4: Replay any setScene/setEnvironment/setAOVMode/setCamera queued while mounting!
          if (this._psSeq !== startSeq) {
            const latestSeq = this._psSeq;
            const applied = await h.setScene(this._ps, this._psOpts);
            if (tk !== this._tk || !this.isConnected) { this._flushQueuedSceneResolvers(-1, null); return; }
            this._flushQueuedSceneResolvers(latestSeq, applied);
          } else if (this._psResolvers.length > 0) {
            this._flushQueuedSceneResolvers(startSeq, sc);
          }
          if (this._pendingEnv !== undefined) { h.setEnvironment(this._pendingEnv); this._pendingEnv = undefined; }
          if (this._pendingAov !== undefined) { h.setAOVMode(this._pendingAov); this._pendingAov = undefined; }
          if (this._pendingCam !== undefined) { h.setCamera(this._pendingCam.pose, this._pendingCam.opts); this._pendingCam = undefined; }
          this._em('gelatin-ready', { backend: h.backend, capabilities: h.capabilities() });
        } catch (e) {
          this._flushQueuedSceneResolvers(-1, null);
          if (tk === this._tk) this._em('gelatin-error', { error: e, phase: 'mount' });
        }
      }
      async attributeChangedCallback(name, o, n) {
        if (o === n || !this.isConnected) return;
        if (name === 'aov') {
          if (this._v) this._v.setAOVMode(n || 'beauty');
          else this._pendingAov = n || 'beauty';
        } else if (name === 'environment' && n) {
          if (this._v) this._v.setEnvironment(n);
          else this._pendingEnv = n;
        } else if (name === 'src') {
          if (!this._v) await this._mount();
          else { const tk = this._tk; try { const s = await loadSceneSrc(n); if (tk === this._tk && this._v) await this._v.setScene(s); } catch (e) { this._em('gelatin-error', { error: e, phase: 'load', src: n }); } }
        } else if (name === 'quality' || name === 'reduced-motion' || name === 'backend') await this._mount();
      }
      setScene(s, o) {
        this._ps = s;
        this._psOpts = o;
        const seq = ++this._psSeq;
        if (this._v) return this._v.setScene(s, o);
        return new Promise((resolve) => {
          // Supersede any earlier queued scene promises immediately with null
          for (const prev of this._psResolvers) prev.resolve(null);
          this._psResolvers = [{ seq, resolve }];
        });
      }
      setEnvironment(e) {
        if (this._v) this._v.setEnvironment(e);
        else this._pendingEnv = e;
      }
      setCamera(pose, pOpts) {
        if (this._v) return this._v.setCamera(pose, pOpts);
        this._pendingCam = { pose, opts: pOpts };
        return null;
      }
      setAOVMode(m) {
        if (this._v) this._v.setAOVMode(m);
        else this._pendingAov = m;
        this.setAttribute('aov', String(m));
      }
      frame(b, p) { return this._v?.frame(b, p) ?? null; }
      capturePNG(o) { return this._v ? this._v.capturePNG(o) : Promise.resolve(new Uint8Array(0)); }
      disconnectedCallback() {
        this._tk++;
        this._flushQueuedSceneResolvers(-1, null);
        this._v?.dispose();
        this._v = null;
      }
    };
  }
  customElements.define(tagName, cachedEl); return cachedEl;
}
