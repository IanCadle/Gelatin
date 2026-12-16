// @gelatin/engine/gpu/planar-mirror — Lazy Gimbal-Lock-Free Planar Reflection Mirror (det = +1, Reversed-Z Oblique / Clip-Plane Guard)
import { applyCameraRoll, clamp, mat4, parseColorLinear, vec3 } from '../core/index.mjs';

const GRAZING_COS_THRESHOLD = 0.08;

function norm3(v, fb = [0, 1, 0]) {
  const x = Number(v?.[0]) || 0, y = Number(v?.[1]) || 0, z = Number(v?.[2]) || 0;
  const len = Math.hypot(x, y, z);
  return len > 1e-8 ? [x / len, y / len, z / len] : [...fb];
}

function reflectPoint(p, n, d) {
  const s = 2 * (n[0] * p[0] + n[1] * p[1] + n[2] * p[2] + d);
  return [p[0] - s * n[0], p[1] - s * n[1], p[2] - s * n[2]];
}

function reflectVec(v, n) {
  const s = 2 * (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]);
  return [v[0] - s * n[0], v[1] - s * n[1], v[2] - s * n[2]];
}

/**
 * Compute gimbal-lock-free reflected camera pose across plane `(pos, normal)` with `det(V_r) = +1` (zero CCW winding flips!).
 * Returns `null` when camera is behind or coplanar with the mirror (`dot(n, eye) + d <= 0`).
 * Automatically switches from Lengyel oblique near-plane to Wave 5 `clipPlanes` when `|dot(n, F_r)| < 0.08`.
 */
export function computeReflectedCamera(cam, pos = [0, 0, 0], normal = [0, 1, 0], opts = {}) {
  if (!cam) return null;
  const n = norm3(normal, [0, 1, 0]);
  const p0 = [Number(pos?.[0]) || 0, Number(pos?.[1]) || 0, Number(pos?.[2]) || 0];
  const d = -(n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2]);

  const eye = cam.pos ?? cam.position ?? cam.eye ?? [0, 3, 10];
  const target = cam.target ?? cam.lookAt ?? [0, 0, 0];
  const eyeDist = n[0] * eye[0] + n[1] * eye[1] + n[2] * eye[2] + d;
  if (eyeDist <= 1e-6) return null;

  // Orthonormalize camera's true up vector perpendicular to F (immune to looking straight down at floor!).
  const fwd = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]], [0, 0, -1]);
  let upCam;
  if (cam.view && cam.view.length >= 16) {
    upCam = norm3([cam.view[1], cam.view[5], cam.view[9]], [0, 1, 0]);
  } else {
    const rawUp = cam.up ?? [0, 1, 0];
    const roll = Number.isFinite(cam.roll) ? cam.roll : 0;
    const rolledUp = roll ? applyCameraRoll(eye, target, rawUp, roll) : rawUp;
    let hint = norm3(rolledUp, [0, 1, 0]);
    if (Math.abs(vec3.dot(fwd, hint)) > 0.9995) {
      hint = Math.abs(fwd[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    }
    const right = norm3(vec3.cross(fwd, hint), [1, 0, 0]);
    upCam = norm3(vec3.cross(right, fwd), [0, 1, 0]);
  }

  // Plane reflection is an orthogonal isometry: dot(F_r, up_r) === dot(F, upCam) === 0 for all poses and normals!
  const eyeReflected = reflectPoint(eye, n, d);
  const targetReflected = reflectPoint(target, n, d);
  const upReflected = norm3(reflectVec(upCam, n), [0, -1, 0]);
  const fwdReflected = norm3([
    targetReflected[0] - eyeReflected[0],
    targetReflected[1] - eyeReflected[1],
    targetReflected[2] - eyeReflected[2],
  ], [0, 0, -1]);

  const rte = opts.rteOrigin;
  const ox = rte ? (rte[0] || 0) : 0, oy = rte ? (rte[1] || 0) : 0, oz = rte ? (rte[2] || 0) : 0;
  const eyeRel = [eyeReflected[0] - ox, eyeReflected[1] - oy, eyeReflected[2] - oz];
  const targetRel = [targetReflected[0] - ox, targetReflected[1] - oy, targetReflected[2] - oz];
  const view = mat4.lookAt(eyeRel, targetRel, upReflected, new Float32Array(16));

  const givenFov = cam.fovY ?? cam.fov ?? 48;
  const fov = givenFov > 3.2 ? (givenFov * Math.PI) / 180 : givenFov;
  const aspect = Math.max(1e-4, Number(opts.aspect) || 1);
  const near = cam.near ?? 0.05;
  const far = cam.far ?? 1500;
  const proj = cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, new Float32Array(16), cam.principalOffset ?? null);
  const reflViewProj = mat4.multiply(proj, view, new Float32Array(16));

  const clipBias = opts.clipBias != null ? Number(opts.clipBias) : 0.005;
  const clipPlane = [n[0], n[1], n[2], d - clipBias];
  const cosAngle = Math.abs(vec3.dot(n, fwdReflected));
  const useOblique = cosAngle >= GRAZING_COS_THRESHOLD;

  const reflectedCam = {
    pos: eyeReflected,
    target: targetReflected,
    up: upReflected,
    fovY: fov,
    near,
    far,
    ...(cam.principalOffset ? { principalOffset: cam.principalOffset } : null),
    ...(opts.layerMask != null ? { layerMask: opts.layerMask >>> 0 } : cam.layerMask != null ? { layerMask: cam.layerMask >>> 0 } : null),
    view,
    projReversedZ: proj,
    viewProjReversedZ: reflViewProj,
  };

  return {
    camera: reflectedCam,
    view,
    proj,
    reflViewProj,
    clipPlane,
    useOblique,
    cosAngle,
    eyeReflected,
    targetReflected,
    upReflected,
    fwdReflected,
  };
}

/** Build an oriented 2-triangle mirror plane mesh centered at `pos` facing `+normal` with CCW winding. */
export function buildMirrorPlaneMesh(pos = [0, 0, 0], normal = [0, 1, 0], size = [10, 10]) {
  const n = norm3(normal, [0, 1, 0]);
  const w = Array.isArray(size) ? Number(size[0]) || 10 : Number(size) || 10;
  const h = Array.isArray(size) ? Number(size[1] ?? size[0]) || w : w;
  const hw = w * 0.5, hh = h * 0.5;
  const ref = Math.abs(n[1]) > 0.96 ? [0, 0, -1] : [0, 1, 0];
  const t = norm3(vec3.cross(ref, n), [1, 0, 0]);
  const b = norm3(vec3.cross(n, t), [0, 0, 1]);
  const cx = Number(pos?.[0]) || 0, cy = Number(pos?.[1]) || 0, cz = Number(pos?.[2]) || 0;
  // Counter-clockwise when viewed from +n: (-t,-b), (+t,-b), (+t,+b), (-t,+b).
  const corners = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
  const positions = new Float32Array(12);
  const normals = new Float32Array(12);
  const uvs = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]);
  for (let i = 0; i < 4; i++) {
    const [u, v] = corners[i];
    positions[i * 3] = cx + t[0] * u + b[0] * v;
    positions[i * 3 + 1] = cy + t[1] * u + b[1] * v;
    positions[i * 3 + 2] = cz + t[2] * u + b[2] * v;
    normals[i * 3] = n[0]; normals[i * 3 + 1] = n[1]; normals[i * 3 + 2] = n[2];
  }
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  return { positions, normals, uvs, indices };
}

/** Projective planar reflection field shader WGSL for `defineMaterial` (compatible with `buildCustomFieldPbrWgsl`). */
export const PLANAR_MIRROR_FIELD_WGSL = `struct G4FieldUniforms {
  vp0: vec4f,
  vp1: vec4f,
  vp2: vec4f,
  vp3: vec4f,
  tintRefl: vec4f,
  params: vec4f,
};
fn g4_default_uniforms() -> G4FieldUniforms {
  return G4FieldUniforms(
    vec4f(1.0, 0.0, 0.0, 0.0),
    vec4f(0.0, 1.0, 0.0, 0.0),
    vec4f(0.0, 0.0, 1.0, 0.0),
    vec4f(0.0, 0.0, 0.0, 1.0),
    vec4f(1.0, 1.0, 1.0, 1.0),
    vec4f(0.0, 1.0, 0.0, 0.0)
  );
}
fn g4_eval_material(fi: G4FieldInput, u: G4FieldUniforms) -> G4MaterialOut {
  let reflVp = mat4x4f(u.vp0, u.vp1, u.vp2, u.vp3);
  let clipR = reflVp * vec4f(fi.pos, 1.0);
  let invW = 1.0 / max(abs(clipR.w), 1e-5);
  var uvR = vec2f(clipR.x * invW * 0.5 + 0.5, 0.5 - clipR.y * invW * 0.5);
  let dist = u.params.z;
  if (dist > 1e-5) {
    let wave = vec2f(sin(fi.pos.x * 5.0 + fi.time * 1.4), cos(fi.pos.z * 5.0 - fi.time * 1.1)) * dist;
    uvR = uvR + wave;
  }
  uvR = clamp(uvR, vec2f(0.001), vec2f(0.999));
  let rough = clamp(u.params.x, 0.0, 1.0);
  let lod = clamp(rough * u.params.w, 0.0, u.params.w);
  let reflRgb = textureSampleLevel(reflTex, reflSamp, uvR, lod).rgb * u.tintRefl.rgb;
  let ndv = clamp(dot(fi.normal, fi.viewDir), 0.0, 1.0);
  let reflAmt = clamp(u.tintRefl.w, 0.0, 1.0);
  let f0 = mix(0.04, 1.0, reflAmt);
  let fres = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
  let kRefl = clamp(mix(reflAmt, fres, clamp(u.params.y, 0.0, 1.0)), 0.0, 1.0);
  return G4MaterialOut(
    u.tintRefl.rgb * (1.0 - kRefl) * 0.12,
    clamp(rough, 0.03, 0.98),
    0.0,
    0.0,
    reflRgb * kRefl,
    0.0
  );
}`;

const MIRROR_FIELD_UNIFORMS = [
  { name: 'vp0', wgslField: 'vp0', type: 'vec4', defaultValue: [1, 0, 0, 0] },
  { name: 'vp1', wgslField: 'vp1', type: 'vec4', defaultValue: [0, 1, 0, 0] },
  { name: 'vp2', wgslField: 'vp2', type: 'vec4', defaultValue: [0, 0, 1, 0] },
  { name: 'vp3', wgslField: 'vp3', type: 'vec4', defaultValue: [0, 0, 0, 1] },
  { name: 'tintRefl', wgslField: 'tintRefl', type: 'vec4', defaultValue: [1, 1, 1, 1] },
  { name: 'params', wgslField: 'params', type: 'vec4', defaultValue: [0, 1, 0, 0] },
];

export function createPlanarMirrorFieldGraph() {
  return {
    hash: 'g4_planar_mirror_v1',
    wgsl: PLANAR_MIRROR_FIELD_WGSL,
    uniforms: MIRROR_FIELD_UNIFORMS,
    textures: {
      reflTex: { dimension: '2d', samplerName: 'reflSamp' },
    },
  };
}

let _mirrorSeq = 0;

/**
 * Manages all live planar reflection mirrors on a `WebGpuCinemaRenderer`.
 * Automatically skips recursive capture when `renderer._aside` is true, handles canvas resize,
 * grazing-angle Wave 5 `clipPlanes` fallback, and TDR `runRecover()` rebuilds.
 */
export class PlanarMirrorManager {
  constructor(renderer) {
    this.renderer = renderer;
    this.entries = new Map();
    this.disposed = false;
  }

  get count() { return this.entries.size; }

  _normalizeOpts(id, opts = {}) {
    const o = opts ?? {};
    const rough = clamp(Number(o.roughness ?? 0), 0, 1);
    const tint = o.tint != null ? parseColorLinear(o.tint, [1, 1, 1], `planarMirror "${id}" tint`) : [1, 1, 1];
    return {
      id,
      pos: [Number(o.pos?.[0]) || 0, Number(o.pos?.[1]) || 0, Number(o.pos?.[2]) || 0],
      normal: norm3(o.normal ?? [0, 1, 0], [0, 1, 0]),
      size: o.size ?? [10, 10],
      mesh: o.mesh ?? null,
      transform: o.transform ?? null,
      resolutionScale: clamp(Number(o.resolutionScale ?? 0.5), 0.125, 1.0),
      format: o.format === 'rgba8unorm' ? 'rgba8unorm' : 'rgba16float',
      mipmaps: o.mipmaps != null ? Boolean(o.mipmaps) : rough > 0.02,
      roughness: rough,
      normalDistortion: Math.max(0, Number(o.normalDistortion ?? 0)),
      tint,
      fresnel: clamp(Number(o.fresnel ?? 1), 0, 1),
      reflectivity: clamp(Number(o.reflectivity ?? 1), 0, 1),
      clipBias: Number.isFinite(Number(o.clipBias)) ? Number(o.clipBias) : 0.005,
      layerMask: o.layerMask == null ? null : (o.layerMask >>> 0),
      objectLayerMask: o.objectLayerMask == null ? 1 : (o.objectLayerMask >>> 0),
      renderOrder: Number.isFinite(Number(o.renderOrder)) ? Number(o.renderOrder) : 0,
      excludeIds: Array.isArray(o.excludeIds) ? [...o.excludeIds] : [],
      updateInterval: o.updateInterval != null ? Math.max(0, Math.round(Number(o.updateInterval))) : 1,
      doubleSided: Boolean(o.doubleSided),
    };
  }

  _updateEntry(entry, camera, time) {
    const r = this.renderer;
    if (!entry || entry.disposed || r.disposed || r.deviceLost || !r.initialized || r._aside) return false;
    const cam = camera ?? r._camera;
    if (!cam) return false;

    const cfg = entry.cfg;
    const w = Math.max(16, Math.round(r.width * cfg.resolutionScale));
    const h = Math.max(16, Math.round(r.height * cfg.resolutionScale));
    const rte = r._rteActive ? r._rteOrigin : null;
    const posed = computeReflectedCamera(cam, cfg.pos, cfg.normal, {
      aspect: w / h,
      clipBias: cfg.clipBias,
      rteOrigin: rte,
      layerMask: cfg.layerMask,
    });
    if (!posed) {
      entry.lastCulled = true;
      return false;
    }
    entry.lastCulled = false;
    entry.lastPose = posed;

    const excludeSet = new Set(cfg.excludeIds);
    if (entry.ownsObject) excludeSet.add(entry.id);

    // Grazing-angle guard: switch from oblique projection skew to Wave 5 fragment clipPlanes when cosAngle < 0.08!
    const savedClips = !posed.useOblique ? r._clipPlanes : undefined;
    if (!posed.useOblique) {
      const merged = savedClips ? [...savedClips.slice(0, 5), posed.clipPlane] : [posed.clipPlane];
      r.setClipPlanes(merged);
    }
    let tex = null;
    try {
      tex = r.renderToTexture(posed.camera, time, {
        width: w,
        height: h,
        texture: entry.texture,
        format: cfg.format,
        mipmaps: cfg.mipmaps,
        clipPlane: posed.useOblique ? posed.clipPlane : null,
        excludeIds: excludeSet.size ? excludeSet : null,
        layerMask: cfg.layerMask,
      });
    } finally {
      if (!posed.useOblique) {
        r.setClipPlanes(savedClips ?? []);
      }
    }
    if (!tex) return false;

    const texChanged = tex !== entry.texture;
    entry.texture = tex;
    const mipCount = tex.mipLevelCount ?? tex._mipLevelCount ?? 1;
    if (texChanged || !entry.view) {
      entry.view = tex.createView({ baseMipLevel: 0, mipLevelCount: mipCount });
      if (entry.ownsObject) {
        r.setMaterialTextures(entry.id, { reflTex: { view: entry.view } });
      }
    }
    if (entry.ownsObject) {
      const m = posed.reflViewProj;
      r.setUniform(entry.id, {
        vp0: [m[0], m[1], m[2], m[3]],
        vp1: [m[4], m[5], m[6], m[7]],
        vp2: [m[8], m[9], m[10], m[11]],
        vp3: [m[12], m[13], m[14], m[15]],
        tintRefl: [cfg.tint[0], cfg.tint[1], cfg.tint[2], cfg.reflectivity],
        params: [cfg.roughness, cfg.fresnel, cfg.normalDistortion, Math.max(0, mipCount - 1)],
      });
    }
    entry.lastFrame = r.frameIndex;
    return true;
  }

  _makeHandle(entry) {
    const mgr = this;
    return {
      id: entry.id,
      get texture() { return entry.texture; },
      get view() { return entry.view; },
      get lastPose() { return entry.lastPose; },
      get culled() { return entry.lastCulled; },
      update(camera = null, time = mgr.renderer._time) {
        return mgr._updateEntry(entry, camera, time);
      },
      setPlane(pos, normal) {
        if (entry.disposed) return;
        if (pos) entry.cfg.pos = [Number(pos[0]) || 0, Number(pos[1]) || 0, Number(pos[2]) || 0];
        if (normal) entry.cfg.normal = norm3(normal, entry.cfg.normal);
        if (entry.ownsObject && !entry.cfg.mesh) {
          mgr.renderer.setMesh(entry.id, buildMirrorPlaneMesh(entry.cfg.pos, entry.cfg.normal, entry.cfg.size));
        }
        mgr.renderer.opts?.onNeedsFrame?.();
      },
      setOptions(patch = {}) {
        if (entry.disposed || !patch || typeof patch !== 'object') return;
        const prevMesh = entry.cfg.mesh;
        entry.cfg = mgr._normalizeOpts(entry.id, { ...entry.cfg, ...patch });
        if (entry.ownsObject && !prevMesh && (patch.pos || patch.normal || patch.size)) {
          mgr.renderer.setMesh(entry.id, buildMirrorPlaneMesh(entry.cfg.pos, entry.cfg.normal, entry.cfg.size));
        }
        mgr.renderer.opts?.onNeedsFrame?.();
      },
      dispose() {
        mgr.remove(entry.id);
      },
    };
  }

  createReflection(opts = {}) {
    const id = String(opts?.id ?? `planar_refl_${++_mirrorSeq}`);
    this.remove(id);
    const cfg = this._normalizeOpts(id, opts);
    const entry = { id, cfg, ownsObject: false, texture: null, view: null, lastPose: null, lastCulled: false, lastFrame: -1, disposed: false };
    this.entries.set(id, entry);
    return this._makeHandle(entry);
  }

  addMirror(id, opts = {}) {
    const key = String(id ?? `planar_mirror_${++_mirrorSeq}`);
    this.remove(key);
    const cfg = this._normalizeOpts(key, opts);
    const mesh = cfg.mesh ?? buildMirrorPlaneMesh(cfg.pos, cfg.normal, cfg.size);
    const fieldGraph = createPlanarMirrorFieldGraph();
    const material = {
      id: `__g4_mirror_mat_${key}`,
      color: [1, 1, 1],
      roughness: cfg.roughness,
      metallic: 0,
      emissive: [1, 1, 1],
      emissiveIntensity: 1,
      doubleSided: cfg.doubleSided,
      fieldGraph,
    };
    const obj = {
      id: key,
      mesh,
      material,
      ...(cfg.transform ? { transform: cfg.transform } : null),
      castShadow: false,
      receiveShadow: false,
      layerMask: cfg.objectLayerMask,
      renderOrder: cfg.renderOrder,
    };
    this.renderer.addObject(obj);
    const entry = { id: key, cfg, ownsObject: true, texture: null, view: null, lastPose: null, lastCulled: false, lastFrame: -1, disposed: false };
    this.entries.set(key, entry);
    this.renderer.opts?.onNeedsFrame?.();
    return this._makeHandle(entry);
  }

  updateAll(camera, time) {
    if (this.disposed || this.entries.size === 0 || this.renderer._aside) return 0;
    const frame = this.renderer.frameIndex;
    let updated = 0;
    for (const entry of this.entries.values()) {
      if (entry.disposed) continue;
      const iv = entry.cfg.updateInterval;
      if (iv === 0) continue;
      if (entry.lastFrame >= 0 && iv > 1 && ((frame - entry.lastFrame) % iv) !== 0) continue;
      if (this._updateEntry(entry, camera, time)) updated++;
    }
    return updated;
  }

  remove(id) {
    const entry = this.entries.get(id);
    if (!entry) return false;
    entry.disposed = true;
    this.entries.delete(id);
    try { entry.texture?.destroy?.(); } catch { /* texture gone with device */ }
    entry.texture = entry.view = null;
    if (entry.ownsObject && !this.renderer.disposed && !this.renderer.deviceLost) {
      try { this.renderer.removeObject?.(id); } catch { /* scene already replaced */ }
    }
    return true;
  }

  /** Re-create reflection targets & re-attach textures after TDR device recovery (`runRecover`). */
  rebuild() {
    this.disposed = false;
    for (const entry of this.entries.values()) {
      entry.texture = null;
      entry.view = null;
      entry.lastFrame = -1;
    }
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const entry of this.entries.values()) {
      try { entry.texture?.destroy?.(); } catch { /* gone with device */ }
      entry.texture = entry.view = null;
    }
  }
}

export function createPlanarReflection(renderer, opts = {}) {
  if (!renderer || renderer.disposed) return null;
  renderer._planarMirrors ??= renderer._registerCache(new PlanarMirrorManager(renderer));
  return renderer._planarMirrors.createReflection(opts);
}

export function addPlanarMirror(renderer, id, opts = {}) {
  if (!renderer || renderer.disposed) return null;
  renderer._planarMirrors ??= renderer._registerCache(new PlanarMirrorManager(renderer));
  return renderer._planarMirrors.addMirror(id, opts);
}
