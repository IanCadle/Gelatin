// @gelatin/engine/viewer/camera — Smooth OrbitCameraController with mouse/touch/keyboard accessibility,
// prefers-reduced-motion support, automatic bounds framing, and dual WebGPU Reversed-Z / WebGL 2 matrices.

import {
  ANYTHING, AOV_MODES, applyCameraRoll, clamp, computeBounds, DIRECTION, entryTransform, mat4, numberFrom, readOptions, transformBounds, TRIPLE, unpackCompactScatter, vec3, warnOnce,
} from '../core/index.mjs';

/** Keys 0 to 7 pick these, in order. */
export const AOV_HOTKEY_MODES = /* @__PURE__ */ Object.keys(AOV_MODES);

/** One of these says that something can be framed. */
const FRAMED = ['min', 'bounds', 'positions', 'mesh', 'objects', 'scatterLayers'];
const DEG2RAD = Math.PI / 180;
// Just short of straight up and down, where yaw would mean nothing: a camera above its target is off by less than a ten-thousandth.
const MAX_PITCH = Math.PI * 0.5 - 1e-4;

const PAIR = [
  (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === 2 && Number.isFinite(v[0]) && Number.isFinite(v[1]),
  'two finite numbers [ox, oy]',
];

const POSE = /* @__PURE__ */ (() => ({
  eye: TRIPLE, target: TRIPLE, up: DIRECTION, yaw: numberFrom(), pitch: numberFrom(), distance: numberFrom(0),
  fovY: [(v) => v > 0 && v < Math.PI, 'radians between 0 and pi (fovDeg takes degrees)'], fovDeg: [(v) => v > 0 && v < 180, 'degrees between 0 and 180'],
  near: numberFrom(1e-4), far: numberFrom(1e-4), ortho: ANYTHING, orthoHeight: numberFrom(1e-4),
  principalOffset: PAIR, roll: numberFrom(),
}))();
const CONTROLS = /* @__PURE__ */ (() => ({
  ...POSE, aspect: numberFrom(1e-3), minDistance: numberFrom(0), maxDistance: numberFrom(0), orbitSpeed: numberFrom(), panSpeed: numberFrom(), zoomSpeed: numberFrom(),
  keyOrbitStep: numberFrom(), keyZoomFactor: numberFrom(0), damping: numberFrom(0), enableAovHotkeys: ANYTHING, reducedMotion: ANYTHING, onWarning: ANYTHING,
}))();
const FRAMING = /* @__PURE__ */ (() => ({
  padding: numberFrom(0.01), includeWater: ANYTHING, aspect: numberFrom(1e-3), yaw: numberFrom(), pitch: numberFrom(), animate: ANYTHING, saveHome: ANYTHING,
}))();
// What people write for the same thing in other engines.
const NOT_OURS = { position: 'eye', pos: 'eye', from: 'eye', lookAt: 'target', at: 'target', fov: 'fovDeg', zoom: 'distance' };
// Optional app bookmark metadata fields ignored quietly on poses passed to setCamera()/flyTo().
const POSE_META_KEYS = /* @__PURE__ */ new Set(['id', 'name', 'label', 'caption', 'description']);

/** The usable part of a pose. What getCameraState() returns is a pose with more in it. */
function readPose(pose, rules, where, say) {
  const state = Boolean(pose?.viewProjGL);
  let clean = pose;
  let fovDegMistake = null;
  if (state) {
    clean = Object.fromEntries(Object.keys(rules).map((k) => [k, pose[k]]));
    if (pose.roll && pose.up && pose.eye && pose.target) {
      clean.up = applyCameraRoll(pose.eye, pose.target, pose.up, -pose.roll);
    }
  }
  else if (pose && typeof pose === 'object' && !Array.isArray(pose)) {
    const badFov = typeof pose.fovY === 'number' && Number.isFinite(pose.fovY) && pose.fovY >= Math.PI && pose.fovY < 180;
    let hasMeta = badFov;
    if (!hasMeta) for (const k of POSE_META_KEYS) if (k in pose) { hasMeta = true; break; }
    if (hasMeta) {
      clean = {};
      for (const [k, v] of Object.entries(pose)) if (!POSE_META_KEYS.has(k) && !(badFov && k === 'fovY')) clean[k] = v;
    }
    if (badFov) fovDegMistake = pose.fovY;
  }
  const good = readOptions(clean, rules, where, NOT_OURS, say);
  if (fovDegMistake !== null) {
    say(`${where}: fovY needs radians between 0 and pi, got ${fovDegMistake} (looks like degrees — use fovDeg: ${fovDegMistake} or fovY: ${Number((fovDegMistake * DEG2RAD).toFixed(4))}). This is ignored.`);
  }
  const extra = good.eye && !state ? ['yaw', 'pitch', 'distance'].filter((k) => k in good) : [];
  if (extra.length) say(`${where}: ${extra.join(' and ')} not used, because eye says where the camera is.`);
  return good;
}

/**
 * The world-space box and sphere around a scene, a list of objects, a mesh, or bounds themselves; hidden things do not count.
 * With `excludeWater`, water only counts when there is nothing else (it is often far larger than what the camera should show).
 */
export function resolveBounds(input, { excludeWater = false } = {}) {
  if (input?.min && input.max) {
    const size = vec3.sub(input.max, input.min);
    return { center: vec3.scale(vec3.add(input.min, input.max), 0.5), size, radius: vec3.len(size) / 2, ...input };
  }
  if (input?.bounds?.min) return input.bounds;
  if (input?.positions?.length) return computeBounds(input.positions);
  const land = [], water = [];
  const include = (entry, matrices) => {
    if (!entry || entry.visible === false) return;
    const mesh = entry.mesh ?? entry, local = mesh.bounds ?? (mesh.positions ? computeBounds(mesh.positions) : null);
    if (!local || !Number.isFinite(local.min[0])) return;
    const list = excludeWater && (entry.layer ?? entry.material?.layer) === 'water' ? water : land;
    for (const m of matrices(entry)) {
      const { min, max } = m ? transformBounds(local, m) : local;
      list.push(...min, ...max);
    }
  };
  const placed = ({ pos, rot, scale, quat }) => mat4.fromTRS(pos, rot, scale, quat);
  for (const o of Array.isArray(input) ? input : input?.mesh ? [input] : input?.objects ?? []) include(o, () => [o.mesh ? entryTransform(o).matrix : null]);
  for (const s of input?.scatterLayers ?? []) include(s, ({ records }) => (Array.isArray(records) ? records : unpackCompactScatter(records)).map(placed));
  const corners = land.length ? land : water;
  if (corners.length) {
    const box = computeBounds(corners);
    return { ...box, radius: vec3.len(box.size) / 2 };
  }
  return { min: [-1, -1, -1], max: [1, 1, 1], center: [0, 0, 0], size: [2, 2, 2], radius: Math.sqrt(3) };
}

export class OrbitCameraController {
  /** `onWarning` gets what is wrong with the settings of the camera, instead of the console. */
  constructor(given = {}) {
    this._say = given?.onWarning ?? warnOnce;
    const opts = readPose(given, CONTROLS, 'camera', this._say);
    this.target = opts.target ? [...opts.target] : [0, 0, 0];
    this.desiredTarget = [...this.target];
    this.up = opts.up ? vec3.normalize(opts.up) : [0, 1, 0];

    this.yaw = opts.yaw ?? 0.65;
    this.pitch = clamp(opts.pitch ?? 0.35, -MAX_PITCH, MAX_PITCH);
    this.desiredYaw = this.yaw;
    this.desiredPitch = this.pitch;

    this.fovY = opts.fovY ?? ((opts.fovDeg ?? 45) * DEG2RAD);
    this.ortho = Boolean(opts.ortho);
    this.orthoHeight = opts.orthoHeight ?? null;
    this.near = opts.near ?? 0.05;
    this.far = opts.far ?? 1000;
    this.roll = opts.roll ?? 0;
    this.desiredRoll = this.roll;
    this.principalOffset = opts.principalOffset ? [opts.principalOffset[0], opts.principalOffset[1]] : [0, 0];
    this.desiredPrincipalOffset = [this.principalOffset[0], this.principalOffset[1]];
    this.minDistance = opts.minDistance ?? 0.08;
    this.maxDistance = opts.maxDistance ?? 2000;
    this.aspect = opts.aspect ?? (16 / 9);
    this.distance = this.desiredDistance = this._allow(opts.distance ?? 6.0);

    this.orbitSpeed = opts.orbitSpeed ?? 0.0065;
    this.panSpeed = opts.panSpeed ?? 1.0;
    this.zoomSpeed = opts.zoomSpeed ?? 0.0014;
    this.keyOrbitStep = opts.keyOrbitStep ?? 0.12;
    this.keyZoomFactor = opts.keyZoomFactor ?? 0.86;
    this.damping = opts.damping ?? 12.0; // exponential rate (1/s)
    this.enableAovHotkeys = opts.enableAovHotkeys !== false;

    // DOM binding state (initialize before lookAt so callbacks are safe)
    this._element = null;
    this._callbacks = {};
    this._pointers = new Map();
    this._lastPinchDist = 0;
    this._lastPinchMid = null;
    this._pointerDownPos = null;
    this._pointerMovedDist = 0;
    this._dragButton = -1;
    this._listeners = [];
    this._rect = null;
    this._rectObserver = null;
    this._dirty = true;

    this._explicitReducedMotion = typeof opts.reducedMotion === 'boolean' ? opts.reducedMotion : null;
    this._mediaReducedMotion = false;
    this._mediaQuery = null;
    this._onMediaChange = null;
    this._initReducedMotionWatcher();

    if (opts.eye) {
      this.lookAt(opts.eye, this.target, this.up, { immediate: true });
    }

    this.saveHome();
  }

  get reducedMotion() {
    return this._explicitReducedMotion !== null
      ? this._explicitReducedMotion
      : this._mediaReducedMotion;
  }

  setReducedMotion(flag) {
    this._explicitReducedMotion = flag === null || flag === undefined ? null : Boolean(flag);
    if (this.reducedMotion) {
      this._snapToDesired();
    }
  }

  _initReducedMotionWatcher() {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    try {
      const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
      this._mediaReducedMotion = Boolean(mq.matches);
      this._mediaQuery = mq;
      this._onMediaChange = (e) => {
        this._mediaReducedMotion = Boolean(e.matches);
        if (this.reducedMotion) this._snapToDesired();
      };
      if (typeof mq.addEventListener === 'function') {
        mq.addEventListener('change', this._onMediaChange);
      } else if (typeof mq.addListener === 'function') {
        mq.addListener(this._onMediaChange);
      }
    } catch { /* the page may not ask, for example in a sandboxed frame: then motion is not reduced */ }
  }

  _snapToDesired() {
    this.target[0] = this.desiredTarget[0];
    this.target[1] = this.desiredTarget[1];
    this.target[2] = this.desiredTarget[2];
    this.yaw = this.desiredYaw;
    this.pitch = this.desiredPitch;
    this.distance = this.desiredDistance;
    this.roll = this.desiredRoll;
    this.principalOffset[0] = this.desiredPrincipalOffset[0];
    this.principalOffset[1] = this.desiredPrincipalOffset[1];
    this._dirty = true;
  }

  saveHome() {
    this._home = {
      target: [...this.desiredTarget],
      up: [...this.up],
      yaw: this.desiredYaw,
      pitch: this.desiredPitch,
      distance: this.desiredDistance,
      fovY: this.fovY,
      ortho: this.ortho,
      orthoHeight: this.orthoHeight,
      near: this.near,
      far: this.far,
      roll: this.desiredRoll,
      principalOffset: [...this.desiredPrincipalOffset],
    };
  }

  reset(opts = {}) {
    this.desiredTarget = [...this._home.target];
    this.up = [...this._home.up];
    this.desiredYaw = this._turnTo(this._home.yaw, opts.immediate);
    this.desiredPitch = this._home.pitch;
    this.desiredDistance = this._home.distance;
    this.fovY = this._home.fovY;
    this.ortho = this._home.ortho;
    this.orthoHeight = this._home.orthoHeight;
    this.near = this._home.near;
    this.far = this._home.far;
    this.desiredRoll = this._home.roll;
    this.desiredPrincipalOffset = [...this._home.principalOffset];
    if (opts.immediate || this.reducedMotion) {
      this._snapToDesired();
    }
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  /** `yaw`, or the same direction some whole turns on, so that a smooth move takes the short way round. */
  _turnTo(yaw, immediate) { return immediate || this.reducedMotion ? yaw : yaw + 2 * Math.PI * Math.round((this.yaw - yaw) / (2 * Math.PI)); }

  /** A distance that the page asks for counts for more than the limits of the mouse wheel. */
  _allow(distance) {
    this.maxDistance = Math.max(this.maxDistance, distance);
    this.minDistance = Math.min(this.minDistance, Math.max(distance, 1e-3));
    return Math.max(distance, this.minDistance);
  }

  lookAt(from, to = this.target, upwards = this.up, opts = {}) {
    const { eye, target = this.target, up = this.up } = readPose({ eye: from, target: to, up: upwards }, POSE, 'lookAt', this._say);
    if (!eye) return;
    const t = [target[0], target[1], target[2]];
    const dx = eye[0] - t[0];
    const dy = eye[1] - t[1];
    const dz = eye[2] - t[2];
    if (!dx && !dy && !dz) { this._say(`lookAt: eye and target are the same place, [${t.join(', ')}]; the camera stays.`); return; }
    const dist = this._allow(Math.hypot(dx, dy, dz));
    const pitch = clamp(Math.atan2(dy, Math.hypot(dx, dz)), -MAX_PITCH, MAX_PITCH);
    const yaw = Math.atan2(dx, dz);

    this.up = vec3.normalize(up);
    this.desiredTarget = t;
    this.desiredDistance = dist;
    this.desiredYaw = this._turnTo(yaw, opts.immediate !== false);
    this.desiredPitch = pitch;

    if (opts.immediate !== false || this.reducedMotion) {
      this._snapToDesired();
    }
    if (opts.saveHome) this.saveHome();
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  setPose(pose = {}, opts = {}) {
    const p = readPose(pose, POSE, 'setCamera', this._say);
    readOptions(opts, { immediate: ANYTHING, saveHome: ANYTHING }, 'setCamera options', null, this._say);
    if (p.fovDeg || p.fovY) this.fovY = p.fovDeg ? p.fovDeg * DEG2RAD : p.fovY;
    if (p.ortho !== undefined) this.ortho = Boolean(p.ortho);
    if (pose?.orthoHeight === null) this.orthoHeight = null;
    else if (p.orthoHeight !== undefined) this.orthoHeight = p.orthoHeight;
    if (p.near) this.near = p.near;
    if (p.far) this.far = p.far;
    if (this.far <= this.near) {
      this._say(`setCamera: far ${this.far} must be beyond near ${this.near}; ${this.near * 1000} is used.`);
      this.far = this.near * 1000;
    }
    if (p.up) this.up = vec3.normalize(p.up);
    if (p.roll !== undefined) this.desiredRoll = p.roll;
    if (p.principalOffset !== undefined) {
      this.desiredPrincipalOffset = [p.principalOffset[0], p.principalOffset[1]];
    }

    if (p.eye) {
      this.lookAt(p.eye, p.target ?? this.desiredTarget, this.up, opts);
      return;
    }
    if (p.target) this.desiredTarget = [p.target[0], p.target[1], p.target[2]];
    if (p.yaw !== undefined) this.desiredYaw = p.yaw;
    if (p.pitch !== undefined) this.desiredPitch = clamp(p.pitch, -MAX_PITCH, MAX_PITCH);
    if (p.distance !== undefined) this.desiredDistance = this._allow(p.distance);
    if (opts.immediate !== false || this.reducedMotion) {
      this._snapToDesired();
    }
    if (opts.saveHome) this.saveHome();
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  /**
   * Automatically frame a bounding box/sphere or scene object list.
   */
  frameBounds(boundsInput, padding = 1.25, given = {}) {
    const opts = readOptions({ padding, ...given }, FRAMING, 'frame', null, this._say);
    const b = resolveBounds(boundsInput, { excludeWater: opts.includeWater !== true });
    if (boundsInput != null && !(Array.isArray(boundsInput) || FRAMED.some((k) => boundsInput[k]))) this._say('frame needs a scene, objects, a mesh or bounds { min, max }; the camera stays.');
    else if (![...b.center, b.radius].every(Number.isFinite)) this._say('frame: the bounds have a number that is not finite; the camera stays.');
    else this._fit(b, opts);
    return this.getCameraState(opts.aspect);
  }

  _fit(b, opts) {
    const radius = b.radius > 0 ? Math.max(b.radius, 1e-4) : 0.05;
    const aspect = opts.aspect ?? this.aspect;
    const halfV = this.fovY * 0.5;
    const halfH = Math.atan(Math.tan(halfV) * aspect);
    const limitingHalfFov = Math.min(halfV, halfH);
    const dist = (radius * (opts.padding ?? 1.25)) / Math.max(0.05, Math.sin(limitingHalfFov));

    this.desiredTarget = [b.center[0], b.center[1], b.center[2]];
    if (opts.yaw !== undefined) this.desiredYaw = opts.yaw;
    if (opts.pitch !== undefined) this.desiredPitch = clamp(opts.pitch, -MAX_PITCH, MAX_PITCH);
    this.minDistance = Math.min(this.minDistance, Math.max(0.01, radius * 0.05));
    this.maxDistance = Math.max(this.maxDistance, dist * 20 + radius * 10);
    this.desiredDistance = clamp(dist, this.minDistance, this.maxDistance);
    if (this.ortho && this.orthoHeight != null) this.orthoHeight = Math.max(1e-4, radius * 2 * (opts.padding ?? 1.25) / Math.min(1, aspect));
    this.near = Math.max(0.005, Math.min(0.25, dist * 0.002));
    this.far = Math.max(100, dist * 25 + radius * 16);

    if (!opts.animate || this.reducedMotion) {
      this._snapToDesired();
    }
    if (opts.saveHome !== false) {
      this.saveHome();
    }
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  orbit(deltaYaw, deltaPitch) {
    this.desiredYaw += deltaYaw;
    this.desiredPitch = clamp(this.desiredPitch + deltaPitch, -MAX_PITCH, MAX_PITCH);
    if (this.reducedMotion) this._snapToDesired();
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  zoom(factor) {
    this.desiredDistance = clamp(this.desiredDistance * factor, this.minDistance, this.maxDistance);
    if (this.ortho && this.orthoHeight != null) this.orthoHeight = Math.max(1e-4, this.orthoHeight * factor);
    if (this.reducedMotion) this._snapToDesired();
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  pan(dxNorm, dyNorm) {
    const eye = this._computeEye(this.desiredTarget, this.desiredYaw, this.desiredPitch, this.desiredDistance);
    const forward = vec3.normalize(vec3.sub(this.desiredTarget, eye));
    const effUp = this.desiredRoll ? applyCameraRoll(eye, this.desiredTarget, this.up, this.desiredRoll) : this.up;
    const right = vec3.normalize(vec3.cross(forward, effUp));
    const camUp = vec3.normalize(vec3.cross(right, forward));
    const spanY = this.ortho && this.orthoHeight > 0 ? this.orthoHeight : 2 * this.desiredDistance * Math.tan(this.fovY * 0.5);
    const spanX = spanY * this.aspect;
    const tx = -dxNorm * spanX * this.panSpeed;
    const ty = dyNorm * spanY * this.panSpeed;
    this.desiredTarget[0] += right[0] * tx + camUp[0] * ty;
    this.desiredTarget[1] += right[1] * tx + camUp[1] * ty;
    this.desiredTarget[2] += right[2] * tx + camUp[2] * ty;
    if (this.reducedMotion) this._snapToDesired();
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  /**
   * Advance smooth damping; returns true if the camera moved this frame.
   */
  update(dt = 1 / 60) {
    if (this.reducedMotion) {
      const moved = this._dirty;
      this._snapToDesired();
      this._dirty = false;
      return moved;
    }
    const clampedDt = clamp(dt, 0, 0.1);
    const alpha = 1 - Math.exp(-this.damping * clampedDt);
    let moved = this._dirty;

    const dyaw = this.desiredYaw - this.yaw;
    const dpitch = this.desiredPitch - this.pitch;
    const ddist = this.desiredDistance - this.distance;
    const dtx = this.desiredTarget[0] - this.target[0];
    const dty = this.desiredTarget[1] - this.target[1];
    const dtz = this.desiredTarget[2] - this.target[2];
    const droll = this.desiredRoll - this.roll;
    const dox = this.desiredPrincipalOffset[0] - this.principalOffset[0];
    const doy = this.desiredPrincipalOffset[1] - this.principalOffset[1];

    const eps = 1e-5;
    if (
      Math.abs(dyaw) > eps || Math.abs(dpitch) > eps || Math.abs(ddist) > eps ||
      Math.abs(dtx) > eps || Math.abs(dty) > eps || Math.abs(dtz) > eps ||
      Math.abs(droll) > eps || Math.abs(dox) > eps || Math.abs(doy) > eps
    ) {
      this.yaw += dyaw * alpha;
      this.pitch += dpitch * alpha;
      this.distance += ddist * alpha;
      this.target[0] += dtx * alpha;
      this.target[1] += dty * alpha;
      this.target[2] += dtz * alpha;
      this.roll += droll * alpha;
      this.principalOffset[0] += dox * alpha;
      this.principalOffset[1] += doy * alpha;
      moved = true;
    } else {
      this._snapToDesired();
    }
    this._dirty = false;
    return moved;
  }

  _computeEye(target, yaw, pitch, distance) {
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const sy = Math.sin(yaw);
    const cy = Math.cos(yaw);
    return [
      target[0] + distance * cp * sy,
      target[1] + distance * sp,
      target[2] + distance * cp * cy,
    ];
  }

  getCameraState(aspect = this.aspect) {
    const a = Number.isFinite(aspect) && aspect > 0 ? aspect : this.aspect;
    this.aspect = a;
    const eye = this._computeEye(this.target, this.yaw, this.pitch, this.distance);
    const target = [this.target[0], this.target[1], this.target[2]];
    const baseUp = [this.up[0], this.up[1], this.up[2]];
    const roll = this.roll;
    const up = roll ? applyCameraRoll(eye, target, baseUp, roll) : baseUp;
    const principalOffset = [this.principalOffset[0], this.principalOffset[1]];
    const forward = vec3.normalize(vec3.sub(target, eye));
    const right = vec3.normalize(vec3.cross(forward, up));

    const view = mat4.lookAt(eye, target, up);
    const orthoH = this.orthoHeight > 0 ? this.orthoHeight : 2 * this.distance * Math.tan(this.fovY * 0.5);
    let projReversedZ, projGL;
    if (this.ortho) {
      const halfH = orthoH * 0.5, halfW = halfH * a;
      projReversedZ = mat4.ortho01(-halfW, halfW, -halfH, halfH, this.far, this.near);
      projGL = mat4.orthoGL(-halfW, halfW, -halfH, halfH, this.near, this.far);
    } else {
      projReversedZ = mat4.perspectiveReversedZ(this.fovY, a, this.near, this.far, undefined, principalOffset);
      projGL = mat4.perspectiveGL(this.fovY, a, this.near, this.far, undefined, principalOffset);
    }
    const viewProjReversedZ = mat4.multiply(projReversedZ, view);
    const viewProjGL = mat4.multiply(projGL, view);

    const state = {
      eye,
      target,
      up,
      forward,
      right,
      yaw: this.yaw,
      pitch: this.pitch,
      distance: this.distance,
      fovY: this.fovY,
      aspect: a,
      near: this.near,
      far: this.far,
      principalOffset,
      roll,
      view,
      projReversedZ,
      projGL,
      viewProjReversedZ,
      viewProjGL,
    };
    return Object.defineProperties(state, {
      ortho: { value: Boolean(this.ortho), enumerable: false },
      orthoHeight: { value: this.ortho ? orthoH : null, enumerable: false },
    });
  }

  /** Alias for `getCameraState()` preserving full camera state including `principalOffset` and `roll`. */
  getState(aspect = this.aspect) {
    return this.getCameraState(aspect);
  }

  /** Alias for `setPose()` restoring full camera state including `principalOffset` and `roll`. */
  setState(state = {}, opts = {}) {
    return this.setPose(state, opts);
  }

  /**
   * Attach pointer, wheel, touch, and keyboard listeners to a DOM element (typically canvas).
   */
  attach(element, callbacks = {}) {
    this.detach();
    if (!element || typeof element.addEventListener !== 'function') return;
    this._element = element;
    this._callbacks = callbacks;

    if (element.style) {
      element.style.touchAction = 'none';
    }
    if (element.getAttribute && element.getAttribute('tabindex') === null) {
      element.setAttribute('tabindex', '0');
    }

    const add = (target, type, fn, options) => {
      target.addEventListener(type, fn, options);
      this._listeners.push({ target, type, fn, options });
    };
    const invalidateRect = () => { this._rect = null; };
    if (typeof ResizeObserver !== 'undefined') {
      this._rectObserver = new ResizeObserver(invalidateRect);
      this._rectObserver.observe(element);
    }
    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      add(window, 'resize', invalidateRect);
    }

    add(element, 'contextmenu', (e) => e.preventDefault());

    add(element, 'pointerdown', (e) => {
      this._rect = element.getBoundingClientRect?.() ?? null;
      if (typeof element.focus === 'function') {
        element.focus({ preventScroll: true });
      }
      if (typeof element.setPointerCapture === 'function') {
        try { element.setPointerCapture(e.pointerId); } catch { /* the pointer is gone already, or was made by a script */ }
      }
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });
      if (this._pointers.size === 1) {
        this._dragButton = e.button;
        this._pointerDownPos = { x: e.clientX, y: e.clientY };
        this._pointerMovedDist = 0;
      } else if (this._pointers.size === 2) {
        const pts = [...this._pointers.values()];
        this._lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        this._lastPinchMid = { x: (pts[0].x + pts[1].x) * 0.5, y: (pts[0].y + pts[1].y) * 0.5 };
        this._pointerMovedDist = 999; // suppress click pick on pinch
      }
    });

    add(element, 'pointermove', (e) => {
      const prev = this._pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      prev.x = e.clientX;
      prev.y = e.clientY;
      this._pointerMovedDist += Math.hypot(dx, dy);

      const rect = this._getRect() ?? { width: 800, height: 600 };
      const w = Math.max(1, rect.width);
      const h = Math.max(1, rect.height);

      if (this._pointers.size === 1) {
        if (this._pointerMovedDist >= 2) this._callbacks.onUserInput?.(this);
        const isPan = this._dragButton === 2 || this._dragButton === 1 || (this._dragButton === 0 && e.shiftKey);
        if (isPan) {
          this.pan(dx / w, dy / h);
        } else if (this._dragButton === 0) {
          this.orbit(-dx * this.orbitSpeed, dy * this.orbitSpeed);
        }
      } else if (this._pointers.size >= 2) {
        this._callbacks.onUserInput?.(this);
        const pts = [...this._pointers.values()];
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        const mid = { x: (pts[0].x + pts[1].x) * 0.5, y: (pts[0].y + pts[1].y) * 0.5 };
        if (this._lastPinchDist > 1 && dist > 1) {
          this.zoom(this._lastPinchDist / dist);
        }
        if (this._lastPinchMid) {
          this.pan((mid.x - this._lastPinchMid.x) / w, (mid.y - this._lastPinchMid.y) / h);
        }
        this._lastPinchDist = dist;
        this._lastPinchMid = mid;
      }
    });

    const onPointerEnd = (e) => {
      const wasSingleClick =
        this._pointers.size === 1 &&
        this._dragButton === 0 &&
        this._pointerDownPos &&
        this._pointerMovedDist < 6;

      this._pointers.delete(e.pointerId);
      if (this._pointers.size < 2) {
        this._lastPinchDist = 0;
        this._lastPinchMid = null;
      }
      if (this._pointers.size === 0) {
        this._dragButton = -1;
        this._pointerDownPos = null;
      }

      if (wasSingleClick && e.type === 'pointerup' && typeof this._callbacks.onClick === 'function') {
        const rect = this._getRect() ?? { left: 0, top: 0, width: 1, height: 1 };
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        this._callbacks.onClick({ x, y, width: rect.width, height: rect.height, event: e });
      }
    };

    add(element, 'pointerup', onPointerEnd);
    add(element, 'pointercancel', onPointerEnd);

    add(element, 'wheel', (e) => {
      e.preventDefault();
      this._callbacks.onUserInput?.(this);
      // Normalize deltaMode (0: pixels, 1: lines, 2: pages)
      let delta = e.deltaY;
      if (e.deltaMode === 1) delta *= 24;
      else if (e.deltaMode === 2) delta *= 300;
      const factor = Math.exp(clamp(delta, -400, 400) * this.zoomSpeed);
      this.zoom(factor);
    }, { passive: false });

    add(element, 'keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      let handled = true;
      switch (e.key) {
        case 'ArrowLeft':
          this._callbacks.onUserInput?.(this);
          if (e.shiftKey) this.pan(-0.06, 0);
          else this.orbit(-this.keyOrbitStep, 0);
          break;
        case 'ArrowRight':
          this._callbacks.onUserInput?.(this);
          if (e.shiftKey) this.pan(0.06, 0);
          else this.orbit(this.keyOrbitStep, 0);
          break;
        case 'ArrowUp':
          this._callbacks.onUserInput?.(this);
          if (e.shiftKey) this.pan(0, 0.06);
          else this.orbit(0, this.keyOrbitStep);
          break;
        case 'ArrowDown':
          this._callbacks.onUserInput?.(this);
          if (e.shiftKey) this.pan(0, -0.06);
          else this.orbit(0, -this.keyOrbitStep);
          break;
        case '+':
        case '=':
          this._callbacks.onUserInput?.(this);
          this.zoom(this.keyZoomFactor);
          break;
        case '-':
        case '_':
          this._callbacks.onUserInput?.(this);
          this.zoom(1 / this.keyZoomFactor);
          break;
        case 'r':
        case 'R':
          this._callbacks.onUserInput?.(this);
          this.reset();
          break;
        default:
          if (this.enableAovHotkeys && e.key >= '0' && e.key <= '7') {
            const idx = Number(e.key);
            const mode = AOV_HOTKEY_MODES[idx];
            if (mode) this._callbacks.onAovHotkey?.(mode, idx);
          } else {
            handled = false;
          }
      }
      if (handled) e.preventDefault();
    });
  }

  _getRect() {
    if (!this._rect && this._element?.getBoundingClientRect) {
      this._rect = this._element.getBoundingClientRect();
    }
    return this._rect;
  }

  detach() {
    this._rectObserver?.disconnect();
    this._rectObserver = null;
    this._rect = null;
    for (const { target, type, fn, options } of this._listeners) {
      target.removeEventListener(type, fn, options);
    }
    this._listeners = [];
    this._pointers.clear();
    this._element = null;
    this._callbacks = {};
  }

  dispose() {
    this.detach();
    if (this._mediaQuery && this._onMediaChange) {
      if (typeof this._mediaQuery.removeEventListener === 'function') {
        this._mediaQuery.removeEventListener('change', this._onMediaChange);
      } else if (typeof this._mediaQuery.removeListener === 'function') {
        this._mediaQuery.removeListener(this._onMediaChange);
      }
      this._mediaQuery = null;
      this._onMediaChange = null;
    }
  }
}
