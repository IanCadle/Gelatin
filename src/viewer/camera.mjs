// @gelatin/engine/viewer/camera — Smooth OrbitCameraController with mouse/touch/keyboard accessibility,
// prefers-reduced-motion support, automatic bounds framing, and dual WebGPU Reversed-Z / WebGL 2 matrices.

import { mat4, vec3, computeBounds, transformBounds } from '../core/index.mjs';

export const AOV_HOTKEY_MODES = [
  'beauty',
  'albedo',
  'normal',
  'roughness',
  'curvature',
  'cavity',
  'depth',
  'pickId',
];

const DEG2RAD = Math.PI / 180;
const MAX_PITCH = Math.PI * 0.5 - 0.02;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Extract 6 inward-facing normalized frustum planes [nx, ny, nz, d]
 * from a column-major OpenGL clip-space matrix (NDC x,y,z in [-1, 1]).
 * A point p is inside when dot(n, p) + d >= 0 for all planes.
 */
export function extractFrustumPlanes(m) {
  const planes = [
    // Left:   row3 + row0
    [m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]],
    // Right:  row3 - row0
    [m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]],
    // Bottom: row3 + row1
    [m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]],
    // Top:    row3 - row1
    [m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]],
    // Near:   row3 + row2
    [m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]],
    // Far:    row3 - row2
    [m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]],
  ];
  for (let i = 0; i < 6; i++) {
    const p = planes[i];
    const len = Math.hypot(p[0], p[1], p[2]);
    if (len > 1e-8) {
      p[0] /= len;
      p[1] /= len;
      p[2] /= len;
      p[3] /= len;
    }
  }
  return planes;
}

/**
 * Compute aggregate world-space AABB and bounding sphere for a scene, object list, or bounds object.
 * When `opts.excludeWater` is true, `layer === 'water'` objects are excluded if non-water bounds exist (DOC-10).
 */
export function resolveBounds(input, opts = {}) {
  if (!input) {
    return { min: [-1, -1, -1], max: [1, 1, 1], center: [0, 0, 0], size: [2, 2, 2], radius: Math.sqrt(3) };
  }
  if (input.min && input.max && input.center && typeof input.radius === 'number') {
    return input;
  }
  if (input.bounds && input.bounds.min && input.bounds.max) {
    return resolveBounds(input.bounds, opts);
  }
  if (input.positions && input.positions.length) {
    return computeBounds(input.positions);
  }
  const objects = Array.isArray(input) ? input : (input.objects ?? input.nodes ?? []);
  const excludeWater = Boolean(opts?.excludeWater);

  const accumulate = (skipWater) => {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    const includeBounds = (b) => {
      if (!b || !b.min || !b.max) return;
      if (!Number.isFinite(b.min[0])) return;
      if (b.min[0] < minX) minX = b.min[0];
      if (b.min[1] < minY) minY = b.min[1];
      if (b.min[2] < minZ) minZ = b.min[2];
      if (b.max[0] > maxX) maxX = b.max[0];
      if (b.max[1] > maxY) maxY = b.max[1];
      if (b.max[2] > maxZ) maxZ = b.max[2];
    };

    for (let i = 0; i < objects.length; i++) {
      const obj = objects[i];
      if (!obj || obj.visible === false) continue;
      const isWater = obj.layer === 'water' || obj.material?.layer === 'water' || obj.material?.kind === 'water';
      if (skipWater && isWater) continue;
      const mesh = obj.mesh ?? obj;
      let b = obj.worldBounds ?? null;
      if (!b) {
        const localBounds = mesh.bounds ?? (mesh.positions ? computeBounds(mesh.positions) : null);
        if (!localBounds) continue;
        const m = obj.matrix ?? (obj.transform
          ? mat4.fromTRS(obj.transform.pos, obj.transform.rot, obj.transform.scale, obj.transform.quat)
          : null);
        b = m ? transformBounds(localBounds, m) : localBounds;
      }
      includeBounds(b);
    }

    // Also include scatter layers if present
    const scatters = !Array.isArray(input) ? (input.scatterLayers ?? input.scatter ?? input.scatters ?? input.foliage) : null;
    if (Array.isArray(scatters)) {
      for (const sc of scatters) {
        if (!sc || sc.visible === false) continue;
        if (sc.bounds) includeBounds(sc.bounds);
      }
    }

    if (!Number.isFinite(minX)) return null;
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const sx = maxX - minX;
    const sy = maxY - minY;
    const sz = maxZ - minZ;
    return {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      center: [cx, cy, cz],
      size: [sx, sy, sz],
      radius: Math.hypot(sx * 0.5, sy * 0.5, sz * 0.5),
    };
  };

  // Prefer non-water bounds when excludeWater is requested; fall back to full bounds for water-only scenes
  const res = excludeWater ? (accumulate(true) ?? accumulate(false)) : accumulate(false);
  return res ?? { min: [-1, -1, -1], max: [1, 1, 1], center: [0, 0, 0], size: [2, 2, 2], radius: Math.sqrt(3) };
}

export class OrbitCameraController {
  constructor(opts = {}) {
    this.target = opts.target ? [...opts.target] : [0, 0, 0];
    this.desiredTarget = [...this.target];
    this.up = opts.up ? vec3.normalize(opts.up) : [0, 1, 0];

    this.yaw = opts.yaw ?? 0.65;
    this.pitch = clamp(opts.pitch ?? 0.35, -MAX_PITCH, MAX_PITCH);
    this.distance = Math.max(0.05, opts.distance ?? 6.0);

    this.desiredYaw = this.yaw;
    this.desiredPitch = this.pitch;
    this.desiredDistance = this.distance;

    this.fovY = opts.fovY ?? ((opts.fovDeg ?? 45) * DEG2RAD);
    this.near = opts.near ?? 0.05;
    this.far = opts.far ?? 1000;
    this.minDistance = opts.minDistance ?? 0.08;
    this.maxDistance = opts.maxDistance ?? 2000;
    this.aspect = opts.aspect ?? (16 / 9);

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
    this._dirty = true;

    this._explicitReducedMotion = typeof opts.reducedMotion === 'boolean' ? opts.reducedMotion : null;
    this._mediaReducedMotion = false;
    this._mediaQuery = null;
    this._onMediaChange = null;
    this._initReducedMotionWatcher();

    if (opts.eye) {
      this.lookAt(opts.eye, this.target, this.up, { immediate: true });
    }

    this._home = {
      target: [...this.target],
      yaw: this.yaw,
      pitch: this.pitch,
      distance: this.distance,
      fovY: this.fovY,
      near: this.near,
      far: this.far,
    };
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
    } catch {
      // Ignore in restricted environments
    }
  }

  _snapToDesired() {
    this.target[0] = this.desiredTarget[0];
    this.target[1] = this.desiredTarget[1];
    this.target[2] = this.desiredTarget[2];
    this.yaw = this.desiredYaw;
    this.pitch = this.desiredPitch;
    this.distance = this.desiredDistance;
    this._dirty = true;
  }

  saveHome() {
    this._home = {
      target: [...this.desiredTarget],
      yaw: this.desiredYaw,
      pitch: this.desiredPitch,
      distance: this.desiredDistance,
      fovY: this.fovY,
      near: this.near,
      far: this.far,
    };
  }

  reset(opts = {}) {
    this.desiredTarget = [...this._home.target];
    this.desiredYaw = this._home.yaw;
    this.desiredPitch = this._home.pitch;
    this.desiredDistance = this._home.distance;
    this.fovY = this._home.fovY;
    this.near = this._home.near;
    this.far = this._home.far;
    if (opts.immediate || this.reducedMotion) {
      this._snapToDesired();
    }
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  lookAt(eye, target = this.target, up = this.up, opts = {}) {
    const t = [target[0], target[1], target[2]];
    const dx = eye[0] - t[0];
    const dy = eye[1] - t[1];
    const dz = eye[2] - t[2];
    const dist = Math.max(this.minDistance, Math.hypot(dx, dy, dz));
    const pitch = clamp(Math.asin(clamp(dy / dist, -1, 1)), -MAX_PITCH, MAX_PITCH);
    const yaw = Math.atan2(dx, dz);

    this.up = vec3.normalize(up);
    this.desiredTarget = t;
    this.desiredDistance = clamp(dist, this.minDistance, this.maxDistance);
    this.desiredYaw = yaw;
    this.desiredPitch = pitch;

    if (opts.immediate !== false || this.reducedMotion) {
      this._snapToDesired();
    }
    if (opts.saveHome) this.saveHome();
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  setPose(pose = {}, opts = {}) {
    if (typeof pose.fovY === 'number') this.fovY = clamp(pose.fovY, 0.1, Math.PI - 0.1);
    if (typeof pose.fovDeg === 'number') this.fovY = clamp(pose.fovDeg * DEG2RAD, 0.1, Math.PI - 0.1);
    if (typeof pose.near === 'number') this.near = Math.max(1e-4, pose.near);
    if (typeof pose.far === 'number') this.far = Math.max(this.near + 0.1, pose.far);
    if (pose.up) this.up = vec3.normalize(pose.up);

    if (pose.eye) {
      this.lookAt(pose.eye, pose.target ?? this.desiredTarget, this.up, opts);
      return;
    }
    if (pose.target) {
      this.desiredTarget = [pose.target[0], pose.target[1], pose.target[2]];
    }
    if (typeof pose.yaw === 'number') this.desiredYaw = pose.yaw;
    if (typeof pose.pitch === 'number') this.desiredPitch = clamp(pose.pitch, -MAX_PITCH, MAX_PITCH);
    if (typeof pose.distance === 'number') {
      this.desiredDistance = clamp(pose.distance, this.minDistance, this.maxDistance);
    }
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
  frameBounds(boundsInput, padding = 1.25, opts = {}) {
    const b = resolveBounds(boundsInput, { excludeWater: opts.includeWater !== true });
    const radius = Math.max(b.radius || 0, 0.05);
    const aspect = Math.max(0.1, opts.aspect ?? this.aspect);
    const halfV = this.fovY * 0.5;
    const halfH = Math.atan(Math.tan(halfV) * aspect);
    const limitingHalfFov = Math.min(halfV, halfH);
    const dist = (radius * padding) / Math.max(0.05, Math.sin(limitingHalfFov));

    this.desiredTarget = [b.center[0], b.center[1], b.center[2]];
    if (typeof opts.yaw === 'number') this.desiredYaw = opts.yaw;
    if (typeof opts.pitch === 'number') this.desiredPitch = clamp(opts.pitch, -MAX_PITCH, MAX_PITCH);
    this.minDistance = Math.min(this.minDistance, Math.max(0.01, radius * 0.05));
    this.maxDistance = Math.max(this.maxDistance, dist * 20 + radius * 10);
    this.desiredDistance = clamp(dist, this.minDistance, this.maxDistance);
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
    return this.getCameraState(aspect);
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
    if (this.reducedMotion) this._snapToDesired();
    this._dirty = true;
    this._callbacks.onChange?.(this);
  }

  pan(dxNorm, dyNorm) {
    const eye = this._computeEye(this.desiredTarget, this.desiredYaw, this.desiredPitch, this.desiredDistance);
    const forward = vec3.normalize(vec3.sub(this.desiredTarget, eye));
    const right = vec3.normalize(vec3.cross(forward, this.up));
    const camUp = vec3.normalize(vec3.cross(right, forward));
    const spanY = 2 * this.desiredDistance * Math.tan(this.fovY * 0.5);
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

    const eps = 1e-5;
    if (
      Math.abs(dyaw) > eps || Math.abs(dpitch) > eps || Math.abs(ddist) > eps ||
      Math.abs(dtx) > eps || Math.abs(dty) > eps || Math.abs(dtz) > eps
    ) {
      this.yaw += dyaw * alpha;
      this.pitch += dpitch * alpha;
      this.distance += ddist * alpha;
      this.target[0] += dtx * alpha;
      this.target[1] += dty * alpha;
      this.target[2] += dtz * alpha;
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
    const up = [this.up[0], this.up[1], this.up[2]];
    const forward = vec3.normalize(vec3.sub(target, eye));
    const right = vec3.normalize(vec3.cross(forward, up));

    const view = mat4.lookAt(eye, target, up);
    const projReversedZ = mat4.perspectiveReversedZ(this.fovY, a, this.near, this.far);
    const projGL = mat4.perspectiveGL(this.fovY, a, this.near, this.far);
    const viewProjReversedZ = mat4.multiply(projReversedZ, view);
    const viewProjGL = mat4.multiply(projGL, view);
    const frustumPlanes = extractFrustumPlanes(viewProjGL);

    return {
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
      view,
      projReversedZ,
      projGL,
      viewProjReversedZ,
      viewProjGL,
      frustumPlanes,
    };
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

    add(element, 'contextmenu', (e) => e.preventDefault());

    add(element, 'pointerdown', (e) => {
      if (typeof element.focus === 'function') {
        try { element.focus({ preventScroll: true }); } catch { /* ignore */ }
      }
      if (typeof element.setPointerCapture === 'function') {
        try { element.setPointerCapture(e.pointerId); } catch { /* ignore */ }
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

      const rect = element.getBoundingClientRect?.() ?? { width: 800, height: 600 };
      const w = Math.max(1, rect.width);
      const h = Math.max(1, rect.height);

      if (this._pointers.size === 1) {
        const isPan = this._dragButton === 2 || this._dragButton === 1 || (this._dragButton === 0 && e.shiftKey);
        if (isPan) {
          this.pan(dx / w, dy / h);
        } else if (this._dragButton === 0) {
          this.orbit(-dx * this.orbitSpeed, dy * this.orbitSpeed);
        }
      } else if (this._pointers.size >= 2) {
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
        const rect = element.getBoundingClientRect?.() ?? { left: 0, top: 0, width: 1, height: 1 };
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        this._callbacks.onClick({ x, y, width: rect.width, height: rect.height, event: e });
      }
    };

    add(element, 'pointerup', onPointerEnd);
    add(element, 'pointercancel', onPointerEnd);

    add(element, 'wheel', (e) => {
      e.preventDefault();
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
          if (e.shiftKey) this.pan(-0.06, 0);
          else this.orbit(-this.keyOrbitStep, 0);
          break;
        case 'ArrowRight':
          if (e.shiftKey) this.pan(0.06, 0);
          else this.orbit(this.keyOrbitStep, 0);
          break;
        case 'ArrowUp':
          if (e.shiftKey) this.pan(0, 0.06);
          else this.orbit(0, this.keyOrbitStep);
          break;
        case 'ArrowDown':
          if (e.shiftKey) this.pan(0, -0.06);
          else this.orbit(0, -this.keyOrbitStep);
          break;
        case '+':
        case '=':
          this.zoom(this.keyZoomFactor);
          break;
        case '-':
        case '_':
          this.zoom(1 / this.keyZoomFactor);
          break;
        case 'r':
        case 'R':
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

  detach() {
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
