// Which part of the world the sun's shadow maps cover. WebGPU draws two maps, WebGL 2 only the wide one, from the same numbers.
import { clamp, mat4, vec3 } from '../core/index.mjs';

/** The ball around what casts a shadow: `box` is `LiveScene.shadowBox()`, `more` are functions that return `{ center, radius }` or null. */
export function shadowSphere(box, more = []) {
  const lo = [...box.lo], hi = [...box.hi];
  for (const getBounds of more) {
    const b = getBounds();
    if (b && b.radius > 0) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], b.center[k] - b.radius); hi[k] = Math.max(hi[k], b.center[k] + b.radius); }
  }
  if (!(lo[0] <= hi[0])) return { center: [0, 0, 0], radius: 30 };
  return { center: [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2), radius: Math.max(0.05, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2) };
}

/**
 * A sharp area near what the camera looks at, and a wide one over the scene or, when that is large, over the view. Each is
 * `{ center, radius, back, near, far }`, the last three for the sun's own camera. `ahead` is how far in front of the eye the sharp one is.
 */
export function sunAreas({ center, radius }, eye, target, shadowRange = 0) {
  const ahead = vec3.normalize(vec3.sub(target, eye)), along = (t) => [0, 1, 2].map((k) => eye[k] + ahead[k] * t), distance = Math.max(0.2, vec3.dist(eye, target));
  // `full` reaches all that casts a shadow and what the camera looks at. `most` is how far the wide map may reach before it gets
  // too coarse for this distance. Between one and two times that, its centre moves from the scene to the view.
  const full = Math.max(radius * 1.15, vec3.dist(center, target) + Math.max(distance * 0.55, 4));
  const most = shadowRange > 0 ? Math.max(0.08, shadowRange * 1.4) : clamp(distance * 1.85, 70, 180), wide = shadowRange > 0 ? most : Math.min(full, most);
  const sharp = Math.min(wide * 0.5, shadowRange > 0 ? shadowRange * 0.5 : clamp(distance * 0.6, 10, 38));
  const focus = Math.min(distance, wide * 0.65, Math.max(sharp * 0.72, distance - sharp * 0.35));
  const back0 = Math.max(wide * 2.5, sharp * 4.5), back1 = Math.max(wide * 2.6, Math.min(Math.max(0.08, radius) * 1.5, 450));
  return [
    { center: along(focus), radius: sharp, ahead: focus, back: back0, near: Math.max(0.02, back0 * 0.04), far: back0 * 2.25 },
    { center: vec3.lerp(center, along(Math.min(distance, wide * 0.65)), clamp(full / most - 1, 0, 1)), radius: wide, back: back1, near: Math.max(0.05, back1 * 0.05), far: back1 * 2.5 },
  ];
}

const VIEW = /* @__PURE__ */ new Float32Array(16), PROJECTION = /* @__PURE__ */ new Float32Array(16);

/** The matrix of one sun shadow map of `size` pixels, moved in whole pixels so that edges do not shimmer. `ortho` is the projection the API wants. */
export function sunMatrix({ center, radius, back, near, far }, sun, size, ortho, out = new Float32Array(16)) {
  mat4.lookAt([0, 1, 2].map((k) => center[k] + sun[k] * back), center, Math.abs(sun[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0], VIEW);
  mat4.multiply(ortho(-radius, radius, -radius, radius, near, far, PROJECTION), VIEW, out);
  for (const k of [12, 13]) out[k] = Math.round((out[k] * size) / 2) / (size / 2);
  return out;
}
