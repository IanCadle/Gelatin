// The two cascades of sun shadows: where each sits and the matrix that draws into it.
// Adaptive single-cascade fast path skips Cascade 1 when all shadow casters fit tightly inside one crisp frustum.
// (Extended 8x8 ClipmapDirtyGrid & Dynamic 2D LocalShadowAtlas live in lazy shadow-light-grid.mjs to keep the boot bundle lean.)
import { clamp, mat4, warnOnce } from '../core/index.mjs';

export const MAX_SUN_CASCADES = 4;

/** Validate and normalize `sunCascades` (`2 | 3 | 4`, default `2` in 1.x). */
export function normalizeSunCascades(value) {
  if (value === undefined || value === null) return 2;
  const n = Number(value);
  if (n === 2 || n === 3 || n === 4) return n;
  const clamped = Number.isFinite(n) ? clamp(Math.round(n), 2, 4) : 2;
  warnOnce(`sunCascades must be 2, 3, or 4 (got ${JSON.stringify(value)}); using ${clamped}.`);
  return clamped;
}

/** The ball around what casts a shadow: `box` is `LiveScene.shadowBox()`, `more` are functions that return `{ center, radius }` or null. */
export function shadowSphere(box, more = []) {
  let lo0 = box.lo[0], lo1 = box.lo[1], lo2 = box.lo[2];
  let hi0 = box.hi[0], hi1 = box.hi[1], hi2 = box.hi[2];
  for (const getBounds of more) {
    const b = getBounds();
    if (b && b.radius > 0) {
      const c = b.center, r = b.radius;
      if (c[0] - r < lo0) lo0 = c[0] - r; if (c[0] + r > hi0) hi0 = c[0] + r;
      if (c[1] - r < lo1) lo1 = c[1] - r; if (c[1] + r > hi1) hi1 = c[1] + r;
      if (c[2] - r < lo2) lo2 = c[2] - r; if (c[2] + r > hi2) hi2 = c[2] + r;
    }
  }
  if (!(lo0 <= hi0)) return { center: [0, 0, 0], radius: 30 };
  return {
    center: [(lo0 + hi0) * 0.5, (lo1 + hi1) * 0.5, (lo2 + hi2) * 0.5],
    radius: Math.max(0.05, Math.hypot(hi0 - lo0, hi1 - lo1, hi2 - lo2) * 0.5),
  };
}

/**
 * A sharp area near what the camera looks at, and a wide one over the scene or, when that is large, over the view. Each is
 * `{ center, radius, back, near, far }`, the last three for the sun's own camera. `ahead` is how far in front of the eye the sharp one is.
 * When all shadow casters fit tightly inside one crisp frustum (`shadowRange === 0`), returns `singleCascade: true` so Cascade 1 is skipped!
 */
export function sunAreas({ center, radius }, eye, target, shadowRange = 0, opts = null) {
  const dx = target[0] - eye[0], dy = target[1] - eye[1], dz = target[2] - eye[2];
  const rawDist = Math.hypot(dx, dy, dz);
  const invD = rawDist > 1e-8 ? 1 / rawDist : 0;
  const ax = dx * invD, ay = dy * invD, az = dz * invD;
  const distance = Math.max(0.2, rawDist);
  const distCT = Math.hypot(center[0] - target[0], center[1] - target[1], center[2] - target[2]);
  const full = Math.max(radius * 1.15, distCT + Math.max(distance * 0.55, 4));
  const most = shadowRange > 0 ? Math.max(0.08, shadowRange * 1.4) : clamp(distance * 1.85, 70, 180);
  const wide = shadowRange > 0 ? most : Math.min(full, most);

  const sharp = Math.min(wide * 0.5, shadowRange > 0 ? shadowRange * 0.5 : clamp(distance * 0.6, 10, 38));
  const focus = Math.min(distance, wide * 0.65, Math.max(sharp * 0.72, distance - sharp * 0.35));
  const wideFocus = Math.min(distance, wide * 0.65);
  const tLerp = clamp(full / most - 1, 0, 1);
  const wfX = eye[0] + ax * wideFocus, wfY = eye[1] + ay * wideFocus, wfZ = eye[2] + az * wideFocus;
  const back0 = Math.max(wide * 2.5, sharp * 4.5);
  const back1 = Math.max(wide * 2.6, Math.min(Math.max(0.08, radius) * 1.5, 450));
  const wideArea = {
    center: [center[0] + (wfX - center[0]) * tLerp, center[1] + (wfY - center[1]) * tLerp, center[2] + (wfZ - center[2]) * tLerp],
    radius: wide, back: back1, near: Math.max(0.05, back1 * 0.05), far: back1 * 2.5, singleCascade: false,
  };

  // Adaptive single-cascade CSM: in ortho sun space, every shadow cast by objects inside `{ center, radius }`
  // projects inside that exact radius circle. When all casters fit tightly inside one high-density cascade,
  // Cascade 0 encloses 100% of casters directly (sharper on hero/arena scenes, 2x fewer shadow passes & PCF taps!),
  // while `wideArea` ([1]) remains strictly C0-continuous for `_shadowArea` queries.
  const tightR = Math.max(radius * 1.15, 0.5);
  const maxSingle = opts?.isTbdr ? 54 : 46;
  if (shadowRange === 0 && radius > 0 && tightR <= Math.min(most, clamp(distance * 1.15, 18, maxSingle))) {
    const backS = Math.max(wide * 2.5, tightR * 4.0);
    return [
      { center: [center[0], center[1], center[2]], radius: tightR, ahead: distance, back: backS, near: Math.max(0.02, backS * 0.04), far: backS * 2.5, singleCascade: true },
      wideArea,
    ];
  }

  const count = opts?.cascades > 2 ? normalizeSunCascades(opts.cascades) : 2;
  if (count === 2) {
    return [
      {
        center: [eye[0] + ax * focus, eye[1] + ay * focus, eye[2] + az * focus],
        radius: sharp, ahead: focus, back: back0, near: Math.max(0.02, back0 * 0.04), far: back0 * 2.25,
        split: focus + sharp * 0.85, fade: sharp * 0.3, singleCascade: false,
      },
      wideArea,
    ];
  }

  // Geometric progression across 3 or 4 automatic cascades with guaranteed overlap and non-overlapping smooth-join bands.
  const r0 = Math.max(0.05, Math.min(sharp, wide / Math.pow(1.6, count - 1)));
  const ahead0 = Math.min(distance, wide * 0.65, Math.max(r0 * 0.72, distance - r0 * 0.35));
  const ratio = Math.pow(Math.max(wide / r0, 1.01), 1 / (count - 1));
  const areas = [];
  for (let k = 0; k < count - 1; k++) {
    const rk = k === 0 ? r0 : r0 * Math.pow(ratio, k);
    let aheadk = ahead0;
    if (k > 0) {
      const prev = areas[k - 1];
      const prevStart = prev.split - prev.fade;
      const maxAhead = wideFocus + (wide - rk) * 0.85;
      aheadk = Math.max(prev.ahead, Math.min(maxAhead, prevStart + rk * 0.65));
    }
    const backk = Math.max(wide * 2.5, rk * 4.5);
    const splitk = aheadk + rk * 0.85;
    const fadek = k > 0 ? Math.min(rk * 0.3, Math.max(0.01, (splitk - areas[k - 1].split) * 0.85)) : rk * 0.3;
    areas.push({
      center: [eye[0] + ax * aheadk, eye[1] + ay * aheadk, eye[2] + az * aheadk],
      radius: rk, ahead: aheadk, back: backk, near: Math.max(0.02, backk * 0.04), far: backk * 2.25,
      split: splitk, fade: fadek, singleCascade: false,
    });
  }
  areas.push(wideArea);
  return areas;
}

const VIEW = /* @__PURE__ */ new Float32Array(16), PROJECTION = /* @__PURE__ */ new Float32Array(16);
const EYE_TMP = /* @__PURE__ */ new Float32Array(3);
const UP_Y = /* @__PURE__ */ new Float32Array([0, 1, 0]);
const UP_Z = /* @__PURE__ */ new Float32Array([0, 0, 1]);

/** The matrix of one sun shadow map of `size` pixels, moved in whole texels so edges never shimmer. */
export function sunMatrix({ center, radius, back, near, far, left, right, bottom, top }, sun, size, ortho, out = new Float32Array(16)) {
  EYE_TMP[0] = center[0] + sun[0] * back;
  EYE_TMP[1] = center[1] + sun[1] * back;
  EYE_TMP[2] = center[2] + sun[2] * back;
  mat4.lookAt(EYE_TMP, center, Math.abs(sun[1]) > 0.96 ? UP_Z : UP_Y, VIEW);
  mat4.multiply(ortho(left ?? -radius, right ?? radius, bottom ?? -radius, top ?? radius, near, far, PROJECTION), VIEW, out);
  const half = size * 0.5;
  out[12] = Math.round(out[12] * half) / half;
  out[13] = Math.round(out[13] * half) / half;
  return out;
}

/**
 * Texel- and depth-range-scaled sun shadow offsets for one orthographic cascade,
 * calibrated with the 16-bit shadow map's hardware bias (`depthBias: 2`, `depthBiasSlopeScale: 1.5`).
 * Returns `{ normalBias, depthBias }` (world metres and normalized `[0, 1]` light depth).
 */
export function sunShadowBias(area, shadowSize, farCascade = false) {
  const size = Math.max(256, Number(shadowSize) || 1024);
  const span = area.left != null && area.right != null && area.bottom != null && area.top != null
    ? Math.max(Math.abs(area.right - area.left), Math.abs(area.top - area.bottom))
    : 2 * Math.max(0.05, Number(area.radius) || 1);
  const texel = span / size;
  const depthRange = Math.max(1e-3, (Number(area.far) || 1) - (Number(area.near) || 0));
  const normalBias = clamp(texel * (farCascade ? 0.9 : 0.7), 1e-4, depthRange * 0.05);
  const depthBias = clamp((texel * (farCascade ? 0.25 : 0.15)) / depthRange + (farCascade ? 1.0 : 0.5) / 65535, 0.5 / 65535, 0.01);
  return { normalBias, depthBias };
}
