// Pose helpers shared by the animation runtime and the glTF importer/exporter, next to core's `mat4` and quaternions.
import { mat4, quatNormalize } from '../core/index.mjs';

export const EPS = 1e-8;

export function quatMultiply(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

// Shortest-arc unit quaternion rotating unit vector `from` onto unit vector `to`,
// with optional fallback axis for 180-degree antiparallel flips.
export function quatFromToUnit(from, to, fallbackAxis = null) {
  const dot = from[0] * to[0] + from[1] * to[1] + from[2] * to[2];
  if (dot >= 1 - 1e-7) return [0, 0, 0, 1];
  if (dot <= -1 + 1e-7) {
    let ax, ay, az;
    if (fallbackAxis) {
      // Project fallback axis perpendicular to `from`
      const proj = fallbackAxis[0] * from[0] + fallbackAxis[1] * from[1] + fallbackAxis[2] * from[2];
      ax = fallbackAxis[0] - proj * from[0];
      ay = fallbackAxis[1] - proj * from[1];
      az = fallbackAxis[2] - proj * from[2];
    } else {
      ax = 0; ay = 0; az = 0;
    }
    let len = Math.hypot(ax, ay, az);
    if (len < 1e-6) {
      // Choose least-aligned world axis and cross with `from`
      if (Math.abs(from[0]) < 0.9) {
        ax = 0;
        ay = from[2];
        az = -from[1];
      } else {
        ax = -from[2];
        ay = 0;
        az = from[0];
      }
      len = Math.hypot(ax, ay, az) || 1;
    }
    return [ax / len, ay / len, az / len, 0];
  }
  return quatNormalize([
    from[1] * to[2] - from[2] * to[1],
    from[2] * to[0] - from[0] * to[2],
    from[0] * to[1] - from[1] * to[0],
    1 + dot,
  ]);
}

// Indices ordered so that every parent comes before its children. A loop of parents has no such
// order, so the link that closes it is cut: that entry of `parents` becomes -1.
export function parentFirstOrder(parents) {
  const order = new Int32Array(parents.length);
  const state = new Uint8Array(parents.length); // 0 = new, 1 = on the current chain, 2 = placed
  const chain = [];
  let placed = 0;
  for (let i = 0; i < parents.length; i++) {
    for (let j = i; j >= 0 && state[j] === 0; j = parents[j]) {
      state[j] = 1;
      chain.push(j);
      if (parents[j] >= 0 && state[parents[j]] === 1) parents[j] = -1;
    }
    while (chain.length > 0) {
      const j = chain.pop();
      state[j] = 2;
      order[placed++] = j;
    }
  }
  return order;
}

export function isNearIdentityMatrix(m, eps = 1e-6) {
  for (let i = 0; i < 16; i++) {
    const expected = (i % 5 === 0) ? 1 : 0;
    if (Math.abs(m[i] - expected) > eps) return false;
  }
  return true;
}

// The inverse, or null for a matrix that flattens space. `mat4.invert` gives identity for those.
export function invertOrNull(m) {
  const inverse = mat4.invert(m);
  return isNearIdentityMatrix(inverse, 0) && !isNearIdentityMatrix(m) ? null : inverse;
}
