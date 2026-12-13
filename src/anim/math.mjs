// Pose math shared by the animation runtime and the glTF importer/exporter.
// Column-major matrices, [x, y, z, w] quaternions. Matrix inverse/multiply/compose live in core's `mat4`.

export const EPS = 1e-8;

export function quatNormalize(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  return len > EPS ? [q[0] / len, q[1] / len, q[2] / len, q[3] / len] : [0, 0, 0, 1];
}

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

// Unit quaternion to the YXZ Euler angles that core's `eulerToQuat` takes.
export function quatToEuler(q) {
  const [x, y, z, w] = quatNormalize(q);
  const r12 = 2 * (y * z - w * x);
  const sinX = Math.max(-1, Math.min(1, -r12));
  const rx = Math.asin(sinX);
  if (Math.abs(sinX) < 0.999999) {
    return [
      rx,
      Math.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y)),
      Math.atan2(2 * (x * y + w * z), 1 - 2 * (x * x + z * z)),
    ];
  }
  return [rx, Math.atan2(2 * (w * y - x * z), 1 - 2 * (y * y + z * z)), 0];
}

// Split the affine matrix at m[off..off+15] into translation, unit quaternion and scale.
// A mirrored matrix gets its negative sign on scale.x.
export function decomposeMatrix(m, off = 0) {
  let sx = Math.hypot(m[off], m[off + 1], m[off + 2]);
  const sy = Math.hypot(m[off + 4], m[off + 5], m[off + 6]);
  const sz = Math.hypot(m[off + 8], m[off + 9], m[off + 10]);
  const det =
    m[off] * (m[off + 5] * m[off + 10] - m[off + 6] * m[off + 9]) -
    m[off + 4] * (m[off + 1] * m[off + 10] - m[off + 2] * m[off + 9]) +
    m[off + 8] * (m[off + 1] * m[off + 6] - m[off + 2] * m[off + 5]);
  if (det < 0) sx = -sx;

  const ix = Math.abs(sx) > 1e-10 ? 1 / sx : 0;
  const iy = sy > 1e-10 ? 1 / sy : 0;
  const iz = sz > 1e-10 ? 1 / sz : 0;
  const r00 = m[off] * ix, r10 = m[off + 1] * ix, r20 = m[off + 2] * ix;
  const r01 = m[off + 4] * iy, r11 = m[off + 5] * iy, r21 = m[off + 6] * iy;
  const r02 = m[off + 8] * iz, r12 = m[off + 9] * iz, r22 = m[off + 10] * iz;

  // Each branch is the quaternion times a positive factor, built around its largest component.
  let q;
  if (r00 + r11 + r22 > 0) q = [r21 - r12, r02 - r20, r10 - r01, 1 + r00 + r11 + r22];
  else if (r00 > r11 && r00 > r22) q = [1 + r00 - r11 - r22, r01 + r10, r02 + r20, r21 - r12];
  else if (r11 > r22) q = [r01 + r10, 1 + r11 - r00 - r22, r12 + r21, r02 - r20];
  else q = [r02 + r20, r12 + r21, 1 + r22 - r00 - r11, r10 - r01];

  return {
    translation: [m[off + 12], m[off + 13], m[off + 14]],
    rotation: quatNormalize(q),
    scale: [sx, sy, sz],
  };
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

// " Did you mean ...?" for the candidate with the smallest edit distance, or '' when nothing is close.
export function didYouMean(name, candidates) {
  const a = String(name).toLowerCase();
  let best = '', bestDist = Math.max(2, Math.floor(a.length * 0.45)) + 1;
  for (const candidate of candidates) {
    const b = String(candidate).toLowerCase();
    let row = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
      const next = [i];
      for (let j = 1; j <= b.length; j++) {
        next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      }
      row = next;
    }
    if (row[b.length] < bestDist) { bestDist = row[b.length]; best = candidate; }
  }
  return best === '' ? '' : ` Did you mean "${best}"?`;
}
