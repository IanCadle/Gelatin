// Vectors, quaternions, column-major mat4, bounds. Right-handed Y-up metres; Euler angles are YXZ radians.

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/** Signed area of a closed 2D polygon [[x, y], ...]: positive when counter-clockwise. */
export function polygonArea(points) {
  let sum = 0;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    sum += points[j][0] * points[i][1] - points[i][0] * points[j][1];
  }
  return sum * 0.5;
}

export const vec3 = {
  create: (x = 0, y = 0, z = 0) => [x, y, z],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  dist: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
  normalize(a) {
    const l = Math.hypot(a[0], a[1], a[2]);
    return l > 1e-30 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 1, 0];
  },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
};

const _perspInit = (fovYRad, aspect, out, principalOffset) => {
  if (out && out.length === 2 && principalOffset == null) {
    principalOffset = out;
    out = new Float32Array(16);
  } else if (out == null) {
    out = new Float32Array(16);
  }
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[11] = -1;
  if (principalOffset) {
    const ox = Number(principalOffset[0]) || 0;
    const oy = Number(principalOffset[1]) || 0;
    if (ox) out[8] = -ox;
    if (oy) out[9] = -oy;
  }
  return out;
};

export const mat4 = {
  identity(out = new Float32Array(16)) {
    out.fill(0);
    out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  },
  // Offsets address one matrix inside a packed buffer. Fully aliasing-safe: `out` may alias `a` and/or `b` at any offset.
  multiply(a, b, out = new Float32Array(16), aOff = 0, bOff = 0, outOff = 0) {
    const a00 = a[aOff], a01 = a[aOff + 1], a02 = a[aOff + 2], a03 = a[aOff + 3];
    const a10 = a[aOff + 4], a11 = a[aOff + 5], a12 = a[aOff + 6], a13 = a[aOff + 7];
    const a20 = a[aOff + 8], a21 = a[aOff + 9], a22 = a[aOff + 10], a23 = a[aOff + 11];
    const a30 = a[aOff + 12], a31 = a[aOff + 13], a32 = a[aOff + 14], a33 = a[aOff + 15];
    const b00 = b[bOff], b01 = b[bOff + 1], b02 = b[bOff + 2], b03 = b[bOff + 3];
    const b10 = b[bOff + 4], b11 = b[bOff + 5], b12 = b[bOff + 6], b13 = b[bOff + 7];
    const b20 = b[bOff + 8], b21 = b[bOff + 9], b22 = b[bOff + 10], b23 = b[bOff + 11];
    const b30 = b[bOff + 12], b31 = b[bOff + 13], b32 = b[bOff + 14], b33 = b[bOff + 15];
    out[outOff]      = b00 * a00 + b01 * a10 + b02 * a20 + b03 * a30;
    out[outOff + 1]  = b00 * a01 + b01 * a11 + b02 * a21 + b03 * a31;
    out[outOff + 2]  = b00 * a02 + b01 * a12 + b02 * a22 + b03 * a32;
    out[outOff + 3]  = b00 * a03 + b01 * a13 + b02 * a23 + b03 * a33;
    out[outOff + 4]  = b10 * a00 + b11 * a10 + b12 * a20 + b13 * a30;
    out[outOff + 5]  = b10 * a01 + b11 * a11 + b12 * a21 + b13 * a31;
    out[outOff + 6]  = b10 * a02 + b11 * a12 + b12 * a22 + b13 * a32;
    out[outOff + 7]  = b10 * a03 + b11 * a13 + b12 * a23 + b13 * a33;
    out[outOff + 8]  = b20 * a00 + b21 * a10 + b22 * a20 + b23 * a30;
    out[outOff + 9]  = b20 * a01 + b21 * a11 + b22 * a21 + b23 * a31;
    out[outOff + 10] = b20 * a02 + b21 * a12 + b22 * a22 + b23 * a32;
    out[outOff + 11] = b20 * a03 + b21 * a13 + b22 * a23 + b23 * a33;
    out[outOff + 12] = b30 * a00 + b31 * a10 + b32 * a20 + b33 * a30;
    out[outOff + 13] = b30 * a01 + b31 * a11 + b32 * a21 + b33 * a31;
    out[outOff + 14] = b30 * a02 + b31 * a12 + b32 * a22 + b33 * a32;
    out[outOff + 15] = b30 * a03 + b31 * a13 + b32 * a23 + b33 * a33;
    return out;
  },
  /** Float64 column-major multiply (`a * b`), aliasing-safe, for camera-relative RTE / large-world transforms. */
  multiplyF64(a, b, out = new Float64Array(16), aOff = 0, bOff = 0, outOff = 0) {
    return mat4.multiply(a, b, out, aOff, bOff, outOff);
  },
  // `quat` wins over `rot` when both are given. It need not be unit length.
  fromTRS(pos = null, rot = null, scale = null, quat = null, out = new Float32Array(16)) {
    const s = typeof scale === 'number' ? [scale, scale, scale] : scale ?? [1, 1, 1];
    if (pos && !quat && !(rot && (rot[0] || rot[1] || rot[2]))) {
      // Not turned, like most of what moves: no sines to work out.
      out[0] = s[0] ?? 1; out[5] = s[1] ?? 1; out[10] = s[2] ?? 1; out[12] = pos[0] ?? 0; out[13] = pos[1] ?? 0; out[14] = pos[2] ?? 0; out[15] = 1;
      out[1] = out[2] = out[3] = out[4] = out[6] = out[7] = out[8] = out[9] = out[11] = 0;
      return out;
    }
    return mat4.compose(pos ?? [0, 0, 0], quat ?? eulerToQuat(rot?.[0] ?? 0, rot?.[1] ?? 0, rot?.[2] ?? 0), s, out);
  },
  /** Position, quaternion and scale to a matrix. Offsets address packed joint or instance arrays. */
  compose(pos, quat, scale, out = new Float32Array(16), pOff = 0, qOff = 0, sOff = 0, outOff = 0) {
    let qx = quat[qOff], qy = quat[qOff + 1], qz = quat[qOff + 2], qw = quat[qOff + 3];
    const len = Math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw); // faster than hypot(), and it runs for every object that moves
    if (len > 1e-12) { qx /= len; qy /= len; qz /= len; qw /= len; } else { qx = qy = qz = 0; qw = 1; }
    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;
    const sx = scale[sOff] ?? 1, sy = scale[sOff + 1] ?? 1, sz = scale[sOff + 2] ?? 1;
    out[outOff] = (1 - (yy + zz)) * sx;
    out[outOff + 1] = (xy + wz) * sx;
    out[outOff + 2] = (xz - wy) * sx;
    out[outOff + 3] = 0;
    out[outOff + 4] = (xy - wz) * sy;
    out[outOff + 5] = (1 - (xx + zz)) * sy;
    out[outOff + 6] = (yz + wx) * sy;
    out[outOff + 7] = 0;
    out[outOff + 8] = (xz + wy) * sz;
    out[outOff + 9] = (yz - wx) * sz;
    out[outOff + 10] = (1 - (xx + yy)) * sz;
    out[outOff + 11] = 0;
    out[outOff + 12] = pos[pOff] ?? 0;
    out[outOff + 13] = pos[pOff + 1] ?? 0;
    out[outOff + 14] = pos[pOff + 2] ?? 0;
    out[outOff + 15] = 1;
    return out;
  },
  /** Split an affine matrix into { pos, quat, scale }. A mirrored matrix gets a negative x scale; shear is lost. */
  decompose(m, off = 0) {
    const c = [0, 4, 8].map((k) => [m[off + k], m[off + k + 1], m[off + k + 2]]);
    const scale = c.map(vec3.len);
    if (vec3.dot(c[0], vec3.cross(c[1], c[2])) < 0) scale[0] = -scale[0];
    const [[r00, r10, r20], [r01, r11, r21], [r02, r12, r22]] = c.map((v, k) => (scale[k] ? vec3.scale(v, 1 / scale[k]) : [0, 0, 0]));
    const trace = r00 + r11 + r22;
    let q;
    if (trace > 0) q = [r21 - r12, r02 - r20, r10 - r01, 1 + trace];
    else if (r00 > r11 && r00 > r22) q = [1 + r00 - r11 - r22, r01 + r10, r02 + r20, r21 - r12];
    else if (r11 > r22) q = [r01 + r10, 1 + r11 - r00 - r22, r12 + r21, r02 - r20];
    else q = [r02 + r20, r12 + r21, 1 + r22 - r00 - r11, r10 - r01];
    return { pos: [m[off + 12], m[off + 13], m[off + 14]], quat: quatNormalize(q), scale };
  },
  // WebGPU Reversed-Z Perspective (depth 1 at near, 0 at far). Pass `far = Infinity` or `null` for infinite reversed-Z.
  // Optional `principalOffset = [ox, oy]` shifts the optical axis in NDC (`ox = 2*cx/W - 1`, `oy = 1 - 2*cy/H`).
  perspectiveReversedZ(fovYRad, aspect, near, far = Infinity, out = new Float32Array(16), principalOffset = null) {
    out = _perspInit(fovYRad, aspect, out, principalOffset);
    if (far == null || !Number.isFinite(far)) {
      out[10] = 0;
      out[14] = near;
    } else {
      out[10] = near / (far - near);
      out[14] = (far * near) / (far - near);
    }
    return out;
  },
  // Standard WebGL2 Perspective (-1..1 NDC). Optional `principalOffset = [ox, oy]` shifts the optical axis in NDC.
  perspectiveGL(fovYRad, aspect, near, far, out = new Float32Array(16), principalOffset = null) {
    out = _perspInit(fovYRad, aspect, out, principalOffset);
    const nf = 1 / (near - far);
    out[10] = (far + near) * nf;
    out[14] = 2 * far * near * nf;
    return out;
  },
  // WebGPU Orthographic (0..1 depth for CSM shadow maps)
  ortho01(left, right, bottom, top, near, far, out = new Float32Array(16)) {
    const lr = 1 / (left - right);
    const bt = 1 / (bottom - top);
    const nf = 1 / (near - far);
    out.fill(0);
    out[0] = -2 * lr;
    out[5] = -2 * bt;
    out[10] = nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = near * nf;
    out[15] = 1;
    return out;
  },
  orthoGL(left, right, bottom, top, near, far, out = new Float32Array(16)) {
    const lr = 1 / (left - right);
    const bt = 1 / (bottom - top);
    const nf = 1 / (near - far);
    out.fill(0);
    out[0] = -2 * lr;
    out[5] = -2 * bt;
    out[10] = 2 * nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = (far + near) * nf;
    out[15] = 1;
    return out;
  },
  lookAt(eye, target, up = [0, 1, 0], out = new Float32Array(16)) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz);
    if (len < 1e-8) { zz = 1; len = 1; }
    zx /= len; zy /= len; zz /= len;
    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz);
    if (len < 1e-8) { xx = 1; xy = 0; xz = 0; } else { xx /= len; xy /= len; xz /= len; }
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
    out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
    out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  },
  /** Float64 lookAt view matrix, avoiding Float32 translation cancellation far from the origin. */
  lookAtF64(eye, target, up = [0, 1, 0], out = new Float64Array(16)) {
    return mat4.lookAt(eye, target, up, out);
  },
  /**
   * Camera-relative (Relative-To-Eye) view rotation matrix with zero translation (`eye` subtracted in Float64 from each model).
   * Eliminates large-coordinate Float32 jitter (far_from_origin < 0.01 px at 1e6+ m).
   */
  lookAtRTE(eye, target, up = [0, 1, 0], out = new Float32Array(16)) {
    mat4.lookAt(eye, target, up, out);
    out[12] = 0; out[13] = 0; out[14] = 0;
    return out;
  },
  /** Translate a world matrix into camera-relative (RTE) space by subtracting `eye` in Float64 before narrowing to `out`. */
  modelRelativeToEye(model, eye, out = new Float32Array(16), mOff = 0, outOff = 0) {
    out[outOff]      = model[mOff];      out[outOff + 1]  = model[mOff + 1];  out[outOff + 2]  = model[mOff + 2];  out[outOff + 3]  = model[mOff + 3];
    out[outOff + 4]  = model[mOff + 4];  out[outOff + 5]  = model[mOff + 5];  out[outOff + 6]  = model[mOff + 6];  out[outOff + 7]  = model[mOff + 7];
    out[outOff + 8]  = model[mOff + 8];  out[outOff + 9]  = model[mOff + 9];  out[outOff + 10] = model[mOff + 10]; out[outOff + 11] = model[mOff + 11];
    out[outOff + 12] = model[mOff + 12] - eye[0];
    out[outOff + 13] = model[mOff + 13] - eye[1];
    out[outOff + 14] = model[mOff + 14] - eye[2];
    out[outOff + 15] = model[mOff + 15];
    return out;
  },
  /** Compose a model matrix directly in camera-relative (RTE) space by computing `pos - eye` in Float64. */
  fromTRSRTE(pos = null, rot = null, scale = null, quat = null, eye = [0, 0, 0], out = new Float32Array(16)) {
    const rx = (pos ? (pos[0] ?? 0) : 0) - (eye[0] ?? 0);
    const ry = (pos ? (pos[1] ?? 0) : 0) - (eye[1] ?? 0);
    const rz = (pos ? (pos[2] ?? 0) : 0) - (eye[2] ?? 0);
    return mat4.fromTRS([rx, ry, rz], rot, scale, quat, out);
  },
  /** Compute `proj * lookAtRTE(eye, target, up)` in Float64 before storing into `out`. */
  viewProjRTE(eye, target, up, proj, out = new Float32Array(16)) {
    const view64 = mat4.lookAtRTE(eye, target, up, new Float64Array(16));
    return mat4.multiply(proj, view64, out);
  },
  /** Compute `viewProjRTE * modelRelativeToEye(model, eye)` in Float64 before storing into `out`. */
  modelViewProjRTE(model, eye, viewProjRTE, out = new Float32Array(16)) {
    const rel64 = mat4.modelRelativeToEye(model, eye, new Float64Array(16));
    return mat4.multiply(viewProjRTE, rel64, out);
  },
  // Singularity is judged relative to the size of the terms, so tiny scales still invert. Singular input gives identity.
  invert(m, out = new Float32Array(16), mOff = 0, outOff = 0) {
    const a00 = m[mOff], a01 = m[mOff + 1], a02 = m[mOff + 2], a03 = m[mOff + 3];
    const a10 = m[mOff + 4], a11 = m[mOff + 5], a12 = m[mOff + 6], a13 = m[mOff + 7];
    const a20 = m[mOff + 8], a21 = m[mOff + 9], a22 = m[mOff + 10], a23 = m[mOff + 11];
    const a30 = m[mOff + 12], a31 = m[mOff + 13], a32 = m[mOff + 14], a33 = m[mOff + 15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10;
    const b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31;
    const b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    const t0 = b00 * b11, t1 = b01 * b10, t2 = b02 * b09, t3 = b03 * b08, t4 = b04 * b07, t5 = b05 * b06;
    let det = t0 - t1 + t2 + t3 - t4 + t5;
    const termMax = Math.max(Math.abs(t0), Math.abs(t1), Math.abs(t2), Math.abs(t3), Math.abs(t4), Math.abs(t5));
    if (!Number.isFinite(det) || det === 0 || (termMax > 0 && Math.abs(det) < termMax * 1e-13)) {
      for (let i = 0; i < 16; i++) out[outOff + i] = i % 5 ? 0 : 1;
      return out;
    }
    det = 1 / det;
    out[outOff + 0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    out[outOff + 1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    out[outOff + 2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    out[outOff + 3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    out[outOff + 4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    out[outOff + 5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    out[outOff + 6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    out[outOff + 7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    out[outOff + 8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    out[outOff + 9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    out[outOff + 10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    out[outOff + 11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    out[outOff + 12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    out[outOff + 13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    out[outOff + 14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    out[outOff + 15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return out;
  },
  transformPoint(m, p) {
    return [
      m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
      m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
      m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ];
  },
};

/** Rotate camera `up` right-handedly by `roll` radians about `normalize(target - eye)` (Rodrigues' rotation). */
export function applyCameraRoll(eye, target, up = [0, 1, 0], roll = 0) {
  const ux = up?.[0] ?? 0, uy = up?.[1] ?? 1, uz = up?.[2] ?? 0;
  if (!roll || !Number.isFinite(roll)) return [ux, uy, uz];
  let kx = (target?.[0] ?? 0) - (eye?.[0] ?? 0);
  let ky = (target?.[1] ?? 0) - (eye?.[1] ?? 0);
  let kz = (target?.[2] ?? 0) - (eye?.[2] ?? 0);
  const kl = Math.hypot(kx, ky, kz);
  if (kl < 1e-12) return [ux, uy, uz];
  kx /= kl; ky /= kl; kz /= kl;
  const c = Math.cos(roll), s = Math.sin(roll), omc = 1 - c;
  const cx = ky * uz - kz * uy;
  const cy = kz * ux - kx * uz;
  const cz = kx * uy - ky * ux;
  const kdu = kx * ux + ky * uy + kz * uz;
  return [
    ux * c + cx * s + kx * kdu * omc,
    uy * c + cy * s + ky * kdu * omc,
    uz * c + cz * s + kz * kdu * omc,
  ];
}

/**
 * Extract the 6 inward-pointing normalized Gribb-Hartmann frustum planes `[a, b, c, d]` (24 floats)
 * from any column-major `viewProj` matrix — exact for both symmetric and off-axis (`principalOffset`) frustums.
 * Set `reversedZ: false` for standard OpenGL/WebGL 2 `[-1, 1]` NDC; default `reversedZ: true` for WebGPU Reversed-Z `[1, 0]`.
 */
export function frustumFromViewProj(vp, opts = {}) {
  const isBuf = ArrayBuffer.isView(opts) || Array.isArray(opts);
  const reversedZ = isBuf ? true : opts?.reversedZ !== false;
  const out = isBuf ? opts : (opts?.out ?? new Float32Array(24));
  const wp = (i, a, b, c, d) => {
    const iv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out[o] = a * iv; out[o + 1] = b * iv; out[o + 2] = c * iv; out[o + 3] = d * iv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  if (reversedZ) {
    wp(4, vp[2], vp[6], vp[10], vp[14]);
    wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
  } else {
    wp(4, vp[3] + vp[2], vp[7] + vp[6], vp[11] + vp[10], vp[15] + vp[14]);
    wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
  }
  return out;
}

export function eulerToQuat(rx, ry, rz) {
  const cx = Math.cos(rx * 0.5), sx = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5), sy = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5), sz = Math.sin(rz * 0.5);
  return [
    sx * cy * cz + cx * sy * sz,
    cx * sy * cz - sx * cy * sz,
    cx * cy * sz - sx * sy * cz,
    cx * cy * cz + sx * sy * sz,
  ];
}

/** Write q at unit length into `out` and return it. A zero quaternion becomes identity. `out` may be `q`. */
export function quatNormalize(q, out = [0, 0, 0, 1], off = 0, outOff = 0) {
  const len = Math.hypot(q[off], q[off + 1], q[off + 2], q[off + 3]);
  for (let i = 0; i < 4; i++) out[outOff + i] = len > 1e-12 ? q[off + i] / len : i === 3 ? 1 : 0;
  return out;
}

/** Shortest-path slerp of two unit quaternions. Offsets address packed keyframe or joint arrays; `out` may be `a` or `b`. */
export function quatSlerp(a, b, t, out = new Float32Array(4), aOff = 0, bOff = 0, outOff = 0) {
  const ax = a[aOff], ay = a[aOff + 1], az = a[aOff + 2], aw = a[aOff + 3];
  const bx = b[bOff], by = b[bOff + 1], bz = b[bOff + 2], bw = b[bOff + 3];
  let dot = ax * bx + ay * by + az * bz + aw * bw;
  const sign = dot < 0 ? -1 : 1;
  dot *= sign;
  let s0 = 1 - t, s1 = t * sign;
  if (dot < 0.9995) {
    const theta = Math.acos(dot), inv = 1 / Math.sin(theta);
    s0 = Math.sin((1 - t) * theta) * inv;
    s1 = Math.sin(t * theta) * inv * sign;
  }
  out[outOff] = s0 * ax + s1 * bx;
  out[outOff + 1] = s0 * ay + s1 * by;
  out[outOff + 2] = s0 * az + s1 * bz;
  out[outOff + 3] = s0 * aw + s1 * bw;
  return quatNormalize(out, out, outOff, outOff);
}

/** YXZ Euler angles [rx, ry, rz] of a quaternion: the inverse of eulerToQuat. */
export function quatToEuler(q) {
  const [x, y, z, w] = quatNormalize(q);
  const sinX = clamp(2 * (w * x - y * z), -1, 1);
  // Looking straight up or down, yaw and roll turn about the same axis: all of it goes to yaw.
  if (Math.abs(sinX) > 0.999999) return [Math.asin(sinX), Math.atan2(2 * (w * y - x * z), 1 - 2 * (y * y + z * z)), 0];
  return [
    Math.asin(sinX),
    Math.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y)),
    Math.atan2(2 * (x * y + w * z), 1 - 2 * (x * x + z * z)),
  ];
}

/** Extract YXZ Euler angles [rx, ry, rz] directly from a column-major 4x4 affine matrix (handles scale & mirroring). */
export function matrixToEuler(m, off = 0) {
  let c0x = m[off], c0y = m[off + 1], c0z = m[off + 2];
  let c1x = m[off + 4], c1y = m[off + 5], c1z = m[off + 6];
  let c2x = m[off + 8], c2y = m[off + 9], c2z = m[off + 10];
  let s0 = Math.hypot(c0x, c0y, c0z);
  const s1 = Math.hypot(c1x, c1y, c1z);
  const s2 = Math.hypot(c2x, c2y, c2z);
  // Mirror sign matches mat4.decompose: flip X column when determinant < 0.
  const det = c0x * (c1y * c2z - c1z * c2y) + c0y * (c1z * c2x - c1x * c2z) + c0z * (c1x * c2y - c1y * c2x);
  if (det < 0) s0 = -s0;
  const r00 = s0 ? c0x / s0 : 1, r10 = s0 ? c0y / s0 : 0, r20 = s0 ? c0z / s0 : 0;
  const r11 = s1 ? c1y / s1 : 1;
  const r02 = s2 ? c2x / s2 : 0, r12 = s2 ? c2y / s2 : 0, r22 = s2 ? c2z / s2 : 1;
  const sinX = clamp(-r12, -1, 1);
  if (Math.abs(sinX) > 0.999999) return [Math.asin(sinX), Math.atan2(-r20, r00), 0];
  return [Math.asin(sinX), Math.atan2(r02, r22), Math.atan2(r10, r11)];
}

// --- Bounds Helpers ---
export function computeBounds(positions) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  if (!Number.isFinite(minX)) {
    return { min: [0, 0, 0], max: [0, 0, 0], center: [0, 0, 0], radius: 0, size: [0, 0, 0] };
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  let r2 = 0;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const dx = x - cx, dy = y - cy, dz = z - cz;
    const d = dx * dx + dy * dy + dz * dz;
    if (d > r2) r2 = d;
  }
  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center: [cx, cy, cz],
    size: [maxX - minX, maxY - minY, maxZ - minZ],
    radius: Math.sqrt(r2),
  };
}

/** Transform an AABB by an affine 4x4 matrix using Arvo (1990) (18 multiplies instead of 8-corner 72 multiplies). */
export function transformBounds(bounds, m) {
  const [x0, y0, z0] = bounds.min;
  const [x1, y1, z1] = bounds.max;
  let minX = m[12], maxX = m[12];
  let minY = m[13], maxY = m[13];
  let minZ = m[14], maxZ = m[14];
  let a, b;
  a = m[0] * x0; b = m[0] * x1; if (a < b) { minX += a; maxX += b; } else { minX += b; maxX += a; }
  a = m[1] * x0; b = m[1] * x1; if (a < b) { minY += a; maxY += b; } else { minY += b; maxY += a; }
  a = m[2] * x0; b = m[2] * x1; if (a < b) { minZ += a; maxZ += b; } else { minZ += b; maxZ += a; }
  a = m[4] * y0; b = m[4] * y1; if (a < b) { minX += a; maxX += b; } else { minX += b; maxX += a; }
  a = m[5] * y0; b = m[5] * y1; if (a < b) { minY += a; maxY += b; } else { minY += b; maxY += a; }
  a = m[6] * y0; b = m[6] * y1; if (a < b) { minZ += a; maxZ += b; } else { minZ += b; maxZ += a; }
  a = m[8] * z0; b = m[8] * z1; if (a < b) { minX += a; maxX += b; } else { minX += b; maxX += a; }
  a = m[9] * z0; b = m[9] * z1; if (a < b) { minY += a; maxY += b; } else { minY += b; maxY += a; }
  a = m[10] * z0; b = m[10] * z1; if (a < b) { minZ += a; maxZ += b; } else { minZ += b; maxZ += a; }
  const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5, cz = (minZ + maxZ) * 0.5;
  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center: [cx, cy, cz],
    size: [maxX - minX, maxY - minY, maxZ - minZ],
    radius: Math.hypot(maxX - cx, maxY - cy, maxZ - cz),
  };
}
