// Pose helpers shared by the animation runtime and the glTF importer/exporter, next to core's `mat4` and quaternions.
import { mat4, quatNormalize } from '../core/index.mjs';

export const EPS = 1e-8;

export function quatMultiply(a, b, out = null, aOff = 0, bOff = 0, outOff = 0) {
  const ax = a[aOff], ay = a[aOff + 1], az = a[aOff + 2], aw = a[aOff + 3];
  const bx = b[bOff], by = b[bOff + 1], bz = b[bOff + 2], bw = b[bOff + 3];
  const dst = out ?? [0, 0, 0, 1];
  dst[outOff]     = aw * bx + ax * bw + ay * bz - az * by;
  dst[outOff + 1] = aw * by - ax * bz + ay * bw + az * bx;
  dst[outOff + 2] = aw * bz + ax * by - ay * bx + az * bw;
  dst[outOff + 3] = aw * bw - ax * bx - ay * by - az * bz;
  return dst;
}

export function quatConjugate(q, out = [0, 0, 0, 1], off = 0, outOff = 0) {
  out[outOff] = -q[off];
  out[outOff + 1] = -q[off + 1];
  out[outOff + 2] = -q[off + 2];
  out[outOff + 3] = q[off + 3];
  return out;
}

export function quatRotateVec3(q, v, out = [0, 0, 0], qOff = 0, vOff = 0, outOff = 0) {
  const qx = q[qOff], qy = q[qOff + 1], qz = q[qOff + 2], qw = q[qOff + 3];
  const vx = v[vOff], vy = v[vOff + 1], vz = v[vOff + 2];
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  out[outOff]     = vx + qw * tx + (qy * tz - qz * ty);
  out[outOff + 1] = vy + qw * ty + (qz * tx - qx * tz);
  out[outOff + 2] = vz + qw * tz + (qx * ty - qy * tx);
  return out;
}

export function quatFromAxisAngle(axis, angle, out = [0, 0, 0, 1], outOff = 0) {
  const half = angle * 0.5;
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  if (len < EPS) {
    out[outOff] = 0; out[outOff + 1] = 0; out[outOff + 2] = 0; out[outOff + 3] = 1;
    return out;
  }
  const inv = Math.sin(half) / len;
  out[outOff]     = axis[0] * inv;
  out[outOff + 1] = axis[1] * inv;
  out[outOff + 2] = axis[2] * inv;
  out[outOff + 3] = Math.cos(half);
  return out;
}

// Shortest-arc rotation vector (exponential-map log: axis * angle in [-PI, PI]).
export function quatLog(q, out = [0, 0, 0], qOff = 0, outOff = 0) {
  let qx = q[qOff], qy = q[qOff + 1], qz = q[qOff + 2], qw = q[qOff + 3];
  if (qw < 0) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
  const sinHalf = Math.hypot(qx, qy, qz);
  const scale = sinHalf > 1e-6 ? (2 * Math.atan2(sinHalf, qw)) / sinHalf : 2;
  out[outOff]     = qx * scale;
  out[outOff + 1] = qy * scale;
  out[outOff + 2] = qz * scale;
  return out;
}

// Inverse of quatLog: rotation vector -> unit quaternion [x, y, z, w].
export function quatExp(v, out = [0, 0, 0, 1], vOff = 0, outOff = 0) {
  const vx = v[vOff], vy = v[vOff + 1], vz = v[vOff + 2];
  const angle = Math.hypot(vx, vy, vz);
  const half = angle * 0.5;
  if (angle < 1e-6) {
    const inv = 1 / Math.hypot(vx * 0.5, vy * 0.5, vz * 0.5, 1);
    out[outOff]     = vx * 0.5 * inv;
    out[outOff + 1] = vy * 0.5 * inv;
    out[outOff + 2] = vz * 0.5 * inv;
    out[outOff + 3] = inv;
    return out;
  }
  const s = Math.sin(half) / angle;
  out[outOff]     = vx * s;
  out[outOff + 1] = vy * s;
  out[outOff + 2] = vz * s;
  out[outOff + 3] = Math.cos(half);
  return out;
}

// Raise shortest-arc unit quaternion `q` to scalar power `w` (exact angle scaling for additive weights).
export function quatScaleAngle(q, w, out = [0, 0, 0, 1], qOff = 0, outOff = 0) {
  if (w === 0) {
    out[outOff] = 0; out[outOff + 1] = 0; out[outOff + 2] = 0; out[outOff + 3] = 1;
    return out;
  }
  let qx = q[qOff], qy = q[qOff + 1], qz = q[qOff + 2], qw = q[qOff + 3];
  if (qw < 0) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
  if (w === 1) {
    out[outOff] = qx; out[outOff + 1] = qy; out[outOff + 2] = qz; out[outOff + 3] = qw;
    return out;
  }
  const sinHalf = Math.hypot(qx, qy, qz);
  if (sinHalf < 1e-6) {
    const inv = 1 / Math.hypot(qx * w, qy * w, qz * w, 1);
    out[outOff]     = qx * w * inv;
    out[outOff + 1] = qy * w * inv;
    out[outOff + 2] = qz * w * inv;
    out[outOff + 3] = inv;
    return out;
  }
  const half = Math.atan2(sinHalf, qw) * w;
  const s = Math.sin(half) / sinHalf;
  out[outOff]     = qx * s;
  out[outOff + 1] = qy * s;
  out[outOff + 2] = qz * s;
  out[outOff + 3] = Math.cos(half);
  return out;
}

// Swing-twist extraction of the Y-axis (yaw) component of a unit quaternion.
export function quatExtractTwistY(q, out = [0, 0, 0, 1], qOff = 0, outOff = 0) {
  const qy = q[qOff + 1], qw = q[qOff + 3];
  const len = Math.hypot(qy, qw);
  out[outOff] = 0;
  out[outOff + 2] = 0;
  if (len > 1e-8) {
    const inv = (qw < 0 ? -1 : 1) / len;
    out[outOff + 1] = qy * inv;
    out[outOff + 3] = qw * inv;
  } else {
    out[outOff + 1] = 0;
    out[outOff + 3] = 1;
  }
  return out;
}

// Zero-allocation rotation quaternion extraction from column-major 4x4 matrix (matches mat4.decompose().quat).
export function mat4ToQuat(m, out = [0, 0, 0, 1], mOff = 0, outOff = 0) {
  const c0x = m[mOff],     c0y = m[mOff + 1], c0z = m[mOff + 2];
  const c1x = m[mOff + 4], c1y = m[mOff + 5], c1z = m[mOff + 6];
  const c2x = m[mOff + 8], c2y = m[mOff + 9], c2z = m[mOff + 10];
  let s0 = Math.hypot(c0x, c0y, c0z);
  const s1 = Math.hypot(c1x, c1y, c1z);
  const s2 = Math.hypot(c2x, c2y, c2z);
  const det = c0x * (c1y * c2z - c1z * c2y) + c0y * (c1z * c2x - c1x * c2z) + c0z * (c1x * c2y - c1y * c2x);
  if (det < 0) s0 = -s0;
  const inv0 = s0 ? 1 / s0 : 0, inv1 = s1 ? 1 / s1 : 0, inv2 = s2 ? 1 / s2 : 0;
  const r00 = c0x * inv0, r10 = c0y * inv0, r20 = c0z * inv0;
  const r01 = c1x * inv1, r11 = c1y * inv1, r21 = c1z * inv1;
  const r02 = c2x * inv2, r12 = c2y * inv2, r22 = c2z * inv2;
  const trace = r00 + r11 + r22;
  let qx, qy, qz, qw;
  if (trace > 0) {
    qx = r21 - r12; qy = r02 - r20; qz = r10 - r01; qw = 1 + trace;
  } else if (r00 > r11 && r00 > r22) {
    qx = 1 + r00 - r11 - r22; qy = r01 + r10; qz = r02 + r20; qw = r21 - r12;
  } else if (r11 > r22) {
    qx = r01 + r10; qy = 1 + r11 - r00 - r22; qz = r12 + r21; qw = r02 - r20;
  } else {
    qx = r02 + r20; qy = r12 + r21; qz = 1 + r22 - r00 - r11; qw = r10 - r01;
  }
  const len = Math.hypot(qx, qy, qz, qw);
  if (len > 1e-12) {
    const inv = 1 / len;
    out[outOff] = qx * inv; out[outOff + 1] = qy * inv; out[outOff + 2] = qz * inv; out[outOff + 3] = qw * inv;
  } else {
    out[outOff] = 0; out[outOff + 1] = 0; out[outOff + 2] = 0; out[outOff + 3] = 1;
  }
  return out;
}

// --- Inertialization curves (Bollo 2016/2018 C2 quintic + exact critically-damped spring) ---

// Clamp incoming velocity when moving toward target so C2 quintic never crosses 0 and oscillates.
export function clampQuinticVelocity(x0, v0, duration) {
  if (duration <= 0) return 0;
  if (x0 * v0 < 0) {
    const maxMag = (2.5 * Math.abs(x0)) / duration;
    if (Math.abs(v0) > maxMag) return v0 < 0 ? -maxMag : maxMag;
  }
  return v0;
}

// Evaluate C2 quintic Hermite decay from (x0, v0, a0=0) to (0, 0, 0) at normalized u = t / duration in [0, 1].
export function quinticInertialValue(x0, v0, u, duration) {
  if (u >= 1) return 0;
  if (u <= 0) return x0;
  const u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
  const h0 = 1 - 10 * u3 + 15 * u4 - 6 * u5;
  const h1 = u - 6 * u3 + 8 * u4 - 3 * u5;
  return x0 * h0 + (v0 * duration) * h1;
}

export function quinticInertialVelocity(x0, v0, u, duration) {
  if (u >= 1 || duration <= 0) return 0;
  if (u <= 0) return v0;
  const u2 = u * u, u3 = u2 * u, u4 = u3 * u;
  const dh0 = -30 * u2 + 60 * u3 - 30 * u4;
  const dh1 = 1 - 18 * u2 + 32 * u3 - 15 * u4;
  return (x0 / duration) * dh0 + v0 * dh1;
}

// Exact closed-form critically damped spring decay (Holden 2020) over `count` lanes; returns max residual magnitude.
export function stepSpringDamper(xBuf, vBuf, count, dt, halflife) {
  if (dt <= 0) {
    let maxAbs = 0;
    for (let i = 0; i < count; i++) {
      const a = Math.abs(xBuf[i]);
      if (a > maxAbs) maxAbs = a;
    }
    return maxAbs;
  }
  const y = (4 * Math.LN2) / Math.max(1e-5, halflife);
  const ey = Math.exp(-y * dt);
  let maxAbs = 0;
  for (let i = 0; i < count; i++) {
    const x = xBuf[i], v = vBuf[i];
    if (x === 0 && v === 0) continue;
    const j1 = v + x * y;
    const nx = ey * (x + j1 * dt);
    const nv = ey * (v - j1 * y * dt);
    xBuf[i] = nx;
    vBuf[i] = nv;
    const mag = Math.abs(nx) + Math.abs(nv) * 1e-2;
    if (mag > maxAbs) maxAbs = mag;
  }
  return maxAbs;
}

// --- Dual-Quaternion Skinning (Kavan 2007/2008, hemisphere-aligned) ---
// Layout: 8 floats per dual quaternion [rx, ry, rz, rw, dx, dy, dz, dw].

export function quatTransToDualQuat(q, t, out = new Float32Array(8), qOff = 0, tOff = 0, outOff = 0) {
  const rx = q[qOff], ry = q[qOff + 1], rz = q[qOff + 2], rw = q[qOff + 3];
  const tx = t[tOff], ty = t[tOff + 1], tz = t[tOff + 2];
  out[outOff]     = rx;
  out[outOff + 1] = ry;
  out[outOff + 2] = rz;
  out[outOff + 3] = rw;
  out[outOff + 4] =  0.5 * (tx * rw + ty * rz - tz * ry);
  out[outOff + 5] =  0.5 * (-tx * rz + ty * rw + tz * rx);
  out[outOff + 6] =  0.5 * (tx * ry - ty * rx + tz * rw);
  out[outOff + 7] = -0.5 * (tx * rx + ty * ry + tz * rz);
  return out;
}

export function mat4ToDualQuat(m, out = new Float32Array(8), mOff = 0, outOff = 0) {
  mat4ToQuat(m, out, mOff, outOff);
  return quatTransToDualQuat(out, m, out, outOff, mOff + 12, outOff);
}

export function dualQuatNormalize(dq, out = dq, off = 0, outOff = 0) {
  let rx = dq[off], ry = dq[off + 1], rz = dq[off + 2], rw = dq[off + 3];
  let dx = dq[off + 4], dy = dq[off + 5], dz = dq[off + 6], dw = dq[off + 7];
  const len = Math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw);
  if (len <= 1e-12) {
    out[outOff] = 0; out[outOff + 1] = 0; out[outOff + 2] = 0; out[outOff + 3] = 1;
    out[outOff + 4] = 0; out[outOff + 5] = 0; out[outOff + 6] = 0; out[outOff + 7] = 0;
    return out;
  }
  const inv = 1 / len;
  rx *= inv; ry *= inv; rz *= inv; rw *= inv;
  dx *= inv; dy *= inv; dz *= inv; dw *= inv;
  const dot = rx * dx + ry * dy + rz * dz + rw * dw;
  out[outOff]     = rx;
  out[outOff + 1] = ry;
  out[outOff + 2] = rz;
  out[outOff + 3] = rw;
  out[outOff + 4] = dx - dot * rx;
  out[outOff + 5] = dy - dot * ry;
  out[outOff + 6] = dz - dot * rz;
  out[outOff + 7] = dw - dot * rw;
  return out;
}

export function dualQuatToMat4(dq, out = new Float32Array(16), dqOff = 0, outOff = 0) {
  const rx = dq[dqOff], ry = dq[dqOff + 1], rz = dq[dqOff + 2], rw = dq[dqOff + 3];
  const dx = dq[dqOff + 4], dy = dq[dqOff + 5], dz = dq[dqOff + 6], dw = dq[dqOff + 7];
  const x2 = rx + rx, y2 = ry + ry, z2 = rz + rz;
  const xx = rx * x2, xy = rx * y2, xz = rx * z2;
  const yy = ry * y2, yz = ry * z2, zz = rz * z2;
  const wx = rw * x2, wy = rw * y2, wz = rw * z2;
  out[outOff]      = 1 - (yy + zz);
  out[outOff + 1]  = xy + wz;
  out[outOff + 2]  = xz - wy;
  out[outOff + 3]  = 0;
  out[outOff + 4]  = xy - wz;
  out[outOff + 5]  = 1 - (xx + zz);
  out[outOff + 6]  = yz + wx;
  out[outOff + 7]  = 0;
  out[outOff + 8]  = xz + wy;
  out[outOff + 9]  = yz - wx;
  out[outOff + 10] = 1 - (xx + yy);
  out[outOff + 11] = 0;
  out[outOff + 12] = 2 * (rw * dx - dw * rx + ry * dz - rz * dy);
  out[outOff + 13] = 2 * (rw * dy - dw * ry + rz * dx - rx * dz);
  out[outOff + 14] = 2 * (rw * dz - dw * rz + rx * dy - ry * dx);
  out[outOff + 15] = 1;
  return out;
}

export function dualQuatTransformPoint(dq, p, out = [0, 0, 0], dqOff = 0, pOff = 0, outOff = 0) {
  const rx = dq[dqOff], ry = dq[dqOff + 1], rz = dq[dqOff + 2], rw = dq[dqOff + 3];
  const dx = dq[dqOff + 4], dy = dq[dqOff + 5], dz = dq[dqOff + 6], dw = dq[dqOff + 7];
  const px = p[pOff], py = p[pOff + 1], pz = p[pOff + 2];
  const cx = 2 * (ry * pz - rz * py);
  const cy = 2 * (rz * px - rx * pz);
  const cz = 2 * (rx * py - ry * px);
  const tx = 2 * (rw * dx - dw * rx + ry * dz - rz * dy);
  const ty = 2 * (rw * dy - dw * ry + rz * dx - rx * dz);
  const tz = 2 * (rw * dz - dw * rz + rx * dy - ry * dx);
  out[outOff]     = px + rw * cx + (ry * cz - rz * cy) + tx;
  out[outOff + 1] = py + rw * cy + (rz * cx - rx * cz) + ty;
  out[outOff + 2] = pz + rw * cz + (rx * cy - ry * cx) + tz;
  return out;
}

// Hemisphere-aligned 4-bone Dual-Quaternion Skinning over packed vertex buffers (prevents candy-wrapper collapse).
export function skinVerticesDualQuat(positions, normals, joints, weights, dualQuatPalette, outPositions, outNormals = null) {
  const vertCount = (positions.length / 3) | 0;
  for (let v = 0; v < vertCount; v++) {
    const v3 = v * 3, v4 = v * 4;
    let pivotOff = -1;
    for (let k = 0; k < 4; k++) {
      if (weights[v4 + k] > 0) { pivotOff = joints[v4 + k] * 8; break; }
    }
    if (pivotOff < 0) {
      outPositions[v3] = positions[v3]; outPositions[v3 + 1] = positions[v3 + 1]; outPositions[v3 + 2] = positions[v3 + 2];
      if (normals && outNormals) {
        outNormals[v3] = normals[v3]; outNormals[v3 + 1] = normals[v3 + 1]; outNormals[v3 + 2] = normals[v3 + 2];
      }
      continue;
    }
    const prx = dualQuatPalette[pivotOff], pry = dualQuatPalette[pivotOff + 1];
    const prz = dualQuatPalette[pivotOff + 2], prw = dualQuatPalette[pivotOff + 3];
    let rx = 0, ry = 0, rz = 0, rw = 0, dx = 0, dy = 0, dz = 0, dw = 0;
    for (let k = 0; k < 4; k++) {
      const w = weights[v4 + k];
      if (w === 0) continue;
      const o = joints[v4 + k] * 8;
      const qrx = dualQuatPalette[o], qry = dualQuatPalette[o + 1];
      const qrz = dualQuatPalette[o + 2], qrw = dualQuatPalette[o + 3];
      const s = (prx * qrx + pry * qry + prz * qrz + prw * qrw < 0) ? -w : w;
      rx += qrx * s; ry += qry * s; rz += qrz * s; rw += qrw * s;
      dx += dualQuatPalette[o + 4] * s; dy += dualQuatPalette[o + 5] * s;
      dz += dualQuatPalette[o + 6] * s; dw += dualQuatPalette[o + 7] * s;
    }
    const len = Math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw);
    if (len > 1e-12) {
      const inv = 1 / len;
      rx *= inv; ry *= inv; rz *= inv; rw *= inv;
      dx *= inv; dy *= inv; dz *= inv; dw *= inv;
      const dot = rx * dx + ry * dy + rz * dz + rw * dw;
      dx -= dot * rx; dy -= dot * ry; dz -= dot * rz; dw -= dot * rw;
    } else {
      rx = 0; ry = 0; rz = 0; rw = 1; dx = 0; dy = 0; dz = 0; dw = 0;
    }
    const px = positions[v3], py = positions[v3 + 1], pz = positions[v3 + 2];
    const cx = 2 * (ry * pz - rz * py);
    const cy = 2 * (rz * px - rx * pz);
    const cz = 2 * (rx * py - ry * px);
    const tx = 2 * (rw * dx - dw * rx + ry * dz - rz * dy);
    const ty = 2 * (rw * dy - dw * ry + rz * dx - rx * dz);
    const tz = 2 * (rw * dz - dw * rz + rx * dy - ry * dx);
    outPositions[v3]     = px + rw * cx + (ry * cz - rz * cy) + tx;
    outPositions[v3 + 1] = py + rw * cy + (rz * cx - rx * cz) + ty;
    outPositions[v3 + 2] = pz + rw * cz + (rx * cy - ry * cx) + tz;
    if (normals && outNormals) {
      const nx = normals[v3], ny = normals[v3 + 1], nz = normals[v3 + 2];
      const ncx = 2 * (ry * nz - rz * ny);
      const ncy = 2 * (rz * nx - rx * nz);
      const ncz = 2 * (rx * ny - ry * nx);
      outNormals[v3]     = nx + rw * ncx + (ry * ncz - rz * ncy);
      outNormals[v3 + 1] = ny + rw * ncy + (rz * ncx - rx * ncz);
      outNormals[v3 + 2] = nz + rw * ncz + (rx * ncy - ry * ncx);
    }
  }
  return outPositions;
}

// 4-bone Linear Blend Skinning over packed vertex buffers (zero-GC companion to DQS).
export function skinVerticesLBS(positions, normals, joints, weights, jointMatrices, outPositions, outNormals = null) {
  const vertCount = (positions.length / 3) | 0;
  for (let v = 0; v < vertCount; v++) {
    const v3 = v * 3, v4 = v * 4;
    const px = positions[v3], py = positions[v3 + 1], pz = positions[v3 + 2];
    let ox = 0, oy = 0, oz = 0;
    let onx = 0, ony = 0, onz = 0;
    const hasNorm = Boolean(normals && outNormals);
    const nx = hasNorm ? normals[v3] : 0, ny = hasNorm ? normals[v3 + 1] : 0, nz = hasNorm ? normals[v3 + 2] : 0;
    let wSum = 0;
    for (let k = 0; k < 4; k++) {
      const w = weights[v4 + k];
      if (w === 0) continue;
      wSum += w;
      const o = joints[v4 + k] * 16;
      ox += (jointMatrices[o] * px + jointMatrices[o + 4] * py + jointMatrices[o + 8] * pz + jointMatrices[o + 12]) * w;
      oy += (jointMatrices[o + 1] * px + jointMatrices[o + 5] * py + jointMatrices[o + 9] * pz + jointMatrices[o + 13]) * w;
      oz += (jointMatrices[o + 2] * px + jointMatrices[o + 6] * py + jointMatrices[o + 10] * pz + jointMatrices[o + 14]) * w;
      if (hasNorm) {
        onx += (jointMatrices[o] * nx + jointMatrices[o + 4] * ny + jointMatrices[o + 8] * nz) * w;
        ony += (jointMatrices[o + 1] * nx + jointMatrices[o + 5] * ny + jointMatrices[o + 9] * nz) * w;
        onz += (jointMatrices[o + 2] * nx + jointMatrices[o + 6] * ny + jointMatrices[o + 10] * nz) * w;
      }
    }
    if (wSum === 0) {
      outPositions[v3] = px; outPositions[v3 + 1] = py; outPositions[v3 + 2] = pz;
      if (hasNorm) { outNormals[v3] = nx; outNormals[v3 + 1] = ny; outNormals[v3 + 2] = nz; }
    } else {
      outPositions[v3] = ox; outPositions[v3 + 1] = oy; outPositions[v3 + 2] = oz;
      if (hasNorm) {
        const nLen = Math.hypot(onx, ony, onz);
        if (nLen > 1e-12) {
          outNormals[v3] = onx / nLen; outNormals[v3 + 1] = ony / nLen; outNormals[v3 + 2] = onz / nLen;
        } else {
          outNormals[v3] = nx; outNormals[v3 + 1] = ny; outNormals[v3 + 2] = nz;
        }
      }
    }
  }
  return outPositions;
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

/**
 * Multi-joint FABRIK (Forward And Backward Reaching Inverse Kinematics, Aristidou & Lasenby 2011).
 * Supports arbitrary chain length (N >= 2), optional pole target, maxIterations, tolerance, and optional maxAngles.
 */
export function solveFABRIK(positions, targetPos, opts = null) {
  const n = positions?.length ?? 0;
  if (n < 2) throw new RangeError(`solveFABRIK: chain needs at least 2 positions, got ${n}`);
  const maxIterations = Math.max(1, Math.floor(opts?.maxIterations ?? 16));
  const tolerance = Math.max(1e-7, opts?.tolerance ?? 1e-4);
  const polePos = opts?.polePos ?? null;
  const maxAngles = opts?.maxAngles ?? null;

  const p = new Float64Array(n * 3);
  const lengths = new Float64Array(n - 1);
  let totalLen = 0;
  for (let i = 0; i < n; i++) {
    p[i * 3] = positions[i][0];
    p[i * 3 + 1] = positions[i][1];
    p[i * 3 + 2] = positions[i][2];
  }
  for (let i = 0; i < n - 1; i++) {
    const a = i * 3, b = a + 3;
    const len = Math.hypot(p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]);
    lengths[i] = len;
    totalLen += len;
  }

  const r0x = p[0], r0y = p[1], r0z = p[2];
  const tx = targetPos[0], ty = targetPos[1], tz = targetPos[2];
  const toTx = tx - r0x, toTy = ty - r0y, toTz = tz - r0z;
  const distToTarget = Math.hypot(toTx, toTy, toTz);

  if (totalLen < EPS) {
    return {
      positions: Array.from({ length: n }, (_, i) => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]),
      iterations: 0,
      reached: distToTarget <= tolerance,
      error: distToTarget,
    };
  }

  let axisX = 0, axisY = 1, axisZ = 0;
  if (distToTarget > EPS) {
    axisX = toTx / distToTarget; axisY = toTy / distToTarget; axisZ = toTz / distToTarget;
  } else {
    const end = (n - 1) * 3;
    const ex = p[end] - r0x, ey = p[end + 1] - r0y, ez = p[end + 2] - r0z;
    const eLen = Math.hypot(ex, ey, ez);
    if (eLen > EPS) { axisX = ex / eLen; axisY = ey / eLen; axisZ = ez / eLen; }
  }

  let poleDx = 0, poleDy = 0, poleDz = 0, hasPole = false;
  if (polePos) {
    let px = polePos[0] - r0x, py = polePos[1] - r0y, pz = polePos[2] - r0z;
    const proj = px * axisX + py * axisY + pz * axisZ;
    px -= proj * axisX; py -= proj * axisY; pz -= proj * axisZ;
    const pLen = Math.hypot(px, py, pz);
    if (pLen > 1e-6) {
      poleDx = px / pLen; poleDy = py / pLen; poleDz = pz / pLen;
      hasPole = true;
    }
  }

  if (distToTarget >= totalLen - 1e-7) {
    let acc = 0;
    for (let i = 1; i < n; i++) {
      acc += lengths[i - 1];
      p[i * 3] = r0x + axisX * acc;
      p[i * 3 + 1] = r0y + axisY * acc;
      p[i * 3 + 2] = r0z + axisZ * acc;
    }
    const err = Math.abs(distToTarget - totalLen);
    return {
      positions: Array.from({ length: n }, (_, i) => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]),
      iterations: 1,
      reached: err <= Math.max(tolerance, 1e-4 * totalLen),
      error: err,
    };
  }

  // Break collinearity on straight rest chains so FABRIK bends smoothly into the pole plane.
  let maxPerp = 0;
  for (let i = 1; i < n - 1; i++) {
    const vx = p[i * 3] - r0x, vy = p[i * 3 + 1] - r0y, vz = p[i * 3 + 2] - r0z;
    const proj = vx * axisX + vy * axisY + vz * axisZ;
    const perp = Math.hypot(vx - proj * axisX, vy - proj * axisY, vz - proj * axisZ);
    if (perp > maxPerp) maxPerp = perp;
  }
  if (maxPerp < 1e-5 * totalLen && n > 2) {
    let bx = poleDx, by = poleDy, bz = poleDz;
    if (!hasPole) {
      const rx = Math.abs(axisZ) < 0.9 ? 0 : 1, rz = Math.abs(axisZ) < 0.9 ? 1 : 0;
      const proj = rx * axisX + rz * axisZ;
      bx = rx - proj * axisX; by = -proj * axisY; bz = rz - proj * axisZ;
      const bLen = Math.hypot(bx, by, bz) || 1;
      bx /= bLen; by /= bLen; bz /= bLen;
    }
    const nudge = 0.05 * totalLen;
    for (let i = 1; i < n - 1; i++) {
      const s = Math.sin((Math.PI * i) / (n - 1)) * nudge;
      p[i * 3] += bx * s; p[i * 3 + 1] += by * s; p[i * 3 + 2] += bz * s;
    }
  }

  const endOff = (n - 1) * 3;
  let iterations = 0;
  let err = Math.hypot(p[endOff] - tx, p[endOff + 1] - ty, p[endOff + 2] - tz);

  for (let iter = 0; iter < maxIterations; iter++) {
    if (err <= tolerance) break;
    iterations++;

    p[endOff] = tx; p[endOff + 1] = ty; p[endOff + 2] = tz;
    for (let i = n - 2; i >= 0; i--) {
      const a = i * 3, b = a + 3;
      const dx = p[a] - p[b], dy = p[a + 1] - p[b + 1], dz = p[a + 2] - p[b + 2];
      const d = Math.hypot(dx, dy, dz), len = lengths[i];
      if (d > EPS) {
        const s = len / d;
        p[a] = p[b] + dx * s; p[a + 1] = p[b + 1] + dy * s; p[a + 2] = p[b + 2] + dz * s;
      } else {
        p[a] = p[b] - axisX * len; p[a + 1] = p[b + 1] - axisY * len; p[a + 2] = p[b + 2] - axisZ * len;
      }
    }

    p[0] = r0x; p[1] = r0y; p[2] = r0z;
    for (let i = 0; i < n - 1; i++) {
      const a = i * 3, b = a + 3;
      let dx = p[b] - p[a], dy = p[b + 1] - p[a + 1], dz = p[b + 2] - p[a + 2];
      const d = Math.hypot(dx, dy, dz), len = lengths[i];
      if (d > EPS) { dx /= d; dy /= d; dz /= d; } else { dx = axisX; dy = axisY; dz = axisZ; }
      if (maxAngles && i > 0 && Number.isFinite(maxAngles[i]) && maxAngles[i] < Math.PI - 1e-6) {
        const prevA = a - 3;
        let px = p[a] - p[prevA], py = p[a + 1] - p[prevA + 1], pz = p[a + 2] - p[prevA + 2];
        const pLen = Math.hypot(px, py, pz);
        if (pLen > EPS) {
          px /= pLen; py /= pLen; pz /= pLen;
          const cosAng = Math.max(-1, Math.min(1, px * dx + py * dy + pz * dz));
          const maxAng = Math.max(0, maxAngles[i]);
          if (Math.acos(cosAng) > maxAng) {
            const ox = dx - cosAng * px, oy = dy - cosAng * py, oz = dz - cosAng * pz;
            const oLen = Math.hypot(ox, oy, oz);
            if (oLen > EPS) {
              const cM = Math.cos(maxAng), sM = Math.sin(maxAng) / oLen;
              dx = px * cM + ox * sM; dy = py * cM + oy * sM; dz = pz * cM + oz * sM;
            }
          }
        }
      }
      p[b] = p[a] + dx * len; p[b + 1] = p[a + 1] + dy * len; p[b + 2] = p[a + 2] + dz * len;
    }

    err = Math.hypot(p[endOff] - tx, p[endOff + 1] - ty, p[endOff + 2] - tz);
  }

  // Rigid rotation around root->end chord preserves all bone lengths and endpoint while aligning bend to polePos.
  if (hasPole && n > 2) {
    let ux = p[endOff] - r0x, uy = p[endOff + 1] - r0y, uz = p[endOff + 2] - r0z;
    const uLen = Math.hypot(ux, uy, uz);
    if (uLen > 1e-6) {
      ux /= uLen; uy /= uLen; uz /= uLen;
      let tpx = polePos[0] - r0x, tpy = polePos[1] - r0y, tpz = polePos[2] - r0z;
      const proj = tpx * ux + tpy * uy + tpz * uz;
      tpx -= proj * ux; tpy -= proj * uy; tpz -= proj * uz;
      const tpLen = Math.hypot(tpx, tpy, tpz);
      if (tpLen > 1e-6) {
        tpx /= tpLen; tpy /= tpLen; tpz /= tpLen;
        let mx = 0, my = 0, mz = 0;
        for (let i = 1; i < n - 1; i++) {
          const vx = p[i * 3] - r0x, vy = p[i * 3 + 1] - r0y, vz = p[i * 3 + 2] - r0z;
          const d = vx * ux + vy * uy + vz * uz;
          mx += vx - d * ux; my += vy - d * uy; mz += vz - d * uz;
        }
        const mLen = Math.hypot(mx, my, mz);
        if (mLen > 1e-6) {
          mx /= mLen; my /= mLen; mz /= mLen;
          const cosA = Math.max(-1, Math.min(1, mx * tpx + my * tpy + mz * tpz));
          const cx = my * tpz - mz * tpy, cy = mz * tpx - mx * tpz, cz = mx * tpy - my * tpx;
          const angle = Math.atan2(cx * ux + cy * uy + cz * uz, cosA);
          if (Math.abs(angle) > 1e-6) {
            const c = Math.cos(angle), s = Math.sin(angle), omc = 1 - c;
            for (let i = 1; i < n - 1; i++) {
              const o = i * 3;
              const vx = p[o] - r0x, vy = p[o + 1] - r0y, vz = p[o + 2] - r0z;
              const dot = ux * vx + uy * vy + uz * vz;
              const kx = uy * vz - uz * vy, ky = uz * vx - ux * vz, kz = ux * vy - uy * vx;
              p[o]     = r0x + vx * c + kx * s + ux * dot * omc;
              p[o + 1] = r0y + vy * c + ky * s + uy * dot * omc;
              p[o + 2] = r0z + vz * c + kz * s + uz * dot * omc;
            }
          }
        }
      }
    }
  }

  err = Math.hypot(p[endOff] - tx, p[endOff + 1] - ty, p[endOff + 2] - tz);
  return {
    positions: Array.from({ length: n }, (_, i) => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]),
    iterations,
    reached: err <= tolerance * 2,
    error: err,
  };
}
