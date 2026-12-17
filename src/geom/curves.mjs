// @gelatin/engine/geom/curves — 3D Spline/Curve Evaluator (Centripetal Catmull-Rom, Cubic Bezier, NURBS),
// Uniform Arc-Length LUT, Wang (2008) Double-Reflection Rotation-Minimizing Frames, and `tubeFromCurve`.
import { clamp } from '../core/index.mjs';
import { buildMeshData } from './derivatives.mjs';
import { validateOpts } from './util.mjs';

const SPLINE_OPTS = new Set(['type', 'points', 'controlPoints', 'closed', 'catmullRomType', 'tension', 'arcLengthDivisions', 'degree', 'knots', 'weights']);
const TUBE_OPTS = new Set(['tubularSegments', 'radialSegments', 'radius', 'radiusFn', 'closed', 'uniform', 'uvScale', 'computeDerivatives']);

function flattenPts(points) {
  let flat = null;
  if (ArrayBuffer.isView(points) || (Array.isArray(points) && typeof points[0] === 'number')) {
    const n = Math.floor(points.length / 3);
    if (n < 2) throw new RangeError('createSpline: need at least 2 3D points');
    flat = Float32Array.from(points.slice(0, n * 3), Number);
  } else {
    if (!Array.isArray(points) || points.length < 2) throw new RangeError('createSpline: need at least 2 3D points');
    flat = new Float32Array(points.length * 3);
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const xyz = Array.isArray(p) || ArrayBuffer.isView(p) ? [p[0], p[1], p[2]] : p && typeof p === 'object' ? [p.x, p.y, p.z] : null;
      if (!xyz) throw new TypeError(`createSpline: invalid point at index ${i}`);
      for (let k = 0; k < 3; k++) flat[i * 3 + k] = Number(xyz[k]);
    }
  }
  const bad = flat.findIndex((v) => !Number.isFinite(v));
  if (bad >= 0) throw new RangeError(`createSpline: point ${Math.floor(bad / 3)} has a non-finite coordinate (${flat[bad]})`);
  return flat;
}

function catmullRomSeg(pts, i0, i1, i2, i3, u, alpha, tension, out) {
  const o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3, o3 = i3 * 3;
  const x0 = pts[o0], y0 = pts[o0 + 1], z0 = pts[o0 + 2];
  const x1 = pts[o1], y1 = pts[o1 + 1], z1 = pts[o1 + 2];
  const x2 = pts[o2], y2 = pts[o2 + 1], z2 = pts[o2 + 2];
  const x3 = pts[o3], y3 = pts[o3 + 1], z3 = pts[o3 + 2];
  if (alpha <= 0) {
    const s = tension, u2 = u * u, u3 = u2 * u;
    const c0 = -s * u3 + 2 * s * u2 - s * u;
    const c1 = (2 - s) * u3 + (s - 3) * u2 + 1;
    const c2 = (s - 2) * u3 + (3 - 2 * s) * u2 + s * u;
    const c3 = s * u3 - s * u2;
    out[0] = c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;
    out[1] = c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3;
    out[2] = c0 * z0 + c1 * z1 + c2 * z2 + c3 * z3;
    return out;
  }
  let dt0 = Math.pow(Math.hypot(x1 - x0, y1 - y0, z1 - z0), alpha);
  let dt1 = Math.pow(Math.hypot(x2 - x1, y2 - y1, z2 - z1), alpha);
  let dt2 = Math.pow(Math.hypot(x3 - x2, y3 - y2, z3 - z2), alpha);
  if (dt1 < 1e-6) dt1 = 1;
  if (dt0 < 1e-6) dt0 = dt1;
  if (dt2 < 1e-6) dt2 = dt1;
  const t1 = dt0, t2 = t1 + dt1, t3 = t2 + dt2;
  const t = t1 + u * dt1;
  const f01 = (t - 0) / t1, f12 = (t - t1) / dt1, f23 = (t - t2) / dt2;
  const a1x = x0 + (x1 - x0) * f01, a1y = y0 + (y1 - y0) * f01, a1z = z0 + (z1 - z0) * f01;
  const a2x = x1 + (x2 - x1) * f12, a2y = y1 + (y2 - y1) * f12, a2z = z1 + (z2 - z1) * f12;
  const a3x = x2 + (x3 - x2) * f23, a3y = y2 + (y3 - y2) * f23, a3z = z2 + (z3 - z2) * f23;
  const g02 = (t - 0) / t2, g13 = (t - t1) / (t3 - t1);
  const b1x = a1x + (a2x - a1x) * g02, b1y = a1y + (a2y - a1y) * g02, b1z = a1z + (a2z - a1z) * g02;
  const b2x = a2x + (a3x - a2x) * g13, b2y = a2y + (a3y - a2y) * g13, b2z = a2z + (a3z - a2z) * g13;
  out[0] = b1x + (b2x - b1x) * f12;
  out[1] = b1y + (b2y - b1y) * f12;
  out[2] = b1z + (b2z - b1z) * f12;
  return out;
}

function cubicBezierSeg(pts, base, u, out) {
  const o0 = base * 3, o1 = (base + 1) * 3, o2 = (base + 2) * 3, o3 = (base + 3) * 3;
  const m = 1 - u, m2 = m * m, u2 = u * u;
  const b0 = m2 * m, b1 = 3 * m2 * u, b2 = 3 * m * u2, b3 = u2 * u;
  out[0] = b0 * pts[o0] + b1 * pts[o1] + b2 * pts[o2] + b3 * pts[o3];
  out[1] = b0 * pts[o0 + 1] + b1 * pts[o1 + 1] + b2 * pts[o2 + 1] + b3 * pts[o3 + 1];
  out[2] = b0 * pts[o0 + 2] + b1 * pts[o1 + 2] + b2 * pts[o2 + 2] + b3 * pts[o3 + 2];
  return out;
}

function cubicBezierDeriv(pts, base, u, out) {
  const o0 = base * 3, o1 = (base + 1) * 3, o2 = (base + 2) * 3, o3 = (base + 3) * 3;
  const m = 1 - u, c0 = 3 * m * m, c1 = 6 * m * u, c2 = 3 * u * u;
  out[0] = c0 * (pts[o1] - pts[o0]) + c1 * (pts[o2] - pts[o1]) + c2 * (pts[o3] - pts[o2]);
  out[1] = c0 * (pts[o1 + 1] - pts[o0 + 1]) + c1 * (pts[o2 + 1] - pts[o1 + 1]) + c2 * (pts[o3 + 1] - pts[o2 + 1]);
  out[2] = c0 * (pts[o1 + 2] - pts[o0 + 2]) + c1 * (pts[o2 + 2] - pts[o1 + 2]) + c2 * (pts[o3 + 2] - pts[o2 + 2]);
  return out;
}

function buildClampedKnots(n, p) {
  const m = n + p + 1, knots = new Float32Array(m), interior = n - p;
  for (let i = 0; i <= p; i++) knots[i] = 0;
  for (let i = 1; i < interior; i++) knots[p + i] = i / interior;
  for (let i = n; i < m; i++) knots[i] = 1;
  return knots;
}

function findKnotSpan(n, p, u, knots) {
  if (u >= knots[n]) return n - 1;
  if (u <= knots[p]) return p;
  let lo = p, hi = n;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (u < knots[mid]) hi = mid; else lo = mid;
  }
  return lo;
}

/**
 * Create a 3D spline evaluator (`'catmull-rom' | 'bezier' | 'nurbs'`) with zero-alloc evaluation,
 * lazy uniform arc-length LUT, analytic/central tangents, and Wang (2008) Rotation-Minimizing Frames.
 */
export function createSpline(opts = {}) {
  validateOpts('createSpline', opts, SPLINE_OPTS);
  opts ??= {};
  const type = String(opts.type ?? 'catmull-rom').toLowerCase();
  if (!['catmull-rom', 'bezier', 'nurbs'].includes(type)) throw new RangeError(`createSpline: type must be 'catmull-rom', 'bezier' or 'nurbs', got ${JSON.stringify(opts.type)}`);
  const closed = Boolean(opts.closed);
  const rawPts = flattenPts(opts.points ?? opts.controlPoints);
  const count = rawPts.length / 3;
  const crType = String(opts.catmullRomType ?? 'centripetal').toLowerCase();
  const alpha = crType === 'chordal' ? 1.0 : crType === 'catmullrom' ? 0.0 : 0.5;
  const tension = Number.isFinite(opts.tension) ? opts.tension : 0.5;
  const arcDivs = Math.max(16, (opts.arcLengthDivisions ?? 200) | 0);

  let nurbsDegree = 0, nurbsKnots = null, nurbsWeights = null, nurbsBasis = null, nurbsLeft = null, nurbsRight = null, nurbsPts = rawPts, nurbsCount = count;
  if (type === 'nurbs') {
    nurbsDegree = clamp((opts.degree ?? 3) | 0, 1, count - 1);
    if (closed && !opts.knots) {
      // Wrap `p` control points & use uniform unclamped periodic knot domain `[knots[p], knots[n]]`.
      const p = nurbsDegree;
      nurbsCount = count + p;
      nurbsPts = new Float32Array(nurbsCount * 3);
      for (let i = 0; i < nurbsCount; i++) {
        const s = (i % count) * 3, d = i * 3;
        nurbsPts[d] = rawPts[s]; nurbsPts[d + 1] = rawPts[s + 1]; nurbsPts[d + 2] = rawPts[s + 2];
      }
      nurbsKnots = new Float32Array(nurbsCount + p + 1);
      for (let i = 0; i < nurbsKnots.length; i++) nurbsKnots[i] = i;
      const wIn = opts.weights;
      nurbsWeights = new Float32Array(nurbsCount);
      for (let i = 0; i < nurbsCount; i++) nurbsWeights[i] = wIn ? (Number(wIn[i % count]) || 1) : 1;
    } else {
      nurbsKnots = opts.knots ? Float32Array.from(opts.knots) : buildClampedKnots(count, nurbsDegree);
      if (nurbsKnots.length !== count + nurbsDegree + 1) {
        throw new RangeError(`nurbsSpline: expected ${count + nurbsDegree + 1} knots, got ${nurbsKnots.length}`);
      }
      nurbsWeights = new Float32Array(count);
      for (let i = 0; i < count; i++) nurbsWeights[i] = opts.weights ? (Number(opts.weights[i]) || 1) : 1;
    }
    nurbsBasis = new Float32Array(nurbsDegree + 1);
    nurbsLeft = new Float32Array(nurbsDegree + 1);
    nurbsRight = new Float32Array(nurbsDegree + 1);
  }

  let bezPts = rawPts, bezSegs = 1;
  if (type === 'bezier') {
    if (closed && count >= 3 && count % 3 === 0) {
      bezPts = new Float32Array((count + 1) * 3);
      bezPts.set(rawPts, 0);
      bezPts[count * 3] = rawPts[0]; bezPts[count * 3 + 1] = rawPts[1]; bezPts[count * 3 + 2] = rawPts[2];
      bezSegs = count / 3;
    } else {
      if (count < 4 || (count - 1) % 3 !== 0) {
        throw new RangeError(`cubicBezierSpline: expected 3*k + 1 control points (got ${count})`);
      }
      bezSegs = (count - 1) / 3;
    }
  }

  const evalPoint = (tIn, out = [0, 0, 0]) => {
    const t = closed ? ((tIn % 1) + 1) % 1 : clamp(tIn, 0, 1);
    if (type === 'bezier') {
      const scaled = t * bezSegs;
      const seg = Math.min(bezSegs - 1, Math.floor(scaled));
      return cubicBezierSeg(bezPts, seg * 3, scaled - seg, out);
    }
    if (type === 'nurbs') {
      const p = nurbsDegree, n = nurbsCount, K = nurbsKnots;
      const uMin = K[p], uMax = K[n], u = uMin + t * (uMax - uMin);
      const span = findKnotSpan(n, p, u, K);
      nurbsBasis[0] = 1;
      for (let j = 1; j <= p; j++) {
        nurbsLeft[j] = u - K[span + 1 - j];
        nurbsRight[j] = K[span + j] - u;
        let saved = 0;
        for (let r = 0; r < j; r++) {
          const denom = nurbsRight[r + 1] + nurbsLeft[j - r];
          const temp = denom > 1e-12 ? nurbsBasis[r] / denom : 0;
          nurbsBasis[r] = saved + nurbsRight[r + 1] * temp;
          saved = nurbsLeft[j - r] * temp;
        }
        nurbsBasis[j] = saved;
      }
      let wx = 0, wy = 0, wz = 0, wSum = 0;
      for (let j = 0; j <= p; j++) {
        const idx = span - p + j, bw = nurbsBasis[j] * nurbsWeights[idx], o = idx * 3;
        wx += bw * nurbsPts[o]; wy += bw * nurbsPts[o + 1]; wz += bw * nurbsPts[o + 2];
        wSum += bw;
      }
      const invW = wSum > 1e-12 ? 1 / wSum : 1;
      out[0] = wx * invW; out[1] = wy * invW; out[2] = wz * invW;
      return out;
    }
    // Catmull-Rom
    const segs = closed ? count : count - 1;
    const scaled = t * segs;
    let seg = Math.floor(scaled), u = scaled - seg;
    if (seg >= segs) { seg = segs - 1; u = 1; }
    let i0, i1, i2, i3;
    if (closed) {
      i0 = (seg - 1 + count) % count; i1 = seg % count; i2 = (seg + 1) % count; i3 = (seg + 2) % count;
    } else {
      i1 = seg; i2 = seg + 1; i0 = Math.max(0, seg - 1); i3 = Math.min(count - 1, seg + 2);
    }
    return catmullRomSeg(rawPts, i0, i1, i2, i3, u, alpha, tension, out);
  };

  let lut = null;
  const _pA = new Float32Array(3), _pB = new Float32Array(3);
  const ensureLut = () => {
    if (lut) return lut;
    lut = new Float32Array(arcDivs + 1);
    evalPoint(0, _pA);
    let total = 0;
    lut[0] = 0;
    for (let i = 1; i <= arcDivs; i++) {
      evalPoint(i / arcDivs, _pB);
      total += Math.hypot(_pB[0] - _pA[0], _pB[1] - _pA[1], _pB[2] - _pA[2]);
      lut[i] = total;
      _pA[0] = _pB[0]; _pA[1] = _pB[1]; _pA[2] = _pB[2];
    }
    return lut;
  };

  const getUtoT = (uIn) => {
    const u = closed ? ((uIn % 1) + 1) % 1 : clamp(uIn, 0, 1);
    const L = ensureLut(), total = L[arcDivs];
    if (total <= 1e-12) return u;
    const target = u * total;
    let lo = 0, hi = arcDivs;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (L[mid] < target) lo = mid; else hi = mid;
    }
    const span = L[hi] - L[lo];
    const frac = span > 1e-12 ? (target - L[lo]) / span : 0;
    return (lo + frac) / arcDivs;
  };

  const getPointAt = (u, out = [0, 0, 0]) => evalPoint(getUtoT(u), out);

  const getTangent = (tIn, out = [0, 0, 0]) => {
    const t = closed ? ((tIn % 1) + 1) % 1 : clamp(tIn, 0, 1);
    if (type === 'bezier') {
      const scaled = t * bezSegs;
      const seg = Math.min(bezSegs - 1, Math.floor(scaled));
      cubicBezierDeriv(bezPts, seg * 3, scaled - seg, out);
      const len = Math.hypot(out[0], out[1], out[2]);
      if (len > 1e-9) { out[0] /= len; out[1] /= len; out[2] /= len; return out; }
    }
    const eps = 1e-4;
    const t0 = closed ? t - eps : Math.max(0, t - eps);
    const t1 = closed ? t + eps : Math.min(1, t + eps);
    evalPoint(t0, _pA);
    evalPoint(t1, _pB);
    const dx = _pB[0] - _pA[0], dy = _pB[1] - _pA[1], dz = _pB[2] - _pA[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    out[0] = dx / len; out[1] = dy / len; out[2] = dz / len;
    return out;
  };

  const getTangentAt = (u, out = [0, 0, 0]) => getTangent(getUtoT(u), out);

  const getLength = () => ensureLut()[arcDivs];

  const samplePoints = (sampleCount = 64, uniform = true) => {
    const n = Math.max(2, sampleCount | 0);
    const out = new Float32Array(n * 3);
    const denom = closed ? n : (n - 1);
    for (let i = 0; i < n; i++) {
      const s = i / denom;
      if (uniform) getPointAt(s, _pA); else evalPoint(s, _pA);
      const o = i * 3;
      out[o] = _pA[0]; out[o + 1] = _pA[1]; out[o + 2] = _pA[2];
    }
    return out;
  };

  /**
   * Wang, Jüttler, Zheng & Liu (2008) double-reflection Rotation-Minimizing Frames (RMF):
   * zero Frenet inflection flips on planar S-curves and vertical loops + closed-curve twist closure.
   */
  const getFrames = (segments = 64, frameOpts = {}) => {
    const segs = Math.max(2, segments | 0);
    const uniform = frameOpts.uniform !== false;
    const pts = new Float32Array((segs + 1) * 3);
    const tangents = new Float32Array((segs + 1) * 3);
    const normals = new Float32Array((segs + 1) * 3);
    const binormals = new Float32Array((segs + 1) * 3);
    const isClosed = Boolean(frameOpts.closed ?? closed);

    for (let i = 0; i <= segs; i++) {
      const s = i / segs;
      const o = i * 3;
      if (uniform) { getPointAt(s, _pA); getTangentAt(s, _pB); } else { evalPoint(s, _pA); getTangent(s, _pB); }
      pts[o] = _pA[0]; pts[o + 1] = _pA[1]; pts[o + 2] = _pA[2];
      tangents[o] = _pB[0]; tangents[o + 1] = _pB[1]; tangents[o + 2] = _pB[2];
    }

    // Initial orthonormal reference normal perpendicular to T0
    const t0x = tangents[0], t0y = tangents[1], t0z = tangents[2];
    let rx = frameOpts.up ? frameOpts.up[0] : (Math.abs(t0y) < 0.9 ? 0 : 1);
    let ry = frameOpts.up ? frameOpts.up[1] : (Math.abs(t0y) < 0.9 ? 1 : 0);
    let rz = frameOpts.up ? frameOpts.up[2] : 0;
    const d0 = rx * t0x + ry * t0y + rz * t0z;
    rx -= d0 * t0x; ry -= d0 * t0y; rz -= d0 * t0z;
    let rLen = Math.hypot(rx, ry, rz);
    if (rLen < 1e-6) {
      rx = Math.abs(t0x) < 0.9 ? 1 : 0; ry = 0; rz = Math.abs(t0x) < 0.9 ? 0 : 1;
      const d1 = rx * t0x + ry * t0y + rz * t0z;
      rx -= d1 * t0x; ry -= d1 * t0y; rz -= d1 * t0z;
      rLen = Math.hypot(rx, ry, rz) || 1;
    }
    rx /= rLen; ry /= rLen; rz /= rLen;
    normals[0] = rx; normals[1] = ry; normals[2] = rz;
    binormals[0] = t0y * rz - t0z * ry;
    binormals[1] = t0z * rx - t0x * rz;
    binormals[2] = t0x * ry - t0y * rx;

    // Double-reflection parallel transport (Wang et al. 2008, Eq. 5)
    for (let i = 0; i < segs; i++) {
      const o = i * 3, n = (i + 1) * 3;
      const v1x = pts[n] - pts[o], v1y = pts[n + 1] - pts[o + 1], v1z = pts[n + 2] - pts[o + 2];
      const c1 = v1x * v1x + v1y * v1y + v1z * v1z;
      let rLx = normals[o], rLy = normals[o + 1], rLz = normals[o + 2];
      let tLx = tangents[o], tLy = tangents[o + 1], tLz = tangents[o + 2];
      if (c1 > 1e-12) {
        const kR = (2 / c1) * (v1x * rLx + v1y * rLy + v1z * rLz);
        rLx -= kR * v1x; rLy -= kR * v1y; rLz -= kR * v1z;
        const kT = (2 / c1) * (v1x * tLx + v1y * tLy + v1z * tLz);
        tLx -= kT * v1x; tLy -= kT * v1y; tLz -= kT * v1z;
      }
      const tNx = tangents[n], tNy = tangents[n + 1], tNz = tangents[n + 2];
      const v2x = tNx - tLx, v2y = tNy - tLy, v2z = tNz - tLz;
      const c2 = v2x * v2x + v2y * v2y + v2z * v2z;
      let rNx = rLx, rNy = rLy, rNz = rLz;
      if (c2 > 1e-12) {
        const k2 = (2 / c2) * (v2x * rLx + v2y * rLy + v2z * rLz);
        rNx -= k2 * v2x; rNy -= k2 * v2y; rNz -= k2 * v2z;
      }
      // Re-orthogonalize against T_{i+1} to prevent floating drift over long curves
      const proj = rNx * tNx + rNy * tNy + rNz * tNz;
      rNx -= proj * tNx; rNy -= proj * tNy; rNz -= proj * tNz;
      const rnL = Math.hypot(rNx, rNy, rNz) || 1;
      rNx /= rnL; rNy /= rnL; rNz /= rnL;
      normals[n] = rNx; normals[n + 1] = rNy; normals[n + 2] = rNz;
      binormals[n] = tNy * rNz - tNz * rNy;
      binormals[n + 1] = tNz * rNx - tNx * rNz;
      binormals[n + 2] = tNx * rNy - tNy * rNx;
    }

    // Closed-curve twist closure so start and end frames match seamlessly
    if (isClosed) {
      const end = segs * 3;
      const dotN = clamp(normals[0] * normals[end] + normals[1] * normals[end + 1] + normals[2] * normals[end + 2], -1, 1);
      const dotB = binormals[0] * normals[end] + binormals[1] * normals[end + 1] + binormals[2] * normals[end + 2];
      const twist = Math.atan2(dotB, dotN);
      if (Math.abs(twist) > 1e-6) {
        for (let i = 1; i <= segs; i++) {
          const o = i * 3, a = -twist * (i / segs), ca = Math.cos(a), sa = Math.sin(a);
          const nx = normals[o], ny = normals[o + 1], nz = normals[o + 2];
          const bx = binormals[o], by = binormals[o + 1], bz = binormals[o + 2];
          normals[o] = nx * ca + bx * sa; normals[o + 1] = ny * ca + by * sa; normals[o + 2] = nz * ca + bz * sa;
          binormals[o] = bx * ca - nx * sa; binormals[o + 1] = by * ca - ny * sa; binormals[o + 2] = bz * ca - nz * sa;
        }
      }
    }
    return { points: pts, tangents, normals, binormals };
  };

  const api = {
    type, closed, pointCount: count,
    evaluate: evalPoint, getPoint: evalPoint, getPointAt, getTangent, getTangentAt,
    getLength, getUtoT, getFrames, samplePoints,
    toTube(tubeOpts = {}) { return tubeFromCurve(api, tubeOpts); },
  };
  return api;
}

export const catmullRomSpline = (points, opts = {}) => createSpline({ ...opts, type: 'catmull-rom', points });
export const cubicBezierSpline = (points, opts = {}) => createSpline({ ...opts, type: 'bezier', points });
export const nurbsSpline = (controlPoints, opts = {}) => createSpline({ ...opts, type: 'nurbs', controlPoints });

/** Build a smooth, twist-free tubular `MeshData` along any `createSpline` curve using Wang (2008) RMF frames. */
export function tubeFromCurve(spline, opts = {}) {
  validateOpts('tubeFromCurve', opts, TUBE_OPTS);
  opts ??= {};
  const segs = Math.max(2, (opts.tubularSegments ?? 64) | 0);
  const radSegs = Math.max(3, (opts.radialSegments ?? 8) | 0);
  const baseRadius = Math.max(1e-5, Number(opts.radius ?? 0.1));
  const radiusFn = typeof opts.radiusFn === 'function' ? opts.radiusFn : null;
  const closed = Boolean(opts.closed ?? spline.closed);
  const uvScale = Array.isArray(opts.uvScale) ? opts.uvScale : [Number(opts.uvScale) || 1, Number(opts.uvScale) || 1];
  const { points, normals, binormals } = spline.getFrames(segs, { closed, uniform: opts.uniform !== false });

  const ringCols = radSegs + 1;
  const vCount = (segs + 1) * ringCols;
  const positions = new Float32Array(vCount * 3);
  const vNormals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const indices = new Uint32Array(segs * radSegs * 6);

  for (let i = 0; i <= segs; i++) {
    const u = i / segs, o = i * 3;
    const cx = points[o], cy = points[o + 1], cz = points[o + 2];
    const nx = normals[o], ny = normals[o + 1], nz = normals[o + 2];
    const bx = binormals[o], by = binormals[o + 1], bz = binormals[o + 2];
    const rv = radiusFn ? Number(radiusFn(u)) : baseRadius;
    const r = Number.isFinite(rv) ? Math.max(1e-5, rv) : baseRadius;
    for (let j = 0; j <= radSegs; j++) {
      const v = j / radSegs, ang = v * Math.PI * 2, ca = Math.cos(ang), sa = Math.sin(ang);
      const dx = nx * ca + bx * sa, dy = ny * ca + by * sa, dz = nz * ca + bz * sa;
      const vi = i * ringCols + j, vo = vi * 3, uo = vi * 2;
      positions[vo] = cx + dx * r; positions[vo + 1] = cy + dy * r; positions[vo + 2] = cz + dz * r;
      vNormals[vo] = dx; vNormals[vo + 1] = dy; vNormals[vo + 2] = dz;
      uvs[uo] = u * uvScale[0]; uvs[uo + 1] = v * uvScale[1];
    }
  }
  let idx = 0;
  for (let i = 0; i < segs; i++) {
    for (let j = 0; j < radSegs; j++) {
      const a = i * ringCols + j, b = (i + 1) * ringCols + j, c = b + 1, d = a + 1;
      indices[idx++] = a; indices[idx++] = d; indices[idx++] = b;
      indices[idx++] = b; indices[idx++] = d; indices[idx++] = c;
    }
  }
  return buildMeshData({ positions, normals: vNormals, uvs, indices, computeDerivatives: opts.computeDerivatives !== false });
}
