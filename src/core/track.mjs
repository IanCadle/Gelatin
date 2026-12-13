// Keyframe sampling for glTF-style animation tracks, shared by the animation mixer and the glTF loader.
import { quatNormalize, quatSlerp } from './math.mjs';

/**
 * Sample a track at `time` into out[outOff .. outOff + stride - 1] and return `out`. Allocates only when `out` is null.
 * A track is { path, interpolation: 'LINEAR' | 'STEP' | 'CUBICSPLINE', times, values, stride }. Time is clamped to the keys.
 * `path: 'rotation'` values are quaternions: slerped, and always written unit length.
 */
export function sampleTrack(track, time, out = null, outOff = 0) {
  const { times, values, stride, interpolation } = track;
  const dst = out ?? new Float32Array(stride);
  const last = times.length - 1;
  if (last < 0 || stride === 0) return dst;
  const isRot = track.path === 'rotation', cubic = interpolation === 'CUBICSPLINE';

  // Largest lo with times[lo] <= time, or 0 before the first key.
  let lo = 0, hi = last;
  if (time >= times[last]) lo = last;
  else while (lo + 1 < hi) { const mid = (lo + hi) >>> 1; if (times[mid] <= time) lo = mid; else hi = mid; }
  const dt = lo < last ? times[lo + 1] - times[lo] : 0;
  const s = dt > 1e-12 ? Math.max(0, (time - times[lo]) / dt) : 0;

  if (s === 0 || interpolation === 'STEP') {
    const at = (cubic ? lo * 3 + 1 : lo) * stride;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[at + k];
  } else if (cubic) {
    // Each key stores [in-tangent, value, out-tangent]; tangents are per second.
    const s2 = s * s, s3 = s2 * s, v0 = (lo * 3 + 1) * stride;
    const h00 = 2 * s3 - 3 * s2 + 1, h10 = (s3 - 2 * s2 + s) * dt, h11 = (s3 - s2) * dt;
    for (let k = 0; k < stride; k++) {
      const a = v0 + k;
      dst[outOff + k] = h00 * values[a] + h10 * values[a + stride] + h11 * values[a + stride * 2] + (1 - h00) * values[a + stride * 3];
    }
  } else if (isRot) {
    return quatSlerp(values, values, s, dst, lo * stride, (lo + 1) * stride, outOff);
  } else {
    for (let k = 0, a = lo * stride; k < stride; k++, a++) dst[outOff + k] = values[a] + (values[a + stride] - values[a]) * s;
  }
  if (isRot) quatNormalize(dst, dst, outOff, outOff);
  return dst;
}
