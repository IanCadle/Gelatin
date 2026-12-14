// Keyframe sampling for glTF-style animation tracks, shared by the animation mixer and the glTF loader.
import { quatNormalize, quatSlerp } from './math.mjs';

function readCursor(cursor, off) {
  if (ArrayBuffer.isView(cursor)) return cursor[off] | 0;
  if (cursor.indices) return cursor.indices[cursor.offset ?? off] | 0;
  return cursor.index | 0;
}

function writeCursor(cursor, off, idx) {
  if (ArrayBuffer.isView(cursor)) cursor[off] = idx;
  else if (cursor.indices) cursor.indices[cursor.offset ?? off] = idx;
  else cursor.index = idx;
}

/** Allocate a zero-GC Int32Array playback cursor buffer for `count` tracks. */
export function createTrackCursor(count = 1) {
  return new Int32Array(Math.max(1, count | 0));
}

/**
 * Find the largest keyframe index `lo` with `times[lo] <= time`, or `0` before the first key.
 * When `cursor` is provided (`{ index }`, `Int32Array`, or `{ indices, offset }`), checks the current,
 * next, previous, and wrap-to-start segments in O(1) before falling back to binary search, updating `cursor` in place.
 */
export function findKeyframeSegment(times, time, cursor = null, cursorOff = 0) {
  const last = times.length - 1;
  if (last <= 0) {
    if (cursor) writeCursor(cursor, cursorOff, 0);
    return 0;
  }
  let lo = 0;
  let hi = last;
  if (cursor) {
    const hint = readCursor(cursor, cursorOff);
    if (hint >= 0 && hint < last) {
      const tLo = times[hint];
      const tHi = times[hint + 1];
      if (tLo <= time && time < tHi) {
        return hint; // cursor already holds hint
      }
      if (time >= tHi && hint + 1 < last && time < times[hint + 2]) {
        lo = hint + 1;
        writeCursor(cursor, cursorOff, lo);
        return lo;
      }
      if (time < tLo && hint > 0 && times[hint - 1] <= time) {
        lo = hint - 1;
        writeCursor(cursor, cursorOff, lo);
        return lo;
      }
      if (time >= times[last]) {
        writeCursor(cursor, cursorOff, last);
        return last;
      }
      if (time < times[0]) {
        writeCursor(cursor, cursorOff, 0);
        return 0;
      }
      if (times[0] <= time && time < times[1]) {
        writeCursor(cursor, cursorOff, 0);
        return 0;
      }
      if (time >= tHi) lo = hint + 1;
      else hi = hint;
    } else if (time >= times[last]) {
      writeCursor(cursor, cursorOff, last);
      return last;
    } else if (time < times[0]) {
      writeCursor(cursor, cursorOff, 0);
      return 0;
    } else if (hint === last && times[last - 1] <= time) {
      lo = last - 1;
      writeCursor(cursor, cursorOff, lo);
      return lo;
    } else if (times[0] <= time && time < times[1]) {
      writeCursor(cursor, cursorOff, 0);
      return 0;
    }
    while (lo + 1 < hi) {
      const mid = (lo + hi) >>> 1;
      if (times[mid] <= time) lo = mid;
      else hi = mid;
    }
    writeCursor(cursor, cursorOff, lo);
    return lo;
  }
  if (time >= times[last]) return last;
  if (time < times[0]) return 0;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= time) lo = mid;
    else hi = mid;
  }
  return lo;
}

/**
 * Sample a track at `time` into out[outOff .. outOff + stride - 1] and return `out`. Allocates only when `out` is null.
 * A track is { path, interpolation: 'LINEAR' | 'STEP' | 'CUBICSPLINE', times, values, stride }. Time is clamped to the keys.
 * `path: 'rotation'` values are quaternions: slerped, and always written unit length.
 * Optional `cursor` (`{ index }`, `Int32Array`, or `{ indices, offset }`) accelerates sequential playback to O(1).
 */
export function sampleTrack(track, time, out = null, outOff = 0, cursor = null, cursorOff = 0) {
  const { times, values, stride, interpolation } = track;
  const dst = out ?? new Float32Array(stride);
  const last = times.length - 1;
  if (last < 0 || stride === 0) return dst;
  const isRot = track.path === 'rotation', cubic = interpolation === 'CUBICSPLINE';

  const lo = findKeyframeSegment(times, time, cursor, cursorOff);
  const tLo = times[lo];
  const dt = lo < last ? times[lo + 1] - tLo : 0;
  const s = dt > 1e-12 ? Math.max(0, (time - tLo) / dt) : 0;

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
