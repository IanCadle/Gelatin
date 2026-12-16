// @gelatin/engine/fx/trail — Wave 6 B6 Zero-GC Camera-Facing Dynamic Ribbon Trails
// Streams preallocated ribbon vertices in-place via Wave 5 `updateMeshVertices` (`0` index/pipeline rebuilds, `0 B` in `/fx`).
import { parseColorLinear } from '../core/index.mjs';

let _trailSeq = 0;

function resolveRgba(c, out) {
  if (Array.isArray(c) || ArrayBuffer.isView(c)) {
    out[0] = c[0] ?? 1; out[1] = c[1] ?? 1; out[2] = c[2] ?? 1; out[3] = c[3] ?? 1;
    return out;
  }
  const lin = parseColorLinear(c ?? '#ffffff');
  out[0] = lin[0]; out[1] = lin[1]; out[2] = lin[2]; out[3] = 1;
  return out;
}

/**
 * Create a dynamic camera-facing (or fixed-up) ribbon trail backed by a zero-GC ring buffer
 * streaming in-place through Wave 5 `viewer.updateMeshVertices(...)`.
 */
export function createRibbonTrail(viewer, opts = {}) {
  const id = String(opts.id ?? `trail_${++_trailSeq}`);
  const maxPoints = Math.max(2, (opts.maxPoints ?? 64) | 0);
  const lifetime = opts.lifetime === Infinity ? Infinity : Math.max(1e-4, Number(opts.lifetime ?? 0.6));
  const minDistance = Math.max(0, Number(opts.minDistance ?? 0.05));
  const widthSpec = opts.width ?? 0.15;
  const colorSpec = opts.color ?? '#ffffff';
  const baseOpacity = Number.isFinite(opts.opacity) ? opts.opacity : 1;
  const billboard = opts.billboard !== false;
  const fixedUp = opts.up ?? [0, 1, 0];
  const uvMode = opts.uvMode === 'tile' ? 'tile' : 'stretch';
  const uvTileLength = Math.max(1e-4, Number(opts.uvTileLength ?? 1.0));
  const uvScrollSpeed = Number(opts.uvScrollSpeed ?? 0);

  // Fixed ring storage (newest at head, oldest at tail) — 0 per-frame heap allocations!
  const ringPos = new Float32Array(maxPoints * 3);
  const ringAge = new Float32Array(maxPoints);
  const ringWidth = new Float32Array(maxPoints);
  const ringCol = new Uint8Array(maxPoints * 4);
  const ringDist = new Float32Array(maxPoints);
  let start = 0, count = 0, totalDist = 0, uvScroll = 0;

  // Preallocated strip mesh uploaded once; unused tail vertices degenerate to the oldest active point.
  const vertCount = maxPoints * 2;
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Uint8Array(vertCount * 4);
  const indices = new Uint32Array((maxPoints - 1) * 6);
  for (let i = 0; i < maxPoints - 1; i++) {
    const a = i * 2, b = a + 1, c = a + 2, d = a + 3, o = i * 6;
    indices[o] = a; indices[o + 1] = b; indices[o + 2] = c;
    indices[o + 3] = b; indices[o + 4] = d; indices[o + 5] = c;
  }
  for (let i = 0; i < vertCount; i++) normals[i * 3 + 1] = 1;

  const mesh = { positions, normals, uvs, colors, indices, topology: 'triangle-list' };
  const mat = {
    color: [1, 1, 1],
    unlit: true,
    doubleSided: true,
    opacity: baseOpacity,
    blending: opts.blending === 'additive' ? 'additive' : (opts.blending ?? 'normal'),
    depthTest: opts.depthTest !== false,
    depthWrite: Boolean(opts.depthWrite ?? false),
    ...(opts.texture ? { baseColorTexture: opts.texture } : {}),
  };

  let attached = false, disposed = false, visible = true, dirty = false;
  if (viewer && typeof viewer.add === 'function') {
    viewer.add({ id, mesh, material: mat, castShadow: false });
    attached = true;
  }

  const _rgba = new Float32Array(4);
  const evalBaseCol = typeof colorSpec === 'function' ? null : resolveRgba(colorSpec, new Float32Array(4));

  const ringIdx = (logical) => (start + logical) % maxPoints;

  const writeZeroedMesh = () => {
    positions.fill(0);
    colors.fill(0);
    if (attached && !disposed) viewer.updateMeshVertices?.(id, { positions, normals, uvs, colors });
  };

  const emit = (pos, emitOpts = null) => {
    if (disposed || !pos) return false;
    const px = Number(pos[0] ?? pos.x) || 0;
    const py = Number(pos[1] ?? pos.y) || 0;
    const pz = Number(pos[2] ?? pos.z) || 0;
    if (count > 0 && !emitOpts?.force) {
      const h = ringIdx(count - 1) * 3;
      const dist = Math.hypot(px - ringPos[h], py - ringPos[h + 1], pz - ringPos[h + 2]);
      if (dist < minDistance) return false;
      totalDist += dist;
    } else if (count > 0) {
      const h = ringIdx(count - 1) * 3;
      totalDist += Math.hypot(px - ringPos[h], py - ringPos[h + 1], pz - ringPos[h + 2]);
    }
    let slot;
    if (count < maxPoints) {
      slot = ringIdx(count);
      count++;
    } else {
      slot = start;
      start = (start + 1) % maxPoints;
    }
    const o = slot * 3;
    ringPos[o] = px; ringPos[o + 1] = py; ringPos[o + 2] = pz;
    ringAge[slot] = 0;
    ringWidth[slot] = emitOpts?.width != null ? Number(emitOpts.width) : -1;
    ringDist[slot] = totalDist;
    const c = emitOpts?.color != null ? resolveRgba(emitOpts.color, _rgba) : (evalBaseCol ?? resolveRgba(colorSpec(0), _rgba));
    const co = slot * 4;
    ringCol[co] = Math.round(Math.max(0, Math.min(1, c[0])) * 255);
    ringCol[co + 1] = Math.round(Math.max(0, Math.min(1, c[1])) * 255);
    ringCol[co + 2] = Math.round(Math.max(0, Math.min(1, c[2])) * 255);
    ringCol[co + 3] = Math.round(Math.max(0, Math.min(1, c[3])) * 255);
    dirty = true;
    return true;
  };

  const step = (dt = 0) => {
    if (disposed) return 0;
    const d = Math.max(0, Number(dt) || 0);
    if (d > 0) uvScroll += d * uvScrollSpeed;

    if (d > 0 && count > 0 && Number.isFinite(lifetime)) {
      for (let i = 0; i < count; i++) ringAge[ringIdx(i)] += d;
      while (count > 0 && ringAge[start] > lifetime) {
        start = (start + 1) % maxPoints;
        count--;
      }
      dirty = true;
    }
    if (count < 2) {
      if (dirty) { writeZeroedMesh(); dirty = false; }
      return count;
    }

    const cam = viewer?.getCamera?.();
    const cx = cam?.eye?.[0] ?? 0, cy = cam?.eye?.[1] ?? 0, cz = cam?.eye?.[2] ?? 5;
    const tailDist = ringDist[ringIdx(0)];
    const invSpan = Math.max(ringDist[ringIdx(count - 1)] - tailDist, 1e-5);

    for (let i = 0; i < count; i++) {
      const slot = ringIdx(i), po = slot * 3;
      const px = ringPos[po], py = ringPos[po + 1], pz = ringPos[po + 2];
      const prevSlot = ringIdx(Math.max(0, i - 1)) * 3;
      const nextSlot = ringIdx(Math.min(count - 1, i + 1)) * 3;
      let tx = ringPos[nextSlot] - ringPos[prevSlot];
      let ty = ringPos[nextSlot + 1] - ringPos[prevSlot + 1];
      let tz = ringPos[nextSlot + 2] - ringPos[prevSlot + 2];
      const tLen = Math.hypot(tx, ty, tz);
      if (tLen > 1e-7) { tx /= tLen; ty /= tLen; tz /= tLen; } else { tx = 1; ty = 0; tz = 0; }

      let vx, vy, vz;
      if (billboard) {
        vx = cx - px; vy = cy - py; vz = cz - pz;
        const vL = Math.hypot(vx, vy, vz);
        if (vL > 1e-7) { vx /= vL; vy /= vL; vz /= vL; } else { vx = 0; vy = 0; vz = 1; }
      } else {
        vx = fixedUp[0]; vy = fixedUp[1]; vz = fixedUp[2];
      }
      let sx = ty * vz - tz * vy, sy = tz * vx - tx * vz, sz = tx * vy - ty * vx;
      let sLen = Math.hypot(sx, sy, sz);
      if (sLen < 1e-6) {
        sx = Math.abs(ty) < 0.9 ? -tz : 1; sy = 0; sz = Math.abs(ty) < 0.9 ? tx : 0;
        sLen = Math.hypot(sx, sy, sz) || 1;
      }
      sx /= sLen; sy /= sLen; sz /= sLen;

      // age01 = 0 at newest head, 1 at oldest tail
      const age01 = Number.isFinite(lifetime) ? Math.max(0, Math.min(1, ringAge[slot] / lifetime)) : (1 - i / (count - 1));
      const wVal = ringWidth[slot] >= 0 ? ringWidth[slot] : (typeof widthSpec === 'function' ? Number(widthSpec(age01)) : Number(widthSpec));
      const halfW = Math.max(0, wVal || 0) * 0.5;

      let r8, g8, b8, a8;
      if (typeof colorSpec === 'function') {
        const c = resolveRgba(colorSpec(age01), _rgba);
        r8 = Math.round(Math.max(0, Math.min(1, c[0])) * 255);
        g8 = Math.round(Math.max(0, Math.min(1, c[1])) * 255);
        b8 = Math.round(Math.max(0, Math.min(1, c[2])) * 255);
        a8 = Math.round(Math.max(0, Math.min(1, c[3])) * 255);
      } else {
        const co = slot * 4;
        const fade = Number.isFinite(lifetime) ? (1 - age01) : 1;
        r8 = ringCol[co]; g8 = ringCol[co + 1]; b8 = ringCol[co + 2];
        a8 = Math.round(ringCol[co + 3] * fade);
      }

      const u = (uvMode === 'tile' ? (ringDist[slot] - tailDist) / uvTileLength : (ringDist[slot] - tailDist) / invSpan) + uvScroll;
      const v0 = i * 2, v1 = v0 + 1;
      const p0 = v0 * 3, p1 = v1 * 3, u0 = v0 * 2, u1 = v1 * 2, c0 = v0 * 4, c1 = v1 * 4;
      positions[p0] = px - sx * halfW; positions[p0 + 1] = py - sy * halfW; positions[p0 + 2] = pz - sz * halfW;
      positions[p1] = px + sx * halfW; positions[p1 + 1] = py + sy * halfW; positions[p1 + 2] = pz + sz * halfW;
      normals[p0] = vx; normals[p0 + 1] = vy; normals[p0 + 2] = vz;
      normals[p1] = vx; normals[p1 + 1] = vy; normals[p1 + 2] = vz;
      uvs[u0] = u; uvs[u0 + 1] = 0; uvs[u1] = u; uvs[u1 + 1] = 1;
      colors[c0] = r8; colors[c0 + 1] = g8; colors[c0 + 2] = b8; colors[c0 + 3] = a8;
      colors[c1] = r8; colors[c1 + 1] = g8; colors[c1 + 2] = b8; colors[c1 + 3] = a8;
    }

    // Degenerate inactive trailing vertices onto the head point -> 0 stray triangles, 0 index rebuilds!
    const lastSlot = ringIdx(count - 1) * 3;
    const lx = ringPos[lastSlot], ly = ringPos[lastSlot + 1], lz = ringPos[lastSlot + 2];
    for (let i = count; i < maxPoints; i++) {
      const v0 = i * 2, v1 = v0 + 1;
      const p0 = v0 * 3, p1 = v1 * 3, c0 = v0 * 4, c1 = v1 * 4;
      positions[p0] = lx; positions[p0 + 1] = ly; positions[p0 + 2] = lz;
      positions[p1] = lx; positions[p1 + 1] = ly; positions[p1 + 2] = lz;
      colors[c0] = 0; colors[c0 + 1] = 0; colors[c0 + 2] = 0; colors[c0 + 3] = 0;
      colors[c1] = 0; colors[c1 + 1] = 0; colors[c1 + 2] = 0; colors[c1 + 3] = 0;
    }

    if (attached && !disposed) {
      viewer.updateMeshVertices?.(id, { positions, normals, uvs, colors });
    }
    dirty = false;
    return count;
  };

  return {
    id,
    mesh,
    get activeCount() { return count; },
    get visible() { return visible; },
    emit,
    step,
    clear() { start = 0; count = 0; totalDist = 0; dirty = false; writeZeroedMesh(); },
    setVisible(v) { visible = Boolean(v); if (attached && !disposed) viewer.setVisible?.(id, visible); },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (attached) viewer.remove?.(id);
    },
  };
}
