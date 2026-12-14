// @gelatin/engine/gpu/shadow-light-grid — Lazy-loaded Phase 1.5 Cached Sun Clipmap Grid, Dynamic 2D Local Shadow Atlas,
// Wronski (2014) Tight Spot-Cone Bounding Spheres & Drobot (2017) Z-Binning / 2D 256-Light Tile Bitmasks.
import { clamp, mat4, normalizeLight, warnOnce } from '../core/index.mjs';

export const MAX_ATLAS_SHADOWS = 64;
export const ZBIN_COUNT = 256;
export const LIGHT_TILE_SIZE = 16;
export const LIGHT_MASK_WORDS = 8; // 8 * 32 = 256 lights per tile, zero silent drops

const CUBE_FACES = [
  [[1, 0, 0], [0, 1, 0]], [[-1, 0, 0], [0, 1, 0]],
  [[0, 1, 0], [0, 0, -1]], [[0, -1, 0], [0, 0, 1]],
  [[0, 0, 1], [0, 1, 0]], [[0, 0, -1], [0, 1, 0]],
];

function perspective01(fovY, near, far) {
  const f = 1 / Math.tan(fovY * 0.5), nf = 1 / (near - far), out = new Float32Array(16);
  out[0] = out[5] = f; out[10] = far * nf; out[11] = -1; out[14] = near * far * nf;
  return out;
}

/** Tight power-of-two texel-snapped cascade radius for shimmer-free clipmap scrolling. */
export function snapCascadeRadius(radius, snapPow2 = false) {
  const r = Math.max(0.05, Number(radius) || 1);
  return snapPow2 ? Math.pow(2, Math.ceil(Math.log2(r))) : r;
}

/** Test whether a world bounding sphere `{ center, radius }` intersects 6 shadow frustum planes (`Float32Array(24)`). */
export function isInShadowFrustum(sphere, planes) {
  if (!sphere || !planes || planes.length < 24) return true;
  const [cx, cy, cz] = sphere.center, r = sphere.radius;
  for (let i = 0; i < 6; i++) {
    const o = i * 4;
    if (planes[o] * cx + planes[o + 1] * cy + planes[o + 2] * cz + planes[o + 3] < -r) return false;
  }
  return true;
}

/**
 * 8x8 Clipmap Dirty-Tile Tracker for cached static/dynamic sun cascades:
 * tracks whole-texel clipmap scroll deltas and dynamic-caster dirty rects so static geometry only re-renders on invalidated tiles.
 */
export class ClipmapDirtyGrid {
  constructor(tilesPerAxis = 8) {
    this.n = tilesPerAxis;
    this.dirty = new Uint8Array(tilesPerAxis * tilesPerAxis);
    this.dirty.fill(1);
    this.prevSun = [0, 1, 0];
    this.prevTexelOrigin = [NaN, NaN];
    this.prevRadius = 0;
  }

  invalidateAll() { this.dirty.fill(1); }

  update(area, sun, mapSize) {
    const n = this.n, texelWorld = (2 * area.radius) / Math.max(mapSize, 1);
    const sunDot = sun[0] * this.prevSun[0] + sun[1] * this.prevSun[1] + sun[2] * this.prevSun[2];
    const tx = Math.round(area.center[0] / Math.max(texelWorld, 1e-6));
    const tz = Math.round(area.center[2] / Math.max(texelWorld, 1e-6));
    const radiusChanged = Math.abs(area.radius - this.prevRadius) > Math.max(1e-4, this.prevRadius * 0.005);
    if (sunDot < 0.99995 || radiusChanged || !Number.isFinite(this.prevTexelOrigin[0])) {
      this.prevSun = [sun[0], sun[1], sun[2]];
      this.prevTexelOrigin = [tx, tz];
      this.prevRadius = area.radius;
      this.dirty.fill(1);
      return { fullRebuild: true, scrollDx: 0, scrollDy: 0, dirtyTileCount: n * n };
    }
    const dx = tx - this.prevTexelOrigin[0], dy = tz - this.prevTexelOrigin[1];
    this.prevTexelOrigin = [tx, tz];
    const tileTexels = Math.max(1, mapSize / n);
    if (Math.abs(dx) >= mapSize * 0.5 || Math.abs(dy) >= mapSize * 0.5) {
      this.dirty.fill(1);
      return { fullRebuild: true, scrollDx: dx, scrollDy: dy, dirtyTileCount: n * n };
    }
    const stripX = Math.ceil(Math.abs(dx) / tileTexels), stripY = Math.ceil(Math.abs(dy) / tileTexels);
    if (stripX > 0) {
      const startX = dx > 0 ? Math.max(0, n - stripX) : 0;
      const endX = dx > 0 ? n : Math.min(n, stripX);
      for (let y = 0; y < n; y++) for (let x = startX; x < endX; x++) this.dirty[y * n + x] = 1;
    }
    if (stripY > 0) {
      const startY = dy > 0 ? Math.max(0, n - stripY) : 0;
      const endY = dy > 0 ? n : Math.min(n, stripY);
      for (let y = startY; y < endY; y++) for (let x = 0; x < n; x++) this.dirty[y * n + x] = 1;
    }
    return { fullRebuild: false, scrollDx: dx, scrollDy: dy, dirtyTileCount: this.countDirty() };
  }

  markNdcRect(minX, minY, maxX, maxY) {
    const n = this.n;
    const x0 = clamp(Math.floor((minX * 0.5 + 0.5) * n), 0, n - 1);
    const x1 = clamp(Math.floor((maxX * 0.5 + 0.5) * n), 0, n - 1);
    const y0 = clamp(Math.floor((0.5 - maxY * 0.5) * n), 0, n - 1);
    const y1 = clamp(Math.floor((0.5 - minY * 0.5) * n), 0, n - 1);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) this.dirty[y * n + x] = 1;
  }

  countDirty() { let c = 0; for (let i = 0; i < this.dirty.length; i++) c += this.dirty[i]; return c; }
  clearDirty() { this.dirty.fill(0); }

  dirtyRects(mapSize) {
    const n = this.n, tw = mapSize / n, rects = [];
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        if (this.dirty[y * n + x]) rects.push([Math.floor(x * tw), Math.floor(y * tw), Math.ceil(tw), Math.ceil(tw)]);
      }
    }
    return rects;
  }
}

/**
 * Dynamic 2D Local Shadow Atlas (power-of-two quadtree allocator: 1024 / 512 / 256 / 128 tiles).
 */
export class LocalShadowAtlas {
  constructor(atlasSize = 2048, minTile = 128) {
    this.atlasSize = Math.max(512, atlasSize | 0);
    this.minTile = Math.max(64, minTile | 0);
    this.gridDim = this.atlasSize / this.minTile;
    this.occ = new Uint8Array(this.gridDim * this.gridDim);
    this.allocations = [];
  }

  reset() { this.occ.fill(0); this.allocations.length = 0; }

  static chooseTileSize(priority = 1, maxTile = 1024, minTile = 128) {
    const target = priority >= 0.75 ? 1024 : priority >= 0.35 ? 512 : priority >= 0.15 ? 256 : 128;
    return clamp(target, minTile, maxTile);
  }

  allocate(requestedSize = 512) {
    let tile = this.minTile;
    while (tile * 2 <= requestedSize && tile * 2 <= this.atlasSize) tile *= 2;
    const span = Math.max(1, tile / this.minTile), g = this.gridDim;
    for (let gy = 0; gy <= g - span; gy += span) {
      for (let gx = 0; gx <= g - span; gx += span) {
        let free = true;
        for (let dy = 0; dy < span && free; dy++) {
          for (let dx = 0; dx < span; dx++) if (this.occ[(gy + dy) * g + (gx + dx)]) { free = false; break; }
        }
        if (free) {
          for (let dy = 0; dy < span; dy++) for (let dx = 0; dx < span; dx++) this.occ[(gy + dy) * g + (gx + dx)] = 1;
          const x = gx * this.minTile, y = gy * this.minTile, inv = 1 / this.atlasSize;
          const entry = { x, y, size: tile, uvRect: [x * inv, y * inv, tile * inv, tile * inv] };
          this.allocations.push(entry);
          return entry;
        }
      }
    }
    return tile > this.minTile ? this.allocate(tile >> 1) : null;
  }
}

/** Wronski (2014) tight bounding sphere for a spot light cone. */
export function spotBoundingSphere(pos, dir, range, outerCos) {
  const cosA = clamp(outerCos, -1, 0.999999);
  if (cosA > 0.70710678) {
    const r = range / (2 * cosA);
    return { center: [pos[0] + dir[0] * r, pos[1] + dir[1] * r, pos[2] + dir[2] * r], radius: r };
  }
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA)), d = range * cosA;
  return { center: [pos[0] + dir[0] * d, pos[1] + dir[1] * d, pos[2] + dir[2] * d], radius: range * sinA };
}

/** Drobot (2017) Z-Binning: fills `outBins` (`Uint32Array(ZBIN_COUNT)`) with `(minIdx << 16) | maxIdx` (empty = `0xffff0000`). */
export function buildLightZBins(lights, eye, forward, near, far, outBins = new Uint32Array(ZBIN_COUNT)) {
  const n = Math.min(lights.length, 256);
  const zn = Math.max(near || 0.05, 1e-3), zf = Math.max(far || 500, zn + 1), span = zf - zn;
  outBins.fill(0xffff0000);
  const ranges = [];
  for (let i = 0; i < n; i++) {
    const l = lights[i];
    if (!l || l.enabled === false) continue;
    if (l.type === 'directional') { ranges.push([i, 0, ZBIN_COUNT - 1]); continue; }
    const pos = l.pos ?? l.position ?? [0, 0, 0];
    const range = l.range ?? clamp(Math.sqrt(Math.max(l.intensity ?? 1, 0.1) / 0.002), 45, 5000);
    let cx = pos[0], cy = pos[1], cz = pos[2], rad = range;
    if (l.type === 'spot' && l.dir) {
      const sp = spotBoundingSphere(pos, l.dir, range, Math.cos(l.outerCone ?? 0.6));
      [cx, cy, cz] = sp.center; rad = sp.radius;
    }
    const z = (cx - eye[0]) * forward[0] + (cy - eye[1]) * forward[1] + (cz - eye[2]) * forward[2];
    const b0 = clamp(Math.floor(((z - rad - zn) / span) * ZBIN_COUNT), 0, ZBIN_COUNT - 1);
    const b1 = clamp(Math.floor(((z + rad - zn) / span) * ZBIN_COUNT), 0, ZBIN_COUNT - 1);
    if (z + rad >= zn && z - rad <= zf) ranges.push([i, b0, b1]);
  }
  for (let b = 0; b < ZBIN_COUNT; b++) {
    let mn = 0xffff, mx = 0;
    for (let k = 0; k < ranges.length; k++) {
      const r = ranges[k];
      if (b >= r[1] && b <= r[2]) { if (r[0] < mn) mn = r[0]; if (r[0] > mx) mx = r[0]; }
    }
    outBins[b] = mn <= mx ? ((mn << 16) | mx) >>> 0 : 0xffff0000;
  }
  return outBins;
}

/** CPU reference 2D 16x16 per-tile 256-light bitmask builder (8 x u32 words per tile, zero silent drops!). */
export function buildTileLightBitmasks(lights, viewProj, width, height, outMasks = null) {
  const tilesX = Math.max(1, Math.ceil(width / LIGHT_TILE_SIZE));
  const tilesY = Math.max(1, Math.ceil(height / LIGHT_TILE_SIZE));
  const total = tilesX * tilesY * LIGHT_MASK_WORDS;
  const masks = outMasks && outMasks.length >= total ? outMasks : new Uint32Array(total);
  masks.fill(0, 0, total);
  const n = Math.min(lights.length, 256);
  for (let i = 0; i < n; i++) {
    const l = lights[i];
    if (!l || l.enabled === false) continue;
    const word = i >>> 5, bit = (1 << (i & 31)) >>> 0;
    if (l.type === 'directional') {
      for (let t = 0; t < tilesX * tilesY; t++) masks[t * LIGHT_MASK_WORDS + word] |= bit;
      continue;
    }
    const pos = l.pos ?? l.position ?? [0, 0, 0];
    const range = l.range ?? clamp(Math.sqrt(Math.max(l.intensity ?? 1, 0.1) / 0.002), 45, 5000);
    let cx = pos[0], cy = pos[1], cz = pos[2], rad = range;
    if (l.type === 'spot' && l.dir) {
      const sp = spotBoundingSphere(pos, l.dir, range, Math.cos(l.outerCone ?? 0.6));
      [cx, cy, cz] = sp.center; rad = sp.radius;
    }
    const cw = viewProj[3] * cx + viewProj[7] * cy + viewProj[11] * cz + viewProj[15];
    if (cw <= -rad) continue;
    if (cw <= rad) {
      for (let t = 0; t < tilesX * tilesY; t++) masks[t * LIGHT_MASK_WORDS + word] |= bit;
      continue;
    }
    const nx = (viewProj[0] * cx + viewProj[4] * cy + viewProj[8] * cz + viewProj[12]) / cw;
    const ny = (viewProj[1] * cx + viewProj[5] * cy + viewProj[9] * cz + viewProj[13]) / cw;
    const rx = (rad * Math.abs(viewProj[0])) / Math.max(cw - rad, 1e-4);
    const ry = (rad * Math.abs(viewProj[5])) / Math.max(cw - rad, 1e-4);
    const tx0 = clamp(Math.floor(((nx - rx) * 0.5 + 0.5) * tilesX), 0, tilesX - 1);
    const tx1 = clamp(Math.floor(((nx + rx) * 0.5 + 0.5) * tilesX), 0, tilesX - 1);
    const ty0 = clamp(Math.floor((0.5 - (ny + ry) * 0.5) * tilesY), 0, tilesY - 1);
    const ty1 = clamp(Math.floor((0.5 - (ny - ry) * 0.5) * tilesY), 0, tilesY - 1);
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) masks[(ty * tilesX + tx) * LIGHT_MASK_WORDS + word] |= bit;
    }
  }
  return { tilesX, tilesY, masks };
}

/** Pack up to 64 shadow-casting lights into a dynamic 2D `LocalShadowAtlas` (1024/512/256/128 tiles by screen priority). */
export function packLightsWithAtlas(lights, withShadows, out, matrices, atlas, atlasRects = null, eye = null) {
  let slices = 0;
  out.fill(0);
  atlas.reset();
  if (atlasRects) atlasRects.fill(0);
  // Pre-count requested shadow slices so high-count scenes cap max tile size instead of letting early 1024px tiles starve later lights.
  let wantedSlices = 0;
  if (withShadows) {
    for (let i = 0; i < lights.length; i++) {
      const l = normalizeLight(lights[i], i);
      if (l && l.castShadow && l.type !== 'directional') wantedSlices += l.type === 'spot' ? 1 : 6;
    }
  }
  const avgSide = wantedSlices > 0 ? Math.sqrt((atlas.atlasSize * atlas.atlasSize) / wantedSlices) : atlas.atlasSize;
  const budgetMax = clamp(1 << Math.floor(Math.log2(Math.max(atlas.minTile, avgSide))), atlas.minTile, 1024);
  lights.forEach((light, i) => {
    const o = i * 16, l = normalizeLight(light, i);
    if (!l) return;
    const { type, pos, intensity: power } = l, d = type === 'point' ? [0, -1, 0] : l.dir;
    out.set(l.color, o + 4); out[o + 7] = power;
    out.set(d, o + 8); out[o + 11] = out[o + 12] = -2;
    out[o + 13] = l.radius; out[o + 15] = 1;
    if (type === 'directional') { out[o + 3] = 1e6; out[o + 13] = 0.25; out[o + 15] = 2; return; }
    const range = l.range ?? clamp(Math.sqrt(Math.max(power, 0.1) / 0.002), 45, 5000);
    out.set(pos, o); out[o + 3] = range;
    const near = clamp(range * 0.01, 0.1, 0.5), wantsShadow = l.castShadow && withShadows;
    const dist = eye ? Math.hypot(pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]) : 10;
    const priority = clamp((range / Math.max(dist, 0.5)) * (type === 'spot' ? 0.5 : 0.25), 0.05, 1.0);
    const tileSz = LocalShadowAtlas.chooseTileSize(priority, Math.min(budgetMax, type === 'spot' ? 1024 : 512), atlas.minTile);
    const look = (projection, towards, up) => {
      const alloc = atlas.allocate(tileSz);
      if (!alloc) return false;
      if (atlasRects) atlasRects.set(alloc.uvRect, slices * 4);
      matrices.set(mat4.multiply(projection, mat4.lookAt(pos, [pos[0] + towards[0], pos[1] + towards[1], pos[2] + towards[2]], up)), slices++ * 16);
      return true;
    };
    const need = type === 'spot' ? 1 : 6, room = slices + need <= MAX_ATLAS_SHADOWS;
    if (wantsShadow && !room) warnOnce(`Light ${i} casts no shadow: the ${MAX_ATLAS_SHADOWS} atlas shadow maps are used up.`);
    if (type === 'spot') {
      out[o + 11] = Math.cos(l.outerCone); out[o + 12] = Math.cos(l.innerCone);
      if (!wantsShadow || !room) return;
      const startSlice = slices;
      if (look(perspective01(clamp(l.outerCone * 2 + 0.08, 0.2, 2.95), near, range), d, Math.abs(d[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0])) {
        out[o + 14] = startSlice + 1;
      }
    } else if (wantsShadow && room) {
      const startSlice = slices, projection = perspective01(Math.PI * 0.5, near, range);
      let ok = true;
      for (const [towards, up] of CUBE_FACES) if (!look(projection, towards, up)) { ok = false; break; }
      if (ok) out[o + 14] = -(startSlice + 1);
    }
  });
  return slices;
}
