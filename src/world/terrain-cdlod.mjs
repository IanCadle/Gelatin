// @gelatin/engine/world/terrain — GPU CDLOD / Clipmap Streaming Terrain (`B8.1`)
// Continuous vertex morphing with 1-texel height-tile borders and edge skirts, Float64 `FloatingOrigin64` coordinates,
// `WorldStreamer`-compatible heightfield tile pyramid, RVT/VSM integration, live brush sculpting,
// synced `getHeightAt(x, z)` for `PhysicsSector64`, and WebGL 2 / Software fallback mesh.
// Exported via `@gelatin/engine/world/terrain` (`0 B` added to `@gelatin/engine/world`!).
import { FloatingOrigin64 } from '../core/floating-origin.mjs';
import { warnOnce } from '../core/names.mjs';
import { terrainMesh } from '../geom/terrain.mjs';
import { DEFAULT_RETRY_BASE_DELAY_MS, DEFAULT_RETRY_MAX_DELAY_MS } from './streamer.mjs';

export const CDLOD_HOLE_SENTINEL = -1e30;

export const CDLOD_DEFAULTS = /* @__PURE__ */ Object.freeze({
  worldSize: 16384,
  tileResolution: 65,
  lodLevels: 7,
  morphStartRatio: 0.68,
  lodDistanceFactor: 2.0,
  minHeight: -500,
  maxHeight: 2500,
  atlasCapacity: 128,
  maxPatches: 512,
  fallbackSide: 65,
  fallbackSpan: 512,
});

const PATCH_STRIDE_FLOATS = 12;
const BIOME_ONLY_KEYS = /* @__PURE__ */ new Set(['lowColor', 'rockColor', 'snowColor', 'roughness', 'slopeThreshold', 'snowAltitude']);

function classifyMaterial(mat) {
  if (mat == null) return 'biome';
  if (typeof mat === 'string' || typeof mat === 'number') return 'pbr';
  if (typeof mat !== 'object') return 'biome';
  if (mat.fieldGraph?.wgsl || mat.kind === 'MaterialDesc') return 'field';
  const keys = Object.keys(mat);
  if (keys.length === 0) return 'biome';
  for (let i = 0; i < keys.length; i++) {
    if (!BIOME_ONLY_KEYS.has(keys[i])) return 'pbr';
  }
  return 'biome';
}

/** Compute Strugar-safe CDLOD LOD distances ensuring every patch morphs completely to `1.0` before any coarser boundary. */
export function computeCdlodRanges(basePatchSize, lodLevels, morphStartRatio = 0.68, distanceFactor = 2.0) {
  const levels = Math.max(1, lodLevels | 0);
  const ranges = new Float64Array(levels);
  const morphStarts = new Float64Array(levels);
  for (let lod = 0; lod < levels; lod++) {
    const patchSize = basePatchSize * Math.pow(2, lod);
    const nominal = patchSize * Math.max(1.5, distanceFactor);
    const prev = lod > 0 ? ranges[lod - 1] * 2.0 : 0;
    const end = Math.max(nominal, prev);
    ranges[lod] = end;
    morphStarts[lod] = end * morphStartRatio;
  }
  return { ranges, morphStarts };
}

function boxSphereDistanceSq(px, py, pz, minX, minY, minZ, maxX, maxY, maxZ) {
  const dx = px < minX ? minX - px : px > maxX ? px - maxX : 0;
  const dy = py < minY ? minY - py : py > maxY ? py - maxY : 0;
  const dz = pz < minZ ? minZ - pz : pz > maxZ ? pz - maxZ : 0;
  return dx * dx + dy * dy + dz * dz;
}

function aabbIntersectsFrustum64(planes, ox, oy, oz, minX, minY, minZ, maxX, maxY, maxZ) {
  if (!planes || planes.length < 24) return true;
  const x0 = minX - ox, y0 = minY - oy, z0 = minZ - oz;
  const x1 = maxX - ox, y1 = maxY - oy, z1 = maxZ - oz;
  for (let i = 0; i < 24; i += 4) {
    const nx = planes[i], ny = planes[i + 1], nz = planes[i + 2], d = planes[i + 3];
    const px = nx >= 0 ? x1 : x0;
    const py = ny >= 0 ? y1 : y0;
    const pz = nz >= 0 ? z1 : z0;
    if (nx * px + ny * py + nz * pz + d < 0) return false;
  }
  return true;
}

/**
 * Pure Float64 CDLOD quadtree patch selector (optional frustum culling; paired with patch edge skirts to hide LOD border gaps).
 * Returns visible leaf patches ordered fine-to-coarse for front-to-back Early-Z efficiency.
 */
export function selectCdlodPatches({
  camPos64,
  worldSize = CDLOD_DEFAULTS.worldSize,
  originX = -worldSize * 0.5,
  originZ = -worldSize * 0.5,
  lodLevels = CDLOD_DEFAULTS.lodLevels,
  basePatchSize = null,
  morphStartRatio = CDLOD_DEFAULTS.morphStartRatio,
  lodDistanceFactor = CDLOD_DEFAULTS.lodDistanceFactor,
  minHeight = CDLOD_DEFAULTS.minHeight,
  maxHeight = CDLOD_DEFAULTS.maxHeight,
  frustumPlanes = null,
  frustumOrigin64 = null,
  maxPatches = CDLOD_DEFAULTS.maxPatches,
}) {
  const levels = Math.max(1, lodLevels | 0);
  const rootSpan = Math.max(1, Number(worldSize));
  const leafSize = basePatchSize && basePatchSize > 0
    ? Number(basePatchSize)
    : rootSpan / Math.pow(2, levels - 1);
  const topLod = levels - 1;
  const topSpan = leafSize * Math.pow(2, topLod);
  const rootCountX = Math.max(1, Math.ceil(rootSpan / topSpan));
  const rootCountZ = Math.max(1, Math.ceil(rootSpan / topSpan));
  const { ranges, morphStarts } = computeCdlodRanges(leafSize, levels, morphStartRatio, lodDistanceFactor);

  const cx = Number(camPos64[0] ?? 0);
  const cy = Number(camPos64[1] ?? 0);
  const cz = Number(camPos64[2] ?? 0);
  const fox = Number(frustumOrigin64?.[0] ?? 0);
  const foy = Number(frustumOrigin64?.[1] ?? 0);
  const foz = Number(frustumOrigin64?.[2] ?? 0);
  const selected = [];

  const visit = (tx, tz, lod) => {
    if (selected.length >= maxPatches) return;
    const size = leafSize * Math.pow(2, lod);
    const x0 = originX + tx * size;
    const z0 = originZ + tz * size;
    const x1 = x0 + size;
    const z1 = z0 + size;

    if (frustumPlanes && !aabbIntersectsFrustum64(frustumPlanes, fox, foy, foz, x0, minHeight, z0, x1, maxHeight, z1)) {
      return;
    }

    const d2 = boxSphereDistanceSq(cx, cy, cz, x0, minHeight, z0, x1, maxHeight, z1);
    if (lod > 0) {
      const childRange = ranges[lod - 1];
      if (d2 < childRange * childRange) {
        const bx = tx * 2, bz = tz * 2;
        visit(bx, bz, lod - 1);
        visit(bx + 1, bz, lod - 1);
        visit(bx, bz + 1, lod - 1);
        visit(bx + 1, bz + 1, lod - 1);
        return;
      }
    }

    selected.push({
      tx,
      tz,
      lod,
      originX64: x0,
      originZ64: z0,
      size,
      morphStart: morphStarts[lod],
      morphEnd: ranges[lod],
      distSq: d2,
    });
  };

  for (let rz = 0; rz < rootCountZ; rz++) {
    for (let rx = 0; rx < rootCountX; rx++) {
      visit(rx, rz, topLod);
    }
  }
  selected.sort((a, b) => a.distSq - b.distSq);
  return { patches: selected, ranges, morphStarts, leafSize };
}

/**
 * Pure CPU reference evaluation of CDLOD continuous vertex morphing (and skirt drop) matching `evalTerrainVertex` in WGSL.
 */
export function evaluateCdlodVertexCpu(gridX, gridZ, patch, camPos64, sampleHeightFn, tileResolution = 65) {
  const q = Math.max(1, tileResolution - 1);
  const invQ = 1 / q;
  const isSkirt = gridX < -0.5 || gridX > q + 0.5 || gridZ < -0.5 || gridZ > q + 0.5;
  const gx = Math.max(0, Math.min(q, gridX));
  const gz = Math.max(0, Math.min(q, gridZ));
  const uvBaseX = gx * invQ;
  const uvBaseZ = gz * invQ;
  const baseX = patch.originX64 + uvBaseX * patch.size;
  const baseZ = patch.originZ64 + uvBaseZ * patch.size;
  const baseH = sampleHeightFn(baseX, baseZ);
  const dist = Math.hypot(baseX - camPos64[0], baseH - camPos64[1], baseZ - camPos64[2]);
  const t = Math.max(0, Math.min(1, (dist - patch.morphStart) / Math.max(patch.morphEnd - patch.morphStart, 1e-4)));
  const morph = t * t * (3 - 2 * t);
  const snappedX = Math.floor(gx * 0.5) * 2;
  const snappedZ = Math.floor(gz * 0.5) * 2;
  const mx = gx + (snappedX - gx) * morph;
  const mz = gz + (snappedZ - gz) * morph;
  const wx = patch.originX64 + mx * invQ * patch.size;
  const wz = patch.originZ64 + mz * invQ * patch.size;
  let wy = sampleHeightFn(wx, wz);
  if (isSkirt) {
    const cellSize = patch.size * invQ;
    const step = Math.max(cellSize, 1e-4);
    const dhdx = (sampleHeightFn(wx + step, wz) - sampleHeightFn(wx - step, wz)) / (2 * step);
    const dhdz = (sampleHeightFn(wx, wz + step) - sampleHeightFn(wx, wz - step)) / (2 * step);
    const edgeSlope = Math.min(Math.max(Math.abs(dhdx), Math.abs(dhdz)), 32.0);
    const skirtDrop = Math.max(Math.max(cellSize * 3.0, 0.5), edgeSlope * cellSize * 4.0);
    wy -= skirtDrop;
  }
  return { x: wx, y: wy, z: wz, morph, morphedGridX: mx, morphedGridZ: mz, isSkirt };
}

function normalizeHeightSource(source, worldSize, originX, originZ) {
  if (!source) {
    return {
      kind: 'fn',
      sample: () => 0,
      hasSample: true,
      loadTile: null,
    };
  }
  if (typeof source === 'function') {
    return { kind: 'fn', sample: source, hasSample: true, loadTile: null };
  }
  if (source instanceof Float32Array || Array.isArray(source)) {
    const side = Math.round(Math.sqrt(source.length));
    if (side < 2 || side * side !== source.length) {
      throw new RangeError(`createCdlodTerrain: flat heightSource array length (${source.length}) must be a square N*N with N >= 2.`);
    }
    const grid = source instanceof Float32Array ? source : Float32Array.from(source);
    return makeGridSampler(grid, side, side, worldSize, worldSize, originX, originZ);
  }
  if (typeof source === 'object') {
    if (source.heights && source.heights.length >= 4) {
      const grid = source.heights instanceof Float32Array ? source.heights : Float32Array.from(source.heights);
      const cols = source.cols ?? Math.round(Math.sqrt(grid.length));
      const rows = source.rows ?? Math.floor(grid.length / cols);
      const sx = source.sizeX ?? worldSize;
      const sz = source.sizeZ ?? sx;
      const ox = source.originX ?? originX;
      const oz = source.originZ ?? originZ;
      return makeGridSampler(grid, cols, rows, sx, sz, ox, oz);
    }
    const hasSample = typeof source.sample === 'function' || typeof source.heightAt === 'function';
    const sample = typeof source.sample === 'function'
      ? (x, z) => source.sample(x, z)
      : typeof source.heightAt === 'function'
        ? (x, z) => source.heightAt(x, z)
        : () => 0;
    const loadTile = typeof source.loadTile === 'function' ? (tx, tz, lod, sig) => source.loadTile(tx, tz, lod, sig) : null;
    return { kind: loadTile ? 'stream' : 'fn', sample, hasSample, loadTile };
  }
  throw new TypeError('createCdlodTerrain: heightSource must be a function, Float32Array, { heights }, { sample }, or { loadTile }.');
}

function makeGridSampler(grid, cols, rows, sizeX, sizeZ, originX, originZ) {
  const invX = (cols - 1) / Math.max(1e-6, sizeX);
  const invZ = (rows - 1) / Math.max(1e-6, sizeZ);
  return {
    kind: 'grid',
    hasSample: true,
    loadTile: null,
    sample(x64, z64) {
      const fx = Math.max(0, Math.min(cols - 1, (x64 - originX) * invX));
      const fz = Math.max(0, Math.min(rows - 1, (z64 - originZ) * invZ));
      const ix = Math.min(cols - 2, fx | 0);
      const iz = Math.min(rows - 2, fz | 0);
      const tx = fx - ix, tz = fz - iz;
      const at = iz * cols + ix;
      const h00 = grid[at], h10 = grid[at + 1], h01 = grid[at + cols], h11 = grid[at + cols + 1];
      return (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz;
    },
  };
}

function tileKey(tx, tz, lod) {
  return `${lod}:${tx},${tz}`;
}

const ZERO_ORIGIN64 = new Float64Array(3);

function unwrapRenderer(viewerOrRenderer) {
  if (!viewerOrRenderer || typeof viewerOrRenderer !== 'object') return { viewer: null, renderer: null };
  if ('renderer' in viewerOrRenderer && viewerOrRenderer.renderer) {
    return { viewer: viewerOrRenderer, renderer: viewerOrRenderer.renderer };
  }
  if (typeof viewerOrRenderer.addRenderPass === 'function' || viewerOrRenderer.device) {
    return { viewer: null, renderer: viewerOrRenderer };
  }
  return { viewer: viewerOrRenderer, renderer: null };
}

/**
 * Large-world CDLOD / clipmap streaming terrain controller.
 * Keeps CPU `getHeightAt(x, z)`, `PhysicsSector64` heightfields, live brush sculpts,
 * and GPU `r32float` height tile atlases 1:1 synchronized in Float64 `FloatingOrigin64` space.
 */
export class CdlodTerrain {
  constructor(viewerOrRenderer = null, opts = {}) {
    const { viewer, renderer } = unwrapRenderer(viewerOrRenderer);
    this.viewer = viewer;
    this.renderer = renderer;
    this.id = String(opts.id ?? 'cdlod-terrain');
    this.worldSize = Math.max(8, Number(opts.worldSize ?? CDLOD_DEFAULTS.worldSize));
    const rawOrigin = opts.origin ?? [-this.worldSize * 0.5, -this.worldSize * 0.5];
    this.originX = Number(rawOrigin[0] ?? -this.worldSize * 0.5);
    this.originZ = Number(rawOrigin[1] ?? -this.worldSize * 0.5);

    // Enforce odd resolution >= 5 so binary parent-grid snapping (2k) aligns cleanly on boundaries.
    const rawRes = Math.max(5, Number(opts.tileResolution ?? CDLOD_DEFAULTS.tileResolution) | 0);
    this.tileResolution = (rawRes & 1) === 1 ? rawRes : rawRes + 1;
    this.tileBorder = 1;
    this.atlasResolution = this.tileResolution + 2;
    this.lodLevels = Math.max(1, Math.min(12, Number(opts.lodLevels ?? CDLOD_DEFAULTS.lodLevels) | 0));
    this.basePatchSize = opts.basePatchSize && opts.basePatchSize > 0
      ? Number(opts.basePatchSize)
      : this.worldSize / Math.pow(2, this.lodLevels - 1);
    this.morphStartRatio = Math.max(0.1, Math.min(0.95, Number(opts.morphStartRatio ?? CDLOD_DEFAULTS.morphStartRatio)));
    this.lodDistanceFactor = Math.max(1.25, Number(opts.lodDistanceFactor ?? CDLOD_DEFAULTS.lodDistanceFactor));
    this.minHeight = Number(opts.minHeight ?? CDLOD_DEFAULTS.minHeight);
    this.maxHeight = Number(opts.maxHeight ?? CDLOD_DEFAULTS.maxHeight);
    this.heightScale = Number(opts.heightScale ?? 1.0);
    this.atlasCapacity = Math.max(8, Math.min(256, Number(opts.atlasCapacity ?? CDLOD_DEFAULTS.atlasCapacity) | 0));
    this.maxPatches = Math.max(32, Number(opts.maxPatches ?? CDLOD_DEFAULTS.maxPatches) | 0);
    this.holeSource = typeof opts.holeSource === 'function' ? opts.holeSource : null;
    this.castShadow = opts.castShadow !== false;
    this.materialOpts = opts.material ?? {};

    this._source = normalizeHeightSource(opts.heightSource, this.worldSize, this.originX, this.originZ);
    const rendererOrigin = renderer?.getFloatingOrigin?.() ?? viewer?.getFloatingOrigin?.() ?? null;
    this.floatingOrigin = opts.floatingOrigin
      ?? rendererOrigin
      ?? new FloatingOrigin64({ sectorSize: opts.sectorSize ?? 256 });
    this._rendererOwnsOrigin = Boolean(renderer && typeof renderer.render === 'function' && rendererOrigin && this.floatingOrigin === rendererOrigin);
    this._uploadedOrigin64 = new Float64Array(3);
    this._hasUploadedOrigin = false;

    // Persistent sculpt brush list so unloaded/streamed tiles and `getHeightAt` always stay 1:1 with live edits.
    this._brushes = [];

    // O(1) LRU tile cache mapping `lod:tx,tz` -> { key, tx, tz, lod, layer, heights: Float32Array, originX64, originZ64, size }
    // (`placeholder: true` marks a tile that only stands in until its `loadTile()` succeeds).
    this._tiles = new Map();
    this._freeLayers = [];
    for (let i = this.atlasCapacity - 1; i >= 0; i--) this._freeLayers.push(i);
    this._loadingTiles = new Map(); // key -> AbortController
    this._loadFailures = new Map(); // key -> { attempts, retryAtMs } of tiles whose last `loadTile()` failed, oldest failure first
    this._loadWarnings = new Set(); // names of the load errors that were reported, e.g. 'TypeError'

    this._patchScratch = new Float32Array(this.maxPatches * PATCH_STRIDE_FLOATS);
    this._lastCam64 = new Float64Array(3);
    this._lastPatches = [];
    this._lastLodCounts = new Int32Array(this.lodLevels);
    this._disposed = false;

    // GPU pass (lazy-loaded on WebGPU) or CPU fallback mesh on WebGL 2 / Software
    this._gpuPass = null;
    this._gpuReady = null;
    this._fallbackSide = Math.max(5, Number(opts.fallbackSide ?? CDLOD_DEFAULTS.fallbackSide) | 0);
    this._fallbackSpan = Math.max(16, Number(opts.fallbackSpan ?? CDLOD_DEFAULTS.fallbackSpan));
    this._fallbackOriginX = NaN;
    this._fallbackOriginZ = NaN;
    this._fallbackAdded = false;
    this._rvtEnabled = false;
    this._vsmEnabled = false;

    if (renderer?.device) {
      this._gpuReady = import('../gpu/terrain-cdlod.mjs').then(async ({ CdlodTerrainGpuPass }) => {
        if (this._disposed) return null;
        this._gpuPass = new CdlodTerrainGpuPass(renderer, {
          id: this.id,
          tileResolution: this.tileResolution,
          atlasCapacity: this.atlasCapacity,
          maxPatches: this.maxPatches,
          heightScale: this.heightScale,
          castShadow: this.castShadow,
          material: this.materialOpts,
          worldOriginX: this.originX,
          worldOriginZ: this.originZ,
          worldSize: this.worldSize,
          onBeforeRender: (origin64) => this._syncOriginToGpu(origin64),
        });
        for (const tile of this._tiles.values()) {
          this._gpuPass.uploadHeightTile(tile.layer, tile.atlasHeights);
        }
        if (this._lastPatches.length > 0) {
          this._uploadLastPatchesToGpu();
        }
        await this._gpuPass.whenReady();
        return this._gpuPass;
      }).catch((e) => {
        /* WebGPU pass load failed; keep CPU/fallback path active */
        console.warn('[Gelatin/world/terrain] GPU CDLOD pass unavailable:', e?.message ?? e);
        return null;
      });
    }

    // Wire optional RVT and VSM automatically when requested
    if (opts.rvt) {
      const target = viewer?.setRvt ? viewer : renderer?.setRvt ? renderer : null;
      if (target) {
        this._rvtEnabled = true;
        Promise.resolve(target.setRvt(opts.rvt)).catch(() => { /* optional RVT activation skipped */ });
      }
    }
    if (opts.vsm) {
      const target = viewer?.setVsm ? viewer : renderer?.setVsm ? renderer : null;
      if (target) {
        this._vsmEnabled = true;
        Promise.resolve(target.setVsm(opts.vsm)).catch(() => { /* optional VSM activation skipped */ });
      }
    }
  }

  /** Resolves once the lazy WebGPU CDLOD pass and active material sync have finished initializing (or `null` in CPU/fallback mode). */
  whenReady() {
    if (this._gpuPass) return this._gpuPass.whenReady();
    return this._gpuReady ?? Promise.resolve(null);
  }

  _evalBaseSample(x64, z64) {
    if (this.holeSource && this.holeSource(x64, z64)) return CDLOD_HOLE_SENTINEL;
    const raw = this._source.sample(x64, z64);
    if (raw && typeof raw === 'object') {
      if (raw.hole) return CDLOD_HOLE_SENTINEL;
      return Number(raw.height ?? 0);
    }
    const h = Number(raw ?? 0);
    return Number.isFinite(h) ? h : 0;
  }

  _applyBrushesToPoint(h, x64, z64, firstBrush = 0) {
    if (h < -1e19 || this._brushes.length === 0) return h;
    let cur = h;
    for (let i = firstBrush; i < this._brushes.length; i++) {
      const b = this._brushes[i];
      const dx = x64 - b.x;
      const dz = z64 - b.z;
      const d2 = dx * dx + dz * dz;
      if (d2 <= b.r2) {
        const dist01 = Math.sqrt(d2) * b.invR;
        const next = b.fn(cur, dist01, x64, z64);
        if (Number.isFinite(next)) cur = next;
      }
    }
    return cur;
  }

  /**
   * Exact height in meters at Float64 world coordinates `(x64, z64)`.
   * Matches the resident GPU height tile via identical bilinear interpolation (zero drift vs PhysicsSector64!).
   */
  getHeightAt(x64, z64) {
    const x = Number(x64) || 0;
    const z = Number(z64) || 0;
    // Check finest resident tile covering (x, z) so GPU height atlas and CPU physics agree bit-for-bit
    // (as in `_ensureTileForPatch`, a placeholder counts only when no loaded tile covers the point).
    let bestTile = null;
    for (let lod = 0; lod < this.lodLevels; lod++) {
      const size = this.basePatchSize * Math.pow(2, lod);
      const tx = Math.floor((x - this.originX) / size);
      const tz = Math.floor((z - this.originZ) / size);
      const hit = this._tiles.get(tileKey(tx, tz, lod));
      if (hit && !hit.placeholder) { bestTile = hit; break; }
      bestTile ??= hit;
    }
    if (bestTile) {
      const n = this.tileResolution;
      const stride = this.atlasResolution;
      const maxIdx = n - 1;
      const u = Math.max(0, Math.min(1, (x - bestTile.originX64) / bestTile.size));
      const v = Math.max(0, Math.min(1, (z - bestTile.originZ64) / bestTile.size));
      const fx = u * maxIdx, fz = v * maxIdx;
      const ix = Math.min(maxIdx - 1, fx | 0);
      const iz = Math.min(maxIdx - 1, fz | 0);
      const tx = fx - ix, tz = fz - iz;
      const h = bestTile.atlasHeights;
      const at = (iz + 1) * stride + (ix + 1);
      const h00 = h[at], h10 = h[at + 1], h01 = h[at + stride], h11 = h[at + stride + 1];
      if (h00 > -1e19 && h10 > -1e19 && h01 > -1e19 && h11 > -1e19) {
        const interp = (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz;
        return interp * this.heightScale;
      }
    }
    const base = this._evalBaseSample(x, z);
    if (base < -1e19) return 0;
    return this._applyBrushesToPoint(base, x, z) * this.heightScale;
  }

  /** Analytic surface normal at `(x64, z64)` synced with `getHeightAt`. */
  getNormalAt(x64, z64, eps = null) {
    const step = eps && eps > 0 ? eps : Math.max(0.05, this.basePatchSize / (this.tileResolution - 1));
    const hL = this.getHeightAt(x64 - step, z64);
    const hR = this.getHeightAt(x64 + step, z64);
    const hD = this.getHeightAt(x64, z64 - step);
    const hU = this.getHeightAt(x64, z64 + step);
    const nx = -(hR - hL) / (2 * step);
    const nz = -(hU - hD) / (2 * step);
    const inv = 1 / Math.hypot(nx, 1, nz);
    return [nx * inv, inv, nz * inv];
  }

  /** Returns `true` when `(x64, z64)` lies inside a carved terrain hole. */
  isHoleAt(x64, z64) {
    return this._evalBaseSample(x64, z64) < -1e19;
  }

  /**
   * Build a `PhysicsSector64` / `src/sim/heightfield.mjs`-compatible heightfield descriptor
   * anchored around `(centerX64, centerZ64)` (in sector-local coordinates when `physicsSector` is supplied).
   */
  getHeightfieldDescriptor(centerX64 = 0, centerZ64 = 0, sizeMeters = 256, resolution = 65, physicsSector = null) {
    const n = Math.max(2, resolution | 0);
    const half = sizeMeters * 0.5;
    const step = sizeMeters / (n - 1);
    const heights = new Float32Array(n * n);
    const startX = centerX64 - half;
    const startZ = centerZ64 - half;
    for (let iz = 0; iz < n; iz++) {
      const wz = startZ + iz * step;
      for (let ix = 0; ix < n; ix++) {
        heights[iz * n + ix] = this.getHeightAt(startX + ix * step, wz);
      }
    }
    const secOrigin = physicsSector?.origin64 ?? [0, 0, 0];
    return {
      heights,
      cols: n,
      rows: n,
      sizeX: sizeMeters,
      sizeZ: sizeMeters,
      originX: startX - (secOrigin[0] ?? 0),
      originZ: startZ - (secOrigin[2] ?? 0),
    };
  }

  /**
   * Create `WorldStreamer`-compatible `{ generateChunk, onCommitChunk, onEvictChunk }` hooks
   * so terrain height tiles stream seamlessly alongside scatter/meshlet chunks.
   */
  createStreamerHooks() {
    const mapTileCoords = (record) => {
      const lod = record.lod | 0;
      const tileSize = this.basePatchSize * Math.pow(2, lod);
      if (record.bounds?.origin64 && (this.originX !== 0 || this.originZ !== 0 || record.bounds.sizeMeters !== tileSize)) {
        return {
          tx: Math.round((record.bounds.origin64[0] - this.originX) / tileSize),
          tz: Math.round((record.bounds.origin64[2] - this.originZ) / tileSize),
          lod,
        };
      }
      return { tx: record.cx | 0, tz: record.cz | 0, lod };
    };
    return {
      generateChunk: async (job) => {
        const { tx, tz, lod } = mapTileCoords(job);
        const built = await this._buildTileHeightsAsync(tx, tz, lod, job.signal);
        const heights = this._extractInteriorHeights(built.atlasHeights);
        return { heights, ...built, tx, tz, lod, byteLength: heights.byteLength };
      },
      onCommitChunk: (record, legacyPayload) => {
        const payload = legacyPayload ?? record?.payload;
        if ((payload?.atlasHeights || payload?.heights) && !this._disposed) {
          const tx = payload.tx ?? mapTileCoords(record).tx;
          const tz = payload.tz ?? mapTileCoords(record).tz;
          const lod = payload.lod ?? (record.lod | 0);
          // Copied: live brushes write into the resident tile, and the payload must keep matching its `bakedBrushes`.
          this._commitTileData(tx, tz, lod, { ...payload, atlasHeights: Float32Array.from(payload.atlasHeights ?? payload.heights) });
        }
      },
      onEvictChunk: (record) => {
        const { tx, tz, lod } = mapTileCoords(record);
        const k = tileKey(tx, tz, lod);
        const tile = this._tiles.get(k);
        if (tile) {
          this._tiles.delete(k);
          this._freeLayers.push(tile.layer);
        }
      },
    };
  }

  _allocateLayer() {
    if (this._freeLayers.length > 0) return this._freeLayers.pop();
    const oldest = this._tiles.entries().next();
    if (!oldest.done) {
      const [oldKey, oldTile] = oldest.value;
      this._tiles.delete(oldKey);
      return oldTile.layer;
    }
    return 0;
  }

  _touchTile(key) {
    const tile = this._tiles.get(key);
    if (!tile) return null;
    this._tiles.delete(key);
    this._tiles.set(key, tile);
    return tile;
  }

  _extractInteriorHeights(atlasHeights) {
    const n = this.tileResolution;
    const a = this.atlasResolution;
    if (atlasHeights.length === n * n) return Float32Array.from(atlasHeights);
    const out = new Float32Array(n * n);
    for (let iz = 0; iz < n; iz++) {
      out.set(atlasHeights.subarray((iz + 1) * a + 1, (iz + 1) * a + 1 + n), iz * n);
    }
    return out;
  }

  /** Apply the brushes from `firstBrush` on, in place, to a bordered or plain N*N height grid of tile `(tx, tz, lod)`. */
  _applyBrushesToGrid(heights, tx, tz, lod, firstBrush = 0) {
    if (firstBrush >= this._brushes.length) return;
    const side = heights.length === this.atlasResolution * this.atlasResolution ? this.atlasResolution : this.tileResolution;
    const border = side === this.atlasResolution ? this.tileBorder : 0;
    const size = this.basePatchSize * Math.pow(2, lod);
    const ox = this.originX + tx * size;
    const oz = this.originZ + tz * size;
    const step = size / (this.tileResolution - 1);
    for (let iz = 0; iz < side; iz++) {
      const wz = oz + (iz - border) * step;
      for (let ix = 0; ix < side; ix++) {
        const at = iz * side + ix;
        heights[at] = this._applyBrushesToPoint(heights[at], ox + (ix - border) * step, wz, firstBrush);
      }
    }
  }

  _sampleTileSync(tx, tz, lod) {
    const n = this.tileResolution;
    const a = this.atlasResolution;
    const size = this.basePatchSize * Math.pow(2, lod);
    const ox = this.originX + tx * size;
    const oz = this.originZ + tz * size;
    const step = size / (n - 1);
    const atlasHeights = new Float32Array(a * a);
    for (let az = 0; az < a; az++) {
      const wz = oz + (az - 1) * step;
      for (let ax = 0; ax < a; ax++) {
        const wx = ox + (ax - 1) * step;
        const base = this._evalBaseSample(wx, wz);
        atlasHeights[az * a + ax] = this._applyBrushesToPoint(base, wx, wz);
      }
    }
    return atlasHeights;
  }

  _padUnborderedTile(rawNxN, tx, tz, lod) {
    const n = this.tileResolution;
    const a = this.atlasResolution;
    const size = this.basePatchSize * Math.pow(2, lod);
    const ox = this.originX + tx * size;
    const oz = this.originZ + tz * size;
    const step = size / (n - 1);
    const atlas = new Float32Array(a * a);
    for (let iz = 0; iz < n; iz++) {
      atlas.set(rawNxN.subarray(iz * n, (iz + 1) * n), (iz + 1) * a + 1);
    }
    if (this._source.hasSample) {
      const sampleBorder = (ax, az) => {
        const wx = ox + (ax - 1) * step;
        const wz = oz + (az - 1) * step;
        return this._applyBrushesToPoint(this._evalBaseSample(wx, wz), wx, wz);
      };
      for (let ax = 0; ax < a; ax++) {
        atlas[ax] = sampleBorder(ax, 0);
        atlas[(a - 1) * a + ax] = sampleBorder(ax, a - 1);
      }
      for (let az = 1; az < a - 1; az++) {
        atlas[az * a] = sampleBorder(0, az);
        atlas[az * a + a - 1] = sampleBorder(a - 1, az);
      }
      return { atlasHeights: atlas, borderSynthetic: false };
    }
    const ext = (e, inner) => (e < -1e19 || inner < -1e19 ? e : 2 * e - inner);
    for (let az = 1; az <= n; az++) {
      const row = az * a;
      atlas[row] = ext(atlas[row + 1], atlas[row + 2]);
      atlas[row + n + 1] = ext(atlas[row + n], atlas[row + n - 1]);
    }
    for (let ax = 0; ax < a; ax++) {
      atlas[ax] = ext(atlas[a + ax], atlas[2 * a + ax]);
      atlas[(n + 1) * a + ax] = ext(atlas[n * a + ax], atlas[(n - 1) * a + ax]);
    }
    return { atlasHeights: atlas, borderSynthetic: true };
  }

  _stitchNeighborBorders(tile) {
    const n = this.tileResolution;
    const a = this.atlasResolution;
    const h = tile.atlasHeights;
    // Cardinal neighbors: exchange interior row/col (index 2 or n-1) into each other's 1-texel gutter (0 or n+1).
    const cardinals = [
      [-1, 0, 'x', 0, n - 1, n + 1, 2],
      [1, 0, 'x', n + 1, 2, 0, n - 1],
      [0, -1, 'z', 0, n - 1, n + 1, 2],
      [0, 1, 'z', n + 1, 2, 0, n - 1],
    ];
    for (const [dx, dz, axis, myGutter, nbSrc, nbGutter, mySrc] of cardinals) {
      const nb = this._tiles.get(tileKey(tile.tx + dx, tile.tz + dz, tile.lod));
      if (!nb || nb.placeholder) continue;
      const nh = nb.atlasHeights;
      if (tile.borderSynthetic) {
        if (axis === 'x') {
          for (let az = 1; az <= n; az++) h[az * a + myGutter] = nh[az * a + nbSrc];
        } else {
          for (let ax = 1; ax <= n; ax++) h[myGutter * a + ax] = nh[nbSrc * a + ax];
        }
      }
      if (nb.borderSynthetic) {
        if (axis === 'x') {
          for (let az = 1; az <= n; az++) nh[az * a + nbGutter] = h[az * a + mySrc];
          this._gpuPass?.uploadHeightTile(nb.layer, nh, { x: nbGutter, y: 1, width: 1, height: n });
        } else {
          for (let ax = 1; ax <= n; ax++) nh[nbGutter * a + ax] = h[mySrc * a + ax];
          this._gpuPass?.uploadHeightTile(nb.layer, nh, { x: 1, y: nbGutter, width: n, height: 1 });
        }
      }
    }
    // Diagonal corner neighbors
    for (const dx of [-1, 1]) {
      for (const dz of [-1, 1]) {
        const nb = this._tiles.get(tileKey(tile.tx + dx, tile.tz + dz, tile.lod));
        if (!nb || nb.placeholder) continue;
        const myX = dx < 0 ? 0 : n + 1;
        const myZ = dz < 0 ? 0 : n + 1;
        const nbSrcX = dx < 0 ? n - 1 : 2;
        const nbSrcZ = dz < 0 ? n - 1 : 2;
        const nbX = dx < 0 ? n + 1 : 0;
        const nbZ = dz < 0 ? n + 1 : 0;
        const mySrcX = dx < 0 ? 2 : n - 1;
        const mySrcZ = dz < 0 ? 2 : n - 1;
        if (tile.borderSynthetic) h[myZ * a + myX] = nb.atlasHeights[nbSrcZ * a + nbSrcX];
        if (nb.borderSynthetic) {
          nb.atlasHeights[nbZ * a + nbX] = h[mySrcZ * a + mySrcX];
          this._gpuPass?.uploadHeightTile(nb.layer, nb.atlasHeights, { x: nbX, y: nbZ, width: 1, height: 1 });
        }
      }
    }
  }

  /** Heights of one tile. `bakedBrushes` counts the brushes already in them; `_commitTileData` adds the ones made since. */
  async _buildTileHeightsAsync(tx, tz, lod, signal) {
    if (this._source.loadTile) {
      const loaded = await this._source.loadTile(tx, tz, lod, signal);
      if (loaded) {
        const raw = loaded instanceof Float32Array ? loaded : (loaded.heights instanceof Float32Array ? loaded.heights : Float32Array.from(loaded.heights ?? loaded));
        const n = this.tileResolution;
        const a = this.atlasResolution;
        if (raw.length !== a * a && raw.length !== n * n) {
          throw new RangeError(`loadTile() returned ${raw.length} heights, but tileResolution ${n} needs ${n} * ${n}, or ${a} * ${a} with a border of one texel`);
        }
        const heights = Float32Array.from(raw);
        this._applyBrushesToGrid(heights, tx, tz, lod);
        const bordered = raw.length === a * a ? { atlasHeights: heights, borderSynthetic: false } : this._padUnborderedTile(heights, tx, tz, lod);
        return { ...bordered, bakedBrushes: this._brushes.length };
      }
    }
    return { atlasHeights: this._sampleTileSync(tx, tz, lod), borderSynthetic: false, bakedBrushes: this._brushes.length };
  }

  /**
   * Make a tile resident. `atlasHeights` (bordered or plain N*N, owned by the tile from here on) gets the brushes made after its
   * `bakedBrushes`; without that count it is taken as up to date.
   */
  _commitTileData(tx, tz, lod, { atlasHeights, borderSynthetic = false, bakedBrushes = this._brushes.length }, placeholder = false) {
    const key = tileKey(tx, tz, lod);
    const size = this.basePatchSize * Math.pow(2, lod);
    const ox = this.originX + tx * size;
    const oz = this.originZ + tz * size;
    let synthetic = Boolean(borderSynthetic);
    this._applyBrushesToGrid(atlasHeights, tx, tz, lod, bakedBrushes);
    if (atlasHeights.length === this.tileResolution * this.tileResolution) {
      const padded = this._padUnborderedTile(atlasHeights, tx, tz, lod);
      atlasHeights = padded.atlasHeights;
      synthetic = padded.borderSynthetic;
    }
    let tile = this._touchTile(key);
    if (!tile) {
      const layer = this._allocateLayer();
      tile = { key, tx, tz, lod, layer, atlasHeights, borderSynthetic: synthetic, placeholder, originX64: ox, originZ64: oz, size };
      this._tiles.set(key, tile);
    } else {
      tile.atlasHeights = atlasHeights;
      tile.borderSynthetic = synthetic;
      tile.placeholder = placeholder;
    }
    if (!placeholder) {
      this._loadFailures.delete(key);
      this._stitchNeighborBorders(tile);
      const reach = (this._fallbackSpan + size) * 0.5;
      if (this._source.loadTile && Math.abs(ox + size * 0.5 - this._fallbackOriginX) <= reach && Math.abs(oz + size * 0.5 - this._fallbackOriginZ) <= reach) {
        this._fallbackOriginX = NaN; // the fallback mesh covers this tile and was built without its heights
      }
    }
    this._gpuPass?.uploadHeightTile(tile.layer, tile.atlasHeights);
    return tile;
  }

  /** Start loading a tile unless it is on its way already, or its last load failed and the backoff has not passed. */
  _requestTile(key, { tx, tz, lod }) {
    if (this._loadingTiles.has(key) || performance.now() < this._loadFailures.get(key)?.retryAtMs) return;
    const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
    this._loadingTiles.set(key, ctrl);
    this._buildTileHeightsAsync(tx, tz, lod, ctrl?.signal).then((built) => {
      this._loadingTiles.delete(key);
      if (!this._disposed) this._commitTileData(tx, tz, lod, built);
    }).catch((e) => {
      this._loadingTiles.delete(key);
      if (this._disposed) return;
      const cancelled = e?.name === 'AbortError'; // by the source itself: no failure, but the tile is still needed
      const attempts = (this._loadFailures.get(key)?.attempts ?? 0) + (cancelled ? 0 : 1);
      const delayMs = Math.min(DEFAULT_RETRY_MAX_DELAY_MS, DEFAULT_RETRY_BASE_DELAY_MS * Math.pow(2, Math.max(0, attempts - 1)));
      const nowMs = performance.now();
      this._loadFailures.delete(key); // to the end
      this._loadFailures.set(key, { attempts, retryAtMs: nowMs + delayMs });
      for (const [oldKey, { retryAtMs }] of this._loadFailures) {
        if (nowMs - retryAtMs < DEFAULT_RETRY_MAX_DELAY_MS) break;
        this._loadFailures.delete(oldKey); // due for that long and not asked for: the tile left the view
      }
      if (!cancelled && !this._loadWarnings.has(e?.name)) {
        this._loadWarnings.add(e?.name);
        warnOnce(`CdlodTerrain "${this.id}": height tile ${key} failed to load: ${e?.message ?? e}. A coarser tile or a placeholder stands in; loading is retried every ${DEFAULT_RETRY_BASE_DELAY_MS / 1000} to ${DEFAULT_RETRY_MAX_DELAY_MS / 1000} s while the tile is in view. Other tiles that fail like this are not reported.`);
      }
    });
  }

  _ensureTileForPatch(patch) {
    const key = tileKey(patch.tx, patch.tz, patch.lod);
    // Touch only the tile that is drawn: with one recent tile per patch, no tile of this update is ever the oldest in the atlas.
    const hit = this._tiles.get(key);
    if (hit && !hit.placeholder) return { tile: this._touchTile(key), uMin: 0, vMin: 0, uSpan: 1, vSpan: 1 };

    if (this._source.loadTile) {
      this._requestTile(key, patch);
      // Look for a loaded coarser ancestor tile for zero-popping fallback while fine tile streams in
      let ax = patch.tx, az = patch.tz, uMin = 0, vMin = 0, span = 1;
      for (let alod = patch.lod + 1; alod < this.lodLevels; alod++) {
        span *= 0.5;
        if ((ax & 1) !== 0) uMin = uMin * 0.5 + 0.5; else uMin *= 0.5;
        if ((az & 1) !== 0) vMin = vMin * 0.5 + 0.5; else vMin *= 0.5;
        ax = Math.floor(ax / 2);
        az = Math.floor(az / 2);
        const anc = this._tiles.get(tileKey(ax, az, alod));
        if (anc && !anc.placeholder) return { tile: this._touchTile(anc.key), uMin, vMin, uSpan: span, vSpan: span };
      }
      // Nothing loaded covers the patch: seed a placeholder synchronously so frame 0 is never blank
    }

    const tile = this._touchTile(key) ?? this._commitTileData(patch.tx, patch.tz, patch.lod, { atlasHeights: this._sampleTileSync(patch.tx, patch.tz, patch.lod) }, Boolean(this._source.loadTile));
    return { tile, uMin: 0, vMin: 0, uSpan: 1, vSpan: 1 };
  }

  _activeOrigin64() {
    if (this._rendererOwnsOrigin) {
      const liveOrigin = this.renderer?.getFloatingOrigin?.();
      if (liveOrigin) this.floatingOrigin = liveOrigin;
      if (this._gpuPass) return this._gpuPass.getActiveOrigin64();
      return ZERO_ORIGIN64;
    }
    return this.floatingOrigin?.rteOrigin64 ?? ZERO_ORIGIN64;
  }

  _syncOriginToGpu(origin64) {
    if (this._disposed || !this._gpuPass || this._lastPatches.length === 0) return;
    const ox = Number(origin64?.[0] ?? 0);
    const oy = Number(origin64?.[1] ?? 0);
    const oz = Number(origin64?.[2] ?? 0);
    if (this._hasUploadedOrigin && ox === this._uploadedOrigin64[0] && oy === this._uploadedOrigin64[1] && oz === this._uploadedOrigin64[2]) {
      return;
    }
    this._uploadLastPatchesToGpu(origin64);
  }

  _uploadLastPatchesToGpu(origin64 = null) {
    if (!this._gpuPass) return;
    const rte = origin64 ?? this._activeOrigin64();
    const ox = Number(rte[0] ?? 0);
    const oy = Number(rte[1] ?? 0);
    const oz = Number(rte[2] ?? 0);
    this._uploadedOrigin64[0] = ox;
    this._uploadedOrigin64[1] = oy;
    this._uploadedOrigin64[2] = oz;
    this._hasUploadedOrigin = true;
    const out = this._patchScratch;
    const list = this._lastPatches;
    const count = Math.min(list.length, this.maxPatches);
    for (let i = 0; i < count; i++) {
      const p = list[i];
      const o = i * PATCH_STRIDE_FLOATS;
      out[o]     = p.originX64 - ox;
      out[o + 1] = p.originZ64 - oz;
      out[o + 2] = p.size;
      out[o + 3] = oy;
      out[o + 4] = p.morphStart;
      out[o + 5] = p.morphEnd;
      out[o + 6] = p.tileLayer;
      out[o + 7] = p.lod;
      out[o + 8] = p.uMin;
      out[o + 9] = p.vMin;
      out[o + 10] = p.uSpan;
      out[o + 11] = p.vSpan;
    }
    this._gpuPass.uploadPatches(out, count);
  }

  _resolveFallbackMaterial() {
    if (classifyMaterial(this.materialOpts) === 'biome') {
      return { color: this.materialOpts?.lowColor ?? [0.28, 0.36, 0.22], roughness: this.materialOpts?.roughness ?? 0.85 };
    }
    return this.materialOpts;
  }

  _updateFallbackMesh(camPos64) {
    if (this.renderer?.device || !this.viewer) return;
    const span = this._fallbackSpan;
    const snap = span / Math.max(4, this._fallbackSide - 1) * 4;
    const cx = Math.round((camPos64[0] ?? 0) / snap) * snap;
    const cz = Math.round((camPos64[2] ?? 0) / snap) * snap;
    if (this._fallbackAdded && cx === this._fallbackOriginX && cz === this._fallbackOriginZ) return;
    this._fallbackOriginX = cx;
    this._fallbackOriginZ = cz;

    const side = this._fallbackSide;
    const heights = new Float32Array(side * side);
    const step = span / (side - 1);
    const half = span * 0.5;
    for (let iz = 0; iz < side; iz++) {
      const wz = cz + iz * step - half;
      for (let ix = 0; ix < side; ix++) {
        heights[iz * side + ix] = this.getHeightAt(cx + ix * step - half, wz);
      }
    }
    const mode = classifyMaterial(this.materialOpts);
    const mesh = terrainMesh(heights, null, null, {
      size: span,
      side,
      ...(mode !== 'biome' ? { uvMode: 'metric' } : null),
      holes: this.holeSource ? (lx, lz) => this.holeSource(cx + lx, cz + lz) : null,
    });
    if (mode !== 'biome' && mesh.uvs) {
      const ox = cx - half, oz = cz - half;
      for (let i = 0; i < mesh.uvs.length; i += 2) {
        mesh.uvs[i] += ox;
        mesh.uvs[i + 1] += oz;
      }
    }
    const mat = this._resolveFallbackMaterial();
    if (!this._fallbackAdded && typeof this.viewer.add === 'function') {
      this.viewer.add({ id: this.id, mesh, material: mat, transform: { pos: [cx, 0, cz] } });
      this._fallbackAdded = true;
    } else if (this._fallbackAdded) {
      this.viewer.setMesh?.(this.id, mesh);
      this.viewer.updateTransform?.(this.id, { pos: [cx, 0, cz] });
    }
  }

  /**
   * Select visible CDLOD patches around `camPos64`, stream/populate required height tiles,
   * and upload the compact patch instance buffer in `FloatingOrigin64` RTE space.
   */
  update(camPos64 = [0, 20, 0], opts = {}) {
    if (this._disposed) return { patchCount: 0, visiblePatches: [], lodCounts: [], residentTiles: 0, rteOrigin64: this._activeOrigin64() };
    const cx = Number(camPos64[0] ?? 0);
    const cy = Number(camPos64[1] ?? 0);
    const cz = Number(camPos64[2] ?? 0);
    this._lastCam64[0] = cx;
    this._lastCam64[1] = cy;
    this._lastCam64[2] = cz;

    if (!this._rendererOwnsOrigin && opts.updateOrigin !== false && typeof this.floatingOrigin?.update === 'function') {
      this.floatingOrigin.update(this._lastCam64);
    }
    const activeOrigin = this._activeOrigin64();

    const sel = selectCdlodPatches({
      camPos64: this._lastCam64,
      worldSize: this.worldSize,
      originX: this.originX,
      originZ: this.originZ,
      lodLevels: this.lodLevels,
      basePatchSize: this.basePatchSize,
      morphStartRatio: this.morphStartRatio,
      lodDistanceFactor: this.lodDistanceFactor,
      minHeight: this.minHeight,
      maxHeight: this.maxHeight,
      frustumPlanes: opts.frustumPlanes ?? null,
      frustumOrigin64: opts.frustumOrigin64 ?? activeOrigin,
      maxPatches: this.maxPatches,
    });

    this._lastLodCounts.fill(0);
    const patches = sel.patches.length > this.atlasCapacity ? sel.patches.slice(0, this.atlasCapacity) : sel.patches;
    // Populate LRU height atlas farthest-to-nearest so near-camera tiles are always newest & never evicted mid-frame!
    for (let i = patches.length - 1; i >= 0; i--) {
      const p = patches[i];
      const res = this._ensureTileForPatch(p);
      p.tileLayer = res.tile.layer;
      p.uMin = res.uMin;
      p.vMin = res.vMin;
      p.uSpan = res.uSpan;
      p.vSpan = res.vSpan;
      this._lastLodCounts[p.lod]++;
    }
    this._lastPatches = patches;

    this._uploadLastPatchesToGpu(activeOrigin);
    this._updateFallbackMesh(this._lastCam64);

    return {
      patchCount: patches.length,
      visiblePatches: patches,
      lodCounts: Array.from(this._lastLodCounts),
      residentTiles: this._tiles.size,
      rteOrigin64: activeOrigin,
    };
  }

  /**
   * Live terrain sculpting brush: evaluates `fn(currentHeight, dist01, x64, z64)` over every texel
   * within `radius` of `(x64, z64)`, persists the edit for future streamed tiles, and streams ONLY
   * the dirty height sub-rects to GPU via `queue.writeTexture` (`0` buffer/atlas reallocations).
   */
  setBrushHeight(x64, z64, radius, fn) {
    if (this._disposed || typeof fn !== 'function') return 0;
    const x = Number(x64) || 0;
    const z = Number(z64) || 0;
    const r = Math.max(1e-4, Number(radius) || 0);
    const r2 = r * r;
    const invR = 1 / r;
    this._brushes.push({ x, z, r, r2, invR, fn });

    const n = this.tileResolution;
    const a = this.atlasResolution;
    const maxIdx = n - 1;
    let updatedTiles = 0;
    for (const tile of this._tiles.values()) {
      const step = tile.size / maxIdx;
      const minX = tile.originX64, maxX = minX + tile.size;
      const minZ = tile.originZ64, maxZ = minZ + tile.size;
      // Include the 1-texel border gutter so cross-tile normals stay continuous when sculpting on a seam.
      if (x + r < minX - step || x - r > maxX + step || z + r < minZ - step || z - r > maxZ + step) continue;

      const ax0 = Math.max(0, Math.floor((x - r - minX) / step) + 1);
      const ax1 = Math.min(a - 1, Math.ceil((x + r - minX) / step) + 1);
      const az0 = Math.max(0, Math.floor((z - r - minZ) / step) + 1);
      const az1 = Math.min(a - 1, Math.ceil((z + r - minZ) / step) + 1);
      let dirty = false;
      for (let az = az0; az <= az1; az++) {
        const wz = minZ + (az - 1) * step;
        const dz = wz - z;
        const dz2 = dz * dz;
        for (let ax = ax0; ax <= ax1; ax++) {
          const wx = minX + (ax - 1) * step;
          const dx = wx - x;
          const d2 = dx * dx + dz2;
          if (d2 > r2) continue;
          const idx = az * a + ax;
          const cur = tile.atlasHeights[idx];
          if (cur < -1e19) continue;
          const next = fn(cur, Math.sqrt(d2) * invR, wx, wz);
          if (Number.isFinite(next) && next !== cur) {
            tile.atlasHeights[idx] = next;
            dirty = true;
          }
        }
      }
      if (dirty) {
        this._gpuPass?.uploadHeightTile(tile.layer, tile.atlasHeights, {
          x: ax0,
          y: az0,
          width: ax1 - ax0 + 1,
          height: az1 - az0 + 1,
        });
        updatedTiles++;
      }
    }
    if (this._fallbackAdded) {
      this._fallbackOriginX = NaN;
      this._updateFallbackMesh(this._lastCam64);
    }
    return updatedTiles;
  }

  /** Swap the terrain material at runtime between legacy 3-colour biome, ordinary PBR, and `defineMaterial()`. */
  setMaterial(material = {}) {
    if (this._disposed) return false;
    this.materialOpts = material ?? {};
    if (this._gpuPass) {
      return this._gpuPass.setMaterial(this.materialOpts);
    }
    if (this._fallbackAdded && this.viewer) {
      this.viewer.remove?.(this.id);
      this._fallbackAdded = false;
      this._fallbackOriginX = NaN;
      this._fallbackOriginZ = NaN;
      this._updateFallbackMesh(this._lastCam64);
      return true;
    }
    return true;
  }

  /** Update properties on the active terrain material live (biome params or ordinary PBR patch). */
  updateMaterial(patch = {}) {
    if (this._disposed || !patch || typeof patch !== 'object') return false;
    if (classifyMaterial(this.materialOpts) === 'biome' && this.materialOpts && typeof this.materialOpts === 'object') {
      this.materialOpts = { ...this.materialOpts, ...patch };
    }
    if (this._gpuPass) {
      return this._gpuPass.updateMaterial(patch);
    }
    if (this._fallbackAdded && typeof this.viewer?.updateMaterial === 'function') {
      return Boolean(this.viewer.updateMaterial(this.id, patch));
    }
    return false;
  }

  /** Update a live `defineMaterial()` uniform on the terrain in O(1). */
  setUniform(name, value) {
    if (this._disposed) return false;
    if (this._gpuPass) {
      return this._gpuPass.setUniform(name, value);
    }
    if (this._fallbackAdded && typeof this.viewer?.setUniform === 'function') {
      return Boolean(this.viewer.setUniform(this.id, name, value));
    }
    return false;
  }

  /** Bind or hot-swap external 2D/3D/cube `GPUTextureView`s for a `defineMaterial({ textures })` terrain material. */
  setMaterialTextures(viewsMap) {
    if (this._disposed || !this._gpuPass) return false;
    return this._gpuPass.setMaterialTextures(viewsMap);
  }

  getStats() {
    const quads = this.tileResolution - 1;
    const trisPerPatch = this._gpuPass ? (this._gpuPass._grid.indexCount / 3) | 0 : (quads * quads + 4 * quads) * 2;
    return {
      patchCount: this._lastPatches.length,
      lodCounts: Array.from(this._lastLodCounts),
      residentTiles: this._tiles.size,
      atlasCapacity: this.atlasCapacity,
      triangleCount: this._lastPatches.length * trisPerPatch,
      gpuUploads: this._gpuPass?.uploadCount ?? 0,
      rvtEnabled: this._rvtEnabled,
      vsmEnabled: this._vsmEnabled,
      backend: this._gpuPass ? 'webgpu' : (this._fallbackAdded ? 'fallback-mesh' : 'cpu'),
      materialMode: this._gpuPass?.getMaterialMode?.() ?? classifyMaterial(this.materialOpts),
    };
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    for (const ctrl of this._loadingTiles.values()) {
      try { ctrl?.abort?.(); } catch { /* abort controller already completed */ }
    }
    this._loadingTiles.clear();
    this._loadFailures.clear();
    this._tiles.clear();
    this._brushes.length = 0;
    this._lastPatches = [];
    this._gpuPass?.dispose();
    this._gpuPass = null;
    if (this._fallbackAdded) {
      this.viewer?.remove?.(this.id);
      this._fallbackAdded = false;
    }
  }
}

/** Create a CDLOD / clipmap streaming terrain with 1-texel-bordered height tiles and patch edge skirts wired to `FloatingOrigin64`, RVT, VSM, and `PhysicsSector64`. */
export function createCdlodTerrain(viewerOrRenderer = null, opts = {}) {
  return new CdlodTerrain(viewerOrRenderer, opts);
}
