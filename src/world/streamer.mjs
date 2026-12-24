// Content-Free Procedural Spatial World Streamer — Pillar 5B
// Deterministic Float64 spatial ring scheduler with hysteresis aprons, camera-direction
// priority queueing, AbortController cancellation, atomic LOD swaps, strict per-frame
// upload byte (<= 3 MiB) & main-thread ms (<= 0.4 ms) commit budgets, and zero-leak eviction.
import { FloatingOrigin64 } from '../core/floating-origin.mjs';
import { warnOnce } from '../core/index.mjs';

export const DEFAULT_MAX_COMMIT_BYTES_PER_FRAME = 3 * 1024 * 1024; // 3 MiB/frame
export const DEFAULT_MAX_COMMIT_MS_PER_FRAME = 0.4;                // 0.4 ms/frame
export const DEFAULT_HYSTERESIS_CHUNKS = 1.25;
export const DEFAULT_LOOKAHEAD_SECONDS = 1.5;
export const DEFAULT_MAX_RETRIES = 3;
export const DEFAULT_RETRY_BASE_DELAY_MS = 250;
export const DEFAULT_RETRY_MAX_DELAY_MS = 30_000;

function parentChunkKey(cx, cy, cz, fromLod, toLod, is3d) {
  const div = Math.pow(2, toLod - fromLod);
  return chunkKey(Math.floor(cx / div), is3d ? Math.floor(cy / div) : 0, Math.floor(cz / div), toLod);
}

function isAncestorChunk(anc, desc, is3d) {
  if (anc.lod <= desc.lod) return false;
  const div = Math.pow(2, anc.lod - desc.lod);
  if (Math.floor(desc.cx / div) !== anc.cx || Math.floor(desc.cz / div) !== anc.cz) return false;
  return !is3d || Math.floor(desc.cy / div) === anc.cy;
}

function boxDistToPoint(bounds, pt, is3d) {
  const dx = pt[0] < bounds.min64[0] ? bounds.min64[0] - pt[0] : (pt[0] > bounds.max64[0] ? pt[0] - bounds.max64[0] : 0);
  const dy = is3d ? (pt[1] < bounds.min64[1] ? bounds.min64[1] - pt[1] : (pt[1] > bounds.max64[1] ? pt[1] - bounds.max64[1] : 0)) : 0;
  const dz = pt[2] < bounds.min64[2] ? bounds.min64[2] - pt[2] : (pt[2] > bounds.max64[2] ? pt[2] - bounds.max64[2] : 0);
  return Math.hypot(dx, dy, dz);
}

function extractStreamerFrustum(vp, out, reversedZ = false) {
  const wp = (i, a, b, c, d) => {
    const iv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out[o] = a * iv; out[o + 1] = b * iv; out[o + 2] = c * iv; out[o + 3] = d * iv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  if (reversedZ) wp(4, vp[2], vp[6], vp[10], vp[14]);
  else wp(4, vp[3] + vp[2], vp[7] + vp[6], vp[11] + vp[10], vp[15] + vp[14]);
  wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
  return out;
}

function aabbIntersectsFrustum(planes, minX, minY, minZ, maxX, maxY, maxZ) {
  for (let i = 0; i < 24; i += 4) {
    const nx = planes[i], ny = planes[i + 1], nz = planes[i + 2], d = planes[i + 3];
    const px = nx >= 0 ? maxX : minX;
    const py = ny >= 0 ? maxY : minY;
    const pz = nz >= 0 ? maxZ : minZ;
    if (nx * px + ny * py + nz * pz + d < 0) return false;
  }
  return true;
}

export const DEFAULT_WORLD_RINGS = Object.freeze([
  Object.freeze({ lod: 0, radiusChunks: 3, collider: true,  scatter: true,  clodErrorPx: 1.0 }),
  Object.freeze({ lod: 1, radiusChunks: 4, collider: false, scatter: true,  clodErrorPx: 1.5 }),
  Object.freeze({ lod: 2, radiusChunks: 5, collider: false, scatter: false, clodErrorPx: 2.0 }),
  Object.freeze({ lod: 3, radiusChunks: 6, collider: false, scatter: false, clodErrorPx: 2.5 }),
  Object.freeze({ lod: 4, radiusChunks: 6, collider: false, scatter: false, clodErrorPx: 3.0 }),
]);

/** Deterministic canonical string key for a Float64 chunk coordinate & LOD. */
export function chunkKey(cx, cy, cz, lod) {
  return `${lod}:${cx},${cy},${cz}`;
}

/** Parse a canonical chunk key back into `{ cx, cy, cz, lod }`. */
export function parseChunkKey(key) {
  const colon = key.indexOf(':');
  const lod = Number(key.slice(0, colon));
  const [cx, cy, cz] = key.slice(colon + 1).split(',').map(Number);
  return { cx, cy, cz, lod };
}

/** Exact Float64 world origin, center, bounds, and span for chunk `(cx, cy, cz, lod)`. */
export function computeChunkBounds64(cx, cy, cz, lod, baseChunkSize, mode = '2.5d') {
  const sizeMeters = baseChunkSize * Math.pow(2, lod);
  const ox = cx * sizeMeters;
  const oy = mode === '3d' ? cy * sizeMeters : 0;
  const oz = cz * sizeMeters;
  const half = sizeMeters * 0.5;
  return {
    sizeMeters,
    origin64: new Float64Array([ox, oy, oz]),
    center64: new Float64Array([ox + half, mode === '3d' ? oy + half : 0, oz + half]),
    min64: new Float64Array([ox, oy, oz]),
    max64: new Float64Array([ox + sizeMeters, mode === '3d' ? oy + sizeMeters : 0, oz + sizeMeters]),
  };
}

function estimatePayloadBytes(payload) {
  if (!payload || typeof payload !== 'object') return 0;
  if (Number.isFinite(payload.byteLength)) return Math.max(0, payload.byteLength);
  if (Number.isFinite(payload.uploadBytes)) return Math.max(0, payload.uploadBytes);
  let total = 0;
  const countView = (v) => {
    if (ArrayBuffer.isView(v)) total += v.byteLength;
    else if (v instanceof ArrayBuffer) total += v.byteLength;
  };
  if (payload.mesh) {
    countView(payload.mesh.positions);
    countView(payload.mesh.normals);
    countView(payload.mesh.uvs);
    countView(payload.mesh.indices);
  }
  if (Array.isArray(payload.clodPages)) {
    for (const p of payload.clodPages) countView(p?.bytes ?? p);
  }
  if (Array.isArray(payload.scatter)) {
    for (const s of payload.scatter) countView(s?.data ?? s);
  }
  if (payload.collider) {
    countView(payload.collider.heights);
    countView(payload.collider.vertices);
    countView(payload.collider.indices);
  }
  return total;
}

/**
 * Content-free procedural spatial chunk streaming coordinator.
 * Orchestrates ring scheduling, hysteresis eviction, camera-direction prioritization,
 * AbortController cancellation, and frame-budgeted GPU/physics commits across 100+ km worlds.
 */
export class WorldStreamer {
  constructor(viewer = null, options = {}) {
    const opts = (viewer && typeof viewer === 'object' && !('scene' in viewer) && !('renderer' in viewer) && Object.keys(options).length === 0)
      ? viewer
      : options;
    this.viewer = (opts === viewer) ? null : viewer;
    this.chunkSize = Math.max(1, Number(opts.chunkSize ?? 64));
    this.mode = opts.mode === '3d' ? '3d' : '2.5d';
    const ringMap = new Map();
    for (const r of (opts.rings ?? DEFAULT_WORLD_RINGS)) {
      const lod = Math.max(0, Math.round(Number(r.lod ?? 0)));
      const next = {
        lod,
        radiusChunks: Math.max(1, Number(r.radiusChunks ?? 3)),
        collider: Boolean(r.collider),
        scatter: Boolean(r.scatter),
        clodErrorPx: Number(r.clodErrorPx ?? (1.0 + lod * 0.5)),
      };
      const prev = ringMap.get(lod);
      if (!prev) ringMap.set(lod, next);
      else {
        prev.radiusChunks = Math.max(prev.radiusChunks, next.radiusChunks);
        prev.collider = prev.collider || next.collider;
        prev.scatter = prev.scatter || next.scatter;
        prev.clodErrorPx = Math.min(prev.clodErrorPx, next.clodErrorPx);
      }
    }
    this.rings = [...ringMap.values()].sort((a, b) => a.lod - b.lod);
    this.hysteresisChunks = Math.max(0, Number(opts.hysteresisChunks ?? DEFAULT_HYSTERESIS_CHUNKS));
    this.maxConcurrentJobs = Math.max(1, Number(opts.maxConcurrentJobs ?? opts.workerPool ?? 4));
    this.maxCommitBytesPerFrame = Math.max(1, Number(opts.maxCommitBytesPerFrame ?? opts.frameUploadBudgetBytes ?? DEFAULT_MAX_COMMIT_BYTES_PER_FRAME));
    this.maxCommitMsPerFrame = Math.max(0.01, Number(opts.maxCommitMsPerFrame ?? opts.frameCommitBudgetMs ?? DEFAULT_MAX_COMMIT_MS_PER_FRAME));
    this.maxCollidersPerFrame = Math.max(1, Number(opts.maxCollidersPerFrame ?? 2));
    const rawRetries = opts.maxRetries === undefined ? DEFAULT_MAX_RETRIES : Number(opts.maxRetries);
    this.maxRetries = Number.isFinite(rawRetries) ? Math.max(0, Math.floor(rawRetries)) : DEFAULT_MAX_RETRIES;
    this.retryBaseDelayMs = Math.max(1, Number(opts.retryBaseDelayMs ?? DEFAULT_RETRY_BASE_DELAY_MS));
    this.retryMaxDelayMs = Math.max(this.retryBaseDelayMs, Number(opts.retryMaxDelayMs ?? DEFAULT_RETRY_MAX_DELAY_MS));
    this.generateChunk = typeof opts.generateChunk === 'function' ? opts.generateChunk : null;
    this.onCommitChunk = typeof opts.onCommitChunk === 'function' ? opts.onCommitChunk : null;
    this.onEvictChunk = typeof (opts.onEvictChunk ?? opts.evictChunk) === 'function' ? (opts.onEvictChunk ?? opts.evictChunk) : null;
    this.onChunkError = typeof opts.onChunkError === 'function' ? opts.onChunkError : null;
    this.floatingOrigin = opts.floatingOrigin ?? new FloatingOrigin64({ sectorSize: opts.sectorSize ?? 256 });
    this.rvt = opts.rvt ?? null;
    this.vsm = opts.vsm ?? null;
    this.lookAheadSeconds = Math.max(0, Number(opts.lookAheadSeconds ?? DEFAULT_LOOKAHEAD_SECONDS));
    this.maxLookAheadChunks = Math.max(0, Number(opts.maxLookAheadChunks ?? 3));
    this.frustumBoost = Math.max(0.05, Number(opts.frustumBoost ?? 0.25));
    this.offFrustumPenalty = Math.max(1.0, Number(opts.offFrustumPenalty ?? 2.0));
    this._nowFn = typeof opts.nowFn === 'function' ? opts.nowFn : () => performance.now();

    // State tables
    this._active = new Map();           // key -> chunk record (committed & live)
    this._activeDescCount = new Map();  // ancestor key -> count of live strict descendants
    this._inFlight = new Map();         // key -> { record, controller, promise }
    this._pending = new Map();          // key -> { cx, cy, cz, lod, ring, bounds, priority }
    this._readyQueue = [];              // array of { record, payload, uploadBytes, hasCollider, priority }
    this._readyMap = new Map();         // key -> ready entry
    this._splitNodes = new Set();       // quadtree/octree node keys currently subdivided (hysteresis)
    this._desired = new Map();          // key -> desired leaf descriptor from latest update()
    this._desiredDescCount = new Map(); // ancestor key -> count of desired strict descendants
    this._failures = new Map();         // key -> ChunkErrorRecord (once-reported + exponential backoff)

    this._camPos64 = new Float64Array(3);
    this._prevCamPos64 = new Float64Array(3);
    this._camVelocity = new Float64Array(3);
    this._predPos64 = new Float64Array(3);
    this._hasPrevCam = false;
    this._lastUpdateMs = 0;
    this._camForward = new Float32Array([0, 0, -1]);
    this._frustumPlanes = new Float32Array(24);
    this._frustumOrigin64 = new Float64Array(3);
    this._hasFrustum = false;
    this._disposed = false;

    this.stats = {
      generatedCount: 0,
      committedCount: 0,
      evictedCount: 0,
      cancelledCount: 0,
      failedCount: 0,
      committedBytesTotal: 0,
      lastFrameCommitBytes: 0,
      lastFrameCommitMs: 0,
      lastFrameCommittedChunks: 0,
    };
  }

  /** Normalized Euclidean distance in chunk units from anchor to chunk `(cx, cy, cz)` at `lod`. */
  _chunkDistUnits(cx, cy, cz, sizeMeters, anchor64 = this._camPos64) {
    const camCx = Math.floor(anchor64[0] / sizeMeters);
    const camCy = this.mode === '3d' ? Math.floor(anchor64[1] / sizeMeters) : 0;
    const camCz = Math.floor(anchor64[2] / sizeMeters);
    const dx = cx - camCx;
    const dy = this.mode === '3d' ? (cy - camCy) : 0;
    const dz = cz - camCz;
    return Math.hypot(dx, dy, dz);
  }

  _chunkInFrustum(bounds) {
    if (!this._hasFrustum) return true;
    const ox = this._frustumOrigin64[0], oy = this._frustumOrigin64[1], oz = this._frustumOrigin64[2];
    const minX = bounds.min64[0] - ox, maxX = bounds.max64[0] - ox;
    const minZ = bounds.min64[2] - oz, maxZ = bounds.max64[2] - oz;
    const minY = this.mode === '3d' ? (bounds.min64[1] - oy) : (this._camPos64[1] - oy - bounds.sizeMeters);
    const maxY = this.mode === '3d' ? (bounds.max64[1] - oy) : (this._camPos64[1] - oy + bounds.sizeMeters);
    return aabbIntersectsFrustum(this._frustumPlanes, minX, minY, minZ, maxX, maxY, maxZ);
  }

  /** Priority score (lower = higher priority): fine LOD first, then in-frustum + velocity look-ahead + front-of-camera + distance. */
  _computePriority(bounds, lod) {
    const dx = bounds.center64[0] - this._camPos64[0];
    const dy = this.mode === '3d' ? (bounds.center64[1] - this._camPos64[1]) : 0;
    const dz = bounds.center64[2] - this._camPos64[2];
    const dist = Math.hypot(dx, dy, dz);

    const pdx = bounds.center64[0] - this._predPos64[0];
    const pdy = this.mode === '3d' ? (bounds.center64[1] - this._predPos64[1]) : 0;
    const pdz = bounds.center64[2] - this._predPos64[2];
    const predDist = Math.hypot(pdx, pdy, pdz);
    const effDist = Math.min(dist, predDist * 0.9);

    let forwardPenalty = 1.0;
    if (dist > 1e-4) {
      const dot = (dx * this._camForward[0] + dy * this._camForward[1] + dz * this._camForward[2]) / dist;
      // Chunks directly ahead get ~0.55x distance score; chunks behind get ~1.45x
      forwardPenalty = 1.0 - Math.max(-1, Math.min(1, dot)) * 0.45;
    }
    const frustumWeight = this._hasFrustum
      ? (this._chunkInFrustum(bounds) ? this.frustumBoost : this.offFrustumPenalty)
      : 1.0;
    return lod * 1e6 + effDist * forwardPenalty * frustumWeight;
  }

  _updateFrustumFromOpts(opts) {
    this._hasFrustum = false;
    this._frustumOrigin64[0] = 0; this._frustumOrigin64[1] = 0; this._frustumOrigin64[2] = 0;
    if (!opts) return;
    if (opts.frustumOrigin64) {
      this._frustumOrigin64[0] = Number(opts.frustumOrigin64[0] ?? 0);
      this._frustumOrigin64[1] = Number(opts.frustumOrigin64[1] ?? 0);
      this._frustumOrigin64[2] = Number(opts.frustumOrigin64[2] ?? 0);
    }
    const src = opts.frustumPlanes ?? opts.frustum ?? opts.camera;
    if (src) {
      if (src.length === 24) {
        this._frustumPlanes.set(src);
        this._hasFrustum = true;
      } else if (src.planes?.length === 24) {
        this._frustumPlanes.set(src.planes);
        this._hasFrustum = true;
      } else if (src.viewProjReversedZ?.length === 16) {
        extractStreamerFrustum(src.viewProjReversedZ, this._frustumPlanes, true);
        this._hasFrustum = true;
      } else if (src.viewProjGL?.length === 16) {
        extractStreamerFrustum(src.viewProjGL, this._frustumPlanes, false);
        this._hasFrustum = true;
      } else if (src.length === 16) {
        extractStreamerFrustum(src, this._frustumPlanes, Boolean(opts.reversedZ));
        this._hasFrustum = true;
      }
      return;
    }
    if (opts.viewProjReversedZ?.length === 16) {
      extractStreamerFrustum(opts.viewProjReversedZ, this._frustumPlanes, true);
      this._hasFrustum = true;
    } else if ((opts.viewProjGL ?? opts.viewProj)?.length === 16) {
      extractStreamerFrustum(opts.viewProjGL ?? opts.viewProj, this._frustumPlanes, Boolean(opts.reversedZ));
      this._hasFrustum = true;
    }
  }

  /**
   * Main per-frame update:
   *  1. Updates `FloatingOrigin64` sector anchor, camera velocity look-ahead, and frustum planes
   *  2. Evaluates all rings (plus predicted velocity look-ahead), cancels stale jobs & evicts past `radius + hysteresis`
   *  3. Schedules priority-sorted new chunk jobs up to `maxConcurrentJobs`
   *  4. Commits ready chunks strictly within `maxCommitBytesPerFrame` & `maxCommitMsPerFrame`
   */
  update(camPos64, camForward = null, opts = null) {
    if (this._disposed) return this.getStats();
    if (camForward && typeof camForward === 'object' && !Array.isArray(camForward) && !ArrayBuffer.isView(camForward) && opts == null) {
      opts = camForward;
      camForward = opts.forward ?? opts.camForward ?? opts.camera?.forward ?? null;
    }

    const nx = Number(camPos64[0] ?? 0);
    const ny = Number(camPos64[1] ?? 0);
    const nz = Number(camPos64[2] ?? 0);
    const nowMs = this._nowFn();

    // Update camera velocity & look-ahead prediction (34.02).
    if (opts?.velocity) {
      this._camVelocity[0] = Number(opts.velocity[0] ?? 0);
      this._camVelocity[1] = Number(opts.velocity[1] ?? 0);
      this._camVelocity[2] = Number(opts.velocity[2] ?? 0);
    } else if (this._hasPrevCam) {
      const dx = nx - this._prevCamPos64[0];
      const dy = this.mode === '3d' ? (ny - this._prevCamPos64[1]) : 0;
      const dz = nz - this._prevCamPos64[2];
      const jump = Math.hypot(dx, dy, dz);
      const teleportThreshold = this.chunkSize * 16;
      if (jump > teleportThreshold) {
        // Large teleport jump: reset velocity instead of preloading bogus far-away chunks.
        this._camVelocity[0] = 0; this._camVelocity[1] = 0; this._camVelocity[2] = 0;
      } else {
        const rawDt = Number.isFinite(opts?.dt) && opts.dt > 0 ? opts.dt : (nowMs - this._lastUpdateMs) / 1000;
        const dt = Number.isFinite(opts?.dt) && opts.dt > 0 ? opts.dt : Math.max(1 / 120, Math.min(1.0, rawDt > 0 ? rawDt : 1 / 60));
        const ivx = dx / dt, ivy = dy / dt, ivz = dz / dt;
        this._camVelocity[0] = this._camVelocity[0] * 0.4 + ivx * 0.6;
        this._camVelocity[1] = this._camVelocity[1] * 0.4 + ivy * 0.6;
        this._camVelocity[2] = this._camVelocity[2] * 0.4 + ivz * 0.6;
      }
    }
    this._prevCamPos64[0] = nx; this._prevCamPos64[1] = ny; this._prevCamPos64[2] = nz;
    this._hasPrevCam = true;
    this._lastUpdateMs = nowMs;

    this._camPos64[0] = nx;
    this._camPos64[1] = ny;
    this._camPos64[2] = nz;
    if (camForward) {
      const fx = Number(camForward[0] ?? 0);
      const fy = Number(camForward[1] ?? 0);
      const fz = Number(camForward[2] ?? -1);
      const fl = Math.hypot(fx, fy, fz);
      if (fl > 1e-6) {
        this._camForward[0] = fx / fl;
        this._camForward[1] = fy / fl;
        this._camForward[2] = fz / fl;
      }
    }

    // Compute clamped look-ahead anchor in Float64 world space.
    const laSec = Number.isFinite(opts?.lookAheadSeconds) ? Math.max(0, Number(opts.lookAheadSeconds)) : this.lookAheadSeconds;
    let ldx = this._camVelocity[0] * laSec;
    let ldy = this.mode === '3d' ? (this._camVelocity[1] * laSec) : 0;
    let ldz = this._camVelocity[2] * laSec;
    const maxLaMeters = this.chunkSize * this.maxLookAheadChunks;
    const laLen = Math.hypot(ldx, ldy, ldz);
    if (laLen > maxLaMeters && laLen > 1e-6) {
      const k = maxLaMeters / laLen;
      ldx *= k; ldy *= k; ldz *= k;
    }
    this._predPos64[0] = nx + ldx;
    this._predPos64[1] = ny + ldy;
    this._predPos64[2] = nz + ldz;

    this._updateFrustumFromOpts(opts);

    const originUpdate = this.floatingOrigin.update(this._camPos64);
    if (this.rings.length === 0) return { ...this.getStats(), originShifted: originUpdate.shifted };
    const ringByLod = new Map(this.rings.map((r) => [r.lod, r]));
    const is3d = this.mode === '3d';

    // 1. Build a single-LOD disjoint quadtree (2.5D) / octree (3D) partition top-down from the coarsest ring.
    // Every point in the streamed world belongs to EXACTLY ONE desired chunk (fixes multi-LOD overlap F42).
    const desired = new Map();
    const desiredDescCount = new Map();
    const nextSplitNodes = new Set();
    const seenRoots = new Set();
    const hasLookAhead = Math.hypot(ldx, ldy, ldz) > 1e-3;

    const visitNode = (cx, cy, cz, lodIdx) => {
      const ring = this.rings[lodIdx];
      const key = chunkKey(cx, cy, cz, ring.lod);
      const bounds = computeChunkBounds64(cx, cy, cz, ring.lod, this.chunkSize, this.mode);
      if (lodIdx > 0) {
        const childRing = this.rings[lodIdx - 1];
        const childSize = this.chunkSize * Math.pow(2, childRing.lod);
        const dist = boxDistToPoint(bounds, this._camPos64, is3d);
        const limit = (this._splitNodes.has(key) ? (childRing.radiusChunks + this.hysteresisChunks) : childRing.radiusChunks) * childSize;
        if (dist <= limit) {
          nextSplitNodes.add(key);
          const step = Math.max(1, Math.round(Math.pow(2, ring.lod - childRing.lod)));
          const yStart = is3d ? cy * step : 0, yEnd = is3d ? (cy + 1) * step : 1;
          for (let ny = yStart; ny < yEnd; ny++) {
            for (let nz = cz * step; nz < (cz + 1) * step; nz++) {
              for (let nx = cx * step; nx < (cx + 1) * step; nx++) {
                visitNode(nx, ny, nz, lodIdx - 1);
              }
            }
          }
          return;
        }
      }
      desired.set(key, { key, cx, cy, cz, lod: ring.lod, ring, bounds });
      this._bumpAncestors(desiredDescCount, cx, cy, cz, ring.lod, 1);
    };

    const topIdx = this.rings.length - 1;
    const topRing = this.rings[topIdx];
    let topRadiusChunks = topRing.radiusChunks;
    for (const r of this.rings) {
      topRadiusChunks = Math.max(topRadiusChunks, r.radiusChunks * Math.pow(2, r.lod - topRing.lod));
    }
    const seedRootAround = (anchor64) => {
      const sizeMeters = this.chunkSize * Math.pow(2, topRing.lod);
      const camCx = Math.floor(anchor64[0] / sizeMeters);
      const camCy = is3d ? Math.floor(anchor64[1] / sizeMeters) : 0;
      const camCz = Math.floor(anchor64[2] / sizeMeters);
      const rInt = Math.ceil(topRadiusChunks);
      const yMin = is3d ? camCy - rInt : 0;
      const yMax = is3d ? camCy + rInt : 0;
      for (let cy = yMin; cy <= yMax; cy++) {
        for (let cz = camCz - rInt; cz <= camCz + rInt; cz++) {
          for (let cx = camCx - rInt; cx <= camCx + rInt; cx++) {
            if (Math.hypot(cx - camCx, cy - camCy, cz - camCz) > topRadiusChunks) continue;
            const rk = chunkKey(cx, cy, cz, topRing.lod);
            if (seenRoots.has(rk)) continue;
            seenRoots.add(rk);
            visitNode(cx, cy, cz, topIdx);
          }
        }
      }
    };
    seedRootAround(this._camPos64);
    if (hasLookAhead) {
      const topSize = this.chunkSize * Math.pow(2, topRing.lod);
      const c0x = Math.floor(this._camPos64[0] / topSize), p0x = Math.floor(this._predPos64[0] / topSize);
      const c0y = is3d ? Math.floor(this._camPos64[1] / topSize) : 0;
      const p0y = is3d ? Math.floor(this._predPos64[1] / topSize) : 0;
      const c0z = Math.floor(this._camPos64[2] / topSize), p0z = Math.floor(this._predPos64[2] / topSize);
      if (c0x !== p0x || c0y !== p0y || c0z !== p0z) seedRootAround(this._predPos64);
    }

    this._splitNodes = nextSplitNodes;
    this._desired = desired;
    this._desiredDescCount = desiredDescCount;

    // Schedule missing desired leaves, respecting exponential backoff & maxRetries for failed chunks.
    for (const item of desired.values()) {
      const key = item.key;
      if (this._active.has(key) || this._inFlight.has(key) || this._readyMap.has(key)) continue;
      const fail = this._failures.get(key);
      if (fail && (fail.exhausted || nowMs < fail.nextRetryAtMs)) continue;
      const priority = this._computePriority(item.bounds, item.lod);
      this._pending.set(key, { ...item, priority });
    }

    const isSupersededByOtherLod = (cx, cy, cz, lod) => (
      this._hasDesiredAncestor(cx, cy, cz, lod)
      || (desiredDescCount.get(chunkKey(cx, cy, cz, lod)) ?? 0) > 0
    );

    // Helper: returns true when chunk has exited `radiusChunks + hysteresisChunks` of both camera and look-ahead anchor.
    const isOutsideHysteresis = (cx, cy, cz, lod) => {
      const ring = ringByLod.get(lod);
      if (!ring) return true;
      const sizeMeters = this.chunkSize * Math.pow(2, lod);
      const effRadius = lod === topRing.lod ? topRadiusChunks : ring.radiusChunks;
      const limit = effRadius + this.hysteresisChunks;
      if (this._chunkDistUnits(cx, cy, cz, sizeMeters, this._camPos64) <= limit) return false;
      if (hasLookAhead && this._chunkDistUnits(cx, cy, cz, sizeMeters, this._predPos64) <= limit) return false;
      return true;
    };

    // 2a. Prune pending queue entries that are no longer desired
    for (const [key] of [...this._pending.entries()]) {
      if (!desired.has(key)) {
        this._pending.delete(key);
        this.stats.cancelledCount++;
      }
    }

    // 2b. Abort stale in-flight jobs that were superseded by another LOD or left hysteresis band
    for (const [key, job] of [...this._inFlight.entries()]) {
      const r = job.record;
      if (!desired.has(key) && (isSupersededByOtherLod(r.cx, r.cy, r.cz, r.lod) || isOutsideHysteresis(r.cx, r.cy, r.cz, r.lod))) {
        job.controller.abort();
        this._inFlight.delete(key);
        this.stats.cancelledCount++;
      }
    }

    // 2c. Drop ready-but-uncommitted chunks that were superseded by another LOD, conflict with an active LOD, or left hysteresis band
    if (this._readyQueue.length > 0) {
      const kept = [];
      for (const item of this._readyQueue) {
        const r = item.record;
        if (
          !desired.has(r.key)
          && (
            isSupersededByOtherLod(r.cx, r.cy, r.cz, r.lod)
            || isOutsideHysteresis(r.cx, r.cy, r.cz, r.lod)
            || this._findActiveAncestor(r.cx, r.cy, r.cz, r.lod)
            || (this._activeDescCount.get(r.key) ?? 0) > 0
          )
        ) {
          this._readyMap.delete(r.key);
          this.stats.cancelledCount++;
        } else {
          kept.push(item);
        }
      }
      this._readyQueue = kept;
    }

    // 2d. Evict active chunks that left the world horizon; keep chunks awaiting an atomic LOD swap until replacement is ready.
    for (const [key, rec] of [...this._active.entries()]) {
      if (desired.has(key)) continue;
      if (isSupersededByOtherLod(rec.cx, rec.cy, rec.cz, rec.lod)) continue;
      if (isOutsideHysteresis(rec.cx, rec.cy, rec.cz, rec.lod)) {
        this._evictRecord(rec);
      }
    }

    // 3. Dispatch priority-sorted jobs up to `maxConcurrentJobs`
    this._pumpJobQueue();

    // 4. Commit ready chunks & execute atomic parent/child swaps within per-frame byte & ms budgets
    this._pumpCommitQueue();

    return { ...this.getStats(), originShifted: originUpdate.shifted };
  }

  _bumpAncestors(map, cx, cy, cz, lod, delta) {
    const is3d = this.mode === '3d';
    for (let i = 0; i < this.rings.length; i++) {
      const rl = this.rings[i].lod;
      if (rl <= lod) continue;
      const pk = parentChunkKey(cx, cy, cz, lod, rl, is3d);
      const next = (map.get(pk) ?? 0) + delta;
      if (next > 0) map.set(pk, next);
      else map.delete(pk);
    }
  }

  _findActiveAncestor(cx, cy, cz, lod) {
    const is3d = this.mode === '3d';
    for (let i = 0; i < this.rings.length; i++) {
      const rl = this.rings[i].lod;
      if (rl <= lod) continue;
      const anc = this._active.get(parentChunkKey(cx, cy, cz, lod, rl, is3d));
      if (anc) return anc;
    }
    return null;
  }

  _hasDesiredAncestor(cx, cy, cz, lod) {
    const is3d = this.mode === '3d';
    for (let i = 0; i < this.rings.length; i++) {
      const rl = this.rings[i].lod;
      if (rl <= lod) continue;
      if (this._desired.has(parentChunkKey(cx, cy, cz, lod, rl, is3d))) return true;
    }
    return false;
  }

  _pumpJobQueue() {
    if (this._disposed || this._pending.size === 0) return;
    const slots = this.maxConcurrentJobs - this._inFlight.size;
    if (slots <= 0) return;

    const candidates = [...this._pending.values()];
    for (const c of candidates) c.priority = this._computePriority(c.bounds, c.lod);
    candidates.sort((a, b) => a.priority - b.priority);

    for (let i = 0; i < candidates.length && this._inFlight.size < this.maxConcurrentJobs; i++) {
      const item = candidates[i];
      this._pending.delete(item.key);
      this._startChunkJob(item);
    }
  }

  _startChunkJob(item) {
    const controller = new AbortController();
    const record = {
      key: item.key,
      cx: item.cx,
      cy: item.cy,
      cz: item.cz,
      lod: item.lod,
      ring: item.ring,
      bounds: item.bounds,
      handles: null,
    };

    const entry = { record, controller, promise: null };
    this._inFlight.set(item.key, entry);

    const run = async () => {
      try {
        const payload = this.generateChunk
          ? await this.generateChunk({
            key: item.key,
            cx: item.cx,
            cy: item.cy,
            cz: item.cz,
            lod: item.lod,
            origin64: item.bounds.origin64,
            sizeMeters: item.bounds.sizeMeters,
            ring: item.ring,
            signal: controller.signal,
          })
          : { byteLength: 0 };

        const isCurrent = this._inFlight.get(item.key)?.controller === controller;
        if (this._disposed || controller.signal.aborted || !isCurrent) {
          if (isCurrent) this._inFlight.delete(item.key);
          return;
        }
        this._inFlight.delete(item.key);
        this.stats.generatedCount++;

        const uploadBytes = estimatePayloadBytes(payload);
        const readyEntry = {
          record,
          payload,
          uploadBytes,
          hasCollider: Boolean(payload?.collider),
          priority: this._computePriority(item.bounds, item.lod),
          failure: this._failures.get(item.key), // settled by this build, and taken up again if its commit fails
        };
        this._failures.delete(item.key);
        this._readyMap.set(item.key, readyEntry);
        this._readyQueue.push(readyEntry);
      } catch (err) {
        const isCurrent = this._inFlight.get(item.key)?.controller === controller;
        if (isCurrent) this._inFlight.delete(item.key);
        if (this._disposed || controller.signal.aborted || err?.name === 'AbortError' || !isCurrent) {
          /* cancelled or superseded chunk generation is expected during fast camera motion */
        } else {
          this._recordFailure(item, err);
        }
      }
    };

    entry.promise = run();
  }

  /**
   * Report a chunk that failed to build or commit (once), and schedule its next try with exponential backoff.
   * Only builds that fail in a row use up `maxRetries`. A commit throws because of what the app is in (no renderer yet, a lost
   * device), not because of the chunk, so it is retried for as long as the chunk is wanted.
   */
  _recordFailure(item, err, prev = this._failures.get(item.key), isCommit = false) {
    this.stats.failedCount++;
    const failAt = this._nowFn();
    const attempts = (prev?.attempts ?? 0) + 1;
    const retriesRemaining = isCommit ? Infinity : Math.min(this.maxRetries, (prev?.retriesRemaining ?? Infinity) - 1);
    const exhausted = retriesRemaining === 0;
    const delayMs = exhausted
      ? null
      : Math.min(this.retryMaxDelayMs, this.retryBaseDelayMs * Math.pow(2, attempts - 1));
    const message = err?.message ?? String(err);
    const info = {
      key: item.key,
      cx: item.cx,
      cy: item.cy,
      cz: item.cz,
      lod: item.lod,
      error: err,
      message,
      attempts,
      maxRetries: this.maxRetries,
      retriesRemaining,
      exhausted,
      firstFailedAtMs: prev?.firstFailedAtMs ?? failAt,
      lastFailedAtMs: failAt,
      nextRetryAtMs: exhausted ? null : failAt + delayMs,
    };
    this._failures.set(item.key, info);
    if (!prev) {
      warnOnce(`WorldStreamer chunk ${item.key} failed: ${message}`);
      if (this.onChunkError) this.onChunkError({ ...info });
    }
  }

  /** Commit one ready chunk. If `onCommitChunk` throws, the chunk counts as failed: it leaves the queue and is built again after its backoff, however often that happens. */
  _commitReadyItem(next) {
    this._readyMap.delete(next.record.key);
    let handles = null;
    if (this.onCommitChunk) {
      try {
        handles = this.onCommitChunk({
          ...next.record,
          payload: next.payload,
          uploadBytes: next.uploadBytes,
          relOrigin32: this.floatingOrigin.chunkOriginToRelative(next.record.bounds.origin64),
        });
      } catch (err) {
        if (!this._disposed) this._recordFailure(next.record, err, next.failure, true);
        throw err;
      }
    }
    next.record.handles = handles ?? next.payload ?? null;
    this._active.set(next.record.key, next.record);
    this._bumpAncestors(this._activeDescCount, next.record.cx, next.record.cy, next.record.cz, next.record.lod, 1);
    this.stats.committedCount++;
    this.stats.committedBytesTotal += next.uploadBytes;
    if (this._disposed) { // onCommitChunk() itself called dispose(), which could not know the handles of this chunk yet
      this._evictRecord(next.record);
      return;
    }

    // Notify attached RVT & VSM systems of newly committed terrain/geometry rect
    const b = next.record.bounds;
    if (this.rvt) {
      if (typeof this.rvt.invalidateWorldRect64 === 'function') {
        this.rvt.invalidateWorldRect64(b.min64[0], b.min64[2], b.max64[0], b.max64[2]);
      } else {
        warnOnce('WorldStreamer: attached rvt lacks invalidateWorldRect64(); streamed chunks will not invalidate cached virtual texture tiles.');
      }
    }
    if (this.vsm) {
      if (typeof this.vsm.invalidateWorldRect64 === 'function') {
        this.vsm.invalidateWorldRect64(b.min64[0], b.min64[2], b.max64[0], b.max64[2]);
      } else {
        warnOnce('WorldStreamer: attached vsm lacks invalidateWorldRect64(); streamed chunks will not invalidate cached shadow pages.');
      }
    }
  }

  _pumpCommitQueue() {
    this.stats.lastFrameCommitBytes = 0;
    this.stats.lastFrameCommitMs = 0;
    this.stats.lastFrameCommittedChunks = 0;

    if (this._readyQueue.length === 0) return;
    this._readyQueue.sort((a, b) => a.priority - b.priority);

    const is3d = this.mode === '3d';
    const tStart = this._nowFn();
    let bytesUsed = 0;
    let collidersUsed = 0;
    let committed = 0;
    const skippedAncestors = new Set();

    try {
      for (const next of this._readyQueue) {
        const key = next.record.key;
        if (!this._readyMap.has(key)) continue; // committed with its group

        // Case A: Active coarser ancestor covers this chunk -> hold until ALL desired leaves inside that ancestor are ready, then swap atomically!
        const anc = this._findActiveAncestor(next.record.cx, next.record.cy, next.record.cz, next.record.lod);
        if (anc) {
          if (skippedAncestors.has(anc.key)) continue;
          const group = [];
          let allReady = true;
          for (const d of this._desired.values()) {
            if (!isAncestorChunk(anc, d, is3d)) continue;
            const readyItem = this._readyMap.get(d.key);
            if (!readyItem) { allReady = false; break; }
            group.push(readyItem);
          }
          if (!allReady || group.length === 0) {
            skippedAncestors.add(anc.key);
            continue;
          }
          let groupBytes = 0, groupColliders = 0;
          for (const g of group) { groupBytes += g.uploadBytes; if (g.hasCollider) groupColliders++; }
          const elapsedMs = this._nowFn() - tStart;
          if (committed > 0 && (
            bytesUsed + groupBytes > this.maxCommitBytesPerFrame
            || elapsedMs >= this.maxCommitMsPerFrame
            || (groupColliders > 0 && collidersUsed + groupColliders > this.maxCollidersPerFrame)
          )) break;
          this._evictRecord(anc);
          for (const g of group) {
            if (this._disposed) return; // by a callback of this swap
            this._commitReadyItem(g);
            bytesUsed += g.uploadBytes;
            if (g.hasCollider) collidersUsed++;
            committed++;
          }
          if (this._nowFn() - tStart >= this.maxCommitMsPerFrame) break;
          continue;
        }

        // Case B: Empty ground OR coarsening swap (evict all active descendants inside `next` + commit `next` atomically!)
        const elapsedMs = this._nowFn() - tStart;
        if (committed > 0 && (
          bytesUsed + next.uploadBytes > this.maxCommitBytesPerFrame
          || elapsedMs >= this.maxCommitMsPerFrame
          || (next.hasCollider && collidersUsed >= this.maxCollidersPerFrame)
        )) break;

        if ((this._activeDescCount.get(key) ?? 0) > 0) {
          for (const rec of [...this._active.values()]) {
            if (isAncestorChunk(next.record, rec, is3d)) this._evictRecord(rec);
          }
          if (this._disposed) return; // by onEvictChunk()
        }
        this._commitReadyItem(next);
        bytesUsed += next.uploadBytes;
        if (next.hasCollider) collidersUsed++;
        committed++;

        // Enforce ms budget after committing even the first chunk
        if (this._nowFn() - tStart >= this.maxCommitMsPerFrame) break;
      }
    } finally {
      // Also when a user callback threw: what was taken out of `_readyMap` is done, the rest waits for the next update.
      this._readyQueue = this._readyQueue.filter((item) => this._readyMap.has(item.record.key));
      this.stats.lastFrameCommitBytes = bytesUsed;
      this.stats.lastFrameCommitMs = +(this._nowFn() - tStart).toFixed(4);
      this.stats.lastFrameCommittedChunks = committed;
    }
  }

  _evictRecord(rec) {
    if (!this._active.has(rec.key)) return;
    this._active.delete(rec.key);
    this._bumpAncestors(this._activeDescCount, rec.cx, rec.cy, rec.cz, rec.lod, -1);
    this.stats.evictedCount++;
    if (this.onEvictChunk) {
      this.onEvictChunk({
        key: rec.key,
        cx: rec.cx,
        cy: rec.cy,
        cz: rec.cz,
        lod: rec.lod,
        bounds: rec.bounds,
        handles: rec.handles,
      });
    }
    rec.handles = null;
  }

  /** Wait for all currently in-flight chunk generation promises to settle (useful in tests/tools). */
  async flushInFlight() {
    if (this._inFlight.size === 0) return;
    await Promise.allSettled([...this._inFlight.values()].map((j) => j.promise));
  }

  /** Return shallow snapshot of active committed chunk records. */
  getActiveChunks() {
    return [...this._active.values()];
  }

  /** Return snapshot of recorded chunk build and commit errors and exponential-backoff retry state. */
  getErrors() {
    return [...this._failures.values()].map((e) => ({ ...e }));
  }

  /** Return live telemetry counters and floating-origin anchor state. */
  getStats() {
    return {
      ...this.stats,
      activeChunks: this._active.size,
      inFlightJobs: this._inFlight.size,
      pendingJobs: this._pending.size,
      readyCommitQueue: this._readyQueue.length,
      originEpoch: this.floatingOrigin.epoch,
      rteOrigin64: [
        this.floatingOrigin.rteOrigin64[0],
        this.floatingOrigin.rteOrigin64[1],
        this.floatingOrigin.rteOrigin64[2],
      ],
    };
  }

  /** Cancel all pending/in-flight jobs and evict every active chunk with zero leaks. An error of `onEvictChunk` is thrown after the last chunk. */
  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    for (const [, job] of this._inFlight.entries()) {
      job.controller.abort();
      this.stats.cancelledCount++;
    }
    this._inFlight.clear();
    this._pending.clear();
    this._readyQueue.length = 0;
    this._readyMap.clear();
    this._splitNodes.clear();
    this._desired.clear();
    this._desiredDescCount.clear();
    this._failures.clear();
    const errors = [];
    for (const rec of [...this._active.values()]) {
      try { this._evictRecord(rec); } catch (err) { errors.push(err); }
    }
    this._activeDescCount.clear();
    for (const err of errors.slice(1)) warnOnce(`WorldStreamer.dispose(): onEvictChunk failed for more than one chunk: ${err?.message ?? err}`);
    if (errors.length > 0) throw errors[0];
  }
}

export function createWorldStreamer(viewerOrOptions, maybeOptions) {
  return new WorldStreamer(viewerOrOptions, maybeOptions);
}
