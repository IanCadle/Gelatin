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
    this.rings = (opts.rings ?? DEFAULT_WORLD_RINGS)
      .map((r) => ({
        lod: Number(r.lod ?? 0),
        radiusChunks: Math.max(1, Number(r.radiusChunks ?? 3)),
        collider: Boolean(r.collider),
        scatter: Boolean(r.scatter),
        clodErrorPx: Number(r.clodErrorPx ?? (1.0 + (r.lod ?? 0) * 0.5)),
      }))
      .sort((a, b) => a.lod - b.lod);
    this.hysteresisChunks = Math.max(0, Number(opts.hysteresisChunks ?? DEFAULT_HYSTERESIS_CHUNKS));
    this.maxConcurrentJobs = Math.max(1, Number(opts.maxConcurrentJobs ?? opts.workerPool ?? 4));
    this.maxCommitBytesPerFrame = Math.max(1, Number(opts.maxCommitBytesPerFrame ?? opts.frameUploadBudgetBytes ?? DEFAULT_MAX_COMMIT_BYTES_PER_FRAME));
    this.maxCommitMsPerFrame = Math.max(0.01, Number(opts.maxCommitMsPerFrame ?? opts.frameCommitBudgetMs ?? DEFAULT_MAX_COMMIT_MS_PER_FRAME));
    this.maxCollidersPerFrame = Math.max(1, Number(opts.maxCollidersPerFrame ?? 2));
    this.generateChunk = typeof opts.generateChunk === 'function' ? opts.generateChunk : null;
    this.onCommitChunk = typeof opts.onCommitChunk === 'function' ? opts.onCommitChunk : null;
    this.onEvictChunk = typeof (opts.onEvictChunk ?? opts.evictChunk) === 'function' ? (opts.onEvictChunk ?? opts.evictChunk) : null;
    this.floatingOrigin = opts.floatingOrigin ?? new FloatingOrigin64({ sectorSize: opts.sectorSize ?? 256 });
    this.rvt = opts.rvt ?? null;
    this.vsm = opts.vsm ?? null;
    this.lookAheadSeconds = Math.max(0, Number(opts.lookAheadSeconds ?? DEFAULT_LOOKAHEAD_SECONDS));
    this.maxLookAheadChunks = Math.max(0, Number(opts.maxLookAheadChunks ?? 3));
    this.frustumBoost = Math.max(0.05, Number(opts.frustumBoost ?? 0.25));
    this.offFrustumPenalty = Math.max(1.0, Number(opts.offFrustumPenalty ?? 2.0));
    this._nowFn = typeof opts.nowFn === 'function' ? opts.nowFn : () => performance.now();

    // State tables
    this._active = new Map();     // key -> chunk record (committed & live)
    this._inFlight = new Map();   // key -> { record, controller, promise }
    this._pending = new Map();    // key -> { cx, cy, cz, lod, ring, bounds, priority }
    this._readyQueue = [];        // array of { record, payload, uploadBytes, hasCollider, priority }
    this._readyKeys = new Set();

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
    const ringByLod = new Map(this.rings.map((r) => [r.lod, r]));

    // 1. Enumerate desired chunks across all rings around camera + velocity look-ahead anchor.
    const desiredKeys = new Set();
    const seedRingAround = (ring, anchor64, radiusChunks) => {
      const sizeMeters = this.chunkSize * Math.pow(2, ring.lod);
      const camCx = Math.floor(anchor64[0] / sizeMeters);
      const camCy = this.mode === '3d' ? Math.floor(anchor64[1] / sizeMeters) : 0;
      const camCz = Math.floor(anchor64[2] / sizeMeters);
      const rInt = Math.ceil(radiusChunks);
      const yMin = this.mode === '3d' ? camCy - rInt : 0;
      const yMax = this.mode === '3d' ? camCy + rInt : 0;

      for (let cy = yMin; cy <= yMax; cy++) {
        for (let cz = camCz - rInt; cz <= camCz + rInt; cz++) {
          for (let cx = camCx - rInt; cx <= camCx + rInt; cx++) {
            const distChunks = Math.hypot(cx - camCx, cy - camCy, cz - camCz);
            if (distChunks > radiusChunks) continue;
            const key = chunkKey(cx, cy, cz, ring.lod);
            if (desiredKeys.has(key)) continue;
            desiredKeys.add(key);
            if (this._active.has(key) || this._inFlight.has(key) || this._readyKeys.has(key)) continue;
            const bounds = computeChunkBounds64(cx, cy, cz, ring.lod, this.chunkSize, this.mode);
            const priority = this._computePriority(bounds, ring.lod);
            this._pending.set(key, { key, cx, cy, cz, lod: ring.lod, ring, bounds, priority });
          }
        }
      }
    };
    const hasLookAhead = Math.hypot(ldx, ldy, ldz) > 1e-3;
    for (const ring of this.rings) {
      seedRingAround(ring, this._camPos64, ring.radiusChunks);
      if (hasLookAhead) {
        const sizeMeters = this.chunkSize * Math.pow(2, ring.lod);
        const c0x = Math.floor(this._camPos64[0] / sizeMeters), p0x = Math.floor(this._predPos64[0] / sizeMeters);
        const c0y = this.mode === '3d' ? Math.floor(this._camPos64[1] / sizeMeters) : 0;
        const p0y = this.mode === '3d' ? Math.floor(this._predPos64[1] / sizeMeters) : 0;
        const c0z = Math.floor(this._camPos64[2] / sizeMeters), p0z = Math.floor(this._predPos64[2] / sizeMeters);
        if (c0x !== p0x || c0y !== p0y || c0z !== p0z) {
          seedRingAround(ring, this._predPos64, ring.radiusChunks);
        }
      }
    }

    // Helper: returns true when chunk has exited `radiusChunks + hysteresisChunks` of both camera and look-ahead anchor.
    const isOutsideHysteresis = (cx, cy, cz, lod) => {
      const ring = ringByLod.get(lod);
      if (!ring) return true;
      const sizeMeters = this.chunkSize * Math.pow(2, lod);
      const limit = ring.radiusChunks + this.hysteresisChunks;
      if (this._chunkDistUnits(cx, cy, cz, sizeMeters, this._camPos64) <= limit) return false;
      if (hasLookAhead && this._chunkDistUnits(cx, cy, cz, sizeMeters, this._predPos64) <= limit) return false;
      return true;
    };

    // 2a. Prune pending queue entries that left hysteresis band
    for (const [key, item] of [...this._pending.entries()]) {
      if (!desiredKeys.has(key) && isOutsideHysteresis(item.cx, item.cy, item.cz, item.lod)) {
        this._pending.delete(key);
        this.stats.cancelledCount++;
      }
    }

    // 2b. Abort stale in-flight jobs that left hysteresis band
    for (const [key, job] of [...this._inFlight.entries()]) {
      const r = job.record;
      if (isOutsideHysteresis(r.cx, r.cy, r.cz, r.lod)) {
        job.controller.abort();
        this._inFlight.delete(key);
        this.stats.cancelledCount++;
      }
    }

    // 2c. Drop ready-but-uncommitted chunks that left hysteresis band
    if (this._readyQueue.length > 0) {
      const kept = [];
      for (const item of this._readyQueue) {
        const r = item.record;
        if (isOutsideHysteresis(r.cx, r.cy, r.cz, r.lod)) {
          this._readyKeys.delete(r.key);
          this.stats.cancelledCount++;
        } else {
          kept.push(item);
        }
      }
      this._readyQueue = kept;
    }

    // 2d. Evict active chunks strictly past `radiusChunks + hysteresisChunks`
    for (const [key, rec] of [...this._active.entries()]) {
      if (isOutsideHysteresis(rec.cx, rec.cy, rec.cz, rec.lod)) {
        this._evictRecord(rec);
      }
    }

    // 3. Dispatch priority-sorted jobs up to `maxConcurrentJobs`
    this._pumpJobQueue();

    // 4. Commit ready chunks within strict per-frame byte & ms budgets
    this._pumpCommitQueue();

    return { ...this.getStats(), originShifted: originUpdate.shifted };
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
        this._readyKeys.add(item.key);
        this._readyQueue.push({
          record,
          payload,
          uploadBytes,
          hasCollider: Boolean(payload?.collider),
          priority: this._computePriority(item.bounds, item.lod),
        });
      } catch (err) {
        if (this._inFlight.get(item.key)?.controller === controller) {
          this._inFlight.delete(item.key);
        }
        if (controller.signal.aborted || err?.name === 'AbortError') {
          /* cancelled chunk generation is expected during fast camera motion */
        } else {
          this.stats.failedCount++;
        }
      }
    };

    entry.promise = run();
  }

  _pumpCommitQueue() {
    this.stats.lastFrameCommitBytes = 0;
    this.stats.lastFrameCommitMs = 0;
    this.stats.lastFrameCommittedChunks = 0;

    if (this._readyQueue.length === 0) return;
    this._readyQueue.sort((a, b) => a.priority - b.priority);

    const tStart = this._nowFn();
    let bytesUsed = 0;
    let collidersUsed = 0;
    let committed = 0;

    while (this._readyQueue.length > 0) {
      const next = this._readyQueue[0];
      const elapsedMs = this._nowFn() - tStart;

      if (committed > 0) {
        if (bytesUsed + next.uploadBytes > this.maxCommitBytesPerFrame) break;
        if (elapsedMs >= this.maxCommitMsPerFrame) break;
        if (next.hasCollider && collidersUsed >= this.maxCollidersPerFrame) break;
      }

      this._readyQueue.shift();
      this._readyKeys.delete(next.record.key);

      let handles = null;
      if (this.onCommitChunk) {
        handles = this.onCommitChunk({
          ...next.record,
          payload: next.payload,
          uploadBytes: next.uploadBytes,
          relOrigin32: this.floatingOrigin.chunkOriginToRelative(next.record.bounds.origin64),
        });
      }
      next.record.handles = handles ?? next.payload ?? null;
      this._active.set(next.record.key, next.record);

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

      bytesUsed += next.uploadBytes;
      if (next.hasCollider) collidersUsed++;
      committed++;
      this.stats.committedCount++;
      this.stats.committedBytesTotal += next.uploadBytes;

      // Enforce ms budget after committing even the first chunk
      if (this._nowFn() - tStart >= this.maxCommitMsPerFrame) break;
    }

    this.stats.lastFrameCommitBytes = bytesUsed;
    this.stats.lastFrameCommitMs = +(this._nowFn() - tStart).toFixed(4);
    this.stats.lastFrameCommittedChunks = committed;
  }

  _evictRecord(rec) {
    this._active.delete(rec.key);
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

  /** Cancel all pending/in-flight jobs and evict every active chunk with zero leaks. */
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
    this._readyKeys.clear();
    for (const rec of [...this._active.values()]) {
      this._evictRecord(rec);
    }
  }
}

export function createWorldStreamer(viewerOrOptions, maybeOptions) {
  return new WorldStreamer(viewerOrOptions, maybeOptions);
}
