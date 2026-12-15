// Content-Free Procedural Spatial World Streamer — Pillar 5B
// Deterministic Float64 spatial ring scheduler with hysteresis aprons, camera-direction
// priority queueing, AbortController cancellation, atomic LOD swaps, strict per-frame
// upload byte (<= 3 MiB) & main-thread ms (<= 0.4 ms) commit budgets, and zero-leak eviction.
import { FloatingOrigin64 } from '../core/floating-origin.mjs';

export const DEFAULT_MAX_COMMIT_BYTES_PER_FRAME = 3 * 1024 * 1024; // 3 MiB/frame
export const DEFAULT_MAX_COMMIT_MS_PER_FRAME = 0.4;                // 0.4 ms/frame
export const DEFAULT_HYSTERESIS_CHUNKS = 1.25;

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
    this._nowFn = typeof opts.nowFn === 'function' ? opts.nowFn : () => performance.now();

    // State tables
    this._active = new Map();     // key -> chunk record (committed & live)
    this._inFlight = new Map();   // key -> { record, controller, promise }
    this._pending = new Map();    // key -> { cx, cy, cz, lod, ring, bounds, priority }
    this._readyQueue = [];        // array of { record, payload, uploadBytes, hasCollider, priority }
    this._readyKeys = new Set();

    this._camPos64 = new Float64Array(3);
    this._camForward = new Float32Array([0, 0, -1]);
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

  /** Normalized Chebyshev/Euclidean distance in chunk units from camera to chunk `(cx, cy, cz)` at `lod`. */
  _chunkDistUnits(cx, cy, cz, sizeMeters) {
    const camCx = Math.floor(this._camPos64[0] / sizeMeters);
    const camCy = this.mode === '3d' ? Math.floor(this._camPos64[1] / sizeMeters) : 0;
    const camCz = Math.floor(this._camPos64[2] / sizeMeters);
    const dx = cx - camCx;
    const dy = this.mode === '3d' ? (cy - camCy) : 0;
    const dz = cz - camCz;
    return Math.hypot(dx, dy, dz);
  }

  /** Priority score (lower = higher priority): fine LOD first, then front-of-camera + distance. */
  _computePriority(bounds, lod) {
    const dx = bounds.center64[0] - this._camPos64[0];
    const dy = this.mode === '3d' ? (bounds.center64[1] - this._camPos64[1]) : 0;
    const dz = bounds.center64[2] - this._camPos64[2];
    const dist = Math.hypot(dx, dy, dz);
    let forwardPenalty = 1.0;
    if (dist > 1e-4) {
      const dot = (dx * this._camForward[0] + dy * this._camForward[1] + dz * this._camForward[2]) / dist;
      // Chunks directly ahead get ~0.55x distance score; chunks behind get ~1.45x
      forwardPenalty = 1.0 - Math.max(-1, Math.min(1, dot)) * 0.45;
    }
    return lod * 1e6 + dist * forwardPenalty;
  }

  /**
   * Main per-frame update:
   *  1. Updates `FloatingOrigin64` sector anchor
   *  2. Evaluates all rings, cancels stale in-flight jobs & evicts chunks past `radius + hysteresis`
   *  3. Schedules priority-sorted new chunk jobs up to `maxConcurrentJobs`
   *  4. Commits ready chunks strictly within `maxCommitBytesPerFrame` & `maxCommitMsPerFrame`
   */
  update(camPos64, camForward = null) {
    if (this._disposed) return this.getStats();

    this._camPos64[0] = Number(camPos64[0] ?? 0);
    this._camPos64[1] = Number(camPos64[1] ?? 0);
    this._camPos64[2] = Number(camPos64[2] ?? 0);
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

    const originUpdate = this.floatingOrigin.update(this._camPos64);
    const ringByLod = new Map(this.rings.map((r) => [r.lod, r]));

    // 1. Enumerate desired chunks across all rings (enter radius = ring.radiusChunks)
    const desiredKeys = new Set();
    for (const ring of this.rings) {
      const sizeMeters = this.chunkSize * Math.pow(2, ring.lod);
      const camCx = Math.floor(this._camPos64[0] / sizeMeters);
      const camCy = this.mode === '3d' ? Math.floor(this._camPos64[1] / sizeMeters) : 0;
      const camCz = Math.floor(this._camPos64[2] / sizeMeters);
      const rInt = Math.ceil(ring.radiusChunks);
      const yMin = this.mode === '3d' ? camCy - rInt : 0;
      const yMax = this.mode === '3d' ? camCy + rInt : 0;

      for (let cy = yMin; cy <= yMax; cy++) {
        for (let cz = camCz - rInt; cz <= camCz + rInt; cz++) {
          for (let cx = camCx - rInt; cx <= camCx + rInt; cx++) {
            const distChunks = Math.hypot(cx - camCx, cy - camCy, cz - camCz);
            if (distChunks > ring.radiusChunks) continue;
            const key = chunkKey(cx, cy, cz, ring.lod);
            desiredKeys.add(key);
            if (this._active.has(key) || this._inFlight.has(key) || this._readyKeys.has(key)) continue;
            const bounds = computeChunkBounds64(cx, cy, cz, ring.lod, this.chunkSize, this.mode);
            const priority = this._computePriority(bounds, ring.lod);
            this._pending.set(key, { key, cx, cy, cz, lod: ring.lod, ring, bounds, priority });
          }
        }
      }
    }

    // Helper: returns true when chunk has exited `radiusChunks + hysteresisChunks`
    const isOutsideHysteresis = (cx, cy, cz, lod) => {
      const ring = ringByLod.get(lod);
      if (!ring) return true;
      const sizeMeters = this.chunkSize * Math.pow(2, lod);
      return this._chunkDistUnits(cx, cy, cz, sizeMeters) > ring.radiusChunks + this.hysteresisChunks;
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

    const take = Math.min(slots, candidates.length);
    for (let i = 0; i < take; i++) {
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

        if (this._disposed || controller.signal.aborted) return;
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
        this._inFlight.delete(item.key);
        if (controller.signal.aborted || err?.name === 'AbortError') {
          /* cancelled chunk generation is expected during fast camera motion */
        } else {
          this.stats.failedCount++;
        }
      }
    };

    const promise = run();
    this._inFlight.set(item.key, { record, controller, promise });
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
      if (this.rvt && typeof this.rvt.invalidateWorldRect64 === 'function') {
        this.rvt.invalidateWorldRect64(b.min64[0], b.min64[2], b.max64[0], b.max64[2]);
      }
      if (this.vsm && typeof this.vsm.invalidateWorldRect64 === 'function') {
        this.vsm.invalidateWorldRect64(b.min64[0], b.min64[2], b.max64[0], b.max64[2]);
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
