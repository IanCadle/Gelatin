// Sector-quantized 64-bit floating-origin math for infinite / planetary Gelatin 4 worlds.
// Fixes all Float32 precision traps at 10,000 km+ (1 ULP = 1 m in f32) while eliminating
// per-frame RTE buffer thrashing and TAA/froxel reprojection discontinuities.

export const DEFAULT_RTE_SECTOR_METERS = 256;
export const DEFAULT_PHYSICS_SECTOR_METERS = 1024;
export const WORLD_EXT_UNIFORM_BYTES = 512;

const EARTH_RADIUS_KM = 6360.0;
const ATMO_TOP_KM = 6460.0;

function readVec3(v, fallback = 0) {
  if (!v) return [fallback, fallback, fallback];
  return [Number(v[0] ?? fallback), Number(v[1] ?? fallback), Number(v[2] ?? fallback)];
}

/**
 * Extract world translation `[tx, ty, tz]` from a 16-element column-major matrix
 * strictly in Float64 BEFORE any Float32Array narrowing.
 */
export function extractMatrixPos64(mat16, out = new Float64Array(3)) {
  if (!mat16 || mat16.length < 16) {
    out[0] = 0; out[1] = 0; out[2] = 0;
    return out;
  }
  out[0] = Number(mat16[12] ?? 0);
  out[1] = Number(mat16[13] ?? 0);
  out[2] = Number(mat16[14] ?? 0);
  return out;
}

/**
 * Pure Float64 column-major translation matrix `T(currOrigin64 - prevOrigin64)`.
 * Used to rebase `prevViewProj` across a 256 m RTE sector jump with 0.000 px discontinuity:
 *   `prevViewProj_rebased = prevViewProj_{t-1} * T(rte_t - rte_{t-1})`
 */
export function computeDeltaRteMat4(prevOrigin64, currOrigin64, out = new Float64Array(16)) {
  const dx = (currOrigin64[0] ?? 0) - (prevOrigin64[0] ?? 0);
  const dy = (currOrigin64[1] ?? 0) - (prevOrigin64[1] ?? 0);
  const dz = (currOrigin64[2] ?? 0) - (prevOrigin64[2] ?? 0);
  out[0] = 1;  out[1] = 0;  out[2] = 0;  out[3] = 0;
  out[4] = 0;  out[5] = 1;  out[6] = 0;  out[7] = 0;
  out[8] = 0;  out[9] = 0;  out[10] = 1; out[11] = 0;
  out[12] = dx; out[13] = dy; out[14] = dz; out[15] = 1;
  return out;
}

/** Multiply two column-major 4x4 matrices in Float64 (aliasing-safe). */
export function mulMat4F64(a, b, out = new Float64Array(16)) {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  for (let col = 0; col < 4; col++) {
    const o = col * 4;
    const b0 = b[o], b1 = b[o + 1], b2 = b[o + 2], b3 = b[o + 3];
    out[o]     = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[o + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[o + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[o + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
  return out;
}

/**
 * Rebase `prevViewProj` (from frame `t-1` in `prevOrigin64` space) into frame `t`'s
 * `currOrigin64` space in Float64 before narrowing to `out`:
 *   `rebased * vec4(P - currOrigin, 1) == prevViewProj * vec4(P - prevOrigin, 1)`
 */
export function reprojectPrevViewProj(prevViewProj, prevOrigin64, currOrigin64, out = new Float32Array(16)) {
  const dx = (currOrigin64[0] ?? 0) - (prevOrigin64[0] ?? 0);
  const dy = (currOrigin64[1] ?? 0) - (prevOrigin64[1] ?? 0);
  const dz = (currOrigin64[2] ?? 0) - (prevOrigin64[2] ?? 0);
  if (dx === 0 && dy === 0 && dz === 0) {
    for (let i = 0; i < 16; i++) out[i] = prevViewProj[i];
    return out;
  }
  const delta = computeDeltaRteMat4(prevOrigin64, currOrigin64, new Float64Array(16));
  const res64 = mulMat4F64(prevViewProj, delta, new Float64Array(16));
  for (let i = 0; i < 16; i++) out[i] = res64[i];
  return out;
}

/** Build a Float64 `lookAt` view matrix directly in sector-relative coordinates. */
export function buildLookAtRelativeF64(eye64, target64, origin64, up = [0, 1, 0], out = new Float64Array(16)) {
  const ex = eye64[0] - origin64[0];
  const ey = eye64[1] - origin64[1];
  const ez = eye64[2] - origin64[2];
  const tx = target64[0] - origin64[0];
  const ty = target64[1] - origin64[1];
  const tz = target64[2] - origin64[2];

  let zx = ex - tx, zy = ey - ty, zz = ez - tz;
  let len = Math.hypot(zx, zy, zz);
  if (len < 1e-12) { zz = 1; len = 1; }
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-12) { xx = 1; xy = 0; xz = 0; } else { xx /= len; xy /= len; xz /= len; }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx;  out[1] = yx;  out[2] = zx;  out[3] = 0;
  out[4] = xy;  out[5] = yy;  out[6] = zy;  out[7] = 0;
  out[8] = xz;  out[9] = yz;  out[10] = zz; out[11] = 0;
  out[12] = -(xx * ex + xy * ey + xz * ez);
  out[13] = -(yx * ex + yy * ey + yz * ez);
  out[14] = -(zx * ex + zy * ey + zz * ez);
  out[15] = 1;
  return out;
}

/**
 * Sector-quantized 64-bit floating-origin coordinator.
 *
 * Snaps `rteOrigin64` to an integer `sectorSize` (default `256 m`) grid so camera-relative
 * Float32 coordinates stay within `[0, 256) m` (~15 um precision even at 10,000 km) while
 * rebasing ONLY on 256 m crossings (zero per-frame instance buffer or shadow thrashing).
 */
export class FloatingOrigin64 {
  constructor({ sectorSize = DEFAULT_RTE_SECTOR_METERS, initialEye64 = null } = {}) {
    if (!Number.isFinite(sectorSize) || sectorSize <= 0) {
      throw new RangeError(`FloatingOrigin64: sectorSize must be positive finite, got ${sectorSize}`);
    }
    this.sectorSize = sectorSize;
    this.rteOrigin64 = new Float64Array(3);
    this.prevRteOrigin64 = new Float64Array(3);
    this.deltaRte64 = new Float64Array(3);
    this.rteSector = new Int32Array(3);
    this.eye64 = new Float64Array(3);
    this.eyeRel32 = new Float32Array(3);
    this.trueAltitudeY64 = 0;
    this.epoch = 0;
    this._initialized = false;
    this._scratchView64 = new Float64Array(16);
    this._scratchVp64 = new Float64Array(16);

    if (initialEye64) this.update(initialEye64, { forceRebase: true });
  }

  /**
   * Update camera Float64 position. Rebases `rteOrigin64` ONLY when crossing a `sectorSize`
   * boundary (or on first call / `forceRebase: true`).
   */
  update(eye64, { forceRebase = false } = {}) {
    const [ex, ey, ez] = readVec3(eye64, 0);
    this.eye64[0] = ex;
    this.eye64[1] = ey;
    this.eye64[2] = ez;
    this.trueAltitudeY64 = ey;

    const s = this.sectorSize;
    const sx = Math.floor(ex / s);
    const sy = Math.floor(ey / s);
    const sz = Math.floor(ez / s);
    const nextOx = sx * s;
    const nextOy = sy * s;
    const nextOz = sz * s;

    this.prevRteOrigin64[0] = this.rteOrigin64[0];
    this.prevRteOrigin64[1] = this.rteOrigin64[1];
    this.prevRteOrigin64[2] = this.rteOrigin64[2];

    const shifted = !this._initialized || forceRebase ||
      nextOx !== this.rteOrigin64[0] ||
      nextOy !== this.rteOrigin64[1] ||
      nextOz !== this.rteOrigin64[2];

    if (shifted) {
      this.rteOrigin64[0] = nextOx;
      this.rteOrigin64[1] = nextOy;
      this.rteOrigin64[2] = nextOz;
      this.rteSector[0] = sx | 0;
      this.rteSector[1] = sy | 0;
      this.rteSector[2] = sz | 0;
      if (this._initialized) {
        this.deltaRte64[0] = nextOx - this.prevRteOrigin64[0];
        this.deltaRte64[1] = nextOy - this.prevRteOrigin64[1];
        this.deltaRte64[2] = nextOz - this.prevRteOrigin64[2];
        this.epoch++;
      } else {
        this.prevRteOrigin64[0] = nextOx;
        this.prevRteOrigin64[1] = nextOy;
        this.prevRteOrigin64[2] = nextOz;
        this.deltaRte64[0] = 0;
        this.deltaRte64[1] = 0;
        this.deltaRte64[2] = 0;
        this._initialized = true;
      }
    } else {
      this.deltaRte64[0] = 0;
      this.deltaRte64[1] = 0;
      this.deltaRte64[2] = 0;
    }

    this.eyeRel32[0] = ex - this.rteOrigin64[0];
    this.eyeRel32[1] = ey - this.rteOrigin64[1];
    this.eyeRel32[2] = ez - this.rteOrigin64[2];

    return {
      shifted,
      epoch: this.epoch,
      deltaRte64: this.deltaRte64,
      rteOrigin64: this.rteOrigin64,
      rteSector: this.rteSector,
      eyeRel32: this.eyeRel32,
      trueAltitudeY64: this.trueAltitudeY64,
    };
  }

  /** Convert a Float64 world position into sector-relative Float32 coordinates. */
  worldToRelative(pos64, out = new Float32Array(3)) {
    out[0] = (pos64[0] ?? 0) - this.rteOrigin64[0];
    out[1] = (pos64[1] ?? 0) - this.rteOrigin64[1];
    out[2] = (pos64[2] ?? 0) - this.rteOrigin64[2];
    return out;
  }

  /** Convert a sector-relative Float32 coordinate back to Float64 world space. */
  relativeToWorld(rel32, out = new Float64Array(3)) {
    out[0] = (rel32[0] ?? 0) + this.rteOrigin64[0];
    out[1] = (rel32[1] ?? 0) + this.rteOrigin64[1];
    out[2] = (rel32[2] ?? 0) + this.rteOrigin64[2];
    return out;
  }

  /**
   * 16-byte chunk-relative offset (`Float32(chunkOrigin64 - rteOrigin64)`) for chunk-anchored
   * scatter/meshlet layers — zero buffer re-uploads required on 256 m sector shifts.
   */
  chunkOriginToRelative(chunkOrigin64, out = new Float32Array(4)) {
    out[0] = (chunkOrigin64[0] ?? 0) - this.rteOrigin64[0];
    out[1] = (chunkOrigin64[1] ?? 0) - this.rteOrigin64[1];
    out[2] = (chunkOrigin64[2] ?? 0) - this.rteOrigin64[2];
    out[3] = 0;
    return out;
  }

  /**
   * Particle shift delta (`Float32(prevRte64 - currRte64)`): added once to alive GPU compute
   * particle positions when `shifted === true` so particles remain smooth at 10,000 km.
   */
  packParticleShiftDelta(out = new Float32Array(4)) {
    out[0] = -this.deltaRte64[0];
    out[1] = -this.deltaRte64[1];
    out[2] = -this.deltaRte64[2];
    out[3] = 0;
    return out;
  }

  /**
   * Build `proj * lookAt(eyeRel, targetRel, up)` in Float64 before narrowing to `out`.
   * Also returns the Float64 `viewProj64` so next frame can rebase it losslessly via `reprojectPrevViewProj`.
   */
  buildViewProjRTE(target64, up, proj64, out = new Float32Array(16)) {
    buildLookAtRelativeF64(this.eye64, target64, this.rteOrigin64, up, this._scratchView64);
    mulMat4F64(proj64, this._scratchView64, this._scratchVp64);
    for (let i = 0; i < 16; i++) out[i] = this._scratchVp64[i];
    return { viewProj32: out, viewProj64: new Float64Array(this._scratchVp64) };
  }

  /** Rebase previous frame's Float64 `prevViewProj64` across any sector shift cleanly into `out`. */
  rebasePrevViewProj(prevViewProj64, out = new Float32Array(16)) {
    return reprojectPrevViewProj(prevViewProj64, this.prevRteOrigin64, this.rteOrigin64, out);
  }

  /**
   * Modular world-space procedural noise phase `(rteSector mod periodSectors) * sectorSize`,
   * keeping `fbm`/`voronoi`/`noise3d` continuous across sector shifts with zero precision loss.
   */
  modularNoiseOffset(periodSectors = 256, out = new Float32Array(3)) {
    const p = Math.max(1, Math.floor(periodSectors));
    const mod = (n) => ((n % p) + p) % p;
    out[0] = mod(this.rteSector[0]) * this.sectorSize;
    out[1] = mod(this.rteSector[1]) * this.sectorSize;
    out[2] = mod(this.rteSector[2]) * this.sectorSize;
    return out;
  }

  /**
   * Compute spherical planet frame for orbital Hillaire 2020 multi-scattering atmosphere
   * (`0 m` sea level -> `8 km` mountains -> `500 km` LEO space) without altitude clamping.
   */
  computePlanetFrame({
    planetRadiusKm = EARTH_RADIUS_KM,
    atmoTopKm = ATMO_TOP_KM,
    planetCenter64 = null,
  } = {}) {
    let rx, ry, rz;
    if (planetCenter64) {
      rx = this.eye64[0] - planetCenter64[0];
      ry = this.eye64[1] - planetCenter64[1];
      rz = this.eye64[2] - planetCenter64[2];
    } else {
      // Flat infinite world: tangent planet sphere centered directly beneath camera at y = -R_G
      rx = 0;
      ry = this.trueAltitudeY64 + planetRadiusKm * 1000.0;
      rz = 0;
    }
    const rMeters = Math.hypot(rx, ry, rz);
    const invR = rMeters > 1e-6 ? 1 / rMeters : 0;
    const r0Km = Math.max(planetRadiusKm + 0.001, rMeters * 1e-3);
    const altitudeKm = Math.max(0, r0Km - planetRadiusKm);
    const ratio = Math.min(1, planetRadiusKm / r0Km);
    const horizonCos = -Math.sqrt(Math.max(0, 1 - ratio * ratio));
    const inVacuum = r0Km > atmoTopKm;
    const aerialMaxRangeKm = Math.max(32, Math.min(1200, 32 + 2.2 * altitudeKm));
    return {
      r0Km,
      altitudeKm,
      planetRadiusKm,
      atmoTopKm,
      horizonCos,
      inVacuum,
      aerialMaxRangeKm,
      planetUp: new Float32Array([rx * invR, ry * invR, rz * invR]),
    };
  }
}

export function createFloatingOrigin(options = {}) {
  return new FloatingOrigin64(options);
}

/**
 * 1,024 m quantized physics sector coordinator for Rapier3D WASM and SpatialWorld.
 * Keeps active collision AABBs and GJK contacts well within sub-millimeter Float32 accuracy
 * even when the player explores 10,000 km from world origin.
 */
export class PhysicsSector64 {
  constructor({ sectorSize = DEFAULT_PHYSICS_SECTOR_METERS, hysteresisRatio = 0.75, initialFocus64 = null } = {}) {
    this.sectorSize = sectorSize;
    this.recenterThreshold = sectorSize * hysteresisRatio;
    this.origin64 = new Float64Array(3);
    this.prevOrigin64 = new Float64Array(3);
    this.delta64 = new Float64Array(3);
    this.rebaseCount = 0;
    this._initialized = false;
    if (initialFocus64) this.updateFocus(initialFocus64);
  }

  /**
   * Update active physics focus; rebases only when focus drifts past `recenterThreshold`
   * (default 768 m from sector center), calling optional `onRebase(shiftDelta32, origin64)`.
   */
  updateFocus(focus64, onRebase = null) {
    const [fx, fy, fz] = readVec3(focus64, 0);
    if (!this._initialized) {
      const s = this.sectorSize;
      this.origin64[0] = Math.round(fx / s) * s;
      this.origin64[1] = Math.round(fy / s) * s;
      this.origin64[2] = Math.round(fz / s) * s;
      this.prevOrigin64.set(this.origin64);
      this._initialized = true;
      return { rebased: true, shiftDelta32: new Float32Array(3), origin64: this.origin64 };
    }

    const dx = Math.abs(fx - this.origin64[0]);
    const dy = Math.abs(fy - this.origin64[1]);
    const dz = Math.abs(fz - this.origin64[2]);
    if (Math.max(dx, dy, dz) <= this.recenterThreshold) {
      this.delta64[0] = 0; this.delta64[1] = 0; this.delta64[2] = 0;
      return { rebased: false, shiftDelta32: new Float32Array(3), origin64: this.origin64 };
    }

    const s = this.sectorSize;
    this.prevOrigin64.set(this.origin64);
    this.origin64[0] = Math.round(fx / s) * s;
    this.origin64[1] = Math.round(fy / s) * s;
    this.origin64[2] = Math.round(fz / s) * s;
    this.delta64[0] = this.origin64[0] - this.prevOrigin64[0];
    this.delta64[1] = this.origin64[1] - this.prevOrigin64[1];
    this.delta64[2] = this.origin64[2] - this.prevOrigin64[2];
    this.rebaseCount++;

    // Existing physics bodies shift by (prevOrigin - newOrigin) = -delta64
    const shiftDelta32 = new Float32Array([-this.delta64[0], -this.delta64[1], -this.delta64[2]]);
    if (typeof onRebase === 'function') onRebase(shiftDelta32, this.origin64);
    return { rebased: true, shiftDelta32, origin64: this.origin64 };
  }

  worldToPhysics(pos64, out = new Float32Array(3)) {
    out[0] = (pos64[0] ?? 0) - this.origin64[0];
    out[1] = (pos64[1] ?? 0) - this.origin64[1];
    out[2] = (pos64[2] ?? 0) - this.origin64[2];
    return out;
  }

  physicsToWorld(phys32, out = new Float64Array(3)) {
    out[0] = (phys32[0] ?? 0) + this.origin64[0];
    out[1] = (phys32[1] ?? 0) + this.origin64[1];
    out[2] = (phys32[2] ?? 0) + this.origin64[2];
    return out;
  }

  rayToPhysics(origin64, dir, outOrigin = new Float32Array(3)) {
    return { origin: this.worldToPhysics(origin64, outOrigin), dir };
  }
}

export function createPhysicsSector(options = {}) {
  return new PhysicsSector64(options);
}

/**
 * Listener-centered 64-bit Web Audio spatializer transform.
 * Pins browser `AudioListener` permanently at `(0, 0, 0)` (preventing 32-bit `AudioParam`
 * HRTF stepping and Doppler crackle at 10,000 km) and feeds `Float32(emitter64 - listener64)`
 * to every `PannerNode`.
 */
export class SpatialAudioOrigin64 {
  constructor() {
    this.listenerPos64 = new Float64Array(3);
    this.forward = new Float32Array([0, 0, -1]);
    this.up = new Float32Array([0, 1, 0]);
  }

  setListener(pos64, forward = null, up = null) {
    const [lx, ly, lz] = readVec3(pos64, 0);
    this.listenerPos64[0] = lx;
    this.listenerPos64[1] = ly;
    this.listenerPos64[2] = lz;
    if (forward) {
      this.forward[0] = forward[0]; this.forward[1] = forward[1]; this.forward[2] = forward[2];
    }
    if (up) {
      this.up[0] = up[0]; this.up[1] = up[1]; this.up[2] = up[2];
    }
  }

  /** Apply pinned `(0, 0, 0)` position + world orientation to a Web Audio `AudioListener`. */
  applyToAudioListener(listener, audioTime = 0) {
    if (!listener) return;
    if (listener.positionX) {
      listener.positionX.setValueAtTime(0, audioTime);
      listener.positionY.setValueAtTime(0, audioTime);
      listener.positionZ.setValueAtTime(0, audioTime);
      listener.forwardX.setValueAtTime(this.forward[0], audioTime);
      listener.forwardY.setValueAtTime(this.forward[1], audioTime);
      listener.forwardZ.setValueAtTime(this.forward[2], audioTime);
      listener.upX.setValueAtTime(this.up[0], audioTime);
      listener.upY.setValueAtTime(this.up[1], audioTime);
      listener.upZ.setValueAtTime(this.up[2], audioTime);
    } else if (typeof listener.setPosition === 'function') {
      listener.setPosition(0, 0, 0);
      listener.setOrientation(
        this.forward[0], this.forward[1], this.forward[2],
        this.up[0], this.up[1], this.up[2],
      );
    }
  }

  /** Compute listener-relative emitter coordinates in Float64 before narrowing to Float32. */
  emitterRelative(emitterPos64, out = new Float32Array(3)) {
    out[0] = (emitterPos64[0] ?? 0) - this.listenerPos64[0];
    out[1] = (emitterPos64[1] ?? 0) - this.listenerPos64[1];
    out[2] = (emitterPos64[2] ?? 0) - this.listenerPos64[2];
    return out;
  }
}

export function createSpatialAudioOrigin() {
  return new SpatialAudioOrigin64();
}
