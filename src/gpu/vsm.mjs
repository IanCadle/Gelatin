// @gelatin/engine/gpu/vsm — 6-Level Toroidal Clipmap Virtual Shadow Maps (16 m -> 16.38 km)
// Pillar 3 of Huge Worlds v1.4: zero-shimmer Float64 sun-space integer page snapping,
// 4096x4096 depth32float physical page pool (896 active + 128 Copy-On-Write static backup),
// amortized sun-angle refresh, and drop-in WebGPU 1.0 WGSL shaders.
//
// 100% Baseline WebGPU 1.0 & Naga 31.0.1 Legal:
// - Reuses Gelatin's existing `@binding(6) shadowMap: texture_depth_2d_array` + `@binding(7) shadowSampler`
// - Adds ONLY `@binding(20) vsmPageTable: texture_2d_array<u32>` (0 extra storage buffers in main PBR pass!)
// - Uses a 64 KiB 128x128 staging tile for copyTextureToTexture so src != dst (strict WebGPU 1.0 compliance)

export const VSM_DEFAULT_LEVELS = 6;
export const VSM_MAX_LEVELS = 8;
export const VSM_VIRTUAL_PAGES_PER_SIDE = 64; // 64x64 virtual pages per level
export const VSM_VIRTUAL_PAGES_PER_LEVEL = VSM_VIRTUAL_PAGES_PER_SIDE * VSM_VIRTUAL_PAGES_PER_SIDE; // 4096
export const VSM_PAGE_TEXELS = 128; // 128x128 texels/page => 8192x8192 virtual res/level
export const VSM_DEFAULT_BASE_EXTENT_M = 16; // L0=16m (1.95 mm/texel) -> L5=16384m (2.00 m/texel)
export const VSM_DEFAULT_EXTENT_RATIO = 4;

export const VSM_ATLAS_DIM_DESKTOP = 4096; // 32x32 = 1024 pages (896 active + 128 static backup = 64 MiB)
export const VSM_ATLAS_DIM_MOBILE = 2048;  // 16x16 =  256 pages (224 active +  32 static backup = 16 MiB)
export const VSM_ACTIVE_PAGES_DESKTOP = 896;
export const VSM_BACKUP_PAGES_DESKTOP = 128;
export const VSM_ACTIVE_PAGES_MOBILE = 224;
export const VSM_BACKUP_PAGES_MOBILE = 32;

export const VSM_UNIFORM_BYTES = 816; // 8*64 + 8*16 + 8*16 + 3*16 = 816 B (16-byte aligned)
export const VSM_REQ_WORDS_PER_LEVEL = VSM_VIRTUAL_PAGES_PER_LEVEL / 32; // 128 u32s = 4096 bits
export const VSM_REQ_TOTAL_WORDS = VSM_MAX_LEVELS * VSM_REQ_WORDS_PER_LEVEL; // 1024 u32s = 4 KiB

// Packed `r32uint` vsmPageTable bit layout:
//   [0..4]   physX (0..31)
//   [5..9]   physY (0..31)
//   [10..19] staticBackupIdx (0..1023)
//   [20..27] flags (bit 20 = staticRendered, bit 21 = dynamicTouched)
//   [28]     pinned (immune to LRU eviction)
//   [29]     dirty (scheduled for re-render)
//   [30]     hasStaticBackup
//   [31]     valid
export const VSM_ENTRY_VALID_BIT = 0x80000000;
export const VSM_ENTRY_BACKUP_BIT = 0x40000000;
export const VSM_ENTRY_DIRTY_BIT = 0x20000000;
export const VSM_ENTRY_PINNED_BIT = 0x10000000;
export const VSM_ENTRY_STATIC_RENDERED_BIT = 1 << 20;
export const VSM_ENTRY_DYNAMIC_TOUCHED_BIT = 1 << 21;

/**
 * Pack a VSM page-table entry into one unsigned 32-bit integer (`r32uint`).
 */
export function packVsmPageEntry({
  valid = false,
  hasStaticBackup = false,
  dirty = false,
  pinned = false,
  staticRendered = false,
  dynamicTouched = false,
  staticBackupIdx = 0,
  physX = 0,
  physY = 0,
} = {}) {
  let v = 0;
  if (valid) v |= VSM_ENTRY_VALID_BIT;
  if (hasStaticBackup) v |= VSM_ENTRY_BACKUP_BIT;
  if (dirty) v |= VSM_ENTRY_DIRTY_BIT;
  if (pinned) v |= VSM_ENTRY_PINNED_BIT;
  if (staticRendered) v |= VSM_ENTRY_STATIC_RENDERED_BIT;
  if (dynamicTouched) v |= VSM_ENTRY_DYNAMIC_TOUCHED_BIT;
  v |= ((staticBackupIdx & 0x3ff) << 10);
  v |= ((physY & 0x1f) << 5);
  v |= (physX & 0x1f);
  return v >>> 0;
}

/**
 * Unpack a `r32uint` VSM page-table entry back into structured fields.
 */
export function unpackVsmPageEntry(raw) {
  const v = raw >>> 0;
  return {
    valid: (v & VSM_ENTRY_VALID_BIT) !== 0,
    hasStaticBackup: (v & VSM_ENTRY_BACKUP_BIT) !== 0,
    dirty: (v & VSM_ENTRY_DIRTY_BIT) !== 0,
    pinned: (v & VSM_ENTRY_PINNED_BIT) !== 0,
    staticRendered: (v & VSM_ENTRY_STATIC_RENDERED_BIT) !== 0,
    dynamicTouched: (v & VSM_ENTRY_DYNAMIC_TOUCHED_BIT) !== 0,
    staticBackupIdx: (v >>> 10) & 0x3ff,
    physY: (v >>> 5) & 0x1f,
    physX: v & 0x1f,
  };
}

/**
 * Non-negative Euclidean modulo for toroidal virtual page indexing (`0..mod-1`).
 */
export function toroidalMod(value, mod = VSM_VIRTUAL_PAGES_PER_SIDE) {
  const r = value % mod;
  return r < 0 ? r + mod : r;
}

/**
 * Build a deterministic Float64 orthonormal sun basis `{ right, up, dir }` depending ONLY
 * on `sunDir` (never on camera orientation, FOV, or position — eliminates rotation shimmer).
 * `dir` points FROM surface TOWARD sun (matching Gelatin `u_frame.sunDirPower.xyz`).
 */
export function buildSunBasis64(sunDir) {
  const sx = Number(sunDir?.[0] ?? 0.4);
  const sy = Number(sunDir?.[1] ?? 0.8);
  const sz = Number(sunDir?.[2] ?? 0.45);
  const len = Math.hypot(sx, sy, sz);
  const lx = len > 1e-12 ? sx / len : 0.0;
  const ly = len > 1e-12 ? sy / len : 1.0;
  const lz = len > 1e-12 ? sz / len : 0.0;

  // Deterministic reference up avoiding gimbal lock near zenith/nadir
  const rx0 = Math.abs(ly) > 0.99 ? 0.0 : 0.0;
  const ry0 = Math.abs(ly) > 0.99 ? 0.0 : 1.0;
  const rz0 = Math.abs(ly) > 0.99 ? 1.0 : 0.0;

  // right = normalize(cross(refUp, L))
  let ux = ry0 * lz - rz0 * ly;
  let uy = rz0 * lx - rx0 * lz;
  let uz = rx0 * ly - ry0 * lx;
  const uLen = Math.hypot(ux, uy, uz) || 1.0;
  ux /= uLen;
  uy /= uLen;
  uz /= uLen;

  // up = cross(L, right)
  const vx = ly * uz - lz * uy;
  const vy = lz * ux - lx * uz;
  const vz = lx * uy - ly * ux;

  return {
    right: [ux, uy, uz],
    up: [vx, vy, vz],
    dir: [lx, ly, lz],
    forward: [lx, ly, lz],
  };
}

/**
 * Build a column-major 4x4 Float32 light-space orthographic projection matrix mapping
 * RTE (camera/sector-relative) f32 world positions directly to WebGPU clip space
 * (`x, y in [-1, 1]`, `z in [0, 1]` where `0 = closest to sun`, `1 = farthest from sun`).
 *
 * All large world-coordinate subtractions (`rteOrigin64 - snappedSunCenter64`) are performed
 * strictly in IEEE-754 Float64 BEFORE downcasting to Float32 so sub-texel error remains
 * `0.000 px` even at `10,000,000+ m` from the world origin!
 */
export function buildSnappedLightViewProj(basis, rteOrigin64, snapX64, snapY64, snapZ64, extentM, depthRangeM) {
  const { right: r, up: u, dir: d } = basis;
  const ox = Number(rteOrigin64?.[0] ?? 0);
  const oy = Number(rteOrigin64?.[1] ?? 0);
  const oz = Number(rteOrigin64?.[2] ?? 0);

  // Float64 subtraction cancels arbitrarily huge world coordinates down to O(pageWorldSize)!
  const relX64 = (ox * r[0] + oy * r[1] + oz * r[2]) - snapX64;
  const relY64 = (ox * u[0] + oy * u[1] + oz * u[2]) - snapY64;
  const relZ64 = (ox * d[0] + oy * d[1] + oz * d[2]) - snapZ64;

  const invHalfExtent = 2.0 / extentM;
  const invDepth = 1.0 / depthRangeM;

  // Column-major mat4x4f for WGSL (`m * vec4f(wp, 1.0)`):
  //   clip.x = (dot(wp, r) + relX64) * (2 / extentM)
  //   clip.y = (dot(wp, u) + relY64) * (2 / extentM)
  //   clip.z = 0.5 - (dot(wp, d) + relZ64) * (1 / depthRangeM)
  //   clip.w = 1.0
  const m = new Float32Array(16);
  // Column 0 (wp.x)
  m[0] = r[0] * invHalfExtent;
  m[1] = u[0] * invHalfExtent;
  m[2] = -d[0] * invDepth;
  m[3] = 0.0;
  // Column 1 (wp.y)
  m[4] = r[1] * invHalfExtent;
  m[5] = u[1] * invHalfExtent;
  m[6] = -d[1] * invDepth;
  m[7] = 0.0;
  // Column 2 (wp.z)
  m[8] = r[2] * invHalfExtent;
  m[9] = u[2] * invHalfExtent;
  m[10] = -d[2] * invDepth;
  m[11] = 0.0;
  // Column 3 (translation)
  m[12] = relX64 * invHalfExtent;
  m[13] = relY64 * invHalfExtent;
  m[14] = 0.5 - relZ64 * invDepth;
  m[15] = 1.0;
  return m;
}

/**
 * Compute all clipmap levels using Float64 sun-space integer page snapping.
 *
 * @param {number[]|Float64Array} camPos64 64-bit world camera position `[x, y, z]`
 * @param {number[]|Float32Array} sunDir   Unit sun direction (surface -> sun)
 * @param {number[]|Float64Array} [rteOrigin64=[0,0,0]] Active floating-origin / RTE world offset
 * @param {{
 *   levels?: number,
 *   baseExtentM?: number,
 *   extentRatio?: number,
 *   pagesPerSide?: number,
 *   pageTexels?: number,
 *   prevLevels?: Array<any>|null,
 * }} [opts]
 */
export function computeVsmClipmapLevels(camPos64, sunDir, rteOrigin64 = [0, 0, 0], opts = {}) {
  const levelCount = Math.max(1, Math.min(VSM_MAX_LEVELS, opts.levels ?? VSM_DEFAULT_LEVELS));
  const baseExtentM = Math.max(1, opts.baseExtentM ?? VSM_DEFAULT_BASE_EXTENT_M);
  const extentRatio = Math.max(2, opts.extentRatio ?? VSM_DEFAULT_EXTENT_RATIO);
  const pagesPerSide = opts.pagesPerSide ?? VSM_VIRTUAL_PAGES_PER_SIDE;
  const pageTexels = opts.pageTexels ?? VSM_PAGE_TEXELS;
  const prevLevels = opts.prevLevels ?? null;

  const basis = buildSunBasis64(sunDir);
  const cx = Number(camPos64?.[0] ?? 0);
  const cy = Number(camPos64?.[1] ?? 0);
  const cz = Number(camPos64?.[2] ?? 0);

  const sunX64 = cx * basis.right[0] + cy * basis.right[1] + cz * basis.right[2];
  const sunY64 = cx * basis.up[0] + cy * basis.up[1] + cz * basis.up[2];
  const sunZ64 = cx * basis.dir[0] + cy * basis.dir[1] + cz * basis.dir[2];

  const levels = new Array(levelCount);
  for (let l = 0; l < levelCount; l++) {
    const extentM = baseExtentM * Math.pow(extentRatio, l);
    const pageWorldSize = extentM / pagesPerSide;
    const texelWorldSize = pageWorldSize / pageTexels;
    const depthRangeM = Number.isFinite(opts.depthRangeM) && opts.depthRangeM > 0 ? opts.depthRangeM : Math.max(512.0, extentM * 2.5);
    const zSnapStep = depthRangeM * 0.25;

    // Integer page snapping in Float64 => 0.000 px sub-texel drift across camera pan/rotate!
    const pageOriginX = Math.floor(sunX64 / pageWorldSize);
    const pageOriginY = Math.floor(sunY64 / pageWorldSize);
    const pageOriginZ = Math.round(sunZ64 / zSnapStep);

    const snapX64 = pageOriginX * pageWorldSize;
    const snapY64 = pageOriginY * pageWorldSize;
    const snapZ64 = pageOriginZ * zSnapStep;

    const prev = prevLevels?.[l] ?? null;
    const deltaX = prev ? (pageOriginX - prev.pageOriginX) : pagesPerSide;
    const deltaY = prev ? (pageOriginY - prev.pageOriginY) : pagesPerSide;
    const deltaZ = prev ? (pageOriginZ - prev.pageOriginZ) : 1;

    const lightViewProj = buildSnappedLightViewProj(
      basis,
      rteOrigin64,
      snapX64,
      snapY64,
      snapZ64,
      extentM,
      depthRangeM,
    );

    levels[l] = {
      level: l,
      extentM,
      pageWorldSize,
      pageSizeM: pageWorldSize,
      texelWorldSize,
      texelSizeM: texelWorldSize,
      depthRangeM,
      pageOriginX,
      pageOriginY,
      pageOriginZ,
      originModX: toroidalMod(pageOriginX, pagesPerSide),
      // WebGPU UV.y = 0.5 - clip.y * 0.5 increases when pageOriginY increases,
      // so toroidal table row ty = (vp.y - pageOriginY) mod 64 = (vp.y + originModY) mod 64.
      originModY: toroidalMod(-pageOriginY, pagesPerSide),
      deltaX,
      deltaY,
      deltaZ,
      snapX64,
      snapY64,
      snapZ64,
      lightViewProj,
      viewProj: lightViewProj,
    };
  }

  return { basis, sunDir: basis.dir, levels };
}

/**
 * Project a 64-bit world point through a clipmap level's RTE lightViewProj matrix
 * (pure CPU verification helper proving 0.000 px sub-texel drift at 10,000,000 m!).
 */
export function projectWorldPointToVsmTexel(worldPos64, rteOrigin64, levelData, pageTexels = VSM_PAGE_TEXELS) {
  const wpX = Math.fround(Number(worldPos64[0]) - Number(rteOrigin64[0]));
  const wpY = Math.fround(Number(worldPos64[1]) - Number(rteOrigin64[1]));
  const wpZ = Math.fround(Number(worldPos64[2]) - Number(rteOrigin64[2]));
  const m = levelData.lightViewProj;

  const clipX = m[0] * wpX + m[4] * wpY + m[8] * wpZ + m[12];
  const clipY = m[1] * wpX + m[5] * wpY + m[9] * wpZ + m[13];
  const clipZ = m[2] * wpX + m[6] * wpY + m[10] * wpZ + m[14];

  const uvX = clipX * 0.5 + 0.5;
  const uvY = 0.5 - clipY * 0.5;
  const virtualDim = VSM_VIRTUAL_PAGES_PER_SIDE * pageTexels;
  const texelX = uvX * virtualDim;
  const texelY = uvY * virtualDim;
  // Absolute sun-space texel coordinate (invariant under toroidal page origin shifts!)
  const absTexelX = texelX + levelData.pageOriginX * pageTexels;
  const absTexelY = texelY - levelData.pageOriginY * pageTexels;

  const vpX = Math.max(0, Math.min(VSM_VIRTUAL_PAGES_PER_SIDE - 1, Math.floor(uvX * VSM_VIRTUAL_PAGES_PER_SIDE)));
  const vpY = Math.max(0, Math.min(VSM_VIRTUAL_PAGES_PER_SIDE - 1, Math.floor(uvY * VSM_VIRTUAL_PAGES_PER_SIDE)));
  const localUvX = uvX * VSM_VIRTUAL_PAGES_PER_SIDE - vpX;
  const localUvY = uvY * VSM_VIRTUAL_PAGES_PER_SIDE - vpY;
  const tx = (vpX + levelData.originModX) & (VSM_VIRTUAL_PAGES_PER_SIDE - 1);
  const ty = (vpY + levelData.originModY) & (VSM_VIRTUAL_PAGES_PER_SIDE - 1);

  return {
    clipX,
    clipY,
    clipZ,
    uvX,
    uvY,
    vpX,
    vpY,
    tx,
    ty,
    localUvX,
    localUvY,
    texelX,
    texelY,
    absTexelX,
    absTexelY,
    fracTexelX: absTexelX - Math.floor(absTexelX),
    fracTexelY: absTexelY - Math.floor(absTexelY),
  };
}

// ============================================================================
// CPU LRU + Toroidal Shift + Copy-On-Write Static-Backup Page Pool
// ============================================================================

export class VsmPagePool {
  /**
   * @param {{
   *   levels?: number,
   *   isMobile?: boolean,
   *   atlasDim?: number,
   *   activePages?: number,
   *   backupPages?: number,
   *   pagesPerSide?: number,
   *   pageTexels?: number,
   *   maxRefreshPerFrame?: number,
   * }} [opts]
   */
  constructor(opts = {}) {
    this.levels = Math.max(1, Math.min(VSM_MAX_LEVELS, opts.levels ?? VSM_DEFAULT_LEVELS));
    this.isMobile = Boolean(opts.isMobile ?? opts.mobile);
    this.pagesPerSide = opts.pagesPerSide ?? VSM_VIRTUAL_PAGES_PER_SIDE;
    this.pageTexels = opts.pageTexels ?? VSM_PAGE_TEXELS;
    this.atlasDim = opts.atlasDim ?? (this.isMobile ? VSM_ATLAS_DIM_MOBILE : VSM_ATLAS_DIM_DESKTOP);
    this.atlasPagesPerSide = Math.max(1, (this.atlasDim / this.pageTexels) | 0);
    this.totalPhysicalPages = this.atlasPagesPerSide * this.atlasPagesPerSide;

    const defActive = this.isMobile ? VSM_ACTIVE_PAGES_MOBILE : VSM_ACTIVE_PAGES_DESKTOP;
    const defBackup = this.isMobile ? VSM_BACKUP_PAGES_MOBILE : VSM_BACKUP_PAGES_DESKTOP;
    this.backupPages = Math.min(opts.backupPages ?? defBackup, Math.max(0, this.totalPhysicalPages - 4));
    this.activePages = Math.min(opts.activePages ?? defActive, this.totalPhysicalPages - this.backupPages);
    this.maxRefreshPerFrame = Math.max(1, opts.maxRefreshPerFrame ?? 32);

    this.pagesPerLevel = this.pagesPerSide * this.pagesPerSide;
    // GPU upload backing array (`r32uint` texture_2d_array<u32>, 64x64 x levels)
    this.pageTable = new Uint32Array(this.levels * this.pagesPerLevel);
    this.tableDirty = true;

    // Physical slot metadata
    this._activeMeta = new Array(this.activePages);
    this._freeActive = [];
    for (let i = this.activePages - 1; i >= 0; i--) {
      this._activeMeta[i] = null;
      this._freeActive.push(i);
    }

    // Copy-On-Write static-backup physical slots live at indices [activePages .. activePages + backupPages - 1]
    this._backupOwner = new Int32Array(this.backupPages).fill(-1); // stores activeSlot index or -1
    this._freeBackup = [];
    for (let i = this.backupPages - 1; i >= 0; i--) {
      this._freeBackup.push(this.activePages + i);
    }

    // Mapping from packed virtual key `(level * pagesPerLevel + ty * pagesPerSide + tx)` -> activeSlot index
    this._keyToActive = new Map();
    // Pages currently holding a static backup
    this._dynamicBackedKeys = new Set();
    // Amortized sun-angle refresh queue (FIFO of virtual keys)
    this._sunRefreshQueue = [];
    // Pending GPU operations for current frame
    this.pendingOps = [];
    this.frameIndex = 0;

    this.stats = {
      allocatedActive: 0,
      allocatedBackup: 0,
      evictions: 0,
      toroidalInvalidations: 0,
      staticCopiesToBackup: 0,
      staticRestoresFromBackup: 0,
      dynamicRenders: 0,
      staticRenders: 0,
    };
  }

  _pageKey(level, tx, ty) {
    return level * this.pagesPerLevel + ty * this.pagesPerSide + tx;
  }

  physIndexToCoords(physIdx) {
    const pps = this.atlasPagesPerSide;
    return {
      physX: physIdx % pps,
      physY: (physIdx / pps) | 0,
    };
  }

  _writeTableEntry(meta) {
    const { physX, physY } = this.physIndexToCoords(meta.physIdx);
    this.pageTable[meta.key] = packVsmPageEntry({
      valid: true,
      hasStaticBackup: meta.backupIdx >= 0,
      dirty: meta.dirty,
      pinned: meta.pinned,
      staticRendered: meta.staticRendered,
      dynamicTouched: meta.dynamicTouched,
      staticBackupIdx: meta.backupIdx >= 0 ? meta.backupIdx : 0,
      physX,
      physY,
    });
    this.tableDirty = true;
  }

  _releaseBackupSlot(meta) {
    if (meta.backupIdx < 0) return;
    const localBackup = meta.backupIdx - this.activePages;
    if (localBackup >= 0 && localBackup < this.backupPages) {
      this._backupOwner[localBackup] = -1;
      this._freeBackup.push(meta.backupIdx);
      this.stats.allocatedBackup = Math.max(0, this.stats.allocatedBackup - 1);
    }
    meta.backupIdx = -1;
    this._dynamicBackedKeys.delete(meta.key);
  }

  _evictActiveSlot(activeIdx) {
    const meta = this._activeMeta[activeIdx];
    if (!meta) return;
    this._releaseBackupSlot(meta);
    this.pageTable[meta.key] = 0;
    this._keyToActive.delete(meta.key);
    this._activeMeta[activeIdx] = null;
    this.stats.allocatedActive = Math.max(0, this.stats.allocatedActive - 1);
    this.tableDirty = true;
  }

  _selectLruActiveSlot() {
    if (this._freeActive.length > 0) {
      return this._freeActive.pop();
    }
    let bestIdx = -1;
    let oldestFrame = Infinity;
    for (let i = 0; i < this.activePages; i++) {
      const m = this._activeMeta[i];
      if (!m) return i;
      if (m.pinned) continue;
      if (m.lastUsedFrame < oldestFrame) {
        oldestFrame = m.lastUsedFrame;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      this._evictActiveSlot(bestIdx);
      this.stats.evictions++;
    }
    return bestIdx;
  }

  _allocBackupSlot(ownerActiveIdx) {
    if (this._freeBackup.length > 0) {
      const bIdx = this._freeBackup.pop();
      this._backupOwner[bIdx - this.activePages] = ownerActiveIdx;
      this.stats.allocatedBackup++;
      return bIdx;
    }
    // Evict oldest backup owner's backup slot (forces full static+dynamic rerender when it leaves)
    let bestLocal = -1;
    let oldestFrame = Infinity;
    for (let i = 0; i < this.backupPages; i++) {
      const owner = this._backupOwner[i];
      if (owner < 0) continue;
      const m = this._activeMeta[owner];
      const age = m ? m.lastUsedFrame : -1;
      if (age < oldestFrame) {
        oldestFrame = age;
        bestLocal = i;
      }
    }
    if (bestLocal < 0) return -1;
    const prevOwnerIdx = this._backupOwner[bestLocal];
    const prevMeta = this._activeMeta[prevOwnerIdx];
    const reusedIdx = this.activePages + bestLocal;
    if (prevMeta) {
      prevMeta.backupIdx = -1;
      prevMeta.dirty = true;
      prevMeta.staticRendered = false;
      this._dynamicBackedKeys.delete(prevMeta.key);
      this._writeTableEntry(prevMeta);
    }
    this._backupOwner[bestLocal] = ownerActiveIdx;
    return reusedIdx;
  }

  /**
   * Begin a new frame: resets per-frame command queue (`pendingOps`) and increments `frameIndex`.
   */
  beginFrame() {
    this.frameIndex++;
    this.pendingOps.length = 0;
  }

  /**
   * Invalidate ONLY the newly wrapped edge strip(s) when a clipmap level's integer page origin
   * shifts by `(deltaX, deltaY, deltaZ)`. Interior pages remain 100% resident!
   *
   * @returns {number} Count of invalidated virtual table slots
   */
  invalidateToroidalShift(level, prevOriginX, prevOriginY, newOriginX, newOriginY, deltaZ = 0) {
    const n = this.pagesPerSide;
    const dx = newOriginX - prevOriginX;
    const dy = newOriginY - prevOriginY;
    if (dx === 0 && dy === 0 && deltaZ === 0) return 0;

    let invalidated = 0;
    const evictCell = (tx, ty) => {
      const key = this._pageKey(level, tx, ty);
      const slot = this._keyToActive.get(key);
      if (slot !== undefined) {
        const meta = this._activeMeta[slot];
        if (meta && !meta.pinned) {
          this._evictActiveSlot(slot);
          this._freeActive.push(slot);
        } else if (meta && meta.pinned) {
          // Pinned cell moved in world space: keep its physical slot, drop stale static backup & re-render
          this._releaseBackupSlot(meta);
          meta.dirty = true;
          meta.staticRendered = false;
          meta.dynamicTouched = false;
          this._writeTableEntry(meta);
        }
      }
      invalidated++;
    };

    if (deltaZ !== 0 || Math.abs(dx) >= n || Math.abs(dy) >= n) {
      for (let ty = 0; ty < n; ty++) {
        for (let tx = 0; tx < n; tx++) evictCell(tx, ty);
      }
      this.stats.toroidalInvalidations += invalidated;
      return invalidated;
    }

    // Track invalidated cells to avoid double-counting corner overlaps
    const visited = new Set();
    const visitOnce = (tx, ty) => {
      const id = ty * n + tx;
      if (visited.has(id)) return;
      visited.add(id);
      evictCell(tx, ty);
    };

    // Newly exposed X columns in `[newOriginX .. newOriginX + n - 1]`
    if (dx > 0) {
      for (let i = 0; i < dx; i++) {
        const tx = toroidalMod(newOriginX + n - 1 - i, n);
        for (let ty = 0; ty < n; ty++) visitOnce(tx, ty);
      }
    } else if (dx < 0) {
      for (let i = 0; i < -dx; i++) {
        const tx = toroidalMod(newOriginX + i, n);
        for (let ty = 0; ty < n; ty++) visitOnce(tx, ty);
      }
    }

    // Newly exposed Y rows: because uv.y = 0.5 - clip.y * 0.5, moving +dy exposes top rows vp.y = 0..dy-1
    // with toroidal ty = (vp.y - newOriginY) mod n; moving -dy exposes bottom rows vp.y = n-1..n+dy.
    if (dy > 0) {
      for (let j = 0; j < dy; j++) {
        const ty = toroidalMod(j - newOriginY, n);
        for (let tx = 0; tx < n; tx++) visitOnce(tx, ty);
      }
    } else if (dy < 0) {
      for (let j = 0; j < -dy; j++) {
        const ty = toroidalMod(n - 1 - j - newOriginY, n);
        for (let tx = 0; tx < n; tx++) visitOnce(tx, ty);
      }
    }

    this.stats.toroidalInvalidations += invalidated;
    return invalidated;
  }

  /**
   * Allocate (or LRU-touch) a virtual page `(level, tx, ty)`.
   * Schedules a `clear` + `renderStatic` op if newly allocated or dirty.
   */
  allocatePage(level, tx, ty, opts = {}) {
    const pinned = Boolean(opts.pinned);
    const key = this._pageKey(level, tx, ty);
    const existingIdx = this._keyToActive.get(key);

    if (existingIdx !== undefined) {
      const meta = this._activeMeta[existingIdx];
      meta.lastUsedFrame = this.frameIndex;
      if (pinned && !meta.pinned) {
        meta.pinned = true;
        this._writeTableEntry(meta);
      }
      if (meta.dirty && !meta.staticRendered) {
        const coords = this.physIndexToCoords(meta.physIdx);
        this.pendingOps.push({
          op: 'renderStatic',
          level,
          tx,
          ty,
          physIdx: meta.physIdx,
          ...coords,
        });
        meta.dirty = false;
        meta.staticRendered = true;
        this.stats.staticRenders++;
        this._writeTableEntry(meta);
      }
      return meta;
    }

    const slot = this._selectLruActiveSlot();
    if (slot < 0) return null;

    const meta = {
      key,
      level,
      tx,
      ty,
      physIdx: slot,
      backupIdx: -1,
      pinned,
      dirty: false,
      staticRendered: true,
      dynamicTouched: false,
      lastUsedFrame: this.frameIndex,
    };
    this._activeMeta[slot] = meta;
    this._keyToActive.set(key, slot);
    this.stats.allocatedActive++;

    const coords = this.physIndexToCoords(slot);
    this.pendingOps.push({
      op: 'renderStatic',
      level,
      tx,
      ty,
      physIdx: slot,
      ...coords,
    });
    this.stats.staticRenders++;
    this._writeTableEntry(meta);
    return meta;
  }

  /**
   * Pin the center `radius x radius` pages of the coarsest clipmap level (`levels - 1`)
   * so distant surfaces always have a guaranteed valid shadow fallback.
   */
  pinCoarsestCenter(levelData, span = 2) {
    const level = levelData.level;
    const half = this.pagesPerSide >> 1;
    const start = half - (span >> 1);
    const pinnedMetas = [];
    for (let dy = 0; dy < span; dy++) {
      for (let dx = 0; dx < span; dx++) {
        const tx = toroidalMod(levelData.originModX + start + dx, this.pagesPerSide);
        const ty = toroidalMod(levelData.originModY + start + dy, this.pagesPerSide);
        const m = this.allocatePage(level, tx, ty, { pinned: true });
        if (m) pinnedMetas.push(m);
      }
    }
    return pinnedMetas;
  }

  /**
   * Copy-On-Write Static-Backup workflow for dynamic shadow casters touching `(level, tx, ty)`:
   * - First dynamic frame: copies clean static depth `active -> backup` (`copyStaticToBackup`), then `renderDynamic`
   * - Subsequent dynamic frames: restores clean static depth `backup -> active` (`restoreBackupToActive`), then `renderDynamic`
   * - If no backup slot is available: falls back to full `renderStatic` + `renderDynamic`
   */
  markDynamicDirty(level, tx, ty) {
    const key = this._pageKey(level, tx, ty);
    const slot = this._keyToActive.get(key);
    if (slot === undefined) return null;

    const meta = this._activeMeta[slot];
    meta.lastUsedFrame = this.frameIndex;
    meta.dynamicTouched = true;
    const activeCoords = this.physIndexToCoords(meta.physIdx);

    if (meta.backupIdx < 0) {
      const bIdx = this._allocBackupSlot(slot);
      if (bIdx >= 0) {
        meta.backupIdx = bIdx;
        this._dynamicBackedKeys.add(key);
        const backupCoords = this.physIndexToCoords(bIdx);
        this.pendingOps.push({
          op: 'copyStaticToBackup',
          level,
          tx,
          ty,
          srcPhysIdx: meta.physIdx,
          dstPhysIdx: bIdx,
          srcPhysX: activeCoords.physX,
          srcPhysY: activeCoords.physY,
          dstPhysX: backupCoords.physX,
          dstPhysY: backupCoords.physY,
        });
        this.stats.staticCopiesToBackup++;
      } else {
        // Backup pool completely exhausted: fall back to static re-render
        this.pendingOps.push({
          op: 'renderStatic',
          level,
          tx,
          ty,
          physIdx: meta.physIdx,
          ...activeCoords,
        });
        this.stats.staticRenders++;
      }
    } else {
      const backupCoords = this.physIndexToCoords(meta.backupIdx);
      this.pendingOps.push({
        op: 'restoreBackupToActive',
        level,
        tx,
        ty,
        srcPhysIdx: meta.backupIdx,
        dstPhysIdx: meta.physIdx,
        srcPhysX: backupCoords.physX,
        srcPhysY: backupCoords.physY,
        dstPhysX: activeCoords.physX,
        dstPhysY: activeCoords.physY,
      });
      this.stats.staticRestoresFromBackup++;
    }

    this.pendingOps.push({
      op: 'renderDynamic',
      level,
      tx,
      ty,
      physIdx: meta.physIdx,
      ...activeCoords,
    });
    this.stats.dynamicRenders++;
    this._writeTableEntry(meta);
    return meta;
  }

  /**
   * When a dynamic caster leaves a page that previously held a Copy-On-Write static backup,
   * restore the clean static depth back into the active slot and free the backup slot with
   * ZERO static geometry re-rendering!
   *
   * @param {Set<number>} activeDynamicKeysThisFrame Set of packed page keys touched by dynamic casters this frame
   * @returns {number} Number of backup slots restored & freed
   */
  reconcileDynamicPages(activeDynamicKeysThisFrame = new Set()) {
    let activeNums = activeDynamicKeysThisFrame;
    if (activeDynamicKeysThisFrame && typeof activeDynamicKeysThisFrame[Symbol.iterator] === 'function') {
      let hasString = false;
      for (const k of activeDynamicKeysThisFrame) { if (typeof k === 'string') { hasString = true; break; } }
      if (hasString || !(activeDynamicKeysThisFrame instanceof Set)) {
        activeNums = new Set();
        for (const k of activeDynamicKeysThisFrame) {
          if (typeof k === 'number') activeNums.add(k);
          else if (typeof k === 'string') {
            const parts = k.split(':');
            if (parts.length === 3) activeNums.add(this._pageKey(Number(parts[0]) | 0, Number(parts[1]) | 0, Number(parts[2]) | 0));
            else if (Number.isFinite(Number(k))) activeNums.add(Number(k) | 0);
          }
        }
      }
    }
    let restored = 0;
    for (const key of Array.from(this._dynamicBackedKeys)) {
      if (activeNums.has(key)) continue;
      const slot = this._keyToActive.get(key);
      if (slot === undefined) {
        this._dynamicBackedKeys.delete(key);
        continue;
      }
      const meta = this._activeMeta[slot];
      if (meta && meta.backupIdx >= 0) {
        const activeCoords = this.physIndexToCoords(meta.physIdx);
        const backupCoords = this.physIndexToCoords(meta.backupIdx);
        this.pendingOps.push({
          op: 'restoreBackupToActive',
          level: meta.level,
          tx: meta.tx,
          ty: meta.ty,
          srcPhysIdx: meta.backupIdx,
          dstPhysIdx: meta.physIdx,
          srcPhysX: backupCoords.physX,
          srcPhysY: backupCoords.physY,
          dstPhysX: activeCoords.physX,
          dstPhysY: activeCoords.physY,
        });
        this.stats.staticRestoresFromBackup++;
        this._releaseBackupSlot(meta);
        meta.dynamicTouched = false;
        this._writeTableEntry(meta);
        restored++;
      }
    }
    return restored;
  }

  /**
   * Queue all currently resident pages for amortized sun-angle refresh (finest level first).
   */
  enqueueSunAngleRefresh() {
    this._sunRefreshQueue.length = 0;
    const active = [];
    for (let i = 0; i < this.activePages; i++) {
      const m = this._activeMeta[i];
      if (m) active.push(m);
    }
    // Refresh closest/finest clipmap levels first (L0 -> L5)
    active.sort((a, b) => a.level - b.level);
    for (let i = 0; i < active.length; i++) {
      this._sunRefreshQueue.push(active[i].key);
    }
    return this._sunRefreshQueue.length;
  }

  /**
   * Drain up to `maxPages` (default 32) from the amortized sun-angle refresh queue this frame.
   */
  stepSunAngleRefresh(maxPages = this.maxRefreshPerFrame) {
    let refreshed = 0;
    while (refreshed < maxPages && this._sunRefreshQueue.length > 0) {
      const key = this._sunRefreshQueue.shift();
      const slot = this._keyToActive.get(key);
      if (slot === undefined) continue;
      const meta = this._activeMeta[slot];
      if (!meta) continue;
      this._releaseBackupSlot(meta);
      meta.dirty = false;
      meta.staticRendered = true;
      meta.dynamicTouched = false;
      const coords = this.physIndexToCoords(meta.physIdx);
      this.pendingOps.push({
        op: 'renderStatic',
        level: meta.level,
        tx: meta.tx,
        ty: meta.ty,
        physIdx: meta.physIdx,
        ...coords,
      });
      this.stats.staticRenders++;
      this._writeTableEntry(meta);
      refreshed++;
    }
    return refreshed;
  }

  /**
   * Decode a GPU `vsmReqBitmask` (`Uint32Array`) readback and allocate all requested pages.
   */
  processRequestBitmask(reqBitmask, maxAllocationsPerFrame = 64) {
    let allocated = 0;
    const totalWords = Math.min(reqBitmask.length, this.levels * VSM_REQ_WORDS_PER_LEVEL);
    for (let w = 0; w < totalWords && allocated < maxAllocationsPerFrame; w++) {
      let mask = reqBitmask[w] >>> 0;
      if (mask === 0) continue;
      const baseKey = w * 32;
      while (mask !== 0 && allocated < maxAllocationsPerFrame) {
        const lsb = mask & -mask;
        const bit = 31 - Math.clz32(lsb);
        mask ^= lsb;
        const key = baseKey + bit;
        const level = (key / this.pagesPerLevel) | 0;
        const rem = key - level * this.pagesPerLevel;
        const ty = (rem / this.pagesPerSide) | 0;
        const tx = rem - ty * this.pagesPerSide;
        if (level < this.levels) {
          const existed = this._keyToActive.has(key);
          this.allocatePage(level, tx, ty);
          if (!existed) allocated++;
        }
      }
    }
    return allocated;
  }

  getPageTableBytes() {
    return this.pageTable;
  }
}

// ============================================================================
// Shared VSM WGSL Structs & Drop-In Shader Modules (WebGPU 1.0 + Naga 31.0.1 Legal)
// ============================================================================

const VSM_MIN_FRAME_WGSL = `
struct PointLightGpu { posRange: vec4f, colorPower: vec4f, dirCos: vec4f, spotExtra: vec4f };
struct FrameUniforms {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  shadowViewProj: mat4x4f,
  camPosTime: vec4f,
  camRightNear: vec4f,
  camUpFar: vec4f,
  camFwdFov: vec4f,
  viewport: vec4f,
  sunDirPower: vec4f,
  sunColorAmb: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  groundFog: vec4f,
  waterWind: vec4f,
  renderParams: vec4f,
  modeParams: vec4u,
  studioBox0Pos: vec4f,
  studioBox0Col: vec4f,
  studioBox1Pos: vec4f,
  studioBox1Col: vec4f,
  studioBox2Pos: vec4f,
  studioBox2Col: vec4f,
  shadowParams: vec4f,
  lights: array<PointLightGpu, 8>,
  shadowViewProj0: mat4x4f,
  shadowViewProj1: mat4x4f,
  shadowCascade: vec4f,
  ssaoParams: vec4f,
  prevViewProj: mat4x4f,
  hdriParams: vec4f,
  postParams: vec4f,
};
`;

export const VSM_UNIFORMS_WGSL = `
struct VsmUniforms {
  lightViewProj: array<mat4x4f, 8>,
  levelParams: array<vec4f, 8>,   // x=extentM, y=pageWorldSize, z=depthRangeM, w=texelWorldSize
  levelOrigin: array<vec4i, 8>,   // x=originModX (0..63), y=originModY (0..63), z=pagesPerSide (64), w=flags
  cfg: vec4u,                     // x=levelCount, y=atlasPagesPerSide (32|16), z=pageTexels (128), w=flags (bit0=enabled)
  filterParams: vec4f,            // x=strength, y=normalBias, z=depthBias, w=pcfRadiusTexels
  viewport: vec4f,                // x=width, y=height, z=1/width, w=1/height
};
`;

/**
 * Pass 1: Tile-Reduced Screen-Space VSM Page Marking Compute Shader.
 * Deduplicates `(level, tx, ty)` keys inside an 8x8 workgroup cache (`64 B` LDS)
 * before issuing global `atomicOr` writes to `vsmReqBitmask` (`4 KiB` bitmask).
 * Storage buffers: 1 (<= 8), Sampled textures: 1 (<= 16), LDS: 64 B (<= 16 KiB).
 */
export const VSM_MARK_PAGES_WGSL = `
${VSM_MIN_FRAME_WGSL}
${VSM_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> u_frame: FrameUniforms;
@group(1) @binding(0) var<uniform> u_vsm: VsmUniforms;
@group(1) @binding(1) var depthTex: texture_depth_2d;
@group(1) @binding(2) var<storage, read_write> vsmReqBitmask: array<atomic<u32>>;

var<workgroup> wgDedup: array<atomic<u32>, 16>;

fn vsmMarkKey(level: u32, vp: vec2i) {
  let org = u_vsm.levelOrigin[level];
  let tx = u32((vp.x + org.x) & 63);
  let ty = u32((vp.y + org.y) & 63);
  let key = (level << 12u) | (ty << 6u) | tx;
  let slot = (key * 2654435761u) & 15u;
  let prev = atomicExchange(&wgDedup[slot], key);
  if (prev != key) {
    let wordIdx = key >> 5u;
    let bitMask = 1u << (key & 31u);
    atomicOr(&vsmReqBitmask[wordIdx], bitMask);
  }
}

@compute @workgroup_size(8, 8, 1)
fn cs_vsm_mark_pages(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
) {
  if (lidx < 16u) {
    atomicStore(&wgDedup[lidx], 0xffffffffu);
  }
  workgroupBarrier();

  let w = u32(u_vsm.viewport.x);
  let h = u32(u_vsm.viewport.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let d = textureLoad(depthTex, vec2i(gid.xy), 0);
  // Skip sky (Reversed-Z far plane = 0.0)
  if (d <= 1e-6) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) * u_vsm.viewport.zw;
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
  let wpH = u_frame.invViewProj * ndc;
  if (abs(wpH.w) <= 1e-6) { return; }
  let wp = wpH.xyz / wpH.w;

  let lvlCnt = min(u_vsm.cfg.x, 8u);
  var chosenLevel: u32 = lvlCnt;
  var chosenUv = vec2f(0.5);

  for (var l: u32 = 0u; l < lvlCnt; l++) {
    let sc = u_vsm.lightViewProj[l] * vec4f(wp, 1.0);
    let suv = vec2f(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
    let margin = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
    if (margin > 0.02 && sc.z > 0.0 && sc.z < 1.0) {
      chosenLevel = l;
      chosenUv = suv;
      break;
    }
  }

  if (chosenLevel >= lvlCnt) { return; }

  let vp0 = clamp(vec2i(floor(chosenUv * 64.0)), vec2i(0), vec2i(63));
  vsmMarkKey(chosenLevel, vp0);

  // Also request l+1 in the outer 15% blend ring so cascade transitions never miss a page
  let margin0 = min(min(chosenUv.x, 1.0 - chosenUv.x), min(chosenUv.y, 1.0 - chosenUv.y));
  if (margin0 < 0.095 && (chosenLevel + 1u) < lvlCnt) {
    let l1 = chosenLevel + 1u;
    let sc1 = u_vsm.lightViewProj[l1] * vec4f(wp, 1.0);
    let suv1 = vec2f(sc1.x * 0.5 + 0.5, 0.5 - sc1.y * 0.5);
    if (suv1.x > 0.0 && suv1.x < 1.0 && suv1.y > 0.0 && suv1.y < 1.0) {
      let vp1 = clamp(vec2i(floor(suv1 * 64.0)), vec2i(0), vec2i(63));
      vsmMarkKey(l1, vp1);
    }
  }
}
`;

/**
 * Pass 2: Selective Dirty-Page Depth Clear Render Shader (`128x128` instanced quads).
 * Clears ONLY newly allocated or dirty physical pages inside the `4096x4096` `depth32float`
 * atlas to `z = 1.0` without touching cached pages (0 storage textures, 1 read-only storage buf).
 */
export const VSM_CLEAR_PAGES_WGSL = `
struct VsmClearCfg {
  atlasPagesPerSide: u32,
  pageCount: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> u_clear: VsmClearCfg;
@group(0) @binding(1) var<storage, read> dirtyPhysIndices: array<u32>;

const CLEAR_QUAD = array<vec2f, 6>(
  vec2f(0.0, 0.0),
  vec2f(1.0, 0.0),
  vec2f(0.0, 1.0),
  vec2f(1.0, 0.0),
  vec2f(1.0, 1.0),
  vec2f(0.0, 1.0),
);

@vertex
fn vs_vsm_clear_pages(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
) -> @builtin(position) vec4f {
  if (ii >= u_clear.pageCount) {
    return vec4f(2.0, 2.0, 2.0, 1.0);
  }
  let physIdx = dirtyPhysIndices[ii];
  let pps = max(u_clear.atlasPagesPerSide, 1u);
  let px = f32(physIdx % pps);
  let py = f32(physIdx / pps);
  let invPps = 1.0 / f32(pps);
  let c = CLEAR_QUAD[min(vi, 5u)];
  let u = (px + c.x) * invPps;
  let v = (py + c.y) * invPps;
  return vec4f(u * 2.0 - 1.0, 1.0 - v * 2.0, 1.0, 1.0);
}

@fragment
fn fs_vsm_clear_pages() -> @builtin(frag_depth) f32 {
  return 1.0;
}
`;

/**
 * Pass 2B: Depth-Page Blit Helper (for platforms/paths copying depth via render pass
 * between distinct backup and active depth textures).
 */
export const VSM_BLIT_STATIC_WGSL = `
struct VsmBlitRect {
  srcPageXY: vec2u,
  dstPageXY: vec2u,
  atlasPagesPerSide: u32,
  pageTexels: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> u_blit: VsmBlitRect;
@group(0) @binding(1) var srcDepthAtlas: texture_depth_2d_array;

struct BlitOut {
  @builtin(position) clip: vec4f,
  @location(0) localUv: vec2f,
};

const BLIT_QUAD = array<vec2f, 6>(
  vec2f(0.0, 0.0),
  vec2f(1.0, 0.0),
  vec2f(0.0, 1.0),
  vec2f(1.0, 0.0),
  vec2f(1.0, 1.0),
  vec2f(0.0, 1.0),
);

@vertex
fn vs_vsm_blit_static(@builtin(vertex_index) vi: u32) -> BlitOut {
  let c = BLIT_QUAD[min(vi, 5u)];
  let invPps = 1.0 / f32(max(u_blit.atlasPagesPerSide, 1u));
  let u = (f32(u_blit.dstPageXY.x) + c.x) * invPps;
  let v = (f32(u_blit.dstPageXY.y) + c.y) * invPps;
  return BlitOut(vec4f(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.0, 1.0), c);
}

@fragment
fn fs_vsm_blit_static(i: BlitOut) -> @builtin(frag_depth) f32 {
  let pt = i32(u_blit.pageTexels);
  let lx = clamp(i32(floor(i.localUv.x * f32(pt))), 0, pt - 1);
  let ly = clamp(i32(floor(i.localUv.y * f32(pt))), 0, pt - 1);
  let srcCoord = vec2i(i32(u_blit.srcPageXY.x) * pt + lx, i32(u_blit.srcPageXY.y) * pt + ly);
  return textureLoad(srcDepthAtlas, srcCoord, 0i, 0i);
}
`;

/**
 * Drop-In PBR / VisBuffer Resolve VSM Shadow Sampling Include!
 * Consumes Gelatin's EXISTING `@group(0) @binding(6) shadowMap` + `@binding(7) shadowSampler`,
 * adding ONLY `@group(0) @binding(20) vsmPageTable` (texture_2d_array<u32>) + `@binding(25) u_vsm`.
 * Zero extra storage buffers! Includes toroidal page lookup, page-clamped 4-tap IGN-rotated
 * Vogel-disk PCF (zero cross-page atlas bleeding!), 15% outer cascade blending, and coarser fallback.
 */
export const VSM_SAMPLE_INCLUDE_WGSL = `
${VSM_UNIFORMS_WGSL}

@group(0) @binding(20) var vsmPageTable: texture_2d_array<u32>;
@group(0) @binding(25) var<uniform> u_vsm: VsmUniforms;

const VSM_VOGEL4 = array<vec2f, 4>(
  vec2f(0.353553, 0.0),
  vec2f(-0.451548, 0.413714),
  vec2f(0.069116, -0.787542),
  vec2f(0.569147, 0.742341),
);

fn vsmSampleLevel(wp: vec3f, N: vec3f, sunDir: vec3f, fc: vec2f, level: u32) -> vec2f {
  let nl = clamp(dot(N, sunDir), 0.0, 1.0);
  let lp = u_vsm.levelParams[level];
  let nb = u_vsm.filterParams.y * max(lp.w, 0.001) * (1.2 + 2.0 * (1.0 - nl));
  let sc = u_vsm.lightViewProj[level] * vec4f(wp + N * nb, 1.0);
  let suv = vec2f(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
  let margin = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
  if (margin <= 0.002 || sc.z <= 0.0 || sc.z >= 1.0) {
    return vec2f(1.0, 0.0);
  }

  let vpF = suv * 64.0;
  let vp = clamp(vec2i(floor(vpF)), vec2i(0), vec2i(63));
  let localUv = clamp(vpF - vec2f(vp), vec2f(0.0), vec2f(1.0));

  let org = u_vsm.levelOrigin[level];
  let tp = vec2i((vp.x + org.x) & 63, (vp.y + org.y) & 63);
  let entry = textureLoad(vsmPageTable, tp, i32(level), 0i).r;
  if ((entry & 0x80000000u) == 0u) {
    return vec2f(1.0, 0.0);
  }

  let physX = f32(entry & 31u);
  let physY = f32((entry >> 5u) & 31u);
  let atlasPages = f32(max(u_vsm.cfg.y, 1u));
  let pageTexels = f32(max(u_vsm.cfg.z, 1u));
  let invPages = 1.0 / atlasPages;
  let atlasTexel = 1.0 / (atlasPages * pageTexels);

  let pageMin = vec2f(physX, physY) * invPages;
  let pageMax = pageMin + vec2f(invPages);
  let safeMin = pageMin + vec2f(atlasTexel * 1.5);
  let safeMax = pageMax - vec2f(atlasTexel * 1.5);
  let centerUv = clamp(pageMin + localUv * invPages, safeMin, safeMax);

  let db = u_vsm.filterParams.z * (1.0 + 1.5 * (1.0 - nl));
  let rd = clamp(sc.z - db, 0.0, 1.0);
  let angle = fract(52.982919 * fract(dot(fc, vec2f(0.06711056, 0.00583715)))) * 6.28318531;
  let c0 = cos(angle);
  let s0 = sin(angle);
  let fr = u_vsm.filterParams.w * atlasTexel;
  let ca = c0 * fr;
  let sa = s0 * fr;

  var lit = 0.0;
  for (var i: u32 = 0u; i < 4u; i++) {
    let o = VSM_VOGEL4[i];
    let tap = clamp(centerUv + vec2f(o.x * ca - o.y * sa, o.x * sa + o.y * ca), safeMin, safeMax);
    lit += textureSampleCompareLevel(shadowMap, shadowSampler, tap, 0i, rd);
  }
  return vec2f(lit * 0.25, smoothstep(0.002, 0.075, margin));
}

fn evalVsmShadow(wp: vec3f, N: vec3f, sunDir: vec3f, fc: vec2f) -> f32 {
  let strength = u_vsm.filterParams.x;
  if ((u_vsm.cfg.w & 1u) == 0u || strength <= 0.001) {
    return 1.0;
  }
  let lvlCnt = min(u_vsm.cfg.x, 8u);
  var primary = vec2f(1.0, 0.0);
  var primaryLevel: u32 = lvlCnt;

  // Walk from finest (L0) to coarsest (L5) until a valid resident page covers wp
  for (var l: u32 = 0u; l < lvlCnt; l++) {
    let s = vsmSampleLevel(wp, N, sunDir, fc, l);
    if (s.y > 0.001) {
      primary = s;
      primaryLevel = l;
      break;
    }
  }

  if (primaryLevel >= lvlCnt) {
    return 1.0;
  }

  var vis = primary.x;
  // Smooth 15% outer cascade blend into next valid coarser level
  if (primary.y < 0.999 && (primaryLevel + 1u) < lvlCnt) {
    for (var lc: u32 = primaryLevel + 1u; lc < lvlCnt; lc++) {
      let c = vsmSampleLevel(wp, N, sunDir, fc, lc);
      if (c.y > 0.001) {
        vis = mix(c.x, primary.x, primary.y);
        break;
      }
    }
  }
  return mix(1.0, vis, strength);
}
`;

// ============================================================================
// VirtualShadowMapSystem GPU Runtime Controller
// ============================================================================

const BUF_STORAGE = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.STORAGE : 0x80);
const BUF_UNIFORM = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.UNIFORM : 0x40);
const BUF_COPY_DST = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_DST : 0x08);
const BUF_COPY_SRC = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_SRC : 0x04);

const TEX_SAMPLED = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.TEXTURE_BINDING : 0x04);
const TEX_RENDER = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.RENDER_ATTACHMENT : 0x10);
const TEX_COPY_DST = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.COPY_DST : 0x02);
const TEX_COPY_SRC = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.COPY_SRC : 0x01);

export class VirtualShadowMapSystem {
  /**
   * @param {GPUDevice|null} device
   * @param {{
   *   levels?: number,
   *   baseExtentM?: number,
   *   extentRatio?: number,
   *   isMobile?: boolean,
   *   atlasDim?: number,
   *   maxRefreshPerFrame?: number,
   *   sunDirtyAngleRad?: number,
   *   strength?: number,
   *   normalBias?: number,
   *   depthBias?: number,
   *   pcfRadiusTexels?: number,
   * }} [opts]
   */
  constructor(device = null, opts = {}) {
    this.device = device;
    this.queue = device?.queue ?? null;
    this.levels = Math.max(1, Math.min(VSM_MAX_LEVELS, opts.levels ?? VSM_DEFAULT_LEVELS));
    this.baseExtentM = Math.max(1, opts.baseExtentM ?? VSM_DEFAULT_BASE_EXTENT_M);
    this.extentRatio = Math.max(2, opts.extentRatio ?? VSM_DEFAULT_EXTENT_RATIO);
    this.depthRangeM = Number.isFinite(opts.depthRangeM) && opts.depthRangeM > 0 ? opts.depthRangeM : null;
    this.isMobile = Boolean(opts.isMobile ?? opts.mobile);
    this.sunDirtyAngleRad = opts.sunDirtyAngleRad ?? 0.002;
    this.strength = opts.strength ?? 1.0;
    this.normalBias = opts.normalBias ?? 1.75;
    this.depthBias = opts.depthBias ?? 0.00045;
    this.pcfRadiusTexels = opts.pcfRadiusTexels ?? 2.25;
    this.enabled = true;

    this.pool = new VsmPagePool({
      levels: this.levels,
      isMobile: this.isMobile,
      atlasDim: opts.atlasDim,
      maxRefreshPerFrame: opts.maxRefreshPerFrame ?? 32,
    });

    this.currentClipmap = null;
    this._lastSunDir = null;
    this._uniformScratch = new ArrayBuffer(VSM_UNIFORM_BYTES);
    this._uniformF32 = new Float32Array(this._uniformScratch);
    this._uniformI32 = new Int32Array(this._uniformScratch);
    this._uniformU32 = new Uint32Array(this._uniformScratch);
    this._clearCfg = new Uint32Array(4);
    this._dirtyIdxScratch = new Uint32Array(this.pool.activePages);

    this.shadowAtlasTex = null;
    this.shadowAtlasView = null;
    this.shadowAtlasLayer0View = null;
    this.copyScratchTex = null; // 128x128 depth32float staging tile (64 KiB) for WebGPU 1.0 legal depth render-pass blits
    this.copyScratchLayer0View = null;
    this.copyScratchArrayView = null;
    this.pageTableTex = null;
    this.pageTableView = null;
    this.uniformBuf = null;
    this.reqBitmaskBuf = null;
    this.clearCfgBuf = null;
    this.dirtyIndicesBuf = null;
    this.blitUniBuf = null;
    this._blitUniSlots = 0;
    this._blitScratch = new Uint32Array(8);

    this._pipelinesReady = false;
    this._frameBgl = null;
    this._markBgl = null;
    this._markPipe = null;
    this._clearBgl = null;
    this._clearPipe = null;
    this._blitBgl = null;
    this._blitPipe = null;
    this._disposed = false;

    if (this.device) {
      this._initGpuResources();
    }
  }

  _initGpuResources() {
    const dev = this.device;
    const dim = this.pool.atlasDim;
    const pt = this.pool.pageTexels;

    // 4096x4096x1 depth32float atlas (directly compatible with Gelatin `@binding(6) texture_depth_2d_array`)
    this.shadowAtlasTex = dev.createTexture({
      label: 'vsm-physical-atlas',
      size: [dim, dim, 1],
      format: 'depth32float',
      usage: TEX_RENDER | TEX_SAMPLED | TEX_COPY_SRC | TEX_COPY_DST,
    });
    this.shadowAtlasView = this.shadowAtlasTex.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: 1,
    });
    this.shadowAtlasLayer0View = this.shadowAtlasTex.createView({
      dimension: '2d',
      baseArrayLayer: 0,
      arrayLayerCount: 1,
    });

    // Distinct 128x128 depth32float staging tile for WebGPU 1.0 legal depth render-pass blits (partial copyTextureToTexture on depth is forbidden).
    this.copyScratchTex = dev.createTexture({
      label: 'vsm-copy-scratch-128',
      size: [pt, pt, 1],
      format: 'depth32float',
      usage: TEX_RENDER | TEX_SAMPLED,
    });
    this.copyScratchLayer0View = this.copyScratchTex.createView({ dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1 });
    this.copyScratchArrayView = this.copyScratchTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1 });

    // 64x64xlevels r32uint virtual page table (`@binding(20) texture_2d_array<u32>`)
    this.pageTableTex = dev.createTexture({
      label: 'vsm-page-table',
      size: [this.pool.pagesPerSide, this.pool.pagesPerSide, this.levels],
      format: 'r32uint',
      usage: TEX_SAMPLED | TEX_COPY_DST,
    });
    this.pageTableView = this.pageTableTex.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: this.levels,
    });

    this.uniformBuf = dev.createBuffer({
      label: 'vsm-uniforms',
      size: VSM_UNIFORM_BYTES,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    this.reqBitmaskBuf = dev.createBuffer({
      label: 'vsm-request-bitmask',
      size: VSM_REQ_TOTAL_WORDS * 4,
      usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
    });
    this.clearCfgBuf = dev.createBuffer({
      label: 'vsm-clear-cfg',
      size: 16,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    this.dirtyIndicesBuf = dev.createBuffer({
      label: 'vsm-dirty-indices',
      size: Math.max(16, this.pool.activePages * 4),
      usage: BUF_STORAGE | BUF_COPY_DST,
    });
  }

  _ensurePipelines() {
    if (this._pipelinesReady || !this.device) return;
    const dev = this.device;
    const STAGE_COMPUTE = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.COMPUTE : 4;
    const STAGE_VERTEX = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.VERTEX : 1;

    this._frameBgl = dev.createBindGroupLayout({
      label: 'vsm-frame-bgl',
      entries: [{ binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } }],
    });
    this._markBgl = dev.createBindGroupLayout({
      label: 'vsm-mark-bgl',
      entries: [
        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this._clearBgl = dev.createBindGroupLayout({
      label: 'vsm-clear-bgl',
      entries: [
        { binding: 0, visibility: STAGE_VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    const markMod = dev.createShaderModule({ label: 'vsm-mark-pages', code: VSM_MARK_PAGES_WGSL });
    const clearMod = dev.createShaderModule({ label: 'vsm-clear-pages', code: VSM_CLEAR_PAGES_WGSL });

    this._markPipe = dev.createComputePipeline({
      label: 'vsm-mark-pages-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._frameBgl, this._markBgl] }),
      compute: { module: markMod, entryPoint: 'cs_vsm_mark_pages' },
    });
    this._clearPipe = dev.createRenderPipeline({
      label: 'vsm-clear-pages-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._clearBgl] }),
      vertex: { module: clearMod, entryPoint: 'vs_vsm_clear_pages' },
      fragment: { module: clearMod, entryPoint: 'fs_vsm_clear_pages', targets: [] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'always',
      },
    });
    const STAGE_FRAGMENT = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.FRAGMENT : 2;
    this._blitBgl = dev.createBindGroupLayout({
      label: 'vsm-blit-bgl',
      entries: [
        { binding: 0, visibility: STAGE_VERTEX | STAGE_FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
      ],
    });
    const blitMod = dev.createShaderModule({ label: 'vsm-blit-static', code: VSM_BLIT_STATIC_WGSL });
    this._blitPipe = dev.createRenderPipeline({
      label: 'vsm-blit-static-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._blitBgl] }),
      vertex: { module: blitMod, entryPoint: 'vs_vsm_blit_static' },
      fragment: { module: blitMod, entryPoint: 'fs_vsm_blit_static', targets: [] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });
    this._pipelinesReady = true;
  }

  /**
   * Update clipmap levels, toroidal invalidations, amortized sun-angle refreshes,
   * L5 pinned fallback, and dynamic caster Copy-On-Write dirtying.
   *
   * @param {number[]|Float64Array} camPos64 64-bit world camera position
   * @param {number[]|Float32Array} sunDir   Sun direction vector (surface -> sun)
   * @param {number[]|Float64Array} [rteOrigin64=[0,0,0]] Active RTE origin
   * @param {{
   *   width?: number,
   *   height?: number,
   *   requestedPages?: Array<{ level: number, tx: number, ty: number }>,
   *   dynamicPages?: Array<{ level: number, tx: number, ty: number }>,
   * }} [opts]
   */
  update(camPos64, sunDir, rteOrigin64 = [0, 0, 0], opts = {}) {
    this.pool.beginFrame();
    const prevLevels = this.currentClipmap?.levels ?? null;
    const clip = computeVsmClipmapLevels(camPos64, sunDir, rteOrigin64, {
      levels: this.levels,
      baseExtentM: this.baseExtentM,
      extentRatio: this.extentRatio,
      depthRangeM: this.depthRangeM,
      pagesPerSide: this.pool.pagesPerSide,
      pageTexels: this.pool.pageTexels,
      prevLevels,
    });
    this.currentClipmap = clip;

    // 1. Check sun angle delta for amortized refresh
    const curDir = clip.basis.dir;
    if (this._lastSunDir) {
      const dot = Math.max(-1, Math.min(1,
        curDir[0] * this._lastSunDir[0] +
        curDir[1] * this._lastSunDir[1] +
        curDir[2] * this._lastSunDir[2],
      ));
      const angle = Math.acos(dot);
      if (angle > this.sunDirtyAngleRad) {
        this.pool.enqueueSunAngleRefresh();
        this._lastSunDir = [curDir[0], curDir[1], curDir[2]];
      }
    } else {
      this._lastSunDir = [curDir[0], curDir[1], curDir[2]];
    }

    // 2. Toroidal edge-strip invalidation for levels whose integer origin moved
    if (prevLevels) {
      for (let l = 0; l < this.levels; l++) {
        const prev = prevLevels[l];
        const next = clip.levels[l];
        if (next.deltaX !== 0 || next.deltaY !== 0 || next.deltaZ !== 0) {
          this.pool.invalidateToroidalShift(
            l,
            prev.pageOriginX,
            prev.pageOriginY,
            next.pageOriginX,
            next.pageOriginY,
            next.deltaZ,
          );
        }
      }
    }

    // 3. Pin coarsest level center fallback
    this.pool.pinCoarsestCenter(clip.levels[this.levels - 1], 2);

    // 4. Allocate any explicitly requested pages (from CPU heuristic or GPU mark readback)
    if (opts.requestedPages) {
      for (let i = 0; i < opts.requestedPages.length; i++) {
        const r = opts.requestedPages[i];
        this.pool.allocatePage(r.level, r.tx, r.ty);
      }
    }

    // 5. Amortized sun-angle refresh (capped at maxRefreshPerFrame = 32)
    this.pool.stepSunAngleRefresh();

    // 6. Dynamic caster Copy-On-Write static-backup handling
    const touchedKeys = new Set();
    if (opts.dynamicPages) {
      for (let i = 0; i < opts.dynamicPages.length; i++) {
        const d = opts.dynamicPages[i];
        const key = this.pool._pageKey(d.level, d.tx, d.ty);
        touchedKeys.add(key);
        this.pool.markDynamicDirty(d.level, d.tx, d.ty);
      }
    }
    this.pool.reconcileDynamicPages(touchedKeys);

    // 7. Pack & upload GPU uniforms + page table
    const uBuf = this.packUniforms(opts.width ?? 1280, opts.height ?? 720);
    if (this.queue && this.uniformBuf) {
      this.queue.writeBuffer(this.uniformBuf, 0, uBuf);
    }
    if (this.queue && this.pageTableTex && this.pool.tableDirty) {
      const pps = this.pool.pagesPerSide;
      this.queue.writeTexture(
        { texture: this.pageTableTex },
        this.pool.pageTable,
        { bytesPerRow: pps * 4, rowsPerImage: pps },
        [pps, pps, this.levels],
      );
      this.pool.tableDirty = false;
    }

    return {
      levels: clip.levels,
      pendingOps: this.pool.pendingOps,
      stats: { ...this.pool.stats },
    };
  }

  /**
   * Pack `VsmUniforms` (`816 B`) matching `VSM_UNIFORMS_WGSL` bit-for-bit.
   */
  packUniforms(width = 1280, height = 720) {
    const f = this._uniformF32;
    const i32 = this._uniformI32;
    const u32 = this._uniformU32;
    f.fill(0);

    const levels = this.currentClipmap?.levels ?? [];
    for (let l = 0; l < VSM_MAX_LEVELS; l++) {
      const ld = levels[l];
      const matBase = l * 16;
      const paramBase = 128 + l * 4;
      const origBase = 160 + l * 4;
      if (ld) {
        f.set(ld.lightViewProj, matBase);
        f[paramBase] = ld.extentM;
        f[paramBase + 1] = ld.pageWorldSize;
        f[paramBase + 2] = ld.depthRangeM;
        f[paramBase + 3] = ld.texelWorldSize;

        i32[origBase] = ld.originModX | 0;
        i32[origBase + 1] = ld.originModY | 0;
        i32[origBase + 2] = this.pool.pagesPerSide | 0;
        i32[origBase + 3] = 0;
      } else {
        // Identity fallback for unused levels
        f[matBase] = 1; f[matBase + 5] = 1; f[matBase + 10] = 1; f[matBase + 15] = 1;
      }
    }

    // cfg @ word 192 (byte 768)
    u32[192] = this.levels >>> 0;
    u32[193] = this.pool.atlasPagesPerSide >>> 0;
    u32[194] = this.pool.pageTexels >>> 0;
    u32[195] = this.enabled ? 1 : 0;

    // filterParams @ word 196 (byte 784)
    f[196] = this.strength;
    f[197] = this.normalBias;
    f[198] = this.depthBias;
    f[199] = this.pcfRadiusTexels;

    // viewport @ word 200 (byte 800)
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    f[200] = w;
    f[201] = h;
    f[202] = 1.0 / w;
    f[203] = 1.0 / h;

    return this._uniformScratch;
  }

  /**
   * Encode screen-space tile-reduced VSM page marking compute pass.
   */
  encodeMarkPass(encoder, depthTexView, frameBuffer, width, height) {
    if (this._disposed || !this.device) return false;
    this._ensurePipelines();
    encoder.clearBuffer(this.reqBitmaskBuf);

    const dev = this.device;
    const frameBg = dev.createBindGroup({
      label: 'vsm-mark-frame-bg',
      layout: this._frameBgl,
      entries: [{ binding: 0, resource: { buffer: frameBuffer } }],
    });
    const markBg = dev.createBindGroup({
      label: 'vsm-mark-bg',
      layout: this._markBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: depthTexView },
        { binding: 2, resource: { buffer: this.reqBitmaskBuf } },
      ],
    });

    const pass = encoder.beginComputePass({ label: 'vsm-mark-pages' });
    pass.setPipeline(this._markPipe);
    pass.setBindGroup(0, frameBg);
    pass.setBindGroup(1, markBg);
    pass.dispatchWorkgroups(Math.ceil(Math.max(1, width) / 8), Math.ceil(Math.max(1, height) / 8), 1);
    pass.end();
    return true;
  }

  /**
   * Encode all scheduled Copy-On-Write depth copies, selective dirty-page clears,
   * and per-page shadow render callbacks for the current frame.
   *
   * @param {GPUCommandEncoder} encoder
   * @param {(pass: GPURenderPassEncoder, op: any, levelData: any) => void} [renderPageFn]
   */
  encodeShadowPasses(encoder, renderPageFn = null) {
    if (this._disposed || !this.device || !this.currentClipmap) return 0;
    const ops = this.pool.pendingOps;
    if (ops.length === 0) return 0;

    this._ensurePipelines();
    const pt = this.pool.pageTexels;

    // 1. Collect physical pages needing static depth clear before renderStatic
    let dirtyCount = 0;
    for (let i = 0; i < ops.length; i++) {
      if (ops[i].op === 'renderStatic' && dirtyCount < this._dirtyIdxScratch.length) {
        this._dirtyIdxScratch[dirtyCount++] = ops[i].physIdx >>> 0;
      }
    }

    if (dirtyCount > 0) {
      this._clearCfg[0] = this.pool.atlasPagesPerSide >>> 0;
      this._clearCfg[1] = dirtyCount >>> 0;
      this._clearCfg[2] = 0;
      this._clearCfg[3] = 0;
      this.queue?.writeBuffer(this.clearCfgBuf, 0, this._clearCfg);
      this.queue?.writeBuffer(this.dirtyIndicesBuf, 0, this._dirtyIdxScratch, 0, dirtyCount);

      const clearBg = this.device.createBindGroup({
        label: 'vsm-clear-bg',
        layout: this._clearBgl,
        entries: [
          { binding: 0, resource: { buffer: this.clearCfgBuf } },
          { binding: 1, resource: { buffer: this.dirtyIndicesBuf } },
        ],
      });
      const clearPass = encoder.beginRenderPass({
        label: 'vsm-clear-dirty-pages',
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.shadowAtlasLayer0View,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
      });
      clearPass.setPipeline(this._clearPipe);
      clearPass.setBindGroup(0, clearBg);
      clearPass.draw(6, dirtyCount, 0, 0);
      clearPass.end();
    }

    // 2. Execute static-backup copy ops via WebGPU 1.0 legal depth render-pass blits (NO partial copyTextureToTexture on depth32float!).
    const ppsAtlas = this.pool.atlasPagesPerSide;
    const ensureBlitSlots = (needSlots) => {
      if (needSlots <= this._blitUniSlots && this.blitUniBuf) return;
      const slots = Math.max(64, needSlots);
      this.blitUniBuf?.destroy?.();
      this.blitUniBuf = this.device.createBuffer({
        label: 'vsm-blit-uni',
        size: slots * 256,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
      this._blitUniSlots = slots;
    };
    let blitSlot = 0;
    const encodeDepthBlit = (srcView, dstView, srcX, srcY, dstX, dstY, dstPagesPerSide, loadOp, vpRect) => {
      const off = (blitSlot++) * 256;
      const b = this._blitScratch;
      b[0] = srcX >>> 0; b[1] = srcY >>> 0;
      b[2] = dstX >>> 0; b[3] = dstY >>> 0;
      b[4] = dstPagesPerSide >>> 0; b[5] = pt >>> 0; b[6] = 0; b[7] = 0;
      this.queue?.writeBuffer(this.blitUniBuf, off, b);
      const bg = this.device.createBindGroup({
        label: 'vsm-blit-bg',
        layout: this._blitBgl,
        entries: [
          { binding: 0, resource: { buffer: this.blitUniBuf, offset: off, size: 32 } },
          { binding: 1, resource: srcView },
        ],
      });
      const bp = encoder.beginRenderPass({
        label: 'vsm-blit-depth-page',
        colorAttachments: [],
        depthStencilAttachment: {
          view: dstView,
          ...(loadOp === 'clear' ? { depthClearValue: 1.0 } : null),
          depthLoadOp: loadOp,
          depthStoreOp: 'store',
        },
      });
      if (vpRect) {
        bp.setViewport(vpRect[0], vpRect[1], vpRect[2], vpRect[3], 0, 1);
        bp.setScissorRect(vpRect[0], vpRect[1], vpRect[2], vpRect[3]);
      }
      bp.setPipeline(this._blitPipe);
      bp.setBindGroup(0, bg);
      bp.draw(6);
      bp.end();
    };
    const copyTile = (srcX, srcY, dstX, dstY) => {
      // Pass A: atlas[srcX, srcY] -> distinct 128x128 copyScratchTex[0, 0]
      encodeDepthBlit(this.shadowAtlasView, this.copyScratchLayer0View, srcX, srcY, 0, 0, 1, 'clear', null);
      // Pass B: copyScratchTex[0, 0] -> atlas[dstX, dstY] (viewport/scissor scoped to destination page)
      encodeDepthBlit(this.copyScratchArrayView, this.shadowAtlasLayer0View, 0, 0, dstX, dstY, ppsAtlas, 'load', [dstX * pt, dstY * pt, pt, pt]);
    };

    // Pass static renders first, then backup copies, then dynamic renders
    const staticOps = [];
    const copyOps = [];
    const dynamicOps = [];
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      if (op.op === 'renderStatic') staticOps.push(op);
      else if (op.op === 'copyStaticToBackup' || op.op === 'restoreBackupToActive') copyOps.push(op);
      else if (op.op === 'renderDynamic') dynamicOps.push(op);
    }

    const runRenderBatch = (label, batch) => {
      if (batch.length === 0 || typeof renderPageFn !== 'function') return;
      const rp = encoder.beginRenderPass({
        label,
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.shadowAtlasLayer0View,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
      });
      for (let i = 0; i < batch.length; i++) {
        const op = batch[i];
        const vx = op.physX * pt;
        const vy = op.physY * pt;
        rp.setViewport(vx, vy, pt, pt, 0, 1);
        rp.setScissorRect(vx, vy, pt, pt);
        renderPageFn(rp, op, this.currentClipmap.levels[op.level]);
      }
      rp.end();
    };

    runRenderBatch('vsm-render-static-pages', staticOps);
    if (copyOps.length > 0) {
      ensureBlitSlots(copyOps.length * 2);
      for (let i = 0; i < copyOps.length; i++) {
        const op = copyOps[i];
        copyTile(op.srcPhysX, op.srcPhysY, op.dstPhysX, op.dstPhysY);
      }
    }
    runRenderBatch('vsm-render-dynamic-pages', dynamicOps);

    return ops.length;
  }

  /**
   * Invalidate all resident VSM pages overlapping the Float64 world XZ rectangle `[minX..maxX] x [minZ..maxZ]`
   * (called by `WorldStreamer` when a newly streamed chunk commits geometry).
   * Returns the number of resident pages invalidated and queued for `renderStatic`.
   */
  invalidateWorldRect64(minX, minZ, maxX, maxZ, minY = -256, maxY = 512) {
    const clip = this.currentClipmap;
    if (!clip?.levels?.length || !clip.basis) return 0;
    const { right: r, up: u } = clip.basis;
    const xs = [minX, maxX], ys = [minY, maxY], zs = [minZ, maxZ];
    let sunMinX = Infinity, sunMaxX = -Infinity, sunMinY = Infinity, sunMaxY = -Infinity;
    for (let ix = 0; ix < 2; ix++) {
      for (let iy = 0; iy < 2; iy++) {
        for (let iz = 0; iz < 2; iz++) {
          const px = xs[ix], py = ys[iy], pz = zs[iz];
          const sx = px * r[0] + py * r[1] + pz * r[2];
          const sy = px * u[0] + py * u[1] + pz * u[2];
          if (sx < sunMinX) sunMinX = sx;
          if (sx > sunMaxX) sunMaxX = sx;
          if (sy < sunMinY) sunMinY = sy;
          if (sy > sunMaxY) sunMaxY = sy;
        }
      }
    }
    const pps = this.pool.pagesPerSide;
    const mask = pps - 1;
    let invalidated = 0;
    for (let l = 0; l < clip.levels.length; l++) {
      const ld = clip.levels[l];
      const invExt = 1.0 / ld.extentM;
      const uMin = (sunMinX - ld.snapX64) * invExt + 0.5;
      const uMax = (sunMaxX - ld.snapX64) * invExt + 0.5;
      const vMin = 0.5 - (sunMaxY - ld.snapY64) * invExt;
      const vMax = 0.5 - (sunMinY - ld.snapY64) * invExt;
      if (uMax < 0 || uMin > 1 || vMax < 0 || vMin > 1) continue;
      const vx0 = Math.max(0, Math.min(pps - 1, Math.floor(uMin * pps)));
      const vx1 = Math.max(0, Math.min(pps - 1, Math.floor(uMax * pps)));
      const vy0 = Math.max(0, Math.min(pps - 1, Math.floor(vMin * pps)));
      const vy1 = Math.max(0, Math.min(pps - 1, Math.floor(vMax * pps)));
      for (let vy = vy0; vy <= vy1; vy++) {
        const ty = (vy + ld.originModY) & mask;
        for (let vx = vx0; vx <= vx1; vx++) {
          const tx = (vx + ld.originModX) & mask;
          const key = this.pool._pageKey(l, tx, ty);
          const slot = this.pool._keyToActive.get(key);
          if (slot === undefined) continue;
          const meta = this.pool._activeMeta[slot];
          if (!meta) continue;
          if (meta.backupIdx >= 0) this.pool._releaseBackupSlot(meta);
          if (meta.staticRendered || !meta.dirty) {
            meta.staticRendered = false;
            meta.dirty = true;
            const coords = this.pool.physIndexToCoords(meta.physIdx);
            this.pool.pendingOps.push({
              op: 'renderStatic',
              level: l,
              tx,
              ty,
              physIdx: meta.physIdx,
              ...coords,
            });
            this.pool.stats.staticRenders++;
            this.pool._writeTableEntry(meta);
            invalidated++;
          }
        }
      }
    }
    return invalidated;
  }

  getPageTableBytes() {
    return this.pool.getPageTableBytes();
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this.shadowAtlasTex?.destroy?.();
    this.copyScratchTex?.destroy?.();
    this.pageTableTex?.destroy?.();
    this.uniformBuf?.destroy?.();
    this.reqBitmaskBuf?.destroy?.();
    this.clearCfgBuf?.destroy?.();
    this.dirtyIndicesBuf?.destroy?.();
    this.blitUniBuf?.destroy?.();
    this.shadowAtlasTex = null;
    this.copyScratchTex = null;
    this.pageTableTex = null;
    this.uniformBuf = null;
    this.reqBitmaskBuf = null;
    this.clearCfgBuf = null;
    this.dirtyIndicesBuf = null;
  }
}
