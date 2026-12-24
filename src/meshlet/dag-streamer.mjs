// @gelatin/engine/meshlet/dag-streamer — Automatic Out-of-Core CLOD Virtual Geometry DAG Streaming
// Pillar 2 of Huge Worlds v1.4:
// - Residency-Gated Crack-Free GPU DAG Cut (`onCut = parentPx > thresh && (selfPx <= thresh || !isResident(finerGroupPageId))`)
// - 32 KiB GPU open-addressed priority feedback hash table (`4,096` slots x `8 B`, `atomicMax((errQ << 12) | pageId)`)
// - Dual-slab best-fit LRU page pool (`2 x 128 MiB = 256 MiB` mobile / `2 x 256 MiB = 512 MiB` desktop) with pinned roots
// - Unified `.g4pack` HTTP Range coalescing + live procedural `FieldGraph` chunk provider interface
//
// 100% Baseline WebGPU 1.0 & Naga 31.0.1 Legal:
// - ZERO `atomic<u64>`, <= 8 storage buffers/stage, <= 16 KiB LDS

export const DAG_PAGE_ENTRY_WORDS = 4; // 16 B per GpuPageEntry
export const DAG_PAGE_ENTRY_BYTES = 16;
export const DAG_FEEDBACK_SLOTS = 4096; // 4096 x 8 B = 32 KiB total (16 KiB keys + 16 KiB priorities)
export const DAG_FEEDBACK_BYTES = DAG_FEEDBACK_SLOTS * 8;
export const DAG_FEEDBACK_MAX_PROBES = 8;
export const DAG_NO_FINER_PAGE = 0xffffffff;

export const DAG_MAX_SLABS = 2;
export const DAG_SLAB_BYTES_MOBILE = 128 * 1024 * 1024;  // 128 MiB/slab => 256 MiB pool
export const DAG_SLAB_BYTES_DESKTOP = 256 * 1024 * 1024; // 256 MiB/slab => 512 MiB pool
export const DAG_DEFAULT_UPLOAD_BUDGET_BYTES = 4 * 1024 * 1024; // 4 MiB/frame DMA upload cap

export const G4DG_MAGIC = 0x47443447; // "G4DG" little-endian (distinct from bake/format.mjs "G4PK" `53.03`)
export const G4PK_MAGIC = G4DG_MAGIC; // Backwards-compat alias pointing to non-colliding "G4DG" magic
export const G4PK_VERSION = 1;
export const G4PK_HEADER_BYTES = 64;
export const G4PK_TOC_ENTRY_BYTES = 24;
export const G4DG_MAX_PAGES = 1 << 20; // 1,048,576 max pages (matches 20-bit localPageId encoding)

export const G4PK_CODEC_RAW = 0;
export const G4PK_CODEC_DEFLATE_RAW = 1;
export const G4PK_CODEC_LZ4_WASM = 2;

export const DAG_ENTRY_RESIDENT_BIT = 1;
export const DAG_ENTRY_SLAB_BIT = 2;

// ============================================================================
// Bit-Exact Packing Helpers (1:1 CPU <-> WGSL Parity)
// ============================================================================

/**
 * Pack a non-zero 32-bit virtual page feedback key:
 *   bits 20..31: assetId (0..4095)
 *   bits  0..19: (localPageId + 1) (supports 0..1,048,574 without ever colliding with 0 empty sentinel!)
 */
export function encodeDagPageKey(assetId, localPageId) {
  const a = (assetId >>> 0) & 0xfff;
  const p = ((localPageId >>> 0) + 1) & 0xfffff;
  return (((a << 20) | (p || 1)) >>> 0);
}

/**
 * Decode a non-zero 32-bit virtual page feedback key back to `{ assetId, localPageId }` (or `null` if 0).
 */
export function decodeDagPageKey(key) {
  const k = key >>> 0;
  if (k === 0) return null;
  const assetId = (k >>> 20) & 0xfff;
  const pPlus1 = k & 0xfffff;
  if (pPlus1 === 0) return null;
  return { assetId, localPageId: pPlus1 - 1 };
}

/**
 * Encode screen-error streaming priority matching WGSL `atomicMax`:
 *   `(errQ << 12) | (localPageId & 0xfff)` where `errQ = clamp(round(errPx * 16), 1, 0xfffff)`.
 */
export function encodeDagPriority(errPx, localPageId) {
  const errQ = Math.max(1, Math.min(0xfffff, Math.round(Math.max(0, errPx) * 16)));
  return (((errQ << 12) | (localPageId & 0xfff)) >>> 0);
}

/**
 * Decode packed priority word back into `{ errPx, errQ, pageTag }`.
 */
export function decodeDagPriority(packed) {
  const v = packed >>> 0;
  const errQ = v >>> 12;
  return { errQ, errPx: errQ / 16.0, pageTag: v & 0xfff };
}

/**
 * Pack one 16-byte `GpuPageEntry` (`4 x u32`) into `outU32` at `wordOffset`.
 */
export function packGpuPageEntry(outU32, wordOffset, {
  resident = false,
  slabIdx = 0,
  lruTick = 0,
  clBaseWord = 0,
  vxBaseWord = 0,
  trBaseWord = 0,
} = {}) {
  const flags =
    (resident ? DAG_ENTRY_RESIDENT_BIT : 0) |
    ((slabIdx & 1) << 1) |
    (((lruTick >>> 0) & 0x3fffffff) << 2);
  outU32[wordOffset] = flags >>> 0;
  outU32[wordOffset + 1] = clBaseWord >>> 0;
  outU32[wordOffset + 2] = vxBaseWord >>> 0;
  outU32[wordOffset + 3] = trBaseWord >>> 0;
}

/**
 * Unpack one 16-byte `GpuPageEntry` (`4 x u32`) from `inU32` at `wordOffset`.
 */
export function unpackGpuPageEntry(inU32, wordOffset) {
  const f = inU32[wordOffset] >>> 0;
  return {
    resident: (f & DAG_ENTRY_RESIDENT_BIT) !== 0,
    slabIdx: (f >>> 1) & 1,
    lruTick: f >>> 2,
    clBaseWord: inU32[wordOffset + 1] >>> 0,
    vxBaseWord: inU32[wordOffset + 2] >>> 0,
    trBaseWord: inU32[wordOffset + 3] >>> 0,
  };
}

// ============================================================================
// Pure CPU Reference: Crack-Free Residency-Gated DAG Cut & GPU Priority Hash
// ============================================================================

/**
 * Pure CPU reference implementation of the exact WGSL residency-gated DAG cut rule:
 *   `onCut = parentPx > threshPx && (!wantRefine || !childRes)`
 * Guarantees crack-free rendering when any finer group page is missing or streaming in.
 *
 * @param {{
 *   clusters: Array<{
 *     id: number,
 *     assetId: number,
 *     pageSlot: number,
 *     finerGroupPageSlot: number,
 *     finerLocalPageId: number,
 *     selfPx: number,
 *     parentPx: number,
 *   }>,
 *   residentPages: Set<number>,
 *   threshPx: number,
 * }} params
 */
export function evaluateCrackFreeDagCutCpu({ clusters, residentPages, threshPx }) {
  const drawn = [];
  const touchedPages = new Set();
  const reqKeys = new Uint32Array(DAG_FEEDBACK_SLOTS);
  const reqPrio = new Uint32Array(DAG_FEEDBACK_SLOTS);
  let hashDrops = 0;

  const insertFeedback = (assetId, localPageId, errPx) => {
    const key = encodeDagPageKey(assetId, localPageId);
    const prio = encodeDagPriority(errPx, localPageId);
    let h = Math.imul(key, 2654435761) >>> 0;
    h = (h ^ (h >>> 16)) & (DAG_FEEDBACK_SLOTS - 1);
    for (let probe = 0; probe < DAG_FEEDBACK_MAX_PROBES; probe++) {
      const slot = (h + probe) & (DAG_FEEDBACK_SLOTS - 1);
      const cur = reqKeys[slot];
      if (cur === 0 || cur === key) {
        reqKeys[slot] = key;
        if (prio > reqPrio[slot]) reqPrio[slot] = prio;
        return true;
      }
    }
    hashDrops++;
    return false;
  };

  for (let i = 0; i < clusters.length; i++) {
    const c = clusters[i];
    if (!residentPages.has(c.pageSlot)) continue; // Covered by coarser resident ancestor up to pinned root!
    touchedPages.add(c.pageSlot);

    const wantRefine = c.selfPx > threshPx;
    let childRes = false;
    if (wantRefine && c.finerGroupPageSlot !== DAG_NO_FINER_PAGE) {
      childRes = residentPages.has(c.finerGroupPageSlot);
      if (!childRes) {
        insertFeedback(c.assetId, c.finerLocalPageId, c.selfPx);
      }
    }
    const onCut = (c.parentPx > threshPx) && (!wantRefine || !childRes);
    if (onCut) drawn.push(c);
  }

  return { drawn, touchedPages, reqKeys, reqPrio, hashDrops };
}

// ============================================================================
// `.g4pack` Binary Container Header/TOC & HTTP Range Coalescer
// ============================================================================

/**
 * Serialize a `.g4pack` header + TOC table (`64 B` header + `N * 24 B` TOC entries).
 */
export function packG4PackToc(entries, contentHashLo = 0, contentHashHi = 0) {
  const count = entries.length >>> 0;
  const buf = new ArrayBuffer(G4PK_HEADER_BYTES + count * G4PK_TOC_ENTRY_BYTES);
  const dv = new DataView(buf);
  dv.setUint32(0, G4DG_MAGIC, true);
  dv.setUint32(4, G4PK_VERSION, true);
  dv.setUint32(8, count, true);
  dv.setUint32(12, G4PK_HEADER_BYTES, true); // tocOffset
  dv.setUint32(16, contentHashLo >>> 0, true);
  dv.setUint32(20, contentHashHi >>> 0, true);

  for (let i = 0; i < count; i++) {
    const e = entries[i];
    const off = G4PK_HEADER_BYTES + i * G4PK_TOC_ENTRY_BYTES;
    const bo = BigInt(e.byteOffset ?? 0);
    dv.setBigUint64(off, bo, true);
    dv.setUint32(off + 8, (e.byteLen ?? 0) >>> 0, true);
    dv.setUint32(off + 12, (e.parentPageId ?? DAG_NO_FINER_PAGE) >>> 0, true);
    dv.setUint32(off + 16, (e.codec ?? G4PK_CODEC_RAW) >>> 0, true);
    dv.setUint32(off + 20, (e.uncompressedLen ?? e.byteLen ?? 0) >>> 0, true);
  }
  return new Uint8Array(buf);
}

/**
 * Parse a `.g4pack` header and page TOC from an ArrayBuffer or Uint8Array.
 */
export function parseG4PackToc(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (u8.byteLength < G4PK_HEADER_BYTES) {
    throw new RangeError(`[dag-streamer] G4DG header truncated (${u8.byteLength} B < ${G4PK_HEADER_BYTES} B)`);
  }
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== G4DG_MAGIC) {
    throw new Error(`[dag-streamer] Invalid G4DG magic 0x${magic.toString(16)} (expected 0x${G4DG_MAGIC.toString(16)} "G4DG")`);
  }
  const version = dv.getUint32(4, true);
  if (version !== G4PK_VERSION) {
    throw new Error(`[dag-streamer] Unsupported G4DG version ${version} (expected ${G4PK_VERSION})`);
  }
  const pageCount = dv.getUint32(8, true);
  const tocOffset = dv.getUint32(12, true);
  const contentHashLo = dv.getUint32(16, true);
  const contentHashHi = dv.getUint32(20, true);

  if (tocOffset < G4PK_HEADER_BYTES || tocOffset > u8.byteLength) {
    throw new RangeError(`[dag-streamer] Invalid G4DG tocOffset ${tocOffset} for buffer of ${u8.byteLength} B`);
  }
  if (pageCount > G4DG_MAX_PAGES) {
    throw new RangeError(`[dag-streamer] G4DG pageCount ${pageCount} exceeds limit ${G4DG_MAX_PAGES}`);
  }
  const requiredBytes = tocOffset + pageCount * G4PK_TOC_ENTRY_BYTES;
  if (!Number.isSafeInteger(requiredBytes) || requiredBytes > u8.byteLength) {
    throw new RangeError(`[dag-streamer] G4DG TOC truncated (need ${requiredBytes} B for ${pageCount} pages, got ${u8.byteLength} B)`);
  }

  const entries = new Array(pageCount);
  for (let i = 0; i < pageCount; i++) {
    const off = tocOffset + i * G4PK_TOC_ENTRY_BYTES;
    entries[i] = {
      localPageId: i,
      byteOffset: Number(dv.getBigUint64(off, true)),
      byteLen: dv.getUint32(off + 8, true),
      parentPageId: dv.getUint32(off + 12, true),
      codec: dv.getUint32(off + 16, true),
      uncompressedLen: dv.getUint32(off + 20, true),
    };
  }
  return { version, pageCount, tocOffset, contentHashLo, contentHashHi, entries };
}

/**
 * Coalesce nearby `.g4pack` HTTP Range byte requests into minimal CORS-safelisted Range fetches.
 */
export function coalescePageByteRanges(items, maxGapBytes = 65536, maxBatchBytes = 2 * 1024 * 1024) {
  if (!items || items.length === 0) return [];
  const sorted = items.slice().sort((a, b) => a.byteOffset - b.byteOffset);
  const batches = [];
  let cur = null;
  for (let i = 0; i < sorted.length; i++) {
    const it = sorted[i];
    const start = it.byteOffset;
    const end = start + it.byteLen;
    if (!cur) {
      cur = { start, end, items: [it] };
      continue;
    }
    const gap = start - cur.end;
    const mergedEnd = Math.max(cur.end, end);
    if (gap <= maxGapBytes && (mergedEnd - cur.start) <= maxBatchBytes) {
      cur.end = mergedEnd;
      cur.items.push(it);
    } else {
      batches.push(cur);
      cur = { start, end, items: [it] };
    }
  }
  if (cur) batches.push(cur);
  return batches;
}

// ============================================================================
// Dual-Slab Best-Fit Coalescing Allocator (2 x 128 MiB Mobile / 2 x 256 MiB Desktop)
// ============================================================================

export class DualSlabAllocator {
  /**
   * @param {{ slabBytes?: number, slabCount?: number, alignBytes?: number }} [opts]
   */
  constructor(opts = {}) {
    this.slabCount = Math.max(1, Math.min(DAG_MAX_SLABS, opts.slabCount ?? DAG_MAX_SLABS));
    this.slabBytes = Math.max(4096, opts.slabBytes ?? DAG_SLAB_BYTES_MOBILE);
    this.alignBytes = Math.max(16, opts.alignBytes ?? 16);
    this.slabs = Array.from({ length: this.slabCount }, () => ({
      freeList: [{ offset: 0, size: this.slabBytes }],
      usedBytes: 0,
    }));
  }

  get totalCapacityBytes() {
    return this.slabCount * this.slabBytes;
  }

  get totalUsedBytes() {
    let s = 0;
    for (let i = 0; i < this.slabs.length; i++) s += this.slabs[i].usedBytes;
    return s;
  }

  _align(n) {
    const a = this.alignBytes;
    return Math.ceil(Math.max(a, n) / a) * a;
  }

  /**
   * Allocate `byteLen` aligned bytes using best-fit across available slabs (`0` or `1`).
   */
  alloc(byteLen) {
    const size = this._align(byteLen);
    let bestSlab = -1;
    let bestIdx = -1;
    let bestSize = Infinity;

    for (let s = 0; s < this.slabs.length; s++) {
      const fl = this.slabs[s].freeList;
      for (let i = 0; i < fl.length; i++) {
        if (fl[i].size >= size && fl[i].size < bestSize) {
          bestSize = fl[i].size;
          bestSlab = s;
          bestIdx = i;
        }
      }
    }
    if (bestSlab < 0) return null;

    const slab = this.slabs[bestSlab];
    const blk = slab.freeList[bestIdx];
    const offset = blk.offset;
    if (blk.size === size) {
      slab.freeList.splice(bestIdx, 1);
    } else {
      blk.offset += size;
      blk.size -= size;
    }
    slab.usedBytes += size;
    return { slabIdx: bestSlab, byteOffset: offset, wordOffset: offset >>> 2, byteLen: size };
  }

  /**
   * Return an allocation back to its slab and coalesce adjacent free blocks.
   * Returns the size of the free block it is now part of.
   */
  free(slabIdx, byteOffset, byteLen) {
    const slab = this.slabs[slabIdx];
    if (!slab) return 0;
    const fl = slab.freeList;
    const end = byteOffset + byteLen;
    let insertAt = 0;
    for (let hi = fl.length; insertAt < hi;) {
      const mid = (insertAt + hi) >>> 1;
      if (fl[mid].offset < byteOffset) insertAt = mid + 1;
      else hi = mid;
    }
    fl.splice(insertAt, 0, { offset: byteOffset, size: byteLen });

    // Coalesce with next block
    if (insertAt + 1 < fl.length && fl[insertAt].offset + fl[insertAt].size === fl[insertAt + 1].offset) {
      fl[insertAt].size += fl[insertAt + 1].size;
      fl.splice(insertAt + 1, 1);
    }
    // Coalesce with previous block
    if (insertAt > 0 && fl[insertAt - 1].offset + fl[insertAt - 1].size === fl[insertAt].offset) {
      insertAt--;
      fl[insertAt].size += fl[insertAt + 1].size;
      fl.splice(insertAt + 1, 1);
    }
    slab.usedBytes = Math.max(0, slab.usedBytes - byteLen);
    // Sanity guard against negative overlap
    if (end < byteOffset) slab.usedBytes = Math.max(0, slab.usedBytes);
    return fl[insertAt].size;
  }
}

// ============================================================================
// OutOfCoreDagStreamer Runtime Controller
// ============================================================================

const BUF_STORAGE = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.STORAGE : 0x80);
const BUF_UNIFORM = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.UNIFORM : 0x40);
const BUF_COPY_DST = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_DST : 0x08);
const BUF_COPY_SRC = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_SRC : 0x04);

export class OutOfCoreDagStreamer {
  /**
   * @param {GPUDevice|null} device
   * @param {{
   *   isMobile?: boolean,
   *   slabBytes?: number,
   *   maxPages?: number,
   *   maxUploadBytesPerFrame?: number,
   *   provider?: { fetchPage?: Function, generatePage?: Function } | null,
   * }} [opts]
   */
  constructor(device = null, opts = {}) {
    this.device = device;
    this.queue = device?.queue ?? null;
    this.isMobile = Boolean(opts.isMobile);
    this.lazySlabs = Boolean(opts.lazySlabs);
    this.slabBytes = opts.slabBytes ?? (this.isMobile ? DAG_SLAB_BYTES_MOBILE : DAG_SLAB_BYTES_DESKTOP);
    this.maxPages = Math.max(64, opts.maxPages ?? 65536);
    this.maxUploadBytesPerFrame = Math.max(65536, opts.maxUploadBytesPerFrame ?? DAG_DEFAULT_UPLOAD_BUDGET_BYTES);
    this.provider = opts.provider ?? null;

    this.allocator = new DualSlabAllocator({ slabBytes: this.slabBytes, slabCount: DAG_MAX_SLABS });
    this.pageTableU32 = new Uint32Array(this.maxPages * DAG_PAGE_ENTRY_WORDS);
    this.pageTableDirty = true;

    this._assets = new Map(); // assetId -> { baseSlot, pageCount, pages: Map<localPageId, PageRecord> }
    this._slotToPage = new Map(); // globalPageSlot -> PageRecord
    this._nextFreeSlot = 0;
    this._inFlight = new Set(); // encoded key
    this.tick = 0;

    this.stats = {
      residentPages: 0,
      pinnedPages: 0,
      evictions: 0,
      commits: 0,
      deferredCommits: 0,
      uploadedBytesThisFrame: 0,
    };

    this.geomSlabs = [null, null];
    this.pageTableBuf = null;
    this.reqKeysBuf = null;
    this.reqPrioBuf = null;
    this.touchBitsBuf = null;
    this._disposed = false;

    if (this.device) {
      this._initGpuBuffers();
    }
  }

  _ensureGeomSlab(s) {
    if (!this.device || s < 0 || s >= DAG_MAX_SLABS) return null;
    if (!this.geomSlabs[s]) {
      this.geomSlabs[s] = this.device.createBuffer({
        label: `dag-geom-slab-${s}`,
        size: this.slabBytes,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
    }
    return this.geomSlabs[s];
  }

  _initGpuBuffers() {
    const dev = this.device;
    if (!this.lazySlabs) {
      for (let s = 0; s < DAG_MAX_SLABS; s++) this._ensureGeomSlab(s);
    }
    this.pageTableBuf = dev.createBuffer({
      label: 'dag-gpu-page-table',
      size: this.pageTableU32.byteLength,
      usage: BUF_STORAGE | BUF_COPY_DST,
    });
    this.reqKeysBuf = dev.createBuffer({
      label: 'dag-feedback-keys',
      size: DAG_FEEDBACK_SLOTS * 4,
      usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
    });
    this.reqPrioBuf = dev.createBuffer({
      label: 'dag-feedback-prio',
      size: DAG_FEEDBACK_SLOTS * 4,
      usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
    });
    this.touchBitsBuf = dev.createBuffer({
      label: 'dag-page-touch-bits',
      size: Math.ceil(this.maxPages / 32) * 4,
      usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
    });
  }

  beginFrame() {
    this.tick++;
    this.stats.uploadedBytesThisFrame = 0;
  }

  /**
   * Register a virtual asset's DAG page hierarchy (`localPageId -> parentLocalPageId`).
   * Root page (`parentLocalPageId === DAG_NO_FINER_PAGE` or `0` with `pinned: true`) is pinned automatically.
   */
  registerAsset(assetId, pageDescriptors) {
    const count = pageDescriptors.length;
    if (this._nextFreeSlot + count > this.maxPages) {
      throw new RangeError(`[dag-streamer] Page table overflow (${this._nextFreeSlot + count} > ${this.maxPages})`);
    }
    const baseSlot = this._nextFreeSlot;
    this._nextFreeSlot += count;
    const pages = new Map();
    for (let i = 0; i < count; i++) {
      const d = pageDescriptors[i];
      const localPageId = d.localPageId ?? i;
      const globalSlot = baseSlot + i;
      const parentLocal = d.parentLocalPageId ?? DAG_NO_FINER_PAGE;
      const isRoot = parentLocal === DAG_NO_FINER_PAGE;
      const rec = {
        assetId,
        localPageId,
        globalSlot,
        parentLocalPageId: parentLocal,
        parentGlobalSlot: DAG_NO_FINER_PAGE,
        pinned: d.pinned ?? isRoot,
        byteSize: d.byteSize ?? 65536,
        resident: false,
        alloc: null,
        residentChildren: 0,
        lastTouchTick: 0,
        clWordOff: 0,
        vxWordOff: 0,
        trWordOff: 0,
      };
      pages.set(localPageId, rec);
      this._slotToPage.set(globalSlot, rec);
    }
    // Resolve parent global slots
    for (const rec of pages.values()) {
      if (rec.parentLocalPageId !== DAG_NO_FINER_PAGE) {
        const p = pages.get(rec.parentLocalPageId);
        if (p) rec.parentGlobalSlot = p.globalSlot;
      }
    }
    this._assets.set(assetId, { baseSlot, pageCount: count, pages });
    return { assetId, baseSlot, pageCount: count };
  }

  getPageRecord(assetId, localPageId) {
    return this._assets.get(assetId)?.pages.get(localPageId) ?? null;
  }

  isPageResident(assetId, localPageId) {
    return Boolean(this.getPageRecord(assetId, localPageId)?.resident);
  }

  /**
   * Unpinned resident pages without resident children (`residentChildren === 0`) in ascending `lastTouchTick` order.
   * The caller evicts each page it takes; a parent joins the order once its last child is evicted.
   */
  *_evictionOrder() {
    const isLeaf = (rec) => rec.resident && !rec.pinned && rec.residentChildren === 0;
    // Most commits need one eviction, which a plain scan finds fastest
    let oldest = null;
    for (const rec of this._slotToPage.values()) {
      if (isLeaf(rec) && !(oldest && rec.lastTouchTick >= oldest.lastTouchTick)) oldest = rec;
    }
    if (!oldest) return;
    yield oldest;

    // The others come from a min-heap of `lastTouchTick * maxPages + globalSlot`, so their number costs no more scans
    const heap = [];
    const keyOf = (rec) => rec.lastTouchTick * this.maxPages + rec.globalSlot;
    const siftDown = (i) => {
      const key = heap[i];
      for (let c = 2 * i + 1; c < heap.length; c = 2 * i + 1) {
        if (c + 1 < heap.length && heap[c + 1] < heap[c]) c++;
        if (heap[c] >= key) break;
        heap[i] = heap[c];
        i = c;
      }
      heap[i] = key;
    };
    for (const rec of this._slotToPage.values()) if (isLeaf(rec)) heap.push(keyOf(rec));
    for (let i = (heap.length >> 1) - 1; i >= 0; i--) siftDown(i);
    while (heap.length > 0) {
      const rec = this._slotToPage.get(heap[0] % this.maxPages);
      yield rec;
      const parent = this._slotToPage.get(rec.parentGlobalSlot);
      const last = parent && isLeaf(parent) ? keyOf(parent) : heap.pop();
      if (heap.length > 0) {
        heap[0] = last;
        siftDown(0);
      }
    }
  }

  /** Evict one resident page. Returns the size of the free block this leaves in its slab. */
  _evictPage(rec) {
    const blockBytes = this.allocator.free(rec.alloc.slabIdx, rec.alloc.byteOffset, rec.alloc.byteLen);
    rec.alloc = null;
    rec.resident = false;
    const parent = this._slotToPage.get(rec.parentGlobalSlot);
    if (parent) parent.residentChildren = Math.max(0, parent.residentChildren - 1);
    packGpuPageEntry(this.pageTableU32, rec.globalSlot * DAG_PAGE_ENTRY_WORDS, { resident: false });
    this.pageTableDirty = true;
    this.stats.residentPages = Math.max(0, this.stats.residentPages - 1);
    this.stats.evictions++;
    return blockBytes;
  }

  /**
   * Hierarchy-safe LRU eviction: ONLY evicts unpinned leaf pages (`residentChildren === 0`)
   * in ascending `lastTouchTick` order, preserving the Ancestor Residency Invariant!
   * Stops once `bytesNeeded` bytes are free; `0` evicts one page.
   */
  evictLru(bytesNeeded = 0) {
    const goal = bytesNeeded === 0 ? 1 : bytesNeeded;
    let freedBytes = 0;
    if (!(goal > 0)) return freedBytes;
    for (const rec of this._evictionOrder()) {
      freedBytes += rec.alloc.byteLen;
      this._evictPage(rec);
      if (freedBytes >= goal) break;
    }
    return freedBytes;
  }

  /** Whether evicting pages can leave a contiguous block for a child of `parent`, which itself stays resident. */
  _canEvictToFit(byteLen, parent) {
    const kept = new Set(); // pinned pages, `parent` and their ancestors stay
    const keep = (rec) => {
      for (let r = rec; r?.resident && !kept.has(r); r = this._slotToPage.get(r.parentGlobalSlot)) kept.add(r);
    };
    keep(parent);
    for (const rec of this._slotToPage.values()) {
      if (rec.pinned) keep(rec);
      // Usual case: one evictable page is as large as the incoming one
      else if (rec.resident && rec.residentChildren === 0 && rec !== parent && rec.alloc.byteLen >= byteLen) return true;
    }
    // Otherwise look for a wide enough gap between the kept pages, with both slabs laid end to end
    const { slabs, slabBytes } = this.allocator;
    const size = this.allocator._align(byteLen);
    const starts = new Float64Array(kept.size + slabs.length + 1);
    const ends = new Float64Array(starts.length);
    let n = 0;
    for (; n <= slabs.length; n++) starts[n] = ends[n] = n * slabBytes; // no gap reaches across a slab border
    for (const { alloc } of kept) {
      starts[n] = alloc.slabIdx * slabBytes + alloc.byteOffset;
      ends[n] = starts[n] + alloc.byteLen;
      n++;
    }
    starts.sort();
    ends.sort();
    return starts.some((start, i) => i > 0 && start - ends[i - 1] >= size);
  }

  /**
   * Commit a decoded page payload into slab `0` or `1`, enforcing:
   *  1. Ancestor Residency Invariant (parent page MUST already be resident!)
   *  2. Per-frame GPU DMA upload budget (`maxUploadBytesPerFrame`)
   *  3. Automatic hierarchy-safe LRU eviction until a contiguous block is free (none if the page can never fit)
   */
  commitLoadedPage(assetId, localPageId, payload, subOffsets = {}) {
    const rec = this.getPageRecord(assetId, localPageId);
    if (!rec) return { ok: false, reason: 'unknown-page' };
    this._inFlight.delete(encodeDagPageKey(assetId, localPageId));
    if (rec.resident) {
      rec.lastTouchTick = this.tick;
      return { ok: true, alreadyResident: true, alloc: rec.alloc };
    }

    // Strict Ancestor Residency Invariant: never commit child before parent!
    let parent = null;
    if (rec.parentGlobalSlot !== DAG_NO_FINER_PAGE) {
      parent = this._slotToPage.get(rec.parentGlobalSlot);
      if (parent && !parent.resident) {
        this.stats.deferredCommits++;
        return { ok: false, reason: 'parent-not-resident', parentLocalPageId: parent.localPageId };
      }
    }

    const byteLen = payload?.byteLength ?? rec.byteSize;
    if (
      !rec.pinned &&
      this.stats.uploadedBytesThisFrame > 0 &&
      this.stats.uploadedBytesThisFrame + byteLen > this.maxUploadBytesPerFrame
    ) {
      this.stats.deferredCommits++;
      return { ok: false, reason: 'frame-budget-exceeded' };
    }

    let alloc = this.allocator.alloc(byteLen);
    if (!alloc && this._canEvictToFit(byteLen, parent)) {
      if (parent) parent.residentChildren++; // the incoming child already holds its parent
      for (const victim of this._evictionOrder()) {
        if (this._evictPage(victim) >= byteLen) alloc = this.allocator.alloc(byteLen);
        if (alloc) break;
      }
      if (parent) parent.residentChildren--;
    }
    if (!alloc) {
      return { ok: false, reason: 'out-of-slab-memory' };
    }

    const targetSlab = this.queue && payload ? (this.geomSlabs[alloc.slabIdx] ?? this._ensureGeomSlab(alloc.slabIdx)) : null;
    if (this.queue && targetSlab && payload) {
      const bytes = payload instanceof Uint8Array
        ? payload
        : new Uint8Array(payload.buffer ?? payload, payload.byteOffset ?? 0, payload.byteLength);
      this.queue.writeBuffer(targetSlab, alloc.byteOffset, bytes);
    }

    rec.alloc = alloc;
    rec.resident = true;
    rec.lastTouchTick = this.tick;
    rec.clWordOff = alloc.wordOffset + (subOffsets.clRelWord ?? 0);
    rec.vxWordOff = alloc.wordOffset + (subOffsets.vxRelWord ?? 0);
    rec.trWordOff = alloc.wordOffset + (subOffsets.trRelWord ?? 0);
    if (parent) parent.residentChildren++;

    packGpuPageEntry(this.pageTableU32, rec.globalSlot * DAG_PAGE_ENTRY_WORDS, {
      resident: true,
      slabIdx: alloc.slabIdx,
      lruTick: this.tick,
      clBaseWord: rec.clWordOff,
      vxBaseWord: rec.vxWordOff,
      trBaseWord: rec.trWordOff,
    });
    this.pageTableDirty = true;
    this.stats.residentPages++;
    if (rec.pinned) this.stats.pinnedPages++;
    this.stats.commits++;
    this.stats.uploadedBytesThisFrame += alloc.byteLen;

    return { ok: true, alloc, globalSlot: rec.globalSlot };
  }

  /**
   * Process GPU readback buffers (`reqKeys`, `reqPrio`, `touchBits`):
   *  - Refreshes `lastTouchTick` for all currently rendered resident pages
   *  - Extracts, deduplicates, promotes missing parents (Ancestor Residency Invariant!),
   *    and returns a screen-error priority-sorted streaming request list.
   */
  processFeedback(reqKeysU32, reqPrioU32, touchBitsU32 = null, maxRequests = 32) {
    // 1. Apply resident touch bits so active pages are never evicted by LRU
    if (touchBitsU32) {
      const words = Math.min(touchBitsU32.length, Math.ceil(this._nextFreeSlot / 32));
      for (let w = 0; w < words; w++) {
        let mask = touchBitsU32[w] >>> 0;
        if (mask === 0) continue;
        const base = w * 32;
        while (mask !== 0) {
          const lsb = mask & -mask;
          const bit = 31 - Math.clz32(lsb);
          mask ^= lsb;
          const rec = this._slotToPage.get(base + bit);
          if (rec && rec.resident) rec.lastTouchTick = this.tick;
        }
      }
    }

    // 2. Scan 4096-slot priority hash table
    const bestByKey = new Map();
    const len = Math.min(reqKeysU32?.length ?? 0, reqPrioU32?.length ?? 0, DAG_FEEDBACK_SLOTS);
    for (let i = 0; i < len; i++) {
      const key = reqKeysU32[i] >>> 0;
      if (key === 0) continue;
      const decoded = decodeDagPageKey(key);
      if (!decoded) continue;

      let rec = this.getPageRecord(decoded.assetId, decoded.localPageId);
      if (!rec || rec.resident) continue;

      // Walk up ancestors if a parent isn't resident yet so downloads strictly respect parent-before-child!
      while (rec.parentGlobalSlot !== DAG_NO_FINER_PAGE) {
        const p = this._slotToPage.get(rec.parentGlobalSlot);
        if (!p || p.resident) break;
        rec = p;
      }

      const effKey = encodeDagPageKey(rec.assetId, rec.localPageId);
      if (this._inFlight.has(effKey)) continue;

      const prio = decodeDagPriority(reqPrioU32[i]);
      const prev = bestByKey.get(effKey);
      if (!prev || prio.errQ > prev.errQ) {
        bestByKey.set(effKey, {
          key: effKey,
          assetId: rec.assetId,
          localPageId: rec.localPageId,
          globalSlot: rec.globalSlot,
          errPx: prio.errPx,
          errQ: prio.errQ,
        });
      }
    }

    const sorted = Array.from(bestByKey.values()).sort((a, b) => b.errQ - a.errQ);
    const selected = sorted.slice(0, maxRequests);
    for (let i = 0; i < selected.length; i++) {
      this._inFlight.add(selected[i].key);
    }
    return selected;
  }

  uploadDirtyPageTable() {
    if (!this.queue || !this.pageTableBuf || !this.pageTableDirty) return false;
    const uploadWords = Math.max(4, this._nextFreeSlot * DAG_PAGE_ENTRY_WORDS);
    this.queue.writeBuffer(this.pageTableBuf, 0, this.pageTableU32, 0, uploadWords);
    this.pageTableDirty = false;
    return true;
  }

  encodeResetFeedback(encoder) {
    if (this._disposed || !this.reqKeysBuf) return false;
    encoder.clearBuffer(this.reqKeysBuf);
    encoder.clearBuffer(this.reqPrioBuf);
    encoder.clearBuffer(this.touchBitsBuf);
    return true;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    for (let s = 0; s < this.geomSlabs.length; s++) {
      this.geomSlabs[s]?.destroy?.();
      this.geomSlabs[s] = null;
    }
    this.pageTableBuf?.destroy?.();
    this.reqKeysBuf?.destroy?.();
    this.reqPrioBuf?.destroy?.();
    this.touchBitsBuf?.destroy?.();
    this.pageTableBuf = null;
    this.reqKeysBuf = null;
    this.reqPrioBuf = null;
    this.touchBitsBuf = null;
  }
}

// ============================================================================
// WebGPU 1.0 + Naga 31.0.1 WGSL Modules: Residency-Gated Cut, Feedback & Dual-Slab Pull
// ============================================================================

/**
 * Drop-in WGSL include implementing:
 *  - `GpuPageEntry` (`16 B` dual-slab residency descriptor)
 *  - `32 KiB` open-addressed GPU priority feedback hash table (`atomicCompareExchangeWeak` + `atomicMax`)
 *  - `dagEvalCrackFreeCut()`: guaranteed crack-free residency-gated DAG cut invariant
 * Expects caller to bind:
 *  - `gpuPageTable: array<GpuPageEntry>`
 *  - `pageTouchBits: array<atomic<u32>>`
 *  - `dagReqKeys: array<atomic<u32>>` (4096 u32)
 *  - `dagReqPrio: array<atomic<u32>>` (4096 u32)
 */
export const DAG_RESIDENCY_INCLUDE_WGSL = `
struct GpuPageEntry {
  slabAndFlags: u32, // bit 0: resident, bit 1: slabIdx (0|1), bits 2..31: lruTick
  clBaseWord: u32,
  vxBaseWord: u32,
  trBaseWord: u32,
};

const DAG_FEEDBACK_MASK: u32 = ${DAG_FEEDBACK_SLOTS - 1}u;
const DAG_NO_FINER_PAGE: u32 = 0xffffffffu;

fn dagIsPageResident(pageSlot: u32) -> bool {
  if (pageSlot >= arrayLength(&gpuPageTable)) { return false; }
  return (gpuPageTable[pageSlot].slabAndFlags & 1u) != 0u;
}

fn dagPageSlabIdx(pageSlot: u32) -> u32 {
  return (gpuPageTable[pageSlot].slabAndFlags >> 1u) & 1u;
}

fn dagTouchResidentPage(pageSlot: u32) {
  let w = pageSlot >> 5u;
  if (w < arrayLength(&pageTouchBits)) {
    atomicOr(&pageTouchBits[w], 1u << (pageSlot & 31u));
  }
}

fn dagEncodePageKey(assetId: u32, localPageId: u32) -> u32 {
  let a = assetId & 0xfffu;
  let p = (localPageId + 1u) & 0xfffffu;
  return (a << 20u) | max(p, 1u);
}

fn dagRequestVirtualPage(assetId: u32, localPageId: u32, errPx: f32) {
  let key = dagEncodePageKey(assetId, localPageId);
  let errQ = u32(clamp(round(max(errPx, 0.0) * 16.0), 1.0, 1048575.0));
  let prio = (errQ << 12u) | (localPageId & 0xfffu);
  var h = key * 2654435761u;
  h = (h ^ (h >> 16u)) & DAG_FEEDBACK_MASK;

  for (var probe: u32 = 0u; probe < ${DAG_FEEDBACK_MAX_PROBES}u; probe++) {
    let slot = (h + probe) & DAG_FEEDBACK_MASK;
    let res = atomicCompareExchangeWeak(&dagReqKeys[slot], 0u, key);
    if (res.exchanged || res.old_value == key) {
      atomicMax(&dagReqPrio[slot], prio);
      return;
    }
  }
}

fn dagEvalCrackFreeCut(
  assetId: u32,
  selfPageSlot: u32,
  finerGroupPageSlot: u32,
  finerLocalPageId: u32,
  selfPx: f32,
  parentPx: f32,
  threshPx: f32,
) -> bool {
  if (!dagIsPageResident(selfPageSlot)) {
    return false;
  }
  dagTouchResidentPage(selfPageSlot);

  let wantRefine = selfPx > threshPx;
  var childRes = false;
  if (wantRefine && finerGroupPageSlot != DAG_NO_FINER_PAGE) {
    childRes = dagIsPageResident(finerGroupPageSlot);
    if (!childRes) {
      dagRequestVirtualPage(assetId, finerLocalPageId, selfPx);
    }
  }
  return (parentPx > threshPx) && (!wantRefine || !childRes);
}
`;

/**
 * Standalone GPU DAG Residency-Gated Cut & Priority Feedback Compute Shader.
 * Storage buffers: 7 (<= 8), Textures: 0, LDS: 0 B.
 */
export const DAG_FEEDBACK_WGSL = `
struct DagClusterEval {
  bounds: vec4f,         // xyz=worldCenter, w=worldRadius
  parentBounds: vec4f,   // xyz=parentCenter, w=parentRadius
  errors: vec4f,         // x=selfError, y=parentError, z=errScale, w=0
  pageMeta: vec4u,       // x=assetId, y=selfPageSlot, z=finerGroupPageSlot, w=finerLocalPageId
};

struct DagCutUniforms {
  camPosProjScale: vec4f, // xyz=camPos, w=projScale
  params: vec4f,          // x=threshPx, y=isOrtho, z=0, w=0
  counts: vec4u,          // x=clusterCount, y=maxVisOut, z=0, w=0
};

struct DagDrawMeta {
  visibleCount: atomic<u32>,
  overflowCount: atomic<u32>,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> u_dag: DagCutUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<DagClusterEval>;
@group(0) @binding(2) var<storage, read> gpuPageTable: array<GpuPageEntry>;
@group(0) @binding(3) var<storage, read_write> pageTouchBits: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> dagReqKeys: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> dagReqPrio: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> visClusterOut: array<u32>;
@group(0) @binding(7) var<storage, read_write> dagMeta: DagDrawMeta;

${DAG_RESIDENCY_INCLUDE_WGSL}

fn dagProjError(err: f32, center: vec3f, radius: f32, errScale: f32) -> f32 {
  if (err >= 1e20) { return 1e30; }
  let dist = length(center - u_dag.camPosProjScale.xyz);
  let denom = select(max(dist - radius, 0.05), 1.0, u_dag.params.y > 0.5);
  return ((err * errScale) / denom) * u_dag.camPosProjScale.w;
}

@compute @workgroup_size(64, 1, 1)
fn cs_dag_reset_feedback(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < ${DAG_FEEDBACK_SLOTS}u) {
    atomicStore(&dagReqKeys[gid.x], 0u);
    atomicStore(&dagReqPrio[gid.x], 0u);
  }
  if (gid.x == 0u) {
    atomicStore(&dagMeta.visibleCount, 0u);
    atomicStore(&dagMeta.overflowCount, 0u);
  }
}

@compute @workgroup_size(64, 1, 1)
fn cs_dag_evaluate_residency_cut(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(num_workgroups) nwg: vec3u,
) {
  let idx = gid.y * (nwg.x * 64u) + gid.x;
  if (idx >= u_dag.counts.x) { return; }

  let c = clusters[idx];
  let selfPx = dagProjError(c.errors.x, c.bounds.xyz, c.bounds.w, c.errors.z);
  let parentPx = dagProjError(c.errors.y, c.parentBounds.xyz, c.parentBounds.w, c.errors.z);

  if (dagEvalCrackFreeCut(
    c.pageMeta.x,
    c.pageMeta.y,
    c.pageMeta.z,
    c.pageMeta.w,
    selfPx,
    parentPx,
    u_dag.params.x,
  )) {
    let slot = atomicAdd(&dagMeta.visibleCount, 1u);
    if (slot < u_dag.counts.y) {
      visClusterOut[slot] = idx;
    } else {
      atomicAdd(&dagMeta.overflowCount, 1u);
    }
  }
}
`;

/**
 * Dual-Slab Quantized Vertex Pulling Helper (`geomSlab0` + `geomSlab1`) for strict
 * 8-storage-buffer baseline WebGPU 1.0 VISBUF_RESOLVE (`5 G0 + 3 G1 = 8 <= 8`).
 */
export const DAG_DUAL_SLAB_PULL_INCLUDE_WGSL = `
fn dagReadSlabWord(slabIdx: u32, wordIdx: u32) -> u32 {
  if (slabIdx == 0u) {
    return geomSlab0[wordIdx];
  }
  return geomSlab1[wordIdx];
}

fn dagReadQuantPos(slabIdx: u32, vxBaseWord: u32, localVertIdx: u32, bMin: vec3f, bExt: f32) -> vec3f {
  let o = vxBaseWord + localVertIdx * 4u;
  let w0 = dagReadSlabWord(slabIdx, o);
  let w1 = dagReadSlabWord(slabIdx, o + 1u);
  let sc = bExt * (1.0 / 65535.0);
  return bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
}
`;
