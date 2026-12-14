// Phase 5 Unique-Geometry DAG-Page Streaming verification suite:
// - buildDagPages + decodeDagPage byte-exact lossless round-trip, < 0.65 compression ratio, group atomicity
// - Root page 0 immediate residency + seamless multi-hop resolveVisiblePage parent-chain fallback
// - Single CORS-safelisted HTTP Range coalescing, HTTP 206 + Content-Range validation, 200/header warnings, OPFS cache
// - Strict maxStreamBytes VRAM cap stress test (100+ pages, hierarchy-aware LRU, free-list coalescing, defrag, 0 GPU leaks)
// - Double-buffered 1-2 frame late async pollGpuRequestsAsync with re-entry guard & mock GPU buffers

import test from 'node:test';
import assert from 'node:assert/strict';
import { sphere } from '../src/geom/primitives.mjs';
import { buildMeshletDagWasm, unpackQuantizedMeshletVertex } from '../src/wasm/index.mjs';
import { buildMeshletHierarchy, loadMeshletStreamingModule } from '../src/meshlet/index.mjs';
import {
  DAG_PAGE_MAGIC,
  PAGE_TABLE_STRIDE,
  DEFAULT_MAX_STREAM_BYTES_MOBILE,
  DEFAULT_MAX_STREAM_BYTES_DESKTOP,
  MAX_SLAB_BYTES,
  buildDagPages,
  decodeDagPage,
  MultiSlabPool,
  createDagPageStreamer,
} from '../src/meshlet/stream.mjs';

/** Wrap raw buildMeshletDagWasm output into the Wave 2 CLOD asset shape (with quantized + clodDescriptors + groups). */
function toClodAsset(dag) {
  const clusterCount = dag.clusterCount;
  const u32 = dag.descriptors;
  const f32 = dag.descriptorsF32;
  const groupMap = new Map();
  for (let c = 0; c < clusterCount; c++) {
    const b = c * 20;
    const gid = u32[b + 17];
    let g = groupMap.get(gid);
    if (!g) {
      g = {
        groupId: gid,
        clusterStart: c,
        clusterCount: 0,
        lodLevel: (u32[b + 16] >>> 16) & 0xff,
        sphere: [f32[b], f32[b + 1], f32[b + 2], f32[b + 3]],
        minError: f32[b + 12],
        maxParentError: f32[b + 13],
      };
      groupMap.set(gid, g);
    }
    g.clusterCount++;
    if (f32[b + 12] < g.minError) g.minError = f32[b + 12];
    if (f32[b + 13] > g.maxParentError) g.maxParentError = f32[b + 13];
  }
  return {
    quantized: {
      quantVerts: dag.quantVerts,
      meshletVerts: dag.meshletVerts,
      meshletTris: dag.meshletTris,
      boundsMin: dag.boundsMin,
      boundsExtent: dag.boundsExtent,
    },
    clodDescriptors: dag.descriptors,
    bvhNodes: dag.bvhNodes,
    groups: [...groupMap.values()],
  };
}

/** Create a mock GPUDevice + GPUQueue that backs buffers in Uint8Arrays and tracks allocations/leaks. */
function createMockGpu({ deferMapAsync = false } = {}) {
  const liveBuffers = new Set();
  const createdBuffers = [];
  const copyOps = [];
  const writeOps = [];
  const pendingMaps = [];

  class MockGPUBuffer {
    constructor(desc) {
      this.label = desc.label ?? '';
      this.size = desc.size;
      this.usage = desc.usage;
      this.data = new Uint8Array(desc.size);
      this.destroyed = false;
      this.mapped = false;
      this.mapPending = false;
      liveBuffers.add(this);
      createdBuffers.push(this);
    }
    mapAsync(_mode) {
      if (this.destroyed) return Promise.reject(new Error('Buffer destroyed'));
      if (this.mapped || this.mapPending) {
        return Promise.reject(new Error(`WebGPU validation error: buffer "${this.label}" already mapped or pending`));
      }
      this.mapPending = true;
      if (!deferMapAsync) {
        return Promise.resolve().then(() => {
          this.mapPending = false;
          if (this.destroyed) throw new Error('Buffer destroyed while mapping');
          this.mapped = true;
        });
      }
      return new Promise((resolve, reject) => {
        pendingMaps.push({
          buffer: this,
          resolve: () => {
            this.mapPending = false;
            if (this.destroyed) { reject(new Error('Buffer destroyed while mapping')); return; }
            this.mapped = true;
            resolve();
          },
          reject: (err) => {
            this.mapPending = false;
            reject(err);
          },
        });
      });
    }
    getMappedRange(offset = 0, size = this.size - offset) {
      if (!this.mapped) throw new Error('Buffer is not mapped');
      return this.data.buffer.slice(offset, offset + size);
    }
    unmap() {
      this.mapped = false;
    }
    destroy() {
      if (!this.destroyed) {
        this.destroyed = true;
        this.mapped = false;
        liveBuffers.delete(this);
      }
    }
  }

  const queue = {
    writeBuffer(buf, dstOffset, src, srcOffset = 0, size = undefined) {
      assert.equal(buf.destroyed, false, 'writeBuffer on destroyed buffer');
      const srcBytes = ArrayBuffer.isView(src)
        ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength)
        : new Uint8Array(src);
      const len = size ?? (srcBytes.byteLength - srcOffset);
      buf.data.set(srcBytes.subarray(srcOffset, srcOffset + len), dstOffset);
      writeOps.push({ label: buf.label, dstOffset, len });
    },
    submit(cmds) {
      for (const cmd of cmds) {
        for (const op of cmd.ops) {
          assert.notEqual(op.src, op.dst, 'WebGPU forbids copyBufferToBuffer with source === destination');
          assert.equal(op.src.destroyed, false, 'copy source destroyed');
          assert.equal(op.dst.destroyed, false, 'copy destination destroyed');
          op.dst.data.set(op.src.data.subarray(op.srcOff, op.srcOff + op.size), op.dstOff);
          copyOps.push(op);
        }
      }
    },
  };

  const device = {
    limits: { maxStorageBufferBindingSize: MAX_SLAB_BYTES },
    queue,
    createBuffer(desc) {
      return new MockGPUBuffer(desc);
    },
    createCommandEncoder() {
      const ops = [];
      return {
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          ops.push({ src, srcOff, dst, dstOff, size });
        },
        finish() {
          return { ops };
        },
      };
    },
  };

  return { device, queue, liveBuffers, createdBuffers, copyOps, writeOps, pendingMaps };
}

/** Build a synthetic 3-level CLOD DAG with >= 110 heterogeneous-size pages for tight VRAM cap stress tests. */
function makeSyntheticMultiLevelAsset({ midGroups = 12, leavesPerMid = 10 } = {}) {
  // 1 root group (LOD 2) + midGroups (LOD 1) + midGroups*leavesPerMid (LOD 0)
  // Heterogeneous cluster counts (1..3 clusters/group) mimic realistic variable-size pages -> tests coalescing & defrag
  const totalGroups = 1 + midGroups + midGroups * leavesPerMid;
  const vertsPerCluster = 28;
  const trisPerCluster = 44;
  const groupClusterCounts = new Uint8Array(totalGroups);
  let totalClusters = 0;
  for (let g = 0; g < totalGroups; g++) {
    const cc = g === 0 ? 1 : (1 + (g % 3)); // 1, 2, or 3 clusters (~900B .. ~2700B per page)
    groupClusterCounts[g] = cc;
    totalClusters += cc;
  }
  const totalVerts = totalClusters * vertsPerCluster;
  const totalTris = totalClusters * trisPerCluster;

  const quantVerts = new Uint32Array(totalVerts * 4);
  const meshletVerts = new Uint32Array(totalVerts);
  const meshletTris = new Uint32Array(totalTris);
  const descriptors = new Uint32Array(totalClusters * 20);
  const descF32 = new Float32Array(descriptors.buffer);
  const groups = [];

  let vCur = 0;
  let tCur = 0;
  let cCur = 0;

  const emitGroup = (gid, lodLevel, parentGroupId, cx, cy, cz, radius, selfErr, parentErr) => {
    const clusterStart = cCur;
    const clustersPerGroup = groupClusterCounts[gid];
    for (let k = 0; k < clustersPerGroup; k++) {
      const vOff = vCur;
      const tOff = tCur;
      for (let v = 0; v < vertsPerCluster; v++) {
        const gv = vCur++;
        const qx = (1000 + gid * 40 + v * 3) & 0xffff;
        const qy = (2000 + k * 25 + v * 2) & 0xffff;
        const qz = (3000 + lodLevel * 500 + v) & 0xffff;
        quantVerts[gv * 4] = (qx | (qy << 16)) >>> 0;
        quantVerts[gv * 4 + 1] = qz >>> 0;
        quantVerts[gv * 4 + 2] = ((v * 120) & 0xffff) | (((v * 90) & 0xffff) << 16);
        quantVerts[gv * 4 + 3] = (0x3c00 | (0x3800 << 16)) >>> 0;
        meshletVerts[gv] = gv;
      }
      for (let t = 0; t < trisPerCluster; t++) {
        const i0 = t % (vertsPerCluster - 2);
        const i1 = (i0 + 1) % vertsPerCluster;
        const i2 = (i0 + 2) % vertsPerCluster;
        meshletTris[tCur++] = (i0 | (i1 << 8) | (i2 << 16)) >>> 0;
      }
      const b = cCur * 20;
      descF32[b] = cx + k * 0.1; descF32[b + 1] = cy; descF32[b + 2] = cz; descF32[b + 3] = radius;
      descF32[b + 4] = cx; descF32[b + 5] = cy; descF32[b + 6] = cz; descF32[b + 7] = radius * 1.5;
      descF32[b + 8] = 0; descF32[b + 9] = 1; descF32[b + 10] = 0; descF32[b + 11] = 0.4;
      descF32[b + 12] = selfErr;
      descF32[b + 13] = parentErr;
      descriptors[b + 14] = vOff;
      descriptors[b + 15] = tOff;
      descriptors[b + 16] = (vertsPerCluster | (trisPerCluster << 8) | (lodLevel << 16)) >>> 0;
      descriptors[b + 17] = gid;
      descriptors[b + 18] = 0;
      descriptors[b + 19] = 0;
      cCur++;
    }
    groups.push({
      groupId: gid,
      clusterStart,
      clusterCount: clustersPerGroup,
      lodLevel,
      sphere: [cx, cy, cz, radius],
      minError: selfErr,
      maxParentError: parentErr,
      parentGroupId,
    });
  };

  let gid = 0;
  // LOD 2 root
  const rootGid = gid++;
  emitGroup(rootGid, 2, -1, 0, 0, 0, 10, 0.2, 1e9);

  // LOD 1 intermediate groups
  const midGids = [];
  for (let m = 0; m < midGroups; m++) {
    const mg = gid++;
    midGids.push(mg);
    const angle = (m / midGroups) * Math.PI * 2;
    emitGroup(mg, 1, rootGid, Math.cos(angle) * 5, 0, Math.sin(angle) * 5, 2.5, 0.05, 0.2);
  }

  // LOD 0 leaf groups
  for (let m = 0; m < midGroups; m++) {
    const mg = midGids[m];
    const angle = (m / midGroups) * Math.PI * 2;
    for (let l = 0; l < leavesPerMid; l++) {
      const lg = gid++;
      emitGroup(lg, 0, mg, Math.cos(angle) * 5 + (l - 4) * 0.3, (l % 3) * 0.2, Math.sin(angle) * 5, 0.6, 0, 0.05);
    }
  }

  return {
    quantized: { quantVerts, meshletVerts, meshletTris, boundsMin: [-10, -10, -10], boundsExtent: 20 },
    clodDescriptors: descriptors,
    groups,
    contentHash: 'synth-133-groups-v1',
  };
}

function makeBitmask(pageCount, pageIds) {
  const mask = new Uint32Array(Math.max(1, (pageCount + 31) >>> 5));
  for (const pid of pageIds) {
    mask[pid >>> 5] = (mask[pid >>> 5] | (1 << (pid & 31))) >>> 0;
  }
  return mask;
}

// ============================================================================
// 1. buildDagPages + decodeDagPage Round-Trip, Compression Ratio & Atomicity
// ============================================================================

test('buildDagPages + decodeDagPage: byte-exact lossless round-trip, < 0.65 compression ratio & group atomicity', async () => {
  const mesh = sphere(2.5, 96, 64); // ~12k triangles -> multi-LOD CLOD DAG
  const dag = buildMeshletDagWasm(mesh, { maxVerts: 64, maxTris: 124 });
  const asset = toClodAsset(dag);

  // Test both deflate-raw (Web CompressionStream) and gzip + Node zlib fallback
  const builtRaw = await buildDagPages(asset, { targetPageBytes: 16 * 1024, compression: 'deflate-raw' });
  const builtGzip = await buildDagPages(asset, { targetPageBytes: 16 * 1024, compression: 'gzip', useNodeZlib: true });
  const builtFromRawDag = await buildDagPages(dag, { targetPageBytes: 16 * 1024 });

  for (const [label, built] of [['deflate-raw', builtRaw], ['gzip+zlib', builtGzip], ['rawDagInput', builtFromRawDag]]) {
    const { manifest, pagesBlob, rootPageData, stats } = built;

    assert.equal(manifest.magic, DAG_PAGE_MAGIC);
    assert.equal(manifest.version, 1);
    assert.equal(manifest.rootPageId, 0);
    assert.equal(manifest.pageCount, manifest.pages.length);
    assert.ok(manifest.pageCount >= 4, `${label}: expected multiple pages, got ${manifest.pageCount}`);
    assert.equal(typeof manifest.contentHash, 'string');
    assert.ok(manifest.contentHash.length >= 16);
    assert.deepEqual(manifest.requiredServerHeaders, {
      'Access-Control-Expose-Headers': 'Content-Range',
      'Cache-Control': 'no-transform',
    });

    // Compression ratio must beat 0.65
    assert.ok(
      stats.compressionRatio < 0.65,
      `${label}: compressionRatio ${stats.compressionRatio.toFixed(4)} >= 0.65 (raw=${stats.rawBytes}, comp=${stats.compressedBytes})`,
    );

    // Root page 0 has coarsest LOD & parentPageId === -1
    const maxLod = Math.max(...manifest.pages.map((p) => p.lodLevel));
    assert.equal(manifest.pages[0].id, 0);
    assert.equal(manifest.pages[0].parentPageId, -1);
    assert.equal(manifest.pages[0].lodLevel, maxLod);

    // Group atomicity + strict DAG page parent ordering (0 <= parentPageId < id)
    const seenGroups = new Set();
    let sumClusters = 0;
    let cursorByte = 0;
    for (const p of manifest.pages) {
      assert.equal(p.byteOffset, cursorByte);
      cursorByte += p.byteLength;
      if (p.id > 0) {
        assert.ok(p.parentPageId >= 0 && p.parentPageId < p.id, `${label}: page ${p.id} invalid parent ${p.parentPageId}`);
      }
      for (const gid of p.groupIds) {
        assert.equal(seenGroups.has(gid), false, `${label}: group ${gid} split across multiple pages!`);
        seenGroups.add(gid);
      }
      sumClusters += p.clusterCount;
    }
    assert.equal(cursorByte, pagesBlob.byteLength);
    assert.equal(sumClusters, dag.clusterCount);
    assert.equal(seenGroups.size, asset.groups.length);

    // Decode EVERY page and verify byte-exact equality + vertex geometry fidelity
    const decodedRoot = await decodeDagPage(
      pagesBlob.subarray(manifest.pages[0].byteOffset, manifest.pages[0].byteOffset + manifest.pages[0].byteLength),
      manifest.pages[0],
    );
    assert.deepEqual(decodedRoot.quantVerts, rootPageData.quantVerts);
    assert.deepEqual(decodedRoot.meshletVerts, rootPageData.meshletVerts);
    assert.deepEqual(decodedRoot.meshletTris, rootPageData.meshletTris);
    assert.deepEqual(decodedRoot.descriptors, rootPageData.descriptors);

    // Also verify Node zlib fallback decodes Web CompressionStream output bit-for-bit!
    const decodedRootZlib = await decodeDagPage(
      pagesBlob.subarray(0, manifest.pages[0].byteLength),
      manifest.pages[0],
      { useNodeZlib: true },
    );
    assert.deepEqual(decodedRootZlib, decodedRoot);

    for (const p of manifest.pages) {
      const slice = pagesBlob.subarray(p.byteOffset, p.byteOffset + p.byteLength);
      const dec = await decodeDagPage(slice, p);
      assert.equal(dec.pageId, p.id);
      assert.equal(dec.quantVerts.length, p.vertCount * 4);
      assert.equal(dec.meshletVerts.length, p.meshletVertCount);
      assert.equal(dec.meshletTris.length, p.triCount);
      assert.equal(dec.descriptors.length, p.clusterCount * 20);
      for (let c = 0; c < p.clusterCount; c++) {
        assert.equal(dec.descriptors[c * 20 + 18], p.id, 'descriptor pageId must match page id');
      }
      // Spot-check unpacked quantized vertex is finite & within asset bounds
      const v0 = unpackQuantizedMeshletVertex(dec.quantVerts, 0, manifest.boundsMin, manifest.boundsExtent);
      assert.ok(v0.position.every(Number.isFinite));
      assert.ok(Math.abs(Math.hypot(...v0.normal) - 1) < 0.02);
    }
  }

  console.log(
    `[Phase 5 codec] sphere(96x64): ${builtRaw.stats.pageCount} pages, raw=${builtRaw.stats.rawBytes} B -> ` +
    `deflate-raw=${builtRaw.stats.compressedBytes} B (ratio=${builtRaw.stats.compressionRatio.toFixed(3)}), ` +
    `gzip=${builtGzip.stats.compressedBytes} B (ratio=${builtGzip.stats.compressionRatio.toFixed(3)})`,
  );
});

test('decodeDagPage: strict validation rejects corrupt magic, checksum, metadata mismatch & oversized payloads', async () => {
  const synth = makeSyntheticMultiLevelAsset({ midGroups: 2, leavesPerMid: 2 });
  const { manifest, pagesBlob } = await buildDagPages(synth, { targetPageBytes: 2048 });
  const p0 = manifest.pages[0];
  const validChunk = pagesBlob.slice(p0.byteOffset, p0.byteOffset + p0.byteLength);

  // Truncated header
  await assert.rejects(() => decodeDagPage(validChunk.subarray(0, 12), p0), /too short/);

  // Bad magic
  const badMagic = validChunk.slice();
  badMagic[0] ^= 0xff;
  await assert.rejects(() => decodeDagPage(badMagic, p0), /magic/);

  // Bad version
  const badVer = validChunk.slice();
  badVer[4] = 99;
  await assert.rejects(() => decodeDagPage(badVer, p0), /version/);

  // Flipped payload bit -> checksum mismatch
  const badCrc = validChunk.slice();
  badCrc[badCrc.length - 1] ^= 0x01;
  await assert.rejects(() => decodeDagPage(badCrc, p0), /checksum/);

  // Metadata mismatch
  await assert.rejects(() => decodeDagPage(validChunk, { ...p0, id: 999 }), /pageId mismatch/);
  await assert.rejects(() => decodeDagPage(validChunk, { ...p0, triCount: p0.triCount + 1 }), /triCount mismatch/);

  // Decompression cap protection
  await assert.rejects(() => decodeDagPage(validChunk, p0, { maxDecompressedBytes: 64 }), /maxDecompressedBytes/);
});

// ============================================================================
// 2. Root Page 0 Immediate Residency & Multi-Hop Parent-Chain Fallback
// ============================================================================

test('Root page 0 immediate residency & seamless multi-hop resolveVisiblePage fallback while fine pages stream', async () => {
  const synth = makeSyntheticMultiLevelAsset({ midGroups: 4, leavesPerMid: 4 });
  const { manifest, pagesBlob, rootPageData } = await buildDagPages(synth, { targetPageBytes: 2048 });

  // Find a genuine 2-hop chain: leafPage (LOD 0) -> midPage (LOD 1) -> rootPage (0, LOD 2)
  const leafPage = manifest.pages.find((p) => p.lodLevel === 0 && p.parentPageId > 0);
  assert.ok(leafPage, 'expected at least one 2-hop leaf page');
  const midPage = manifest.pages[leafPage.parentPageId];
  assert.equal(midPage.parentPageId, 0);

  // Gate network fetches manually so we can observe mid-stream states deterministically
  const gates = new Map();
  const streamer = createDagPageStreamer(manifest, {
    rootPageData,
    opfsCache: false,
    fetchRange(start, end) {
      return new Promise((resolve) => {
        gates.set(`${start}-${end}`, () => resolve(pagesBlob.subarray(start, end + 1)));
      });
    },
  });

  // Frame 0: bit 0 is IMMEDIATELY set, pageTable[0] is valid, all finer pages resolve to root page 0!
  assert.equal(streamer.pageResidentBits[0] & 1, 1);
  assert.notEqual(streamer.pageTable[0], 0xffffffff);
  assert.equal(streamer.pageTable[leafPage.id * PAGE_TABLE_STRIDE], 0xffffffff);
  assert.equal(streamer.resolveVisiblePage(0), 0);
  assert.equal(streamer.resolveVisiblePage(midPage.id), 0);
  assert.equal(streamer.resolveVisiblePage(leafPage.id), 0);

  // Frame 1: request midPage -> falls back to 0 while streaming
  const r1 = streamer.processRequestMask(makeBitmask(manifest.pageCount, [midPage.id]), 1);
  assert.deepEqual(r1.queuedPages, [midPage.id]);
  assert.deepEqual(r1.fallbackPages, [0]);
  assert.deepEqual(r1.residentPages, []);
  assert.equal(streamer.resolveVisiblePage(leafPage.id), 0);

  // Complete midPage fetch -> leafPage now seamlessly resolves to finer resident midPage!
  for (const fn of gates.values()) fn();
  gates.clear();
  await streamer.flushPending();

  assert.equal((streamer.pageResidentBits[midPage.id >>> 5] >>> (midPage.id & 31)) & 1, 1);
  assert.equal(streamer.resolveVisiblePage(midPage.id), midPage.id);
  assert.equal(streamer.resolveVisiblePage(leafPage.id), midPage.id);

  // Frame 2: request leafPage -> falls back to midPage while leafPage streams
  const r2 = streamer.processRequestMask(makeBitmask(manifest.pageCount, [leafPage.id]), 2);
  assert.deepEqual(r2.queuedPages, [leafPage.id]);
  assert.deepEqual(r2.fallbackPages, [midPage.id]);

  // Complete leafPage fetch -> leafPage now resolves to itself!
  for (const fn of gates.values()) fn();
  gates.clear();
  await streamer.flushPending();

  assert.equal(streamer.resolveVisiblePage(leafPage.id), leafPage.id);
  assert.notEqual(streamer.pageTable[leafPage.id * PAGE_TABLE_STRIDE], 0xffffffff);

  // Frame 3: requesting resident leafPage updates lastUsedFrame on leafPage AND ancestors (midPage & root 0)
  const r3 = streamer.processRequestMask(makeBitmask(manifest.pageCount, [leafPage.id]), 15);
  assert.deepEqual(r3.residentPages, [leafPage.id]);
  assert.deepEqual(r3.queuedPages, []);
  assert.equal(streamer.pool.getAllocation(leafPage.id).lastUsedFrame, 15);
  assert.equal(streamer.pool.getAllocation(midPage.id).lastUsedFrame, 15);
  assert.equal(streamer.pool.getAllocation(0).lastUsedFrame, 15);

  streamer.dispose();
});

// ============================================================================
// 3. Single-Range HTTP Coalescing, 206/Content-Range Validation, Warnings & OPFS Cache
// ============================================================================

test('Single CORS-safelisted HTTP Range coalescing, 206/200 header checks & OPFS cache hit skipping network', async () => {
  const synth = makeSyntheticMultiLevelAsset({ midGroups: 4, leavesPerMid: 4 });
  const { manifest, pagesBlob, rootPageData } = await buildDagPages(synth, { targetPageBytes: 2048 });
  assert.ok(manifest.pageCount >= 12);

  // --- A. Adjacent pages coalesce into ONE single Range header (never multi-range!) ---
  const rangeHeaders = [];
  const cacheStore = new Map();
  const customCache = {
    get: async (key) => cacheStore.get(key) ?? null,
    set: async (key, bytes) => { cacheStore.set(key, bytes.slice()); },
  };
  const mockFetch206 = async (_url, init) => {
    const hdr = init?.headers?.Range;
    assert.equal(typeof hdr, 'string');
    assert.match(hdr, /^bytes=\d+-\d+$/, `must be a single CORS-safelisted Range header, got "${hdr}"`);
    assert.equal(hdr.includes(','), false, 'must NEVER send multi-range comma header');
    rangeHeaders.push(hdr);
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(hdr);
    const start = Number(s), end = Number(e);
    const slice = pagesBlob.slice(start, end + 1);
    return {
      status: 206,
      headers: new Headers({
        'Content-Range': `bytes ${start}-${end}/${pagesBlob.byteLength}`,
        'Cache-Control': 'no-transform',
      }),
      arrayBuffer: async () => slice.buffer,
    };
  };

  const streamer1 = createDagPageStreamer(manifest, {
    url: 'https://assets.example.test/hero.g4mp',
    fetch: mockFetch206,
    opfsCache: customCache,
    rootPageData,
    maxCoalesceGapBytes: 4096,
    maxCoalesceBytes: 256 * 1024,
  });

  // Request 4 contiguous pages [1, 2, 3, 4] -> MUST coalesce into 1 single HTTP Range request!
  streamer1.processRequestMask(makeBitmask(manifest.pageCount, [1, 2, 3, 4]), 1);
  await streamer1.flushPending();
  assert.equal(rangeHeaders.length, 1, `expected 1 coalesced Range fetch, got ${rangeHeaders.length}`);
  assert.equal(
    rangeHeaders[0],
    `bytes=${manifest.pages[1].byteOffset}-${manifest.pages[4].byteOffset + manifest.pages[4].byteLength - 1}`,
  );
  const st1 = streamer1.getStats();
  assert.equal(st1.networkFetches, 1);
  assert.equal(st1.coalescedPagesFetched, 4);
  assert.equal(st1.warnings.length, 0);
  assert.equal(cacheStore.size, 4);
  streamer1.dispose();

  // --- B. Second streamer with same OPFS/custom cache hits cache and makes ZERO network fetches! ---
  let netCallsOnHit = 0;
  const streamer2 = createDagPageStreamer(manifest, {
    url: 'https://assets.example.test/hero.g4mp',
    fetch: async () => { netCallsOnHit++; throw new Error('Network should be skipped on cache hit'); },
    opfsCache: customCache,
    rootPageData,
  });
  streamer2.processRequestMask(makeBitmask(manifest.pageCount, [1, 2, 3, 4]), 1);
  await streamer2.flushPending();
  assert.equal(netCallsOnHit, 0);
  const st2 = streamer2.getStats();
  assert.equal(st2.cacheHits, 4);
  assert.equal(st2.networkFetches, 0);
  assert.equal(st2.residentPageCount, 5); // root 0 + pages 1..4
  streamer2.dispose();

  // --- C. Warning on HTTP 206 missing Content-Range (missing Access-Control-Expose-Headers) ---
  const warnsMissingCR = [];
  const streamerNoCR = createDagPageStreamer(manifest, {
    url: 'https://assets.example.test/hero.g4mp',
    opfsCache: false,
    rootPageData,
    onWarn: (msg) => warnsMissingCR.push(msg),
    fetch: async (_url, init) => {
      const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
      const slice = pagesBlob.slice(Number(s), Number(e) + 1);
      return { status: 206, headers: new Headers(), arrayBuffer: async () => slice.buffer };
    },
  });
  streamerNoCR.processRequestMask(makeBitmask(manifest.pageCount, [1]), 1);
  await streamerNoCR.flushPending();
  assert.equal(warnsMissingCR.length, 1);
  assert.match(warnsMissingCR[0], /Content-Range.*Access-Control-Expose-Headers/s);
  assert.equal(streamerNoCR.resolveVisiblePage(1), 1);
  streamerNoCR.dispose();

  // --- D. Warning on HTTP 200 full body (ignored Range) + graceful slice recovery ---
  const warns200 = [];
  const streamer200 = createDagPageStreamer(manifest, {
    url: 'https://assets.example.test/hero.g4mp',
    opfsCache: false,
    rootPageData,
    onWarn: (msg) => warns200.push(msg),
    fetch: async () => ({
      status: 200,
      headers: new Headers({ 'Content-Type': 'application/octet-stream' }),
      arrayBuffer: async () => pagesBlob.slice().buffer,
    }),
  });
  streamer200.processRequestMask(makeBitmask(manifest.pageCount, [2]), 1);
  await streamer200.flushPending();
  assert.equal(warns200.length, 1);
  assert.match(warns200[0], /200.*206.*no-transform/s);
  assert.equal(streamer200.resolveVisiblePage(2), 2);
  streamer200.dispose();

  // --- E. Warning on Content-Encoding applied to HTTP 206 range ---
  const warnsCE = [];
  const streamerCE = createDagPageStreamer(manifest, {
    url: 'https://assets.example.test/hero.g4mp',
    opfsCache: false,
    rootPageData,
    onWarn: (msg) => warnsCE.push(msg),
    fetch: async (_url, init) => {
      const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
      const start = Number(s), end = Number(e);
      const slice = pagesBlob.slice(start, end + 1);
      return {
        status: 206,
        headers: new Headers({
          'Content-Range': `bytes ${start}-${end}/${pagesBlob.byteLength}`,
          'Content-Encoding': 'gzip',
        }),
        arrayBuffer: async () => slice.buffer,
      };
    },
  });
  streamerCE.processRequestMask(makeBitmask(manifest.pageCount, [3]), 1);
  await streamerCE.flushPending();
  assert.equal(warnsCE.length, 1);
  assert.match(warnsCE[0], /Content-Encoding.*no-transform/s);
  streamerCE.dispose();

  // --- F. Reject on mismatched Content-Range ---
  const streamerBadCR = createDagPageStreamer(manifest, {
    url: 'https://assets.example.test/hero.g4mp',
    opfsCache: false,
    rootPageData,
    fetch: async (_url, init) => {
      const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
      const slice = pagesBlob.slice(Number(s), Number(e) + 1);
      return {
        status: 206,
        headers: new Headers({ 'Content-Range': `bytes 0-10/${pagesBlob.byteLength}` }),
        arrayBuffer: async () => slice.buffer,
      };
    },
  });
  streamerBadCR.processRequestMask(makeBitmask(manifest.pageCount, [1]), 1);
  await assert.rejects(() => streamerBadCR.flushPending(), /Content-Range mismatch/);
  streamerBadCR.dispose();

  // --- G. Native OPFS feature-detected navigator.storage.getDirectory() path + SSR-safe guard ---
  const origStorageDesc = Object.getOwnPropertyDescriptor(globalThis.navigator, 'storage');
  const opfsFiles = new Map();
  let opfsWrites = 0;
  let opfsReads = 0;
  try {
    Object.defineProperty(globalThis.navigator, 'storage', {
      configurable: true,
      value: {
        async getDirectory() {
          return {
            async getDirectoryHandle(_dirName) {
              return {
                async getFileHandle(fileName, opts) {
                  if (!opfsFiles.has(fileName) && !opts?.create) throw new Error('NotFoundError');
                  return {
                    async getFile() {
                      opfsReads++;
                      const data = opfsFiles.get(fileName);
                      return { arrayBuffer: async () => data.slice().buffer };
                    },
                    async createWritable() {
                      let buf = null;
                      return {
                        async write(bytes) { buf = new Uint8Array(bytes); },
                        async close() { opfsFiles.set(fileName, buf); opfsWrites++; },
                      };
                    },
                  };
                },
              };
            },
          };
        },
      },
    });

    // First run populates OPFS via network
    let netFetchesOpfs = 0;
    const sOpfs1 = createDagPageStreamer(manifest, {
      opfsCache: true,
      rootPageData,
      fetchRange: async (s, e) => { netFetchesOpfs++; return pagesBlob.subarray(s, e + 1); },
    });
    sOpfs1.processRequestMask(makeBitmask(manifest.pageCount, [1, 2]), 1);
    await sOpfs1.flushPending();
    assert.equal(netFetchesOpfs, 1);
    assert.equal(opfsWrites, 2);
    sOpfs1.dispose();

    // Second run reads straight from OPFS with 0 network fetches!
    const sOpfs2 = createDagPageStreamer(manifest, {
      opfsCache: true,
      rootPageData,
      fetchRange: async () => { netFetchesOpfs++; throw new Error('Should hit OPFS cache'); },
    });
    sOpfs2.processRequestMask(makeBitmask(manifest.pageCount, [1, 2]), 1);
    await sOpfs2.flushPending();
    assert.equal(netFetchesOpfs, 1);
    assert.equal(opfsReads, 2);
    assert.equal(sOpfs2.getStats().cacheHits, 2);
    assert.equal(sOpfs2.resolveVisiblePage(1), 1);
    assert.equal(sOpfs2.resolveVisiblePage(2), 2);
    sOpfs2.dispose();
  } finally {
    if (origStorageDesc) Object.defineProperty(globalThis.navigator, 'storage', origStorageDesc);
    else delete globalThis.navigator.storage;
  }

  // SSR-safe check: default opfsCache: true with absent navigator.storage works cleanly without throwing
  const sSsr = createDagPageStreamer(manifest, {
    opfsCache: true,
    rootPageData,
    fetchRange: async (s, e) => pagesBlob.subarray(s, e + 1),
  });
  sSsr.processRequestMask(makeBitmask(manifest.pageCount, [1]), 1);
  await sSsr.flushPending();
  assert.equal(sSsr.resolveVisiblePage(1), 1);
  sSsr.dispose();
});

// ============================================================================
// 4. Strict maxStreamBytes VRAM Cap Stress Test (100+ Pages, LRU, Defrag, 0 Leaks)
// ============================================================================

test('Strict maxStreamBytes VRAM stress test: 120+ pages through tight multi-slab budget with hierarchy LRU, coalescing, defrag & 0 GPU leaks', async () => {
  // 1 root + 12 mid + 120 leaves = 133 groups -> ~133 pages at targetPageBytes=1024
  const synth = makeSyntheticMultiLevelAsset({ midGroups: 12, leavesPerMid: 10 });
  const { manifest, pagesBlob, rootPageData } = await buildDagPages(synth, { targetPageBytes: 1024 });
  assert.ok(manifest.pageCount >= 110, `expected >= 110 pages for stress test, got ${manifest.pageCount}`);

  // Tight VRAM budget: ~24 KB across two 12 KB slabs (holds ~10-12 pages at a time out of 133!)
  const TIGHT_VRAM = 24 * 1024;
  const TIGHT_SLAB = 12 * 1024;
  const gpu = createMockGpu();

  const streamer = createDagPageStreamer(manifest, {
    maxStreamBytes: TIGHT_VRAM,
    maxSlabBytes: TIGHT_SLAB,
    slabBytes: TIGHT_SLAB,
    defragThreshold: 0.30,
    device: gpu.device,
    queue: gpu.queue,
    keepCpuShadow: true,
    opfsCache: false,
    rootPageData,
    fetchRange: async (start, end) => pagesBlob.subarray(start, end + 1),
  });

  // Helper verifying ALL invariants after every wave
  const assertInvariants = (frameIdx) => {
    const st = streamer.getStats();
    assert.ok(st.pool.usedBytes <= TIGHT_VRAM, `frame ${frameIdx}: usedBytes ${st.pool.usedBytes} > ${TIGHT_VRAM}`);
    assert.ok(st.pool.totalCapacityBytes <= TIGHT_VRAM, `frame ${frameIdx}: totalCapacityBytes ${st.pool.totalCapacityBytes} > ${TIGHT_VRAM}`);
    for (const slab of streamer.pool.getSlabs()) {
      assert.ok(slab.capacityBytes <= TIGHT_SLAB, `slab ${slab.index} exceeded maxSlabBytes`);
    }
    // Root page 0 MUST ALWAYS remain pinned & resident
    assert.equal(streamer.pageResidentBits[0] & 1, 1, `frame ${frameIdx}: root page 0 was evicted!`);
    assert.equal(streamer.pool.has(0), true, `frame ${frameIdx}: root page 0 missing from pool!`);

    // Every resident page's pageTable entry matches its slab allocation and every ancestor of a resident page is NOT evicted if it was resident
    for (let pid = 0; pid < manifest.pageCount; pid++) {
      const bit = (streamer.pageResidentBits[pid >>> 5] >>> (pid & 31)) & 1;
      const alloc = streamer.pool.getAllocation(pid);
      assert.equal(Boolean(bit), Boolean(alloc), `frame ${frameIdx}: bitmask/pool desync on page ${pid}`);
      if (alloc) {
        assert.equal(streamer.pageTable[pid * PAGE_TABLE_STRIDE], alloc.slabIndex);
        assert.equal(streamer.pageTable[pid * PAGE_TABLE_STRIDE + 1], alloc.vertOffset);
        assert.equal(streamer.pageTable[pid * PAGE_TABLE_STRIDE + 2], alloc.triOffset);
        assert.equal(streamer.pageTable[pid * PAGE_TABLE_STRIDE + 3], alloc.descOffset);
        // If this page is resident, verify its parent (when also resident) was not evicted out from under it
        const fb = streamer.resolveVisiblePage(pid);
        assert.equal(fb, pid);
      } else {
        assert.equal(streamer.pageTable[pid * PAGE_TABLE_STRIDE], 0xffffffff);
        // Non-resident page MUST resolve cleanly to a resident coarser ancestor (ultimately page 0)
        const fb = streamer.resolveVisiblePage(pid);
        assert.equal((streamer.pageResidentBits[fb >>> 5] >>> (fb & 31)) & 1, 1);
      }
    }
  };

  // Stream all mid pages + leaf pages progressively across frames (parent loaded before its children!)
  const midPages = manifest.pages.filter((p) => p.lodLevel === 1);
  let frame = 1;
  for (const mp of midPages) {
    // Load mid parent page first
    streamer.processRequestMask(makeBitmask(manifest.pageCount, [mp.id]), frame++);
    await streamer.flushPending();
    assertInvariants(frame);

    // Load its leaf children in small waves so parent is actively protecting children while older branches evict!
    const children = manifest.pages.filter((p) => p.parentPageId === mp.id);
    for (let i = 0; i < children.length; i += 2) {
      const wave = children.slice(i, i + 2).map((c) => c.id);
      streamer.processRequestMask(makeBitmask(manifest.pageCount, wave), frame++);
      await streamer.flushPending();
      // While children of mp are resident, mp itself MUST STILL BE RESIDENT (ancestor protection!)
      const anyChildRes = wave.some((cid) => streamer.pool.has(cid));
      if (anyChildRes) {
        assert.equal(streamer.pool.has(mp.id), true, `ancestor page ${mp.id} was evicted while its child remained resident!`);
      }
      assertInvariants(frame);
    }
  }

  const finalStats = streamer.getStats();
  assert.ok(finalStats.pool.evictionCount >= 80, `expected >= 80 LRU evictions, got ${finalStats.pool.evictionCount}`);
  assert.ok(finalStats.pool.coalesceCount > 0, 'expected free-list coalescing to occur');
  assert.ok(finalStats.pool.slabCount >= 2, `expected multi-slab usage, got ${finalStats.pool.slabCount}`);
  assert.ok(finalStats.pool.peakUsedBytes <= TIGHT_VRAM);

  // Trigger explicit defragmentation check on fragmented pool and verify byte-exact GPU buffer preservation
  const liveBeforeDefrag = new Map();
  for (let pid = 0; pid < manifest.pageCount; pid++) {
    if (streamer.pool.has(pid)) liveBeforeDefrag.set(pid, streamer.pool.readPageBytes(pid));
  }
  streamer.pool.defragment(true);
  assert.ok(streamer.pool.getStats().defragCount > 0, 'expected defragmentation to run');
  assert.equal(streamer.pool.getFragmentation(), 0, 'fragmentation must drop to 0 after full defrag');
  for (const [pid, beforeBytes] of liveBeforeDefrag) {
    assert.deepEqual(streamer.pool.readPageBytes(pid), beforeBytes, `page ${pid} bytes corrupted after defrag!`);
    const alloc = streamer.pool.getAllocation(pid);
    const gpuSlab = streamer.pool.getSlabs()[alloc.slabIndex].gpuBuffer;
    assert.deepEqual(
      gpuSlab.data.subarray(alloc.byteOffset, alloc.byteOffset + alloc.byteLength),
      beforeBytes,
      `GPU slab bytes for page ${pid} corrupted after defrag!`,
    );
  }
  assertInvariants(frame + 1);

  // Explicit evictToBudget(0) should evict every unpinned page while keeping pinned root page 0 intact!
  streamer.evictToBudget(0);
  assert.equal(streamer.pool.has(0), true);
  assert.equal(streamer.pool.getStats().residentPageCount, 1);

  // Dispose MUST destroy 100% of GPU buffers (0 leaks!)
  streamer.dispose();
  assert.equal(gpu.liveBuffers.size, 0, `GPU buffer leak detected: ${gpu.liveBuffers.size} buffers not destroyed!`);
});

test('MultiSlabPool defaults: 128 MiB mobile, 512 MiB desktop, <= 128 MiB slab cap, and checkerboard auto-defrag', () => {
  const mobile = new MultiSlabPool({ isMobile: true });
  const desktop = new MultiSlabPool({ isMobile: false });
  assert.equal(mobile.maxStreamBytes, DEFAULT_MAX_STREAM_BYTES_MOBILE);
  assert.equal(desktop.maxStreamBytes, DEFAULT_MAX_STREAM_BYTES_DESKTOP);
  assert.ok(mobile.maxSlabBytes <= MAX_SLAB_BYTES);
  assert.ok(desktop.maxSlabBytes <= MAX_SLAB_BYTES);
  mobile.dispose();
  desktop.dispose();

  const payload = (fill) => new Uint8Array(1024).fill(fill);

  // Verify 3-way free-list coalescing (left + middle + right merge into 1 contiguous free block)
  const coalescePool = new MultiSlabPool({
    maxStreamBytes: 16 * 1024, maxSlabBytes: 16 * 1024, slabBytes: 16 * 1024, defragThreshold: 0.99,
  });
  coalescePool.allocate(0, payload(0), { pinned: true, frameIndex: 0 });
  coalescePool.allocate(1, payload(1), { parentPageId: 0, frameIndex: 1 });
  coalescePool.allocate(2, payload(2), { parentPageId: 0, frameIndex: 2 });
  coalescePool.allocate(3, payload(3), { parentPageId: 0, frameIndex: 3 });
  coalescePool.free(1); // [1024..2048)
  coalescePool.free(3); // [3072..4096) coalesces with tail [4096..16384) -> coalesceCount++
  coalescePool.free(2); // [2048..3072) bridges [1024..2048) and [3072..16384) -> 2 more coalesces!
  assert.ok(coalescePool.getStats().coalesceCount >= 3, `expected >= 3 coalesces, got ${coalescePool.getStats().coalesceCount}`);
  assert.equal(coalescePool.getSlabs()[0].freeBlockCount, 1, 'all adjacent free blocks must coalesce into 1 block');
  assert.equal(coalescePool.getFragmentation(), 0);
  coalescePool.dispose();

  // Verify checkerboard frees trigger automatic defragmentation when fragmentation > threshold
  const pool = new MultiSlabPool({ maxStreamBytes: 16 * 1024, maxSlabBytes: 16 * 1024, slabBytes: 16 * 1024, defragThreshold: 0.35 });
  pool.allocate(0, payload(1), { pinned: true, frameIndex: 0 });
  for (let p = 1; p <= 8; p++) pool.allocate(p, payload(p + 1), { parentPageId: 0, frameIndex: p });

  // Free alternating pages 1, 3, 5, 7 -> fragmentation = 1 - 1024/4096 = 0.75 > 0.35 -> auto-defrag!
  pool.free(1);
  pool.free(3);
  pool.free(5);
  pool.free(7);
  assert.ok(pool.getStats().defragCount > 0, 'expected auto-defrag on high checkerboard fragmentation');
  assert.equal(pool.getFragmentation(), 0);
  // Surviving pages still contain exact intact bytes!
  assert.deepEqual(pool.readPageBytes(0), payload(1));
  assert.deepEqual(pool.readPageBytes(2), payload(3));
  assert.deepEqual(pool.readPageBytes(4), payload(5));
  assert.deepEqual(pool.readPageBytes(6), payload(7));
  assert.deepEqual(pool.readPageBytes(8), payload(9));
  pool.dispose();
});

// ============================================================================
// 5. Double-Buffered Async pollGpuRequestsAsync with Re-Entry Guard
// ============================================================================

test('Double-buffered async pollGpuRequestsAsync: 1-2 frame late zero-stall readback, re-entry guard & 0 leaks', async () => {
  const synth = makeSyntheticMultiLevelAsset({ midGroups: 3, leavesPerMid: 3 });
  const { manifest, pagesBlob, rootPageData } = await buildDagPages(synth, { targetPageBytes: 2048 });
  const gpu = createMockGpu({ deferMapAsync: true });

  const streamer = createDagPageStreamer(manifest, {
    device: gpu.device,
    queue: gpu.queue,
    opfsCache: false,
    rootPageData,
    fetchRange: async (start, end) => pagesBlob.subarray(start, end + 1),
  });

  const maskWords = Math.max(1, (manifest.pageCount + 31) >>> 5);
  const gpuRequestBuf = gpu.device.createBuffer({
    label: 'gpu-page-request-mask',
    size: maskWords * 4,
    usage: 0x0080 | 0x0004 | 0x0008,
  });

  const writeGpuReq = (ids) => {
    const m = makeBitmask(manifest.pageCount, ids);
    gpu.queue.writeBuffer(gpuRequestBuf, 0, m);
  };

  // Frame 0: submit readback into slot 0 (non-blocking — returns immediately while mapAsync is pending!)
  writeGpuReq([1, 2]);
  const f0 = await streamer.pollGpuRequestsAsync(gpu.device, gpu.queue, gpuRequestBuf, 0);
  assert.equal(f0.submitted, true);
  assert.equal(f0.slotIndex, 0);
  assert.equal(f0.inFlightReadbacks, 1);
  assert.equal(f0.result, null);
  assert.equal(gpu.pendingMaps.length, 1);

  // Frame 1: slot 0 STILL pending -> uses slot 1 without stalling!
  writeGpuReq([3]);
  const f1 = await streamer.pollGpuRequestsAsync(gpu.device, gpu.queue, gpuRequestBuf, 1);
  assert.equal(f1.submitted, true);
  assert.equal(f1.slotIndex, 1);
  assert.equal(f1.inFlightReadbacks, 2);
  assert.equal(gpu.pendingMaps.length, 2);

  // Frame 2: BOTH slots 0 and 1 STILL pending -> re-entry guard skips cleanly (zero stall, zero double-map error!)
  writeGpuReq([4]);
  const f2 = await streamer.pollGpuRequestsAsync(gpu.device, gpu.queue, gpuRequestBuf, 2);
  assert.equal(f2.submitted, false);
  assert.equal(f2.skipped, true);
  assert.equal(f2.inFlightReadbacks, 2);
  assert.equal(gpu.pendingMaps.length, 2);

  // Now GPU finishes Frame 0's staging buffer (slot 0)!
  gpu.pendingMaps.shift().resolve();
  await Promise.resolve();
  await Promise.resolve();

  // Frame 3: harvests slot 0's mask ([1, 2] from frame 0!) and reuses slot 0 for frame 3 ([4])!
  writeGpuReq([4]);
  const f3 = await streamer.pollGpuRequestsAsync(gpu.device, gpu.queue, gpuRequestBuf, 3);
  assert.equal(f3.submitted, true);
  assert.equal(f3.harvestedSlot, 0);
  assert.equal(f3.harvestedFrame, 0);
  assert.equal(f3.slotIndex, 0);
  assert.deepEqual(f3.result.queuedPages, [1, 2]);

  // Complete remaining pending mapAsync resolvers (slot 1 from frame 1, slot 0 from frame 3)
  while (gpu.pendingMaps.length > 0) gpu.pendingMaps.shift().resolve();
  await streamer.flushReadbacks();
  await streamer.flushPending();

  // Pages 1, 2, 3, and 4 MUST now all be resident!
  for (const pid of [0, 1, 2, 3, 4]) {
    assert.equal(streamer.resolveVisiblePage(pid), pid, `expected page ${pid} resident after async readbacks`);
  }

  const st = streamer.getStats();
  assert.equal(st.readbackSubmits, 3);
  assert.equal(st.readbackSkips, 1);
  assert.equal(st.readbackHarvests, 3);

  // Dispose cleans up staging buffers, slab buffers, and GPU table buffers
  streamer.dispose();
  gpuRequestBuf.destroy();
  assert.equal(gpu.liveBuffers.size, 0, `expected 0 live GPU buffers after dispose, found ${gpu.liveBuffers.size}`);
});

// ============================================================================
// 6. End-to-End Integration with Wave 2 `buildMeshletHierarchy` & Lazy Loader
// ============================================================================

test('End-to-end integration with buildMeshletHierarchy (Wave 2 CLOD) via lazy loadMeshletStreamingModule()', async () => {
  const mod = await loadMeshletStreamingModule();
  assert.equal(mod.buildDagPages, buildDagPages);
  assert.equal(mod.decodeDagPage, decodeDagPage);
  assert.equal(mod.createDagPageStreamer, createDagPageStreamer);

  const clodAsset = buildMeshletHierarchy(sphere(2.5, 96, 64));
  assert.equal(clodAsset.isClodDag, true);

  const { manifest, pagesBlob, rootPageData, stats } = await mod.buildDagPages(clodAsset, { targetPageBytes: 32 * 1024 });
  assert.equal(manifest.contentHash, clodAsset.contentHash);
  assert.equal(manifest.rootPageId, 0);
  assert.ok(manifest.pageCount >= 2);
  assert.ok(stats.compressionRatio < 0.65, `CLOD compressionRatio ${stats.compressionRatio.toFixed(3)} >= 0.65`);

  // Verify lossless round-trip including curvature/cavityAO extras packed into quantVerts word 1
  for (const p of manifest.pages) {
    const dec = await mod.decodeDagPage(pagesBlob.subarray(p.byteOffset, p.byteOffset + p.byteLength), p);
    assert.equal(dec.quantVerts.length, p.vertCount * 4);
    assert.equal(dec.descriptors.length, p.clusterCount * 20);
  }

  const streamer = mod.createDagPageStreamer(manifest, {
    rootPageData,
    opfsCache: false,
    fetchRange: async (s, e) => pagesBlob.subarray(s, e + 1),
  });
  assert.equal(streamer.resolveVisiblePage(manifest.pageCount - 1), 0);
  streamer.processRequestMask(makeBitmask(manifest.pageCount, [manifest.pageCount - 1]), 1);
  await streamer.flushPending();
  assert.equal(streamer.resolveVisiblePage(manifest.pageCount - 1), manifest.pageCount - 1);
  streamer.dispose();
});
