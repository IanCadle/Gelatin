import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import {
  DAG_PAGE_ENTRY_WORDS,
  DAG_FEEDBACK_SLOTS,
  DAG_FEEDBACK_BYTES,
  DAG_NO_FINER_PAGE,
  DAG_SLAB_BYTES_MOBILE,
  DAG_SLAB_BYTES_DESKTOP,
  encodeDagPageKey,
  decodeDagPageKey,
  encodeDagPriority,
  decodeDagPriority,
  packGpuPageEntry,
  unpackGpuPageEntry,
  evaluateCrackFreeDagCutCpu,
  packG4PackToc,
  parseG4PackToc,
  coalescePageByteRanges,
  DualSlabAllocator,
  OutOfCoreDagStreamer,
  DAG_RESIDENCY_INCLUDE_WGSL,
  DAG_FEEDBACK_WGSL,
  DAG_DUAL_SLAB_PULL_INCLUDE_WGSL,
} from '../src/meshlet/dag-streamer.mjs';

import {
  DDGI_CASCADE_COUNT,
  DDGI_GRID_X,
  DDGI_GRID_Y,
  DDGI_GRID_Z,
  DDGI_PROBES_PER_CASCADE,
  DDGI_NEAR_SPACING_M,
  DDGI_FAR_SPACING_M,
  DDGI_MAX_PROBES_PER_FRAME,
  DDGI_IRR_ATLAS_W,
  DDGI_IRR_ATLAS_H,
  DDGI_DIST_ATLAS_W,
  DDGI_DIST_ATLAS_H,
  DDGI_CASCADE_UNIFORM_BYTES,
  DDGI_TRACE_UNIFORM_BYTES,
  DDGI_PROBE_STATE_ACTIVE,
  DDGI_PROBE_STATE_SLEEPING,
  DDGI_PROBE_STATE_INSIDE_SOLID,
  logicalToPhysicalProbe,
  physicalToLogicalProbe,
  packProbeRelocCornerTexels,
  unpackProbeRelocCornerTexels,
  buildSphericalFibRotation3x3,
  ddgiFibonacciRayDir,
  DDGI_SAMPLE_INCLUDE_WGSL,
  DDGI_TRACE_CASCADE_WGSL,
  DDGI_BLEND_CASCADE_WGSL,
  CascadedDdgiSystem,
} from '../src/gpu/ddgi-cascade.mjs';

// Load live Rust `naga 31.0.1` WGSL validator when sibling checkout is present (100% CPU, zero GPU!)
const NAGA_LOADER_PATH = path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
let validateWgslSync = null;
if (fs.existsSync(NAGA_LOADER_PATH)) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function assertWebGpu10Limits(name, wgsl) {
  assert.equal(/\batomic\s*<\s*[ui]64\s*>/.test(wgsl), false, `${name}: forbidden 64-bit atomic`);
  const storageBufs = (wgsl.match(/\bvar\s*<\s*storage\b/g) || []).length;
  const sampledTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_(?!storage)/g) || []).length;
  const storageTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_storage_/g) || []).length;
  assert.ok(storageBufs <= 8, `${name}: storage buffers ${storageBufs} > 8`);
  assert.ok(sampledTex <= 16, `${name}: sampled textures ${sampledTex} > 16`);
  assert.ok(storageTex <= 4, `${name}: storage textures ${storageTex} > 4`);
  return { storageBufs, sampledTex, storageTex };
}

function assertNagaValid(name, wgsl) {
  const counts = assertWebGpu10Limits(name, wgsl);
  if (validateWgslSync) {
    const res = validateWgslSync(wgsl);
    assert.equal(
      res.ok,
      true,
      `${name} failed naga 31.0.1 validation: ${JSON.stringify(res.errors ?? res)}`,
    );
  }
  return counts;
}

function createMockGpuDevice() {
  const log = { buffers: [], textures: [], shaders: [], clears: [], copies: [], dispatches: [], writes: [] };
  const device = {
    queue: {
      writeBuffer(buf, offset, data) { log.writes.push({ label: buf.label, offset, bytes: data.byteLength }); },
    },
    createBuffer(desc) {
      const b = { ...desc, destroyed: false, destroy() { this.destroyed = true; } };
      log.buffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = {
        ...desc,
        destroyed: false,
        createView(v = {}) { return { texture: t, ...v }; },
        destroy() { this.destroyed = true; },
      };
      log.textures.push(t);
      return t;
    },
    createSampler(desc) { return { ...desc }; },
    createBindGroupLayout(desc) { return { ...desc }; },
    createPipelineLayout(desc) { return { ...desc }; },
    createBindGroup(desc) { return { ...desc }; },
    createShaderModule(desc) {
      assertNagaValid(`shaderModule:${desc.label}`, desc.code);
      log.shaders.push(desc.label);
      return { ...desc };
    },
    createComputePipeline(desc) { return { ...desc }; },
    createCommandEncoder() {
      return {
        clearBuffer(buf) { log.clears.push(buf.label); },
        copyTextureToTexture(src, dst, size) {
          assert.notEqual(src.texture, dst.texture, 'WebGPU 1.0 forbids same-subresource copyTextureToTexture');
          log.copies.push({ src: src.texture.label, dst: dst.texture.label, size });
        },
        beginComputePass(desc) {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) { log.dispatches.push({ label: desc.label, x, y, z }); },
            end() {},
          };
        },
      };
    },
  };
  return { device, log };
}

// ============================================================================
// 1. Live Naga 31.0.1 WGSL Validation + WebGPU 1.0 Limits (ALL Pillar 2 & 6A Shaders)
// ============================================================================

test('Pillar 2 + Pillar 6A: all 6 WGSL shaders & includes validate cleanly via live naga 31.0.1', () => {
  const dagFbCounts = assertNagaValid('DAG_FEEDBACK_WGSL', DAG_FEEDBACK_WGSL);
  assert.equal(dagFbCounts.storageBufs, 7);

  // Dual-slab vertex pulling + residency include inside a 2-slab VisBuffer harness
  const dualSlabHarness = `
    @group(1) @binding(0) var<storage, read> geomSlab0: array<u32>;
    @group(1) @binding(1) var<storage, read> geomSlab1: array<u32>;
    @group(1) @binding(2) var<storage, read> gpuPageTable: array<GpuPageEntry>;
    @group(1) @binding(3) var<storage, read_write> pageTouchBits: array<atomic<u32>>;
    @group(1) @binding(4) var<storage, read_write> dagReqKeys: array<atomic<u32>>;
    @group(1) @binding(5) var<storage, read_write> dagReqPrio: array<atomic<u32>>;
    ${DAG_RESIDENCY_INCLUDE_WGSL}
    ${DAG_DUAL_SLAB_PULL_INCLUDE_WGSL}
    @compute @workgroup_size(1)
    fn cs_test_dual_slab() {
      if (dagEvalCrackFreeCut(1u, 0u, 1u, 1u, 4.0, 10.0, 1.5)) {
        let s = dagPageSlabIdx(0u);
        let p = dagReadQuantPos(s, gpuPageTable[0].vxBaseWord, 0u, vec3f(0.0), 10.0);
        if (p.x > 1e9) { dagTouchResidentPage(0u); }
      }
    }
  `;
  assertNagaValid('DAG_RESIDENCY_AND_DUAL_SLAB_harness', dualSlabHarness);

  const traceCounts = assertNagaValid('DDGI_TRACE_CASCADE_WGSL', DDGI_TRACE_CASCADE_WGSL);
  assert.equal(traceCounts.storageBufs, 8); // 7 CWBVH + 1 outRay = exact 8/8 WebGPU 1.0 cap!
  assert.equal(traceCounts.sampledTex, 7); // ddgiIrr, ddgiDist, shadowMap, vsmPageTable, hdriEnvTex, sceneAlbedoTex, sceneExtAlbedoTex (7/16 <= 16!)

  const blendCounts = assertNagaValid('DDGI_BLEND_CASCADE_WGSL', DDGI_BLEND_CASCADE_WGSL);
  assert.equal(blendCounts.storageBufs, 1);
  assert.equal(blendCounts.sampledTex, 2);
  assert.equal(blendCounts.storageTex, 2);

  // Drop-in PBR / VisBuffer Resolve sampling include using Gelatin's @binding(13, 23, 24, 25)
  const sampleHarness = `
    @group(0) @binding(13) var hdriSampler: sampler;
    ${DDGI_SAMPLE_INCLUDE_WGSL}
    @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
      return vec4f(f32(vi & 1u), f32((vi >> 1u) & 1u), 0.5, 1.0);
    }
    @fragment fn fs_main() -> @location(0) vec4f {
      let irr = sampleDdgiCascades(vec3f(2.0, 1.5, -3.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.2, 0.3, 0.4));
      return vec4f(irr, 1.0);
    }
  `;
  const sampleCounts = assertNagaValid('DDGI_SAMPLE_INCLUDE_WGSL_pbr_harness', sampleHarness);
  assert.equal(sampleCounts.storageBufs, 0); // ZERO extra storage buffers in PBR!
  assert.equal(sampleCounts.sampledTex, 2);
});

// ============================================================================
// 2. Pillar 2: Out-of-Core CLOD Virtual Geometry DAG Streaming Tests
// ============================================================================

test('Pillar 2: Exhaustive crack-free residency-gated DAG cut proof (0 holes, 0 double-draws)', () => {
  // 3-level binary DAG:
  //   Root Page 0 (2 clusters: c0 -> finer page 1, c1 -> finer page 2)
  //   Mid  Page 1 (2 clusters: c2 -> finer page 3, c3 -> finer page 4)
  //   Mid  Page 2 (2 clusters: c4 -> finer page 5, c5 -> finer page 6)
  //   Leaf Pages 3, 4, 5, 6 (1 leaf cluster each: c6, c7, c8, c9)
  // Camera is close so ALL interior levels want refinement (selfPx > thresh = 1.5), leaves satisfy selfPx <= 1.5!
  const threshPx = 1.5;
  const clusters = [
    { id: 0, covers: [3, 4], assetId: 0, pageSlot: 0, finerGroupPageSlot: 1, finerLocalPageId: 1, selfPx: 12.0, parentPx: 1e30 },
    { id: 1, covers: [5, 6], assetId: 0, pageSlot: 0, finerGroupPageSlot: 2, finerLocalPageId: 2, selfPx: 12.0, parentPx: 1e30 },
    { id: 2, covers: [3], assetId: 0, pageSlot: 1, finerGroupPageSlot: 3, finerLocalPageId: 3, selfPx: 5.0, parentPx: 12.0 },
    { id: 3, covers: [4], assetId: 0, pageSlot: 1, finerGroupPageSlot: 4, finerLocalPageId: 4, selfPx: 5.0, parentPx: 12.0 },
    { id: 4, covers: [5], assetId: 0, pageSlot: 2, finerGroupPageSlot: 5, finerLocalPageId: 5, selfPx: 5.0, parentPx: 12.0 },
    { id: 5, covers: [6], assetId: 0, pageSlot: 2, finerGroupPageSlot: 6, finerLocalPageId: 6, selfPx: 5.0, parentPx: 12.0 },
    { id: 6, covers: [3], assetId: 0, pageSlot: 3, finerGroupPageSlot: DAG_NO_FINER_PAGE, finerLocalPageId: 0, selfPx: 0.8, parentPx: 5.0 },
    { id: 7, covers: [4], assetId: 0, pageSlot: 4, finerGroupPageSlot: DAG_NO_FINER_PAGE, finerLocalPageId: 0, selfPx: 0.8, parentPx: 5.0 },
    { id: 8, covers: [5], assetId: 0, pageSlot: 5, finerGroupPageSlot: DAG_NO_FINER_PAGE, finerLocalPageId: 0, selfPx: 0.8, parentPx: 5.0 },
    { id: 9, covers: [6], assetId: 0, pageSlot: 6, finerGroupPageSlot: DAG_NO_FINER_PAGE, finerLocalPageId: 0, selfPx: 0.8, parentPx: 5.0 },
  ];
  const parentOf = [-1, 0, 0, 1, 1, 2, 2];

  // Test EVERY ancestor-closed residency subset (root page 0 pinned!)
  let testedSubsets = 0;
  for (let mask = 1; mask < 128; mask += 2) { // bit 0 always set (root pinned)
    let validAncestorClosed = true;
    const residentPages = new Set();
    for (let p = 0; p < 7; p++) {
      if ((mask & (1 << p)) !== 0) {
        if (parentOf[p] >= 0 && (mask & (1 << parentOf[p])) === 0) {
          validAncestorClosed = false;
          break;
        }
        residentPages.add(p);
      }
    }
    if (!validAncestorClosed) continue;
    testedSubsets++;

    const { drawn, reqKeys, reqPrio } = evaluateCrackFreeDagCutCpu({ clusters, residentPages, threshPx });
    // Verify EXACTLY ONCE coverage of every leaf region {3, 4, 5, 6}!
    const coverageCount = new Map([[3, 0], [4, 0], [5, 0], [6, 0]]);
    for (const c of drawn) {
      for (const leaf of c.covers) coverageCount.set(leaf, coverageCount.get(leaf) + 1);
    }
    for (const [leaf, count] of coverageCount.entries()) {
      assert.equal(count, 1, `Crack or overlap on leaf ${leaf} for residency mask 0b${mask.toString(2)} (count=${count})`);
    }

    // If not fully resident, verify missing frontier pages are queued in the 32 KiB feedback hash table!
    if (mask !== 127) {
      let foundReqs = 0;
      for (let s = 0; s < DAG_FEEDBACK_SLOTS; s++) {
        if (reqKeys[s] !== 0) {
          assert.ok(reqPrio[s] > 0);
          foundReqs++;
        }
      }
      assert.ok(foundReqs > 0, `Expected missing page requests for mask 0b${mask.toString(2)}`);
    }
  }
  assert.equal(testedSubsets, 25); // (1 + 4)^2 = 25 exact valid ancestor-closed cuts!
});

test('Pillar 2: 32 KiB GPU priority hash dedup, key encoding & DualSlabAllocator coalescing', () => {
  assert.equal(DAG_FEEDBACK_BYTES, 32768);
  // (assetId=0, localPageId=0) produces non-zero key (never collides with empty sentinel!)
  const k00 = encodeDagPageKey(0, 0);
  assert.notEqual(k00, 0);
  assert.deepEqual(decodeDagPageKey(k00), { assetId: 0, localPageId: 0 });
  const kBig = encodeDagPageKey(4095, 123456);
  assert.deepEqual(decodeDagPageKey(kBig), { assetId: 4095, localPageId: 123456 });

  const pHi = encodeDagPriority(18.25, 77);
  const pLo = encodeDagPriority(4.5, 77);
  assert.ok(pHi > pLo);
  assert.equal(decodeDagPriority(pHi).errPx, 18.25);

  // Hash dedup keeps max priority across multiple requests for same missing page
  const cut = evaluateCrackFreeDagCutCpu({
    clusters: [
      { id: 0, assetId: 3, pageSlot: 0, finerGroupPageSlot: 1, finerLocalPageId: 5, selfPx: 4.5, parentPx: 100 },
      { id: 1, assetId: 3, pageSlot: 0, finerGroupPageSlot: 1, finerLocalPageId: 5, selfPx: 18.25, parentPx: 100 },
      { id: 2, assetId: 3, pageSlot: 0, finerGroupPageSlot: 1, finerLocalPageId: 5, selfPx: 9.0, parentPx: 100 },
    ],
    residentPages: new Set([0]),
    threshPx: 1.5,
  });
  let nonZeroSlots = 0;
  let maxErr = 0;
  for (let i = 0; i < DAG_FEEDBACK_SLOTS; i++) {
    if (cut.reqKeys[i] !== 0) {
      nonZeroSlots++;
      maxErr = decodeDagPriority(cut.reqPrio[i]).errPx;
    }
  }
  assert.equal(nonZeroSlots, 1);
  assert.equal(maxErr, 18.25);

  // DualSlabAllocator: spill across slab 0 -> slab 1 and coalesce adjacent frees
  const alloc = new DualSlabAllocator({ slabBytes: 4096, slabCount: 2, alignBytes: 64 });
  const a0 = alloc.alloc(2048);
  const a1 = alloc.alloc(2048);
  const a2 = alloc.alloc(2048); // must spill to slab 1!
  assert.equal(a0.slabIdx, 0);
  assert.equal(a1.slabIdx, 0);
  assert.equal(a2.slabIdx, 1);
  alloc.free(0, a0.byteOffset, a0.byteLen);
  alloc.free(0, a1.byteOffset, a1.byteLen);
  assert.equal(alloc.slabs[0].freeList.length, 1); // coalesced back to single 4096 B span!
  assert.equal(alloc.slabs[0].freeList[0].size, 4096);
});

test('Pillar 2: OutOfCoreDagStreamer hierarchy-safe LRU, pinned roots, touch bits & .g4pack TOC', () => {
  const { device, log } = createMockGpuDevice();
  // Mobile-sized dual slab shrunk for deterministic LRU test: 2 x 4096 B = 8192 B (fits 4 x 2048 B pages)
  const streamer = new OutOfCoreDagStreamer(device, { slabBytes: 4096, maxPages: 64 });
  assert.equal(DAG_SLAB_BYTES_MOBILE, 128 * 1024 * 1024);
  assert.equal(DAG_SLAB_BYTES_DESKTOP, 256 * 1024 * 1024);

  streamer.registerAsset(0, [
    { localPageId: 0, parentLocalPageId: DAG_NO_FINER_PAGE, byteSize: 2048, pinned: true },
    { localPageId: 1, parentLocalPageId: 0, byteSize: 2048 },
    { localPageId: 2, parentLocalPageId: 0, byteSize: 2048 },
    { localPageId: 3, parentLocalPageId: 1, byteSize: 2048 },
    { localPageId: 4, parentLocalPageId: 2, byteSize: 2048 },
  ]);

  streamer.beginFrame();
  // Trying to commit child 1 before root 0 MUST fail!
  const bad = streamer.commitLoadedPage(0, 1, new Uint8Array(2048));
  assert.equal(bad.ok, false);
  assert.equal(bad.reason, 'parent-not-resident');

  // Commit root 0, then 1, 2, 3 (fills all 8192 B!)
  assert.equal(streamer.commitLoadedPage(0, 0, new Uint8Array(2048)).ok, true);
  streamer.beginFrame();
  assert.equal(streamer.commitLoadedPage(0, 1, new Uint8Array(2048)).ok, true);
  streamer.beginFrame();
  assert.equal(streamer.commitLoadedPage(0, 2, new Uint8Array(2048)).ok, true);
  streamer.beginFrame();
  assert.equal(streamer.commitLoadedPage(0, 3, new Uint8Array(2048)).ok, true);

  // Touch page 2 via GPU touchBits so page 3 (leaf, oldest untouched vs touched 2) or 2 is evaluated cleanly:
  // Note: page 1 has resident child 3 so page 1 CANNOT be evicted; root 0 is pinned so root 0 CANNOT be evicted!
  // Mark page 2 touched on current frame => page 3 is the oldest unpinned leaf -> page 3 MUST be evicted when committing page 4!
  streamer.beginFrame();
  const touchBits = new Uint32Array(2);
  touchBits[0] = (1 << 2); // page slot 2 touched!
  const reqKeys = new Uint32Array(DAG_FEEDBACK_SLOTS);
  const reqPrio = new Uint32Array(DAG_FEEDBACK_SLOTS);
  reqKeys[0] = encodeDagPageKey(0, 4);
  reqPrio[0] = encodeDagPriority(20.0, 4);
  const reqs = streamer.processFeedback(reqKeys, reqPrio, touchBits);
  assert.equal(reqs.length, 1);
  assert.equal(reqs[0].localPageId, 4);

  // Commit page 4 -> evicts leaf page 3 (never root 0, never parent 1 while child 3 existed, never freshly touched 2!)
  const c4 = streamer.commitLoadedPage(0, 4, new Uint8Array(2048));
  assert.equal(c4.ok, true);
  assert.equal(streamer.isPageResident(0, 0), true);
  assert.equal(streamer.isPageResident(0, 2), true);
  assert.equal(streamer.isPageResident(0, 3), false);
  assert.equal(streamer.isPageResident(0, 4), true);

  // Verify GpuPageEntry table bit-packing
  const entry4 = unpackGpuPageEntry(streamer.pageTableU32, 4 * DAG_PAGE_ENTRY_WORDS);
  assert.equal(entry4.resident, true);
  assert.equal(streamer.uploadDirtyPageTable(), true);
  const enc = device.createCommandEncoder();
  assert.equal(streamer.encodeResetFeedback(enc), true);
  assert.equal(log.clears.length, 3);
  streamer.dispose();

  // .g4pack TOC serialization & HTTP Range coalescing
  const tocBytes = packG4PackToc([
    { byteOffset: 1024, byteLen: 4096, parentPageId: DAG_NO_FINER_PAGE, codec: 2, uncompressedLen: 8192 },
    { byteOffset: 8192, byteLen: 4096, parentPageId: 0, codec: 2, uncompressedLen: 8192 },
    { byteOffset: 500000, byteLen: 4096, parentPageId: 0, codec: 1, uncompressedLen: 8192 },
  ], 0x12345678, 0x9abcdef0);
  const parsed = parseG4PackToc(tocBytes);
  assert.equal(parsed.pageCount, 3);
  assert.equal(parsed.entries[2].byteOffset, 500000);
  const ranges = coalescePageByteRanges(parsed.entries, 65536, 1024 * 1024);
  assert.equal(ranges.length, 2); // entries 0+1 coalesced, entry 2 separate!
  assert.equal(ranges[0].items.length, 2);
});

// ============================================================================
// 3. Pillar 6A: 2-Cascade Toroidal DDGI Math, Scrolling & Relocation Tests
// ============================================================================

test('Pillar 6A: Exact 10.0 MiB VRAM budget, corner relocation packing & SO(3) Fibonacci rotation', () => {
  // 2048x64x2 rgba16float (8 B/px) = 2 MiB; 4096x128x2 rgba16float = 8 MiB => exact 10.00 MiB!
  const irrBytes = DDGI_IRR_ATLAS_W * DDGI_IRR_ATLAS_H * DDGI_CASCADE_COUNT * 8;
  const distBytes = DDGI_DIST_ATLAS_W * DDGI_DIST_ATLAS_H * DDGI_CASCADE_COUNT * 8;
  assert.equal(irrBytes, 2 * 1024 * 1024);
  assert.equal(distBytes, 8 * 1024 * 1024);
  assert.equal(irrBytes + distBytes, 10 * 1024 * 1024);

  // Corner texel relocation packing roundtrip across all 3 probe states
  for (const st of [DDGI_PROBE_STATE_ACTIVE, DDGI_PROBE_STATE_SLEEPING, DDGI_PROBE_STATE_INSIDE_SOLID]) {
    const off = [0.375, -0.5625, 0.25];
    const packed = packProbeRelocCornerTexels(off, st, [4.2, 18.0], [3.9, 16.0]);
    const unpacked = unpackProbeRelocCornerTexels(packed.texel00, packed.texel10);
    assert.equal(unpacked.stateFlag, st);
    assert.ok(Math.abs(unpacked.offset[0] - off[0]) < 1e-3);
    assert.ok(Math.abs(unpacked.offset[1] - off[1]) < 1e-3);
    assert.ok(Math.abs(unpacked.offset[2] - off[2]) < 1e-3);
  }

  // SO(3) spherical Fibonacci rotation matrices are exact orthogonal det=+1 across 200 frames
  for (let f = 0; f < 200; f++) {
    const { row0: r0, row1: r1, row2: r2 } = buildSphericalFibRotation3x3(f);
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    assert.ok(Math.abs(dot(r0, r0) - 1) < 1e-12);
    assert.ok(Math.abs(dot(r1, r1) - 1) < 1e-12);
    assert.ok(Math.abs(dot(r2, r2) - 1) < 1e-12);
    assert.ok(Math.abs(dot(r0, r1)) < 1e-12);
    assert.ok(Math.abs(dot(r0, r2)) < 1e-12);
    assert.ok(Math.abs(dot(r1, r2)) < 1e-12);
    const det =
      r0[0] * (r1[1] * r2[2] - r1[2] * r2[1]) -
      r0[1] * (r1[0] * r2[2] - r1[2] * r2[0]) +
      r0[2] * (r1[0] * r2[1] - r1[1] * r2[0]);
    assert.ok(Math.abs(det - 1) < 1e-12);
    const d = ddgiFibonacciRayDir(f % 64, 64, { row0: r0, row1: r1, row2: r2 });
    assert.ok(Math.abs(Math.hypot(d[0], d[1], d[2]) - 1) < 1e-12);
  }
});

test('Pillar 6A: Toroidal 3D scrolling plane-only invalidation & 10,000,000 m Float64 precision', () => {
  // Verify exact bijectivity of logical <-> physical toroidal index across negative/positive scroll offsets
  for (const scrollMod of [[0, 0, 0], [15, 7, 15], [5, 3, 11]]) {
    const seen = new Set();
    for (let gz = 0; gz < DDGI_GRID_Z; gz++) {
      for (let gy = 0; gy < DDGI_GRID_Y; gy++) {
        for (let gx = 0; gx < DDGI_GRID_X; gx++) {
          const { physIdx } = logicalToPhysicalProbe(gx, gy, gz, scrollMod);
          seen.add(physIdx);
          const back = physicalToLogicalProbe(physIdx, scrollMod);
          assert.deepEqual([back.gx, back.gy, back.gz], [gx, gy, gz]);
        }
      }
    }
    assert.equal(seen.size, DDGI_PROBES_PER_CASCADE);
  }

  const ddgi = new CascadedDdgiSystem(null);
  // Positioned 0.1 m past exact cell origins in both 1.5 m (near) and 10.0 m (far) grids at 10,000 km!
  const cam0 = [10_000_000.6, 120.1, -8_499_999.9];

  // Frame 1: Cold init marks all 2,048 probes in both cascades, schedules <= 40 probes with resetHysteresis=true
  const u1 = ddgi.updateOrigin64(cam0, cam0);
  assert.equal(u1.cascade0Invalidated, 2048);
  assert.equal(u1.cascade1Invalidated, 2048);
  assert.equal(u1.scheduledCount, DDGI_MAX_PROBES_PER_FRAME); // 24 + 16 = 40
  assert.ok(ddgi.scheduledProbes.every((p) => p.resetHysteresis === true));

  // Verify RTE anchors stay tightly bounded around (0,0,0) even at 10,000 km!
  assert.ok(Math.abs(ddgi.cascades[0].rteAnchor[0]) < 20);
  assert.ok(Math.abs(ddgi.cascades[1].rteAnchor[0]) < 100);

  // Clear dirty queues to test steady-state toroidal plane invalidation cleanly
  ddgi.cascades[0].dirtyQueue.length = 0;
  ddgi.cascades[0].dirtySet.fill(0);
  ddgi.cascades[1].dirtyQueue.length = 0;
  ddgi.cascades[1].dirtySet.fill(0);

  // Frame 2: Sub-spacing jitter (stays inside current 1.5 m & 10.0 m cells) => ZERO probes invalidated!
  const camSub = [cam0[0] + 0.4, cam0[1] + 0.2, cam0[2] + 0.3];
  const u2 = ddgi.updateOrigin64(camSub, camSub);
  assert.equal(u2.cascade0Invalidated, 0);
  assert.equal(u2.cascade1Invalidated, 0);
  assert.ok(ddgi.scheduledProbes.every((p) => p.resetHysteresis === false));

  // Frame 3: Shift +1.5 m in X => Cascade 0 invalidates EXACTLY 16x8 = 128 probes; Cascade 1 invalidates 0!
  const camStepX = [cam0[0] + DDGI_NEAR_SPACING_M, cam0[1], cam0[2]];
  const u3 = ddgi.updateOrigin64(camStepX, camStepX);
  assert.equal(u3.cascade0Invalidated, DDGI_GRID_Y * DDGI_GRID_Z); // 128 probes!
  assert.equal(u3.cascade1Invalidated, 0);
  // First 24 scheduled probes (Cascade 0) MUST come from the newly entered boundary plane (resetHysteresis=true)!
  assert.ok(ddgi.scheduledProbes.slice(0, 24).every((p) => p.cascadeIdx === 0 && p.resetHysteresis === true));
  // Next 16 scheduled probes (Cascade 1) are steady background updates (resetHysteresis=false)!
  assert.ok(ddgi.scheduledProbes.slice(24, 40).every((p) => p.cascadeIdx === 1 && p.resetHysteresis === false));

  // Frame 4: Shift +1.5 m in Y => Cascade 0 invalidates EXACTLY 16x16 = 256 probes!
  const camStepY = [camStepX[0], camStepX[1] + DDGI_NEAR_SPACING_M, camStepX[2]];
  const u4 = ddgi.updateOrigin64(camStepY, camStepY);
  assert.equal(u4.cascade0Invalidated, DDGI_GRID_X * DDGI_GRID_Z); // 256 probes!

  // Frame 5: Shift +10.0 m in Z => Cascade 1 invalidates EXACTLY 16x8 = 128 probes!
  const camStepZ = [camStepY[0], camStepY[1], camStepY[2] + DDGI_FAR_SPACING_M];
  const u5 = ddgi.updateOrigin64(camStepZ, camStepZ);
  assert.equal(u5.cascade1Invalidated, DDGI_GRID_X * DDGI_GRID_Y); // 128 probes!
});

test('Pillar 6A: CascadedDdgiSystem mock-GPU encodeUpdatePass, uniform sizing & WebGPU 1.0 snapshot copies', () => {
  const { device, log } = createMockGpuDevice();
  const ddgi = new CascadedDdgiSystem(device);
  assert.equal(ddgi.packCascadeUniforms().byteLength, DDGI_CASCADE_UNIFORM_BYTES);
  assert.equal(ddgi.packTraceUniforms().byteLength, DDGI_TRACE_UNIFORM_BYTES);

  ddgi.updateOrigin64([5, 2, -4], [0, 0, 0], { tlasInstanceCount: 12 });
  const enc = device.createCommandEncoder();
  assert.equal(ddgi.encodeUpdatePass(enc), true);

  // 40 scheduled probes x 2 snapshot copies (irr + dist), strictly src != dst!
  assert.equal(log.copies.length, DDGI_MAX_PROBES_PER_FRAME * 2);
  assert.equal(log.dispatches.length, 2); // cs_ddgi_update_irradiance + cs_ddgi_update_dist_reloc
  assert.equal(log.dispatches[0].x, DDGI_MAX_PROBES_PER_FRAME);
  assert.equal(log.dispatches[1].x, DDGI_MAX_PROBES_PER_FRAME);

  ddgi.dispose();
  assert.equal(ddgi.ddgiIrrTex, null);
  assert.equal(ddgi.ddgiDistTex, null);
});
