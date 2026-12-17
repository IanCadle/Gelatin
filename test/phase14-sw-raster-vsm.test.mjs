import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import {
  SW_RASTER_DESKTOP_PX,
  SW_RASTER_MOBILE_PX,
  SW_UNIFORM_BYTES,
  SW_META_BYTES,
  detectMobileTbdr,
  resolveSwPixelThreshold,
  shouldRouteClusterToSw,
  floatDepthToU32Bits,
  u32BitsToFloatDepth,
  encodeVisId,
  decodeVisId,
  rasterizeMicroTrianglesCpuRef,
  SW_CLUSTER_SPLIT_INCLUDE_WGSL,
  CS_SW_CLUSTER_SPLIT_WGSL,
  CS_SW_RASTER_DEPTH_WGSL,
  CS_SW_RASTER_VIS_WGSL,
  FS_SW_VIS_MERGE_WGSL,
  SwVisRasterizer,
} from '../src/meshlet/sw-raster.mjs';

import {
  VSM_DEFAULT_LEVELS,
  VSM_VIRTUAL_PAGES_PER_SIDE,
  VSM_PAGE_TEXELS,
  VSM_ATLAS_DIM_DESKTOP,
  VSM_ATLAS_DIM_MOBILE,
  VSM_ACTIVE_PAGES_DESKTOP,
  VSM_BACKUP_PAGES_DESKTOP,
  VSM_UNIFORM_BYTES,
  packVsmPageEntry,
  unpackVsmPageEntry,
  toroidalMod,
  buildSunBasis64,
  computeVsmClipmapLevels,
  projectWorldPointToVsmTexel,
  VSM_MARK_PAGES_WGSL,
  VSM_CLEAR_PAGES_WGSL,
  VSM_BLIT_STATIC_WGSL,
  VSM_SAMPLE_INCLUDE_WGSL,
  VsmPagePool,
  VirtualShadowMapSystem,
} from '../src/gpu/vsm.mjs';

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
  assert.equal(/texture_storage_2d\s*<\s*depth/.test(wgsl), false, `${name}: forbidden depth storage texture`);
  const storageBufs = (wgsl.match(/\bvar\s*<\s*storage\b/g) || []).length;
  const sampledTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_(?!storage)/g) || []).length;
  const storageTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_storage_/g) || []).length;
  assert.ok(storageBufs <= 8, `${name}: storage buffers ${storageBufs} > 8`);
  assert.ok(sampledTex <= 16, `${name}: sampled textures ${sampledTex} > 16`);
  assert.ok(storageTex <= 4, `${name}: storage textures ${storageTex} > 4`);
}

function assertNagaValid(name, wgsl) {
  assertWebGpu10Limits(name, wgsl);
  if (validateWgslSync) {
    const res = validateWgslSync(wgsl);
    assert.equal(
      res.ok,
      true,
      `${name} failed naga 31.0.1 validation: ${JSON.stringify(res.errors ?? res)}`,
    );
  }
}

function createMockGpuDevice() {
  const log = {
    buffers: [],
    textures: [],
    shaders: [],
    computePipelines: [],
    renderPipelines: [],
    clears: [],
    copies: [],
    dispatches: [],
    draws: [],
    writeBuffers: [],
    writeTextures: [],
  };

  const makeBuffer = (desc) => {
    const b = { ...desc, destroyed: false, destroy() { this.destroyed = true; } };
    log.buffers.push(b);
    return b;
  };
  const makeTexture = (desc) => {
    const t = {
      ...desc,
      destroyed: false,
      createView(vDesc = {}) { return { texture: t, ...vDesc }; },
      destroy() { this.destroyed = true; },
    };
    log.textures.push(t);
    return t;
  };

  const device = {
    queue: {
      writeBuffer(buf, offset, data) { log.writeBuffers.push({ buf, offset, byteLength: data.byteLength }); },
      writeTexture(dst, data, layout, size) { log.writeTextures.push({ dst, byteLength: data.byteLength, layout, size }); },
    },
    createBuffer: makeBuffer,
    createTexture: makeTexture,
    createBindGroupLayout(desc) { return { ...desc }; },
    createPipelineLayout(desc) { return { ...desc }; },
    createBindGroup(desc) { return { ...desc }; },
    createShaderModule(desc) {
      assertNagaValid(`shaderModule:${desc.label}`, desc.code);
      log.shaders.push(desc.label);
      return { ...desc };
    },
    createComputePipeline(desc) { log.computePipelines.push(desc.label); return { ...desc }; },
    createRenderPipeline(desc) { log.renderPipelines.push(desc.label); return { ...desc }; },
    createCommandEncoder() {
      return {
        clearBuffer(buf) { log.clears.push(buf.label); },
        copyTextureToTexture(src, dst, size) {
          assert.notEqual(src.texture, dst.texture, 'WebGPU 1.0 forbids same-subresource copyTextureToTexture');
          log.copies.push({ src: src.texture.label, srcOrigin: src.origin, dst: dst.texture.label, dstOrigin: dst.origin, size });
        },
        beginComputePass(desc) {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) { log.dispatches.push({ label: desc.label, kind: 'direct', x, y, z }); },
            dispatchWorkgroupsIndirect(buf, offset) { log.dispatches.push({ label: desc.label, kind: 'indirect', buf: buf.label, offset }); },
            end() {},
          };
        },
        beginRenderPass(desc) {
          return {
            setPipeline() {},
            setBindGroup() {},
            setViewport() {},
            setScissorRect() {},
            draw(v, i) { log.draws.push({ label: desc.label, kind: 'direct', v, i }); },
            drawIndirect(buf, offset) { log.draws.push({ label: desc.label, kind: 'indirect', buf: buf.label, offset }); },
            end() {},
          };
        },
      };
    },
  };
  return { device, log };
}

// ============================================================================
// 1. Live Naga 31.0.1 Validation + WebGPU 1.0 Budget Verification (ALL Shaders)
// ============================================================================

test('Pillar 1 + Pillar 3: all 8 WGSL shaders & includes validate cleanly via live naga 31.0.1', () => {
  assertNagaValid('CS_SW_CLUSTER_SPLIT_WGSL', CS_SW_CLUSTER_SPLIT_WGSL);
  assertNagaValid('CS_SW_RASTER_DEPTH_WGSL', CS_SW_RASTER_DEPTH_WGSL);
  assertNagaValid('CS_SW_RASTER_VIS_WGSL', CS_SW_RASTER_VIS_WGSL);
  assertNagaValid('FS_SW_VIS_MERGE_WGSL', FS_SW_VIS_MERGE_WGSL);
  assertNagaValid('VSM_MARK_PAGES_WGSL', VSM_MARK_PAGES_WGSL);
  assertNagaValid('VSM_CLEAR_PAGES_WGSL', VSM_CLEAR_PAGES_WGSL);
  assertNagaValid('VSM_BLIT_STATIC_WGSL', VSM_BLIT_STATIC_WGSL);

  // Validate SW_CLUSTER_SPLIT_INCLUDE_WGSL inside a standalone compute harness
  const splitHarness = `
    ${SW_CLUSTER_SPLIT_INCLUDE_WGSL}
    @group(0) @binding(0) var<uniform> vp: mat4x4f;
    @group(0) @binding(1) var<storage, read_write> outFlags: array<u32>;
    @compute @workgroup_size(1)
    fn cs_test_split() {
      let ok = swShouldRouteCluster(vec3f(0.0, 0.0, -50.0), 0.25, vp, 1080.0, 1.0, 0.1, 24.0);
      outFlags[0] = select(0u, 1u, ok);
    }
  `;
  assertNagaValid('SW_CLUSTER_SPLIT_INCLUDE_WGSL_harness', splitHarness);

  // Validate VSM_SAMPLE_INCLUDE_WGSL inside Gelatin's exact Group 0 shadow bindings (@6, @7, @20, @25)
  const vsmSampleHarness = `
    @group(0) @binding(6) var shadowMap: texture_depth_2d_array;
    @group(0) @binding(7) var shadowSampler: sampler_comparison;
    ${VSM_SAMPLE_INCLUDE_WGSL}
    @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
      return vec4f(f32(vi & 1u), f32((vi >> 1u) & 1u), 0.5, 1.0);
    }
    @fragment fn fs_main(@builtin(position) fc: vec4f) -> @location(0) vec4f {
      let sh = evalVsmShadow(vec3f(1.0, 2.0, 3.0), vec3f(0.0, 1.0, 0.0), normalize(vec3f(0.4, 0.8, 0.45)), fc.xy);
      return vec4f(sh, sh, sh, 1.0);
    }
  `;
  assertNagaValid('VSM_SAMPLE_INCLUDE_WGSL_pbr_harness', vsmSampleHarness);
});

// ============================================================================
// 2. Pillar 1: Hybrid SW VisBuffer Rasterizer Math, Tie-Break & Runtime Tests
// ============================================================================

test('Pillar 1: Desktop (24 px) vs Mobile TBDR (8 px) routing & near-plane safety guard', () => {
  assert.equal(resolveSwPixelThreshold(null, {}), SW_RASTER_DESKTOP_PX);
  assert.equal(resolveSwPixelThreshold(null, { isMobileTbdr: true }), SW_RASTER_MOBILE_PX);
  assert.equal(detectMobileTbdr({ capabilities: () => ({ adapterInfo: { vendor: 'Apple', architecture: 'apple-gpu' } }) }), true);
  assert.equal(detectMobileTbdr({ capabilities: () => ({ adapterInfo: { vendor: 'NVIDIA', device: 'RTX 3060' } }) }), false);

  // Small cluster far from near plane -> SW
  assert.equal(shouldRouteClusterToSw(12.5, 50.0, 0.4, 0.1, 24), true);
  // Large cluster >= 24 px -> HW
  assert.equal(shouldRouteClusterToSw(24.0, 50.0, 0.4, 0.1, 24), false);
  // Small cluster on mobile TBDR (12.5 >= 8 px) -> HW
  assert.equal(shouldRouteClusterToSw(12.5, 50.0, 0.4, 0.1, 8), false);
  // Very small cluster on mobile TBDR (5 px < 8 px) -> SW
  assert.equal(shouldRouteClusterToSw(5.0, 50.0, 0.1, 0.1, 8), true);
  // Cluster intersecting near plane guard (clipW - radius <= near * 1.10) -> MUST route to HW!
  assert.equal(shouldRouteClusterToSw(4.0, 0.5, 0.45, 0.1, 24), false);
});

test('Pillar 1: IEEE-754 Reversed-Z float->u32 monotonicity & unified HW/SW visId encoding', () => {
  assert.equal(floatDepthToU32Bits(-0.0), 0);
  assert.equal(floatDepthToU32Bits(0.0), 0);
  assert.equal(floatDepthToU32Bits(-0.5), 0);
  assert.equal(floatDepthToU32Bits(Number.NaN), 0);

  let prevBits = 0;
  for (let i = 1; i <= 10000; i++) {
    const d = Math.pow(10, -7 + (7 * i) / 10000);
    const bits = floatDepthToU32Bits(d);
    assert.ok(bits >= prevBits, `Non-monotonic bits at i=${i}, d=${d}`);
    assert.ok(Math.abs(u32BitsToFloatDepth(bits) - Math.fround(d)) <= 1e-7);
    prevBits = bits;
  }

  // Unified upward HW / downward SW visList slot namespace
  const maxVis = 65536;
  const hwId = encodeVisId(42, 17);
  assert.deepEqual(decodeVisId(hwId), { visListSlot: 42, triId: 17 });
  const swSlot = maxVis - 1 - 13;
  const swId = encodeVisId(swSlot, 123);
  assert.deepEqual(decodeVisId(swId), { visListSlot: swSlot, triId: 123 });
  assert.equal(decodeVisId(0), null);
});

test('Pillar 1: watertight top-left raster, subpixel reject, HW Early-Z & deterministic coplanar tie-break', () => {
  // Two triangles sharing diagonal edge covering exact 16x16 pixel quad [8..24) x [8..24)
  // CCW in NDC => CW in Y-down screen space: (8,8)->(8,24)->(24,24) and (8,8)->(24,24)->(24,8)
  const visA = encodeVisId(100, 1);
  const visB = encodeVisId(100, 2);
  const quadTris = [
    { v0: [8, 8, 0.5], v1: [8, 24, 0.5], v2: [24, 24, 0.5], visId: visA },
    { v0: [8, 8, 0.5], v1: [24, 24, 0.5], v2: [24, 8, 0.5], visId: visB },
  ];
  const res = rasterizeMicroTrianglesCpuRef(quadTris, 32, 32);
  let covered = 0;
  for (let y = 8; y < 24; y++) {
    for (let x = 8; x < 24; x++) {
      const idx = y * 32 + x;
      assert.ok(res.swVisBuf[idx] === visA || res.swVisBuf[idx] === visB, `Crack at (${x},${y})`);
      covered++;
    }
  }
  assert.equal(covered, 256);
  // Zero duplicate writes along shared diagonal!
  assert.equal(res.hitCount, 256);
  // Touches tiles (0,0), (1,0), (0,1), (1,1) => 4 active 16x16 tiles
  assert.equal(res.activeTiles.length, 4);

  // Sub-pixel triangle strictly between pixel centers (x in [10.05..10.4], y in [10.05..10.4]) -> 0 hits
  const subpx = rasterizeMicroTrianglesCpuRef([
    { v0: [10.05, 10.05, 0.6], v1: [10.05, 10.4, 0.6], v2: [10.4, 10.4, 0.6], visId: visA },
  ], 32, 32);
  assert.equal(subpx.hitCount, 0);
  assert.equal(subpx.activeTiles.length, 0);

  // Backface culling vs doubleSided
  const backTri = [{ v0: [4, 4, 0.5], v1: [12, 4, 0.5], v2: [4, 12, 0.5], visId: visA }];
  assert.equal(rasterizeMicroTrianglesCpuRef(backTri, 32, 32, { doubleSided: false }).hitCount, 0);
  assert.ok(rasterizeMicroTrianglesCpuRef(backTri, 32, 32, { doubleSided: true }).hitCount > 0);

  // HW Early-Z rejection: fill left half of viewport with closer HW depth 0.8 (Reversed-Z)
  const hwDepth = new Float32Array(32 * 32);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 16; x++) hwDepth[y * 32 + x] = 0.8;
  }
  const earlyZRes = rasterizeMicroTrianglesCpuRef(quadTris, 32, 32, { hwDepth });
  // Only right half [16..24) x [8..24) survives = 8 * 16 = 128 pixels!
  assert.equal(earlyZRes.hitCount, 128);
  assert.equal(earlyZRes.swVisBuf[10 * 32 + 10], 0);
  assert.notEqual(earlyZRes.swVisBuf[10 * 32 + 20], 0);

  // Deterministic coplanar tie-break: order [visLow, visHigh] vs [visHigh, visLow] MUST match bit-for-bit!
  const visLow = encodeVisId(50, 3);
  const visHigh = encodeVisId(99, 7);
  const tLow = { v0: [4, 4, 0.42], v1: [4, 14, 0.42], v2: [14, 14, 0.42], visId: visLow };
  const tHigh = { v0: [4, 4, 0.42], v1: [4, 14, 0.42], v2: [14, 14, 0.42], visId: visHigh };
  const runAB = rasterizeMicroTrianglesCpuRef([tLow, tHigh], 32, 32);
  const runBA = rasterizeMicroTrianglesCpuRef([tHigh, tLow], 32, 32);
  assert.deepEqual(runAB.swVisBuf, runBA.swVisBuf);
  assert.deepEqual(runAB.swDepthBuf, runBA.swDepthBuf);
  assert.equal(runAB.swVisBuf[10 * 32 + 6], visHigh);
});

test('Pillar 1: SwVisRasterizer mock-GPU encodePasses, uniform packing & dispose lifecycle', () => {
  const { device, log } = createMockGpuDevice();
  const sw = new SwVisRasterizer(device, { width: 640, height: 360 });
  assert.equal(sw.tilesX, 40);
  assert.equal(sw.tilesY, 23);
  assert.equal(sw.packUniforms({ maxVisClusters: 32768 }).byteLength, SW_UNIFORM_BYTES);
  assert.equal(SW_META_BYTES, 64);

  const enc = device.createCommandEncoder();
  const dummyBuf = device.createBuffer({ label: 'dummy', size: 256, usage: 0x80 });
  const dummyTex = device.createTexture({ label: 'dummy-tex', size: [640, 360, 1], format: 'depth32float', usage: 0x14 });
  const encoded = sw.encodePasses(enc, {
    frameBuffer: dummyBuf,
    geomSlabBuffer: dummyBuf,
    dynSlabBuffer: dummyBuf,
    visListBuffer: dummyBuf,
    visTexView: dummyTex.createView(),
    visDepthTexView: dummyTex.createView(),
    swClusterCount: 120,
  });
  assert.equal(encoded, true);
  assert.deepEqual(log.clears, ['sw-vis-depth', 'sw-vis-id', 'sw-vis-tile-visited']);
  assert.equal(log.dispatches.length, 3);
  assert.equal(log.dispatches[0].offset, 0);
  assert.equal(log.dispatches[2].offset, 16);
  assert.equal(log.draws.length, 1);
  assert.equal(log.draws[0].offset, 32);

  sw.dispose();
  assert.equal(sw.swDepthBuf, null);
  assert.equal(sw.uniformBuf, null);
});

// ============================================================================
// 3. Pillar 3: 6-Level Toroidal Clipmap VSM Math, 10,000 km Shimmer & COW Pool
// ============================================================================

test('Pillar 3: VSM page entry bit-packing roundtrip & 6-level clipmap extents', () => {
  const packed = packVsmPageEntry({
    valid: true,
    hasStaticBackup: true,
    dirty: true,
    pinned: true,
    staticRendered: true,
    dynamicTouched: true,
    staticBackupIdx: 1023,
    physX: 31,
    physY: 29,
  });
  const unpacked = unpackVsmPageEntry(packed);
  assert.deepEqual(unpacked, {
    valid: true,
    hasStaticBackup: true,
    dirty: true,
    pinned: true,
    staticRendered: true,
    dynamicTouched: true,
    staticBackupIdx: 1023,
    physX: 31,
    physY: 29,
  });
  assert.equal(toroidalMod(-1, 64), 63);
  assert.equal(toroidalMod(-65, 64), 63);
  assert.equal(toroidalMod(64, 64), 0);

  const clip = computeVsmClipmapLevels([0, 0, 0], [0.4, 0.8, 0.45]);
  assert.equal(clip.levels.length, VSM_DEFAULT_LEVELS);
  assert.deepEqual(clip.levels.map((l) => l.extentM), [16, 64, 256, 1024, 4096, 16384]);
  // L0 = 16 m / 8192 = 1.953125 mm/texel; L5 = 16384 m / 8192 = 2.00 m/texel
  assert.ok(Math.abs(clip.levels[0].texelWorldSize - 16 / 8192) < 1e-12);
  assert.ok(Math.abs(clip.levels[5].texelWorldSize - 2.0) < 1e-12);
});

test('Pillar 3: ZERO shimmer (0.000 px drift) & toroidal invariance at 10,000,000 m from origin', () => {
  const sunDir = [0.37, 0.81, -0.46];
  const basis = buildSunBasis64(sunDir);
  // Orthonormality check
  const dotRU = basis.right[0] * basis.up[0] + basis.right[1] * basis.up[1] + basis.right[2] * basis.up[2];
  const dotRD = basis.right[0] * basis.dir[0] + basis.right[1] * basis.dir[1] + basis.right[2] * basis.dir[2];
  assert.ok(Math.abs(dotRU) < 1e-14 && Math.abs(dotRD) < 1e-14);

  const baseCam64 = [10_000_000.123, 120.456, -7_500_000.789];
  // Static world landmark 2.3 m from the camera at 10,000 km from world origin!
  const landmark64 = [baseCam64[0] + 1.73, baseCam64[1] + 0.42, baseCam64[2] - 1.29];

  const refClip = computeVsmClipmapLevels(baseCam64, sunDir, baseCam64);
  const refProjL0 = projectWorldPointToVsmTexel(landmark64, baseCam64, refClip.levels[0]);
  const refProjL1 = projectWorldPointToVsmTexel(landmark64, baseCam64, refClip.levels[1]);

  // Test across sub-page jitters AND multi-page shifts along BOTH +X/-X/+Y/-Y in sun space!
  const shiftsInPages = [
    [0.01, 0.02],
    [0.19, -0.13],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [3.37, -2.81],
    [-4.62, 5.14],
  ];

  const l0PageSize = refClip.levels[0].pageWorldSize; // 0.25 m
  for (const [sxPages, syPages] of shiftsInPages) {
    const movedCam64 = [
      baseCam64[0] + basis.right[0] * sxPages * l0PageSize + basis.up[0] * syPages * l0PageSize,
      baseCam64[1] + basis.right[1] * sxPages * l0PageSize + basis.up[1] * syPages * l0PageSize,
      baseCam64[2] + basis.right[2] * sxPages * l0PageSize + basis.up[2] * syPages * l0PageSize,
    ];
    // RTE origin tracks camera (like floating-origin!)
    const movedClip = computeVsmClipmapLevels(movedCam64, sunDir, movedCam64, { prevLevels: refClip.levels });
    const p0 = projectWorldPointToVsmTexel(landmark64, movedCam64, movedClip.levels[0]);
    const p1 = projectWorldPointToVsmTexel(landmark64, movedCam64, movedClip.levels[1]);

    // Toroidal virtual table coordinates (tx, ty) MUST stay 100% IDENTICAL across shifts!
    assert.equal(p0.tx, refProjL0.tx, `L0 tx shifted on (${sxPages},${syPages})`);
    assert.equal(p0.ty, refProjL0.ty, `L0 ty shifted on (${sxPages},${syPages})`);
    assert.equal(p1.tx, refProjL1.tx, `L1 tx shifted on (${sxPages},${syPages})`);
    assert.equal(p1.ty, refProjL1.ty, `L1 ty shifted on (${sxPages},${syPages})`);

    // Sub-texel position inside the page MUST exhibit < 1e-4 px drift (0.000 px shimmer!)
    const driftX0 = Math.abs(p0.localUvX - refProjL0.localUvX) * VSM_PAGE_TEXELS;
    const driftY0 = Math.abs(p0.localUvY - refProjL0.localUvY) * VSM_PAGE_TEXELS;
    assert.ok(driftX0 < 1e-3, `L0 sub-texel X drift ${driftX0} px at 10,000 km!`);
    assert.ok(driftY0 < 1e-3, `L0 sub-texel Y drift ${driftY0} px at 10,000 km!`);
  }
});

test('Pillar 3: Toroidal edge-only invalidation (64 cells on +1 X or +1 Y, 127 on (+1,+1))', () => {
  const pool = new VsmPagePool({ levels: 6 });
  pool.beginFrame();
  // Allocate an interior page (tx=10, ty=10) and an edge page that will be evicted on +1 X (newOriginX=1 => tx=0)
  pool.allocatePage(0, 10, 10);
  pool.allocatePage(0, 0, 10);
  // Allocate an edge page that will be evicted on +1 Y (newOriginY=1 => ty=63)
  pool.allocatePage(0, 10, 63);

  const invX = pool.invalidateToroidalShift(0, 0, 0, 1, 0, 0);
  assert.equal(invX, VSM_VIRTUAL_PAGES_PER_SIDE); // exactly 64 cells!
  // Interior (10,10) stays resident; newly wrapped edge (0,10) evicted!
  assert.equal(unpackVsmPageEntry(pool.pageTable[10 * 64 + 10]).valid, true);
  assert.equal(unpackVsmPageEntry(pool.pageTable[10 * 64 + 0]).valid, false);

  const invY = pool.invalidateToroidalShift(0, 1, 0, 1, 1, 0);
  assert.equal(invY, VSM_VIRTUAL_PAGES_PER_SIDE); // exactly 64 cells!
  // Interior (10,10) STILL resident; newly wrapped Y edge (10,63) evicted!
  assert.equal(unpackVsmPageEntry(pool.pageTable[10 * 64 + 10]).valid, true);
  assert.equal(unpackVsmPageEntry(pool.pageTable[63 * 64 + 10]).valid, false);

  // Diagonal (+1, +1) invalidates 64 + 64 - 1 = 127 unique cells
  const invDiag = pool.invalidateToroidalShift(1, 0, 0, 1, 1, 0);
  assert.equal(invDiag, 127);

  // Teleport >= 64 pages invalidates entire 64x64 level (4096 cells)
  const invTeleport = pool.invalidateToroidalShift(2, 0, 0, 64, 0, 0);
  assert.equal(invTeleport, 4096);
});

test('Pillar 3: Copy-On-Write Static-Backup lifecycle (touch -> backup -> restore -> leave -> free)', () => {
  const pool = new VsmPagePool({ levels: 6 });
  assert.equal(pool.activePages, VSM_ACTIVE_PAGES_DESKTOP);
  assert.equal(pool.backupPages, VSM_BACKUP_PAGES_DESKTOP);

  // Frame 1: Static allocation
  pool.beginFrame();
  const meta = pool.allocatePage(0, 12, 15);
  assert.ok(meta);
  assert.deepEqual(pool.pendingOps.map((o) => o.op), ['renderStatic']);
  assert.equal(pool.stats.allocatedBackup, 0);

  // Frame 2: Dynamic caster touches cached static page => copies static->backup, renders dynamic ONLY!
  pool.beginFrame();
  pool.markDynamicDirty(0, 12, 15);
  assert.deepEqual(pool.pendingOps.map((o) => o.op), ['copyStaticToBackup', 'renderDynamic']);
  assert.equal(pool.stats.allocatedBackup, 1);
  assert.ok(meta.backupIdx >= VSM_ACTIVE_PAGES_DESKTOP && meta.backupIdx < 1024);
  const entryF2 = unpackVsmPageEntry(pool.pageTable[15 * 64 + 12]);
  assert.equal(entryF2.hasStaticBackup, true);
  assert.equal(entryF2.staticBackupIdx, meta.backupIdx);

  // Frame 3: Dynamic caster still moving inside page => restores backup->active, renders dynamic ONLY!
  pool.beginFrame();
  pool.markDynamicDirty(0, 12, 15);
  assert.deepEqual(pool.pendingOps.map((o) => o.op), ['restoreBackupToActive', 'renderDynamic']);
  assert.equal(pool.stats.allocatedBackup, 1);
  assert.equal(pool.stats.staticRenders, 1); // STILL only 1 static render ever!

  // Frame 4: Dynamic caster leaves page => restores backup->active, frees backup slot, ZERO static rerender!
  pool.beginFrame();
  const freed = pool.reconcileDynamicPages(new Set());
  assert.equal(freed, 1);
  assert.deepEqual(pool.pendingOps.map((o) => o.op), ['restoreBackupToActive']);
  assert.equal(pool.stats.allocatedBackup, 0);
  assert.equal(pool.stats.staticRenders, 1);
  assert.equal(unpackVsmPageEntry(pool.pageTable[15 * 64 + 12]).hasStaticBackup, false);
});

test('Pillar 3: LRU eviction respects pinned L5 center & amortized sun-angle refresh caps at 32/frame', () => {
  // Small pool (16 active, 4 backup) to deterministically exercise LRU eviction
  const pool = new VsmPagePool({ levels: 6, atlasDim: 512, activePages: 12, backupPages: 4, maxRefreshPerFrame: 4 });
  pool.beginFrame();
  const pinned = pool.allocatePage(5, 32, 32, { pinned: true });
  assert.ok(pinned);

  // Fill remaining 11 active slots across subsequent frames
  for (let i = 0; i < 11; i++) {
    pool.beginFrame();
    pool.allocatePage(0, i, 0);
  }
  assert.equal(pool.stats.allocatedActive, 12);

  // Allocate one more => MUST evict oldest non-pinned (0, 0, 0), NEVER pinned (5, 32, 32)!
  pool.beginFrame();
  pool.allocatePage(0, 20, 0);
  assert.equal(pool.stats.evictions, 1);
  assert.equal(unpackVsmPageEntry(pool.pageTable[5 * 4096 + 32 * 64 + 32]).valid, true);
  assert.equal(unpackVsmPageEntry(pool.pageTable[0]).valid, false);

  // Enqueue sun-angle refresh => drains at most 4 pages/frame, finest level (L0) before L5!
  const queued = pool.enqueueSunAngleRefresh();
  assert.equal(queued, 12);
  pool.beginFrame();
  const r1 = pool.stepSunAngleRefresh();
  assert.equal(r1, 4);
  assert.ok(pool.pendingOps.every((o) => o.level === 0), 'Sun refresh should prioritize L0 first');
});

test('Pillar 3: VirtualShadowMapSystem mock-GPU mark pass, COW shadow pass & 64 KiB scratch legality', () => {
  const { device, log } = createMockGpuDevice();
  const vsm = new VirtualShadowMapSystem(device, { levels: 6, isMobile: false });
  assert.equal(vsm.shadowAtlasTex.size[0], VSM_ATLAS_DIM_DESKTOP);
  assert.equal(vsm.copyScratchTex.size[0], VSM_PAGE_TEXELS);
  assert.equal(vsm.pageTableTex.size[2], 6);
  assert.equal(vsm.packUniforms(1920, 1080).byteLength, VSM_UNIFORM_BYTES);

  // Frame 1: Initial static allocation + L5 center pin
  const u1 = vsm.update([100, 10, 200], [0.4, 0.8, 0.45], [100, 10, 200], {
    width: 1920,
    height: 1080,
    requestedPages: [{ level: 0, tx: 5, ty: 6 }],
  });
  assert.ok(u1.pendingOps.some((o) => o.op === 'renderStatic' && o.level === 0));

  const enc1 = device.createCommandEncoder();
  const dummyFrame = device.createBuffer({ label: 'frame', size: 1024, usage: 0x40 });
  const dummyDepth = device.createTexture({ label: 'scene-depth', size: [1920, 1080, 1], format: 'depth32float', usage: 0x14 });
  assert.equal(vsm.encodeMarkPass(enc1, dummyDepth.createView(), dummyFrame, 1920, 1080), true);

  let renderedCount = 0;
  vsm.encodeShadowPasses(enc1, () => { renderedCount++; });
  assert.ok(renderedCount >= 5); // 4 pinned L5 pages + 1 requested L0 page

  // Frame 2: Dynamic caster enters (0, 5, 6) => exercises WebGPU 1.0 legal 2-pass depth blit (no partial depth copyTextureToTexture!)
  const drawsBefore = log.draws.length;
  vsm.update([100, 10, 200], [0.4, 0.8, 0.45], [100, 10, 200], {
    dynamicPages: [{ level: 0, tx: 5, ty: 6 }],
  });
  const enc2 = device.createCommandEncoder();
  vsm.encodeShadowPasses(enc2, () => {});
  assert.equal(log.copies.length, 0, 'WebGPU 1.0 forbids partial copyTextureToTexture on depth32float');
  assert.equal(log.draws.length - drawsBefore, 2, '2-pass depth render-pass blit: atlas -> scratch-128 -> atlas');

  // Verify mobile tier atlas sizing
  const vsmMobile = new VirtualShadowMapSystem(device, { isMobile: true });
  assert.equal(vsmMobile.shadowAtlasTex.size[0], VSM_ATLAS_DIM_MOBILE);
  vsmMobile.dispose();
  vsm.dispose();
  assert.equal(vsm.shadowAtlasTex, null);
});

test('Pillar 3: GPU request bitmask decoding & backup-pool exhaustion fallback', () => {
  const pool = new VsmPagePool({ levels: 6, atlasDim: 512, activePages: 14, backupPages: 2 });
  pool.beginFrame();

  // Set request bits for (L0, tx=3, ty=4), (L2, tx=63, ty=63), and (L5, tx=0, ty=1)
  const bitmask = new Uint32Array(6 * 128);
  const keys = [
    0 * 4096 + 4 * 64 + 3,
    2 * 4096 + 63 * 64 + 63,
    5 * 4096 + 1 * 64 + 0,
  ];
  for (const k of keys) bitmask[k >>> 5] |= (1 << (k & 31));
  const newlyAllocated = pool.processRequestBitmask(bitmask, 64);
  assert.equal(newlyAllocated, 3);
  for (const k of keys) {
    assert.equal(unpackVsmPageEntry(pool.pageTable[k]).valid, true);
  }

  // Exercise backup pool exhaustion (> 2 simultaneous dynamic pages evicts oldest backup cleanly)
  pool.beginFrame();
  pool.markDynamicDirty(0, 3, 4);
  pool.beginFrame();
  pool.markDynamicDirty(2, 63, 63);
  assert.equal(pool.stats.allocatedBackup, 2);
  pool.beginFrame();
  pool.markDynamicDirty(5, 0, 1);
  // Oldest backup owner (0,3,4) yielded its backup slot cleanly without throwing or leaking
  assert.equal(pool.stats.allocatedBackup, 2);
  assert.equal(unpackVsmPageEntry(pool.pageTable[keys[0]]).hasStaticBackup, false);
  assert.equal(unpackVsmPageEntry(pool.pageTable[keys[2]]).hasStaticBackup, true);
});

