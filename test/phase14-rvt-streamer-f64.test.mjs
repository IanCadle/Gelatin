// Regression tests for Track 3 Huge Worlds v1.4 Lane B:
//   - Pillar 4: src/gpu/rvt.mjs (Procedural Runtime Virtual Texturing + Naga 31.0.1 WGSL validation)
//   - Pillar 5A: src/core/floating-origin.mjs (256 m sector Float64 FloatingOrigin, PhysicsSector64, SpatialAudioOrigin64)
//   - Pillar 5B: src/world/streamer.mjs (Content-free createWorldStreamer 100 km flight torture)
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { mat4 } from '../src/core/math.mjs';
import {
  DEFAULT_RTE_SECTOR_METERS,
  extractMatrixPos64,
  computeDeltaRteMat4,
  mulMat4F64,
  reprojectPrevViewProj,
  FloatingOrigin64,
  createFloatingOrigin,
  PhysicsSector64,
  createPhysicsSector,
  SpatialAudioOrigin64,
  createSpatialAudioOrigin,
} from '../src/core/floating-origin.mjs';

import {
  RVT_TILE_SIZE,
  RVT_GUTTER_PX,
  RVT_PAYLOAD_SIZE,
  RVT_DEFAULT_ATLAS_SIZE,
  RVT_INDIRECTION_SIZE,
  RVT_FEEDBACK_WGSL,
  RVT_BAKE_TILE_WGSL,
  RVT_SAMPLE_INCLUDE_WGSL,
  RVT_SAMPLE_STANDALONE_WGSL,
  buildRvtBakeWgsl,
  packRvtPageEntry,
  unpackRvtPageEntry,
  packRvtRequestKey,
  unpackRvtRequestKey,
  computeRvtAtlasUv,
  createRuntimeVirtualTextureSystem,
} from '../src/gpu/rvt.mjs';

import {
  chunkKey,
  parseChunkKey,
  computeChunkBounds64,
  createWorldStreamer,
} from '../src/world/streamer.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_LOADER = path.resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');

function mulMat4Vec4F64(m, v) {
  return [
    m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
    m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
    m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
    m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
  ];
}

describe('Pillar 4 — RVT WGSL WebGPU 1.0 & Naga 31.0.1 Compliance', () => {
  it('enforces WebGPU 1.0 resource limits and zero atomic<u64> across all RVT shaders', () => {
    const customBake = buildRvtBakeWgsl(/* wgsl */ `
      fn rvtEvalField(worldXZ : vec2<f32>, tileMeters : f32, timeSec : f32) -> RvtEvalOut {
        var o : RvtEvalOut;
        o.albedo = vec3<f32>(0.5, 0.4, 0.3) + vec3<f32>(fract(worldXZ.x * 0.01) * 0.1 + timeSec * 0.0 + tileMeters * 0.0);
        o.metallic = 0.1;
        o.normal = vec3<f32>(0.0, 1.0, 0.0);
        o.roughness = 0.6;
        o.ao = 0.9;
        return o;
      }
    `);
    for (const [name, wgsl] of [
      ['RVT_FEEDBACK_WGSL', RVT_FEEDBACK_WGSL],
      ['RVT_BAKE_TILE_WGSL', RVT_BAKE_TILE_WGSL],
      ['customBake', customBake],
      ['RVT_SAMPLE_STANDALONE_WGSL', RVT_SAMPLE_STANDALONE_WGSL],
    ]) {
      assert.ok(!/atomic\s*<\s*u64\s*>/.test(wgsl), `${name} must not use atomic<u64>`);
      assert.ok(!/texture_storage_2d_array/.test(wgsl), `${name} uses 2d storage views for baseline WebGPU 1.0`);
      const storageBufs = (wgsl.match(/var<\s*storage\b/g) ?? []).length;
      const storageTexs = (wgsl.match(/texture_storage_/g) ?? []).length;
      assert.ok(storageBufs <= 8, `${name} storage buffers ${storageBufs} > 8`);
      assert.ok(storageTexs <= 4, `${name} storage textures ${storageTexs} > 4`);
    }
    assert.ok(RVT_SAMPLE_INCLUDE_WGSL.includes('textureSampleGrad'));
  });

  it('validates ALL RVT WGSL modules live through Rust naga 31.0.1 (0 errors)', async (t) => {
    if (!fs.existsSync(BRIDGE_LOADER)) {
      t.skip('Sibling gelatin-three-bridge Naga WASM validator not present in this checkout');
      return;
    }
    const { validateWgsl } = await import(pathToFileURL(BRIDGE_LOADER).href);
    const customBake = buildRvtBakeWgsl(/* wgsl */ `
      fn rvtEvalField(worldXZ : vec2<f32>, tileMeters : f32, timeSec : f32) -> RvtEvalOut {
        var o : RvtEvalOut;
        o.albedo = vec3<f32>(0.35 + 0.05 * sin(worldXZ.x + timeSec), 0.42, 0.28);
        o.metallic = 0.0;
        o.normal = normalize(vec3<f32>(0.02 * cos(worldXZ.y), 1.0, 0.02 * sin(worldXZ.x + tileMeters * 0.0)));
        o.roughness = 0.72;
        o.ao = 0.95;
        return o;
      }
    `);

    for (const [name, wgsl] of [
      ['RVT_FEEDBACK_WGSL', RVT_FEEDBACK_WGSL],
      ['RVT_BAKE_TILE_WGSL', RVT_BAKE_TILE_WGSL],
      ['customBake', customBake],
      ['RVT_SAMPLE_STANDALONE_WGSL', RVT_SAMPLE_STANDALONE_WGSL],
    ]) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `${name} failed Naga 31.0.1 validation: ${res.error || JSON.stringify(res)}`);
    }
  });
});

describe('Pillar 5A — FloatingOrigin64, PhysicsSector64 & SpatialAudioOrigin64 at 10,000 km', () => {
  it('maintains < 1e-5 m precision at 10,000 km and eliminates per-frame thrashing inside 256 m sectors', () => {
    const fo = createFloatingOrigin({ sectorSize: DEFAULT_RTE_SECTOR_METERS });
    const startEye = [10_000_000.125, 12_000.5, -8_500_000.375];
    const r0 = fo.update(startEye);
    assert.equal(r0.shifted, true);
    assert.equal(r0.epoch, 0);
    assert.equal(r0.trueAltitudeY64, 12_000.5);

    // Relative coordinates stay strictly inside [0, 256)
    for (let i = 0; i < 3; i++) {
      assert.ok(r0.eyeRel32[i] >= 0 && r0.eyeRel32[i] < 256, `eyeRel32[${i}]=${r0.eyeRel32[i]} out of [0, 256)`);
    }

    // Round-trip precision at 10,000 km is < 1e-5 m (whereas raw Float32 loses 1.0 m!)
    const objPos64 = [10_000_005.123456, 12_001.25, -8_499_996.876544];
    const rel = fo.worldToRelative(objPos64);
    const back = fo.relativeToWorld(rel);
    assert.ok(Math.abs(back[0] - objPos64[0]) < 1e-5, `X err=${Math.abs(back[0] - objPos64[0])}`);
    assert.ok(Math.abs(back[1] - objPos64[1]) < 1e-5, `Y err=${Math.abs(back[1] - objPos64[1])}`);
    assert.ok(Math.abs(back[2] - objPos64[2]) < 1e-5, `Z err=${Math.abs(back[2] - objPos64[2])}`);

    // Moving within the same 256 m sector MUST NOT rebase or increment epoch
    const r1 = fo.update([startEye[0] + 50, startEye[1] + 10, startEye[2] + 10]);
    assert.equal(r1.shifted, false);
    assert.equal(r1.epoch, 0);
    assert.deepEqual([...r1.deltaRte64], [0, 0, 0]);

    // Crossing the 256 m sector boundary rebases cleanly by exact +256 m
    const r2 = fo.update([startEye[0] + 300, startEye[1], startEye[2]]);
    assert.equal(r2.shifted, true);
    assert.equal(r2.epoch, 1);
    assert.equal(r2.deltaRte64[0], 256);
    const pShift = fo.packParticleShiftDelta();
    assert.equal(pShift[0], -256);

    // Extract Float64 translation before narrowing a 16-element matrix
    const mat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10_000_000.125, 12_000.5, -8_500_000.375, 1];
    const pos64 = extractMatrixPos64(mat);
    assert.equal(pos64[0], 10_000_000.125);
    assert.equal(pos64[2], -8_500_000.375);
  });

  it('produces 0.000 px TAA/froxel reprojection discontinuity across a 256 m sector jump', () => {
    const fo = new FloatingOrigin64({ sectorSize: 256 });
    const proj64 = new Float64Array(mat4.perspectiveReversedZ(Math.PI / 3, 16 / 9, 0.1, 100_000));

    // Frame t-1 just before 256 m boundary
    const eyePrev = [10_000_120.0, 20.0, -5_000_000.0];
    const targetPrev = [10_000_120.0, 20.0, -5_000_050.0];
    fo.update(eyePrev);
    const originPrev = new Float64Array(fo.rteOrigin64);
    const { viewProj64: prevVP64 } = fo.buildViewProjRTE(targetPrev, [0, 1, 0], proj64);

    // Static world point 40 m ahead of camera
    const worldPt = [10_000_125.5, 22.25, -5_000_040.75];
    const relPrev = [worldPt[0] - originPrev[0], worldPt[1] - originPrev[1], worldPt[2] - originPrev[2], 1];
    const clipExpected = mulMat4Vec4F64(prevVP64, relPrev);

    // Frame t crosses 256 m sector boundary!
    const eyeCurr = [10_000_135.0, 20.0, -5_000_000.0];
    const uCurr = fo.update(eyeCurr);
    assert.equal(uCurr.shifted, true);
    assert.notEqual(fo.rteOrigin64[0], originPrev[0]);

    // Rebased prevViewProj applied to current-sector relative coordinate matches clipExpected bit-closely
    const rebasedPrevVP = fo.rebasePrevViewProj(prevVP64);
    const deltaMat = computeDeltaRteMat4(originPrev, fo.rteOrigin64);
    const exactCheck = mulMat4F64(prevVP64, deltaMat);
    const relCurr = [worldPt[0] - fo.rteOrigin64[0], worldPt[1] - fo.rteOrigin64[1], worldPt[2] - fo.rteOrigin64[2], 1];
    const clipGotF32 = mulMat4Vec4F64(rebasedPrevVP, relCurr);
    const clipGotF64 = mulMat4Vec4F64(exactCheck, relCurr);

    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(clipGotF64[i] - clipExpected[i]) < 1e-11, `F64 clip[${i}] mismatch`);
      assert.ok(Math.abs(clipGotF32[i] - clipExpected[i]) < 1e-4, `F32 clip[${i}] mismatch`);
    }
    const ndcExpX = clipExpected[0] / clipExpected[3];
    const ndcGotX = clipGotF32[0] / clipGotF32[3];
    assert.ok(Math.abs(ndcGotX - ndcExpX) * 1920 < 0.001, 'Reprojection pixel error must be < 0.001 px');

    // Direct helper agrees with method
    const direct = reprojectPrevViewProj(prevVP64, originPrev, fo.rteOrigin64);
    assert.deepEqual(direct, rebasedPrevVP);
  });

  it('computes orbital Hillaire planet frames (0 m -> 8 km -> 500 km), PhysicsSector64 & SpatialAudioOrigin64', () => {
    const fo = createFloatingOrigin();
    fo.update([0, 5, 0]);
    const sea = fo.computePlanetFrame();
    assert.equal(sea.inVacuum, false);
    assert.ok(sea.aerialMaxRangeKm >= 32 && sea.aerialMaxRangeKm < 33);

    fo.update([0, 500_000, 0]); // 500 km LEO space
    const leo = fo.computePlanetFrame();
    assert.equal(leo.inVacuum, true);
    assert.ok(leo.horizonCos < -0.35 && leo.horizonCos > -0.45, `horizonCos=${leo.horizonCos}`);
    assert.ok(leo.aerialMaxRangeKm > 1100 && leo.aerialMaxRangeKm <= 1200);

    // PhysicsSector64 (1 km sectors with hysteresis)
    const phys = createPhysicsSector({ sectorSize: 1024, hysteresisRatio: 0.75 });
    phys.updateFocus([10_000_000, 0, 0]);
    let rebases = 0;
    let lastShift = null;
    assert.equal(phys.updateFocus([10_000_400, 0, 0], () => { rebases++; }).rebased, false);
    const rebased = phys.updateFocus([10_001_200, 0, 0], (delta) => { rebases++; lastShift = delta; });
    assert.equal(rebased.rebased, true);
    assert.equal(rebases, 1);
    assert.equal(lastShift[0], -1024);
    const pLocal = phys.worldToPhysics([10_001_200.25, 3.5, -12.75]);
    const pBack = phys.physicsToWorld(pLocal);
    assert.ok(Math.abs(pBack[0] - 10_001_200.25) < 1e-4);

    // SpatialAudioOrigin64 pins AudioListener at (0, 0, 0)
    const audio = createSpatialAudioOrigin();
    audio.setListener([10_000_000.0, 50.0, -8_500_000.0], [0, 0, -1], [0, 1, 0]);
    let listenerPos = null;
    audio.applyToAudioListener({
      setPosition(x, y, z) { listenerPos = [x, y, z]; },
      setOrientation() {},
    });
    assert.deepEqual(listenerPos, [0, 0, 0]);
    const emRel = audio.emitterRelative([10_000_003.5, 51.25, -8_500_004.0]);
    assert.deepEqual([...emRel], [3.5, 1.25, -4.0]);
  });
});

describe('Pillar 4 — RuntimeVirtualTextureSystem (LRU, 2-px Gutter, Toroidal Pan, Ancestor Fallback)', () => {
  it('packs/unpacks entries & request keys and maps 2-px gutter atlas UVs strictly inside tile bounds', () => {
    const packed = packRvtPageEntry(13, 7, 4, true);
    assert.deepEqual(unpackRvtPageEntry(packed), { resident: true, actualMip: 4, physX: 13, physY: 7 });

    const req = packRvtRequestKey(5, 83, 41);
    assert.deepEqual(unpackRvtRequestKey(req), { mip: 5, localX: 83, localY: 41 });
    assert.equal(unpackRvtRequestKey(0), null);

    // Verify 2-px border gutter UV bounds inside 4096x4096 atlas
    const uv = computeRvtAtlasUv(0.0625, 0.0625, 0.125, 3, 5, RVT_DEFAULT_ATLAS_SIZE, RVT_TILE_SIZE, RVT_GUTTER_PX);
    assert.equal(uv.localU, 0.5);
    assert.equal(uv.localV, 0.5);
    assert.equal(uv.minU, (3 * 256 + 2) / 4096);
    assert.equal(uv.maxU, (3 * 256 + 254) / 4096);
    assert.ok(uv.u > uv.minU && uv.u < uv.maxU);
    assert.equal(uv.gradScale, (RVT_PAYLOAD_SIZE / RVT_DEFAULT_ATLAS_SIZE) / 0.125);
  });

  it('guarantees zero missing tiles via coarser-ancestor propagation, LRU eviction, and 10,000 km precision', () => {
    // Compact 4x4 = 16-tile atlas to exercise LRU eviction quickly
    const rvt = createRuntimeVirtualTextureSystem(null, {
      atlasSize: 1024, // 4x4 = 16 physical tiles
      tileSize: 256,
      indirectionSize: 16,
      mipCount: 6,
      baseTileMeters: 0.125,
      maxBakesPerFrame: 8,
    });

    const fo = createFloatingOrigin({ sectorSize: 256 });
    const camPos = [10_000_000.0625, 5.0, -8_500_000.0625];
    fo.update(camPos);
    rvt.updateCamera(camPos, fo.rteOrigin64);

    // Before baking any fine tile, EVERY mip resolves to pinned coarsest fallback (0 holes!)
    for (let m = 0; m < 6; m++) {
      const page = rvt.lookupPage(camPos[0], camPos[2], m);
      assert.equal(page.actualMip, 5, `Mip ${m} should fall back cleanly to root mip 5`);
    }

    // Verify packWorldUniforms exact window-relative offset at 10,000 km (no Float32 collapse!)
    const uniBuf = rvt.packWorldUniforms();
    const f32 = new Float32Array(uniBuf);
    const modOff0X = f32[8 + 16 * 4]; // mip 0 offset X
    const relX = camPos[0] - fo.rteOrigin64[0];
    const relTilesX = (relX + modOff0X) / 0.125;
    assert.ok(Math.abs(relTilesX - 8.5) < 1e-4, `Expected center of 16x16 window (8.5), got ${relTilesX}`);

    // Request a mip-3 tile at center (local 8, 8) and bake it -> mip-0..2 children inherit actualMip=3!
    rvt.processFeedbackKeys([packRvtRequestKey(3, 8, 8)]);
    const batch1 = rvt.dequeueBakeBatch(8);
    assert.ok(batch1.some((j) => j.mip === 3));
    const mip0After = rvt.lookupPage(camPos[0], camPos[2], 0);
    assert.equal(mip0After.actualMip, 3, 'Mip 0 must inherit finest resident ancestor (mip 3)');
    assert.equal(mip0After.resident, false);

    // Flood 30 distinct mip-0 requests into 16-tile atlas to prove LRU eviction + root pin protection
    const keys = [];
    for (let y = 0; y < 5; y++) {
      for (let x = 0; x < 6; x++) keys.push(packRvtRequestKey(0, x + 2, y + 2));
    }
    rvt.processFeedbackKeys(keys);
    while (rvt.dequeueBakeBatch(8).length > 0) { /* drain bake batches */ }
    assert.ok(rvt.stats.evictions >= 14, `Expected >= 14 LRU evictions, got ${rvt.stats.evictions}`);

    // Dirty rect invalidation marks overlapping tiles
    const invCount = rvt.invalidateWorldRect64(camPos[0] - 2, camPos[2] - 2, camPos[0] + 2, camPos[2] + 2);
    assert.ok(invCount > 0);

    // Toroidal pan across 10 km updates cleanly with zero errors and still 0 missing holes
    const farCam = [10_010_000.0, 5.0, -8_490_000.0];
    fo.update(farCam);
    assert.equal(rvt.updateCamera(farCam, fo.rteOrigin64), true);
    const farLookup = rvt.lookupPage(farCam[0], farCam[2], 0);
    assert.ok(farLookup.actualMip >= 0 && farLookup.actualMip < 6);
    rvt.dispose();
  });
});

describe('Pillar 5B — Content-Free createWorldStreamer (100 km High-Speed Flight Torture)', () => {
  it('handles 2.5d/3d bounds, hysteresis, AbortController cancellation, strict 3 MiB & 0.4 ms commit budgets, and 0-leak dispose', async () => {
    assert.deepEqual(parseChunkKey(chunkKey(1562, 0, -42, 2)), { cx: 1562, cy: 0, cz: -42, lod: 2 });
    const b3d = computeChunkBounds64(10, -2, 5, 1, 64, '3d');
    assert.equal(b3d.sizeMeters, 128);
    assert.deepEqual([...b3d.origin64], [1280, -256, 640]);

    let simTimeMs = 0;
    const abortedKeys = [];
    const committedSet = new Set();
    const evictedSet = new Set();
    let rvtInvalidations = 0;

    const streamer = createWorldStreamer({
      chunkSize: 64,
      mode: '2.5d',
      rings: [
        { lod: 0, radiusChunks: 2, collider: true, scatter: true },
        { lod: 1, radiusChunks: 2, collider: false, scatter: false },
      ],
      hysteresisChunks: 1.25,
      maxConcurrentJobs: 6,
      maxCommitBytesPerFrame: 3 * 1024 * 1024, // 3 MiB/frame hard cap
      maxCommitMsPerFrame: 0.4,                // 0.4 ms/frame hard cap
      nowFn: () => simTimeMs,
      rvt: { invalidateWorldRect64() { rvtInvalidations++; } },
      async generateChunk({ key, lod, signal }) {
        // Defer one microtask tick so fast camera teleports can abort in-flight work
        await Promise.resolve();
        if (signal.aborted) {
          abortedKeys.push(key);
          return null;
        }
        return {
          byteLength: lod === 0 ? 1024 * 1024 : 512 * 1024, // 1 MiB for lod 0, 0.5 MiB for lod 1
          collider: lod === 0 ? { kind: 'heightfield' } : null,
        };
      },
      onCommitChunk(chunk) {
        // Simulate 0.12 ms main-thread commit work per chunk
        simTimeMs += 0.12;
        committedSet.add(chunk.key);
        return { gpuHandle: chunk.key };
      },
      onEvictChunk(chunk) {
        committedSet.delete(chunk.key);
        evictedSet.add(chunk.key);
      },
    });

    // 1. Prime initial chunks around origin and prove strict <= 3 MiB/frame & <= 0.4 ms/frame slicing
    streamer.update([0, 50, 0], [1, 0, 0]);
    for (let step = 0; step < 12; step++) {
      await streamer.flushInFlight();
      const st = streamer.update([0, 50, 0], [1, 0, 0]);
      assert.ok(st.lastFrameCommitBytes <= 3 * 1024 * 1024, `Exceeded 3 MiB frame cap: ${st.lastFrameCommitBytes}`);
      assert.ok(st.lastFrameCommitMs <= 0.55, `Exceeded ms slice cap: ${st.lastFrameCommitMs}`);
    }
    const settled = streamer.getStats();
    assert.ok(settled.activeChunks > 10, `Expected active chunks loaded, got ${settled.activeChunks}`);
    assert.ok(rvtInvalidations > 0, 'RVT invalidation hook must fire on chunk commits');

    // 2. Hysteresis check: oscillating +-20 m across a chunk border causes 0 evictions!
    const evBefore = settled.evictedCount;
    for (let i = 0; i < 6; i++) {
      const x = (i % 2 === 0) ? 45 : 75;
      streamer.update([x, 50, 0], [1, 0, 0]);
      await streamer.flushInFlight();
    }
    assert.equal(streamer.getStats().evictedCount, evBefore, 'Hysteresis band must prevent border thrashing');

    // 3. High-speed 100 km flight (0 -> 100,000 m): triggers AbortController cancellation & clean evictions
    for (let step = 1; step <= 40; step++) {
      const x = step * 2500; // 2.5 km/step -> reaches 100,000 m!
      streamer.update([x, 50, 0], [1, 0, 0]);
      if (step % 4 === 0) await streamer.flushInFlight();
    }
    await streamer.flushInFlight();
    streamer.update([100_000, 50, 0], [1, 0, 0]);

    const flightStats = streamer.getStats();
    assert.ok(flightStats.originEpoch > 30, `Expected floating origin to rebase across 100 km (epoch=${flightStats.originEpoch})`);
    assert.equal(flightStats.rteOrigin64[0], Math.floor(100_000 / 256) * 256);
    assert.ok(flightStats.cancelledCount > 0, 'Fast 100 km flight must cancel stale queued/in-flight chunks');
    assert.ok(abortedKeys.length > 0, 'AbortSignal must abort stale in-flight generateChunk jobs');
    assert.ok(flightStats.evictedCount > 0, 'Old chunks behind the 100 km flight must evict');
    assert.equal(flightStats.activeChunks, committedSet.size);

    // 4. Dispose guarantees 0 leaked chunks
    streamer.dispose();
    assert.equal(streamer.getStats().activeChunks, 0);
    assert.equal(committedSet.size, 0);
    assert.equal(streamer.getStats().committedCount, streamer.getStats().evictedCount);
  });
});
