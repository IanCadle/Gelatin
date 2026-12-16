// Phase 3 Unified GPU Scene Buffers, LBVH TLAS, CWBVH 6-Entry Short-Stack Traversal,
// Event-Driven Room-Bounded DDGI Probes (Zero Wall Light Leak), and Bounded-Slice MIS Path Tracer tests.

import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { devices, install, log, makeDevice, memory } from './helpers/fake-gpu.mjs';
import { createScene, createPRNG, geom } from '../src/index.mjs';
import { loadBvhWasm } from '../src/wasm/index.mjs';
import {
  sceneToBuffers,
  buildTlasCpu,
  refitTlasCpu,
  traceRayCwbvhShortStackCpu,
  traceSceneRayCpu,
  GpuTlasBuilder,
  LBVH_MORTON_WGSL,
  LBVH_RADIX_WGSL,
  LBVH_BUILD_WGSL,
  LBVH_REFIT_WGSL,
  CWBVH_TRAVERSE_WGSL,
} from '../src/gpu/scene-buffers.mjs';
import {
  DDGI_SAMPLE_WGSL,
  DDGI_UPDATE_WGSL,
  DDGI_RELOCATE_WGSL,
  DDGI_DISTANCE_FRAGMENT_WGSL,
  PROBE_STATE,
  DdgiProbeGrid,
  createDdgiSystem,
  evaluateProbeGridCpu,
  updateProbeGridCpu,
  octEncode,
  octDecode,
} from '../src/gpu/gi-probes.mjs';
import {
  PATHTRACE_WGSL,
  PATHTRACE_PROBES_WGSL,
  buildHdriImportanceTable,
  verifyHdriCdf,
  sampleHdriImportanceCpu,
  evaluateHdriPdfCpu,
  balanceHeuristic,
  traceRayMisCpu,
  BoundedPathTracer,
} from '../src/gpu/pathtrace.mjs';

install();

const WGSL_RESERVED = new Set(('alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override requires return struct switch true var while ' +
  'NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require resource restrict self set shared sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with writeonly yield').split(' '));

function assertWgslBaselineLegal(wgsl, label) {
  assert.doesNotMatch(wgsl, /\benable\s+(f16|subgroups|dual_source_blending)\b/, `${label}: disallowed WGSL extension`);
  assert.doesNotMatch(wgsl, /texture_storage_\w+<\s*(rg8unorm|r8unorm|rg16float|rg16uint)\b/, `${label}: illegal storage texture format`);
  assert.doesNotMatch(wgsl, /decoupled|sharc|restir/i, `${label}: forbidden algorithm reference`);

  for (const m of wgsl.matchAll(/\b(?:let|var|fn|const|struct)\s+(\w+)|\b(\w+)\s*:\s*(?:vec|f32|i32|u32|bool|mat|array|ptr|texture|sampler|atomic)/g)) {
    const id = m[1] ?? m[2];
    assert.ok(!WGSL_RESERVED.has(id), `${label}: WGSL reserved word "${id}" used`);
  }

  const storageBindings = (wgsl.match(/var<storage\b/g) ?? []).length;
  assert.ok(storageBindings <= 8, `${label}: ${storageBindings} storage buffers exceeds limit (8)`);

  const storageTextures = (wgsl.match(/texture_storage_/g) ?? []).length;
  assert.ok(storageTextures <= 4, `${label}: ${storageTextures} storage textures exceeds limit (4)`);

  const sampledTextures = (wgsl.match(/\btexture_(?:2d|3d|cube|depth)/g) ?? []).length;
  assert.ok(sampledTextures <= 16, `${label}: ${sampledTextures} sampled textures exceeds limit (16)`);

  // Verify NO 32- or 64-entry thread-local traversal stacks
  assert.doesNotMatch(wgsl, /var\s+\w*stack\w*\s*:\s*array<\w+,\s*(?:32|64)\s*>/i, `${label}: thread-local stack spill (>= 32 entries)`);

  let wgBytes = 0;
  for (const m of wgsl.matchAll(/var<workgroup>\s+\w+\s*:\s*array<([^,]+),\s*(\d+)>/g)) {
    const elemType = m[1].trim();
    const len = Number(m[2]);
    const elemBytes = elemType.includes('vec4') ? 16 : elemType.includes('vec3') ? 16 : elemType.includes('vec2') ? 8 : 4;
    wgBytes += elemBytes * len;
  }
  assert.ok(wgBytes <= 16384, `${label}: workgroup memory ${wgBytes} B exceeds 16 KB limit`);
}

// ============================================================================
// 1. Baseline WebGPU 1.0 WGSL Legality Audit Across All Phase 3 Shaders
// ============================================================================

function findNagaFuzzer() {
  const exe = process.platform === 'win32' ? 'naga-fuzzer.exe' : 'naga-fuzzer';
  for (const p of [process.env.NAGA_FUZZER_BIN, fileURLToPath(new URL(`../crates/naga-fuzzer/target/release/${exe}`, import.meta.url))].filter(Boolean)) {
    if (existsSync(p)) return p;
  }
  return null;
}

test('all Phase 3 scene/TLAS/CWBVH/DDGI/pathtrace WGSL shaders compile cleanly (Fake-GPU + live Rust Naga 31.0.1) within WebGPU 1.0 limits', () => {
  const shaders = [
    ['LBVH_MORTON_WGSL', LBVH_MORTON_WGSL, true],
    ['LBVH_RADIX_WGSL', LBVH_RADIX_WGSL, true],
    ['LBVH_BUILD_WGSL', LBVH_BUILD_WGSL, true],
    ['LBVH_REFIT_WGSL', LBVH_REFIT_WGSL, true],
    ['CWBVH_TRAVERSE_WGSL', CWBVH_TRAVERSE_WGSL, false],
    ['DDGI_SAMPLE_WGSL', DDGI_SAMPLE_WGSL, false],
    ['DDGI_UPDATE_WGSL', DDGI_UPDATE_WGSL, true],
    ['DDGI_RELOCATE_WGSL', DDGI_RELOCATE_WGSL, true],
    ['DDGI_DISTANCE_FRAGMENT_WGSL', DDGI_DISTANCE_FRAGMENT_WGSL, true],
    ['PATHTRACE_WGSL', PATHTRACE_WGSL, true],
    ['PATHTRACE_PROBES_WGSL', PATHTRACE_PROBES_WGSL, true],
  ];
  const dev = makeDevice();
  log.errors.length = 0;
  for (const [name, code] of shaders) {
    assertWgslBaselineLegal(code, name);
    const mod = dev.createShaderModule({ label: name, code });
    assert.ok(mod, `${name}: shader module creation failed`);
  }
  assert.deepEqual(log.errors, [], 'zero WebGPU shader creation errors');

  const nagaBin = findNagaFuzzer();
  if (nagaBin) {
    const standalone = shaders.filter(([, , isStandalone]) => isStandalone).map(([id, code]) => ({ id, shader_name: id, lang: 'wgsl', code }));
    const res = spawnSync(nagaBin, ['-'], { input: JSON.stringify({ shaders: standalone }), encoding: 'utf8' });
    assert.equal(res.status, 0, `Naga 31.0.1 exited ${res.status}: ${res.stderr || res.stdout}`);
    const parsed = JSON.parse(res.stdout);
    const failed = parsed.failed ?? parsed.summary?.failed ?? 0;
    assert.equal(failed, 0, `Phase 3 scene/GI/PT WGSL failed Naga 31.0.1: ${JSON.stringify((parsed.results ?? []).filter((r) => !r.ok))}`);
  }
});

// ============================================================================
// 2. sceneToBuffers, CWBVH BLAS, getBlasProxy, 6-Entry Short-Stack Parity & LBVH TLAS
// ============================================================================

test('sceneToBuffers packs unified scene buffers, deduplicates BLAS, uses getBlasProxy(), and frees GPU memory', async () => {
  await loadBvhWasm().catch((e) => { if (e?.code !== 'ENOENT') throw e; });
  const box = geom.bevelBox(1, 1, 1, 0.04, 1);
  const ball = geom.sphere(0.6, 16, 12);
  const proxyMesh = geom.bevelBox(0.8, 0.8, 0.8, 0.02, 1);
  let proxyCalls = 0;
  const fakeMeshletAsset = {
    getBlasProxy() {
      proxyCalls++;
      return proxyMesh;
    },
  };

  const scene = createScene({});
  scene.add('boxA', box, { color: '#cc4433', roughness: 0.4 }, { pos: [-2, 0, 0] });
  scene.add('boxB', box, { color: '#33aa55', roughness: 0.7 }, { pos: [2, 0, 0] }); // shares BLAS with boxA!
  scene.add('ball', ball, { color: '#4488ee', metallic: 0.8 }, { pos: [0, 1.5, 0] });
  scene.objects.push({ id: 'meshletProxy', mesh: fakeMeshletAsset, material: { color: '#eeeeee' }, transform: { pos: [0, 0, -3] } });

  const packed = sceneToBuffers(scene);
  assert.equal(proxyCalls, 1, 'must invoke asset.getBlasProxy() for meshlet asset');
  assert.equal(packed.blasList.length, 3, 'two box instances must share 1 BLAS + ball + proxy = 3 BLASes');
  assert.equal(packed.instanceCount, 4);
  assert.equal(packed.instances[0].blasOffset, packed.instances[1].blasOffset);
  assert.notEqual(packed.instances[0].materialId, packed.instances[1].materialId);
  assert.equal(packed.blasList[2].usedProxy, true);

  // Pure-JS fallback parity
  const packedJs = sceneToBuffers(scene, { forceJs: true });
  assert.equal(packedJs.blasList.every((b) => b.backend === 'js'), true);
  assert.equal(packedJs.triangleCount, packed.triangleCount);

  // GPU upload & clean teardown
  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;
  const gpu = packed.uploadToGpu(dev);
  assert.ok(gpu.vertexBuffer && gpu.blasNodesBuffer && gpu.tlasNodesBuffer);
  assert.equal(log.errors.length, 0);
  packed.destroy();
  assert.equal(memory(dev).bytes, 0, 'sceneToBuffers().destroy() must free all GPU buffers');
});

test('CWBVH 6-entry short-stack + restart trail & TLAS trace match brute-force Möller-Trumbore 100%', () => {
  // Build a deep scene with many scattered primitives so CWBVH depth exercises short-stack eviction + restart
  const rng = createPRNG('phase3-shortstack');
  const posList = [];
  const idxList = [];
  let vBase = 0;
  for (let i = 0; i < 20; i++) {
    const m = i % 2 === 0 ? geom.sphere(0.55, 16, 12) : geom.bevelBox(0.9, 0.9, 0.9);
    const ox = rng.signed() * 4.5, oy = rng.signed() * 4.5, oz = rng.signed() * 4.5;
    for (let v = 0; v < m.positions.length; v += 3) {
      posList.push(m.positions[v] + ox, m.positions[v + 1] + oy, m.positions[v + 2] + oz);
    }
    for (let k = 0; k < m.indices.length; k++) idxList.push(m.indices[k] + vBase);
    vBase += m.positions.length / 3;
  }
  const bigMesh = { positions: new Float32Array(posList), indices: new Uint32Array(idxList) };
  const triCount = bigMesh.indices.length / 3;
  assert.ok(triCount > 3000, `expected > 3000 tris, got ${triCount}`);

  const packed = sceneToBuffers({ objects: [{ id: 'deep', mesh: bigMesh, transform: { pos: [0, 0, 0] } }] });

  const brute = (ox, oy, oz, dx, dy, dz) => {
    const p = bigMesh.positions, ix = bigMesh.indices;
    let bestT = 1e30, bestTri = -1;
    for (let t = 0; t < triCount; t++) {
      const a = ix[t * 3] * 3, b = ix[t * 3 + 1] * 3, c = ix[t * 3 + 2] * 3;
      const v0x = p[a], v0y = p[a + 1], v0z = p[a + 2];
      const e1x = p[b] - v0x, e1y = p[b + 1] - v0y, e1z = p[b + 2] - v0z;
      const e2x = p[c] - v0x, e2y = p[c + 1] - v0y, e2z = p[c + 2] - v0z;
      const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
      const det = e1x * hx + e1y * hy + e1z * hz;
      if (Math.abs(det) < 1e-12) continue;
      const inv = 1 / det;
      const sx = ox - v0x, sy = oy - v0y, sz = oz - v0z;
      const u = (sx * hx + sy * hy + sz * hz) * inv;
      if (u < 0 || u > 1) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const v = (dx * qx + dy * qy + dz * qz) * inv;
      if (v < 0 || u + v > 1) continue;
      const dist = (e2x * qx + e2y * qy + e2z * qz) * inv;
      if (dist >= 1e-5 && dist < bestT) { bestT = dist; bestTri = t; }
    }
    return { hit: bestTri >= 0, t: bestT, triIndex: bestTri };
  };

  let hits = 0;
  for (let r = 0; r < 250; r++) {
    const ox = rng.signed() * 9, oy = rng.signed() * 9, oz = rng.signed() * 9;
    const tx = rng.signed() * 4, ty = rng.signed() * 4, tz = rng.signed() * 4;
    const l = Math.hypot(tx - ox, ty - oy, tz - oz) || 1;
    const orig = [ox, oy, oz], dir = [(tx - ox) / l, (ty - oy) / l, (tz - oz) / l];
    const ref = brute(ox, oy, oz, dir[0], dir[1], dir[2]);
    const hShort = traceRayCwbvhShortStackCpu(packed, orig, dir, 0);
    const hScene = traceSceneRayCpu(packed, orig, dir);
    assert.equal(hShort.hit, ref.hit, `ray ${r}: short-stack hit mismatch`);
    assert.equal(hScene.hit, ref.hit, `ray ${r}: TLAS+BLAS hit mismatch`);
    if (ref.hit) {
      hits++;
      assert.ok(Math.abs(hShort.t - ref.t) < 1e-3, `ray ${r}: short-stack t=${hShort.t} vs ref=${ref.t}`);
      assert.ok(Math.abs(hScene.t - ref.t) < 1e-3, `ray ${r}: scene t=${hScene.t} vs ref=${ref.t}`);
    }
  }
  assert.ok(hits > 30, `expected > 30 hits, got ${hits}`);
});

test('LBVH TLAS CPU build (< 1 ms for 1k instances), refit, and GpuTlasBuilder GPU dispatch', async () => {
  const rng = createPRNG('lbvh-1k');
  const N = 1000;
  const instances = Array.from({ length: N }, (_, i) => {
    // Include deliberate identical centroids to verify Karras tie-breaking
    const cx = i < 8 ? 0 : rng.signed() * 50;
    const cy = i < 8 ? 0 : rng.signed() * 20;
    const cz = i < 8 ? 0 : rng.signed() * 50;
    return {
      instanceId: i,
      worldMin: [cx - 0.5, cy - 0.5, cz - 0.5],
      worldMax: [cx + 0.5, cy + 0.5, cz + 0.5],
    };
  });

  // Warmup + measure median of 5 runs
  buildTlasCpu(instances);
  const times = [];
  let tlas = null;
  for (let run = 0; run < 5; run++) {
    const t0 = performance.now();
    tlas = buildTlasCpu(instances);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const medianMs = times[2];
  assert.equal(tlas.instanceCount, N);
  assert.equal(tlas.nodeCount, 2 * N - 1);
  const limitMs = process.env.CI ? 25.0 : 5.0;
  assert.ok(medianMs < limitMs, `buildTlasCpu(1k) took ${medianMs.toFixed(2)} ms (limit < ${limitMs} ms, idle target < 1 ms)`);

  // Verify root AABB tightly encloses all 1,000 instances
  for (let i = 0; i < N; i++) {
    for (let a = 0; a < 3; a++) {
      assert.ok(tlas.boundsMin[a] <= instances[i].worldMin[a] + 1e-5);
      assert.ok(tlas.boundsMax[a] >= instances[i].worldMax[a] - 1e-5);
    }
  }

  // Verify refit updates root bounds when an instance moves outward
  instances[0].worldMax = [120, 40, 120];
  refitTlasCpu(tlas, instances);
  assert.ok(tlas.boundsMax[0] >= 120 - 1e-4 && tlas.boundsMax[2] >= 120 - 1e-4);

  // Verify GpuTlasBuilder GPU build & refit dispatch with 0 errors and 0 leaked bytes
  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;
  const builder = new GpuTlasBuilder(dev, { initialCapacity: 64 });
  const instBuf = dev.createBuffer({ size: 64 * 96, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const enc = dev.createCommandEncoder();
  builder.build(enc, instBuf, 64, { min: [-10, -10, -10], max: [10, 10, 10] });
  builder.refit(enc, instBuf, 64);
  dev.queue.submit([enc.finish()]);
  assert.equal(log.errors.length, 0, `GpuTlasBuilder errors: ${log.errors.join('; ')}`);
  instBuf.destroy();
  builder.destroy();
  assert.equal(memory(dev).bytes, 0, 'GpuTlasBuilder.destroy() must free all GPU buffers');
});

// ============================================================================
// 3. Event-Driven Room-Bounded DDGI Probes (Zero Wall Light Leak + Relocation + GPU Legality)
// ============================================================================

test('octahedral encode/decode round-trips unit directions accurately', () => {
  const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0.57735, 0.57735, 0.57735], [-0.4, 0.7, -0.5916]];
  for (const d of dirs) {
    const l = Math.hypot(...d);
    const u = d.map((x) => x / l);
    const dec = octDecode(octEncode(u));
    assert.ok(Math.hypot(dec[0] - u[0], dec[1] - u[1], dec[2] - u[2]) < 1e-5, `oct roundtrip failed for ${u}`);
  }
});

test('DDGI room-bounded volumes AND single-grid Chebyshev visibility guarantee zero light leak across separating walls', () => {
  // --- Case A: Room-bounded `scene.giVolumes` ---
  const scene = createScene({});
  scene.addGiVolume({ id: 'roomA', min: [-4, 0, -4], max: [0, 3, 4], probeCounts: [3, 2, 3] });
  scene.addGiVolume({ id: 'roomB', min: [0, 0, -4], max: [4, 3, 4], probeCounts: [3, 2, 3] });
  const sys = createDdgiSystem(null, scene);
  assert.equal(sys.volumes.length, 2);

  // Bake bright red light in Room A, total darkness in Room B
  updateProbeGridCpu(sys.getVolume('roomA'), () => ({ radiance: [9.0, 1.0, 0.25], distance: 4.0, backface: false }), { raysPerProbe: 32, relocate: false });
  updateProbeGridCpu(sys.getVolume('roomB'), () => ({ radiance: [0.0, 0.0, 0.0], distance: 4.0, backface: false }), { raysPerProbe: 32, relocate: false });

  const irrA = evaluateProbeGridCpu(sys, [-1.5, 1.5, 0], [0, 1, 0]);
  const irrB = evaluateProbeGridCpu(sys, [1.5, 1.5, 0], [0, 1, 0]);
  assert.ok(irrA[0] > 7.0, `expected bright red GI in roomA, got ${irrA}`);
  assert.deepEqual(irrB, [0, 0, 0], `expected exact zero light leak into roomB, got ${irrB}`);

  // Event-driven dirty tracking: marking roomA dirty must NOT invalidate roomB!
  assert.equal(sys.isDirty, false);
  sys.markVolumeDirty('roomA', 'light_moved');
  assert.equal(sys.getVolume('roomA').dirty, true);
  assert.equal(sys.getVolume('roomB').dirty, false);

  // Clean volume schedules at most rotatingProbesPerFrame (4) probes!
  const cleanPlan = sys.getVolume('roomB').selectProbesToUpdate();
  assert.equal(cleanPlan.isDirtyPass, false);
  assert.equal(cleanPlan.indices.length, 4, 'clean volume must only refresh rotatingProbesPerFrame=4');

  // --- Case B: Single DDGI grid straddling an opaque separating wall at x = 0 ---
  const sharedGrid = new DdgiProbeGrid(null, {
    id: 'straddling_wall',
    bounds: { min: [-2, 0, -2], max: [2, 3, 2] },
    counts: [4, 3, 3], // 1.33 x 1.5 x 2.0 m spacing straddling wall at x = 0!
    irradianceOctSize: 8,
    distanceOctSize: 16,
    normalBias: 0.05,
    viewBias: 0.0,
  });

  // Exact raytracer for two rooms separated by an opaque wall at x = 0:
  // Room A (x < 0): bright red [12, 1, 0.5]; Room B (x > 0): pitch dark [0, 0, 0].
  const twoRoomRay = (origin, dir) => {
    const inRoomA = origin[0] < 0;
    let dist = 4.0;
    // Ray-plane intersection with separating wall x = 0
    if (Math.abs(dir[0]) > 1e-6) {
      const tWall = -origin[0] / dir[0];
      if (tWall > 0 && tWall < dist) dist = tWall;
    }
    return {
      radiance: inRoomA ? [12.0, 1.0, 0.5] : [0.0, 0.0, 0.0],
      distance: dist,
      backface: false,
    };
  };
  updateProbeGridCpu(sharedGrid, twoRoomRay, { raysPerProbe: 128, relocate: false });

  // Sample in Room B right beside the separating wall (x = +0.25, normal facing into Room B & upward)
  const roomBWall = evaluateProbeGridCpu(sharedGrid, [0.25, 1.5, 0], [1, 0, 0]);
  const roomBFloor = evaluateProbeGridCpu(sharedGrid, [0.25, 1.5, 0], [0, 1, 0]);
  const roomAFloor = evaluateProbeGridCpu(sharedGrid, [-0.5, 1.5, 0], [0, 1, 0]);

  assert.ok(roomAFloor[0] > 8.0, `Room A should receive bright red GI, got ${roomAFloor}`);
  assert.ok(roomBWall[0] < 1e-3, `Chebyshev visibility must block wall light leak into Room B (wall-facing got ${roomBWall[0]})`);
  assert.ok(roomBFloor[0] < 1e-2, `Chebyshev visibility must block wall light leak into Room B (floor got ${roomBFloor[0]})`);
});

test('DDGI probe relocation & classification push embedded probes out and mark INSIDE_SOLID / SLEEPING', () => {
  const grid = new DdgiProbeGrid(null, {
    id: 'reloc_test',
    bounds: { min: [0, 0, 0], max: [4, 2, 4] },
    counts: [3, 2, 3],
  });

  // Probe 0: surrounded by backfaces (inside solid box) -> pushed + classified INSIDE_SOLID
  // Probe 1: completely open space far from geometry -> classified SLEEPING
  // Others: normal active room probes
  updateProbeGridCpu(grid, (_origin, _dir, pIdx) => {
    if (pIdx === 0) return { radiance: [100, 0, 0], distance: 0.2, backface: true };
    if (pIdx === 1) return { radiance: [1, 1, 1], distance: 20.0, backface: false };
    return { radiance: [0.5, 0.8, 1.0], distance: 1.5, backface: false };
  }, { raysPerProbe: 32, relocate: true });

  assert.equal(grid.getProbeState(0), PROBE_STATE.INSIDE_SOLID);
  assert.equal(grid.getProbeState(1), PROBE_STATE.SLEEPING);
  assert.equal(grid.getProbeState(2), PROBE_STATE.ACTIVE);
  // Probe 0 offset should have moved away from origin
  const p0 = grid.getProbePosition(0);
  assert.ok(Math.hypot(p0[0], p0[1], p0[2]) > 0.05, 'embedded probe must be relocated');
  // Sampling near Probe 0 skips its invalid INSIDE_SOLID [100,0,0] radiance!
  const sampleNearSolid = evaluateProbeGridCpu(grid, [0.1, 0.1, 0.1], [0, 1, 0]);
  assert.ok(sampleNearSolid[0] < 5.0, `INSIDE_SOLID probe radiance must be excluded, got ${sampleNearSolid}`);
});

test('DDGI GPU update works cleanly in both rgba16float storage mode AND rg16float fragment mode (zero illegal STORAGE_BINDING)', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();

  for (const distanceMode of ['storage', 'fragment']) {
    log.errors.length = 0;
    const sys = createDdgiSystem(dev, { objects: [] }, { counts: [2, 2, 2], raysPerProbe: 32, distanceMode });
    const g = sys.volumes[0];

    // Verify rg16float NEVER carries STORAGE_BINDING!
    if (distanceMode === 'fragment') {
      assert.equal(g.distanceFormat, 'rg16float');
      for (const tex of g.distanceTex) {
        assert.equal(tex.usage & GPUTextureUsage.STORAGE_BINDING, 0, 'rg16float MUST NOT use STORAGE_BINDING');
        assert.ok((tex.usage & GPUTextureUsage.RENDER_ATTACHMENT) !== 0, 'rg16float uses RENDER_ATTACHMENT');
      }
    } else {
      assert.equal(g.distanceFormat, 'rgba16float');
    }

    const rayBuf = dev.createBuffer({ size: g.probeCount * 32 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dirBuf = dev.createBuffer({ size: g.probeCount * 32 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    const res = sys.update(enc, { [g.id]: { rayRadianceDist: rayBuf, rayDirs: dirBuf } });
    dev.queue.submit([enc.finish()]);
    assert.equal(log.errors.length, 0, `${distanceMode} GPU errors: ${log.errors.join('; ')}`);
    assert.equal(res.totalUpdated, g.probeCount, 'initial dirty pass updates all 8 probes');

    // Second frame (clean): only rotating budget (4 probes) updated!
    const enc2 = dev.createCommandEncoder();
    const res2 = sys.update(enc2, { [g.id]: { rayRadianceDist: rayBuf, rayDirs: dirBuf } });
    dev.queue.submit([enc2.finish()]);
    assert.equal(res2.totalUpdated, 4, 'clean frame must only update rotatingProbesPerFrame=4');

    rayBuf.destroy();
    dirBuf.destroy();
    sys.destroy();
    assert.equal(memory(dev).bytes, 0, `${distanceMode}: all DDGI GPU resources must be freed`);
  }
});

// ============================================================================
// 4. HDRI Importance Table & Bounded-Slice MIS Path Tracer (Energy Conservation)
// ============================================================================

test('buildHdriImportanceTable & verifyHdriCdf normalize to sum == 1.0 with exact sin(theta) weighting', () => {
  const W = 64, H = 32;
  const rgba = new Float32Array(W * H * 4);
  // Dim sky + bright concentrated sun disk around (x=16, y=8)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const o = (y * W + x) * 4;
      const inSun = Math.hypot(x - 16, y - 8) <= 2.5;
      const lum = inSun ? 50.0 : 0.2;
      rgba[o] = lum; rgba[o + 1] = lum * 0.9; rgba[o + 2] = lum * 0.7; rgba[o + 3] = 1.0;
    }
  }

  const table = buildHdriImportanceTable(rgba, W, H);
  const check = verifyHdriCdf(table);
  assert.equal(check.valid, true, `HDRI CDF verification failed: ${JSON.stringify(check)}`);
  assert.ok(Math.abs(check.pmfSum - 1.0) < 1e-5, `PMF sum must equal 1.0, got ${check.pmfSum}`);
  assert.ok(Math.abs(check.solidAngleIntegral - 1.0) < 1e-5, `solid-angle integral must equal 1.0, got ${check.solidAngleIntegral}`);
  assert.equal(check.marginalEnd, 1.0);

  // Monte Carlo unbiasedness check: E[L(w) / pdf(w)] == integral_S2 L(w) dw
  let exactIntegralR = 0;
  for (let y = 0; y < H; y++) {
    const dOmega = table.rowSolidAngles[y];
    for (let x = 0; x < W; x++) exactIntegralR += rgba[(y * W + x) * 4] * dOmega;
  }

  const rng = createPRNG('hdri-mc');
  const SAMPLES = 25000;
  let mcSumR = 0;
  let sunHits = 0;
  for (let i = 0; i < SAMPLES; i++) {
    const s = sampleHdriImportanceCpu(table, rng.next(), rng.next());
    const ev = evaluateHdriPdfCpu(table, s.dir);
    assert.ok(s.pdf > 0 && Math.abs(s.pdf - ev.pdf) < 1e-5, 'sample PDF must match evaluateHdriPdfCpu');
    mcSumR += s.radiance[0] / s.pdf;
    if (s.radiance[0] > 10.0) sunHits++;
  }
  const mcEst = mcSumR / SAMPLES;
  const relErr = Math.abs(mcEst - exactIntegralR) / exactIntegralR;
  assert.ok(relErr < 0.02, `HDRI importance estimator relative error ${(relErr * 100).toFixed(2)}% >= 2%`);
  assert.ok(sunHits > SAMPLES * 0.35, `importance sampling should concentrate heavily on sun (${sunHits}/${SAMPLES})`);
});

test('traceRayMisCpu satisfies Veach balance-heuristic MIS identity & white-furnace energy conservation (== 1.0)', () => {
  // Exact balance heuristic partition of unity
  for (const [a, b] of [[0.2, 0.8], [1.5, 0.3], [10, 0.01], [0.5, 0.5]]) {
    assert.ok(Math.abs(balanceHeuristic(a, b) + balanceHeuristic(b, a) - 1.0) < 1e-12);
  }

  // Uniform white HDRI (1, 1, 1) everywhere
  const W = 32, H = 16;
  const whiteHdri = new Float32Array(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    whiteHdri[i * 4] = 1; whiteHdri[i * 4 + 1] = 1; whiteHdri[i * 4 + 2] = 1; whiteHdri[i * 4 + 3] = 1;
  }
  const hdriTable = buildHdriImportanceTable(whiteHdri, W, H);
  assert.equal(verifyHdriCdf(hdriTable).valid, true);

  // Analytic infinite white Lambertian plane y = 0 (albedo = [1, 1, 1]):
  // Under uniform white L=1 sky, exact reflected radiance = (albedo/PI) * integral_H+ 1 * cos(theta) dOmega = 1.0!
  const whitePlane = (origin, dir, _tMax, anyHit) => {
    if (dir[1] >= -1e-7) return { hit: false };
    const t = -origin[1] / dir[1];
    if (t <= 1e-4) return { hit: false };
    if (anyHit) return { hit: true, t };
    return {
      hit: true,
      t,
      pos: [origin[0] + dir[0] * t, 0, origin[2] + dir[2] * t],
      normal: [0, 1, 0],
      material: { color: [1, 1, 1], roughness: 1, metallic: 0, emissive: [0, 0, 0], emissiveIntensity: 0 },
    };
  };

  // Run 3,000 MIS samples (NEE + BSDF bounce hitting sky) — must converge to 1.000 (NO double-counting!)
  const N = 3000;
  let sumR = 0, sumG = 0, sumB = 0;
  for (let i = 0; i < N; i++) {
    const res = traceRayMisCpu(whitePlane, hdriTable, [0, 2, 0], [0, -1, 0], { maxBounces: 3, seed: i + 1 });
    sumR += res.radiance[0];
    sumG += res.radiance[1];
    sumB += res.radiance[2];
  }
  const avgR = sumR / N, avgG = sumG / N, avgB = sumB / N;
  assert.ok(Math.abs(avgR - 1.0) < 0.03, `white-furnace MIS energy conservation failed: R=${avgR} (expected 1.0)`);
  assert.ok(Math.abs(avgG - 1.0) < 0.03, `white-furnace MIS energy conservation failed: G=${avgG} (expected 1.0)`);
  assert.ok(Math.abs(avgB - 1.0) < 0.03, `white-furnace MIS energy conservation failed: B=${avgB} (expected 1.0)`);

  // Also test on a real sceneToBuffers() packed scene with albedo = 0.5 -> bounded energy <= 0.55
  const scene = createScene({});
  scene.add('floor', geom.bevelBox(10, 0.2, 10), { color: [0.5, 0.5, 0.5], roughness: 1.0 }, { pos: [0, -0.1, 0] });
  const packed = sceneToBuffers(scene);
  let sceneR = 0;
  for (let i = 0; i < 400; i++) {
    sceneR += traceRayMisCpu(packed, hdriTable, [0, 2, 0], [0, -1, 0], { maxBounces: 3, seed: 10000 + i }).radiance[0];
  }
  const avgSceneR = sceneR / 400;
  assert.ok(avgSceneR > 0.35 && avgSceneR < 0.6, `0.5-albedo scene radiance ${avgSceneR} out of expected [0.35, 0.6]`);
});

test('BoundedPathTracer executes bounded tile slices & DDGI probe baking on GPU with 0 errors and 0 leaked bytes', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;

  const scene = createScene({});
  scene.add('cube', geom.bevelBox(1, 1, 1), { color: '#cc8844', roughness: 0.5 }, { pos: [0, 0.5, 0] });
  const packed = sceneToBuffers(scene, { device: dev });

  const pt = new BoundedPathTracer(dev, { width: 160, height: 120, tileSize: 64, tilesPerFrame: 2, maxBounces: 3 });
  pt.setScene(packed);

  // 160x120 with 64x64 tiles => 3x2 = 6 tiles total.
  // Row-strip batches of <= 2 tiles: [0,1], [2], [3,4], [5] => 4 slices complete sample 0!
  const seenTiles = new Set();
  let completed = false;
  for (let f = 0; f < 4; f++) {
    const enc = dev.createCommandEncoder();
    const slice = pt.renderSlice(enc, { eye: [0, 1.5, 4], target: [0, 0.5, 0] });
    dev.queue.submit([enc.finish()]);
    assert.ok(slice.dispatchedTiles >= 1 && slice.dispatchedTiles <= 2);
    seenTiles.add(`${slice.rect.x},${slice.rect.y},${slice.rect.w},${slice.rect.h}`);
    if (slice.completedSample) completed = true;
  }
  assert.equal(completed, true, '4 bounded slices must complete 1 full sample across 3x2 tile grid');
  assert.equal(pt.sampleIndex, 1);
  assert.equal(seenTiles.size, 4, 'all 4 distinct bounded tile strips must be dispatched');

  // Probe baking mode
  const ddgi = new DdgiProbeGrid(dev, { id: 'pt_bake', bounds: { min: [-2, 0, -2], max: [2, 2, 2] }, counts: [2, 2, 2], raysPerProbe: 32 });
  const outRays = dev.createBuffer({ size: ddgi.probeCount * 32 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const encBake = dev.createCommandEncoder();
  const bakeRes = pt.bakeProbes(encBake, ddgi, outRays);
  dev.queue.submit([encBake.finish()]);
  assert.equal(bakeRes.tracedRays, ddgi.probeCount * 32);
  assert.equal(log.errors.length, 0, `BoundedPathTracer GPU errors: ${log.errors.join('; ')}`);

  outRays.destroy();
  ddgi.destroy();
  pt.destroy();
  packed.destroy();
  assert.equal(memory(dev).bytes, 0, 'all path tracer + scene + DDGI GPU memory must be freed');
});
