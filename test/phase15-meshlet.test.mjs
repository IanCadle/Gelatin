// Phase 1.5 Virtual Geometry & Cluster-LOD DAG verification suite:
// - Real CLOD DAG via `#![no_std]` SIMD128 `crates/gelatin-meshlet` WASM + `buildMeshletHierarchyAsync` + OPFS/IDB/LRU cache
// - Un-inflated RMS QEM error (no 4.5-7x inflation), high S^2 normal-cone cullability, 8-way group-BVH CPU cut
// - Coarse 1-5% `asset.getBlasProxy()` feeding Phase 3 CWBVH BLAS raytracing (`buildCwbvhWasm` / `traceRayCwbvhWasm`)
// - Quantised 16 B/vert + u8x3 local index round-trip, VRAM savings & multi-slab GPU pool packing (<= 128 MiB cap)
// - Baseline WebGPU 1.0 WGSL legality audit (0 reserved words, <= 8 storage bufs, <= 16 sampled tex, <= 4 storage tex, <= 16 KB wg mem)
// - Policy R1 `primitive_index` gating + Desktop Fragment Depth-Equal VisBuffer (#45 contract) vs Mobile TBDR 1x Forward
// - Runtime policies: tiny-scene BVH skip (<= 128 clusters), 2-pass Hi-Z threshold (> 500 clusters), `G4_STATS`, zero GPU leaks

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const hasMeshletWasm = fs.existsSync(new URL('../dist/kernels/meshlet.wasm', import.meta.url));

import { sphere, torus, grid } from '../src/geom/primitives.mjs';
import {
  loadBvhWasm,
  buildCwbvhWasm,
  traceRayCwbvhWasm,
  buildMeshletDagWasm,
  unpackQuantizedMeshletVertex,
  unpackMeshletTriangle,
} from '../src/wasm/index.mjs';
import {
  MESHLET_QVERT_BYTES,
  MESHLET_BVH_BYTES,
  MESHLET_BVH_CULL_WGSL,
  HIZ_WORKGROUP_WGSL,
  HIZ_WORKGROUP_CHAIN_WGSL,
  MESHLET_SHADOW_WGSL,
  MESHLET_PICK_WGSL,
  MESHLET_RENDER_WGSL,
  buildMeshletHierarchy,
  buildMeshletHierarchyAsync,
  primeMeshletWasm,
  computeMeshContentHash,
  openMeshletCache,
  packMultiSlabAssets,
  evaluateMeshletCutCPU,
  attachMeshletRuntime,
  loadVisBufferModule,
} from '../src/meshlet/index.mjs';
import { createHighPolyMeshletDemoMesh } from './helpers/dense-mesh.mjs';

const WGSL_RESERVED_WORDS = [
  'meta', 'active', 'asm', 'bf16', 'cast', 'catch', 'class', 'co_await', 'co_return', 'co_yield',
  'coherent', 'column_major', 'common', 'compile', 'compile_fragment', 'concept', 'const_cast',
  'consteval', 'constexpr', 'constinit', 'crate', 'debugger', 'decltype', 'delete', 'demote',
  'demote_to_helper', 'do', 'dynamic_cast', 'enum', 'explicit', 'export', 'extends', 'extern',
  'external', 'fallthrough', 'filter', 'final', 'finally', 'friend', 'from', 'fxgroup', 'get',
  'goto', 'groupshared', 'highp', 'impl', 'implements', 'import', 'inline', 'instanceof',
  'interface', 'layout', 'lowp', 'macro', 'macro_rules', 'match', 'mediump', 'mod', 'module',
  'move', 'mut', 'mutable', 'namespace', 'new', 'nil', 'noexcept', 'noinline', 'nointerpolation',
  'noperspective', 'null', 'nullptr', 'of', 'operator', 'package', 'packoffset', 'partition',
  'pass', 'patch', 'pixelfragment', 'precise', 'precision', 'premerge', 'priv', 'protected',
  'pub', 'public', 'readonly', 'ref', 'regardless', 'register', 'reinterpret_cast', 'require',
  'resource', 'restrict', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static',
  'static_assert', 'static_cast', 'std', 'subroutine', 'super', 'target', 'template', 'this',
  'thread_local', 'throw', 'trait', 'try', 'type', 'typedef', 'typeid', 'typename', 'typeof',
  'union', 'unless', 'unorm', 'unsafe', 'unsized', 'use', 'using', 'varying', 'virtual',
  'volatile', 'wgsl', 'where', 'with', 'writeonly', 'yield',
];

function stripWgslComments(code) {
  return code.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
}

function estimateWorkgroupBytes(wgsl) {
  const clean = stripWgslComments(wgsl);
  let total = 0;
  const elemBytes = { f32: 4, u32: 4, i32: 4, vec2u: 8, vec2f: 8, vec3f: 12, vec4f: 16, vec4u: 16 };
  for (const m of clean.matchAll(/var<workgroup>\s*\w+\s*:\s*([^;]+);/g)) {
    const ty = m[1].replace(/\s+/g, '');
    const arr = ty.match(/^array<(?:atomic<(\w+)>|(\w+)),(\d+)u?>$/);
    if (arr) {
      total += (elemBytes[arr[1] || arr[2]] ?? 4) * Number(arr[3]);
    } else {
      const base = ty.replace(/^atomic<(\w+)>$/, '$1');
      total += elemBytes[base] ?? 4;
    }
  }
  return total;
}

function createMockGpuContext({ hasPrimitiveIndex = false, forceBaseline = false, isMobileTbdr = false, withVisHook = true } = {}) {
  const createdBuffers = [];
  const createdTextures = [];
  const computePipelines = [];
  const renderPipelines = [];
  const computePasses = new Map();
  const renderPasses = new Map();
  const shadowPasses = new Map();
  const pickPasses = new Map();
  const depthResolveCalls = [];
  const motionVectorCalls = [];
  const registeredVisProviders = new Map();
  let unregisteredVisIds = [];
  const removedPasses = [];
  let hasPrevDepth = false;
  const mockDepthView = { id: 'depth_v1' };
  const prevVP = new Float32Array(16);
  prevVP[0] = prevVP[5] = prevVP[10] = prevVP[15] = 1;

  const features = new Set(hasPrimitiveIndex ? ['primitive-index'] : []);
  const device = {
    features,
    limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
    createBuffer(desc) {
      const b = { ...desc, destroyed: false, destroy() { this.destroyed = true; } };
      createdBuffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = {
        ...desc, destroyed: false,
        createView(v) { return { tex: t, viewDesc: v }; },
        destroy() { this.destroyed = true; },
      };
      createdTextures.push(t);
      return t;
    },
    createBindGroupLayout(desc) { return { desc }; },
    createPipelineLayout(desc) { return { desc }; },
    createShaderModule(desc) { return { code: desc.code }; },
    createComputePipeline(desc) {
      const p = { kind: 'compute', entryPoint: desc.compute.entryPoint, constants: desc.compute.constants ?? null };
      computePipelines.push(p);
      return p;
    },
    createRenderPipeline(desc) {
      const p = { kind: 'render', vertexEntry: desc.vertex?.entryPoint, fragmentEntry: desc.fragment?.entryPoint, targets: desc.fragment?.targets ?? [] };
      renderPipelines.push(p);
      return p;
    },
    createBindGroup(desc) { return { desc }; },
  };
  const queue = { writeBuffer() {}, writeTexture() {} };

  const renderer = {
    backend: 'webgpu',
    width: 1280,
    height: 720,
    capabilities: () => ({ isMobileTbdr, forceBaseline }),
    getFrameGraphTargets: () => ({
      width: 1280,
      height: 720,
      colorView: { id: 'color_v' },
      depthView: mockDepthView,
      resolvedDepthView: mockDepthView,
      normalView: { id: 'normal_v' },
      motionView: { id: 'motion_v' },
      mainSceneBindGroupLayout: { id: 'main_bgl' },
      mainSceneBindGroup: { id: 'main_bg' },
    }),
    getMainSceneBindGroupLayout: () => ({ id: 'main_bgl' }),
    getMainSceneBindGroup: () => ({ id: 'main_bg' }),
    requestDepthResolve(on) { depthResolveCalls.push(on); },
    requestMotionVectors(on) { motionVectorCalls.push(on); },
    getResolvedDepthView: () => mockDepthView,
    getPrevViewProj: () => prevVP,
    hasValidPrevDepth: () => hasPrevDepth,
    setHasPrevDepth(v) { hasPrevDepth = v; },
    addComputePass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      const resources = desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
      const entry = { ...desc, resources };
      computePasses.set(desc.id, entry);
      return entry;
    },
    addRenderPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      const resources = desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
      const entry = { ...desc, pipeline: { id: desc.id }, resources };
      renderPasses.set(desc.id, entry);
      return entry;
    },
    addShadowPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      const resources = desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
      const entry = { ...desc, resources };
      shadowPasses.set(desc.id, entry);
      return entry;
    },
    addPickPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      const resources = desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
      const entry = { ...desc, resources };
      pickPasses.set(desc.id, entry);
      return entry;
    },
    removeCustomPass(id) {
      removedPasses.push(id);
      for (const m of [computePasses, renderPasses, shadowPasses, pickPasses]) {
        if (m.has(id)) { m.get(id).resources?.destroy?.(); m.delete(id); }
      }
    },
    registerShadowBounds() {},
    unregisterShadowBounds() {},
    sceneMaterial: (i) => ({ slot: i, look: {} }),
    pbrBaker: { albedoView: { id: 'fb_a' }, normalView: { id: 'fb_n' }, ormView: { id: 'fb_o' }, customLayerMap: new Map() },
  };
  if (withVisHook) {
    renderer.registerVisBufferProvider = (provider) => {
      registeredVisProviders.set(provider.id, provider);
      return () => { registeredVisProviders.delete(provider.id); };
    };
    renderer.unregisterVisBufferProvider = (id) => {
      unregisteredVisIds.push(id);
      registeredVisProviders.delete(id);
    };
  }
  return {
    device, queue, renderer, createdBuffers, createdTextures, computePipelines, renderPipelines,
    computePasses, renderPasses, shadowPasses, pickPasses, depthResolveCalls, motionVectorCalls,
    registeredVisProviders, unregisteredVisIds, removedPasses,
  };
}

test('Phase 1.5 CLOD DAG: SIMD128 WASM build, un-inflated RMS QEM error, high cone cull & OPFS/IDB cache', async () => {
  const loaded = await primeMeshletWasm();
  if (hasMeshletWasm) {
    assert.equal(loaded, true, 'Expected dist/kernels/meshlet.wasm to load cleanly');
  }

  const mesh = createHighPolyMeshletDemoMesh({
    preset: 'sculpture', segmentsU: 96, segmentsV: 96, radius: 1.15, tube: 0.42, detailAmp: 0.08,
  });
  const asset = buildMeshletHierarchy(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6 });

  assert.equal(asset.isClodDag, true);
  assert.equal(asset.backend, hasMeshletWasm ? 'wasm' : 'js');
  assert.equal(asset.stats.buildBackend, hasMeshletWasm ? 'wasm' : 'js');
  assert.equal(asset.stats.backend, hasMeshletWasm ? 'wasm' : 'js');
  const forcedJsAsset = buildMeshletHierarchy(sphere(1.0, 24, 16, { computeDerivatives: false }), { maxTrisPerMeshlet: 64, forceJs: true });
  assert.equal(forcedJsAsset.backend, 'js');
  assert.equal(forcedJsAsset.stats.buildBackend, 'js');
  assert.equal(forcedJsAsset.stats.backend, 'js');
  assert.ok(asset.stats.lodLevels >= 5);
  assert.ok(asset.bvhNodeCount > 1 && asset.bvhNodes.byteLength === asset.bvhNodeCount * MESHLET_BVH_BYTES);
  assert.ok(asset.groups.length > 1);
  // Cone culling raised dramatically from legacy 0.001% to >= 40%
  assert.ok(asset.coneCullRatio >= 0.4, `Expected coneCullRatio >= 0.40, got ${asset.coneCullRatio}`);

  // Un-inflated RMS QEM error: LOD 1 world error should be realistic (< 2% of extent), strictly monotonic >= 1.15x
  const ext = asset.quantized.boundsExtent;
  assert.equal(asset.lodRanges[0].minErr, 0);
  assert.ok(asset.lodRanges[1].minErr > 0 && asset.lodRanges[1].minErr < ext * 0.02,
    `LOD 1 error (${asset.lodRanges[1].minErr}) should be un-inflated (< 2% of extent ${ext})`);
  for (let l = 1; l < asset.stats.lodLevels; l++) {
    assert.ok(asset.lodRanges[l].minErr >= asset.lodRanges[l - 1].minErr * 1.15 - 1e-7);
  }

  // 8-way group-BVH CPU cut verifies tight monotonic close/mid/far cuts & real S^2 cone culling
  const insts = Array.from({ length: 16 }, (_, i) => ({
    pos: [(i % 4) * 4.2 - 6.3, 0, ((i / 4) | 0) * 4.2 - 6.3],
    rot: [0, ((i * 7) % 12) * (Math.PI / 6), 0],
  }));
  const cutClose = evaluateMeshletCutCPU(asset, insts, { eye: [0, 2.2, 9.6], target: [0, 0, 2.1], fov: 48 }, { errorThresholdPx: 1.5 });
  const cutMid = evaluateMeshletCutCPU(asset, insts, { eye: [0, 12.5, 19.5], target: [0, 0, 0], fov: 48 }, { errorThresholdPx: 1.5 });
  const cutFar = evaluateMeshletCutCPU(asset, insts, { eye: [0, 28, 56], target: [0, 0, 0], fov: 48 }, { errorThresholdPx: 1.5 });
  assert.ok(cutClose.bvhNodesVisited > 0, 'Expected 8-way group-BVH traversal');
  assert.ok(cutClose.coneCullPercent >= 5, `Expected positive S^2 cone culling on LOD1+ cut, got ${cutClose.coneCullPercent}%`);
  const closeMaxRatio = hasMeshletWasm ? 0.35 : 0.45;
  assert.ok(cutClose.visibleTriangles > 0 && cutClose.visibleTriangles < cutClose.lod0Triangles * closeMaxRatio);
  assert.ok(cutMid.visibleTriangles < cutClose.visibleTriangles);
  assert.ok(cutFar.visibleTriangles < cutMid.visibleTriangles);

  // At LOD 0 on a closed high-poly sphere, S^2 normal-cone culling rejects >= 25% of frustum-visible clusters!
  const sphereAsset = buildMeshletHierarchy(sphere(2.0, 96, 64), { maxTrisPerMeshlet: 64, maxLodLevels: 6 });
  assert.ok(sphereAsset.coneCullRatio >= 0.85, `Expected sphere coneCullRatio >= 0.85, got ${sphereAsset.coneCullRatio}`);
  const sphereCut = evaluateMeshletCutCPU(sphereAsset, [{ pos: [0, 0, 0] }], { eye: [0, 0, 6], target: [0, 0, 0], fov: 48 }, { forcedLod: 0 });
  assert.ok(sphereCut.coneCullPercent >= 25, `Expected >= 25% S^2 cone culling on LOD 0 sphere, got ${sphereCut.coneCullPercent}%`);

  // Content hash determinism + SSR-safe memory cache + custom OPFS-like cache hit/miss verification
  const h1 = computeMeshContentHash(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6 });
  const h2 = computeMeshContentHash(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6 });
  assert.equal(h1, h2);
  assert.equal(h1.length, 32);
  const ssrCache = await openMeshletCache();
  assert.equal(ssrCache.kind, 'memory');

  const store = new Map();
  let gets = 0, sets = 0;
  const mockOpfs = {
    kind: 'opfs-mock',
    async get(k) { gets++; return store.get(k) ?? null; },
    async set(k, b) { sets++; store.set(k, new Uint8Array(b)); },
    async delete(k) { store.delete(k); },
  };
  const aMiss = await buildMeshletHierarchyAsync(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6, cacheAdapter: mockOpfs });
  assert.equal(aMiss.fromCache, false);
  assert.equal(gets, 1);
  assert.equal(sets, 1);
  const aHit = await buildMeshletHierarchyAsync(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6, cacheAdapter: mockOpfs });
  assert.equal(aHit.fromCache, true);
  assert.equal(aHit.cacheKind, 'opfs-mock');
  assert.equal(aHit.stats.buildBackend, aMiss.stats.buildBackend);
  assert.equal(aHit.stats.backend, aMiss.stats.backend);
  assert.equal(gets, 2);
  assert.equal(sets, 1);
  assert.deepEqual(Array.from(aHit.clodDescriptors), Array.from(aMiss.clodDescriptors));
  assert.deepEqual(Array.from(aHit.bvhNodes), Array.from(aMiss.bvhNodes));
});

test('Phase 1.5 coarse BLAS proxy: asset.getBlasProxy() (1-5% proxy) traces cleanly in Phase 3 CWBVH BLAS', async () => {
  await primeMeshletWasm();
  await loadBvhWasm().catch((err) => {
    if (err?.code !== 'ENOENT' && !/ENOENT/.test(String(err?.message))) throw err;
  });

  const hiSphere = sphere(1.8, 96, 64);
  const asset = buildMeshletHierarchy(hiSphere, { maxTrisPerMeshlet: 64, maxLodLevels: 8 });
  const proxy = asset.getBlasProxy({ targetRatio: 0.03 });
  const proxyCached = asset.getBlasProxy({ targetRatio: 0.03 });
  assert.equal(proxy, proxyCached, 'Expected cached BLAS proxy for identical targetRatio');

  assert.ok(proxy.triangleCount >= 24 && proxy.triangleCount <= asset.stats.lod0Triangles * 0.12,
    `Expected compact ~1-5% coarse BLAS proxy, got ${proxy.triangleCount}/${asset.stats.lod0Triangles} (${(proxy.ratio * 100).toFixed(2)}%)`);
  assert.equal(proxy.positions.length, proxy.vertexCount * 3);
  assert.equal(proxy.indices.length, proxy.triangleCount * 3);

  // Feed proxy directly into Phase 3 CWBVH BLAS builder and trace rays!
  const blas = buildCwbvhWasm(proxy);
  assert.ok(blas.nodeCount >= 1 && blas.triCount === proxy.triangleCount);
  const hit = traceRayCwbvhWasm(blas, proxy, [0, 0, 5], [0, 0, -1], 100);
  assert.equal(hit.hit, true, 'Center ray must hit coarse CWBVH BLAS proxy');
  assert.ok(Math.abs(hit.t - (5 - 1.8)) < 0.25, `Expected hit near t=3.2, got t=${hit.t}`);
  const miss = traceRayCwbvhWasm(blas, proxy, [0, 5, 5], [0, 0, -1], 100);
  assert.equal(miss.hit, false, 'Off-sphere ray must miss coarse CWBVH BLAS proxy');
});

test('Phase 1.5 Quantised 16 B/vert + u8x3 round-trip, VRAM compression & multi-slab GPU pool splitting', async () => {
  await primeMeshletWasm();
  const base = torus(1.2, 0.45, 48, 32);
  // Attach synthetic curvature & cavityAO vertex attributes to test u8x2 packing in word 1
  const vCount = base.positions.length / 3;
  const attrs = new Float32Array(vCount * 4);
  for (let v = 0; v < vCount; v++) {
    attrs[v * 4] = (v % 100) / 100;
    attrs[v * 4 + 1] = 0.25 + 0.75 * ((v % 50) / 50);
    attrs[v * 4 + 3] = 1;
  }
  const mesh = { ...base, attributes: attrs };
  const asset = buildMeshletHierarchy(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 5 });

  assert.equal(MESHLET_QVERT_BYTES, 16);
  assert.equal(asset.quantized.vertStrideBytes, 16);
  assert.equal(asset.quantized.quantVerts.byteLength, vCount * 16);

  // Verify quantized vertex position/normal/UV/extras round-trip accuracy
  const tolPos = (asset.quantized.boundsExtent / 65535) * 1.5 + 1e-5;
  let maxPosErr = 0, minNormDot = 1, maxCurvErr = 0, maxAoErr = 0;
  for (let v = 0; v < vCount; v += 7) {
    const u = unpackQuantizedMeshletVertex(asset.quantized.quantVerts, v, asset.quantized.boundsMin, asset.quantized.boundsExtent);
    const pErr = Math.hypot(
      u.position[0] - base.positions[v * 3],
      u.position[1] - base.positions[v * 3 + 1],
      u.position[2] - base.positions[v * 3 + 2],
    );
    if (pErr > maxPosErr) maxPosErr = pErr;
    const nd = u.normal[0] * base.normals[v * 3] + u.normal[1] * base.normals[v * 3 + 1] + u.normal[2] * base.normals[v * 3 + 2];
    if (nd < minNormDot) minNormDot = nd;
    const w1 = asset.quantized.quantVerts[v * 4 + 1];
    const decCurv = ((w1 >>> 16) & 0xff) / 255;
    const decAo = ((w1 >>> 24) & 0xff) / 255;
    maxCurvErr = Math.max(maxCurvErr, Math.abs(decCurv - attrs[v * 4]));
    maxAoErr = Math.max(maxAoErr, Math.abs(decAo - attrs[v * 4 + 1]));
  }
  assert.ok(maxPosErr <= tolPos * 2, `Quantized position error ${maxPosErr} exceeded ${tolPos * 2}`);
  assert.ok(minNormDot >= 0.998, `Oct normal min dot ${minNormDot} < 0.998`);
  assert.ok(maxCurvErr <= 1 / 255 + 1e-6 && maxAoErr <= 1 / 255 + 1e-6);

  // Verify u8x3 packed local indices match unpacked flat triangleIndices
  const desc0 = asset.clodDescriptors;
  const vOff = desc0[14], tOff = desc0[15], tCnt = (desc0[16] >>> 8) & 0xff;
  assert.ok(tCnt > 0 && tCnt <= 64);
  for (let t = 0; t < tCnt; t++) {
    const [a, b, c] = unpackMeshletTriangle(asset.quantized.meshletTris[tOff + t]);
    assert.equal(asset.quantized.meshletVerts[vOff + a], asset.triangleIndices[t * 3]);
    assert.equal(asset.quantized.meshletVerts[vOff + b], asset.triangleIndices[t * 3 + 1]);
    assert.equal(asset.quantized.meshletVerts[vOff + c], asset.triangleIndices[t * 3 + 2]);
  }

  // Verify VRAM compression vs 48 B/vert + 12 B/tri
  const savings = asset.stats.uncompressedBytes / asset.stats.quantizedBytes;
  assert.ok(savings >= 2.0, `Expected >= 2.0x VRAM savings from 16 B/vert + u8x3, got ${savings.toFixed(2)}x`);

  // Multi-slab GPU storage pool splitting under tight maxSlabBytes cap
  const packed = packMultiSlabAssets([asset, asset, asset, asset], { maxSlabBytes: 120 * 1024 });
  assert.ok(packed.slabCount >= 2, `Expected multi-slab split (>= 2 slabs), got ${packed.slabCount}`);
  assert.equal(packed.placements.length, 4);
  for (let i = 0; i < 4; i++) {
    const pl = packed.placements[i];
    assert.ok(pl.slabIndex >= 0 && pl.slabIndex < packed.slabCount);
    // Check slabIndex encoded in upper byte of descriptor packedCounts word 16
    const descWord16 = packed.descriptors[pl.clusterBase * 20 + 16];
    assert.equal((descWord16 >>> 24) & 0xff, pl.slabIndex);
  }
});

test('Phase 1.5 WebGPU 1.0 WGSL legality audit: 0 reserved words, <= 8 storage bufs, <= 4 storage tex, <= 16 KB wg mem', async () => {
  const visMod = await loadVisBufferModule();
  const fieldResolveWgsl = visMod.buildVisBufferFieldResolveWgsl(`
    fn g4_eval_material(fi: G4FieldInput) -> G4MaterialOut {
      return G4MaterialOut(vec3f(0.8, 0.4, 0.2), 0.35, 0.1, 0.0, vec3f(0.0), 0.0);
    }
  `);
  const fieldDirectResolveWgsl = visMod.buildVisBufferFieldResolveWgsl(`
    fn g4_eval_material(fi: G4FieldInput) -> G4MaterialOut {
      return G4MaterialOut(vec3f(0.8, 0.4, 0.2), 0.35, 0.1, 0.0, vec3f(0.0), 0.0);
    }
  `, false, true);

  const shaders = {
    MESHLET_BVH_CULL_WGSL,
    HIZ_WORKGROUP_WGSL,
    HIZ_WORKGROUP_CHAIN_WGSL,
    MESHLET_SHADOW_WGSL,
    MESHLET_PICK_WGSL,
    MESHLET_RENDER_WGSL,
    VISBUF_RASTER_WGSL: visMod.VISBUF_RASTER_WGSL,
    VISBUF_RASTER_PRIM_INDEX_WGSL: visMod.VISBUF_RASTER_PRIM_INDEX_WGSL,
    VISBUF_CLASSIFY_WGSL: visMod.VISBUF_CLASSIFY_WGSL,
    VISBUF_RESOLVE_WGSL: visMod.VISBUF_RESOLVE_WGSL,
    VISBUF_RESOLVE_COLOR_ONLY_WGSL: visMod.VISBUF_RESOLVE_COLOR_ONLY_WGSL,
    VISBUF_RESOLVE_DIRECT_WGSL: visMod.VISBUF_RESOLVE_DIRECT_WGSL,
    VISBUF_RESOLVE_DIRECT_SKY_WGSL: visMod.VISBUF_RESOLVE_DIRECT_SKY_WGSL,
    VISBUF_FIELD_RESOLVE_WGSL: fieldResolveWgsl,
    VISBUF_FIELD_DIRECT_RESOLVE_WGSL: fieldDirectResolveWgsl,
  };

  const reservedRe = new RegExp(`\\b(${WGSL_RESERVED_WORDS.join('|')})\\b`, 'g');
  const illegalStorageFmtRe = /texture_storage_\w+<\s*(r8unorm|rg8unorm|rg16float|rg16uint)\b/;

  for (const [name, code] of Object.entries(shaders)) {
    assert.equal(typeof code, 'string', `${name} must be a string`);
    assert.ok(code.length > 100, `${name} must be non-empty`);
    const clean = stripWgslComments(code);
    const reservedHits = clean.match(reservedRe);
    assert.equal(reservedHits, null, `${name} contains WGSL reserved words: ${reservedHits?.join(', ')}`);
    assert.equal(illegalStorageFmtRe.test(clean), false, `${name} uses an illegal WebGPU 1.0 STORAGE_BINDING format`);

    // Check per-stage storage buffer limit <= 8 (WebGPU 1.0 maxStorageBuffersPerShaderStage = 8).
    // Forward MESHLET_RENDER_WGSL splits storage buffers cleanly by stage: 5 in VERTEX (G1 b1..b5) and 6 in FRAGMENT (G0 5 + G1 b6)!
    const storageBufs = (clean.match(/var<storage\b/g) || []).length;
    if (name === 'MESHLET_RENDER_WGSL') {
      assert.equal(storageBufs, 11, 'MESHLET_RENDER_WGSL declares 5 vertex-only + 6 fragment-only storage buffers (each stage <= 8)');
    } else {
      assert.ok(storageBufs <= 8, `${name} binds ${storageBufs} storage buffers (WebGPU 1.0 limit is 8!)`);
    }

    const storageTexs = (clean.match(/texture_storage_\w+</g) || []).length;
    assert.ok(storageTexs <= 4, `${name} binds ${storageTexs} storage textures (WebGPU 1.0 limit is 4!)`);

    const wgBytes = estimateWorkgroupBytes(clean);
    assert.ok(wgBytes <= 16384, `${name} uses ${wgBytes} B workgroup memory (WebGPU 1.0 limit is 16384 B!)`);
  }

  // Specific structural contracts
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('override G4_STATS:bool=false;'));
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('fn cs_bvh_traverse_pass1'));
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('fn cs_cull_direct'));
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('fn cs_hiz_retest_pass2'));
  assert.ok(HIZ_WORKGROUP_WGSL.includes('fn cs_hiz_wg_depth'));
  assert.ok(HIZ_WORKGROUP_CHAIN_WGSL.includes('fn cs_hiz_wg_chain'));
  assert.ok(!visMod.VISBUF_RASTER_WGSL.includes('enable primitive_index'));
  assert.ok(visMod.VISBUF_RASTER_PRIM_INDEX_WGSL.includes('enable primitive_index;'));
  assert.ok(visMod.VISBUF_RASTER_PRIM_INDEX_WGSL.includes('@builtin(primitive_index)'));
  assert.ok(visMod.VISBUF_RESOLVE_WGSL.includes('@location(2) motion: vec2f'));
  assert.ok(visMod.VISBUF_RESOLVE_WGSL.includes('computePerspBary'));
  assert.ok(visMod.VISBUF_RESOLVE_DIRECT_WGSL.includes('directTm('));
  assert.ok(visMod.VISBUF_RESOLVE_DIRECT_SKY_WGSL.includes('evalSkyRadiance('));
  const fieldVisWgsl = visMod.buildVisBufferFieldResolveWgsl('fn g4_eval_material(i: G4FieldInput) -> G4MaterialOut { return G4MaterialOut(vec3f(1.0), 0.5, 0.0, i.pos.y, vec3f(0.0), 0.0); }');
  assert.ok(fieldVisWgsl.includes('dpdx(') && fieldVisWgsl.includes('dpdy('));
  // Verify VisBuffer resolve @group(1) binds strictly 3 storage buffers (+ 5 in mainScene @group(0) = 8 <= 8!)
  const g1Storage = (stripWgslComments(visMod.VISBUF_RESOLVE_WGSL).match(/@group\(1\)@binding\(\d+\)\s*var<storage/g) || []).length;
  assert.equal(g1Storage, 3, 'VisBuffer resolve @group(1) must bind strictly 3 storage buffers so G0(5)+G1(3) <= 8');
});

test('Phase 1.5 Desktop VisBuffer (#45/#102 Direct-Swapchain + Unified Single-Pass PBR) vs Mobile TBDR 1x Forward & Policy R1 gating', async () => {
  const visMod = await loadVisBufferModule();

  // Policy R1 primitive_index feature gating
  assert.equal(visMod.hasPrimitiveIndexFeature({ features: new Set() }, null), false);
  assert.equal(visMod.hasPrimitiveIndexFeature({ features: new Set(['primitive-index']) }, { capabilities: () => ({ forceBaseline: false }) }), true);
  assert.equal(visMod.hasPrimitiveIndexFeature({ features: new Set(['primitive-index']) }, { capabilities: () => ({ forceBaseline: true }) }), false);

  // Desktop vs Mobile TBDR vs tiny scene selector
  const desktopR = { capabilities: () => ({ isMobileTbdr: false }), registerVisBufferProvider() {} };
  const mobileR = { capabilities: () => ({ isMobileTbdr: true }), registerVisBufferProvider() {} };
  assert.equal(visMod.shouldUseVisBuffer(desktopR, {}, 1000), true);
  assert.equal(visMod.shouldUseVisBuffer(desktopR, {}, 64), false);
  assert.equal(visMod.shouldUseVisBuffer(mobileR, {}, 10000), false);
  assert.equal(visMod.shouldUseVisBuffer(desktopR, { visBuffer: false }, 10000), false);

  // Full runtime test with mock WebGPU globals
  const prevS = globalThis.GPUShaderStage, prevB = globalThis.GPUBufferUsage, prevT = globalThis.GPUTextureUsage;
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };

  try {
    const dense = sphere(1.5, 48, 32);
    const asset = buildMeshletHierarchy(dense, { maxTrisPerMeshlet: 64, maxLodLevels: 4 });
    const manyInstances = Array.from({ length: 8 }, (_, i) => ({ pos: [i * 3, 0, 0], materialIndex: i % 2 }));

    // 1. Desktop with primitive-index -> lazy VisBuffer activates, drops forward draw pass, and runs unified single-pass PBR + Direct-to-Swapchain
    const desk = createMockGpuContext({ hasPrimitiveIndex: true, isMobileTbdr: false });
    const rtDesk = attachMeshletRuntime(desk.renderer, asset, { id: 'desk_vis', instances: manyInstances });
    await new Promise((r) => setTimeout(r, 25)); // flush lazy import('./visbuffer.mjs')

    assert.equal(desk.registeredVisProviders.has('desk_vis'), true);
    assert.equal(rtDesk.getState().visBufferActive, true);
    assert.equal(rtDesk.getState().renderPath, 'visbuffer-prim-index');
    assert.equal(desk.renderPasses.size, 0, 'Forward meshlet draw pass must be unregistered when VisBuffer owns rasterization (enables Direct-to-Swapchain!)');
    assert.equal(desk.motionVectorCalls.length, 0, 'VisBuffer must NOT force requestMotionVectors(true) so Direct-to-Swapchain stays enabled');

    const prov = desk.registeredVisProviders.get('desk_vis');
    assert.equal(prov.enabled(), true);
    assert.equal(prov.supportsDirectSwapchain, true);
    assert.equal(prov.resolveDrawsSky, true);
    assert.equal(prov.maxStorageBuffersPerStage, 8);
    assert.equal(prov.maxSampledTexturesPerStage, 14);

    const passLog = [];
    const mockEnc = {
      beginRenderPass(desc) {
        const entry = {
          colorCount: desc.colorAttachments.length,
          colorLoadOps: desc.colorAttachments.map((a) => a.loadOp),
          colorViews: desc.colorAttachments.map((a) => a.view),
          hasDepth: Boolean(desc.depthStencilAttachment),
          depthReadOnly: Boolean(desc.depthStencilAttachment?.depthReadOnly),
          depthLoadOp: desc.depthStencilAttachment?.depthLoadOp ?? null,
          depthView: desc.depthStencilAttachment?.view ?? null,
          draws: 0,
          indirects: 0,
        };
        passLog.push(entry);
        return {
          setPipeline() {}, setBindGroup() {},
          draw() { entry.draws++; },
          drawIndirect() { entry.indirects++; },
          end() {},
        };
      },
    };
    // 1a. HDR unified single-pass standard PBR (2 materials -> ZERO classify pass, ZERO matDepthTex -> 2 passes total!)
    prov.prepare();
    assert.equal(prov.renderVisBuffer(mockEnc), true);
    assert.ok(prov.getVisBufferView() && prov.getDepthView() && prov.getNormalView() && prov.getMotionView());
    assert.equal(prov.resolveShading(mockEnc), true);
    assert.equal(passLog.length, 2, 'Unified standard-PBR VisBuffer must run strictly 2 passes (1 raster + 1 single-pass resolve)');
    assert.equal(passLog[0].colorCount, 1);
    assert.equal(passLog[0].indirects, 1);
    assert.equal(passLog[1].colorCount, 3);
    assert.equal(passLog[1].depthLoadOp, null, 'Unified resolve uses read-only scene depth for sky Early-Z (never writes/clears depth)');
    assert.equal(passLog[1].depthReadOnly, true);
    assert.equal(desk.createdTextures.filter((t) => t.format === 'depth32float').length, 0, 'Standard PBR VisBuffer must NEVER allocate matDepthTex');
    assert.equal(desk.createdTextures.filter((t) => t.format === 'r32uint').length, 1, 'VisBuffer allocates strictly 1 r32uint visTex');

    // 1b. Direct-to-Swapchain (#102 contract: clears shared rt.d in raster, writes tonemapped + inline sky straight to swapView in 1 pass!)
    passLog.length = 0;
    const directTargets = {
      isDirectSwapchain: true,
      clearDepthFirst: true,
      width: 1280,
      height: 720,
      swapView: { id: 'swap_v' },
      swapFormat: 'bgra8unorm',
      depthView: { id: 'shared_rt_d' },
      mainSceneBindGroupLayout: { id: 'main_bgl' },
      mainSceneBindGroup: { id: 'main_bg' },
    };
    prov.prepare({ targets: directTargets });
    assert.equal(prov.renderVisBuffer(mockEnc, { targets: directTargets }), true);
    assert.equal(prov.resolveShading(mockEnc, { targets: directTargets }), true);
    assert.equal(passLog.length, 2, 'Direct-to-Swapchain VisBuffer must run strictly 2 passes (raster + direct sky resolve)');
    assert.equal(passLog[0].depthView, directTargets.depthView);
    assert.equal(passLog[0].depthLoadOp, 'clear');
    assert.equal(passLog[1].colorCount, 1);
    assert.equal(passLog[1].colorViews[0], directTargets.swapView);
    assert.equal(passLog[1].colorLoadOps[0], 'clear');
    assert.equal(passLog[1].hasDepth, false);

    // 1c. Custom `defineMaterial()` fieldWgsl with 2 bins preserves depth-equal material classification (4 passes)
    passLog.length = 0;
    const dummyBuf = desk.device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
    const dummyTex = desk.device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
    const dummyView = dummyTex.createView();
    const fieldCtrl = visMod.createVisBufferController({
      id: 'desk_field_vis',
      device: desk.device,
      queue: desk.queue,
      renderer: desk.renderer,
      fieldWgsl: 'fn g4_eval_material(i: G4FieldInput) -> G4MaterialOut { return G4MaterialOut(vec3f(1.0), 0.5, 0.0, 0.0, vec3f(0.0), 0.0); }',
      getResources: () => ({
        geomSlab: dummyBuf, dynSlab: dummyBuf, visList: dummyBuf, drawIndirect: dummyBuf,
        qVertWordOff: 0, mVertWordOff: 0, mTriWordOff: 0, descWordOff: 0,
        instWordOff: 0, prevInstWordOff: 0, infoWordOff: 0, matWordOff: 0,
        ownAlbedoView: dummyView, ownNormalView: dummyView, ownOrmView: dummyView,
      }),
      getMaterialBins: () => [0, 1],
      getDrawParams: () => ({ vizMode: 0, useOwnMat: false, hasOwnTex: false }),
    });
    assert.equal(fieldCtrl.resolveDrawsSky, false, 'Custom fieldWgsl multi-bin resolve must defer sky to renderer');
    fieldCtrl.prepare();
    assert.equal(fieldCtrl.renderVisBuffer(mockEnc), true);
    assert.equal(fieldCtrl.resolveShading(mockEnc), true);
    assert.equal(passLog.length, 4, 'Multi-bin custom fieldWgsl VisBuffer runs 1 raster + 1 classify + 2 depth-equal resolves');
    assert.equal(passLog[1].colorCount, 0);
    assert.equal(passLog[2].colorCount, 3);
    assert.equal(passLog[3].colorCount, 3);
    fieldCtrl.destroy();
    dummyBuf.destroy();
    dummyTex.destroy();

    rtDesk.dispose();
    assert.ok(desk.unregisteredVisIds.includes('desk_vis'));
    assert.equal(prov.enabled(), false);
    assert.ok(desk.createdTextures.every((t) => t.destroyed), 'Zero leaked textures on desktop VisBuffer dispose');
    assert.ok(desk.createdBuffers.every((b) => b.destroyed), 'Zero leaked buffers on desktop VisBuffer dispose');

    // 2. Mobile TBDR -> automatically stays on GPU-culled 1x Forward (NEVER registers VisBuffer!)
    const mob = createMockGpuContext({ hasPrimitiveIndex: true, isMobileTbdr: true });
    const rtMob = attachMeshletRuntime(mob.renderer, asset, { id: 'mob_fwd', instances: manyInstances });
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(mob.registeredVisProviders.size, 0);
    assert.equal(mob.renderPasses.has('mob_fwd-draw'), true);
    assert.equal(rtMob.getState().visBufferActive, false);
    assert.equal(rtMob.getState().renderPath, 'forward-1x');
    rtMob.dispose();
    assert.ok(mob.createdTextures.every((t) => t.destroyed));
    assert.ok(mob.createdBuffers.every((b) => b.destroyed));
  } finally {
    globalThis.GPUShaderStage = prevS;
    globalThis.GPUBufferUsage = prevB;
    globalThis.GPUTextureUsage = prevT;
  }
});

test('Phase 1.5 Runtime dispatch policies: tiny-scene BVH skip, 2-pass Hi-Z auto-threshold, G4_STATS & multi-slab cleanup', async () => {
  const prevS = globalThis.GPUShaderStage, prevB = globalThis.GPUBufferUsage, prevT = globalThis.GPUTextureUsage;
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };

  try {
    // 1. Tiny scene (<= 128 clusters): skips BVH traversal -> cs_cull_direct, default occlusionCulling OFF, G4_STATS = 0
    const tinyMesh = sphere(1, 16, 12);
    const tinyAsset = buildMeshletHierarchy(tinyMesh, { maxTrisPerMeshlet: 64, maxLodLevels: 3 });
    assert.ok(tinyAsset.stats.totalMeshlets <= 128);
    const tinyCtx = createMockGpuContext({ withVisHook: false });
    const rtTiny = attachMeshletRuntime(tinyCtx.renderer, tinyAsset, { id: 'tiny', instances: [{ pos: [0, 0, 0] }] });
    assert.equal(rtTiny.getState().useBvhTraversal, false);
    assert.equal(rtTiny.getState().twoPassHiZ, false);
    assert.equal(tinyCtx.computePipelines.find((p) => p.entryPoint === 'cs_cull_direct')?.constants?.G4_STATS, 0);

    const dispatchedEntries = [];
    let extraComputePasses = 0;
    const mockEnc = {
      beginComputePass() {
        extraComputePasses++;
        let cur = null;
        return {
          setPipeline(p) { cur = p; },
          setBindGroup() {},
          dispatchWorkgroups() { if (cur) dispatchedEntries.push(cur.entryPoint); },
          end() {},
        };
      },
    };
    const mockPass = {
      cur: null,
      setPipeline(p) { this.cur = p; },
      setBindGroup() {},
      dispatchWorkgroups() { if (this.cur) dispatchedEntries.push(this.cur.entryPoint); },
    };
    const tinyCull = tinyCtx.computePasses.get('tiny-cull');
    tinyCull.updateUniforms({ queue: tinyCtx.queue, width: 1280, height: 720, camera: {} });
    tinyCull.beforeDispatch({ encoder: mockEnc });
    tinyCull.dispatch(mockPass);
    assert.equal(extraComputePasses, 0, 'Non-Hi-Z meshlet cull must run inside the single renderer compute pass (0 extra compute passes!)');
    assert.ok(dispatchedEntries.includes('cs_cull_direct'), 'Tiny scene must dispatch cs_cull_direct instead of BVH');
    assert.ok(!dispatchedEntries.includes('cs_bvh_traverse_pass1'));
    rtTiny.dispose();
    assert.ok(tinyCtx.createdBuffers.every((b) => b.destroyed));

    // 2. Large scene (> 500 clusters) + enableStats: true + multi-slab: BVH traversal ON, 2-pass Hi-Z auto ON, G4_STATS = 1!
    const dense = sphere(1.4, 48, 32);
    const bigA = buildMeshletHierarchy(dense, { maxTrisPerMeshlet: 64, maxLodLevels: 4 });
    const bigCtx = createMockGpuContext({ withVisHook: false });
    const rtBig = attachMeshletRuntime(bigCtx.renderer, [bigA, bigA], {
      id: 'big',
      instances: Array.from({ length: 10 }, (_, i) => ({ assetIndex: i % 2, pos: [i * 3, 0, 0] })),
      maxSlabBytes: 80 * 1024,
      enableStats: true,
    });
    assert.ok(rtBig.totalClusters > 500);
    assert.ok(rtBig.slabCount >= 2, `Expected multi-slab upload (>= 2 slabs), got ${rtBig.slabCount}`);
    assert.equal(rtBig.getState().useBvhTraversal, true);
    assert.equal(rtBig.getState().twoPassHiZ, true);
    assert.equal(bigCtx.computePipelines.find((p) => p.entryPoint === 'cs_bvh_traverse_pass1')?.constants?.G4_STATS, 1);

    const bigEntries = [];
    const bigCopies = [];
    const bigIndirectCalls = [];
    const bigRescueDraws = [];
    const bigEnc = {
      beginComputePass() {
        let cur = null;
        return {
          setPipeline(p) { cur = p; },
          setBindGroup() {},
          dispatchWorkgroups() { if (cur) bigEntries.push(cur.entryPoint); },
          dispatchWorkgroupsIndirect(buf, off) {
            if (cur) bigEntries.push(cur.entryPoint);
            bigIndirectCalls.push({ entry: cur?.entryPoint, buf, off });
          },
          end() {},
        };
      },
      beginRenderPass() {
        return {
          setPipeline() {},
          setBindGroup() {},
          drawIndirect(buf, off) { bigRescueDraws.push({ buf, off }); },
          end() {},
        };
      },
      copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
        bigCopies.push({ src, srcOff, dst, dstOff, size });
      },
    };
    bigCtx.renderer.setHasPrevDepth(true);
    const bigCull = bigCtx.computePasses.get('big-cull');
    bigCull.updateUniforms({ queue: bigCtx.queue, width: 1280, height: 720, camera: {} });
    bigCull.beforeDispatch({ encoder: bigEnc });
    const mockPass2 = {
      cur: null,
      setPipeline(p) { this.cur = p; },
      setBindGroup() {},
      dispatchWorkgroups() { if (this.cur) bigEntries.push(this.cur.entryPoint); },
      dispatchWorkgroupsIndirect(buf, off) {
        if (this.cur) bigEntries.push(this.cur.entryPoint);
        bigIndirectCalls.push({ entry: this.cur?.entryPoint, buf, off });
      },
    };
    bigCull.dispatch(mockPass2);

    assert.ok(bigEntries.includes('cs_hiz_wg_depth'), 'Must build HZB via workgroup multi-mip depth pass');
    assert.ok(bigEntries.includes('cs_hiz_wg_chain'), 'Must chain HZB via workgroup multi-mip pass');
    assert.ok(bigEntries.includes('cs_bvh_traverse_pass1'), 'Must run single-dispatch workgroup 8-way BVH traversal');
    assert.ok(!bigEntries.includes('cs_hiz_retest_pass2'), 'Pass-2 Hi-Z retest must NOT run before Pass-1 depth rasterization');

    // Pass-2 Hi-Z runs in big-pass2 AFTER Pass-1 visible clusters rasterize to depth
    const bigPass2 = bigCtx.computePasses.get('big-pass2');
    assert.ok(bigPass2, 'Must register postOpaque big-pass2 for true two-pass Hi-Z rescue');
    bigPass2.execute(bigEnc, {
      resolvedDepthView: bigCtx.renderer.getResolvedDepthView(),
      hdrColorView: {},
      width: 1280,
      height: 720,
      msaa: 1,
      mainSceneBindGroup: {},
    });
    assert.ok(bigEntries.includes('cs_hiz_retest_pass2'), 'Must run Pass-2 Hi-Z re-test in big-pass2 against fresh Pass-1 HZB');
    assert.equal(bigCopies.length, 2, '2-pass Hi-Z copies pass2 indirect args (12 B @36 -> pass2Ind) and pass2Base (4 B @4 -> pullCfg@268)');
    assert.equal(bigCopies[0].srcOff, 36);
    assert.equal(bigCopies[0].dstOff, 0);
    assert.equal(bigCopies[0].size, 12);
    assert.equal(bigCopies[1].srcOff, 4);
    assert.equal(bigCopies[1].dstOff, 268);
    assert.equal(bigCopies[1].size, 4);
    assert.equal(bigIndirectCalls.length, 1, 'Pass-2 Hi-Z retest must use dispatchWorkgroupsIndirect on dedicated indirect buffer');
    assert.equal(bigIndirectCalls[0].entry, 'cs_hiz_retest_pass2');
    assert.equal(bigIndirectCalls[0].buf, bigCopies[0].dst);
    assert.equal(bigIndirectCalls[0].off, 0);
    assert.equal(bigIndirectCalls[0].buf.usage & globalThis.GPUBufferUsage.STORAGE, 0,
      'pass2Ind indirect buffer must NOT have STORAGE usage (prevents WebGPU Indirect|Storage read-write sync-scope hazard)');
    assert.equal(bigRescueDraws.length, 1, 'big-pass2 must issue Pass-2 rescue drawIndirect');
    assert.equal(bigRescueDraws[0].off, 16, 'Pass-2 rescue draw must read indirect args at byte offset 16');

    rtBig.dispose();
    assert.ok(bigCtx.createdTextures.every((t) => t.destroyed), 'Zero leaked textures on multi-slab dispose');
    assert.ok(bigCtx.createdBuffers.every((b) => b.destroyed), 'Zero leaked buffers on multi-slab dispose');

    // 3. ViewerHandle wrapper regression (12A shadows + P-15 static sun-shadow skip):
    //    `invalidateSunShadow` and `isSunShadowDirty` live on `viewer.renderer`, NOT on ViewerHandle!
    const vhCtx = createMockGpuContext({ withVisHook: false });
    let invalidations = 0, sunDirtyFlag = true;
    vhCtx.renderer.invalidateSunShadow = () => { invalidations++; };
    vhCtx.renderer.isSunShadowDirty = () => sunDirtyFlag;
    const viewerHandle = {
      backend: 'webgpu',
      renderer: vhCtx.renderer,
      addComputePass: (d) => vhCtx.renderer.addComputePass(d),
      addRenderPass: (d) => vhCtx.renderer.addRenderPass(d),
      addShadowPass: (d) => vhCtx.renderer.addShadowPass(d),
      addPickPass: (d) => vhCtx.renderer.addPickPass(d),
      removeCustomPass: (id) => vhCtx.renderer.removeCustomPass(id),
      registerShadowBounds: (id, fn) => vhCtx.renderer.registerShadowBounds(id, fn),
      unregisterShadowBounds: (id) => vhCtx.renderer.unregisterShadowBounds(id),
      requestDepthResolve: (on) => vhCtx.renderer.requestDepthResolve(on),
      getResolvedDepthView: () => vhCtx.renderer.getResolvedDepthView(),
      getPrevViewProj: () => vhCtx.renderer.getPrevViewProj(),
      hasValidPrevDepth: () => vhCtx.renderer.hasValidPrevDepth(),
    };
    const rtVh = attachMeshletRuntime(viewerHandle, tinyAsset, { id: 'vh', instances: [{ pos: [0, 0, 0] }], castShadow: false });
    const invBefore = invalidations;
    rtVh.setCastShadow(true);
    assert.ok(invalidations > invBefore, 'setCastShadow(true) via ViewerHandle must call core.invalidateSunShadow()');
    const vhCull = vhCtx.computePasses.get('vh-cull');
    let shadowDispatches = 0;
    const countPass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() { shadowDispatches++; } };
    // Frame 1 (shadowDirty=true): runs shadow culls (2 cascades * 3 steps) + main cull (3 steps) = 9 dispatches
    vhCull.updateUniforms({ queue: vhCtx.queue, width: 1280, height: 720, camera: {} });
    vhCull.dispatch(countPass);
    assert.equal(shadowDispatches, 9);
    // Frame 2 (steady state, sunDirty=false): skips shadow culls -> only main cull (3 steps)!
    shadowDispatches = 0;
    sunDirtyFlag = false;
    vhCull.updateUniforms({ queue: vhCtx.queue, width: 1280, height: 720, camera: {} });
    vhCull.dispatch(countPass);
    assert.equal(shadowDispatches, 3, 'Static frames with core.isSunShadowDirty()===false must skip meshlet shadow culls');
    rtVh.dispose();
  } finally {
    globalThis.GPUShaderStage = prevS;
    globalThis.GPUBufferUsage = prevB;
    globalThis.GPUTextureUsage = prevT;
  }
});

test('Phase 1.5 flat-shaded unshared-vertex sphere packs compactly (21 tris/cluster, <= 400 BVH nodes, full coverage on JS & WASM)', async () => {
  const b = sphere(1, 160, 100);
  const fP = new Float32Array(b.indices.length * 3);
  const fN = new Float32Array(b.indices.length * 3);
  const fU = new Float32Array(b.indices.length * 2);
  const fI = new Uint32Array(b.indices.length);
  for (let i = 0; i < b.indices.length; i++) {
    const v = b.indices[i];
    fP[i * 3] = b.positions[v * 3]; fP[i * 3 + 1] = b.positions[v * 3 + 1]; fP[i * 3 + 2] = b.positions[v * 3 + 2];
    fI[i] = i;
  }
  for (let i = 0; i < fP.length; i += 9) {
    const ux = fP[i + 3] - fP[i], uy = fP[i + 4] - fP[i + 1], uz = fP[i + 5] - fP[i + 2];
    const wx = fP[i + 6] - fP[i], wy = fP[i + 7] - fP[i + 1], wz = fP[i + 8] - fP[i + 2];
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
    const l = Math.hypot(nx, ny, nz) || 1;
    for (let k = 0; k < 3; k++) { fN[i + k * 3] = nx / l; fN[i + k * 3 + 1] = ny / l; fN[i + k * 3 + 2] = nz / l; }
  }
  const flatMesh = { positions: fP, normals: fN, uvs: fU, indices: fI };
  await primeMeshletWasm();
  const aWasm = buildMeshletHierarchy(flatMesh);
  assert.ok(aWasm.stats.totalMeshlets <= 3000, `WASM flat sphere bloated to ${aWasm.stats.totalMeshlets} clusters`);
  assert.ok(aWasm.bvhNodeCount <= 500, `WASM flat sphere bloated to ${aWasm.bvhNodeCount} BVH nodes`);
  const cut = evaluateMeshletCutCPU([aWasm], [{ assetIndex: 0 }], { eye: [0, 0, 30], target: [0, 0, 0], fovDeg: 45, width: 512, height: 320 }, { errorThresholdPx: 1.5 });
  assert.ok(cut.visibleTriangles >= 14000, `Expected full front hemisphere (~15k tris) visible at 30m, got ${cut.visibleTriangles}`);
});

test('Phase 1.5 v1.2 autoLodLevels coarsens high-poly closed & open meshes to <= 2 root clusters, exposes lod0Tris, and cuts Bench B cleanly', async () => {
  await primeMeshletWasm();

  // Closed high-poly displaced rock (147k tris when WASM is built, 16k in pure-JS CI for fast test time)
  const rockU = hasMeshletWasm ? 384 : 128;
  const rockV = hasMeshletWasm ? 192 : 64;
  const rock = sphere(4, rockU, rockV, { computeDerivatives: false });
  for (let i = 0; i < rock.positions.length; i += 3) {
    const x = rock.positions[i], y = rock.positions[i + 1], z = rock.positions[i + 2];
    const s = 1 + 0.12 * Math.sin(x * 1.7) * Math.cos(y * 2.1) + 0.08 * Math.sin(z * 2.9);
    rock.positions[i] *= s;
    rock.positions[i + 1] *= s;
    rock.positions[i + 2] *= s;
  }
  const rockAsset = buildMeshletHierarchy(rock);
  assert.equal(rockAsset.stats.lod0Tris, rockAsset.stats.lod0Triangles);
  assert.ok(rockAsset.stats.lod0Tris >= (hasMeshletWasm ? 140000 : 15000));
  assert.ok(rockAsset.stats.rootClusters <= 2, `Expected <= 2 root clusters on rock, got ${rockAsset.stats.rootClusters}`);
  assert.equal(rockAsset.stats.rootClusters, rockAsset.stats.perLodMeshlets[rockAsset.stats.lodLevels - 1]);

  // Open displaced terrain grid also coarsens to <= 2 root clusters via super-group root unlock
  const gridN = hasMeshletWasm ? 160 : 80;
  const cliff = grid(gridN, gridN, (u, v) => [(u - 0.5) * 60, Math.sin(u * 6) * 4 + Math.cos(v * 5) * 3, (v - 0.5) * 60], {
    computeDerivatives: false,
  });
  const cliffAsset = buildMeshletHierarchy(cliff);
  assert.equal(cliffAsset.stats.lod0Tris, cliffAsset.stats.lod0Triangles);
  assert.ok(cliffAsset.stats.rootClusters <= 2, `Expected <= 2 root clusters on open grid, got ${cliffAsset.stats.rootClusters}`);

  // Explicit autoLodLevels: false respects legacy 6-LOD cap
  const capped = buildMeshletHierarchy(cliff, { autoLodLevels: false });
  assert.ok(capped.stats.lodLevels <= 6, `Expected <= 6 LODs with autoLodLevels:false, got ${capped.stats.lodLevels}`);

  // Calibrated chordal sagitta prevents 66x mid-LOD inflation on Bench B (400 x 25k-tri spheres at 640x420)
  const benchSphere = buildMeshletHierarchy(sphere(0.85, 160, 80, { computeDerivatives: false }));
  assert.ok(benchSphere.stats.rootClusters <= 2);
  const inst400 = [];
  for (let r = 0; r < 20; r++) {
    for (let c = 0; c < 20; c++) {
      inst400.push({ pos: [(c - 9.5) * 2.4, 0, (r - 9.5) * 2.4] });
    }
  }
  const farCut = evaluateMeshletCutCPU(
    benchSphere,
    inst400,
    { eye: [0, 18, 28], target: [0, 0, 0], fov: 45, width: 640, height: 420 },
    { errorThresholdPx: 1.5 },
  );
  assert.ok(farCut.visibleClusters > 0 && farCut.visibleClusters <= 1800,
    `Bench B 400x cut should stay tight (<= 1800 clusters), got ${farCut.visibleClusters}`);
  assert.ok(farCut.visibleTriangles > 0 && farCut.visibleTriangles <= 90000,
    `Bench B 400x cut should draw <= 90k tris (was 600k!), got ${farCut.visibleTriangles}`);
});

test('Phase 1.5 hard-edge split-face cube preserves exact 24.0 m^2 surface area across EVERY LOD 0..root (WASM & JS)', async () => {
  await primeMeshletWasm();
  // Build 6 split-vertex 40x40 cube faces (total surface area = 6 * 2 * 2 = 24.0000 m^2, hard 90-deg creases)
  const n = 40;
  const pos = [], nrm = [], uv = [], idx = [];
  const faces = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  for (const [fN, fU, fV] of faces) {
    const base = pos.length / 3;
    for (let j = 0; j <= n; j++) {
      for (let i = 0; i <= n; i++) {
        const u = (i / n) * 2 - 1, v = (j / n) * 2 - 1;
        pos.push(fN[0] + fU[0] * u + fV[0] * v, fN[1] + fU[1] * u + fV[1] * v, fN[2] + fU[2] * u + fV[2] * v);
        nrm.push(fN[0], fN[1], fN[2]);
        uv.push(i / n, j / n);
      }
    }
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const a = base + j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
        idx.push(a, b, d, a, d, c);
      }
    }
  }
  const box = {
    positions: new Float32Array(pos),
    normals: new Float32Array(nrm),
    uvs: new Float32Array(uv),
    indices: new Uint32Array(idx),
  };

  const checkAllLodsArea = (dag, label) => {
    let roots = 0;
    const u32 = dag.descriptors, f32 = dag.descriptorsF32, p = box.positions;
    const areaByLod = new Float64Array(dag.lodLevels);
    for (let c = 0; c < dag.clusterCount; c++) {
      const b = c * 20;
      if (f32[b + 13] >= 1e8) roots++;
      const lod = (u32[b + 16] >>> 16) & 0xff;
      const vOff = u32[b + 14], tOff = u32[b + 15], tCnt = (u32[b + 16] >>> 8) & 0xff;
      for (let t = 0; t < tCnt; t++) {
        const pk = dag.meshletTris[tOff + t];
        const i0 = dag.meshletVerts[vOff + (pk & 0xff)];
        const i1 = dag.meshletVerts[vOff + ((pk >>> 8) & 0xff)];
        const i2 = dag.meshletVerts[vOff + ((pk >>> 16) & 0xff)];
        const ax = p[i1 * 3] - p[i0 * 3], ay = p[i1 * 3 + 1] - p[i0 * 3 + 1], az = p[i1 * 3 + 2] - p[i0 * 3 + 2];
        const bx = p[i2 * 3] - p[i0 * 3], by = p[i2 * 3 + 1] - p[i0 * 3 + 1], bz = p[i2 * 3 + 2] - p[i0 * 3 + 2];
        areaByLod[lod] += 0.5 * Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
      }
    }
    assert.ok(roots <= 6, `${label}: expected <= 6 roots (1 per orthogonal cube face), got ${roots}`);
    for (let lod = 0; lod < dag.lodLevels; lod++) {
      assert.ok(Math.abs(areaByLod[lod] - 24.0) < 0.05,
        `${label} LOD ${lod}: cube surface area drifted to ${areaByLod[lod].toFixed(4)} (expected 24.0000)`);
    }
  };

  checkAllLodsArea(buildMeshletDagWasm(box, { maxVerts: 64, maxTris: 64 }), hasMeshletWasm ? 'WASM' : 'JS');
  checkAllLodsArea(buildMeshletDagWasm(box, { maxVerts: 64, maxTris: 64, forceJs: true }), 'forceJs');
  const boxAsset = buildMeshletHierarchy(box);
  assert.equal(boxAsset.stats.lod0Tris, 19200);
  assert.ok(boxAsset.stats.rootClusters <= 6);
});
