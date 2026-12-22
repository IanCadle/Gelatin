// Stage 7 · Item 7.3a — Meshlet consistent group LOD sphere (Fixes F40):
// 1. Dense terrain vertical-ray exact-single-LOD cut (0% overlap, 0% holes) on BOTH WASM & pure-JS,
//    verifying parent.lodSphere === child.parentSphere while keeping tight selfSphere for frustum/cone/Hi-Z culling.
// 2. Legacy fallback (no lodSpheres) & strict WebGPU 1.0 <= 8 storage buffers in MESHLET_BVH_CULL_WGSL.
// 3. Round-trip & backward compatibility across .g4pack (v1), streamed DAG pages (v1), and browser cache (v2)
//    with ZERO version bumps and unchanged 20-word descriptor records.
// 4. Live Rust Naga 31.0.1 WGSL validation & unchanged WASM_ABI_VERSION / MESHLET_DESC_BYTES.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { createScene, geom } from '../src/index.mjs';
import {
  buildMeshletHierarchy,
  evaluateMeshletCutCPU,
  packMultiSlabAssets,
  attachMeshletRuntime,
  primeMeshletWasm,
  MESHLET_DESC_BYTES,
  MESHLET_BVH_BYTES,
  MESHLET_BVH_CULL_WGSL,
  MESHLET_CULL_WGSL,
  MESHLET_RENDER_WGSL,
  MESHLET_SHADOW_WGSL,
  MESHLET_PICK_WGSL,
} from '../src/meshlet/index.mjs';
import {
  CLOD_CACHE_SCHEMA_VERSION,
  serializeClodCacheBlob,
  deserializeClodCacheBlob,
} from '../src/meshlet/clod-cache.mjs';
import {
  DAG_PAGE_VERSION,
  buildDagPages,
  decodeDagPage,
} from '../src/meshlet/stream.mjs';
import {
  G4PACK_VERSION,
  bakeSceneSnapshot,
  loadSceneSnapshot,
} from '../src/bake/index.mjs';
import {
  WASM_ABI_VERSION,
  loadMeshletWasm,
  buildMeshletDagWasm,
  isWasmLoaded,
} from '../src/wasm/index.mjs';
import {
  MESHLET_DESC_WORDS,
  unpackQuantizedMeshletVertex,
  unpackMeshletTriangle,
} from '../src/wasm/meshlet-js.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { install, canvas, log } from './helpers/fake-gpu.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

/** Build a hilly terrain grid of `segs x segs` quads (`2 * segs^2` triangles) over `[-half, +half]^2`. */
function makeTerrainGrid(segs, size = 120) {
  const n = segs + 1;
  const half = size * 0.5;
  const positions = new Float32Array(n * n * 3);
  const uvs = new Float32Array(n * n * 2);
  for (let iz = 0; iz < n; iz++) {
    const v = iz / segs;
    const z = -half + v * size;
    for (let ix = 0; ix < n; ix++) {
      const u = ix / segs;
      const x = -half + u * size;
      const y = 3.2 * Math.sin(x * 0.085) * Math.cos(z * 0.075)
        + 1.4 * Math.sin((x + z) * 0.16)
        + 0.45 * Math.cos((x * 1.3 - z * 0.9) * 0.24);
      const vi = iz * n + ix;
      positions[vi * 3] = x;
      positions[vi * 3 + 1] = y;
      positions[vi * 3 + 2] = z;
      uvs[vi * 2] = u;
      uvs[vi * 2 + 1] = v;
    }
  }
  const indices = new Uint32Array(segs * segs * 6);
  let wi = 0;
  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iz * n + ix;
      const b = a + 1;
      const c = a + n;
      const d = c + 1;
      indices[wi++] = a; indices[wi++] = c; indices[wi++] = b;
      indices[wi++] = b; indices[wi++] = c; indices[wi++] = d;
    }
  }
  return { positions, uvs, indices, half };
}

/**
 * Drop `gridN x gridN` interior vertical rays onto the drawn meshlet cut and count how many
 * triangles cover each `(x, z)` sample (using a fast uniform 2D XZ bin grid).
 */
function probeVerticalRays(asset, cut, half, gridN = 80) {
  const q = asset.quantized;
  const qv = q.quantVerts;
  const mv = q.meshletVerts;
  const mt = q.meshletTris;
  const dU = asset.clodDescriptors;
  const minX = -half, maxX = half, minZ = -half, maxZ = half;
  const span = maxX - minX;
  const bins = 64;
  const cells = Array.from({ length: bins * bins }, () => []);
  const posCache = new Float32Array(q.vertexCount * 3);
  const posValid = new Uint8Array(q.vertexCount);
  const getV = (gv) => {
    if (!posValid[gv]) {
      const u = unpackQuantizedMeshletVertex(qv, gv, q.boundsMin, q.boundsExtent);
      posCache[gv * 3] = u.position[0];
      posCache[gv * 3 + 1] = u.position[1];
      posCache[gv * 3 + 2] = u.position[2];
      posValid[gv] = 1;
    }
    return gv * 3;
  };

  // Collect all drawn triangles into 2D XZ acceleration bins
  const tris = [];
  for (const vis of cut.visible) {
    const mi = vis.localMeshletIndex;
    const cb = mi * MESHLET_DESC_WORDS;
    const vOff = dU[cb + 14];
    const tOff = dU[cb + 15];
    const tCnt = (dU[cb + 16] >>> 8) & 0xff;
    const lod = (dU[cb + 16] >>> 16) & 0xff;
    for (let ti = 0; ti < tCnt; ti++) {
      const [l0, l1, l2] = unpackMeshletTriangle(mt[tOff + ti]);
      const o0 = getV(mv[vOff + l0]);
      const o1 = getV(mv[vOff + l1]);
      const o2 = getV(mv[vOff + l2]);
      const ax = posCache[o0], az = posCache[o0 + 2];
      const bx = posCache[o1], bz = posCache[o1 + 2];
      const cx = posCache[o2], cz = posCache[o2 + 2];
      const tIdx = tris.length;
      tris.push([ax, az, bx, bz, cx, cz, lod]);
      const x0 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.min(ax, bx, cx) - minX) / span) * bins)));
      const x1 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.max(ax, bx, cx) - minX) / span) * bins)));
      const z0 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.min(az, bz, cz) - minZ) / span) * bins)));
      const z1 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.max(az, bz, cz) - minZ) / span) * bins)));
      for (let bzI = z0; bzI <= z1; bzI++) {
        for (let bxI = x0; bxI <= x1; bxI++) cells[bzI * bins + bxI].push(tIdx);
      }
    }
  }

  let totalRays = 0, singleHit = 0, multiHit = 0, diffLodMulti = 0, miss = 0;
  const margin = span * 0.04;
  for (let rz = 0; rz < gridN; rz++) {
    for (let rx = 0; rx < gridN; rx++) {
      // Irrational-fraction offset avoids exact shared-edge tie ambiguities
      const px = minX + margin + ((rx + 0.3719) / gridN) * (span - 2 * margin);
      const pz = minZ + margin + ((rz + 0.6183) / gridN) * (span - 2 * margin);
      const bxI = Math.max(0, Math.min(bins - 1, Math.floor(((px - minX) / span) * bins)));
      const bzI = Math.max(0, Math.min(bins - 1, Math.floor(((pz - minZ) / span) * bins)));
      const bucket = cells[bzI * bins + bxI];
      let hits = 0;
      let firstLod = -1;
      let mixedLod = false;
      for (let k = 0; k < bucket.length; k++) {
        const [ax, az, bx, bz, cx, cz, lod] = tris[bucket[k]];
        const e0 = (bx - ax) * (pz - az) - (bz - az) * (px - ax);
        const e1 = (cx - bx) * (pz - bz) - (cz - bz) * (px - bx);
        const e2 = (ax - cx) * (pz - cz) - (ayZero(az, cz) * (px - cx));
        // Exact 2D signed area test (both windings)
        if ((e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0)) {
          const area = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
          if (Math.abs(area) > 1e-10) {
            hits++;
            if (firstLod < 0) firstLod = lod;
            else if (lod !== firstLod) mixedLod = true;
          }
        }
      }
      totalRays++;
      if (hits === 0) miss++;
      else if (hits === 1) singleHit++;
      else {
        multiHit++;
        if (mixedLod) diffLodMulti++;
      }
    }
  }
  return {
    totalRays,
    singleHit,
    multiHit,
    diffLodMulti,
    miss,
    overlapPct: +((diffLodMulti / Math.max(1, totalRays)) * 100).toFixed(2),
    missPct: +((miss / Math.max(1, totalRays)) * 100).toFixed(2),
    drawnTris: tris.length,
  };
}

function ayZero(az, cz) {
  return az - cz;
}

test('7.3a (F40): vertical rays hit EXACTLY one LOD level (0% overlap, 0% holes) across mixed-LOD camera views on BOTH WASM and JS', async () => {
  await primeMeshletWasm();
  const hasWasm = isWasmLoaded().meshlet;

  const cams = [
    { eye: [0, 26, 78], target: [0, 0, 0], fovDeg: 48, width: 1280, height: 720 },
    { eye: [-45, 34, 92], target: [8, 0, -10], fovDeg: 48, width: 1280, height: 720 },
    { eye: [32, 18, 56], target: [-6, 0, -16], fovDeg: 48, width: 1280, height: 720 },
    // Camera directly inside coarse group LOD spheres (proves exact cut even at close/interior positions)
    { eye: [0, 8, 0], target: [24, 0, 24], fovDeg: 55, width: 1280, height: 720 },
  ];

  // Test both pure-JS (18,432 tris) and WASM (131,072 tris) dense hilly terrains
  const runs = [{ label: 'js', segs: 96, forceJs: true }];
  if (hasWasm) runs.push({ label: 'wasm', segs: 256, forceJs: false });

  for (const run of runs) {
    const terrain = makeTerrainGrid(run.segs, 120);
    const asset = buildMeshletHierarchy(terrain, { forceJs: run.forceJs });
    assert.ok(asset.lodSpheres instanceof Float32Array, `${run.label}: asset.lodSpheres must be a Float32Array`);
    assert.equal(asset.lodSpheres.length, asset.stats.totalMeshlets * 4, `${run.label}: asset.lodSpheres length must be 4 * totalMeshlets`);

    // Verify monotonic LOD sphere invariant:
    // - Every leaf (LOD 0) starts with lodSphere === selfSphere.
    // - For every non-root cluster, parentSphere strictly encloses lodSphere (guarantees monotonic cut!).
    const dF = asset.clodDescriptorsF32;
    const dU = asset.clodDescriptors;
    const ls = asset.lodSpheres;
    for (let c = 0; c < asset.stats.totalMeshlets; c++) {
      const cb = c * MESHLET_DESC_WORDS;
      const lb = c * 4;
      const lod = dU[cb + 16] >>> 16;
      const sx = dF[cb], sy = dF[cb + 1], sz = dF[cb + 2], sr = dF[cb + 3];
      const px = dF[cb + 4], py = dF[cb + 5], pz = dF[cb + 6], pr = dF[cb + 7];
      const lx = ls[lb], ly = ls[lb + 1], lz = ls[lb + 2], lr = ls[lb + 3];
      if (lod === 0) {
        assert.ok(Math.hypot(sx - lx, sy - ly, sz - lz) < 1e-5 && Math.abs(sr - lr) < 1e-5,
          `${run.label} leaf cluster ${c}: lodSphere must match selfSphere`);
      } else if (dF[cb + 13] < 5e8) {
        const dLP = Math.hypot(lx - px, ly - py, lz - pz) + lr;
        assert.ok(dLP <= pr * 1.002 + 1e-4, `${run.label} cluster ${c}: parentSphere (r=${pr}) must enclose lodSphere (need=${dLP})`);
      }
    }

    const legacyAsset = { ...asset, lodSpheres: null };
    let mixedViews = 0;
    for (let vi = 0; vi < cams.length; vi++) {
      const cut = evaluateMeshletCutCPU(asset, [{}], cams[vi], {
        errorThresholdPx: 1.5,
        enableFrustumCull: false,
        enableConeCull: false,
      });
      const legacyCut = evaluateMeshletCutCPU(legacyAsset, [{}], cams[vi], {
        errorThresholdPx: 1.5,
        enableFrustumCull: false,
        enableConeCull: false,
      });
      const activeLods = cut.perLodVisible.filter((n) => n > 0).length;
      if (activeLods >= 2) mixedViews++;
      const stats = probeVerticalRays(asset, cut, terrain.half, run.label === 'wasm' ? 100 : 80);
      const legStats = probeVerticalRays(legacyAsset, legacyCut, terrain.half, run.label === 'wasm' ? 100 : 80);
      console.log(
        `[7.3a ${run.label} view=${vi}] lods=${activeLods} drawnTris=${cut.visibleTriangles} (legacy=${legacyCut.visibleTriangles}, delta=${((cut.visibleTriangles - legacyCut.visibleTriangles) / Math.max(1, legacyCut.visibleTriangles) * 100).toFixed(1)}%) ` +
        `overlap=${stats.overlapPct}% (legacy=${legStats.overlapPct}%) miss=${stats.missPct}% perLod=[${cut.perLodVisible.join(',')}]`,
      );
      assert.equal(stats.diffLodMulti, 0, `${run.label} view ${vi}: coarse & fine LODs must NEVER overlap (got ${stats.overlapPct}% = ${stats.diffLodMulti}/${stats.totalRays} rays)`);
      assert.equal(stats.miss, 0, `${run.label} view ${vi}: cut must have 0 holes (got ${stats.miss}/${stats.totalRays} misses)`);
      assert.ok(cut.visibleTriangles < legacyCut.visibleTriangles,
        `${run.label} view ${vi}: total drawn triangles must fall vs inconsistent selfSphere cut (${cut.visibleTriangles} vs ${legacyCut.visibleTriangles})`);
    }
    assert.ok(mixedViews >= 2, `${run.label}: test views must exercise mixed-LOD cuts (got ${mixedViews})`);
  }
});

test('7.3a: packMultiSlabAssets, GPU MESHLET_BVH_CULL_WGSL (<= 8 storage), and legacy fallback without lodSpheres', async () => {
  const terrain = makeTerrainGrid(48, 80);
  const asset = buildMeshletHierarchy(terrain, { forceJs: true });
  assert.ok(asset.lodSpheres instanceof Float32Array);

  // Pure BVH node invariant stays intact
  assert.equal(asset.bvhNodes.byteLength, asset.bvhNodeCount * MESHLET_BVH_BYTES);
  const multi = packMultiSlabAssets([asset]);
  assert.equal(multi.bvhNodes.byteLength, multi.bvhNodeCount * MESHLET_BVH_BYTES);
  assert.ok(multi.lodSpheres instanceof Float32Array && multi.lodSpheres.length === asset.stats.totalMeshlets * 4);
  // assetInfo bvhInfo.z (word 14) carries 1-based BN offset to lodSpheres
  assert.ok(multi.assetInfoU32[14] > 0, 'assetInfo.bvhInfo.z must be non-zero when lodSpheres are present');

  // Strict WebGPU 1.0 limit check on MESHLET_BVH_CULL_WGSL (<= 8 storage, <= 16 textures, <= 12 uniforms)
  const storageBufs = (MESHLET_BVH_CULL_WGSL.match(/\bvar\s*<\s*storage\b/g) || []).length;
  const uniformBufs = (MESHLET_BVH_CULL_WGSL.match(/\bvar\s*<\s*uniform\b/g) || []).length;
  const sampledTex = (MESHLET_BVH_CULL_WGSL.match(/\bvar\s+\w+\s*:\s*texture_/g) || []).length;
  assert.ok(storageBufs <= 8, `MESHLET_BVH_CULL_WGSL storage buffers ${storageBufs} > 8`);
  assert.ok(uniformBufs <= 12, `MESHLET_BVH_CULL_WGSL uniform buffers ${uniformBufs} > 12`);
  assert.ok(sampledTex <= 16, `MESHLET_BVH_CULL_WGSL sampled textures ${sampledTex} > 16`);
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('bvhInfo.z'), 'MESHLET_BVH_CULL_WGSL must read optional lodSpheres offset from bvhInfo.z');

  // Legacy asset without lodSpheres falls back cleanly on CPU & GPU
  const legacyAsset = { ...asset, lodSpheres: null };
  const legacyMulti = packMultiSlabAssets([legacyAsset]);
  assert.equal(legacyMulti.assetInfoU32[14], 0, 'legacy asset without lodSpheres must set bvhInfo.z = 0');
  const cam = { eye: [0, 20, 60], target: [0, 0, 0], fovDeg: 48, width: 1280, height: 720 };
  const legacyCut = evaluateMeshletCutCPU(legacyAsset, [{}], cam, { errorThresholdPx: 1.5, enableFrustumCull: false, enableConeCull: false });
  assert.ok(legacyCut.visibleTriangles > 0, 'legacy asset without lodSpheres must still produce a valid cut');

  // Multi-asset GPU bvhLodData bit-exact unpacking across mixed new + legacy + odd/even cluster counts
  const a1 = buildMeshletHierarchy(geom.sphere(1, 24, 16), { forceJs: true });
  const a2 = { ...buildMeshletHierarchy(geom.sphere(1, 20, 12), { forceJs: true }), lodSpheres: null };
  const a3 = buildMeshletHierarchy(geom.sphere(1, 28, 18), { forceJs: true });
  const mixedMulti = packMultiSlabAssets([a1, a2, a3]);
  const bN = mixedMulti.bvhLodData;
  const bNF = new Float32Array(bN.buffer, bN.byteOffset, bN.length);
  [a1, a2, a3].forEach((a, k) => {
    const o = k * 48;
    const bvhInfoZ = mixedMulti.assetInfoU32[o + 14];
    if (!a.lodSpheres) {
      assert.equal(bvhInfoZ, 0, `mixedMulti asset ${k}: legacy asset must set bvhInfo.z = 0`);
      return;
    }
    assert.ok(bvhInfoZ > 0, `mixedMulti asset ${k}: asset with lodSpheres must set bvhInfo.z > 0`);
    for (let lm = 0; lm < a.stats.totalMeshlets; lm++) {
      const bnIdx = (bvhInfoZ - 1) + (lm >>> 1);
      const wordOff = bnIdx * 8 + ((lm & 1) ? 4 : 0);
      for (let j = 0; j < 4; j++) {
        assert.equal(bNF[wordOff + j], a.lodSpheres[lm * 4 + j], `mixedMulti asset ${k} cluster ${lm} lane ${j}`);
      }
    }
  });

  // Strict fake-gpu attach & render works with BOTH lodSpheres-present and legacy assets
  install();
  log.errors.length = 0;
  for (const testAsset of [asset, legacyAsset]) {
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
    await r.init(canvas(320, 180));
    const sc = createScene({ preset: 'outdoor' });
    await r.setScene(sc);
    const rt = attachMeshletRuntime(r, { assets: [testAsset], instances: [{}], visBuffer: false });
    await r.whenReady();
    r.render(cam, 0, { force: true });
    assert.deepEqual(log.errors, [], `fake-gpu errors: ${log.errors.join('; ')}`);
    rt.dispose();
    r.dispose();
  }
});

test('7.3a: lodSpheres round-trips through .g4pack (v1), streamed DAG pages (v1), and browser cache (v2) while reading legacy files cleanly', async () => {
  assert.equal(G4PACK_VERSION, 1, 'G4PACK_VERSION must remain 1');
  assert.equal(DAG_PAGE_VERSION, 1, 'DAG_PAGE_VERSION must remain 1');
  assert.equal(CLOD_CACHE_SCHEMA_VERSION, 2, 'CLOD_CACHE_SCHEMA_VERSION must remain 2');
  assert.equal(WASM_ABI_VERSION, 7, 'WASM_ABI_VERSION must remain 7');
  assert.equal(MESHLET_DESC_WORDS, 20, '20-word descriptor record must remain unchanged');
  assert.equal(MESHLET_DESC_BYTES, 80, '80-byte descriptor record must remain unchanged');

  await loadMeshletWasm().catch(() => null);
  const sphere = geom.sphere(2, 48, 32);
  const dag = buildMeshletDagWasm(sphere, { forceJs: true });
  assert.ok(dag.lodSpheres instanceof Float32Array && dag.lodSpheres.length === dag.clusterCount * 4);

  // 1. Browser cache (v2): round-trip with lodSpheres + legacy blob without lsLen
  const blobNew = serializeClodCacheBlob(dag);
  const restoredNew = deserializeClodCacheBlob(blobNew);
  assert.ok(restoredNew, 'new cache blob must deserialize');
  assert.deepEqual(Array.from(restoredNew.lodSpheres), Array.from(dag.lodSpheres));

  const legacyDag = { ...dag, lodSpheres: null };
  const blobOld = serializeClodCacheBlob(legacyDag);
  const restoredOld = deserializeClodCacheBlob(blobOld);
  assert.ok(restoredOld, 'legacy cache blob without lodSpheres must deserialize cleanly');
  assert.equal(restoredOld.lodSpheres, null);

  // 2. .g4pack (v1): round-trip with lodSpheres + legacy pack without lodSpheres
  const sc = createScene({ preset: 'outdoor' });
  sc.add('ball', sphere, { color: '#cccccc', roughness: 0.6 });
  const bakedNew = await bakeSceneSnapshot(sc, { meshlets: true, meshletOptions: { forceJs: true } });
  const loadedNew = await loadSceneSnapshot(bakedNew.bytes);
  assert.equal(loadedNew.clodAssets.length, 1);
  assert.ok(loadedNew.clodAssets[0].lodSpheres instanceof Float32Array);
  assert.equal(loadedNew.clodAssets[0].lodSpheres.length, loadedNew.clodAssets[0].clusterCount * 4);
  // Raw DAG / .g4pack BVH leaf nodes must strictly enclose selfSphere, lodSphere, and parentSphere
  {
    const g4 = loadedNew.clodAssets[0];
    const bU = g4.bvhNodes;
    const bF = new Float32Array(bU.buffer, bU.byteOffset, bU.length);
    const dF = g4.clodDescriptorsF32;
    const ls = g4.lodSpheres;
    for (let ni = 0; ni < bU.length / 8; ni++) {
      const nb = ni * 8;
      const tag = bU[nb + 7];
      if ((tag & 0x80000000) === 0) continue;
      const start = bU[nb + 6], cnt = tag & 0x7fffffff;
      const nx = bF[nb], ny = bF[nb + 1], nz = bF[nb + 2], nr = bF[nb + 3];
      for (let c = start; c < start + cnt; c++) {
        const cb = c * MESHLET_DESC_WORDS, lb = c * 4;
        assert.ok(Math.hypot(dF[cb] - nx, dF[cb + 1] - ny, dF[cb + 2] - nz) + dF[cb + 3] <= nr + 1e-3,
          `g4pack BVH leaf ${ni} must enclose cluster ${c} selfSphere`);
        assert.ok(Math.hypot(ls[lb] - nx, ls[lb + 1] - ny, ls[lb + 2] - nz) + ls[lb + 3] <= nr + 1e-3,
          `g4pack BVH leaf ${ni} must enclose cluster ${c} lodSphere`);
        if (dF[cb + 13] < 5e8 && dF[cb + 7] > 0) {
          assert.ok(Math.hypot(dF[cb + 4] - nx, dF[cb + 5] - ny, dF[cb + 6] - nz) + dF[cb + 7] <= nr + 1e-3,
            `g4pack BVH leaf ${ni} must enclose cluster ${c} parentSphere`);
        }
      }
    }
  }

  const bakedLegacy = await bakeSceneSnapshot(sc, { meshlets: true, clodAssets: [legacyDag] });
  const loadedLegacy = await loadSceneSnapshot(bakedLegacy.bytes);
  assert.equal(loadedLegacy.clodAssets.length, 1);
  assert.equal(loadedLegacy.clodAssets[0].lodSpheres, null);

  // 3. Streamed DAG pages (v1): round-trip with lodSpheres + legacy pages without lodSpheres
  const asset = buildMeshletHierarchy(sphere, { forceJs: true });
  const builtNew = await buildDagPages(asset, { targetPageBytes: 16 * 1024 });
  assert.equal(builtNew.manifest.version, 1);
  assert.ok(builtNew.rootPageData.lodSpheres instanceof Float32Array);
  const decNew0 = await decodeDagPage(
    builtNew.pagesBlob.subarray(builtNew.manifest.pages[0].byteOffset, builtNew.manifest.pages[0].byteOffset + builtNew.manifest.pages[0].byteLength),
    builtNew.manifest.pages[0],
  );
  assert.deepEqual(Array.from(decNew0.lodSpheres), Array.from(builtNew.rootPageData.lodSpheres));

  const assetLegacy = { ...asset, lodSpheres: null };
  const builtOld = await buildDagPages(assetLegacy, { targetPageBytes: 16 * 1024 });
  assert.equal(builtOld.manifest.version, 1);
  assert.equal(builtOld.rootPageData.lodSpheres ?? null, null);
  const decOld0 = await decodeDagPage(
    builtOld.pagesBlob.subarray(builtOld.manifest.pages[0].byteOffset, builtOld.manifest.pages[0].byteOffset + builtOld.manifest.pages[0].byteLength),
    builtOld.manifest.pages[0],
  );
  assert.equal(decOld0.lodSpheres ?? null, null);
});

test('7.3a: live Rust Naga 31.0.1 validates all meshlet WGSL shaders', async () => {
  const bridgePath = [
    resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
    resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  ].find((p) => fs.existsSync(p));
  if (!bridgePath) return;
  const { validateWgsl } = await import(pathToFileURL(bridgePath).href);
  for (const [label, wgsl] of [
    ['MESHLET_BVH_CULL_WGSL', MESHLET_BVH_CULL_WGSL],
    ['MESHLET_CULL_WGSL', MESHLET_CULL_WGSL],
    ['MESHLET_RENDER_WGSL', MESHLET_RENDER_WGSL],
    ['MESHLET_SHADOW_WGSL', MESHLET_SHADOW_WGSL],
    ['MESHLET_PICK_WGSL', MESHLET_PICK_WGSL],
  ]) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error ?? JSON.stringify(res)}`);
  }
});
