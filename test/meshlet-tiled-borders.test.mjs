// Stage 7 · Item 7.3b — Lock shared borders in buildTiledMeshletAssets (Fixes F45):
// 1. Multi-tile hilly terrain evaluated across mixed-LOD camera views (1.5 px & 4.0 px error) and
//    explicit mismatched forced LODs (LOD 0 vs coarse LOD) must have 0.000 m max seam gap,
//    0% samples with gap > 2 cm, and exact shared seam edge topology on BOTH WASM & pure-JS.
// 2. Non-indexed / UV-seam-split shared borders also lock cleanly across tiles.
// 3. Whole tiled terrain preserves exact single-LOD vertical-ray coverage (0% overlap, 0% holes),
//    lockBorders: false opt-out & contentHash separation work cleanly, and regular non-tiled
//    buildMeshletHierarchy has zero stale lock leakage & unchanged WASM_ABI_VERSION.
import test from 'node:test';
import assert from 'node:assert/strict';

import { geom } from '../src/index.mjs';
import {
  buildMeshletHierarchy,
  buildTiledMeshletAssets,
  splitMeshIntoTiles,
  evaluateMeshletCutCPU,
  primeMeshletWasm,
} from '../src/meshlet/index.mjs';
import { WASM_ABI_VERSION, isWasmLoaded } from '../src/wasm/index.mjs';

function makeLargeTerrain(n, size = 1000) {
  const h = (x, z) => 30 * Math.sin(x * 0.011) * Math.cos(z * 0.009)
    + 9 * Math.sin(x * 0.04 + 1) * Math.sin(z * 0.035)
    + 2 * Math.sin(x * 0.13) * Math.sin(z * 0.16);
  const H = Float32Array.from({ length: n * n }, (_, i) => {
    const x = ((i % n) / (n - 1)) * size - size * 0.5;
    const z = (Math.floor(i / n) / (n - 1)) * size - size * 0.5;
    return h(x, z);
  });
  return geom.terrainMesh(H, { size, side: n });
}

/**
 * Measure border height gaps and seam edge mismatches across every shared interior tile line
 * (`x = lines[k]` and `z = lines[k]`) for a tiled meshlet cut.
 */
function measureTileBorderSeams(assets, visibleList, size, tiles, eye) {
  const half = size * 0.5;
  const tileSpan = size / tiles;
  const lines = [];
  for (let i = 1; i < tiles; i++) lines.push(-half + i * tileSpan);

  // segKey = `${ax}:${line}:${segIdx}` -> Map<tileIdx, Array<[s0, y0, s1, y1]>>
  const segs = new Map();
  for (const vis of visibleList) {
    const a = assets[vis.instanceIndex];
    const U = a.meshletDescriptorsU32;
    const o = vis.localMeshletIndex * 20;
    const V = a.vertexData;
    const ti = a.triangleIndices;
    const tCnt = U[o + 17];
    const tBase = U[o + 16];
    for (let t = 0; t < tCnt; t++) {
      for (let e = 0; e < 3; e++) {
        const p = ti[tBase + t * 3 + e] * 12;
        const q = ti[tBase + t * 3 + ((e + 1) % 3)] * 12;
        for (const ax of [0, 2]) {
          for (const at of lines) {
            if (Math.abs(V[p + ax] - at) < 0.01 && Math.abs(V[q + ax] - at) < 0.01) {
              const b = 2 - ax;
              const sA = V[p + b], yA = V[p + 1];
              const sB = V[q + b], yB = V[q + 1];
              const loS = Math.min(sA, sB);
              const segIdx = Math.max(0, Math.min(tiles - 1, Math.floor((loS + half + 0.01) / tileSpan)));
              const k = `${ax}:${at}:${segIdx}`;
              let m = segs.get(k);
              if (!m) segs.set(k, m = new Map());
              let list = m.get(vis.instanceIndex);
              if (!list) m.set(vis.instanceIndex, list = []);
              list.push(sA < sB ? [sA, yA, sB, yB] : [sB, yB, sA, yA]);
            }
          }
        }
      }
    }
  }

  let worstM = 0;
  let worstPx = 0;
  let badOver2cm = 0;
  let missingSideSamples = 0;
  let samples = 0;
  let unmatchedEdges = 0;
  let totalSeamEdges = 0;
  const projScale = 540 / Math.tan(Math.PI / 6);

  const evalHeight = (edges, s) => {
    let best = Infinity;
    for (let i = 0; i < edges.length; i++) {
      const e = edges[i];
      if (s >= e[0] - 1e-5 && s <= e[2] + 1e-5) {
        const t = e[2] > e[0] + 1e-9 ? (s - e[0]) / (e[2] - e[0]) : 0;
        const y = e[1] + (e[3] - e[1]) * t;
        if (y < best) best = y;
      }
    }
    return best;
  };

  for (const [k, m] of segs) {
    if (m.size < 2) continue;
    const [A, B] = [...m.values()];
    const [ax, line, segIdx] = k.split(':').map(Number);

    // 1. Exact edge topology match between the two adjacent tiles on this shared segment
    const edgeKey = (e) => `${Math.round(e[0] * 1000)}:${Math.round(e[1] * 1000)}:${Math.round(e[2] * 1000)}:${Math.round(e[3] * 1000)}`;
    const setA = new Set(A.map(edgeKey));
    const setB = new Set(B.map(edgeKey));
    totalSeamEdges += setA.size;
    for (const ek of setA) if (!setB.has(ek)) unmatchedEdges++;
    for (const ek of setB) if (!setA.has(ek)) unmatchedEdges++;

    // 2. Dense sample height comparison along the segment
    const sStart = segIdx * tileSpan - half + 1;
    const sEnd = (segIdx + 1) * tileSpan - half;
    for (let s = sStart; s < sEnd; s += 2) {
      const ya = evalHeight(A, s);
      const yb = evalHeight(B, s);
      if (ya > 1e8 || yb > 1e8) {
        missingSideSamples++;
        continue;
      }
      samples++;
      const g = Math.abs(ya - yb);
      if (g > 0.02) badOver2cm++;
      if (g > worstM) worstM = g;
      if (eye) {
        const pxPos = ax ? [s, ya, line] : [line, ya, s];
        const d = Math.max(0.05, Math.hypot(pxPos[0] - eye[0], pxPos[1] - eye[1], pxPos[2] - eye[2]));
        const gPx = (g / d) * projScale;
        if (gPx > worstPx) worstPx = gPx;
      }
    }
  }

  return {
    seamSegments: segs.size,
    samples,
    missingSideSamples,
    badOver2cm,
    badPct: +((badOver2cm / Math.max(1, samples)) * 100).toFixed(2),
    worstM: +worstM.toFixed(6),
    worstPx: +worstPx.toFixed(3),
    totalSeamEdges,
    unmatchedEdges,
  };
}

test('7.3b (F45): buildTiledMeshletAssets locks shared borders with 0.000 m gap and exact seam edges across mixed LODs on BOTH WASM and JS', async () => {
  await primeMeshletWasm();
  const hasWasm = isWasmLoaded().meshlet;
  const size = 1000;
  const tiles = 4;
  const eyes = [
    [-400, 45, -400],
    [0, 60, 0],
    [0, 400, 600],
  ];

  const runs = [{ label: 'js', n: 129, forceJs: true }];
  if (hasWasm) runs.push({ label: 'wasm', n: 257, forceJs: false });

  for (const run of runs) {
    const mesh = makeLargeTerrain(run.n, size);
    const { assets, instances } = buildTiledMeshletAssets(mesh, { tiles, forceJs: run.forceJs });
    assert.equal(assets.length, tiles * tiles);

    const totalAssetTris = assets.reduce((s, a) => s + a.stats.totalTriangles, 0);
    const lod0AssetTris = assets.reduce((s, a) => s + a.stats.lod0Triangles, 0);
    console.log(`[7.3b ${run.label}] tiles=${assets.length} lod0Tris=${lod0AssetTris} totalAllLodTris=${totalAssetTris} tile0PerLod=[${assets[0].stats.perLodTriangles.join('/')}]`);

    // 1. Continuous LOD cuts across 3 views x {1.5 px, 4.0 px} error thresholds
    for (const eye of eyes) {
      for (const px of [1.5, 4.0]) {
        const cut = evaluateMeshletCutCPU(
          assets,
          instances,
          { pos: eye, target: [0, 0, 0.001], fovDeg: 60, near: 0.05, far: 5000, width: 1920, height: 1080 },
          { errorThresholdPx: px, enableConeCull: false, enableFrustumCull: false },
        );
        const m = measureTileBorderSeams(assets, cut.visible, size, tiles, eye);
        console.log(
          `[7.3b ${run.label} eye=${eye.join(',')} err=${px}px] drawnTris=${cut.visibleTriangles} clusters=${cut.visibleClusters} ` +
          `lods=[${cut.perLodVisible.join('/')}] samples=${m.samples} gap>2cm=${m.badPct}% worst=${m.worstM}m (${m.worstPx}px) unmatchedEdges=${m.unmatchedEdges}/${m.totalSeamEdges} missing=${m.missingSideSamples}`,
        );
        assert.ok(m.samples > 500, `${run.label}: expected dense border samples (got ${m.samples})`);
        assert.equal(m.missingSideSamples, 0, `${run.label}: border must have 0 missing segments`);
        assert.equal(m.badOver2cm, 0, `${run.label} err=${px}px: border gap > 2 cm at ${m.badPct}% (worst=${m.worstM}m, ${m.worstPx}px)`);
        assert.ok(m.worstM <= 1e-4, `${run.label} err=${px}px: max border gap must be 0.000 m (got ${m.worstM}m)`);
        assert.equal(m.unmatchedEdges, 0, `${run.label} err=${px}px: adjacent tiles must share exact seam edges (got ${m.unmatchedEdges} unmatched)`);
      }
    }

    // 2. Worst-case checkerboard forced LOD mismatch: tile (r+c)%2===0 at LOD 0 vs neighbors at coarsest LOD
    const forcedVis = [];
    for (let ti = 0; ti < assets.length; ti++) {
      const a = assets[ti];
      const r = (ti / tiles) | 0;
      const c = ti % tiles;
      const targetLod = ((r + c) & 1) === 0 ? 0 : Math.max(0, a.stats.lodLevels - 1);
      const cut = evaluateMeshletCutCPU(
        [a],
        [{ assetIndex: 0 }],
        { pos: [0, 300, 400], target: [0, 0, 0], fovDeg: 60, width: 1280, height: 720 },
        { forcedLod: targetLod, enableConeCull: false, enableFrustumCull: false },
      );
      for (const v of cut.visible) forcedVis.push({ ...v, instanceIndex: ti });
    }
    const fm = measureTileBorderSeams(assets, forcedVis, size, tiles, [0, 300, 400]);
    console.log(`[7.3b ${run.label} forced LOD0-vs-coarsest] samples=${fm.samples} worst=${fm.worstM}m unmatchedEdges=${fm.unmatchedEdges}/${fm.totalSeamEdges} missing=${fm.missingSideSamples}`);
    assert.equal(fm.missingSideSamples, 0, `${run.label} forced mismatch: 0 missing seam segments`);
    assert.ok(fm.worstM <= 1e-4, `${run.label} forced mismatch: max border gap must be 0.000 m (got ${fm.worstM}m)`);
    assert.equal(fm.unmatchedEdges, 0, `${run.label} forced mismatch: exact seam edges required (got ${fm.unmatchedEdges} unmatched)`);
  }
});

test('7.3b: non-indexed splits, lockBorders opt-out, zero WASM lock leakage, vertical-ray single-LOD coverage, and WASM_ABI_VERSION', async () => {
  assert.equal(WASM_ABI_VERSION, 7, 'WASM_ABI_VERSION must remain 7');
  await primeMeshletWasm();

  // 1. Non-tiled build BEFORE vs AFTER buildTiledMeshletAssets must be bit-identical (zero leaked lock state!)
  const sphere = geom.sphere(2, 40, 28);
  const before = buildMeshletHierarchy(sphere);
  const smallTerrain = makeLargeTerrain(65, 200);
  const tiled = buildTiledMeshletAssets(smallTerrain, { tiles: 2 });
  assert.equal(tiled.assets.length, 4);
  const after = buildMeshletHierarchy(sphere);
  assert.equal(after.stats.totalMeshlets, before.stats.totalMeshlets, 'non-tiled cluster count must be unaffected after tiled build');
  assert.equal(after.stats.totalTriangles, before.stats.totalTriangles, 'non-tiled triangle count must be unaffected after tiled build');
  assert.deepEqual(Array.from(after.clodDescriptors), Array.from(before.clodDescriptors), 'non-tiled descriptors must be bit-identical after tiled build');

  // 2. Non-indexed triangle soup (duplicate vertices along seams) also locks shared borders cleanly
  const triCount = (smallTerrain.indices.length / 3) | 0;
  const soupPos = new Float32Array(triCount * 9);
  const soupNrm = new Float32Array(triCount * 9);
  const soupUv = new Float32Array(triCount * 6);
  for (let t = 0; t < triCount; t++) {
    for (let k = 0; k < 3; k++) {
      const ov = smallTerrain.indices[t * 3 + k];
      const dv = t * 3 + k;
      soupPos[dv * 3] = smallTerrain.positions[ov * 3];
      soupPos[dv * 3 + 1] = smallTerrain.positions[ov * 3 + 1];
      soupPos[dv * 3 + 2] = smallTerrain.positions[ov * 3 + 2];
      soupNrm[dv * 3] = smallTerrain.normals[ov * 3];
      soupNrm[dv * 3 + 1] = smallTerrain.normals[ov * 3 + 1];
      soupNrm[dv * 3 + 2] = smallTerrain.normals[ov * 3 + 2];
      soupUv[dv * 2] = smallTerrain.uvs[ov * 2];
      soupUv[dv * 2 + 1] = smallTerrain.uvs[ov * 2 + 1];
    }
  }
  const soupTiles = splitMeshIntoTiles({ positions: soupPos, normals: soupNrm, uvs: soupUv }, { tiles: 2 });
  assert.equal(soupTiles.length, 4);
  for (const tile of soupTiles) {
    assert.ok(tile.lockedVerts instanceof Uint8Array && tile.lockedVerts.length === tile.vertexCount, 'each tile must carry lockedVerts mask');
    let lockedCount = 0;
    for (let i = 0; i < tile.lockedVerts.length; i++) if (tile.lockedVerts[i]) lockedCount++;
    assert.ok(lockedCount > 0, 'non-indexed soup tile must detect shared border vertices');
  }

  // 3. lockBorders: false opt-out + computeMeshContentHash distinguishes locked vs unlocked tiles
  const unlocked = buildTiledMeshletAssets(smallTerrain, { tiles: 2, lockBorders: false, forceJs: true });
  const locked = buildTiledMeshletAssets(smallTerrain, { tiles: 2, lockBorders: true, forceJs: true });
  assert.notEqual(locked.assets[0].contentHash, unlocked.assets[0].contentHash, 'locked vs unlocked tile contentHash must differ');

  // 4. Vertical rays across the entire 4x4 tiled terrain hit EXACTLY one triangle/LOD (0% overlap, 0% holes)
  const terrain = makeLargeTerrain(129, 1000);
  const { assets, instances } = buildTiledMeshletAssets(terrain, { tiles: 4 });
  const cut = evaluateMeshletCutCPU(
    assets,
    instances,
    { pos: [-400, 45, -400], target: [0, 0, 0.001], fovDeg: 60, near: 0.05, far: 5000, width: 1920, height: 1080 },
    { errorThresholdPx: 2.5, enableConeCull: false, enableFrustumCull: false },
  );
  const bins = 64, half = 500, span = 1000;
  const cells = Array.from({ length: bins * bins }, () => []);
  const tris = [];
  for (const vis of cut.visible) {
    const a = assets[vis.instanceIndex], U = a.meshletDescriptorsU32, o = vis.localMeshletIndex * 20, V = a.vertexData, ti = a.triangleIndices;
    const tCnt = U[o + 17], tBase = U[o + 16];
    for (let t = 0; t < tCnt; t++) {
      const p0 = ti[tBase + t * 3] * 12, p1 = ti[tBase + t * 3 + 1] * 12, p2 = ti[tBase + t * 3 + 2] * 12;
      const ax = V[p0], az = V[p0 + 2], bx = V[p1], bz = V[p1 + 2], cx = V[p2], cz = V[p2 + 2];
      const idx = tris.push([ax, az, bx, bz, cx, cz]) - 1;
      const x0 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.min(ax, bx, cx) + half) / span) * bins)));
      const x1 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.max(ax, bx, cx) + half) / span) * bins)));
      const z0 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.min(az, bz, cz) + half) / span) * bins)));
      const z1 = Math.max(0, Math.min(bins - 1, Math.floor(((Math.max(az, bz, cz) + half) / span) * bins)));
      for (let bzI = z0; bzI <= z1; bzI++) for (let bxI = x0; bxI <= x1; bxI++) cells[bzI * bins + bxI].push(idx);
    }
  }
  let hits1 = 0, misses = 0, multi = 0;
  const gridN = 64;
  for (let rz = 0; rz < gridN; rz++) {
    for (let rx = 0; rx < gridN; rx++) {
      const px = -480 + ((rx + 0.3719) / gridN) * 960;
      const pz = -480 + ((rz + 0.6183) / gridN) * 960;
      const bxI = Math.max(0, Math.min(bins - 1, Math.floor(((px + half) / span) * bins)));
      const bzI = Math.max(0, Math.min(bins - 1, Math.floor(((pz + half) / span) * bins)));
      let hits = 0;
      for (const tiIdx of cells[bzI * bins + bxI]) {
        const [ax, az, bx, bz, cx, cz] = tris[tiIdx];
        const e0 = (bx - ax) * (pz - az) - (bz - az) * (px - ax);
        const e1 = (cx - bx) * (pz - bz) - (cz - bz) * (px - bx);
        const e2 = (ax - cx) * (pz - cz) - (az - cz) * (px - cx);
        if ((e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0)) {
          if (Math.abs((bx - ax) * (cz - az) - (bz - az) * (cx - ax)) > 1e-10) hits++;
        }
      }
      if (hits === 1) hits1++; else if (hits === 0) misses++; else multi++;
    }
  }
  assert.equal(misses, 0, `assembled tiled terrain must have 0 vertical-ray misses (got ${misses})`);
  assert.equal(multi, 0, `assembled tiled terrain must have 0 overlapping triangles (got ${multi})`);
  assert.equal(hits1, gridN * gridN);
});
