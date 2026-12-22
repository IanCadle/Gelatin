import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom, defineMaterial } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectClipWgsl } from '../src/gpu/pbr-include.mjs';
import * as terrainGpu from '../src/gpu/terrain-cdlod.mjs';
import {
  createCdlodTerrain,
  selectCdlodPatches,
  evaluateCdlodVertexCpu,
} from '../src/world/terrain-cdlod.mjs';

const NAGA_CANDIDATES = [
  path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  path.resolve(import.meta.dirname, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
];
const NAGA_LOADER_PATH = NAGA_CANDIDATES.find((p) => fs.existsSync(p)) ?? null;
let validateWgslSync = null;
if (NAGA_LOADER_PATH) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function makeSolidRgba(r, g, b, a = 255, w = 4, h = 4) {
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = a;
  }
  return { rgba, width: w, height: h };
}

function countStageBindings(pipeline, stageBit) {
  const bgls = pipeline?.d?.layout?.bindGroupLayouts ?? [];
  let sampled = 0, storage = 0, uniform = 0;
  for (const bgl of bgls) {
    for (const e of bgl?.entries ?? []) {
      if (!((e.visibility ?? 0) & stageBit)) continue;
      if (e.texture) sampled++;
      if (e.buffer) {
        const t = e.buffer.type ?? 'uniform';
        if (t === 'uniform') uniform++;
        else if (t === 'storage' || t === 'read-only-storage') storage++;
      }
    }
  }
  return { sampled, storage, uniform };
}

/**
 * Exact CPU mirror of WGSL `sampleHeightTile` reading uploaded `r32float` atlas texels.
 * Works identically for unbordered (`atlasRes === tileRes`) and 1-texel-bordered (`atlasRes === tileRes + 2`) tiles
 * so the pre-fix test reproduces the exact one-sided normal jump across tile seams!
 */
function sampleAtlasLayerCpu(layerF32, atlasRes, tileRes, u, v, tileWorldSpan, heightScale = 1) {
  const border = atlasRes === tileRes + 2 ? 1 : 0;
  const maxIdx = Math.max(tileRes - 1, 1);
  const atlasMax = atlasRes - 1;
  const load = (tx, tz) => {
    const cx = Math.max(0, Math.min(atlasMax, tx));
    const cz = Math.max(0, Math.min(atlasMax, tz));
    return layerF32[cz * atlasRes + cx];
  };
  const fcX = Math.max(0, Math.min(1, u)) * maxIdx;
  const fcZ = Math.max(0, Math.min(1, v)) * maxIdx;
  const i0x = Math.max(0, Math.min(maxIdx, Math.floor(fcX)));
  const i0z = Math.max(0, Math.min(maxIdx, Math.floor(fcZ)));
  const i1x = Math.min(i0x + 1, maxIdx);
  const i1z = Math.min(i0z + 1, maxIdx);
  const fx = Math.max(0, Math.min(1, fcX - i0x));
  const fz = Math.max(0, Math.min(1, fcZ - i0z));

  const h00 = load(i0x + border, i0z + border);
  const h10 = load(i1x + border, i0z + border);
  const h01 = load(i0x + border, i1z + border);
  const h11 = load(i1x + border, i1z + border);
  const h = ((h00 * (1 - fx) + h10 * fx) * (1 - fz) + (h01 * (1 - fx) + h11 * fx) * fz) * heightScale;

  const icX = Math.max(0, Math.min(maxIdx, Math.round(fcX))) + border;
  const icZ = Math.max(0, Math.min(maxIdx, Math.round(fcZ))) + border;
  const xL = Math.max(icX - 1, 0), xR = Math.min(icX + 1, atlasMax);
  const zD = Math.max(icZ - 1, 0), zU = Math.min(icZ + 1, atlasMax);
  const texStep = Math.max(tileWorldSpan / maxIdx, 1e-4);
  const dhdx = (load(xR, icZ) - load(xL, icZ)) * heightScale / (Math.max(xR - xL, 1) * texStep);
  const dhdz = (load(icX, zU) - load(icX, zD)) * heightScale / (Math.max(zU - zD, 1) * texStep);
  const invLen = 1 / Math.hypot(-dhdx, 1, -dhdz);
  return { h, dhdx, dhdz, normal: [-dhdx * invLen, invLen, -dhdz * invLen] };
}

/** Reconstruct per-layer Float32Array contents of the GPU heightAtlas from fake-gpu writeTexture calls. */
function collectAtlasLayers(device, atlasTex) {
  const [w, h, depth] = atlasTex.d.size;
  const layers = Array.from({ length: depth }, () => new Float32Array(w * h));
  const origWrite = device.queue.writeTexture.bind(device.queue);
  device.queue.writeTexture = (dest, data, layout, size) => {
    origWrite(dest, data, layout, size);
    if (dest?.texture !== atlasTex) return;
    const ox = dest.origin?.[0] ?? 0;
    const oy = dest.origin?.[1] ?? 0;
    const oz = dest.origin?.[2] ?? 0;
    const rw = size?.[0] ?? w;
    const rh = size?.[1] ?? h;
    const src = data instanceof Float32Array
      ? data
      : new Float32Array(data.buffer, data.byteOffset, Math.floor(data.byteLength / 4));
    const rowFloats = (layout?.bytesPerRow ?? rw * 4) / 4;
    const dst = layers[oz];
    for (let r = 0; r < rh; r++) {
      for (let c = 0; c < rw; c++) {
        dst[(oy + r) * w + (ox + c)] = src[r * rowFloats + c];
      }
    }
  };
  return { layers, width: w, height: h };
}

test('7.4a (F47): 1-texel height-tile border eliminates normal and height discontinuities across adjacent tile seams (initial, sculpted, and loadTile)', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(256, 144));

  // Strong curvature (non-zero h'') so one-sided backward vs forward differences disagree sharply across seams.
  const curvedHeight = (x, z) =>
    18 * Math.sin(x * 0.035) * Math.cos(z * 0.03)
    + 0.012 * x * x - 0.009 * z * z
    + 6 * Math.cos((x - z) * 0.04);

  const tileResolution = 17;
  const terrain = createCdlodTerrain(r, {
    id: 'border-test',
    worldSize: 1024,
    origin: [-512, -512],
    tileResolution,
    lodLevels: 4,
    heightSource: curvedHeight,
  });
  await terrain.whenReady();

  const atlasTex = terrain._gpuPass._heightAtlas;
  assert.ok(atlasTex, 'GPU heightAtlas texture must be allocated');
  assert.equal(
    atlasTex.d.size[0],
    tileResolution + 2,
    `heightAtlas width must include 1-texel border (${tileResolution + 2}), got ${atlasTex.d.size[0]}`,
  );
  assert.equal(
    atlasTex.d.size[1],
    tileResolution + 2,
    `heightAtlas height must include 1-texel border (${tileResolution + 2}), got ${atlasTex.d.size[1]}`,
  );

  const tracker = collectAtlasLayers(r.device, atlasTex);

  // Move camera near origin so all 4 LOD 0 tiles around (0, 0) are populated.
  const frame = terrain.update([0, 40, 0]);
  const lod0 = frame.visiblePatches.filter((p) => p.lod === 0);
  assert.ok(lod0.length >= 4, `expected at least 4 LOD 0 patches around origin, got ${lod0.length}`);

  // Find an adjacent X-seam pair (pL.tx + 1 === pR.tx, same tz) and Z-seam pair (pD.tz + 1 === pU.tz, same tx).
  const pL = lod0.find((a) => lod0.some((b) => b.tx === a.tx + 1 && b.tz === a.tz));
  assert.ok(pL, 'must find adjacent LOD 0 tiles along X seam');
  const pR = lod0.find((b) => b.tx === pL.tx + 1 && b.tz === pL.tz);

  const pD = lod0.find((a) => lod0.some((b) => b.tx === a.tx && b.tz === a.tz + 1));
  assert.ok(pD, 'must find adjacent LOD 0 tiles along Z seam');
  const pU = lod0.find((b) => b.tx === pD.tx && b.tz === pD.tz + 1);

  const checkSeam = (atlasTracker, patchA, patchB, axis, label) => {
    const layerA = atlasTracker.layers[patchA.tileLayer];
    const layerB = atlasTracker.layers[patchB.tileLayer];
    for (let k = 0; k < tileResolution; k++) {
      const t = k / (tileResolution - 1);
      const sA = axis === 'x'
        ? sampleAtlasLayerCpu(layerA, atlasTracker.width, tileResolution, 1.0, t, patchA.size)
        : sampleAtlasLayerCpu(layerA, atlasTracker.width, tileResolution, t, 1.0, patchA.size);
      const sB = axis === 'x'
        ? sampleAtlasLayerCpu(layerB, atlasTracker.width, tileResolution, 0.0, t, patchB.size)
        : sampleAtlasLayerCpu(layerB, atlasTracker.width, tileResolution, t, 0.0, patchB.size);
      assert.ok(
        Math.abs(sA.h - sB.h) < 1e-4,
        `${label} k=${k}: height mismatch across seam (${sA.h} vs ${sB.h})`,
      );
      const nDiff = Math.hypot(
        sA.normal[0] - sB.normal[0],
        sA.normal[1] - sB.normal[1],
        sA.normal[2] - sB.normal[2],
      );
      assert.ok(
        nDiff < 1e-4,
        `${label} k=${k}: normal discontinuity across tile seam (diff=${nDiff.toFixed(5)}, nA=[${sA.normal.map((n) => n.toFixed(4))}], nB=[${sB.normal.map((n) => n.toFixed(4))}])`,
      );
    }
  };

  checkSeam(tracker, pL, pR, 'x', 'initial X seam');
  checkSeam(tracker, pD, pU, 'z', 'initial Z seam');

  // Sculpt directly on the shared X seam and verify normals remain continuous on BOTH adjacent GPU tiles!
  const seamX = pL.originX64 + pL.size;
  const seamZ = pL.originZ64 + pL.size * 0.5;
  const touched = terrain.setBrushHeight(seamX, seamZ, 28, (cur, dist01) => cur + (1 - dist01) * (1 - dist01) * 14);
  assert.ok(touched >= 2, `brush centered on seam must update both adjacent tiles, touched=${touched}`);
  checkSeam(tracker, pL, pR, 'x', 'post-sculpt X seam');

  terrain.dispose();

  // Also test backward-compatible unbordered N*N `loadTile` heightSource with bidirectional neighbor stitching.
  const tileSize0 = 128;
  const streamTerrain = createCdlodTerrain(r, {
    id: 'stream-border-test',
    worldSize: 1024,
    origin: [-512, -512],
    tileResolution,
    lodLevels: 4,
    heightSource: {
      loadTile: async (tx, tz, lod) => {
        const sz = tileSize0 * Math.pow(2, lod);
        const ox = -512 + tx * sz;
        const oz = -512 + tz * sz;
        const step = sz / (tileResolution - 1);
        const arr = new Float32Array(tileResolution * tileResolution);
        for (let iz = 0; iz < tileResolution; iz++) {
          for (let ix = 0; ix < tileResolution; ix++) {
            arr[iz * tileResolution + ix] = curvedHeight(ox + ix * step, oz + iz * step);
          }
        }
        return arr;
      },
    },
  });
  await streamTerrain.whenReady();
  const sTracker = collectAtlasLayers(r.device, streamTerrain._gpuPass._heightAtlas);
  const hooks = streamTerrain.createStreamerHooks();
  const c0 = await hooks.generateChunk({ cx: 4, cz: 4, lod: 0 });
  const c1 = await hooks.generateChunk({ cx: 5, cz: 4, lod: 0 });
  assert.equal(c0.heights.length, tileResolution * tileResolution, 'generateChunk().heights stays logical N*N');
  hooks.onCommitChunk({ cx: 4, cz: 4, lod: 0, payload: { heights: c0.heights } });
  hooks.onCommitChunk({ cx: 5, cz: 4, lod: 0, payload: { heights: c1.heights } });
  const t0 = streamTerrain._tiles.get('0:4,4');
  const t1 = streamTerrain._tiles.get('0:5,4');
  assert.ok(t0 && t1, 'streamed adjacent tiles must commit');
  checkSeam(
    sTracker,
    { tileLayer: t0.layer, size: t0.size },
    { tileLayer: t1.layer, size: t1.size },
    'x',
    'unbordered loadTile stitched X seam',
  );

  streamTerrain.dispose();
  r.dispose();
});

test('7.4b (F47): patch skirts have outward CCW winding at all morphs and close LOD L <-> L+1 vertical cracks', () => {
  const tileRes = 17;
  const quads = tileRes - 1;
  const grid = terrainGpu.buildCdlodGridBuffers(tileRes);

  assert.equal(grid.hasSkirts, true, 'CDLOD grid buffers must include border skirts by default');
  assert.equal(grid.surfaceVertexCount, tileRes * tileRes);
  assert.equal(grid.skirtVertexCount, 4 * tileRes);
  assert.equal(grid.vertexCount, tileRes * tileRes + 4 * tileRes);
  assert.equal(grid.surfaceIndexCount, quads * quads * 6);
  assert.equal(grid.skirtIndexCount, 4 * quads * 6);
  assert.equal(grid.indexCount, grid.surfaceIndexCount + grid.skirtIndexCount);

  // Verify every skirt triangle on all 4 borders has outward-facing CCW winding at every morph in [0..1].
  const borderExpected = [
    { name: 'north (-Z)', start: grid.surfaceIndexCount + 0 * quads * 6, normal: [0, 0, -1] },
    { name: 'south (+Z)', start: grid.surfaceIndexCount + 1 * quads * 6, normal: [0, 0, 1] },
    { name: 'west (-X)', start: grid.surfaceIndexCount + 2 * quads * 6, normal: [-1, 0, 0] },
    { name: 'east (+X)', start: grid.surfaceIndexCount + 3 * quads * 6, normal: [1, 0, 0] },
  ];
  const skirtDrop = 4.0;
  for (const morph of [0, 0.25, 0.5, 0.75, 1.0]) {
    const pos3 = (vi) => {
      const rx = grid.vertices[vi * 2], rz = grid.vertices[vi * 2 + 1];
      const isSkirt = rx < -0.5 || rx > quads + 0.5 || rz < -0.5 || rz > quads + 0.5;
      const gx = Math.max(0, Math.min(quads, rx));
      const gz = Math.max(0, Math.min(quads, rz));
      const sx = Math.floor(gx * 0.5) * 2, sz = Math.floor(gz * 0.5) * 2;
      const mx = gx + (sx - gx) * morph;
      const mz = gz + (sz - gz) * morph;
      return [mx, isSkirt ? -skirtDrop : 0, mz];
    };
    for (const b of borderExpected) {
      let positiveTris = 0;
      for (let i = b.start; i < b.start + quads * 6; i += 3) {
        const p0 = pos3(grid.indices[i]);
        const p1 = pos3(grid.indices[i + 1]);
        const p2 = pos3(grid.indices[i + 2]);
        const e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        const e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        const cx = e1[1] * e2[2] - e1[2] * e2[1];
        const cy = e1[2] * e2[0] - e1[0] * e2[2];
        const cz = e1[0] * e2[1] - e1[1] * e2[0];
        const dot = cx * b.normal[0] + cy * b.normal[1] + cz * b.normal[2];
        assert.ok(dot >= -1e-6, `${b.name} skirt triangle inverted at morph=${morph} (dot=${dot})`);
        if (dot > 1e-4) positiveTris++;
      }
      const expectedNonDeg = morph < 1.0 ? quads * 2 : quads;
      assert.equal(positiveTris, expectedNonDeg, `${b.name} expected ${expectedNonDeg} outward skirt tris at morph=${morph}, got ${positiveTris}`);
    }
  }

  // Real LOD 0 <-> LOD 1 seam with default tileRes=65 & morphStartRatio=0.68 on steep curved terrain:
  // along the far end of the shared edge, LOD 1 enters its morph zone while LOD 0's even vertex stays fixed,
  // opening a real vertical crack that the higher patch's downward skirt MUST completely span!
  const seamTileRes = 65;
  const seamQuads = seamTileRes - 1;
  const steepFn = (x, z) => 28 * Math.sin(x * 0.04) * Math.cos(z * 0.04) + 14 * Math.sin((x + z) * 0.05);
  const camPos64 = [12, 0, 18];
  const sel = selectCdlodPatches({
    camPos64,
    worldSize: 1024,
    originX: -512,
    originZ: -512,
    lodLevels: 5,
    morphStartRatio: 0.68,
    lodDistanceFactor: 2.0,
  });
  const lod0 = sel.patches.filter((p) => p.lod === 0);
  const lod1 = sel.patches.filter((p) => p.lod === 1);
  let pairsChecked = 0;
  let maxGapObserved = 0;
  for (const p0 of lod0) {
    const seamX = p0.originX64 + p0.size;
    const p1 = lod1.find((q) =>
      Math.abs(q.originX64 - seamX) < 1e-6
      && p0.originZ64 >= q.originZ64 - 1e-6
      && p0.originZ64 + p0.size <= q.originZ64 + q.size + 1e-6,
    );
    if (!p1) continue;
    pairsChecked++;
    for (let gz0 = 0; gz0 < seamTileRes; gz0 += 2) {
      const zWorld = p0.originZ64 + (gz0 / seamQuads) * p0.size;
      const gz1 = Math.round(((zWorld - p1.originZ64) / p1.size) * seamQuads);
      const top0 = evaluateCdlodVertexCpu(seamQuads, gz0, p0, camPos64, steepFn, seamTileRes);
      const skirt0 = evaluateCdlodVertexCpu(seamQuads + 1, gz0, p0, camPos64, steepFn, seamTileRes);
      const top1 = evaluateCdlodVertexCpu(0, gz1, p1, camPos64, steepFn, seamTileRes);
      const skirt1 = evaluateCdlodVertexCpu(-1, gz1, p1, camPos64, steepFn, seamTileRes);
      assert.equal(skirt0.isSkirt, true);
      assert.equal(skirt1.isSkirt, true);
      assert.equal(skirt0.x, top0.x);
      assert.equal(skirt0.z, top0.z);
      assert.equal(skirt1.x, top1.x);
      assert.equal(skirt1.z, top1.z);

      const gap = Math.abs(top0.y - top1.y);
      if (gap > maxGapObserved) maxGapObserved = gap;
      // Whichever patch is higher at this seam point MUST have its skirt extend strictly below the lower patch!
      const higherSkirtY = top0.y >= top1.y ? skirt0.y : skirt1.y;
      const lowerTopY = Math.min(top0.y, top1.y);
      assert.ok(
        higherSkirtY <= lowerTopY - 0.1,
        `vertical crack of ${gap.toFixed(3)} m at z=${zWorld} not covered by skirt (higherSkirtY=${higherSkirtY.toFixed(3)}, lowerTopY=${lowerTopY.toFixed(3)})`,
      );
    }
  }
  assert.ok(pairsChecked > 0, 'must check at least one LOD 0 <-> LOD 1 seam pair');
  assert.ok(maxGapObserved > 0.05, `expected real LOD-morph height discrepancy along seam to verify skirt coverage, got maxGap=${maxGapObserved}`);
});

test('7.4c (F47): biome, ordinary PBR, defineMaterial(), and shadow passes draw skirts within <= 16/8/12 slots and pass Naga 31.0.1', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(256, 144));

  const fieldMat = defineMaterial('border-field', ({ pos, uv, uniform, mix, smoothstep, vec3, sampleTexture }) => {
    const s = sampleTexture(uv.mul(0.05), { texture: 'splat' });
    return {
      color: mix(vec3(0.25, 0.35, 0.18).mul(s.xyz), vec3(0.86, 0.88, 0.92), smoothstep(4.0, 16.0, pos.y)),
      roughness: uniform('rough', 0.72),
      metallic: 0.0,
    };
  }, { textures: { splat: { dimension: '2d' } } });

  const scene = createScene({ preset: 'outdoor' });
  scene.addLight({
    type: 'spot',
    pos: [20, 18, 20],
    dir: [0, -1, 0],
    intensity: 80,
    range: 60,
    cookie: makeSolidRgba(255, 220, 180, 255, 8, 8),
  });
  scene.add('box', geom.bevelBox(1, 1, 1, 0.05, 1), { color: '#cc6644' }, { pos: [0, 4, 0] });
  await r.setScene(scene);

  const tileResolution = 17;
  const expectedIndexCount = (tileResolution - 1) * (tileResolution - 1) * 6 + 4 * (tileResolution - 1) * 6;
  const terrain = createCdlodTerrain(r, {
    id: 'modes-border-test',
    worldSize: 1024,
    tileResolution,
    lodLevels: 4,
    heightSource: (x, z) => 6 * Math.sin(x * 0.03) * Math.cos(z * 0.03),
  });
  await terrain.whenReady();
  await r.whenReady();

  const cam = { pos: [0, 18, 24], target: [0, 0, 0], up: [0, 1, 0] };
  terrain.update(cam.pos);

  const modes = [
    ['biome', { lowColor: [0.22, 0.32, 0.16] }],
    ['pbr', { color: '#556644', roughness: 0.7, baseColorTexture: makeSolidRgba(120, 140, 90, 255) }],
    ['field', fieldMat],
  ];
  for (const [label, mat] of modes) {
    terrain.setMaterial(mat);
    await terrain.whenReady();
    await r.whenReady();
    // Two renders so any trimmed/injected @group(3) pipeline activates cleanly
    r.render(cam, 0, { force: true });
    await r.whenReady();
    log.calls.length = 0;
    log.errors.length = 0;
    r.render(cam, 0.016, { force: true });
    assert.equal(log.errors.length, 0, `${label} mode GPU errors: ${log.errors.join('; ')}`);

    const draw = log.calls.find((c) => c.kind === 'drawIndexed' && c.pipeline?.d?.vertex?.entryPoint === 'vs_terrain');
    assert.ok(draw, `${label} mode must draw terrain`);
    assert.equal(draw.args[0], expectedIndexCount, `${label} mode must draw surface + skirt indices (${expectedIndexCount}), got ${draw.args[0]}`);

    const fsSlots = countStageBindings(draw.pipeline, GPUShaderStage.FRAGMENT);
    assert.ok(fsSlots.sampled <= 16, `${label} FS textures ${fsSlots.sampled} > 16`);
    assert.ok(fsSlots.storage <= 8, `${label} FS storage ${fsSlots.storage} > 8`);
    assert.ok(fsSlots.uniform <= 12, `${label} FS uniforms ${fsSlots.uniform} > 12`);
  }

  const shadowDraw = log.calls.find((c) => c.kind === 'drawIndexed' && c.pipeline?.d?.vertex?.entryPoint === 'vs_terrain_shadow');
  assert.ok(shadowDraw, 'terrain shadow pass must draw');
  assert.equal(shadowDraw.args[0], expectedIndexCount, `shadow pass must draw surface + skirt indices (${expectedIndexCount}), got ${shadowDraw.args[0]}`);

  terrain.dispose();
  r.dispose();

  if (typeof validateWgslSync === 'function') {
    const fieldDisp = defineMaterial('border-disp', ({ pos, time, sin, vec3 }) => ({
      positionOffset: vec3(0, sin(pos.x.mul(0.2).add(time)).mul(0.05), 0),
      color: vec3(0.3, 0.4, 0.2),
      roughness: 0.75,
    }));
    const wField = terrainGpu.buildCdlodTerrainFieldWgsl(fieldMat.fieldGraph);
    const wDisp = terrainGpu.buildCdlodTerrainFieldWgsl(fieldDisp.fieldGraph);
    const shaders = [
      ['CDLOD_TERRAIN_WGSL', terrainGpu.CDLOD_TERRAIN_WGSL],
      ['CDLOD_TERRAIN_SHADOW_WGSL', terrainGpu.CDLOD_TERRAIN_SHADOW_WGSL],
      ['CDLOD_TERRAIN_PBR_WGSL', terrainGpu.CDLOD_TERRAIN_PBR_WGSL],
      ['CDLOD_TERRAIN_PBR_WGSL + LIGHT_EXT + CLIP', injectClipWgsl(injectLightExtWgsl(terrainGpu.CDLOD_TERRAIN_PBR_WGSL))],
      ['CDLOD_TERRAIN_FIELD', wField],
      ['CDLOD_TERRAIN_FIELD + LIGHT_EXT + CLIP', injectClipWgsl(injectLightExtWgsl(wField))],
      ['CDLOD_TERRAIN_FIELD (vertex-displaced)', wDisp],
    ];
    for (const [name, wgsl] of shaders) {
      const res = validateWgslSync(wgsl);
      assert.equal(res.ok, true, `${name} failed Naga 31.0.1 validation:\n${res.error ?? JSON.stringify(res)}`);
    }
  }
});

test('7.4d (F47): docs and comments accurately describe bordered tiles and skirts without claiming zero T-junctions', () => {
  const root = path.resolve(import.meta.dirname, '..');
  for (const rel of ['llms.txt', 'src/world/terrain-cdlod.mjs', 'src/gpu/terrain-cdlod.mjs']) {
    const txt = fs.readFileSync(path.join(root, rel), 'utf8');
    assert.equal(/zero T-junctions/i.test(txt), false, `${rel} must not claim "zero T-junctions"`);
  }
  const llms = fs.readFileSync(path.join(root, 'llms.txt'), 'utf8');
  assert.match(llms, /skirt/i, 'llms.txt must document CDLOD terrain skirts');
  assert.match(llms, /1-texel height-tile border|1-texel border|bordered height/i, 'llms.txt must document 1-texel height-tile borders');
});
