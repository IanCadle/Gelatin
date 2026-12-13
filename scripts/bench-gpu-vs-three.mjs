#!/usr/bin/env node
// Gelatin 4 vs Three.js r187 — Real Hardware RTX 3060 WebGPU Head-to-Head Benchmark
// Runs uncapped GPU-synchronized (`device.queue.onSubmittedWorkDone()`) benchmarks in live headless Chrome:
//   1. Wire Size (esbuild browser ESM minify + Brotli q11)
//   2. Cold Meshlet + Multi-LOD Preprocess Build Time on identical 125,440-tri sculpture mesh
//   3. Benchmark 1 — Multi-Scale Nanite Stress Ladder:
//      - Tier 1:   2.0M tris (   16 instances, 4x4 gallery — Close / Mid / Far + side-by-side Beauty & Cluster PNGs)
//      - Tier 2:  25.1M tris (  200 instances, 20x10 sculptural field)
//      - Tier 3: 100.4M tris (  800 instances, 40x20 sculptural expanse)
//      - Tier 4: 501.8M tris (4,000 instances, 64x64 megalith city)
//      Three.js r187 WebGPURenderer + MeshletDrawingPipeline + static BundleGroup
//      vs Gelatin 4 WebGpuCinemaRenderer + @gelatin/engine/meshlet
//   4. Benchmark 2 — Matched Scene (129x129 Terrain + 400 Rocks + 25,000 Grass Blades, 1280x720):
//      - Gelatin 4 WebGPU (400 naive scene.add rocks -> GPU auto-instanced + 25K compact scatter grass)
//      - Three.js r187 WebGPURenderer (tuned: InstancedMesh rocks + InstancedMesh grass)
//      - Three.js r187 WebGPURenderer (untuned: 400 separate Mesh rocks + InstancedMesh grass)
//      Tested BOTH With Post Effects ON and No Post Effects.
//   5. Benchmark 3 (shadowed, textured meshlets) and Benchmark 4 (Hi-Z occlusion)
//
// Every timed frame is forced and counted (scripts/frames.mjs): a frame that is not drawn stops the run.
//   --only build,ladder,scene2,shadows,city   run some parts (default: all; with --cpu: scene2)
//   --frames N                                timed frames per test (default 120)
//   --cpu                                     software rendering with a small scene: shows that the script works, its times mean nothing

import fs from 'node:fs';
import path from 'node:path';
import { brotliCompressSync, constants as zlibConstants } from 'node:zlib';
import { build } from 'esbuild';
import { ROOT, flag, openChrome, option, serve } from './chrome.mjs';

const CPU = flag('--cpu');
const FRAMES = Number(option('--frames', CPU ? 3 : 120));
const PARTS = new Set(option('--only', CPU ? 'scene2' : 'build,ladder,scene2,shadows,city').split(','));
const DIST_DIR = path.join(ROOT, 'dist');
const SHOTS_DIR = path.join(DIST_DIR, 'shots');

const kb = (bytes) => Number((bytes / 1024).toFixed(2));

function brotliSize(buf) {
  return brotliCompressSync(buf, {
    params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 },
  }).length;
}

// ============================================================================
// 1. Measure Wire Sizes (Brotli q11) & Build In-Memory Three.js r187 Bundle
// ============================================================================
async function buildWireSizesAndBrowserBundle() {
  const wireTargets = [
    {
      key: 'gelatin4_webgpu_meshlet',
      label: 'Gelatin 4 WebGPU + @gelatin/engine/meshlet',
      stdin: `export * from './src/gpu/index.mjs'; export * from './src/meshlet/index.mjs';`,
    },
    {
      key: 'gelatin4_viewer_meshlet',
      label: 'Gelatin 4 Viewer + @gelatin/engine/meshlet',
      stdin: `export * from './src/viewer/index.mjs'; export * from './src/meshlet/index.mjs';`,
    },
    {
      key: 'three_r187_webgpu_meshlet',
      label: 'Three.js r187 WebGPU + MeshletDrawingPipeline (+ meshopt WASM)',
      stdin: `
        export {
          WebGPURenderer, Scene, PerspectiveCamera, BufferGeometry, BufferAttribute,
          Float32BufferAttribute, Mesh, BundleGroup, MeshStandardMaterial,
          DirectionalLight, HemisphereLight, Color, Vector3, AgXToneMapping,
        } from 'three/webgpu';
        export { MeshletDrawingPipeline } from 'three/addons/pipelines/MeshletDrawingPipeline.js';
        export { createMeshlets, ready as clusterProcessingReady } from 'three/addons/utils/MeshletGeometryUtils.js';
      `,
    },
    {
      key: 'three_r187_webgpu_post',
      label: 'Three.js r187 WebGPU + RenderPipeline (GTAO + Bloom)',
      stdin: `
        export {
          WebGPURenderer, RenderPipeline, Scene, PerspectiveCamera, BufferGeometry, BufferAttribute,
          Mesh, InstancedMesh, MeshStandardMaterial, DirectionalLight, HemisphereLight,
          Color, Vector3, Quaternion, Euler, Matrix4, AgXToneMapping, PCFShadowMap, DoubleSide,
        } from 'three/webgpu';
        export { pass, vec4 } from 'three/tsl';
        export { bloom } from 'three/addons/tsl/display/BloomNode.js';
        export { ao } from 'three/addons/tsl/display/GTAONode.js';
      `,
    },
  ];

  const wireSizes = {};
  for (const t of wireTargets) {
    const out = await build({
      stdin: { contents: t.stdin, resolveDir: ROOT, loader: 'js' },
      bundle: true,
      minify: true,
      write: false,
      format: 'esm',
      platform: 'browser',
      target: 'es2022',
      external: ['node:*'],
    });
    const raw = out.outputFiles[0].contents;
    const br = brotliSize(raw);
    wireSizes[t.key] = {
      label: t.label,
      rawBytes: raw.length,
      rawKB: kb(raw.length),
      brotliBytes: br,
      brotliKB: kb(br),
    };
  }
  wireSizes.ratios = {
    threeMeshletVsGelatinWebgpuMeshlet: Number(
      (wireSizes.three_r187_webgpu_meshlet.brotliBytes / wireSizes.gelatin4_webgpu_meshlet.brotliBytes).toFixed(2),
    ),
    threeMeshletVsGelatinViewerMeshlet: Number(
      (wireSizes.three_r187_webgpu_meshlet.brotliBytes / wireSizes.gelatin4_viewer_meshlet.brotliBytes).toFixed(2),
    ),
  };

  // In-memory browser bundle for the headless Chrome WebGPU benchmark harness (zero files written to repo!)
  const browserBundleResult = await build({
    stdin: {
      contents: `
        export * as THREE from 'three/webgpu';
        export * as TSL from 'three/tsl';
        export { MeshletDrawingPipeline } from 'three/addons/pipelines/MeshletDrawingPipeline.js';
        export { createMeshlets, ready as clusterProcessingReady } from 'three/addons/utils/MeshletGeometryUtils.js';
        export { bloom } from 'three/addons/tsl/display/BloomNode.js';
        export { ao } from 'three/addons/tsl/display/GTAONode.js';
      `,
      resolveDir: ROOT,
      loader: 'js',
    },
    bundle: true,
    minify: false,
    write: false,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
  });
  const threeBundleJs = Buffer.from(browserBundleResult.outputFiles[0].contents);
  return { wireSizes, threeBundleJs };
}

// ============================================================================
// 2. Headless Chrome WebGPU Benchmark Page
// ============================================================================
const BENCH_HTML = `<!doctype html>
<html><head><meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; width: 1280px; height: 720px; overflow: hidden; background: #070a10; }
  #stage { width: 1280px; height: 720px; position: relative; }
  canvas { width: 1280px; height: 720px; display: block; }
</style>
</head>
<body>
<div id="stage"></div>
<script type="module">
import * as THREE_MOD from '/__three_r187.mjs';
import { frameCounter } from '/scripts/frames.mjs';
import {
  createScene, geom, ENVIRONMENT_PRESETS,
  createPRNG, packCompactScatterFlat, erodeHeightfieldWasm,
  loadTerrainWasm, computeNormals, computeSurfaceDerivatives,
} from '/src/index.mjs';
import { WebGpuCinemaRenderer } from '/src/gpu/index.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '/src/meshlet/index.mjs';
import { createHighPolyMeshletDemoMesh } from '/test/helpers/dense-mesh.mjs';

const { THREE, TSL, MeshletDrawingPipeline, createMeshlets, clusterProcessingReady, bloom, ao } = THREE_MOD;
const stage = document.getElementById('stage');
const counter = frameCounter();
const query = new URLSearchParams(location.search);

function makeCanvas() {
  stage.innerHTML = '';
  const c = document.createElement('canvas');
  c.width = 1280;
  c.height = 720;
  stage.appendChild(c);
  return c;
}

const raf = () => new Promise((r) => requestAnimationFrame(r));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const round2 = (n) => Number(Number(n).toFixed(2));

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

// Shared exact procedural sculpture mesh (125,440 triangles, watertight indexed PBR mesh)
const SCULPTURE_MESH = createHighPolyMeshletDemoMesh({
  segmentsU: 256,
  segmentsV: 245,
  radius: 1.15,
  tube: 0.42,
  detailAmp: 0.09,
});

function toThreeGeometry(mesh) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(mesh.positions), 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(mesh.normals), 3));
  if (mesh.uvs) geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(mesh.uvs), 2));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(mesh.indices), 1));
  geo.computeBoundingSphere();
  geo.computeBoundingBox();
  return geo;
}

function makeGridPositions(count, cols, spacing = 4.2) {
  const rows = Math.ceil(count / cols);
  const halfX = ((cols - 1) * spacing) * 0.5;
  const halfZ = ((rows - 1) * spacing) * 0.5;
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = col * spacing - halfX;
    const z = row * spacing - halfZ;
    // Slight deterministic yaw variation so gallery looks natural while preserving determinant > 0
    const yaw = ((col * 7 + row * 13) % 12) * (Math.PI / 6);
    out[i] = { pos: [x, 0, z], rot: [0, yaw, 0], scale: [1, 1, 1] };
  }
  return out;
}

// ============================================================================
// Tier Definitions (Multi-Scale Nanite Stress Ladder)
// ============================================================================
const TIERS = {
  '2M': {
    label: '2M tris (16 instances, 4x4 gallery)',
    count: 16,
    cols: 4,
    spacing: 4.2,
    views: {
      close: { eye: [0.0, 2.2, 9.6], target: [0.0, 0.0, 2.1], fov: 48, near: 0.1, far: 1500 },
      mid:   { eye: [0.0, 12.5, 19.5], target: [0.0, 0.0, 0.0], fov: 48, near: 0.1, far: 1500 },
      far:   { eye: [0.0, 28.0, 56.0], target: [0.0, 0.0, 0.0], fov: 48, near: 0.1, far: 1500 },
    },
  },
  '25M': {
    label: '25M tris (200 instances, 20x10 field)',
    count: 200,
    cols: 20,
    spacing: 4.2,
    views: {
      overview: { eye: [0.0, 14.0, 34.0], target: [0.0, 0.0, -6.0], fov: 48, near: 0.1, far: 1500 },
    },
  },
  '100M': {
    label: '100M tris (800 instances, 40x20 expanse)',
    count: 800,
    cols: 40,
    spacing: 4.2,
    views: {
      overview: { eye: [0.0, 20.0, 62.0], target: [0.0, 0.0, -14.0], fov: 48, near: 0.1, far: 1500 },
    },
  },
  '500M': {
    label: '500M tris (4,000 instances, 64x64 megalith city)',
    count: 4000,
    cols: 64,
    spacing: 4.2,
    views: {
      overview: { eye: [0.0, 28.0, 152.0], target: [0.0, 0.0, -18.0], fov: 48, near: 0.1, far: 2500 },
    },
  },
  '1B': {
    label: '1.0B tris (8,000 instances, 100x80 expanse)',
    count: 8000,
    cols: 100,
    spacing: 4.2,
    views: {
      overview: { eye: [0.0, 36.0, 200.0], target: [0.0, 0.0, -25.0], fov: 48, near: 0.2, far: 3000 },
    },
  },
  '10B': {
    label: '10.0B tris (80,000 instances, 320x250 megastructure)',
    count: 80000,
    cols: 320,
    spacing: 4.2,
    views: {
      overview: { eye: [0.0, 68.0, 560.0], target: [0.0, 0.0, -40.0], fov: 48, near: 0.5, far: 4500 },
    },
  },
};

// Keep active state so the Node driver can snap screenshots cleanly between views!
let activeCleanup = null;
/** Cleaning up after a failed test. What fails here only follows from the failure that is reported. */
async function cleanUp(...steps) { for (const step of steps) await Promise.resolve().then(step).catch(() => null); }
function clearActive() {
  if (activeCleanup) {
    activeCleanup();
    activeCleanup = null;
  }
  stage.innerHTML = '';
}

let cachedGelatinAsset = null;

// ============================================================================
// Benchmark 2 Shared Scene Data Builder (129x129 Terrain + 400 Rocks + 25K Grass)
// ============================================================================
let cachedScene2Data = null;
async function getScene2Data() {
  if (cachedScene2Data) return cachedScene2Data;
  await Promise.allSettled([loadTerrainWasm()]);
  const SIDE = 129;
  const WORLD = 112.0;
  const HALF = WORLD * 0.5;
  const rawHf = new Float32Array(SIDE * SIDE);
  for (let iz = 0; iz < SIDE; iz++) {
    const z = (iz / (SIDE - 1) - 0.5) * WORLD;
    for (let ix = 0; ix < SIDE; ix++) {
      const x = (ix / (SIDE - 1) - 0.5) * WORLD;
      const r2 = (x * x + z * z) / (38 * 38);
      const hill = Math.exp(-r2) * 9.5 - 1.5;
      const ridge = Math.sin(x * 0.11) * Math.cos(z * 0.10) * 2.4 + Math.sin((x - z) * 0.21) * 0.85;
      rawHf[iz * SIDE + ix] = hill + ridge;
    }
  }
  const eroded = erodeHeightfieldWasm(rawHf, SIDE, { cellSize: WORLD / (SIDE - 1), steps: 20, worldSize: WORLD });
  const height = eroded.height;
  const terrainMesh = geom.terrainMesh(height, eroded.moisture, eroded.curvature, { size: WORLD, side: SIDE });

  const sampleH = (x, z) => {
    const maxI = SIDE - 1;
    const u = Math.max(0, Math.min(1, x / WORLD + 0.5)) * maxI;
    const v = Math.max(0, Math.min(1, z / WORLD + 0.5)) * maxI;
    const x0 = Math.min(SIDE - 2, Math.floor(u));
    const z0 = Math.min(SIDE - 2, Math.floor(v));
    const fx = u - x0, fz = v - z0;
    const r0 = z0 * SIDE + x0, r1 = r0 + SIDE;
    const h0 = height[r0] + (height[r0 + 1] - height[r0]) * fx;
    const h1 = height[r1] + (height[r1 + 1] - height[r1]) * fx;
    return h0 + (h1 - h0) * fz;
  };

  // Craggy basalt rock mesh: sphere(0.65, 16, 11) => exactly 320 triangles!
  const rockRaw = geom.sphere(0.65, 16, 11);
  const rPos = new Float32Array(rockRaw.positions);
  for (let v = 0; v < rockRaw.vertexCount; v++) {
    const x = rPos[v * 3], y = rPos[v * 3 + 1], z = rPos[v * 3 + 2];
    const n = 1.0 + 0.18 * Math.sin(x * 5.2 + z * 3.7) * Math.cos(y * 4.8) + 0.08 * Math.cos(x * 11.3 - y * 9.1 + z * 7.4);
    rPos[v * 3] = x * n * 1.15;
    rPos[v * 3 + 1] = y * n * 0.78;
    rPos[v * 3 + 2] = z * n * 1.08;
  }
  const rNorms = computeNormals(rPos, rockRaw.indices);
  const rAttrs = computeSurfaceDerivatives(rPos, rNorms, rockRaw.indices);
  const rockMesh = {
    ...rockRaw,
    positions: rPos,
    normals: rNorms,
    attributes: rAttrs,
    attrs: rAttrs,
  };

  // Single curved 3-triangle grass blade (25,000 * 3 = 75,000 tris — right inside 50K-125K range!)
  const grassMesh = (() => {
    const rng = createPRNG(7), a = rng.range(0, 6.283), dx = Math.cos(a), dz = Math.sin(a), h = 0.65;
    const P = [], N = [], UV = [], A = [], I = [0, 1, 3, 0, 3, 2, 2, 3, 4];
    for (let i = 0; i < 2; i++) { const t = i * 0.5, w = h * 0.045 * (1 - t * 0.6); for (const s of [-1, 1]) { P.push(dx * h * 0.35 * t * t - dz * w * s, h * t, dz * h * 0.35 * t * t + dx * w * s); N.push(-dx * 0.6, 0.8, -dz * 0.6); UV.push((s + 1) / 2, t); A.push(0.3, 0.3 + 0.7 * t, t ** 1.6, 0.2); } }
    P.push(dx * h * 0.35, h, dz * h * 0.35); N.push(-dx * 0.6, 0.8, -dz * 0.6); UV.push(0.5, 1); A.push(0.5, 1, 1, 0.1);
    return geom.raw({ positions: P, normals: N, uvs: UV, attributes: A, indices: I, computeDerivatives: false });
  })();

  const rng = createPRNG(4242);
  const ROCK_COUNT = Number(query.get('rocks') ?? 400);
  const rocks = new Array(ROCK_COUNT);
  for (let i = 0; i < ROCK_COUNT; i++) {
    const x = rng.range(-40, 40);
    const z = rng.range(-42, 26);
    const s = rng.range(0.55, 1.85);
    const y = sampleH(x, z) + s * 0.18;
    rocks[i] = {
      pos: [x, y, z],
      rot: [rng.range(-0.25, 0.25), rng.range(0, Math.PI * 2), rng.range(-0.25, 0.25)],
      scale: [s * rng.range(0.85, 1.25), s * rng.range(0.75, 1.15), s * rng.range(0.85, 1.25)],
    };
  }

  const GRASS_COUNT = Number(query.get('grass') ?? 25000);
  const gPos = new Float32Array(GRASS_COUNT * 3);
  const gScale = new Float32Array(GRASS_COUNT);
  const gYaw = new Float32Array(GRASS_COUNT);
  const gSeed = new Uint16Array(GRASS_COUNT);
  for (let i = 0; i < GRASS_COUNT; i++) {
    const x = rng.range(-44, 44);
    const z = rng.range(-44, 30);
    const y = sampleH(x, z) - 0.03;
    gPos[i * 3] = x; gPos[i * 3 + 1] = y; gPos[i * 3 + 2] = z;
    gScale[i] = rng.range(0.7, 1.45);
    gYaw[i] = rng.range(0, Math.PI * 2);
    gSeed[i] = i & 0xffff;
  }
  const grassCompact = packCompactScatterFlat({
    count: GRASS_COUNT, positions: gPos, scales: gScale, rotY: gYaw, seeds: gSeed, bends: 0.85,
  });

  cachedScene2Data = {
    terrainMesh,
    rockMesh,
    grassMesh,
    rocks,
    grassCount: GRASS_COUNT,
    gPos, gScale, gYaw,
    grassCompact,
    camera: { eye: [0, 14.5, 36.0], target: [0, 2.0, -6.0], fov: 48, near: 0.1, far: 1500 },
    stats: {
      terrainTris: terrainMesh.indexCount / 3,
      rockTrisPerMesh: rockMesh.indexCount / 3,
      rockTotalTris: ROCK_COUNT * (rockMesh.indexCount / 3),
      grassTrisPerBlade: grassMesh.indexCount / 3,
      grassTotalTris: GRASS_COUNT * (grassMesh.indexCount / 3),
      totalTris: (terrainMesh.indexCount / 3) + ROCK_COUNT * (rockMesh.indexCount / 3) + GRASS_COUNT * (grassMesh.indexCount / 3),
    },
  };
  return cachedScene2Data;
}

window.__bench = {
  async getGpuInfo() {
    const isWin = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
    const adapter = await navigator.gpu.requestAdapter(isWin ? undefined : { powerPreference: 'high-performance' });
    const info = adapter?.info ?? {};
    const limits = adapter?.limits ?? {};
    return {
      vendor: info.vendor || 'unknown',
      architecture: info.architecture || 'unknown',
      device: info.device || 'unknown',
      description: info.description || 'unknown',
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxBufferSize: limits.maxBufferSize,
      maxComputeWorkgroupsPerDimension: limits.maxComputeWorkgroupsPerDimension,
      sculptureTrianglesPerInstance: SCULPTURE_MESH.indexCount / 3,
      sculptureVerticesPerInstance: SCULPTURE_MESH.vertexCount,
    };
  },

  async benchPreprocessBuild() {
    await clusterProcessingReady;
    const threeGeo = toThreeGeometry(SCULPTURE_MESH);

    // Cold builds (first invocation on the exact 125,440-triangle mesh)
    const gColdT0 = performance.now();
    const gAsset0 = buildMeshletHierarchy(SCULPTURE_MESH);
    const gColdMs = performance.now() - gColdT0;
    cachedGelatinAsset = gAsset0;

    const tColdT0 = performance.now();
    const tAsset0 = createMeshlets(threeGeo);
    const tColdMs = performance.now() - tColdT0;

    // 3 warm runs for median stability
    const gRuns = [], tRuns = [];
    for (let i = 0; i < 3; i++) {
      const a0 = performance.now();
      buildMeshletHierarchy(SCULPTURE_MESH);
      gRuns.push(performance.now() - a0);

      const b0 = performance.now();
      createMeshlets(threeGeo);
      tRuns.push(performance.now() - b0);
    }
    threeGeo.dispose();

    const gMed = median(gRuns);
    const tMed = median(tRuns);
    return {
      sourceTriangles: SCULPTURE_MESH.indexCount / 3,
      sourceVertices: SCULPTURE_MESH.vertexCount,
      gelatin4: {
        coldMs: round2(gColdMs),
        medianMs: round2(gMed),
        lodLevels: gAsset0.stats.lodLevels,
        lod0Meshlets: gAsset0.stats.lod0Meshlets,
        totalMeshlets: gAsset0.stats.totalMeshlets,
        perLodMeshlets: gAsset0.stats.perLodMeshlets,
        perLodTriangles: gAsset0.stats.perLodTriangles,
      },
      threejs: {
        coldMs: round2(tColdMs),
        medianMs: round2(tMed),
        lodLevels: tAsset0.lodCount,
        lod0Meshlets: tAsset0.maxChunks,
        totalMeshlets: tAsset0.chunkCount,
      },
      coldSpeedup: round2(tColdMs / Math.max(0.01, gColdMs)),
      medianSpeedup: round2(tMed / Math.max(0.01, gMed)),
    };
  },

  // --------------------------------------------------------------------------
  // Benchmark 1A — Gelatin 4 @gelatin/engine/meshlet (any tier, matched or cinema)
  // --------------------------------------------------------------------------
  async runGelatinMeshletTier(tierKey, opts = {}) {
    clearActive();
    const tier = TIERS[tierKey];
    const cinema = Boolean(opts.cinema);
    const withShadows = Boolean(opts.shadows);
    const withTextures = Boolean(opts.textured);
    const occlusionCulling = Boolean(opts.occlusionCulling);
    const frames = opts.frames ?? 120;
    const captureView = opts.captureView ?? null;

    if (!cachedGelatinAsset) {
      cachedGelatinAsset = buildMeshletHierarchy(SCULPTURE_MESH);
    }
    const instances = makeGridPositions(tier.count, tier.cols, tier.spacing).map((t, i) => ({
      assetIndex: 0,
      pos: t.pos,
      rot: t.rot,
      scale: t.scale,
      materialId: i % 4,
      ...(withTextures ? { materialIndex: i % 4 } : {}),
      pickId: i + 1,
    }));

    const canvas = makeCanvas();
    const renderer = new WebGpuCinemaRenderer({
      msaa: 4,
      ssao: cinema,
      ssgi: cinema,
      shadows: withShadows,
      shadowSize: 1536,
    });
    await renderer.init(canvas, { width: 1280, height: 720 });
    const sc = createScene({
      ...ENVIRONMENT_PRESETS.studio,
      sunElevation: 42,
      sunAzimuth: 38,
      sunIntensity: 3.0,
      ambientIntensity: 0.72,
      bloomStrength: cinema ? 0.22 : 0.0,
      shadowStrength: withShadows ? 1.0 : 0.0,
      exposure: 1.08,
    });
    if (withTextures) {
      sc.addMaterial({ texture: 'brass', color: [0.85, 0.68, 0.36], metallic: 0.88, roughness: 0.24, triplanar: true, uvScale: 1.8 });
      sc.addMaterial({ texture: 'titanium', color: [0.76, 0.80, 0.86], metallic: 0.90, roughness: 0.22, triplanar: true, uvScale: 1.8 });
      sc.addMaterial({ texture: 'basalt', color: [0.68, 0.56, 0.48], metallic: 0.12, roughness: 0.55, triplanar: true, uvScale: 1.8 });
      sc.addMaterial({ texture: 'slate', color: [0.36, 0.54, 0.72], metallic: 0.35, roughness: 0.32, triplanar: true, uvScale: 1.8 });
      if (withShadows) {
        const floorM = sc.addMaterial({ texture: 'plaster', color: [0.55, 0.56, 0.60], roughness: 0.82, triplanar: true, uvScale: 0.25 });
        sc.add('shadow_floor', geom.bevelBox(180, 0.4, 180, 0.05, 1), floorM, { pos: [0, -1.6, 0], castShadow: false });
      }
      await renderer.setScene(sc);
    } else {
      renderer.setEnvironment(sc.environment);
    }

    const device = renderer.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    let meshletRt = null;
    try {
      const meshletMats = [
        { color: [0.82, 0.64, 0.34], metallic: 0.88, roughness: 0.24, edgeWear: 0.35, cavityDarken: 0.62 },
        { color: [0.74, 0.78, 0.84], metallic: 0.90, roughness: 0.22, edgeWear: 0.32, cavityDarken: 0.58 },
        { color: [0.76, 0.44, 0.32], metallic: 0.84, roughness: 0.28, edgeWear: 0.35, cavityDarken: 0.62 },
        { color: [0.32, 0.58, 0.76], metallic: 0.75, roughness: 0.26, edgeWear: 0.32, cavityDarken: 0.58 },
      ];
      meshletRt = attachMeshletRuntime(renderer, {
        assets: [cachedGelatinAsset],
        instances,
        materials: withTextures ? undefined : meshletMats,
        useSceneMaterials: withTextures,
        castShadow: withShadows,
        occlusionCulling,
        errorThresholdPx: 1.5,
        vizMode: 'beauty',
      });

      const viewsResult = {};
      for (const [vName, cam] of Object.entries(tier.views)) {
        const draw = (f) => renderer.render(cam, f / 60, { force: true });
        await counter.time(device.queue, 6, draw); // warm up
        const probe = await counter.time(device.queue, 4, (f) => draw(f + 6)); // fewer frames when one is very slow
        const timed = await counter.time(device.queue, probe.wallMsPerFrame > 80 ? Math.min(frames, 30) : frames, (f) => draw(f + 10));
        const stats = await meshletRt.readStats();
        viewsResult[vName] = { ...timed, stats };
      }

      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;

      // Leave renderer mounted on captureView if caller wants screenshots!
      if (captureView && tier.views[captureView]) {
        const capCam = tier.views[captureView];
        meshletRt.setVizMode('beauty');
        counter.draw(() => renderer.render(capCam, 0.2, { force: true }));
        await device.queue.onSubmittedWorkDone();
        await raf();
        window.__setGelatinViz = async (mode) => {
          meshletRt.setVizMode(mode);
          counter.draw(() => renderer.render(capCam, 0.2, { force: true }));
          await device.queue.onSubmittedWorkDone();
          await raf();
        };
        activeCleanup = () => {
          window.__setGelatinViz = null;
          meshletRt?.dispose();
          renderer.dispose();
        };
      } else {
        meshletRt?.dispose();
        renderer.dispose();
      }

      return {
        ok: !gpuError,
        gpuError,
        tier: tierKey,
        mode: cinema ? 'cinema_4xMSAA_GTAO_SSGI_Bloom' : 'matched_4xMSAA_directPBR',
        instances: tier.count,
        sourceTriangles: tier.count * (SCULPTURE_MESH.indexCount / 3),
        totalClustersDispatched: tier.count * cachedGelatinAsset.stats.totalMeshlets,
        visibleBufferMB: round2((Math.min(Math.max(tier.count * cachedGelatinAsset.stats.totalMeshlets, 256), 262144) * 8) / 1048576),
        views: viewsResult,
      };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope());
      await cleanUp(() => meshletRt?.dispose(), () => renderer.dispose());
      return {
        ok: false,
        error: e?.message || String(e),
        tier: tierKey,
        instances: tier.count,
        sourceTriangles: tier.count * (SCULPTURE_MESH.indexCount / 3),
        visibleBufferMB: round2((tier.count * cachedGelatinAsset.stats.totalMeshlets * 8) / 1048576),
      };
    }
  },

  // --------------------------------------------------------------------------
  // Benchmark 1B — Three.js r187 WebGPURenderer + MeshletDrawingPipeline + BundleGroup
  // --------------------------------------------------------------------------
  async runThreeMeshletTier(tierKey, opts = {}) {
    clearActive();
    await clusterProcessingReady;
    const tier = TIERS[tierKey];
    const occlusionCulling = opts.occlusionCulling !== false;
    const withShadows = Boolean(opts.shadows);
    const withTextures = Boolean(opts.textured);
    const frames = opts.frames ?? 120;
    const captureView = opts.captureView ?? null;

    const canvas = makeCanvas();
    const renderer = new THREE.WebGPURenderer({
      canvas,
      antialias: true,
    });
    renderer.setPixelRatio(1);
    renderer.setSize(1280, 720, false);
    renderer.shadowMap.enabled = withShadows;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.info.autoReset = false;
    await renderer.init();

    const stepThreeFrame = () => {
      renderer.info.reset();
      renderer._nodes.nodeFrame.update();
      renderer.info.frame = renderer._nodes.nodeFrame.frameId;
      renderer.render(scene, camera);
    };

    const device = renderer.backend.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    const pipeline = new MeshletDrawingPipeline({
      lodThreshold: 1.5,
      occlusionCulling,
      coarseScreenRadius: 0.015,
      minScreenRadius: 0.002,
      debug: false,
    });
    renderer.drawingPipeline = pipeline;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f18);

    const sun = new THREE.DirectionalLight(0xfff5e8, 3.0);
    sun.position.set(18, 26, 22);
    if (withShadows) {
      sun.castShadow = true;
      sun.shadow.mapSize.set(1536, 1536);
      sun.shadow.camera.near = 1;
      sun.shadow.camera.far = 160;
      sun.shadow.camera.left = -65; sun.shadow.camera.right = 65;
      sun.shadow.camera.top = 65; sun.shadow.camera.bottom = -65;
    }
    scene.add(sun);
    const hemi = new THREE.HemisphereLight(0xbcd4f5, 0x202632, 0.95);
    scene.add(hemi);

    const geo = toThreeGeometry(SCULPTURE_MESH);
    let texMap = null;
    if (withTextures) {
      const sz = 256, px = new Uint8Array(sz * sz * 4);
      for (let y = 0; y < sz; y++) for (let x = 0; x < sz; x++) {
        const o = (y * sz + x) * 4, v = 165 + (((x ^ y) & 31) * 2);
        px[o] = v; px[o + 1] = Math.round(v * 0.85); px[o + 2] = Math.round(v * 0.52); px[o + 3] = 255;
      }
      texMap = new THREE.DataTexture(px, sz, sz, THREE.RGBAFormat);
      texMap.wrapS = texMap.wrapT = THREE.RepeatWrapping;
      texMap.colorSpace = THREE.SRGBColorSpace;
      texMap.needsUpdate = true;
    }
    // Single shared MeshStandardMaterial so Three.js MeshletDrawingPipeline merges all instances into 1 optimal batch!
    const mat = new THREE.MeshStandardMaterial({
      color: 0xd4aa5c,
      metalness: 0.86,
      roughness: 0.25,
      ...(texMap ? { map: texMap } : {}),
    });
    if (withShadows) {
      const fl = new THREE.Mesh(new THREE.BoxGeometry(180, 0.4, 180), new THREE.MeshStandardMaterial({ color: 0x8e9199, roughness: 0.82 }));
      fl.position.set(0, -1.6, 0); fl.receiveShadow = true;
      scene.add(fl);
    }

    const bundleGroup = new THREE.BundleGroup();
    const transforms = makeGridPositions(tier.count, tier.cols, tier.spacing);
    let instMesh = null;
    if (tier.count >= 8000) {
      // Use InstancedMesh inside static BundleGroup for >=8K objects (1B / 10B) to give Three.js r187 maximum speed & minimal JS overhead
      instMesh = new THREE.InstancedMesh(geo, mat, tier.count);
      instMesh.castShadow = withShadows; instMesh.receiveShadow = withShadows;
      const dm = new THREE.Matrix4(), dp = new THREE.Vector3(), dq = new THREE.Quaternion(), de = new THREE.Euler(), ds = new THREE.Vector3(1, 1, 1);
      for (let i = 0; i < tier.count; i++) {
        const t = transforms[i];
        dp.set(t.pos[0], t.pos[1], t.pos[2]);
        de.set(t.rot[0], t.rot[1], t.rot[2]);
        dq.setFromEuler(de);
        dm.compose(dp, dq, ds);
        instMesh.setMatrixAt(i, dm);
      }
      instMesh.instanceMatrix.needsUpdate = true;
      instMesh.frustumCulled = false;
      bundleGroup.add(instMesh);
    } else {
      for (let i = 0; i < tier.count; i++) {
        const t = transforms[i];
        const m = new THREE.Mesh(geo, mat);
        m.castShadow = withShadows; m.receiveShadow = withShadows;
        m.position.set(t.pos[0], t.pos[1], t.pos[2]);
        m.rotation.set(t.rot[0], t.rot[1], t.rot[2]);
        m.updateMatrix();
        m.matrixAutoUpdate = false;
        bundleGroup.add(m);
      }
    }
    scene.add(bundleGroup);

    const firstCamCfg = Object.values(tier.views)[0];
    const camera = new THREE.PerspectiveCamera(firstCamCfg.fov, 1280 / 720, firstCamCfg.near, firstCamCfg.far);
    camera.position.set(...firstCamCfg.eye);
    camera.lookAt(...firstCamCfg.target);
    camera.updateMatrixWorld();

    try {
      await renderer.compileAsync(scene, camera);

      const viewsResult = {};
      for (const [vName, c] of Object.entries(tier.views)) {
        camera.fov = c.fov;
        camera.near = c.near;
        camera.far = c.far;
        camera.updateProjectionMatrix();
        camera.position.set(...c.eye);
        camera.lookAt(...c.target);
        camera.updateMatrixWorld();

        // BundleGroup records, HZB occlusion fills and the queue settles during the first frames
        await counter.time(device.queue, 12, stepThreeFrame);
        const probe = await counter.time(device.queue, 4, stepThreeFrame);
        const timed = await counter.time(device.queue, probe.wallMsPerFrame > 80 ? Math.min(frames, 30) : frames, stepThreeFrame);
        const lastDrawCalls = renderer.info.render.drawCalls ?? 0;
        // Let async counter readback settle
        await sleep(25);
        viewsResult[vName] = {
          ...timed,
          pipelineInfo: { clusters: pipeline.info.clusters, triangles: pipeline.info.triangles },
          drawCalls: lastDrawCalls,
        };
      }

      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;

      if (captureView && tier.views[captureView]) {
        const c = tier.views[captureView];
        camera.position.set(...c.eye);
        camera.lookAt(...c.target);
        camera.updateMatrixWorld();
        pipeline.debug = false;
        for (let w = 0; w < 6; w++) stepThreeFrame();
        await device.queue.onSubmittedWorkDone();
        await raf();
        window.__setThreeDebug = async (dbg) => {
          pipeline.debug = Boolean(dbg);
          for (let w = 0; w < 6; w++) stepThreeFrame();
          await device.queue.onSubmittedWorkDone();
          await raf();
        };
        activeCleanup = () => {
          window.__setThreeDebug = null;
          instMesh?.dispose();
          geo.dispose();
          mat.dispose();
          renderer.dispose();
        };
      } else {
        instMesh?.dispose();
        geo.dispose();
        mat.dispose();
        renderer.dispose();
      }

      return {
        ok: !gpuError,
        gpuError,
        tier: tierKey,
        occlusionCulling,
        instances: tier.count,
        sourceTriangles: tier.count * (SCULPTURE_MESH.indexCount / 3),
        views: viewsResult,
      };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope());
      await cleanUp(() => { instMesh?.dispose(); geo.dispose(); mat.dispose(); renderer.dispose(); });
      return {
        ok: false,
        error: e?.message || String(e),
        tier: tierKey,
        occlusionCulling,
        instances: tier.count,
        sourceTriangles: tier.count * (SCULPTURE_MESH.indexCount / 3),
      };
    }
  },

  // --------------------------------------------------------------------------
  // Benchmark 2A — Gelatin 4 Matched Scene (Terrain + 400 Naive Rocks + 25K Grass)
  // --------------------------------------------------------------------------
  async runScene2Gelatin(postEffectsOn, frames = 120, opts = {}) {
    clearActive();
    const d = await getScene2Data();
    const scene = createScene({
      ...ENVIRONMENT_PRESETS.coastal,
      bloomStrength: postEffectsOn ? 0.22 : 0.0,
      shadowStrength: postEffectsOn ? 1.0 : 0.0,
      cloudCoverage: postEffectsOn ? 0.4 : 0.0,
      exposure: 1.08,
    });

    const terrainMat = scene.addMaterial({ id: 'terrain_basalt', texture: 'basalt', roughness: 0.82, metallic: 0.02, uvScale: 10 });
    scene.add('terrain', d.terrainMesh, terrainMat, { pos: [0, 0, 0], castShadow: postEffectsOn });

    // 400 separate rock objects passed naively to scene.add() -> Gelatin automatically GPU auto-instances them!
    const rockMat = scene.addMaterial({ id: 'rock_slate', texture: 'slate', roughness: 0.76, metallic: 0.04, color: [0.34, 0.36, 0.38] });
    for (let i = 0; i < d.rocks.length; i++) {
      const r = d.rocks[i];
      scene.add('rock_' + i, d.rockMesh, rockMat, { pos: r.pos, rot: r.rot, scale: r.scale, castShadow: postEffectsOn });
    }

    // 25,000 grass blades via 32B compact scatter buffer + GPU frustum cull
    const grassMat = scene.addMaterial({
      id: 'grass_foliage', color: [0.22, 0.44, 0.14], roughness: 0.65, metallic: 0.0, sss: 0.35, wind: 0.45, doubleSided: true,
    });
    scene.addScatter('grass_25k', d.grassMesh, grassMat, d.grassCompact, d.grassCount, {
      castShadow: postEffectsOn,
      maxDistance: 160,
    });

    const canvas = makeCanvas();
    const renderer = new WebGpuCinemaRenderer({
      msaa: postEffectsOn ? 4 : 1,
      ssao: postEffectsOn,
      ssgi: postEffectsOn,
      shadows: postEffectsOn,
      shadowSize: 1536,
    });
    await renderer.init(canvas, { width: 1280, height: 720 });
    await renderer.setScene(scene);

    const device = renderer.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    const draw = (f) => renderer.render(d.camera, f / 60, { force: true });
    await counter.time(device.queue, 8, draw); // warm up
    const timed = await counter.time(device.queue, frames, (f) => draw(f + 8));
    const { drawCalls } = renderer.getTelemetry();

    const oomErr = await device.popErrorScope();
    const valErr = await device.popErrorScope();
    const gpuError = oomErr?.message || valErr?.message || null;
    if (opts.keepForCapture) {
      await raf();
      activeCleanup = () => renderer.dispose();
    } else {
      renderer.dispose();
    }

    return {
      ok: !gpuError,
      gpuError,
      config: 'gelatin4_auto_instanced',
      postEffectsOn,
      activeEffects: postEffectsOn
        ? '4x MSAA + half-res GTAO+SSGI + 2-cascade CSM (2x1536) + Dual-Kawase Bloom + AgX'
        : '1x MSAA + no shadows + no GTAO/SSGI + no Bloom (AgX composite only)',
      ...timed,
      drawCalls,
      sceneStats: d.stats,
    };
  },

  // --------------------------------------------------------------------------
  // Benchmark 2B — Three.js r187 Matched Scene (Tuned InstancedMesh vs Untuned 400 Mesh)
  // --------------------------------------------------------------------------
  async runScene2Three(tuned, postEffectsOn, frames = 120, opts = {}) {
    clearActive();
    const d = await getScene2Data();

    const canvas = makeCanvas();
    const renderer = new THREE.WebGPURenderer({
      canvas,
      antialias: postEffectsOn,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(1);
    renderer.setSize(1280, 720, false);
    renderer.shadowMap.enabled = postEffectsOn;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.info.autoReset = false;
    await renderer.init();

    const device = renderer.backend.device;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x6e98c4);

    const sun = new THREE.DirectionalLight(0xffe6bd, 3.6);
    sun.position.set(38, 32, 30);
    if (postEffectsOn) {
      sun.castShadow = true;
      sun.shadow.mapSize.set(2048, 2048);
      sun.shadow.camera.near = 2;
      sun.shadow.camera.far = 160;
      const ext = 52;
      sun.shadow.camera.left = -ext;
      sun.shadow.camera.right = ext;
      sun.shadow.camera.top = ext;
      sun.shadow.camera.bottom = -ext;
      sun.shadow.bias = -0.0005;
    }
    scene.add(sun);
    scene.add(new THREE.HemisphereLight(0x94beeb, 0x243038, 0.95));

    const terrainGeo = toThreeGeometry(d.terrainMesh);
    const terrainMat = new THREE.MeshStandardMaterial({ color: 0x3b4248, roughness: 0.82, metalness: 0.02 });
    const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
    terrainMesh.receiveShadow = postEffectsOn;
    terrainMesh.castShadow = postEffectsOn;
    scene.add(terrainMesh);

    const rockGeo = toThreeGeometry(d.rockMesh);
    const rockMat = new THREE.MeshStandardMaterial({ color: 0x575c61, roughness: 0.76, metalness: 0.04 });
    const dummyM = new THREE.Matrix4();
    const dummyP = new THREE.Vector3();
    const dummyQ = new THREE.Quaternion();
    const dummyE = new THREE.Euler();
    const dummyS = new THREE.Vector3();

    let rockInst = null;
    if (tuned) {
      rockInst = new THREE.InstancedMesh(rockGeo, rockMat, d.rocks.length);
      for (let i = 0; i < d.rocks.length; i++) {
        const r = d.rocks[i];
        dummyP.set(...r.pos);
        dummyE.set(...r.rot);
        dummyQ.setFromEuler(dummyE);
        dummyS.set(...r.scale);
        dummyM.compose(dummyP, dummyQ, dummyS);
        rockInst.setMatrixAt(i, dummyM);
      }
      rockInst.instanceMatrix.needsUpdate = true;
      rockInst.castShadow = postEffectsOn;
      rockInst.receiveShadow = postEffectsOn;
      scene.add(rockInst);
    } else {
      for (let i = 0; i < d.rocks.length; i++) {
        const r = d.rocks[i];
        const m = new THREE.Mesh(rockGeo, rockMat);
        m.position.set(...r.pos);
        m.rotation.set(...r.rot);
        m.scale.set(...r.scale);
        m.castShadow = postEffectsOn;
        m.receiveShadow = postEffectsOn;
        scene.add(m);
      }
    }

    const grassGeo = toThreeGeometry(d.grassMesh);
    const grassMat = new THREE.MeshStandardMaterial({
      color: 0x387024, roughness: 0.65, metalness: 0.0, side: THREE.DoubleSide,
    });
    const grassInst = new THREE.InstancedMesh(grassGeo, grassMat, d.grassCount);
    for (let i = 0; i < d.grassCount; i++) {
      dummyP.set(d.gPos[i * 3], d.gPos[i * 3 + 1], d.gPos[i * 3 + 2]);
      dummyE.set(0, d.gYaw[i], 0);
      dummyQ.setFromEuler(dummyE);
      dummyS.setScalar(d.gScale[i]);
      dummyM.compose(dummyP, dummyQ, dummyS);
      grassInst.setMatrixAt(i, dummyM);
    }
    grassInst.instanceMatrix.needsUpdate = true;
    grassInst.castShadow = postEffectsOn;
    grassInst.receiveShadow = postEffectsOn;
    scene.add(grassInst);

    const camera = new THREE.PerspectiveCamera(d.camera.fov, 1280 / 720, d.camera.near, d.camera.far);
    camera.position.set(...d.camera.eye);
    camera.lookAt(...d.camera.target);
    camera.updateMatrixWorld();

    let renderPipeline = null;
    if (postEffectsOn) {
      renderPipeline = new THREE.RenderPipeline(renderer);
      const scenePass = TSL.pass(scene, camera);
      const scenePassColor = scenePass.getTextureNode('output');
      const scenePassDepth = scenePass.getTextureNode('depth');
      const aoPass = ao(scenePassDepth, null, camera);
      aoPass.resolutionScale = 0.5;
      aoPass.samples.value = 8;
      const aoTex = aoPass.getTextureNode();
      const bloomPass = bloom(scenePassColor, 0.22, 0.55, 1.15);
      renderPipeline.outputNode = TSL.vec4(scenePassColor.rgb.mul(aoTex.r), 1.0).add(bloomPass);
    }

    try {
      const doFrame = () => {
        // Advance Three.js nodeFrame.frameId every frame so PassNode, ShadowNode, GTAONode & BloomNode
        // actually re-execute on every timed iteration instead of caching frame 0!
        renderer.info.reset();
        renderer._nodes.nodeFrame.update();
        renderer.info.frame = renderer._nodes.nodeFrame.frameId;
        if (renderPipeline) renderPipeline.render();
        else renderer.render(scene, camera);
      };
      await counter.time(device.queue, 8, doFrame); // warm up
      const timed = await counter.time(device.queue, frames, doFrame);
      const drawCalls = renderer.info.render.drawCalls ?? 0;

      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      const gpuError = oomErr?.message || valErr?.message || null;

      const cleanup = () => {
        renderPipeline?.dispose();
        terrainGeo.dispose(); terrainMat.dispose();
        rockGeo.dispose(); rockMat.dispose();
        grassGeo.dispose(); grassMat.dispose();
        rockInst?.dispose(); grassInst.dispose();
        renderer.dispose();
      };
      if (opts.keepForCapture) {
        await raf();
        activeCleanup = cleanup;
      } else {
        cleanup();
      }

      return {
        ok: !gpuError,
        gpuError,
        config: tuned ? 'three_r187_tuned_instanced' : 'three_r187_untuned_400mesh',
        postEffectsOn,
        activeEffects: postEffectsOn
          ? '4x MSAA + 2048 PCF shadow map + RenderPipeline (half-res 8-sample GTAO + 5-mip Bloom) + AgX'
          : '1x MSAA + no shadows + direct renderer.render (no PostProcessing)',
        ...timed,
        drawCalls,
      };
    } catch (e) {
      await cleanUp(() => device.popErrorScope(), () => device.popErrorScope());
      await cleanUp(() => {
        renderPipeline?.dispose();
        terrainGeo.dispose(); terrainMat.dispose();
        rockGeo.dispose(); rockMat.dispose();
        grassGeo.dispose(); grassMat.dispose();
        rockInst?.dispose(); grassInst.dispose();
        renderer.dispose();
      });
      return {
        ok: false,
        error: e?.message || String(e),
        config: tuned ? 'three_r187_tuned_instanced' : 'three_r187_untuned_400mesh',
        postEffectsOn,
      };
    }
  },

  // Benchmark 4: Occluded City (200 meshlets = 25M tris behind a foreground occluder wall)
  async runOccludedCityGelatin(occlusionCulling, frames = 120) {
    clearActive();
    if (!cachedGelatinAsset) cachedGelatinAsset = buildMeshletHierarchy(SCULPTURE_MESH);
    const sc = createScene({ ...ENVIRONMENT_PRESETS.studio, bloomStrength: 0.0, shadowStrength: 0.0 });
    const mWall = sc.addMaterial({ color: [0.22, 0.25, 0.30], roughness: 0.7 });
    sc.add('occluder_wall', geom.bevelBox(36, 18, 0.8, 0.04, 1), mWall, { pos: [0, 2, 4], castShadow: false });
    const insts = [];
    for (let r = 0; r < 10; r++) for (let c = 0; c < 20; c++) {
      insts.push({ assetIndex: 0, pos: [(c - 9.5) * 1.6, (r % 3) * 1.6, -2.5 - r * 3.0], scale: [0.85, 0.85, 0.85], materialId: (r + c) % 4 });
    }
    const canvas = makeCanvas();
    const renderer = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: false });
    await renderer.init(canvas, { width: 1280, height: 720 });
    await renderer.setScene(sc);
    const rt = attachMeshletRuntime(renderer, { assets: [cachedGelatinAsset], instances: insts, castShadow: false, occlusionCulling, errorThresholdPx: 1.5 });
    const cam = { eye: [0, 2.5, 11.5], target: [0, 1.5, -15], fov: 50, near: 0.1, far: 300 };
    const draw = (f) => renderer.render(cam, f / 60, { force: true });
    await counter.time(renderer.device.queue, 8, draw); // warm up
    const timed = await counter.time(renderer.device.queue, frames, (f) => draw(f + 8));
    const stats = await rt.readStats();
    rt.dispose(); renderer.dispose();
    return { ok: true, occlusionCulling, ...timed, stats };
  },

  clearActive,
};

window.__benchReady = true;
</script>
</body></html>`;

// ============================================================================
// 3. Ephemeral HTTP Server + Headless Chrome CDP Harness
// ============================================================================
const { wireSizes, threeBundleJs } = await buildWireSizesAndBrowserBundle();

const server = await serve({ pages: { '/__bench.html': BENCH_HTML, '/__three_r187.mjs': threeBundleJs } });
const chrome = await openChrome({ cpu: CPU });

try {
  const snap = (filename) => chrome.screenshot(path.join(SHOTS_DIR, filename));
  const run = (name, ...args) => chrome.evaluate(`window.__bench.${name}(${args.map((x) => JSON.stringify(x)).join(', ')})`);
  // A test leaves its last picture up when it is given a name for a screenshot.
  const shoot = async (filename, result) => { if (result.ok) await snap(filename); await run('clearActive'); return result; };

  await chrome.goto(`${server.url}__bench.html${CPU ? '?rocks=20&grass=500' : ''}`, 'window.__benchReady');
  const gpuInfo = await run('getGpuInfo');
  const preprocess = PARTS.has('build') ? await run('benchPreprocessBuild') : null;

  // --- Benchmark 1: Multi-Scale Nanite Stress Ladder ---
  const ladder = {};
  if (PARTS.has('ladder')) {
    const gelatin4Matched = await run('runGelatinMeshletTier', '2M', { cinema: false, frames: FRAMES, captureView: 'mid' });
    if (gelatin4Matched.ok) {
      await snap('bench-2m-gelatin-beauty.png');
      await chrome.evaluate(`window.__setGelatinViz('clusters')`);
    }
    await shoot('bench-2m-gelatin-clusters.png', gelatin4Matched);
    const gelatin4Cinema = await run('runGelatinMeshletTier', '2M', { cinema: true, frames: FRAMES });
    const threeOccOn = await run('runThreeMeshletTier', '2M', { occlusionCulling: true, frames: FRAMES, captureView: 'mid' });
    if (threeOccOn.ok) {
      await snap('bench-2m-three-beauty.png');
      await chrome.evaluate('window.__setThreeDebug(true)');
    }
    await shoot('bench-2m-three-clusters.png', threeOccOn);
    ladder['2M'] = { gelatin4Matched, gelatin4Cinema, threeOccOn, threeOccOff: await run('runThreeMeshletTier', '2M', { occlusionCulling: false, frames: FRAMES }) };

    for (const tier of ['25M', '100M', '500M', '1B', '10B']) {
      const captureView = tier === '500M' || tier === '10B' ? 'overview' : null, slug = tier.toLowerCase();
      ladder[tier] = {
        gelatin4Matched: await shoot(`bench-${slug}-gelatin.png`, await run('runGelatinMeshletTier', tier, { cinema: false, frames: FRAMES, captureView })),
        threeOccOn: await shoot(`bench-${slug}-three.png`, await run('runThreeMeshletTier', tier, { occlusionCulling: true, frames: FRAMES, captureView })),
        threeOccOff: await run('runThreeMeshletTier', tier, { occlusionCulling: false, frames: FRAMES }),
      };
    }
  }

  // --- Benchmark 2: the matched scene (terrain, rocks, grass) ---
  const scene2 = !PARTS.has('scene2') ? null : {
    withPostEffects: {
      gelatin4: await shoot('bench-scene2-gelatin-post.png', await run('runScene2Gelatin', true, FRAMES, { keepForCapture: true })),
      threeTuned: await shoot('bench-scene2-three-post.png', await run('runScene2Three', true, true, FRAMES, { keepForCapture: true })),
      threeUntuned: await run('runScene2Three', false, true, FRAMES),
    },
    noPostEffects: {
      gelatin4: await run('runScene2Gelatin', false, FRAMES),
      threeTuned: await run('runScene2Three', true, false, FRAMES),
      threeUntuned: await run('runScene2Three', false, false, FRAMES),
    },
  };

  // --- Benchmark 3: shadowed and textured PBR meshlets, 25M triangles, on both sides ---
  const shadows = !PARTS.has('shadows') ? null : {
    gelatin4: await shoot('bench-25m-shadow-tex-gelatin.png', await run('runGelatinMeshletTier', '25M', { cinema: false, shadows: true, textured: true, frames: FRAMES, captureView: 'overview' })),
    threejs: await shoot('bench-25m-shadow-tex-three.png', await run('runThreeMeshletTier', '25M', { occlusionCulling: false, shadows: true, textured: true, frames: FRAMES, captureView: 'overview' })),
  };

  // --- Benchmark 4: 25M triangles behind a wall, Hi-Z off and on ---
  const city = !PARTS.has('city') ? null : { hizOff: await run('runOccludedCityGelatin', false, FRAMES), hizOn: await run('runOccludedCityGelatin', true, FRAMES) };

  const consoleErrors = chrome.logs.filter((l) => l.type !== 'warning').map((l) => l.text);
  const consoleWarnings = chrome.logs.filter((l) => l.type === 'warning').map((l) => l.text);
  const report = {
    timestamp: new Date().toISOString(),
    resolution: '1280x720',
    gpu: gpuInfo,
    wireSizes,
    softwareRendering: CPU,
    preprocessBuild: preprocess,
    benchmark1_naniteLadder: ladder,
    benchmark2_matchedScene: scene2,
    benchmark3_shadowedTexturedMeshlets25M: shadows,
    benchmark4_occludedCity25M: city,
    consoleErrors,
    consoleWarnings,
  };

  const reportPath = path.join(DIST_DIR, CPU ? 'gpu-bench-report-cpu.json' : 'gpu-bench-report.json');
  fs.mkdirSync(DIST_DIR, { recursive: true });
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n', 'utf8');

  // ==========================================================================
  // Formatted Terminal Summary
  // ==========================================================================
  const hr = '═'.repeat(104);
  const sub = '─'.repeat(104);
  console.log(`\n${hr}`);
  console.log(`  GELATIN 4 vs THREE.JS r187 — ${CPU ? 'SOFTWARE RENDERING, TIMES MEAN NOTHING' : 'REAL HARDWARE WEBGPU HEAD-TO-HEAD BENCHMARK'} (1280x720 · Uncapped GPU)`);
  console.log(`  GPU: ${gpuInfo.vendor} / ${gpuInfo.architecture} / ${gpuInfo.description || gpuInfo.device}`);
  console.log(hr);

  console.log('\n1. WIRE SIZE (esbuild browser ESM minify + Brotli q11)');
  for (const k of ['gelatin4_webgpu_meshlet', 'gelatin4_viewer_meshlet', 'three_r187_webgpu_meshlet', 'three_r187_webgpu_post']) {
    const w = wireSizes[k];
    console.log(`   ${w.label.padEnd(64)} raw=${String(w.rawKB).padStart(7)} KB  brotli=${String(w.brotliKB).padStart(6)} KB`);
  }
  console.log(`   -> Three.js r187 Meshlet vs Gelatin 4 WebGPU+Meshlet: ${wireSizes.ratios.threeMeshletVsGelatinWebgpuMeshlet}x smaller on Gelatin 4`);

  if (preprocess) {
  console.log(`\n2. COLD MESHLET + MULTI-LOD PREPROCESS BUILD (${preprocess.sourceTriangles.toLocaleString()} tris, identical sculpture mesh)`);
  console.log(`   Gelatin 4 buildMeshletHierarchy (${preprocess.gelatin4.lodLevels} LODs, ${preprocess.gelatin4.totalMeshlets} clusters): cold=${preprocess.gelatin4.coldMs} ms  median=${preprocess.gelatin4.medianMs} ms`);
  console.log(`   Three.js r187 createMeshlets    (${preprocess.threejs.lodLevels} LODs, ${preprocess.threejs.totalMeshlets} clusters): cold=${preprocess.threejs.coldMs} ms  median=${preprocess.threejs.medianMs} ms`);
  console.log(`   -> Gelatin 4 is ${preprocess.coldSpeedup}x faster cold (${preprocess.medianSpeedup}x faster warm median)`);

  }

  if (PARTS.has('ladder')) {
  console.log(`\n3. BENCHMARK 1 — MULTI-SCALE NANITE STRESS LADDER (4x MSAA, lodThreshold=1.5, uncapped onSubmittedWorkDone)`);
  console.log(sub);
  console.log(`   [Tier 1 — 2,007,040 Tris (16 instances, 4x4 gallery)]`);
  console.log(`   ${'View'.padEnd(10)} ${'Gelatin4 Direct'.padStart(18)} ${'Gelatin4 Cinema'.padStart(18)} ${'Three r187 OccON'.padStart(18)} ${'Three r187 OccOFF'.padStart(18)} ${'G4 Cull %'.padStart(12)}`);
  for (const v of ['close', 'mid', 'far']) {
    const gd = ladder['2M'].gelatin4Matched.views?.[v];
    const gc = ladder['2M'].gelatin4Cinema.views?.[v];
    const to = ladder['2M'].threeOccOn.views?.[v];
    const tf = ladder['2M'].threeOccOff.views?.[v];
    const fmt = (x) => (x ? `${x.wallMsPerFrame.toFixed(2)}ms (${Math.round(x.uncappedFps)}fps)` : 'ERR');
    console.log(
      `   ${v.padEnd(10)} ${fmt(gd).padStart(18)} ${fmt(gc).padStart(18)} ${fmt(to).padStart(18)} ${fmt(tf).padStart(18)} ${(gd ? gd.stats.cullPercent + '%' : '-').padStart(12)}`,
    );
    if (gd?.stats) {
      const s = gd.stats;
      console.log(`      G4 readStats(${v}): total=${s.totalClusters.toLocaleString()} vis=${s.visibleClusters.toLocaleString()} visTris=${s.visibleTriangles.toLocaleString()} cull=${s.cullPercent}% lods=${JSON.stringify(s.perLodVisible)} | Three info: clusters=${to?.pipelineInfo?.clusters ?? 0} tris=${to?.pipelineInfo?.triangles ?? 0}`);
    }
  }

  console.log(`\n   [Stress Ladder Overview: 2M -> 25M -> 100M -> 500M -> 1B -> 10B Triangles]`);
  console.log(`   ${'Tier'.padEnd(8)} ${'Source Tris'.padStart(16)} ${'Gelatin4 Direct'.padStart(20)} ${'Three r187 OccON'.padStart(20)} ${'Three r187 OccOFF'.padStart(20)} ${'G4 Vis / Cull'.padStart(18)}`);
  for (const tk of ['2M', '25M', '100M', '500M', '1B', '10B']) {
    const vk = tk === '2M' ? 'mid' : 'overview';
    const g = ladder[tk].gelatin4Matched;
    const tOn = ladder[tk].threeOccOn;
    const tOff = ladder[tk].threeOccOff;
    const fmtRes = (r) => {
      if (!r?.ok) return `FAIL: ${(r?.gpuError || r?.error || 'err').slice(0, 14)}`;
      const v = r.views?.[vk];
      return v ? `${v.wallMsPerFrame.toFixed(2)}ms (${Math.round(v.uncappedFps)}fps)` : 'N/A';
    };
    const gs = g?.ok ? g.views?.[vk]?.stats : null;
    const gInfo = gs ? `${gs.visibleClusters.toLocaleString()} (${gs.cullPercent}%)` : (g?.gpuError || g?.error || 'FAIL').slice(0, 18);
    console.log(
      `   ${tk.padEnd(8)} ${(g?.sourceTriangles ?? 0).toLocaleString().padStart(16)} ${fmtRes(g).padStart(20)} ${fmtRes(tOn).padStart(20)} ${fmtRes(tOff).padStart(20)} ${gInfo.padStart(18)}`,
    );
  }

  }

  if (scene2) {
  console.log(`\n4. BENCHMARK 2 — MATCHED SCENE (129x129 Terrain + ${CPU ? '20 Rocks + 500' : '400 Rocks + 25,000'} Grass = ${scene2.withPostEffects.gelatin4.sceneStats?.totalTris.toLocaleString()} Tris)`);
  console.log(sub);
  for (const [label, grp] of [['WITH POST EFFECTS ON', scene2.withPostEffects], ['NO POST EFFECTS', scene2.noPostEffects]]) {
    console.log(`   [${label}]`);
    const rows = [
      ['Gelatin 4 WebGPU (400 naive rocks -> auto-inst)', grp.gelatin4],
      ['Three.js r187 WebGPU (tuned: InstancedMesh)', grp.threeTuned],
      ['Three.js r187 WebGPU (untuned: 400 Mesh rocks)', grp.threeUntuned],
    ];
    for (const [name, r] of rows) {
      const stat = r.ok
        ? `${r.wallMsPerFrame.toFixed(3).padStart(7)} ms/frame (${String(Math.round(r.uncappedFps)).padStart(4)} FPS)  frames=${r.frames}  draws=${r.drawCalls}`
        : `FAIL: ${r.gpuError || r.error}`;
      console.log(`     ${name.padEnd(48)} ${stat}`);
    }
  }

  }

  if (shadows) {
  const { gelatin4: b3Gelatin, threejs: b3Three } = shadows;
  console.log(`\n5. BENCHMARK 3 — SHADOWED + TEXTURED PBR MESHLETS (25.1M Tris, Shadows + PBR Textures ON on BOTH)`);
  console.log(sub);
  const g3v = b3Gelatin.ok ? b3Gelatin.views?.overview : null;
  const t3v = b3Three.ok ? b3Three.views?.overview : null;
  console.log(`   Gelatin 4 (2-Cascade CSM + Triplanar PBR)         ${g3v ? `${g3v.wallMsPerFrame.toFixed(2)}ms (${Math.round(g3v.uncappedFps)}fps) visClusters=${g3v.stats.visibleClusters}` : 'FAIL: ' + (b3Gelatin.gpuError || b3Gelatin.error)}`);
  console.log(`   Three.js r187 (PCF Shadow + PBR Texture)          ${t3v ? `${t3v.wallMsPerFrame.toFixed(2)}ms (${Math.round(t3v.uncappedFps)}fps) clusters=${t3v.pipelineInfo.clusters}` : 'FAIL: ' + (b3Three.gpuError || b3Three.error)}`);

  }

  if (city) {
  const { hizOff: b4Off, hizOn: b4On } = city;
  console.log(`\n6. BENCHMARK 4 — OCCLUDED CITY (25.1M Tris behind foreground wall · GPU Hi-Z Occlusion Culling)`);
  console.log(sub);
  console.log(`   Gelatin 4 Hi-Z OFF                                ${b4Off.wallMsPerFrame.toFixed(2)}ms (${Math.round(b4Off.uncappedFps)}fps)  visClusters=${b4Off.stats.visibleClusters}  occluded=${b4Off.stats.culledOcclusion}`);
  console.log(`   Gelatin 4 Hi-Z ON                                 ${b4On.wallMsPerFrame.toFixed(2)}ms (${Math.round(b4On.uncappedFps)}fps)  visClusters=${b4On.stats.visibleClusters}  occluded=${b4On.stats.culledOcclusion}`);

  }

  console.log(`\n   Report written: ${reportPath}`);
  console.log(`   Screenshots:    ${SHOTS_DIR}`);
  console.log(`   Console errors: ${consoleErrors.length}   Warnings: ${consoleWarnings.length}`);
  for (const text of new Set([...consoleErrors, ...consoleWarnings])) console.log(`     ${text}`);
  // Both engines hold a failed test back as { ok: false }, so that one does not hide the rest.
  const failed = [];
  const walk = (o, at) => { if (o && typeof o === 'object') { if (o.ok === false) failed.push(`${at}: ${o.gpuError || o.error}`); else for (const [k, v] of Object.entries(o)) walk(v, `${at}/${k}`); } };
  walk({ ladder, scene2, shadows, city }, '');
  for (const f of failed) console.error(`   FAILED ${f}`);
  for (const e of consoleErrors) console.error(`   ERROR ${e}`);
  if (failed.length || consoleErrors.length) process.exitCode = 1;
  console.log(`${hr}\n`);
} finally {
  await chrome.close();
  server.close();
}
