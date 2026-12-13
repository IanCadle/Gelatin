#!/usr/bin/env node
// Gelatin 4 vs Three.js r180 — Fair, Reproducible Head-to-Head Benchmark
// Measures:
//   1. Wire Download Size (esbuild browser ESM minify + Brotli q11)
//   2. Scene Construction & GPU Packing (129x129 eroded terrain + 5 meshed gears + 25,000 grass instances)
//   3. Material Hot-Update Latency (1,000 iterations p50/p95 + 1,000 cold material setup)
//   4. Mechanical Constraint Solving & Pin-Protected 4-Layer IR Spatial Linting

import { performance } from 'node:perf_hooks';
import { brotliCompressSync, constants as zlibConstants } from 'node:zlib';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import * as THREE from 'three';

import {
  createScene,
  geom,
  constrain,
  solveConstraints,
  createIR,
  hashIR,
  planPatch,
  applyPatch,
  undoPatch,
  loadAllWasm,
  erodeHeightfieldWasm,
  buildInvoluteGearWasm,
  packSceneV2,
  packCompactScatter,
  packCompactScatterFlat,
  createPRNG,
  eulerToQuat,
  isWasmLoaded,
} from '../src/index.mjs';
import { packMaterialGpu, MATERIAL_GPU_BYTES } from '../src/gpu/index.mjs';

const ROOT = resolve(process.cwd());

function brotliSize(buf) {
  return brotliCompressSync(buf, {
    params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 },
  }).length;
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)));
  return sorted[idx];
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  return percentile(s, 0.5);
}

function kb(bytes) {
  return Number((bytes / 1024).toFixed(2));
}

// ============================================================================
// 1. Wire Download Size Benchmark (Brotli q11)
// ============================================================================
async function benchWireSize() {
  const targets = [
    { key: 'gelatin4_webgpu', label: 'Gelatin 4 WebGPU Cinema (src/gpu)', entry: 'src/gpu/index.mjs' },
    { key: 'gelatin4_viewer', label: 'Gelatin 4 Unified Viewer (src/viewer)', entry: 'src/viewer/index.mjs' },
    { key: 'gelatin4_full',   label: 'Gelatin 4 Full Runtime (src/index)', entry: 'src/index.mjs' },
    {
      key: 'three_treeshaken',
      label: `Three.js r${THREE.REVISION} (tree-shaken PBR scene)`,
      stdin: `export {
        Scene, PerspectiveCamera, WebGLRenderer, PlaneGeometry, ExtrudeGeometry, Shape,
        InstancedMesh, Mesh, MeshPhysicalMaterial, DirectionalLight, PointLight,
        Color, Matrix4, Quaternion, Vector3, Euler
      } from 'three';`,
    },
    { key: 'three_full', label: `Three.js r${THREE.REVISION} (full library)`, stdin: `export * from 'three';` },
  ];

  const results = {};
  for (const t of targets) {
    const opts = {
      bundle: true,
      minify: true,
      write: false,
      format: 'esm',
      platform: 'browser',
      target: 'es2022',
      external: ['node:*'],
    };
    if (t.entry) opts.entryPoints = [resolve(ROOT, t.entry)];
    else opts.stdin = { contents: t.stdin, resolveDir: ROOT, loader: 'js' };

    const out = await build(opts);
    const code = out.outputFiles[0].contents;
    const br = brotliSize(code);
    results[t.key] = {
      label: t.label,
      rawBytes: code.length,
      rawKB: kb(code.length),
      brotliBytes: br,
      brotliKB: kb(br),
    };
  }

  // Optional lazy WASM kernels
  const wasmKernels = {};
  let wasmTotalRaw = 0;
  let wasmTotalBr = 0;
  for (const name of ['terrain', 'solid', 'spatial']) {
    const p = resolve(ROOT, 'dist/kernels', `${name}.wasm`);
    if (existsSync(p)) {
      const buf = readFileSync(p);
      const br = brotliSize(buf);
      wasmKernels[name] = { rawBytes: buf.length, rawKB: kb(buf.length), brotliBytes: br, brotliKB: kb(br) };
      wasmTotalRaw += buf.length;
      wasmTotalBr += br;
    }
  }
  results.wasm_suite = {
    rawBytes: wasmTotalRaw,
    rawKB: kb(wasmTotalRaw),
    brotliBytes: wasmTotalBr,
    brotliKB: kb(wasmTotalBr),
    kernels: wasmKernels,
  };

  results.ratios = {
    threeFullVsGelatinWebgpu: Number((results.three_full.brotliBytes / results.gelatin4_webgpu.brotliBytes).toFixed(2)),
    threeFullVsGelatinFull: Number((results.three_full.brotliBytes / results.gelatin4_full.brotliBytes).toFixed(2)),
    threeTreeshakenVsGelatinWebgpu: Number((results.three_treeshaken.brotliBytes / results.gelatin4_webgpu.brotliBytes).toFixed(2)),
    threeTreeshakenVsGelatinFull: Number((results.three_treeshaken.brotliBytes / results.gelatin4_full.brotliBytes).toFixed(2)),
  };

  return results;
}

// ============================================================================
// 2. Scene Construction & Packing (129^2 eroded terrain + 5 gears + 25,000 grass)
// ============================================================================
function makeRawHeightfield129() {
  const side = 129;
  const hf = new Float32Array(side * side);
  for (let iz = 0; iz < side; iz++) {
    const z = (iz / (side - 1) - 0.5) * 112;
    for (let ix = 0; ix < side; ix++) {
      const x = (ix / (side - 1) - 0.5) * 112;
      const r2 = (x * x + z * z) / (36 * 36);
      const dome = Math.exp(-r2) * 12.0 - 2.2;
      const ridge = Math.sin(x * 0.14) * Math.cos(z * 0.12) * 2.2 + Math.sin((x + z) * 0.28) * 0.8;
      hf[iz * side + ix] = dome + ridge;
    }
  }
  return hf;
}

// Equivalent 20-step JS hydraulic/thermal erosion used for Three.js baseline (Three.js has no built-in erosion)
function erodeHeightfieldThreeBaseline(input, side, steps = 20) {
  const n = side * side;
  const h = new Float32Array(input);
  let water = new Float32Array(n);
  let sed = new Float32Array(n);
  let nextW = new Float32Array(n);
  let nextS = new Float32Array(n);
  const delta = new Float32Array(n);
  const cell = 112 / (side - 1);
  const invCell = 1 / cell;

  for (let s = 0; s < steps; s++) {
    for (let i = 0; i < n; i++) water[i] += 0.08 * cell;
    nextW.fill(0);
    nextS.fill(0);
    delta.fill(0);

    for (let r = 1; r < side - 1; r++) {
      const row = r * side;
      for (let c = 1; c < side - 1; c++) {
        const i = row + c;
        const hi = h[i];
        const wi = water[i];
        let bestG = 0;
        let tgt = i;
        const nbrs = [i + 1, i - 1, i + side, i - side];
        for (let k = 0; k < 4; k++) {
          const j = nbrs[k];
          const g = (hi - h[j] + wi - water[j]) * invCell;
          if (g > bestG) { bestG = g; tgt = j; }
        }
        const flow = Math.min(wi * 0.8, bestG * cell * 0.36);
        const cap = flow * Math.min(bestG, 1.5) * 0.65;
        const ex = Math.min((cap - sed[i]) * (cap > sed[i] ? 0.38 : 0.68), bestG * cell * 0.5);
        const tr = Math.max(0, sed[i] + ex);
        const out = wi > 1e-9 ? tr * Math.min(1, flow / wi) : 0;
        delta[i] -= ex;
        nextW[tgt] += flow * 0.85;
        nextW[i] += (wi - flow) * 0.85;
        nextS[tgt] += out;
        nextS[i] += tr - out;
      }
    }
    for (let i = 0; i < n; i++) h[i] += delta[i];
    [water, nextW] = [nextW, water];
    [sed, nextS] = [nextS, sed];
  }
  for (let i = 0; i < n; i++) h[i] += sed[i];
  return h;
}

function buildThreeGearGeometry(teeth, moduleM, thickness) {
  const shape = new THREE.Shape();
  const rP = 0.5 * moduleM * teeth;
  const rOut = rP + moduleM;
  const rRoot = Math.max(moduleM * 1.2, rP - 1.25 * moduleM);
  const tau = (Math.PI * 2) / teeth;

  for (let i = 0; i < teeth; i++) {
    const a = i * tau;
    const pts = [
      [rRoot, a - tau * 0.34],
      [rP,    a - tau * 0.24],
      [rOut,  a - tau * 0.14],
      [rOut,  a + tau * 0.14],
      [rP,    a + tau * 0.24],
      [rRoot, a + tau * 0.34],
    ];
    for (let k = 0; k < pts.length; k++) {
      const x = pts[k][0] * Math.cos(pts[k][1]);
      const y = pts[k][0] * Math.sin(pts[k][1]);
      if (i === 0 && k === 0) shape.moveTo(x, y);
      else shape.lineTo(x, y);
    }
  }
  shape.closePath();

  const hole = new THREE.Path();
  hole.absarc(0, 0, Math.max(0.002, rRoot * 0.25), 0, Math.PI * 2, true);
  shape.holes.push(hole);

  return new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: true,
    bevelThickness: 0.0005,
    bevelSize: 0.0004,
    bevelSegments: 1,
    curveSegments: 8,
  });
}

async function benchSceneConstruction() {
  const GRASS_COUNT = 25_000;
  const GEAR_TEETH = [48, 36, 24, 18, 15];
  const GEAR_MOD = 0.00185;
  const rawHf = makeRawHeightfield129();

  // Pre-generate deterministic 25,000 grass transform inputs shared identically between both engines!
  const rng = createPRNG(2026);
  const scatterInputs = new Array(GRASS_COUNT);
  const gPos = new Float32Array(GRASS_COUNT * 3);
  const gScale = new Float32Array(GRASS_COUNT);
  const gYaw = new Float32Array(GRASS_COUNT);
  const gSeed = new Uint16Array(GRASS_COUNT);
  for (let i = 0; i < GRASS_COUNT; i++) {
    const x = rng.range(-48, 48);
    const y = rng.range(0.5, 8.5);
    const z = rng.range(-48, 48);
    const yaw = rng.range(0, Math.PI * 2);
    const scale = rng.range(0.7, 1.35);
    const seed = i & 0xffff;
    scatterInputs[i] = { x, y, z, yaw, scale, seed };
    gPos[i * 3] = x;
    gPos[i * 3 + 1] = y;
    gPos[i * 3 + 2] = z;
    gScale[i] = scale;
    gYaw[i] = yaw;
    gSeed[i] = seed;
  }

  function runGelatinOnce() {
    const t0 = performance.now();
    // A. Eroded 129x129 terrain (WASM SIMD hydraulic/thermal erosion + terrainMesh with curvature/cavity/wetness)
    const eroded = erodeHeightfieldWasm(rawHf, 129, { cellSize: 112 / 128, steps: 20, worldSize: 112 });
    const terrainGeo = geom.terrainMesh(eroded.height, eroded.moisture, eroded.curvature, { size: 112, side: 129 });
    const tTerrain = performance.now();

    // B. 5 real beveled involute gears (WASM solid kernel) + exact tangent/gearRatio constraint solving
    const gears = GEAR_TEETH.map((teeth, idx) => {
      const pitchRadius = 0.5 * GEAR_MOD * teeth;
      const mesh = buildInvoluteGearWasm({
        teeth,
        module: GEAR_MOD,
        thickness: 0.0068,
        boreRadius: Math.max(0.002, pitchRadius * 0.22),
        bevel: 0.0005,
      });
      return {
        id: `g_${idx}`,
        mesh,
        pos: [0, 0, 0],
        rot: [0, 0, 0],
        gear: { teeth, module: GEAR_MOD, pitchRadius, axis: 'y' },
      };
    });
    const solved = solveConstraints(gears, [
      constrain.tangent('g_1', 'g_0', { theta: 0.4, alignPhase: true }),
      constrain.gearRatio('g_1', 'g_0'),
      constrain.tangent('g_2', 'g_1', { theta: -0.9, alignPhase: true }),
      constrain.gearRatio('g_2', 'g_1'),
      constrain.tangent('g_3', 'g_2', { theta: -1.8, alignPhase: true }),
      constrain.gearRatio('g_3', 'g_2'),
      constrain.tangent('g_4', 'g_3', { theta: -2.6, alignPhase: true }),
      constrain.gearRatio('g_4', 'g_3'),
    ]);
    const tGears = performance.now();

    // C. 25,000 grass instances packed to 32 B CompactScatterRecord + packSceneV2 mega-buffer
    const grassGeo = (() => {
      const rng = createPRNG(7), P = [], N = [], UV = [], A = [], I = [];
      for (let b = 0; b < 5; b++) {
        const a = rng.range(0, 6.283), dx = Math.cos(a), dz = Math.sin(a), x = rng.signed() * 0.24, z = rng.signed() * 0.24, h = 0.5 * rng.range(0.7, 1.2), at = P.length / 3;
        for (let i = 0; i <= 3; i++) { const t = i / 3, w = h * 0.04 * (1 - t); for (const s of [-1, 1]) { P.push(x + dx * h * 0.4 * t * t - dz * w * s, h * t, z + dz * h * 0.4 * t * t + dx * w * s); N.push(-dx * 0.6, 0.8, -dz * 0.6); UV.push((s + 1) / 2, t); A.push(0.3, 0.3 + 0.7 * t, t ** 1.6, 0.2); } }
        for (let i = 0; i < 3; i++) { const q = at + i * 2; I.push(q, q + 1, q + 3, q, q + 3, q + 2); }
      }
      return geom.raw({ positions: P, normals: N, uvs: UV, attributes: A, indices: I, computeDerivatives: false });
    })();
    const compactBuf = packCompactScatterFlat({
      count: GRASS_COUNT,
      positions: gPos,
      scales: gScale,
      rotY: gYaw,
      seeds: gSeed,
      bends: 0.8,
    });

    const scene = createScene({});
    scene.add('terrain', terrainGeo, { id: 'basalt', texture: 'basalt' });
    for (const g of gears) {
      const rn = solved.resolvedNodes[g.id];
      scene.add(g.id, g.mesh, { id: 'brass', texture: 'brass', metallic: 0.96 }, { pos: rn.pos, rot: rn.rot });
    }
    const packed = packSceneV2(scene.objects);
    const tEnd = performance.now();

    return {
      totalMs: tEnd - t0,
      terrainMs: tTerrain - t0,
      gearsMs: tGears - tTerrain,
      scatterAndPackMs: tEnd - tGears,
      erosionBackend: eroded.backend,
      gearBackend: gears[0].mesh.backend,
      sceneV2Bytes: packed.binary.byteLength,
      scatterBytes: compactBuf.byteLength,
      bytesPerInstance: compactBuf.byteLength / GRASS_COUNT,
      totalTriangles: packed.stats.totalTriangles + (grassGeo.indexCount / 3) * GRASS_COUNT,
      gearConflicts: solved.conflicts.length,
    };
  }

  function runThreeOnce() {
    const t0 = performance.now();
    // A. Eroded 129x129 terrain
    const erodedH = erodeHeightfieldThreeBaseline(rawHf, 129, 20);
    const terrainGeo = new THREE.PlaneGeometry(112, 112, 128, 128);
    terrainGeo.rotateX(-Math.PI / 2);
    const posAttr = terrainGeo.attributes.position;
    for (let i = 0; i < erodedH.length; i++) {
      posAttr.setY(i, erodedH[i]);
    }
    posAttr.needsUpdate = true;
    terrainGeo.computeVertexNormals();
    const tTerrain = performance.now();

    // B. 5 procedural extruded gears
    const gearGeos = GEAR_TEETH.map((teeth) => buildThreeGearGeometry(teeth, GEAR_MOD, 0.0068));
    const tGears = performance.now();

    // C. 25,000 grass instances into THREE.InstancedMesh (64 B Matrix4 per instance)
    const bladeGeo = new THREE.BufferGeometry();
    // 5 blades x 5 triangles = 25 tris matching Gelatin grassClump
    const verts = new Float32Array(25 * 3 * 3);
    for (let i = 0; i < verts.length; i += 3) {
      verts[i] = ((i % 7) - 3) * 0.03;
      verts[i + 1] = ((i % 5) / 4) * 0.5;
      verts[i + 2] = ((i % 3) - 1) * 0.03;
    }
    bladeGeo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    bladeGeo.computeVertexNormals();

    const mat = new THREE.MeshPhysicalMaterial({ color: 0x4c8a38, roughness: 0.66 });
    const instMesh = new THREE.InstancedMesh(bladeGeo, mat, GRASS_COUNT);
    const dummyPos = new THREE.Vector3();
    const dummyQuat = new THREE.Quaternion();
    const dummyEuler = new THREE.Euler();
    const dummyScale = new THREE.Vector3();
    const dummyMat = new THREE.Matrix4();

    for (let i = 0; i < GRASS_COUNT; i++) {
      const s = scatterInputs[i];
      dummyPos.set(s.x, s.y, s.z);
      dummyEuler.set(0, s.yaw, 0);
      dummyQuat.setFromEuler(dummyEuler);
      dummyScale.setScalar(s.scale);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      instMesh.setMatrixAt(i, dummyMat);
    }
    instMesh.instanceMatrix.needsUpdate = true;
    const tEnd = performance.now();

    const scatterBytes = instMesh.instanceMatrix.array.byteLength;
    // Dispose cleanly between iterations
    terrainGeo.dispose();
    gearGeos.forEach((g) => g.dispose());
    bladeGeo.dispose();
    mat.dispose();
    instMesh.dispose();

    return {
      totalMs: tEnd - t0,
      terrainMs: tTerrain - t0,
      gearsMs: tGears - tTerrain,
      scatterAndPackMs: tEnd - tGears,
      scatterBytes,
      bytesPerInstance: scatterBytes / GRASS_COUNT,
    };
  }

  // Warmup + 5 measured runs
  runGelatinOnce();
  runThreeOnce();

  const gRuns = [];
  const tRuns = [];
  for (let i = 0; i < 5; i++) {
    gRuns.push(runGelatinOnce());
    tRuns.push(runThreeOnce());
  }

  const gMed = {
    totalMs: Number(median(gRuns.map((r) => r.totalMs)).toFixed(2)),
    terrainMs: Number(median(gRuns.map((r) => r.terrainMs)).toFixed(2)),
    gearsMs: Number(median(gRuns.map((r) => r.gearsMs)).toFixed(2)),
    scatterAndPackMs: Number(median(gRuns.map((r) => r.scatterAndPackMs)).toFixed(2)),
    erosionBackend: gRuns[0].erosionBackend,
    gearBackend: gRuns[0].gearBackend,
    scatterBytes: gRuns[0].scatterBytes,
    scatterKB: kb(gRuns[0].scatterBytes),
    bytesPerInstance: gRuns[0].bytesPerInstance,
    sceneV2KB: kb(gRuns[0].sceneV2Bytes),
    gearConflicts: gRuns[0].gearConflicts,
  };
  const tMed = {
    totalMs: Number(median(tRuns.map((r) => r.totalMs)).toFixed(2)),
    terrainMs: Number(median(tRuns.map((r) => r.terrainMs)).toFixed(2)),
    gearsMs: Number(median(tRuns.map((r) => r.gearsMs)).toFixed(2)),
    scatterAndPackMs: Number(median(tRuns.map((r) => r.scatterAndPackMs)).toFixed(2)),
    scatterBytes: tRuns[0].scatterBytes,
    scatterKB: kb(tRuns[0].scatterBytes),
    bytesPerInstance: tRuns[0].bytesPerInstance,
  };

  return {
    grassInstances: GRASS_COUNT,
    gelatin4: gMed,
    threejs: tMed,
    speedupTotal: Number((tMed.totalMs / Math.max(0.01, gMed.totalMs)).toFixed(2)),
    speedupTerrain: Number((tMed.terrainMs / Math.max(0.01, gMed.terrainMs)).toFixed(2)),
    speedupScatter: Number((tMed.scatterAndPackMs / Math.max(0.01, gMed.scatterAndPackMs)).toFixed(2)),
    instanceMemorySavings: Number((tMed.scatterBytes / gMed.scatterBytes).toFixed(2)),
  };
}

// ============================================================================
// 3. Material Hot-Update Latency (1,000 iterations, p50 & p95)
// ============================================================================
function benchMaterialHotUpdate() {
  const ITERS = 1000;
  const stageF32 = new Float32Array(MATERIAL_GPU_BYTES / 4);
  const gDesc = {
    albedo: [0.85, 0.72, 0.45],
    roughness: 0.25,
    metallic: 0.92,
    clearcoat: 0.4,
    ior: 1.52,
    transmission: 0.0,
    anisotropy: 0.8,
    anisoMode: 'radial',
    edgeWear: 0.45,
    cavityDarken: 0.55,
    texture: 'brass',
  };

  const threeMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(0.85, 0.72, 0.45),
    roughness: 0.25,
    metalness: 0.92,
    clearcoat: 0.4,
    ior: 1.52,
    transmission: 0.0,
    anisotropy: 0.8,
  });

  // Warmup
  for (let i = 0; i < 200; i++) {
    gDesc.roughness = 0.1 + (i % 50) * 0.01;
    packMaterialGpu(gDesc, stageF32, 0);
    threeMat.roughness = gDesc.roughness;
    threeMat.color.setRGB(0.85, 0.72, 0.45);
  }

  // Measure Gelatin 4 zero-alloc 160 B packMaterialGpu (tight batch without timer overhead, plus per-op percentiles)
  const gBatchStart = performance.now();
  for (let i = 0; i < ITERS; i++) {
    const u = (i % 100) * 0.008;
    gDesc.albedo[0] = 0.2 + u;
    gDesc.albedo[1] = 0.8 - u * 0.5;
    gDesc.roughness = 0.12 + u;
    gDesc.metallic = 0.5 + u * 0.5;
    gDesc.clearcoat = u;
    gDesc.emissiveIntensity = u * 4.0;
    packMaterialGpu(gDesc, stageF32, 0);
  }
  const gBatchMs = performance.now() - gBatchStart;

  const gTimesUs = new Array(ITERS);
  for (let i = 0; i < ITERS; i++) {
    const u = (i % 100) * 0.008;
    gDesc.roughness = 0.12 + u;
    const t0 = performance.now();
    packMaterialGpu(gDesc, stageF32, 0);
    gTimesUs[i] = (performance.now() - t0) * 1000;
  }

  // Measure Three.js MeshPhysicalMaterial hot update (tight batch without timer overhead, plus per-op percentiles)
  const tBatchStart = performance.now();
  for (let i = 0; i < ITERS; i++) {
    const u = (i % 100) * 0.008;
    threeMat.color.setRGB(0.2 + u, 0.8 - u * 0.5, 0.45);
    threeMat.emissive.setRGB(u * 0.5, u * 0.3, 0.1);
    threeMat.roughness = 0.12 + u;
    threeMat.metalness = 0.5 + u * 0.5;
    threeMat.clearcoat = u;
    threeMat.emissiveIntensity = u * 4.0;
    threeMat.needsUpdate = true;
  }
  const tBatchMs = performance.now() - tBatchStart;

  const tTimesUs = new Array(ITERS);
  for (let i = 0; i < ITERS; i++) {
    const u = (i % 100) * 0.008;
    const t0 = performance.now();
    threeMat.color.setRGB(0.2 + u, 0.8 - u * 0.5, 0.45);
    threeMat.emissive.setRGB(u * 0.5, u * 0.3, 0.1);
    threeMat.roughness = 0.12 + u;
    threeMat.metalness = 0.5 + u * 0.5;
    threeMat.clearcoat = u;
    threeMat.emissiveIntensity = u * 4.0;
    threeMat.needsUpdate = true;
    tTimesUs[i] = (performance.now() - t0) * 1000;
  }
  threeMat.dispose();

  // Also measure cold creation of 1,000 physical materials (zero-alloc GPU table vs 1,000 JS material objects!)
  const tColdG0 = performance.now();
  const matTable = new Float32Array(ITERS * (MATERIAL_GPU_BYTES / 4));
  for (let i = 0; i < ITERS; i++) {
    packMaterialGpu(gDesc, matTable, i * (MATERIAL_GPU_BYTES / 4));
  }
  const coldGelatinMs = performance.now() - tColdG0;

  const tColdT0 = performance.now();
  const threeMats = new Array(ITERS);
  for (let i = 0; i < ITERS; i++) {
    threeMats[i] = new THREE.MeshPhysicalMaterial({
      color: 0xd9b873,
      roughness: 0.25,
      metalness: 0.92,
      clearcoat: 0.4,
      ior: 1.52,
      anisotropy: 0.8,
    });
  }
  const coldThreeMs = performance.now() - tColdT0;
  for (const m of threeMats) m.dispose();

  gTimesUs.sort((a, b) => a - b);
  tTimesUs.sort((a, b) => a - b);

  return {
    iterations: ITERS,
    gelatin4: {
      structBytes: MATERIAL_GPU_BYTES,
      batch1000Ms: Number(gBatchMs.toFixed(3)),
      p50Us: Number(percentile(gTimesUs, 0.5).toFixed(3)),
      p95Us: Number(percentile(gTimesUs, 0.95).toFixed(3)),
      cold1000CreateMs: Number(coldGelatinMs.toFixed(3)),
      cold1000TableKB: kb(matTable.byteLength),
    },
    threejs: {
      batch1000Ms: Number(tBatchMs.toFixed(3)),
      p50Us: Number(percentile(tTimesUs, 0.5).toFixed(3)),
      p95Us: Number(percentile(tTimesUs, 0.95).toFixed(3)),
      cold1000CreateMs: Number(coldThreeMs.toFixed(3)),
    },
    coldCreateSpeedup: Number((coldThreeMs / Math.max(0.01, coldGelatinMs)).toFixed(2)),
  };
}

// ============================================================================
// 4. Mechanical Constraint & Spatial Pin Linting (Unique to Gelatin 4!)
// ============================================================================
function benchConstraintsAndIR() {
  const ir0 = createIR({
    base: {
      'island/abutment_west': { pos: [-7.2, 3.35, 1.5], size: [2.4, 3.6, 3.2], allowOverlap: true, ignorePinClearance: true },
      'island/abutment_east': { pos: [7.2, 3.35, 1.5], size: [2.4, 3.6, 3.2], allowOverlap: true, ignorePinClearance: true },
      'island/cove_bridge':   { generator: 'timber_bridge', version: '1.0.0', params: { width: 2.6, deckThickness: 0.34, lateralShift: 0.0 } },
      'island/lantern_03':    { generator: 'brass_lantern', version: '1.0.0', pos: [5.4, 3.35, -0.42], size: [0.42, 2.4, 0.42] },
    },
    layout: {
      constraints: [
        constrain.span('island/cove_bridge', { node: 'island/abutment_west' }, { node: 'island/abutment_east' }, { width: 2.6, deckThickness: 0.34 }),
      ],
    },
    pins: {
      'island/lantern_03': {
        id: 'island/lantern_03',
        target: 'island/lantern_03',
        space: 'world',
        worldPos: [5.4, 3.35, -0.42],
        lock: 'position',
        clearanceRadius: 0.55,
      },
    },
  });

  const gears = [
    { id: 'g0', pos: [0, 0, 0], rot: [0, 0, 0], gear: { teeth: 48, module: 0.00185, pitchRadius: 0.0444, axis: 'y' } },
    { id: 'g1', pos: [0, 0, 0], rot: [0, 0, 0], gear: { teeth: 36, module: 0.00185, pitchRadius: 0.0333, axis: 'y' } },
    { id: 'g2', pos: [0, 0, 0], rot: [0, 0, 0], gear: { teeth: 24, module: 0.00185, pitchRadius: 0.0222, axis: 'y' } },
    { id: 'g3', pos: [0, 0, 0], rot: [0, 0, 0], gear: { teeth: 18, module: 0.00185, pitchRadius: 0.01665, axis: 'y' } },
    { id: 'g4', pos: [0, 0, 0], rot: [0, 0, 0], gear: { teeth: 15, module: 0.00185, pitchRadius: 0.013875, axis: 'y' } },
  ];
  const gearConstraints = [
    constrain.tangent('g1', 'g0', { theta: 0.5, alignPhase: true }),
    constrain.gearRatio('g1', 'g0'),
    constrain.tangent('g2', 'g1', { theta: -0.7, alignPhase: true }),
    constrain.gearRatio('g2', 'g1'),
    constrain.tangent('g3', 'g2', { theta: -1.6, alignPhase: true }),
    constrain.gearRatio('g3', 'g2'),
    constrain.tangent('g4', 'g3', { theta: -2.7, alignPhase: true }),
    constrain.gearRatio('g4', 'g3'),
  ];

  const runOnce = () => {
    const t0 = performance.now();
    // A. Solve & verify 5-gear kinematic meshing
    const gearSolved = solveConstraints(gears, gearConstraints);
    // B. Detect PIN_CLEARANCE_VIOLATION on symmetric bridge widen -> auto-synthesize asymmetric_expand -> apply -> lossless undo!
    const initHash = hashIR(ir0);
    const plan = planPatch(ir0, {
      baseRevision: 0,
      ops: [{ op: 'set_param', target: 'island/cove_bridge', params: { width: 4.2 } }],
    });
    const rem = plan.remediations.find((r) => r.strategy === 'asymmetric_expand');
    const applied = applyPatch(ir0, rem.suggestedPatch);
    const undone = undoPatch(applied.ir, applied.inversePatch);
    const t1 = performance.now();

    return {
      totalMs: t1 - t0,
      gearConflicts: gearSolved.conflicts.length,
      gearMaxPhaseError: Math.max(0, ...gearSolved.diagnostics.filter((d) => d.kind === 'gear_mesh_check').map((d) => d.phaseError)),
      detectedConflict: plan.conflicts[0]?.code ?? null,
      penetrationDepthM: Number((plan.conflicts[0]?.penetrationDepth ?? 0).toFixed(3)),
      remediation: rem?.strategy ?? null,
      appliedOk: applied.ok,
      undoExactHashMatch: undone.exactMatch && hashIR(undone.ir) === initHash,
    };
  };

  // Warmup + 20 runs
  for (let i = 0; i < 5; i++) runOnce();
  const runs = Array.from({ length: 20 }, runOnce);

  return {
    gelatin4: {
      medianMs: Number(median(runs.map((r) => r.totalMs)).toFixed(3)),
      under2ms: median(runs.map((r) => r.totalMs)) < 2.0,
      gearConflicts: runs[0].gearConflicts,
      gearMaxPhaseError: Number(runs[0].gearMaxPhaseError.toExponential(2)),
      detectedConflict: runs[0].detectedConflict,
      penetrationDepthM: runs[0].penetrationDepthM,
      remediation: runs[0].remediation,
      appliedOk: runs[0].appliedOk,
      undoExactHashMatch: runs[0].undoExactHashMatch,
    },
    threejs: 'N/A (no built-in constraint solver, involute meshing, pin protection, or non-destructive IR)',
  };
}

// ============================================================================
// 5. Run Full Benchmark Suite, Print Crisp Comparison Table & Write JSON Report
// ============================================================================
await Promise.allSettled([loadAllWasm()]);
const wasmState = isWasmLoaded();

const wire = await benchWireSize();
const sceneBuild = await benchSceneConstruction();
const matHot = benchMaterialHotUpdate();
const constraints = benchConstraintsAndIR();

const report = {
  timestamp: new Date().toISOString(),
  runtime: {
    node: process.version,
    platform: process.platform,
    arch: process.arch,
    threeVersion: THREE.REVISION ? `r${THREE.REVISION}` : 'r180',
    wasmLoaded: wasmState,
  },
  wireSize: wire,
  sceneConstruction: sceneBuild,
  materialHotUpdate: matHot,
  constraintsAndLinting: constraints,
};

mkdirSync(resolve(ROOT, 'dist'), { recursive: true });
const outPath = resolve(ROOT, 'dist/bench-report.json');
writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf8');

// Crisp Terminal Table
const line = '─'.repeat(94);
console.log(`\n${line}`);
console.log(`  GELATIN 4 vs THREE.JS ${report.runtime.threeVersion} — HEAD-TO-HEAD BENCHMARK  (Node ${process.version}, WASM=${JSON.stringify(wasmState)})`);
console.log(line);

console.log('\n1. WIRE DOWNLOAD SIZE (esbuild browser ESM minify + Brotli q11)');
console.log(`   ${'Bundle'.padEnd(42)} ${'Raw KB'.padStart(10)} ${'Brotli KB'.padStart(12)} ${'vs Three.js Full'.padStart(20)}`);
for (const k of ['gelatin4_webgpu', 'gelatin4_viewer', 'gelatin4_full', 'three_treeshaken', 'three_full']) {
  const r = wire[k];
  const ratio = k.startsWith('gelatin4')
    ? `${(wire.three_full.brotliBytes / r.brotliBytes).toFixed(2)}x smaller`
    : k === 'three_treeshaken'
      ? `${(wire.three_full.brotliBytes / r.brotliBytes).toFixed(2)}x (subset)`
      : '1.00x baseline';
  console.log(`   ${r.label.padEnd(42)} ${String(r.rawKB).padStart(10)} ${String(r.brotliKB).padStart(12)} ${ratio.padStart(20)}`);
}
console.log(`   ${'Optional Lazy WASM Kernels (all 3)'.padEnd(42)} ${String(wire.wasm_suite.rawKB).padStart(10)} ${String(wire.wasm_suite.brotliKB).padStart(12)} ${'loaded on demand'.padStart(20)}`);

  const fmtSpeed = (ratio) => (ratio >= 1 ? `${ratio}x faster` : `${(1 / Math.max(ratio, 0.01)).toFixed(2)}x (Three faster)`);
  console.log('\n2. SCENE CONSTRUCTION & PACKING (129x129 eroded terrain + 5 meshed gears + 25,000 grass instances)');
  console.log(`   ${'Metric'.padEnd(42)} ${'Gelatin 4'.padStart(18)} ${('Three.js ' + report.runtime.threeVersion).padStart(14)} ${'Comparison'.padStart(20)}`);
  console.log(`   ${'Total build + pack (median ms)'.padEnd(42)} ${(sceneBuild.gelatin4.totalMs + ' ms').padStart(18)} ${(sceneBuild.threejs.totalMs + ' ms').padStart(14)} ${fmtSpeed(sceneBuild.speedupTotal).padStart(20)}`);
  console.log(`   ${'  Terrain erosion + mesh (ms)'.padEnd(42)} ${(sceneBuild.gelatin4.terrainMs + ' ms [' + sceneBuild.gelatin4.erosionBackend + ']').padStart(18)} ${(sceneBuild.threejs.terrainMs + ' ms').padStart(14)} ${fmtSpeed(sceneBuild.speedupTerrain).padStart(20)}`);
  console.log(`   ${'  5 involute gears + solve (ms)'.padEnd(42)} ${(sceneBuild.gelatin4.gearsMs + ' ms [' + sceneBuild.gelatin4.gearBackend + ']').padStart(18)} ${(sceneBuild.threejs.gearsMs + ' ms').padStart(14)} ${fmtSpeed(Number((sceneBuild.threejs.gearsMs / Math.max(0.01, sceneBuild.gelatin4.gearsMs)).toFixed(2))).padStart(20)}`);
  console.log(`   ${'  25,000 grass pack + SceneV2 (ms)'.padEnd(42)} ${(sceneBuild.gelatin4.scatterAndPackMs + ' ms').padStart(18)} ${(sceneBuild.threejs.scatterAndPackMs + ' ms').padStart(14)} ${fmtSpeed(sceneBuild.speedupScatter).padStart(20)}`);
  console.log(`   ${'25,000-instance GPU buffer (KB)'.padEnd(42)} ${(sceneBuild.gelatin4.scatterKB + ' KB (32B)').padStart(18)} ${(sceneBuild.threejs.scatterKB + ' KB (64B)').padStart(14)} ${(sceneBuild.instanceMemorySavings + 'x less VRAM').padStart(20)}`);

console.log('\n3. MATERIAL HOT-UPDATE & CREATION (1,000 iterations)');
console.log(`   ${'Hot-update 1,000x batch (ms)'.padEnd(42)} ${(matHot.gelatin4.batch1000Ms + ' ms').padStart(16)} ${(matHot.threejs.batch1000Ms + ' ms').padStart(14)} ${'160B zero-alloc GPU'.padStart(20)}`);
console.log(`   ${'Hot-update per-op p50 / p95 (us)'.padEnd(42)} ${(matHot.gelatin4.p50Us + '/' + matHot.gelatin4.p95Us).padStart(16)} ${(matHot.threejs.p50Us + '/' + matHot.threejs.p95Us).padStart(14)} ${'direct writeBuffer'.padStart(20)}`);
console.log(`   ${'Cold create 1,000 PBR materials (ms)'.padEnd(42)} ${(matHot.gelatin4.cold1000CreateMs + ' ms').padStart(16)} ${(matHot.threejs.cold1000CreateMs + ' ms').padStart(14)} ${(matHot.coldCreateSpeedup + 'x faster').padStart(20)}`);

console.log('\n4. MECHANICAL CONSTRAINT SOLVING & 4-LAYER IR PIN LINTING');
console.log(`   ${'5-gear mesh + pin conflict + undo (ms)'.padEnd(42)} ${(constraints.gelatin4.medianMs + ' ms').padStart(16)} ${'N/A'.padStart(14)} ${constraints.gelatin4.under2ms ? 'PASS (< 2 ms)' : 'OVER 2 ms'}`);
console.log(`   Conflict caught: ${constraints.gelatin4.detectedConflict} (pen=${constraints.gelatin4.penetrationDepthM}m) -> ${constraints.gelatin4.remediation} -> undoExactHash=${constraints.gelatin4.undoExactHashMatch}`);
console.log(`   Report written to: ${outPath}`);
console.log(`${line}\n`);
