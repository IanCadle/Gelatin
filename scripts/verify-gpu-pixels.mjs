#!/usr/bin/env node
// Real Hardware GPU Pixel Verification & Uncapped Frame-Rate Suite for Gelatin 4
// Runs live headless Chrome with WebGPU + WebGL 2 to prove on actual pixels:
//   1. Live `defineMaterial()` red/green procedural noise renders real RED and GREEN pixels on BOTH WebGPU & WebGL 2
//   2. `exportGLB` -> `loadGLB` -> GPU vertex skinning (`updateSkinMatrices`) + `geom.text3D` + `@gelatin/engine/fx` GPU particles
//   3. Uncapped RTX GPU headroom (`runGpuBenchmark(120)`) on Beacon Cove, Chronograph G4, and 100K Nebula
//   4. Scattered foliage live `defineMaterial()` red/blue 3D FBM on BOTH WebGPU & WebGL 2
//   5. Automatic GPU auto-instancing (400 separate rocks w/ 400 unique materials -> drawCalls < 20 + exact `pickAt`)
//   6. Forward+ 128 dynamic point & spot lights (`CLUSTER_LIGHTS_WGSL`) illuminating dark gallery floor & pillars
//   7. External PBR texture binding inside GLB 2.0 (embedded PNG baseColorTexture + emissiveTexture) on WebGPU & WebGL 2
//   8. Nanite GPU meshlet Cluster-LOD (`@gelatin/engine/meshlet`, 120K+ tris, Beauty + Cluster viz + cullPercent > 40%)

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT_DIR = path.join(ROOT, 'dist', 'shots');
fs.mkdirSync(OUT_DIR, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function resolveChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) throw new Error('Chrome/Chromium binary not found; set CHROME_PATH.');
  return found;
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
};

const VERIFY_HTML = `<!doctype html>
<html><head><meta charset="utf-8"><link rel="icon" href="data:,"><style>html,body,#vp{margin:0;width:100%;height:100%;overflow:hidden;background:#05080f;}</style></head>
<body><div id="vp"></div>
<script type="module">
import {
  mountViewer, createScene, defineMaterial, geom, ENVIRONMENT_PRESETS,
  packCompactScatterFlat, encodePNG, createPRNG,
} from '/src/index.mjs';
import { WebGpuCinemaRenderer, encodeHDR } from '/src/gpu/index.mjs';
import {
  loadGLB, exportGLB, encodeKTX2RGBA8, encodeMeshoptVertexBuffer, encodeMeshoptIndexBuffer,
} from '/src/gltf/index.mjs';
import { createSkeleton, createAnimationMixer, createArticulatedRigFixture } from '/src/anim/index.mjs';
import { createParticleSystem } from '/src/fx/index.mjs';
import {
  buildMeshletHierarchy, attachMeshletRuntime, createHighPolyMeshletDemoMesh,
} from '/src/meshlet/index.mjs';
import { createBeaconCoveShowcase } from '/examples/beacon-cove.mjs';
import { createChronographWatchShowcase } from '/examples/chronograph-watch.mjs';
import { createComputeNebulaShowcase } from '/examples/compute-nebula.mjs';

const vp = document.getElementById('vp');
let activeViewer = null;
let activeCleanup = null;

function disposeActive() {
  if (activeCleanup) { try { activeCleanup(); } catch {} activeCleanup = null; }
  if (activeViewer) { activeViewer.dispose(); activeViewer = null; }
  vp.innerHTML = '';
}

const raf = () => new Promise((r) => requestAnimationFrame(r));

function makeCheckerPng(size = 64, tiles = 4, colA = [255, 24, 24, 255], colB = [24, 72, 255, 255]) {
  const rgba = new Uint8Array(size * size * 4);
  const step = Math.max(1, Math.floor(size / tiles));
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = ((Math.floor(x / step) + Math.floor(y / step)) & 1) === 0 ? colA : colB;
      const o = (y * size + x) * 4;
      rgba[o] = c[0]; rgba[o + 1] = c[1]; rgba[o + 2] = c[2]; rgba[o + 3] = c[3];
    }
  }
  return encodePNG(rgba, size, size);
}

window.__verify = {
  // Test 1A / 1B — Live defineMaterial() red/green procedural noise (WebGPU + WebGL 2)
  async testCustomMaterial(backend) {
    disposeActive();
    const redGreenMat = defineMaterial(({ pos, fbm, mix, color }) => {
      const n = fbm(pos.mul(3.2), 4);
      const mask = n.sub(0.49).mul(14.0).clamp(0.0, 1.0);
      return {
        color: mix(color('#ff1414'), color('#14ff32'), mask),
        roughness: 0.32,
        metallic: 0.05,
      };
    }, { id: 'red_green_noise_test' });

    const scene = createScene({
      ...ENVIRONMENT_PRESETS.studio,
      exposure: 1.05,
      bloomIntensity: 0.08,
    });
    scene.add('custom_sphere', geom.sphere(1.2, 48, 32), redGreenMat, { pos: [0, 0, 0] });

    activeViewer = await mountViewer(vp, scene, {
      preferredBackend: backend,
      strictBackend: true,
      quality: 'cinema',
      continuous: true,
      autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 0.2, 3.2], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    for (let i = 0; i < 6; i++) await raf();
    return { backend: activeViewer.backend };
  },

  // Test 2 — GLB 2.0 round-trip + GPU linear-blend skinning + geom.text3D + fx particles
  async testGlbSkinnedAndText() {
    disposeActive();
    const rig = createArticulatedRigFixture();
    const srcScene = createScene(ENVIRONMENT_PRESETS.studio);
    const goldMat = srcScene.addMaterial({ id: 'rig_gold', albedo: [0.92, 0.72, 0.32], metallic: 0.92, roughness: 0.22 });
    const obj = srcScene.add('rig_mesh', rig.mesh, goldMat, { pos: [0, -0.3, 0] });
    obj.skinIndex = 0;
    srcScene.skins = [{
      name: 'rig_skin',
      joints: rig.skeleton.joints,
      inverseBindMatrices: rig.skeleton.inverseBindMatrices,
    }];
    srcScene.animations = [rig.waveClip];

    const glbBytes = exportGLB(srcScene);
    const loaded = await loadGLB(glbBytes);

    const titleMesh = geom.text3D('GELATIN 4', { size: 0.34, depth: 0.08, bevel: 0.012, align: 'center' });
    const cyanMat = loaded.scene.addMaterial({
      id: 'title_cyan', albedo: [0.22, 0.86, 1.0], metallic: 0.85, roughness: 0.2,
      emissive: [0.1, 0.5, 0.8], emissiveIntensity: 0.9,
    });
    loaded.scene.add('title_3d', titleMesh, cyanMat, { pos: [0, 1.35, 0] });
    loaded.scene.environment = { ...ENVIRONMENT_PRESETS.studio, exposure: 1.05 };

    activeViewer = await mountViewer(vp, loaded.scene, {
      preferredBackend: 'webgpu',
      strictBackend: true,
      quality: 'cinema',
      continuous: true,
      autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0.4, 0.8, 3.8], target: [0, 0.5, 0], fovDeg: 45 }, { immediate: true });

    const fx = createParticleSystem(activeViewer, { preset: 'sparks', count: 2048, origin: [0, 0.4, 0] });
    const skel = createSkeleton(rig.skeleton.joints);
    const mixer = createAnimationMixer(skel);
    mixer.addClip(rig.waveClip);
    mixer.play(rig.waveClip.name);

    const f0 = mixer.update(0.0);
    activeViewer.updateSkinMatrices(0, f0.jointMatrices);
    for (let i = 0; i < 5; i++) await raf();

    window.__advanceSkin = async () => {
      const f1 = mixer.update(0.65);
      activeViewer.updateSkinMatrices(0, f1.jointMatrices);
      fx.burst(0.8);
      for (let i = 0; i < 6; i++) await raf();
      return { glbBytes: glbBytes.byteLength, skins: loaded.skins.length, anims: loaded.animations.length };
    };
    return { backend: activeViewer.backend, glbBytes: glbBytes.byteLength };
  },

  // Test 3 — Uncapped GPU Headroom Benchmarks + Proof Stills on all 3 Flagship Showcases
  async benchShowcase(name) {
    disposeActive();
    let sc;
    if (name === 'beacon-cove') sc = await createBeaconCoveShowcase();
    else if (name === 'chronograph-watch') sc = await createChronographWatchShowcase();
    else sc = await createComputeNebulaShowcase();

    activeViewer = await mountViewer(vp, null, {
      preferredBackend: 'webgpu',
      strictBackend: true,
      quality: 'cinema',
      continuous: true,
      autoFrame: false,
      onTick(dt, t, handle) { sc.onTick?.(dt, t, handle); },
    });
    if (typeof sc.attachToViewer === 'function') await sc.attachToViewer(activeViewer);
    else await activeViewer.setScene(sc.scene, { autoFrame: false });
    activeViewer.setCamera(sc.camera, { immediate: true });

    for (let i = 0; i < 12; i++) await raf();
    const bench = await activeViewer.runGpuBenchmark(120);
    for (let i = 0; i < 4; i++) await raf();
    return {
      name,
      backend: activeViewer.backend,
      msaa: activeViewer.capabilities?.()?.msaa ?? 4,
      wallMsPerFrame: Number(bench.wallMsPerFrame.toFixed(3)),
      uncappedFps: Math.round(bench.uncappedFps),
    };
  },

  // Test 4 — Scattered Foliage Live defineMaterial() (WebGPU + WebGL 2)
  async testScatterCustomMaterial(backend) {
    disposeActive();
    const redBlueScatterMat = defineMaterial(({ pos, fbm, mix, color }) => {
      const n = fbm(pos.mul(1.8), 4);
      const mask = n.sub(0.49).mul(16.0).clamp(0.0, 1.0);
      return {
        color: mix(color('#ff1818'), color('#1448ff'), mask),
        roughness: 0.36,
        metallic: 0.04,
      };
    }, { id: 'scatter_red_blue_fbm', doubleSided: true });

    const scene = createScene({
      ...ENVIRONMENT_PRESETS.studio,
      sunElevation: 50,
      sunAzimuth: 25,
      sunIntensity: 2.6,
      ambientIntensity: 0.95,
      exposure: 1.08,
      bloomStrength: 0.05,
    });

    // 256 wide scattered grass/foliage tufts arranged densely across the viewport
    const tuftMesh = (() => {
      const r0 = createPRNG(11), P = [], N = [], UV = [], A = [], I = [];
      for (let b = 0; b < 4; b++) {
        const a = r0.range(0, 6.283), dx = Math.cos(a), dz = Math.sin(a), x = r0.signed() * 0.34, z = r0.signed() * 0.34, h = 0.95 * r0.range(0.75, 1.15), at = P.length / 3;
        for (let i = 0; i <= 2; i++) { const t = i / 2, w = h * 0.08 * (1 - t * 0.75); for (const s of [-1, 1]) { P.push(x + dx * h * 0.25 * t * t - dz * w * s, h * t, z + dz * h * 0.25 * t * t + dx * w * s); N.push(-dx * 0.5, 0.86, -dz * 0.5); UV.push((s + 1) / 2, t); A.push(0.3, 0.35 + 0.65 * t, t ** 1.6, 0.2); } }
        for (let i = 0; i < 2; i++) { const q = at + i * 2; I.push(q, q + 1, q + 3, q, q + 3, q + 2); }
      }
      return geom.raw({ positions: P, normals: N, uvs: UV, attributes: A, indices: I, computeDerivatives: false });
    })();
    const COUNT = 256;
    const positions = new Float32Array(COUNT * 3);
    const scales = new Float32Array(COUNT);
    const rotY = new Float32Array(COUNT);
    const seeds = new Uint16Array(COUNT);
    const rng = createPRNG(1337);
    for (let i = 0; i < COUNT; i++) {
      const gx = i % 16, gz = Math.floor(i / 16);
      positions[i * 3] = (gx - 7.5) * 0.28 + rng.range(-0.04, 0.04);
      positions[i * 3 + 1] = 0.0;
      positions[i * 3 + 2] = (gz - 7.5) * 0.28 + rng.range(-0.04, 0.04);
      scales[i] = rng.range(0.95, 1.3);
      rotY[i] = rng.range(0, Math.PI * 2);
      seeds[i] = i;
    }
    const compact = packCompactScatterFlat({ count: COUNT, positions, scales, rotY, seeds, bends: 0.0 });
    scene.addScatter('foliage_256', tuftMesh, redBlueScatterMat, compact, COUNT, { castShadow: false });

    activeViewer = await mountViewer(vp, scene, {
      preferredBackend: backend,
      strictBackend: true,
      quality: 'cinema',
      continuous: true,
      autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0.0, 2.2, 3.8], target: [0.0, 0.35, 0.0], fovDeg: 45 }, { immediate: true });
    for (let i = 0; i < 6; i++) await raf();
    return { backend: activeViewer.backend, count: COUNT };
  },

  // Test 5 — Automatic GPU Auto-Instancing (400 separate rocks + 400 unique materials + exact pickAt)
  async testAutoInstancingAndPick() {
    disposeActive();
    const canvas = document.createElement('canvas');
    canvas.width = 1280; canvas.height = 720;
    canvas.style.width = '100%'; canvas.style.height = '100%';
    vp.appendChild(canvas);

    const renderer = new WebGpuCinemaRenderer({ msaa: 4, ssao: true, ssgi: true, shadowSize: 1024 });
    await renderer.init(canvas, { width: 1280, height: 720 });
    activeCleanup = () => renderer.dispose();

    const scene = createScene({
      ...ENVIRONMENT_PRESETS.studio,
      exposure: 1.08,
      bloomStrength: 0.12,
    });
    const rockMesh = geom.sphere(0.45, 16, 11);
    const rng = createPRNG(5050);

    // Rock #0 sits directly at center (0, 0, 0) for deterministic pixel-center pickAt verification
    scene.add('rock_0', rockMesh, {
      id: 'rock_mat_0',
      albedo: [0.95, 0.35, 0.2],
      roughness: 0.35,
      metallic: 0.25,
    }, { pos: [0, 0, 0], scale: [1.35, 1.35, 1.35] });

    // Remaining 399 separate rock objects with 399 unique materials
    for (let i = 1; i < 400; i++) {
      const col = i % 20, row = Math.floor(i / 20);
      const x = (col - 9.5) * 1.15;
      const z = -2.8 - row * 1.1;
      const y = ((col + row) % 3) * 0.25 - 0.5;
      scene.add('rock_' + i, rockMesh, {
        id: 'rock_mat_' + i,
        albedo: [0.18 + (i % 13) * 0.06, 0.22 + ((i * 7) % 11) * 0.06, 0.26 + ((i * 11) % 9) * 0.07],
        roughness: 0.2 + (i % 10) * 0.07,
        metallic: (i % 5) * 0.2,
      }, { pos: [x, y, z], rot: [rng.range(0, 3), rng.range(0, 6), 0], scale: [0.65, 0.55, 0.65] });
    }

    renderer.setScene(scene);
    const cam = { eye: [0, 0.65, 2.8], target: [0, 0, 0], fov: 48, near: 0.05, far: 200 };
    for (let i = 0; i < 5; i++) renderer.render(cam, i / 60);
    await renderer.device.queue.onSubmittedWorkDone();
    await raf();

    const tel = renderer.getTelemetry();
    const opaqueBatches = renderer._bO?.length ?? -1;
    const pick = await renderer.pickAt(640, 360);
    return {
      backend: 'webgpu',
      objects: scene.objects.length,
      materials: scene.materials.length,
      drawCalls: tel.drawCalls,
      opaqueBatches,
      pick,
    };
  },

  // Test 6 — Forward+ 128 Dynamic Point & Spot Lights (CLUSTER_LIGHTS_WGSL)
  async testClustered128Lights() {
    disposeActive();
    const scene = createScene({
      ...ENVIRONMENT_PRESETS.night,
      sunIntensity: 0.0,
      ambientIntensity: 0.02,
      fogDensity: 0.0,
      exposure: 1.25,
      bloomStrength: 0.16,
      softboxes: [
        { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 },
        { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 },
        { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 },
      ],
    });

    const floorMat = scene.addMaterial({
      id: 'gallery_floor',
      albedo: [0.85, 0.85, 0.85],
      roughness: 0.42,
      metallic: 0.30,
    });
    const pillarMat = scene.addMaterial({
      id: 'gallery_pillar',
      albedo: [0.88, 0.88, 0.90],
      roughness: 0.34,
      metallic: 0.45,
    });

    scene.add('floor', geom.plane(28, 20, 8, 8), floorMat, { pos: [0, 0, 0] });
    const pillarMesh = geom.cylinder(0.32, 0.32, 3.4, 24);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 6; c++) {
        const x = (c - 2.5) * 3.4;
        const z = (r - 1) * 4.2;
        scene.add(\`pillar_\${r}_\${c}\`, pillarMesh, pillarMat, { pos: [x, 1.7, z] });
      }
    }

    // 128 dynamic colored point & spot lights across 3 color zones (Red left, Green center, Blue right)
    for (let i = 0; i < 128; i++) {
      const gx = i % 16;
      const gz = Math.floor(i / 16);
      const x = (gx - 7.5) * 1.45;
      const z = (gz - 3.5) * 2.1;
      const zone = gx < 5 ? 0 : gx < 11 ? 1 : 2;
      const color = zone === 0 ? [1.0, 0.05, 0.04] : zone === 1 ? [0.05, 1.0, 0.08] : [0.06, 0.22, 1.0];
      const isSpot = (i & 1) === 1;
      scene.addLight({
        type: isSpot ? 'spot' : 'point',
        pos: [x, isSpot ? 2.8 : 1.15, z],
        dir: isSpot ? [0, -1, 0] : undefined,
        outerCone: isSpot ? 0.65 : undefined,
        innerCone: isSpot ? 0.35 : undefined,
        color,
        intensity: isSpot ? 18.0 : 12.0,
        range: 3.6,
        radius: 0.35,
      });
    }

    activeViewer = await mountViewer(vp, scene, {
      preferredBackend: 'webgpu',
      strictBackend: true,
      quality: 'cinema',
      continuous: true,
      autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 7.2, 12.6], target: [0, 0.8, 0.0], fovDeg: 48 }, { immediate: true });
    for (let i = 0; i < 8; i++) await raf();
    return { backend: activeViewer.backend, lightCount: scene.lights.length };
  },

  // Test 7 — External PBR Texture Binding inside GLB 2.0 (WebGPU + WebGL 2)
  async testGlbExternalTextures(backend) {
    disposeActive();
    const albedoPng = makeCheckerPng(64, 4, [255, 22, 22, 255], [22, 68, 255, 255]);
    const emissivePng = makeCheckerPng(64, 4, [210, 15, 15, 255], [15, 55, 235, 255]);

    const srcScene = createScene({ ...ENVIRONMENT_PRESETS.studio, exposure: 1.05, bloomStrength: 0.08 });
    srcScene.textures = [
      { name: 'checker_albedo', mimeType: 'image/png', bytes: albedoPng },
      { name: 'checker_emissive', mimeType: 'image/png', bytes: emissivePng },
    ];
    const texMat = srcScene.addMaterial({
      id: 'checker_glb_mat',
      albedo: [1.0, 1.0, 1.0],
      roughness: 0.42,
      metallic: 0.05,
      emissive: [0.06, 0.06, 0.06],
      emissiveIntensity: 0.5,
      baseColorTexture: { index: 0 },
      emissiveTexture: { index: 1 },
    });
    srcScene.add('textured_panel', geom.bevelBox(2.2, 2.2, 0.35, 0.04), texMat, { pos: [0, 0, 0] });

    const glbBytes = exportGLB(srcScene);
    const loaded = await loadGLB(glbBytes);
    loaded.scene.environment = {
      ...ENVIRONMENT_PRESETS.studio,
      sunElevation: 45,
      sunAzimuth: 20,
      sunIntensity: 2.2,
      ambientIntensity: 0.9,
      exposure: 1.08,
      bloomStrength: 0.06,
    };

    activeViewer = await mountViewer(vp, loaded.scene, {
      preferredBackend: backend,
      strictBackend: true,
      quality: 'cinema',
      continuous: true,
      autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 0.15, 3.6], target: [0, 0, 0], fovDeg: 44 }, { immediate: true });
    await activeViewer.whenTexturesReady();
    for (let i = 0; i < 8; i++) await raf();
    return {
      backend: activeViewer.backend,
      glbBytes: glbBytes.byteLength,
      loadedTextures: loaded.textures.length,
    };
  },

  // Test 8 — Nanite GPU Meshlet Cluster-LOD (120K+ tris, Beauty + Cluster viz + readStats)
  async testMeshletNanite() {
    disposeActive();
    const mesh = createHighPolyMeshletDemoMesh({
      preset: 'sculpture',
      segmentsU: 256,
      segmentsV: 245,
      radius: 1.25,
      tube: 0.46,
      detailAmp: 0.09,
    });
    const asset = buildMeshletHierarchy(mesh, { maxLodLevels: 6 });

    const scene = createScene({
      ...ENVIRONMENT_PRESETS.studio,
      sunElevation: 42,
      sunAzimuth: 36,
      sunIntensity: 3.1,
      ambientIntensity: 0.8,
      exposure: 1.08,
      bloomStrength: 0.12,
    });

    activeViewer = await mountViewer(vp, scene, {
      preferredBackend: 'webgpu',
      strictBackend: true,
      quality: 'cinema',
      continuous: true,
      autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 1.8, 4.4], target: [0, 0, 0], fovDeg: 46 }, { immediate: true });

    const rt = attachMeshletRuntime(activeViewer, {
      assets: [asset],
      instances: [{ assetIndex: 0, pos: [0, 0, 0], rot: [0.22, 0.45, 0], scale: [1, 1, 1], materialId: 0 }],
      materials: [{ baseColor: [0.85, 0.66, 0.34], metallic: 0.88, roughness: 0.24, edgeWear: 0.36, cavityDarken: 0.62 }],
      errorThresholdPx: 1.5,
      vizMode: 'beauty',
    });
    activeCleanup = () => { window.__setMeshletViz = null; rt.dispose(); };

    for (let i = 0; i < 8; i++) await raf();
    const stats = await rt.readStats();

    window.__setMeshletViz = async (mode) => {
      rt.setVizMode(mode);
      for (let i = 0; i < 6; i++) await raf();
      return rt.readStats();
    };
    return {
      backend: activeViewer.backend,
      sourceTriangles: mesh.indexCount / 3,
      totalMeshlets: asset.stats.totalMeshlets,
      stats,
    };
  },

  // Test 9: Real Radiance .hdr RGBE -> GPU PMREM Specular + Diffuse HDRI IBL + Skybox
  async testHdriIbl() {
    disposeActive();
    const w = 128, h = 64, data = new Float32Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 4;
        const left = x < (w >> 1);
        data[o] = left ? 1.2 : 0.005;
        data[o + 1] = 0.005;
        data[o + 2] = left ? 0.005 : 1.2;
        data[o + 3] = 1.0;
      }
    }
    const hdrBytes = encodeHDR(w, h, data);
    const sc = createScene({
      preset: 'studio', sunIntensity: 0.0, ambientIntensity: 0.0, bloomStrength: 0.05,
      exposure: 1.0, shadowStrength: 0.0,
      softboxes: [{ dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }],
    });
    const mChrome = sc.addMaterial({ albedo: [0.95, 0.95, 0.95], metallic: 1.0, roughness: 0.04 });
    const mMatte = sc.addMaterial({ albedo: [0.85, 0.85, 0.85], metallic: 0.0, roughness: 0.85 });
    sc.add('chrome_sphere', geom.sphere(1.15, 40, 28), mChrome, { pos: [-1.35, 0, 0] });
    sc.add('matte_sphere', geom.sphere(1.15, 40, 28), mMatte, { pos: [1.35, 0, 0] });
    activeViewer = await mountViewer(vp, sc, { preferredBackend: 'webgpu', strictBackend: true, quality: 'cinema', continuous: true, autoFrame: false });
    activeViewer.setCamera({ eye: [0, 0.2, 5.0], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await activeViewer.setHDRI(hdrBytes, { intensity: 1.15, background: true });
    for (let i = 0; i < 6; i++) await raf();
    return { hdrBytes: hdrBytes.byteLength, hdriActive: activeViewer.getTelemetry().hdri === true };
  },

  // Test 10: Screen-Space Reflections (SSR) + Temporal Anti-Aliasing (TAA)
  async testSsrAndTaa() {
    disposeActive();
    const sc = createScene({
      preset: 'studio', sunIntensity: 0.15, ambientIntensity: 0.08, bloomStrength: 0.0, exposure: 1.0, shadowStrength: 0.0,
      softboxes: [{ dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }],
    });
    const mFloor = sc.addMaterial({ albedo: [0.06, 0.07, 0.09], metallic: 0.95, roughness: 0.04 });
    const mGlow = sc.addMaterial({ albedo: [1.0, 0.08, 0.06], roughness: 0.2, emissive: [1.0, 0.06, 0.05], emissiveIntensity: 3.5 });
    sc.add('mirror_floor', geom.bevelBox(14, 0.2, 14, 0.02, 1), mFloor, { pos: [0, -0.1, 0] });
    sc.add('red_beacon', geom.bevelBox(2.4, 2.8, 0.8, 0.06, 1), mGlow, { pos: [0, 1.4, -1.6] });
    activeViewer = await mountViewer(vp, sc, { preferredBackend: 'webgpu', strictBackend: true, quality: 'high', msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, continuous: true, autoFrame: false });
    activeViewer.setCamera({ eye: [0, 1.35, 4.6], target: [0, 0.2, -1.2], fovDeg: 48 }, { immediate: true });
    for (let i = 0; i < 4; i++) await raf();
    window.__enableSsrTaa = async () => {
      await activeViewer.setSSR(true, 1.0);
      await activeViewer.setTAA(true);
      for (let i = 0; i < 10; i++) await raf();
      return { ssr: activeViewer.getTelemetry().ssr, taa: activeViewer.getTelemetry().taa };
    };
    return { ready: true };
  },

  // Test 11: Compressed GLB 2.0 (EXT_meshopt_compression + KHR_mesh_quantization + KTX2)
  async testCompressedKtx2MeshoptGlb() {
    disposeActive();
    const s = 64, rgba = new Uint8Array(s * s * 4);
    for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
      const a = (((x >> 4) + (y >> 4)) & 1) === 0, o = (y * s + x) * 4;
      rgba[o] = a ? 255 : 20; rgba[o + 1] = a ? 20 : 60; rgba[o + 2] = a ? 20 : 255; rgba[o + 3] = 255;
    }
    const ktxBytes = encodeKTX2RGBA8(s, s, rgba, { srgb: true });
    const cube = geom.bevelBox(2.2, 2.2, 2.2, 0.04, 1);
    const vc = cube.positions.length / 3;
    const vRaw = new ArrayBuffer(vc * 16);
    const i16 = new Int16Array(vRaw), u16 = new Uint16Array(vRaw);
    for (let i = 0; i < vc; i++) {
      const b = i * 8;
      i16[b] = Math.round(Math.max(-1, Math.min(1, cube.positions[i * 3] / 1.5)) * 32767);
      i16[b + 1] = Math.round(Math.max(-1, Math.min(1, cube.positions[i * 3 + 1] / 1.5)) * 32767);
      i16[b + 2] = Math.round(Math.max(-1, Math.min(1, cube.positions[i * 3 + 2] / 1.5)) * 32767);
      i16[b + 3] = 0;
      i16[b + 4] = Math.round(Math.max(-1, Math.min(1, cube.normals[i * 3])) * 32767);
      i16[b + 5] = Math.round(Math.max(-1, Math.min(1, cube.normals[i * 3 + 1])) * 32767);
      u16[b + 6] = Math.round(Math.max(0, Math.min(1, cube.uvs[i * 2])) * 65535);
      u16[b + 7] = Math.round(Math.max(0, Math.min(1, cube.uvs[i * 2 + 1])) * 65535);
    }
    const mVert = encodeMeshoptVertexBuffer(new Uint8Array(vRaw), vc, 16);
    const idxU16 = new Uint16Array(cube.indices);
    const mIdx = encodeMeshoptIndexBuffer(new Uint8Array(idxU16.buffer), idxU16.length, 2);
    const pad4 = (n) => (n + 3) & ~3;
    const oV = 0, oI = pad4(mVert.byteLength), oK = pad4(oI + mIdx.byteLength), binLen = pad4(oK + ktxBytes.byteLength);
    const bin = new Uint8Array(binLen);
    bin.set(mVert, oV); bin.set(mIdx, oI); bin.set(ktxBytes, oK);
    const gltf = {
      asset: { version: '2.0' },
      extensionsUsed: ['EXT_meshopt_compression', 'KHR_mesh_quantization', 'KHR_texture_basisu'],
      extensionsRequired: ['EXT_meshopt_compression', 'KHR_mesh_quantization', 'KHR_texture_basisu'],
      scene: 0, scenes: [{ nodes: [0] }],
      nodes: [{ name: 'compressed_cube', mesh: 0, scale: [1.5, 1.5, 1.5] }],
      buffers: [{ byteLength: binLen }, { byteLength: vc * 16, extensions: { EXT_meshopt_compression: { fallback: true } } }, { byteLength: idxU16.byteLength, extensions: { EXT_meshopt_compression: { fallback: true } } }],
      bufferViews: [
        { buffer: 1, byteOffset: 0, byteLength: vc * 16, byteStride: 16, extensions: { EXT_meshopt_compression: { buffer: 0, byteOffset: oV, byteLength: mVert.byteLength, byteStride: 16, count: vc, mode: 'ATTRIBUTES' } } },
        { buffer: 2, byteOffset: 0, byteLength: idxU16.byteLength, extensions: { EXT_meshopt_compression: { buffer: 0, byteOffset: oI, byteLength: mIdx.byteLength, byteStride: 2, count: idxU16.length, mode: 'TRIANGLES' } } },
        { buffer: 0, byteOffset: oK, byteLength: ktxBytes.byteLength },
      ],
      accessors: [
        { bufferView: 0, byteOffset: 0, componentType: 5122, normalized: true, count: vc, type: 'VEC3' },
        { bufferView: 0, byteOffset: 12, componentType: 5123, normalized: true, count: vc, type: 'VEC2' },
        { bufferView: 1, byteOffset: 0, componentType: 5123, count: idxU16.length, type: 'SCALAR' },
      ],
      images: [{ bufferView: 2, mimeType: 'image/ktx2' }],
      textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
      materials: [{ name: 'ktx2_checker', pbrMetallicRoughness: { baseColorTexture: { index: 0 }, roughnessFactor: 0.45, metallicFactor: 0.05 } }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] }],
    };
    const jsonBytes = new TextEncoder().encode(JSON.stringify(gltf));
    const jsonPad = pad4(jsonBytes.byteLength);
    const total = 12 + 8 + jsonPad + 8 + binLen;
    const glb = new Uint8Array(total);
    const dv = new DataView(glb.buffer);
    dv.setUint32(0, 0x46546C67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
    dv.setUint32(12, jsonPad, true); dv.setUint32(16, 0x4E4F534A, true);
    glb.set(jsonBytes, 20); for (let i = jsonBytes.byteLength; i < jsonPad; i++) glb[20 + i] = 0x20;
    const bo = 20 + jsonPad;
    dv.setUint32(bo, binLen, true); dv.setUint32(bo + 4, 0x004E4942, true);
    glb.set(bin, bo + 8);

    const asset = await loadGLB(glb);
    const scene = asset.scene;
    scene.environment = { ...ENVIRONMENT_PRESETS.studio, sunIntensity: 2.8, ambientIntensity: 0.85, exposure: 1.05, bloomStrength: 0.0 };
    activeViewer = await mountViewer(vp, scene, { preferredBackend: 'webgpu', strictBackend: true, quality: 'high', continuous: true, autoFrame: false });
    await activeViewer.whenTexturesReady();
    activeViewer.setCamera({ eye: [2.8, 2.2, 3.6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    for (let i = 0; i < 6; i++) await raf();
    return { glbBytes: glb.byteLength, meshes: scene.objects.length, ktxWidth: scene.images?.[0]?.width || 0 };
  },

  // Test 12: Nanite Meshlet Shadows + PBR Textures + GPU Hi-Z Occlusion Culling
  async testMeshletShadowsPbrAndHiZ() {
    disposeActive();
    const s = 64, rgba = new Uint8Array(s * s * 4);
    for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
      const a = (((x >> 4) + (y >> 4)) & 1) === 0, o = (y * s + x) * 4;
      rgba[o] = a ? 255 : 20; rgba[o + 1] = a ? 20 : 65; rgba[o + 2] = a ? 20 : 255; rgba[o + 3] = 255;
    }
    const sc = createScene({
      preset: 'coastal', sunElevation: 58, sunAzimuth: 25, sunIntensity: 3.6, ambientIntensity: 0.45,
      exposure: 1.0, bloomStrength: 0.0, shadowStrength: 1.0,
    });
    const mFloor = sc.addMaterial({ albedo: [0.92, 0.92, 0.92], roughness: 0.85 });
    const mChecker = sc.addMaterial({
      albedo: [1, 1, 1], roughness: 0.45, metallic: 0.05, uvScale: 2.0,
      baseColorTexture: { rgba, width: s, height: s, srgb: true },
    });
    sc.add('white_floor', geom.bevelBox(14, 0.2, 14, 0.01, 1), mFloor, { pos: [0, -1.6, 0], castShadow: false });

    const mesh = createHighPolyMeshletDemoMesh({ preset: 'torusKnot', segU: 96, segV: 24 });
    const asset = buildMeshletHierarchy(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6 });

    activeViewer = await mountViewer(vp, sc, { preferredBackend: 'webgpu', strictBackend: true, quality: 'cinema', ssao: false, ssgi: false, continuous: true, autoFrame: false });
    await activeViewer.whenTexturesReady();
    activeViewer.setCamera({ eye: [0, 3.6, 5.2], target: [0, -0.4, 0], fovDeg: 48 }, { immediate: true });

    const rt = attachMeshletRuntime(activeViewer, {
      assets: [asset],
      instances: [{ assetIndex: 0, pos: [0, 0.25, 0], rot: [0.2, 0.4, 0], scale: [1.1, 1.1, 1.1], materialIndex: mChecker }],
      errorThresholdPx: 1.5,
      castShadow: false,
      occlusionCulling: false,
    });
    activeCleanup = () => { window.__meshletCastOn = null; window.__testHiZ = null; rt.dispose(); };
    for (let i = 0; i < 6; i++) await raf();

    window.__meshletCastOn = async () => {
      rt.setCastShadow(true);
      for (let i = 0; i < 6; i++) await raf();
      return rt.readStats();
    };

    window.__testHiZ = async () => {
      rt.dispose();
      // Build occluder wall right in front of 64 hidden meshlet sculptures
      const wallSc = createScene({ preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.6, bloomStrength: 0.0, shadowStrength: 0.0 });
      const mWall = wallSc.addMaterial({ albedo: [0.22, 0.24, 0.28], roughness: 0.7 });
      wallSc.add('occluder_wall', geom.bevelBox(18, 12, 0.4, 0.02, 1), mWall, { pos: [0, 0, 2.5] });
      await activeViewer.setScene(wallSc, { autoFrame: false });
      activeViewer.setCamera({ eye: [0, 0, 6.5], target: [0, 0, -10], fovDeg: 50 }, { immediate: true });
      const insts = [];
      for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        insts.push({ assetIndex: 0, pos: [(c - 3.5) * 1.4, (r - 3.5) * 1.0, -3.5 - r * 1.8], scale: [0.55, 0.55, 0.55], color: [0.9, 0.6, 0.2] });
      }
      const rtH = attachMeshletRuntime(activeViewer, {
        assets: [asset], instances: insts, errorThresholdPx: 1.5, castShadow: false, occlusionCulling: false,
      });
      activeCleanup = () => rtH.dispose();
      for (let i = 0; i < 4; i++) await raf();
      const offSt = await rtH.readStats();
      rtH.setOcclusionCulling(true);
      for (let i = 0; i < 6; i++) await raf();
      const onSt = await rtH.readStats();
      return { off: offSt, on: onSt };
    };

    return { ready: true };
  },
};
window.__verifyReady = true;
</script></body></html>`;

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
  if (urlPath === '/__verify.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(VERIFY_HTML);
    return;
  }
  const full = path.resolve(ROOT, urlPath.replace(/^\/+/, ''));
  if (!full.startsWith(ROOT) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
    res.writeHead(404);
    res.end('Not found');
    return;
  }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(full)] || 'application/octet-stream' });
  res.end(fs.readFileSync(full));
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-gpu-verify-'));
const proc = spawn(resolveChrome(), [
  '--headless=new', '--enable-unsafe-webgpu', '--window-size=1280,720',
  '--remote-debugging-port=0', `--user-data-dir=${userDir}`,
  '--no-first-run', '--no-default-browser-check', 'about:blank',
], { stdio: 'ignore', windowsHide: true });

let wsUrl = null;
for (let i = 0; i < 200 && !wsUrl; i++) {
  try {
    const m = /^(\d+)\r?\n(\/devtools\/browser\/[\w-]+)\s*$/.exec(
      fs.readFileSync(path.join(userDir, 'DevToolsActivePort'), 'utf8'),
    );
    if (m) wsUrl = `ws://127.0.0.1:${m[1]}${m[2]}`;
  } catch {}
  if (!wsUrl) await sleep(50);
}

const ws = new WebSocket(wsUrl);
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
let nid = 1;
const pend = new Map();
const logs = [];
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pend.has(msg.id)) {
    const { resolve, reject } = pend.get(msg.id);
    pend.delete(msg.id);
    msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
  } else if (msg.method === 'Runtime.consoleAPICalled' && (msg.params.type === 'error' || msg.params.type === 'warning')) {
    logs.push(`${msg.params.type}: ${msg.params.args.map((a) => a.value ?? a.description).join(' ')}`);
  } else if (msg.method === 'Log.entryAdded' && (msg.params.entry.level === 'warning' || msg.params.entry.level === 'error')) {
    logs.push(`log.${msg.params.entry.level}: ${msg.params.entry.text}`);
  } else if (msg.method === 'Runtime.exceptionThrown') {
    logs.push(`exception: ${msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text}`);
  }
};
const send = (method, params = {}, sid) => new Promise((resolve, reject) => {
  const id = nid++;
  pend.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params, ...(sid ? { sessionId: sid } : {}) }));
});

// Minimal PNG RGB & cluster color diversity analyzer via headless 2D canvas inside Chrome (zero Node PNG deps!)
async function analyzePngColors(evalJs, base64Png) {
  return evalJs(`(async () => {
    const img = new Image();
    img.src = 'data:image/png;base64,${base64Png}';
    await img.decode();
    const c = document.createElement('canvas');
    c.width = img.width; c.height = img.height;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, c.width, c.height).data;
    let redPx = 0, greenPx = 0, bluePx = 0, colorfulPx = 0;
    const hueBuckets = new Set();
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      if (r > 130 && r > g + 45 && r > b + 45) redPx++;
      if (g > 130 && g > r + 40 && g > b + 35) greenPx++;
      if (b > 125 && b > r + 45 && b > g + 30) bluePx++;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      if (mx > 70 && (mx - mn) > 45) {
        colorfulPx++;
        hueBuckets.add(((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5));
      }
    }
    return { redPx, greenPx, bluePx, colorfulPx, distinctColors: hueBuckets.size, width: c.width, height: c.height };
  })()`);
}

async function diffPngs(evalJs, b64A, b64B) {
  return evalJs(`(async () => {
    const load = async (b64) => { const im = new Image(); im.src = 'data:image/png;base64,' + b64; await im.decode(); return im; };
    const [a, b] = await Promise.all([load('${b64A}'), load('${b64B}')]);
    const c = document.createElement('canvas'); c.width = a.width; c.height = a.height;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(a, 0, 0); const da = ctx.getImageData(0, 0, c.width, c.height).data;
    ctx.drawImage(b, 0, 0); const db = ctx.getImageData(0, 0, c.width, c.height).data;
    let changed = 0;
    for (let i = 0; i < da.length; i += 4) {
      if (Math.abs(da[i] - db[i]) + Math.abs(da[i + 1] - db[i + 1]) + Math.abs(da[i + 2] - db[i + 2]) > 24) changed++;
    }
    return { changedPixels: changed };
  })()`);
}

try {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  await send('Runtime.enable', {}, sessionId);
  await send('Log.enable', {}, sessionId);
  await send('Page.enable', {}, sessionId);
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 720, deviceScaleFactor: 1, mobile: false }, sessionId);

  const evalJs = async (expr) => {
    const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }, sessionId);
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  const snap = async (filename) => {
    const { data } = await send('Page.captureScreenshot', { format: 'png' }, sessionId);
    if (filename) fs.writeFileSync(path.join(OUT_DIR, filename), Buffer.from(data, 'base64'));
    return data;
  };

  await send('Page.navigate', { url: `http://127.0.0.1:${port}/__verify.html` }, sessionId);
  for (let i = 0; i < 100; i++) {
    if (await evalJs('!!window.__verifyReady').catch(() => false)) break;
    await sleep(50);
  }

  console.log('\n=== Gelatin 4 — Real Hardware GPU Pixel Verification ===');

  // 1A. Live defineMaterial() red/green procedural noise on WebGPU
  const resGpu = await evalJs(`window.__verify.testCustomMaterial('webgpu')`);
  const b64Gpu = await snap('verify-custom-material-webgpu.png');
  const pxGpu = await analyzePngColors(evalJs, b64Gpu);
  console.log(`  [Test 1A WebGPU defineMaterial]   redPx=${pxGpu.redPx}  greenPx=${pxGpu.greenPx}  (${resGpu.backend})`);
  if (pxGpu.redPx < 1000 || pxGpu.greenPx < 1000) {
    throw new Error(`WebGPU defineMaterial failed pixel check: red=${pxGpu.redPx}, green=${pxGpu.greenPx}`);
  }

  // 1B. Live defineMaterial() red/green procedural noise on WebGL 2
  const resGl = await evalJs(`window.__verify.testCustomMaterial('webgl2')`);
  const b64Gl = await snap('verify-custom-material-webgl2.png');
  const pxGl = await analyzePngColors(evalJs, b64Gl);
  console.log(`  [Test 1B WebGL2 defineMaterial]   redPx=${pxGl.redPx}  greenPx=${pxGl.greenPx}  (${resGl.backend})`);
  if (pxGl.redPx < 1000 || pxGl.greenPx < 1000) {
    throw new Error(`WebGL2 defineMaterial failed pixel check: red=${pxGl.redPx}, green=${pxGl.greenPx}`);
  }

  // 2. GLB 2.0 round-trip + GPU linear-blend skinning + geom.text3D + fx particles
  await evalJs(`window.__verify.testGlbSkinnedAndText()`);
  const skinT0 = await snap('verify-glb-skinned-t0.png');
  const skinMeta = await evalJs(`window.__advanceSkin()`);
  const skinT1 = await snap('verify-glb-skinned-t1.png');
  const skinDiff = await diffPngs(evalJs, skinT0, skinT1);
  console.log(`  [Test 2  GLB + Skin + text3D]     glb=${skinMeta.glbBytes} B  skins=${skinMeta.skins}  anims=${skinMeta.anims}  deformedPx=${skinDiff.changedPixels}`);
  if (skinDiff.changedPixels < 500) {
    throw new Error(`GPU skinning failed pixel motion check: changedPixels=${skinDiff.changedPixels}`);
  }

  // 3. Uncapped GPU Headroom Benchmarks + Proof Stills on all 3 Flagship Showcases
  console.log('\n=== Uncapped Hardware WebGPU Frame Rates (1280x720 · 4x MSAA · GTAO+SSGI · 2-Cascade CSM · Dual-Kawase Bloom) ===');
  for (const scName of ['beacon-cove', 'chronograph-watch', 'compute-nebula']) {
    const b = await evalJs(`window.__verify.benchShowcase(${JSON.stringify(scName)})`);
    await snap(scName === 'beacon-cove' ? 'beacon-cove-golden.png' : scName === 'chronograph-watch' ? 'chronograph-watch.png' : 'compute-nebula-100k.png');
    console.log(`  ${scName.padEnd(20)} ${b.wallMsPerFrame.toFixed(2).padStart(6)} ms/frame  (${String(b.uncappedFps).padStart(4)} uncapped FPS)`);
  }

  console.log('\n=== Extended Hardware GPU Pixel Tests (Tests 4 - 8) ===');

  // 4A. Scattered Foliage Live defineMaterial() on WebGPU
  const resScGpu = await evalJs(`window.__verify.testScatterCustomMaterial('webgpu')`);
  const b64ScGpu = await snap('verify-scatter-material-webgpu.png');
  const pxScGpu = await analyzePngColors(evalJs, b64ScGpu);
  console.log(`  [Test 4A WebGPU Scatter Field]    redPx=${pxScGpu.redPx}  bluePx=${pxScGpu.bluePx}  (${resScGpu.count} inst, ${resScGpu.backend})`);
  if (pxScGpu.redPx < 800 || pxScGpu.bluePx < 800) {
    throw new Error(`WebGPU scatter defineMaterial failed pixel check: red=${pxScGpu.redPx}, blue=${pxScGpu.bluePx}`);
  }

  // 4B. Scattered Foliage Live defineMaterial() on WebGL 2
  const resScGl = await evalJs(`window.__verify.testScatterCustomMaterial('webgl2')`);
  const b64ScGl = await snap(null);
  const pxScGl = await analyzePngColors(evalJs, b64ScGl);
  console.log(`  [Test 4B WebGL2 Scatter Field]    redPx=${pxScGl.redPx}  bluePx=${pxScGl.bluePx}  (${resScGl.count} inst, ${resScGl.backend})`);
  if (pxScGl.redPx < 800 || pxScGl.bluePx < 800) {
    throw new Error(`WebGL2 scatter defineMaterial failed pixel check: red=${pxScGl.redPx}, blue=${pxScGl.bluePx}`);
  }

  // 5. Automatic GPU Auto-Instancing (400 separate rocks w/ 400 unique materials + exact pickAt)
  const autoRes = await evalJs(`window.__verify.testAutoInstancingAndPick()`);
  console.log(`  [Test 5  GPU Auto-Instancing]     objs=${autoRes.objects}  mats=${autoRes.materials}  drawCalls=${autoRes.drawCalls}  opaqueBatches=${autoRes.opaqueBatches}  pick=${autoRes.pick.objectId}#${autoRes.pick.objectIndex}`);
  if (!(autoRes.drawCalls < 20)) {
    throw new Error(`Auto-instancing failed drawCalls < 20 check: drawCalls=${autoRes.drawCalls}`);
  }
  if (!autoRes.pick?.hit || autoRes.pick.objectId !== 'rock_0' || autoRes.pick.objectIndex !== 0) {
    throw new Error(`Auto-instancing pickAt mismatch: ${JSON.stringify(autoRes.pick)}`);
  }

  // 6. Forward+ 128 Dynamic Point & Spot Lights
  const lightRes = await evalJs(`window.__verify.testClustered128Lights()`);
  const b64Lights = await snap('verify-clustered-128lights.png');
  const pxLights = await analyzePngColors(evalJs, b64Lights);
  console.log(`  [Test 6  Forward+ 128 Lights]     lights=${lightRes.lightCount}  redPx=${pxLights.redPx}  greenPx=${pxLights.greenPx}  bluePx=${pxLights.bluePx}`);
  if (pxLights.redPx < 1500 || pxLights.greenPx < 1500 || pxLights.bluePx < 1500) {
    throw new Error(`Forward+ 128 clustered lights failed RGB pixel check: R=${pxLights.redPx}, G=${pxLights.greenPx}, B=${pxLights.bluePx}`);
  }

  // 7A. External PBR Texture Binding inside GLB 2.0 on WebGPU
  const texGpu = await evalJs(`window.__verify.testGlbExternalTextures('webgpu')`);
  const b64TexGpu = await snap('verify-glb-textures-webgpu.png');
  const pxTexGpu = await analyzePngColors(evalJs, b64TexGpu);
  console.log(`  [Test 7A WebGPU GLB Textures]     glb=${texGpu.glbBytes} B  tex=${texGpu.loadedTextures}  redPx=${pxTexGpu.redPx}  bluePx=${pxTexGpu.bluePx}`);
  if (pxTexGpu.redPx < 2000 || pxTexGpu.bluePx < 2000) {
    throw new Error(`WebGPU GLB external texture failed pixel check: red=${pxTexGpu.redPx}, blue=${pxTexGpu.bluePx}`);
  }

  // 7B. External PBR Texture Binding inside GLB 2.0 on WebGL 2
  const texGl = await evalJs(`window.__verify.testGlbExternalTextures('webgl2')`);
  const b64TexGl = await snap(null);
  const pxTexGl = await analyzePngColors(evalJs, b64TexGl);
  console.log(`  [Test 7B WebGL2 GLB Textures]     glb=${texGl.glbBytes} B  tex=${texGl.loadedTextures}  redPx=${pxTexGl.redPx}  bluePx=${pxTexGl.bluePx}`);
  if (pxTexGl.redPx < 2000 || pxTexGl.bluePx < 2000) {
    throw new Error(`WebGL2 GLB external texture failed pixel check: red=${pxTexGl.redPx}, blue=${pxTexGl.bluePx}`);
  }

  // 8. Nanite GPU Meshlet Cluster-LOD (120K+ tris, Beauty + Cluster viz + cullPercent > 40%)
  const mRes = await evalJs(`window.__verify.testMeshletNanite()`);
  await snap('verify-meshlet-beauty.png');
  const mClusterStats = await evalJs(`window.__setMeshletViz('clusters')`);
  const b64Clusters = await snap('verify-meshlet-clusters.png');
  const pxClusters = await analyzePngColors(evalJs, b64Clusters);
  const st = mClusterStats || mRes.stats;
  console.log(`  [Test 8  Nanite GPU Meshlets]     srcTris=${mRes.sourceTriangles.toLocaleString()}  visClusters=${st.visibleClusters}/${st.totalClusters}  cull=${st.cullPercent}%  colorfulPx=${pxClusters.colorfulPx}  distinctCols=${pxClusters.distinctColors}`);
  if (!(st.visibleClusters > 0) || !(st.cullPercent > 40)) {
    throw new Error(`Nanite GPU Meshlet stats check failed: visibleClusters=${st.visibleClusters}, cullPercent=${st.cullPercent}%`);
  }
  if (pxClusters.colorfulPx < 4000 || pxClusters.distinctColors < 20) {
    throw new Error(`Nanite GPU Meshlet cluster visualization failed color check: colorfulPx=${pxClusters.colorfulPx}, distinctColors=${pxClusters.distinctColors}`);
  }

  // 9. Real Radiance .hdr RGBE -> GPU PMREM Specular + Diffuse HDRI IBL + Skybox
  const hdriRes = await evalJs(`window.__verify.testHdriIbl()`);
  const b64Hdri = await snap('verify-hdri-ibl.png');
  const pxHdri = await analyzePngColors(evalJs, b64Hdri);
  console.log(`  [Test 9  HDRI RGBE PMREM IBL]     hdr=${hdriRes.hdrBytes} B  active=${hdriRes.hdriActive}  redPx=${pxHdri.redPx}  bluePx=${pxHdri.bluePx}`);
  if (!hdriRes.hdriActive || pxHdri.redPx < 4000 || pxHdri.bluePx < 4000) {
    throw new Error(`HDRI IBL failed pixel check: active=${hdriRes.hdriActive}, red=${pxHdri.redPx}, blue=${pxHdri.bluePx}`);
  }

  // 10. Screen-Space Reflections (SSR) + Temporal Anti-Aliasing (TAA)
  await evalJs(`window.__verify.testSsrAndTaa()`);
  const b64NoSsr = await snap(null);
  const ssrState = await evalJs(`window.__enableSsrTaa()`);
  const b64Ssr = await snap('verify-ssr-taa.png');
  const ssrDiff = await evalJs(`(async () => {
    const load = async (b64) => { const im = new Image(); im.src = 'data:image/png;base64,' + b64; await im.decode(); return im; };
    const [a, b] = await Promise.all([load('${b64NoSsr}'), load('${b64Ssr}')]);
    const c = document.createElement('canvas'); c.width = a.width; c.height = a.height;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(a, 0, 0); const da = ctx.getImageData(0, c.height >> 1, c.width, c.height >> 1).data;
    ctx.drawImage(b, 0, 0); const db = ctx.getImageData(0, c.height >> 1, c.width, c.height >> 1).data;
    let redA = 0, redB = 0;
    for (let i = 0; i < da.length; i += 4) {
      if (da[i] > 90 && da[i] > da[i + 1] * 1.8 && da[i] > da[i + 2] * 1.8) redA++;
      if (db[i] > 90 && db[i] > db[i + 1] * 1.8 && db[i] > db[i + 2] * 1.8) redB++;
    }
    return { redA, redB };
  })()`);
  console.log(`  [Test 10 SSR + TAA]               ssr=${ssrState.ssr}  taa=${ssrState.taa}  floorRedOff=${ssrDiff.redA}  floorRedSSR=${ssrDiff.redB}`);
  if (!ssrState.ssr || !ssrState.taa || ssrDiff.redB < ssrDiff.redA + 2000) {
    throw new Error(`SSR + TAA failed reflection check: off=${ssrDiff.redA}, ssr=${ssrDiff.redB}`);
  }

  // 11. Compressed GLB 2.0 (EXT_meshopt_compression + KHR_mesh_quantization + KTX2)
  const ktxRes = await evalJs(`window.__verify.testCompressedKtx2MeshoptGlb()`);
  const b64Ktx = await snap('verify-ktx2-meshopt.png');
  const pxKtx = await analyzePngColors(evalJs, b64Ktx);
  console.log(`  [Test 11 KTX2+Meshopt+Quant GLB]  glb=${ktxRes.glbBytes} B  ktx=${ktxRes.ktxWidth}px  redPx=${pxKtx.redPx}  bluePx=${pxKtx.bluePx}`);
  if (pxKtx.redPx < 2000 || pxKtx.bluePx < 2000) {
    throw new Error(`KTX2+Meshopt GLB failed pixel check: red=${pxKtx.redPx}, blue=${pxKtx.bluePx}`);
  }

  // 12A. Nanite Meshlet 2-Cascade Shadows + Full PBR Textures
  await evalJs(`window.__verify.testMeshletShadowsPbrAndHiZ()`);
  const b64ShOff = await snap(null);
  await evalJs(`window.__meshletCastOn()`);
  const b64ShOn = await snap('verify-meshlet-shadows-pbr.png');
  const pxMSh = await analyzePngColors(evalJs, b64ShOn);
  const shDiff = await evalJs(`(async () => {
    const load = async (b64) => { const im = new Image(); im.src = 'data:image/png;base64,' + b64; await im.decode(); return im; };
    const [a, b] = await Promise.all([load('${b64ShOff}'), load('${b64ShOn}')]);
    const c = document.createElement('canvas'); c.width = a.width; c.height = a.height;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(a, 0, 0); const da = ctx.getImageData(0, 0, c.width, c.height).data;
    ctx.drawImage(b, 0, 0); const db = ctx.getImageData(0, 0, c.width, c.height).data;
    let darkened = 0;
    for (let i = 0; i < da.length; i += 4) {
      const la = da[i] + da[i + 1] + da[i + 2], lb = db[i] + db[i + 1] + db[i + 2];
      if (la - lb > 60) darkened++;
    }
    return { darkened };
  })()`);
  console.log(`  [Test 12A Meshlet Shadows + PBR]  redPx=${pxMSh.redPx}  bluePx=${pxMSh.bluePx}  shadowDarkenedPx=${shDiff.darkened}`);
  if (pxMSh.redPx < 1500 || pxMSh.bluePx < 1500 || shDiff.darkened < 2500) {
    throw new Error(`Meshlet Shadows + PBR failed check: red=${pxMSh.redPx}, blue=${pxMSh.bluePx}, shadowDarkened=${shDiff.darkened}`);
  }

  // 12B. Nanite Meshlet Toggleable GPU Hi-Z Occlusion Culling
  const hizRes = await evalJs(`window.__testHiZ()`);
  console.log(`  [Test 12B Meshlet GPU Hi-Z Cull]  HiZ_OFF: vis=${hizRes.off.visibleClusters}  HiZ_ON: vis=${hizRes.on.visibleClusters}  occluded=${hizRes.on.culledOcclusion}`);
  if (!(hizRes.off.visibleClusters > 0) || !(hizRes.on.culledOcclusion > 20) || !(hizRes.on.visibleClusters < hizRes.off.visibleClusters * 0.4)) {
    throw new Error(`Meshlet GPU Hi-Z Occlusion Culling failed: off=${JSON.stringify(hizRes.off)}, on=${JSON.stringify(hizRes.on)}`);
  }

  const expectedFallbackLogs = logs.filter((l) => l.includes('[Gelatin4 WebGL2] emissiveTexture'));
  const unexpectedLogs = logs.filter((l) => !l.includes('[Gelatin4 WebGL2] emissiveTexture'));
  console.log(`\n  Expected WebGL2 Fallback Warnings: ${expectedFallbackLogs.length}  |  Unexpected Errors & Warnings: ${unexpectedLogs.length}`);
  if (expectedFallbackLogs.length === 0) {
    console.error('Expected WebGL2 emissiveTexture fallback warning did not fire on Test 7B.');
    process.exitCode = 1;
  } else if (unexpectedLogs.length > 0) {
    console.error(unexpectedLogs);
    process.exitCode = 1;
  } else {
    console.log('  ALL 12 HARDWARE GPU PIXEL VERIFICATIONS (TESTS 1 - 12) PASSED!\n');
  }
} finally {
  try { await send('Browser.close'); } catch {}
  ws.close();
  proc.kill();
  server.close();
  await sleep(250);
  fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
