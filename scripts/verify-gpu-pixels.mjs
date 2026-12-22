#!/usr/bin/env node
// Real Hardware GPU Pixel Verification & Uncapped Frame-Rate Suite for Gelatin
// Runs live headless Chrome with WebGPU + WebGL 2 to prove on actual pixels:
//   1. Live `defineMaterial()` red/green procedural noise renders real RED and GREEN pixels on BOTH WebGPU & WebGL 2
//   2. `exportGLB` -> `loadGLB` -> GPU vertex skinning (`updateSkinMatrices`) + `geom.text3D` + `@gelatin/engine/fx` GPU particles
//   3. Uncapped RTX GPU headroom (`runGpuBenchmark(120)`) on Beacon Cove, Chronograph G4, and 100K Nebula
//   4. Scattered foliage live `defineMaterial()` red/blue 3D FBM on BOTH WebGPU & WebGL 2
//   5. Automatic GPU auto-instancing (400 separate rocks w/ 400 unique materials -> drawCalls < 20 + exact `pickAt`)
//   6. Forward+ 128 dynamic point & spot lights (`CLUSTER_LIGHTS_WGSL`) illuminating dark gallery floor & pillars
//   7. External PBR texture binding inside GLB 2.0 (embedded PNG baseColorTexture + emissiveTexture) on WebGPU & WebGL 2
//   8. Nanite GPU meshlet Cluster-LOD (`@gelatin/engine/meshlet`, 120K+ tris, Beauty + Cluster viz + clusters culled inside the chosen detail level)
//   9. HDRI light, 10. SSR + TAA, 11. compressed GLB, 12. meshlet shadows and Hi-Z, 13. VRAM ledger & compaction
//  14. Water + patterned lamp, 15. Clip planes + depth prepass, 16. Stencil + live effect retention,
//  17. Skin / SSSS + live effect retention, 18. Half-size planar mirror + clustered lamps,
//  19. Runtime AA switches (setMsaaCount / setTAA), 20. 600 small objects triggering auto GPU culling
//
//   --only 1A,2,7B   run some tests     --cpu   software rendering, a quarter of the picture size, without the three heavy meshlet tests
//   Expected failures live in scripts/verify-gpu-known.json: listed tests may fail, and the run fails if a listed test passes.

import fs from 'node:fs';
import path from 'node:path';
import { ROOT, flag, openChrome, option, serve } from './chrome.mjs';

const CPU = flag('--cpu');
const OUT_DIR = path.join(ROOT, 'dist', 'shots');
const [WIDTH, HEIGHT] = CPU ? [640, 360] : [1280, 720];

const VERIFY_HTML = `<!doctype html>
<html><head><meta charset="utf-8"><link rel="icon" href="data:,"><style>html,body,#vp{margin:0;width:100%;height:100%;overflow:hidden;background:#05080f;}</style></head>
<body><div id="vp"></div>
<script type="module">
import {
  mountViewer, createScene, defineMaterial, geom, ENVIRONMENT_PRESETS,
  packCompactScatterFlat, encodePNG, createPRNG,
} from '/src/index.mjs';
import { WebGpuCinemaRenderer } from '/src/gpu/index.mjs';
import { encodeHDR } from '/src/gpu/hdri.mjs';
import { loadGLB, exportGLB } from '/src/gltf/index.mjs';
import { encodeKTX2RGBA8, encodeMeshoptVertexBuffer, encodeMeshoptIndexBuffer } from '/test/helpers/compress.mjs';
import { createSkeleton, createAnimationMixer } from '/src/anim/index.mjs';
import { createArticulatedRigFixture } from '/test/helpers/rig.mjs';
import { createParticleSystem } from '/src/fx/index.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '/src/meshlet/index.mjs';
import { createHighPolyMeshletDemoMesh } from '/test/helpers/dense-mesh.mjs';
import { createBeaconCoveShowcase } from '/examples/beacon-cove.mjs';
import { createChronographWatchShowcase } from '/examples/chronograph-watch.mjs';
import { createComputeNebulaShowcase } from '/examples/compute-nebula.mjs';
import { frameCounter } from '/scripts/frames.mjs';

const counter = frameCounter();

const vp = document.getElementById('vp');
let activeViewer = null;
let activeCleanup = null;

function disposeActive() {
  if (activeCleanup) { activeCleanup(); activeCleanup = null; }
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
      bloomStrength: 0.08,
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
    const goldMat = srcScene.addMaterial({ id: 'rig_gold', color: [0.92, 0.72, 0.32], metallic: 0.92, roughness: 0.22 });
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

    const titleMesh = geom.text3D('GELATIN', { size: 0.34, depth: 0.08, bevel: 0.012, align: 'center' });
    const cyanMat = loaded.scene.addMaterial({
      id: 'title_cyan', color: [0.22, 0.86, 1.0], metallic: 0.85, roughness: 0.2,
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

    const skel = createSkeleton(rig.skeleton.joints);
    const mixer = createAnimationMixer(skel);
    mixer.addClip(rig.waveClip);
    mixer.play(rig.waveClip.name);

    const f0 = mixer.update(0.0);
    activeViewer.updateSkinMatrices(0, f0.jointMatrices);
    for (let i = 0; i < 5; i++) await raf();

    // The arm and the sparks are shown one after the other, so that neither can pass for the other.
    window.__showSparks = async () => {
      const fx = createParticleSystem(activeViewer, { preset: 'sparks', count: 2048, origin: [0, 0.4, 0] });
      fx.burst(0.8);
      for (let i = 0; i < 6; i++) await raf();
    };
    window.__advanceSkin = async () => {
      const f1 = mixer.update(0.65);
      activeViewer.updateSkinMatrices(0, f1.jointMatrices);
      for (let i = 0; i < 6; i++) await raf();
      return { glbBytes: glbBytes.byteLength, skins: loaded.skins.length, anims: loaded.animations.length };
    };
    return { backend: activeViewer.backend, glbBytes: glbBytes.byteLength };
  },

  // Test 3 — Uncapped GPU Headroom Benchmarks + Proof Stills on all 3 Flagship Showcases
  async benchShowcase(name, frames) {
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
      onTick(dt, t, handle) { sc?.onTick?.(dt, t, handle); },
    });
    if (typeof sc.attachToViewer === 'function') await sc.attachToViewer(activeViewer);
    else await activeViewer.setScene(sc.scene, { autoFrame: false });
    activeViewer.setCamera(sc.camera, { immediate: true });

    for (let i = 0; i < 12; i++) await raf();
    const before = counter.sent;
    const bench = await activeViewer.runGpuBenchmark(frames);
    const framesSent = counter.sent - before;
    for (let i = 0; i < 4; i++) await raf();
    // The same view with the showcase taken out: the picture has to come from the showcase, not from the sky.
    window.__emptyShowcase = async () => {
      const { environment } = sc.scene;
      sc = null; // stops its onTick, which moves objects that are about to go
      activeViewer.clearCustomPasses();
      await activeViewer.setScene({ environment, objects: [] }, { autoFrame: false });
      for (let i = 0; i < 4; i++) await raf();
    };
    return {
      name,
      frames: bench.frames,
      framesSent,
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
      color: [0.95, 0.35, 0.2],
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
        color: [0.18 + (i % 13) * 0.06, 0.22 + ((i * 7) % 11) * 0.06, 0.26 + ((i * 11) % 9) * 0.07],
        roughness: 0.2 + (i % 10) * 0.07,
        metallic: (i % 5) * 0.2,
      }, { pos: [x, y, z], rot: [rng.range(0, 3), rng.range(0, 6), 0], scale: [0.65, 0.55, 0.65] });
    }

    renderer.setScene(scene);
    const cam = { eye: [0, 0.65, 2.8], target: [0, 0, 0], fov: 48, near: 0.05, far: 200 };
    for (let i = 0; i < 5; i++) counter.draw(() => renderer.render(cam, i / 60, { force: true }));
    await renderer.device.queue.onSubmittedWorkDone();
    await raf();

    const tel = renderer.getTelemetry();
    const pick = await renderer.pickAt(640, 360);
    return {
      backend: 'webgpu',
      objects: scene.objects.length,
      materials: scene.materials.length,
      drawCalls: tel.drawCalls,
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
    });

    const floorMat = scene.addMaterial({
      id: 'gallery_floor',
      color: [0.85, 0.85, 0.85],
      roughness: 0.42,
      metallic: 0.30,
    });
    const pillarMat = scene.addMaterial({
      id: 'gallery_pillar',
      color: [0.88, 0.88, 0.90],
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
      color: [1.0, 1.0, 1.0],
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

  // Test 7B dark-room emissiveTexture verification: proves WebGL 2 natively renders GLB emissiveTexture with all lights off.
  async testGlbEmissiveOnly(backend) {
    disposeActive();
    const emissivePng = makeCheckerPng(64, 4, [24, 240, 48, 255], [16, 180, 32, 255]);
    const srcScene = createScene({ ...ENVIRONMENT_PRESETS.studio, sunIntensity: 0, ambientIntensity: 0, bloomStrength: 0, skyZenith: [0, 0, 0], skyHorizon: [0, 0, 0], groundColor: [0, 0, 0] });
    srcScene.textures = [{ name: 'emissive_green', mimeType: 'image/png', bytes: emissivePng }];
    const texMat = srcScene.addMaterial({
      id: 'emissive_only_mat',
      color: [0, 0, 0],
      roughness: 0.9,
      metallic: 0.0,
      emissive: [1, 1, 1],
      emissiveIntensity: 1.0,
      emissiveTexture: { index: 0 },
    });
    srcScene.add('emissive_panel', geom.bevelBox(2.2, 2.2, 0.35, 0.04), texMat, { pos: [0, 0, 0] });
    const glbBytes = exportGLB(srcScene);
    const loaded = await loadGLB(glbBytes);
    loaded.scene.environment = {
      ...ENVIRONMENT_PRESETS.studio,
      sunIntensity: 0, ambientIntensity: 0, bloomStrength: 0, exposure: 1.0,
      skyZenith: [0, 0, 0], skyHorizon: [0, 0, 0], groundColor: [0, 0, 0],
    };
    activeViewer = await mountViewer(vp, loaded.scene, {
      preferredBackend: backend, strictBackend: true, quality: 'cinema', continuous: true, autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 0.15, 3.6], target: [0, 0, 0], fovDeg: 44 }, { immediate: true });
    await activeViewer.whenTexturesReady();
    for (let i = 0; i < 8; i++) await raf();
    return { backend: activeViewer.backend, glbBytes: glbBytes.byteLength };
  },

  // Test 8 — Nanite GPU Meshlet Cluster-LOD (120K+ tris, Beauty + Cluster viz + readStats)
  async testMeshletNanite() {
    disposeActive();
    const mesh = createHighPolyMeshletDemoMesh({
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
      materials: [{ color: [0.85, 0.66, 0.34], metallic: 0.88, roughness: 0.24, edgeWear: 0.36, cavityDarken: 0.62 }],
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
    const mChrome = sc.addMaterial({ color: [0.95, 0.95, 0.95], metallic: 1.0, roughness: 0.04 });
    const mMatte = sc.addMaterial({ color: [0.85, 0.85, 0.85], metallic: 0.0, roughness: 0.85 });
    sc.add('chrome_sphere', geom.sphere(1.15, 40, 28), mChrome, { pos: [-1.35, 0, 0] });
    sc.add('matte_sphere', geom.sphere(1.15, 40, 28), mMatte, { pos: [1.35, 0, 0] });
    activeViewer = await mountViewer(vp, sc, { preferredBackend: 'webgpu', strictBackend: true, quality: 'cinema', continuous: true, autoFrame: false });
    activeViewer.setCamera({ eye: [0, 0.2, 5.0], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await activeViewer.setHDRI(hdrBytes, { intensity: 1.15, background: true });
    for (let i = 0; i < 6; i++) await raf();
    return { hdrBytes: hdrBytes.byteLength };
  },
  hdriActive: () => activeViewer.getTelemetry().hdri === true,

  // Test 10: Screen-Space Reflections (SSR) + Temporal Anti-Aliasing (TAA)
  async testSsrAndTaa() {
    disposeActive();
    const sc = createScene({
      preset: 'studio', sunIntensity: 0.15, ambientIntensity: 0.08, bloomStrength: 0.0, exposure: 1.0, shadowStrength: 0.0,
      softboxes: [{ dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }],
    });
    const mFloor = sc.addMaterial({ color: [0.06, 0.07, 0.09], metallic: 0.95, roughness: 0.04 });
    const mGlow = sc.addMaterial({ color: [1.0, 0.08, 0.06], roughness: 0.2, emissive: [1.0, 0.06, 0.05], emissiveIntensity: 3.5 });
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
    const mFloor = sc.addMaterial({ color: [0.92, 0.92, 0.92], roughness: 0.85 });
    const mChecker = sc.addMaterial({
      color: [1, 1, 1], roughness: 0.45, metallic: 0.05, uvScale: 2.0,
      baseColorTexture: { rgba, width: s, height: s, srgb: true },
    });
    sc.add('white_floor', geom.bevelBox(14, 0.2, 14, 0.01, 1), mFloor, { pos: [0, -1.6, 0], castShadow: false });

    const mesh = createHighPolyMeshletDemoMesh({ segmentsU: 96, segmentsV: 24 });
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
      const mWall = wallSc.addMaterial({ color: [0.22, 0.24, 0.28], roughness: 0.7 });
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

  // Test 13: Device-Level WebGPU VRAM Ledger, Cold-Boot Ceiling & Slab Compaction Canary
  async testVramLedgerAndCompaction() {
    disposeActive();
    const sc = createScene({ preset: 'studio', sunIntensity: 2.2, ambientIntensity: 0.7, bloomStrength: 0.0 });
    const mBase = sc.addMaterial({ color: '#3b82f6', roughness: 0.4 });
    sc.add('base_ball', geom.sphere(0.6, 24, 16), mBase, { pos: [0, 0.6, 0] });
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, trackVram: true,
      continuous: true, autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 1.2, 3.2], target: [0, 0.6, 0], fovDeg: 45 }, { immediate: true });
    for (let i = 0; i < 4; i++) await raf();
    const bootLedger = activeViewer.getTelemetry().vramLedger;

    // Add a large ~12+ MB mesh ("heavy room"), render, then remove it to trigger auto-compaction
    const heavyMesh = geom.sphere(1.0, 260, 260);
    activeViewer.add({ id: 'heavy_room', mesh: heavyMesh, material: { id: 'room_mat', color: '#e11d48', roughness: 0.5 }, pos: [3.5, 1, 0] });
    for (let i = 0; i < 3; i++) await raf();
    const peakLedger = activeViewer.getTelemetry().vramLedger;

    activeViewer.remove('heavy_room');
    const explicit = activeViewer.compactMemory();
    for (let i = 0; i < 4; i++) await raf();
    const afterLedger = activeViewer.getTelemetry().vramLedger;
    return { bootLedger, peakLedger, afterLedger, explicit };
  },

  // Test 14: Water with a patterned (cookie) lamp (Stage 1 item 1.1)
  async testWaterWithPatternedLamp() {
    disposeActive();
    const size = 32, rgba = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const o = (y * size + x) * 4, left = x < (size >> 1);
      rgba[o] = left ? 255 : 20; rgba[o + 1] = left ? 20 : 255; rgba[o + 2] = left ? 20 : 40; rgba[o + 3] = 255;
    }
    const sc = createScene({
      preset: 'studio', sunIntensity: 0.15, ambientIntensity: 0.12, bloomStrength: 0.0,
      exposure: 1.1, shadowStrength: 0.0,
      softboxes: [{ dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }],
    });
    const mWater = sc.addMaterial({ id: 'verify_water', layer: 'water', color: [0.06, 0.32, 0.72], roughness: 0.12 });
    const mBed = sc.addMaterial({ id: 'verify_pool_bed', color: [0.1, 0.35, 0.85], roughness: 0.8, emissive: [0.04, 0.18, 0.65], emissiveIntensity: 0.55 });
    const mWall = sc.addMaterial({ id: 'verify_cookie_wall', color: [0.92, 0.92, 0.92], roughness: 0.75 });
    sc.add('water_plane', geom.plane(12, 8, 8, 8), mWater, { pos: [0, 0, 0], castShadow: false });
    sc.add('pool_bed', geom.plane(12, 8, 2, 2), mBed, { pos: [0, -0.7, 0], castShadow: false });
    sc.add('cookie_wall', geom.bevelBox(10, 4.4, 0.3, 0.02, 1), mWall, { pos: [0, 2.0, -2.5], castShadow: false });
    sc.addLight({
      type: 'spot', pos: [0, 2.0, 2.2], dir: [0, -0.05, -1], outerCone: 0.85, innerCone: 0.65,
      color: [1, 1, 1], intensity: 95, range: 12,
      cookie: { width: size, height: size, rgba }, cookieIntensity: 1.0,
    });
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'cinema',
      ssao: false, ssgi: false, shadows: false, continuous: true, autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 2.0, 5.2], target: [0, 0.7, -1.5], fovDeg: 48 }, { immediate: true });
    await activeViewer.whenReady();
    for (let i = 0; i < 8; i++) await raf();
    return { backend: activeViewer.backend };
  },

  // Test 15: Clip planes + layer-masked hidden blocker under >8 lamps depth prepass (Stage 1 item 1.6)
  async testClipPlanesDepthPrepass() {
    disposeActive();
    const sc = createScene({
      preset: 'studio', sunIntensity: 0.4, ambientIntensity: 0.3, bloomStrength: 0.0,
      exposure: 1.05, shadowStrength: 0.0,
    });
    for (let i = 0; i < 10; i++) {
      sc.addLight({ type: 'point', pos: [(i - 4.5) * 0.8, 2.2, 3.0], color: [1, 1, 1], intensity: 1.5, range: 6.0 });
    }
    const mClipBlue = sc.addMaterial({
      id: 'clipped_front_blue', color: [0.1, 0.28, 1.0], roughness: 0.45,
      emissive: [0.06, 0.18, 0.8], emissiveIntensity: 0.65,
      clipPlanes: [[0, -1, 0, 0]],
    });
    const mRedBack = sc.addMaterial({
      id: 'behind_clip_red', color: [1.0, 0.08, 0.08], roughness: 0.4,
      emissive: [0.95, 0.05, 0.05], emissiveIntensity: 0.85,
    });
    const mHidden = sc.addMaterial({ id: 'hidden_layer2_blocker', color: [0.4, 0.4, 0.4], roughness: 0.5 });
    const mGreenBack = sc.addMaterial({
      id: 'behind_hidden_green', color: [0.08, 1.0, 0.16], roughness: 0.4,
      emissive: [0.05, 0.9, 0.12], emissiveIntensity: 0.85,
    });
    sc.add('clipped_wall', geom.bevelBox(2.2, 2.4, 0.25, 0.02, 1), mClipBlue, { pos: [-1.35, 0, 0.8], castShadow: false });
    sc.add('red_behind_clip', geom.bevelBox(2.0, 1.2, 0.25, 0.02, 1), mRedBack, { pos: [-1.35, 0.65, -0.6], castShadow: false });
    sc.add('hidden_blocker', geom.bevelBox(2.2, 2.4, 0.25, 0.02, 1), mHidden, { pos: [1.35, 0, 0.8], layerMask: 2, castShadow: false });
    sc.add('green_behind_hidden', geom.bevelBox(2.0, 2.2, 0.25, 0.02, 1), mGreenBack, { pos: [1.35, 0, -0.6], castShadow: false });
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'cinema',
      msaa: 4, ssao: true, ssgi: false, shadows: false, continuous: true, autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 0.1, 4.8], target: [0, 0, 0], fovDeg: 46 }, { immediate: true });
    await activeViewer.whenReady();
    for (let i = 0; i < 8; i++) await raf();
    return { backend: activeViewer.backend, lightCount: sc.lights.length };
  },

  // Test 16: Stencil portal + live effect retention across first stencil material (Stage 1 item 1.2)
  async testStencilAndLiveEffect() {
    disposeActive();
    const sc = createScene({
      preset: 'studio', sunElevation: 55, sunAzimuth: 20, sunIntensity: 2.2, ambientIntensity: 0.4,
      exposure: 1.05, bloomStrength: 0.0, shadowStrength: 0.0,
    });
    const mFloor = sc.addMaterial({ id: 'stencil_floor', color: [0.35, 0.35, 0.38], roughness: 0.7 });
    sc.add('floor', geom.bevelBox(10, 0.2, 8, 0.01, 1), mFloor, { pos: [0, -0.1, 0], castShadow: false });
    sc.addDecal({ id: 'stencil_keep_decal', pos: [-1.8, 0.0, 0.0], halfExtents: [1.3, 0.5, 1.3], color: [1.0, 0.04, 0.04], opacity: 0.95 });
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 4, ssao: false, ssgi: false, shadows: false, continuous: true, autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 4.2, 5.2], target: [0, 0.0, 0], fovDeg: 46 }, { immediate: true });
    await activeViewer.whenReady();
    for (let i = 0; i < 6; i++) await raf();
    window.__addStencilPortal = async () => {
      activeViewer.add({
        id: 'stencil_mask',
        mesh: geom.bevelBox(1.1, 1.1, 0.1, 0.01, 1),
        material: {
          id: 'stencil_mask_mat', color: [1, 1, 1], colorWrite: false, depthWrite: false,
          stencil: { compare: 'always', passOp: 'replace', writeMask: 1, reference: 1 },
        },
        pos: [1.7, 0.9, 0.4], renderOrder: 1, castShadow: false,
      });
      activeViewer.add({
        id: 'stencil_fill',
        mesh: geom.bevelBox(3.0, 3.0, 0.1, 0.01, 1),
        material: {
          id: 'stencil_fill_mat', color: [0.06, 1.0, 0.16], emissive: [0.04, 0.9, 0.12], emissiveIntensity: 0.85,
          stencil: { compare: 'equal', readMask: 1, writeMask: 0, reference: 1 },
        },
        pos: [1.7, 0.9, -0.2], renderOrder: 2, castShadow: false,
      });
      await activeViewer.whenReady();
      for (let i = 0; i < 8; i++) await raf();
      return { stencilActive: Boolean(activeViewer.renderer.stencilActive) };
    };
    activeCleanup = () => { window.__addStencilPortal = null; };
    return { backend: activeViewer.backend };
  },

  // Test 17: Skin / SSSS + live effect retention across first skin material (Stage 1 item 1.2)
  async testSkinSsssAndLiveEffect() {
    disposeActive();
    const sc = createScene({
      preset: 'studio', sunElevation: 45, sunAzimuth: 30, sunIntensity: 2.6, ambientIntensity: 0.45,
      exposure: 1.05, bloomStrength: 0.0, shadowStrength: 0.0,
    });
    const mFloor = sc.addMaterial({ id: 'skin_floor', color: [0.28, 0.28, 0.32], roughness: 0.7 });
    sc.add('floor', geom.bevelBox(10, 0.2, 8, 0.01, 1), mFloor, { pos: [0, -0.1, 0], castShadow: false });
    sc.addDecal({ id: 'skin_keep_decal', pos: [-1.8, 0.0, 0.0], halfExtents: [1.3, 0.5, 1.3], color: [0.06, 0.22, 1.0], opacity: 0.95 });
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'cinema',
      msaa: 4, ssao: true, ssgi: false, shadows: false, continuous: true, autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 3.6, 5.2], target: [0, 0.4, 0], fovDeg: 45 }, { immediate: true });
    await activeViewer.whenReady();
    for (let i = 0; i < 6; i++) await raf();
    window.__addSkinSubject = async () => {
      activeViewer.add({
        id: 'skin_head',
        mesh: geom.sphere(1.05, 48, 32),
        material: {
          id: 'skin_ssss_mat', color: [0.95, 0.32, 0.24], roughness: 0.42,
          sss: 0.85, ssss: true, ssssRadius: 0.03, ssssStrength: 0.95,
        },
        pos: [1.5, 1.05, 0.0], castShadow: false,
      });
      activeViewer.add({
        id: 'skin_visor',
        mesh: geom.bevelBox(1.5, 0.22, 0.16, 0.02, 1),
        material: { id: 'skin_visor_mat', color: [0.05, 0.05, 0.06], roughness: 0.3 },
        pos: [1.5, 1.1, 1.1], castShadow: false,
      });
      await activeViewer.whenReady();
      for (let i = 0; i < 8; i++) await raf();
      return { stencilActive: Boolean(activeViewer.renderer.stencilActive) };
    };
    activeCleanup = () => { window.__addSkinSubject = null; };
    return { backend: activeViewer.backend };
  },

  // Test 18: Half-size planar mirror with >8 lamps and refractive glass (Stage 1 item 1.7)
  async testPlanarMirrorHalfSize() {
    disposeActive();
    const sc = createScene({
      preset: 'night', sunIntensity: 0.0, ambientIntensity: 0.05,
      skyZenith: [0, 0, 0], skyHorizon: [0, 0, 0], groundColor: [0, 0, 0],
      fogDensity: 0.0, exposure: 1.15, bloomStrength: 0.0, shadowStrength: 0.0,
    });
    sc.add('dark_wall', geom.bevelBox(26, 16, 0.3, 0.02, 1), { id: 'mirror_dark_wall', color: [0.02, 0.02, 0.03], roughness: 0.9 }, { pos: [0, 1.5, 6.4], castShadow: false });
    // Saturated green panel behind a clear glass pane in the lower-right reflection quadrant:
    // at resolutionScale 0.5, fs_glass reads opaqueColor using half-size viewport over full-size coordinates and misses it.
    sc.add('green_behind_glass', geom.bevelBox(3.4, 2.4, 0.3, 0.02, 1), {
      id: 'mirror_green_target', color: [0.0, 0.0, 0.0], roughness: 0.5,
      emissive: [0.0, 1.0, 0.0], emissiveIntensity: 0.45,
    }, { pos: [2.2, 0.4, 5.6], castShadow: false });
    sc.add('clear_glass_pane', geom.bevelBox(3.6, 2.6, 0.08, 0.01, 1), {
      id: 'mirror_clear_glass', layer: 'glass', color: [1, 1, 1], roughness: 0.01, metallic: 0.0,
      transmission: 0.98, ior: 1.01, thickness: 0.02,
    }, { pos: [2.2, 0.4, 4.6], castShadow: false });
    sc.add('red_panel', geom.bevelBox(2.4, 2.2, 0.3, 0.02, 1), {
      id: 'mirror_red_target', color: [0.0, 0.0, 0.0], roughness: 0.5,
      emissive: [1.0, 0.0, 0.0], emissiveIntensity: 0.45,
    }, { pos: [-2.4, 2.2, 5.6], castShadow: false });
    for (let i = 0; i < 10; i++) {
      sc.addLight({ type: 'point', pos: [(i - 4.5) * 0.9, 2.6, 3.8], color: [1, 1, 1], intensity: 1.5, range: 6.0 });
    }
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: true, ssgi: false, shadows: false, continuous: true, autoFrame: false,
    });
    const mirror = await activeViewer.addPlanarMirror('verify_half_mirror', {
      pos: [0, 1.5, -1.5], normal: [0, 0, 1], size: [11, 6.5],
      resolutionScale: 0.5, roughness: 0.0, fresnel: 0.0, reflectivity: 1.0,
    });
    activeCleanup = () => { mirror?.dispose?.(); };
    activeViewer.setCamera({ eye: [0, 1.5, 2.6], target: [0, 1.5, -1.5], fovDeg: 52 }, { immediate: true });
    await activeViewer.whenReady();
    for (let i = 0; i < 8; i++) await raf();
    return { backend: activeViewer.backend, lightCount: sc.lights.length };
  },

  // Test 19: Runtime anti-aliasing changes (setMsaaCount / setTAA) preserve decals, cookies, and mirrors (Stage 1 item 1.2)
  async testRuntimeAaChanges() {
    disposeActive();
    const size = 16, rgba = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      const o = i * 4;
      rgba[o] = 10; rgba[o + 1] = 255; rgba[o + 2] = 25; rgba[o + 3] = 255;
    }
    const sc = createScene({
      preset: 'studio', sunElevation: 55, sunAzimuth: 20, sunIntensity: 1.1, ambientIntensity: 0.22,
      exposure: 1.08, bloomStrength: 0.0, shadowStrength: 0.0,
      softboxes: [{ dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }, { dir: [0, 1, 0], color: [0, 0, 0], intensity: 0, width: 0.1 }],
    });
    const mFloor = sc.addMaterial({ id: 'aa_floor', color: [0.22, 0.22, 0.25], roughness: 0.7 });
    const mWall = sc.addMaterial({ id: 'aa_wall', color: [0.42, 0.42, 0.45], roughness: 0.75 });
    const mBlue = sc.addMaterial({
      id: 'aa_blue_beacon', color: [0.0, 0.0, 0.0], roughness: 0.4,
      emissive: [0.0, 0.05, 1.0], emissiveIntensity: 0.55,
    });
    sc.add('floor', geom.bevelBox(12, 0.2, 10, 0.01, 1), mFloor, { pos: [0, -0.1, 0], castShadow: false });
    sc.add('back_wall', geom.bevelBox(12, 5, 0.25, 0.02, 1), mWall, { pos: [0, 2.4, -2.8], castShadow: false });
    // Placed behind the camera so blue pixels appear on screen ONLY via the planar mirror.
    sc.add('blue_beacon', geom.bevelBox(4.0, 3.4, 0.6, 0.04, 1), mBlue, { pos: [0, 1.6, 8.8], castShadow: false });
    sc.addDecal({ id: 'aa_red_decal', pos: [-2.4, 0.0, 0.6], halfExtents: [1.3, 0.5, 1.3], color: [1.0, 0.02, 0.02], opacity: 0.95 });
    sc.addLight({
      type: 'spot', pos: [2.4, 2.0, 1.5], dir: [0, -0.05, -1], outerCone: 0.7, innerCone: 0.5,
      color: [1, 1, 1], intensity: 85, range: 12,
      cookie: { width: size, height: size, rgba }, cookieIntensity: 1.0,
    });
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'cinema',
      msaa: 4, taa: false, ssao: false, ssgi: false, shadows: false, continuous: true, autoFrame: false,
    });
    const mirror = await activeViewer.addPlanarMirror('aa_mirror', {
      pos: [0, 1.6, -2.5], normal: [0, 0, 1], size: [2.6, 2.4],
      resolutionScale: 0.5, roughness: 0.0, fresnel: 0.0, reflectivity: 1.0,
    });
    activeViewer.setCamera({ eye: [0, 2.2, 6.2], target: [0, 1.2, -1.0], fovDeg: 48 }, { immediate: true });
    await activeViewer.whenReady();
    for (let i = 0; i < 8; i++) await raf();
    window.__switchAaToTaa = async () => {
      activeViewer.setMsaaCount(1);
      await activeViewer.setTAA(true);
      await activeViewer.whenReady();
      for (let i = 0; i < 8; i++) await raf();
      return { msaa: activeViewer.getMsaaCount(), taa: Boolean(activeViewer.getTelemetry().taa) };
    };
    window.__switchAaBackToMsaa4 = async () => {
      activeViewer.setMsaaCount(4);
      await activeViewer.whenReady();
      for (let i = 0; i < 8; i++) await raf();
      return { msaa: activeViewer.getMsaaCount(), taa: Boolean(activeViewer.getTelemetry().taa) };
    };
    activeCleanup = () => {
      window.__switchAaToTaa = null;
      window.__switchAaBackToMsaa4 = null;
      mirror?.dispose?.();
    };
    return { backend: activeViewer.backend, msaa: activeViewer.getMsaaCount() };
  },

  // Test 20: 600 small objects triggering automatic GPU culling with clip planes, skin, and stencil (Stage 1 item 1.4)
  async testAutoCull600Objects(isCpu = false) {
    disposeActive();
    const sc = createScene({
      preset: 'studio', sunElevation: 45, sunAzimuth: 25, sunIntensity: 2.2, ambientIntensity: 0.45,
      exposure: 1.05, bloomStrength: 0.0, shadowStrength: 0.0,
    });
    const mClipBlue = sc.addMaterial({
      id: 'cull600_blue_clip', color: [0.08, 0.25, 1.0], roughness: 0.45,
      emissive: [0.05, 0.16, 0.75], emissiveIntensity: 0.55,
      clipPlanes: [[0, -1, 0, 0]],
    });
    const mRedBack = sc.addMaterial({
      id: 'cull600_red_back', color: [1.0, 0.08, 0.08], roughness: 0.5,
      emissive: [0.95, 0.05, 0.05], emissiveIntensity: 0.85,
    });
    const mSkin = sc.addMaterial({
      id: 'cull600_skin', color: [0.9, 0.62, 0.5], roughness: 0.42,
      sss: 0.8, ssss: true, ssssRadius: 0.02, ssssStrength: 0.85,
    });
    const mStencilGreen = sc.addMaterial({
      id: 'cull600_stencil_green', color: [0.08, 1.0, 0.18], roughness: 0.35,
      emissive: [0.05, 0.88, 0.14], emissiveIntensity: 0.75,
      stencil: { compare: 'always', passOp: 'replace', writeMask: 2, reference: 2 },
    });
    // 20 distinct meshes x 30 instances = 600 small objects in 20 batches (>= 512 instances & >= 16 batches -> auto GPU culling)
    const meshes = [];
    for (let k = 0; k < 20; k++) meshes.push(geom.bevelBox(0.28 + k * 0.002, 0.28, 0.28, 0.02, 1));
    for (let i = 0; i < 600; i++) {
      const col = i % 30, row = Math.floor(i / 30);
      const x = (col - 14.5) * 0.32;
      const y = (row - 9.5) * 0.30;
      sc.add('small_' + i, meshes[i % 20], mClipBlue, { pos: [x, y, 0.4], castShadow: false });
    }
    sc.add('red_backdrop', geom.bevelBox(11, 3.2, 0.2, 0.01, 1), mRedBack, { pos: [0, 1.6, -0.6], castShadow: false });
    sc.add('skin_accent', geom.sphere(0.45, 24, 16), mSkin, { pos: [-1.8, -1.5, 1.6], castShadow: false });
    sc.add('stencil_accent', geom.bevelBox(0.9, 0.9, 0.4, 0.03, 1), mStencilGreen, { pos: [1.8, -1.5, 1.6], castShadow: false });
    activeViewer = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: true, autoFrame: false,
    });
    activeViewer.setCamera({ eye: [0, 0, 8.2], target: [0, 0, 0], fovDeg: 46 }, { immediate: true });
    await activeViewer.whenReady();
    // Wait for lazy InstanceCuller module + async GPU-culled pipeline compilation to settle and execute Pass 1 + Pass 2.
    for (let i = 0; i < 4; i++) await raf();
    const baseDraws = activeViewer.getTelemetry().drawCalls;
    const settleUntil = performance.now() + (isCpu ? 20000 : 8000);
    while (performance.now() < settleUntil) {
      await raf();
      if (baseDraws > 0 && activeViewer.getTelemetry().drawCalls > baseDraws + 10) break;
    }
    for (let i = 0; i < 6; i++) await raf();
    return { backend: activeViewer.backend, objects: sc.objects.length, batches: meshes.length, drawCalls: activeViewer.getTelemetry().drawCalls };
  },
};
window.__verifyReady = true;
</script></body></html>`;

const server = await serve({ pages: { '/__verify.html': VERIFY_HTML } });
let chrome; // a fresh one for every test, so that nothing of one test can reach the next
const evaluate = (code) => chrome.evaluate(code);
const snap = (filename) => chrome.screenshot(filename && path.join(OUT_DIR, filename));
/** Pixel counts below are for 1280x720. */
const px = (n) => Math.round((n * WIDTH * HEIGHT) / (1280 * 720));
const must = (ok, message) => { if (!ok) throw new Error(message); };

/** Reads base64 PNGs in the page and hands their pixels to `code`, a function body with `a` and `b`. */
const readPixels = (code, ...pngs) => evaluate(`(async () => {
  const [a, b] = await Promise.all(${JSON.stringify(pngs)}.map(async (png) => {
    const img = new Image(); img.src = 'data:image/png;base64,' + png; await img.decode();
    const c = new OffscreenCanvas(img.width, img.height).getContext('2d', { willReadFrequently: true });
    c.drawImage(img, 0, 0); return c.getImageData(0, 0, img.width, img.height).data;
  }));
  ${code}
})()`);
const colors = (png) => readPixels(`
  const n = { redPx: 0, greenPx: 0, bluePx: 0, colorfulPx: 0 }, hues = new Set();
  for (let i = 0; i < a.length; i += 4) {
    const r = a[i], g = a[i + 1], b = a[i + 2], mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    if (r > 130 && r > g + 45 && r > b + 45) n.redPx++;
    if (g > 130 && g > r + 40 && g > b + 35) n.greenPx++;
    if (b > 125 && b > r + 45 && b > g + 30) n.bluePx++;
    if (mx > 70 && mx - mn > 45) { n.colorfulPx++; hues.add(((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5)); }
  }
  return { ...n, distinctColors: hues.size };`, png);
const changed = (one, two) => readPixels(`let n = 0; for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]) > 24) n++; return n;`, one, two);
const darkened = (one, two) => readPixels(`let n = 0; for (let i = 0; i < a.length; i += 4) if (a[i] + a[i + 1] + a[i + 2] - b[i] - b[i + 1] - b[i + 2] > 60) n++; return n;`, one, two);
const redInLowerHalf = (png) => readPixels(`let n = 0; for (let i = a.length / 2; i < a.length; i += 4) if (a[i] > 90 && a[i] > a[i + 1] * 1.8 && a[i] > a[i + 2] * 1.8) n++; return n;`, png);

const verify = (name, ...args) => evaluate(`window.__verify.${name}(${args.map((x) => JSON.stringify(x)).join(', ')})`);
/** One picture that must hold enough pixels of two or three colours. */
async function colorTest(name, args, file, least) {
  await verify(name, ...args);
  const c = await colors(await snap(file));
  for (const [k, n] of Object.entries(least)) must(c[k] >= px(n), `${k} is ${c[k]}, expected at least ${px(n)}`);
  return Object.keys(least).map((k) => `${k}=${c[k]}`).join('  ');
}

const noise = { redPx: 1000, greenPx: 1000 }, grass = { redPx: 800, bluePx: 800 }, checker = { redPx: 2000, bluePx: 2000 };
/** [number, what, run]: run throws when the test fails and returns a line for the log. */
const TESTS = [
  ['1A', 'WebGPU defineMaterial', () => colorTest('testCustomMaterial', ['webgpu'], 'verify-custom-material-webgpu.png', noise)],
  ['1B', 'WebGL2 defineMaterial', () => colorTest('testCustomMaterial', ['webgl2'], 'verify-custom-material-webgl2.png', noise)],
  ['2', 'GLB + skin + text3D + particles', async () => {
    await verify('testGlbSkinnedAndText');
    const rest = await snap('verify-glb-skinned-t0.png'), still = await changed(rest, await snap());
    const meta = await evaluate('window.__advanceSkin()');
    const moved = await snap('verify-glb-skinned-t1.png'), deformed = await changed(rest, moved);
    must(deformed >= px(500) && deformed > still * 4, `skinning moved ${deformed} pixels, and ${still} change when nothing moves`);
    await evaluate('window.__showSparks()');
    const sparks = await changed(moved, await snap('verify-particles.png'));
    must(sparks >= px(60) && sparks > still * 4, `the particles changed ${sparks} pixels, and ${still} change without them`);
    return `glb=${meta.glbBytes} B  skins=${meta.skins}  anims=${meta.anims}  deformedPx=${deformed}  particlePx=${sparks}  stillPx=${still}`;
  }],
  ...[['beacon-cove', 'beacon-cove-golden.png'], ['chronograph-watch', 'chronograph-watch.png'], ['compute-nebula', 'compute-nebula-100k.png']].map(([name, file], i) => [`3${'ABC'[i]}`, name, async () => {
    const frames = CPU ? 2 : 120, b = await verify('benchShowcase', name, frames), full = await snap(file);
    must(b.frames === frames && b.framesSent >= frames, `the speed is for ${frames} frames, but ${b.framesSent} were sent to the graphics card`);
    await evaluate('window.__emptyShowcase()');
    const shown = await changed(full, await snap());
    must(shown >= px(40000), `taking the showcase away changes ${shown} pixels, expected at least ${px(40000)}`);
    return `${b.wallMsPerFrame.toFixed(2)} ms/frame (${b.uncappedFps} uncapped FPS over ${b.framesSent} frames)  showcasePx=${shown}`;
  }]),
  ['4A', 'WebGPU scatter field', () => colorTest('testScatterCustomMaterial', ['webgpu'], 'verify-scatter-material-webgpu.png', grass)],
  ['4B', 'WebGL2 scatter field', () => colorTest('testScatterCustomMaterial', ['webgl2'], null, grass)],
  ['5', 'GPU auto-instancing', async () => {
    const a = await verify('testAutoInstancingAndPick');
    must(a.drawCalls < 20, `${a.objects} objects took ${a.drawCalls} draw calls, expected fewer than 20`);
    must(a.pick?.hit && a.pick.objectId === 'rock_0' && a.pick.objectIndex === 0, `pickAt found ${JSON.stringify(a.pick)}`);
    return `objs=${a.objects}  mats=${a.materials}  drawCalls=${a.drawCalls}  pick=${a.pick.objectId}#${a.pick.objectIndex}`;
  }],
  ['6', 'Forward+ 128 lights', () => colorTest('testClustered128Lights', [], 'verify-clustered-128lights.png', { redPx: 1500, greenPx: 1500, bluePx: 1500 })],
  ['7A', 'WebGPU GLB textures', () => colorTest('testGlbExternalTextures', ['webgpu'], 'verify-glb-textures-webgpu.png', checker)],
  ['7B', 'WebGL2 GLB textures', async () => {
    const line = await colorTest('testGlbExternalTextures', ['webgl2'], 'verify-glb-textures-webgl2.png', checker);
    must(!chrome.logs.some((l) => l.text.includes(`${FALLBACK} "emissiveTexture"`)), 'WebGL 2 unexpectedly warned that emissiveTexture is unsupported');
    const emLine = await colorTest('testGlbEmissiveOnly', ['webgl2'], null, { greenPx: 2000 });
    return `${line}  emissive(${emLine})`;
  }],
  ['8', 'Nanite GPU meshlets', async () => {
    const m = await verify('testMeshletNanite');
    await snap('verify-meshlet-beauty.png');
    const st = await evaluate(`window.__setMeshletViz('clusters')`), c = await colors(await snap('verify-meshlet-clusters.png'));
    // Clusters of the detail levels that were not chosen are never candidates, so they do not count as culled.
    const culled = st.culledFrustum + st.culledCone + st.culledOcclusion, share = (100 * culled) / (culled + st.visibleClusters);
    must(st.visibleClusters > 0 && share > 10, `${culled} of ${culled + st.visibleClusters} clusters of the chosen detail level were culled, expected more than 10%`);
    must(c.colorfulPx >= px(4000) && c.distinctColors >= 20, `cluster picture: colorfulPx=${c.colorfulPx}, distinctColors=${c.distinctColors}`);
    return `srcTris=${m.sourceTriangles}  visClusters=${st.visibleClusters}  culled=${share.toFixed(1)}%  colorfulPx=${c.colorfulPx}  distinctCols=${c.distinctColors}`;
  }],
  ['9', 'HDRI RGBE PMREM IBL', async () => {
    const line = await colorTest('testHdriIbl', [], 'verify-hdri-ibl.png', { redPx: 4000, bluePx: 4000 });
    must(await evaluate('window.__verify.hdriActive()'), 'the renderer does not report an HDRI');
    return line;
  }],
  ['10', 'SSR + TAA', async () => {
    await verify('testSsrAndTaa');
    const off = await redInLowerHalf(await snap()), state = await evaluate('window.__enableSsrTaa()'), on = await redInLowerHalf(await snap('verify-ssr-taa.png'));
    must(state.ssr && state.taa && on >= off + px(2000), `ssr=${state.ssr}, taa=${state.taa}, red pixels on the floor: ${off} without and ${on} with reflections`);
    return `floorRedOff=${off}  floorRedSSR=${on}`;
  }],
  ['11', 'KTX2 + meshopt + quantized GLB', () => colorTest('testCompressedKtx2MeshoptGlb', [], 'verify-ktx2-meshopt.png', checker)],
  ['12A', 'Meshlet shadows + PBR', async () => {
    await verify('testMeshletShadowsPbrAndHiZ');
    const off = await snap(); await evaluate('window.__meshletCastOn()');
    const on = await snap('verify-meshlet-shadows-pbr.png'), c = await colors(on), dark = await darkened(off, on);
    must(c.redPx >= px(1500) && c.bluePx >= px(1500) && dark >= px(2500), `red=${c.redPx}, blue=${c.bluePx}, darkened by shadow=${dark}`);
    return `redPx=${c.redPx}  bluePx=${c.bluePx}  shadowDarkenedPx=${dark}`;
  }],
  ['12B', 'Meshlet Hi-Z culling', async () => {
    await verify('testMeshletShadowsPbrAndHiZ');
    const { off, on } = await evaluate('window.__testHiZ()');
    must(off.visibleClusters > 0 && on.culledOcclusion > 20 && on.visibleClusters < off.visibleClusters * 0.4, `off=${JSON.stringify(off)}, on=${JSON.stringify(on)}`);
    return `HiZ_OFF: vis=${off.visibleClusters}  HiZ_ON: vis=${on.visibleClusters}  occluded=${on.culledOcclusion}`;
  }],
  ['13', 'VRAM ledger & slab compaction', async () => {
    const { bootLedger, peakLedger, afterLedger } = await verify('testVramLedgerAndCompaction');
    must(bootLedger && bootLedger.liveMB > 0 && bootLedger.liveMB < 64, `cold boot VRAM=${bootLedger?.liveMB} MB (budget < 64 MB)`);
    must(peakLedger.buffersMB >= bootLedger.buffersMB + 4.0, `heavy room did not raise buffersMB: boot=${bootLedger.buffersMB} peak=${peakLedger.buffersMB}`);
    must(afterLedger.buffersMB <= bootLedger.buffersMB + 1.5, `VRAM slab did not shrink after remove+compact: boot=${bootLedger.buffersMB} peak=${peakLedger.buffersMB} after=${afterLedger.buffersMB}`);
    return `boot=${bootLedger.liveMB}MB(buf ${bootLedger.buffersMB}MB)  peakBuf=${peakLedger.buffersMB}MB  afterBuf=${afterLedger.buffersMB}MB`;
  }],
  ['14', 'Water + patterned lamp', () => colorTest('testWaterWithPatternedLamp', [], 'verify-water-cookie.png', { redPx: 1500, greenPx: 1500, bluePx: 1500 })],
  ['15', 'Clip planes + depth prepass', () => colorTest('testClipPlanesDepthPrepass', [], 'verify-clip-planes.png', { redPx: 2000, greenPx: 2000, bluePx: 2000 })],
  ['16', 'Stencil + live effect', async () => {
    await verify('testStencilAndLiveEffect');
    const before = await colors(await snap());
    must(before.redPx >= px(2500), `before stencil: red decal redPx=${before.redPx}, expected at least ${px(2500)}`);
    const meta = await evaluate('window.__addStencilPortal()');
    const after = await colors(await snap('verify-stencil.png'));
    must(meta.stencilActive, 'stencilActive did not become true after adding stencil material');
    must(after.greenPx >= px(1500) && after.greenPx < px(45000), `stencil portal greenPx=${after.greenPx}, expected in [${px(1500)}, ${px(45000)})`);
    must(after.redPx >= px(2500) && after.redPx >= before.redPx * 0.6, `red decal lost after first stencil material: before=${before.redPx}, after=${after.redPx}`);
    return `redBefore=${before.redPx}  redAfter=${after.redPx}  portalGreen=${after.greenPx}`;
  }],
  ['17', 'Skin / SSSS + live effect', async () => {
    await verify('testSkinSsssAndLiveEffect');
    const before = await colors(await snap());
    must(before.bluePx >= px(2500), `before skin: blue decal bluePx=${before.bluePx}, expected at least ${px(2500)}`);
    const meta = await evaluate('window.__addSkinSubject()');
    const after = await colors(await snap('verify-skin-ssss.png'));
    must(meta.stencilActive, 'stencilActive did not become true after adding ssss material');
    must(after.redPx >= px(3000), `skin sphere redPx=${after.redPx}, expected at least ${px(3000)}`);
    must(after.bluePx >= px(2500) && after.bluePx >= before.bluePx * 0.6, `blue decal lost after first skin material: before=${before.bluePx}, after=${after.bluePx}`);
    return `blueBefore=${before.bluePx}  blueAfter=${after.bluePx}  skinRed=${after.redPx}`;
  }],
  ['18', 'Planar mirror half-size + glass', () => colorTest('testPlanarMirrorHalfSize', [], 'verify-planar-mirror.png', { redPx: 10000, greenPx: 10000 })],
  ['19', 'Runtime AA switch (MSAA/TAA)', async () => {
    await verify('testRuntimeAaChanges');
    const b0 = await colors(await snap());
    must(b0.redPx >= px(1500) && b0.greenPx >= px(1500) && b0.bluePx >= px(1000), `before AA switch: red=${b0.redPx}, green=${b0.greenPx}, blue=${b0.bluePx}`);
    const s1 = await evaluate('window.__switchAaToTaa()');
    const b1 = await colors(await snap('verify-aa-switch.png'));
    must(s1.msaa === 1 && s1.taa, `expected msaa=1, taa=true after switch, got ${JSON.stringify(s1)}`);
    must(b1.redPx >= px(1500) && b1.greenPx >= px(1500) && b1.bluePx >= px(1000), `after setMsaaCount(1)+setTAA(true): red=${b1.redPx}, green=${b1.greenPx}, blue=${b1.bluePx}`);
    const s2 = await evaluate('window.__switchAaBackToMsaa4()');
    const b2 = await colors(await snap());
    must(s2.msaa === 4 && !s2.taa, `expected msaa=4, taa=false after switch back, got ${JSON.stringify(s2)}`);
    must(b2.redPx >= px(1500) && b2.greenPx >= px(1500) && b2.bluePx >= px(1000), `after setMsaaCount(4): red=${b2.redPx}, green=${b2.greenPx}, blue=${b2.bluePx}`);
    return `msaa4=(r${b0.redPx},g${b0.greenPx},b${b0.bluePx})  taa=(r${b1.redPx},g${b1.greenPx},b${b1.bluePx})  back4=(r${b2.redPx},g${b2.greenPx},b${b2.bluePx})`;
  }],
  ['20', '600 objects auto GPU culling', async () => {
    const meta = await verify('testAutoCull600Objects', CPU);
    const c = await colors(await snap('verify-600-auto-cull.png'));
    must(c.redPx >= px(3000) && c.bluePx >= px(3000) && c.greenPx >= px(500), `600-object cull pixels: red=${c.redPx}, blue=${c.bluePx}, green=${c.greenPx}`);
    return `objs=${meta.objects}  batches=${meta.batches}  drawCalls=${meta.drawCalls}  redPx=${c.redPx}  bluePx=${c.bluePx}  greenPx=${c.greenPx}`;
  }],
];
const FALLBACK = 'The WebGL 2 backend does not draw';
const KNOWN_PATH = new URL('./verify-gpu-known.json', import.meta.url);
const KNOWN = JSON.parse(fs.readFileSync(KNOWN_PATH, 'utf8'));
const unknownKnown = Object.keys(KNOWN).filter((id) => !TESTS.some((t) => t[0] === id));
must(!unknownKnown.length, `verify-gpu-known.json: unknown test id(s): ${unknownKnown.join(', ')}. Tests: ${TESTS.map((t) => t[0]).join(', ')}`);
for (const [id, why] of Object.entries(KNOWN)) must(typeof why === 'string' && why.trim().length > 0, `verify-gpu-known.json: entry "${id}" must name the plan item that fixes it`);

// These take minutes on the processor: the showcases and the detailed meshes.
const HEAVY = ['3A', '3B', '3C', '8'];
const only = option('--only')?.split(',') ?? TESTS.map(([id]) => id).filter((id) => !CPU || !HEAVY.includes(id));
for (const id of only) must(TESTS.some((t) => t[0] === id), `--only: there is no test "${id}". Tests: ${TESTS.map((t) => t[0]).join(', ')}`);
console.log(`\n=== Gelatin: pixel verification, ${CPU ? 'software rendering' : 'graphics card'} ===`);
let failed = 0, knownFail = 0, drawnWith;
for (const [id, what, run] of TESTS) {
  if (!only.includes(id)) continue;
  const label = `[${id} ${what}]`.padEnd(38), excuse = KNOWN[id];
  try {
    chrome = await openChrome({ cpu: CPU, width: WIDTH, height: HEIGHT });
    await chrome.goto(`${server.url}__verify.html`, 'window.__verifyReady');
    if (!drawnWith) console.log('  Drawing with:', drawnWith = chrome.adapters);
    const line = await run(), surprises = chrome.logs.filter((l) => !l.text.includes(FALLBACK));
    must(!surprises.length, surprises.map((l) => `${l.type}: ${l.text}`).join('\n    '));
    if (excuse) {
      failed++;
      console.error(`  XPASS ${label} passes now: remove "${id}" from scripts/verify-gpu-known.json (${excuse})  [${line}]`);
    } else {
      console.log(`  PASS  ${label} ${line}`);
    }
  } catch (e) {
    const surprises = chrome ? chrome.logs.filter((l) => !l.text.includes(FALLBACK)) : [];
    const firstLog = surprises[0]?.text?.split('\n')[0] ?? '';
    const logNote = firstLog && !e.message.includes(firstLog) ? ` [${surprises.length} Chrome/GPU log(s): ${firstLog}]` : '';
    if (excuse) {
      knownFail++;
      console.log(`  XFAIL ${label} [${excuse}] ${e.message}${logNote}`);
    } else {
      failed++;
      console.error(`  FAIL  ${label} ${e.message}${logNote}`);
    }
  } finally { await chrome?.close(); }
}
server.close();
if (failed) console.log(`\n  ${failed} of ${only.length} tests failed${knownFail ? ` (${knownFail} expected)` : ''}.\n`);
else if (knownFail) console.log(`\n  ${only.length - knownFail} passed, ${knownFail} expected failure(s) (scripts/verify-gpu-known.json).\n`);
else console.log(`\n  All ${only.length} tests passed.\n`);
if (failed) process.exitCode = 1;
