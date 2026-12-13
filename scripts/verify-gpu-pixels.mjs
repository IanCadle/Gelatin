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
<html><head><meta charset="utf-8"><style>html,body,#vp{margin:0;width:100%;height:100%;overflow:hidden;background:#05080f;}</style></head>
<body><div id="vp"></div>
<script type="module">
import {
  mountViewer, createScene, defineMaterial, geom, ENVIRONMENT_PRESETS,
  packCompactScatterFlat, encodePNG, createPRNG,
} from '/src/index.mjs';
import { WebGpuCinemaRenderer } from '/src/gpu/index.mjs';
import { loadGLB, exportGLB } from '/src/gltf/index.mjs';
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
    const tuftMesh = geom.grassClump({ seed: 11, blades: 4, height: 0.95, spread: 0.34, bend: 0.25, segments: 2 });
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
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, c.width, c.height).data;
    let redPx = 0, greenPx = 0, bluePx = 0, colorfulPx = 0;
    const hueBuckets = new Set();
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      if (r > 130 && g < 85 && b < 85) redPx++;
      if (g > 130 && r < 85 && b < 95) greenPx++;
      if (b > 125 && r < 90 && g < 115) bluePx++;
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
    const ctx = c.getContext('2d');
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

  console.log(`\n  Console / WebGPU Errors: ${logs.length}`);
  if (logs.length > 0) {
    console.error(logs);
    process.exitCode = 1;
  } else {
    console.log('  ALL HARDWARE GPU PIXEL VERIFICATIONS (TESTS 1 - 8) PASSED!\n');
  }
} finally {
  try { await send('Browser.close'); } catch {}
  ws.close();
  proc.kill();
  server.close();
  await sleep(250);
  fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
