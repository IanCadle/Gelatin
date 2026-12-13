#!/usr/bin/env node
// Real Hardware GPU Pixel Verification & Uncapped Frame-Rate Suite for Gelatin 4
// Runs live headless Chrome with WebGPU + WebGL 2 to prove on actual pixels:
//   1. Live `defineMaterial()` red/green procedural noise renders real RED and GREEN pixels on BOTH WebGPU & WebGL 2
//   2. `exportGLB` -> `loadGLB` -> GPU vertex skinning (`updateSkinMatrices`) visually deforms vertices on screen
//   3. `geom.text3D` + `@gelatin/engine/fx` GPU particle system render cleanly with 0 errors
//   4. Uncapped RTX GPU headroom (`runGpuBenchmark(120)`) on Beacon Cove, Chronograph G4, and 100K Nebula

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
} from '/src/index.mjs';
import { loadGLB, exportGLB } from '/src/gltf/index.mjs';
import { createSkeleton, createAnimationMixer, createArticulatedRigFixture } from '/src/anim/index.mjs';
import { createParticleSystem } from '/src/fx/index.mjs';
import { createBeaconCoveShowcase } from '/examples/beacon-cove.mjs';
import { createChronographWatchShowcase } from '/examples/chronograph-watch.mjs';
import { createComputeNebulaShowcase } from '/examples/compute-nebula.mjs';

const vp = document.getElementById('vp');
let activeViewer = null;

function disposeActive() {
  if (activeViewer) { activeViewer.dispose(); activeViewer = null; }
  vp.innerHTML = '';
}

window.__verify = {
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
    for (let i = 0; i < 6; i++) {
      await new Promise((r) => requestAnimationFrame(r));
    }
    return { backend: activeViewer.backend };
  },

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

    // Full GLB 2.0 binary round-trip!
    const glbBytes = exportGLB(srcScene);
    const loaded = await loadGLB(glbBytes);

    // Add beveled 3D typography right above the skinned rig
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
    for (let i = 0; i < 5; i++) await new Promise((r) => requestAnimationFrame(r));

    window.__advanceSkin = async () => {
      const f1 = mixer.update(0.65);
      activeViewer.updateSkinMatrices(0, f1.jointMatrices);
      fx.burst(0.8);
      for (let i = 0; i < 6; i++) await new Promise((r) => requestAnimationFrame(r));
      return { glbBytes: glbBytes.byteLength, skins: loaded.skins.length, anims: loaded.animations.length };
    };
    return { backend: activeViewer.backend, glbBytes: glbBytes.byteLength };
  },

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

    for (let i = 0; i < 12; i++) await new Promise((r) => requestAnimationFrame(r));
    const bench = await activeViewer.runGpuBenchmark(120);
    for (let i = 0; i < 4; i++) await new Promise((r) => requestAnimationFrame(r));
    return {
      name,
      backend: activeViewer.backend,
      msaa: activeViewer.capabilities?.()?.msaa ?? 4,
      wallMsPerFrame: Number(bench.wallMsPerFrame.toFixed(3)),
      uncappedFps: Math.round(bench.uncappedFps),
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

// Minimal PNG pixel analyzer via headless 2D canvas inside Chrome (zero Node PNG deps!)
async function analyzePngRedGreen(evalJs, base64Png) {
  return evalJs(`(async () => {
    const img = new Image();
    img.src = 'data:image/png;base64,${base64Png}';
    await img.decode();
    const c = document.createElement('canvas');
    c.width = img.width; c.height = img.height;
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, c.width, c.height).data;
    let redPx = 0, greenPx = 0;
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      if (r > 130 && g < 85 && b < 85) redPx++;
      if (g > 130 && r < 85 && b < 95) greenPx++;
    }
    return { redPx, greenPx, width: c.width, height: c.height };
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
  const pxGpu = await analyzePngRedGreen(evalJs, b64Gpu);
  console.log(`  [WebGPU defineMaterial] redPx=${pxGpu.redPx}  greenPx=${pxGpu.greenPx}  (${resGpu.backend})`);
  if (pxGpu.redPx < 1000 || pxGpu.greenPx < 1000) {
    throw new Error(`WebGPU defineMaterial failed pixel check: red=${pxGpu.redPx}, green=${pxGpu.greenPx}`);
  }

  // 1B. Live defineMaterial() red/green procedural noise on WebGL 2
  const resGl = await evalJs(`window.__verify.testCustomMaterial('webgl2')`);
  const b64Gl = await snap('verify-custom-material-webgl2.png');
  const pxGl = await analyzePngRedGreen(evalJs, b64Gl);
  console.log(`  [WebGL2 defineMaterial] redPx=${pxGl.redPx}  greenPx=${pxGl.greenPx}  (${resGl.backend})`);
  if (pxGl.redPx < 1000 || pxGl.greenPx < 1000) {
    throw new Error(`WebGL2 defineMaterial failed pixel check: red=${pxGl.redPx}, green=${pxGl.greenPx}`);
  }

  // 2. GLB 2.0 round-trip + GPU linear-blend skinning + geom.text3D + fx particles
  await evalJs(`window.__verify.testGlbSkinnedAndText()`);
  const skinT0 = await snap('verify-glb-skinned-t0.png');
  const skinMeta = await evalJs(`window.__advanceSkin()`);
  const skinT1 = await snap('verify-glb-skinned-t1.png');
  const skinDiff = await diffPngs(evalJs, skinT0, skinT1);
  console.log(`  [GLB + GPU Skin + text3D] glb=${skinMeta.glbBytes} B  skins=${skinMeta.skins}  anims=${skinMeta.anims}  deformedPixels=${skinDiff.changedPixels}`);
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

  console.log(`\n  Console / WebGPU Errors: ${logs.length}`);
  if (logs.length > 0) {
    console.error(logs);
    process.exitCode = 1;
  } else {
    console.log('  ALL HARDWARE GPU PIXEL VERIFICATIONS PASSED!\n');
  }
} finally {
  try { await send('Browser.close'); } catch {}
  ws.close();
  proc.kill();
  server.close();
  await sleep(250);
  fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
