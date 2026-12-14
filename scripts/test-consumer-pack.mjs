// External consumer packaging & Vite build/dev smoke test (zero Chrome, zero runtime deps added to @gelatin/engine).
// 1. Runs `npm pack` (exercising `prepack` + `--require-wasm`) into a temporary folder and audits tarball contents.
// 2. Installs the packed `.tgz` + `vite` in an isolated `os.tmpdir()` consumer project.
// 3. Verifies Node ESM consumer imports + all 5 WASM kernels load from the installed tarball.
// 4. Runs real `vite build` in a child process and verifies `.wasm` assets are emitted into `dist/assets/`.
// 5. Starts real `vite dev` (HTTP `fetch()`, no Chrome) with `optimizeDeps.exclude` (asserting 5/5 `.wasm` HTTP 200 + `\0asm` magic)
//    and probes default `vite dev` without `optimizeDeps.exclude` to document exact Vite behavior.

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const NPM = process.platform === 'win32' ? 'npm.cmd' : 'npm';
const KERNELS = ['terrain', 'solid', 'spatial', 'meshlet', 'bvh'];
const SCRATCH_RX = /(?:^|\/)(?:battle-failures\.png|battle-tests\/|compare-helmet\.png|compare-shadow\.png|live-edit-bugs\.png|.*\.patch|gelatin-(?:architecture-roadmap|procedural-generation-tasks|production-readiness|recheck-6fdca40|to-do-list|vs-threejs)\.md)$/i;

function runCmd(cmd, args, cwd, label, timeoutMs = 120_000) {
  try {
    return execFileSync(cmd, args, {
      cwd,
      encoding: 'utf8',
      shell: process.platform === 'win32' && /\.(cmd|bat)$/i.test(cmd),
      stdio: ['ignore', 'pipe', 'pipe'],
      maxBuffer: 32 * 1024 * 1024,
      timeout: timeoutMs,
    });
  } catch (err) {
    const out = [err.stdout, err.stderr].filter(Boolean).join('\n');
    throw new Error(`${label} failed (exit ${err.status ?? 'unknown'}):\n${out || err.message}`);
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-pack-smoke-'));
try {
  console.log(`[test:pack] Temp workspace: ${tmpDir}`);

  // 1. Run `npm pack --json` (invokes `prepack` -> `build:wasm` + `build-bundle.mjs --require-wasm`)
  const packJsonRaw = runCmd(NPM, ['pack', '--json', '--pack-destination', tmpDir], ROOT, 'npm pack');
  const packArr = JSON.parse(packJsonRaw.slice(packJsonRaw.indexOf('[')));
  assert.ok(Array.isArray(packArr) && packArr.length >= 1, 'Expected npm pack --json array');
  const packInfo = packArr[0];
  const tgzPath = path.join(tmpDir, packInfo.filename);
  assert.ok(fs.existsSync(tgzPath), `Packed tarball missing at ${tgzPath}`);

  const packedPaths = packInfo.files.map((f) => f.path);
  for (const k of KERNELS) {
    assert.ok(packedPaths.includes(`dist/kernels/${k}.wasm`), `Tarball missing dist/kernels/${k}.wasm`);
  }
  const leaked = packedPaths.filter((p) => SCRATCH_RX.test(p));
  assert.deepEqual(leaked, [], `Scratch files leaked into npm tarball: ${leaked.join(', ')}`);
  console.log(`[test:pack] PASS npm pack: ${packInfo.filename} (${packInfo.entryCount} files, ${(packInfo.size / 1024).toFixed(1)} KB, 5/5 WASM kernels, 0 scratch leaks)`);

  // 2. Install packed tarball + vite in isolated consumer project (declare in package.json to avoid cmd.exe `^` escaping).
  //    Try --prefer-offline first (works online in CI & offline when cached); if a local TLS/network error occurs, fall back to --offline.
  const consumerDir = path.join(tmpDir, 'consumer');
  fs.mkdirSync(path.join(consumerDir, 'src'), { recursive: true });
  fs.writeFileSync(path.join(consumerDir, 'package.json'), JSON.stringify({
    name: 'gelatin-consumer-smoke',
    private: true,
    type: 'module',
    dependencies: {
      '@gelatin/engine': `file:../${packInfo.filename}`,
    },
    devDependencies: {
      vite: '*',
    },
  }, null, 2));

  fs.writeFileSync(path.join(consumerDir, 'index.html'), `<!doctype html>
<html><body><div id="app"></div><script type="module" src="/src/main.js"></script></body></html>\n`);

  fs.writeFileSync(path.join(consumerDir, 'src/main.js'), `import { createScene, sphere, mountViewer } from '@gelatin/engine';
import { createGelatinReact, useGelatinViewer, mountViewerWithAbort } from '@gelatin/engine/react';
import { bakeSceneSnapshot, loadSceneSnapshot, inspectSceneSnapshot } from '@gelatin/engine/bake';
import { loadAllWasm, loadTerrainWasm, loadSolidWasm, loadSpatialWasm, loadMeshletWasm, loadBvhWasm } from '@gelatin/engine/wasm';

export function bootConsumer() {
  const scene = createScene({ preset: 'studio' });
  scene.add('orb', sphere(0.5), { id: 'paint', color: '#c0392b', roughness: 0.35 });
  return {
    scene,
    mountViewer,
    createGelatinReact,
    useGelatinViewer,
    mountViewerWithAbort,
    bakeSceneSnapshot,
    loadSceneSnapshot,
    inspectSceneSnapshot,
    loadAllWasm,
    loadTerrainWasm,
    loadSolidWasm,
    loadSpatialWasm,
    loadMeshletWasm,
    loadBvhWasm,
  };
}
globalThis.__GELATIN_CONSUMER = bootConsumer;
`);

  console.log('[test:pack] Installing packed tarball + vite in isolated consumer directory...');
  try {
    runCmd(NPM, ['install', '--no-audit', '--no-fund', '--prefer-offline'], consumerDir, 'consumer npm install', 45_000);
  } catch (installErr) {
    console.log(`[test:pack] Online/prefer-offline install failed (${installErr.message.split('\n')[0]}); retrying with --offline cache...`);
    runCmd(NPM, ['install', '--no-audit', '--no-fund', '--offline'], consumerDir, 'consumer npm install --offline', 45_000);
  }

  // Verify @gelatin/engine ships with zero runtime dependencies
  const installedPkg = JSON.parse(fs.readFileSync(path.join(consumerDir, 'node_modules/@gelatin/engine/package.json'), 'utf8'));
  assert.equal(Object.keys(installedPkg.dependencies ?? {}).length, 0, 'Expected 0 runtime dependencies in @gelatin/engine');

  // 3. Verify Node ESM consumer imports + all 5 WASM kernels from installed tarball
  const nodeCheckPath = path.join(consumerDir, 'check-node.mjs');
  fs.writeFileSync(nodeCheckPath, `import assert from 'node:assert/strict';
import { createScene, sphere } from '@gelatin/engine';
import { createGelatinReact, isAbortError } from '@gelatin/engine/react';
import { bakeSceneSnapshot, loadSceneSnapshot } from '@gelatin/engine/bake';
import { loadAllWasm, isWasmLoaded } from '@gelatin/engine/wasm';
const loaded = await loadAllWasm();
assert.deepEqual(isWasmLoaded(), { terrain: true, solid: true, spatial: true, meshlet: true, bvh: true });
const sc = createScene({ preset: 'studio' });
sc.add('ball', sphere(0.5), { id: 'm', color: '#4488cc' });
const baked = await bakeSceneSnapshot(sc, { compress: 'deflate-raw' });
const hydrated = await loadSceneSnapshot(baked.bytes);
assert.equal(hydrated.scene.objects.length, 1);
assert.equal(typeof createGelatinReact, 'function');
assert.equal(typeof isAbortError, 'function');
console.log('NODE_CONSUMER_OK', Object.keys(loaded).length);
`);
  const nodeOut = runCmd(process.execPath, [nodeCheckPath], consumerDir, 'consumer Node ESM check');
  assert.match(nodeOut, /NODE_CONSUMER_OK/);
  console.log('[test:pack] PASS Node ESM consumer: @gelatin/engine + /react + /bake + /wasm (5/5 kernels loaded)');

  // 4. Run real Vite `build` + `dev` in a child Node process so native `.node` addons unload before temp dir removal
  const viteCheckPath = path.join(consumerDir, 'check-vite.mjs');
  fs.writeFileSync(viteCheckPath, `import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { build, createServer } from 'vite';

const KERNELS = ['terrain', 'solid', 'spatial', 'meshlet', 'bvh'];
const consumerDir = process.cwd();
const vitePkg = JSON.parse(fs.readFileSync(path.join(consumerDir, 'node_modules/vite/package.json'), 'utf8'));

function isWasmMagic(bytes) {
  return bytes.length >= 8 && bytes[0] === 0x00 && bytes[1] === 0x61 && bytes[2] === 0x73 && bytes[3] === 0x6d;
}

async function fetchText(url) {
  const res = await fetch(url);
  return { status: res.status, text: await res.text() };
}

async function fetchBytes(url) {
  const res = await fetch(url);
  return { status: res.status, bytes: new Uint8Array(await res.arrayBuffer()) };
}

// 4a. Real Vite production build
await build({
  root: consumerDir,
  configFile: false,
  logLevel: 'silent',
  build: { outDir: 'dist', emptyOutDir: true },
});

const assetsDir = path.join(consumerDir, 'dist', 'assets');
assert.ok(fs.existsSync(assetsDir), 'vite build did not emit dist/assets');
const assetFiles = fs.readdirSync(assetsDir);
const jsFiles = assetFiles.filter((f) => f.endsWith('.js'));
const wasmFiles = assetFiles.filter((f) => f.endsWith('.wasm'));
assert.ok(jsFiles.length >= 1, 'Expected built JS chunks in dist/assets');
for (const k of KERNELS) {
  const match = wasmFiles.find((f) => f.startsWith(k + '-') || f === k + '.wasm');
  assert.ok(match, 'vite build missing emitted ' + k + '.wasm in dist/assets (found: ' + wasmFiles.join(', ') + ')');
  assert.ok(isWasmMagic(fs.readFileSync(path.join(assetsDir, match))), 'Invalid \\0asm header in ' + match);
}
console.log('[test:pack] PASS vite build (vite ' + vitePkg.version + '): ' + jsFiles.length + ' JS chunk(s), ' + wasmFiles.length + '/5 valid .wasm assets emitted (' + wasmFiles.join(', ') + ')');

// 4b. Real Vite dev server probe (with and without optimizeDeps.exclude)
async function probeDev(excludeList) {
  const server = await createServer({
    root: consumerDir,
    configFile: false,
    logLevel: 'silent',
    server: { port: 0, strictPort: false, host: '127.0.0.1' },
    optimizeDeps: excludeList ? { exclude: excludeList, force: true } : { force: true },
  });
  try {
    await server.listen();
    const baseUrl = 'http://127.0.0.1:' + server.httpServer.address().port;
    const mainRes = await fetchText(baseUrl + '/src/main.js');
    assert.equal(mainRes.status, 200, 'GET /src/main.js failed with ' + mainRes.status);

    // Follow imports from /src/main.js to locate the WASM loader module
    const importSpecs = [...mainRes.text.matchAll(/from\\s*["']([^"']+)["']/g)].map((m) => m[1]);
    const wasmSpec = importSpecs.find((s) => /wasm/i.test(s));
    if (!wasmSpec) {
      return { ok: false, loaded: 0, reason: 'No wasm import found in /src/main.js (' + importSpecs.join(', ') + ')' };
    }
    let modUrl = new URL(wasmSpec, baseUrl).href;
    let modRes = await fetchText(modUrl);
    if (modRes.status !== 200) return { ok: false, loaded: 0, reason: 'GET ' + modUrl + ' -> HTTP ' + modRes.status };

    const reExp = modRes.text.match(/from\\s*["']([^"']*(?:index\\.mjs|chunk-[^"']+\\.js)[^"']*)["']/);
    if (reExp) {
      modUrl = new URL(reExp[1], modUrl).href;
      modRes = await fetchText(modUrl);
      if (modRes.status !== 200) return { ok: false, loaded: 0, reason: 'GET ' + modUrl + ' -> HTTP ' + modRes.status };
    }

    // Match any new URL("...wasm...", ...) emitted by Vite (import.meta.url or rewritten base)
    const urlMatches = [...modRes.text.matchAll(/new URL\\(\\s*(["'\`])([^"'\`]+\\.wasm(?:\\?[^"'\`]*)?)\\1/g)];
    const results = {};
    for (const [, , rel] of urlMatches) {
      const resolved = new URL(rel, modUrl).href;
      const name = KERNELS.find((k) => resolved.includes(k + '.wasm'));
      if (!name || results[name]) continue;
      const fetched = await fetchBytes(resolved);
      results[name] = { status: fetched.status, magicOk: isWasmMagic(fetched.bytes), url: resolved };
    }
    const okCount = KERNELS.filter((k) => results[k]?.status === 200 && results[k]?.magicOk).length;
    return { ok: okCount === KERNELS.length, loaded: okCount, modUrl, results };
  } finally {
    await server.close();
  }
}

const devExcluded = await probeDev(['@gelatin/engine']);
assert.equal(devExcluded.ok, true, 'vite dev (optimizeDeps.exclude: ["@gelatin/engine"]) failed: ' + JSON.stringify(devExcluded));
console.log('[test:pack] PASS vite dev (optimizeDeps.exclude: ["@gelatin/engine"]): ' + devExcluded.loaded + '/5 .wasm assets HTTP 200 + valid \\\\0asm magic');

const devDefault = await probeDev(null);
console.log('[test:pack] INFO vite dev (default, without optimizeDeps.exclude): ' + devDefault.loaded + '/5 .wasm assets HTTP 200 (modUrl=' + devDefault.modUrl + '; use optimizeDeps.exclude: ["@gelatin/engine"] in vite.config.js)');
`);

  const viteOut = runCmd(process.execPath, [viteCheckPath], consumerDir, 'consumer Vite build/dev check');
  process.stdout.write(viteOut);
} finally {
  try {
    fs.rmSync(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  } catch (cleanupErr) {
    // Best-effort cleanup if Windows Defender briefly holds a handle inside os.tmpdir().
    console.warn(`[test:pack] Note: temp cleanup deferred for ${tmpDir}: ${cleanupErr.code ?? cleanupErr.message}`);
  }
}
