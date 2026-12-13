// Headless Hardware WebGPU Showcase Verification & Proof-Still Capture Tool
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { readFile, stat, mkdir } from 'node:fs/promises';

const ROOT = path.resolve(process.cwd());
const SHOTS_DIR = path.join(ROOT, 'dist', 'shots');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.txt': 'text/plain; charset=utf-8',
};

function findBrowser() {
  const candidates = [
    process.env.GELATIN_CHROME,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  ].filter(Boolean);
  const exe = candidates.find((p) => fs.existsSync(p));
  if (!exe) throw new Error('Chrome/Edge not found');
  return exe;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startEphemeralServer() {
  return new Promise((resolve) => {
    const server = http.createServer(async (req, res) => {
      try {
        const urlPath = (req.url || '/').split('?')[0];
        const rel = urlPath === '/' ? 'examples/index.html' : urlPath.replace(/^\/+/, '');
        const full = path.resolve(ROOT, rel);
        if (!full.startsWith(ROOT)) { res.writeHead(403); res.end(); return; }
        let target = full;
        const st = await stat(target).catch(() => null);
        if (!st) { res.writeHead(404); res.end('Not found'); return; }
        if (st.isDirectory()) target = path.join(target, 'index.html');
        const data = await readFile(target);
        res.writeHead(200, { 'Content-Type': MIME[path.extname(target).toLowerCase()] || 'application/octet-stream' });
        res.end(data);
      } catch (e) {
        res.writeHead(500); res.end(String(e));
      }
    });
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolve({ server, url: `http://127.0.0.1:${port}/` });
    });
  });
}

async function launchChrome() {
  const exe = findBrowser();
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin4-gpu-'));
  const args = [
    '--headless=new',
    '--enable-unsafe-webgpu',
    '--window-size=1280,720',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    'about:blank',
  ];
  const proc = spawn(exe, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
  let stderr = '';
  proc.stderr.on('data', (c) => { stderr = (stderr + c).slice(-1200); });

  const file = path.join(userDir, 'DevToolsActivePort');
  let wsUrl = null;
  const deadline = Date.now() + 30000;
  while (!wsUrl && Date.now() < deadline) {
    try {
      const txt = fs.readFileSync(file, 'utf8');
      const m = /^(\d+)\r?\n(\/devtools\/browser\/[\w-]+)\s*$/.exec(txt);
      if (m) wsUrl = `ws://127.0.0.1:${m[1]}${m[2]}`;
    } catch {}
    if (!wsUrl) await sleep(50);
  }
  if (!wsUrl) { proc.kill(); throw new Error('Chrome failed to start: ' + stderr); }

  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let nextId = 1;
  const pending = new Map();
  const listeners = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message)); else resolve(msg.result);
    } else if (msg.method) {
      for (const l of listeners) l(msg);
    }
  };
  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
  });

  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const logs = [];
  listeners.push((m) => {
    if (m.sessionId !== sessionId) return;
    if (m.method === 'Runtime.consoleAPICalled') {
      logs.push(`${m.params.type}: ${m.params.args.map((a) => a.value ?? a.description).join(' ')}`);
    } else if (m.method === 'Runtime.exceptionThrown') {
      logs.push(`exception: ${m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text}`);
    }
  });
  await send('Runtime.enable', {}, sessionId);
  await send('Page.enable', {}, sessionId);
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 720, deviceScaleFactor: 1, mobile: false }, sessionId);

  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId);
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  const screenshot = async (outPath) => {
    const { data } = await send('Page.captureScreenshot', { format: 'png' }, sessionId);
    fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
  };
  const close = async () => {
    try { await send('Browser.close'); } catch {}
    ws.close();
    proc.kill();
    await sleep(200);
    fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  };
  return { send: (m, p) => send(m, p, sessionId), evaluate, screenshot, logs, close };
}

await mkdir(SHOTS_DIR, { recursive: true });
const { server, url } = await startEphemeralServer();
const chrome = await launchChrome();

try {
  await chrome.send('Page.navigate', { url });
  // Wait for loading overlay to hide
  for (let i = 0; i < 120; i++) {
    const ready = await chrome.evaluate(`document.getElementById('loading')?.classList.contains('done') && !!window.__gelatinViewer`).catch(() => false);
    if (ready) break;
    await sleep(150);
  }
  await sleep(1800); // settle FPS telemetry & PBR bake

  const caps = await chrome.evaluate(`window.__gelatinCaps`);
  const tel1 = await chrome.evaluate(`window.__gelatinViewer.getTelemetry()`);
  await chrome.screenshot(path.join(SHOTS_DIR, 'beacon-cove-golden.png'));
  console.log('1. Beacon Cove (Golden Hour):', JSON.stringify({ backend: caps?.backend, fps: Math.round(tel1.fps), cpuSubmitMs: Number((tel1.cpuSubmitMs ?? 0).toFixed(3)), draws: tel1.drawCalls, tris: tel1.triangles, culled: tel1.culledInstances, totalInst: tel1.totalInstances }));

  // Click Widen Bridge + High Tide + Sunset patch button
  await chrome.evaluate(`document.querySelector('#action-dock .act-btn.primary')?.click()`);
  await sleep(1600);
  const toast = await chrome.evaluate(`document.getElementById('status-toast')?.innerText`);
  const tel2 = await chrome.evaluate(`window.__gelatinViewer.getTelemetry()`);
  await chrome.screenshot(path.join(SHOTS_DIR, 'beacon-cove-dusk-patched.png'));
  console.log('2. Beacon Cove (Dusk Patched):', JSON.stringify({ fps: Math.round(tel2.fps), cpuSubmitMs: Number((tel2.cpuSubmitMs ?? 0).toFixed(3)), draws: tel2.drawCalls, tris: tel2.triangles, toast }));

  // Switch to Chronograph Watch
  await chrome.evaluate(`document.querySelector('.tab-btn[data-scene="chronograph-watch"]')?.click()`);
  for (let i = 0; i < 60; i++) {
    const ok = await chrome.evaluate(`document.getElementById('loading')?.classList.contains('done')`).catch(() => false);
    if (ok) break;
    await sleep(100);
  }
  await sleep(1600);
  const tel3 = await chrome.evaluate(`window.__gelatinViewer.getTelemetry()`);
  await chrome.screenshot(path.join(SHOTS_DIR, 'chronograph-watch.png'));
  console.log('3. Chronograph Watch:', JSON.stringify({ fps: Math.round(tel3.fps), cpuSubmitMs: Number((tel3.cpuSubmitMs ?? 0).toFixed(3)), draws: tel3.drawCalls, tris: tel3.triangles }));

  // Click Close-Up Escapement Cam on watch
  await chrome.evaluate(`Array.from(document.querySelectorAll('#action-dock button')).find(b => b.textContent.includes('Escapement'))?.click()`);
  await sleep(900);
  await chrome.screenshot(path.join(SHOTS_DIR, 'chronograph-escapement.png'));
  console.log('4. Chronograph Escapement Close-Up captured.');

  // Switch to 100K GPU Compute Nebula
  await chrome.evaluate(`document.querySelector('.tab-btn[data-scene="compute-nebula"]')?.click()`);
  for (let i = 0; i < 60; i++) {
    const ok = await chrome.evaluate(`document.getElementById('loading')?.classList.contains('done')`).catch(() => false);
    if (ok) break;
    await sleep(100);
  }
  await sleep(2200);
  const tel4 = await chrome.evaluate(`window.__gelatinViewer.getTelemetry()`);
  const nebToast = await chrome.evaluate(`document.getElementById('status-toast')?.innerText`);
  await chrome.screenshot(path.join(SHOTS_DIR, 'compute-nebula-100k.png'));
  console.log('5. 100K GPU Compute Nebula:', JSON.stringify({ fps: Math.round(tel4.fps), cpuSubmitMs: Number((tel4.cpuSubmitMs ?? 0).toFixed(3)), draws: tel4.drawCalls, customPasses: tel4.customPasses, nebToast }));

  console.log('Console logs:', chrome.logs.length ? chrome.logs : 'CLEAN (0 errors/warnings)');
} finally {
  await chrome.close();
  server.close();
}
