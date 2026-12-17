// The one Chrome launcher, cross-process GPU mutex, and small file server (`@gelatin/engine/testing`).
// `cpu: true` (--cpu on the command line) draws on the processor, for WebGPU and WebGL 2, and stops before the page
// is opened when Chrome offers the graphics card for either of them.
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { getBuildInfo } from '../src/core/version.mjs';
export { installGpuVramLedger, getGpuVramLedger, estimateTextureBytes } from '../src/gpu/vram-ledger.mjs';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const DEFAULT_GPU_LOCK_PATH = path.join(os.tmpdir(), 'gelatin-gpu-mutex.lock');
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const flag = (name) => process.argv.includes(name);
export const option = (name, fallback) => { const i = process.argv.indexOf(name); return i < 0 || process.argv[i + 1] === undefined ? fallback : process.argv[i + 1]; };

// ---------------------------------------------------------------------------
// Cross-process GPU mutex lock (prevents Windows GPU driver starvation / TDR 0x133)
// ---------------------------------------------------------------------------
const activeLocks = new Set();
const activeProcs = new Set();
let signalHooksInstalled = false;

/** Returns true when `pid` refers to a currently live OS process. */
export function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    // EPERM means the process exists but belongs to another user or higher privilege level.
    return e?.code === 'EPERM';
  }
}

function cleanupAllSync() {
  for (const proc of [...activeProcs]) {
    try { proc.kill(); } catch { /* process already exited */ }
    activeProcs.delete(proc);
  }
  for (const lock of [...activeLocks]) {
    try { lock.release(); } catch { /* best-effort synchronous cleanup during process exit */ }
  }
}

function installSignalHooks() {
  if (signalHooksInstalled) return;
  signalHooksInstalled = true;
  process.on('exit', cleanupAllSync);
  for (const [sig, code] of [['SIGINT', 130], ['SIGTERM', 143], ...(process.platform === 'win32' ? [] : [['SIGHUP', 129]])]) {
    process.on(sig, () => {
      cleanupAllSync();
      if (process.listenerCount(sig) <= 1) process.exit(code);
    });
  }
}

// Windows reports a file another process is opening, closing or deleting as EPERM/EBUSY/EACCES; those pass.
const TRANSIENT_FS = new Set(['EPERM', 'EBUSY', 'EACCES']);
const isTransient = (e) => TRANSIENT_FS.has(e?.code);

/** `null` when there is no lockfile, `undefined` while another process holds it open on Windows. */
function readLockInfo(lockPath) {
  try {
    const stat = fs.statSync(lockPath);
    const raw = fs.readFileSync(lockPath, 'utf8');
    let parsed = null;
    if (raw.trim()) {
      try { parsed = JSON.parse(raw); } catch { /* corrupt or half-written lockfile; handled via mtime grace */ }
    }
    return { stat, raw, parsed };
  } catch (e) {
    if (e?.code === 'ENOENT') return null;
    if (isTransient(e)) return undefined;
    throw e;
  }
}

const RECLAIM_STALE_MS = 10_000;

/**
 * Removes the lockfile only if it is still exactly the stale one that was inspected (same bytes and mtime).
 * Reclaimers take a second `wx` lock first, so two waiters can never both remove a lock and both "hold" the GPU.
 */
function reclaimStaleLock(lockPath, inspected) {
  const reclaimPath = `${lockPath}.reclaim`;
  let fd;
  try {
    fd = fs.openSync(reclaimPath, 'wx');
  } catch (e) {
    if (e?.code === 'EEXIST') {
      // A reclaimer that died mid-reclaim must not block everyone for ever.
      try {
        if (Date.now() - fs.statSync(reclaimPath).mtimeMs > RECLAIM_STALE_MS) fs.unlinkSync(reclaimPath);
      } catch { /* the other reclaimer finished meanwhile */ }
      return false;
    }
    if (isTransient(e)) return false;
    throw e;
  }
  try {
    try { fs.writeSync(fd, String(process.pid), 0, 'utf8'); } finally { fs.closeSync(fd); }
    const current = readLockInfo(lockPath);
    if (current === null) return true;
    if (current === undefined || current.raw !== inspected.raw || current.stat.mtimeMs !== inspected.stat.mtimeMs) return false;
    fs.unlinkSync(lockPath);
    return true;
  } catch (e) {
    if (e?.code === 'ENOENT') return true;
    if (isTransient(e)) return false;
    throw e;
  } finally {
    try { fs.unlinkSync(reclaimPath); } catch { /* already gone */ }
  }
}

/**
 * Acquires a cross-process filesystem mutex using atomic `wx` lockfile creation,
 * with stale-PID detection and automatic cleanup on exit/SIGINT/SIGTERM.
 * The holder touches the lockfile every `staleMs / 4` (at most every minute), so a live holder is never stolen;
 * only a dead PID, or a lockfile left untouched for `staleMs` (a hung or remote holder), is reclaimed.
 */
export async function acquireGpuLock({
  lockPath = process.env.GELATIN_GPU_LOCK_PATH || DEFAULT_GPU_LOCK_PATH,
  timeoutMs = 600_000,
  pollMs = 100,
  staleMs = 1_800_000,
  label = 'gpu',
} = {}) {
  fs.mkdirSync(path.dirname(lockPath), { recursive: true });
  const token = `${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  const deadline = Date.now() + timeoutMs;
  const wait = async () => {
    const jitter = pollMs > 10 ? Math.floor(Math.random() * Math.min(25, pollMs)) : 0;
    await sleep(pollMs + jitter);
  };
  const timedOut = (holder) => new Error(`Timed out after ${timeoutMs} ms waiting for GPU lock (${lockPath}; held by ${holder}).`);

  while (true) {
    let fd;
    try {
      fd = fs.openSync(lockPath, 'wx');
    } catch (e) {
      if (e?.code !== 'EEXIST' && !isTransient(e)) throw e;
      if (isTransient(e)) {
        if (Date.now() >= deadline) throw timedOut('a lockfile that stays busy');
        await wait();
        continue;
      }
    }

    if (fd !== undefined) {
      const createdAt = Date.now();
      const payload = JSON.stringify({
        pid: process.pid,
        token,
        host: os.hostname(),
        createdAt,
        label,
        engineVersion: getBuildInfo().version,
        argv: process.argv.slice(1, 5),
      });
      try {
        fs.writeSync(fd, payload, 0, 'utf8');
      } finally {
        fs.closeSync(fd);
      }

      let released = false;
      const heartbeat = setInterval(() => {
        try {
          if (readLockInfo(lockPath)?.parsed?.token !== token) return;
          const t = new Date();
          fs.utimesSync(lockPath, t, t);
        } catch { /* a missed beat is retried on the next tick */ }
      }, Math.max(50, Math.min(60_000, Math.floor(staleMs / 4))));
      heartbeat.unref?.();
      const handle = {
        lockPath,
        pid: process.pid,
        token,
        label,
        acquiredAt: createdAt,
        get released() { return released; },
        release() {
          if (released) return;
          released = true;
          clearInterval(heartbeat);
          activeLocks.delete(handle);
          // A busy read on Windows is retried briefly, so the lock is not left behind for staleMs.
          for (let attempt = 0; attempt < 50; attempt++) {
            const current = readLockInfo(lockPath);
            if (current === undefined) continue;
            if (current?.parsed?.token === token) {
              try { fs.unlinkSync(lockPath); } catch (e) { if (isTransient(e)) continue; }
            }
            break;
          }
        },
      };
      activeLocks.add(handle);
      installSignalHooks();
      return handle;
    }

    const existing = readLockInfo(lockPath);
    if (existing === null) continue;

    const now = Date.now();
    if (existing !== undefined) {
      const { stat, parsed } = existing;
      // A PID only means something on the host that wrote it.
      const pidDead = parsed && Number.isInteger(parsed.pid) && (parsed.host ?? os.hostname()) === os.hostname() && !isPidAlive(parsed.pid);
      const untouched = now - stat.mtimeMs > staleMs;
      const corruptAndOld = !parsed && (now - stat.mtimeMs > 2000);

      if (pidDead || untouched || corruptAndOld) {
        if (reclaimStaleLock(lockPath, existing)) continue;
      }

      if (now >= deadline) {
        throw timedOut(parsed ? `pid=${parsed.pid} label=${parsed.label ?? '?'} since=${new Date(parsed.createdAt).toISOString()}` : 'unreadable lockfile');
      }
    } else if (now >= deadline) {
      throw timedOut('a lockfile that stays busy');
    }
    await wait();
  }
}

/** Runs `fn(lock)` while holding the cross-process GPU mutex, always releasing it on completion or error. */
export async function withGpuLock(fn, opts = {}) {
  const lock = await acquireGpuLock(opts);
  try {
    return await fn(lock);
  } finally {
    lock.release();
  }
}

const MIME = {
  '.html': 'text/html; charset=utf-8', '.mjs': 'application/javascript; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.txt': 'text/plain; charset=utf-8', '.wgsl': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm', '.png': 'image/png', '.svg': 'image/svg+xml', '.glb': 'model/gltf-binary',
};

const LOCAL_HOST_RE = /^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?$/i;

/**
 * Serves the repository on 127.0.0.1. `pages` maps an address to text kept in memory, `folders` maps an address
 * prefix to another folder. Local benchmark pages may pass `coopCoep: true` (Policy R2) for ~5 us `performance.now()`.
 */
export async function serve({ port = 0, pages = {}, folders = {}, coopCoep = false, headers = {} } = {}) {
  const extraHeaders = {
    ...(coopCoep ? {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Resource-Policy': 'same-origin',
    } : {}),
    ...headers,
  };
  const server = http.createServer((req, res) => {
    const send = (status, body, type = 'text/plain; charset=utf-8') => {
      res.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-cache', ...extraHeaders });
      res.end(body);
    };
    try {
      // Strictly validate Host header against loopback origins to block DNS rebinding attacks.
      const hostHeader = typeof req.headers.host === 'string' ? req.headers.host.trim() : '';
      if (!LOCAL_HOST_RE.test(hostHeader)) {
        return send(403, 'Forbidden: invalid Host header');
      }
      const url = decodeURIComponent((req.url || '/').split('?')[0]);
      if (url === '/favicon.ico') return send(204, '');
      if (url === EMPTY) return send(200, '', MIME['.html']);
      if (pages[url] !== undefined) return send(200, pages[url], MIME[path.extname(url)] ?? MIME['.html']);
      const prefix = Object.keys(folders).find((p) => url.startsWith(p)) ?? '/', base = folders[prefix] ?? ROOT;
      let file = path.join(base, url === '/' ? 'examples/index.html' : url.slice(prefix.length));
      const rel = path.relative(base, file);
      if (rel.startsWith('..') || path.isAbsolute(rel)) return send(403, 'Forbidden');
      if (fs.statSync(file, { throwIfNoEntry: false })?.isDirectory()) file = path.join(file, 'index.html');
      if (!fs.existsSync(file)) return send(404, `Not found: ${url}`);
      return send(200, fs.readFileSync(file), MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream');
    } catch (e) { return send(500, String(e)); }
  });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(port, '127.0.0.1', resolve); });
  return { url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() };
}

const EMPTY = '/__empty.html'; // a page of this server, because WebGPU exists only on a page from a trusted address
const BROWSERS = ['C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'];
function findChrome() {
  const names = [
    process.env.GELATIN_CHROME, process.env.CHROME_PATH, process.env.CHROME_BIN,
    ...BROWSERS,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  ];
  const found = names.find((p) => p && fs.statSync(p, { throwIfNoEntry: false })?.isFile());
  if (!found) throw new Error('Chrome was not found. Set GELATIN_CHROME to its path.');
  return found;
}

// Chrome on Windows offers no SwiftShader adapter for WebGPU while WebGL uses SwiftShader too. WARP, the software
// renderer of Windows, takes WebGL there. Without a flag for it, WebGL would use the graphics card.
// On Linux the page itself must be drawn with Vulkan too, or the first WebGPU picture on a page ends Chrome's graphics process.
const CPU_ARGS = ['--use-webgpu-adapter=swiftshader', '--use-gl=angle', '--enable-unsafe-swiftshader', `--use-angle=${process.platform === 'win32' ? 'd3d11-warp' : 'swiftshader'}`,
  ...(process.platform === 'linux' ? ['--enable-features=Vulkan', '--use-vulkan=swiftshader'] : [])];
export const SOFTWARE_ADAPTER_RE = /swiftshader|basic render|warp|llvmpipe/i;
const ADAPTERS = `(async () => {
  const name = async (o) => { const i = (await navigator.gpu?.requestAdapter(o))?.info; return i ? [i.vendor, i.architecture, i.device, i.description].join(' ').trim() || 'unnamed' : ''; };
  const gl = new OffscreenCanvas(1, 1).getContext('webgl2'), ext = gl?.getExtension('WEBGL_debug_renderer_info');
  const names = { WebGPU: await name(), 'WebGPU (fast)': await name({ powerPreference: 'high-performance' }), 'WebGL 2': gl ? gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : '' };
  gl?.getExtension('WEBGL_lose_context')?.loseContext(); return names;
})()`;

/**
 * Starts a headless Chrome with one page, automatically serializing real-GPU launches behind the cross-process GPU mutex.
 * Options:
 *   cpu: software rendering (SwiftShader / WARP)
 *   requireHardware: fail in goto() if WebGPU or WebGL 2 resolves to a software/missing adapter (default false)
 *   width, height: viewport size
 *   dpr: deviceScaleFactor for HiDPI testing (default 1)
 *   uncapped: disable vsync & frame-rate limit
 *   developerFeatures: pass --enable-webgpu-developer-features (unquantized WebGPU timestamp-query in harness)
 *   disableShaderCache: disable GPU shader disk cache (cold P-16a runs)
 *   userDataDir: persistent profile directory (warm P-16b runs; caller owns cleanup)
 *   gpuLock: hold cross-process GPU mutex (default `!cpu`)
 *   lockPath, lockTimeoutMs, lockLabel: GPU mutex options
 *   extraArgs: additional Chrome CLI flags
 */
export async function openChrome({
  cpu = false,
  requireHardware = false,
  width = 1280,
  height = 720,
  dpr = 1,
  uncapped = false,
  developerFeatures = false,
  disableShaderCache = false,
  userDataDir = null,
  gpuLock = !cpu,
  lockPath,
  lockTimeoutMs,
  lockLabel,
  extraArgs = [],
} = {}) {
  if (cpu && requireHardware) throw new Error('openChrome: cpu and requireHardware cannot both be true.');
  const lock = gpuLock ? await acquireGpuLock({ lockPath, timeoutMs: lockTimeoutMs, label: lockLabel || `openChrome(${width}x${height})` }) : null;
  const ownsUserDir = !userDataDir;
  let userDir = userDataDir;
  let proc = null;
  let spawnError = null;
  let ws = null;
  let closed = false;

  try {
    if (userDir) fs.mkdirSync(userDir, { recursive: true });
    else userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-chrome-'));

    // Stale DevToolsActivePort from a previous warm profile launch must not confuse startup polling.
    try { fs.unlinkSync(path.join(userDir, 'DevToolsActivePort')); } catch { /* no previous DevToolsActivePort file */ }

    proc = spawn(findChrome(), [
      '--headless=new', '--enable-unsafe-webgpu',
      ...(cpu ? CPU_ARGS : []),
      ...(uncapped ? ['--disable-gpu-vsync', '--disable-frame-rate-limit'] : []),
      ...(developerFeatures ? ['--enable-webgpu-developer-features'] : []),
      ...(disableShaderCache ? ['--disable-gpu-shader-disk-cache', '--disable-gpu-program-cache', '--disk-cache-size=0'] : []),
      ...(process.platform === 'linux' ? ['--no-sandbox'] : []), // the sandbox needs rights that a CI container does not have
      `--window-size=${width},${height}`, '--remote-debugging-port=0', `--user-data-dir=${userDir}`,
      '--no-first-run', '--no-default-browser-check',
      ...extraArgs,
      'about:blank',
    ], { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
    proc.once('error', (e) => { spawnError = e; activeProcs.delete(proc); });
    activeProcs.add(proc);
    installSignalHooks();
  } catch (e) {
    if (ownsUserDir && userDir) {
      try { fs.rmSync(userDir, { recursive: true, force: true }); } catch { /* temp cleanup best-effort */ }
    }
    lock?.release();
    throw e;
  }

  let stderr = '';
  proc.stderr?.on('data', (c) => { stderr = (stderr + c).slice(-1200); });
  proc.on('exit', () => { activeProcs.delete(proc); });

  let id = 0, sessionId;
  const pending = new Map(), logs = [];
  const send = (method, params = {}, session = sessionId) => new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params, ...(session && { sessionId: session }) }));
  });
  const failAll = (why) => { for (const p of pending.values()) p.reject(new Error(why)); pending.clear(); };

  const close = async () => {
    if (closed) return;
    closed = true;
    try {
      if (ws?.readyState === WebSocket.OPEN) await Promise.race([send('Browser.close').catch(() => { /* it closes before it answers */ }), sleep(2000)]);
      ws?.close();
      try { proc.kill(); } catch { /* process already exited */ }
      activeProcs.delete(proc);
      await sleep(250);
      if (ownsUserDir && userDir) {
        try { fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); } catch { /* Windows may hold the profile a little longer; it is in the temp folder */ }
      }
    } finally {
      lock?.release();
    }
  };

  try {
    let address;
    for (const end = Date.now() + 30000; !address;) {
      if (spawnError) throw new Error(`Chrome failed to start: ${spawnError.message}`, { cause: spawnError });
      let written = '';
      try { written = fs.readFileSync(path.join(userDir, 'DevToolsActivePort'), 'utf8'); } catch { /* not there yet, or Chrome is still writing it */ }
      const m = /^(\d+)\r?\n(\/devtools\/browser\/[\w-]+)\s*$/.exec(written);
      if (m) address = `ws://127.0.0.1:${m[1]}${m[2]}`;
      else if (Date.now() > end || proc.exitCode !== null) throw new Error(`Chrome did not start. ${stderr}`);
      else await sleep(50);
    }
    ws = new WebSocket(address);
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = () => reject(new Error('Chrome refused the connection')); });
  } catch (e) { await close(); throw e; }
  ws.onclose = () => failAll('Chrome closed');
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.id) { const p = pending.get(m.id); pending.delete(m.id); if (m.error) p?.reject(new Error(m.error.message)); else p?.resolve(m.result); return; }
    const p = m.params;
    if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning', 'assert'].includes(p.type)) logs.push({ type: p.type, text: p.args.map((a) => a.value ?? a.description).join(' ') });
    else if (m.method === 'Runtime.exceptionThrown') logs.push({ type: 'exception', text: p.exceptionDetails.exception?.description ?? p.exceptionDetails.text });
    // Chrome notes on every screenshot of a WebGL page that reading pixels is slow; that is the screenshot, not the page.
    else if (m.method === 'Log.entryAdded' && ['error', 'warning'].includes(p.entry.level) && !/GL Driver Message \(OpenGL, Performance/.test(p.entry.text)) logs.push({ type: p.entry.level, text: `${p.entry.text} ${p.entry.url ?? ''}`.trim() });
    else if (m.method === 'Inspector.targetCrashed') failAll('the page crashed');
  };

  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result.value;
  };
  try {
    const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
    ({ sessionId } = await send('Target.attachToTarget', { targetId, flatten: true }));
    for (const domain of ['Runtime', 'Log', 'Page', 'Inspector']) await send(`${domain}.enable`);
    await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: dpr, mobile: false });
  } catch (e) { await close(); throw e; }

  const open = async (url, ready, timeout) => {
    const { errorText } = await send('Page.navigate', { url });
    if (errorText) throw new Error(`${url}: ${errorText}`);
    for (const end = Date.now() + timeout; !(await evaluate(`location.href !== 'about:blank' && Boolean(${ready})`).catch(() => false));) {
      if (Date.now() > end) throw new Error(`${url} was not ready after ${timeout / 1000} s. ${logs.map((l) => l.text).join(' | ').slice(0, 1500)}`);
      await sleep(50);
    }
  };
  const loaded = 'document.readyState === "complete"';
  return {
    logs, evaluate, close, adapters: null, userDir, gpuLock: lock, said: () => stderr.trim(),
    async goto(url, ready = loaded, timeout = 60000) {
      if (!this.adapters) {
        await open(new URL(EMPTY, url).href, loaded, timeout);
        const adapters = await evaluate(ADAPTERS), real = Object.entries(adapters).filter(([, name]) => name && !SOFTWARE_ADAPTER_RE.test(name));
        if (cpu && real.length) throw new Error(`--cpu was asked for, but Chrome offers ${real.map(([api, name]) => `"${name}" for ${api}`).join(' and ')}`);
        if (requireHardware) {
          const sw = Object.entries(adapters).filter(([, name]) => !name || SOFTWARE_ADAPTER_RE.test(name));
          if (sw.length) throw new Error(`requireHardware was asked for, but Chrome resolved software/missing adapter(s): ${sw.map(([api, name]) => `${api}="${name || 'none'}"`).join(', ')}`);
        }
        this.adapters = adapters; logs.length = 0; // Chrome warns about the question itself
      }
      await open(url, ready, timeout);
    },
    async screenshot(file) {
      const { data } = await send('Page.captureScreenshot', { format: 'png' });
      if (file) { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, Buffer.from(data, 'base64')); }
      return data;
    },
  };
}
