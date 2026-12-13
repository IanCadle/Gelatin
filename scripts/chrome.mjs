// The one Chrome launcher and the one small file server, used by every script that needs a real browser.
// `cpu: true` (--cpu on the command line) draws on the processor, for WebGPU and WebGL 2, and stops before the page
// is opened when Chrome offers the graphics card for either of them.
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const flag = (name) => process.argv.includes(name);
export const option = (name, fallback) => { const i = process.argv.indexOf(name); return i < 0 ? fallback : process.argv[i + 1]; };

const MIME = {
  '.html': 'text/html; charset=utf-8', '.mjs': 'application/javascript; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.txt': 'text/plain; charset=utf-8', '.wgsl': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm', '.png': 'image/png', '.svg': 'image/svg+xml', '.glb': 'model/gltf-binary',
};

/**
 * Serves the repository on 127.0.0.1. `pages` maps an address to text kept in memory, `folders` maps an address
 * prefix to another folder.
 */
export async function serve({ port = 0, pages = {}, folders = {} } = {}) {
  const server = http.createServer((req, res) => {
    const send = (status, body, type = 'text/plain; charset=utf-8') => { res.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-cache' }); res.end(body); };
    try {
      const url = decodeURIComponent((req.url || '/').split('?')[0]);
      if (url === '/favicon.ico') return send(204, '');
      if (url === EMPTY) return send(200, '', MIME['.html']);
      if (pages[url] !== undefined) return send(200, pages[url], MIME[path.extname(url)] ?? MIME['.html']);
      const prefix = Object.keys(folders).find((p) => url.startsWith(p)) ?? '/', base = folders[prefix] ?? ROOT;
      let file = path.join(base, url === '/' ? 'examples/index.html' : url.slice(prefix.length));
      if (path.relative(base, file).startsWith('..')) return send(403, 'Forbidden');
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
  const found = names.find((p) => p && fs.existsSync(p));
  if (!found) throw new Error('Chrome was not found. Set GELATIN_CHROME to its path.');
  return found;
}

// Chrome on Windows offers no SwiftShader adapter for WebGPU while WebGL uses SwiftShader too. WARP, the software
// renderer of Windows, takes WebGL there. Without a flag for it, WebGL would use the graphics card.
// On Linux the page itself must be drawn with Vulkan too, or the first WebGPU picture on a page ends Chrome's graphics process.
const CPU_ARGS = ['--use-webgpu-adapter=swiftshader', '--use-gl=angle', '--enable-unsafe-swiftshader', `--use-angle=${process.platform === 'win32' ? 'd3d11-warp' : 'swiftshader'}`,
  ...(process.platform === 'linux' ? ['--enable-features=Vulkan', '--use-vulkan=swiftshader'] : [])];
const SOFTWARE = /swiftshader|basic render|warp|llvmpipe/i;
const ADAPTERS = `(async () => {
  const name = async (o) => { const i = (await navigator.gpu?.requestAdapter(o))?.info; return i ? [i.vendor, i.architecture, i.device, i.description].join(' ').trim() || 'unnamed' : ''; };
  const gl = new OffscreenCanvas(1, 1).getContext('webgl2'), ext = gl?.getExtension('WEBGL_debug_renderer_info');
  const names = { WebGPU: await name(), 'WebGPU (fast)': await name({ powerPreference: 'high-performance' }), 'WebGL 2': gl ? gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : '' };
  gl?.getExtension('WEBGL_lose_context')?.loseContext(); return names;
})()`;

/**
 * Starts a headless Chrome with one page.
 * goto(url, ready): loads an address and waits until the expression `ready` is true in the page.
 * adapters: what draws, by name, '' for what Chrome does not offer. Known after the first goto.
 * said(): the last lines that Chrome itself wrote, for when its graphics process ends.
 * evaluate(code), screenshot(file?) -> base64 PNG, logs: [{ type, text }] of warnings, errors and uncaught exceptions.
 */
export async function openChrome({ cpu = false, width = 1280, height = 720, uncapped = false } = {}) {
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-chrome-'));
  const proc = spawn(findChrome(), [
    '--headless=new', '--enable-unsafe-webgpu', ...(cpu ? CPU_ARGS : []),
    ...(uncapped ? ['--disable-gpu-vsync', '--disable-frame-rate-limit'] : []),
    ...(process.platform === 'linux' ? ['--no-sandbox'] : []), // the sandbox needs rights that a CI container does not have
    `--window-size=${width},${height}`, '--remote-debugging-port=0', `--user-data-dir=${userDir}`,
    '--no-first-run', '--no-default-browser-check', 'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
  let stderr = '', ws = null;
  proc.stderr.on('data', (c) => { stderr = (stderr + c).slice(-1200); });

  const close = async () => {
    if (ws?.readyState === WebSocket.OPEN) await Promise.race([send('Browser.close').catch(() => { /* it closes before it answers */ }), sleep(2000)]);
    ws?.close(); proc.kill(); await sleep(250);
    try { fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); } catch { /* Windows may hold the profile a little longer; it is in the temp folder */ }
  };

  let id = 0, sessionId;
  const pending = new Map(), logs = [];
  const send = (method, params = {}, session = sessionId) => new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params, ...(session && { sessionId: session }) }));
  });
  const failAll = (why) => { for (const p of pending.values()) p.reject(new Error(why)); pending.clear(); };

  try {
    let address;
    for (const end = Date.now() + 30000; !address;) {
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
    await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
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
    logs, evaluate, close, adapters: null, said: () => stderr.trim(),
    async goto(url, ready = loaded, timeout = 60000) {
      if (!this.adapters) {
        await open(new URL(EMPTY, url).href, loaded, timeout);
        const adapters = await evaluate(ADAPTERS), real = Object.entries(adapters).filter(([, name]) => name && !SOFTWARE.test(name));
        if (cpu && real.length) throw new Error(`--cpu was asked for, but Chrome offers ${real.map(([api, name]) => `"${name}" for ${api}`).join(' and ')}`);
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
