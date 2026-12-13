// Engine-neutral helpers: meshes, cameras, pixel probes. No engine code in here.
/** On the processor a frame takes a fraction of a second, so long repetitions are cut down and speeds are not judged. */
export const SLOW = new URLSearchParams(globalThis.location?.search).has('cpu');
export const W = 640, H = 360;
export class Unsupported extends Error {}
export const raf = () => new Promise((r) => requestAnimationFrame(r));
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };

export function box(w = 1, h = 1, d = 1) {
  const P = [], N = [], U = [], I = [];
  for (const [n, u, v] of [[[1,0,0],[0,0,-1],[0,1,0]],[[-1,0,0],[0,0,1],[0,1,0]],[[0,1,0],[1,0,0],[0,0,-1]],[[0,-1,0],[1,0,0],[0,0,1]],[[0,0,1],[1,0,0],[0,1,0]],[[0,0,-1],[-1,0,0],[0,1,0]]]) {
    const b = P.length / 3, s = [w / 2, h / 2, d / 2];
    for (const [a, c] of [[-1,-1],[1,-1],[1,1],[-1,1]]) { for (let k = 0; k < 3; k++) P.push((n[k] + u[k] * a + v[k] * c) * s[k]); N.push(...n); U.push((a + 1) / 2, (c + 1) / 2); }
    I.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  return { P, N, U, I };
}
export function sphere(r = 1, seg = 48, rings = 32) {
  const P = [], N = [], U = [], I = [];
  for (let j = 0; j <= rings; j++) for (let i = 0; i <= seg; i++) {
    const t = (j / rings) * Math.PI, p = (i / seg) * 2 * Math.PI, n = [Math.sin(t) * Math.cos(p), Math.cos(t), -Math.sin(t) * Math.sin(p)];
    P.push(n[0] * r, n[1] * r, n[2] * r); N.push(...n); U.push(i / seg, 1 - j / rings);
  }
  for (let j = 0; j < rings; j++) for (let i = 0; i < seg; i++) { const a = j * (seg + 1) + i, b = a + seg + 1; if (j) I.push(a, b, a + 1); if (j < rings - 1) I.push(a + 1, b, b + 1); }
  return { P, N, U, I };
}
// Facing +Z, UV (0,0) at bottom-left. n>1 subdivides.
export function quad(w = 1, h = 1, n = 1) {
  const P = [], N = [], U = [], I = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) { P.push((i / n - .5) * w, (j / n - .5) * h, 0); N.push(0, 0, 1); U.push(i / n, j / n); }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i, b = a + n + 1; I.push(a, a + 1, b + 1, a, b + 1, b); }
  return { P, N, U, I };
}
export const floor = (s = 40) => box(s, .2, s); // place at y=-0.1 so the top is y=0

export function image(w, h, fn) { const d = new Uint8Array(w * h * 4); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d.set(fn(x, y), (y * w + x) * 4); return { rgba: d, width: w, height: h }; }

export class Cam {
  constructor(c) { Object.assign(this, { fov: 45, near: .1, far: 200, up: [0, 1, 0] }, c); }
  project(p) { // world -> pixel [x, y, viewDepth]
    const f = norm(sub(this.target, this.eye)), r = norm(cross(f, this.up)), u = cross(r, f), d = sub(p, this.eye), z = dot(d, f), a = W / H;
    const hh = this.ortho ? this.ortho / 2 : Math.tan(this.fov * Math.PI / 360) * z;
    return [(dot(d, r) / (hh * a) * .5 + .5) * W, (.5 - dot(d, u) / hh * .5) * H, z];
  }
}
export class Shot { // RGBA snapshot of the canvas
  constructor(d) { this.d = d; }
  at(x, y, r = 2) { const s = [0, 0, 0]; let n = 0; for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) { const X = Math.round(x) + i, Y = Math.round(y) + j; if (X < 0 || Y < 0 || X >= W || Y >= H) continue; const o = (Y * W + X) * 4; s[0] += this.d[o]; s[1] += this.d[o + 1]; s[2] += this.d[o + 2]; n++; } return s.map((v) => +(v / (n || 1)).toFixed(1)); }
  lum(x, y, r) { const c = this.at(x, y, r); return +(c[0] * .2126 + c[1] * .7152 + c[2] * .0722).toFixed(1); }
  count(fn) { let n = 0; for (let i = 0; i < this.d.length; i += 4) if (fn(this.d[i], this.d[i + 1], this.d[i + 2], (i / 4) % W, (i / 4 / W) | 0)) n++; return n; }
  diff(b, t = 24) { let n = 0; for (let i = 0; i < this.d.length; i += 4) if (Math.max(Math.abs(this.d[i] - b.d[i]), Math.abs(this.d[i + 1] - b.d[i + 1]), Math.abs(this.d[i + 2] - b.d[i + 2])) > t) n++; return n; }
}
export const isRed = (r, g, b) => r > 70 && r > g * 1.6 && r > b * 1.6;
export const isGreen = (r, g, b) => g > 60 && g > r * 1.4 && g > b * 1.4;
export const isBlue = (r, g, b) => b > 60 && b > r * 1.4 && b > g * 1.25;
export const C = { red: [.8, .02, .02], green: [.02, .6, .02], blue: [.02, .05, .8], white: [.8, .8, .8], grey: [.35, .35, .35] };

// GPU resource accounting, installed before either engine starts.
export const gpu = { live: new Map(), bytes: 0, errors: [], devices: [] };
export function hookGpu() {
  if (!globalThis.GPUDevice) return;
  const D = GPUDevice.prototype, sz = (d) => { const s = d.size, a = Array.isArray(s) ? s : [s.width, s.height ?? 1, s.depthOrArrayLayers ?? 1]; return a[0] * (a[1] ?? 1) * (a[2] ?? 1) * 4 * (d.sampleCount ?? 1); };
  for (const [k, f] of [['createBuffer', (d) => d.size], ['createTexture', sz]]) { const o = D[k]; D[k] = function (d) { const r = o.call(this, d), b = f(d); gpu.live.set(r, b); gpu.bytes += b; return r; }; }
  for (const P of [GPUBuffer.prototype, GPUTexture.prototype]) { const o = P.destroy; P.destroy = function () { if (gpu.live.has(this)) { gpu.bytes -= gpu.live.get(this); gpu.live.delete(this); } return o.call(this); }; }
  const dd = D.destroy; D.destroy = function () { gpu.live.clear(); gpu.bytes = 0; return dd.call(this); };
  const rq = GPUAdapter.prototype.requestDevice; GPUAdapter.prototype.requestDevice = async function (...a) { const d = await rq.apply(this, a); gpu.devices.push(d); d.addEventListener('uncapturederror', (e) => gpu.errors.push(e.error.message.slice(0, 300))); return d; };
}
