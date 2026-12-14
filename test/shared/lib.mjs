// Engine-neutral helpers: meshes, cameras, pixel probes, and neutral GPU VRAM accounting. No engine code in here.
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

// ---------------------------------------------------------------------------
// Neutral WebGPU resource & VRAM accounting (`P-25`), installed before either engine starts.
// Separates asset VRAM (geometry/buffers + sampled material/env textures) from framebuffer/render-target VRAM.
// ---------------------------------------------------------------------------
const FORMAT_INFO = {
  'r8unorm': [1, 1, 1], 'r8snorm': [1, 1, 1], 'r8uint': [1, 1, 1], 'r8sint': [1, 1, 1], 'stencil8': [1, 1, 1],
  'r16uint': [2, 1, 1], 'r16sint': [2, 1, 1], 'r16float': [2, 1, 1],
  'rg8unorm': [2, 1, 1], 'rg8snorm': [2, 1, 1], 'rg8uint': [2, 1, 1], 'rg8sint': [2, 1, 1],
  'depth16unorm': [2, 1, 1],
  'r32uint': [4, 1, 1], 'r32sint': [4, 1, 1], 'r32float': [4, 1, 1],
  'rg16uint': [4, 1, 1], 'rg16sint': [4, 1, 1], 'rg16float': [4, 1, 1],
  'rgba8unorm': [4, 1, 1], 'rgba8unorm-srgb': [4, 1, 1], 'rgba8snorm': [4, 1, 1], 'rgba8uint': [4, 1, 1], 'rgba8sint': [4, 1, 1],
  'bgra8unorm': [4, 1, 1], 'bgra8unorm-srgb': [4, 1, 1],
  'rgb9e5ufloat': [4, 1, 1], 'rgb10a2uint': [4, 1, 1], 'rgb10a2unorm': [4, 1, 1], 'rg11b10ufloat': [4, 1, 1],
  'depth24plus': [4, 1, 1], 'depth24plus-stencil8': [4, 1, 1], 'depth32float': [4, 1, 1], 'depth32float-stencil8': [8, 1, 1],
  'rg32uint': [8, 1, 1], 'rg32sint': [8, 1, 1], 'rg32float': [8, 1, 1],
  'rgba16uint': [8, 1, 1], 'rgba16sint': [8, 1, 1], 'rgba16float': [8, 1, 1],
  'rgba32uint': [16, 1, 1], 'rgba32sint': [16, 1, 1], 'rgba32float': [16, 1, 1],
  // Compressed block formats: [bytesPerBlock, blockW, blockH]
  'bc1-rgba-unorm': [8, 4, 4], 'bc1-rgba-unorm-srgb': [8, 4, 4],
  'bc2-rgba-unorm': [16, 4, 4], 'bc2-rgba-unorm-srgb': [16, 4, 4],
  'bc3-rgba-unorm': [16, 4, 4], 'bc3-rgba-unorm-srgb': [16, 4, 4],
  'bc4-r-unorm': [8, 4, 4], 'bc4-r-snorm': [8, 4, 4],
  'bc5-rg-unorm': [16, 4, 4], 'bc5-rg-snorm': [16, 4, 4],
  'bc6h-rgb-ufloat': [16, 4, 4], 'bc6h-rgb-float': [16, 4, 4],
  'bc7-rgba-unorm': [16, 4, 4], 'bc7-rgba-unorm-srgb': [16, 4, 4],
  'etc2-rgb8unorm': [8, 4, 4], 'etc2-rgb8unorm-srgb': [8, 4, 4],
  'etc2-rgb8a1unorm': [8, 4, 4], 'etc2-rgb8a1unorm-srgb': [8, 4, 4],
  'etc2-rgba8unorm': [16, 4, 4], 'etc2-rgba8unorm-srgb': [16, 4, 4],
  'eac-r11unorm': [8, 4, 4], 'eac-r11snorm': [8, 4, 4],
  'eac-rg11unorm': [16, 4, 4], 'eac-rg11snorm': [16, 4, 4],
};

function formatBytesAndBlock(format) {
  if (!format) return [4, 1, 1];
  if (FORMAT_INFO[format]) return FORMAT_INFO[format];
  const astc = /^astc-(\d+)x(\d+)-/.exec(format);
  if (astc) return [16, Number(astc[1]), Number(astc[2])];
  return [4, 1, 1];
}

/** Accurate WebGPU texture byte estimator covering uncompressed, block-compressed, mipmaps, layers, and MSAA. */
export function estimateTextureBytes(desc) {
  if (!desc?.size) return 0;
  const s = desc.size;
  const w0 = Math.max(1, Array.isArray(s) ? (s[0] ?? 1) : (s.width ?? 1));
  const h0 = Math.max(1, Array.isArray(s) ? (s[1] ?? 1) : (s.height ?? 1));
  const layers = Math.max(1, Array.isArray(s) ? (s[2] ?? 1) : (s.depthOrArrayLayers ?? 1));
  const is3d = desc.dimension === '3d';
  const mips = Math.max(1, desc.mipLevelCount ?? 1);
  const samples = Math.max(1, desc.sampleCount ?? 1);
  const [bpb, bw, bh] = formatBytesAndBlock(desc.format);

  let total = 0;
  for (let m = 0; m < mips; m++) {
    const w = Math.max(1, w0 >> m);
    const h = Math.max(1, h0 >> m);
    const d = is3d ? Math.max(1, layers >> m) : layers;
    const blocksX = Math.ceil(w / bw);
    const blocksY = Math.ceil(h / bh);
    total += blocksX * blocksY * d * bpb * samples;
  }
  return total;
}

const TRANSIENT_RT_FORMATS = new Set([
  'rgba16float', 'rg11b10ufloat', 'r16float', 'rg16float', 'r32uint', 'r32float', 'rgba32float',
]);

/**
 * Classifies a `GPUTextureDescriptor` neutrally as `'renderTarget'` (framebuffer / depth / shadow / MSAA / post-FX)
 * vs `'asset'` (material maps, procedural arrays, HDRI/IBL). Identical rule applied to both Gelatin and Three.js.
 */
export function classifyTexture(desc) {
  const fmt = desc?.format ?? '';
  const usage = desc?.usage ?? 0;
  const RENDER_ATTACHMENT = globalThis.GPUTextureUsage?.RENDER_ATTACHMENT ?? 0x10;
  const COPY_DST = globalThis.GPUTextureUsage?.COPY_DST ?? 0x02;
  const STORAGE_BINDING = globalThis.GPUTextureUsage?.STORAGE_BINDING ?? 0x08;
  const isRenderAttachment = Boolean(usage & RENDER_ATTACHMENT);
  const isCopyDst = Boolean(usage & COPY_DST);
  const isStorage = Boolean(usage & STORAGE_BINDING);

  if (fmt.startsWith('depth') || fmt.startsWith('stencil')) return 'renderTarget';
  if ((desc?.sampleCount ?? 1) > 1) return 'renderTarget';
  if (isRenderAttachment && !isCopyDst && !isStorage) return 'renderTarget';
  if (isRenderAttachment && TRANSIENT_RT_FORMATS.has(fmt) && !isCopyDst) return 'renderTarget';
  return 'asset';
}

const toMB = (bytes) => Number((bytes / 1048576).toFixed(2));

export const gpu = {
  live: new Map(),
  meta: new Map(),
  bytes: 0,
  assetBytes: 0,
  renderTargetBytes: 0,
  bufferBytes: 0,
  textureBytes: 0,
  peakBytes: 0,
  peakAssetBytes: 0,
  peakRenderTargetBytes: 0,
  errors: [],
  devices: [],
  hooked: false,
  resetPeak() {
    this.peakBytes = this.bytes;
    this.peakAssetBytes = this.assetBytes;
    this.peakRenderTargetBytes = this.renderTargetBytes;
  },
  snapshot() {
    return {
      totalBytes: this.bytes,
      assetBytes: this.assetBytes,
      renderTargetBytes: this.renderTargetBytes,
      bufferBytes: this.bufferBytes,
      textureBytes: this.textureBytes,
      peakBytes: this.peakBytes,
      peakAssetBytes: this.peakAssetBytes,
      peakRenderTargetBytes: this.peakRenderTargetBytes,
      liveCount: this.live.size,
      totalMB: toMB(this.bytes),
      assetMB: toMB(this.assetBytes),
      renderTargetMB: toMB(this.renderTargetBytes),
      bufferMB: toMB(this.bufferBytes),
      textureMB: toMB(this.textureBytes),
      peakMB: toMB(this.peakBytes),
      peakAssetMB: toMB(this.peakAssetBytes),
      peakRenderTargetMB: toMB(this.peakRenderTargetBytes),
    };
  },
  deltaFrom(base) {
    const cur = this.snapshot();
    const b = base ?? { totalBytes: 0, assetBytes: 0, renderTargetBytes: 0, bufferBytes: 0, textureBytes: 0 };
    const totalBytes = Math.max(0, cur.totalBytes - b.totalBytes);
    const assetBytes = Math.max(0, cur.assetBytes - b.assetBytes);
    const renderTargetBytes = Math.max(0, cur.renderTargetBytes - b.renderTargetBytes);
    const bufferBytes = Math.max(0, cur.bufferBytes - b.bufferBytes);
    const textureBytes = Math.max(0, cur.textureBytes - b.textureBytes);
    const peakTotalBytes = Math.max(totalBytes, cur.peakBytes - b.totalBytes);
    const peakAssetBytes = Math.max(assetBytes, cur.peakAssetBytes - b.assetBytes);
    const peakRenderTargetBytes = Math.max(renderTargetBytes, cur.peakRenderTargetBytes - b.renderTargetBytes);
    return {
      totalBytes,
      assetBytes,
      renderTargetBytes,
      bufferBytes,
      textureBytes,
      peakTotalBytes,
      peakAssetBytes,
      peakRenderTargetBytes,
      totalMB: toMB(totalBytes),
      assetMB: toMB(assetBytes),
      renderTargetMB: toMB(renderTargetBytes),
      bufferMB: toMB(bufferBytes),
      textureMB: toMB(textureBytes),
      peakTotalMB: toMB(peakTotalBytes),
      peakAssetMB: toMB(peakAssetBytes),
      peakRenderTargetMB: toMB(peakRenderTargetBytes),
    };
  },
};

function trackAlloc(resource, bytes, kind, category) {
  gpu.live.set(resource, bytes);
  gpu.meta.set(resource, { bytes, kind, category });
  gpu.bytes += bytes;
  if (kind === 'buffer') gpu.bufferBytes += bytes;
  else gpu.textureBytes += bytes;
  if (category === 'asset') gpu.assetBytes += bytes;
  else gpu.renderTargetBytes += bytes;
  if (gpu.bytes > gpu.peakBytes) gpu.peakBytes = gpu.bytes;
  if (gpu.assetBytes > gpu.peakAssetBytes) gpu.peakAssetBytes = gpu.assetBytes;
  if (gpu.renderTargetBytes > gpu.peakRenderTargetBytes) gpu.peakRenderTargetBytes = gpu.renderTargetBytes;
}

function trackFree(resource) {
  const m = gpu.meta.get(resource);
  if (!m) return;
  gpu.live.delete(resource);
  gpu.meta.delete(resource);
  gpu.bytes = Math.max(0, gpu.bytes - m.bytes);
  if (m.kind === 'buffer') gpu.bufferBytes = Math.max(0, gpu.bufferBytes - m.bytes);
  else gpu.textureBytes = Math.max(0, gpu.textureBytes - m.bytes);
  if (m.category === 'asset') gpu.assetBytes = Math.max(0, gpu.assetBytes - m.bytes);
  else gpu.renderTargetBytes = Math.max(0, gpu.renderTargetBytes - m.bytes);
}

export function hookGpu({
  DeviceCtor = globalThis.GPUDevice,
  BufferCtor = globalThis.GPUBuffer,
  TextureCtor = globalThis.GPUTexture,
  AdapterCtor = globalThis.GPUAdapter,
  force = false,
} = {}) {
  if (!DeviceCtor) return;
  if (gpu.hooked && !force) return;
  gpu.hooked = true;

  const D = DeviceCtor.prototype;
  const origBuf = D.createBuffer;
  D.createBuffer = function (d) {
    const r = origBuf.call(this, d);
    trackAlloc(r, Number(d?.size ?? 0), 'buffer', 'asset');
    return r;
  };
  const origTex = D.createTexture;
  D.createTexture = function (d) {
    const r = origTex.call(this, d);
    trackAlloc(r, estimateTextureBytes(d), 'texture', classifyTexture(d));
    return r;
  };
  for (const Ctor of [BufferCtor, TextureCtor]) {
    if (!Ctor?.prototype?.destroy) continue;
    const o = Ctor.prototype.destroy;
    Ctor.prototype.destroy = function () {
      trackFree(this);
      return o.call(this);
    };
  }
  const dd = D.destroy;
  D.destroy = function () {
    gpu.live.clear();
    gpu.meta.clear();
    gpu.bytes = 0;
    gpu.assetBytes = 0;
    gpu.renderTargetBytes = 0;
    gpu.bufferBytes = 0;
    gpu.textureBytes = 0;
    return dd.call(this);
  };
  if (AdapterCtor?.prototype?.requestDevice) {
    const rq = AdapterCtor.prototype.requestDevice;
    AdapterCtor.prototype.requestDevice = async function (...a) {
      const d = await rq.apply(this, a);
      gpu.devices.push(d);
      d.addEventListener?.('uncapturederror', (e) => gpu.errors.push(e.error.message.slice(0, 300)));
      return d;
    };
  }
}
