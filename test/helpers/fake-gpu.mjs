// Pure-JS stand-in for WebGPU. No graphics card is touched. Records bytes, destroys, binds, submits.
export const V3 = '../v3/';
globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUBufferUsage = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
globalThis.GPUMapMode = { READ: 1, WRITE: 2 };
let uid = 0;
export const log = { submits: 0, errors: [], shaderLayers: [], draws: [] };
export function makeDevice(o = {}) {
  let lose; const lost = new Promise((r) => { lose = r; });
  const buf = (d) => ({ kind: 'buffer', id: ++uid, size: d.size, usage: d.usage, mem: new Uint8Array(d.size), destroyed: false,
    destroy() { this.destroyed = true; }, async mapAsync() {}, getMappedRange(a = 0, n) { return this.mem.buffer.slice(a, n ? a + n : undefined); }, unmap() {} });
  const tex = (d) => ({ kind: 'texture', id: ++uid, d, destroyed: false, destroy() { this.destroyed = true; }, createView(v) { return { kind: 'view', tex: this, v }; } });
  const resOf = (e) => e.resource?.buffer ?? e.resource?.tex ?? null;
  const pass = (used) => new Proxy({}, { get: (_, k) => (...a) => {
    if (k === 'setBindGroup' && a[1]?.entries) for (const e of a[1].entries) { const r = resOf(e); if (r) used.add(r); }
    if (k === 'setVertexBuffer' && a[1]) used.add(a[1]);
    if (k === 'setIndexBuffer' && a[0]) used.add(a[0]);
    if (k === 'drawIndexed' || k === 'draw') log.draws.push([k, ...a]);
  } });
  const workDone = o.workDone ?? (() => new Promise((r) => setTimeout(r, 1)));
  const queue = {
    writeBuffer(b, off, data, dOff = 0, size) {
      if (b.destroyed) log.errors.push(`writeBuffer on destroyed buffer #${b.id}`);
      const isV = ArrayBuffer.isView(data), el = isV ? (data.BYTES_PER_ELEMENT ?? 1) : 1;
      const base = isV ? data.byteOffset : 0, len = isV ? data.byteLength : data.byteLength;
      const n = size === undefined ? len - dOff * el : size * el;
      if (off + n > b.size) { log.errors.push(`writeBuffer overflow buffer #${b.id} size ${b.size} off ${off} n ${n}`); return; }
      b.mem.set(new Uint8Array(isV ? data.buffer : data, base + dOff * el, n), off);
    },
    writeTexture() {}, copyExternalImageToTexture() {},
    submit(cbs) { log.submits++; for (const c of cbs) for (const r of c.used) if (r.destroyed) log.errors.push(`submit uses destroyed ${r.kind} #${r.id}`); },
    onSubmittedWorkDone: workDone,
  };
  return { lost, lose, queue, limits: { maxTextureDimension2D: 8192, maxTextureArrayLayers: 2048, maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30, maxUniformBufferBindingSize: 65536, ...o.limits }, features: new Set(),
    createBuffer: buf, createTexture: tex, createSampler: () => ({ kind: 'sampler' }),
    createBindGroupLayout: (d) => ({ kind: 'bgl', ...d }), createPipelineLayout: (d) => ({ kind: 'pl', ...d }),
    createBindGroup: (d) => ({ kind: 'bg', ...d, entries: d.entries }),
    createShaderModule: (d) => { log.shaderLayers.push(d.code); return { code: d.code, getCompilationInfo: async () => ({ messages: [] }) }; },
    createRenderPipeline: (d) => ({ kind: 'rp', d, getBindGroupLayout: () => ({}) }), createComputePipeline: (d) => ({ kind: 'cp', d, getBindGroupLayout: () => ({}) }),
    createRenderPipelineAsync: async (d) => ({ kind: 'rp', d, getBindGroupLayout: () => ({}) }), createComputePipelineAsync: async (d) => ({ kind: 'cp', d, getBindGroupLayout: () => ({}) }),
    createCommandEncoder: () => { const used = new Set(); return { beginRenderPass: () => pass(used), beginComputePass: () => pass(used),
      copyBufferToBuffer(a, b, c) { used.add(a); if (c?.kind) used.add(c); }, copyTextureToTexture() {}, copyTextureToBuffer() {}, clearBuffer() {}, finish: () => ({ used }) }; },
    pushErrorScope() {}, popErrorScope: async () => null, addEventListener() {}, destroy() { this.isDestroyed = true; } };
}
export const devices = [];
export function install(o = {}) {
  const gpu = { getPreferredCanvasFormat: () => 'bgra8unorm', requestAdapter: async () => ({ limits: {}, info: {}, requestDevice: async () => { const d = makeDevice(o); devices.push(d); return d; } }) };
  Object.defineProperty(globalThis, 'navigator', { value: { gpu, userAgent: 'node' }, configurable: true });
}
export function canvas(w = 320, h = 180) {
  const swap = { kind: 'texture', id: -1, createView: () => ({ kind: 'view' }) };
  return { width: w, height: h, clientWidth: w, clientHeight: h, style: {}, addEventListener() {}, removeEventListener() {}, setAttribute() {}, getAttribute: () => null,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: w, height: h }),
    getContext: (k) => (k === 'webgpu' ? { configure() {}, unconfigure() {}, getCurrentTexture: () => swap } : null) };
}
