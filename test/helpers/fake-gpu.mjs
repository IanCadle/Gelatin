// Pure-JS stand-in for WebGPU. No graphics card is touched, and nothing is drawn. It keeps the bytes of every
// buffer, remembers which images ended up in every texture layer, records each draw with everything bound to it,
// and reports the mistakes a real device would report (log.errors).
//   install(); const r = new WebGpuCinemaRenderer(); await r.init(canvas()); ... log.errors, log.calls, memory()
// `drawnObjects()` in ./drawn.mjs turns log.calls into "what object X looks like on the graphics card".
import { createHash } from 'node:crypto';

/** Repo root as seen from a file in test/: `await import(V3 + 'src/index.mjs')`. */
export const V3 = '../';
globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUBufferUsage = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
globalThis.GPUMapMode = { READ: 1, WRITE: 2 };

let uid = 0;
/** draws: ['drawIndexed', ...args]. calls: the same draws with their pass, pipeline, bind groups and buffers. */
export const log = { submits: 0, errors: [], shaderLayers: [], draws: [], calls: [] };
export const hash = (...parts) => { const h = createHash('md5'); for (const p of parts) h.update(ArrayBuffer.isView(p) ? new Uint8Array(p.buffer, p.byteOffset, p.byteLength) : p instanceof ArrayBuffer ? new Uint8Array(p) : String(p)); return h.digest('hex').slice(0, 10); };
const extent = (s) => (Array.isArray(s) ? [s[0], s[1] ?? 1, s[2] ?? 1] : [s.width, s.height ?? 1, s.depthOrArrayLayers ?? 1]);
const images = new WeakMap();
const imageTag = (s) => { const d = s.data ?? s.rgba; if (d) return hash(s.width, s.height, d); if (!images.has(s)) images.set(s, `image#${++uid}`); return images.get(s); };

/** Options: limits, workDone() (when the card "finishes"), shaderError(code) => message, readTexel(texture, origin) => u32. */
export function makeDevice(o = {}) {
  let done, dead = false; const lost = new Promise((r) => { done = r; }), lose = (info) => { dead = true; live.clear(); done(info); };
  // A lost device accepts everything, reports nothing and holds nothing. What it made fits no other device.
  const live = new Set(), err = (m) => { if (!dead) log.errors.push(m); };
  const foreign = (what, r) => { if (r?.live && r.live !== live) err(`${what}: ${r.kind} #${r.id} belongs to another device`); };
  const limits = { maxTextureDimension2D: 8192, maxTextureArrayLayers: 2048, maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30, maxUniformBufferBindingSize: 65536, maxSampledTexturesPerShaderStage: 16, maxStorageBuffersPerShaderStage: 8, maxUniformBuffersPerShaderStage: 12, ...o.limits };

  const buf = (d) => {
    if (!(d.size <= limits.maxBufferSize)) err(`createBuffer size ${d.size} is over the limit`);
    const ranges = [];
    const b = { kind: 'buffer', live, id: ++uid, size: d.size, usage: d.usage, mem: new Uint8Array(d.size), destroyed: false,
      destroy() { this.destroyed = true; live.delete(this); },
      async mapAsync() { if (this.destroyed || dead) throw new Error(`mapAsync on destroyed buffer #${this.id}`); },
      getMappedRange(a = 0, n) { const ab = this.mem.buffer.slice(a, n ? a + n : undefined); ranges.push([a, ab]); return ab; },
      unmap() { for (const [a, ab] of ranges.splice(0)) this.mem.set(new Uint8Array(ab), a); } };
    if (!dead) live.add(b); return b;
  };
  const tex = (d) => {
    const [w, h, layers] = extent(d.size);
    if (w > limits.maxTextureDimension2D || h > limits.maxTextureDimension2D) err(`createTexture ${w}x${h} is over the limit`);
    if (layers > limits.maxTextureArrayLayers) err(`createTexture with ${layers} layers is over the limit`);
    // content: "layer/mip" -> which source images this picture was made from
    const t = { kind: 'texture', live, usage: d.usage, id: ++uid, d, format: d.format, width: w, height: h, layers, sampleCount: d.sampleCount ?? 1, bytes: w * h * layers * 4 * (d.sampleCount ?? 1), content: new Map(), destroyed: false,
      destroy() { this.destroyed = true; live.delete(this); },
      createView(v) {
        if ((v?.baseArrayLayer ?? 0) + (v?.arrayLayerCount ?? 1) > layers) err(`view of layer ${v.baseArrayLayer}+${v.arrayLayerCount} in texture #${t.id} with ${layers} layers`);
        return { kind: 'view', tex: t, v, format: v?.format ?? t.format };
      } };
    if (!dead) live.add(t); return t;
  };
  const at = (v) => `${v.v?.baseArrayLayer ?? 0}/${v.v?.baseMipLevel ?? 0}`;
  const resOf = (e) => e.resource?.buffer ?? e.resource?.tex ?? null;
  const viewFormat = (v) => v?.v?.format ?? v?.format ?? v?.tex?.format ?? null;
  const viewSamples = (v) => v?.tex?.sampleCount ?? v?.tex?.d?.sampleCount ?? v?.sampleCount ?? null;
  const hasStencilAspect = (f) => f === 'depth24plus-stencil8' || f === 'depth32float-stencil8' || f === 'stencil8';
  const STAGES = [['vertex', GPUShaderStage.VERTEX], ['fragment', GPUShaderStage.FRAGMENT], ['compute', GPUShaderStage.COMPUTE]];
  const pipelineLayout = (d) => {
    const bgls = d?.bindGroupLayouts ?? [];
    for (const [stage, bit] of STAGES) {
      let sampled = 0, storage = 0, uniform = 0;
      for (const bgl of bgls) {
        for (const e of bgl?.entries ?? []) {
          if (!((e.visibility ?? 0) & bit)) continue;
          if (e.texture) sampled++;
          if (e.buffer) {
            const t = e.buffer.type ?? 'uniform';
            if (t === 'uniform') uniform++;
            else if (t === 'storage' || t === 'read-only-storage') storage++;
          }
        }
      }
      if (sampled > limits.maxSampledTexturesPerShaderStage) err(`createPipelineLayout: ${stage} stage uses ${sampled} sampled textures (limit ${limits.maxSampledTexturesPerShaderStage})`);
      if (storage > limits.maxStorageBuffersPerShaderStage) err(`createPipelineLayout: ${stage} stage uses ${storage} storage buffers (limit ${limits.maxStorageBuffersPerShaderStage})`);
      if (uniform > limits.maxUniformBuffersPerShaderStage) err(`createPipelineLayout: ${stage} stage uses ${uniform} uniform buffers (limit ${limits.maxUniformBuffersPerShaderStage})`);
    }
    return { kind: 'pl', ...d };
  };
  const checkCanvasView = (v, role) => {
    const ctx = v?.tex?._canvasCtx;
    if (!ctx) return;
    const fmt = viewFormat(v), texFmt = v.tex.format, cfgFmt = ctx.format;
    if (texFmt !== cfgFmt) err(`beginRenderPass: canvas ${role} texture format ${texFmt} differs from configured format ${cfgFmt}`);
    else if (fmt && fmt !== cfgFmt && !ctx.viewFormats?.has(fmt)) err(`beginRenderPass: canvas ${role} view format ${fmt} differs from configured format ${cfgFmt}`);
  };
  const validateRenderPass = (d) => {
    const colors = d?.colorAttachments ?? [], colorFormats = [];
    let sampleCount = null;
    const checkSample = (v, role) => {
      const sc = viewSamples(v);
      if (sc == null) return;
      if (sampleCount === null) sampleCount = sc;
      else if (sc !== sampleCount) err(`beginRenderPass: ${role} sampleCount ${sc} differs from pass sampleCount ${sampleCount}`);
    };
    for (let i = 0; i < colors.length; i++) {
      const a = colors[i];
      if (!a) { colorFormats.push(null); continue; }
      checkCanvasView(a.view, `colorAttachments[${i}]`);
      const fmt = viewFormat(a.view);
      colorFormats.push(fmt);
      checkSample(a.view, `colorAttachments[${i}]`);
      if (a.resolveTarget) {
        checkCanvasView(a.resolveTarget, `colorAttachments[${i}].resolveTarget`);
        const rFmt = viewFormat(a.resolveTarget);
        if (fmt && rFmt && rFmt !== fmt) err(`beginRenderPass: colorAttachments[${i}] resolveTarget format ${rFmt} differs from view format ${fmt}`);
      }
    }
    const ds = d?.depthStencilAttachment ?? null;
    let depthStencilFormat = null;
    if (ds) {
      depthStencilFormat = viewFormat(ds.view);
      checkSample(ds.view, 'depthStencilAttachment');
      if (hasStencilAspect(depthStencilFormat)) {
        if (ds.stencilReadOnly) {
          if (ds.stencilLoadOp !== undefined || ds.stencilStoreOp !== undefined) err(`beginRenderPass: ${depthStencilFormat} depthStencilAttachment has stencilReadOnly: true with stencilLoadOp/stencilStoreOp`);
        } else {
          if (!ds.stencilLoadOp) err(`beginRenderPass: ${depthStencilFormat} depthStencilAttachment missing stencilLoadOp`);
          if (!ds.stencilStoreOp) err(`beginRenderPass: ${depthStencilFormat} depthStencilAttachment missing stencilStoreOp`);
        }
      }
    }
    return { colorFormats, depthStencilFormat, sampleCount: sampleCount ?? 1, hasDepth: Boolean(ds) };
  };

  // One encoder's work. `ops` run in order at submit, as on a real queue; `used` is what must still be alive then.
  const pass = (cmd, desc, compute, rpLayout = null) => {
    const st = { pipeline: null, groups: [], vertexBuffers: [], indexBuffer: null };
    const checkRenderPipeline = (p) => {
      if (compute || !p?.d || !rpLayout) return;
      const d = p.d, label = desc?.label ? `pass "${desc.label}"` : 'render pass';
      const pipeDepth = d.depthStencil?.format ?? null;
      const passDepth = rpLayout.hasDepth ? rpLayout.depthStencilFormat : null;
      if (rpLayout.hasDepth && passDepth !== null) {
        if (pipeDepth !== passDepth) err(`setPipeline (${label}): pipeline depthStencil.format ${pipeDepth ?? 'none'} differs from pass depth format ${passDepth}`);
      } else if (!rpLayout.hasDepth && pipeDepth !== null) {
        err(`setPipeline (${label}): pipeline expects depthStencil.format ${pipeDepth} but pass has no depthStencilAttachment`);
      }
      const pipeTargets = (d.fragment?.targets ?? []).map((t) => (t ? t.format : null));
      const passColors = rpLayout.colorFormats;
      const n = Math.max(passColors.length, pipeTargets.length);
      for (let i = 0; i < n; i++) {
        const pf = passColors[i] ?? null, tf = pipeTargets[i] ?? null;
        if (pf === null && desc?.colorAttachments?.[i]) continue;
        if (pf !== tf) err(`setPipeline (${label}): color target ${i} format ${tf ?? 'none'} differs from pass color attachment format ${pf ?? 'none'}`);
      }
      const pipeSamples = d.multisample?.count ?? 1;
      if (pipeSamples !== rpLayout.sampleCount) err(`setPipeline (${label}): pipeline multisample.count ${pipeSamples} differs from pass sampleCount ${rpLayout.sampleCount}`);
    };
    const check = (k) => {
      const want = st.pipeline?.d?.layout?.bindGroupLayouts;
      if (!st.pipeline) err(`${k} without a pipeline`);
      want?.forEach((l, i) => { if (!st.groups[i]) err(`${k}: pipeline needs bind group ${i}, none is set`); else if (st.groups[i].layout !== l) err(`${k}: bind group ${i} does not fit the pipeline`); });
    };
    const draw = (k) => (...a) => {
      log.draws.push([k, ...a]); check(k);
      const ib = st.indexBuffer;
      if (k.startsWith('drawIndexed') && !ib) err(`${k} without an index buffer`);
      const shape = st.pipeline?.d?.primitive;
      if (k.startsWith('drawIndexed') && ib && shape?.topology?.endsWith('strip') && shape.stripIndexFormat !== ib.format) err(`${k}: a ${shape.topology} pipeline has strip index format ${shape.stripIndexFormat}, the indices are ${ib.format}`);
      st.pipeline?.d?.vertex?.buffers?.forEach((_, i) => { if (!st.vertexBuffers[i]) err(`${k}: no vertex buffer in slot ${i}`); });
      const ibStride = ib?.format === 'uint16' ? 2 : 4;
      if (k === 'drawIndexed' && ib && ((a[2] ?? 0) + a[0]) * ibStride > ib.buffer.size) err(`drawIndexed reads past the index buffer`);
      log.calls.push({ kind: k, args: a, pass: desc, pipeline: st.pipeline, groups: [...st.groups], vertexBuffers: [...st.vertexBuffers], indexBuffer: ib });
      if (a[0]?.kind === 'buffer') cmd.used.add(a[0]);
    };
    const own = {
      setPipeline: (p) => { st.pipeline = p; checkRenderPipeline(p); },
      setBindGroup: (i, g) => { st.groups[i] = g; for (const e of g?.entries ?? []) { const r = resOf(e); if (r) cmd.used.add(r); } },
      setVertexBuffer: (i, b, offset = 0) => { st.vertexBuffers[i] = b && { buffer: b, offset }; if (b) cmd.used.add(b); },
      setIndexBuffer: (b, format, offset = 0) => { st.indexBuffer = { buffer: b, format, offset }; cmd.used.add(b); },
      draw: draw('draw'), drawIndexed: draw('drawIndexed'), drawIndirect: draw('drawIndirect'), drawIndexedIndirect: draw('drawIndexedIndirect'),
      dispatchWorkgroups: () => { check('dispatch'); if (compute) { const { pipeline, groups } = st; const g = [...groups]; cmd.ops.push(() => compute1(pipeline, g)); } },
    };
    return new Proxy(own, { get: (t, k) => t[k] ?? (() => {}) });
  };
  // Compute shaders are not run. An image they write is labelled with the images they read, or with the shader and its settings.
  const compute1 = (pipeline, groups) => {
    const src = new Set(), dst = [], set = [];
    for (const g of groups) for (const e of g?.entries ?? []) {
      const l = g.layout?.entries?.find((x) => x.binding === e.binding);
      if (l?.storageTexture) dst.push([e.binding, e.resource]);
      else if (e.resource?.kind === 'view') for (const t of (e.resource.tex.content.get(at(e.resource)) ?? 'empty').split('+')) src.add(t);
      else if (l?.buffer?.type === 'uniform') { const r = e.resource; set.push(r.buffer.mem.slice(r.offset ?? 0, (r.offset ?? 0) + (r.size ?? r.buffer.size))); }
    }
    for (const [b, v] of dst) v.tex.content.set(at(v), src.size ? [...src].sort().join('+') : `made:${hash(b, pipeline.d.compute?.module?.code, ...set)}`);
  };
  const used = (cmd, ...r) => { for (const x of r) if (x) cmd.used.add(x); };
  const encoder = () => {
    const cmd = { used: new Set(), ops: [] };
    return {
      beginRenderPass: (d) => { for (const a of [...(d.colorAttachments ?? []), d.depthStencilAttachment]) used(cmd, a?.view?.tex, a?.resolveTarget?.tex); return pass(cmd, d, false, validateRenderPass(d)); },
      beginComputePass: (d) => pass(cmd, d, true),
      copyBufferToBuffer(a, ao, b, bo, n) {
        if (ao?.kind === 'buffer') { [b, n, ao, bo] = [ao, bo, 0, 0]; }
        n ??= a.size - ao; used(cmd, a, b);
        if (ao + n > a.size || bo + n > b.size) err(`copyBufferToBuffer overflow #${a.id}+${ao} -> #${b.id}+${bo}, ${n} bytes`);
        else cmd.ops.push(() => b.mem.set(a.mem.subarray(ao, ao + n), bo));
      },
      copyTextureToTexture(a, b, size) {
        used(cmd, a.texture, b.texture); const n = extent(size)[2], la = a.origin?.[2] ?? 0, lb = b.origin?.[2] ?? 0;
        if (la + n > (a.texture.layers ?? n) || lb + n > (b.texture.layers ?? n)) err(`copyTextureToTexture past the last layer`);
        cmd.ops.push(() => { for (let l = 0; l < n; l++) { const t = a.texture.content?.get(`${la + l}/${a.mipLevel ?? 0}`); if (t) b.texture.content?.set(`${lb + l}/${b.mipLevel ?? 0}`, t); } });
      },
      copyTextureToBuffer(a, b) {
        used(cmd, a.texture, b.buffer);
        cmd.ops.push(() => { if (o.readTexel) new DataView(b.buffer.mem.buffer).setUint32(b.offset ?? 0, o.readTexel(a.texture, a.origin) >>> 0, true); });
      },
      copyBufferToTexture(a, b) { used(cmd, a.buffer, b.texture); },
      clearBuffer(b, a = 0, n) { used(cmd, b); cmd.ops.push(() => b.mem.fill(0, a, n ? a + n : undefined)); },
      resolveQuerySet(qs, first, count, dst, dstOff = 0) { used(cmd, dst); void qs; void first; void count; void dstOff; },
      finish: () => cmd,
    };
  };
  const queue = {
    writeBuffer(b, off, data, dOff = 0, size) {
      if (b.destroyed) err(`writeBuffer on destroyed buffer #${b.id}`);
      const isV = ArrayBuffer.isView(data), el = isV ? (data.BYTES_PER_ELEMENT ?? 1) : 1;
      const n = size === undefined ? data.byteLength - dOff * el : size * el;
      if (n % 4 || off % 4) err(`writeBuffer size ${n} at ${off} is not a multiple of 4`);
      if (off + n > b.size) { err(`writeBuffer overflow buffer #${b.id} size ${b.size} off ${off} n ${n}`); return; }
      b.mem.set(new Uint8Array(isV ? data.buffer : data, (isV ? data.byteOffset : 0) + dOff * el, n), off);
    },
    writeTexture(dst, data, layout, size) {
      if (dst.texture.destroyed) err(`writeTexture on destroyed texture #${dst.texture.id}`);
      const [w, h] = extent(size); dst.texture.content?.set(`${dst.origin?.[2] ?? 0}/${dst.mipLevel ?? 0}`, hash(w, h, data));
    },
    copyExternalImageToTexture(src, dst) { dst.texture.content?.set(`${dst.origin?.[2] ?? 0}/${dst.mipLevel ?? 0}`, imageTag(src.source)); },
    submit(cbs) {
      log.submits++;
      for (const c of cbs) { for (const r of c.used) foreign('submit', r); for (const r of c.used) if (r.destroyed) err(`submit uses destroyed ${r.kind} #${r.id}`); for (const f of c.ops) f(); }
    },
    onSubmittedWorkDone: o.workDone ?? (() => new Promise((r) => setTimeout(r, 1))),
  };
  const group = (d) => {
    for (const e of d.entries) {
      const r = e.resource; foreign(`createBindGroup: binding ${e.binding}`, r?.buffer ?? r?.tex);
      if (r === undefined || r === null || (typeof r === 'object' && 'buffer' in r && !r.buffer)) err(`createBindGroup: binding ${e.binding} has no resource`);
      else if (r.buffer && (r.offset ?? 0) + (r.size ?? 0) > r.buffer.size) err(`createBindGroup: binding ${e.binding} reaches past buffer #${r.buffer.id}`);
      const res = resOf(e);
      if (res && !res.destroyed && !live.has(res)) err(`createBindGroup: binding ${e.binding} belongs to another device`);
    }
    const want = d.layout?.entries;
    if (want && (want.length !== d.entries.length || want.some((l) => !d.entries.some((e) => e.binding === l.binding)))) err(`createBindGroup: ${d.entries.length} entries for a layout with ${want.length}`);
    return { kind: 'bg', ...d };
  };
  const broken = (d) => [d.vertex, d.fragment, d.compute].map((s) => s && o.shaderError?.(s.module.code)).find(Boolean);
  const pipe = (kind) => (d) => ({ kind, d, getBindGroupLayout: (i) => (d.layout?.bindGroupLayouts?.[i] ?? {}) });
  const pipeAsync = (kind) => async (d) => { const m = broken(d); if (m) throw new Error(m); return pipe(kind)(d); };
  return { lost, lose, live, queue, limits, features: new Set(o.features ?? []),
    createBuffer: buf, createTexture: tex, createSampler: (d = {}) => ({ kind: 'sampler', d }),
    createQuerySet: (d) => ({ kind: 'querySet', ...d, destroy() {} }),
    createBindGroupLayout: (d) => ({ kind: 'bgl', ...d }), createPipelineLayout: pipelineLayout, createBindGroup: group,
    createShaderModule: (d) => { log.shaderLayers.push(d.code); const m = o.shaderError?.(d.code); return { code: d.code, getCompilationInfo: async () => ({ messages: m ? [{ type: 'error', message: m, lineNum: 1, linePos: 1 }] : [] }) }; },
    createRenderPipeline: pipe('rp'), createComputePipeline: pipe('cp'), createRenderPipelineAsync: pipeAsync('rp'), createComputePipelineAsync: pipeAsync('cp'),
    createCommandEncoder: encoder,
    pushErrorScope() {}, popErrorScope: async () => null, addEventListener() {},
    destroy() { this.isDestroyed = dead = true; for (const r of [...live]) r.destroy(); } };
}

/** What is still allocated: a leak test compares two of these. */
export function memory(device) {
  const m = { buffers: 0, textures: 0, bytes: 0 };
  for (const r of device.live) { if (r.kind === 'buffer') m.buffers++; else m.textures++; m.bytes += r.kind === 'buffer' ? r.size : r.bytes; }
  return m;
}

export const devices = [];
export function install(o = {}) {
  const feats = new Set(o.features ?? []);
  const gpu = { getPreferredCanvasFormat: () => 'bgra8unorm', requestAdapter: async () => ({ limits: {}, info: {}, features: feats, requestDevice: async () => { const d = makeDevice(o); devices.push(d); return d; } }) };
  Object.defineProperty(globalThis, 'navigator', { value: { gpu, userAgent: 'node' }, configurable: true });
}
export function canvas(w = 320, h = 180) {
  let ctx = null;
  const el = { tagName: 'CANVAS', width: w, height: h, clientWidth: w, clientHeight: h, style: {}, addEventListener() {}, removeEventListener() {}, setAttribute() {}, getAttribute: () => null,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: el.clientWidth, height: el.clientHeight }),
    getContext(k) {
      if (k !== 'webgpu') return null;
      if (!ctx) {
        let cfgFormat = 'bgra8unorm', cfgViewFormats = new Set();
        ctx = {
          get format() { return cfgFormat; },
          get viewFormats() { return cfgViewFormats; },
          configure(cfg = {}) { cfgFormat = cfg.format ?? 'bgra8unorm'; cfgViewFormats = new Set(cfg.viewFormats ?? []); },
          unconfigure() {},
          getCurrentTexture() {
            const fmt = cfgFormat;
            const t = { kind: 'texture', id: -1, format: fmt, width: el.width, height: el.height, layers: 1, sampleCount: 1, d: { format: fmt, sampleCount: 1 }, _canvasCtx: ctx,
              createView(v) { return { kind: 'view', tex: t, v, format: v?.format ?? fmt }; } };
            return t;
          },
        };
      }
      return ctx;
    } };
  return el;
}
