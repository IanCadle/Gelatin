// Pure-JS stand-in for a WebGL 2 context, the twin of ./fake-gpu.mjs. Nothing is drawn. It keeps buffer bytes and
// uniform values, and records each draw with everything the shader would read (gl.calls, gl.errors).
import { canvas as gpuCanvas, hash } from './fake-gpu.mjs';

let uid = 0;
/** Names of the uniforms a program declares, `uniform vec4 a, b[3];` giving `a` and `b`. */
const uniformsOf = (p) => (p.names ??= [...new Set([...p.src.matchAll(/\buniform\s+(?:(?:low|medium|high)p\s+)?\w+\s+([^;{]+);/g)].flatMap((m) => m[1].split(',').map((n) => n.replace(/\[.*/, '').trim())))]);
export function makeWebGl2() {
  const errors = [], calls = [], live = new Set(), caps = new Set();
  const make = (kind, more = {}) => { const r = { kind, id: ++uid, deleted: false, ...more }; live.add(r); return r; };
  const kill = (r) => { if (r) { r.deleted = true; live.delete(r); } };
  const defaultVao = { kind: 'vao', id: 0, attribs: new Map(), elements: null }; // the state used while no vertex array is bound
  const st = { array: null, vao: defaultVao, program: null, framebuffer: null, unit: 0, textures: [], blend: null, cull: 'BACK', front: 'CCW', depthMask: true };
  const bound = (target) => (target === 'ELEMENT_ARRAY_BUFFER' ? st.vao.elements : st.array);
  const alive = (r, what) => { if (!r) errors.push(`${what}: nothing bound`); else if (r.deleted) errors.push(`${what}: ${r.kind} #${r.id} was deleted`); return r && !r.deleted; };
  const set = (name) => (loc, ...a) => {
    if (!loc) return; // a real driver ignores uniforms the shader does not have
    if (loc.program !== st.program) { errors.push(`${name}(${loc.name}) while another program is in use`); return; }
    const v = a.at(-1); st.program.uniforms.set(loc.name, v?.length !== undefined ? Array.from(v) : a.length > 1 ? a : v);
  };
  const draw = (kind, count, instances, offset = 0) => {
    if (!alive(st.program, kind)) return;
    const elements = st.vao.elements;
    if (kind !== 'drawArrays' && alive(elements, `${kind} index buffer`) && offset + count * 4 > elements.mem.byteLength) errors.push(`${kind} reads past index buffer #${elements.id}`);
    for (const a of st.vao.attribs.values()) alive(a.buffer, `${kind} vertex buffer`);
    const uniforms = new Map(st.program.uniforms), textures = new Map();
    for (const [n, type] of st.program.samplers) textures.set(n, { type, texture: st.textures[uniforms.get(n) ?? 0] ?? null });
    calls.push({ kind, count, instances, offset, program: st.program, uniforms, textures, framebuffer: st.framebuffer, elements, attribs: new Map(st.vao.attribs),
      state: { cull: caps.has('CULL_FACE') ? st.cull : 'none', front: st.front, blend: caps.has('BLEND') ? st.blend : 'none', depthMask: st.depthMask } });
  };
  const own = {
    errors, calls, live, drawingBufferWidth: 320, drawingBufferHeight: 180,
    getParameter: () => 4096, getError: () => 0, isContextLost: () => false, checkFramebufferStatus: () => 'FRAMEBUFFER_COMPLETE',
    getExtension: () => ({ loseContext() {}, restoreContext() {} }), getContextAttributes: () => ({}),
    createBuffer: () => make('buffer', { mem: new Uint8Array(0) }), createTexture: () => make('texture', { content: 'empty' }), createVertexArray: () => make('vao', { attribs: new Map(), elements: null }),
    createFramebuffer: () => make('framebuffer', { color: null }), createRenderbuffer: () => make('renderbuffer'), createProgram: () => make('program', { src: '', uniforms: new Map(), samplers: new Map() }), createShader: (type) => ({ type, src: '' }),
    deleteBuffer: kill, deleteTexture: kill, deleteVertexArray: kill, deleteFramebuffer: kill, deleteRenderbuffer: kill, deleteProgram: kill,
    shaderSource: (s, src) => { s.src = src; }, attachShader: (p, s) => { p.src += s.src; },
    getShaderParameter: () => true, getProgramParameter: (p, what) => (what === 'ACTIVE_UNIFORMS' ? uniformsOf(p).length : true), getActiveUniform: (p, i) => ({ name: uniformsOf(p)[i] }), getShaderInfoLog: () => '', getProgramInfoLog: () => '',
    linkProgram: (p) => { for (const m of p.src.matchAll(/\buniform\s+(?:(?:low|medium|high)p\s+)?(\w*sampler\w+)\s+([^;]+);/g)) for (const n of m[2].split(',')) p.samplers.set(n.trim(), m[1]); },
    getUniformLocation: (p, name) => (new RegExp(`\\b${name.replace(/\[.*/, '')}\\b`).test(p.src) ? { program: p, name } : null),
    useProgram: (p) => { if (!p || alive(p, 'useProgram')) st.program = p; },
    bindBuffer: (t, b) => { if (b) alive(b, 'bindBuffer'); if (t === 'ELEMENT_ARRAY_BUFFER') st.vao.elements = b; else st.array = b; },
    bufferData: (t, d) => { const b = bound(t); if (alive(b, 'bufferData')) b.mem = typeof d === 'number' ? new Uint8Array(d) : ArrayBuffer.isView(d) ? new Uint8Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength)) : new Uint8Array(d.slice(0)); },
    bufferSubData: (t, off, d) => { const b = bound(t); if (!alive(b, 'bufferSubData')) return; if (off + d.byteLength > b.mem.byteLength) errors.push(`bufferSubData past buffer #${b.id}`); else b.mem.set(new Uint8Array(d.buffer ?? d, d.byteOffset ?? 0, d.byteLength), off); },
    bindVertexArray: (v) => { if (v) alive(v, 'bindVertexArray'); st.vao = v ?? defaultVao; },
    vertexAttribPointer: (loc, size, type, _n, stride, offset) => { st.vao.attribs.set(loc, { buffer: st.array, size, type, stride, offset, divisor: 0 }); },
    vertexAttribDivisor: (loc, d) => { const a = st.vao.attribs.get(loc); if (a) a.divisor = d; },
    activeTexture: (u) => { st.unit = Number(String(u).slice(7)); }, bindTexture: (_, t) => { if (t) alive(t, 'bindTexture'); st.textures[st.unit] = t; },
    texImage2D: (...a) => { const t = st.textures[st.unit], d = a.at(-1); if (!alive(t, 'texImage2D')) return; t.content = a.length > 6 ? (d ? hash(a[3], a[4], d) : `blank ${a[3]}x${a[4]}`) : hash(d.width, d.height, d.data ?? d.rgba ?? ''); },
    texSubImage2D: (...a) => { const t = st.textures[st.unit]; if (alive(t, 'texSubImage2D')) t.content = hash(a[4], a[5], a.at(-1)); },
    bindFramebuffer: (_, f) => { st.framebuffer = f; }, enable: (c) => caps.add(c), disable: (c) => caps.delete(c), cullFace: (f) => { st.cull = f; }, frontFace: (f) => { st.front = f; }, depthMask: (b) => { st.depthMask = b; }, blendFunc: (...a) => { st.blend = a.join(); },
    readPixels: (_x, _y, _w, _h, _f, _t, out) => { const id = own.readTexel?.() ?? 0; if (out instanceof Uint32Array) { out[0] = id; return; } for (let i = 0; i < 4; i++) out[i] = (id >>> (i * 8)) & 255; },
    drawElements: (_m, n, _t, off) => draw('drawElements', n, 1, off), drawElementsInstanced: (_m, n, _t, off, k) => draw('drawElementsInstanced', n, k, off), drawArrays: (_m, _f, n) => draw('drawArrays', n, 1),
  };
  for (const n of ['uniform1i', 'uniform1ui', 'uniform1f', 'uniform2f', 'uniform3f', 'uniform4f', 'uniform1fv', 'uniform2fv', 'uniform3fv', 'uniform4fv', 'uniformMatrix3fv', 'uniformMatrix4fv']) own[n] = set(n);
  // Constants are their own names; anything not listed above does nothing.
  return new Proxy(own, { get: (t, k) => (k in t ? t[k] : typeof k === 'string' && /^[A-Z][A-Z0-9_]*$/.test(k) ? k : () => {}) });
}

/** A canvas whose only context is the fake WebGL 2 one, also reachable as `.gl`. */
export function webgl2Canvas(w = 320, h = 180) {
  const gl = makeWebGl2();
  return { ...gpuCanvas(w, h), gl, getContext: (k) => (k === 'webgl2' ? gl : null) };
}
