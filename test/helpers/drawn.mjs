// What each object looks like on the graphics card, read back from recorded draws: its triangles, matrix, material
// with its images, flags, pick id and the passes that draw it. Buffer offsets, slots and indices are left out, so a
// scene loaded whole and the same scene built by edits must give equal results.
import { hash } from './fake-gpu.mjs';
import { MAT_EXT_BYTES } from '../../src/gpu/material-pack.mjs';

const round = (a) => Array.from(a, (x) => Math.fround(Math.round(x * 1e4) / 1e4) + 0);
const bindings = (code) => [...code.matchAll(/@group\((\d)\)\s*@binding\((\d+)\)\s*var\s*(?:<[^>]*>)?\s*(\w+)\s*:\s*([^;]+);/g)].map((m) => ({ group: +m[1], binding: +m[2], name: m[3], type: m[4] }));
const parsed = new Map();
const find = (code, test) => { if (!parsed.has(code)) parsed.set(code, bindings(code)); return parsed.get(code).find(test); };
const add = (out, id, pass, look) => {
  const o = out.get(id) ?? { looks: new Set(), passes: new Set() };
  o.looks.add(JSON.stringify(look)); o.passes.add(pass); out.set(id, o);
};
const done = (out) => Object.fromEntries([...out].sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([k, v]) => [k, { looks: [...v.looks].sort().map((s) => JSON.parse(s)), passes: [...v.passes].sort() }]));

/** WebGPU: `log.calls` of one frame (and one pick) to { pickId: { looks, passes } }. Hidden objects are left out. */
export function drawnObjects(calls) {
  const out = new Map();
  for (const c of calls) {
    const d = c.pipeline?.d; if (!d?.vertex || !c.kind.startsWith('drawIndexed')) continue;
    const code = d.vertex.module.code + (d.fragment?.module.code ?? '');
    const bytes = (test) => {
      const b = find(code, test), r = b && c.groups[b.group]?.entries.find((e) => e.binding === b.binding)?.resource;
      return r?.buffer ? r.buffer.mem.subarray(r.offset ?? 0, r.size ? (r.offset ?? 0) + r.size : undefined) : null;
    };
    const image = (name, layer) => { const b = find(code, (x) => x.name === name), v = b && c.groups[b.group]?.entries.find((e) => e.binding === b.binding)?.resource; return v?.tex ? v.tex.content.get(`${layer}/0`) ?? 'empty' : undefined; };
    const words = (u8) => new Uint32Array(u8.slice().buffer), floats = (u8) => new Float32Array(u8.slice().buffer);
    const mats = bytes((b) => b.type.includes('MaterialGpu')), ext = bytes((b) => b.name === 'matExt');
    const material = (i) => {
      if (!mats) return null;
      const f = floats(mats.subarray(i * 160, i * 160 + 160)), layer = f[12], bits = Math.round(f[39]), set = bits & 16 ? ['extAlbedoTex', 'extNormalTex', 'extOrmTex'] : ['albedoTex', 'normalTex', 'ormTex'];
      f[12] = layer < 0 ? -1 : 0; f[39] = bits & ~16;
      return { values: round(f), ...(layer >= 0 && { images: set.map((n) => image(n, layer)), ...(bits & 2 && { emissive: image(set[0], layer + 1) }) }), ...(ext && { ext: round(floats(ext.subarray(i * MAT_EXT_BYTES, i * MAT_EXT_BYTES + MAT_EXT_BYTES))) }) };
    };
    const p = d.primitive ?? {}, z = d.depthStencil, t = d.fragment?.targets ?? [];
    const pass = `${d.vertex.entryPoint}>${d.fragment?.entryPoint ?? ''} ${hash(code)} ${t.map((x) => `${x?.format}${x?.blend ? '+blend' : ''}`)} ${p.cullMode ?? 'none'} ${p.frontFace ?? 'ccw'} ${z?.depthWriteEnabled ? 'z' : ''}`;
    const indirect = c.kind === 'drawIndexedIndirect';
    const [count, instances = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0] = indirect ? words(c.args[0].mem.subarray(c.args[1], c.args[1] + 20)) : c.args;
    const isU16 = c.indexBuffer.format === 'uint16', ibStep = isU16 ? 2 : 4;
    const rawIdx = c.indexBuffer.buffer.mem.subarray(c.indexBuffer.offset + firstIndex * ibStep, c.indexBuffer.offset + (firstIndex + count) * ibStep);
    const idx = isU16 ? new Uint16Array(rawIdx.slice().buffer) : words(rawIdx);
    const shape = hash(...d.vertex.buffers.filter((v) => v.stepMode !== 'instance').map((layout, slot) => {
      const { buffer, offset } = c.vertexBuffers[slot], n = layout.arrayStride, all = new Uint8Array(idx.length * n);
      idx.forEach((v, i) => all.set(buffer.mem.subarray(offset + (v + baseVertex) * n, offset + (v + baseVertex + 1) * n), i * n));
      return all;
    }));
    const extra = {};
    const joints = bytes((b) => b.name === 'jointMatrices'), skin = bytes((b) => b.name === 'u_skinMeta'), deltas = bytes((b) => b.name === 'morphDeltas');
    if (joints) extra.joints = hash(joints);
    if (skin) {
      const f = floats(skin), u = words(skin), [n, , verts, base] = u.subarray(16);
      extra.morph = Array.from({ length: Math.min(n, 8) }, (_, k) => [round([f[k]])[0], hash(deltas.subarray((base + u[8 + k] * verts * 2) * 16, (base + (u[8 + k] + 1) * verts * 2) * 16))]).filter(([w]) => w).sort();
    }
    const fields = find(code, (b) => b.group === 2) && bytes((b) => b.group === 2); if (fields) extra.fields = round(floats(fields));
    const scatter = bytes((b) => b.type.includes('CompactScatterRecord'));
    if (scatter) {
      const u = words(scatter), rows = Array.from({ length: u.length / 8 }, (_, i) => [hash(u.slice(i * 8, i * 8 + 6), u[i * 8 + 7]), material(u[i * 8 + 6] >>> 16)]);
      add(out, `scatter ${hash(scatter.filter((_, i) => i % 32 < 24 || i % 32 > 27))}`, pass, { shape, rows: rows.length, material: rows[0]?.[1] }); continue;
    }
    const inst = bytes((b) => b.type.includes('RenderInstanceGpu')); if (!inst) continue;
    for (let i = firstInstance; i < firstInstance + instances; i++) {
      const row = inst.subarray(i * 64, i * 64 + 64), u = words(row);
      // The bits above 16 are hints for the processor side; no shader reads them.
      if (u[14] & 1) {
        const jPack = u[12], jCnt = jPack >>> 20, jOff = (jPack & 0xfffff) * 64;
        const rowExtra = joints && jCnt > 0 ? { ...extra, joints: hash(joints.subarray(jOff, jOff + jCnt * 64)) } : extra;
        add(out, u[15], pass, { shape, matrix: round(floats(row).subarray(0, 12)), flags: u[14] & 0xffff, material: material(u[13]), ...rowExtra });
      }
    }
  }
  return done(out);
}

const SIZE = { FLOAT: 4, UNSIGNED_INT: 4, INT: 4, UNSIGNED_SHORT: 2, UNSIGNED_BYTE: 1 };
/** WebGL 2: the same from `gl.calls`. Shadow draws carry no pick id, so they are listed under their triangles and matrix. */
export function drawnObjectsGl(calls) {
  const out = new Map();
  for (const c of calls) {
    if (c.kind === 'drawArrays') continue;
    const idx = new Uint32Array(c.elements.mem.slice(c.offset, c.offset + c.count * 4).buffer);
    const gather = (which, list) => hash(...[...c.attribs].filter(([, a]) => Boolean(a.divisor) === which).sort((a, b) => a[0] - b[0]).flatMap(([loc, a]) => {
      const n = a.size * SIZE[a.type], stride = a.stride || n, all = new Uint8Array(list.length * n);
      list.forEach((v, i) => all.set(a.buffer.mem.subarray(a.offset + v * stride, a.offset + v * stride + n), i * n));
      return [loc, all];
    }));
    const shape = gather(false, idx), many = gather(true, Array.from({ length: c.instances }, (_, i) => i));
    // LM and ST follow the size of the whole scene, not the object, a sampler's unit number means nothing, and an
    // image stays bound for the next object, which reads it only when M (bt) or the joint count (jt) says so.
    const unread = { sm: true, bt: !(c.uniforms.get('M')?.[40] > 0.5), jt: !c.uniforms.get('joints') };
    const values = Object.fromEntries([...c.uniforms].filter(([n]) => n !== 'LM' && n !== 'ST' && !c.textures.has(n)).map(([n, v]) => [n, Array.isArray(v) ? round(v) : round([v])[0]]).sort());
    const images = Object.fromEntries([...c.textures].filter(([n]) => !unread[n]).map(([n, t]) => [n, t.texture?.content ?? null]));
    const pass = `${hash(c.program.src)} ${JSON.stringify(c.state)}`;
    add(out, values.pid ?? `shadow ${shape} ${many} ${values.W}`, pass, { shape, many, values, images });
  }
  return done(out);
}

/** What every object shares in a frame: camera, sun, sky, fog and the area the sun's shadows cover. */
export const frameOf = (calls) => { const c = calls.find((x) => x.groups[0] && x.kind === 'drawIndexed'), r = c.groups[0].entries.find((e) => e.binding === 0).resource; return round(new Float32Array(r.buffer.mem.slice().buffer)); };
export const frameOfGl = (calls) => { const u = calls.find((c) => c.uniforms.has('LM') && c.uniforms.has('E')).uniforms; return ['LM', 'ST', 'E'].map((n) => round([u.get(n)].flat())); };

/** The first place two results differ, as "object.path: edited -> loaded", or '' when they are equal. */
export function difference(a, b, path = '') {
  if (Object.is(a, b)) return '';
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return `${path}: ${JSON.stringify(a)?.slice(0, 120)} -> ${JSON.stringify(b)?.slice(0, 120)}`;
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) { const d = difference(a[k], b[k], `${path}.${k}`); if (d) return d; }
  return '';
}
