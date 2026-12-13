// The uniforms of a defineMaterial() shader: checking the values a caller gives, and packing them for the shader.
import { hint } from './scene-records.mjs';

/** Why `values` cannot be given to these uniforms, or null. */
export function uniformProblem(fields, values) {
  for (const [name, v] of Object.entries(values)) {
    const f = fields.find((x) => x.name === name || x.wgslField === name), got = `got ${typeof v === 'number' ? v : JSON.stringify(v)}.`;
    if (!f) return `there is no uniform "${name}" (it has: ${fields.map((x) => x.name).join(', ') || 'none'}).${hint(name, fields.map((x) => x.name))}`;
    if (f.type === 'bool') { if (typeof v !== 'boolean') return `uniform "${name}" is true or false, ${got}`; continue; }
    const n = f.type === 'f32' ? 1 : Number(f.type.slice(3));
    const ok = typeof v === 'number' ? Number.isFinite(v) : n > 1 && (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === n && Array.prototype.every.call(v, Number.isFinite);
    if (!ok) return `uniform "${name}" takes ${n === 1 ? 'a finite number' : `${n} finite numbers`}, ${got}`;
  }
  return null;
}

/** Every uniform as four numbers, in the order the shader declares them. */
export function packUniforms(fields, values) {
  const out = new Float32Array(fields.length * 4);
  fields.forEach((f, k) => {
    const v = values[f.name] ?? values[f.wgslField] ?? f.defaultValue ?? 0;
    if (typeof v === 'object') out.set(Array.prototype.slice.call(v, 0, 4), k * 4); else out.fill(Number(v), k * 4, k * 4 + 4);
  });
  return out;
}
