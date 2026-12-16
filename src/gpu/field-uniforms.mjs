// The uniforms of a defineMaterial() shader: which there are, and how they are packed. No shader text here, as in texture-source.mjs.
/** Every uniform as four numbers, in the order the shader declares them. */
export function packUniforms(fields, values) {
  const out = new Float32Array(fields.length * 4);
  fields.forEach((f, k) => {
    const v = values?.[f.name] ?? f.defaultValue ?? 0;
    if (typeof v === 'object') out.set(Array.prototype.slice.call(v, 0, 4), k * 4); else out.fill(Number(v), k * 4, k * 4 + 4);
  });
  return out;
}

export function extractFieldUniforms(fg) {
  const byName = new Map();
  const explicit = fg?.uniforms ?? fg?.usedUniforms;
  if (Array.isArray(explicit)) {
    for (const u of explicit) if (u?.name) byName.set(u.name, u);
  } else if (explicit && typeof explicit === 'object') {
    for (const [name, u] of Object.entries(explicit)) if (u) byName.set(name, { name, ...u });
  }
  // Walk AST to discover uniform() nodes even if fieldGraph didn't surface .uniforms
  const ast = fg?.ast;
  if (ast) {
    const seen = new Set();
    const stack = Array.isArray(ast) ? [...ast] : (ast.op ? [ast] : Object.values(ast));
    while (stack.length) {
      const n = stack.pop();
      if (!n || typeof n !== 'object' || seen.has(n)) continue;
      seen.add(n);
      if (n.op === 'uniform' && n.value?.name && !byName.has(n.value.name)) {
        byName.set(n.value.name, { name: n.value.name, type: n.type ?? n.value.type ?? 'f32', defaultValue: n.value.defaultValue });
      }
      if (Array.isArray(n.args)) for (const a of n.args) if (a && typeof a === 'object') stack.push(a);
    }
  }
  // Strip WGSL line & block comments before parsing struct fields and default arguments
  const wgsl = String(fg?.wgsl || '').replace(/\/\*[\s\S]*?\*\/|\/\/[^\r\n]*/g, '');
  const m = /\bstruct\s+G4FieldUniforms\s*\{([^}]*)\}/.exec(wgsl);
  if (!m) return [];
  // Parse optional g4_default_uniforms() arguments as fallback when AST/uniforms metadata is omitted
  const defArgs = [];
  const dm = /\bfn\s+g4_default_uniforms\s*\([^)]*\)\s*->\s*G4FieldUniforms\s*\{\s*return\s+G4FieldUniforms\s*\(([\s\S]*?)\)\s*;\s*\}/.exec(wgsl);
  if (dm) {
    let depth = 0, cur = '';
    for (const ch of dm[1]) {
      if (ch === '(') depth++;
      else if (ch === ')') depth--;
      if (ch === ',' && depth === 0) { defArgs.push(cur.trim()); cur = ''; }
      else cur += ch;
    }
    if (cur.trim()) defArgs.push(cur.trim());
  }
  const parseDefArg = (raw, type) => {
    if (!raw) return null;
    if (type === 'bool') return raw === 'true';
    if (type === 'f32') { const n = Number(raw); return Number.isFinite(n) ? n : 0; }
    const nums = raw.match(/[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g);
    const w = type === 'vec4' ? 4 : type === 'vec3' ? 3 : 2;
    if (!nums) return new Array(w).fill(0);
    // Skip leading vector width digit from "vec3<f32>(" if matched
    const start = raw.startsWith('vec') ? (raw.includes('<f32>') ? 2 : 1) : 0;
    const vals = nums.slice(start).map(Number);
    if (vals.length === 1) return new Array(w).fill(vals[0]);
    return Array.from({ length: w }, (_, j) => vals[j] ?? 0);
  };
  const fields = [];
  for (const line of m[1].split(/[;\n,]/)) {
    const fm = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_<>]+)\s*$/.exec(line.trim());
    if (!fm) continue;
    const wgslField = fm[1], wgslType = fm[2];
    const cleanName = wgslField.startsWith('u_') && !byName.has(wgslField) && byName.has(wgslField.slice(2)) ? wgslField.slice(2) : (wgslField.startsWith('u_') ? wgslField.slice(2) : wgslField);
    const meta = byName.get(wgslField) ?? byName.get(cleanName) ?? [...byName.values()][fields.length] ?? null;
    const type = wgslType.startsWith('vec4') ? 'vec4' : wgslType.startsWith('vec3') ? 'vec3' : wgslType.startsWith('vec2') ? 'vec2' : wgslType === 'bool' ? 'bool' : 'f32';
    const defVal = meta?.defaultValue !== undefined && meta?.defaultValue !== null ? meta.defaultValue : parseDefArg(defArgs[fields.length], type);
    fields.push({ name: meta?.name ?? cleanName, wgslField, wgslType, type, defaultValue: defVal });
  }
  return fields;
}
