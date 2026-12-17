// @gelatin/engine/field/compute-graph — Phase 3 Serializable Typed GPU Compute Graph Compiler.
// Baseline WebGPU 1.0 ONLY:
//   - Automatic vec3 16-byte std430 struct alignment (`layoutStructStd430`)
//   - Automatic storage-buffer slab packing to guarantee <= 8 storage buffers/stage
//   - Element-wise kernel fusion (consecutive map ops fused into a single compute pass)
//   - Indirect dispatch (`dispatchIndirect` / `dispatchWorkgroupsIndirect`)
//   - Race-free 2-pass reduce-then-scan (`reduce`, `prefixSum`, `compact`, `radixSort` 4-bit/8-bit; NO Decoupled Fallback!)
//   - Full deterministic pure-JS execution fallback (`ComputeGraphRunner.runCpu`) with bit/float-exact parity.

const MAX_STORAGE_BUFFERS_PER_STAGE = 8;
const DEFAULT_MAX_WORKGROUPS_PER_DIM = 65535;
const DEFAULT_WG_SIZE = 64;
const SCAN_WG_SIZE = 128;
const SCAN_PAD_SIZE = SCAN_WG_SIZE + (SCAN_WG_SIZE >> 5);
const SCAN_LAST_PAD = (SCAN_WG_SIZE - 1) + ((SCAN_WG_SIZE - 1) >> 5);

// ============================================================================
// Std430 Storage Struct Alignment & Packing (Automatic vec3 16-Byte Alignment)
// ============================================================================

const PRIMITIVE_LAYOUT = /* @__PURE__ */ Object.freeze({
  f32: { kind: 'f32', scalar: 'f32', wgsl: 'f32', align: 4, size: 4, components: 1 },
  u32: { kind: 'u32', scalar: 'u32', wgsl: 'u32', align: 4, size: 4, components: 1 },
  i32: { kind: 'i32', scalar: 'i32', wgsl: 'i32', align: 4, size: 4, components: 1 },
  bool: { kind: 'bool', scalar: 'u32', wgsl: 'u32', align: 4, size: 4, components: 1 },
  vec2: { kind: 'vec2', scalar: 'f32', wgsl: 'vec2<f32>', align: 8, size: 8, components: 2 },
  vec2f: { kind: 'vec2', scalar: 'f32', wgsl: 'vec2<f32>', align: 8, size: 8, components: 2 },
  'vec2<f32>': { kind: 'vec2', scalar: 'f32', wgsl: 'vec2<f32>', align: 8, size: 8, components: 2 },
  vec2u: { kind: 'vec2u', scalar: 'u32', wgsl: 'vec2<u32>', align: 8, size: 8, components: 2 },
  'vec2<u32>': { kind: 'vec2u', scalar: 'u32', wgsl: 'vec2<u32>', align: 8, size: 8, components: 2 },
  vec2i: { kind: 'vec2i', scalar: 'i32', wgsl: 'vec2<i32>', align: 8, size: 8, components: 2 },
  'vec2<i32>': { kind: 'vec2i', scalar: 'i32', wgsl: 'vec2<i32>', align: 8, size: 8, components: 2 },
  vec3: { kind: 'vec3', scalar: 'f32', wgsl: 'vec3<f32>', align: 16, size: 12, components: 3 },
  vec3f: { kind: 'vec3', scalar: 'f32', wgsl: 'vec3<f32>', align: 16, size: 12, components: 3 },
  'vec3<f32>': { kind: 'vec3', scalar: 'f32', wgsl: 'vec3<f32>', align: 16, size: 12, components: 3 },
  vec3u: { kind: 'vec3u', scalar: 'u32', wgsl: 'vec3<u32>', align: 16, size: 12, components: 3 },
  'vec3<u32>': { kind: 'vec3u', scalar: 'u32', wgsl: 'vec3<u32>', align: 16, size: 12, components: 3 },
  vec3i: { kind: 'vec3i', scalar: 'i32', wgsl: 'vec3<i32>', align: 16, size: 12, components: 3 },
  'vec3<i32>': { kind: 'vec3i', scalar: 'i32', wgsl: 'vec3<i32>', align: 16, size: 12, components: 3 },
  vec4: { kind: 'vec4', scalar: 'f32', wgsl: 'vec4<f32>', align: 16, size: 16, components: 4 },
  vec4f: { kind: 'vec4', scalar: 'f32', wgsl: 'vec4<f32>', align: 16, size: 16, components: 4 },
  'vec4<f32>': { kind: 'vec4', scalar: 'f32', wgsl: 'vec4<f32>', align: 16, size: 16, components: 4 },
  vec4u: { kind: 'vec4u', scalar: 'u32', wgsl: 'vec4<u32>', align: 16, size: 16, components: 4 },
  'vec4<u32>': { kind: 'vec4u', scalar: 'u32', wgsl: 'vec4<u32>', align: 16, size: 16, components: 4 },
  vec4i: { kind: 'vec4i', scalar: 'i32', wgsl: 'vec4<i32>', align: 16, size: 16, components: 4 },
  'vec4<i32>': { kind: 'vec4i', scalar: 'i32', wgsl: 'vec4<i32>', align: 16, size: 16, components: 4 },
  mat4: { kind: 'mat4', scalar: 'f32', wgsl: 'mat4x4<f32>', align: 16, size: 64, components: 16 },
  mat4x4: { kind: 'mat4', scalar: 'f32', wgsl: 'mat4x4<f32>', align: 16, size: 64, components: 16 },
  'mat4x4<f32>': { kind: 'mat4', scalar: 'f32', wgsl: 'mat4x4<f32>', align: 16, size: 64, components: 16 },
});

function alignUp(offset, align) {
  return (offset + align - 1) & ~(align - 1);
}

function normalizeTypeSpec(typeOrSpec, structsMap = null) {
  if (typeof typeOrSpec === 'string') {
    const prim = PRIMITIVE_LAYOUT[typeOrSpec];
    if (prim) return { ...prim, isStruct: false };
    if (structsMap && structsMap[typeOrSpec]) return structsMap[typeOrSpec];
    if (typeOrSpec.startsWith('struct:') && structsMap && structsMap[typeOrSpec.slice(7)]) {
      return structsMap[typeOrSpec.slice(7)];
    }
    throw new TypeError(`Unknown compute-graph type "${typeOrSpec}"`);
  }
  if (typeOrSpec && typeof typeOrSpec === 'object') {
    if (typeOrSpec.isStruct && Array.isArray(typeOrSpec.fields)) return typeOrSpec;
    if (Array.isArray(typeOrSpec.fields)) return layoutStructStd430(typeOrSpec.fields, typeOrSpec.name ?? 'CgStruct');
  }
  throw new TypeError(`Invalid compute-graph type spec: ${JSON.stringify(typeOrSpec)}`);
}

/**
 * Compute exact WGSL std430 storage buffer layout for a struct with automatic 16-byte `vec3` alignment,
 * explicit field byte offsets, trailing struct stride padding, and WGSL `struct` declaration.
 */
export function layoutStructStd430(fieldsOrSpec, name = 'CgStruct') {
  const rawFields = Array.isArray(fieldsOrSpec) ? fieldsOrSpec : (fieldsOrSpec?.fields ?? []);
  const structName = (!Array.isArray(fieldsOrSpec) && fieldsOrSpec?.name) ? String(fieldsOrSpec.name) : String(name);
  if (!Array.isArray(rawFields) || rawFields.length === 0) {
    throw new TypeError('layoutStructStd430 requires a non-empty array of { name, type } fields');
  }

  const fields = [];
  const byName = {};
  let cursor = 0;
  let maxAlign = 4;

  for (let i = 0; i < rawFields.length; i++) {
    const f = rawFields[i];
    if (!f || !f.name) throw new TypeError(`layoutStructStd430: field ${i} missing name`);
    const spec = normalizeTypeSpec(f.type);
    const offset = alignUp(cursor, spec.align);
    const paddingBefore = offset - cursor;
    maxAlign = Math.max(maxAlign, spec.align);
    const entry = {
      name: String(f.name),
      type: spec.kind,
      scalar: spec.scalar,
      wgsl: spec.wgsl,
      align: spec.align,
      size: spec.size,
      components: spec.components,
      offset,
      wordOffset: offset >> 2,
      paddingBefore,
    };
    fields.push(entry);
    byName[entry.name] = entry;
    cursor = offset + spec.size;
  }

  const byteSize = alignUp(cursor, maxAlign);
  const trailingPadding = byteSize - cursor;
  const wgsl = `struct ${structName} {\n${fields.map((f) => `  ${f.name}: ${f.wgsl},`).join('\n')}\n};`;

  return {
    isStruct: true,
    kind: `struct:${structName}`,
    name: structName,
    wgsl: structName,
    fields,
    byName,
    align: maxAlign,
    size: byteSize,
    stride: byteSize,
    byteSize,
    wordStride: byteSize >> 2,
    trailingPadding,
    wgslDecl: wgsl,
  };
}

/** Pack an array of plain JS objects into a std430-aligned Uint32Array/ArrayBuffer according to `layout`. */
export function packStructStd430(layout, records) {
  const l = layout?.isStruct ? layout : layoutStructStd430(layout);
  const n = records?.length ?? 0;
  const buf = new ArrayBuffer(n * l.stride);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  const i32 = new Int32Array(buf);

  for (let idx = 0; idx < n; idx++) {
    const rec = records[idx] ?? {};
    const baseWord = idx * l.wordStride;
    for (let fi = 0; fi < l.fields.length; fi++) {
      const f = l.fields[fi];
      const v = rec[f.name];
      const w = baseWord + f.wordOffset;
      if (f.components === 1) {
        const val = v ?? 0;
        if (f.scalar === 'u32') u32[w] = val >>> 0;
        else if (f.scalar === 'i32') i32[w] = val | 0;
        else f32[w] = Number(val);
      } else {
        for (let c = 0; c < f.components; c++) {
          const val = (Array.isArray(v) || ArrayBuffer.isView(v)) ? (v[c] ?? 0) : (typeof v === 'number' ? v : 0);
          if (f.scalar === 'u32') u32[w + c] = val >>> 0;
          else if (f.scalar === 'i32') i32[w + c] = val | 0;
          else f32[w + c] = Number(val);
        }
      }
    }
  }
  return new Uint32Array(buf);
}

/** Unpack a std430-aligned TypedArray/ArrayBuffer back into plain JS objects according to `layout`. */
export function unpackStructStd430(layout, data) {
  const l = layout?.isStruct ? layout : layoutStructStd430(layout);
  const ab = data instanceof ArrayBuffer ? data : data.buffer;
  const byteOff = data instanceof ArrayBuffer ? 0 : data.byteOffset;
  const byteLen = data instanceof ArrayBuffer ? data.byteLength : data.byteLength;
  const count = Math.floor(byteLen / l.stride);
  const f32 = new Float32Array(ab, byteOff, (count * l.stride) >> 2);
  const u32 = new Uint32Array(ab, byteOff, (count * l.stride) >> 2);
  const i32 = new Int32Array(ab, byteOff, (count * l.stride) >> 2);

  const out = new Array(count);
  for (let idx = 0; idx < count; idx++) {
    const rec = {};
    const baseWord = idx * l.wordStride;
    for (let fi = 0; fi < l.fields.length; fi++) {
      const f = l.fields[fi];
      const w = baseWord + f.wordOffset;
      if (f.components === 1) {
        rec[f.name] = f.scalar === 'u32' ? u32[w] : (f.scalar === 'i32' ? i32[w] : f32[w]);
      } else {
        const arr = new Array(f.components);
        for (let c = 0; c < f.components; c++) {
          arr[c] = f.scalar === 'u32' ? u32[w + c] : (f.scalar === 'i32' ? i32[w + c] : f32[w + c]);
        }
        rec[f.name] = arr;
      }
    }
    out[idx] = rec;
  }
  return out;
}

// ============================================================================
// Serializable Typed Expression AST & Fluent Builder
// ============================================================================

function fmtF32(n) {
  if (Object.is(n, -0)) return '0.0';
  const s = String(Number(Math.fround(n).toPrecision(8)));
  return s.includes('.') || s.includes('e') || s.includes('E') ? s : `${s}.0`;
}

function scalarOfType(type) {
  if (type === 'u32' || type === 'vec2u' || type === 'vec3u' || type === 'vec4u') return 'u32';
  if (type === 'i32' || type === 'vec2i' || type === 'vec3i' || type === 'vec4i') return 'i32';
  if (type === 'bool') return 'bool';
  return 'f32';
}

function widthOfType(type) {
  if (type.startsWith('vec2')) return 2;
  if (type.startsWith('vec3')) return 3;
  if (type.startsWith('vec4')) return 4;
  return 1;
}

function vecTypeFor(scalar, width) {
  if (width === 1) return scalar;
  if (scalar === 'u32') return `vec${width}u`;
  if (scalar === 'i32') return `vec${width}i`;
  return `vec${width}`;
}

function unwrapExpr(v, targetType = 'f32') {
  if (v instanceof CgExpr) return v.node;
  if (v && typeof v === 'object' && typeof v.op === 'string') return v;
  if (typeof v === 'boolean') return { op: 'const', type: 'bool', value: v };
  if (typeof v === 'number') {
    const sc = scalarOfType(targetType);
    const val = sc === 'u32' ? (v >>> 0) : (sc === 'i32' ? (v | 0) : Number(v));
    const cNode = { op: 'const', type: sc === 'bool' ? 'f32' : sc, value: val };
    if (widthOfType(targetType) > 1) return { op: 'splat', type: targetType, args: [cNode] };
    return cNode;
  }
  if (Array.isArray(v)) {
    const sc = scalarOfType(targetType);
    const w = v.length;
    return { op: 'vec', type: vecTypeFor(sc === 'bool' ? 'f32' : sc, w), args: v.map((e) => unwrapExpr(e, sc)) };
  }
  throw new TypeError(`Unsupported compute-graph expression operand: ${JSON.stringify(v)}`);
}

function promoteBinary(aRaw, bRaw) {
  let a = aRaw instanceof CgExpr ? aRaw.node : (aRaw && typeof aRaw === 'object' && aRaw.op ? aRaw : null);
  let b = bRaw instanceof CgExpr ? bRaw.node : (bRaw && typeof bRaw === 'object' && bRaw.op ? bRaw : null);
  if (!a && !b) {
    a = unwrapExpr(aRaw, 'f32');
    b = unwrapExpr(bRaw, 'f32');
  } else if (!a) {
    a = unwrapExpr(aRaw, b.type);
  } else if (!b) {
    b = unwrapExpr(bRaw, a.type);
  }
  if (a.type.startsWith('struct:') || b.type.startsWith('struct:')) {
    throw new TypeError(`ComputeGraph binary operation does not support struct operands ('${a.type}' and '${b.type}')`);
  }
  const sa = scalarOfType(a.type), sb = scalarOfType(b.type);
  if (sa !== sb) {
    throw new TypeError(
      `ComputeGraph type mismatch: cannot mix '${a.type}' (${sa}) and '${b.type}' (${sb}); use explicit .toF32(), .toU32(), or .toI32()`,
    );
  }
  const wa = widthOfType(a.type), wb = widthOfType(b.type);
  if (wa !== wb && wa !== 1 && wb !== 1) {
    throw new TypeError(`ComputeGraph vector width mismatch: cannot combine '${a.type}' and '${b.type}'`);
  }
  if (wa === 1 && wb > 1) a = { op: 'splat', type: b.type, args: [a] };
  else if (wb === 1 && wa > 1) b = { op: 'splat', type: a.type, args: [b] };
  return [a, b, a.type];
}

function promoteToMatch(raw, targetType, opName) {
  if (targetType.startsWith('struct:')) {
    throw new TypeError(`ComputeGraph ${opName} does not support struct type '${targetType}'`);
  }
  let node = unwrapExpr(raw, targetType);
  if (node.type.startsWith('struct:')) {
    throw new TypeError(`ComputeGraph ${opName} does not support struct operand '${node.type}'`);
  }
  const sa = scalarOfType(targetType), sb = scalarOfType(node.type);
  if (sa !== sb) {
    throw new TypeError(
      `ComputeGraph ${opName} type mismatch: expected '${targetType}' (${sa}), got '${node.type}' (${sb}); use explicit .toF32(), .toU32(), or .toI32()`,
    );
  }
  const wa = widthOfType(targetType), wb = widthOfType(node.type);
  if (wb === 1 && wa > 1) {
    node = { op: 'splat', type: targetType, args: [node] };
  } else if (wb !== wa) {
    throw new TypeError(`ComputeGraph ${opName} vector width mismatch: expected '${targetType}', got '${node.type}'`);
  }
  return node;
}

function promoteShift(aRaw, bRaw, opName) {
  const a = aRaw instanceof CgExpr ? aRaw.node : (aRaw && typeof aRaw === 'object' && aRaw.op ? aRaw : unwrapExpr(aRaw, 'u32'));
  const sa = scalarOfType(a.type);
  if (sa !== 'u32' && sa !== 'i32') {
    throw new TypeError(`ComputeGraph ${opName} requires integer LHS (u32/i32), got '${a.type}'`);
  }
  const wa = widthOfType(a.type);
  const shiftType = vecTypeFor('u32', wa);
  let b = bRaw instanceof CgExpr ? bRaw.node : (bRaw && typeof bRaw === 'object' && bRaw.op ? bRaw : unwrapExpr(bRaw, shiftType));
  const sb = scalarOfType(b.type);
  if (sb !== 'u32' && sb !== 'i32') {
    throw new TypeError(`ComputeGraph ${opName} shift amount must be integer (u32), got '${b.type}'`);
  }
  const wb = widthOfType(b.type);
  if (wb !== 1 && wb !== wa) {
    throw new TypeError(`ComputeGraph ${opName} shift width mismatch: LHS '${a.type}', shift '${b.type}'`);
  }
  // WGSL requires shift count to have u32 scalar type matching LHS vector width.
  if (sb !== 'u32') {
    b = { op: 'cast', type: vecTypeFor('u32', wb), args: [b] };
  }
  if (wb === 1 && wa > 1) {
    b = { op: 'splat', type: shiftType, args: [b] };
  }
  return [a, b, a.type];
}

class CgExpr {
  constructor(node, structs = {}) {
    this.node = node;
    this.type = node.type;
    this.structs = structs;
  }
  get x() { return this.swizzle('x'); }
  get y() { return this.swizzle('y'); }
  get z() { return this.swizzle('z'); }
  get w() { return this.swizzle('w'); }
  swizzle(mask) {
    const sc = scalarOfType(this.type);
    const t = mask.length === 1 ? sc : vecTypeFor(sc, mask.length);
    return new CgExpr({ op: 'swizzle', type: t, mask, args: [this.node] }, this.structs);
  }
  field(name) {
    if (!this.type.startsWith('struct:')) throw new TypeError(`Cannot access field "${name}" on non-struct type "${this.type}"`);
    const sName = this.type.slice(7);
    const layout = this.structs[sName];
    const f = layout?.byName?.[name];
    if (!f) throw new TypeError(`Struct "${sName}" has no field "${name}"`);
    return new CgExpr({ op: 'field', type: f.type, fieldName: name, args: [this.node] }, this.structs);
  }
  get(name) { return this.field(name); }
  add(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'add', type: t, args: [a, b] }, this.structs); }
  sub(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'sub', type: t, args: [a, b] }, this.structs); }
  mul(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'mul', type: t, args: [a, b] }, this.structs); }
  div(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'div', type: t, args: [a, b] }, this.structs); }
  neg() { return new CgExpr({ op: 'neg', type: this.type, args: [this.node] }, this.structs); }
  abs() { return new CgExpr({ op: 'abs', type: this.type, args: [this.node] }, this.structs); }
  sqrt() { return new CgExpr({ op: 'sqrt', type: this.type, args: [this.node] }, this.structs); }
  sin() { return new CgExpr({ op: 'sin', type: this.type, args: [this.node] }, this.structs); }
  cos() { return new CgExpr({ op: 'cos', type: this.type, args: [this.node] }, this.structs); }
  floor() { return new CgExpr({ op: 'floor', type: this.type, args: [this.node] }, this.structs); }
  ceil() { return new CgExpr({ op: 'ceil', type: this.type, args: [this.node] }, this.structs); }
  fract() { return new CgExpr({ op: 'fract', type: this.type, args: [this.node] }, this.structs); }
  min(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'min', type: t, args: [a, b] }, this.structs); }
  max(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'max', type: t, args: [a, b] }, this.structs); }
  pow(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'pow', type: t, args: [a, b] }, this.structs); }
  clamp(lo, hi) {
    const a = this.node;
    const b = promoteToMatch(lo, a.type, 'clamp');
    const c = promoteToMatch(hi, a.type, 'clamp');
    return new CgExpr({ op: 'clamp', type: a.type, args: [a, b, c] }, this.structs);
  }
  dot(o) { const [a, b] = promoteBinary(this, o); return new CgExpr({ op: 'dot', type: 'f32', args: [a, b] }, this.structs); }
  length() { return new CgExpr({ op: 'length', type: 'f32', args: [this.node] }, this.structs); }
  normalize() { return new CgExpr({ op: 'normalize', type: this.type, args: [this.node] }, this.structs); }
  lt(o) { const [a, b] = promoteBinary(this, o); return new CgExpr({ op: 'lt', type: 'bool', args: [a, b] }, this.structs); }
  le(o) { const [a, b] = promoteBinary(this, o); return new CgExpr({ op: 'le', type: 'bool', args: [a, b] }, this.structs); }
  gt(o) { const [a, b] = promoteBinary(this, o); return new CgExpr({ op: 'gt', type: 'bool', args: [a, b] }, this.structs); }
  ge(o) { const [a, b] = promoteBinary(this, o); return new CgExpr({ op: 'ge', type: 'bool', args: [a, b] }, this.structs); }
  eq(o) { const [a, b] = promoteBinary(this, o); return new CgExpr({ op: 'eq', type: 'bool', args: [a, b] }, this.structs); }
  ne(o) { const [a, b] = promoteBinary(this, o); return new CgExpr({ op: 'ne', type: 'bool', args: [a, b] }, this.structs); }
  bitAnd(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'bitAnd', type: t, args: [a, b] }, this.structs); }
  bitOr(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'bitOr', type: t, args: [a, b] }, this.structs); }
  bitXor(o) { const [a, b, t] = promoteBinary(this, o); return new CgExpr({ op: 'bitXor', type: t, args: [a, b] }, this.structs); }
  shl(o) { const [a, b, t] = promoteShift(this, o, 'shl'); return new CgExpr({ op: 'shl', type: t, args: [a, b] }, this.structs); }
  shr(o) { const [a, b, t] = promoteShift(this, o, 'shr'); return new CgExpr({ op: 'shr', type: t, args: [a, b] }, this.structs); }
  toF32() { return new CgExpr({ op: 'cast', type: vecTypeFor('f32', widthOfType(this.type)), args: [this.node] }, this.structs); }
  toU32() { return new CgExpr({ op: 'cast', type: vecTypeFor('u32', widthOfType(this.type)), args: [this.node] }, this.structs); }
  toI32() { return new CgExpr({ op: 'cast', type: vecTypeFor('i32', widthOfType(this.type)), args: [this.node] }, this.structs); }
}

// ============================================================================
// Graph Definition API (`defineComputeGraph`) & Serialization
// ============================================================================

class GraphHandle {
  constructor(builder, id, type, extra = {}) {
    this.builder = builder;
    this.id = id;
    this.type = type;
    Object.assign(this, extra);
  }
  map(fnOrExpr, opts = {}) { return this.builder.map(this, fnOrExpr, opts); }
  reduce(op = 'sum', opts = {}) { return this.builder.reduce(this, op, opts); }
  prefixSum(opts = {}) { return this.builder.prefixSum(this, opts); }
  compact(predOrMask, opts = {}) { return this.builder.compact(this, predOrMask, opts); }
  radixSort(valuesOrOpts = null, opts = {}) {
    if (valuesOrOpts instanceof GraphHandle) return this.builder.radixSort(this, valuesOrOpts, opts);
    return this.builder.radixSort(this, null, valuesOrOpts ?? opts);
  }
}

function makeExprHelpers(structs, uniforms) {
  const wrap = (n) => new CgExpr(n, structs);
  return {
    const: (v, type = 'f32') => wrap(unwrapExpr(v, type)),
    f32: (v) => (v instanceof CgExpr ? v.toF32() : wrap({ op: 'const', type: 'f32', value: Number(v) })),
    u32: (v) => (v instanceof CgExpr ? v.toU32() : wrap({ op: 'const', type: 'u32', value: v >>> 0 })),
    i32: (v) => (v instanceof CgExpr ? v.toI32() : wrap({ op: 'const', type: 'i32', value: v | 0 })),
    vec2: (x, y) => wrap({ op: 'vec', type: 'vec2', args: [unwrapExpr(x, 'f32'), unwrapExpr(y, 'f32')] }),
    vec3: (x, y, z) => wrap({ op: 'vec', type: 'vec3', args: [unwrapExpr(x, 'f32'), unwrapExpr(y, 'f32'), unwrapExpr(z, 'f32')] }),
    vec4: (x, y, z, w) => wrap({ op: 'vec', type: 'vec4', args: [unwrapExpr(x, 'f32'), unwrapExpr(y, 'f32'), unwrapExpr(z, 'f32'), unwrapExpr(w, 'f32')] }),
    structVal: (structName, fieldMap) => {
      const layout = structs[structName];
      if (!layout) throw new TypeError(`Unknown struct "${structName}"`);
      const args = layout.fields.map((f) => unwrapExpr(fieldMap[f.name], f.type));
      return wrap({ op: 'struct', type: `struct:${structName}`, structName, args });
    },
    add: (a, b) => { const [x, y, t] = promoteBinary(a, b); return wrap({ op: 'add', type: t, args: [x, y] }); },
    sub: (a, b) => { const [x, y, t] = promoteBinary(a, b); return wrap({ op: 'sub', type: t, args: [x, y] }); },
    mul: (a, b) => { const [x, y, t] = promoteBinary(a, b); return wrap({ op: 'mul', type: t, args: [x, y] }); },
    div: (a, b) => { const [x, y, t] = promoteBinary(a, b); return wrap({ op: 'div', type: t, args: [x, y] }); },
    fma: (a, b, c) => {
      const [x, y, t] = promoteBinary(a, b);
      const z = promoteToMatch(c, t, 'fma');
      return wrap({ op: 'fma', type: t, args: [x, y, z] });
    },
    min: (a, b) => { const [x, y, t] = promoteBinary(a, b); return wrap({ op: 'min', type: t, args: [x, y] }); },
    max: (a, b) => { const [x, y, t] = promoteBinary(a, b); return wrap({ op: 'max', type: t, args: [x, y] }); },
    clamp: (x, lo, hi) => {
      const xn = unwrapExpr(x, 'f32');
      return wrap({ op: 'clamp', type: xn.type, args: [xn, promoteToMatch(lo, xn.type, 'clamp'), promoteToMatch(hi, xn.type, 'clamp')] });
    },
    mix: (a, b, t) => {
      const [x, y, ty] = promoteBinary(a, b);
      if (scalarOfType(ty) !== 'f32') {
        throw new TypeError(`ComputeGraph mix requires float operands, got '${ty}'`);
      }
      const tn = unwrapExpr(t, 'f32');
      if (scalarOfType(tn.type) !== 'f32') {
        throw new TypeError(`ComputeGraph mix factor must be f32 or matching float vector, got '${tn.type}'`);
      }
      const wt = widthOfType(tn.type), wy = widthOfType(ty);
      if (wt !== 1 && wt !== wy) {
        throw new TypeError(`ComputeGraph mix factor width mismatch: values '${ty}', factor '${tn.type}'`);
      }
      return wrap({ op: 'mix', type: ty, args: [x, y, tn] });
    },
    select: (cond, whenTrue, whenFalse) => {
      const c = unwrapExpr(cond, 'bool');
      const [t, f, ty] = promoteBinary(whenTrue, whenFalse);
      return wrap({ op: 'select', type: ty, args: [c, t, f] });
    },
    abs: (x) => { const n = unwrapExpr(x, 'f32'); return wrap({ op: 'abs', type: n.type, args: [n] }); },
    sqrt: (x) => { const n = unwrapExpr(x, 'f32'); return wrap({ op: 'sqrt', type: n.type, args: [n] }); },
    sin: (x) => { const n = unwrapExpr(x, 'f32'); return wrap({ op: 'sin', type: n.type, args: [n] }); },
    cos: (x) => { const n = unwrapExpr(x, 'f32'); return wrap({ op: 'cos', type: n.type, args: [n] }); },
    dot: (a, b) => { const [x, y] = promoteBinary(a, b); return wrap({ op: 'dot', type: 'f32', args: [x, y] }); },
    length: (x) => { const n = unwrapExpr(x, 'vec3'); return wrap({ op: 'length', type: 'f32', args: [n] }); },
    normalize: (x) => { const n = unwrapExpr(x, 'vec3'); return wrap({ op: 'normalize', type: n.type, args: [n] }); },
    lt: (a, b) => { const [x, y] = promoteBinary(a, b); return wrap({ op: 'lt', type: 'bool', args: [x, y] }); },
    le: (a, b) => { const [x, y] = promoteBinary(a, b); return wrap({ op: 'le', type: 'bool', args: [x, y] }); },
    gt: (a, b) => { const [x, y] = promoteBinary(a, b); return wrap({ op: 'gt', type: 'bool', args: [x, y] }); },
    ge: (a, b) => { const [x, y] = promoteBinary(a, b); return wrap({ op: 'ge', type: 'bool', args: [x, y] }); },
    eq: (a, b) => { const [x, y] = promoteBinary(a, b); return wrap({ op: 'eq', type: 'bool', args: [x, y] }); },
    ne: (a, b) => { const [x, y] = promoteBinary(a, b); return wrap({ op: 'ne', type: 'bool', args: [x, y] }); },
    uniform: (name) => {
      const u = uniforms.find((item) => item.name === name);
      if (!u) throw new TypeError(`Unknown compute-graph uniform "${name}"`);
      return wrap({ op: 'uniform', type: u.type, name });
    },
    index: wrap({ op: 'index', type: 'u32', args: [] }),
  };
}

/**
 * Define a serializable typed GPU compute graph.
 * Returns `{ kind: 'ComputeGraph', ast, compiled, serialize(), createRunner(device?) }`.
 */
export function defineComputeGraph(fn, opts = {}) {
  if (typeof fn !== 'function') {
    throw new TypeError('defineComputeGraph(fn, opts) expects a builder function');
  }
  const structs = {};
  const inputs = [];
  const uniforms = [];
  const nodes = [];
  const outputs = {};
  let seq = 0;

  const nextId = (prefix) => `${prefix}_${seq++}`;
  const nodeById = new Map();

  const registerNode = (nodeObj, extra = {}) => {
    nodes.push(nodeObj);
    nodeById.set(nodeObj.id, nodeObj);
    return new GraphHandle(builder, nodeObj.id, nodeObj.type, extra);
  };

  const resolveHandleId = (h) => (h instanceof GraphHandle ? h.id : String(h));

  const builder = {
    struct(name, fields) {
      const layout = layoutStructStd430(fields, name);
      structs[layout.name] = layout;
      return layout;
    },

    uniform(name, type = 'f32', defaultValue = 0) {
      const spec = normalizeTypeSpec(type, structs);
      const entry = {
        name: String(name),
        type: spec.kind,
        defaultValue: Array.isArray(defaultValue) ? [...defaultValue] : defaultValue,
      };
      uniforms.push(entry);
      return new CgExpr({ op: 'uniform', type: spec.kind, name: entry.name }, structs);
    },

    input(name, type = 'f32', inOpts = {}) {
      let spec;
      if (type && typeof type === 'object' && Array.isArray(type.fields)) {
        const layout = layoutStructStd430(type.fields, type.name ?? `${name}Struct`);
        structs[layout.name] = layout;
        spec = layout;
      } else {
        spec = normalizeTypeSpec(type, structs);
      }
      const id = String(name);
      const node = { id, kind: 'input', name: id, type: spec.kind, length: inOpts.length ?? null };
      inputs.push({ name: id, type: spec.kind, length: inOpts.length ?? null });
      return registerNode(node);
    },

    map(sourcesIn, exprOrFn, mapOpts = {}) {
      const isArr = Array.isArray(sourcesIn);
      const isObj = !isArr && !(sourcesIn instanceof GraphHandle) && sourcesIn && typeof sourcesIn === 'object';
      const sourceList = isArr
        ? sourcesIn
        : isObj
          ? Object.values(sourcesIn)
          : [sourcesIn];
      const sourceIds = sourceList.map(resolveHandleId);
      const sourceTypes = sourceIds.map((id) => {
        const n = nodeById.get(id);
        if (!n) throw new TypeError(`Unknown compute-graph source "${id}"`);
        return n.type;
      });

      const helpers = makeExprHelpers(structs, uniforms);
      let exprNode;
      if (typeof exprOrFn === 'function') {
        const paramExprs = sourceIds.map((id, idx) => new CgExpr({ op: 'param', type: sourceTypes[idx], slot: idx, sourceId: id }, structs));
        const argVal = isArr
          ? paramExprs
          : isObj
            ? Object.fromEntries(Object.keys(sourcesIn).map((k, idx) => [k, paramExprs[idx]]))
            : paramExprs[0];
        const res = exprOrFn(argVal, helpers);
        exprNode = unwrapExpr(res, sourceTypes[0]);
      } else {
        exprNode = unwrapExpr(exprOrFn, sourceTypes[0]);
      }

      const id = mapOpts.id ?? nextId('map');
      const indirectCountId = mapOpts.dispatchIndirect ? resolveHandleId(mapOpts.dispatchIndirect) : null;
      const node = {
        id,
        kind: 'map',
        type: exprNode.type,
        sources: sourceIds,
        expr: exprNode,
        noFuse: mapOpts.noFuse === true,
        workgroupSize: mapOpts.workgroupSize ?? DEFAULT_WG_SIZE,
        indirectCountId,
      };
      return registerNode(node);
    },

    reduce(source, op = 'sum', redOpts = {}) {
      const srcId = resolveHandleId(source);
      const srcNode = nodeById.get(srcId);
      if (!srcNode) throw new TypeError(`reduce: unknown source "${srcId}"`);
      const id = redOpts.id ?? nextId('reduce');
      const node = {
        id,
        kind: 'reduce',
        op: String(op),
        type: srcNode.type,
        source: srcId,
        workgroupSize: SCAN_WG_SIZE,
      };
      return registerNode(node);
    },

    prefixSum(source, psOpts = {}) {
      const srcId = resolveHandleId(source);
      const srcNode = nodeById.get(srcId);
      if (!srcNode) throw new TypeError(`prefixSum: unknown source "${srcId}"`);
      const id = psOpts.id ?? nextId('scan');
      const node = {
        id,
        kind: 'prefixSum',
        op: String(psOpts.op ?? 'sum'),
        exclusive: psOpts.exclusive !== false,
        type: srcNode.type,
        source: srcId,
        workgroupSize: SCAN_WG_SIZE,
      };
      return registerNode(node);
    },

    compact(source, predOrMask, cmpOpts = {}) {
      const srcId = resolveHandleId(source);
      const srcNode = nodeById.get(srcId);
      if (!srcNode) throw new TypeError(`compact: unknown source "${srcId}"`);

      let maskId = null;
      let predicateExpr = null;
      if (predOrMask instanceof GraphHandle) {
        maskId = predOrMask.id;
      } else if (typeof predOrMask === 'function') {
        const helpers = makeExprHelpers(structs, uniforms);
        const param = new CgExpr({ op: 'param', type: srcNode.type, slot: 0, sourceId: srcId }, structs);
        predicateExpr = unwrapExpr(predOrMask(param, helpers), 'bool');
      } else if (predOrMask && typeof predOrMask === 'object' && predOrMask.op) {
        predicateExpr = predOrMask;
      } else {
        throw new TypeError('compact() requires a mask handle or predicate function');
      }

      const id = cmpOpts.id ?? nextId('compact');
      const countId = `${id}_count`;
      const countNode = { id: countId, kind: 'compactCount', type: 'u32', compactId: id };
      const node = {
        id,
        kind: 'compact',
        type: srcNode.type,
        source: srcId,
        maskId,
        predicateExpr,
        countId,
        workgroupSize: SCAN_WG_SIZE,
      };
      const countHandle = registerNode(countNode);
      const dataHandle = registerNode(node, { count: countHandle });
      return dataHandle;
    },

    radixSort(keys, values = null, sortOpts = {}) {
      const keyId = resolveHandleId(keys);
      const keyNode = nodeById.get(keyId);
      if (!keyNode || keyNode.type !== 'u32') {
        throw new TypeError(`radixSort: keys must be a u32 buffer (got "${keyNode?.type}")`);
      }
      const valId = values ? resolveHandleId(values) : null;
      const valNode = valId ? nodeById.get(valId) : null;
      const radixBits = sortOpts.radixBits === 8 ? 8 : 4;
      const bits = Math.max(radixBits, Math.min(32, Math.ceil((sortOpts.bits ?? 32) / radixBits) * radixBits));
      const id = sortOpts.id ?? nextId('radixSort');
      const valuesOutId = valId ? `${id}_values` : null;

      let valuesHandle = null;
      if (valuesOutId) {
        valuesHandle = registerNode({
          id: valuesOutId,
          kind: 'radixSortValues',
          type: valNode.type,
          sortId: id,
        });
      }
      const node = {
        id,
        kind: 'radixSort',
        type: 'u32',
        keys: keyId,
        values: valId,
        valuesType: valNode?.type ?? null,
        valuesOutId,
        radixBits,
        bits,
        passes: bits / radixBits,
        workgroupSize: SCAN_WG_SIZE,
      };
      return registerNode(node, { keys: null, values: valuesHandle });
    },

    dispatchIndirect(countHandle, workgroupSize = DEFAULT_WG_SIZE) {
      return { countId: resolveHandleId(countHandle), workgroupSize };
    },

    output(name, handle) {
      outputs[String(name)] = resolveHandleId(handle);
      return handle;
    },
  };

  const { uniform: _uniformLookup, ...exprHelpers } = makeExprHelpers(structs, uniforms);
  Object.assign(builder, exprHelpers);

  const ret = fn(builder);
  if (Object.keys(outputs).length === 0 && ret) {
    if (ret instanceof GraphHandle) {
      outputs.out = ret.id;
    } else if (typeof ret === 'object') {
      for (const [k, v] of Object.entries(ret)) {
        if (v instanceof GraphHandle) outputs[k] = v.id;
      }
    }
  }

  // Build pure-JSON serializable AST
  const ast = {
    version: 1,
    name: opts.name ?? 'compute_graph',
    structs: Object.fromEntries(
      Object.entries(structs).map(([k, l]) => [k, { name: l.name, fields: l.fields.map((f) => ({ name: f.name, type: f.type })) }]),
    ),
    uniforms,
    inputs,
    nodes,
    outputs,
  };

  const compiled = opts.compile === false ? null : compileComputeGraph(ast, opts);
  return {
    kind: 'ComputeGraph',
    ast,
    compiled,
    serialize() { return serializeComputeGraph(ast); },
    createRunner(device = null) {
      return new ComputeGraphRunner(compiled ?? compileComputeGraph(ast, opts), device);
    },
  };
}

export function serializeComputeGraph(graphOrAst) {
  const ast = graphOrAst?.ast ?? graphOrAst;
  return JSON.stringify(ast);
}

export function deserializeComputeGraph(json) {
  const ast = typeof json === 'string' ? JSON.parse(json) : structuredClone(json);
  if (!ast || ast.version !== 1 || !Array.isArray(ast.nodes)) {
    throw new TypeError('deserializeComputeGraph: invalid compute graph JSON');
  }
  return ast;
}

// ============================================================================
// WGSL Expression & Pass Code Generation (Fusion + <= 8 Storage Slab Packing)
// ============================================================================

function wgslTypeName(type, structs) {
  if (type.startsWith('struct:')) return type.slice(7);
  return PRIMITIVE_LAYOUT[type]?.wgsl ?? type;
}

function emitExprWgsl(expr, resolveParam, structs) {
  switch (expr.op) {
    case 'const':
      if (expr.type === 'u32') return `${expr.value >>> 0}u`;
      if (expr.type === 'i32') {
        const v = expr.value | 0;
        return v === -2147483648 ? '(-2147483647i - 1i)' : `${v}i`;
      }
      if (expr.type === 'bool') return expr.value ? 'true' : 'false';
      return fmtF32(expr.value);
    case 'index':
      return 'idx';
    case 'uniform':
      return expr.type === 'bool' ? `(uParams.u_${expr.name} != 0u)` : `uParams.u_${expr.name}`;
    case 'param':
      return resolveParam(expr.slot, expr.sourceId);
    case 'splat': {
      const inner = emitExprWgsl(expr.args[0], resolveParam, structs);
      return `${wgslTypeName(expr.type, structs)}(${inner})`;
    }
    case 'vec': {
      const parts = expr.args.map((a) => emitExprWgsl(a, resolveParam, structs)).join(', ');
      return `${wgslTypeName(expr.type, structs)}(${parts})`;
    }
    case 'struct': {
      const layout = structs[expr.structName];
      const parts = expr.args.map((a, idx) => {
        const rhs = emitExprWgsl(a, resolveParam, structs);
        return layout?.fields?.[idx]?.type === 'bool' ? `select(0u, 1u, ${rhs})` : rhs;
      }).join(', ');
      return `${expr.structName}(${parts})`;
    }
    case 'swizzle':
      return `(${emitExprWgsl(expr.args[0], resolveParam, structs)}).${expr.mask}`;
    case 'field': {
      const access = `(${emitExprWgsl(expr.args[0], resolveParam, structs)}).${expr.fieldName}`;
      return expr.type === 'bool' ? `(${access} != 0u)` : access;
    }
    case 'neg':
      return `(-(${emitExprWgsl(expr.args[0], resolveParam, structs)}))`;
    case 'cast':
      return `${wgslTypeName(expr.type, structs)}(${emitExprWgsl(expr.args[0], resolveParam, structs)})`;
    case 'add': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} + ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'sub': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} - ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'mul': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} * ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'div': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} / ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'lt': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} < ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'le': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} <= ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'gt': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} > ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'ge': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} >= ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'eq': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} == ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'ne': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} != ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'bitAnd': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} & ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'bitOr': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} | ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'bitXor': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} ^ ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'shl': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} << ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'shr': return `(${emitExprWgsl(expr.args[0], resolveParam, structs)} >> ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'select': {
      // WGSL select(falseVal, trueVal, cond)
      const c = emitExprWgsl(expr.args[0], resolveParam, structs);
      const t = emitExprWgsl(expr.args[1], resolveParam, structs);
      const f = emitExprWgsl(expr.args[2], resolveParam, structs);
      return `select(${f}, ${t}, ${c})`;
    }
    case 'abs':
    case 'sqrt':
    case 'sin':
    case 'cos':
    case 'floor':
    case 'ceil':
    case 'fract':
    case 'length':
      return `${expr.op}(${emitExprWgsl(expr.args[0], resolveParam, structs)})`;
    case 'normalize': {
      const w = widthOfType(expr.type);
      return `g4_cg_norm_vec${w}(${emitExprWgsl(expr.args[0], resolveParam, structs)})`;
    }
    case 'min':
    case 'max':
    case 'pow':
    case 'dot':
      return `${expr.op}(${emitExprWgsl(expr.args[0], resolveParam, structs)}, ${emitExprWgsl(expr.args[1], resolveParam, structs)})`;
    case 'fma':
    case 'clamp':
    case 'mix':
      return `${expr.op}(${emitExprWgsl(expr.args[0], resolveParam, structs)}, ${emitExprWgsl(expr.args[1], resolveParam, structs)}, ${emitExprWgsl(expr.args[2], resolveParam, structs)})`;
    default:
      throw new TypeError(`Unsupported compute-graph expression op "${expr.op}"`);
  }
}

function emitStructDecls(structs) {
  return Object.values(structs).map((l) => l.wgslDecl).join('\n\n');
}

function buildUniformStructWgsl(uniforms, slabSlots = 0) {
  const lines = [
    '  count: u32,',
    '  extra0: u32,',
    '  extra1: u32,',
    '  extra2: u32,',
  ];
  for (let i = 0; i < slabSlots; i++) {
    lines.push(`  slabOff_${i}: vec4<u32>,`);
  }
  // Align user uniforms after header using std140/uniform-safe layout
  for (const u of uniforms) {
    const prim = PRIMITIVE_LAYOUT[u.type] ?? PRIMITIVE_LAYOUT.f32;
    lines.push(`  u_${u.name}: ${prim.wgsl},`);
  }
  return `struct CgUniforms {\n${lines.join('\n')}\n};`;
}

function emitSlabLoadWgsl(type, slabIdx, structs) {
  const vecIdx = slabIdx >> 2;
  const comp = ['x', 'y', 'z', 'w'][slabIdx & 3];
  const offExpr = `uParams.slabOff_${vecIdx}.${comp}`;
  if (type === 'f32') return `bitcast<f32>(packedSlab[${offExpr} + idx])`;
  if (type === 'u32') return `packedSlab[${offExpr} + idx]`;
  if (type === 'i32') return `bitcast<i32>(packedSlab[${offExpr} + idx])`;
  if (type === 'bool') return `(packedSlab[${offExpr} + idx] != 0u)`;
  if (type === 'vec2') return `vec2<f32>(bitcast<f32>(packedSlab[${offExpr} + idx * 2u]), bitcast<f32>(packedSlab[${offExpr} + idx * 2u + 1u]))`;
  if (type === 'vec3') return `vec3<f32>(bitcast<f32>(packedSlab[${offExpr} + idx * 4u]), bitcast<f32>(packedSlab[${offExpr} + idx * 4u + 1u]), bitcast<f32>(packedSlab[${offExpr} + idx * 4u + 2u]))`;
  if (type === 'vec4') return `vec4<f32>(bitcast<f32>(packedSlab[${offExpr} + idx * 4u]), bitcast<f32>(packedSlab[${offExpr} + idx * 4u + 1u]), bitcast<f32>(packedSlab[${offExpr} + idx * 4u + 2u]), bitcast<f32>(packedSlab[${offExpr} + idx * 4u + 3u]))`;
  if (type === 'vec2u') return `vec2<u32>(packedSlab[${offExpr} + idx * 2u], packedSlab[${offExpr} + idx * 2u + 1u])`;
  if (type === 'vec3u') return `vec3<u32>(packedSlab[${offExpr} + idx * 4u], packedSlab[${offExpr} + idx * 4u + 1u], packedSlab[${offExpr} + idx * 4u + 2u])`;
  if (type === 'vec4u') return `vec4<u32>(packedSlab[${offExpr} + idx * 4u], packedSlab[${offExpr} + idx * 4u + 1u], packedSlab[${offExpr} + idx * 4u + 2u], packedSlab[${offExpr} + idx * 4u + 3u])`;
  if (type === 'vec2i') return `vec2<i32>(bitcast<i32>(packedSlab[${offExpr} + idx * 2u]), bitcast<i32>(packedSlab[${offExpr} + idx * 2u + 1u]))`;
  if (type === 'vec3i') return `vec3<i32>(bitcast<i32>(packedSlab[${offExpr} + idx * 4u]), bitcast<i32>(packedSlab[${offExpr} + idx * 4u + 1u]), bitcast<i32>(packedSlab[${offExpr} + idx * 4u + 2u]))`;
  if (type === 'vec4i') return `vec4<i32>(bitcast<i32>(packedSlab[${offExpr} + idx * 4u]), bitcast<i32>(packedSlab[${offExpr} + idx * 4u + 1u]), bitcast<i32>(packedSlab[${offExpr} + idx * 4u + 2u]), bitcast<i32>(packedSlab[${offExpr} + idx * 4u + 3u]))`;
  if (type.startsWith('struct:')) {
    const layout = structs[type.slice(7)];
    const base = `(${offExpr} + idx * ${layout.wordStride}u)`;
    const fieldExprs = layout.fields.map((f) => {
      const fo = `${base} + ${f.wordOffset}u`;
      if (f.components === 1) {
        if (f.scalar === 'u32') return `packedSlab[${fo}]`;
        if (f.scalar === 'i32') return `bitcast<i32>(packedSlab[${fo}])`;
        return `bitcast<f32>(packedSlab[${fo}])`;
      }
      const elems = Array.from({ length: f.components }, (_, c) => {
        const w = `${fo} + ${c}u`;
        return f.scalar === 'u32' ? `packedSlab[${w}]` : (f.scalar === 'i32' ? `bitcast<i32>(packedSlab[${w}])` : `bitcast<f32>(packedSlab[${w}])`);
      }).join(', ');
      return `${f.wgsl}(${elems})`;
    }).join(', ');
    return `${layout.name}(${fieldExprs})`;
  }
  return `bitcast<f32>(packedSlab[${offExpr} + idx])`;
}

function reduceIdentityWgsl(op, type) {
  const sc = scalarOfType(type);
  const w = widthOfType(type);
  const wrap = (lit) => (w > 1 ? `${wgslTypeName(type, {})}(${lit})` : lit);
  if (op === 'sum') return wrap(sc === 'u32' ? '0u' : sc === 'i32' ? '0i' : '0.0');
  if (op === 'prod') return wrap(sc === 'u32' ? '1u' : sc === 'i32' ? '1i' : '1.0');
  if (op === 'min') return wrap(sc === 'u32' ? '0xffffffffu' : sc === 'i32' ? '2147483647i' : '3.4028234e38');
  if (op === 'max') return wrap(sc === 'u32' ? '0u' : sc === 'i32' ? '(-2147483647i - 1i)' : '-3.4028234e38');
  if (op === 'bitAnd') return wrap(sc === 'u32' ? '0xffffffffu' : '-1i');
  if (op === 'bitOr' || op === 'bitXor') return wrap(sc === 'u32' ? '0u' : '0i');
  return wrap(sc === 'u32' ? '0u' : sc === 'i32' ? '0i' : '0.0');
}

function reduceCombineWgsl(op, a, b) {
  if (op === 'sum') return `(${a} + ${b})`;
  if (op === 'prod') return `(${a} * ${b})`;
  if (op === 'min') return `min(${a}, ${b})`;
  if (op === 'max') return `max(${a}, ${b})`;
  if (op === 'bitAnd') return `(${a} & ${b})`;
  if (op === 'bitOr') return `(${a} | ${b})`;
  if (op === 'bitXor') return `(${a} ^ ${b})`;
  return `(${a} + ${b})`;
}

function buildReduceWgsl(node, structs, hasDynCount = false) {
  const tWgsl = wgslTypeName(node.type, structs);
  const idLit = reduceIdentityWgsl(node.op, node.type);
  const comb = (a, b) => reduceCombineWgsl(node.op, a, b);
  const dynBinding = hasDynCount ? '@group(0) @binding(3) var<storage, read> dynCountBuf: array<u32>;\n' : '';
  const effCountLine = hasDynCount ? '  let effCount = min(uRed.count, dynCountBuf[0u]);' : '  let effCount = uRed.count;';
  return `struct ReduceUniform {
  count: u32,
  numBlocks: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> uRed: ReduceUniform;
@group(0) @binding(1) var<storage, read> srcBuf: array<${tWgsl}>;
@group(0) @binding(2) var<storage, read_write> dstBuf: array<${tWgsl}>;
${dynBinding}
var<workgroup> wgData: array<${tWgsl}, ${SCAN_WG_SIZE}>;

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_reduce_blocks(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  if (wgIdx >= uRed.numBlocks) { return; }
  let l = lid.x;
  let gid = wgIdx * ${SCAN_WG_SIZE}u + l;
${effCountLine}
  wgData[l] = select(${idLit}, srcBuf[gid], gid < effCount);
  workgroupBarrier();

  for (var s: u32 = ${SCAN_WG_SIZE >> 1}u; s > 0u; s = s >> 1u) {
    if (l < s) {
      wgData[l] = ${comb('wgData[l]', 'wgData[l + s]')};
    }
    workgroupBarrier();
  }
  if (l == 0u) {
    dstBuf[wgIdx] = wgData[0u];
  }
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_reduce_final(@builtin(local_invocation_id) lid: vec3<u32>) {
  let l = lid.x;
  var acc = ${idLit};
  for (var i: u32 = l; i < uRed.count; i = i + ${SCAN_WG_SIZE}u) {
    acc = ${comb('acc', 'srcBuf[i]')};
  }
  wgData[l] = acc;
  workgroupBarrier();

  for (var s: u32 = ${SCAN_WG_SIZE >> 1}u; s > 0u; s = s >> 1u) {
    if (l < s) {
      wgData[l] = ${comb('wgData[l]', 'wgData[l + s]')};
    }
    workgroupBarrier();
  }
  if (l == 0u) {
    dstBuf[0u] = wgData[0u];
  }
}
`;
}

function buildPrefixSumWgsl(node, structs, hasDynCount = false) {
  const tWgsl = wgslTypeName(node.type, structs);
  const idLit = reduceIdentityWgsl(node.op, node.type);
  const comb = (a, b) => reduceCombineWgsl(node.op, a, b);
  const inclusiveWrite = node.exclusive
    ? 'outBuf[gid] = wgScan[pl];'
    : `outBuf[gid] = ${comb('wgScan[pl]', 'orig')};`;
  const dynBinding = hasDynCount ? '@group(0) @binding(4) var<storage, read> dynCountBuf: array<u32>;\n' : '';
  const effCountExpr = hasDynCount ? 'min(uScan.count, dynCountBuf[0u])' : 'uScan.count';

  // Classic 2-pass reduce-then-scan (NO Decoupled Fallback!), with bank-conflict-free shared-memory padding.
  return `struct ScanUniform {
  count: u32,
  numBlocks: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> uScan: ScanUniform;
@group(0) @binding(1) var<storage, read> srcBuf: array<${tWgsl}>;
@group(0) @binding(2) var<storage, read_write> outBuf: array<${tWgsl}>;
@group(0) @binding(3) var<storage, read_write> blockSums: array<${tWgsl}>;
${dynBinding}
var<workgroup> wgScan: array<${tWgsl}, ${SCAN_PAD_SIZE}>;

fn scanPad(idx: u32) -> u32 {
  return idx + (idx >> 5u);
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_scan_blocks(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  if (wgIdx >= uScan.numBlocks) { return; }
  let l = lid.x;
  let pl = scanPad(l);
  let gid = wgIdx * ${SCAN_WG_SIZE}u + l;
  let effCount = ${effCountExpr};
  let inBounds = gid < effCount;
  let orig = select(${idLit}, srcBuf[gid], inBounds);
  wgScan[pl] = orig;
  workgroupBarrier();

  var offset: u32 = 1u;
  for (var d: u32 = ${SCAN_WG_SIZE >> 1}u; d > 0u; d = d >> 1u) {
    if (l < d) {
      let ai = scanPad(offset * (2u * l + 1u) - 1u);
      let bi = scanPad(offset * (2u * l + 2u) - 1u);
      wgScan[bi] = ${comb('wgScan[bi]', 'wgScan[ai]')};
    }
    offset = offset << 1u;
    workgroupBarrier();
  }

  if (l == 0u) {
    blockSums[wgIdx] = wgScan[${SCAN_LAST_PAD}u];
    wgScan[${SCAN_LAST_PAD}u] = ${idLit};
  }
  workgroupBarrier();

  for (var d: u32 = 1u; d < ${SCAN_WG_SIZE}u; d = d << 1u) {
    offset = offset >> 1u;
    if (l < d) {
      let ai = scanPad(offset * (2u * l + 1u) - 1u);
      let bi = scanPad(offset * (2u * l + 2u) - 1u);
      let tmp = wgScan[ai];
      wgScan[ai] = wgScan[bi];
      wgScan[bi] = ${comb('wgScan[bi]', 'tmp')};
    }
    workgroupBarrier();
  }

  if (inBounds) {
    ${inclusiveWrite}
  }
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_scan_spine(@builtin(local_invocation_id) lid: vec3<u32>) {
  let l = lid.x;
  let pl = scanPad(l);
  let n = uScan.numBlocks;
  var carry = ${idLit};
  for (var base: u32 = 0u; base < n; base = base + ${SCAN_WG_SIZE}u) {
    let idx = base + l;
    wgScan[pl] = select(${idLit}, blockSums[idx], idx < n);
    workgroupBarrier();

    var offset: u32 = 1u;
    for (var d: u32 = ${SCAN_WG_SIZE >> 1}u; d > 0u; d = d >> 1u) {
      if (l < d) {
        let ai = scanPad(offset * (2u * l + 1u) - 1u);
        let bi = scanPad(offset * (2u * l + 2u) - 1u);
        wgScan[bi] = ${comb('wgScan[bi]', 'wgScan[ai]')};
      }
      offset = offset << 1u;
      workgroupBarrier();
    }

    let chunkTotal = wgScan[${SCAN_LAST_PAD}u];
    workgroupBarrier();
    if (l == 0u) {
      wgScan[${SCAN_LAST_PAD}u] = ${idLit};
    }
    workgroupBarrier();

    for (var d: u32 = 1u; d < ${SCAN_WG_SIZE}u; d = d << 1u) {
      offset = offset >> 1u;
      if (l < d) {
        let ai = scanPad(offset * (2u * l + 1u) - 1u);
        let bi = scanPad(offset * (2u * l + 2u) - 1u);
        let tmp = wgScan[ai];
        wgScan[ai] = wgScan[bi];
        wgScan[bi] = ${comb('wgScan[bi]', 'tmp')};
      }
      workgroupBarrier();
    }

    if (idx < n) {
      blockSums[idx] = ${comb('wgScan[pl]', 'carry')};
    }
    carry = ${comb('carry', 'chunkTotal')};
    workgroupBarrier();
  }
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_scan_add_spine(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let gid = wgIdx * ${SCAN_WG_SIZE}u + lid.x;
  let effCount = ${effCountExpr};
  if (gid < effCount && wgIdx > 0u) {
    outBuf[gid] = ${comb('outBuf[gid]', 'blockSums[wgIdx]')};
  }
}
`;
}

function buildCompactWgsl(node, structs, uniforms, hasDynCount = false) {
  const tWgsl = wgslTypeName(node.type, structs);
  const structDecls = emitStructDecls(structs);
  const uniStruct = buildUniformStructWgsl(uniforms, 0);
  const predWgsl = node.predicateExpr
    ? emitExprWgsl(node.predicateExpr, () => 'srcVal', structs)
    : '(maskBuf[idx] != 0u)';
  const predDynBinding = hasDynCount ? '@group(0) @binding(4) var<storage, read> dynCountBuf: array<u32>;\n' : '';
  const predEffCount = hasDynCount ? 'min(uParams.count, dynCountBuf[0u])' : 'uParams.count';
  const scatDynBinding = hasDynCount ? '@group(0) @binding(6) var<storage, read> dynCountBuf: array<u32>;\n' : '';
  const scatEffCount = hasDynCount ? 'min(uCmp.count, dynCountBuf[0u])' : 'uCmp.count';

  const predNormHelpers = [2, 3, 4]
    .filter((w) => predWgsl.includes(`g4_cg_norm_vec${w}(`))
    .map((w) => `fn g4_cg_norm_vec${w}(v: vec${w}<f32>) -> vec${w}<f32> {\n  let d = dot(v, v);\n  return select(vec${w}<f32>(0.0), v * inverseSqrt(max(d, 1e-20)), d > 1e-20);\n}`)
    .join('\n');
  const predPassWgsl = `${structDecls ? `${structDecls}\n\n` : ''}${uniStruct}

@group(0) @binding(0) var<uniform> uParams: CgUniforms;
@group(0) @binding(1) var<storage, read> srcBuf: array<${tWgsl}>;
@group(0) @binding(2) var<storage, read> maskBuf: array<u32>;
@group(0) @binding(3) var<storage, read_write> flagsOut: array<u32>;
${predDynBinding}${predNormHelpers ? `\n${predNormHelpers}\n` : ''}
@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_compact_flags(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let idx = (wid.y * nwg.x + wid.x) * ${SCAN_WG_SIZE}u + lid.x;
  let effCount = ${predEffCount};
  if (idx >= uParams.count) { return; }
  if (idx >= effCount) {
    flagsOut[idx] = 0u;
    return;
  }
  let srcVal = ${node.type === 'bool' ? '(srcBuf[idx] != 0u)' : 'srcBuf[idx]'};
  let keep = ${predWgsl};
  flagsOut[idx] = select(0u, 1u, keep);
}
`;

  const scatterWgsl = `${structDecls ? `${structDecls}\n\n` : ''}struct CompactUniform {
  count: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> uCmp: CompactUniform;
@group(0) @binding(1) var<storage, read> srcBuf: array<${tWgsl}>;
@group(0) @binding(2) var<storage, read> flagsBuf: array<u32>;
@group(0) @binding(3) var<storage, read> offsetsBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<${tWgsl}>;
@group(0) @binding(5) var<storage, read_write> countOut: array<u32>;
${scatDynBinding}
@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_compact_scatter(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let idx = (wid.y * nwg.x + wid.x) * ${SCAN_WG_SIZE}u + lid.x;
  let effCount = ${scatEffCount};
  if (effCount == 0u) {
    if (idx == 0u) { countOut[0u] = 0u; }
    return;
  }
  if (idx >= effCount) { return; }
  let flag = flagsBuf[idx];
  let dst = offsetsBuf[idx];
  if (flag != 0u) {
    outBuf[dst] = srcBuf[idx];
  }
  if (idx + 1u == effCount) {
    countOut[0u] = dst + flag;
  }
}
`;

  return { predPassWgsl, scatterWgsl };
}

function buildRadixSortWgsl(node, structs, hasDynCount = false) {
  const radixBits = node.radixBits === 8 ? 8 : 4;
  const bins = 1 << radixBits;
  const mask = bins - 1;
  const hasVals = Boolean(node.values);
  const valWgsl = hasVals ? wgslTypeName(node.valuesType, structs) : 'u32';
  const dynBinding = hasDynCount ? '@group(0) @binding(7) var<storage, read> dynCountBuf: array<u32>;\n' : '';
  const effCountExpr = hasDynCount ? 'min(rUni.count, dynCountBuf[0u])' : 'rUni.count';

  // Race-free 2-pass reduce-then-scan LSD radix sort (NO Decoupled Fallback!), with padded bank-conflict-free scans.
  // Workgroup memory: wgHist (64 B or 1024 B) + wgScan (528 B) = <= 1552 B << 16 KB!
  // Storage buffers: 6 (or 7 with dynamic compact count) <= 8!
  return `struct RadixSortUniform {
  count: u32,
  shift: u32,
  numBlocks: u32,
  totalHist: u32,
};

@group(0) @binding(0) var<uniform> rUni: RadixSortUniform;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<${valWgsl}>;
@group(0) @binding(3) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> valsOut: array<${valWgsl}>;
@group(0) @binding(5) var<storage, read_write> blockHist: array<u32>;
@group(0) @binding(6) var<storage, read_write> spineSums: array<u32>;
${dynBinding}
var<workgroup> wgHist: array<atomic<u32>, ${bins}>;
var<workgroup> wgScan: array<u32, ${SCAN_PAD_SIZE}>;

fn scanPad(idx: u32) -> u32 {
  return idx + (idx >> 5u);
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_radix_histogram(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  if (wgIdx >= rUni.numBlocks) { return; }
  let l = lid.x;
  for (var b: u32 = l; b < ${bins}u; b = b + ${SCAN_WG_SIZE}u) {
    atomicStore(&wgHist[b], 0u);
  }
  workgroupBarrier();

  let gid = wgIdx * ${SCAN_WG_SIZE}u + l;
  let effCount = ${effCountExpr};
  if (gid < effCount) {
    let digit = (keysIn[gid] >> rUni.shift) & ${mask}u;
    atomicAdd(&wgHist[digit], 1u);
  }
  workgroupBarrier();

  for (var b: u32 = l; b < ${bins}u; b = b + ${SCAN_WG_SIZE}u) {
    blockHist[b * rUni.numBlocks + wgIdx] = atomicLoad(&wgHist[b]);
  }
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_radix_scan_blocks(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let histBlocks = (rUni.totalHist + ${SCAN_WG_SIZE - 1}u) / ${SCAN_WG_SIZE}u;
  if (wgIdx >= histBlocks) { return; }
  let l = lid.x;
  let pl = scanPad(l);
  let gid = wgIdx * ${SCAN_WG_SIZE}u + l;
  wgScan[pl] = select(0u, blockHist[gid], gid < rUni.totalHist);
  workgroupBarrier();

  var offset: u32 = 1u;
  for (var d: u32 = ${SCAN_WG_SIZE >> 1}u; d > 0u; d = d >> 1u) {
    if (l < d) {
      let ai = scanPad(offset * (2u * l + 1u) - 1u);
      let bi = scanPad(offset * (2u * l + 2u) - 1u);
      wgScan[bi] = wgScan[bi] + wgScan[ai];
    }
    offset = offset << 1u;
    workgroupBarrier();
  }
  if (l == 0u) {
    spineSums[wgIdx] = wgScan[${SCAN_LAST_PAD}u];
    wgScan[${SCAN_LAST_PAD}u] = 0u;
  }
  workgroupBarrier();

  for (var d: u32 = 1u; d < ${SCAN_WG_SIZE}u; d = d << 1u) {
    offset = offset >> 1u;
    if (l < d) {
      let ai = scanPad(offset * (2u * l + 1u) - 1u);
      let bi = scanPad(offset * (2u * l + 2u) - 1u);
      let tmp = wgScan[ai];
      wgScan[ai] = wgScan[bi];
      wgScan[bi] = wgScan[bi] + tmp;
    }
    workgroupBarrier();
  }

  if (gid < rUni.totalHist) {
    blockHist[gid] = wgScan[pl];
  }
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_radix_scan_spine(@builtin(local_invocation_id) lid: vec3<u32>) {
  let l = lid.x;
  let pl = scanPad(l);
  let spineLen = (rUni.totalHist + ${SCAN_WG_SIZE - 1}u) / ${SCAN_WG_SIZE}u;
  var carry: u32 = 0u;
  for (var base: u32 = 0u; base < spineLen; base = base + ${SCAN_WG_SIZE}u) {
    let idx = base + l;
    wgScan[pl] = select(0u, spineSums[idx], idx < spineLen);
    workgroupBarrier();

    var offset: u32 = 1u;
    for (var d: u32 = ${SCAN_WG_SIZE >> 1}u; d > 0u; d = d >> 1u) {
      if (l < d) {
        let ai = scanPad(offset * (2u * l + 1u) - 1u);
        let bi = scanPad(offset * (2u * l + 2u) - 1u);
        wgScan[bi] = wgScan[bi] + wgScan[ai];
      }
      offset = offset << 1u;
      workgroupBarrier();
    }
    let chunkTotal = wgScan[${SCAN_LAST_PAD}u];
    workgroupBarrier();
    if (l == 0u) {
      wgScan[${SCAN_LAST_PAD}u] = 0u;
    }
    workgroupBarrier();
    for (var d: u32 = 1u; d < ${SCAN_WG_SIZE}u; d = d << 1u) {
      offset = offset >> 1u;
      if (l < d) {
        let ai = scanPad(offset * (2u * l + 1u) - 1u);
        let bi = scanPad(offset * (2u * l + 2u) - 1u);
        let tmp = wgScan[ai];
        wgScan[ai] = wgScan[bi];
        wgScan[bi] = wgScan[bi] + tmp;
      }
      workgroupBarrier();
    }
    if (idx < spineLen) {
      spineSums[idx] = wgScan[pl] + carry;
    }
    carry = carry + chunkTotal;
    workgroupBarrier();
  }
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_radix_add_spine(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let gid = wgIdx * ${SCAN_WG_SIZE}u + lid.x;
  if (gid < rUni.totalHist && wgIdx > 0u) {
    blockHist[gid] = blockHist[gid] + spineSums[wgIdx];
  }
}

@compute @workgroup_size(${SCAN_WG_SIZE}, 1, 1)
fn cs_radix_scatter(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  if (wgIdx >= rUni.numBlocks) { return; }
  let l = lid.x;
  let gid = wgIdx * ${SCAN_WG_SIZE}u + l;
  let effCount = ${effCountExpr};
  let inBounds = gid < effCount;
  let key = select(0u, keysIn[gid], inBounds);
  let digit = (key >> rUni.shift) & ${mask}u;
  wgScan[l] = select(0xffffffffu, digit, inBounds);
  workgroupBarrier();

  if (inBounds) {
    var localRank: u32 = 0u;
    for (var k: u32 = 0u; k < l; k = k + 1u) {
      if (wgScan[k] == digit) {
        localRank = localRank + 1u;
      }
    }
    let dst = blockHist[digit * rUni.numBlocks + wgIdx] + localRank;
    keysOut[dst] = key;
    ${hasVals ? 'valsOut[dst] = valsIn[gid];' : ''}
  }
}
`;
}

const INDIRECT_DISPATCH_ARGS_WGSL = `struct IndirectCfg {
  wgSize: u32,
  maxWgX: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> uCfg: IndirectCfg;
@group(0) @binding(1) var<storage, read> countBuf: array<u32>;
@group(0) @binding(2) var<storage, read_write> indirectArgs: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn cs_build_indirect_args() {
  let n = countBuf[0u];
  let groups = (n + uCfg.wgSize - 1u) / max(1u, uCfg.wgSize);
  let maxX = max(1u, uCfg.maxWgX);
  if (groups <= maxX) {
    indirectArgs[0u] = groups;
    indirectArgs[1u] = 1u;
  } else {
    indirectArgs[0u] = maxX;
    indirectArgs[1u] = (groups + maxX - 1u) / maxX;
  }
  indirectArgs[2u] = 1u;
}
`;

// ============================================================================
// Graph Compiler (`compileComputeGraph`): Fusion + <= 8 Storage Packing + Passes
// ============================================================================

/**
 * Compile a serializable compute-graph AST into baseline WGSL 1.0 compute passes with:
 * - Automatic element-wise map kernel fusion
 * - Automatic storage-buffer slab packing when inputs + outputs > 8
 * - Race-free 2-pass reduce-then-scan for reduce, prefixSum, compact, and radixSort
 * - Indirect dispatch argument generation for dynamic-count passes
 */
export function compileComputeGraph(rawAst, opts = {}) {
  const ast = rawAst?.ast ?? rawAst;
  if (!ast || !Array.isArray(ast.nodes)) {
    throw new TypeError('compileComputeGraph(ast): invalid AST');
  }

  const maxStorage = Math.max(2, Math.min(MAX_STORAGE_BUFFERS_PER_STAGE, opts.maxStorageBuffers ?? MAX_STORAGE_BUFFERS_PER_STAGE));
  const enableFusion = opts.fuse !== false;

  // Rebuild std430 struct layouts from AST
  const structs = {};
  for (const [k, s] of Object.entries(ast.structs ?? {})) {
    structs[k] = layoutStructStd430(s.fields, s.name ?? k);
  }

  const nodeMap = new Map(ast.nodes.map((n) => [n.id, n]));
  const outputIdSet = new Set(Object.values(ast.outputs ?? {}));

  // Count consumers per node for kernel fusion eligibility
  const consumerMap = new Map();
  const addConsumer = (srcId, consumerId) => {
    if (!srcId) return;
    let list = consumerMap.get(srcId);
    if (!list) { list = []; consumerMap.set(srcId, list); }
    list.push(consumerId);
  };
  for (const n of ast.nodes) {
    if (n.kind === 'map') {
      for (const s of n.sources) addConsumer(s, n.id);
      if (n.indirectCountId) addConsumer(n.indirectCountId, n.id);
    } else if (n.kind === 'reduce' || n.kind === 'prefixSum') {
      addConsumer(n.source, n.id);
    } else if (n.kind === 'compact') {
      addConsumer(n.source, n.id);
      if (n.maskId) addConsumer(n.maskId, n.id);
    } else if (n.kind === 'radixSort') {
      addConsumer(n.keys, n.id);
      if (n.values) addConsumer(n.values, n.id);
    }
  }

  // Propagate dynamic element counts from compact() outputs through downstream nodes so GPU
  // passes never process stale tail elements beyond countBuf[0].
  const dynCountOf = new Map(); // nodeId -> countBufferId
  for (const n of ast.nodes) {
    if (n.kind === 'compact') {
      dynCountOf.set(n.id, n.countId);
    } else if (n.kind === 'map') {
      const inherited = n.indirectCountId ?? n.sources.map((s) => dynCountOf.get(s)).find(Boolean) ?? null;
      if (inherited) dynCountOf.set(n.id, inherited);
    } else if (n.kind === 'prefixSum') {
      const inherited = dynCountOf.get(n.source) ?? null;
      if (inherited) dynCountOf.set(n.id, inherited);
    } else if (n.kind === 'radixSort') {
      const inherited = dynCountOf.get(n.keys) ?? null;
      if (inherited) {
        dynCountOf.set(n.id, inherited);
        if (n.valuesOutId) dynCountOf.set(n.valuesOutId, inherited);
      }
    }
  }

  // Element-wise kernel fusion: identify single-use non-output map nodes consumed only by a downstream map
  // sharing the same effective indirect/dynamic count (domain).
  const fusedInto = new Map(); // childMapId -> parentMapId (or chain root)
  const effCountOf = (m) => m.indirectCountId ?? dynCountOf.get(m.id) ?? null;
  const canInlineMap = (id, consumerNode) => {
    if (!enableFusion) return false;
    const m = nodeMap.get(id);
    if (!m || m.kind !== 'map' || m.noFuse) return false;
    if (outputIdSet.has(id)) return false;
    if (effCountOf(m) !== effCountOf(consumerNode)) return false;
    const consumers = consumerMap.get(id) ?? [];
    return consumers.length === 1 && consumers[0] === consumerNode.id;
  };

  // Collect fused chain for a map root (in topological order from earliest fused map -> root)
  const collectFusedChain = (rootMap) => {
    const chain = [];
    const visited = new Set();
    const visit = (m) => {
      if (visited.has(m.id)) return;
      visited.add(m.id);
      for (const sId of m.sources) {
        if (canInlineMap(sId, m)) {
          const upstream = nodeMap.get(sId);
          fusedInto.set(sId, rootMap.id);
          visit(upstream);
        }
      }
      chain.push(m);
    };
    visit(rootMap);
    return chain;
  };

  // Mark which maps get fused into downstream maps
  const mapChains = new Map();
  for (const n of ast.nodes) {
    if (n.kind !== 'map') continue;
    const consumers = consumerMap.get(n.id) ?? [];
    if (enableFusion && !n.noFuse && !outputIdSet.has(n.id) && consumers.length === 1) {
      const c = nodeMap.get(consumers[0]);
      if (c && c.kind === 'map' && effCountOf(c) === effCountOf(n)) {
        // Will be folded into `c` when `c` is compiled
        continue;
      }
    }
    mapChains.set(n.id, collectFusedChain(n));
  }

  const passes = [];
  const fusionChains = [];
  let originalMapNodes = 0;
  let emittedMapPasses = 0;
  let fusedNodesCount = 0;
  let hasIndirectDispatch = false;
  const emittedIndirectCounts = new Set();

  const ensureIndirectPass = (countId, wgSize) => {
    const key = `${countId}@${wgSize}`;
    const indirectBufferId = `__indirect_${countId}_${wgSize}`;
    if (!emittedIndirectCounts.has(key)) {
      emittedIndirectCounts.add(key);
      hasIndirectDispatch = true;
      passes.push({
        id: `indirect_${countId}`,
        kind: 'indirectArgs',
        countId,
        indirectBufferId,
        workgroupSize: wgSize,
        wgsl: INDIRECT_DISPATCH_ARGS_WGSL,
        entryPoint: 'cs_build_indirect_args',
        storageBufferCount: 2,
        workgroupMemoryBytes: 0,
      });
    }
    return indirectBufferId;
  };

  for (const n of ast.nodes) {
    if (n.kind === 'input' || n.kind === 'compactCount' || n.kind === 'radixSortValues') continue;

    if (n.kind === 'map') {
      originalMapNodes++;
      if (!mapChains.has(n.id)) {
        fusedNodesCount++;
        continue;
      }
      emittedMapPasses++;
      const chain = mapChains.get(n.id);
      if (chain.length > 1) {
        fusionChains.push(chain.map((m) => m.id));
      }

      // Collect unique external storage inputs referenced by this fused chain
      const inChainSet = new Set(chain.map((m) => m.id));
      const extInputs = [];
      const extInputSet = new Set();
      for (const m of chain) {
        for (const sId of m.sources) {
          if (!inChainSet.has(sId) && !extInputSet.has(sId)) {
            extInputSet.add(sId);
            extInputs.push({ id: sId, type: nodeMap.get(sId).type });
          }
        }
      }

      // Reserve 1 storage slot for output + optional 1 slot for indirectCount if used (or inherited from compact)
      const effectiveIndirectCountId = effCountOf(n);
      const hasIndirect = Boolean(effectiveIndirectCountId);
      const indirectBufferId = hasIndirect ? ensureIndirectPass(effectiveIndirectCountId, n.workgroupSize) : null;
      const reservedWrite = 1 + (hasIndirect ? 1 : 0);
      const directBudget = maxStorage - reservedWrite;

      // Auto-pack read-only inputs into packedSlab when external inputs exceed WebGPU 1.0 limit (<= 8 storage buffers/stage)!
      let directInputs = extInputs;
      let packedInputs = [];
      if (extInputs.length > directBudget) {
        // Reserve 1 slot for packedSlab, keep directBudget - 1 direct inputs, pack the rest
        const directCount = Math.max(0, directBudget - 1);
        directInputs = extInputs.slice(0, directCount);
        packedInputs = extInputs.slice(directCount);
      }

      const slabVecCount = Math.ceil(packedInputs.length / 4);
      const structDecls = emitStructDecls(structs);
      const uniStruct = buildUniformStructWgsl(ast.uniforms, slabVecCount);

      let bindingIdx = 0;
      const bindingLines = [`@group(0) @binding(${bindingIdx++}) var<uniform> uParams: CgUniforms;`];
      const storageBindings = [];
      const inputReadExpr = new Map();

      for (let i = 0; i < directInputs.length; i++) {
        const inp = directInputs[i];
        const b = bindingIdx++;
        const varName = `in_${i}`;
        bindingLines.push(`@group(0) @binding(${b}) var<storage, read> ${varName}: array<${wgslTypeName(inp.type, structs)}>;`);
        storageBindings.push({ binding: b, id: inp.id, access: 'read', type: inp.type });
        inputReadExpr.set(inp.id, inp.type === 'bool' ? `(${varName}[idx] != 0u)` : `${varName}[idx]`);
      }

      if (packedInputs.length > 0) {
        const b = bindingIdx++;
        bindingLines.push(`@group(0) @binding(${b}) var<storage, read> packedSlab: array<u32>;`);
        storageBindings.push({ binding: b, id: `__slab_${n.id}`, access: 'read', type: 'u32', isSlab: true });
        for (let k = 0; k < packedInputs.length; k++) {
          inputReadExpr.set(packedInputs[k].id, emitSlabLoadWgsl(packedInputs[k].type, k, structs));
        }
      }

      let countGuardExpr = 'uParams.count';
      if (hasIndirect) {
        const b = bindingIdx++;
        bindingLines.push(`@group(0) @binding(${b}) var<storage, read> indirectCountBuf: array<u32>;`);
        storageBindings.push({ binding: b, id: effectiveIndirectCountId, access: 'read', type: 'u32' });
        countGuardExpr = 'min(uParams.count, indirectCountBuf[0u])';
      }

      const outBinding = bindingIdx++;
      bindingLines.push(`@group(0) @binding(${outBinding}) var<storage, read_write> outBuf: array<${wgslTypeName(n.type, structs)}>;`);
      storageBindings.push({ binding: outBinding, id: n.id, access: 'read_write', type: n.type });

      // Emit fused body statements with 2D-safe linearized workgroup index
      const bodyLines = [
        `  let idx = (wid.y * nwg.x + wid.x) * ${n.workgroupSize}u + lid.x;`,
        `  if (idx >= ${countGuardExpr}) { return; }`,
      ];
      const localVarByNode = new Map();
      for (let ci = 0; ci < chain.length; ci++) {
        const m = chain[ci];
        const resolveParam = (_slot, srcId) => {
          if (localVarByNode.has(srcId)) return localVarByNode.get(srcId);
          return inputReadExpr.get(srcId);
        };
        const rhs = emitExprWgsl(m.expr, resolveParam, structs);
        if (ci + 1 < chain.length) {
          const vName = `fused_${ci}`;
          const localType = m.type === 'bool' ? 'bool' : wgslTypeName(m.type, structs);
          bodyLines.push(`  let ${vName}: ${localType} = ${rhs};`);
          localVarByNode.set(m.id, vName);
        } else {
          bodyLines.push(`  outBuf[idx] = ${n.type === 'bool' ? `select(0u, 1u, ${rhs})` : rhs};`);
        }
      }

      const cgNormHelpers = [];
      for (const w of [2, 3, 4]) {
        if (bodyLines.some((l) => l.includes(`g4_cg_norm_vec${w}(`))) {
          cgNormHelpers.push(`fn g4_cg_norm_vec${w}(v: vec${w}<f32>) -> vec${w}<f32> {\n  let d = dot(v, v);\n  return select(vec${w}<f32>(0.0), v * inverseSqrt(max(d, 1e-20)), d > 1e-20);\n}`);
        }
      }
      const normHelperBlock = cgNormHelpers.length > 0 ? `${cgNormHelpers.join('\n')}\n\n` : '';
      const wgsl = `${structDecls ? `${structDecls}\n\n` : ''}${uniStruct}\n\n${bindingLines.join('\n')}\n\n${normHelperBlock}@compute @workgroup_size(${n.workgroupSize}, 1, 1)\nfn cs_map_${n.id}(\n  @builtin(local_invocation_id) lid: vec3<u32>,\n  @builtin(workgroup_id) wid: vec3<u32>,\n  @builtin(num_workgroups) nwg: vec3<u32>\n) {\n${bodyLines.join('\n')}\n}\n`;

      passes.push({
        id: n.id,
        kind: 'map',
        outputId: n.id,
        outputType: n.type,
        chain,
        fusedFrom: chain.map((m) => m.id),
        directInputs,
        packedInputs,
        storageBindings,
        storageBufferCount: storageBindings.length,
        workgroupMemoryBytes: 0,
        workgroupSize: n.workgroupSize,
        indirectDispatch: hasIndirect ? { countId: effectiveIndirectCountId, indirectBufferId, workgroupSize: n.workgroupSize } : null,
        wgsl,
        entryPoint: `cs_map_${n.id}`,
      });
    } else if (n.kind === 'reduce') {
      const dynamicCountId = dynCountOf.get(n.source) ?? null;
      const wgsl = buildReduceWgsl(n, structs, Boolean(dynamicCountId));
      const elemBytes = normalizeTypeSpec(n.type, structs).size;
      passes.push({
        id: n.id,
        kind: 'reduce',
        op: n.op,
        sourceId: n.source,
        dynamicCountId,
        outputId: n.id,
        outputType: n.type,
        wgsl,
        entryPoints: ['cs_reduce_blocks', 'cs_reduce_final'],
        storageBufferCount: dynamicCountId ? 3 : 2,
        workgroupMemoryBytes: SCAN_WG_SIZE * elemBytes,
        workgroupSize: SCAN_WG_SIZE,
      });
    } else if (n.kind === 'prefixSum') {
      const dynamicCountId = dynCountOf.get(n.source) ?? null;
      const wgsl = buildPrefixSumWgsl(n, structs, Boolean(dynamicCountId));
      const elemBytes = normalizeTypeSpec(n.type, structs).size;
      passes.push({
        id: n.id,
        kind: 'prefixSum',
        op: n.op,
        exclusive: n.exclusive,
        sourceId: n.source,
        dynamicCountId,
        outputId: n.id,
        outputType: n.type,
        wgsl,
        entryPoints: ['cs_scan_blocks', 'cs_scan_spine', 'cs_scan_add_spine'],
        storageBufferCount: dynamicCountId ? 4 : 3,
        workgroupMemoryBytes: SCAN_PAD_SIZE * elemBytes,
        workgroupSize: SCAN_WG_SIZE,
      });
    } else if (n.kind === 'compact') {
      const dynamicCountId = dynCountOf.get(n.source) ?? null;
      const { predPassWgsl, scatterWgsl } = buildCompactWgsl(n, structs, ast.uniforms, Boolean(dynamicCountId));
      const scanWgsl = buildPrefixSumWgsl({ type: 'u32', op: 'sum', exclusive: true }, structs, false);
      passes.push({
        id: n.id,
        kind: 'compact',
        sourceId: n.source,
        dynamicCountId,
        maskId: n.maskId,
        predicateExpr: n.predicateExpr,
        outputId: n.id,
        countId: n.countId,
        outputType: n.type,
        wgsl: scatterWgsl,
        predWgsl: predPassWgsl,
        scanWgsl,
        entryPoints: ['cs_compact_flags', 'cs_scan_blocks', 'cs_scan_spine', 'cs_scan_add_spine', 'cs_compact_scatter'],
        storageBufferCount: dynamicCountId ? 6 : 5, // scatter stage uses <= 6 storage buffers <= 8
        workgroupMemoryBytes: SCAN_PAD_SIZE * 4,
        workgroupSize: SCAN_WG_SIZE,
      });
    } else if (n.kind === 'radixSort') {
      const dynamicCountId = dynCountOf.get(n.keys) ?? null;
      const wgsl = buildRadixSortWgsl(n, structs, Boolean(dynamicCountId));
      const bins = 1 << n.radixBits;
      passes.push({
        id: n.id,
        kind: 'radixSort',
        keysId: n.keys,
        valuesId: n.values,
        valuesType: n.valuesType,
        dynamicCountId,
        outputId: n.id,
        valuesOutId: n.valuesOutId,
        radixBits: n.radixBits,
        bits: n.bits,
        sortPasses: n.passes,
        wgsl,
        entryPoints: ['cs_radix_histogram', 'cs_radix_scan_blocks', 'cs_radix_scan_spine', 'cs_radix_add_spine', 'cs_radix_scatter'],
        storageBufferCount: dynamicCountId ? 7 : 6, // <= 8
        workgroupMemoryBytes: (bins + SCAN_PAD_SIZE) * 4, // <= 1552 B << 16 KB
        workgroupSize: SCAN_WG_SIZE,
      });
    }
  }

  return {
    kind: 'CompiledComputeGraph',
    ast,
    structs,
    passes,
    outputs: { ...ast.outputs },
    hasIndirectDispatch,
    maxStorageBuffersUsed: passes.reduce((mx, p) => Math.max(mx, p.storageBufferCount), 0),
    maxWorkgroupMemoryBytes: passes.reduce((mx, p) => Math.max(mx, p.workgroupMemoryBytes ?? 0), 0),
    fusionReport: {
      originalMapNodes,
      emittedMapPasses,
      fusedNodesCount,
      chains: fusionChains,
    },
  };
}

// ============================================================================
// Deterministic Pure-JS Execution Engine (Bit/Float-Exact Parity)
// ============================================================================

const f32r = Math.fround;

function evalExprCpu(expr, env) {
  switch (expr.op) {
    case 'const':
      if (expr.type === 'u32') return expr.value >>> 0;
      if (expr.type === 'i32') return expr.value | 0;
      if (expr.type === 'bool') return Boolean(expr.value);
      return f32r(expr.value);
    case 'index':
      return env.index >>> 0;
    case 'uniform':
      return env.uniforms[expr.name];
    case 'param':
      return env.params[expr.sourceId];
    case 'splat': {
      const v = evalExprCpu(expr.args[0], env);
      const w = widthOfType(expr.type);
      return new Array(w).fill(v);
    }
    case 'vec':
      return expr.args.map((a) => evalExprCpu(a, env));
    case 'struct': {
      const layout = env.structs[expr.structName];
      const obj = {};
      for (let i = 0; i < layout.fields.length; i++) {
        obj[layout.fields[i].name] = evalExprCpu(expr.args[i], env);
      }
      return obj;
    }
    case 'swizzle': {
      const v = evalExprCpu(expr.args[0], env);
      const map = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };
      if (expr.mask.length === 1) return v[map[expr.mask]];
      return [...expr.mask].map((ch) => v[map[ch]]);
    }
    case 'field':
      return evalExprCpu(expr.args[0], env)[expr.fieldName];
    case 'neg': {
      const v = evalExprCpu(expr.args[0], env);
      const sc = scalarOfType(expr.type);
      const fn = (x) => (sc === 'i32' ? (-x) | 0 : f32r(-x));
      return Array.isArray(v) ? v.map(fn) : fn(v);
    }
    case 'cast': {
      const v = evalExprCpu(expr.args[0], env);
      const sc = scalarOfType(expr.type);
      const fn = sc === 'u32' ? (x) => (x >>> 0) : sc === 'i32' ? (x) => (x | 0) : f32r;
      return Array.isArray(v) ? v.map(fn) : fn(v);
    }
    case 'add':
    case 'sub':
    case 'mul':
    case 'div':
    case 'min':
    case 'max':
    case 'pow':
    case 'bitAnd':
    case 'bitOr':
    case 'bitXor':
    case 'shl':
    case 'shr': {
      const a = evalExprCpu(expr.args[0], env);
      const b = evalExprCpu(expr.args[1], env);
      const sc = scalarOfType(expr.type);
      const scalarOp = (x, y) => {
        if (expr.op === 'add') return sc === 'u32' ? ((x + y) >>> 0) : sc === 'i32' ? ((x + y) | 0) : f32r(x + y);
        if (expr.op === 'sub') return sc === 'u32' ? ((x - y) >>> 0) : sc === 'i32' ? ((x - y) | 0) : f32r(x - y);
        if (expr.op === 'mul') return sc === 'u32' ? (Math.imul(x, y) >>> 0) : sc === 'i32' ? Math.imul(x, y) : f32r(x * y);
        if (expr.op === 'div') {
          if (sc === 'u32') return (y === 0 ? x : Math.trunc(x / y)) >>> 0;
          if (sc === 'i32') return (y === 0 ? x : (x === -2147483648 && y === -1) ? -2147483648 : Math.trunc(x / y)) | 0;
          return f32r(x / y);
        }
        if (expr.op === 'min') return x < y ? x : y;
        if (expr.op === 'max') return x > y ? x : y;
        if (expr.op === 'pow') return f32r(Math.pow(x, y));
        if (expr.op === 'bitAnd') return sc === 'u32' ? ((x & y) >>> 0) : ((x & y) | 0);
        if (expr.op === 'bitOr') return sc === 'u32' ? ((x | y) >>> 0) : ((x | y) | 0);
        if (expr.op === 'bitXor') return sc === 'u32' ? ((x ^ y) >>> 0) : ((x ^ y) | 0);
        if (expr.op === 'shl') return sc === 'u32' ? ((x << (y & 31)) >>> 0) : ((x << (y & 31)) | 0);
        if (expr.op === 'shr') return sc === 'u32' ? (x >>> (y & 31)) : (x >> (y & 31));
        return x;
      };
      return Array.isArray(a) ? a.map((x, i) => scalarOp(x, b[i])) : scalarOp(a, b);
    }
    case 'lt': return evalExprCpu(expr.args[0], env) < evalExprCpu(expr.args[1], env);
    case 'le': return evalExprCpu(expr.args[0], env) <= evalExprCpu(expr.args[1], env);
    case 'gt': return evalExprCpu(expr.args[0], env) > evalExprCpu(expr.args[1], env);
    case 'ge': return evalExprCpu(expr.args[0], env) >= evalExprCpu(expr.args[1], env);
    case 'eq': return evalExprCpu(expr.args[0], env) === evalExprCpu(expr.args[1], env);
    case 'ne': return evalExprCpu(expr.args[0], env) !== evalExprCpu(expr.args[1], env);
    case 'select': {
      const c = evalExprCpu(expr.args[0], env);
      const t = evalExprCpu(expr.args[1], env);
      const f = evalExprCpu(expr.args[2], env);
      return c ? t : f;
    }
    case 'abs': { const v = evalExprCpu(expr.args[0], env); return Array.isArray(v) ? v.map((x) => f32r(Math.abs(x))) : f32r(Math.abs(v)); }
    case 'sqrt': { const v = evalExprCpu(expr.args[0], env); return Array.isArray(v) ? v.map((x) => f32r(Math.sqrt(x))) : f32r(Math.sqrt(v)); }
    case 'sin': { const v = evalExprCpu(expr.args[0], env); return Array.isArray(v) ? v.map((x) => f32r(Math.sin(x))) : f32r(Math.sin(v)); }
    case 'cos': { const v = evalExprCpu(expr.args[0], env); return Array.isArray(v) ? v.map((x) => f32r(Math.cos(x))) : f32r(Math.cos(v)); }
    case 'floor': { const v = evalExprCpu(expr.args[0], env); return Array.isArray(v) ? v.map((x) => f32r(Math.floor(x))) : f32r(Math.floor(v)); }
    case 'ceil': { const v = evalExprCpu(expr.args[0], env); return Array.isArray(v) ? v.map((x) => f32r(Math.ceil(x))) : f32r(Math.ceil(v)); }
    case 'fract': { const v = evalExprCpu(expr.args[0], env); return Array.isArray(v) ? v.map((x) => f32r(x - Math.floor(x))) : f32r(v - Math.floor(v)); }
    case 'fma': {
      const a = evalExprCpu(expr.args[0], env), b = evalExprCpu(expr.args[1], env), c = evalExprCpu(expr.args[2], env);
      return Array.isArray(a)
        ? a.map((x, i) => f32r(f32r(x * (Array.isArray(b) ? b[i] : b)) + (Array.isArray(c) ? c[i] : c)))
        : f32r(f32r(a * b) + c);
    }
    case 'clamp': {
      const x = evalExprCpu(expr.args[0], env), lo = evalExprCpu(expr.args[1], env), hi = evalExprCpu(expr.args[2], env);
      const cl = (v, a, b) => (v < a ? a : v > b ? b : v);
      return Array.isArray(x)
        ? x.map((v, i) => cl(v, Array.isArray(lo) ? lo[i] : lo, Array.isArray(hi) ? hi[i] : hi))
        : cl(x, lo, hi);
    }
    case 'mix': {
      const a = evalExprCpu(expr.args[0], env), b = evalExprCpu(expr.args[1], env), t = evalExprCpu(expr.args[2], env);
      return Array.isArray(a)
        ? a.map((v, i) => f32r(v + ((Array.isArray(b) ? b[i] : b) - v) * (Array.isArray(t) ? t[i] : t)))
        : f32r(a + (b - a) * t);
    }
    case 'dot': {
      const a = evalExprCpu(expr.args[0], env), b = evalExprCpu(expr.args[1], env);
      let s = 0;
      for (let i = 0; i < a.length; i++) s = f32r(s + f32r(a[i] * b[i]));
      return s;
    }
    case 'length': {
      const a = evalExprCpu(expr.args[0], env);
      let s = 0;
      for (let i = 0; i < a.length; i++) s = f32r(s + f32r(a[i] * a[i]));
      return f32r(Math.sqrt(s));
    }
    case 'normalize': {
      const a = evalExprCpu(expr.args[0], env);
      let s = 0;
      for (let i = 0; i < a.length; i++) s += a[i] * a[i];
      const inv = s > 1e-20 ? 1 / Math.sqrt(s) : 0;
      return a.map((x) => f32r(x * inv));
    }
    default:
      throw new TypeError(`evalExprCpu: unsupported op "${expr.op}"`);
  }
}

function reduceIdentityCpu(op, type) {
  const sc = scalarOfType(type);
  const w = widthOfType(type);
  let val = 0;
  if (op === 'sum' || op === 'bitOr' || op === 'bitXor') val = 0;
  else if (op === 'prod') val = 1;
  else if (op === 'min') val = sc === 'u32' ? 0xffffffff : sc === 'i32' ? 2147483647 : 3.4028234e38;
  else if (op === 'max') val = sc === 'u32' ? 0 : sc === 'i32' ? -2147483648 : -3.4028234e38;
  else if (op === 'bitAnd') val = sc === 'u32' ? 0xffffffff : -1;
  return w > 1 ? new Array(w).fill(val) : val;
}

function reduceCombineCpu(op, type, a, b) {
  const sc = scalarOfType(type);
  const scalarComb = (x, y) => {
    if (op === 'sum') return sc === 'u32' ? ((x + y) >>> 0) : sc === 'i32' ? ((x + y) | 0) : f32r(x + y);
    if (op === 'prod') return sc === 'u32' ? (Math.imul(x, y) >>> 0) : sc === 'i32' ? Math.imul(x, y) : f32r(x * y);
    if (op === 'min') return x < y ? x : y;
    if (op === 'max') return x > y ? x : y;
    if (op === 'bitAnd') return sc === 'u32' ? ((x & y) >>> 0) : ((x & y) | 0);
    if (op === 'bitOr') return sc === 'u32' ? ((x | y) >>> 0) : ((x | y) | 0);
    if (op === 'bitXor') return sc === 'u32' ? ((x ^ y) >>> 0) : ((x ^ y) | 0);
    return x;
  };
  return Array.isArray(a) ? a.map((x, i) => scalarComb(x, b[i])) : scalarComb(a, b);
}

function decodeInputArrayCpu(raw, type, structs) {
  if (type.startsWith('struct:')) {
    const layout = structs[type.slice(7)];
    if (Array.isArray(raw)) return raw;
    return unpackStructStd430(layout, raw);
  }
  const w = widthOfType(type);
  const sc = scalarOfType(type);
  if (w === 1) {
    if (sc === 'u32') return raw instanceof Uint32Array ? raw : Uint32Array.from(raw);
    if (sc === 'i32') return raw instanceof Int32Array ? raw : Int32Array.from(raw);
    return raw instanceof Float32Array ? raw : Float32Array.from(raw);
  }
  // Vector array: accept either array of [x,y,...] tuples or flat TypedArray (with vec3 3-float or 4-float stride)
  if (Array.isArray(raw) && (raw.length === 0 || Array.isArray(raw[0]))) return raw;
  const flat = raw;
  const stride = w;
  const n = Math.floor(flat.length / stride);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = new Array(w);
    for (let c = 0; c < w; c++) v[c] = sc === 'u32' ? (flat[i * stride + c] >>> 0) : sc === 'i32' ? (flat[i * stride + c] | 0) : f32r(flat[i * stride + c]);
    out[i] = v;
  }
  return out;
}

function encodeOutputArrayCpu(arr, type, structs) {
  if (type.startsWith('struct:')) return arr;
  const w = widthOfType(type);
  const sc = scalarOfType(type);
  if (w === 1) {
    if (sc === 'u32') return arr instanceof Uint32Array ? arr : Uint32Array.from(arr, (v) => v >>> 0);
    if (sc === 'i32') return arr instanceof Int32Array ? arr : Int32Array.from(arr, (v) => v | 0);
    return arr instanceof Float32Array ? arr : Float32Array.from(arr, (v) => f32r(v));
  }
  return arr;
}

function encodeBufferForGpu(raw, type, structs) {
  if (type.startsWith('struct:')) {
    const layout = structs[type.slice(7)];
    if (ArrayBuffer.isView(raw)) return new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength >> 2);
    return packStructStd430(layout, raw);
  }
  const spec = PRIMITIVE_LAYOUT[type];
  const sc = spec.scalar;
  // vec3 in WGSL storage arrays has 16-byte stride (4 scalars per element)!
  const strideWords = spec.align === 16 && spec.components === 3 ? 4 : spec.components;
  const items = decodeInputArrayCpu(raw, type, structs);
  const n = items.length;
  const ab = new ArrayBuffer(Math.max(16, n * strideWords * 4));
  const f32 = new Float32Array(ab);
  const u32 = new Uint32Array(ab);
  const i32 = new Int32Array(ab);
  for (let i = 0; i < n; i++) {
    const v = items[i];
    const base = i * strideWords;
    if (spec.components === 1) {
      if (sc === 'u32') u32[base] = v >>> 0;
      else if (sc === 'i32') i32[base] = v | 0;
      else f32[base] = v;
    } else {
      for (let c = 0; c < spec.components; c++) {
        if (sc === 'u32') u32[base + c] = v[c] >>> 0;
        else if (sc === 'i32') i32[base + c] = v[c] | 0;
        else f32[base + c] = v[c];
      }
    }
  }
  return new Uint32Array(ab, 0, Math.max(4, n * strideWords));
}

function packCgUniforms(count, slabOffsets, uniforms, uniformValues) {
  const slabVecs = Math.ceil(slabOffsets.length / 4);
  let cursor = 16 + slabVecs * 16;
  const fieldOffsets = [];
  for (const u of uniforms) {
    const prim = PRIMITIVE_LAYOUT[u.type] ?? PRIMITIVE_LAYOUT.f32;
    cursor = alignUp(cursor, prim.align);
    fieldOffsets.push({ u, prim, offset: cursor });
    cursor += prim.size;
  }
  const byteSize = Math.max(16, alignUp(cursor, 16));
  const ab = new ArrayBuffer(byteSize);
  const u32 = new Uint32Array(ab);
  const i32 = new Int32Array(ab);
  const f32 = new Float32Array(ab);
  u32[0] = count >>> 0;
  for (let k = 0; k < slabOffsets.length; k++) u32[4 + k] = slabOffsets[k] >>> 0;
  for (const { u, prim, offset } of fieldOffsets) {
    const w = offset >> 2;
    const raw = uniformValues[u.name] !== undefined ? uniformValues[u.name] : u.defaultValue;
    if (prim.components === 1) {
      if (prim.scalar === 'u32') u32[w] = raw >>> 0;
      else if (prim.scalar === 'i32') i32[w] = raw | 0;
      else f32[w] = Number(raw ?? 0);
    } else {
      const arr = Array.isArray(raw) || ArrayBuffer.isView(raw) ? raw : [raw, raw, raw, raw];
      for (let c = 0; c < prim.components; c++) {
        const v = arr[c] ?? 0;
        if (prim.scalar === 'u32') u32[w + c] = v >>> 0;
        else if (prim.scalar === 'i32') i32[w + c] = v | 0;
        else f32[w + c] = Number(v);
      }
    }
  }
  return ab;
}

// ============================================================================
// ComputeGraphRunner (GPU Execution + Deterministic Pure-JS `runCpu` Fallback)
// ============================================================================

export { createReadbackRing, uploadTexture } from './gpu-textures.mjs';

function isGpuBuffer(val) {
  return Boolean(
    val &&
    typeof val === 'object' &&
    typeof val.size === 'number' &&
    !Array.isArray(val) &&
    !ArrayBuffer.isView(val) &&
    !(val instanceof ArrayBuffer),
  );
}

function bytesEqual(a, b) {
  if (!a || !b || a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function getMaxWorkgroupsPerDim(device) {
  const lim = device?.limits?.maxComputeWorkgroupsPerDimension;
  return Number.isFinite(lim) && lim >= 1 ? Math.floor(lim) : DEFAULT_MAX_WORKGROUPS_PER_DIM;
}

function dispatch1D(cp, totalGroups, maxPerDim, label = 'ComputeGraph') {
  const n = Math.max(1, Math.ceil(totalGroups));
  if (n <= maxPerDim) {
    cp.dispatchWorkgroups(n, 1, 1);
    return;
  }
  const gx = maxPerDim;
  const gy = Math.ceil(n / maxPerDim);
  if (gy > maxPerDim) {
    throw new RangeError(
      `${label}: dispatch of ${n} workgroups (${gx}x${gy}) exceeds maxComputeWorkgroupsPerDimension (${maxPerDim})`,
    );
  }
  cp.dispatchWorkgroups(gx, gy, 1);
}

const reportedValidationKeys = new Set();

function getCachedPipeGroup(cache, device, key, code, entries, entryPoints, onValidationError = null) {
  let cached = cache.get(key);
  if (cached && cached.device === device) return cached;
  const hasScopes = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
  if (hasScopes) device.pushErrorScope('validation');
  const bgl = device.createBindGroupLayout({ entries });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const module = device.createShaderModule({ code });
  const pipes = {};
  for (const ep of entryPoints) {
    pipes[ep] = device.createComputePipeline({ layout, compute: { module, entryPoint: ep } });
  }
  const checks = [];
  if (typeof module?.getCompilationInfo === 'function') {
    checks.push(
      Promise.resolve(module.getCompilationInfo()).then((info) => {
        const errs = (info?.messages ?? []).filter((m) => m?.type === 'error');
        if (errs.length > 0) {
          const msg = errs.map((e) => `${e.lineNum ?? '?'}:${e.linePos ?? '?'} ${e.message}`).join('; ');
          return new Error(`ComputeGraph WGSL compilation error in "${key}": ${msg}`);
        }
        return null;
      }).catch(() => null),
    );
  }
  if (hasScopes) {
    checks.push(
      Promise.resolve(device.popErrorScope()).then((err) => (
        err ? new Error(`ComputeGraph WebGPU validation error in "${key}": ${err.message ?? err}`) : null
      )).catch(() => null),
    );
  }
  const validationPromise = checks.length > 0
    ? Promise.all(checks).then((errs) => {
      const first = errs.find(Boolean) ?? null;
      if (first) {
        cached.validationError = first;
        if (!reportedValidationKeys.has(first.message)) {
          reportedValidationKeys.add(first.message);
          console.error(first.message);
        }
        if (onValidationError) onValidationError(first);
      }
      return first;
    })
    : Promise.resolve(null);
  cached = { device, bgl, pipes, validationError: null, validationPromise };
  cache.set(key, cached);
  return cached;
}

export class ComputeGraphRunner {
  constructor(graphOrCompiled, device = null) {
    this.compiled = graphOrCompiled?.kind === 'CompiledComputeGraph'
      ? graphOrCompiled
      : (graphOrCompiled?.compiled ?? compileComputeGraph(graphOrCompiled));
    this.device = device ?? null;
    this.disposed = false;
    this.gpuPipelines = new Map();
    this.gpuResources = [];
    this.encodeCache = null;
    this.lastValidationError = null;
  }

  /**
   * Execute the compiled compute graph deterministically on CPU with bit/float-exact parity
   * across `map` (fused & unfused), `reduce`, `prefixSum`, `compact`, `radixSort`, and `dispatchIndirect`.
   */
  runCpu(inputs = {}, uniformValues = {}) {
    const { ast, structs, passes, outputs } = this.compiled;
    const buffers = new Map();
    const lengths = new Map();

    // Resolve uniforms
    const uniforms = {};
    for (const u of ast.uniforms) {
      const v = uniformValues[u.name] !== undefined ? uniformValues[u.name] : u.defaultValue;
      uniforms[u.name] = Array.isArray(v) ? v.map(f32r) : (u.type === 'u32' ? (v >>> 0) : u.type === 'i32' ? (v | 0) : f32r(v));
    }

    // Load inputs
    for (const inp of ast.inputs) {
      const raw = inputs[inp.name];
      if (raw === undefined) throw new TypeError(`ComputeGraphRunner.runCpu: missing input "${inp.name}"`);
      const decoded = decodeInputArrayCpu(raw, inp.type, structs);
      buffers.set(inp.name, decoded);
      lengths.set(inp.name, decoded.length);
    }

    for (const pass of passes) {
      if (pass.kind === 'indirectArgs') {
        const cntArr = buffers.get(pass.countId);
        const n = cntArr ? (cntArr[0] >>> 0) : 0;
        const groups = Math.ceil(n / Math.max(1, pass.workgroupSize));
        buffers.set(pass.indirectBufferId, new Uint32Array([groups, 1, 1]));
      } else if (pass.kind === 'map') {
        let count;
        if (pass.indirectDispatch) {
          const cntArr = buffers.get(pass.indirectDispatch.countId);
          count = cntArr ? (cntArr[0] >>> 0) : 0;
        } else {
          const firstExt = pass.directInputs[0]?.id ?? pass.packedInputs[0]?.id;
          count = firstExt ? (lengths.get(firstExt) ?? 0) : 0;
        }
        const extAll = [...pass.directInputs, ...pass.packedInputs];
        const outArr = new Array(count);
        for (let idx = 0; idx < count; idx++) {
          const params = {};
          for (const ext of extAll) params[ext.id] = buffers.get(ext.id)[idx];
          const env = { index: idx, params, uniforms, structs };
          let val = null;
          for (const m of pass.chain) {
            val = evalExprCpu(m.expr, env);
            params[m.id] = val;
          }
          outArr[idx] = val;
        }
        const encoded = encodeOutputArrayCpu(outArr, pass.outputType, structs);
        buffers.set(pass.outputId, encoded);
        lengths.set(pass.outputId, count);
      } else if (pass.kind === 'reduce') {
        const src = buffers.get(pass.sourceId);
        const n = src.length;
        const idVal = () => reduceIdentityCpu(pass.op, pass.outputType);
        const comb = (a, b) => reduceCombineCpu(pass.op, pass.outputType, a, b);
        const numBlocks = Math.max(1, Math.ceil(n / SCAN_WG_SIZE));
        const partials = new Array(numBlocks);
        const wg = new Array(SCAN_WG_SIZE);
        for (let b = 0; b < numBlocks; b++) {
          const base = b * SCAN_WG_SIZE;
          for (let l = 0; l < SCAN_WG_SIZE; l++) wg[l] = (base + l < n) ? src[base + l] : idVal();
          for (let s = SCAN_WG_SIZE >> 1; s > 0; s >>= 1) {
            for (let l = 0; l < s; l++) wg[l] = comb(wg[l], wg[l + s]);
          }
          partials[b] = wg[0];
        }
        for (let l = 0; l < SCAN_WG_SIZE; l++) {
          let laneAcc = idVal();
          for (let i = l; i < numBlocks; i += SCAN_WG_SIZE) laneAcc = comb(laneAcc, partials[i]);
          wg[l] = laneAcc;
        }
        for (let s = SCAN_WG_SIZE >> 1; s > 0; s >>= 1) {
          for (let l = 0; l < s; l++) wg[l] = comb(wg[l], wg[l + s]);
        }
        const encoded = encodeOutputArrayCpu([wg[0]], pass.outputType, structs);
        buffers.set(pass.outputId, encoded);
        lengths.set(pass.outputId, 1);
      } else if (pass.kind === 'prefixSum') {
        const src = buffers.get(pass.sourceId);
        const n = src.length;
        const outArr = new Array(n);
        let acc = reduceIdentityCpu(pass.op, pass.outputType);
        for (let i = 0; i < n; i++) {
          if (pass.exclusive) {
            outArr[i] = Array.isArray(acc) ? [...acc] : acc;
            acc = reduceCombineCpu(pass.op, pass.outputType, acc, src[i]);
          } else {
            acc = reduceCombineCpu(pass.op, pass.outputType, acc, src[i]);
            outArr[i] = Array.isArray(acc) ? [...acc] : acc;
          }
        }
        const encoded = encodeOutputArrayCpu(outArr, pass.outputType, structs);
        buffers.set(pass.outputId, encoded);
        lengths.set(pass.outputId, n);
      } else if (pass.kind === 'compact') {
        const src = buffers.get(pass.sourceId);
        const mask = pass.maskId ? buffers.get(pass.maskId) : null;
        const n = src.length;
        const kept = [];
        for (let i = 0; i < n; i++) {
          let keep;
          if (pass.predicateExpr) {
            const params = { [pass.sourceId]: src[i] };
            keep = Boolean(evalExprCpu(pass.predicateExpr, { index: i, params, uniforms, structs }));
          } else {
            keep = Boolean(mask[i]);
          }
          if (keep) kept.push(src[i]);
        }
        const encoded = encodeOutputArrayCpu(kept, pass.outputType, structs);
        buffers.set(pass.outputId, encoded);
        lengths.set(pass.outputId, kept.length);
        buffers.set(pass.countId, new Uint32Array([kept.length >>> 0]));
        lengths.set(pass.countId, 1);
      } else if (pass.kind === 'radixSort') {
        const keysIn = buffers.get(pass.keysId);
        const valsIn = pass.valuesId ? buffers.get(pass.valuesId) : null;
        const n = keysIn.length;
        const bins = 1 << pass.radixBits;
        const mask = bins - 1;
        let kSrc = Uint32Array.from(keysIn);
        let kDst = new Uint32Array(n);
        let vSrc = valsIn ? (Array.isArray(valsIn) ? [...valsIn] : valsIn.slice()) : null;
        let vDst = valsIn ? (Array.isArray(valsIn) ? new Array(n) : new valsIn.constructor(n)) : null;
        const hist = new Uint32Array(bins);

        for (let shift = 0; shift < pass.bits; shift += pass.radixBits) {
          hist.fill(0);
          for (let i = 0; i < n; i++) hist[(kSrc[i] >>> shift) & mask]++;
          let sum = 0;
          for (let b = 0; b < bins; b++) {
            const c = hist[b];
            hist[b] = sum;
            sum += c;
          }
          for (let i = 0; i < n; i++) {
            const k = kSrc[i];
            const dst = hist[(k >>> shift) & mask]++;
            kDst[dst] = k;
            if (vSrc) vDst[dst] = vSrc[i];
          }
          const tk = kSrc; kSrc = kDst; kDst = tk;
          if (vSrc) { const tv = vSrc; vSrc = vDst; vDst = tv; }
        }
        buffers.set(pass.outputId, kSrc);
        lengths.set(pass.outputId, n);
        if (pass.valuesOutId && vSrc) {
          buffers.set(pass.valuesOutId, vSrc);
          lengths.set(pass.valuesOutId, n);
        }
      }
    }

    const result = {};
    for (const [outName, nodeId] of Object.entries(outputs)) {
      result[outName] = buffers.get(nodeId);
    }
    return result;
  }

  /**
   * Encode & dispatch the compiled compute graph onto WebGPU `device` (supports fake-gpu.mjs & real WebGPU).
   * Returns `{ buffers, outputs, dispatches, indirectDispatches, destroy() }`.
   */
  runGpu(deviceOrNull, inputs = {}, uniformValues = {}) {
    const device = deviceOrNull ?? this.device;
    if (!device) throw new Error('ComputeGraphRunner.runGpu requires a WebGPU GPUDevice');
    const { ast, structs, passes, outputs } = this.compiled;
    const B = GPUBufferUsage;
    const C = GPUShaderStage.COMPUTE;
    const S = B.STORAGE | B.COPY_DST | B.COPY_SRC;
    const created = [];
    const track = (buf) => { created.push(buf); return buf; };
    const mkBuf = (size, usage, data = null) => {
      const b = track(device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage }));
      if (data) device.queue.writeBuffer(b, 0, data);
      return b;
    };

    const gpuBufs = new Map();
    const elemCounts = new Map();
    const wordStrides = new Map();

    for (const inp of ast.inputs) {
      const raw = inputs[inp.name];
      if (raw === undefined) throw new TypeError(`ComputeGraphRunner.runGpu: missing input "${inp.name}"`);
      const encoded = encodeBufferForGpu(raw, inp.type, structs);
      const spec = normalizeTypeSpec(inp.type, structs);
      const wStride = spec.isStruct ? spec.wordStride : (spec.align === 16 && spec.components === 3 ? 4 : spec.components);
      const count = decodeInputArrayCpu(raw, inp.type, structs).length;
      gpuBufs.set(inp.name, mkBuf(encoded.byteLength, S, encoded));
      elemCounts.set(inp.name, count);
      wordStrides.set(inp.name, wStride);
    }

    const enc = device.createCommandEncoder();
    let dispatches = 0;
    let indirectDispatches = 0;
    const maxWgPerDim = getMaxWorkgroupsPerDim(device);
    const validationChecks = [];
    const onValErr = (err) => { this.lastValidationError = err; };

    const getPipeGroup = (key, code, entries, entryPoints) => {
      const grp = getCachedPipeGroup(this.gpuPipelines, device, key, code, entries, entryPoints, onValErr);
      if (grp.validationPromise) validationChecks.push(grp.validationPromise);
      return grp;
    };
    const getPipe = (key, code, entryPoint, entries) => {
      const grp = getPipeGroup(`${key}:${entryPoint}`, code, entries, [entryPoint]);
      return { bgl: grp.bgl, pipe: grp.pipes[entryPoint] };
    };

    const strideWordsOf = (type) => {
      const spec = normalizeTypeSpec(type, structs);
      return spec.isStruct ? spec.wordStride : (spec.align === 16 && spec.components === 3 ? 4 : spec.components);
    };

    for (const pass of passes) {
      if (pass.kind === 'indirectArgs') {
        const indBuf = mkBuf(16, B.INDIRECT | B.STORAGE | B.COPY_DST | B.COPY_SRC);
        gpuBufs.set(pass.indirectBufferId, indBuf);
        const uBuf = mkBuf(16, B.UNIFORM | B.COPY_DST, new Uint32Array([pass.workgroupSize >>> 0, maxWgPerDim >>> 0, 0, 0]));
        const { bgl, pipe } = getPipe(pass.id, pass.wgsl, pass.entryPoint, [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
        ]);
        const bg = device.createBindGroup({
          layout: bgl,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: gpuBufs.get(pass.countId) } },
            { binding: 2, resource: { buffer: indBuf } },
          ],
        });
        const cp = enc.beginComputePass();
        cp.setPipeline(pipe);
        cp.setBindGroup(0, bg);
        cp.dispatchWorkgroups(1, 1, 1);
        cp.end();
        dispatches++;
      } else if (pass.kind === 'map') {
        const firstId = pass.directInputs[0]?.id ?? pass.packedInputs[0]?.id;
        const count = firstId ? (elemCounts.get(firstId) ?? 1) : 1;
        const outWStride = strideWordsOf(pass.outputType);
        const outBuf = mkBuf(Math.max(1, count) * outWStride * 4, S);
        gpuBufs.set(pass.outputId, outBuf);
        elemCounts.set(pass.outputId, count);
        wordStrides.set(pass.outputId, outWStride);

        // Pack excess read-only inputs into one slab buffer when packedInputs.length > 0
        const slabOffsets = [];
        let slabBuf = null;
        if (pass.packedInputs.length > 0) {
          let totalWords = 0;
          for (const pi of pass.packedInputs) {
            slabOffsets.push(totalWords);
            const sb = gpuBufs.get(pi.id);
            totalWords += Math.ceil(sb.size / 4);
          }
          slabBuf = mkBuf(Math.max(16, totalWords * 4), S);
          for (let k = 0; k < pass.packedInputs.length; k++) {
            const sb = gpuBufs.get(pass.packedInputs[k].id);
            enc.copyBufferToBuffer(sb, 0, slabBuf, slabOffsets[k] * 4, sb.size);
          }
        }

        const uAb = packCgUniforms(count, slabOffsets, ast.uniforms, uniformValues);
        const uBuf = mkBuf(uAb.byteLength, B.UNIFORM | B.COPY_DST, uAb);

        const layoutEntries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          ...pass.storageBindings.map((sb) => ({
            binding: sb.binding,
            visibility: C,
            buffer: { type: sb.access === 'read' ? 'read-only-storage' : 'storage' },
          })),
        ];
        const { bgl, pipe } = getPipe(pass.id, pass.wgsl, pass.entryPoint, layoutEntries);
        const bgEntries = [
          { binding: 0, resource: { buffer: uBuf } },
          ...pass.storageBindings.map((sb) => ({
            binding: sb.binding,
            resource: { buffer: sb.isSlab ? slabBuf : gpuBufs.get(sb.id) },
          })),
        ];
        const bg = device.createBindGroup({ layout: bgl, entries: bgEntries });
        const cp = enc.beginComputePass();
        cp.setPipeline(pipe);
        cp.setBindGroup(0, bg);
        if (pass.indirectDispatch) {
          cp.dispatchWorkgroupsIndirect(gpuBufs.get(pass.indirectDispatch.indirectBufferId), 0);
          indirectDispatches++;
        } else {
          dispatch1D(cp, Math.max(1, Math.ceil(count / pass.workgroupSize)), maxWgPerDim, `map(${pass.id})`);
        }
        cp.end();
        dispatches++;
      } else if (pass.kind === 'reduce') {
        const count = elemCounts.get(pass.sourceId) ?? 1;
        const wStride = strideWordsOf(pass.outputType);
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const partialsBuf = mkBuf(numBlocks * wStride * 4, S);
        const outBuf = mkBuf(wStride * 4, S);
        gpuBufs.set(pass.outputId, outBuf);
        elemCounts.set(pass.outputId, 1);

        const u1 = mkBuf(16, B.UNIFORM | B.COPY_DST, new Uint32Array([count >>> 0, numBlocks >>> 0, 0, 0]));
        const u2 = mkBuf(16, B.UNIFORM | B.COPY_DST, new Uint32Array([numBlocks >>> 0, 1, 0, 0]));
        const entries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 3, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ];
        const p1 = getPipe(pass.id, pass.wgsl, 'cs_reduce_blocks', entries);
        const p2 = getPipe(pass.id, pass.wgsl, 'cs_reduce_final', entries);
        const dynEntry = pass.dynamicCountId ? [{ binding: 3, resource: { buffer: gpuBufs.get(pass.dynamicCountId) } }] : [];
        const bg1 = device.createBindGroup({
          layout: p1.bgl,
          entries: [
            { binding: 0, resource: { buffer: u1 } },
            { binding: 1, resource: { buffer: gpuBufs.get(pass.sourceId) } },
            { binding: 2, resource: { buffer: partialsBuf } },
            ...dynEntry,
          ],
        });
        const bg2 = device.createBindGroup({
          layout: p2.bgl,
          entries: [
            { binding: 0, resource: { buffer: u2 } },
            { binding: 1, resource: { buffer: partialsBuf } },
            { binding: 2, resource: { buffer: outBuf } },
            ...dynEntry,
          ],
        });
        const cp = enc.beginComputePass();
        cp.setPipeline(p1.pipe); cp.setBindGroup(0, bg1); dispatch1D(cp, numBlocks, maxWgPerDim, `reduce(${pass.id})`);
        cp.setPipeline(p2.pipe); cp.setBindGroup(0, bg2); cp.dispatchWorkgroups(1, 1, 1);
        cp.end();
        dispatches += 2;
      } else if (pass.kind === 'prefixSum') {
        const count = elemCounts.get(pass.sourceId) ?? 1;
        const wStride = strideWordsOf(pass.outputType);
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const outBuf = mkBuf(Math.max(1, count) * wStride * 4, S);
        const blockSumsBuf = mkBuf(numBlocks * wStride * 4, S);
        gpuBufs.set(pass.outputId, outBuf);
        elemCounts.set(pass.outputId, count);

        const uBuf = mkBuf(16, B.UNIFORM | B.COPY_DST, new Uint32Array([count >>> 0, numBlocks >>> 0, 0, 0]));
        const entries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 4, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ];
        const scanGrp = getPipeGroup(pass.id, pass.wgsl, entries, ['cs_scan_blocks', 'cs_scan_spine', 'cs_scan_add_spine']);
        const bg = device.createBindGroup({
          layout: scanGrp.bgl,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: gpuBufs.get(pass.sourceId) } },
            { binding: 2, resource: { buffer: outBuf } },
            { binding: 3, resource: { buffer: blockSumsBuf } },
            ...(pass.dynamicCountId ? [{ binding: 4, resource: { buffer: gpuBufs.get(pass.dynamicCountId) } }] : []),
          ],
        });
        const cp = enc.beginComputePass();
        cp.setBindGroup(0, bg);
        cp.setPipeline(scanGrp.pipes.cs_scan_blocks); dispatch1D(cp, numBlocks, maxWgPerDim, `prefixSum(${pass.id})`);
        cp.setPipeline(scanGrp.pipes.cs_scan_spine); cp.dispatchWorkgroups(1, 1, 1);
        if (numBlocks > 1) {
          cp.setPipeline(scanGrp.pipes.cs_scan_add_spine); dispatch1D(cp, numBlocks, maxWgPerDim, `prefixSum(${pass.id})`);
          dispatches++;
        }
        cp.end();
        dispatches += 2;
      } else if (pass.kind === 'compact') {
        const count = elemCounts.get(pass.sourceId) ?? 1;
        const wStride = strideWordsOf(pass.outputType);
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const flagsBuf = mkBuf(Math.max(1, count) * 4, S);
        const offsetsBuf = mkBuf(Math.max(1, count) * 4, S);
        const blockSumsBuf = mkBuf(numBlocks * 4, S);
        const outBuf = mkBuf(Math.max(1, count) * wStride * 4, S);
        const countBuf = mkBuf(16, S);
        const dummyMask = pass.maskId ? gpuBufs.get(pass.maskId) : mkBuf(16, S);
        gpuBufs.set(pass.outputId, outBuf);
        gpuBufs.set(pass.countId, countBuf);
        elemCounts.set(pass.outputId, count);
        elemCounts.set(pass.countId, 1);

        enc.clearBuffer?.(countBuf, 0, 16);

        const uFlagAb = packCgUniforms(count, [], ast.uniforms, uniformValues);
        const uFlag = mkBuf(uFlagAb.byteLength, B.UNIFORM | B.COPY_DST, uFlagAb);
        const uScan = mkBuf(16, B.UNIFORM | B.COPY_DST, new Uint32Array([count >>> 0, numBlocks >>> 0, 0, 0]));
        const uCmp = mkBuf(16, B.UNIFORM | B.COPY_DST, new Uint32Array([count >>> 0, 0, 0, 0]));

        const pFlags = getPipe(`${pass.id}_f`, pass.predWgsl, 'cs_compact_flags', [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 4, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ]);
        const bgFlags = device.createBindGroup({
          layout: pFlags.bgl,
          entries: [
            { binding: 0, resource: { buffer: uFlag } },
            { binding: 1, resource: { buffer: gpuBufs.get(pass.sourceId) } },
            { binding: 2, resource: { buffer: dummyMask } },
            { binding: 3, resource: { buffer: flagsBuf } },
            ...(pass.dynamicCountId ? [{ binding: 4, resource: { buffer: gpuBufs.get(pass.dynamicCountId) } }] : []),
          ],
        });

        const scanEntries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
        ];
        const scanGrp = getPipeGroup(`${pass.id}_s`, pass.scanWgsl, scanEntries, ['cs_scan_blocks', 'cs_scan_spine', 'cs_scan_add_spine']);
        const bgScan = device.createBindGroup({
          layout: scanGrp.bgl,
          entries: [
            { binding: 0, resource: { buffer: uScan } },
            { binding: 1, resource: { buffer: flagsBuf } },
            { binding: 2, resource: { buffer: offsetsBuf } },
            { binding: 3, resource: { buffer: blockSumsBuf } },
          ],
        });

        const pScat = getPipe(`${pass.id}_c`, pass.wgsl, 'cs_compact_scatter', [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: C, buffer: { type: 'storage' } },
          { binding: 5, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 6, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ]);
        const bgScat = device.createBindGroup({
          layout: pScat.bgl,
          entries: [
            { binding: 0, resource: { buffer: uCmp } },
            { binding: 1, resource: { buffer: gpuBufs.get(pass.sourceId) } },
            { binding: 2, resource: { buffer: flagsBuf } },
            { binding: 3, resource: { buffer: offsetsBuf } },
            { binding: 4, resource: { buffer: outBuf } },
            { binding: 5, resource: { buffer: countBuf } },
            ...(pass.dynamicCountId ? [{ binding: 6, resource: { buffer: gpuBufs.get(pass.dynamicCountId) } }] : []),
          ],
        });

        const cp = enc.beginComputePass();
        cp.setPipeline(pFlags.pipe); cp.setBindGroup(0, bgFlags); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`);
        cp.setBindGroup(0, bgScan);
        cp.setPipeline(scanGrp.pipes.cs_scan_blocks); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`);
        cp.setPipeline(scanGrp.pipes.cs_scan_spine); cp.dispatchWorkgroups(1, 1, 1);
        if (numBlocks > 1) { cp.setPipeline(scanGrp.pipes.cs_scan_add_spine); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`); dispatches++; }
        cp.setPipeline(pScat.pipe); cp.setBindGroup(0, bgScat); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`);
        cp.end();
        dispatches += 4;
      } else if (pass.kind === 'radixSort') {
        const count = elemCounts.get(pass.keysId) ?? 1;
        const bins = 1 << pass.radixBits;
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const totalHist = numBlocks * bins;
        const histBlocks = Math.max(1, Math.ceil(totalHist / SCAN_WG_SIZE));
        const valWStride = pass.valuesType ? strideWordsOf(pass.valuesType) : 1;

        const keysA = mkBuf(Math.max(1, count) * 4, S);
        const keysB = mkBuf(Math.max(1, count) * 4, S);
        const valsA = mkBuf(Math.max(1, count) * valWStride * 4, S);
        const valsB = mkBuf(Math.max(1, count) * valWStride * 4, S);
        const histBuf = mkBuf(Math.max(64, totalHist * 4), S);
        const spineBuf = mkBuf(Math.max(16, histBlocks * 4), S);

        enc.copyBufferToBuffer(gpuBufs.get(pass.keysId), 0, keysA, 0, Math.min(gpuBufs.get(pass.keysId).size, keysA.size));
        if (pass.valuesId) {
          const vb = gpuBufs.get(pass.valuesId);
          enc.copyBufferToBuffer(vb, 0, valsA, 0, Math.min(vb.size, valsA.size));
        }

        const entries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
          { binding: 4, visibility: C, buffer: { type: 'storage' } },
          { binding: 5, visibility: C, buffer: { type: 'storage' } },
          { binding: 6, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 7, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ];
        const radixGrp = getPipeGroup(pass.id, pass.wgsl, entries, [
          'cs_radix_histogram', 'cs_radix_scan_blocks', 'cs_radix_scan_spine', 'cs_radix_add_spine', 'cs_radix_scatter',
        ]);

        for (let p = 0; p < pass.sortPasses; p++) {
          const even = (p & 1) === 0;
          const uBuf = mkBuf(16, B.UNIFORM | B.COPY_DST, new Uint32Array([count >>> 0, (p * pass.radixBits) >>> 0, numBlocks >>> 0, totalHist >>> 0]));
          const bg = device.createBindGroup({
            layout: radixGrp.bgl,
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: even ? keysA : keysB } },
              { binding: 2, resource: { buffer: even ? valsA : valsB } },
              { binding: 3, resource: { buffer: even ? keysB : keysA } },
              { binding: 4, resource: { buffer: even ? valsB : valsA } },
              { binding: 5, resource: { buffer: histBuf } },
              { binding: 6, resource: { buffer: spineBuf } },
              ...(pass.dynamicCountId ? [{ binding: 7, resource: { buffer: gpuBufs.get(pass.dynamicCountId) } }] : []),
            ],
          });
          const cp = enc.beginComputePass();
          cp.setBindGroup(0, bg);
          cp.setPipeline(radixGrp.pipes.cs_radix_histogram); dispatch1D(cp, numBlocks, maxWgPerDim, `radixSort(${pass.id})`);
          cp.setPipeline(radixGrp.pipes.cs_radix_scan_blocks); dispatch1D(cp, histBlocks, maxWgPerDim, `radixSort(${pass.id})`);
          cp.setPipeline(radixGrp.pipes.cs_radix_scan_spine); cp.dispatchWorkgroups(1, 1, 1);
          if (histBlocks > 1) { cp.setPipeline(radixGrp.pipes.cs_radix_add_spine); dispatch1D(cp, histBlocks, maxWgPerDim, `radixSort(${pass.id})`); dispatches++; }
          cp.setPipeline(radixGrp.pipes.cs_radix_scatter); dispatch1D(cp, numBlocks, maxWgPerDim, `radixSort(${pass.id})`);
          cp.end();
          dispatches += 4;
        }

        const finalKeys = (pass.sortPasses & 1) === 0 ? keysA : keysB;
        const finalVals = (pass.sortPasses & 1) === 0 ? valsA : valsB;
        gpuBufs.set(pass.outputId, finalKeys);
        elemCounts.set(pass.outputId, count);
        if (pass.valuesOutId) {
          gpuBufs.set(pass.valuesOutId, finalVals);
          elemCounts.set(pass.valuesOutId, count);
        }
      }
    }

    device.queue.submit([enc.finish()]);
    const outMap = {};
    for (const [k, id] of Object.entries(outputs)) outMap[k] = gpuBufs.get(id);

    const runHandle = {
      outputs: outMap,
      buffers: gpuBufs,
      dispatches,
      indirectDispatches,
      validation: Promise.all(validationChecks).then((errs) => errs.find(Boolean) ?? null),
      destroy() {
        for (const b of created) {
          try { b?.destroy(); } catch { /* already freed */ }
        }
        created.length = 0;
      },
    };
    this.gpuResources.push(runHandle);
    return runHandle;
  }

  /**
   * Record all compute passes directly onto an external `GPUCommandEncoder` with persistent cached
   * pipelines, scratch/uniform buffers, and bind groups — with ZERO `queue.submit()` calls.
   *
   * Ideal for running inside `viewer.addComputePass({ stage, execute(encoder, ctx) })`.
   */
  encode(commandEncoder, bindings = {}) {
    if (this.disposed) {
      throw new Error('ComputeGraphRunner.encode: runner has been destroyed');
    }
    if (!commandEncoder || typeof commandEncoder.beginComputePass !== 'function') {
      throw new TypeError('ComputeGraphRunner.encode requires a valid GPUCommandEncoder');
    }
    const opts = bindings ?? {};
    const device = opts.device ?? this.device;
    if (!device) {
      throw new Error('ComputeGraphRunner.encode requires a WebGPU GPUDevice (pass in constructor or bindings.device)');
    }

    const { ast, structs, passes, outputs } = this.compiled;
    const B = globalThis.GPUBufferUsage ?? {
      COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, INDIRECT: 256,
    };
    const C = globalThis.GPUShaderStage?.COMPUTE ?? 4;
    const S = B.STORAGE | B.COPY_DST | B.COPY_SRC;

    if (this.encodeCache && this.encodeCache.device !== device) {
      for (const b of this.encodeCache.ownedBuffers) {
        try { b?.destroy(); } catch { /* previous device buffer already freed */ }
      }
      this.encodeCache = null;
      this.gpuPipelines.clear();
    }
    if (!this.encodeCache) {
      this.encodeCache = {
        device,
        inputs: new Map(),
        outputs: new Map(),
        buffers: new Map(),
        uniforms: new Map(),
        bindGroups: new Map(),
        ownedBuffers: [],
      };
    }
    const cache = this.encodeCache;

    const allocOwned = (minSize, usage) => {
      const aligned = Math.max(16, Math.ceil(minSize / 4) * 4);
      const b = device.createBuffer({ size: aligned, usage });
      cache.ownedBuffers.push(b);
      return b;
    };

    const getScratch = (slotKey, minSize, usage) => {
      const aligned = Math.max(16, Math.ceil(minSize / 4) * 4);
      const prev = cache.buffers.get(slotKey);
      if (prev && prev.usage === usage && prev.size >= aligned) return prev;
      const b = allocOwned(aligned, usage);
      cache.buffers.set(slotKey, b);
      return b;
    };

    const writeUniform = (slotKey, raw) => {
      const src = raw instanceof Uint8Array
        ? raw
        : ArrayBuffer.isView(raw)
          ? new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
          : new Uint8Array(raw);
      const aligned = Math.max(16, Math.ceil(src.byteLength / 4) * 4);
      const prev = cache.uniforms.get(slotKey);
      if (!prev || prev.buffer.size < aligned) {
        const buffer = allocOwned(aligned, B.UNIFORM | B.COPY_DST);
        device.queue.writeBuffer(buffer, 0, src);
        cache.uniforms.set(slotKey, { buffer, shadow: new Uint8Array(src) });
        return buffer;
      }
      if (!bytesEqual(prev.shadow, src)) {
        device.queue.writeBuffer(prev.buffer, 0, src);
        if (prev.shadow.byteLength === src.byteLength) prev.shadow.set(src);
        else prev.shadow = new Uint8Array(src);
      }
      return prev.buffer;
    };

    let bindGroupCreations = 0;
    let bindGroupHits = 0;
    const getBindGroup = (bgKey, layout, entries) => {
      const prev = cache.bindGroups.get(bgKey);
      if (prev && prev.layout === layout && prev.entries.length === entries.length) {
        let same = true;
        for (let i = 0; i < entries.length; i++) {
          if (prev.entries[i].binding !== entries[i].binding || prev.entries[i].buffer !== entries[i].buffer) {
            same = false;
            break;
          }
        }
        if (same) {
          bindGroupHits++;
          return prev.bg;
        }
      }
      const bg = device.createBindGroup({
        layout,
        entries: entries.map((e) => ({ binding: e.binding, resource: { buffer: e.buffer } })),
      });
      cache.bindGroups.set(bgKey, {
        bg,
        layout,
        entries: entries.map((e) => ({ binding: e.binding, buffer: e.buffer })),
      });
      bindGroupCreations++;
      return bg;
    };

    const maxWgPerDim = getMaxWorkgroupsPerDim(device);
    const validationChecks = [];
    const onValErr = (err) => { this.lastValidationError = err; };
    const getPipeGroup = (key, code, entries, entryPoints) => {
      const grp = getCachedPipeGroup(this.gpuPipelines, device, key, code, entries, entryPoints, onValErr);
      if (grp.validationPromise) validationChecks.push(grp.validationPromise);
      return grp;
    };
    const getPipe = (key, code, entryPoint, entries) => {
      const grp = getPipeGroup(`${key}:${entryPoint}`, code, entries, [entryPoint]);
      return { bgl: grp.bgl, pipe: grp.pipes[entryPoint] };
    };

    const strideWordsOf = (type) => {
      const spec = normalizeTypeSpec(type, structs);
      return spec.isStruct ? spec.wordStride : (spec.align === 16 && spec.components === 3 ? 4 : spec.components);
    };

    // Persist optional external output GPUBuffers by both graph output alias and internal node ID
    if (opts.outputs && typeof opts.outputs === 'object') {
      for (const [k, buf] of Object.entries(opts.outputs)) {
        const nodeId = outputs[k] ?? k;
        if (buf === null) {
          cache.outputs.delete(nodeId);
        } else if (isGpuBuffer(buf)) {
          cache.outputs.set(nodeId, buf);
        }
      }
    }
    const resolveOutputBuf = (nodeId, slotKey, minSize, usage) => {
      const ext = cache.outputs.get(nodeId);
      if (ext) {
        if (ext.size < minSize) {
          throw new RangeError(`ComputeGraphRunner.encode: external output buffer for "${nodeId}" (${ext.size} B) is smaller than required ${minSize} B`);
        }
        return ext;
      }
      return getScratch(slotKey, minSize, usage);
    };

    const gpuBufs = new Map();
    const elemCounts = new Map();
    const uniformValues = opts.uniforms ?? {};
    const inputMap = opts.inputs ?? {};
    const countsMap = opts.counts ?? {};

    for (const inp of ast.inputs) {
      const wStride = strideWordsOf(inp.type);
      const raw = inputMap[inp.name];
      if (isGpuBuffer(raw)) {
        const capCount = Math.floor(raw.size / (wStride * 4));
        const count = countsMap[inp.name] ?? opts.count ?? (inp.length != null ? Math.min(inp.length, capCount) : capCount);
        cache.inputs.set(inp.name, { buffer: raw, count, external: true });
        gpuBufs.set(inp.name, raw);
        elemCounts.set(inp.name, count);
      } else if (raw !== undefined) {
        const encoded = encodeBufferForGpu(raw, inp.type, structs);
        const count = decodeInputArrayCpu(raw, inp.type, structs).length;
        const prev = cache.inputs.get(inp.name);
        let buf;
        if (prev && !prev.external && prev.buffer.size >= encoded.byteLength) {
          buf = prev.buffer;
        } else {
          buf = allocOwned(encoded.byteLength, S);
        }
        device.queue.writeBuffer(buf, 0, encoded);
        cache.inputs.set(inp.name, { buffer: buf, count, external: false });
        gpuBufs.set(inp.name, buf);
        elemCounts.set(inp.name, count);
      } else {
        const prev = cache.inputs.get(inp.name);
        if (!prev) throw new TypeError(`ComputeGraphRunner.encode: missing input "${inp.name}"`);
        const count = countsMap[inp.name] ?? opts.count ?? prev.count;
        gpuBufs.set(inp.name, prev.buffer);
        elemCounts.set(inp.name, count);
      }
    }

    let dispatches = 0;
    let indirectDispatches = 0;

    for (const pass of passes) {
      if (pass.kind === 'indirectArgs') {
        const indBuf = getScratch(`ind:${pass.indirectBufferId}`, 16, B.INDIRECT | B.STORAGE | B.COPY_DST | B.COPY_SRC);
        gpuBufs.set(pass.indirectBufferId, indBuf);
        const uBuf = writeUniform(`u:${pass.id}`, new Uint32Array([pass.workgroupSize >>> 0, maxWgPerDim >>> 0, 0, 0]));
        const { bgl, pipe } = getPipe(pass.id, pass.wgsl, pass.entryPoint, [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
        ]);
        const bg = getBindGroup(`bg:${pass.id}`, bgl, [
          { binding: 0, buffer: uBuf },
          { binding: 1, buffer: gpuBufs.get(pass.countId) },
          { binding: 2, buffer: indBuf },
        ]);
        const cp = commandEncoder.beginComputePass();
        cp.setPipeline(pipe);
        cp.setBindGroup(0, bg);
        cp.dispatchWorkgroups(1, 1, 1);
        cp.end();
        dispatches++;
      } else if (pass.kind === 'map') {
        const firstId = pass.directInputs[0]?.id ?? pass.packedInputs[0]?.id;
        const count = firstId ? (elemCounts.get(firstId) ?? 1) : 1;
        const outWStride = strideWordsOf(pass.outputType);
        const outBytes = Math.max(1, count) * outWStride * 4;
        const outBuf = resolveOutputBuf(pass.outputId, `out:${pass.outputId}`, outBytes, S);
        gpuBufs.set(pass.outputId, outBuf);
        elemCounts.set(pass.outputId, count);

        const slabOffsets = [];
        let slabBuf = null;
        if (pass.packedInputs.length > 0) {
          let totalWords = 0;
          for (const pi of pass.packedInputs) {
            slabOffsets.push(totalWords);
            const sb = gpuBufs.get(pi.id);
            totalWords += Math.ceil(sb.size / 4);
          }
          slabBuf = getScratch(`slab:${pass.id}`, Math.max(16, totalWords * 4), S);
          for (let k = 0; k < pass.packedInputs.length; k++) {
            const sb = gpuBufs.get(pass.packedInputs[k].id);
            commandEncoder.copyBufferToBuffer(sb, 0, slabBuf, slabOffsets[k] * 4, sb.size);
          }
        }

        const uAb = packCgUniforms(count, slabOffsets, ast.uniforms, uniformValues);
        const uBuf = writeUniform(`u:${pass.id}`, uAb);

        const layoutEntries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          ...pass.storageBindings.map((sb) => ({
            binding: sb.binding,
            visibility: C,
            buffer: { type: sb.access === 'read' ? 'read-only-storage' : 'storage' },
          })),
        ];
        const { bgl, pipe } = getPipe(pass.id, pass.wgsl, pass.entryPoint, layoutEntries);
        const bgEntries = [
          { binding: 0, buffer: uBuf },
          ...pass.storageBindings.map((sb) => ({
            binding: sb.binding,
            buffer: sb.isSlab ? slabBuf : gpuBufs.get(sb.id),
          })),
        ];
        const bg = getBindGroup(`bg:${pass.id}`, bgl, bgEntries);
        const cp = commandEncoder.beginComputePass();
        cp.setPipeline(pipe);
        cp.setBindGroup(0, bg);
        if (pass.indirectDispatch) {
          cp.dispatchWorkgroupsIndirect(gpuBufs.get(pass.indirectDispatch.indirectBufferId), 0);
          indirectDispatches++;
        } else {
          dispatch1D(cp, Math.max(1, Math.ceil(count / pass.workgroupSize)), maxWgPerDim, `map(${pass.id})`);
        }
        cp.end();
        dispatches++;
      } else if (pass.kind === 'reduce') {
        const count = elemCounts.get(pass.sourceId) ?? 1;
        const wStride = strideWordsOf(pass.outputType);
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const partialsBuf = getScratch(`red_p:${pass.id}`, numBlocks * wStride * 4, S);
        const outBuf = resolveOutputBuf(pass.outputId, `out:${pass.outputId}`, wStride * 4, S);
        gpuBufs.set(pass.outputId, outBuf);
        elemCounts.set(pass.outputId, 1);

        const u1 = writeUniform(`u:${pass.id}:1`, new Uint32Array([count >>> 0, numBlocks >>> 0, 0, 0]));
        const u2 = writeUniform(`u:${pass.id}:2`, new Uint32Array([numBlocks >>> 0, 1, 0, 0]));
        const entries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 3, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ];
        const p1 = getPipe(pass.id, pass.wgsl, 'cs_reduce_blocks', entries);
        const p2 = getPipe(pass.id, pass.wgsl, 'cs_reduce_final', entries);
        const dynEntry = pass.dynamicCountId ? [{ binding: 3, buffer: gpuBufs.get(pass.dynamicCountId) }] : [];
        const bg1 = getBindGroup(`bg:${pass.id}:1`, p1.bgl, [
          { binding: 0, buffer: u1 },
          { binding: 1, buffer: gpuBufs.get(pass.sourceId) },
          { binding: 2, buffer: partialsBuf },
          ...dynEntry,
        ]);
        const bg2 = getBindGroup(`bg:${pass.id}:2`, p2.bgl, [
          { binding: 0, buffer: u2 },
          { binding: 1, buffer: partialsBuf },
          { binding: 2, buffer: outBuf },
          ...dynEntry,
        ]);
        const cp = commandEncoder.beginComputePass();
        cp.setPipeline(p1.pipe); cp.setBindGroup(0, bg1); dispatch1D(cp, numBlocks, maxWgPerDim, `reduce(${pass.id})`);
        cp.setPipeline(p2.pipe); cp.setBindGroup(0, bg2); cp.dispatchWorkgroups(1, 1, 1);
        cp.end();
        dispatches += 2;
      } else if (pass.kind === 'prefixSum') {
        const count = elemCounts.get(pass.sourceId) ?? 1;
        const wStride = strideWordsOf(pass.outputType);
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const outBuf = resolveOutputBuf(pass.outputId, `out:${pass.outputId}`, Math.max(1, count) * wStride * 4, S);
        const blockSumsBuf = getScratch(`scan_b:${pass.id}`, numBlocks * wStride * 4, S);
        gpuBufs.set(pass.outputId, outBuf);
        elemCounts.set(pass.outputId, count);

        const uBuf = writeUniform(`u:${pass.id}`, new Uint32Array([count >>> 0, numBlocks >>> 0, 0, 0]));
        const entries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 4, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ];
        const scanGrp = getPipeGroup(pass.id, pass.wgsl, entries, ['cs_scan_blocks', 'cs_scan_spine', 'cs_scan_add_spine']);
        const bg = getBindGroup(`bg:${pass.id}`, scanGrp.bgl, [
          { binding: 0, buffer: uBuf },
          { binding: 1, buffer: gpuBufs.get(pass.sourceId) },
          { binding: 2, buffer: outBuf },
          { binding: 3, buffer: blockSumsBuf },
          ...(pass.dynamicCountId ? [{ binding: 4, buffer: gpuBufs.get(pass.dynamicCountId) }] : []),
        ]);
        const cp = commandEncoder.beginComputePass();
        cp.setBindGroup(0, bg);
        cp.setPipeline(scanGrp.pipes.cs_scan_blocks); dispatch1D(cp, numBlocks, maxWgPerDim, `prefixSum(${pass.id})`);
        cp.setPipeline(scanGrp.pipes.cs_scan_spine); cp.dispatchWorkgroups(1, 1, 1);
        if (numBlocks > 1) {
          cp.setPipeline(scanGrp.pipes.cs_scan_add_spine); dispatch1D(cp, numBlocks, maxWgPerDim, `prefixSum(${pass.id})`);
          dispatches++;
        }
        cp.end();
        dispatches += 2;
      } else if (pass.kind === 'compact') {
        const count = elemCounts.get(pass.sourceId) ?? 1;
        const wStride = strideWordsOf(pass.outputType);
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const flagsBuf = getScratch(`cmp_f:${pass.id}`, Math.max(1, count) * 4, S);
        const offsetsBuf = getScratch(`cmp_o:${pass.id}`, Math.max(1, count) * 4, S);
        const blockSumsBuf = getScratch(`cmp_b:${pass.id}`, numBlocks * 4, S);
        const outBuf = resolveOutputBuf(pass.outputId, `out:${pass.outputId}`, Math.max(1, count) * wStride * 4, S);
        const countBuf = resolveOutputBuf(pass.countId, `out:${pass.countId}`, 16, S);
        const dummyMask = pass.maskId ? gpuBufs.get(pass.maskId) : getScratch(`cmp_m:${pass.id}`, 16, S);
        gpuBufs.set(pass.outputId, outBuf);
        gpuBufs.set(pass.countId, countBuf);
        elemCounts.set(pass.outputId, count);
        elemCounts.set(pass.countId, 1);

        commandEncoder.clearBuffer?.(countBuf, 0, 16);

        const uFlag = writeUniform(`u:${pass.id}:f`, packCgUniforms(count, [], ast.uniforms, uniformValues));
        const uScan = writeUniform(`u:${pass.id}:s`, new Uint32Array([count >>> 0, numBlocks >>> 0, 0, 0]));
        const uCmp = writeUniform(`u:${pass.id}:c`, new Uint32Array([count >>> 0, 0, 0, 0]));

        const pFlags = getPipe(`${pass.id}_f`, pass.predWgsl, 'cs_compact_flags', [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 4, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ]);
        const bgFlags = getBindGroup(`bg:${pass.id}:f`, pFlags.bgl, [
          { binding: 0, buffer: uFlag },
          { binding: 1, buffer: gpuBufs.get(pass.sourceId) },
          { binding: 2, buffer: dummyMask },
          { binding: 3, buffer: flagsBuf },
          ...(pass.dynamicCountId ? [{ binding: 4, buffer: gpuBufs.get(pass.dynamicCountId) }] : []),
        ]);

        const scanEntries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
        ];
        const scanGrp = getPipeGroup(`${pass.id}_s`, pass.scanWgsl, scanEntries, ['cs_scan_blocks', 'cs_scan_spine', 'cs_scan_add_spine']);
        const bgScan = getBindGroup(`bg:${pass.id}:s`, scanGrp.bgl, [
          { binding: 0, buffer: uScan },
          { binding: 1, buffer: flagsBuf },
          { binding: 2, buffer: offsetsBuf },
          { binding: 3, buffer: blockSumsBuf },
        ]);

        const pScat = getPipe(`${pass.id}_c`, pass.wgsl, 'cs_compact_scatter', [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: C, buffer: { type: 'storage' } },
          { binding: 5, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 6, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ]);
        const bgScat = getBindGroup(`bg:${pass.id}:c`, pScat.bgl, [
          { binding: 0, buffer: uCmp },
          { binding: 1, buffer: gpuBufs.get(pass.sourceId) },
          { binding: 2, buffer: flagsBuf },
          { binding: 3, buffer: offsetsBuf },
          { binding: 4, buffer: outBuf },
          { binding: 5, buffer: countBuf },
          ...(pass.dynamicCountId ? [{ binding: 6, buffer: gpuBufs.get(pass.dynamicCountId) }] : []),
        ]);

        const cp = commandEncoder.beginComputePass();
        cp.setPipeline(pFlags.pipe); cp.setBindGroup(0, bgFlags); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`);
        cp.setBindGroup(0, bgScan);
        cp.setPipeline(scanGrp.pipes.cs_scan_blocks); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`);
        cp.setPipeline(scanGrp.pipes.cs_scan_spine); cp.dispatchWorkgroups(1, 1, 1);
        if (numBlocks > 1) { cp.setPipeline(scanGrp.pipes.cs_scan_add_spine); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`); dispatches++; }
        cp.setPipeline(pScat.pipe); cp.setBindGroup(0, bgScat); dispatch1D(cp, numBlocks, maxWgPerDim, `compact(${pass.id})`);
        cp.end();
        dispatches += 4;
      } else if (pass.kind === 'radixSort') {
        const count = elemCounts.get(pass.keysId) ?? 1;
        const bins = 1 << pass.radixBits;
        const numBlocks = Math.max(1, Math.ceil(count / SCAN_WG_SIZE));
        const totalHist = numBlocks * bins;
        const histBlocks = Math.max(1, Math.ceil(totalHist / SCAN_WG_SIZE));
        const valWStride = pass.valuesType ? strideWordsOf(pass.valuesType) : 1;
        const keyBytes = Math.max(1, count) * 4;
        const valBytes = Math.max(1, count) * valWStride * 4;
        const finalEven = (pass.sortPasses & 1) === 0;

        const keysA = finalEven
          ? resolveOutputBuf(pass.outputId, `rad_ka:${pass.id}`, keyBytes, S)
          : getScratch(`rad_ka:${pass.id}`, keyBytes, S);
        const keysB = finalEven
          ? getScratch(`rad_kb:${pass.id}`, keyBytes, S)
          : resolveOutputBuf(pass.outputId, `rad_kb:${pass.id}`, keyBytes, S);
        const valsA = (pass.valuesOutId && finalEven)
          ? resolveOutputBuf(pass.valuesOutId, `rad_va:${pass.id}`, valBytes, S)
          : getScratch(`rad_va:${pass.id}`, valBytes, S);
        const valsB = (pass.valuesOutId && !finalEven)
          ? resolveOutputBuf(pass.valuesOutId, `rad_vb:${pass.id}`, valBytes, S)
          : getScratch(`rad_vb:${pass.id}`, valBytes, S);
        const histBuf = getScratch(`rad_h:${pass.id}`, Math.max(64, totalHist * 4), S);
        const spineBuf = getScratch(`rad_s:${pass.id}`, Math.max(16, histBlocks * 4), S);

        const srcKeys = gpuBufs.get(pass.keysId);
        if (srcKeys !== keysA) {
          commandEncoder.copyBufferToBuffer(srcKeys, 0, keysA, 0, Math.min(srcKeys.size, keysA.size));
        }
        if (pass.valuesId) {
          const vb = gpuBufs.get(pass.valuesId);
          if (vb !== valsA) {
            commandEncoder.copyBufferToBuffer(vb, 0, valsA, 0, Math.min(vb.size, valsA.size));
          }
        }

        const entries = [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
          { binding: 4, visibility: C, buffer: { type: 'storage' } },
          { binding: 5, visibility: C, buffer: { type: 'storage' } },
          { binding: 6, visibility: C, buffer: { type: 'storage' } },
          ...(pass.dynamicCountId ? [{ binding: 7, visibility: C, buffer: { type: 'read-only-storage' } }] : []),
        ];
        const radixGrp = getPipeGroup(pass.id, pass.wgsl, entries, [
          'cs_radix_histogram', 'cs_radix_scan_blocks', 'cs_radix_scan_spine', 'cs_radix_add_spine', 'cs_radix_scatter',
        ]);

        for (let p = 0; p < pass.sortPasses; p++) {
          const even = (p & 1) === 0;
          const uBuf = writeUniform(`u:${pass.id}:${p}`, new Uint32Array([count >>> 0, (p * pass.radixBits) >>> 0, numBlocks >>> 0, totalHist >>> 0]));
          const bg = getBindGroup(`bg:${pass.id}:${p}`, radixGrp.bgl, [
            { binding: 0, buffer: uBuf },
            { binding: 1, buffer: even ? keysA : keysB },
            { binding: 2, buffer: even ? valsA : valsB },
            { binding: 3, buffer: even ? keysB : keysA },
            { binding: 4, buffer: even ? valsB : valsA },
            { binding: 5, buffer: histBuf },
            { binding: 6, buffer: spineBuf },
            ...(pass.dynamicCountId ? [{ binding: 7, buffer: gpuBufs.get(pass.dynamicCountId) }] : []),
          ]);
          const cp = commandEncoder.beginComputePass();
          cp.setBindGroup(0, bg);
          cp.setPipeline(radixGrp.pipes.cs_radix_histogram); dispatch1D(cp, numBlocks, maxWgPerDim, `radixSort(${pass.id})`);
          cp.setPipeline(radixGrp.pipes.cs_radix_scan_blocks); dispatch1D(cp, histBlocks, maxWgPerDim, `radixSort(${pass.id})`);
          cp.setPipeline(radixGrp.pipes.cs_radix_scan_spine); cp.dispatchWorkgroups(1, 1, 1);
          if (histBlocks > 1) { cp.setPipeline(radixGrp.pipes.cs_radix_add_spine); dispatch1D(cp, histBlocks, maxWgPerDim, `radixSort(${pass.id})`); dispatches++; }
          cp.setPipeline(radixGrp.pipes.cs_radix_scatter); dispatch1D(cp, numBlocks, maxWgPerDim, `radixSort(${pass.id})`);
          cp.end();
          dispatches += 4;
        }

        const finalKeys = finalEven ? keysA : keysB;
        const finalVals = finalEven ? valsA : valsB;
        gpuBufs.set(pass.outputId, finalKeys);
        elemCounts.set(pass.outputId, count);
        if (pass.valuesOutId) {
          gpuBufs.set(pass.valuesOutId, finalVals);
          elemCounts.set(pass.valuesOutId, count);
        }
      }
    }

    const outMap = {};
    for (const [k, id] of Object.entries(outputs)) outMap[k] = gpuBufs.get(id);
    return {
      outputs: outMap,
      buffers: gpuBufs,
      dispatches,
      indirectDispatches,
      bindGroupCreations,
      bindGroupHits,
      validation: Promise.all(validationChecks).then((errs) => errs.find(Boolean) ?? null),
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const h of this.gpuResources) h.destroy();
    this.gpuResources.length = 0;
    if (this.encodeCache) {
      for (const b of this.encodeCache.ownedBuffers) {
        try { b?.destroy(); } catch { /* cached encode buffer already freed */ }
      }
      this.encodeCache.ownedBuffers.length = 0;
      this.encodeCache.inputs.clear();
      this.encodeCache.outputs.clear();
      this.encodeCache.buffers.clear();
      this.encodeCache.uniforms.clear();
      this.encodeCache.bindGroups.clear();
      this.encodeCache = null;
    }
    this.gpuPipelines.clear();
  }

  dispose() {
    this.destroy();
  }
}
