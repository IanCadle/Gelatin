// @gelatin/engine/gltf — Zero-dependency, browser-safe glTF 2.0 / GLB binary importer & exporter.
// Supports full accessor types/strides/sparse overrides, morph targets, PBR + KHR extensions,
// embedded textures, EXT_mesh_gpu_instancing scatter layers, skins, and animation clips.

import {
  mat4,
  eulerToQuat,
  computeBounds,
  stablePickId,
  sourceTag,
  packCompactScatter,
  COMPACT_SCATTER_BYTES,
} from '../core/index.mjs';
import {
  computeNormals,
  computeSurfaceDerivatives,
  computeTriplanarUVs,
} from '../geom/derivatives.mjs';
import {
  decodeMeshoptVertexBuffer,
  decodeMeshoptIndexBuffer,
  decodeMeshoptIndexSequence,
  applyMeshoptFilter,
  encodeMeshoptVertexBuffer,
  encodeMeshoptIndexBuffer,
  encodeMeshoptIndexSequence,
} from './meshopt.mjs';
import {
  KTX2_MAGIC,
  KTX2_SUPERCOMPRESSION,
  KTX2_DF_MODEL,
  KTX2_DF_TRANSFER,
  KTX2_VK_FORMATS,
  isKTX2,
  parseKTX2Sync,
  parseKTX2,
  encodeKTX2RGBA8,
} from './ktx2.mjs';

export {
  decodeMeshoptVertexBuffer,
  decodeMeshoptIndexBuffer,
  decodeMeshoptIndexSequence,
  applyMeshoptFilter,
  encodeMeshoptVertexBuffer,
  encodeMeshoptIndexBuffer,
  encodeMeshoptIndexSequence,
  KTX2_MAGIC,
  KTX2_SUPERCOMPRESSION,
  KTX2_DF_MODEL,
  KTX2_DF_TRANSFER,
  KTX2_VK_FORMATS,
  isKTX2,
  parseKTX2Sync,
  parseKTX2,
  encodeKTX2RGBA8,
};

export const SUPPORTED_EXTENSIONS = Object.freeze([
  'KHR_mesh_quantization',
  'EXT_meshopt_compression',
  'KHR_texture_basisu',
  'KHR_materials_transmission',
  'KHR_materials_ior',
  'KHR_materials_clearcoat',
  'KHR_materials_volume',
  'KHR_materials_emissive_strength',
  'KHR_materials_unlit',
  'KHR_lights_punctual',
  'EXT_mesh_gpu_instancing',
  'KHR_texture_transform',
]);

const SUPPORTED_EXT_SET = new Set(SUPPORTED_EXTENSIONS);

// ============================================================================
// glTF 2.0 / GLB Constants
// ============================================================================

export const GLB_MAGIC = 0x46546C67; // "glTF" little-endian
export const GLB_VERSION = 2;
export const GLB_CHUNK_JSON = 0x4E4F534A; // "JSON"
export const GLB_CHUNK_BIN = 0x004E4942;  // "BIN\0"

export const COMPONENT_TYPES = Object.freeze({
  BYTE: 5120,
  UNSIGNED_BYTE: 5121,
  SHORT: 5122,
  UNSIGNED_SHORT: 5123,
  UNSIGNED_INT: 5125,
  FLOAT: 5126,
});

export const COMPONENT_BYTE_SIZES = Object.freeze({
  5120: 1,
  5121: 1,
  5122: 2,
  5123: 2,
  5125: 4,
  5126: 4,
});

export const TYPE_COMPONENTS = Object.freeze({
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT2: 4,
  MAT3: 9,
  MAT4: 16,
});

export const PRIMITIVE_MODES = Object.freeze({
  POINTS: 0,
  LINES: 1,
  LINE_LOOP: 2,
  LINE_STRIP: 3,
  TRIANGLES: 4,
  TRIANGLE_STRIP: 5,
  TRIANGLE_FAN: 6,
});

const TARGET_ARRAY_BUFFER = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER = 34963;

const IS_LITTLE_ENDIAN = (() => {
  const b = new ArrayBuffer(2);
  new DataView(b).setInt16(0, 0x0102, true);
  return new Uint8Array(b)[0] === 0x02;
})();

const textDecoder = new TextDecoder('utf-8');
const textEncoder = new TextEncoder();

// ============================================================================
// Math, Color, Base64 & Runtime Helpers
// ============================================================================

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

function toUint8View(input) {
  if (input instanceof Uint8Array && input.constructor === Uint8Array) return input;
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  throw new TypeError('Expected ArrayBuffer or ArrayBufferView');
}

function decodeBase64(b64) {
  const clean = b64.replace(/\s+/g, '');
  if (typeof atob === 'function') {
    const bin = atob(clean);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const lookup = new Int16Array(128).fill(-1);
  for (let i = 0; i < 64; i++) lookup[alphabet.charCodeAt(i)] = i;
  let pad = 0;
  if (clean.endsWith('==')) pad = 2;
  else if (clean.endsWith('=')) pad = 1;
  const outLen = ((clean.length * 3) >> 2) - pad;
  const out = new Uint8Array(outLen);
  let p = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const a = lookup[clean.charCodeAt(i)] & 63;
    const b = lookup[clean.charCodeAt(i + 1)] & 63;
    const c = i + 2 < clean.length && clean[i + 2] !== '=' ? (lookup[clean.charCodeAt(i + 2)] & 63) : 0;
    const d = i + 3 < clean.length && clean[i + 3] !== '=' ? (lookup[clean.charCodeAt(i + 3)] & 63) : 0;
    const triple = (a << 18) | (b << 12) | (c << 6) | d;
    if (p < outLen) out[p++] = (triple >> 16) & 0xff;
    if (p < outLen) out[p++] = (triple >> 8) & 0xff;
    if (p < outLen) out[p++] = triple & 0xff;
  }
  return out;
}

function decodeDataUri(uri) {
  const comma = uri.indexOf(',');
  if (comma === -1) throw new Error('Invalid data URI in glTF');
  const header = uri.slice(5, comma);
  const payload = uri.slice(comma + 1);
  const isBase64 = /;base64$/i.test(header);
  const mimeType = header.replace(/;base64$/i, '').trim() || 'application/octet-stream';
  if (isBase64) {
    return { mimeType, bytes: decodeBase64(payload) };
  }
  return { mimeType, bytes: textEncoder.encode(decodeURIComponent(payload)) };
}

function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function parseLinearRGB(input, fallback = [1, 1, 1]) {
  if (input === undefined || input === null) return [fallback[0], fallback[1], fallback[2]];
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    return [
      Number.isFinite(input[0]) ? Number(input[0]) : fallback[0],
      Number.isFinite(input[1]) ? Number(input[1]) : fallback[1],
      Number.isFinite(input[2]) ? Number(input[2]) : fallback[2],
    ];
  }
  if (typeof input === 'number') {
    return [
      srgbToLinear(((input >> 16) & 255) / 255),
      srgbToLinear(((input >> 8) & 255) / 255),
      srgbToLinear((input & 255) / 255),
    ];
  }
  if (typeof input === 'string') {
    const hex = input.trim().replace(/^#/, '');
    if (hex.length === 3) {
      return [
        srgbToLinear(parseInt(hex[0] + hex[0], 16) / 255),
        srgbToLinear(parseInt(hex[1] + hex[1], 16) / 255),
        srgbToLinear(parseInt(hex[2] + hex[2], 16) / 255),
      ];
    }
    if (hex.length >= 6) {
      return [
        srgbToLinear(parseInt(hex.slice(0, 2), 16) / 255),
        srgbToLinear(parseInt(hex.slice(2, 4), 16) / 255),
        srgbToLinear(parseInt(hex.slice(4, 6), 16) / 255),
      ];
    }
  }
  if (typeof input === 'object' && 'r' in input) {
    return [input.r ?? fallback[0], input.g ?? fallback[1], input.b ?? fallback[2]];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

function normalizeQuat(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len < 1e-10) return [0, 0, 0, 1];
  const inv = 1 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

// Convert unit quaternion [x,y,z,w] to YXZ Euler [rx,ry,rz] matching core/index.mjs eulerToQuat
function quatToEuler(q) {
  const [x, y, z, w] = normalizeQuat(q);
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;

  const r00 = 1 - (yy + zz);
  const r10 = xy + wz;
  const r20 = xz - wy;
  const r11 = 1 - (xx + zz);
  const r02 = xz + wy;
  const r12 = yz - wx;
  const r22 = 1 - (xx + yy);

  const sinX = Math.max(-1, Math.min(1, -r12));
  const rx = Math.asin(sinX);
  let ry, rz;
  if (Math.abs(sinX) < 0.999999) {
    ry = Math.atan2(r02, r22);
    rz = Math.atan2(r10, r11);
  } else {
    ry = Math.atan2(-r20, r00);
    rz = 0;
  }
  return [rx, ry, rz];
}

// Decompose column-major 4x4 affine matrix into { translation, rotation (quat), scale }
function decomposeMatrix(m) {
  const tx = m[12], ty = m[13], tz = m[14];
  let sx = Math.hypot(m[0], m[1], m[2]);
  const sy = Math.hypot(m[4], m[5], m[6]);
  const sz = Math.hypot(m[8], m[9], m[10]);

  const det =
    m[0] * (m[5] * m[10] - m[6] * m[9]) -
    m[4] * (m[1] * m[10] - m[2] * m[9]) +
    m[8] * (m[1] * m[6] - m[2] * m[5]);
  if (det < 0) sx = -sx;

  const invSx = Math.abs(sx) > 1e-10 ? 1 / sx : 0;
  const invSy = Math.abs(sy) > 1e-10 ? 1 / sy : 0;
  const invSz = Math.abs(sz) > 1e-10 ? 1 / sz : 0;

  const r00 = m[0] * invSx, r10 = m[1] * invSx, r20 = m[2] * invSx;
  const r01 = m[4] * invSy, r11 = m[5] * invSy, r21 = m[6] * invSy;
  const r02 = m[8] * invSz, r12 = m[9] * invSz, r22 = m[10] * invSz;

  const trace = r00 + r11 + r22;
  let qx, qy, qz, qw;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (r21 - r12) * s;
    qy = (r02 - r20) * s;
    qz = (r10 - r01) * s;
  } else if (r00 > r11 && r00 > r22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r00 - r11 - r22));
    qw = (r21 - r12) / s;
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r11 - r00 - r22));
    qw = (r02 - r20) / s;
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
  } else {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r22 - r00 - r11));
    qw = (r10 - r01) / s;
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
  }

  return {
    translation: [tx, ty, tz],
    rotation: normalizeQuat([qx, qy, qz, qw]),
    scale: [sx, sy, sz],
  };
}

function isNearVec3(a, bx, by, bz, eps = 1e-6) {
  return Math.abs(a[0] - bx) <= eps && Math.abs(a[1] - by) <= eps && Math.abs(a[2] - bz) <= eps;
}

function isNearIdentityQuat(q, eps = 1e-6) {
  const sign = q[3] < 0 ? -1 : 1;
  return (
    Math.abs(q[0] * sign) <= eps &&
    Math.abs(q[1] * sign) <= eps &&
    Math.abs(q[2] * sign) <= eps &&
    Math.abs(q[3] * sign - 1) <= eps
  );
}

function isNearIdentityMatrix(m, eps = 1e-6) {
  for (let i = 0; i < 16; i++) {
    const expected = (i % 5 === 0) ? 1 : 0;
    if (Math.abs(m[i] - expected) > eps) return false;
  }
  return true;
}

function matricesClose(a, b, eps = 1e-4) {
  for (let i = 0; i < 16; i++) {
    if (Math.abs(a[i] - b[i]) > eps) return false;
  }
  return true;
}

function unpackCompactScatterBuffer(raw) {
  let buf, byteOffset = 0, byteLength = 0;
  if (raw instanceof ArrayBuffer) {
    buf = raw;
    byteLength = raw.byteLength;
  } else if (ArrayBuffer.isView(raw)) {
    buf = raw.buffer;
    byteOffset = raw.byteOffset;
    byteLength = raw.byteLength;
  } else {
    return [];
  }
  const count = Math.floor(byteLength / COMPACT_SCATTER_BYTES);
  const dv = new DataView(buf, byteOffset, count * COMPACT_SCATTER_BYTES);
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    const o = i * COMPACT_SCATTER_BYTES;
    const px = dv.getFloat32(o, true);
    const py = dv.getFloat32(o + 4, true);
    const pz = dv.getFloat32(o + 8, true);
    const sc = dv.getFloat32(o + 12, true);
    const qx = dv.getInt16(o + 16, true) / 32767;
    const qy = dv.getInt16(o + 18, true) / 32767;
    const qz = dv.getInt16(o + 20, true) / 32767;
    const qw = dv.getInt16(o + 22, true) / 32767;
    out[i] = {
      pos: [px, py, pz],
      scale: sc,
      quat: normalizeQuat([qx, qy, qz, qw]),
    };
  }
  return out;
}

// ============================================================================
// glTF 2.0 Accessor Reader (5120..5126, normalized, byteStride, sparse, MAT*)
// ============================================================================

function readScalarComponent(dv, offset, componentType) {
  switch (componentType) {
    case 5120: return dv.getInt8(offset);
    case 5121: return dv.getUint8(offset);
    case 5122: return dv.getInt16(offset, true);
    case 5123: return dv.getUint16(offset, true);
    case 5125: return dv.getUint32(offset, true);
    case 5126: return dv.getFloat32(offset, true);
    default: throw new Error(`Unsupported glTF componentType: ${componentType}`);
  }
}

function dequantizeComponent(val, componentType) {
  switch (componentType) {
    case 5120: return Math.max(val / 127.0, -1.0);
    case 5121: return val / 255.0;
    case 5122: return Math.max(val / 32767.0, -1.0);
    case 5123: return val / 65535.0;
    case 5125: return val / 4294967295.0;
    default: return val;
  }
}

function createTypedArrayForComponentType(componentType, length) {
  switch (componentType) {
    case 5120: return new Int8Array(length);
    case 5121: return new Uint8Array(length);
    case 5122: return new Int16Array(length);
    case 5123: return new Uint16Array(length);
    case 5125: return new Uint32Array(length);
    case 5126: return new Float32Array(length);
    default: throw new Error(`Unsupported glTF componentType: ${componentType}`);
  }
}

// Compute per-element natural layout honoring glTF 2.0 matrix column 4-byte alignment
function getElementLayout(type, componentType) {
  const compSize = COMPONENT_BYTE_SIZES[componentType];
  if (!compSize) throw new Error(`Unsupported glTF componentType: ${componentType}`);
  const numComps = TYPE_COMPONENTS[type];
  if (!numComps) throw new Error(`Unsupported glTF accessor type: ${type}`);

  if (type === 'MAT2' && compSize === 1) {
    return { numComps: 4, compSize, colCount: 2, colRows: 2, colStride: 4, elemByteSize: 8 };
  }
  if (type === 'MAT3' && compSize === 1) {
    return { numComps: 9, compSize, colCount: 3, colRows: 3, colStride: 4, elemByteSize: 12 };
  }
  if (type === 'MAT3' && compSize === 2) {
    return { numComps: 9, compSize, colCount: 3, colRows: 3, colStride: 8, elemByteSize: 24 };
  }
  return {
    numComps,
    compSize,
    colCount: 1,
    colRows: numComps,
    colStride: numComps * compSize,
    elemByteSize: numComps * compSize,
  };
}

function readElementInto(dv, elemOffset, layout, componentType, normalized, out, outOffset) {
  if (layout.colCount === 1) {
    for (let c = 0; c < layout.numComps; c++) {
      let v = readScalarComponent(dv, elemOffset + c * layout.compSize, componentType);
      if (normalized) v = dequantizeComponent(v, componentType);
      out[outOffset + c] = v;
    }
  } else {
    let k = 0;
    for (let col = 0; col < layout.colCount; col++) {
      const colOff = elemOffset + col * layout.colStride;
      for (let row = 0; row < layout.colRows; row++) {
        let v = readScalarComponent(dv, colOff + row * layout.compSize, componentType);
        if (normalized) v = dequantizeComponent(v, componentType);
        out[outOffset + k++] = v;
      }
    }
  }
}

function createAccessorReader(json, resolvedBuffers) {
  const accessors = json.accessors ?? [];
  const bufferViews = json.bufferViews ?? [];
  const decodedBufferViews = new Map();

  function decodeMeshoptBufferView(bvIndex, bv, ext) {
    const srcBuf = resolvedBuffers[ext.buffer];
    if (!srcBuf) {
      if (ext.fallback && resolvedBuffers[bv.buffer]) return null;
      throw new Error(`Missing EXT_meshopt_compression source buffer[${ext.buffer}] for bufferView[${bvIndex}]`);
    }
    const off = ext.byteOffset ?? 0;
    const len = ext.byteLength;
    if (off + len > srcBuf.byteLength) {
      throw new Error(`EXT_meshopt_compression bufferView[${bvIndex}] out of bounds (${off + len} > ${srcBuf.byteLength})`);
    }
    const src = srcBuf.subarray(off, off + len);
    const count = ext.count;
    const byteStride = ext.byteStride;
    const mode = ext.mode;

    let decoded;
    if (mode === 'ATTRIBUTES') {
      decoded = decodeMeshoptVertexBuffer(src, count, byteStride);
    } else if (mode === 'TRIANGLES') {
      decoded = decodeMeshoptIndexBuffer(src, count, byteStride);
    } else if (mode === 'INDICES') {
      decoded = decodeMeshoptIndexSequence(src, count, byteStride);
    } else {
      throw new Error(`Unsupported EXT_meshopt_compression mode "${mode}" on bufferView[${bvIndex}]`);
    }

    if (ext.filter && ext.filter !== 'NONE') {
      applyMeshoptFilter(decoded, count, byteStride, ext.filter);
    }

    return {
      bv,
      bytes: decoded,
      dv: new DataView(decoded.buffer, decoded.byteOffset, decoded.byteLength),
    };
  }

  function getBufferViewSlice(bvIndex) {
    const bv = bufferViews[bvIndex];
    if (!bv) throw new Error(`Missing glTF bufferView at index ${bvIndex}`);

    const meshoptExt = bv.extensions?.EXT_meshopt_compression;
    if (meshoptExt) {
      if (decodedBufferViews.has(bvIndex)) return decodedBufferViews.get(bvIndex);
      const decodedSlice = decodeMeshoptBufferView(bvIndex, bv, meshoptExt);
      if (decodedSlice) {
        decodedBufferViews.set(bvIndex, decodedSlice);
        return decodedSlice;
      }
    }

    const buf = resolvedBuffers[bv.buffer];
    if (!buf) throw new Error(`Missing glTF buffer at index ${bv.buffer}`);
    const offset = bv.byteOffset ?? 0;
    const length = bv.byteLength;
    if (offset + length > buf.byteLength) {
      throw new Error(`glTF bufferView[${bvIndex}] out of bounds (${offset + length} > ${buf.byteLength})`);
    }
    return {
      bv,
      bytes: buf.subarray(offset, offset + length),
      dv: new DataView(buf.buffer, buf.byteOffset + offset, length),
    };
  }

  function readAccessor(accessorIndex, forceFloat = false) {
    const acc = accessors[accessorIndex];
    if (!acc) throw new Error(`Missing glTF accessor at index ${accessorIndex}`);

    const count = acc.count ?? 0;
    const componentType = acc.componentType;
    const normalized = Boolean(acc.normalized);
    const layout = getElementLayout(acc.type, componentType);
    const totalComps = count * layout.numComps;
    const asFloat = forceFloat || normalized || componentType === 5126;
    const out = asFloat
      ? new Float32Array(totalComps)
      : createTypedArrayForComponentType(componentType, totalComps);

    // Base bufferView (optional per glTF 2.0 spec; omitted => zero-initialized)
    if (acc.bufferView !== undefined && count > 0) {
      const { bv, bytes, dv } = getBufferViewSlice(acc.bufferView);
      const baseOff = acc.byteOffset ?? 0;
      const stride = bv.byteStride ?? layout.elemByteSize;

      // Fast path: tightly packed, aligned, little-endian, matching type
      if (
        IS_LITTLE_ENDIAN &&
        !normalized &&
        layout.colCount === 1 &&
        stride === layout.elemByteSize &&
        ((bytes.byteOffset + baseOff) % layout.compSize === 0) &&
        (!asFloat || componentType === 5126)
      ) {
        const TypedCtor = out.constructor;
        const src = new TypedCtor(bytes.buffer, bytes.byteOffset + baseOff, totalComps);
        out.set(src);
      } else {
        for (let i = 0; i < count; i++) {
          readElementInto(
            dv,
            baseOff + i * stride,
            layout,
            componentType,
            normalized,
            out,
            i * layout.numComps,
          );
        }
      }
    }

    // Sparse overrides (glTF 2.0 section 3.6.2.3)
    if (acc.sparse && acc.sparse.count > 0) {
      const sp = acc.sparse;
      const idxSlice = getBufferViewSlice(sp.indices.bufferView);
      const valSlice = getBufferViewSlice(sp.values.bufferView);
      const idxBase = sp.indices.byteOffset ?? 0;
      const idxCompType = sp.indices.componentType;
      const idxCompSize = COMPONENT_BYTE_SIZES[idxCompType];
      const valBase = sp.values.byteOffset ?? 0;

      for (let s = 0; s < sp.count; s++) {
        const targetIndex = readScalarComponent(idxSlice.dv, idxBase + s * idxCompSize, idxCompType);
        if (targetIndex < 0 || targetIndex >= count) {
          throw new Error(`glTF sparse index ${targetIndex} out of range [0, ${count})`);
        }
        readElementInto(
          valSlice.dv,
          valBase + s * layout.elemByteSize,
          layout,
          componentType,
          normalized,
          out,
          targetIndex * layout.numComps,
        );
      }
    }

    return {
      data: out,
      count,
      type: acc.type,
      componentType,
      normalized,
      numComponents: layout.numComps,
      min: acc.min ?? null,
      max: acc.max ?? null,
    };
  }

  function readFloat32(accessorIndex) {
    const r = readAccessor(accessorIndex, true);
    return r.data instanceof Float32Array ? r.data : new Float32Array(r.data);
  }

  function readUint16(accessorIndex) {
    const r = readAccessor(accessorIndex, false);
    if (r.data instanceof Uint16Array) return r.data;
    const out = new Uint16Array(r.data.length);
    for (let i = 0; i < r.data.length; i++) out[i] = r.data[i];
    return out;
  }

  function readUint32(accessorIndex) {
    const r = readAccessor(accessorIndex, false);
    if (r.data instanceof Uint32Array) return r.data;
    const out = new Uint32Array(r.data.length);
    for (let i = 0; i < r.data.length; i++) out[i] = r.data[i];
    return out;
  }

  return {
    getBufferViewSlice,
    readAccessor,
    readFloat32,
    readUint16,
    readUint32,
  };
}

// ============================================================================
// Scene Factory (Compatible with Gelatin 4 createScene & viewer.setScene)
// ============================================================================

function inferObjectLayer(matObj, explicitLayer) {
  if (explicitLayer) return explicitLayer;
  if (!matObj) return 'opaque';
  if (matObj.layer) return matObj.layer;
  if (matObj.kind === 'water') return 'water';
  if (matObj.kind === 'glass' || (matObj.transmission ?? 0) > 0.05) return 'glass';
  if (matObj.alphaMode === 'MASK' || (matObj.alphaCutout ?? 0) > 0) return 'cutout';
  if (matObj.alphaMode === 'BLEND' || matObj.transparent) return 'wboit';
  return 'opaque';
}

function createCompatibleScene({
  environment = { preset: 'studio' },
  objects = [],
  materials = [],
  skins = [],
  animations = [],
  textures = [],
  images = [],
  nodes = [],
  scatterLayers = [],
  lights = [],
} = {}) {
  const matIndexById = new Map();
  for (let i = 0; i < materials.length; i++) {
    if (materials[i]?.id) matIndexById.set(materials[i].id, i);
  }

  function addMaterial(matDesc) {
    const id = matDesc.id ?? `mat_${materials.length}`;
    if (matIndexById.has(id)) return matIndexById.get(id);
    const idx = materials.length;
    materials.push({ ...matDesc, id });
    matIndexById.set(id, idx);
    return idx;
  }

  function add(id, mesh, material, opts = {}) {
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const transform = {
      pos: opts.pos ?? [0, 0, 0],
      rot: opts.rot ?? [0, 0, 0],
      scale: opts.scale ?? [1, 1, 1],
      quat: opts.quat ?? null,
    };
    const matrix = opts.matrix ?? mat4.fromTRS(transform.pos, transform.rot, transform.scale, transform.quat);
    const matObj = materials[materialIndex] ?? {};
    const inferredLayer = inferObjectLayer(matObj, opts.layer);

    const entry = {
      id,
      name: opts.name ?? id,
      pickId: opts.pickId ?? stablePickId(id),
      mesh,
      material: matObj,
      materialIndex,
      transform,
      matrix,
      layer: inferredLayer,
      castShadow: opts.castShadow ?? (inferredLayer !== 'water' && inferredLayer !== 'wboit'),
      receiveShadow: opts.receiveShadow ?? true,
      visible: opts.visible ?? true,
      sourceTag: opts.sourceTag ?? sourceTag(id, { kind: 'mesh' }),
    };
    if (opts.nodeIndex !== undefined) entry.nodeIndex = opts.nodeIndex;
    if (opts.meshIndex !== undefined) entry.meshIndex = opts.meshIndex;
    if (opts.primitiveIndex !== undefined) entry.primitiveIndex = opts.primitiveIndex;
    if (opts.skinIndex !== undefined && opts.skinIndex !== null) {
      entry.skinIndex = opts.skinIndex;
      if (skins[opts.skinIndex]) entry.skin = skins[opts.skinIndex];
    }
    objects.push(entry);
    return entry;
  }

  function addScatter(id, mesh, material, compact32Buffer, count, opts = {}) {
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const entry = {
      id,
      pickId: opts.pickId ?? stablePickId(id),
      mesh,
      materialIndex,
      material: materials[materialIndex],
      compact32: compact32Buffer,
      records: compact32Buffer,
      buffer: compact32Buffer,
      count,
      boundsRadius: opts.boundsRadius ?? (mesh.bounds?.radius ?? 1.0),
      maxDistance: opts.maxDistance ?? 220,
      castShadow: opts.castShadow ?? true,
      alphaCutout: opts.alphaCutout ?? (materials[materialIndex]?.alphaCutout ?? 0),
    };
    if (opts.instanceTransforms) entry.instanceTransforms = opts.instanceTransforms;
    if (opts.nodeIndex !== undefined) entry.nodeIndex = opts.nodeIndex;
    scatterLayers.push(entry);
    return entry;
  }

  function addLight(light) {
    lights.push(light);
    return lights.length - 1;
  }

  return {
    environment,
    objects,
    materials,
    skins,
    animations,
    textures,
    images,
    nodes,
    scatterLayers,
    lights,
    addMaterial,
    add,
    addScatter,
    addLight,
  };
}

// ============================================================================
// glTF 2.0 Importer: parseGLTF & parseGLB & loadGLB
// ============================================================================

function convertToTriangleIndices(rawIndices, vertexCount, mode) {
  if (mode === PRIMITIVE_MODES.TRIANGLES || mode === undefined) {
    if (rawIndices) return rawIndices;
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return seq;
  }
  const srcCount = rawIndices ? rawIndices.length : vertexCount;
  const idxAt = (k) => (rawIndices ? rawIndices[k] : k);

  if (mode === PRIMITIVE_MODES.TRIANGLE_STRIP) {
    if (srcCount < 3) return new Uint32Array(0);
    const out = new Uint32Array((srcCount - 2) * 3);
    let w = 0;
    for (let i = 0; i < srcCount - 2; i++) {
      if ((i & 1) === 0) {
        out[w++] = idxAt(i);
        out[w++] = idxAt(i + 1);
        out[w++] = idxAt(i + 2);
      } else {
        out[w++] = idxAt(i + 1);
        out[w++] = idxAt(i);
        out[w++] = idxAt(i + 2);
      }
    }
    return out;
  }
  if (mode === PRIMITIVE_MODES.TRIANGLE_FAN) {
    if (srcCount < 3) return new Uint32Array(0);
    const out = new Uint32Array((srcCount - 2) * 3);
    const root = idxAt(0);
    let w = 0;
    for (let i = 1; i < srcCount - 1; i++) {
      out[w++] = root;
      out[w++] = idxAt(i);
      out[w++] = idxAt(i + 1);
    }
    return out;
  }
  return null;
}

function parseMaterial(glMat, idx, textures) {
  const pbr = glMat.pbrMetallicRoughness ?? {};
  const ext = glMat.extensions ?? {};
  const bcf = pbr.baseColorFactor ?? [1, 1, 1, 1];
  const baseColorFactor = [
    bcf[0] ?? 1,
    bcf[1] ?? 1,
    bcf[2] ?? 1,
    bcf[3] ?? 1,
  ];
  const metallicFactor = pbr.metallicFactor ?? 1.0;
  const roughnessFactor = pbr.roughnessFactor ?? 1.0;
  const ef = glMat.emissiveFactor ?? [0, 0, 0];
  const emissiveFactor = [ef[0] ?? 0, ef[1] ?? 0, ef[2] ?? 0];
  const emissiveStrength = ext.KHR_materials_emissive_strength?.emissiveStrength ?? 1.0;

  const alphaMode = glMat.alphaMode ?? 'OPAQUE';
  const alphaCutoff = glMat.alphaCutoff ?? 0.5;
  const doubleSided = Boolean(glMat.doubleSided);

  const transmissionExt = ext.KHR_materials_transmission ?? null;
  const transmissionFactor = transmissionExt?.transmissionFactor ?? 0.0;

  const iorExt = ext.KHR_materials_ior ?? null;
  const ior = iorExt?.ior ?? 1.5;

  const clearcoatExt = ext.KHR_materials_clearcoat ?? null;
  const clearcoatFactor = clearcoatExt?.clearcoatFactor ?? 0.0;
  const clearcoatRoughnessFactor = clearcoatExt?.clearcoatRoughnessFactor ?? 0.0;

  const volumeExt = ext.KHR_materials_volume ?? null;

  const id = glMat.name ? `${glMat.name}` : `material_${idx}`;
  const layer =
    transmissionFactor > 0.05 ? 'glass'
      : alphaMode === 'MASK' ? 'cutout'
      : alphaMode === 'BLEND' ? 'wboit'
      : 'opaque';

  const mapTexRef = (ref) => {
    if (!ref || ref.index === undefined) return null;
    const t = textures[ref.index] ?? null;
    return {
      index: ref.index,
      texCoord: ref.texCoord ?? 0,
      ...(ref.scale !== undefined ? { scale: ref.scale } : {}),
      ...(ref.strength !== undefined ? { strength: ref.strength } : {}),
      ...(t ? { textureName: t.name, mimeType: t.mimeType } : {}),
    };
  };

  const mat = {
    id,
    name: glMat.name ?? id,
    // Gelatin 4 PBR fields
    albedo: [baseColorFactor[0], baseColorFactor[1], baseColorFactor[2]],
    baseColor: [baseColorFactor[0], baseColorFactor[1], baseColorFactor[2]],
    baseColorFactor,
    opacity: baseColorFactor[3],
    metallic: clamp01(metallicFactor),
    metallicFactor: clamp01(metallicFactor),
    roughness: clamp01(roughnessFactor),
    roughnessFactor: clamp01(roughnessFactor),
    emissive: [emissiveFactor[0], emissiveFactor[1], emissiveFactor[2]],
    emissiveFactor,
    emissiveIntensity: emissiveStrength,
    alphaMode,
    alphaCutoff,
    alphaCutout: alphaMode === 'MASK' ? alphaCutoff : 0,
    transparent: alphaMode === 'BLEND',
    doubleSided,
    transmission: clamp01(transmissionFactor),
    transmissionFactor: clamp01(transmissionFactor),
    ior,
    clearcoat: clamp01(clearcoatFactor),
    clearcoatFactor: clamp01(clearcoatFactor),
    clearcoatRoughness: clamp01(clearcoatRoughnessFactor),
    clearcoatRoughnessFactor: clamp01(clearcoatRoughnessFactor),
    layer,
  };

  if (volumeExt) {
    if (volumeExt.thicknessFactor !== undefined) mat.thickness = volumeExt.thicknessFactor;
    if (volumeExt.attenuationColor) mat.attenuationColor = [...volumeExt.attenuationColor];
    if (volumeExt.attenuationDistance !== undefined) mat.attenuationDistance = volumeExt.attenuationDistance;
  }
  if (ext.KHR_materials_unlit !== undefined) mat.unlit = true;

  if (pbr.baseColorTexture) mat.baseColorTexture = mapTexRef(pbr.baseColorTexture);
  if (pbr.metallicRoughnessTexture) mat.metallicRoughnessTexture = mapTexRef(pbr.metallicRoughnessTexture);
  if (glMat.normalTexture) mat.normalTexture = mapTexRef(glMat.normalTexture);
  if (glMat.occlusionTexture) mat.occlusionTexture = mapTexRef(glMat.occlusionTexture);
  if (glMat.emissiveTexture) mat.emissiveTexture = mapTexRef(glMat.emissiveTexture);
  if (transmissionExt?.transmissionTexture) mat.transmissionTexture = mapTexRef(transmissionExt.transmissionTexture);
  if (clearcoatExt?.clearcoatTexture) mat.clearcoatTexture = mapTexRef(clearcoatExt.clearcoatTexture);
  if (clearcoatExt?.clearcoatRoughnessTexture) mat.clearcoatRoughnessTexture = mapTexRef(clearcoatExt.clearcoatRoughnessTexture);
  if (clearcoatExt?.clearcoatNormalTexture) mat.clearcoatNormalTexture = mapTexRef(clearcoatExt.clearcoatNormalTexture);

  return mat;
}

function resolveGltfBuffers(json, binBuffers, opts) {
  const inputBins = Array.isArray(binBuffers)
    ? binBuffers
    : (binBuffers ? [binBuffers] : []);
  const glBuffers = json.buffers ?? [];
  const resolvedBuffers = new Array(Math.max(glBuffers.length, inputBins.length));

  for (let i = 0; i < glBuffers.length; i++) {
    const bDesc = glBuffers[i];
    if (inputBins[i] !== undefined && inputBins[i] !== null) {
      resolvedBuffers[i] = toUint8View(inputBins[i]);
    } else if (typeof bDesc.uri === 'string' && bDesc.uri.startsWith('data:')) {
      resolvedBuffers[i] = decodeDataUri(bDesc.uri).bytes;
    } else if (opts.buffers && opts.buffers[i]) {
      resolvedBuffers[i] = toUint8View(opts.buffers[i]);
    } else if (bDesc.extensions?.EXT_meshopt_compression?.fallback) {
      resolvedBuffers[i] = null;
    } else {
      throw new Error(`Unresolved external glTF buffer[${i}]${bDesc.uri ? ` (${bDesc.uri})` : ''}`);
    }
  }
  for (let i = glBuffers.length; i < inputBins.length; i++) {
    if (inputBins[i]) resolvedBuffers[i] = toUint8View(inputBins[i]);
  }
  return resolvedBuffers;
}

function toFloat32Attr(v) {
  if (!v) return null;
  return v instanceof Float32Array ? v : new Float32Array(v);
}

function toUint32Attr(v) {
  if (!v) return null;
  return v instanceof Uint32Array ? v : Uint32Array.from(v);
}

function toUint16Attr(v) {
  if (!v) return null;
  return v instanceof Uint16Array ? v : Uint16Array.from(v);
}

/**
 * Parse a glTF 2.0 JSON document + resolved binary buffers into Gelatin 4 meshes,
 * materials, textures, nodes, skins, animations, scatter layers, and a ready-to-render `scene`.
 *
 * @param {object} json - Parsed glTF 2.0 JSON object
 * @param {Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView} [binBuffers=[]]
 * @param {object} [opts={}]
 */
export function parseGLTF(json, binBuffers = [], opts = {}) {
  if (!json || typeof json !== 'object') {
    throw new Error('parseGLTF requires a valid glTF 2.0 JSON object');
  }
  const versionStr = String(json.asset?.version ?? '');
  if (versionStr && !versionStr.startsWith('2.')) {
    throw new Error(`Unsupported glTF asset version "${versionStr}" (expected 2.x)`);
  }

  const extensionsUsed = Array.isArray(json.extensionsUsed) ? [...json.extensionsUsed] : [];
  const extensionsRequired = Array.isArray(json.extensionsRequired) ? [...json.extensionsRequired] : [];
  let warnedDraco = false;
  for (const extName of extensionsRequired) {
    if (SUPPORTED_EXT_SET.has(extName)) continue;
    if (extName === 'KHR_draco_mesh_compression') {
      if (typeof opts.dracoDecoder !== 'function' && !opts._predecodedDraco) {
        console.warn('[Gelatin4/gltf] glTF requires KHR_draco_mesh_compression; pass opts.dracoDecoder to decode compressed primitives.');
        warnedDraco = true;
      }
      continue;
    }
    if (!opts.ignoreUnsupportedExtensions) {
      throw new Error(`Unsupported required glTF extension: ${extName}`);
    }
  }

  // 1. Resolve buffers
  const resolvedBuffers = resolveGltfBuffers(json, binBuffers, opts);
  const reader = createAccessorReader(json, resolvedBuffers);
  const computeDerivs = opts.computeDerivatives !== false;

  // 2. Extract embedded images & textures (including KHR_texture_basisu & KTX2)
  const images = (json.images ?? []).map((img, i) => {
    let bytes = null;
    let mimeType = img.mimeType ?? 'application/octet-stream';
    let uri = img.uri ?? null;

    if (img.bufferView !== undefined) {
      const slice = reader.getBufferViewSlice(img.bufferView);
      bytes = new Uint8Array(slice.bytes.byteLength);
      bytes.set(slice.bytes);
    } else if (typeof img.uri === 'string' && img.uri.startsWith('data:')) {
      const decoded = decodeDataUri(img.uri);
      bytes = decoded.bytes;
      if (!img.mimeType) mimeType = decoded.mimeType;
    }

    const entry = {
      index: i,
      name: img.name ?? `image_${i}`,
      mimeType,
      bytes,
      uri,
    };

    if (bytes && (mimeType === 'image/ktx2' || isKTX2(bytes))) {
      entry.mimeType = 'image/ktx2';
      const ktx2 = parseKTX2Sync(bytes);
      entry.width = ktx2.width;
      entry.height = ktx2.height;
      entry.srgb = ktx2.srgb;
      entry.ktx2 = ktx2;
      if (ktx2.rgba) entry.rgba = ktx2.rgba;
    }

    return entry;
  });

  const glTextures = json.textures ?? [];
  const samplers = json.samplers ?? [];
  const attachImageFields = (target, img) => {
    if (!img) return target;
    if (img.width) target.width = img.width;
    if (img.height) target.height = img.height;
    if (img.rgba) target.rgba = img.rgba;
    if (img.srgb !== undefined) target.srgb = img.srgb;
    if (img.ktx2) target.ktx2 = img.ktx2;
    return target;
  };

  let textures;
  if (glTextures.length > 0) {
    textures = glTextures.map((tex, ti) => {
      const sourceIdx = tex.extensions?.KHR_texture_basisu?.source ?? tex.source;
      const img = sourceIdx !== undefined ? (images[sourceIdx] ?? null) : null;
      return attachImageFields({
        index: ti,
        name: tex.name ?? img?.name ?? `texture_${ti}`,
        mimeType: img?.mimeType ?? 'application/octet-stream',
        bytes: img?.bytes ?? null,
        uri: img?.uri ?? null,
        imageIndex: sourceIdx ?? null,
        sampler: tex.sampler !== undefined ? (samplers[tex.sampler] ?? null) : null,
      }, img);
    });
  } else {
    textures = images.map((img, i) => attachImageFields({
      index: i,
      name: img.name,
      mimeType: img.mimeType,
      bytes: img.bytes,
      uri: img.uri,
      imageIndex: i,
      sampler: null,
    }, img));
  }

  // 3. Parse PBR Metallic-Roughness materials (+ KHR extensions)
  const materials = (json.materials ?? []).map((m, i) => parseMaterial(m, i, textures));

  // Ensure unique material IDs
  const seenMatIds = new Set();
  for (let i = 0; i < materials.length; i++) {
    let id = materials[i].id;
    if (seenMatIds.has(id)) {
      id = `${id}_${i}`;
      materials[i].id = id;
    }
    seenMatIds.add(id);
  }

  let defaultMaterialIndex = null;
  function getDefaultMaterialIndex() {
    if (defaultMaterialIndex === null) {
      defaultMaterialIndex = materials.length;
      materials.push({
        id: 'gltf_default',
        name: 'gltf_default',
        albedo: [1, 1, 1],
        baseColor: [1, 1, 1],
        baseColorFactor: [1, 1, 1, 1],
        opacity: 1,
        metallic: 0.0,
        metallicFactor: 0.0,
        roughness: 0.5,
        roughnessFactor: 0.5,
        emissive: [0, 0, 0],
        emissiveFactor: [0, 0, 0],
        emissiveIntensity: 1.0,
        alphaMode: 'OPAQUE',
        alphaCutoff: 0.5,
        alphaCutout: 0,
        transparent: false,
        doubleSided: false,
        transmission: 0,
        transmissionFactor: 0,
        ior: 1.5,
        clearcoat: 0,
        clearcoatFactor: 0,
        clearcoatRoughness: 0,
        clearcoatRoughnessFactor: 0,
        layer: 'opaque',
      });
    }
    return defaultMaterialIndex;
  }

  // 4. Parse meshes & primitives
  const meshes = (json.meshes ?? []).map((glMesh, mi) => {
    const meshName = glMesh.name ?? `mesh_${mi}`;
    const defaultWeights = glMesh.weights ? Float32Array.from(glMesh.weights) : null;
    const primitives = [];

    for (let pi = 0; pi < (glMesh.primitives ?? []).length; pi++) {
      const prim = glMesh.primitives[pi];
      const mode = prim.mode ?? PRIMITIVE_MODES.TRIANGLES;
      if (
        mode !== PRIMITIVE_MODES.TRIANGLES &&
        mode !== PRIMITIVE_MODES.TRIANGLE_STRIP &&
        mode !== PRIMITIVE_MODES.TRIANGLE_FAN
      ) {
        continue;
      }

      const attrs = prim.attributes ?? {};
      const dracoExt = prim.extensions?.KHR_draco_mesh_compression ?? null;

      let positions = null;
      let rawIndices = null;
      let normalsIn = null;
      let uvsIn = null;
      let uvs1In = null;
      let tangentsIn = null;
      let jointsIn = null;
      let weightsIn = null;
      let colorsIn = null;

      if (dracoExt) {
        const dracoKey = `${mi}:${pi}`;
        let decoded = opts._predecodedDraco?.get(dracoKey) ?? null;
        if (!decoded && typeof opts.dracoDecoder === 'function') {
          const slice = reader.getBufferViewSlice(dracoExt.bufferView);
          const maybeRes = opts.dracoDecoder(slice.bytes, dracoExt, prim, json);
          if (maybeRes && typeof maybeRes.then === 'function') {
            throw new Error('Async opts.dracoDecoder requires loadGLB() or loadGLTF() (not synchronous parseGLB/parseGLTF)');
          }
          decoded = maybeRes;
        }
        if (!decoded) {
          if (!warnedDraco) {
            console.warn('[Gelatin4/gltf] Skipping primitive using KHR_draco_mesh_compression (pass opts.dracoDecoder to decode).');
            warnedDraco = true;
          }
          continue;
        }
        const da = decoded.attributes ?? decoded;
        positions = toFloat32Attr(da.POSITION ?? decoded.positions);
        if (!positions) continue;
        rawIndices = toUint32Attr(decoded.indices);
        normalsIn = toFloat32Attr(da.NORMAL ?? decoded.normals);
        uvsIn = toFloat32Attr(da.TEXCOORD_0 ?? decoded.uvs);
        uvs1In = toFloat32Attr(da.TEXCOORD_1 ?? decoded.uvs1);
        tangentsIn = toFloat32Attr(da.TANGENT ?? decoded.tangents);
        jointsIn = toUint16Attr(da.JOINTS_0 ?? decoded.joints);
        weightsIn = toFloat32Attr(da.WEIGHTS_0 ?? decoded.weights);
        colorsIn = toFloat32Attr(da.COLOR_0 ?? decoded.colors);
      } else {
        if (attrs.POSITION === undefined) continue;
        positions = reader.readFloat32(attrs.POSITION);
        rawIndices = prim.indices !== undefined ? reader.readUint32(prim.indices) : null;
        if (attrs.NORMAL !== undefined) normalsIn = reader.readFloat32(attrs.NORMAL);
        if (attrs.TEXCOORD_0 !== undefined) uvsIn = reader.readFloat32(attrs.TEXCOORD_0);
        if (attrs.TEXCOORD_1 !== undefined) uvs1In = reader.readFloat32(attrs.TEXCOORD_1);
        if (attrs.TANGENT !== undefined) tangentsIn = reader.readFloat32(attrs.TANGENT);
        if (attrs.JOINTS_0 !== undefined) jointsIn = reader.readUint16(attrs.JOINTS_0);
        if (attrs.WEIGHTS_0 !== undefined) weightsIn = reader.readFloat32(attrs.WEIGHTS_0);
        if (attrs.COLOR_0 !== undefined) colorsIn = reader.readFloat32(attrs.COLOR_0);
      }

      const vertexCount = (positions.length / 3) | 0;
      const indices = convertToTriangleIndices(rawIndices, vertexCount, mode);
      if (!indices) continue;

      const normals = normalsIn ?? computeNormals(positions, indices);
      const bounds = computeBounds(positions);
      const uvs = uvsIn ?? computeTriplanarUVs(positions, normals, bounds);

      let attributes;
      if (computeDerivs && vertexCount > 0 && indices.length >= 3) {
        attributes = computeSurfaceDerivatives(positions, normals, indices);
      } else {
        attributes = new Float32Array(vertexCount * 4);
        for (let v = 0; v < vertexCount; v++) {
          attributes[v * 4] = 0;
          attributes[v * 4 + 1] = 1;
          attributes[v * 4 + 2] = 0;
          attributes[v * 4 + 3] = 1;
        }
      }

      const meshData = {
        name: glMesh.primitives.length > 1 ? `${meshName}_prim${pi}` : meshName,
        positions,
        normals,
        uvs,
        indices,
        attributes,
        bounds,
        vertexCount,
        indexCount: indices.length,
      };

      if (uvs1In) meshData.uvs1 = uvs1In;
      if (tangentsIn) meshData.tangents = tangentsIn;
      if (jointsIn) meshData.joints = jointsIn;
      if (weightsIn) meshData.weights = weightsIn;
      if (colorsIn) meshData.colors = colorsIn;

      // Morph targets: targets[] as { positionDeltas, normalDeltas }
      if (Array.isArray(prim.targets) && prim.targets.length > 0) {
        meshData.targets = prim.targets.map((t) => {
          const targetObj = {
            positionDeltas: t.POSITION !== undefined ? reader.readFloat32(t.POSITION) : null,
            normalDeltas: t.NORMAL !== undefined ? reader.readFloat32(t.NORMAL) : null,
          };
          if (t.TANGENT !== undefined) {
            targetObj.tangentDeltas = reader.readFloat32(t.TANGENT);
          }
          return targetObj;
        });
        if (defaultWeights) meshData.morphWeights = new Float32Array(defaultWeights);
      }

      const materialIndex = prim.material !== undefined ? prim.material : getDefaultMaterialIndex();
      primitives.push({
        primitiveIndex: pi,
        materialIndex,
        mesh: meshData,
      });
    }

    return {
      index: mi,
      name: meshName,
      weights: defaultWeights,
      primitives,
    };
  });

  // 5. Build node hierarchy & world transforms
  const glNodes = json.nodes ?? [];
  const parentOf = new Int32Array(glNodes.length).fill(-1);
  for (let i = 0; i < glNodes.length; i++) {
    const children = glNodes[i].children;
    if (Array.isArray(children)) {
      for (const c of children) {
        if (c >= 0 && c < glNodes.length) parentOf[c] = i;
      }
    }
  }

  const nodes = glNodes.map((glNode, i) => {
    let translation, rotation, scale, localMatrix;
    const hasMatrix = Array.isArray(glNode.matrix) && glNode.matrix.length === 16;
    if (hasMatrix) {
      localMatrix = Float32Array.from(glNode.matrix);
      const dec = decomposeMatrix(localMatrix);
      translation = dec.translation;
      rotation = dec.rotation;
      scale = dec.scale;
    } else {
      translation = glNode.translation ? [glNode.translation[0], glNode.translation[1], glNode.translation[2]] : [0, 0, 0];
      rotation = glNode.rotation ? normalizeQuat(glNode.rotation) : [0, 0, 0, 1];
      scale = glNode.scale ? [glNode.scale[0], glNode.scale[1], glNode.scale[2]] : [1, 1, 1];
      localMatrix = mat4.fromTRS(translation, [0, 0, 0], scale, rotation);
    }

    return {
      index: i,
      name: glNode.name ?? `node_${i}`,
      parent: parentOf[i] >= 0 ? parentOf[i] : null,
      children: Array.isArray(glNode.children) ? [...glNode.children] : [],
      translation,
      rotation,
      scale,
      localMatrix,
      worldMatrix: new Float32Array(16),
      hasMatrix,
      mesh: glNode.mesh ?? null,
      skin: glNode.skin ?? null,
      camera: glNode.camera ?? null,
      weights: glNode.weights ? Float32Array.from(glNode.weights) : null,
      extensions: glNode.extensions ?? null,
      extras: glNode.extras ?? null,
    };
  });

  const visited = new Uint8Array(nodes.length);
  function computeWorldRecursive(nodeIdx, parentWorld) {
    if (nodeIdx < 0 || nodeIdx >= nodes.length || visited[nodeIdx]) return;
    visited[nodeIdx] = 1;
    const node = nodes[nodeIdx];
    if (parentWorld) {
      mat4.multiply(parentWorld, node.localMatrix, node.worldMatrix);
    } else {
      node.worldMatrix.set(node.localMatrix);
    }
    for (const childIdx of node.children) {
      computeWorldRecursive(childIdx, node.worldMatrix);
    }
  }

  for (let i = 0; i < nodes.length; i++) {
    if (nodes[i].parent === null) computeWorldRecursive(i, null);
  }
  // Fallback for any cyclic/orphan nodes
  for (let i = 0; i < nodes.length; i++) {
    if (!visited[i]) computeWorldRecursive(i, null);
  }

  // 6. Parse Skins
  const skins = (json.skins ?? []).map((glSkin, si) => {
    const joints = Array.isArray(glSkin.joints) ? [...glSkin.joints] : [];
    let inverseBindMatrices;
    if (glSkin.inverseBindMatrices !== undefined) {
      inverseBindMatrices = reader.readFloat32(glSkin.inverseBindMatrices);
    } else {
      inverseBindMatrices = new Float32Array(joints.length * 16);
      for (let j = 0; j < joints.length; j++) {
        inverseBindMatrices[j * 16 + 0] = 1;
        inverseBindMatrices[j * 16 + 5] = 1;
        inverseBindMatrices[j * 16 + 10] = 1;
        inverseBindMatrices[j * 16 + 15] = 1;
      }
    }
    return {
      index: si,
      name: glSkin.name ?? `skin_${si}`,
      joints,
      jointNames: joints.map((ni) => nodes[ni]?.name ?? `node_${ni}`),
      skeleton: glSkin.skeleton ?? null,
      inverseBindMatrices,
    };
  });

  // 7. Parse Animations
  const animations = (json.animations ?? []).map((glAnim, ai) => {
    const samplers = glAnim.samplers ?? [];
    const channels = glAnim.channels ?? [];
    const tracks = [];
    let duration = 0;

    for (const ch of channels) {
      if (!ch.target || ch.target.node === undefined || !ch.target.path) continue;
      const sampler = samplers[ch.sampler];
      if (!sampler || sampler.input === undefined || sampler.output === undefined) continue;

      const times = reader.readFloat32(sampler.input);
      const values = reader.readFloat32(sampler.output);
      for (let k = 0; k < times.length; k++) {
        if (times[k] > duration) duration = times[k];
      }

      tracks.push({
        targetNode: ch.target.node,
        targetNodeName: nodes[ch.target.node]?.name ?? `node_${ch.target.node}`,
        path: ch.target.path,
        interpolation: sampler.interpolation ?? 'LINEAR',
        times,
        values,
      });
    }

    return {
      index: ai,
      name: glAnim.name ?? `animation_${ai}`,
      duration,
      tracks,
    };
  });

  // 8. Parse optional KHR_lights_punctual and Cameras
  const punctualDefs = json.extensions?.KHR_lights_punctual?.lights ?? [];
  const cameras = (json.cameras ?? []).map((cam, ci) => ({
    index: ci,
    name: cam.name ?? `camera_${ci}`,
    type: cam.type,
    perspective: cam.perspective ?? null,
    orthographic: cam.orthographic ?? null,
  }));

  // 9. Populate ready-to-render Gelatin scene from active glTF scene roots
  const defaultSceneIdx = json.scene ?? 0;
  const glScenes = Array.isArray(json.scenes) && json.scenes.length > 0
    ? json.scenes
    : [{ name: 'default', nodes: nodes.filter((n) => n.parent === null).map((n) => n.index) }];

  const activeSceneDef = glScenes[defaultSceneIdx] ?? glScenes[0];
  const scene = createCompatibleScene({
    environment: opts.environment ?? { preset: 'studio' },
    materials,
    skins,
    animations,
    textures,
    images,
    nodes,
  });

  const usedObjIds = new Set();
  function allocUniqueId(base) {
    let candidate = base;
    let suffix = 1;
    while (usedObjIds.has(candidate)) {
      candidate = `${base}_${suffix++}`;
    }
    usedObjIds.add(candidate);
    return candidate;
  }

  const processedNodes = new Set();
  function collectSceneNode(nodeIdx) {
    if (nodeIdx < 0 || nodeIdx >= nodes.length || processedNodes.has(nodeIdx)) return;
    processedNodes.add(nodeIdx);
    const node = nodes[nodeIdx];

    // KHR_lights_punctual on node
    const lightRef = node.extensions?.KHR_lights_punctual?.light;
    if (lightRef !== undefined && punctualDefs[lightRef]) {
      const def = punctualDefs[lightRef];
      const wm = node.worldMatrix;
      // glTF lights point down local -Z
      const dir = [-wm[8], -wm[9], -wm[10]];
      const dirLen = Math.hypot(dir[0], dir[1], dir[2]) || 1;
      scene.addLight({
        id: def.name ?? node.name,
        type: def.type ?? 'point',
        color: def.color ? [...def.color] : [1, 1, 1],
        intensity: def.intensity ?? 1.0,
        range: def.range ?? null,
        pos: [wm[12], wm[13], wm[14]],
        direction: [dir[0] / dirLen, dir[1] / dirLen, dir[2] / dirLen],
        spot: def.spot ?? null,
        nodeIndex: nodeIdx,
      });
    }

    // Mesh on node (either EXT_mesh_gpu_instancing scatter OR regular renderable object)
    if (node.mesh !== null && meshes[node.mesh]) {
      const glMesh = meshes[node.mesh];
      const gpuInst = node.extensions?.EXT_mesh_gpu_instancing;

      if (gpuInst && gpuInst.attributes) {
        const instAttrs = gpuInst.attributes;
        const tData = instAttrs.TRANSLATION !== undefined ? reader.readFloat32(instAttrs.TRANSLATION) : null;
        const rData = instAttrs.ROTATION !== undefined ? reader.readFloat32(instAttrs.ROTATION) : null;
        const sData = instAttrs.SCALE !== undefined ? reader.readFloat32(instAttrs.SCALE) : null;

        const instCount = tData
          ? (tData.length / 3) | 0
          : rData
            ? (rData.length / 4) | 0
            : sData
              ? (sData.length / 3) | 0
              : 0;

        if (instCount > 0) {
          const hasNodeTransform = !isNearIdentityMatrix(node.worldMatrix);
          const worldTranslations = new Float32Array(instCount * 3);
          const worldRotations = new Float32Array(instCount * 4);
          const worldScales = new Float32Array(instCount * 3);
          const tmpLocal = new Float32Array(16);
          const tmpWorld = new Float32Array(16);

          for (let pi = 0; pi < glMesh.primitives.length; pi++) {
            const prim = glMesh.primitives[pi];
            const records = new Array(instCount);

            for (let k = 0; k < instCount; k++) {
              let pos = tData ? [tData[k * 3], tData[k * 3 + 1], tData[k * 3 + 2]] : [0, 0, 0];
              let quat = rData ? normalizeQuat([rData[k * 4], rData[k * 4 + 1], rData[k * 4 + 2], rData[k * 4 + 3]]) : [0, 0, 0, 1];
              let scl = sData ? [sData[k * 3], sData[k * 3 + 1], sData[k * 3 + 2]] : [1, 1, 1];

              if (hasNodeTransform) {
                mat4.fromTRS(pos, [0, 0, 0], scl, quat, tmpLocal);
                mat4.multiply(node.worldMatrix, tmpLocal, tmpWorld);
                const dec = decomposeMatrix(tmpWorld);
                pos = dec.translation;
                quat = dec.rotation;
                scl = dec.scale;
              }

              if (pi === 0) {
                worldTranslations[k * 3] = pos[0];
                worldTranslations[k * 3 + 1] = pos[1];
                worldTranslations[k * 3 + 2] = pos[2];
                worldRotations[k * 4] = quat[0];
                worldRotations[k * 4 + 1] = quat[1];
                worldRotations[k * 4 + 2] = quat[2];
                worldRotations[k * 4 + 3] = quat[3];
                worldScales[k * 3] = scl[0];
                worldScales[k * 3 + 1] = scl[1];
                worldScales[k * 3 + 2] = scl[2];
              }

              records[k] = {
                pos,
                quat,
                scale: (Math.abs(scl[0]) + Math.abs(scl[1]) + Math.abs(scl[2])) / 3,
                materialId: prim.materialIndex,
                archetypeId: pi,
                seed: k & 0xffff,
              };
            }

            const compact32 = packCompactScatter(records);
            const scatterId = allocUniqueId(
              glMesh.primitives.length > 1 ? `${node.name}_scatter_${pi}` : `${node.name}_scatter`,
            );
            scene.addScatter(scatterId, prim.mesh, prim.materialIndex, compact32, instCount, {
              nodeIndex: nodeIdx,
              instanceTransforms: {
                translations: worldTranslations,
                rotations: worldRotations,
                scales: worldScales,
              },
            });
          }
        }
      } else {
        const worldDec = decomposeMatrix(node.worldMatrix);
        const worldRot = quatToEuler(worldDec.rotation);

        for (let pi = 0; pi < glMesh.primitives.length; pi++) {
          const prim = glMesh.primitives[pi];
          const baseName = glMesh.primitives.length > 1 ? `${node.name}_p${pi}` : node.name;
          const objId = allocUniqueId(baseName);
          const entry = scene.add(objId, prim.mesh, prim.materialIndex, {
            name: baseName,
            pos: worldDec.translation,
            rot: worldRot,
            scale: worldDec.scale,
            quat: worldDec.rotation,
            matrix: new Float32Array(node.worldMatrix),
            nodeIndex: nodeIdx,
            meshIndex: node.mesh,
            primitiveIndex: prim.primitiveIndex,
            skinIndex: node.skin,
          });
          if (node.weights) entry.morphWeights = new Float32Array(node.weights);
          else if (prim.mesh.morphWeights) entry.morphWeights = new Float32Array(prim.mesh.morphWeights);
        }
      }
    }

    for (const childIdx of node.children) {
      collectSceneNode(childIdx);
    }
  }

  for (const rootIdx of (activeSceneDef?.nodes ?? [])) {
    collectSceneNode(rootIdx);
  }

  return {
    asset: json.asset ?? { version: '2.0' },
    scene,
    objects: scene.objects,
    meshes,
    materials: scene.materials,
    nodes,
    skins,
    animations,
    textures,
    images,
    scatterLayers: scene.scatterLayers,
    lights: scene.lights,
    cameras,
    extensionsUsed,
    extensionsRequired,
    json,
  };
}

function extractGLB(input) {
  const bytes = toUint8View(input);
  if (bytes.byteLength < 12) {
    throw new Error(`Invalid GLB: buffer too short (${bytes.byteLength} bytes, minimum 12)`);
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== GLB_MAGIC) {
    throw new Error(`Invalid GLB magic: 0x${magic.toString(16).padStart(8, '0')} (expected 0x46546c67)`);
  }
  const version = dv.getUint32(4, true);
  if (version !== GLB_VERSION) {
    throw new Error(`Unsupported GLB version: ${version} (expected 2)`);
  }
  const declaredLength = dv.getUint32(8, true);
  if (declaredLength < 12 || declaredLength > bytes.byteLength) {
    throw new Error(`Invalid GLB declared length: ${declaredLength} (buffer has ${bytes.byteLength} bytes)`);
  }

  let json = null;
  const binChunks = [];
  let offset = 12;
  let chunkIndex = 0;

  while (offset + 8 <= declaredLength) {
    const chunkLength = dv.getUint32(offset, true);
    const chunkType = dv.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkLength;

    if (dataEnd > declaredLength) {
      throw new Error(`Truncated GLB chunk[${chunkIndex}] (ends at ${dataEnd}, file length ${declaredLength})`);
    }

    if (chunkIndex === 0) {
      if (chunkType !== GLB_CHUNK_JSON) {
        throw new Error(`First GLB chunk must be JSON (0x4e4f534a), got 0x${chunkType.toString(16)}`);
      }
      const jsonText = textDecoder.decode(bytes.subarray(dataStart, dataEnd));
      json = JSON.parse(jsonText);
    } else if (chunkType === GLB_CHUNK_BIN) {
      binChunks.push(bytes.subarray(dataStart, dataEnd));
    }
    // Unknown chunks are safely ignored per glTF 2.0 spec

    offset = dataEnd;
    chunkIndex++;
  }

  if (!json) {
    throw new Error('Invalid GLB: missing JSON chunk');
  }

  return { json, binChunks };
}

function gltfNeedsAsyncDecode(json, assetOrNull, opts) {
  if (typeof opts.dracoDecoder === 'function') {
    for (const m of (json.meshes ?? [])) {
      for (const p of (m.primitives ?? [])) {
        if (p.extensions?.KHR_draco_mesh_compression) return true;
      }
    }
  }
  if (assetOrNull) {
    for (const img of assetOrNull.images) {
      if (!img.rgba && img.ktx2) {
        if (img.ktx2.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB) return true;
        if (img.ktx2.needsTranscoder && typeof opts.ktx2Transcoder === 'function') return true;
      }
    }
  }
  return false;
}

async function decodeAsyncKtx2Images(asset, opts) {
  for (const img of asset.images) {
    if (!img.bytes || img.rgba || !img.ktx2) continue;
    const needZlib = img.ktx2.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB;
    const needTranscode = img.ktx2.needsTranscoder && typeof opts.ktx2Transcoder === 'function';
    if (!needZlib && !needTranscode) continue;

    const decoded = await parseKTX2(img.bytes, opts);
    img.width = decoded.width;
    img.height = decoded.height;
    img.srgb = decoded.srgb;
    img.ktx2 = decoded;
    if (decoded.rgba) img.rgba = decoded.rgba;

    for (const tex of asset.textures) {
      if (tex.imageIndex === img.index) {
        tex.width = img.width;
        tex.height = img.height;
        tex.srgb = img.srgb;
        tex.ktx2 = img.ktx2;
        if (img.rgba) tex.rgba = img.rgba;
      }
    }
  }
  return asset;
}

/**
 * Asynchronously parse a glTF 2.0 JSON document + binary buffers, supporting async
 * KTX2 Zlib inflation, optional `opts.ktx2Transcoder` (BasisLZ/UASTC), and optional
 * `opts.dracoDecoder` (`KHR_draco_mesh_compression`) in addition to `EXT_meshopt_compression`
 * and `KHR_mesh_quantization`.
 *
 * @param {object} json
 * @param {Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView} [binBuffers=[]]
 * @param {object} [opts={}]
 */
export async function loadGLTF(json, binBuffers = [], opts = {}) {
  let parseOpts = opts;
  if (typeof opts.dracoDecoder === 'function') {
    const resolvedBuffers = resolveGltfBuffers(json, binBuffers, opts);
    const reader = createAccessorReader(json, resolvedBuffers);
    const predecoded = new Map();
    const glMeshes = json.meshes ?? [];
    for (let mi = 0; mi < glMeshes.length; mi++) {
      const prims = glMeshes[mi]?.primitives ?? [];
      for (let pi = 0; pi < prims.length; pi++) {
        const prim = prims[pi];
        const dracoExt = prim?.extensions?.KHR_draco_mesh_compression;
        if (!dracoExt) continue;
        const slice = reader.getBufferViewSlice(dracoExt.bufferView);
        const decoded = await opts.dracoDecoder(slice.bytes, dracoExt, prim, json);
        if (decoded) predecoded.set(`${mi}:${pi}`, decoded);
      }
    }
    if (predecoded.size > 0) {
      parseOpts = { ...opts, _predecodedDraco: predecoded };
    }
  }

  const asset = parseGLTF(json, binBuffers, parseOpts);
  return decodeAsyncKtx2Images(asset, opts);
}

/**
 * Synchronously parse a GLB 2.0 binary container from an ArrayBuffer or ArrayBufferView.
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @param {object} [opts={}]
 */
export function parseGLB(input, opts = {}) {
  const { json, binChunks } = extractGLB(input);
  return parseGLTF(json, binChunks, opts);
}

/**
 * Load a GLB 2.0 binary asset from an ArrayBuffer, ArrayBufferView (Uint8Array),
 * file path string, or URL.
 *
 * - For binary inputs (ArrayBuffer / ArrayBufferView): parses synchronously when no async
 *   KTX2 Zlib/transcoder or async Draco decoder is required (always works with `await`).
 * - For string / URL / Blob / Response inputs (or async KTX2/Draco): returns a Promise.
 *
 * @param {ArrayBuffer | ArrayBufferView | string | URL | Blob | Response} input
 * @param {object} [opts={}]
 */
export function loadGLB(input, opts = {}) {
  if (input && typeof input.then === 'function') {
    return input.then((resolved) => loadGLB(resolved, opts));
  }
  if (input instanceof ArrayBuffer || ArrayBuffer.isView(input)) {
    const { json, binChunks } = extractGLB(input);
    if (gltfNeedsAsyncDecode(json, null, opts)) {
      return loadGLTF(json, binChunks, opts);
    }
    const asset = parseGLTF(json, binChunks, opts);
    if (gltfNeedsAsyncDecode(json, asset, opts)) {
      return decodeAsyncKtx2Images(asset, opts);
    }
    return asset;
  }

  return (async () => {
    let rawBin;
    if (typeof Blob !== 'undefined' && input instanceof Blob) {
      rawBin = await input.arrayBuffer();
    } else if (typeof Response !== 'undefined' && input instanceof Response) {
      if (!input.ok) throw new Error(`Failed to load GLB (${input.status} ${input.statusText})`);
      rawBin = await input.arrayBuffer();
    } else if (typeof input === 'string' || input instanceof URL) {
      const str = input instanceof URL ? input.href : input;

      if (str.startsWith('data:')) {
        rawBin = decodeDataUri(str).bytes;
      } else {
        const isHttpLike = /^(https?:|blob:)/i.test(str);
        if (!isHttpLike && isNodeRuntime()) {
          // Dynamic specifier prevents browser bundlers from resolving Node builtins statically.
          const fsSpec = 'node:fs/promises';
          const urlSpec = 'node:url';
          const { readFile } = await import(/* @vite-ignore */ fsSpec);
          let filePath = input;
          if (input instanceof URL || str.startsWith('file:')) {
            const { fileURLToPath } = await import(/* @vite-ignore */ urlSpec);
            filePath = fileURLToPath(input instanceof URL ? input : new URL(str));
          }
          rawBin = await readFile(filePath);
        } else if (typeof fetch === 'function') {
          const res = await fetch(input);
          if (!res.ok) throw new Error(`Failed to fetch GLB "${str}" (${res.status})`);
          rawBin = await res.arrayBuffer();
        } else {
          throw new Error(`Cannot load GLB from "${str}" in this runtime`);
        }
      }
    } else {
      throw new TypeError('loadGLB expects ArrayBuffer, ArrayBufferView, file path string, URL, Blob, or Response');
    }

    const { json, binChunks } = extractGLB(rawBin);
    return loadGLTF(json, binChunks, opts);
  })();
}

// ============================================================================
// glTF 2.0 / GLB Binary Exporter: exportGLB
// ============================================================================

class BinaryBufferBuilder {
  constructor() {
    this.chunks = [];
    this.byteLength = 0;
    this.bufferViews = [];
    this.accessors = [];
  }

  align(alignment = 4) {
    const rem = this.byteLength % alignment;
    if (rem !== 0) {
      const pad = alignment - rem;
      this.chunks.push(new Uint8Array(pad));
      this.byteLength += pad;
    }
  }

  appendRawBytes(u8, alignment = 4) {
    this.align(alignment);
    const byteOffset = this.byteLength;
    const copy = new Uint8Array(u8.byteLength);
    copy.set(u8);
    this.chunks.push(copy);
    this.byteLength += copy.byteLength;
    return { byteOffset, byteLength: copy.byteLength };
  }

  appendTypedArray(typedArray, alignment = 4) {
    this.align(alignment);
    const byteOffset = this.byteLength;
    const byteLength = typedArray.byteLength;
    let bytes;
    if (IS_LITTLE_ENDIAN) {
      bytes = new Uint8Array(byteLength);
      bytes.set(new Uint8Array(typedArray.buffer, typedArray.byteOffset, byteLength));
    } else {
      bytes = new Uint8Array(byteLength);
      const dv = new DataView(bytes.buffer);
      const bpe = typedArray.BYTES_PER_ELEMENT;
      for (let i = 0; i < typedArray.length; i++) {
        const o = i * bpe;
        if (typedArray instanceof Float32Array) dv.setFloat32(o, typedArray[i], true);
        else if (typedArray instanceof Uint32Array) dv.setUint32(o, typedArray[i], true);
        else if (typedArray instanceof Uint16Array) dv.setUint16(o, typedArray[i], true);
        else if (typedArray instanceof Int16Array) dv.setInt16(o, typedArray[i], true);
        else if (typedArray instanceof Int8Array) dv.setInt8(o, typedArray[i]);
        else dv.setUint8(o, typedArray[i]);
      }
    }
    this.chunks.push(bytes);
    this.byteLength += byteLength;
    return { byteOffset, byteLength };
  }

  addBufferViewFromBytes(u8, { target = undefined, name = undefined, align = 4 } = {}) {
    const { byteOffset, byteLength } = this.appendRawBytes(u8, align);
    const bv = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    if (name) bv.name = name;
    const idx = this.bufferViews.length;
    this.bufferViews.push(bv);
    return idx;
  }

  addAccessor(typedArray, {
    componentType,
    type,
    target = undefined,
    normalized = false,
    includeMinMax = false,
    name = undefined,
  }) {
    const numComps = TYPE_COMPONENTS[type];
    const count = Math.floor(typedArray.length / numComps);
    const { byteOffset, byteLength } = this.appendTypedArray(typedArray, 4);

    const bv = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    const bvIdx = this.bufferViews.length;
    this.bufferViews.push(bv);

    const acc = {
      bufferView: bvIdx,
      componentType,
      count,
      type,
    };
    if (normalized) acc.normalized = true;
    if (name) acc.name = name;

    if (includeMinMax && count > 0) {
      const min = new Array(numComps).fill(Infinity);
      const max = new Array(numComps).fill(-Infinity);
      for (let i = 0; i < count; i++) {
        const base = i * numComps;
        for (let c = 0; c < numComps; c++) {
          const v = typedArray[base + c];
          if (v < min[c]) min[c] = v;
          if (v > max[c]) max[c] = v;
        }
      }
      acc.min = min;
      acc.max = max;
    }

    const idx = this.accessors.length;
    this.accessors.push(acc);
    return idx;
  }

  finalize() {
    this.align(4);
    const out = new Uint8Array(this.byteLength);
    let off = 0;
    for (const chunk of this.chunks) {
      out.set(chunk, off);
      off += chunk.byteLength;
    }
    return out;
  }
}

function flattenInverseBindMatrices(ibmInput, jointCount) {
  if (!ibmInput) return null;
  if (ibmInput instanceof Float32Array) return ibmInput;
  if (Array.isArray(ibmInput)) {
    if (ibmInput.length > 0 && (Array.isArray(ibmInput[0]) || ArrayBuffer.isView(ibmInput[0]))) {
      const out = new Float32Array(ibmInput.length * 16);
      for (let i = 0; i < ibmInput.length; i++) {
        out.set(ibmInput[i], i * 16);
      }
      return out;
    }
    return Float32Array.from(ibmInput);
  }
  if (ArrayBuffer.isView(ibmInput)) {
    return new Float32Array(ibmInput);
  }
  if (jointCount > 0) {
    const out = new Float32Array(jointCount * 16);
    for (let j = 0; j < jointCount; j++) {
      out[j * 16] = out[j * 16 + 5] = out[j * 16 + 10] = out[j * 16 + 15] = 1;
    }
    return out;
  }
  return null;
}

function writeTransformToGltfNode(glNode, { pos, rot, quat, scale, matrix }, forceTRS = false) {
  let t = pos ? [pos[0], pos[1], pos[2]] : null;
  let r = quat ? normalizeQuat(quat) : (rot ? normalizeQuat(eulerToQuat(rot[0], rot[1], rot[2])) : null);
  let s = scale ? [scale[0], scale[1], scale[2]] : null;

  if (matrix) {
    const trsMat = mat4.fromTRS(t ?? [0, 0, 0], [0, 0, 0], s ?? [1, 1, 1], r ?? [0, 0, 0, 1]);
    if (!t && !r && !s || !matricesClose(matrix, trsMat, 1e-4)) {
      const dec = decomposeMatrix(matrix);
      const recon = mat4.fromTRS(dec.translation, [0, 0, 0], dec.scale, dec.rotation);
      if (!forceTRS && !matricesClose(matrix, recon, 1e-4)) {
        if (!isNearIdentityMatrix(matrix)) {
          glNode.matrix = Array.from(matrix);
        }
        return;
      }
      t = dec.translation;
      r = dec.rotation;
      s = dec.scale;
    }
  }

  if (t && !isNearVec3(t, 0, 0, 0)) glNode.translation = [t[0], t[1], t[2]];
  if (r && !isNearIdentityQuat(r)) glNode.rotation = [r[0], r[1], r[2], r[3]];
  if (s && !isNearVec3(s, 1, 1, 1)) glNode.scale = [s[0], s[1], s[2]];
}

/**
 * Export a Gelatin 4 scene (from `createScene` or `loadGLB`) OR `{ objects, materials, skins, animations }`
 * into a spec-compliant, 4-byte-aligned GLB 2.0 binary `Uint8Array`.
 *
 * @param {object} sceneOrAsset
 * @param {object} [opts={}]
 * @returns {Uint8Array}
 */
export function exportGLB(sceneOrAsset, opts = {}) {
  if (!sceneOrAsset || typeof sceneOrAsset !== 'object') {
    throw new TypeError('exportGLB requires a Gelatin scene or asset descriptor');
  }

  // Unwrap loadGLB() result or accept bare mesh / scene descriptor
  const src = sceneOrAsset.scene && Array.isArray(sceneOrAsset.scene.objects)
    ? sceneOrAsset.scene
    : sceneOrAsset;

  const isBareMesh = Boolean(src.positions && !Array.isArray(src.objects));
  const inputObjects = isBareMesh
    ? [{ id: src.name ?? 'mesh_0', mesh: src, materialIndex: 0 }]
    : (src.objects ?? []);
  const inputMaterials = Array.isArray(src.materials) ? [...src.materials] : [];
  const inputSkins = Array.isArray(src.skins) ? [...src.skins] : (Array.isArray(sceneOrAsset.skins) ? [...sceneOrAsset.skins] : []);
  const inputAnimations = Array.isArray(src.animations) ? [...src.animations] : (Array.isArray(sceneOrAsset.animations) ? [...sceneOrAsset.animations] : []);
  const inputTextures = Array.isArray(src.textures) ? [...src.textures] : (Array.isArray(sceneOrAsset.textures) ? [...sceneOrAsset.textures] : []);
  const inputNodes = Array.isArray(src.nodes) ? src.nodes : (Array.isArray(sceneOrAsset.nodes) ? sceneOrAsset.nodes : null);
  const inputScatter = Array.isArray(src.scatterLayers) ? src.scatterLayers : (Array.isArray(src.scatters) ? src.scatters : []);
  const inputLights = Array.isArray(src.lights) ? src.lights : [];

  const builder = new BinaryBufferBuilder();
  const extensionsUsed = new Set();

  // 1. Export embedded textures & images
  const glImages = [];
  const glTextures = [];
  const glSamplers = [];
  const imageBytesCache = new Map();
  const textureIndexRemap = new Map();

  for (let i = 0; i < inputTextures.length; i++) {
    const tex = inputTextures[i];
    if (!tex || !tex.bytes) continue;
    const rawBytes = toUint8View(tex.bytes);
    const isKtx2Img = tex.mimeType === 'image/ktx2' || isKTX2(rawBytes);
    let imgIdx = imageBytesCache.get(tex.bytes);
    if (imgIdx === undefined) {
      const bvIdx = builder.addBufferViewFromBytes(rawBytes, { align: 4 });
      imgIdx = glImages.length;
      const imgEntry = {
        bufferView: bvIdx,
        mimeType: isKtx2Img ? 'image/ktx2' : (tex.mimeType ?? 'image/png'),
      };
      if (tex.name) imgEntry.name = tex.name;
      glImages.push(imgEntry);
      imageBytesCache.set(tex.bytes, imgIdx);
    }

    const texEntry = isKtx2Img
      ? { extensions: { KHR_texture_basisu: { source: imgIdx } } }
      : { source: imgIdx };
    if (isKtx2Img) extensionsUsed.add('KHR_texture_basisu');
    if (tex.name) texEntry.name = tex.name;
    if (tex.sampler && typeof tex.sampler === 'object') {
      const sIdx = glSamplers.length;
      glSamplers.push({ ...tex.sampler });
      texEntry.sampler = sIdx;
    }
    const newTexIdx = glTextures.length;
    glTextures.push(texEntry);
    textureIndexRemap.set(i, newTexIdx);
  }

  // 2. Collect & export materials (including inline object materials not in inputMaterials)
  const materialMap = new Map();
  const allMaterials = [];

  function registerMaterial(matObj) {
    if (!matObj || typeof matObj !== 'object') {
      if (allMaterials.length === 0) {
        allMaterials.push({ name: 'default', albedo: [0.8, 0.8, 0.8], metallic: 0, roughness: 0.5 });
      }
      return 0;
    }
    if (materialMap.has(matObj)) return materialMap.get(matObj);
    const idx = allMaterials.length;
    allMaterials.push(matObj);
    materialMap.set(matObj, idx);
    return idx;
  }

  for (const m of inputMaterials) registerMaterial(m);

  function resolveObjectMaterialIndex(obj) {
    if (typeof obj.materialIndex === 'number' && obj.materialIndex >= 0 && obj.materialIndex < allMaterials.length) {
      return obj.materialIndex;
    }
    if (typeof obj.material === 'number' && obj.material >= 0 && obj.material < allMaterials.length) {
      return obj.material;
    }
    if (obj.material && typeof obj.material === 'object') {
      return registerMaterial(obj.material);
    }
    return registerMaterial(null);
  }

  // Ensure every object & scatter material is registered before exporting glMaterials
  const objectMatIndices = inputObjects.map(resolveObjectMaterialIndex);
  const scatterMatIndices = inputScatter.map(resolveObjectMaterialIndex);

  const glMaterials = allMaterials.map((m, i) => {
    let baseColorFactor;
    if (Array.isArray(m.baseColorFactor) && m.baseColorFactor.length >= 4) {
      baseColorFactor = [
        Number(m.baseColorFactor[0]),
        Number(m.baseColorFactor[1]),
        Number(m.baseColorFactor[2]),
        Number(m.baseColorFactor[3]),
      ];
    } else {
      const rgb = parseLinearRGB(m.albedo ?? m.baseColor ?? m.color, [1, 1, 1]);
      const alpha = m.opacity ?? m.alpha ?? 1.0;
      baseColorFactor = [rgb[0], rgb[1], rgb[2], clamp01(alpha)];
    }

    const metallicFactor = clamp01(m.metallicFactor ?? m.metallic ?? m.metalness ?? 0.0);
    const roughnessFactor = clamp01(m.roughnessFactor ?? m.roughness ?? 0.5);

    const pbr = {
      baseColorFactor,
      metallicFactor,
      roughnessFactor,
    };

    const remapTexInfo = (ref, extraKeys = []) => {
      if (!ref || ref.index === undefined) return null;
      const mapped = textureIndexRemap.get(ref.index);
      if (mapped === undefined) return null;
      const out = { index: mapped };
      if (ref.texCoord) out.texCoord = ref.texCoord;
      for (const k of extraKeys) {
        if (ref[k] !== undefined) out[k] = ref[k];
      }
      return out;
    };

    const bcTex = remapTexInfo(m.baseColorTexture);
    if (bcTex) pbr.baseColorTexture = bcTex;
    const mrTex = remapTexInfo(m.metallicRoughnessTexture);
    if (mrTex) pbr.metallicRoughnessTexture = mrTex;

    const glMat = {
      name: m.name ?? m.id ?? `material_${i}`,
      pbrMetallicRoughness: pbr,
    };

    const nrmTex = remapTexInfo(m.normalTexture, ['scale']);
    if (nrmTex) glMat.normalTexture = nrmTex;
    const occTex = remapTexInfo(m.occlusionTexture, ['strength']);
    if (occTex) glMat.occlusionTexture = occTex;
    const emTex = remapTexInfo(m.emissiveTexture);
    if (emTex) glMat.emissiveTexture = emTex;

    const matExtensions = {};

    // Emissive factor (+ KHR_materials_emissive_strength if HDR > 1)
    const emRgb = parseLinearRGB(m.emissiveFactor ?? m.emissive, [0, 0, 0]);
    const emInt = m.emissiveIntensity ?? m.emissiveStrength ?? 1.0;
    const emScaled = [emRgb[0] * emInt, emRgb[1] * emInt, emRgb[2] * emInt];
    const maxEm = Math.max(emScaled[0], emScaled[1], emScaled[2]);
    if (maxEm > 1e-6) {
      if (maxEm > 1.0001) {
        glMat.emissiveFactor = [emScaled[0] / maxEm, emScaled[1] / maxEm, emScaled[2] / maxEm];
        matExtensions.KHR_materials_emissive_strength = { emissiveStrength: maxEm };
        extensionsUsed.add('KHR_materials_emissive_strength');
      } else {
        glMat.emissiveFactor = emScaled;
      }
    }

    // Alpha mode & cutoff
    const alphaMode = m.alphaMode
      ?? (((m.alphaCutout ?? 0) > 0 || m.layer === 'cutout') ? 'MASK'
      : (m.transparent || m.layer === 'wboit' || baseColorFactor[3] < 0.999) ? 'BLEND'
      : 'OPAQUE');

    if (alphaMode !== 'OPAQUE') {
      glMat.alphaMode = alphaMode;
      if (alphaMode === 'MASK') {
        glMat.alphaCutoff = clamp01(m.alphaCutoff ?? m.alphaCutout ?? 0.5);
      }
    }

    if (m.doubleSided) glMat.doubleSided = true;

    // KHR_materials_transmission
    const transmission = clamp01(m.transmissionFactor ?? m.transmission ?? 0.0);
    if (transmission > 0) {
      const trExt = { transmissionFactor: transmission };
      const trTex = remapTexInfo(m.transmissionTexture);
      if (trTex) trExt.transmissionTexture = trTex;
      matExtensions.KHR_materials_transmission = trExt;
      extensionsUsed.add('KHR_materials_transmission');
    }

    // KHR_materials_ior
    const ior = m.ior;
    if (typeof ior === 'number' && Number.isFinite(ior) && Math.abs(ior - 1.5) > 1e-5) {
      matExtensions.KHR_materials_ior = { ior };
      extensionsUsed.add('KHR_materials_ior');
    }

    // KHR_materials_clearcoat
    const clearcoat = clamp01(m.clearcoatFactor ?? m.clearcoat ?? 0.0);
    if (clearcoat > 0) {
      const ccExt = {
        clearcoatFactor: clearcoat,
        clearcoatRoughnessFactor: clamp01(m.clearcoatRoughnessFactor ?? m.clearcoatRoughness ?? 0.0),
      };
      const ccTex = remapTexInfo(m.clearcoatTexture);
      if (ccTex) ccExt.clearcoatTexture = ccTex;
      const ccRoughTex = remapTexInfo(m.clearcoatRoughnessTexture);
      if (ccRoughTex) ccExt.clearcoatRoughnessTexture = ccRoughTex;
      const ccNrmTex = remapTexInfo(m.clearcoatNormalTexture, ['scale']);
      if (ccNrmTex) ccExt.clearcoatNormalTexture = ccNrmTex;
      matExtensions.KHR_materials_clearcoat = ccExt;
      extensionsUsed.add('KHR_materials_clearcoat');
    }

    if (m.unlit) {
      matExtensions.KHR_materials_unlit = {};
      extensionsUsed.add('KHR_materials_unlit');
    }

    if (Object.keys(matExtensions).length > 0) {
      glMat.extensions = matExtensions;
    }
    return glMat;
  });

  // 3. Mesh primitive accessor packer (caches geometry accessors per mesh instance)
  const meshAccessorsCache = new Map();

  function buildPrimitiveFromMesh(mesh, materialIndex) {
    let cached = meshAccessorsCache.get(mesh);
    if (!cached) {
      const pos = mesh.positions instanceof Float32Array ? mesh.positions : new Float32Array(mesh.positions);
      const vertexCount = (pos.length / 3) | 0;
      const attributes = {};

      attributes.POSITION = builder.addAccessor(pos, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'VEC3',
        target: TARGET_ARRAY_BUFFER,
        includeMinMax: true,
      });

      if (mesh.normals && mesh.normals.length >= vertexCount * 3) {
        const nrm = mesh.normals instanceof Float32Array ? mesh.normals : new Float32Array(mesh.normals);
        attributes.NORMAL = builder.addAccessor(nrm, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC3',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.uvs && mesh.uvs.length >= vertexCount * 2) {
        const uv = mesh.uvs instanceof Float32Array ? mesh.uvs : new Float32Array(mesh.uvs);
        attributes.TEXCOORD_0 = builder.addAccessor(uv, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC2',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.uvs1 && mesh.uvs1.length >= vertexCount * 2) {
        const uv1 = mesh.uvs1 instanceof Float32Array ? mesh.uvs1 : new Float32Array(mesh.uvs1);
        attributes.TEXCOORD_1 = builder.addAccessor(uv1, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC2',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.tangents && mesh.tangents.length >= vertexCount * 4) {
        const tan = mesh.tangents instanceof Float32Array ? mesh.tangents : new Float32Array(mesh.tangents);
        attributes.TANGENT = builder.addAccessor(tan, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC4',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.colors && mesh.colors.length >= vertexCount * 3) {
        const col = mesh.colors instanceof Float32Array ? mesh.colors : new Float32Array(mesh.colors);
        const colType = col.length >= vertexCount * 4 ? 'VEC4' : 'VEC3';
        attributes.COLOR_0 = builder.addAccessor(col, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: colType,
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.joints && mesh.joints.length >= vertexCount * 4) {
        const jnt = mesh.joints instanceof Uint16Array ? mesh.joints : Uint16Array.from(mesh.joints);
        attributes.JOINTS_0 = builder.addAccessor(jnt, {
          componentType: COMPONENT_TYPES.UNSIGNED_SHORT,
          type: 'VEC4',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.weights && mesh.weights.length >= vertexCount * 4) {
        const wgt = mesh.weights instanceof Float32Array ? mesh.weights : new Float32Array(mesh.weights);
        attributes.WEIGHTS_0 = builder.addAccessor(wgt, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC4',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      let indicesAccessor;
      if (mesh.indices && mesh.indices.length > 0) {
        let maxIdx = 0;
        for (let k = 0; k < mesh.indices.length; k++) {
          if (mesh.indices[k] > maxIdx) maxIdx = mesh.indices[k];
        }
        // Per glTF 2.0 spec, 0xFFFF (65535) is reserved as primitive restart in UNSIGNED_SHORT
        if (maxIdx < 65535) {
          const idx16 = mesh.indices instanceof Uint16Array ? mesh.indices : Uint16Array.from(mesh.indices);
          indicesAccessor = builder.addAccessor(idx16, {
            componentType: COMPONENT_TYPES.UNSIGNED_SHORT,
            type: 'SCALAR',
            target: TARGET_ELEMENT_ARRAY_BUFFER,
          });
        } else {
          const idx32 = mesh.indices instanceof Uint32Array ? mesh.indices : Uint32Array.from(mesh.indices);
          indicesAccessor = builder.addAccessor(idx32, {
            componentType: COMPONENT_TYPES.UNSIGNED_INT,
            type: 'SCALAR',
            target: TARGET_ELEMENT_ARRAY_BUFFER,
          });
        }
      }

      let targets = null;
      if (Array.isArray(mesh.targets) && mesh.targets.length > 0) {
        targets = mesh.targets.map((t) => {
          const gt = {};
          if (t.positionDeltas) {
            const pd = t.positionDeltas instanceof Float32Array ? t.positionDeltas : new Float32Array(t.positionDeltas);
            gt.POSITION = builder.addAccessor(pd, {
              componentType: COMPONENT_TYPES.FLOAT,
              type: 'VEC3',
              target: TARGET_ARRAY_BUFFER,
              includeMinMax: true,
            });
          }
          if (t.normalDeltas) {
            const nd = t.normalDeltas instanceof Float32Array ? t.normalDeltas : new Float32Array(t.normalDeltas);
            gt.NORMAL = builder.addAccessor(nd, {
              componentType: COMPONENT_TYPES.FLOAT,
              type: 'VEC3',
              target: TARGET_ARRAY_BUFFER,
            });
          }
          if (t.tangentDeltas) {
            const td = t.tangentDeltas instanceof Float32Array ? t.tangentDeltas : new Float32Array(t.tangentDeltas);
            gt.TANGENT = builder.addAccessor(td, {
              componentType: COMPONENT_TYPES.FLOAT,
              type: 'VEC3',
              target: TARGET_ARRAY_BUFFER,
            });
          }
          return gt;
        });
      }

      cached = { attributes, indicesAccessor, targets };
      meshAccessorsCache.set(mesh, cached);
    }

    const prim = {
      attributes: { ...cached.attributes },
      mode: PRIMITIVE_MODES.TRIANGLES,
    };
    if (cached.indicesAccessor !== undefined) prim.indices = cached.indicesAccessor;
    if (materialIndex !== undefined && materialIndex !== null) prim.material = materialIndex;
    if (cached.targets) prim.targets = cached.targets;
    return prim;
  }

  // 4. Determine which node indices are targeted by animations (must use TRS, never `matrix`)
  const animatedNodeSet = new Set();
  for (const anim of inputAnimations) {
    for (const track of (anim.tracks ?? [])) {
      const tRef = track.targetNode ?? track.target;
      if (typeof tRef === 'number') animatedNodeSet.add(tRef);
    }
  }

  // 5. Build glTF Meshes & Nodes
  const glMeshes = [];
  const glNodes = [];
  const nodeNameToIndex = new Map();

  if (inputNodes && inputNodes.length > 0) {
    // Preserve exact node hierarchy & indices (crucial for skins & animation targetNode round-tripping!)
    const objectsByNode = new Map();
    const unattachedObjects = [];
    for (let i = 0; i < inputObjects.length; i++) {
      const obj = inputObjects[i];
      if (!obj || !obj.mesh) continue;
      if (typeof obj.nodeIndex === 'number' && obj.nodeIndex >= 0 && obj.nodeIndex < inputNodes.length) {
        if (!objectsByNode.has(obj.nodeIndex)) objectsByNode.set(obj.nodeIndex, []);
        objectsByNode.get(obj.nodeIndex).push({ obj, matIdx: objectMatIndices[i] });
      } else {
        unattachedObjects.push({ obj, matIdx: objectMatIndices[i] });
      }
    }

    for (let i = 0; i < inputNodes.length; i++) {
      const n = inputNodes[i];
      const glNode = {};
      if (n.name) {
        glNode.name = n.name;
        if (!nodeNameToIndex.has(n.name)) nodeNameToIndex.set(n.name, i);
      }
      if (Array.isArray(n.children) && n.children.length > 0) {
        glNode.children = [...n.children];
      }

      const attached = objectsByNode.get(i);
      let useObjTransform = false;
      let attachedObj = null;
      if (attached && attached.length > 0) {
        attachedObj = attached[0].obj;
        if (n.parent === null) {
          const objMat = attachedObj.matrix ?? (attachedObj.transform
            ? mat4.fromTRS(attachedObj.transform.pos, attachedObj.transform.rot, attachedObj.transform.scale, attachedObj.transform.quat)
            : null);
          if (objMat && !matricesClose(objMat, n.worldMatrix, 1e-4)) {
            useObjTransform = true;
          }
        }
      }

      if (useObjTransform && attachedObj) {
        writeTransformToGltfNode(
          glNode,
          {
            pos: attachedObj.transform?.pos,
            rot: attachedObj.transform?.rot,
            quat: attachedObj.transform?.quat,
            scale: attachedObj.transform?.scale,
            matrix: attachedObj.matrix,
          },
          animatedNodeSet.has(i),
        );
      } else {
        writeTransformToGltfNode(
          glNode,
          {
            pos: n.translation,
            quat: n.rotation,
            scale: n.scale,
            matrix: n.hasMatrix ? n.localMatrix : null,
          },
          animatedNodeSet.has(i),
        );
      }

      if (attached && attached.length > 0) {
        const primitives = attached.map(({ obj, matIdx }) => buildPrimitiveFromMesh(obj.mesh, matIdx));
        const glMesh = {
          name: n.name ?? attached[0].obj.id ?? `mesh_${glMeshes.length}`,
          primitives,
        };
        const mw = attached[0].obj.mesh.morphWeights;
        if (mw && mw.length > 0) glMesh.weights = Array.from(mw);
        const meshIdx = glMeshes.length;
        glMeshes.push(glMesh);
        glNode.mesh = meshIdx;

        const explicitSkin = attached[0].obj.skinIndex ?? n.skin;
        if (typeof explicitSkin === 'number') glNode.skin = explicitSkin;
      } else if (typeof n.skin === 'number') {
        glNode.skin = n.skin;
      }

      if (n.weights && n.weights.length > 0) {
        glNode.weights = Array.from(n.weights);
      }

      glNodes.push(glNode);
    }

    for (const { obj, matIdx } of unattachedObjects) {
      const prim = buildPrimitiveFromMesh(obj.mesh, matIdx);
      const glMesh = { name: obj.id ?? obj.name ?? `mesh_${glMeshes.length}`, primitives: [prim] };
      if (obj.mesh.morphWeights?.length) glMesh.weights = Array.from(obj.mesh.morphWeights);
      const meshIdx = glMeshes.length;
      glMeshes.push(glMesh);

      const nodeIdx = glNodes.length;
      const glNode = { name: obj.id ?? obj.name ?? `node_${nodeIdx}`, mesh: meshIdx };
      writeTransformToGltfNode(
        glNode,
        {
          pos: obj.transform?.pos,
          rot: obj.transform?.rot,
          quat: obj.transform?.quat,
          scale: obj.transform?.scale,
          matrix: obj.matrix,
        },
        animatedNodeSet.has(nodeIdx),
      );
      if (typeof obj.skinIndex === 'number') glNode.skin = obj.skinIndex;
      if (glNode.name && !nodeNameToIndex.has(glNode.name)) nodeNameToIndex.set(glNode.name, nodeIdx);
      glNodes.push(glNode);
    }
  } else {
    // Build glTF nodes directly from scene objects
    for (let i = 0; i < inputObjects.length; i++) {
      const obj = inputObjects[i];
      if (!obj || !obj.mesh) continue;

      const prim = buildPrimitiveFromMesh(obj.mesh, objectMatIndices[i]);
      const glMesh = { name: obj.id ?? obj.name ?? `mesh_${glMeshes.length}`, primitives: [prim] };
      if (obj.mesh.morphWeights?.length) glMesh.weights = Array.from(obj.mesh.morphWeights);
      const meshIdx = glMeshes.length;
      glMeshes.push(glMesh);

      const nodeIdx = glNodes.length;
      const glNode = {
        name: obj.id ?? obj.name ?? `node_${nodeIdx}`,
        mesh: meshIdx,
      };

      writeTransformToGltfNode(
        glNode,
        {
          pos: obj.transform?.pos,
          rot: obj.transform?.rot,
          quat: obj.transform?.quat,
          scale: obj.transform?.scale,
          matrix: obj.matrix,
        },
        animatedNodeSet.has(nodeIdx),
      );

      if (typeof obj.skinIndex === 'number') {
        glNode.skin = obj.skinIndex;
      } else if (typeof obj.skin === 'number') {
        glNode.skin = obj.skin;
      } else if (obj.skin && typeof obj.skin === 'object') {
        let sIdx = inputSkins.indexOf(obj.skin);
        if (sIdx === -1) {
          sIdx = inputSkins.length;
          inputSkins.push(obj.skin);
        }
        glNode.skin = sIdx;
      } else if (obj.mesh.joints && inputSkins.length === 1) {
        glNode.skin = 0;
      }

      if (obj.morphWeights?.length) glNode.weights = Array.from(obj.morphWeights);
      if (glNode.name && !nodeNameToIndex.has(glNode.name)) nodeNameToIndex.set(glNode.name, nodeIdx);
      glNodes.push(glNode);
    }
  }

  // 6. Export scatter layers via EXT_mesh_gpu_instancing
  for (let s = 0; s < inputScatter.length; s++) {
    const sl = inputScatter[s];
    if (!sl || !sl.mesh) continue;
    let translations = sl.instanceTransforms?.translations ?? null;
    let rotations = sl.instanceTransforms?.rotations ?? null;
    let scales = sl.instanceTransforms?.scales ?? null;

    if (!translations) {
      const rawBuf = sl.compact32 ?? sl.records ?? sl.buffer;
      const recs = Array.isArray(rawBuf) ? rawBuf : unpackCompactScatterBuffer(rawBuf);
      const count = recs.length;
      if (count === 0) continue;
      translations = new Float32Array(count * 3);
      rotations = new Float32Array(count * 4);
      scales = new Float32Array(count * 3);
      for (let k = 0; k < count; k++) {
        const r = recs[k];
        const p = r.pos ?? [0, 0, 0];
        const q = r.quat ?? (r.rot ? eulerToQuat(r.rot[0], r.rot[1], r.rot[2]) : [0, 0, 0, 1]);
        const sc = r.scale ?? 1.0;
        translations[k * 3] = p[0]; translations[k * 3 + 1] = p[1]; translations[k * 3 + 2] = p[2];
        rotations[k * 4] = q[0]; rotations[k * 4 + 1] = q[1]; rotations[k * 4 + 2] = q[2]; rotations[k * 4 + 3] = q[3];
        scales[k * 3] = sc; scales[k * 3 + 1] = sc; scales[k * 3 + 2] = sc;
      }
    }

    const prim = buildPrimitiveFromMesh(sl.mesh, scatterMatIndices[s]);
    const meshIdx = glMeshes.length;
    glMeshes.push({ name: sl.id ?? `scatter_mesh_${s}`, primitives: [prim] });

    const instAttrs = {
      TRANSLATION: builder.addAccessor(
        translations instanceof Float32Array ? translations : new Float32Array(translations),
        { componentType: COMPONENT_TYPES.FLOAT, type: 'VEC3' },
      ),
    };
    if (rotations) {
      instAttrs.ROTATION = builder.addAccessor(
        rotations instanceof Float32Array ? rotations : new Float32Array(rotations),
        { componentType: COMPONENT_TYPES.FLOAT, type: 'VEC4' },
      );
    }
    if (scales) {
      instAttrs.SCALE = builder.addAccessor(
        scales instanceof Float32Array ? scales : new Float32Array(scales),
        { componentType: COMPONENT_TYPES.FLOAT, type: 'VEC3' },
      );
    }

    extensionsUsed.add('EXT_mesh_gpu_instancing');
    const nodeIdx = glNodes.length;
    const glNode = {
      name: sl.id ?? `scatter_${s}`,
      mesh: meshIdx,
      extensions: {
        EXT_mesh_gpu_instancing: { attributes: instAttrs },
      },
    };
    if (
      typeof sl.nodeIndex === 'number' &&
      sl.nodeIndex >= 0 &&
      sl.nodeIndex < glNodes.length &&
      glNodes[sl.nodeIndex].mesh === undefined &&
      (!inputNodes || inputNodes[sl.nodeIndex]?.parent === null)
    ) {
      // Instance transforms are stored in world space, so ensure the host scatter node is identity
      delete glNodes[sl.nodeIndex].translation;
      delete glNodes[sl.nodeIndex].rotation;
      delete glNodes[sl.nodeIndex].scale;
      delete glNodes[sl.nodeIndex].matrix;
      glNodes[sl.nodeIndex].mesh = meshIdx;
      glNodes[sl.nodeIndex].extensions = glNode.extensions;
    } else {
      glNodes.push(glNode);
      if (!nodeNameToIndex.has(glNode.name)) nodeNameToIndex.set(glNode.name, nodeIdx);
    }
  }

  // Helper to ensure referenced node indices exist (supports scenes created without explicit `scene.nodes`)
  function ensureNodeIndex(ref, fallbackNamePrefix = 'joint') {
    if (typeof ref === 'number' && Number.isInteger(ref) && ref >= 0) {
      while (glNodes.length <= ref) {
        const idx = glNodes.length;
        const name = `${fallbackNamePrefix}_${idx}`;
        glNodes.push({ name });
        if (!nodeNameToIndex.has(name)) nodeNameToIndex.set(name, idx);
      }
      return ref;
    }
    if (typeof ref === 'string') {
      if (nodeNameToIndex.has(ref)) return nodeNameToIndex.get(ref);
      const idx = glNodes.length;
      glNodes.push({ name: ref });
      nodeNameToIndex.set(ref, idx);
      return idx;
    }
    if (ref && typeof ref === 'object') {
      const idx = glNodes.length;
      const name = ref.name ?? `${fallbackNamePrefix}_${idx}`;
      const glNode = { name };
      writeTransformToGltfNode(
        glNode,
        {
          pos: ref.translation ?? ref.pos,
          rot: ref.rot,
          quat: ref.rotation ?? ref.quat,
          scale: ref.scale,
          matrix: ref.localMatrix ?? ref.matrix,
        },
        true,
      );
      glNodes.push(glNode);
      if (!nodeNameToIndex.has(name)) nodeNameToIndex.set(name, idx);
      return idx;
    }
    return null;
  }

  // 7. Export Skins
  const glSkins = [];
  for (let si = 0; si < inputSkins.length; si++) {
    const skin = inputSkins[si];
    if (!skin || !Array.isArray(skin.joints) || skin.joints.length === 0) continue;

    const jointIndices = skin.joints.map((j, ji) => {
      const idx = ensureNodeIndex(j, 'joint');
      if (skin.jointNames?.[ji] && glNodes[idx] && (!glNodes[idx].name || glNodes[idx].name.startsWith('joint_'))) {
        glNodes[idx].name = skin.jointNames[ji];
        nodeNameToIndex.set(skin.jointNames[ji], idx);
      }
      return idx;
    });

    const glSkin = {
      name: skin.name ?? `skin_${si}`,
      joints: jointIndices,
    };

    if (skin.skeleton !== undefined && skin.skeleton !== null) {
      const skelIdx = ensureNodeIndex(skin.skeleton, 'skeleton');
      if (skelIdx !== null) glSkin.skeleton = skelIdx;
    }

    const ibm = flattenInverseBindMatrices(skin.inverseBindMatrices, jointIndices.length);
    if (ibm && ibm.length >= jointIndices.length * 16) {
      glSkin.inverseBindMatrices = builder.addAccessor(ibm, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'MAT4',
      });
    }

    glSkins.push(glSkin);
  }

  // 8. Export Animations
  const glAnimations = [];
  for (let ai = 0; ai < inputAnimations.length; ai++) {
    const anim = inputAnimations[ai];
    if (!anim || !Array.isArray(anim.tracks) || anim.tracks.length === 0) continue;

    const samplers = [];
    const channels = [];

    for (const track of anim.tracks) {
      if (!track || !track.path || !track.times || !track.values) continue;
      const targetNodeIdx = ensureNodeIndex(track.targetNode ?? track.target, 'node');
      if (targetNodeIdx === null) continue;

      const times = track.times instanceof Float32Array ? track.times : Float32Array.from(track.times);
      const values = track.values instanceof Float32Array ? track.values : Float32Array.from(track.values);
      if (times.length === 0 || values.length === 0) continue;

      const valueType =
        track.path === 'rotation' ? 'VEC4'
          : track.path === 'weights' ? 'SCALAR'
          : 'VEC3';

      const inputAcc = builder.addAccessor(times, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'SCALAR',
        includeMinMax: true,
      });

      const outputAcc = builder.addAccessor(values, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: valueType,
      });

      const samplerIdx = samplers.length;
      samplers.push({
        input: inputAcc,
        interpolation: track.interpolation ?? 'LINEAR',
        output: outputAcc,
      });

      channels.push({
        sampler: samplerIdx,
        target: {
          node: targetNodeIdx,
          path: track.path,
        },
      });
    }

    if (channels.length > 0) {
      glAnimations.push({
        name: anim.name ?? `animation_${ai}`,
        channels,
        samplers,
      });
    }
  }

  // 9. Export optional KHR_lights_punctual lights
  const glLights = [];
  for (let li = 0; li < inputLights.length; li++) {
    const light = inputLights[li];
    if (!light) continue;
    const type = light.type ?? 'point';
    if (type !== 'directional' && type !== 'point' && type !== 'spot') continue;

    const lightDef = {
      name: light.id ?? light.name ?? `light_${li}`,
      type,
      color: parseLinearRGB(light.color, [1, 1, 1]),
      intensity: light.intensity ?? 1.0,
    };
    if (light.range !== undefined && light.range !== null) lightDef.range = light.range;
    if (type === 'spot' && light.spot) lightDef.spot = { ...light.spot };
    const lightIdx = glLights.length;
    glLights.push(lightDef);
    extensionsUsed.add('KHR_lights_punctual');

    const attachNode = typeof light.nodeIndex === 'number' && glNodes[light.nodeIndex]
      ? glNodes[light.nodeIndex]
      : null;
    if (attachNode) {
      attachNode.extensions = { ...(attachNode.extensions ?? {}), KHR_lights_punctual: { light: lightIdx } };
    } else {
      const lNode = {
        name: lightDef.name,
        extensions: { KHR_lights_punctual: { light: lightIdx } },
      };
      if (light.pos) lNode.translation = [light.pos[0], light.pos[1], light.pos[2]];
      glNodes.push(lNode);
    }
  }

  // 10. Determine scene root nodes (all nodes not referenced as a child of another node)
  const childSet = new Set();
  for (const n of glNodes) {
    if (Array.isArray(n.children)) {
      for (const c of n.children) childSet.add(c);
    }
  }
  const rootNodes = [];
  for (let i = 0; i < glNodes.length; i++) {
    if (!childSet.has(i)) rootNodes.push(i);
  }

  // 11. Assemble glTF 2.0 JSON + 4-byte-aligned GLB container
  const binBytes = builder.finalize();
  const gltf = {
    asset: {
      version: '2.0',
      generator: opts.generator ?? 'Gelatin 4 glTF 2.0 Exporter',
    },
    scene: 0,
    scenes: [{ name: opts.sceneName ?? 'Scene', nodes: rootNodes }],
  };

  if (glNodes.length > 0) gltf.nodes = glNodes;
  if (glMeshes.length > 0) gltf.meshes = glMeshes;
  if (glMaterials.length > 0) gltf.materials = glMaterials;
  if (glTextures.length > 0) gltf.textures = glTextures;
  if (glImages.length > 0) gltf.images = glImages;
  if (glSamplers.length > 0) gltf.samplers = glSamplers;
  if (glSkins.length > 0) gltf.skins = glSkins;
  if (glAnimations.length > 0) gltf.animations = glAnimations;
  if (builder.accessors.length > 0) gltf.accessors = builder.accessors;
  if (builder.bufferViews.length > 0) gltf.bufferViews = builder.bufferViews;
  if (binBytes.byteLength > 0) gltf.buffers = [{ byteLength: binBytes.byteLength }];
  if (glLights.length > 0) {
    gltf.extensions = { KHR_lights_punctual: { lights: glLights } };
  }
  if (extensionsUsed.size > 0) {
    gltf.extensionsUsed = Array.from(extensionsUsed);
  }

  const jsonRaw = textEncoder.encode(JSON.stringify(gltf));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const jsonChunkLen = jsonRaw.byteLength + jsonPad;
  const hasBin = binBytes.byteLength > 0;
  const totalLen = 12 + 8 + jsonChunkLen + (hasBin ? 8 + binBytes.byteLength : 0);

  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);

  // 12-byte GLB header
  dv.setUint32(0, GLB_MAGIC, true);
  dv.setUint32(4, GLB_VERSION, true);
  dv.setUint32(8, totalLen, true);

  // JSON chunk (padded with 0x20 space per glTF 2.0 spec)
  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, GLB_CHUNK_JSON, true);
  out.set(jsonRaw, 20);
  for (let p = 0; p < jsonPad; p++) {
    out[20 + jsonRaw.byteLength + p] = 0x20;
  }

  // BIN chunk (already 4-byte aligned with 0x00 padding)
  if (hasBin) {
    const binOff = 20 + jsonChunkLen;
    dv.setUint32(binOff, binBytes.byteLength, true);
    dv.setUint32(binOff + 4, GLB_CHUNK_BIN, true);
    out.set(binBytes, binOff + 8);
  }

  return out;
}
