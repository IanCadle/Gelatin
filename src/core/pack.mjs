// Binary layouts shared with the GPU: 32-byte scatter records and the gelatin.scene.v2 blob.
import { mat4, computeBounds, transformBounds } from './math.mjs';
import { RENDER_LAYERS } from './material.mjs';
import { ANYTHING, numberFrom, readOptions, TRIPLE, warnOnce } from './names.mjs';
import { stablePickId } from './random.mjs';

export const SCENE_V2_MAGIC = 0x4E544C47; // "GLTN" little-endian
export const SCENE_V2_VERSION = 2;
export const VERTEX_STRIDE_FLOATS = 12; // pos(3) + normal(3) + uv(2) + attr(4: curvature, cavityAO, wind, thickness)
export const VERTEX_STRIDE_BYTES = 48;
export const RENDER_INSTANCE_BYTES = 64; // 3x4 affine rows (48 B) + meshSliceId + materialId + flagsLod + stablePickId
export const BOUNDS_SPHERE_BYTES = 16;   // center.xyz + radius
export const COMPACT_SCATTER_BYTES = 32; // pos.xyz + scale (16 B) + quat_snorm16[4] (8 B) + archMat (4 B) + seedBend (4 B)

// --- CompactScatterRecord (32 B) packer ---
const SCATTER_SNORM16 = 32767;
const SCATTER_UNORM16 = 65535;

const NUMBER = /* @__PURE__ */ numberFrom();
const FOUR = [(v) => v?.length >= 4 && [0, 1, 2, 3].every((i) => Number.isFinite(v[i])), 'four numbers'];
const RECORD = /* @__PURE__ */ (() => ({ pos: TRIPLE, scale: NUMBER, quat: FOUR, rot: TRIPLE, materialId: NUMBER, archetypeId: NUMBER, bend: NUMBER, seed: NUMBER }))();
const FLAT = /* @__PURE__ */ (() => Object.fromEntries(['count', 'positions', 'scales', 'quats', 'rotY', 'materialId', 'archetypeId', 'bends', 'seeds'].map((k) => [k, ANYTHING])))();

/** Says once, for each place, that there is a number in packed records that is not one. */
function checkPacked(f32, where) {
  for (let i = 0; i < f32.length; i += 8) {
    if (Number.isFinite(f32[i] + f32[i + 1] + f32[i + 2] + f32[i + 3])) continue;
    warnOnce(`${where}: record ${i >> 3} has a position or scale that is not a number, so it is not drawn.`);
    return;
  }
}

export function packCompactScatter(records) {
  // ponytail: only the first record's settings are checked, since records are made by one piece of code; checking a million takes longer than packing them.
  if (records.length) readOptions(records[0], RECORD, 'packCompactScatter', { position: 'pos', rotation: 'rot', quaternion: 'quat' });
  const count = records.length;
  const buf = new ArrayBuffer(count * COMPACT_SCATTER_BYTES);
  const f32 = new Float32Array(buf);
  const i16 = new Int16Array(buf);
  const u32 = new Uint32Array(buf);
  const sin = Math.sin;
  const cos = Math.cos;
  const sqrt = Math.sqrt;

  let warnedMatWrap = false;
  let fOff = 0;
  let sOff = 8;
  for (let i = 0; i < count; i++) {
    const r = records[i] || {};
    const p = r.pos;
    f32[fOff] = p ? (p[0] ?? 0) : 0;
    f32[fOff + 1] = p ? (p[1] ?? 0) : 0;
    f32[fOff + 2] = p ? (p[2] ?? 0) : 0;
    const sc = r.scale;
    if (sc != null && !Number.isFinite(sc)) warnOnce(`packCompactScatter: scale of record ${i} is not one number; 1 is used.`);
    f32[fOff + 3] = Number.isFinite(sc) ? sc : 1;

    const q = r.quat;
    if (q !== undefined && q !== null) {
      const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
      const lenSq = qx * qx + qy * qy + qz * qz + qw * qw;
      if (lenSq > 1e-12) {
        const inv = SCATTER_SNORM16 / sqrt(lenSq);
        const sx = qx * inv;
        const sy = qy * inv;
        const sz = qz * inv;
        const sw = qw * inv;
        i16[sOff]     = sx > SCATTER_SNORM16 ? SCATTER_SNORM16 : sx < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sx | 0);
        i16[sOff + 1] = sy > SCATTER_SNORM16 ? SCATTER_SNORM16 : sy < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sy | 0);
        i16[sOff + 2] = sz > SCATTER_SNORM16 ? SCATTER_SNORM16 : sz < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sz | 0);
        i16[sOff + 3] = sw > SCATTER_SNORM16 ? SCATTER_SNORM16 : sw < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sw | 0);
      } else {
        i16[sOff] = 0;
        i16[sOff + 1] = 0;
        i16[sOff + 2] = 0;
        i16[sOff + 3] = SCATTER_SNORM16;
      }
    } else {
      const rot = r.rot;
      if (rot === undefined || rot === null) {
        i16[sOff] = 0;
        i16[sOff + 1] = 0;
        i16[sOff + 2] = 0;
        i16[sOff + 3] = SCATTER_SNORM16;
      } else {
        const rx = rot[0] || 0;
        const ry = rot[1] || 0;
        const rz = rot[2] || 0;
        if (rx === 0 && rz === 0) {
          // Fast Y-axis yaw path: 2 trig calls, zero allocation, exact unit length
          const hy = ry * 0.5;
          i16[sOff] = 0;
          i16[sOff + 1] = (sin(hy) * SCATTER_SNORM16) | 0;
          i16[sOff + 2] = 0;
          i16[sOff + 3] = (cos(hy) * SCATTER_SNORM16) | 0;
        } else {
          const hx = rx * 0.5, hy = ry * 0.5, hz = rz * 0.5;
          const cx = cos(hx), sx = sin(hx);
          const cy = cos(hy), sy = sin(hy);
          const cz = cos(hz), sz = sin(hz);
          const qx = (sx * cy * cz + cx * sy * sz) * SCATTER_SNORM16;
          const qy = (cx * sy * cz - sx * cy * sz) * SCATTER_SNORM16;
          const qz = (cx * cy * sz - sx * sy * cz) * SCATTER_SNORM16;
          const qw = (cx * cy * cz + sx * sy * sz) * SCATTER_SNORM16;
          i16[sOff]     = qx > SCATTER_SNORM16 ? SCATTER_SNORM16 : qx < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qx | 0);
          i16[sOff + 1] = qy > SCATTER_SNORM16 ? SCATTER_SNORM16 : qy < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qy | 0);
          i16[sOff + 2] = qz > SCATTER_SNORM16 ? SCATTER_SNORM16 : qz < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qz | 0);
          i16[sOff + 3] = qw > SCATTER_SNORM16 ? SCATTER_SNORM16 : qw < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (qw | 0);
        }
      }
    }

    const matId = r.materialId;
    const archId = r.archetypeId;
    if (!warnedMatWrap && ((matId !== undefined && (matId < 0 || matId > 65535)) || (archId !== undefined && (archId < 0 || archId > 65535)))) {
      warnedMatWrap = true;
      console?.warn?.(`[Gelatin4] packCompactScatter: materialId/archetypeId exceeds uint16 range (0..65535) and will wrap.`);
    }
    u32[fOff + 6] = (((matId !== undefined ? matId : 0) & 0xffff) << 16) | ((archId !== undefined ? archId : 0) & 0xffff);
    const bend = r.bend;
    const bU16 = bend === undefined ? 32768 : (bend <= 0 ? 0 : bend >= 1 ? SCATTER_UNORM16 : ((bend * SCATTER_UNORM16) | 0));
    const seed = r.seed;
    u32[fOff + 7] = (bU16 << 16) | ((seed !== undefined ? seed : i) & 0xffff);

    fOff += 8;
    sOff += 16;
  }
  checkPacked(f32, 'packCompactScatter');
  return buf;
}

/** The records packCompactScatter() wrote, from its ArrayBuffer or a typed array over one. Unfinished bytes at the end are left out. */
export function unpackCompactScatter(records) {
  const [buffer, start] = ArrayBuffer.isView(records) ? [records.buffer, records.byteOffset] : [records, 0];
  const view = new DataView(buffer, start, records.byteLength);
  return Array.from({ length: Math.floor(records.byteLength / COMPACT_SCATTER_BYTES) }, (_, i) => {
    const at = i * COMPACT_SCATTER_BYTES, f32 = (n) => view.getFloat32(at + n * 4, true), u16 = (n) => view.getUint16(at + n * 2, true);
    const q = [8, 9, 10, 11].map((n) => view.getInt16(at + n * 2, true)), length = Math.hypot(...q) || 1;
    return {
      pos: [f32(0), f32(1), f32(2)], scale: f32(3), quat: q.map((v) => v / length),
      archetypeId: u16(12), materialId: u16(13), seed: u16(14), bend: u16(15) / SCATTER_UNORM16,
    };
  });
}

// --- Zero-Object Typed-Array Fast Path for CompactScatterRecord (32 B) ---
export function packCompactScatterFlat(settings = {}) {
  readOptions(settings, FLAT, 'packCompactScatterFlat');
  const { count, positions, scales = null, quats = null, rotY = null, materialId = 0, archetypeId = 0, bends = null, seeds = null } = settings;
  const rawN = count !== undefined ? (count | 0) : (positions ? ((positions.length / 3) | 0) : 0);
  const posLen = positions ? positions.length : 0;
  const n = Math.max(0, rawN);
  const buf = new ArrayBuffer(n * COMPACT_SCATTER_BYTES);
  if (n <= 0) return buf;

  const f32 = new Float32Array(buf);
  const i16 = new Int16Array(buf);
  const u32 = new Uint32Array(buf);
  const sin = Math.sin;
  const cos = Math.cos;
  const sqrt = Math.sqrt;

  const hasScalesArr = scales !== null && scales !== undefined && typeof scales !== 'number';
  const constScale = typeof scales === 'number' ? scales : 1.0;
  const hasMatArr = materialId !== null && materialId !== undefined && typeof materialId !== 'number';
  const hasArchArr = archetypeId !== null && archetypeId !== undefined && typeof archetypeId !== 'number';
  const constArchMat = (!hasMatArr && !hasArchArr)
    ? ((((materialId || 0) & 0xffff) << 16) | ((archetypeId || 0) & 0xffff))
    : 0;
  const hasBendsArr = bends !== null && bends !== undefined && typeof bends !== 'number';
  const constBendShift = typeof bends === 'number'
    ? ((bends <= 0 ? 0 : bends >= 1 ? SCATTER_UNORM16 : ((bends * SCATTER_UNORM16) | 0)) << 16)
    : (32768 << 16);
  const hasSeedsArr = seeds !== null && seeds !== undefined;

  let pOff = 0;
  let fOff = 0;
  let sOff = 8;

  if (quats !== null && quats !== undefined) {
    let qOff = 0;
    for (let i = 0; i < n; i++) {
      f32[fOff]     = pOff + 2 < posLen ? positions[pOff] : 0;
      f32[fOff + 1] = pOff + 2 < posLen ? positions[pOff + 1] : 0;
      f32[fOff + 2] = pOff + 2 < posLen ? positions[pOff + 2] : 0;
      f32[fOff + 3] = hasScalesArr ? (scales[i] ?? 1.0) : constScale;

      const qx = quats[qOff], qy = quats[qOff + 1], qz = quats[qOff + 2], qw = quats[qOff + 3];
      const lenSq = qx * qx + qy * qy + qz * qz + qw * qw;
      if (lenSq > 1e-12) {
        const inv = SCATTER_SNORM16 / sqrt(lenSq);
        const sx = qx * inv, sy = qy * inv, sz = qz * inv, sw = qw * inv;
        i16[sOff]     = sx > SCATTER_SNORM16 ? SCATTER_SNORM16 : sx < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sx | 0);
        i16[sOff + 1] = sy > SCATTER_SNORM16 ? SCATTER_SNORM16 : sy < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sy | 0);
        i16[sOff + 2] = sz > SCATTER_SNORM16 ? SCATTER_SNORM16 : sz < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sz | 0);
        i16[sOff + 3] = sw > SCATTER_SNORM16 ? SCATTER_SNORM16 : sw < -SCATTER_SNORM16 ? -SCATTER_SNORM16 : (sw | 0);
      } else {
        i16[sOff] = 0; i16[sOff + 1] = 0; i16[sOff + 2] = 0; i16[sOff + 3] = SCATTER_SNORM16;
      }

      u32[fOff + 6] = (!hasMatArr && !hasArchArr)
        ? constArchMat
        : ((((hasMatArr ? materialId[i] : (materialId || 0)) & 0xffff) << 16) | ((hasArchArr ? archetypeId[i] : (archetypeId || 0)) & 0xffff));
      let bendShift = constBendShift;
      if (hasBendsArr) {
        const b = bends[i];
        bendShift = (b <= 0 ? 0 : b >= 1 ? SCATTER_UNORM16 : ((b * SCATTER_UNORM16) | 0)) << 16;
      }
      u32[fOff + 7] = bendShift | ((hasSeedsArr ? seeds[i] : i) & 0xffff);

      pOff += 3;
      qOff += 4;
      fOff += 8;
      sOff += 16;
    }
  } else if (rotY !== null && rotY !== undefined) {
    for (let i = 0; i < n; i++) {
      f32[fOff]     = pOff + 2 < posLen ? positions[pOff] : 0;
      f32[fOff + 1] = pOff + 2 < posLen ? positions[pOff + 1] : 0;
      f32[fOff + 2] = pOff + 2 < posLen ? positions[pOff + 2] : 0;
      f32[fOff + 3] = hasScalesArr ? (scales[i] ?? 1.0) : constScale;

      const hy = rotY[i] * 0.5;
      i16[sOff] = 0;
      i16[sOff + 1] = (sin(hy) * SCATTER_SNORM16) | 0;
      i16[sOff + 2] = 0;
      i16[sOff + 3] = (cos(hy) * SCATTER_SNORM16) | 0;

      u32[fOff + 6] = (!hasMatArr && !hasArchArr)
        ? constArchMat
        : ((((hasMatArr ? materialId[i] : (materialId || 0)) & 0xffff) << 16) | ((hasArchArr ? archetypeId[i] : (archetypeId || 0)) & 0xffff));
      let bendShift = constBendShift;
      if (hasBendsArr) {
        const b = bends[i];
        bendShift = (b <= 0 ? 0 : b >= 1 ? SCATTER_UNORM16 : ((b * SCATTER_UNORM16) | 0)) << 16;
      }
      u32[fOff + 7] = bendShift | ((hasSeedsArr ? seeds[i] : i) & 0xffff);

      pOff += 3;
      fOff += 8;
      sOff += 16;
    }
  } else {
    for (let i = 0; i < n; i++) {
      f32[fOff]     = pOff + 2 < posLen ? positions[pOff] : 0;
      f32[fOff + 1] = pOff + 2 < posLen ? positions[pOff + 1] : 0;
      f32[fOff + 2] = pOff + 2 < posLen ? positions[pOff + 2] : 0;
      f32[fOff + 3] = hasScalesArr ? (scales[i] ?? 1.0) : constScale;

      i16[sOff] = 0;
      i16[sOff + 1] = 0;
      i16[sOff + 2] = 0;
      i16[sOff + 3] = SCATTER_SNORM16;

      u32[fOff + 6] = (!hasMatArr && !hasArchArr)
        ? constArchMat
        : ((((hasMatArr ? materialId[i] : (materialId || 0)) & 0xffff) << 16) | ((hasArchArr ? archetypeId[i] : (archetypeId || 0)) & 0xffff));
      let bendShift = constBendShift;
      if (hasBendsArr) {
        const b = bends[i];
        bendShift = (b <= 0 ? 0 : b >= 1 ? SCATTER_UNORM16 : ((b * SCATTER_UNORM16) | 0)) << 16;
      }
      u32[fOff + 7] = bendShift | ((hasSeedsArr ? seeds[i] : i) & 0xffff);

      pOff += 3;
      fOff += 8;
      sOff += 16;
    }
  }

  checkPacked(f32, 'packCompactScatterFlat');
  return buf;
}

// --- gelatin.scene.v2 SoA Binary Packer (GLTN header + Mega-Buffers + 64B RenderInstanceGpu + 16B BoundsSphereGpu) ---
export function packSceneV2(sceneObjects) {
  let totalVerts = 0;
  let totalIndices = 0;
  const meshSlices = [];
  const meshMap = new Map();

  for (const obj of sceneObjects) {
    if (!meshMap.has(obj.mesh)) {
      const m = obj.mesh;
      const sliceId = meshSlices.length;
      const vCnt = m.vertexCount ?? (m.positions ? ((m.positions.length / 3) | 0) : 0);
      const iCnt = m.indexCount ?? (m.indices ? m.indices.length : vCnt);
      meshMap.set(obj.mesh, sliceId);
      meshSlices.push({
        sliceId,
        firstIndex: totalIndices,
        indexCount: iCnt,
        baseVertex: totalVerts,
        vertexCount: vCnt,
        bounds: m.bounds ?? computeBounds(m.positions ?? []),
        mesh: m,
      });
      totalVerts += vCnt;
      totalIndices += iCnt;
    }
  }

  const vertices = new Float32Array(totalVerts * VERTEX_STRIDE_FLOATS);
  const indices = new Uint32Array(totalIndices);
  for (const s of meshSlices) {
    const m = s.mesh;
    const pos = m.positions, nrm = m.normals, uv = m.uvs;
    const attr = m.attributes ?? m.attrs;
    for (let v = 0; v < s.vertexCount; v++) {
      const dst = (s.baseVertex + v) * VERTEX_STRIDE_FLOATS;
      vertices[dst]     = pos[v * 3];
      vertices[dst + 1] = pos[v * 3 + 1];
      vertices[dst + 2] = pos[v * 3 + 2];
      vertices[dst + 3] = nrm ? nrm[v * 3] : 0;
      vertices[dst + 4] = nrm ? nrm[v * 3 + 1] : 1;
      vertices[dst + 5] = nrm ? nrm[v * 3 + 2] : 0;
      vertices[dst + 6] = uv ? uv[v * 2] : 0;
      vertices[dst + 7] = uv ? uv[v * 2 + 1] : 0;
      if (attr) {
        vertices[dst + 8]  = attr[v * 4];
        vertices[dst + 9]  = attr[v * 4 + 1];
        vertices[dst + 10] = attr[v * 4 + 2];
        vertices[dst + 11] = attr[v * 4 + 3];
      } else {
        vertices[dst + 8] = 0;
        vertices[dst + 9] = 1;
        vertices[dst + 10] = 0;
        vertices[dst + 11] = 1;
      }
    }
    if (m.indices) {
      indices.set(m.indices, s.firstIndex);
    } else {
      for (let k = 0; k < s.indexCount; k++) indices[s.firstIndex + k] = k;
    }
  }

  const instCount = sceneObjects.length;
  const instanceBuf = new ArrayBuffer(instCount * RENDER_INSTANCE_BYTES);
  const instF32 = new Float32Array(instanceBuf);
  const instU32 = new Uint32Array(instanceBuf);
  const boundsBuf = new ArrayBuffer(instCount * BOUNDS_SPHERE_BYTES);
  const boundsF32 = new Float32Array(boundsBuf);

  const usedPickIds = new Set();

  for (let i = 0; i < instCount; i++) {
    const obj = sceneObjects[i];
    const m = obj.matrix ?? mat4.fromTRS(obj.transform?.pos, obj.transform?.rot, obj.transform?.scale, obj.transform?.quat);
    const sliceId = meshMap.get(obj.mesh);
    const fOff = i * 16;
    // Row-major 3x4 affine rows extracted from column-major mat4
    instF32[fOff + 0] = m[0]; instF32[fOff + 1] = m[4]; instF32[fOff + 2]  = m[8];  instF32[fOff + 3]  = m[12];
    instF32[fOff + 4] = m[1]; instF32[fOff + 5] = m[5]; instF32[fOff + 6]  = m[9];  instF32[fOff + 7]  = m[13];
    instF32[fOff + 8] = m[2]; instF32[fOff + 9] = m[6]; instF32[fOff + 10] = m[10]; instF32[fOff + 11] = m[14];
    instU32[fOff + 12] = sliceId;
    instU32[fOff + 13] = obj.materialIndex ?? 0;
    let lCode = RENDER_LAYERS.indexOf(obj.layer ?? 'opaque');
    if (lCode < 0) {
      warnOnce(`packSceneV2: object "${obj.id ?? i}" has unknown layer "${obj.layer}" (valid: ${RENDER_LAYERS.join(', ')}); packed as opaque.`);
      lCode = 0;
    }
    const vis = obj.visible === false ? 0 : 1;
    const cast = obj.castShadow === false ? 0 : 2;
    const recv = obj.receiveShadow === false ? 0 : 4;
    const s0 = Math.hypot(m[0], m[1], m[2]), s1 = Math.hypot(m[4], m[5], m[6]), s2 = Math.hypot(m[8], m[9], m[10]);
    const maxS = Math.max(s0, s1, s2, 1e-8);
    const orth = Math.abs(m[0] * m[4] + m[1] * m[5] + m[2] * m[6]) + Math.abs(m[0] * m[8] + m[1] * m[9] + m[2] * m[10]) + Math.abs(m[4] * m[8] + m[5] * m[9] + m[6] * m[10]);
    const uniformScale = (Math.abs(s0 - s1) <= maxS * 1e-4 && Math.abs(s1 - s2) <= maxS * 1e-4 && orth <= maxS * maxS * 1e-3) ? (1 << 16) : 0;
    const det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);
    const negDet = det < 0 ? (1 << 17) : 0;
    instU32[fOff + 14] = vis | cast | recv | (lCode << 8) | uniformScale | negDet;
    let pid = (obj.pickId ?? stablePickId(obj.id ?? `obj_${i}`)) >>> 0;
    if (pid === 0) pid = 1;
    if (!obj.sharedPickId && usedPickIds.has(pid)) {
      let probe = pid;
      do {
        probe = (probe & 0x00ffffff) + 1;
        if (probe > 0x00ffffff) probe = 1;
      } while (usedPickIds.has(probe));
      pid = probe;
    }
    usedPickIds.add(pid);
    instU32[fOff + 15] = pid;

    const wb = transformBounds(meshSlices[sliceId].bounds, m);
    boundsF32[i * 4 + 0] = wb.center[0];
    boundsF32[i * 4 + 1] = wb.center[1];
    boundsF32[i * 4 + 2] = wb.center[2];
    boundsF32[i * 4 + 3] = obj.visible === false ? -1 : wb.radius;
  }

  // Pack contiguous binary blob with 64-byte GLTN header
  const headerBytes = 64;
  const vertBytes = vertices.byteLength;
  const idxBytes = indices.byteLength;
  const totalBytes = headerBytes + vertBytes + idxBytes + instanceBuf.byteLength + boundsBuf.byteLength;
  const binary = new ArrayBuffer(totalBytes);
  const hU32 = new Uint32Array(binary, 0, 16);
  hU32[0] = SCENE_V2_MAGIC;
  hU32[1] = SCENE_V2_VERSION;
  hU32[2] = totalVerts;
  hU32[3] = totalIndices;
  hU32[4] = instCount;
  hU32[5] = meshSlices.length;
  hU32[6] = headerBytes;
  hU32[7] = headerBytes + vertBytes;
  hU32[8] = headerBytes + vertBytes + idxBytes;
  hU32[9] = headerBytes + vertBytes + idxBytes + instanceBuf.byteLength;

  const u8 = new Uint8Array(binary);
  u8.set(new Uint8Array(vertices.buffer), hU32[6]);
  u8.set(new Uint8Array(indices.buffer), hU32[7]);
  u8.set(new Uint8Array(instanceBuf), hU32[8]);
  u8.set(new Uint8Array(boundsBuf), hU32[9]);

  return {
    binary,
    vertices,
    indices,
    instanceBuffer: instanceBuf,
    boundsBuffer: boundsBuf,
    meshSlices: meshSlices.map(({ mesh, ...rest }) => rest),
    stats: {
      totalVertices: totalVerts,
      totalTriangles: totalIndices / 3,
      instanceCount: instCount,
      meshCount: meshSlices.length,
      byteLength: totalBytes,
    },
  };
}

export function unpackSceneV2Header(binary) {
  if (!binary || binary.byteLength < 64) {
    throw new Error(`Invalid gelatin.scene.v2 binary header: buffer too small (${binary?.byteLength ?? 0} bytes, expected >= 64)`);
  }
  const h = new Uint32Array(binary, 0, 16);
  if (h[0] !== SCENE_V2_MAGIC || h[1] !== SCENE_V2_VERSION) {
    throw new Error(`Invalid gelatin.scene.v2 binary header (magic=0x${h[0].toString(16)}, ver=${h[1]})`);
  }
  return {
    version: h[1],
    totalVertices: h[2],
    totalIndices: h[3],
    instanceCount: h[4],
    meshCount: h[5],
    vertexOffset: h[6],
    indexOffset: h[7],
    instanceOffset: h[8],
    boundsOffset: h[9],
  };
}
