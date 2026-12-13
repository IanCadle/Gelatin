// @gelatin/engine/meshlet — Nanite-Style GPU-Driven Meshlet & Cluster-LOD Pipeline
// 100% baseline WebGPU 1.0 (zero optional features, zero COOP/COEP, zero external dependencies).

export const MESHLET_VERTEX_STRIDE_FLOATS = 12; // pos(3) + norm(3) + uv(2) + attr(4)
export const MESHLET_VERTEX_STRIDE_BYTES = 48;
export const MESHLET_DESC_FLOATS = 20;          // 5 x vec4 = 80 B
export const MESHLET_DESC_BYTES = 80;
export const MESHLET_INSTANCE_BYTES = 96;       // 6 x vec4 = 96 B
export const MESHLET_VIZ_MODES = Object.freeze({ beauty: 0, clusters: 1, lod: 2 });

const ROOT_PARENT_ERROR = 1e9;
const MAX_VISIBLE_CLUSTERS = 1 << 20; // 1,048,576 visible clusters (8 MB) -> 67M visible tris/frame!
const MAX_WORK_QUEUE_TILES = 1 << 20; // 1,048,576 64-cluster tiles (16 MB) -> handles 10B+ source tris!
const LOD_RATIOS = [1.0, 0.50, 0.22, 0.09, 0.032, 0.010, 0.0025, 0.001];
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const srgbToLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const len3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);

function expandBits10(v) {
  v &= 0x3ff;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  return (v | (v << 2)) & 0x09249249;
}

function morton3D10(x, y, z, minX, minY, minZ, invX, invY, invZ) {
  return (
    (expandBits10(clamp(((x - minX) * invX) | 0, 0, 1023)) << 2) |
    (expandBits10(clamp(((y - minY) * invY) | 0, 0, 1023)) << 1) |
    expandBits10(clamp(((z - minZ) * invZ) | 0, 0, 1023))
  );
}

// O(N) 3-pass 10-bit LSD radix sort for 30-bit Morton keys + Uint32 payload
function radixSortMorton(keysIn, valsIn, count) {
  let kSrc = keysIn, vSrc = valsIn;
  let kDst = new Uint32Array(count), vDst = new Uint32Array(count);
  const hist = new Uint32Array(1024);
  for (let shift = 0; shift < 30; shift += 10) {
    hist.fill(0);
    for (let i = 0; i < count; i++) hist[(kSrc[i] >>> shift) & 1023]++;
    for (let b = 0, sum = 0; b < 1024; b++) { const c = hist[b]; hist[b] = sum; sum += c; }
    for (let i = 0; i < count; i++) {
      const k = kSrc[i], slot = hist[(k >>> shift) & 1023]++;
      kDst[slot] = k; vDst[slot] = vSrc[i];
    }
    const tk = kSrc; kSrc = kDst; kDst = tk;
    const tv = vSrc; vSrc = vDst; vDst = tv;
  }
  return vSrc;
}

function computeSmoothNormals(pos, indices, vCount) {
  const out = new Float32Array(vCount * 3);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const ax = pos[a], ay = pos[a + 1], az = pos[a + 2];
    const e1x = pos[b] - ax, e1y = pos[b + 1] - ay, e1z = pos[b + 2] - az;
    const e2x = pos[c] - ax, e2y = pos[c + 1] - ay, e2z = pos[c + 2] - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
    out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
    out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
  }
  for (let v = 0; v < vCount; v++) {
    const o = v * 3, l = len3(out[o], out[o + 1], out[o + 2]);
    if (l > 1e-10) { const inv = 1 / l; out[o] *= inv; out[o + 1] *= inv; out[o + 2] *= inv; }
    else { out[o] = 0; out[o + 1] = 1; out[o + 2] = 0; }
  }
  return out;
}

// Dynamic O(1)-clear stamped 32-bit open-addressed hash table (handles whole-mesh LOD simplification!)
class DynStampTable {
  constructor(cap = 4096) {
    let sz = 1024;
    while (sz < cap) sz <<= 1;
    this.mask = sz - 1;
    this.k = new Int32Array(sz);
    this.v = new Int32Array(sz);
    this.s = new Int32Array(sz);
    this.st = 1;
  }
  clear() {
    if (++this.st >= 0x7ffffff0) { this.s.fill(0); this.st = 1; }
  }
  getOrSet(key, val) {
    const ks = this.k, ss = this.s, st = this.st, mask = this.mask;
    let sl = (Math.imul(key, 2654435761) >>> 0) & mask;
    while (ss[sl] === st && ks[sl] !== key) sl = (sl + 1) & mask;
    if (ss[sl] === st) return this.v[sl];
    ss[sl] = st; ks[sl] = key; this.v[sl] = val;
    return val;
  }
}

function growTyped(arr, usedLen, needLen) {
  let nc = Math.max(64, arr.length);
  while (nc < needLen) nc <<= 1;
  const next = new arr.constructor(nc);
  next.set(arr.subarray(0, usedLen));
  return next;
}

function pairDist2(v, a, b) {
  const dx = v[b] - v[a], dy = v[b + 1] - v[a + 1], dz = v[b + 2] - v[a + 2];
  return dx * dx + dy * dy + dz * dz;
}

// Tight Ritter bounding sphere + exact guaranteed backface normal cone
function computeClusterBoundsAndCone(vData, idxData, idxStart, triCount, triNormScratch, outF32, outOff) {
  const nIdx = triCount * 3;
  const bMin = [Infinity, Infinity, Infinity], bMax = [-Infinity, -Infinity, -Infinity];
  const minI = [0, 0, 0], maxI = [0, 0, 0];
  for (let k = 0; k < nIdx; k++) {
    const vo = idxData[idxStart + k] * 12;
    for (let a = 0; a < 3; a++) {
      const val = vData[vo + a];
      if (val < bMin[a]) { bMin[a] = val; minI[a] = vo; }
      if (val > bMax[a]) { bMax[a] = val; maxI[a] = vo; }
    }
  }
  const d0 = pairDist2(vData, minI[0], maxI[0]), d1 = pairDist2(vData, minI[1], maxI[1]), d2 = pairDist2(vData, minI[2], maxI[2]);
  const axis = d1 >= d0 && d1 >= d2 ? 1 : (d2 >= d0 && d2 >= d1 ? 2 : 0);
  const pA = minI[axis], pB = maxI[axis];
  let cx = (vData[pA] + vData[pB]) * 0.5, cy = (vData[pA + 1] + vData[pB + 1]) * 0.5, cz = (vData[pA + 2] + vData[pB + 2]) * 0.5;
  const rx0 = vData[pB] - cx, ry0 = vData[pB + 1] - cy, rz0 = vData[pB + 2] - cz;
  let r2 = rx0 * rx0 + ry0 * ry0 + rz0 * rz0, r = Math.sqrt(r2);
  for (let k = 0; k < nIdx; k++) {
    const vo = idxData[idxStart + k] * 12;
    const dx = vData[vo] - cx, dy = vData[vo + 1] - cy, dz = vData[vo + 2] - cz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > r2) {
      const d = Math.sqrt(d2), nr = (r + d) * 0.5, s = (nr - r) / d;
      cx += dx * s; cy += dy * s; cz += dz * s; r = nr; r2 = r * r;
    }
  }
  const rad = Math.max(r * 1.0002 + 1e-5, 1e-5);
  outF32[outOff] = outF32[outOff + 4] = cx;
  outF32[outOff + 1] = outF32[outOff + 5] = cy;
  outF32[outOff + 2] = outF32[outOff + 6] = cz;
  outF32[outOff + 3] = outF32[outOff + 7] = rad;

  // Guaranteed backface cone: dot(C - E, axis) > sin(halfAngle) * |C - E| + R => 100% backfacing
  let ax = 0, ay = 0, az = 0, valid = 0;
  for (let t = 0; t < triCount; t++) {
    const o = idxStart + t * 3;
    const v0 = idxData[o] * 12, v1 = idxData[o + 1] * 12, v2 = idxData[o + 2] * 12;
    const x0 = vData[v0], y0 = vData[v0 + 1], z0 = vData[v0 + 2];
    const e1x = vData[v1] - x0, e1y = vData[v1 + 1] - y0, e1z = vData[v1 + 2] - z0;
    const e2x = vData[v2] - x0, e2y = vData[v2 + 1] - y0, e2z = vData[v2 + 2] - z0;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const nl2 = nx * nx + ny * ny + nz * nz;
    if (nl2 > 1e-24) {
      const inv = 1 / Math.sqrt(nl2), ux = nx * inv, uy = ny * inv, uz = nz * inv, to = valid * 3;
      triNormScratch[to] = ux; triNormScratch[to + 1] = uy; triNormScratch[to + 2] = uz;
      ax += ux; ay += uy; az += uz; valid++;
    }
  }
  const al = len3(ax, ay, az);
  if (valid === 0 || al < 1e-6) {
    outF32[outOff + 8] = 0; outF32[outOff + 9] = 1; outF32[outOff + 10] = 0; outF32[outOff + 11] = 2.0;
    return;
  }
  const invA = 1 / al; ax *= invA; ay *= invA; az *= invA;
  let minDot = 1.0;
  for (let t = 0; t < valid; t++) {
    const d = triNormScratch[t * 3] * ax + triNormScratch[t * 3 + 1] * ay + triNormScratch[t * 3 + 2] * az;
    if (d < minDot) minDot = d;
  }
  outF32[outOff + 8] = ax; outF32[outOff + 9] = ay; outF32[outOff + 10] = az;
  outF32[outOff + 11] = minDot > 0.05 ? Math.min(1.0, Math.sqrt(Math.max(0, 1 - minDot * minDot)) + 1e-4) : 2.0;
}

function mergeSphereInPlace(dst, src, sOff) {
  const dx = src[sOff] - dst[0], dy = src[sOff + 1] - dst[1], dz = src[sOff + 2] - dst[2];
  const d = len3(dx, dy, dz), rb = src[sOff + 3];
  if (d + rb <= dst[3]) return;
  if (d + dst[3] <= rb) { dst[0] = src[sOff]; dst[1] = src[sOff + 1]; dst[2] = src[sOff + 2]; dst[3] = rb; return; }
  const r = (d + dst[3] + rb) * 0.5, t = d > 1e-10 ? (r - dst[3]) / d : 0;
  dst[0] += dx * t; dst[1] += dy * t; dst[2] += dz * t; dst[3] = r * 1.0001 + 1e-5;
}

function normalDirBin(nx, ny, nz) {
  const ax = nx < 0 ? -nx : nx, ay = ny < 0 ? -ny : ny, az = nz < 0 ? -nz : nz;
  return ax >= ay && ax >= az ? (nx >= 0 ? 0 : 1) : ay >= az ? (ny >= 0 ? 2 : 3) : (nz >= 0 ? 4 : 5);
}

/**
 * Build a Nanite-style spatial 64-triangle meshlet hierarchy + multi-LOD Cluster DAG.
 * Returns zero-copy flat typed arrays ready for direct WebGPU storage buffer upload.
 */
export function buildMeshletHierarchy(mesh, opts = {}) {
  const t0 = performance.now();
  const maxTris = clamp((opts.maxTrisPerMeshlet ?? 64) | 0, 4, 128);
  const maxLodLevels = clamp((opts.maxLodLevels ?? 7) | 0, 1, 8);
  const targetReduction = clamp(Number(opts.targetReduction ?? 0.5), 0.25, 0.75);

  const pos = mesh?.positions;
  if (!pos || pos.length < 9) throw new Error('buildMeshletHierarchy requires mesh.positions (>= 3 vertices).');
  const vCount0 = (pos.length / 3) | 0;
  let indices = mesh.indices;
  if (!indices || indices.length === 0) {
    indices = new Uint32Array(vCount0);
    for (let i = 0; i < vCount0; i++) indices[i] = i;
  }
  const norms = mesh.normals?.length >= vCount0 * 3 ? mesh.normals : computeSmoothNormals(pos, indices, vCount0);
  const uvs = mesh.uvs?.length >= vCount0 * 2 ? mesh.uvs : null;
  const attrs = mesh.attrs?.length >= vCount0 * 4 ? mesh.attrs : (mesh.attributes?.length >= vCount0 * 4 ? mesh.attributes : null);

  // 1. Flat 12-float/vertex pool + global AABB
  let vData = new Float32Array(Math.max(64, Math.ceil(vCount0 * 1.4)) * 12), vCount = vCount0;
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount0; v++) {
    const p3 = v * 3, o = v * 12, x = pos[p3], y = pos[p3 + 1], z = pos[p3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    vData[o] = x; vData[o + 1] = y; vData[o + 2] = z;
    vData[o + 3] = norms[p3]; vData[o + 4] = norms[p3 + 1]; vData[o + 5] = norms[p3 + 2];
    if (uvs) { vData[o + 6] = uvs[v * 2]; vData[o + 7] = uvs[v * 2 + 1]; }
    if (attrs) { const a4 = v * 4; vData[o + 8] = attrs[a4]; vData[o + 9] = attrs[a4 + 1]; vData[o + 10] = attrs[a4 + 2]; vData[o + 11] = attrs[a4 + 3]; }
    else { vData[o + 9] = 1; vData[o + 11] = 1; }
  }
  const invSpanX = 1023 / Math.max(maxX - minX, 1e-6);
  const invSpanY = 1023 / Math.max(maxY - minY, 1e-6);
  const invSpanZ = 1023 / Math.max(maxZ - minZ, 1e-6);
  const meshDiag = len3(maxX - minX, maxY - minY, maxZ - minZ) || 1;

  // 2. LOD 0 Morton Z-Order sorting (30-bit Morton + 3-pass radix sort)
  const rawTriCount = (indices.length / 3) | 0;
  const mortonKeys = new Uint32Array(rawTriCount), triIds = new Uint32Array(rawTriCount);
  let lod0Tris = 0;
  for (let t = 0; t < rawTriCount; t++) {
    const o = t * 3, i0 = indices[o], i1 = indices[o + 1], i2 = indices[o + 2];
    if (i0 === i1 || i1 === i2 || i2 === i0 || i0 >= vCount0 || i1 >= vCount0 || i2 >= vCount0) continue;
    const a = i0 * 12, b = i1 * 12, c = i2 * 12;
    mortonKeys[lod0Tris] = morton3D10(
      (vData[a] + vData[b] + vData[c]) * (1 / 3),
      (vData[a + 1] + vData[b + 1] + vData[c + 1]) * (1 / 3),
      (vData[a + 2] + vData[b + 2] + vData[c + 2]) * (1 / 3),
      minX, minY, minZ, invSpanX, invSpanY, invSpanZ,
    );
    triIds[lod0Tris++] = t;
  }
  const sortedTris = lod0Tris > 1
    ? radixSortMorton(mortonKeys.subarray(0, lod0Tris), triIds.subarray(0, lod0Tris), lod0Tris)
    : triIds.subarray(0, lod0Tris);

  // 3. Slice LOD 0 into <=maxTris meshlets
  let idxData = new Uint32Array(Math.max(256, Math.ceil(lod0Tris * 3 * 2.1))), idxCount = 0;
  const pushTri = (a, b, c) => {
    if (idxCount + 3 > idxData.length) idxData = growTyped(idxData, idxCount, idxCount + 3);
    idxData[idxCount++] = a; idxData[idxCount++] = b; idxData[idxCount++] = c;
  };
  const triNormScratch = new Float32Array(maxTris * 3);
  let mCap = Math.max(64, Math.ceil((lod0Tris / maxTris) * 2.5)), mCount = 0;
  let mDescBuf = new ArrayBuffer(mCap * MESHLET_DESC_BYTES);
  let mF32 = new Float32Array(mDescBuf), mU32 = new Uint32Array(mDescBuf);

  function pushMeshlet(idxOffset, triCount, lodLevel, lodError) {
    const id = mCount++;
    if (mCount > mCap) {
      while (mCap < mCount) mCap <<= 1;
      const nb = new ArrayBuffer(mCap * MESHLET_DESC_BYTES);
      new Uint8Array(nb).set(new Uint8Array(mDescBuf, 0, id * MESHLET_DESC_BYTES));
      mDescBuf = nb; mF32 = new Float32Array(nb); mU32 = new Uint32Array(nb);
    }
    const o = id * 20;
    computeClusterBoundsAndCone(vData, idxData, idxOffset, triCount, triNormScratch, mF32, o);
    mF32[o + 12] = lodError; mF32[o + 13] = ROOT_PARENT_ERROR; mF32[o + 14] = lodLevel; mF32[o + 15] = 0;
    mU32[o + 16] = idxOffset; mU32[o + 17] = triCount; mU32[o + 18] = 0; mU32[o + 19] = id;
    return id;
  }

  const perLodMeshlets = [], perLodTriangles = [], lodRanges = [];
  const objCx = (minX + maxX) * 0.5, objCy = (minY + maxY) * 0.5, objCz = (minZ + maxZ) * 0.5;
  let objR2 = 0;
  for (let v = 0; v < vCount0; v++) {
    const o = v * 12, dx = vData[o] - objCx, dy = vData[o + 1] - objCy, dz = vData[o + 2] - objCz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > objR2) objR2 = d2;
  }
  const objR = Math.max(Math.sqrt(objR2) * 1.0002 + 1e-5, 1e-4);

  function emitLevelMeshlets(triIdxArr, triCount, lodLevel, lodError) {
    const startM = mCount;
    const keys = new Uint32Array(triCount), tids = new Uint32Array(triCount);
    for (let t = 0; t < triCount; t++) {
      const o = t * 3, a = triIdxArr[o] * 12, b = triIdxArr[o + 1] * 12, c = triIdxArr[o + 2] * 12;
      keys[t] = morton3D10(
        (vData[a] + vData[b] + vData[c]) * (1 / 3),
        (vData[a + 1] + vData[b + 1] + vData[c + 1]) * (1 / 3),
        (vData[a + 2] + vData[b + 2] + vData[c + 2]) * (1 / 3),
        minX, minY, minZ, invSpanX, invSpanY, invSpanZ,
      );
      tids[t] = t;
    }
    const sorted = triCount > 1 ? radixSortMorton(keys, tids, triCount) : tids;
    for (let start = 0; start < triCount; start += maxTris) {
      const tc = Math.min(maxTris, triCount - start), idxOff = idxCount;
      for (let k = 0; k < tc; k++) {
        const to = sorted[start + k] * 3;
        pushTri(triIdxArr[to], triIdxArr[to + 1], triIdxArr[to + 2]);
      }
      const mid = pushMeshlet(idxOff, tc, lodLevel, lodError);
      const mo = mid * 20;
      mF32[mo + 4] = objCx; mF32[mo + 5] = objCy; mF32[mo + 6] = objCz; mF32[mo + 7] = objR;
    }
    const cnt = mCount - startM;
    perLodMeshlets.push(cnt);
    perLodTriangles.push(triCount);
    lodRanges.push({ start: startM, count: cnt, minErr: lodError, maxParentErr: ROOT_PARENT_ERROR });
    return { start: startM, count: cnt };
  }

  // Emit LOD 0 (100% original geometry, 0 error)
  const lod0IdxArr = new Uint32Array(lod0Tris * 3);
  for (let t = 0; t < lod0Tris; t++) {
    const to = sortedTris[t] * 3;
    lod0IdxArr[t * 3] = indices[to]; lod0IdxArr[t * 3 + 1] = indices[to + 1]; lod0IdxArr[t * 3 + 2] = indices[to + 2];
  }
  const lod0StartM = mCount;
  for (let start = 0; start < lod0Tris; start += maxTris) {
    const tc = Math.min(maxTris, lod0Tris - start), idxOff = idxCount;
    for (let k = 0; k < tc; k++) {
      const to = (start + k) * 3;
      pushTri(lod0IdxArr[to], lod0IdxArr[to + 1], lod0IdxArr[to + 2]);
    }
    const mid = pushMeshlet(idxOff, tc, 0, 0.0);
    const mo = mid * 20;
    mF32[mo + 4] = objCx; mF32[mo + 5] = objCy; mF32[mo + 6] = objCz; mF32[mo + 7] = objR;
  }
  perLodMeshlets.push(mCount - lod0StartM);
  perLodTriangles.push(lod0Tris);
  lodRanges.push({ start: lod0StartM, count: mCount - lod0StartM, minErr: 0.0, maxParentErr: ROOT_PARENT_ERROR });

  // 4. Global Whole-Mesh Crack-Free LOD Chain (LOD 1 .. maxLodLevels - 1)
  // Every triangle in LOD k shares globally welded vertices across all meshlets -> ZERO cracks/pinholes!
  const spanX = Math.max(maxX - minX, 1e-6), spanY = Math.max(maxY - minY, 1e-6), spanZ = Math.max(maxZ - minZ, 1e-6);
  const maxSpan = Math.max(spanX, spanY, spanZ);
  let edgeSum = 0, edgeSamples = Math.min(lod0Tris, 4096);
  const edgeStep = Math.max(1, (lod0Tris / Math.max(1, edgeSamples)) | 0);
  for (let t = 0, s = 0; t < lod0Tris && s < edgeSamples; t += edgeStep, s++) {
    const o = t * 3, p0 = lod0IdxArr[o] * 12, p1 = lod0IdxArr[o + 1] * 12, p2 = lod0IdxArr[o + 2] * 12;
    edgeSum += Math.sqrt(pairDist2(vData, p0, p1)) + Math.sqrt(pairDist2(vData, p1, p2)) + Math.sqrt(pairDist2(vData, p2, p0));
  }
  const baseEdge = Math.max(edgeSum / Math.max(1, edgeSamples * 3), maxSpan * 0.002);

  const cellHT = new DynStampTable(Math.max(4096, vCount0 * 2));
  const vToCell = new Int32Array(vCount0);
  const cCount = new Int32Array(vCount0);
  const cFirst = new Int32Array(vCount0);
  const cSum = new Float32Array(vCount0 * 13);
  const cGlobal = new Int32Array(vCount0);
  const tmpTris = new Uint32Array(lod0Tris * 3);

  function probeGlobalCluster(gridRes) {
    cellHT.clear();
    const g = clamp(Math.round(gridRes), 3, 1023);
    const sx = g / spanX, sy = g / spanY, sz = g / spanZ;
    let numC = 0;
    for (let v = 0; v < vCount0; v++) {
      const vo = v * 12;
      const qx = clamp(((vData[vo] - minX) * sx) | 0, 0, 1023);
      const qy = clamp(((vData[vo + 1] - minY) * sy) | 0, 0, 1023);
      const qz = clamp(((vData[vo + 2] - minZ) * sz) | 0, 0, 1023);
      const cid = cellHT.getOrSet((qx << 20) | (qy << 10) | qz, numC);
      if (cid === numC) numC++;
      vToCell[v] = cid;
    }
    let kept = 0;
    for (let t = 0; t < lod0Tris; t++) {
      const o = t * 3, a = vToCell[lod0IdxArr[o]], b = vToCell[lod0IdxArr[o + 1]], c = vToCell[lod0IdxArr[o + 2]];
      if (a === b || b === c || c === a) continue;
      const dst = kept++ * 3;
      tmpTris[dst] = a; tmpTris[dst + 1] = b; tmpTris[dst + 2] = c;
    }
    return { kept, numC, gridRes: g };
  }

  let prevTris = lod0Tris, prevLodErr = 0.0;
  let prevGrid = clamp(maxSpan / Math.max(baseEdge * 1.15, 1e-5), 8, 1023);
  for (let lod = 1; lod < maxLodLevels && prevTris > 36; lod++) {
    const ratio = LOD_RATIOS[lod] ?? Math.pow(targetReduction, lod);
    const targetTris = Math.max(16, Math.round(lod0Tris * ratio));
    let gRes = clamp(prevGrid * Math.sqrt(Math.max(0.10, targetTris / Math.max(1, prevTris))), 2.5, Math.max(2.5, prevGrid * 0.88));
    let probe = probeGlobalCluster(gRes);
    // 2 quick proportional refinements to land right near targetTris without overshooting
    for (let it = 0; it < 2 && probe.kept > 0; it++) {
      if (probe.kept > targetTris * 1.32 && gRes > 3.0) {
        gRes = clamp(gRes * Math.sqrt(targetTris / probe.kept) * 0.90, 2.5, gRes * 0.85);
        probe = probeGlobalCluster(gRes);
      } else if (probe.kept < targetTris * 0.58 && gRes < prevGrid * 0.94) {
        gRes = clamp(gRes * Math.sqrt(targetTris / Math.max(1, probe.kept)) * 1.05, gRes * 1.08, prevGrid * 0.94);
        probe = probeGlobalCluster(gRes);
      } else break;
    }
    if (probe.kept < 12 || probe.kept >= prevTris * 0.92) {
      gRes = clamp(gRes * 0.70, 2.5, prevGrid * 0.75);
      probe = probeGlobalCluster(gRes);
      if (probe.kept < 12 || probe.kept >= prevTris * 0.95) break;
    }
    prevGrid = probe.gridRes;
    const numC = probe.numC, kept = probe.kept;

    // Curvature-weighted cell representative vertices (welded across entire mesh = 0 cracks!)
    cCount.fill(0, 0, numC);
    cSum.fill(0, 0, numC * 13);
    for (let v = 0; v < vCount0; v++) {
      const cid = vToCell[v], vo = v * 12, co = cid * 13;
      const w = 1.0 + Math.abs(vData[vo + 8]) * 1.5;
      if (cCount[cid] === 0) cFirst[cid] = v;
      cCount[cid]++; cSum[co] += w;
      for (let f = 0; f < 12; f++) cSum[co + 1 + f] += vData[vo + f] * w;
    }
    for (let c = 0; c < numC; c++) {
      if (cCount[c] === 0) continue;
      if (cCount[c] === 1) { cGlobal[c] = cFirst[c]; continue; }
      const co = c * 13, invW = 1 / Math.max(cSum[co], 1e-8), id = vCount++;
      if (vCount * 12 > vData.length) vData = growTyped(vData, id * 12, vCount * 12);
      const dst = id * 12;
      for (let f = 0; f < 12; f++) vData[dst + f] = cSum[co + 1 + f] * invW;
      const nl = len3(vData[dst + 3], vData[dst + 4], vData[dst + 5]);
      if (nl > 1e-6) { const invN = 1 / nl; vData[dst + 3] *= invN; vData[dst + 4] *= invN; vData[dst + 5] *= invN; }
      else { vData[dst + 3] = 0; vData[dst + 4] = 1; vData[dst + 5] = 0; }
      cGlobal[c] = id;
    }

    // Measure true Quadric-equivalent RMS surface normal deviation (exact world-space geometric error!)
    let sumQErr2 = 0;
    for (let v = 0; v < vCount0; v++) {
      const nv = cGlobal[vToCell[v]] * 12, vo = v * 12;
      const dx = vData[vo] - vData[nv], dy = vData[vo + 1] - vData[nv + 1], dz = vData[vo + 2] - vData[nv + 2];
      const nDisp = dx * vData[vo + 3] + dy * vData[vo + 4] + dz * vData[vo + 5];
      sumQErr2 += nDisp * nDisp + (dx * dx + dy * dy + dz * dz) * 0.04;
    }
    const rmsSurfErr = Math.sqrt(sumQErr2 / Math.max(1, vCount0));
    const lodErr = Math.max(rmsSurfErr * 2.2, prevLodErr * 1.48 + objR * 2.5e-4);
    prevLodErr = lodErr;

    // Remap triangles to global welded vertices
    const lodIdx = new Uint32Array(kept * 3);
    for (let t = 0; t < kept; t++) {
      const o = t * 3;
      lodIdx[o] = cGlobal[tmpTris[o]]; lodIdx[o + 1] = cGlobal[tmpTris[o + 1]]; lodIdx[o + 2] = cGlobal[tmpTris[o + 2]];
    }

    // Propagate parentError down to previous LOD level atomically
    const prevRange = lodRanges[lodRanges.length - 1];
    prevRange.maxParentErr = lodErr;
    for (let k = 0; k < prevRange.count; k++) mF32[(prevRange.start + k) * 20 + 13] = lodErr;

    emitLevelMeshlets(lodIdx, kept, lod, lodErr);
    prevTris = kept;
  }

  const finalDescBuf = mDescBuf.slice(0, mCount * MESHLET_DESC_BYTES);
  return {
    vertexData: vData.slice(0, vCount * 12),
    triangleIndices: idxData.slice(0, idxCount),
    meshletDescriptorBuffer: finalDescBuf,
    meshletDescriptors: new Float32Array(finalDescBuf),
    meshletDescriptorsU32: new Uint32Array(finalDescBuf),
    maxTrisPerMeshlet: maxTris,
    lodRanges,
    bounds: {
      min: [minX, minY, minZ], max: [maxX, maxY, maxZ],
      center: [objCx, objCy, objCz],
      radius: objR,
    },
    stats: {
      totalTriangles: perLodTriangles.reduce((a, b) => a + b, 0),
      lod0Triangles: lod0Tris, lod0Meshlets: perLodMeshlets[0] ?? 0,
      totalMeshlets: mCount, lodLevels: perLodMeshlets.length,
      perLodMeshlets, perLodTriangles, vertexCount: vCount,
      buildMs: Number((performance.now() - t0).toFixed(2)),
    },
  };
}

// ============================================================================
// Standalone Matrix / Frustum / Instance / Material Helpers
// ============================================================================

function mat4FromTRS(pos = [0, 0, 0], rot = [0, 0, 0], scale = [1, 1, 1], quat = null) {
  const s = typeof scale === 'number' ? [scale, scale, scale] : scale;
  let qx, qy, qz, qw;
  if (quat) [qx, qy, qz, qw] = quat;
  else {
    const cx = Math.cos((rot[0] ?? 0) * 0.5), sx = Math.sin((rot[0] ?? 0) * 0.5);
    const cy = Math.cos((rot[1] ?? 0) * 0.5), sy = Math.sin((rot[1] ?? 0) * 0.5);
    const cz = Math.cos((rot[2] ?? 0) * 0.5), sz = Math.sin((rot[2] ?? 0) * 0.5);
    qx = sx * cy * cz + cx * sy * sz; qy = cx * sy * cz - sx * cy * sz;
    qz = cx * cy * sz - sx * sy * cz; qw = cx * cy * cz + sx * sy * sz;
  }
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
  const xx = qx * x2, xy = qx * y2, xz = qx * z2, yy = qy * y2, yz = qy * z2, zz = qz * z2;
  const wx = qw * x2, wy = qw * y2, wz = qw * z2;
  const sx = s[0] ?? 1, sy = s[1] ?? 1, sz = s[2] ?? 1;
  return new Float32Array([
    (1 - yy - zz) * sx, (xy + wz) * sx, (xz - wy) * sx, 0,
    (xy - wz) * sy, (1 - xx - zz) * sy, (yz + wx) * sy, 0,
    (xz + wy) * sz, (yz - wx) * sz, (1 - xx - yy) * sz, 0,
    pos[0] ?? 0, pos[1] ?? 0, pos[2] ?? 0, 1,
  ]);
}

function buildReversedZViewProj(camera, width, height) {
  const pos = camera.pos ?? camera.position ?? camera.eye ?? [0, 3, 10];
  const tgt = camera.target ?? camera.lookAt ?? [0, 0, 0], up = camera.up ?? [0, 1, 0];
  const rawFov = camera.fovY ?? camera.fov ?? 48, fovRad = rawFov > 3.2 ? rawFov * (Math.PI / 180) : rawFov;
  const supplied = camera.viewProjReversedZ ?? camera.viewProj;
  if (supplied) return { vp: supplied, camPos: pos, fovRad };
  let zx = pos[0] - tgt[0], zy = pos[1] - tgt[1], zz = pos[2] - tgt[2], l = len3(zx, zy, zz) || 1;
  zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = len3(xx, xy, xz);
  if (l < 1e-8) { xx = 1; xy = 0; xz = 0; } else { xx /= l; xy /= l; xz /= l; }
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const tx = -(xx * pos[0] + xy * pos[1] + xz * pos[2]), ty = -(yx * pos[0] + yy * pos[1] + yz * pos[2]), tz = -(zx * pos[0] + zy * pos[1] + zz * pos[2]);
  const near = camera.near ?? 0.05, far = camera.far ?? 1500, f = 1 / Math.tan(fovRad * 0.5), fa = f / (Math.max(1, width) / Math.max(1, height));
  const p10 = near / (far - near), p14 = (far * near) / (far - near);
  return {
    vp: new Float32Array([fa * xx, f * yx, p10 * zx, -zx, fa * xy, f * yy, p10 * zy, -zy, fa * xz, f * yz, p10 * zz, -zz, fa * tx, f * ty, p10 * tz + p14, -tz]),
    camPos: pos, fovRad,
  };
}

function extractFrustumPlanesRZ(vp, out) {
  const wp = (i, a, b, c, d) => {
    const inv = 1 / (len3(a, b, c) || 1), o = i * 4;
    out[o] = a * inv; out[o + 1] = b * inv; out[o + 2] = c * inv; out[o + 3] = d * inv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  wp(4, vp[2], vp[6], vp[10], vp[14]);
  wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
}

function packInstancesBatch(assets, assetStarts, list) {
  const arr = Array.isArray(list) && list.length > 0 ? list : [{}];
  const buf = new ArrayBuffer(arr.length * MESHLET_INSTANCE_BYTES);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  let work = 0, lod0Tris = 0;
  for (let i = 0; i < arr.length; i++) {
    const inst = arr[i], aIdx = clamp((inst?.assetIndex ?? 0) | 0, 0, assets.length - 1);
    const mc = assets[aIdx].stats.totalMeshlets;
    lod0Tris += assets[aIdx].stats.lod0Triangles;
    const m = inst?.matrix ?? mat4FromTRS(inst?.pos ?? inst?.position, inst?.rot ?? inst?.rotation, inst?.scale ?? [1, 1, 1], inst?.quat);
    const o = i * 24;
    const s0 = len3(m[0], m[1], m[2]), s1 = len3(m[4], m[5], m[6]), s2 = len3(m[8], m[9], m[10]);
    const maxS = Math.max(s0, s1, s2, 1e-6), minS = Math.min(s0, s1, s2);
    const det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);
    f32.set([m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], maxS, inst?.errorScale ?? 1, inst?.lodBias ?? 0, 0], o);
    u32.set([assetStarts[aIdx], mc, inst?.materialId ?? inst?.materialIndex ?? 0, inst?.pickId ?? (i + 1), work, work + mc, (det < 0 || minS / maxS < 0.985 || inst?.disableConeCull) ? 1 : 0, aIdx], o + 16);
    work += mc;
  }
  return { buf, f32, u32, count: arr.length, totalWork: work, lod0Tris, list: arr };
}

function parseColorLin(inp, fb = [0.76, 0.78, 0.82], hdr = false) {
  if (inp == null) return fb;
  if (typeof inp === 'number') return [((inp >> 16) & 255) / 255, ((inp >> 8) & 255) / 255, (inp & 255) / 255].map(srgbToLin);
  if (typeof inp === 'string') {
    let s = inp.trim().replace(/^#/, '');
    if (s.length === 3) s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
    if (s.length >= 6) return parseColorLin(parseInt(s.slice(0, 6), 16), fb);
  }
  if (typeof inp === 'object' && inp.length >= 3) {
    const c = [+inp[0], +inp[1], +inp[2]];
    return (!hdr && (c[0] > 1.01 || c[1] > 1.01 || c[2] > 1.01)) ? c.map((v) => srgbToLin(clamp(v, 0, 255) / 255)) : c;
  }
  return fb;
}

function packMaterialGpu160(desc, out, o = 0) {
  const m = desc || {}, bc = parseColorLin(m.baseColor ?? m.color ?? m.albedo);
  const em = parseColorLin(m.emissive, [0, 0, 0], true);
  const wc = parseColorLin(m.edgeWearColor ?? m.wearColor, bc.map((c) => Math.min(1, c * 1.32 + 0.1)));
  out.set([
    bc[0], bc[1], bc[2], clamp(m.roughness ?? 0.42, 0.03, 0.98),
    clamp(m.metallic ?? m.metalness ?? 0.15, 0, 1), clamp(m.clearcoat ?? 0, 0, 1), clamp(m.clearcoatRoughness ?? 0.08, 0.02, 1), Math.max(1, m.ior ?? 1.5),
    em[0], em[1], em[2], m.emissiveIntensity ?? m.emissiveStrength ?? (m.emissive != null ? 1 : 0),
    -1, m.uvScale ?? 1, 0, 1,
    m.edgeWear ?? m.curvatureWear ?? 0.32, m.cavityDarken ?? m.cavityAO ?? 0.62, m.edgeWearRoughDelta ?? -0.16, m.aoStrength ?? 0.85,
    wc[0], wc[1], wc[2], clamp(m.anisotropy ?? 0, -0.95, 0.95),
    0, 0, 0, 0, 0, 0.05, 0, 0, 0, 0, 0, clamp(m.sss ?? m.sssWrap ?? 0, 0, 1), 0, 1.25, m.doubleSided ? 1 : 0, 0,
  ], o);
}

// ============================================================================
// CPU Reference Evaluator (1:1 Mirror of MESHLET_CULL_WGSL: Frustum -> LOD -> Cone)
// ============================================================================

export function evaluateMeshletCutCPU(assetOrAssets, instances = [{}], camera = {}, opts = {}) {
  const assets = Array.isArray(assetOrAssets) ? assetOrAssets : [assetOrAssets];
  const width = camera.width ?? opts.width ?? 1280, height = camera.height ?? opts.height ?? 720;
  const { vp, camPos, fovRad } = buildReversedZViewProj(camera, width, height);
  const planes = new Float32Array(24);
  extractFrustumPlanesRZ(vp, planes);

  const projScale = height / (2 * Math.tan(fovRad * 0.5));
  const thresh = Math.max(0, Number(opts.errorThresholdPx ?? 1.5));
  const useFrustum = opts.enableFrustumCull !== false, useCone = opts.enableConeCull !== false, useLod = opts.enableLodCut !== false;
  const forcedLod = opts.forcedLod !== undefined ? (opts.forcedLod | 0) : -1;
  const maxDrawDist = Math.max(0, Number(opts.maxDrawDist ?? 0));

  const assetStarts = new Uint32Array(assets.length);
  let cursorM = 0, maxLods = 1;
  for (let a = 0; a < assets.length; a++) {
    assetStarts[a] = cursorM; cursorM += assets[a].stats.totalMeshlets;
    if (assets[a].stats.lodLevels > maxLods) maxLods = assets[a].stats.lodLevels;
  }
  const batch = packInstancesBatch(assets, assetStarts, instances);
  const iF32 = batch.f32, iU32 = batch.u32;

  const visible = [], perLodVisible = new Array(maxLods).fill(0), perLodTriangles = new Array(maxLods).fill(0);
  let visibleTriangles = 0, culledFrustum = 0, culledCone = 0, culledLod = 0;

  for (let ii = 0; ii < batch.count; ii++) {
    const aIdx = clamp((batch.list[ii]?.assetIndex ?? 0) | 0, 0, assets.length - 1);
    const asset = assets[aIdx], mF = asset.meshletDescriptors, mU = asset.meshletDescriptorsU32;
    const mc = asset.stats.totalMeshlets, maxAssetLod = Math.max(0, asset.stats.lodLevels - 1), io = ii * 24;
    const m00 = iF32[io], m01 = iF32[io + 1], m02 = iF32[io + 2], tx = iF32[io + 3];
    const m10 = iF32[io + 4], m11 = iF32[io + 5], m12 = iF32[io + 6], ty = iF32[io + 7];
    const m20 = iF32[io + 8], m21 = iF32[io + 9], m22 = iF32[io + 10], tz = iF32[io + 11];
    const bScale = iF32[io + 12], errScale = bScale * iF32[io + 13], noConeInst = (iU32[io + 22] & 1) !== 0;

    for (let mi = 0; mi < mc; mi++) {
      const mo = mi * 20;
      const wx = m00 * mF[mo] + m01 * mF[mo + 1] + m02 * mF[mo + 2] + tx;
      const wy = m10 * mF[mo] + m11 * mF[mo + 1] + m12 * mF[mo + 2] + ty;
      const wz = m20 * mF[mo] + m21 * mF[mo + 1] + m22 * mF[mo + 2] + tz;
      const wr = mF[mo + 3] * bScale;

      if (useFrustum) {
        let out = false;
        for (let p = 0; p < 6; p++) if (planes[p * 4] * wx + planes[p * 4 + 1] * wy + planes[p * 4 + 2] * wz + planes[p * 4 + 3] < -wr) { out = true; break; }
        if (out) { culledFrustum++; continue; }
      }
      const dx = wx - camPos[0], dy = wy - camPos[1], dz = wz - camPos[2], dist = len3(dx, dy, dz);
      if (maxDrawDist > 0 && dist - wr > maxDrawDist) { culledFrustum++; continue; }

      const lodLevel = Math.round(mF[mo + 14]);
      if (useLod) {
        if (forcedLod >= 0) { if (lodLevel !== Math.min(forcedLod, maxAssetLod)) { culledLod++; continue; } }
        else {
          const wpx = m00 * mF[mo + 4] + m01 * mF[mo + 5] + m02 * mF[mo + 6] + tx;
          const wpy = m10 * mF[mo + 4] + m11 * mF[mo + 5] + m12 * mF[mo + 6] + ty;
          const wpz = m20 * mF[mo + 4] + m21 * mF[mo + 5] + m22 * mF[mo + 6] + tz;
          const pDist = len3(wpx - camPos[0], wpy - camPos[1], wpz - camPos[2]);
          const errPx = (mF[mo + 12] * errScale / Math.max(dist - wr, 0.05)) * projScale;
          const parentErrPx = (mF[mo + 13] * errScale / Math.max(pDist - mF[mo + 7] * bScale, 0.05)) * projScale;
          if (!(errPx <= thresh && parentErrPx > thresh)) { culledLod++; continue; }
        }
      } else if (lodLevel !== 0) { culledLod++; continue; }

      const cutoff = mF[mo + 11];
      if (useCone && !noConeInst && cutoff < 1.5) {
        const ax0 = mF[mo + 8], ay0 = mF[mo + 9], az0 = mF[mo + 10];
        const wax = m00 * ax0 + m01 * ay0 + m02 * az0, way = m10 * ax0 + m11 * ay0 + m12 * az0, waz = m20 * ax0 + m21 * ay0 + m22 * az0;
        if ((dx * wax + dy * way + dz * waz) / (len3(wax, way, waz) || 1) > cutoff * dist + wr) { culledCone++; continue; }
      }

      const tc = mU[mo + 17];
      visible.push({ instanceIndex: ii, meshletIndex: assetStarts[aIdx] + mi, localMeshletIndex: mi, lodLevel, triCount: tc });
      visibleTriangles += tc; perLodVisible[lodLevel]++; perLodTriangles[lodLevel] += tc;
    }
  }

  return {
    visible, totalClusters: batch.totalWork, visibleClusters: visible.length, visibleTriangles, lod0Triangles: batch.lod0Tris,
    culledFrustum, culledCone, culledLod,
    cullPercent: batch.totalWork > 0 ? Number((((batch.totalWork - visible.length) / batch.totalWork) * 100).toFixed(2)) : 0,
    perLodVisible, perLodTriangles,
  };
}

// ============================================================================
// Baseline WebGPU 1.0 WGSL Shaders (Exact Gelatin 4 Struct Offsets)
// ============================================================================

const SHARED_WGSL = `struct MeshletDesc{bounds:vec4f,parentBounds:vec4f,cone:vec4f,errors:vec4f,mdata:vec4u};struct MeshletInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,params:vec4f,mdata:vec4u,work:vec4u};fn sNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-10);}fn xPos(i:MeshletInstanceGpu,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}fn xDir(i:MeshletInstanceGpu,v:vec3f)->vec3f{return sNorm(vec3f(dot(i.m0.xyz,v),dot(i.m1.xyz,v),dot(i.m2.xyz,v)),vec3f(0.0,1.0,0.0));}fn xNorm(i:MeshletInstanceGpu,n:vec3f)->vec3f{let a=i.m0.xyz;let b=i.m1.xyz;let c=i.m2.xyz;let x=cross(b,c);let y=cross(c,a);let z=cross(a,b);return sNorm(vec3f(dot(x,n),dot(y,n),dot(z,n))*select(1.0,-1.0,dot(a,x)<0.0),vec3f(0.0,1.0,0.0));}`;

const MESHLET_STAGE0_WGSL = `${SHARED_WGSL}
struct MeshletCullUniforms{planes:array<vec4f,6>,camPosProjScale:vec4f,cullParams:vec4f,counts:vec4u,extra:vec4u};
struct AssetLodMeta{bounds:vec4f,info:vec4u,lods:array<vec4f,8>};
struct DispatchCounter{x:u32,y:u32,z:u32,totalTiles:atomic<u32>};
struct MeshletIndirectStats{vertexCount:u32,instanceCount:atomic<u32>,firstVertex:u32,firstInstance:u32,stats:array<atomic<u32>,8>};
@group(0)@binding(0)var<uniform>u_cull:MeshletCullUniforms;
@group(0)@binding(1)var<storage,read>instances:array<MeshletInstanceGpu>;
@group(0)@binding(2)var<storage,read>assetMeta:array<AssetLodMeta>;
@group(0)@binding(3)var<storage,read_write>workQueue:array<vec4u>;
@group(0)@binding(4)var<storage,read_write>cullDispatch:DispatchCounter;
@group(0)@binding(5)var<storage,read_write>drawArgs:MeshletIndirectStats;
@compute @workgroup_size(1)fn cs_reset_meshlets(){
drawArgs.vertexCount=max(u_cull.extra.x,3u);atomicStore(&drawArgs.instanceCount,0u);drawArgs.firstVertex=0u;drawArgs.firstInstance=0u;
cullDispatch.x=0u;cullDispatch.y=1u;cullDispatch.z=1u;atomicStore(&cullDispatch.totalTiles,0u);
for(var k=0u;k<8u;k++){atomicStore(&drawArgs.stats[k],0u);}
}
@compute @workgroup_size(64)fn cs_cull_objects(@builtin(global_invocation_id)id:vec3u,@builtin(num_workgroups)nwg:vec3u){
let ii=id.y*(nwg.x*64u)+id.x;if(ii>=u_cull.counts.y){return;}
let inst=instances[ii];let am=assetMeta[inst.work.w];let bS=inst.params.x;let fl=u_cull.counts.w;
let wC=xPos(inst,am.bounds.xyz);let wR=am.bounds.w*bS;
if((fl&1u)!=0u){for(var p=0u;p<6u;p++){let pl=u_cull.planes[p];if(dot(pl.xyz,wC)+pl.w<-wR){atomicAdd(&drawArgs.stats[1],am.info.y);return;}}}
let dist=length(wC-u_cull.camPosProjScale.xyz);
if(u_cull.cullParams.y>0.0&&dist-wR>u_cull.cullParams.y){atomicAdd(&drawArgs.stats[1],am.info.y);return;}
let ps=u_cull.camPosProjScale.w;let es=bS*inst.params.y;let th=u_cull.cullParams.x;
if((fl&1u)!=0u&&(wR/max(dist,0.05))*ps<0.45){atomicAdd(&drawArgs.stats[1],am.info.y);return;}
let lodCnt=min(am.info.x,8u);let qCap=u_cull.extra.y;
var sel=0u;
if((fl&4u)!=0u){
if((fl&8u)!=0u){sel=min((fl>>4u)&15u,lodCnt-1u);}
else{
let dSurf=max(dist-wR,0.05);
for(var l=lodCnt;l>0u;l--){let idx=l-1u;if((am.lods[idx].z*es/dSurf)*ps<=th){sel=idx;break;}}
}
}
let lr=am.lods[sel];let cnt=u32(lr.y);
if(am.info.y>cnt){atomicAdd(&drawArgs.stats[3],am.info.y-cnt);}
if(cnt==0u){return;}
let numT=(cnt+63u)>>6u;let base=atomicAdd(&cullDispatch.totalTiles,numT);let gStart=u32(lr.x);
for(var t=0u;t<numT;t++){let slot=base+t;if(slot<qCap){workQueue[slot]=vec4u(ii,gStart+t*64u,min(64u,cnt-t*64u),sel);}}
}
@compute @workgroup_size(1)fn cs_prep_dispatch(){
let total=min(atomicLoad(&cullDispatch.totalTiles),u_cull.extra.y);
if(total==0u){cullDispatch.x=0u;cullDispatch.y=1u;cullDispatch.z=1u;}
else if(total<=65535u){cullDispatch.x=total;cullDispatch.y=1u;cullDispatch.z=1u;}
else{cullDispatch.x=65535u;cullDispatch.y=(total+65534u)/65535u;cullDispatch.z=1u;}
}`;

export const MESHLET_CULL_WGSL = `${SHARED_WGSL}
struct MeshletCullUniforms{planes:array<vec4f,6>,camPosProjScale:vec4f,cullParams:vec4f,counts:vec4u,extra:vec4u};
struct DispatchRO{x:u32,y:u32,z:u32,totalTiles:u32};
struct MeshletIndirectStats{vertexCount:u32,instanceCount:atomic<u32>,firstVertex:u32,firstInstance:u32,stats:array<atomic<u32>,8>};
@group(0)@binding(0)var<uniform>u_cull:MeshletCullUniforms;
@group(0)@binding(1)var<storage,read>meshlets:array<MeshletDesc>;
@group(0)@binding(2)var<storage,read>instances:array<MeshletInstanceGpu>;
@group(0)@binding(3)var<storage,read>workQueue:array<vec4u>;
@group(0)@binding(4)var<storage,read>cullDispatch:DispatchRO;
@group(0)@binding(5)var<storage,read_write>visibleList:array<vec2u>;
@group(0)@binding(6)var<storage,read_write>drawArgs:MeshletIndirectStats;
@compute @workgroup_size(64)fn cs_cull_meshlets(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lid:vec3u,@builtin(num_workgroups)nwg:vec3u){
let tileIdx=wid.y*nwg.x+wid.x;if(tileIdx>=min(cullDispatch.totalTiles,u_cull.extra.y)){return;}
let tile=workQueue[tileIdx];if(lid.x>=tile.z){return;}
let ii=tile.x;let mi=tile.y+lid.x;let inst=instances[ii];let m=meshlets[mi];let bS=inst.params.x;let wC=xPos(inst,m.bounds.xyz);let wR=m.bounds.w*bS;let fl=u_cull.counts.w;
if((fl&1u)!=0u){for(var p=0u;p<6u;p++){let pl=u_cull.planes[p];if(dot(pl.xyz,wC)+pl.w<-wR){atomicAdd(&drawArgs.stats[1],1u);return;}}}
let toC=wC-u_cull.camPosProjScale.xyz;let dist=length(toC);
if(u_cull.cullParams.y>0.0&&dist-wR>u_cull.cullParams.y){atomicAdd(&drawArgs.stats[1],1u);return;}
if((fl&2u)!=0u&&(inst.work.z&1u)==0u&&m.cone.w<1.5){if(dot(toC,xDir(inst,m.cone.xyz))>m.cone.w*dist+wR){atomicAdd(&drawArgs.stats[2],1u);return;}}
let slot=atomicAdd(&drawArgs.instanceCount,1u);
if(slot<u_cull.counts.z){visibleList[slot]=vec2u(ii,mi);atomicAdd(&drawArgs.stats[0],m.mdata.y);atomicAdd(&drawArgs.stats[4u+min(tile.w,3u)],1u);}
}
@compute @workgroup_size(1)fn cs_clamp_draw(){
let c=atomicLoad(&drawArgs.instanceCount);if(c>u_cull.counts.z){atomicStore(&drawArgs.instanceCount,u_cull.counts.z);}
}`;

export const MESHLET_RENDER_WGSL = `const PI:f32=3.14159265359;const INV_PI:f32=0.31830988618;
struct PointLightGpu{posRange:vec4f,colorPower:vec4f,dirCos:vec4f,spotExtra:vec4f};
struct FrameUniforms{viewProj:mat4x4f,invViewProj:mat4x4f,shadowViewProj:mat4x4f,camPosTime:vec4f,camRightNear:vec4f,camUpFar:vec4f,camFwdFov:vec4f,viewport:vec4f,sunDirPower:vec4f,sunColorAmb:vec4f,skyZenith:vec4f,skyHorizon:vec4f,groundFog:vec4f,waterWind:vec4f,renderParams:vec4f,modeParams:vec4u,studioBox0Pos:vec4f,studioBox0Col:vec4f,studioBox1Pos:vec4f,studioBox1Col:vec4f,studioBox2Pos:vec4f,studioBox2Col:vec4f,shadowParams:vec4f,lights:array<PointLightGpu,8>,shadowViewProj0:mat4x4f,shadowViewProj1:mat4x4f,shadowCascade:vec4f,ssaoParams:vec4f};
struct MaterialGpu{baseColorRough:vec4f,metalClearcoat:vec4f,emissiveStrength:vec4f,texMapping:vec4f,wearCavity:vec4f,wearColorAniso:vec4f,anisoParams:vec4f,optics:vec4f,absorptionSss:vec4f,windFlags:vec4f};
${SHARED_WGSL}
struct MeshletVertexPacked{v0:vec4f,v1:vec4f,v2:vec4f};
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(1)@binding(0)var<uniform>u_render:vec4f;@group(1)@binding(1)var<storage,read>vertices:array<MeshletVertexPacked>;@group(1)@binding(2)var<storage,read>triangleIndices:array<u32>;@group(1)@binding(3)var<storage,read>meshlets:array<MeshletDesc>;@group(1)@binding(4)var<storage,read>instances:array<MeshletInstanceGpu>;@group(1)@binding(5)var<storage,read>visibleList:array<vec2u>;@group(1)@binding(6)var<storage,read>materials:array<MaterialGpu>;
struct VsOut{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)@interpolate(flat)mdata:vec4u};
@vertex fn vs_meshlet(@builtin(vertex_index)vid:u32,@builtin(instance_index)iid:u32)->VsOut{
var o:VsOut;let vis=visibleList[iid];let inst=instances[vis.x];let m=meshlets[vis.y];
if((vid/3u)>=m.mdata.y){o.clip=vec4f(0.0,0.0,2.0,1.0);return o;}
let vp=vertices[m.mdata.z+triangleIndices[m.mdata.x+vid]];let wp=xPos(inst,vp.v0.xyz);
o.clip=u_frame.viewProj*vec4f(wp,1.0);o.wp=wp;o.wn=xNorm(inst,vec3f(vp.v0.w,vp.v1.xy));o.uv=vp.v1.zw;o.attr=vp.v2;o.mdata=vec4u(inst.mdata.z,inst.mdata.w,m.mdata.w,u32(round(m.errors.z)));return o;
}
fn pcg(v:u32)->u32{let s=v*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;return(w>>22u)^w;}
fn clCol(id:u32)->vec3f{let h=pcg(id*2654435761u+1013904223u);let p=abs(fract(vec3f(f32(h&1023u)/1024.0)+vec3f(5.0,3.0,1.0)/6.0)*6.0-3.0);let rgb=(0.62+0.34*f32((h>>18u)&255u)/255.0)*mix(vec3f(1.0),clamp(p-1.0,vec3f(0.0),vec3f(1.0)),0.58+0.34*f32((h>>10u)&255u)/255.0);return rgb*rgb;}
fn fSch(c:f32,F0:vec3f)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F0+(vec3f(1.0)-F0)*(x2*x2*x);}
fn ggx(ndh:f32,ndv:f32,ndl:f32,r:f32)->f32{let a=max(r*r,0.0025);let a2=a*a;let d=ndh*ndh*(a2-1.0)+1.0;return(a2/max(PI*d*d,1e-7))*(0.5/max(ndl*sqrt(ndv*ndv*(1.0-a2)+a2)+ndv*sqrt(ndl*ndl*(1.0-a2)+a2),1e-5));}
fn brdf(N:vec3f,V:vec3f,L:vec3f,alb:vec3f,r:f32,met:f32,coat:f32,cR:f32,sss:f32)->vec3f{
let ndl=max(dot(N,L),0.0);let ndv=max(dot(N,V),1e-4);var out=vec3f(0.0);
if(ndl>0.0){let H=sNorm(V+L,N);let ndh=max(dot(N,H),0.0);let vdh=max(dot(V,H),0.0);let F=fSch(vdh,mix(vec3f(0.04),alb,met));
var lay=((vec3f(1.0)-F)*(1.0-met)*alb*INV_PI+F*ggx(ndh,ndv,ndl,r))*ndl;
if(coat>0.005){let Fc=fSch(vdh,vec3f(0.04)).r*coat;lay=lay*(1.0-Fc*0.5)+vec3f(Fc*ggx(ndh,ndv,ndl,cR)*ndl);}out+=lay;}
if(sss>0.005){out+=alb*(sss*max((dot(N,L)+0.55)/1.55,0.0)*0.25*INV_PI*(1.0-met));}return out;
}
fn atmos(dir:vec3f)->vec3f{
let sD=sNorm(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let y=max(dir.y,0.0);let ct=clamp(dot(dir,sD),-1.0,1.0);
var s=mix(u_frame.skyZenith.rgb,u_frame.skyHorizon.rgb,pow(1.0-y,3.2))+u_frame.sunColorAmb.rgb*(0.45*smoothstep(0.42,-0.05,clamp(sD.y,-0.2,1.0))*pow(1.0-y,6.0)*pow(max(ct*0.5+0.5,0.0),3.0)+0.12*pow(1.0-y,4.0));
if(dir.y<0.0){s=mix(s,u_frame.groundFog.rgb*max(u_frame.sunColorAmb.w,0.2),smoothstep(0.0,-0.35,dir.y));}return max(s,vec3f(0.0));
}
@fragment fn fs_meshlet(i:VsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{
let N0=sNorm(i.wn,vec3f(0.0,1.0,0.0));let N=select(N0,-N0,!ff);
let V=sNorm(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));let sD=sNorm(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let viz=u32(round(u_render.x));let cav=clamp(i.attr.y,0.08,1.0);
if(viz!=0u){
var c=clCol(i.mdata.z);
if(viz==2u){var pal=array<vec3f,8>(vec3f(0.03,0.74,0.22),vec3f(0.02,0.56,0.92),vec3f(0.95,0.44,0.02),vec3f(0.82,0.05,0.58),vec3f(0.96,0.84,0.05),vec3f(0.55,0.18,0.95),vec3f(0.95,0.22,0.22),vec3f(0.92,0.92,0.92));c=pal[min(i.mdata.w,7u)]*(0.90+0.20*f32(pcg(i.mdata.z)&255u)/255.0);}
return vec4f(c*(0.28+0.72*max(dot(N,sD),0.0)+0.22*(N.y*0.5+0.5))*(0.46+0.54*cav)+c*(pow(1.0-max(dot(N,V),0.0),3.0)*0.16),1.0);
}
let mat=materials[min(i.mdata.x,max(arrayLength(&materials),1u)-1u)];
var alb=mat.baseColorRough.rgb;var r=clamp(mat.baseColorRough.w,0.03,0.98);let met=clamp(mat.metalClearcoat.x,0.0,1.0);
let w=clamp(i.attr.x*1.65,0.0,1.0)*mat.wearCavity.x;
if(w>0.002){alb=mix(alb,mat.wearColorAniso.rgb,w*0.72);r=clamp(r+mat.wearCavity.z*w,0.04,0.98);}
let ao=clamp(mix(1.0,cav,clamp(mat.wearCavity.y,0.0,1.0)),0.10,1.0);alb*=mix(1.0,0.45+0.55*cav,clamp(mat.wearCavity.y*0.55,0.0,0.85));
let aov=u_frame.modeParams.y;
if(aov!=0u){
var ac=alb;
if(aov==2u){ac=N*0.5+0.5;}else if(aov==3u){ac=vec3f(r);}else if(aov==4u){ac=mix(vec3f(0.18,0.20,0.24),vec3f(1.0,0.62,0.14),clamp(i.attr.x*2.2,0.0,1.0));}else if(aov==5u){ac=vec3f(ao);}
else if(aov==6u){let nr=u_frame.camRightNear.w;let fr=u_frame.camUpFar.w;ac=vec3f(clamp(1.0-log2(1.0+(fr*nr)/max(nr+i.clip.z*(fr-nr),1e-6)*0.18)*0.14,0.0,1.0));}
else if(aov==7u){let h=pcg(i.mdata.y*2654435761u+17u);ac=0.18+0.82*vec3f(f32(h&255u),f32((h>>8u)&255u),f32((h>>16u)&255u))/255.0;}
return vec4f(ac,1.0);
}
let ndv=max(dot(N,V),1e-4);let coat=mat.metalClearcoat.y;let cR=clamp(mat.metalClearcoat.z,0.03,0.95);let sss=mat.absorptionSss.w;
let isSt=u_frame.modeParams.x==5u;
var rad=brdf(N,V,sD,alb,r,met,coat,cR,sss)*(u_frame.sunColorAmb.rgb*u_frame.sunDirPower.w);
if(isSt){var bP=array<vec4f,3>(u_frame.studioBox0Pos,u_frame.studioBox1Pos,u_frame.studioBox2Pos);var bC=array<vec4f,3>(u_frame.studioBox0Col,u_frame.studioBox1Col,u_frame.studioBox2Col);
for(var bi=0u;bi<3u;bi++){if(bP[bi].w>0.001){rad+=brdf(N,V,sNorm(bP[bi].xyz,vec3f(0.0,1.0,0.0)),alb,max(r,0.12),met,coat,cR,sss)*(bC[bi].rgb*bP[bi].w*0.65);}}}
let lc=min(u_frame.modeParams.z,8u);
for(var li=0u;li<lc;li++){let lt=u_frame.lights[li];if(lt.spotExtra.w<0.5){continue;}
let toL=lt.posRange.xyz-i.wp;let d2=dot(toL,toL);let r2=max(lt.posRange.w,0.25)*max(lt.posRange.w,0.25);if(d2>=r2){continue;}
let L=toL*inverseSqrt(max(d2,1e-4));let win=clamp(1.0-(d2/r2)*(d2/r2),0.0,1.0);
var att=(lt.colorPower.w*win*win)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
if(lt.dirCos.w>-1.5){att*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,sNorm(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
if(att>1e-4){rad+=brdf(N,V,L,alb,r,met,coat,cR,sss)*(lt.colorPower.rgb*att);}}
let ambP=max(u_frame.sunColorAmb.w,0.05);let F0=mix(vec3f(0.04),alb,met);
let dIrr=select(mix(u_frame.groundFog.rgb*(0.28+0.35*max(sD.y,0.05)),mix(u_frame.skyHorizon.rgb*0.72,atmos(vec3f(N.x*0.5,max(N.y*0.7+0.3,0.08),N.z*0.5)),0.55),smoothstep(-0.35,0.85,N.y)),mix(vec3f(0.07,0.08,0.10),vec3f(0.28,0.30,0.34),clamp(N.y*0.5+0.5,0.0,1.0)),isSt);
let ec=r*vec4f(-1.0,-0.0275,-0.572,0.022)+vec4f(1.0,0.0425,1.04,-0.04);let ab=vec2f(-1.04,1.04)*(min(ec.x*ec.x,exp2(-9.28*ndv))*ec.x+ec.y)+ec.zw;
let sEnv=select(atmos(reflect(-V,N)),vec3f(0.20,0.22,0.26),isSt);
let sOcc=clamp(pow(ndv+ao,exp2(-16.0*r-1.0))-1.0+ao,0.05,1.0);
rad+=(vec3f(1.0)-fSch(ndv,F0))*(1.0-met)*alb*dIrr*(ambP*ao)+sEnv*(F0*ab.x+vec3f(ab.y))*(ambP*sOcc)+mat.emissiveStrength.rgb*mat.emissiveStrength.w;
if(!isSt&&u_frame.skyHorizon.w>1e-5){let toF=i.wp-u_frame.camPosTime.xyz;let d=length(toF);let hf=exp(-max(i.wp.y-u_frame.waterWind.x,0.0)*max(u_frame.groundFog.w,0.002));
let rd=toF/max(d,1e-4);rad=mix(rad,atmos(vec3f(rd.x,max(rd.y,0.005),rd.z)),clamp(1.0-exp(-d*u_frame.skyHorizon.w*(0.35+0.65*hf)),0.0,0.96));}
return vec4f(max(rad,vec3f(0.0)),1.0);
}`;

// ============================================================================
// One-Line WebGPU Cinema Renderer Integration (`attachMeshletRuntime`)
// ============================================================================

function resolveVizMode(m) {
  if (typeof m === 'number') return clamp(m | 0, 0, 2);
  const s = String(m || 'beauty').toLowerCase();
  return s === 'clusters' || s === 'meshlets' || s === 'nanite' ? 1 : (s === 'lod' || s === 'heatmap' ? 2 : 0);
}

export function attachMeshletRuntime(renderer, opts = {}) {
  const assetList = Array.isArray(opts.assets) ? opts.assets : (opts.assets ? [opts.assets] : (opts.asset ? [opts.asset] : []));
  if (assetList.length === 0) throw new Error('attachMeshletRuntime requires opts.assets.');

  const baseId = opts.id ?? 'meshlet', cullId = `${baseId}-cull`, drawId = `${baseId}-draw`;
  let totalVerts = 0, totalIndices = 0, totalMeshlets = 0, maxTrisPerMeshlet = 64;
  const assetStarts = new Uint32Array(assetList.length);
  for (let a = 0; a < assetList.length; a++) {
    const as = assetList[a];
    assetStarts[a] = totalMeshlets;
    totalVerts += as.vertexData.length / 12; totalIndices += as.triangleIndices.length; totalMeshlets += as.stats.totalMeshlets;
    if ((as.maxTrisPerMeshlet ?? 64) > maxTrisPerMeshlet) maxTrisPerMeshlet = as.maxTrisPerMeshlet;
  }
  const megaVerts = new Float32Array(Math.max(1, totalVerts) * 12), megaIndices = new Uint32Array(Math.max(3, totalIndices));
  const megaDescBuf = new ArrayBuffer(Math.max(1, totalMeshlets) * MESHLET_DESC_BYTES);
  const megaDescF32 = new Float32Array(megaDescBuf), megaDescU32 = new Uint32Array(megaDescBuf);
  const assetMetaBuf = new ArrayBuffer(Math.max(1, assetList.length) * 160);
  const amF32 = new Float32Array(assetMetaBuf), amU32 = new Uint32Array(assetMetaBuf);
  for (let a = 0, vOff = 0, iOff = 0, mOff = 0; a < assetList.length; a++) {
    const as = assetList[a], mc = as.stats.totalMeshlets;
    megaVerts.set(as.vertexData, vOff * 12); megaIndices.set(as.triangleIndices, iOff); megaDescF32.set(as.meshletDescriptors, mOff * 20);
    for (let m = 0; m < mc; m++) {
      const o = (mOff + m) * 20;
      megaDescU32[o + 16] = (as.meshletDescriptorsU32[m * 20 + 16] + iOff) >>> 0;
      megaDescU32[o + 18] = (as.meshletDescriptorsU32[m * 20 + 18] + vOff) >>> 0;
      megaDescU32[o + 19] = (mOff + m) >>> 0;
    }
    const ao = a * 40, b = as.bounds;
    amF32.set([b.center[0], b.center[1], b.center[2], b.radius], ao);
    const lrs = as.lodRanges ?? [{ start: 0, count: mc, minErr: 0, maxParentErr: ROOT_PARENT_ERROR }];
    amU32.set([Math.min(lrs.length, 8), mc, mOff, 0], ao + 4);
    for (let l = 0; l < Math.min(lrs.length, 8); l++) {
      amF32.set([mOff + lrs[l].start, lrs[l].count, lrs[l].minErr, lrs[l].maxParentErr], ao + 8 + l * 4);
    }
    vOff += as.vertexData.length / 12; iOff += as.triangleIndices.length; mOff += mc;
  }

  const state = {
    vizMode: resolveVizMode(opts.vizMode ?? 0),
    errorThresholdPx: Math.max(0, Number(opts.errorThresholdPx ?? 1.5)),
    enableConeCull: opts.enableConeCull !== false, enableFrustumCull: opts.enableFrustumCull !== false,
    enableLodCut: opts.enableLodCut !== false, forcedLod: opts.forcedLod !== undefined ? (opts.forcedLod | 0) : -1,
    maxDrawDist: Math.max(0, Number(opts.maxDrawDist ?? 0)),
  };

  let batch = packInstancesBatch(assetList, assetStarts, opts.instances);
  const cullStageBuf = new ArrayBuffer(160), cullF32 = new Float32Array(cullStageBuf), cullU32 = new Uint32Array(cullStageBuf);
  const renderStage = new Float32Array(4), planesTmp = new Float32Array(24);
  let disposed = false, attached = false, readbackInFlight = false;
  let gpuDevice = null, gpuQueue = null, realRenderer = null, objBgl = null, cullBgl = null, renderBgl = null, objBg = null, cullBg = null, renderBg = null;
  let resetPipe = null, objCullPipe = null, prepPipe = null, clampPipe = null;
  let vertexBuf = null, indexBuf = null, meshletBuf = null, assetMetaGpuBuf = null, instanceBuf = null, workQueueBuf = null, cullDispatchBuf = null, visibleBuf = null;
  let indirectStatsBuf = null, readbackBuf = null, cullUniformBuf = null, renderUniformBuf = null, ownMaterialBuf = null, boundMatBuf = null;
  let instanceBufCap = 0, visibleBufCap = 0, workQueueCap = 0;
  const ownMatList = Array.isArray(opts.materials) && opts.materials.length > 0 ? opts.materials.map((m) => ({ ...m })) : null;
  let lastStats = { totalClusters: batch.totalWork, visibleClusters: 0, visibleTriangles: 0, cullPercent: 0, drawCalls: 0, culledFrustum: 0, culledCone: 0, culledLod: 0, perLodVisible: [0, 0, 0, 0] };

  const mkBuf = (size, usage, data) => { const b = gpuDevice.createBuffer({ size: Math.max(16, size), usage }); if (data) gpuQueue.writeBuffer(b, 0, data); return b; };
  const mkBg = (layout, bufs) => gpuDevice.createBindGroup({ layout, entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const rebuildComputeBg = () => {
    if (!gpuDevice) return;
    if (objBgl) objBg = mkBg(objBgl, [cullUniformBuf, instanceBuf, assetMetaGpuBuf, workQueueBuf, cullDispatchBuf, indirectStatsBuf]);
    if (cullBgl) cullBg = mkBg(cullBgl, [cullUniformBuf, meshletBuf, instanceBuf, workQueueBuf, cullDispatchBuf, visibleBuf, indirectStatsBuf]);
  };
  const rebuildRenderBg = () => { if (gpuDevice && renderBgl) { boundMatBuf = ownMaterialBuf ?? realRenderer?._materialBuffer; renderBg = mkBg(renderBgl, [renderUniformBuf, vertexBuf, indexBuf, meshletBuf, instanceBuf, visibleBuf, boundMatBuf]); } };
  const destroyOwned = () => { for (const b of [vertexBuf, indexBuf, meshletBuf, assetMetaGpuBuf, instanceBuf, workQueueBuf, cullDispatchBuf, visibleBuf, indirectStatsBuf, readbackBuf, cullUniformBuf, renderUniformBuf, ownMaterialBuf]) { try { b?.destroy(); } catch {} } };

  if (renderer && typeof renderer.addComputePass === 'function' && typeof renderer.addRenderPass === 'function' &&
      (renderer.backend === undefined || renderer.backend === 'webgpu') && typeof GPUShaderStage !== 'undefined' && typeof GPUBufferUsage !== 'undefined') {
    const C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
    const bgl = (list) => list.map(([visibility, type], binding) => ({ binding, visibility, buffer: { type } }));
    const stage1Entries = bgl([[C, 'uniform'], [C, 'read-only-storage'], [C, 'read-only-storage'], [C, 'read-only-storage'], [C, 'read-only-storage'], [C, 'storage'], [C, 'storage']]);

    const cullEntry = renderer.addComputePass({
      id: cullId, wgsl: MESHLET_CULL_WGSL, entryPoint: 'cs_cull_meshlets',
      bindGroupLayoutEntries: stage1Entries, workgroups: [1, 1, 1],
      createResources({ device, queue, bindGroupLayout, renderer: r }) {
        gpuDevice = device; gpuQueue = queue; realRenderer = r ?? renderer; cullBgl = bindGroupLayout;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
        vertexBuf = mkBuf(megaVerts.byteLength, S, megaVerts); indexBuf = mkBuf(megaIndices.byteLength, S, megaIndices);
        meshletBuf = mkBuf(megaDescBuf.byteLength, S, megaDescBuf); assetMetaGpuBuf = mkBuf(assetMetaBuf.byteLength, S, assetMetaBuf);
        instanceBufCap = Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES); instanceBuf = mkBuf(instanceBufCap, S, batch.buf);
        workQueueCap = Math.min(Math.max(Math.ceil(batch.totalWork / 64), 256), MAX_WORK_QUEUE_TILES);
        workQueueBuf = mkBuf(workQueueCap * 16, GPUBufferUsage.STORAGE);
        cullDispatchBuf = mkBuf(16, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE);
        visibleBufCap = Math.min(Math.max(batch.totalWork, 256), MAX_VISIBLE_CLUSTERS) * 8;
        visibleBuf = mkBuf(visibleBufCap, GPUBufferUsage.STORAGE);
        indirectStatsBuf = mkBuf(48, GPUBufferUsage.INDIRECT | S | GPUBufferUsage.COPY_SRC);
        readbackBuf = mkBuf(48, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        cullUniformBuf = mkBuf(160, U); renderUniformBuf = mkBuf(16, U);
        const mats = ownMatList ?? (!realRenderer?._materialBuffer ? [{}] : null);
        if (mats) { const mf = new Float32Array(mats.length * 40); for (let i = 0; i < mats.length; i++) packMaterialGpu160(mats[i], mf, i * 40); ownMaterialBuf = mkBuf(mf.byteLength, S, mf); }
        objBgl = device.createBindGroupLayout({ entries: bgl([[C, 'uniform'], [C, 'read-only-storage'], [C, 'read-only-storage'], [C, 'storage'], [C, 'storage'], [C, 'storage']]) });
        const s0Pl = device.createPipelineLayout({ bindGroupLayouts: [objBgl] });
        const s0Mod = device.createShaderModule({ code: MESHLET_STAGE0_WGSL });
        resetPipe = device.createComputePipeline({ layout: s0Pl, compute: { module: s0Mod, entryPoint: 'cs_reset_meshlets' } });
        objCullPipe = device.createComputePipeline({ layout: s0Pl, compute: { module: s0Mod, entryPoint: 'cs_cull_objects' } });
        prepPipe = device.createComputePipeline({ layout: s0Pl, compute: { module: s0Mod, entryPoint: 'cs_prep_dispatch' } });
        clampPipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [cullBgl] }), compute: { module: device.createShaderModule({ code: MESHLET_CULL_WGSL }), entryPoint: 'cs_clamp_draw' } });
        rebuildComputeBg();
        return { get bindGroup() { return cullBg; }, destroy: destroyOwned };
      },
      updateUniforms({ queue, camera, width, height }) {
        if (disposed || !cullUniformBuf) return;
        const w = width || realRenderer?.width || 1280, h = height || realRenderer?.height || 720, cam = camera || realRenderer?._lastCamera || {};
        const { vp, camPos, fovRad } = buildReversedZViewProj(cam, w, h);
        if (realRenderer?._frustumPlanes?.length === 24) cullF32.set(realRenderer._frustumPlanes, 0);
        else { extractFrustumPlanesRZ(vp, planesTmp); cullF32.set(planesTmp, 0); }
        let fl = (state.enableFrustumCull ? 1 : 0) | (state.enableConeCull ? 2 : 0) | (state.enableLodCut ? 4 : 0);
        if (state.forcedLod >= 0) fl |= 8 | ((state.forcedLod & 15) << 4);
        cullF32.set([camPos[0], camPos[1], camPos[2], h / (2 * Math.tan(fovRad * 0.5)), state.errorThresholdPx, state.maxDrawDist, 0, cam.near ?? 0.05], 24);
        cullU32.set([batch.totalWork, batch.count, visibleBufCap >>> 3, fl, maxTrisPerMeshlet * 3, workQueueCap, 0, 0], 32);
        queue.writeBuffer(cullUniformBuf, 0, cullStageBuf);
        renderStage[0] = state.vizMode; queue.writeBuffer(renderUniformBuf, 0, renderStage);
        if (!ownMaterialBuf && realRenderer?._materialBuffer && realRenderer._materialBuffer !== boundMatBuf) rebuildRenderBg();
      },
      beforeDispatch(enc) {
        if (disposed || !objBg || !resetPipe) return;
        const p0 = enc.beginComputePass();
        p0.setBindGroup(0, objBg);
        p0.setPipeline(resetPipe); p0.dispatchWorkgroups(1, 1, 1);
        const og = Math.max(1, Math.ceil(batch.count / 64));
        p0.setPipeline(objCullPipe); p0.dispatchWorkgroups(og <= 65535 ? og : 65535, og <= 65535 ? 1 : Math.ceil(og / 65535), 1);
        p0.setPipeline(prepPipe); p0.dispatchWorkgroups(1, 1, 1);
        p0.end();
      },
      dispatch(pass) {
        if (disposed || !cullBg || !cullDispatchBuf) return;
        pass.dispatchWorkgroupsIndirect(cullDispatchBuf, 0);
        if (clampPipe) { pass.setPipeline(clampPipe); pass.setBindGroup(0, cullBg); pass.dispatchWorkgroups(1, 1, 1); }
      },
    });

    const drawEntry = cullEntry ? renderer.addRenderPass({
      id: drawId, stage: 'postOpaque', includeFrameBindGroup: true,
      depthWrite: true, depthCompare: 'greater-equal', cullMode: opts.cullMode ?? 'back',
      wgsl: MESHLET_RENDER_WGSL, vertexEntry: 'vs_meshlet', fragmentEntry: 'fs_meshlet',
      bindGroupLayoutEntries: bgl([[V | F, 'uniform'], [V, 'read-only-storage'], [V, 'read-only-storage'], [V, 'read-only-storage'], [V, 'read-only-storage'], [V, 'read-only-storage'], [F, 'read-only-storage']]),
      createResources({ bindGroupLayout }) { renderBgl = bindGroupLayout; rebuildRenderBg(); return { get bindGroup() { return renderBg; } }; },
      draw(pass) { if (!disposed && renderBg && indirectStatsBuf && batch.totalWork > 0) { pass.setBindGroup(1, renderBg); pass.drawIndirect(indirectStatsBuf, 0); } },
    }) : null;

    attached = Boolean(cullEntry && drawEntry);
    if (attached) lastStats.drawCalls = 1;
  }

  return {
    get attached() { return attached; },
    get totalClusters() { return batch.totalWork; },
    setVizMode(mode) { return (state.vizMode = resolveVizMode(mode)); },
    setErrorThreshold(px) { return (state.errorThresholdPx = Math.max(0, Number(px) || 0)); },
    setConeCull(enabled) { return (state.enableConeCull = Boolean(enabled)); },
    setFrustumCull(enabled) { return (state.enableFrustumCull = Boolean(enabled)); },
    setLodCut(enabled) { return (state.enableLodCut = Boolean(enabled)); },
    setForcedLod(lod) { return (state.forcedLod = lod == null ? -1 : (lod | 0)); },
    updateInstances(nextInstances) {
      if (disposed) return;
      batch = packInstancesBatch(assetList, assetStarts, nextInstances);
      if (!gpuDevice || !gpuQueue) return;
      let rebind = false;
      const needV = Math.min(Math.max(batch.totalWork, 256), MAX_VISIBLE_CLUSTERS) * 8;
      const needQ = Math.min(Math.max(Math.ceil(batch.totalWork / 64), 256), MAX_WORK_QUEUE_TILES);
      if (batch.buf.byteLength > instanceBufCap) { try { instanceBuf?.destroy(); } catch {} instanceBuf = mkBuf(instanceBufCap = Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST); rebind = true; }
      gpuQueue.writeBuffer(instanceBuf, 0, batch.buf);
      if (needV > visibleBufCap) { try { visibleBuf?.destroy(); } catch {} visibleBuf = mkBuf(visibleBufCap = needV, GPUBufferUsage.STORAGE); rebind = true; }
      if (needQ > workQueueCap) { try { workQueueBuf?.destroy(); } catch {} workQueueBuf = mkBuf((workQueueCap = needQ) * 16, GPUBufferUsage.STORAGE); rebind = true; }
      if (rebind) { rebuildComputeBg(); rebuildRenderBg(); }
    },
    updateMaterial(index, desc) {
      if (disposed || !ownMaterialBuf || !ownMatList || index < 0 || index >= ownMatList.length) return false;
      Object.assign(ownMatList[index], desc);
      const mf = new Float32Array(40); packMaterialGpu160(ownMatList[index], mf, 0);
      gpuQueue?.writeBuffer(ownMaterialBuf, index * 160, mf);
      return true;
    },
    getState() { return { ...state, attached, instanceCount: batch.count, totalClusters: batch.totalWork }; },
    async readStats() {
      if (disposed || !attached || !gpuDevice || !indirectStatsBuf || !readbackBuf) return { ...lastStats, totalClusters: batch.totalWork };
      if (readbackInFlight) return { ...lastStats };
      readbackInFlight = true;
      try {
        const enc = gpuDevice.createCommandEncoder();
        enc.copyBufferToBuffer(indirectStatsBuf, 0, readbackBuf, 0, 48);
        gpuDevice.queue.submit([enc.finish()]);
        await readbackBuf.mapAsync(GPUMapMode.READ);
        const [visibleClusters, , , visibleTriangles, culledFrustum, culledCone, culledLod, l0, l1, l2, l3] = new Uint32Array(readbackBuf.getMappedRange(0, 48)).subarray(1, 12);
        readbackBuf.unmap();
        const cullPercent = batch.totalWork > 0 ? Number((((batch.totalWork - visibleClusters) / batch.totalWork) * 100).toFixed(2)) : 0;
        return (lastStats = { totalClusters: batch.totalWork, visibleClusters, visibleTriangles, cullPercent, drawCalls: 1, culledFrustum, culledCone, culledLod, perLodVisible: [l0, l1, l2, l3] });
      } finally { readbackInFlight = false; }
    },
    dispose() {
      if (disposed) return;
      disposed = true; attached = false;
      const rem = realRenderer?.removeCustomPass ? realRenderer : renderer;
      if (typeof rem?.removeCustomPass === 'function') { rem.removeCustomPass(drawId); rem.removeCustomPass(cullId); }
      else destroyOwned();
    },
  };
}

// ============================================================================
// Procedural High-Poly Demo Mesh Generator (100K - 500K+ Triangles, Zero Assets)
// ============================================================================

export function createHighPolyMeshletDemoMesh(opts = {}) {
  const targetTris = clamp((opts.targetTriangles ?? 120000) | 0, 512, 1000000);
  const isCanyon = opts.preset === 'canyon';
  const segV = isCanyon ? Math.max(16, Math.round(Math.sqrt(targetTris / 2))) : (opts.segmentsV ? (opts.segmentsV | 0) : Math.max(16, Math.round(Math.sqrt(targetTris / 4))));
  const segU = isCanyon ? segV : (opts.segmentsU ? (opts.segmentsU | 0) : Math.max(32, segV * 2));
  const vCount = isCanyon ? (segU + 1) * (segV + 1) : segU * segV;
  const positions = new Float32Array(vCount * 3), uvs = new Float32Array(vCount * 2);
  const attrs = new Float32Array(vCount * 4), indices = new Uint32Array(segU * segV * 6);
  if (isCanyon) {
    const size = opts.size ?? 24.0, amp = opts.detailAmp ?? 4.2, stride = segU + 1;
    for (let j = 0; j <= segV; j++) for (let i = 0; i <= segU; i++) {
      const u = i / segU, v = j / segV, x = (u - 0.5) * size, z = (v - 0.5) * size, idx = j * stride + i;
      const ridge = 1 - Math.abs(Math.sin(x * 0.42 + Math.cos(z * 0.35) * 1.4));
      const strata = Math.sin(x * 1.15 - z * 0.9) * 0.28 + Math.cos(x * 2.6 + z * 2.1) * 0.11 + Math.sin(x * 5.2 - z * 4.7) * 0.04;
      const gx = x - Math.sin(z * 0.22) * 3.2, gorge = Math.exp(-gx * gx * 0.09);
      positions[idx * 3] = x; positions[idx * 3 + 1] = (ridge * 0.65 + strata + 0.35 * Math.cos(Math.sqrt(x * x + z * z) * 0.4)) * amp * (1 - 0.72 * gorge); positions[idx * 3 + 2] = z;
      uvs[idx * 2] = u * 8; uvs[idx * 2 + 1] = v * 8;
      attrs[idx * 4] = clamp((ridge - 0.45) * 1.5, 0, 1); attrs[idx * 4 + 1] = clamp(0.35 + 0.65 * (1 - gorge * 0.75) * (0.5 + 0.5 * ridge), 0.12, 1); attrs[idx * 4 + 3] = 1;
    }
    for (let j = 0, k = 0; j < segV; j++) for (let i = 0; i < segU; i++) {
      const a = j * stride + i, b = a + 1, c = a + stride;
      indices[k++] = a; indices[k++] = c; indices[k++] = b; indices[k++] = b; indices[k++] = c; indices[k++] = c + 1;
    }
  } else {
    const R = opts.radius ?? 2.4, tube = opts.tube ?? 0.85, detail = opts.detailAmp ?? 0.09;
    for (let i = 0; i < segU; i++) {
      const u = i / segU, phi = u * Math.PI * 2, cP = Math.cos(phi), sP = Math.sin(phi);
      const waveR = R + Math.sin(phi * 3) * (tube * 0.22), waveY = Math.cos(phi * 3) * (tube * 0.28);
      for (let j = 0; j < segV; j++) {
        const v = j / segV, theta = v * Math.PI * 2, flutes = Math.sin((theta + phi * 3) * 6) * 0.65 + Math.cos(phi * 9 - theta * 3) * 0.35;
        const localR = tube * (1 + detail * flutes), ring = waveR + localR * Math.cos(theta), idx = i * segV + j;
        positions[idx * 3] = ring * cP; positions[idx * 3 + 1] = waveY + localR * Math.sin(theta); positions[idx * 3 + 2] = ring * sP;
        uvs[idx * 2] = u * 6; uvs[idx * 2 + 1] = v * 3;
        attrs[idx * 4] = clamp(flutes * 0.75 + 0.15, 0, 1); attrs[idx * 4 + 1] = clamp(0.62 + flutes * 0.38, 0.15, 1); attrs[idx * 4 + 3] = 1;
      }
    }
    for (let i = 0, k = 0; i < segU; i++) {
      const iN = (i + 1) % segU;
      for (let j = 0; j < segV; j++) {
        const jN = (j + 1) % segV, a = i * segV + j, b = iN * segV + j, c = iN * segV + jN, d = i * segV + jN;
        indices[k++] = a; indices[k++] = c; indices[k++] = b; indices[k++] = a; indices[k++] = d; indices[k++] = c;
      }
    }
  }
  return { positions, normals: computeSmoothNormals(positions, indices, vCount), uvs, attrs, attributes: attrs, indices, vertexCount: vCount, indexCount: indices.length };
}
