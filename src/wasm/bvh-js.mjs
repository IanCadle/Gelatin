// @gelatin/engine/wasm/bvh-js — Pure-JS fallback for `crates/gelatin-bvh`:
// 16-32 bin SAH BLAS builder + 8-wide Compressed BVH (CWBVH, Ylitie-Karras-Laine HPG 2017)
// with 8-bit quantized child AABBs packed into flat 80-byte (5 x vec4<u32>) GPU nodes.

export const CWBVH_NODE_WORDS = 20;

const f32Buf = new Float32Array(1);
const u32Buf = new Uint32Array(f32Buf.buffer);
function f32ToBits(v) {
  f32Buf[0] = v;
  return u32Buf[0];
}
function bitsToF32(u) {
  u32Buf[0] = u;
  return f32Buf[0];
}

function ceilPow2ExpByte(ext) {
  const raw = Math.max(ext / 255, bitsToF32(0x01000000));
  const bits = f32ToBits(raw);
  let e = (bits >>> 23) & 0xff;
  if (bits & 0x007fffff) e = Math.min(254, e + 1);
  const scale = bitsToF32(e << 23);
  return { e, scale, invScale: 1 / scale };
}

function pack4U8(a, b, c, d) {
  return ((a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((d & 0xff) << 24)) >>> 0;
}

function halfArea(mn0, mn1, mn2, mx0, mx1, mx2) {
  const ex = Math.max(0, mx0 - mn0);
  const ey = Math.max(0, mx1 - mn1);
  const ez = Math.max(0, mx2 - mn2);
  return ex * ey + ey * ez + ez * ex;
}

function buildSahBinaryJs(triMin, triMax, triCent, triOrder, start, end, numBins, maxLeaf, nodes) {
  const count = end - start;
  let mn0 = Infinity, mn1 = Infinity, mn2 = Infinity;
  let mx0 = -Infinity, mx1 = -Infinity, mx2 = -Infinity;
  let cmn0 = Infinity, cmn1 = Infinity, cmn2 = Infinity;
  let cmx0 = -Infinity, cmx1 = -Infinity, cmx2 = -Infinity;

  for (let i = start; i < end; i++) {
    const o = triOrder[i] * 3;
    if (triMin[o] < mn0) mn0 = triMin[o];
    if (triMin[o + 1] < mn1) mn1 = triMin[o + 1];
    if (triMin[o + 2] < mn2) mn2 = triMin[o + 2];
    if (triMax[o] > mx0) mx0 = triMax[o];
    if (triMax[o + 1] > mx1) mx1 = triMax[o + 1];
    if (triMax[o + 2] > mx2) mx2 = triMax[o + 2];
    const cx = triCent[o], cy = triCent[o + 1], cz = triCent[o + 2];
    if (cx < cmn0) cmn0 = cx; if (cx > cmx0) cmx0 = cx;
    if (cy < cmn1) cmn1 = cy; if (cy > cmx1) cmx1 = cy;
    if (cz < cmn2) cmn2 = cz; if (cz > cmx2) cmx2 = cz;
  }

  const nodeIdx = nodes.length;
  const aabb = [mn0, mn1, mn2, mx0, mx1, mx2];
  if (count <= maxLeaf) {
    nodes.push({ aabb, left: start, right: 0, count });
    return nodeIdx;
  }

  const parentArea = Math.max(halfArea(mn0, mn1, mn2, mx0, mx1, mx2), 1e-20);
  const bins = Math.max(8, Math.min(32, numBins));
  let bestCost = Infinity, bestAxis = 0, bestSplit = 0;

  const bMn0 = new Float32Array(bins), bMn1 = new Float32Array(bins), bMn2 = new Float32Array(bins);
  const bMx0 = new Float32Array(bins), bMx1 = new Float32Array(bins), bMx2 = new Float32Array(bins);
  const bCnt = new Uint32Array(bins);
  const rArea = new Float32Array(bins), rCnt = new Uint32Array(bins);
  const cMn = [cmn0, cmn1, cmn2], cMx = [cmx0, cmx1, cmx2];

  for (let axis = 0; axis < 3; axis++) {
    const ext = cMx[axis] - cMn[axis];
    if (ext <= 1e-12) continue;
    bMn0.fill(Infinity); bMn1.fill(Infinity); bMn2.fill(Infinity);
    bMx0.fill(-Infinity); bMx1.fill(-Infinity); bMx2.fill(-Infinity);
    bCnt.fill(0);
    const scale = bins / ext;
    for (let i = start; i < end; i++) {
      const o = triOrder[i] * 3;
      let b = ((triCent[o + axis] - cMn[axis]) * scale) | 0;
      if (b < 0) b = 0; else if (b >= bins) b = bins - 1;
      bCnt[b]++;
      if (triMin[o] < bMn0[b]) bMn0[b] = triMin[o];
      if (triMin[o + 1] < bMn1[b]) bMn1[b] = triMin[o + 1];
      if (triMin[o + 2] < bMn2[b]) bMn2[b] = triMin[o + 2];
      if (triMax[o] > bMx0[b]) bMx0[b] = triMax[o];
      if (triMax[o + 1] > bMx1[b]) bMx1[b] = triMax[o + 1];
      if (triMax[o + 2] > bMx2[b]) bMx2[b] = triMax[o + 2];
    }
    let rm0 = Infinity, rm1 = Infinity, rm2 = Infinity, rx0 = -Infinity, rx1 = -Infinity, rx2 = -Infinity, rc = 0;
    for (let b = bins - 1; b >= 1; b--) {
      if (bCnt[b]) {
        rc += bCnt[b];
        if (bMn0[b] < rm0) rm0 = bMn0[b]; if (bMn1[b] < rm1) rm1 = bMn1[b]; if (bMn2[b] < rm2) rm2 = bMn2[b];
        if (bMx0[b] > rx0) rx0 = bMx0[b]; if (bMx1[b] > rx1) rx1 = bMx1[b]; if (bMx2[b] > rx2) rx2 = bMx2[b];
      }
      rCnt[b - 1] = rc;
      rArea[b - 1] = rc ? halfArea(rm0, rm1, rm2, rx0, rx1, rx2) : 0;
    }
    let lm0 = Infinity, lm1 = Infinity, lm2 = Infinity, lx0 = -Infinity, lx1 = -Infinity, lx2 = -Infinity, lc = 0;
    for (let b = 0; b < bins - 1; b++) {
      if (bCnt[b]) {
        lc += bCnt[b];
        if (bMn0[b] < lm0) lm0 = bMn0[b]; if (bMn1[b] < lm1) lm1 = bMn1[b]; if (bMn2[b] < lm2) lm2 = bMn2[b];
        if (bMx0[b] > lx0) lx0 = bMx0[b]; if (bMx1[b] > lx1) lx1 = bMx1[b]; if (bMx2[b] > lx2) lx2 = bMx2[b];
      }
      if (!lc || !rCnt[b]) continue;
      const cost = 1 + (halfArea(lm0, lm1, lm2, lx0, lx1, lx2) * lc + rArea[b] * rCnt[b]) / parentArea;
      if (cost < bestCost) {
        bestCost = cost;
        bestAxis = axis;
        bestSplit = cMn[axis] + (b + 1) * (ext / bins);
      }
    }
  }

  let mid = start;
  if (Number.isFinite(bestCost)) {
    let i = start, j = end;
    while (i < j) {
      if (triCent[triOrder[i] * 3 + bestAxis] < bestSplit) i++;
      else {
        j--;
        const tmp = triOrder[i]; triOrder[i] = triOrder[j]; triOrder[j] = tmp;
      }
    }
    mid = i;
  }
  if (mid <= start || mid >= end) mid = start + (count >> 1);

  nodes.push({ aabb, left: 0, right: 0, count: 0 });
  nodes[nodeIdx].left = buildSahBinaryJs(triMin, triMax, triCent, triOrder, start, mid, numBins, maxLeaf, nodes);
  nodes[nodeIdx].right = buildSahBinaryJs(triMin, triMax, triCent, triOrder, mid, end, numBins, maxLeaf, nodes);
  return nodeIdx;
}

/**
 * Pure-JS fallback for `crates/gelatin-bvh`: builds 16-32 bin SAH BLAS and packs 8-wide 80-byte CWBVH.
 */
export function buildCwbvhJs(positions, indices, opts = {}) {
  const vCount = (positions.length / 3) | 0;
  const iCount = indices.length;
  const triCount = (iCount / 3) | 0;
  const bins = Math.max(8, Math.min(32, opts.bins ?? 16));
  if (!vCount || !triCount) throw new RangeError('buildCwbvhWasm: empty mesh');
  for (let i = 0; i < iCount; i++) {
    if (indices[i] >= vCount) {
      throw new RangeError(`buildCwbvhJs: index[${i}] = ${indices[i]} is out of range for ${vCount} vertices`);
    }
  }

  const triMin = new Float32Array(triCount * 3);
  const triMax = new Float32Array(triCount * 3);
  const triCent = new Float32Array(triCount * 3);
  const triOrder = new Uint32Array(triCount);
  const rootAabb = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];

  for (let t = 0; t < triCount; t++) {
    const oa = indices[t * 3] * 3, ob = indices[t * 3 + 1] * 3, oc = indices[t * 3 + 2] * 3;
    const o = t * 3;
    for (let a = 0; a < 3; a++) {
      const mn = Math.min(positions[oa + a], positions[ob + a], positions[oc + a]);
      const mx = Math.max(positions[oa + a], positions[ob + a], positions[oc + a]);
      triMin[o + a] = mn;
      triMax[o + a] = mx;
      triCent[o + a] = (mn + mx) * 0.5;
      if (mn < rootAabb[a]) rootAabb[a] = mn;
      if (mx > rootAabb[a + 3]) rootAabb[a + 3] = mx;
    }
    triOrder[t] = t;
  }

  const binNodes = [];
  const rootBin = buildSahBinaryJs(triMin, triMax, triCent, triOrder, 0, triCount, bins, 3, binNodes);

  const outNodes = new Array(CWBVH_NODE_WORDS).fill(0);
  const outTris = [];
  let leafCount = 0;
  const stack = [[0, rootBin]];

  while (stack.length) {
    const [cwIdx, binIdx] = stack.pop();
    const rn = binNodes[binIdx];
    const children = [];
    if (rn.count > 0) {
      children.push(binIdx);
    } else {
      children.push(rn.left, rn.right);
      while (children.length < 8) {
        let bestS = -1, bestSa = -1;
        for (let s = 0; s < children.length; s++) {
          const cn = binNodes[children[s]];
          if (cn.count === 0) {
            const sa = halfArea(cn.aabb[0], cn.aabb[1], cn.aabb[2], cn.aabb[3], cn.aabb[4], cn.aabb[5]);
            if (sa > bestSa) { bestSa = sa; bestS = s; }
          }
        }
        if (bestS < 0) break;
        const ex = binNodes[children[bestS]];
        children[bestS] = ex.left;
        children.push(ex.right);
      }
    }

    const pMn = [rn.aabb[0], rn.aabb[1], rn.aabb[2]];
    const pMx = [rn.aabb[3], rn.aabb[4], rn.aabb[5]];
    const midX = (pMn[0] + pMx[0]) * 0.5, midY = (pMn[1] + pMx[1]) * 0.5, midZ = (pMn[2] + pMx[2]) * 0.5;
    const octSlot = new Array(8).fill(-1);
    const usedC = new Uint8Array(children.length);
    for (let k = 0; k < children.length; k++) {
      let bestC = 0, bestO = 0, bestSc = -Infinity;
      for (let c = 0; c < children.length; c++) {
        if (usedC[c]) continue;
        const b = binNodes[children[c]].aabb;
        const dx = (b[0] + b[3]) * 0.5 - midX, dy = (b[1] + b[4]) * 0.5 - midY, dz = (b[2] + b[5]) * 0.5 - midZ;
        for (let o = 0; o < 8; o++) {
          if (octSlot[o] >= 0) continue;
          const sc = dx * ((o & 1) ? 1 : -1) + dy * ((o & 2) ? 1 : -1) + dz * ((o & 4) ? 1 : -1);
          if (sc > bestSc) { bestSc = sc; bestC = c; bestO = o; }
        }
      }
      usedC[bestC] = 1;
      octSlot[bestO] = children[bestC];
    }

    const { e: ex, invScale: invSx } = ceilPow2ExpByte(pMx[0] - pMn[0]);
    const { e: ey, invScale: invSy } = ceilPow2ExpByte(pMx[1] - pMn[1]);
    const { e: ez, invScale: invSz } = ceilPow2ExpByte(pMx[2] - pMn[2]);

    let imask = 0, intCnt = 0;
    for (let o = 0; o < 8; o++) {
      if (octSlot[o] >= 0 && binNodes[octSlot[o]].count === 0) { imask |= 1 << o; intCnt++; }
    }
    const childBase = outNodes.length / CWBVH_NODE_WORDS;
    for (let k = 0; k < intCnt * CWBVH_NODE_WORDS; k++) outNodes.push(0);
    const triBase = outTris.length;

    const meta = new Uint8Array(8);
    const qlox = new Uint8Array(8).fill(255), qloy = new Uint8Array(8).fill(255), qloz = new Uint8Array(8).fill(255);
    const qhix = new Uint8Array(8), qhiy = new Uint8Array(8), qhiz = new Uint8Array(8);
    let curInt = 0;

    for (let o = 0; o < 8; o++) {
      if (octSlot[o] < 0) continue;
      const cn = binNodes[octSlot[o]];
      qlox[o] = Math.max(0, Math.min(255, Math.floor((cn.aabb[0] - pMn[0]) * invSx)));
      qloy[o] = Math.max(0, Math.min(255, Math.floor((cn.aabb[1] - pMn[1]) * invSy)));
      qloz[o] = Math.max(0, Math.min(255, Math.floor((cn.aabb[2] - pMn[2]) * invSz)));
      qhix[o] = Math.max(0, Math.min(255, Math.ceil((cn.aabb[3] - pMn[0]) * invSx)));
      qhiy[o] = Math.max(0, Math.min(255, Math.ceil((cn.aabb[4] - pMn[1]) * invSy)));
      qhiz[o] = Math.max(0, Math.min(255, Math.ceil((cn.aabb[5] - pMn[2]) * invSz)));
      if (cn.count === 0) {
        meta[o] = 0x20 | (24 + curInt);
        stack.push([childBase + curInt, octSlot[o]]);
        curInt++;
      } else {
        const rel = outTris.length - triBase;
        const tc = Math.min(3, cn.count);
        meta[o] = (((1 << tc) - 1) << 5) | (rel & 0x1f);
        for (let k = 0; k < tc; k++) outTris.push(triOrder[cn.left + k]);
        leafCount++;
      }
    }

    const base = cwIdx * CWBVH_NODE_WORDS;
    outNodes[base] = f32ToBits(pMn[0]);
    outNodes[base + 1] = f32ToBits(pMn[1]);
    outNodes[base + 2] = f32ToBits(pMn[2]);
    outNodes[base + 3] = pack4U8(ex, ey, ez, imask);
    outNodes[base + 4] = childBase >>> 0;
    outNodes[base + 5] = triBase >>> 0;
    outNodes[base + 6] = pack4U8(meta[0], meta[1], meta[2], meta[3]);
    outNodes[base + 7] = pack4U8(meta[4], meta[5], meta[6], meta[7]);
    outNodes[base + 8] = pack4U8(qlox[0], qlox[1], qlox[2], qlox[3]);
    outNodes[base + 9] = pack4U8(qlox[4], qlox[5], qlox[6], qlox[7]);
    outNodes[base + 10] = pack4U8(qloy[0], qloy[1], qloy[2], qloy[3]);
    outNodes[base + 11] = pack4U8(qloy[4], qloy[5], qloy[6], qloy[7]);
    outNodes[base + 12] = pack4U8(qloz[0], qloz[1], qloz[2], qloz[3]);
    outNodes[base + 13] = pack4U8(qloz[4], qloz[5], qloz[6], qloz[7]);
    outNodes[base + 14] = pack4U8(qhix[0], qhix[1], qhix[2], qhix[3]);
    outNodes[base + 15] = pack4U8(qhix[4], qhix[5], qhix[6], qhix[7]);
    outNodes[base + 16] = pack4U8(qhiy[0], qhiy[1], qhiy[2], qhiy[3]);
    outNodes[base + 17] = pack4U8(qhiy[4], qhiy[5], qhiy[6], qhiy[7]);
    outNodes[base + 18] = pack4U8(qhiz[0], qhiz[1], qhiz[2], qhiz[3]);
    outNodes[base + 19] = pack4U8(qhiz[4], qhiz[5], qhiz[6], qhiz[7]);
  }

  const nodes = new Uint32Array(outNodes);
  const triIndices = new Uint32Array(outTris);
  const nodeCount = (nodes.length / CWBVH_NODE_WORDS) | 0;
  const header = new Float32Array([
    rootAabb[0], rootAabb[1], rootAabb[2], rootAabb[3], rootAabb[4], rootAabb[5],
    nodeCount, triIndices.length, bins, leafCount, 0, 0,
  ]);
  return formatCwbvhResult(header, nodes, triIndices, 'js');
}

/**
 * Trace a ray directly against the packed 80-byte CWBVH GPU buffer in pure JS.
 */
export function traceRayCwbvhJs(cwbvh, positions, indices, origin, dir, tMax = 1e30) {
  const { nodes, triIndices } = cwbvh;
  const [ox, oy, oz] = origin;
  const [dx, dy, dz] = dir;
  const invDxRaw = dx !== 0 ? 1 / dx : Infinity;
  const invDyRaw = dy !== 0 ? 1 / dy : Infinity;
  const invDzRaw = dz !== 0 ? 1 / dz : Infinity;
  const hasDx = Number.isFinite(invDxRaw);
  const hasDy = Number.isFinite(invDyRaw);
  const hasDz = Number.isFinite(invDzRaw);
  const invDx = hasDx ? invDxRaw : 0;
  const invDy = hasDy ? invDyRaw : 0;
  const invDz = hasDz ? invDzRaw : 0;

  let bestT = tMax, bestTri = -1, bestU = 0, bestV = 0, triTests = 0, nodeVisits = 0;
  const stackNode = new Uint32Array(64);
  const stackTmin = new Float32Array(64);
  let sp = 1;
  stackNode[0] = 0; stackTmin[0] = 0;

  const byteAt = (w0, w1, o) => (((o < 4 ? w0 : w1) >>> ((o & 3) * 8)) & 0xff);
  const hitNodes = new Uint32Array(8), hitTmins = new Float32Array(8);

  while (sp > 0) {
    sp--;
    const nIdx = stackNode[sp];
    if (stackTmin[sp] > bestT) continue;
    nodeVisits++;
    const b = nIdx * CWBVH_NODE_WORDS;
    const px = bitsToF32(nodes[b]), py = bitsToF32(nodes[b + 1]), pz = bitsToF32(nodes[b + 2]);
    const eIm = nodes[b + 3];
    const sx = bitsToF32((eIm & 0xff) << 23);
    const sy = bitsToF32(((eIm >>> 8) & 0xff) << 23);
    const sz = bitsToF32(((eIm >>> 16) & 0xff) << 23);
    const childBase = nodes[b + 4], triBase = nodes[b + 5];
    const m0 = nodes[b + 6], m1 = nodes[b + 7];
    let hitCnt = 0;

    for (let o = 0; o < 8; o++) {
      const meta = byteAt(m0, m1, o);
      if (!meta) continue;
      const bx0 = px + byteAt(nodes[b + 8], nodes[b + 9], o) * sx;
      const bx1 = px + byteAt(nodes[b + 14], nodes[b + 15], o) * sx;
      const by0 = py + byteAt(nodes[b + 10], nodes[b + 11], o) * sy;
      const by1 = py + byteAt(nodes[b + 16], nodes[b + 17], o) * sy;
      const bz0 = pz + byteAt(nodes[b + 12], nodes[b + 13], o) * sz;
      const bz1 = pz + byteAt(nodes[b + 18], nodes[b + 19], o) * sz;

      let tmin = 0;
      let tmax = bestT;
      if (hasDx) {
        const tx0 = (bx0 - ox) * invDx, tx1 = (bx1 - ox) * invDx;
        const lo = tx0 < tx1 ? tx0 : tx1, hi = tx0 < tx1 ? tx1 : tx0;
        if (lo > tmin) tmin = lo;
        if (hi < tmax) tmax = hi;
      } else if (!(ox >= bx0 && ox <= bx1)) {
        continue;
      }
      if (hasDy) {
        const ty0 = (by0 - oy) * invDy, ty1 = (by1 - oy) * invDy;
        const lo = ty0 < ty1 ? ty0 : ty1, hi = ty0 < ty1 ? ty1 : ty0;
        if (lo > tmin) tmin = lo;
        if (hi < tmax) tmax = hi;
      } else if (!(oy >= by0 && oy <= by1)) {
        continue;
      }
      if (hasDz) {
        const tz0 = (bz0 - oz) * invDz, tz1 = (bz1 - oz) * invDz;
        const lo = tz0 < tz1 ? tz0 : tz1, hi = tz0 < tz1 ? tz1 : tz0;
        if (lo > tmin) tmin = lo;
        if (hi < tmax) tmax = hi;
      } else if (!(oz >= bz0 && oz <= bz1)) {
        continue;
      }
      if (!(tmin <= tmax * 1.00000024)) continue;

      if ((meta & 0xe0) === 0x20 && (meta & 0x1f) >= 24) {
        hitNodes[hitCnt] = childBase + ((meta & 0x1f) - 24);
        hitTmins[hitCnt] = tmin;
        hitCnt++;
      } else {
        const unary = meta >>> 5;
        const tc = (unary & 1) + ((unary >>> 1) & 1) + ((unary >>> 2) & 1);
        const rel = meta & 0x1f;
        for (let k = 0; k < tc; k++) {
          const tid = triIndices[triBase + rel + k];
          triTests++;
          const i0 = indices[tid * 3] * 3, i1 = indices[tid * 3 + 1] * 3, i2 = indices[tid * 3 + 2] * 3;
          const v0x = positions[i0], v0y = positions[i0 + 1], v0z = positions[i0 + 2];
          const e1x = positions[i1] - v0x, e1y = positions[i1 + 1] - v0y, e1z = positions[i1 + 2] - v0z;
          const e2x = positions[i2] - v0x, e2y = positions[i2 + 1] - v0y, e2z = positions[i2 + 2] - v0z;
          const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
          const det = e1x * hx + e1y * hy + e1z * hz;
          if (Math.abs(det) < 1e-12) continue;
          const invDet = 1 / det;
          const sxr = ox - v0x, syr = oy - v0y, szr = oz - v0z;
          const u = (sxr * hx + syr * hy + szr * hz) * invDet;
          if (u < 0 || u > 1) continue;
          const qx = syr * e1z - szr * e1y, qy = szr * e1x - sxr * e1z, qz = sxr * e1y - syr * e1x;
          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < 0 || u + v > 1) continue;
          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t >= 1e-6 && t < bestT) { bestT = t; bestTri = tid; bestU = u; bestV = v; }
        }
      }
    }

    for (let i = 1; i < hitCnt; i++) {
      const kn = hitNodes[i], kt = hitTmins[i];
      let j = i;
      while (j > 0 && hitTmins[j - 1] < kt) { hitNodes[j] = hitNodes[j - 1]; hitTmins[j] = hitTmins[j - 1]; j--; }
      hitNodes[j] = kn; hitTmins[j] = kt;
    }
    for (let k = 0; k < hitCnt; k++) {
      if (hitTmins[k] <= bestT && sp < 64) { stackNode[sp] = hitNodes[k]; stackTmin[sp] = hitTmins[k]; sp++; }
    }
  }
  return { hit: bestTri >= 0, t: bestT, triIndex: bestTri, u: bestU, v: bestV, triTests, nodeVisits };
}

/** Format raw CWBVH typed arrays from WASM or JS into the unified CWBVH object. */
export function formatCwbvhResult(header, nodes, triIndices, backend) {
  return {
    header,
    boundsMin: [header[0], header[1], header[2]],
    boundsMax: [header[3], header[4], header[5]],
    nodeCount: header[6] | 0,
    triCount: header[7] | 0,
    binCount: header[8] | 0,
    leafCount: header[9] | 0,
    nodeStrideBytes: CWBVH_NODE_WORDS * 4,
    nodes,
    triIndices,
    backend,
  };
}
