// @gelatin/engine/wasm/meshlet-js — Pure-JS fallback for `crates/gelatin-meshlet`:
// Spatial + connectivity + normal-cone clustering (<= 64 verts / 64..124 tris, exact S^2 cones),
// METIS-free partitionClusters (4..8 clusters/group), border-locked unit-AABB QEM,
// monotonic group error, 8-way group BVH, and 16 B/vert + u8x3 quantized packing.

export const MESHLET_DESC_WORDS = 20;
export const MESHLET_QVERT_WORDS = 4;
export const MESHLET_BVH_WORDS = 8;

let _meshletDagWasmFn = null;
export function registerMeshletDagWasm(fn) {
  _meshletDagWasmFn = typeof fn === 'function' ? fn : null;
}
export function getMeshletDagWasm() {
  return _meshletDagWasmFn;
}
const ROOT_PARENT_ERROR = 1e9;

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);
function f32ToBits(v) {
  f32View[0] = v;
  return u32View[0];
}
function bitsToF32(u) {
  u32View[0] = u;
  return f32View[0];
}

function f32ToF16(v) {
  const bits = f32ToBits(v);
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x007fffff;
  if (exp === 255) return sign | (mant ? 0x7e00 : 0x7c00);
  const hExp = exp - 112;
  if (hExp >= 31) return sign | 0x7bff;
  if (hExp <= 0) {
    if (hExp < -10) return sign;
    const m = (mant | 0x00800000) >>> (1 - hExp);
    return sign | ((m + 0x1000 + ((m >>> 13) & 1)) >>> 13);
  }
  const rounded = mant + 0x0fff + ((mant >>> 13) & 1);
  if (rounded >= 0x00800000) {
    const e = hExp + 1;
    return e >= 31 ? (sign | 0x7bff) : (sign | (e << 10));
  }
  return sign | (hExp << 10) | (rounded >>> 13);
}

function f16ToF32(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x03ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

function octEncodeSnorm16(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz);
  let ox = l1 > 1e-12 ? nx / l1 : 0;
  let oy = l1 > 1e-12 ? ny / l1 : 0;
  if (nz < 0) {
    const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = tx;
    oy = ty;
  }
  const qx = Math.max(-32767, Math.min(32767, Math.round(Math.max(-1, Math.min(1, ox)) * 32767))) & 0xffff;
  const qy = Math.max(-32767, Math.min(32767, Math.round(Math.max(-1, Math.min(1, oy)) * 32767))) & 0xffff;
  return (qx | (qy << 16)) >>> 0;
}

/**
 * Unpack one 16-byte quantized meshlet vertex into `{ position, normal, uv }`.
 */
export function unpackQuantizedMeshletVertex(quantVerts, idx, boundsMin, boundsExtent) {
  const o = idx * 4;
  const w0 = quantVerts[o];
  const w1 = quantVerts[o + 1];
  const w2 = quantVerts[o + 2];
  const w3 = quantVerts[o + 3];
  const s = boundsExtent / 65535;
  const px = boundsMin[0] + (w0 & 0xffff) * s;
  const py = boundsMin[1] + (w0 >>> 16) * s;
  const pz = boundsMin[2] + (w1 & 0xffff) * s;

  let ox = ((w2 << 16) >> 16) / 32767;
  let oy = (w2 >> 16) / 32767;
  const nz = 1 - Math.abs(ox) - Math.abs(oy);
  if (nz < 0) {
    const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = tx;
    oy = ty;
  }
  const nl = Math.hypot(ox, oy, nz) || 1;
  const u = f16ToF32(w3 & 0xffff);
  const v = f16ToF32(w3 >>> 16);
  return { position: [px, py, pz], normal: [ox / nl, oy / nl, nz / nl], uv: [u, v] };
}

/**
 * Unpack one packed `u8x3` local meshlet triangle into `[i0, i1, i2]`.
 */
export function unpackMeshletTriangle(packedTri) {
  return [packedTri & 0xff, (packedTri >>> 8) & 0xff, (packedTri >>> 16) & 0xff];
}

function norm3(x, y, z) {
  const l = Math.hypot(x, y, z);
  return l > 1e-10 ? [x / l, y / l, z / l] : [0, 1, 0];
}

function expandBits10(v) {
  v &= 0x3ff;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  return (v | (v << 2)) & 0x09249249;
}

function morton3D10(x, y, z, mn, inv) {
  const ix = Math.max(0, Math.min(1023, ((x - mn[0]) * inv[0]) | 0));
  const iy = Math.max(0, Math.min(1023, ((y - mn[1]) * inv[1]) | 0));
  const iz = Math.max(0, Math.min(1023, ((z - mn[2]) * inv[2]) | 0));
  return ((expandBits10(ix) << 2) | (expandBits10(iy) << 1) | expandBits10(iz)) >>> 0;
}

function computeSphere(pos, verts) {
  if (!verts.length) return [0, 0, 0, 1e-5];
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  const iMn = [verts[0], verts[0], verts[0]], iMx = [verts[0], verts[0], verts[0]];
  for (let i = 0; i < verts.length; i++) {
    const v = verts[i], o = v * 3;
    for (let a = 0; a < 3; a++) {
      const p = pos[o + a];
      if (p < mn[a]) { mn[a] = p; iMn[a] = v; }
      if (p > mx[a]) { mx[a] = p; iMx[a] = v; }
    }
  }
  const d2 = (u, v) => {
    const ou = u * 3, ov = v * 3;
    const dx = pos[ov] - pos[ou], dy = pos[ov + 1] - pos[ou + 1], dz = pos[ov + 2] - pos[ou + 2];
    return dx * dx + dy * dy + dz * dz;
  };
  let pa = iMn[0], pb = iMx[0], best = d2(pa, pb);
  for (let a = 1; a < 3; a++) {
    const c = d2(iMn[a], iMx[a]);
    if (c > best) { best = c; pa = iMn[a]; pb = iMx[a]; }
  }
  const oa = pa * 3, ob = pb * 3;
  let cx = (pos[oa] + pos[ob]) * 0.5, cy = (pos[oa + 1] + pos[ob + 1]) * 0.5, cz = (pos[oa + 2] + pos[ob + 2]) * 0.5;
  let r = Math.sqrt(best) * 0.5, r2 = r * r;
  for (let i = 0; i < verts.length; i++) {
    const o = verts[i] * 3;
    const dx = pos[o] - cx, dy = pos[o + 1] - cy, dz = pos[o + 2] - cz;
    const dd = dx * dx + dy * dy + dz * dz;
    if (dd > r2) {
      const d = Math.sqrt(dd), nr = (r + d) * 0.5, s = (nr - r) / d;
      cx += dx * s; cy += dy * s; cz += dz * s; r = nr; r2 = r * r;
    }
  }
  return [cx, cy, cz, Math.max(r * 1.0002 + 1e-5, 1e-5)];
}

function mergeSpheres(spheres) {
  const n = spheres.length;
  if (!n) return [0, 0, 0, 1e-5];
  if (n === 1) return [spheres[0][0], spheres[0][1], spheres[0][2], Math.max(spheres[0][3], 1e-5)];
  const lim = Math.min(n, 32);
  let ia = 0, ib = 1, bestSpan = -1;
  for (let i = 0; i < lim; i++) {
    const si = spheres[i];
    for (let j = i + 1; j < lim; j++) {
      const sj = spheres[j];
      const sp = Math.hypot(sj[0] - si[0], sj[1] - si[1], sj[2] - si[2]) + si[3] + sj[3];
      if (sp > bestSpan) { bestSpan = sp; ia = i; ib = j; }
    }
  }
  let cur = spheres[ia].slice(), cx = 0, cy = 0, cz = 0;
  const expand = (s) => {
    const dx = s[0] - cur[0], dy = s[1] - cur[1], dz = s[2] - cur[2], d = Math.hypot(dx, dy, dz);
    if (d + s[3] <= cur[3]) return;
    if (d + cur[3] <= s[3]) { cur = s.slice(); return; }
    const nr = (d + cur[3] + s[3]) * 0.5, t = d > 1e-9 ? (nr - cur[3]) / d : 0;
    cur = [cur[0] + dx * t, cur[1] + dy * t, cur[2] + dz * t, nr];
  };
  expand(spheres[ib]);
  for (const s of spheres) { expand(s); cx += s[0]; cy += s[1]; cz += s[2]; }
  cx /= n; cy /= n; cz /= n;
  let cr = 0;
  for (const s of spheres) cr = Math.max(cr, Math.hypot(s[0] - cx, s[1] - cy, s[2] - cz) + s[3]);
  const b = cr < cur[3] ? [cx, cy, cz, cr] : cur;
  let r = 0;
  for (const s of spheres) r = Math.max(r, Math.hypot(s[0] - b[0], s[1] - b[1], s[2] - b[2]) + s[3]);
  return [b[0], b[1], b[2], Math.max(r * 1.00001 + 1e-6, 1e-5)];
}

function computeS2Cone(triNrms) {
  const n = triNrms.length;
  if (n === 0) return [0, 1, 0, 2.0];
  const iMn = [0, 0, 0], iMx = [0, 0, 0];
  for (let i = 1; i < n; i++) {
    const v = triNrms[i];
    for (let a = 0; a < 3; a++) {
      if (v[a] < triNrms[iMn[a]][a]) iMn[a] = i;
      if (v[a] > triNrms[iMx[a]][a]) iMx[a] = i;
    }
  }
  const d2 = (a, b) => {
    const va = triNrms[a], vb = triNrms[b];
    const dx = vb[0] - va[0], dy = vb[1] - va[1], dz = vb[2] - va[2];
    return dx * dx + dy * dy + dz * dz;
  };
  let pa = iMn[0], pb = iMx[0], best = d2(pa, pb);
  for (let a = 1; a < 3; a++) {
    const c = d2(iMn[a], iMx[a]);
    if (c > best) { best = c; pa = iMn[a]; pb = iMx[a]; }
  }
  let cx = (triNrms[pa][0] + triNrms[pb][0]) * 0.5;
  let cy = (triNrms[pa][1] + triNrms[pb][1]) * 0.5;
  let cz = (triNrms[pa][2] + triNrms[pb][2]) * 0.5;
  let r = Math.sqrt(best) * 0.5, r2 = r * r;
  for (let i = 0; i < n; i++) {
    const v = triNrms[i];
    const dx = v[0] - cx, dy = v[1] - cy, dz = v[2] - cz;
    const dd = dx * dx + dy * dy + dz * dz;
    if (dd > r2) {
      const d = Math.sqrt(dd), nr = (r + d) * 0.5, s = (nr - r) / d;
      cx += dx * s; cy += dy * s; cz += dz * s; r = nr; r2 = r * r;
    }
  }
  const cl2 = cx * cx + cy * cy + cz * cz;
  if (cl2 < 1e-8) return [0, 1, 0, 2.0];
  const inv = 1 / Math.sqrt(cl2);
  const ax = cx * inv, ay = cy * inv, az = cz * inv;
  let minDot = 1;
  for (let i = 0; i < n; i++) {
    const v = triNrms[i];
    const dot = v[0] * ax + v[1] * ay + v[2] * az;
    if (dot < minDot) minDot = dot;
  }
  const cutoff = minDot > 0.05 ? Math.min(1, Math.sqrt(Math.max(0, 1 - minDot * minDot)) + 1e-4) : 2.0;
  return [ax, ay, az, cutoff];
}

function buildClustersJs(positions, vCount, tris, maxVerts, maxTris, coneWeight, lodLevel, selfError, sphereOverride) {
  const tCount = tris.length;
  if (!tCount) return [];

  const triCx = new Float32Array(tCount);
  const triCy = new Float32Array(tCount);
  const triCz = new Float32Array(tCount);
  const triNrm = new Array(tCount);
  const triValid = new Uint8Array(tCount);
  const liveTris = new Uint32Array(vCount);
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];

  for (let ti = 0; ti < tCount; ti++) {
    const [a, b, c] = tris[ti];
    liveTris[a]++; liveTris[b]++; liveTris[c]++;
    const oa = a * 3, ob = b * 3, oc = c * 3;
    const cx = (positions[oa] + positions[ob] + positions[oc]) / 3;
    const cy = (positions[oa + 1] + positions[ob + 1] + positions[oc + 1]) / 3;
    const cz = (positions[oa + 2] + positions[ob + 2] + positions[oc + 2]) / 3;
    triCx[ti] = cx; triCy[ti] = cy; triCz[ti] = cz;
    if (cx < mn[0]) mn[0] = cx; if (cx > mx[0]) mx[0] = cx;
    if (cy < mn[1]) mn[1] = cy; if (cy > mx[1]) mx[1] = cy;
    if (cz < mn[2]) mn[2] = cz; if (cz > mx[2]) mx[2] = cz;
    const e1x = positions[ob] - positions[oa], e1y = positions[ob + 1] - positions[oa + 1], e1z = positions[ob + 2] - positions[oa + 2];
    const e2x = positions[oc] - positions[oa], e2y = positions[oc + 1] - positions[oa + 1], e2z = positions[oc + 2] - positions[oa + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const nl2 = nx * nx + ny * ny + nz * nz;
    if (nl2 > 1e-24) {
      const inv = 1 / Math.sqrt(nl2);
      triNrm[ti] = [nx * inv, ny * inv, nz * inv];
      triValid[ti] = 1;
    }
  }

  const vOff = new Uint32Array(vCount + 1);
  for (let v = 0; v < vCount; v++) vOff[v + 1] = vOff[v] + liveTris[v];
  const vAdj = new Uint32Array(vOff[vCount]);
  const cur = vOff.slice(0, vCount);
  for (let ti = 0; ti < tCount; ti++) {
    const t = tris[ti];
    vAdj[cur[t[0]]++] = ti;
    vAdj[cur[t[1]]++] = ti;
    vAdj[cur[t[2]]++] = ti;
  }

  const ext = [Math.max(mx[0] - mn[0], 1e-6), Math.max(mx[1] - mn[1], 1e-6), Math.max(mx[2] - mn[2], 1e-6)];
  const invM = [1023 / ext[0], 1023 / ext[1], 1023 / ext[2]];
  const invScale = 1 / Math.max(ext[0], ext[1], ext[2]);
  const surfEst = (ext[0] * ext[1] + ext[1] * ext[2] + ext[2] * ext[0]) * 2 + (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]) * 0.25;
  const maxSpatialPatchD2 = Math.max(surfEst / Math.max(tCount, 1), 1e-12) * 64;
  const mKeys = new Uint32Array(tCount);
  const order = new Uint32Array(tCount);
  for (let ti = 0; ti < tCount; ti++) {
    mKeys[ti] = morton3D10(triCx[ti], triCy[ti], triCz[ti], mn, invM);
    order[ti] = ti;
  }
  order.sort((a, b) => mKeys[a] - mKeys[b]);

  const triUsed = new Uint8Array(tCount);
  const vertStamp = new Uint32Array(vCount);
  const candStamp = new Uint32Array(tCount);
  const frontier = [];
  const clusters = [];
  let cursor = 0, stamp = 1;

  for (;;) {
    while (cursor < tCount && triUsed[order[cursor]]) cursor++;
    if (cursor >= tCount) break;
    stamp++;
    const curStamp = stamp;
    const cTris = [], cVerts = [], cNrms = [];
    frontier.length = 0;
    let sumCx = 0, sumCy = 0, sumCz = 0, sumNx = 0, sumNy = 0, sumNz = 0;
    let curTri = order[cursor];

    for (;;) {
      triUsed[curTri] = 1;
      const t = tris[curTri];
      cTris.push(t);
      sumCx += triCx[curTri]; sumCy += triCy[curTri]; sumCz += triCz[curTri];
      if (triValid[curTri]) {
        const tn = triNrm[curTri];
        cNrms.push(tn);
        sumNx += tn[0]; sumNy += tn[1]; sumNz += tn[2];
      }
      for (let k = 0; k < 3; k++) {
        const v = t[k];
        if (liveTris[v] > 0) liveTris[v]--;
        if (vertStamp[v] !== curStamp) {
          vertStamp[v] = curStamp;
          cVerts.push(v);
          for (let j = vOff[v]; j < vOff[v + 1]; j++) {
            const nb = vAdj[j];
            if (!triUsed[nb] && candStamp[nb] !== curStamp) {
              candStamp[nb] = curStamp;
              frontier.push(nb);
            }
          }
        }
      }
      if (cTris.length >= maxTris) break;

      const invC = 1 / cTris.length;
      const mcx = sumCx * invC, mcy = sumCy * invC, mcz = sumCz * invC;
      const cAx = norm3(sumNx, sumNy, sumNz);

      let bestIdx = -1, bestScore = -Infinity;
      for (let fi = 0; fi < frontier.length; ) {
        const ti = frontier[fi];
        if (triUsed[ti]) {
          frontier[fi] = frontier[frontier.length - 1];
          frontier.pop();
          continue;
        }
        const tt = tris[ti];
        let newV = 0, deadBonus = 0;
        for (let k = 0; k < 3; k++) {
          const v = tt[k];
          if (vertStamp[v] !== curStamp) newV++;
          else if (liveTris[v] === 1) deadBonus += 0.75;
        }
        if (cVerts.length + newV <= maxVerts) {
          const reuse = newV === 0 ? 4.5 : newV === 1 ? 2.0 : newV === 2 ? 0.4 : -1.0;
          const dx = (triCx[ti] - mcx) * invScale, dy = (triCy[ti] - mcy) * invScale, dz = (triCz[ti] - mcz) * invScale;
          const dist = Math.hypot(dx, dy, dz);
          const ndot = triValid[ti] ? (triNrm[ti][0] * cAx[0] + triNrm[ti][1] * cAx[1] + triNrm[ti][2] * cAx[2]) : 0;
          const score = reuse + deadBonus + coneWeight * ndot - dist * 2.5;
          if (score > bestScore) { bestScore = score; bestIdx = ti; }
        }
        fi++;
      }
      if (bestIdx >= 0) {
        curTri = bestIdx;
      } else if (cVerts.length + 3 <= maxVerts) {
        // Pack unshared-vertex / disconnected triangles (e.g., flat-shaded meshes) spatially in Morton order
        // up to maxVerts (21 tris/cluster instead of 1!) so clusters stay compact & cone-cullable.
        let bestSp = -1, bestD2 = Infinity;
        for (let p = cursor, scanned = 0; p < tCount && scanned < 48; p++) {
          const ti = order[p];
          if (triUsed[ti]) continue;
          scanned++;
          if (coneWeight > 0 && triValid[ti] && (triNrm[ti][0] * sumNx + triNrm[ti][1] * sumNy + triNrm[ti][2] * sumNz) < 0) continue;
          const dx = triCx[ti] - mcx, dy = triCy[ti] - mcy, dz = triCz[ti] - mcz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= maxSpatialPatchD2 && d2 < bestD2) { bestD2 = d2; bestSp = ti; }
        }
        if (bestSp >= 0) curTri = bestSp;
        else break;
      } else {
        break;
      }
    }

    const sp = sphereOverride ?? computeSphere(positions, cVerts);
    clusters.push({
      tris: cTris,
      uniqueVerts: cVerts,
      selfSphere: sp,
      lodSphere: sp,
      parentSphere: sp,
      cone: computeS2Cone(cNrms),
      selfError,
      parentError: ROOT_PARENT_ERROR,
      lodLevel,
      groupId: 0,
    });
  }
  return clusters;
}

function partitionClustersJs(clusters, levelIndices, vCount, targetGroupSize) {
  const cCnt = levelIndices.length;
  if (cCnt <= targetGroupSize) return [levelIndices.slice()];

  const vDeg = new Uint32Array(vCount);
  for (let i = 0; i < cCnt; i++) {
    for (const v of clusters[levelIndices[i]].uniqueVerts) vDeg[v]++;
  }
  const vOff = new Uint32Array(vCount + 1);
  for (let v = 0; v < vCount; v++) vOff[v + 1] = vOff[v] + vDeg[v];
  const vCls = new Uint32Array(vOff[vCount]);
  const cur = vOff.slice(0, vCount);
  for (let li = 0; li < cCnt; li++) {
    for (const v of clusters[levelIndices[li]].uniqueVerts) vCls[cur[v]++] = li;
  }

  const adj = Array.from({ length: cCnt }, () => new Map());
  for (let li = 0; li < cCnt; li++) {
    const map = adj[li];
    for (const v of clusters[levelIndices[li]].uniqueVerts) {
      const s = vOff[v], e = vOff[v + 1];
      if (e - s <= 1) continue;
      for (let k = s; k < e; k++) {
        const ou = vCls[k];
        if (ou !== li) map.set(ou, (map.get(ou) ?? 0) + 1);
      }
    }
  }

  const assigned = new Uint8Array(cCnt);
  const groups = [];
  for (let seed = 0; seed < cCnt; seed++) {
    if (assigned[seed]) continue;
    const grp = [];
    const cands = new Map();
    let gcx = 0, gcy = 0, gcz = 0;
    const add = (li) => {
      assigned[li] = 1;
      grp.push(li);
      const sp = clusters[levelIndices[li]].selfSphere;
      gcx += sp[0]; gcy += sp[1]; gcz += sp[2];
      for (const [nb, w] of adj[li]) {
        if (!assigned[nb]) cands.set(nb, (cands.get(nb) ?? 0) + w);
      }
    };
    add(seed);
    while (grp.length < targetGroupSize) {
      const inv = 1 / grp.length;
      const mcx = gcx * inv, mcy = gcy * inv, mcz = gcz * inv;
      let best = -1, bestScore = -Infinity;
      for (const [nb, w] of cands) {
        if (assigned[nb]) { cands.delete(nb); continue; }
        const sp = clusters[levelIndices[nb]].selfSphere;
        const d = Math.hypot(sp[0] - mcx, sp[1] - mcy, sp[2] - mcz);
        const sc = (w * 4) / (1 + d / Math.max(sp[3], 1e-4));
        if (sc > bestScore) { bestScore = sc; best = nb; }
      }
      if (best >= 0) add(best);
      else break;
    }
    groups.push(grp.map((li) => levelIndices[li]));
  }
  // Merge any singleton group (e.g. UV-seam sliver cluster) into its spatially nearest neighbor group
  // so small seam clusters never strand at LOD 0..3 with ROOT_PARENT_ERROR.
  if (groups.length > 1) {
    for (let i = groups.length - 1; i >= 0 && groups.length > 1; i--) {
      if (groups[i].length > 1) continue;
      const sp = clusters[groups[i][0]].selfSphere;
      let bestJ = -1, bestD2 = Infinity;
      for (let j = 0; j < groups.length; j++) {
        if (j === i) continue;
        const osp = clusters[groups[j][0]].selfSphere;
        const dx = sp[0] - osp[0], dy = sp[1] - osp[1], dz = sp[2] - osp[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) { bestD2 = d2; bestJ = j; }
      }
      if (bestJ >= 0) {
        groups[bestJ].push(...groups[i]);
        groups.splice(i, 1);
      }
    }
  }
  return groups;
}

function simplifyGroupJs(positions, normals, uvs, groupTris, globalLocked, attrWeight, relaxOpenBorders = false, creaseState = null, targetReduction = 0.5, pinnedVerts = null) {
  const tCnt = groupTris.length;
  if (tCnt <= 4) return { tris: groupTris.slice(), error: 0 };
  const retain = Math.max(0.25, Math.min(0.75, 1 - (Number.isFinite(targetReduction) ? targetReduction : 0.5)));
  const targetTris = Math.max(2, Math.min(Math.max(2, tCnt - 1), Math.round(tCnt * retain)));

  const g2l = new Map();
  const l2g = [];
  const lTris = [];
  for (let i = 0; i < tCnt; i++) {
    const t = groupTris[i], lt = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const g = t[k];
      let lid = g2l.get(g);
      if (lid === undefined) { lid = l2g.length; g2l.set(g, lid); l2g.push(g); }
      lt[k] = lid;
    }
    if (lt[0] !== lt[1] && lt[1] !== lt[2] && lt[2] !== lt[0]) lTris.push(lt);
  }
  const lvCnt = l2g.length;
  if (lvCnt < 4 || lTris.length <= targetTris) return { tris: groupTris.slice(), error: 0 };

  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < lvCnt; i++) {
    const o = l2g[i] * 3;
    for (let a = 0; a < 3; a++) {
      const v = positions[o + a];
      if (v < mn[a]) mn[a] = v;
      if (v > mx[a]) mx[a] = v;
    }
  }
  const extent = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 1e-6);
  const invExt = 1 / extent;

  const lpos = new Float32Array(lvCnt * 3);
  const lnrm = new Float32Array(lvCnt * 3);
  const luv = new Float32Array(lvCnt * 2);
  const locked = new Uint8Array(lvCnt);
  const pinnedLocal = pinnedVerts ? new Uint8Array(lvCnt) : null;
  for (let i = 0; i < lvCnt; i++) {
    const g = l2g[i], o3 = g * 3, o2 = g * 2;
    lpos[i * 3] = (positions[o3] - mn[0]) * invExt;
    lpos[i * 3 + 1] = (positions[o3 + 1] - mn[1]) * invExt;
    lpos[i * 3 + 2] = (positions[o3 + 2] - mn[2]) * invExt;
    lnrm[i * 3] = normals[o3]; lnrm[i * 3 + 1] = normals[o3 + 1]; lnrm[i * 3 + 2] = normals[o3 + 2];
    luv[i * 2] = uvs[o2]; luv[i * 2 + 1] = uvs[o2 + 1];
    if (pinnedVerts && pinnedVerts[g]) { locked[i] = 1; pinnedLocal[i] = 1; }
    else if (globalLocked[g]) locked[i] = 1;
  }

  const seamTwin = new Int32Array(lvCnt);
  seamTwin.fill(-1);
  if (relaxOpenBorders && lvCnt >= 4) {
    // Weld coincident smooth-normal pole/apex fans (>= 3 verts, dist2 <= 1e-8, dot > 0.999) into
    // 1 locked watertight apex, and pair smooth UV-seam twins (== 2 verts) in `seamTwin` so both
    // sides of a UV seam collapse in lockstep (0 open cracks, 0 shark-fin ears, exact UVs!).
    const vOrd = Uint32Array.from({ length: lvCnt }, (_, i) => i);
    vOrd.sort((a, b) => lpos[a * 3] - lpos[b * 3]);
    const weld = Uint32Array.from({ length: lvCnt }, (_, i) => i);
    const vis = new Uint8Array(lvCnt);
    let anyWelded = false;
    for (let i = 0; i < lvCnt; i++) {
      const vi = vOrd[i];
      if (vis[vi] || locked[vi]) continue;
      const oi = vi * 3;
      const pix = lpos[oi], piy = lpos[oi + 1], piz = lpos[oi + 2];
      const nix = lnrm[oi], niy = lnrm[oi + 1], niz = lnrm[oi + 2];
      const grp = [vi];
      for (let j = i + 1; j < lvCnt; j++) {
        const vj = vOrd[j], oj = vj * 3;
        if (lpos[oj] - pix > 1e-4) break;
        if (vis[vj] || locked[vj]) continue;
        const dx = lpos[oj] - pix, dy = lpos[oj + 1] - piy, dz = lpos[oj + 2] - piz;
        if (dx * dx + dy * dy + dz * dz <= 1e-8 && nix * lnrm[oj] + niy * lnrm[oj + 1] + niz * lnrm[oj + 2] > 0.999) {
          grp.push(vj);
        }
      }
      if (grp.length === 2) {
        const v0 = grp[0], v1 = grp[1];
        vis[v0] = vis[v1] = 1;
        seamTwin[v0] = v1;
        seamTwin[v1] = v0;
      } else if (grp.length >= 3) {
        anyWelded = true;
        for (const vk of grp) { vis[vk] = 1; weld[vk] = vi; }
        locked[vi] = 1;
      }
    }
    if (anyWelded) {
      let wIdx = 0;
      for (let ti = 0; ti < lTris.length; ti++) {
        const a = weld[lTris[ti][0]], b = weld[lTris[ti][1]], c = weld[lTris[ti][2]];
        if (a !== b && b !== c && c !== a) lTris[wIdx++] = [a, b, c];
      }
      lTris.length = wIdx;
    }
  }

  const Q = new Float32Array(lvCnt * 11);
  const edgeCnt = new Map();
  const uniqueEdges = [];
  for (let ti = 0; ti < lTris.length; ti++) {
    const [a, b, c] = lTris[ti];
    const oa = a * 3, ob = b * 3, oc = c * 3;
    const e1x = lpos[ob] - lpos[oa], e1y = lpos[ob + 1] - lpos[oa + 1], e1z = lpos[ob + 2] - lpos[oa + 2];
    const e2x = lpos[oc] - lpos[oa], e2y = lpos[oc + 1] - lpos[oa + 1], e2z = lpos[oc + 2] - lpos[oa + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const nl = Math.hypot(nx, ny, nz);
    if (nl > 1e-12) {
      const inv = 1 / nl, ux = nx * inv, uy = ny * inv, uz = nz * inv;
      const d = -(ux * lpos[oa] + uy * lpos[oa + 1] + uz * lpos[oa + 2]);
      const w = nl * 0.5;
      for (const v of [a, b, c]) {
        const q = v * 11;
        Q[q] += ux * ux * w; Q[q + 1] += ux * uy * w; Q[q + 2] += ux * uz * w; Q[q + 3] += ux * d * w;
        Q[q + 4] += uy * uy * w; Q[q + 5] += uy * uz * w; Q[q + 6] += uy * d * w;
        Q[q + 7] += uz * uz * w; Q[q + 8] += uz * d * w; Q[q + 9] += d * d * w; Q[q + 10] += w;
      }
    }
    for (const [u, v] of [[a, b], [b, c], [c, a]]) {
      const lo = u < v ? u : v, hi = u < v ? v : u;
      const k = lo * 1048576 + hi;
      const prev = edgeCnt.get(k);
      if (prev === undefined) { edgeCnt.set(k, 1); uniqueEdges.push([lo, hi]); }
      else edgeCnt.set(k, prev + 1);
    }
  }

  const tangentDir = (dx, dy, dz, nx, ny, nz) => {
    const dn = dx * nx + dy * ny + dz * nz;
    const tx = dx - dn * nx, ty = dy - dn * ny, tz = dz - dn * nz;
    const tl2 = tx * tx + ty * ty + tz * tz;
    if (tl2 > 1e-8) {
      const inv = 1 / Math.sqrt(tl2);
      return [tx * inv, ty * inv, tz * inv];
    }
    return [dx, dy, dz];
  };

  const borderFlag = new Uint8Array(lvCnt);
  let borderUnique = 0;
  for (const [lo, hi] of uniqueEdges) {
    if (edgeCnt.get(lo * 1048576 + hi) === 1) {
      if (!borderFlag[lo]) { borderFlag[lo] = 1; borderUnique++; }
      if (!borderFlag[hi]) { borderFlag[hi] = 1; borderUnique++; }
    }
  }

  let creaseUnique = borderUnique;
  let unlockedBorder = 0;
  if (relaxOpenBorders) {
    creaseUnique = 0;
    for (let v = 0; v < lvCnt; v++) {
      if (borderFlag[v] && seamTwin[v] < 0) creaseUnique++;
    }
  } else {
    for (let v = 0; v < lvCnt; v++) {
      if (!locked[v] && borderFlag[v]) unlockedBorder++;
    }
  }

  const hasUnlockedBorder = !relaxOpenBorders && unlockedBorder * 10 > lvCnt * 9;
  const useCreaseTangents = hasUnlockedBorder || (relaxOpenBorders && creaseUnique > 0);
  const preserveBorders = hasUnlockedBorder || relaxOpenBorders;
  const cornerDotMax = hasUnlockedBorder ? -0.85 : -0.50;
  const bcosMin = hasUnlockedBorder ? 0.995 : 0.85;
  const borderDeg = new Uint8Array(lvCnt);
  const borderDir = new Float32Array(lvCnt * 3);
  if (!preserveBorders) {
    for (let v = 0; v < lvCnt; v++) if (borderFlag[v]) locked[v] = 1;
  } else if (useCreaseTangents) {
    for (const [lo, hi] of uniqueEdges) {
      if (edgeCnt.get(lo * 1048576 + hi) !== 1 || !borderFlag[lo] || !borderFlag[hi]) continue;
      if (relaxOpenBorders && (seamTwin[lo] >= 0 || seamTwin[hi] >= 0)) continue;
      const d = norm3(lpos[hi * 3] - lpos[lo * 3], lpos[hi * 3 + 1] - lpos[lo * 3 + 1], lpos[hi * 3 + 2] - lpos[lo * 3 + 2]);
      const tLo = tangentDir(d[0], d[1], d[2], lnrm[lo * 3], lnrm[lo * 3 + 1], lnrm[lo * 3 + 2]);
      const dlo = ++borderDeg[lo];
      if (dlo === 1) { borderDir[lo * 3] = tLo[0]; borderDir[lo * 3 + 1] = tLo[1]; borderDir[lo * 3 + 2] = tLo[2]; }
      else if (dlo === 2) {
        if (borderDir[lo * 3] * tLo[0] + borderDir[lo * 3 + 1] * tLo[1] + borderDir[lo * 3 + 2] * tLo[2] > cornerDotMax) locked[lo] = 1;
      } else locked[lo] = 1;
      const tHi = tangentDir(-d[0], -d[1], -d[2], lnrm[hi * 3], lnrm[hi * 3 + 1], lnrm[hi * 3 + 2]);
      const dhi = ++borderDeg[hi];
      if (dhi === 1) { borderDir[hi * 3] = tHi[0]; borderDir[hi * 3 + 1] = tHi[1]; borderDir[hi * 3 + 2] = tHi[2]; }
      else if (dhi === 2) {
        if (borderDir[hi * 3] * tHi[0] + borderDir[hi * 3 + 1] * tHi[1] + borderDir[hi * 3 + 2] * tHi[2] > cornerDotMax) locked[hi] = 1;
      } else locked[hi] = 1;
    }
    for (let v = 0; v < lvCnt; v++) if (borderDeg[v] === 1) locked[v] = 1;
  }

  const vAdj = Array.from({ length: lvCnt }, () => []);
  for (let ti = 0; ti < lTris.length; ti++) {
    const [a, b, c] = lTris[ti];
    vAdj[a].push(ti); vAdj[b].push(ti); vAdj[c].push(ti);
  }

  const remap = Uint32Array.from({ length: lvCnt }, (_, i) => i);
  const findRep = (v) => {
    let r = v;
    while (remap[r] !== r) r = remap[r];
    while (remap[v] !== r) { const n = remap[v]; remap[v] = r; v = n; }
    return r;
  };
  const evalQ = (u, v, x, y, z) => {
    const qu = u * 11, qv = v * 11;
    const a00 = Q[qu] + Q[qv], a01 = Q[qu + 1] + Q[qv + 1], a02 = Q[qu + 2] + Q[qv + 2], a03 = Q[qu + 3] + Q[qv + 3];
    const a11 = Q[qu + 4] + Q[qv + 4], a12 = Q[qu + 5] + Q[qv + 5], a13 = Q[qu + 6] + Q[qv + 6];
    const a22 = Q[qu + 7] + Q[qv + 7], a23 = Q[qu + 8] + Q[qv + 8], a33 = Q[qu + 9] + Q[qv + 9];
    const e = a00 * x * x + a11 * y * y + a22 * z * z + 2 * (a01 * x * y + a02 * x * z + a12 * y * z + a03 * x + a13 * y + a23 * z) + a33;
    return e > 0 ? e : 0;
  };

  const triDead = new Uint8Array(lTris.length);
  let liveTris = lTris.length;
  let maxErrSq = 0, sumErrSq = 0, totalCollapsed = 0;
  const touched = new Uint32Array(lvCnt);
  const absorbed = new Uint8Array(lvCnt);
  let passId = 0;

  // Precompute exact pre-collapse per-edge chordal sagitta floor ONCE (matching Rust WASM parity;
  // prevents multi-pass remapped 2L-3L edges from inflating sagittaSq 16x-81x on passes 1..5).
  const edgeSagittaSq = new Float32Array(uniqueEdges.length);
  const edgeRawSagSq = new Float32Array(uniqueEdges.length);
  for (let ei = 0; ei < uniqueEdges.length; ei++) {
    const ou = uniqueEdges[ei][0] * 3, ov = uniqueEdges[ei][1] * 3;
    const dx = lpos[ov] - lpos[ou], dy = lpos[ov + 1] - lpos[ou + 1], dz = lpos[ov + 2] - lpos[ou + 2];
    const duN = -(dx * lnrm[ou] + dy * lnrm[ou + 1] + dz * lnrm[ou + 2]);
    const dvN = dx * lnrm[ov] + dy * lnrm[ov + 1] + dz * lnrm[ov + 2];
    if (duN * dvN > 0) {
      const symCurv = Math.min(Math.abs(duN), Math.abs(dvN));
      const sc2 = symCurv * symCurv;
      const nc = Math.max(0, lnrm[ou] * lnrm[ov] + lnrm[ou + 1] * lnrm[ov + 1] + lnrm[ou + 2] * lnrm[ov + 2]);
      const n2 = nc * nc, n4 = n2 * n2, n8 = n4 * n4, n16 = n8 * n8, n32 = n16 * n16, n64 = n32 * n32, n128 = n64 * n64;
      edgeRawSagSq[ei] = sc2;
      edgeSagittaSq[ei] = (0.80 + 120.0 * n128) * sc2;
    }
  }

  for (let pass = 0; pass < 6 && liveTris > targetTris; pass++) {
    passId++;
    const cands = [];
    for (let ei = 0; ei < uniqueEdges.length; ei++) {
      const u = findRep(uniqueEdges[ei][0]), v = findRep(uniqueEdges[ei][1]);
      if (u === v) continue;
      let lu = locked[u] !== 0, lv = locked[v] !== 0;
      if (lu && lv) continue;
      const bu = borderFlag[u] !== 0, bv = borderFlag[v] !== 0;
      const ou = u * 3, ov = v * 3;
      const dx = lpos[ov] - lpos[ou], dy = lpos[ov + 1] - lpos[ou + 1], dz = lpos[ov + 2] - lpos[ou + 2];
      const elen2 = dx * dx + dy * dy + dz * dz;
      // Preserve open-border, UV-seam & hard-edge silhouettes: never pull a border/seam vertex inward,
      // pair smooth UV-seam edges across twins, and allow seam verts to collapse into a locked welded pole!
      if (preserveBorders) {
        const tu = relaxOpenBorders ? seamTwin[u] : -1;
        const tv = relaxOpenBorders ? seamTwin[v] : -1;
        if (bu !== bv) {
          if (bu) {
            if (relaxOpenBorders && tu >= 0 && lv) { if (u > tu) continue; }
            else lu = true;
          } else if (relaxOpenBorders && tv >= 0 && lu) {
            if (v > tv) continue;
          } else {
            lv = true;
          }
          if (lu && lv) continue;
        } else if (bu && bv) {
          const eoLo = uniqueEdges[ei][0], eoHi = uniqueEdges[ei][1];
          if (edgeCnt.get(eoLo * 1048576 + eoHi) !== 1) continue;
          if (relaxOpenBorders && tu >= 0 && tv >= 0 && u > tu) continue;
          if (useCreaseTangents && elen2 > 1e-20) {
            const invE = 1 / Math.sqrt(elen2);
            const ex = dx * invE, ey = dy * invE, ez = dz * invE;
            if (!lu && borderDeg[u]) {
              const tU = tangentDir(ex, ey, ez, lnrm[ou], lnrm[ou + 1], lnrm[ou + 2]);
              if (Math.abs(borderDir[ou] * tU[0] + borderDir[ou + 1] * tU[1] + borderDir[ou + 2] * tU[2]) < bcosMin) continue;
            }
            if (!lv && borderDeg[v]) {
              const tV = tangentDir(ex, ey, ez, lnrm[ov], lnrm[ov + 1], lnrm[ov + 2]);
              if (Math.abs(borderDir[ov] * tV[0] + borderDir[ov + 1] * tV[1] + borderDir[ov + 2] * tV[2]) < bcosMin) continue;
            }
          }
        }
      }
      const ndot = Math.max(-1, Math.min(1, lnrm[ou] * lnrm[ov] + lnrm[ou + 1] * lnrm[ov + 1] + lnrm[ou + 2] * lnrm[ov + 2]));
      const du = luv[u * 2] - luv[v * 2], dv = luv[u * 2 + 1] - luv[v * 2 + 1];
      const attrPen = attrWeight * ((1 - ndot) * 0.025 + Math.min(1, du * du + dv * dv) * 0.02) * elen2;
      let src, dst, geomErr;
      if (lu) { src = v; dst = u; geomErr = evalQ(u, v, lpos[ou], lpos[ou + 1], lpos[ou + 2]); }
      else if (lv) { src = u; dst = v; geomErr = evalQ(u, v, lpos[ov], lpos[ov + 1], lpos[ov + 2]); }
      else {
        const eu = evalQ(u, v, lpos[ou], lpos[ou + 1], lpos[ou + 2]);
        const ev = evalQ(u, v, lpos[ov], lpos[ov + 1], lpos[ov + 2]);
        if (eu <= ev) { src = v; dst = u; geomErr = eu; }
        else { src = u; dst = v; geomErr = ev; }
      }
      const qNorm = geomErr / Math.max(Q[u * 11 + 10] + Q[v * 11 + 10], 1e-6);
      const errN = Math.max(qNorm, edgeSagittaSq[ei]);
      cands.push({ src, dst, cost: qNorm + edgeRawSagSq[ei] + attrPen + elen2 * 1e-4, geomErr: errN });
    }
    if (!cands.length) break;
    cands.sort((a, b) => a.cost - b.cost);

    let collapsed = 0;
    for (let ci = 0; ci < cands.length && liveTris > targetTris; ci++) {
      const c = cands[ci];
      const src = findRep(c.src), dst = findRep(c.dst);
      if (src === dst || locked[src] || absorbed[src] || touched[src] === passId || touched[dst] === passId) continue;
      const twinSRaw = relaxOpenBorders ? seamTwin[src] : -1;
      const isPoleDst = relaxOpenBorders && twinSRaw >= 0 && locked[dst] !== 0 && !borderFlag[dst];
      if (preserveBorders && borderFlag[src]) {
        if (!borderFlag[dst] && !isPoleDst) continue;
        if (useCreaseTangents && twinSRaw < 0) {
          const ex = lpos[dst * 3] - lpos[src * 3], ey = lpos[dst * 3 + 1] - lpos[src * 3 + 1], ez = lpos[dst * 3 + 2] - lpos[src * 3 + 2];
          const el2 = ex * ex + ey * ey + ez * ez;
          if (el2 > 1e-20) {
            const invE = 1 / Math.sqrt(el2);
            const ux = ex * invE, uy = ey * invE, uz = ez * invE;
            if (borderDeg[src]) {
              const tS = tangentDir(ux, uy, uz, lnrm[src * 3], lnrm[src * 3 + 1], lnrm[src * 3 + 2]);
              if (Math.abs(borderDir[src * 3] * tS[0] + borderDir[src * 3 + 1] * tS[1] + borderDir[src * 3 + 2] * tS[2]) < bcosMin) continue;
            }
            if (!locked[dst] && borderDeg[dst]) {
              const tD = tangentDir(ux, uy, uz, lnrm[dst * 3], lnrm[dst * 3 + 1], lnrm[dst * 3 + 2]);
              if (Math.abs(borderDir[dst * 3] * tD[0] + borderDir[dst * 3 + 1] * tD[1] + borderDir[dst * 3 + 2] * tD[2]) < bcosMin) continue;
            }
          }
        }
      }
      const sides = [[src, dst]];
      if (twinSRaw >= 0) {
        const tSrc = findRep(twinSRaw);
        const twinDRaw = seamTwin[dst];
        const tDst = twinDRaw >= 0 ? findRep(twinDRaw) : (isPoleDst ? dst : -1);
        if (tDst < 0 || tSrc === tDst || tSrc === src || tSrc === dst) continue;
        if (locked[tSrc] || absorbed[tSrc] || touched[tSrc] === passId || (tDst !== dst && touched[tDst] === passId)) continue;
        sides.push([tSrc, tDst]);
      }
      let flips = false;
      for (let si = 0; si < sides.length; si++) {
        const sV = sides[si][0], dV = sides[si][1];
        const od = dV * 3, os = sV * 3;
        const dstPin = pinnedLocal !== null && pinnedLocal[dV] !== 0;
        let opp0 = -1, opp1 = -1, opp0Surv = false, opp1Surv = false;
        if (dstPin) {
          for (const ti of vAdj[sV]) {
            if (triDead[ti]) continue;
            const a = findRep(lTris[ti][0]), b = findRep(lTris[ti][1]), cv = findRep(lTris[ti][2]);
            if (a === b || b === cv || cv === a) continue;
            if (a === dV || b === dV || cv === dV) {
              const opp = a !== sV && a !== dV ? a : b !== sV && b !== dV ? b : cv;
              if (opp0 < 0) opp0 = opp; else if (opp1 < 0 && opp !== opp0) opp1 = opp;
            }
          }
        }
        let sideSurv = 0, sideDead = 0;
        for (const ti of vAdj[sV]) {
          if (triDead[ti]) continue;
          const a = findRep(lTris[ti][0]), b = findRep(lTris[ti][1]), cv = findRep(lTris[ti][2]);
          if (a === b || b === cv || cv === a || a === dV || b === dV || cv === dV) { sideDead++; continue; }
          const [p1, p2] = a === sV ? [b, cv] : b === sV ? [cv, a] : [a, b];
          if (dstPin) {
            if ((pinnedLocal[p1] && p1 !== opp0 && p1 !== opp1) || (pinnedLocal[p2] && p2 !== opp0 && p2 !== opp1)) {
              flips = true;
              break;
            }
            if (p1 === opp0 || p2 === opp0) opp0Surv = true;
            if (p1 === opp1 || p2 === opp1) opp1Surv = true;
          }
          sideSurv++;
          const o1 = p1 * 3, o2 = p2 * 3;
          const bx = lpos[o2] - lpos[o1], by = lpos[o2 + 1] - lpos[o1 + 1], bz = lpos[o2 + 2] - lpos[o1 + 2];
          const ox = lpos[os] - lpos[o1], oy = lpos[os + 1] - lpos[o1 + 1], oz = lpos[os + 2] - lpos[o1 + 2];
          const onx = oy * bz - oz * by, ony = oz * bx - ox * bz, onz = ox * by - oy * bx;
          const ol2 = onx * onx + ony * ony + onz * onz;
          const nx0 = lpos[od] - lpos[o1], ny0 = lpos[od + 1] - lpos[o1 + 1], nz0 = lpos[od + 2] - lpos[o1 + 2];
          const nnx = ny0 * bz - nz0 * by, nny = nz0 * bx - nx0 * bz, nnz = nx0 * by - ny0 * bx;
          const nl2 = nnx * nnx + nny * nny + nnz * nnz;
          const dot = onx * nnx + ony * nny + onz * nnz;
          if (nl2 <= 1e-18 || (ol2 > 1e-18 && (dot <= 0 || dot * dot < 0.16 * ol2 * nl2))) {
            flips = true;
            break;
          }
          const vnx = lnrm[od] + lnrm[o1] + lnrm[o2];
          const vny = lnrm[od + 1] + lnrm[o1 + 1] + lnrm[o2 + 1];
          const vnz = lnrm[od + 2] + lnrm[o1 + 2] + lnrm[o2 + 2];
          const vnl2 = vnx * vnx + vny * vny + vnz * vnz;
          if (vnl2 > 0.25) {
            const vdot = -(nnx * vnx + nny * vny + nnz * vnz);
            if (vdot <= 0 || vdot * vdot < 0.12 * nl2 * vnl2) {
              flips = true;
              break;
            }
          }
        }
        if (dstPin && ((opp0 >= 0 && pinnedLocal[opp0] && !opp0Surv) || (opp1 >= 0 && pinnedLocal[opp1] && !opp1Surv))) { flips = true; break; }
        if (flips || sideSurv === 0 || (sides.length === 2 && sideDead === 0)) { flips = true; break; }
      }
      if (flips) continue;
      for (let si = 0; si < sides.length; si++) {
        const sV = sides[si][0], dV = sides[si][1];
        remap[sV] = dV;
        absorbed[dV] = 1;
        for (let k = 0; k < 11; k++) Q[dV * 11 + k] += Q[sV * 11 + k];
        touched[sV] = touched[dV] = passId;
        for (const ti of vAdj[sV]) {
          if (triDead[ti]) continue;
          const a = findRep(lTris[ti][0]), b = findRep(lTris[ti][1]), cv = findRep(lTris[ti][2]);
          touched[a] = touched[b] = touched[cv] = passId;
          if (a === b || b === cv || cv === a) { triDead[ti] = 1; liveTris--; }
        }
      }
      if (c.geomErr > maxErrSq) maxErrSq = c.geomErr;
      sumErrSq += c.geomErr;
      totalCollapsed++;
      collapsed++;
    }
    if (!collapsed) break;
  }

  const outTris = [];
  for (let ti = 0; ti < lTris.length; ti++) {
    if (triDead[ti]) continue;
    const a = findRep(lTris[ti][0]), b = findRep(lTris[ti][1]), c = findRep(lTris[ti][2]);
    if (a !== b && b !== c && c !== a) outTris.push([l2g[a], l2g[b], l2g[c]]);
  }
  const rmsSq = totalCollapsed > 0 ? sumErrSq / totalCollapsed : 0;
  const blendedSq = 0.88 * rmsSq + 0.12 * maxErrSq;
  return { tris: outTris, error: Math.sqrt(Math.max(0, blendedSq)) * extent };
}

function fillGroupBvh8Js(groups, order, s, e, outNodes, nodeIdx) {
  const n = e - s;
  const spheres = [];
  let minErr = Infinity, maxPerr = 0;
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = s; i < e; i++) {
    const g = groups[order[i]];
    spheres.push(g.sphere);
    if (g.minError < minErr) minErr = g.minError;
    if (g.maxParentError > maxPerr) maxPerr = g.maxParentError;
    for (let a = 0; a < 3; a++) {
      if (g.sphere[a] < mn[a]) mn[a] = g.sphere[a];
      if (g.sphere[a] > mx[a]) mx[a] = g.sphere[a];
    }
  }
  const sp = mergeSpheres(spheres);
  const base = nodeIdx * MESHLET_BVH_WORDS;
  outNodes[base] = f32ToBits(sp[0]);
  outNodes[base + 1] = f32ToBits(sp[1]);
  outNodes[base + 2] = f32ToBits(sp[2]);
  outNodes[base + 3] = f32ToBits(sp[3]);
  outNodes[base + 4] = f32ToBits(minErr);
  outNodes[base + 5] = f32ToBits(maxPerr);

  if (n <= 1) {
    const g = groups[order[s]];
    outNodes[base + 6] = g.clusterStart >>> 0;
    outNodes[base + 7] = (0x80000000 | g.clusterCount) >>> 0;
    return;
  }

  let axis = 0;
  if (mx[1] - mn[1] > mx[axis] - mn[axis]) axis = 1;
  if (mx[2] - mn[2] > mx[axis] - mn[axis]) axis = 2;
  const slice = order.slice(s, e).sort((a, b) => groups[a].sphere[axis] - groups[b].sphere[axis]);
  for (let i = 0; i < n; i++) order[s + i] = slice[i];

  const childCnt = Math.min(8, n);
  const firstChild = outNodes.length / MESHLET_BVH_WORDS;
  for (let k = 0; k < childCnt * MESHLET_BVH_WORDS; k++) outNodes.push(0);
  outNodes[base + 6] = firstChild >>> 0;
  outNodes[base + 7] = childCnt >>> 0;

  for (let ci = 0; ci < childCnt; ci++) {
    const cs = s + Math.floor((ci * n) / childCnt);
    const ce = s + Math.floor(((ci + 1) * n) / childCnt);
    fillGroupBvh8Js(groups, order, cs, ce, outNodes, firstChild + ci);
  }
}

/**
 * Pure-JS fallback for `crates/gelatin-meshlet` producing the exact same binary layout.
 */
export function buildMeshletDagJs(positions, normalsIn, uvsIn, indices, opts = {}) {
  const vCount = (positions.length / 3) | 0;
  const iCount = indices.length;
  const maxVerts = Math.max(16, Math.min(64, opts.maxVerts ?? 64));
  const maxTris = Math.max(16, Math.min(124, opts.maxTris ?? 124));
  const coneWeight = opts.coneWeight ?? 0.5;
  const attrWeight = opts.attrWeight ?? 0.5;
  const targetReduction = Math.max(0.25, Math.min(0.75, opts.targetReduction ?? 0.5));
  const pinnedVerts = opts.lockedVerts?.length >= vCount ? opts.lockedVerts : null;

  let normals = normalsIn;
  if (!normals || normals.length < vCount * 3) {
    normals = new Float32Array(vCount * 3);
    for (let i = 0; i < iCount; i += 3) {
      const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
      const e1x = positions[b] - positions[a], e1y = positions[b + 1] - positions[a + 1], e1z = positions[b + 2] - positions[a + 2];
      const e2x = positions[c] - positions[a], e2y = positions[c + 1] - positions[a + 1], e2z = positions[c + 2] - positions[a + 2];
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      for (const o of [a, b, c]) { normals[o] += nx; normals[o + 1] += ny; normals[o + 2] += nz; }
    }
    for (let v = 0; v < vCount; v++) {
      const o = v * 3, n = norm3(normals[o], normals[o + 1], normals[o + 2]);
      normals[o] = n[0]; normals[o + 1] = n[1]; normals[o + 2] = n[2];
    }
  }
  const uvs = (uvsIn && uvsIn.length >= vCount * 2) ? uvsIn : new Float32Array(vCount * 2);

  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    for (let a = 0; a < 3; a++) {
      const p = positions[o + a];
      if (p < mn[a]) mn[a] = p;
      if (p > mx[a]) mx[a] = p;
    }
  }
  const extent = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 1e-6);
  const invExt = 1 / extent;

  const baseTris = [];
  for (let i = 0; i < iCount; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    if (a < vCount && b < vCount && c < vCount && a !== b && b !== c && c !== a) baseTris.push([a, b, c]);
  }
  if (!baseTris.length) throw new RangeError('buildMeshletDagWasm: mesh has no valid triangles');

  const allClusters = buildClustersJs(positions, vCount, baseTris, maxVerts, maxTris, coneWeight, 0, 0, null);
  const leafCount = allClusters.length;
  let active = Array.from({ length: leafCount }, (_, i) => i);
  const groupsMeta = [];
  let lodLevel = 0;

  const vertOwner = new Int32Array(vCount);
  const globalLocked = new Uint8Array(vCount);
  const creaseState = { inited: false, vert: new Uint8Array(vCount) };

  let forceSuperGroup = false;

  while ((active.length > 2 || (active.length === 2 && !forceSuperGroup)) && baseTris.length > 36 && lodLevel < 15) {
    const useSuper = forceSuperGroup || active.length <= 32;
    const tGrp = useSuper ? active.length : 8;
    const parts = partitionClustersJs(allClusters, active, vCount, tGrp);
    const relaxOpen = parts.length === 1 && (forceSuperGroup || active.length <= 32);
    vertOwner.fill(-1);
    globalLocked.fill(0);
    for (let gi = 0; gi < parts.length; gi++) {
      for (const ci of parts[gi]) {
        for (const v of allClusters[ci].uniqueVerts) {
          if (vertOwner[v] === -1) vertOwner[v] = gi;
          else if (vertOwner[v] !== gi) globalLocked[v] = 1;
        }
      }
    }
    const nextLevel = lodLevel + 1;
    const prevClLen = allClusters.length, prevGrpLen = groupsMeta.length;
    let levelReduced = false;
    const nextActive = [];
    for (const grp of parts) {
      const gid = groupsMeta.length;
      const gTris = [], gSpheres = [];
      let minChildErr = Infinity, maxChildErr = 0, hasSharedSeam = false;
      for (const ci of grp) {
        const c = allClusters[ci];
        gTris.push(...c.tris);
        gSpheres.push(c.lodSphere);
        if (c.selfError < minChildErr) minChildErr = c.selfError;
        if (c.selfError > maxChildErr) maxChildErr = c.selfError;
        if (!hasSharedSeam) {
          for (const v of c.uniqueVerts) { if (globalLocked[v]) { hasSharedSeam = true; break; } }
        }
      }
      if (!Number.isFinite(minChildErr)) minChildErr = 0;
      let gSphere;
      if (lodLevel === 0) {
        const gVerts = [];
        for (const ci of grp) gVerts.push(...allClusters[ci].uniqueVerts);
        gSphere = computeSphere(positions, gVerts);
      } else {
        gSphere = mergeSpheres(gSpheres);
        for (const ci of grp) gSpheres.push(allClusters[ci].selfSphere);
      }
      gSpheres.push(gSphere);
      const bvhSphere = mergeSpheres(gSpheres);
      const { tris: simpTris, error: qemErr } = simplifyGroupJs(positions, normals, uvs, gTris, globalLocked, attrWeight, relaxOpen, creaseState, targetReduction, pinnedVerts);
      if (simpTris.length < gTris.length) levelReduced = true;
      const parentErr = Math.max(maxChildErr + extent * 1e-5, Math.hypot(maxChildErr, qemErr));
      const madeProgress = (simpTris.length >= 2 && simpTris.length < gTris.length && (simpTris.length * 10 <= gTris.length * 9 || parts.length === 1))
        || (hasSharedSeam && parts.length > 1 && lodLevel < 13);
      if (!madeProgress) {
        for (const ci of grp) {
          allClusters[ci].groupId = gid;
          allClusters[ci].parentSphere = gSphere;
          allClusters[ci].parentError = ROOT_PARENT_ERROR;
        }
        groupsMeta.push({ sphere: bvhSphere, minError: minChildErr, maxParentError: ROOT_PARENT_ERROR, clusterStart: grp[0], clusterCount: grp.length });
        continue;
      }
      // Keep tight per-cluster spheres & stronger cone affinity on LOD1+ for high S^2 backface culling!
      const parents = buildClustersJs(positions, vCount, simpTris, maxVerts, maxTris, coneWeight * (1 + nextLevel * 0.75), nextLevel, parentErr, null);
      const gsp = gSphere;
      for (const pc of parents) {
        pc.lodSphere = gsp;
        nextActive.push(allClusters.length);
        allClusters.push(pc);
      }
      for (const ci of grp) {
        allClusters[ci].groupId = gid;
        allClusters[ci].parentSphere = gsp;
        allClusters[ci].parentError = parentErr;
      }
      groupsMeta.push({ sphere: bvhSphere, minError: minChildErr, maxParentError: parentErr, clusterStart: grp[0], clusterCount: grp.length });
    }
    if (!levelReduced) {
      allClusters.length = prevClLen;
      groupsMeta.length = prevGrpLen;
      if (parts.length > 1 && active.length <= 64 && !forceSuperGroup) {
        forceSuperGroup = true;
        continue;
      }
      break;
    }
    if (!nextActive.length) { active = []; break; }
    const stalled = nextActive.length >= active.length;
    if (stalled && parts.length > 1 && active.length <= 64 && !forceSuperGroup) {
      allClusters.length = prevClLen;
      groupsMeta.length = prevGrpLen;
      forceSuperGroup = true;
      continue;
    }
    forceSuperGroup = parts.length > 1 && nextActive.length <= 64 && nextActive.length * 4 > active.length * 3;
    active = nextActive;
    lodLevel = nextLevel;
    if (stalled) break;
  }

  if (active.length) {
    for (let idx = 0; idx < active.length; idx += 8) {
      const end = Math.min(idx + 8, active.length);
      const gid = groupsMeta.length;
      const rSpheres = [];
      let minE = Infinity;
      for (let k = idx; k < end; k++) {
        const ci = active[k];
        allClusters[ci].groupId = gid;
        allClusters[ci].parentError = ROOT_PARENT_ERROR;
        rSpheres.push(allClusters[ci].lodSphere, allClusters[ci].selfSphere);
        if (allClusters[ci].selfError < minE) minE = allClusters[ci].selfError;
      }
      groupsMeta.push({ sphere: mergeSpheres(rSpheres), minError: Number.isFinite(minE) ? minE : 0, maxParentError: ROOT_PARENT_ERROR, clusterStart: active[idx], clusterCount: end - idx });
    }
  }

  const gCnt = groupsMeta.length;
  const gCounts = new Uint32Array(gCnt);
  for (const c of allClusters) gCounts[Math.min(c.groupId, gCnt - 1)]++;
  const gStarts = new Uint32Array(gCnt);
  for (let g = 0, acc = 0; g < gCnt; g++) {
    gStarts[g] = acc;
    groupsMeta[g].clusterStart = acc;
    groupsMeta[g].clusterCount = gCounts[g];
    acc += gCounts[g];
  }
  const gWrite = gStarts.slice();
  const clusterOrder = new Uint32Array(allClusters.length);
  for (let i = 0; i < allClusters.length; i++) {
    const gid = Math.min(allClusters[i].groupId, gCnt - 1);
    clusterOrder[gWrite[gid]++] = i;
  }

  const quantVerts = new Uint32Array(vCount * 4);
  for (let v = 0; v < vCount; v++) {
    const o3 = v * 3, o2 = v * 2, d = v * 4;
    const qx = Math.max(0, Math.min(65535, Math.round(((positions[o3] - mn[0]) * invExt) * 65535)));
    const qy = Math.max(0, Math.min(65535, Math.round(((positions[o3 + 1] - mn[1]) * invExt) * 65535)));
    const qz = Math.max(0, Math.min(65535, Math.round(((positions[o3 + 2] - mn[2]) * invExt) * 65535)));
    quantVerts[d] = (qx | (qy << 16)) >>> 0;
    quantVerts[d + 1] = (qz | 0xff000000) >>> 0;
    quantVerts[d + 2] = octEncodeSnorm16(normals[o3], normals[o3 + 1], normals[o3 + 2]);
    quantVerts[d + 3] = (f32ToF16(uvs[o2]) | (f32ToF16(uvs[o2 + 1]) << 16)) >>> 0;
  }

  const mVertsArr = [], mTrisArr = [];
  const descriptors = new Uint32Array(allClusters.length * MESHLET_DESC_WORDS);
  const lodSpheres = new Float32Array(allClusters.length * 4);
  const localLut = new Uint8Array(vCount);
  let coneCullable = 0, coarseStart = 0, coarseCnt = 0;

  for (let ni = 0; ni < clusterOrder.length; ni++) {
    const c = allClusters[clusterOrder[ni]];
    const vOff = mVertsArr.length;
    for (let li = 0; li < c.uniqueVerts.length; li++) {
      localLut[c.uniqueVerts[li]] = li;
      mVertsArr.push(c.uniqueVerts[li]);
    }
    const tOff = mTrisArr.length;
    for (const tri of c.tris) {
      mTrisArr.push((localLut[tri[0]] | (localLut[tri[1]] << 8) | (localLut[tri[2]] << 16)) >>> 0);
    }
    if (c.cone[3] < 0.999) coneCullable++;
    if (c.lodLevel === lodLevel) {
      if (!coarseCnt) coarseStart = ni;
      coarseCnt++;
    }
    const base = ni * MESHLET_DESC_WORDS;
    descriptors[base] = f32ToBits(c.selfSphere[0]);
    descriptors[base + 1] = f32ToBits(c.selfSphere[1]);
    descriptors[base + 2] = f32ToBits(c.selfSphere[2]);
    descriptors[base + 3] = f32ToBits(c.selfSphere[3]);
    descriptors[base + 4] = f32ToBits(c.parentSphere[0]);
    descriptors[base + 5] = f32ToBits(c.parentSphere[1]);
    descriptors[base + 6] = f32ToBits(c.parentSphere[2]);
    descriptors[base + 7] = f32ToBits(c.parentSphere[3]);
    descriptors[base + 8] = f32ToBits(c.cone[0]);
    descriptors[base + 9] = f32ToBits(c.cone[1]);
    descriptors[base + 10] = f32ToBits(c.cone[2]);
    descriptors[base + 11] = f32ToBits(c.cone[3]);
    descriptors[base + 12] = f32ToBits(c.selfError);
    descriptors[base + 13] = f32ToBits(c.parentError);
    descriptors[base + 14] = vOff >>> 0;
    descriptors[base + 15] = tOff >>> 0;
    descriptors[base + 16] = ((c.uniqueVerts.length & 0xff) | ((c.tris.length & 0xff) << 8) | ((c.lodLevel & 0xff) << 16)) >>> 0;
    descriptors[base + 17] = c.groupId >>> 0;
    const lBase = ni * 4;
    lodSpheres[lBase] = c.lodSphere[0];
    lodSpheres[lBase + 1] = c.lodSphere[1];
    lodSpheres[lBase + 2] = c.lodSphere[2];
    lodSpheres[lBase + 3] = c.lodSphere[3];
  }

  const bvhArr = gCnt ? new Array(MESHLET_BVH_WORDS).fill(0) : [];
  if (gCnt) {
    const gOrder = Array.from({ length: gCnt }, (_, i) => i);
    fillGroupBvh8Js(groupsMeta, gOrder, 0, gCnt, bvhArr, 0);
  }
  const bvhNodes = new Uint32Array(bvhArr);
  const meshletVerts = new Uint32Array(mVertsArr);
  const meshletTris = new Uint32Array(mTrisArr);
  const bvhNodeCount = (bvhNodes.length / MESHLET_BVH_WORDS) | 0;
  const header = new Float32Array([
    mn[0], mn[1], mn[2], extent,
    allClusters.length, gCnt, bvhNodeCount, vCount,
    meshletVerts.length, meshletTris.length, lodLevel + 1,
    coarseStart, Math.max(1, coarseCnt), leafCount,
    coneCullable / Math.max(1, allClusters.length), 0,
  ]);
  return formatMeshletDagResult(header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes, 'js', lodSpheres);
}

/** Format raw typed arrays from WASM or JS into the unified MeshletDag object. */
export function formatMeshletDagResult(header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes, backend, lodSpheres = null) {
  const clusterCount = Math.trunc(descriptors.length / MESHLET_DESC_WORDS) || (header[4] | 0);
  const validLodSpheres = lodSpheres && lodSpheres.length === clusterCount * 4
    ? (lodSpheres instanceof Float32Array ? lodSpheres : new Float32Array(lodSpheres))
    : null;
  return {
    header,
    boundsMin: [header[0], header[1], header[2]],
    boundsExtent: header[3],
    clusterCount,
    groupCount: header[5] | 0,
    bvhNodeCount: Math.trunc(bvhNodes.length / MESHLET_BVH_WORDS) || (header[6] | 0),
    vertexCount: (quantVerts.length >>> 2) || (header[7] | 0),
    lodLevels: header[10] | 0,
    coarseClusterStart: header[11] | 0,
    coarseClusterCount: header[12] | 0,
    leafCount: header[13] | 0,
    coneCullRatio: header[14],
    quantVerts,
    meshletVerts,
    meshletTris,
    descriptors,
    descriptorsF32: new Float32Array(descriptors.buffer, descriptors.byteOffset, descriptors.length),
    lodSpheres: validLodSpheres,
    bvhNodes,
    bvhNodesF32: new Float32Array(bvhNodes.buffer, bvhNodes.byteOffset, bvhNodes.length),
    backend,
  };
}

// Keep helper reference for bitsToF32 used when inspecting descriptors
export { bitsToF32 };
