// @gelatin/engine/geom/builder — High-throughput geometric-growth typed-array MeshBuilder.

import { computeBounds } from '../core/index.mjs';
import { computeNormals, computeSurfaceDerivatives, computeTriplanarUVs } from './derivatives.mjs';
import { validateOpts } from './util.mjs';

const BUILDER_OPTS = new Set(['computeDerivatives', 'computeNormals', 'uvMode']);

/**
 * Geometric-growth typed-array mesh builder for high-throughput procedural stamping
 * (50,000+ triangles in a few milliseconds without per-mesh allocations or redundant derivative passes).
 */
export class MeshBuilder {
  #pos;
  #nrm;
  #uv;
  #attr;
  #idx;
  #vCap;
  #iCap;
  #vc = 0;
  #ic = 0;
  #hasNormals = false;
  #hasUVs = false;
  #hasAttrs = false;
  #missingNormalRanges = [];
  #missingUvRanges = [];

  constructor(initialVerts = 256, initialIndices = 512) {
    this.#vCap = Math.max(16, initialVerts | 0);
    this.#iCap = Math.max(24, initialIndices | 0);
    this.#pos = new Float32Array(this.#vCap * 3);
    this.#nrm = new Float32Array(this.#vCap * 3);
    this.#uv = new Float32Array(this.#vCap * 2);
    this.#attr = new Float32Array(this.#vCap * 4);
    this.#idx = new Uint32Array(this.#iCap);
  }

  get vertexCount() { return this.#vc; }
  get indexCount() { return this.#ic; }
  get triangleCount() { return (this.#ic / 3) | 0; }

  #growV(need) {
    if (need <= this.#vCap) return;
    let c = this.#vCap;
    while (c < need) c <<= 1;
    const grow = (src, stride) => {
      const dst = new Float32Array(c * stride);
      dst.set(src.subarray(0, this.#vc * stride));
      return dst;
    };
    this.#pos = grow(this.#pos, 3);
    this.#nrm = grow(this.#nrm, 3);
    this.#uv = grow(this.#uv, 2);
    this.#attr = grow(this.#attr, 4);
    this.#vCap = c;
  }

  #growI(need) {
    if (need <= this.#iCap) return;
    let c = this.#iCap;
    while (c < need) c <<= 1;
    const dst = new Uint32Array(c);
    dst.set(this.#idx.subarray(0, this.#ic));
    this.#idx = dst;
    this.#iCap = c;
  }

  reserve(vertCount, indexCount = vertCount * 3) {
    this.#growV(this.#vc + (vertCount | 0));
    this.#growI(this.#ic + (indexCount | 0));
    return this;
  }

  addVertex(x, y, z, nx, ny, nz, u, v, curv, ao, wind, thick) {
    const id = this.#vc;
    const next = id + 1;
    if (next > this.#vCap) this.#growV(next);
    const o = id * 3;
    this.#pos[o] = x; this.#pos[o + 1] = y; this.#pos[o + 2] = z;
    if (nx !== undefined) {
      this.#hasNormals = true;
      this.#nrm[o] = nx; this.#nrm[o + 1] = ny; this.#nrm[o + 2] = nz;
    } else {
      this.#nrm[o] = 0; this.#nrm[o + 1] = 1; this.#nrm[o + 2] = 0;
    }
    const uo = id * 2;
    if (u !== undefined) {
      this.#hasUVs = true;
      this.#uv[uo] = u; this.#uv[uo + 1] = v;
    } else {
      this.#uv[uo] = 0; this.#uv[uo + 1] = 0;
    }
    const aoOff = id * 4;
    if (curv !== undefined) {
      this.#hasAttrs = true;
      this.#attr[aoOff] = curv;
      this.#attr[aoOff + 1] = ao ?? 1;
      this.#attr[aoOff + 2] = wind ?? 0;
      this.#attr[aoOff + 3] = thick ?? 1;
    } else {
      this.#attr[aoOff] = 0; this.#attr[aoOff + 1] = 1; this.#attr[aoOff + 2] = 0; this.#attr[aoOff + 3] = 1;
    }
    this.#vc = next;
    return id;
  }

  addTriangle(a, b, c) {
    const ic = this.#ic;
    if (ic + 3 > this.#iCap) this.#growI(ic + 3);
    const idx = this.#idx;
    idx[ic] = a; idx[ic + 1] = b; idx[ic + 2] = c;
    this.#ic = ic + 3;
    return this;
  }

  addQuad(a, b, c, d) {
    const ic = this.#ic;
    if (ic + 6 > this.#iCap) this.#growI(ic + 6);
    const idx = this.#idx;
    idx[ic] = a; idx[ic + 1] = b; idx[ic + 2] = c;
    idx[ic + 3] = a; idx[ic + 4] = c; idx[ic + 5] = d;
    this.#ic = ic + 6;
    return this;
  }

  addMesh(mesh, matrix = null) {
    if (!mesh || !mesh.positions) return this;
    const mPos = mesh.positions;
    const mVc = (mPos.length / 3) | 0;
    if (mVc === 0) return this;
    const mIdx = mesh.indices;
    const mIc = mIdx ? mIdx.length : mVc;
    const base = this.#vc;
    this.#growV(base + mVc);
    this.#growI(this.#ic + mIc);

    const pos = this.#pos, nrm = this.#nrm;
    const mNrm = mesh.normals;
    const iStart = this.#ic;
    let flip = false;

    if (matrix) {
      const m0 = matrix[0], m1 = matrix[1], m2 = matrix[2];
      const m4 = matrix[4], m5 = matrix[5], m6 = matrix[6];
      const m8 = matrix[8], m9 = matrix[9], m10 = matrix[10];
      const tx = matrix[12], ty = matrix[13], tz = matrix[14];
      const det = m0 * (m5 * m10 - m6 * m9) + m1 * (m6 * m8 - m4 * m10) + m2 * (m4 * m9 - m5 * m8);
      const side = det < 0 ? -1 : 1;
      flip = side < 0;
      const c0 = (m5 * m10 - m6 * m9) * side, c1 = (m6 * m8 - m4 * m10) * side, c2 = (m4 * m9 - m5 * m8) * side;
      const c3 = (m9 * m2 - m10 * m1) * side, c4 = (m10 * m0 - m8 * m2) * side, c5 = (m8 * m1 - m9 * m0) * side;
      const c6 = (m1 * m6 - m2 * m5) * side, c7 = (m2 * m4 - m0 * m6) * side, c8 = (m0 * m5 - m1 * m4) * side;

      for (let v = 0; v < mVc; v++) {
        const s = v * 3, d = (base + v) * 3;
        const x = mPos[s], y = mPos[s + 1], z = mPos[s + 2];
        pos[d] = m0 * x + m4 * y + m8 * z + tx;
        pos[d + 1] = m1 * x + m5 * y + m9 * z + ty;
        pos[d + 2] = m2 * x + m6 * y + m10 * z + tz;
        if (mNrm) {
          const nx = mNrm[s], ny = mNrm[s + 1], nz = mNrm[s + 2];
          const rx = c0 * nx + c3 * ny + c6 * nz;
          const ry = c1 * nx + c4 * ny + c7 * nz;
          const rz = c2 * nx + c5 * ny + c8 * nz;
          const rl = Math.hypot(rx, ry, rz);
          if (rl > 0) { const inv = 1 / rl; nrm[d] = rx * inv; nrm[d + 1] = ry * inv; nrm[d + 2] = rz * inv; }
          else { nrm[d] = 0; nrm[d + 1] = 1; nrm[d + 2] = 0; }
        }
      }
      if (mNrm) this.#hasNormals = true;
    } else {
      pos.set(mPos, base * 3);
      if (mNrm) { nrm.set(mNrm, base * 3); this.#hasNormals = true; }
    }

    if (mesh.uvs) {
      this.#uv.set(mesh.uvs, base * 2);
      this.#hasUVs = true;
    } else {
      this.#uv.fill(0, base * 2, (base + mVc) * 2);
      this.#missingUvRanges.push({ vStart: base, vCount: mVc });
    }
    if (mesh.attributes) {
      this.#attr.set(mesh.attributes, base * 4);
      this.#hasAttrs = true;
    } else {
      const attr = this.#attr;
      for (let v = 0; v < mVc; v++) {
        const a = (base + v) * 4;
        attr[a] = 0; attr[a + 1] = 1; attr[a + 2] = 0; attr[a + 3] = 1;
      }
    }

    const idx = this.#idx;
    let ic = this.#ic;
    if (mIdx) {
      if (flip) {
        for (let i = 0; i < mIc; i += 3) {
          idx[ic] = mIdx[i] + base;
          idx[ic + 1] = mIdx[i + 2] + base;
          idx[ic + 2] = mIdx[i + 1] + base;
          ic += 3;
        }
      } else {
        for (let i = 0; i < mIc; i++) idx[ic++] = mIdx[i] + base;
      }
    } else if (flip) {
      for (let i = 0; i < mVc; i += 3) {
        idx[ic] = base + i; idx[ic + 1] = base + i + 2; idx[ic + 2] = base + i + 1; ic += 3;
      }
    } else {
      for (let i = 0; i < mVc; i++) idx[ic++] = base + i;
    }
    this.#vc = base + mVc;
    this.#ic = ic;
    if (!mNrm) {
      nrm.fill(0, base * 3, (base + mVc) * 3);
      this.#missingNormalRanges.push({ vStart: base, vCount: mVc, iStart, iCount: ic - iStart });
    }
    return this;
  }

  clear() {
    if (this.#vc > 0) {
      this.#nrm.fill(0, 0, this.#vc * 3);
      this.#uv.fill(0, 0, this.#vc * 2);
      this.#attr.fill(0, 0, this.#vc * 4);
    }
    this.#vc = 0;
    this.#ic = 0;
    this.#hasNormals = false;
    this.#hasUVs = false;
    this.#hasAttrs = false;
    this.#missingNormalRanges.length = 0;
    this.#missingUvRanges.length = 0;
    return this;
  }

  build(opts) {
    validateOpts('MeshBuilder', opts, BUILDER_OPTS, { uvMode: ['unit', 'metric'] });
    const { computeDerivatives = false, computeNormals: wantNormals = false, uvMode = 'unit' } = opts ?? {};
    const vc = this.#vc, ic = this.#ic;
    const positions = this.#pos.slice(0, vc * 3);
    const indices = this.#idx.slice(0, ic);
    let normals;
    if ((wantNormals || !this.#hasNormals) && ic > 0) {
      normals = computeNormals(positions, indices);
    } else {
      normals = this.#nrm.slice(0, vc * 3);
      for (const rng of this.#missingNormalRanges) {
        if (rng.iCount > 0) {
          const subPos = positions.subarray(rng.vStart * 3, (rng.vStart + rng.vCount) * 3);
          const localIdx = new Uint32Array(rng.iCount);
          for (let i = 0; i < rng.iCount; i++) localIdx[i] = indices[rng.iStart + i] - rng.vStart;
          normals.set(computeNormals(subPos, localIdx), rng.vStart * 3);
        } else {
          for (let v = 0; v < rng.vCount; v++) {
            const o = (rng.vStart + v) * 3;
            normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
          }
        }
      }
    }
    const bounds = computeBounds(positions);
    let uvs;
    if ((uvMode === 'metric' || !this.#hasUVs) && vc > 0) {
      uvs = computeTriplanarUVs(positions, normals, bounds, uvMode === 'metric');
    } else {
      uvs = this.#uv.slice(0, vc * 2);
      for (const rng of this.#missingUvRanges) {
        const subPos = positions.subarray(rng.vStart * 3, (rng.vStart + rng.vCount) * 3);
        const subNrm = normals.subarray(rng.vStart * 3, (rng.vStart + rng.vCount) * 3);
        uvs.set(computeTriplanarUVs(subPos, subNrm, bounds, false), rng.vStart * 2);
      }
    }
    const rawAttr = this.#attr.slice(0, vc * 4);
    const attributes = computeDerivatives && ic > 0
      ? computeSurfaceDerivatives(positions, normals, indices, this.#hasAttrs ? rawAttr : null)
      : rawAttr;
    return { positions, normals, uvs, attributes, indices, bounds, vertexCount: vc, indexCount: ic };
  }
}
