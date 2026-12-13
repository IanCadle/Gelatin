// @gelatin/engine/geom/sdf-mesh — Fast watertight Surface Nets isosurface extractor
// with exact central-difference SDF gradient normals, analytical Laplacian mean curvature,
// and 6-ray hemisphere SDF Ambient Occlusion.

import { computeBounds } from '../core/index.mjs';
import { computeTriplanarUVs } from './derivatives.mjs';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

// 12 edges of a unit cube indexed by corners 0..7 (bit0=x, bit1=y, bit2=z)
const CUBE_EDGES = [
  [0, 1], [2, 3], [4, 5], [6, 7], // X edges
  [0, 2], [1, 3], [4, 6], [5, 7], // Y edges
  [0, 4], [1, 5], [2, 6], [3, 7], // Z edges
];

const CORNER_OFFSETS = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
];

// 6 hemisphere AO directions in local tangent-bitangent-normal (T, B, N) frame:
// 1 zenith + 5 tilted ~50 deg uniformly around the normal cone
const AO_DIRS_LOCAL = (() => {
  const dirs = [[0, 0, 1]];
  const tilt = (50 * Math.PI) / 180;
  const st = Math.sin(tilt);
  const ct = Math.cos(tilt);
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2;
    dirs.push([st * Math.cos(a), st * Math.sin(a), ct]);
  }
  return dirs;
})();

/**
 * Extract a watertight 3D MeshData from an implicit Signed Distance Function (negative inside,
 * positive outside) using Surface Nets.
 *
 * @param {(x: number, y: number, z: number) => number} sdfFn
 * @param {{
 *   bounds?: number[] | { min: number[], max: number[] },
 *   resolution?: number | [number, number, number],
 *   iso?: number,
 *   aoRadius?: number | null,
 *   aoSteps?: number,
 *   projectToSurface?: boolean,
 * }} [opts]
 */
export function sdfMesh(sdfFn, opts = {}) {
  const {
    bounds = [-1, -1, -1, 1, 1, 1],
    resolution = 32,
    iso = 0,
    aoRadius = null,
    aoSteps = 4,
    projectToSurface = true,
  } = opts;

  let minX, minY, minZ, maxX, maxY, maxZ;
  if (Array.isArray(bounds)) {
    [minX, minY, minZ, maxX, maxY, maxZ] = bounds;
  } else {
    [minX, minY, minZ] = bounds.min;
    [maxX, maxY, maxZ] = bounds.max;
  }

  const nx = Math.max(4, Math.round(Array.isArray(resolution) ? resolution[0] : resolution));
  const ny = Math.max(4, Math.round(Array.isArray(resolution) ? resolution[1] : resolution));
  const nz = Math.max(4, Math.round(Array.isArray(resolution) ? resolution[2] : resolution));

  const gx = nx + 1;
  const gy = ny + 1;
  const gz = nz + 1;
  const dx = (maxX - minX) / nx;
  const dy = (maxY - minY) / ny;
  const dz = (maxZ - minZ) / nz;
  const minCell = Math.min(dx, dy, dz);
  const cellDiag = Math.hypot(dx, dy, dz);

  // 1. Sample SDF on grid corners
  const grid = new Float32Array(gx * gy * gz);
  const gStrideY = gx;
  const gStrideZ = gx * gy;

  for (let iz = 0; iz < gz; iz++) {
    const z = minZ + iz * dz;
    const zOff = iz * gStrideZ;
    for (let iy = 0; iy < gy; iy++) {
      const y = minY + iy * dy;
      const yzOff = zOff + iy * gStrideY;
      for (let ix = 0; ix < gx; ix++) {
        const x = minX + ix * dx;
        grid[yzOff + ix] = sdfFn(x, y, z) - iso;
      }
    }
  }

  // 2. Create one Surface Nets vertex per sign-changing cell
  const cStrideY = nx;
  const cStrideZ = nx * ny;
  const cellVert = new Int32Array(nx * ny * nz);
  cellVert.fill(-1);

  const posList = [];
  const corners = new Float64Array(8);

  for (let cz = 0; cz < nz; cz++) {
    const z0 = minZ + cz * dz;
    for (let cy = 0; cy < ny; cy++) {
      const y0 = minY + cy * dy;
      for (let cx = 0; cx < nx; cx++) {
        const gBase = cz * gStrideZ + cy * gStrideY + cx;
        corners[0] = grid[gBase];
        corners[1] = grid[gBase + 1];
        corners[2] = grid[gBase + gStrideY];
        corners[3] = grid[gBase + gStrideY + 1];
        corners[4] = grid[gBase + gStrideZ];
        corners[5] = grid[gBase + gStrideZ + 1];
        corners[6] = grid[gBase + gStrideZ + gStrideY];
        corners[7] = grid[gBase + gStrideZ + gStrideY + 1];

        let mask = 0;
        for (let b = 0; b < 8; b++) {
          if (corners[b] < 0) mask |= (1 << b);
        }
        if (mask === 0 || mask === 255) continue;

        const x0 = minX + cx * dx;
        let sumX = 0, sumY = 0, sumZ = 0;
        let crossings = 0;

        for (let e = 0; e < 12; e++) {
          const a = CUBE_EDGES[e][0];
          const b = CUBE_EDGES[e][1];
          const va = corners[a];
          const vb = corners[b];
          if ((va < 0) === (vb < 0)) continue;
          const denom = va - vb;
          const t = Math.abs(denom) > 1e-12 ? clamp(va / denom, 0, 1) : 0.5;
          const oa = CORNER_OFFSETS[a];
          const ob = CORNER_OFFSETS[b];
          sumX += oa[0] + (ob[0] - oa[0]) * t;
          sumY += oa[1] + (ob[1] - oa[1]) * t;
          sumZ += oa[2] + (ob[2] - oa[2]) * t;
          crossings++;
        }

        const invC = 1 / Math.max(crossings, 1);
        let vx = x0 + sumX * invC * dx;
        let vy = y0 + sumY * invC * dy;
        let vz = z0 + sumZ * invC * dz;

        // 1-step clamped Newton projection onto exact zero level set for crisp smooth surfaces
        if (projectToSurface) {
          const f = sdfFn(vx, vy, vz) - iso;
          const h = minCell * 0.25;
          const gxF = (sdfFn(vx + h, vy, vz) - sdfFn(vx - h, vy, vz)) / (2 * h);
          const gyF = (sdfFn(vx, vy + h, vz) - sdfFn(vx, vy - h, vz)) / (2 * h);
          const gzF = (sdfFn(vx, vy, vz + h) - sdfFn(vx, vy, vz - h)) / (2 * h);
          const g2 = gxF * gxF + gyF * gyF + gzF * gzF;
          if (g2 > 1e-8) {
            const step = clamp(f / g2, -0.35 * cellDiag, 0.35 * cellDiag);
            vx = clamp(vx - step * gxF, x0 + 0.02 * dx, x0 + 0.98 * dx);
            vy = clamp(vy - step * gyF, y0 + 0.02 * dy, y0 + 0.98 * dy);
            vz = clamp(vz - step * gzF, z0 + 0.02 * dz, z0 + 0.98 * dz);
          }
        }

        const vIdx = posList.length / 3;
        posList.push(vx, vy, vz);
        cellVert[cz * cStrideZ + cy * cStrideY + cx] = vIdx;
      }
    }
  }

  const vCount = (posList.length / 3) | 0;
  const positions = new Float32Array(posList);
  const idxList = [];

  // Helper to emit a quad split along the shorter diagonal for quality triangles
  const emitQuad = (a, b, c, d) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    const dAC = (positions[a * 3] - positions[c * 3]) ** 2 +
                (positions[a * 3 + 1] - positions[c * 3 + 1]) ** 2 +
                (positions[a * 3 + 2] - positions[c * 3 + 2]) ** 2;
    const dBD = (positions[b * 3] - positions[d * 3]) ** 2 +
                (positions[b * 3 + 1] - positions[d * 3 + 1]) ** 2 +
                (positions[b * 3 + 2] - positions[d * 3 + 2]) ** 2;
    if (dAC <= dBD) {
      idxList.push(a, b, c, a, c, d);
    } else {
      idxList.push(a, b, d, b, c, d);
    }
  };

  // 3. Generate quads for every sign-changing interior grid edge
  // 3a. X-aligned edges: (ix, iy, iz) -> (ix+1, iy, iz)
  for (let iz = 1; iz < nz; iz++) {
    for (let iy = 1; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const g0 = iz * gStrideZ + iy * gStrideY + ix;
        const v0 = grid[g0];
        const v1 = grid[g0 + 1];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = cellVert[(iz - 1) * cStrideZ + (iy - 1) * cStrideY + ix];
        const c10 = cellVert[(iz - 1) * cStrideZ + iy * cStrideY + ix];
        const c11 = cellVert[iz * cStrideZ + iy * cStrideY + ix];
        const c01 = cellVert[iz * cStrideZ + (iy - 1) * cStrideY + ix];

        // (+Y) x (+Z) = +X outward when v0 < 0 and v1 >= 0
        if (v0 < 0) emitQuad(c00, c10, c11, c01);
        else emitQuad(c00, c01, c11, c10);
      }
    }
  }

  // 3b. Y-aligned edges: (ix, iy, iz) -> (ix, iy+1, iz)
  for (let iz = 1; iz < nz; iz++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 1; ix < nx; ix++) {
        const g0 = iz * gStrideZ + iy * gStrideY + ix;
        const v0 = grid[g0];
        const v1 = grid[g0 + gStrideY];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = cellVert[(iz - 1) * cStrideZ + iy * cStrideY + (ix - 1)];
        const c01 = cellVert[iz * cStrideZ + iy * cStrideY + (ix - 1)];
        const c11 = cellVert[iz * cStrideZ + iy * cStrideY + ix];
        const c10 = cellVert[(iz - 1) * cStrideZ + iy * cStrideY + ix];

        // (+Z) x (+X) = +Y outward when v0 < 0 and v1 >= 0
        if (v0 < 0) emitQuad(c00, c01, c11, c10);
        else emitQuad(c00, c10, c11, c01);
      }
    }
  }

  // 3c. Z-aligned edges: (ix, iy, iz) -> (ix, iy, iz+1)
  for (let iz = 0; iz < nz; iz++) {
    for (let iy = 1; iy < ny; iy++) {
      for (let ix = 1; ix < nx; ix++) {
        const g0 = iz * gStrideZ + iy * gStrideY + ix;
        const v0 = grid[g0];
        const v1 = grid[g0 + gStrideZ];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = cellVert[iz * cStrideZ + (iy - 1) * cStrideY + (ix - 1)];
        const c10 = cellVert[iz * cStrideZ + (iy - 1) * cStrideY + ix];
        const c11 = cellVert[iz * cStrideZ + iy * cStrideY + ix];
        const c01 = cellVert[iz * cStrideZ + iy * cStrideY + (ix - 1)];

        // (+X) x (+Y) = +Z outward when v0 < 0 and v1 >= 0
        if (v0 < 0) emitQuad(c00, c10, c11, c01);
        else emitQuad(c00, c01, c11, c10);
      }
    }
  }

  const indices = new Uint32Array(idxList);
  const normals = new Float32Array(vCount * 3);
  const attributes = new Float32Array(vCount * 4);

  // 4. Analytical SDF gradient normals, Laplacian mean curvature (attr[0]),
  //    6-ray SDF Ambient Occlusion (attr[1]), and local thickness (attr[3])
  const h = minCell * 0.45;
  const inv2H = 1 / (2 * h);
  const invH2 = 1 / (h * h);
  const curvScale = minCell * 2.2;
  const effAoRadius = aoRadius ?? Math.max(minCell * 5.0, Math.min(maxX - minX, maxY - minY, maxZ - minZ) * 0.22);
  const steps = Math.max(2, Math.round(aoSteps));
  const thickProbe = minCell * 2.2;

  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const x = positions[o], y = positions[o + 1], z = positions[o + 2];

    const f0 = sdfFn(x, y, z) - iso;
    const fxp = sdfFn(x + h, y, z) - iso;
    const fxm = sdfFn(x - h, y, z) - iso;
    const fyp = sdfFn(x, y + h, z) - iso;
    const fym = sdfFn(x, y - h, z) - iso;
    const fzp = sdfFn(x, y, z + h) - iso;
    const fzm = sdfFn(x, y, z - h) - iso;

    let nxV = (fxp - fxm) * inv2H;
    let nyV = (fyp - fym) * inv2H;
    let nzV = (fzp - fzm) * inv2H;
    const gLen = Math.hypot(nxV, nyV, nzV);
    if (gLen > 1e-10) {
      nxV /= gLen; nyV /= gLen; nzV /= gLen;
    } else {
      nxV = 0; nyV = 1; nzV = 0;
    }
    normals[o] = nxV;
    normals[o + 1] = nyV;
    normals[o + 2] = nzV;

    // Analytical Laplacian mean curvature (2*H = Δf / |∇f|)
    const laplacian = ((fxp + fxm + fyp + fym + fzp + fzm - 6 * f0) * invH2) / Math.max(gLen, 0.25);
    const posCurv = Math.max(0, laplacian * curvScale);
    const curvature = clamp(posCurv / (0.65 + posCurv), 0, 1);

    // Orthonormal tangent basis (T, B, N) for 6-ray hemisphere AO
    const refX = Math.abs(nyV) < 0.9 ? 0 : 1;
    const refY = Math.abs(nyV) < 0.9 ? 1 : 0;
    const refZ = 0;
    let tx = nyV * refZ - nzV * refY;
    let ty = nzV * refX - nxV * refZ;
    let tz = nxV * refY - nyV * refX;
    const tLen = Math.hypot(tx, ty, tz) || 1;
    tx /= tLen; ty /= tLen; tz /= tLen;
    const bx = nyV * tz - nzV * ty;
    const by = nzV * tx - nxV * tz;
    const bz = nxV * ty - nyV * tx;

    // 6-ray SDF Ambient Occlusion (comparing against exact unoccluded plane distance dist * cosTilt)
    let occAccum = 0;
    for (let r = 0; r < 6; r++) {
      const ld = AO_DIRS_LOCAL[r];
      const cosTilt = ld[2];
      const rx = ld[0] * tx + ld[1] * bx + ld[2] * nxV;
      const ry = ld[0] * ty + ld[1] * by + ld[2] * nyV;
      const rz = ld[0] * tz + ld[1] * bz + ld[2] * nzV;

      let rayOcc = 0;
      let weight = 0.62;
      for (let s = 1; s <= steps; s++) {
        const dist = effAoRadius * ((s * s) / (steps * steps));
        const expected = Math.max(dist * cosTilt, 1e-6);
        const dSample = sdfFn(x + rx * dist, y + ry * dist, z + rz * dist) - iso;
        rayOcc += weight * Math.max(0, (expected - dSample) / expected);
        weight *= 0.62;
      }
      occAccum += rayOcc;
    }
    const cavityAO = clamp(1.0 - (occAccum / 6) * 0.95, 0.06, 1.0);

    // Back-side thickness probe for subsurface scattering
    const backD = sdfFn(x - nxV * thickProbe, y - nyV * thickProbe, z - nzV * thickProbe) - iso;
    const thickness = clamp(-backD / thickProbe, 0.08, 1.0);

    const aoOff = v * 4;
    attributes[aoOff] = curvature;
    attributes[aoOff + 1] = cavityAO;
    attributes[aoOff + 2] = 0.0;
    attributes[aoOff + 3] = thickness;
  }

  const meshBounds = computeBounds(positions);
  const uvs = computeTriplanarUVs(positions, normals, meshBounds);

  return {
    positions,
    normals,
    uvs,
    attributes,
    indices,
    bounds: meshBounds,
    vertexCount: vCount,
    indexCount: indices.length,
  };
}
