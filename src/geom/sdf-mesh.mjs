// @gelatin/engine/geom/sdf-mesh — Fast watertight Surface Nets isosurface extractor
// with exact central-difference SDF gradient normals, analytical Laplacian mean curvature,
// and 6-ray hemisphere SDF Ambient Occlusion.

import { clamp, computeBounds, warnOnce } from '../core/index.mjs';
import { computeNormals, computeTriplanarUVs } from './derivatives.mjs';
import { checkAmount, validateOpts } from './util.mjs';

// 12 edges of a unit cube indexed by corners 0..7 (bit0=x, bit1=y, bit2=z)
const CUBE_EDGES = [
  [0, 1], [2, 3], [4, 5], [6, 7], // 0..3: X edges
  [0, 2], [1, 3], [4, 6], [5, 7], // 4..7: Y edges
  [0, 4], [1, 5], [2, 6], [3, 7], // 8..11: Z edges
];

// 6 faces of the unit cube, each as 4 local edge indices in cyclic order around the face
// Used for Manifold Surface Nets connected-component splitting (eliminates non-manifold pinches on thin shells!)
const CUBE_FACE_EDGES = [
  [0, 5, 1, 4],   // z=0 face: corners 0,1,3,2
  [2, 7, 3, 6],   // z=1 face: corners 4,5,7,6
  [0, 9, 2, 8],   // y=0 face: corners 0,1,5,4
  [1, 11, 3, 10], // y=1 face: corners 2,3,7,6
  [4, 10, 6, 8],  // x=0 face: corners 0,2,6,4
  [5, 11, 7, 9],  // x=1 face: corners 1,3,7,5
];

// For each face, the corner shared by consecutive face-edges (e0 & e1, e1 & e2, e2 & e3, e3 & e0):
// faceCorners[f] = [c(e3,e0), c(e0,e1), c(e1,e2), c(e2,e3)]
const CUBE_FACE_CORNERS = [
  [0, 1, 3, 2], // z=0
  [4, 5, 7, 6], // z=1
  [0, 1, 5, 4], // y=0
  [2, 3, 7, 6], // y=1
  [0, 2, 6, 4], // x=0
  [1, 3, 7, 5], // x=1
];

const CORNER_OFFSETS = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
];

export const SDF_MESH_OPTS = new Set([
  'bounds', 'resolution', 'iso', 'aoRadius', 'aoSteps', 'projectToSurface',
]);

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
 * Thickness of a wall thinner than `cell` at a point on (or just outside) the surface with
 * outward unit normal (nx, ny, nz), or Infinity. One step of `cell` inward must come out on a
 * face that looks the other way: a step across a sharp corner does not count.
 */
export function thinWallAt(sample, cell, x, y, z, nx, ny, nz) {
  const px = x - nx * cell, py = y - ny * cell, pz = z - nz * cell;
  const beyond = sample(px, py, pz);
  if (!(beyond > 0)) return Infinity;
  const h = cell * 0.05;
  const gx = sample(px + h, py, pz) - sample(px - h, py, pz);
  const gy = sample(px, py + h, pz) - sample(px, py - h, pz);
  const gz = sample(px, py, pz + h) - sample(px, py, pz - h);
  const len = Math.hypot(gx, gy, gz);
  if (!(len > 0) || gx * nx + gy * ny + gz * nz > -0.9 * len) return Infinity;
  return Math.max(0, cell - (beyond * 2 * h) / len);
}

/** Warn when any `thinWallAt` result is finite: such walls are lost or damaged on this grid. */
export function warnThinWalls(name, walls, cell, resolution) {
  const thin = walls.filter(Number.isFinite).sort((a, b) => a - b);
  if (thin.length === 0) return;
  const thickness = thin[thin.length >> 1];
  const enough = Math.ceil((resolution * cell * 1.5) / Math.max(thickness, cell / 16));
  warnOnce(
    `${name}: a wall about ${thickness.toPrecision(2)} thick is thinner than one grid cell (${cell.toPrecision(2)}), so it can have holes, missing parts or wrong shading. ` +
    `Make the wall thicker, use smaller bounds, or raise resolution from ${resolution} to ${enough} or more.`
  );
}

/**
 * Make the distance gradients at the vertices usable as normals, in place. Beside a sharp edge or in
 * a thin wall the gradient can belong to another face: there the average of the triangles takes its
 * place, leaned until every triangle around the vertex sees it from the front.
 */
export function settleNormals(positions, indices, normals) {
  const average = computeNormals(positions, indices);
  const dot = (o, x, y, z) => normals[o] * x + normals[o + 1] * y + normals[o + 2] * z;
  for (let o = 0; o < normals.length; o += 3) {
    if (!(dot(o, average[o], average[o + 1], average[o + 2]) >= 0.6)) for (let k = 0; k < 3; k++) normals[o + k] = average[o + k];
  }
  // A folded triangle has no answer, so the number of rounds is limited
  for (let round = 0, moved = true; moved && round < 12; round++) {
    moved = false;
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
      const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
      const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
      let x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      const l = Math.hypot(x, y, z);
      if (!(l > 0)) continue;
      x /= l; y /= l; z /= l;
      for (const o of [a, b, c]) {
        const d = dot(o, x, y, z);
        if (d > 0.01) continue;
        const nx = normals[o] + x * (0.05 - d), ny = normals[o + 1] + y * (0.05 - d), nz = normals[o + 2] + z * (0.05 - d), n = Math.hypot(nx, ny, nz);
        normals[o] = nx / n; normals[o + 1] = ny / n; normals[o + 2] = nz / n;
        moved = true;
      }
    }
  }
}

/**
 * Extract a watertight 3D MeshData from an implicit Signed Distance Function (negative inside,
 * positive outside) using Surface Nets. Infinity is a valid distance; NaN throws.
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
  if (typeof sdfFn !== 'function') {
    throw new TypeError(`sdfMesh: first argument must be an SDF function (x, y, z) => number, got ${typeof sdfFn}`);
  }
  validateOpts('sdfMesh', opts, SDF_MESH_OPTS);
  const {
    bounds = [-1, -1, -1, 1, 1, 1],
    resolution = 32,
    iso = 0,
    aoRadius = null,
    aoSteps = 4,
    projectToSurface = true,
  } = opts || {};

  if (typeof iso !== 'number' || !Number.isFinite(iso)) {
    throw new RangeError(`sdfMesh: iso must be a finite number, got ${iso}`);
  }

  let minX, minY, minZ, maxX, maxY, maxZ;
  if (Array.isArray(bounds)) {
    if (bounds.length === 2 && Array.isArray(bounds[0]) && Array.isArray(bounds[1])) {
      [minX, minY, minZ] = bounds[0];
      [maxX, maxY, maxZ] = bounds[1];
    } else if (bounds.length === 6) {
      [minX, minY, minZ, maxX, maxY, maxZ] = bounds;
    } else {
      throw new TypeError('sdfMesh: bounds array must be [minX,minY,minZ,maxX,maxY,maxZ] or [[min],[max]]');
    }
  } else if (bounds && bounds.min && bounds.max) {
    [minX, minY, minZ] = bounds.min;
    [maxX, maxY, maxZ] = bounds.max;
  } else {
    throw new TypeError('sdfMesh: invalid bounds specification');
  }
  if (
    ![minX, minY, minZ, maxX, maxY, maxZ].every((v) => typeof v === 'number' && Number.isFinite(v)) ||
    maxX <= minX || maxY <= minY || maxZ <= minZ
  ) {
    throw new RangeError(`sdfMesh: bounds must have finite min < max on all axes, got [${minX},${minY},${minZ}]..[${maxX},${maxY},${maxZ}]`);
  }

  const rawRx = Array.isArray(resolution) ? resolution[0] : resolution;
  const rawRy = Array.isArray(resolution) ? resolution[1] : resolution;
  const rawRz = Array.isArray(resolution) ? resolution[2] : resolution;
  if (![rawRx, rawRy, rawRz].every((v) => typeof v === 'number' && Number.isFinite(v) && v >= 2)) {
    throw new RangeError(`sdfMesh: resolution must be >= 2 on all axes, got ${JSON.stringify(resolution)}`);
  }
  const userNx = Math.max(4, Math.round(rawRx));
  const userNy = Math.max(4, Math.round(rawRy));
  const userNz = Math.max(4, Math.round(rawRz));
  checkAmount('sdfMesh', { resolution: JSON.stringify(resolution) }, userNx * userNy * userNz, 512 ** 3, 'cells');

  const dx = (maxX - minX) / userNx;
  const dy = (maxY - minY) / userNy;
  const dz = (maxZ - minZ) / userNz;
  const minCell = Math.min(dx, dy, dz);
  const cellDiag = Math.hypot(dx, dy, dz);

  // Signed distance to the iso surface. Infinity becomes one cell diagonal so it can be interpolated.
  const sample = (x, y, z) => {
    const d = sdfFn(x, y, z);
    if (typeof d !== 'number' || d !== d) {
      throw new RangeError(`sdfMesh: sdfFn(${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}) must return a number, got ${d}`);
    }
    if (d === Infinity) return cellDiag;
    if (d === -Infinity) return -cellDiag;
    return clamp(d - iso, -1e30, 1e30);
  };

  // 1. Sample SDF on user grid corners, checking for boundary clipping
  const ugx = userNx + 1;
  const ugy = userNy + 1;
  const ugz = userNz + 1;
  const userGrid = new Float32Array(ugx * ugy * ugz);
  const uStrideY = ugx;
  const uStrideZ = ugx * ugy;
  let clippedAtBounds = false;

  for (let iz = 0; iz < ugz; iz++) {
    const z = minZ + iz * dz;
    const zOff = iz * uStrideZ;
    const onZ = iz === 0 || iz === userNz;
    for (let iy = 0; iy < ugy; iy++) {
      const y = minY + iy * dy;
      const yzOff = zOff + iy * uStrideY;
      const onYZ = onZ || iy === 0 || iy === userNy;
      for (let ix = 0; ix < ugx; ix++) {
        const x = minX + ix * dx;
        const val = sample(x, y, z);
        userGrid[yzOff + ix] = val;
        if (val < 0 && (onYZ || ix === 0 || ix === userNx)) {
          clippedAtBounds = true;
        }
      }
    }
  }

  // If the solid touches or exits the bounding box, pad by 1 exterior shell of positive samples
  // so Surface Nets caps the boundary cuts cleanly and remains strictly watertight.
  let nx = userNx, ny = userNy, nz = userNz;
  let gx = ugx, gy = ugy, gz = ugz;
  let grid = userGrid;
  let gMinX = minX, gMinY = minY, gMinZ = minZ;
  let padded = false;

  if (clippedAtBounds) {
    padded = true;
    warnOnce('sdfMesh: SDF extends past bounds and was capped at the bounding box; expand bounds to avoid clipping.');
    nx = userNx + 2;
    ny = userNy + 2;
    nz = userNz + 2;
    gx = nx + 1;
    gy = ny + 1;
    gz = nz + 1;
    gMinX = minX - dx;
    gMinY = minY - dy;
    gMinZ = minZ - dz;
    const gStrideYPad = gx;
    const gStrideZPad = gx * gy;
    const padVal = Math.max(minCell * 0.5, 1e-4);
    grid = new Float32Array(gx * gy * gz);
    grid.fill(padVal);
    for (let iz = 0; iz < ugz; iz++) {
      for (let iy = 0; iy < ugy; iy++) {
        const srcOff = iz * uStrideZ + iy * uStrideY;
        const dstOff = (iz + 1) * gStrideZPad + (iy + 1) * gStrideYPad + 1;
        for (let ix = 0; ix < ugx; ix++) {
          grid[dstOff + ix] = userGrid[srcOff + ix];
        }
      }
    }
  }

  const gStrideY = gx;
  const gStrideZ = gx * gy;

  // 2. Create Manifold Surface Nets vertices per connected sign-change component inside each cell
  const cStrideY = nx;
  const cStrideZ = nx * ny;
  // cellVert[c] >= 0: single vertex id for all active edges of cell c
  // cellVert[c] === -1: inactive cell
  // cellVert[c] <= -2: multi-component cell; index into multiCellVerts is -(cellVert[c] + 2)
  const cellVert = new Int32Array(nx * ny * nz);
  cellVert.fill(-1);
  const multiCellVerts = []; // Array<Int32Array(12)>
  const vertIsCap = []; // Uint8Array flag per vertex: 1 if in padded boundary cap layer

  const posList = [];
  const corners = new Float64Array(8);
  const activeEdges = new Uint8Array(12);
  const edgeComp = new Int8Array(12);
  const parent = new Int8Array(12);

  const findRoot = (a) => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    while (parent[a] !== r) { const p = parent[a]; parent[a] = r; a = p; }
    return r;
  };
  const unite = (a, b) => {
    const ra = findRoot(a), rb = findRoot(b);
    if (ra !== rb) parent[rb] = ra;
  };

  for (let cz = 0; cz < nz; cz++) {
    const z0 = gMinZ + cz * dz;
    const isPadZ = padded && (cz === 0 || cz === nz - 1);
    for (let cy = 0; cy < ny; cy++) {
      const y0 = gMinY + cy * dy;
      const isPadYZ = isPadZ || (padded && (cy === 0 || cy === ny - 1));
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

        const isBorderCell = isPadYZ || (padded && (cx === 0 || cx === nx - 1));
        const x0 = gMinX + cx * dx;

        // Mark active sign-changing edges and union those connected across cube faces
        for (let e = 0; e < 12; e++) {
          const a = CUBE_EDGES[e][0], b = CUBE_EDGES[e][1];
          activeEdges[e] = ((corners[a] < 0) !== (corners[b] < 0)) ? 1 : 0;
          parent[e] = e;
        }
        for (let f = 0; f < 6; f++) {
          const fe = CUBE_FACE_EDGES[f];
          const act = [];
          for (let k = 0; k < 4; k++) if (activeEdges[fe[k]]) act.push(k);
          if (act.length === 2) {
            unite(fe[act[0]], fe[act[1]]);
          } else if (act.length === 4) {
            // Ambiguous checkerboard face: consistently separate the two inside (< 0) corners
            // by pairing the two edges incident to each inside corner!
            const fc = CUBE_FACE_CORNERS[f];
            // Corner fc[0] is shared by fe[3] and fe[0]; corner fc[1] by fe[0] and fe[1];
            // corner fc[2] by fe[1] and fe[2]; corner fc[3] by fe[2] and fe[3].
            if (corners[fc[0]] < 0) {
              unite(fe[3], fe[0]);
              unite(fe[1], fe[2]);
            } else {
              unite(fe[0], fe[1]);
              unite(fe[2], fe[3]);
            }
          }
        }

        // Count distinct connected components among active edges
        const compRoots = [];
        for (let e = 0; e < 12; e++) {
          if (!activeEdges[e]) { edgeComp[e] = -1; continue; }
          const r = findRoot(e);
          let cId = compRoots.indexOf(r);
          if (cId < 0) { cId = compRoots.length; compRoots.push(r); }
          edgeComp[e] = cId;
        }

        const createComponentVertex = (compId) => {
          let sumX = 0, sumY = 0, sumZ = 0, crossings = 0;
          for (let e = 0; e < 12; e++) {
            if (edgeComp[e] !== compId) continue;
            const a = CUBE_EDGES[e][0];
            const b = CUBE_EDGES[e][1];
            const va = corners[a];
            const vb = corners[b];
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

          if (isBorderCell) {
            vx = clamp(vx, minX, maxX);
            vy = clamp(vy, minY, maxY);
            vz = clamp(vz, minZ, maxZ);
          } else if (projectToSurface && compRoots.length === 1) {
            const f = sample(vx, vy, vz);
            const h = minCell * 0.2;
            const gxF = (sample(vx + h, vy, vz) - sample(vx - h, vy, vz)) / (2 * h);
            const gyF = (sample(vx, vy + h, vz) - sample(vx, vy - h, vz)) / (2 * h);
            const gzF = (sample(vx, vy, vz + h) - sample(vx, vy, vz - h)) / (2 * h);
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
          vertIsCap.push(isBorderCell ? 1 : 0);
          return vIdx;
        };

        const cellIdx = cz * cStrideZ + cy * cStrideY + cx;
        if (compRoots.length === 1) {
          cellVert[cellIdx] = createComponentVertex(0);
        } else {
          const compVertIds = compRoots.map((_, ci) => createComponentVertex(ci));
          const map12 = new Int32Array(12);
          map12.fill(-1);
          for (let e = 0; e < 12; e++) {
            if (edgeComp[e] >= 0) map12[e] = compVertIds[edgeComp[e]];
          }
          const mIdx = multiCellVerts.length;
          multiCellVerts.push(map12);
          cellVert[cellIdx] = -(mIdx + 2);
        }
      }
    }
  }

  const getCellEdgeVert = (cx, cy, cz, localEdge) => {
    const code = cellVert[cz * cStrideZ + cy * cStrideY + cx];
    if (code >= 0) return code;
    if (code === -1) return -1;
    return multiCellVerts[-(code + 2)][localEdge];
  };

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

  // 3. Generate quads for every sign-changing interior grid edge using per-edge manifold vertices
  // 3a. X-aligned edges: (ix, iy, iz) -> (ix+1, iy, iz)
  // Local X edges in a cell: 0=(y=0,z=0), 1=(y=1,z=0), 2=(y=0,z=1), 3=(y=1,z=1)
  for (let iz = 1; iz < nz; iz++) {
    for (let iy = 1; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const g0 = iz * gStrideZ + iy * gStrideY + ix;
        const v0 = grid[g0];
        const v1 = grid[g0 + 1];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = getCellEdgeVert(ix, iy - 1, iz - 1, 3); // top-back edge of (iy-1, iz-1)
        const c10 = getCellEdgeVert(ix, iy,     iz - 1, 2); // bot-back edge of (iy, iz-1)
        const c11 = getCellEdgeVert(ix, iy,     iz,     0); // bot-front edge of (iy, iz)
        const c01 = getCellEdgeVert(ix, iy - 1, iz,     1); // top-front edge of (iy-1, iz)

        // (+Y) x (+Z) = +X outward when v0 < 0 and v1 >= 0
        if (v0 < 0) emitQuad(c00, c10, c11, c01);
        else emitQuad(c00, c01, c11, c10);
      }
    }
  }

  // 3b. Y-aligned edges: (ix, iy, iz) -> (ix, iy+1, iz)
  // Local Y edges in a cell: 4=(x=0,z=0), 5=(x=1,z=0), 6=(x=0,z=1), 7=(x=1,z=1)
  for (let iz = 1; iz < nz; iz++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 1; ix < nx; ix++) {
        const g0 = iz * gStrideZ + iy * gStrideY + ix;
        const v0 = grid[g0];
        const v1 = grid[g0 + gStrideY];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = getCellEdgeVert(ix - 1, iy, iz - 1, 7);
        const c01 = getCellEdgeVert(ix - 1, iy, iz,     5);
        const c11 = getCellEdgeVert(ix,     iy, iz,     4);
        const c10 = getCellEdgeVert(ix,     iy, iz - 1, 6);

        // (+Z) x (+X) = +Y outward when v0 < 0 and v1 >= 0
        if (v0 < 0) emitQuad(c00, c01, c11, c10);
        else emitQuad(c00, c10, c11, c01);
      }
    }
  }

  // 3c. Z-aligned edges: (ix, iy, iz) -> (ix, iy, iz+1)
  // Local Z edges in a cell: 8=(x=0,y=0), 9=(x=1,y=0), 10=(x=0,y=1), 11=(x=1,y=1)
  for (let iz = 0; iz < nz; iz++) {
    for (let iy = 1; iy < ny; iy++) {
      for (let ix = 1; ix < nx; ix++) {
        const g0 = iz * gStrideZ + iy * gStrideY + ix;
        const v0 = grid[g0];
        const v1 = grid[g0 + gStrideZ];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = getCellEdgeVert(ix - 1, iy - 1, iz, 11);
        const c10 = getCellEdgeVert(ix,     iy - 1, iz, 10);
        const c11 = getCellEdgeVert(ix,     iy,     iz, 8);
        const c01 = getCellEdgeVert(ix - 1, iy,     iz, 9);

        // (+X) x (+Y) = +Z outward when v0 < 0 and v1 >= 0
        if (v0 < 0) emitQuad(c00, c10, c11, c01);
        else emitQuad(c00, c01, c11, c10);
      }
    }
  }

  const indices = new Uint32Array(idxList);
  if (vCount === 0 || indices.length === 0) {
    warnOnce('sdfMesh: zero surface crossings found within bounds (feature may be thinner than cell size or outside bounds).');
  }

  const normals = new Float32Array(vCount * 3);
  const attributes = new Float32Array(vCount * 4);

  // 4. Normals from the distance gradient, Laplacian mean curvature (attr[0]), 6-ray SDF ambient
  //    occlusion (attr[1]) and thickness (attr[3])
  const h = minCell * 0.25;
  const inv2H = 1 / (2 * h);
  const invH2 = 1 / (h * h);
  const curvScale = minCell * 2.2;
  const effAoRadius = aoRadius ?? Math.max(minCell * 5.0, Math.min(maxX - minX, maxY - minY, maxZ - minZ) * 0.22);
  const steps = Math.max(2, Math.round(aoSteps));
  const thickProbe = minCell * 2.2;
  const maxCell = Math.max(dx, dy, dz);
  const walls = [];

  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const x = positions[o], y = positions[o + 1], z = positions[o + 2];

    const f0 = sample(x, y, z);
    const fxp = sample(x + h, y, z);
    const fxm = sample(x - h, y, z);
    const fyp = sample(x, y + h, z);
    const fym = sample(x, y - h, z);
    const fzp = sample(x, y, z + h);
    const fzm = sample(x, y, z - h);

    const gx = (fxp - fxm) * inv2H, gy = (fyp - fym) * inv2H, gz = (fzp - fzm) * inv2H;
    const gLen = Math.hypot(gx, gy, gz);
    // A cap lies on the cut, where the distance knows nothing of it: leave those to the triangles
    if (gLen > 1e-10 && !vertIsCap[v]) normals.set([gx / gLen, gy / gLen, gz / gLen], o);

    // Analytical Laplacian mean curvature (2*H = Δf / |∇f|)
    const laplacian = ((fxp + fxm + fyp + fym + fzp + fzm - 6 * f0) * invH2) / Math.max(gLen, 0.25);
    const posCurv = Math.max(0, laplacian * curvScale);
    attributes[v * 4] = clamp(posCurv / (0.65 + posCurv), 0, 1);
  }
  settleNormals(positions, indices, normals);

  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const x = positions[o], y = positions[o + 1], z = positions[o + 2];
    const nxV = normals[o], nyV = normals[o + 1], nzV = normals[o + 2];
    if (!vertIsCap[v]) walls.push(thinWallAt(sample, maxCell, x, y, z, nxV, nyV, nzV));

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
        const dSample = sample(x + rx * dist, y + ry * dist, z + rz * dist);
        rayOcc += weight * Math.max(0, (expected - dSample) / expected);
        weight *= 0.62;
      }
      occAccum += rayOcc;
    }
    const cavityAO = clamp(1.0 - (occAccum / 6) * 0.95, 0.06, 1.0);

    // Back-side thickness probe for subsurface scattering
    const backD = sample(x - nxV * thickProbe, y - nyV * thickProbe, z - nzV * thickProbe);
    const thickness = clamp(-backD / thickProbe, 0.08, 1.0);

    const aoOff = v * 4;
    attributes[aoOff + 1] = cavityAO;
    attributes[aoOff + 2] = 0.0;
    attributes[aoOff + 3] = thickness;
  }

  // A wall can also slip between the samples: look for positive samples within half a cell of
  // a surface whose neighbours are all positive too.
  for (let iz = 1; iz < userNz; iz++) {
    for (let iy = 1; iy < userNy; iy++) {
      for (let ix = 1; ix < userNx; ix++) {
        const i = iz * uStrideZ + iy * uStrideY + ix;
        const f = userGrid[i];
        const x0 = userGrid[i - 1], x1 = userGrid[i + 1];
        const y0 = userGrid[i - uStrideY], y1 = userGrid[i + uStrideY];
        const z0 = userGrid[i - uStrideZ], z1 = userGrid[i + uStrideZ];
        if (f < 0 || x0 < 0 || x1 < 0 || y0 < 0 || y1 < 0 || z0 < 0 || z1 < 0) continue;
        // Steepest one-sided slope: a thin wall between two samples hides from a central difference
        const slope = Math.max(Math.abs(f - x0), Math.abs(f - x1), Math.abs(f - y0), Math.abs(f - y1), Math.abs(f - z0), Math.abs(f - z1));
        if (f > slope) continue;
        const x = minX + ix * dx, y = minY + iy * dy, z = minZ + iz * dz;
        const gx = sample(x + h, y, z) - sample(x - h, y, z);
        const gy = sample(x, y + h, z) - sample(x, y - h, z);
        const gz = sample(x, y, z + h) - sample(x, y, z - h);
        const len = Math.hypot(gx, gy, gz);
        const reach = (f * 2 * h) / len;
        if (!(reach < maxCell)) continue;
        const ax = gx / len, ay = gy / len, az = gz / len;
        walls.push(thinWallAt(sample, maxCell, x - ax * reach, y - ay * reach, z - az * reach, ax, ay, az));
      }
    }
  }
  warnThinWalls('sdfMesh', walls, maxCell, Math.max(userNx, userNy, userNz));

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
