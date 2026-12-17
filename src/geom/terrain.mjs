// @gelatin/engine/geom/terrain — Attribute-rich terrain mesh builder with hole/cutout support.

import { clamp, computeBounds } from '../core/index.mjs';
import { pointInPolygon } from './polygon.mjs';
import { validateOpts } from './util.mjs';

export const TERRAIN_OPTS = new Set(['size', 'side', 'waterLevel', 'uvTile', 'uvMode', 'holes', 'computeDerivatives']);

function normalizeHolePoint(p, holeIdx) {
  if (Array.isArray(p) || ArrayBuffer.isView(p)) {
    const x = Number(p[0]), z = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(z)) {
      throw new RangeError(`terrainMesh: hole ${holeIdx} contains non-finite coordinates [${p[0]}, ${p[1]}]`);
    }
    return [x, z];
  }
  if (p && typeof p === 'object') {
    const x = Number(p.x ?? p.r);
    const z = Number(p.y ?? p.z);
    if (!Number.isFinite(x) || !Number.isFinite(z)) {
      throw new RangeError(`terrainMesh: hole ${holeIdx} contains non-finite coordinates ${JSON.stringify(p)}`);
    }
    return [x, z];
  }
  throw new TypeError(`terrainMesh: hole ${holeIdx} point must be [x, z] or { x, y }, got ${p}`);
}

function buildPolygonHolePred(rawPts, holeIdx) {
  if (!Array.isArray(rawPts) || rawPts.length < 3) {
    throw new RangeError(`terrainMesh: polygon hole ${holeIdx} requires at least 3 points`);
  }
  const poly = new Array(rawPts.length);
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let j = 0; j < rawPts.length; j++) {
    const pt = normalizeHolePoint(rawPts[j], holeIdx);
    poly[j] = pt;
    if (pt[0] < minX) minX = pt[0];
    if (pt[0] > maxX) maxX = pt[0];
    if (pt[1] < minZ) minZ = pt[1];
    if (pt[1] > maxZ) maxZ = pt[1];
  }
  return (x, z) => x >= minX && x <= maxX && z >= minZ && z <= maxZ && pointInPolygon([x, z], poly);
}

function buildHoleTester(holes) {
  if (holes == null) return null;
  if (typeof holes === 'function') return holes;
  const list = Array.isArray(holes) ? holes : [holes];
  if (list.length === 0) return null;
  const preds = list.map((h, i) => {
    if (typeof h === 'function') return h;
    if (Array.isArray(h)) {
      return buildPolygonHolePred(h, i);
    }
    if (h && typeof h === 'object') {
      if (Array.isArray(h.polygon)) {
        return buildPolygonHolePred(h.polygon, i);
      }
      if ('minX' in h || 'maxX' in h || 'minZ' in h || 'maxZ' in h) {
        const { minX, maxX, minZ, maxZ } = h;
        if (![minX, maxX, minZ, maxZ].every(Number.isFinite)) {
          throw new RangeError(`terrainMesh: box hole ${i} requires finite minX, maxX, minZ, maxZ`);
        }
        return (x, z) => x >= minX && x <= maxX && z >= minZ && z <= maxZ;
      }
      if ('x' in h || 'z' in h || 'width' in h || 'depth' in h) {
        const { x: cx, z: cz, width, depth } = h;
        if (![cx, cz, width, depth].every(Number.isFinite) || width <= 0 || depth <= 0) {
          throw new RangeError(`terrainMesh: centered box hole ${i} requires finite x, z and positive width, depth`);
        }
        const minX = cx - width * 0.5, maxX = cx + width * 0.5;
        const minZ = cz - depth * 0.5, maxZ = cz + depth * 0.5;
        return (x, z) => x >= minX && x <= maxX && z >= minZ && z <= maxZ;
      }
    }
    throw new TypeError(`terrainMesh: hole ${i} must be a 2D polygon [[x, z], ...], { polygon }, { minX, maxX, minZ, maxZ }, { x, z, width, depth }, or a (x, z) => boolean predicate`);
  });
  return (x, z) => {
    for (let i = 0; i < preds.length; i++) if (preds[i](x, z)) return true;
    return false;
  };
}

/**
 * terrainMesh(heightfield, moisture, curvature, opts) or terrainMesh(heightfield, opts)
 * Converts a side x side heightfield into a terrain MeshData with alternating
 * quad diagonals (zero directional shading artifacts), smooth finite-difference
 * normals, optional `holes` cutouts, and standard four-channel vertex attributes:
 * curvature, cavity AO (darker in wet, hollow and steep places), wind 0, thickness 1.
 */
export function terrainMesh(heightfield, moisture = null, curvature = null, opts = {}) {
  if (!heightfield || typeof heightfield.length !== 'number') {
    throw new TypeError('terrainMesh requires a heightfield array or Float32Array');
  }
  if (
    moisture && typeof moisture === 'object' &&
    !Array.isArray(moisture) && !ArrayBuffer.isView(moisture) &&
    curvature == null
  ) {
    opts = moisture;
    moisture = null;
  }
  validateOpts('terrainMesh', opts, TERRAIN_OPTS, { uvMode: ['unit', 'metric'] });
  const {
    size = 120,
    side: explicitSide,
    waterLevel = 0,
    uvTile: rawUvTile,
    uvMode = 'unit',
    holes = null,
    computeDerivatives = true,
  } = opts || {};

  if (typeof size !== 'number' || !Number.isFinite(size) || size <= 0) {
    throw new RangeError(`terrainMesh: size must be a positive finite number, got ${size}`);
  }
  const uvTile = rawUvTile !== undefined ? rawUvTile : (uvMode === 'metric' ? size : 12);
  const side = explicitSide ?? Math.round(Math.sqrt(heightfield.length));
  if (explicitSide === undefined && side * side !== heightfield.length) {
    throw new RangeError(`terrainMesh: heightfield length (${heightfield.length}) is not a square; pass explicit opts.side`);
  }
  if (!Number.isInteger(side) || side < 2 || heightfield.length !== side * side) {
    throw new RangeError(`terrainMesh: heightfield has ${heightfield.length} heights, which is not a ${side} x ${side} square`);
  }

  const inHole = buildHoleTester(holes);
  const vCount = side * side;
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const attributes = new Float32Array(vCount * 4);

  const step = size / (side - 1);
  const half = size * 0.5;

  for (let i = 0; i < vCount; i++) {
    if (!Number.isFinite(heightfield[i])) {
      throw new RangeError(`terrainMesh: heightfield[${i}] is not a finite number (${heightfield[i]})`);
    }
  }

  let hasNegCurv = false;
  if (computeDerivatives && curvature && typeof curvature !== 'function') {
    for (let i = 0; i < vCount; i++) {
      if (curvature[i] < -1e-4) { hasNegCurv = true; break; }
    }
  }

  for (let iz = 0; iz < side; iz++) {
    const z = iz * step - half;
    const zPrev = Math.max(0, iz - 1);
    const zNext = Math.min(side - 1, iz + 1);
    const dzSpan = Math.max(1, zNext - zPrev) * step;

    for (let ix = 0; ix < side; ix++) {
      const idx = iz * side + ix;
      const x = ix * step - half;
      const y = heightfield[idx];

      const xPrev = Math.max(0, ix - 1);
      const xNext = Math.min(side - 1, ix + 1);
      const dxSpan = Math.max(1, xNext - xPrev) * step;

      const hL = heightfield[iz * side + xPrev];
      const hR = heightfield[iz * side + xNext];
      const hD = heightfield[zPrev * side + ix];
      const hU = heightfield[zNext * side + ix];

      const dhdx = (hR - hL) / dxSpan;
      const dhdz = (hU - hD) / dzSpan;
      let nx = -dhdx, ny = 1, nz = -dhdz;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      positions[idx * 3] = x;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = z;
      normals[idx * 3] = nx;
      normals[idx * 3 + 1] = ny;
      normals[idx * 3 + 2] = nz;

      uvs[idx * 2] = (ix / (side - 1)) * uvTile;
      uvs[idx * 2 + 1] = (iz / (side - 1)) * uvTile;

      const aOff = idx * 4;
      if (!computeDerivatives) {
        attributes[aOff] = 0;
        attributes[aOff + 1] = 1;
        attributes[aOff + 2] = 0;
        attributes[aOff + 3] = 1;
        continue;
      }

      const lap = (hL + hR + hD + hU - 4 * y) / (step * step);
      const geomConvex = Math.max(0, -lap * step * 0.85);
      const geomConcave = Math.max(0, lap * step * 0.85);

      let curvVal;
      if (typeof curvature === 'function') {
        curvVal = clamp(curvature(x, z, idx), 0, 1);
      } else if (curvature && curvature.length > idx) {
        const rawC = curvature[idx];
        curvVal = hasNegCurv ? clamp(0.5 + rawC * 0.5, 0, 1) : clamp(rawC, 0, 1);
      } else {
        curvVal = clamp(geomConvex / (0.5 + geomConvex), 0, 1);
      }

      let moistVal;
      if (typeof moisture === 'function') {
        moistVal = clamp(moisture(x, z, idx), 0, 1);
      } else if (moisture && moisture.length > idx) {
        moistVal = clamp(moisture[idx], 0, 1);
      } else {
        const nearWater = clamp(1 - (y - waterLevel) / 4.0, 0, 1);
        moistVal = clamp(nearWater * 0.7 + clamp(geomConcave, 0, 1) * 0.4, 0, 1);
      }

      const slopeFactor = clamp(1 - ny, 0, 1);
      const cavityAO = clamp(
        1.0 - moistVal * 0.34 - clamp(geomConcave, 0, 1) * 0.36 - slopeFactor * 0.22,
        0.15,
        1.0
      );

      attributes[aOff] = curvVal;
      attributes[aOff + 1] = cavityAO;
      attributes[aOff + 2] = 0;
      attributes[aOff + 3] = 1;
    }
  }

  const quadCount = (side - 1) * (side - 1);
  let indices = new Uint32Array(quadCount * 6);
  let ptr = 0;
  const emitTri = (a, b, c) => {
    if (inHole) {
      const cx = (positions[a * 3] + positions[b * 3] + positions[c * 3]) / 3;
      const cz = (positions[a * 3 + 2] + positions[b * 3 + 2] + positions[c * 3 + 2]) / 3;
      if (inHole(cx, cz)) return;
    }
    indices[ptr++] = a; indices[ptr++] = b; indices[ptr++] = c;
  };

  for (let iz = 0; iz < side - 1; iz++) {
    for (let ix = 0; ix < side - 1; ix++) {
      const v00 = iz * side + ix;
      const v10 = v00 + 1;
      const v01 = v00 + side;
      const v11 = v01 + 1;
      if (((ix + iz) & 1) === 0) {
        emitTri(v00, v01, v11);
        emitTri(v00, v11, v10);
      } else {
        emitTri(v00, v01, v10);
        emitTri(v10, v01, v11);
      }
    }
  }

  if (ptr < indices.length) {
    // Compact vertices so omitted hole areas leave zero unreferenced vertices
    const remap = new Int32Array(vCount).fill(-1);
    let newVC = 0;
    const outIdx = new Uint32Array(ptr);
    for (let i = 0; i < ptr; i++) {
      const old = indices[i];
      let nv = remap[old];
      if (nv < 0) { nv = newVC++; remap[old] = nv; }
      outIdx[i] = nv;
    }
    const cPos = new Float32Array(newVC * 3);
    const cNrm = new Float32Array(newVC * 3);
    const cUv = new Float32Array(newVC * 2);
    const cAttr = new Float32Array(newVC * 4);
    for (let old = 0; old < vCount; old++) {
      const nv = remap[old];
      if (nv < 0) continue;
      cPos[nv * 3] = positions[old * 3]; cPos[nv * 3 + 1] = positions[old * 3 + 1]; cPos[nv * 3 + 2] = positions[old * 3 + 2];
      cNrm[nv * 3] = normals[old * 3]; cNrm[nv * 3 + 1] = normals[old * 3 + 1]; cNrm[nv * 3 + 2] = normals[old * 3 + 2];
      cUv[nv * 2] = uvs[old * 2]; cUv[nv * 2 + 1] = uvs[old * 2 + 1];
      cAttr[nv * 4] = attributes[old * 4]; cAttr[nv * 4 + 1] = attributes[old * 4 + 1]; cAttr[nv * 4 + 2] = attributes[old * 4 + 2]; cAttr[nv * 4 + 3] = attributes[old * 4 + 3];
    }
    return {
      positions: cPos,
      normals: cNrm,
      uvs: cUv,
      attributes: cAttr,
      indices: outIdx,
      bounds: computeBounds(cPos),
      vertexCount: newVC,
      indexCount: ptr,
    };
  }

  return {
    positions,
    normals,
    uvs,
    attributes,
    indices,
    bounds: computeBounds(positions),
    vertexCount: vCount,
    indexCount: indices.length,
  };
}
