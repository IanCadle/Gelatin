// @gelatin/engine/geom/terrain — Attribute-rich terrain mesh builder.

import { computeBounds } from '../core/index.mjs';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * terrainMesh(heightfield, moisture, curvature, opts)
 * Converts a side x side heightfield into a terrain MeshData with alternating
 * quad diagonals (zero directional shading artifacts), smooth finite-difference
 * normals, and rich per-vertex environmental attributes:
 *   attr[0] = curvature (0..1)
 *   attr[1] = cavityAO_from_moisture_slope (0..1)
 *   attr[2] = shorelineWetness (0..1)
 *   attr[3] = elevationNorm (0..1)
 */
export function terrainMesh(heightfield, moisture = null, curvature = null, opts = {}) {
  if (!heightfield || typeof heightfield.length !== 'number') {
    throw new TypeError('terrainMesh requires a heightfield array or Float32Array');
  }
  const allowedTerrainKeys = new Set(['size', 'side', 'waterLevel', 'uvTile']);
  for (const k of Object.keys(opts || {})) {
    if (!allowedTerrainKeys.has(k)) {
      throw new TypeError(`terrainMesh: unknown option "${k}". Valid options: ${[...allowedTerrainKeys].join(', ')}`);
    }
  }
  const {
    size = 120,
    side: explicitSide,
    waterLevel = 0,
    uvTile = 12,
  } = opts || {};

  if (typeof size !== 'number' || !Number.isFinite(size) || size <= 0) {
    throw new RangeError(`terrainMesh: size must be a positive finite number, got ${size}`);
  }
  const side = explicitSide ?? Math.round(Math.sqrt(heightfield.length));
  if (explicitSide === undefined && side * side !== heightfield.length) {
    throw new RangeError(`terrainMesh: heightfield length (${heightfield.length}) is not a square; pass explicit opts.side`);
  }
  if (!Number.isInteger(side) || side < 2 || heightfield.length < side * side) {
    throw new RangeError(`terrainMesh requires at least side*side (${side * side}) heightfield samples with side >= 2`);
  }

  const vCount = side * side;
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const attributes = new Float32Array(vCount * 4);

  const step = size / (side - 1);
  const half = size * 0.5;

  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < vCount; i++) {
    const h = heightfield[i];
    if (!Number.isFinite(h)) {
      throw new RangeError(`terrainMesh: heightfield[${i}] is not a finite number (${h})`);
    }
    if (h < minY) minY = h;
    if (h > maxY) maxY = h;
  }
  const elevSpan = Math.max(maxY - minY, 1e-4);

  // Detect if curvature array contains signed values so we map cleanly to 0..1
  let hasNegCurv = false;
  if (curvature && typeof curvature !== 'function') {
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

      // Finite-difference Laplacian for fallback curvature & concavity AO
      const lap = (hL + hR + hD + hU - 4 * y) / (step * step);
      // Note: on a ridge (y > neighbors), lap < 0 (convex); in a gully (y < neighbors), lap > 0 (concave)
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

      const slopeFactor = clamp(1 - ny, 0, 1); // 0 flat, 1 vertical cliff
      const cavityAO = clamp(
        1.0 - moistVal * 0.34 - clamp(geomConcave, 0, 1) * 0.36 - slopeFactor * 0.22,
        0.15,
        1.0
      );

      const shorelineWetness = y <= waterLevel
        ? 1.0
        : clamp(Math.pow(clamp(1 - (y - waterLevel) / 1.85, 0, 1), 1.45) + moistVal * 0.15 * clamp(1 - (y - waterLevel) / 3.5, 0, 1), 0, 1);

      const elevationNorm = clamp((y - minY) / elevSpan, 0, 1);

      const aOff = idx * 4;
      attributes[aOff] = curvVal;
      attributes[aOff + 1] = cavityAO;
      attributes[aOff + 2] = shorelineWetness;
      attributes[aOff + 3] = elevationNorm;
    }
  }

  // Alternating checkerboard diagonals to eliminate directional ridge artifacts
  const quadCount = (side - 1) * (side - 1);
  const indices = new Uint32Array(quadCount * 6);
  let ptr = 0;
  for (let iz = 0; iz < side - 1; iz++) {
    for (let ix = 0; ix < side - 1; ix++) {
      const v00 = iz * side + ix;
      const v10 = v00 + 1;
      const v01 = v00 + side;
      const v11 = v01 + 1;
      // (+Z) x (+X) = +Y outward
      if (((ix + iz) & 1) === 0) {
        indices[ptr++] = v00; indices[ptr++] = v01; indices[ptr++] = v11;
        indices[ptr++] = v00; indices[ptr++] = v11; indices[ptr++] = v10;
      } else {
        indices[ptr++] = v00; indices[ptr++] = v01; indices[ptr++] = v10;
        indices[ptr++] = v10; indices[ptr++] = v01; indices[ptr++] = v11;
      }
    }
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
