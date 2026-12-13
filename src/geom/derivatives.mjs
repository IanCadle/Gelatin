// @gelatin/engine/geom/derivatives — Smooth normals, automatic geometric curvature & cavity AO,
// mesh merging, and exact cofactor-matrix baking.

import { computeBounds } from '../core/index.mjs';

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Compute smooth area-weighted unit vertex normals for an indexed triangle mesh.
 * Assumes CCW front winding.
 * @param {Float32Array | number[]} positions
 * @param {Uint32Array | number[]} indices
 * @returns {Float32Array}
 */
export function computeNormals(positions, indices) {
  const vCount = (positions.length / 3) | 0;
  const accum = new Float64Array(vCount * 3);

  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3;
    const i1 = indices[i + 1] * 3;
    const i2 = indices[i + 2] * 3;

    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const e1x = positions[i1] - ax, e1y = positions[i1 + 1] - ay, e1z = positions[i1 + 2] - az;
    const e2x = positions[i2] - ax, e2y = positions[i2 + 1] - ay, e2z = positions[i2 + 2] - az;

    // Raw cross product magnitude = 2 * triangle area (exact area weighting in f64)
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    accum[i0] += nx; accum[i0 + 1] += ny; accum[i0 + 2] += nz;
    accum[i1] += nx; accum[i1 + 1] += ny; accum[i1 + 2] += nz;
    accum[i2] += nx; accum[i2 + 1] += ny; accum[i2 + 2] += nz;
  }

  const normals = new Float32Array(vCount * 3);
  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const nx = accum[o], ny = accum[o + 1], nz = accum[o + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 0) {
      const inv = 1 / len;
      normals[o] = nx * inv;
      normals[o + 1] = ny * inv;
      normals[o + 2] = nz * inv;
    } else {
      normals[o] = 0;
      normals[o + 1] = 1;
      normals[o + 2] = 0;
    }
  }
  return normals;
}

/**
 * Compute automatic geometric curvature (attr[0], 0..1: bright on convex edges/bevels/teeth)
 * and geometric cavity AO (attr[1], 0..1: dark in concave crevices/roots) for ANY mesh,
 * welding spatially coincident vertices across UV/hard-edge seams so creases are properly detected.
 *
 * Preserves existing windFactor (attr[2]) and thickness (attr[3]) if existingAttrs is supplied,
 * and combines with existing curvature/AO (max curvature, multiplicative AO) when present.
 *
 * @param {Float32Array | number[]} positions
 * @param {Float32Array | number[]} normals
 * @param {Uint32Array | number[]} indices
 * @param {Float32Array | number[] | null} [existingAttrs=null]
 * @param {{ overwriteExisting?: boolean }} [opts]
 * @returns {Float32Array}
 */
export function computeSurfaceDerivatives(positions, normals, indices, existingAttrs = null, opts = {}) {
  const vCount = (positions.length / 3) | 0;
  const out = new Float32Array(vCount * 4);
  if (vCount === 0) return out;

  const bounds = computeBounds(positions);
  const scale = Math.max(bounds.radius, 1e-4);
  const invQuant = 1 / Math.max(scale * 2e-5, 1e-7);

  // 1. Spatially weld vertices across UV seams and hard edges
  const weldMap = new Map();
  const vToWeld = new Int32Array(vCount);
  const wPosX = [];
  const wPosY = [];
  const wPosZ = [];
  const wNormX = [];
  const wNormY = [];
  const wNormZ = [];

  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const x = positions[o], y = positions[o + 1], z = positions[o + 2];
    const qx = Math.round(x * invQuant);
    const qy = Math.round(y * invQuant);
    const qz = Math.round(z * invQuant);
    const key = `${qx},${qy},${qz}`;
    let wid = weldMap.get(key);
    if (wid === undefined) {
      wid = wPosX.length;
      weldMap.set(key, wid);
      wPosX.push(x);
      wPosY.push(y);
      wPosZ.push(z);
      wNormX.push(0);
      wNormY.push(0);
      wNormZ.push(0);
    }
    vToWeld[v] = wid;
  }

  const wCount = wPosX.length;
  const neighbors = Array.from({ length: wCount }, () => new Set());
  // Edge map for dihedral angles: key "minW,maxW" -> first face record { nx, ny, nz, a, b, c }
  const edgeFace = new Map();
  const maxConvexDihedral = new Float32Array(wCount);
  const maxConcaveDihedral = new Float32Array(wCount);

  // 2. Gather welded area-weighted normals, 1-ring graph, and shared-edge dihedral angles
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
    const w0 = vToWeld[i0], w1 = vToWeld[i1], w2 = vToWeld[i2];
    if (w0 === w1 || w1 === w2 || w2 === w0) continue;

    const ax = wPosX[w0], ay = wPosY[w0], az = wPosZ[w0];
    const bx = wPosX[w1], by = wPosY[w1], bz = wPosZ[w1];
    const cx = wPosX[w2], cy = wPosY[w2], cz = wPosZ[w2];

    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const fnx = e1y * e2z - e1z * e2y;
    const fny = e1z * e2x - e1x * e2z;
    const fnz = e1x * e2y - e1y * e2x;
    const fLen = Math.hypot(fnx, fny, fnz);
    if (!(fLen > 0)) continue;

    wNormX[w0] += fnx; wNormY[w0] += fny; wNormZ[w0] += fnz;
    wNormX[w1] += fnx; wNormY[w1] += fny; wNormZ[w1] += fnz;
    wNormX[w2] += fnx; wNormY[w2] += fny; wNormZ[w2] += fnz;

    const invF = 1 / fLen;
    const ux = fnx * invF, uy = fny * invF, uz = fnz * invF;

    neighbors[w0].add(w1); neighbors[w0].add(w2);
    neighbors[w1].add(w0); neighbors[w1].add(w2);
    neighbors[w2].add(w0); neighbors[w2].add(w1);

    const triEdges = [
      [w0, w1, w2],
      [w1, w2, w0],
      [w2, w0, w1],
    ];
    for (let e = 0; e < 3; e++) {
      const a = triEdges[e][0];
      const b = triEdges[e][1];
      const opp = triEdges[e][2];
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const eKey = lo * 100000007 + hi; // exact safe int key for < 90M welded verts
      const prev = edgeFace.get(eKey);
      if (prev === undefined) {
        edgeFace.set(eKey, { nx: ux, ny: uy, nz: uz, a, b, opp });
      } else {
        // Compute signed dihedral angle between prev face and current face
        const cosA = Math.max(-1, Math.min(1, prev.nx * ux + prev.ny * uy + prev.nz * uz));
        const angle = Math.acos(cosA);
        if (angle > 1e-4) {
          // Determine convexity: test if current opposite vertex lies behind prev face plane
          const dx = wPosX[opp] - wPosX[prev.a];
          const dy = wPosY[opp] - wPosY[prev.a];
          const dz = wPosZ[opp] - wPosZ[prev.a];
          const side = dx * prev.nx + dy * prev.ny + dz * prev.nz;
          if (side <= 0) {
            // Convex edge
            if (angle > maxConvexDihedral[a]) maxConvexDihedral[a] = angle;
            if (angle > maxConvexDihedral[b]) maxConvexDihedral[b] = angle;
          } else {
            // Concave crease
            if (angle > maxConcaveDihedral[a]) maxConcaveDihedral[a] = angle;
            if (angle > maxConcaveDihedral[b]) maxConcaveDihedral[b] = angle;
          }
        }
      }
    }
  }

  // Normalize welded vertex normals (fall back to vertex normal if isolated)
  for (let w = 0; w < wCount; w++) {
    const len = Math.hypot(wNormX[w], wNormY[w], wNormZ[w]);
    if (len > 0) {
      const inv = 1 / len;
      wNormX[w] *= inv;
      wNormY[w] *= inv;
      wNormZ[w] *= inv;
    } else {
      wNormX[w] = 0; wNormY[w] = 1; wNormZ[w] = 0;
    }
  }

  // 3. Evaluate discrete mean Laplacian curvature + discrete hemisphere cavity AO per welded vertex
  const wCurvature = new Float32Array(wCount);
  const wCavityAO = new Float32Array(wCount);

  for (let w = 0; w < wCount; w++) {
    const ring = neighbors[w];
    const deg = ring.size;
    if (deg === 0) {
      wCurvature[w] = 0;
      wCavityAO[w] = 1;
      continue;
    }

    const px = wPosX[w], py = wPosY[w], pz = wPosZ[w];
    const nx = wNormX[w], ny = wNormY[w], nz = wNormZ[w];

    let sumDx = 0, sumDy = 0, sumDz = 0;
    let sumDist = 0;
    let horizonOcc = 0;
    let horizonSamples = 0;
    let convexDotSum = 0;

    for (const nb of ring) {
      const dx = wPosX[nb] - px;
      const dy = wPosY[nb] - py;
      const dz = wPosZ[nb] - pz;
      const dist = Math.hypot(dx, dy, dz);
      if (dist < 1e-9) continue;

      sumDx += dx; sumDy += dy; sumDz += dz;
      sumDist += dist;

      // Elevation above tangent plane: >0 means neighbor sits in front (concave occlusion)
      const proj = (dx * nx + dy * ny + dz * nz) / dist;
      if (proj > 0) {
        horizonOcc += proj;
      } else {
        convexDotSum += -proj;
      }
      horizonSamples++;
    }

    // Also probe 2-ring neighborhood for smoother crevice AO on subdivided meshes
    let occ2 = 0;
    let samples2 = 0;
    if (deg <= 16) {
      for (const nb of ring) {
        const ring2 = neighbors[nb];
        let count = 0;
        for (const nb2 of ring2) {
          if (nb2 === w || ring.has(nb2)) continue;
          const dx = wPosX[nb2] - px;
          const dy = wPosY[nb2] - py;
          const dz = wPosZ[nb2] - pz;
          const dist = Math.hypot(dx, dy, dz);
          if (dist < 1e-9) continue;
          const proj = (dx * nx + dy * ny + dz * nz) / dist;
          if (proj > 0) occ2 += proj;
          samples2++;
          if (++count >= 6) break;
        }
      }
    }

    const avgDist = horizonSamples > 0 ? sumDist / horizonSamples : 1;
    const invN = horizonSamples > 0 ? 1 / horizonSamples : 0;
    // Signed Laplacian offset projected onto outward normal (>0 convex, <0 concave)
    const lapProj = -((sumDx * invN) * nx + (sumDy * invN) * ny + (sumDz * invN) * nz) / Math.max(avgDist, 1e-6);

    const dihedralConvex = maxConvexDihedral[w] / (Math.PI * 0.65); // 90deg -> ~0.77, 120deg -> ~1.0
    const dihedralConcave = maxConcaveDihedral[w] / (Math.PI * 0.65);

    const lapConvex = Math.max(0, lapProj) * 1.45;
    const meanConvex = (convexDotSum * invN) * 1.15;
    const rawCurv = Math.max(dihedralConvex, lapConvex, meanConvex * 0.85);
    // Smooth tone-map into 0..1 so bevels/teeth pop cleanly while flat surfaces stay near 0
    wCurvature[w] = clamp01(rawCurv / (0.55 + rawCurv * 0.55));

    const occ1Norm = horizonSamples > 0 ? horizonOcc / horizonSamples : 0;
    const occ2Norm = samples2 > 0 ? occ2 / samples2 : occ1Norm;
    const lapConcave = Math.max(0, -lapProj);
    const totalOcc = Math.max(
      dihedralConcave * 0.72,
      occ1Norm * 1.35 + occ2Norm * 0.55 + lapConcave * 0.45
    );
    wCavityAO[w] = clamp01(1.0 - Math.min(0.92, totalOcc * 0.85));
  }

  // 4. Write attributes per original vertex (respecting existing wind/thickness and optional AO/curvature)
  const overwrite = opts.overwriteExisting === true;
  for (let v = 0; v < vCount; v++) {
    const wid = vToWeld[v];
    const o = v * 4;
    let curv = wCurvature[wid];
    let ao = wCavityAO[wid];
    let wind = 0;
    let thickness = 1;

    // If vertex normal deviates strongly from welded normal (sharp hard-edge crease), boost edge convexity signal
    if (normals && normals.length >= (v + 1) * 3) {
      const dotN = normals[v * 3] * wNormX[wid] + normals[v * 3 + 1] * wNormY[wid] + normals[v * 3 + 2] * wNormZ[wid];
      if (dotN < 0.96 && maxConvexDihedral[wid] >= maxConcaveDihedral[wid]) {
        curv = Math.max(curv, clamp01((1 - dotN) * 2.4));
      }
    }

    if (existingAttrs && existingAttrs.length >= o + 4) {
      wind = clamp01(existingAttrs[o + 2]);
      thickness = clamp01(existingAttrs[o + 3]);
      if (!overwrite) {
        const exCurv = existingAttrs[o];
        const exAO = existingAttrs[o + 1];
        if (exCurv > curv) curv = clamp01(exCurv);
        if (exAO < 0.999) ao = clamp01(ao * clamp01(exAO));
      }
    }

    out[o] = clamp01(curv);
    out[o + 1] = clamp01(ao);
    out[o + 2] = wind;
    out[o + 3] = thickness;
  }

  return out;
}

/**
 * Generate default triplanar box UVs when none are provided.
 * @param {Float32Array} positions
 * @param {Float32Array} normals
 * @param {{ size: number[], min: number[] }} bounds
 * @returns {Float32Array}
 */
export function computeTriplanarUVs(positions, normals, bounds) {
  const vCount = (positions.length / 3) | 0;
  const uvs = new Float32Array(vCount * 2);
  const invScale = 1 / Math.max(bounds.size[0], bounds.size[1], bounds.size[2], 1e-4);

  for (let v = 0; v < vCount; v++) {
    const p = v * 3;
    const x = (positions[p] - bounds.min[0]) * invScale;
    const y = (positions[p + 1] - bounds.min[1]) * invScale;
    const z = (positions[p + 2] - bounds.min[2]) * invScale;
    const ax = Math.abs(normals[p]);
    const ay = Math.abs(normals[p + 1]);
    const az = Math.abs(normals[p + 2]);
    if (ay >= ax && ay >= az) {
      uvs[v * 2] = x;
      uvs[v * 2 + 1] = z;
    } else if (ax >= ay && ax >= az) {
      uvs[v * 2] = z;
      uvs[v * 2 + 1] = y;
    } else {
      uvs[v * 2] = x;
      uvs[v * 2 + 1] = y;
    }
  }
  return uvs;
}

/**
 * Assemble and normalize a strict Gelatin 4 MeshData object.
 */
export function buildMeshData({
  positions,
  normals = null,
  uvs = null,
  attributes = null,
  indices = null,
  computeDerivatives = true,
  allowEmpty = false,
  sourceTag = undefined,
}) {
  if (!positions || typeof positions.length !== 'number') {
    throw new TypeError('buildMeshData: positions must be a Float32Array or number[]');
  }
  const pos = positions instanceof Float32Array ? positions : new Float32Array(positions);
  if (pos.length % 3 !== 0) {
    throw new RangeError(`buildMeshData: positions length (${pos.length}) must be a multiple of 3`);
  }
  const vertexCount = (pos.length / 3) | 0;
  if (!allowEmpty && vertexCount === 0) {
    throw new RangeError('buildMeshData: mesh has 0 vertices');
  }
  for (let i = 0; i < pos.length; i++) {
    if (!Number.isFinite(pos[i])) {
      throw new RangeError(`buildMeshData: non-finite vertex position (${pos[i]}) at index ${i}`);
    }
  }

  let idx;
  if (indices) {
    idx = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
  } else {
    idx = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) idx[i] = i;
  }

  const nrm = normals
    ? (normals instanceof Float32Array ? normals : new Float32Array(normals))
    : computeNormals(pos, idx);

  // Ensure finite unit normals
  for (let v = 0; v < vertexCount; v++) {
    const o = v * 3;
    if (!Number.isFinite(nrm[o]) || !Number.isFinite(nrm[o + 1]) || !Number.isFinite(nrm[o + 2])) {
      throw new RangeError(`buildMeshData: non-finite normal at vertex ${v}`);
    }
    const l = Math.hypot(nrm[o], nrm[o + 1], nrm[o + 2]);
    if (l > 0 && Math.abs(l - 1) > 1e-4) {
      const inv = 1 / l;
      nrm[o] *= inv; nrm[o + 1] *= inv; nrm[o + 2] *= inv;
    } else if (!(l > 0)) {
      nrm[o] = 0; nrm[o + 1] = 1; nrm[o + 2] = 0;
    }
  }

  const bounds = computeBounds(pos);
  const uv = uvs
    ? (uvs instanceof Float32Array ? uvs : new Float32Array(uvs))
    : computeTriplanarUVs(pos, nrm, bounds);
  for (let i = 0; i < uv.length; i++) {
    if (!Number.isFinite(uv[i])) {
      throw new RangeError(`buildMeshData: non-finite UV (${uv[i]}) at index ${i}`);
    }
  }

  let attr;
  const exAttr = attributes
    ? (attributes instanceof Float32Array ? attributes : new Float32Array(attributes))
    : null;

  if (computeDerivatives) {
    attr = computeSurfaceDerivatives(pos, nrm, idx, exAttr);
  } else if (exAttr) {
    attr = exAttr;
  } else {
    attr = new Float32Array(vertexCount * 4);
    for (let v = 0; v < vertexCount; v++) {
      attr[v * 4] = 0;
      attr[v * 4 + 1] = 1;
      attr[v * 4 + 2] = 0;
      attr[v * 4 + 3] = 1;
    }
  }

  const mesh = {
    positions: pos,
    normals: nrm,
    uvs: uv,
    attributes: attr,
    indices: idx,
    bounds,
    vertexCount,
    indexCount: idx.length,
  };
  if (sourceTag !== undefined) mesh.sourceTag = sourceTag;
  return mesh;
}

/**
 * Cleanly merge multiple MeshData objects into one, preserving all vertex attributes
 * and recomputing exact bounds.
 * @param {Array<object>} meshes
 */
export function mergeMeshes(meshes) {
  const valid = (meshes || []).filter((m) => m && m.positions && m.positions.length > 0);
  if (valid.length === 0) {
    return buildMeshData({
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      uvs: new Float32Array(0),
      attributes: new Float32Array(0),
      indices: new Uint32Array(0),
      computeDerivatives: false,
      allowEmpty: true,
    });
  }
  if (valid.length === 1) {
    const m = valid[0];
    return {
      positions: new Float32Array(m.positions),
      normals: new Float32Array(m.normals),
      uvs: new Float32Array(m.uvs),
      attributes: new Float32Array(m.attributes),
      indices: new Uint32Array(m.indices),
      bounds: computeBounds(m.positions),
      vertexCount: m.vertexCount,
      indexCount: m.indexCount,
      ...(m.sourceTag ? { sourceTag: { ...m.sourceTag } } : {}),
    };
  }

  let totalVerts = 0;
  let totalIndices = 0;
  for (const m of valid) {
    totalVerts += m.vertexCount ?? ((m.positions.length / 3) | 0);
    totalIndices += m.indexCount ?? m.indices.length;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const attributes = new Float32Array(totalVerts * 4);
  const indices = new Uint32Array(totalIndices);

  let vOff = 0;
  let iOff = 0;
  for (const m of valid) {
    const vc = m.vertexCount ?? ((m.positions.length / 3) | 0);
    const ic = m.indexCount ?? m.indices.length;
    positions.set(m.positions, vOff * 3);
    normals.set(m.normals, vOff * 3);
    if (m.uvs) {
      uvs.set(m.uvs, vOff * 2);
    }
    if (m.attributes) {
      attributes.set(m.attributes, vOff * 4);
    } else {
      for (let v = 0; v < vc; v++) {
        const o = (vOff + v) * 4;
        attributes[o] = 0; attributes[o + 1] = 1; attributes[o + 2] = 0; attributes[o + 3] = 1;
      }
    }
    for (let i = 0; i < ic; i++) {
      indices[iOff + i] = m.indices[i] + vOff;
    }
    vOff += vc;
    iOff += ic;
  }

  return {
    positions,
    normals,
    uvs,
    attributes,
    indices,
    bounds: computeBounds(positions),
    vertexCount: totalVerts,
    indexCount: totalIndices,
  };
}

/**
 * Bake a column-major 4x4 matrix transform into a MeshData, using the exact cofactor
 * matrix (adjugate transpose) for normals and flipping triangle winding on negative
 * determinant reflections to maintain strict CCW outward front winding.
 * @param {object} mesh
 * @param {Float32Array | number[]} matrix
 */
export function transformMesh(mesh, matrix) {
  const vc = mesh.vertexCount ?? ((mesh.positions.length / 3) | 0);
  const ic = mesh.indexCount ?? mesh.indices.length;
  const pos = new Float32Array(vc * 3);
  const nrm = new Float32Array(vc * 3);
  const uvs = new Float32Array(mesh.uvs);
  const attributes = new Float32Array(mesh.attributes);
  const indices = new Uint32Array(mesh.indices);

  const m0 = matrix[0], m1 = matrix[1], m2 = matrix[2];
  const m4 = matrix[4], m5 = matrix[5], m6 = matrix[6];
  const m8 = matrix[8], m9 = matrix[9], m10 = matrix[10];
  const m12 = matrix[12], m13 = matrix[13], m14 = matrix[14];

  // Exact cofactor columns of upper-left 3x3:
  // cof0 = c1 x c2, cof1 = c2 x c0, cof2 = c0 x c1
  let c00 = m5 * m10 - m6 * m9;
  let c01 = m6 * m8 - m4 * m10;
  let c02 = m4 * m9 - m5 * m8;

  let c10 = m9 * m2 - m10 * m1;
  let c11 = m10 * m0 - m8 * m2;
  let c12 = m8 * m1 - m9 * m0;

  let c20 = m1 * m6 - m2 * m5;
  let c21 = m2 * m4 - m0 * m6;
  let c22 = m0 * m5 - m1 * m4;

  const det = m0 * c00 + m1 * c01 + m2 * c02;
  const reflected = det < 0;
  if (reflected) {
    // Divide out sign(det) so normals point outward after reflection
    c00 = -c00; c01 = -c01; c02 = -c02;
    c10 = -c10; c11 = -c11; c12 = -c12;
    c20 = -c20; c21 = -c21; c22 = -c22;
    // Flip triangle winding to preserve CCW front faces
    for (let i = 0; i < ic; i += 3) {
      const tmp = indices[i + 1];
      indices[i + 1] = indices[i + 2];
      indices[i + 2] = tmp;
    }
  }

  const srcPos = mesh.positions;
  const srcNrm = mesh.normals;
  for (let v = 0; v < vc; v++) {
    const o = v * 3;
    const x = srcPos[o], y = srcPos[o + 1], z = srcPos[o + 2];
    pos[o]     = m0 * x + m4 * y + m8  * z + m12;
    pos[o + 1] = m1 * x + m5 * y + m9  * z + m13;
    pos[o + 2] = m2 * x + m6 * y + m10 * z + m14;

    const nx = srcNrm[o], ny = srcNrm[o + 1], nz = srcNrm[o + 2];
    const tx = c00 * nx + c10 * ny + c20 * nz;
    const ty = c01 * nx + c11 * ny + c21 * nz;
    const tz = c02 * nx + c12 * ny + c22 * nz;
    const len = Math.hypot(tx, ty, tz);
    if (len > 0) {
      const inv = 1 / len;
      nrm[o] = tx * inv;
      nrm[o + 1] = ty * inv;
      nrm[o + 2] = tz * inv;
    } else {
      nrm[o] = 0; nrm[o + 1] = 1; nrm[o + 2] = 0;
    }
  }

  const out = {
    positions: pos,
    normals: nrm,
    uvs,
    attributes,
    indices,
    bounds: computeBounds(pos),
    vertexCount: vc,
    indexCount: ic,
  };
  if (mesh.sourceTag) out.sourceTag = { ...mesh.sourceTag };
  if (mesh.gearMeta) out.gearMeta = { ...mesh.gearMeta };
  return out;
}
