// @gelatin/engine/geom/derivatives — Smooth normals, automatic geometric curvature & cavity AO,
// mesh merging, and exact cofactor-matrix baking.

import { computeBounds, warnOnce } from '../core/index.mjs';
import { validateOpts } from './util.mjs';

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
 * UVs for a mesh without any: pictures laid on from the six sides, like the paper of an unfolded box.
 * The front shows the picture upright from its left edge, the other sides carry on from there.
 * @param {Float32Array} positions
 * @param {Float32Array} normals
 * @param {{ size: number[], min: number[] }} bounds
 * @returns {Float32Array}
 */
export function computeTriplanarUVs(positions, normals, bounds) {
  const vCount = (positions.length / 3) | 0;
  const uvs = new Float32Array(vCount * 2);
  const invScale = 1 / (Math.max(...bounds.size) || 1);
  const [sx, sy, sz] = bounds.size;

  for (let v = 0; v < vCount; v++) {
    const p = v * 3;
    const x = positions[p] - bounds.min[0];
    const y = positions[p + 1] - bounds.min[1];
    const z = positions[p + 2] - bounds.min[2];
    const nx = normals[p], ny = normals[p + 1], nz = normals[p + 2];
    const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
    let s, t;
    if (ay >= ax && ay >= az) {
      s = x;
      t = ny < 0 ? sy + sz - z : z - sz;
    } else {
      if (ax >= az) s = nx < 0 ? z - sz : sx + sz - z;
      else s = nz < 0 ? sx + sz + sx - x : x;
      t = sy - y;
    }
    uvs[v * 2] = s * invScale;
    uvs[v * 2 + 1] = t * invScale;
  }
  return uvs;
}

/** Parts of a mesh that only some meshes have, with the type each is kept in. */
const EXTRAS = { uvs1: Float32Array, colors: Float32Array, joints: Uint16Array, weights: Float32Array };
const MESH_PARTS = new Set([
  'positions', 'normals', 'uvs', 'attributes', 'indices', ...Object.keys(EXTRAS), 'morphTargets', 'gearMeta', 'sourceTag',
  'computeDerivatives', 'allowEmpty', 'bounds', 'vertexCount', 'indexCount',
]);

/**
 * Make a complete MeshData from lists of numbers: checks them, and works out normals, UVs, shading
 * channels and bounds that are not given.
 */
export function buildMeshData(parts) {
  validateOpts('buildMeshData', parts, MESH_PARTS);
  const { positions, normals, uvs, attributes, indices, computeDerivatives = true, allowEmpty = false } = parts ?? {};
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
    if (idx.length % 3 !== 0) throw new RangeError(`buildMeshData: indices length (${idx.length}) must be a multiple of 3`);
    const bad = idx.findIndex((i) => i >= vertexCount);
    if (bad >= 0) throw new RangeError(`buildMeshData: indices[${bad}] is ${indices[bad]}, but the mesh has ${vertexCount} vertices`);
  } else {
    if (vertexCount % 3 !== 0) throw new RangeError(`buildMeshData: without indices every 3 vertices make a triangle, got ${vertexCount} vertices`);
    idx = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) idx[i] = i;
  }

  const checkList = (name, list, ...sizes) => {
    if (!list) return;
    if (!sizes.some((n) => list.length === vertexCount * n)) {
      throw new RangeError(`buildMeshData: ${name} must have ${sizes.join(' or ')} numbers for each of the ${vertexCount} vertices, got ${list.length}`);
    }
    const bad = list.findIndex((v) => !Number.isFinite(v));
    if (bad >= 0) throw new RangeError(`buildMeshData: ${name}[${bad}] is ${list[bad]}, not a finite number`);
  };
  checkList('normals', normals, 3);
  checkList('uvs', uvs, 2);
  checkList('attributes', attributes, 4);

  const nrm = normals
    ? (normals instanceof Float32Array ? normals : new Float32Array(normals))
    : computeNormals(pos, idx);

  // Unit normals
  for (let v = 0; v < vertexCount; v++) {
    const o = v * 3;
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
  for (const [name, List] of Object.entries(EXTRAS)) {
    if (!parts[name]) continue;
    checkList(name, parts[name], ...({ uvs1: [2], colors: [3, 4] }[name] ?? [4]));
    mesh[name] = parts[name] instanceof List ? parts[name] : new List(parts[name]);
  }
  for (const name of ['morphTargets', 'gearMeta', 'sourceTag']) if (parts[name]) mesh[name] = parts[name];
  return mesh;
}

const complete = (mesh) => (mesh.normals && mesh.uvs && mesh.attributes && mesh.indices ? mesh : buildMeshData(mesh));

/**
 * Join meshes into one. A second UV set, vertex colours and joints are kept when any of them has
 * them; morph targets are not.
 * @param {Array<object>} meshes
 */
export function mergeMeshes(meshes) {
  const valid = (meshes || []).filter((m) => m && m.positions && m.positions.length > 0).map(complete);
  const lists = { positions: 3, normals: 3, uvs: 2, attributes: 4 };
  if (valid.some((m) => m.uvs1)) lists.uvs1 = 2;
  if (valid.some((m) => m.colors)) lists.colors = valid.some((m) => m.colors?.length === (m.positions.length / 3) * 4) ? 4 : 3;
  if (valid.some((m) => m.joints)) lists.joints = lists.weights = 4;
  if (valid.some((m) => m.morphTargets?.length)) {
    warnOnce('mergeMeshes: a merged mesh has no morph targets, so they are dropped. Keep meshes that morph apart.');
  }
  if (valid.some((m) => (m.topology ?? 'triangle-list') !== 'triangle-list')) {
    throw new TypeError('mergeMeshes: only meshes made of triangles can be merged, not points or lines');
  }

  const vertexCount = valid.reduce((sum, m) => sum + m.positions.length / 3, 0);
  const out = { positions: null, normals: null, uvs: null, attributes: null, indices: new Uint32Array(valid.reduce((sum, m) => sum + m.indices.length, 0)) };
  for (const [name, size] of Object.entries(lists)) out[name] = new (EXTRAS[name] ?? Float32Array)(vertexCount * size);

  let first = 0, end = 0;
  for (const m of valid) {
    const count = m.positions.length / 3;
    for (const [name, size] of Object.entries(lists)) {
      // A mesh without its own: the first UV set, white, and the first joint
      const list = m[name] ?? (name === 'uvs1' ? m.uvs : null), from = list ? list.length / count : 0;
      if (from === size) out[name].set(list, first * size);
      else for (let v = 0; v < count; v++) for (let k = 0; k < size; k++) {
        out[name][(first + v) * size + k] = k < from ? list[v * from + k] : Number(name === 'colors' || (name === 'weights' && k === 0));
      }
    }
    for (let i = 0; i < m.indices.length; i++) out.indices[end++] = m.indices[i] + first;
    first += count;
  }
  return { ...out, bounds: computeBounds(out.positions), vertexCount, indexCount: end };
}

const lengthAt = (list, o) => Math.hypot(list[o], list[o + 1], list[o + 2]);

/** Add every vector of `list`, turned by the 3x3 matrix `a`, to `out`. */
function addTurned(a, list, out, stride = 3) {
  for (let o = 0; o < list.length; o += stride) {
    const x = list[o], y = list[o + 1], z = list[o + 2];
    for (let k = 0; k < 3; k++) out[o + k] += a[k] * x + a[3 + k] * y + a[6 + k] * z;
  }
  return out;
}

/** A copy of a mesh, moved, turned and scaled by a column-major 4x4 matrix such as `mat4.fromTRS()` makes. */
export function transformMesh(mesh, matrix) {
  if (matrix?.length !== 16 || !matrix.every(Number.isFinite)) {
    throw new TypeError(`transformMesh(mesh, matrix): matrix must be 16 finite numbers, as made by mat4.fromTRS(), got ${matrix?.length === 16 ? Array.from(matrix) : JSON.stringify(matrix)}`);
  }
  const { positions, normals, indices, tangents, ...rest } = complete(mesh);
  const m = matrix, vc = positions.length / 3;
  const linear = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];
  // Cofactors of `linear`: they turn normals, also when an axis is stretched or flat
  const det = m[0] * (m[5] * m[10] - m[6] * m[9]) + m[1] * (m[6] * m[8] - m[4] * m[10]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
  const side = det < 0 ? -1 : 1; // a mirrored mesh keeps its outside
  const cofactor = [
    m[5] * m[10] - m[6] * m[9], m[6] * m[8] - m[4] * m[10], m[4] * m[9] - m[5] * m[8],
    m[9] * m[2] - m[10] * m[1], m[10] * m[0] - m[8] * m[2], m[8] * m[1] - m[9] * m[0],
    m[1] * m[6] - m[2] * m[5], m[2] * m[4] - m[0] * m[6], m[0] * m[5] - m[1] * m[4],
  ].map((v) => v * side);

  // Everything is copied, so the two meshes share nothing
  const out = { positions: new Float32Array(vc * 3), normals: new Float32Array(vc * 3), indices: new Uint32Array(indices), ...structuredClone(rest) };
  if (side < 0 && (mesh.topology ?? 'triangle-list') === 'triangle-list') {
    for (let i = 1; i < indices.length; i += 3) [out.indices[i], out.indices[i + 1]] = [indices[i + 1], indices[i]];
  }
  for (let o = 0; o < vc * 3; o += 3) for (let k = 0; k < 3; k++) out.positions[o + k] = m[12 + k];
  addTurned(linear, positions, out.positions);
  addTurned(cofactor, normals, out.normals);
  // Moves of a point are turned and stretched, not shifted; moves of a normal shrink with the normal
  for (const t of out.morphTargets ?? []) {
    if (t.positions) t.positions = addTurned(linear, t.positions, new Float32Array(vc * 3));
    if (t.tangents) t.tangents = addTurned(linear, t.tangents, new Float32Array(vc * 3));
    if (t.normals) t.normals = addTurned(cofactor, t.normals, new Float32Array(vc * 3)).map((d, i) => d / (lengthAt(out.normals, i - (i % 3)) || 1));
  }
  for (let o = 0; o < vc * 3; o += 3) {
    const l = lengthAt(out.normals, o);
    if (l > 0) for (let k = 0; k < 3; k++) out.normals[o + k] /= l;
    else out.normals[o + 1] = 1;
  }
  if (tangents) {
    out.tangents = addTurned(linear, tangents, new Float32Array(vc * 4), 4);
    for (let o = 0; o < vc * 4; o += 4) {
      const l = lengthAt(out.tangents, o) || 1;
      for (let k = 0; k < 3; k++) out.tangents[o + k] /= l;
      out.tangents[o + 3] = tangents[o + 3] * side;
    }
  }
  out.bounds = computeBounds(out.positions);
  return out;
}
