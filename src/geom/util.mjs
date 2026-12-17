import { computeBounds, didYouMean } from '../core/index.mjs';

/**
 * Throw when `opts` is not an options object, has a key the function does not know, a number that
 * is not finite (only the `limits` may be infinite), or a word that is not among the `choices` of
 * that option.
 */
export function validateOpts(fnName, opts, allowed, choices = {}, limits = []) {
  if (opts === undefined || opts === null) return;
  if (typeof opts !== 'object' || Array.isArray(opts)) {
    throw new TypeError(`${fnName}: options must be one object such as { ${[...allowed].slice(0, 2).join(', ')} }, got ${JSON.stringify(opts) ?? typeof opts}`);
  }
  for (const k of Object.keys(opts)) {
    if (typeof opts[k] === 'number' && !Number.isFinite(opts[k]) && (Number.isNaN(opts[k]) || !limits.includes(k))) throw new RangeError(`${fnName}: ${k} must be a finite number, got ${opts[k]}`);
    if (choices[k] && opts[k] != null && !choices[k].includes(opts[k])) {
      throw new RangeError(`${fnName}: ${k} must be ${choices[k].map((c) => `'${c}'`).join(' or ')}, got ${JSON.stringify(opts[k])}`);
    }
    if (allowed.has(k)) continue;
    throw new TypeError(`${fnName}: unknown option "${k}".${didYouMean(k, allowed)} Valid options: ${[...allowed].join(', ')}`);
  }
}

const MAX_VERTICES = 4194304; // about 8 million triangles, and seconds of work
export const MAX_OUTLINE = 65536; // filling an outline takes time with the square of its points

/** Throw when the named settings ask for more `what` than a page can make without freezing: mostly a typo. */
export function checkAmount(fnName, settings, amount, limit = MAX_VERTICES, what = 'vertices') {
  if (amount <= limit) return;
  const given = Object.entries(settings).map(([k, v]) => `${k} ${v}`).join(' and ');
  throw new RangeError(`${fnName}: ${given} would make about ${amount} ${what}, and the limit is ${limit}. Use less detail, or split the shape into several meshes.`);
}

/**
 * Spatial vertex welding using open-addressing integer hashing (zero string keys / Map allocs).
 * Centers coordinates before quantization so far-from-origin coordinates never overflow Int32.
 */
export function weldVertices(positions, tolScale = 2e-5, absEps = null) {
  const vCount = (positions.length / 3) | 0;
  const bounds = computeBounds(positions);
  const scale = Math.max(bounds.radius, 1e-4);
  const eps = absEps != null ? absEps : Math.max(scale * tolScale, 1e-7);
  const eps2 = eps * eps;
  const invCell = eps > 0 ? 1 / eps : 1e7;
  const cx = bounds.center[0], cy = bounds.center[1], cz = bounds.center[2];

  let cap = 16;
  while (cap < vCount * 2) cap <<= 1;
  const mask = cap - 1;
  const head = new Int32Array(cap).fill(-1);
  const next = new Int32Array(vCount);
  const wQx = new Int32Array(vCount);
  const wQy = new Int32Array(vCount);
  const wQz = new Int32Array(vCount);
  const wPos = new Float64Array(vCount * 3);
  const vToWeld = new Int32Array(vCount);
  let wCount = 0;

  const findInCell = (qx, qy, qz, x, y, z) => {
    const h = (Math.imul(qx, 73856093) ^ Math.imul(qy, 19349663) ^ Math.imul(qz, 83492791)) & mask;
    for (let wid = head[h]; wid >= 0; wid = next[wid]) {
      if (wQx[wid] !== qx || wQy[wid] !== qy || wQz[wid] !== qz) continue;
      const o = wid * 3;
      const dx = wPos[o] - x, dy = wPos[o + 1] - y, dz = wPos[o + 2] - z;
      if (dx * dx + dy * dy + dz * dz <= eps2) return wid;
    }
    return -1;
  };

  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const x = positions[o], y = positions[o + 1], z = positions[o + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      vToWeld[v] = -1;
      continue;
    }
    const gx = Math.floor((x - cx) * invCell) | 0;
    const gy = Math.floor((y - cy) * invCell) | 0;
    const gz = Math.floor((z - cz) * invCell) | 0;
    let wid = findInCell(gx, gy, gz, x, y, z);
    if (wid < 0 && eps > 0) {
      for (let dz = -1; dz <= 1 && wid < 0; dz++) {
        for (let dy = -1; dy <= 1 && wid < 0; dy++) {
          for (let dx = -1; dx <= 1 && wid < 0; dx++) {
            if (dx === 0 && dy === 0 && dz === 0) continue;
            wid = findInCell((gx + dx) | 0, (gy + dy) | 0, (gz + dz) | 0, x, y, z);
          }
        }
      }
    }
    if (wid < 0) {
      const h = (Math.imul(gx, 73856093) ^ Math.imul(gy, 19349663) ^ Math.imul(gz, 83492791)) & mask;
      wid = wCount++;
      wQx[wid] = gx; wQy[wid] = gy; wQz[wid] = gz;
      wPos[wid * 3] = x; wPos[wid * 3 + 1] = y; wPos[wid * 3 + 2] = z;
      next[wid] = head[h];
      head[h] = wid;
    }
    vToWeld[v] = wid;
  }
  return { vToWeld, wPos, wCount, bounds };
}

const VALIDATE_OPTS = new Set(['requireWatertight', 'allowDegenerate', 'tolerance', 'weldPositions', 'weldEps']);

/**
 * Inspect a MeshData for NaNs/non-finite numbers, out-of-range indices, degenerate zero-area triangles,
 * inverted normals, non-manifold edges, open border edges, and duplicate/unreferenced vertices.
 */
export function validate(mesh, opts) {
  validateOpts('validate', opts, VALIDATE_OPTS);
  const { requireWatertight = false, allowDegenerate = false, tolerance = 2e-5, weldPositions = true, weldEps } = opts ?? {};
  if (weldEps !== undefined && weldEps < 0) throw new RangeError(`validate: weldEps must be >= 0, got ${weldEps}`);
  const errors = [];
  const warnings = [];
  const stats = {
    vertexCount: 0,
    triangleCount: 0,
    degenerateTriangles: 0,
    invertedNormals: 0,
    nonManifoldEdges: 0,
    openBorderEdges: 0,
    nanCount: 0,
    isWatertight: false,
    unreferencedVertices: 0,
    duplicateVertices: 0,
  };

  if (!mesh || !mesh.positions || typeof mesh.positions.length !== 'number') {
    errors.push('validate: mesh must have a numeric positions array');
    return { valid: false, errors, warnings, stats };
  }

  const { positions: P, normals: N, uvs: UV, attributes: A, indices: I } = mesh;
  if (P.length % 3 !== 0) errors.push(`validate: positions length (${P.length}) is not a multiple of 3`);
  const vCount = (P.length / 3) | 0;
  stats.vertexCount = vCount;

  const countNonFinite = (arr, name) => {
    if (!arr) return;
    let bad = 0;
    for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) bad++;
    if (bad > 0) {
      stats.nanCount += bad;
      errors.push(`validate: ${name} has ${bad} non-finite value(s)`);
    }
  };
  countNonFinite(P, 'positions');
  countNonFinite(N, 'normals');
  countNonFinite(UV, 'uvs');
  countNonFinite(A, 'attributes');

  const hasIdx = I != null;
  const iLen = hasIdx ? I.length : vCount;
  if (iLen % 3 !== 0) errors.push(`validate: indices length (${iLen}) is not a multiple of 3`);
  const tCount = (iLen / 3) | 0;
  stats.triangleCount = tCount;

  if (vCount === 0 || tCount === 0) {
    errors.push('validate: mesh has no triangles');
    return { valid: false, errors, warnings, stats };
  }

  const { vToWeld, bounds } = weldVertices(P, tolerance, weldEps);
  const scale = Math.max(bounds.radius, 1e-4);
  const areaEps = (scale * 1e-7) ** 2;
  const referenced = new Uint8Array(vCount);

  let eCap = 16;
  while (eCap < tCount * 6) eCap <<= 1;
  const eMask = eCap - 1;
  const maxE = Math.max(1, tCount * 3);
  const eHead = new Int32Array(eCap).fill(-1);
  const eLo = new Int32Array(maxE);
  const eHi = new Int32Array(maxE);
  const eNext = new Int32Array(maxE);
  const eFwd = new Uint8Array(maxE);
  const eRev = new Uint8Array(maxE);
  let numEdges = 0;

  let outOfRange = 0;
  const addEdge = (a, b) => {
    const fwd = a < b;
    const lo = fwd ? a : b;
    const hi = fwd ? b : a;
    const eh = (Math.imul(lo, 73856093) ^ Math.imul(hi, 19349663)) & eMask;
    let eid = eHead[eh];
    while (eid >= 0 && (eLo[eid] !== lo || eHi[eid] !== hi)) eid = eNext[eid];
    if (eid < 0) {
      eid = numEdges++;
      eLo[eid] = lo; eHi[eid] = hi;
      eNext[eid] = eHead[eh]; eHead[eh] = eid;
    }
    if (fwd) { if (eFwd[eid] < 255) eFwd[eid]++; }
    else if (eRev[eid] < 255) eRev[eid]++;
  };

  for (let t = 0; t < tCount; t++) {
    const o = t * 3;
    const i0 = hasIdx ? I[o] : o;
    const i1 = hasIdx ? I[o + 1] : o + 1;
    const i2 = hasIdx ? I[o + 2] : o + 2;
    if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= vCount || i1 >= vCount || i2 >= vCount || !Number.isInteger(i0) || !Number.isInteger(i1) || !Number.isInteger(i2)) {
      outOfRange++;
      continue;
    }
    referenced[i0] = referenced[i1] = referenced[i2] = 1;
    const w0 = vToWeld[i0], w1 = vToWeld[i1], w2 = vToWeld[i2];
    if (w0 < 0 || w1 < 0 || w2 < 0) continue;

    const p0 = i0 * 3, p1 = i1 * 3, p2 = i2 * 3;
    const e1x = P[p1] - P[p0], e1y = P[p1 + 1] - P[p0 + 1], e1z = P[p1 + 2] - P[p0 + 2];
    const e2x = P[p2] - P[p0], e2y = P[p2 + 1] - P[p0 + 1], e2z = P[p2 + 2] - P[p0 + 2];
    const fnx = e1y * e2z - e1z * e2y;
    const fny = e1z * e2x - e1x * e2z;
    const fnz = e1x * e2y - e1y * e2x;
    const fLen = Math.hypot(fnx, fny, fnz);

    const e0 = weldPositions ? w0 : i0;
    const e1 = weldPositions ? w1 : i1;
    const e2 = weldPositions ? w2 : i2;
    if (e0 === e1 || e1 === e2 || e2 === e0 || !(fLen > areaEps)) {
      stats.degenerateTriangles++;
      continue;
    }

    if (N && N.length >= vCount * 3) {
      const inv = 1 / fLen;
      const ux = fnx * inv, uy = fny * inv, uz = fnz * inv;
      const d0 = ux * N[p0] + uy * N[p0 + 1] + uz * N[p0 + 2];
      const d1 = ux * N[p1] + uy * N[p1 + 1] + uz * N[p1 + 2];
      const d2 = ux * N[p2] + uy * N[p2 + 1] + uz * N[p2 + 2];
      if (d0 < -0.05 || d1 < -0.05 || d2 < -0.05) stats.invertedNormals++;
    }

    addEdge(e0, e1);
    addEdge(e1, e2);
    addEdge(e2, e0);
  }

  for (let eid = 0; eid < numEdges; eid++) {
    const f = eFwd[eid], r = eRev[eid];
    if (f > 1 || r > 1 || f + r > 2) stats.nonManifoldEdges++;
    else if (f + r === 1) stats.openBorderEdges++;
  }

  // Count unreferenced & exact duplicate vertices (same welded pos, normal, uv)
  const dupSeen = new Map();
  for (let v = 0; v < vCount; v++) {
    if (!referenced[v]) stats.unreferencedVertices++;
    const w = vToWeld[v];
    if (w < 0) continue;
    let key = `${w}`;
    if (N && N.length >= (v + 1) * 3) key += `:${Math.round(N[v * 3] * 1e3)},${Math.round(N[v * 3 + 1] * 1e3)},${Math.round(N[v * 3 + 2] * 1e3)}`;
    if (UV && UV.length >= (v + 1) * 2) key += `:${Math.round(UV[v * 2] * 1e3)},${Math.round(UV[v * 2 + 1] * 1e3)}`;
    if (dupSeen.has(key)) stats.duplicateVertices++;
    else dupSeen.set(key, 1);
  }

  stats.isWatertight = tCount > 0 && stats.openBorderEdges === 0 && stats.nonManifoldEdges === 0 && stats.degenerateTriangles === 0 && outOfRange === 0;

  if (outOfRange > 0) errors.push(`validate: ${outOfRange} triangle(s) contain out-of-range vertex indices`);
  if (!allowDegenerate && stats.degenerateTriangles > 0) errors.push(`validate: ${stats.degenerateTriangles} degenerate zero-area triangle(s)`);
  if (stats.invertedNormals > 0) errors.push(`validate: ${stats.invertedNormals} triangle(s) disagree with vertex normal orientation`);
  if (stats.nonManifoldEdges > 0) errors.push(`validate: ${stats.nonManifoldEdges} non-manifold edge(s)`);
  if (requireWatertight && !stats.isWatertight) errors.push(`validate: mesh is not watertight (${stats.openBorderEdges} open border edges)`);
  else if (stats.openBorderEdges > 0) warnings.push(`validate: ${stats.openBorderEdges} open border edge(s)`);
  if (stats.unreferencedVertices > 0) warnings.push(`validate: ${stats.unreferencedVertices} unreferenced vertex/vertices`);
  if (stats.duplicateVertices > 0) warnings.push(`validate: ${stats.duplicateVertices} exact duplicate vertex/vertices`);

  return { valid: errors.length === 0, errors, warnings, stats };
}
