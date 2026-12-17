// @gelatin/engine/geom/hull — 3D Quickhull with coplanar face merging &
// 3D Voronoi half-space fracture with CDT-capped watertight shards.

import { computeBounds, createPRNG } from '../core/index.mjs';
import { buildMeshData, computeNormals } from './derivatives.mjs';
import { imageAxes } from './parametric.mjs';
import { boundsOf2D, pointInPolygon, polygonArea, triangulateContours } from './polygon.mjs';
import { MeshBuilder } from './builder.mjs';
import { validateOpts } from './util.mjs';

function parsePoints3D(points, fnName) {
  const out = [];
  if (ArrayBuffer.isView(points)) {
    if (points.length % 3 !== 0) throw new RangeError(`${fnName}: flat coordinate array length must be a multiple of 3`);
    for (let i = 0; i < points.length; i += 3) {
      const x = points[i], y = points[i + 1], z = points[i + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        throw new RangeError(`${fnName}: non-finite coordinate at ${i}`);
      }
      out.push([x, y, z]);
    }
    return out;
  }
  if (!Array.isArray(points)) throw new TypeError(`${fnName}: points must be an array of 3D points or Float32Array`);
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const x = Number(Array.isArray(p) || ArrayBuffer.isView(p) ? p[0] : p?.x);
    const y = Number(Array.isArray(p) || ArrayBuffer.isView(p) ? p[1] : p?.y);
    const z = Number(Array.isArray(p) || ArrayBuffer.isView(p) ? p[2] : p?.z);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new RangeError(`${fnName}: invalid 3D point at index ${i}`);
    }
    out.push([x, y, z]);
  }
  return out;
}

const HULL_OPTS = new Set(['mergeCoplanar', 'uvMode', 'computeDerivatives']);

/**
 * Compute a watertight faceted 3D convex hull solid (Quickhull, Barber et al. 1996)
 * with coplanar face merging, outward CCW winding, and upright face UVs.
 */
export function convexHull3D(points, opts = {}) {
  validateOpts('convexHull3D', opts, HULL_OPTS, { uvMode: ['unit', 'metric'] });
  const { mergeCoplanar = true, uvMode = 'unit', computeDerivatives = false } = opts ?? {};
  const raw = parsePoints3D(points, 'convexHull3D');
  if (raw.length < 4) throw new RangeError('convexHull3D requires at least 4 non-coplanar points');

  // Bounding scale and deduplication
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const p of raw) {
    if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
    if (p[2] < minZ) minZ = p[2]; if (p[2] > maxZ) maxZ = p[2];
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
  if (!(diag > 1e-12)) throw new RangeError('convexHull3D: all input points coincide');
  const eps = diag * 1e-7;
  const invQ = 1 / (eps * 0.5);
  const cx0 = (minX + maxX) * 0.5, cy0 = (minY + maxY) * 0.5, cz0 = (minZ + maxZ) * 0.5;
  const seen = new Set();
  const pts = [];
  for (const p of raw) {
    const k = `${Math.round((p[0] - cx0) * invQ)},${Math.round((p[1] - cy0) * invQ)},${Math.round((p[2] - cz0) * invQ)}`;
    if (!seen.has(k)) { seen.add(k); pts.push(p); }
  }
  const n = pts.length;
  if (n < 4) throw new RangeError('convexHull3D requires at least 4 distinct non-coplanar points');

  // 1. Find initial simplex (tetrahedron) from 6 extreme points
  const ext = [0, 0, 0, 0, 0, 0];
  for (let i = 1; i < n; i++) {
    if (pts[i][0] < pts[ext[0]][0]) ext[0] = i;
    if (pts[i][0] > pts[ext[1]][0]) ext[1] = i;
    if (pts[i][1] < pts[ext[2]][1]) ext[2] = i;
    if (pts[i][1] > pts[ext[3]][1]) ext[3] = i;
    if (pts[i][2] < pts[ext[4]][2]) ext[4] = i;
    if (pts[i][2] > pts[ext[5]][2]) ext[5] = i;
  }
  let p0 = ext[0], p1 = ext[1], bestD2 = -1;
  for (let i = 0; i < 6; i++) {
    for (let j = i + 1; j < 6; j++) {
      const a = pts[ext[i]], b = pts[ext[j]];
      const d2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2;
      if (d2 > bestD2) { bestD2 = d2; p0 = ext[i]; p1 = ext[j]; }
    }
  }
  const ab = [pts[p1][0] - pts[p0][0], pts[p1][1] - pts[p0][1], pts[p1][2] - pts[p0][2]];
  let p2 = -1, bestArea2 = -1;
  for (let i = 0; i < n; i++) {
    if (i === p0 || i === p1) continue;
    const ap = [pts[i][0] - pts[p0][0], pts[i][1] - pts[p0][1], pts[i][2] - pts[p0][2]];
    const cx = ab[1] * ap[2] - ab[2] * ap[1], cy = ab[2] * ap[0] - ab[0] * ap[2], cz = ab[0] * ap[1] - ab[1] * ap[0];
    const a2 = cx * cx + cy * cy + cz * cz;
    if (a2 > bestArea2) { bestArea2 = a2; p2 = i; }
  }
  if (p2 < 0 || Math.sqrt(bestArea2) <= eps * diag) {
    throw new RangeError('convexHull3D: input points are collinear');
  }
  const ac = [pts[p2][0] - pts[p0][0], pts[p2][1] - pts[p0][1], pts[p2][2] - pts[p0][2]];
  let n0x = ab[1] * ac[2] - ab[2] * ac[1], n0y = ab[2] * ac[0] - ab[0] * ac[2], n0z = ab[0] * ac[1] - ab[1] * ac[0];
  const n0l = Math.hypot(n0x, n0y, n0z);
  n0x /= n0l; n0y /= n0l; n0z /= n0l;

  let p3 = -1, bestDist = 0;
  for (let i = 0; i < n; i++) {
    if (i === p0 || i === p1 || i === p2) continue;
    const d = Math.abs((pts[i][0] - pts[p0][0]) * n0x + (pts[i][1] - pts[p0][1]) * n0y + (pts[i][2] - pts[p0][2]) * n0z);
    if (d > bestDist) { bestDist = d; p3 = i; }
  }
  if (p3 < 0 || bestDist <= eps) {
    throw new RangeError('convexHull3D: input points are coplanar');
  }

  // Strictly interior centroid (invariant across all Quickhull expansions)
  const center = [
    (pts[p0][0] + pts[p1][0] + pts[p2][0] + pts[p3][0]) * 0.25,
    (pts[p0][1] + pts[p1][1] + pts[p2][1] + pts[p3][1]) * 0.25,
    (pts[p0][2] + pts[p1][2] + pts[p2][2] + pts[p3][2]) * 0.25,
  ];

  const makeFace = (a, b, c) => {
    const pa = pts[a], pb = pts[b], pc = pts[c];
    let nx = (pb[1] - pa[1]) * (pc[2] - pa[2]) - (pb[2] - pa[2]) * (pc[1] - pa[1]);
    let ny = (pb[2] - pa[2]) * (pc[0] - pa[0]) - (pb[0] - pa[0]) * (pc[2] - pa[2]);
    let nz = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
    if (nx * (center[0] - pa[0]) + ny * (center[1] - pa[1]) + nz * (center[2] - pa[2]) > 0) {
      const tmp = b; b = c; c = tmp;
      nx = -nx; ny = -ny; nz = -nz;
    }
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    return { a, b, c, nx, ny, nz, d: -(nx * pa[0] + ny * pa[1] + nz * pa[2]), alive: true, outside: [], farPt: -1, farDist: 0 };
  };

  const sd = (f, pid) => {
    const p = pts[pid];
    return f.nx * p[0] + f.ny * p[1] + f.nz * p[2] + f.d;
  };

  const assignPoints = (pids, candidateFaces) => {
    for (const pid of pids) {
      let bestF = null, bestS = eps;
      for (const f of candidateFaces) {
        if (!f.alive) continue;
        const s = sd(f, pid);
        if (s > bestS) { bestS = s; bestF = f; }
      }
      if (bestF) {
        bestF.outside.push(pid);
        if (bestS > bestF.farDist) { bestF.farDist = bestS; bestF.farPt = pid; }
      }
    }
  };

  const faces = [
    makeFace(p0, p1, p2),
    makeFace(p0, p3, p1),
    makeFace(p1, p3, p2),
    makeFace(p2, p3, p0),
  ];
  const initialRest = [];
  for (let i = 0; i < n; i++) if (i !== p0 && i !== p1 && i !== p2 && i !== p3) initialRest.push(i);
  assignPoints(initialRest, faces);

  const eKey = (u, v) => u * n + v;

  // 2. Quickhull expansion loop
  let guard = 0;
  const maxIter = n * 4 + 64;
  while (guard++ < maxIter) {
    let seed = null;
    for (const f of faces) {
      if (f.alive && f.outside.length > 0 && (!seed || f.farDist > seed.farDist)) seed = f;
    }
    if (!seed) break;
    const eye = seed.farPt;
    const pe = pts[eye];

    // Map directed half-edge (u -> v) to alive face for horizon queries
    const halfEdgeFace = new Map();
    const visible = new Set();
    for (const f of faces) {
      if (!f.alive) continue;
      halfEdgeFace.set(eKey(f.a, f.b), f);
      halfEdgeFace.set(eKey(f.b, f.c), f);
      halfEdgeFace.set(eKey(f.c, f.a), f);
      if (sd(f, eye) > eps) visible.add(f);
    }
    visible.add(seed);

    // Expand visible set until every horizon cone face (u, v, eye) is strictly outward & non-degenerate
    let horizon = [];
    let expanding = true;
    while (expanding) {
      expanding = false;
      horizon = [];
      for (const f of visible) {
        const edges = [[f.a, f.b], [f.b, f.c], [f.c, f.a]];
        for (const [u, v] of edges) {
          const twin = halfEdgeFace.get(eKey(v, u));
          if (!twin || visible.has(twin)) continue;
          const pu = pts[u], pv = pts[v];
          const e1x = pv[0] - pu[0], e1y = pv[1] - pu[1], e1z = pv[2] - pu[2];
          const e2x = pe[0] - pu[0], e2y = pe[1] - pu[1], e2z = pe[2] - pu[2];
          const fnx = e1y * e2z - e1z * e2y;
          const fny = e1z * e2x - e1x * e2z;
          const fnz = e1x * e2y - e1y * e2x;
          const fl = Math.hypot(fnx, fny, fnz);
          const toCenter = fnx * (center[0] - pu[0]) + fny * (center[1] - pu[1]) + fnz * (center[2] - pu[2]);
          if (fl <= eps * diag * 0.1 || toCenter >= -eps * fl) {
            visible.add(twin);
            expanding = true;
          } else {
            horizon.push([u, v]);
          }
        }
      }
    }

    const orphans = [];
    for (const f of visible) {
      f.alive = false;
      for (const pid of f.outside) if (pid !== eye) orphans.push(pid);
      f.outside.length = 0;
    }

    const created = [];
    for (const [u, v] of horizon) {
      const nf = makeFace(u, v, eye);
      faces.push(nf);
      created.push(nf);
    }
    assignPoints(orphans, created);
  }

  const aliveFaces = faces.filter((f) => f.alive);

  // 3. Optional coplanar face merging (clean polygonal facets with zero T-junctions)
  let polygons;
  if (mergeCoplanar) {
    const fCount = aliveFaces.length;
    const edgeOwner = new Map();
    for (let i = 0; i < fCount; i++) {
      const f = aliveFaces[i];
      edgeOwner.set(eKey(f.a, f.b), i);
      edgeOwner.set(eKey(f.b, f.c), i);
      edgeOwner.set(eKey(f.c, f.a), i);
    }
    const visited = new Uint8Array(fCount);
    const clusters = [];
    for (let i = 0; i < fCount; i++) {
      if (visited[i]) continue;
      const seed = aliveFaces[i];
      const queue = [i];
      visited[i] = 1;
      for (let q = 0; q < queue.length; q++) {
        const fi = aliveFaces[queue[q]];
        for (const [u, v] of [[fi.a, fi.b], [fi.b, fi.c], [fi.c, fi.a]]) {
          const nb = edgeOwner.get(eKey(v, u));
          if (nb === undefined || visited[nb]) continue;
          const fn = aliveFaces[nb];
          if (fn.nx * seed.nx + fn.ny * seed.ny + fn.nz * seed.nz > 1 - 1e-6) {
            visited[nb] = 1;
            queue.push(nb);
          }
        }
      }
      clusters.push(queue);
    }

    // Extract boundary ring per cluster and count cluster incidence per vertex
    const vertClusterCount = new Int32Array(n);
    const clusterPolys = clusters.map((tris) => {
      const f0 = aliveFaces[tris[0]];
      const normal = [f0.nx, f0.ny, f0.nz];
      if (tris.length === 1) {
        const ring = [f0.a, f0.b, f0.c];
        for (const v of ring) vertClusterCount[v]++;
        return { ring, normal };
      }
      const edgeSet = new Set();
      for (const idx of tris) {
        const f = aliveFaces[idx];
        for (const [u, v] of [[f.a, f.b], [f.b, f.c], [f.c, f.a]]) {
          if (edgeSet.has(eKey(v, u))) edgeSet.delete(eKey(v, u));
          else edgeSet.add(eKey(u, v));
        }
      }
      const nextV = new Map();
      let start = -1;
      for (const ek of edgeSet) {
        const u = Math.floor(ek / n), v = ek - u * n;
        nextV.set(u, v);
        if (start < 0) start = u;
      }
      const ring = [];
      let cur = start;
      for (let s = 0; s < edgeSet.size && cur !== undefined; s++) {
        ring.push(cur);
        cur = nextV.get(cur);
        if (cur === start) break;
      }
      for (const v of ring) vertClusterCount[v]++;
      return { ring, normal };
    });

    // Drop collinear vertices along straight edges shared by only 2 clusters (keeps 0 T-junctions)
    polygons = clusterPolys.map(({ ring, normal }) => {
      if (ring.length <= 3) return { ring, normal };
      const kept = [];
      for (let i = 0; i < ring.length; i++) {
        const v = ring[i];
        if (vertClusterCount[v] >= 3) { kept.push(v); continue; }
        const a = pts[ring[(i - 1 + ring.length) % ring.length]];
        const b = pts[v];
        const c = pts[ring[(i + 1) % ring.length]];
        const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
        const e2x = c[0] - b[0], e2y = c[1] - b[1], e2z = c[2] - b[2];
        const l1 = Math.hypot(e1x, e1y, e1z) || 1, l2 = Math.hypot(e2x, e2y, e2z) || 1;
        const dot = (e1x * e2x + e1y * e2y + e1z * e2z) / (l1 * l2);
        if (dot < 1 - 1e-6) kept.push(v);
      }
      return { ring: kept.length >= 3 ? kept : ring, normal };
    });
  } else {
    polygons = aliveFaces.map((f) => ({ ring: [f.a, f.b, f.c], normal: [f.nx, f.ny, f.nz] }));
  }

  // 4. Emit faceted watertight mesh via MeshBuilder
  const metric = uvMode === 'metric';
  const mb = new MeshBuilder(polygons.length * 4, polygons.length * 6);
  for (const { ring, normal } of polygons) {
    if (ring.length < 3) continue;
    const { right, up } = imageAxes(normal);
    const p0 = pts[ring[0]];
    const proj = ring.map((vid) => {
      const p = pts[vid];
      const dx = p[0] - p0[0], dy = p[1] - p0[1], dz = p[2] - p0[2];
      return [dx * right[0] + dy * right[1] + dz * right[2], dx * up[0] + dy * up[1] + dz * up[2]];
    });
    const { minX: u0, maxX: u1, minY: v0, maxY: v1 } = boundsOf2D(proj);
    const du = Math.max(u1 - u0, 1e-9), dv = Math.max(v1 - v0, 1e-9);
    const base = mb.vertexCount;
    for (let i = 0; i < ring.length; i++) {
      const p = pts[ring[i]];
      const u = metric ? proj[i][0] - u0 : (proj[i][0] - u0) / du;
      const v = metric ? v1 - proj[i][1] : (v1 - proj[i][1]) / dv;
      mb.addVertex(p[0], p[1], p[2], normal[0], normal[1], normal[2], u, v, 0.45, 1.0, 0.0, 1.0);
    }
    for (let k = 1; k + 1 < ring.length; k++) {
      mb.addTriangle(base, base + k, base + k + 1);
    }
  }

  return mb.build({ computeDerivatives });
}

// ============================================================================
// VORONOI HALF-SPACE FRACTURE (Sutherland-Hodgman 3D Plane Clipping + CDT Caps)
// ============================================================================
function canonicalIntersect(a, b, da, db) {
  // Always interpolate from lexicographically smaller endpoint so shared edges match bit-for-bit
  const swap = a[0] > b[0] || (a[0] === b[0] && (a[1] > b[1] || (a[1] === b[1] && a[2] > b[2])));
  const p0 = swap ? b : a, p1 = swap ? a : b;
  const d0 = swap ? db : da, d1 = swap ? da : db;
  const t = d0 / (d0 - d1);
  return [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, p0[2] + (p1[2] - p0[2]) * t];
}

function triBounds(tris) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const t of tris) {
    for (let k = 0; k < 3; k++) {
      const p = t[k];
      if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
      if (p[2] < minZ) minZ = p[2]; if (p[2] > maxZ) maxZ = p[2];
    }
  }
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

/** Clip closed triangle list to half-space `(x - planePt) . N <= 0` and cap the cut face with CDT. */
function clipTrianglesByPlane(tris, planePt, N, eps) {
  const [px, py, pz] = planePt;
  const [nx, ny, nz] = N;
  const kept = [];
  const sd = (p) => {
    const d = (p[0] - px) * nx + (p[1] - py) * ny + (p[2] - pz) * nz;
    return Math.abs(d) <= eps ? 0 : d;
  };
  const area2Ok = (a, b, c) => {
    const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
    const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
    const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
    return cx * cx + cy * cy + cz * cz > (eps * eps) * 1e-4;
  };

  let anyClipped = false;
  for (let i = 0; i < tris.length; i++) {
    const [a, b, c] = tris[i];
    const da = sd(a), db = sd(b), dc = sd(c);
    if (da >= 0 && db >= 0 && dc >= 0) {
      if (da === 0 && db === 0 && dc === 0) {
        // Coplanar triangle: keep only if facing opposite to cut normal (-N)
        const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
        const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
        const fnDot = (e1y * e2z - e1z * e2y) * nx + (e1z * e2x - e1x * e2z) * ny + (e1x * e2y - e1y * e2x) * nz;
        if (fnDot < 0) kept.push([a, b, c]);
        else anyClipped = true;
      } else {
        anyClipped = true;
      }
      continue;
    }
    if (da <= 0 && db <= 0 && dc <= 0) {
      kept.push([a, b, c]);
      continue;
    }
    anyClipped = true;
    const vtx = [a, b, c], dist = [da, db, dc];
    const poly = [];
    for (let k = 0; k < 3; k++) {
      const p0 = vtx[k], p1 = vtx[(k + 1) % 3];
      const d0 = dist[k], d1 = dist[(k + 1) % 3];
      if (d0 <= 0) poly.push(p0);
      if ((d0 < 0 && d1 > 0) || (d0 > 0 && d1 < 0)) {
        poly.push(canonicalIntersect(p0, p1, d0, d1));
      }
    }
    // Deduplicate adjacent tiny vertices
    const clean = [];
    for (const p of poly) {
      const prev = clean[clean.length - 1];
      if (!prev || Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]) > eps) clean.push(p);
    }
    if (clean.length > 1) {
      const f = clean[0], l = clean[clean.length - 1];
      if (Math.hypot(f[0] - l[0], f[1] - l[1], f[2] - l[2]) <= eps) clean.pop();
    }
    if (clean.length >= 3 && area2Ok(clean[0], clean[1], clean[2])) kept.push([clean[0], clean[1], clean[2]]);
    if (clean.length === 4 && area2Ok(clean[0], clean[2], clean[3])) kept.push([clean[0], clean[2], clean[3]]);
  }

  if (!anyClipped || kept.length === 0) return kept;

  // Extract unmatched directed edges on the cut plane to build watertight cap loops
  const planeTol = eps * 8;
  const invQ = 1 / (eps * 10);
  const vMap = new Map();
  const vCoords = [];
  const getV = (p) => {
    const k = `${Math.round((p[0] - px) * invQ)},${Math.round((p[1] - py) * invQ)},${Math.round((p[2] - pz) * invQ)}`;
    let id = vMap.get(k);
    if (id === undefined) { id = vCoords.length; vMap.set(k, id); vCoords.push(p); }
    return id;
  };
  const edgeCounts = new Map();
  const addHalf = (u, v) => {
    if (u === v) return;
    const rev = `${v},${u}`;
    const rc = edgeCounts.get(rev) ?? 0;
    if (rc > 0) {
      if (rc === 1) edgeCounts.delete(rev);
      else edgeCounts.set(rev, rc - 1);
    } else {
      const fwd = `${u},${v}`;
      edgeCounts.set(fwd, (edgeCounts.get(fwd) ?? 0) + 1);
    }
  };

  for (const t of kept) {
    const on = [
      Math.abs((t[0][0] - px) * nx + (t[0][1] - py) * ny + (t[0][2] - pz) * nz) <= planeTol,
      Math.abs((t[1][0] - px) * nx + (t[1][1] - py) * ny + (t[1][2] - pz) * nz) <= planeTol,
      Math.abs((t[2][0] - px) * nx + (t[2][1] - py) * ny + (t[2][2] - pz) * nz) <= planeTol,
    ];
    for (let k = 0; k < 3; k++) {
      const k1 = (k + 1) % 3;
      if (on[k] && on[k1]) addHalf(getV(t[k]), getV(t[k1]));
    }
  }

  if (edgeCounts.size === 0) return kept;

  // Reverse each open boundary edge (u -> v) of kept tris to get CCW cap boundary (v -> u)
  const { right, up } = imageAxes(N);
  const proj2 = (p) => {
    const dx = p[0] - px, dy = p[1] - py, dz = p[2] - pz;
    return [dx * right[0] + dy * right[1] + dz * right[2], dx * up[0] + dy * up[1] + dz * up[2]];
  };
  const capEdges = [];
  const outFrom = new Map();
  for (const [k, cnt] of edgeCounts.entries()) {
    const sep = k.indexOf(',');
    const u = Number(k.slice(0, sep)), v = Number(k.slice(sep + 1));
    for (let c = 0; c < cnt; c++) {
      const id = capEdges.length;
      const pA = proj2(vCoords[v]), pB = proj2(vCoords[u]);
      capEdges.push({ u: v, v: u, ang: Math.atan2(pB[1] - pA[1], pB[0] - pA[0]), used: false });
      let arr = outFrom.get(v);
      if (!arr) { arr = []; outFrom.set(v, arr); }
      arr.push(id);
    }
  }

  const loops = [];
  for (let s = 0; s < capEdges.length; s++) {
    if (capEdges[s].used) continue;
    const ids = [];
    let cur = s, guard = 0;
    while (!capEdges[cur].used && guard++ <= capEdges.length) {
      const e = capEdges[cur];
      e.used = true;
      ids.push(e.u);
      const nextList = outFrom.get(e.v);
      if (!nextList || nextList.length === 0) break;
      let nextE = -1;
      if (nextList.length === 1) {
        nextE = nextList[0];
      } else {
        const pU = proj2(vCoords[e.u]), pV = proj2(vCoords[e.v]);
        const backAng = Math.atan2(pU[1] - pV[1], pU[0] - pV[0]);
        let bestDa = Infinity;
        for (const cid of nextList) {
          if (capEdges[cid].used && cid !== s) continue;
          let da = capEdges[cid].ang - backAng;
          while (da <= 1e-9) da += Math.PI * 2;
          if (da < bestDa) { bestDa = da; nextE = cid; }
        }
      }
      if (nextE < 0 || nextE === s) break;
      cur = nextE;
    }
    if (ids.length >= 3) {
      const pts2 = ids.map((id) => proj2(vCoords[id]));
      const pts3 = ids.map((id) => vCoords[id]);
      const area = polygonArea(pts2);
      if (Math.abs(area) > eps * eps) loops.push({ pts2, pts3, area });
    }
  }

  // Match CW holes to enclosing CCW outer loops and triangulate with CDT
  const outers = loops.filter((l) => l.area > 0).map((l) => ({ ...l, holes: [] }));
  const holes = loops.filter((l) => l.area < 0);
  for (const h of holes) {
    let bestO = null;
    for (const o of outers) {
      if (pointInPolygon(h.pts2[0], o.pts2) && (!bestO || o.area < bestO.area)) bestO = o;
    }
    if (bestO) bestO.holes.push(h);
  }

  for (const o of outers) {
    const contours2 = [o.pts2, ...o.holes.map((h) => h.pts2)];
    const all3 = [...o.pts3, ...o.holes.flatMap((h) => h.pts3)];
    const triIdx = triangulateContours(contours2);
    for (let i = 0; i < triIdx.length; i += 3) {
      const p0 = all3[triIdx[i]], p1 = all3[triIdx[i + 1]], p2 = all3[triIdx[i + 2]];
      if (!area2Ok(p0, p1, p2)) continue;
      const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
      const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
      const dot = (e1y * e2z - e1z * e2y) * nx + (e1z * e2x - e1x * e2z) * ny + (e1x * e2y - e1y * e2x) * nz;
      if (dot >= 0) kept.push([p0, p1, p2]);
      else kept.push([p0, p2, p1]);
    }
  }

  return kept;
}

const VORONOI_OPTS = new Set(['uvMode', 'computeDerivatives', 'gap', 'seed', 'creaseAngleDeg', 'minVolume']);

/**
 * Fracture a closed watertight mesh into closed watertight 3D Voronoi shards by clipping
 * against Voronoi cell bisector half-spaces and CDT-capping every cut face.
 * `sites` may be an array of 3D seed points or a positive integer site count.
 */
export function voronoiFracture(mesh, sites, opts = {}) {
  validateOpts('voronoiFracture', opts, VORONOI_OPTS, { uvMode: ['unit', 'metric'] });
  if (!mesh || !mesh.positions || !mesh.indices) {
    throw new TypeError('voronoiFracture: mesh must be a valid MeshData with positions and indices');
  }
  const { uvMode = 'unit', computeDerivatives = false, gap = 0, seed = 'voronoi', creaseAngleDeg = 42, minVolume = 0 } = opts ?? {};
  const minVol = Number(minVolume ?? 0);
  if (!Number.isFinite(minVol) || minVol < 0) {
    throw new RangeError(`voronoiFracture: minVolume must be a non-negative finite number, got ${minVolume}`);
  }
  const bounds = mesh.bounds ?? computeBounds(mesh.positions);

  let sitePts;
  if (typeof sites === 'number') {
    if (!Number.isInteger(sites) || sites < 2) {
      throw new RangeError(`voronoiFracture: numeric sites must be an integer >= 2, got ${sites}`);
    }
    const rng = createPRNG(seed);
    sitePts = Array.from({ length: sites }, () => [
      bounds.min[0] + rng.next() * bounds.size[0],
      bounds.min[1] + rng.next() * bounds.size[1],
      bounds.min[2] + rng.next() * bounds.size[2],
    ]);
  } else {
    sitePts = parsePoints3D(sites, 'voronoiFracture');
    if (sitePts.length < 2) throw new RangeError('voronoiFracture requires at least 2 sites');
  }

  // Extract base triangle list
  const P = mesh.positions, I = mesh.indices;
  const diag = Math.hypot(bounds.size[0], bounds.size[1], bounds.size[2]) || 1;
  const eps = diag * 1e-7;
  const baseTris = [];
  for (let i = 0; i < I.length; i += 3) {
    const a = I[i] * 3, b = I[i + 1] * 3, c = I[i + 2] * 3;
    const p0 = [P[a], P[a + 1], P[a + 2]];
    const p1 = [P[b], P[b + 1], P[b + 2]];
    const p2 = [P[c], P[c + 1], P[c + 2]];
    baseTris.push([p0, p1, p2]);
  }
  if (baseTris.length === 0) return [];

  const shards = [];
  const numSites = sitePts.length;

  for (let i = 0; i < numSites; i++) {
    const si = sitePts[i];
    // Sort neighbor sites by increasing distance for maximal early AABB culling
    const neighbors = [];
    for (let j = 0; j < numSites; j++) {
      if (j === i) continue;
      const sj = sitePts[j];
      const dx = sj[0] - si[0], dy = sj[1] - si[1], dz = sj[2] - si[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > eps * eps) neighbors.push({ j, d2 });
    }
    neighbors.sort((a, b) => a.d2 - b.d2);

    let tris = baseTris;
    let box = bounds;
    for (const { j, d2 } of neighbors) {
      if (tris.length === 0) break;
      const sj = sitePts[j];
      const dist = Math.sqrt(d2);
      const nx = (sj[0] - si[0]) / dist, ny = (sj[1] - si[1]) / dist, nz = (sj[2] - si[2]) / dist;
      const mid = [
        0.5 * (si[0] + sj[0]) - nx * gap * 0.5,
        0.5 * (si[1] + sj[1]) - ny * gap * 0.5,
        0.5 * (si[2] + sj[2]) - nz * gap * 0.5,
      ];
      // AABB vs plane fast culling
      const pX = nx >= 0 ? box.max[0] : box.min[0];
      const pY = ny >= 0 ? box.max[1] : box.min[1];
      const pZ = nz >= 0 ? box.max[2] : box.min[2];
      const maxD = (pX - mid[0]) * nx + (pY - mid[1]) * ny + (pZ - mid[2]) * nz;
      if (maxD <= eps) continue;

      const nX = nx >= 0 ? box.min[0] : box.max[0];
      const nY = ny >= 0 ? box.min[1] : box.max[1];
      const nZ = nz >= 0 ? box.min[2] : box.max[2];
      const minD = (nX - mid[0]) * nx + (nY - mid[1]) * ny + (nZ - mid[2]) * nz;
      if (minD >= -eps) { tris = []; break; }

      tris = clipTrianglesByPlane(tris, mid, [nx, ny, nz], eps);
      if (tris.length > 0) box = triBounds(tris);
    }

    if (tris.length === 0) continue;
    if (minVol > 0) {
      let vol6 = 0;
      for (let t = 0; t < tris.length; t++) {
        const [p0, p1, p2] = tris[t];
        vol6 += p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
          + p0[1] * (p1[2] * p2[0] - p1[0] * p2[2])
          + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]);
      }
      if (Math.abs(vol6) / 6 < minVol) continue;
    }

    // Weld vertices and compute crease-split normals so cut faces are crisp and curved faces smooth
    const invQ = 1 / (eps * 2);
    const vMap = new Map();
    const pos = [];
    const idx = [];
    const getVert = (p) => {
      const k = `${Math.round((p[0] - box.min[0]) * invQ)},${Math.round((p[1] - box.min[1]) * invQ)},${Math.round((p[2] - box.min[2]) * invQ)}`;
      let id = vMap.get(k);
      if (id === undefined) { id = pos.length / 3; vMap.set(k, id); pos.push(p[0], p[1], p[2]); }
      return id;
    };
    for (const [a, b, c] of tris) {
      const i0 = getVert(a), i1 = getVert(b), i2 = getVert(c);
      if (i0 !== i1 && i1 !== i2 && i2 !== i0) idx.push(i0, i1, i2);
    }
    if (idx.length === 0) continue;

    const split = computeNormals(new Float32Array(pos), new Uint32Array(idx), { creaseAngleDeg, split: true });
    shards.push(buildMeshData({
      positions: split.positions,
      normals: split.normals,
      indices: split.indices,
      uvMode,
      computeDerivatives,
    }));
  }

  return shards;
}
