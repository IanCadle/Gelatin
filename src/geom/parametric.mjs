// @gelatin/engine/geom/parametric — Mathematical parametric geometry:
// lathe, extrude2D (ear-clipping with holes & bevels), loftSpline and tubeSpline (Bishop frames).

import { buildMeshData, computeNormals } from './derivatives.mjs';
import { clamp, polygonArea, warnOnce } from '../core/index.mjs';
import { checkAmount, MAX_OUTLINE, validateOpts } from './util.mjs';

function pt2(p) {
  if (Array.isArray(p) || ArrayBuffer.isView(p)) {
    const x = Number(p[0]), y = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new RangeError(`Expected finite 2D point [x, y], got [${p[0]}, ${p[1]}]`);
    }
    return [x, y];
  }
  if (p && typeof p === 'object') {
    const x = Number(p.x ?? p.r), y = Number(p.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new RangeError(`Expected finite 2D point {x, y}, got ${JSON.stringify(p)}`);
    }
    return [x, y];
  }
  throw new TypeError(`Invalid 2D point: ${p}`);
}

function pt3(p) {
  if (Array.isArray(p) || ArrayBuffer.isView(p)) {
    const x = Number(p[0]), y = Number(p[1]), z = Number(p[2]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new RangeError(`Expected finite 3D point [x, y, z], got [${p[0]}, ${p[1]}, ${p[2]}]`);
    }
    return [x, y, z];
  }
  if (p && typeof p === 'object') {
    const x = Number(p.x), y = Number(p.y), z = Number(p.z);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new RangeError(`Expected finite 3D point {x, y, z}, got ${JSON.stringify(p)}`);
    }
    return [x, y, z];
  }
  throw new TypeError(`Invalid 3D point: ${p}`);
}

export const LATHE_OPTS = new Set(['capBottom', 'capTop', 'creaseAngleDeg', 'phiStart', 'phiLength']);

/**
 * True when the disc that would close either end of a profile runs through the profile itself,
 * or both discs lie in one plane, so the points must be the cross-section of a ring.
 */
function isRingSection(pts, eps) {
  const a = pts[0], b = pts[pts.length - 1];
  if (a[0] > eps && b[0] > eps && Math.abs(a[1] - b[1]) < eps) return true;
  return [a, b].some(([rEnd, y]) => {
    if (rEnd <= eps) return false;
    for (let i = 0; i < pts.length - 1; i++) {
      const [r0, y0] = pts[i], [r1, y1] = pts[i + 1];
      if ((y0 < y - eps && y1 < y - eps) || (y0 > y + eps && y1 > y + eps)) continue;
      const flat = Math.abs(y1 - y0) < eps;
      const at = r0 + (r1 - r0) * clamp((y - y0) / (y1 - y0), 0, 1);
      const lo = flat ? Math.min(r0, r1) : at;
      const hi = flat ? Math.max(r0, r1) : at;
      if (lo < rEnd - eps && hi > eps) return true;
    }
    return false;
  });
}

// ============================================================================
// 1. LATHE (Axis-symmetric revolution around Y with crease splitting & arc-length UVs)
// ============================================================================
export function lathe(profile2D, segs = 48, opts = {}) {
  validateOpts('lathe', opts, LATHE_OPTS);
  if (typeof segs !== 'number' || !Number.isFinite(segs) || segs < 3) {
    throw new RangeError(`lathe: segs must be a finite number >= 3, got ${segs}`);
  }
  const {
    capBottom = true,
    capTop = true,
    creaseAngleDeg = 42,
    phiStart = 0,
    phiLength = Math.PI * 2,
  } = opts || {};

  if (!(phiLength > 0 && phiLength < Math.PI * 2 + 1e-6)) {
    throw new RangeError(`lathe: phiLength must be above 0 and at most a full turn in radians (2 * Math.PI), got ${phiLength}`);
  }

  const s = Math.max(3, Math.round(segs));
  if (!Array.isArray(profile2D) || profile2D.length < 2) {
    throw new RangeError('lathe requires an array of at least 2 profile points');
  }
  checkAmount('lathe', { segs, 'profile points': profile2D.length }, s * profile2D.length * 2);
  let pts = profile2D.map(pt2);
  for (let i = 0; i < pts.length; i++) {
    if (pts[i][0] < -1e-9) {
      throw new RangeError(`lathe: profile radius must be >= 0, got ${pts[i][0]} at point ${i}`);
    }
  }

  // Deduplicate adjacent identical points
  const box = boundsOf(pts);
  const eps = Math.max(box.maxX, box.maxY - box.minY) * 1e-6;
  const samePoint = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) <= eps;
  const cleaned = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    if (!samePoint(pts[i], cleaned[cleaned.length - 1])) cleaned.push(pts[i]);
  }
  pts = cleaned;
  if (pts.length < 2) {
    throw new RangeError('lathe requires at least 2 distinct profile points');
  }
  pts = pts.map(([r, y]) => [r <= eps ? 0 : r, y]);

  // The surface encloses a solid either by a disc at each end, or, for the cross-section of a
  // ring, by joining the two ends. It is a ring when a disc would cut through the profile.
  if (!samePoint(pts[0], pts[pts.length - 1]) && capBottom && capTop && isRingSection(pts, eps)) {
    pts.push([pts[0][0], pts[0][1]]);
  }
  const isClosedProfile = pts.length >= 3 && samePoint(pts[0], pts[pts.length - 1]);

  // Counter-clockwise around that solid puts the normal (dy, -dr) on the outside.
  const outline = isClosedProfile || isRingSection(pts, eps)
    ? pts
    : [...pts, [0, pts[pts.length - 1][1]], [0, pts[0][1]]];
  if (polygonArea(outline) < 0) pts.reverse();

  // Compute segment normals & cumulative arc lengths
  const nPts = pts.length;
  const arcLen = new Float64Array(nPts);
  const segNr = new Float64Array(nPts - 1);
  const segNy = new Float64Array(nPts - 1);

  for (let i = 0; i < nPts - 1; i++) {
    const dr = pts[i + 1][0] - pts[i][0];
    const dy = pts[i + 1][1] - pts[i][1];
    const len = Math.hypot(dr, dy) || 1;
    arcLen[i + 1] = arcLen[i] + len;
    // Outward 2D normal for bottom-to-top profile: (dy, -dr) / len
    segNr[i] = dy / len;
    segNy[i] = -dr / len;
  }
  const totalArc = arcLen[nPts - 1];
  const cosCrease = Math.cos((creaseAngleDeg * Math.PI) / 180);

  // Build ring definitions with crease splitting
  const ringDefs = [];
  for (let i = 0; i < nPts; i++) {
    const r = pts[i][0];
    const y = pts[i][1];
    const v = arcLen[i] / totalArc;
    const starts = i === 0, ends = i === nPts - 1;
    // Segments on each side of the point; a closed profile wraps around its seam.
    const before = starts ? (isClosedProfile ? nPts - 2 : 0) : i - 1;
    const after = ends ? (isClosedProfile ? 0 : nPts - 2) : i;
    const n0r = segNr[before], n0y = segNy[before];
    const n1r = segNr[after], n1y = segNy[after];
    if (n0r * n1r + n0y * n1y < cosCrease) {
      if (!starts) ringDefs.push({ r, y, nr: n0r, ny: n0y, v, connectFromPrev: true });
      if (!ends) ringDefs.push({ r, y, nr: n1r, ny: n1y, v, connectFromPrev: false });
    } else {
      const l = Math.hypot(n0r + n1r, n0y + n1y) || 1;
      ringDefs.push({ r, y, nr: (n0r + n1r) / l, ny: (n0y + n1y) / l, v, connectFromPrev: !starts });
    }
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  // A full turn ends on the exact numbers it started with, so the seam has no gap
  const fullTurn = Math.abs(phiLength - Math.PI * 2) < 1e-9;
  const spin = Array.from({ length: s + 1 }, (_, i) => {
    const theta = phiStart + (fullTurn && i === s ? 0 : (i / s) * phiLength);
    return [Math.sin(theta), Math.cos(theta)];
  });

  const ringStarts = [];
  for (let k = 0; k < ringDefs.length; k++) {
    const def = ringDefs[k];
    const start = positions.length / 3;
    ringStarts.push(start);
    for (let i = 0; i <= s; i++) {
      const u = i / s;
      const [st, ct] = spin[i];
      positions.push(def.r * st, def.y, def.r * ct);
      normals.push(def.nr * st, def.ny, def.nr * ct);
      uvs.push(u, 1 - def.v);
    }
    if (def.connectFromPrev && k > 0) {
      const prevStart = ringStarts[k - 1];
      const rPrev = ringDefs[k - 1].r;
      const rCurr = def.r;
      for (let i = 0; i < s; i++) {
        const a0 = prevStart + i, a1 = a0 + 1;
        const b0 = start + i, b1 = b0 + 1;
        if (rPrev > 0) indices.push(a0, a1, b1);
        if (rCurr > 0) indices.push(a0, b1, b0);
      }
    }
  }

  // Optional bottom cap (-Y)
  if (!isClosedProfile && capBottom && pts[0][0] > 0) {
    const r0 = pts[0][0], y0 = pts[0][1];
    const cIdx = positions.length / 3;
    positions.push(0, y0, 0);
    normals.push(0, -1, 0);
    uvs.push(0.5, 0.5);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const [st, ct] = spin[i];
      positions.push(r0 * st, y0, r0 * ct);
      normals.push(0, -1, 0);
      uvs.push(0.5 + 0.5 * st, 0.5 - 0.5 * ct);
    }
    for (let i = 0; i < s; i++) {
      indices.push(cIdx, rimStart + i + 1, rimStart + i);
    }
  }

  // Optional top cap (+Y)
  const lastPt = pts[nPts - 1];
  if (!isClosedProfile && capTop && lastPt[0] > 0) {
    const r1 = lastPt[0], y1 = lastPt[1];
    const cIdx = positions.length / 3;
    positions.push(0, y1, 0);
    normals.push(0, 1, 0);
    uvs.push(0.5, 0.5);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const [st, ct] = spin[i];
      positions.push(r1 * st, y1, r1 * ct);
      normals.push(0, 1, 0);
      uvs.push(0.5 + 0.5 * st, 0.5 + 0.5 * ct);
    }
    for (let i = 0; i < s; i++) {
      indices.push(cIdx, rimStart + i, rimStart + i + 1);
    }
  }

  return buildMeshData({
    positions,
    normals,
    uvs,
    indices,
    computeDerivatives: true,
  });
}

// ============================================================================
// 2. 2D POLYGON TRIANGULATION (Eberly Hole Bridging + Ear Clipping) & EXTRUDE2D
// ============================================================================
function cleanPolygon2D(rawPts, eps = 1e-9) {
  const pts = rawPts.map(pt2);
  const out = [];
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (out.length === 0 || Math.hypot(p[0] - out[out.length - 1][0], p[1] - out[out.length - 1][1]) > eps) {
      out.push([p[0], p[1]]);
    }
  }
  if (out.length > 1 && Math.hypot(out[0][0] - out[out.length - 1][0], out[0][1] - out[out.length - 1][1]) <= eps) {
    out.pop();
  }
  return out;
}

function cross2(ax, ay, bx, by, cx, cy) {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function pointInTriangle2D(px, py, ax, ay, bx, by, cx, cy, eps = 1e-12) {
  const c1 = cross2(ax, ay, bx, by, px, py);
  const c2 = cross2(bx, by, cx, cy, px, py);
  const c3 = cross2(cx, cy, ax, ay, px, py);
  return c1 >= -eps && c2 >= -eps && c3 >= -eps;
}

/**
 * Triangulate contours[0] (CCW) minus the other contours (CW) without dropping a point.
 * Returns CCW triangles that index the concatenated contour points.
 */
function triangulateContours(contours) {
  // Work in a unit box so the tolerances below mean the same at every scale.
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of contours[0]) {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  }
  const span = Math.max(maxX - minX, maxY - minY);
  if (!(span > 0)) return [];
  const toUnit = (p) => [(p[0] - minX) / span, (p[1] - minY) / span];
  const outer = contours[0].map(toUnit);
  const holes = contours.slice(1).map((h) => h.map(toUnit));

  // Flat vertex table so indices stay exact across bridges
  const vertices = outer.slice();
  // Polygon chain stored as indices into `vertices`
  const chain = outer.map((_, idx) => idx);

  // Sort holes by descending maximum X (Eberly's guarantee against bridge crossings)
  const holeInfos = holes.map((h) => {
    const baseIdx = vertices.length;
    let maxIdx = 0;
    for (let i = 0; i < h.length; i++) {
      vertices.push([h[i][0], h[i][1]]);
      if (h[i][0] > h[maxIdx][0] || (h[i][0] === h[maxIdx][0] && h[i][1] > h[maxIdx][1])) {
        maxIdx = i;
      }
    }
    return { baseIdx, len: h.length, maxLocal: maxIdx, maxX: h[maxIdx][0] };
  });
  holeInfos.sort((a, b) => b.maxX - a.maxX);

  // Bridge each hole into `chain`
  for (const hInfo of holeInfos) {
    const mVert = hInfo.baseIdx + hInfo.maxLocal;
    const mx = vertices[mVert][0];
    const my = vertices[mVert][1];

    // Find closest intersection of horizontal +X ray from M with `chain`
    let bestIx = Infinity;
    let bestEdgePos = -1;
    let hitVertexPos = -1;
    const n = chain.length;

    for (let i = 0; i < n; i++) {
      const a = vertices[chain[i]];
      const b = vertices[chain[(i + 1) % n]];
      // Only consider edges that cross my moving upward or touch my with interior on left
      if ((a[1] <= my && b[1] > my) || (a[1] < my && b[1] >= my)) {
        const t = (my - a[1]) / (b[1] - a[1]);
        const ix = a[0] + t * (b[0] - a[0]);
        if (ix >= mx - 1e-11 && ix < bestIx) {
          bestIx = ix;
          bestEdgePos = i;
          if (Math.abs(t) < 1e-9) hitVertexPos = i;
          else if (Math.abs(t - 1) < 1e-9) hitVertexPos = (i + 1) % n;
          else hitVertexPos = -1;
        }
      }
    }

    let bridgePos = -1;
    if (hitVertexPos >= 0) {
      bridgePos = hitVertexPos;
    } else if (bestEdgePos >= 0) {
      const i0 = bestEdgePos;
      const i1 = (bestEdgePos + 1) % n;
      const p0 = vertices[chain[i0]];
      const p1 = vertices[chain[i1]];
      let candPos = p0[0] >= p1[0] ? i0 : i1;
      const px = vertices[chain[candPos]][0];
      const py = vertices[chain[candPos]][1];

      // Check for reflex vertices inside triangle (M, I, P)
      let bestAngle = Infinity;
      let bestDist2 = Infinity;
      const triAreaSign = cross2(mx, my, bestIx, my, px, py);
      for (let i = 0; i < n; i++) {
        if (i === candPos) continue;
        const r = vertices[chain[i]];
        if (r[0] < mx - 1e-11) continue;
        const prev = vertices[chain[(i - 1 + n) % n]];
        const next = vertices[chain[(i + 1) % n]];
        // Reflex vertex check (cross <= 0 in CCW chain)
        if (cross2(prev[0], prev[1], r[0], r[1], next[0], next[1]) > 1e-11) continue;

        const inside = triAreaSign >= 0
          ? pointInTriangle2D(r[0], r[1], mx, my, bestIx, my, px, py, 1e-11)
          : pointInTriangle2D(r[0], r[1], mx, my, px, py, bestIx, my, 1e-11);
        if (!inside) continue;

        const dx = r[0] - mx;
        const dy = Math.abs(r[1] - my);
        const ang = Math.atan2(dy, Math.max(dx, 1e-12));
        const d2 = dx * dx + dy * dy;
        if (ang < bestAngle - 1e-10 || (Math.abs(ang - bestAngle) <= 1e-10 && d2 < bestDist2)) {
          bestAngle = ang;
          bestDist2 = d2;
          candPos = i;
        }
      }
      bridgePos = candPos;
    } else {
      // Fallback: nearest visible vertex to the right
      let bestD2 = Infinity;
      for (let i = 0; i < n; i++) {
        const v = vertices[chain[i]];
        const d2 = (v[0] - mx) ** 2 + (v[1] - my) ** 2;
        if (d2 < bestD2) {
          bestD2 = d2;
          bridgePos = i;
        }
      }
    }

    // Where an earlier bridge ends, the vertex is in the chain twice: take the one whose inside looks at M
    const looksAtHole = (i) => {
      const a = vertices[chain[(i - 1 + n) % n]], v = vertices[chain[i]], b = vertices[chain[(i + 1) % n]];
      const left = cross2(a[0], a[1], v[0], v[1], mx, my) > 0, right = cross2(v[0], v[1], b[0], b[1], mx, my) > 0;
      return cross2(a[0], a[1], v[0], v[1], b[0], b[1]) > 0 ? left && right : left || right;
    };
    if (!looksAtHole(bridgePos)) {
      const twin = chain.findIndex((id, i) => id === chain[bridgePos] && looksAtHole(i));
      if (twin >= 0) bridgePos = twin;
    }

    // Splice hole into chain: ... chain[bridgePos] -> hole(maxLocal .. maxLocal+len-1) -> hole(maxLocal) -> chain[bridgePos] ...
    const holeSeq = [];
    for (let k = 0; k <= hInfo.len; k++) {
      holeSeq.push(hInfo.baseIdx + ((hInfo.maxLocal + k) % hInfo.len));
    }
    holeSeq.push(chain[bridgePos]);
    chain.splice(bridgePos + 1, 0, ...holeSeq);
  }

  // Ear clipping using linked indices
  const m = chain.length;
  const nextArr = new Int32Array(m);
  const prevArr = new Int32Array(m);
  const active = new Uint8Array(m);
  for (let i = 0; i < m; i++) {
    nextArr[i] = (i + 1) % m;
    prevArr[i] = (i - 1 + m) % m;
    active[i] = 1;
  }

  const triangles = [];
  let remaining = m;
  let curr = 0;
  let guard = 0;
  let pass = 0;
  const maxGuard = m * m + 64;

  // Only a reflex or flat corner can lie inside an ear, so those go in a grid for quick lookup.
  // A bridge end is in the chain twice, and each half can look convex, so it always counts.
  const uses = new Uint8Array(vertices.length);
  for (const id of chain) uses[id]++;
  const reflex = new Uint8Array(m);
  const isReflex = (node) => {
    if (uses[chain[node]] > 1) return 1;
    const a = vertices[chain[prevArr[node]]], b = vertices[chain[node]], c = vertices[chain[nextArr[node]]];
    return cross2(a[0], a[1], b[0], b[1], c[0], c[1]) <= 1e-12 ? 1 : 0;
  };
  const cells = Math.max(1, Math.ceil(Math.sqrt(m / 2)));
  const cellOf = (v) => clamp(Math.floor(v * cells), 0, cells - 1);
  const cellHead = new Int32Array(cells * cells).fill(-1);
  const cellNext = new Int32Array(m).fill(-1);
  for (let i = 0; i < m; i++) {
    reflex[i] = isReflex(i);
    if (!reflex[i]) continue;
    const p = vertices[chain[i]];
    const c = cellOf(p[1]) * cells + cellOf(p[0]);
    cellNext[i] = cellHead[c];
    cellHead[c] = i;
  }

  const isEar = (node, strict) => {
    const ia = chain[prevArr[node]], ib = chain[node], ic = chain[nextArr[node]];
    const a = vertices[ia], b = vertices[ib], c = vertices[ic];
    const area2 = cross2(a[0], a[1], b[0], b[1], c[0], c[1]);
    if (strict ? area2 <= 1e-14 : area2 < -1e-12) return false;

    const x0 = cellOf(Math.min(a[0], b[0], c[0]) - 1e-11), x1 = cellOf(Math.max(a[0], b[0], c[0]) + 1e-11);
    const y0 = cellOf(Math.min(a[1], b[1], c[1]) - 1e-11), y1 = cellOf(Math.max(a[1], b[1], c[1]) + 1e-11);
    for (let cy = y0; cy <= y1; cy++) {
      for (let cx = x0; cx <= x1; cx++) {
        for (let k = cellHead[cy * cells + cx]; k >= 0; k = cellNext[k]) {
          const ip = chain[k];
          if (!active[k] || !reflex[k] || ip === ia || ip === ib || ip === ic) continue;
          const p = vertices[ip];
          if (!pointInTriangle2D(p[0], p[1], a[0], a[1], b[0], b[1], c[0], c[1], 1e-12)) continue;
          // A point lying on a corner of the ear is the other side of a bridge
          const onCorner = [a, b, c].some((q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 <= 1e-18);
          if (!onCorner) return false;
        }
      }
    }
    return true;
  };

  const clip = (node) => {
    const pNode = prevArr[node], nNode = nextArr[node];
    nextArr[pNode] = nNode;
    prevArr[nNode] = pNode;
    active[node] = 0;
    remaining--;
    if (reflex[pNode]) reflex[pNode] = isReflex(pNode);
    if (reflex[nNode]) reflex[nNode] = isReflex(nNode);
    return nNode;
  };

  let sinceClip = 0;
  while (remaining > 3 && guard++ < maxGuard) {
    if (!active[curr]) {
      curr = nextArr[curr];
      continue;
    }

    const strict = pass === 0;
    if (isEar(curr, strict)) {
      const pNode = prevArr[curr];
      const nNode = nextArr[curr];
      const ia = chain[pNode], ib = chain[curr], ic = chain[nNode];
      const a = vertices[ia], b = vertices[ib], c = vertices[ic];
      if (Math.abs(cross2(a[0], a[1], b[0], b[1], c[0], c[1])) > 1e-15) {
        triangles.push(ia, ib, ic);
      }
      curr = clip(curr);
      sinceClip = 0;
      pass = 0;
    } else {
      curr = nextArr[curr];
      sinceClip++;
      if (sinceClip > remaining) {
        if (pass === 0) {
          pass = 1;
          sinceClip = 0;
        } else {
          // Emergency clip of most convex vertex to guarantee termination on degenerate input
          let bestNode = curr;
          let bestArea = -Infinity;
          let scan = curr;
          for (let k = 0; k < remaining; k++) {
            const a = vertices[chain[prevArr[scan]]];
            const b = vertices[chain[scan]];
            const c = vertices[chain[nextArr[scan]]];
            const ar = cross2(a[0], a[1], b[0], b[1], c[0], c[1]);
            if (ar > bestArea) {
              bestArea = ar;
              bestNode = scan;
            }
            scan = nextArr[scan];
          }
          const pNode = prevArr[bestNode];
          const nNode = nextArr[bestNode];
          if (bestArea > 1e-15) {
            triangles.push(chain[pNode], chain[bestNode], chain[nNode]);
          }
          curr = clip(bestNode);
          sinceClip = 0;
          pass = 0;
        }
      }
    }
  }

  if (remaining === 3) {
    const pNode = prevArr[curr];
    const nNode = nextArr[curr];
    const ia = chain[pNode], ib = chain[curr], ic = chain[nNode];
    const a = vertices[ia], b = vertices[ib], c = vertices[ic];
    if (Math.abs(cross2(a[0], a[1], b[0], b[1], c[0], c[1])) > 1e-15) {
      triangles.push(ia, ib, ic);
    }
  }

  return triangles;
}

/**
 * Compute safely miter-clamped inward offset of a 2D contour (CCW outer -> inward, CW hole -> outward).
 */
function offsetContour2D(poly, inset) {
  if (Math.abs(inset) < 1e-10) return poly.map((p) => [p[0], p[1]]);
  const n = poly.length;
  const dirs = new Array(n);
  const lens = new Float64Array(n);
  const norms = new Array(n);

  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const l = Math.hypot(dx, dy) || 1;
    lens[i] = l;
    dirs[i] = [dx / l, dy / l];
    // For CCW contour, left normal (-dy, dx) points inward; for CW hole, (-dy, dx) points outward into hole
    norms[i] = [-dy / l, dx / l];
  }

  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const prev = (i - 1 + n) % n;
    const n0 = norms[prev];
    const n1 = norms[i];
    let bx = n0[0] + n1[0];
    let by = n0[1] + n1[1];
    const bl = Math.hypot(bx, by);
    let ox, oy;
    if (bl < 1e-6) {
      ox = n1[0] * inset;
      oy = n1[1] * inset;
    } else {
      bx /= bl; by /= bl;
      const cosHalf = Math.max(0.45, bx * n1[0] + by * n1[1]);
      const miter = Math.min(1.85, 1 / cosHalf);
      // Prevent corner self-crossover on acute sharp corners
      const dotDir = dirs[prev][0] * dirs[i][0] + dirs[prev][1] * dirs[i][1];
      let d = inset * miter;
      if (dotDir < 0.7) {
        const minEdge = Math.min(lens[prev], lens[i]);
        d = Math.min(d, minEdge * 0.45);
      }
      ox = bx * d;
      oy = by * d;
    }
    out[i] = [poly[i][0] + ox, poly[i][1] + oy];
  }
  return out;
}

// --- 2D Geometry Validation Helpers ---
function pointInPoly2D(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    if (((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / (yj - yi) + xi)) {
      inside = !inside;
    }
  }
  return inside;
}

function pointToSegDist2D(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const d2 = dx * dx + dy * dy;
  const t = d2 > 1e-24 ? clamp(((px - ax) * dx + (py - ay) * dy) / d2, 0, 1) : 0;
  return Math.hypot(px - (ax + dx * t), py - (ay + dy * t));
}

function segsIntersect2D(a, b, c, d, eps = 1e-10) {
  if (Math.max(a[0], b[0]) < Math.min(c[0], d[0]) - eps ||
      Math.max(c[0], d[0]) < Math.min(a[0], b[0]) - eps ||
      Math.max(a[1], b[1]) < Math.min(c[1], d[1]) - eps ||
      Math.max(c[1], d[1]) < Math.min(a[1], b[1]) - eps) {
    return false;
  }
  const d1 = cross2(c[0], c[1], d[0], d[1], a[0], a[1]);
  const d2 = cross2(c[0], c[1], d[0], d[1], b[0], b[1]);
  const d3 = cross2(a[0], a[1], b[0], b[1], c[0], c[1]);
  const d4 = cross2(a[0], a[1], b[0], b[1], d[0], d[1]);
  if (((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps)) &&
      ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))) {
    return true;
  }
  const onSeg = (p, q, r) =>
    r[0] >= Math.min(p[0], q[0]) - eps && r[0] <= Math.max(p[0], q[0]) + eps &&
    r[1] >= Math.min(p[1], q[1]) - eps && r[1] <= Math.max(p[1], q[1]) + eps;
  if (Math.abs(d1) <= eps && onSeg(c, d, a)) return true;
  if (Math.abs(d2) <= eps && onSeg(c, d, b)) return true;
  if (Math.abs(d3) <= eps && onSeg(a, b, c)) return true;
  if (Math.abs(d4) <= eps && onSeg(a, b, d)) return true;
  return false;
}

function boundsOf(points) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of points) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { minX, minY, maxX, maxY };
}

const contourEdges = (poly) => poly.map((a, index) => {
  const b = poly[(index + 1) % poly.length];
  return {
    a, b, index, poly,
    minX: Math.min(a[0], b[0]), maxX: Math.max(a[0], b[0]),
    minY: Math.min(a[1], b[1]), maxY: Math.max(a[1], b[1]),
  };
});

/** Never more than the true distance between two boxes. */
const boxGap = (p, q) => Math.max(p.minX - q.maxX, q.minX - p.maxX, p.minY - q.maxY, q.minY - p.maxY);

/** Distance between two { box, edges } contours, or `limit` when they are at least that far apart. */
function contourGap(A, B, limit) {
  if (boxGap(A.box, B.box) >= limit) return limit;
  let best = limit;
  for (const e of A.edges) {
    if (boxGap(e, B.box) >= best) continue;
    for (const f of B.edges) {
      if (boxGap(e, f) >= best) continue;
      if (segsIntersect2D(e.a, e.b, f.a, f.b)) return 0;
      best = Math.min(
        best,
        pointToSegDist2D(e.a[0], e.a[1], f.a[0], f.a[1], f.b[0], f.b[1]),
        pointToSegDist2D(e.b[0], e.b[1], f.a[0], f.a[1], f.b[0], f.b[1]),
        pointToSegDist2D(f.a[0], f.a[1], e.a[0], e.a[1], e.b[0], e.b[1]),
        pointToSegDist2D(f.b[0], f.b[1], e.a[0], e.a[1], e.b[0], e.b[1]),
      );
    }
  }
  return best;
}

/** True when any two edges cross or touch, other than neighbours in one contour. */
function contoursTouch(contours) {
  const edges = contours.flatMap(contourEdges);
  edges.sort((p, q) => p.minX - q.minX);
  const eps = 1e-10;
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    for (let j = i + 1; j < edges.length && edges[j].minX <= e.maxX + eps; j++) {
      const f = edges[j];
      if (f.minY > e.maxY + eps || e.minY > f.maxY + eps) continue;
      const n = e.poly.length, step = Math.abs(e.index - f.index);
      if (e.poly === f.poly && (step === 1 || step === n - 1)) continue;
      if (segsIntersect2D(e.a, e.b, f.a, f.b, eps)) return true;
    }
  }
  return false;
}

export const EXTRUDE2D_OPTS = new Set(['bevelSize', 'bevelSegs', 'holes', 'centerZ', 'axis', 'computeDerivatives']);

/**
 * Extrude a 2D polygon (convex or concave, with optional holes and quarter-circle side bevels).
 * Default extrudes XY along Z (`[-depth/2, +depth/2]`); pass `axis: 'y'` for XZ extrusion along Y.
 */
export function extrude2D(points2D, depth = 1, opts = {}) {
  validateOpts('extrude2D', opts, EXTRUDE2D_OPTS, { axis: ['y', 'z'] });
  if (typeof depth !== 'number' || !Number.isFinite(depth) || depth <= 0) {
    throw new RangeError(`extrude2D: depth must be a positive finite number, got ${depth}`);
  }
  const {
    bevelSize = 0,
    bevelSegs = 2,
    holes = [],
    centerZ = true,
    axis = 'z',
    computeDerivatives = true,
  } = opts || {};

  if (typeof bevelSize !== 'number' || !Number.isFinite(bevelSize) || bevelSize < 0) {
    throw new RangeError(`extrude2D: bevelSize must be a non-negative finite number, got ${bevelSize}`);
  }
  if (!Array.isArray(points2D)) {
    throw new TypeError('extrude2D: points2D must be an array of 2D points');
  }

  const outer = cleanPolygon2D(points2D);
  if (outer.length < 3) {
    throw new RangeError('extrude2D requires at least 3 distinct points');
  }
  if (polygonArea(outer) < 0) outer.reverse();
  if (Math.abs(polygonArea(outer)) <= 1e-14) {
    throw new RangeError('extrude2D: outer polygon has zero area');
  }

  const cleanHoles = [];
  for (const h of holes) {
    const ch = cleanPolygon2D(h);
    if (ch.length < 3) continue;
    if (polygonArea(ch) > 0) ch.reverse();
    cleanHoles.push(ch);
  }

  const box = boundsOf(outer);
  const minSpan = Math.min(box.maxX - box.minX, box.maxY - box.minY);
  let bSize = bevelSize > 1e-8 ? Math.min(bevelSize, depth * 0.42, minSpan * 0.44) : 0;
  const points = cleanHoles.reduce((sum, h) => sum + h.length, outer.length);
  checkAmount('extrude2D', { 'outline points': points }, points, MAX_OUTLINE, 'edges');
  checkAmount('extrude2D', { bevelSegs, 'outline points': points }, points * 4 * (bSize > 0 ? Math.round(bevelSegs) + 1 : 1));

  // Holes must lie inside the outline and apart from each other. A bevel takes 42% of the
  // thinnest wall at most, so walls thicker than this limit need no exact measurement.
  const limit = Math.max(bSize / 0.42, 1e-8);
  let minWall = limit;
  const measured = (points) => ({ box: boundsOf(points), edges: contourEdges(points) });
  const outerEdges = measured(outer);
  const holeEdges = cleanHoles.map(measured);
  for (let i = 0; i < cleanHoles.length; i++) {
    const h = cleanHoles[i];
    if (!pointInPoly2D(h[0][0], h[0][1], outer)) {
      throw new RangeError(`extrude2D: hole ${i} lies outside the outer contour`);
    }
    const gap = contourGap(holeEdges[i], outerEdges, limit);
    if (gap <= 1e-9) {
      throw new RangeError(`extrude2D: hole ${i} intersects or touches the outer contour`);
    }
    minWall = Math.min(minWall, gap);
    for (let j = i + 1; j < cleanHoles.length; j++) {
      const h2 = cleanHoles[j];
      const holeGap = contourGap(holeEdges[i], holeEdges[j], limit);
      if (holeGap <= 1e-9 || pointInPoly2D(h[0][0], h[0][1], h2) || pointInPoly2D(h2[0][0], h2[0][1], h)) {
        throw new RangeError(`extrude2D: holes ${i} and ${j} overlap or touch each other`);
      }
      minWall = Math.min(minWall, holeGap);
    }
  }
  if (bSize > 0) bSize = Math.min(bSize, minWall * 0.42);

  const contours = [outer, ...cleanHoles];
  if (contoursTouch(contours)) {
    warnOnce('extrude2D: an outline or hole crosses or touches itself, so its end faces may overlap and it gets no bevel. Give points that trace a simple loop.');
    bSize = 0;
  }

  // Halve the bevel until the inset outline and the grown holes stay simple and apart.
  const insetBy = (inset) => contours.map((c) => offsetContour2D(c, inset));
  while (bSize > 0) {
    const inset = insetBy(bSize);
    if (inset.every((c, i) => polygonArea(c) * (i === 0 ? 1 : -1) > 0) && !contoursTouch(inset)) break;
    bSize = bSize > 1e-9 ? bSize * 0.5 : 0;
  }
  const bSegs = bSize > 0 ? Math.max(1, Math.round(bevelSegs)) : 0;

  const wMin = centerZ ? -depth * 0.5 : 0;
  const wMax = wMin + depth;

  // Quarter-circle bevel slices from the back cap (wMin) to the front cap (wMax)
  const slices = [];
  for (let k = 0; k <= bSegs; k++) {
    const a = bSegs > 0 ? (k / bSegs) * Math.PI * 0.5 : Math.PI * 0.5;
    slices.push({ w: wMin + bSize * (1 - Math.cos(a)), contours: insetBy(bSize * (1 - Math.sin(a))) });
  }
  for (let k = 0; k <= bSegs; k++) {
    const a = bSegs > 0 ? (k / bSegs) * Math.PI * 0.5 : 0;
    slices.push({ w: wMax - bSize * (1 - Math.sin(a)), contours: insetBy(bSize * (1 - Math.cos(a))) });
  }

  const capContours = slices[0].contours;
  return buildExtrusion({
    contours,
    slices,
    cap: { vertices: capContours.flat(), triangles: triangulateContours(capContours) },
    axis,
    computeDerivatives,
  });
}

/**
 * Join matching contours into a closed solid: both end caps plus one wall strip per slice gap.
 * `contours` are the full-size outlines (outer CCW first, then holes CW). Each slice holds the
 * same contours, point for point, at height `w`. `cap` is the triangulated end face.
 */
function buildExtrusion({ contours, slices, cap, axis, computeDerivatives = true }) {
  // axis 'z': (u, v, w) -> (x, y, z). axis 'y': (u, w, -v), where CCW still faces +w = +Y.
  const alongY = axis === 'y';
  const wMin = slices[0].w, wMax = slices[slices.length - 1].w;
  const depth = wMax - wMin;
  const { minX, minY, maxX, maxY } = boundsOf(contours[0]);
  const spanU = maxX - minX, spanV = maxY - minY;

  const capVerts = cap.vertices.length;
  const quads = contours.reduce((sum, c) => sum + c.length, 0) * (slices.length - 1);
  const positions = new Float32Array((capVerts * 2 + quads * 4) * 3);
  const normals = new Float32Array(positions.length);
  const uvs = new Float32Array((positions.length / 3) * 2);
  const indices = [];
  let count = 0;
  const put = (p, w, u, v) => {
    const o = count * 3;
    positions[o] = p[0];
    positions[o + 1] = alongY ? w : p[1];
    positions[o + 2] = alongY ? -p[1] : w;
    uvs[count * 2] = u;
    uvs[count * 2 + 1] = v;
    return count++;
  };

  for (const [w, facing] of [[wMax, 1], [wMin, -1]]) {
    const base = count;
    // Seen from behind, the outline is turned around its upright (axis 'z') or over its front edge (axis 'y')
    const turnU = facing < 0 && !alongY, turnV = facing < 0 && alongY;
    for (const p of cap.vertices) {
      const u = (p[0] - minX) / spanU, v = (maxY - p[1]) / spanV;
      const id = put(p, w, turnU ? 1 - u : u, turnV ? 1 - v : v);
      normals[id * 3 + (alongY ? 1 : 2)] = facing;
    }
    const t = cap.triangles;
    for (let i = 0; i < t.length; i += 3) {
      if (facing > 0) indices.push(base + t[i], base + t[i + 1], base + t[i + 2]);
      else indices.push(base + t[i], base + t[i + 2], base + t[i + 1]);
    }
  }

  const P = positions;
  const areaVector = (a, b, c) => {
    const ax = P[a * 3], ay = P[a * 3 + 1], az = P[a * 3 + 2];
    const bx = P[b * 3] - ax, by = P[b * 3 + 1] - ay, bz = P[b * 3 + 2] - az;
    const cx = P[c * 3] - ax, cy = P[c * 3 + 1] - ay, cz = P[c * 3 + 2] - az;
    return [by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx];
  };

  for (let c = 0; c < contours.length; c++) {
    const contour = contours[c];
    const n = contour.length;
    const arc = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      const a = contour[i], b = contour[(i + 1) % n];
      arc[i + 1] = arc[i] + Math.hypot(b[0] - a[0], b[1] - a[1]);
    }
    for (let k = 0; k < slices.length - 1; k++) {
      const lower = slices[k], upper = slices[k + 1];
      const v0 = (wMax - lower.w) / depth, v1 = (wMax - upper.w) / depth;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const u0 = arc[i] / arc[n], u1 = arc[i + 1] / arc[n];
        const p00 = put(lower.contours[c][i], lower.w, u0, v0);
        const p10 = put(lower.contours[c][j], lower.w, u1, v0);
        const p11 = put(upper.contours[c][j], upper.w, u1, v1);
        const p01 = put(upper.contours[c][i], upper.w, u0, v1);
        const t0 = areaVector(p00, p10, p11), t1 = areaVector(p00, p11, p01);
        const nx = t0[0] + t1[0], ny = t0[1] + t1[1], nz = t0[2] + t1[2];
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (!(len > 0)) { count -= 4; continue; }
        for (let o = p00 * 3; o < count * 3; o += 3) {
          normals[o] = nx / len; normals[o + 1] = ny / len; normals[o + 2] = nz / len;
        }
        // A bevel can shrink an edge to nothing, which leaves one triangle of the quad
        if (t0[0] || t0[1] || t0[2]) indices.push(p00, p10, p11);
        if (t1[0] || t1[1] || t1[2]) indices.push(p00, p11, p01);
      }
    }
  }

  return buildMeshData({
    positions: positions.slice(0, count * 3),
    normals: normals.slice(0, count * 3),
    uvs: uvs.slice(0, count * 2),
    indices,
    computeDerivatives,
  });
}

// ============================================================================
// 3. LOFT SPLINE (Multi-section hull / wing / fuselage lofting with arc-length UVs)
// ============================================================================
function resampleRing3D(ring, targetCount, closedRing) {
  if (ring.length === targetCount) return ring.map((p) => [p[0], p[1], p[2]]);
  const segCount = closedRing ? ring.length : ring.length - 1;
  const cum = new Float64Array(segCount + 1);
  for (let i = 0; i < segCount; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    cum[i + 1] = cum[i] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const total = Math.max(cum[segCount], 1e-6);
  const out = [];
  const denom = closedRing ? targetCount : Math.max(1, targetCount - 1);
  for (let k = 0; k < targetCount; k++) {
    const dist = (k / denom) * total;
    let s = 0;
    while (s < segCount - 1 && cum[s + 1] < dist) s++;
    const segLen = Math.max(cum[s + 1] - cum[s], 1e-8);
    const t = clamp((dist - cum[s]) / segLen, 0, 1);
    const a = ring[s];
    const b = ring[(s + 1) % ring.length];
    out.push([
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
    ]);
  }
  return out;
}

export const LOFT_OPTS = new Set(['closed', 'ringClosed', 'capStart', 'capEnd', 'creaseAngleDeg']);

function newellNormal3D(ring) {
  let nx = 0, ny = 0, nz = 0;
  const n = ring.length;
  const o = ring[0];
  for (let i = 0; i < n; i++) {
    const a = ring[i], b = ring[(i + 1) % n];
    nx += (a[1] - b[1]) * (a[2] + b[2] - 2 * o[2]);
    ny += (a[2] - b[2]) * (a[0] + b[0] - 2 * o[0]);
    nz += (a[0] - b[0]) * (a[1] + b[1] - 2 * o[1]);
  }
  const l = Math.hypot(nx, ny, nz);
  return l > 0 ? [nx / l, ny / l, nz / l] : null;
}

/**
 * Which way is right and up for a picture on a flat end facing the unit vector `f`: upright, or on
 * a top or bottom end the way `bevelBox` has it.
 */
function imageAxes(f) {
  const ref = Math.abs(f[1]) < 0.9 ? [0, 1, 0] : [0, 0, -Math.sign(f[1])];
  const right = [ref[1] * f[2] - ref[2] * f[1], ref[2] * f[0] - ref[0] * f[2], ref[0] * f[1] - ref[1] * f[0]];
  const l = Math.hypot(...right);
  for (let k = 0; k < 3; k++) right[k] /= l;
  return { right, up: [f[1] * right[2] - f[2] * right[1], f[2] * right[0] - f[0] * right[2], f[0] * right[1] - f[1] * right[0]] };
}

/**
 * Close a loft end with the ring's own points, so the cap meets the side walls exactly even when
 * the ring is not flat. The plane is only used to choose the triangles.
 */
function appendRingCap(ring, reversed, positions, normals, uvs, indices) {
  const N = newellNormal3D(ring);
  if (!N) return; // collapsed to a point or a line: nothing to close
  const facing = reversed ? -1 : 1;
  const { right, up: V } = imageAxes(N.map((c) => c * facing));
  const U = right.map((c) => c * facing);

  const flat = ring.map((p) => {
    const d = [p[0] - ring[0][0], p[1] - ring[0][1], p[2] - ring[0][2]];
    return [d[0] * U[0] + d[1] * U[1] + d[2] * U[2], d[0] * V[0] + d[1] * V[1] + d[2] * V[2]];
  });
  const triangles = triangulateContours([flat]);
  if (reversed) triangles.reverse();

  const { minX, minY, maxX, maxY } = boundsOf(flat);
  const capNormals = computeNormals(new Float32Array(ring.flat()), new Uint32Array(triangles));
  const base = positions.length / 3;
  ring.forEach((p, i) => {
    positions.push(p[0], p[1], p[2]);
    normals.push(capNormals[i * 3], capNormals[i * 3 + 1], capNormals[i * 3 + 2]);
    const u = (flat[i][0] - minX) / (maxX - minX);
    uvs.push(reversed ? 1 - u : u, (maxY - flat[i][1]) / (maxY - minY));
  });
  for (const t of triangles) indices.push(base + t);
}

export function loftSpline(rings3D, opts = {}) {
  validateOpts('loftSpline', opts, LOFT_OPTS);
  const {
    closed = false,
    ringClosed = true,
    capStart = false,
    capEnd = false,
    creaseAngleDeg = 65,
  } = opts || {};

  if ((capStart || capEnd) && (closed || !ringClosed)) {
    warnOnce('loftSpline: capStart and capEnd only apply to an open loft of closed rings (closed: false, ringClosed: true), so they were ignored.');
  }
  if (!Array.isArray(rings3D) || rings3D.length < 2) {
    throw new RangeError('loftSpline requires at least 2 cross-section rings');
  }

  // Strip duplicate closing vertex on each ring if present, validate finite coords, unify count
  const cleanedRings = rings3D.map((r) => {
    if (!Array.isArray(r) || r.length < 2) {
      throw new RangeError('loftSpline: each cross-section ring requires at least 2 points');
    }
    const arr = r.map(pt3);
    if (ringClosed && arr.length > 2) {
      const a = arr[0], b = arr[arr.length - 1];
      if (Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-6) arr.pop();
    }
    return arr;
  });

  const ringN = Math.max(...cleanedRings.map((r) => r.length));
  const rings = cleanedRings.map((r) => resampleRing3D(r, ringN, ringClosed));
  const numRings = rings.length;
  const ringSteps = closed ? numRings : numRings - 1;
  const segCols = ringClosed ? ringN : ringN - 1;

  // Compute longitudinal V arc-length along ring centroids
  const centroids = rings.map((r) => {
    let cx = 0, cy = 0, cz = 0;
    for (const p of r) { cx += p[0]; cy += p[1]; cz += p[2]; }
    return [cx / r.length, cy / r.length, cz / r.length];
  });
  const vArc = new Float64Array(ringSteps + 1);
  for (let i = 0; i < ringSteps; i++) {
    const a = centroids[i];
    const b = centroids[(i + 1) % numRings];
    vArc[i + 1] = vArc[i] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const totalV = Math.max(vArc[ringSteps], 1e-6);

  // Compute per-ring perimeter U coordinates
  const ringUCoords = [];
  for (let rIdx = 0; rIdx <= ringSteps; rIdx++) {
    const ring = rings[rIdx % numRings];
    const uArc = new Float64Array(segCols + 1);
    for (let j = 1; j <= segCols; j++) {
      const a = ring[(j - 1) % ringN];
      const b = ring[j % ringN];
      uArc[j] = uArc[j - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    }
    const totalU = Math.max(uArc[segCols], 1e-6);
    const normU = new Float64Array(segCols + 1);
    for (let j = 0; j <= segCols; j++) normU[j] = uArc[j] / totalU;
    ringUCoords.push(normU);
  }

  // Area-weighted normal of each quad, plus its unit length copy for the crease test
  const quadCount = ringSteps * segCols;
  const quadN = new Float64Array(quadCount * 3);
  const quadU = new Float64Array(quadCount * 3);
  const origin = centroids[0];
  let outwardScore = 0; // open ribbons: do faces look away from their own middle line?
  let volume = 0; // closed rings: six times the enclosed volume
  const addVolume = (a, b, c) => {
    const ax = a[0] - origin[0], ay = a[1] - origin[1], az = a[2] - origin[2];
    const bx = b[0] - origin[0], by = b[1] - origin[1], bz = b[2] - origin[2];
    const cx = c[0] - origin[0], cy = c[1] - origin[1], cz = c[2] - origin[2];
    volume += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
  };
  for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
    const ring0 = rings[rIdx];
    const ring1 = rings[(rIdx + 1) % numRings];
    const c = centroids[rIdx];
    for (let j = 0; j < segCols; j++) {
      const p00 = ring0[j];
      const p10 = ring0[(j + 1) % ringN];
      const p11 = ring1[(j + 1) % ringN];
      const p01 = ring1[j];
      // Cross product of the diagonals = sum of both triangles
      const dx = p11[0] - p00[0], dy = p11[1] - p00[1], dz = p11[2] - p00[2];
      const ex = p01[0] - p10[0], ey = p01[1] - p10[1], ez = p01[2] - p10[2];
      const nx = dy * ez - dz * ey, ny = dz * ex - dx * ez, nz = dx * ey - dy * ex;
      const l = Math.hypot(nx, ny, nz);
      const q = (rIdx * segCols + j) * 3;
      quadN[q] = nx; quadN[q + 1] = ny; quadN[q + 2] = nz;
      if (l > 0) { quadU[q] = nx / l; quadU[q + 1] = ny / l; quadU[q + 2] = nz / l; }
      outwardScore += nx * ((p00[0] + p10[0] + p11[0] + p01[0]) * 0.25 - c[0])
        + ny * ((p00[1] + p10[1] + p11[1] + p01[1]) * 0.25 - c[1])
        + nz * ((p00[2] + p10[2] + p11[2] + p01[2]) * 0.25 - c[2]);
      addVolume(p00, p10, p11);
      addVolume(p00, p11, p01);
      if (!closed && rIdx === 0) addVolume(centroids[0], p10, p00);
      if (!closed && rIdx === ringSteps - 1) addVolume(centroids[numRings - 1], p01, p11);
    }
  }

  const flipped = (ringClosed ? volume : outwardScore) < 0;
  if (flipped) {
    for (let i = 0; i < quadN.length; i++) { quadN[i] = -quadN[i]; quadU[i] = -quadU[i]; }
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  // The top of a picture is at the higher end, or at the last ring when both are level. It runs
  // left to right seen from outside, whichever way round the rings were given.
  const startsOnTop = !closed && centroids[0][1] > centroids[numRings - 1][1];
  const mirrored = flipped !== startsOnTop;

  // Every face corner averages the faces around its point that lie within the crease angle of the
  // face itself. Corners that average the same faces share one vertex, so an edge can be hard on
  // one ring and smooth on the next.
  const cosCrease = Math.cos((clamp(creaseAngleDeg, 0, 180) * Math.PI) / 180) - 1e-9;
  const shared = new Map();
  const corner = (row, col, own) => {
    let used = 0, sx = 0, sy = 0, sz = 0;
    for (let k = 0; k < 4; k++) {
      let r = row - (k >> 1), c = col - (k & 1);
      if (closed) r = (r + ringSteps) % ringSteps;
      if (ringClosed) c = (c + segCols) % segCols;
      if (r < 0 || r >= ringSteps || c < 0 || c >= segCols) continue;
      const q = (r * segCols + c) * 3;
      if (quadU[q] * quadU[own] + quadU[q + 1] * quadU[own + 1] + quadU[q + 2] * quadU[own + 2] < cosCrease) continue;
      used |= 1 << k;
      sx += quadN[q]; sy += quadN[q + 1]; sz += quadN[q + 2];
    }
    const key = (row * (segCols + 1) + col) * 16 + used;
    let id = shared.get(key);
    if (id === undefined) {
      id = positions.length / 3;
      shared.set(key, id);
      const p = rings[row % numRings][col % ringN];
      const l = Math.hypot(sx, sy, sz);
      positions.push(p[0], p[1], p[2]);
      normals.push(sx / l, sy / l, sz / l);
      const u = ringUCoords[row][col], v = vArc[row] / totalV;
      uvs.push(mirrored ? 1 - u : u, startsOnTop ? v : 1 - v);
    }
    return id;
  };
  const isFlat = (q) => !(quadU[q] || quadU[q + 1] || quadU[q + 2]);
  const samePoint = (a, b) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];

  // Vertices first, ring by ring
  for (let row = 0; row <= ringSteps; row++) {
    for (let col = 0; col <= segCols; col++) {
      for (let k = 0; k < 4; k++) {
        const r = row - (k >> 1), c = col - (k & 1);
        const q = (r * segCols + c) * 3;
        if (r >= 0 && r < ringSteps && c >= 0 && c < segCols && !isFlat(q)) corner(row, col, q);
      }
    }
  }

  for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
    const ring0 = rings[rIdx], ring1 = rings[(rIdx + 1) % numRings];
    for (let j = 0; j < segCols; j++) {
      const own = (rIdx * segCols + j) * 3;
      if (isFlat(own)) continue;
      const a0 = corner(rIdx, j, own), a1 = corner(rIdx, j + 1, own);
      const b0 = corner(rIdx + 1, j, own), b1 = corner(rIdx + 1, j + 1, own);
      // An edge that shrinks to a point leaves one triangle of the quad
      const next = (j + 1) % ringN;
      if (!samePoint(ring0[j], ring0[next])) indices.push(a0, flipped ? b1 : a1, flipped ? a1 : b1);
      if (!samePoint(ring1[j], ring1[next])) indices.push(a0, flipped ? b0 : b1, flipped ? b1 : b0);
    }
  }

  if (!closed && ringClosed) {
    if (capStart) appendRingCap(rings[0], !flipped, positions, normals, uvs, indices);
    if (capEnd) appendRingCap(rings[numRings - 1], flipped, positions, normals, uvs, indices);
  }

  return buildMeshData({ positions, normals, uvs, indices, computeDerivatives: true });
}

export const TUBE_OPTS = new Set(['radialSegs', 'closed', 'radiusFn', 'capEnds', 'smooth', 'subdivisions', 'miterLimit']);

function sampleCatmullRom3D(pts, closed, subdivisions) {
  const n = pts.length;
  if (n < 3 || subdivisions <= 1) return pts;
  const out = [];
  const segCount = closed ? n : n - 1;
  const get = (idx) => {
    if (closed) return pts[((idx % n) + n) % n];
    return pts[clamp(idx, 0, n - 1)];
  };
  for (let i = 0; i < segCount; i++) {
    const p0 = get(i - 1), p1 = get(i), p2 = get(i + 1), p3 = get(i + 2);
    const steps = subdivisions;
    const limit = (!closed && i === segCount - 1) ? steps : steps - 1;
    for (let s = 0; s <= limit; s++) {
      const t = s / steps;
      const t2 = t * t, t3 = t2 * t;
      const x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
      const y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
      const z = 0.5 * ((2 * p1[2]) + (-p0[2] + p2[2]) * t + (2 * p0[2] - 5 * p1[2] + 4 * p2[2] - p3[2]) * t2 + (-p0[2] + 3 * p1[2] - 3 * p2[2] + p3[2]) * t3);
      out.push([x, y, z]);
    }
  }
  return out;
}

// ============================================================================
// 4. TUBE SPLINE (Parallel Transport / Bishop Frames + Mitred Corners + Optional Catmull-Rom)
// ============================================================================
export function tubeSpline(pathPoints3D, radius = 0.05, opts = {}) {
  if (typeof radius !== 'number' || !Number.isFinite(radius) || radius <= 0) {
    throw new TypeError(
      `tubeSpline(pathPoints3D, radius, opts): radius must be a positive finite number, got ${typeof radius === 'object' ? JSON.stringify(radius) : radius}`
    );
  }
  validateOpts('tubeSpline', opts, TUBE_OPTS);
  if (opts?.radiusFn != null && typeof opts.radiusFn !== 'function') {
    throw new TypeError('tubeSpline: radiusFn must be a function (t) => radius, with t from 0 to 1');
  }
  const {
    radialSegs = 12,
    closed = false,
    radiusFn = null,
    capEnds = true,
    smooth = false,
    subdivisions = smooth ? 6 : 1,
    miterLimit = 3.5,
  } = opts || {};

  if (!Array.isArray(pathPoints3D) || pathPoints3D.length < 2) {
    throw new RangeError('tubeSpline requires at least 2 path points');
  }

  const rawPts = pathPoints3D.map(pt3);
  // Deduplicate adjacent identical path points
  let pts = [rawPts[0]];
  for (let i = 1; i < rawPts.length; i++) {
    const prev = pts[pts.length - 1];
    const p = rawPts[i];
    if (Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]) > 1e-12) {
      pts.push(p);
    }
  }
  if (closed && pts.length > 2) {
    const a = pts[0], b = pts[pts.length - 1];
    if (Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-12) pts.pop();
  }
  if (pts.length < 2) {
    throw new RangeError('tubeSpline requires at least 2 distinct path points');
  }

  const rSegs = Math.max(3, Math.round(radialSegs));
  checkAmount('tubeSpline', { radialSegs, subdivisions, 'path points': pts.length }, (rSegs + 1) * pts.length * Math.max(1, subdivisions));
  if (subdivisions > 1 && pts.length >= 3) {
    pts = sampleCatmullRom3D(pts, closed, Math.round(subdivisions));
  }

  const n = pts.length;
  const segCount = closed ? n : n - 1;

  // Arc lengths & per-segment unit directions
  const arc = new Float64Array(segCount + 1);
  const segDirs = new Array(segCount);
  for (let i = 0; i < segCount; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    const l = Math.hypot(dx, dy, dz);
    arc[i + 1] = arc[i] + l;
    segDirs[i] = l > 0 ? [dx / l, dy / l, dz / l] : [0, 1, 0];
  }
  const totalLen = Math.max(arc[segCount], 1e-12);

  // Vertex bisector tangents & in-plane corner mitre axes
  const tangents = new Array(n);
  const miterAxes = new Array(n);
  const miterScales = new Float64Array(n);
  miterScales.fill(1);

  for (let i = 0; i < n; i++) {
    if (!closed && i === 0) {
      tangents[i] = segDirs[0];
      miterAxes[i] = null;
    } else if (!closed && i === n - 1) {
      tangents[i] = segDirs[segCount - 1];
      miterAxes[i] = null;
    } else {
      const dIn = segDirs[(i - 1 + segCount) % segCount];
      const dOut = segDirs[i % segCount];
      let tx = dIn[0] + dOut[0], ty = dIn[1] + dOut[1], tz = dIn[2] + dOut[2];
      const tl = Math.hypot(tx, ty, tz);
      const dotIO = clamp(dIn[0] * dOut[0] + dIn[1] * dOut[1] + dIn[2] * dOut[2], -1, 1);
      const cosHalf = Math.sqrt(Math.max(0, (1 + dotIO) * 0.5));
      if (tl > 1e-9) {
        tangents[i] = [tx / tl, ty / tl, tz / tl];
      } else {
        // Exact 180-deg hairpin fallback: keep perpendicular to dIn
        tangents[i] = dIn;
      }
      // In-plane bend axis M = normalize(dOut - dIn) lies strictly in the mitre plane (M . T == 0)
      let mx = dOut[0] - dIn[0], my = dOut[1] - dIn[1], mz = dOut[2] - dIn[2];
      const ml = Math.hypot(mx, my, mz);
      if (ml > 1e-7 && cosHalf < 0.99999) {
        miterAxes[i] = [mx / ml, my / ml, mz / ml];
        miterScales[i] = Math.min(miterLimit, 1 / Math.max(cosHalf, 1e-4));
      } else {
        miterAxes[i] = null;
      }
    }
  }

  // Initial orthonormal frame (T0, N0, B0)
  const T0 = tangents[0];
  const ref = Math.abs(T0[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let nx = T0[1] * ref[2] - T0[2] * ref[1];
  let ny = T0[2] * ref[0] - T0[0] * ref[2];
  let nz = T0[0] * ref[1] - T0[1] * ref[0];
  let nl = Math.hypot(nx, ny, nz) || 1;
  nx /= nl; ny /= nl; nz /= nl;

  const normalsF = [[nx, ny, nz]];
  const binormalsF = [[
    T0[1] * nz - T0[2] * ny,
    T0[2] * nx - T0[0] * nz,
    T0[0] * ny - T0[1] * nx,
  ]];

  // Parallel transport along path (minimal rotation quaternion / Rodrigues step)
  const transport = (prevT, nextT, prevN) => {
    const ax = prevT[1] * nextT[2] - prevT[2] * nextT[1];
    const ay = prevT[2] * nextT[0] - prevT[0] * nextT[2];
    const az = prevT[0] * nextT[1] - prevT[1] * nextT[0];
    const sinA = Math.hypot(ax, ay, az);
    const cosA = clamp(prevT[0] * nextT[0] + prevT[1] * nextT[1] + prevT[2] * nextT[2], -1, 1);
    let rx = prevN[0], ry = prevN[1], rz = prevN[2];
    if (sinA > 1e-7) {
      const kx = ax / sinA, ky = ay / sinA, kz = az / sinA;
      const kDotN = kx * rx + ky * ry + kz * rz;
      const cx = ky * rz - kz * ry;
      const cy = kz * rx - kx * rz;
      const cz = kx * ry - ky * rx;
      const oneMinusCos = 1 - cosA;
      rx = rx * cosA + cx * sinA + kx * kDotN * oneMinusCos;
      ry = ry * cosA + cy * sinA + ky * kDotN * oneMinusCos;
      rz = rz * cosA + cz * sinA + kz * kDotN * oneMinusCos;
    }
    // Re-orthogonalize against nextT
    const d = rx * nextT[0] + ry * nextT[1] + rz * nextT[2];
    rx -= d * nextT[0]; ry -= d * nextT[1]; rz -= d * nextT[2];
    const l = Math.hypot(rx, ry, rz) || 1;
    return [rx / l, ry / l, rz / l];
  };

  for (let i = 1; i < n; i++) {
    const N = transport(tangents[i - 1], tangents[i], normalsF[i - 1]);
    const T = tangents[i];
    const B = [T[1] * N[2] - T[2] * N[1], T[2] * N[0] - T[0] * N[2], T[0] * N[1] - T[1] * N[0]];
    normalsF.push(N);
    binormalsF.push(B);
  }

  // Smooth twist closure if closed loop
  if (closed && n >= 3) {
    const Nclose = transport(tangents[n - 1], tangents[0], normalsF[n - 1]);
    const dotN = clamp(Nclose[0] * normalsF[0][0] + Nclose[1] * normalsF[0][1] + Nclose[2] * normalsF[0][2], -1, 1);
    const dotB = Nclose[0] * binormalsF[0][0] + Nclose[1] * binormalsF[0][1] + Nclose[2] * binormalsF[0][2];
    const twistErr = Math.atan2(dotB, dotN);
    for (let i = 1; i < n; i++) {
      const ang = -twistErr * (arc[i] / totalLen);
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const N = normalsF[i], B = binormalsF[i];
      normalsF[i] = [N[0] * ca + B[0] * sa, N[1] * ca + B[1] * sa, N[2] * ca + B[2] * sa];
      binormalsF[i] = [-N[0] * sa + B[0] * ca, -N[1] * sa + B[1] * ca, -N[2] * sa + B[2] * ca];
    }
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  // The top of a picture is at the higher end, or at the last point when both are level
  const startsOnTop = !closed && pts[0][1] > pts[n - 1][1];

  const ringRadius = Array.from(arc, (length, i) => {
    const r = radiusFn ? radiusFn(length / totalLen, i) : radius;
    if (!(r >= 0 && r < Infinity)) throw new RangeError(`tubeSpline: radiusFn must return a radius of 0 or more, got ${r} at t = ${length / totalLen}`);
    return r;
  });

  for (let sIdx = 0; sIdx <= segCount; sIdx++) {
    const pIdx = sIdx % n;
    const p = pts[pIdx];
    const N = normalsF[pIdx];
    const B = binormalsF[pIdx];
    const M = miterAxes[pIdx];
    const mScale = miterScales[pIdx];
    const t = arc[sIdx] / totalLen;
    const rad = ringRadius[sIdx];
    const T = tangents[pIdx];
    // How fast the radius grows along the path leans the normals back
    const prev = closed && sIdx === 0 ? segCount - 1 : Math.max(sIdx - 1, 0);
    const next = closed && sIdx === segCount ? 1 : Math.min(sIdx + 1, segCount);
    const slope = (ringRadius[next] - ringRadius[prev]) / ((arc[next] - arc[prev] + totalLen) % totalLen || totalLen);

    for (let j = 0; j <= rSegs; j++) {
      const u = j / rSegs;
      const phi = ((j % rSegs) / rSegs) * Math.PI * 2;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const rx = cp * N[0] + sp * B[0];
      const ry = cp * N[1] + sp * B[1];
      const rz = cp * N[2] + sp * B[2];
      // Stretch along the in-plane bend axis M by 1/cos(halfAngle) so the circular cross-section
      // maintains full radius `rad` through sharp corners without pinching!
      let ox = rx, oy = ry, oz = rz;
      if (M && mScale > 1.0001) {
        const projM = rx * M[0] + ry * M[1] + rz * M[2];
        const extra = projM * (mScale - 1);
        ox += M[0] * extra;
        oy += M[1] * extra;
        oz += M[2] * extra;
      }
      positions.push(p[0] + rad * ox, p[1] + rad * oy, p[2] + rad * oz);
      const nl = Math.hypot(1, slope);
      normals.push((rx - slope * T[0]) / nl, (ry - slope * T[1]) / nl, (rz - slope * T[2]) / nl);
      uvs.push(startsOnTop ? 1 - u : u, startsOnTop ? t : 1 - t);
    }
  }

  const stride = rSegs + 1;
  for (let sIdx = 0; sIdx < segCount; sIdx++) {
    const row0 = sIdx * stride;
    const row1 = (sIdx + 1) * stride;
    for (let j = 0; j < rSegs; j++) {
      const a0 = row0 + j, a1 = a0 + 1;
      const b0 = row1 + j, b1 = b0 + 1;
      if (ringRadius[sIdx] > 0) indices.push(a0, a1, b1);
      if (ringRadius[sIdx + 1] > 0) indices.push(a0, b1, b0);
    }
  }

  // Optional end caps
  if (!closed && capEnds) {
    for (const end of [0, 1]) {
      const at = end ? n - 1 : 0, p = pts[at], N = normalsF[at], B = binormalsF[at];
      const rad = ringRadius[end ? segCount : 0];
      if (rad === 0) continue;
      const facing = tangents[at].map((c) => (end ? c : -c));
      const { right, up } = imageAxes(facing);
      const cIdx = positions.length / 3;
      positions.push(p[0], p[1], p[2]);
      normals.push(...facing);
      uvs.push(0.5, 0.5);
      const rim = cIdx + 1;
      for (let j = 0; j <= rSegs; j++) {
        const phi = ((j % rSegs) / rSegs) * Math.PI * 2;
        const cp = Math.cos(phi), sp = Math.sin(phi);
        const d = [0, 1, 2].map((k) => cp * N[k] + sp * B[k]);
        positions.push(p[0] + rad * d[0], p[1] + rad * d[1], p[2] + rad * d[2]);
        normals.push(...facing);
        uvs.push(
          0.5 + 0.5 * (d[0] * right[0] + d[1] * right[1] + d[2] * right[2]),
          0.5 - 0.5 * (d[0] * up[0] + d[1] * up[1] + d[2] * up[2])
        );
      }
      for (let j = 0; j < rSegs; j++) {
        if (end) indices.push(cIdx, rim + j, rim + j + 1);
        else indices.push(cIdx, rim + j + 1, rim + j);
      }
    }
  }

  return buildMeshData({
    positions,
    normals,
    uvs,
    indices,
    computeDerivatives: true,
  });
}
