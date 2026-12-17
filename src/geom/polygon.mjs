// @gelatin/engine/geom/polygon — 2D polygon analysis, Clipper2-style offsetting,
// concave half-plane clipping, and Eberly + Earcut + Lawson CDT triangulation.

import { clamp, polygonArea } from '../core/index.mjs';
import { validateOpts } from './util.mjs';

export { polygonArea };

export function pt2(p) {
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

export function cleanPolygon2D(rawPts, eps = 1e-9) {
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

export function cross2(ax, ay, bx, by, cx, cy) {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

export function boundsOf2D(points) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of points) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { minX, minY, maxX, maxY };
}

function pointInRing2D(px, py, poly) {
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

/**
 * True when 2D point `pt` lies inside `polygon` and outside every ring in optional `holes`.
 */
export function pointInPolygon(pt, polygon, holes = null) {
  const [px, py] = pt2(pt);
  if (!Array.isArray(polygon) || polygon.length < 3) return false;
  const ring = typeof polygon[0][0] === 'number' ? polygon : polygon.map(pt2);
  if (!pointInRing2D(px, py, ring)) return false;
  if (holes && holes.length) {
    for (const h of holes) {
      if (!Array.isArray(h) || h.length < 3) continue;
      const hr = typeof h[0][0] === 'number' ? h : h.map(pt2);
      if (pointInRing2D(px, py, hr)) return false;
    }
  }
  return true;
}

export function pointToSegDist2D(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const d2 = dx * dx + dy * dy;
  const t = d2 > 1e-24 ? clamp(((px - ax) * dx + (py - ay) * dy) / d2, 0, 1) : 0;
  return Math.hypot(px - (ax + dx * t), py - (ay + dy * t));
}

function distToPolyEdges(px, py, poly) {
  let best = Infinity;
  for (let i = 0, n = poly.length; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n];
    const d = pointToSegDist2D(px, py, a[0], a[1], b[0], b[1]);
    if (d < best) best = d;
  }
  return best;
}

export function segsIntersect2D(a, b, c, d, eps = 1e-10) {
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

function pointInTriangle2D(px, py, ax, ay, bx, by, cx, cy, eps = 1e-12) {
  const c1 = cross2(ax, ay, bx, by, px, py);
  const c2 = cross2(bx, by, cx, cy, px, py);
  const c3 = cross2(cx, cy, ax, ay, px, py);
  return c1 >= -eps && c2 >= -eps && c3 >= -eps;
}

function inCircle2D(ax, ay, bx, by, cx, cy, dx, dy) {
  const adx = ax - dx, ady = ay - dy;
  const bdx = bx - dx, bdy = by - dy;
  const cdx = cx - dx, cdy = cy - dy;
  return (adx * adx + ady * ady) * (bdx * cdy - cdx * bdy)
       + (bdx * bdx + bdy * bdy) * (cdx * ady - adx * cdy)
       + (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady);
}

/**
 * Lawson edge-flipping Constrained Delaunay Refinement on a valid CCW triangulation.
 * Preserves every constrained contour edge while eliminating needle triangles.
 */
function lawsonFlip(vertices, triangles, constrained) {
  const tCount = (triangles.length / 3) | 0;
  if (tCount < 2) return triangles;
  const vCount = vertices.length;
  const tri = new Int32Array(triangles);
  const opp = new Int32Array(tCount * 3).fill(-1);
  const edgeMap = new Map();

  for (let t = 0; t < tCount; t++) {
    for (let k = 0; k < 3; k++) {
      const he = t * 3 + k;
      const a = tri[he], b = tri[t * 3 + ((k + 1) % 3)];
      const lo = a < b ? a : b, hi = a < b ? b : a;
      if (constrained.has(lo * vCount + hi)) continue;
      const twin = edgeMap.get(b * vCount + a);
      if (twin !== undefined) {
        opp[he] = twin;
        opp[twin] = he;
      } else {
        edgeMap.set(a * vCount + b, he);
      }
    }
  }

  const stack = new Int32Array(tCount * 6);
  const inStack = new Uint8Array(tCount * 3);
  let sp = 0;
  const push = (he) => {
    if (he >= 0 && opp[he] >= 0 && !inStack[he] && sp < stack.length) {
      inStack[he] = 1;
      stack[sp++] = he;
    }
  };
  for (let he = 0; he < tCount * 3; he++) {
    if (opp[he] > he) push(he);
  }

  let flips = 0;
  const maxFlips = tCount * 10;
  while (sp > 0 && flips < maxFlips) {
    const he = stack[--sp];
    inStack[he] = 0;
    const twin = opp[he];
    if (twin < 0) continue;

    const t1 = (he / 3) | 0, k1 = he % 3;
    const t2 = (twin / 3) | 0, k2 = twin % 3;
    const a = tri[t1 * 3 + k1];
    const b = tri[t1 * 3 + ((k1 + 1) % 3)];
    const c = tri[t1 * 3 + ((k1 + 2) % 3)];
    const d = tri[t2 * 3 + ((k2 + 2) % 3)];
    if (c === d) continue;

    const va = vertices[a], vb = vertices[b], vc = vertices[c], vd = vertices[d];
    // Strict convexity of flipped triangles (a, d, c) and (b, c, d)
    if (cross2(va[0], va[1], vd[0], vd[1], vc[0], vc[1]) <= 1e-12) continue;
    if (cross2(vb[0], vb[1], vc[0], vc[1], vd[0], vd[1]) <= 1e-12) continue;
    const ic = inCircle2D(va[0], va[1], vb[0], vb[1], vc[0], vc[1], vd[0], vd[1]);
    if (ic <= 1e-11) {
      // Break cocircular ties (e.g. regular circles) by preferring strictly shorter diagonals
      if (ic < -1e-11) continue;
      const oldD2 = (vb[0] - va[0]) ** 2 + (vb[1] - va[1]) ** 2;
      const newD2 = (vd[0] - vc[0]) ** 2 + (vd[1] - vc[1]) ** 2;
      if (newD2 >= oldD2 * 0.999) continue;
    }

    const nBC = opp[t1 * 3 + ((k1 + 1) % 3)];
    const nCA = opp[t1 * 3 + ((k1 + 2) % 3)];
    const nAD = opp[t2 * 3 + ((k2 + 1) % 3)];
    const nDB = opp[t2 * 3 + ((k2 + 2) % 3)];

    const e10 = t1 * 3, e11 = e10 + 1, e12 = e10 + 2;
    const e20 = t2 * 3, e21 = e20 + 1, e22 = e20 + 2;
    tri[e10] = a; tri[e11] = d; tri[e12] = c;
    tri[e20] = b; tri[e21] = c; tri[e22] = d;

    opp[e10] = nAD; if (nAD >= 0) opp[nAD] = e10;
    opp[e11] = e21; opp[e21] = e11;
    opp[e12] = nCA; if (nCA >= 0) opp[nCA] = e12;
    opp[e20] = nBC; if (nBC >= 0) opp[nBC] = e20;
    opp[e22] = nDB; if (nDB >= 0) opp[nDB] = e22;

    push(e10); push(e12); push(e20); push(e22);
    flips++;
  }

  return Array.from(tri);
}

/**
 * Triangulate contours[0] (CCW) minus the other contours (CW) without dropping a point.
 * Uses Eberly hole bridging + spatially-accelerated Earcut + Lawson Constrained Delaunay edge-flipping.
 * Returns CCW triangles that index the concatenated contour points.
 */
export function triangulateContours(contours) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of contours[0]) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const span = Math.max(maxX - minX, maxY - minY);
  if (!(span > 0)) return [];
  const toUnit = (p) => [(p[0] - minX) / span, (p[1] - minY) / span];
  const outer = contours[0].map(toUnit);
  const holes = contours.slice(1).map((h) => h.map(toUnit));

  const vertices = outer.slice();
  const chain = outer.map((_, idx) => idx);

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

  // Record constrained boundary edges (outer + all holes) for Lawson CDT preservation
  const vTotal = vertices.length;
  const constrained = new Set();
  const markRing = (start, len) => {
    for (let i = 0; i < len; i++) {
      const a = start + i, b = start + ((i + 1) % len);
      constrained.add((a < b ? a : b) * vTotal + (a < b ? b : a));
    }
  };
  markRing(0, outer.length);
  for (const hi of holeInfos) markRing(hi.baseIdx, hi.len);

  for (const hInfo of holeInfos) {
    const mVert = hInfo.baseIdx + hInfo.maxLocal;
    const mx = vertices[mVert][0], my = vertices[mVert][1];

    let bestIx = Infinity, bestEdgePos = -1, hitVertexPos = -1;
    const n = chain.length;

    for (let i = 0; i < n; i++) {
      const a = vertices[chain[i]], b = vertices[chain[(i + 1) % n]];
      if ((a[1] <= my && b[1] > my) || (a[1] < my && b[1] >= my)) {
        const t = (my - a[1]) / (b[1] - a[1]);
        const ix = a[0] + t * (b[0] - a[0]);
        if (ix >= mx - 1e-11 && ix < bestIx) {
          bestIx = ix; bestEdgePos = i;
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
      const i0 = bestEdgePos, i1 = (bestEdgePos + 1) % n;
      const p0 = vertices[chain[i0]], p1 = vertices[chain[i1]];
      let candPos = p0[0] >= p1[0] ? i0 : i1;
      const px = vertices[chain[candPos]][0], py = vertices[chain[candPos]][1];

      let bestAngle = Infinity, bestDist2 = Infinity;
      const triAreaSign = cross2(mx, my, bestIx, my, px, py);
      for (let i = 0; i < n; i++) {
        if (i === candPos) continue;
        const r = vertices[chain[i]];
        if (r[0] < mx - 1e-11) continue;
        const prev = vertices[chain[(i - 1 + n) % n]], next = vertices[chain[(i + 1) % n]];
        if (cross2(prev[0], prev[1], r[0], r[1], next[0], next[1]) > 1e-11) continue;

        const inside = triAreaSign >= 0
          ? pointInTriangle2D(r[0], r[1], mx, my, bestIx, my, px, py, 1e-11)
          : pointInTriangle2D(r[0], r[1], mx, my, px, py, bestIx, my, 1e-11);
        if (!inside) continue;

        const dx = r[0] - mx, dy = Math.abs(r[1] - my);
        const ang = Math.atan2(dy, Math.max(dx, 1e-12));
        const d2 = dx * dx + dy * dy;
        if (ang < bestAngle - 1e-10 || (Math.abs(ang - bestAngle) <= 1e-10 && d2 < bestDist2)) {
          bestAngle = ang; bestDist2 = d2; candPos = i;
        }
      }
      bridgePos = candPos;
    } else {
      let bestD2 = Infinity;
      for (let i = 0; i < n; i++) {
        const v = vertices[chain[i]];
        const d2 = (v[0] - mx) ** 2 + (v[1] - my) ** 2;
        if (d2 < bestD2) { bestD2 = d2; bridgePos = i; }
      }
    }

    const looksAtHole = (i) => {
      const a = vertices[chain[(i - 1 + n) % n]], v = vertices[chain[i]], b = vertices[chain[(i + 1) % n]];
      const left = cross2(a[0], a[1], v[0], v[1], mx, my) > 0, right = cross2(v[0], v[1], b[0], b[1], mx, my) > 0;
      return cross2(a[0], a[1], v[0], v[1], b[0], b[1]) > 0 ? left && right : left || right;
    };
    if (!looksAtHole(bridgePos)) {
      const twin = chain.findIndex((id, i) => id === chain[bridgePos] && looksAtHole(i));
      if (twin >= 0) bridgePos = twin;
    }

    const holeSeq = [];
    for (let k = 0; k <= hInfo.len; k++) holeSeq.push(hInfo.baseIdx + ((hInfo.maxLocal + k) % hInfo.len));
    holeSeq.push(chain[bridgePos]);
    chain.splice(bridgePos + 1, 0, ...holeSeq);
  }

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
  let remaining = m, curr = 0, guard = 0, pass = 0;
  const maxGuard = m * m + 64;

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
    if (!active[curr]) { curr = nextArr[curr]; continue; }
    if (isEar(curr, pass === 0)) {
      const pNode = prevArr[curr], nNode = nextArr[curr];
      const ia = chain[pNode], ib = chain[curr], ic = chain[nNode];
      const a = vertices[ia], b = vertices[ib], c = vertices[ic];
      if (Math.abs(cross2(a[0], a[1], b[0], b[1], c[0], c[1])) > 1e-15) triangles.push(ia, ib, ic);
      curr = clip(curr);
      sinceClip = 0; pass = 0;
    } else {
      curr = nextArr[curr];
      sinceClip++;
      if (sinceClip > remaining) {
        if (pass === 0) { pass = 1; sinceClip = 0; }
        else {
          let bestNode = curr, bestArea = -Infinity, scan = curr;
          for (let k = 0; k < remaining; k++) {
            const a = vertices[chain[prevArr[scan]]], b = vertices[chain[scan]], c = vertices[chain[nextArr[scan]]];
            const ar = cross2(a[0], a[1], b[0], b[1], c[0], c[1]);
            if (ar > bestArea) { bestArea = ar; bestNode = scan; }
            scan = nextArr[scan];
          }
          if (bestArea > 1e-15) triangles.push(chain[prevArr[bestNode]], chain[bestNode], chain[nextArr[bestNode]]);
          curr = clip(bestNode);
          sinceClip = 0; pass = 0;
        }
      }
    }
  }

  if (remaining === 3) {
    const ia = chain[prevArr[curr]], ib = chain[curr], ic = chain[nextArr[curr]];
    const a = vertices[ia], b = vertices[ib], c = vertices[ic];
    if (Math.abs(cross2(a[0], a[1], b[0], b[1], c[0], c[1])) > 1e-15) triangles.push(ia, ib, ic);
  }

  return lawsonFlip(vertices, triangles, constrained);
}

const OFFSET_OPTS = new Set(['join', 'miterLimit', 'arcSegs', 'arcTolerance', 'multi']);

/** Pick a strictly interior test point inside a simple CCW polygon via its first valid ear. */
function interiorPoint2D(poly) {
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[(i - 1 + n) % n], b = poly[i], c = poly[(i + 1) % n];
    if (cross2(a[0], a[1], b[0], b[1], c[0], c[1]) <= 1e-9) continue;
    const mx = (a[0] + b[0] + c[0]) / 3, my = (a[1] + b[1] + c[1]) / 3;
    if (pointInRing2D(mx, my, poly)) return [mx, my];
  }
  let cx = 0, cy = 0;
  for (const p of poly) { cx += p[0]; cy += p[1]; }
  return [cx / n, cy / n];
}

/**
 * Clipper2-style 2D polygon offset (positive = expand outward, negative = shrink inward)
 * with miter / round / square / bevel joins, miterLimit, origin-snapped integer-scaled
 * coordinates, and planar arrangement self-intersection cleanup.
 */
export function offsetPolygon(pts, delta, opts) {
  validateOpts('offsetPolygon', opts, OFFSET_OPTS, { join: ['miter', 'round', 'square', 'bevel'] });
  if (!Array.isArray(pts) || pts.length < 3) {
    throw new RangeError('offsetPolygon: pts must be an array of at least 3 2D points');
  }
  if (typeof delta !== 'number' || !Number.isFinite(delta)) {
    throw new RangeError(`offsetPolygon: delta must be a finite number, got ${delta}`);
  }
  const { join = 'miter', miterLimit = 2.0, arcSegs = 6, arcTolerance = null, multi = false } = opts ?? {};
  if (arcTolerance !== null && arcTolerance !== undefined && (typeof arcTolerance !== 'number' || !Number.isFinite(arcTolerance) || arcTolerance <= 0)) {
    throw new RangeError(`offsetPolygon: arcTolerance must be a positive finite number, got ${arcTolerance}`);
  }
  const clean = cleanPolygon2D(pts);
  if (clean.length < 3) return multi ? [] : [];
  if (polygonArea(clean) < 0) clean.reverse();
  if (Math.abs(delta) < 1e-12) return multi ? [clean] : clean;

  // Origin-snapped integer-valued double coordinates (±67 m at 1 um exact without BigInt)
  const box = boundsOf2D(clean);
  const ox = (box.minX + box.maxX) * 0.5;
  const oy = (box.minY + box.maxY) * 0.5;
  const span = Math.max(box.maxX - box.minX, box.maxY - box.minY, Math.abs(delta), 1e-6);
  const scale = Math.min(1e6, 1e9 / Math.max(span, 1e-3));
  const invScale = 1 / scale;

  const poly = clean.map(([x, y]) => [Math.round((x - ox) * scale), Math.round((y - oy) * scale)]);
  const d = delta * scale;
  const absD = Math.abs(d);
  const n = poly.length;

  // Outward edge normals (right normal (dy, -dx)/len for CCW contour)
  const normals = new Array(n);
  const dirs = new Array(n);
  for (let i = 0; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const l = Math.hypot(dx, dy) || 1;
    dirs[i] = [dx / l, dy / l];
    normals[i] = [dy / l, -dx / l];
  }

  // Construct raw offset ring with requested join style
  const raw = [];
  const pushSnap = (x, y) => {
    const rx = Math.round(x), ry = Math.round(y);
    if (raw.length === 0 || Math.hypot(rx - raw[raw.length - 1][0], ry - raw[raw.length - 1][1]) > 0.5) {
      raw.push([rx, ry]);
    }
  };

  for (let i = 0; i < n; i++) {
    const prev = (i - 1 + n) % n;
    const p = poly[i];
    const n0 = normals[prev], n1 = normals[i];
    const pA = [p[0] + n0[0] * d, p[1] + n0[1] * d];
    const pB = [p[0] + n1[0] * d, p[1] + n1[1] * d];
    const turn = n0[0] * n1[1] - n0[1] * n1[0];
    const dot = clamp(n0[0] * n1[0] + n0[1] * n1[1], -1, 1);
    const outerCorner = turn * d > 1e-9;

    if (!outerCorner) {
      if (1 + dot > 1e-6) {
        const inv = d / (1 + dot);
        pushSnap(p[0] + (n0[0] + n1[0]) * inv, p[1] + (n0[1] + n1[1]) * inv);
      } else {
        pushSnap(pA[0], pA[1]);
        pushSnap(pB[0], pB[1]);
      }
      continue;
    }

    const cosHalf = Math.sqrt(Math.max(0, (1 + dot) * 0.5));
    if (join === 'miter' && 1 / Math.max(cosHalf, 1e-9) <= miterLimit) {
      const inv = d / (1 + dot);
      pushSnap(p[0] + (n0[0] + n1[0]) * inv, p[1] + (n0[1] + n1[1]) * inv);
    } else if (join === 'square') {
      const ang = Math.acos(dot);
      const ext = absD * Math.tan(ang * 0.25);
      const sgn = d >= 0 ? 1 : -1;
      pushSnap(pA[0] + dirs[prev][0] * ext * sgn, pA[1] + dirs[prev][1] * ext * sgn);
      pushSnap(pB[0] - dirs[i][0] * ext * sgn, pB[1] - dirs[i][1] * ext * sgn);
    } else if (join === 'round') {
      const a0 = Math.atan2(n0[1] * (d >= 0 ? 1 : -1), n0[0] * (d >= 0 ? 1 : -1));
      const a1 = Math.atan2(n1[1] * (d >= 0 ? 1 : -1), n1[0] * (d >= 0 ? 1 : -1));
      let da = a1 - a0;
      if (d > 0 && da < 0) da += Math.PI * 2;
      if (d < 0 && da > 0) da -= Math.PI * 2;
      let steps;
      if (arcTolerance !== null && arcTolerance !== undefined) {
        const radius = Math.abs(delta);
        const maxAngle = arcTolerance >= radius ? Math.PI * 0.5 : 2 * Math.acos(Math.max(-1, 1 - arcTolerance / radius));
        steps = Math.max(1, Math.min(256, Math.ceil(Math.abs(da) / Math.max(1e-4, maxAngle))));
      } else {
        steps = Math.max(1, Math.ceil((Math.abs(da) / (Math.PI * 0.5)) * Math.max(1, Math.round(arcSegs))));
      }
      for (let k = 0; k <= steps; k++) {
        const a = a0 + (da * k) / steps;
        pushSnap(p[0] + Math.cos(a) * absD, p[1] + Math.sin(a) * absD);
      }
    } else {
      // bevel or miter-limit clipped fallback
      pushSnap(pA[0], pA[1]);
      pushSnap(pB[0], pB[1]);
    }
  }
  if (raw.length > 1 && Math.hypot(raw[0][0] - raw[raw.length - 1][0], raw[0][1] - raw[raw.length - 1][1]) <= 0.5) {
    raw.pop();
  }
  if (raw.length < 3) return multi ? [] : [];

  // Split all self-intersecting edges of `raw` into elementary planar segments
  const m = raw.length;
  const splits = Array.from({ length: m }, () => [0, 1]);
  let hasCross = false;
  for (let i = 0; i < m; i++) {
    const a = raw[i], b = raw[(i + 1) % m];
    const abx = b[0] - a[0], aby = b[1] - a[1];
    const minAx = Math.min(a[0], b[0]), maxAx = Math.max(a[0], b[0]);
    const minAy = Math.min(a[1], b[1]), maxAy = Math.max(a[1], b[1]);
    for (let j = i + 2; j < m; j++) {
      if (i === 0 && j === m - 1) continue;
      const c = raw[j], e = raw[(j + 1) % m];
      if (Math.max(c[0], e[0]) < minAx || Math.min(c[0], e[0]) > maxAx ||
          Math.max(c[1], e[1]) < minAy || Math.min(c[1], e[1]) > maxAy) continue;
      const cdx = e[0] - c[0], cdy = e[1] - c[1];
      const denom = abx * cdy - aby * cdx;
      if (Math.abs(denom) < 1e-9) continue;
      const t = ((c[0] - a[0]) * cdy - (c[1] - a[1]) * cdx) / denom;
      const u = ((c[0] - a[0]) * aby - (c[1] - a[1]) * abx) / denom;
      if (t >= -1e-7 && t <= 1 + 1e-7 && u >= -1e-7 && u <= 1 + 1e-7) {
        if (t > 1e-7 && t < 1 - 1e-7) { splits[i].push(t); hasCross = true; }
        if (u > 1e-7 && u < 1 - 1e-7) { splits[j].push(u); hasCross = true; }
      }
    }
  }

  const keepLoop = (loop) => {
    if (loop.length < 3 || polygonArea(loop) <= 1) return false;
    const q = interiorPoint2D(loop);
    const inOrig = pointInRing2D(q[0], q[1], poly);
    const dist = distToPolyEdges(q[0], q[1], poly);
    if (d > 0) return inOrig || dist < absD + 1.5;
    return inOrig && dist > absD - 1.5;
  };

  let validLoops = [];
  if (!hasCross) {
    if (keepLoop(raw)) validLoops.push(raw);
  } else {
    // Build planar directed vertex/half-edge graph and extract simple faces via sharpest-right turn
    const vMap = new Map();
    const verts = [];
    const getV = (x, y) => {
      const rx = Math.round(x), ry = Math.round(y);
      const k = `${rx},${ry}`;
      let id = vMap.get(k);
      if (id === undefined) { id = verts.length; vMap.set(k, id); verts.push([rx, ry]); }
      return id;
    };
    const edges = [];
    const outEdges = [];
    for (let i = 0; i < m; i++) {
      const a = raw[i], b = raw[(i + 1) % m];
      const ts = splits[i];
      ts.sort((p, q) => p - q);
      for (let s = 0; s < ts.length - 1; s++) {
        if (ts[s + 1] - ts[s] < 1e-7) continue;
        const u = getV(a[0] + (b[0] - a[0]) * ts[s], a[1] + (b[1] - a[1]) * ts[s]);
        const v = getV(a[0] + (b[0] - a[0]) * ts[s + 1], a[1] + (b[1] - a[1]) * ts[s + 1]);
        if (u === v) continue;
        const eid = edges.length;
        const dx = verts[v][0] - verts[u][0], dy = verts[v][1] - verts[u][1];
        edges.push({ u, v, ang: Math.atan2(dy, dx), used: false });
        while (outEdges.length <= Math.max(u, v)) outEdges.push([]);
        outEdges[u].push(eid);
      }
    }

    const traceLoops = [];
    for (let startE = 0; startE < edges.length; startE++) {
      if (edges[startE].used) continue;
      const walkV = [];
      const vPos = new Map();
      let cur = startE, steps = 0;
      const limit = edges.length + 2;
      while (!edges[cur].used && steps++ < limit) {
        const e = edges[cur];
        e.used = true;
        vPos.set(e.u, walkV.length);
        walkV.push(e.u);
        const hit = vPos.get(e.v);
        if (hit !== undefined) {
          // Extract strictly simple closed cycle from `hit` to end of stack
          const sub = walkV.splice(hit);
          for (const vid of sub) vPos.delete(vid);
          traceLoops.push(sub.map((vid) => verts[vid]));
          if (walkV.length === 0) break;
        }
        const cands = outEdges[e.v];
        if (!cands || cands.length === 0) break;
        const backAng = Math.atan2(verts[e.u][1] - verts[e.v][1], verts[e.u][0] - verts[e.v][0]);
        let bestE = -1, bestDelta = Infinity;
        for (const cid of cands) {
          if (edges[cid].used) continue;
          let da = backAng - edges[cid].ang;
          while (da <= 1e-9) da += Math.PI * 2;
          if (da < bestDelta) { bestDelta = da; bestE = cid; }
        }
        if (bestE < 0) break;
        cur = bestE;
      }
    }
    for (const loop of traceLoops) if (keepLoop(loop)) validLoops.push(loop);
  }

  // Unscale back to world coordinates, sorted by descending area
  const worldLoops = validLoops
    .map((loop) => loop.map(([x, y]) => [x * invScale + ox, y * invScale + oy]))
    .sort((a, b) => polygonArea(b) - polygonArea(a));

  return multi ? worldLoops : (worldLoops[0] ?? []);
}

/**
 * Clip a simple 2D polygon (convex or concave) by the directed line `(lineOrigin, lineDir)`,
 * keeping the left half-plane (`cross(lineDir, p - lineOrigin) >= 0`).
 * Returns a multi-polygon array of disjoint simple CCW rings.
 */
export function clipPolygonByLine(pts, lineOrigin, lineDir) {
  if (!Array.isArray(pts) || pts.length < 3) {
    throw new RangeError('clipPolygonByLine: pts must be an array of at least 3 2D points');
  }
  const orig = pt2(lineOrigin);
  const dir = pt2(lineDir);
  const dLen = Math.hypot(dir[0], dir[1]);
  if (!(dLen > 1e-15)) {
    throw new RangeError('clipPolygonByLine: lineDir must be non-zero');
  }
  const ux = dir[0] / dLen, uy = dir[1] / dLen;
  const poly = cleanPolygon2D(pts);
  if (poly.length < 3) return [];
  if (polygonArea(poly) < 0) poly.reverse();

  const box = boundsOf2D(poly);
  const eps = Math.max(box.maxX - box.minX, box.maxY - box.minY, 1) * 1e-11;

  // Signed perpendicular distance to the left of (orig, u)
  const n = poly.length;
  const sd = new Float64Array(n);
  let allIn = true, allOut = true;
  for (let i = 0; i < n; i++) {
    let s = ux * (poly[i][1] - orig[1]) - uy * (poly[i][0] - orig[0]);
    if (Math.abs(s) <= eps) s = 0;
    sd[i] = s;
    if (s < 0) allIn = false;
    if (s > 0) allOut = false;
  }
  if (allOut) return [];
  if (allIn) return [poly];

  // Collect maximal inside runs (enter -> interior vertices -> exit) along the CCW boundary
  const firstOut = sd.findIndex((v) => v < 0);
  const arcs = [];
  let curArc = null;
  const paramOnLine = (p) => (p[0] - orig[0]) * ux + (p[1] - orig[1]) * uy;

  for (let step = 0; step < n; step++) {
    const i = (firstOut + step) % n;
    const j = (i + 1) % n;
    const a = poly[i], b = poly[j];
    const sa = sd[i], sb = sd[j];

    if (sa < 0 && sb >= 0) {
      const t = sa / (sa - sb);
      const hit = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      curArc = { pts: [hit], enterT: paramOnLine(hit), exitT: 0, hasPos: sb > 0 };
      if (sb > 0) curArc.pts.push([b[0], b[1]]);
    } else if (sa >= 0 && sb >= 0) {
      if (curArc) {
        if (sb > 0) curArc.hasPos = true;
        curArc.pts.push([b[0], b[1]]);
      }
    } else if (sa >= 0 && sb < 0) {
      const t = sa / (sa - sb);
      const hit = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      if (curArc) {
        if (curArc.hasPos) {
          const last = curArc.pts[curArc.pts.length - 1];
          if (Math.hypot(hit[0] - last[0], hit[1] - last[1]) > eps) curArc.pts.push(hit);
          curArc.exitT = paramOnLine(hit);
          arcs.push(curArc);
        }
        curArc = null;
      }
    }
  }

  if (arcs.length === 0) return [];

  // Pair crossings along the clip line in ascending +dir order (Jordan curve parity)
  const events = [];
  for (let k = 0; k < arcs.length; k++) {
    events.push({ t: arcs[k].enterT, type: 'enter', arc: k });
    events.push({ t: arcs[k].exitT, type: 'exit', arc: k });
  }
  events.sort((a, b) => a.t - b.t || (a.type === 'exit' ? -1 : 1));

  // Map each exit event to the immediately following enter event in (2k, 2k+1) pairs along +dir
  const exitToNextArc = new Int32Array(arcs.length).fill(-1);
  for (let i = 0; i + 1 < events.length; i += 2) {
    const e0 = events[i], e1 = events[i + 1];
    if (e0.type === 'exit' && e1.type === 'enter') {
      exitToNextArc[e0.arc] = e1.arc;
    } else if (e0.type === 'enter' && e1.type === 'exit') {
      exitToNextArc[e1.arc] = e0.arc;
    }
  }

  const visited = new Uint8Array(arcs.length);
  const rings = [];
  for (let start = 0; start < arcs.length; start++) {
    if (visited[start]) continue;
    const rawRing = [];
    let k = start;
    while (k >= 0 && !visited[k]) {
      visited[k] = 1;
      for (const p of arcs[k].pts) rawRing.push(p);
      k = exitToNextArc[k];
    }
    const cleaned = cleanPolygon2D(rawRing, eps * 10);
    if (cleaned.length >= 3 && polygonArea(cleaned) > eps * eps) {
      rings.push(cleaned);
    }
  }
  return rings;
}
