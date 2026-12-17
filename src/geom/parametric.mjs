// @gelatin/engine/geom/parametric — Mathematical parametric geometry:
// lathe, extrude2D (CDT caps & smooth curved walls), loftSpline, samplePathFrames (Wang 2008 RMF),
// tubeSpline, and mitred/bevelled 2D profile sweep.

import { buildMeshData, computeNormals } from './derivatives.mjs';
import { clamp, warnOnce } from '../core/index.mjs';
import { checkAmount, MAX_OUTLINE, validateOpts } from './util.mjs';
import {
  boundsOf2D, cleanPolygon2D, pointInPolygon, pointToSegDist2D, polygonArea, pt2,
  segsIntersect2D, triangulateContours,
} from './polygon.mjs';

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

const UV_CHOICES = { uvMode: ['unit', 'metric'] };

export const LATHE_OPTS = new Set(['capBottom', 'capTop', 'creaseAngleDeg', 'phiStart', 'phiLength', 'uvMode', 'computeDerivatives']);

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
  validateOpts('lathe', opts, LATHE_OPTS, UV_CHOICES);
  if (typeof segs !== 'number' || !Number.isFinite(segs) || segs < 3) {
    throw new RangeError(`lathe: segs must be a finite number >= 3, got ${segs}`);
  }
  const {
    capBottom = true,
    capTop = true,
    creaseAngleDeg = 42,
    phiStart = 0,
    phiLength = Math.PI * 2,
    uvMode = 'unit',
    computeDerivatives = true,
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

  const box = boundsOf2D(pts);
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

  if (!samePoint(pts[0], pts[pts.length - 1]) && capBottom && capTop && isRingSection(pts, eps)) {
    pts.push([pts[0][0], pts[0][1]]);
  }
  const isClosedProfile = pts.length >= 3 && samePoint(pts[0], pts[pts.length - 1]);

  const outline = isClosedProfile || isRingSection(pts, eps)
    ? pts
    : [...pts, [0, pts[pts.length - 1][1]], [0, pts[0][1]]];
  if (polygonArea(outline) < 0) pts.reverse();

  const nPts = pts.length;
  const arcLen = new Float64Array(nPts);
  const segNr = new Float64Array(nPts - 1);
  const segNy = new Float64Array(nPts - 1);
  let maxR = 0;
  for (let i = 0; i < nPts; i++) if (pts[i][0] > maxR) maxR = pts[i][0];

  for (let i = 0; i < nPts - 1; i++) {
    const dr = pts[i + 1][0] - pts[i][0];
    const dy = pts[i + 1][1] - pts[i][1];
    const len = Math.hypot(dr, dy) || 1;
    arcLen[i + 1] = arcLen[i] + len;
    segNr[i] = dy / len;
    segNy[i] = -dr / len;
  }
  const totalArc = arcLen[nPts - 1];
  const cosCrease = Math.cos((creaseAngleDeg * Math.PI) / 180);
  const metric = uvMode === 'metric';
  const uScale = metric ? phiLength * Math.max(maxR, 1e-4) : 1;
  const vScale = metric ? totalArc : 1;

  const ringDefs = [];
  for (let i = 0; i < nPts; i++) {
    const r = pts[i][0], y = pts[i][1], v = arcLen[i] / totalArc;
    const starts = i === 0, ends = i === nPts - 1;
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
      uvs.push(u * uScale, (1 - def.v) * vScale);
    }
    if (def.connectFromPrev && k > 0) {
      const prevStart = ringStarts[k - 1];
      const rPrev = ringDefs[k - 1].r, rCurr = def.r;
      for (let i = 0; i < s; i++) {
        const a0 = prevStart + i, a1 = a0 + 1;
        const b0 = start + i, b1 = b0 + 1;
        if (rPrev > 0) indices.push(a0, a1, b1);
        if (rCurr > 0) indices.push(a0, b1, b0);
      }
    }
  }

  const pushCap = (rad, y, ny) => {
    const scale = metric ? rad * 2 : 1;
    const cIdx = positions.length / 3;
    positions.push(0, y, 0);
    normals.push(0, ny, 0);
    uvs.push(0.5 * scale, 0.5 * scale);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const [st, ct] = spin[i];
      positions.push(rad * st, y, rad * ct);
      normals.push(0, ny, 0);
      uvs.push((0.5 + 0.5 * st) * scale, (0.5 + 0.5 * ny * ct) * scale);
    }
    for (let i = 0; i < s; i++) {
      if (ny > 0) indices.push(cIdx, rimStart + i, rimStart + i + 1);
      else indices.push(cIdx, rimStart + i + 1, rimStart + i);
    }
  };
  if (!isClosedProfile && capBottom && pts[0][0] > 0) pushCap(pts[0][0], pts[0][1], -1);
  const lastPt = pts[nPts - 1];
  if (!isClosedProfile && capTop && lastPt[0] > 0) pushCap(lastPt[0], lastPt[1], 1);

  return buildMeshData({ positions, normals, uvs, indices, computeDerivatives });
}

// ============================================================================
// 2. EXTRUDE2D (CDT Caps + Smooth Curved Side-Wall Normals + Explicit Bevel Warnings)
// ============================================================================
function offsetContour2D(poly, inset) {
  if (Math.abs(inset) < 1e-10) return poly.map((p) => [p[0], p[1]]);
  const n = poly.length;
  const dirs = new Array(n);
  const lens = new Float64Array(n);
  const norms = new Array(n);

  for (let i = 0; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const l = Math.hypot(dx, dy) || 1;
    lens[i] = l;
    dirs[i] = [dx / l, dy / l];
    norms[i] = [-dy / l, dx / l];
  }

  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const prev = (i - 1 + n) % n;
    const n0 = norms[prev], n1 = norms[i];
    let bx = n0[0] + n1[0], by = n0[1] + n1[1];
    const bl = Math.hypot(bx, by);
    let ox, oy;
    if (bl < 1e-6) {
      ox = n1[0] * inset; oy = n1[1] * inset;
    } else {
      bx /= bl; by /= bl;
      const cosHalf = Math.max(0.45, bx * n1[0] + by * n1[1]);
      const miter = Math.min(1.85, 1 / cosHalf);
      const dotDir = dirs[prev][0] * dirs[i][0] + dirs[prev][1] * dirs[i][1];
      let d = inset * miter;
      if (dotDir < 0.7) d = Math.min(d, Math.min(lens[prev], lens[i]) * 0.45);
      ox = bx * d; oy = by * d;
    }
    out[i] = [poly[i][0] + ox, poly[i][1] + oy];
  }
  return out;
}

const contourEdges = (poly) => poly.map((a, index) => {
  const b = poly[(index + 1) % poly.length];
  return {
    a, b, index, poly,
    minX: Math.min(a[0], b[0]), maxX: Math.max(a[0], b[0]),
    minY: Math.min(a[1], b[1]), maxY: Math.max(a[1], b[1]),
  };
});

const boxGap = (p, q) => Math.max(p.minX - q.maxX, q.minX - p.maxX, p.minY - q.maxY, q.minY - p.maxY);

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

export const EXTRUDE2D_OPTS = new Set(['bevelSize', 'bevelSegs', 'holes', 'centerZ', 'axis', 'creaseAngleDeg', 'uvMode', 'computeDerivatives']);

/**
 * Extrude a 2D polygon (convex or concave, with optional holes, quarter-circle side bevels,
 * Earcut+Lawson CDT caps, smooth curved side-wall normals, and `uvMode: 'metric'`).
 */
export function extrude2D(points2D, depth = 1, opts = {}) {
  validateOpts('extrude2D', opts, EXTRUDE2D_OPTS, { axis: ['y', 'z'], uvMode: ['unit', 'metric'] });
  if (typeof depth !== 'number' || !Number.isFinite(depth) || depth <= 0) {
    throw new RangeError(`extrude2D: depth must be a positive finite number, got ${depth}`);
  }
  const {
    bevelSize = 0,
    bevelSegs = 2,
    holes = [],
    centerZ = true,
    axis = 'z',
    creaseAngleDeg = 42,
    uvMode = 'unit',
    computeDerivatives = true,
  } = opts || {};

  if (typeof bevelSize !== 'number' || !Number.isFinite(bevelSize) || bevelSize < 0) {
    throw new RangeError(`extrude2D: bevelSize must be a non-negative finite number, got ${bevelSize}`);
  }
  if (!Array.isArray(points2D)) {
    throw new TypeError('extrude2D: points2D must be an array of 2D points');
  }

  const outer = cleanPolygon2D(points2D);
  if (outer.length < 3) throw new RangeError('extrude2D requires at least 3 distinct points');
  if (polygonArea(outer) < 0) outer.reverse();
  if (Math.abs(polygonArea(outer)) <= 1e-14) throw new RangeError('extrude2D: outer polygon has zero area');

  const cleanHoles = [];
  for (const h of holes) {
    const ch = cleanPolygon2D(h);
    if (ch.length < 3) continue;
    if (polygonArea(ch) > 0) ch.reverse();
    cleanHoles.push(ch);
  }

  const box = boundsOf2D(outer);
  const minSpan = Math.min(box.maxX - box.minX, box.maxY - box.minY);
  let bSize = bevelSize > 1e-8 ? Math.min(bevelSize, depth * 0.42, minSpan * 0.44) : 0;
  const points = cleanHoles.reduce((sum, h) => sum + h.length, outer.length);
  checkAmount('extrude2D', { 'outline points': points }, points, MAX_OUTLINE, 'edges');
  checkAmount('extrude2D', { bevelSegs, 'outline points': points }, points * 4 * (bSize > 0 ? Math.round(bevelSegs) + 1 : 1));

  const limit = Math.max(bSize / 0.42, 1e-8);
  let minWall = limit;
  const measured = (pts) => ({ box: boundsOf2D(pts), edges: contourEdges(pts) });
  const outerEdges = measured(outer);
  const holeEdges = cleanHoles.map(measured);
  for (let i = 0; i < cleanHoles.length; i++) {
    const h = cleanHoles[i];
    if (!pointInPolygon(h[0], outer)) {
      throw new RangeError(`extrude2D: hole ${i} lies outside the outer contour`);
    }
    const gap = contourGap(holeEdges[i], outerEdges, limit);
    if (gap <= 1e-9) throw new RangeError(`extrude2D: hole ${i} intersects or touches the outer contour`);
    minWall = Math.min(minWall, gap);
    for (let j = i + 1; j < cleanHoles.length; j++) {
      const h2 = cleanHoles[j];
      const holeGap = contourGap(holeEdges[i], holeEdges[j], limit);
      if (holeGap <= 1e-9 || pointInPolygon(h[0], h2) || pointInPolygon(h2[0], h)) {
        throw new RangeError(`extrude2D: holes ${i} and ${j} overlap or touch each other`);
      }
      minWall = Math.min(minWall, holeGap);
    }
  }
  if (bSize > 0) bSize = Math.min(bSize, minWall * 0.42);

  const contours = [outer, ...cleanHoles];
  let selfTouch = false;
  if (contoursTouch(contours)) {
    warnOnce('extrude2D: an outline or hole crosses or touches itself, so its end faces may overlap and it gets no bevel. Give points that trace a simple loop.');
    bSize = 0;
    selfTouch = true;
  }

  const insetBy = (inset) => contours.map((c) => offsetContour2D(c, inset));
  while (bSize > 0) {
    const inset = insetBy(bSize);
    if (inset.every((c, i) => polygonArea(c) * (i === 0 ? 1 : -1) > 0) && !contoursTouch(inset)) break;
    bSize = bSize > 1e-9 ? bSize * 0.5 : 0;
  }
  if (!selfTouch && bevelSize > 1e-8 && bSize < bevelSize - 1e-9) {
    const fmt = (v) => (Math.abs(v) >= 1e-4 ? Number(v.toFixed(4)) : Number(v.toPrecision(4)));
    warnOnce(`extrude/extrude2D: bevelSize (${fmt(bevelSize)}) was clamped to ${fmt(bSize)} to fit contour geometry and depth without self-intersection.`);
  }
  const bSegs = bSize > 0 ? Math.max(1, Math.round(bevelSegs)) : 0;

  const wMin = centerZ ? -depth * 0.5 : 0;
  const wMax = wMin + depth;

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
    creaseAngleDeg,
    uvMode,
    computeDerivatives,
  });
}

function buildExtrusion({ contours, slices, cap, axis, creaseAngleDeg = 42, uvMode = 'unit', computeDerivatives = true }) {
  const alongY = axis === 'y';
  const metric = uvMode === 'metric';
  const wMin = slices[0].w, wMax = slices[slices.length - 1].w;
  const depth = wMax - wMin;
  const { minX, minY, maxX, maxY } = boundsOf2D(contours[0]);
  const spanU = maxX - minX, spanV = maxY - minY;
  const cosCrease = Math.cos((clamp(creaseAngleDeg, 0, 180) * Math.PI) / 180) + 1e-4;

  const capVerts = cap.vertices.length;
  const numGaps = slices.length - 1;
  const quads = contours.reduce((sum, c) => sum + c.length, 0) * numGaps;
  const positions = new Float32Array((capVerts * 2 + quads * 4) * 3);
  const normals = new Float32Array(positions.length);
  const uvs = new Float32Array((positions.length / 3) * 2);
  const indices = [];
  let count = 0;
  const toWorld = (p, w) => (alongY ? [p[0], w, -p[1]] : [p[0], p[1], w]);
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
    const turnU = facing < 0 && !alongY, turnV = facing < 0 && alongY;
    for (const p of cap.vertices) {
      const u = metric ? (turnU ? maxX - p[0] : p[0] - minX) : (turnU ? (maxX - p[0]) / spanU : (p[0] - minX) / spanU);
      const v = metric ? (turnV ? p[1] - minY : maxY - p[1]) : (turnV ? (p[1] - minY) / spanV : (maxY - p[1]) / spanV);
      const id = put(p, w, u, v);
      normals[id * 3 + (alongY ? 1 : 2)] = facing;
    }
    const t = cap.triangles;
    for (let i = 0; i < t.length; i += 3) {
      if (facing > 0) indices.push(base + t[i], base + t[i + 1], base + t[i + 2]);
      else indices.push(base + t[i], base + t[i + 2], base + t[i + 1]);
    }
  }

  for (let c = 0; c < contours.length; c++) {
    const contour = contours[c];
    const n = contour.length;
    const arc = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      const a = contour[i], b = contour[(i + 1) % n];
      arc[i + 1] = arc[i] + Math.hypot(b[0] - a[0], b[1] - a[1]);
    }

    // Precompute per-quad unit face normals for smooth curved walls + crisp hard creases
    const qN = new Float64Array(numGaps * n * 3);
    const qValid = new Uint8Array(numGaps * n);
    for (let k = 0; k < numGaps; k++) {
      const lower = slices[k], upper = slices[k + 1];
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const a = toWorld(lower.contours[c][i], lower.w);
        const b = toWorld(lower.contours[c][j], lower.w);
        const d = toWorld(upper.contours[c][j], upper.w);
        const e = toWorld(upper.contours[c][i], upper.w);
        const d1x = d[0] - a[0], d1y = d[1] - a[1], d1z = d[2] - a[2];
        const d2x = e[0] - b[0], d2y = e[1] - b[1], d2z = e[2] - b[2];
        const nx = d1y * d2z - d1z * d2y;
        const ny = d1z * d2x - d1x * d2z;
        const nz = d1x * d2y - d1y * d2x;
        const l = Math.hypot(nx, ny, nz);
        const q = k * n + i;
        if (l > 0) {
          qValid[q] = 1;
          qN[q * 3] = nx / l; qN[q * 3 + 1] = ny / l; qN[q * 3 + 2] = nz / l;
        }
      }
    }

    const smoothCorner = (ownQ, sliceIdx, vertIdx) => {
      const onx = qN[ownQ * 3], ony = qN[ownQ * 3 + 1], onz = qN[ownQ * 3 + 2];
      let sx = 0, sy = 0, sz = 0;
      for (let dk = -1; dk <= 0; dk++) {
        const kk = sliceIdx + dk;
        if (kk < 0 || kk >= numGaps) continue;
        for (let di = -1; di <= 0; di++) {
          const ii = (vertIdx + di + n) % n;
          const q = kk * n + ii;
          if (!qValid[q]) continue;
          const nx = qN[q * 3], ny = qN[q * 3 + 1], nz = qN[q * 3 + 2];
          if (q === ownQ || nx * onx + ny * ony + nz * onz >= cosCrease) {
            sx += nx; sy += ny; sz += nz;
          }
        }
      }
      const l = Math.hypot(sx, sy, sz);
      return l > 0 ? [sx / l, sy / l, sz / l] : [onx, ony, onz];
    };

    const P = positions;
    const triHasArea = (a, b, d) => {
      const ax = P[a * 3], ay = P[a * 3 + 1], az = P[a * 3 + 2];
      const bx = P[b * 3] - ax, by = P[b * 3 + 1] - ay, bz = P[b * 3 + 2] - az;
      const cx = P[d * 3] - ax, cy = P[d * 3 + 1] - ay, cz = P[d * 3 + 2] - az;
      return Boolean((by * cz - bz * cy) || (bz * cx - bx * cz) || (bx * cy - by * cx));
    };

    for (let k = 0; k < numGaps; k++) {
      const lower = slices[k], upper = slices[k + 1];
      const v0 = metric ? (wMax - lower.w) : (wMax - lower.w) / depth;
      const v1 = metric ? (wMax - upper.w) : (wMax - upper.w) / depth;
      for (let i = 0; i < n; i++) {
        const q = k * n + i;
        if (!qValid[q]) continue;
        const j = (i + 1) % n;
        const u0 = metric ? arc[i] : arc[i] / arc[n];
        const u1 = metric ? arc[i + 1] : arc[i + 1] / arc[n];
        const p00 = put(lower.contours[c][i], lower.w, u0, v0);
        const p10 = put(lower.contours[c][j], lower.w, u1, v0);
        const p11 = put(upper.contours[c][j], upper.w, u1, v1);
        const p01 = put(upper.contours[c][i], upper.w, u0, v1);
        const n00 = smoothCorner(q, k, i);
        const n10 = smoothCorner(q, k, j);
        const n11 = smoothCorner(q, k + 1, j);
        const n01 = smoothCorner(q, k + 1, i);
        const setN = (id, nv) => { normals[id * 3] = nv[0]; normals[id * 3 + 1] = nv[1]; normals[id * 3 + 2] = nv[2]; };
        setN(p00, n00); setN(p10, n10); setN(p11, n11); setN(p01, n01);
        if (triHasArea(p00, p10, p11)) indices.push(p00, p10, p11);
        if (triHasArea(p00, p11, p01)) indices.push(p00, p11, p01);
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
// 3. LOFT SPLINE (Multi-section hull / wing / fuselage lofting with arc-length & metric UVs)
// ============================================================================
function resampleRing3D(ring, targetCount, closedRing) {
  if (ring.length === targetCount) return ring.map((p) => [p[0], p[1], p[2]]);
  const segCount = closedRing ? ring.length : ring.length - 1;
  const cum = new Float64Array(segCount + 1);
  for (let i = 0; i < segCount; i++) {
    const a = ring[i], b = ring[(i + 1) % ring.length];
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
    const a = ring[s], b = ring[(s + 1) % ring.length];
    out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
  }
  return out;
}

export const LOFT_OPTS = new Set(['closed', 'ringClosed', 'capStart', 'capEnd', 'creaseAngleDeg', 'uvMode', 'computeDerivatives']);

function newellNormal3D(ring) {
  let nx = 0, ny = 0, nz = 0;
  const n = ring.length, o = ring[0];
  for (let i = 0; i < n; i++) {
    const a = ring[i], b = ring[(i + 1) % n];
    nx += (a[1] - b[1]) * (a[2] + b[2] - 2 * o[2]);
    ny += (a[2] - b[2]) * (a[0] + b[0] - 2 * o[0]);
    nz += (a[0] - b[0]) * (a[1] + b[1] - 2 * o[1]);
  }
  const l = Math.hypot(nx, ny, nz);
  return l > 0 ? [nx / l, ny / l, nz / l] : null;
}

export function imageAxes(f) {
  const ref = Math.abs(f[1]) < 0.9 ? [0, 1, 0] : [0, 0, -Math.sign(f[1])];
  const right = [ref[1] * f[2] - ref[2] * f[1], ref[2] * f[0] - ref[0] * f[2], ref[0] * f[1] - ref[1] * f[0]];
  const l = Math.hypot(...right);
  for (let k = 0; k < 3; k++) right[k] /= l;
  return { right, up: [f[1] * right[2] - f[2] * right[1], f[2] * right[0] - f[0] * right[2], f[0] * right[1] - f[1] * right[0]] };
}

function appendRingCap(ring, reversed, positions, normals, uvs, indices, metric = false) {
  const N = newellNormal3D(ring);
  if (!N) return;
  const facing = reversed ? -1 : 1;
  const { right, up: V } = imageAxes(N.map((c) => c * facing));
  const U = right.map((c) => c * facing);

  const flat = ring.map((p) => {
    const d = [p[0] - ring[0][0], p[1] - ring[0][1], p[2] - ring[0][2]];
    return [d[0] * U[0] + d[1] * U[1] + d[2] * U[2], d[0] * V[0] + d[1] * V[1] + d[2] * V[2]];
  });
  const triangles = triangulateContours([flat]);
  if (reversed) triangles.reverse();

  const { minX, minY, maxX, maxY } = boundsOf2D(flat);
  const capNormals = computeNormals(new Float32Array(ring.flat()), new Uint32Array(triangles), { weighting: 'area' });
  const base = positions.length / 3;
  ring.forEach((p, i) => {
    positions.push(p[0], p[1], p[2]);
    normals.push(capNormals[i * 3], capNormals[i * 3 + 1], capNormals[i * 3 + 2]);
    if (metric) {
      uvs.push(reversed ? maxX - flat[i][0] : flat[i][0] - minX, maxY - flat[i][1]);
    } else {
      const u = (flat[i][0] - minX) / (maxX - minX);
      uvs.push(reversed ? 1 - u : u, (maxY - flat[i][1]) / (maxY - minY));
    }
  });
  for (const t of triangles) indices.push(base + t);
}

export function loftSpline(rings3D, opts = {}) {
  validateOpts('loftSpline', opts, LOFT_OPTS, UV_CHOICES);
  const {
    closed = false,
    ringClosed = true,
    capStart = false,
    capEnd = false,
    creaseAngleDeg = 65,
    uvMode = 'unit',
    computeDerivatives = true,
  } = opts || {};

  if ((capStart || capEnd) && (closed || !ringClosed)) {
    warnOnce('loftSpline: capStart and capEnd only apply to an open loft of closed rings (closed: false, ringClosed: true), so they were ignored.');
  }
  if (!Array.isArray(rings3D) || rings3D.length < 2) {
    throw new RangeError('loftSpline requires at least 2 cross-section rings');
  }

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
  const metric = uvMode === 'metric';

  const centroids = rings.map((r) => {
    let cx = 0, cy = 0, cz = 0;
    for (const p of r) { cx += p[0]; cy += p[1]; cz += p[2]; }
    return [cx / r.length, cy / r.length, cz / r.length];
  });
  const vArc = new Float64Array(ringSteps + 1);
  for (let i = 0; i < ringSteps; i++) {
    const a = centroids[i], b = centroids[(i + 1) % numRings];
    vArc[i + 1] = vArc[i] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const totalV = Math.max(vArc[ringSteps], 1e-6);

  const ringUCoords = [];
  const ringUTotals = new Float64Array(ringSteps + 1);
  for (let rIdx = 0; rIdx <= ringSteps; rIdx++) {
    const ring = rings[rIdx % numRings];
    const uArc = new Float64Array(segCols + 1);
    for (let j = 1; j <= segCols; j++) {
      const a = ring[(j - 1) % ringN], b = ring[j % ringN];
      uArc[j] = uArc[j - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    }
    const totalU = Math.max(uArc[segCols], 1e-6);
    ringUTotals[rIdx] = totalU;
    if (metric) {
      ringUCoords.push(uArc);
    } else {
      const normU = new Float64Array(segCols + 1);
      for (let j = 0; j <= segCols; j++) normU[j] = uArc[j] / totalU;
      ringUCoords.push(normU);
    }
  }

  const quadCount = ringSteps * segCols;
  const quadN = new Float64Array(quadCount * 3);
  const quadU = new Float64Array(quadCount * 3);
  const origin = centroids[0];
  let outwardScore = 0;
  let volume = 0;
  const addVolume = (a, b, c) => {
    const ax = a[0] - origin[0], ay = a[1] - origin[1], az = a[2] - origin[2];
    const bx = b[0] - origin[0], by = b[1] - origin[1], bz = b[2] - origin[2];
    const cx = c[0] - origin[0], cy = c[1] - origin[1], cz = c[2] - origin[2];
    volume += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
  };
  for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
    const ring0 = rings[rIdx], ring1 = rings[(rIdx + 1) % numRings];
    const c = centroids[rIdx];
    for (let j = 0; j < segCols; j++) {
      const p00 = ring0[j], p10 = ring0[(j + 1) % ringN], p11 = ring1[(j + 1) % ringN], p01 = ring1[j];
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

  const startsOnTop = !closed && centroids[0][1] > centroids[numRings - 1][1];
  const mirrored = flipped !== startsOnTop;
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
      const u = ringUCoords[row][col];
      const uMax = metric ? ringUTotals[row] : 1;
      const v = metric ? vArc[row] : vArc[row] / totalV;
      const vMax = metric ? totalV : 1;
      uvs.push(mirrored ? uMax - u : u, startsOnTop ? v : vMax - v);
    }
    return id;
  };
  const isFlat = (q) => !(quadU[q] || quadU[q + 1] || quadU[q + 2]);
  const samePoint = (a, b) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];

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
      const next = (j + 1) % ringN;
      const p00 = ring0[j], p10 = ring0[next], p11 = ring1[next], p01 = ring1[j];
      if (!samePoint(p00, p10) && !samePoint(p10, p11) && !samePoint(p11, p00)) {
        indices.push(a0, flipped ? b1 : a1, flipped ? a1 : b1);
      }
      if (!samePoint(p00, p11) && !samePoint(p11, p01) && !samePoint(p01, p00)) {
        indices.push(a0, flipped ? b0 : b1, flipped ? b1 : b0);
      }
    }
  }

  if (!closed && ringClosed) {
    if (capStart) appendRingCap(rings[0], !flipped, positions, normals, uvs, indices, metric);
    if (capEnd) appendRingCap(rings[numRings - 1], flipped, positions, normals, uvs, indices, metric);
  }

  return buildMeshData({ positions, normals, uvs, indices, computeDerivatives });
}

// ============================================================================
// 4. CENTRIPETAL CATMULL-ROM (Yuksel 2011) & WANG (2008) DOUBLE-REFLECTION RMF
// ============================================================================
function sampleCatmullRom3D(pts, closed, subdivisions, alpha = 0.5) {
  const n = pts.length;
  if (n < 3 || subdivisions <= 1) return pts;
  const out = [];
  const segCount = closed ? n : n - 1;
  const get = (idx) => {
    if (closed) return pts[((idx % n) + n) % n];
    if (idx < 0) return [2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1], 2 * pts[0][2] - pts[1][2]];
    if (idx >= n) return [2 * pts[n - 1][0] - pts[n - 2][0], 2 * pts[n - 1][1] - pts[n - 2][1], 2 * pts[n - 1][2] - pts[n - 2][2]];
    return pts[idx];
  };
  const distPow = (a, b) => Math.max(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) ** alpha, 1e-6);
  const lerp3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

  for (let i = 0; i < segCount; i++) {
    const p0 = get(i - 1), p1 = get(i), p2 = get(i + 1), p3 = get(i + 2);
    const t0 = 0;
    const t1 = t0 + distPow(p0, p1);
    const t2 = t1 + distPow(p1, p2);
    const t3 = t2 + distPow(p2, p3);
    const steps = subdivisions;
    const limit = (!closed && i === segCount - 1) ? steps : steps - 1;
    for (let s = 0; s <= limit; s++) {
      const t = t1 + (s / steps) * (t2 - t1);
      const A1 = lerp3(p0, p1, (t - t0) / (t1 - t0));
      const A2 = lerp3(p1, p2, (t - t1) / (t2 - t1));
      const A3 = lerp3(p2, p3, (t - t2) / (t3 - t2));
      const B1 = lerp3(A1, A2, (t - t0) / (t2 - t0));
      const B2 = lerp3(A2, A3, (t - t1) / (t3 - t1));
      out.push(lerp3(B1, B2, (t - t1) / (t2 - t1)));
    }
  }
  return out;
}

function cleanPath3D(pathPoints3D, closed, fnName) {
  if (!Array.isArray(pathPoints3D) || pathPoints3D.length < 2) {
    throw new RangeError(`${fnName} requires at least 2 path points`);
  }
  const rawPts = pathPoints3D.map(pt3);
  const pts = [rawPts[0]];
  for (let i = 1; i < rawPts.length; i++) {
    const prev = pts[pts.length - 1], p = rawPts[i];
    if (Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]) > 1e-12) pts.push(p);
  }
  if (closed && pts.length > 2) {
    const a = pts[0], b = pts[pts.length - 1];
    if (Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-12) pts.pop();
  }
  if (pts.length < 2) throw new RangeError(`${fnName} requires at least 2 distinct path points`);
  return pts;
}

/** Wang et al. (2008) double-reflection step advancing unit normal R0 from (X0, T0) to (X1, T1). */
function doubleReflect(x0, t0, r0, x1, t1) {
  let rx = r0[0], ry = r0[1], rz = r0[2];
  const v1x = x1[0] - x0[0], v1y = x1[1] - x0[1], v1z = x1[2] - x0[2];
  const c1 = v1x * v1x + v1y * v1y + v1z * v1z;
  if (c1 > 1e-24) {
    const inv1 = 2 / c1;
    const rDot1 = rx * v1x + ry * v1y + rz * v1z;
    const tDot1 = t0[0] * v1x + t0[1] * v1y + t0[2] * v1z;
    const rLx = rx - inv1 * rDot1 * v1x, rLy = ry - inv1 * rDot1 * v1y, rLz = rz - inv1 * rDot1 * v1z;
    const tLx = t0[0] - inv1 * tDot1 * v1x, tLy = t0[1] - inv1 * tDot1 * v1y, tLz = t0[2] - inv1 * tDot1 * v1z;
    const v2x = t1[0] - tLx, v2y = t1[1] - tLy, v2z = t1[2] - tLz;
    const c2 = v2x * v2x + v2y * v2y + v2z * v2z;
    if (c2 > 1e-24) {
      const inv2 = 2 / c2;
      const rDot2 = rLx * v2x + rLy * v2y + rLz * v2z;
      rx = rLx - inv2 * rDot2 * v2x;
      ry = rLy - inv2 * rDot2 * v2y;
      rz = rLz - inv2 * rDot2 * v2z;
    } else {
      rx = rLx; ry = rLy; rz = rLz;
    }
  }
  const d = rx * t1[0] + ry * t1[1] + rz * t1[2];
  rx -= d * t1[0]; ry -= d * t1[1]; rz -= d * t1[2];
  const l = Math.hypot(rx, ry, rz) || 1;
  return [rx / l, ry / l, rz / l];
}

const FRAME_OPTS = new Set(['closed', 'smooth', 'subdivisions', 'alpha', 'up']);

function computePathFrames(pathPoints3D, opts = {}, fnName = 'samplePathFrames') {
  const { closed = false, smooth = false, subdivisions = smooth ? 6 : 1, alpha = 0.5, up = null } = opts || {};
  let pts = cleanPath3D(pathPoints3D, closed, fnName);
  if (subdivisions > 1 && pts.length >= 3) {
    pts = sampleCatmullRom3D(pts, closed, Math.round(subdivisions), alpha);
  }
  const n = pts.length;
  const segCount = closed ? n : n - 1;
  const arc = new Float64Array(segCount + 1);
  const segDirs = new Array(segCount);
  const segLens = new Float64Array(segCount);

  for (let i = 0; i < segCount; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    const l = Math.hypot(dx, dy, dz);
    segLens[i] = l;
    arc[i + 1] = arc[i] + l;
    segDirs[i] = l > 0 ? [dx / l, dy / l, dz / l] : [0, 1, 0];
  }
  const totalLen = Math.max(arc[segCount], 1e-12);

  const tangents = new Array(n);
  for (let i = 0; i < n; i++) {
    if (!closed && i === 0) tangents[i] = segDirs[0];
    else if (!closed && i === n - 1) tangents[i] = segDirs[segCount - 1];
    else {
      const dIn = segDirs[(i - 1 + segCount) % segCount], dOut = segDirs[i % segCount];
      const tx = dIn[0] + dOut[0], ty = dIn[1] + dOut[1], tz = dIn[2] + dOut[2];
      const tl = Math.hypot(tx, ty, tz);
      tangents[i] = tl > 1e-9 ? [tx / tl, ty / tl, tz / tl] : dIn;
    }
  }

  const T0 = tangents[0];
  let N0;
  if (up) {
    const u = pt3(up);
    const d = u[0] * T0[0] + u[1] * T0[1] + u[2] * T0[2];
    const rx = u[0] - d * T0[0], ry = u[1] - d * T0[1], rz = u[2] - d * T0[2];
    const rl = Math.hypot(rx, ry, rz);
    if (rl > 1e-6) N0 = [rx / rl, ry / rl, rz / rl];
  }
  if (!N0) {
    const ref = Math.abs(T0[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const nx = T0[1] * ref[2] - T0[2] * ref[1];
    const ny = T0[2] * ref[0] - T0[0] * ref[2];
    const nz = T0[0] * ref[1] - T0[1] * ref[0];
    const nl = Math.hypot(nx, ny, nz) || 1;
    N0 = [nx / nl, ny / nl, nz / nl];
  }

  const normals = [N0];
  const binormals = [[
    T0[1] * N0[2] - T0[2] * N0[1],
    T0[2] * N0[0] - T0[0] * N0[2],
    T0[0] * N0[1] - T0[1] * N0[0],
  ]];

  for (let i = 1; i < n; i++) {
    const N = doubleReflect(pts[i - 1], tangents[i - 1], normals[i - 1], pts[i], tangents[i]);
    const T = tangents[i];
    normals.push(N);
    binormals.push([T[1] * N[2] - T[2] * N[1], T[2] * N[0] - T[0] * N[2], T[0] * N[1] - T[1] * N[0]]);
  }

  if (closed && n >= 3) {
    const Nclose = doubleReflect(pts[n - 1], tangents[n - 1], normals[n - 1], pts[0], tangents[0]);
    const dotN = clamp(Nclose[0] * normals[0][0] + Nclose[1] * normals[0][1] + Nclose[2] * normals[0][2], -1, 1);
    const dotB = Nclose[0] * binormals[0][0] + Nclose[1] * binormals[0][1] + Nclose[2] * binormals[0][2];
    const twistErr = Math.atan2(dotB, dotN);
    for (let i = 1; i < n; i++) {
      const ang = -twistErr * (arc[i] / totalLen);
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const N = normals[i], B = binormals[i];
      normals[i] = [N[0] * ca + B[0] * sa, N[1] * ca + B[1] * sa, N[2] * ca + B[2] * sa];
      binormals[i] = [-N[0] * sa + B[0] * ca, -N[1] * sa + B[1] * ca, -N[2] * sa + B[2] * ca];
    }
  }

  return { positions: pts, tangents, normals, binormals, arcLengths: arc.subarray(0, n), totalLength: totalLen, segDirs, segLens, arcFull: arc };
}

/**
 * Sample Rotation-Minimizing Frames along an open or closed 3D path using
 * Wang et al. (2008) double reflection, with centripetal Catmull-Rom smoothing
 * and smooth residual twist closure for closed loops.
 */
export function samplePathFrames(pathPoints3D, opts = {}) {
  validateOpts('samplePathFrames', opts, FRAME_OPTS);
  const { positions, tangents, normals, binormals, arcLengths } = computePathFrames(pathPoints3D, opts, 'samplePathFrames');
  return { positions, tangents, normals, binormals, arcLengths };
}

// ============================================================================
// 5. TUBE SPLINE (Wang 2008 RMF + Centripetal Catmull-Rom + Mitred Corners)
// ============================================================================
export const TUBE_OPTS = new Set(['radialSegs', 'closed', 'radiusFn', 'capEnds', 'smooth', 'subdivisions', 'alpha', 'miterLimit', 'uvMode', 'computeDerivatives']);

export function tubeSpline(pathPoints3D, radius = 0.05, opts = {}) {
  if (typeof radius !== 'number' || !Number.isFinite(radius) || radius <= 0) {
    throw new TypeError(
      `tubeSpline(pathPoints3D, radius, opts): radius must be a positive finite number, got ${typeof radius === 'object' ? JSON.stringify(radius) : radius}`
    );
  }
  validateOpts('tubeSpline', opts, TUBE_OPTS, UV_CHOICES);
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
    alpha = 0.5,
    miterLimit = 3.5,
    uvMode = 'unit',
    computeDerivatives = true,
  } = opts || {};

  const rSegs = Math.max(3, Math.round(radialSegs));
  const rawLen = Array.isArray(pathPoints3D) ? pathPoints3D.length : 0;
  checkAmount('tubeSpline', { radialSegs, subdivisions, 'path points': rawLen }, (rSegs + 1) * rawLen * Math.max(1, subdivisions));

  const frames = computePathFrames(pathPoints3D, { closed, smooth, subdivisions, alpha }, 'tubeSpline');
  const { positions: pts, tangents, normals: normalsF, binormals: binormalsF, totalLength: totalLen, segDirs, arcFull: arc } = frames;
  const n = pts.length;
  const segCount = closed ? n : n - 1;
  const metric = uvMode === 'metric';

  const miterAxes = new Array(n);
  const miterScales = new Float64Array(n).fill(1);
  for (let i = 0; i < n; i++) {
    if (!closed && (i === 0 || i === n - 1)) { miterAxes[i] = null; continue; }
    const dIn = segDirs[(i - 1 + segCount) % segCount], dOut = segDirs[i % segCount];
    const dotIO = clamp(dIn[0] * dOut[0] + dIn[1] * dOut[1] + dIn[2] * dOut[2], -1, 1);
    const cosHalf = Math.sqrt(Math.max(0, (1 + dotIO) * 0.5));
    const mx = dOut[0] - dIn[0], my = dOut[1] - dIn[1], mz = dOut[2] - dIn[2];
    const ml = Math.hypot(mx, my, mz);
    if (ml > 1e-7 && cosHalf < 0.99999) {
      miterAxes[i] = [mx / ml, my / ml, mz / ml];
      miterScales[i] = Math.min(miterLimit, 1 / Math.max(cosHalf, 1e-4));
    } else {
      miterAxes[i] = null;
    }
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const startsOnTop = !closed && pts[0][1] > pts[n - 1][1];
  const uScale = metric ? Math.PI * 2 * radius : 1;
  const vScale = metric ? totalLen : 1;

  const ringRadius = Array.from(arc, (length, i) => {
    const r = radiusFn ? radiusFn(length / totalLen, i) : radius;
    if (!(r >= 0 && r < Infinity)) throw new RangeError(`tubeSpline: radiusFn must return a radius of 0 or more, got ${r} at t = ${length / totalLen}`);
    return r;
  });

  for (let sIdx = 0; sIdx <= segCount; sIdx++) {
    const pIdx = sIdx % n;
    const p = pts[pIdx], N = normalsF[pIdx], B = binormalsF[pIdx];
    const M = miterAxes[pIdx], mScale = miterScales[pIdx];
    const t = arc[sIdx] / totalLen, rad = ringRadius[sIdx], T = tangents[pIdx];
    const prev = closed && sIdx === 0 ? segCount - 1 : Math.max(sIdx - 1, 0);
    const next = closed && sIdx === segCount ? 1 : Math.min(sIdx + 1, segCount);
    const slope = (ringRadius[next] - ringRadius[prev]) / ((arc[next] - arc[prev] + totalLen) % totalLen || totalLen);

    for (let j = 0; j <= rSegs; j++) {
      const u = j / rSegs;
      const phi = ((j % rSegs) / rSegs) * Math.PI * 2;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const rx = cp * N[0] + sp * B[0], ry = cp * N[1] + sp * B[1], rz = cp * N[2] + sp * B[2];
      let ox = rx, oy = ry, oz = rz;
      if (M && mScale > 1.0001) {
        const extra = (rx * M[0] + ry * M[1] + rz * M[2]) * (mScale - 1);
        ox += M[0] * extra; oy += M[1] * extra; oz += M[2] * extra;
      }
      positions.push(p[0] + rad * ox, p[1] + rad * oy, p[2] + rad * oz);
      const nl = Math.hypot(1, slope);
      normals.push((rx - slope * T[0]) / nl, (ry - slope * T[1]) / nl, (rz - slope * T[2]) / nl);
      uvs.push((startsOnTop ? 1 - u : u) * uScale, (startsOnTop ? t : 1 - t) * vScale);
    }
  }

  const stride = rSegs + 1;
  for (let sIdx = 0; sIdx < segCount; sIdx++) {
    const row0 = sIdx * stride, row1 = row0 + stride;
    for (let j = 0; j < rSegs; j++) {
      const a0 = row0 + j, a1 = a0 + 1, b0 = row1 + j, b1 = b0 + 1;
      if (ringRadius[sIdx] > 0) indices.push(a0, a1, b1);
      if (ringRadius[sIdx + 1] > 0) indices.push(a0, b1, b0);
    }
  }

  if (!closed && capEnds) {
    for (const end of [0, 1]) {
      const at = end ? n - 1 : 0, p = pts[at], N = normalsF[at], B = binormalsF[at];
      const rad = ringRadius[end ? segCount : 0];
      if (rad === 0) continue;
      const facing = tangents[at].map((c) => (end ? c : -c));
      const { right, up } = imageAxes(facing);
      const capScale = metric ? rad * 2 : 1;
      const cIdx = positions.length / 3;
      positions.push(p[0], p[1], p[2]);
      normals.push(...facing);
      uvs.push(0.5 * capScale, 0.5 * capScale);
      const rim = cIdx + 1;
      for (let j = 0; j <= rSegs; j++) {
        const phi = ((j % rSegs) / rSegs) * Math.PI * 2;
        const cp = Math.cos(phi), sp = Math.sin(phi);
        const d = [0, 1, 2].map((k) => cp * N[k] + sp * B[k]);
        positions.push(p[0] + rad * d[0], p[1] + rad * d[1], p[2] + rad * d[2]);
        normals.push(...facing);
        uvs.push(
          (0.5 + 0.5 * (d[0] * right[0] + d[1] * right[1] + d[2] * right[2])) * capScale,
          (0.5 - 0.5 * (d[0] * up[0] + d[1] * up[1] + d[2] * up[2])) * capScale
        );
      }
      for (let j = 0; j < rSegs; j++) {
        if (end) indices.push(cIdx, rim + j, rim + j + 1);
        else indices.push(cIdx, rim + j + 1, rim + j);
      }
    }
  }

  return buildMeshData({ positions, normals, uvs, indices, computeDerivatives });
}

// ============================================================================
// 6. SWEEP (Mitred 2D profile sweep along 3D path with Wang RMF & bevel fallback)
// ============================================================================
export const SWEEP_OPTS = new Set([
  'closed', 'profileClosed', 'capStart', 'capEnd', 'smooth', 'subdivisions',
  'alpha', 'miterLimit', 'scaleFn', 'twistFn', 'creaseAngleDeg', 'up', 'upHint', 'uvMode', 'computeDerivatives',
]);

/**
 * Sweep an arbitrary 2D cross-section profile along an open or closed 3D path using
 * Wang (2008) double-reflection RMF, exact corner mitring with miter-limit bevel fallback,
 * optional `scaleFn`/`twistFn`, and `uvMode: 'metric'`.
 */
export function sweep(profile2D, pathPoints3D, opts = {}) {
  validateOpts('sweep', opts, SWEEP_OPTS, UV_CHOICES);
  const {
    closed = false,
    profileClosed = true,
    capStart = !closed && profileClosed,
    capEnd = !closed && profileClosed,
    smooth = false,
    subdivisions = smooth ? 6 : 1,
    alpha = 0.5,
    miterLimit = 3.0,
    scaleFn = null,
    twistFn = null,
    creaseAngleDeg = 45,
    up = null,
    upHint = null,
    uvMode = 'unit',
    computeDerivatives = true,
  } = opts || {};

  if (!Array.isArray(profile2D) || profile2D.length < (profileClosed ? 3 : 2)) {
    throw new RangeError(`sweep: profile requires at least ${profileClosed ? 3 : 2} 2D points`);
  }
  const prof = profileClosed ? cleanPolygon2D(profile2D) : profile2D.map(pt2);
  if (prof.length < (profileClosed ? 3 : 2)) {
    throw new RangeError('sweep: profile has too few distinct points');
  }
  if (profileClosed && polygonArea(prof) < 0) prof.reverse();

  const frames = computePathFrames(pathPoints3D, { closed, smooth, subdivisions, alpha, up: up ?? upHint }, 'sweep');
  const { positions: pts, normals: normalsF, binormals: binormalsF, totalLength: totalLen, segDirs, segLens, arcFull: arc } = frames;
  const n = pts.length;
  const segCount = closed ? n : n - 1;
  checkAmount('sweep', { 'profile points': prof.length, 'path points': n }, prof.length * n * 2);

  const rings = [];
  for (let i = 0; i < n; i++) {
    const p = pts[i];
    const t = arc[i] / totalLen;
    const rawScale = scaleFn ? scaleFn(t, i) : 1;
    const sx = Array.isArray(rawScale) ? rawScale[0] : rawScale;
    const sy = Array.isArray(rawScale) ? rawScale[1] : rawScale;
    const tw = twistFn ? twistFn(t, i) : 0;
    const ct = Math.cos(tw), st = Math.sin(tw);
    const N = normalsF[i], B = binormalsF[i];
    const Nx = N[0] * ct + B[0] * st, Ny = N[1] * ct + B[1] * st, Nz = N[2] * ct + B[2] * st;
    const Bx = -N[0] * st + B[0] * ct, By = -N[1] * st + B[1] * ct, Bz = -N[2] * st + B[2] * ct;

    const baseVecs = prof.map(([x, y]) => [
      x * sx * Nx + y * sy * Bx,
      x * sx * Ny + y * sy * By,
      x * sx * Nz + y * sy * Bz,
    ]);

    if (!closed && (i === 0 || i === n - 1)) {
      rings.push(baseVecs.map((v) => [p[0] + v[0], p[1] + v[1], p[2] + v[2]]));
      continue;
    }

    const dIn = segDirs[(i - 1 + segCount) % segCount];
    const dOut = segDirs[i % segCount];
    const dotIO = clamp(dIn[0] * dOut[0] + dIn[1] * dOut[1] + dIn[2] * dOut[2], -1, 1);
    const cosHalf = Math.sqrt(Math.max(0, (1 + dotIO) * 0.5));
    const sinHalf = Math.sqrt(Math.max(0, (1 - dotIO) * 0.5));
    const mx = dOut[0] - dIn[0], my = dOut[1] - dIn[1], mz = dOut[2] - dIn[2];
    const ml = Math.hypot(mx, my, mz);

    if (ml <= 1e-7 || cosHalf >= 0.99999) {
      rings.push(baseVecs.map((v) => [p[0] + v[0], p[1] + v[1], p[2] + v[2]]));
      continue;
    }

    const M = [mx / ml, my / ml, mz / ml];
    const miterFactor = 1 / Math.max(cosHalf, 1e-5);
    if (miterFactor <= miterLimit) {
      const k = miterFactor - 1;
      rings.push(baseVecs.map((v) => {
        const extra = (v[0] * M[0] + v[1] * M[1] + v[2] * M[2]) * k;
        return [p[0] + v[0] + M[0] * extra, p[1] + v[1] + M[1] * extra, p[2] + v[2] + M[2] * extra];
      }));
    } else {
      // Miter-limit bevel fallback: clip outer vertices against bevel plane at dBevel along -M
      const invCos = 1 / Math.max(cosHalf, 1e-4);
      const mIn = [(M[0] + sinHalf * dIn[0]) * invCos, (M[1] + sinHalf * dIn[1]) * invCos, (M[2] + sinHalf * dIn[2]) * invCos];
      const mOut = [(M[0] - sinHalf * dOut[0]) * invCos, (M[1] - sinHalf * dOut[1]) * invCos, (M[2] - sinHalf * dOut[2]) * invCos];
      let maxOuter = 0;
      for (const v of baseVecs) {
        const vm = v[0] * M[0] + v[1] * M[1] + v[2] * M[2];
        if (-vm > maxOuter) maxOuter = -vm;
      }
      const dBevel = maxOuter * Math.max(1.0, miterLimit);
      const lenIn = segLens[(i - 1 + segCount) % segCount] * 0.48;
      const lenOut = segLens[i % segCount] * 0.48;
      const ringIn = [], ringOut = [];
      for (const v of baseVecs) {
        const vm = v[0] * M[0] + v[1] * M[1] + v[2] * M[2];
        const vpx = v[0] - vm * M[0], vpy = v[1] - vm * M[1], vpz = v[2] - vm * M[2];
        if (-vm * invCos > dBevel + 1e-9 && sinHalf > 1e-6) {
          const tShift = clamp((dBevel + vm * cosHalf) / sinHalf, -lenIn, lenIn);
          const tShiftOut = clamp(-(dBevel + vm * cosHalf) / sinHalf, -lenOut, lenOut);
          ringIn.push([
            p[0] + vpx + vm * mIn[0] + tShift * dIn[0],
            p[1] + vpy + vm * mIn[1] + tShift * dIn[1],
            p[2] + vpz + vm * mIn[2] + tShift * dIn[2],
          ]);
          ringOut.push([
            p[0] + vpx + vm * mOut[0] + tShiftOut * dOut[0],
            p[1] + vpy + vm * mOut[1] + tShiftOut * dOut[1],
            p[2] + vpz + vm * mOut[2] + tShiftOut * dOut[2],
          ]);
        } else {
          const innerK = Math.min(miterFactor, miterLimit * 2) - 1;
          const ex = vm * innerK;
          const pt = [p[0] + v[0] + M[0] * ex, p[1] + v[1] + M[1] * ex, p[2] + v[2] + M[2] * ex];
          ringIn.push(pt);
          ringOut.push(pt);
        }
      }
      rings.push(ringIn, ringOut);
    }
  }

  return loftSpline(rings, {
    closed,
    ringClosed: profileClosed,
    capStart: !closed && profileClosed && capStart,
    capEnd: !closed && profileClosed && capEnd,
    creaseAngleDeg,
    uvMode,
    computeDerivatives,
  });
}
