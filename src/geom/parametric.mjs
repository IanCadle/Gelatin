// @gelatin/engine/geom/parametric — Mathematical parametric geometry:
// lathe, extrude2D (ear-clipping with holes & bevels), loftSpline, tubeSpline (Bishop frames),
// and exact ISO/AGMA involuteGear with spokes, hub, bore, and horological bevels.

import { buildMeshData, computeNormals, computeSurfaceDerivatives } from './derivatives.mjs';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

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

function validateOpts(fnName, opts, allowed, suggestions = {}) {
  if (!opts || typeof opts !== 'object') return;
  for (const k of Object.keys(opts)) {
    if (!allowed.has(k)) {
      const hint = suggestions[k] ? ` (did you mean "${suggestions[k]}"?)` : '';
      throw new TypeError(`${fnName}: unknown option "${k}"${hint}. Valid options: ${[...allowed].join(', ')}`);
    }
  }
}

const LATHE_OPTS = new Set(['capBottom', 'capTop', 'creaseAngleDeg', 'phiStart', 'phiLength']);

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

  if (typeof phiLength !== 'number' || !Number.isFinite(phiLength) || phiLength <= 0) {
    throw new RangeError(`lathe: phiLength must be a positive finite number, got ${phiLength}`);
  }

  const s = Math.max(3, Math.round(segs));
  if (!Array.isArray(profile2D) || profile2D.length < 2) {
    throw new RangeError('lathe requires an array of at least 2 profile points');
  }
  let pts = profile2D.map(pt2);
  for (let i = 0; i < pts.length; i++) {
    if (pts[i][0] < -1e-9) {
      throw new RangeError(`lathe: profile radius must be >= 0, got ${pts[i][0]} at point ${i}`);
    }
  }

  // Deduplicate adjacent identical points
  const cleaned = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const prev = cleaned[cleaned.length - 1];
    if (Math.hypot(pts[i][0] - prev[0], pts[i][1] - prev[1]) > 1e-7) {
      cleaned.push(pts[i]);
    }
  }
  pts = cleaned;
  if (pts.length < 2) {
    throw new RangeError('lathe requires at least 2 distinct profile points');
  }

  // Auto-orient profiles so outward normals point radially outward (GEOM-13)
  const isClosedProfile = Math.hypot(
    pts[0][0] - pts[pts.length - 1][0],
    pts[0][1] - pts[pts.length - 1][1]
  ) < 1e-5;

  if (isClosedProfile && pts.length >= 4) {
    // Ensure positive orientation so right-hand tangent normal (dy, -dr) points outward
    let area2 = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      area2 += pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1];
    }
    if (area2 < 0) pts.reverse();
  } else if (Math.abs(pts[pts.length - 1][1] - pts[0][1]) < 1e-6 && pts.length >= 3) {
    // Open profile whose start and end lie at the same height (e.g. hollow tube cross-section):
    // use closed signed area to determine CCW outward orientation!
    let area2 = 0;
    for (let i = 0; i < pts.length; i++) {
      const q = pts[(i + 1) % pts.length];
      area2 += pts[i][0] * q[1] - q[0] * pts[i][1];
    }
    if (area2 < 0) pts.reverse();
  } else if (pts[pts.length - 1][1] < pts[0][1]) {
    pts.reverse();
  }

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
  const totalArc = Math.max(arcLen[nPts - 1], 1e-6);
  const cosCrease = Math.cos((creaseAngleDeg * Math.PI) / 180);

  // Build ring definitions with crease splitting
  const ringDefs = [];
  for (let i = 0; i < nPts; i++) {
    const r = Math.max(0, pts[i][0]);
    const y = pts[i][1];
    const vCoord = arcLen[i] / totalArc;

    if (i === 0) {
      ringDefs.push({ r, y, nr: segNr[0], ny: segNy[0], v: vCoord, connectFromPrev: false });
    } else if (i === nPts - 1) {
      ringDefs.push({ r, y, nr: segNr[i - 1], ny: segNy[i - 1], v: vCoord, connectFromPrev: true });
    } else {
      const n0r = segNr[i - 1], n0y = segNy[i - 1];
      const n1r = segNr[i], n1y = segNy[i];
      const dot = n0r * n1r + n0y * n1y;
      if (dot < cosCrease) {
        // Sharp crease: emit split rings
        ringDefs.push({ r, y, nr: n0r, ny: n0y, v: vCoord, connectFromPrev: true });
        ringDefs.push({ r, y, nr: n1r, ny: n1y, v: vCoord, connectFromPrev: false });
      } else {
        let nr = n0r + n1r;
        let ny = n0y + n1y;
        const l = Math.hypot(nr, ny) || 1;
        ringDefs.push({ r, y, nr: nr / l, ny: ny / l, v: vCoord, connectFromPrev: true });
      }
    }
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  const ringStarts = [];
  for (let k = 0; k < ringDefs.length; k++) {
    const def = ringDefs[k];
    const start = positions.length / 3;
    ringStarts.push(start);
    for (let i = 0; i <= s; i++) {
      const u = i / s;
      const theta = phiStart + u * phiLength;
      const st = Math.sin(theta);
      const ct = Math.cos(theta);
      positions.push(def.r * st, def.y, def.r * ct);
      normals.push(def.nr * st, def.ny, def.nr * ct);
      uvs.push(u, def.v);
    }
    if (def.connectFromPrev && k > 0) {
      const prevStart = ringStarts[k - 1];
      const rPrev = ringDefs[k - 1].r;
      const rCurr = def.r;
      for (let i = 0; i < s; i++) {
        const a0 = prevStart + i, a1 = a0 + 1;
        const b0 = start + i, b1 = b0 + 1;
        if (rPrev > 1e-6) indices.push(a0, a1, b1);
        if (rCurr > 1e-6) indices.push(a0, b1, b0);
      }
    }
  }

  // Optional bottom cap (-Y)
  if (!isClosedProfile && capBottom && pts[0][0] > 1e-6) {
    const r0 = pts[0][0], y0 = pts[0][1];
    const cIdx = positions.length / 3;
    positions.push(0, y0, 0);
    normals.push(0, -1, 0);
    uvs.push(0.5, 0.5);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const theta = phiStart + (i / s) * phiLength;
      const st = Math.sin(theta), ct = Math.cos(theta);
      positions.push(r0 * st, y0, r0 * ct);
      normals.push(0, -1, 0);
      uvs.push(0.5 + 0.5 * st, 0.5 + 0.5 * ct);
    }
    for (let i = 0; i < s; i++) {
      indices.push(cIdx, rimStart + i + 1, rimStart + i);
    }
  }

  // Optional top cap (+Y)
  const lastPt = pts[nPts - 1];
  if (!isClosedProfile && capTop && lastPt[0] > 1e-6) {
    const r1 = lastPt[0], y1 = lastPt[1];
    const cIdx = positions.length / 3;
    positions.push(0, y1, 0);
    normals.push(0, 1, 0);
    uvs.push(0.5, 0.5);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const theta = phiStart + (i / s) * phiLength;
      const st = Math.sin(theta), ct = Math.cos(theta);
      positions.push(r1 * st, y1, r1 * ct);
      normals.push(0, 1, 0);
      uvs.push(0.5 + 0.5 * st, 0.5 - 0.5 * ct);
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
function signedArea2D(poly) {
  let a = 0;
  for (let i = 0, n = poly.length; i < n; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % n];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a * 0.5;
}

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
 * Triangulate a 2D simple polygon (CCW) with optional holes (CW) into triangle vertex indices
 * referencing the flat combined array `allPts = [...outer, ...hole0, ...hole1, ...]`.
 * @returns {{ vertices: Array<[number, number]>, triangles: number[] }}
 */
export function triangulatePolygon2D(outerRaw, holesRaw = []) {
  const outer = cleanPolygon2D(outerRaw);
  if (outer.length < 3) return { vertices: outer, triangles: [] };
  if (signedArea2D(outer) < 0) outer.reverse();

  const holes = [];
  for (const hRaw of holesRaw) {
    const h = cleanPolygon2D(hRaw);
    if (h.length < 3) continue;
    if (signedArea2D(h) > 0) h.reverse(); // holes must be CW
    holes.push(h);
  }

  // Flat vertex table so indices stay exact across bridges
  const vertices = outer.map((p) => [p[0], p[1]]);
  // Polygon chain stored as indices into `vertices`
  let chain = outer.map((_, idx) => idx);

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

  const isEar = (node, strict) => {
    const pNode = prevArr[node];
    const nNode = nextArr[node];
    const ia = chain[pNode], ib = chain[node], ic = chain[nNode];
    const a = vertices[ia], b = vertices[ib], c = vertices[ic];
    const area2 = cross2(a[0], a[1], b[0], b[1], c[0], c[1]);
    if (strict ? area2 <= 1e-14 : area2 < -1e-12) return false;

    // Bounding box early reject
    const minX = Math.min(a[0], b[0], c[0]) - 1e-11;
    const maxX = Math.max(a[0], b[0], c[0]) + 1e-11;
    const minY = Math.min(a[1], b[1], c[1]) - 1e-11;
    const maxY = Math.max(a[1], b[1], c[1]) + 1e-11;

    let scan = nextArr[nNode];
    while (scan !== pNode) {
      const ip = chain[scan];
      if (ip !== ia && ip !== ib && ip !== ic) {
        const p = vertices[ip];
        if (p[0] >= minX && p[0] <= maxX && p[1] >= minY && p[1] <= maxY) {
          // Ignore vertices spatially identical to triangle corners (bridge duplicates)
          const da = (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2;
          const db = (p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2;
          const dc = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2;
          if (da > 1e-18 && db > 1e-18 && dc > 1e-18) {
            if (pointInTriangle2D(p[0], p[1], a[0], a[1], b[0], b[1], c[0], c[1], 1e-12)) {
              return false;
            }
          }
        }
      }
      scan = nextArr[scan];
    }
    return true;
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
      nextArr[pNode] = nNode;
      prevArr[nNode] = pNode;
      active[curr] = 0;
      remaining--;
      curr = nNode;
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
          nextArr[pNode] = nNode;
          prevArr[nNode] = pNode;
          active[bestNode] = 0;
          remaining--;
          curr = nNode;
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

  return { vertices, triangles };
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

// --- 2D Geometry Validation Helpers (GEOM-12) ---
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

function polyMinDistance2D(polyA, polyB) {
  let minD = Infinity;
  for (let i = 0; i < polyA.length; i++) {
    const a0 = polyA[i], a1 = polyA[(i + 1) % polyA.length];
    for (let j = 0; j < polyB.length; j++) {
      const b0 = polyB[j], b1 = polyB[(j + 1) % polyB.length];
      if (segsIntersect2D(a0, a1, b0, b1)) return 0;
      const d = Math.min(
        pointToSegDist2D(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
        pointToSegDist2D(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
      );
      if (d < minD) minD = d;
    }
  }
  return minD;
}

function polySelfIntersects2D(poly) {
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n];
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      if (segsIntersect2D(a, b, poly[j], poly[(j + 1) % n])) return true;
    }
  }
  return false;
}

function contoursValid2D(outer, holes) {
  if (signedArea2D(outer) <= 1e-12) return false;
  if (outer.length <= 256 && polySelfIntersects2D(outer)) return false;
  for (let i = 0; i < holes.length; i++) {
    const h = holes[i];
    if (signedArea2D(h) >= -1e-12) return false;
    if (h.length <= 256 && polySelfIntersects2D(h)) return false;
    // Check all hole vertices strictly inside outer and no edge crosses outer
    for (let k = 0; k < h.length; k++) {
      if (!pointInPoly2D(h[k][0], h[k][1], outer)) return false;
    }
    if (polyMinDistance2D(outer, h) <= 1e-9) return false;
    for (let j = i + 1; j < holes.length; j++) {
      const h2 = holes[j];
      if (polyMinDistance2D(h, h2) <= 1e-9) return false;
      if (pointInPoly2D(h[0][0], h[0][1], h2) || pointInPoly2D(h2[0][0], h2[0][1], h)) return false;
    }
  }
  return true;
}

const EXTRUDE2D_OPTS = new Set(['bevelSize', 'bevelSegs', 'holes', 'centerZ', 'axis', 'computeDerivatives']);

/**
 * Extrude a 2D polygon (convex or concave, with optional holes and quarter-circle side bevels).
 * Default extrudes XY along Z (`[-depth/2, +depth/2]`); pass `axis: 'y'` for XZ extrusion along Y.
 */
export function extrude2D(points2D, depth = 1, opts = {}) {
  validateOpts('extrude2D', opts, EXTRUDE2D_OPTS, { bevel: 'bevelSize', bevelThickness: 'bevelSize', bevelSegments: 'bevelSegs' });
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
  if (signedArea2D(outer) < 0) outer.reverse();
  if (Math.abs(signedArea2D(outer)) <= 1e-14) {
    throw new RangeError('extrude2D: outer polygon has zero area');
  }

  const cleanHoles = [];
  for (const h of holes) {
    const ch = cleanPolygon2D(h);
    if (ch.length < 3) continue;
    if (signedArea2D(ch) > 0) ch.reverse();
    cleanHoles.push(ch);
  }

  // Validate holes are strictly inside outer and mutually disjoint (GEOM-12)
  for (let i = 0; i < cleanHoles.length; i++) {
    const h = cleanHoles[i];
    // Fast bbox reject + exact containment & edge intersection check
    let minD = Infinity;
    for (let k = 0; k < h.length; k++) {
      if (!pointInPoly2D(h[k][0], h[k][1], outer)) {
        throw new RangeError(`extrude2D: hole ${i} lies outside the outer contour`);
      }
    }
    minD = polyMinDistance2D(outer, h);
    if (minD <= 1e-9) {
      throw new RangeError(`extrude2D: hole ${i} intersects or touches the outer contour`);
    }
    for (let j = i + 1; j < cleanHoles.length; j++) {
      const h2 = cleanHoles[j];
      // Fast bbox pre-check before exact O(m*n) test (keeps 100-hole benchmarks super fast!)
      let minAx = Infinity, minAy = Infinity, maxAx = -Infinity, maxAy = -Infinity;
      for (const p of h) { if (p[0] < minAx) minAx = p[0]; if (p[0] > maxAx) maxAx = p[0]; if (p[1] < minAy) minAy = p[1]; if (p[1] > maxAy) maxAy = p[1]; }
      let minBx = Infinity, minBy = Infinity, maxBx = -Infinity, maxBy = -Infinity;
      for (const p of h2) { if (p[0] < minBx) minBx = p[0]; if (p[0] > maxBx) maxBx = p[0]; if (p[1] < minBy) minBy = p[1]; if (p[1] > maxBy) maxBy = p[1]; }
      if (maxAx < minBx - 1e-9 || maxBx < minAx - 1e-9 || maxAy < minBy - 1e-9 || maxBy < minAy - 1e-9) {
        continue;
      }
      const dHH = polyMinDistance2D(h, h2);
      if (dHH <= 1e-9 || pointInPoly2D(h[0][0], h[0][1], h2) || pointInPoly2D(h2[0][0], h2[0][1], h)) {
        throw new RangeError(`extrude2D: holes ${i} and ${j} overlap or touch each other`);
      }
    }
  }

  // Compute 2D bounds for cap UVs and safe bevel clamping
  let minU = Infinity, minV = Infinity, maxU = -Infinity, maxV = -Infinity;
  for (const p of outer) {
    if (p[0] < minU) minU = p[0]; if (p[0] > maxU) maxU = p[0];
    if (p[1] < minV) minV = p[1]; if (p[1] > maxV) maxV = p[1];
  }
  const spanU = Math.max(maxU - minU, 1e-6);
  const spanV = Math.max(maxV - minV, 1e-6);

  const bSegsRaw = bevelSize > 1e-8 ? Math.max(1, Math.round(bevelSegs)) : 0;
  let bSize = bSegsRaw > 0 ? Math.min(bevelSize, depth * 0.42, Math.min(spanU, spanV) * 0.44) : 0;

  if (bSize > 1e-9) {
    // Limit bevel by smallest wall gap between outer & holes and between pairs of holes (GEOM-12)
    let minWall = Math.min(spanU, spanV);
    for (let i = 0; i < cleanHoles.length; i++) {
      const dOH = polyMinDistance2D(outer, cleanHoles[i]);
      if (dOH < minWall) minWall = dOH;
      for (let j = i + 1; j < cleanHoles.length; j++) {
        const dHH = polyMinDistance2D(cleanHoles[i], cleanHoles[j]);
        if (dHH < minWall) minWall = dHH;
      }
    }
    bSize = Math.min(bSize, minWall * 0.42);

    // Verify that inset outer + expanded holes remain strictly valid without inversion or crossing
    if (bSize > 1e-9) {
      let testOuter = offsetContour2D(outer, bSize);
      let testHoles = cleanHoles.map((h) => offsetContour2D(h, bSize));
      let shrinkIt = 0;
      while (!contoursValid2D(testOuter, testHoles) && shrinkIt++ < 16) {
        bSize *= 0.5;
        if (bSize <= 1e-9) { bSize = 0; break; }
        testOuter = offsetContour2D(outer, bSize);
        testHoles = cleanHoles.map((h) => offsetContour2D(h, bSize));
      }
    }
  }
  const bSegs = bSize > 1e-9 ? bSegsRaw : 0;

  // Map 2D (u, v) + extrusion height w -> 3D (x, y, z) keeping right-handed CCW:
  // axis === 'z': (u, v, w) -> (+X, +Y, +Z), cap +w has normal (0, 0, +1)
  // axis === 'y': (u, w, -v) -> (+X, +Y, -Z), wait: check (+X) x (-Z) = +Y!
  //   Verify: in 2D CCW (u, v), (du, dv) = (1,0) x (0,1) -> (1,0,0) x (0,0,-1) = (0,+1,0) = +Y!
  //   And (u, v) = (r*cos(theta), r*sin(theta)) maps to (r*cos(theta), w, -r*sin(theta)),
  //   matching Gelatin 4's exact right-handed Y-up polar convention!
  const to3D = axis === 'y'
    ? (u, v, w) => [u, w, -v]
    : (u, v, w) => [u, v, w];
  const capFrontNormal = axis === 'y' ? [0, 1, 0] : [0, 0, 1];
  const capBackNormal = axis === 'y' ? [0, -1, 0] : [0, 0, -1];

  const wMin = centerZ ? -depth * 0.5 : 0;
  const wMax = centerZ ? depth * 0.5 : depth;

  // Build bevel slice stack from back cap (wMin) to front cap (wMax)
  const slices = []; // { w, inset }
  if (bSegs > 0) {
    for (let k = 0; k <= bSegs; k++) {
      const a = (k / bSegs) * Math.PI * 0.5; // 0 = cap edge (max inset), PI/2 = side wall (0 inset)
      slices.push({
        w: wMin + bSize * (1 - Math.cos(a)),
        inset: bSize * (1 - Math.sin(a)),
      });
    }
    for (let k = 0; k <= bSegs; k++) {
      const a = (k / bSegs) * Math.PI * 0.5; // 0 = side wall (0 inset), PI/2 = cap edge (max inset)
      slices.push({
        w: wMax - bSize * (1 - Math.sin(a)),
        inset: bSize * (1 - Math.cos(a)),
      });
    }
  } else {
    slices.push({ w: wMin, inset: 0 });
    slices.push({ w: wMax, inset: 0 });
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  // 1. Triangulate inset cap polygon (outer + holes)
  const capOuter = offsetContour2D(outer, bSize);
  const capHoles = cleanHoles.map((h) => offsetContour2D(h, bSize));
  const tri = triangulatePolygon2D(capOuter, capHoles);

  // Front cap (+wMax, CCW)
  const frontBase = positions.length / 3;
  for (const p of tri.vertices) {
    const q = to3D(p[0], p[1], wMax);
    positions.push(q[0], q[1], q[2]);
    normals.push(capFrontNormal[0], capFrontNormal[1], capFrontNormal[2]);
    uvs.push((p[0] - minU) / spanU, (p[1] - minV) / spanV);
  }
  for (let i = 0; i < tri.triangles.length; i += 3) {
    indices.push(frontBase + tri.triangles[i], frontBase + tri.triangles[i + 1], frontBase + tri.triangles[i + 2]);
  }

  // Back cap (wMin, reversed winding)
  const backBase = positions.length / 3;
  for (const p of tri.vertices) {
    const q = to3D(p[0], p[1], wMin);
    positions.push(q[0], q[1], q[2]);
    normals.push(capBackNormal[0], capBackNormal[1], capBackNormal[2]);
    uvs.push((p[0] - minU) / spanU, (p[1] - minV) / spanV);
  }
  for (let i = 0; i < tri.triangles.length; i += 3) {
    indices.push(backBase + tri.triangles[i], backBase + tri.triangles[i + 2], backBase + tri.triangles[i + 1]);
  }

  // 2. Stitch side walls & bevel strips for outer contour + every hole contour
  const allContours = [outer, ...cleanHoles];
  const invDepth = 1 / Math.max(depth, 1e-6);

  for (const contour of allContours) {
    const n = contour.length;
    // Precompute perimeter arc lengths for arc-length UVs
    const arc = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      const a = contour[i];
      const b = contour[(i + 1) % n];
      arc[i + 1] = arc[i] + Math.hypot(b[0] - a[0], b[1] - a[1]);
    }
    const perim = Math.max(arc[n], 1e-6);

    const ringConts = slices.map((sl) => offsetContour2D(contour, sl.inset));

    // Build per-edge faceted/smooth wall strips (split at sharp 2D corners > 42 deg so crisp corners stay sharp)
    const cosCorner = Math.cos((42 * Math.PI) / 180);
    const edgeDirs = new Array(n);
    for (let i = 0; i < n; i++) {
      const a = contour[i], b = contour[(i + 1) % n];
      const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      edgeDirs[i] = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
    }

    // Emit each quad strip around contour
    for (let i = 0; i < n; i++) {
      const iNext = (i + 1) % n;
      const u0 = arc[i] / perim;
      const u1 = arc[i + 1] / perim;

      for (let sIdx = 0; sIdx < slices.length - 1; sIdx++) {
        const w0 = slices[sIdx].w;
        const w1 = slices[sIdx + 1].w;
        const p00 = to3D(ringConts[sIdx][i][0], ringConts[sIdx][i][1], w0);
        const p10 = to3D(ringConts[sIdx][iNext][0], ringConts[sIdx][iNext][1], w0);
        const p11 = to3D(ringConts[sIdx + 1][iNext][0], ringConts[sIdx + 1][iNext][1], w1);
        const p01 = to3D(ringConts[sIdx + 1][i][0], ringConts[sIdx + 1][i][1], w1);

        // Compute quad outward normal via CCW cross: (p10 - p00) x (p11 - p00)
        // Check: for outer CCW contour, edge i->iNext goes CCW; w goes w0 -> w1 (+Z or +Y).
        // (+tangent) x (+w) points OUTWARD!
        // For CW hole contour, edge i->iNext goes CW; (+tangent) x (+w) points INWARD into the hole!
        const e1x = p10[0] - p00[0], e1y = p10[1] - p00[1], e1z = p10[2] - p00[2];
        const e2x = p01[0] - p00[0], e2y = p01[1] - p00[1], e2z = p01[2] - p00[2];
        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        const nl = Math.hypot(nx, ny, nz);
        if (nl < 1e-12) continue;
        nx /= nl; ny /= nl; nz /= nl;

        const v0 = (w0 - wMin) * invDepth;
        const v1 = (w1 - wMin) * invDepth;

        const base = positions.length / 3;
        positions.push(p00[0], p00[1], p00[2]);
        positions.push(p10[0], p10[1], p10[2]);
        positions.push(p11[0], p11[1], p11[2]);
        positions.push(p01[0], p01[1], p01[2]);

        for (let k = 0; k < 4; k++) normals.push(nx, ny, nz);
        uvs.push(u0, v0, u1, v0, u1, v1, u0, v1);

        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
      }
    }
  }

  return buildMeshData({
    positions,
    normals,
    uvs,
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

const LOFT_OPTS = new Set(['closed', 'ringClosed', 'capStart', 'capEnd', 'creaseAngleDeg']);

function newellNormal3D(ring) {
  let nx = 0, ny = 0, nz = 0;
  const n = ring.length;
  for (let i = 0; i < n; i++) {
    const a = ring[i], b = ring[(i + 1) % n];
    nx += (a[1] - b[1]) * (a[2] + b[2]);
    ny += (a[2] - b[2]) * (a[0] + b[0]);
    nz += (a[0] - b[0]) * (a[1] + b[1]);
  }
  const l = Math.hypot(nx, ny, nz);
  return l > 0 ? [nx / l, ny / l, nz / l] : [0, 0, 1];
}

function appendPlanarCap(ring, desiredNormal, positions, normals, uvs, indices) {
  const n = ring.length;
  if (n < 3) return;
  let cx = 0, cy = 0, cz = 0;
  for (const p of ring) { cx += p[0]; cy += p[1]; cz += p[2]; }
  cx /= n; cy /= n; cz /= n;

  // Build orthonormal tangent basis (U, V) with U x V = desiredNormal
  const N = desiredNormal;
  const ref = Math.abs(N[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let ux = ref[1] * N[2] - ref[2] * N[1];
  let uy = ref[2] * N[0] - ref[0] * N[2];
  let uz = ref[0] * N[1] - ref[1] * N[0];
  const ul = Math.hypot(ux, uy, uz) || 1;
  ux /= ul; uy /= ul; uz /= ul;
  const vx = N[1] * uz - N[2] * uy;
  const vy = N[2] * ux - N[0] * uz;
  const vz = N[0] * uy - N[1] * ux;

  // Project ring onto 2D plane (u, v)
  const poly2D = new Array(n);
  let minU = Infinity, minV = Infinity, maxU = -Infinity, maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    const dx = ring[i][0] - cx, dy = ring[i][1] - cy, dz = ring[i][2] - cz;
    const u = dx * ux + dy * uy + dz * uz;
    const v = dx * vx + dy * vy + dz * vz;
    poly2D[i] = [u, v];
    if (u < minU) minU = u; if (u > maxU) maxU = u;
    if (v < minV) minV = v; if (v > maxV) maxV = v;
  }
  const area = signedArea2D(poly2D);
  if (Math.abs(area) <= 1e-14) return;
  const spanU = Math.max(maxU - minU, 1e-6);
  const spanV = Math.max(maxV - minV, 1e-6);

  // Triangulate in 2D (triangulatePolygon2D reverses CW -> CCW automatically, so lift back cleanly)
  const orientedPts = area < 0 ? ring.slice().reverse() : ring;
  const oriented2D = area < 0 ? poly2D.slice().reverse() : poly2D;
  const tri = triangulatePolygon2D(oriented2D, []);
  if (tri.triangles.length === 0) return;

  // Map clean triangulated vertices back to 3D via plane basis (exact for planar rings)
  const base = positions.length / 3;
  for (const q of tri.vertices) {
    positions.push(cx + q[0] * ux + q[1] * vx, cy + q[0] * uy + q[1] * vy, cz + q[0] * uz + q[1] * vz);
    normals.push(N[0], N[1], N[2]);
    uvs.push((q[0] - minU) / spanU, (q[1] - minV) / spanV);
  }
  for (let i = 0; i < tri.triangles.length; i += 3) {
    indices.push(base + tri.triangles[i], base + tri.triangles[i + 1], base + tri.triangles[i + 2]);
  }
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

  // Compute quad area-weighted normals & verify outward orientation relative to ring centroids
  const quadNx = new Float64Array(ringSteps * segCols);
  const quadNy = new Float64Array(ringSteps * segCols);
  const quadNz = new Float64Array(ringSteps * segCols);
  const quadUx = new Float64Array(ringSteps * segCols);
  const quadUy = new Float64Array(ringSteps * segCols);
  const quadUz = new Float64Array(ringSteps * segCols);
  let outwardScore = 0;

  for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
    const ring0 = rings[rIdx % numRings];
    const ring1 = rings[(rIdx + 1) % numRings];
    const c = centroids[rIdx % numRings];
    for (let j = 0; j < segCols; j++) {
      const p00 = ring0[j % ringN];
      const p10 = ring0[(j + 1) % ringN];
      const p11 = ring1[(j + 1) % ringN];
      const p01 = ring1[j % ringN];
      // Sum both triangle cross products for exact quad area-weighted normal
      const e1x = p10[0] - p00[0], e1y = p10[1] - p00[1], e1z = p10[2] - p00[2];
      const e2x = p11[0] - p00[0], e2y = p11[1] - p00[1], e2z = p11[2] - p00[2];
      const e3x = p01[0] - p00[0], e3y = p01[1] - p00[1], e3z = p01[2] - p00[2];
      const nx = (e1y * e2z - e1z * e2y) + (e2y * e3z - e2z * e3y);
      const ny = (e1z * e2x - e1x * e2z) + (e2z * e3x - e2x * e3z);
      const nz = (e1x * e2y - e1y * e2x) + (e2x * e3y - e2y * e3x);
      const qi = rIdx * segCols + j;
      quadNx[qi] = nx; quadNy[qi] = ny; quadNz[qi] = nz;
      const mx = (p00[0] + p10[0] + p11[0] + p01[0]) * 0.25 - c[0];
      const my = (p00[1] + p10[1] + p11[1] + p01[1]) * 0.25 - c[1];
      const mz = (p00[2] + p10[2] + p11[2] + p01[2]) * 0.25 - c[2];
      outwardScore += nx * mx + ny * my + nz * mz;
    }
  }

  const flipped = outwardScore < 0;
  for (let qi = 0; qi < ringSteps * segCols; qi++) {
    if (flipped) {
      quadNx[qi] = -quadNx[qi];
      quadNy[qi] = -quadNy[qi];
      quadNz[qi] = -quadNz[qi];
    }
    const l = Math.hypot(quadNx[qi], quadNy[qi], quadNz[qi]);
    if (l > 0) {
      quadUx[qi] = quadNx[qi] / l;
      quadUy[qi] = quadNy[qi] / l;
      quadUz[qi] = quadNz[qi] / l;
    } else {
      quadUx[qi] = 0; quadUy[qi] = 1; quadUz[qi] = 0;
    }
  }

  // Detect sharp circumferential creases per column (GEOM-14) while smoothing round UV/ring seams (GEOM-4)
  const cosCrease = Math.cos((clamp(creaseAngleDeg, 0, 180) * Math.PI) / 180);
  const colCrease = new Uint8Array(segCols + 1);
  for (let j = 0; j < segCols; j++) {
    if (!ringClosed && j === 0) continue;
    const jPrev = (j - 1 + segCols) % segCols;
    let sharp = false;
    for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
      const q0 = rIdx * segCols + jPrev;
      const q1 = rIdx * segCols + j;
      const l0 = Math.hypot(quadNx[q0], quadNy[q0], quadNz[q0]);
      const l1 = Math.hypot(quadNx[q1], quadNy[q1], quadNz[q1]);
      if (l0 > 0 && l1 > 0) {
        const dot = quadUx[q0] * quadUx[q1] + quadUy[q0] * quadUy[q1] + quadUz[q0] * quadUz[q1];
        if (dot < cosCrease) { sharp = true; break; }
      }
    }
    if (sharp) colCrease[j] = 1;
  }
  if (ringClosed) colCrease[segCols] = colCrease[0];

  // Emit side quads: split vertices across sharp creases, smooth across smooth columns & seams!
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  // Build vertex normal for vertex corner (rIdx, j, side) where side = 0 (left of j) or 1 (right of j)
  // Smooth averaging spans adjacent rings (wrapping if closed) and adjacent columns (wrapping if ringClosed and not creased!)
  const calcVertexNormal = (rIdx, colJ, side) => {
    const rList = [];
    if (closed) {
      rList.push((rIdx - 1 + ringSteps) % ringSteps, rIdx % ringSteps);
    } else {
      if (rIdx > 0) rList.push(rIdx - 1);
      if (rIdx < ringSteps) rList.push(rIdx);
    }
    const cList = [];
    if (colCrease[colJ]) {
      // Hard crease: only include the face on the requested side!
      cList.push(side === 0 ? ((colJ - 1 + segCols) % segCols) : (colJ % segCols));
    } else {
      if (ringClosed) {
        cList.push((colJ - 1 + segCols) % segCols, colJ % segCols);
      } else {
        if (colJ > 0) cList.push(colJ - 1);
        if (colJ < segCols) cList.push(colJ);
      }
    }
    // Check longitudinal crease against the primary reference quad
    const refR = rList[rList.length - 1];
    const refC = cList[0];
    const refQ = refR * segCols + refC;
    const rux = quadUx[refQ], ruy = quadUy[refQ], ruz = quadUz[refQ];

    let sx = 0, sy = 0, sz = 0;
    for (const r of rList) {
      for (const c of cList) {
        const qi = r * segCols + c;
        const dot = quadUx[qi] * rux + quadUy[qi] * ruy + quadUz[qi] * ruz;
        if (dot >= cosCrease || rList.length === 1) {
          sx += quadNx[qi];
          sy += quadNy[qi];
          sz += quadNz[qi];
        }
      }
    }
    const l = Math.hypot(sx, sy, sz);
    return l > 0 ? [sx / l, sy / l, sz / l] : [rux, ruy, ruz];
  };

  // Build column vertex strips (each segment j uses left-side vertices at col j with side=1, and right-side at col j+1 with side=0)
  // Share vertices along smooth columns for compact indexed mesh!
  const hasAnyCrease = colCrease.some((v) => v === 1);
  if (!hasAnyCrease) {
    const uCols = segCols + 1;
    for (let rIdx = 0; rIdx <= ringSteps; rIdx++) {
      const ring = rings[rIdx % numRings];
      const vCoord = vArc[rIdx] / totalV;
      const uNorm = ringUCoords[rIdx];
      for (let j = 0; j < uCols; j++) {
        const p = ring[j % ringN];
        const nrm = calcVertexNormal(rIdx, j % segCols, 1);
        positions.push(p[0], p[1], p[2]);
        normals.push(nrm[0], nrm[1], nrm[2]);
        uvs.push(uNorm[j], vCoord);
      }
    }
    for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
      const row0 = rIdx * uCols;
      const row1 = (rIdx + 1) * uCols;
      for (let j = 0; j < segCols; j++) {
        const a0 = row0 + j, a1 = a0 + 1;
        const b0 = row1 + j, b1 = b0 + 1;
        if (flipped) indices.push(a0, b1, a1, a0, b0, b1);
        else indices.push(a0, a1, b1, a0, b1, b0);
      }
    }
  } else {
    // Emit each smooth strip between creases with split corner vertices (crisp 0-deg error on square/L sections!)
    for (let j = 0; j < segCols; j++) {
      const jNext = j + 1;
      for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
        const ring0 = rings[rIdx % numRings];
        const ring1 = rings[(rIdx + 1) % numRings];
        const p00 = ring0[j % ringN];
        const p10 = ring0[jNext % ringN];
        const p11 = ring1[jNext % ringN];
        const p01 = ring1[j % ringN];

        const n00 = calcVertexNormal(rIdx, j, 1);
        const n10 = calcVertexNormal(rIdx, jNext, 0);
        const n11 = calcVertexNormal(rIdx + 1, jNext, 0);
        const n01 = calcVertexNormal(rIdx + 1, j, 1);

        const v0 = vArc[rIdx] / totalV;
        const v1 = vArc[rIdx + 1] / totalV;
        const u00 = ringUCoords[rIdx][j], u10 = ringUCoords[rIdx][jNext];
        const u01 = ringUCoords[rIdx + 1][j], u11 = ringUCoords[rIdx + 1][jNext];

        const base = positions.length / 3;
        positions.push(p00[0], p00[1], p00[2], p10[0], p10[1], p10[2], p11[0], p11[1], p11[2], p01[0], p01[1], p01[2]);
        normals.push(n00[0], n00[1], n00[2], n10[0], n10[1], n10[2], n11[0], n11[1], n11[2], n01[0], n01[1], n01[2]);
        uvs.push(u00, v0, u10, v0, u11, v1, u01, v1);

        if (flipped) indices.push(base, base + 2, base + 1, base, base + 3, base + 2);
        else indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
      }
    }
  }

  // Optional start & end planar triangulated caps (works on BOTH convex & concave L/C sections!)
  if (!closed && capStart && ringClosed) {
    const startN = newellNormal3D(rings[0]);
    const dirToNext = [centroids[1][0] - centroids[0][0], centroids[1][1] - centroids[0][1], centroids[1][2] - centroids[0][2]];
    const dotS = startN[0] * dirToNext[0] + startN[1] * dirToNext[1] + startN[2] * dirToNext[2];
    const desiredStartN = dotS > 0 ? [-startN[0], -startN[1], -startN[2]] : startN;
    appendPlanarCap(rings[0], desiredStartN, positions, normals, uvs, indices);
  }

  if (!closed && capEnd && ringClosed) {
    const last = numRings - 1;
    const endN = newellNormal3D(rings[last]);
    const dirFromPrev = [centroids[last][0] - centroids[last - 1][0], centroids[last][1] - centroids[last - 1][1], centroids[last][2] - centroids[last - 1][2]];
    const dotE = endN[0] * dirFromPrev[0] + endN[1] * dirFromPrev[1] + endN[2] * dirFromPrev[2];
    const desiredEndN = dotE < 0 ? [-endN[0], -endN[1], -endN[2]] : endN;
    appendPlanarCap(rings[last], desiredEndN, positions, normals, uvs, indices);
  }

  return buildMeshData({
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs,
    indices: new Uint32Array(indices),
    computeDerivatives: true,
  });
}

const TUBE_OPTS = new Set(['radialSegs', 'closed', 'radiusFn', 'capEnds', 'smooth', 'subdivisions', 'miterLimit']);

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

  if (subdivisions > 1 && pts.length >= 3) {
    pts = sampleCatmullRom3D(pts, closed, Math.round(subdivisions));
  }

  const n = pts.length;
  const rSegs = Math.max(3, Math.round(radialSegs));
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

  // Vertex bisector tangents & in-plane corner mitre axes (GEOM-9)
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

  for (let sIdx = 0; sIdx <= segCount; sIdx++) {
    const pIdx = sIdx % n;
    const p = pts[pIdx];
    const N = normalsF[pIdx];
    const B = binormalsF[pIdx];
    const M = miterAxes[pIdx];
    const mScale = miterScales[pIdx];
    const t = arc[sIdx] / totalLen;
    const rad = typeof radiusFn === 'function' ? radiusFn(t, sIdx) : radius;

    for (let j = 0; j <= rSegs; j++) {
      const u = j / rSegs;
      const phi = u * Math.PI * 2;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const rx = cp * N[0] + sp * B[0];
      const ry = cp * N[1] + sp * B[1];
      const rz = cp * N[2] + sp * B[2];
      // Stretch along the in-plane bend axis M by 1/cos(halfAngle) so the circular cross-section
      // maintains full radius `rad` through sharp corners without pinching (GEOM-9)!
      let ox = rx, oy = ry, oz = rz;
      if (M && mScale > 1.0001) {
        const projM = rx * M[0] + ry * M[1] + rz * M[2];
        const extra = projM * (mScale - 1);
        ox += M[0] * extra;
        oy += M[1] * extra;
        oz += M[2] * extra;
      }
      positions.push(p[0] + rad * ox, p[1] + rad * oy, p[2] + rad * oz);
      normals.push(rx, ry, rz);
      uvs.push(u, t);
    }
  }

  const stride = rSegs + 1;
  for (let sIdx = 0; sIdx < segCount; sIdx++) {
    const row0 = sIdx * stride;
    const row1 = (sIdx + 1) * stride;
    for (let j = 0; j < rSegs; j++) {
      const a0 = row0 + j, a1 = a0 + 1;
      const b0 = row1 + j, b1 = b0 + 1;
      indices.push(a0, a1, b1, a0, b1, b0);
    }
  }

  // Optional end caps
  if (!closed && capEnds) {
    const rStart = typeof radiusFn === 'function' ? radiusFn(0, 0) : radius;
    if (rStart > 1e-12) {
      const p = pts[0], T = tangents[0], N = normalsF[0], B = binormalsF[0];
      const cIdx = positions.length / 3;
      positions.push(p[0], p[1], p[2]);
      normals.push(-T[0], -T[1], -T[2]);
      uvs.push(0.5, 0.5);
      const rim = positions.length / 3;
      for (let j = 0; j <= rSegs; j++) {
        const phi = (j / rSegs) * Math.PI * 2;
        const cp = Math.cos(phi), sp = Math.sin(phi);
        positions.push(p[0] + rStart * (cp * N[0] + sp * B[0]), p[1] + rStart * (cp * N[1] + sp * B[1]), p[2] + rStart * (cp * N[2] + sp * B[2]));
        normals.push(-T[0], -T[1], -T[2]);
        uvs.push(0.5 + 0.5 * cp, 0.5 + 0.5 * sp);
      }
      for (let j = 0; j < rSegs; j++) {
        indices.push(cIdx, rim + j + 1, rim + j);
      }
    }

    const rEnd = typeof radiusFn === 'function' ? radiusFn(1, segCount) : radius;
    if (rEnd > 1e-12) {
      const last = n - 1;
      const p = pts[last], T = tangents[last], N = normalsF[last], B = binormalsF[last];
      const cIdx = positions.length / 3;
      positions.push(p[0], p[1], p[2]);
      normals.push(T[0], T[1], T[2]);
      uvs.push(0.5, 0.5);
      const rim = positions.length / 3;
      for (let j = 0; j <= rSegs; j++) {
        const phi = (j / rSegs) * Math.PI * 2;
        const cp = Math.cos(phi), sp = Math.sin(phi);
        positions.push(p[0] + rEnd * (cp * N[0] + sp * B[0]), p[1] + rEnd * (cp * N[1] + sp * B[1]), p[2] + rEnd * (cp * N[2] + sp * B[2]));
        normals.push(T[0], T[1], T[2]);
        uvs.push(0.5 + 0.5 * cp, 0.5 + 0.5 * sp);
      }
      for (let j = 0; j < rSegs; j++) {
        indices.push(cIdx, rim + j, rim + j + 1);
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

const GEAR_OPTS = new Set([
  'teeth', 'module', 'thickness', 'boreRadius', 'spokes', 'rimWidth',
  'bevel', 'pressureAngleDeg', 'hubRadius', 'toothSteps', 'backlash',
]);

// ============================================================================
// 5. TRUE MATHEMATICAL INVOLUTE GEAR (ISO / AGMA metric spur gear in XZ plane, Y axis)
// ============================================================================
/**
 * Generate a true mathematical involute spur gear in the XZ plane rotating around Y.
 * Tooth #0 centerline points along +X (theta = 0); polar angle maps (x = r*cos(theta), z = -r*sin(theta))
 * so positive rotY directly advances theta (right-handed CCW around +Y).
 */
export function involuteGear(opts = {}) {
  validateOpts('involuteGear', opts, GEAR_OPTS, { numTeeth: 'teeth', bore: 'boreRadius', pressureAngle: 'pressureAngleDeg' });
  const {
    teeth = 24,
    module: rawModule = 0.0005,
    thickness: rawThickness,
    boreRadius: rawBoreRadius,
    spokes = 5,
    rimWidth = null,
    bevel: rawBevel,
    pressureAngleDeg = 20,
    hubRadius = null,
    toothSteps: rawToothSteps,
    backlash = 0.025,
  } = opts || {};

  if (typeof teeth !== 'number' || !Number.isFinite(teeth) || !Number.isInteger(teeth) || teeth < 6) {
    throw new RangeError(`involuteGear: teeth must be an integer >= 6, got ${teeth}`);
  }
  if (typeof rawModule !== 'number' || !Number.isFinite(rawModule) || rawModule <= 0) {
    throw new RangeError(`involuteGear: module must be a positive finite number, got ${rawModule}`);
  }
  if (typeof pressureAngleDeg !== 'number' || !Number.isFinite(pressureAngleDeg) || pressureAngleDeg <= 5 || pressureAngleDeg >= 45) {
    throw new RangeError(`involuteGear: pressureAngleDeg must be in (5, 45), got ${pressureAngleDeg}`);
  }

  const z = teeth;
  const m = rawModule;
  const alpha = (pressureAngleDeg * Math.PI) / 180;
  const invAlpha = Math.tan(alpha) - alpha;

  const pitchRadius = 0.5 * m * z;
  const addendum = 1.0 * m;
  const dedendum = 1.25 * m;
  const baseRadius = pitchRadius * Math.cos(alpha);
  let outerRadius = pitchRadius + addendum;
  const rootRadius = Math.max(pitchRadius - dedendum, m * 0.5);

  // Derive scale-consistent defaults from module `m` (GEOM-7)
  const thickness = rawThickness !== undefined ? rawThickness : (m * 2.4);
  if (typeof thickness !== 'number' || !Number.isFinite(thickness) || thickness <= 0) {
    throw new RangeError(`involuteGear: thickness must be a positive finite number, got ${thickness}`);
  }
  const boreRadius = rawBoreRadius !== undefined
    ? rawBoreRadius
    : Math.min(m * 2.0, rootRadius * 0.45);
  if (typeof boreRadius !== 'number' || !Number.isFinite(boreRadius) || boreRadius < 0) {
    throw new RangeError(`involuteGear: boreRadius must be a non-negative finite number, got ${boreRadius}`);
  }
  // Reject bore that does not safely fit underneath the tooth root circle (GEOM-7)
  const maxSafeBore = rootRadius * 0.88;
  if (boreRadius > maxSafeBore) {
    throw new RangeError(
      `involuteGear: boreRadius (${boreRadius}) does not fit under rootRadius (${rootRadius.toFixed(6)}); maximum allowed bore is ${maxSafeBore.toFixed(6)}`
    );
  }
  const bevel = rawBevel !== undefined ? rawBevel : (m * 0.16);
  if (typeof bevel !== 'number' || !Number.isFinite(bevel) || bevel < 0) {
    throw new RangeError(`involuteGear: bevel must be a non-negative finite number, got ${bevel}`);
  }

  const tau = (2 * Math.PI) / z; // angular pitch per tooth
  // Half tooth angular thickness at pitch circle (with slight mechanical backlash so gears never clip)
  const halfPitchAngle = tau * 0.25 * (1 - backlash);
  const halfBaseAngle = halfPitchAngle + invAlpha;

  // Guard against pointed/crossing involute tip on low-tooth-count pinions
  const maxSafeBeta = 0.025 * tau;
  const betaInvoluteAt = (r) => {
    if (r <= baseRadius) return halfBaseAngle;
    const phi = Math.acos(clamp(baseRadius / r, 0, 1));
    return halfBaseAngle - (Math.tan(phi) - phi);
  };

  // Exact hobbed rack-tip trochoidal undercut for low-tooth pinions (z < 2/sin^2(alpha)) (GEOM-8)
  // Guarantees zero interference against any mating gear from z=6 up to a rack (z=Infinity)!
  const sinA = Math.sin(alpha);
  const zMinUndercut = 2.0 / (sinA * sinA);
  const needsUndercut = z < zMinUndercut;
  const rRackMin = pitchRadius - 1.02 * m; // rack tip addendum + tiny chord margin
  const xTip0 = pitchRadius * halfPitchAngle + 1.02 * m * Math.tan(alpha);
  const betaTrochAt = (r) => {
    if (!needsUndercut) return Infinity;
    if (r <= rRackMin) return xTip0 / pitchRadius;
    const q = Math.sqrt(Math.max(0, r * r - rRackMin * rRackMin));
    return (xTip0 + q) / pitchRadius - Math.atan2(q, rRackMin);
  };
  const betaAt = (r) => {
    const bInv = betaInvoluteAt(r);
    if (!needsUndercut) return bInv;
    return Math.max(0.015 * tau, Math.min(bInv, betaTrochAt(r)));
  };

  if (betaAt(outerRadius) < maxSafeBeta) {
    let lo = baseRadius, hi = outerRadius;
    for (let it = 0; it < 20; it++) {
      const mid = (lo + hi) * 0.5;
      if (betaAt(mid) >= maxSafeBeta) lo = mid; else hi = mid;
    }
    outerRadius = lo;
  }

  // Generate 2D CCW outer involute tooth profile (in 2D u,v -> mapped to 3D x=u, z=-v)
  const outer2D = [];
  const invStartR = Math.max(rootRadius, baseRadius);
  // Scale default flank steps with tooth count so large gears (e.g. 40/100) never suffer chordal overlap (GEOM-8)
  const steps = rawToothSteps !== undefined
    ? Math.max(2, Math.round(rawToothSteps))
    : Math.max(8, Math.min(20, Math.ceil(z / 5)));

  // Build undercut radial samples below invStartR when needed
  const underRadii = [];
  if (rootRadius < invStartR - 1e-9) {
    if (needsUndercut) {
      const uSteps = 6;
      const rStart = Math.max(rootRadius + 1e-6 * m, rRackMin);
      for (let k = 0; k <= uSteps; k++) {
        const r = rStart + (invStartR - rStart) * (k / uSteps);
        if (r > rootRadius + 1e-7 * m && r < invStartR - 1e-7 * m) underRadii.push(r);
      }
      underRadii.push(invStartR);
    } else {
      underRadii.push(invStartR);
    }
  }

  for (let tIdx = 0; tIdx < z; tIdx++) {
    const centerAng = tIdx * tau;
    const valleyPrev = centerAng - tau * 0.5;
    const baseFillet = needsUndercut
      ? Math.min(tau * 0.44, betaAt(Math.max(rootRadius, rRackMin)) + 0.01 * tau)
      : Math.min(tau * 0.44, halfBaseAngle + (rootRadius < baseRadius ? 0.045 * tau : 0.015 * tau));

    // Root valley leading into right-hand side of tooth (negative angle offset from tooth centerline)
    const rValleyStart = centerAng - baseFillet;
    if (rValleyStart > valleyPrev + 1e-5) {
      outer2D.push([rootRadius * Math.cos(valleyPrev), rootRadius * Math.sin(valleyPrev)]);
    }
    outer2D.push([rootRadius * Math.cos(rValleyStart), rootRadius * Math.sin(rValleyStart)]);

    // Root-to-base / undercut transition on - side
    for (let k = 0; k < underRadii.length; k++) {
      const r = underRadii[k];
      const a = centerAng - betaAt(r);
      outer2D.push([r * Math.cos(a), r * Math.sin(a)]);
    }

    // Rising involute flank (from invStartR to outerRadius on -beta side)
    for (let s = 1; s <= steps; s++) {
      const r = invStartR + (outerRadius - invStartR) * (s / steps);
      const a = centerAng - betaAt(r);
      outer2D.push([r * Math.cos(a), r * Math.sin(a)]);
    }

    // Falling involute flank (from outerRadius down to invStartR on +beta side)
    for (let s = steps; s >= 1; s--) {
      const r = invStartR + (outerRadius - invStartR) * (s / steps);
      const a = centerAng + betaAt(r);
      outer2D.push([r * Math.cos(a), r * Math.sin(a)]);
    }

    // Base-to-root / undercut transition on + side
    for (let k = underRadii.length - 1; k >= 0; k--) {
      const r = underRadii[k];
      const a = centerAng + betaAt(r);
      outer2D.push([r * Math.cos(a), r * Math.sin(a)]);
    }

    const rValleyEnd = centerAng + baseFillet;
    outer2D.push([rootRadius * Math.cos(rValleyEnd), rootRadius * Math.sin(rValleyEnd)]);
  }

  // Generate inner holes: central bore + optional lightening spoke cutouts
  const holes = [];
  const effectiveBore = boreRadius;
  if (effectiveBore > 1e-7) {
    const boreSegs = Math.max(16, Math.min(48, z));
    const boreHole = [];
    for (let i = 0; i < boreSegs; i++) {
      // CW winding for hole
      const a = -(i / boreSegs) * Math.PI * 2;
      boreHole.push([effectiveBore * Math.cos(a), effectiveBore * Math.sin(a)]);
    }
    holes.push(boreHole);
  }

  const effectiveRim = rimWidth ?? Math.max(m * 2.1, (rootRadius - effectiveBore) * 0.22);
  const innerRimR = rootRadius - effectiveRim;
  const effectiveHubR = hubRadius ?? Math.max(effectiveBore * 1.65, effectiveBore + m * 1.4, rootRadius * 0.24);
  const spokeCount = Math.max(0, Math.round(spokes));

  // Only add spoke windows when hub strictly clears bore AND rim strictly clears hub & root
  if (spokeCount >= 2 && effectiveHubR > effectiveBore + m * 0.35 && innerRimR > effectiveHubR + m * 1.35 && innerRimR < rootRadius - m * 0.35) {
    const sectorAng = (2 * Math.PI) / spokeCount;
    // Spoke bar physical half-width at hub & rim
    const spokeHalfW = Math.max(m * 0.85, (innerRimR - effectiveHubR) * 0.14);
    const arcSegs = Math.max(5, Math.round(28 / spokeCount));

    for (let sp = 0; sp < spokeCount; sp++) {
      const baseA = sp * sectorAng;
      const padInner = Math.asin(clamp(spokeHalfW / effectiveHubR, 0.05, 0.75));
      const padOuter = Math.asin(clamp(spokeHalfW / innerRimR, 0.05, 0.65));
      const aIn0 = baseA + padInner;
      const aIn1 = baseA + sectorAng - padInner;
      const aOut0 = baseA + padOuter;
      const aOut1 = baseA + sectorAng - padOuter;
      if (aIn1 <= aIn0 + 0.08 || aOut1 <= aOut0 + 0.08) continue;

      // Build CW lightening window hole (outer arc CW from aOut1 -> aOut0, inner arc CCW from aIn0 -> aIn1)
      const win = [];
      for (let k = 0; k <= arcSegs; k++) {
        const a = aOut1 - (aOut1 - aOut0) * (k / arcSegs);
        win.push([innerRimR * Math.cos(a), innerRimR * Math.sin(a)]);
      }
      for (let k = 0; k <= arcSegs; k++) {
        const a = aIn0 + (aIn1 - aIn0) * (k / arcSegs);
        win.push([effectiveHubR * Math.cos(a), effectiveHubR * Math.sin(a)]);
      }
      holes.push(win);
    }
  }

  // Clamp bevel cleanly against tooth tip half-width and thickness so teeth stay crisp & manifold
  const tipHalfWidth = Math.max(1e-7, outerRadius * betaAt(outerRadius));
  const safeBevel = Math.min(Math.max(0, bevel), thickness * 0.32, tipHalfWidth * 0.55, m * 0.28);

  const mesh = extrude2D(outer2D, thickness, {
    bevelSize: safeBevel,
    bevelSegs: safeBevel > 1e-7 ? 1 : 0,
    holes,
    centerZ: true,
    axis: 'y',
    computeDerivatives: false,
  });

  // Compute geometric derivatives, then enhance horological tooth-tip curvature & tooth-root cavity AO!
  const attrs = computeSurfaceDerivatives(mesh.positions, mesh.normals, mesh.indices, null);
  const halfT = thickness * 0.5;
  const bevelBand = Math.max(safeBevel * 1.4, thickness * 0.08);
  const rSpan = Math.max(outerRadius - rootRadius, 1e-6);

  for (let v = 0; v < mesh.vertexCount; v++) {
    const p = v * 3;
    const o = v * 4;
    const x = mesh.positions[p];
    const y = mesh.positions[p + 1];
    const zPos = mesh.positions[p + 2];
    const r = Math.hypot(x, zPos);
    const nearEdgeY = Math.abs(Math.abs(y) - halfT) <= bevelBand;

    // Bright curvature on tooth tips and beveled edges
    if (r >= pitchRadius) {
      const tipFrac = clamp((r - pitchRadius) / Math.max(outerRadius - pitchRadius, 1e-6), 0, 1);
      attrs[o] = Math.max(attrs[o], clamp(0.45 + 0.52 * tipFrac + (nearEdgeY ? 0.18 : 0), 0, 1));
    } else if (nearEdgeY && Math.abs(mesh.normals[p + 1]) < 0.96) {
      // Bevel chamfer facets on rim, spokes, and bore
      attrs[o] = Math.max(attrs[o], 0.78);
    }

    // Dark cavity AO in tooth roots & spoke interior walls
    if (r <= pitchRadius && r >= rootRadius - m * 0.15) {
      const rootFrac = clamp((pitchRadius - r) / Math.max(pitchRadius - rootRadius, 1e-6), 0, 1);
      const rootAO = clamp(0.88 - 0.62 * rootFrac, 0.18, 1.0);
      attrs[o + 1] = Math.min(attrs[o + 1], rootAO);
    }
    if (spokeCount >= 2 && r > effectiveHubR - m * 0.3 && r < innerRimR + m * 0.3 && Math.abs(mesh.normals[p + 1]) < 0.5) {
      // Spoke cutout inner walls carry subtle metallic crevice shading
      attrs[o + 1] = Math.min(attrs[o + 1], 0.58);
    }

    // Thickness channel: solid web/rim = 1.0, slender tooth tips slightly thinner = 0.75
    attrs[o + 3] = clamp(1.0 - 0.25 * clamp((r - rootRadius) / rSpan, 0, 1), 0.5, 1.0);
  }

  mesh.attributes = attrs;
  mesh.gearMeta = {
    teeth: z,
    module: m,
    pitchRadius,
    outerRadius,
    rootRadius,
    baseRadius,
    thickness,
    boreRadius: effectiveBore,
    spokes: spokeCount,
    pressureAngleDeg,
    toothPitchAngle: tau,
    axis: 'y',
  };
  return mesh;
}
