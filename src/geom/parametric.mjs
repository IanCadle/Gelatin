// @gelatin/engine/geom/parametric — Mathematical parametric geometry:
// lathe, extrude2D (ear-clipping with holes & bevels), loftSpline, tubeSpline (Bishop frames),
// and exact ISO/AGMA involuteGear with spokes, hub, bore, and horological bevels.

import { buildMeshData, computeNormals, computeSurfaceDerivatives } from './derivatives.mjs';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function pt2(p) {
  if (Array.isArray(p)) return [p[0], p[1]];
  if (p && typeof p === 'object') return [p.x ?? p.r ?? 0, p.y ?? 0];
  return [0, 0];
}

// ============================================================================
// 1. LATHE (Axis-symmetric revolution around Y with crease splitting & arc-length UVs)
// ============================================================================
export function lathe(profile2D, segs = 48, opts = {}) {
  const {
    capBottom = true,
    capTop = true,
    creaseAngleDeg = 42,
    phiStart = 0,
    phiLength = Math.PI * 2,
  } = opts;

  const s = Math.max(3, Math.round(segs));
  let pts = profile2D.map(pt2);
  if (pts.length < 2) {
    throw new Error('lathe requires at least 2 profile points');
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

  // Auto-orient open profiles bottom-to-top so outward normals point radially outward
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

/**
 * Extrude a 2D polygon (convex or concave, with optional holes and quarter-circle side bevels).
 * Default extrudes XY along Z (`[-depth/2, +depth/2]`); pass `axis: 'y'` for XZ extrusion along Y.
 */
export function extrude2D(points2D, depth = 1, opts = {}) {
  const {
    bevelSize = 0,
    bevelSegs = 2,
    holes = [],
    centerZ = true,
    axis = 'z',
    computeDerivatives = true,
  } = opts;

  const outer = cleanPolygon2D(points2D);
  if (outer.length < 3) {
    throw new Error('extrude2D requires at least 3 distinct points');
  }
  if (signedArea2D(outer) < 0) outer.reverse();

  const cleanHoles = [];
  for (const h of holes) {
    const ch = cleanPolygon2D(h);
    if (ch.length < 3) continue;
    if (signedArea2D(ch) > 0) ch.reverse();
    cleanHoles.push(ch);
  }

  const bSegs = bevelSize > 1e-8 ? Math.max(1, Math.round(bevelSegs)) : 0;
  const bSize = bSegs > 0 ? Math.min(bevelSize, depth * 0.42) : 0;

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

  // Compute 2D bounds for cap UVs
  let minU = Infinity, minV = Infinity, maxU = -Infinity, maxV = -Infinity;
  for (const p of outer) {
    if (p[0] < minU) minU = p[0]; if (p[0] > maxU) maxU = p[0];
    if (p[1] < minV) minV = p[1]; if (p[1] > maxV) maxV = p[1];
  }
  const spanU = Math.max(maxU - minU, 1e-6);
  const spanV = Math.max(maxV - minV, 1e-6);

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

export function loftSpline(rings3D, opts = {}) {
  const {
    closed = false,
    ringClosed = true,
    capStart = false,
    capEnd = false,
  } = opts;

  if (!rings3D || rings3D.length < 2) {
    throw new Error('loftSpline requires at least 2 cross-section rings');
  }

  // Strip duplicate closing vertex on each ring if present, and unify vertex count
  const cleanedRings = rings3D.map((r) => {
    const arr = r.map((p) => [p[0], p[1], p[2]]);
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
  const uCols = ringClosed ? ringN + 1 : ringN;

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

  const positions = [];
  const uvs = [];
  const indices = [];

  for (let rIdx = 0; rIdx <= ringSteps; rIdx++) {
    const ring = rings[rIdx % numRings];
    const vCoord = vArc[rIdx] / totalV;

    // Perimeter arc length for U coordinate
    const uArc = new Float64Array(uCols);
    for (let j = 1; j < uCols; j++) {
      const a = ring[(j - 1) % ringN];
      const b = ring[j % ringN];
      uArc[j] = uArc[j - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    }
    const totalU = Math.max(uArc[uCols - 1], 1e-6);

    for (let j = 0; j < uCols; j++) {
      const p = ring[j % ringN];
      positions.push(p[0], p[1], p[2]);
      uvs.push(uArc[j] / totalU, vCoord);
    }
  }

  for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
    const row0 = rIdx * uCols;
    const row1 = (rIdx + 1) * uCols;
    for (let j = 0; j < uCols - 1; j++) {
      const a0 = row0 + j, a1 = a0 + 1;
      const b0 = row1 + j, b1 = b0 + 1;
      indices.push(a0, a1, b1, a0, b1, b0);
    }
  }

  // Verify outward winding relative to ring centroids; flip if inward
  let outwardScore = 0;
  for (let rIdx = 0; rIdx < ringSteps; rIdx++) {
    const c = centroids[rIdx % numRings];
    const row0 = rIdx * uCols;
    const row1 = (rIdx + 1) * uCols;
    for (let j = 0; j < uCols - 1; j++) {
      const i0 = (row0 + j) * 3;
      const i1 = (row0 + j + 1) * 3;
      const i2 = (row1 + j + 1) * 3;
      const e1x = positions[i1] - positions[i0], e1y = positions[i1 + 1] - positions[i0 + 1], e1z = positions[i1 + 2] - positions[i0 + 2];
      const e2x = positions[i2] - positions[i0], e2y = positions[i2 + 1] - positions[i0 + 1], e2z = positions[i2 + 2] - positions[i0 + 2];
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      outwardScore += nx * (positions[i0] - c[0]) + ny * (positions[i0 + 1] - c[1]) + nz * (positions[i0 + 2] - c[2]);
    }
  }
  const flipped = outwardScore < 0;
  if (flipped) {
    for (let i = 0; i < indices.length; i += 3) {
      const t = indices[i + 1];
      indices[i + 1] = indices[i + 2];
      indices[i + 2] = t;
    }
  }

  // Optional start & end caps
  if (!closed && capStart && ringClosed) {
    const c = centroids[0];
    const cIdx = positions.length / 3;
    positions.push(c[0], c[1], c[2]);
    uvs.push(0.5, 0.5);
    const rimStart = positions.length / 3;
    for (let j = 0; j < ringN; j++) {
      const p = rings[0][j];
      positions.push(p[0], p[1], p[2]);
      uvs.push(j / ringN, 0);
    }
    for (let j = 0; j < ringN; j++) {
      const a = rimStart + j;
      const b = rimStart + ((j + 1) % ringN);
      if (flipped) indices.push(cIdx, a, b);
      else indices.push(cIdx, b, a);
    }
  }

  if (!closed && capEnd && ringClosed) {
    const last = numRings - 1;
    const c = centroids[last];
    const cIdx = positions.length / 3;
    positions.push(c[0], c[1], c[2]);
    uvs.push(0.5, 0.5);
    const rimStart = positions.length / 3;
    for (let j = 0; j < ringN; j++) {
      const p = rings[last][j];
      positions.push(p[0], p[1], p[2]);
      uvs.push(j / ringN, 1);
    }
    for (let j = 0; j < ringN; j++) {
      const a = rimStart + j;
      const b = rimStart + ((j + 1) % ringN);
      if (flipped) indices.push(cIdx, b, a);
      else indices.push(cIdx, a, b);
    }
  }

  const posF32 = new Float32Array(positions);
  const idxU32 = new Uint32Array(indices);
  const nrmF32 = computeNormals(posF32, idxU32);
  return buildMeshData({
    positions: posF32,
    normals: nrmF32,
    uvs,
    indices: idxU32,
    computeDerivatives: true,
  });
}

// ============================================================================
// 4. TUBE SPLINE (Parallel Transport / Bishop Frames — zero twist glitches!)
// ============================================================================
export function tubeSpline(pathPoints3D, radius = 0.05, opts = {}) {
  const {
    radialSegs = 12,
    closed = false,
    radiusFn = null,
    capEnds = true,
  } = opts;

  if (!pathPoints3D || pathPoints3D.length < 2) {
    throw new Error('tubeSpline requires at least 2 path points');
  }

  // Deduplicate adjacent identical path points
  const pts = [pathPoints3D[0]];
  for (let i = 1; i < pathPoints3D.length; i++) {
    const prev = pts[pts.length - 1];
    const p = pathPoints3D[i];
    if (Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]) > 1e-7) {
      pts.push(p);
    }
  }
  if (closed && pts.length > 2) {
    const a = pts[0], b = pts[pts.length - 1];
    if (Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-6) pts.pop();
  }

  const n = pts.length;
  const rSegs = Math.max(3, Math.round(radialSegs));
  const segCount = closed ? n : n - 1;

  // Arc lengths & unit tangents
  const arc = new Float64Array(segCount + 1);
  for (let i = 0; i < segCount; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    arc[i + 1] = arc[i] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const totalLen = Math.max(arc[segCount], 1e-6);

  const tangents = new Array(n);
  for (let i = 0; i < n; i++) {
    const prev = closed ? pts[(i - 1 + n) % n] : pts[Math.max(0, i - 1)];
    const next = closed ? pts[(i + 1) % n] : pts[Math.min(n - 1, i + 1)];
    let tx = next[0] - prev[0], ty = next[1] - prev[1], tz = next[2] - prev[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tangents[i] = [tx / tl, ty / tl, tz / tl];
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
    const t = arc[sIdx] / totalLen;
    const rad = typeof radiusFn === 'function' ? radiusFn(t, sIdx) : radius;

    for (let j = 0; j <= rSegs; j++) {
      const u = j / rSegs;
      const phi = u * Math.PI * 2;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      // Outward radial direction: cos(phi)*N + sin(phi)*B
      // Check cross product: dP/dphi = -sin*N + cos*B; dP/ds = T.
      // (dP/dphi) x T = (-sin*N + cos*B) x T = -sin*(N x T) + cos*(B x T) = -sin*(-B) + cos*(N) = cos*N + sin*B = OUTWARD!
      const rx = cp * N[0] + sp * B[0];
      const ry = cp * N[1] + sp * B[1];
      const rz = cp * N[2] + sp * B[2];
      positions.push(p[0] + rad * rx, p[1] + rad * ry, p[2] + rad * rz);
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
      // (a1 - a0) x (b1 - a0) = (+dphi) x (+T) = OUTWARD
      indices.push(a0, a1, b1, a0, b1, b0);
    }
  }

  // Optional end caps
  if (!closed && capEnds) {
    // Start cap (-T0)
    const rStart = typeof radiusFn === 'function' ? radiusFn(0, 0) : radius;
    if (rStart > 1e-7) {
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
        // (-T) normal: (N x B = +T), so reverse (cIdx, j+1, j) gives -T
        indices.push(cIdx, rim + j + 1, rim + j);
      }
    }

    // End cap (+T_last)
    const rEnd = typeof radiusFn === 'function' ? radiusFn(1, segCount) : radius;
    if (rEnd > 1e-7) {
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

// ============================================================================
// 5. TRUE MATHEMATICAL INVOLUTE GEAR (ISO / AGMA metric spur gear in XZ plane, Y axis)
// ============================================================================
/**
 * Generate a true mathematical involute spur gear in the XZ plane rotating around Y.
 * Tooth #0 centerline points along +X (theta = 0); polar angle maps (x = r*cos(theta), z = -r*sin(theta))
 * so positive rotY directly advances theta (right-handed CCW around +Y).
 */
export function involuteGear({
  teeth = 24,
  module = 0.0005,
  thickness = 0.0012,
  boreRadius = 0.001,
  spokes = 5,
  rimWidth = null,
  bevel = 0.00008,
  pressureAngleDeg = 20,
  hubRadius = null,
  toothSteps = 4,
  backlash = 0.025,
} = {}) {
  const z = Math.max(6, Math.round(teeth));
  const m = Math.max(1e-6, module);
  const alpha = (pressureAngleDeg * Math.PI) / 180;
  const invAlpha = Math.tan(alpha) - alpha;

  const pitchRadius = 0.5 * m * z;
  const addendum = 1.0 * m;
  const dedendum = 1.25 * m;
  const baseRadius = pitchRadius * Math.cos(alpha);
  let outerRadius = pitchRadius + addendum;
  const minRoot = Math.max(boreRadius * 1.18, m * 1.2);
  const rootRadius = Math.max(pitchRadius - dedendum, minRoot);

  const tau = (2 * Math.PI) / z; // angular pitch per tooth
  // Half tooth angular thickness at pitch circle (with slight mechanical backlash so gears never clip)
  const halfPitchAngle = tau * 0.25 * (1 - backlash);
  const halfBaseAngle = halfPitchAngle + invAlpha;

  // Guard against pointed/crossing involute tip on low-tooth-count pinions
  const maxSafeBeta = 0.025 * tau;
  const betaAt = (r) => {
    if (r <= baseRadius) return halfBaseAngle;
    const phi = Math.acos(clamp(baseRadius / r, 0, 1));
    return halfBaseAngle - (Math.tan(phi) - phi);
  };
  if (betaAt(outerRadius) < maxSafeBeta) {
    // Binary search max radius where beta >= maxSafeBeta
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
  const steps = Math.max(2, Math.round(toothSteps));

  for (let tIdx = 0; tIdx < z; tIdx++) {
    const centerAng = tIdx * tau;
    const valleyPrev = centerAng - tau * 0.5;
    const filletAng = Math.min(tau * 0.44, halfBaseAngle + (rootRadius < baseRadius ? 0.045 * tau : 0.015 * tau));

    // Root valley leading into right-hand side of tooth (negative angle offset from tooth centerline)
    const rValleyStart = centerAng - filletAng;
    if (rValleyStart > valleyPrev + 1e-5) {
      outer2D.push([rootRadius * Math.cos(valleyPrev), rootRadius * Math.sin(valleyPrev)]);
    }
    outer2D.push([rootRadius * Math.cos(rValleyStart), rootRadius * Math.sin(rValleyStart)]);

    // Root-to-base transition if rootRadius < baseRadius
    if (rootRadius < baseRadius - 1e-9) {
      const aBase = centerAng - halfBaseAngle;
      outer2D.push([baseRadius * Math.cos(aBase), baseRadius * Math.sin(aBase)]);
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

    // Base-to-root transition on + side
    if (rootRadius < baseRadius - 1e-9) {
      const aBase = centerAng + halfBaseAngle;
      outer2D.push([baseRadius * Math.cos(aBase), baseRadius * Math.sin(aBase)]);
    }

    const rValleyEnd = centerAng + filletAng;
    outer2D.push([rootRadius * Math.cos(rValleyEnd), rootRadius * Math.sin(rValleyEnd)]);
  }

  // Generate inner holes: central bore + optional lightening spoke cutouts
  const holes = [];
  const effectiveBore = Math.max(0, Math.min(boreRadius, rootRadius * 0.72));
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

  if (spokeCount >= 2 && innerRimR > effectiveHubR + m * 1.35) {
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
