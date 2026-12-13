// @gelatin/engine/geom/text3d — Zero-dependency geometric 3D typography generator.
// Clean, watertight, beveled 3D vector glyphs (A-Z, a-z small-caps, 0-9, common punctuation)
// with kerning, multi-line layout, alignment, outward CCW normals, UVs, and surface derivatives.

import { mat4 } from '../core/index.mjs';
import { buildMeshData, computeSurfaceDerivatives, mergeMeshes, transformMesh } from './derivatives.mjs';
import { extrude2D } from './parametric.mjs';

const SW = 0.142; // Standard stroke width relative to cap height (1.0)
const HW = SW * 0.5;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function signedArea2(poly) {
  let a = 0;
  for (let i = 0, n = poly.length; i < n; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % n];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a * 0.5;
}

function ensureCCW(poly) {
  return signedArea2(poly) < 0 ? poly.slice().reverse() : poly;
}

function ensureCW(poly) {
  return signedArea2(poly) > 0 ? poly.slice().reverse() : poly;
}

function cleanLoop(pts, eps = 1e-5) {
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

function arcPts(cx, cy, rx, ry, a0, a1, segs = 12, includeStart = true) {
  const out = [];
  const start = includeStart ? 0 : 1;
  for (let i = start; i <= segs; i++) {
    const a = a0 + (a1 - a0) * (i / segs);
    out.push([cx + Math.cos(a) * rx, cy + Math.sin(a) * ry]);
  }
  return out;
}

function circlePoly(cx, cy, r, segs = 12) {
  const pts = [];
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
  }
  return pts;
}

function rectPoly(x0, y0, x1, y1) {
  return [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ];
}

function stadiumPoly(cx, cy, rx, ry, flatY = 0, segs = 12) {
  const halfF = Math.max(0, flatY * 0.5);
  const pts = [];
  // Right-to-left top semicircle (0 -> PI), then left-to-right bottom semicircle (PI -> 2*PI)
  pts.push(...arcPts(cx, cy + halfF, rx, ry, 0, Math.PI, segs, true));
  pts.push(...arcPts(cx, cy - halfF, rx, ry, Math.PI, Math.PI * 2, segs, halfF > 1e-5));
  return cleanLoop(pts);
}

/**
 * Convert an open 2D polyline into a single closed CCW polygon ribbon of constant stroke width.
 * Safe for curved arcs with radius of curvature > width * 0.7 and crisp beveled corners.
 */
function strokePolyline(rawPts, width = SW) {
  const pts = [];
  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    if (pts.length === 0 || Math.hypot(p[0] - pts[pts.length - 1][0], p[1] - pts[pts.length - 1][1]) > 1e-5) {
      pts.push(p);
    }
  }
  const n = pts.length;
  if (n < 2) return rectPoly(0, 0, width, width);

  const hw = width * 0.5;
  const segL = new Array(n - 1);
  const segLen = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const dx = pts[i + 1][0] - pts[i][0];
    const dy = pts[i + 1][1] - pts[i][1];
    const l = Math.hypot(dx, dy) || 1;
    segLen[i] = l;
    segL[i] = [-dy / l, dx / l]; // Left normal
  }

  const leftPts = [];
  const rightPts = [];

  for (let i = 0; i < n; i++) {
    const p = pts[i];
    if (i === 0) {
      leftPts.push([p[0] + segL[0][0] * hw, p[1] + segL[0][1] * hw]);
      rightPts.push([p[0] - segL[0][0] * hw, p[1] - segL[0][1] * hw]);
    } else if (i === n - 1) {
      const ln = segL[n - 2];
      leftPts.push([p[0] + ln[0] * hw, p[1] + ln[1] * hw]);
      rightPts.push([p[0] - ln[0] * hw, p[1] - ln[1] * hw]);
    } else {
      const l0 = segL[i - 1];
      const l1 = segL[i];
      let bx = l0[0] + l1[0];
      let by = l0[1] + l1[1];
      const bl = Math.hypot(bx, by);
      const minAdj = Math.min(segLen[i - 1], segLen[i]);

      if (bl < 1e-5) {
        leftPts.push([p[0] + l0[0] * hw, p[1] + l0[1] * hw]);
        rightPts.push([p[0] - l0[0] * hw, p[1] - l0[1] * hw]);
        continue;
      }

      bx /= bl;
      by /= bl;
      const cosHalf = Math.max(0.28, bx * l1[0] + by * l1[1]);
      const miter = hw / cosHalf;
      const turn = l0[0] * l1[1] - l0[1] * l1[0]; // >0 left turn (right is outer), <0 right turn (left is outer)

      // Only clamp miter on sharp corners (cosHalf < 0.88); smooth curved arcs keep exact hw offset
      const isSharp = cosHalf < 0.88;
      const maxOuter = hw * 1.55;
      const maxInner = isSharp ? Math.min(hw * 1.45, Math.max(hw * 0.85, minAdj * 0.9)) : hw * 1.15;

      if (isSharp && turn < -0.15 && miter > maxOuter) {
        // Left side is sharp outer corner -> bevel left
        leftPts.push([p[0] + l0[0] * hw, p[1] + l0[1] * hw]);
        leftPts.push([p[0] + l1[0] * hw, p[1] + l1[1] * hw]);
        const dIn = Math.min(miter, maxInner);
        rightPts.push([p[0] - bx * dIn, p[1] - by * dIn]);
      } else if (isSharp && turn > 0.15 && miter > maxOuter) {
        // Right side is sharp outer corner -> bevel right
        rightPts.push([p[0] - l0[0] * hw, p[1] - l0[1] * hw]);
        rightPts.push([p[0] - l1[0] * hw, p[1] - l1[1] * hw]);
        const dIn = Math.min(miter, maxInner);
        leftPts.push([p[0] + bx * dIn, p[1] + by * dIn]);
      } else {
        const dL = (isSharp && turn > 0) ? Math.min(miter, maxInner) : Math.min(miter, maxOuter);
        const dR = (isSharp && turn < 0) ? Math.min(miter, maxInner) : Math.min(miter, maxOuter);
        leftPts.push([p[0] + bx * dL, p[1] + by * dL]);
        rightPts.push([p[0] - bx * dR, p[1] - by * dR]);
      }
    }
  }

  const loop = [...rightPts, ...leftPts.reverse()];
  return ensureCCW(cleanLoop(loop));
}

function mirrorXShape(shape, width) {
  const flipPoly = (poly) => poly.map(([x, y]) => [width - x, y]).reverse();
  return {
    outer: ensureCCW(flipPoly(shape.outer)),
    holes: (shape.holes || []).map((h) => ensureCW(flipPoly(h))),
  };
}

function rotate180Shape(shape, cx, cy) {
  const rotPoly = (poly) => poly.map(([x, y]) => [2 * cx - x, 2 * cy - y]);
  return {
    outer: ensureCCW(rotPoly(shape.outer)),
    holes: (shape.holes || []).map((h) => ensureCW(rotPoly(h))),
  };
}

// ============================================================================
// Geometric Sans-Serif Vector Glyph Library (Cap Height = 1.0, Baseline = 0.0)
// Each glyph returns { advance, shapes: [{ outer, holes? }] }
// Every shape is a strictly non-self-intersecting watertight 2D polygon (+ CW holes).
// ============================================================================
function buildGlyphDefs() {
  const s = SW;
  const g = Object.create(null);

  // --- A ---
  {
    const w = 0.68;
    const apexW = 0.145;
    const barBot = 0.24;
    const barTop = 0.375;
    const legSlope = (w * 0.5 - apexW * 0.5) / 1.0; // dx per unit y
    // Exact leg width along horizontal cross-section
    const hThick = s * Math.hypot(1, legSlope);
    const xLeftIn = (y) => (y * legSlope) + hThick;
    const xRightIn = (y) => w - (y * legSlope) - hThick;
    const holeApexY = Math.min(0.84, (w * 0.5 - hThick) / legSlope);
    const outer = [
      [0, 0],
      [hThick, 0],
      [xLeftIn(barBot), barBot],
      [xRightIn(barBot), barBot],
      [w - hThick, 0],
      [w, 0],
      [w * 0.5 + apexW * 0.5, 1.0],
      [w * 0.5 - apexW * 0.5, 1.0],
    ];
    const hole = [
      [xLeftIn(barTop), barTop],
      [w * 0.5, holeApexY],
      [xRightIn(barTop), barTop],
    ];
    g.A = { advance: w + 0.06, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- B ---
  {
    const w = 0.62;
    const yMid = 0.525;
    const topR = 0.2375; // 1.0 - yMid = 0.475 -> r = 0.2375
    const botR = 0.2625; // yMid = 0.525 -> r = 0.2625
    const topCx = w - topR - 0.035;
    const botCx = w - botR;
    const waistX = Math.min(topCx, botCx) + 0.14;
    const outer = cleanLoop([
      [0, 0],
      [botCx, 0],
      ...arcPts(botCx, botR, botR, botR, -Math.PI * 0.5, Math.PI * 0.42, 10, false),
      [waistX, yMid],
      ...arcPts(topCx, yMid + topR, topR, topR, -Math.PI * 0.42, Math.PI * 0.5, 10, true),
      [0, 1.0],
    ]);
    const hBotR = Math.max(0.055, botR - s * 0.92);
    const hTopR = Math.max(0.050, topR - s * 0.92);
    const holeBot = cleanLoop([
      [s, s * 0.90],
      [botCx - 0.01, s * 0.90],
      ...arcPts(botCx - 0.01, botR, hBotR, hBotR, -Math.PI * 0.5, Math.PI * 0.5, 8, false),
      [s, yMid - s * 0.42],
    ]);
    const holeTop = cleanLoop([
      [s, yMid + s * 0.42],
      [topCx - 0.01, yMid + s * 0.42],
      ...arcPts(topCx - 0.01, yMid + topR, hTopR, hTopR, -Math.PI * 0.5, Math.PI * 0.5, 8, false),
      [s, 1.0 - s * 0.90],
    ]);
    g.B = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(holeTop), ensureCW(holeBot)] }] };
  }

  // --- C ---
  {
    const w = 0.62;
    const rx = (w - s) * 0.5;
    const ry = 0.5 - HW;
    const cx = w * 0.5 + 0.02;
    const pts = arcPts(cx, 0.5, rx, ry, 0.42, Math.PI * 2 - 0.42, 22, true);
    g.C = { advance: w + 0.06, shapes: [{ outer: strokePolyline(pts, s) }] };
  }

  // --- D ---
  {
    const w = 0.64;
    const r = 0.5;
    const cx = w - r;
    const outer = cleanLoop([
      [0, 0],
      [cx, 0],
      ...arcPts(cx, 0.5, r, r, -Math.PI * 0.5, Math.PI * 0.5, 16, false),
      [0, 1.0],
    ]);
    const ir = r - s;
    const hole = cleanLoop([
      [s, s],
      [cx, s],
      ...arcPts(cx, 0.5, ir, ir, -Math.PI * 0.5, Math.PI * 0.5, 12, false),
      [s, 1.0 - s],
    ]);
    g.D = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- E ---
  {
    const w = 0.56;
    const midY = 0.51;
    const midW = w * 0.86;
    const outer = [
      [0, 0], [w, 0], [w, s], [s, s],
      [s, midY - HW], [midW, midY - HW], [midW, midY + HW], [s, midY + HW],
      [s, 1 - s], [w, 1 - s], [w, 1], [0, 1],
    ];
    g.E = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- F ---
  {
    const w = 0.54;
    const midY = 0.52;
    const midW = w * 0.84;
    const outer = [
      [0, 0], [s, 0],
      [s, midY - HW], [midW, midY - HW], [midW, midY + HW], [s, midY + HW],
      [s, 1 - s], [w, 1 - s], [w, 1], [0, 1],
    ];
    g.F = { advance: w + 0.07, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- G ---
  {
    const w = 0.66;
    const cx = 0.34;
    const rx = 0.34;
    const ry = 0.5;
    const irx = rx - s;
    const iry = ry - s;
    const spurY = 0.50;
    const spurX = 0.36;
    // Trace outer contour CCW from top-right opening -> around top/left/bottom -> up right side to spurY -> inward spur -> inner curve back up!
    const aStart = 0.44;
    const aEnd = Math.PI * 2 - 0.16;
    const outerPts = [
      ...arcPts(cx, 0.5, rx, ry, aStart, aEnd, 20, true),
      [cx + rx, spurY],
      [spurX, spurY],
      [spurX, spurY - s * 0.92],
      [cx + irx, spurY - s * 0.92],
      ...arcPts(cx, 0.5, irx, iry, Math.PI * 2 - 0.28, aStart, 18, true),
    ];
    g.G = { advance: w + 0.07, shapes: [{ outer: ensureCCW(cleanLoop(outerPts)) }] };
  }

  // --- H ---
  {
    const w = 0.62;
    const midY = 0.51;
    const outer = [
      [0, 0], [s, 0], [s, midY - HW], [w - s, midY - HW], [w - s, 0], [w, 0],
      [w, 1], [w - s, 1], [w - s, midY + HW], [s, midY + HW], [s, 1], [0, 1],
    ];
    g.H = { advance: w + 0.09, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- I ---
  {
    const w = s * 1.05;
    g.I = { advance: w + 0.11, shapes: [{ outer: ensureCCW(rectPoly(0, 0, w, 1.0)) }] };
  }

  // --- J ---
  {
    const w = 0.48;
    const r = (w - s) * 0.5;
    const cx = w - HW - r;
    const cy = r + HW;
    const pts = [
      [w - HW, 1.0],
      [w - HW, cy],
      ...arcPts(cx, cy, r, r, 0, -Math.PI * 0.92, 12, false),
    ];
    g.J = { advance: w + 0.08, shapes: [{ outer: strokePolyline(pts, s) }] };
  }

  // --- K ---
  {
    const w = 0.62;
    const jTop = 0.56;
    const jBot = 0.44;
    // Clean single-contour geometric K (no overlapping strokes)
    const outer = [
      [0, 0], [s, 0], [s, jBot - 0.05], [s + 0.10, jBot + 0.06],
      [w - s * 1.12, 0], [w, 0],
      [s + 0.20, 0.54],
      [w - 0.02, 1.0], [w - s * 1.22, 1.0],
      [s, jTop], [s, 1.0], [0, 1.0],
    ];
    g.K = { advance: w + 0.06, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- L ---
  {
    const w = 0.52;
    const outer = [[0, 0], [w, 0], [w, s], [s, s], [s, 1], [0, 1]];
    g.L = { advance: w + 0.06, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- M ---
  {
    const w = 0.78;
    const mid = w * 0.5;
    const vThick = s * 0.94;
    const outer = [
      [0, 0], [vThick, 0], [vThick, 0.68],
      [mid - 0.055, 0.22], [mid + 0.055, 0.22],
      [w - vThick, 0.68], [w - vThick, 0], [w, 0],
      [w, 1.0], [w - vThick * 1.15, 1.0],
      [mid, 0.45],
      [vThick * 1.15, 1.0], [0, 1.0],
    ];
    g.M = { advance: w + 0.09, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- N ---
  {
    const w = 0.64;
    const outer = [
      [0, 0], [s, 0], [s, 0.74], [w - s * 1.08, 0], [w, 0],
      [w, 1.0], [w - s, 1.0], [w - s, 0.26], [s * 1.08, 1.0], [0, 1.0],
    ];
    g.N = { advance: w + 0.09, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- O ---
  {
    const w = 0.68;
    const rx = w * 0.5;
    const ry = 0.34;
    const flatY = 1.0 - 2 * ry;
    const outer = stadiumPoly(w * 0.5, 0.5, rx, ry, flatY, 12);
    const hole = stadiumPoly(w * 0.5, 0.5, rx - s, ry - s, flatY, 10);
    g.O = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- P ---
  {
    const w = 0.60;
    const bowlBot = 0.42;
    const r = (1.0 - bowlBot) * 0.5;
    const cx = w - r;
    const cy = bowlBot + r;
    const outer = cleanLoop([
      [0, 0], [s, 0], [s, bowlBot], [cx, bowlBot],
      ...arcPts(cx, cy, r, r, -Math.PI * 0.5, Math.PI * 0.5, 12, false),
      [0, 1.0],
    ]);
    const ir = Math.max(0.055, r - s * 0.94);
    const hole = cleanLoop([
      [s, bowlBot + s * 0.94],
      [cx, bowlBot + s * 0.94],
      ...arcPts(cx, cy, ir, ir, -Math.PI * 0.5, Math.PI * 0.5, 10, false),
      [s, 1.0 - s * 0.94],
    ]);
    g.P = { advance: w + 0.07, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- Q ---
  {
    const w = 0.68;
    const rx = w * 0.5;
    const ry = 0.34;
    const flatY = 1.0 - 2 * ry;
    const cyBot = 0.5 - flatY * 0.5;
    const cyTop = 0.5 + flatY * 0.5;
    // Integrate a crisp bottom-right architectural Q tail into the outer contour (zero overlap!)
    const outer = cleanLoop([
      ...arcPts(w * 0.5, cyTop, rx, ry, 0, Math.PI, 12, true),
      ...arcPts(w * 0.5, cyBot, rx, ry, Math.PI, Math.PI * 1.68, 8, true),
      [w * 0.88, -0.09],
      [w * 1.01, 0.02],
      ...arcPts(w * 0.5, cyBot, rx, ry, Math.PI * 1.84, Math.PI * 2.0, 4, true),
    ]);
    const hole = stadiumPoly(w * 0.5, 0.5, rx - s, ry - s, flatY, 10);
    g.Q = { advance: w + 0.09, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- R ---
  {
    const w = 0.62;
    const bowlBot = 0.44;
    const r = (1.0 - bowlBot) * 0.5;
    const cx = w - r - 0.02;
    const cy = bowlBot + r;
    const outer = cleanLoop([
      [0, 0], [s, 0], [s, bowlBot],
      [cx - 0.04, bowlBot],
      [w - s * 1.14, 0], [w + 0.02, 0],
      [cx + r * 0.54, bowlBot + 0.03],
      ...arcPts(cx, cy, r, r, -Math.PI * 0.32, Math.PI * 0.5, 12, true),
      [0, 1.0],
    ]);
    const ir = Math.max(0.055, r - s * 0.92);
    const hole = cleanLoop([
      [s, bowlBot + s * 0.92],
      [cx, bowlBot + s * 0.92],
      ...arcPts(cx, cy, ir, ir, -Math.PI * 0.5, Math.PI * 0.5, 10, false),
      [s, 1.0 - s * 0.92],
    ]);
    g.R = { advance: w + 0.07, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- S ---
  {
    const w = 0.58;
    const cx = w * 0.5;
    const rx = (w - s) * 0.50;
    const ryT = 0.205;
    const ryB = 0.225;
    const cyT = 1.0 - HW - ryT; // 0.724
    const cyB = HW + ryB;       // 0.296
    // Smooth tangent-matched S spine: top arc (0.20*PI -> 1.50*PI) -> bottom arc (0.50*PI -> -0.82*PI)
    const pts = [
      ...arcPts(cx, cyT, rx * 0.95, ryT, 0.18 * Math.PI, 1.48 * Math.PI, 12, true),
      ...arcPts(cx, cyB, rx, ryB, 0.48 * Math.PI, -0.82 * Math.PI, 12, true),
    ];
    g.S = { advance: w + 0.07, shapes: [{ outer: strokePolyline(pts, s) }] };
  }

  // --- T ---
  {
    const w = 0.62;
    const mid = w * 0.5;
    const outer = [
      [mid - HW, 0], [mid + HW, 0], [mid + HW, 1 - s], [w, 1 - s],
      [w, 1], [0, 1], [0, 1 - s], [mid - HW, 1 - s],
    ];
    g.T = { advance: w + 0.06, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- U ---
  {
    const w = 0.62;
    const r = (w - s) * 0.5;
    const cy = r + HW;
    const pts = [
      [HW, 1.0],
      [HW, cy],
      ...arcPts(w * 0.5, cy, r, r, Math.PI, Math.PI * 2, 14, false),
      [w - HW, 1.0],
    ];
    g.U = { advance: w + 0.09, shapes: [{ outer: strokePolyline(pts, s) }] };
  }

  // --- V ---
  {
    const w = 0.66;
    const mid = w * 0.5;
    const apexW = 0.145;
    const hThick = s * Math.hypot(1, (mid - apexW * 0.5));
    const outer = [
      [mid - apexW * 0.5, 0],
      [mid + apexW * 0.5, 0],
      [w, 1.0],
      [w - hThick, 1.0],
      [mid, 0.21],
      [hThick, 1.0],
      [0, 1.0],
    ];
    g.V = { advance: w + 0.05, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- W ---
  {
    const w = 0.90;
    const mid = w * 0.5;
    const q1 = w * 0.245;
    const q3 = w * 0.755;
    const st = s * 1.12;
    const outer = [
      [q1 - 0.07, 0], [q1 + 0.07, 0],
      [mid, 0.54],
      [q3 - 0.07, 0], [q3 + 0.07, 0],
      [w, 1.0], [w - st, 1.0],
      [q3, 0.24],
      [mid + 0.068, 0.80], [mid - 0.068, 0.80],
      [q1, 0.24],
      [st, 1.0], [0, 1.0],
    ];
    g.W = { advance: w + 0.06, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- X ---
  {
    const w = 0.64;
    const mid = w * 0.5;
    const hThick = s * 1.18;
    const outer = [
      [0, 0], [hThick, 0], [mid, 0.37], [w - hThick, 0], [w, 0],
      [mid + hThick * 0.52, 0.5],
      [w, 1.0], [w - hThick, 1.0], [mid, 0.63], [hThick, 1.0], [0, 1.0],
      [mid - hThick * 0.52, 0.5],
    ];
    g.X = { advance: w + 0.06, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- Y ---
  {
    const w = 0.64;
    const mid = w * 0.5;
    const forkY = 0.44;
    const hThick = s * 1.14;
    const outer = [
      [mid - HW, 0], [mid + HW, 0], [mid + HW, forkY],
      [w, 1.0], [w - hThick, 1.0],
      [mid, forkY + 0.14],
      [hThick, 1.0], [0, 1.0],
      [mid - HW, forkY],
    ];
    g.Y = { advance: w + 0.05, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- Z ---
  {
    const w = 0.60;
    const outer = [
      [0, 0], [w, 0], [w, s], [s * 1.32, s],
      [w, 1.0 - s], [w, 1.0], [0, 1.0], [0, 1.0 - s],
      [w - s * 1.32, 1.0 - s], [0, s],
    ];
    g.Z = { advance: w + 0.07, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- 0 ---
  {
    const w = 0.58;
    const rx = w * 0.5;
    const ry = 0.29;
    const flatY = 1.0 - 2 * ry;
    const outer = stadiumPoly(w * 0.5, 0.5, rx, ry, flatY, 12);
    const hole = stadiumPoly(w * 0.5, 0.5, rx - s, ry - s * 0.92, flatY, 10);
    g['0'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- 1 ---
  {
    const w = 0.44;
    const sx = 0.19;
    const outer = [
      [0.04, 0], [w, 0], [w, s * 0.90], [sx + s, s * 0.90],
      [sx + s, 1.0], [sx + 0.02, 1.0],
      [0.02, 0.77], [0.09, 0.66], [sx, 0.78],
      [sx, s * 0.90], [0.04, s * 0.90],
    ];
    g['1'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- 2 ---
  {
    const w = 0.58;
    const rx = w * 0.5;
    const ry = 0.28;
    const cy = 1.0 - ry;
    const irx = rx - s;
    const iry = ry - s;
    const outer = cleanLoop([
      [0, 0], [w, 0], [w, s], [0.21, s],
      ...arcPts(w * 0.5, cy, rx, ry, -0.35, Math.PI * 0.96, 14, true),
      [s * 0.98, cy + 0.01],
      ...arcPts(w * 0.5, cy, irx, iry, Math.PI * 0.94, -0.25, 12, true),
      [0, s * 0.95],
    ]);
    g['2'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- 3 ---
  {
    const w = 0.58;
    const yMid = 0.52;
    const topR = 0.24;
    const botR = 0.26;
    const cxT = w - topR - 0.025;
    const cxB = w - botR;
    const irT = Math.max(0.05, topR - s * 0.92);
    const irB = Math.max(0.05, botR - s * 0.92);
    const outer = cleanLoop([
      // Outer bottom-left -> bottom arc -> waist -> top arc -> top-left
      ...arcPts(cxB, botR, botR, botR, Math.PI * 1.14, Math.PI * 2.40, 14, true),
      [cxB + botR * 0.44, yMid],
      ...arcPts(cxT, yMid + topR, topR, topR, -Math.PI * 0.40, Math.PI * 0.88, 14, true),
      // Inner top arch -> center bar -> inner bottom arch
      ...arcPts(cxT, yMid + topR, irT, irT, Math.PI * 0.86, -Math.PI * 0.48, 10, true),
      [0.21, yMid + s * 0.44],
      [0.21, yMid - s * 0.44],
      ...arcPts(cxB, botR, irB, irB, Math.PI * 0.48, -Math.PI * 0.88, 10, true),
    ]);
    g['3'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- 4 ---
  {
    const w = 0.62;
    const stemX = 0.37;
    const barY = 0.26;
    const barTop = barY + s * 0.94;
    const outer = [
      [stemX, 0], [stemX + s, 0], [stemX + s, barY], [w, barY], [w, barTop],
      [stemX + s, barTop], [stemX + s, 1.0], [stemX - 0.03, 1.0],
      [0, barTop], [0, barY], [stemX, barY],
    ];
    const hole = [
      [0.145, barTop],
      [stemX, 0.78],
      [stemX, barTop],
    ];
    g['4'] = { advance: w + 0.07, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- 5 ---
  {
    const w = 0.58;
    const botR = 0.31;
    const cx = w - botR;
    const ir = botR - s * 0.94;
    const outer = cleanLoop([
      ...arcPts(cx, botR, botR, botR, Math.PI * 1.12, Math.PI * 2.52, 14, true),
      [0.20, botR * 2],
      [0.21, 1.0 - s],
      [w - 0.04, 1.0 - s],
      [w - 0.04, 1.0],
      [0.07, 1.0],
      [0.05, 0.50],
      [0.19, 0.48],
      ...arcPts(cx, botR, ir, ir, Math.PI * 0.52, -Math.PI * 0.86, 12, true),
    ]);
    g['5'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- 6 ---
  {
    const w = 0.58;
    const rx = w * 0.5;
    const ry = 0.30;
    const cy = ry;
    const irx = rx - s;
    const iry = ry - s * 0.92;
    const outer = cleanLoop([
      ...arcPts(rx, cy, rx, ry, Math.PI, Math.PI * 2.55, 16, true),
      [0.17, 0.56],
      [0.44, 1.0],
      [0.28, 1.0],
      [0.04, 0.62],
      [0.0, cy + 0.06],
    ]);
    const hole = stadiumPoly(rx, cy, irx, iry, 0, 12);
    g['6'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }] };
  }

  // --- 7 ---
  {
    const w = 0.58;
    const outer = [
      [0.10, 0], [0.10 + s * 1.12, 0], [w, 1.0 - s * 0.9],
      [w, 1.0], [0, 1.0], [0, 1.0 - s], [w - s * 1.24, 1.0 - s],
    ];
    g['7'] = { advance: w + 0.06, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- 8 ---
  {
    const w = 0.58;
    const cx = w * 0.5;
    const yMid = 0.525;
    const botR = 0.2625;
    const topR = 0.2375;
    const rxB = w * 0.5;
    const rxT = w * 0.465;
    const waistX = w * 0.34;
    const outer = cleanLoop([
      ...arcPts(cx, botR, rxB, botR, -Math.PI * 0.5, Math.PI * 0.36, 10, true),
      [cx + waistX, yMid],
      ...arcPts(cx, yMid + topR, rxT, topR, -Math.PI * 0.36, Math.PI * 1.36, 16, true),
      [cx - waistX, yMid],
      ...arcPts(cx, botR, rxB, botR, Math.PI * 0.64, Math.PI * 1.5, 10, true),
    ]);
    const holeBot = stadiumPoly(cx, botR, rxB - s * 0.96, botR - s * 0.88, 0, 10);
    const holeTop = stadiumPoly(cx, yMid + topR, rxT - s * 0.96, topR - s * 0.88, 0, 10);
    g['8'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(holeTop), ensureCW(holeBot)] }] };
  }

  // --- 9 (exact 180-deg rotation of 6!) ---
  {
    const w = 0.58;
    g['9'] = {
      advance: w + 0.08,
      shapes: g['6'].shapes.map((sh) => rotate180Shape(sh, w * 0.5, 0.5)),
    };
  }

  // --- Punctuation: . , ! ? - _ : / + & ( ) ---
  const dotR = 0.082;

  g['.'] = {
    advance: dotR * 2 + 0.10,
    shapes: [{ outer: ensureCCW(circlePoly(dotR, dotR, dotR, 10)) }],
  };

  g[','] = {
    advance: dotR * 2 + 0.10,
    shapes: [{
      outer: ensureCCW([
        [0.01, -0.13], [0.09, -0.11], [dotR * 2, 0.04],
        [dotR * 2, 0.165], [0.01, 0.165], [0.01, 0.02], [0.07, 0.01],
      ]),
    }],
  };

  g['!'] = {
    advance: 0.24,
    shapes: [
      { outer: ensureCCW(circlePoly(0.09, dotR, dotR, 10)) },
      { outer: ensureCCW([[0.032, 0.25], [0.148, 0.25], [0.168, 1.0], [0.012, 1.0]]) },
    ],
  };

  {
    const w = 0.54;
    const rx = (w - s) * 0.50;
    const ry = 0.215;
    const cy = 1.0 - HW - ry;
    const hookPts = [
      ...arcPts(w * 0.5, cy, rx, ry, Math.PI * 0.94, -Math.PI * 0.36, 14, true),
      [w * 0.5 + 0.04, 0.49],
      [w * 0.5, 0.41],
      [w * 0.5, 0.26],
    ];
    g['?'] = {
      advance: w + 0.07,
      shapes: [
        { outer: strokePolyline(hookPts, s * 0.94) },
        { outer: ensureCCW(circlePoly(w * 0.5, dotR, dotR, 10)) },
      ],
    };
  }

  g['-'] = {
    advance: 0.42,
    shapes: [{ outer: ensureCCW(rectPoly(0.0, 0.43, 0.34, 0.43 + s * 0.92)) }],
  };

  g['_'] = {
    advance: 0.56,
    shapes: [{ outer: ensureCCW(rectPoly(0.0, -0.07, 0.50, -0.07 + s * 0.85)) }],
  };

  g[':'] = {
    advance: dotR * 2 + 0.12,
    shapes: [
      { outer: ensureCCW(circlePoly(dotR, 0.20, dotR, 10)) },
      { outer: ensureCCW(circlePoly(dotR, 0.68, dotR, 10)) },
    ],
  };

  g['/'] = {
    advance: 0.46,
    shapes: [{ outer: ensureCCW([[0.0, -0.04], [s * 0.96, -0.04], [0.40, 1.04], [0.40 - s * 0.96, 1.04]]) }],
  };

  {
    const w = 0.58;
    const midX = w * 0.5;
    const midY = 0.48;
    const arm = 0.29;
    const h = s * 0.46;
    const outer = [
      [midX - h, midY - arm], [midX + h, midY - arm],
      [midX + h, midY - h], [midX + arm, midY - h],
      [midX + arm, midY + h], [midX + h, midY + h],
      [midX + h, midY + arm], [midX - h, midY + arm],
      [midX - h, midY + h], [midX - arm, midY + h],
      [midX - arm, midY - h], [midX - h, midY - h],
    ];
    g['+'] = { advance: w + 0.08, shapes: [{ outer: ensureCCW(outer) }] };
  }

  // --- & (clean watertight architectural ampersand: outer + 2 counter holes) ---
  {
    const w = 0.72;
    const outer = cleanLoop([
      [0.24, 0.0],
      ...arcPts(0.27, 0.26, 0.27, 0.26, -Math.PI * 0.5, -Math.PI * 0.14, 5, false),
      [0.54, 0.0], [0.71, 0.0],
      [0.55, 0.22],
      [0.67, 0.45], [0.54, 0.45], [0.47, 0.32],
      [0.36, 0.47],
      ...arcPts(0.32, 0.77, 0.20, 0.23, -Math.PI * 0.30, Math.PI * 1.18, 12, true),
      [0.16, 0.53],
      ...arcPts(0.27, 0.26, 0.27, 0.26, Math.PI * 0.68, Math.PI * 1.50, 10, true),
    ]);
    const holeTop = stadiumPoly(0.32, 0.78, 0.075, 0.105, 0.02, 8);
    const holeBot = cleanLoop([
      [0.26, 0.13],
      [0.39, 0.17],
      [0.25, 0.40],
      [0.14, 0.30],
      [0.16, 0.17],
    ]);
    g['&'] = {
      advance: w + 0.07,
      shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(holeTop), ensureCW(holeBot)] }],
    };
  }

  // --- ( and ) ---
  {
    const w = 0.32;
    const pts = arcPts(0.56, 0.5, 0.46, 0.62, Math.PI * 0.67, Math.PI * 1.33, 14, true);
    const leftParen = { outer: strokePolyline(pts, s * 0.88) };
    g['('] = { advance: w + 0.04, shapes: [leftParen] };
    g[')'] = { advance: w + 0.04, shapes: [mirrorXShape(leftParen, w)] };
  }

  // --- ' (apostrophe) & " (double quote) & ` (backtick) ---
  {
    const qs = s * 0.86;
    g["'"] = {
      advance: 0.24,
      shapes: [{ outer: ensureCCW(rectPoly(0.06, 0.72, 0.06 + qs, 1.00)) }],
    };
    g['"'] = {
      advance: 0.44,
      shapes: [
        { outer: ensureCCW(rectPoly(0.04, 0.72, 0.04 + qs, 1.00)) },
        { outer: ensureCCW(rectPoly(0.24, 0.72, 0.24 + qs, 1.00)) },
      ],
    };
    g['`'] = {
      advance: 0.32,
      shapes: [{ outer: ensureCCW([[0.04, 1.00], [0.16, 1.00], [0.27, 0.76], [0.16, 0.76]]) }],
    };
  }

  // --- # (hash: single watertight 28-vertex outer + 1 center hole) ---
  {
    const outer = [
      [0.16, 0.04], [0.28, 0.04], [0.28, 0.26],
      [0.46, 0.26], [0.46, 0.04], [0.58, 0.04], [0.58, 0.26],
      [0.72, 0.26], [0.72, 0.38], [0.58, 0.38],
      [0.58, 0.62], [0.72, 0.62], [0.72, 0.74], [0.58, 0.74],
      [0.58, 0.96], [0.46, 0.96], [0.46, 0.74],
      [0.28, 0.74], [0.28, 0.96], [0.16, 0.96], [0.16, 0.74],
      [0.02, 0.74], [0.02, 0.62], [0.16, 0.62],
      [0.16, 0.38], [0.02, 0.38], [0.02, 0.26], [0.16, 0.26],
    ];
    const hole = rectPoly(0.28, 0.38, 0.46, 0.62);
    g['#'] = {
      advance: 0.78,
      shapes: [{ outer: ensureCCW(outer), holes: [ensureCW(hole)] }],
    };
  }

  // --- $ (dollar: S body + clean non-overlapping top & bottom vertical stems) ---
  {
    const sDef = g['S'];
    const cx = (sDef.advance - 0.06) * 0.5;
    const hw = s * 0.44;
    g['$'] = {
      advance: sDef.advance,
      shapes: [
        ...sDef.shapes,
        { outer: ensureCCW(rectPoly(cx - hw, 1.015, cx + hw, 1.12)) },
        { outer: ensureCCW(rectPoly(cx - hw, -0.12, cx + hw, -0.015)) },
      ],
    };
  }

  // --- % (percent: slash + two hollow rings, all cleanly disjoint) ---
  {
    const slash = ensureCCW([[0.09, 0.0], [0.21, 0.0], [0.63, 1.0], [0.51, 1.0]]);
    const topRing = {
      outer: ensureCCW(circlePoly(0.16, 0.80, 0.145, 14)),
      holes: [ensureCW(circlePoly(0.16, 0.80, 0.055, 10))],
    };
    const botRing = {
      outer: ensureCCW(circlePoly(0.56, 0.20, 0.145, 14)),
      holes: [ensureCW(circlePoly(0.56, 0.20, 0.055, 10))],
    };
    g['%'] = { advance: 0.76, shapes: [{ outer: slash }, topRing, botRing] };
  }

  // --- * (asterisk: 6-pointed star) ---
  {
    const star = [];
    const cx = 0.26, cy = 0.72, rOut = 0.23, rIn = 0.095;
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2 - Math.PI * 0.5;
      const r = i % 2 === 0 ? rOut : rIn;
      star.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
    }
    g['*'] = { advance: 0.56, shapes: [{ outer: ensureCCW(star) }] };
  }

  // --- ; (semicolon: top dot + bottom comma) ---
  {
    const r = s * 0.56;
    const dot = ensureCCW(circlePoly(0.12, 0.60, r, 12));
    const tail = ensureCCW([
      [0.05, 0.22], [0.20, 0.22], [0.19, 0.05], [0.06, -0.12], [-0.01, -0.06], [0.07, 0.06],
    ]);
    g[';'] = { advance: 0.28, shapes: [{ outer: dot }, { outer: tail }] };
  }

  // --- < and > ---
  {
    const w = 0.54;
    const ltShape = { outer: strokePolyline([[0.50, 0.16], [0.06, 0.48], [0.50, 0.80]], s * 0.90) };
    g['<'] = { advance: w + 0.06, shapes: [ltShape] };
    g['>'] = { advance: w + 0.06, shapes: [mirrorXShape(ltShape, w)] };
  }

  // --- = (equals) ---
  {
    const bh = s * 0.86;
    g['='] = {
      advance: 0.62,
      shapes: [
        { outer: ensureCCW(rectPoly(0.04, 0.29, 0.54, 0.29 + bh)) },
        { outer: ensureCCW(rectPoly(0.04, 0.59, 0.54, 0.59 + bh)) },
      ],
    };
  }

  // --- @ (at sign: open outer C-arc stroke + inner ring) ---
  {
    const outerArc = arcPts(0.42, 0.50, 0.35, 0.42, -0.28 * Math.PI, 1.48 * Math.PI, 22, true);
    const outerLoop = { outer: strokePolyline(outerArc, s * 0.74) };
    const innerRing = {
      outer: ensureCCW(circlePoly(0.42, 0.50, 0.18, 14)),
      holes: [ensureCW(circlePoly(0.42, 0.50, 0.078, 10))],
    };
    g['@'] = { advance: 0.86, shapes: [outerLoop, innerRing] };
  }

  // --- [ and ] ---
  {
    const w = 0.34;
    const t = s * 0.82;
    const lb = {
      outer: ensureCCW([
        [0.04, -0.06], [0.34, -0.06], [0.34, -0.06 + t], [0.04 + t, -0.06 + t],
        [0.04 + t, 1.06 - t], [0.34, 1.06 - t], [0.34, 1.06], [0.04, 1.06],
      ]),
    };
    g['['] = { advance: w + 0.06, shapes: [lb] };
    g[']'] = { advance: w + 0.06, shapes: [mirrorXShape(lb, w + 0.04)] };
  }

  // --- \ (backslash) ---
  {
    g['\\'] = {
      advance: 0.46,
      shapes: [{ outer: ensureCCW([[0.0, 1.04], [s * 0.96, 1.04], [0.40, -0.04], [0.40 - s * 0.96, -0.04]]) }],
    };
  }

  // --- ^ (caret) ---
  {
    g['^'] = {
      advance: 0.58,
      shapes: [{ outer: strokePolyline([[0.06, 0.66], [0.28, 0.98], [0.50, 0.66]], s * 0.86) }],
    };
  }

  // --- { and } ---
  {
    const w = 0.40;
    const pts = [
      [0.36, 1.02], [0.22, 0.94], [0.19, 0.80], [0.19, 0.58],
      [0.07, 0.48],
      [0.19, 0.38], [0.19, 0.16], [0.22, 0.02], [0.36, -0.06],
    ];
    const lBrace = { outer: strokePolyline(pts, s * 0.78) };
    g['{'] = { advance: w + 0.04, shapes: [lBrace] };
    g['}'] = { advance: w + 0.04, shapes: [mirrorXShape(lBrace, w)] };
  }

  // --- | (pipe) ---
  {
    g['|'] = {
      advance: 0.30,
      shapes: [{ outer: ensureCCW(rectPoly(0.08, -0.08, 0.08 + s * 0.86, 1.08)) }],
    };
  }

  // --- ~ (tilde) ---
  {
    const pts = [];
    for (let i = 0; i <= 16; i++) {
      const t = i / 16;
      pts.push([0.04 + 0.52 * t, 0.50 + 0.105 * Math.sin(t * Math.PI * 2)]);
    }
    g['~'] = {
      advance: 0.62,
      shapes: [{ outer: strokePolyline(pts, s * 0.82) }],
    };
  }

  return g;
}

const GLYPHS = buildGlyphDefs();

// Classic optical kerning adjustments (normalized to cap height 1.0)
const KERNING = Object.freeze({
  AV: -0.075, AW: -0.06, AY: -0.075, AT: -0.065, AO: -0.02,
  VA: -0.075, VO: -0.03, 'V.': -0.08, 'V,': -0.08,
  WA: -0.06, WO: -0.02, 'W.': -0.06, 'W,': -0.06,
  TA: -0.065, TO: -0.03, TY: -0.02, 'T.': -0.08, 'T,': -0.08,
  YA: -0.075, YO: -0.03, 'Y.': -0.08, 'Y,': -0.08,
  LT: -0.065, LV: -0.065, LW: -0.05, LY: -0.075, LA: -0.02,
  FA: -0.06, 'F.': -0.07, 'F,': -0.07,
  PA: -0.06, 'P.': -0.08, 'P,': -0.08,
  KO: -0.025, OV: -0.02, OW: -0.02, RV: -0.02,
  '7.': -0.07, '7,': -0.07, '74': -0.05, '47': -0.03, '11': -0.02,
});

const TEXT3D_OPTS = new Set([
  'size', 'depth', 'bevel', 'bevelSize', 'bevelSegs', 'align',
  'verticalAlign', 'letterSpacing', 'lineHeight', 'smallCapsScale', 'centerZ',
]);

function resolveGlyph(ch, smallCapsScale, unsupported) {
  if (ch === ' ' || ch === '\t') {
    return { space: true, advance: ch === '\t' ? 1.2 : 0.34, key: ' ', scale: 1.0 };
  }
  const isLower = ch >= 'a' && ch <= 'z';
  const key = isLower ? ch.toUpperCase() : ch;
  const def = GLYPHS[key];
  if (!def) {
    unsupported.add(ch);
    return { space: true, advance: 0.34, key: ' ', scale: 1.0 };
  }
  const scale = isLower ? smallCapsScale : 1.0;
  return { space: false, def, key, scale, advance: def.advance * scale };
}

/**
 * Generate a clean, watertight, beveled 3D typographic mesh from a text string.
 * Supports all 94 printable ASCII characters (U+0020–U+007E) plus multi-line `\n` breaks.
 */
export function text3D(text, opts = {}) {
  if (opts && typeof opts === 'object') {
    for (const k of Object.keys(opts)) {
      if (!TEXT3D_OPTS.has(k)) {
        throw new TypeError(`text3D: unknown option "${k}". Valid options: ${[...TEXT3D_OPTS].join(', ')}`);
      }
    }
  }
  const str = String(text ?? '');
  const rawSize = opts.size ?? 1.0;
  const rawDepth = opts.depth ?? 0.18;
  const rawBevel = opts.bevel ?? opts.bevelSize ?? 0.02;
  if (typeof rawSize !== 'number' || !Number.isFinite(rawSize) || rawSize <= 0) {
    throw new RangeError(`text3D: size must be a positive finite number, got ${rawSize}`);
  }
  if (typeof rawDepth !== 'number' || !Number.isFinite(rawDepth) || rawDepth <= 0) {
    throw new RangeError(`text3D: depth must be a positive finite number, got ${rawDepth}`);
  }
  if (typeof rawBevel !== 'number' || !Number.isFinite(rawBevel) || rawBevel < 0) {
    throw new RangeError(`text3D: bevel must be a non-negative finite number, got ${rawBevel}`);
  }
  const size = Math.max(1e-4, rawSize);
  const depth = Math.max(1e-4, rawDepth);
  const bevelSegs = rawBevel > 1e-7 ? Math.max(1, Math.round(opts.bevelSegs ?? 2)) : 0;
  const align = opts.align ?? 'center';
  const verticalAlign = opts.verticalAlign ?? 'baseline';
  const letterSpacing = opts.letterSpacing ?? 0.0;
  const lineHeight = opts.lineHeight ?? 1.32;
  const smallCapsScale = clamp(opts.smallCapsScale ?? 0.78, 0.5, 1.0);
  const centerZ = opts.centerZ !== false;

  const lines = str.replace(/\r\n/g, '\n').split('\n');
  const lineCount = lines.length;
  const lineLayouts = [];
  const unsupported = new Set();

  for (let li = 0; li < lineCount; li++) {
    const line = lines[li];
    const items = [];
    let cursorX = 0;
    let prevKey = '';
    let prevScale = 1.0;

    for (let ci = 0; ci < line.length; ci++) {
      const entry = resolveGlyph(line[ci], smallCapsScale, unsupported);
      if (ci > 0) {
        const kern = KERNING[prevKey + entry.key] ?? 0;
        cursorX += (kern * Math.min(prevScale, entry.scale) + letterSpacing) * size;
      }
      if (!entry.space) {
        items.push({ x: cursorX, entry });
      }
      cursorX += entry.advance * size;
      prevKey = entry.key;
      prevScale = entry.scale;
    }

    // Trim trailing advance padding for tighter visual alignment
    const visualWidth = items.length > 0 ? Math.max(0, cursorX - 0.06 * size) : 0;
    lineLayouts.push({ items, width: visualWidth });
  }

  if (unsupported.size > 0) {
    const list = [...unsupported]
      .map((ch) => `"${ch}" (U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')})`)
      .join(', ');
    throw new RangeError(
      `text3D: unsupported character(s): ${list}. Supported character set is printable ASCII (U+0020–U+007E).`
    );
  }

  const lineStep = size * lineHeight;
  const totalHeight = (lineCount - 1) * lineStep + size;

  // Cache extruded local glyph meshes by (key + scale) for fast multi-character words
  const glyphMeshCache = new Map();
  const getGlyphMesh = (key, def, scale) => {
    const cacheKey = `${key}:${scale.toFixed(4)}`;
    let cached = glyphMeshCache.get(cacheKey);
    if (cached) return cached;

    const sXY = size * scale;
    // Clamp bevel safely below 34% of the minimum stroke width so caps never collapse or invert
    const minStroke = SW * sXY * 0.72;
    const safeBevel = rawBevel > 1e-7
      ? Math.min(rawBevel, depth * 0.40, minStroke * 0.34)
      : 0;

    const shapeMeshes = [];
    for (let si = 0; si < def.shapes.length; si++) {
      const sh = def.shapes[si];
      const outer = sh.outer.map(([x, y]) => [x * sXY, y * sXY]);
      const holes = (sh.holes || []).map((h) => h.map(([x, y]) => [x * sXY, y * sXY]));
      shapeMeshes.push(extrude2D(outer, depth, {
        holes,
        bevelSize: safeBevel,
        bevelSegs,
        centerZ,
        axis: 'z',
        computeDerivatives: false,
      }));
    }
    cached = shapeMeshes.length === 1 ? shapeMeshes[0] : mergeMeshes(shapeMeshes);
    glyphMeshCache.set(cacheKey, cached);
    return cached;
  };

  const parts = [];
  const tmpMat = new Float32Array(16);

  for (let li = 0; li < lineCount; li++) {
    const { items, width } = lineLayouts[li];
    if (items.length === 0) continue;

    let offsetX = 0;
    if (align === 'center') offsetX = -width * 0.5;
    else if (align === 'right') offsetX = -width;

    // Default 'baseline': bottom line rests cleanly at y = 0, upper lines stack upward
    let baseY = (lineCount - 1 - li) * lineStep;
    if (verticalAlign === 'center' || verticalAlign === 'middle') {
      baseY -= totalHeight * 0.5;
    } else if (verticalAlign === 'top') {
      baseY -= totalHeight;
    }

    for (let i = 0; i < items.length; i++) {
      const { x, entry } = items[i];
      const localMesh = getGlyphMesh(entry.key, entry.def, entry.scale);
      mat4.identity(tmpMat);
      tmpMat[12] = offsetX + x;
      tmpMat[13] = baseY;
      parts.push(transformMesh(localMesh, tmpMat));
    }
  }

  if (parts.length === 0) {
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

  const merged = mergeMeshes(parts);
  merged.attributes = computeSurfaceDerivatives(merged.positions, merged.normals, merged.indices);
  return merged;
}

export default text3D;
