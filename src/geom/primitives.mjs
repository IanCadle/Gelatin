// @gelatin/engine/geom/primitives — High-craft analytical primitives & raw escape hatch.
// Every primitive conforms strictly to the Gelatin MeshData contract (CCW outward winding,
// unit normals, clean UVs, and curvature/cavityAO/wind/thickness attributes).

import { computeBounds, warnOnce } from '../core/index.mjs';
import { buildMeshData, computeNormals, computeSurfaceDerivatives } from './derivatives.mjs';
import { checkAmount, validateOpts } from './util.mjs';

function packAnalytical(positions, normals, uvs, attrs, indices) {
  const pos = new Float32Array(positions);
  const idx = new Uint32Array(indices);
  return {
    positions: pos,
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    attributes: new Float32Array(attrs),
    indices: idx,
    bounds: computeBounds(pos),
    vertexCount: (pos.length / 3) | 0,
    indexCount: idx.length,
  };
}

function packPrim(positions, normals, uvs, attrs, indices, derive = false) {
  const m = packAnalytical(positions, normals, uvs, attrs, indices);
  if (derive && m.indexCount > 0) m.attributes = computeSurfaceDerivatives(m.positions, m.normals, m.indices, m.attributes);
  return m;
}

function assertPosNum(v, name, fn) {
  if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
    throw new RangeError(`${fn}: "${name}" must be a positive finite number, got ${typeof v === 'number' ? v : JSON.stringify(v)}`);
  }
}

// The last column reuses the first column's angle, so the seam closes exactly.
function ringAngle(i, n) {
  return ((i % n) / n) * Math.PI * 2;
}

function assertNonNegNum(v, name, fn) {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
    throw new RangeError(`${fn}: "${name}" must be a non-negative finite number, got ${typeof v === 'number' ? v : JSON.stringify(v)}`);
  }
}

const FACE_ALIASES = {
  '+x': '+x', right: '+x',
  '-x': '-x', left: '-x',
  '+y': '+y', top: '+y',
  '-y': '-y', bottom: '-y',
  '+z': '+z', front: '+z',
  '-z': '-z', back: '-z',
};

function parseOmitFaces(fn, omitFaces) {
  const out = new Set();
  if (omitFaces == null) return out;
  if (!Array.isArray(omitFaces) && !(omitFaces instanceof Set)) {
    throw new TypeError(`${fn}: omitFaces must be an array of face names ('top', 'bottom', 'front', 'back', 'left', 'right', '+x', '-x', '+y', '-y', '+z', '-z')`);
  }
  for (const raw of omitFaces) {
    const k = FACE_ALIASES[typeof raw === 'string' ? raw.toLowerCase() : ''];
    if (!k) throw new RangeError(`${fn}: unknown face name ${JSON.stringify(raw)} in omitFaces`);
    out.add(k);
  }
  return out;
}

const PRIM_OPTS = new Set(['uvMode', 'computeDerivatives']);
const BEVEL_BOX_OPTS = new Set(['omitFaces', 'uvMode', 'computeDerivatives']);
const PANEL_OPTS = new Set(['segX', 'segY', 'thickness', 'omitFaces', 'uvMode', 'computeDerivatives', 'facing', 'doubleSided']);
// Proper rotations taking the panel's +z front to each facing (row-major 3x3).
const PANEL_FACING = {
  '+z': null, '-z': [-1, 0, 0, 0, 1, 0, 0, 0, -1],
  '+x': [0, 0, 1, 0, 1, 0, -1, 0, 0], '-x': [0, 0, -1, 0, 1, 0, 1, 0, 0],
  '+y': [1, 0, 0, 0, 0, 1, 0, -1, 0], '-y': [1, 0, 0, 0, 0, -1, 0, 1, 0],
};
const GRID_OPTS = new Set(['wrapU', 'wrapV', 'uvMode', 'computeDerivatives']);
const UV_CHOICES = { uvMode: ['unit', 'metric'] };

/**
 * True beveled/chamfered 3D box with exact analytical fillet normals, watertight corners,
 * non-stretched UVs, single-chamfer 44-tri tier (`bevelSegs: 1`), `omitFaces`, and `uvMode: 'metric'`.
 */
export function bevelBox(w = 1, h = 1, d = 1, bevel = 0.04, bevelSegs = 2, opts) {
  assertPosNum(w, 'w', 'bevelBox(w, h, d, bevel, bevelSegs)');
  assertPosNum(h, 'h', 'bevelBox(w, h, d, bevel, bevelSegs)');
  assertPosNum(d, 'd', 'bevelBox(w, h, d, bevel, bevelSegs)');
  assertNonNegNum(bevel, 'bevel', 'bevelBox');
  assertNonNegNum(bevelSegs, 'bevelSegs', 'bevelBox');
  if (opts !== undefined && opts !== null) validateOpts('bevelBox', opts, BEVEL_BOX_OPTS, UV_CHOICES);

  const metric = opts?.uvMode === 'metric';
  const omit = parseOmitFaces('bevelBox', opts?.omitFaces);
  const minDim = Math.min(w, h, d);
  const maxBevel = minDim * 0.48;
  const b = Math.min(Math.max(0, bevel), maxBevel);
  const segs = Math.max(0, Math.round(bevelSegs));
  checkAmount('bevelBox', { bevelSegs }, 6 * (2 * segs + 2) ** 2);

  if (segs === 0) {
    warnOnce('bevelBox: bevelSegs is 0, generating an un-beveled sharp box. Use bevelSegs >= 1 for chamfered or filleted edges.');
  }
  if (bevel > maxBevel + 1e-9) {
    warnOnce(`bevelBox: bevel (${bevel}) exceeds 48% of the smallest dimension (${minDim}); clamped to ${b}.`);
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  const hx = w * 0.5, hy = h * 0.5, hz = d * 0.5;
  // Six faces defined by (right, up, forward) right-handed frames where right x up == forward
  const faces = [
    { key: '+x', r: [0, 0, -1], u: [0, 1, 0], f: [1, 0, 0],  hr: hz, hu: hy, hf: hx },
    { key: '-x', r: [0, 0, 1],  u: [0, 1, 0], f: [-1, 0, 0], hr: hz, hu: hy, hf: hx },
    { key: '+y', r: [1, 0, 0],  u: [0, 0, -1], f: [0, 1, 0], hr: hx, hu: hz, hf: hy },
    { key: '-y', r: [1, 0, 0],  u: [0, 0, 1], f: [0, -1, 0], hr: hx, hu: hz, hf: hy },
    { key: '+z', r: [1, 0, 0],  u: [0, 1, 0], f: [0, 0, 1],  hr: hx, hu: hy, hf: hz },
    { key: '-z', r: [-1, 0, 0], u: [0, 1, 0], f: [0, 0, -1], hr: hx, hu: hy, hf: hz },
  ];

  // Tier 0: sharp box (12 tris)
  if (b <= 1e-6 || segs === 0) {
    for (const face of faces) {
      if (omit.has(face.key)) continue;
      const base = positions.length / 3;
      const { r, u, f, hr, hu, hf } = face;
      const uScale = metric ? hr * 2 : 1;
      const vScale = metric ? hu * 2 : 1;
      const corners = [[-1, -1, 0, 1], [1, -1, 1, 1], [1, 1, 1, 0], [-1, 1, 0, 0]];
      for (const [sr, su, tu, tv] of corners) {
        positions.push(
          f[0] * hf + r[0] * hr * sr + u[0] * hu * su,
          f[1] * hf + r[1] * hr * sr + u[1] * hu * su,
          f[2] * hf + r[2] * hr * sr + u[2] * hu * su
        );
        normals.push(f[0], f[1], f[2]);
        uvs.push(tu * uScale, tv * vScale);
        attrs.push(0.65, 1.0, 0.0, 1.0);
      }
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return packPrim(positions, normals, uvs, attrs, indices, opts?.computeDerivatives ?? true);
  }

  // Tier 1: exact single-chamfer polyhedron (6 flat faces = 12 tris, 12 edge chamfers = 24 tris, 8 corners = 8 tris -> 44 tris!)
  if (segs === 1) {
    const H = [hx, hy, hz];
    const I = [hx - b, hy - b, hz - b];
    const invS2 = Math.SQRT1_2;
    const invS3 = 1 / Math.sqrt(3);
    const axisName = ['x', 'y', 'z'];

    // 6 flat inset faces (12 tris)
    for (const face of faces) {
      if (omit.has(face.key)) continue;
      const base = positions.length / 3;
      const { r, u, f, hr, hu, hf } = face;
      const ihr = hr - b, ihu = hu - b;
      const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
      for (const [sr, su] of corners) {
        const lr = sr * ihr, lu = su * ihu;
        positions.push(
          f[0] * hf + r[0] * lr + u[0] * lu,
          f[1] * hf + r[1] * lr + u[1] * lu,
          f[2] * hf + r[2] * lr + u[2] * lu
        );
        normals.push(f[0], f[1], f[2]);
        uvs.push(metric ? lr + hr : (lr + hr) / (hr * 2), metric ? hu - lu : (hu - lu) / (hu * 2));
        attrs.push(0.0, 1.0, 0.0, 1.0);
      }
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }

    // 12 chamfered edge strips (24 tris)
    const pairs = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];
    const chamferW = b * Math.SQRT2;
    for (const [axA, axB, axE] of pairs) {
      for (const sA of [-1, 1]) {
        const keyA = (sA > 0 ? '+' : '-') + axisName[axA];
        for (const sB of [-1, 1]) {
          const keyB = (sB > 0 ? '+' : '-') + axisName[axB];
          if (omit.has(keyA) && omit.has(keyB)) continue;
          const n = [0, 0, 0];
          n[axA] = sA * invS2; n[axB] = sB * invS2;
          const pts = [];
          const mk = (va, vb, ve) => { const p = [0, 0, 0]; p[axA] = va; p[axB] = vb; p[axE] = ve; return p; };
          pts.push(
            mk(sA * H[axA], sB * I[axB], -I[axE]),
            mk(sA * H[axA], sB * I[axB],  I[axE]),
            mk(sA * I[axA], sB * H[axB],  I[axE]),
            mk(sA * I[axA], sB * H[axB], -I[axE]),
          );
          // Verify CCW winding against analytical outward normal
          const e1x = pts[1][0] - pts[0][0], e1y = pts[1][1] - pts[0][1], e1z = pts[1][2] - pts[0][2];
          const e2x = pts[2][0] - pts[0][0], e2y = pts[2][1] - pts[0][1], e2z = pts[2][2] - pts[0][2];
          const dot = (e1y * e2z - e1z * e2y) * n[0] + (e1z * e2x - e1x * e2z) * n[1] + (e1x * e2y - e1y * e2x) * n[2];
          const base = positions.length / 3;
          const uLen = metric ? I[axE] * 2 : 1;
          const vLen = metric ? chamferW : 1;
          const uvCorner = [[0, 0], [uLen, 0], [uLen, vLen], [0, vLen]];
          for (let k = 0; k < 4; k++) {
            positions.push(pts[k][0], pts[k][1], pts[k][2]);
            normals.push(n[0], n[1], n[2]);
            uvs.push(uvCorner[k][0], uvCorner[k][1]);
            attrs.push(0.78, 1.0, 0.0, 1.0);
          }
          if (dot >= 0) indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
          else indices.push(base, base + 3, base + 2, base, base + 2, base + 1);
        }
      }
    }

    // 8 chamfered corner triangles (8 tris)
    const cUv = metric ? chamferW : 1;
    for (const sx of [-1, 1]) {
      const kx = sx > 0 ? '+x' : '-x';
      for (const sy of [-1, 1]) {
        const ky = sy > 0 ? '+y' : '-y';
        for (const sz of [-1, 1]) {
          const kz = sz > 0 ? '+z' : '-z';
          if (omit.has(kx) && omit.has(ky) && omit.has(kz)) continue;
          const base = positions.length / 3;
          const pX = [sx * hx, sy * I[1], sz * I[2]];
          const pY = [sx * I[0], sy * hy, sz * I[2]];
          const pZ = [sx * I[0], sy * I[1], sz * hz];
          const nx = sx * invS3, ny = sy * invS3, nz = sz * invS3;
          const tri = sx * sy * sz > 0 ? [pX, pY, pZ] : [pX, pZ, pY];
          const uvsTri = [[0, 0], [cUv, 0], [cUv * 0.5, cUv * 0.866]];
          for (let k = 0; k < 3; k++) {
            positions.push(tri[k][0], tri[k][1], tri[k][2]);
            normals.push(nx, ny, nz);
            uvs.push(uvsTri[k][0], uvsTri[k][1]);
            attrs.push(0.98, 1.0, 0.0, 1.0);
          }
          indices.push(base, base + 1, base + 2);
        }
      }
    }

    return packPrim(positions, normals, uvs, attrs, indices, opts?.computeDerivatives ?? false);
  }

  // Tier 2+: Exact analytical rounded-box parameterization per face
  const gridN = 2 * segs + 2;
  const tanTable = new Float64Array(gridN);
  const sideSign = new Float64Array(gridN);
  const isBevel = new Uint8Array(gridN);

  for (let i = 0; i <= segs; i++) {
    const frac = (segs - i) / segs;
    tanTable[i] = -Math.tan(frac * Math.PI * 0.25);
    sideSign[i] = -1;
    isBevel[i] = i < segs ? 1 : 0;
  }
  for (let i = segs + 1; i < gridN; i++) {
    const frac = (i - (segs + 1)) / segs;
    tanTable[i] = Math.tan(frac * Math.PI * 0.25);
    sideSign[i] = 1;
    isBevel[i] = i > segs + 1 ? 1 : 0;
  }

  for (const face of faces) {
    if (omit.has(face.key)) continue;
    const base = positions.length / 3;
    const { r, u, f, hr, hu, hf } = face;
    const ihr = Math.max(0, hr - b);
    const ihu = Math.max(0, hu - b);
    const ihf = Math.max(0, hf - b);

    for (let j = 0; j < gridN; j++) {
      const tu = tanTable[j];
      const su = sideSign[j];
      for (let i = 0; i < gridN; i++) {
        const tr = tanTable[i];
        const sr = sideSign[i];

        let nx = f[0] + r[0] * tr + u[0] * tu;
        let ny = f[1] + r[1] * tr + u[1] * tu;
        let nz = f[2] + r[2] * tr + u[2] * tu;
        const nLen = Math.hypot(nx, ny, nz);
        nx /= nLen; ny /= nLen; nz /= nLen;

        const px = f[0] * ihf + r[0] * (sr * ihr) + u[0] * (su * ihu) + b * nx;
        const py = f[1] * ihf + r[1] * (sr * ihr) + u[1] * (su * ihu) + b * ny;
        const pz = f[2] * ihf + r[2] * (sr * ihr) + u[2] * (su * ihu) + b * nz;

        positions.push(px, py, pz);
        normals.push(nx, ny, nz);

        const localR = px * r[0] + py * r[1] + pz * r[2];
        const localU = px * u[0] + py * u[1] + pz * u[2];
        uvs.push(metric ? localR + hr : (localR + hr) / (hr * 2), metric ? hu - localU : (hu - localU) / (hu * 2));

        const maxAxis = Math.max(Math.abs(nx), Math.abs(ny), Math.abs(nz));
        const bevelCurv = (isBevel[i] || isBevel[j])
          ? Math.min(1, Math.max(0.32, (1 - maxAxis) / (1 - 0.57735) * 0.95 + 0.15))
          : 0.0;
        attrs.push(bevelCurv, 1.0, 0.0, 1.0);
      }
    }

    for (let j = 0; j < gridN - 1; j++) {
      for (let i = 0; i < gridN - 1; i++) {
        const v00 = base + j * gridN + i;
        const v10 = v00 + 1;
        const v01 = v00 + gridN;
        const v11 = v01 + 1;
        indices.push(v00, v10, v11, v00, v11, v01);
      }
    }
  }

  return packPrim(positions, normals, uvs, attrs, indices, opts?.computeDerivatives ?? false);
}

/**
 * UV sphere centered at origin with outward CCW winding, unit analytical normals,
 * omitted degenerate pole triangles, and optional `uvMode: 'metric'`.
 */
export function sphere(r = 0.5, widthSegs = 32, heightSegs = 20, opts) {
  assertPosNum(r, 'r', 'sphere(r, widthSegs, heightSegs)');
  assertPosNum(widthSegs, 'widthSegs', 'sphere');
  assertPosNum(heightSegs, 'heightSegs', 'sphere');
  if (opts !== undefined && opts !== null) validateOpts('sphere', opts, PRIM_OPTS, UV_CHOICES);
  const metric = opts?.uvMode === 'metric';
  const uScale = metric ? Math.PI * 2 * r : 1;
  const vScale = metric ? Math.PI * r : 1;
  const ws = Math.max(3, Math.round(widthSegs));
  const hs = Math.max(2, Math.round(heightSegs));
  checkAmount('sphere', { widthSegs, heightSegs }, (ws + 1) * (hs + 1));
  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  for (let j = 0; j <= hs; j++) {
    const v = j / hs;
    const phi = v * Math.PI;
    const sinP = j === hs ? 0 : Math.sin(phi);
    const cosP = Math.cos(phi);

    for (let i = 0; i <= ws; i++) {
      const u = i / ws;
      const theta = ringAngle(i, ws);
      const nx = sinP * Math.sin(theta);
      const ny = cosP;
      const nz = sinP * Math.cos(theta);

      positions.push(r * nx, r * ny, r * nz);
      normals.push(nx, ny, nz);
      uvs.push(u * uScale, v * vScale);
      attrs.push(0.28, 1.0, 0.0, 1.0);
    }
  }

  const stride = ws + 1;
  for (let j = 0; j < hs; j++) {
    for (let i = 0; i < ws; i++) {
      const v00 = j * stride + i;
      const v10 = v00 + 1;
      const v01 = v00 + stride;
      const v11 = v01 + 1;
      if (j > 0) indices.push(v00, v11, v10);
      if (j < hs - 1) indices.push(v00, v01, v11);
    }
  }

  return packAnalytical(positions, normals, uvs, attrs, indices);
}

/**
 * Cylinder / frustum / cone along Y axis centered at origin, with optional beveled rims and `uvMode: 'metric'`.
 */
export function cylinder(rTop = 0.5, rBot = 0.5, h = 1, segs = 32, bevel = 0, opts) {
  assertNonNegNum(rTop, 'rTop', 'cylinder(rTop, rBot, h, segs, bevel)');
  assertNonNegNum(rBot, 'rBot', 'cylinder(rTop, rBot, h, segs, bevel)');
  if (rTop <= 0 && rBot <= 0) {
    throw new RangeError('cylinder: at least one of rTop or rBot must be > 0');
  }
  assertPosNum(h, 'h', 'cylinder(rTop, rBot, h, segs, bevel)');
  assertPosNum(segs, 'segs', 'cylinder');
  assertNonNegNum(bevel, 'bevel', 'cylinder');
  if (opts !== undefined && opts !== null) validateOpts('cylinder', opts, PRIM_OPTS, UV_CHOICES);
  const metric = opts?.uvMode === 'metric';
  const s = Math.max(3, Math.round(segs));
  checkAmount('cylinder', { segs }, s * 4);
  const halfH = h * 0.5;
  const maxBevel = Math.min(halfH * 0.45, Math.max(rTop, rBot) * 0.45);
  const b = Math.min(Math.max(0, bevel), maxBevel);
  const beveled = b > 1e-6 && rBot > b && rTop > b;
  if (bevel > 1e-6) {
    if (!beveled) {
      warnOnce(
        `cylinder: bevel (${bevel}) dropped because both rTop (${rTop}) and rBot (${rBot}) must exceed the bevel radius.`,
      );
    } else if (b + 1e-9 < bevel) {
      warnOnce(
        `cylinder: bevel (${bevel}) clamped to ${b.toFixed(4)} to fit within cylinder dimensions.`,
      );
    }
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  const flat = 1e-6 * Math.max(rTop, rBot);
  const dr = rBot - rTop;
  const slopeLen = Math.hypot(dr, h) || 1;
  const sideNr = h / slopeLen;
  const sideNy = dr / slopeLen;
  const sideUScale = metric ? Math.PI * (rTop + rBot) : 1;
  const sideVScale = metric ? h : 1;

  const pushRing = (rad, y, nr, ny, vCoord, curv) => {
    const start = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const u = i / s;
      const theta = ringAngle(i, s);
      const st = Math.sin(theta);
      const ct = Math.cos(theta);
      positions.push(rad * st, y, rad * ct);
      normals.push(nr * st, ny, nr * ct);
      uvs.push(u * sideUScale, vCoord * sideVScale);
      attrs.push(curv, 1.0, 0.0, 1.0);
    }
    return start;
  };

  const stitchRings = (rA, rB, radA = Infinity, radB = Infinity) => {
    for (let i = 0; i < s; i++) {
      const a0 = rA + i, a1 = a0 + 1;
      const b0 = rB + i, b1 = b0 + 1;
      if (radA > flat) indices.push(a0, a1, b1);
      if (radB > flat) indices.push(a0, b1, b0);
    }
  };

  if (beveled) {
    const bSegs = 2;
    const prevList = [];
    for (let k = 0; k <= bSegs; k++) {
      const a = (k / bSegs) * Math.PI * 0.5;
      const rad = (rBot - b) + b * Math.sin(a);
      const y = (-halfH + b) - b * Math.cos(a);
      prevList.push(pushRing(rad, y, Math.sin(a), -Math.cos(a), (halfH - y) / h, k === 0 ? 0.15 : 0.78));
    }
    for (let k = 0; k <= bSegs; k++) {
      const a = (k / bSegs) * Math.PI * 0.5;
      const rad = (rTop - b) + b * Math.cos(a);
      const y = (halfH - b) + b * Math.sin(a);
      prevList.push(pushRing(rad, y, Math.cos(a), Math.sin(a), (halfH - y) / h, k === bSegs ? 0.15 : 0.78));
    }
    for (let k = 0; k < prevList.length - 1; k++) stitchRings(prevList[k], prevList[k + 1]);
  } else {
    const r0 = pushRing(rBot, -halfH, sideNr, sideNy, 1, 0.25);
    const r1 = pushRing(rTop, halfH, sideNr, sideNy, 0, 0.25);
    stitchRings(r0, r1, rBot, rTop);
  }

  const pushCap = (capR, y, ny) => {
    if (!(capR > flat)) return;
    const scale = metric ? capR * 2 : 1;
    const cIdx = positions.length / 3;
    positions.push(0, y, 0);
    normals.push(0, ny, 0);
    uvs.push(0.5 * scale, 0.5 * scale);
    attrs.push(0.0, 1.0, 0.0, 1.0);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const theta = ringAngle(i, s);
      const st = Math.sin(theta), ct = Math.cos(theta);
      positions.push(capR * st, y, capR * ct);
      normals.push(0, ny, 0);
      uvs.push((0.5 + 0.5 * st) * scale, (0.5 + 0.5 * ny * ct) * scale);
      attrs.push(beveled ? 0.2 : 0.65, 1.0, 0.0, 1.0);
    }
    for (let i = 0; i < s; i++) {
      if (ny > 0) indices.push(cIdx, rimStart + i, rimStart + i + 1);
      else indices.push(cIdx, rimStart + i + 1, rimStart + i);
    }
  };
  pushCap(beveled ? rBot - b : rBot, -halfH, -1);
  pushCap(beveled ? rTop - b : rTop, halfH, 1);

  return packAnalytical(positions, normals, uvs, attrs, indices);
}

/**
 * Torus in the XZ plane (axis along Y) with exact analytical curvature, inner-ring cavity AO, and `uvMode: 'metric'`.
 */
export function torus(majorR = 0.5, minorR = 0.15, majorSegs = 40, minorSegs = 20, opts) {
  assertPosNum(majorR, 'majorR', 'torus(majorR, minorR, majorSegs, minorSegs)');
  assertPosNum(minorR, 'minorR', 'torus(majorR, minorR, majorSegs, minorSegs)');
  assertPosNum(majorSegs, 'majorSegs', 'torus');
  assertPosNum(minorSegs, 'minorSegs', 'torus');
  if (opts !== undefined && opts !== null) validateOpts('torus', opts, PRIM_OPTS, UV_CHOICES);
  const metric = opts?.uvMode === 'metric';
  const uScale = metric ? Math.PI * 2 * majorR : 1;
  const vScale = metric ? Math.PI * 2 * minorR : 1;
  const ms = Math.max(3, Math.round(majorSegs));
  const ns = Math.max(3, Math.round(minorSegs));
  checkAmount('torus', { majorSegs, minorSegs }, (ms + 1) * (ns + 1));
  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  for (let i = 0; i <= ms; i++) {
    const u = i / ms;
    const phi = ringAngle(i, ms);
    const sp = Math.sin(phi), cp = Math.cos(phi);

    for (let j = 0; j <= ns; j++) {
      const v = j / ns;
      const theta = ringAngle(j, ns);
      const ct = Math.cos(theta), st = Math.sin(theta);

      const radial = majorR + minorR * ct;
      positions.push(radial * sp, minorR * st, radial * cp);
      normals.push(ct * sp, st, ct * cp);
      uvs.push(u * uScale, (1 - v) * vScale);

      const curv = Math.min(1, Math.max(0.05, 0.42 + 0.28 * ct));
      const ao = Math.min(1, Math.max(0.55, 0.85 + 0.15 * ct));
      attrs.push(curv, ao, 0.0, 1.0);
    }
  }

  const stride = ns + 1;
  for (let i = 0; i < ms; i++) {
    for (let j = 0; j < ns; j++) {
      const v00 = i * stride + j;
      const v10 = v00 + stride;
      const v01 = v00 + 1;
      const v11 = v10 + 1;
      indices.push(v00, v10, v11, v00, v11, v01);
    }
  }

  return packAnalytical(positions, normals, uvs, attrs, indices);
}

/**
 * Horizontal XZ plane centered at origin facing +Y, with optional `uvMode: 'metric'`.
 */
export function plane(w = 1, d = 1, segX = 1, segZ = 1, opts) {
  assertPosNum(w, 'w', 'plane(w, d, segX, segZ)');
  assertPosNum(d, 'd', 'plane(w, d, segX, segZ)');
  assertPosNum(segX, 'segX', 'plane');
  assertPosNum(segZ, 'segZ', 'plane');
  if (opts !== undefined && opts !== null) validateOpts('plane', opts, PRIM_OPTS, UV_CHOICES);
  const metric = opts?.uvMode === 'metric';
  const uScale = metric ? w : 1;
  const vScale = metric ? d : 1;
  const sx = Math.max(1, Math.round(segX));
  const sz = Math.max(1, Math.round(segZ));
  checkAmount('plane', { segX, segZ }, (sx + 1) * (sz + 1));
  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  for (let iz = 0; iz <= sz; iz++) {
    const v = iz / sz;
    const z = (v - 0.5) * d;
    for (let ix = 0; ix <= sx; ix++) {
      const u = ix / sx;
      const x = (u - 0.5) * w;
      positions.push(x, 0, z);
      normals.push(0, 1, 0);
      uvs.push(u * uScale, v * vScale);
      attrs.push(0.0, 1.0, 0.0, 1.0);
    }
  }

  const stride = sx + 1;
  for (let iz = 0; iz < sz; iz++) {
    for (let ix = 0; ix < sx; ix++) {
      const v00 = iz * stride + ix;
      const v10 = v00 + 1;
      const v01 = v00 + stride;
      const v11 = v01 + 1;
      indices.push(v00, v01, v11, v00, v11, v10);
    }
  }

  return packAnalytical(positions, normals, uvs, attrs, indices);
}

/**
 * Tessellated inner-grid XY panel (optionally thickened into a watertight slab with matching
 * edge subdivisions, `omitFaces`, and `uvMode: 'metric'`).
 */
export function panel(width = 1, height = 1, opts = {}) {
  assertPosNum(width, 'width', 'panel(width, height, opts)');
  assertPosNum(height, 'height', 'panel(width, height, opts)');
  validateOpts('panel', opts, PANEL_OPTS, { ...UV_CHOICES, facing: Object.keys(PANEL_FACING) });
  const { segX = 1, segY = 1, thickness = 0, omitFaces = null, uvMode = 'unit', computeDerivatives = false, facing = '+z', doubleSided = false } = opts ?? {};
  assertPosNum(segX, 'segX', 'panel');
  assertPosNum(segY, 'segY', 'panel');
  assertNonNegNum(thickness, 'thickness', 'panel');

  const sx = Math.max(1, Math.round(segX));
  const sy = Math.max(1, Math.round(segY));
  const solid = thickness > 1e-9;
  checkAmount('panel', { segX, segY }, (sx + 1) * (sy + 1) * (solid ? 2 : 1) + (solid ? 4 * (sx + sy + 2) : 0));

  const metric = uvMode === 'metric';
  const omit = parseOmitFaces('panel', omitFaces);
  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  const addGridFace = (key, r, u, f, hr, hu, hf, nxSegs, nySegs) => {
    if (omit.has(key)) return;
    const base = positions.length / 3;
    const uScale = metric ? hr * 2 : 1;
    const vScale = metric ? hu * 2 : 1;
    for (let j = 0; j <= nySegs; j++) {
      const fy = j / nySegs;
      const lu = (fy * 2 - 1) * hu;
      const tv = (1 - fy) * vScale;
      for (let i = 0; i <= nxSegs; i++) {
        const fx = i / nxSegs;
        const lr = (fx * 2 - 1) * hr;
        positions.push(
          f[0] * hf + r[0] * lr + u[0] * lu,
          f[1] * hf + r[1] * lr + u[1] * lu,
          f[2] * hf + r[2] * lr + u[2] * lu
        );
        normals.push(f[0], f[1], f[2]);
        uvs.push(fx * uScale, tv);
        attrs.push(0.0, 1.0, 0.0, 1.0);
      }
    }
    const stride = nxSegs + 1;
    for (let j = 0; j < nySegs; j++) {
      for (let i = 0; i < nxSegs; i++) {
        const v00 = base + j * stride + i;
        const v10 = v00 + 1;
        const v01 = v00 + stride;
        const v11 = v01 + 1;
        indices.push(v00, v10, v11, v00, v11, v01);
      }
    }
  };

  const hw = width * 0.5, hh = height * 0.5, ht = thickness * 0.5;
  addGridFace('+z', [1, 0, 0], [0, 1, 0], [0, 0, 1], hw, hh, ht, sx, sy);
  if (solid) {
    addGridFace('-z', [-1, 0, 0], [0, 1, 0], [0, 0, -1], hw, hh, ht, sx, sy);
    addGridFace('+y', [1, 0, 0], [0, 0, -1], [0, 1, 0], hw, ht, hh, sx, 1);
    addGridFace('-y', [1, 0, 0], [0, 0, 1], [0, -1, 0], hw, ht, hh, sx, 1);
    addGridFace('+x', [0, 0, -1], [0, 1, 0], [1, 0, 0], ht, hh, hw, 1, sy);
    addGridFace('-x', [0, 0, 1], [0, 1, 0], [-1, 0, 0], ht, hh, hw, 1, sy);
  } else if (doubleSided) {
    // Back face at the same plane, wound the other way, so the sheet is visible from both sides.
    addGridFace('-z', [-1, 0, 0], [0, 1, 0], [0, 0, -1], hw, hh, 0, sx, sy);
  }

  const rot = PANEL_FACING[facing];
  if (rot) {
    for (const list of [positions, normals]) {
      for (let o = 0; o < list.length; o += 3) {
        const x = list[o], y = list[o + 1], z = list[o + 2];
        list[o] = rot[0] * x + rot[1] * y + rot[2] * z;
        list[o + 1] = rot[3] * x + rot[4] * y + rot[5] * z;
        list[o + 2] = rot[6] * x + rot[7] * y + rot[8] * z;
      }
    }
  }

  return packPrim(positions, normals, uvs, attrs, indices, computeDerivatives);
}

/**
 * Parametric surface grid evaluating `fn(u, v) => [x, y, z]` over `u, v in [0, 1]`,
 * with optional seam wrapping (`wrapU`, `wrapV`) and `uvMode: 'metric'` arc-length UVs.
 */
export function grid(uSegs = 16, vSegs = 16, fn = (u, v) => [u - 0.5, 0, 0.5 - v], opts = {}) {
  assertPosNum(uSegs, 'uSegs', 'grid(uSegs, vSegs, fn, opts)');
  assertPosNum(vSegs, 'vSegs', 'grid(uSegs, vSegs, fn, opts)');
  if (typeof fn !== 'function') {
    throw new TypeError('grid: fn must be a function (u, v) => [x, y, z]');
  }
  validateOpts('grid', opts, GRID_OPTS, UV_CHOICES);
  const { wrapU = false, wrapV = false, uvMode = 'unit', computeDerivatives = false } = opts ?? {};
  const us = Math.max(1, Math.round(uSegs));
  const vs = Math.max(1, Math.round(vSegs));
  checkAmount('grid', { uSegs, vSegs }, (us + 1) * (vs + 1));

  const stride = us + 1;
  const vCount = stride * (vs + 1);
  const positions = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);

  for (let j = 0; j <= vs; j++) {
    const v = j / vs;
    for (let i = 0; i <= us; i++) {
      const u = i / us;
      const idx = j * stride + i;
      if (wrapV && j === vs) {
        const src = i * 3;
        positions[idx * 3] = positions[src];
        positions[idx * 3 + 1] = positions[src + 1];
        positions[idx * 3 + 2] = positions[src + 2];
      } else if (wrapU && i === us) {
        const src = j * stride * 3;
        positions[idx * 3] = positions[src];
        positions[idx * 3 + 1] = positions[src + 1];
        positions[idx * 3 + 2] = positions[src + 2];
      } else {
        const p = fn(u, v);
        if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) {
          throw new RangeError(`grid: fn(${u}, ${v}) must return 3 finite numbers`);
        }
        positions[idx * 3] = p[0];
        positions[idx * 3 + 1] = p[1];
        positions[idx * 3 + 2] = p[2];
      }
      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  if (uvMode === 'metric') {
    for (let j = 0; j <= vs; j++) {
      let acc = 0;
      uvs[j * stride * 2] = 0;
      for (let i = 1; i <= us; i++) {
        const a = (j * stride + i - 1) * 3, b = a + 3;
        acc += Math.hypot(positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]);
        uvs[(j * stride + i) * 2] = acc;
      }
    }
    for (let i = 0; i <= us; i++) {
      let acc = 0;
      uvs[i * 2 + 1] = 0;
      for (let j = 1; j <= vs; j++) {
        const a = ((j - 1) * stride + i) * 3, b = (j * stride + i) * 3;
        acc += Math.hypot(positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]);
        uvs[(j * stride + i) * 2 + 1] = acc;
      }
    }
  }

  const indices = [];
  const triOk = (a, b, c) => {
    const ao = a * 3, bo = b * 3, co = c * 3;
    const e1x = positions[bo] - positions[ao], e1y = positions[bo + 1] - positions[ao + 1], e1z = positions[bo + 2] - positions[ao + 2];
    const e2x = positions[co] - positions[ao], e2y = positions[co + 1] - positions[ao + 1], e2z = positions[co + 2] - positions[ao + 2];
    const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
    return cx * cx + cy * cy + cz * cz > 1e-24;
  };
  for (let j = 0; j < vs; j++) {
    for (let i = 0; i < us; i++) {
      const v00 = j * stride + i, v10 = v00 + 1, v01 = v00 + stride, v11 = v01 + 1;
      if (triOk(v00, v10, v11)) indices.push(v00, v10, v11);
      if (triOk(v00, v11, v01)) indices.push(v00, v11, v01);
    }
  }

  const normals = computeNormals(positions, indices);
  // Weld smooth normals across wrapped seams
  const blendPair = (a, b) => {
    const ao = a * 3, bo = b * 3;
    const nx = normals[ao] + normals[bo], ny = normals[ao + 1] + normals[bo + 1], nz = normals[ao + 2] + normals[bo + 2];
    const l = Math.hypot(nx, ny, nz);
    if (l > 1e-9) {
      normals[ao] = normals[bo] = nx / l;
      normals[ao + 1] = normals[bo + 1] = ny / l;
      normals[ao + 2] = normals[bo + 2] = nz / l;
    }
  };
  if (wrapU) for (let j = 0; j <= vs; j++) blendPair(j * stride, j * stride + us);
  if (wrapV) for (let i = 0; i <= us; i++) blendPair(i, vs * stride + i);

  return buildMeshData({ positions, normals, uvs, indices, computeDerivatives });
}
