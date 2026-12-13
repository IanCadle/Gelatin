// @gelatin/engine/geom/primitives — High-craft analytical primitives & raw escape hatch.
// Every primitive conforms strictly to the Gelatin 4 MeshData contract (CCW outward winding,
// unit normals, clean UVs, and curvature/cavityAO/wind/thickness attributes).

import { buildMeshData } from './derivatives.mjs';

/**
 * Full escape hatch for arbitrary LLM/procedural geometry.
 * Automatically fills missing normals, triplanar UVs, and surface derivatives unless disabled.
 */
export function raw({
  positions,
  normals = null,
  uvs = null,
  attributes = null,
  indices = null,
  computeDerivatives = true,
  sourceTag = undefined,
}) {
  return buildMeshData({
    positions,
    normals,
    uvs,
    attributes,
    indices,
    computeDerivatives,
    sourceTag,
  });
}

function assertPosNum(v, name, fn) {
  if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
    throw new RangeError(`${fn}: "${name}" must be a positive finite number, got ${typeof v === 'object' ? JSON.stringify(v) : v}`);
  }
}

// The last column reuses the first column's angle, so the seam closes exactly.
function ringAngle(i, n) {
  return ((i % n) / n) * Math.PI * 2;
}

function assertNonNegNum(v, name, fn) {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
    throw new RangeError(`${fn}: "${name}" must be a non-negative finite number, got ${typeof v === 'object' ? JSON.stringify(v) : v}`);
  }
}

/**
 * True beveled/chamfered 3D box with exact analytical fillet normals, watertight corners,
 * non-stretched UVs, and crisp edge curvature. Never an ugly sharp untextured cube!
 */
export function bevelBox(w = 1, h = 1, d = 1, bevel = 0.04, bevelSegs = 2) {
  assertPosNum(w, 'w', 'bevelBox(w, h, d, bevel, bevelSegs)');
  assertPosNum(h, 'h', 'bevelBox(w, h, d, bevel, bevelSegs)');
  assertPosNum(d, 'd', 'bevelBox(w, h, d, bevel, bevelSegs)');
  assertNonNegNum(bevel, 'bevel', 'bevelBox');
  assertNonNegNum(bevelSegs, 'bevelSegs', 'bevelBox');
  const b = Math.min(Math.max(0, bevel), Math.min(w, h, d) * 0.48);
  const segs = Math.max(0, Math.round(bevelSegs));

  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  // Six faces defined by (right, up, forward) right-handed frames where right x up == forward
  const faces = [
    { r: [0, 0, -1], u: [0, 1, 0], f: [1, 0, 0],  hr: d * 0.5, hu: h * 0.5, hf: w * 0.5 }, // +X
    { r: [0, 0, 1],  u: [0, 1, 0], f: [-1, 0, 0], hr: d * 0.5, hu: h * 0.5, hf: w * 0.5 }, // -X
    { r: [1, 0, 0],  u: [0, 0, -1], f: [0, 1, 0], hr: w * 0.5, hu: d * 0.5, hf: h * 0.5 }, // +Y
    { r: [1, 0, 0],  u: [0, 0, 1], f: [0, -1, 0], hr: w * 0.5, hu: d * 0.5, hf: h * 0.5 }, // -Y
    { r: [1, 0, 0],  u: [0, 1, 0], f: [0, 0, 1],  hr: w * 0.5, hu: h * 0.5, hf: d * 0.5 }, // +Z
    { r: [-1, 0, 0], u: [0, 1, 0], f: [0, 0, -1], hr: w * 0.5, hu: h * 0.5, hf: d * 0.5 }, // -Z
  ];

  if (b <= 1e-6 || segs === 0) {
    // Clean 24-vertex box with subtle edge curvature
    for (const face of faces) {
      const base = positions.length / 3;
      const { r, u, f, hr, hu, hf } = face;
      const corners = [
        [-1, -1, 0, 0],
        [ 1, -1, 1, 0],
        [ 1,  1, 1, 1],
        [-1,  1, 0, 1],
      ];
      for (const [sr, su, tu, tv] of corners) {
        positions.push(
          f[0] * hf + r[0] * hr * sr + u[0] * hu * su,
          f[1] * hf + r[1] * hr * sr + u[1] * hu * su,
          f[2] * hf + r[2] * hr * sr + u[2] * hu * su
        );
        normals.push(f[0], f[1], f[2]);
        uvs.push(tu, tv);
        attrs.push(0.65, 1.0, 0.0, 1.0);
      }
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return buildMeshData({
      positions, normals, uvs, attributes: attrs, indices, computeDerivatives: true,
    });
  }

  // Exact analytical rounded-box parameterization per face:
  // Grid indices 0..2*segs+1 along right and up:
  //   0..segs       -> negative bevel fillet (tan angle -PI/4 .. 0) at inner = -(h - b)
  //   segs..segs+1  -> flat interior face spanning -(h - b) .. +(h - b)
  //   segs+1..2s+1  -> positive bevel fillet (tan angle 0 .. +PI/4) at inner = +(h - b)
  const gridN = 2 * segs + 2;
  const tanTable = new Float64Array(gridN);
  const sideSign = new Float64Array(gridN);
  const isBevel = new Uint8Array(gridN);

  for (let i = 0; i <= segs; i++) {
    const frac = (segs - i) / segs; // 1 at outer seam, 0 at flat edge
    tanTable[i] = -Math.tan(frac * Math.PI * 0.25);
    sideSign[i] = -1;
    isBevel[i] = i < segs ? 1 : 0;
  }
  for (let i = segs + 1; i < gridN; i++) {
    const frac = (i - (segs + 1)) / segs; // 0 at flat edge, 1 at outer seam
    tanTable[i] = Math.tan(frac * Math.PI * 0.25);
    sideSign[i] = 1;
    isBevel[i] = i > segs + 1 ? 1 : 0;
  }

  for (const face of faces) {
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

        // Analytical outward fillet normal
        let nx = f[0] + r[0] * tr + u[0] * tu;
        let ny = f[1] + r[1] * tr + u[1] * tu;
        let nz = f[2] + r[2] * tr + u[2] * tu;
        const nLen = Math.hypot(nx, ny, nz);
        nx /= nLen; ny /= nLen; nz /= nLen;

        // Inner box point + bevel radius along normal
        const px = f[0] * ihf + r[0] * (sr * ihr) + u[0] * (su * ihu) + b * nx;
        const py = f[1] * ihf + r[1] * (sr * ihr) + u[1] * (su * ihu) + b * ny;
        const pz = f[2] * ihf + r[2] * (sr * ihr) + u[2] * (su * ihu) + b * nz;

        positions.push(px, py, pz);
        normals.push(nx, ny, nz);

        // Projected face-local metric UVs (no stretching across bevel)
        const localR = px * r[0] + py * r[1] + pz * r[2];
        const localU = px * u[0] + py * u[1] + pz * u[2];
        uvs.push((localR + hr) / Math.max(hr * 2, 1e-5), (localU + hu) / Math.max(hu * 2, 1e-5));

        // Analytical curvature highlight on fillets & 3-way corners
        const maxAxis = Math.max(Math.abs(nx), Math.abs(ny), Math.abs(nz));
        // Flat face: maxAxis = 1 -> 0; 45deg edge: 0.707 -> ~0.78; corner: 0.577 -> ~1.0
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

  return buildMeshData({
    positions,
    normals,
    uvs,
    attributes: attrs,
    indices,
    computeDerivatives: false, // exact analytical curvature & AO already computed cleanly!
  });
}

/**
 * UV sphere centered at origin with outward CCW winding, unit analytical normals,
 * and omitted degenerate pole triangles.
 */
export function sphere(r = 0.5, widthSegs = 32, heightSegs = 20) {
  assertPosNum(r, 'r', 'sphere(r, widthSegs, heightSegs)');
  assertPosNum(widthSegs, 'widthSegs', 'sphere');
  assertPosNum(heightSegs, 'heightSegs', 'sphere');
  const ws = Math.max(3, Math.round(widthSegs));
  const hs = Math.max(2, Math.round(heightSegs));
  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  for (let j = 0; j <= hs; j++) {
    const v = j / hs;
    const phi = v * Math.PI;
    const sinP = j === hs ? 0 : Math.sin(phi); // sin(PI) is not exactly 0: keep the pole one point
    const cosP = Math.cos(phi);

    for (let i = 0; i <= ws; i++) {
      const u = i / ws;
      const theta = ringAngle(i, ws);
      const nx = sinP * Math.sin(theta);
      const ny = cosP;
      const nz = sinP * Math.cos(theta);

      positions.push(r * nx, r * ny, r * nz);
      normals.push(nx, ny, nz);
      uvs.push(u, 1 - v);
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
      if (j > 0) {
        indices.push(v00, v11, v10);
      }
      if (j < hs - 1) {
        indices.push(v00, v01, v11);
      }
    }
  }

  return buildMeshData({
    positions, normals, uvs, attributes: attrs, indices, computeDerivatives: false,
  });
}

/**
 * Cylinder / frustum / cone along Y axis centered at origin, with optional beveled rims.
 */
export function cylinder(rTop = 0.5, rBot = 0.5, h = 1, segs = 32, bevel = 0) {
  assertNonNegNum(rTop, 'rTop', 'cylinder(rTop, rBot, h, segs, bevel)');
  assertNonNegNum(rBot, 'rBot', 'cylinder(rTop, rBot, h, segs, bevel)');
  if (rTop <= 0 && rBot <= 0) {
    throw new RangeError('cylinder: at least one of rTop or rBot must be > 0');
  }
  assertPosNum(h, 'h', 'cylinder(rTop, rBot, h, segs, bevel)');
  assertPosNum(segs, 'segs', 'cylinder');
  assertNonNegNum(bevel, 'bevel', 'cylinder');
  const s = Math.max(3, Math.round(segs));
  const halfH = h * 0.5;
  const maxBevel = Math.min(halfH * 0.45, Math.max(rTop, rBot) * 0.45);
  const b = Math.min(Math.max(0, bevel), maxBevel);
  const beveled = b > 1e-6 && rBot > b && rTop > b;

  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  // Build the profile rings, bottom to top
  const flat = 1e-6 * Math.max(rTop, rBot); // a radius this small is a point, at any scale
  const dr = rBot - rTop;
  const slopeLen = Math.hypot(dr, h) || 1;
  const sideNr = h / slopeLen;
  const sideNy = dr / slopeLen;

  const pushRing = (rad, y, nr, ny, vCoord, curv) => {
    const start = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const u = i / s;
      const theta = ringAngle(i, s);
      const st = Math.sin(theta);
      const ct = Math.cos(theta);
      positions.push(rad * st, y, rad * ct);
      normals.push(nr * st, ny, nr * ct);
      uvs.push(u, vCoord);
      attrs.push(curv, 1.0, 0.0, 1.0);
    }
    return start;
  };

  const stitchRings = (rA, rB, radA = Infinity, radB = Infinity) => {
    for (let i = 0; i < s; i++) {
      const a0 = rA + i, a1 = a0 + 1;
      const b0 = rB + i, b1 = b0 + 1;
      // a is lower y, b is higher y: (+theta) x (+y) = outward
      if (radA > flat) indices.push(a0, a1, b1);
      if (radB > flat) indices.push(a0, b1, b0);
    }
  };

  if (beveled) {
    // Beveled cylinder: bottom cap -> 2-step bottom bevel -> side -> 2-step top bevel -> top cap
    const bSegs = 2;
    const prevList = [];
    // Bottom bevel from (rBot - b, -halfH) curving to (rBot, -halfH + b)
    for (let k = 0; k <= bSegs; k++) {
      const a = (k / bSegs) * Math.PI * 0.5; // 0 = -Y, PI/2 = radial
      const rad = (rBot - b) + b * Math.sin(a);
      const y = (-halfH + b) - b * Math.cos(a);
      const nr = Math.sin(a);
      const ny = -Math.cos(a);
      const curv = k === 0 ? 0.15 : 0.78;
      prevList.push(pushRing(rad, y, nr, ny, (y + halfH) / Math.max(h, 1e-5), curv));
    }
    // Top bevel from (rTop, +halfH - b) curving to (rTop - b, +halfH)
    for (let k = 0; k <= bSegs; k++) {
      const a = (k / bSegs) * Math.PI * 0.5; // 0 = radial, PI/2 = +Y
      const rad = (rTop - b) + b * Math.cos(a);
      const y = (halfH - b) + b * Math.sin(a);
      const nr = Math.cos(a);
      const ny = Math.sin(a);
      const curv = k === bSegs ? 0.15 : 0.78;
      prevList.push(pushRing(rad, y, nr, ny, (y + halfH) / Math.max(h, 1e-5), curv));
    }
    for (let k = 0; k < prevList.length - 1; k++) {
      stitchRings(prevList[k], prevList[k + 1]);
    }
  } else {
    const r0 = pushRing(rBot, -halfH, sideNr, sideNy, 0, 0.25);
    const r1 = pushRing(rTop, halfH, sideNr, sideNy, 1, 0.25);
    stitchRings(r0, r1, rBot, rTop);
  }

  // Bottom cap (-Y)
  const capBotR = beveled ? rBot - b : rBot;
  if (capBotR > flat) {
    const cIdx = positions.length / 3;
    positions.push(0, -halfH, 0);
    normals.push(0, -1, 0);
    uvs.push(0.5, 0.5);
    attrs.push(0.0, 1.0, 0.0, 1.0);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const theta = ringAngle(i, s);
      const st = Math.sin(theta), ct = Math.cos(theta);
      positions.push(capBotR * st, -halfH, capBotR * ct);
      normals.push(0, -1, 0);
      uvs.push(0.5 + 0.5 * st, 0.5 + 0.5 * ct);
      attrs.push(beveled ? 0.2 : 0.65, 1.0, 0.0, 1.0);
    }
    for (let i = 0; i < s; i++) {
      indices.push(cIdx, rimStart + i + 1, rimStart + i);
    }
  }

  // Top cap (+Y)
  const capTopR = beveled ? rTop - b : rTop;
  if (capTopR > flat) {
    const cIdx = positions.length / 3;
    positions.push(0, halfH, 0);
    normals.push(0, 1, 0);
    uvs.push(0.5, 0.5);
    attrs.push(0.0, 1.0, 0.0, 1.0);
    const rimStart = positions.length / 3;
    for (let i = 0; i <= s; i++) {
      const theta = ringAngle(i, s);
      const st = Math.sin(theta), ct = Math.cos(theta);
      positions.push(capTopR * st, halfH, capTopR * ct);
      normals.push(0, 1, 0);
      uvs.push(0.5 + 0.5 * st, 0.5 - 0.5 * ct);
      attrs.push(beveled ? 0.2 : 0.65, 1.0, 0.0, 1.0);
    }
    for (let i = 0; i < s; i++) {
      indices.push(cIdx, rimStart + i, rimStart + i + 1);
    }
  }

  return buildMeshData({
    positions, normals, uvs, attributes: attrs, indices, computeDerivatives: false,
  });
}

/**
 * Torus in the XZ plane (axis along Y) with exact analytical curvature & inner-ring cavity AO.
 */
export function torus(majorR = 0.5, minorR = 0.15, majorSegs = 40, minorSegs = 20) {
  assertPosNum(majorR, 'majorR', 'torus(majorR, minorR, majorSegs, minorSegs)');
  assertPosNum(minorR, 'minorR', 'torus(majorR, minorR, majorSegs, minorSegs)');
  assertPosNum(majorSegs, 'majorSegs', 'torus');
  assertPosNum(minorSegs, 'minorSegs', 'torus');
  const ms = Math.max(3, Math.round(majorSegs));
  const ns = Math.max(3, Math.round(minorSegs));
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
      uvs.push(u, v);

      // Outer rim (ct = +1) is doubly convex; inner hole (ct = -1) is saddle-concave with subtle AO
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

  return buildMeshData({
    positions, normals, uvs, attributes: attrs, indices, computeDerivatives: false,
  });
}

/**
 * Horizontal XZ plane centered at origin facing +Y.
 */
export function plane(w = 1, d = 1, segX = 1, segZ = 1) {
  assertPosNum(w, 'w', 'plane(w, d, segX, segZ)');
  assertPosNum(d, 'd', 'plane(w, d, segX, segZ)');
  assertPosNum(segX, 'segX', 'plane');
  assertPosNum(segZ, 'segZ', 'plane');
  const sx = Math.max(1, Math.round(segX));
  const sz = Math.max(1, Math.round(segZ));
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
      uvs.push(u, v);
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
      // (+Z) x (+X) = +Y
      indices.push(v00, v01, v11, v00, v11, v10);
    }
  }

  return buildMeshData({
    positions, normals, uvs, attributes: attrs, indices, computeDerivatives: false,
  });
}
