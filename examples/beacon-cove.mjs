// Showcase 1: "Beacon Cove" — Zero-Asset Windswept Coastal World
// + Live 4-Layer Non-Destructive IR Bridge Edit, World-Pinned Brass Lantern,
//   Player Anchor Reprojection, Eroded 129x129 Terrain, Living Gerstner Ocean,
//   Refractive Fresnel Lighthouse, Bobbing Lofted Skiff & 25,000 GPU-Culled Grass Blades.

import {
  createScene,
  defineMaterial,
  geom,
  constrain,
  createIR,
  hashIR,
  evaluateIR,
  planPatch,
  applyPatch,
  undoPatch,
  saveEntityAnchor,
  restoreEntityAnchor,
  erodeHeightfieldWasm,
  poissonScatterWasm,
  loadTerrainWasm,
  loadSpatialWasm,
  packCompactScatter,
  sampleOceanState,
  createPRNG,
  eulerToQuat,
  mat4,
  vec3,
} from '../src/index.mjs';
import { ENVIRONMENT_PRESETS } from '../src/core/index.mjs';
import { tree3D, grassClump } from './beacon-cove-foliage.mjs';

const TERRAIN_SIDE = 129;
const WORLD_SIZE = 112.0;
const HALF_WORLD = WORLD_SIZE * 0.5;

// ============================================================================
// 1. Deterministic Coastal Topography + Hydraulic/Thermal Erosion (129x129)
// ============================================================================
function hash2(ix, iz) {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function vnoise2(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm2(x, z, octaves = 5) {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += vnoise2(x * freq + i * 17.3, z * freq - i * 11.7) * amp;
    norm += amp;
    freq *= 2.04;
    amp *= 0.5;
  }
  return sum / norm;
}

function ridged2(x, z, octaves = 4) {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    const n = 1.0 - Math.abs(vnoise2(x * freq - i * 9.1, z * freq + i * 13.4) * 2.0 - 1.0);
    sum += n * n * amp;
    norm += amp;
    freq *= 2.08;
    amp *= 0.5;
  }
  return sum / norm;
}

function smoothstep(e0, e1, x) {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(1e-6, e1 - e0)));
  return t * t * (3 - 2 * t);
}

function gauss2(x, z, cx, cz, rx, rz) {
  const dx = (x - cx) / rx;
  const dz = (z - cz) / rz;
  return Math.exp(-(dx * dx + dz * dz));
}

function generateRawCoastalHeightfield() {
  const n = TERRAIN_SIDE * TERRAIN_SIDE;
  const hf = new Float32Array(n);
  const step = WORLD_SIZE / (TERRAIN_SIDE - 1);

  for (let iz = 0; iz < TERRAIN_SIDE; iz++) {
    const z = iz * step - HALF_WORLD;
    for (let ix = 0; ix < TERRAIN_SIDE; ix++) {
      const x = ix * step - HALF_WORLD;

      // Deep ocean seabed baseline (-5.6m offshore)
      let h = -5.6;

      // 1. Broad shallow submerged turquoise reef shelf across foreground cove (-0.4m .. -1.85m!)
      const reefShelf = gauss2(x, z, 2.0, 12.0, 26.0, 20.0);
      h += reefShelf * 4.55;

      // 2. Western wooded headland & sandy cove peninsula
      const westMass = gauss2(x, z, -20.5, -4.5, 16.5, 17.5);
      const westLanding = gauss2(x, z, -9.8, 1.8, 6.2, 6.8);
      const westRidge = gauss2(x, z, -27.0, -13.5, 12.0, 11.0);
      h += westMass * 11.4 + westLanding * 4.6 + westRidge * 5.2;

      // 3. Eastern steep lighthouse cliff headland + keeper's terrace
      const eastCliff = gauss2(x, z, 17.8, -7.2, 11.8, 12.2);
      const eastRidge = gauss2(x, z, 11.5, -1.8, 8.2, 8.8);
      const eastSpur = gauss2(x, z, 24.0, -14.0, 9.5, 8.5);
      h += eastCliff * 15.8 + eastRidge * 6.4 + eastSpur * 5.8;

      // 4. Distant dramatic basalt sea stack & southeast reef rocks
      const seaStack = gauss2(x, z, -24.5, -31.0, 5.2, 4.8);
      const seReef = gauss2(x, z, 24.5, 14.5, 6.8, 5.4);
      const northIslet = gauss2(x, z, 2.5, -30.0, 9.5, 6.5);
      h += seaStack * 14.2 + seReef * 4.9 + northIslet * 7.8;

      // 5. Carve clean tidal cove inlet between west & east bridge landings (x ~ 0, z ~ -12..+18)
      const channelCurve = Math.sin(z * 0.085) * 1.4;
      const distChan = (x - channelCurve) / 5.4;
      const chanLength = smoothstep(-26.0, -12.0, z) * (1.0 - smoothstep(14.0, 28.0, z));
      const chanCut = Math.exp(-distChan * distChan) * chanLength;
      h -= chanCut * 6.8;

      // Carve foreground crescent sandy bay on the west-south beach so turquoise surf wraps in
      const southBay = gauss2(x, z, -5.5, 15.5, 11.5, 8.5);
      h -= southBay * 2.1;

      // 6. Geological strata ridges, cliff crags & coastal micro-relief
      const macroNoise = (fbm2(x * 0.048, z * 0.048, 5) - 0.5) * 3.1;
      const crags = (ridged2(x * 0.095, z * 0.095, 4) - 0.4) * 2.3;
      const landMask = smoothstep(-2.4, 2.2, h);
      h += (macroNoise * 0.72 + crags * 0.58) * (0.35 + 0.65 * landMask);

      // Subtle rocky strata terracing on steep lighthouse headland
      if (h > 4.2 && x > 6.0) {
        const terrace = Math.sin(h * 1.65) * 0.28;
        h += terrace * smoothstep(4.2, 7.5, h);
      }

      // Smooth outer ocean drop-off near map perimeter so ocean horizon is clean
      const edgeR = Math.hypot(x, z) / (HALF_WORLD * 0.96);
      if (edgeR > 0.72) {
        const drop = smoothstep(0.72, 1.0, edgeR);
        h = h * (1.0 - drop) + (-5.5) * drop;
      }

      hf[iz * TERRAIN_SIDE + ix] = h;
    }
  }
  return hf;
}

function gradeFoundationPads(height) {
  const step = WORLD_SIZE / (TERRAIN_SIDE - 1);
  // Subtle post-erosion architectural grading for exact abutment, cottage & lighthouse seating
  const pads = [
    { cx: -7.2, cz: 1.5, rIn: 2.3, rOut: 5.2, targetY: 3.35 },   // West bridge abutment landing
    { cx: 7.2, cz: 1.5, rIn: 2.3, rOut: 5.2, targetY: 3.35 },    // East bridge abutment landing
    { cx: 5.4, cz: -0.42, rIn: 1.0, rOut: 3.2, targetY: 3.35 },  // Pinned lantern terrace
    { cx: 17.5, cz: -7.5, rIn: 3.4, rOut: 6.4, targetY: 11.35 }, // Lighthouse headland plinth
    { cx: 11.6, cz: -10.4, rIn: 2.6, rOut: 5.4, targetY: 8.65 }, // Keeper's stone cottage pad
  ];

  for (let iz = 0; iz < TERRAIN_SIDE; iz++) {
    const z = iz * step - HALF_WORLD;
    for (let ix = 0; ix < TERRAIN_SIDE; ix++) {
      const x = ix * step - HALF_WORLD;
      const idx = iz * TERRAIN_SIDE + ix;
      let h = height[idx];

      // Guarantee bridge span tidal channel stays clear underneath (x in [-4.5, 4.5], z in [-2, 6])
      const chD = Math.hypot(x / 4.2, (z - 1.8) / 4.5);
      if (chD < 1.35) {
        const w = 1.0 - smoothstep(0.55, 1.35, chD);
        h = Math.min(h, h * (1 - w) + (-1.55) * w);
      }

      for (const pad of pads) {
        const d = Math.hypot(x - pad.cx, z - pad.cz);
        if (d < pad.rOut) {
          const w = 1.0 - smoothstep(pad.rIn, pad.rOut, d);
          h = h * (1.0 - w) + pad.targetY * w;
        }
      }
      height[idx] = h;
    }
  }
}

function sampleHeightBilinear(height, x, z) {
  const maxIdx = TERRAIN_SIDE - 1;
  const u = Math.max(0, Math.min(1, x / WORLD_SIZE + 0.5)) * maxIdx;
  const v = Math.max(0, Math.min(1, z / WORLD_SIZE + 0.5)) * maxIdx;
  const x0 = Math.min(TERRAIN_SIDE - 2, Math.floor(u));
  const z0 = Math.min(TERRAIN_SIDE - 2, Math.floor(v));
  const fx = u - x0;
  const fz = v - z0;
  const r0 = z0 * TERRAIN_SIDE + x0;
  const r1 = r0 + TERRAIN_SIDE;
  const h0 = height[r0] + (height[r0 + 1] - height[r0]) * fx;
  const h1 = height[r1] + (height[r1 + 1] - height[r1]) * fx;
  return h0 + (h1 - h0) * fz;
}

function sampleSlope(height, x, z) {
  const eps = 0.85;
  const hx = (sampleHeightBilinear(height, x + eps, z) - sampleHeightBilinear(height, x - eps, z)) / (2 * eps);
  const hz = (sampleHeightBilinear(height, x, z + eps) - sampleHeightBilinear(height, x, z - eps)) / (2 * eps);
  return Math.hypot(hx, hz);
}

// Build a sculpted golden sandy beach & submerged cove shoal strip so turquoise water refracts bright sand!
function buildSandyBeachMesh(height) {
  const segX = 46;
  const segZ = 34;
  const xMin = -22.0, xMax = 14.0;
  const zMin = 4.0, zMax = 26.0;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let iz = 0; iz <= segZ; iz++) {
    const vz = iz / segZ;
    const z = zMin + vz * (zMax - zMin);
    for (let ix = 0; ix <= segX; ix++) {
      const ux = ix / segX;
      const x = xMin + ux * (xMax - xMin);
      const baseY = sampleHeightBilinear(height, x, z);
      // Rise cleanly slightly above terrain ONLY inside the shallow sandy cove pocket (h in -2.2..+1.35)
      // and tuck gracefully underneath basalt cliffs outside the pocket so there are zero hard edges!
      const pocketMask = gauss2(x, z, -4.5, 14.5, 13.5, 8.2);
      const elevMask = (1.0 - smoothstep(0.95, 1.95, baseY)) * smoothstep(-3.2, -1.8, baseY);
      const lift = (pocketMask * elevMask) * 0.24 - 0.16;
      positions.push(x, baseY + lift, z);
      uvs.push(ux * 9.0, vz * 7.0);
    }
  }

  const stride = segX + 1;
  for (let iz = 0; iz < segZ; iz++) {
    for (let ix = 0; ix < segX; ix++) {
      const v00 = iz * stride + ix;
      const v10 = v00 + 1;
      const v01 = v00 + stride;
      const v11 = v01 + 1;
      indices.push(v00, v01, v11, v00, v11, v10);
    }
  }
  return geom.raw({ positions, uvs, indices, computeDerivatives: true });
}

/**
 * Build a circular, radially graded ocean mesh extending to r = 640m so the horizon
 * melts seamlessly into atmospheric sunset haze with zero hard plane cutoff, while
 * keeping dense ~1.4m vertex spacing across the foreground cove for crisp Gerstner waves.
 */
function buildHorizonOceanMesh(outerRadius = 640, innerRadius = 78, innerRings = 42, outerRings = 22, angularSegs = 96) {
  const totalRings = innerRings + outerRings;
  const radii = new Float32Array(totalRings);
  for (let i = 0; i < innerRings; i++) {
    const t = (i + 1) / innerRings;
    radii[i] = innerRadius * Math.pow(t, 1.18);
  }
  for (let i = 0; i < outerRings; i++) {
    const t = (i + 1) / outerRings;
    radii[innerRings + i] = innerRadius + (outerRadius - innerRadius) * Math.pow(t, 2.25);
  }

  const vCount = 1 + totalRings * angularSegs;
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);

  positions[0] = 0; positions[1] = 0; positions[2] = 0;
  normals[0] = 0; normals[1] = 1; normals[2] = 0;
  uvs[0] = 0.5; uvs[1] = 0.5;

  const invDiam = 1 / (outerRadius * 2);
  let vIdx = 1;
  for (let r = 0; r < totalRings; r++) {
    const rad = radii[r];
    for (let s = 0; s < angularSegs; s++) {
      const a = (s / angularSegs) * Math.PI * 2;
      const x = Math.cos(a) * rad;
      const z = Math.sin(a) * rad;
      positions[vIdx * 3] = x;
      positions[vIdx * 3 + 1] = 0;
      positions[vIdx * 3 + 2] = z;
      normals[vIdx * 3] = 0;
      normals[vIdx * 3 + 1] = 1;
      normals[vIdx * 3 + 2] = 0;
      uvs[vIdx * 2] = x * invDiam + 0.5;
      uvs[vIdx * 2 + 1] = z * invDiam + 0.5;
      vIdx++;
    }
  }

  const triCount = angularSegs + (totalRings - 1) * angularSegs * 2;
  const indices = new Uint32Array(triCount * 3);
  let iOff = 0;

  // Inner fan (CCW facing +Y)
  for (let s = 0; s < angularSegs; s++) {
    const sNext = (s + 1) % angularSegs;
    indices[iOff++] = 0;
    indices[iOff++] = 1 + sNext;
    indices[iOff++] = 1 + s;
  }

  // Concentric rings (CCW facing +Y)
  for (let r = 0; r < totalRings - 1; r++) {
    const row0 = 1 + r * angularSegs;
    const row1 = row0 + angularSegs;
    for (let s = 0; s < angularSegs; s++) {
      const sNext = (s + 1) % angularSegs;
      const a0 = row0 + s;
      const a1 = row0 + sNext;
      const b0 = row1 + s;
      const b1 = row1 + sNext;
      indices[iOff++] = a0; indices[iOff++] = b1; indices[iOff++] = b0;
      indices[iOff++] = a0; indices[iOff++] = a1; indices[iOff++] = b1;
    }
  }

  return geom.raw({ positions, normals, uvs, indices, computeDerivatives: false });
}

/**
 * Build a sculptural windswept coastal pine archetype:
 * Keeps `geom.tree3D`'s curved flared trunk & multi-order branches, then sculpts lush,
 * layered 3D bumpy needle-bough cushions + compact bristling 3D needle sprigs at every
 * branch tip (eliminating flat card silhouettes while preserving rich cavityAO & wind sway).
 */
function buildCoastalPineArchetype({ seed = 101, height = 7.4, trunkRadius = 0.24, spread = 2.8, windLean = [0.28, 0.12] } = {}) {
  const base = tree3D({ seed, height, trunkRadius, spread, windLean, style: 'coastal_pine' });
  const rng = createPRNG(seed * 31 + 17);
  const wx = windLean[0] ?? 0;
  const wz = windLean[1] ?? 0;

  // Recover exact branch-tip cluster anchors from base.canopyMesh (7 fronds x 7 verts = 49 verts/cluster)
  const srcPos = base.canopyMesh.positions;
  const clusterCount = Math.floor(base.canopyMesh.vertexCount / 49);
  const anchors = [];
  for (let c = 0; c < clusterCount; c++) {
    let ax = 0, ay = 0, az = 0;
    for (let f = 0; f < 7; f++) {
      const vi = (c * 49 + f * 7) * 3;
      ax += srcPos[vi];
      ay += srcPos[vi + 1];
      az += srcPos[vi + 2];
    }
    ax /= 7; ay /= 7; az /= 7;
    const isApex = c >= clusterCount - 2;
    anchors.push({
      pos: [ax, ay, az],
      rx: spread * (isApex ? 0.34 : 0.27) * rng.range(0.84, 1.18),
      ry: spread * (isApex ? 0.16 : 0.13) * rng.range(0.82, 1.16),
      rz: spread * (isApex ? 0.32 : 0.26) * rng.range(0.84, 1.18),
    });
  }

  // Crown centroid for volumetric foliage normals & interior-to-exterior cavityAO
  let ccx = 0, ccy = 0, ccz = 0;
  for (const a of anchors) { ccx += a.pos[0]; ccy += a.pos[1]; ccz += a.pos[2]; }
  const invC = 1 / Math.max(1, anchors.length);
  ccx *= invC; ccy *= invC; ccz *= invC;
  let crownRad = 1.0;
  for (const a of anchors) {
    const d = Math.hypot(a.pos[0] - ccx, a.pos[1] - ccy, a.pos[2] - ccz) + a.rx;
    if (d > crownRad) crownRad = d;
  }

  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  // Helper: append one bumpy, organically ridged 3D pine-needle cushion lobe (watertight UV ellipsoid)
  const appendNeedleLobe = (cx, cy, cz, rx, ry, rz, yaw, phase) => {
    const segU = 9;
    const segV = 5;
    const baseVert = positions.length / 3;
    const cosY = Math.cos(yaw), sinY = Math.sin(yaw);

    for (let iv = 0; iv <= segV; iv++) {
      const vFrac = iv / segV;
      const phi = vFrac * Math.PI; // 0 = top pole (+Y), PI = bottom pole (-Y)
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);

      for (let iu = 0; iu <= segU; iu++) {
        const uFrac = iu / segU;
        const theta = uFrac * Math.PI * 2;
        const cosT = Math.cos(theta);
        const sinT = Math.sin(theta);

        // Multi-frequency organic pine-tuft bumpiness so every cushion looks craggy & hand-sculpted
        const tuftA = Math.sin(theta * 3.0 + phase) * Math.cos(phi * 2.5 - phase * 0.7);
        const tuftB = Math.sin(theta * 5.0 - phi * 3.0 + phase * 1.9);
        const bump = 1.0 + (0.20 * tuftA + 0.11 * tuftB) * sinP;
        // Slightly fuller domed upper crown, gently tucked shaded underside
        const yShape = cosP >= 0 ? Math.pow(cosP, 0.88) : -Math.pow(-cosP, 1.18) * 0.82;
        // Subtle wind-swept downwind extension
        const lx0 = sinP * cosT * rx * bump;
        const ly0 = yShape * ry * (0.94 + 0.14 * tuftA);
        const lz0 = sinP * sinT * rz * bump;

        const lx = lx0 * cosY - lz0 * sinY + wx * Math.max(0, ly0) * 0.55;
        const lz = lx0 * sinY + lz0 * cosY + wz * Math.max(0, ly0) * 0.55;
        const vx = cx + lx;
        const vy = cy + ly0;
        const vz = cz + lz;

        positions.push(vx, vy, vz);
        uvs.push(uFrac * 2.0, vFrac * 1.5);

        // Volumetric crown-blended normal (blends local lobe dome + crown shell + sky bias)
        const lnx = lx / Math.max(rx * rx, 0.01);
        const lny = ly0 / Math.max(ry * ry, 0.01);
        const lnz = lz / Math.max(rz * rz, 0.01);
        const lLen = Math.hypot(lnx, lny, lnz) || 1;
        const cdx = vx - ccx, cdy = (vy - ccy) * 1.25, cdz = vz - ccz;
        const cDist = Math.hypot(cdx, cdy, cdz) || 1;
        let nx = (lnx / lLen) * 0.48 + (cdx / cDist) * 0.52;
        let ny = (lny / lLen) * 0.48 + (cdy / cDist) * 0.52 + 0.16;
        let nz = (lnz / lLen) * 0.48 + (cdz / cDist) * 0.52;
        const nLen = Math.hypot(nx, ny, nz) || 1;
        normals.push(nx / nLen, ny / nLen, nz / nLen);

        // Rich interior-to-exterior cavityAO (deep shaded undersides 0.16 -> sunlit upper ridges 0.98)
        const radNorm = Math.min(1.15, cDist / crownRad);
        const upBias = Math.max(0, Math.min(1, cosP * 0.5 + 0.5));
        const cavityAO = Math.max(0.16, Math.min(0.98, 0.16 + 0.42 * radNorm + 0.34 * upBias + 0.12 * Math.max(0, tuftA)));
        const curvature = Math.max(0.12, Math.min(0.88, 0.22 + 0.38 * Math.max(0, tuftA + tuftB * 0.5) + 0.24 * upBias));
        const hFrac = Math.max(0, Math.min(1, vy / Math.max(height, 1)));
        const wind = Math.max(0.20, Math.min(0.86, 0.24 + 0.36 * hFrac + 0.24 * radNorm));
        const thickness = Math.max(0.28, Math.min(0.55, 0.50 - 0.18 * upBias));
        attrs.push(curvature, cavityAO, wind, thickness);
      }
    }

    const stride = segU + 1;
    for (let iv = 0; iv < segV; iv++) {
      const r0 = baseVert + iv * stride;
      const r1 = r0 + stride;
      for (let iu = 0; iu < segU; iu++) {
        const a0 = r0 + iu, a1 = a0 + 1;
        const b0 = r1 + iu, b1 = b0 + 1;
        // Winding verified: phi goes +Y -> -Y, theta goes +X -> +Z (CW from +Y) -> (a0, a1, b1), (a0, b1, b0) faces OUTWARD!
        indices.push(a0, a1, b1, a0, b1, b0);
      }
    }
  };

  // Helper: append compact 3D V-folded needle sprig tuft breaking up the outer rim silhouette
  const appendNeedleSprig = (ox, oy, oz, yaw, pitch, len, wid) => {
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const fx = cy * cp, fy = sp, fz = sy * cp;
    const rx = -sy, ry = 0, rz = cy;
    const ux = fy * rz - fz * ry;
    const uy = fz * rx - fx * rz;
    const uz = fx * ry - fy * rx;
    const vLift = wid * 0.28;

    const baseV = positions.length / 3;
    const local = [
      [0,          0,          0,          0.5, 0.0, 0.0],
      [len * 0.48, -wid * 0.5, vLift,      0.0, 0.5, 0.55],
      [len * 0.45,  0,        -vLift * 0.4, 0.5, 0.48, 0.45],
      [len * 0.48,  wid * 0.5, vLift,      1.0, 0.5, 0.55],
      [len,         0,         len * 0.12, 0.5, 1.0, 1.0],
    ];
    for (let k = 0; k < local.length; k++) {
      const [lf, lr, lu, tu, tv, tip] = local[k];
      const vx = ox + fx * lf + rx * lr + ux * lu;
      const vy = oy + fy * lf + ry * lr + uy * lu;
      const vz = oz + fz * lf + rz * lr + uz * lu;
      positions.push(vx, vy, vz);
      uvs.push(tu, tv);

      const cdx = vx - ccx, cdy = (vy - ccy) * 1.2, cdz = vz - ccz;
      const cDist = Math.hypot(cdx, cdy, cdz) || 1;
      let nx = ux * 0.35 + (cdx / cDist) * 0.65;
      let ny = uy * 0.35 + (cdy / cDist) * 0.65 + 0.18;
      let nz = uz * 0.35 + (cdz / cDist) * 0.65;
      const nl = Math.hypot(nx, ny, nz) || 1;
      normals.push(nx / nl, ny / nl, nz / nl);

      const radNorm = Math.min(1.15, cDist / crownRad);
      const cavityAO = Math.max(0.28, Math.min(1.0, 0.32 + 0.44 * radNorm + 0.24 * tip));
      const hFrac = Math.max(0, Math.min(1, vy / Math.max(height, 1)));
      const wind = Math.max(0.32, Math.min(0.95, 0.32 + 0.34 * hFrac + 0.28 * tip));
      attrs.push(0.35 + 0.55 * tip, cavityAO, wind, 0.38 - 0.14 * tip);
    }
    indices.push(
      baseV + 0, baseV + 1, baseV + 2,
      baseV + 0, baseV + 2, baseV + 3,
      baseV + 1, baseV + 4, baseV + 2,
      baseV + 2, baseV + 4, baseV + 3
    );
  };

  // Sculpt 2-3 nested bumpy 3D cushions + 5 bristling rim needle sprigs at every branch tip
  for (let i = 0; i < anchors.length; i++) {
    const a = anchors[i];
    const [ax, ay, az] = a.pos;

    // Primary wind-sculpted bough cushion
    appendNeedleLobe(
      ax + wx * a.rx * 0.18,
      ay + a.ry * 0.25,
      az + wz * a.rz * 0.18,
      a.rx,
      a.ry,
      a.rz,
      rng.range(0, Math.PI * 2),
      rng.range(0, Math.PI * 2)
    );

    // 2 asymmetric overlapping sub-pads for rich multi-tiered Monterey pine silhouettes
    for (let sub = 0; sub < 2; sub++) {
      const ang = (sub * Math.PI) + rng.range(-0.75, 0.75) + i * 1.1;
      const dist = a.rx * rng.range(0.45, 0.78);
      const sx = ax + Math.cos(ang) * dist + wx * a.rx * 0.22;
      const sy = ay + a.ry * rng.range(-0.18, 0.42);
      const sz = az + Math.sin(ang) * dist + wz * a.rz * 0.22;
      const sc = rng.range(0.58, 0.84);
      appendNeedleLobe(sx, sy, sz, a.rx * sc, a.ry * sc * 0.95, a.rz * sc, ang, rng.range(0, Math.PI * 2));
    }

    // 5 small 3D bristling needle sprig shoots around the outer perimeter
    for (let sp = 0; sp < 5; sp++) {
      const ang = (sp / 5) * Math.PI * 2 + rng.range(-0.35, 0.35);
      const rimR = a.rx * rng.range(0.55, 0.88);
      const ox = ax + Math.cos(ang) * rimR;
      const oy = ay + a.ry * rng.range(-0.1, 0.45);
      const oz = az + Math.sin(ang) * rimR;
      appendNeedleSprig(
        ox, oy, oz,
        ang + rng.range(-0.25, 0.25),
        rng.range(0.05, 0.46),
        rng.range(0.28, 0.48),
        rng.range(0.11, 0.18)
      );
    }
  }

  const canopyMesh = geom.raw({
    positions,
    normals,
    uvs,
    attributes: attrs,
    indices,
    computeDerivatives: false,
  });

  return {
    trunkMesh: base.trunkMesh,
    canopyMesh,
    combinedBounds: base.combinedBounds,
  };
}

// ============================================================================
// 2. Architectural & Marine Procedural Geometry Builders
// ============================================================================

/**
 * Build weathered arched timber bridge parts directly from the solved `spanFrame`
 * (local space: +Z along bridge span, +X across bridge width, +Y up from deck centerline).
 */
function buildBridgeMeshes(spanFrame, archHeight = 0.92, plankCount = 30) {
  const len = spanFrame.length;
  const width = spanFrame.width;
  const halfL = len * 0.5;
  const halfW = width * 0.5;
  const deckT = spanFrame.thickness;

  // Parabolic camber arch curve along Z in [-halfL, +halfL]
  const archY = (z) => {
    const u = z / Math.max(halfL, 1e-4); // -1..+1
    return archHeight * Math.max(0, 1 - u * u);
  };

  // A. Individual beveled timber deck planks + cross sleepers + twin arched stringer beams
  const timberParts = [];
  const rng = createPRNG(2026);
  const plankPitch = len / plankCount;
  const plankDepth = plankPitch * 0.86;
  const plankThick = 0.11;

  for (let i = 0; i < plankCount; i++) {
    const z = -halfL + (i + 0.5) * plankPitch;
    const y = archY(z) + deckT * 0.5 - plankThick * 0.45 + rng.range(-0.008, 0.008);
    const slope = -2 * archHeight * (z / (halfL * halfL));
    const pitchAngle = -Math.atan(slope);
    const wJitter = width + rng.range(-0.04, 0.04);
    const plank = geom.bevelBox(wJitter, plankThick, plankDepth, 0.016, 1);
    const m = mat4.fromTRS([0, y, z], [pitchAngle, rng.range(-0.008, 0.008), rng.range(-0.005, 0.005)], [1, 1, 1]);
    timberParts.push(geom.transformMesh(plank, m));
  }

  // Twin arched longitudinal stringer beams (loftSpline rectangular beam cross-sections!)
  const beamXOffsets = [-halfW * 0.72, 0, halfW * 0.72];
  for (const bx of beamXOffsets) {
    const rings = [];
    const bw = 0.14;
    const bh = 0.24;
    const segs = 18;
    for (let s = 0; s <= segs; s++) {
      const z = -halfL + (s / segs) * len;
      const topY = archY(z) + deckT * 0.5 - plankThick;
      const botY = topY - bh - (1 - Math.abs(z / halfL)) * 0.12;
      rings.push([
        [bx - bw, botY, z],
        [bx + bw, botY, z],
        [bx + bw, topY, z],
        [bx - bw, topY, z],
      ]);
    }
    timberParts.push(geom.loftSpline(rings, { closed: false, capStart: true, capEnd: true }));
  }

  // Heavy curb rails along left/right edges of deck
  for (const side of [-1, 1]) {
    const cx = side * (halfW - 0.10);
    const rings = [];
    for (let s = 0; s <= 18; s++) {
      const z = -halfL + (s / 18) * len;
      const y0 = archY(z) + deckT * 0.5;
      rings.push([
        [cx - 0.075, y0 - 0.02, z],
        [cx + 0.075, y0 - 0.02, z],
        [cx + 0.065, y0 + 0.11, z],
        [cx - 0.065, y0 + 0.11, z],
      ]);
    }
    timberParts.push(geom.loftSpline(rings, { closed: false, capStart: true, capEnd: true }));
  }

  // Diagonal under-deck timber knee braces seated into the stone abutments
  for (const endSign of [-1, 1]) {
    for (const side of [-1, 1]) {
      const zA = endSign * (halfL - 0.35);
      const yA = -1.65;
      const zB = endSign * (halfL - 3.6);
      const yB = archY(zB) + deckT * 0.5 - 0.28;
      const bx = side * (halfW * 0.72);
      const brace = geom.tubeSpline([[bx, yA, zA], [bx, yB, zB]], 0.12, { radialSegs: 6, capEnds: true });
      timberParts.push(brace);
    }
  }

  // Timber railing posts + chamfered caps along both bridge sides
  const postCount = 7;
  const postHeight = 1.08;
  const postPositionsLeft = [];
  const postPositionsRight = [];
  const postMesh = geom.bevelBox(0.14, postHeight, 0.14, 0.018, 1);
  const capMesh = geom.bevelBox(0.19, 0.07, 0.19, 0.015, 1);

  for (let p = 0; p < postCount; p++) {
    const t = p / (postCount - 1);
    const z = -halfL + 0.35 + t * (len - 0.7);
    const baseY = archY(z) + deckT * 0.5;
    for (const side of [-1, 1]) {
      const px = side * (halfW - 0.11);
      const py = baseY + postHeight * 0.5;
      timberParts.push(geom.transformMesh(postMesh, mat4.fromTRS([px, py, z], [0, 0, 0], [1, 1, 1])));
      timberParts.push(geom.transformMesh(capMesh, mat4.fromTRS([px, baseY + postHeight + 0.02, z], [0, 0, 0], [1, 1, 1])));
      if (side < 0) postPositionsLeft.push([px, baseY + postHeight - 0.10, z]);
      else postPositionsRight.push([px, baseY + postHeight - 0.10, z]);
    }
  }

  // B. Sagged nautical hemp/wrought-iron handrail cables (tubeSpline)
  const ropeParts = [];
  const buildHandrailSet = (pts) => {
    for (const yDrop of [0.0, -0.38]) {
      const curvePts = [];
      for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i];
        const b = pts[i + 1];
        const sub = 6;
        for (let k = 0; k < sub; k++) {
          const u = k / sub;
          const sag = Math.sin(u * Math.PI) * (yDrop === 0 ? 0.075 : 0.09);
          curvePts.push([
            a[0] + (b[0] - a[0]) * u,
            a[1] + (b[1] - a[1]) * u + yDrop - sag,
            a[2] + (b[2] - a[2]) * u,
          ]);
        }
      }
      const last = pts[pts.length - 1];
      curvePts.push([last[0], last[1] + yDrop, last[2]]);
      ropeParts.push(geom.tubeSpline(curvePts, yDrop === 0 ? 0.036 : 0.024, { radialSegs: 8, capEnds: true }));
    }
  };
  buildHandrailSet(postPositionsLeft);
  buildHandrailSet(postPositionsRight);

  return {
    timberMesh: geom.mergeMeshes(timberParts),
    ropeMesh: geom.mergeMeshes(ropeParts),
  };
}

/**
 * Build stone bridge abutment pier seated deeply into rocky cove landing.
 */
function buildAbutmentMesh(width = 3.2) {
  const parts = [];
  const mainBlock = geom.bevelBox(2.5, 4.2, width + 0.8, 0.12, 2);
  parts.push(geom.transformMesh(mainBlock, mat4.fromTRS([0, -2.05, 0], [0, 0, 0], [1, 1, 1])));
  const capstone = geom.bevelBox(2.75, 0.32, width + 1.05, 0.06, 2);
  parts.push(geom.transformMesh(capstone, mat4.fromTRS([0, -0.08, 0], [0, 0, 0], [1, 1, 1])));
  // Bollard posts flanking abutment
  const bollard = geom.cylinder(0.18, 0.22, 0.72, 12, 0.03);
  for (const s of [-1, 1]) {
    parts.push(geom.transformMesh(bollard, mat4.fromTRS([0, 0.34, s * (width * 0.5 + 0.28)], [0, 0, 0], [1, 1, 1])));
  }
  return geom.mergeMeshes(parts);
}

/**
 * Build iconic coastal stone lighthouse assembly:
 *  - Stepped basalt plinth
 *  - Tapered whitewashed masonry tower + crimson maritime band
 *  - Wrought-iron gallery deck & balustrade
 *  - Multi-ribbed optical Fresnel glass lens (`layer: 'glass'`)
 *  - Bright HDR golden lamp core
 *  - Verdigris copper ogive cupola dome & finial
 */
function buildLighthouseMeshes() {
  // 1. Stepped octagonal basalt base plinth
  const plinth = geom.mergeMeshes([
    geom.transformMesh(geom.cylinder(3.25, 3.65, 1.8, 12, 0.10), mat4.fromTRS([0, -0.4, 0], [0, 0, 0], [1, 1, 1])),
    geom.transformMesh(geom.cylinder(2.88, 3.15, 0.75, 16, 0.08), mat4.fromTRS([0, 0.75, 0], [0, 0, 0], [1, 1, 1])),
  ]);

  // 2. Whitewashed masonry tower (lower + upper segments + entrance doorway surround)
  const towerLower = geom.lathe([
    [2.68, 1.05],
    [2.56, 2.6],
    [2.36, 5.2],
    [2.22, 6.2],
  ], 36, { capBottom: true, capTop: false });

  const towerUpper = geom.lathe([
    [1.92, 9.8],
    [1.76, 12.1],
    [1.68, 13.0],
    [1.98, 13.45],
    [2.32, 13.72],
    [2.32, 14.05],
    [1.66, 14.08],
  ], 36, { capBottom: false, capTop: true });

  // Small stone entrance porch facing the cottage
  const porch = geom.transformMesh(
    geom.bevelBox(1.45, 2.35, 1.35, 0.08, 2),
    mat4.fromTRS([-2.45, 2.1, -0.5], [0, 0.28, 0], [1, 1, 1])
  );
  const whiteMasonry = geom.mergeMeshes([towerLower, towerUpper, porch]);

  // 3. Classic crimson coastal stripe band around mid-tower
  const redBand = geom.lathe([
    [2.235, 6.18],
    [2.08, 8.0],
    [1.935, 9.82],
  ], 36, { capBottom: false, capTop: false });

  // 4. Wrought-iron gallery balustrade, mullions & base collar
  const ironParts = [];
  const galleryRing = geom.torus(2.22, 0.055, 36, 10);
  ironParts.push(geom.transformMesh(galleryRing, mat4.fromTRS([0, 15.10, 0], [0, 0, 0], [1, 1, 1])));
  ironParts.push(geom.transformMesh(geom.torus(2.22, 0.036, 36, 8), mat4.fromTRS([0, 14.58, 0], [0, 0, 0], [1, 1, 1])));

  const stanchion = geom.cylinder(0.038, 0.042, 1.08, 8, 0.008);
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    ironParts.push(geom.transformMesh(stanchion, mat4.fromTRS([Math.cos(a) * 2.22, 14.56, Math.sin(a) * 2.22], [0, 0, 0], [1, 1, 1])));
  }

  // Lantern room iron base pedestal & upper cornice + 8 vertical astragal mullions
  ironParts.push(geom.lathe([
    [1.56, 14.05],
    [1.56, 14.78],
    [1.46, 14.84],
  ], 24, { capBottom: true, capTop: true }));
  ironParts.push(geom.lathe([
    [1.42, 16.95],
    [1.62, 17.08],
    [1.62, 17.24],
    [1.48, 17.28],
  ], 24, { capBottom: true, capTop: true }));

  const mullion = geom.cylinder(0.036, 0.036, 2.22, 8, 0);
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
    ironParts.push(geom.transformMesh(mullion, mat4.fromTRS([Math.cos(a) * 1.44, 15.92, Math.sin(a) * 1.44], [0, 0, 0], [1, 1, 1])));
  }

  // Entrance door panel
  ironParts.push(geom.transformMesh(
    geom.bevelBox(0.14, 1.85, 0.86, 0.02, 1),
    mat4.fromTRS([-3.15, 1.95, -0.7], [0, 0.28, 0], [1, 1, 1])
  ));
  const ironwork = geom.mergeMeshes(ironParts);

  // 5. Multi-ribbed refractive optical Fresnel glass cylinder (lathe with 5 stepped prism rings!)
  const fresnelProfile = [];
  const yStart = 14.82;
  const yEnd = 16.96;
  const ringCount = 5;
  for (let r = 0; r < ringCount; r++) {
    const t0 = r / ringCount;
    const t1 = (r + 0.5) / ringCount;
    const t2 = (r + 1) / ringCount;
    const y0 = yStart + t0 * (yEnd - yStart);
    const y1 = yStart + t1 * (yEnd - yStart);
    const y2 = yStart + t2 * (yEnd - yStart);
    const bulge = r === 2 ? 0.14 : 0.085; // pronounced central bullseye lens band!
    fresnelProfile.push([1.36, y0]);
    fresnelProfile.push([1.36 + bulge, y1]);
    fresnelProfile.push([1.36, y2 - 0.02]);
  }
  fresnelProfile.push([1.36, yEnd]);
  const fresnelGlass = geom.lathe(fresnelProfile, 40, { capBottom: true, capTop: true, creaseAngleDeg: 34 });

  // 6. Bright HDR golden emitter core inside the Fresnel optic
  const lampCore = geom.mergeMeshes([
    geom.transformMesh(geom.sphere(0.62, 24, 16), mat4.fromTRS([0, 15.92, 0], [0, 0, 0], [1, 1.25, 1])),
    geom.transformMesh(geom.cylinder(0.28, 0.34, 0.55, 16, 0.02), mat4.fromTRS([0, 15.05, 0], [0, 0, 0], [1, 1, 1])),
  ]);

  // 7. Oxidized verdigris copper ogive cupola dome & finial ball
  const copperDome = geom.lathe([
    [1.54, 17.24],
    [1.50, 17.65],
    [1.30, 18.25],
    [0.92, 18.82],
    [0.44, 19.22],
    [0.14, 19.48],
    [0.26, 19.72],
    [0.24, 19.92],
    [0.08, 20.06],
    [0.03, 20.85],
    [0.0, 21.05],
  ], 36, { capBottom: true, capTop: false });

  return { plinth, whiteMasonry, redBand, ironwork, fresnelGlass, lampCore, copperDome };
}

/**
 * Build cozy Keeper's Stone Cottage nestled beside the lighthouse.
 */
function buildKeeperCottageMeshes() {
  const walls = geom.mergeMeshes([
    geom.transformMesh(geom.bevelBox(4.8, 2.75, 3.6, 0.09, 2), mat4.fromTRS([0, 1.15, 0], [0, 0, 0], [1, 1, 1])),
    // Stone chimney rising above gable
    geom.transformMesh(geom.bevelBox(0.72, 2.2, 0.72, 0.05, 1), mat4.fromTRS([1.85, 3.35, -0.5], [0, 0, 0], [1, 1, 1])),
  ]);

  // Pitched slate roof (extruded gable prism)
  const gablePoly = [
    [-2.75, 0.0],
    [2.75, 0.0],
    [2.75, 0.16],
    [0.0, 1.72],
    [-2.75, 0.16],
  ];
  const roof = geom.transformMesh(
    geom.extrude2D(gablePoly, 4.15, { bevelSize: 0.05, bevelSegs: 1, centerZ: true, axis: 'z' }),
    mat4.fromTRS([0, 2.48, 0], [0, 0, 0], [1, 1, 1])
  );

  // Warm glowing amber cottage window panes facing the cove!
  const windows = geom.mergeMeshes([
    geom.transformMesh(geom.bevelBox(0.88, 0.96, 0.12, 0.02, 1), mat4.fromTRS([-1.15, 1.45, 1.80], [0, 0, 0], [1, 1, 1])),
    geom.transformMesh(geom.bevelBox(0.88, 0.96, 0.12, 0.02, 1), mat4.fromTRS([1.15, 1.45, 1.80], [0, 0, 0], [1, 1, 1])),
    geom.transformMesh(geom.bevelBox(0.12, 0.92, 0.84, 0.02, 1), mat4.fromTRS([-2.40, 1.45, 0.0], [0, 0, 0], [1, 1, 1])),
  ]);

  return { walls, roof, windows };
}

/**
 * Build human-pinned weathered brass harbor lantern (`island/lantern_03`).
 */
function buildPinnedLanternMeshes() {
  const postAndHousing = geom.mergeMeshes([
    // Stone plinth foot
    geom.transformMesh(geom.cylinder(0.24, 0.29, 0.34, 8, 0.03), mat4.fromTRS([0, 0.15, 0], [0, 0, 0], [1, 1, 1])),
    // Tapered turned cast-iron/brass column
    geom.lathe([
      [0.14, 0.30],
      [0.10, 0.45],
      [0.085, 1.38],
      [0.16, 1.46],
      [0.18, 1.54],
    ], 16, { capBottom: true, capTop: true }),
    // Lantern roof hood & brass spire cap
    geom.lathe([
      [0.24, 2.02],
      [0.20, 2.15],
      [0.09, 2.28],
      [0.04, 2.38],
      [0.0, 2.44],
    ], 12, { capBottom: true, capTop: false }),
    // 4 slender brass corner bars around glass lantern chamber
    ...([0, 1, 2, 3].map((k) => {
      const a = (k / 4) * Math.PI * 2 + Math.PI / 4;
      return geom.transformMesh(
        geom.cylinder(0.014, 0.014, 0.50, 6, 0),
        mat4.fromTRS([Math.cos(a) * 0.175, 1.78, Math.sin(a) * 0.175], [0, 0, 0], [1, 1, 1])
      );
    })),
  ]);

  const flameCore = geom.transformMesh(
    geom.sphere(0.12, 16, 12),
    mat4.fromTRS([0, 1.78, 0], [0, 0, 0], [0.9, 1.35, 0.9])
  );

  const glassShade = geom.lathe([
    [0.145, 1.55],
    [0.175, 1.78],
    [0.155, 2.02],
  ], 12, { capBottom: true, capTop: true });

  return { postAndHousing, flameCore, glassShade };
}

/**
 * Build moored wooden coastal skiff using `loftSpline` hull cross-sections!
 */
function buildCoastalSkiffMesh() {
  // Double-ended Maine lobster skiff hull along Z (-2.1m stern .. +2.2m bow)
  const stations = [
    { z: -2.05, beam: 0.42, keel: 0.04, sheer: 0.52 },
    { z: -1.45, beam: 0.72, keel: -0.18, sheer: 0.46 },
    { z: -0.55, beam: 0.88, keel: -0.26, sheer: 0.42 },
    { z: 0.45,  beam: 0.86, keel: -0.25, sheer: 0.44 },
    { z: 1.35,  beam: 0.58, keel: -0.14, sheer: 0.52 },
    { z: 2.15,  beam: 0.06, keel: 0.10, sheer: 0.68 },
  ];
  const rings = stations.map((st) => {
    const b = st.beam;
    const k = st.keel;
    const s = st.sheer;
    const midY = k + (s - k) * 0.36;
    return [
      [0, k, st.z],
      [b * 0.62, midY, st.z],
      [b, s, st.z],
      [b * 0.86, s, st.z],
      [b * 0.50, midY + 0.07, st.z],
      [0, k + 0.08, st.z],
      [-b * 0.50, midY + 0.07, st.z],
      [-b * 0.86, s, st.z],
      [-b, s, st.z],
      [-b * 0.62, midY, st.z],
    ];
  });

  const hull = geom.loftSpline(rings, { closed: false, ringClosed: true, capStart: true, capEnd: true });
  const thwartMid = geom.transformMesh(geom.bevelBox(1.52, 0.055, 0.34, 0.012, 1), mat4.fromTRS([0, 0.24, -0.05], [0, 0, 0], [1, 1, 1]));
  const thwartAft = geom.transformMesh(geom.bevelBox(1.18, 0.055, 0.32, 0.012, 1), mat4.fromTRS([0, 0.28, -1.25], [0, 0, 0], [1, 1, 1]));
  const thwartBow = geom.transformMesh(geom.bevelBox(0.95, 0.055, 0.32, 0.012, 1), mat4.fromTRS([0, 0.30, 1.15], [0, 0, 0], [1, 1, 1]));
  return geom.mergeMeshes([hull, thwartMid, thwartAft, thwartBow]);
}

/**
 * Build sculpted coastal granite boulders using Gelatin's implicit SDF Surface Nets (`sdfMesh`).
 */
function buildGraniteBoulderArchetypes() {
  const specs = [
    { seed: 11, rx: 1.25, ry: 0.78, rz: 1.05, crag: 0.19 },
    { seed: 29, rx: 1.05, ry: 1.12, rz: 0.92, crag: 0.22 },
    { seed: 47, rx: 1.48, ry: 0.62, rz: 1.18, crag: 0.16 },
  ];

  return specs.map((sp) => {
    const s = sp.seed;
    const sdf = (x, y, z) => {
      const nx = x / sp.rx;
      const ny = y / sp.ry;
      const nz = z / sp.rz;
      let d = (Math.hypot(nx, ny, nz) - 1.0) * Math.min(sp.rx, sp.ry, sp.rz);
      // Faceted granite fracture planes + multi-frequency weathered rock pockets
      const f1 = Math.sin(x * 2.4 + s) * Math.cos(y * 2.8 - s * 0.7) * Math.sin(z * 2.2 + s * 1.3);
      const f2 = Math.sin(x * 5.3 - z * 4.1 + s * 2.1) * Math.cos(y * 4.7 + s);
      const flatBottom = Math.max(0, -y - sp.ry * 0.42) * 0.85;
      const topFacet = Math.max(0, (x * 0.35 + y * 0.85 - z * 0.28) - sp.ry * 0.65) * 0.45;
      d += f1 * sp.crag + f2 * (sp.crag * 0.35) + flatBottom + topFacet;
      return d;
    };
    const b = Math.max(sp.rx, sp.ry, sp.rz) * 1.42;
    return geom.sdfMesh(sdf, {
      bounds: [-b, -sp.ry * 1.1, -b, b, sp.ry * 1.3, b],
      resolution: 20,
      aoSteps: 3,
      projectToSurface: true,
    });
  });
}

// ============================================================================
// 3. Waterline Materials: wet rock, sand and planks, with moss above the splash zone
// ============================================================================
// Each surface below is a graph that returns { color, roughness, height }. shoreMaterial() adds the weather on top: moss on
// flat ground above the splash line, and a dark, glossy band that laps at the tide.

/** Blocks split by cracks. `cells` is the number of blocks per metre. */
const rock = (tint, cells) => ({ pos, curvature, fbm, voronoi, mix, smoothstep }) => {
  const p = pos.mul(cells).add(fbm(pos.mul(cells * 1.5), 3).mul(0.45));
  // voronoi() is the distance to the nearest block centre. It peaks where two blocks meet, so a crack is wherever it
  // stands above the mean of four points around it.
  const e = 0.11, near = voronoi(p);
  const around = [[e, e, e], [e, -e, -e], [-e, e, -e], [-e, -e, e]].map((d) => voronoi(p.add(d))).reduce((a, b) => a.add(b)).mul(0.25);
  const crack = smoothstep(-0.005, 0.07, near.sub(around));
  const grain = fbm(p.mul(7), 3), tone = fbm(p.mul(0.5), 3);
  const face = mix(0.18, 0.29, tone.mul(0.6).add(grain.mul(0.4)));
  return {
    color: mix(mix(face, 0.045, crack.mul(0.85)), 0.34, curvature.mul(0.35)).mul(tint),
    roughness: 0.93,
    height: crack.mul(-0.12).sub(near.mul(0.2)).add(grain.mul(0.04)).div(cells),
  };
};

/** Wind-rippled sand with a few dark grains. */
const rippledSand = ({ pos, fbm, noise, mix, sin, smoothstep }) => {
  const ripple = sin(pos.z.mul(13).add(pos.x.mul(3)).add(fbm(pos.mul(0.7), 3).mul(9))).mul(0.5).add(0.5);
  const dark = smoothstep(0.74, 0.8, noise(pos.mul(46)));
  return {
    color: mix(mix([0.35, 0.26, 0.15], [0.5, 0.38, 0.23], ripple), [0.17, 0.14, 0.11], dark.mul(0.6)),
    roughness: 0.8,
    height: ripple.mul(0.03),
  };
};

/** Painted boards running along the hull. Uses uv, so the boards move with the boat. */
const hullPlanks = ({ uv, curvature, fbm, vec3, mix, smoothstep }) => {
  const seam = smoothstep(0.86, 1, uv.x.mul(14).fract().sub(0.5).abs().mul(2));
  const grain = fbm(vec3(uv.x.mul(90), uv.y.mul(7), 0), 3);
  return {
    color: mix(mix([0.3, 0.22, 0.15], [0.46, 0.36, 0.26], grain), [0.07, 0.05, 0.04], seam).mix([0.6, 0.5, 0.4], curvature.mul(0.4)),
    roughness: 0.58,
    height: seam.neg().mul(0.02).add(grain.mul(0.006)),
  };
};

function shoreMaterial(id, surface, { tide, wetness, moss = 0, cavityDarken, normalStrength = 1 }) {
  return defineMaterial((f) => {
    const { pos, normal, time, cavity, fbm, vec3, mix, smoothstep, sin, uniform } = f;
    const base = surface(f);
    const aboveTide = pos.y.sub(uniform('tide', tide));

    const patches = fbm(vec3(pos.x, 0, pos.z).mul(0.35), 3);
    const grown = smoothstep(0.56, 0.86, normal.y).mul(smoothstep(0.65, 2.2, aboveTide)).mul(smoothstep(0.34, 0.64, patches)).mul(moss);
    const lap = sin(time.mul(1.4).add(pos.x.mul(0.4)).add(pos.z.mul(0.3))).mul(0.08);
    const wet = smoothstep(0.52, -0.15, aboveTide.sub(lap)).mul(wetness);

    return {
      color: mix(base.color, mix([0.055, 0.125, 0.042], [0.135, 0.215, 0.068], patches), grown)
        .mul(mix(1, cavity.mul(0.55).add(0.45), cavityDarken * 0.55)).mul(mix(1, 0.42, wet)),
      roughness: mix(mix(base.roughness, 0.86, grown), 0.1, wet.mul(0.88)),
      metallic: 0,
      clearcoat: wet.mul(0.75),
      height: base.height,
    };
  }, { id, cavityDarken, normalStrength, clearcoatRoughness: 0.06 });
}

// ============================================================================
// 4. Curated Time-of-Day Lighting Recipes
// ============================================================================
function buildEnvironmentForTime(timeOfDay, tideLevel) {
  if (timeOfDay === 'day') {
    return {
      ...ENVIRONMENT_PRESETS.coastal,
      preset: 'coastal',
      sunElevation: 34,
      sunAzimuth: 54,
      sunColor: [1.0, 0.93, 0.80],
      sunIntensity: 3.9,
      ambientIntensity: 0.72,
      skyZenith: [0.045, 0.17, 0.48],
      skyHorizon: [0.46, 0.64, 0.80],
      groundColor: [0.06, 0.10, 0.15],
      cloudCoverage: 0.36,
      fogDensity: 0.0044,
      fogHeightFalloff: 0.052,
      waterLevel: tideLevel,
      windSpeed: 8.2,
      exposure: 0.96,
      bloomStrength: 0.18,
      bloomThreshold: 1.35,
      vignette: 0.10,
    };
  }
  if (timeOfDay === 'dusk') {
    return {
      ...ENVIRONMENT_PRESETS.dusk,
      preset: 'dusk',
      sunElevation: 4.5,
      sunAzimuth: 246,
      sunColor: [1.0, 0.38, 0.14],
      sunIntensity: 2.65,
      ambientIntensity: 0.46,
      skyZenith: [0.022, 0.042, 0.15],
      skyHorizon: [0.66, 0.26, 0.14],
      groundColor: [0.035, 0.055, 0.10],
      cloudCoverage: 0.50,
      fogDensity: 0.0058,
      fogHeightFalloff: 0.050,
      waterLevel: tideLevel,
      windSpeed: 10.4,
      exposure: 1.00,
      bloomStrength: 0.28,
      bloomThreshold: 1.15,
      vignette: 0.16,
    };
  }
  if (timeOfDay === 'night') {
    return {
      ...ENVIRONMENT_PRESETS.night,
      preset: 'night',
      sunElevation: 30,
      sunAzimuth: 205,
      sunColor: [0.46, 0.64, 0.96],
      sunIntensity: 0.72,
      ambientIntensity: 0.32,
      cloudCoverage: 0.26,
      fogDensity: 0.0048,
      fogHeightFalloff: 0.045,
      waterLevel: tideLevel,
      windSpeed: 7.4,
      exposure: 1.15,
      bloomStrength: 0.34,
      bloomThreshold: 0.92,
      vignette: 0.18,
    };
  }
  // Default hero look: 'golden-hour' (luminous coastal golden sun, clear cobalt zenith, sunlit peach-gold horizon)
  return {
    ...ENVIRONMENT_PRESETS.coastal,
    preset: 'coastal',
    sunElevation: 17.5,
    sunAzimuth: 238,
    sunColor: [1.0, 0.78, 0.48],
    sunIntensity: 4.35,
    ambientIntensity: 0.74,
    skyZenith: [0.065, 0.21, 0.50],
    skyHorizon: [0.88, 0.66, 0.46],
    groundColor: [0.07, 0.13, 0.20],
    cloudCoverage: 0.38,
    fogDensity: 0.0036,
    fogHeightFalloff: 0.058,
    waterLevel: tideLevel,
    windSpeed: 8.6,
    exposure: 1.08,
    bloomStrength: 0.22,
    bloomThreshold: 1.38,
    vignette: 0.10,
  };
}

function makeSceneLights(timeOfDay, lanternPos, beaconAngle = 0.6) {
  const isDark = timeOfDay === 'dusk' || timeOfDay === 'night';
  const beaconPower = timeOfDay === 'night' ? 420 : timeOfDay === 'dusk' ? 280 : 120;
  const lanternPower = timeOfDay === 'night' ? 42 : timeOfDay === 'dusk' ? 30 : 16;
  const lhPos = [17.5, 11.35 + 15.92, -7.5];
  const dx = Math.cos(beaconAngle);
  const dz = Math.sin(beaconAngle);

  return [
    // 0: Primary sweeping lighthouse spotlight beam
    {
      type: 'spot',
      pos: lhPos,
      dir: vec3.normalize([dx, -0.26, dz]),
      color: [1.0, 0.84, 0.46],
      intensity: beaconPower,
      range: 105.0,
      innerCone: 0.14,
      outerCone: 0.36,
      radius: 0.55,
    },
    // 1: Opposite sweeping lighthouse spotlight beam (180 deg twin optic)
    {
      type: 'spot',
      pos: lhPos,
      dir: vec3.normalize([-dx, -0.26, -dz]),
      color: [1.0, 0.84, 0.46],
      intensity: beaconPower,
      range: 105.0,
      innerCone: 0.14,
      outerCone: 0.36,
      radius: 0.55,
    },
    // 2: Lighthouse lantern room warm omnidirectional glow
    {
      type: 'point',
      pos: lhPos,
      color: [1.0, 0.78, 0.38],
      intensity: isDark ? 65 : 28,
      range: 32.0,
      radius: 0.65,
    },
    // 3: Pinned Brass Harbor Lantern (`island/lantern_03`) warm pool on east bridge planks!
    {
      type: 'point',
      pos: [lanternPos[0], lanternPos[1] + 1.82, lanternPos[2]],
      color: [1.0, 0.72, 0.30],
      intensity: lanternPower,
      range: 16.0,
      radius: 0.20,
    },
    // 4: Cozy keeper's cottage window spill light
    {
      type: 'point',
      pos: [11.6, 10.3, -8.2],
      color: [1.0, 0.64, 0.24],
      intensity: isDark ? 24 : 9,
      range: 14.0,
      radius: 0.35,
    },
  ];
}

// ============================================================================
// 5. Main Exported Showcase Factory (`createBeaconCoveShowcase`)
// ============================================================================
export async function createBeaconCoveShowcase(opts = {}) {
  // Opportunistically load Gelatin's lazy WASM SIMD kernels (transparently falls back to JS if unavailable)
  await Promise.allSettled([loadTerrainWasm(), loadSpatialWasm()]);

  // 1. Generate & erode 129x129 coastal topography
  const rawHeight = generateRawCoastalHeightfield();
  const eroded = erodeHeightfieldWasm(rawHeight, TERRAIN_SIDE, {
    cellSize: WORLD_SIZE / (TERRAIN_SIDE - 1),
    steps: 26,
    rain: 0.08,
    talus: 0.82,
    worldSize: WORLD_SIZE,
  });
  gradeFoundationPads(eroded.height);

  const sampleH = (x, z) => sampleHeightBilinear(eroded.height, x, z);
  // A scatter mask covers the same square as the scatter, which here leaves out the edge of the island
  const heightsOver = (size) => Float32Array.from({ length: TERRAIN_SIDE ** 2 }, (_, i) =>
    sampleH(((i % TERRAIN_SIDE) / (TERRAIN_SIDE - 1) - 0.5) * size, (Math.floor(i / TERRAIN_SIDE) / (TERRAIN_SIDE - 1) - 0.5) * size));

  // 2. Build static landscape, lighthouse, cottage, lantern, skiff, trees, boulders & 25,000 grass blades ONCE!
  const terrainGeo = geom.terrainMesh(eroded.height, eroded.moisture, eroded.curvature, {
    size: WORLD_SIZE,
    side: TERRAIN_SIDE,
    waterLevel: 0.0,
    uvTile: 16,
  });
  const beachGeo = buildSandyBeachMesh(eroded.height);
  const oceanGeo = buildHorizonOceanMesh(640, 78, 42, 22, 96);
  const lighthouse = buildLighthouseMeshes();
  const cottage = buildKeeperCottageMeshes();
  const lantern = buildPinnedLanternMeshes();
  const skiffGeo = buildCoastalSkiffMesh();
  const boulderArchetypes = buildGraniteBoulderArchetypes();

  // Traveler / player wayfinder cairn marker standing on the bridge deck (demonstrates save anchor continuity!)
  const playerMarkerGeo = geom.mergeMeshes([
    geom.transformMesh(geom.cylinder(0.18, 0.24, 0.14, 16, 0.02), mat4.fromTRS([0, 0.07, 0], [0, 0, 0], [1, 1, 1])),
    geom.transformMesh(geom.cylinder(0.045, 0.055, 1.35, 12, 0.01), mat4.fromTRS([0, 0.74, 0], [0, 0, 0], [1, 1, 1])),
    geom.transformMesh(geom.bevelBox(0.54, 0.16, 0.06, 0.015, 1), mat4.fromTRS([0.16, 1.24, 0], [0, 0.18, 0], [1, 1, 1])),
    geom.transformMesh(geom.sphere(0.10, 14, 10), mat4.fromTRS([0, 1.48, 0], [0, 0, 0], [1, 1, 1])),
  ]);

  // 3 sculpted 3D wind-swept coastal pine archetypes (volumetric needle cushions + bristling rim sprigs!)
  const pineArchetypes = [
    buildCoastalPineArchetype({ seed: 101, height: 7.4, trunkRadius: 0.24, spread: 2.8, windLean: [0.28, 0.12] }),
    buildCoastalPineArchetype({ seed: 207, height: 8.8, trunkRadius: 0.28, spread: 3.1, windLean: [0.32, 0.15] }),
    buildCoastalPineArchetype({ seed: 319, height: 6.2, trunkRadius: 0.20, spread: 2.3, windLean: [0.24, 0.10] }),
  ];

  // Curved 3D swaying grass clump archetype
  const grassGeo = grassClump({ seed: 19, blades: 5, height: 0.54, spread: 0.24, bend: 0.42, segments: 3 });

  // Exclusion helper avoiding bridge corridor, lighthouse plinth, cottage, lantern & camera foreground
  const isClearOfStructures = (x, z, pad = 1.0) => {
    // Bridge corridor (including expanded asymmetric southern lane z in [-1.5..+5.5])
    if (x > -10.5 - pad && x < 10.5 + pad && z > -2.2 - pad && z < 6.0 + pad) return false;
    // Lighthouse plinth
    if (Math.hypot(x - 17.5, z + 7.5) < 4.5 + pad) return false;
    // Keeper's cottage
    if (Math.hypot(x - 11.6, z + 10.4) < 4.2 + pad) return false;
    return true;
  };

  // Scatter coastal pines using WASM Poisson-disk sampling on elevated coastal hillsides
  const pineScatterRaw = poissonScatterWasm({
    countMax: 140,
    minDist: 3.1,
    worldSize: WORLD_SIZE * 0.86,
    seed: 707,
    mask: heightsOver(WORLD_SIZE * 0.86),
    minHeight: 2.0,
    maxHeight: 11.4,
    maxSlope: 0.92,
    evenSpread: true,
  });

  const rngScatter = createPRNG(404);
  const pinePlacements = [];
  // Curated hero wind-bent coastal pines framing the western ridge & behind the keeper's cottage
  const heroPineSpots = [
    [-16.5, -1.5, 1.15],
    [-21.2, -5.8, 1.24],
    [-14.8, -8.5, 1.05],
    [-25.4, -12.0, 1.18],
    [-18.8, -14.2, 0.96],
    [13.2, -16.2, 1.08],
    [22.8, -14.5, 1.02],
  ];
  for (const [hx, hz, hs] of heroPineSpots) {
    const hy = sampleH(hx, hz);
    if (hy > 2.2 && isClearOfStructures(hx, hz, 1.4)) {
      pinePlacements.push({
        x: hx,
        y: hy - 0.22,
        z: hz,
        yaw: rngScatter.range(0, Math.PI * 2),
        scale: hs,
        archetype: pinePlacements.length % pineArchetypes.length,
      });
    }
  }
  for (let i = 0; i < pineScatterRaw.count && pinePlacements.length < 28; i++) {
    const x = pineScatterRaw.points[i * 2];
    const z = pineScatterRaw.points[i * 2 + 1];
    if (!isClearOfStructures(x, z, 1.8)) continue;
    // Keep hero camera sightline to bridge, skiff & lighthouse crisp and unobstructed
    if (x > -17 && x < 12 && z > 6 && z < 25) continue;
    // Avoid crowding already-placed hero pines
    if (pinePlacements.some((p) => Math.hypot(p.x - x, p.z - z) < 3.0)) continue;
    const y = sampleH(x, z);
    if (y < 2.1 || sampleSlope(eroded.height, x, z) > 0.95) continue;
    pinePlacements.push({
      x,
      y: y - 0.20,
      z,
      yaw: rngScatter.range(0, Math.PI * 2),
      scale: rngScatter.range(0.84, 1.24),
      archetype: pinePlacements.length % pineArchetypes.length,
    });
  }

  // Scatter carved SDF granite boulders along shoreline, tide pools, reef rocks & cliff bases
  const boulderScatterRaw = poissonScatterWasm({
    countMax: 120,
    minDist: 3.1,
    worldSize: WORLD_SIZE * 0.84,
    seed: 909,
    mask: heightsOver(WORLD_SIZE * 0.84),
    minHeight: -1.15,
    maxHeight: 9.5,
    maxSlope: 1.35,
    evenSpread: true,
  });
  const boulderPlacements = [];
  for (let i = 0; i < boulderScatterRaw.count && boulderPlacements.length < 46; i++) {
    const x = boulderScatterRaw.points[i * 2];
    const z = boulderScatterRaw.points[i * 2 + 1];
    if (!isClearOfStructures(x, z, 1.4)) continue;
    if (gauss2(x, z, -4.5, 14.5, 13.5, 8.2) > 0.5) continue; // keep the sand open
    const y = sampleH(x, z);
    const slope = sampleSlope(eroded.height, x, z);
    // Favor dramatic shoreline rocks (-0.8..+2.2m) and rocky cliff shoulders (slope > 0.35)
    if (y > 2.6 && slope < 0.32 && rngScatter.next() > 0.25) continue;
    boulderPlacements.push({
      x,
      y: y - 0.25,
      z,
      rot: [rngScatter.range(-0.22, 0.22), rngScatter.range(0, Math.PI * 2), rngScatter.range(-0.22, 0.22)],
      scale: rngScatter.range(0.65, 1.75),
      archetype: boulderPlacements.length % boulderArchetypes.length,
    });
  }

  // Build 25,000 GPU-culled swaying grass blades using poissonScatterWasm + dense meadow fill!
  const TARGET_GRASS_COUNT = opts.grassCount ?? 25000;
  const grassRecords = [];
  const grassBaseScatter = poissonScatterWasm({
    countMax: TARGET_GRASS_COUNT,
    minDist: 0.26,
    worldSize: WORLD_SIZE * 0.88,
    seed: 1337,
    mask: heightsOver(WORLD_SIZE * 0.88),
    minHeight: 1.75,
    maxHeight: 11.4,
    maxSlope: 0.62,
    evenSpread: true,
  });

  const pushGrassPoint = (x, z) => {
    if (!isClearOfStructures(x, z, 0.65)) return false;
    const y = sampleH(x, z);
    if (y < 1.65 || y > 11.5) return false;
    if (sampleSlope(eroded.height, x, z) > 0.66) return false;
    const yaw = rngScatter.range(0, Math.PI * 2);
    const tiltX = rngScatter.range(-0.12, 0.12);
    const tiltZ = rngScatter.range(-0.12, 0.12);
    grassRecords.push({
      pos: [x, y - 0.04, z],
      scale: rngScatter.range(0.68, 1.38),
      quat: eulerToQuat(tiltX, yaw, tiltZ),
      archetypeId: 0,
      materialId: 0, // updated once material index is assigned
      bend: rngScatter.range(0.55, 1.0),
      seed: grassRecords.length & 0xffff,
    });
    return true;
  };

  for (let i = 0; i < grassBaseScatter.count && grassRecords.length < TARGET_GRASS_COUNT; i++) {
    pushGrassPoint(grassBaseScatter.points[i * 2], grassBaseScatter.points[i * 2 + 1]);
  }

  // Top up cleanly around verified grassy meadow pockets until exact TARGET_GRASS_COUNT is reached!
  if (grassRecords.length > 0 && grassRecords.length < TARGET_GRASS_COUNT) {
    const seedCount = grassRecords.length;
    let guard = 0;
    while (grassRecords.length < TARGET_GRASS_COUNT && guard++ < TARGET_GRASS_COUNT * 6) {
      const base = grassRecords[Math.floor(rngScatter.next() * seedCount)];
      const ang = rngScatter.range(0, Math.PI * 2);
      const rad = rngScatter.range(0.18, 1.85);
      pushGrassPoint(base.pos[0] + Math.cos(ang) * rad, base.pos[2] + Math.sin(ang) * rad);
    }
  }

  // ============================================================================
  // 5. Initialize 4-Layer Non-Destructive Gelatin IR (`gelatin.ir.v1`)
  // ============================================================================
  const initialLanternPos = [5.4, 3.35, -0.42];
  let ir = createIR({
    base: {
      'island/abutment_west': {
        generator: 'stone_abutment',
        version: '1.0.0',
        pos: [-7.2, 3.35, 1.5],
        size: [2.5, 4.2, 3.4],
        allowOverlap: true,
        ignorePinClearance: true,
      },
      'island/abutment_east': {
        generator: 'stone_abutment',
        version: '1.0.0',
        pos: [7.2, 3.35, 1.5],
        size: [2.5, 4.2, 3.4],
        allowOverlap: true,
        ignorePinClearance: true,
      },
      'island/cove_bridge': {
        generator: 'timber_bridge',
        version: '1.0.0',
        params: {
          width: 2.6,
          deckThickness: 0.34,
          lateralShift: 0.0,
          archHeight: 0.92,
          plankCount: 30,
        },
      },
      'island/lantern_03': {
        generator: 'brass_lantern',
        version: '1.0.0',
        pos: [...initialLanternPos],
        size: [0.42, 2.4, 0.42],
      },
      'island/ocean': {
        generator: 'gerstner_ocean',
        version: '1.0.0',
        params: { tideLevel: 0.0 },
        collidable: false,
        ignorePinClearance: true,
      },
      'island/atmosphere': {
        generator: 'coastal_sky',
        version: '1.0.0',
        params: { timeOfDay: 'golden-hour' },
        collidable: false,
        ignorePinClearance: true,
      },
    },
    layout: {
      constraints: [
        constrain.span(
          'island/cove_bridge',
          { node: 'island/abutment_west' },
          { node: 'island/abutment_east' },
          { width: 2.6, deckThickness: 0.34, lateralShift: 0.0 }
        ),
      ],
    },
    pins: {
      'island/lantern_03': {
        id: 'island/lantern_03',
        target: 'island/lantern_03',
        space: 'world',
        worldPos: [...initialLanternPos],
        lock: 'position',
        clearanceRadius: 0.55,
      },
    },
    meta: { title: 'Beacon Cove', author: 'Gelatin Procedural Showcase' },
  });

  const initialHash = hashIR(ir);
  const evalCtx = { env: { sampleHeight: sampleH } };
  let solved = evaluateIR(ir, evalCtx);

  // Save a traveler anchor on the bridge deck (`u=0.65, v=0.35`) before any parametric edits!
  const initialBridgeAnchor = solved.anchors['island/cove_bridge'];
  const savedPlayerPos = [
    initialBridgeAnchor.center[0] + initialBridgeAnchor.forward[0] * (-1.4) + initialBridgeAnchor.right[0] * 0.25,
    initialBridgeAnchor.center[1] + 0.88,
    initialBridgeAnchor.center[2] + initialBridgeAnchor.forward[2] * (-1.4) + initialBridgeAnchor.right[2] * 0.25,
  ];
  const playerSaveAnchor = saveEntityAnchor(savedPlayerPos, solved.anchors);

  let inversePatchStack = [];
  let lastPatchReport = null;
  let currentTimeOfDay = ir.base['island/atmosphere'].params.timeOfDay;
  let currentTideLevel = ir.base['island/ocean'].params.tideLevel;

  // Track dynamic object indices for live updates
  const dynamicRefs = {
    skiffBasePos: [-2.4, 0.0, 11.4],
    lanternPos: [...initialLanternPos],
    beaconAngle: 0.65,
    lastLightUpdate: -1,
  };

  // ============================================================================
  // 6. Scene Assembly Function (Rebuilds cleanly after any IR patch or undo!)
  // ============================================================================
  function buildSceneFromIR() {
    solved = evaluateIR(ir, evalCtx);
    const bridgeNode = solved.resolvedNodes['island/cove_bridge'];
    const bridgeParams = ir.base['island/cove_bridge'].params;
    const lanternNode = solved.resolvedNodes['island/lantern_03'];
    currentTideLevel = ir.base['island/ocean'].params.tideLevel;
    currentTimeOfDay = ir.base['island/atmosphere'].params.timeOfDay;

    const env = buildEnvironmentForTime(currentTimeOfDay, currentTideLevel);
    const lights = makeSceneLights(currentTimeOfDay, lanternNode.pos, dynamicRefs.beaconAngle);

    const scene = createScene(env);
    for (const lt of lights) scene.addLight(lt);

    // Materials (calibrated against Gelatin's GPU-baked 512x512 PBR texture arrays!)
    const matTerrain = scene.addMaterial(shoreMaterial('terrain_basalt', rock([0.64, 0.65, 0.59], 0.6), {
      tide: currentTideLevel, wetness: 0.95, moss: 0.76, normalStrength: 1.28, cavityDarken: 0.68,
    }));
    const matSand = scene.addMaterial(shoreMaterial('cove_sand', rippledSand, {
      tide: currentTideLevel, wetness: 0.96, cavityDarken: 0.4,
    }));
    const matOcean = scene.addMaterial({
      id: 'ocean_water',
      layer: 'water',
      color: [0.03, 0.26, 0.36],
      roughness: 0.05,
      metallic: 0.0,
      ior: 1.333,
      absorption: [0.42, 0.135, 0.058],
    });
    const matTimber = scene.addMaterial({
      id: 'bridge_timber',
      texture: 'timber',
      color: [0.76, 0.68, 0.58],
      roughness: 0.78,
      metallic: 0.0,
      edgeWear: 0.36,
      cavityDarken: 0.54,
      uvScale: 0.9,
      normalStrength: 1.08,
    });
    const matRope = scene.addMaterial({
      id: 'bridge_rope',
      texture: 'timber',
      color: [0.62, 0.52, 0.38],
      roughness: 0.88,
      metallic: 0.0,
      edgeWear: 0.24,
      cavityDarken: 0.48,
      uvScale: 3.0,
    });
    const matMasonry = scene.addMaterial({
      id: 'lighthouse_masonry',
      texture: 'masonry',
      color: [0.88, 0.85, 0.80],
      roughness: 0.80,
      metallic: 0.0,
      edgeWear: 0.34,
      cavityDarken: 0.56,
      uvScale: 0.34,
      triplanar: true,
    });
    const matRedBand = scene.addMaterial({
      id: 'lighthouse_red_band',
      texture: 'masonry',
      color: [0.76, 0.12, 0.09],
      roughness: 0.72,
      metallic: 0.0,
      edgeWear: 0.48,
      cavityDarken: 0.46,
      uvScale: 0.34,
      triplanar: true,
    });
    const matIron = scene.addMaterial({
      id: 'wrought_iron',
      texture: 'slate',
      color: [0.32, 0.36, 0.42],
      roughness: 0.36,
      metallic: 0.84,
      edgeWear: 0.52,
      cavityDarken: 0.55,
      uvScale: 1.2,
    });
    const matCopper = scene.addMaterial({
      id: 'patina_copper',
      texture: 'brass',
      color: [0.22, 0.64, 0.54],
      roughness: 0.34,
      metallic: 0.78,
      edgeWear: 0.56,
      edgeWearColor: [0.82, 0.62, 0.36],
      cavityDarken: 0.52,
      uvScale: 1.5,
    });
    const matFresnelGlass = scene.addMaterial({
      id: 'fresnel_lens_glass',
      layer: 'glass',
      color: [0.96, 0.98, 1.0],
      roughness: 0.04,
      metallic: 0.0,
      ior: 1.52,
      transmission: 0.92,
      thickness: 0.24,
      dispersion: 0.06,
      absorption: [0.18, 0.09, 0.04],
    });
    const matBeaconCore = scene.addMaterial({
      id: 'lighthouse_emitter',
      color: [1.0, 0.92, 0.65],
      roughness: 0.12,
      metallic: 0.0,
      emissive: [1.0, 0.78, 0.34],
      emissiveIntensity: currentTimeOfDay === 'day' ? 8.0 : 18.0,
    });
    const matBrass = scene.addMaterial({
      id: 'harbor_brass',
      texture: 'brass',
      color: [0.96, 0.86, 0.66],
      roughness: 0.28,
      metallic: 0.92,
      edgeWear: 0.52,
      cavityDarken: 0.58,
      uvScale: 2.0,
    });
    const matLanternGlow = scene.addMaterial({
      id: 'lantern_flame',
      color: [1.0, 0.85, 0.45],
      roughness: 0.15,
      emissive: [1.0, 0.68, 0.22],
      emissiveIntensity: currentTimeOfDay === 'day' ? 6.5 : 14.0,
    });
    const matCottageWindow = scene.addMaterial({
      id: 'cottage_window',
      color: [1.0, 0.72, 0.30],
      roughness: 0.12,
      emissive: [1.0, 0.60, 0.20],
      emissiveIntensity: currentTimeOfDay === 'day' ? 1.8 : 6.5,
    });
    const matSlateRoof = scene.addMaterial({
      id: 'slate_roof',
      texture: 'slate',
      color: [0.72, 0.78, 0.88],
      roughness: 0.54,
      metallic: 0.08,
      edgeWear: 0.42,
      cavityDarken: 0.55,
      uvScale: 0.7,
      triplanar: true,
    });
    const matBark = scene.addMaterial({
      id: 'pine_bark',
      texture: 'bark',
      color: [0.92, 0.86, 0.80],
      roughness: 0.88,
      metallic: 0.0,
      edgeWear: 0.30,
      cavityDarken: 0.62,
      uvScale: 1.2,
      wind: 0.08,
      windFreq: 1.1,
    });
    const matFoliage = scene.addMaterial({
      id: 'coastal_pine_needles',
      texture: 'foliage',
      color: [0.46, 0.62, 0.38],
      roughness: 0.78,
      metallic: 0.0,
      doubleSided: true,
      sss: 0.54,
      wind: 0.14,
      windFreq: 1.30,
      edgeWear: 0.26,
      edgeWearColor: [0.54, 0.58, 0.26],
      cavityDarken: 0.78,
      uvScale: 2.4,
      triplanar: 0.75,
      normalStrength: 1.35,
    });
    const matGrass = scene.addMaterial({
      id: 'coastal_grass',
      texture: 'foliage',
      color: [0.44, 0.60, 0.29],
      roughness: 0.68,
      metallic: 0.0,
      doubleSided: true,
      sss: 0.58,
      wind: 0.24,
      windFreq: 1.55,
      edgeWear: 0.22,
      cavityDarken: 0.76,
      uvScale: 1.0,
    });
    const matBoulder = scene.addMaterial(shoreMaterial('granite_boulder', rock([1, 1, 0.95], 2.2), {
      tide: currentTideLevel, wetness: 0.95, moss: 0.68, cavityDarken: 0.62,
    }));
    const matSkiff = scene.addMaterial(shoreMaterial('skiff_hull', hullPlanks, {
      tide: currentTideLevel, wetness: 0.85, cavityDarken: 0.45,
    }));
    const matWayfinder = scene.addMaterial({
      id: 'wayfinder_gold',
      texture: 'brass',
      color: [0.22, 0.82, 0.96],
      roughness: 0.26,
      metallic: 0.65,
      emissive: [0.16, 0.74, 0.95],
      emissiveIntensity: 1.4,
    });

    // A. Terrain + Sandy Cove Beach + Living Ocean
    scene.add('island/terrain', terrainGeo, matTerrain, { castShadow: true, receiveShadow: true });
    scene.add('island/sandy_beach', beachGeo, matSand, { castShadow: false, receiveShadow: true });
    scene.add('island/ocean', oceanGeo, matOcean, { pos: [0, currentTideLevel, 0] });

    // B. Stone Bridge Abutments + Solved Timber Bridge (`island/cove_bridge`)
    const abutmentGeo = buildAbutmentMesh(bridgeParams.width + 0.4);
    const westAbutPos = [-7.2, 3.35, 1.5 - bridgeParams.lateralShift];
    const eastAbutPos = [7.2, 3.35, 1.5 - bridgeParams.lateralShift];
    scene.add('island/abutment_west', abutmentGeo, matMasonry, { pos: westAbutPos });
    scene.add('island/abutment_east', abutmentGeo, matMasonry, { pos: eastAbutPos });

    const bridgeMeshes = buildBridgeMeshes(
      bridgeNode.spanFrame,
      bridgeParams.archHeight ?? 0.92,
      bridgeParams.plankCount ?? 30
    );
    scene.add('island/cove_bridge', bridgeMeshes.timberMesh, matTimber, {
      pos: bridgeNode.pos,
      rot: bridgeNode.rot,
      scale: bridgeNode.scale,
    });
    scene.add('island/cove_bridge_ropes', bridgeMeshes.ropeMesh, matRope, {
      pos: bridgeNode.pos,
      rot: bridgeNode.rot,
      scale: bridgeNode.scale,
    });

    // Reproject saved player/wayfinder anchor onto current solved bridge frame!
    const restoredPlayer = restoreEntityAnchor(playerSaveAnchor, solved.anchors, { clampToDeck: true });
    const bridgeArchAtPlayer = (bridgeParams.archHeight ?? 0.92) * 0.92;
    scene.add('island/player_wayfinder', playerMarkerGeo, matWayfinder, {
      pos: [restoredPlayer.pos[0], bridgeNode.spanFrame.deckTopCenter[1] + bridgeArchAtPlayer, restoredPlayer.pos[2]],
    });

    // C. Human-Pinned Brass Harbor Lantern (`island/lantern_03` — stays locked in world space!)
    dynamicRefs.lanternPos = [...lanternNode.pos];
    scene.add('island/lantern_03', lantern.postAndHousing, matBrass, { pos: lanternNode.pos });
    scene.add('island/lantern_03_glass', lantern.glassShade, matFresnelGlass, { pos: lanternNode.pos, castShadow: false });
    scene.add('island/lantern_03_flame', lantern.flameCore, matLanternGlow, { pos: lanternNode.pos, castShadow: false });

    // D. Eastern Cliff Lighthouse + Keeper's Stone Cottage
    const lhBase = [17.5, 11.35, -7.5];
    scene.add('island/lighthouse_plinth', lighthouse.plinth, matBoulder, { pos: lhBase });
    scene.add('island/lighthouse_tower', lighthouse.whiteMasonry, matMasonry, { pos: lhBase });
    scene.add('island/lighthouse_band', lighthouse.redBand, matRedBand, { pos: lhBase });
    scene.add('island/lighthouse_gallery', lighthouse.ironwork, matIron, { pos: lhBase });
    scene.add('island/lighthouse_emitter', lighthouse.lampCore, matBeaconCore, { pos: lhBase, castShadow: false });
    scene.add('island/lighthouse_fresnel', lighthouse.fresnelGlass, matFresnelGlass, { pos: lhBase, castShadow: false });
    scene.add('island/lighthouse_dome', lighthouse.copperDome, matCopper, { pos: lhBase });

    const cotPos = [11.6, 8.65, -10.4];
    scene.add('island/keeper_cottage', cottage.walls, matMasonry, { pos: cotPos, rot: [0, 0.34, 0] });
    scene.add('island/keeper_cottage_roof', cottage.roof, matSlateRoof, { pos: cotPos, rot: [0, 0.34, 0] });
    scene.add('island/keeper_cottage_windows', cottage.windows, matCottageWindow, { pos: cotPos, rot: [0, 0.34, 0], castShadow: false });

    // E. Moored Bobbing Coastal Timber Skiff (`loftSpline`)
    scene.add('island/moored_skiff', skiffGeo, matSkiff, {
      pos: [dynamicRefs.skiffBasePos[0], currentTideLevel, dynamicRefs.skiffBasePos[2]],
      rot: [0, 0.62, 0],
    });

    // F. Wind-Sculpted 3D Procedural Coastal Pines (3 distinct archetypes!)
    for (let i = 0; i < pinePlacements.length; i++) {
      const p = pinePlacements[i];
      const arch = pineArchetypes[p.archetype];
      scene.add(`island/pine_${i}_trunk`, arch.trunkMesh, matBark, {
        pos: [p.x, p.y, p.z],
        rot: [0, p.yaw, 0],
        scale: [p.scale, p.scale, p.scale],
      });
      scene.add(`island/pine_${i}_canopy`, arch.canopyMesh, matFoliage, {
        pos: [p.x, p.y, p.z],
        rot: [0, p.yaw, 0],
        scale: [p.scale, p.scale, p.scale],
      });
    }

    // G. Carved SDF Granite Boulders along shoreline & cliff bases
    for (let i = 0; i < boulderPlacements.length; i++) {
      const b = boulderPlacements[i];
      scene.add(`island/boulder_${i}`, boulderArchetypes[b.archetype], matBoulder, {
        pos: [b.x, b.y, b.z],
        rot: b.rot,
        scale: [b.scale, b.scale, b.scale],
      });
    }

    // H. 25,000 GPU-Culled Swaying Grass Clumps (32 B/instance CompactScatterRecord!)
    for (let i = 0; i < grassRecords.length; i++) {
      grassRecords[i].materialId = matGrass;
    }
    scene.addScatter('island/coastal_grass_25k', grassGeo, matGrass, packCompactScatter(grassRecords), grassRecords.length, {
      boundsRadius: grassGeo.bounds.radius,
      maxDistance: 78,
      castShadow: false,
    });

    return { scene, solved, restoredPlayer };
  }

  let built = buildSceneFromIR();

  // ============================================================================
  // 7. Interactive Showcase Handle & Live 4-Layer IR Controls
  // ============================================================================
  const heroCamera = {
    eye: [-25.5, 14.2, 33.5],
    target: [5.2, 10.6, -3.2],
    fovDeg: 46,
    near: 0.15,
    far: 1200,
  };

  async function applyBridgePatch(viewer = null) {
    if (inversePatchStack.length > 0) {
      return { alreadyApplied: true, report: lastPatchReport, irHash: hashIR(ir) };
    }

    // Step 1: Attempt naive symmetric widen (2.6m -> 4.2m) + high tide (0.55m) + dusk sunset
    //         This genuinely triggers PIN_CLEARANCE_VIOLATION on world-pinned `island/lantern_03`!
    const naivePatch = {
      baseRevision: ir.revision,
      description: 'Widen cove bridge to 4.2m, raise tide to +0.55m, transition to dusk sunset',
      ops: [
        { op: 'set_param', target: 'island/cove_bridge', params: { width: 4.2 } },
        { op: 'set_param', target: 'island/ocean', params: { tideLevel: 0.55 } },
        { op: 'set_param', target: 'island/atmosphere', params: { timeOfDay: 'dusk' } },
      ],
    };

    const dryRun = planPatch(ir, naivePatch, evalCtx);
    const pinConflict = dryRun.conflicts.find((c) => c.code === 'PIN_CLEARANCE_VIOLATION') ?? null;
    const asymRem = dryRun.remediations.find((r) => r.strategy === 'asymmetric_expand') ?? null;

    // Step 2: Apply the solver-synthesized `asymmetric_expand` remediation patch atomically!
    const resolvedPatch = asymRem ? asymRem.suggestedPatch : naivePatch;
    const applied = applyPatch(ir, resolvedPatch, evalCtx);
    if (!applied.ok) {
      throw new Error(`Resolved bridge patch unexpectedly failed: ${JSON.stringify(applied.conflicts)}`);
    }

    ir = applied.ir;
    inversePatchStack.push(applied.inversePatch);
    built = buildSceneFromIR();

    lastPatchReport = {
      status: 'resolved',
      initialBlocked: !dryRun.ok,
      conflictCode: pinConflict?.code ?? null,
      pinId: pinConflict?.pinId ?? 'island/lantern_03',
      penetrationDepth: pinConflict ? Number(pinConflict.penetrationDepth.toFixed(3)) : 0,
      remediation: asymRem?.strategy ?? 'direct',
      lateralShift: asymRem?.lateralShift ?? 0,
      newWidth: ir.base['island/cove_bridge'].params.width,
      tideLevel: ir.base['island/ocean'].params.tideLevel,
      timeOfDay: ir.base['island/atmosphere'].params.timeOfDay,
      lanternWorldPos: [...built.solved.resolvedNodes['island/lantern_03'].pos],
      playerReprojected: built.restoredPlayer.pos.map((v) => Number(v.toFixed(2))),
      revision: ir.revision,
      irHash: hashIR(ir),
    };

    if (viewer) {
      await viewer.setScene(built.scene, { autoFrame: false });
    }
    return lastPatchReport;
  }

  async function undoBridgePatch(viewer = null) {
    if (inversePatchStack.length === 0) {
      return { ok: false, reason: 'Nothing to undo', irHash: hashIR(ir) };
    }
    const inv = inversePatchStack.pop();
    const undone = undoPatch(ir, inv, evalCtx);
    if (!undone.ok) {
      throw new Error(`undoPatch failed: ${undone.error}`);
    }
    ir = undone.ir;
    built = buildSceneFromIR();

    lastPatchReport = {
      status: 'undone',
      exactHashMatch: hashIR(ir) === initialHash,
      revision: ir.revision,
      irHash: hashIR(ir),
      width: ir.base['island/cove_bridge'].params.width,
      tideLevel: ir.base['island/ocean'].params.tideLevel,
      timeOfDay: ir.base['island/atmosphere'].params.timeOfDay,
    };

    if (viewer) {
      await viewer.setScene(built.scene, { autoFrame: false });
    }
    return lastPatchReport;
  }

  function setTimeOfDay(mode, viewer = null) {
    currentTimeOfDay = mode;
    const env = buildEnvironmentForTime(mode, currentTideLevel);
    const lights = makeSceneLights(mode, dynamicRefs.lanternPos, dynamicRefs.beaconAngle);
    built.scene.environment = env;
    built.scene.lights = lights;
    if (viewer) {
      viewer.setEnvironment(env);
      viewer.updateLights(lights);
      // Boost emitter core intensities at dusk/night for crisp HDR Bloom!
      viewer.updateMaterial('lighthouse_emitter', { emissiveIntensity: mode === 'day' ? 8.0 : 18.0 });
      viewer.updateMaterial('lantern_flame', { emissiveIntensity: mode === 'day' ? 6.5 : 14.0 });
      viewer.updateMaterial('cottage_window', { emissiveIntensity: mode === 'day' ? 1.8 : 6.5 });
    }
    return { timeOfDay: mode, tideLevel: currentTideLevel };
  }

  function onTick(dt, t, viewer) {
    if (!viewer) return;
    // 1. Gently rotate twin lighthouse beacon spotlights
    dynamicRefs.beaconAngle = (dynamicRefs.beaconAngle + dt * 0.42) % (Math.PI * 2);
    if (t - dynamicRefs.lastLightUpdate >= 0.033 || dynamicRefs.lastLightUpdate < 0) {
      dynamicRefs.lastLightUpdate = t;
      viewer.updateLights(makeSceneLights(currentTimeOfDay, dynamicRefs.lanternPos, dynamicRefs.beaconAngle));
    }

    // 2. Bob moored procedural timber skiff using 1:1 CPU/GPU Gerstner wave parity (`sampleOceanState`)
    const [bx, , bz] = dynamicRefs.skiffBasePos;
    const windSpeed = built.scene.environment.windSpeed ?? 8.5;
    const wave = sampleOceanState(bx, bz, t, windSpeed, currentTideLevel);
    const pitch = Math.asin(Math.max(-0.35, Math.min(0.35, wave.normal[2] * 0.72)));
    const roll = -Math.asin(Math.max(-0.35, Math.min(0.35, wave.normal[0] * 0.72)));
    const yawDrift = 0.62 + Math.sin(t * 0.35) * 0.08;
    viewer.updateTransform('island/moored_skiff', {
      pos: [bx + wave.displacement[0] * 0.35, wave.height + 0.04, bz + wave.displacement[2] * 0.35],
      rot: [pitch, yawDrift, roll],
    });
  }

  return {
    id: 'beacon-cove',
    title: 'Beacon Cove',
    get scene() { return built.scene; },
    get ir() { return ir; },
    get solved() { return built.solved; },
    camera: heroCamera,
    stats: {
      erosionBackend: eroded.backend,
      scatterBackend: grassBaseScatter.backend,
      terrainVertices: terrainGeo.vertexCount,
      terrainTriangles: terrainGeo.indexCount / 3,
      pines: pinePlacements.length,
      boulders: boulderPlacements.length,
      grassInstances: grassRecords.length,
      initialIrHash: initialHash,
    },
    getState: () => ({
      patched: inversePatchStack.length > 0,
      timeOfDay: currentTimeOfDay,
      tideLevel: currentTideLevel,
      bridgeWidth: ir.base['island/cove_bridge'].params.width,
      lateralShift: ir.base['island/cove_bridge'].params.lateralShift,
      revision: ir.revision,
      irHash: hashIR(ir),
      lastPatchReport,
    }),
    applyBridgePatch,
    undoBridgePatch,
    setTimeOfDay,
    onTick,
  };
}

export default createBeaconCoveShowcase;
