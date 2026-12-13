// @gelatin/engine/geom/foliage — Sculptural multi-order 3D trees, curved grass clumps,
// and exact attribute-rich terrain meshes.

import { computeBounds, createPRNG } from '../src/core/index.mjs';
import { buildMeshData, computeNormals, mergeMeshes } from '../src/geom/derivatives.mjs';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Build a single tapered organic branch tube using parallel transport frames,
 * with bark UVs, smooth height-based windFactor, and root/fork cavityAO shading.
 */
function buildBranchTube({
  points,
  radii,
  radialSegs = 7,
  windFactors,
  aoFactors,
  rootFlareLobes = 0,
  uvVScale = 1.0,
  capTip = true,
}) {
  const n = points.length;
  const rSegs = Math.max(4, radialSegs);
  const tangents = new Array(n);
  const arc = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    if (i > 0) {
      arc[i] = arc[i - 1] + Math.hypot(
        points[i][0] - points[i - 1][0],
        points[i][1] - points[i - 1][1],
        points[i][2] - points[i - 1][2]
      );
    }
    const prev = points[Math.max(0, i - 1)];
    const next = points[Math.min(n - 1, i + 1)];
    let tx = next[0] - prev[0], ty = next[1] - prev[1], tz = next[2] - prev[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tangents[i] = [tx / tl, ty / tl, tz / tl];
  }

  // Parallel transport frames
  const T0 = tangents[0];
  const ref = Math.abs(T0[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let nx = T0[1] * ref[2] - T0[2] * ref[1];
  let ny = T0[2] * ref[0] - T0[0] * ref[2];
  let nz = T0[0] * ref[1] - T0[1] * ref[0];
  let nl = Math.hypot(nx, ny, nz) || 1;
  nx /= nl; ny /= nl; nz /= nl;

  const Ns = [[nx, ny, nz]];
  const Bs = [[
    T0[1] * nz - T0[2] * ny,
    T0[2] * nx - T0[0] * nz,
    T0[0] * ny - T0[1] * nx,
  ]];

  for (let i = 1; i < n; i++) {
    const pT = tangents[i - 1];
    const cT = tangents[i];
    const pN = Ns[i - 1];
    const ax = pT[1] * cT[2] - pT[2] * cT[1];
    const ay = pT[2] * cT[0] - pT[0] * cT[2];
    const az = pT[0] * cT[1] - pT[1] * cT[0];
    const sinA = Math.hypot(ax, ay, az);
    const cosA = clamp(pT[0] * cT[0] + pT[1] * cT[1] + pT[2] * cT[2], -1, 1);
    let rx = pN[0], ry = pN[1], rz = pN[2];
    if (sinA > 1e-6) {
      const kx = ax / sinA, ky = ay / sinA, kz = az / sinA;
      const kDotN = kx * rx + ky * ry + kz * rz;
      const cx = ky * rz - kz * ry;
      const cy = kz * rx - kx * rz;
      const cz = kx * ry - ky * rx;
      const omc = 1 - cosA;
      rx = rx * cosA + cx * sinA + kx * kDotN * omc;
      ry = ry * cosA + cy * sinA + ky * kDotN * omc;
      rz = rz * cosA + cz * sinA + kz * kDotN * omc;
    }
    const dot = rx * cT[0] + ry * cT[1] + rz * cT[2];
    rx -= dot * cT[0]; ry -= dot * cT[1]; rz -= dot * cT[2];
    const rl = Math.hypot(rx, ry, rz) || 1;
    const N = [rx / rl, ry / rl, rz / rl];
    const B = [cT[1] * N[2] - cT[2] * N[1], cT[2] * N[0] - cT[0] * N[2], cT[0] * N[1] - cT[1] * N[0]];
    Ns.push(N);
    Bs.push(B);
  }

  const positions = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  for (let i = 0; i < n; i++) {
    const t = i / Math.max(1, n - 1);
    const p = points[i];
    const N = Ns[i];
    const B = Bs[i];
    const baseR = radii[i];
    const wind = windFactors[i];
    const ao = aoFactors[i];
    const flareWeight = rootFlareLobes > 0 ? Math.pow(Math.max(0, 1 - t * 4.2), 2) : 0;

    for (let j = 0; j <= rSegs; j++) {
      const u = j / rSegs;
      const phi = u * Math.PI * 2;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const lobe = flareWeight > 0 ? (1 + flareWeight * (0.34 + 0.24 * Math.cos(phi * rootFlareLobes))) : 1;
      const r = baseR * lobe;
      const rx = cp * N[0] + sp * B[0];
      const ry = cp * N[1] + sp * B[1];
      const rz = cp * N[2] + sp * B[2];

      positions.push(p[0] + r * rx, p[1] + r * ry, p[2] + r * rz);
      uvs.push(u, arc[i] * uvVScale);

      // Bark ridges & thinner branches carry higher curvature
      const curv = clamp(0.18 + (1 - clamp(baseR / 0.25, 0, 1)) * 0.35 + (flareWeight > 0 ? 0.2 * Math.max(0, Math.cos(phi * rootFlareLobes)) : 0), 0, 1);
      const rootCreviceAO = flareWeight > 0 ? clamp(ao - flareWeight * 0.28 * Math.max(0, -Math.cos(phi * rootFlareLobes)), 0.18, 1) : ao;
      attrs.push(curv, rootCreviceAO, clamp(wind, 0, 1), clamp(0.6 + 0.4 * (1 - t), 0.3, 1));
    }
  }

  const stride = rSegs + 1;
  for (let i = 0; i < n - 1; i++) {
    const row0 = i * stride;
    const row1 = (i + 1) * stride;
    for (let j = 0; j < rSegs; j++) {
      const a0 = row0 + j, a1 = a0 + 1;
      const b0 = row1 + j, b1 = b0 + 1;
      indices.push(a0, a1, b1, a0, b1, b0);
    }
  }

  if (capTip && radii[n - 1] > 1e-4) {
    const tip = points[n - 1];
    const T = tangents[n - 1];
    const tipIdx = positions.length / 3;
    const ext = radii[n - 1] * 0.8;
    positions.push(tip[0] + T[0] * ext, tip[1] + T[1] * ext, tip[2] + T[2] * ext);
    uvs.push(0.5, (arc[n - 1] + ext) * uvVScale);
    attrs.push(0.65, aoFactors[n - 1], windFactors[n - 1], 0.45);
    const lastRow = (n - 1) * stride;
    for (let j = 0; j < rSegs; j++) {
      indices.push(lastRow + j, lastRow + j + 1, tipIdx);
    }
  }

  const posF32 = new Float32Array(positions);
  const idxU32 = new Uint32Array(indices);
  const nrmF32 = computeNormals(posF32, idxU32);
  return buildMeshData({
    positions: posF32,
    normals: nrmF32,
    uvs,
    attributes: attrs,
    indices: idxU32,
    computeDerivatives: false,
  });
}

/**
 * Build an organic multi-plane sculpted leaf/needle frond tuft cluster with
 * interior-to-exterior cavityAO gradient, crown-blended normals, and wind flutter gradient.
 */
function appendCanopyCluster({
  positions,
  normals,
  uvs,
  attrs,
  indices,
  center,
  crownCenter,
  crownRadius,
  clusterRadius,
  flattenY,
  windLean,
  treeHeight,
  style,
  rng,
}) {
  const isPine = style === 'coastal_pine';
  // Pine builds layered flattened needle bough fans; broadleaf builds fuller 3D leaf rosettes
  const frondCount = isPine ? 7 : 8;

  for (let f = 0; f < frondCount; f++) {
    const yaw = (f / frondCount) * Math.PI * 2 + rng.range(-0.35, 0.35);
    const pitch = isPine
      ? rng.range(-0.18, 0.32)
      : rng.range(-0.48, 0.58);
    const roll = rng.range(-0.4, 0.4);

    // Asymmetric downwind stretch
    const windAlign = Math.cos(yaw) * windLean[0] + Math.sin(yaw) * windLean[1];
    const len = clusterRadius * rng.range(0.85, 1.35) * (1 + Math.max(0, windAlign) * 0.45);
    const wid = len * (isPine ? rng.range(0.52, 0.72) : rng.range(0.65, 0.88));
    const arch = len * (isPine ? rng.range(0.14, 0.28) : rng.range(0.18, 0.34));
    const fold = wid * 0.16;

    // Slight jitter around cluster center so clumps layer organically
    const ox = center[0] + rng.signed() * clusterRadius * 0.26;
    const oy = center[1] + rng.signed() * clusterRadius * 0.22 * flattenY;
    const oz = center[2] + rng.signed() * clusterRadius * 0.26;

    // Frond basis vectors (forward F, right R, up U)
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const fx = cy * cp;
    const fy = sp * flattenY;
    const fz = sy * cp;
    const fl = Math.hypot(fx, fy, fz) || 1;
    const F = [fx / fl, fy / fl, fz / fl];

    let rx = -F[2], ry = 0, rz = F[0];
    let rl = Math.hypot(rx, ry, rz);
    if (rl < 1e-4) { rx = 1; ry = 0; rz = 0; rl = 1; }
    rx /= rl; rz /= rl;
    let ux = F[1] * rz - F[2] * ry;
    let uy = F[2] * rx - F[0] * rz;
    let uz = F[0] * ry - F[1] * rx;
    // Apply roll around F
    const cr = Math.cos(roll), sr = Math.sin(roll);
    const R = [rx * cr + ux * sr, ry * cr + uy * sr, rz * cr + uz * sr];
    const U = [-rx * sr + ux * cr, -ry * sr + uy * cr, -rz * sr + uz * cr];

    // 7-vertex sculpted curved diamond/shield frond (stem, mid-left, mid-spine, mid-right, outer-left, outer-right, tip)
    // Folded along midrib so it reads richly in 3D from every viewing angle!
    const localPts = [
      // [fwd, right, up, u, v, localTipFrac]
      [-len * 0.18,  0,          0,             0.5, 0.0, 0.0],  // 0: stem base (interior)
      [ len * 0.24, -wid * 0.52, arch * 0.45 - fold, 0.0, 0.38, 0.45], // 1: mid-left
      [ len * 0.28,  0,          arch * 0.65 + fold * 0.5, 0.5, 0.40, 0.35], // 2: mid-spine ridge
      [ len * 0.24,  wid * 0.52, arch * 0.45 - fold, 1.0, 0.38, 0.45], // 3: mid-right
      [ len * 0.68, -wid * 0.36, arch * 0.32 - fold * 0.8, 0.12, 0.76, 0.80], // 4: outer-left
      [ len * 0.68,  wid * 0.36, arch * 0.32 - fold * 0.8, 0.88, 0.76, 0.80], // 5: outer-right
      [ len * 1.00,  0,         -arch * 0.12,   0.5, 1.0, 1.0],  // 6: drooping sunlit tip
    ];

    const base = positions.length / 3;
    for (let k = 0; k < localPts.length; k++) {
      const [lf, lr, lu, tu, tv, tipFrac] = localPts[k];
      const vx = ox + F[0] * lf + R[0] * lr + U[0] * lu;
      const vy = oy + F[1] * lf + R[1] * lr + U[1] * lu;
      const vz = oz + F[2] * lf + R[2] * lr + U[2] * lu;
      positions.push(vx, vy, vz);
      uvs.push(tu, tv);

      // Crown-blended outward normal (AAA volumetric foliage trick)
      const dx = vx - crownCenter[0];
      const dy = (vy - crownCenter[1]) * (isPine ? 1.35 : 1.0);
      const dz = vz - crownCenter[2];
      const dist = Math.hypot(dx, dy, dz) || 1;
      const cnx = dx / dist, cny = dy / dist, cnz = dz / dist;
      let nxV = U[0] * 0.42 + cnx * 0.58;
      let nyV = U[1] * 0.42 + cny * 0.58 + 0.12;
      let nzV = U[2] * 0.42 + cnz * 0.58;
      const nLen = Math.hypot(nxV, nyV, nzV) || 1;
      normals.push(nxV / nLen, nyV / nLen, nzV / nLen);

      // Interior-to-exterior cavityAO gradient (dark deep inside crown, sunlit on top & perimeter)
      const radialNorm = clamp(dist / Math.max(crownRadius, 0.4), 0, 1.25);
      const upBias = clamp((vy - (crownCenter[1] - crownRadius * 0.6)) / Math.max(crownRadius * 1.4, 0.5), 0, 1);
      const cavityAO = clamp(0.20 + 0.48 * clamp(radialNorm, 0, 1) + 0.22 * upBias + 0.12 * tipFrac, 0.18, 1.0);

      // Wind factor 0.35..1.0 scaling smoothly with height, crown extremity, and frond tip
      const hFrac = clamp(vy / Math.max(treeHeight, 1), 0, 1);
      const windFactor = clamp(0.35 + 0.32 * hFrac + 0.20 * clamp(radialNorm, 0, 1) + 0.16 * tipFrac, 0.35, 1.0);

      // Curvature higher at outer needle/leaf tips; translucent thickness 0.25..0.52
      const curvature = clamp(0.25 + 0.55 * tipFrac, 0, 1);
      const thickness = clamp(0.50 - 0.24 * tipFrac, 0.22, 0.55);
      attrs.push(curvature, cavityAO, windFactor, thickness);
    }

    // 6 crisp triangles forming the folded 3D frond (CCW facing +U)
    // Check: F = forward, R = right, U = up -> R x F = -U, so F x R = +U!
    // Wait: let's check R x U = F? Above: U = F x R!
    // Verify: in right-handed frame (R, U, F): U = F x R => (F) x (R) = +U!
    // At base (0) -> mid-right (3) -> mid-spine (2):
    //   v0->v3 is (+F, +R), v0->v2 is (+F, 0). (+F + R) x (+F) = R x F = -U!
    //   So (0, 2, 3) has (+F) x (+F + R) = F x R = +U!
    //   And (0, 1, 2) has (+F - R) x (+F) = -R x F = +U!
    indices.push(
      base + 0, base + 1, base + 2,
      base + 0, base + 2, base + 3,
      base + 1, base + 4, base + 2,
      base + 2, base + 5, base + 3,
      base + 2, base + 4, base + 6,
      base + 2, base + 6, base + 5
    );
  }
}

/**
 * Generate a real multi-order sculptural 3D tree with curved wind-bent trunk, primary limbs,
 * secondary branches (bark mesh) AND layered organic asymmetrically clumped canopy clusters
 * (foliage mesh with interior-to-exterior cavityAO and 0.35..1.0 windFactor).
 *
 * @returns {{ trunkMesh: object, canopyMesh: object, combinedBounds: object }}
 */
export function tree3D({
  seed = 42,
  height = 6,
  trunkRadius = 0.24,
  spread = 2.6,
  windLean = [0.22, 0.08],
  style = 'coastal_pine',
} = {}) {
  const rng = createPRNG(seed);
  const isPine = style === 'coastal_pine';
  const wx = windLean[0] ?? 0;
  const wz = windLean[1] ?? 0;

  const barkParts = [];
  const canopyAnchors = []; // { pos, radius, flattenY }

  // 1. Order-0 Trunk spine (curved, wind-swept, flared buttress base)
  const trunkSteps = 10;
  const trunkPts = [];
  const trunkRads = [];
  const trunkWinds = [];
  const trunkAOs = [];
  const swayPhase = rng.range(0, Math.PI * 2);
  const swayAmp = height * (isPine ? 0.045 : 0.032);
  const trunkTopFrac = isPine ? 0.94 : 0.62;

  for (let i = 0; i <= trunkSteps; i++) {
    const t = i / trunkSteps;
    const y = t * height * trunkTopFrac;
    const bend = Math.pow(t, 1.55) * height * 0.36;
    const x = wx * bend + Math.sin(t * Math.PI * 1.4 + swayPhase) * swayAmp * t;
    const z = wz * bend + Math.cos(t * Math.PI * 1.2 + swayPhase) * swayAmp * t * 0.8;
    trunkPts.push([x, y, z]);
    const r = trunkRadius * Math.pow(1 - t * (isPine ? 0.84 : 0.55), 0.92);
    trunkRads.push(Math.max(trunkRadius * 0.14, r));
    trunkWinds.push(Math.pow(t, 1.45) * 0.42);
    trunkAOs.push(clamp(0.45 + 0.50 * t, 0.38, 0.96));
  }

  barkParts.push(buildBranchTube({
    points: trunkPts,
    radii: trunkRads,
    radialSegs: 9,
    windFactors: trunkWinds,
    aoFactors: trunkAOs,
    rootFlareLobes: 5,
    uvVScale: 0.55,
    capTip: true,
  }));

  // Helper to sample point & radius along trunk at normalized t
  const sampleTrunk = (t) => {
    const f = clamp(t, 0, 1) * trunkSteps;
    const i0 = Math.min(trunkSteps - 1, Math.floor(f));
    const frac = f - i0;
    const a = trunkPts[i0], b = trunkPts[i0 + 1];
    return {
      pos: [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac, a[2] + (b[2] - a[2]) * frac],
      rad: trunkRads[i0] + (trunkRads[i0 + 1] - trunkRads[i0]) * frac,
      wind: trunkWinds[i0] + (trunkWinds[i0 + 1] - trunkWinds[i0]) * frac,
    };
  };

  // 2. Order-1 Primary Limbs & Order-2 Secondary Branches
  const primaryCount = isPine ? 7 : 6;
  const goldenAngle = 2.399963229728653;
  const baseYawOffset = rng.range(0, Math.PI * 2);

  for (let bIdx = 0; bIdx < primaryCount; bIdx++) {
    const frac = bIdx / Math.max(1, primaryCount - 1);
    const attachT = isPine
      ? clamp(0.38 + frac * 0.54 + rng.range(-0.03, 0.03), 0.34, 0.96)
      : clamp(0.48 + frac * 0.50, 0.46, 1.0);
    const origin = sampleTrunk(attachT);

    // Azimuth: golden-angle spiral gently biased toward windLean direction
    let yaw = baseYawOffset + bIdx * goldenAngle + rng.range(-0.28, 0.28);
    let dirX = Math.cos(yaw) + wx * (isPine ? 1.15 : 0.55);
    let dirZ = Math.sin(yaw) + wz * (isPine ? 1.15 : 0.55);
    const dXZ = Math.hypot(dirX, dirZ) || 1;
    dirX /= dXZ; dirZ /= dXZ;

    // Coastal pine limbs sweep wide & slightly upturned at tips; broadleaf ascends into a dome
    const tierScale = isPine
      ? (1.08 - frac * 0.52)
      : (0.85 + Math.sin(frac * Math.PI) * 0.35);
    const limbLen = spread * tierScale * rng.range(0.84, 1.16);
    const startPitch = isPine ? rng.range(-0.06, 0.22) : rng.range(0.42, 0.82);

    const limbSteps = 5;
    const limbPts = [];
    const limbRads = [];
    const limbWinds = [];
    const limbAOs = [];
    const limbBaseR = Math.max(trunkRadius * 0.16, origin.rad * (isPine ? 0.52 : 0.62));

    for (let s = 0; s <= limbSteps; s++) {
      const u = s / limbSteps;
      const horiz = limbLen * u;
      // Organic bough curve: pine sags slightly mid-span then lifts at tips; broadleaf arches outward
      const vert = isPine
        ? limbLen * (Math.sin(startPitch) * u - 0.12 * Math.sin(u * Math.PI) + 0.16 * u * u)
        : limbLen * (Math.sin(startPitch) * Math.pow(u, 0.82));
      const gnarl = Math.sin(u * Math.PI * 1.5 + bIdx * 1.7) * limbLen * 0.06;
      const px = origin.pos[0] + dirX * horiz - dirZ * gnarl + wx * limbLen * 0.22 * u * u;
      const py = origin.pos[1] + vert;
      const pz = origin.pos[2] + dirZ * horiz + dirX * gnarl + wz * limbLen * 0.22 * u * u;
      limbPts.push([px, py, pz]);
      limbRads.push(Math.max(0.018, limbBaseR * (1 - u * 0.78)));
      limbWinds.push(clamp(origin.wind + u * 0.22, 0, 0.72));
      limbAOs.push(clamp(0.42 + u * 0.50, 0.38, 0.95));
    }

    barkParts.push(buildBranchTube({
      points: limbPts,
      radii: limbRads,
      radialSegs: 6,
      windFactors: limbWinds,
      aoFactors: limbAOs,
      uvVScale: 0.8,
      capTip: true,
    }));

    // Order-2 Secondary Branches forking off each primary limb
    const subCount = isPine ? 2 : 3;
    for (let sb = 0; sb < subCount; sb++) {
      const subU = 0.42 + (sb / Math.max(1, subCount)) * 0.42;
      const sIdx = Math.min(limbSteps - 1, Math.floor(subU * limbSteps));
      const p0 = limbPts[sIdx];
      const p1 = limbPts[sIdx + 1];
      const fSub = subU * limbSteps - sIdx;
      const subOrigin = [
        p0[0] + (p1[0] - p0[0]) * fSub,
        p0[1] + (p1[1] - p0[1]) * fSub,
        p0[2] + (p1[2] - p0[2]) * fSub,
      ];
      const sideSign = (sb % 2 === 0 ? 1 : -1) * (bIdx % 2 === 0 ? 1 : -1);
      const forkAng = Math.atan2(dirZ, dirX) + sideSign * rng.range(0.45, 0.85);
      const sDirX = Math.cos(forkAng) + wx * 0.35;
      const sDirZ = Math.sin(forkAng) + wz * 0.35;
      const sdLen = Math.hypot(sDirX, sDirZ) || 1;
      const sLen = limbLen * rng.range(0.36, 0.56);
      const sBaseR = Math.max(0.014, limbRads[sIdx] * 0.62);

      const subPts = [];
      const subRads = [];
      const subWinds = [];
      const subAOs = [];
      for (let k = 0; k <= 3; k++) {
        const t = k / 3;
        subPts.push([
          subOrigin[0] + (sDirX / sdLen) * sLen * t,
          subOrigin[1] + sLen * (isPine ? 0.14 * t + 0.12 * t * t : 0.45 * t),
          subOrigin[2] + (sDirZ / sdLen) * sLen * t,
        ]);
        subRads.push(Math.max(0.01, sBaseR * (1 - t * 0.72)));
        subWinds.push(clamp(limbWinds[sIdx] + 0.18 * t, 0, 0.82));
        subAOs.push(clamp(0.48 + 0.44 * t, 0.45, 0.95));
      }

      barkParts.push(buildBranchTube({
        points: subPts,
        radii: subRads,
        radialSegs: 5,
        windFactors: subWinds,
        aoFactors: subAOs,
        uvVScale: 1.0,
        capTip: true,
      }));

      // Canopy cluster at secondary branch tip
      const sTip = subPts[subPts.length - 1];
      canopyAnchors.push({
        pos: sTip,
        radius: spread * (isPine ? 0.36 : 0.38) * rng.range(0.82, 1.2),
        flattenY: isPine ? 0.48 : 0.82,
      });
    }

    // Primary limb tip canopy cluster
    const lTip = limbPts[limbPts.length - 1];
    canopyAnchors.push({
      pos: lTip,
      radius: spread * (isPine ? 0.42 : 0.44) * rng.range(0.88, 1.18),
      flattenY: isPine ? 0.46 : 0.85,
    });
  }

  // Crown apex clusters (wind-sculpted top pad)
  const apex = trunkPts[trunkPts.length - 1];
  canopyAnchors.push({
    pos: [apex[0] + wx * spread * 0.18, apex[1] + height * 0.04, apex[2] + wz * spread * 0.18],
    radius: spread * (isPine ? 0.48 : 0.52),
    flattenY: isPine ? 0.48 : 0.88,
  });
  canopyAnchors.push({
    pos: [apex[0] - wx * spread * 0.08, apex[1] - height * 0.04, apex[2] - wz * spread * 0.08],
    radius: spread * 0.36,
    flattenY: isPine ? 0.52 : 0.84,
  });

  // 3. Compute overall crown centroid & radius for interior-to-exterior AO gradient
  let ccx = 0, ccy = 0, ccz = 0;
  for (const a of canopyAnchors) {
    ccx += a.pos[0]; ccy += a.pos[1]; ccz += a.pos[2];
  }
  const crownCenter = [
    ccx / canopyAnchors.length,
    ccy / canopyAnchors.length,
    ccz / canopyAnchors.length,
  ];
  let crownRadius = 0.5;
  for (const a of canopyAnchors) {
    const d = Math.hypot(a.pos[0] - crownCenter[0], a.pos[1] - crownCenter[1], a.pos[2] - crownCenter[2]) + a.radius;
    if (d > crownRadius) crownRadius = d;
  }

  // 4. Build canopy geometry from all organic multi-plane clusters
  const cPos = [];
  const cNrm = [];
  const cUV = [];
  const cAttr = [];
  const cIdx = [];

  for (const anchor of canopyAnchors) {
    appendCanopyCluster({
      positions: cPos,
      normals: cNrm,
      uvs: cUV,
      attrs: cAttr,
      indices: cIdx,
      center: anchor.pos,
      crownCenter,
      crownRadius,
      clusterRadius: anchor.radius,
      flattenY: anchor.flattenY,
      windLean: [wx, wz],
      treeHeight: height,
      style,
      rng,
    });
  }

  const trunkMesh = mergeMeshes(barkParts);
  const canopyMesh = buildMeshData({
    positions: cPos,
    normals: cNrm,
    uvs: cUV,
    attributes: cAttr,
    indices: cIdx,
    computeDerivatives: false,
  });

  // Union bounds
  const tb = trunkMesh.bounds;
  const cb = canopyMesh.bounds;
  const min = [Math.min(tb.min[0], cb.min[0]), Math.min(tb.min[1], cb.min[1]), Math.min(tb.min[2], cb.min[2])];
  const max = [Math.max(tb.max[0], cb.max[0]), Math.max(tb.max[1], cb.max[1]), Math.max(tb.max[2], cb.max[2])];
  const center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
  const size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
  const radius = Math.hypot(size[0], size[1], size[2]) * 0.5;

  return {
    trunkMesh,
    canopyMesh,
    combinedBounds: { min, max, center, size, radius },
  };
}

/**
 * Curved, tapered 3D grass clump with exact windFactor = t^1.6 (0 at root -> 1 at tip)
 * and cavityAO = 0.25 + 0.75 * t.
 */
export function grassClump({
  seed = 1,
  blades = 7,
  height = 0.48,
  spread = 0.22,
  bend = 0.35,
  segments = 4,
} = {}) {
  const rng = createPRNG(seed);
  const segs = Math.max(2, Math.round(segments));
  const positions = [];
  const normals = [];
  const uvs = [];
  const attrs = [];
  const indices = [];

  for (let b = 0; b < blades; b++) {
    const angle = (b / blades) * Math.PI * 2 + rng.range(-0.4, 0.4);
    const dist = Math.sqrt(rng.next()) * spread;
    const ox = Math.cos(angle) * dist;
    const oz = Math.sin(angle) * dist;

    const bladeH = height * rng.range(0.72, 1.18);
    const bladeW = bladeH * rng.range(0.065, 0.105);
    const bladeBend = bend * rng.range(0.65, 1.35) * bladeH;
    const yaw = angle + rng.range(-0.55, 0.55);
    const dirX = Math.cos(yaw), dirZ = Math.sin(yaw); // lean direction
    const rightX = -dirZ, rightZ = dirX;              // blade width axis

    const baseVert = positions.length / 3;

    // Emit segs pairs of (left, right) vertices up to segs - 1, then a single pointed tip vertex!
    for (let s = 0; s < segs; s++) {
      const t = s / segs;
      const halfW = bladeW * 0.5 * Math.pow(1 - t, 0.85);
      const y = bladeH * (t - 0.16 * bend * t * t);
      const lean = bladeBend * t * t;
      const cx = ox + dirX * lean;
      const cz = oz + dirZ * lean;

      // Tangent along blade spine -> outward normal facing concave/convex arched face
      const dydt = bladeH * (1 - 0.32 * bend * t);
      const dldt = 2 * bladeBend * t;
      // Normal perpendicular to spine in (dir, Y) plane, pointing slightly upward/back toward -dir
      let nx = -dirX * dydt;
      let ny = dldt;
      let nz = -dirZ * dydt;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      const wind = Math.pow(t, 1.6);
      const ao = 0.25 + 0.75 * t;
      const curv = clamp(0.18 + 0.55 * t, 0, 1);
      const thick = clamp(0.32 - 0.18 * t, 0.12, 0.4);

      // Slight V-cupping for crisp specular rim
      const cup = halfW * 0.18;
      // Left vertex
      positions.push(cx - rightX * halfW + nx * cup, y + ny * cup, cz - rightZ * halfW + nz * cup);
      let lnx = nx - rightX * 0.2, lny = ny, lnz = nz - rightZ * 0.2;
      let lnl = Math.hypot(lnx, lny, lnz) || 1;
      normals.push(lnx / lnl, lny / lnl, lnz / lnl);
      uvs.push(0, t);
      attrs.push(curv, ao, wind, thick);

      // Right vertex
      positions.push(cx + rightX * halfW + nx * cup, y + ny * cup, cz + rightZ * halfW + nz * cup);
      let rnx = nx + rightX * 0.2, rny = ny, rnz = nz + rightZ * 0.2;
      let rnl = Math.hypot(rnx, rny, rnz) || 1;
      normals.push(rnx / rnl, rny / rnl, rnz / rnl);
      uvs.push(1, t);
      attrs.push(curv, ao, wind, thick);
    }

    // Pointed tip vertex (t = 1)
    const tipY = bladeH * (1 - 0.16 * bend);
    const tipX = ox + dirX * bladeBend;
    const tipZ = oz + dirZ * bladeBend;
    const dydt1 = bladeH * (1 - 0.32 * bend);
    const dldt1 = 2 * bladeBend;
    let tnx = -dirX * dydt1, tny = dldt1, tnz = -dirZ * dydt1;
    const tnl = Math.hypot(tnx, tny, tnz) || 1;
    positions.push(tipX, tipY, tipZ);
    normals.push(tnx / tnl, tny / tnl, tnz / tnl);
    uvs.push(0.5, 1.0);
    attrs.push(0.82, 1.0, 1.0, 0.12); // cavityAO = 0.25 + 0.75*1 = 1.0, wind = 1^1.6 = 1.0

    const tipVert = baseVert + segs * 2;
    for (let s = 0; s < segs - 1; s++) {
      const l0 = baseVert + s * 2;
      const r0 = l0 + 1;
      const l1 = l0 + 2;
      const r1 = l0 + 3;
      // Check CCW facing (-dir, +Y): (r0 - l0) = +right; (l1 - l0) = +Y/+dir.
      // (+right) x (+Y) = (-dirZ, 0, +dirX) x (0, 1, 0) = (-dirX, 0, -dirZ) = -dir = normal!
      indices.push(l0, r0, r1, l0, r1, l1);
    }
    const lastL = baseVert + (segs - 1) * 2;
    indices.push(lastL, lastL + 1, tipVert);
  }

  return buildMeshData({
    positions,
    normals,
    uvs,
    attributes: attrs,
    indices,
    computeDerivatives: false,
  });
}

/**
 * Build an exact terrain mesh from a square heightfield with exact finite-difference normals,
 * alternating checkerboard triangulation, tileable world UVs, and attributes:
 *   attr[0] = curvature (0..1)
 *   attr[1] = cavityAO_from_moisture_slope (0..1)
 *   attr[2] = shorelineWetness (0..1)
 *   attr[3] = elevationNorm (0..1)
 */
export function terrainMesh(heightfield, moisture = null, curvature = null, opts = {}) {
  const {
    size = 120,
    side: explicitSide,
    waterLevel = 0,
    uvTile = 12,
  } = opts;

  const side = explicitSide ?? Math.round(Math.sqrt(heightfield.length));
  if (side < 2 || heightfield.length < side * side) {
    throw new Error(`terrainMesh requires at least side*side (${side * side}) heightfield samples`);
  }

  const vCount = side * side;
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const attributes = new Float32Array(vCount * 4);

  const step = size / (side - 1);
  const half = size * 0.5;

  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < vCount; i++) {
    const h = heightfield[i];
    if (h < minY) minY = h;
    if (h > maxY) maxY = h;
  }
  const elevSpan = Math.max(maxY - minY, 1e-4);

  // Detect if curvature array contains signed values so we map cleanly to 0..1
  let hasNegCurv = false;
  if (curvature && typeof curvature !== 'function') {
    for (let i = 0; i < vCount; i++) {
      if (curvature[i] < -1e-4) { hasNegCurv = true; break; }
    }
  }

  for (let iz = 0; iz < side; iz++) {
    const z = iz * step - half;
    const zPrev = Math.max(0, iz - 1);
    const zNext = Math.min(side - 1, iz + 1);
    const dzSpan = Math.max(1, zNext - zPrev) * step;

    for (let ix = 0; ix < side; ix++) {
      const idx = iz * side + ix;
      const x = ix * step - half;
      const y = heightfield[idx];

      const xPrev = Math.max(0, ix - 1);
      const xNext = Math.min(side - 1, ix + 1);
      const dxSpan = Math.max(1, xNext - xPrev) * step;

      const hL = heightfield[iz * side + xPrev];
      const hR = heightfield[iz * side + xNext];
      const hD = heightfield[zPrev * side + ix];
      const hU = heightfield[zNext * side + ix];

      const dhdx = (hR - hL) / dxSpan;
      const dhdz = (hU - hD) / dzSpan;
      let nx = -dhdx, ny = 1, nz = -dhdz;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      positions[idx * 3] = x;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = z;
      normals[idx * 3] = nx;
      normals[idx * 3 + 1] = ny;
      normals[idx * 3 + 2] = nz;

      uvs[idx * 2] = (ix / (side - 1)) * uvTile;
      uvs[idx * 2 + 1] = (iz / (side - 1)) * uvTile;

      // Finite-difference Laplacian for fallback curvature & concavity AO
      const lap = (hL + hR + hD + hU - 4 * y) / (step * step);
      // Note: on a ridge (y > neighbors), lap < 0 (convex); in a gully (y < neighbors), lap > 0 (concave)
      const geomConvex = Math.max(0, -lap * step * 0.85);
      const geomConcave = Math.max(0, lap * step * 0.85);

      let curvVal;
      if (typeof curvature === 'function') {
        curvVal = clamp(curvature(x, z, idx), 0, 1);
      } else if (curvature && curvature.length > idx) {
        const rawC = curvature[idx];
        curvVal = hasNegCurv ? clamp(0.5 + rawC * 0.5, 0, 1) : clamp(rawC, 0, 1);
      } else {
        curvVal = clamp(geomConvex / (0.5 + geomConvex), 0, 1);
      }

      let moistVal;
      if (typeof moisture === 'function') {
        moistVal = clamp(moisture(x, z, idx), 0, 1);
      } else if (moisture && moisture.length > idx) {
        moistVal = clamp(moisture[idx], 0, 1);
      } else {
        const nearWater = clamp(1 - (y - waterLevel) / 4.0, 0, 1);
        moistVal = clamp(nearWater * 0.7 + clamp(geomConcave, 0, 1) * 0.4, 0, 1);
      }

      const slopeFactor = clamp(1 - ny, 0, 1); // 0 flat, 1 vertical cliff
      const cavityAO = clamp(
        1.0 - moistVal * 0.34 - clamp(geomConcave, 0, 1) * 0.36 - slopeFactor * 0.22,
        0.15,
        1.0
      );

      const shorelineWetness = y <= waterLevel
        ? 1.0
        : clamp(Math.pow(clamp(1 - (y - waterLevel) / 1.85, 0, 1), 1.45) + moistVal * 0.15 * clamp(1 - (y - waterLevel) / 3.5, 0, 1), 0, 1);

      const elevationNorm = clamp((y - minY) / elevSpan, 0, 1);

      const aOff = idx * 4;
      attributes[aOff] = curvVal;
      attributes[aOff + 1] = cavityAO;
      attributes[aOff + 2] = shorelineWetness;
      attributes[aOff + 3] = elevationNorm;
    }
  }

  // Alternating checkerboard diagonals to eliminate directional ridge artifacts
  const quadCount = (side - 1) * (side - 1);
  const indices = new Uint32Array(quadCount * 6);
  let ptr = 0;
  for (let iz = 0; iz < side - 1; iz++) {
    for (let ix = 0; ix < side - 1; ix++) {
      const v00 = iz * side + ix;
      const v10 = v00 + 1;
      const v01 = v00 + side;
      const v11 = v01 + 1;
      // (+Z) x (+X) = +Y outward
      if (((ix + iz) & 1) === 0) {
        indices[ptr++] = v00; indices[ptr++] = v01; indices[ptr++] = v11;
        indices[ptr++] = v00; indices[ptr++] = v11; indices[ptr++] = v10;
      } else {
        indices[ptr++] = v00; indices[ptr++] = v01; indices[ptr++] = v10;
        indices[ptr++] = v10; indices[ptr++] = v01; indices[ptr++] = v11;
      }
    }
  }

  return {
    positions,
    normals,
    uvs,
    attributes,
    indices,
    bounds: computeBounds(positions),
    vertexCount: vCount,
    indexCount: indices.length,
  };
}
