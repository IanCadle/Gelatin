// @gelatin/engine/geom/ocean-grid — Single-draw camera-centered Radial Polar Clipmap Grid
// with C^infinity smooth radial growth (sub-decimetre inner disc -> multi-kilometre horizon).

import { buildMeshData } from './derivatives.mjs';
import { checkAmount, validateOpts } from './util.mjs';

const OCEAN_CLIPMAP_OPTS = new Set(['spokes', 'rings', 'innerRadius', 'maxRadius', 'innerRings']);

/**
 * Solve the smooth C^infinity radial progression `r(i) = B * i + A * (exp(k * i) - 1)`
 * so `r(0) = 0`, `r(innerRings) = innerRadius`, and `r(rings) = maxRadius` with zero
 * ring snaps or curvature kinks anywhere from the inner sub-decimetre disc to the horizon.
 */
function buildSmoothRadii(rings, innerRings, innerRadius, maxRadius) {
  const radii = new Float64Array(rings + 1);
  radii[0] = 0;
  const safeInnerRings = Math.max(1, Math.min(rings - 1, innerRings));
  const linearTarget = innerRadius * (rings / safeInnerRings);

  if (!(maxRadius > linearTarget * 1.02)) {
    for (let i = 1; i <= rings; i++) radii[i] = maxRadius * (i / rings);
    return radii;
  }

  // Sub-decimetre inner slope (~6.5 cm for defaults innerRadius=3.5, innerRings=28)
  const B = (innerRadius / safeInnerRings) * 0.52;
  const targetInner = innerRadius - B * safeInnerRings;
  const targetOuter = maxRadius - B * rings;
  const ratioTarget = targetOuter / targetInner;

  let lo = 1e-6;
  let hi = 2.0;
  while ((Math.expm1(hi * rings) / Math.expm1(hi * safeInnerRings)) < ratioTarget && hi < 50) {
    hi *= 2;
  }
  for (let it = 0; it < 60; it++) {
    const mid = 0.5 * (lo + hi);
    const val = Math.expm1(mid * rings) / Math.expm1(mid * safeInnerRings);
    if (val < ratioTarget) lo = mid;
    else hi = mid;
  }
  const k = 0.5 * (lo + hi);
  const A = targetOuter / Math.expm1(k * rings);

  for (let i = 1; i < rings; i++) {
    radii[i] = B * i + A * Math.expm1(k * i);
  }
  radii[rings] = maxRadius;
  return radii;
}

/**
 * Generate a 1-draw camera-centered Radial Polar Clipmap Grid for GPU multi-cascade iFFT ocean rendering.
 * Default `{ spokes: 256, rings: 160, innerRadius: 3.5, maxRadius: 8000, innerRings: 28 }` builds
 * 40,961 seamless vertices and 81,664 outward (+Y) CCW triangles with ~7-9 cm inner spacing and
 * C^infinity smooth exponential transition out to an 8 km horizon (zero LOD ring popping).
 *
 * @param {{ spokes?: number, rings?: number, innerRadius?: number, maxRadius?: number, innerRings?: number }} [opts]
 */
export function oceanClipmapGrid(opts = {}) {
  validateOpts('oceanClipmapGrid', opts, OCEAN_CLIPMAP_OPTS);
  const spokes = Math.max(8, Math.round(opts.spokes ?? 256));
  const rings = Math.max(2, Math.round(opts.rings ?? 160));
  const innerRadius = opts.innerRadius ?? 3.5;
  const maxRadius = opts.maxRadius ?? 8000;
  const innerRings = Math.max(1, Math.min(rings - 1, Math.round(opts.innerRings ?? 28)));

  if (!(innerRadius > 0)) {
    throw new RangeError(`oceanClipmapGrid: innerRadius must be > 0, got ${innerRadius}`);
  }
  if (!(maxRadius > innerRadius)) {
    throw new RangeError(`oceanClipmapGrid: maxRadius (${maxRadius}) must be > innerRadius (${innerRadius})`);
  }

  const vertexCount = 1 + rings * spokes;
  const triCount = spokes + (rings - 1) * spokes * 2;
  checkAmount('oceanClipmapGrid', { spokes, rings }, vertexCount);

  const radii = buildSmoothRadii(rings, innerRings, innerRadius, maxRadius);
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const indices = new Uint32Array(triCount * 3);

  // Vertex 0: center pole at origin (0, 0, 0)
  normals[1] = 1;
  uvs[0] = 0;
  uvs[1] = 0;

  const cosT = new Float64Array(spokes);
  const sinT = new Float64Array(spokes);
  const tau = Math.PI * 2;
  for (let s = 0; s < spokes; s++) {
    const theta = (s / spokes) * tau;
    cosT[s] = Math.cos(theta);
    sinT[s] = Math.sin(theta);
  }

  let v = 1;
  for (let r = 1; r <= rings; r++) {
    const rad = radii[r];
    const uRad = r / rings;
    for (let s = 0; s < spokes; s++) {
      const p = v * 3;
      positions[p] = rad * cosT[s];
      positions[p + 1] = 0;
      positions[p + 2] = rad * sinT[s];
      normals[p] = 0;
      normals[p + 1] = 1;
      normals[p + 2] = 0;
      uvs[v * 2] = uRad;
      uvs[v * 2 + 1] = s / spokes;
      v++;
    }
  }

  // Outward +Y CCW winding: center fan around pole, then annular quad bands
  let w = 0;
  for (let s = 0; s < spokes; s++) {
    const sNext = (s + 1) % spokes;
    indices[w++] = 0;
    indices[w++] = 1 + sNext;
    indices[w++] = 1 + s;
  }

  for (let r = 1; r < rings; r++) {
    const row0 = 1 + (r - 1) * spokes;
    const row1 = 1 + r * spokes;
    for (let s = 0; s < spokes; s++) {
      const sNext = (s + 1) % spokes;
      const a = row0 + s;
      const b = row0 + sNext;
      const c = row1 + s;
      const d = row1 + sNext;
      indices[w++] = a;
      indices[w++] = b;
      indices[w++] = d;
      indices[w++] = a;
      indices[w++] = d;
      indices[w++] = c;
    }
  }

  return buildMeshData({
    positions,
    normals,
    uvs,
    indices,
    computeDerivatives: false,
  });
}
