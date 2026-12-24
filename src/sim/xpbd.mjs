// Substepped XPBD cloth drape (Macklin et al., SCA 2019 — stiffness independent of iteration count)
// and build-time rigid prop settling (`dropToRest`) over TrimeshBVH, SpatialWorld, Heightfield, Scene, or analytic colliders.

import { clamp, computeBounds, entryTransform, eulerToQuat, mat4, quatNormalize, quatToEuler, warnUnknownKeys } from '../core/index.mjs';
import { buildTrimeshBVH, closestPoint } from './bvh.mjs';
import { checkNumber, checkVector, idSet } from './checks.mjs';
import { abs, hypot, max, min, quatToAxes, sqrt, toLocal, toWorld } from './math.mjs';

const SCRATCH_AXES = new Float32Array(9);
const SCRATCH_LOCAL = new Float32Array(3);
const SCRATCH_WORLD = new Float32Array(3);

/** Normalize a collider descriptor or engine object into a fast point query `(px, py, pz, out) -> signedDist`. */
function compileCollider(col, caller) {
  if (!col || typeof col !== 'object') return null;

  // HeightfieldCollider (from createHeightfieldCollider)
  if (typeof col.sample === 'function' && col.bounds) {
    const b = col.bounds;
    return (px, py, pz, out) => {
      const cx = clamp(px, b.minX, b.maxX);
      const cz = clamp(pz, b.minZ, b.maxZ);
      const s = col.sample(cx, cz);
      if (!s) return Infinity;
      const nx = s.normal[0], ny = s.normal[1], nz = s.normal[2];
      const dx = px - cx, dy = py - s.height, dz = pz - cz;
      const signed = dx * nx + dy * ny + dz * nz;
      out[0] = nx; out[1] = ny; out[2] = nz;
      if (px >= b.minX && px <= b.maxX && pz >= b.minZ && pz <= b.maxZ) return signed;
      return hypot(dx, max(0, dy), dz);
    };
  }

  // TrimeshBVH directly (uses angle-weighted pseudoNormal for exact inside/outside sign near sharp edges, 0 per-call allocs)
  if (col.bvhMin && col.triCount >= 0) {
    const bvh = col;
    const cpPt = new Float32Array(3);
    const cpOut = { point: new Float32Array(3), normal: new Float32Array(3), pseudoNormal: new Float32Array(3), distance: 0, dist: 0, triIndex: -1, u: 0, v: 0 };
    return (px, py, pz, out) => {
      cpPt[0] = px; cpPt[1] = py; cpPt[2] = pz;
      const cp = closestPoint(bvh, cpPt, cpOut);
      if (!cp) return Infinity;
      const pn = cp.pseudoNormal ?? cp.normal;
      const vx = px - cp.point[0], vy = py - cp.point[1], vz = pz - cp.point[2];
      const dotN = vx * pn[0] + vy * pn[1] + vz * pn[2];
      out[0] = pn[0]; out[1] = pn[1]; out[2] = pn[2];
      return dotN >= 0 ? cp.distance : -cp.distance;
    };
  }

  // Raw MeshData directly
  if (col.positions?.length >= 9 && !col.shape && !col.objects && typeof col.raycast !== 'function') {
    const bvh = buildTrimeshBVH(col.positions, col.indices ?? null);
    return compileCollider(bvh, caller);
  }

  // SpatialWorld / PhysicsWorld
  if (typeof col.raycast === 'function' && typeof col.sphereCast === 'function') {
    const world = col;
    return (px, py, pz, out, probeRadius = 0.08, ignoreSet = null) => {
      // Probe straight down from above the sample point for reliable floor/table/slope support
      const lift = max(0.15, probeRadius * 2.5);
      const down = world.raycast([px, py + lift, pz], [0, -1, 0], lift + 0.75, ignoreSet ? { ignore: ignoreSet } : null);
      if (down.hit) {
        const hitY = down.point[1];
        const nx = down.normal[0], ny = down.normal[1], nz = down.normal[2];
        const signed = (px - down.point[0]) * nx + (py - hitY) * ny + (pz - down.point[2]) * nz;
        out[0] = nx; out[1] = ny; out[2] = nz;
        return signed;
      }
      return Infinity;
    };
  }

  // GelatinScene -> one world-baked TrimeshBVH per object
  if (Array.isArray(col.objects)) {
    const bvhs = [];
    for (let i = 0; i < col.objects.length; i++) {
      const entry = col.objects[i];
      if (!entry || entry.visible === false || entry.collidable === false) continue;
      const mesh = entry.mesh;
      if (!mesh?.positions?.length) continue;
      const tf = entryTransform(entry, `${caller} scene object "${entry.id ?? i}"`);
      const m = tf.matrix;
      const src = mesh.positions;
      const worldPos = new Float32Array(src.length);
      for (let v = 0; v < src.length; v += 3) {
        const x = src[v], y = src[v + 1], z = src[v + 2];
        worldPos[v]     = m[0] * x + m[4] * y + m[8]  * z + m[12];
        worldPos[v + 1] = m[1] * x + m[5] * y + m[9]  * z + m[13];
        worldPos[v + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
      }
      let indices = mesh.indices ?? null;
      const det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);
      if (det < 0) {
        // Mirroring turns the triangles inside out, and the point query tells inside from outside by their winding.
        indices = indices ? new Uint32Array(indices) : Uint32Array.from({ length: src.length / 3 }, (_, k) => k);
        for (let t = 2; t < indices.length; t += 3) [indices[t - 1], indices[t]] = [indices[t], indices[t - 1]];
      }
      const bvh = buildTrimeshBVH(worldPos, indices);
      if (bvh.triCount > 0) bvhs.push(bvh);
    }
    const compiled = bvhs.map((b) => compileCollider(b, caller));
    const tmp = new Float32Array(3);
    return (px, py, pz, out) => {
      let best = Infinity;
      let bnx = 0, bny = 1, bnz = 0;
      for (let i = 0; i < compiled.length; i++) {
        const d = compiled[i](px, py, pz, tmp);
        if (d < best) {
          best = d;
          bnx = tmp[0]; bny = tmp[1]; bnz = tmp[2];
        }
      }
      out[0] = bnx; out[1] = bny; out[2] = bnz;
      return best;
    };
  }

  // Analytic primitive descriptors
  const shape = String(col.shape ?? 'plane').toLowerCase();
  if (shape === 'plane') {
    const nRaw = col.normal ?? [0, 1, 0];
    const nLen = hypot(nRaw[0], nRaw[1], nRaw[2]) || 1;
    const nx = nRaw[0] / nLen, ny = nRaw[1] / nLen, nz = nRaw[2] / nLen;
    const dOff = col.d != null ? Number(col.d) : Number(col.y ?? col.height ?? 0);
    return (px, py, pz, out) => {
      out[0] = nx; out[1] = ny; out[2] = nz;
      return px * nx + py * ny + pz * nz - dOff;
    };
  }
  if (shape === 'sphere') {
    const c = col.pos ?? col.center ?? [0, 0, 0];
    const cx = c[0], cy = c[1], cz = c[2];
    const r = max(1e-4, Number(col.radius ?? 0.5));
    return (px, py, pz, out) => {
      const dx = px - cx, dy = py - cy, dz = pz - cz;
      const d = hypot(dx, dy, dz);
      if (d > 1e-8) {
        out[0] = dx / d; out[1] = dy / d; out[2] = dz / d;
      } else {
        out[0] = 0; out[1] = 1; out[2] = 0;
      }
      return d - r;
    };
  }
  if (shape === 'box') {
    const c = col.pos ?? col.center ?? [0, 0, 0];
    const cx = c[0], cy = c[1], cz = c[2];
    const he = col.halfExtents
      ? [Number(col.halfExtents[0]), Number(col.halfExtents[1]), Number(col.halfExtents[2])]
      : col.size
        ? [Number(col.size[0]) * 0.5, Number(col.size[1]) * 0.5, Number(col.size[2]) * 0.5]
        : [0.5, 0.5, 0.5];
    const hx = max(1e-4, he[0]), hy = max(1e-4, he[1]), hz = max(1e-4, he[2]);
    let axes = null;
    if (col.quat || col.rot) {
      const q = col.quat ? quatNormalize(col.quat) : eulerToQuat(col.rot[0], col.rot[1], col.rot[2]);
      axes = new Float32Array(9);
      quatToAxes(q, 0, axes, 0);
    }
    return (px, py, pz, out) => {
      let lx = px - cx, ly = py - cy, lz = pz - cz;
      if (axes) {
        toLocal(axes, 0, lx, ly, lz, SCRATCH_LOCAL);
        lx = SCRATCH_LOCAL[0]; ly = SCRATCH_LOCAL[1]; lz = SCRATCH_LOCAL[2];
      }
      const qx = abs(lx) - hx, qy = abs(ly) - hy, pzAbs = abs(lz) - hz;
      const ox = max(qx, 0), oy = max(qy, 0), oz = max(pzAbs, 0);
      const outDist = hypot(ox, oy, oz);
      let nx = 0, ny = 1, nz = 0;
      let signed;
      if (outDist > 1e-8) {
        signed = outDist;
        nx = ox > 0 ? (lx >= 0 ? ox : -ox) / outDist : 0;
        ny = oy > 0 ? (ly >= 0 ? oy : -oy) / outDist : 0;
        nz = oz > 0 ? (lz >= 0 ? oz : -oz) / outDist : 0;
      } else {
        // Inside box: push out along nearest face
        if (qx >= qy && qx >= pzAbs) { signed = qx; nx = lx >= 0 ? 1 : -1; ny = 0; nz = 0; }
        else if (qy >= pzAbs) { signed = qy; nx = 0; ny = ly >= 0 ? 1 : -1; nz = 0; }
        else { signed = pzAbs; nx = 0; ny = 0; nz = lz >= 0 ? 1 : -1; }
      }
      if (axes) {
        toWorld(axes, 0, nx, ny, nz, SCRATCH_WORLD);
        out[0] = SCRATCH_WORLD[0]; out[1] = SCRATCH_WORLD[1]; out[2] = SCRATCH_WORLD[2];
      } else {
        out[0] = nx; out[1] = ny; out[2] = nz;
      }
      return signed;
    };
  }
  if (shape === 'capsule') {
    const c = col.pos ?? col.center ?? [0, 0, 0];
    const cx = c[0], cy = c[1], cz = c[2];
    const r = max(1e-4, Number(col.radius ?? 0.35));
    const hh = max(0, Number(col.halfHeight ?? (col.length != null ? col.length * 0.5 : 0.5)));
    let axes = null;
    if (col.quat || col.rot) {
      const q = col.quat ? quatNormalize(col.quat) : eulerToQuat(col.rot[0], col.rot[1], col.rot[2]);
      axes = new Float32Array(9);
      quatToAxes(q, 0, axes, 0);
    }
    return (px, py, pz, out) => {
      let lx = px - cx, ly = py - cy, lz = pz - cz;
      if (axes) {
        toLocal(axes, 0, lx, ly, lz, SCRATCH_LOCAL);
        lx = SCRATCH_LOCAL[0]; ly = SCRATCH_LOCAL[1]; lz = SCRATCH_LOCAL[2];
      }
      const cyClamped = clamp(ly, -hh, hh);
      const dx = lx, dy = ly - cyClamped, dz = lz;
      const d = hypot(dx, dy, dz);
      let nx = 0, ny = 1, nz = 0;
      if (d > 1e-8) { nx = dx / d; ny = dy / d; nz = dz / d; }
      if (axes) {
        toWorld(axes, 0, nx, ny, nz, SCRATCH_WORLD);
        out[0] = SCRATCH_WORLD[0]; out[1] = SCRATCH_WORLD[1]; out[2] = SCRATCH_WORLD[2];
      } else {
        out[0] = nx; out[1] = ny; out[2] = nz;
      }
      return d - r;
    };
  }
  if (shape === 'trimesh') {
    return compileCollider(col.bvh ?? col.mesh ?? col, caller);
  }
  throw new RangeError(`${caller}: unsupported collider shape "${shape}".`);
}

function normalizeColliders(colliders, groundY, caller) {
  const fns = [];
  if (groundY != null && Number.isFinite(groundY)) {
    fns.push(compileCollider({ shape: 'plane', normal: [0, 1, 0], y: groundY }, caller));
  }
  if (!colliders) return fns;
  const list = Array.isArray(colliders) ? colliders : [colliders];
  for (let i = 0; i < list.length; i++) {
    const fn = compileCollider(list[i], caller);
    if (fn) fns.push(fn);
  }
  return fns;
}

/** Build unique structural edge constraints and opposite-vertex isometric bending constraints from triangle indices. */
function buildClothConstraints(positions, indices) {
  const edgeMap = new Map();
  const edgeA = [];
  const edgeB = [];
  const edgeRest = [];
  const bendA = [];
  const bendB = [];
  const bendRest = [];

  const triCount = (indices.length / 3) | 0;
  const addEdge = (a, b, opp) => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = lo * 0x100000000 + hi;
    const prevOpp = edgeMap.get(key);
    if (prevOpp === undefined) {
      edgeMap.set(key, opp);
      const ax = positions[lo * 3], ay = positions[lo * 3 + 1], az = positions[lo * 3 + 2];
      const bx = positions[hi * 3], by = positions[hi * 3 + 1], bz = positions[hi * 3 + 2];
      const len = hypot(bx - ax, by - ay, bz - az);
      if (len > 1e-8) {
        edgeA.push(lo);
        edgeB.push(hi);
        edgeRest.push(len);
      }
    } else if (prevOpp >= 0 && prevOpp !== opp) {
      // Interior shared edge: add isometric bending constraint between opposite vertices
      edgeMap.set(key, -1); // prevent duplicate on non-manifold edges
      const ax = positions[prevOpp * 3], ay = positions[prevOpp * 3 + 1], az = positions[prevOpp * 3 + 2];
      const bx = positions[opp * 3], by = positions[opp * 3 + 1], bz = positions[opp * 3 + 2];
      const len = hypot(bx - ax, by - ay, bz - az);
      if (len > 1e-8) {
        bendA.push(prevOpp);
        bendB.push(opp);
        bendRest.push(len);
      }
    }
  };

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3];
    const i1 = indices[t * 3 + 1];
    const i2 = indices[t * 3 + 2];
    addEdge(i0, i1, i2);
    addEdge(i1, i2, i0);
    addEdge(i2, i0, i1);
  }

  return {
    edgeA: Uint32Array.from(edgeA),
    edgeB: Uint32Array.from(edgeB),
    edgeRest: Float32Array.from(edgeRest),
    bendA: Uint32Array.from(bendA),
    bendB: Uint32Array.from(bendB),
    bendRest: Float32Array.from(bendRest),
  };
}

/** Recompute smooth area-weighted vertex normals for a draped mesh. */
function computeSmoothNormals(positions, indices) {
  const vCount = (positions.length / 3) | 0;
  const normals = new Float32Array(vCount * 3);
  const triCount = (indices.length / 3) | 0;
  for (let t = 0; t < triCount; t++) {
    const ia = indices[t * 3] * 3, ib = indices[t * 3 + 1] * 3, ic = indices[t * 3 + 2] * 3;
    const ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2];
    const e1x = positions[ib] - ax, e1y = positions[ib + 1] - ay, e1z = positions[ib + 2] - az;
    const e2x = positions[ic] - ax, e2y = positions[ic + 1] - ay, e2z = positions[ic + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    normals[ia] += nx; normals[ia + 1] += ny; normals[ia + 2] += nz;
    normals[ib] += nx; normals[ib + 1] += ny; normals[ib + 2] += nz;
    normals[ic] += nx; normals[ic + 1] += ny; normals[ic + 2] += nz;
  }
  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const l = hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (l > 1e-12) {
      normals[o] /= l; normals[o + 1] /= l; normals[o + 2] /= l;
    } else {
      normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
    }
  }
  return normals;
}

const DRAPE_CLOTH_KEYS = [
  'steps', 'duration', 'dt', 'substeps', 'iterations', 'gravity', 'wind', 'damping',
  'stretchCompliance', 'bendCompliance', 'friction', 'thickness', 'density', 'pins',
  'settleSpeed', 'settleThreshold', 'minSteps', 'inPlace', 'groundY',
];
const DROP_TO_REST_KEYS = [
  'pos', 'rot', 'quat', 'scale', 'gravity', 'dt', 'maxSteps', 'maxSeconds', 'iterations',
  'friction', 'restitution', 'linearDamping', 'angularDamping', 'settleVel', 'settleAngVel',
  'skin', 'allowRotation', 'ignore', 'groundY',
];

function readGravity(raw, who) {
  if (raw === undefined) return [0, -9.81, 0];
  if (typeof raw === 'number') return [0, checkNumber(raw, who, 'gravity'), 0];
  return checkVector(raw, who, 'gravity');
}

/**
 * Substepped XPBD cloth simulation (Macklin et al., SCA 2019).
 * Compliance `alpha` is scaled by `1 / h^2`, making material stiffness independent of iteration count.
 *
 * @param {object} mesh - Indexed triangle `MeshData` (`{ positions, indices, ... }`)
 * @param {object | object[]} [colliders=[]] - Analytic colliders, `TrimeshBVH`, `MeshData`, `HeightfieldCollider`, `SpatialWorld`, or `Scene`
 * @param {object} [opts={}]
 */
export function drapeCloth(mesh, colliders = [], opts = {}) {
  const who = 'drapeCloth()';
  if (!mesh?.positions?.length || !mesh?.indices?.length) {
    throw new TypeError(`${who}: expected an indexed triangle MeshData with positions and indices.`);
  }
  const srcPos = mesh.positions instanceof Float32Array ? mesh.positions : new Float32Array(mesh.positions);
  const indices = mesh.indices instanceof Uint32Array || mesh.indices instanceof Uint16Array
    ? mesh.indices
    : new Uint32Array(mesh.indices);
  const vCount = (srcPos.length / 3) | 0;
  if (vCount < 3 || indices.length < 3) {
    throw new RangeError(`${who}: mesh needs at least 3 vertices and 1 triangle.`);
  }

  warnUnknownKeys(opts, DRAPE_CLOTH_KEYS, who);
  const gravity = readGravity(opts.gravity, who);
  const wind = opts.wind ? checkVector(opts.wind, who, 'wind') : null;
  const dt = opts.dt != null ? checkNumber(opts.dt, who, 'dt', 1e-4) : 1 / 60;
  const steps = opts.steps != null
    ? Math.max(1, Math.round(checkNumber(opts.steps, who, 'steps', 1)))
    : opts.duration != null
      ? Math.max(1, Math.round(checkNumber(opts.duration, who, 'duration', dt) / dt))
      : 90;
  const substeps = Math.max(1, Math.round(opts.substeps != null ? checkNumber(opts.substeps, who, 'substeps', 1) : 10));
  const iterations = Math.max(1, Math.round(opts.iterations != null ? checkNumber(opts.iterations, who, 'iterations', 1) : 1));
  const stretchCompliance = opts.stretchCompliance != null ? checkNumber(opts.stretchCompliance, who, 'stretchCompliance', 0) : 0;
  const bendCompliance = opts.bendCompliance != null ? checkNumber(opts.bendCompliance, who, 'bendCompliance', 0) : 1e-3;
  const damping = opts.damping != null ? checkNumber(opts.damping, who, 'damping', 0) : 1.5;
  const thickness = opts.thickness != null ? checkNumber(opts.thickness, who, 'thickness', 0) : 0.008;
  const friction = clamp(opts.friction != null ? checkNumber(opts.friction, who, 'friction', 0) : 0.45, 0, 1);
  const density = opts.density != null ? checkNumber(opts.density, who, 'density', 1e-4) : 0.35;
  const settleSpeed = opts.settleSpeed != null
    ? checkNumber(opts.settleSpeed, who, 'settleSpeed', 0)
    : opts.settleThreshold != null
      ? checkNumber(opts.settleThreshold, who, 'settleThreshold', 0)
      : 5e-3;
  const minSteps = Math.min(steps, Math.max(1, Math.round(opts.minSteps ?? Math.min(12, steps))));

  const pos = opts.inPlace ? srcPos : new Float32Array(srcPos);
  const startPos = opts.inPlace ? new Float32Array(srcPos) : srcPos;
  const prevPos = new Float32Array(pos);
  const vel = new Float32Array(vCount * 3);

  // Compute area-weighted vertex masses + pinned mask
  const mass = new Float32Array(vCount);
  const triCount = (indices.length / 3) | 0;
  for (let t = 0; t < triCount; t++) {
    const ia = indices[t * 3], ib = indices[t * 3 + 1], ic = indices[t * 3 + 2];
    const ax = pos[ia * 3], ay = pos[ia * 3 + 1], az = pos[ia * 3 + 2];
    const e1x = pos[ib * 3] - ax, e1y = pos[ib * 3 + 1] - ay, e1z = pos[ib * 3 + 2] - az;
    const e2x = pos[ic * 3] - ax, e2y = pos[ic * 3 + 1] - ay, e2z = pos[ic * 3 + 2] - az;
    const area = 0.5 * hypot(e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x);
    const share = max(1e-6, (area * density) / 3);
    mass[ia] += share; mass[ib] += share; mass[ic] += share;
  }

  const invMass = new Float32Array(vCount);
  const pinSet = new Set();
  if (typeof opts.pins === 'function') {
    for (let i = 0; i < vCount; i++) {
      if (opts.pins(i, pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2])) pinSet.add(i);
    }
  } else if (opts.pins) {
    for (const idx of opts.pins) {
      if (Number.isInteger(idx) && idx >= 0 && idx < vCount) pinSet.add(idx);
    }
  }
  for (let i = 0; i < vCount; i++) {
    invMass[i] = pinSet.has(i) ? 0 : (mass[i] > 1e-8 ? 1 / mass[i] : 1);
  }

  const { edgeA, edgeB, edgeRest, bendA, bendB, bendRest } = buildClothConstraints(pos, indices);
  const edgeLambda = new Float32Array(edgeA.length);
  const bendLambda = new Float32Array(bendA.length);
  const colliderFns = normalizeColliders(colliders, opts.groundY, who);

  const h = dt / substeps;
  const invH = 1 / h;
  const invH2 = invH * invH;
  const alphaStretch = stretchCompliance * invH2;
  const alphaBend = bendCompliance * invH2;
  const dampFactor = Math.exp(-damping * h);
  const colNormal = [0, 1, 0];

  const gx = gravity[0] + (wind ? wind[0] : 0);
  const gy = gravity[1] + (wind ? wind[1] : 0);
  const gz = gravity[2] + (wind ? wind[2] : 0);

  let stepsRun = 0;
  let settled = false;
  let kineticEnergy = 0;

  for (let step = 0; step < steps; step++) {
    stepsRun++;
    for (let sub = 0; sub < substeps; sub++) {
      // 1. Semi-implicit prediction
      for (let i = 0; i < vCount; i++) {
        const w = invMass[i];
        const o = i * 3;
        prevPos[o] = pos[o]; prevPos[o + 1] = pos[o + 1]; prevPos[o + 2] = pos[o + 2];
        if (w === 0) continue;
        const vx = (vel[o] + gx * h) * dampFactor;
        const vy = (vel[o + 1] + gy * h) * dampFactor;
        const vz = (vel[o + 2] + gz * h) * dampFactor;
        vel[o] = vx; vel[o + 1] = vy; vel[o + 2] = vz;
        pos[o] += vx * h;
        pos[o + 1] += vy * h;
        pos[o + 2] += vz * h;
      }

      // 2. Reset XPBD Lagrange multipliers for this substep
      edgeLambda.fill(0);
      bendLambda.fill(0);

      // 3. XPBD constraint projection
      for (let iter = 0; iter < iterations; iter++) {
        // Distance constraints
        for (let e = 0; e < edgeA.length; e++) {
          const a = edgeA[e], b = edgeB[e];
          const wA = invMass[a], wB = invMass[b];
          const wSum = wA + wB;
          if (wSum === 0) continue;
          const oa = a * 3, ob = b * 3;
          const dx = pos[ob] - pos[oa], dy = pos[ob + 1] - pos[oa + 1], dz = pos[ob + 2] - pos[oa + 2];
          const d = hypot(dx, dy, dz);
          if (d <= 1e-8) continue;
          const C = d - edgeRest[e];
          const dLambda = (-C - alphaStretch * edgeLambda[e]) / (wSum + alphaStretch);
          edgeLambda[e] += dLambda;
          const s = dLambda / d;
          if (wA > 0) {
            const sA = wA * s;
            pos[oa] -= dx * sA; pos[oa + 1] -= dy * sA; pos[oa + 2] -= dz * sA;
          }
          if (wB > 0) {
            const sB = wB * s;
            pos[ob] += dx * sB; pos[ob + 1] += dy * sB; pos[ob + 2] += dz * sB;
          }
        }

        // Isometric bending constraints
        if (bendA.length > 0 && bendCompliance < 1e9) {
          for (let e = 0; e < bendA.length; e++) {
            const a = bendA[e], b = bendB[e];
            const wA = invMass[a], wB = invMass[b];
            const wSum = wA + wB;
            if (wSum === 0) continue;
            const oa = a * 3, ob = b * 3;
            const dx = pos[ob] - pos[oa], dy = pos[ob + 1] - pos[oa + 1], dz = pos[ob + 2] - pos[oa + 2];
            const d = hypot(dx, dy, dz);
            if (d <= 1e-8) continue;
            const C = d - bendRest[e];
            const dLambda = (-C - alphaBend * bendLambda[e]) / (wSum + alphaBend);
            bendLambda[e] += dLambda;
            const s = dLambda / d;
            if (wA > 0) {
              const sA = wA * s;
              pos[oa] -= dx * sA; pos[oa + 1] -= dy * sA; pos[oa + 2] -= dz * sA;
            }
            if (wB > 0) {
              const sB = wB * s;
              pos[ob] += dx * sB; pos[ob + 1] += dy * sB; pos[ob + 2] += dz * sB;
            }
          }
        }

        // Collider projection + Coulomb friction
        if (colliderFns.length > 0) {
          for (let i = 0; i < vCount; i++) {
            if (invMass[i] === 0) continue;
            const o = i * 3;
            for (let c = 0; c < colliderFns.length; c++) {
              const sd = colliderFns[c](pos[o], pos[o + 1], pos[o + 2], colNormal);
              if (sd < thickness) {
                const depth = thickness - sd;
                const nx = colNormal[0], ny = colNormal[1], nz = colNormal[2];
                pos[o] += nx * depth;
                pos[o + 1] += ny * depth;
                pos[o + 2] += nz * depth;
                if (friction > 0) {
                  const mx = pos[o] - prevPos[o], my = pos[o + 1] - prevPos[o + 1], mz = pos[o + 2] - prevPos[o + 2];
                  const mn = mx * nx + my * ny + mz * nz;
                  const tx = mx - nx * mn, ty = my - ny * mn, tz = mz - nz * mn;
                  const tLen = hypot(tx, ty, tz);
                  if (tLen > 1e-8) {
                    const slip = min(1, (friction * depth) / tLen);
                    pos[o] -= tx * slip;
                    pos[o + 1] -= ty * slip;
                    pos[o + 2] -= tz * slip;
                  }
                }
              }
            }
          }
        }
      }

      // 4. XPBD velocity derivation
      for (let i = 0; i < vCount; i++) {
        const o = i * 3;
        if (invMass[i] === 0) {
          vel[o] = vel[o + 1] = vel[o + 2] = 0;
        } else {
          vel[o] = (pos[o] - prevPos[o]) * invH;
          vel[o + 1] = (pos[o + 1] - prevPos[o + 1]) * invH;
          vel[o + 2] = (pos[o + 2] - prevPos[o + 2]) * invH;
        }
      }
    }

    // Check settle convergence once minimum steps elapsed
    let maxSpeed = 0;
    kineticEnergy = 0;
    for (let i = 0; i < vCount; i++) {
      if (invMass[i] === 0) continue;
      const o = i * 3;
      const spSq = vel[o] * vel[o] + vel[o + 1] * vel[o + 1] + vel[o + 2] * vel[o + 2];
      kineticEnergy += 0.5 * mass[i] * spSq;
      const sp = sqrt(spSq);
      if (sp > maxSpeed) maxSpeed = sp;
    }
    if (stepsRun >= minSteps && maxSpeed <= settleSpeed) {
      settled = true;
      break;
    }
  }

  let maxDisplacement = 0;
  for (let i = 0; i < vCount; i++) {
    const o = i * 3;
    const d = hypot(pos[o] - startPos[o], pos[o + 1] - startPos[o + 1], pos[o + 2] - startPos[o + 2]);
    if (d > maxDisplacement) maxDisplacement = d;
  }

  const normals = computeSmoothNormals(pos, indices);
  const bounds = computeBounds(pos);
  const outMesh = opts.inPlace
    ? Object.assign(mesh, { positions: pos, normals, bounds })
    : { ...mesh, positions: pos, normals, bounds };

  return {
    mesh: outMesh,
    positions: pos,
    normals,
    stepsRun,
    constraintCount: edgeA.length + bendA.length,
    maxDisplacement,
    settled,
    kineticEnergy,
  };
}

/**
 * Contact points tested per step: spread over the whole body, and for each surface it touches the vertices it would rest
 * on there in its pose of that step.
 */
const SPREAD_SAMPLES = 64;
const LATE_SAMPLES = 32; // room for vertices that are found inside a collider once the body lies calm
const SUNK_IN = 0.002; // metres a calm vertex may be inside a collider before it becomes a sample
const SPREAD_POOL = 4096; // the spread is picked from this many vertices, whatever the mesh has
const REST_SAMPLES = 9;
const REST_LEAN = 0.05;
const SAME_POINT = 1e-8; // squared distance below which two vertices are one: a point that counts twice pushes twice, and tilts the body
const REST_STILL = 0.002; // no new search while the direction has turned less than this
const REST_DRIFT = 0.1; // no new search of all vertices while the direction has turned less than this
const REST_SIDES = 3; // a floor and two walls
const SAME_SIDE = 0.99; // contact normals with a larger dot product belong to one surface
const SIDE_STEPS = 30; // a surface is forgotten when it was not touched for this many steps

/** The vertex farthest along a direction, as an offset into `points`. */
function supportVertex(points, dx, dy, dz) {
  let best = -Infinity, at = 0;
  for (let i = 0; i < points.length; i += 3) {
    const d = points[i] * dx + points[i + 1] * dy + points[i + 2] * dz;
    if (d > best) { best = d; at = i; }
  }
  return at;
}

/**
 * Compact local-space contact samples of a MeshData or box halfExtents. `sampleIds` names the vertex or box point behind
 * each sample. For a mesh, `createRestSearch()` returns a function that finds the vertices that touch a plane first when
 * the body moves along a local direction, and `addRest(found, count)` writes them behind the first `count` samples and
 * returns the new count.
 */
function buildRigidContactSamples(mesh, halfExtents, scale) {
  const sx = scale[0], sy = scale[1], sz = scale[2];
  if (mesh?.positions?.length >= 9) {
    const b = mesh.bounds ?? computeBounds(mesh.positions);
    const vCount = (mesh.positions.length / 3) | 0;
    const points = new Float32Array(vCount * 3);
    let reach = 0;
    for (let i = 0; i < points.length; i += 3) {
      points[i] = mesh.positions[i] * sx; points[i + 1] = mesh.positions[i + 1] * sy; points[i + 2] = mesh.positions[i + 2] * sz;
      const r = points[i] * points[i] + points[i + 1] * points[i + 1] + points[i + 2] * points[i + 2];
      if (r > reach) reach = r;
    }
    reach = sqrt(reach);
    const samples = new Float32Array((SPREAD_SAMPLES + LATE_SAMPLES + REST_SAMPLES * REST_SIDES) * 3);
    const sampleIds = new Uint32Array(samples.length / 3);
    let sampleCount = 0;

    const putSample = (at, s) => {
      samples[s * 3] = points[at]; samples[s * 3 + 1] = points[at + 1]; samples[s * 3 + 2] = points[at + 2];
      sampleIds[s] = at;
    };
    // Squared distance from a vertex to one sample, and to the nearest of the first `count`.
    const gapTo = (at, s) => {
      const dx = points[at] - samples[s * 3], dy = points[at + 1] - samples[s * 3 + 1], dz = points[at + 2] - samples[s * 3 + 2];
      return dx * dx + dy * dy + dz * dz;
    };
    const nearestGap = (at, count) => {
      let gap = Infinity;
      for (let s = 0; s < count; s++) gap = min(gap, gapTo(at, s));
      return gap;
    };
    // The extremes towards the corners, edges and faces of a cube, then whichever vertex is farthest from the samples
    // so far, until all are in or the budget is used. On a step a body also rests on vertices that are not its lowest, and
    // only the spread tests those: one left out can sink in as deep as its distance to the next sample.
    const cell = max(1e-3, hypot(b.size[0] * sx, b.size[1] * sy, b.size[2] * sz) * 0.04);
    for (const axes of [3, 2, 1]) {
      for (let d = 0; d < 27; d++) {
        const dx = (d % 3) - 1, dy = (((d / 3) | 0) % 3) - 1, dz = ((d / 9) | 0) - 1;
        if (abs(dx) + abs(dy) + abs(dz) !== axes) continue;
        const at = supportVertex(points, dx, dy, dz);
        if (nearestGap(at, sampleCount) > cell * cell) putSample(at, sampleCount++);
      }
    }
    const stride = Math.ceil(vCount / SPREAD_POOL) * 3;
    const gaps = Float32Array.from({ length: Math.ceil(points.length / stride) }, (_, k) => nearestGap(k * stride, sampleCount));
    while (sampleCount < SPREAD_SAMPLES) {
      let far = 0;
      for (let k = 1; k < gaps.length; k++) if (gaps[k] > gaps[far]) far = k;
      if (!(gaps[far] > SAME_POINT)) break;
      putSample(far * stride, sampleCount);
      for (let k = 0; k < gaps.length; k++) gaps[k] = min(gaps[k], gapTo(k * stride, sampleCount));
      sampleCount++;
    }

    // The vertex farthest along the direction, and along that direction leaned a little to 8 sides: the corners of a flat
    // face, both ends of a lying cylinder, the lowest patch of a sphere. A search of all vertices keeps the ones in
    // `front`: no other vertex can be the farthest before the direction has turned by REST_DRIFT.
    const depth = (at, dx, dy, dz) => points[at] * dx + points[at + 1] * dy + points[at + 2] * dz;
    const leanU = Float64Array.from({ length: REST_SAMPLES }, (_, k) => (k > 0 ? Math.cos((k * Math.PI) / 4) * REST_LEAN : 0));
    const leanV = Float64Array.from({ length: REST_SAMPLES }, (_, k) => (k > 0 ? Math.sin((k * Math.PI) / 4) * REST_LEAN : 0));
    const createRestSearch = () => {
      const best = new Float64Array(REST_SAMPLES);
      const found = new Uint32Array(REST_SAMPLES);
      const front = new Uint32Array(vCount);
      let frontCount = 0;
      let lx = 0, ly = 0, lz = 0; // direction of the last search
      let ax = 0, ay = 0, az = 0; // direction of the last search of all vertices
      return (dx, dy, dz) => {
        if (hypot(dx - lx, dy - ly, dz - lz) < REST_STILL) return found;
        lx = dx; ly = dy; lz = dz;
        if (hypot(dx - ax, dy - ay, dz - az) > REST_DRIFT) {
          ax = dx; ay = dy; az = dz;
          const enough = depth(supportVertex(points, dx, dy, dz), dx, dy, dz) - 2 * (REST_LEAN + REST_DRIFT) * reach;
          frontCount = 0;
          for (let i = 0; i < points.length; i += 3) if (depth(i, dx, dy, dz) >= enough) front[frontCount++] = i;
        }
        let ux = 0, uy = dz, uz = -dy; // across it: its cross product with x, or with y when it is close to x
        if (abs(dx) > 0.7) { ux = -dz; uy = 0; uz = dx; }
        const uLen = hypot(ux, uy, uz) || 1;
        ux /= uLen; uy /= uLen; uz /= uLen;
        const vx = dy * uz - dz * uy, vy = dz * ux - dx * uz, vz = dx * uy - dy * ux;
        const enough = depth(found[0], dx, dy, dz) - 2 * REST_LEAN * reach; // leaning cannot bring a vertex above this to the front
        best.fill(-Infinity);
        for (let n = 0; n < frontCount; n++) {
          const i = front[n];
          const d = depth(i, dx, dy, dz);
          if (d < enough) continue;
          const du = depth(i, ux, uy, uz), dv = depth(i, vx, vy, vz);
          for (let k = 0; k < REST_SAMPLES; k++) {
            const lean = d + du * leanU[k] + dv * leanV[k];
            if (lean > best[k]) { best[k] = lean; found[k] = i; }
          }
        }
        return found;
      };
    };
    const addRest = (found, count) => {
      for (let k = 0; k < REST_SAMPLES; k++) {
        let s = 0;
        while (s < count && gapTo(found[k], s) >= SAME_POINT) s++;
        if (s === count) putSample(found[k], count++);
      }
      return count;
    };
    return {
      samples,
      sampleIds,
      sampleCount,
      // The spread already holds every point of a mesh with few vertices, like a plain box.
      createRestSearch: stride === 3 && gaps.every((gap) => gap < SAME_POINT) ? null : createRestSearch,
      addRest, points, stride, putSample,
      halfExtents: [max(1e-3, b.size[0] * 0.5 * abs(sx)), max(1e-3, b.size[1] * 0.5 * abs(sy)), max(1e-3, b.size[2] * 0.5 * abs(sz))],
    };
  }
  const hx = max(1e-3, halfExtents[0] * abs(sx));
  const hy = max(1e-3, halfExtents[1] * abs(sy));
  const hz = max(1e-3, halfExtents[2] * abs(sz));
  // 8 box corners + 6 face centers = 14 exact support points
  const samples = new Float32Array([
    -hx, -hy, -hz,  hx, -hy, -hz, -hx, -hy,  hz,  hx, -hy,  hz,
    -hx,  hy, -hz,  hx,  hy, -hz, -hx,  hy,  hz,  hx,  hy,  hz,
      0, -hy,   0,   0,  hy,   0, -hx,   0,   0,  hx,   0,   0,
      0,   0, -hz,   0,   0,  hz,
  ]);
  const sampleIds = [...Array(samples.length / 3).keys()];
  return { samples, sampleIds, sampleCount: sampleIds.length, halfExtents: [hx, hy, hz] };
}

/**
 * Build-time prop settle (`dropToRest`): drops a mesh or box under gravity and settles it
 * naturally (including rotational tilting on sloped or uneven surfaces) onto a `SpatialWorld`,
 * `TrimeshBVH`, `HeightfieldCollider`, `MeshData`, `Scene`, or analytic colliders.
 *
 * @param {object} meshOrBox - `MeshData`, `{ mesh, pos?, rot?, quat?, scale? }`, or `{ halfExtents|size, pos?, rot?, quat?, scale? }`
 * @param {object | object[]} worldOrBvh - World, BVH, Heightfield, Scene, MeshData, or collider(s)
 * @param {object} [opts={}]
 */
export function dropToRest(meshOrBox, worldOrBvh, opts = {}) {
  const who = 'dropToRest()';
  if (!meshOrBox || typeof meshOrBox !== 'object') {
    throw new TypeError(`${who}: expected a MeshData or { mesh | halfExtents | size, pos?, rot?, quat? } descriptor.`);
  }
  const isRawMesh = Boolean(meshOrBox.positions?.length && !meshOrBox.mesh);
  const mesh = isRawMesh ? meshOrBox : (meshOrBox.mesh ?? null);
  const rawScale = opts.scale ?? meshOrBox.scale ?? [1, 1, 1];
  const scale = typeof rawScale === 'number' ? [rawScale, rawScale, rawScale] : checkVector(rawScale, who, 'scale');
  let halfExtents = [0.5, 0.5, 0.5];
  if (meshOrBox.halfExtents) halfExtents = checkVector(meshOrBox.halfExtents, who, 'halfExtents');
  else if (meshOrBox.size) {
    const s = typeof meshOrBox.size === 'number' ? [meshOrBox.size, meshOrBox.size, meshOrBox.size] : checkVector(meshOrBox.size, who, 'size');
    halfExtents = [s[0] * 0.5, s[1] * 0.5, s[2] * 0.5];
  }

  const posArr = checkVector(opts.pos ?? meshOrBox.pos ?? [0, 1, 0], who, 'pos');
  let q = opts.quat ?? meshOrBox.quat ?? null;
  if (q) q = quatNormalize(q);
  else if (opts.rot ?? meshOrBox.rot) {
    const r = checkVector(opts.rot ?? meshOrBox.rot, who, 'rot');
    q = eulerToQuat(r[0], r[1], r[2]);
  } else {
    q = [0, 0, 0, 1];
  }

  warnUnknownKeys(opts, DROP_TO_REST_KEYS, who);
  const gravity = readGravity(opts.gravity, who);
  const dt = opts.dt != null ? checkNumber(opts.dt, who, 'dt', 1e-4) : 1 / 120;
  const maxSeconds = opts.maxSeconds != null ? checkNumber(opts.maxSeconds, who, 'maxSeconds', dt) : 4.0;
  const maxSteps = opts.maxSteps != null
    ? Math.max(1, Math.round(checkNumber(opts.maxSteps, who, 'maxSteps', 1)))
    : Math.max(1, Math.round(maxSeconds / dt));
  const iterations = opts.iterations != null ? Math.max(1, Math.round(checkNumber(opts.iterations, who, 'iterations', 1))) : 8;
  const linearDamping = opts.linearDamping != null ? checkNumber(opts.linearDamping, who, 'linearDamping', 0) : 2.5;
  const angularDamping = opts.angularDamping != null ? checkNumber(opts.angularDamping, who, 'angularDamping', 0) : 6.0;
  const friction = clamp(opts.friction != null ? checkNumber(opts.friction, who, 'friction', 0) : 0.75, 0, 1);
  const restitution = clamp(opts.restitution != null ? checkNumber(opts.restitution, who, 'restitution', 0) : 0.05, 0, 1);
  const settleVel = opts.settleVel != null ? checkNumber(opts.settleVel, who, 'settleVel', 0) : 0.015;
  const settleAngVel = opts.settleAngVel != null ? checkNumber(opts.settleAngVel, who, 'settleAngVel', 0) : 0.04;
  const skin = opts.skin != null ? checkNumber(opts.skin, who, 'skin', 0) : 0.002;
  const allowRotation = opts.allowRotation !== false;
  const ignoreSet = idSet(opts.ignore);

  const colliderFns = normalizeColliders(worldOrBvh, opts.groundY, who);
  if (colliderFns.length === 0) {
    throw new RangeError(`${who}: provide a world, BVH, Heightfield, Scene, collider, or opts.groundY.`);
  }

  let { samples, sampleIds, sampleCount, createRestSearch, addRest, points, stride, putSample, halfExtents: he } = buildRigidContactSamples(mesh, halfExtents, scale);

  // Inverse mass & principal box inertia (m = 1)
  const invMass = 1.0;
  const ix = Math.max(1e-4, (he[1] * he[1] + he[2] * he[2]) / 3);
  const iy = Math.max(1e-4, (he[0] * he[0] + he[2] * he[2]) / 3);
  const iz = Math.max(1e-4, (he[0] * he[0] + he[1] * he[1]) / 3);
  const invIx = allowRotation ? 1 / ix : 0;
  const invIy = allowRotation ? 1 / iy : 0;
  const invIz = allowRotation ? 1 / iz : 0;

  let px = posArr[0], py = posArr[1], pz = posArr[2];
  let qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  let vx = 0, vy = 0, vz = 0;
  let wx = 0, wy = 0, wz = 0;

  const linDamp = Math.exp(-linearDamping * dt);
  const angDamp = Math.exp(-angularDamping * dt);
  const colN = [0, 1, 0];
  const worldSample = [0, 0, 0];
  let settled = false;
  let calmStreak = 0;
  let steps = 0;
  let restNormal = [0, 1, 0];
  let lastSupportPoints = [];
  let minClearance = Infinity;
  // The surfaces a mesh touches. Each has its own resting vertices: one search along their mean would miss both walls of a ditch.
  let sides = createRestSearch ? [{ normal: restNormal, step: 0, search: createRestSearch() }] : [];
  // How hard each sample was pushed in the last step. A body at rest needs the same pushes again. Started from zero every
  // time, the few solver passes always leave the same small spin, so the body creeps along and never settles.
  const pushes = new Map();

  const evalPoint = (x, y, z, outN) => {
    let best = Infinity;
    let bnx = 0, bny = 1, bnz = 0;
    const tmp = [0, 1, 0];
    for (let c = 0; c < colliderFns.length; c++) {
      const d = colliderFns[c](x, y, z, tmp, skin * 4, ignoreSet);
      if (d < best) {
        best = d;
        bnx = tmp[0]; bny = tmp[1]; bnz = tmp[2];
      }
    }
    outN[0] = bnx; outN[1] = bny; outN[2] = bnz;
    return best;
  };

  for (let step = 0; step < maxSteps; step++) {
    steps++;
    // Integrate velocities & pose
    vx = (vx + gravity[0] * dt) * linDamp;
    vy = (vy + gravity[1] * dt) * linDamp;
    vz = (vz + gravity[2] * dt) * linDamp;
    wx *= angDamp; wy *= angDamp; wz *= angDamp;

    px += vx * dt;
    py += vy * dt;
    pz += vz * dt;

    if (allowRotation) {
      const wLen = hypot(wx, wy, wz);
      if (wLen > 1e-8) {
        const half = 0.5 * dt;
        const dqx = half * (wx * qw + wy * qz - wz * qy);
        const dqy = half * (wy * qw + wz * qx - wx * qz);
        const dqz = half * (wz * qw + wx * qy - wy * qx);
        const dqw = half * (-wx * qx - wy * qy - wz * qz);
        qx += dqx; qy += dqy; qz += dqz; qw += dqw;
        const qLen = hypot(qx, qy, qz, qw) || 1;
        qx /= qLen; qy /= qLen; qz /= qLen; qw /= qLen;
      }
    }

    // Contact resolution: detect active contacts, solve Gauss-Seidel velocity impulses, then project out penetration cleanly.
    quatToAxes([qx, qy, qz, qw], 0, SCRATCH_AXES, 0);
    const r00 = SCRATCH_AXES[0], r01 = SCRATCH_AXES[3], r02 = SCRATCH_AXES[6];
    const r10 = SCRATCH_AXES[1], r11 = SCRATCH_AXES[4], r12 = SCRATCH_AXES[7];
    const r20 = SCRATCH_AXES[2], r21 = SCRATCH_AXES[5], r22 = SCRATCH_AXES[8];
    const I00 = r00 * r00 * invIx + r01 * r01 * invIy + r02 * r02 * invIz;
    const I01 = r00 * r10 * invIx + r01 * r11 * invIy + r02 * r12 * invIz;
    const I02 = r00 * r20 * invIx + r01 * r21 * invIy + r02 * r22 * invIz;
    const I11 = r10 * r10 * invIx + r11 * r11 * invIy + r12 * r12 * invIz;
    const I12 = r10 * r20 * invIx + r11 * r21 * invIy + r12 * r22 * invIz;
    const I22 = r20 * r20 * invIx + r21 * r21 * invIy + r22 * r22 * invIz;

    const active = [];
    let sumNx = 0, sumNy = 0, sumNz = 0;
    let deepestPen = 0;
    let deepNx = 0, deepNy = 1, deepNz = 0;
    minClearance = Infinity;
    lastSupportPoints = [];

    let testCount = sampleCount;
    for (const { normal, search } of sides) {
      toLocal(SCRATCH_AXES, 0, -normal[0], -normal[1], -normal[2], SCRATCH_LOCAL);
      testCount = addRest(search(SCRATCH_LOCAL[0], SCRATCH_LOCAL[1], SCRATCH_LOCAL[2]), testCount);
    }
    for (let s = 0; s < testCount; s++) {
      const so = s * 3;
      toWorld(SCRATCH_AXES, 0, samples[so], samples[so + 1], samples[so + 2], worldSample);
      const rx = worldSample[0], ry = worldSample[1], rz = worldSample[2];
      const sxW = px + rx, syW = py + ry, szW = pz + rz;
      const sd = evalPoint(sxW, syW, szW, colN);
      if (sd < minClearance) minClearance = sd;
      if (sd >= skin) continue;

      const pen = skin - sd;
      const nx = colN[0], ny = colN[1], nz = colN[2];
      sumNx += nx; sumNy += ny; sumNz += nz;
      lastSupportPoints.push([sxW, syW, szW]);
      if (pen > deepestPen) { deepestPen = pen; deepNx = nx; deepNy = ny; deepNz = nz; }
      active.push({ rx, ry, rz, nx, ny, nz, pen, id: sampleIds[s], push: pushes.get(sampleIds[s]) ?? 0 });
    }
    pushes.clear();

    const contactCount = active.length;
    if (contactCount > 0) {
      // Catto sequential impulse with accumulated normal impulse clamping & alternating sweep order
      // (eliminates corner-to-corner asymmetry and micro-bounce on flat multi-point supports).
      // Pass -1 repeats the pushes of the last step, the others correct them. Friction has to act in it too, or a body on a
      // slope creeps when there are few passes. The last pass goes without, so that there is as much friction as `iterations` say.
      const accN = new Float64Array(contactCount);
      for (let pass = -1; pass < iterations; pass++) {
        const rev = (pass & 1) === 1;
        for (let k = 0; k < contactCount; k++) {
          const ci = rev ? contactCount - 1 - k : k;
          const { rx, ry, rz, nx, ny, nz } = active[ci];
          const vpx = vx + (wy * rz - wz * ry);
          const vpy = vy + (wz * rx - wx * rz);
          const vpz = vz + (wx * ry - wy * rx);
          const vn = vpx * nx + vpy * ny + vpz * nz;

          const rnx = ry * nz - rz * ny;
          const rny = rz * nx - rx * nz;
          const rnz = rx * ny - ry * nx;
          const irnx = I00 * rnx + I01 * rny + I02 * rnz;
          const irny = I01 * rnx + I11 * rny + I12 * rnz;
          const irnz = I02 * rnx + I12 * rny + I22 * rnz;
          const angTerm = (irny * rz - irnz * ry) * nx + (irnz * rx - irnx * rz) * ny + (irnx * ry - irny * rx) * nz;
          const effMass = invMass + max(0, angTerm);

          const e = pass === 0 && vn < -0.5 ? restitution : 0;
          const dJn = -(1 + e) * vn / max(1e-6, effMass);
          const oldJn = accN[ci];
          const newJn = pass < 0 ? active[ci].push : max(0, oldJn + dJn);
          const jn = newJn - oldJn;
          accN[ci] = newJn;
          if (jn !== 0) {
            vx += nx * jn * invMass;
            vy += ny * jn * invMass;
            vz += nz * jn * invMass;
            if (allowRotation) {
              wx += irnx * jn;
              wy += irny * jn;
              wz += irnz * jn;
            }
          }

          // Coulomb tangent friction impulse bounded by total normal impulse
          if (pass < max(1, iterations - 1) && newJn > 0 && friction > 0) {
            const fpX = vx + (wy * rz - wz * ry);
            const fpY = vy + (wz * rx - wx * rz);
            const fpZ = vz + (wx * ry - wy * rx);
            const fvn = fpX * nx + fpY * ny + fpZ * nz;
            const tvx = fpX - nx * fvn, tvy = fpY - ny * fvn, tvz = fpZ - nz * fvn;
            const tSp = hypot(tvx, tvy, tvz);
            if (tSp > 1e-6) {
              const tx = tvx / tSp, ty = tvy / tSp, tz = tvz / tSp;
              const rtx = ry * tz - rz * ty, rty = rz * tx - rx * tz, rtz = rx * ty - ry * tx;
              const irtx = I00 * rtx + I01 * rty + I02 * rtz;
              const irty = I01 * rtx + I11 * rty + I12 * rtz;
              const irtz = I02 * rtx + I12 * rty + I22 * rtz;
              const tAng = (irty * rz - irtz * ry) * tx + (irtz * rx - irtx * rz) * ty + (irtx * ry - irty * rx) * tz;
              const jt = -min((iterations === 1 ? 0.5 : 1) * friction * newJn, tSp / max(1e-6, invMass + max(0, tAng)));
              vx += tx * jt * invMass;
              vy += ty * jt * invMass;
              vz += tz * jt * invMass;
              if (allowRotation) {
                wx += irtx * jt;
                wy += irty * jt;
                wz += irtz * jt;
              }
            }
          }
        }
      }

      for (let ci = 0; ci < contactCount; ci++) pushes.set(active[ci].id, accN[ci]);

      // Full linear de-penetration along deepest contact normal + balanced rotational tilt correction
      px += deepNx * deepestPen;
      py += deepNy * deepestPen;
      pz += deepNz * deepestPen;

      if (allowRotation) {
        let rotCorrX = 0, rotCorrY = 0, rotCorrZ = 0;
        for (let ci = 0; ci < contactCount; ci++) {
          const { rx, ry, rz, nx, ny, nz, pen } = active[ci];
          const rnx = ry * nz - rz * ny;
          const rny = rz * nx - rx * nz;
          const rnz = rx * ny - ry * nx;
          const irnx = I00 * rnx + I01 * rny + I02 * rnz;
          const irny = I01 * rnx + I11 * rny + I12 * rnz;
          const irnz = I02 * rnx + I12 * rny + I22 * rnz;
          const angTerm = (irny * rz - irnz * ry) * nx + (irnz * rx - irnx * rz) * ny + (irnx * ry - irny * rx) * nz;
          const lam = pen / max(1e-6, invMass + max(0, angTerm));
          rotCorrX += irnx * lam;
          rotCorrY += irny * lam;
          rotCorrZ += irnz * lam;
        }
        const scaleRot = 0.35 / contactCount;
        const rxC = rotCorrX * scaleRot, ryC = rotCorrY * scaleRot, rzC = rotCorrZ * scaleRot;
        const dqx = rxC * qw + ryC * qz - rzC * qy;
        const dqy = ryC * qw + rzC * qx - rxC * qz;
        const dqz = rzC * qw + rxC * qy - ryC * qx;
        const dqw = -rxC * qx - ryC * qy - rzC * qz;
        qx += dqx; qy += dqy; qz += dqz; qw += dqw;
        const qLen = hypot(qx, qy, qz, qw) || 1;
        qx /= qLen; qy /= qLen; qz /= qLen; qw /= qLen;
      }

      const nl = hypot(sumNx, sumNy, sumNz);
      if (nl > 1e-6) restNormal = [sumNx / nl, sumNy / nl, sumNz / nl];

      if (createRestSearch) {
        for (const { nx, ny, nz } of active) {
          let side = sides.find(({ normal }) => normal[0] * nx + normal[1] * ny + normal[2] * nz > SAME_SIDE);
          if (!side) {
            if (sides.length < REST_SIDES) sides.push(side = { search: createRestSearch() });
            else side = sides.reduce((a, b) => (b.step < a.step ? b : a));
          }
          side.normal = [nx, ny, nz];
          side.step = steps;
        }
        sides = sides.filter(({ step }) => steps - step < SIDE_STEPS);
      }
    }

    const linSp = hypot(vx, vy, vz);
    const angSp = hypot(wx, wy, wz);
    if (contactCount > 0 && linSp < settleVel && angSp < settleAngVel) {
      calmStreak++;
      if (calmStreak >= 12) {
        // The samples lie calm. A vertex between them can still be inside the higher of two contacts: it becomes a sample too.
        let low = -SUNK_IN, at = -1;
        if (createRestSearch && sampleCount < SPREAD_SAMPLES + LATE_SAMPLES) {
          quatToAxes([qx, qy, qz, qw], 0, SCRATCH_AXES, 0);
          for (let i = 0; i < points.length; i += stride) {
            toWorld(SCRATCH_AXES, 0, points[i], points[i + 1], points[i + 2], worldSample);
            const sd = evalPoint(px + worldSample[0], py + worldSample[1], pz + worldSample[2], colN);
            if (sd < low) { low = sd; at = i; }
          }
        }
        if (at < 0) {
          settled = true;
          break;
        }
        putSample(at, sampleCount++);
        calmStreak = 0;
      }
    } else {
      calmStreak = 0;
    }
  }

  const finalQuat = quatNormalize([qx, qy, qz, qw]);
  const finalRot = quatToEuler(finalQuat);
  const finalPos = [px, py, pz];
  const matrix = mat4.fromTRS(finalPos, null, scale, finalQuat);
  return {
    pos: finalPos,
    rot: finalRot,
    quat: finalQuat,
    scale,
    matrix,
    transform: { pos: finalPos, rot: finalRot, scale },
    settled,
    steps,
    elapsedSeconds: Number((steps * dt).toFixed(4)),
    restNormal,
    minClearance: Number.isFinite(minClearance) ? minClearance : null,
    supportPoints: lastSupportPoints,
  };
}
