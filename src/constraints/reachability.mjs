// Deterministic Jump Point Search (JPS) capsule-swept reachability and bridge abutment checks.

import { warnUnknownKeys } from '../core/index.mjs';
import { obbTopYAt, testObbPinClearance } from './boxes.mjs';

const REACHABILITY_OPTIONS = [
  'sampleHeight', 'walkableBoxes', 'obstacles', 'waterLevel', 'waterClearance', 'maxStepHeight', 'maxSlopeDeg',
  'gridStep', 'capsuleRadius', 'capsuleHeight', 'bounds', 'maxNodes',
];

function obbAxisBounds(obb, axisIdx) {
  const half =
    Math.abs(obb.axes[0][axisIdx]) * obb.halfExtents[0] +
    Math.abs(obb.axes[1][axisIdx]) * obb.halfExtents[1] +
    Math.abs(obb.axes[2][axisIdx]) * obb.halfExtents[2];
  return [obb.center[axisIdx] - half, obb.center[axisIdx] + half];
}

function distSqPointToRect2D(px, pz, hx, hz) {
  const dx = Math.abs(px) - hx;
  const dz = Math.abs(pz) - hz;
  const cx = dx > 0 ? dx : 0;
  const cz = dz > 0 ? dz : 0;
  return cx * cx + cz * cz;
}

function distSqPointToSegment2D(px, pz, ax, az, bx, bz) {
  const abx = bx - ax, abz = bz - az;
  const lenSq = abx * abx + abz * abz;
  let t = 0;
  if (lenSq > 1e-18) {
    t = ((px - ax) * abx + (pz - az) * abz) / lenSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const dx = px - (ax + abx * t);
  const dz = pz - (az + abz * t);
  return dx * dx + dz * dz;
}

function segmentIntersectsRect2D(ax, az, bx, bz, hx, hz) {
  let tMin = 0, tMax = 1;
  const dx = bx - ax;
  if (Math.abs(dx) < 1e-12) {
    if (Math.abs(ax) > hx) return false;
  } else {
    let t0 = (-hx - ax) / dx, t1 = (hx - ax) / dx;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tMin) tMin = t0;
    if (t1 < tMax) tMax = t1;
    if (tMin > tMax) return false;
  }
  const dz = bz - az;
  if (Math.abs(dz) < 1e-12) {
    if (Math.abs(az) > hz) return false;
  } else {
    let t0 = (-hz - az) / dz, t1 = (hz - az) / dz;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tMin) tMin = t0;
    if (t1 < tMax) tMax = t1;
    if (tMin > tMax) return false;
  }
  return true;
}

// Segment vs rounded horizontal OBB (exact 2D capsule distance) with vertical capsule range check
function segmentHitsObstacle(x0, y0, z0, x1, y1, z1, ob, radius, capsuleHeight) {
  const minX = x0 < x1 ? x0 : x1;
  const maxX = x0 > x1 ? x0 : x1;
  if (maxX + radius < ob.minX || minX - radius > ob.maxX) return false;
  const minZ = z0 < z1 ? z0 : z1;
  const maxZ = z0 > z1 ? z0 : z1;
  if (maxZ + radius < ob.minZ || minZ - radius > ob.maxZ) return false;
  const minFootY = y0 < y1 ? y0 : y1;
  const maxFootY = y0 > y1 ? y0 : y1;
  // Skip obstacles entirely above the capsule head or below the capsule feet
  if (ob.minY >= maxFootY + capsuleHeight - 1e-4 || ob.maxY <= minFootY + 1e-4) {
    return false;
  }
  const obb = ob.obb;
  // Upright OBB: exact 2D segment-to-oriented-rectangle Euclidean distance <= radius (matches pointBlockedByObs)
  if (Math.abs(obb.axes[1][1]) >= 0.9999) {
    const a0x = obb.axes[0][0], a0z = obb.axes[0][2];
    const a2x = obb.axes[2][0], a2z = obb.axes[2][2];
    const hx = obb.halfExtents[0], hz = obb.halfExtents[2];
    const r0x = x0 - obb.center[0], r0z = z0 - obb.center[2];
    const r1x = x1 - obb.center[0], r1z = z1 - obb.center[2];
    const lx0 = r0x * a0x + r0z * a0z, lz0 = r0x * a2x + r0z * a2z;
    const lx1 = r1x * a0x + r1z * a0z, lz1 = r1x * a2x + r1z * a2z;
    if (segmentIntersectsRect2D(lx0, lz0, lx1, lz1, hx, hz)) return true;
    const lim = Math.max(0, radius - 1e-6);
    const limSq = lim * lim;
    if (distSqPointToRect2D(lx0, lz0, hx, hz) < limSq) return true;
    if (distSqPointToRect2D(lx1, lz1, hx, hz) < limSq) return true;
    if (distSqPointToSegment2D(-hx, -hz, lx0, lz0, lx1, lz1) < limSq) return true;
    if (distSqPointToSegment2D(hx, -hz, lx0, lz0, lx1, lz1) < limSq) return true;
    if (distSqPointToSegment2D(-hx, hz, lx0, lz0, lx1, lz1) < limSq) return true;
    if (distSqPointToSegment2D(hx, hz, lx0, lz0, lx1, lz1) < limSq) return true;
    return false;
  }
  // Tilted OBB: 3D slab quick-reject, then golden-section minimization of horizontal pin clearance
  const p0x = x0 - obb.center[0], p0y = (y0 + capsuleHeight * 0.5) - obb.center[1], p0z = z0 - obb.center[2];
  const p1x = x1 - obb.center[0], p1y = (y1 + capsuleHeight * 0.5) - obb.center[1], p1z = z1 - obb.center[2];
  let tMin = 0, tMax = 1;
  for (let i = 0; i < 3; i++) {
    const ax = obb.axes[i];
    const l0 = p0x * ax[0] + p0y * ax[1] + p0z * ax[2];
    const l1 = p1x * ax[0] + p1y * ax[1] + p1z * ax[2];
    const horizComp = Math.hypot(ax[0], ax[2]);
    const vertComp = Math.abs(ax[1]);
    const h = obb.halfExtents[i] + radius * horizComp + (capsuleHeight * 0.5) * vertComp;
    const d = l1 - l0;
    if (Math.abs(d) < 1e-12) {
      if (Math.abs(l0) > h) return false;
    } else {
      let t0 = (-h - l0) / d;
      let t1 = (h - l0) / d;
      if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
      if (t0 > tMin) tMin = t0;
      if (t1 < tMax) tMax = t1;
      if (tMin > tMax) return false;
    }
  }
  const evalAt = (t) => testObbPinClearance(
    obb,
    [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + capsuleHeight * 0.5, z0 + (z1 - z0) * t],
    radius,
    { horizontalOnly: true },
  );
  if (evalAt(tMin).violated || evalAt(tMax).violated) return true;
  let a = tMin, b = tMax;
  const invPhi = 0.6180339887498949;
  let c = b - (b - a) * invPhi, d = a + (b - a) * invPhi;
  let fc = evalAt(c), fd = evalAt(d);
  if (fc.violated || fd.violated) return true;
  for (let iter = 0; iter < 14; iter++) {
    if (fc.distance < fd.distance) {
      b = d; d = c; fd = fc;
      c = b - (b - a) * invPhi;
      fc = evalAt(c);
      if (fc.violated) return true;
    } else {
      a = c; c = d; fc = fd;
      d = a + (b - a) * invPhi;
      fd = evalAt(d);
      if (fd.violated) return true;
    }
  }
  return evalAt((a + b) * 0.5).violated;
}

function normalizeWalkableBox(box, idx) {
  const id = box.id ?? `walkable_${idx}`;
  let obb;
  if (box.obb) {
    obb = box.obb;
  } else if (box.center && box.axes && box.halfExtents) {
    obb = { center: box.center, axes: box.axes, halfExtents: box.halfExtents };
  } else if (box.center && box.halfExtents) {
    const yaw = box.yaw ?? 0;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    obb = {
      center: box.center,
      axes: [[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]],
      halfExtents: box.halfExtents,
    };
  } else {
    const min = box.min, max = box.max;
    const center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
    const halfExtents = [(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5, (max[2] - min[2]) * 0.5];
    obb = { center, axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], halfExtents };
  }
  const [minX, maxX] = obbAxisBounds(obb, 0);
  const [minY, maxY] = obbAxisBounds(obb, 1);
  const [minZ, maxZ] = obbAxisBounds(obb, 2);
  const explicitTopY = box.topY ?? null;
  return { id, obb, minX, maxX, minY, maxY, minZ, maxZ, topY: explicitTopY ?? maxY, explicitTopY };
}

function sampleWalkableBoxTopY(x, z, wb, margin = 0) {
  // Determine lateral (narrower horizontal) axis vs longitudinal axis so margin shrinks only deck width
  const h0 = wb.obb.halfExtents[0] * Math.hypot(wb.obb.axes[0][0], wb.obb.axes[0][2]);
  const h2 = wb.obb.halfExtents[2] * Math.hypot(wb.obb.axes[2][0], wb.obb.axes[2][2]);
  const m0 = h0 <= h2 ? margin : 0;
  const m2 = h2 < h0 ? margin : 0;
  const y = obbTopYAt(wb.obb, x, z, m0, m2);
  if (y === null) return null;
  // If user explicitly provided constant topY on a flat box, keep it; for tilted ramps use exact obbTopYAt(x, z)!
  const isTilted = Math.abs(wb.obb.axes[1][1]) < 0.9999;
  return (!isTilted && wb.explicitTopY !== null) ? wb.explicitTopY : y;
}

/**
 * Deterministic A* capsule-swept reachability check between startXZ and goalXZ,
 * supporting terrain heightfields, rotated/tilted walkable bridge decks & ramps,
 * water clearance, maxStepHeight, maxSlopeDeg, vertical obstacle filtering,
 * continuous segment obstacle sweeps, and exact bridge abutment step error diagnostics.
 */
export function checkReachability(startXZ, goalXZ, opts = {}) {
  warnUnknownKeys(opts, REACHABILITY_OPTIONS, 'checkReachability');
  const {
    sampleHeight = () => 0,
    walkableBoxes = [],
    obstacles = [],
    waterLevel = -Infinity,
    waterClearance = 0.02,
    maxStepHeight = 0.35,
    maxSlopeDeg = 42,
    gridStep = 0.5,
    capsuleRadius = 0.32,
    capsuleHeight = 1.8,
    bounds = null,
    maxNodes = 60000,
  } = opts;

  if (typeof gridStep !== 'number' || !Number.isFinite(gridStep) || gridStep <= 0) {
    throw new RangeError(`checkReachability: gridStep must be a positive finite number, got ${gridStep}`);
  }
  const sX0 = startXZ?.[0], sZ0 = startXZ?.length >= 3 ? startXZ[2] : startXZ?.[1];
  const gX0 = goalXZ?.[0], gZ0 = goalXZ?.length >= 3 ? goalXZ[2] : goalXZ?.[1];
  if (![sX0, sZ0, gX0, gZ0].every((v) => typeof v === 'number' && Number.isFinite(v))) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors: [],
      blockedReason: 'INVALID_COORDINATES',
      exploredNodes: 0,
    };
  }

  const boxes = walkableBoxes.map(normalizeWalkableBox);
  const obsBoxes = obstacles.map(normalizeWalkableBox);
  const maxSlopeTan = Math.tan((maxSlopeDeg * Math.PI) / 180) + 1e-6;
  const waterMinY = Number.isFinite(waterLevel) ? (waterLevel + waterClearance) : -Infinity;

  // Measure bridge abutment step errors along the LONG horizontal axis of each walkableBox
  const abutmentErrors = [];
  for (const wb of boxes) {
    const obb = wb.obb;
    // Choose the axis with largest horizontal projection as longitudinal deck axis
    const hProj = [0, 1, 2].map((i) => obb.halfExtents[i] * Math.hypot(obb.axes[i][0], obb.axes[i][2]));
    const longIdx = hProj[0] >= hProj[2] ? 0 : 2;
    const rawFwd = obb.axes[longIdx];
    const hLen = Math.hypot(rawFwd[0], rawFwd[2]) || 1;
    const fwdXZ = [rawFwd[0] / hLen, rawFwd[2] / hLen];
    const halfHorizL = obb.halfExtents[longIdx] * hLen;

    for (const endSign of [-1, 1]) {
      const deckEndX = obb.center[0] + fwdXZ[0] * (endSign * Math.max(0, halfHorizL - 0.02));
      const deckEndZ = obb.center[2] + fwdXZ[1] * (endSign * Math.max(0, halfHorizL - 0.02));
      const deckY = sampleWalkableBoxTopY(deckEndX, deckEndZ, wb, 0) ?? wb.topY;

      const ex = obb.center[0] + fwdXZ[0] * (endSign * (halfHorizL + gridStep * 0.5));
      const ez = obb.center[2] + fwdXZ[1] * (endSign * (halfHorizL + gridStep * 0.5));
      const terrainY = sampleHeight(ex, ez);
      const stepError = Math.abs(deckY - terrainY);
      abutmentErrors.push({
        id: wb.id,
        end: endSign < 0 ? 'start' : 'end',
        pos: [ex, deckY, ez],
        terrainY,
        deckY,
        stepError,
        ok: stepError <= maxStepHeight && terrainY >= waterMinY,
      });
    }
  }

  // Compute search bounding box
  const pad = Math.max(12, Math.hypot(gX0 - sX0, gZ0 - sZ0) * 0.5);
  const minX = bounds ? bounds.min[0] : Math.min(sX0, gX0) - pad;
  const maxX = bounds ? bounds.max[0] : Math.max(sX0, gX0) + pad;
  const minZ = bounds ? bounds.min[2] : Math.min(sZ0, gZ0) - pad;
  const maxZ = bounds ? bounds.max[2] : Math.max(sZ0, gZ0) + pad;
  if (bounds) {
    if (![minX, maxX, minZ, maxZ].every(Number.isFinite) || minX > maxX || minZ > maxZ) {
      throw new RangeError('checkReachability: bounds must have finite min <= max');
    }
    if (sX0 < minX || sX0 > maxX || sZ0 < minZ || sZ0 > maxZ) {
      throw new RangeError(`checkReachability: start [${sX0}, ${sZ0}] lies outside bounds ([${minX}, ${minZ}]..[${maxX}, ${maxZ}])`);
    }
    if (gX0 < minX || gX0 > maxX || gZ0 < minZ || gZ0 > maxZ) {
      throw new RangeError(`checkReachability: goal [${gX0}, ${gZ0}] lies outside bounds ([${minX}, ${minZ}]..[${maxX}, ${maxZ}])`);
    }
  }

  const toGrid = (x, z) => [Math.round((x - minX) / gridStep), Math.round((z - minZ) / gridStep)];
  const toWorldXZ = (gx, gz) => [minX + gx * gridStep, minZ + gz * gridStep];

  const cols = Math.max(2, Math.ceil((maxX - minX) / gridStep) + 1);
  const rows = Math.max(2, Math.ceil((maxZ - minZ) / gridStep) + 1);
  const layerCount = boxes.length + 1; // layer 0 = terrain, layer 1..N = walkableBoxes[0..N-1]
  const stateKey = (gx, gz, layer) => (gz * cols + gx) * layerCount + layer;

  const pointBlockedByObs = (x, y, z) => {
    for (let i = 0; i < obsBoxes.length; i++) {
      const ob = obsBoxes[i];
      if (x + capsuleRadius < ob.minX || x - capsuleRadius > ob.maxX || z + capsuleRadius < ob.minZ || z - capsuleRadius > ob.maxZ) continue;
      if (ob.minY >= y + capsuleHeight - 1e-4 || ob.maxY <= y + 1e-4) continue;
      if (testObbPinClearance(ob.obb, [x, y + capsuleHeight * 0.5, z], capsuleRadius, { horizontalOnly: true }).violated) {
        return true;
      }
    }
    return false;
  };

  // Precompute per-box lateral margin and padded grid bounds for O(1) layer-transition zone detection
  const boxMargins = boxes.map((wb) => {
    const minHalfHoriz = Math.min(
      wb.obb.halfExtents[0] * Math.hypot(wb.obb.axes[0][0], wb.obb.axes[0][2]),
      wb.obb.halfExtents[2] * Math.hypot(wb.obb.axes[2][0], wb.obb.axes[2][2]),
    );
    return Math.min(capsuleRadius * 0.45, minHalfHoriz * 0.35);
  });
  const boxGridBounds = boxes.map((wb) => ({
    minGX: Math.floor((wb.minX - minX) / gridStep) - 1,
    maxGX: Math.ceil((wb.maxX - minX) / gridStep) + 1,
    minGZ: Math.floor((wb.minZ - minZ) / gridStep) - 1,
    maxGZ: Math.ceil((wb.maxZ - minZ) / gridStep) + 1,
  }));
  const nearAnyBox = (gx, gz) => {
    for (let i = 0; i < boxGridBounds.length; i++) {
      const bg = boxGridBounds[i];
      if (gx >= bg.minGX && gx <= bg.maxGX && gz >= bg.minGZ && gz <= bg.maxGZ) return true;
    }
    return false;
  };

  // Return ALL valid walkable surfaces at (x, z) (evaluating tilted ramp planes at (x, z))
  const sampleSurfaces = (x, z) => {
    const out = [];
    const ty = sampleHeight(x, z);
    if (Number.isFinite(ty) && ty >= waterMinY && !pointBlockedByObs(x, ty, z)) {
      out.push({ layer: 0, y: ty });
    }
    for (let bIdx = 0; bIdx < boxes.length; bIdx++) {
      const wb = boxes[bIdx];
      if (x < wb.minX || x > wb.maxX || z < wb.minZ || z > wb.maxZ) continue;
      const topY = sampleWalkableBoxTopY(x, z, wb, boxMargins[bIdx]);
      if (topY !== null && topY >= waterMinY && !pointBlockedByObs(x, topY, z)) {
        out.push({ layer: bIdx + 1, y: topY });
      }
    }
    return out;
  };

  const EMPTY_SURFS = Object.freeze([]);
  const surfaceCache = new Map();
  const getCellSurfaces = (gx, gz) => {
    if (gx < 0 || gx >= cols || gz < 0 || gz >= rows) return EMPTY_SURFS;
    const cKey = gz * cols + gx;
    let cached = surfaceCache.get(cKey);
    if (cached === undefined) {
      cached = sampleSurfaces(minX + gx * gridStep, minZ + gz * gridStep);
      surfaceCache.set(cKey, cached);
    }
    return cached;
  };
  const surfaceOnLayer = (gx, gz, layer) => {
    const surfs = getCellSurfaces(gx, gz);
    for (let i = 0; i < surfs.length; i++) {
      if (surfs[i].layer === layer) return surfs[i];
    }
    return null;
  };

  // Validate continuous transition between (x0, y0, z0, layer0) and (x1, y1, z1, layer1):
  // - Checks segment against all obstacles (prevents tunneling thin walls at large gridStep)
  // - Distinguishes smooth slopes (<= maxSlopeDeg) from sudden steps/cliffs (> maxStepHeight)
  const canTraverse = (x0, y0, z0, layer0, x1, y1, z1, layer1, stepDist) => {
    for (let i = 0; i < obsBoxes.length; i++) {
      if (segmentHitsObstacle(x0, y0, z0, x1, y1, z1, obsBoxes[i], capsuleRadius, capsuleHeight)) {
        return false;
      }
    }
    const dyTotal = Math.abs(y1 - y0);
    if (stepDist < 1e-6) return dyTotal <= maxStepHeight;

    if (layer0 === layer1) {
      // Same surface: sub-sample along the segment to verify smooth slope vs trench/cliff!
      const subCount = Math.max(2, Math.ceil(stepDist / Math.min(0.2, Math.max(0.05, capsuleRadius * 0.5))));
      let prevY = y0;
      const subDist = stepDist / subCount;
      for (let s = 1; s <= subCount; s++) {
        const t = s / subCount;
        const sx = x0 + (x1 - x0) * t;
        const sz = z0 + (z1 - z0) * t;
        let curY;
        if (s === subCount) {
          curY = y1;
        } else if (layer0 === 0) {
          curY = sampleHeight(sx, sz);
          if (!Number.isFinite(curY) || curY < waterMinY) return false;
        } else {
          curY = sampleWalkableBoxTopY(sx, sz, boxes[layer0 - 1], 0);
          if (curY === null || curY < waterMinY) return false;
        }
        const subDy = Math.abs(curY - prevY);
        // Allowed if within slope limit; if steeper than slope limit, only allowed if small step <= maxStepHeight
        if (subDy / subDist > maxSlopeTan && subDy > maxStepHeight) {
          return false;
        }
        prevY = curY;
      }
      // Overall segment slope check (continuous ramp <= maxSlopeDeg passes regardless of gridStep!)
      if (dyTotal / stepDist > maxSlopeTan && dyTotal > maxStepHeight) {
        return false;
      }
      // Also guard against traversing sideways/diagonally across an unwalkably steep (> maxSlopeDeg) hillside
      if (layer0 === 0) {
        const span = Math.max(0.5, gridStep);
        const half = span * 0.5;
        const mx = (x0 + x1) * 0.5, mz = (z0 + z1) * 0.5;
        const gx = Math.abs(sampleHeight(mx + half, mz) - sampleHeight(mx - half, mz));
        const gz = Math.abs(sampleHeight(mx, mz + half) - sampleHeight(mx, mz - half));
        const gMag = Math.hypot(gx, gz);
        if (gMag > maxStepHeight && gMag / span > maxSlopeTan) {
          return false;
        }
      }
      return true;
    }

    // Layer transition (e.g. terrain <-> bridge/ramp): must respect maxStepHeight AND slope limit
    return dyTotal <= maxStepHeight && (dyTotal / stepDist <= maxSlopeTan || dyTotal <= maxStepHeight);
  };

  const [sx, sz] = toGrid(sX0, sZ0);
  const [gxGoal, gzGoal] = toGrid(gX0, gZ0);

  const startSurfs = sampleSurfaces(sX0, sZ0);
  if (startSurfs.length === 0) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors,
      blockedReason: 'START_NOT_WALKABLE',
      exploredNodes: 0,
    };
  }
  const goalSurfs = sampleSurfaces(gX0, gZ0);
  if (goalSurfs.length === 0) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors,
      blockedReason: 'GOAL_NOT_WALKABLE',
      exploredNodes: 0,
    };
  }

  // Seed surface cache for start and goal grid cells (only when inside grid bounds)
  const nodeWorldXZ = (gx, gz) => (gx === sx && gz === sz ? [sX0, sZ0] : toWorldXZ(gx, gz));
  if (sx >= 0 && sx < cols && sz >= 0 && sz < rows) {
    surfaceCache.set(sz * cols + sx, startSurfs);
  }
  if (gxGoal >= 0 && gxGoal < cols && gzGoal >= 0 && gzGoal < rows && (gxGoal !== sx || gzGoal !== sz)) {
    surfaceCache.set(gzGoal * cols + gxGoal, goalSurfs);
  }

  // Single-step traversability check on the same layer
  const canStep = (ax, az, aY, bx, bz, layer) => {
    const bSurf = surfaceOnLayer(bx, bz, layer);
    if (!bSurf) return null;
    const [axW, azW] = nodeWorldXZ(ax, az);
    const [bxW, bzW] = nodeWorldXZ(bx, bz);
    const stepDist = Math.hypot(bxW - axW, bzW - azW);
    return canTraverse(axW, aY, azW, layer, bxW, bSurf.y, bzW, layer, stepDist)
      ? bSurf : null;
  };

  // Iterative Jump Point Search (Harabor & Grastien) with 2.5D height & multi-layer bridge safety:
  // jumps freely across flat single-layer regions and stops at goals, forced neighbors, elevation changes, or bridge zones.
  const jump = (cx, cz, dx, dz, layer, cy) => {
    let px = cx, pz = cz, py = cy;
    let dist = 0;
    const stepBase = (dx !== 0 && dz !== 0 ? Math.SQRT2 : 1) * gridStep;
    while (true) {
      const nx = px + dx, nz = pz + dz;
      const nextSurf = canStep(px, pz, py, nx, nz, layer);
      if (!nextSurf) return null;
      const ny = nextSurf.y;
      const dy = Math.abs(ny - py);
      dist += dy > 0 ? Math.hypot(stepBase, dy) : stepBase;
      const nonFlat = dy > 1e-4;

      // Stop at goal neighborhood, bridge/ramp layer-transition zones, or non-flat terrain (preserves 3D optimality)
      if ((Math.abs(nx - gxGoal) <= 1 && Math.abs(nz - gzGoal) <= 1) || nearAnyBox(nx, nz) || nonFlat) {
        return { gx: nx, gz: nz, y: ny, dist, nonFlat };
      }

      if (dx !== 0 && dz !== 0) {
        // Diagonal forced-neighbor checks
        const b1 = !canStep(px, pz, py, px, nz, layer) || !canStep(nx, nz, ny, px, nz, layer);
        if (b1 && canStep(nx, nz, ny, px, nz + dz, layer)) return { gx: nx, gz: nz, y: ny, dist, nonFlat: false };
        const b2 = !canStep(px, pz, py, nx, pz, layer) || !canStep(nx, nz, ny, nx, pz, layer);
        if (b2 && canStep(nx, nz, ny, nx + dx, pz, layer)) return { gx: nx, gz: nz, y: ny, dist, nonFlat: false };
        // Recursive cardinal jumps (depth 1 max: cardinal jumps never recurse!)
        if (jump(nx, nz, dx, 0, layer, ny) !== null || jump(nx, nz, 0, dz, layer, ny) !== null) {
          return { gx: nx, gz: nz, y: ny, dist, nonFlat: false };
        }
      } else if (dx !== 0) {
        // Horizontal cardinal forced-neighbor checks (handles both corner-cutting and blocked-flank openings)
        if ((!canStep(nx, nz, ny, nx, nz + 1, layer) && canStep(nx, nz, ny, nx + dx, nz + 1, layer)) ||
            (!canStep(px, pz, py, px, nz + 1, layer) && canStep(nx, nz, ny, nx, nz + 1, layer))) {
          return { gx: nx, gz: nz, y: ny, dist, nonFlat: false };
        }
        if ((!canStep(nx, nz, ny, nx, nz - 1, layer) && canStep(nx, nz, ny, nx + dx, nz - 1, layer)) ||
            (!canStep(px, pz, py, px, nz - 1, layer) && canStep(nx, nz, ny, nx, nz - 1, layer))) {
          return { gx: nx, gz: nz, y: ny, dist, nonFlat: false };
        }
      } else {
        // Vertical cardinal forced-neighbor checks
        if ((!canStep(nx, nz, ny, nx + 1, nz, layer) && canStep(nx, nz, ny, nx + 1, nz + dz, layer)) ||
            (!canStep(px, pz, py, nx + 1, pz, layer) && canStep(nx, nz, ny, nx + 1, nz, layer))) {
          return { gx: nx, gz: nz, y: ny, dist, nonFlat: false };
        }
        if ((!canStep(nx, nz, ny, nx - 1, nz, layer) && canStep(nx, nz, ny, nx - 1, nz + dz, layer)) ||
            (!canStep(px, pz, py, nx - 1, pz, layer) && canStep(nx, nz, ny, nx - 1, nz, layer))) {
          return { gx: nx, gz: nz, y: ny, dist, nonFlat: false };
        }
      }
      px = nx;
      pz = nz;
      py = ny;
    }
  };

  const dirs = [
    [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
    [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2],
  ];

  // JPS pruned natural + forced neighbor directions for a node arrived from (fromDx, fromDz)
  const prunedDirections = (curr, currY) => {
    const { gx, gz, layer, fromDx, fromDz, fromLayer, nonFlat } = curr;
    if ((fromDx === 0 && fromDz === 0) || fromLayer !== layer || nonFlat || nearAnyBox(gx, gz)) {
      return dirs;
    }
    const out = [];
    if (fromDx !== 0 && fromDz !== 0) {
      out.push([fromDx, 0], [0, fromDz], [fromDx, fromDz]);
      if (!canStep(gx, gz, currY, gx - fromDx, gz, layer) || !canStep(gx - fromDx, gz - fromDz, currY, gx - fromDx, gz, layer)) {
        out.push([-fromDx, fromDz]);
      }
      if (!canStep(gx, gz, currY, gx, gz - fromDz, layer) || !canStep(gx - fromDx, gz - fromDz, currY, gx, gz - fromDz, layer)) {
        out.push([fromDx, -fromDz]);
      }
    } else if (fromDx !== 0) {
      out.push([fromDx, 0]);
      if (!canStep(gx, gz, currY, gx, gz + 1, layer) || !canStep(gx - fromDx, gz, currY, gx - fromDx, gz + 1, layer)) {
        out.push([fromDx, 1], [0, 1]);
      }
      if (!canStep(gx, gz, currY, gx, gz - 1, layer) || !canStep(gx - fromDx, gz, currY, gx - fromDx, gz - 1, layer)) {
        out.push([fromDx, -1], [0, -1]);
      }
    } else {
      out.push([0, fromDz]);
      if (!canStep(gx, gz, currY, gx + 1, gz, layer) || !canStep(gx, gz - fromDz, currY, gx + 1, gz - fromDz, layer)) {
        out.push([1, fromDz], [1, 0]);
      }
      if (!canStep(gx, gz, currY, gx - 1, gz, layer) || !canStep(gx, gz - fromDz, currY, gx - 1, gz - fromDz, layer)) {
        out.push([-1, fromDz], [-1, 0]);
      }
    }
    return out;
  };

  // Binary min-heap with deterministic tie-breaking (f, then h, then key)
  const heap = [];
  const less = (a, b) => a.f < b.f || (a.f === b.f && (a.h < b.h || (a.h === b.h && a.key < b.key)));
  const heapPush = (node) => {
    heap.push(node);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp;
      i = p;
    }
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      const len = heap.length;
      while (true) {
        const l = i * 2 + 1, r = l + 1;
        let sm = i;
        if (l < len && less(heap[l], heap[sm])) sm = l;
        if (r < len && less(heap[r], heap[sm])) sm = r;
        if (sm === i) break;
        const tmp = heap[i]; heap[i] = heap[sm]; heap[sm] = tmp;
        i = sm;
      }
    }
    return top;
  };

  const gScore = new Map();
  const cameFrom = new Map();
  const elevMap = new Map();
  const closed = new Set();

  // Admissible & consistent octile distance heuristic for 8-connected grids
  const SQRT2_MINUS_1 = Math.SQRT2 - 1;
  const heur = (cx, cz) => {
    const adx = Math.abs(gxGoal - cx);
    const adz = Math.abs(gzGoal - cz);
    return (adx > adz ? adx + SQRT2_MINUS_1 * adz : adz + SQRT2_MINUS_1 * adx) * gridStep;
  };

  for (const s of startSurfs) {
    const k = stateKey(sx, sz, s.layer);
    const h = heur(sx, sz);
    gScore.set(k, 0);
    elevMap.set(k, s.y);
    heapPush({ gx: sx, gz: sz, layer: s.layer, key: k, f: h, h, fromDx: 0, fromDz: 0, fromLayer: s.layer, nonFlat: false });
  }

  let explored = 0;
  let reachedParentKey = null;
  let reachedGoalSurf = null;

  const relax = (nx, nz, layer, ny, tentativeG, parentKey, fromDx, fromDz, fromLayer, nonFlat) => {
    const nKey = stateKey(nx, nz, layer);
    if (closed.has(nKey)) return;
    if (tentativeG < (gScore.get(nKey) ?? Infinity)) {
      gScore.set(nKey, tentativeG);
      cameFrom.set(nKey, parentKey);
      elevMap.set(nKey, ny);
      const h = heur(nx, nz);
      heapPush({ gx: nx, gz: nz, layer, key: nKey, f: tentativeG + h, h, fromDx, fromDz, fromLayer, nonFlat });
    }
  };

  while (heap.length > 0 && explored < maxNodes) {
    const curr = heapPop();
    if (closed.has(curr.key)) continue;
    closed.add(curr.key);
    explored++;

    const currY = elevMap.get(curr.key);
    const [currWX, currWZ] = nodeWorldXZ(curr.gx, curr.gz);
    if (Math.abs(curr.gx - gxGoal) <= 1 && Math.abs(curr.gz - gzGoal) <= 1) {
      const distToExactGoal = Math.hypot(gX0 - currWX, gZ0 - currWZ);
      for (const gs of goalSurfs) {
        if (canTraverse(currWX, currY, currWZ, curr.layer, gX0, gs.y, gZ0, gs.layer, distToExactGoal)) {
          reachedParentKey = curr.key;
          reachedGoalSurf = gs;
          break;
        }
      }
      if (reachedGoalSurf !== null) break;
    }

    const currG = gScore.get(curr.key);

    // 1. Same-layer JPS successors
    const nextDirs = prunedDirections(curr, currY);
    for (let d = 0; d < nextDirs.length; d++) {
      const dx = nextDirs[d][0], dz = nextDirs[d][1];
      const jp = jump(curr.gx, curr.gz, dx, dz, curr.layer, currY);
      if (jp) {
        relax(jp.gx, jp.gz, curr.layer, jp.y, currG + jp.dist, curr.key, dx, dz, curr.layer, jp.nonFlat);
      }
    }

    // 2. Cross-layer transitions (terrain <-> walkable bridge/ramp decks) when near any walkableBox
    if (nearAnyBox(curr.gx, curr.gz)) {
      for (let d = 0; d < 8; d++) {
        const dx = dirs[d][0], dz = dirs[d][1];
        const nx = curr.gx + dx, nz = curr.gz + dz;
        const nextSurfs = getCellSurfaces(nx, nz);
        if (nextSurfs.length === 0) continue;
        const wx = minX + nx * gridStep, wz = minZ + nz * gridStep;
        const stepDist = Math.hypot(wx - currWX, wz - currWZ);
        for (let si = 0; si < nextSurfs.length; si++) {
          const surf = nextSurfs[si];
          if (surf.layer === curr.layer) continue;
          if (!canTraverse(currWX, currY, currWZ, curr.layer, wx, surf.y, wz, surf.layer, stepDist)) continue;
          const dy = Math.abs(surf.y - currY);
          relax(nx, nz, surf.layer, surf.y, currG + Math.hypot(stepDist, dy), curr.key, dx, dz, curr.layer, true);
        }
      }
    }
  }

  if (reachedGoalSurf === null) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors,
      blockedReason: explored >= maxNodes ? 'SEARCH_LIMIT_EXCEEDED' : 'NO_WALKABLE_PATH',
      exploredNodes: explored,
    };
  }

  // Reconstruct 3D path (interpolating grid cells along straight/diagonal JPS jumps) & exact telemetry
  const keyChain = [];
  let k = reachedParentKey;
  while (k !== undefined) {
    const cellIdx = Math.floor(k / layerCount);
    const layer = k - cellIdx * layerCount;
    const gz = Math.floor(cellIdx / cols);
    const gx = cellIdx - gz * cols;
    keyChain.push({ gx, gz, layer, y: elevMap.get(k) ?? 0 });
    k = cameFrom.get(k);
  }
  keyChain.reverse();

  const path = [];
  for (let i = 0; i < keyChain.length; i++) {
    const node = keyChain[i];
    if (i > 0) {
      const prev = keyChain[i - 1];
      const stepCount = Math.max(Math.abs(node.gx - prev.gx), Math.abs(node.gz - prev.gz));
      if (stepCount > 1 && prev.layer === node.layer) {
        const sdx = Math.sign(node.gx - prev.gx);
        const sdz = Math.sign(node.gz - prev.gz);
        for (let s = 1; s < stepCount; s++) {
          const ix = prev.gx + sdx * s;
          const iz = prev.gz + sdz * s;
          const [wx, wz] = nodeWorldXZ(ix, iz);
          const surf = surfaceOnLayer(ix, iz, node.layer);
          const iy = surf ? surf.y : prev.y + ((node.y - prev.y) * s) / stepCount;
          path.push([wx, iy, wz]);
        }
      }
    }
    const [wx, wz] = nodeWorldXZ(node.gx, node.gz);
    path.push([wx, node.y, wz]);
  }
  const lastPt = path[path.length - 1];
  if (!lastPt || Math.hypot(gX0 - lastPt[0], gZ0 - lastPt[2]) > 1e-6) {
    path.push([gX0, reachedGoalSurf.y, gZ0]);
  } else {
    lastPt[0] = gX0;
    lastPt[1] = reachedGoalSurf.y;
    lastPt[2] = gZ0;
  }

  let pathLength = 0;
  let maxObservedStep = 0;
  let maxObservedSlopeDeg = 0;
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1], b = path[i];
    const horiz = Math.hypot(b[0] - a[0], b[2] - a[2]);
    const dy = Math.abs(b[1] - a[1]);
    pathLength += Math.hypot(horiz, dy);
    if (dy > maxObservedStep) maxObservedStep = dy;
    if (horiz > 1e-6) {
      const deg = (Math.atan2(dy, horiz) * 180) / Math.PI;
      if (deg > maxObservedSlopeDeg) maxObservedSlopeDeg = deg;
    }
  }

  return {
    reachable: true,
    path,
    pathLength,
    maxObservedStep,
    maxObservedSlopeDeg,
    abutmentErrors,
    blockedReason: null,
    exploredNodes: explored,
  };
}
