// Deterministic A* capsule-swept reachability and bridge abutment checks.

import { warnUnknownKeys } from '../core/index.mjs';
import { obbTopYAt, testObbPinClearance } from './boxes.mjs';

const REACHABILITY_OPTIONS = [
  'sampleHeight', 'walkableBoxes', 'obstacles', 'waterLevel', 'waterClearance', 'maxStepHeight', 'maxSlopeDeg',
  'gridStep', 'capsuleRadius', 'capsuleHeight', 'bounds', 'maxNodes',
];

function obbVerticalBounds(obb) {
  const halfY =
    Math.abs(obb.axes[0][1]) * obb.halfExtents[0] +
    Math.abs(obb.axes[1][1]) * obb.halfExtents[1] +
    Math.abs(obb.axes[2][1]) * obb.halfExtents[2];
  return [obb.center[1] - halfY, obb.center[1] + halfY];
}

// Segment vs horizontally-expanded OBB with vertical capsule range check
function segmentHitsObstacle(x0, y0, z0, x1, y1, z1, ob, radius, capsuleHeight) {
  const obb = ob.obb;
  const minFootY = Math.min(y0, y1);
  const maxFootY = Math.max(y0, y1);
  // Skip obstacles entirely above the capsule head or below the capsule feet
  if (ob.minY >= maxFootY + capsuleHeight - 1e-4 || ob.maxY <= minFootY + 1e-4) {
    return false;
  }
  // Transform segment endpoints into OBB local frame and run exact 3D slab test against expanded box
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
  return true;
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
  const [minY, maxY] = obbVerticalBounds(obb);
  const explicitTopY = box.topY ?? null;
  return { id, obb, minY, maxY, topY: explicitTopY ?? maxY, explicitTopY };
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
      const deckY = obbTopYAt(obb, deckEndX, deckEndZ) ?? wb.topY;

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

  const toGrid = (x, z) => [Math.round((x - minX) / gridStep), Math.round((z - minZ) / gridStep)];
  const toWorldXZ = (gx, gz) => [minX + gx * gridStep, minZ + gz * gridStep];

  const cols = Math.max(2, Math.ceil((maxX - minX) / gridStep) + 1);
  const rows = Math.max(2, Math.ceil((maxZ - minZ) / gridStep) + 1);
  const layerCount = boxes.length + 1; // layer 0 = terrain, layer 1..N = walkableBoxes[0..N-1]
  const stateKey = (gx, gz, layer) => (gz * cols + gx) * layerCount + layer;

  const pointBlockedByObs = (x, y, z) => {
    for (const ob of obsBoxes) {
      if (ob.minY >= y + capsuleHeight - 1e-4 || ob.maxY <= y + 1e-4) continue;
      if (testObbPinClearance(ob.obb, [x, y + capsuleHeight * 0.5, z], capsuleRadius, { horizontalOnly: true }).violated) {
        return true;
      }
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
      const minHalfHoriz = Math.min(
        wb.obb.halfExtents[0] * Math.hypot(wb.obb.axes[0][0], wb.obb.axes[0][2]),
        wb.obb.halfExtents[2] * Math.hypot(wb.obb.axes[2][0], wb.obb.axes[2][2])
      );
      const margin = Math.min(capsuleRadius * 0.45, minHalfHoriz * 0.35);
      const topY = sampleWalkableBoxTopY(x, z, wb, margin);
      if (topY !== null && topY >= waterMinY && !pointBlockedByObs(x, topY, z)) {
        out.push({ layer: bIdx + 1, y: topY });
      }
    }
    return out;
  };

  // Validate continuous transition between (x0, y0, z0, layer0) and (x1, y1, z1, layer1):
  // - Checks segment against all obstacles (prevents tunneling thin walls at large gridStep)
  // - Distinguishes smooth slopes (<= maxSlopeDeg) from sudden steps/cliffs (> maxStepHeight)
  const canTraverse = (x0, y0, z0, layer0, x1, y1, z1, layer1, stepDist) => {
    for (const ob of obsBoxes) {
      if (segmentHitsObstacle(x0, y0, z0, x1, y1, z1, ob, capsuleRadius, capsuleHeight)) {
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

  // Binary min-heap for fast deterministic multi-layer 2.5D A*
  const heap = [];
  const heapPush = (node) => {
    heap.push(node);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p].f <= heap[i].f) break;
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
        if (l < len && heap[l].f < heap[sm].f) sm = l;
        if (r < len && heap[r].f < heap[sm].f) sm = r;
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

  const heur = (cx, cz) => Math.hypot((gxGoal - cx) * gridStep, (gzGoal - cz) * gridStep);
  for (const s of startSurfs) {
    const k = stateKey(sx, sz, s.layer);
    gScore.set(k, 0);
    elevMap.set(k, s.y);
    heapPush({ gx: sx, gz: sz, layer: s.layer, key: k, f: heur(sx, sz) });
  }

  const dirs = [
    [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
    [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2],
  ];

  let explored = 0;
  let reachedKey = null;

  while (heap.length > 0 && explored < maxNodes) {
    const curr = heapPop();
    if (closed.has(curr.key)) continue;
    closed.add(curr.key);
    explored++;

    const currY = elevMap.get(curr.key);
    const [currWX, currWZ] = toWorldXZ(curr.gx, curr.gz);
    if (Math.abs(curr.gx - gxGoal) <= 1 && Math.abs(curr.gz - gzGoal) <= 1) {
      const [goalWX, goalWZ] = toWorldXZ(gxGoal, gzGoal);
      const distToGoal = Math.hypot(goalWX - currWX, goalWZ - currWZ);
      for (const gs of goalSurfs) {
        if (canTraverse(currWX, currY, currWZ, curr.layer, goalWX, gs.y, goalWZ, gs.layer, distToGoal)) {
          const gk = stateKey(gxGoal, gzGoal, gs.layer);
          if (curr.key !== gk) {
            cameFrom.set(gk, curr.key);
            elevMap.set(gk, gs.y);
          }
          reachedKey = gk;
          break;
        }
      }
      if (reachedKey !== null) break;
    }

    const currG = gScore.get(curr.key);

    for (let d = 0; d < 8; d++) {
      const nx = curr.gx + dirs[d][0];
      const nz = curr.gz + dirs[d][1];
      if (nx < 0 || nx >= cols || nz < 0 || nz >= rows) continue;

      const [wx, wz] = toWorldXZ(nx, nz);
      const nextSurfs = sampleSurfaces(wx, wz);
      if (nextSurfs.length === 0) continue;

      const stepDist = dirs[d][2] * gridStep;
      for (const surf of nextSurfs) {
        const nKey = stateKey(nx, nz, surf.layer);
        if (closed.has(nKey)) continue;

        if (!canTraverse(currWX, currY, currWZ, curr.layer, wx, surf.y, wz, surf.layer, stepDist)) {
          continue;
        }

        const dy = Math.abs(surf.y - currY);
        const tentativeG = currG + Math.hypot(stepDist, dy);
        if (tentativeG < (gScore.get(nKey) ?? Infinity)) {
          gScore.set(nKey, tentativeG);
          cameFrom.set(nKey, curr.key);
          elevMap.set(nKey, surf.y);
          heapPush({ gx: nx, gz: nz, layer: surf.layer, key: nKey, f: tentativeG + heur(nx, nz) });
        }
      }
    }
  }

  if (reachedKey === null) {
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

  // Reconstruct 3D path & exact telemetry
  const rev = [];
  let k = reachedKey;
  while (k !== undefined) {
    const cellIdx = Math.floor(k / layerCount);
    const gz = Math.floor(cellIdx / cols);
    const gx = cellIdx - gz * cols;
    const [wx, wz] = toWorldXZ(gx, gz);
    rev.push([wx, elevMap.get(k) ?? 0, wz]);
    k = cameFrom.get(k);
  }
  rev.reverse();

  let pathLength = 0;
  let maxObservedStep = 0;
  let maxObservedSlopeDeg = 0;
  for (let i = 1; i < rev.length; i++) {
    const a = rev[i - 1], b = rev[i];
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
    path: rev,
    pathLength,
    maxObservedStep,
    maxObservedSlopeDeg,
    abutmentErrors,
    blockedReason: null,
    exploredNodes: explored,
  };
}
