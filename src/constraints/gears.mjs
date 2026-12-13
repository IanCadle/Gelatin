// Exact spur gear kinematics.

export function getGearMeta(node) {
  if (!node) return null;
  const g = node.gear ?? node.mesh?.gearMeta ?? null;
  if (!g) return null;
  const teeth = g.teeth ?? null;
  const module = g.module ?? null;
  const pitchRadius = g.pitchRadius ?? (teeth && module ? 0.5 * module * teeth : (g.radius ?? null));
  if (pitchRadius === null) return null;
  return {
    teeth: teeth ?? Math.max(6, Math.round((pitchRadius * 2) / (module || 0.0005))),
    module: module ?? (teeth ? (pitchRadius * 2) / teeth : 0.0005),
    pitchRadius,
    outerRadius: g.outerRadius ?? (pitchRadius + (module ?? 0.0005)),
    rootRadius: g.rootRadius ?? Math.max(0, pitchRadius - 1.25 * (module ?? 0.0005)),
    thickness: g.thickness ?? node.bounds?.size?.[1] ?? 0.001,
    axis: g.axis ?? 'y',
  };
}

/**
 * Pure kinematic gear ratio angle:
 *   angleB = phase - angleA * (teethA / teethB)
 */
export function computeGearRatioAngle(angleA, teethA, teethB, phase = 0) {
  return phase - angleA * (teethA / teethB);
}

/**
 * Compute exact world position, rotation angle, phase offset, and contact mesh point
 * for Gear B tangent-meshing with Gear A at polar angle `theta` in the meshing plane.
 *
 * Uses Gelatin 4's right-handed Y-up involuteGear convention (Tooth #0 at +X, angle theta
 * mapped as x = r*cos(theta), z = -r*sin(theta) so positive rotY advances theta).
 */
export function computeTangentGearPose({
  posA = [0, 0, 0],
  rotA = 0,
  teethA = 24,
  radiusA,
  teethB = 12,
  radiusB,
  theta = 0,
  axis = 'y',
  axialOffset = 0,
  backlashGap = 0,
  alignPhase = true,
}) {
  const pitchDistance = radiusA + radiusB + backlashGap;
  const ct = Math.cos(theta);
  const st = Math.sin(theta);

  let posB;
  let meshPoint;
  if (axis === 'z') {
    posB = [posA[0] + pitchDistance * ct, posA[1] + pitchDistance * st, posA[2] + axialOffset];
    meshPoint = [posA[0] + radiusA * ct, posA[1] + radiusA * st, posA[2] + axialOffset * 0.5];
  } else if (axis === 'x') {
    posB = [posA[0] + axialOffset, posA[1] + pitchDistance * ct, posA[2] + pitchDistance * st];
    meshPoint = [posA[0] + axialOffset * 0.5, posA[1] + radiusA * ct, posA[2] + radiusA * st];
  } else {
    // Default 'y': XZ plane, +theta goes +X -> -Z (right-handed CCW around +Y)
    posB = [posA[0] + pitchDistance * ct, posA[1] + axialOffset, posA[2] - pitchDistance * st];
    meshPoint = [posA[0] + radiusA * ct, posA[1] + axialOffset * 0.5, posA[2] - radiusA * st];
  }

  // Proven exact tooth interleaving phase offset for ALL theta, teethA, teethB, rotA:
  // (theta - rotA)/tauA + (theta + PI - rotB)/tauB = 0.5 (mod 1)
  const ratio = teethA / teethB;
  const phaseOffset = alignPhase
    ? theta * (1 + ratio) + Math.PI * (1 - 1 / teethB)
    : 0;
  const rotB = computeGearRatioAngle(rotA, teethA, teethB, phaseOffset);

  return {
    posB,
    rotB,
    pitchDistance,
    meshPoint,
    phaseOffset,
    ratio: -ratio,
    theta,
    axis,
  };
}
