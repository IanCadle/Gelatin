import { extrude2D } from './parametric.mjs';
import { clamp, warnOnce } from '../core/index.mjs';
import { checkAmount, MAX_OUTLINE, validateOpts } from './util.mjs';

export const GEAR_OPTS = new Set([
  'teeth', 'module', 'thickness', 'boreRadius', 'spokes', 'rimWidth',
  'bevel', 'pressureAngleDeg', 'hubRadius', 'toothSteps', 'backlash',
]);

const TAU = Math.PI * 2;

/**
 * True involute spur gear in the XZ plane, turning around Y.
 * Tooth 0 points along +X and polar angle maps to (x = r*cos(a), z = -r*sin(a)), so positive
 * rotY advances the teeth.
 */
export function involuteGear(opts = {}) {
  validateOpts('involuteGear', opts, GEAR_OPTS);
  const o = opts ?? {};
  const read = (name, fallback, ok, wanted) => {
    const value = o[name] ?? fallback;
    if (typeof value !== 'number' || !Number.isFinite(value) || !ok(value)) {
      throw new RangeError(`involuteGear: ${name} must be ${wanted}, got ${value}`);
    }
    return value;
  };
  const positive = (v) => v > 0;

  const teeth = read('teeth', 24, (v) => Number.isInteger(v) && v >= 6, 'an integer >= 6');
  const m = read('module', 0.0005, positive, 'a positive finite number');
  const pressureAngleDeg = read('pressureAngleDeg', 20, (v) => v > 5 && v < 45, 'in (5, 45)');
  const backlash = read('backlash', 0.025, (v) => v >= 0 && v < 1, 'in [0, 1)');
  const thickness = read('thickness', m * 2.4, positive, 'a positive finite number');
  const bevel = read('bevel', m * 0.16, (v) => v >= 0, 'a non-negative finite number');
  const spokes = read('spokes', 5, (v) => v === 0 || (Number.isInteger(v) && v >= 2), '0 or an integer >= 2');

  const alpha = (pressureAngleDeg * Math.PI) / 180;
  const pitchRadius = 0.5 * m * teeth;
  const baseRadius = pitchRadius * Math.cos(alpha);
  const rootRadius = pitchRadius - 1.25 * m;

  const boreRadius = read('boreRadius', Math.min(m * 2, rootRadius * 0.45), (v) => v >= 0, 'a non-negative finite number');
  const maxBore = rootRadius * 0.88;
  if (boreRadius > maxBore) {
    throw new RangeError(
      `involuteGear: boreRadius (${boreRadius}) does not fit under rootRadius (${rootRadius.toFixed(6)}); maximum allowed bore is ${maxBore.toFixed(6)}`
    );
  }
  const rimWidth = read('rimWidth', Math.max(m * 2.1, (rootRadius - boreRadius) * 0.22), positive, 'a positive finite number');
  const hubRadius = read('hubRadius', Math.max(boreRadius * 1.65, boreRadius + m * 1.4, rootRadius * 0.24), positive, 'a positive finite number');

  // Half the angle a tooth spans at radius r, narrowed by backlash so meshing gears never clip
  const pitchAngle = TAU / teeth;
  const halfPitchAngle = pitchAngle * 0.25 * (1 - backlash);
  const halfBaseAngle = halfPitchAngle + Math.tan(alpha) - alpha;
  const involuteHalfAngle = (r) => {
    if (r <= baseRadius) return halfBaseAngle;
    const phi = Math.acos(baseRadius / r);
    return halfBaseAngle - (Math.tan(phi) - phi);
  };

  // With few teeth the tip of a mating tooth would dig into the root, so the flank there follows
  // the path a cutting rack's tip sweeps (trochoidal undercut).
  const undercut = teeth < 2 / Math.sin(alpha) ** 2;
  const rackTipRadius = pitchRadius - 1.02 * m;
  const rackTipOffset = pitchRadius * halfPitchAngle + 1.02 * m * Math.tan(alpha);
  const halfAngle = (r) => {
    const involute = involuteHalfAngle(r);
    if (!undercut) return involute;
    const q = Math.sqrt(Math.max(0, r * r - rackTipRadius * rackTipRadius));
    const trochoid = (rackTipOffset + q) / pitchRadius - Math.atan2(q, rackTipRadius);
    return Math.max(0.015 * pitchAngle, Math.min(involute, trochoid));
  };

  // Lower the tip when the flanks would meet below the full addendum
  let outerRadius = pitchRadius + m;
  const minTipAngle = 0.025 * pitchAngle;
  if (halfAngle(outerRadius) < minTipAngle) {
    let lo = baseRadius, hi = outerRadius;
    for (let it = 0; it < 40; it++) {
      const mid = (lo + hi) * 0.5;
      if (halfAngle(mid) >= minTipAngle) lo = mid; else hi = mid;
    }
    outerRadius = lo;
  }

  // Bigger gears have straighter flanks: this keeps the chord error near 0.002 modules.
  const toothSteps = read('toothSteps', Math.max(3, Math.ceil(46 / Math.sqrt(teeth))), (v) => Number.isInteger(v) && v >= 2, 'an integer >= 2');
  checkAmount('involuteGear', { teeth, toothSteps }, teeth * (2 * toothSteps + 15), MAX_OUTLINE, 'outline points');

  // One flank from root to tip as [radius, half angle]
  const flank = [];
  const flankStart = Math.max(rootRadius, baseRadius);
  if (undercut) {
    const steps = 6;
    for (let k = 0; k < steps; k++) {
      const r = rackTipRadius + (flankStart - rackTipRadius) * (k / steps);
      // Points the cutter does not reach lie on one straight radial line
      if (halfAngle(r) < halfBaseAngle) flank.push([r, halfAngle(r)]);
    }
  }
  if (flankStart > rootRadius) flank.push([flankStart, halfAngle(flankStart)]);
  for (let s = 1; s <= toothSteps; s++) {
    const r = flankStart + (outerRadius - flankStart) * (s / toothSteps);
    flank.push([r, halfAngle(r)]);
  }
  const fillet = undercut || rootRadius >= baseRadius ? 0.015 : 0.045;
  flank.unshift([rootRadius, Math.min(0.44 * pitchAngle, flank[0][1] + fillet * pitchAngle)]);

  const polar = (r, a) => [r * Math.cos(a), r * Math.sin(a)];
  const outline = [];
  for (let t = 0; t < teeth; t++) {
    const centre = t * pitchAngle;
    outline.push(polar(rootRadius, centre - pitchAngle * 0.5));
    for (const [r, a] of flank) outline.push(polar(r, centre - a));
    for (let k = flank.length - 1; k >= 0; k--) outline.push(polar(flank[k][0], centre + flank[k][1]));
  }

  const holes = [];
  if (boreRadius > 0) {
    const segs = clamp(teeth, 16, 48);
    holes.push(Array.from({ length: segs }, (_, i) => polar(boreRadius, (-i / segs) * TAU)));
  }
  const windows = spokes > 0 ? spokeWindows({ spokes, m, boreRadius, hubRadius, rootRadius, rimRadius: rootRadius - rimWidth }) : [];
  holes.push(...windows);
  if (spokes > 0 && windows.length === 0 && (o.spokes ?? o.hubRadius ?? o.rimWidth) != null) {
    warnOnce(
      `involuteGear: ${spokes} spokes do not fit between hubRadius ${hubRadius.toPrecision(3)} and the rim at ${(rootRadius - rimWidth).toPrecision(3)}, so the web is solid. ` +
      'Use fewer spokes, a smaller hubRadius or rimWidth, or spokes: 0.'
    );
  }

  const tipHalfWidth = outerRadius * halfAngle(outerRadius);
  const bevelSize = Math.min(bevel, thickness * 0.32, tipHalfWidth * 0.55, m * 0.28);
  const mesh = extrude2D(outline, thickness, {
    bevelSize, bevelSegs: 1, holes, centerZ: true, axis: 'y', computeDerivatives: false,
  });

  // The shape is known, so its shading channels are written directly: worn tips and edges,
  // dark tooth roots, bore and spoke walls.
  const { positions, normals, attributes } = mesh;
  for (let v = 0; v < mesh.vertexCount; v++) {
    const p = v * 3, a = v * 4;
    const r = Math.sqrt(positions[p] ** 2 + positions[p + 2] ** 2);
    const up = Math.abs(normals[p + 1]);
    const isBevel = up > 0.05 && up < 0.96;
    const atRim = thickness * 0.5 - Math.abs(positions[p + 1]) <= bevelSize * 1.01;
    let curvature = isBevel ? 0.78 : 0;
    let ao = 1;
    if (r >= pitchRadius) {
      curvature = Math.max(curvature, 0.45 + 0.52 * clamp((r - pitchRadius) / (outerRadius - pitchRadius), 0, 1) + (atRim ? 0.18 : 0));
    } else if (r >= rootRadius - m * 0.15) {
      ao = 0.88 - 0.62 * clamp((pitchRadius - r) / (pitchRadius - rootRadius), 0, 1);
    } else if (up < 0.5) {
      ao = 0.58;
    }
    attributes[a] = Math.min(1, curvature);
    attributes[a + 1] = ao;
    attributes[a + 2] = 0;
    attributes[a + 3] = 1 - 0.25 * clamp((r - rootRadius) / (outerRadius - rootRadius), 0, 1);
  }

  mesh.gearMeta = {
    teeth,
    module: m,
    pitchRadius,
    outerRadius,
    rootRadius,
    baseRadius,
    thickness,
    boreRadius,
    spokes: windows.length,
    pressureAngleDeg,
    toothPitchAngle: pitchAngle,
    axis: 'y',
  };
  return mesh;
}

/** Openings between the spokes as clockwise contours, or [] when there is no room for them. */
function spokeWindows({ spokes, m, boreRadius, hubRadius, rootRadius, rimRadius }) {
  if (hubRadius <= boreRadius + m * 0.35 || rimRadius <= hubRadius + m * 1.35 || rimRadius >= rootRadius - m * 0.35) return [];
  const sector = TAU / spokes;
  const halfWidth = Math.max(m * 0.85, (rimRadius - hubRadius) * 0.14);
  const padInner = Math.asin(clamp(halfWidth / hubRadius, 0.05, 0.75));
  const padOuter = Math.asin(clamp(halfWidth / rimRadius, 0.05, 0.65));
  const inner = sector - padInner * 2;
  const outer = sector - padOuter * 2;
  if (inner <= 0.08 || outer <= 0.08) return [];

  const segs = Math.max(5, Math.round(28 / spokes));
  return Array.from({ length: spokes }, (_, s) => {
    const window = [];
    for (let k = 0; k <= segs; k++) {
      const a = s * sector + padOuter + outer * (1 - k / segs);
      window.push([rimRadius * Math.cos(a), rimRadius * Math.sin(a)]);
    }
    for (let k = 0; k <= segs; k++) {
      const a = s * sector + padInner + inner * (k / segs);
      window.push([hubRadius * Math.cos(a), hubRadius * Math.sin(a)]);
    }
    return window;
  });
}
