// Showcase 2: "Chronograph Caliber G4" — First-Principles Luxury Mechanical Watch
// Zero external assets, zero presets:
// - 5 real meshing involute gears solved via `constrain.tangent` + `constrain.gearRatio`
// - Oscillating spoked rose-gold balance wheel + 3D Archimedean blued-steel hairspring (`tubeSpline`)
// - Skeletonized 3-aperture radial sunburst titanium dial (`extrude2D` with beveled holes!)
// - Brushed Grade-5 Titanium case + 18k Rose-Gold bezel + sculpted lugs + knurled crown + pushers
// - Synthetic crimson ruby jewel bearings + coaxial faceted hands (`constrain.coaxial`)
// - Domed optical sapphire crystal (`layer: 'glass'`, IOR 1.77) under 3-softbox studio lighting!

import {
  createScene,
  geom,
  constrain,
  solveConstraints,
  computeGearRatioAngle,
  ENVIRONMENT_PRESETS,
  mat4,
} from '../src/index.mjs';

const GEAR_MODULE = 0.00185; // 10x studio macro scale (watch diameter ~0.43m for razor-sharp shadows & closeups)

// ============================================================================
// 1. Procedural Horological Geometry Builders (100% Mathematical First Principles)
// ============================================================================

function circlePoly2D(cx, cy, r, segs = 48, cw = false) {
  const pts = [];
  for (let i = 0; i < segs; i++) {
    const a = ((cw ? -i : i) / segs) * Math.PI * 2;
    pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
  }
  return pts;
}

/**
 * Multi-step sculpted Grade-5 Titanium watch casebody (`lathe`) with concave brushed flanks,
 * stepped exhibition caseback rim, and inner movement recess.
 */
function buildWatchCaseMesh() {
  const profile = [
    [0.145, 0.004],
    [0.172, 0.006],
    [0.194, 0.014],
    [0.210, 0.028],
    [0.215, 0.046],
    [0.213, 0.064],
    [0.205, 0.078],
    [0.198, 0.082],
    [0.180, 0.082],
    [0.176, 0.072],
    [0.174, 0.032],
    [0.145, 0.022],
    [0.0,   0.022],
  ];
  return geom.lathe(profile, 80, { capBottom: true, capTop: false, creaseAngleDeg: 38 });
}

/**
 * Double-beveled mirror-polished 18k Rose-Gold bezel ring (`lathe`).
 */
function buildRoseGoldBezelMesh() {
  const profile = [
    [0.202, 0.078],
    [0.206, 0.084],
    [0.198, 0.095],
    [0.185, 0.100],
    [0.176, 0.097],
    [0.173, 0.086],
    [0.175, 0.076],
    [0.202, 0.078],
  ];
  return geom.lathe(profile, 80, { capBottom: false, capTop: false, creaseAngleDeg: 34 });
}

/**
 * Domed optical sapphire crystal (`lathe`, IOR 1.77, transmission 0.96).
 */
function buildSapphireCrystalMesh() {
  const segs = 16;
  const rEdge = 0.1755;
  const yRim = 0.088;
  const domeH = 0.025;
  const thick = 0.0055;
  const profile = [];

  // Outer convex dome (rim -> apex)
  for (let i = 0; i <= segs; i++) {
    const t = i / segs; // 0 = rim, 1 = apex
    const r = rEdge * Math.cos(t * Math.PI * 0.5);
    const y = yRim + domeH * Math.sin(t * Math.PI * 0.5);
    profile.push([Math.max(0.001, r), y]);
  }
  // Inner concave dome (apex -> rim) for authentic double-curved optical lens refraction
  for (let i = segs; i >= 0; i--) {
    const t = i / segs;
    const r = (rEdge - 0.002) * Math.cos(t * Math.PI * 0.5);
    const y = (yRim - thick) + (domeH - 0.0015) * Math.sin(t * Math.PI * 0.5);
    profile.push([Math.max(0.001, r), y]);
  }
  profile.push(profile[0]);
  return geom.lathe(profile, 72, { capBottom: false, capTop: false, creaseAngleDeg: 40 });
}

/**
 * 4 sculpted curved horn lugs + titanium crown guards + integrated dark strap stubs.
 */
function buildLugsAndGuardsMesh() {
  const parts = [];
  // Sculpted curved lugs at 11, 1, 5, 7 o'clock
  const lugAngles = [
    { sideX: -1, sideZ: -1 },
    { sideX:  1, sideZ: -1 },
    { sideX: -1, sideZ:  1 },
    { sideX:  1, sideZ:  1 },
  ];

  for (const { sideX, sideZ } of lugAngles) {
    const rings = [];
    const stations = [
      { d: 0.180, w: 0.034, yBot: 0.018, yTop: 0.072, xOff: 0.118 },
      { d: 0.215, w: 0.029, yBot: 0.012, yTop: 0.062, xOff: 0.114 },
      { d: 0.252, w: 0.023, yBot: 0.005, yTop: 0.044, xOff: 0.106 },
      { d: 0.282, w: 0.017, yBot: 0.000, yTop: 0.026, xOff: 0.098 },
    ];
    for (const st of stations) {
      const z = sideZ * st.d;
      const cx = sideX * st.xOff;
      const hw = st.w * 0.5;
      const chamfer = hw * 0.28;
      rings.push([
        [cx - hw, st.yBot, z],
        [cx + hw, st.yBot, z],
        [cx + hw, st.yTop - chamfer, z],
        [cx + hw - chamfer, st.yTop, z],
        [cx - hw + chamfer, st.yTop, z],
        [cx - hw, st.yTop - chamfer, z],
      ]);
    }
    parts.push(geom.loftSpline(rings, { closed: false, ringClosed: true, capStart: true, capEnd: true }));
  }

  // Spring bars between north & south lug pairs
  const springBar = geom.transformMesh(
    geom.cylinder(0.0055, 0.0055, 0.19, 12, 0.001),
    mat4.fromTRS([0, 0, 0], [0, 0, Math.PI * 0.5], [1, 1, 1])
  );
  parts.push(geom.transformMesh(springBar, mat4.fromTRS([0, 0.016, -0.264], [0, 0, 0], [1, 1, 1])));
  parts.push(geom.transformMesh(springBar, mat4.fromTRS([0, 0.016,  0.264], [0, 0, 0], [1, 1, 1])));

  // Sculpted protective crown shoulder guards at 3 o'clock (+X)
  for (const s of [-1, 1]) {
    const guard = geom.bevelBox(0.042, 0.032, 0.024, 0.006, 2);
    parts.push(geom.transformMesh(guard, mat4.fromTRS([0.214, 0.046, s * 0.038], [0, s * -0.26, 0], [1, 1, 1])));
  }

  return geom.mergeMeshes(parts);
}

/**
 * Integrated dark sculpted horological strap stubs curving softly onto the display plinth.
 */
function buildStrapStubsMesh() {
  const parts = [];
  for (const sideZ of [-1, 1]) {
    const rings = [];
    const stations = [
      { z: 0.205, yBot: 0.012, yTop: 0.042, hw: 0.094 },
      { z: 0.255, yBot: 0.006, yTop: 0.034, hw: 0.090 },
      { z: 0.315, yBot: 0.001, yTop: 0.022, hw: 0.084 },
      { z: 0.375, yBot: 0.000, yTop: 0.014, hw: 0.078 },
    ];
    for (const st of stations) {
      const z = sideZ * st.z;
      const hw = st.hw;
      const crown = 0.006;
      rings.push([
        [-hw, st.yBot, z],
        [ hw, st.yBot, z],
        [ hw, st.yTop - crown, z],
        [ hw * 0.65, st.yTop, z],
        [ 0, st.yTop + crown * 0.5, z],
        [-hw * 0.65, st.yTop, z],
        [-hw, st.yTop - crown, z],
      ]);
    }
    parts.push(geom.loftSpline(rings, { closed: false, ringClosed: true, capStart: true, capEnd: true }));
  }
  return geom.mergeMeshes(parts);
}

/**
 * Knurled winding crown at 3 o'clock built using `involuteGear` mini-knurl!
 */
function buildKnurledCrownMesh() {
  const knurl = geom.involuteGear({
    teeth: 28,
    module: 0.00175,
    thickness: 0.026,
    boreRadius: 0.0,
    spokes: 0,
    bevel: 0.0014,
  });
  const stem = geom.cylinder(0.010, 0.010, 0.034, 16, 0.001);
  const cap = geom.cylinder(0.0235, 0.0255, 0.006, 28, 0.0022);

  // Build along Y, then rotate -90 deg around Z so crown axis points along +X!
  const yAligned = geom.mergeMeshes([
    geom.transformMesh(stem, mat4.fromTRS([0, -0.015, 0], [0, 0, 0], [1, 1, 1])),
    geom.transformMesh(knurl, mat4.fromTRS([0, 0.008, 0], [0, 0, 0], [1, 1, 1])),
    geom.transformMesh(cap, mat4.fromTRS([0, 0.022, 0], [0, 0, 0], [1, 1, 1])),
  ]);
  return geom.transformMesh(yAligned, mat4.fromTRS([0, 0, 0], [0, 0, -Math.PI * 0.5], [1, 1, 1]));
}

/**
 * Turned chronograph start/stop & reset pushers at 2 o'clock and 4 o'clock (`lathe`).
 */
function buildChronoPusherMesh() {
  const pusherY = geom.lathe([
    [0.011, 0.000],
    [0.011, 0.012],
    [0.008, 0.014],
    [0.008, 0.024],
    [0.017, 0.026],
    [0.0185, 0.036],
    [0.016, 0.039],
    [0.0,   0.040],
  ], 28, { capBottom: true, capTop: false });
  return geom.transformMesh(pusherY, mat4.fromTRS([0, 0, 0], [0, 0, -Math.PI * 0.5], [1, 1, 1]));
}

/**
 * Skeletonized Open-Heart Anisotropic Sunburst Dial (`extrude2D` with 3 precision exhibition apertures + bore!)
 * Remember `extrude2D(..., { axis: 'y' })` maps 2D `(u, v) -> 3D (x = u, y = w, z = -v)`.
 */
function buildSkeletonDialMesh(apertures) {
  const outer = circlePoly2D(0, 0, 0.172, 72, false);
  const holes = [
    // Central hand pinion bore
    circlePoly2D(0, 0, 0.011, 20, true),
    // Exhibition apertures mapped via (u = x, v = -z)
    ...apertures.map((ap) => circlePoly2D(ap.x, -ap.z, ap.r, 40, true)),
  ];
  return geom.extrude2D(outer, 0.0052, {
    holes,
    bevelSize: 0.0012,
    bevelSegs: 2,
    centerZ: true,
    axis: 'y',
  });
}

/**
 * Applied faceted rose-gold hour indices (double baton at 12, faceted batons around perimeter),
 * chamfered skeleton aperture bezel rings, and recessed 30-min chronograph subdial ring.
 */
function buildDialFurnitureMeshes(apertures) {
  const goldParts = [];
  const lumeParts = [];

  // 12 radial applied baton hour markers
  for (let h = 0; h < 12; h++) {
    const ang = (h / 12) * Math.PI * 2; // 0 = 12 o'clock (-Z)
    const sx = Math.sin(ang);
    const cz = -Math.cos(ang);
    const rCenter = 0.147;
    const isCardinal = h % 3 === 0;
    const len = isCardinal ? 0.028 : 0.022;
    const wid = isCardinal ? 0.0072 : 0.0052;

    if (h === 0) {
      // Iconic double baton at 12 o'clock!
      for (const off of [-0.0065, 0.0065]) {
        const b = geom.bevelBox(wid * 0.85, 0.0046, len, 0.0012, 1);
        goldParts.push(geom.transformMesh(b, mat4.fromTRS([off, 0.0715, -rCenter], [0, 0, 0], [1, 1, 1])));
        const l = geom.bevelBox(wid * 0.42, 0.0015, len * 0.65, 0.0004, 1);
        lumeParts.push(geom.transformMesh(l, mat4.fromTRS([off, 0.0740, -rCenter], [0, 0, 0], [1, 1, 1])));
      }
    } else {
      const b = geom.bevelBox(wid, 0.0042, len, 0.0011, 1);
      const m = mat4.fromTRS([sx * rCenter, 0.0714, cz * rCenter], [0, -ang, 0], [1, 1, 1]);
      goldParts.push(geom.transformMesh(b, m));
      if (isCardinal) {
        const l = geom.bevelBox(wid * 0.45, 0.0014, len * 0.62, 0.0004, 1);
        lumeParts.push(geom.transformMesh(l, mat4.fromTRS([sx * rCenter, 0.0736, cz * rCenter], [0, -ang, 0], [1, 1, 1])));
      }
    }
  }

  // 60 fine minute chapter pips around outer dial rim
  const pip = geom.bevelBox(0.0016, 0.0016, 0.0068, 0.0004, 1);
  for (let m = 0; m < 60; m++) {
    if (m % 5 === 0) continue;
    const ang = (m / 60) * Math.PI * 2;
    const r = 0.1625;
    goldParts.push(geom.transformMesh(pip, mat4.fromTRS([Math.sin(ang) * r, 0.0706, -Math.cos(ang) * r], [0, -ang, 0], [1, 1, 1])));
  }

  // Gleaming rose-gold chamfered frame rings around all 3 skeleton exhibition windows!
  for (const ap of apertures) {
    const ring = geom.torus(ap.r + 0.0018, 0.0026, 44, 12);
    goldParts.push(geom.transformMesh(ring, mat4.fromTRS([ap.x, 0.0704, ap.z], [0, 0, 0], [1, 1, 1])));
  }

  // Recessed 30-min chronograph subdial ring at 2:30 (+0.074, -0.044)
  const subX = 0.074;
  const subZ = -0.044;
  const subR = 0.038;
  goldParts.push(geom.transformMesh(geom.torus(subR, 0.0020, 40, 10), mat4.fromTRS([subX, 0.0708, subZ], [0, 0, 0], [1, 1, 1])));
  const subTick = geom.bevelBox(0.0013, 0.0015, 0.0055, 0.0003, 1);
  for (let k = 0; k < 12; k++) {
    const a = (k / 12) * Math.PI * 2;
    goldParts.push(geom.transformMesh(
      subTick,
      mat4.fromTRS([subX + Math.sin(a) * (subR - 0.005), 0.0706, subZ - Math.cos(a) * (subR - 0.005)], [0, -a, 0], [1, 1, 1])
    ));
  }

  return {
    goldFurniture: geom.mergeMeshes(goldParts),
    lumeInlays: geom.mergeMeshes(lumeParts),
    subdialCenter: [subX, 0.0728, subZ],
  };
}

/**
 * Sculpted horological movement bridges (spanning across gear axes + balance cock bridge).
 */
function buildMovementBridgesMesh(balancePos) {
  const parts = [];
  // Sweeping upper movement gear bridge
  const bridgePoly = [
    [-0.13, 0.06],
    [ 0.02, 0.11],
    [ 0.12, 0.06],
    [ 0.13, 0.02],
    [ 0.04, 0.025],
    [-0.08, 0.015],
  ];
  const mainBridge = geom.extrude2D(bridgePoly, 0.0046, { bevelSize: 0.0012, bevelSegs: 2, axis: 'y' });
  parts.push(geom.transformMesh(mainBridge, mat4.fromTRS([0, 0.0515, 0], [0, 0, 0], [1, 1, 1])));

  // Graceful balance cock bridge arching over the open-heart balance wheel!
  const bx = balancePos[0];
  const bz = balancePos[2];
  const cockPoly = [
    [bx - 0.052, -(bz + 0.028)],
    [bx - 0.026, -(bz + 0.036)],
    [bx + 0.012, -(bz - 0.006)],
    [bx + 0.010, -(bz - 0.016)],
    [bx - 0.012, -(bz - 0.014)],
    [bx - 0.046, -(bz + 0.006)],
  ];
  const balanceCock = geom.extrude2D(cockPoly, 0.0038, { bevelSize: 0.0010, bevelSegs: 2, axis: 'y' });
  parts.push(geom.transformMesh(balanceCock, mat4.fromTRS([0, 0.0622, 0], [0, 0, 0], [1, 1, 1])));

  return geom.mergeMeshes(parts);
}

/**
 * Oscillating spoked rose-gold Balance Wheel with 8 micro inertia timing screws.
 */
function buildBalanceWheelMesh() {
  const parts = [];
  const rimR = 0.038;
  parts.push(geom.torus(rimR, 0.0028, 44, 12));

  // 3 sculpted spokes meeting the central collet hub
  const spoke = geom.bevelBox(rimR * 1.92, 0.0024, 0.0034, 0.0005, 1);
  for (let i = 0; i < 3; i++) {
    parts.push(geom.transformMesh(spoke, mat4.fromTRS([0, 0, 0], [0, (i / 3) * Math.PI, 0], [1, 1, 1])));
  }
  parts.push(geom.cylinder(0.0068, 0.0068, 0.0062, 18, 0.001));

  // 8 horological timing poising weights around rim perimeter
  const screw = geom.cylinder(0.0020, 0.0020, 0.0052, 8, 0.0005);
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + 0.22;
    const m = mat4.fromTRS(
      [Math.cos(a) * (rimR + 0.0036), 0, Math.sin(a) * (rimR + 0.0036)],
      [0, -a, Math.PI * 0.5],
      [1, 1, 1]
    );
    parts.push(geom.transformMesh(screw, m));
  }
  return geom.mergeMeshes(parts);
}

/**
 * Blued-steel Archimedean spiral Hairspring (`tubeSpline`).
 */
function buildHairspringMesh() {
  const pts = [];
  const turns = 5.5;
  const steps = 120;
  const rStart = 0.0065;
  const rEnd = 0.0285;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const ang = t * turns * Math.PI * 2;
    const r = rStart + (rEnd - rStart) * t;
    pts.push([Math.cos(ang) * r, t * 0.0008, Math.sin(ang) * r]);
  }
  return geom.tubeSpline(pts, 0.00072, { radialSegs: 6, capEnds: true });
}

/**
 * Faceted luxury Dauphine Hour / Minute hand (centered at pivot [0, 0, 0], pointing to 12 o'clock `-Z`).
 */
function buildDauphineHandMesh(length, baseWidth, tailLength) {
  const poly = [
    [0, -tailLength],
    [baseWidth * 0.5, 0],
    [baseWidth * 0.34, length * 0.72],
    [0, length],
    [-baseWidth * 0.34, length * 0.72],
    [-baseWidth * 0.5, 0],
  ];
  const blade = geom.extrude2D(poly, 0.0024, { bevelSize: 0.0008, bevelSegs: 1, axis: 'y' });
  const boss = geom.cylinder(baseWidth * 0.78, baseWidth * 0.85, 0.0044, 20, 0.0008);
  return geom.mergeMeshes([blade, boss]);
}

/**
 * Slender sweeping blued-steel chronograph seconds hand with crescent counterweight tail.
 */
function buildChronoSecondsHandMesh() {
  const poly = [
    [0, -0.042],
    [0.0032, -0.022],
    [0.0018, 0.0],
    [0.0009, 0.156],
    [0, 0.162],
    [-0.0009, 0.156],
    [-0.0018, 0.0],
    [-0.0032, -0.022],
  ];
  const needle = geom.extrude2D(poly, 0.0015, { bevelSize: 0.0003, bevelSegs: 1, axis: 'y' });
  const tailRing = geom.transformMesh(geom.torus(0.0068, 0.0014, 20, 8), mat4.fromTRS([0, 0, 0.036], [0, 0, 0], [1, 1, 1]));
  const cap = geom.cylinder(0.0052, 0.0056, 0.0045, 20, 0.0008);
  return geom.mergeMeshes([needle, tailRing, cap]);
}

// ============================================================================
// 2. Main Exported Showcase Factory (`createChronographWatchShowcase`)
// ============================================================================
export async function createChronographWatchShowcase() {
  // 1. Generate 5 mathematically exact involute spur gears (ISO/AGMA 20 deg pressure angle)
  const gearSpecs = [
    { id: 'gear_center', teeth: 36, spokes: 5, thickness: 0.0068, boreRadius: 0.0065, matKey: 'brass' },
    { id: 'gear_barrel', teeth: 48, spokes: 6, thickness: 0.0074, boreRadius: 0.0090, matKey: 'rhodium' },
    { id: 'gear_third',  teeth: 24, spokes: 5, thickness: 0.0066, boreRadius: 0.0048, matKey: 'brass' },
    { id: 'gear_fourth', teeth: 18, spokes: 4, thickness: 0.0064, boreRadius: 0.0038, matKey: 'roseGold' },
    { id: 'gear_escape', teeth: 15, spokes: 3, thickness: 0.0062, boreRadius: 0.0032, matKey: 'brass' },
  ];

  const gearMeshes = {};
  const solverNodes = [];
  const gearY = 0.044;

  for (const sp of gearSpecs) {
    const mesh = geom.involuteGear({
      teeth: sp.teeth,
      module: GEAR_MODULE,
      thickness: sp.thickness,
      boreRadius: sp.boreRadius,
      spokes: sp.spokes,
      bevel: 0.00055,
      pressureAngleDeg: 20,
      backlash: 0.025,
    });
    gearMeshes[sp.id] = mesh;
    solverNodes.push({
      id: sp.id,
      pos: [0, gearY, 0],
      rot: [0, 0, 0],
      mesh,
    });
  }

  // Coaxial hands & central pinion solved via `constrain.coaxial`
  solverNodes.push(
    { id: 'hand_hour',    pos: [0, 0.078, 0], rot: [0, 0, 0], size: [0.02, 0.004, 0.12], allowOverlap: true },
    { id: 'hand_minute',  pos: [0, 0.084, 0], rot: [0, 0, 0], size: [0.02, 0.004, 0.16], allowOverlap: true },
    { id: 'hand_seconds', pos: [0, 0.090, 0], rot: [0, 0, 0], size: [0.01, 0.003, 0.20], allowOverlap: true }
  );

  // Exact horological kinematic constraint graph!
  const kinematicConstraints = [
    constrain.tangent('gear_barrel', 'gear_center', { theta: 2.42, alignPhase: true }),
    constrain.gearRatio('gear_barrel', 'gear_center'),

    constrain.tangent('gear_third', 'gear_center', { theta: -0.58, alignPhase: true }),
    constrain.gearRatio('gear_third', 'gear_center'),

    constrain.tangent('gear_fourth', 'gear_third', { theta: -1.62, alignPhase: true }),
    constrain.gearRatio('gear_fourth', 'gear_third'),

    constrain.tangent('gear_escape', 'gear_fourth', { theta: -2.84, alignPhase: true }),
    constrain.gearRatio('gear_escape', 'gear_fourth'),

    constrain.coaxial('hand_hour',    'gear_center', { axis: 'y', axialOffset: 0.034 }),
    constrain.coaxial('hand_minute',  'gear_center', { axis: 'y', axialOffset: 0.040 }),
    constrain.coaxial('hand_seconds', 'gear_center', { axis: 'y', axialOffset: 0.046 }),
  ];

  const solved = solveConstraints(solverNodes, kinematicConstraints);
  if (solved.conflicts.length > 0) {
    throw new Error(`Chronograph gear train constraint conflict: ${JSON.stringify(solved.conflicts)}`);
  }

  // Extract exact solved poses & phase offsets for zero-collision live animation!
  const gearPoses = {};
  for (const sp of gearSpecs) {
    const rn = solved.resolvedNodes[sp.id];
    gearPoses[sp.id] = {
      pos: [...rn.pos],
      phaseOffset: rn.kinematics?.phaseOffset ?? 0,
      teeth: sp.teeth,
      drivenBy: rn.kinematics?.drivenBy ?? null,
    };
  }

  // 2. Build all static & dynamic watch geometry
  const balancePos = [-0.068, 0.0555, 0.052];
  const apertures = [
    { x: balancePos[0], z: balancePos[2], r: 0.046 }, // 7:30 Open-Heart Balance Wheel & Hairspring!
    { x: 0.032,         z: 0.066,         r: 0.035 }, // 5:30 Escapement & Fourth Wheel Window!
    { x: -0.058,        z: -0.052,        r: 0.040 }, // 10:30 Mainspring Barrel Window!
  ];

  const plinthGeo = geom.cylinder(0.36, 0.38, 0.028, 72, 0.005);
  const caseGeo = buildWatchCaseMesh();
  const bezelGeo = buildRoseGoldBezelMesh();
  const lugsGeo = buildLugsAndGuardsMesh();
  const strapsGeo = buildStrapStubsMesh();
  const crownGeo = buildKnurledCrownMesh();
  const pusherGeo = buildChronoPusherMesh();
  const mainplateGeo = geom.cylinder(0.175, 0.175, 0.012, 64, 0.002);
  const bridgesGeo = buildMovementBridgesMesh(balancePos);
  const dialGeo = buildSkeletonDialMesh(apertures);
  const { goldFurniture, lumeInlays, subdialCenter } = buildDialFurnitureMeshes(apertures);
  const balanceWheelGeo = buildBalanceWheelMesh();
  const hairspringGeo = buildHairspringMesh();
  const hourHandGeo = buildDauphineHandMesh(0.098, 0.013, 0.022);
  const minuteHandGeo = buildDauphineHandMesh(0.142, 0.010, 0.026);
  const secondsHandGeo = buildChronoSecondsHandMesh();
  const subHandGeo = buildDauphineHandMesh(0.031, 0.0046, 0.008);
  const sapphireGeo = buildSapphireCrystalMesh();
  const rubyJewelGeo = geom.cylinder(0.0052, 0.0058, 0.0038, 20, 0.0012);
  const chatonGeo = geom.torus(0.0062, 0.0014, 24, 8);
  const bluedScrewGeo = geom.cylinder(0.0042, 0.0042, 0.0024, 14, 0.0006);

  // 3. Studio Commercial Lighting Environment (3 architectural softboxes!)
  const env = {
    ...ENVIRONMENT_PRESETS.studio,
    preset: 'studio',
    sunElevation: 56,
    sunAzimuth: 32,
    sunColor: [1.0, 0.97, 0.93],
    sunIntensity: 1.75,
    ambientIntensity: 0.92,
    exposure: 1.08,
    bloomStrength: 0.14,
    bloomThreshold: 1.75,
    vignette: 0.18,
    softboxes: [
      { dir: [0.22, 0.92, 0.30],   color: [1.00, 0.98, 0.95], intensity: 2.5, width: 0.30 }, // Overhead key diffuser
      { dir: [-0.84, 0.40, -0.36], color: [0.76, 0.88, 1.00], intensity: 2.4, width: 0.22 }, // Cool architectural rim strip
      { dir: [0.80, 0.30, -0.52],  color: [1.00, 0.86, 0.70], intensity: 1.9, width: 0.28 }, // Warm champagne accent strip
    ],
  };

  const scene = createScene(env);
  // Subtle warm macro key light to spark specular glints inside the recessed gear teeth!
  scene.addLight({
    type: 'point',
    pos: [0.35, 0.55, 0.32],
    color: [1.0, 0.96, 0.90],
    intensity: 1.4,
    range: 4.5,
    radius: 0.12,
  });
  scene.addLight({
    type: 'point',
    pos: [-0.42, 0.36, -0.28],
    color: [0.74, 0.88, 1.0],
    intensity: 1.1,
    range: 4.5,
    radius: 0.14,
  });

  // 4. Calibrated Horological Materials
  const matPlinth = scene.addMaterial({
    id: 'obsidian_plinth',
    texture: 'titanium',
    albedo: [0.065, 0.072, 0.088],
    roughness: 0.48,
    metallic: 0.32,
    anisotropy: 0.42,
    anisoMode: 'radial',
    clearcoat: 0.08,
    clearcoatRoughness: 0.24,
    edgeWear: 0.16,
    cavityDarken: 0.55,
    uvScale: 2.5,
  });
  const matTitanium = scene.addMaterial({
    id: 'brushed_titanium',
    texture: 'titanium',
    bakePreset: 'titanium',
    albedo: [0.86, 0.89, 0.93],
    roughness: 0.24,
    metallic: 0.95,
    anisotropy: 0.78,
    anisoMode: 'lathe',
    edgeWear: 0.42,
    cavityDarken: 0.52,
    uvScale: 4.0,
  });
  const matRoseGold = scene.addMaterial({
    id: 'rose_gold_18k',
    texture: 'brass',
    bakePreset: 'brass',
    albedo: [0.98, 0.67, 0.53],
    roughness: 0.13,
    metallic: 0.98,
    clearcoat: 0.32,
    clearcoatRoughness: 0.06,
    edgeWear: 0.48,
    cavityDarken: 0.42,
    uvScale: 5.0,
  });
  const matBrassGear = scene.addMaterial({
    id: 'horological_brass',
    texture: 'brass',
    bakePreset: 'brass',
    albedo: [0.98, 0.90, 0.66],
    roughness: 0.20,
    metallic: 0.96,
    anisotropy: 0.62,
    anisoMode: 'radial',
    edgeWear: 0.55,
    cavityDarken: 0.58,
    uvScale: 6.0,
  });
  const matRhodium = scene.addMaterial({
    id: 'rhodium_steel',
    texture: 'titanium',
    bakePreset: 'titanium',
    albedo: [0.92, 0.94, 0.98],
    roughness: 0.16,
    metallic: 0.98,
    anisotropy: 0.72,
    anisoMode: 'radial',
    edgeWear: 0.48,
    cavityDarken: 0.52,
    uvScale: 6.0,
  });
  const matMainplate = scene.addMaterial({
    id: 'anthracite_mainplate',
    texture: 'titanium',
    albedo: [0.16, 0.18, 0.22],
    roughness: 0.34,
    metallic: 0.90,
    anisotropy: 0.45,
    anisoMode: 'radial',
    edgeWear: 0.30,
    cavityDarken: 0.68,
    uvScale: 8.0,
  });
  const matSunburstDial = scene.addMaterial({
    id: 'sunburst_dial',
    texture: 'titanium',
    bakePreset: 'titanium',
    albedo: [0.15, 0.22, 0.34],
    roughness: 0.24,
    metallic: 0.90,
    anisotropy: 0.88,
    anisoMode: 'radial',
    anisoAngle: 0.0,
    clearcoat: 0.38,
    clearcoatRoughness: 0.08,
    edgeWear: 0.35,
    cavityDarken: 0.50,
    uvScale: 5.0,
  });
  const matBluedSteel = scene.addMaterial({
    id: 'heat_blued_steel',
    texture: 'titanium',
    albedo: [0.12, 0.38, 0.96],
    roughness: 0.12,
    metallic: 0.97,
    clearcoat: 0.45,
    clearcoatRoughness: 0.05,
    edgeWear: 0.35,
    cavityDarken: 0.35,
    uvScale: 4.0,
  });
  const matRuby = scene.addMaterial({
    id: 'synthetic_ruby',
    albedo: [0.85, 0.04, 0.16],
    roughness: 0.06,
    metallic: 0.05,
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
    ior: 1.77,
    emissive: [0.35, 0.02, 0.06],
    emissiveIntensity: 0.55,
  });
  const matLume = scene.addMaterial({
    id: 'super_luminova',
    albedo: [0.82, 0.98, 0.92],
    roughness: 0.35,
    metallic: 0.0,
    emissive: [0.42, 0.96, 0.82],
    emissiveIntensity: 1.65,
  });
  const matStrap = scene.addMaterial({
    id: 'alligator_strap',
    texture: 'slate',
    albedo: [0.22, 0.20, 0.19],
    roughness: 0.72,
    metallic: 0.0,
    edgeWear: 0.28,
    cavityDarken: 0.65,
    uvScale: 6.0,
  });
  const matSapphire = scene.addMaterial({
    id: 'optical_sapphire',
    kind: 'glass',
    albedo: [0.98, 0.99, 1.0],
    roughness: 0.02,
    metallic: 0.0,
    ior: 1.77,
    transmission: 0.96,
    thickness: 0.022,
    dispersion: 0.034,
    absorption: [0.02, 0.03, 0.05],
  });

  // 5. Assemble Complete Watch Scene & Track Numeric Indices for 0.02 ms Live Transform Updates!
  const idxMap = {};
  const addTracked = (id, mesh, mat, opts = {}) => {
    const entry = scene.add(id, mesh, mat, opts);
    idxMap[id] = scene.objects.indexOf(entry);
    return entry;
  };

  addTracked('watch/display_plinth', plinthGeo, matPlinth, { pos: [0, -0.014, 0], castShadow: false });
  addTracked('watch/titanium_case', caseGeo, matTitanium);
  addTracked('watch/rose_gold_bezel', bezelGeo, matRoseGold);
  addTracked('watch/sculpted_lugs', lugsGeo, matTitanium);
  addTracked('watch/strap_stubs', strapsGeo, matStrap);
  addTracked('watch/winding_crown', crownGeo, matRoseGold, { pos: [0.222, 0.046, 0] });

  // Chronograph pushers at 2 o'clock (-32 deg) and 4 o'clock (+32 deg)
  for (const [name, ang] of [['watch/pusher_start', -0.56], ['watch/pusher_reset', 0.56]]) {
    const r = 0.206;
    addTracked(name, pusherGeo, matRoseGold, {
      pos: [Math.cos(ang) * r, 0.046, Math.sin(ang) * r],
      rot: [0, -ang, 0],
    });
  }

  addTracked('watch/mainplate', mainplateGeo, matMainplate, { pos: [0, 0.026, 0] });
  addTracked('watch/movement_bridges', bridgesGeo, matRhodium);
  addTracked('watch/sunburst_dial', dialGeo, matSunburstDial, { pos: [0, 0.0675, 0] });
  addTracked('watch/dial_indices', goldFurniture, matRoseGold);
  addTracked('watch/dial_lume', lumeInlays, matLume, { castShadow: false });

  // 5 Real Meshing Involute Gears + Coaxial Synthetic Ruby Bearings!
  const matByKey = { brass: matBrassGear, rhodium: matRhodium, roseGold: matRoseGold };
  for (const sp of gearSpecs) {
    const gp = gearPoses[sp.id];
    const rn = solved.resolvedNodes[sp.id];
    addTracked(`watch/${sp.id}`, gearMeshes[sp.id], matByKey[sp.matKey], {
      pos: rn.pos,
      rot: rn.rot,
    });
    // Coaxial ruby jewel bearing & rose-gold chaton sitting cleanly on every arbor!
    addTracked(`watch/${sp.id}_ruby`, rubyJewelGeo, matRuby, {
      pos: [gp.pos[0], gp.pos[1] + 0.0052, gp.pos[2]],
      castShadow: false,
    });
    addTracked(`watch/${sp.id}_chaton`, chatonGeo, matRoseGold, {
      pos: [gp.pos[0], gp.pos[1] + 0.0052, gp.pos[2]],
      castShadow: false,
    });
  }

  // Oscillating Balance Wheel, Blued-Steel Hairspring & Balance Cap Ruby Jewel
  addTracked('watch/balance_wheel', balanceWheelGeo, matRoseGold, { pos: balancePos });
  addTracked('watch/hairspring', hairspringGeo, matBluedSteel, { pos: [balancePos[0], balancePos[1] + 0.0038, balancePos[2]] });
  addTracked('watch/balance_ruby', rubyJewelGeo, matRuby, {
    pos: [balancePos[0], 0.0645, balancePos[2]],
    castShadow: false,
  });
  addTracked('watch/balance_chaton', chatonGeo, matRoseGold, {
    pos: [balancePos[0], 0.0645, balancePos[2]],
    castShadow: false,
  });

  // Decorative heat-blued bridge screws
  for (const [i, sp] of [[0, [-0.105, 0.0545, -0.048]], [1, [0.095, 0.0545, -0.042]], [2, [-0.108, 0.0645, 0.072]]]) {
    addTracked(`watch/blued_screw_${i}`, bluedScrewGeo, matBluedSteel, { pos: sp, castShadow: false });
  }

  // Coaxial Hands (10:09:38 classic horological commercial pose initially!)
  let chronoSeconds = 38.0;
  let clockMinutes = 10 * 60 + 9.6; // 10:09:36
  let speedMultiplier = 1;
  let sapphireVisible = true;
  let crownSpinAngle = 0;

  const computeHandAngles = () => ({
    secAngle: -(chronoSeconds / 60) * Math.PI * 2,
    minAngle: -((clockMinutes % 60) / 60) * Math.PI * 2,
    hrAngle: -((clockMinutes / 720) % 1) * Math.PI * 2,
    subAngle: -((chronoSeconds / 1800) % 1) * Math.PI * 2,
  });
  const initHands = computeHandAngles();

  addTracked('watch/hand_hour', hourHandGeo, matRoseGold, { pos: [0, 0.078, 0], rot: [0, initHands.hrAngle, 0] });
  addTracked('watch/hand_minute', minuteHandGeo, matRoseGold, { pos: [0, 0.084, 0], rot: [0, initHands.minAngle, 0] });
  addTracked('watch/hand_seconds', secondsHandGeo, matBluedSteel, { pos: [0, 0.090, 0], rot: [0, initHands.secAngle, 0] });
  addTracked('watch/subdial_hand', subHandGeo, matRoseGold, { pos: subdialCenter, rot: [0, initHands.subAngle, 0] });

  // Domed Optical Sapphire Crystal (`layer: 'glass'`)
  addTracked('watch/sapphire_crystal', sapphireGeo, matSapphire, {
    pos: [0, 0, 0],
    layer: 'glass',
    castShadow: false,
  });

  // 6. Live Mechanical Animation & Interactive Controls
  const heroCamera = {
    eye: [0.22, 0.44, 0.48],
    target: [0.0, 0.045, 0.015],
    fovDeg: 36,
    near: 0.008,
    far: 30,
  };

  const escapementCamera = {
    eye: [-0.04, 0.21, 0.24],
    target: [-0.025, 0.052, 0.056],
    fovDeg: 32,
    near: 0.005,
    far: 30,
  };

  function pushMechanicalTransforms(viewer, simTimeSec = 0) {
    if (!viewer) return;
    // Drive center wheel smoothly from elapsed chrono seconds, then propagate exact gearRatio through ALL 5 gears!
    const centerRot = -(chronoSeconds / 60) * Math.PI * 2 * 0.6;
    const barrelRot = computeGearRatioAngle(centerRot, 36, 48, gearPoses.gear_barrel.phaseOffset);
    const thirdRot  = computeGearRatioAngle(centerRot, 36, 24, gearPoses.gear_third.phaseOffset);
    const fourthRot = computeGearRatioAngle(thirdRot,  24, 18, gearPoses.gear_fourth.phaseOffset);
    const escapeRot = computeGearRatioAngle(fourthRot, 18, 15, gearPoses.gear_escape.phaseOffset);

    viewer.updateTransform(idxMap['watch/gear_center'], { pos: gearPoses.gear_center.pos, rot: [0, centerRot, 0], scale: [1, 1, 1] });
    viewer.updateTransform(idxMap['watch/gear_barrel'], { pos: gearPoses.gear_barrel.pos, rot: [0, barrelRot, 0], scale: [1, 1, 1] });
    viewer.updateTransform(idxMap['watch/gear_third'],  { pos: gearPoses.gear_third.pos,  rot: [0, thirdRot,  0], scale: [1, 1, 1] });
    viewer.updateTransform(idxMap['watch/gear_fourth'], { pos: gearPoses.gear_fourth.pos, rot: [0, fourthRot, 0], scale: [1, 1, 1] });
    viewer.updateTransform(idxMap['watch/gear_escape'], { pos: gearPoses.gear_escape.pos, rot: [0, escapeRot, 0], scale: [1, 1, 1] });

    // 4 Hz (28,800 vph) oscillating balance wheel + gently breathing hairspring!
    const oscAngle = speedMultiplier === 0 ? 0 : Math.sin(simTimeSec * Math.PI * 8.0) * 1.15;
    viewer.updateTransform(idxMap['watch/balance_wheel'], { pos: balancePos, rot: [0, oscAngle, 0], scale: [1, 1, 1] });
    const breath = 1.0 + oscAngle * 0.032;
    viewer.updateTransform(idxMap['watch/hairspring'], {
      pos: [balancePos[0], balancePos[1] + 0.0038, balancePos[2]],
      rot: [0, oscAngle * 0.22, 0],
      scale: [breath, 1.0, breath],
    });

    // Coaxial watch hands & 30-min chronograph subdial hand
    const h = computeHandAngles();
    viewer.updateTransform(idxMap['watch/hand_hour'],    { pos: [0, 0.078, 0], rot: [0, h.hrAngle,  0], scale: [1, 1, 1] });
    viewer.updateTransform(idxMap['watch/hand_minute'],  { pos: [0, 0.084, 0], rot: [0, h.minAngle, 0], scale: [1, 1, 1] });
    viewer.updateTransform(idxMap['watch/hand_seconds'], { pos: [0, 0.090, 0], rot: [0, h.secAngle, 0], scale: [1, 1, 1] });
    viewer.updateTransform(idxMap['watch/subdial_hand'], { pos: subdialCenter,  rot: [0, h.subAngle, 0], scale: [1, 1, 1] });

    // Knurled crown rotation feedback when winding!
    viewer.updateTransform(idxMap['watch/winding_crown'], {
      pos: [0.222, 0.046, 0],
      rot: [crownSpinAngle, 0, 0],
      scale: [1, 1, 1],
    });
  }

  function windCrown(deltaMinutes = 15, viewer = null) {
    clockMinutes += deltaMinutes;
    chronoSeconds += deltaMinutes * 4.0;
    crownSpinAngle += deltaMinutes * 0.55;
    pushMechanicalTransforms(viewer, chronoSeconds);
    return { clockMinutes, chronoSeconds };
  }

  function toggleSapphire(viewer = null) {
    sapphireVisible = !sapphireVisible;
    if (viewer) {
      const s = sapphireVisible ? 1 : 0;
      viewer.updateTransform(idxMap['watch/sapphire_crystal'], {
        pos: [0, sapphireVisible ? 0 : -10, 0],
        rot: [0, 0, 0],
        scale: [s, s, s],
      });
    }
    return { sapphireVisible };
  }

  function setSpeed(mult = 1) {
    speedMultiplier = Number(mult) || 0;
    return { speedMultiplier };
  }

  function onTick(dt, t, viewer) {
    if (speedMultiplier !== 0) {
      chronoSeconds += dt * speedMultiplier;
      clockMinutes += (dt * speedMultiplier) / 60;
    }
    pushMechanicalTransforms(viewer, t);
  }

  const meshChecks = solved.diagnostics.filter((d) => d.kind === 'gear_mesh_check');
  return {
    id: 'chronograph-watch',
    title: 'Chronograph Caliber G4',
    scene,
    camera: heroCamera,
    escapementCamera,
    stats: {
      gearCount: gearSpecs.length,
      totalTeeth: gearSpecs.reduce((a, b) => a + b.teeth, 0),
      meshedPairs: meshChecks.length,
      maxPhaseError: Math.max(0, ...meshChecks.map((c) => c.phaseError)),
      conflicts: solved.conflicts.length,
    },
    getState: () => ({
      sapphireVisible,
      speedMultiplier,
      chronoSeconds,
      clockMinutes,
    }),
    windCrown,
    toggleSapphire,
    setSpeed,
    onTick,
  };
}

export default createChronographWatchShowcase;
