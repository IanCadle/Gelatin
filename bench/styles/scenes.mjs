// Canonical engine-neutral specifications for the 7 Core Flagship Hero Style Scenes (v4.0 §3.2):
//   S-01 Photoreal Product     (agx)
//   S-02 Archviz Interior      (agx)
//   S-03 Outdoor Nature        (agx)
//   S-04 Toon / Cel            (pbr-neutral)
//   S-05 Low-Poly Flat-Shaded  (pbr-neutral)
//   S-09 Neon / Sci-Fi Emissive(agx)
//   S-10 Clay / Studio Matte   (agx)
//
// Every scene defines identical geometry/transforms/lights/materials/cameras, locked exposure
// (`autoExposure: false`), 1920x1080 primary (1280x720 secondary), per-style tone mapper,
// 3-5 fixed viewpoints (for Cycles dev stills), a deterministic motion path (for V2/V3),
// and 4 matched quality presets (for V6 Iso-Quality Pareto Front sweeps).

export const CORE_STYLE_IDS = Object.freeze(['S-01', 'S-02', 'S-03', 'S-04', 'S-05', 'S-09', 'S-10']);

export const RESOLUTIONS = Object.freeze({
  primary: Object.freeze({ width: 1920, height: 1080 }),
  secondary: Object.freeze({ width: 1280, height: 720 }),
});

/** Matched quality presets swept identically across Gelatin and Three.js for V6 Pareto fronts. */
export const QUALITY_PRESETS = Object.freeze({
  low: Object.freeze({
    id: 'low', msaa: 1, shadowSize: 512, shadows: true, ao: false, gi: false, ssr: false, taa: false, bloom: false, aoSamples: 0, internalScale: 0.75,
  }),
  medium: Object.freeze({
    id: 'medium', msaa: 1, shadowSize: 1024, shadows: true, ao: true, gi: false, ssr: false, taa: true, bloom: true, aoSamples: 4, internalScale: 0.85,
  }),
  high: Object.freeze({
    id: 'high', msaa: 4, shadowSize: 1536, shadows: true, ao: true, gi: true, ssr: true, taa: true, bloom: true, aoSamples: 8, internalScale: 1.0,
  }),
  ultra: Object.freeze({
    id: 'ultra', msaa: 4, shadowSize: 2048, shadows: true, ao: true, gi: true, ssr: true, taa: true, bloom: true, aoSamples: 16, internalScale: 1.0,
  }),
});

/** Deterministic Mulberry32 PRNG so scene layouts are 100% reproducible across engines & Cycles. */
function makeRng(seed) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    range: (a, b) => a + (b - a) * next(),
  };
}

/** Synthesizes a deterministic equirectangular linear Float32 studio HDRI (128x64) shared identically across both engines. */
export function createStudioHdriData(width = 128, height = 64) {
  const data = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    const theta = v * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width;
      const phi = u * Math.PI * 2;
      const dx = sinT * Math.cos(phi), dy = cosT, dz = sinT * Math.sin(phi);

      // Soft studio gradient + 2 softboxes (key warm upper-right, fill cool left, overhead strip)
      let r = dy > 0 ? 0.14 + 0.12 * dy : 0.06;
      let g = dy > 0 ? 0.15 + 0.13 * dy : 0.06;
      let b = dy > 0 ? 0.18 + 0.16 * dy : 0.07;

      const keyDot = Math.max(0, dx * 0.62 + dy * 0.64 + dz * 0.45);
      if (keyDot > 0.88) {
        const k = Math.pow((keyDot - 0.88) / 0.12, 1.5) * 6.5;
        r += k * 1.05; g += k * 0.96; b += k * 0.84;
      }
      const fillDot = Math.max(0, dx * -0.72 + dy * 0.48 + dz * 0.50);
      if (fillDot > 0.86) {
        const k = Math.pow((fillDot - 0.86) / 0.14, 1.5) * 3.2;
        r += k * 0.78; g += k * 0.90; b += k * 1.12;
      }
      const rimDot = Math.max(0, dy * 0.85 - dz * 0.52);
      if (rimDot > 0.92) {
        const k = ((rimDot - 0.92) / 0.08) * 4.0;
        r += k; g += k; b += k * 1.05;
      }
      const o = (y * width + x) * 4;
      data[o] = r; data[o + 1] = g; data[o + 2] = b; data[o + 3] = 1.0;
    }
  }
  return { width, height, data };
}

/** Deterministic 128x128 RGBA8 checkerboard/grid texture for clearcoat/glass refraction contrast. */
export function createCheckerTexture(size = 128, tilePx = 16, colA = [220, 224, 232, 255], colB = [44, 52, 68, 255]) {
  const rgba = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = ((Math.floor(x / tilePx) + Math.floor(y / tilePx)) & 1) === 0 ? colA : colB;
      rgba.set(c, (y * size + x) * 4);
    }
  }
  return { width: size, height: size, rgba, srgb: true };
}

/** Deterministic heightfield for S-03 Outdoor Nature (65x65 coastal island). */
export function createOutdoorHeightfield(side = 65, worldSize = 96) {
  const height = new Float32Array(side * side);
  const moisture = new Float32Array(side * side);
  const curvature = new Float32Array(side * side);
  for (let iz = 0; iz < side; iz++) {
    const z = (iz / (side - 1) - 0.5) * worldSize;
    for (let ix = 0; ix < side; ix++) {
      const x = (ix / (side - 1) - 0.5) * worldSize;
      const r2 = (x * x + z * z) / (34 * 34);
      const dome = Math.exp(-r2) * 11.5 - 1.8;
      const ridge = Math.sin(x * 0.12) * Math.cos(z * 0.11) * 2.1 + Math.sin((x + z) * 0.23) * 0.75;
      const h = dome + ridge;
      const i = iz * side + ix;
      height[i] = h;
      moisture[i] = Math.max(0, Math.min(1, 1 - (h + 1.5) / 10));
      curvature[i] = Math.max(-1, Math.min(1, Math.sin(x * 0.25) * 0.4));
    }
  }
  const sampleHeight = (x, z) => {
    const maxI = side - 1;
    const u = Math.max(0, Math.min(1, x / worldSize + 0.5)) * maxI;
    const v = Math.max(0, Math.min(1, z / worldSize + 0.5)) * maxI;
    const x0 = Math.min(side - 2, Math.floor(u)), z0 = Math.min(side - 2, Math.floor(v));
    const fx = u - x0, fz = v - z0;
    const r0 = z0 * side + x0, r1 = r0 + side;
    const h0 = height[r0] + (height[r0 + 1] - height[r0]) * fx;
    const h1 = height[r1] + (height[r1 + 1] - height[r1]) * fx;
    return h0 + (h1 - h0) * fz;
  };
  return { side, worldSize, height, moisture, curvature, sampleHeight };
}

function orbitCamera(baseEye, target, radius, height, fov, phase) {
  const ang = phase * Math.PI * 0.35;
  return {
    eye: [target[0] + Math.sin(ang) * radius, height, target[2] + Math.cos(ang) * radius],
    target,
    up: [0, 1, 0],
    fov,
    near: 0.1,
    far: 300,
  };
}

// ============================================================================
// 7 Core Flagship Style Scene Specifications
// ============================================================================

const S01 = {
  id: 'S-01',
  name: 'Photoreal Product',
  style: 'photoreal-product',
  gateTier: 'core',
  toneMapping: 'agx',
  exposure: 1.0,
  autoExposure: false,
  staticShadows: true,
  resolutions: RESOLUTIONS,
  metrics: ['V1', 'V2', 'V3', 'V5', 'V6'],
  viewpoints: {
    hero: { eye: [0.0, 2.1, 6.2], target: [0.0, 1.05, 0.0], up: [0, 1, 0], fov: 42, near: 0.1, far: 150 },
    closeup: { eye: [1.6, 1.5, 2.8], target: [0.0, 1.15, 0.0], up: [0, 1, 0], fov: 36, near: 0.05, far: 150 },
    glass: { eye: [-2.1, 1.6, 3.2], target: [-1.45, 0.9, 0.2], up: [0, 1, 0], fov: 38, near: 0.05, far: 150 },
    high: { eye: [3.4, 4.2, 4.8], target: [0.0, 0.8, 0.0], up: [0, 1, 0], fov: 44, near: 0.1, far: 150 },
  },
  motionPath: (frame, total = 60) => orbitCamera([0, 2.1, 6.2], [0, 1.05, 0], 6.2, 2.1, 42, frame / Math.max(1, total)),
  styleSpec: {
    description: 'Studio product sweep with multi-scatter metallic roughness ramp, clearcoat, and refractive glass over studio HDRI.',
    requires: ['hdri', 'clearcoat', 'transmission', 'shadows', 'specular_contrast'],
  },
  buildData() {
    const hdri = createStudioHdriData(128, 64);
    const checker = createCheckerTexture(128, 16);
    const objects = [
      // Studio floor & textured backdrop wall for glass refraction verification
      { id: 'studio_floor', shape: 'box', args: [24, 0.2, 24], pos: [0, -0.1, 0], castShadow: false, mat: { id: 'sweep', color: [0.22, 0.23, 0.26], roughness: 0.68, metallic: 0.0 } },
      { id: 'backdrop', shape: 'box', args: [12, 6, 0.2], pos: [0, 3, -4.5], castShadow: false, mat: { id: 'backdrop_mat', color: [0.85, 0.85, 0.85], roughness: 0.82, metallic: 0.0, map: checker } },
      // Central plinth + sculpted metallic torus centerpiece
      { id: 'plinth', shape: 'bevelBox', args: [2.2, 0.45, 2.2, 0.04], pos: [0, 0.225, 0], mat: { id: 'obsidian', color: [0.09, 0.10, 0.12], roughness: 0.25, metallic: 0.15, clearcoat: 0.9, clearcoatRoughness: 0.08 } },
      { id: 'hero_torus', shape: 'torus', args: [0.82, 0.26, 64, 32], pos: [0, 1.35, 0], rot: [0.35, 0.45, 0], mat: { id: 'brushed_gold', color: [0.92, 0.72, 0.34], roughness: 0.22, metallic: 0.96 } },
      { id: 'hero_core', shape: 'sphere', args: [0.38, 48, 32], pos: [0, 1.35, 0], mat: { id: 'mirror_chrome', color: [0.94, 0.95, 0.97], roughness: 0.06, metallic: 1.0 } },
      // Clear glass carafe / dome on left
      { id: 'glass_dome', shape: 'sphere', args: [0.68, 48, 32], pos: [-1.75, 0.68, 0.35], castShadow: false, mat: { id: 'clear_glass', color: [0.96, 0.99, 1.0], roughness: 0.04, metallic: 0.0, glass: true, transmission: 1.0, ior: 1.5, thickness: 0.12 } },
      // Clearcoat crimson lacquer sphere on right
      { id: 'lacquer_orb', shape: 'sphere', args: [0.62, 48, 32], pos: [1.8, 0.62, 0.35], mat: { id: 'car_paint', color: [0.78, 0.08, 0.10], roughness: 0.32, metallic: 0.45, clearcoat: 1.0, clearcoatRoughness: 0.05 } },
    ];
    // 5-ball metallic roughness calibration ramp in foreground (tests multi-scatter GGX energy conservation!)
    for (let i = 0; i < 5; i++) {
      const r = 0.08 + i * 0.21;
      objects.push({
        id: `rough_ramp_${i}`, shape: 'sphere', args: [0.24, 36, 24], pos: [(i - 2) * 0.72, 0.24, 1.85],
        mat: { id: `metal_r${i}`, color: [0.88, 0.85, 0.82], roughness: Number(r.toFixed(2)), metallic: 1.0 },
      });
    }
    return {
      environment: { preset: 'studio', sunDir: [0.55, 0.72, 0.42], sunIntensity: 2.6, ambientIntensity: 0.35, bg: [0.08, 0.09, 0.12], hdri, bloomStrength: 0.12, fogDensity: 0, waterLevel: -10000 },
      lights: [
        { type: 'point', pos: [3.2, 3.6, 2.8], color: [1.0, 0.94, 0.86], intensity: 18, range: 16, shadow: false },
        { type: 'point', pos: [-3.5, 2.4, 2.2], color: [0.76, 0.88, 1.0], intensity: 11, range: 16, shadow: false },
        { type: 'spot', pos: [0.0, 5.2, -1.8], dir: [0, -0.88, 0.47], color: [0.95, 0.97, 1.0], intensity: 28, range: 14, outerCone: 0.62, shadow: true },
      ],
      objects,
      instancedGroups: [],
      giVolumes: [],
    };
  },
};

const S02 = {
  id: 'S-02',
  name: 'Archviz Interior',
  style: 'archviz-interior',
  gateTier: 'core',
  toneMapping: 'agx',
  exposure: 1.05,
  autoExposure: false,
  staticShadows: true,
  resolutions: RESOLUTIONS,
  metrics: ['V1', 'V2', 'V3', 'V5', 'V6'],
  viewpoints: {
    hero: { eye: [-3.6, 1.75, 4.4], target: [1.2, 1.35, -1.6], up: [0, 1, 0], fov: 50, near: 0.1, far: 120 },
    window: { eye: [-2.8, 1.65, -2.5], target: [4.5, 1.4, 0.5], up: [0, 1, 0], fov: 48, near: 0.1, far: 120 },
    doorway: { eye: [0.0, 1.65, 3.8], target: [0.0, 1.45, -5.2], up: [0, 1, 0], fov: 50, near: 0.1, far: 120 },
    alcove: { eye: [2.8, 1.7, -4.2], target: [-1.5, 1.2, -7.2], up: [0, 1, 0], fov: 48, near: 0.1, far: 120 },
  },
  motionPath: (frame, total = 60) => {
    const t = frame / Math.max(1, total);
    return { eye: [-3.6 + t * 3.6, 1.75, 4.4 - t * 1.4], target: [1.2 - t * 1.2, 1.35, -1.6 - t * 2.4], up: [0, 1, 0], fov: 50, near: 0.1, far: 120 };
  },
  styleSpec: {
    description: 'Closed two-room sunlit interior with east window aperture, doorway portal, colonnade, indoor lamps, and explicit room-bounded GI volumes.',
    requires: ['gi_rooms', 'many_lamps', 'shadows', 'indoor_glass', 'no_wall_leak'],
  },
  buildData() {
    const plaster = { id: 'plaster', color: [0.84, 0.82, 0.78], roughness: 0.88, metallic: 0.0 };
    const oak = { id: 'oak_floor', color: [0.46, 0.32, 0.20], roughness: 0.42, metallic: 0.0 };
    const darkWalnut = { id: 'walnut', color: [0.22, 0.14, 0.09], roughness: 0.36, metallic: 0.0 };
    const brass = { id: 'arch_brass', color: [0.85, 0.68, 0.32], roughness: 0.24, metallic: 0.94 };
    const marble = { id: 'marble', color: [0.90, 0.89, 0.87], roughness: 0.22, metallic: 0.0 };

    const objects = [
      // Floors & ceilings spanning main gallery (z in [-3, 6]) and rear room (z in [-9, -3])
      { id: 'floor_main', shape: 'box', args: [10, 0.2, 16], pos: [0, -0.1, -1.5], castShadow: false, mat: oak },
      { id: 'ceiling', shape: 'box', args: [10, 0.2, 16], pos: [0, 3.7, -1.5], mat: plaster },
      // West solid wall, South wall, North wall
      { id: 'wall_west', shape: 'box', args: [0.3, 3.8, 16], pos: [-5, 1.8, -1.5], mat: plaster },
      { id: 'wall_south', shape: 'box', args: [10, 3.8, 0.3], pos: [0, 1.8, 6.5], mat: plaster },
      { id: 'wall_north', shape: 'box', args: [10, 3.8, 0.3], pos: [0, 1.8, -9.5], mat: plaster },
      // East wall with recessed window opening (z in [-1.5, 2.5], y in [0.9, 3.0])
      { id: 'wall_east_sill', shape: 'box', args: [0.35, 0.9, 16], pos: [5, 0.45, -1.5], mat: plaster },
      { id: 'wall_east_header', shape: 'box', args: [0.35, 0.8, 16], pos: [5, 3.4, -1.5], mat: plaster },
      { id: 'wall_east_north', shape: 'box', args: [0.35, 2.1, 8.0], pos: [5, 1.95, -5.5], mat: plaster },
      { id: 'wall_east_south', shape: 'box', args: [0.35, 2.1, 4.0], pos: [5, 1.95, 4.5], mat: plaster },
      // Partition wall at z=-3 with 1.8m wide central doorway portal
      { id: 'part_left', shape: 'box', args: [4.1, 3.8, 0.3], pos: [-2.95, 1.8, -3], mat: plaster },
      { id: 'part_right', shape: 'box', args: [4.1, 3.8, 0.3], pos: [2.95, 1.8, -3], mat: plaster },
      { id: 'part_lintel', shape: 'box', args: [1.8, 1.2, 0.3], pos: [0, 3.1, -3], mat: plaster },
      // Furniture & sculptural focal table in main room + indoor glass screen
      { id: 'table_top', shape: 'bevelBox', args: [2.4, 0.12, 1.2, 0.02], pos: [0.4, 0.78, 0.6], mat: darkWalnut },
      { id: 'table_base', shape: 'cylinder', args: [0.22, 0.32, 0.72, 24], pos: [0.4, 0.36, 0.6], mat: brass },
      { id: 'vase', shape: 'sphere', args: [0.26, 36, 24], pos: [0.6, 1.1, 0.6], mat: marble },
      { id: 'glass_panel', shape: 'box', args: [0.06, 2.2, 1.8], pos: [-2.0, 1.1, -0.5], castShadow: false, mat: { id: 'indoor_glass', color: [0.94, 0.98, 1.0], roughness: 0.05, metallic: 0.0, glass: true, transmission: 1.0, ior: 1.48, thickness: 0.06 } },
    ];

    // 12 instanced architectural columns (6 per side)
    const columnTransforms = [];
    for (let i = 0; i < 6; i++) {
      const z = 4.2 - i * 2.4;
      columnTransforms.push({ pos: [-3.8, 1.8, z], rot: [0, 0, 0], scale: [1, 1, 1] });
      columnTransforms.push({ pos: [3.8, 1.8, z], rot: [0, 0, 0], scale: [1, 1, 1] });
    }

    // 16 indoor lamps across both rooms (warm recessed ceiling sconces + brass floor lamps)
    const lights = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const x = (c - 1.5) * 2.2;
        const z = 4.2 - r * 3.8;
        const warm = r < 2;
        lights.push({
          type: 'point',
          pos: [x, 3.15, z],
          color: warm ? [1.0, 0.86, 0.68] : [0.80, 0.90, 1.0],
          intensity: warm ? 7.5 : 5.5,
          range: 7.5,
          shadow: r === 1 && c === 2,
        });
      }
    }

    return {
      environment: { preset: 'studio', sunDir: [0.78, 0.56, 0.28], sunIntensity: 4.5, ambientIntensity: 0.18, bg: [0.55, 0.70, 0.90], bloomStrength: 0.10, fogDensity: 0, waterLevel: -10000 },
      lights,
      objects,
      instancedGroups: [
        { id: 'columns', shape: 'cylinder', args: [0.18, 0.20, 3.6, 24], mat: marble, transforms: columnTransforms },
      ],
      giVolumes: [
        { id: 'main_gallery', min: [-4.85, 0, -2.85], max: [4.85, 3.6, 6.35], probeSpacing: 1.5, portals: [{ min: [-0.9, 0, -3.15], max: [0.9, 2.5, -2.85] }] },
        { id: 'rear_room', min: [-4.85, 0, -9.35], max: [4.85, 3.6, -3.15], probeSpacing: 1.5, portals: [{ min: [-0.9, 0, -3.15], max: [0.9, 2.5, -2.85] }] },
      ],
    };
  },
};

const S03 = {
  id: 'S-03',
  name: 'Outdoor Nature',
  style: 'outdoor-nature',
  gateTier: 'core',
  toneMapping: 'agx',
  exposure: 1.0,
  autoExposure: false,
  staticShadows: false,
  resolutions: RESOLUTIONS,
  metrics: ['V1', 'V2', 'V3', 'V5', 'V6'],
  viewpoints: {
    hero: { eye: [0.0, 12.5, 38.0], target: [0.0, 2.2, -4.0], up: [0, 1, 0], fov: 48, near: 0.2, far: 400 },
    shoreline: { eye: [24.0, 4.2, 22.0], target: [0.0, 3.5, 0.0], up: [0, 1, 0], fov: 46, near: 0.2, far: 400 },
    ridge: { eye: [-18.0, 15.0, 16.0], target: [8.0, 1.5, -14.0], up: [0, 1, 0], fov: 50, near: 0.2, far: 400 },
    aerial: { eye: [0.0, 34.0, 46.0], target: [0.0, 0.0, 0.0], up: [0, 1, 0], fov: 52, near: 0.5, far: 500 },
  },
  motionPath: (frame, total = 60) => orbitCamera([0, 12.5, 38], [0, 2.2, -4], 38, 12.5, 48, frame / Math.max(1, total)),
  styleSpec: {
    description: 'Coastal eroded island surrounded by sea-level water with instanced boulders, wind-swaying grass meadow, atmospheric sky, and directional sun CSM.',
    requires: ['terrain', 'ocean', 'instanced_foliage', 'physical_sky', 'sun_csm'],
  },
  buildData() {
    const hf = createOutdoorHeightfield(65, 96);
    const rng = makeRng(30303);
    const rocks = [];
    for (let i = 0; i < 200; i++) {
      const x = rng.range(-36, 36), z = rng.range(-36, 36);
      const y = hf.sampleHeight(x, z);
      if (y < 0.2) continue;
      const s = rng.range(0.55, 1.75);
      rocks.push({ pos: [x, y + s * 0.2, z], rot: [rng.range(-0.3, 0.3), rng.range(0, Math.PI * 2), rng.range(-0.3, 0.3)], scale: [s * 1.15, s * 0.78, s] });
    }
    const grass = [];
    for (let i = 0; i < 2500; i++) {
      const x = rng.range(-34, 34), z = rng.range(-34, 34);
      const y = hf.sampleHeight(x, z);
      if (y < 0.35) continue;
      const s = rng.range(0.7, 1.45);
      grass.push({ pos: [x, y - 0.02, z], rot: [0, rng.range(0, Math.PI * 2), 0], scale: [s, s, s] });
    }
    return {
      environment: { preset: 'coastal', sunDir: [0.62, 0.44, 0.65], sunIntensity: 3.6, ambientIntensity: 0.55, bg: [0.42, 0.62, 0.85], bloomStrength: 0.14, fogDensity: 0.0045, waterLevel: 0.0, cloudCoverage: 0.35 },
      lights: [],
      terrain: hf,
      objects: [
        { id: 'ocean_plane', shape: 'plane', args: [260, 260, 1, 1], pos: [0, 0, 0], castShadow: false, mat: { id: 'ocean', color: [0.06, 0.22, 0.34], roughness: 0.14, metallic: 0.05 } },
      ],
      instancedGroups: [
        { id: 'boulders', shape: 'sphere', args: [0.6, 14, 10], mat: { id: 'basalt', color: [0.34, 0.36, 0.39], roughness: 0.82, metallic: 0.04 }, transforms: rocks },
        { id: 'grass_tufts', shape: 'box', args: [0.08, 0.65, 0.04], mat: { id: 'meadow_grass', color: [0.22, 0.45, 0.14], roughness: 0.68, metallic: 0.0, doubleSided: true }, transforms: grass },
      ],
      giVolumes: [],
    };
  },
};

const S04 = {
  id: 'S-04',
  name: 'Toon / Cel',
  style: 'toon-cel',
  gateTier: 'core',
  toneMapping: 'pbr-neutral',
  exposure: 1.0,
  autoExposure: false,
  staticShadows: true,
  resolutions: RESOLUTIONS,
  metrics: ['V2', 'V3', 'V4', 'V5', 'V6'],
  viewpoints: {
    hero: { eye: [0.0, 2.3, 6.8], target: [0.0, 1.4, 0.0], up: [0, 1, 0], fov: 44, near: 0.1, far: 120 },
    profile: { eye: [5.4, 2.0, 2.2], target: [0.0, 1.5, 0.0], up: [0, 1, 0], fov: 42, near: 0.1, far: 120 },
    low: { eye: [-2.8, 1.0, 5.2], target: [0.0, 1.8, 0.0], up: [0, 1, 0], fov: 46, near: 0.1, far: 120 },
  },
  motionPath: (frame, total = 60) => orbitCamera([0, 2.3, 6.8], [0, 1.4, 0], 6.8, 2.3, 44, frame / Math.max(1, total)),
  // De-biased spec-first artist contract (v4.0 §3.3 V4)
  styleSpec: {
    description: '3-band cel-shaded stylized guardian bust on stepped plaza with cool shadow tint, crisp silhouette outlines, and rim highlight.',
    toonBands: 3,
    bandThresholds: [0.22, 0.62],
    shadowTint: [0.28, 0.34, 0.56],
    outlineWidthPx: 2.0,
    outlineColor: [0.08, 0.09, 0.14],
    rimIntensity: 0.65,
    rimPower: 3.5,
    requires: ['toon_ramp', 'shadow_tint', 'outlines', 'rim_light'],
  },
  buildData() {
    const objects = [
      { id: 'plaza_base', shape: 'cylinder', args: [4.2, 4.5, 0.3, 32], pos: [0, -0.15, 0], castShadow: false, mat: { id: 'plaza', color: [0.82, 0.85, 0.90], roughness: 0.9, metallic: 0.0, toon: true } },
      { id: 'pedestal', shape: 'bevelBox', args: [1.8, 0.5, 1.8, 0.06], pos: [0, 0.25, 0], mat: { id: 'stone_toon', color: [0.42, 0.47, 0.58], roughness: 0.85, metallic: 0.0, toon: true } },
      { id: 'torso', shape: 'cylinder', args: [0.62, 0.78, 1.35, 32], pos: [0, 1.18, 0], mat: { id: 'armor_cobalt', color: [0.16, 0.44, 0.86], roughness: 0.5, metallic: 0.0, toon: true } },
      { id: 'pauldron_l', shape: 'sphere', args: [0.46, 32, 24], pos: [-0.95, 1.65, 0], mat: { id: 'armor_gold', color: [0.95, 0.72, 0.16], roughness: 0.45, metallic: 0.0, toon: true } },
      { id: 'pauldron_r', shape: 'sphere', args: [0.46, 32, 24], pos: [0.95, 1.65, 0], mat: { id: 'armor_gold', color: [0.95, 0.72, 0.16], roughness: 0.45, metallic: 0.0, toon: true } },
      { id: 'head', shape: 'sphere', args: [0.54, 36, 24], pos: [0, 2.38, 0], mat: { id: 'visor_white', color: [0.94, 0.95, 0.98], roughness: 0.4, metallic: 0.0, toon: true } },
      { id: 'halo_ring', shape: 'torus', args: [0.92, 0.09, 48, 20], pos: [0, 2.45, -0.45], rot: [0.2, 0, 0], mat: { id: 'scarf_crimson', color: [0.90, 0.20, 0.24], roughness: 0.5, metallic: 0.0, toon: true } },
      { id: 'prop_pillar', shape: 'box', args: [0.65, 2.4, 0.65], pos: [-2.4, 1.2, -1.2], mat: { id: 'teal_block', color: [0.16, 0.68, 0.62], roughness: 0.7, metallic: 0.0, toon: true } },
    ];
    return {
      environment: { preset: 'studio', sunDir: [0.60, 0.72, 0.35], sunIntensity: 3.2, ambientIntensity: 0.52, bg: [0.76, 0.86, 0.96], bloomStrength: 0.0, fogDensity: 0, waterLevel: -10000 },
      lights: [],
      objects,
      instancedGroups: [],
      giVolumes: [],
    };
  },
};

const S05 = {
  id: 'S-05',
  name: 'Low-Poly Flat-Shaded',
  style: 'low-poly-flat',
  gateTier: 'core',
  toneMapping: 'pbr-neutral',
  exposure: 1.0,
  autoExposure: false,
  staticShadows: true,
  resolutions: RESOLUTIONS,
  metrics: ['V1', 'V2', 'V3', 'V5', 'V6'],
  viewpoints: {
    hero: { eye: [0.0, 5.2, 12.5], target: [0.0, 1.4, 0.0], up: [0, 1, 0], fov: 46, near: 0.1, far: 180 },
    crystals: { eye: [4.2, 2.6, 5.6], target: [0.0, 1.6, 0.0], up: [0, 1, 0], fov: 42, near: 0.1, far: 180 },
    topdown: { eye: [-6.5, 9.5, 7.5], target: [0.0, 0.8, 0.0], up: [0, 1, 0], fov: 48, near: 0.1, far: 180 },
  },
  motionPath: (frame, total = 60) => orbitCamera([0, 5.2, 12.5], [0, 1.4, 0], 12.5, 5.2, 46, frame / Math.max(1, total)),
  styleSpec: {
    description: 'Faceted low-poly crystal diorama using indexed flat shading (zero 3x vertex expansion) paired with smooth ambient occlusion and soft shadows.',
    requires: ['flat_normals', 'indexed_geometry', 'ao', 'shadows'],
  },
  buildData() {
    const rng = makeRng(50505);
    const objects = [
      { id: 'mesa_base', shape: 'cylinder', args: [6.2, 7.0, 0.8, 7], pos: [0, -0.4, 0], castShadow: false, mat: { id: 'slate_flat', color: [0.30, 0.34, 0.42], roughness: 0.86, metallic: 0.0, flatShading: true } },
      { id: 'mesa_step', shape: 'cylinder', args: [3.6, 4.1, 0.6, 6], pos: [0, 0.3, 0], mat: { id: 'sandstone_flat', color: [0.68, 0.60, 0.48], roughness: 0.84, metallic: 0.0, flatShading: true } },
    ];
    // 9 angular crystals
    const crystalColors = [[0.22, 0.78, 0.90], [0.58, 0.32, 0.88], [0.92, 0.46, 0.24]];
    for (let i = 0; i < 9; i++) {
      const ang = (i / 9) * Math.PI * 2;
      const rad = i === 0 ? 0 : 1.4 + (i % 3) * 0.55;
      const h = i === 0 ? 3.4 : rng.range(1.4, 2.7);
      objects.push({
        id: `crystal_${i}`, shape: 'cylinder', args: [0.05, 0.42, h, 5],
        pos: [Math.cos(ang) * rad, 0.6 + h * 0.45, Math.sin(ang) * rad],
        rot: [rng.range(-0.22, 0.22), ang, rng.range(-0.22, 0.22)],
        mat: { id: `cryst_${i % 3}`, color: crystalColors[i % 3], roughness: 0.32, metallic: 0.12, flatShading: true },
      });
    }
    // 24 low-poly pine cones / faceted boulders around rim
    const rimTransforms = [];
    for (let i = 0; i < 24; i++) {
      const ang = (i / 24) * Math.PI * 2 + 0.15;
      const rad = rng.range(4.2, 5.8);
      const s = rng.range(0.55, 1.25);
      rimTransforms.push({ pos: [Math.cos(ang) * rad, s * 0.45, Math.sin(ang) * rad], rot: [0, ang, 0], scale: [s, s * 1.4, s] });
    }
    return {
      environment: { preset: 'studio', sunDir: [0.52, 0.78, 0.34], sunIntensity: 3.4, ambientIntensity: 0.45, bg: [0.72, 0.80, 0.90], bloomStrength: 0.04, fogDensity: 0, waterLevel: -10000 },
      lights: [],
      objects,
      instancedGroups: [
        { id: 'lowpoly_pines', shape: 'cylinder', args: [0.02, 0.55, 1.4, 6], mat: { id: 'pine_flat', color: [0.22, 0.54, 0.34], roughness: 0.82, metallic: 0.0, flatShading: true }, transforms: rimTransforms },
      ],
      giVolumes: [],
    };
  },
};

const S09 = {
  id: 'S-09',
  name: 'Neon / Sci-Fi Emissive',
  style: 'neon-scifi',
  gateTier: 'core',
  toneMapping: 'agx',
  exposure: 1.05,
  autoExposure: false,
  staticShadows: true,
  resolutions: RESOLUTIONS,
  metrics: ['V2', 'V3', 'V5', 'V6'],
  viewpoints: {
    hero: { eye: [0.0, 1.9, 11.5], target: [0.0, 1.8, -12.0], up: [0, 1, 0], fov: 54, near: 0.1, far: 160 },
    reflections: { eye: [2.2, 0.85, 8.5], target: [-0.8, 1.4, -10.0], up: [0, 1, 0], fov: 50, near: 0.1, far: 160 },
    portal: { eye: [0.0, 3.2, 3.5], target: [0.0, 2.2, -14.0], up: [0, 1, 0], fov: 52, near: 0.1, far: 160 },
  },
  motionPath: (frame, total = 60) => {
    const t = frame / Math.max(1, total);
    return { eye: [Math.sin(t * Math.PI) * 1.4, 1.9, 11.5 - t * 6.0], target: [0, 1.8, -12.0], up: [0, 1, 0], fov: 54, near: 0.1, far: 160 };
  },
  styleSpec: {
    description: 'Wet glossy dark sci-fi corridor with 32 local colored lights, HDR emissive neon bars, atmospheric fog, and flicker-free energy-conserving bloom.',
    requires: ['many_local_lights', 'hdr_emissive', 'bloom', 'glossy_reflections', 'fog'],
  },
  buildData() {
    const darkMetal = { id: 'wet_asphalt', color: [0.06, 0.07, 0.09], roughness: 0.14, metallic: 0.35 };
    const hull = { id: 'corridor_hull', color: [0.10, 0.11, 0.15], roughness: 0.38, metallic: 0.75 };
    const cyanNeon = { id: 'neon_cyan', color: [0.05, 0.1, 0.12], emissive: [0.12, 0.95, 1.0], emissiveIntensity: 6.0, roughness: 0.2, metallic: 0.0 };
    const magNeon = { id: 'neon_magenta', color: [0.12, 0.04, 0.10], emissive: [1.0, 0.14, 0.72], emissiveIntensity: 6.0, roughness: 0.2, metallic: 0.0 };
    const amberNeon = { id: 'neon_amber', color: [0.12, 0.08, 0.02], emissive: [1.0, 0.62, 0.10], emissiveIntensity: 5.0, roughness: 0.2, metallic: 0.0 };

    const objects = [
      { id: 'wet_floor', shape: 'box', args: [12, 0.2, 34], pos: [0, -0.1, -2], castShadow: false, mat: darkMetal },
      { id: 'wall_left', shape: 'box', args: [0.4, 5.5, 34], pos: [-4.6, 2.75, -2], mat: hull },
      { id: 'wall_right', shape: 'box', args: [0.4, 5.5, 34], pos: [4.6, 2.75, -2], mat: hull },
      { id: 'portal_ring', shape: 'torus', args: [2.3, 0.16, 48, 20], pos: [0, 2.5, -14], mat: amberNeon },
      { id: 'center_monolith', shape: 'bevelBox', args: [1.1, 2.8, 1.1, 0.05], pos: [0, 1.4, -5], mat: { id: 'chrome_pillar', color: [0.75, 0.78, 0.85], roughness: 0.12, metallic: 0.95 } },
    ];

    const cyanBars = [], magBars = [], lights = [];
    for (let i = 0; i < 12; i++) {
      const z = 9.0 - i * 2.1;
      cyanBars.push({ pos: [-4.25, 2.2, z], rot: [0, 0, 0], scale: [1, 1, 1] });
      magBars.push({ pos: [4.25, 2.2, z], rot: [0, 0, 0], scale: [1, 1, 1] });
      lights.push({ type: 'point', pos: [-3.7, 2.2, z], color: [0.15, 0.92, 1.0], intensity: 9.0, range: 8.5, shadow: false });
      lights.push({ type: 'point', pos: [3.7, 2.2, z], color: [1.0, 0.18, 0.72], intensity: 9.0, range: 8.5, shadow: false });
    }
    // 8 overhead warm-amber pulse lights along centerline (total 32 local lights)
    for (let i = 0; i < 8; i++) {
      lights.push({ type: 'point', pos: [0, 4.4, 8.0 - i * 3.0], color: [1.0, 0.65, 0.2], intensity: 7.0, range: 9.0, shadow: false });
    }

    return {
      environment: { preset: 'studio', sunDir: [0, 1, 0], sunIntensity: 0.05, ambientIntensity: 0.06, bg: [0.02, 0.025, 0.045], bloomStrength: 0.42, fogDensity: 0.018, waterLevel: -10000 },
      lights,
      objects,
      instancedGroups: [
        { id: 'cyan_neon_bars', shape: 'box', args: [0.12, 3.2, 0.12], mat: cyanNeon, transforms: cyanBars },
        { id: 'magenta_neon_bars', shape: 'box', args: [0.12, 3.2, 0.12], mat: magNeon, transforms: magBars },
      ],
      giVolumes: [],
    };
  },
};

const S10 = {
  id: 'S-10',
  name: 'Clay / Studio Matte',
  style: 'clay-matte',
  gateTier: 'core',
  toneMapping: 'agx',
  exposure: 1.0,
  autoExposure: false,
  staticShadows: true,
  resolutions: RESOLUTIONS,
  metrics: ['V1', 'V2', 'V3', 'V5', 'V6'],
  viewpoints: {
    hero: { eye: [5.5, 4.2, 7.6], target: [0.0, 1.5, 0.0], up: [0, 1, 0], fov: 42, near: 0.1, far: 140 },
    crevice: { eye: [-3.2, 2.2, 4.8], target: [0.0, 1.1, 0.0], up: [0, 1, 0], fov: 38, near: 0.1, far: 140 },
    overhead: { eye: [0.0, 8.8, 6.2], target: [0.0, 0.8, 0.0], up: [0, 1, 0], fov: 46, near: 0.1, far: 140 },
  },
  motionPath: (frame, total = 60) => orbitCamera([5.5, 4.2, 7.6], [0, 1.5, 0], 9.4, 4.2, 42, frame / Math.max(1, total)),
  styleSpec: {
    description: 'Uniform matte warm clay architectural massing isolating multi-scatter diffuse energy, soft directional shadows, and contact ambient occlusion.',
    requires: ['multi_scatter_diffuse', 'soft_shadows', 'contact_ao', 'ao_indirect_only'],
  },
  buildData() {
    const clay = { id: 'warm_clay', color: [0.76, 0.72, 0.67], roughness: 0.94, metallic: 0.0 };
    const objects = [
      { id: 'clay_ground', shape: 'box', args: [24, 0.2, 24], pos: [0, -0.1, 0], castShadow: false, mat: clay },
      // Stepped architectural courtyard + nested contact-AO alcoves
      { id: 'step_1', shape: 'bevelBox', args: [6.4, 0.4, 6.4, 0.03], pos: [0, 0.2, 0], mat: clay },
      { id: 'step_2', shape: 'bevelBox', args: [4.6, 0.4, 4.6, 0.03], pos: [0, 0.6, 0], mat: clay },
      { id: 'back_wall', shape: 'bevelBox', args: [5.2, 3.6, 0.5, 0.04], pos: [0, 2.2, -2.2], mat: clay },
      { id: 'side_wall_l', shape: 'bevelBox', args: [0.5, 2.8, 4.2, 0.04], pos: [-2.35, 1.8, -0.2], mat: clay },
      { id: 'arch_lintel', shape: 'bevelBox', args: [4.8, 0.45, 0.7, 0.04], pos: [0, 3.3, 0.6], mat: clay },
      { id: 'col_l', shape: 'cylinder', args: [0.28, 0.30, 2.5, 32], pos: [-1.7, 2.05, 0.6], mat: clay },
      { id: 'col_r', shape: 'cylinder', args: [0.28, 0.30, 2.5, 32], pos: [1.7, 2.05, 0.6], mat: clay },
      { id: 'clay_sphere', shape: 'sphere', args: [0.78, 48, 32], pos: [0.0, 1.58, -0.5], mat: clay },
      { id: 'clay_torus', shape: 'torus', args: [0.62, 0.20, 48, 24], pos: [1.3, 1.0, 1.6], rot: [Math.PI / 2, 0, 0], mat: clay },
      { id: 'clay_cube', shape: 'bevelBox', args: [0.9, 0.9, 0.9, 0.04], pos: [-1.25, 1.25, 1.35], rot: [0, 0.45, 0], mat: clay },
    ];
    return {
      environment: { preset: 'studio', sunDir: [0.58, 0.74, 0.34], sunIntensity: 3.4, ambientIntensity: 0.48, bg: [0.84, 0.82, 0.80], bloomStrength: 0.0, fogDensity: 0, waterLevel: -10000 },
      lights: [
        { type: 'point', pos: [-4.5, 4.0, 3.5], color: [0.92, 0.95, 1.0], intensity: 14, range: 18, shadow: false },
      ],
      objects,
      instancedGroups: [],
      giVolumes: [
        { id: 'courtyard', min: [-4.0, 0, -3.5], max: [4.0, 4.5, 4.0], probeSpacing: 1.0, portals: [] },
      ],
    };
  },
};

export const STYLE_SCENES = Object.freeze({
  'S-01': S01,
  'S-02': S02,
  'S-03': S03,
  'S-04': S04,
  'S-05': S05,
  'S-09': S09,
  'S-10': S10,
});

export function getStyleScene(id) {
  const s = STYLE_SCENES[id];
  if (!s) throw new Error(`Unknown core style scene "${id}". Available: ${CORE_STYLE_IDS.join(', ')}`);
  return s;
}

/** Out-of-git content-addressed Cycles reference manifest helper (v4.0 §3.3). */
export function createReferenceManifest({ baseUrl = '', entries = {} } = {}) {
  const manifest = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    baseUrl,
    scenes: {},
  };
  for (const id of CORE_STYLE_IDS) {
    const spec = STYLE_SCENES[id];
    manifest.scenes[id] = {
      toneMapping: spec.toneMapping,
      exposure: spec.exposure,
      viewpoints: Object.keys(spec.viewpoints),
      references: entries[id] ?? {},
    };
  }
  return manifest;
}
