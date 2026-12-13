// Showcase 3: "100,000-Particle GPU Curl-Field Nebula"
// Proves Gelatin 4's arbitrary author WGSL compute + custom HDR render pass escape hatch:
// - 100,000 GPU-resident particles (32 B/particle = 3.2 MB storage buffer, ZERO CPU per-frame loop!)
// - Divergence-free 3D curl-noise + Lorenz-torus vortex attractor WGSL compute shader (@workgroup_size(64))
// - Custom additive HDR velocity-colored billboard quad pass into Gelatin's rgba16float HDR target
//   -> automatically inherits Gelatin's Reversed-Z depth occlusion, Half-Res Karis Bloom & AgX Tone Mapping!
// - Sculpted dark-obsidian SDF attractor core (`sdfMesh`) + glowing orbital rings
// - Clean 5,000-instance fallback scatter when viewed on WebGL 2 / Software backends.

import {
  createScene,
  geom,
  packCompactScatter,
  ENVIRONMENT_PRESETS,
  createPRNG,
  eulerToQuat,
} from '../src/index.mjs';
import { COMMON_WGSL } from '../src/gpu/index.mjs';

export const PARTICLE_COUNT = 100_000;
export const PARTICLE_STRIDE_FLOATS = 8; // pos.xyz + life (16 B), vel.xyz + temp (16 B) = 32 B/particle
export const PARTICLE_BYTES = PARTICLE_COUNT * PARTICLE_STRIDE_FLOATS * 4;

export const VORTEX_MODES = [
  { id: 0, name: 'Lorenz Torus Vortex' },
  { id: 1, name: 'Supernova Spiral Jets' },
  { id: 2, name: 'Quantum Curl Filaments' },
];

// ============================================================================
// 1. Author WGSL Compute Shader — 100,000-Particle 3D Divergence-Free Curl Field
// ============================================================================
export const NEBULA_COMPUTE_WGSL = /* wgsl */ `
struct Particle {
  posLife : vec4f, // xyz = world pos, w = remaining life [0..1]
  velTemp : vec4f, // xyz = velocity,  w = thermal/color index [0..1]
};

struct NebulaParams {
  timeDtModeBurst : vec4f, // x = timeSec, y = dt, z = vortexMode(0/1/2), w = burstPulse(0..1)
  attractorA      : vec4f, // xyz = primary center, w = gravity strength
  attractorB      : vec4f, // xyz = harmonic offset, w = swirl strength
  limits          : vec4f, // x = maxRadius, y = particleCount, z = damping, w = resetFlag
};

@group(0) @binding(0) var<uniform> u_sim : NebulaParams;
@group(0) @binding(1) var<storage, read_write> particles : array<Particle>;

fn pcg(v : u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn rand01(seed : u32) -> f32 {
  return f32(pcg(seed) & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Smooth analytic 3D vector potential Psi(p, t) for exact divergence-free curl (nabla x Psi)!
fn potentialPsi(p : vec3f, t : f32) -> vec3f {
  let q1 = p * 0.44 + vec3f(t * 0.22, -t * 0.16, t * 0.19);
  let q2 = p * 0.92 + vec3f(-t * 0.29, t * 0.25, -t * 0.21);
  let psi1 = vec3f(
    sin(q1.y * 1.3 + cos(q1.z * 1.1)),
    sin(q1.z * 1.2 + cos(q1.x * 1.4)),
    sin(q1.x * 1.4 + cos(q1.y * 1.2))
  );
  let psi2 = vec3f(
    cos(q2.z * 1.5 - sin(q2.y * 1.2)),
    cos(q2.x * 1.3 - sin(q2.z * 1.5)),
    cos(q2.y * 1.4 - sin(q2.x * 1.3))
  );
  return psi1 * 0.72 + psi2 * 0.34;
}

fn evalCurlNoise(p : vec3f, t : f32) -> vec3f {
  let e = 0.045;
  let inv2e = 1.0 / (2.0 * e);
  let dx = (potentialPsi(p + vec3f(e, 0.0, 0.0), t) - potentialPsi(p - vec3f(e, 0.0, 0.0), t)) * inv2e;
  let dy = (potentialPsi(p + vec3f(0.0, e, 0.0), t) - potentialPsi(p - vec3f(0.0, e, 0.0), t)) * inv2e;
  let dz = (potentialPsi(p + vec3f(0.0, 0.0, e), t) - potentialPsi(p - vec3f(0.0, 0.0, e), t)) * inv2e;
  return vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
}

fn spawnParticle(idx : u32, timeSec : f32) -> Particle {
  let s0 = idx * 3u + u32(timeSec * 120.0) * 1973u + 17u;
  let u1 = rand01(s0);
  let u2 = rand01(s0 + 1u);
  let u3 = rand01(s0 + 2u);
  let u4 = rand01(s0 + 7919u);

  // Spawn on a glowing swirling torus belt around the obsidian SDF core (r = 2.6..5.4)
  let arm = f32(idx % 3u) * 2.0943951;
  let theta = u1 * 6.2831853 + arm;
  let phi = u2 * 6.2831853;
  let majorR = 3.15 + u3 * 2.15;
  let minorR = 0.35 + u4 * 1.15;

  let ringR = majorR + minorR * cos(phi);
  let pos = vec3f(
    ringR * cos(theta),
    minorR * sin(phi) * 0.68,
    ringR * sin(theta)
  );
  // Tangential orbital initial velocity
  let tangent = vec3f(-sin(theta), 0.16 * cos(theta * 2.0), cos(theta));
  let vel = tangent * (1.85 + u3 * 1.45);

  var out : Particle;
  out.posLife = vec4f(pos, 0.45 + 0.55 * u4);
  out.velTemp = vec4f(vel, u3);
  return out;
}

@compute @workgroup_size(64, 1, 1)
fn cs_nebula(@builtin(global_invocation_id) gid : vec3u) {
  let idx = gid.x;
  let count = u32(u_sim.limits.y);
  if (idx >= count) { return; }

  let timeSec = u_sim.timeDtModeBurst.x;
  let dt = clamp(u_sim.timeDtModeBurst.y, 0.001, 0.033);
  let mode = u32(round(u_sim.timeDtModeBurst.z));
  let burst = u_sim.timeDtModeBurst.w;
  let maxR = u_sim.limits.x;

  var p = particles[idx];

  if (u_sim.limits.w > 0.5) {
    p = spawnParticle(idx, timeSec);
    if (burst > 0.1) {
      let dir = normalize(p.posLife.xyz + vec3f(1e-4));
      p.velTemp = vec4f(p.velTemp.xyz + dir * (5.5 * burst), 0.95);
    }
    particles[idx] = p;
    return;
  }

  var pos = p.posLife.xyz;
  var life = p.posLife.w;
  var vel = p.velTemp.xyz;

  let r2 = dot(pos, pos);
  let r = sqrt(max(r2, 1e-4));
  let invR = 1.0 / r;
  let radDir = pos * invR;

  // 1. 3D Divergence-Free Curl Noise Turbulence
  let curl = evalCurlNoise(pos * 0.46, timeSec);

  // 2. Mode-Specific Cosmic Attractor Force
  var force = vec3f(0.0);
  if (mode == 0u) {
    // Lorenz-Torus Orbital Vortex wrapping tightly around the obsidian core
    let xzR = max(length(pos.xz), 0.001);
    let torusTarget = vec3f(pos.x / xzR * 3.85, sin(atan2(pos.z, pos.x) * 3.0 + timeSec * 0.9) * 0.85, pos.z / xzR * 3.85);
    let toRing = torusTarget - pos;
    let swirlDir = normalize(vec3f(-pos.z, 0.0, pos.x) + vec3f(1e-4));
    // Soft Lorenz butterfly cross-coupling
    let lorenz = vec3f(1.35 * (pos.y - pos.x * 0.18), pos.x * (1.8 - pos.z * 0.25) - pos.y * 0.55, pos.x * pos.y * 0.16 - pos.z * 0.24) * 0.28;
    force = toRing * 1.45 + swirlDir * u_sim.attractorB.w + curl * 2.25 + lorenz;
  } else if (mode == 1u) {
    // Supernova Spiral Jets (equatorial accretion disk + polar relativistic jets!)
    let xzR = max(length(pos.xz), 0.001);
    let swirl = vec3f(-pos.z / xzR, 0.0, pos.x / xzR);
    let diskPull = vec3f(-pos.x, -pos.y * 2.4, -pos.z) * (0.45 / (0.6 + r * 0.25));
    let jetMask = smoothstep(2.1, 0.5, xzR);
    let jetDir = select(-1.0, 1.0, pos.y >= 0.0);
    let jetPush = vec3f(0.0, jetDir * 6.5 * jetMask, 0.0);
    force = diskPull + swirl * (3.2 / (0.7 + xzR * 0.22)) + jetPush + curl * 2.6;
  } else {
    // Quantum Curl Filaments (harmonic spherical shell interference!)
    let shellTarget = radDir * (4.1 + 1.2 * sin(r * 1.4 - timeSec * 1.6));
    let tang = normalize(cross(vec3f(0.2, 1.0, 0.15), radDir) + vec3f(1e-4));
    force = (shellTarget - pos) * 1.35 + tang * 2.3 + curl * 3.4;
  }

  // Central Obsidian Core Repulsion Barrier so particles gracefully skim & orbit around the SDF core (r ~ 1.45)
  if (r < 1.85) {
    let repel = (1.85 - r) * 9.5;
    force += radDir * repel;
  }

  // Interactive Burst Shockwave Impulse
  if (burst > 0.01) {
    force += radDir * (burst * 24.0 / (0.4 + r * 0.22));
  }

  // Semi-implicit Euler integration with smooth drag
  vel = (vel + force * dt) * exp(-u_sim.limits.z * dt);
  let speed = length(vel);
  if (speed > 11.5) {
    vel *= (11.5 / speed);
  }
  pos += vel * dt;

  // Life decay & graceful toroidal respawn
  life -= dt * (0.042 + 0.025 * rand01(idx * 13u + 5u));
  if (life <= 0.0 || r > maxR || r < 0.35) {
    p = spawnParticle(idx, timeSec);
  } else {
    // Smooth thermal energy metric (0 = cool cobalt outer halo, 1 = blazing gold/magenta fast vortex core!)
    let speedNorm = clamp(speed * 0.19, 0.0, 1.0);
    let coreProx = clamp(1.0 - (r - 1.6) * 0.14, 0.0, 1.0);
    let temp = clamp(mix(p.velTemp.w, speedNorm * 0.65 + coreProx * 0.45 + burst * 0.35, dt * 4.5), 0.0, 1.0);
    p.posLife = vec4f(pos, life);
    p.velTemp = vec4f(vel, temp);
  }

  particles[idx] = p;
}
`;

// ============================================================================
// 2. Author WGSL Custom Additive HDR Particle Render Pass
//    Shares Gelatin's Group 0 `FrameUniforms` (`includeFrameBindGroup: true`)!
// ============================================================================
export const NEBULA_RENDER_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct Particle {
  posLife : vec4f,
  velTemp : vec4f,
};

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;

@group(1) @binding(0) var<storage, read> particles : array<Particle>;
@group(1) @binding(1) var<uniform> u_nebula : vec4f; // x = baseSize, y = hdrGain, z = mode, w = time

struct VsOut {
  @builtin(position) clip : vec4f,
  @location(0) quadUv     : vec2f,
  @location(1) colorHdr   : vec3f,
  @location(2) alpha      : f32,
};

var<private> QUAD_OFFSETS : array<vec2f, 6> = array<vec2f, 6>(
  vec2f(-1.0, -1.0),
  vec2f( 1.0, -1.0),
  vec2f( 1.0,  1.0),
  vec2f(-1.0, -1.0),
  vec2f( 1.0,  1.0),
  vec2f(-1.0,  1.0)
);

fn cosmicPalette(temp : f32, speedNorm : f32, mode : f32) -> vec3f {
  // Deep Cobalt -> Electric Cyan -> Radiant Solar Gold -> Blazing Magenta-White Core!
  let cCobalt  = vec3f(0.08, 0.24, 1.25);
  let cCyan    = vec3f(0.10, 0.92, 1.38);
  let cGold    = vec3f(1.85, 1.08, 0.24);
  let cMagenta = vec3f(2.25, 0.42, 1.65);

  var col = mix(cCobalt, cCyan, smoothstep(0.05, 0.42, temp));
  col = mix(col, cGold, smoothstep(0.38, 0.74, temp));
  col = mix(col, cMagenta, smoothstep(0.72, 0.98, temp) * (0.65 + 0.35 * speedNorm));

  // Subtle chromatic shift per vortex mode
  if (mode > 1.5) {
    col = mix(col, col.bgr * vec3f(0.9, 1.15, 1.25), 0.25);
  }
  return col;
}

@vertex
fn vs_main(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VsOut {
  let p = particles[ii];
  let worldPos = p.posLife.xyz;
  let life = clamp(p.posLife.w, 0.0, 1.0);
  let vel = p.velTemp.xyz;
  let temp = clamp(p.velTemp.w, 0.0, 1.0);

  // Fade in & fade out gracefully at birth/death
  let lifeFade = smoothstep(0.0, 0.14, life) * smoothstep(1.0, 0.86, life);

  // Orthonormal camera screen basis from Gelatin's FrameUniforms
  let camR = safeNormalize(u_frame.camRightNear.xyz, vec3f(1.0, 0.0, 0.0));
  let camU = safeNormalize(u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));

  let speed = length(vel);
  let speedNorm = clamp(speed * 0.18, 0.0, 1.0);
  let size = u_nebula.x * (0.62 + 0.75 * temp) * (0.55 + 0.45 * lifeFade);

  // Subtle velocity-aligned motion streak in camera plane for silky fluid ribbons!
  let vR = dot(vel, camR);
  let vU = dot(vel, camU);
  let v2Len = max(length(vec2f(vR, vU)), 1e-4);
  let streakAxis = select(camR, safeNormalize(camR * vR + camU * vU, camR), v2Len > 0.15);
  let camFwd = safeNormalize(u_frame.camFwdFov.xyz, vec3f(0.0, 0.0, -1.0));
  let perpAxis = safeNormalize(cross(camFwd, streakAxis), camU);

  let q = QUAD_OFFSETS[vi];
  let stretch = 1.0 + speedNorm * 2.6;
  let offsetWorld = streakAxis * (q.x * size * stretch) + perpAxis * (q.y * size);
  let vertPos = worldPos + offsetWorld;

  var o : VsOut;
  o.clip = u_frame.viewProj * vec4f(vertPos, 1.0);
  o.quadUv = q;
  o.colorHdr = cosmicPalette(temp, speedNorm, u_nebula.z) * (u_nebula.y * 0.48);
  o.alpha = lifeFade * (0.10 + 0.18 * temp);
  return o;
}

@fragment
fn fs_main(i : VsOut) -> @location(0) vec4f {
  // Keep PickID AOV completely clean for picking the central obsidian SDF attractor
  if (u_frame.modeParams.y == 7u) {
    discard;
  }
  let r2 = dot(i.quadUv, i.quadUv);
  if (r2 >= 1.0) {
    discard;
  }
  // Smooth Gaussian halo + pinpoint hot plasma core
  let glow = exp(-r2 * 5.2);
  let core = exp(-r2 * 22.0);
  let col = i.colorHdr * (glow * 0.48 + core * 0.95);
  let a = clamp((glow * 0.65 + core * 0.55) * i.alpha, 0.0, 1.0);
  return vec4f(col, a);
}
`;

// ============================================================================
// 3. Initial Particle Seeding + Sculpted Obsidian SDF Attractor Core
// ============================================================================
function createInitialParticleData(count = PARTICLE_COUNT, seed = 4201) {
  const rng = createPRNG(seed);
  const data = new Float32Array(count * PARTICLE_STRIDE_FLOATS);
  for (let i = 0; i < count; i++) {
    const arm = (i % 3) * ((Math.PI * 2) / 3);
    const theta = rng.next() * Math.PI * 2 + arm;
    const phi = rng.next() * Math.PI * 2;
    const majorR = 2.6 + rng.next() * 3.4;
    const minorR = 0.25 + rng.next() * 1.45;
    const ringR = majorR + minorR * Math.cos(phi);
    const x = ringR * Math.cos(theta);
    const y = minorR * Math.sin(phi) * 0.72 + Math.sin(theta * 3) * 0.45;
    const z = ringR * Math.sin(theta);

    const speed = 1.6 + rng.next() * 2.1;
    const vx = -Math.sin(theta) * speed;
    const vy = Math.cos(theta * 2) * 0.35;
    const vz = Math.cos(theta) * speed;

    const o = i * PARTICLE_STRIDE_FLOATS;
    data[o + 0] = x;
    data[o + 1] = y;
    data[o + 2] = z;
    data[o + 3] = 0.15 + rng.next() * 0.85; // staggered initial lifetimes
    data[o + 4] = vx;
    data[o + 5] = vy;
    data[o + 6] = vz;
    data[o + 7] = Math.max(0, Math.min(1, 1.0 - (majorR - 2.6) / 3.8));
  }
  return data;
}

/**
 * Sculpted dark-obsidian SDF Attractor Core using Gelatin 4's Surface Nets (`sdfMesh`):
 * Smooth-union twisted orbital torus-knot core + recessed crystalline octahedral ribs!
 */
function buildObsidianCoreMesh() {
  const smin = (a, b, k) => {
    const h = Math.max(k - Math.abs(a - b), 0.0) / k;
    return Math.min(a, b) - h * h * k * 0.25;
  };
  const sdf = (x, y, z) => {
    // Central slightly oblate core
    const core = Math.hypot(x, y * 1.12, z) - 0.88;
    // Two orthogonal intersecting smooth-unioned torii
    const q1 = Math.hypot(Math.hypot(x, z) - 0.96, y) - 0.26;
    const q2 = Math.hypot(Math.hypot(x, y) - 0.92, z) - 0.22;
    let d = smin(core, q1, 0.28);
    d = smin(d, q2, 0.26);
    // Crisp sculpted fluting grooves along diagonals
    const flute = Math.sin(x * 5.2) * Math.sin(y * 5.2) * Math.sin(z * 5.2) * 0.065;
    // Carve an inner hollow glowing aperture along Z axis
    const bore = -(Math.hypot(x, y) - 0.42);
    return Math.max(d + flute, bore * 0.65);
  };

  return geom.sdfMesh(sdf, {
    bounds: [-1.55, -1.55, -1.55, 1.55, 1.55, 1.55],
    resolution: 28,
    aoSteps: 3,
    projectToSurface: true,
  });
}

// ============================================================================
// 4. Main Exported Showcase Factory (`createComputeNebulaShowcase`)
// ============================================================================
export async function createComputeNebulaShowcase(opts = {}) {
  const coreGeo = buildObsidianCoreMesh();
  const innerBeaconGeo = geom.sphere(0.38, 24, 16);
  const outerRingGeo = geom.torus(1.95, 0.032, 64, 14);
  const innerRingGeo = geom.torus(1.52, 0.026, 56, 12);

  // Dark cinema studio-void backdrop tuned so 100K HDR additive particles & Bloom POP dramatically!
  const env = {
    ...ENVIRONMENT_PRESETS.studio,
    preset: 'studio',
    sunElevation: 42,
    sunAzimuth: 220,
    sunColor: [0.68, 0.86, 1.0],
    sunIntensity: 1.15,
    ambientIntensity: 0.52,
    skyZenith: [0.001, 0.002, 0.006],
    skyHorizon: [0.004, 0.007, 0.016],
    groundColor: [0.001, 0.002, 0.005],
    exposure: 1.05,
    bloomStrength: 0.26,
    bloomThreshold: 1.05,
    vignette: 0.25,
    softboxes: [
      { dir: [0.35, 0.85, 0.35],   color: [0.55, 0.85, 1.00], intensity: 2.6, width: 0.24 },
      { dir: [-0.82, 0.45, 0.35],  color: [1.00, 0.64, 0.28], intensity: 2.2, width: 0.22 },
      { dir: [0.78, 0.50, 0.36],   color: [0.85, 0.32, 1.00], intensity: 1.9, width: 0.24 },
    ],
  };

  function buildBaseScene(includeFallbackSprites = false) {
    const scene = createScene(env);
    scene.addLight({
      type: 'point',
      pos: [0, 0, 0],
      color: [0.28, 0.85, 1.0],
      intensity: 14.0,
      range: 14.0,
      radius: 0.4,
    });
    scene.addLight({
      type: 'point',
      pos: [3.2, 2.2, 2.8],
      color: [1.0, 0.65, 0.22],
      intensity: 9.0,
      range: 18.0,
      radius: 0.5,
    });

    const matObsidian = scene.addMaterial({
      id: 'obsidian_attractor',
      texture: 'slate',
      albedo: [0.14, 0.17, 0.24],
      roughness: 0.14,
      metallic: 0.94,
      clearcoat: 1.0,
      clearcoatRoughness: 0.04,
      edgeWear: 0.58,
      edgeWearColor: [0.34, 0.82, 1.0],
      cavityDarken: 0.72,
      uvScale: 1.4,
      triplanar: true,
    });
    const matPlasmaCore = scene.addMaterial({
      id: 'singularity_core',
      albedo: [0.55, 0.95, 1.0],
      roughness: 0.08,
      metallic: 0.0,
      emissive: [0.32, 0.88, 1.0],
      emissiveIntensity: 8.5,
    });
    const matCyanRing = scene.addMaterial({
      id: 'containment_ring_cyan',
      texture: 'titanium',
      albedo: [0.45, 0.88, 1.0],
      roughness: 0.18,
      metallic: 0.96,
      emissive: [0.14, 0.72, 1.0],
      emissiveIntensity: 2.6,
    });
    const matGoldRing = scene.addMaterial({
      id: 'containment_ring_gold',
      texture: 'brass',
      albedo: [1.0, 0.78, 0.35],
      roughness: 0.20,
      metallic: 0.96,
      emissive: [1.0, 0.58, 0.14],
      emissiveIntensity: 2.2,
    });

    const coreEntry = scene.add('nebula/obsidian_core', coreGeo, matObsidian, { pos: [0, 0, 0] });
    scene.add('nebula/plasma_heart', innerBeaconGeo, matPlasmaCore, { pos: [0, 0, 0], castShadow: false });
    const ringAEntry = scene.add('nebula/gyro_ring_outer', outerRingGeo, matCyanRing, { pos: [0, 0, 0], rot: [0.42, 0, 0.28] });
    const ringBEntry = scene.add('nebula/gyro_ring_inner', innerRingGeo, matGoldRing, { pos: [0, 0, 0], rot: [-0.55, 0.4, -0.35] });

    const indices = {
      coreIdx: scene.objects.indexOf(coreEntry),
      ringAIdx: scene.objects.indexOf(ringAEntry),
      ringBIdx: scene.objects.indexOf(ringBEntry),
    };

    // Graceful WebGL 2 / Software fallback: 5,000 instanced glowing nebula sparks!
    if (includeFallbackSprites) {
      const fallbackCount = opts.fallbackCount ?? 5000;
      const sparkGeo = geom.sphere(0.048, 6, 4);
      const matSpark = scene.addMaterial({
        id: 'nebula_fallback_spark',
        albedo: [0.25, 0.85, 1.0],
        roughness: 0.2,
        emissive: [0.35, 0.82, 1.0],
        emissiveIntensity: 2.8,
      });
      const initData = createInitialParticleData(fallbackCount, 777);
      const recs = new Array(fallbackCount);
      for (let i = 0; i < fallbackCount; i++) {
        const o = i * PARTICLE_STRIDE_FLOATS;
        recs[i] = {
          pos: [initData[o], initData[o + 1], initData[o + 2]],
          scale: 0.65 + initData[o + 7] * 1.15,
          quat: eulerToQuat(0, 0, 0),
          archetypeId: 0,
          materialId: matSpark,
          bend: 0.0,
          seed: i & 0xffff,
        };
      }
      const compactBuf = packCompactScatter(recs);
      const layer = scene.addScatter('nebula/fallback_5k_sparks', sparkGeo, matSpark, compactBuf, fallbackCount, {
        boundsRadius: 0.1,
        maxDistance: 120,
        castShadow: false,
      });
      layer.records = compactBuf;
      layer.buffer = compactBuf;
      layer.maxDrawDist = 120;
      scene.scatters = scene.scatterLayers;
    }

    return { scene, indices };
  }

  let { scene, indices } = buildBaseScene(false);
  let vortexMode = 0;
  let burstPulse = 0;
  let pendingReset = false;
  let attachedGpuPasses = false;

  const simUniformStage = new Float32Array(16); // 64 bytes
  const renderUniformStage = new Float32Array(4); // 16 bytes

  /**
   * Attach Gelatin 4 WebGPU custom compute + additive HDR render passes onto `viewer`
   * (or automatically switch to the 5,000-instance fallback if `viewer.backend !== 'webgpu'`).
   */
  async function attachToViewer(viewer) {
    if (!viewer) return { mode: 'none' };
    viewer.clearCustomPasses?.();
    attachedGpuPasses = false;

    if (viewer.backend !== 'webgpu') {
      const fb = buildBaseScene(true);
      scene = fb.scene;
      indices = fb.indices;
      await viewer.setScene(scene, { autoFrame: false });
      return { mode: 'fallback-5k', particles: opts.fallbackCount ?? 5000 };
    }

    // Ensure clean WebGPU scene without fallback sprites
    const main = buildBaseScene(false);
    scene = main.scene;
    indices = main.indices;
    await viewer.setScene(scene, { autoFrame: false });

    let sharedParticleBuffer = null;

    // 1. Author WGSL Compute Pass: 100,000 GPU-resident curl-field particles!
    viewer.addComputePass({
      id: 'nebula_100k_sim',
      wgsl: NEBULA_COMPUTE_WGSL,
      entryPoint: 'cs_nebula',
      bindGroupLayoutEntries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
      workgroups: [Math.ceil(PARTICLE_COUNT / 64), 1, 1],
      createResources({ device, queue, bindGroupLayout }) {
        const initData = createInitialParticleData(PARTICLE_COUNT, 4201);
        const particleBuf = device.createBuffer({
          label: 'nebula.storage.particles100k',
          size: initData.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        queue.writeBuffer(particleBuf, 0, initData);
        sharedParticleBuffer = particleBuf;

        const simUniformBuf = device.createBuffer({
          label: 'nebula.uniform.sim',
          size: simUniformStage.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const bindGroup = device.createBindGroup({
          label: 'nebula.bg.compute',
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: simUniformBuf } },
            { binding: 1, resource: { buffer: particleBuf } },
          ],
        });

        return {
          particleBuf,
          simUniformBuf,
          bindGroup,
          buffers: [particleBuf, simUniformBuf],
        };
      },
      updateUniforms({ queue, time, dt, resources }) {
        const doReset = pendingReset ? 1.0 : 0.0;
        pendingReset = false;

        // Smooth decay of interactive shockwave burst pulse
        const activeBurst = burstPulse;
        burstPulse = Math.max(0, burstPulse - dt * 2.2);

        simUniformStage[0] = time;
        simUniformStage[1] = dt;
        simUniformStage[2] = vortexMode;
        simUniformStage[3] = activeBurst;
        simUniformStage[4] = 0; simUniformStage[5] = 0; simUniformStage[6] = 0; simUniformStage[7] = 1.65;
        simUniformStage[8] = 0; simUniformStage[9] = 0; simUniformStage[10] = 0; simUniformStage[11] = 2.65;
        simUniformStage[12] = 15.5;
        simUniformStage[13] = PARTICLE_COUNT;
        simUniformStage[14] = 0.62;
        simUniformStage[15] = doReset;

        queue.writeBuffer(resources.simUniformBuf, 0, simUniformStage);
      },
    });

    // 2. Author WGSL Custom Additive HDR Render Pass (runs inside Gelatin's rgba16float HDR + Reversed-Z target!)
    viewer.addRenderPass({
      id: 'nebula_100k_render',
      stage: 'transparent',
      includeFrameBindGroup: true,
      blend: 'additive',
      depthWrite: false,
      depthCompare: 'greater-equal',
      cullMode: 'none',
      wgsl: NEBULA_RENDER_WGSL,
      vertexEntry: 'vs_main',
      fragmentEntry: 'fs_main',
      bindGroupLayoutEntries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
      createResources({ device, bindGroupLayout }) {
        const renderUniformBuf = device.createBuffer({
          label: 'nebula.uniform.render',
          size: renderUniformStage.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const bindGroup = device.createBindGroup({
          label: 'nebula.bg.render',
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: sharedParticleBuffer } },
            { binding: 1, resource: { buffer: renderUniformBuf } },
          ],
        });
        return {
          renderUniformBuf,
          bindGroup,
          buffers: [renderUniformBuf], // particleBuf owned & destroyed by compute pass
        };
      },
      updateUniforms({ queue, time, resources }) {
        renderUniformStage[0] = 0.036; // base world quad half-size (m)
        renderUniformStage[1] = 0.52;  // balanced HDR additive intensity for lush Karis Bloom!
        renderUniformStage[2] = vortexMode;
        renderUniformStage[3] = time;
        queue.writeBuffer(resources.renderUniformBuf, 0, renderUniformStage);
      },
      draw(pass, { resources }) {
        pass.setBindGroup(1, resources.bindGroup);
        // 6 vertices/quad x 100,000 instances in a single zero-VBO GPU draw call!
        pass.draw(6, PARTICLE_COUNT, 0, 0);
      },
    });

    attachedGpuPasses = true;
    return { mode: 'webgpu-compute-100k', particles: PARTICLE_COUNT };
  }

  function setVortexMode(nextMode) {
    vortexMode = ((Number(nextMode) || 0) % VORTEX_MODES.length + VORTEX_MODES.length) % VORTEX_MODES.length;
    burstPulse = Math.max(burstPulse, 0.45);
    return VORTEX_MODES[vortexMode];
  }

  function cycleVortexMode() {
    return setVortexMode(vortexMode + 1);
  }

  function triggerBurstReset() {
    pendingReset = true;
    burstPulse = 1.0;
    return { reset: true, burstPulse };
  }

  function onTick(dt, t, viewer) {
    if (!viewer) return;
    // Gently spin the sculpted obsidian SDF core & counter-rotating luminous containment rings
    viewer.updateTransform(indices.coreIdx, {
      pos: [0, Math.sin(t * 0.9) * 0.08, 0],
      rot: [t * 0.18, t * 0.32, Math.sin(t * 0.4) * 0.15],
      scale: [1, 1, 1],
    });
    viewer.updateTransform(indices.ringAIdx, {
      pos: [0, 0, 0],
      rot: [0.42 + t * 0.35, t * 0.55, 0.28],
      scale: [1, 1, 1],
    });
    viewer.updateTransform(indices.ringBIdx, {
      pos: [0, 0, 0],
      rot: [-0.55 - t * 0.48, 0.4 - t * 0.62, -0.35],
      scale: [1, 1, 1],
    });
  }

  const heroCamera = {
    eye: [0.0, 3.8, 10.6],
    target: [0.0, 0.0, 0.0],
    fovDeg: 44,
    near: 0.08,
    far: 200,
  };

  return {
    id: 'compute-nebula',
    title: '100K GPU Compute Nebula',
    get scene() { return scene; },
    camera: heroCamera,
    stats: {
      particleCount: PARTICLE_COUNT,
      particleBufferMB: Number((PARTICLE_BYTES / (1024 * 1024)).toFixed(2)),
      coreVertices: coreGeo.vertexCount,
      coreTriangles: coreGeo.indexCount / 3,
      workgroups: Math.ceil(PARTICLE_COUNT / 64),
    },
    getState: () => ({
      vortexMode,
      modeName: VORTEX_MODES[vortexMode].name,
      attachedGpuPasses,
      particleCount: attachedGpuPasses ? PARTICLE_COUNT : (opts.fallbackCount ?? 5000),
    }),
    attachToViewer,
    setVortexMode,
    cycleVortexMode,
    triggerBurstReset,
    onTick,
  };
}

export default createComputeNebulaShowcase;
