// @gelatin/engine/fx — Zero-dependency ergonomic GPU Particles & 3D HRTF Spatial Audio.
// 100% baseline WebGPU 1.0 compatible, safe in headless/Node and non-Audio browsers.

import { ANYTHING, createPRNG, didYouMean, DIRECTION, numberFrom, oneOf, parseColorLinear, readOptions, seedToU32, TRIPLE, warnOnce } from '../core/index.mjs';

// Exact offset-matched prefix of Gelatin FrameUniforms ([0..399] bytes) — zero dependency on src/gpu!
const FX_FRAME_UNIFORMS_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj       : mat4x4f,
  invViewProj    : mat4x4f,
  shadowViewProj : mat4x4f,
  camPosTime     : vec4f,
  camRightNear   : vec4f,
  camUpFar       : vec4f,
  camFwdFov      : vec4f,
  viewport       : vec4f,
  sunDirPower    : vec4f,
  sunColorAmb    : vec4f,
  skyZenith      : vec4f,
  skyHorizon     : vec4f,
  groundFog      : vec4f,
  waterWind      : vec4f,
  renderParams   : vec4f,
  modeParams     : vec4u,
};
fn safeNormalize(v : vec3f, fallback : vec3f) -> vec3f {
  let d = dot(v, v);
  return select(fallback, v * inverseSqrt(d), d > 1e-30);
}
`;

// ============================================================================
// 1. High-Level Ergonomic GPU Particle System (`createParticleSystem`)
// ============================================================================

const PARTICLE_STRIDE_FLOATS = 8; // pos.xyz + life (16 B), vel.xyz + maxLife (16 B) = 32 B/particle


const PARTICLE_PRESETS = /* @__PURE__ */ (() => Object.freeze({
  sparks: Object.freeze({
    mode: 0,
    blend: 'additive',
    origin: [0, 0.2, 0],
    spread: [0.18, 0.12, 0.18],
    gravity: [0, -9.2, 0],
    curlStrength: 1.4,
    speedMin: 2.2,
    speedMax: 6.4,
    drag: 0.75,
    colorStart: [1.0, 0.88, 0.42],
    colorEnd: [1.0, 0.16, 0.03],
    size: 0.032,
    lifeMin: 0.55,
    lifeMax: 1.85,
    hdrGain: 2.4,
    stretch: 3.4,
    softness: 1.0,
    opacity: 0.92,
    growOverLife: -0.35,
    twinkle: 0.25,
    depthFade: false,
    depthFadeDistance: 0.35,
    nearFadeStart: 0.0,
    nearFadeEnd: 0.0,
  }),
  fireflies: Object.freeze({
    mode: 1,
    blend: 'additive',
    origin: [0, 1.4, 0],
    spread: [6.5, 2.2, 6.5],
    gravity: [0, 0.06, 0],
    curlStrength: 1.15,
    speedMin: 0.12,
    speedMax: 0.42,
    drag: 1.35,
    colorStart: [0.85, 1.0, 0.24],
    colorEnd: [1.0, 0.62, 0.08],
    size: 0.055,
    lifeMin: 2.8,
    lifeMax: 6.5,
    hdrGain: 2.2,
    stretch: 0.25,
    softness: 1.2,
    opacity: 0.88,
    growOverLife: 0.10,
    twinkle: 0.85,
    depthFade: false,
    depthFadeDistance: 0.35,
    nearFadeStart: 0.0,
    nearFadeEnd: 0.0,
  }),
  fountain: Object.freeze({
    mode: 2,
    blend: 'additive',
    origin: [0, 0.05, 0],
    spread: [0.14, 0.06, 0.14],
    gravity: [0, -9.81, 0],
    curlStrength: 0.45,
    speedMin: 4.8,
    speedMax: 7.2,
    drag: 0.18,
    colorStart: [0.68, 0.94, 1.0],
    colorEnd: [0.16, 0.58, 0.92],
    size: 0.042,
    lifeMin: 0.9,
    lifeMax: 1.9,
    hdrGain: 1.25,
    stretch: 2.1,
    softness: 1.35,
    opacity: 0.62,
    growOverLife: 0.35,
    twinkle: 0.15,
    depthFade: false,
    depthFadeDistance: 0.35,
    nearFadeStart: 0.0,
    nearFadeEnd: 0.0,
  }),
  smoke: Object.freeze({
    mode: 3,
    blend: 'alpha',
    origin: [0, 0.1, 0],
    spread: [0.35, 0.18, 0.35],
    gravity: [0, 0.72, 0],
    curlStrength: 1.05,
    speedMin: 0.35,
    speedMax: 1.05,
    drag: 0.55,
    colorStart: [0.22, 0.24, 0.27],
    colorEnd: [0.58, 0.60, 0.64],
    size: 0.26,
    lifeMin: 2.4,
    lifeMax: 5.4,
    hdrGain: 0.95,
    stretch: 0.0,
    softness: 2.4,
    opacity: 0.34,
    growOverLife: 1.65,
    twinkle: 0.0,
    depthFade: true,
    depthFadeDistance: 0.65,
    nearFadeStart: 0.6,
    nearFadeEnd: 2.5,
  }),
  aurora: Object.freeze({
    mode: 4,
    blend: 'additive',
    origin: [0, 8.0, -12.0],
    spread: [16.0, 1.6, 4.5],
    gravity: [0, 0.18, 0],
    curlStrength: 1.85,
    speedMin: 0.25,
    speedMax: 0.85,
    drag: 0.85,
    colorStart: [0.10, 0.98, 0.62],
    colorEnd: [0.52, 0.18, 1.0],
    size: 0.22,
    lifeMin: 3.5,
    lifeMax: 7.5,
    hdrGain: 1.35,
    stretch: 0.0,
    softness: 2.1,
    opacity: 0.24,
    growOverLife: 0.45,
    twinkle: 0.35,
    depthFade: true,
    depthFadeDistance: 1.5,
    nearFadeStart: 0.0,
    nearFadeEnd: 0.0,
  }),
  mist: Object.freeze({
    mode: 3,
    blend: 'alpha',
    origin: [0, 0.35, 0],
    spread: [8.0, 0.45, 8.0],
    gravity: [0, 0.14, 0],
    curlStrength: 0.72,
    speedMin: 0.12,
    speedMax: 0.45,
    drag: 0.85,
    colorStart: [0.84, 0.91, 0.96],
    colorEnd: [0.76, 0.85, 0.92],
    size: 0.52,
    lifeMin: 2.8,
    lifeMax: 6.2,
    hdrGain: 0.92,
    stretch: 0.0,
    softness: 2.8,
    opacity: 0.11,
    growOverLife: 1.45,
    twinkle: 0.0,
    depthFade: true,
    depthFadeDistance: 1.4,
    nearFadeStart: 0.6,
    nearFadeEnd: 2.5,
  }),
  marineSnow: Object.freeze({
    mode: 1,
    blend: 'alpha',
    origin: [0, -2.5, 0],
    spread: [9.0, 3.5, 9.0],
    gravity: [0, -0.04, 0],
    curlStrength: 0.48,
    speedMin: 0.03,
    speedMax: 0.14,
    drag: 1.6,
    colorStart: [0.74, 0.92, 0.95],
    colorEnd: [0.46, 0.76, 0.84],
    size: 0.022,
    lifeMin: 4.5,
    lifeMax: 9.5,
    hdrGain: 1.05,
    stretch: 0.0,
    softness: 1.9,
    opacity: 0.34,
    growOverLife: 0.05,
    twinkle: 0.25,
    depthFade: true,
    depthFadeDistance: 0.6,
    nearFadeStart: 0.0,
    nearFadeEnd: 0.0,
  }),
  rain: Object.freeze({
    mode: 5,
    blend: 'alpha',
    origin: [0, 12.0, 0],
    spread: [16.0, 6.0, 16.0],
    gravity: [0.4, -22.0, 0.2],
    curlStrength: 0.15,
    speedMin: 12.0,
    speedMax: 18.0,
    drag: 0.06,
    colorStart: [0.76, 0.86, 0.96],
    colorEnd: [0.58, 0.72, 0.88],
    size: 0.012,
    lifeMin: 0.65,
    lifeMax: 1.45,
    hdrGain: 1.15,
    stretch: 14.0,
    softness: 1.4,
    opacity: 0.42,
    growOverLife: 0.0,
    twinkle: 0.0,
    depthFade: false,
    depthFadeDistance: 0.4,
    nearFadeStart: 0.45,
    nearFadeEnd: 1.4,
  }),
  snow: Object.freeze({
    mode: 6,
    blend: 'alpha',
    origin: [0, 8.0, 0],
    spread: [14.0, 4.5, 14.0],
    gravity: [0.12, -0.55, 0.08],
    curlStrength: 0.65,
    speedMin: 0.45,
    speedMax: 1.15,
    drag: 0.9,
    colorStart: [0.95, 0.97, 1.0],
    colorEnd: [0.84, 0.90, 0.98],
    size: 0.036,
    lifeMin: 4.0,
    lifeMax: 8.5,
    hdrGain: 1.08,
    stretch: 0.0,
    softness: 1.6,
    opacity: 0.78,
    growOverLife: -0.1,
    twinkle: 0.12,
    depthFade: true,
    depthFadeDistance: 0.45,
    nearFadeStart: 0.4,
    nearFadeEnd: 1.5,
  }),
  embers: Object.freeze({
    mode: 0,
    blend: 'additive',
    origin: [0, 0.2, 0],
    spread: [0.65, 0.25, 0.65],
    gravity: [0, 1.65, 0],
    curlStrength: 1.85,
    speedMin: 0.55,
    speedMax: 1.85,
    drag: 0.65,
    colorStart: [1.0, 0.72, 0.18],
    colorEnd: [0.95, 0.14, 0.02],
    size: 0.026,
    lifeMin: 1.4,
    lifeMax: 3.6,
    hdrGain: 2.6,
    stretch: 1.4,
    softness: 1.1,
    opacity: 0.9,
    growOverLife: -0.45,
    twinkle: 0.55,
    depthFade: false,
    depthFadeDistance: 0.35,
    nearFadeStart: 0.0,
    nearFadeEnd: 0.0,
  }),
  dust: Object.freeze({
    mode: 1,
    blend: 'alpha',
    origin: [0, 1.8, 0],
    spread: [7.5, 2.8, 7.5],
    gravity: [0, -0.015, 0],
    curlStrength: 0.38,
    speedMin: 0.02,
    speedMax: 0.10,
    drag: 1.8,
    colorStart: [0.96, 0.92, 0.84],
    colorEnd: [0.80, 0.78, 0.72],
    size: 0.018,
    lifeMin: 4.5,
    lifeMax: 9.5,
    hdrGain: 1.0,
    stretch: 0.0,
    softness: 1.8,
    opacity: 0.28,
    growOverLife: 0.0,
    twinkle: 0.30,
    depthFade: true,
    depthFadeDistance: 0.5,
    nearFadeStart: 0.4,
    nearFadeEnd: 1.8,
  }),
}))();

const VECTOR = [(v) => typeof v !== 'string' && normalizeVec3(v, [0, 0, 0]).every(Number.isFinite), 'one number or three'];
const DEPTH_FADE_RULE = /* @__PURE__ */ Object.freeze([
  (v) => typeof v === 'boolean' || (typeof v === 'number' && Number.isFinite(v) && v >= 0),
  'a boolean or a number of at least 0',
]);
const BOOL_RULE = /* @__PURE__ */ Object.freeze([(v) => typeof v === 'boolean', 'a boolean']);
const BOUNDS_RADIUS_RULE = /* @__PURE__ */ Object.freeze([
  (v) => v === null || (typeof v === 'number' && Number.isFinite(v) && v > 0),
  'null or a number above 0',
]);
// A bad preset, blend or floorY throws, and a bad colour is reported by parseColorLinear().
const SETTINGS = /* @__PURE__ */ (() => ({
  preset: ANYTHING, blend: ANYTHING, floorY: ANYTHING, colorStart: ANYTHING, colorEnd: ANYTHING, origin: VECTOR, spread: VECTOR, gravity: VECTOR,
  curlStrength: numberFrom(), speedMin: numberFrom(), speedMax: numberFrom(), drag: numberFrom(0), size: numberFrom(0.001), lifeMin: numberFrom(0.05),
  lifeMax: numberFrom(0.06), hdrGain: numberFrom(0.01), stretch: numberFrom(0), softness: numberFrom(0.01), opacity: numberFrom(0, 1),
  growOverLife: numberFrom(), twinkle: numberFrom(0, 1), depthFade: DEPTH_FADE_RULE, depthFadeDistance: numberFrom(0.001),
  nearFadeStart: numberFrom(0), nearFadeEnd: numberFrom(0), frustumCull: BOOL_RULE, boundsRadius: BOUNDS_RADIUS_RULE,
}))();
const CREATE_SETTINGS = /* @__PURE__ */ (() => ({ ...SETTINGS, id: ANYTHING, count: ANYTHING, seed: ANYTHING, autoAttach: ANYTHING }))();
const VALID_PRESETS = /* @__PURE__ */ (() => Object.keys(PARTICLE_PRESETS))();
const VALID_BLENDS = /* @__PURE__ */ Object.freeze(['additive', 'alpha', 'premultiplied']);

function validatePresetName(preset, where = 'createParticleSystem options') {
  if (preset === undefined || preset === null) return 'sparks';
  if (typeof preset === 'string' && Object.prototype.hasOwnProperty.call(PARTICLE_PRESETS, preset)) {
    return preset;
  }
  throw new RangeError(
    `${where}: preset needs one of ${VALID_PRESETS.join(', ')}, got ${formatBadValue(preset)}.${didYouMean(preset, VALID_PRESETS)}`,
  );
}

function validateBlendMode(blend, where = 'createParticleSystem options') {
  if (typeof blend === 'string' && VALID_BLENDS.includes(blend)) return blend;
  throw new RangeError(
    `${where}: blend needs one of ${VALID_BLENDS.join(', ')}, got ${formatBadValue(blend)}.${didYouMean(blend, VALID_BLENDS)}`,
  );
}

const PARTICLE_COMPUTE_WGSL = /* wgsl */ `
struct FxParticle {
  posLife : vec4f, // xyz = world position, w = remaining life (s)
  velMax  : vec4f, // xyz = velocity (m/s), w = total lifetime (s)
};

// 96 bytes (6 x vec4f, strict 16-byte baseline WebGPU alignment)
struct FxSimParams {
  timeDtBurstCount : vec4f, // x = time, y = dt, z = burstStrength, w = count
  originSpreadX    : vec4f, // xyz = emitter origin, w = spread.x
  spreadYZLife     : vec4f, // x = spread.y, y = spread.z, z = lifeMin, w = lifeMax
  gravityDrag      : vec4f, // xyz = gravity (m/s^2), w = linear drag (1/s)
  curlSpeedMode    : vec4f, // x = curlStrength, y = speedMin, z = speedMax, w = presetMode(0..6)
  flagsSeed        : vec4f, // x = burstResetFlag, y = seedOffset, z = flags (bit0=paused, bit1=floorEnabled), w = floorY
};

// Baseline WebGPU 1.0 DrawIndirect arguments (16 bytes)
struct FxDrawIndirect {
  vertexCount   : u32,
  instanceCount : atomic<u32>,
  firstVertex   : u32,
  firstInstance : u32,
};

@group(0) @binding(0) var<uniform> u_sim : FxSimParams;
@group(0) @binding(1) var<storage, read_write> particles : array<FxParticle>;
@group(0) @binding(2) var<storage, read_write> aliveIndices : array<u32>;
@group(0) @binding(3) var<storage, read_write> drawIndirect : FxDrawIndirect;

var<workgroup> wgAliveCount : atomic<u32>;
var<workgroup> wgBaseOffset : u32;
var<workgroup> wgLocalIds   : array<u32, 64>;

fn fxPcg(v : u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn fxRand(seed : u32) -> f32 {
  return f32(fxPcg(seed) & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Analytical curl of separable trigonometric potential A = (sin(ay)*cos(az), sin(az)*cos(ax), sin(ax)*cos(ay)).
// Exactly divergence-free: div(curl(A)) == 0 identically, using 3 sin + 3 cos = 6 scalar trig ops per octave.
fn fxCurlOctave(a : vec3f, w : vec3f) -> vec3f {
  let s = sin(a);
  let c = cos(a);
  return vec3f(
    -w.y * s.x * s.y - w.z * c.z * c.x,
    -w.z * s.y * s.z - w.x * c.x * c.y,
    -w.x * s.z * s.x - w.y * c.y * c.z
  );
}

// 2-octave analytical curl noise: 12 scalar trig ops total (vs 72 in 6-tap finite differences = 6x faster).
fn fxCurl(p : vec3f, t : f32) -> vec3f {
  let w1 = vec3f(1.37, 1.31, 1.19);
  let a1 = (p * 0.42 + vec3f(t * 0.27, -t * 0.19, t * 0.23)) * w1;
  let curl1 = fxCurlOctave(a1, w1) * (0.68 * 0.42);

  // Exact rational SO(3) rotation R = (1/9) * [[1,-8,4],[4,4,7],[-8,1,4]] breaks grid alignment while preserving div=0.
  let rp = vec3f(
    p.x - 8.0 * p.y + 4.0 * p.z,
    4.0 * p.x + 4.0 * p.y + 7.0 * p.z,
    -8.0 * p.x + p.y + 4.0 * p.z
  ) * (1.0 / 9.0);
  let w2 = vec3f(1.29, 1.39, 1.47);
  let a2 = (rp * 0.88 + vec3f(-t * 0.31, t * 0.21, -t * 0.17)) * w2;
  let c2 = fxCurlOctave(a2, w2) * (0.32 * 0.88);
  let curl2 = vec3f(
    c2.x + 4.0 * c2.y - 8.0 * c2.z,
    -8.0 * c2.x + 4.0 * c2.y + c2.z,
    4.0 * c2.x + 7.0 * c2.y + 4.0 * c2.z
  ) * (1.0 / 9.0);
  return curl1 + curl2;
}

fn spawnFxParticle(idx : u32, timeSec : f32, burstBoost : f32) -> FxParticle {
  let seedBase = idx * 7u + u32(timeSec * 240.0) * 1973u + u32(u_sim.flagsSeed.y) * 7919u + 31u;
  let u1 = fxRand(seedBase);
  let u2 = fxRand(seedBase + 1u);
  let u3 = fxRand(seedBase + 2u);
  let u4 = fxRand(seedBase + 3u);
  let u5 = fxRand(seedBase + 4u);
  let u6 = fxRand(seedBase + 5u);

  let origin = u_sim.originSpreadX.xyz;
  let spread = vec3f(u_sim.originSpreadX.w, u_sim.spreadYZLife.x, u_sim.spreadYZLife.y);
  let lifeMin = max(u_sim.spreadYZLife.z, 0.05);
  let lifeMax = max(u_sim.spreadYZLife.w, lifeMin + 0.01);
  let speedMin = u_sim.curlSpeedMode.y;
  let speedMax = max(u_sim.curlSpeedMode.z, speedMin);
  let mode = u32(round(u_sim.curlSpeedMode.w));

  // Uniform ellipsoid spawn offset inside spread
  let theta = u1 * 6.2831853;
  let zCos = u2 * 2.0 - 1.0;
  let rHoriz = sqrt(max(1.0 - zCos * zCos, 0.0));
  let rad = pow(u3, 0.3333333);
  let unitSphere = vec3f(rHoriz * cos(theta), zCos, rHoriz * sin(theta));
  var pos = origin + unitSphere * spread * rad;

  let spd = mix(speedMin, speedMax, u4) * (1.0 + burstBoost * 1.45);
  var vel = vec3f(0.0);

  if (mode == 0u) {
    // Sparks: energetic upward hemisphere burst
    let dir = normalize(vec3f(unitSphere.x, abs(unitSphere.y) * 1.15 + 0.35, unitSphere.z));
    vel = dir * spd;
  } else if (mode == 1u) {
    // Fireflies: gentle omnidirectional floating drift
    vel = unitSphere * spd;
  } else if (mode == 2u) {
    // Fountain: narrow upward parabolic water jet cone
    let coneAngle = u5 * 0.28;
    let coneDir = vec3f(sin(coneAngle) * cos(theta), cos(coneAngle), sin(coneAngle) * sin(theta));
    vel = coneDir * spd;
  } else if (mode == 3u) {
    // Smoke: buoyant softly expanding plume
    let dir = normalize(vec3f(unitSphere.x * 0.55, 0.85 + u5 * 0.5, unitSphere.z * 0.55));
    vel = dir * spd;
  } else if (mode == 4u) {
    // Aurora: sweeping ribbon band along X with subtle wave undulation
    let xOff = (u1 * 2.0 - 1.0) * spread.x;
    let zWave = sin(xOff * 0.24 + timeSec * 0.35) * spread.z * 0.45 + (u2 * 2.0 - 1.0) * spread.z * 0.35;
    let yOff = (u3 * 2.0 - 1.0) * spread.y;
    pos = origin + vec3f(xOff, yOff, zWave);
    vel = vec3f((u5 - 0.5) * spd * 0.6, (0.35 + u4 * 0.65) * spd, (u6 - 0.5) * spd * 0.4);
  } else if (mode == 5u) {
    // Rain: uniform box distribution spawned already at terminal falling velocity (zero unstretched spawn dots)
    pos = origin + vec3f((u1 * 2.0 - 1.0) * spread.x, (u2 * 2.0 - 1.0) * spread.y, (u3 * 2.0 - 1.0) * spread.z);
    let g = u_sim.gravityDrag.xyz;
    vel = vec3f(g.x * 0.12 + (u5 - 0.5) * 0.45, -spd, g.z * 0.12 + (u6 - 0.5) * 0.45);
  } else {
    // Snow (mode == 6u): box distribution gently descending with subtle lateral drift
    pos = origin + vec3f((u1 * 2.0 - 1.0) * spread.x, (u2 * 2.0 - 1.0) * spread.y, (u3 * 2.0 - 1.0) * spread.z);
    vel = vec3f((u5 - 0.5) * 0.45, -spd, (u6 - 0.5) * 0.45);
  }

  let totalLife = mix(lifeMin, lifeMax, u6);
  var out : FxParticle;
  out.posLife = vec4f(pos, totalLife);
  out.velMax = vec4f(vel, totalLife);
  return out;
}

@compute @workgroup_size(64, 1, 1)
fn cs_fx_particles(
  @builtin(global_invocation_id) gid : vec3u,
  @builtin(local_invocation_id) lid : vec3u,
) {
  let localIdx = lid.x;
  if (localIdx == 0u) {
    atomicStore(&wgAliveCount, 0u);
  }
  workgroupBarrier();

  let idx = gid.x;
  let count = u32(u_sim.timeDtBurstCount.w);
  let flags = u32(round(u_sim.flagsSeed.z));
  var isAlive = false;

  if (idx < count) {
    var p = particles[idx];
    if ((flags & 1u) == 0u) {
      let timeSec = u_sim.timeDtBurstCount.x;
      let dt = clamp(u_sim.timeDtBurstCount.y, 0.0005, 0.05);
      let burst = u_sim.timeDtBurstCount.z;
      let mode = u32(round(u_sim.curlSpeedMode.w));
      var respawned = false;

      // Burst impulse: kick existing particles outward + respawn a fraction immediately at emitter
      if (u_sim.flagsSeed.x > 0.5 && burst > 0.01) {
        let rFrac = fxRand(idx * 17u + u32(timeSec * 1000.0));
        if (rFrac < clamp(0.38 * burst, 0.15, 0.85)) {
          p = spawnFxParticle(idx, timeSec, burst);
          respawned = true;
        } else {
          let fromOrigin = p.posLife.xyz - u_sim.originSpreadX.xyz;
          let pushDir = normalize(fromOrigin + vec3f(0.001, 0.35, 0.001));
          p.velMax = vec4f(p.velMax.xyz + pushDir * (burst * 3.8), p.velMax.w);
        }
      }

      if (!respawned) {
        var pos = p.posLife.xyz;
        var life = p.posLife.w - dt;
        var vel = p.velMax.xyz;
        let maxLife = max(p.velMax.w, 0.05);

        if (life <= 0.0) {
          p = spawnFxParticle(idx, timeSec, burst);
        } else {
          let gravity = u_sim.gravityDrag.xyz;
          let drag = max(u_sim.gravityDrag.w, 0.0);
          let curlStr = u_sim.curlSpeedMode.x;

          var accel = gravity;
          if (curlStr > 0.001) {
            let freq = select(0.55, 0.18, mode == 4u);
            accel += fxCurl(pos * freq, timeSec) * curlStr;
          }

          // Gentle home tether for fireflies so they linger naturally around origin
          if (mode == 1u) {
            let toHome = u_sim.originSpreadX.xyz - pos;
            let maxR = max(u_sim.originSpreadX.w, 1.0);
            let d = length(toHome);
            if (d > maxR * 0.75) {
              accel += (toHome / max(d, 0.001)) * ((d - maxR * 0.75) * 0.45);
            }
          }

          vel = (vel + accel * dt) * exp(-drag * dt);
          pos += vel * dt;

          // Optional ground bounce only when explicitly enabled via the floorY option (flags bit 1)
          if ((flags & 2u) != 0u) {
            let floorY = u_sim.flagsSeed.w;
            if (pos.y < floorY && vel.y < 0.0) {
              pos.y = floorY;
              let bounce = select(0.35, select(0.42, 0.18, mode == 2u), mode == 0u || mode == 2u);
              vel.y = -vel.y * bounce;
              vel.x *= 0.76;
              vel.z *= 0.76;
            }
          }

          p.posLife = vec4f(pos, life);
          p.velMax = vec4f(vel, maxLife);
        }
      }
      particles[idx] = p;
    }
    isAlive = (p.posLife.w > 0.0) && (p.velMax.w > 0.0);
  }

  // Workgroup-aggregated alive compaction into aliveIndices + DrawIndirect instanceCount
  if (isAlive) {
    let slot = atomicAdd(&wgAliveCount, 1u);
    wgLocalIds[slot] = idx;
  }
  workgroupBarrier();

  let groupAlive = atomicLoad(&wgAliveCount);
  if (localIdx == 0u && groupAlive > 0u) {
    wgBaseOffset = atomicAdd(&drawIndirect.instanceCount, groupAlive);
  }
  workgroupBarrier();

  if (localIdx < groupAlive) {
    aliveIndices[wgBaseOffset + localIdx] = wgLocalIds[localIdx];
  }
}
`;

const PARTICLE_RENDER_WGSL = /* @__PURE__ */ (() => /* wgsl */ `
${FX_FRAME_UNIFORMS_WGSL}

struct FxParticle {
  posLife : vec4f,
  velMax  : vec4f,
};

// 80 bytes (5 x vec4f, strict 16-byte baseline WebGPU alignment)
struct FxRenderParams {
  colorStartSize : vec4f, // rgb = colorStart (linear), w = base quad half-size (m)
  colorEndGain   : vec4f, // rgb = colorEnd (linear),   w = hdrGain
  styleParams    : vec4f, // x = velocityStretch, y = softness, z = presetMode, w = timeSec
  extraParams    : vec4f, // x = opacity, y = growOverLife, z = twinkle, w = blendCode (0=alpha,1=additive,2=premul)
  depthParams    : vec4f, // x = depthFadeDistance (m, <=0 disables), y = hasSceneDepth (>0.5), z = nearFadeStart (m), w = nearFadeEnd (m)
};

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;

@group(1) @binding(0) var<storage, read> particles : array<FxParticle>;
@group(1) @binding(1) var<uniform> u_fx : FxRenderParams;
@group(1) @binding(2) var<storage, read> aliveIndices : array<u32>;
@group(1) @binding(3) var sceneDepthTex : texture_depth_2d;

struct VsOut {
  @builtin(position) clip : vec4f,
  @location(0) quadUv     : vec2f,
  @location(1) colorHdr   : vec3f,
  @location(2) alpha      : f32,
  @location(3) ageFrac    : f32,
};

var<private> FX_QUAD : array<vec2f, 6> = array<vec2f, 6>(
  vec2f(-1.0, -1.0),
  vec2f( 1.0, -1.0),
  vec2f( 1.0,  1.0),
  vec2f(-1.0, -1.0),
  vec2f( 1.0,  1.0),
  vec2f(-1.0,  1.0)
);

fn fxLinearizeReversedZ(d : f32, nearP : f32, farP : f32) -> f32 {
  let safeN = max(nearP, 1e-4);
  if (farP > 1e6) {
    return safeN / max(d, 1e-6);
  }
  let safeF = max(farP, safeN + 0.01);
  return (safeF * safeN) / max(safeN + d * (safeF - safeN), 1e-6);
}

// Soft-particle depth fade against resolved opaque depth (clean 1.0 fallback when disabled or unbound).
fn fxSoftDepthFade(fragCoord : vec4f) -> f32 {
  let fadeDist = u_fx.depthParams.x;
  if (fadeDist <= 0.0001 || u_fx.depthParams.y < 0.5) {
    return 1.0;
  }
  let dims = vec2i(textureDimensions(sceneDepthTex, 0));
  if (dims.x <= 1 && dims.y <= 1) {
    return 1.0;
  }
  let px = clamp(vec2i(fragCoord.xy), vec2i(0, 0), dims - vec2i(1, 1));
  let sceneDepthRaw = textureLoad(sceneDepthTex, px, 0);
  if (sceneDepthRaw <= 1e-6) {
    return 1.0;
  }
  let nearP = u_frame.camRightNear.w;
  let farP = u_frame.camUpFar.w;
  let sceneLin = fxLinearizeReversedZ(sceneDepthRaw, nearP, farP);
  let particleLin = fxLinearizeReversedZ(fragCoord.z, nearP, farP);
  return smoothstep(0.0, fadeDist, sceneLin - particleLin);
}

// Smooth camera-near fade so drifting volumetric mist/smoke never turns into an opaque curtain at the camera lens.
fn fxNearCameraFade(fragCoord : vec4f) -> f32 {
  let nearStart = u_fx.depthParams.z;
  let nearEnd = u_fx.depthParams.w;
  if (nearEnd <= nearStart + 0.001) {
    return 1.0;
  }
  let viewDist = fxLinearizeReversedZ(fragCoord.z, u_frame.camRightNear.w, u_frame.camUpFar.w);
  return smoothstep(nearStart, nearEnd, viewDist);
}

@vertex
fn vs_fx_particles(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VsOut {
  let particleIdx = aliveIndices[ii];
  let p = particles[particleIdx];
  let worldPos = p.posLife.xyz;
  let life = max(p.posLife.w, 0.0);
  let maxLife = max(p.velMax.w, 0.05);
  let ageFrac = clamp(1.0 - life / maxLife, 0.0, 1.0);
  let vel = p.velMax.xyz;
  let mode = u32(round(u_fx.styleParams.z));

  let fadeIn = smoothstep(0.0, 0.12, ageFrac);
  let fadeOut = 1.0 - smoothstep(0.68, 1.0, ageFrac);
  var lifeAlpha = fadeIn * fadeOut;

  // Optional organic twinkle (fireflies / aurora shimmer) — keyed on stable particleIdx across compaction
  let twinkle = u_fx.extraParams.z;
  if (twinkle > 0.01) {
    let phase = f32(particleIdx & 1023u) * 0.371 + u_fx.styleParams.w * (2.8 + f32(particleIdx & 7u) * 0.35);
    let pulse = 0.5 + 0.5 * sin(phase);
    lifeAlpha *= mix(1.0, 0.25 + 0.75 * pulse * pulse, twinkle);
  }

  let camR = safeNormalize(u_frame.camRightNear.xyz, vec3f(1.0, 0.0, 0.0));
  let camU = safeNormalize(u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));
  let camFwd = safeNormalize(u_frame.camFwdFov.xyz, vec3f(0.0, 0.0, -1.0));

  let baseSize = max(u_fx.colorStartSize.w, 0.002);
  let sizeScale = max(0.15, 1.0 + u_fx.extraParams.y * ageFrac);
  let size = baseSize * sizeScale * (0.72 + 0.28 * fadeIn);

  let nearStart = u_fx.depthParams.z;
  let nearEnd = u_fx.depthParams.w;
  if (nearEnd > nearStart + 0.001 && length(worldPos - u_frame.camPosTime.xyz) + size <= nearStart) {
    var culled : VsOut;
    culled.clip = vec4f(2.0, 2.0, 2.0, 1.0);
    return culled;
  }

  let q = FX_QUAD[vi];
  var offsetWorld = vec3f(0.0);

  if (mode == 4u) {
    // Aurora: tall vertical curtain ribbons undulating along world Y
    let ribbonW = size * 1.45;
    let ribbonH = size * (5.8 + 2.2 * sin(f32(particleIdx & 255u) * 0.19 + u_fx.styleParams.w * 0.7));
    offsetWorld = camR * (q.x * ribbonW) + vec3f(0.0, 1.0, 0.0) * (q.y * ribbonH);
  } else {
    let stretchK = u_fx.styleParams.x;
    let speed = length(vel);
    if (stretchK > 0.05 && speed > 0.15) {
      let vR = dot(vel, camR);
      let vU = dot(vel, camU);
      let v2 = length(vec2f(vR, vU));
      let axis = select(camR, safeNormalize(camR * vR + camU * vU, camR), v2 > 0.08);
      let perp = safeNormalize(cross(camFwd, axis), camU);
      let stretch = 1.0 + clamp(speed * 0.22, 0.0, 2.2) * stretchK;
      offsetWorld = axis * (q.x * size * stretch) + perp * (q.y * size);
    } else {
      offsetWorld = camR * (q.x * size) + camU * (q.y * size);
    }
  }

  let col = mix(u_fx.colorStartSize.rgb, u_fx.colorEndGain.rgb, ageFrac);

  var o : VsOut;
  o.clip = u_frame.viewProj * vec4f(worldPos + offsetWorld, 1.0);
  o.quadUv = q;
  o.colorHdr = col * u_fx.colorEndGain.w;
  o.alpha = clamp(lifeAlpha * u_fx.extraParams.x, 0.0, 1.0);
  o.ageFrac = ageFrac;
  return o;
}

@fragment
fn fs_fx_particles(i : VsOut) -> @location(0) vec4f {
  // Keep PickID AOV completely clean
  if (u_frame.modeParams.y == 7u) {
    discard;
  }
  let r2 = dot(i.quadUv, i.quadUv);
  if (r2 >= 1.0) {
    discard;
  }

  let depthFade = fxSoftDepthFade(i.clip) * fxNearCameraFade(i.clip);
  if (depthFade <= 0.001) {
    discard;
  }
  let premulScale = select(1.0, depthFade, u_fx.extraParams.w > 1.5);
  let softness = max(u_fx.styleParams.y, 0.4);
  let mode = u32(round(u_fx.styleParams.z));

  if (mode == 3u) {
    // Soft billowing volumetric smoke puff (alpha-blended)
    let radial = pow(max(1.0 - r2, 0.0), softness);
    let wisp = 0.72 + 0.28 * sin(i.quadUv.x * 4.5 + i.ageFrac * 5.0) * cos(i.quadUv.y * 4.5 - i.ageFrac * 3.5);
    let a = clamp(radial * wisp * i.alpha * depthFade, 0.0, 0.85);
    if (a < 0.004) { discard; }
    return vec4f(i.colorHdr * premulScale, a);
  }

  if (mode == 4u) {
    // Aurora vertical curtain falloff: brighter base edge fading gracefully upward
    let xMask = exp(-i.quadUv.x * i.quadUv.x * 3.2);
    let yGrad = smoothstep(-1.0, -0.35, i.quadUv.y) * smoothstep(1.0, -0.2, i.quadUv.y);
    let energy = xMask * yGrad;
    let a = clamp(energy * i.alpha * depthFade, 0.0, 1.0);
    if (a < 0.003) { discard; }
    return vec4f(i.colorHdr * (0.65 + 0.75 * energy) * premulScale, a);
  }

  if (mode == 5u) {
    // Crisp tapered falling raindrop streak
    let streak = exp(-i.quadUv.y * i.quadUv.y * (4.5 + softness * 2.0)) * (1.0 - i.quadUv.x * i.quadUv.x);
    let a = clamp(streak * i.alpha * depthFade, 0.0, 1.0);
    if (a < 0.003) { discard; }
    return vec4f(i.colorHdr * premulScale, a);
  }

  if (mode == 6u) {
    // Soft circular snow flake
    let flake = pow(max(1.0 - r2, 0.0), softness);
    let a = clamp(flake * i.alpha * depthFade, 0.0, 1.0);
    if (a < 0.003) { discard; }
    return vec4f(i.colorHdr * premulScale, a);
  }

  // Glowing radial halo + hot core (sparks, fireflies, fountain, embers, dust, marineSnow)
  let halo = exp(-r2 * (3.6 + softness * 1.4));
  let core = exp(-r2 * 18.0);
  let col = i.colorHdr * (halo * 0.55 + core * 0.95) * premulScale;
  let a = clamp((halo * 0.75 + core * 0.55) * i.alpha * depthFade, 0.0, 1.0);
  if (a < 0.003) { discard; }
  return vec4f(col, a);
}
`)();

let nextParticleSysId = 1;

function normalizeVec3(v, fallback) {
  if (v === undefined || v === null) return [fallback[0], fallback[1], fallback[2]];
  if (typeof v === 'number') return [v, v, v];
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    return [Number(v[0] ?? fallback[0]), Number(v[1] ?? fallback[1]), Number(v[2] ?? fallback[2])];
  }
  if (typeof v === 'object') {
    return [Number(v.x ?? fallback[0]), Number(v.y ?? fallback[1]), Number(v.z ?? fallback[2])];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

function normalizeGravity(v, fallback) {
  if (v === undefined || v === null) return [fallback[0], fallback[1], fallback[2]];
  if (typeof v === 'number') return [0, v, 0];
  return normalizeVec3(v, fallback);
}

function normalizeFloorY(v, where = 'createParticleSystem options') {
  if (v === undefined || v === null) return null;
  const n = Number(v);
  if (!Number.isFinite(n)) throw new RangeError(`${where}: floorY needs a finite number or null, got ${formatBadValue(v)}.`);
  return n;
}

function seedInitialParticles(count, state, seed) {
  const nextRand = createPRNG(seed).next;
  const data = new Float32Array(count * PARTICLE_STRIDE_FLOATS);
  const { origin, spread, lifeMin, lifeMax, speedMin, speedMax, mode } = state;

  for (let i = 0; i < count; i++) {
    const theta = nextRand() * Math.PI * 2;
    const zCos = nextRand() * 2 - 1;
    const rH = Math.sqrt(Math.max(0, 1 - zCos * zCos));
    const rad = Math.cbrt(nextRand());
    const ux = rH * Math.cos(theta);
    const uy = zCos;
    const uz = rH * Math.sin(theta);

    let px = origin[0] + ux * spread[0] * rad;
    let py = origin[1] + uy * spread[1] * rad;
    let pz = origin[2] + uz * spread[2] * rad;

    const spd = speedMin + (speedMax - speedMin) * nextRand();
    let vx = 0, vy = 0, vz = 0;

    if (mode === 0) {
      const ny = Math.abs(uy) * 1.15 + 0.35;
      const l = Math.hypot(ux, ny, uz) || 1;
      vx = (ux / l) * spd; vy = (ny / l) * spd; vz = (uz / l) * spd;
    } else if (mode === 1) {
      vx = ux * spd; vy = uy * spd; vz = uz * spd;
    } else if (mode === 2) {
      const ang = nextRand() * 0.28;
      vx = Math.sin(ang) * Math.cos(theta) * spd;
      vy = Math.cos(ang) * spd;
      vz = Math.sin(ang) * Math.sin(theta) * spd;
    } else if (mode === 3) {
      const dx = ux * 0.55, dy = 0.85 + nextRand() * 0.5, dz = uz * 0.55;
      const l = Math.hypot(dx, dy, dz) || 1;
      vx = (dx / l) * spd; vy = (dy / l) * spd; vz = (dz / l) * spd;
    } else if (mode === 4) {
      const xOff = (nextRand() * 2 - 1) * spread[0];
      const zOff = Math.sin(xOff * 0.24) * spread[2] * 0.45 + (nextRand() * 2 - 1) * spread[2] * 0.35;
      const yOff = (nextRand() * 2 - 1) * spread[1];
      px = origin[0] + xOff; py = origin[1] + yOff; pz = origin[2] + zOff;
      vx = (nextRand() - 0.5) * spd * 0.6;
      vy = (0.35 + nextRand() * 0.65) * spd;
      vz = (nextRand() - 0.5) * spd * 0.4;
    } else if (mode === 5) {
      px = origin[0] + (nextRand() * 2 - 1) * spread[0];
      py = origin[1] + (nextRand() * 2 - 1) * spread[1];
      pz = origin[2] + (nextRand() * 2 - 1) * spread[2];
      vx = state.gravity[0] * 0.12 + (nextRand() - 0.5) * 0.45;
      vy = -spd;
      vz = state.gravity[2] * 0.12 + (nextRand() - 0.5) * 0.45;
    } else {
      px = origin[0] + (nextRand() * 2 - 1) * spread[0];
      py = origin[1] + (nextRand() * 2 - 1) * spread[1];
      pz = origin[2] + (nextRand() * 2 - 1) * spread[2];
      vx = (nextRand() - 0.5) * 0.45;
      vy = -spd;
      vz = (nextRand() - 0.5) * 0.45;
    }

    const maxLife = lifeMin + (lifeMax - lifeMin) * nextRand();
    const remLife = maxLife * (0.05 + 0.95 * nextRand());
    const age = maxLife - remLife;
    const preStep = Math.min(age, 0.35);
    px += vx * preStep + 0.5 * state.gravity[0] * preStep * preStep;
    py += vy * preStep + 0.5 * state.gravity[1] * preStep * preStep;
    pz += vz * preStep + 0.5 * state.gravity[2] * preStep * preStep;

    const o = i * PARTICLE_STRIDE_FLOATS;
    data[o + 0] = px;
    data[o + 1] = py;
    data[o + 2] = pz;
    data[o + 3] = remLife;
    data[o + 4] = vx;
    data[o + 5] = vy;
    data[o + 6] = vz;
    data[o + 7] = maxLife;
  }
  return data;
}

function extractFxFrustumPlanes(vp, out, reversedZ = false) {
  const wp = (i, a, b, c, d) => {
    const iv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out[o] = a * iv; out[o + 1] = b * iv; out[o + 2] = c * iv; out[o + 3] = d * iv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  if (reversedZ) wp(4, vp[2], vp[6], vp[10], vp[14]);
  else wp(4, vp[3] + vp[2], vp[7] + vp[6], vp[11] + vp[10], vp[15] + vp[14]);
  wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
  return out;
}

function computeParticleBoundsRadius(state) {
  if (Number.isFinite(state.boundsRadius) && state.boundsRadius > 0) return state.boundsRadius;
  const spreadR = Math.hypot(state.spread[0], state.spread[1], state.spread[2]);
  const drag = Math.max(0, state.drag);
  const life = Math.max(0.06, state.lifeMax);
  const tEff = drag > 1e-3 ? (1 - Math.exp(-drag * life)) / drag : life;
  const velTravel = Math.max(Math.abs(state.speedMin), Math.abs(state.speedMax)) * tEff;
  const gravMag = Math.hypot(state.gravity[0], state.gravity[1], state.gravity[2]);
  const gravTravel = Math.min(0.5 * gravMag * life * life, drag > 1e-3 ? (gravMag / drag) * life : Infinity);
  const curlTravel = Math.abs(state.curlStrength) * 0.5 * tEff;
  const quadPad = state.size * (1 + Math.max(0, state.growOverLife)) * Math.max(1, state.stretch) * 2;
  return Math.max(0.25, spreadR + velTravel + gravTravel + curlTravel + quadPad);
}

function checkWebGPUSupport(v) {
  return Boolean(
    v &&
    typeof v.addComputePass === 'function' &&
    typeof v.addRenderPass === 'function' &&
    (v.backend === undefined || v.backend === 'webgpu') &&
    typeof GPUShaderStage !== 'undefined' &&
    typeof GPUBufferUsage !== 'undefined',
  );
}

/**
 * Create a high-level ergonomic GPU particle system wired into `viewer.addComputePass` + `viewer.addRenderPass`.
 * WebGPU-only; on WebGL 2 or Software fallback backends, logs a one-time warning and returns a handle with `supported: false`.
 *
 * @param {object|null} viewer Mounted Gelatin viewer (or WebGpuCinemaRenderer).
 * @param {object} [opts]
 */
export function createParticleSystem(viewer, opts = {}) {
  const safeOpts = opts && typeof opts === 'object' ? opts : {};
  const sysId = safeOpts.id ?? `fx_particles_${nextParticleSysId++}`;
  const computeId = `${sysId}_compute`;
  const renderId = `${sysId}_render`;

  let count = 8192;
  if (safeOpts.count !== undefined) {
    const rawCount = Number(safeOpts.count);
    if (!Number.isFinite(rawCount)) {
      throw new RangeError(`createParticleSystem options: count needs a finite number from 64 to 1000000, got ${formatBadValue(safeOpts.count)}.`);
    }
    const floored = Math.floor(rawCount);
    count = Math.max(64, Math.min(1_000_000, floored));
    if (floored !== count) {
      warnOnce(`createParticleSystem options: count ${floored} is outside 64..1000000; ${count} is used.`);
    }
  }
  const seed = seedToU32(safeOpts.seed ?? nextParticleSysId * 1337);

  const state = { paused: false, floorY: null, frustumCull: true, boundsRadius: null };
  const change = (patch, rules, where) => {
    const o = readOptions(patch, rules, where);
    // Validate all throwing fields before mutating any state so throwing calls leave state untouched.
    if (o.preset !== undefined) validatePresetName(o.preset, where);
    if (o.blend !== undefined) validateBlendMode(o.blend, where);
    const hasFloorPatch = patch && typeof patch === 'object' && patch.floorY !== undefined;
    const nextFloorY = hasFloorPatch ? normalizeFloorY(patch.floorY, where) : undefined;
    if (hasFloorPatch) state.floorY = nextFloorY;
    if (o.preset !== undefined) {
      // The place stays: a preset says how particles look and move.
      const { origin: _origin, ...look } = structuredClone(PARTICLE_PRESETS[o.preset]);
      Object.assign(state, look, { preset: o.preset });
    }
    for (const key of ['origin', 'spread']) if (o[key] !== undefined) o[key] = normalizeVec3(o[key], state[key]);
    if (o.gravity !== undefined) o.gravity = normalizeGravity(o.gravity, state.gravity);
    for (const key of ['colorStart', 'colorEnd']) if (o[key] !== undefined) o[key] = parseColorLinear(o[key], state[key], `${where} ${key}`);
    for (const key of Object.keys(SETTINGS)) {
      if (o[key] === undefined || key === 'preset' || key === 'depthFade' || key === 'depthFadeDistance') continue;
      state[key] = o[key];
    }
    if (o.depthFade !== undefined) {
      if (typeof o.depthFade === 'number') {
        state.depthFade = o.depthFade > 0;
        if (o.depthFade > 0) state.depthFadeDistance = o.depthFade;
      } else {
        state.depthFade = o.depthFade;
      }
    }
    if (o.depthFadeDistance !== undefined) {
      state.depthFadeDistance = o.depthFadeDistance;
      if (o.depthFade === undefined) state.depthFade = true;
    }
    if (state.lifeMax < state.lifeMin) {
      if (o.lifeMax !== undefined) warnOnce(`${where}: lifeMax ${o.lifeMax} is below lifeMin ${state.lifeMin}; ${state.lifeMin + 0.1} is used.`);
      state.lifeMax = state.lifeMin + 0.1;
    }
  };
  const preset = validatePresetName(safeOpts.preset, 'createParticleSystem options');
  state.origin = [...PARTICLE_PRESETS[preset].origin];
  change(opts && typeof opts === 'object' ? { ...opts, preset } : opts, CREATE_SETTINGS, 'createParticleSystem options');

  let activeViewer = viewer ?? null;
  let pendingBurst = 0;
  let burstFlag = false;
  let disposed = false;
  let attached = false;
  let supported = checkWebGPUSupport(activeViewer);
  let rendererRef = null;
  let depthResolveRequested = false;
  let sharedParticleBuf = null;
  let sharedAliveIndicesBuf = null;
  let sharedIndirectBuf = null;
  let lastCulled = false;
  let culledFrames = 0;
  let drawnFrames = 0;
  const frustumScratch = new Float32Array(24);

  /** Take passes off the renderer that got them, which need not be the one that a viewer draws with now. */
  const detach = (...ids) => {
    for (const id of ids) (rendererRef ?? activeViewer)?.removeCustomPass?.(id);
  };
  const releaseDepthResolve = () => {
    if (depthResolveRequested) {
      depthResolveRequested = false;
      rendererRef?.requestDepthResolve?.(false);
    }
  };
  const sayUnsupported = () => warnOnce(`createParticleSystem needs WebGPU, and this viewer draws with ${activeViewer.backend ?? 'something else'}. Nothing is drawn (supported: false).`);

  const simStage = new Float32Array(24);    // 96 bytes
  const renderStage = new Float32Array(20); // 80 bytes

  function buildRenderPassDesc() {
    return {
      id: renderId,
      stage: 'transparent',
      includeFrameBindGroup: true,
      blend: state.blend,
      depthWrite: false,
      depthCompare: 'greater-equal',
      cullMode: 'none',
      wgsl: PARTICLE_RENDER_WGSL,
      vertexEntry: 'vs_fx_particles',
      fragmentEntry: 'fs_fx_particles',
      bindGroupLayoutEntries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d' } },
      ],
      createResources({ device, bindGroupLayout, renderer }) {
        if (!rendererRef && renderer) rendererRef = renderer;
        if (rendererRef && !depthResolveRequested && typeof rendererRef.requestDepthResolve === 'function') {
          rendererRef.requestDepthResolve(true);
          depthResolveRequested = true;
        }
        const renderUniformBuf = device.createBuffer({
          label: `${sysId}.uniform.render`,
          size: renderStage.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const texUsage = typeof GPUTextureUsage !== 'undefined'
          ? (GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT)
          : (4 | 16);
        const fallbackDepthTex = device.createTexture({
          label: `${sysId}.tex.fallbackDepth`,
          size: [1, 1, 1],
          format: 'depth32float',
          usage: texUsage,
        });
        const fallbackDepthView = fallbackDepthTex.createView();
        const makeBindGroup = (depthView) => device.createBindGroup({
          label: `${sysId}.bg.render`,
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: sharedParticleBuf } },
            { binding: 1, resource: { buffer: renderUniformBuf } },
            { binding: 2, resource: { buffer: sharedAliveIndicesBuf } },
            { binding: 3, resource: depthView ?? fallbackDepthView },
          ],
        });
        const initialDepthView = state.depthFade ? (renderer?.getResolvedDepthView?.() ?? null) : null;
        const bindGroup = makeBindGroup(initialDepthView);
        return {
          renderUniformBuf,
          fallbackDepthTex,
          fallbackDepthView,
          makeBindGroup,
          boundDepthView: initialDepthView,
          bindGroup,
          buffers: [renderUniformBuf], // particle/alive/indirect buffers owned & destroyed by compute pass
          textures: [fallbackDepthTex],
        };
      },
      updateUniforms({ queue, time, renderer, resources }) {
        if (disposed || !resources?.renderUniformBuf) return;
        const curDepthView = state.depthFade ? ((renderer ?? rendererRef)?.getResolvedDepthView?.() ?? null) : null;
        if (curDepthView !== resources.boundDepthView) {
          resources.boundDepthView = curDepthView;
          resources.bindGroup = resources.makeBindGroup(curDepthView);
        }

        renderStage[0] = state.colorStart[0];
        renderStage[1] = state.colorStart[1];
        renderStage[2] = state.colorStart[2];
        renderStage[3] = state.size;

        renderStage[4] = state.colorEnd[0];
        renderStage[5] = state.colorEnd[1];
        renderStage[6] = state.colorEnd[2];
        renderStage[7] = state.hdrGain;

        renderStage[8] = state.stretch;
        renderStage[9] = state.softness;
        renderStage[10] = state.mode;
        renderStage[11] = time;

        renderStage[12] = state.opacity;
        renderStage[13] = state.growOverLife;
        renderStage[14] = state.twinkle;
        renderStage[15] = state.blend === 'additive' ? 1.0 : (state.blend === 'premultiplied' ? 2.0 : 0.0);

        renderStage[16] = state.depthFade ? state.depthFadeDistance : 0.0;
        renderStage[17] = (state.depthFade && resources.boundDepthView) ? 1.0 : 0.0;
        renderStage[18] = state.nearFadeStart ?? 0.0;
        renderStage[19] = state.nearFadeEnd ?? 0.0;

        queue.writeBuffer(resources.renderUniformBuf, 0, renderStage);
      },
      draw(pass, ctx) {
        const resources = ctx?.resources;
        if (disposed || !resources?.bindGroup) return;
        // Conservative bounding-sphere frustum culling (22.05, 22.06): skip GPU draw when emitter bounds are off-screen.
        if (state.frustumCull !== false) {
          let planes = ctx?.frustumPlanes;
          if (!(planes?.length >= 24) && ctx?.camera) {
            const vp = ctx.camera.viewProjReversedZ ?? ctx.camera.viewProjGL;
            if (vp?.length === 16) planes = extractFxFrustumPlanes(vp, frustumScratch, Boolean(ctx.camera.viewProjReversedZ));
          }
          if (planes?.length >= 24) {
            const r = computeParticleBoundsRadius(state);
            const cx = state.origin[0], cy = state.origin[1], cz = state.origin[2];
            for (let i = 0; i < 24; i += 4) {
              if (planes[i] * cx + planes[i + 1] * cy + planes[i + 2] * cz + planes[i + 3] < -r) {
                culledFrames++;
                lastCulled = true;
                return;
              }
            }
          }
        }
        drawnFrames++;
        lastCulled = false;
        pass.setBindGroup(1, resources.bindGroup);
        if (typeof pass.drawIndirect === 'function' && sharedIndirectBuf) {
          pass.drawIndirect(sharedIndirectBuf, 0);
        } else {
          pass.draw(6, count, 0, 0);
        }
      },
    };
  }

  function rebuildRenderPass() {
    if (!attached || disposed || !activeViewer || typeof activeViewer.addRenderPass !== 'function') return;
    detach(renderId);
    const entry = activeViewer.addRenderPass(buildRenderPassDesc());
    if (!entry) attached = false;
  }

  function attach(targetViewer) {
    if (disposed) return false;
    if (targetViewer !== undefined) {
      if (attached && targetViewer !== activeViewer) {
        releaseDepthResolve();
        detach(renderId, computeId);
        attached = false;
        sharedParticleBuf = null;
        sharedAliveIndicesBuf = null;
        sharedIndirectBuf = null;
        rendererRef = null;
      }
      activeViewer = targetViewer ?? null;
    }
    if (attached) return true;
    supported = checkWebGPUSupport(activeViewer);
    if (!supported) {
      if (activeViewer) sayUnsupported();
      return false;
    }

    const computeEntry = activeViewer.addComputePass({
      id: computeId,
      wgsl: PARTICLE_COMPUTE_WGSL,
      entryPoint: 'cs_fx_particles',
      bindGroupLayoutEntries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
      workgroups: [Math.ceil(count / 64), 1, 1],
      createResources({ device, queue, bindGroupLayout, renderer }) {
        rendererRef = renderer ?? null;
        const initData = seedInitialParticles(count, state, seed);
        const particleBuf = device.createBuffer({
          label: `${sysId}.storage.particles`,
          size: initData.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        queue.writeBuffer(particleBuf, 0, initData);
        sharedParticleBuf = particleBuf;

        const initAlive = new Uint32Array(count);
        for (let i = 0; i < count; i++) initAlive[i] = i;
        const aliveIndicesBuf = device.createBuffer({
          label: `${sysId}.storage.aliveIndices`,
          size: initAlive.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        queue.writeBuffer(aliveIndicesBuf, 0, initAlive);
        sharedAliveIndicesBuf = aliveIndicesBuf;

        const indirectUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | (GPUBufferUsage.INDIRECT ?? 256);
        const indirectBuf = device.createBuffer({
          label: `${sysId}.indirect.draw`,
          size: 16,
          usage: indirectUsage,
        });
        queue.writeBuffer(indirectBuf, 0, new Uint32Array([6, count, 0, 0]));
        sharedIndirectBuf = indirectBuf;

        const indirectResetBuf = device.createBuffer({
          label: `${sysId}.indirect.reset`,
          size: 16,
          usage: (GPUBufferUsage.COPY_SRC ?? 4) | GPUBufferUsage.COPY_DST,
        });
        queue.writeBuffer(indirectResetBuf, 0, new Uint32Array([6, 0, 0, 0]));

        const simUniformBuf = device.createBuffer({
          label: `${sysId}.uniform.sim`,
          size: simStage.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const bindGroup = device.createBindGroup({
          label: `${sysId}.bg.compute`,
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: simUniformBuf } },
            { binding: 1, resource: { buffer: particleBuf } },
            { binding: 2, resource: { buffer: aliveIndicesBuf } },
            { binding: 3, resource: { buffer: indirectBuf } },
          ],
        });

        return {
          particleBuf,
          aliveIndicesBuf,
          indirectBuf,
          indirectResetBuf,
          simUniformBuf,
          bindGroup,
          buffers: [particleBuf, aliveIndicesBuf, indirectBuf, indirectResetBuf, simUniformBuf],
        };
      },
      beforeDispatch({ encoder, resources }) {
        if (disposed || !encoder || !resources?.indirectBuf || !resources?.indirectResetBuf) return;
        encoder.copyBufferToBuffer(resources.indirectResetBuf, 0, resources.indirectBuf, 0, 16);
      },
      updateUniforms({ queue, time, dt, resources }) {
        if (disposed || !resources?.simUniformBuf) return;
        const activeBurst = state.paused ? 0.0 : pendingBurst;
        const doBurstReset = !state.paused && burstFlag ? 1.0 : 0.0;
        if (!state.paused) {
          burstFlag = false;
          pendingBurst = Math.max(0, pendingBurst - dt * 2.5);
        }

        const hasFloor = state.floorY !== null && Number.isFinite(state.floorY);

        simStage[0] = time;
        simStage[1] = dt;
        simStage[2] = activeBurst;
        simStage[3] = count;

        simStage[4] = state.origin[0];
        simStage[5] = state.origin[1];
        simStage[6] = state.origin[2];
        simStage[7] = state.spread[0];

        simStage[8] = state.spread[1];
        simStage[9] = state.spread[2];
        simStage[10] = state.lifeMin;
        simStage[11] = state.lifeMax;

        simStage[12] = state.gravity[0];
        simStage[13] = state.gravity[1];
        simStage[14] = state.gravity[2];
        simStage[15] = state.drag;

        simStage[16] = state.curlStrength;
        simStage[17] = state.speedMin;
        simStage[18] = state.speedMax;
        simStage[19] = state.mode;

        simStage[20] = doBurstReset;
        simStage[21] = seed & 0xffff;
        simStage[22] = (state.paused ? 1 : 0) | (hasFloor ? 2 : 0);
        simStage[23] = hasFloor ? state.floorY : 0.0;

        queue.writeBuffer(resources.simUniformBuf, 0, simStage);
      },
    });

    const renderEntry = computeEntry ? activeViewer.addRenderPass(buildRenderPassDesc()) : null;
    attached = Boolean(computeEntry && renderEntry);
    if (!attached) {
      supported = false;
      releaseDepthResolve();
      if (computeEntry) detach(computeId);
      sharedParticleBuf = null;
      sharedAliveIndicesBuf = null;
      sharedIndirectBuf = null;
      sayUnsupported();
    }
    return attached;
  }

  if (safeOpts.autoAttach !== false && supported) attach();
  else if (activeViewer && !supported) sayUnsupported();

  function setOrigin(pos) {
    if (!disposed) change({ origin: pos }, SETTINGS, 'setOrigin (particles)');
    return [...state.origin];
  }

  function burst(strength = 1.0) {
    if (disposed) return 0;
    if (!(Number.isFinite(strength) && strength > 0)) {
      warnOnce(`burst (particles): strength needs a number above 0, got ${formatBadValue(strength)}. Nothing bursts.`);
      return pendingBurst;
    }
    pendingBurst = Math.max(pendingBurst, strength);
    burstFlag = true;
    return pendingBurst;
  }

  function updateOptions(patch = {}) {
    if (disposed) return;
    const { blend } = state;
    change(patch, SETTINGS, 'updateOptions (particles)');
    if (attached && state.blend !== blend) rebuildRenderPass();
  }

  function pause() { state.paused = true; }
  function resume() { state.paused = false; }

  function dispose() {
    if (disposed) return;
    disposed = true;
    attached = false;
    releaseDepthResolve();
    detach(renderId, computeId);
    sharedParticleBuf = null;
    sharedAliveIndicesBuf = null;
    sharedIndirectBuf = null;
    rendererRef = null;
  }

  return {
    id: sysId,
    computePassId: computeId,
    renderPassId: renderId,
    count,
    get preset() { return state.preset; },
    get blend() { return state.blend; },
    get supported() { return supported; },
    get active() { return attached && !disposed; },
    get disposed() { return disposed; },
    wgsl: {
      compute: PARTICLE_COMPUTE_WGSL,
      render: PARTICLE_RENDER_WGSL,
    },
    attach,
    setOrigin,
    burst,
    updateOptions,
    pause,
    resume,
    getState: () => ({
      id: sysId, ...structuredClone(state), count, supported, attached, disposed, pendingBurst,
      culled: lastCulled, culledFrames, drawnFrames, effectiveBoundsRadius: computeParticleBoundsRadius(state),
    }),
    dispose,
  };
}

// ============================================================================
// 2. Thin 3D HRTF Spatial Audio Manager (`createSpatialAudio`)
// ============================================================================

const AUDIO_SMOOTH_TAU = 0.015;
const DEFAULT_MAX_HRTF_PANNERS = 24;
const OCCLUSION_MIN_HZ = 450;
const OCCLUSION_MAX_HZ = 20000;
const SPEED_OF_SOUND = 343.0;
const LN_1000 = 6.907755278982137;

function formatBadValue(v) {
  if (typeof v === 'string') return `"${v}"`;
  if (Array.isArray(v) || ArrayBuffer.isView(v)) return `[${Array.from(v).slice(0, 4).join(', ')}]`;
  return v && typeof v === 'object' ? 'an object' : String(v);
}

function isFiniteTriple(v) {
  return Boolean(
    v &&
    typeof v === 'object' &&
    v.length >= 3 &&
    Number.isFinite(v[0]) &&
    Number.isFinite(v[1]) &&
    Number.isFinite(v[2]),
  );
}

function isPositiveTriple(v) {
  return isFiniteTriple(v) && v[0] > 0 && v[1] > 0 && v[2] > 0;
}

function isValidDirection(v) {
  return isFiniteTriple(v) && Math.hypot(v[0], v[1], v[2]) > 0;
}

function setAudioParam(param, value, now, immediate = false, timeConstant = AUDIO_SMOOTH_TAU) {
  if (!param) return;
  if (!immediate && typeof param.setTargetAtTime === 'function') {
    param.setTargetAtTime(value, now, timeConstant);
  } else if (typeof param.setValueAtTime === 'function') {
    param.setValueAtTime(value, now);
  } else if ('value' in param) {
    param.value = value;
  }
}

function getOutputLatency(ac) {
  if (!ac) return 0;
  const ol = ac.outputLatency;
  return Number.isFinite(ol) && ol > 0 ? ol : 0;
}

function occlusionToFrequency(amount) {
  const a = Math.max(0, Math.min(1, amount));
  return OCCLUSION_MAX_HZ * Math.pow(OCCLUSION_MIN_HZ / OCCLUSION_MAX_HZ, a);
}

function clampBandAlpha(a) {
  return Math.max(0.01, Math.min(0.999, a));
}

function clampRt60(t) {
  return Math.max(0.05, Math.min(8.0, t));
}

function isBandTriplet(v, min, max, strictMin = false) {
  const ok = (n) => typeof n === 'number' && Number.isFinite(n) && (strictMin ? n > min : n >= min) && n <= max;
  if (ok(v)) return true;
  if (Array.isArray(v) || ArrayBuffer.isView(v)) return v.length >= 3 && ok(v[0]) && ok(v[1]) && ok(v[2]);
  if (v && typeof v === 'object') return ok(v.low) && ok(v.mid) && ok(v.high);
  return false;
}

function normalizeAbsorptionBands(v) {
  if (typeof v === 'number') {
    return [clampBandAlpha(v * 0.85), clampBandAlpha(v), clampBandAlpha(v * 1.25 + 0.02)];
  }
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    return [clampBandAlpha(v[0]), clampBandAlpha(v[1]), clampBandAlpha(v[2])];
  }
  return [clampBandAlpha(v.low), clampBandAlpha(v.mid), clampBandAlpha(v.high)];
}

function normalizeRt60Override(v) {
  if (typeof v === 'number') {
    return [clampRt60(v * 1.15), clampRt60(v), clampRt60(v * 0.72)];
  }
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    return [clampRt60(v[0]), clampRt60(v[1]), clampRt60(v[2])];
  }
  return [clampRt60(v.low), clampRt60(v.mid), clampRt60(v.high)];
}

function computeRoomAcoustics(dimensions, absorptionBands, formula, rt60Override) {
  const w = dimensions[0];
  const h = dimensions[1];
  const d = dimensions[2];
  const volume = w * h * d;
  const surfaceArea = 2 * (w * h + w * d + h * d);
  let bands;
  if (rt60Override !== undefined) {
    bands = normalizeRt60Override(rt60Override);
  } else {
    bands = absorptionBands.map((alpha) => {
      const denom = formula === 'sabine'
        ? surfaceArea * alpha
        : -surfaceArea * Math.log(1 - alpha);
      return clampRt60((0.161 * volume) / Math.max(1e-6, denom));
    });
  }
  return {
    volume,
    surfaceArea,
    rt60: bands[1],
    rt60Bands: { low: bands[0], mid: bands[1], high: bands[2] },
  };
}

function synthesizeRoomIR(ac, room) {
  const sr = Number.isFinite(ac.sampleRate) && ac.sampleRate > 0 ? Math.round(ac.sampleRate) : 48000;
  const { low: rtLow, mid: rtMid, high: rtHigh } = room.rt60Bands;
  const maxRt60 = Math.max(rtLow, rtMid, rtHigh);
  const durationSec = Math.min(8.0, Math.max(0.12, maxRt60 * 1.15));
  const length = Math.max(64, Math.round(durationSec * sr));
  const buffer = ac.createBuffer(2, length, sr);
  const ch0 = buffer.getChannelData(0);
  const ch1 = buffer.getChannelData(1);

  const [W, H, D] = room.dimensions;

  // 1. Deterministic first-order (+ floor/ceiling secondary) early reflections via Image Source Method
  if (room.earlyReflections > 0) {
    const sx = 0.37 * W, sy = 0.45 * H, sz = 0.34 * D;
    const lx = 0.63 * W, ly = 0.52 * H, lz = 0.66 * D;
    const dDirect = Math.hypot(lx - sx, ly - sy, lz - sz);
    const baseRefl = Math.sqrt(Math.max(0.01, 1 - room.absorption[1]));
    const images = [
      [-sx, sy, sz, 0.88, 0.36, 1, 1],
      [2 * W - sx, sy, sz, 0.36, 0.88, 1, -1],
      [sx, -sy, sz, 0.72, 0.72, 1, 1],
      [sx, 2 * H - sy, sz, 0.70, 0.70, 1, -1],
      [sx, sy, -sz, 0.76, 0.64, 1, 1],
      [sx, sy, 2 * D - sz, 0.64, 0.76, 1, -1],
      [-sx, -sy, sz, 0.82, 0.42, 2, -1],
      [2 * W - sx, -sy, sz, 0.42, 0.82, 2, 1],
      [-sx, sy, -sz, 0.80, 0.44, 2, 1],
      [2 * W - sx, sy, 2 * D - sz, 0.44, 0.80, 2, -1],
    ];
    for (let k = 0; k < images.length; k++) {
      const [ix, iy, iz, panL, panR, order, sign] = images[k];
      const dist = Math.hypot(ix - lx, iy - ly, iz - lz);
      const delaySec = Math.max(0.002, (dist - dDirect * 0.5) / SPEED_OF_SOUND);
      const idx = Math.round(delaySec * sr);
      if (idx < 1 || idx >= length - 1) continue;
      const refl = order === 1 ? baseRefl : baseRefl * baseRefl;
      const amp = sign * room.earlyReflections * refl / Math.max(1.0, dist * 0.45);
      const aL = amp * panL;
      const aR = amp * panR;
      ch0[idx - 1] += aL * 0.25;
      ch0[idx] += aL;
      ch0[idx + 1] += aL * 0.25;
      ch1[idx - 1] += aR * 0.25;
      ch1[idx] += aR;
      ch1[idx + 1] += aR * 0.25;
    }
  }

  // 2. Deterministic 3-band Sabine/Eyring diffuse late reverb tail
  const gLow = 1 - Math.exp((-2 * Math.PI * 350) / sr);
  const gHigh = 1 - Math.exp((-2 * Math.PI * 2500) / sr);
  const decayL = Math.exp(-LN_1000 / Math.max(1, rtLow * sr));
  const decayM = Math.exp(-LN_1000 / Math.max(1, rtMid * sr));
  const decayH = Math.exp(-LN_1000 / Math.max(1, rtHigh * sr));

  const mfp = (4 * room.volume) / Math.max(1e-4, room.surfaceArea);
  const fadeSamples = Math.min(length, Math.max(16, Math.round(Math.min(0.025, mfp / SPEED_OF_SOUND) * sr)));
  const invFade = 1 / fadeSamples;

  let s0 = (room.seed ^ 0x9e3779b9) >>> 0;
  let s1 = (room.seed ^ 0x85ebca6b) >>> 0;
  if (s0 === 0) s0 = 0x6d2b79f5;
  if (s1 === 0) s1 = 0x1b873593;

  let envL = 1.0, envM = 1.0, envH = 1.0;
  let lp1L = 0, lp2L = 0, lp1R = 0, lp2R = 0;
  let sumSq = 0;
  let peak = 0;

  for (let i = 0; i < length; i++) {
    // Fast deterministic xorshift32 pair (zero allocation, bit-exact across runs)
    s0 ^= s0 << 13; s0 ^= s0 >>> 17; s0 ^= s0 << 5;
    const n0a = (s0 >>> 0) * (1 / 4294967296);
    s0 ^= s0 << 13; s0 ^= s0 >>> 17; s0 ^= s0 << 5;
    const n0b = (s0 >>> 0) * (1 / 4294967296);
    const xL = (n0a + n0b) - 1.0;

    s1 ^= s1 << 13; s1 ^= s1 >>> 17; s1 ^= s1 << 5;
    const n1a = (s1 >>> 0) * (1 / 4294967296);
    s1 ^= s1 << 13; s1 ^= s1 >>> 17; s1 ^= s1 << 5;
    const n1b = (s1 >>> 0) * (1 / 4294967296);
    const xR = (n1a + n1b) - 1.0;

    lp1L += gLow * (xL - lp1L);
    lp2L += gHigh * (xL - lp2L);
    const lowL = lp1L;
    const midL = lp2L - lp1L;
    const highL = xL - lp2L;

    lp1R += gLow * (xR - lp1R);
    lp2R += gHigh * (xR - lp2R);
    const lowR = lp1R;
    const midR = lp2R - lp1R;
    const highR = xR - lp2R;

    const onset = i < fadeSamples ? i * invFade : 1.0;
    const tailL = (lowL * envL + midL * envM + highL * envH) * onset * 0.45;
    const tailR = (lowR * envL + midR * envM + highR * envH) * onset * 0.45;

    const vL = ch0[i] + tailL;
    const vR = ch1[i] + tailR;
    ch0[i] = vL;
    ch1[i] = vR;

    sumSq += vL * vL + vR * vR;
    const absMax = Math.max(Math.abs(vL), Math.abs(vR));
    if (absMax > peak) peak = absMax;

    envL *= decayL;
    envM *= decayM;
    envH *= decayH;
  }

  // Energy-normalized gain so room IR stays consistent across small & large rooms without clipping
  const targetEnergy = sr * 0.12;
  const rmsScale = sumSq > 1e-8 ? Math.min(1.0, Math.sqrt(targetEnergy / sumSq)) : 1.0;
  const peakScale = peak > 0.95 ? 0.95 / peak : 1.0;
  const norm = Math.min(rmsScale, peakScale);
  if (norm < 0.9999) {
    for (let i = 0; i < length; i++) {
      ch0[i] *= norm;
      ch1[i] *= norm;
    }
  }
  return buffer;
}

/** Stop or unplug a node, whatever state it is in. */
function quietly(node, ...calls) {
  for (const call of calls) try { node?.[call](); } catch { /* it never started, has ended, or is unplugged: nothing is left to do */ }
}

const PANNING = /* @__PURE__ */ (() => oneOf(['HRTF', 'equalpower']))();
const POSITIVE_TRIPLE = /* @__PURE__ */ Object.freeze([isPositiveTriple, 'three positive numbers']);
const ABSORPTION_RULE = /* @__PURE__ */ Object.freeze([
  (v) => isBandTriplet(v, 0, 1, true),
  'a number in (0, 1] or three low/mid/high bands in (0, 1]',
]);
const RT60_RULE = /* @__PURE__ */ Object.freeze([
  (v) => isBandTriplet(v, 0.05, 8, false),
  'a number from 0.05 to 8 or three low/mid/high bands from 0.05 to 8',
]);
const EARLY_REF_RULE = /* @__PURE__ */ Object.freeze([
  (v) => typeof v === 'boolean' || (typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1),
  'a boolean or a number from 0 to 1',
]);
const AUDIO_SETTINGS = /* @__PURE__ */ (() => ({
  audioContext: ANYTHING,
  masterGain: numberFrom(0),
  panningModel: PANNING,
  maxHrtfPanners: numberFrom(0),
  room: ANYTHING,
  onError: ANYTHING,
}))();
const ROOM_SETTINGS = /* @__PURE__ */ (() => ({
  enabled: [(v) => typeof v === 'boolean', 'a boolean'],
  dimensions: POSITIVE_TRIPLE,
  absorption: ABSORPTION_RULE,
  wetGain: numberFrom(0, 2),
  rt60: RT60_RULE,
  earlyReflections: EARLY_REF_RULE,
  formula: oneOf(['eyring', 'sabine']),
  seed: ANYTHING,
}))();
const EMITTER_SETTINGS = /* @__PURE__ */ (() => ({
  pos: TRIPLE,
  orientation: DIRECTION,
  refDistance: numberFrom(0.01),
  maxDistance: numberFrom(0.01),
  rolloffFactor: numberFrom(0),
  distanceModel: oneOf(['linear', 'inverse', 'exponential']),
  panningModel: PANNING,
  coneInnerAngle: numberFrom(0, 360),
  coneOuterAngle: numberFrom(0, 360),
  coneOuterGain: numberFrom(0, 1),
  gain: numberFrom(0),
  occlusion: numberFrom(0, 1),
  reverbSend: numberFrom(0, 2),
}))();
const TONE_SETTINGS = /* @__PURE__ */ (() => ({
  id: ANYTHING,
  pos: TRIPLE,
  frequency: numberFrom(0),
  detune: numberFrom(),
  type: oneOf(['sine', 'square', 'sawtooth', 'triangle']),
  duration: numberFrom(0.02),
  attack: numberFrom(0),
  release: numberFrom(0),
  gain: numberFrom(0),
  when: numberFrom(0),
  syncOutputLatency: ANYTHING,
}))();
const BUFFER_SETTINGS = /* @__PURE__ */ (() => ({
  loop: ANYTHING,
  playbackRate: numberFrom(0.05),
  gain: numberFrom(0),
  offset: numberFrom(0),
  duration: numberFrom(0.001),
  when: numberFrom(0),
  syncOutputLatency: ANYTHING,
}))();

function safeNormalizeVec3(v, fallback) {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len <= 1e-8) return [fallback[0], fallback[1], fallback[2]];
  return [v[0] / len, v[1] / len, v[2] / len];
}

/**
 * Create a lightweight Web Audio API 3D HRTF `PannerNode` spatial audio manager.
 * Completely safe and no-op virtualized in headless / Node environments without `AudioContext`.
 *
 * @param {object} [opts]
 * @param {AudioContext} [opts.audioContext] Optional existing AudioContext to reuse.
 * @param {number} [opts.masterGain=0.85] Initial master output gain [0..1].
 * @param {'HRTF'|'equalpower'} [opts.panningModel='HRTF']
 * @param {number} [opts.maxHrtfPanners=24] Maximum simultaneous HRTF PannerNodes before equalpower LOD fallback.
 * @param {object|null} [opts.room] Optional initial Sabine/Eyring room acoustics config.
 * @param {(err: Error) => void} [opts.onError] Optional callback for AudioContext resume/suspend errors.
 */
export function createSpatialAudio(opts = {}) {
  const parsed = readOptions(opts, AUDIO_SETTINGS, 'createSpatialAudio options');
  const { audioContext, masterGain = 0.85, panningModel: defaultPanningModel = 'HRTF' } = parsed;
  const maxHrtfPanners = parsed.maxHrtfPanners !== undefined ? Math.floor(parsed.maxHrtfPanners) : DEFAULT_MAX_HRTF_PANNERS;
  const onError = typeof parsed.onError === 'function' ? parsed.onError : null;
  if (parsed.onError !== undefined && typeof parsed.onError !== 'function') {
    warnOnce(`createSpatialAudio options: onError needs a function, got ${formatBadValue(parsed.onError)}. This is ignored.`);
  }

  let ctx = audioContext ?? null;
  let ownsContext = !ctx;
  let masterGainNode = null;
  let masterGainValue = masterGain;
  let reverbInputNode = null;
  let reverbConvolverNode = null;
  let reverbWetGainNode = null;
  let lastError = null;
  let nextEmitterSerial = 1;
  let disposed = false;

  const emitters = new Map();
  const activeSources = new Set();
  const hrtfScratch = [];
  const occOriginScratch = [0, 0, 0];
  const occDirScratch = [0, 0, 0];

  const listenerState = {
    pos: [0, 0, 0],
    forward: [0, 0, -1],
    up: [0, 1, 0],
  };
  const listenerSnapshot = {
    pos: [0, 0, 0],
    forward: [0, 0, -1],
    up: [0, 1, 0],
  };

  const defaultDims = [8, 3.2, 10];
  const defaultAbs = normalizeAbsorptionBands(0.25);
  const defaultAcoustics = computeRoomAcoustics(defaultDims, defaultAbs, 'eyring', undefined);
  const roomState = {
    enabled: false,
    formula: 'eyring',
    dimensions: defaultDims,
    volume: defaultAcoustics.volume,
    surfaceArea: defaultAcoustics.surfaceArea,
    absorption: defaultAbs,
    rt60: defaultAcoustics.rt60,
    rt60Bands: defaultAcoustics.rt60Bands,
    wetGain: 0.25,
    earlyReflections: 0.65,
    seed: 0x524f4f4d,
    active: false,
    irLength: 0,
    sampleRate: 0,
  };

  function reportAudioError(action, err) {
    const e = err instanceof Error ? err : new Error(String(err));
    lastError = e;
    if (onError) {
      onError(e);
    } else {
      warnOnce(`createSpatialAudio: AudioContext.${action}() failed (${e.message}).`);
    }
    return e;
  }

  function getAudioContextCtor() {
    if (typeof globalThis === 'undefined') return null;
    return globalThis.AudioContext ?? globalThis.webkitAudioContext ?? null;
  }

  function connectEmitterToReverb(em) {
    if (!ctx || !reverbInputNode || !em.gainNode || em.reverbSendNode) return;
    if (typeof ctx.createGain !== 'function') return;
    const sendNode = ctx.createGain();
    setAudioParam(sendNode.gain, em.reverbSend, ctx.currentTime ?? 0, true);
    em.gainNode.connect(sendNode);
    sendNode.connect(reverbInputNode);
    em.reverbSendNode = sendNode;
  }

  function disconnectReverbBus() {
    for (const em of emitters.values()) {
      if (em.reverbSendNode) {
        quietly(em.reverbSendNode, 'disconnect');
        em.reverbSendNode = null;
      }
    }
    quietly(reverbInputNode, 'disconnect');
    quietly(reverbConvolverNode, 'disconnect');
    quietly(reverbWetGainNode, 'disconnect');
    reverbInputNode = null;
    reverbConvolverNode = null;
    reverbWetGainNode = null;
    roomState.active = false;
    roomState.irLength = 0;
    roomState.sampleRate = 0;
  }

  function applyRoomAcousticsToContext(immediate = false) {
    if (!roomState.enabled) {
      if (reverbWetGainNode && ctx) {
        setAudioParam(reverbWetGainNode.gain, 0, ctx.currentTime ?? 0, immediate);
      }
      roomState.active = false;
      return;
    }
    if (!ctx || !masterGainNode) {
      roomState.active = false;
      return;
    }
    if (typeof ctx.createConvolver !== 'function' || typeof ctx.createBuffer !== 'function' || typeof ctx.createGain !== 'function') {
      warnOnce('setRoomAcoustics: AudioContext lacks createConvolver or createBuffer; reverb bus disabled.');
      roomState.active = false;
      return;
    }

    const irBuffer = synthesizeRoomIR(ctx, roomState);
    const convolver = ctx.createConvolver();
    convolver.buffer = irBuffer;

    const firstCreate = !reverbInputNode || !reverbWetGainNode;
    if (!reverbInputNode) {
      reverbInputNode = ctx.createGain();
      setAudioParam(reverbInputNode.gain, 1.0, ctx.currentTime ?? 0, true);
    }
    if (!reverbWetGainNode) {
      reverbWetGainNode = ctx.createGain();
      setAudioParam(reverbWetGainNode.gain, roomState.wetGain, ctx.currentTime ?? 0, true);
      reverbWetGainNode.connect(masterGainNode);
    } else {
      setAudioParam(reverbWetGainNode.gain, roomState.wetGain, ctx.currentTime ?? 0, immediate || firstCreate);
    }

    const oldConvolver = reverbConvolverNode;
    reverbInputNode.connect(convolver);
    convolver.connect(reverbWetGainNode);
    reverbConvolverNode = convolver;
    if (oldConvolver) {
      try {
        if (typeof reverbInputNode.disconnect === 'function') {
          reverbInputNode.disconnect(oldConvolver);
        }
      } catch { /* mock or AudioNode may not support targeted disconnect */ }
      quietly(oldConvolver, 'disconnect');
    }

    for (const em of emitters.values()) {
      connectEmitterToReverb(em);
    }

    roomState.active = true;
    roomState.irLength = irBuffer.length;
    roomState.sampleRate = irBuffer.sampleRate;
  }

  function ensureContext() {
    if (disposed) return null;
    if (!ctx) {
      const Ctor = getAudioContextCtor();
      if (!Ctor) return null;
      try {
        ctx = new Ctor();
        ownsContext = true;
      } catch (e) {
        warnOnce(`createSpatialAudio: no AudioContext (${e.message}). Nothing sounds.`);
        return null;
      }
    }
    if (!masterGainNode && ctx && typeof ctx.createGain === 'function') {
      masterGainNode = ctx.createGain();
      setAudioParam(masterGainNode.gain, masterGainValue, ctx.currentTime ?? 0, true);
      masterGainNode.connect(ctx.destination);
      applyListenerToContext(true);
      if (roomState.enabled) {
        applyRoomAcousticsToContext(true);
      }
      // Hydrate any emitters created before context woke up
      rebalanceHrtfPanners();
      for (const em of emitters.values()) {
        attachEmitterNodes(em);
      }
    }
    return ctx;
  }

  function applyListenerToContext(immediate = false) {
    if (!ctx || !ctx.listener) return;
    const l = ctx.listener;
    const now = ctx.currentTime ?? 0;
    const lp = listenerState.pos;
    const lf = listenerState.forward;
    const lu = listenerState.up;

    if (l.positionX) {
      setAudioParam(l.positionX, lp[0], now, immediate);
      setAudioParam(l.positionY, lp[1], now, immediate);
      setAudioParam(l.positionZ, lp[2], now, immediate);
    } else if (typeof l.setPosition === 'function') {
      l.setPosition(lp[0], lp[1], lp[2]);
    }

    if (l.forwardX && l.upX) {
      setAudioParam(l.forwardX, lf[0], now, immediate);
      setAudioParam(l.forwardY, lf[1], now, immediate);
      setAudioParam(l.forwardZ, lf[2], now, immediate);
      setAudioParam(l.upX, lu[0], now, immediate);
      setAudioParam(l.upY, lu[1], now, immediate);
      setAudioParam(l.upZ, lu[2], now, immediate);
    } else if (typeof l.setOrientation === 'function') {
      l.setOrientation(lf[0], lf[1], lf[2], lu[0], lu[1], lu[2]);
    }
  }

  function applyEmitterPosToNode(em, immediate = false) {
    if (!em.panner || !ctx) return;
    const now = ctx.currentTime ?? 0;
    const p = em.pos;
    if (em.panner.positionX) {
      setAudioParam(em.panner.positionX, p[0], now, immediate);
      setAudioParam(em.panner.positionY, p[1], now, immediate);
      setAudioParam(em.panner.positionZ, p[2], now, immediate);
    } else if (typeof em.panner.setPosition === 'function') {
      em.panner.setPosition(p[0], p[1], p[2]);
    }
  }

  function applyEmitterOrientationToNode(em, immediate = false) {
    if (!em.panner || !ctx) return;
    const now = ctx.currentTime ?? 0;
    const o = em.orientation;
    if (em.panner.orientationX) {
      setAudioParam(em.panner.orientationX, o[0], now, immediate);
      setAudioParam(em.panner.orientationY, o[1], now, immediate);
      setAudioParam(em.panner.orientationZ, o[2], now, immediate);
    } else if (typeof em.panner.setOrientation === 'function') {
      em.panner.setOrientation(o[0], o[1], o[2]);
    }
  }

  function applyEmitterOcclusionToNode(em, immediate = false) {
    if (!em.occlusionFilter || !ctx) return;
    setAudioParam(em.occlusionFilter.frequency, em.occlusionFrequency, ctx.currentTime ?? 0, immediate);
  }

  function setEmitterEffectivePanning(em, model) {
    if (em.panningModel !== model) {
      em.panningModel = model;
    }
    if (em.panner && em.panner.panningModel !== model) {
      em.panner.panningModel = model;
    }
  }

  function rebalanceHrtfPanners() {
    let hrtfCount = 0;
    for (const em of emitters.values()) {
      if (em.requestedPanningModel === 'HRTF') hrtfCount++;
    }
    if (hrtfCount <= maxHrtfPanners) {
      for (const em of emitters.values()) {
        if (em.requestedPanningModel === 'HRTF') {
          setEmitterEffectivePanning(em, 'HRTF');
        }
      }
      return;
    }

    const lx = listenerState.pos[0];
    const ly = listenerState.pos[1];
    const lz = listenerState.pos[2];
    hrtfScratch.length = 0;
    for (const em of emitters.values()) {
      if (em.requestedPanningModel !== 'HRTF') continue;
      if (em.gain <= 0) {
        em.hrtfPriority = 0;
      } else {
        const dx = em.pos[0] - lx;
        const dy = em.pos[1] - ly;
        const dz = em.pos[2] - lz;
        const dist = Math.hypot(dx, dy, dz);
        em.hrtfPriority = em.gain / (1 + dist / Math.max(em.refDistance, 0.01));
      }
      hrtfScratch.push(em);
    }

    hrtfScratch.sort((a, b) => (b.hrtfPriority - a.hrtfPriority) || (a.serial - b.serial));
    for (let i = 0; i < hrtfScratch.length; i++) {
      setEmitterEffectivePanning(hrtfScratch[i], i < maxHrtfPanners ? 'HRTF' : 'equalpower');
    }
    hrtfScratch.length = 0;
  }

  function attachEmitterNodes(em) {
    if (!ctx || !masterGainNode || em.panner) return;
    if (typeof ctx.createPanner !== 'function' || typeof ctx.createGain !== 'function') return;
    const panner = ctx.createPanner();
    panner.panningModel = em.panningModel;
    panner.distanceModel = em.distanceModel;
    panner.refDistance = em.refDistance;
    panner.maxDistance = em.maxDistance;
    panner.rolloffFactor = em.rolloffFactor;
    panner.coneInnerAngle = em.coneInnerAngle;
    panner.coneOuterAngle = em.coneOuterAngle;
    panner.coneOuterGain = em.coneOuterGain;

    const gainNode = ctx.createGain();
    setAudioParam(gainNode.gain, em.gain, ctx.currentTime ?? 0, true);

    let occlusionFilter = null;
    if (typeof ctx.createBiquadFilter === 'function') {
      occlusionFilter = ctx.createBiquadFilter();
      occlusionFilter.type = 'lowpass';
      setAudioParam(occlusionFilter.Q, Math.SQRT1_2, ctx.currentTime ?? 0, true);
      setAudioParam(occlusionFilter.frequency, em.occlusionFrequency, ctx.currentTime ?? 0, true);
      gainNode.connect(occlusionFilter);
      occlusionFilter.connect(panner);
    } else {
      gainNode.connect(panner);
    }
    panner.connect(masterGainNode);

    em.panner = panner;
    em.gainNode = gainNode;
    em.occlusionFilter = occlusionFilter;
    applyEmitterPosToNode(em, true);
    applyEmitterOrientationToNode(em, true);
    if (roomState.enabled && reverbInputNode) {
      connectEmitterToReverb(em);
    }
  }

  // Zero-allocation hot path for per-frame listener updates.
  function setListener(pos, forward, up, listenerOpts) {
    if (pos !== undefined && pos !== null) {
      if (isFiniteTriple(pos)) {
        listenerState.pos[0] = pos[0];
        listenerState.pos[1] = pos[1];
        listenerState.pos[2] = pos[2];
      } else {
        warnOnce(`setListener (audio): pos needs three numbers, got ${formatBadValue(pos)}. This is ignored.`);
      }
    }
    if (forward !== undefined && forward !== null) {
      if (isValidDirection(forward)) {
        const inv = 1 / Math.hypot(forward[0], forward[1], forward[2]);
        listenerState.forward[0] = forward[0] * inv;
        listenerState.forward[1] = forward[1] * inv;
        listenerState.forward[2] = forward[2] * inv;
      } else {
        warnOnce(`setListener (audio): forward needs three numbers that are not all 0, got ${formatBadValue(forward)}. This is ignored.`);
      }
    }
    if (up !== undefined && up !== null) {
      if (isValidDirection(up)) {
        const inv = 1 / Math.hypot(up[0], up[1], up[2]);
        listenerState.up[0] = up[0] * inv;
        listenerState.up[1] = up[1] * inv;
        listenerState.up[2] = up[2] * inv;
      } else {
        warnOnce(`setListener (audio): up needs three numbers that are not all 0, got ${formatBadValue(up)}. This is ignored.`);
      }
    }

    applyListenerToContext(Boolean(listenerOpts?.immediate));
    if (emitters.size > maxHrtfPanners) {
      rebalanceHrtfPanners();
    }

    listenerSnapshot.pos[0] = listenerState.pos[0];
    listenerSnapshot.pos[1] = listenerState.pos[1];
    listenerSnapshot.pos[2] = listenerState.pos[2];
    listenerSnapshot.forward[0] = listenerState.forward[0];
    listenerSnapshot.forward[1] = listenerState.forward[1];
    listenerSnapshot.forward[2] = listenerState.forward[2];
    listenerSnapshot.up[0] = listenerState.up[0];
    listenerSnapshot.up[1] = listenerState.up[1];
    listenerSnapshot.up[2] = listenerState.up[2];
    return listenerSnapshot;
  }

  function createEmitter(id, emOpts = {}) {
    const key = String(id);
    if (emitters.has(key)) {
      removeEmitter(key);
    }
    const read = readOptions(emOpts, EMITTER_SETTINGS, `createEmitter("${key}")`);
    const requestedModel = read.panningModel ?? defaultPanningModel;
    const occlusion = read.occlusion ?? 0;
    const em = {
      id: key,
      serial: nextEmitterSerial++,
      refDistance: 1,
      maxDistance: 100,
      rolloffFactor: 1,
      distanceModel: 'inverse',
      panningModel: requestedModel,
      requestedPanningModel: requestedModel,
      hrtfPriority: 0,
      coneInnerAngle: 360,
      coneOuterAngle: 360,
      coneOuterGain: 0,
      gain: 1,
      occlusion,
      occlusionFrequency: occlusionToFrequency(occlusion),
      reverbSend: 0.25,
      ...read,
      panner: null,
      gainNode: null,
      occlusionFilter: null,
      reverbSendNode: null,
      sources: new Set(),
    };
    em.pos = normalizeVec3(em.pos, [0, 0, 0]);
    em.orientation = safeNormalizeVec3(read.orientation ?? [1, 0, 0], [1, 0, 0]);
    em.requestedPanningModel = requestedModel;
    em.panningModel = requestedModel;

    emitters.set(key, em);
    rebalanceHrtfPanners();
    if (ensureContext()) {
      attachEmitterNodes(em);
    }

    const emitterHandle = {
      id: key,
      get pos() { return [...em.pos]; },
      setPos: (nextPos, posOpts) => updateEmitterPos(key, nextPos, posOpts),
      setGain: (g, gainOpts) => {
        if (!(typeof g === 'number' && Number.isFinite(g) && g >= 0)) {
          warnOnce(`emitter "${key}" setGain: gain needs a number of at least 0, got ${formatBadValue(g)}. This is ignored.`);
          return;
        }
        em.gain = g;
        if (em.gainNode && ctx) setAudioParam(em.gainNode.gain, em.gain, ctx.currentTime ?? 0, Boolean(gainOpts?.immediate));
        rebalanceHrtfPanners();
      },
      playTone: (toneOpts) => playTone(key, toneOpts),
      playBuffer: (buffer, playOpts) => playBuffer(key, buffer, playOpts),
      dispose: () => removeEmitter(key),
    };

    Object.defineProperties(emitterHandle, {
      orientation: { get() { return [...em.orientation]; }, enumerable: false, configurable: true },
      occlusion: { get() { return em.occlusion; }, enumerable: false, configurable: true },
      reverbSend: { get() { return em.reverbSend; }, enumerable: false, configurable: true },
      setOrientation: { value: (dir, dirOpts) => setEmitterOrientation(key, dir, dirOpts), enumerable: false, configurable: true },
      setOcclusion: { value: (amount, occOpts) => setEmitterOcclusion(key, amount, occOpts), enumerable: false, configurable: true },
      setReverbSend: { value: (amount, sendOpts) => setEmitterReverbSend(key, amount, sendOpts), enumerable: false, configurable: true },
    });

    return emitterHandle;
  }

  function updateEmitterPos(id, pos, posOpts) {
    const key = String(id);
    const em = emitters.get(key);
    if (!em) return false;
    if (!isFiniteTriple(pos)) {
      warnOnce(`emitter "${key}" setPos: pos needs three numbers, got ${formatBadValue(pos)}. This is ignored.`);
      return true;
    }
    em.pos[0] = pos[0];
    em.pos[1] = pos[1];
    em.pos[2] = pos[2];
    applyEmitterPosToNode(em, Boolean(posOpts?.immediate));
    if (emitters.size > maxHrtfPanners) {
      rebalanceHrtfPanners();
    }
    return true;
  }

  function setEmitterOrientation(id, dir, dirOpts) {
    const key = String(id);
    const em = emitters.get(key);
    if (!em) return false;
    if (!isValidDirection(dir)) {
      warnOnce(`emitter "${key}" setOrientation: orientation needs three numbers that are not all 0, got ${formatBadValue(dir)}. This is ignored.`);
      return false;
    }
    const inv = 1 / Math.hypot(dir[0], dir[1], dir[2]);
    em.orientation[0] = dir[0] * inv;
    em.orientation[1] = dir[1] * inv;
    em.orientation[2] = dir[2] * inv;
    applyEmitterOrientationToNode(em, Boolean(dirOpts?.immediate));
    return true;
  }

  function setEmitterOcclusion(id, amount, occOpts) {
    const key = String(id);
    const em = emitters.get(key);
    if (!em) return false;
    if (!(typeof amount === 'number' && Number.isFinite(amount) && amount >= 0 && amount <= 1)) {
      warnOnce(`emitter "${key}" setOcclusion: occlusion needs a number from 0 to 1, got ${formatBadValue(amount)}. This is ignored.`);
      return false;
    }
    em.occlusion = amount;
    em.occlusionFrequency = occlusionToFrequency(amount);
    applyEmitterOcclusionToNode(em, Boolean(occOpts?.immediate));
    return true;
  }

  function setEmitterReverbSend(id, amount, sendOpts) {
    const key = String(id);
    const em = emitters.get(key);
    if (!em) return false;
    if (!(typeof amount === 'number' && Number.isFinite(amount) && amount >= 0 && amount <= 2)) {
      warnOnce(`emitter "${key}" setReverbSend: reverbSend needs a number from 0 to 2, got ${formatBadValue(amount)}. This is ignored.`);
      return false;
    }
    em.reverbSend = amount;
    if (em.reverbSendNode && ctx) {
      setAudioParam(em.reverbSendNode.gain, em.reverbSend, ctx.currentTime ?? 0, Boolean(sendOpts?.immediate));
    }
    return true;
  }

  function setRoomAcoustics(roomOpts) {
    if (roomOpts === null || roomOpts === false) {
      roomState.enabled = false;
      applyRoomAcousticsToContext(false);
      return getRoomAcoustics();
    }
    const o = readOptions(roomOpts ?? {}, ROOM_SETTINGS, 'setRoomAcoustics');
    const enabled = o.enabled ?? true;
    const dims = o.dimensions ? [o.dimensions[0], o.dimensions[1], o.dimensions[2]] : [...roomState.dimensions];
    const abs = o.absorption !== undefined ? normalizeAbsorptionBands(o.absorption) : [...roomState.absorption];
    const formula = o.formula ?? roomState.formula;
    const wetGain = o.wetGain ?? roomState.wetGain;
    const earlyReflections = o.earlyReflections !== undefined
      ? (typeof o.earlyReflections === 'boolean' ? (o.earlyReflections ? 0.65 : 0) : o.earlyReflections)
      : roomState.earlyReflections;
    const seed = o.seed !== undefined ? seedToU32(o.seed) : roomState.seed;

    const computed = computeRoomAcoustics(dims, abs, formula, o.rt60);
    roomState.enabled = enabled;
    roomState.formula = formula;
    roomState.dimensions = dims;
    roomState.volume = computed.volume;
    roomState.surfaceArea = computed.surfaceArea;
    roomState.absorption = abs;
    roomState.rt60 = computed.rt60;
    roomState.rt60Bands = computed.rt60Bands;
    roomState.wetGain = wetGain;
    roomState.earlyReflections = earlyReflections;
    roomState.seed = seed;

    const hadMaster = Boolean(masterGainNode);
    if (enabled) ensureContext();
    if (!enabled || hadMaster) applyRoomAcousticsToContext(false);
    return getRoomAcoustics();
  }

  function getRoomAcoustics() {
    return {
      enabled: roomState.enabled,
      active: roomState.active,
      formula: roomState.formula,
      dimensions: [...roomState.dimensions],
      volume: roomState.volume,
      surfaceArea: roomState.surfaceArea,
      absorption: [...roomState.absorption],
      rt60: roomState.rt60,
      rt60Bands: { ...roomState.rt60Bands },
      wetGain: roomState.wetGain,
      earlyReflections: roomState.earlyReflections,
      seed: roomState.seed,
      irLength: roomState.irLength,
      sampleRate: roomState.sampleRate,
    };
  }

  function updateOcclusion(raycastTarget, occOpts = {}) {
    const results = {};
    const rayFn = typeof raycastTarget === 'function'
      ? raycastTarget
      : (raycastTarget && typeof raycastTarget.raycast === 'function'
        ? (origin, dir, maxDist, optsArg) => raycastTarget.raycast(origin, dir, maxDist, optsArg)
        : (occOpts && typeof occOpts.raycast === 'function' ? occOpts.raycast : null));
    if (!rayFn) {
      warnOnce(`updateOcclusion (audio): raycastTarget needs a function or an object with raycast(), got ${formatBadValue(raycastTarget)}. This is ignored.`);
      return results;
    }

    const occludedAmount = Number.isFinite(occOpts.occludedAmount) ? Math.max(0, Math.min(1, occOpts.occludedAmount)) : 0.85;
    const clearAmount = Number.isFinite(occOpts.clearAmount) ? Math.max(0, Math.min(1, occOpts.clearAmount)) : 0.0;
    const epsilon = Number.isFinite(occOpts.epsilon) && occOpts.epsilon >= 0 ? occOpts.epsilon : 0.05;
    const immediate = Boolean(occOpts.immediate);
    const rayOpts = occOpts.mask !== undefined || occOpts.ignore !== undefined
      ? { ...(occOpts.mask !== undefined ? { mask: occOpts.mask } : {}), ...(occOpts.ignore !== undefined ? { ignore: occOpts.ignore } : {}) }
      : undefined;

    occOriginScratch[0] = listenerState.pos[0];
    occOriginScratch[1] = listenerState.pos[1];
    occOriginScratch[2] = listenerState.pos[2];

    for (const em of emitters.values()) {
      const dx = em.pos[0] - occOriginScratch[0];
      const dy = em.pos[1] - occOriginScratch[1];
      const dz = em.pos[2] - occOriginScratch[2];
      const dist = Math.hypot(dx, dy, dz);
      let amount = clearAmount;
      const maxDist = dist - epsilon;
      if (maxDist > 1e-4) {
        const inv = 1 / dist;
        occDirScratch[0] = dx * inv;
        occDirScratch[1] = dy * inv;
        occDirScratch[2] = dz * inv;
        const hit = rayFn(occOriginScratch, occDirScratch, maxDist, rayOpts);
        if (typeof hit === 'number' && Number.isFinite(hit)) {
          amount = Math.max(0, Math.min(1, hit));
        } else if (hit === true) {
          amount = occludedAmount;
        } else if (hit && typeof hit === 'object' && hit.hit) {
          if (hit.distance === undefined || hit.distance < maxDist) {
            amount = typeof hit.occlusion === 'number' && Number.isFinite(hit.occlusion)
              ? Math.max(0, Math.min(1, hit.occlusion))
              : occludedAmount;
          }
        }
      }
      setEmitterOcclusion(em.id, amount, { immediate });
      results[em.id] = amount;
    }
    return results;
  }

  function getHrtfStats() {
    let activeHrtf = 0;
    let equalpowerFallback = 0;
    for (const em of emitters.values()) {
      if (em.panningModel === 'HRTF') activeHrtf++;
      else if (em.requestedPanningModel === 'HRTF') equalpowerFallback++;
    }
    return {
      activeHrtf,
      maxHrtfPanners,
      equalpowerFallback,
      totalEmitters: emitters.size,
    };
  }

  function removeEmitter(id) {
    const key = String(id);
    const em = emitters.get(key);
    if (!em) return false;
    if (em.sources) {
      for (const stop of [...em.sources]) stop();
      em.sources.clear();
    }
    quietly(em.gainNode, 'disconnect');
    quietly(em.occlusionFilter, 'disconnect');
    quietly(em.reverbSendNode, 'disconnect');
    quietly(em.panner, 'disconnect');
    em.gainNode = null;
    em.occlusionFilter = null;
    em.reverbSendNode = null;
    em.panner = null;
    emitters.delete(key);
    rebalanceHrtfPanners();
    return true;
  }

  function emitterFor(id, pos) {
    const key = String(id ?? '__default__');
    if (!emitters.has(key)) createEmitter(key, { pos });
    else if (pos) updateEmitterPos(key, pos);
    return emitters.get(key);
  }

  /** Compute AudioContext start time honoring `when` against `currentTime` + `outputLatency` sync. */
  function resolveStartTime(ac, when, syncOutputLatency) {
    const now = ac.currentTime ?? 0;
    if (when === undefined) return now;
    const latency = syncOutputLatency === false ? 0 : getOutputLatency(ac);
    return Math.max(now, when - latency);
  }

  /** The context to play in, woken up, or null where nothing can sound. */
  function wakeUp(em, makes) {
    const ac = ensureContext();
    if (!ac || !em.gainNode || typeof ac[makes] !== 'function') return null;
    if (ac.state === 'suspended' && typeof ac.resume === 'function') {
      const pending = ac.resume();
      if (pending && typeof pending.catch === 'function') {
        pending.catch((err) => { reportAudioError('resume', err); });
      }
    }
    return ac;
  }

  /** Let a source play until it ends or is stopped. */
  function track(source, after, em) {
    activeSources.add(source);
    let stopped = false;
    const end = () => {
      activeSources.delete(source);
      if (em?.sources) em.sources.delete(stop);
      quietly(source, 'disconnect');
      quietly(after, 'disconnect');
    };
    const stop = () => {
      if (stopped) return;
      stopped = true;
      quietly(source, 'stop');
      end();
    };
    if (em?.sources) em.sources.add(stop);
    source.onended = end;
    return stop;
  }

  function playTone(idOrOpts, toneOpts = {}) {
    if (disposed) return { playing: false, stop() {} };
    const given = idOrOpts && typeof idOrOpts === 'object' ? idOrOpts : { ...toneOpts, id: idOrOpts };
    const t = readOptions(given, TONE_SETTINGS, 'playTone options');
    const em = emitterFor(t.id, t.pos);
    const ac = wakeUp(em, 'createOscillator');
    if (!ac) return { playing: false, headless: true, emitterId: em.id, stop() {} };

    const startTime = resolveStartTime(ac, t.when, t.syncOutputLatency);
    const duration = t.duration ?? 0.35;
    const attack = Math.min(duration * 0.45, Math.max(0.004, t.attack ?? 0.015));
    const release = Math.min(duration * 0.65, Math.max(0.01, t.release ?? Math.min(0.12, duration * 0.4)));
    const peakGain = Math.max(0.0001, t.gain ?? 0.35);

    const osc = ac.createOscillator();
    osc.type = t.type ?? 'sine';
    osc.frequency.setValueAtTime(t.frequency ?? 440, startTime);
    if (t.detune !== undefined && osc.detune) {
      osc.detune.setValueAtTime(t.detune, startTime);
    }

    const env = ac.createGain();
    env.gain.setValueAtTime(0.0001, startTime);
    env.gain.linearRampToValueAtTime(peakGain, startTime + attack);
    env.gain.setValueAtTime(peakGain, startTime + Math.max(attack, duration - release));
    env.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    osc.connect(env);
    env.connect(em.gainNode);

    const stop = track(osc, env, em);
    osc.start(startTime);
    osc.stop(startTime + duration + 0.02);

    return { playing: true, emitterId: em.id, oscillator: osc, startTime, stop };
  }

  function playBuffer(id, audioBuffer, playOpts = {}) {
    if (disposed || !audioBuffer) return { playing: false, stop() {} };
    const o = readOptions(playOpts, BUFFER_SETTINGS, 'playBuffer options');
    const em = emitterFor(id);
    const ac = wakeUp(em, 'createBufferSource');
    if (!ac) return { playing: false, headless: true, emitterId: em.id, stop() {} };

    const src = ac.createBufferSource();
    src.buffer = audioBuffer;
    src.loop = Boolean(o.loop);
    if (o.playbackRate !== undefined && src.playbackRate) src.playbackRate.value = o.playbackRate;

    const gainNode = ac.createGain();
    gainNode.gain.value = o.gain ?? 1;
    src.connect(gainNode);
    gainNode.connect(em.gainNode);

    const stop = track(src, gainNode, em);
    const startTime = resolveStartTime(ac, o.when, o.syncOutputLatency);
    const offset = o.offset ?? 0;
    if (o.duration === undefined) {
      src.start(startTime, offset);
    } else {
      src.start(startTime, offset, o.duration);
    }

    return { playing: true, emitterId: em.id, source: src, startTime, stop };
  }

  function setMasterGain(value, gainOpts) {
    if (!(typeof value === 'number' && Number.isFinite(value) && value >= 0)) {
      warnOnce(`setMasterGain: masterGain needs a number of at least 0, got ${formatBadValue(value)}. This is ignored.`);
      return;
    }
    masterGainValue = value;
    if (masterGainNode && ctx) {
      setAudioParam(masterGainNode.gain, masterGainValue, ctx.currentTime ?? 0, Boolean(gainOpts?.immediate));
    }
  }

  async function resume(resumeOpts) {
    const ac = ensureContext();
    if (ac && typeof ac.resume === 'function') {
      try {
        await ac.resume();
        lastError = null;
        return true;
      } catch (err) {
        const e = reportAudioError('resume', err);
        if (resumeOpts?.throwOnError) throw e;
        return false;
      }
    }
    return false;
  }

  async function suspend(suspendOpts) {
    if (ctx && typeof ctx.suspend === 'function') {
      try {
        await ctx.suspend();
        return true;
      } catch (err) {
        const e = reportAudioError('suspend', err);
        if (suspendOpts?.throwOnError) throw e;
        return false;
      }
    }
    return false;
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    for (const src of [...activeSources]) {
      quietly(src, 'stop', 'disconnect');
    }
    activeSources.clear();
    for (const id of [...emitters.keys()]) {
      removeEmitter(id);
    }
    disconnectReverbBus();
    quietly(masterGainNode, 'disconnect');
    masterGainNode = null;
    if (ownsContext) ctx?.close?.().catch((err) => { reportAudioError('close', err); });
    ctx = null;
  }

  if (parsed.room !== undefined) {
    setRoomAcoustics(parsed.room);
  }

  const audioHandle = {
    get supported() { return Boolean(ctx || getAudioContextCtor()); },
    get context() { return ctx; },
    get disposed() { return disposed; },
    setListener,
    createEmitter,
    updateEmitterPos,
    removeEmitter,
    getEmitter: (id) => emitters.get(String(id)) ?? null,
    playTone,
    playBuffer,
    setMasterGain,
    resume,
    suspend,
    getState: () => ({
      supported: Boolean(ctx || getAudioContextCtor()),
      state: ctx?.state ?? 'headless',
      masterGain: masterGainValue,
      listener: {
        pos: [...listenerState.pos],
        forward: [...listenerState.forward],
        up: [...listenerState.up],
      },
      emitterCount: emitters.size,
      emitterIds: [...emitters.keys()],
    }),
    dispose,
  };

  Object.defineProperties(audioHandle, {
    setEmitterOrientation: { value: setEmitterOrientation, enumerable: false, configurable: true },
    setEmitterOcclusion: { value: setEmitterOcclusion, enumerable: false, configurable: true },
    setEmitterReverbSend: { value: setEmitterReverbSend, enumerable: false, configurable: true },
    setRoomAcoustics: { value: setRoomAcoustics, enumerable: false, configurable: true },
    getRoomAcoustics: { value: getRoomAcoustics, enumerable: false, configurable: true },
    updateOcclusion: { value: updateOcclusion, enumerable: false, configurable: true },
    getHrtfStats: { value: getHrtfStats, enumerable: false, configurable: true },
    getLastError: { value: () => lastError, enumerable: false, configurable: true },
    getOutputTime: { value: () => (ctx ? (ctx.currentTime ?? 0) + getOutputLatency(ctx) : 0), enumerable: false, configurable: true },
  });

  return audioHandle;
}
