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

export const PARTICLE_STRIDE_FLOATS = 8; // pos.xyz + life (16 B), vel.xyz + maxLife (16 B) = 32 B/particle
export const PARTICLE_STRIDE_BYTES = 32;

export const PARTICLE_PRESETS = /* @__PURE__ */ (() => Object.freeze({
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
  }),
}))();

const VECTOR = [(v) => typeof v !== 'string' && normalizeVec3(v, [0, 0, 0]).every(Number.isFinite), 'one number or three'];
// A bad preset, blend or floorY throws, and a bad colour is reported by parseColorLinear().
const SETTINGS = /* @__PURE__ */ (() => ({
  preset: ANYTHING, blend: ANYTHING, floorY: ANYTHING, colorStart: ANYTHING, colorEnd: ANYTHING, origin: VECTOR, spread: VECTOR, gravity: VECTOR,
  curlStrength: numberFrom(), speedMin: numberFrom(), speedMax: numberFrom(), drag: numberFrom(0), size: numberFrom(0.001), lifeMin: numberFrom(0.05),
  lifeMax: numberFrom(0.06), hdrGain: numberFrom(0.01), stretch: numberFrom(0), softness: numberFrom(0.01), opacity: numberFrom(0, 1),
  growOverLife: numberFrom(), twinkle: numberFrom(0, 1),
}))();
const CREATE_SETTINGS = /* @__PURE__ */ (() => ({ ...SETTINGS, id: ANYTHING, count: ANYTHING, seed: ANYTHING, autoAttach: ANYTHING }))();
const VALID_PRESETS = /* @__PURE__ */ (() => Object.keys(PARTICLE_PRESETS))();
const VALID_BLENDS = /* @__PURE__ */ Object.freeze(['additive', 'alpha', 'premultiplied']);

function validatePresetName(preset) {
  if (preset === undefined || preset === null) return 'sparks';
  if (typeof preset === 'string' && Object.prototype.hasOwnProperty.call(PARTICLE_PRESETS, preset)) {
    return preset;
  }
  throw new Error(
    `Unknown particle preset "${preset}". Valid presets: ${VALID_PRESETS.join(', ')}.${didYouMean(preset, VALID_PRESETS)}`,
  );
}

function validateBlendMode(blend) {
  if (typeof blend === 'string' && VALID_BLENDS.includes(blend)) return blend;
  throw new Error(
    `Unknown particle blend mode "${blend}". Valid blend modes: ${VALID_BLENDS.join(', ')}.${didYouMean(blend, VALID_BLENDS)}`,
  );
}

export const PARTICLE_COMPUTE_WGSL = /* wgsl */ `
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
  curlSpeedMode    : vec4f, // x = curlStrength, y = speedMin, z = speedMax, w = presetMode(0..4)
  flagsSeed        : vec4f, // x = burstResetFlag, y = seedOffset, z = flags (bit0=paused, bit1=floorEnabled), w = floorY
};

@group(0) @binding(0) var<uniform> u_sim : FxSimParams;
@group(0) @binding(1) var<storage, read_write> particles : array<FxParticle>;

fn fxPcg(v : u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn fxRand(seed : u32) -> f32 {
  return f32(fxPcg(seed) & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn fxPotential(p : vec3f, t : f32) -> vec3f {
  let q1 = p * 0.42 + vec3f(t * 0.27, -t * 0.19, t * 0.23);
  let q2 = p * 0.88 + vec3f(-t * 0.31, t * 0.21, -t * 0.17);
  let a = vec3f(
    sin(q1.y * 1.31 + cos(q1.z * 1.13)),
    sin(q1.z * 1.19 + cos(q1.x * 1.37)),
    sin(q1.x * 1.41 + cos(q1.y * 1.23))
  );
  let b = vec3f(
    cos(q2.z * 1.47 - sin(q2.y * 1.21)),
    cos(q2.x * 1.29 - sin(q2.z * 1.43)),
    cos(q2.y * 1.39 - sin(q2.x * 1.31))
  );
  return a * 0.68 + b * 0.32;
}

fn fxCurl(p : vec3f, t : f32) -> vec3f {
  let e = 0.05;
  let inv2e = 1.0 / (2.0 * e);
  let dx = (fxPotential(p + vec3f(e, 0.0, 0.0), t) - fxPotential(p - vec3f(e, 0.0, 0.0), t)) * inv2e;
  let dy = (fxPotential(p + vec3f(0.0, e, 0.0), t) - fxPotential(p - vec3f(0.0, e, 0.0), t)) * inv2e;
  let dz = (fxPotential(p + vec3f(0.0, 0.0, e), t) - fxPotential(p - vec3f(0.0, 0.0, e), t)) * inv2e;
  return vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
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
  } else {
    // Aurora: sweeping ribbon band along X with subtle wave undulation
    let xOff = (u1 * 2.0 - 1.0) * spread.x;
    let zWave = sin(xOff * 0.24 + timeSec * 0.35) * spread.z * 0.45 + (u2 * 2.0 - 1.0) * spread.z * 0.35;
    let yOff = (u3 * 2.0 - 1.0) * spread.y;
    pos = origin + vec3f(xOff, yOff, zWave);
    vel = vec3f((u5 - 0.5) * spd * 0.6, (0.35 + u4 * 0.65) * spd, (u6 - 0.5) * spd * 0.4);
  }

  let totalLife = mix(lifeMin, lifeMax, u6);
  var out : FxParticle;
  out.posLife = vec4f(pos, totalLife);
  out.velMax = vec4f(vel, totalLife);
  return out;
}

@compute @workgroup_size(64, 1, 1)
fn cs_fx_particles(@builtin(global_invocation_id) gid : vec3u) {
  let idx = gid.x;
  let count = u32(u_sim.timeDtBurstCount.w);
  if (idx >= count) { return; }
  let flags = u32(round(u_sim.flagsSeed.z));
  if ((flags & 1u) != 0u) { return; }

  let timeSec = u_sim.timeDtBurstCount.x;
  let dt = clamp(u_sim.timeDtBurstCount.y, 0.0005, 0.05);
  let burst = u_sim.timeDtBurstCount.z;
  let mode = u32(round(u_sim.curlSpeedMode.w));

  var p = particles[idx];

  // Burst impulse: kick existing particles outward + respawn a fraction immediately at emitter
  if (u_sim.flagsSeed.x > 0.5 && burst > 0.01) {
    let rFrac = fxRand(idx * 17u + u32(timeSec * 1000.0));
    if (rFrac < clamp(0.38 * burst, 0.15, 0.85)) {
      particles[idx] = spawnFxParticle(idx, timeSec, burst);
      return;
    }
    let fromOrigin = p.posLife.xyz - u_sim.originSpreadX.xyz;
    let pushDir = normalize(fromOrigin + vec3f(0.001, 0.35, 0.001));
    p.velMax = vec4f(p.velMax.xyz + pushDir * (burst * 3.8), p.velMax.w);
  }

  var pos = p.posLife.xyz;
  var life = p.posLife.w - dt;
  var vel = p.velMax.xyz;
  let maxLife = max(p.velMax.w, 0.05);

  if (life <= 0.0) {
    particles[idx] = spawnFxParticle(idx, timeSec, burst);
    return;
  }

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
  particles[idx] = p;
}
`;

export const PARTICLE_RENDER_WGSL = /* @__PURE__ */ (() => /* wgsl */ `
${FX_FRAME_UNIFORMS_WGSL}

struct FxParticle {
  posLife : vec4f,
  velMax  : vec4f,
};

// 64 bytes (4 x vec4f)
struct FxRenderParams {
  colorStartSize : vec4f, // rgb = colorStart (linear), w = base quad half-size (m)
  colorEndGain   : vec4f, // rgb = colorEnd (linear),   w = hdrGain
  styleParams    : vec4f, // x = velocityStretch, y = softness, z = presetMode, w = timeSec
  extraParams    : vec4f, // x = opacity, y = growOverLife, z = twinkle, w = isAdditive(>0.5)
};

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;

@group(1) @binding(0) var<storage, read> particles : array<FxParticle>;
@group(1) @binding(1) var<uniform> u_fx : FxRenderParams;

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

@vertex
fn vs_fx_particles(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VsOut {
  let p = particles[ii];
  let worldPos = p.posLife.xyz;
  let life = max(p.posLife.w, 0.0);
  let maxLife = max(p.velMax.w, 0.05);
  let ageFrac = clamp(1.0 - life / maxLife, 0.0, 1.0);
  let vel = p.velMax.xyz;
  let mode = u32(round(u_fx.styleParams.z));

  let fadeIn = smoothstep(0.0, 0.12, ageFrac);
  let fadeOut = 1.0 - smoothstep(0.68, 1.0, ageFrac);
  var lifeAlpha = fadeIn * fadeOut;

  // Optional organic twinkle (fireflies / aurora shimmer)
  let twinkle = u_fx.extraParams.z;
  if (twinkle > 0.01) {
    let phase = f32(ii & 1023u) * 0.371 + u_fx.styleParams.w * (2.8 + f32(ii & 7u) * 0.35);
    let pulse = 0.5 + 0.5 * sin(phase);
    lifeAlpha *= mix(1.0, 0.25 + 0.75 * pulse * pulse, twinkle);
  }

  let camR = safeNormalize(u_frame.camRightNear.xyz, vec3f(1.0, 0.0, 0.0));
  let camU = safeNormalize(u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));
  let camFwd = safeNormalize(u_frame.camFwdFov.xyz, vec3f(0.0, 0.0, -1.0));

  let baseSize = max(u_fx.colorStartSize.w, 0.002);
  let sizeScale = max(0.15, 1.0 + u_fx.extraParams.y * ageFrac);
  let size = baseSize * sizeScale * (0.72 + 0.28 * fadeIn);

  let q = FX_QUAD[vi];
  var offsetWorld = vec3f(0.0);

  if (mode == 4u) {
    // Aurora: tall vertical curtain ribbons undulating along world Y
    let ribbonW = size * 1.45;
    let ribbonH = size * (5.8 + 2.2 * sin(f32(ii & 255u) * 0.19 + u_fx.styleParams.w * 0.7));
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

  let softness = max(u_fx.styleParams.y, 0.4);
  let mode = u32(round(u_fx.styleParams.z));

  if (mode == 3u) {
    // Soft billowing volumetric smoke puff (alpha-blended)
    let radial = pow(max(1.0 - r2, 0.0), softness);
    let wisp = 0.72 + 0.28 * sin(i.quadUv.x * 4.5 + i.ageFrac * 5.0) * cos(i.quadUv.y * 4.5 - i.ageFrac * 3.5);
    let a = clamp(radial * wisp * i.alpha, 0.0, 0.85);
    if (a < 0.004) { discard; }
    return vec4f(i.colorHdr, a);
  }

  if (mode == 4u) {
    // Aurora vertical curtain falloff: brighter base edge fading gracefully upward
    let xMask = exp(-i.quadUv.x * i.quadUv.x * 3.2);
    let yGrad = smoothstep(-1.0, -0.35, i.quadUv.y) * smoothstep(1.0, -0.2, i.quadUv.y);
    let energy = xMask * yGrad;
    let a = clamp(energy * i.alpha, 0.0, 1.0);
    if (a < 0.003) { discard; }
    return vec4f(i.colorHdr * (0.65 + 0.75 * energy), a);
  }

  // Glowing radial halo + hot core (sparks, fireflies, fountain)
  let halo = exp(-r2 * (3.6 + softness * 1.4));
  let core = exp(-r2 * 18.0);
  let col = i.colorHdr * (halo * 0.55 + core * 0.95);
  let a = clamp((halo * 0.75 + core * 0.55) * i.alpha, 0.0, 1.0);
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

function normalizeFloorY(v) {
  if (v === undefined || v === null) return null;
  const n = Number(v);
  if (!Number.isFinite(n)) throw new RangeError(`Invalid floorY value "${v}" (expected finite number or null).`);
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
    } else {
      const xOff = (nextRand() * 2 - 1) * spread[0];
      const zOff = Math.sin(xOff * 0.24) * spread[2] * 0.45 + (nextRand() * 2 - 1) * spread[2] * 0.35;
      const yOff = (nextRand() * 2 - 1) * spread[1];
      px = origin[0] + xOff; py = origin[1] + yOff; pz = origin[2] + zOff;
      vx = (nextRand() - 0.5) * spd * 0.6;
      vy = (0.35 + nextRand() * 0.65) * spd;
      vz = (nextRand() - 0.5) * spd * 0.4;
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
 * @param {object|null} viewer Mounted Gelatin 4 viewer (or WebGpuCinemaRenderer).
 * @param {object} [opts]
 */
export function createParticleSystem(viewer, opts = {}) {
  const sysId = opts.id ?? `fx_particles_${nextParticleSysId++}`;
  const computeId = `${sysId}_compute`;
  const renderId = `${sysId}_render`;

  let count = 8192;
  if (opts.count !== undefined) {
    const rawCount = Number(opts.count);
    if (!Number.isFinite(rawCount)) {
      throw new RangeError(`Invalid particle count "${opts.count}" (expected finite number in 64..1000000).`);
    }
    const floored = Math.floor(rawCount);
    count = Math.max(64, Math.min(1_000_000, floored));
    if (floored !== count) {
      warnOnce(`createParticleSystem: count ${floored} is outside 64..1000000; using ${count}.`);
    }
  }
  const seed = seedToU32(opts.seed ?? nextParticleSysId * 1337);

  const state = { paused: false, floorY: null };
  const change = (patch, rules, where) => {
    const o = readOptions(patch, rules, where);
    // These three throw, and then nothing is changed.
    if (o.preset !== undefined) validatePresetName(o.preset);
    if (o.blend !== undefined) validateBlendMode(o.blend);
    if (patch?.floorY !== undefined) state.floorY = normalizeFloorY(patch.floorY);
    if (o.preset !== undefined) {
      // The place stays: a preset says how particles look and move.
      const { origin: _origin, ...look } = structuredClone(PARTICLE_PRESETS[o.preset]);
      Object.assign(state, look, { preset: o.preset });
    }
    for (const key of ['origin', 'spread']) if (o[key] !== undefined) o[key] = normalizeVec3(o[key], state[key]);
    if (o.gravity !== undefined) o.gravity = normalizeGravity(o.gravity, state.gravity);
    for (const key of ['colorStart', 'colorEnd']) if (o[key] !== undefined) o[key] = parseColorLinear(o[key], state[key], `${where} ${key}`);
    for (const key of Object.keys(SETTINGS)) if (o[key] !== undefined && key !== 'preset') state[key] = o[key];
    if (state.lifeMax < state.lifeMin) {
      if (o.lifeMax !== undefined) warnOnce(`${where}: lifeMax ${o.lifeMax} is below lifeMin ${state.lifeMin}; ${state.lifeMin + 0.1} is used.`);
      state.lifeMax = state.lifeMin + 0.1;
    }
  };
  const preset = validatePresetName(opts.preset);
  state.origin = [...PARTICLE_PRESETS[preset].origin];
  change({ ...opts, preset }, CREATE_SETTINGS, 'createParticleSystem options');

  let activeViewer = viewer ?? null;
  let pendingBurst = 0;
  let burstFlag = false;
  let disposed = false;
  let attached = false;
  let supported = checkWebGPUSupport(activeViewer);
  let rendererRef = null;
  let sharedParticleBuf = null;

  /** Take passes off the renderer that got them, which need not be the one that a viewer draws with now. */
  const detach = (...ids) => { for (const id of ids) (rendererRef ?? activeViewer)?.removeCustomPass?.(id); };
  const sayUnsupported = () => warnOnce(`createParticleSystem needs WebGPU, and this viewer draws with ${activeViewer.backend ?? 'something else'}. Nothing is drawn (supported: false).`);

  const simStage = new Float32Array(24);    // 96 bytes
  const renderStage = new Float32Array(16); // 64 bytes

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
      ],
      createResources({ device, bindGroupLayout, renderer }) {
        if (!rendererRef && renderer) rendererRef = renderer;
        const renderUniformBuf = device.createBuffer({
          label: `${sysId}.uniform.render`,
          size: renderStage.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const bindGroup = device.createBindGroup({
          label: `${sysId}.bg.render`,
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: sharedParticleBuf } },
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
        if (disposed || !resources?.renderUniformBuf) return;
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
        renderStage[15] = state.blend === 'additive' ? 1.0 : 0.0;

        queue.writeBuffer(resources.renderUniformBuf, 0, renderStage);
      },
      draw(pass, { resources }) {
        if (disposed || !resources?.bindGroup) return;
        pass.setBindGroup(1, resources.bindGroup);
        pass.draw(6, count, 0, 0);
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
        detach(renderId, computeId);
        attached = false;
        sharedParticleBuf = null;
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
      if (computeEntry) detach(computeId);
      sayUnsupported();
    }
    return attached;
  }

  if (opts.autoAttach !== false && supported) attach();
  else if (activeViewer && !supported) sayUnsupported();

  function setOrigin(pos) {
    if (!disposed) change({ origin: pos }, SETTINGS, 'setOrigin (particles)');
    return [...state.origin];
  }

  function burst(strength = 1.0) {
    if (disposed) return 0;
    if (!(Number.isFinite(strength) && strength > 0)) {
      warnOnce(`burst (particles) needs a number above 0, got ${strength}. Nothing bursts.`);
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
    detach(renderId, computeId);
    sharedParticleBuf = null;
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
    getState: () => ({ id: sysId, ...structuredClone(state), count, supported, attached, disposed, pendingBurst }),
    dispose,
  };
}

// ============================================================================
// 2. Thin 3D HRTF Spatial Audio Manager (`createSpatialAudio`)
// ============================================================================

function setAudioParam(param, value, now) {
  if (!param) return;
  if (typeof param.setValueAtTime === 'function') {
    param.setValueAtTime(value, now);
  } else if ('value' in param) {
    param.value = value;
  }
}

/** Stop or unplug a node, whatever state it is in. */
function quietly(node, ...calls) {
  for (const call of calls) try { node?.[call](); } catch { /* it never started, has ended, or is unplugged: nothing is left to do */ }
}

const PANNING = /* @__PURE__ */ (() => oneOf(['HRTF', 'equalpower']))();
const AUDIO_SETTINGS = /* @__PURE__ */ (() => ({ audioContext: ANYTHING, masterGain: numberFrom(0), panningModel: PANNING }))();
const EMITTER_SETTINGS = /* @__PURE__ */ (() => ({
  pos: TRIPLE, refDistance: numberFrom(0.01), maxDistance: numberFrom(0.01), rolloffFactor: numberFrom(0), distanceModel: oneOf(['linear', 'inverse', 'exponential']),
  panningModel: PANNING, coneInnerAngle: numberFrom(0, 360), coneOuterAngle: numberFrom(0, 360), coneOuterGain: numberFrom(0, 1), gain: numberFrom(0),
}))();
const TONE_SETTINGS = /* @__PURE__ */ (() => ({
  id: ANYTHING, pos: TRIPLE, frequency: numberFrom(0), detune: numberFrom(), type: oneOf(['sine', 'square', 'sawtooth', 'triangle']), duration: numberFrom(0.02),
  attack: numberFrom(0), release: numberFrom(0), gain: numberFrom(0),
}))();
const BUFFER_SETTINGS = /* @__PURE__ */ (() => ({ loop: ANYTHING, playbackRate: numberFrom(0.05), gain: numberFrom(0), offset: numberFrom(0), duration: numberFrom(0.001) }))();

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
 */
export function createSpatialAudio(opts = {}) {
  const { audioContext, masterGain = 0.85, panningModel: defaultPanningModel = 'HRTF' } = readOptions(opts, AUDIO_SETTINGS, 'createSpatialAudio options');
  let ctx = audioContext ?? null;
  let ownsContext = !ctx;
  let masterGainNode = null;
  let masterGainValue = masterGain;
  let disposed = false;

  const emitters = new Map();
  const activeSources = new Set();
  const listenerState = {
    pos: [0, 0, 0],
    forward: [0, 0, -1],
    up: [0, 1, 0],
  };

  function getAudioContextCtor() {
    if (typeof globalThis === 'undefined') return null;
    return globalThis.AudioContext ?? globalThis.webkitAudioContext ?? null;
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
        warnOnce(`createSpatialAudio: the browser gave no AudioContext (${e.message}). Nothing sounds.`);
        return null;
      }
    }
    if (!masterGainNode && ctx && typeof ctx.createGain === 'function') {
      masterGainNode = ctx.createGain();
      masterGainNode.gain.value = masterGainValue;
      masterGainNode.connect(ctx.destination);
      applyListenerToContext();
      // Hydrate any emitters created before context woke up
      for (const em of emitters.values()) {
        attachEmitterNodes(em);
      }
    }
    return ctx;
  }

  function applyListenerToContext() {
    if (!ctx || !ctx.listener) return;
    const l = ctx.listener;
    const now = ctx.currentTime ?? 0;
    const [px, py, pz] = listenerState.pos;
    const [fx, fy, fz] = listenerState.forward;
    const [ux, uy, uz] = listenerState.up;

    if (l.positionX) {
      setAudioParam(l.positionX, px, now);
      setAudioParam(l.positionY, py, now);
      setAudioParam(l.positionZ, pz, now);
    } else if (typeof l.setPosition === 'function') {
      l.setPosition(px, py, pz);
    }

    if (l.forwardX && l.upX) {
      setAudioParam(l.forwardX, fx, now);
      setAudioParam(l.forwardY, fy, now);
      setAudioParam(l.forwardZ, fz, now);
      setAudioParam(l.upX, ux, now);
      setAudioParam(l.upY, uy, now);
      setAudioParam(l.upZ, uz, now);
    } else if (typeof l.setOrientation === 'function') {
      l.setOrientation(fx, fy, fz, ux, uy, uz);
    }
  }

  function applyEmitterPosToNode(em) {
    if (!em.panner || !ctx) return;
    const now = ctx.currentTime ?? 0;
    const [x, y, z] = em.pos;
    if (em.panner.positionX) {
      setAudioParam(em.panner.positionX, x, now);
      setAudioParam(em.panner.positionY, y, now);
      setAudioParam(em.panner.positionZ, z, now);
    } else if (typeof em.panner.setPosition === 'function') {
      em.panner.setPosition(x, y, z);
    }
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
    gainNode.gain.value = em.gain;
    gainNode.connect(panner);
    panner.connect(masterGainNode);

    em.panner = panner;
    em.gainNode = gainNode;
    applyEmitterPosToNode(em);
  }

  function setListener(pos, forward, up) {
    const o = readOptions({ pos, forward, up }, { pos: TRIPLE, forward: DIRECTION, up: DIRECTION }, 'setListener (audio)');
    if (o.pos) listenerState.pos = normalizeVec3(o.pos);
    for (const key of ['forward', 'up']) if (o[key]) listenerState[key] = safeNormalizeVec3(o[key], listenerState[key]);
    applyListenerToContext();
    return structuredClone(listenerState);
  }

  function createEmitter(id, emOpts = {}) {
    const key = String(id);
    if (emitters.has(key)) {
      removeEmitter(key);
    }
    const em = {
      id: key, refDistance: 1, maxDistance: 100, rolloffFactor: 1, distanceModel: 'inverse', panningModel: defaultPanningModel,
      coneInnerAngle: 360, coneOuterAngle: 360, coneOuterGain: 0, gain: 1,
      ...readOptions(emOpts, EMITTER_SETTINGS, `createEmitter("${key}")`),
      panner: null, gainNode: null,
    };
    em.pos = normalizeVec3(em.pos, [0, 0, 0]);

    emitters.set(key, em);
    if (ensureContext()) {
      attachEmitterNodes(em);
    }

    return {
      id: key,
      get pos() { return [...em.pos]; },
      setPos: (nextPos) => updateEmitterPos(key, nextPos),
      setGain: (g) => {
        em.gain = readOptions({ gain: g }, EMITTER_SETTINGS, `emitter "${key}" setGain`).gain ?? em.gain;
        if (em.gainNode && ctx) setAudioParam(em.gainNode.gain, em.gain, ctx.currentTime ?? 0);
      },
      playTone: (toneOpts) => playTone(key, toneOpts),
      playBuffer: (buffer, playOpts) => playBuffer(key, buffer, playOpts),
      dispose: () => removeEmitter(key),
    };
  }

  function updateEmitterPos(id, pos) {
    const em = emitters.get(String(id));
    if (!em) return false;
    em.pos = normalizeVec3(readOptions({ pos }, EMITTER_SETTINGS, `emitter "${id}" setPos`).pos, em.pos);
    applyEmitterPosToNode(em);
    return true;
  }

  function removeEmitter(id) {
    const key = String(id);
    const em = emitters.get(key);
    if (!em) return false;
    quietly(em.gainNode, 'disconnect');
    quietly(em.panner, 'disconnect');
    em.gainNode = null;
    em.panner = null;
    emitters.delete(key);
    return true;
  }

  function emitterFor(id, pos) {
    const key = String(id ?? '__default__');
    if (!emitters.has(key)) createEmitter(key, { pos });
    else if (pos) updateEmitterPos(key, pos);
    return emitters.get(key);
  }

  /** The context to play in, woken up, or null where nothing can sound. */
  function wakeUp(em, makes) {
    const ac = ensureContext();
    if (!ac || !em.gainNode || typeof ac[makes] !== 'function') return null;
    if (ac.state === 'suspended' && typeof ac.resume === 'function') ac.resume().catch(() => { /* sound is allowed after a click; resume() tells when it is */ });
    return ac;
  }

  /** Let a source play until it ends or is stopped. */
  function track(source, after) {
    activeSources.add(source);
    const end = () => { activeSources.delete(source); quietly(source, 'disconnect'); quietly(after, 'disconnect'); };
    source.onended = end;
    return () => { quietly(source, 'stop'); end(); };
  }

  function playTone(idOrOpts, toneOpts = {}) {
    if (disposed) return { playing: false, stop() {} };
    const given = idOrOpts && typeof idOrOpts === 'object' ? idOrOpts : { ...toneOpts, id: idOrOpts };
    const t = readOptions(given, TONE_SETTINGS, 'playTone options');
    const em = emitterFor(t.id, t.pos);
    const ac = wakeUp(em, 'createOscillator');
    if (!ac) return { playing: false, headless: true, emitterId: em.id, stop() {} };

    const now = ac.currentTime ?? 0;
    const duration = t.duration ?? 0.35;
    const attack = Math.min(duration * 0.45, Math.max(0.004, t.attack ?? 0.015));
    const release = Math.min(duration * 0.65, Math.max(0.01, t.release ?? Math.min(0.12, duration * 0.4)));
    const peakGain = Math.max(0.0001, t.gain ?? 0.35);

    const osc = ac.createOscillator();
    osc.type = t.type ?? 'sine';
    osc.frequency.setValueAtTime(t.frequency ?? 440, now);
    if (t.detune !== undefined && osc.detune) {
      osc.detune.setValueAtTime(t.detune, now);
    }

    const env = ac.createGain();
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peakGain, now + attack);
    env.gain.setValueAtTime(peakGain, now + Math.max(attack, duration - release));
    env.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(env);
    env.connect(em.gainNode);

    const stop = track(osc, env);
    osc.start(now);
    osc.stop(now + duration + 0.02);

    return { playing: true, emitterId: em.id, oscillator: osc, stop };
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

    const stop = track(src, gainNode);
    const now = ac.currentTime ?? 0;
    src.start(now, o.offset ?? 0, ...(o.duration === undefined ? [] : [o.duration]));

    return { playing: true, emitterId: em.id, source: src, stop };
  }

  function setMasterGain(value) {
    masterGainValue = readOptions({ masterGain: value }, AUDIO_SETTINGS, 'setMasterGain').masterGain ?? masterGainValue;
    if (masterGainNode && ctx) {
      setAudioParam(masterGainNode.gain, masterGainValue, ctx.currentTime ?? 0);
    }
  }

  async function resume() {
    const ac = ensureContext();
    if (ac && typeof ac.resume === 'function') {
      try { await ac.resume(); return true; } catch { return false; /* the caller is told, and can try again after a click */ }
    }
    return false;
  }

  async function suspend() {
    if (ctx && typeof ctx.suspend === 'function') {
      try { await ctx.suspend(); return true; } catch { return false; /* the caller is told */ }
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
    quietly(masterGainNode, 'disconnect');
    masterGainNode = null;
    if (ownsContext) ctx?.close?.().catch(() => { /* it is closed already */ });
    ctx = null;
  }

  return {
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
}

export default {
  createParticleSystem,
  createSpatialAudio,
  PARTICLE_PRESETS,
};
