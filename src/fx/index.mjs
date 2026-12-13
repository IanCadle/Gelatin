// @gelatin/engine/fx — Zero-dependency ergonomic GPU Particles & 3D HRTF Spatial Audio.
// 100% baseline WebGPU 1.0 compatible, safe in headless/Node and non-Audio browsers.

function fxMulberry32(seed) {
  let state = (seed >>> 0) || 0x9e3779b9;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Standard CSS Level 4 named colors (24-bit sRGB hex)
const CSS_NAMED_COLORS = Object.freeze({
  aliceblue: 0xf0f8ff, antiquewhite: 0xfaebd7, aqua: 0x00ffff, aquamarine: 0x7fffd4,
  azure: 0xf0ffff, beige: 0xf5f5dc, bisque: 0xffe4c4, black: 0x000000,
  blanchedalmond: 0xffebcd, blue: 0x0000ff, blueviolet: 0x8a2be2, brown: 0xa52a2a,
  burlywood: 0xdeb887, cadetblue: 0x5f9ea0, chartreuse: 0x7fff00, chocolate: 0xd2691e,
  coral: 0xff7f50, cornflowerblue: 0x6495ed, cornsilk: 0xfff8dc, crimson: 0xdc143c,
  cyan: 0x00ffff, darkblue: 0x00008b, darkcyan: 0x008b8b, darkgoldenrod: 0xb8860b,
  darkgray: 0xa9a9a9, darkgreen: 0x006400, darkgrey: 0xa9a9a9, darkkhaki: 0xbdb76b,
  darkmagenta: 0x8b008b, darkolivegreen: 0x556b2f, darkorange: 0xff8c00, darkorchid: 0x9932cc,
  darkred: 0x8b0000, darksalmon: 0xe9967a, darkseagreen: 0x8fbc8f, darkslateblue: 0x483d8b,
  darkslategray: 0x2f4f4f, darkslategrey: 0x2f4f4f, darkturquoise: 0x00ced1, darkviolet: 0x9400d3,
  deeppink: 0xff1493, deepskyblue: 0x00bfff, dimgray: 0x696969, dimgrey: 0x696969,
  dodgerblue: 0x1e90ff, firebrick: 0xb22222, floralwhite: 0xfffaf0, forestgreen: 0x228b22,
  fuchsia: 0xff00ff, gainsboro: 0xdcdcdc, ghostwhite: 0xf8f8ff, gold: 0xffd700,
  goldenrod: 0xdaa520, gray: 0x808080, green: 0x008000, greenyellow: 0xadff2f,
  grey: 0x808080, honeydew: 0xf0fff0, hotpink: 0xff69b4, indianred: 0xcd5c5c,
  indigo: 0x4b0082, ivory: 0xfffff0, khaki: 0xf0e68c, lavender: 0xe6e6fa,
  lavenderblush: 0xfff0f5, lawngreen: 0x7cfc00, lemonchiffon: 0xfffacd, lightblue: 0xadd8e6,
  lightcoral: 0xf08080, lightcyan: 0xe0ffff, lightgoldenrodyellow: 0xfafad2, lightgray: 0xd3d3d3,
  lightgreen: 0x90ee90, lightgrey: 0xd3d3d3, lightpink: 0xffb6c1, lightsalmon: 0xffa07a,
  lightseagreen: 0x20b2aa, lightskyblue: 0x87cefa, lightslategray: 0x778899, lightslategrey: 0x778899,
  lightsteelblue: 0xb0c4de, lightyellow: 0xffffe0, lime: 0x00ff00, limegreen: 0x32cd32,
  linen: 0xfaf0e6, magenta: 0xff00ff, maroon: 0x800000, mediumaquamarine: 0x66cdaa,
  mediumblue: 0x0000cd, mediumorchid: 0xba55d3, mediumpurple: 0x9370db, mediumseagreen: 0x3cb371,
  mediumslateblue: 0x7b68ee, mediumspringgreen: 0x00fa9a, mediumturquoise: 0x48d1cc, mediumvioletred: 0xc71585,
  midnightblue: 0x191970, mintcream: 0xf5fffa, mistyrose: 0xffe4e1, moccasin: 0xffe4b5,
  navajowhite: 0xffdead, navy: 0x000080, oldlace: 0xfdf5e6, olive: 0x808000,
  olivedrab: 0x6b8e23, orange: 0xffa500, orangered: 0xff4500, orchid: 0xda70d6,
  palegoldenrod: 0xeee8aa, palegreen: 0x98fb98, paleturquoise: 0xafeeee, palevioletred: 0xdb7093,
  papayawhip: 0xffefd5, peachpuff: 0xffdab9, peru: 0xcd853f, pink: 0xffc0cb,
  plum: 0xdda0dd, powderblue: 0xb0e0e6, purple: 0x800080, rebeccapurple: 0x663399,
  red: 0xff0000, rosybrown: 0xbc8f8f, royalblue: 0x4169e1, saddlebrown: 0x8b4513,
  salmon: 0xfa8072, sandybrown: 0xf4a460, seagreen: 0x2e8b57, seashell: 0xfff5ee,
  sienna: 0xa0522d, silver: 0xc0c0c0, skyblue: 0x87ceeb, slateblue: 0x6a5acd,
  slategray: 0x708090, slategrey: 0x708090, snow: 0xfffafa, springgreen: 0x00ff7f,
  steelblue: 0x4682b4, tan: 0xd2b48c, teal: 0x008080, thistle: 0xd8bfd8,
  tomato: 0xff6347, turquoise: 0x40e0d0, violet: 0xee82ee, wheat: 0xf5deb3,
  white: 0xffffff, whitesmoke: 0xf5f5f5, yellow: 0xffff00, yellowgreen: 0x9acd32,
});

const HEX_COLOR_RE = /^#?(?:[0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})$/i;
const RGB_COLOR_RE = /^rgba?\(\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)(?:\s*[,/]\s*[0-9.]+%?)?\s*\)$/i;

function srgbToLin(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
function hexIntToLin(hex) {
  return [
    srgbToLin(((hex >> 16) & 255) / 255),
    srgbToLin(((hex >> 8) & 255) / 255),
    srgbToLin((hex & 255) / 255),
  ];
}

function parseColorLinear(input, fallback = [1, 1, 1], allowHdr = true) {
  if (input === null || input === undefined) return [fallback[0], fallback[1], fallback[2]];
  if (typeof input === 'number') {
    if (!Number.isFinite(input)) throw new Error(`Invalid color number: ${input}`);
    return hexIntToLin(input);
  }
  if (typeof input === 'string') {
    const raw = input.trim();
    const lower = raw.toLowerCase();
    if (Object.prototype.hasOwnProperty.call(CSS_NAMED_COLORS, lower)) {
      return hexIntToLin(CSS_NAMED_COLORS[lower]);
    }
    if (HEX_COLOR_RE.test(raw)) {
      let s = raw.replace(/^#/, '');
      if (s.length === 3 || s.length === 4) {
        s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
      }
      return [
        srgbToLin(parseInt(s.slice(0, 2), 16) / 255),
        srgbToLin(parseInt(s.slice(2, 4), 16) / 255),
        srgbToLin(parseInt(s.slice(4, 6), 16) / 255),
      ];
    }
    const rgbMatch = RGB_COLOR_RE.exec(raw);
    if (rgbMatch) {
      const ch = [rgbMatch[1], rgbMatch[2], rgbMatch[3]].map((tok) => {
        const v = tok.endsWith('%') ? parseFloat(tok) / 100 : parseFloat(tok) / 255;
        if (!Number.isFinite(v)) throw new Error(`Invalid color "${input}"`);
        return srgbToLin(Math.max(0, Math.min(1, v)));
      });
      return ch;
    }
    throw new Error(
      `Invalid color "${input}". Expected hex ("#ff8800"), CSS named color ("orange"), "rgb(r, g, b)", 0xRRGGBB number, or [r, g, b] array.`,
    );
  }
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    const r = Number(input[0] ?? fallback[0]);
    const g = Number(input[1] ?? fallback[1]);
    const b = Number(input[2] ?? fallback[2]);
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      throw new Error(`Invalid color array: [${input[0]}, ${input[1]}, ${input[2]}] (must be finite numbers)`);
    }
    return (!allowHdr && (r > 1.01 || g > 1.01 || b > 1.01))
      ? [srgbToLin(Math.min(1, Math.max(0, r / 255))), srgbToLin(Math.min(1, Math.max(0, g / 255))), srgbToLin(Math.min(1, Math.max(0, b / 255)))]
      : [r, g, b];
  }
  throw new Error(`Invalid color value (${typeof input}). Expected hex string, CSS color name, rgb(...), 0xRRGGBB number, or [r, g, b].`);
}

function closestMatch(input, valid) {
  const low = String(input).toLowerCase();
  let best = null, bestScore = Infinity;
  for (const cand of valid) {
    const cl = cand.toLowerCase();
    if (cl === low) return cand;
    // Simple Levenshtein distance
    const m = low.length, n = cl.length;
    const dp = new Uint16Array(n + 1);
    for (let j = 0; j <= n; j++) dp[j] = j;
    for (let i = 1; i <= m; i++) {
      let prev = dp[0];
      dp[0] = i;
      for (let j = 1; j <= n; j++) {
        const tmp = dp[j];
        dp[j] = low[i - 1] === cl[j - 1] ? prev : 1 + Math.min(prev, dp[j], dp[j - 1]);
        prev = tmp;
      }
    }
    if (dp[n] < bestScore) { bestScore = dp[n]; best = cand; }
  }
  return bestScore <= 3 ? best : null;
}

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
  return select(fallback, v * inverseSqrt(d), d > 1e-10);
}
`;

// ============================================================================
// 1. High-Level Ergonomic GPU Particle System (`createParticleSystem`)
// ============================================================================

export const PARTICLE_STRIDE_FLOATS = 8; // pos.xyz + life (16 B), vel.xyz + maxLife (16 B) = 32 B/particle
export const PARTICLE_STRIDE_BYTES = 32;

export const PARTICLE_PRESETS = Object.freeze({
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
});

const VALID_PRESETS = Object.freeze(Object.keys(PARTICLE_PRESETS));
const VALID_BLENDS = Object.freeze(['additive', 'alpha', 'premultiplied']);

function validatePresetName(preset) {
  if (preset === undefined || preset === null) return 'sparks';
  if (typeof preset === 'string' && Object.prototype.hasOwnProperty.call(PARTICLE_PRESETS, preset)) {
    return preset;
  }
  const sug = closestMatch(preset, VALID_PRESETS);
  throw new Error(
    `Unknown particle preset "${preset}". Valid presets: ${VALID_PRESETS.join(', ')}.${sug ? ` Did you mean "${sug}"?` : ''}`,
  );
}

function validateBlendMode(blend) {
  if (typeof blend === 'string' && VALID_BLENDS.includes(blend)) return blend;
  const sug = closestMatch(blend, VALID_BLENDS);
  throw new Error(
    `Unknown particle blend mode "${blend}". Valid blend modes: ${VALID_BLENDS.join(', ')}.${sug ? ` Did you mean "${sug}"?` : ''}`,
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

export const PARTICLE_RENDER_WGSL = /* wgsl */ `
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
`;

let nextParticleSysId = 1;
const warnedUnsupportedViewers = new WeakSet();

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
  const nextRand = fxMulberry32(seed);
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

function warnUnsupportedOnce(v) {
  if (!v || typeof v !== 'object') return;
  if (warnedUnsupportedViewers.has(v)) return;
  warnedUnsupportedViewers.add(v);
  console?.warn?.(
    `[Gelatin4/fx] createParticleSystem requires the WebGPU backend (active backend: "${v.backend ?? 'unknown'}"). Returning an inactive handle with supported: false.`,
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

  const presetName = validatePresetName(opts.preset);
  const base = PARTICLE_PRESETS[presetName];
  const blend = opts.blend !== undefined ? validateBlendMode(opts.blend) : base.blend;

  let count = 8192;
  if (opts.count !== undefined) {
    const rawCount = Number(opts.count);
    if (!Number.isFinite(rawCount)) {
      throw new RangeError(`Invalid particle count "${opts.count}" (expected finite number in 64..1000000).`);
    }
    const floored = Math.floor(rawCount);
    count = Math.max(64, Math.min(1_000_000, floored));
    if (floored !== count) {
      console?.warn?.(
        `[Gelatin4/fx] Particle count ${floored} clamped to ${count} (supported range: 64..1000000).`,
      );
    }
  }
  const seed = (opts.seed ?? (nextParticleSysId * 1337)) >>> 0;

  const state = {
    preset: presetName,
    mode: base.mode,
    blend,
    origin: normalizeVec3(opts.origin, base.origin),
    spread: normalizeVec3(opts.spread, base.spread),
    gravity: normalizeGravity(opts.gravity, base.gravity),
    curlStrength: opts.curlStrength ?? base.curlStrength,
    speedMin: opts.speedMin ?? base.speedMin,
    speedMax: opts.speedMax ?? base.speedMax,
    drag: opts.drag ?? base.drag,
    colorStart: parseColorLinear(opts.colorStart, base.colorStart, true),
    colorEnd: parseColorLinear(opts.colorEnd, base.colorEnd, true),
    size: opts.size ?? base.size,
    lifeMin: Math.max(0.05, opts.lifeMin ?? base.lifeMin),
    lifeMax: Math.max(0.06, opts.lifeMax ?? base.lifeMax),
    hdrGain: opts.hdrGain ?? base.hdrGain,
    stretch: opts.stretch ?? base.stretch,
    softness: opts.softness ?? base.softness,
    opacity: opts.opacity ?? base.opacity,
    growOverLife: opts.growOverLife ?? base.growOverLife,
    twinkle: opts.twinkle ?? base.twinkle,
    floorY: normalizeFloorY(opts.floorY),
    paused: false,
  };
  if (state.lifeMax < state.lifeMin) state.lifeMax = state.lifeMin + 0.1;

  let activeViewer = viewer ?? null;
  let pendingBurst = 0;
  let burstFlag = false;
  let disposed = false;
  let attached = false;
  let supported = checkWebGPUSupport(activeViewer);
  let rendererRef = null;
  let sharedParticleBuf = null;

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
    if (rendererRef && typeof rendererRef.removeCustomPass === 'function') {
      rendererRef.removeCustomPass(renderId);
    } else if (typeof activeViewer.removeCustomPass === 'function') {
      activeViewer.removeCustomPass(renderId);
    }
    const entry = activeViewer.addRenderPass(buildRenderPassDesc());
    if (!entry) attached = false;
  }

  function attach(targetViewer) {
    if (disposed) return false;
    if (targetViewer !== undefined) {
      if (attached && targetViewer !== activeViewer) {
        if (rendererRef && typeof rendererRef.removeCustomPass === 'function') {
          rendererRef.removeCustomPass(renderId);
          rendererRef.removeCustomPass(computeId);
        } else if (activeViewer && typeof activeViewer.removeCustomPass === 'function') {
          activeViewer.removeCustomPass(renderId);
          activeViewer.removeCustomPass(computeId);
        }
        attached = false;
        sharedParticleBuf = null;
        rendererRef = null;
      }
      activeViewer = targetViewer ?? null;
    }
    if (attached) return true;
    supported = checkWebGPUSupport(activeViewer);
    if (!supported) {
      if (activeViewer) warnUnsupportedOnce(activeViewer);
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
      if (computeEntry && typeof activeViewer.removeCustomPass === 'function') {
        activeViewer.removeCustomPass(computeId);
      }
      warnUnsupportedOnce(activeViewer);
    }
    return attached;
  }

  if (opts.autoAttach !== false) {
    if (supported) {
      attach();
    } else if (activeViewer) {
      warnUnsupportedOnce(activeViewer);
    }
  } else if (activeViewer && !supported) {
    warnUnsupportedOnce(activeViewer);
  }

  function setOrigin(pos) {
    if (disposed) return [...state.origin];
    const next = normalizeVec3(pos, state.origin);
    state.origin[0] = next[0];
    state.origin[1] = next[1];
    state.origin[2] = next[2];
    return [...state.origin];
  }

  function burst(strength = 1.0) {
    if (disposed) return 0;
    const s = Math.max(0.05, Number(strength) || 1.0);
    pendingBurst = Math.max(pendingBurst, s);
    burstFlag = true;
    return pendingBurst;
  }

  function updateOptions(patch = {}) {
    if (disposed || !patch || typeof patch !== 'object') return;
    const prevBlend = state.blend;
    if (patch.preset !== undefined) {
      const nextPreset = validatePresetName(patch.preset);
      const p = PARTICLE_PRESETS[nextPreset];
      state.preset = nextPreset;
      state.mode = p.mode;
      state.blend = p.blend;
      state.spread = [...p.spread];
      state.gravity = [...p.gravity];
      state.curlStrength = p.curlStrength;
      state.speedMin = p.speedMin;
      state.speedMax = p.speedMax;
      state.drag = p.drag;
      state.colorStart = [...p.colorStart];
      state.colorEnd = [...p.colorEnd];
      state.size = p.size;
      state.lifeMin = p.lifeMin;
      state.lifeMax = p.lifeMax;
      state.hdrGain = p.hdrGain;
      state.stretch = p.stretch;
      state.softness = p.softness;
      state.opacity = p.opacity;
      state.growOverLife = p.growOverLife;
      state.twinkle = p.twinkle;
    }
    if (patch.blend !== undefined) state.blend = validateBlendMode(patch.blend);
    if (patch.origin !== undefined) setOrigin(patch.origin);
    if (patch.spread !== undefined) state.spread = normalizeVec3(patch.spread, state.spread);
    if (patch.gravity !== undefined) state.gravity = normalizeGravity(patch.gravity, state.gravity);
    if (patch.curlStrength !== undefined) state.curlStrength = Number(patch.curlStrength);
    if (patch.speedMin !== undefined) state.speedMin = Number(patch.speedMin);
    if (patch.speedMax !== undefined) state.speedMax = Number(patch.speedMax);
    if (patch.drag !== undefined) state.drag = Math.max(0, Number(patch.drag));
    if (patch.colorStart !== undefined) state.colorStart = parseColorLinear(patch.colorStart, state.colorStart, true);
    if (patch.colorEnd !== undefined) state.colorEnd = parseColorLinear(patch.colorEnd, state.colorEnd, true);
    if (patch.size !== undefined) state.size = Math.max(0.001, Number(patch.size));
    if (patch.lifeMin !== undefined) state.lifeMin = Math.max(0.05, Number(patch.lifeMin));
    if (patch.lifeMax !== undefined) state.lifeMax = Math.max(state.lifeMin + 0.01, Number(patch.lifeMax));
    if (patch.hdrGain !== undefined) state.hdrGain = Math.max(0.01, Number(patch.hdrGain));
    if (patch.stretch !== undefined) state.stretch = Math.max(0, Number(patch.stretch));
    if (patch.softness !== undefined) state.softness = Math.max(0.01, Number(patch.softness));
    if (patch.opacity !== undefined) state.opacity = Math.max(0, Math.min(1, Number(patch.opacity)));
    if (patch.growOverLife !== undefined) state.growOverLife = Number(patch.growOverLife);
    if (patch.twinkle !== undefined) state.twinkle = Math.max(0, Math.min(1, Number(patch.twinkle)));
    if (patch.floorY !== undefined) state.floorY = normalizeFloorY(patch.floorY);

    if (attached && state.blend !== prevBlend) {
      rebuildRenderPass();
    }
  }

  function pause() { state.paused = true; }
  function resume() { state.paused = false; }

  function dispose() {
    if (disposed) return;
    disposed = true;
    attached = false;
    if (rendererRef && typeof rendererRef.removeCustomPass === 'function') {
      rendererRef.removeCustomPass(renderId);
      rendererRef.removeCustomPass(computeId);
    } else if (activeViewer && typeof activeViewer.removeCustomPass === 'function') {
      activeViewer.removeCustomPass(renderId);
      activeViewer.removeCustomPass(computeId);
    }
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
    getState: () => ({
      id: sysId,
      preset: state.preset,
      mode: state.mode,
      blend: state.blend,
      count,
      supported,
      attached,
      disposed,
      paused: state.paused,
      origin: [...state.origin],
      spread: [...state.spread],
      gravity: [...state.gravity],
      curlStrength: state.curlStrength,
      speedMin: state.speedMin,
      speedMax: state.speedMax,
      drag: state.drag,
      colorStart: [...state.colorStart],
      colorEnd: [...state.colorEnd],
      size: state.size,
      lifeMin: state.lifeMin,
      lifeMax: state.lifeMax,
      hdrGain: state.hdrGain,
      stretch: state.stretch,
      softness: state.softness,
      opacity: state.opacity,
      growOverLife: state.growOverLife,
      twinkle: state.twinkle,
      floorY: state.floorY,
      pendingBurst,
    }),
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
  const defaultPanningModel = opts.panningModel ?? 'HRTF';
  let ctx = opts.audioContext ?? null;
  let ownsContext = !opts.audioContext;
  let masterGainNode = null;
  let masterGainValue = Math.max(0, opts.masterGain ?? 0.85);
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
      } catch {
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
    const p = normalizeVec3(pos, listenerState.pos);
    const f = forward !== undefined && forward !== null
      ? safeNormalizeVec3(normalizeVec3(forward, listenerState.forward), listenerState.forward)
      : [...listenerState.forward];
    const u = up !== undefined && up !== null
      ? safeNormalizeVec3(normalizeVec3(up, listenerState.up), listenerState.up)
      : [...listenerState.up];
    listenerState.pos = p;
    listenerState.forward = f;
    listenerState.up = u;
    applyListenerToContext();
    return { pos: [...p], forward: [...f], up: [...u] };
  }

  function createEmitter(id, emOpts = {}) {
    const key = String(id);
    if (emitters.has(key)) {
      removeEmitter(key);
    }
    const em = {
      id: key,
      pos: normalizeVec3(emOpts.pos, [0, 0, 0]),
      refDistance: Math.max(0.01, emOpts.refDistance ?? 1.0),
      maxDistance: Math.max(1.0, emOpts.maxDistance ?? 100.0),
      rolloffFactor: Math.max(0, emOpts.rolloffFactor ?? 1.0),
      distanceModel: emOpts.distanceModel ?? 'inverse',
      panningModel: emOpts.panningModel ?? defaultPanningModel,
      coneInnerAngle: emOpts.coneInnerAngle ?? 360,
      coneOuterAngle: emOpts.coneOuterAngle ?? 360,
      coneOuterGain: emOpts.coneOuterGain ?? 0,
      gain: Math.max(0, emOpts.gain ?? 1.0),
      panner: null,
      gainNode: null,
    };

    emitters.set(key, em);
    if (ensureContext()) {
      attachEmitterNodes(em);
    }

    return {
      id: key,
      get pos() { return [...em.pos]; },
      setPos: (nextPos) => updateEmitterPos(key, nextPos),
      setGain: (g) => {
        em.gain = Math.max(0, Number(g) || 0);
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
    const next = normalizeVec3(pos, em.pos);
    em.pos[0] = next[0];
    em.pos[1] = next[1];
    em.pos[2] = next[2];
    applyEmitterPosToNode(em);
    return true;
  }

  function removeEmitter(id) {
    const key = String(id);
    const em = emitters.get(key);
    if (!em) return false;
    try { em.gainNode?.disconnect(); } catch {}
    try { em.panner?.disconnect(); } catch {}
    em.gainNode = null;
    em.panner = null;
    emitters.delete(key);
    return true;
  }

  function resolveEmitterForPlay(idOrOpts, maybeOpts) {
    if (idOrOpts && typeof idOrOpts === 'object') {
      const key = String(idOrOpts.id ?? '__default__');
      if (!emitters.has(key)) createEmitter(key, { pos: idOrOpts.pos ?? [0, 0, 0] });
      else if (idOrOpts.pos) updateEmitterPos(key, idOrOpts.pos);
      return { em: emitters.get(key), opts: idOrOpts };
    }
    const key = String(idOrOpts ?? '__default__');
    if (!emitters.has(key)) createEmitter(key, {});
    return { em: emitters.get(key), opts: maybeOpts ?? {} };
  }

  function playTone(idOrOpts, toneOpts = {}) {
    if (disposed) return { playing: false, stop() {} };
    const { em, opts: t } = resolveEmitterForPlay(idOrOpts, toneOpts);
    const ac = ensureContext();
    if (!ac || !em.gainNode || typeof ac.createOscillator !== 'function') {
      return { playing: false, headless: true, emitterId: em.id, stop() {} };
    }

    if (ac.state === 'suspended' && typeof ac.resume === 'function') {
      ac.resume().catch(() => {});
    }

    const now = ac.currentTime ?? 0;
    const duration = Math.max(0.02, t.duration ?? 0.35);
    const attack = Math.min(duration * 0.45, Math.max(0.004, t.attack ?? 0.015));
    const release = Math.min(duration * 0.65, Math.max(0.01, t.release ?? Math.min(0.12, duration * 0.4)));
    const peakGain = Math.max(0.0001, t.gain ?? 0.35);

    const osc = ac.createOscillator();
    osc.type = t.type ?? 'sine';
    osc.frequency.setValueAtTime(Math.max(20, t.frequency ?? 440), now);
    if (t.detune !== undefined && osc.detune) {
      osc.detune.setValueAtTime(Number(t.detune), now);
    }

    const env = ac.createGain();
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peakGain, now + attack);
    env.gain.setValueAtTime(peakGain, now + Math.max(attack, duration - release));
    env.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(env);
    env.connect(em.gainNode);

    const stop = () => {
      activeSources.delete(osc);
      try { osc.stop(); } catch {}
      try { osc.disconnect(); } catch {}
      try { env.disconnect(); } catch {}
    };

    activeSources.add(osc);
    osc.onended = () => {
      activeSources.delete(osc);
      try { osc.disconnect(); } catch {}
      try { env.disconnect(); } catch {}
    };
    osc.start(now);
    osc.stop(now + duration + 0.02);

    return { playing: true, emitterId: em.id, oscillator: osc, stop };
  }

  function playBuffer(id, audioBuffer, playOpts = {}) {
    if (disposed || !audioBuffer) return { playing: false, stop() {} };
    const key = String(id ?? '__default__');
    if (!emitters.has(key)) createEmitter(key, {});
    const em = emitters.get(key);
    const ac = ensureContext();
    if (!ac || !em.gainNode || typeof ac.createBufferSource !== 'function') {
      return { playing: false, headless: true, emitterId: em.id, stop() {} };
    }

    if (ac.state === 'suspended' && typeof ac.resume === 'function') {
      ac.resume().catch(() => {});
    }

    const src = ac.createBufferSource();
    src.buffer = audioBuffer;
    src.loop = Boolean(playOpts.loop);
    if (playOpts.playbackRate !== undefined && src.playbackRate) {
      src.playbackRate.value = Math.max(0.05, Number(playOpts.playbackRate));
    }

    const gainNode = ac.createGain();
    gainNode.gain.value = Math.max(0, playOpts.gain ?? 1.0);
    src.connect(gainNode);
    gainNode.connect(em.gainNode);

    const stop = () => {
      activeSources.delete(src);
      try { src.stop(); } catch {}
      try { src.disconnect(); } catch {}
      try { gainNode.disconnect(); } catch {}
    };

    activeSources.add(src);
    src.onended = () => {
      activeSources.delete(src);
      try { src.disconnect(); } catch {}
      try { gainNode.disconnect(); } catch {}
    };

    const now = ac.currentTime ?? 0;
    const offset = Math.max(0, playOpts.offset ?? 0);
    if (playOpts.duration !== undefined) {
      src.start(now, offset, Math.max(0.001, playOpts.duration));
    } else {
      src.start(now, offset);
    }

    return { playing: true, emitterId: em.id, source: src, stop };
  }

  function setMasterGain(value) {
    masterGainValue = Math.max(0, Number(value) || 0);
    if (masterGainNode && ctx) {
      setAudioParam(masterGainNode.gain, masterGainValue, ctx.currentTime ?? 0);
    }
  }

  async function resume() {
    const ac = ensureContext();
    if (ac && typeof ac.resume === 'function') {
      try { await ac.resume(); return true; } catch { return false; }
    }
    return false;
  }

  async function suspend() {
    if (ctx && typeof ctx.suspend === 'function') {
      try { await ctx.suspend(); return true; } catch { return false; }
    }
    return false;
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    for (const src of [...activeSources]) {
      try { src.stop(); } catch {}
      try { src.disconnect(); } catch {}
    }
    activeSources.clear();
    for (const id of [...emitters.keys()]) {
      removeEmitter(id);
    }
    try { masterGainNode?.disconnect(); } catch {}
    masterGainNode = null;
    if (ownsContext && ctx && typeof ctx.close === 'function') {
      try { ctx.close().catch(() => {}); } catch {}
    }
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
