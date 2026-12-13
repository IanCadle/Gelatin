// @gelatin/engine/gpu/shaders — 100% Baseline WebGPU-Compliant Cinema WGSL Shader Suite
// Zero optional features, zero float32-filterable, zero indirect-first-instance,
// strict vec4f/vec4u struct alignment, Reversed-Z main pass, forward-Z shadow pass.

export const FRAME_UNIFORM_BYTES = 1024;
export const MATERIAL_GPU_BYTES = 160;
export const CULL_UNIFORM_BYTES = 144;
export const BLOOM_UNIFORM_BYTES = 32;

export const AOV_MODES = Object.freeze({
  beauty: 0,
  albedo: 1,
  normal: 2,
  roughness: 3,
  curvature: 4,
  cavity: 5,
  depth: 6,
  pickId: 7,
});

export const ENV_MODES = Object.freeze({
  coastal: 0,
  dusk: 1,
  dawn: 2,
  night: 3,
  alpine: 4,
  studio: 5,
});

// Shared 6-wave directional Gerstner spectrum (1:1 parity between JS sampleOceanHeight & WATER_WGSL!)
// [dirX, dirZ, amplitude_m, wavelength_m, steepness, speedMult]
export const OCEAN_WAVES = Object.freeze([
  Object.freeze([ 0.860,  0.510, 0.220, 26.00, 0.36, 1.00]),
  Object.freeze([ 0.340,  0.940, 0.140, 15.50, 0.32, 1.08]),
  Object.freeze([-0.580,  0.815, 0.090,  9.20, 0.26, 1.15]),
  Object.freeze([ 0.960, -0.280, 0.055,  5.40, 0.22, 1.22]),
  Object.freeze([-0.250, -0.968, 0.032,  3.10, 0.18, 1.30]),
  Object.freeze([ 0.707, -0.707, 0.018,  1.85, 0.14, 1.40]),
]);

/**
 * Exact CPU mirror of WATER_WGSL Gerstner wave height for 1:1 buoyancy, shoreline & waterline parity.
 * @param {number} x World X (m)
 * @param {number} z World Z (m)
 * @param {number} [time=0] Time (s)
 * @param {number} [windSpeed=8.0] Wind speed (m/s)
 * @param {number} [waterLevel=0.0] Mean sea level Y (m)
 * @returns {number} Water surface Y height (m)
 */
export function sampleOceanHeight(x, z, time = 0, windSpeed = 8.0, waterLevel = 0.0) {
  const windScale = Math.max(0.15, Math.min(2.2, windSpeed / 8.0));
  const ampScale = Math.pow(windScale, 0.85);
  const spdScale = 0.7 + 0.3 * windScale;
  let y = waterLevel;
  for (let i = 0; i < OCEAN_WAVES.length; i++) {
    const wv = OCEAN_WAVES[i];
    const k = 6.283185307179586 / wv[3];
    const omega = Math.sqrt(9.81 * k) * wv[5] * spdScale;
    const phase = k * (wv[0] * x + wv[1] * z) - omega * time;
    y += wv[2] * ampScale * Math.sin(phase);
  }
  return y;
}

/**
 * Evaluates full Gerstner wave surface state (height, horizontal displacement, analytical normal).
 */
export function sampleOceanState(x, z, time = 0, windSpeed = 8.0, waterLevel = 0.0) {
  const windScale = Math.max(0.15, Math.min(2.2, windSpeed / 8.0));
  const ampScale = Math.pow(windScale, 0.85);
  const spdScale = 0.7 + 0.3 * windScale;
  let dispX = 0;
  let dispY = 0;
  let dispZ = 0;
  let dHdx = 0;
  let dHdz = 0;
  for (let i = 0; i < OCEAN_WAVES.length; i++) {
    const [dx, dz, a0, wl, steep, sm] = OCEAN_WAVES[i];
    const k = 6.283185307179586 / wl;
    const a = a0 * ampScale;
    const omega = Math.sqrt(9.81 * k) * sm * spdScale;
    const phase = k * (dx * x + dz * z) - omega * time;
    const s = Math.sin(phase);
    const c = Math.cos(phase);
    dispX += (steep * a) * dx * c;
    dispZ += (steep * a) * dz * c;
    dispY += a * s;
    dHdx += k * a * dx * c;
    dHdz += k * a * dz * c;
  }
  const nLen = Math.hypot(-dHdx, 1.0, -dHdz) || 1.0;
  return {
    height: waterLevel + dispY,
    displacement: [dispX, dispY, dispZ],
    normal: [-dHdx / nLen, 1.0 / nLen, -dHdz / nLen],
  };
}

// ============================================================================
// Shared WGSL Structs, Math, Physical Atmosphere, Studio Softboxes & Fog
// ============================================================================
export const COMMON_WGSL = /* wgsl */ `
const PI      : f32 = 3.14159265359;
const INV_PI  : f32 = 0.31830988618;
const TWO_PI  : f32 = 6.28318530718;

// 64 bytes (4 x vec4f)
struct PointLightGpu {
  posRange   : vec4f, // xyz = world pos, w = range (m)
  colorPower : vec4f, // rgb = linear color, w = power
  dirCos     : vec4f, // xyz = unit spot dir, w = cosOuter (-2.0 => omnidirectional point light)
  spotExtra  : vec4f, // x = cosInner, y = sourceRadius, z = flags, w = enabled (>0.5)
};

// 1024 bytes (16-byte aligned throughout — 100% mat4x4f / vec4f / vec4u!)
struct FrameUniforms {
  viewProj       : mat4x4f, // [0..63]
  invViewProj    : mat4x4f, // [64..127]
  shadowViewProj : mat4x4f, // [128..191]
  camPosTime     : vec4f,   // [192..207] xyz = camPos, w = timeSec
  camRightNear   : vec4f,   // [208..223] xyz = camRight * tan(fov/2) * aspect, w = near
  camUpFar       : vec4f,   // [224..239] xyz = camUp * tan(fov/2), w = far
  camFwdFov      : vec4f,   // [240..255] xyz = camFwd, w = fovYRad
  viewport       : vec4f,   // [256..271] x = w, y = h, z = 1/w, w = 1/h
  sunDirPower    : vec4f,   // [272..287] xyz = unit dir TOWARD sun, w = sun illuminance
  sunColorAmb    : vec4f,   // [288..303] rgb = linear sun color, w = ambient/IBL intensity
  skyZenith      : vec4f,   // [304..319] rgb = zenith color, w = cloudCoverage [0..1]
  skyHorizon     : vec4f,   // [320..335] rgb = horizon color, w = fogDensity
  groundFog      : vec4f,   // [336..351] rgb = ground bounce albedo, w = fogHeightFalloff
  waterWind      : vec4f,   // [352..367] x = waterLevelY, y = windSpeed, z = windDirX, w = windDirZ
  renderParams   : vec4f,   // [368..383] x = exposure, y = bloomStrength, z = bloomThreshold, w = vignette
  modeParams     : vec4u,   // [384..399] x = envMode(0..5), y = aovMode(0..7), z = lightCount(0..8), w = frameIndex
  studioBox0Pos  : vec4f,   // [400..415] xyz = unit dir to softbox 0, w = intensity
  studioBox0Col  : vec4f,   // [416..431] rgb = color, w = angularHalfWidth (rad)
  studioBox1Pos  : vec4f,   // [432..447] xyz = unit dir to softbox 1, w = intensity
  studioBox1Col  : vec4f,   // [448..463] rgb = color, w = angularHalfWidth (rad)
  studioBox2Pos  : vec4f,   // [464..479] xyz = unit dir to softbox 2, w = intensity
  studioBox2Col  : vec4f,   // [480..495] rgb = color, w = angularHalfWidth (rad)
  shadowParams   : vec4f,   // [496..511] x = shadowSize(2048), y = normalBias, z = depthBias, w = shadowStrength
  lights         : array<PointLightGpu, 8>, // [512..1023]
};

// 64 bytes — matches core/index.mjs packSceneV2 RenderInstanceGpu byte-for-byte!
struct RenderInstanceGpu {
  m0  : vec4f, // [0..15]  row 0 of 3x4 affine object->world
  m1  : vec4f, // [16..31] row 1
  m2  : vec4f, // [32..47] row 2
  ids : vec4u, // [48..63] x = meshSliceId, y = materialId, z = flagsLod, w = stablePickId
};

// 32 bytes — matches core/index.mjs packCompactScatter byte-for-byte!
struct CompactScatterRecord {
  posScale : vec4f, // [0..15]  xyz = world pos, w = uniform scale
  packed   : vec4u, // [16..31] x = snorm16(qx,qy), y = snorm16(qz,qw), z = archId|(matId<<16), w = seed|(bend<<16)
};

// 160 bytes (10 x vec4f) — matches packMaterialGpu byte-for-byte!
struct MaterialGpu {
  baseColorRough   : vec4f, // [0..15]   rgb = linear albedo tint, w = roughness [0.02..1]
  metalClearcoat   : vec4f, // [16..31]  x = metallic, y = clearcoat, z = clearcoatRough, w = ior
  emissiveStrength : vec4f, // [32..47]  rgb = linear emissive, w = emissiveIntensity
  texMapping       : vec4f, // [48..63]  x = texLayer (<0 solid), y = uvScale, z = triplanarWeight, w = normalStrength
  wearCavity       : vec4f, // [64..79]  x = edgeWearStrength, y = cavityDarken, z = edgeWearRoughDelta, w = aoStrength
  wearColorAniso   : vec4f, // [80..95]  rgb = edgeWearColor, w = anisotropy [-1..1]
  anisoParams      : vec4f, // [96..111] x = anisoMode(0=uv,1=radial,2=lathe), y = anisoAngleRad, z = shorelineWetness, w = mossTop
  optics           : vec4f, // [112..127] x = transmission, y = thickness(m), z = dispersion, w = alphaCutoff
  absorptionSss    : vec4f, // [128..143] rgb = Beer-Lambert absorption (1/m), w = sssWrap
  windFlags        : vec4f, // [144..159] x = windAmp, y = windFreq, z = doubleSided, w = flags
};

struct VertexIn {
  @location(0) position : vec3f,
  @location(1) normal   : vec3f,
  @location(2) uv       : vec2f,
  @location(3) attr     : vec4f, // x=curvature, y=cavityAO, z=windFactor, w=thickness
};

fn safeNormalize(v : vec3f, fallback : vec3f) -> vec3f {
  let d = dot(v, v);
  return select(fallback, v * inverseSqrt(d), d > 1e-10);
}

fn quatRotate(q : vec4f, v : vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn unpackScatterQuat(rec : CompactScatterRecord) -> vec4f {
  let qxy = unpack2x16snorm(rec.packed.x);
  let qzw = unpack2x16snorm(rec.packed.y);
  let q = vec4f(qxy.x, qxy.y, qzw.x, qzw.y);
  let l2 = dot(q, q);
  return select(vec4f(0.0, 0.0, 0.0, 1.0), q * inverseSqrt(l2), l2 > 1e-8);
}

fn transformInstancePos(inst : RenderInstanceGpu, p : vec3f) -> vec3f {
  let p4 = vec4f(p, 1.0);
  return vec3f(dot(inst.m0, p4), dot(inst.m1, p4), dot(inst.m2, p4));
}

fn transformInstanceNormal(inst : RenderInstanceGpu, n : vec3f) -> vec3f {
  let r0 = inst.m0.xyz;
  let r1 = inst.m1.xyz;
  let r2 = inst.m2.xyz;
  let c0 = cross(r1, r2);
  let c1 = cross(r2, r0);
  let c2 = cross(r0, r1);
  let detSign = select(1.0, -1.0, dot(r0, c0) < 0.0);
  return safeNormalize(vec3f(dot(c0, n), dot(c1, n), dot(c2, n)) * detSign, vec3f(0.0, 1.0, 0.0));
}

fn applyWindSway(worldPos : vec3f, windFactor : f32, amp : f32, freq : f32, seedPhase : f32, frame : FrameUniforms) -> vec3f {
  let w = windFactor * amp;
  if (w <= 1e-5) { return worldPos; }
  let t = frame.camPosTime.w * max(freq, 0.4) * (0.65 + 0.055 * frame.waterWind.y);
  let dir = safeNormalize(vec3f(frame.waterWind.z, 0.0, frame.waterWind.w), vec3f(0.85, 0.0, 0.52));
  let perp = vec3f(-dir.z, 0.0, dir.x);
  let spatial = dot(worldPos.xz, dir.xz) * 0.22 + seedPhase * 6.2831853;
  let gust = sin(t * 1.15 + spatial) * 0.65 + sin(t * 2.45 + spatial * 1.9 + worldPos.y * 0.5) * 0.35;
  let flutter = sin(t * 5.7 + worldPos.x * 2.3 + worldPos.z * 1.7 + seedPhase * 13.0) * 0.18;
  let windMag = clamp(frame.waterWind.y * 0.11, 0.15, 2.5);
  let disp = (dir * (gust + 0.22) + perp * flutter) * (w * windMag);
  return worldPos + vec3f(disp.x, -abs(gust) * w * 0.12 * windMag, disp.z);
}

// Reconstruct exact linear view-space distance (m) from WebGPU Reversed-Z depth [1 near .. 0 far]
fn reversedZToLinearDepth(depthRz : f32, nearP : f32, farP : f32) -> f32 {
  return (farP * nearP) / max(nearP + depthRz * (farP - nearP), 1e-6);
}

fn hash12(p : vec2f) -> f32 {
  var p3 = fract(vec3f(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn hash13(p3In : vec3f) -> f32 {
  var p3 = fract(p3In * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}

fn vnoise2(p : vec2f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash12(i + vec2f(0.0, 0.0));
  let b = hash12(i + vec2f(1.0, 0.0));
  let c = hash12(i + vec2f(0.0, 1.0));
  let d = hash12(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(pIn : vec2f) -> f32 {
  var p = pIn;
  var sum = 0.0;
  var amp = 0.5;
  for (var i = 0u; i < 5u; i++) {
    sum += vnoise2(p) * amp;
    p = mat2x2f(0.80, -0.60, 0.60, 0.80) * p * 2.04 + vec2f(13.7, 9.2);
    amp *= 0.5;
  }
  return sum;
}

fn pcgHash(v : u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn pickIdToColor(id : u32) -> vec3f {
  if (id == 0u) { return vec3f(0.04, 0.05, 0.07); }
  let h = pcgHash(id * 2654435761u + 17u);
  let r = f32((h) & 255u) / 255.0;
  let g = f32((h >> 8u) & 255u) / 255.0;
  let b = f32((h >> 16u) & 255u) / 255.0;
  return 0.18 + 0.82 * vec3f(r, g, b);
}

// ============================================================================
// Physical Rayleigh + Mie Atmosphere, Volumetric Clouds & Studio Cyclorama
// Shared identically between SKY_WGSL, PBR_WGSL, WATER_WGSL, and GLASS_WGSL!
// ============================================================================
fn evalStudioBackdrop(dir : vec3f, frame : FrameUniforms, includeSoftboxCards : bool) -> vec3f {
  // Sleek dark-charcoal-to-slate studio cyclorama sweep
  let y = clamp(dir.y, -1.0, 1.0);
  let floorCol = vec3f(0.014, 0.016, 0.021);
  let horizonCol = vec3f(0.045, 0.052, 0.068);
  let zenithCol = vec3f(0.018, 0.022, 0.030);

  var col = mix(horizonCol, zenithCol, pow(max(y, 0.0), 0.55));
  col = mix(col, floorCol, smoothstep(0.04, -0.35, y));

  // Soft studio backdrop rim glow behind hero subject
  let halo = pow(max(1.0 - abs(y - 0.06) * 2.1, 0.0), 3.0);
  col += vec3f(0.028, 0.034, 0.046) * halo;

  if (includeSoftboxCards) {
    // Crisp architectural rectangular studio softbox reflection cards!
    var boxesPos = array<vec4f, 3>(frame.studioBox0Pos, frame.studioBox1Pos, frame.studioBox2Pos);
    var boxesCol = array<vec4f, 3>(frame.studioBox0Col, frame.studioBox1Col, frame.studioBox2Col);
    for (var i = 0u; i < 3u; i++) {
      let bDir = safeNormalize(boxesPos[i].xyz, vec3f(0.0, 1.0, 0.0));
      let power = boxesPos[i].w;
      if (power <= 0.001) { continue; }
      let upRef = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(bDir.y) > 0.94);
      let bx = normalize(cross(upRef, bDir));
      let by = cross(bDir, bx);
      let cosA = dot(dir, bDir);
      if (cosA > 0.05) {
        let proj = dir / max(cosA, 0.05) - bDir;
        let hw = max(boxesCol[i].w, 0.08);
        let hh = hw * 0.55;
        let dx = abs(dot(proj, bx)) - hw;
        let dy = abs(dot(proj, by)) - hh;
        let rectEdge = smoothstep(0.06, -0.02, max(dx, dy));
        // Subtle softbox diffuser falloff at edges
        let edgeGrad = 1.0 - 0.25 * clamp(length(vec2f(dot(proj, bx) / hw, dot(proj, by) / hh)), 0.0, 1.0);
        col += boxesCol[i].rgb * (power * 0.85 * rectEdge * edgeGrad);
      }
    }
  }
  return col;
}

fn evalAtmosphereBase(dir : vec3f, frame : FrameUniforms) -> vec3f {
  let sunDir = safeNormalize(frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let cosTheta = clamp(dot(dir, sunDir), -1.0, 1.0);
  let y = max(dir.y, 0.0);
  let sunElev = clamp(sunDir.y, -0.2, 1.0);

  // Rayleigh vertical optical thickness gradient
  let rayleighT = pow(1.0 - y, 3.2);
  let zenith = frame.skyZenith.rgb;
  let horizon = frame.skyHorizon.rgb;
  var sky = mix(zenith, horizon, rayleighT);

  // Warm sunset/golden-hour horizon band when sun is low
  let lowSun = smoothstep(0.42, -0.05, sunElev);
  let horizonGlow = pow(1.0 - y, 6.0) * pow(max(cosTheta * 0.5 + 0.5, 0.0), 3.0);
  sky += frame.sunColorAmb.rgb * (0.55 * lowSun * horizonGlow + 0.14 * pow(1.0 - y, 4.0));

  // Physical Henyey-Greenstein Mie forward scattering aureole
  let g = 0.78;
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.008);
  let mie = (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
  let mieWeight = select(0.055, 0.015, frame.modeParams.x == 3u);
  sky += frame.sunColorAmb.rgb * (mie * mieWeight * max(frame.sunDirPower.w * 0.32, 0.25));

  // Ground/ocean reflection below horizon
  if (dir.y < 0.0) {
    let downT = smoothstep(0.0, -0.32, dir.y);
    sky = mix(horizon * 0.88, frame.groundFog.rgb * max(frame.sunColorAmb.w, 0.2), downT);
  }
  return max(sky, vec3f(0.0));
}

fn evalSkyRadiance(dirIn : vec3f, frame : FrameUniforms, withCloudsAndSun : bool) -> vec3f {
  let dir = safeNormalize(dirIn, vec3f(0.0, 1.0, 0.0));
  if (frame.modeParams.x == 5u) {
    return evalStudioBackdrop(dir, frame, withCloudsAndSun);
  }

  var col = evalAtmosphereBase(dir, frame);
  let sunDir = safeNormalize(frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let cosTheta = clamp(dot(dir, sunDir), -1.0, 1.0);

  if (withCloudsAndSun) {
    // Crisp HDR Sun (or Moon in night mode) disc
    if (frame.modeParams.x == 3u) {
      // Night starfield + luminous cool moon
      if (dir.y > 0.01) {
        let starCell = floor(dir * 260.0);
        let h = hash13(starCell);
        if (h > 0.9965) {
          let twinkle = 0.65 + 0.35 * sin(frame.camPosTime.w * 2.5 + h * 400.0);
          let starBri = pow((h - 0.9965) / 0.0035, 2.0) * 2.6 * twinkle * smoothstep(0.02, 0.22, dir.y);
          col += mix(vec3f(0.75, 0.85, 1.0), vec3f(1.0, 0.92, 0.80), fract(h * 97.0)) * starBri;
        }
      }
      let moonDisc = smoothstep(0.9991, 0.99965, cosTheta);
      let moonHalo = pow(max(cosTheta, 0.0), 48.0) * 0.28;
      col += vec3f(0.78, 0.86, 1.0) * (moonDisc * 4.5 + moonHalo);
    } else {
      let sunDisc = smoothstep(0.99935, 0.99982, cosTheta);
      let sunCorona = pow(max(cosTheta, 0.0), 220.0) * 2.2;
      col += frame.sunColorAmb.rgb * (sunDisc * 28.0 + sunCorona) * max(frame.sunDirPower.w * 0.35, 0.4);
    }

    // Multi-octave FBM volumetric cloud layer with sun silver-lining & self-shadowing
    let coverage = frame.skyZenith.w;
    if (coverage > 0.01 && dir.y > 0.015) {
      let cloudHeight = 1.0 / (dir.y + 0.14);
      let windOff = vec2f(frame.waterWind.z, frame.waterWind.w) * (frame.camPosTime.w * 0.014 * max(frame.waterWind.y * 0.12, 0.25));
      let cuv = dir.xz * cloudHeight * 0.42 + windOff;

      let baseN = fbm2(cuv);
      let detailN = fbm2(cuv * 2.6 + vec2f(baseN * 0.8, -baseN * 0.6));
      let threshold = mix(0.72, 0.30, coverage);
      let density = smoothstep(threshold, threshold + 0.36, baseN * 0.72 + detailN * 0.28);

      if (density > 0.001) {
        // Offset sample toward sun for volumetric self-shadowing!
        let sunStep = sunDir.xz * 0.16;
        let shadowN = fbm2(cuv + sunStep);
        let shadowD = smoothstep(threshold, threshold + 0.38, shadowN);
        let lit = exp(-shadowD * 1.9);

        let silver = pow(max(cosTheta, 0.0), 6.0) * 1.35 * (1.0 - density * 0.45);
        let cloudSun = frame.sunColorAmb.rgb * (max(frame.sunDirPower.w * 0.38, 0.18) * (0.45 + 0.85 * lit + silver));
        let cloudAmb = mix(frame.skyHorizon.rgb, frame.skyZenith.rgb, 0.45) * (0.45 + 0.35 * max(frame.sunColorAmb.w, 0.3));
        let cloudCol = cloudAmb + cloudSun;

        // Aerial perspective fades clouds gracefully at horizon
        let horizonFade = smoothstep(0.015, 0.20, dir.y);
        col = mix(col, cloudCol, density * horizonFade * 0.86);
      }
    }
  }
  return col;
}

fn applyAerialFog(color : vec3f, worldPos : vec3f, frame : FrameUniforms) -> vec3f {
  if (frame.modeParams.x == 5u || frame.skyHorizon.w <= 1e-5) { return color; }
  let toFrag = worldPos - frame.camPosTime.xyz;
  let dist = length(toFrag);
  let rayDir = toFrag / max(dist, 1e-4);

  let fogDensity = frame.skyHorizon.w;
  let heightFalloff = max(frame.groundFog.w, 0.002);
  let hRel = max(worldPos.y - frame.waterWind.x, 0.0);
  let heightFactor = exp(-hRel * heightFalloff);
  let opticalDepth = dist * fogDensity * (0.35 + 0.65 * heightFactor);
  let fogT = clamp(1.0 - exp(-opticalDepth), 0.0, 0.92);

  let fogSky = evalAtmosphereBase(vec3f(rayDir.x, max(rayDir.y, 0.02), rayDir.z), frame);
  return mix(color, fogSky, fogT);
}

// ============================================================================
// Physically-Based BRDF (Cook-Torrance GGX + Anisotropic GGX + Clearcoat + Studio Softboxes)
// ============================================================================
fn fresnelSchlick(cosTheta : f32, F0 : vec3f) -> vec3f {
  let x = clamp(1.0 - cosTheta, 0.0, 1.0);
  let x2 = x * x;
  return F0 + (vec3f(1.0) - F0) * (x2 * x2 * x);
}

fn fresnelDielectric(cosI : f32, ior : f32) -> f32 {
  let c = clamp(cosI, 0.0, 1.0);
  let g2 = ior * ior - 1.0 + c * c;
  if (g2 <= 0.0) { return 1.0; }
  let g = sqrt(g2);
  let a = (g - c) / (g + c);
  let b = (c * (g + c) - 1.0) / max(c * (g - c) + 1.0, 1e-5);
  return clamp(0.5 * a * a * (1.0 + b * b), 0.0, 1.0);
}

fn D_GGX(NdotH : f32, a : f32) -> f32 {
  let a2 = a * a;
  let d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-7);
}

fn V_SmithGGX(NdotV : f32, NdotL : f32, a : f32) -> f32 {
  let a2 = a * a;
  let ggxV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
  let ggxL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
  return 0.5 / max(ggxV + ggxL, 1e-5);
}

fn D_GGX_Aniso(TdotH : f32, BdotH : f32, NdotH : f32, ax : f32, ay : f32) -> f32 {
  let a2 = ax * ay;
  let v = vec3f(ay * TdotH, ax * BdotH, a2 * NdotH);
  let v2 = dot(v, v);
  let w2 = a2 / max(v2, 1e-7);
  return a2 * w2 * w2 * INV_PI;
}

fn V_SmithGGX_Aniso(TdotV : f32, BdotV : f32, NdotV : f32, TdotL : f32, BdotL : f32, NdotL : f32, ax : f32, ay : f32) -> f32 {
  let lambdaV = NdotL * length(vec3f(ax * TdotV, ay * BdotV, NdotV));
  let lambdaL = NdotV * length(vec3f(ax * TdotL, ay * BdotL, NdotL));
  return 0.5 / max(lambdaV + lambdaL, 1e-5);
}

// Karis / Lazarov analytic split-sum environment BRDF approximation (zero LUT texture!)
fn envBrdfApprox(F0 : vec3f, rough : f32, NdotV : f32) -> vec3f {
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = rough * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
  let AB = vec2f(-1.04, 1.04) * a004 + r.zw;
  return F0 * AB.x + vec3f(AB.y);
}

fn evalDirectBRDF(
  N : vec3f, T : vec3f, B : vec3f, V : vec3f, L : vec3f,
  albedo : vec3f, rough : f32, metal : f32,
  aniso : f32, clearcoat : f32, coatRough : f32, sssWrap : f32
) -> vec3f {
  let NdotL = max(dot(N, L), 0.0);
  let NdotV = max(dot(N, V), 1e-4);

  var out = vec3f(0.0);
  if (NdotL > 0.0) {
    let H = safeNormalize(V + L, N);
    let NdotH = max(dot(N, H), 0.0);
    let VdotH = max(dot(V, H), 0.0);

    let F0 = mix(vec3f(0.04), albedo, metal);
    let F = fresnelSchlick(VdotH, F0);
    let a = max(rough * rough, 0.0025);

    var spec = vec3f(0.0);
    if (abs(aniso) > 0.02) {
      let ax = clamp(a * (1.0 + aniso), 0.003, 1.0);
      let ay = clamp(a * (1.0 - aniso), 0.003, 1.0);
      let D = D_GGX_Aniso(dot(T, H), dot(B, H), NdotH, ax, ay);
      let Vis = V_SmithGGX_Aniso(dot(T, V), dot(B, V), NdotV, dot(T, L), dot(B, L), NdotL, ax, ay);
      spec = F * (D * Vis);
    } else {
      spec = F * (D_GGX(NdotH, a) * V_SmithGGX(NdotV, NdotL, a));
    }

    let diff = (vec3f(1.0) - F) * (1.0 - metal) * albedo * INV_PI;
    var layer = (diff + spec) * NdotL;

    if (clearcoat > 0.005) {
      let ca = max(coatRough * coatRough, 0.0025);
      let Fc = fresnelSchlick(VdotH, vec3f(0.04)).r * clearcoat;
      let coatSpec = Fc * D_GGX(NdotH, ca) * V_SmithGGX(NdotV, NdotL, ca) * NdotL;
      layer = layer * (1.0 - Fc * 0.5) + vec3f(coatSpec);
    }
    out += layer;
  }

  // Soft wrap + backlit subsurface transmission (pine needles, foliage, warm alabaster)
  if (sssWrap > 0.005) {
    let wrap = max((dot(N, L) + 0.55) / 1.55, 0.0);
    let backLit = pow(max(dot(V, -L), 0.0), 3.0) * 0.65;
    out += albedo * (sssWrap * (wrap * 0.25 + backLit) * INV_PI * (1.0 - metal));
  }
  return out;
}

// 3 Analytic Studio Softbox Area Lights (active in studio mode!)
fn evalStudioSoftboxes(
  N : vec3f, T : vec3f, B : vec3f, V : vec3f,
  albedo : vec3f, rough : f32, metal : f32,
  aniso : f32, clearcoat : f32, coatRough : f32,
  frame : FrameUniforms
) -> vec3f {
  var boxesPos = array<vec4f, 3>(frame.studioBox0Pos, frame.studioBox1Pos, frame.studioBox2Pos);
  var boxesCol = array<vec4f, 3>(frame.studioBox0Col, frame.studioBox1Col, frame.studioBox2Col);
  let R = reflect(-V, N);
  var sum = vec3f(0.0);

  for (var i = 0u; i < 3u; i++) {
    let L0 = safeNormalize(boxesPos[i].xyz, vec3f(0.0, 1.0, 0.0));
    let power = boxesPos[i].w;
    if (power <= 0.001) { continue; }
    let angW = clamp(boxesCol[i].w, 0.06, 0.85);

    // Representative point on softbox cone closest to reflection vector R
    let centerToRay = dot(L0, R) * R - L0;
    let cLen = length(centerToRay);
    let Lrep = safeNormalize(L0 + centerToRay * clamp(angW / max(cLen, 1e-4), 0.0, 1.0), L0);

    // Energy-conserving specular lobe broadening for area light angular width
    let effRough = clamp(sqrt(rough * rough + angW * 0.24), 0.035, 1.0);
    let a0 = max(rough * rough, 0.0025);
    let a1 = max(effRough * effRough, 0.0025);
    let normFactor = clamp((a0 / a1) * 1.15, 0.22, 1.0);

    let NdotL0 = max(dot(N, L0), 0.0);
    let F0 = mix(vec3f(0.04), albedo, metal);
    let diff = (1.0 - metal) * albedo * INV_PI * (0.18 + 0.82 * NdotL0);

    let NdotLr = max(dot(N, Lrep), 0.0);
    let NdotV = max(dot(N, V), 1e-4);
    var spec = vec3f(0.0);
    if (NdotLr > 0.0) {
      let H = safeNormalize(V + Lrep, N);
      let NdotH = max(dot(N, H), 0.0);
      let VdotH = max(dot(V, H), 0.0);
      let F = fresnelSchlick(VdotH, F0);
      if (abs(aniso) > 0.02) {
        let ax = clamp(a1 * (1.0 + aniso), 0.004, 1.0);
        let ay = clamp(a1 * (1.0 - aniso), 0.004, 1.0);
        spec = F * (D_GGX_Aniso(dot(T, H), dot(B, H), NdotH, ax, ay) *
                    V_SmithGGX_Aniso(dot(T, V), dot(B, V), NdotV, dot(T, Lrep), dot(B, Lrep), NdotLr, ax, ay)) * NdotLr * normFactor;
      } else {
        spec = F * (D_GGX(NdotH, a1) * V_SmithGGX(NdotV, NdotLr, a1)) * NdotLr * normFactor;
      }
      if (clearcoat > 0.005) {
        let ca1 = max(coatRough * coatRough + angW * 0.16, 0.004);
        let Fc = fresnelSchlick(VdotH, vec3f(0.04)).r * clearcoat;
        spec += vec3f(Fc * D_GGX(NdotH, ca1) * V_SmithGGX(NdotV, NdotLr, ca1) * NdotLr * 0.85);
      }
    }
    sum += (diff + spec) * boxesCol[i].rgb * power;
  }
  return sum;
}
`;

// ============================================================================
// A. Directional Shadow Map Pass WGSL (2048x2048 depth32float, forward-Z)
// ============================================================================
export const SHADOW_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(0) @binding(2) var albedoTex : texture_2d_array<f32>;
@group(0) @binding(3) var texSampler : sampler;

@group(1) @binding(0) var<storage, read> instances : array<RenderInstanceGpu>;

struct ShadowOut {
  @builtin(position) clip : vec4f,
  @location(0) uv         : vec2f,
  @location(1) @interpolate(flat) materialId : u32,
};

@vertex
fn vs_shadow_mesh(v : VertexIn, @builtin(instance_index) ii : u32) -> ShadowOut {
  let inst = instances[ii];
  let matId = inst.ids.y;
  let mat = materials[matId];
  var wp = transformInstancePos(inst, v.position);
  wp = applyWindSway(wp, v.attr.z, mat.windFlags.x, mat.windFlags.y, f32(inst.ids.w & 1023u) * 0.001, u_frame);

  var o : ShadowOut;
  o.clip = u_frame.shadowViewProj * vec4f(wp, 1.0);
  o.uv = v.uv * mat.texMapping.y;
  o.materialId = matId;
  return o;
}

@fragment
fn fs_shadow_cutout(i : ShadowOut) {
  let mat = materials[i.materialId];
  let cutoff = mat.optics.w;
  if (cutoff > 0.001) {
    let layer = i32(round(mat.texMapping.x));
    let alpha = select(1.0, textureSampleLevel(albedoTex, texSampler, i.uv, max(layer, 0), 0.0).a, layer >= 0);
    if (alpha < cutoff) { discard; }
  }
}
`;

export const SHADOW_SCATTER_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(0) @binding(2) var albedoTex : texture_2d_array<f32>;
@group(0) @binding(3) var texSampler : sampler;

@group(1) @binding(0) var<storage, read> scatterRecords : array<CompactScatterRecord>;

struct ShadowOut {
  @builtin(position) clip : vec4f,
  @location(0) uv         : vec2f,
  @location(1) @interpolate(flat) materialId : u32,
};

@vertex
fn vs_shadow_scatter(v : VertexIn, @builtin(instance_index) ii : u32) -> ShadowOut {
  let rec = scatterRecords[ii];
  let q = unpackScatterQuat(rec);
  let matId = rec.packed.z >> 16u;
  let mat = materials[matId];
  let seed = f32(rec.packed.w & 0xffffu) * (1.0 / 65535.0);
  let bend = f32(rec.packed.w >> 16u) * (1.0 / 65535.0);

  var wp = rec.posScale.xyz + quatRotate(q, v.position * rec.posScale.w);
  let windW = max(v.attr.z, bend * clamp(v.position.y * 0.25, 0.0, 1.0));
  wp = applyWindSway(wp, windW, max(mat.windFlags.x, 0.14 * bend), mat.windFlags.y, seed, u_frame);

  var o : ShadowOut;
  o.clip = u_frame.shadowViewProj * vec4f(wp, 1.0);
  o.uv = v.uv * mat.texMapping.y;
  o.materialId = matId;
  return o;
}

@fragment
fn fs_shadow_cutout(i : ShadowOut) {
  let mat = materials[i.materialId];
  let cutoff = mat.optics.w;
  if (cutoff > 0.001) {
    let layer = i32(round(mat.texMapping.x));
    let alpha = select(1.0, textureSampleLevel(albedoTex, texSampler, i.uv, max(layer, 0), 0.0).a, layer >= 0);
    if (alpha < cutoff) { discard; }
  }
}
`;

// ============================================================================
// B. Physical Sky & Volumetric Clouds / Studio Cyclorama WGSL
// ============================================================================
export const SKY_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;

struct SkyOut {
  @builtin(position) clip : vec4f,
  @location(0) ndc        : vec2f,
};

@vertex
fn vs_sky(@builtin(vertex_index) vi : u32) -> SkyOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  var o : SkyOut;
  // Depth 0.0 = far plane in Reversed-Z!
  o.clip = vec4f(p, 0.0, 1.0);
  o.ndc = p;
  return o;
}

@fragment
fn fs_sky(i : SkyOut) -> @location(0) vec4f {
  let aov = u_frame.modeParams.y;
  if (aov != 0u) {
    if (aov == 6u) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    if (aov == 7u) { return vec4f(0.03, 0.04, 0.06, 1.0); }
    return vec4f(0.02, 0.025, 0.035, 1.0);
  }
  let dir = safeNormalize(u_frame.camFwdFov.xyz + i.ndc.x * u_frame.camRightNear.xyz + i.ndc.y * u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));
  let col = evalSkyRadiance(dir, u_frame, true);
  return vec4f(col, 1.0);
}
`;

// ============================================================================
// C. Main Cinema Forward+ PBR WGSL (Standard Meshes + GPU-Culled Scatter!)
// ============================================================================
const PBR_CORE_FRAG_WGSL = /* wgsl */ `
struct PbrVsOut {
  @builtin(position) clip : vec4f,
  @location(0) worldPos   : vec3f,
  @location(1) worldNorm  : vec3f,
  @location(2) uv         : vec2f,
  @location(3) attr       : vec4f, // x=curvature, y=cavityAO, z=windFactor, w=thickness
  @location(4) worldRad   : vec3f, // world-space radial tangent for rotation-invariant sunburst anisotropy!
  @location(5) @interpolate(flat) materialId : u32,
  @location(6) @interpolate(flat) pickId     : u32,
  @location(7) @interpolate(flat) instSeed   : f32,
};

// 16-tap Golden-Angle Vogel Disk PCF Directional Shadow with normal-offset bias
fn evalDirectionalShadow(worldPos : vec3f, N : vec3f, fragCoord : vec2f) -> f32 {
  let strength = u_frame.shadowParams.w;
  if (strength <= 0.001) { return 1.0; }

  let normalBias = u_frame.shadowParams.y;
  let depthBias  = u_frame.shadowParams.z;
  let invMapSize = 1.0 / max(u_frame.shadowParams.x, 256.0);

  let NdotL = clamp(dot(N, u_frame.sunDirPower.xyz), 0.0, 1.0);
  let slopeBias = normalBias * (1.0 + 1.5 * (1.0 - NdotL));
  let sc = u_frame.shadowViewProj * vec4f(worldPos + N * slopeBias, 1.0);
  let sp = sc.xyz / max(sc.w, 1e-6);
  let suv = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);

  let inBounds = suv.x > 0.004 && suv.x < 0.996 && suv.y > 0.004 && suv.y < 0.996 && sp.z > 0.0 && sp.z < 1.0;
  let refDepth = clamp(sp.z - depthBias * (1.0 + 1.2 * (1.0 - NdotL)), 0.0, 1.0);

  // Interleaved gradient noise rotation per pixel -> silky cinema penumbra with zero banding
  let rotAngle = fract(52.9829189 * fract(dot(fragCoord, vec2f(0.06711056, 0.00583715)))) * TWO_PI;
  let filterRadius = 2.6 * invMapSize;
  let goldenAngle = 2.39996323;

  var vis = 0.0;
  for (var i = 0u; i < 16u; i++) {
    let r = sqrt((f32(i) + 0.5) / 16.0) * filterRadius;
    let theta = f32(i) * goldenAngle + rotAngle;
    let off = vec2f(cos(theta), sin(theta)) * r;
    let uvTap = clamp(suv + off, vec2f(0.001), vec2f(0.999));
    vis += textureSampleCompareLevel(shadowMap, shadowSampler, uvTap, refDepth);
  }
  let shadowFactor = vis * (1.0 / 16.0);
  let edgeFade = smoothstep(0.0, 0.06, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
  let finalVis = select(1.0, mix(1.0, shadowFactor, edgeFade * strength), inBounds);
  return finalVis;
}

// Compute orthonormal TBN from screen-space derivatives (zero vertex tangent required!)
fn cotangentFrame(N : vec3f, dpx : vec3f, dpy : vec3f, duvx : vec2f, duvy : vec2f) -> mat3x3f {
  let dp2perp = cross(dpy, N);
  let dp1perp = cross(N, dpx);
  let T = dp2perp * duvx.x + dp1perp * duvy.x;
  let B = dp2perp * duvx.y + dp1perp * duvy.y;
  let invMax = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-10));
  let Tn = safeNormalize(T * invMax, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(N.x) > 0.9));
  let Bn = safeNormalize(cross(N, Tn), vec3f(0.0, 1.0, 0.0));
  return mat3x3f(Tn, Bn, N);
}

@fragment
fn fs_pbr(i : PbrVsOut, @builtin(front_facing) isFront : bool) -> @location(0) vec4f {
  // CRITICAL WGSL RULE: compute all derivatives in UNIFORM control flow BEFORE any conditionals!
  let dpx  = dpdx(i.worldPos);
  let dpy  = dpdy(i.worldPos);
  let duvx = dpdx(i.uv);
  let duvy = dpdy(i.uv);

  let mat = materials[i.materialId];
  var Ng = safeNormalize(i.worldNorm, vec3f(0.0, 1.0, 0.0));
  if (!isFront && mat.windFlags.z > 0.5) {
    Ng = -Ng;
  }

  let uvScale = max(mat.texMapping.y, 0.001);
  let layerI = i32(round(mat.texMapping.x));
  let hasTex = layerI >= 0;
  let layerU = u32(max(layerI, 0));
  let triW = clamp(mat.texMapping.z, 0.0, 1.0);
  let nrmStr = mat.texMapping.w;

  // Sample procedural PBR texture arrays (UV or seamless world-space Triplanar!)
  var texAlb = vec4f(1.0, 1.0, 1.0, 1.0);
  var texOrm = vec4f(1.0, 1.0, 1.0, 0.5);
  var N = Ng;

  if (hasTex) {
    if (triW < 0.01) {
      let uv = i.uv * uvScale;
      let gx = duvx * uvScale;
      let gy = duvy * uvScale;
      texAlb = textureSampleGrad(albedoTex, texSampler, uv, layerU, gx, gy);
      let texNrm = textureSampleGrad(normalTex, texSampler, uv, layerU, gx, gy).xyz * 2.0 - 1.0;
      texOrm = textureSampleGrad(ormTex, texSampler, uv, layerU, gx, gy);

      let tbn = cotangentFrame(Ng, dpx, dpy, duvx, duvy);
      let perturbed = vec3f(texNrm.xy * nrmStr, max(texNrm.z, 0.05));
      N = safeNormalize(tbn * perturbed, Ng);
    } else {
      // Seamless world-space triplanar sampling + Whiteout normal blend!
      let w0 = pow(abs(Ng), vec3f(6.0));
      let bw = w0 / max(w0.x + w0.y + w0.z, 1e-5);
      let tp = i.worldPos * uvScale;
      let gpx = dpx * uvScale;
      let gpy = dpy * uvScale;

      let albX = textureSampleGrad(albedoTex, texSampler, tp.zy, layerU, gpx.zy, gpy.zy);
      let albY = textureSampleGrad(albedoTex, texSampler, tp.xz, layerU, gpx.xz, gpy.xz);
      let albZ = textureSampleGrad(albedoTex, texSampler, tp.xy, layerU, gpx.xy, gpy.xy);
      let triAlb = albX * bw.x + albY * bw.y + albZ * bw.z;

      let ormX = textureSampleGrad(ormTex, texSampler, tp.zy, layerU, gpx.zy, gpy.zy);
      let ormY = textureSampleGrad(ormTex, texSampler, tp.xz, layerU, gpx.xz, gpy.xz);
      let ormZ = textureSampleGrad(ormTex, texSampler, tp.xy, layerU, gpx.xy, gpy.xy);
      let triOrm = ormX * bw.x + ormY * bw.y + ormZ * bw.z;

      let nX = textureSampleGrad(normalTex, texSampler, tp.zy, layerU, gpx.zy, gpy.zy).xyz * 2.0 - 1.0;
      let nY = textureSampleGrad(normalTex, texSampler, tp.xz, layerU, gpx.xz, gpy.xz).xyz * 2.0 - 1.0;
      let nZ = textureSampleGrad(normalTex, texSampler, tp.xy, layerU, gpx.xy, gpy.xy).xyz * 2.0 - 1.0;

      // Whiteout triplanar world-space normal reconstruction (positive & negative faces!)
      let tnX = vec3f(nX.xy * nrmStr + Ng.zy, abs(nX.z) * Ng.x);
      let tnY = vec3f(nY.xy * nrmStr + Ng.xz, abs(nY.z) * Ng.y);
      let tnZ = vec3f(nZ.xy * nrmStr + Ng.xy, abs(nZ.z) * Ng.z);
      let wnX = vec3f(tnX.z, tnX.y, tnX.x);
      let wnY = vec3f(tnY.x, tnY.z, tnY.y);
      let wnZ = vec3f(tnZ.x, tnZ.y, tnZ.z);
      let triN = safeNormalize(wnX * bw.x + wnY * bw.y + wnZ * bw.z, Ng);

      if (triW > 0.99) {
        texAlb = triAlb;
        texOrm = triOrm;
        N = triN;
      } else {
        let uv = i.uv * uvScale;
        let uvAlb = textureSampleGrad(albedoTex, texSampler, uv, layerU, duvx * uvScale, duvy * uvScale);
        let uvOrm = textureSampleGrad(ormTex, texSampler, uv, layerU, duvx * uvScale, duvy * uvScale);
        let uvNrm = textureSampleGrad(normalTex, texSampler, uv, layerU, duvx * uvScale, duvy * uvScale).xyz * 2.0 - 1.0;
        let tbn = cotangentFrame(Ng, dpx, dpy, duvx, duvy);
        let uvN = safeNormalize(tbn * vec3f(uvNrm.xy * nrmStr, max(uvNrm.z, 0.05)), Ng);
        texAlb = mix(uvAlb, triAlb, triW);
        texOrm = mix(uvOrm, triOrm, triW);
        N = safeNormalize(mix(uvN, triN, triW), Ng);
      }
    }
  }

  // Alpha-cutout test for botanical foliage / perforated geometry
  let alphaCutoff = mat.optics.w;
  if (alphaCutoff > 0.001 && texAlb.a < alphaCutoff) {
    discard;
  }

  // Combine material base with baked PBR maps
  var albedo = mat.baseColorRough.rgb * texAlb.rgb;
  var rough = clamp(mat.baseColorRough.w * select(1.0, mix(0.65, 1.35, texOrm.g), hasTex), 0.03, 0.98);
  var metal = clamp(mat.metalClearcoat.x * select(1.0, mix(0.88, 1.06, texOrm.b), hasTex && mat.metalClearcoat.x > 0.5), 0.0, 1.0);
  let texAO = mix(1.0, texOrm.r, clamp(mat.wearCavity.w, 0.0, 1.0));

  // Subtle per-instance organic tint variation for scattered trees/rocks
  if (i.instSeed > 0.001) {
    let tintVar = mix(vec3f(0.86, 0.92, 0.84), vec3f(1.12, 1.06, 0.94), i.instSeed);
    albedo *= tintVar;
  }

  // Automatic Curvature Edge-Wear & Cavity Darkening (v.attr.x = curvature, v.attr.y = cavityAO)
  let curvature = i.attr.x;
  let cavityAO = clamp(i.attr.y, 0.05, 1.0);
  let edgeWear = clamp(curvature * 1.65, 0.0, 1.0) * mat.wearCavity.x;
  if (edgeWear > 0.002) {
    albedo = mix(albedo, mat.wearColorAniso.rgb, edgeWear * 0.72);
    rough = clamp(rough + mat.wearCavity.z * edgeWear, 0.04, 0.98);
  }
  let combinedAO = clamp(texAO * mix(1.0, cavityAO, clamp(mat.wearCavity.y, 0.0, 1.0)), 0.10, 1.0);
  // Subtle albedo darkening inside deep carved crevices
  albedo *= mix(1.0, 0.45 + 0.55 * cavityAO, clamp(mat.wearCavity.y * 0.55, 0.0, 0.85));

  // Coastal Moss Top Accumulation (upward-facing cliff tops & stone ledges)
  let mossAmt = mat.anisoParams.w;
  if (mossAmt > 0.005 && u_frame.modeParams.x != 5u) {
    let aboveSplash = smoothstep(u_frame.waterWind.x + 0.65, u_frame.waterWind.x + 2.2, i.worldPos.y);
    let upMask = smoothstep(0.56, 0.86, N.y);
    let mossPatch = fbm2(i.worldPos.xz * 0.35 + vec2f(4.1, 2.7));
    let mMask = clamp(upMask * aboveSplash * smoothstep(0.32, 0.72, mossPatch) * mossAmt, 0.0, 0.85);
    let mossCol = mix(vec3f(0.055, 0.125, 0.042), vec3f(0.135, 0.215, 0.068), mossPatch);
    albedo = mix(albedo, mossCol, mMask);
    rough = mix(rough, 0.86, mMask);
    metal *= (1.0 - mMask);
  }

  // Shoreline Wetness darkening & specular gloss boost near waterLevel!
  var clearcoat = mat.metalClearcoat.y;
  var coatRough = clamp(mat.metalClearcoat.z, 0.03, 0.95);
  let wetStrength = mat.anisoParams.z;
  if (wetStrength > 0.005 && u_frame.modeParams.x != 5u) {
    let tideRipple = 0.08 * sin(u_frame.camPosTime.w * 1.4 + i.worldPos.x * 0.4 + i.worldPos.z * 0.3);
    let hAboveWater = i.worldPos.y - (u_frame.waterWind.x + tideRipple);
    let wetBand = (1.0 - smoothstep(-0.15, 0.52, hAboveWater)) * wetStrength;
    if (wetBand > 0.005) {
      // Wet porous rock/sand/wood physically darkens (internal scatter) and turns glossy!
      albedo *= mix(1.0, 0.42, wetBand * (1.0 - metal));
      rough = mix(rough, 0.10, wetBand * 0.88);
      clearcoat = max(clearcoat, wetBand * 0.75);
      coatRough = mix(coatRough, 0.06, wetBand);
    }
  }

  // Diagnostic AOV Modes (1..7)
  let aov = u_frame.modeParams.y;
  if (aov != 0u) {
    if (aov == 1u) { return vec4f(albedo, 1.0); }
    if (aov == 2u) { return vec4f(N * 0.5 + 0.5, 1.0); }
    if (aov == 3u) { return vec4f(vec3f(rough), 1.0); }
    if (aov == 4u) {
      let cPos = clamp(curvature * 2.2, 0.0, 1.0);
      let cNeg = clamp(-curvature * 2.2, 0.0, 1.0);
      let cVis = mix(vec3f(0.18, 0.20, 0.24), vec3f(1.0, 0.62, 0.14), cPos);
      return vec4f(mix(cVis, vec3f(0.12, 0.48, 0.95), cNeg), 1.0);
    }
    if (aov == 5u) { return vec4f(vec3f(combinedAO), 1.0); }
    if (aov == 6u) {
      let linD = reversedZToLinearDepth(i.clip.z, u_frame.camRightNear.w, u_frame.camUpFar.w);
      let dVis = clamp(1.0 - log2(1.0 + linD * 0.18) * 0.14, 0.0, 1.0);
      return vec4f(vec3f(dVis), 1.0);
    }
    if (aov == 7u) { return vec4f(pickIdToColor(i.pickId), 1.0); }
  }

  // Construct Anisotropic Brushing Tangent Frame (linear UV, radial sunburst, or Y-axis lathe!)
  let aniso = clamp(mat.wearColorAniso.w, -0.95, 0.95);
  var T = vec3f(1.0, 0.0, 0.0);
  var B = vec3f(0.0, 0.0, 1.0);
  if (abs(aniso) > 0.02) {
    let anisoMode = u32(round(max(mat.anisoParams.x, 0.0)));
    var rawT = vec3f(1.0, 0.0, 0.0);
    if (anisoMode == 1u) {
      // Rotation-invariant Radial Sunburst around local center (luxury watch dials & bezels!)
      rawT = i.worldRad - N * dot(i.worldRad, N);
    } else if (anisoMode == 2u) {
      // Cylindrical lathe brushing around Y axis
      let upA = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.95);
      rawT = cross(upA, N);
    } else {
      let tbn = cotangentFrame(Ng, dpx, dpy, duvx, duvy);
      rawT = tbn[0];
    }
    T = safeNormalize(rawT - N * dot(rawT, N), select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(N.x) > 0.9));
    B = cross(N, T);
    let ang = mat.anisoParams.y;
    if (abs(ang) > 0.001) {
      let ca = cos(ang);
      let sa = sin(ang);
      let T2 = T * ca + B * sa;
      B = -T * sa + B * ca;
      T = T2;
    }
  }

  let V = safeNormalize(u_frame.camPosTime.xyz - i.worldPos, vec3f(0.0, 0.0, 1.0));
  let NdotV = max(dot(N, V), 1e-4);
  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let sssWrap = mat.absorptionSss.w;

  // 1. Directional Sun + 16-Tap Vogel PCF Shadow + Analytic Micro-Contact Shadow
  let shadowVis = evalDirectionalShadow(i.worldPos, Ng, i.clip.xy);
  // Subtle micro-contact shadow in deep cavities facing oblique sun
  let contactVis = mix(1.0, smoothstep(0.12, 0.68, combinedAO), 0.35 * (1.0 - max(dot(N, sunDir), 0.0)));
  let sunRad = u_frame.sunColorAmb.rgb * (u_frame.sunDirPower.w * shadowVis * contactVis);
  var radiance = evalDirectBRDF(N, T, B, V, sunDir, albedo, rough, metal, aniso, clearcoat, coatRough, sssWrap) * sunRad;

  // 2. Analytic 3-Softbox Studio Lighting (active in studio mode!)
  if (u_frame.modeParams.x == 5u) {
    radiance += evalStudioSoftboxes(N, T, B, V, albedo, rough, metal, aniso, clearcoat, coatRough, u_frame);
  }

  // 3. Dynamic Local Point & Spot Lights (up to 8: lighthouse beacon beam, warm lanterns!)
  let lightCount = min(u_frame.modeParams.z, 8u);
  for (var li = 0u; li < 8u; li++) {
    if (li >= lightCount) { break; }
    let lt = u_frame.lights[li];
    if (lt.spotExtra.w < 0.5) { continue; }
    let toL = lt.posRange.xyz - i.worldPos;
    let d2 = dot(toL, toL);
    let range = max(lt.posRange.w, 0.25);
    if (d2 >= range * range) { continue; }
    let d = sqrt(max(d2, 1e-4));
    let L = toL / d;
    let rRatio = d2 / (range * range);
    let win = clamp(1.0 - rRatio * rRatio, 0.0, 1.0);
    var att = (lt.colorPower.w * win * win) / (d2 + max(lt.spotExtra.y * lt.spotExtra.y, 0.08));

    // Spot cone falloff when dirCos.w > -1.5
    if (lt.dirCos.w > -1.5) {
      let spotAxis = safeNormalize(lt.dirCos.xyz, vec3f(0.0, -1.0, 0.0));
      let cosAng = dot(-L, spotAxis);
      att *= smoothstep(lt.dirCos.w, max(lt.spotExtra.x, lt.dirCos.w + 0.001), cosAng);
    }
    if (att > 1e-4) {
      radiance += evalDirectBRDF(N, T, B, V, L, albedo, rough, metal, aniso, clearcoat, coatRough, sssWrap) * (lt.colorPower.rgb * att);
    }
  }

  // 4. Real-Time Analytic Multi-Lobe Sky / Ground / Studio IBL
  let ambPower = max(u_frame.sunColorAmb.w, 0.05);
  let F0 = mix(vec3f(0.04), albedo, metal);

  // Diffuse hemisphere + warm ground bounce IBL
  var diffIrr = vec3f(0.0);
  if (u_frame.modeParams.x == 5u) {
    let hemiUp = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    diffIrr = mix(vec3f(0.07, 0.08, 0.10), vec3f(0.28, 0.30, 0.34), hemiUp);
  } else {
    let skyUp = evalAtmosphereBase(vec3f(N.x * 0.5, max(N.y * 0.7 + 0.3, 0.08), N.z * 0.5), u_frame);
    let skyHoriz = u_frame.skyHorizon.rgb * 0.72;
    let groundBounce = u_frame.groundFog.rgb * (0.28 + 0.35 * max(sunDir.y, 0.05));
    let upW = smoothstep(-0.35, 0.85, N.y);
    diffIrr = mix(groundBounce, mix(skyHoriz, skyUp, 0.55), upW);
  }
  let kD = (vec3f(1.0) - fresnelSchlick(NdotV, F0)) * (1.0 - metal);
  radiance += kD * albedo * diffIrr * (ambPower * combinedAO);

  // Specular reflection IBL (with anisotropic bent reflection + clearcoat reflection)
  var R = reflect(-V, N);
  if (abs(aniso) > 0.02) {
    let bentDir = select(T, B, aniso > 0.0);
    let bentN = safeNormalize(mix(N, safeNormalize(cross(cross(V, bentDir), bentDir), N), abs(aniso) * 0.45), N);
    R = reflect(-V, bentN);
  }
  // Smooth roughness-filtered env lookup: sharp reflections sample sky+softboxes, rough fades toward hemisphere!
  let sharpEnv = evalSkyRadiance(R, u_frame, true);
  let roughEnv = select(
    evalAtmosphereBase(vec3f(R.x * 0.4, max(R.y * 0.4 + 0.25, 0.05), R.z * 0.4), u_frame),
    vec3f(0.16, 0.18, 0.22),
    u_frame.modeParams.x == 5u
  );
  let specEnv = mix(sharpEnv, roughEnv, clamp(rough * rough * 1.15, 0.0, 1.0));
  let specOcclusion = clamp(pow(NdotV + combinedAO, exp2(-16.0 * rough - 1.0)) - 1.0 + combinedAO, 0.05, 1.0);
  let envBrdf = envBrdfApprox(F0, rough, NdotV);
  radiance += specEnv * envBrdf * (ambPower * specOcclusion);

  if (clearcoat > 0.005) {
    let coatEnv = mix(evalSkyRadiance(reflect(-V, N), u_frame, true), roughEnv, coatRough * coatRough);
    let coatBrdf = envBrdfApprox(vec3f(0.04), coatRough, NdotV);
    radiance += coatEnv * coatBrdf * (clearcoat * ambPower * specOcclusion);
  }

  // 5. Emissive Radiance (lighthouse Fresnel lamp, glowing watch lume, warm cabin windows!)
  radiance += mat.emissiveStrength.rgb * mat.emissiveStrength.w;

  // 6. Aerial Perspective / Height Fog
  radiance = applyAerialFog(radiance, i.worldPos, u_frame);

  return vec4f(max(radiance, vec3f(0.0)), 1.0);
}
`;

export const PBR_MESH_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(0) @binding(2) var albedoTex : texture_2d_array<f32>;
@group(0) @binding(3) var normalTex : texture_2d_array<f32>;
@group(0) @binding(4) var ormTex    : texture_2d_array<f32>;
@group(0) @binding(5) var texSampler : sampler;
@group(0) @binding(6) var shadowMap : texture_depth_2d;
@group(0) @binding(7) var shadowSampler : sampler_comparison;

@group(1) @binding(0) var<storage, read> instances : array<RenderInstanceGpu>;

${PBR_CORE_FRAG_WGSL}

@vertex
fn vs_pbr_mesh(v : VertexIn, @builtin(instance_index) ii : u32) -> PbrVsOut {
  let inst = instances[ii];
  let matId = inst.ids.y;
  let mat = materials[matId];
  let seed = f32(inst.ids.w & 1023u) * 0.0009765625;

  var wp = transformInstancePos(inst, v.position);
  wp = applyWindSway(wp, v.attr.z, mat.windFlags.x, mat.windFlags.y, seed, u_frame);
  let wn = transformInstanceNormal(inst, v.normal);
  let ln = safeNormalize(v.normal, vec3f(0.0, 1.0, 0.0));
  let localRad = v.position - ln * dot(v.position, ln);
  let wRad = vec3f(dot(inst.m0.xyz, localRad), dot(inst.m1.xyz, localRad), dot(inst.m2.xyz, localRad));

  var o : PbrVsOut;
  o.clip = u_frame.viewProj * vec4f(wp, 1.0);
  o.worldPos = wp;
  o.worldNorm = wn;
  o.uv = v.uv;
  o.attr = v.attr;
  o.worldRad = wRad;
  o.materialId = matId;
  o.pickId = inst.ids.w;
  o.instSeed = 0.0;
  return o;
}
`;

export const PBR_SCATTER_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(0) @binding(2) var albedoTex : texture_2d_array<f32>;
@group(0) @binding(3) var normalTex : texture_2d_array<f32>;
@group(0) @binding(4) var ormTex    : texture_2d_array<f32>;
@group(0) @binding(5) var texSampler : sampler;
@group(0) @binding(6) var shadowMap : texture_depth_2d;
@group(0) @binding(7) var shadowSampler : sampler_comparison;

@group(1) @binding(0) var<storage, read> scatterRecords : array<CompactScatterRecord>;
@group(1) @binding(1) var<storage, read> visibleIndices : array<u32>;

${PBR_CORE_FRAG_WGSL}

@vertex
fn vs_pbr_scatter(v : VertexIn, @builtin(instance_index) ii : u32) -> PbrVsOut {
  let recIdx = visibleIndices[ii];
  let rec = scatterRecords[recIdx];
  let q = unpackScatterQuat(rec);
  let matId = rec.packed.z >> 16u;
  let mat = materials[matId];
  let seed = f32(rec.packed.w & 0xffffu) * (1.0 / 65535.0);
  let bend = f32(rec.packed.w >> 16u) * (1.0 / 65535.0);

  var wp = rec.posScale.xyz + quatRotate(q, v.position * rec.posScale.w);
  let windW = max(v.attr.z, bend * clamp(v.position.y * 0.25, 0.0, 1.0));
  wp = applyWindSway(wp, windW, max(mat.windFlags.x, 0.14 * bend), mat.windFlags.y, seed, u_frame);
  let wn = safeNormalize(quatRotate(q, v.normal), vec3f(0.0, 1.0, 0.0));
  let ln = safeNormalize(v.normal, vec3f(0.0, 1.0, 0.0));
  let localRad = v.position - ln * dot(v.position, ln);
  let wRad = quatRotate(q, localRad);

  var o : PbrVsOut;
  o.clip = u_frame.viewProj * vec4f(wp, 1.0);
  o.worldPos = wp;
  o.worldNorm = wn;
  o.uv = v.uv;
  o.attr = v.attr;
  o.worldRad = wRad;
  o.materialId = matId;
  o.pickId = (rec.packed.z & 0xffffu) + 0x100000u + (recIdx & 0xffffu);
  o.instSeed = max(seed, 0.01);
  return o;
}
`;

// ============================================================================
// D. Living Procedural Ocean WGSL (Gerstner Waves + Refraction + Beer-Lambert + Caustics + Foam!)
// ============================================================================
export const WATER_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(0) @binding(2) var opaqueSceneTex : texture_2d<f32>;
@group(0) @binding(3) var opaqueDepthTex : texture_depth_2d;
@group(0) @binding(4) var linearClampSampler : sampler;
@group(0) @binding(5) var shadowMap : texture_depth_2d;
@group(0) @binding(6) var shadowSampler : sampler_comparison;

@group(1) @binding(0) var<storage, read> instances : array<RenderInstanceGpu>;

struct WaterOut {
  @builtin(position) clip : vec4f,
  @location(0) worldPos   : vec3f,
  @location(1) waveNorm   : vec3f,
  @location(2) waveCrest  : f32,
  @location(3) @interpolate(flat) materialId : u32,
  @location(4) @interpolate(flat) pickId     : u32,
};

// Exact 1:1 mirror of OCEAN_WAVES in JS sampleOceanHeight()!
var<private> W_DIR_X : array<f32, 6> = array<f32, 6>( 0.860,  0.340, -0.580,  0.960, -0.250,  0.707);
var<private> W_DIR_Z : array<f32, 6> = array<f32, 6>( 0.510,  0.940,  0.815, -0.280, -0.968, -0.707);
var<private> W_AMP   : array<f32, 6> = array<f32, 6>( 0.220,  0.140,  0.090,  0.055,  0.032,  0.018);
var<private> W_LEN   : array<f32, 6> = array<f32, 6>(26.000, 15.500,  9.200,  5.400,  3.100,  1.850);
var<private> W_STEEP : array<f32, 6> = array<f32, 6>( 0.360,  0.320,  0.260,  0.220,  0.180,  0.140);
var<private> W_SPEED : array<f32, 6> = array<f32, 6>( 1.000,  1.080,  1.150,  1.220,  1.300,  1.400);

@vertex
fn vs_water(v : VertexIn, @builtin(instance_index) ii : u32) -> WaterOut {
  let inst = instances[ii];
  var wp = transformInstancePos(inst, v.position);

  let time = u_frame.camPosTime.w;
  let windScale = clamp(u_frame.waterWind.y / 8.0, 0.15, 2.2);
  let ampScale = pow(windScale, 0.85);
  let spdScale = 0.7 + 0.3 * windScale;

  // Attenuate wave height smoothly far beyond 220m to avoid horizon aliasing
  let camDist = length(wp.xz - u_frame.camPosTime.xz);
  let distAtt = 1.0 - smoothstep(140.0, 420.0, camDist) * 0.72;

  var disp = vec3f(0.0);
  var dHdx = 0.0;
  var dHdz = 0.0;
  var crest = 0.0;
  for (var wi = 0u; wi < 6u; wi++) {
    let dx = W_DIR_X[wi];
    let dz = W_DIR_Z[wi];
    let k = TWO_PI / W_LEN[wi];
    let a = W_AMP[wi] * ampScale * distAtt;
    let omega = sqrt(9.81 * k) * W_SPEED[wi] * spdScale;
    let phase = k * (dx * wp.x + dz * wp.z) - omega * time;
    let s = sin(phase);
    let c = cos(phase);
    disp.x += (W_STEEP[wi] * a) * dx * c;
    disp.z += (W_STEEP[wi] * a) * dz * c;
    disp.y += a * s;
    dHdx += k * a * dx * c;
    dHdz += k * a * dz * c;
    crest += max(s, 0.0) * W_STEEP[wi];
  }

  let finalPos = wp + disp;
  let waveN = safeNormalize(vec3f(-dHdx, 1.0, -dHdz), vec3f(0.0, 1.0, 0.0));

  var o : WaterOut;
  o.clip = u_frame.viewProj * vec4f(finalPos, 1.0);
  o.worldPos = finalPos;
  o.waveNorm = waveN;
  o.waveCrest = crest;
  o.materialId = inst.ids.y;
  o.pickId = inst.ids.w;
  return o;
}

// Multi-octave animated capillary ripple normal perturbation
fn sampleCapillaryNormal(p : vec2f, time : f32, windDir : vec2f, fade : f32) -> vec3f {
  let eps = 0.06;
  let p1 = p * 0.65 + windDir * (time * 0.42);
  let p2 = p * 1.45 - vec2f(-windDir.y, windDir.x) * (time * 0.68) + vec2f(7.3, 11.1);
  let p3 = p * 3.20 + windDir * (time * 1.05) + vec2f(-4.2, 19.7);

  let h0  = vnoise2(p1) * 0.50 + vnoise2(p2) * 0.32 + vnoise2(p3) * 0.18;
  let hx  = vnoise2(p1 + vec2f(eps, 0.0)) * 0.50 + vnoise2(p2 + vec2f(eps * 2.2, 0.0)) * 0.32 + vnoise2(p3 + vec2f(eps * 4.5, 0.0)) * 0.18;
  let hz  = vnoise2(p1 + vec2f(0.0, eps)) * 0.50 + vnoise2(p2 + vec2f(0.0, eps * 2.2)) * 0.32 + vnoise2(p3 + vec2f(0.0, eps * 4.5)) * 0.18;

  let str = 0.48 * fade;
  return safeNormalize(vec3f(-(hx - h0) * str / eps, 1.0, -(hz - h0) * str / eps), vec3f(0.0, 1.0, 0.0));
}

// Shimmering dual-layer seabed caustics
fn evalCaustics(p : vec2f, time : f32) -> f32 {
  let c1 = abs(vnoise2(p * 1.35 + vec2f(time * 0.35, -time * 0.25)) * 2.0 - 1.0);
  let c2 = abs(vnoise2(p * 1.72 + vec2f(-time * 0.28, time * 0.41) + vec2f(11.4, 3.7)) * 2.0 - 1.0);
  let net = pow(1.0 - min(c1, c2), 4.0);
  return clamp(net * 1.65, 0.0, 2.0);
}

fn evalWaterShadow(worldPos : vec3f) -> f32 {
  let sc = u_frame.shadowViewProj * vec4f(worldPos + vec3f(0.0, 0.08, 0.0), 1.0);
  let sp = sc.xyz / max(sc.w, 1e-6);
  let suv = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);
  let inB = suv.x > 0.005 && suv.x < 0.995 && suv.y > 0.005 && suv.y < 0.995 && sp.z > 0.0 && sp.z < 1.0;
  let tap = textureSampleCompareLevel(shadowMap, shadowSampler, clamp(suv, vec2f(0.001), vec2f(0.999)), clamp(sp.z - 0.001, 0.0, 1.0));
  return select(1.0, mix(1.0, tap, u_frame.shadowParams.w), inB);
}

@fragment
fn fs_water(i : WaterOut) -> @location(0) vec4f {
  let time = u_frame.camPosTime.w;
  let V = safeNormalize(u_frame.camPosTime.xyz - i.worldPos, vec3f(0.0, 1.0, 0.0));
  let camDist = length(u_frame.camPosTime.xyz - i.worldPos);
  let rippleFade = 1.0 - smoothstep(35.0, 240.0, camDist) * 0.78;

  let windDir = safeNormalize(vec3f(u_frame.waterWind.z, 0.0, u_frame.waterWind.w), vec3f(0.85, 0.0, 0.52)).xz;
  let capN = sampleCapillaryNormal(i.worldPos.xz, time, windDir, rippleFade);
  let N = safeNormalize(vec3f(i.waveNorm.x + capN.x * 0.55, i.waveNorm.y * capN.y, i.waveNorm.z + capN.z * 0.55), vec3f(0.0, 1.0, 0.0));

  let aov = u_frame.modeParams.y;
  if (aov != 0u) {
    if (aov == 1u) { return vec4f(0.03, 0.24, 0.34, 1.0); }
    if (aov == 2u) { return vec4f(N * 0.5 + 0.5, 1.0); }
    if (aov == 3u) { return vec4f(vec3f(0.06), 1.0); }
    if (aov == 4u) { return vec4f(vec3f(0.18, 0.20, 0.24), 1.0); }
    if (aov == 5u) { return vec4f(vec3f(1.0), 1.0); }
    if (aov == 6u) {
      let linD = reversedZToLinearDepth(i.clip.z, u_frame.camRightNear.w, u_frame.camUpFar.w);
      return vec4f(vec3f(clamp(1.0 - log2(1.0 + linD * 0.18) * 0.14, 0.0, 1.0)), 1.0);
    }
    if (aov == 7u) { return vec4f(pickIdToColor(i.pickId), 1.0); }
  }

  let screenUv = i.clip.xy * u_frame.viewport.zw;
  let px = clamp(vec2i(i.clip.xy), vec2i(0), vec2i(u_frame.viewport.xy) - vec2i(1));
  let bgDepthRz = textureLoad(opaqueDepthTex, px, 0);
  let nearP = u_frame.camRightNear.w;
  let farP  = u_frame.camUpFar.w;
  let surfDist = reversedZToLinearDepth(i.clip.z, nearP, farP);
  let bedDist  = select(farP, reversedZToLinearDepth(bgDepthRz, nearP, farP), bgDepthRz > 1e-6);
  let rawWaterDepth = max(bedDist - surfDist, 0.0);

  // Screen-space refraction with foreground occlusion safety guard!
  let refractScale = clamp(rawWaterDepth * 0.22, 0.0, 0.038) * (1.0 - smoothstep(80.0, 260.0, camDist) * 0.6);
  var refrUv = clamp(screenUv + N.xz * refractScale, vec2f(0.002), vec2f(0.998));
  let refrPx = clamp(vec2i(refrUv * u_frame.viewport.xy), vec2i(0), vec2i(u_frame.viewport.xy) - vec2i(1));
  let refrDepthRz = textureLoad(opaqueDepthTex, refrPx, 0);
  let refrBedDist = select(farP, reversedZToLinearDepth(refrDepthRz, nearP, farP), refrDepthRz > 1e-6);
  // If refracted tap hit foreground object ABOVE the water surface, fall back cleanly to unperturbed screenUv!
  let validRefr = refrBedDist >= surfDist - 0.05;
  let finalUv = select(screenUv, refrUv, validRefr);
  let waterDepth = select(rawWaterDepth, max(refrBedDist - surfDist, 0.0), validRefr);

  var seabedCol = textureSampleLevel(opaqueSceneTex, linearClampSampler, finalUv, 0.0).rgb;

  // Animated seabed caustics in shallow clear water
  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let shadowVis = evalWaterShadow(i.worldPos);
  let shallowMask = exp(-waterDepth * 0.34) * smoothstep(0.02, 0.28, waterDepth);
  let caustics = evalCaustics(i.worldPos.xz + N.xz * 0.4, time) * shallowMask * max(sunDir.y, 0.1) * shadowVis;
  seabedCol += u_frame.sunColorAmb.rgb * (caustics * 0.42 * u_frame.sunDirPower.w * 0.35);

  // Physical Beer-Lambert Depth Absorption (turquoise shallow cove -> deep Atlantic sapphire!)
  let mat = materials[i.materialId];
  let sigmaA = select(vec3f(0.42, 0.135, 0.058), mat.absorptionSss.rgb, dot(mat.absorptionSss.rgb, mat.absorptionSss.rgb) > 0.001);
  let transmittance = exp(-sigmaA * min(waterDepth, 35.0));

  let deepScatter = vec3f(0.008, 0.042, 0.078) * max(u_frame.sunColorAmb.w * 0.7 + 0.3, 0.25);
  let shallowScatter = vec3f(0.022, 0.175, 0.205) * (0.35 + 0.65 * max(sunDir.y, 0.1));
  let scatterMix = clamp(1.0 - exp(-waterDepth * 0.22), 0.0, 1.0);
  var volumeCol = mix(shallowScatter, deepScatter, scatterMix);

  // Subsurface turquoise glow through thin sunlit wave crests!
  let crestSSS = pow(max(dot(V, -sunDir + N * 0.45), 0.0), 4.0) * clamp(i.waveCrest * 0.9, 0.0, 1.0);
  volumeCol += vec3f(0.04, 0.36, 0.34) * u_frame.sunColorAmb.rgb * (crestSSS * 0.85 * shadowVis);

  let refracted = seabedCol * transmittance + volumeCol * (vec3f(1.0) - transmittance);

  // Crisp Schlick Fresnel Sky & Cloud Reflection (F0 = 0.02 for water IOR 1.333)
  let NdotV = max(dot(N, V), 1e-4);
  let F = fresnelSchlick(NdotV, vec3f(0.02)).r;
  let R = reflect(-V, N);
  let skyRefl = evalSkyRadiance(vec3f(R.x, max(R.y, 0.015), R.z), u_frame, true);

  // Sparkling GGX Sun Glitter Path across wave micro-facets
  let H = safeNormalize(V + sunDir, N);
  let NdotH = max(dot(N, H), 0.0);
  let NdotL = max(dot(N, sunDir), 0.0);
  let sunSpecTight = D_GGX(NdotH, 0.028) * V_SmithGGX(NdotV, NdotL, 0.028) * NdotL * 0.06;
  let sunSpecBroad = D_GGX(NdotH, 0.14)  * V_SmithGGX(NdotV, NdotL, 0.14)  * NdotL * 0.025;
  var specLight = u_frame.sunColorAmb.rgb * ((sunSpecTight + sunSpecBroad) * u_frame.sunDirPower.w * shadowVis);

  // Dynamic point/spot light reflections on water (lighthouse beacon & harbor lanterns shimmering on waves!)
  let lightCount = min(u_frame.modeParams.z, 8u);
  for (var li = 0u; li < 8u; li++) {
    if (li >= lightCount) { break; }
    let lt = u_frame.lights[li];
    if (lt.spotExtra.w < 0.5) { continue; }
    let toL = lt.posRange.xyz - i.worldPos;
    let d2 = dot(toL, toL);
    let rng = max(lt.posRange.w, 1.0);
    if (d2 >= rng * rng) { continue; }
    let d = sqrt(max(d2, 1e-4));
    let L = toL / d;
    let rr = d2 / (rng * rng);
    let win = clamp(1.0 - rr * rr, 0.0, 1.0);
    var att = (lt.colorPower.w * win * win) / (d2 + 0.4);
    if (lt.dirCos.w > -1.5) {
      let axis = safeNormalize(lt.dirCos.xyz, vec3f(0.0, -1.0, 0.0));
      att *= smoothstep(lt.dirCos.w, max(lt.spotExtra.x, lt.dirCos.w + 0.001), dot(-L, axis));
    }
    let Hlt = safeNormalize(V + L, N);
    let sLt = D_GGX(max(dot(N, Hlt), 0.0), 0.085) * 0.045 * max(dot(N, L), 0.0);
    specLight += lt.colorPower.rgb * (sLt * att);
  }

  var waterCol = mix(refracted, skyRefl, F) + specLight;

  // Animated Frothy Shoreline Foam & Steep-Wave Whitecaps
  let foamN1 = fbm2(i.worldPos.xz * 1.65 + windDir * (time * 0.35));
  let foamN2 = vnoise2(i.worldPos.xz * 4.8 - windDir * (time * 0.6));
  let surfWave = sin(waterDepth * 9.5 - time * 2.8 + foamN1 * 4.5) * 0.5 + 0.5;
  let shoreBand = (1.0 - smoothstep(0.02, 0.92, waterDepth));
  let edgeFoam = smoothstep(0.18, 0.62, shoreBand * (0.65 + 0.55 * surfWave) * (0.55 + 0.65 * foamN1));
  let innerContact = (1.0 - smoothstep(0.0, 0.16, waterDepth)) * (0.6 + 0.4 * foamN2);
  let whitecap = smoothstep(0.74, 1.15, i.waveCrest + foamN1 * 0.35) * clamp((u_frame.waterWind.y - 4.0) * 0.08, 0.0, 0.65);
  let foamMask = clamp(max(max(edgeFoam, innerContact), whitecap), 0.0, 0.95);

  let foamLit = vec3f(0.92, 0.95, 0.98) * (
    u_frame.sunColorAmb.rgb * (max(dot(N, sunDir), 0.1) * u_frame.sunDirPower.w * 0.24 * shadowVis) +
    mix(u_frame.skyHorizon.rgb, u_frame.skyZenith.rgb, 0.4) * (0.45 * max(u_frame.sunColorAmb.w, 0.3))
  );
  waterCol = mix(waterCol, foamLit, foamMask);

  // Soft edge intersection feathering so water meets beach/rocks with zero hard jagged seam
  let edgeAlpha = smoothstep(0.0, 0.06, rawWaterDepth);
  waterCol = mix(seabedCol, waterCol, clamp(max(edgeAlpha, foamMask), 0.0, 1.0));

  // Seamless Aerial Perspective into atmospheric horizon
  waterCol = applyAerialFog(waterCol, i.worldPos, u_frame);

  return vec4f(max(waterCol, vec3f(0.0)), 1.0);
}
`;

// ============================================================================
// E. Optical Glass / Watch Sapphire / Fresnel Lens WGSL (Dual-Pass Back -> Front!)
// ============================================================================
export const GLASS_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(0) @binding(2) var opaqueSceneTex : texture_2d<f32>;
@group(0) @binding(3) var opaqueDepthTex : texture_depth_2d;
@group(0) @binding(4) var linearClampSampler : sampler;
@group(0) @binding(5) var shadowMap : texture_depth_2d;
@group(0) @binding(6) var shadowSampler : sampler_comparison;

@group(1) @binding(0) var<storage, read> instances : array<RenderInstanceGpu>;

struct GlassOut {
  @builtin(position) clip : vec4f,
  @location(0) worldPos   : vec3f,
  @location(1) worldNorm  : vec3f,
  @location(2) attr       : vec4f, // x=curvature, y=cavityAO, z=wind, w=thickness
  @location(3) @interpolate(flat) materialId : u32,
  @location(4) @interpolate(flat) pickId     : u32,
};

@vertex
fn vs_glass(v : VertexIn, @builtin(instance_index) ii : u32) -> GlassOut {
  let inst = instances[ii];
  let wp = transformInstancePos(inst, v.position);
  let wn = transformInstanceNormal(inst, v.normal);
  var o : GlassOut;
  o.clip = u_frame.viewProj * vec4f(wp, 1.0);
  o.worldPos = wp;
  o.worldNorm = wn;
  o.attr = v.attr;
  o.materialId = inst.ids.y;
  o.pickId = inst.ids.w;
  return o;
}

fn evalGlassEnvAndSpec(N : vec3f, V : vec3f, rough : f32, ior : f32, worldPos : vec3f) -> vec3f {
  let NdotV = max(dot(N, V), 1e-4);
  let F = fresnelDielectric(NdotV, ior);
  let R = reflect(-V, N);
  var refl = evalSkyRadiance(R, u_frame, true) * F;

  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let H = safeNormalize(V + sunDir, N);
  let NdotL = max(dot(N, sunDir), 0.0);
  let a = max(rough * rough, 0.002);
  let specSun = fresnelDielectric(max(dot(V, H), 0.0), ior) * D_GGX(max(dot(N, H), 0.0), a) * V_SmithGGX(NdotV, NdotL, a) * NdotL;
  refl += u_frame.sunColorAmb.rgb * (specSun * u_frame.sunDirPower.w);

  // Studio softbox highlights on watch sapphire crystal & glass bevels!
  if (u_frame.modeParams.x == 5u) {
    var boxesPos = array<vec4f, 3>(u_frame.studioBox0Pos, u_frame.studioBox1Pos, u_frame.studioBox2Pos);
    var boxesCol = array<vec4f, 3>(u_frame.studioBox0Col, u_frame.studioBox1Col, u_frame.studioBox2Col);
    for (var bi = 0u; bi < 3u; bi++) {
      let L0 = safeNormalize(boxesPos[bi].xyz, vec3f(0.0, 1.0, 0.0));
      let power = boxesPos[bi].w;
      if (power <= 0.001) { continue; }
      let angW = clamp(boxesCol[bi].w, 0.06, 0.85);
      let centerToRay = dot(L0, R) * R - L0;
      let Lrep = safeNormalize(L0 + centerToRay * clamp(angW / max(length(centerToRay), 1e-4), 0.0, 1.0), L0);
      let NdotLr = max(dot(N, Lrep), 0.0);
      if (NdotLr > 0.0) {
        let Hb = safeNormalize(V + Lrep, N);
        let a1 = max(rough * rough + angW * 0.14, 0.003);
        let Fb = fresnelDielectric(max(dot(V, Hb), 0.0), ior);
        let sb = Fb * D_GGX(max(dot(N, Hb), 0.0), a1) * V_SmithGGX(NdotV, NdotLr, a1) * NdotLr;
        refl += boxesCol[bi].rgb * (sb * power * 0.9);
      }
    }
  }

  // Local point/spot light glints (e.g. lighthouse lamp sparkling through Fresnel prisms!)
  let lightCount = min(u_frame.modeParams.z, 8u);
  for (var li = 0u; li < 8u; li++) {
    if (li >= lightCount) { break; }
    let lt = u_frame.lights[li];
    if (lt.spotExtra.w < 0.5) { continue; }
    let toL = lt.posRange.xyz - worldPos;
    let d2 = dot(toL, toL);
    let rng = max(lt.posRange.w, 0.5);
    if (d2 >= rng * rng) { continue; }
    let d = sqrt(max(d2, 1e-4));
    let L = toL / d;
    let rr = d2 / (rng * rng);
    let win = clamp(1.0 - rr * rr, 0.0, 1.0);
    let att = (lt.colorPower.w * win * win) / (d2 + 0.12);
    let Hl = safeNormalize(V + L, N);
    let nl = max(dot(N, L), 0.0);
    let sl = fresnelDielectric(max(dot(V, Hl), 0.0), ior) * D_GGX(max(dot(N, Hl), 0.0), a) * V_SmithGGX(NdotV, nl, a) * nl;
    refl += lt.colorPower.rgb * (sl * att);
  }
  return refl;
}

// Pass 1 (cullMode: 'front'): Back-face internal reflection (additive blend)
@fragment
fn fs_glass_back(i : GlassOut) -> @location(0) vec4f {
  if (u_frame.modeParams.y != 0u) {
    discard;
    return vec4f(0.0);
  }
  let mat = materials[i.materialId];
  let V = safeNormalize(u_frame.camPosTime.xyz - i.worldPos, vec3f(0.0, 0.0, 1.0));
  let N = -safeNormalize(i.worldNorm, vec3f(0.0, 1.0, 0.0));
  let ior = max(mat.metalClearcoat.w, 1.05);
  let rough = clamp(mat.baseColorRough.w, 0.02, 0.65);

  let internalRefl = evalGlassEnvAndSpec(N, V, rough, ior, i.worldPos) * 0.28;
  let thickness = max(mat.optics.y * max(i.attr.w, 0.25), 0.005);
  let absorb = exp(-max(mat.absorptionSss.rgb, vec3f(0.0)) * thickness);
  return vec4f(internalRefl * absorb * mat.baseColorRough.rgb, 1.0);
}

// Pass 2 (cullMode: 'back'): Front-face optical refraction + chromatic dispersion + Beer-Lambert + Fresnel reflection!
@fragment
fn fs_glass_front(i : GlassOut) -> @location(0) vec4f {
  let mat = materials[i.materialId];
  let N = safeNormalize(i.worldNorm, vec3f(0.0, 1.0, 0.0));
  let V = safeNormalize(u_frame.camPosTime.xyz - i.worldPos, vec3f(0.0, 0.0, 1.0));

  let aov = u_frame.modeParams.y;
  if (aov != 0u) {
    if (aov == 1u) { return vec4f(mat.baseColorRough.rgb, 1.0); }
    if (aov == 2u) { return vec4f(N * 0.5 + 0.5, 1.0); }
    if (aov == 3u) { return vec4f(vec3f(mat.baseColorRough.w), 1.0); }
    if (aov == 4u) { return vec4f(vec3f(clamp(i.attr.x * 2.0, 0.0, 1.0)), 1.0); }
    if (aov == 5u) { return vec4f(vec3f(i.attr.y), 1.0); }
    if (aov == 6u) {
      let linD = reversedZToLinearDepth(i.clip.z, u_frame.camRightNear.w, u_frame.camUpFar.w);
      return vec4f(vec3f(clamp(1.0 - log2(1.0 + linD * 0.18) * 0.14, 0.0, 1.0)), 1.0);
    }
    if (aov == 7u) { return vec4f(pickIdToColor(i.pickId), 1.0); }
  }

  let ior = max(mat.metalClearcoat.w, 1.05);
  let rough = clamp(mat.baseColorRough.w, 0.02, 0.85);
  let transmission = clamp(mat.optics.x, 0.05, 1.0);
  let thickness = max(mat.optics.y * max(i.attr.w, 0.25), 0.004);
  let dispersion = clamp(mat.optics.z, 0.0, 0.18);

  let NdotV = max(dot(N, V), 1e-4);
  let F = fresnelDielectric(NdotV, ior);

  // Project surface normal into camera basis for physical screen-space IOR refraction
  let camR = safeNormalize(u_frame.camRightNear.xyz, vec3f(1.0, 0.0, 0.0));
  let camU = safeNormalize(u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));
  let nViewXY = vec2f(dot(N, camR), -dot(N, camU));

  let screenUv = i.clip.xy * u_frame.viewport.zw;
  let refractMag = (ior - 1.0) * clamp(thickness * 0.35 + 0.035, 0.015, 0.16) * (1.0 - NdotV * 0.55);
  let baseOff = nViewXY * refractMag;

  // 3-tap RGB chromatic dispersion (subtle prism rainbow on curved Fresnel lenses & beveled sapphire!)
  let uvR = clamp(screenUv - baseOff * (1.0 - dispersion * 1.4), vec2f(0.002), vec2f(0.998));
  let uvG = clamp(screenUv - baseOff,                           vec2f(0.002), vec2f(0.998));
  let uvB = clamp(screenUv - baseOff * (1.0 + dispersion * 1.4), vec2f(0.002), vec2f(0.998));

  let bgR = textureSampleLevel(opaqueSceneTex, linearClampSampler, uvR, 0.0).r;
  let bgG = textureSampleLevel(opaqueSceneTex, linearClampSampler, uvG, 0.0).g;
  let bgB = textureSampleLevel(opaqueSceneTex, linearClampSampler, uvB, 0.0).b;
  let refractedBg = vec3f(bgR, bgG, bgB);

  // Physical Beer-Lambert absorption along refracted optical path through glass slab
  let sinT2 = (1.0 - NdotV * NdotV) / (ior * ior);
  let cosT = sqrt(max(1.0 - sinT2, 0.02));
  let opticalPath = thickness / max(cosT, 0.15);
  let beerT = exp(-max(mat.absorptionSss.rgb, vec3f(0.0)) * opticalPath);
  let tintT = mix(vec3f(1.0), mat.baseColorRough.rgb, 0.55);

  let transmitted = refractedBg * beerT * tintT * ((1.0 - F) * transmission);
  let reflected = evalGlassEnvAndSpec(N, V, rough, ior, i.worldPos);

  // Crisp clearcoat rim glint on curved beveled edges
  let rimGlint = pow(1.0 - NdotV, 4.0) * (0.18 + 0.35 * clamp(i.attr.x, 0.0, 1.0));
  let rimCol = evalSkyRadiance(reflect(-V, N), u_frame, true) * rimGlint;

  var col = transmitted + reflected + rimCol + mat.emissiveStrength.rgb * mat.emissiveStrength.w;
  col = applyAerialFog(col, i.worldPos, u_frame);

  return vec4f(max(col, vec3f(0.0)), 1.0);
}
`;

// ============================================================================
// F. GPU Compute Frustum Culling + Indirect Draw Compaction (Baseline WebGPU!)
// ============================================================================
export const CULL_COMPUTE_WGSL = /* wgsl */ `
// 32 bytes — matches CompactScatterRecord
struct CompactScatterRecord {
  posScale : vec4f,
  packed   : vec4u,
};

// 144 bytes (9 x vec4f)
struct CullUniforms {
  planes      : array<vec4f, 6>, // [0..95]   normalized frustum planes (n.xyz, d)
  params      : vec4u,           // [96..111] x = totalCount, y = indexCount, z = firstIndex, w = baseVertex
  camDistInfo : vec4f,           // [112..127] xyz = camPos, w = maxDrawDist (<=0 unlimited)
  boundInfo   : vec4f,           // [128..143] xyz = localBoundCenter, w = localBoundRadius
};

@group(0) @binding(0) var<uniform> u_cull : CullUniforms;
@group(0) @binding(1) var<storage, read> scatterRecords : array<CompactScatterRecord>;
@group(0) @binding(2) var<storage, read_write> visibleIndices : array<u32>;
@group(0) @binding(3) var<storage, read_write> drawArgs : array<atomic<u32>>; // [indexCount, instanceCount, firstIndex, baseVertex, firstInstance=0]

fn quatRotateCull(q : vec4f, v : vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_scatter(@builtin(global_invocation_id) gid : vec3u) {
  let idx = gid.x;
  if (idx >= u_cull.params.x) { return; }

  let rec = scatterRecords[idx];
  let scale = abs(rec.posScale.w);
  if (scale <= 1e-5) { return; }

  let qxy = unpack2x16snorm(rec.packed.x);
  let qzw = unpack2x16snorm(rec.packed.y);
  let qRaw = vec4f(qxy.x, qxy.y, qzw.x, qzw.y);
  let qLen2 = dot(qRaw, qRaw);
  let q = select(vec4f(0.0, 0.0, 0.0, 1.0), qRaw * inverseSqrt(qLen2), qLen2 > 1e-8);

  let worldCenter = rec.posScale.xyz + quatRotateCull(q, u_cull.boundInfo.xyz * scale);
  let worldRadius = max(u_cull.boundInfo.w * scale, 0.25);

  // Distance cull if configured
  let maxDist = u_cull.camDistInfo.w;
  if (maxDist > 0.0) {
    let diff = worldCenter - u_cull.camDistInfo.xyz;
    if (dot(diff, diff) > (maxDist + worldRadius) * (maxDist + worldRadius)) { return; }
  }

  // 6-plane Reversed-Z camera frustum sphere test
  for (var p = 0u; p < 6u; p++) {
    let pl = u_cull.planes[p];
    if (dot(pl.xyz, worldCenter) + pl.w < -worldRadius) { return; }
  }

  let outSlot = atomicAdd(&drawArgs[1], 1u);
  visibleIndices[outSlot] = idx;
}
`;

// ============================================================================
// G. Post-Processing WGSL: Half-Res Karis Bloom + True AgX Punchy Composite
// ============================================================================
export const BLOOM_WGSL = /* wgsl */ `
// 32 bytes (2 x vec4f)
struct BloomUniforms {
  texelDir : vec4f, // xy = 1/srcSize, zw = blur direction (1,0) or (0,1)
  params   : vec4f, // x = threshold, y = softKnee, z = spread, w = pad
};

@group(0) @binding(0) var<uniform> u_bloom : BloomUniforms;
@group(0) @binding(1) var srcTex : texture_2d<f32>;
@group(0) @binding(2) var linearClampSampler : sampler;

struct PostOut {
  @builtin(position) clip : vec4f,
  @location(0) uv         : vec2f,
};

@vertex
fn vs_post(@builtin(vertex_index) vi : u32) -> PostOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  var o : PostOut;
  o.clip = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return o;
}

fn luma(c : vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn softThreshold(c : vec3f, threshold : f32, knee : f32) -> vec3f {
  let br = max(c.r, max(c.g, c.b));
  let k = max(threshold * knee, 1e-4);
  let soft = clamp(br - threshold + k, 0.0, 2.0 * k);
  let softTerm = (soft * soft) / (4.0 * k);
  let contrib = max(softTerm, br - threshold) / max(br, 1e-4);
  return c * clamp(contrib, 0.0, 1.0);
}

// Half-res bright pass with Karis firefly suppression
@fragment
fn fs_bloom_bright(i : PostOut) -> @location(0) vec4f {
  let d = u_bloom.texelDir.xy * 0.75;
  let c0 = max(textureSampleLevel(srcTex, linearClampSampler, i.uv + vec2f(-d.x, -d.y), 0.0).rgb, vec3f(0.0));
  let c1 = max(textureSampleLevel(srcTex, linearClampSampler, i.uv + vec2f( d.x, -d.y), 0.0).rgb, vec3f(0.0));
  let c2 = max(textureSampleLevel(srcTex, linearClampSampler, i.uv + vec2f(-d.x,  d.y), 0.0).rgb, vec3f(0.0));
  let c3 = max(textureSampleLevel(srcTex, linearClampSampler, i.uv + vec2f( d.x,  d.y), 0.0).rgb, vec3f(0.0));

  let w0 = 1.0 / (1.0 + luma(c0));
  let w1 = 1.0 / (1.0 + luma(c1));
  let w2 = 1.0 / (1.0 + luma(c2));
  let w3 = 1.0 / (1.0 + luma(c3));
  let avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-4);

  let bright = min(softThreshold(avg, u_bloom.params.x, u_bloom.params.y), vec3f(18.0));
  return vec4f(bright, 1.0);
}

// 9-tap separable Gaussian blur
@fragment
fn fs_bloom_blur(i : PostOut) -> @location(0) vec4f {
  let stepUv = u_bloom.texelDir.xy * u_bloom.texelDir.zw * max(u_bloom.params.z, 1.0);
  var weights = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  var offsets = array<f32, 5>(0.0, 1.3846154, 3.2307692, 5.1, 7.0);

  var acc = textureSampleLevel(srcTex, linearClampSampler, i.uv, 0.0).rgb * weights[0];
  for (var k = 1u; k < 5u; k++) {
    let off = stepUv * offsets[k];
    acc += textureSampleLevel(srcTex, linearClampSampler, clamp(i.uv + off, vec2f(0.001), vec2f(0.999)), 0.0).rgb * weights[k];
    acc += textureSampleLevel(srcTex, linearClampSampler, clamp(i.uv - off, vec2f(0.001), vec2f(0.999)), 0.0).rgb * weights[k];
  }
  return vec4f(max(acc, vec3f(0.0)), 1.0);
}
`;

export const COMPOSITE_AGX_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var hdrTex : texture_2d<f32>;
@group(0) @binding(2) var bloomTex : texture_2d<f32>;
@group(0) @binding(3) var linearClampSampler : sampler;

struct PostOut {
  @builtin(position) clip : vec4f,
  @location(0) uv         : vec2f,
};

@vertex
fn vs_composite(@builtin(vertex_index) vi : u32) -> PostOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  var o : PostOut;
  o.clip = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return o;
}

fn calcLuma(c : vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn agxDefaultContrastApprox(x : vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5     * x4 * x2
       - 40.14    * x4 * x
       + 31.96    * x4
       -  6.868   * x2 * x
       +  0.4298  * x2
       +  0.1191  * x
       -  0.00232;
}

// True Troy Sobotka AgX Filmic Punchy Tone Mapping (explicit row dot products -> zero transpose bugs!)
fn tonemapAgxPunchy(colIn : vec3f) -> vec3f {
  let col = max(colIn, vec3f(0.0));

  // AgX Inset Matrix (row-explicit dot products)
  var val = vec3f(
    dot(vec3f(0.842479062253094,  0.0784335999999992, 0.0792237451477643), col),
    dot(vec3f(0.0423282422610123, 0.878468636469772,  0.0791661274605434), col),
    dot(vec3f(0.0423756549057051, 0.0784336,          0.879142973793104),  col)
  );

  val = clamp(log2(max(val, vec3f(1e-6))), vec3f(-12.47393), vec3f(4.026069));
  val = (val - (-12.47393)) / (4.026069 - (-12.47393));
  val = agxDefaultContrastApprox(val);

  // AgX Outset Matrix (inverse inset, row-explicit dot products)
  val = vec3f(
    dot(vec3f( 1.19687900512017,   -0.0980208811401368, -0.0990297440797205), val),
    dot(vec3f(-0.0528968517574562,  1.15190312990417,   -0.0989611768448433), val),
    dot(vec3f(-0.0529716355144438, -0.0980434501171241,  1.15107367264116),   val)
  );
  val = clamp(val, vec3f(0.0), vec3f(1.0));

  // Punchy Cinema Grade: velvety shadow toe + vibrant mid-saturation + clean highlight rolloff
  let l = calcLuma(val);
  let toe = mix(0.80, 1.0, smoothstep(0.0, 0.25, l));
  let xToe = val * toe;
  var punchy = pow(max(xToe, vec3f(1e-6)), vec3f(1.18));
  let pl = calcLuma(punchy);
  let sat = mix(1.16, 1.02, smoothstep(0.55, 0.95, pl));
  punchy = mix(vec3f(pl), punchy, sat);
  return clamp(punchy, vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c : vec3f) -> vec3f {
  let x = clamp(c, vec3f(0.0), vec3f(1.0));
  let lo = x * 12.92;
  let hi = 1.055 * pow(max(x, vec3f(1e-6)), vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, x <= vec3f(0.0031308));
}

@fragment
fn fs_composite(i : PostOut) -> @location(0) vec4f {
  let px = clamp(vec2i(i.clip.xy), vec2i(0), vec2i(u_frame.viewport.xy) - vec2i(1));
  let hdr = max(textureLoad(hdrTex, px, 0).rgb, vec3f(0.0));

  // Diagnostic AOV modes bypass AgX filmic tone mapping & vignette for exact inspection
  let aov = u_frame.modeParams.y;
  if (aov != 0u) {
    let vis = select(clamp(hdr, vec3f(0.0), vec3f(1.0)), linearToSrgb(hdr), aov == 1u);
    return vec4f(vis, 1.0);
  }

  let bloom = max(textureSampleLevel(bloomTex, linearClampSampler, i.uv, 0.0).rgb, vec3f(0.0));
  let bloomStr = u_frame.renderParams.y;
  let exposure = max(u_frame.renderParams.x, 0.05);
  let vigStr   = u_frame.renderParams.w;

  let vuv = i.uv * 2.0 - 1.0;
  let vig = clamp(1.0 - dot(vuv, vuv) * vigStr, 0.72, 1.0);

  let combined = (hdr + bloom * bloomStr) * exposure * vig;
  // Troy Sobotka's AgX polynomial already outputs display-encoded sRGB [0..1] (no second gamma!)
  let displayCol = tonemapAgxPunchy(combined);
  return vec4f(displayCol, 1.0);
}
`;

// ============================================================================
// H. On-Demand GPU Pick-ID Pass WGSL (r32uint exact stablePickId readback!)
// ============================================================================
export const PICK_MESH_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(1) @binding(0) var<storage, read> instances : array<RenderInstanceGpu>;

struct PickOut {
  @builtin(position) clip : vec4f,
  @location(0) @interpolate(flat) pickId : u32,
};

@vertex
fn vs_pick_mesh(v : VertexIn, @builtin(instance_index) ii : u32) -> PickOut {
  let inst = instances[ii];
  let mat = materials[inst.ids.y];
  let seed = f32(inst.ids.w & 1023u) * 0.0009765625;
  var wp = transformInstancePos(inst, v.position);
  wp = applyWindSway(wp, v.attr.z, mat.windFlags.x, mat.windFlags.y, seed, u_frame);

  var o : PickOut;
  o.clip = u_frame.viewProj * vec4f(wp, 1.0);
  o.pickId = inst.ids.w;
  return o;
}

@fragment
fn fs_pick(i : PickOut) -> @location(0) vec4u {
  return vec4u(i.pickId, 0u, 0u, 1u);
}
`;

export const PICK_SCATTER_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_frame : FrameUniforms;
@group(0) @binding(1) var<storage, read> materials : array<MaterialGpu>;
@group(1) @binding(0) var<storage, read> scatterRecords : array<CompactScatterRecord>;
@group(1) @binding(1) var<storage, read> visibleIndices : array<u32>;

struct PickOut {
  @builtin(position) clip : vec4f,
  @location(0) @interpolate(flat) pickId : u32,
};

@vertex
fn vs_pick_scatter(v : VertexIn, @builtin(instance_index) ii : u32) -> PickOut {
  let recIdx = visibleIndices[ii];
  let rec = scatterRecords[recIdx];
  let q = unpackScatterQuat(rec);
  let mat = materials[rec.packed.z >> 16u];
  let seed = f32(rec.packed.w & 0xffffu) * (1.0 / 65535.0);
  let bend = f32(rec.packed.w >> 16u) * (1.0 / 65535.0);
  var wp = rec.posScale.xyz + quatRotate(q, v.position * rec.posScale.w);
  let windW = max(v.attr.z, bend * clamp(v.position.y * 0.25, 0.0, 1.0));
  wp = applyWindSway(wp, windW, max(mat.windFlags.x, 0.14 * bend), mat.windFlags.y, seed, u_frame);

  var o : PickOut;
  o.clip = u_frame.viewProj * vec4f(wp, 1.0);
  o.pickId = (rec.packed.z & 0xffffu) + 0x100000u + (recIdx & 0xffffu);
  return o;
}

@fragment
fn fs_pick(i : PickOut) -> @location(0) vec4u {
  return vec4u(i.pickId, 0u, 0u, 1u);
}
`;
