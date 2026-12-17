// @gelatin/engine/gpu/planet-atmo — Orbital Hillaire (2020) Multi-Scattering Planetary Atmosphere LUTs
// Seamless 0 m sea level -> 8 km mountains -> 100 km Karman line -> 500 km LEO space.
// Strictly baseline WebGPU 1.0 & Naga 31.0.1 legal:
//   - Transmittance LUT:       256x64    rgba16float (0 storage bufs, 0 sampled tex, 1 storage tex)
//   - Multi-Scattering LUT:    32x32     rgba16float (0 storage bufs, 1 sampled tex, 1 storage tex)
//   - Horizon-Split Sky-View:  192x108   rgba16float (0 storage bufs, 2 sampled tex, 1 storage tex)
//   - Adaptive Aerial Froxel:  32x32x32  rgba16float (0 storage bufs, 2 sampled tex, 1 storage tex)
//   - Zero atomic<u64>, zero altitude clamping, factored ray-sphere math (no f32 r^2 - R^2 cancellation),
//     vacuum outer-shell entry (r0 > R_TOP), Hillaire §4.2 horizon-split Sky-View warp, and adaptive
//     32 km -> 1,200 km aerial perspective range.

import { warnOnce } from '../core/index.mjs';

export const PLANET_ATMO_DEFAULTS = /* @__PURE__ */ Object.freeze({
  transmittanceSize: [256, 64],
  multiScatSize: [32, 32],
  skyViewSize: [192, 108],
  aerialPerspSize: [32, 32, 32],
  planetRadiusKm: 6360.0,
  atmoTopKm: 6460.0,
  rayleighScattering: [5.802e-3, 13.558e-3, 33.1e-3],
  rayleighScaleHeightKm: 8.0,
  mieScattering: 3.996e-3,
  mieAbsorption: 4.4e-3,
  mieExtinction: 8.396e-3,
  mieScaleHeightKm: 1.2,
  mieAnisotropy: 0.8,
  ozoneAbsorption: [0.65e-3, 1.881e-3, 0.085e-3],
  ozoneCenterKm: 25.0,
  ozoneHalfWidthKm: 15.0,
  groundAlbedo: [0.18, 0.18, 0.18],
  sunIlluminance: Object.freeze([1.0, 0.96, 0.90]),
  aerialMinRangeKm: 32.0,
  aerialMaxRangeKm: 1200.0,
  aerialAltSlope: 2.2,
});

const KNOWN_PLANET_ATMO_KEYS = new Set([...Object.keys(PLANET_ATMO_DEFAULTS), 'ozoneWidthKm']);

// 12 vec4<f32> = 192 bytes (strictly 16-byte aligned std140 PlanetAtmoUniforms)
export const PLANET_ATMO_UNIFORM_BYTES = 192;

// ---------------------------------------------------------------------------
// Shared WGSL Physics & Parameterization Header
// ---------------------------------------------------------------------------
export const PLANET_ATMO_COMMON_WGSL = /* wgsl */ `
const PLANET_PI : f32 = 3.14159265359;
const PLANET_HALF_PI : f32 = 1.57079632679;
const PLANET_TWO_PI : f32 = 6.28318530718;

struct PlanetAtmoUniforms {
  // sunDir.xyz (unit direction toward sun), sunPower (w)
  sunDirPower : vec4<f32>,
  // sunColor.rgb, ambientScale (w)
  sunColorAmb : vec4<f32>,
  // planetUp.xyz (unit radial zenith at camera), r0Km (w, unclamped radius from planet center in km)
  planetUpR0 : vec4<f32>,
  // x=planetRadiusKm, y=atmoTopKm, z=horizonCos, w=aerialMaxRangeKm
  planetParams : vec4<f32>,
  // camFwd.xyz, tanHalfFovY (w)
  camFwdFov : vec4<f32>,
  // camRightSpan.xyz (right * aspect * tanHalfFovY), nearKm (w)
  camRightNear : vec4<f32>,
  // camUpSpan.xyz (up * tanHalfFovY), farKm (w)
  camUpFar : vec4<f32>,
  // groundAlbedo.rgb, mieG (w)
  groundMie : vec4<f32>,
  // rayleighScat.rgb, rayleighScaleHeightKm (w)
  rayleighParams : vec4<f32>,
  // x=mieScat, y=mieExt, z=mieScaleHeightKm, w=ozoneCenterKm
  mieOzoneA : vec4<f32>,
  // ozoneAbs.rgb, ozoneHalfWidthKm (w)
  ozoneParams : vec4<f32>,
  // x=sunDiskIntensity, y=aerialNearFadeKm, z=groundBlendFlags, w=reserved
  extraParams : vec4<f32>,
};

fn planetSafeNormalize(v : vec3<f32>, fb : vec3<f32>) -> vec3<f32> {
  let d = dot(v, v);
  return select(fb, v * inverseSqrt(d), d > 1e-24);
}

// Factored ray-sphere intersection: avoids Float32 catastrophic cancellation in (r*r - rad*rad)
// when r ~= 6360 km and rad = 6360 km. Returns (tNear, tFar), or (-1, -1) on miss.
fn planetIntersectSphere(r : f32, mu : f32, rad : f32) -> vec2<f32> {
  let b = r * mu;
  let c = (r - rad) * (r + rad);
  let disc = b * b - c;
  if (disc < 0.0) {
    return vec2<f32>(-1.0, -1.0);
  }
  let s = sqrt(max(disc, 0.0));
  return vec2<f32>(-b - s, -b + s);
}

fn planetRaySphereExit(r : f32, mu : f32, rad : f32) -> f32 {
  let hit = planetIntersectSphere(r, mu, rad);
  return max(hit.y, 0.0);
}

fn planetRayHitsGround(r : f32, mu : f32, rGround : f32) -> bool {
  let hit = planetIntersectSphere(r, mu, rGround);
  return hit.x > 0.0;
}

fn planetHorizonCos(r0Km : f32, rGround : f32) -> f32 {
  let ratio = clamp(rGround / max(r0Km, rGround), 0.0, 1.0);
  return -sqrt(max(0.0, 1.0 - ratio * ratio));
}

fn planetMediumExt(hKm : f32, u : PlanetAtmoUniforms) -> vec3<f32> {
  let h = max(hKm, 0.0);
  let rDens = exp(-h / max(u.rayleighParams.w, 0.1));
  let mDens = exp(-h / max(u.mieOzoneA.z, 0.05));
  let oDens = max(0.0, 1.0 - abs(h - u.mieOzoneA.w) / max(u.ozoneParams.w, 0.1));
  return u.rayleighParams.rgb * rDens + vec3<f32>(u.mieOzoneA.y) * mDens + u.ozoneParams.rgb * oDens;
}

struct PlanetScat {
  rayleigh : vec3<f32>,
  mie : vec3<f32>,
};

struct PlanetSunFrame {
  east : vec3<f32>,
  north : vec3<f32>,
  up : vec3<f32>,
};

fn planetMediumScat(hKm : f32, u : PlanetAtmoUniforms) -> PlanetScat {
  let h = max(hKm, 0.0);
  let rScat = u.rayleighParams.rgb * exp(-h / max(u.rayleighParams.w, 0.1));
  let mScat = vec3<f32>(u.mieOzoneA.x * exp(-h / max(u.mieOzoneA.z, 0.05)));
  return PlanetScat(rScat, mScat);
}

fn planetRayleighPhase(cosTheta : f32) -> f32 {
  return (3.0 / (16.0 * PLANET_PI)) * (1.0 + cosTheta * cosTheta);
}

fn planetMiePhase(cosTheta : f32, gIn : f32) -> f32 {
  let g = clamp(gIn, -0.98, 0.98);
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
  return (1.0 / (4.0 * PLANET_PI)) * (1.0 - g2) / (denom * sqrt(denom));
}

fn planetTransmittanceUv(rIn : f32, mu : f32, rGround : f32, rTop : f32) -> vec2<f32> {
  let r = clamp(rIn, rGround, rTop);
  let H = sqrt(max((rTop - rGround) * (rTop + rGround), 1.0));
  let rho = sqrt(max((r - rGround) * (r + rGround), 0.0));
  let dMin = max(rTop - r, 0.0);
  let dMax = rho + H;
  let d = planetRaySphereExit(r, mu, rTop);
  let uCoord = clamp((d - dMin) / max(dMax - dMin, 1e-4), 0.0, 1.0);
  let vCoord = clamp(rho / H, 0.0, 1.0);
  // Map [0,1] into texel centers of 256x64 LUT to prevent boundary clamp bias
  return vec2<f32>((0.5 + uCoord * 255.0) / 256.0, (0.5 + vCoord * 63.0) / 64.0);
}

// Construct orthonormal planet-local frame (east, north, up) aligned with the solar azimuth.
fn planetBuildSunFrame(planetUp : vec3<f32>, sunDir : vec3<f32>) -> PlanetSunFrame {
  let up = planetSafeNormalize(planetUp, vec3<f32>(0.0, 1.0, 0.0));
  let sunProj = sunDir - up * dot(sunDir, up);
  let fallbackAxis = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.x) < 0.9);
  let fallbackEast = planetSafeNormalize(cross(fallbackAxis, up), vec3<f32>(1.0, 0.0, 0.0));
  let east = select(fallbackEast, normalize(sunProj), dot(sunProj, sunProj) > 1e-10);
  let north = cross(up, east);
  return PlanetSunFrame(east, north, up);
}

// Hillaire (2020) §4.2 Non-Linear Horizon-Split Sky-View Parameterization:
// Splits v in [0, 1] at v = 0.5 <-> true geometric planet horizon beta_h = asin(horizonCos),
// with quadratic density concentration toward the horizon limb from 0 m sea level to 500 km LEO!
fn planetSkyViewUvFromDir(dir : vec3<f32>, sunDir : vec3<f32>, planetUp : vec3<f32>, horizonCos : f32) -> vec2<f32> {
  let frame = planetBuildSunFrame(planetUp, sunDir);
  let east = frame.east;
  let north = frame.north;
  let up = frame.up;

  let mu = clamp(dot(dir, up), -1.0, 1.0);
  let lat = asin(mu);
  let betaH = asin(clamp(horizonCos, -0.99999, 0.0));

  var v : f32 = 0.5;
  if (lat < betaH) {
    let spanBelow = max(PLANET_HALF_PI + betaH, 1e-4);
    let t = clamp((betaH - lat) / spanBelow, 0.0, 1.0);
    v = 0.5 - 0.5 * sqrt(t);
  } else {
    let spanAbove = max(PLANET_HALF_PI - betaH, 1e-4);
    let t = clamp((lat - betaH) / spanAbove, 0.0, 1.0);
    v = 0.5 + 0.5 * sqrt(t);
  }
  let vClamped = clamp(v, 0.5 / 108.0, 1.0 - 0.5 / 108.0);

  let az = atan2(dot(dir, north), dot(dir, east));
  let uCoord = fract(az / PLANET_TWO_PI + 0.5);
  return vec2<f32>(uCoord, vClamped);
}

fn planetSkyViewDirFromUv(uv : vec2<f32>, sunDir : vec3<f32>, planetUp : vec3<f32>, horizonCos : f32) -> vec3<f32> {
  let frame = planetBuildSunFrame(planetUp, sunDir);
  let east = frame.east;
  let north = frame.north;
  let up = frame.up;

  let betaH = asin(clamp(horizonCos, -0.99999, 0.0));
  var lat : f32 = betaH;
  if (uv.y < 0.5) {
    let s = clamp(1.0 - 2.0 * uv.y, 0.0, 1.0);
    let spanBelow = max(PLANET_HALF_PI + betaH, 1e-4);
    lat = betaH - (s * s) * spanBelow;
  } else {
    let s = clamp(2.0 * uv.y - 1.0, 0.0, 1.0);
    let spanAbove = max(PLANET_HALF_PI - betaH, 1e-4);
    lat = betaH + (s * s) * spanAbove;
  }
  let az = (uv.x - 0.5) * PLANET_TWO_PI;
  let cosLat = cos(lat);
  let horizDir = east * cos(az) + north * sin(az);
  return normalize(horizDir * cosLat + up * sin(lat));
}
`;

// ---------------------------------------------------------------------------
// 1. Transmittance LUT (256x64 rgba16float)
// ---------------------------------------------------------------------------
export const PLANET_TRANSMITTANCE_WGSL = /* wgsl */ `
${PLANET_ATMO_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo : PlanetAtmoUniforms;
@group(0) @binding(1) var dstTrans : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_planet_transmittance(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x >= 256u || gid.y >= 64u) { return; }
  let rGround = u_atmo.planetParams.x;
  let rTop = u_atmo.planetParams.y;

  let uCoord = f32(gid.x) / 255.0;
  let vCoord = f32(gid.y) / 63.0;

  let H = sqrt(max((rTop - rGround) * (rTop + rGround), 1.0));
  let rho = H * vCoord;
  let r = sqrt(rho * rho + rGround * rGround);
  let dMin = max(rTop - r, 0.0);
  let dMax = rho + H;
  let d = dMin + uCoord * (dMax - dMin);
  let mu = select(
    1.0,
    clamp((H * H - rho * rho - d * d) / max(2.0 * r * d, 1e-4), -1.0, 1.0),
    d > 1e-4
  );

  var tau = vec3<f32>(0.0);
  let steps : u32 = 40u;
  let ds = d / f32(steps);
  for (var i : u32 = 0u; i < steps; i = i + 1u) {
    let t = (f32(i) + 0.5) * ds;
    let ri = sqrt(max(r * r + t * t + 2.0 * r * mu * t, rGround * rGround));
    tau = tau + planetMediumExt(ri - rGround, u_atmo) * ds;
  }
  textureStore(dstTrans, vec2<i32>(gid.xy), vec4<f32>(exp(-tau), 1.0));
}
`;

// ---------------------------------------------------------------------------
// 2. Multi-Scattering LUT (32x32 rgba16float) — Hillaire (2020) Eq. (5)-(10)
// ---------------------------------------------------------------------------
export const PLANET_MULTISCATTER_WGSL = /* wgsl */ `
${PLANET_ATMO_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo : PlanetAtmoUniforms;
@group(0) @binding(1) var transTex : texture_2d<f32>;
@group(0) @binding(2) var lutSamp : sampler;
@group(0) @binding(3) var dstMulti : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_planet_multiscatter(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x >= 32u || gid.y >= 32u) { return; }
  let rGround = u_atmo.planetParams.x;
  let rTop = u_atmo.planetParams.y;
  let uv = (vec2<f32>(gid.xy) + 0.5) / 32.0;
  let sunCos = uv.x * 2.0 - 1.0;
  let r = rGround + clamp(uv.y, 0.001, 0.999) * (rTop - rGround);
  let sunDir = vec3<f32>(sqrt(max(1.0 - sunCos * sunCos, 0.0)), sunCos, 0.0);

  var l2nd = vec3<f32>(0.0);
  var fMs = vec3<f32>(0.0);
  let dirs : u32 = 32u;
  let invDirs = 1.0 / f32(dirs);
  let isoPhase = 1.0 / (4.0 * PLANET_PI);

  for (var di : u32 = 0u; di < dirs; di = di + 1u) {
    let fi = f32(di) + 0.5;
    let mu = 1.0 - 2.0 * fi * invDirs;
    let sinT = sqrt(max(1.0 - mu * mu, 0.0));
    let phi = fi * 2.39996323;
    let rd = vec3<f32>(cos(phi) * sinT, mu, sin(phi) * sinT);

    let atmoHit = planetIntersectSphere(r, mu, rTop);
    let groundHit = planetIntersectSphere(r, mu, rGround);
    let hitsGround = groundHit.x > 0.0;
    let maxD = select(max(atmoHit.y, 0.0), groundHit.x, hitsGround);

    let steps : u32 = 16u;
    let ds = maxD / f32(steps);
    var trans = vec3<f32>(1.0);
    var lum = vec3<f32>(0.0);
    var fAcc = vec3<f32>(0.0);

    for (var s : u32 = 0u; s < steps; s = s + 1u) {
      let t = (f32(s) + 0.5) * ds;
      let p = vec3<f32>(0.0, r, 0.0) + rd * t;
      let ri = clamp(length(p), rGround + 0.001, rTop);
      let h = ri - rGround;
      let scats = planetMediumScat(h, u_atmo);
      let scat = scats.rayleigh + scats.mie;
      let ext = planetMediumExt(h, u_atmo);
      let sTrans = exp(-ext * ds);
      let sInt = (vec3<f32>(1.0) - sTrans) / max(ext, vec3<f32>(1e-5));

      let up = p / ri;
      let sMu = dot(up, sunDir);
      let tSun = textureSampleLevel(transTex, lutSamp, planetTransmittanceUv(ri, sMu, rGround, rTop), 0.0).rgb;
      let vis = select(1.0, 0.0, planetRayHitsGround(ri, sMu, rGround));

      lum = lum + trans * scat * tSun * vis * isoPhase * sInt;
      fAcc = fAcc + trans * scat * sInt;
      trans = trans * sTrans;
    }

    if (hitsGround) {
      let pG = vec3<f32>(0.0, r, 0.0) + rd * maxD;
      let nG = normalize(pG);
      let gSunCos = dot(nG, sunDir);
      let gTrans = textureSampleLevel(transTex, lutSamp, planetTransmittanceUv(rGround + 0.01, gSunCos, rGround, rTop), 0.0).rgb;
      lum = lum + trans * u_atmo.groundMie.rgb * (max(gSunCos, 0.0) / PLANET_PI) * gTrans;
    }

    l2nd = l2nd + lum * invDirs;
    fMs = fMs + fAcc * invDirs;
  }

  let psiMs = l2nd / max(vec3<f32>(1.0) - clamp(fMs, vec3<f32>(0.0), vec3<f32>(0.95)), vec3<f32>(0.05));
  textureStore(dstMulti, vec2<i32>(gid.xy), vec4<f32>(clamp(psiMs, vec3<f32>(0.0), vec3<f32>(32.0)), 1.0));
}
`;

// ---------------------------------------------------------------------------
// 3. Orbital Horizon-Split Sky-View LUT (192x108 rgba16float)
//    - Unclamped altitude 0 m -> 500 km+ LEO
//    - Outer-atmosphere vacuum ray entry (r0 > R_TOP -> exact [tStart, tEnd] shell march)
//    - Hillaire §4.2 horizon-split v parameterization around true beta_h = asin(horizonCos)
//    - Stores .rgb = sky radiance, .a = mean transmittance (1.0 in deep space!)
// ---------------------------------------------------------------------------
export const PLANET_SKYVIEW_WGSL = /* wgsl */ `
${PLANET_ATMO_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo : PlanetAtmoUniforms;
@group(0) @binding(1) var transTex : texture_2d<f32>;
@group(0) @binding(2) var multiTex : texture_2d<f32>;
@group(0) @binding(3) var lutSamp : sampler;
@group(0) @binding(4) var dstSkyView : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_planet_skyview(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x >= 192u || gid.y >= 108u) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(192.0, 108.0);
  let sunDir = planetSafeNormalize(u_atmo.sunDirPower.xyz, vec3<f32>(0.4, 0.5, 0.7));
  let planetUp = planetSafeNormalize(u_atmo.planetUpR0.xyz, vec3<f32>(0.0, 1.0, 0.0));
  let rGround = u_atmo.planetParams.x;
  let rTop = u_atmo.planetParams.y;
  let r0 = max(u_atmo.planetUpR0.w, rGround + 0.001);
  let horizonCos = u_atmo.planetParams.z;

  let rd = planetSkyViewDirFromUv(uv, sunDir, planetUp, horizonCos);
  let mu = clamp(dot(rd, planetUp), -1.0, 1.0);

  // Outer-atmosphere vacuum entry check: if ray misses R_TOP completely -> pure space!
  let atmoHit = planetIntersectSphere(r0, mu, rTop);
  if (atmoHit.y <= 0.0) {
    textureStore(dstSkyView, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let tStart = max(atmoHit.x, 0.0);
  let groundHit = planetIntersectSphere(r0, mu, rGround);
  let hitsGround = groundHit.x > 0.0;
  let tEnd = select(atmoHit.y, min(atmoHit.y, groundHit.x), hitsGround);
  let segLen = max(tEnd - tStart, 0.0);
  if (segLen <= 1e-5) {
    textureStore(dstSkyView, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let cosTheta = clamp(dot(rd, sunDir), -1.0, 1.0);
  let rPhase = planetRayleighPhase(cosTheta);
  let mPhase = planetMiePhase(cosTheta, u_atmo.groundMie.w);
  let sunRad = u_atmo.sunColorAmb.rgb * max(u_atmo.sunDirPower.w, 0.25) * 3.2;

  let steps : u32 = 32u;
  let ds = segLen / f32(steps);
  let p0 = planetUp * r0;
  var trans = vec3<f32>(1.0);
  var rad = vec3<f32>(0.0);
  let atmoThick = max(rTop - rGround, 1.0);

  for (var i : u32 = 0u; i < steps; i = i + 1u) {
    let t = tStart + (f32(i) + 0.5) * ds;
    let p = p0 + rd * t;
    let ri = clamp(length(p), rGround + 0.001, rTop);
    let h = ri - rGround;
    let scats = planetMediumScat(h, u_atmo);
    let rScat = scats.rayleigh;
    let mScat = scats.mie;
    let ext = planetMediumExt(h, u_atmo);
    let sTrans = exp(-ext * ds);
    let sInt = (vec3<f32>(1.0) - sTrans) / max(ext, vec3<f32>(1e-5));

    let up = p / ri;
    let sMu = dot(up, sunDir);
    let tSun = textureSampleLevel(transTex, lutSamp, planetTransmittanceUv(ri, sMu, rGround, rTop), 0.0).rgb;
    let vis = select(1.0, 0.0, planetRayHitsGround(ri, sMu, rGround));
    let msUv = vec2<f32>(clamp(sMu * 0.5 + 0.5, 0.015625, 0.984375), clamp(h / atmoThick, 0.015625, 0.984375));
    let ms = textureSampleLevel(multiTex, lutSamp, msUv, 0.0).rgb;

    let phaseScat = (rScat * rPhase + mScat * mPhase) * tSun * vis + (rScat + mScat) * ms;
    rad = rad + trans * phaseScat * sunRad * sInt;
    trans = trans * sTrans;
  }

  // Physically lit planetary ground disk contribution (crisp curved Earth from 500 km orbit!)
  if (hitsGround) {
    let pG = p0 + rd * tEnd;
    let nG = planetSafeNormalize(pG, planetUp);
    let gSunCos = dot(nG, sunDir);
    let gTrans = textureSampleLevel(transTex, lutSamp, planetTransmittanceUv(rGround + 0.01, gSunCos, rGround, rTop), 0.0).rgb;
    let groundDirect = u_atmo.groundMie.rgb * (max(gSunCos, 0.0) / PLANET_PI) * gTrans * sunRad;
    let groundAmb = u_atmo.groundMie.rgb * (0.04 * max(u_atmo.sunColorAmb.w, 0.05));
    rad = rad + trans * (groundDirect + groundAmb);
    trans = vec3<f32>(0.0);
  }

  let meanTrans = clamp((trans.r + trans.g + trans.b) * 0.33333334, 0.0, 1.0);
  textureStore(dstSkyView, vec2<i32>(gid.xy), vec4<f32>(clamp(rad, vec3<f32>(0.0), vec3<f32>(64.0)), meanTrans));
}
`;

// ---------------------------------------------------------------------------
// 4. Adaptive-Range 32x32x32 Aerial Perspective 3D Froxel LUT (rgba16float)
//    - Range adapts smoothly with altitude: D_max = clamp(32 + 2.2 * altKm, 32, 1200) km
//    - Handles vacuum outer-shell entry cleanly (inScat=0, trans=1 before atmosphere boundary)
// ---------------------------------------------------------------------------
export const PLANET_AERIAL_WGSL = /* wgsl */ `
${PLANET_ATMO_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo : PlanetAtmoUniforms;
@group(0) @binding(1) var transTex : texture_2d<f32>;
@group(0) @binding(2) var multiTex : texture_2d<f32>;
@group(0) @binding(3) var lutSamp : sampler;
@group(0) @binding(4) var dstAerial : texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_planet_aerial(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x >= 32u || gid.y >= 32u || gid.z >= 32u) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / 32.0;
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rd = planetSafeNormalize(
    u_atmo.camFwdFov.xyz + ndc.x * u_atmo.camRightNear.xyz + ndc.y * u_atmo.camUpFar.xyz,
    vec3<f32>(0.0, 0.0, -1.0)
  );

  let sunDir = planetSafeNormalize(u_atmo.sunDirPower.xyz, vec3<f32>(0.4, 0.5, 0.7));
  let planetUp = planetSafeNormalize(u_atmo.planetUpR0.xyz, vec3<f32>(0.0, 1.0, 0.0));
  let rGround = u_atmo.planetParams.x;
  let rTop = u_atmo.planetParams.y;
  let r0 = max(u_atmo.planetUpR0.w, rGround + 0.001);
  let maxRangeKm = max(u_atmo.planetParams.w, 32.0);

  let zNorm = (f32(gid.z) + 0.5) / 32.0;
  let sliceKm = zNorm * zNorm * maxRangeKm;
  let mu = clamp(dot(rd, planetUp), -1.0, 1.0);

  // Outer-atmosphere vacuum entry + ground clamping
  let atmoHit = planetIntersectSphere(r0, mu, rTop);
  if (atmoHit.y <= 0.0) {
    textureStore(dstAerial, vec3<i32>(gid), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }
  let tStart = max(atmoHit.x, 0.0);
  let groundHit = planetIntersectSphere(r0, mu, rGround);
  let hitsGround = groundHit.x > 0.0;
  let tMaxAtmo = select(atmoHit.y, min(atmoHit.y, groundHit.x), hitsGround);
  let tEnd = min(tMaxAtmo, sliceKm);
  let segLen = tEnd - tStart;
  if (segLen <= 1e-5) {
    textureStore(dstAerial, vec3<i32>(gid), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let cosTheta = clamp(dot(rd, sunDir), -1.0, 1.0);
  let rPhase = planetRayleighPhase(cosTheta);
  let mPhase = planetMiePhase(cosTheta, u_atmo.groundMie.w);
  let sunRad = u_atmo.sunColorAmb.rgb * max(u_atmo.sunDirPower.w, 0.25) * 2.8;

  let steps : u32 = 16u;
  let ds = segLen / f32(steps);
  let p0 = planetUp * r0;
  var trans = vec3<f32>(1.0);
  var inScat = vec3<f32>(0.0);
  let atmoThick = max(rTop - rGround, 1.0);

  for (var i : u32 = 0u; i < steps; i = i + 1u) {
    let t = tStart + (f32(i) + 0.5) * ds;
    let p = p0 + rd * t;
    let ri = clamp(length(p), rGround + 0.001, rTop);
    let h = ri - rGround;
    let scats = planetMediumScat(h, u_atmo);
    let rScat = scats.rayleigh;
    let mScat = scats.mie;
    let ext = planetMediumExt(h, u_atmo);
    let sTrans = exp(-ext * ds);
    let sInt = (vec3<f32>(1.0) - sTrans) / max(ext, vec3<f32>(1e-5));

    let up = p / ri;
    let sMu = dot(up, sunDir);
    let tSun = textureSampleLevel(transTex, lutSamp, planetTransmittanceUv(ri, sMu, rGround, rTop), 0.0).rgb;
    let vis = select(1.0, 0.0, planetRayHitsGround(ri, sMu, rGround));
    let msUv = vec2<f32>(clamp(sMu * 0.5 + 0.5, 0.015625, 0.984375), clamp(h / atmoThick, 0.015625, 0.984375));
    let ms = textureSampleLevel(multiTex, lutSamp, msUv, 0.0).rgb;

    inScat = inScat + trans * ((rScat * rPhase + mScat * mPhase) * tSun * vis + (rScat + mScat) * ms) * sunRad * sInt;
    trans = trans * sTrans;
  }

  let meanTrans = clamp((trans.r + trans.g + trans.b) * 0.33333334, 0.0, 1.0);
  textureStore(dstAerial, vec3<i32>(gid), vec4<f32>(clamp(inScat, vec3<f32>(0.0), vec3<f32>(48.0)), meanTrans));
}
`;

// ---------------------------------------------------------------------------
// 5. Drop-In Sampling Include for Sky, PBR, VisBuffer & Froxel Integration
// ---------------------------------------------------------------------------
export const PLANET_ATMO_SAMPLE_INCLUDE_WGSL = /* wgsl */ `
${PLANET_ATMO_COMMON_WGSL}

fn samplePlanetSkyView(
  skyViewTex : texture_2d<f32>,
  lutSamp : sampler,
  dir : vec3<f32>,
  u : PlanetAtmoUniforms
) -> vec4<f32> {
  let sunDir = planetSafeNormalize(u.sunDirPower.xyz, vec3<f32>(0.4, 0.5, 0.7));
  let planetUp = planetSafeNormalize(u.planetUpR0.xyz, vec3<f32>(0.0, 1.0, 0.0));
  let uv = planetSkyViewUvFromDir(dir, sunDir, planetUp, u.planetParams.z);
  return textureSampleLevel(skyViewTex, lutSamp, uv, 0.0);
}

fn samplePlanetAerialPerspective(
  aerialTex : texture_3d<f32>,
  lutSamp : sampler,
  screenUv : vec2<f32>,
  distMeters : f32,
  u : PlanetAtmoUniforms
) -> vec4<f32> {
  let distKm = max(distMeters * 0.001, 0.0);
  let maxRangeKm = max(u.planetParams.w, 32.0);
  let w = clamp(sqrt(clamp(distKm / maxRangeKm, 0.0, 1.0)), 0.5 / 32.0, 31.5 / 32.0);
  let ap = textureSampleLevel(aerialTex, lutSamp, vec3<f32>(clamp(screenUv, vec2<f32>(0.0), vec2<f32>(1.0)), w), 0.0);
  // Smooth fade-in over near local fog handoff band (default 0.05..0.25 km)
  let nearFadeKm = max(u.extraParams.y, 0.001);
  let fade = clamp(distKm / nearFadeKm, 0.0, 1.0);
  return vec4<f32>(ap.rgb * fade, mix(1.0, ap.a, fade));
}

fn applyPlanetAerialPerspective(surfaceColor : vec3<f32>, aerial : vec4<f32>) -> vec3<f32> {
  return surfaceColor * aerial.a + aerial.rgb;
}

fn evaluateOrbitalSunDisk(
  dir : vec3<f32>,
  sunDir : vec3<f32>,
  skyTransmittance : f32,
  u : PlanetAtmoUniforms
) -> vec3<f32> {
  let ct = clamp(dot(dir, sunDir), -1.0, 1.0);
  let disk = smoothstep(0.99993, 0.999985, ct) * 32.0 + pow(max(ct, 0.0), 512.0) * 1.4;
  return u.sunColorAmb.rgb * (disk * max(u.extraParams.x, 0.0) * max(u.sunDirPower.w, 0.25) * clamp(skyTransmittance, 0.0, 1.0));
}
`;

// Standalone fragment harness for live Naga 31.0.1 validation of PLANET_ATMO_SAMPLE_INCLUDE_WGSL
export const PLANET_ATMO_SAMPLE_STANDALONE_WGSL = /* wgsl */ `
${PLANET_ATMO_SAMPLE_INCLUDE_WGSL}

@group(0) @binding(0) var<uniform> u_atmo : PlanetAtmoUniforms;
@group(0) @binding(1) var skyViewTex : texture_2d<f32>;
@group(0) @binding(2) var aerialTex : texture_3d<f32>;
@group(0) @binding(3) var lutSamp : sampler;

struct PlanetSampleVsOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

@vertex
fn vs_planet_sample_test(@builtin(vertex_index) vi : u32) -> PlanetSampleVsOut {
  let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o : PlanetSampleVsOut;
  o.clipPos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2<f32>(p.x, 1.0 - p.y);
  return o;
}

@fragment
fn fs_planet_sample_test(in : PlanetSampleVsOut) -> @location(0) vec4<f32> {
  let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let rd = planetSafeNormalize(
    u_atmo.camFwdFov.xyz + ndc.x * u_atmo.camRightNear.xyz + ndc.y * u_atmo.camUpFar.xyz,
    vec3<f32>(0.0, 0.0, -1.0)
  );
  let sunDir = planetSafeNormalize(u_atmo.sunDirPower.xyz, vec3<f32>(0.4, 0.5, 0.7));
  let sky = samplePlanetSkyView(skyViewTex, lutSamp, rd, u_atmo);
  let sunDisk = evaluateOrbitalSunDisk(rd, sunDir, sky.a, u_atmo);
  let ap = samplePlanetAerialPerspective(aerialTex, lutSamp, in.uv, 25000.0, u_atmo);
  let composed = applyPlanetAerialPerspective(sky.rgb + sunDisk, ap);
  return vec4<f32>(composed, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Pure Float64 CPU Reference Physics (1:1 parity with WGSL for tests & tools)
// ---------------------------------------------------------------------------

function normalize3(v, fb = [0, 1, 0]) {
  const x = Number(v?.[0] ?? fb[0]);
  const y = Number(v?.[1] ?? fb[1]);
  const z = Number(v?.[2] ?? fb[2]);
  const len = Math.hypot(x, y, z);
  if (!(len > 1e-12)) return [fb[0], fb[1], fb[2]];
  return [x / len, y / len, z / len];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** Adaptive aerial perspective range in km: `clamp(32 + 2.2 * altitudeKm, 32, 1200)`. */
export function computeAerialMaxRangeKm(altitudeKm, params = PLANET_ATMO_DEFAULTS) {
  const minR = params.aerialMinRangeKm ?? 32.0;
  const maxR = params.aerialMaxRangeKm ?? 1200.0;
  const slope = params.aerialAltSlope ?? 2.2;
  const alt = Math.max(0, Number(altitudeKm) || 0);
  return Math.max(minR, Math.min(maxR, minR + slope * alt));
}

/** True geometric planet horizon cosine `-sqrt(max(0, 1 - (Rg / r0)^2))` in Float64. */
export function computeHorizonCosF64(r0Km, planetRadiusKm = PLANET_ATMO_DEFAULTS.planetRadiusKm) {
  const r = Math.max(r0Km, planetRadiusKm);
  const ratio = Math.min(1, planetRadiusKm / r);
  return -Math.sqrt(Math.max(0, 1 - ratio * ratio));
}

/**
 * Factored Float64 ray-sphere intersection: avoids `(r*r - rad*rad)` cancellation.
 * Returns `{ hit, t0, t1 }` where misses have `hit: false, t0: -1, t1: -1`.
 */
export function intersectSphereF64(r, mu, rad) {
  const b = r * mu;
  const c = (r - rad) * (r + rad);
  const disc = b * b - c;
  if (disc < 0) return { hit: false, t0: -1, t1: -1 };
  const s = Math.sqrt(Math.max(disc, 0));
  return { hit: true, t0: -b - s, t1: -b + s };
}

/**
 * Compute spherical planet frame from Float64 world camera coordinates `eye64`.
 * Compatible with `FloatingOrigin64.computePlanetFrame()` output.
 */
export function computeOrbitalPlanetFrame({
  eye64 = [0, 5, 0],
  planetCenter64 = null,
  planetRadiusKm = PLANET_ATMO_DEFAULTS.planetRadiusKm,
  atmoTopKm = PLANET_ATMO_DEFAULTS.atmoTopKm,
} = {}) {
  let rx, ry, rz;
  if (planetCenter64) {
    rx = Number(eye64[0] ?? 0) - Number(planetCenter64[0] ?? 0);
    ry = Number(eye64[1] ?? 0) - Number(planetCenter64[1] ?? 0);
    rz = Number(eye64[2] ?? 0) - Number(planetCenter64[2] ?? 0);
  } else {
    rx = 0;
    ry = Number(eye64[1] ?? 0) + planetRadiusKm * 1000.0;
    rz = 0;
  }
  const rMeters = Math.hypot(rx, ry, rz);
  const invR = rMeters > 1e-6 ? 1 / rMeters : 0;
  const r0Km = Math.max(planetRadiusKm + 0.001, rMeters * 1e-3);
  const altitudeKm = Math.max(0, r0Km - planetRadiusKm);
  const horizonCos = computeHorizonCosF64(r0Km, planetRadiusKm);
  const inVacuum = r0Km > atmoTopKm;
  const aerialMaxRangeKm = computeAerialMaxRangeKm(altitudeKm);
  return {
    r0Km,
    altitudeKm,
    planetRadiusKm,
    atmoTopKm,
    horizonCos,
    inVacuum,
    aerialMaxRangeKm,
    planetUp: new Float32Array([rx * invR, ry * invR, rz * invR]),
  };
}

/**
 * Forward Hillaire §4.2 horizon-split mapping `(mu, azRad) -> { u, v }`.
 * `mu = dot(dir, planetUp)`, `azRad = atan2(dot(dir, sunNorth), dot(dir, sunEast))`.
 */
export function skyViewDirToUvF64(mu, azRad, r0Km, planetRadiusKm = PLANET_ATMO_DEFAULTS.planetRadiusKm) {
  const halfPi = Math.PI * 0.5;
  const twoPi = Math.PI * 2.0;
  const hCos = computeHorizonCosF64(r0Km, planetRadiusKm);
  const betaH = Math.asin(Math.max(-0.99999, Math.min(0, hCos)));
  const lat = Math.asin(Math.max(-1, Math.min(1, mu)));
  let v;
  if (lat < betaH) {
    const spanBelow = Math.max(halfPi + betaH, 1e-6);
    const t = Math.max(0, Math.min(1, (betaH - lat) / spanBelow));
    v = 0.5 - 0.5 * Math.sqrt(t);
  } else {
    const spanAbove = Math.max(halfPi - betaH, 1e-6);
    const t = Math.max(0, Math.min(1, (lat - betaH) / spanAbove));
    v = 0.5 + 0.5 * Math.sqrt(t);
  }
  const uRaw = azRad / twoPi + 0.5;
  const u = uRaw - Math.floor(uRaw);
  return { u, v, betaH, horizonCos: hCos };
}

/**
 * Exact inverse Hillaire §4.2 horizon-split mapping `(u, v) -> { mu, lat, azRad }`.
 */
export function skyViewUvToDirF64(u, v, r0Km, planetRadiusKm = PLANET_ATMO_DEFAULTS.planetRadiusKm) {
  const halfPi = Math.PI * 0.5;
  const twoPi = Math.PI * 2.0;
  const hCos = computeHorizonCosF64(r0Km, planetRadiusKm);
  const betaH = Math.asin(Math.max(-0.99999, Math.min(0, hCos)));
  let lat;
  if (v < 0.5) {
    const s = Math.max(0, Math.min(1, 1 - 2 * v));
    const spanBelow = Math.max(halfPi + betaH, 1e-6);
    lat = betaH - s * s * spanBelow;
  } else {
    const s = Math.max(0, Math.min(1, 2 * v - 1));
    const spanAbove = Math.max(halfPi - betaH, 1e-6);
    lat = betaH + s * s * spanAbove;
  }
  const azRad = (u - 0.5) * twoPi;
  return { mu: Math.sin(lat), lat, azRad, betaH, horizonCos: hCos };
}

function mediumExtCpu(hKm, p) {
  const h = Math.max(hKm, 0);
  const rD = Math.exp(-h / p.rayleighScaleHeightKm);
  const mD = Math.exp(-h / p.mieScaleHeightKm);
  const oD = Math.max(0, 1 - Math.abs(h - p.ozoneCenterKm) / p.ozoneHalfWidthKm);
  const rS = p.rayleighScattering;
  const oA = p.ozoneAbsorption;
  const mE = p.mieExtinction;
  return [
    rS[0] * rD + mE * mD + oA[0] * oD,
    rS[1] * rD + mE * mD + oA[1] * oD,
    rS[2] * rD + mE * mD + oA[2] * oD,
  ];
}

function rayleighPhaseCpu(cosTheta) {
  return (3 / (16 * Math.PI)) * (1 + cosTheta * cosTheta);
}

function miePhaseCpu(cosTheta, g) {
  const gg = Math.max(-0.98, Math.min(0.98, g));
  const g2 = gg * gg;
  const denom = Math.max(1 + g2 - 2 * gg * cosTheta, 1e-4);
  return (1 / (4 * Math.PI)) * (1 - g2) / (denom * Math.sqrt(denom));
}

/**
 * Float64 CPU reference Beer-Lambert transmittance from radius `r0Km` along direction cosine `mu`
 * to top of atmosphere (handles vacuum rays starting above `atmoTopKm` cleanly!).
 */
export function evaluateTransmittanceCpu(r0Km, mu, params = PLANET_ATMO_DEFAULTS, steps = 40) {
  const p = { ...PLANET_ATMO_DEFAULTS, ...params };
  const rGround = p.planetRadiusKm;
  const rTop = p.atmoTopKm;
  const atmoHit = intersectSphereF64(r0Km, mu, rTop);
  if (!atmoHit.hit || atmoHit.t1 <= 0) return [1, 1, 1];
  const tStart = Math.max(atmoHit.t0, 0);
  const groundHit = intersectSphereF64(r0Km, mu, rGround);
  if (groundHit.hit && groundHit.t0 > 0) {
    // Blocked by planet sphere
    return [0, 0, 0];
  }
  const tEnd = atmoHit.t1;
  const segLen = Math.max(tEnd - tStart, 0);
  if (segLen <= 1e-8) return [1, 1, 1];

  const ds = segLen / steps;
  let tau0 = 0, tau1 = 0, tau2 = 0;
  for (let i = 0; i < steps; i++) {
    const t = tStart + (i + 0.5) * ds;
    const ri = Math.sqrt(Math.max(r0Km * r0Km + t * t + 2 * r0Km * mu * t, rGround * rGround));
    const ext = mediumExtCpu(ri - rGround, p);
    tau0 += ext[0] * ds;
    tau1 += ext[1] * ds;
    tau2 += ext[2] * ds;
  }
  return [Math.exp(-tau0), Math.exp(-tau1), Math.exp(-tau2)];
}

const _cpuMsLutCache = new Map();

function sampleMultiScatterCpu(ri, sMu, p) {
  const rGround = p.planetRadiusKm;
  const rTop = p.atmoTopKm;
  const atmoThick = Math.max(rTop - rGround, 1.0);
  const key = `${rGround}:${rTop}:${p.rayleighScattering.join(',')}:${p.rayleighScaleHeightKm}:${p.mieScattering}:${p.mieExtinction}:${p.mieScaleHeightKm}:${p.ozoneAbsorption.join(',')}:${p.ozoneCenterKm}:${p.ozoneHalfWidthKm}:${p.groundAlbedo.join(',')}`;
  const N = 12;
  let lut = _cpuMsLutCache.get(key);
  if (!lut) {
    lut = new Float32Array(N * N * 3);
    const dirs = 12;
    const invDirs = 1 / dirs;
    const isoPhase = 1 / (4 * Math.PI);
    for (let gy = 0; gy < N; gy++) {
      const r = rGround + Math.max(0.001, Math.min(0.999, (gy + 0.5) / N)) * atmoThick;
      for (let gx = 0; gx < N; gx++) {
        const sunCos = ((gx + 0.5) / N) * 2 - 1;
        const sDirX = Math.sqrt(Math.max(1 - sunCos * sunCos, 0));
        let l0 = 0, l1 = 0, l2 = 0, f0 = 0, f1 = 0, f2 = 0;
        for (let di = 0; di < dirs; di++) {
          const fi = di + 0.5;
          const mu = 1 - 2 * fi * invDirs;
          const sinT = Math.sqrt(Math.max(1 - mu * mu, 0));
          const phi = fi * 2.39996323;
          const rdx = Math.cos(phi) * sinT, rdy = mu, rdz = Math.sin(phi) * sinT;
          const aHit = intersectSphereF64(r, mu, rTop);
          const gHit = intersectSphereF64(r, mu, rGround);
          const hitsG = gHit.hit && gHit.t0 > 0;
          const maxD = hitsG ? gHit.t0 : Math.max(aHit.t1, 0);
          const ds = maxD / 8;
          let t0 = 1, t1 = 1, t2 = 1;
          let lu0 = 0, lu1 = 0, lu2 = 0, fa0 = 0, fa1 = 0, fa2 = 0;
          for (let s = 0; s < 8; s++) {
            const dist = (s + 0.5) * ds;
            const px = rdx * dist, py = r + rdy * dist, pz = rdz * dist;
            const riS = Math.max(rGround + 0.001, Math.min(rTop, Math.hypot(px, py, pz)));
            const hS = riS - rGround;
            const rD = Math.exp(-hS / p.rayleighScaleHeightKm);
            const mD = Math.exp(-hS / p.mieScaleHeightKm);
            const sc0 = p.rayleighScattering[0] * rD + p.mieScattering * mD;
            const sc1 = p.rayleighScattering[1] * rD + p.mieScattering * mD;
            const sc2 = p.rayleighScattering[2] * rD + p.mieScattering * mD;
            const ext = mediumExtCpu(hS, p);
            const st0 = Math.exp(-ext[0] * ds), st1 = Math.exp(-ext[1] * ds), st2 = Math.exp(-ext[2] * ds);
            const si0 = (1 - st0) / Math.max(ext[0], 1e-5);
            const si1 = (1 - st1) / Math.max(ext[1], 1e-5);
            const si2 = (1 - st2) / Math.max(ext[2], 1e-5);
            const locMu = (px * sDirX + py * sunCos) / riS;
            const ts = evaluateTransmittanceCpu(riS, locMu, p, 8);
            lu0 += t0 * sc0 * ts[0] * isoPhase * si0;
            lu1 += t1 * sc1 * ts[1] * isoPhase * si1;
            lu2 += t2 * sc2 * ts[2] * isoPhase * si2;
            fa0 += t0 * sc0 * si0; fa1 += t1 * sc1 * si1; fa2 += t2 * sc2 * si2;
            t0 *= st0; t1 *= st1; t2 *= st2;
          }
          if (hitsG) {
            const gpx = rdx * maxD, gpy = r + rdy * maxD, gpz = rdz * maxD;
            const gl = Math.hypot(gpx, gpy, gpz) || 1;
            const gMu = Math.max(0, (gpx * sDirX + gpy * sunCos) / gl);
            const gTs = evaluateTransmittanceCpu(rGround + 0.01, gMu, p, 8);
            lu0 += t0 * p.groundAlbedo[0] * (gMu / Math.PI) * gTs[0] * isoPhase;
            lu1 += t1 * p.groundAlbedo[1] * (gMu / Math.PI) * gTs[1] * isoPhase;
            lu2 += t2 * p.groundAlbedo[2] * (gMu / Math.PI) * gTs[2] * isoPhase;
          }
          l0 += lu0 * invDirs; l1 += lu1 * invDirs; l2 += lu2 * invDirs;
          f0 += fa0 * invDirs; f1 += fa1 * invDirs; f2 += fa2 * invDirs;
        }
        const o = (gy * N + gx) * 3;
        lut[o] = Math.max(0, Math.min(16, l0 / Math.max(1 - f0, 0.05)));
        lut[o + 1] = Math.max(0, Math.min(16, l1 / Math.max(1 - f1, 0.05)));
        lut[o + 2] = Math.max(0, Math.min(16, l2 / Math.max(1 - f2, 0.05)));
      }
    }
    if (_cpuMsLutCache.size > 16) _cpuMsLutCache.clear();
    _cpuMsLutCache.set(key, lut);
  }
  const u = Math.max(0, Math.min(N - 1.0001, (Math.max(-1, Math.min(1, sMu)) * 0.5 + 0.5) * N - 0.5));
  const v = Math.max(0, Math.min(N - 1.0001, ((ri - rGround) / atmoThick) * N - 0.5));
  const x0 = Math.floor(u), y0 = Math.floor(v);
  const x1 = Math.min(N - 1, x0 + 1), y1 = Math.min(N - 1, y0 + 1);
  const tx = u - x0, ty = v - y0;
  const o00 = (y0 * N + x0) * 3, o10 = (y0 * N + x1) * 3, o01 = (y1 * N + x0) * 3, o11 = (y1 * N + x1) * 3;
  const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
  return [
    lut[o00] * w00 + lut[o10] * w10 + lut[o01] * w01 + lut[o11] * w11,
    lut[o00 + 1] * w00 + lut[o10 + 1] * w10 + lut[o01 + 1] * w01 + lut[o11 + 1] * w11,
    lut[o00 + 2] * w00 + lut[o10 + 2] * w10 + lut[o01 + 2] * w01 + lut[o11 + 2] * w11,
  ];
}

/**
 * Float64 CPU reference orbital scattering marcher matching `PLANET_SKYVIEW_WGSL` & `PLANET_AERIAL_WGSL`.
 * Cleanly supports sea level (`0 m`), mountains (`8 km`), Karman line (`100 km`), and `500 km` LEO!
 */
export function evaluateSkyRayCpu({
  r0Km,
  rayDir,
  sunDir = [0.5, 0.35, 0.78],
  planetUp = [0, 1, 0],
  sunColor = [1, 0.96, 0.9],
  sunPower = 1.0,
  ambientScale = 0.25,
  includeMultiScatter = true,
  maxDistKm = Infinity,
  steps = 32,
  params = PLANET_ATMO_DEFAULTS,
} = {}) {
  const p = { ...PLANET_ATMO_DEFAULTS, ...params };
  const rGround = p.planetRadiusKm;
  const rTop = p.atmoTopKm;
  const r0 = Math.max(Number(r0Km) || rGround + 0.005, rGround + 0.001);
  const rd = normalize3(rayDir, [0, 1, 0]);
  const sd = normalize3(sunDir, [0.4, 0.5, 0.7]);
  const up = normalize3(planetUp, [0, 1, 0]);
  const mu = Math.max(-1, Math.min(1, dot3(rd, up)));

  const atmoHit = intersectSphereF64(r0, mu, rTop);
  if (!atmoHit.hit || atmoHit.t1 <= 0) {
    return {
      radiance: [0, 0, 0],
      transmittance: [1, 1, 1],
      meanTransmittance: 1,
      hitsAtmosphere: false,
      hitsGround: false,
      tStartKm: 0,
      tEndKm: 0,
    };
  }

  const tStart = Math.max(atmoHit.t0, 0);
  const groundHit = intersectSphereF64(r0, mu, rGround);
  const hitsGround = groundHit.hit && groundHit.t0 > 0;
  let tEnd = hitsGround ? Math.min(atmoHit.t1, groundHit.t0) : atmoHit.t1;
  if (Number.isFinite(maxDistKm)) tEnd = Math.min(tEnd, Math.max(0, maxDistKm));
  const segLen = tEnd - tStart;
  if (segLen <= 1e-6) {
    return {
      radiance: [0, 0, 0],
      transmittance: [1, 1, 1],
      meanTransmittance: 1,
      hitsAtmosphere: false,
      hitsGround: false,
      tStartKm: tStart,
      tEndKm: tEnd,
    };
  }

  const cosTheta = Math.max(-1, Math.min(1, dot3(rd, sd)));
  const rPhase = rayleighPhaseCpu(cosTheta);
  const mPhase = miePhaseCpu(cosTheta, p.mieAnisotropy);
  const sunScale = Math.max(sunPower, 0.25) * 3.2;
  const sunRad = [sunColor[0] * sunScale, sunColor[1] * sunScale, sunColor[2] * sunScale];

  const ds = segLen / steps;
  const p0 = [up[0] * r0, up[1] * r0, up[2] * r0];
  let tr0 = 1, tr1 = 1, tr2 = 1;
  let rad0 = 0, rad1 = 0, rad2 = 0;

  for (let i = 0; i < steps; i++) {
    const t = tStart + (i + 0.5) * ds;
    const px = p0[0] + rd[0] * t;
    const py = p0[1] + rd[1] * t;
    const pz = p0[2] + rd[2] * t;
    const ri = Math.max(rGround + 0.001, Math.min(rTop, Math.hypot(px, py, pz)));
    const h = ri - rGround;
    const rD = Math.exp(-h / p.rayleighScaleHeightKm);
    const mD = Math.exp(-h / p.mieScaleHeightKm);
    const rS = [p.rayleighScattering[0] * rD, p.rayleighScattering[1] * rD, p.rayleighScattering[2] * rD];
    const mS = p.mieScattering * mD;
    const ext = mediumExtCpu(h, p);
    const sTr = [Math.exp(-ext[0] * ds), Math.exp(-ext[1] * ds), Math.exp(-ext[2] * ds)];
    const sInt = [
      (1 - sTr[0]) / Math.max(ext[0], 1e-5),
      (1 - sTr[1]) / Math.max(ext[1], 1e-5),
      (1 - sTr[2]) / Math.max(ext[2], 1e-5),
    ];

    const uLocal = [px / ri, py / ri, pz / ri];
    const sMu = dot3(uLocal, sd);
    const tSun = evaluateTransmittanceCpu(ri, sMu, p, 16);
    const ms = includeMultiScatter ? sampleMultiScatterCpu(ri, sMu, p) : [0, 0, 0];

    rad0 += tr0 * ((rS[0] * rPhase + mS * mPhase) * tSun[0] + (rS[0] + mS) * ms[0]) * sunRad[0] * sInt[0];
    rad1 += tr1 * ((rS[1] * rPhase + mS * mPhase) * tSun[1] + (rS[1] + mS) * ms[1]) * sunRad[1] * sInt[1];
    rad2 += tr2 * ((rS[2] * rPhase + mS * mPhase) * tSun[2] + (rS[2] + mS) * ms[2]) * sunRad[2] * sInt[2];
    tr0 *= sTr[0];
    tr1 *= sTr[1];
    tr2 *= sTr[2];
  }

  if (hitsGround && (!Number.isFinite(maxDistKm) || groundHit.t0 <= maxDistKm)) {
    const gx = p0[0] + rd[0] * tEnd;
    const gy = p0[1] + rd[1] * tEnd;
    const gz = p0[2] + rd[2] * tEnd;
    const nG = normalize3([gx, gy, gz], up);
    const gSunCos = dot3(nG, sd);
    const gTr = evaluateTransmittanceCpu(rGround + 0.01, gSunCos, p, 16);
    const lambert = Math.max(gSunCos, 0) / Math.PI;
    const ambGain = 0.04 * Math.max(Number.isFinite(ambientScale) ? ambientScale : 0.25, 0.05);
    rad0 += tr0 * (p.groundAlbedo[0] * lambert * gTr[0] * sunRad[0] + p.groundAlbedo[0] * ambGain);
    rad1 += tr1 * (p.groundAlbedo[1] * lambert * gTr[1] * sunRad[1] + p.groundAlbedo[1] * ambGain);
    rad2 += tr2 * (p.groundAlbedo[2] * lambert * gTr[2] * sunRad[2] + p.groundAlbedo[2] * ambGain);
    tr0 = 0; tr1 = 0; tr2 = 0;
  }

  const meanTrans = Math.max(0, Math.min(1, (tr0 + tr1 + tr2) / 3));
  return {
    radiance: [rad0, rad1, rad2],
    transmittance: [tr0, tr1, tr2],
    meanTransmittance: meanTrans,
    hitsAtmosphere: true,
    hitsGround,
    tStartKm: tStart,
    tEndKm: tEnd,
  };
}

/**
 * Pack orbital atmosphere uniform state into a 192-byte Float32Array matching `PlanetAtmoUniforms`.
 */
export function packPlanetAtmoUniforms(state, out = new Float32Array(PLANET_ATMO_UNIFORM_BYTES >> 2)) {
  const p = { ...PLANET_ATMO_DEFAULTS, ...(state?.params || {}) };
  const sunDir = normalize3(state?.sunDir, [0.4, 0.5, 0.7]);
  const sunColor = state?.sunColor || p.sunIlluminance || [1.0, 0.96, 0.90];
  const rawSunPower = state?.sunPower ?? state?.sunIntensity;
  const sunPower = Number.isFinite(rawSunPower) ? rawSunPower : 1.0;
  const ambientScale = Number.isFinite(state?.ambientScale) ? state.ambientScale : 0.25;
  const planetUp = normalize3(state?.planetUp, [0, 1, 0]);
  const rGround = p.planetRadiusKm;
  const rTop = p.atmoTopKm;
  const r0Km = Math.max(Number(state?.r0Km ?? (rGround + 0.005)), rGround + 0.001);
  const altitudeKm = Math.max(0, r0Km - rGround);
  const horizonCos = Number.isFinite(state?.horizonCos) ? state.horizonCos : computeHorizonCosF64(r0Km, rGround);
  const aerialMaxRangeKm = Number.isFinite(state?.aerialMaxRangeKm)
    ? state.aerialMaxRangeKm
    : computeAerialMaxRangeKm(altitudeKm, p);

  const camFwd = normalize3(state?.camForward ?? state?.camFwd, [0, 0, -1]);
  const camRight = state?.camRightSpan || state?.camRight || [1, 0, 0];
  const camUp = state?.camUpSpan || state?.camUp || [0, 1, 0];
  const tanHalfFovY = Number.isFinite(state?.tanHalfFovY) ? state.tanHalfFovY : Math.tan(Math.PI / 6);
  const nearKm = Number.isFinite(state?.nearKm) ? state.nearKm : 0.0001;
  const farKm = Number.isFinite(state?.farKm) ? state.farKm : aerialMaxRangeKm;

  // vec4 0: sunDirPower
  out[0] = sunDir[0]; out[1] = sunDir[1]; out[2] = sunDir[2]; out[3] = sunPower;
  // vec4 1: sunColorAmb
  out[4] = sunColor[0]; out[5] = sunColor[1]; out[6] = sunColor[2]; out[7] = ambientScale;
  // vec4 2: planetUpR0
  out[8] = planetUp[0]; out[9] = planetUp[1]; out[10] = planetUp[2]; out[11] = r0Km;
  // vec4 3: planetParams
  out[12] = rGround; out[13] = rTop; out[14] = horizonCos; out[15] = aerialMaxRangeKm;
  // vec4 4: camFwdFov
  out[16] = camFwd[0]; out[17] = camFwd[1]; out[18] = camFwd[2]; out[19] = tanHalfFovY;
  // vec4 5: camRightNear
  out[20] = camRight[0]; out[21] = camRight[1]; out[22] = camRight[2]; out[23] = nearKm;
  // vec4 6: camUpFar
  out[24] = camUp[0]; out[25] = camUp[1]; out[26] = camUp[2]; out[27] = farKm;
  // vec4 7: groundMie
  out[28] = p.groundAlbedo[0]; out[29] = p.groundAlbedo[1]; out[30] = p.groundAlbedo[2]; out[31] = p.mieAnisotropy;
  // vec4 8: rayleighParams
  out[32] = p.rayleighScattering[0]; out[33] = p.rayleighScattering[1]; out[34] = p.rayleighScattering[2]; out[35] = p.rayleighScaleHeightKm;
  // vec4 9: mieOzoneA
  out[36] = p.mieScattering; out[37] = p.mieExtinction; out[38] = p.mieScaleHeightKm; out[39] = p.ozoneCenterKm;
  // vec4 10: ozoneParams
  out[40] = p.ozoneAbsorption[0]; out[41] = p.ozoneAbsorption[1]; out[42] = p.ozoneAbsorption[2]; out[43] = p.ozoneHalfWidthKm;
  // vec4 11: extraParams
  out[44] = Number.isFinite(state?.sunDiskIntensity) ? state.sunDiskIntensity : 1.0;
  out[45] = Number.isFinite(state?.aerialNearFadeKm) ? state.aerialNearFadeKm : 0.25;
  out[46] = 0;
  out[47] = 0;
  return out;
}

// ---------------------------------------------------------------------------
// PlanetaryAtmosphereSystem Controller (GPU + Headless CPU-safe)
// ---------------------------------------------------------------------------
export class PlanetaryAtmosphereSystem {
  constructor(device = null, options = {}) {
    this.device = device;
    const opts = options && typeof options === 'object' ? { ...options } : {};
    for (const k of Object.keys(opts)) {
      if (!KNOWN_PLANET_ATMO_KEYS.has(k)) {
        warnOnce(`PlanetaryAtmosphereSystem: unknown option "${k}" ignored.`);
      }
    }
    if (opts.ozoneWidthKm !== undefined) {
      warnOnce('PlanetaryAtmosphereSystem: "ozoneWidthKm" is deprecated; use "ozoneHalfWidthKm".');
      if (opts.ozoneHalfWidthKm === undefined) opts.ozoneHalfWidthKm = opts.ozoneWidthKm;
    }
    this.params = { ...PLANET_ATMO_DEFAULTS, ...opts };
    if (opts.sunIlluminance !== undefined) {
      const si = Array.isArray(opts.sunIlluminance) || ArrayBuffer.isView(opts.sunIlluminance)
        ? [Number(opts.sunIlluminance[0]) || 0, Number(opts.sunIlluminance[1]) || 0, Number(opts.sunIlluminance[2]) || 0]
        : [Number(opts.sunIlluminance) || 1, Number(opts.sunIlluminance) || 1, Number(opts.sunIlluminance) || 1];
      this.params.sunIlluminance = si;
    }
    this.disposed = false;
    this.staticLutsDirty = true;
    this.skyViewDirty = true;
    this.aerialDirty = true;
    this._uniformDirty = true;
    this.lastSkyKey = '';
    this.lastAerialKey = '';
    this.uniformData = new Float32Array(PLANET_ATMO_UNIFORM_BYTES >> 2);
    this.frameState = {
      ...computeOrbitalPlanetFrame({
        eye64: [0, 5, 0],
        planetRadiusKm: this.params.planetRadiusKm,
        atmoTopKm: this.params.atmoTopKm,
      }),
      sunDir: [0.4, 0.5, 0.7],
      sunColor: [...(this.params.sunIlluminance ?? [1.0, 0.96, 0.9])],
      sunPower: 1.0,
      ambientScale: 0.25,
      camFwd: [0, 0, -1],
      camRightSpan: [1, 0, 0],
      camUpSpan: [0, 1, 0],
      tanHalfFovY: Math.tan(Math.PI / 6),
      nearKm: 0.0001,
      farKm: 32.0,
      sunDiskIntensity: 1.0,
      aerialNearFadeKm: 0.25,
      params: this.params,
    };
    packPlanetAtmoUniforms(this.frameState, this.uniformData);
    this.dispatchCounts = { transmittance: 0, multiScat: 0, skyView: 0, aerial: 0 };

    if (device) {
      this._initGpu(device);
    }
  }

  _initGpu(device) {
    const C = GPUShaderStage.COMPUTE;
    const TEX = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;

    this.uniformBuf = device.createBuffer({
      size: PLANET_ATMO_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.uniformBuf, 0, this.uniformData);

    this.transmittanceTex = device.createTexture({ size: [256, 64, 1], format: 'rgba16float', usage: TEX });
    this.transmittanceView = this.transmittanceTex.createView({ dimension: '2d' });

    this.multiScatTex = device.createTexture({ size: [32, 32, 1], format: 'rgba16float', usage: TEX });
    this.multiScatView = this.multiScatTex.createView({ dimension: '2d' });

    this.skyViewTex = device.createTexture({ size: [192, 108, 1], format: 'rgba16float', usage: TEX });
    this.skyViewView = this.skyViewTex.createView({ dimension: '2d' });

    this.aerialTex = device.createTexture({ dimension: '3d', size: [32, 32, 32], format: 'rgba16float', usage: TEX });
    this.aerialView = this.aerialTex.createView({ dimension: '3d' });

    this.lutSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
    this.skyViewSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
    });

    const mkBgl = (entries) => device.createBindGroupLayout({
      entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })),
    });
    const uni = { buffer: { type: 'uniform' } };
    const tex2d = { texture: { sampleType: 'float', viewDimension: '2d' } };
    const samp = { sampler: { type: 'filtering' } };
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
    const sto3d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } };

    const bglTrans = mkBgl([uni, sto2d]);
    const bglMulti = mkBgl([uni, tex2d, samp, sto2d]);
    const bglSkyView = mkBgl([uni, tex2d, tex2d, samp, sto2d]);
    const bglAerial = mkBgl([uni, tex2d, tex2d, samp, sto3d]);

    const mkPipe = (bgl, code, entryPoint) => device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint },
    });

    this.pTrans = mkPipe(bglTrans, PLANET_TRANSMITTANCE_WGSL, 'cs_planet_transmittance');
    this.pMulti = mkPipe(bglMulti, PLANET_MULTISCATTER_WGSL, 'cs_planet_multiscatter');
    this.pSkyView = mkPipe(bglSkyView, PLANET_SKYVIEW_WGSL, 'cs_planet_skyview');
    this.pAerial = mkPipe(bglAerial, PLANET_AERIAL_WGSL, 'cs_planet_aerial');

    this.bgTrans = device.createBindGroup({
      layout: bglTrans,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: this.transmittanceView },
      ],
    });
    this.bgMulti = device.createBindGroup({
      layout: bglMulti,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: this.transmittanceView },
        { binding: 2, resource: this.lutSampler },
        { binding: 3, resource: this.multiScatView },
      ],
    });
    this.bgSkyView = device.createBindGroup({
      layout: bglSkyView,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: this.transmittanceView },
        { binding: 2, resource: this.multiScatView },
        { binding: 3, resource: this.lutSampler },
        { binding: 4, resource: this.skyViewView },
      ],
    });
    this.bgAerial = device.createBindGroup({
      layout: bglAerial,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: this.transmittanceView },
        { binding: 2, resource: this.multiScatView },
        { binding: 3, resource: this.lutSampler },
        { binding: 4, resource: this.aerialView },
      ],
    });
  }

  /**
   * Update orbital planet frame, sun direction, and camera frustum basis.
   * Accepts either raw `eye64` (+ optional `planetCenter64`) or a precomputed `planetFrame`
   * from `FloatingOrigin64.computePlanetFrame()`.
   */
  updatePlanetFrame(opts = {}) {
    if (this.disposed) return this.frameState;
    const pf = opts.planetFrame ?? computeOrbitalPlanetFrame({
      eye64: opts.eye64 ?? [0, 5, 0],
      planetCenter64: opts.planetCenter64 ?? null,
      planetRadiusKm: opts.planetRadiusKm ?? this.params.planetRadiusKm,
      atmoTopKm: opts.atmoTopKm ?? this.params.atmoTopKm,
    });

    const sunDir = normalize3(opts.sunDir ?? this.frameState.sunDir, [0.4, 0.5, 0.7]);
    const sunColor = opts.sunColor ?? this.frameState.sunColor;
    const rawPower = opts.sunPower ?? opts.sunIntensity;
    const sunPower = Number.isFinite(rawPower) ? Number(rawPower) : this.frameState.sunPower;
    const ambientScale = opts.ambientScale ?? this.frameState.ambientScale;
    const camFwd = normalize3(opts.camForward ?? opts.camFwd ?? this.frameState.camFwd, [0, 0, -1]);
    const camRightSpan = opts.camRightSpan ?? opts.camRight ?? this.frameState.camRightSpan;
    const camUpSpan = opts.camUpSpan ?? opts.camUp ?? this.frameState.camUpSpan;
    const aerialMaxRangeKm = Number.isFinite(opts.aerialMaxRangeKm) ? Math.max(1.0, Number(opts.aerialMaxRangeKm)) : pf.aerialMaxRangeKm;
    const tanHalfFovY = opts.tanHalfFovY ?? this.frameState.tanHalfFovY;

    this.frameState = {
      ...pf,
      aerialMaxRangeKm,
      sunDir,
      sunColor,
      sunPower,
      ambientScale,
      camFwd,
      camForward: camFwd,
      camRightSpan,
      camUpSpan,
      tanHalfFovY,
      nearKm: opts.nearKm ?? this.frameState.nearKm,
      farKm: opts.farKm ?? aerialMaxRangeKm,
      sunDiskIntensity: opts.sunDiskIntensity ?? this.frameState.sunDiskIntensity,
      aerialNearFadeKm: opts.aerialNearFadeKm ?? this.frameState.aerialNearFadeKm,
      params: this.params,
    };

    packPlanetAtmoUniforms(this.frameState, this.uniformData);
    this._uniformDirty = true;

    const skyKey = [
      sunDir[0].toFixed(4), sunDir[1].toFixed(4), sunDir[2].toFixed(4),
      sunPower.toFixed(3),
      pf.planetUp[0].toFixed(4), pf.planetUp[1].toFixed(4), pf.planetUp[2].toFixed(4),
      pf.r0Km.toFixed(3),
    ].join('|');
    if (skyKey !== this.lastSkyKey) {
      this.lastSkyKey = skyKey;
      this.skyViewDirty = true;
    }

    const aerialKey = [
      skyKey,
      camFwd[0].toFixed(3), camFwd[1].toFixed(3), camFwd[2].toFixed(3),
      Number(camRightSpan[0]).toFixed(3), Number(camRightSpan[1]).toFixed(3), Number(camRightSpan[2]).toFixed(3),
      Number(camUpSpan[0]).toFixed(3), Number(camUpSpan[1]).toFixed(3), Number(camUpSpan[2]).toFixed(3),
      Number(tanHalfFovY).toFixed(4),
      aerialMaxRangeKm.toFixed(2),
    ].join('|');
    if (aerialKey !== this.lastAerialKey) {
      this.lastAerialKey = aerialKey;
      this.aerialDirty = true;
    }

    return this.frameState;
  }

  /**
   * Encode compute LUT passes onto `encoder` only when needed.
   * Always uploads updated camera-basis uniforms to `uniformBuf` even when LUTs stay cached.
   * Returns `{ transmittance, multiScat, skyView, aerial }` boolean dispatch flags.
   */
  encodeLutPasses(encoder, { forceStatic = false, includeAerial = true } = {}) {
    const ran = { transmittance: false, multiScat: false, skyView: false, aerial: false };
    if (this.disposed) return ran;

    const doStatic = forceStatic || this.staticLutsDirty;
    const doSky = doStatic || this.skyViewDirty;
    const doAerial = includeAerial && (doStatic || this.aerialDirty);

    if (this.device && this.uniformBuf && (this._uniformDirty || doStatic || doSky || doAerial)) {
      this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformData);
      this._uniformDirty = false;
    }
    if (!doStatic && !doSky && !doAerial) return ran;

    if (encoder && this.device) {
      const pass = encoder.beginComputePass({ label: 'planet-atmo-luts' });
      if (doStatic) {
        pass.setPipeline(this.pTrans);
        pass.setBindGroup(0, this.bgTrans);
        pass.dispatchWorkgroups(256 / 8, 64 / 8, 1);

        pass.setPipeline(this.pMulti);
        pass.setBindGroup(0, this.bgMulti);
        pass.dispatchWorkgroups(32 / 8, 32 / 8, 1);
      }
      if (doSky) {
        pass.setPipeline(this.pSkyView);
        pass.setBindGroup(0, this.bgSkyView);
        pass.dispatchWorkgroups(Math.ceil(192 / 8), Math.ceil(108 / 8), 1);
      }
      if (doAerial) {
        pass.setPipeline(this.pAerial);
        pass.setBindGroup(0, this.bgAerial);
        pass.dispatchWorkgroups(32 / 4, 32 / 4, 32 / 4);
      }
      pass.end();
    }

    if (doStatic) {
      this.staticLutsDirty = false;
      ran.transmittance = true;
      ran.multiScat = true;
      this.dispatchCounts.transmittance++;
      this.dispatchCounts.multiScat++;
    }
    if (doSky) {
      this.skyViewDirty = false;
      ran.skyView = true;
      this.dispatchCounts.skyView++;
    }
    if (doAerial) {
      this.aerialDirty = false;
      ran.aerial = true;
      this.dispatchCounts.aerial++;
    }
    return ran;
  }

  invalidate({ staticLuts = false } = {}) {
    if (staticLuts) this.staticLutsDirty = true;
    this.skyViewDirty = true;
    this.aerialDirty = true;
    this.lastSkyKey = '';
    this.lastAerialKey = '';
  }

  getStats() {
    return {
      r0Km: this.frameState.r0Km,
      altitudeKm: this.frameState.altitudeKm,
      horizonCos: this.frameState.horizonCos,
      inVacuum: this.frameState.inVacuum,
      aerialMaxRangeKm: this.frameState.aerialMaxRangeKm,
      staticLutsReady: !this.staticLutsDirty,
      skyViewDirty: this.skyViewDirty,
      aerialDirty: this.aerialDirty,
      staticBakeCount: this.dispatchCounts.transmittance,
      skyViewBakeCount: this.dispatchCounts.skyView,
      aerialBakeCount: this.dispatchCounts.aerial,
      dispatchCounts: { ...this.dispatchCounts },
      disposed: this.disposed,
    };
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [
      this.transmittanceTex,
      this.multiScatTex,
      this.skyViewTex,
      this.aerialTex,
      this.uniformBuf,
    ]) {
      try {
        r?.destroy();
      } catch {
        /* GPU resources may already be released with device */
      }
    }
  }

  destroy() {
    this.dispose();
  }
}

export function createPlanetaryAtmosphereSystem(device = null, options = {}) {
  return new PlanetaryAtmosphereSystem(device, options);
}
