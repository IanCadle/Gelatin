// @gelatin/engine/gpu/sky-baker — Hillaire (2020) Physical Atmosphere LUTs + 128^2 x 6 Dynamic Sky Cubemap + L2 SH Baker
// Strictly WebGPU 1.0 legal: rgba16float LUTs (transmittance 256x64, multi-scattering 32x32, sky-view 192x108, aerial perspective 32x32x32),
// feeding the 128^2x6 cubemap + 9-coeff L2 SH irradiance + 6-mip GGX prefiltered env map.
import { COMMON_WGSL, G0_F } from './pbr-include.mjs';

const CUBE_SIZE = 128;
const ENV_W = 256, ENV_H = 128, ENV_MIPS = 6;
const IRR_W = 64, IRR_H = 32;

export const ATMO_CONSTANTS = /* @__PURE__ */ Object.freeze({
  transmittanceSize: [256, 64],
  multiScatSize: [32, 32],
  skyViewSize: [192, 108],
  aerialPerspSize: [32, 32, 32],
  planetRadiusKm: 6360.0,
  atmosphereRadiusKm: 6460.0,
  rayleighScattering: [5.802e-3, 13.558e-3, 33.1e-3],
  rayleighScaleHeightKm: 8.0,
  mieScattering: 3.996e-3,
  mieAbsorption: 4.4e-3,
  mieScaleHeightKm: 1.2,
  mieAnisotropy: 0.8,
  ozoneAbsorption: [0.65e-3, 1.881e-3, 0.085e-3],
  ozoneCenterKm: 25.0,
  ozoneHalfWidthKm: 15.0,
});

const ATMO_COMMON_WGSL = `
const ATMO_PI: f32 = 3.14159265;
const ATMO_TWO_PI: f32 = 6.28318531;
const R_GROUND: f32 = 6360.0;
const R_TOP: f32 = 6460.0;
const RAYLEIGH_SCAT = vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const MIE_SCAT = vec3f(3.996e-3);
const MIE_EXT = vec3f(8.396e-3);
const OZONE_ABS = vec3f(0.65e-3, 1.881e-3, 0.085e-3);

fn raySphereExit(r: f32, mu: f32, rad: f32) -> f32 {
  let disc = max(r * r * (mu * mu - 1.0) + rad * rad, 0.0);
  return max(-r * mu + sqrt(disc), 0.0);
}

fn rayIntersectsGround(r: f32, mu: f32) -> bool {
  return mu < 0.0 && (r * r * (mu * mu - 1.0) + R_GROUND * R_GROUND) >= 0.0;
}

fn atmoMediumExt(hKm: f32) -> vec3f {
  let h = max(hKm, 0.0);
  let rDens = exp(-h / 8.0);
  let mDens = exp(-h / 1.2);
  let oDens = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  return RAYLEIGH_SCAT * rDens + MIE_EXT * mDens + OZONE_ABS * oDens;
}

fn atmoRayleighPhase(cosTheta: f32) -> f32 {
  return (3.0 / (16.0 * ATMO_PI)) * (1.0 + cosTheta * cosTheta);
}

fn atmoMiePhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
  return (1.0 / (4.0 * ATMO_PI)) * (1.0 - g2) / (denom * sqrt(denom));
}

fn transmittanceUv(r: f32, mu: f32) -> vec2f {
  let H = sqrt(max(R_TOP * R_TOP - R_GROUND * R_GROUND, 1.0));
  let rho = sqrt(max(r * r - R_GROUND * R_GROUND, 0.0));
  let dMin = R_TOP - r;
  let dMax = rho + H;
  let d = raySphereExit(r, mu, R_TOP);
  let u = clamp((d - dMin) / max(dMax - dMin, 1e-4), 0.0, 1.0);
  let v = clamp(rho / H, 0.0, 1.0);
  return vec2f(u, v);
}

fn skyViewUvFromDir(dir: vec3f, sunDir: vec3f) -> vec2f {
  let lat = asin(clamp(dir.y, -1.0, 1.0));
  let sgn = select(-1.0, 1.0, lat >= 0.0);
  let v = clamp(0.5 + 0.5 * sgn * sqrt(abs(lat) / (0.5 * ATMO_PI)), 0.002, 0.998);
  let sunHoriz = normalize(vec2f(sunDir.x, sunDir.z) + vec2f(1e-5, 0.0));
  let dirHoriz = normalize(vec2f(dir.x, dir.z) + vec2f(1e-5, 0.0));
  let cosAz = clamp(dot(dirHoriz, sunHoriz), -1.0, 1.0);
  let sinAz = dirHoriz.x * sunHoriz.y - dirHoriz.y * sunHoriz.x;
  let az = atan2(sinAz, cosAz);
  let u = fract(az / ATMO_TWO_PI + 0.5);
  return vec2f(u, v);
}
`;

// 1. Transmittance LUT (256x64 rgba16float): Beer-Lambert optical depth to top of atmosphere.
export const SKY_TRANSMITTANCE_WGSL = `
${ATMO_COMMON_WGSL}
@group(0) @binding(0) var dstTrans: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_atmo_transmittance(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 256u || gid.y >= 64u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(256.0, 64.0);
  let H = sqrt(R_TOP * R_TOP - R_GROUND * R_GROUND);
  let rho = H * uv.y;
  let r = sqrt(rho * rho + R_GROUND * R_GROUND);
  let dMin = R_TOP - r;
  let dMax = rho + H;
  let d = dMin + uv.x * (dMax - dMin);
  let mu = select(1.0, clamp((H * H - rho * rho - d * d) / max(2.0 * r * d, 1e-4), -1.0, 1.0), d > 1e-4);

  var tau = vec3f(0.0);
  let steps: u32 = 32u;
  let ds = d / f32(steps);
  for (var i: u32 = 0u; i < steps; i++) {
    let t = (f32(i) + 0.5) * ds;
    let ri = sqrt(max(r * r + t * t + 2.0 * r * mu * t, R_GROUND * R_GROUND));
    tau += atmoMediumExt(ri - R_GROUND) * ds;
  }
  textureStore(dstTrans, vec2i(gid.xy), vec4f(exp(-tau), 1.0));
}
`;

// 2. Multi-Scattering LUT (32x32 rgba16float): Hillaire (2020) Eq. (5)-(10) infinite-order scattering transfer.
export const SKY_MULTISCAT_WGSL = `
${ATMO_COMMON_WGSL}
@group(0) @binding(0) var transTex: texture_2d<f32>;
@group(0) @binding(1) var lutSamp: sampler;
@group(0) @binding(2) var dstMulti: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_atmo_multiscat(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 32u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / 32.0;
  let sunCos = uv.x * 2.0 - 1.0;
  let r = R_GROUND + clamp(uv.y, 0.001, 0.999) * (R_TOP - R_GROUND);
  let sunDir = vec3f(sqrt(max(1.0 - sunCos * sunCos, 0.0)), sunCos, 0.0);

  var l2nd = vec3f(0.0);
  var fMs = vec3f(0.0);
  let dirs: u32 = 32u;
  let invDirs = 1.0 / f32(dirs);
  let isoPhase = 1.0 / (4.0 * ATMO_PI);

  for (var di: u32 = 0u; di < dirs; di++) {
    let fi = f32(di) + 0.5;
    let mu = 1.0 - 2.0 * fi * invDirs;
    let sinT = sqrt(max(1.0 - mu * mu, 0.0));
    let phi = fi * 2.39996323;
    let rd = vec3f(cos(phi) * sinT, mu, sin(phi) * sinT);

    let maxD = select(raySphereExit(r, mu, R_TOP), min(raySphereExit(r, mu, R_TOP), 40.0), rayIntersectsGround(r, mu));
    let steps: u32 = 12u;
    let ds = maxD / f32(steps);
    var trans = vec3f(1.0);
    var lum = vec3f(0.0);
    var fAcc = vec3f(0.0);

    for (var s: u32 = 0u; s < steps; s++) {
      let t = (f32(s) + 0.5) * ds;
      let p = vec3f(0.0, r, 0.0) + rd * t;
      let ri = max(length(p), R_GROUND + 0.001);
      let h = ri - R_GROUND;
      let rScat = RAYLEIGH_SCAT * exp(-h / 8.0);
      let mScat = MIE_SCAT * exp(-h / 1.2);
      let scat = rScat + mScat;
      let ext = atmoMediumExt(h);
      let sTrans = exp(-ext * ds);
      let sInt = (vec3f(1.0) - sTrans) / max(ext, vec3f(1e-5));

      let up = p / ri;
      let sMu = dot(up, sunDir);
      let tSun = textureSampleLevel(transTex, lutSamp, transmittanceUv(ri, sMu), 0.0).rgb;
      let vis = select(1.0, 0.0, rayIntersectsGround(ri, sMu));

      lum += trans * scat * tSun * vis * isoPhase * sInt;
      fAcc += trans * scat * sInt;
      trans *= sTrans;
    }

    if (rayIntersectsGround(r, mu)) {
      let gTrans = textureSampleLevel(transTex, lutSamp, transmittanceUv(R_GROUND + 0.01, sunCos), 0.0).rgb;
      lum += trans * vec3f(0.18) * (max(sunCos, 0.0) / ATMO_PI) * gTrans;
    }
    l2nd += lum * invDirs;
    fMs += fAcc * invDirs;
  }

  let psiMs = l2nd / max(vec3f(1.0) - clamp(fMs, vec3f(0.0), vec3f(0.95)), vec3f(0.05));
  textureStore(dstMulti, vec2i(gid.xy), vec4f(min(max(psiMs, vec3f(0.0)), vec3f(32.0)), 1.0));
}
`;

// 3. Sky-View LUT (192x108 rgba16float): Non-linear horizon-dense view-angle sky radiance.
export const SKY_VIEW_LUT_WGSL = `
${COMMON_WGSL}${G0_F}${ATMO_COMMON_WGSL}
@group(0) @binding(1) var transTex: texture_2d<f32>;
@group(0) @binding(2) var multiTex: texture_2d<f32>;
@group(0) @binding(3) var lutSamp: sampler;
@group(0) @binding(4) var dstSkyView: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_atmo_sky_view(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 192u || gid.y >= 108u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(192.0, 108.0);
  let vSigned = uv.y * 2.0 - 1.0;
  let lat = sign(vSigned) * vSigned * vSigned * (0.5 * ATMO_PI);
  let az = (uv.x - 0.5) * ATMO_TWO_PI;

  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let sunH = normalize(vec2f(sunDir.x, sunDir.z) + vec2f(1e-5, 0.0));
  let cosL = cos(lat);
  let localH = vec2f(cos(az), sin(az));
  let worldH = vec2f(localH.x * sunH.x - localH.y * sunH.y, localH.x * sunH.y + localH.y * sunH.x);
  let rd = normalize(vec3f(worldH.x * cosL, sin(lat), worldH.y * cosL));

  let camAltKm = clamp(max(u_frame.camPosTime.y, 0.0) * 0.001, 0.005, 40.0);
  let r0 = R_GROUND + camAltKm;
  let mu = rd.y;
  let hitsGround = rayIntersectsGround(r0, mu);
  let maxD = select(raySphereExit(r0, mu, R_TOP), min(raySphereExit(r0, mu, R_TOP), 35.0), hitsGround);
  let cosTheta = clamp(dot(rd, sunDir), -1.0, 1.0);
  let rPhase = atmoRayleighPhase(cosTheta);
  let mPhase = atmoMiePhase(cosTheta, 0.8);

  let steps: u32 = 20u;
  let ds = maxD / f32(steps);
  var trans = vec3f(1.0);
  var rad = vec3f(0.0);
  let sunRad = u_frame.sunColorAmb.rgb * max(u_frame.sunDirPower.w, 0.4) * 3.2;

  for (var i: u32 = 0u; i < steps; i++) {
    let t = (f32(i) + 0.5) * ds;
    let p = vec3f(0.0, r0, 0.0) + rd * t;
    let ri = max(length(p), R_GROUND + 0.001);
    let h = ri - R_GROUND;
    let rScat = RAYLEIGH_SCAT * exp(-h / 8.0);
    let mScat = MIE_SCAT * exp(-h / 1.2);
    let ext = atmoMediumExt(h);
    let sTrans = exp(-ext * ds);
    let sInt = (vec3f(1.0) - sTrans) / max(ext, vec3f(1e-5));

    let up = p / ri;
    let sMu = dot(up, sunDir);
    let tSun = textureSampleLevel(transTex, lutSamp, transmittanceUv(ri, sMu), 0.0).rgb;
    let vis = select(1.0, 0.0, rayIntersectsGround(ri, sMu));
    let msUv = vec2f(clamp(sMu * 0.5 + 0.5, 0.01, 0.99), clamp(h / (R_TOP - R_GROUND), 0.01, 0.99));
    let ms = textureSampleLevel(multiTex, lutSamp, msUv, 0.0).rgb;

    let phaseScat = (rScat * rPhase + mScat * mPhase) * tSun * vis + (rScat + mScat) * ms;
    rad += trans * phaseScat * sunRad * sInt;
    trans *= sTrans;
  }

  if (hitsGround) {
    rad = mix(rad, u_frame.groundFog.rgb * max(u_frame.sunColorAmb.w, 0.15), smoothstep(0.0, -0.25, mu));
  }
  textureStore(dstSkyView, vec2i(gid.xy), vec4f(min(max(rad, vec3f(0.0)), vec3f(48.0)), 1.0));
}
`;

// 4. Aerial Perspective 3D LUT (32x32x32 rgba16float): camera-frustum in-scattering RGB + transmittance A.
export const SKY_AERIAL_PERSP_WGSL = `
${COMMON_WGSL}${G0_F}${ATMO_COMMON_WGSL}
@group(0) @binding(1) var transTex: texture_2d<f32>;
@group(0) @binding(2) var multiTex: texture_2d<f32>;
@group(0) @binding(3) var lutSamp: sampler;
@group(0) @binding(4) var dstAerial: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_atmo_aerial_persp(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 32u || gid.z >= 32u) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / 32.0;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rd = safeNormalize(u_frame.camFwdFov.xyz + ndc.x * u_frame.camRightNear.xyz + ndc.y * u_frame.camUpFar.xyz, vec3f(0.0, 0.0, -1.0));
  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let cosTheta = clamp(dot(rd, sunDir), -1.0, 1.0);
  let rPhase = atmoRayleighPhase(cosTheta);
  let mPhase = atmoMiePhase(cosTheta, 0.8);

  let sliceKm = ((f32(gid.z) + 0.5) / 32.0) * ((f32(gid.z) + 0.5) / 32.0) * 32.0;
  let camAltKm = clamp(max(u_frame.camPosTime.y, 0.0) * 0.001, 0.005, 40.0);
  let r0 = R_GROUND + camAltKm;

  let steps: u32 = 8u;
  let ds = sliceKm / f32(steps);
  var trans = vec3f(1.0);
  var inScat = vec3f(0.0);
  let sunRad = u_frame.sunColorAmb.rgb * max(u_frame.sunDirPower.w, 0.4) * 2.8;

  for (var i: u32 = 0u; i < steps; i++) {
    let t = (f32(i) + 0.5) * ds;
    let p = vec3f(0.0, r0, 0.0) + rd * t;
    let ri = max(length(p), R_GROUND + 0.001);
    let h = ri - R_GROUND;
    let rScat = RAYLEIGH_SCAT * exp(-h / 8.0);
    let mScat = MIE_SCAT * exp(-h / 1.2);
    let ext = atmoMediumExt(h);
    let sTrans = exp(-ext * ds);
    let sInt = (vec3f(1.0) - sTrans) / max(ext, vec3f(1e-5));

    let up = p / ri;
    let sMu = dot(up, sunDir);
    let tSun = textureSampleLevel(transTex, lutSamp, transmittanceUv(ri, sMu), 0.0).rgb;
    let msUv = vec2f(clamp(sMu * 0.5 + 0.5, 0.01, 0.99), clamp(h / (R_TOP - R_GROUND), 0.01, 0.99));
    let ms = textureSampleLevel(multiTex, lutSamp, msUv, 0.0).rgb;
    inScat += trans * ((rScat * rPhase + mScat * mPhase) * tSun + (rScat + mScat) * ms) * sunRad * sInt;
    trans *= sTrans;
  }

  let meanTrans = clamp((trans.r + trans.g + trans.b) * 0.33333334, 0.0, 1.0);
  textureStore(dstAerial, vec3i(gid), vec4f(min(max(inScat, vec3f(0.0)), vec3f(32.0)), meanTrans));
}
`;

// 5. Dynamic 128^2x6 Sky Cubemap Baker combining Hillaire Sky-View LUT with clouds/sun/studio modes.
const SKY_CUBE_WGSL = `${COMMON_WGSL}${G0_F}${ATMO_COMMON_WGSL}
@group(0)@binding(1)var skyViewLut:texture_2d<f32>;
@group(0)@binding(2)var lutSamp:sampler;
@group(0)@binding(3)var outCube:texture_storage_2d_array<rgba16float,write>;
fn faceDir(face:u32,u:f32,v:f32)->vec3f{
  if(face==0u){return normalize(vec3f(1.0,-v,-u));}
  if(face==1u){return normalize(vec3f(-1.0,-v,u));}
  if(face==2u){return normalize(vec3f(u,1.0,v));}
  if(face==3u){return normalize(vec3f(u,-1.0,-v));}
  if(face==4u){return normalize(vec3f(u,-v,1.0));}
  return normalize(vec3f(-u,-v,-1.0));
}
@compute @workgroup_size(8,8,1)fn cs_bake_sky_cube(@builtin(global_invocation_id)g:vec3u){
  if(g.x>=${CUBE_SIZE}u||g.y>=${CUBE_SIZE}u||g.z>=6u){return;}
  let uv=((vec2f(g.xy)+0.5)/${CUBE_SIZE}.0)*2.0-1.0;
  let d=faceDir(g.z,uv.x,uv.y);
  let analytic=evalSkyRadiance(d,u_frame,true);
  var col=analytic;
  if(u_frame.modeParams.x!=5u&&u_frame.modeParams.x!=3u){
    let sunDir=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
    let phys=textureSampleLevel(skyViewLut,lutSamp,skyViewUvFromDir(d,sunDir),0.0).rgb;
    col=mix(analytic,phys,0.65);
  }
  textureStore(outCube,vec2i(g.xy),i32(g.z),vec4f(min(max(col,vec3f(0.0)),vec3f(32.0)),1.0));
}`;

// 6. Projects the 128^2 x 6 sky cubemap onto 9 L2 Spherical Harmonics coefficients (1 KB workgroup shared memory).
const SKY_SH_WGSL = `@group(0)@binding(0)var skyCube:texture_cube<f32>;
@group(0)@binding(1)var skySamp:sampler;
@group(0)@binding(2)var<storage,read_write>shOut:array<vec4f,9>;
var<workgroup>wgAcc:array<vec4f,64>;
const PI:f32=3.14159265;
fn shBasis(d:vec3f,k:u32)->f32{
  if(k==0u){return 0.282095;}
  if(k==1u){return 0.488603*d.y;}
  if(k==2u){return 0.488603*d.z;}
  if(k==3u){return 0.488603*d.x;}
  if(k==4u){return 1.092548*d.x*d.y;}
  if(k==5u){return 1.092548*d.y*d.z;}
  if(k==6u){return 0.315392*(3.0*d.z*d.z-1.0);}
  if(k==7u){return 1.092548*d.x*d.z;}
  return 0.546274*(d.x*d.x-d.y*d.y);
}
fn cubeDir(face:u32,u:f32,v:f32)->vec3f{
  if(face==0u){return normalize(vec3f(1.0,-v,-u));}
  if(face==1u){return normalize(vec3f(-1.0,-v,u));}
  if(face==2u){return normalize(vec3f(u,1.0,v));}
  if(face==3u){return normalize(vec3f(u,-1.0,-v));}
  if(face==4u){return normalize(vec3f(u,-v,1.0));}
  return normalize(vec3f(-u,-v,-1.0));
}
@compute @workgroup_size(64,1,1)fn cs_sky_sh(@builtin(local_invocation_index)lid:u32,@builtin(workgroup_id)wid:vec3u){
  let k=wid.x;if(k>=9u){return;}
  let grid=16u;let invG=1.0/f32(grid);
  var sum=vec3f(0.0);var wSum=0.0;
  for(var idx=lid;idx<6u*grid*grid;idx+=64u){
    let face=idx/(grid*grid);let rem=idx%(grid*grid);let iy=rem/grid;let ix=rem%grid;
    let u=(f32(ix)+0.5)*invG*2.0-1.0;let v=(f32(iy)+0.5)*invG*2.0-1.0;
    let d=cubeDir(face,u,v);
    let tmp=1.0+u*u+v*v;let dw=4.0/(sqrt(tmp)*tmp);
    let rad=min(textureSampleLevel(skyCube,skySamp,d,2.0).rgb,vec3f(24.0));
    sum+=rad*(shBasis(d,k)*dw);wSum+=dw;
  }
  wgAcc[lid]=vec4f(sum,wSum);
  workgroupBarrier();
  for(var s=32u;s>0u;s>>=1u){if(lid<s){wgAcc[lid]+=wgAcc[lid+s];}workgroupBarrier();}
  if(lid==0u){let norm=4.0*PI/max(wgAcc[0].w,1e-4);shOut[k]=vec4f(wgAcc[0].xyz*norm,0.0);}
}`;

// 7. Evaluates cosine-convolved L2 SH diffuse irradiance into a 64x32 equirectangular texture matching hdriIrrTex layout.
const SKY_IRR_WGSL = `@group(0)@binding(0)var<storage,read>shIn:array<vec4f,9>;
@group(0)@binding(1)var outIrr:texture_storage_2d<rgba16float,write>;
const PI:f32=3.14159265;const TWO_PI:f32=6.28318531;
@compute @workgroup_size(8,8,1)fn cs_sky_irr(@builtin(global_invocation_id)g:vec3u){
  if(g.x>=${IRR_W}u||g.y>=${IRR_H}u){return;}
  let uv=(vec2f(g.xy)+0.5)/vec2f(${IRR_W}.0,${IRR_H}.0);
  let phi=(uv.x-0.5)*TWO_PI;let th=uv.y*PI;let st=sin(th);
  let n=vec3f(cos(phi)*st,cos(th),sin(phi)*st);
  var c=shIn[0].rgb*0.282095;
  c+=(shIn[1].rgb*n.y+shIn[2].rgb*n.z+shIn[3].rgb*n.x)*(0.488603*0.666667);
  c+=(shIn[4].rgb*(1.092548*n.x*n.y)+shIn[5].rgb*(1.092548*n.y*n.z)+shIn[6].rgb*(0.315392*(3.0*n.z*n.z-1.0))+shIn[7].rgb*(1.092548*n.x*n.z)+shIn[8].rgb*(0.546274*(n.x*n.x-n.y*n.y)))*0.25;
  textureStore(outIrr,vec2i(g.xy),vec4f(max(c,vec3f(0.0)),1.0));
}`;

// 8. Prefilters the 128^2 x 6 sky cubemap into a 6-mip 256x128 equirectangular specular environment map.
const SKY_PREFILTER_WGSL = `struct PF{w:u32,h:u32,rough:f32,samples:u32};
@group(0)@binding(0)var<uniform>u:PF;
@group(0)@binding(1)var skyCube:texture_cube<f32>;
@group(0)@binding(2)var skySamp:sampler;
@group(0)@binding(3)var outEnv:texture_storage_2d<rgba16float,write>;
const PI:f32=3.14159265;const TWO_PI:f32=6.28318531;
fn radicalInv(bitsIn:u32)->f32{var b=(bitsIn<<16u)|(bitsIn>>16u);b=((b&0x55555555u)<<1u)|((b&0xAAAAAAAAu)>>1u);b=((b&0x33333333u)<<2u)|((b&0xCCCCCCCCu)>>2u);b=((b&0x0F0F0F0Fu)<<4u)|((b&0xF0F0F0F0u)>>4u);b=((b&0x00FF00FFu)<<8u)|((b&0xFF00FF00u)>>8u);return f32(b)*2.3283064365386963e-10;}
fn ggxSample(xi:vec2f,N:vec3f,rough:f32)->vec3f{
  let a=max(rough*rough,0.002);let phi=TWO_PI*xi.x;
  let cosT=sqrt((1.0-xi.y)/(1.0+(a*a-1.0)*xi.y));let sinT=sqrt(max(1.0-cosT*cosT,0.0));
  let H=vec3f(cos(phi)*sinT,sin(phi)*sinT,cosT);
  let up=select(vec3f(1.0,0.0,0.0),vec3f(0.0,0.0,1.0),abs(N.z)<0.999);
  let T=normalize(cross(up,N));let B=cross(N,T);
  return normalize(T*H.x+B*H.y+N*H.z);
}
@compute @workgroup_size(8,8,1)fn cs_sky_prefilter(@builtin(global_invocation_id)g:vec3u){
  if(g.x>=u.w||g.y>=u.h){return;}
  let uv=(vec2f(g.xy)+0.5)/vec2f(f32(u.w),f32(u.h));
  let phi=(uv.x-0.5)*TWO_PI;let th=uv.y*PI;let st=sin(th);
  let N=vec3f(cos(phi)*st,cos(th),sin(phi)*st);
  if(u.rough<=0.01){textureStore(outEnv,vec2i(g.xy),vec4f(max(textureSampleLevel(skyCube,skySamp,N,0.0).rgb,vec3f(0.0)),1.0));return;}
  var acc=vec3f(0.0);var tw=0.0;let cnt=max(u.samples,1u);
  for(var i=0u;i<cnt;i++){
    let xi=vec2f(f32(i)/f32(cnt),radicalInv(i));
    let H=ggxSample(xi,N,u.rough);let L=normalize(2.0*dot(N,H)*H-N);let nl=max(dot(N,L),0.0);
    if(nl>0.0){acc+=textureSampleLevel(skyCube,skySamp,L,0.0).rgb*nl;tw+=nl;}
  }
  textureStore(outEnv,vec2i(g.xy),vec4f(max(acc/max(tw,1e-4),vec3f(0.0)),1.0));
}`;

export class DynamicSkyBaker {
  constructor(device, frameBuffer) {
    this.device = device;
    this.frameBuffer = frameBuffer;
    this.disposed = false;
    this.lastKey = '';
    this.staticLutsBaked = false;
    this.mipCount = ENV_MIPS;
    const C = GPUShaderStage.COMPUTE;
    const TEX = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;

    // Hillaire (2020) Physical Atmosphere LUTs.
    this.transmittanceTex = device.createTexture({ size: [256, 64, 1], format: 'rgba16float', usage: TEX });
    this.transmittanceView = this.transmittanceTex.createView({ dimension: '2d' });
    this.multiScatTex = device.createTexture({ size: [32, 32, 1], format: 'rgba16float', usage: TEX });
    this.multiScatView = this.multiScatTex.createView({ dimension: '2d' });
    this.skyViewTex = device.createTexture({ size: [192, 108, 1], format: 'rgba16float', usage: TEX });
    this.skyViewLutView = this.skyViewTex.createView({ dimension: '2d' });
    this.aerialPerspTex = device.createTexture({ dimension: '3d', size: [32, 32, 32], format: 'rgba16float', usage: TEX });
    this.aerialPerspView = this.aerialPerspTex.createView({ dimension: '3d' });

    // Existing 128^2x6 Cubemap + 6-mip Equirect Specular + 64x32 Irradiance + 9-coeff L2 SH.
    this.cubeTex = device.createTexture({ size: [CUBE_SIZE, CUBE_SIZE, 6], format: 'rgba16float', usage: TEX });
    this.cubeArrayView = this.cubeTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 6 });
    this.cubeView = this.cubeTex.createView({ dimension: 'cube' });

    this.envTex = device.createTexture({ size: [ENV_W, ENV_H, 1], mipLevelCount: ENV_MIPS, format: 'rgba16float', usage: TEX });
    this.envView = this.envTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: ENV_MIPS });
    this.envMipViews = Array.from({ length: ENV_MIPS }, (_, m) => this.envTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));

    this.irrTex = device.createTexture({ size: [IRR_W, IRR_H, 1], format: 'rgba16float', usage: TEX });
    this.irrView = this.irrTex.createView({ dimension: '2d' });

    this.shBuf = device.createBuffer({ size: 9 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const pfData = new ArrayBuffer(ENV_MIPS * 256);
    for (let m = 0; m < ENV_MIPS; m++) {
      const u32 = new Uint32Array(pfData, m * 256, 4), f32 = new Float32Array(pfData, m * 256, 4);
      u32[0] = Math.max(1, ENV_W >> m); u32[1] = Math.max(1, ENV_H >> m);
      f32[2] = m / Math.max(1, ENV_MIPS - 1);
      u32[3] = m === 0 ? 1 : 24;
    }
    this.pfUniBuf = device.createBuffer({ size: pfData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.pfUniBuf, 0, pfData);

    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' });
    this.cubeSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
    this.lutSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });

    const mkBgl = (entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })) });
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
    const stoArr = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } };
    const sto3d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } };

    const bglTrans = mkBgl([sto2d]);
    const bglMulti = mkBgl([{ texture: { sampleType: 'float', viewDimension: '2d' } }, { sampler: { type: 'filtering' } }, sto2d]);
    const bglSkyView = mkBgl([{ buffer: { type: 'uniform' } }, { texture: { sampleType: 'float', viewDimension: '2d' } }, { texture: { sampleType: 'float', viewDimension: '2d' } }, { sampler: { type: 'filtering' } }, sto2d]);
    const bglAerial = mkBgl([{ buffer: { type: 'uniform' } }, { texture: { sampleType: 'float', viewDimension: '2d' } }, { texture: { sampleType: 'float', viewDimension: '2d' } }, { sampler: { type: 'filtering' } }, sto3d]);
    const bglCube = mkBgl([{ buffer: { type: 'uniform' } }, { texture: { sampleType: 'float', viewDimension: '2d' } }, { sampler: { type: 'filtering' } }, stoArr]);
    const bglSh = mkBgl([{ texture: { sampleType: 'float', viewDimension: 'cube' } }, { sampler: { type: 'filtering' } }, { buffer: { type: 'storage' } }]);
    const bglIrr = mkBgl([{ buffer: { type: 'read-only-storage' } }, sto2d]);
    const bglPf = mkBgl([{ buffer: { type: 'uniform' } }, { texture: { sampleType: 'float', viewDimension: 'cube' } }, { sampler: { type: 'filtering' } }, sto2d]);

    const mkPipe = (bgl, code, entryPoint) => device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint },
    });
    this.pTrans = mkPipe(bglTrans, SKY_TRANSMITTANCE_WGSL, 'cs_atmo_transmittance');
    this.pMulti = mkPipe(bglMulti, SKY_MULTISCAT_WGSL, 'cs_atmo_multiscat');
    this.pSkyView = mkPipe(bglSkyView, SKY_VIEW_LUT_WGSL, 'cs_atmo_sky_view');
    this.pAerial = mkPipe(bglAerial, SKY_AERIAL_PERSP_WGSL, 'cs_atmo_aerial_persp');
    this.pCube = mkPipe(bglCube, SKY_CUBE_WGSL, 'cs_bake_sky_cube');
    this.pSh = mkPipe(bglSh, SKY_SH_WGSL, 'cs_sky_sh');
    this.pIrr = mkPipe(bglIrr, SKY_IRR_WGSL, 'cs_sky_irr');
    this.pPf = mkPipe(bglPf, SKY_PREFILTER_WGSL, 'cs_sky_prefilter');

    this.bgTrans = device.createBindGroup({ layout: bglTrans, entries: [{ binding: 0, resource: this.transmittanceView }] });
    this.bgMulti = device.createBindGroup({ layout: bglMulti, entries: [{ binding: 0, resource: this.transmittanceView }, { binding: 1, resource: this.lutSampler }, { binding: 2, resource: this.multiScatView }] });
    this.bgSkyView = device.createBindGroup({
      layout: bglSkyView,
      entries: [
        { binding: 0, resource: { buffer: frameBuffer } },
        { binding: 1, resource: this.transmittanceView },
        { binding: 2, resource: this.multiScatView },
        { binding: 3, resource: this.lutSampler },
        { binding: 4, resource: this.skyViewLutView },
      ],
    });
    this.bgAerial = device.createBindGroup({
      layout: bglAerial,
      entries: [
        { binding: 0, resource: { buffer: frameBuffer } },
        { binding: 1, resource: this.transmittanceView },
        { binding: 2, resource: this.multiScatView },
        { binding: 3, resource: this.lutSampler },
        { binding: 4, resource: this.aerialPerspView },
      ],
    });
    this.bgCube = device.createBindGroup({
      layout: bglCube,
      entries: [
        { binding: 0, resource: { buffer: frameBuffer } },
        { binding: 1, resource: this.skyViewLutView },
        { binding: 2, resource: this.lutSampler },
        { binding: 3, resource: this.cubeArrayView },
      ],
    });
    this.bgSh = device.createBindGroup({ layout: bglSh, entries: [{ binding: 0, resource: this.cubeView }, { binding: 1, resource: this.cubeSampler }, { binding: 2, resource: { buffer: this.shBuf } }] });
    this.bgIrr = device.createBindGroup({ layout: bglIrr, entries: [{ binding: 0, resource: { buffer: this.shBuf } }, { binding: 1, resource: this.irrView }] });
    this.bgPf = this.envMipViews.map((v, m) => device.createBindGroup({
      layout: bglPf,
      entries: [
        { binding: 0, resource: { buffer: this.pfUniBuf, offset: m * 256, size: 16 } },
        { binding: 1, resource: this.cubeView },
        { binding: 2, resource: this.cubeSampler },
        { binding: 3, resource: v },
      ],
    }));
  }

  /** Returns true when sky state changed and commands were recorded onto `encoder`. */
  bakeIfNeeded(encoder, env, timeSec, trueAltitudeM = null) {
    if (this.disposed) return false;
    const tBucket = (env.cloudCoverage > 0.01 && Math.abs(env.windSpeed ?? 0) > 1e-4) ? Math.floor(timeSec) : 0;
    const altBucket = Number.isFinite(trueAltitudeM) ? Math.floor(Math.max(0, trueAltitudeM) / 250) : 0;
    const key = `${env.preset}|${env.sunDir.map((x) => x.toFixed(3))}|${env.sunIntensity.toFixed(2)}|${env.cloudCoverage.toFixed(2)}|${env.skyZenith.map((x) => x.toFixed(2))}|${env.skyHorizon.map((x) => x.toFixed(2))}|${tBucket}|${altBucket}`;
    if (key === this.lastKey) return false;
    this.lastKey = key;

    const pass = encoder.beginComputePass();
    if (!this.staticLutsBaked) {
      pass.setPipeline(this.pTrans);
      pass.setBindGroup(0, this.bgTrans);
      pass.dispatchWorkgroups(256 / 8, 64 / 8, 1);

      pass.setPipeline(this.pMulti);
      pass.setBindGroup(0, this.bgMulti);
      pass.dispatchWorkgroups(32 / 8, 32 / 8, 1);
      this.staticLutsBaked = true;
    }

    pass.setPipeline(this.pSkyView);
    pass.setBindGroup(0, this.bgSkyView);
    pass.dispatchWorkgroups(Math.ceil(192 / 8), Math.ceil(108 / 8), 1);

    pass.setPipeline(this.pCube);
    pass.setBindGroup(0, this.bgCube);
    pass.dispatchWorkgroups(CUBE_SIZE / 8, CUBE_SIZE / 8, 6);

    pass.setPipeline(this.pSh);
    pass.setBindGroup(0, this.bgSh);
    pass.dispatchWorkgroups(9, 1, 1);

    pass.setPipeline(this.pIrr);
    pass.setBindGroup(0, this.bgIrr);
    pass.dispatchWorkgroups(IRR_W / 8, IRR_H / 8, 1);

    pass.setPipeline(this.pPf);
    for (let m = 0; m < ENV_MIPS; m++) {
      pass.setBindGroup(0, this.bgPf[m]);
      pass.dispatchWorkgroups(Math.ceil(Math.max(1, ENV_W >> m) / 8), Math.ceil(Math.max(1, ENV_H >> m) / 8), 1);
    }
    pass.end();
    return true;
  }

  /** Opt-in 32^3 aerial-perspective LUT dispatch (scheduled for live froxel/fog wiring in v1.2+). */
  bakeAerialPerspective(encoder) {
    if (this.disposed) return false;
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pAerial);
    pass.setBindGroup(0, this.bgAerial);
    pass.dispatchWorkgroups(32 / 4, 32 / 4, 32 / 4);
    pass.end();
    return true;
  }

  invalidate() {
    this.lastKey = '';
    this.staticLutsBaked = false;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [
      this.transmittanceTex,
      this.multiScatTex,
      this.skyViewTex,
      this.aerialPerspTex,
      this.cubeTex,
      this.envTex,
      this.irrTex,
      this.shBuf,
      this.pfUniBuf,
    ]) {
      try { r?.destroy(); } catch { /* went with the device */ }
    }
  }
}

export { SKY_CUBE_WGSL, SKY_SH_WGSL, SKY_IRR_WGSL, SKY_PREFILTER_WGSL };
