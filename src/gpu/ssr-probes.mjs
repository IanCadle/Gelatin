// @gelatin/engine/gpu/ssr-probes — Hybrid Reflections:
// Dupuy-Benyoub (2023) Spherical-Cap GGX VNDF SSR + Mip-Blurred HDR Pyramid + Box-Projected Parallax Local Reflection Probes
// Energy-conserving specular IBL replacement (zero additive/0.45 energy hacks).
import { COMMON_WGSL, G0_F, POST_VS } from './shaders-core.mjs';

/**
 * Lagarde & Zanuttini (2012) Box-Projected Cubemap Environment Mapping (BPCEM) CPU reference.
 * Returns parallax-corrected unit direction, hit distance t, and smooth OBB blend weight in [0, 1].
 */
export function parallaxCorrectRay(pos, dir, probe) {
  const px = pos[0], py = pos[1], pz = pos[2];
  const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const dx = dir[0] / dl, dy = dir[1] / dl, dz = dir[2] / dl;
  const bMin = probe.boxMin;
  const bMax = probe.boxMax;
  const c = probe.center;

  const invX = Math.abs(dx) > 1e-6 ? 1 / dx : (dx >= 0 ? 1e6 : -1e6);
  const invY = Math.abs(dy) > 1e-6 ? 1 / dy : (dy >= 0 ? 1e6 : -1e6);
  const invZ = Math.abs(dz) > 1e-6 ? 1 / dz : (dz >= 0 ? 1e6 : -1e6);

  const tx1 = (bMax[0] - px) * invX, tx2 = (bMin[0] - px) * invX;
  const ty1 = (bMax[1] - py) * invY, ty2 = (bMin[1] - py) * invY;
  const tz1 = (bMax[2] - pz) * invZ, tz2 = (bMin[2] - pz) * invZ;

  const t = Math.max(0, Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2), Math.max(tz1, tz2)));
  const hx = px + dx * t - c[0];
  const hy = py + dy * t - c[1];
  const hz = pz + dz * t - c[2];
  const hl = Math.hypot(hx, hy, hz) || 1;

  // Smooth OBB interior blend weight from probe bounding box walls.
  const blendDist = Math.max(probe.blendDistance ?? 0.5, 1e-4);
  const marginX = Math.min(px - bMin[0], bMax[0] - px);
  const marginY = Math.min(py - bMin[1], bMax[1] - py);
  const marginZ = Math.min(pz - bMin[2], bMax[2] - pz);
  const minMargin = Math.min(marginX, marginY, marginZ);
  const rawW = Math.max(0, Math.min(1, minMargin / blendDist));
  const weight = rawW * rawW * (3 - 2 * rawW);

  return {
    direction: [hx / hl, hy / hl, hz / hl],
    distance: t,
    weight,
    inside: minMargin >= 0,
  };
}

// 6-mip Karis-weighted HDR color pyramid for rough-cone SSR sampling (rgba16float storage).
export const HDR_PYRAMID_WGSL = `
struct PyrParams {
  srcSize: vec2u,
  dstSize: vec2u,
  mipIndex: u32,
  pad0: u32,
  uvScale: vec2f,
};

@group(0) @binding(0) var<uniform> u_pyr: PyrParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

fn pyrLuma(c: vec3f) -> f32 {
  return dot(max(c, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn cs_hdr_pyramid_copy(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_pyr.dstSize.x || gid.y >= u_pyr.dstSize.y) { return; }
  let uv = ((vec2f(gid.xy) + 0.5) / vec2f(u_pyr.dstSize)) * u_pyr.uvScale;
  let col = max(textureSampleLevel(srcTex, linSamp, uv, 0.0).rgb, vec3f(0.0));
  textureStore(dstTex, vec2i(gid.xy), vec4f(min(col, vec3f(64.0)), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_hdr_pyramid_down(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_pyr.dstSize.x || gid.y >= u_pyr.dstSize.y) { return; }
  let invSrc = 1.0 / max(vec2f(u_pyr.srcSize), vec2f(1.0));
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_pyr.dstSize);
  let c0 = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-invSrc.x, -invSrc.y), 0.0).rgb, vec3f(0.0));
  let c1 = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(invSrc.x, -invSrc.y), 0.0).rgb, vec3f(0.0));
  let c2 = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-invSrc.x, invSrc.y), 0.0).rgb, vec3f(0.0));
  let c3 = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(invSrc.x, invSrc.y), 0.0).rgb, vec3f(0.0));
  let c4 = max(textureSampleLevel(srcTex, linSamp, uv, 0.0).rgb, vec3f(0.0));

  let w0 = 1.0 / (1.0 + pyrLuma(c0));
  let w1 = 1.0 / (1.0 + pyrLuma(c1));
  let w2 = 1.0 / (1.0 + pyrLuma(c2));
  let w3 = 1.0 / (1.0 + pyrLuma(c3));
  let w4 = 2.0 / (1.0 + pyrLuma(c4));
  let avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-4);
  textureStore(dstTex, vec2i(gid.xy), vec4f(min(avg, vec3f(64.0)), 1.0));
}
`;

// Dupuy & Benyoub (2023) Spherical-Cap GGX VNDF importance-sampled Hi-Z SSR compute shader.
export const SSR_VNDF_WGSL = `
struct SsrUniforms {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  camPosTime: vec4f,
  traceSize: vec2f,
  invTraceSize: vec2f,
  fullSize: vec2f,
  invFullSize: vec2f,
  nearZ: f32,
  farZ: f32,
  maxRoughness: f32,
  thickness: f32,
  maxSteps: u32,
  maxMip: f32,
  frameIndex: u32,
  flags: u32,
};

@group(0) @binding(0) var<uniform> u_ssr: SsrUniforms;
@group(0) @binding(1) var hdrPyramidTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var normalRoughTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var dstSsrTex: texture_storage_2d<rgba16float, write>;

const TWO_PI_S: f32 = 6.28318531;

fn rzLinSsr(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}

fn unprojectW(uv: vec2f, dz: f32) -> vec3f {
  let h = u_ssr.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, dz, 1.0);
  return h.xyz / max(h.w, 1e-6);
}

fn projectS(wp: vec3f) -> vec3f {
  let h = u_ssr.viewProj * vec4f(wp, 1.0);
  let iw = 1.0 / max(h.w, 1e-6);
  return vec3f(h.x * iw * 0.5 + 0.5, 0.5 - h.y * iw * 0.5, h.z * iw);
}

// Dupuy & Benyoub (2023) Bounded GGX VNDF Spherical-Cap Sampling.
fn sampleGgxVndfSphericalCap(vLocal: vec3f, alpha: f32, u: vec2f) -> vec3f {
  let vStd = normalize(vec3f(vLocal.xy * alpha, max(vLocal.z, 1e-4)));
  let phi = TWO_PI_S * u.x;
  let z = (1.0 - u.y) * (1.0 + vStd.z) - vStd.z;
  let sinT = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
  let c = vec3f(sinT * cos(phi), sinT * sin(phi), z);
  let hStd = c + vStd;
  return normalize(vec3f(hStd.xy * alpha, max(hStd.z, 1e-4)));
}

fn buildOnb(n: vec3f) -> mat3x3f {
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.99);
  let t = normalize(cross(up, n));
  return mat3x3f(t, cross(n, t), n);
}

fn ignHash(p: vec2f, f: u32) -> vec2f {
  let j0 = fract(52.982919 * fract(dot(p, vec2f(0.06711056, 0.00583715))) + f32(f & 63u) * 0.61803399);
  let j1 = fract(j0 * 17.31 + f32(f & 63u) * 0.32471796);
  return vec2f(j0, j1);
}

fn octDecSsr(e: vec2f) -> vec3f {
  let f = e * 2.0 - 1.0;
  var n = vec3f(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  let d = dot(n, n);
  return select(vec3f(0.0, 1.0, 0.0), n * inverseSqrt(d), d > 1e-24);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ssr_vndf(@builtin(global_invocation_id) gid: vec3u) {
  let tw = u32(u_ssr.traceSize.x);
  let th = u32(u_ssr.traceSize.y);
  if (gid.x >= tw || gid.y >= th) { return; }

  let uv = (vec2f(gid.xy) + 0.5) * u_ssr.invTraceSize;
  let maxFull = max(vec2i(u_ssr.fullSize) - vec2i(1), vec2i(0));
  let fp = clamp(vec2i(uv * u_ssr.fullSize), vec2i(0), maxFull);
  let d0 = textureLoad(depthTex, fp, 0);
  if (d0 <= 1e-6) {
    textureStore(dstSsrTex, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  let useOct = (u_ssr.flags & 1u) != 0u;
  var roughness: f32;
  var nrm: vec3f;
  if (useOct) {
    let nrDim = max(vec2i(textureDimensions(normalRoughTex)) - vec2i(1), vec2i(0));
    let nr = textureLoad(normalRoughTex, clamp(fp, vec2i(0), nrDim), 0);
    if (nr.a < 0.5) {
      textureStore(dstSsrTex, vec2i(gid.xy), vec4f(0.0));
      return;
    }
    nrm = octDecSsr(nr.rg);
    roughness = clamp(nr.b, 0.03, 0.98);
  } else {
    let nr = textureSampleLevel(normalRoughTex, linSamp, uv, 0.0);
    nrm = normalize(nr.xyz * 2.0 - 1.0);
    roughness = clamp(nr.a, 0.02, 1.0);
  }
  if (roughness >= u_ssr.maxRoughness) {
    textureStore(dstSsrTex, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  let wp0 = unprojectW(uv, d0);
  let vDir = normalize(u_ssr.camPosTime.xyz - wp0);
  if (dot(nrm, vDir) < 0.0) { nrm = -nrm; }

  let onb = buildOnb(nrm);
  let vLocal = vec3f(dot(vDir, onb[0]), dot(vDir, onb[1]), max(dot(vDir, onb[2]), 1e-4));
  let alpha = max(roughness * roughness, 0.0009);
  let camDist = length(u_ssr.camPosTime.xyz - wp0);
  let rayLen = clamp(camDist * 2.5, 8.0, 96.0);
  let pStart = wp0 + nrm * max(camDist * 0.006, 0.02);
  let steps = max(u_ssr.maxSteps, 8u);
  let rawSamples = (u_ssr.flags >> 8u) & 7u;
  let sampleCount = clamp(select(rawSamples, 1u, rawSamples == 0u), 1u, 4u);
  let roughFade = 1.0 - smoothstep(u_ssr.maxRoughness * 0.65, u_ssr.maxRoughness, roughness);

  var accRgb = vec3f(0.0);
  var accConf: f32 = 0.0;

  for (var si: u32 = 0u; si < sampleCount; si++) {
    let rnd = ignHash(vec2f(gid.xy), u_ssr.frameIndex + si * 17u);
    let hLocal = sampleGgxVndfSphericalCap(vLocal, alpha, vec2f(rnd.x, rnd.y * 0.85));
    let hWorld = normalize(onb * hLocal);
    let rayDir = reflect(-vDir, hWorld);
    if (dot(rayDir, nrm) <= 0.001) { continue; }

    var hit = false;
    var hitUv = vec2f(0.0);
    var tPrev: f32 = 0.0;
    var tCur: f32 = 0.0;

    for (var st: u32 = 0u; st < steps; st++) {
      let frac = (f32(st) + 0.35 + 0.65 * rnd.x) / f32(steps);
      let t = frac * frac * rayLen;
      let sp = projectS(pStart + rayDir * t);
      if (sp.x <= 0.002 || sp.x >= 0.998 || sp.y <= 0.002 || sp.y >= 0.998 || sp.z <= 1e-5 || sp.z >= 0.9999) {
        break;
      }
      let q = clamp(vec2i(sp.xy * u_ssr.fullSize), vec2i(0), maxFull);
      let dz = textureLoad(depthTex, q, 0);
      if (dz > 1e-6) {
        let rayZ = rzLinSsr(sp.z, u_ssr.nearZ, u_ssr.farZ);
        let geoZ = rzLinSsr(dz, u_ssr.nearZ, u_ssr.farZ);
        let diff = rayZ - geoZ;
        let thick = max(u_ssr.thickness, geoZ * 0.045 + t * 0.025);
        if (diff > 0.0 && diff < thick) {
          tCur = t;
          hitUv = sp.xy;
          hit = true;
          break;
        }
      }
      tPrev = t;
    }
    if (!hit) { continue; }

    var lo = tPrev;
    var hi = tCur;
    for (var bi: u32 = 0u; bi < 5u; bi++) {
      let mid = 0.5 * (lo + hi);
      let sp = projectS(pStart + rayDir * mid);
      let q = clamp(vec2i(sp.xy * u_ssr.fullSize), vec2i(0), maxFull);
      let dz = textureLoad(depthTex, q, 0);
      let rayZ = rzLinSsr(sp.z, u_ssr.nearZ, u_ssr.farZ);
      let geoZ = select(u_ssr.farZ, rzLinSsr(dz, u_ssr.nearZ, u_ssr.farZ), dz > 1e-6);
      if (rayZ >= geoZ) {
        hi = mid;
        hitUv = sp.xy;
      } else {
        lo = mid;
      }
    }

    let hitDist = max(hi, 0.01);
    let coneWidth = hitDist * tan(clamp(roughness * 0.85, 0.005, 0.7));
    let mip = clamp(log2(max(coneWidth * 12.0, 1.0)), 0.0, u_ssr.maxMip);
    let reflRgb = clamp(textureSampleLevel(hdrPyramidTex, linSamp, hitUv, mip).rgb, vec3f(0.0), vec3f(24.0));
    let edgeFade = smoothstep(0.0, 0.12, min(min(hitUv.x, 1.0 - hitUv.x), min(hitUv.y, 1.0 - hitUv.y)));
    let cTap = clamp(edgeFade * roughFade, 0.0, 1.0);
    accRgb += reflRgb * cTap;
    accConf += cTap;
  }

  let outConf = clamp(accConf / f32(sampleCount), 0.0, 1.0);
  let outRgb = select(vec3f(0.0), accRgb / max(accConf, 1e-4), accConf > 1e-4);
  textureStore(dstSsrTex, vec2i(gid.xy), vec4f(outRgb, outConf));
}
`;

// Roughness-aware spatiotemporal SSR denoise + energy-conserving specular IBL replacement.
export const SSR_DENOISE_WGSL = `
struct SsrDenoiseParams {
  dstSize: vec2f,
  invDstSize: vec2f,
  temporalBlend: f32,
  resetHistory: u32,
  flags: u32,
  pad1: u32,
  uvScale: vec2f,
  fullSize: vec2f,
};

@group(0) @binding(0) var<uniform> u_sd: SsrDenoiseParams;
@group(0) @binding(1) var rawSsrTex: texture_2d<f32>;
@group(0) @binding(2) var histSsrTex: texture_2d<f32>;
@group(0) @binding(3) var normalRoughTex: texture_2d<f32>;
@group(0) @binding(4) var motionTex: texture_2d<f32>;
@group(0) @binding(5) var linSamp: sampler;
@group(0) @binding(6) var dstTex: texture_storage_2d<rgba16float, write>;

// Energy-conserving specular IBL replacement helper:
// replaces fallback IBL specular contribution proportionally to SSR confidence without additive brightening.
fn applyEnergyConservingSsr(
  sceneColor: vec3f,
  fallbackSpecIbl: vec3f,
  ssrRadiance: vec3f,
  specBrdfLut: vec3f,
  ssrConfidence: f32
) -> vec3f {
  let conf = clamp(ssrConfidence, 0.0, 1.0);
  let ssrSpec = max(ssrRadiance, vec3f(0.0)) * specBrdfLut;
  return max(sceneColor - fallbackSpecIbl * conf + ssrSpec * conf, vec3f(0.0));
}

fn octDecDn(e: vec2f) -> vec3f {
  let f = e * 2.0 - 1.0;
  var n = vec3f(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  let d = dot(n, n);
  return select(vec3f(0.0, 1.0, 0.0), n * inverseSqrt(d), d > 1e-24);
}

fn readNrDn(uv: vec2f, useOct: bool, nrDim: vec2i, fullSize: vec2f, uvScale: vec2f) -> vec4f {
  if (useOct) {
    let p = clamp(vec2i(uv * fullSize), vec2i(0), nrDim);
    let raw = textureLoad(normalRoughTex, p, 0);
    return vec4f(octDecDn(raw.rg), clamp(raw.b, 0.03, 0.98));
  }
  let raw = textureSampleLevel(normalRoughTex, linSamp, uv * uvScale, 0.0);
  return vec4f(normalize(raw.xyz * 2.0 - 1.0), clamp(raw.a, 0.02, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_ssr_denoise(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u_sd.dstSize.x);
  let h = u32(u_sd.dstSize.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let uv = (vec2f(gid.xy) + 0.5) * u_sd.invDstSize;
  let useOct = (u_sd.flags & 1u) != 0u;
  let nrDim = max(vec2i(textureDimensions(normalRoughTex)) - vec2i(1), vec2i(0));
  let nr0 = readNrDn(uv, useOct, nrDim, u_sd.fullSize, u_sd.uvScale);
  let n0 = nr0.xyz;
  let r0 = nr0.w;
  let kernelScale = mix(0.6, 2.4, clamp(r0 * 1.5, 0.0, 1.0));

  var acc = vec4f(0.0);
  var wSum: f32 = 0.0;
  var mn = vec3f(1e9);
  var mx = vec3f(-1e9);

  for (var oy: i32 = -1; oy <= 1; oy++) {
    for (var ox: i32 = -1; ox <= 1; ox++) {
      let su = clamp(uv + vec2f(f32(ox), f32(oy)) * u_sd.invDstSize * kernelScale, vec2f(0.001), vec2f(0.999));
      let sVal = textureSampleLevel(rawSsrTex, linSamp, su, 0.0);
      let nrS = readNrDn(su, useOct, nrDim, u_sd.fullSize, u_sd.uvScale);
      let nS = nrS.xyz;
      let rS = nrS.w;

      let nW = pow(max(dot(n0, nS), 0.0), 12.0);
      let rW = exp(-abs(rS - r0) * 14.0);
      let wTap = max(nW * rW, 1e-4);
      acc += sVal * wTap;
      wSum += wTap;
      mn = min(mn, sVal.rgb);
      mx = max(mx, sVal.rgb);
    }
  }

  let spatial = acc / max(wSum, 1e-4);
  if (u_sd.resetHistory != 0u) {
    textureStore(dstTex, vec2i(gid.xy), max(spatial, vec4f(0.0)));
    return;
  }

  let mv = textureSampleLevel(motionTex, linSamp, uv * u_sd.uvScale, 0.0).xy;
  let prevUv = uv + mv;
  if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
    textureStore(dstTex, vec2i(gid.xy), max(spatial, vec4f(0.0)));
    return;
  }

  let hist = textureSampleLevel(histSsrTex, linSamp, prevUv, 0.0);
  let clampedHist = vec4f(clamp(hist.rgb, mn, mx), clamp(hist.a, 0.0, 1.0));
  let blend = clamp(u_sd.temporalBlend, 0.0, 0.95);
  let resolved = mix(spatial, clampedHist, blend);
  textureStore(dstTex, vec2i(gid.xy), max(resolved, vec4f(0.0)));
}
`;

// Box-projected parallax-corrected local reflection probes WGSL library.
export const LOCAL_PROBE_WGSL = `
struct LocalProbeGpu {
  centerPriority: vec4f,
  boxMinBlend: vec4f,
  boxMaxIntensity: vec4f,
  layerFlags: vec4u,
};

@group(0) @binding(0) var<storage, read> localProbes: array<LocalProbeGpu>;
@group(0) @binding(1) var probeEnvArray: texture_2d_array<f32>;
@group(0) @binding(2) var probeSamp: sampler;

fn probeOctUv(dirIn: vec3f) -> vec2f {
  let d = normalize(dirIn);
  let invL1 = 1.0 / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
  var p = d.xz * invL1;
  if (d.y < 0.0) {
    let sgn = vec2f(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
    p = (vec2f(1.0) - abs(p.yx)) * sgn;
  }
  return p * 0.5 + 0.5;
}

fn parallaxCorrectDir(worldPos: vec3f, reflDir: vec3f, pr: LocalProbeGpu) -> vec3f {
  let invD = 1.0 / select(reflDir, vec3f(1e-6), abs(reflDir) < vec3f(1e-6));
  let t1 = (pr.boxMaxIntensity.xyz - worldPos) * invD;
  let t2 = (pr.boxMinBlend.xyz - worldPos) * invD;
  let tmax = max(t1, t2);
  let dist = max(min(min(tmax.x, tmax.y), tmax.z), 0.0);
  let hitPos = worldPos + reflDir * dist;
  return normalize(hitPos - pr.centerPriority.xyz);
}

fn probeObbWeight(worldPos: vec3f, pr: LocalProbeGpu) -> f32 {
  let mMin = worldPos - pr.boxMinBlend.xyz;
  let mMax = pr.boxMaxIntensity.xyz - worldPos;
  let margin = min(min(min(mMin.x, mMax.x), min(mMin.y, mMax.y)), min(mMin.z, mMax.z));
  if (margin <= 0.0) { return 0.0; }
  let bd = max(pr.boxMinBlend.w, 1e-4);
  let t = clamp(margin / bd, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn evalLocalProbes(worldPos: vec3f, reflDir: vec3f, roughness: f32, maxMip: f32, globalIbl: vec3f, probeCount: u32) -> vec3f {
  var accum = vec3f(0.0);
  var remWeight: f32 = 1.0;
  let mip = clamp(roughness * maxMip, 0.0, maxMip);
  let n = min(probeCount, arrayLength(&localProbes));
  for (var i: u32 = 0u; i < n; i++) {
    if (remWeight <= 0.001) { break; }
    let pr = localProbes[i];
    let w = probeObbWeight(worldPos, pr);
    if (w > 0.001) {
      let cDir = parallaxCorrectDir(worldPos, reflDir, pr);
      let col = textureSampleLevel(probeEnvArray, probeSamp, probeOctUv(cDir), i32(pr.layerFlags.x), mip).rgb * pr.boxMaxIntensity.w;
      let contrib = w * remWeight;
      accum += col * contrib;
      remWeight -= contrib;
    }
  }
  return accum + globalIbl * remWeight;
}
`;

export const LOCAL_PROBE_STRIDE_FLOATS = 16; // 64 bytes per probe

export class LocalProbePool {
  constructor(opts = {}) {
    this.maxProbes = Math.max(1, (opts.maxProbes ?? 64) | 0);
    this.probes = new Map();
    this.gpuBuffer = null;
    this.dirty = true;
  }

  addProbe({ id, center, boxMin, boxMax, priority = 0, blendDistance = 1.0, layerIndex = 0, intensity = 1.0 }) {
    if (!id) throw new Error('LocalProbePool.addProbe requires an id');
    const rec = {
      id: String(id),
      center: [center[0], center[1], center[2]],
      boxMin: [boxMin[0], boxMin[1], boxMin[2]],
      boxMax: [boxMax[0], boxMax[1], boxMax[2]],
      priority: Number(priority) || 0,
      blendDistance: blendDistance == null ? 1.0 : Math.max(1e-4, Number.isFinite(+blendDistance) ? +blendDistance : 1.0),
      layerIndex: Math.max(0, layerIndex | 0),
      intensity: intensity == null ? 1.0 : (Number.isFinite(+intensity) ? Math.max(0, +intensity) : 1.0),
    };
    this.probes.set(rec.id, rec);
    this.dirty = true;
    return rec;
  }

  removeProbe(id) {
    const ok = this.probes.delete(String(id));
    if (ok) this.dirty = true;
    return ok;
  }

  getProbe(id) {
    return this.probes.get(String(id)) ?? null;
  }

  listProbes() {
    return [...this.probes.values()].sort((a, b) => b.priority - a.priority);
  }

  selectProbes(pos, maxCount = 4) {
    const out = [];
    for (const pr of this.listProbes()) {
      const res = parallaxCorrectRay(pos, [0, 1, 0], pr);
      if (res.inside && res.weight > 0) {
        out.push({ probe: pr, weight: res.weight });
        if (out.length >= maxCount) break;
      }
    }
    return out;
  }

  packProbes(rteOrigin = null) {
    const ox = rteOrigin?.[0] ?? 0, oy = rteOrigin?.[1] ?? 0, oz = rteOrigin?.[2] ?? 0;
    const sorted = this.listProbes().slice(0, this.maxProbes);
    const count = sorted.length;
    const byteLength = Math.max(1, count) * LOCAL_PROBE_STRIDE_FLOATS * 4;
    const buf = new ArrayBuffer(byteLength);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    for (let i = 0; i < count; i++) {
      const p = sorted[i];
      const o = i * LOCAL_PROBE_STRIDE_FLOATS;
      f32[o + 0] = p.center[0] - ox; f32[o + 1] = p.center[1] - oy; f32[o + 2] = p.center[2] - oz; f32[o + 3] = p.priority;
      f32[o + 4] = p.boxMin[0] - ox; f32[o + 5] = p.boxMin[1] - oy; f32[o + 6] = p.boxMin[2] - oz; f32[o + 7] = p.blendDistance;
      f32[o + 8] = p.boxMax[0] - ox; f32[o + 9] = p.boxMax[1] - oy; f32[o + 10] = p.boxMax[2] - oz; f32[o + 11] = p.intensity;
      u32[o + 12] = p.layerIndex; u32[o + 13] = 1; u32[o + 14] = 0; u32[o + 15] = 0;
    }
    return { buffer: buf, f32, count };
  }

  upload(device, rteOrigin = null) {
    const { buffer, count } = this.packProbes(rteOrigin);
    const minBytes = Math.max(64, buffer.byteLength);
    if (!this.gpuBuffer || this.gpuBuffer.size < minBytes) {
      try { this.gpuBuffer?.destroy(); } catch { /* gone with device */ }
      this.gpuBuffer = device.createBuffer({
        size: minBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }
    device.queue.writeBuffer(this.gpuBuffer, 0, buffer);
    this.dirty = false;
    return { buffer: this.gpuBuffer, count };
  }

  get count() { return this.probes.size; }

  destroy() {
    try { this.gpuBuffer?.destroy(); } catch { /* gone with device */ }
    this.gpuBuffer = null;
    this.probes.clear();
  }
}

const PYR_MIPS = 6;
const UNIFORM_STRIDE = 256;

export class SsrHybridPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.width = Math.max(2, (opts.width ?? 640) | 0);
    this.height = Math.max(2, (opts.height ?? 360) | 0);
    this.halfRes = opts.halfRes !== false;
    this.traceW = this.halfRes ? Math.max(1, this.width >> 1) : this.width;
    this.traceH = this.halfRes ? Math.max(1, this.height >> 1) : this.height;
    this.maxRoughness = opts.maxRoughness ?? 0.65;
    this.thickness = opts.thickness ?? 0.18;
    this.maxSteps = Math.max(8, (opts.maxSteps ?? 28) | 0);
    this.samples = Math.max(1, Math.min(4, (opts.samples ?? 1) | 0));
    this.octNormalRough = Boolean(opts.octNormalRough);
    this.temporalBlend = opts.temporalBlend ?? 0.82;
    this.historyIdx = 0;
    this.hasHistory = false;
    this.frameIndex = 0;

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // Uniform slots: 0..5 = HDR pyramid mips, 6 = SSR trace, 7 = SSR denoise.
    this.uniBuf = device.createBuffer({
      size: UNIFORM_STRIDE * 8,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniData = new ArrayBuffer(UNIFORM_STRIDE * 8);

    const RO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT;
    this.fallbackMotionTex = device.createTexture({ size: [1, 1, 1], format: 'rg16float', usage: RO });
    this.fallbackMotionView = this.fallbackMotionTex.createView({ dimension: '2d' });
    device.queue.writeTexture?.({ texture: this.fallbackMotionTex }, new Uint16Array([0, 0]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);

    const C = GPUShaderStage.COMPUTE;
    const mkBgl = (entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })) });
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };

    this.bglPyr = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);
    this.bglSsr = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);
    this.bglDn = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);

    const pyrMod = device.createShaderModule({ code: HDR_PYRAMID_WGSL });
    const pyrLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bglPyr] });
    this.pPyrCopy = device.createComputePipeline({ layout: pyrLayout, compute: { module: pyrMod, entryPoint: 'cs_hdr_pyramid_copy' } });
    this.pPyrDown = device.createComputePipeline({ layout: pyrLayout, compute: { module: pyrMod, entryPoint: 'cs_hdr_pyramid_down' } });
    this.pSsr = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglSsr] }),
      compute: { module: device.createShaderModule({ code: SSR_VNDF_WGSL }), entryPoint: 'cs_ssr_vndf' },
    });
    this.pDn = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglDn] }),
      compute: { module: device.createShaderModule({ code: SSR_DENOISE_WGSL }), entryPoint: 'cs_ssr_denoise' },
    });

    this.pyrTex = null;
    this.pyrView = null;
    this.pyrMipViews = [];
    this.rawTex = null;
    this.rawView = null;
    this.histTex = [null, null];
    this.histView = [null, null];
    this.allocateTargets();
  }

  allocateTargets() {
    const kill = (t) => { try { t?.destroy(); } catch { /* gone with device */ } };
    kill(this.pyrTex);
    kill(this.rawTex);
    kill(this.histTex[0]);
    kill(this.histTex[1]);

    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    const HIST_U = STO | GPUTextureUsage.COPY_SRC;
    const maxMips = Math.min(PYR_MIPS, Math.floor(Math.log2(Math.max(this.width, this.height))) + 1);
    this.mipCount = Math.max(1, maxMips);
    this.pyrTex = this.device.createTexture({
      size: [this.width, this.height, 1],
      mipLevelCount: this.mipCount,
      format: 'rgba16float',
      usage: STO,
    });
    this.pyrView = this.pyrTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: this.mipCount });
    this.pyrMipViews = Array.from({ length: this.mipCount }, (_, m) => this.pyrTex.createView({
      dimension: '2d',
      baseMipLevel: m,
      mipLevelCount: 1,
    }));

    this.rawTex = this.device.createTexture({ size: [this.traceW, this.traceH, 1], format: 'rgba16float', usage: STO });
    this.rawView = this.rawTex.createView({ dimension: '2d' });
    for (let i = 0; i < 2; i++) {
      this.histTex[i] = this.device.createTexture({ size: [this.traceW, this.traceH, 1], format: 'rgba16float', usage: HIST_U });
      this.histView[i] = this.histTex[i].createView({ dimension: '2d' });
    }
    this.hasHistory = false;
  }

  resize(width, height) {
    const w = Math.max(2, width | 0);
    const h = Math.max(2, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.traceW = this.halfRes ? Math.max(1, w >> 1) : w;
    this.traceH = this.halfRes ? Math.max(1, h >> 1) : h;
    this.allocateTargets();
  }

  execute(encoder, inputs) {
    if (this.disposed) return null;
    const frame = inputs.frameIndex ?? this.frameIndex++;
    const uvSx = inputs.uvScale?.[0] ?? 1.0;
    const uvSy = inputs.uvScale?.[1] ?? 1.0;
    for (let m = 0; m < this.mipCount; m++) {
      const u32 = new Uint32Array(this.uniData, m * UNIFORM_STRIDE, 8);
      const f32 = new Float32Array(this.uniData, m * UNIFORM_STRIDE, 8);
      u32[0] = m === 0 ? this.width : Math.max(1, this.width >> (m - 1));
      u32[1] = m === 0 ? this.height : Math.max(1, this.height >> (m - 1));
      u32[2] = Math.max(1, this.width >> m);
      u32[3] = Math.max(1, this.height >> m);
      u32[4] = m;
      u32[5] = 0;
      f32[6] = m === 0 ? uvSx : 1.0;
      f32[7] = m === 0 ? uvSy : 1.0;
    }

    const sf = new Float32Array(this.uniData, 6 * UNIFORM_STRIDE, 52);
    const su = new Uint32Array(this.uniData, 6 * UNIFORM_STRIDE, 52);
    if (inputs.viewProj) sf.set(inputs.viewProj, 0);
    if (inputs.invViewProj) sf.set(inputs.invViewProj, 16);
    const cam = inputs.camPos ?? [0, 0, 0];
    sf[32] = cam[0]; sf[33] = cam[1]; sf[34] = cam[2]; sf[35] = inputs.time ?? 0;
    sf[36] = this.traceW; sf[37] = this.traceH;
    sf[38] = 1.0 / this.traceW; sf[39] = 1.0 / this.traceH;
    sf[40] = this.width; sf[41] = this.height;
    sf[42] = 1.0 / this.width; sf[43] = 1.0 / this.height;
    sf[44] = inputs.near ?? 0.1; sf[45] = inputs.far ?? 1000.0;
    sf[46] = this.maxRoughness; sf[47] = this.thickness;
    const octBit = (inputs.octNormalRough ?? this.octNormalRough) ? 1 : 0;
    const sCount = Math.max(1, Math.min(4, (inputs.samples ?? this.samples) | 0));
    su[48] = this.maxSteps;
    sf[49] = Math.max(0, this.mipCount - 1);
    su[50] = frame >>> 0;
    su[51] = (octBit | (sCount << 8)) >>> 0;

    const df = new Float32Array(this.uniData, 7 * UNIFORM_STRIDE, 12);
    const du = new Uint32Array(this.uniData, 7 * UNIFORM_STRIDE, 12);
    df[0] = this.traceW; df[1] = this.traceH;
    df[2] = 1.0 / this.traceW; df[3] = 1.0 / this.traceH;
    df[4] = this.temporalBlend;
    du[5] = (!this.hasHistory || inputs.reset) ? 1 : 0;
    du[6] = octBit >>> 0; du[7] = 0;
    df[8] = uvSx; df[9] = uvSy;
    df[10] = this.width; df[11] = this.height;

    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const pass = encoder.beginComputePass();
    // 1. Build HDR mip pyramid.
    pass.setPipeline(this.pPyrCopy);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglPyr,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 32 } },
        { binding: 1, resource: inputs.colorView },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: this.pyrMipViews[0] },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);

    pass.setPipeline(this.pPyrDown);
    for (let m = 1; m < this.mipCount; m++) {
      const dw = Math.max(1, this.width >> m);
      const dh = Math.max(1, this.height >> m);
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglPyr,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: m * UNIFORM_STRIDE, size: 32 } },
          { binding: 1, resource: this.pyrMipViews[m - 1] },
          { binding: 2, resource: this.sampler },
          { binding: 3, resource: this.pyrMipViews[m] },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(dw / 8), Math.ceil(dh / 8), 1);
    }

    // 2. VNDF SSR raymarch.
    pass.setPipeline(this.pSsr);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglSsr,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 6 * UNIFORM_STRIDE, size: 208 } },
        { binding: 1, resource: this.pyrView },
        { binding: 2, resource: inputs.depthView },
        { binding: 3, resource: inputs.normalRoughView },
        { binding: 4, resource: this.sampler },
        { binding: 5, resource: this.rawView },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.traceW / 8), Math.ceil(this.traceH / 8), 1);

    // 3. Roughness-aware spatiotemporal denoise.
    const prevIdx = this.historyIdx;
    const dstIdx = 1 - prevIdx;
    pass.setPipeline(this.pDn);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglDn,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 7 * UNIFORM_STRIDE, size: 48 } },
        { binding: 1, resource: this.rawView },
        { binding: 2, resource: this.histView[prevIdx] },
        { binding: 3, resource: inputs.normalRoughView },
        { binding: 4, resource: inputs.motionView ?? this.fallbackMotionView },
        { binding: 5, resource: this.sampler },
        { binding: 6, resource: this.histView[dstIdx] },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.traceW / 8), Math.ceil(this.traceH / 8), 1);
    pass.end();

    this.historyIdx = dstIdx;
    this.hasHistory = true;
    return {
      outputView: this.histView[dstIdx],
      outputTex: this.histTex[dstIdx],
      pyramidView: this.pyrView,
      mipCount: this.mipCount,
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.pyrTex, this.rawTex, this.histTex[0], this.histTex[1], this.fallbackMotionTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}

// Live post-opaque BPCEM local reflection probe pass for fallback surfaces (lamp-cookie, scatter, meshlet, 4-tex custom):
// skips pixels already shaded by surface-shader probes (gb1.a in (0.5, 0.85)) and performs energy-conserving specular IBL replacement.
export const LOCAL_PROBE_COMPOSITE_WGSL = `${COMMON_WGSL}
${G0_F}
struct LocalProbeGpu {
  centerPriority: vec4f,
  boxMinBlend: vec4f,
  boxMaxIntensity: vec4f,
  layerFlags: vec4u,
};
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var opaqueTex: texture_2d<f32>;
@group(0) @binding(3) var probeEnvArray: texture_2d_array<f32>;
@group(0) @binding(4) var probeSamp: sampler;
@group(0) @binding(5) var<storage, read> localProbes: array<LocalProbeGpu>;
@group(0) @binding(6) var<uniform> u_prInfo: vec4f;
@group(0) @binding(7) var gb0Tex: texture_2d<f32>;
@group(0) @binding(8) var gb1Tex: texture_2d<f32>;
@group(0) @binding(9) var hdriEnvTex: texture_2d<f32>;

${POST_VS}

fn lpHdriUv(d: vec3f, rot: f32) -> vec2f {
  let s = safeNormalize(d, vec3f(0.0, 1.0, 0.0));
  return vec2f(fract((atan2(s.z, s.x) + rot) * (1.0 / TWO_PI) + 0.5), acos(clamp(s.y, -1.0, 1.0)) * INV_PI);
}

fn lpOctDec(e: vec2f) -> vec3f {
  let f = e * 2.0 - 1.0;
  var n = vec3f(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return safeNormalize(n, vec3f(0.0, 1.0, 0.0));
}

fn lpOctUv(dirIn: vec3f) -> vec2f {
  let d = safeNormalize(dirIn, vec3f(0.0, 1.0, 0.0));
  let invL1 = 1.0 / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
  var p = d.xz * invL1;
  if (d.y < 0.0) {
    let sgn = vec2f(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
    p = (vec2f(1.0) - abs(p.yx)) * sgn;
  }
  return p * 0.5 + 0.5;
}

fn lpParallaxDir(worldPos: vec3f, reflDir: vec3f, pr: LocalProbeGpu) -> vec3f {
  let invD = 1.0 / select(reflDir, vec3f(1e-6), abs(reflDir) < vec3f(1e-6));
  let t1 = (pr.boxMaxIntensity.xyz - worldPos) * invD;
  let t2 = (pr.boxMinBlend.xyz - worldPos) * invD;
  let tmax = max(t1, t2);
  let dist = max(min(min(tmax.x, tmax.y), tmax.z), 0.0);
  return safeNormalize(worldPos + reflDir * dist - pr.centerPriority.xyz, reflDir);
}

fn lpObbWeight(worldPos: vec3f, pr: LocalProbeGpu) -> f32 {
  let mMin = worldPos - pr.boxMinBlend.xyz;
  let mMax = pr.boxMaxIntensity.xyz - worldPos;
  let margin = min(min(min(mMin.x, mMax.x), min(mMin.y, mMax.y)), min(mMin.z, mMax.z));
  if (margin <= 0.0) { return 0.0; }
  let bd = max(pr.boxMinBlend.w, 1e-4);
  let t = clamp(margin / bd, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn lpUnproject(uv: vec2f, dz: f32) -> vec3f {
  let h = u_frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, dz, 1.0);
  return h.xyz / max(h.w, 1e-6);
}

@fragment fn fs_local_probes(i: PostOut) -> @location(0) vec4f {
  let cnt = min(u32(round(max(u_prInfo.x, 0.0))), arrayLength(&localProbes));
  let str = clamp(u_prInfo.w, 0.0, 1.0);
  if (cnt == 0u || str <= 0.001) { discard; }
  let dSc = select(vec2f(1.0), clamp(u_frame.timeInfo.zw, vec2f(0.5), vec2f(1.0)), u_frame.timeInfo.zw > vec2f(1e-4));
  let dDim = vec2i(textureDimensions(depthTex, 0));
  let mx = max(dDim - vec2i(1), vec2i(0));
  let fp = clamp(vec2i(i.uv * dSc * vec2f(dDim)), vec2i(0), mx);
  let d0 = textureLoad(depthTex, fp, 0);
  if (d0 <= 1e-6) { discard; }
  let gDim = max(vec2i(textureDimensions(gb1Tex)) - vec2i(1), vec2i(0));
  let gPx = clamp(fp, vec2i(0), gDim);
  let gb0 = textureLoad(gb0Tex, gPx, 0);
  let gb1 = textureLoad(gb1Tex, gPx, 0);
  let hasGbuf = u_frame.reserved0.x > 0.5;
  // rgb10a2unorm gb1.a codes: 0 = non-PBR/cleared, 2/3 (~0.667) = already shaded by surface probes, 1.0 = fallback PBR surface.
  if (hasGbuf && gb1.a < 0.85) { discard; }
  let useGb = gb1.a >= 0.85;
  let iv = u_frame.viewport.zw;
  let u0 = (vec2f(fp) + 0.5) * iv;
  let wp = lpUnproject(u0, d0);
  let V = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 0.0, 1.0));
  var N: vec3f;
  if (useGb) {
    N = lpOctDec(gb1.rg);
  } else {
    let dL = textureLoad(depthTex, max(fp - vec2i(1, 0), vec2i(0)), 0);
    let dR = textureLoad(depthTex, min(fp + vec2i(1, 0), mx), 0);
    let dU = textureLoad(depthTex, max(fp - vec2i(0, 1), vec2i(0)), 0);
    let dD = textureLoad(depthTex, min(fp + vec2i(0, 1), mx), 0);
    let np = u_frame.camRightNear.w;
    let fpl = u_frame.camUpFar.w;
    let z0 = rzLin(d0, np, fpl);
    let zL = select(fpl, rzLin(dL, np, fpl), dL > 1e-6);
    let zR = select(fpl, rzLin(dR, np, fpl), dR > 1e-6);
    let zU = select(fpl, rzLin(dU, np, fpl), dU > 1e-6);
    let zD = select(fpl, rzLin(dD, np, fpl), dD > 1e-6);
    let dx = select(wp - lpUnproject(u0 - vec2f(iv.x, 0.0), dL), lpUnproject(u0 + vec2f(iv.x, 0.0), dR) - wp, abs(zR - z0) < abs(zL - z0));
    let dy = select(wp - lpUnproject(u0 - vec2f(0.0, iv.y), dU), lpUnproject(u0 + vec2f(0.0, iv.y), dD) - wp, abs(zD - z0) < abs(zU - z0));
    N = safeNormalize(cross(dy, dx), V);
  }
  if (dot(N, V) < 0.0) { N = -N; }
  let R = reflect(-V, N);
  let surfRough = select(u_prInfo.z, clamp(gb1.b, 0.03, 0.98), useGb);

  var accum = vec3f(0.0);
  var remW: f32 = 1.0;
  let mip = clamp(surfRough * u_prInfo.y, 0.0, u_prInfo.y);
  for (var k: u32 = 0u; k < cnt; k++) {
    if (remW <= 0.001) { break; }
    let pr = localProbes[k];
    let w = lpObbWeight(wp, pr);
    if (w > 0.001) {
      let cDir = lpParallaxDir(wp, R, pr);
      let col = textureSampleLevel(probeEnvArray, probeSamp, lpOctUv(cDir), i32(pr.layerFlags.x), mip).rgb * pr.boxMaxIntensity.w;
      let contrib = w * remW;
      accum += col * contrib;
      remW -= contrib;
    }
  }
  let totalW = clamp(1.0 - remW, 0.0, 1.0);
  if (totalW <= 0.001) { discard; }
  let probeRgb = accum / max(totalW, 1e-4);
  let nDotV = clamp(dot(N, V), 1e-4, 1.0);
  let oDim = max(vec2i(textureDimensions(opaqueTex, 0)) - vec2i(1), vec2i(0));
  let h = max(textureLoad(opaqueTex, clamp(fp, vec2i(0), oDim), 0).rgb, vec3f(0.0));
  let blendW = clamp(totalW * str, 0.0, 1.0);
  if (useGb) {
    let al = clamp(gb0.rgb, vec3f(0.0), vec3f(1.0));
    let mt = clamp(gb0.a, 0.0, 1.0);
    let F0 = mix(vec3f(0.04), al, mt);
    let FssEss = specE(F0, envBrdfAB(surfRough, nDotV));
    let ap = max(u_frame.sunColorAmb.w, 0.05);
    let hA = u_frame.hdriParams.w > 0.75;
    let uE = hA || (u_frame.modeParams.x != 5u && u_frame.hdriParams.w > 0.25);
    let aS = select(ap, 1.0, hA);
    var fbEnv: vec3f;
    if (uE) {
      let hm = u_frame.hdriParams.z;
      fbEnv = textureSampleLevel(hdriEnvTex, probeSamp, lpHdriUv(R, u_frame.hdriParams.y), clamp(surfRough * hm, 0.0, hm)).rgb * u_frame.hdriParams.x * aS;
    } else {
      fbEnv = skyMirror(R, surfRough, clamp(surfRough * surfRough * 1.15, 0.0, 1.0), u_frame) * aS;
    }
    let oldSpec = min(max(fbEnv, vec3f(0.0)) * FssEss, h);
    let newSpec = max(probeRgb, vec3f(0.0)) * FssEss;
    return vec4f(max(h - oldSpec * blendW + newSpec * blendW, vec3f(0.0)), 1.0);
  }
  let fres = clamp(0.08 + 0.88 * pow(1.0 - nDotV, 4.0), 0.08, 0.92);
  let alpha = clamp(blendW * fres, 0.0, 0.88);
  return vec4f(max(mix(h, max(probeRgb, vec3f(0.0)), alpha), vec3f(0.0)), 1.0);
}
`;

// Surface-shader local reflection probe injector (@group(3) @binding(12) t_localProbes + @binding(13) b_localProbes, 0 extra samplers via hdriSampler).
const SURFACE_LOCAL_PROBE_WGSL = `struct G4LocalProbeGpu{centerPriority:vec4f,boxMinBlend:vec4f,boxMaxIntensity:vec4f,layerFlags:vec4u};
@group(3)@binding(12)var t_localProbes:texture_2d_array<f32>;
@group(3)@binding(13)var<storage,read>b_localProbes:array<G4LocalProbeGpu>;
var<private> g4_lpWp:vec3f=vec3f(0.0);var<private> g4_lpInvAs:f32=1.0;var<private> g4_lpApplied:u32=0u;
fn g4LpOctUv(dIn:vec3f)->vec2f{let d=safeNormalize(dIn,vec3f(0.0,1.0,0.0));let invL1=1.0/max(abs(d.x)+abs(d.y)+abs(d.z),1e-6);var p=d.xz*invL1;if(d.y<0.0){let sgn=vec2f(select(-1.0,1.0,p.x>=0.0),select(-1.0,1.0,p.y>=0.0));p=(vec2f(1.0)-abs(p.yx))*sgn;}return p*0.5+0.5;}
fn g4LpParallax(wp:vec3f,rd:vec3f,pr:G4LocalProbeGpu)->vec3f{let invD=1.0/select(rd,vec3f(1e-6),abs(rd)<vec3f(1e-6));let t1=(pr.boxMaxIntensity.xyz-wp)*invD;let t2=(pr.boxMinBlend.xyz-wp)*invD;let tm=max(t1,t2);let dist=max(min(min(tm.x,tm.y),tm.z),0.0);return safeNormalize(wp+rd*dist-pr.centerPriority.xyz,rd);}
fn g4LpObbW(wp:vec3f,pr:G4LocalProbeGpu)->f32{let m0=wp-pr.boxMinBlend.xyz;let m1=pr.boxMaxIntensity.xyz-wp;let mg=min(min(min(m0.x,m1.x),min(m0.y,m1.y)),min(m0.z,m1.z));if(mg<=0.0){return 0.0;}let t=clamp(mg/max(pr.boxMinBlend.w,1e-4),0.0,1.0);return t*t*(3.0-2.0*t);}
fn evalSurfLocalProbes(wp:vec3f,R:vec3f,rg:f32,fb:vec3f,invAs:f32)->vec3f{let cnt=min(u32(round(max(u_frame.reserved1.x,0.0))),arrayLength(&b_localProbes));let str=clamp(u_frame.reserved1.z,0.0,1.0);if(cnt==0u||str<=0.001){return fb;}var acc=vec3f(0.0);var remW=1.0;let mMip=max(u_frame.reserved1.y,0.0);let mip=clamp(rg*mMip,0.0,mMip);for(var k=0u;k<cnt;k++){if(remW<=0.001){break;}let pr=b_localProbes[k];let w=g4LpObbW(wp,pr);if(w>0.001){let cDir=g4LpParallax(wp,R,pr);let col=textureSampleLevel(t_localProbes,hdriSampler,g4LpOctUv(cDir),i32(pr.layerFlags.x),mip).rgb*pr.boxMaxIntensity.w;let c=w*remW;acc+=col*c;remW-=c;}}let totW=clamp(1.0-remW,0.0,1.0);if(totW<=0.001){return fb;}return mix(fb,(acc/max(totW,1e-4))*invAs,totW*str);}
`;

/**
 * Inject surface-shader BPCEM local reflection probes (`@group(3) @binding(12..13)`) into `envSp()` inside
 * ordinary opaque PBR shaders without disturbing `light-cookies`, `strands`, `contactShadows`, `decals`,
 * `areaLights`, `gbuf`, or `ssss` patch anchors.
 */
export function injectLocalProbeWgsl(code) {
  if (!code || code.includes('fn evalSurfLocalProbes(') || !code.includes('fn envSp(') || !code.includes('fn shadePbrSurfaceEx(')) return code;
  if (!code.includes('var R=reflect(-V,N);') || !code.includes('return g4_room.xyz+outside*g4_room.w;}')) return code;
  let out = code;
  out = out.replace('fn envSp(', `${SURFACE_LOCAL_PROBE_WGSL}fn envSp(`);
  out = out.replace(
    'if(g4_room.w<=0.0){return g4_room.xyz;}',
    'if(g4_room.w<=0.0){return evalSurfLocalProbes(g4_lpWp,R,rg,g4_room.xyz,g4_lpInvAs);}',
  );
  out = out.replace(
    'return g4_room.xyz+outside*g4_room.w;}',
    'return evalSurfLocalProbes(g4_lpWp,R,rg,g4_room.xyz+outside*g4_room.w,g4_lpInvAs);}',
  );
  out = out.replace(
    'var R=reflect(-V,N);',
    'g4_lpWp=wp;g4_lpInvAs=1.0/max(aS,1e-4);g4_lpApplied=1u;var R=reflect(-V,N);',
  );
  return out;
}

function lpEnvBrdfAbCpu(r, nv) {
  const a = r * r;
  const a2 = a * a;
  const t = a / (nv + a);
  const x = 1 - nv;
  const x2 = x * x;
  const E = Math.max(0.05, Math.min(1, 1 - (a2 * (0.4 * nv + 0.2 * a) + 2 * t * (1 - t) * (0.1 + a)) / (1 + 0.5 * a)));
  const B = Math.min((x2 * x2 * x + 2.6 * a * x2 * x) / (1 + 80 * a2 + 5 * t * r), E);
  return [E - B, B];
}

/**
 * Pure CPU reference matching BOTH surface-shader `evalSurfLocalProbes` and G-buffer `fs_local_probes`
 * energy-conserving specular IBL replacement.
 */
export function evaluateLocalProbeSurface({
  worldPos = [0, 0, 0],
  normal = [0, 1, 0],
  viewDir = [0, 1, 0],
  albedo = [0.8, 0.8, 0.8],
  metallic = 0,
  roughness = 0.5,
  directLight = [0, 0, 0],
  diffuseIbl = [0, 0, 0],
  fallbackSpecEnv = [0, 0, 0],
  probeSample = () => [0, 0, 0],
  probe,
  strength = 1.0,
  alreadyAppliedInSurface = false,
} = {}) {
  const rg = Math.max(0.03, Math.min(0.98, roughness));
  const mt = Math.max(0, Math.min(1, metallic));
  const nl = Math.hypot(normal[0], normal[1], normal[2]) || 1;
  let nx = normal[0] / nl, ny = normal[1] / nl, nz = normal[2] / nl;
  const vl = Math.hypot(viewDir[0], viewDir[1], viewDir[2]) || 1;
  const vx = viewDir[0] / vl, vy = viewDir[1] / vl, vz = viewDir[2] / vl;
  if (nx * vx + ny * vy + nz * vz < 0) { nx = -nx; ny = -ny; nz = -nz; }
  const nv = Math.max(1e-4, Math.min(1, nx * vx + ny * vy + nz * vz));
  const dotVN = vx * nx + vy * ny + vz * nz;
  const rx = 2 * dotVN * nx - vx, ry = 2 * dotVN * ny - vy, rz = 2 * dotVN * nz - vz;
  const [abX, abY] = lpEnvBrdfAbCpu(rg, nv);
  const sumAb = Math.max(abX + abY, 0.05);
  const baseOut = [0, 0, 0];
  const fss = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const al = Math.max(0, Math.min(1, albedo[c] ?? 0));
    const f0 = 0.04 * (1 - mt) + al * mt;
    const ms = 1 + f0 * (1 / sumAb - 1);
    fss[c] = Math.max(0, Math.min(1, (f0 * abX + abY) * ms));
    const diff = Math.max(0, 1 - fss[c]) * (1 - mt) * al * Math.max(0, diffuseIbl[c] ?? 0);
    baseOut[c] = Math.max(0, (directLight[c] ?? 0) + diff + Math.max(0, fallbackSpecEnv[c] ?? 0) * fss[c]);
  }
  if (alreadyAppliedInSurface || !probe) {
    return { applied: false, out: baseOut, mip: 0, weight: 0, correctedDir: [rx, ry, rz] };
  }
  const pc = parallaxCorrectRay(worldPos, [rx, ry, rz], probe);
  const maxMip = Math.max(0, probe.maxMip ?? 5);
  const mip = Math.max(0, Math.min(maxMip, rg * maxMip));
  const blendW = Math.max(0, Math.min(1, pc.weight * Math.max(0, Math.min(1, strength))));
  if (blendW <= 0.001) {
    return { applied: false, out: baseOut, mip, weight: 0, correctedDir: pc.direction };
  }
  const pCol = probeSample(pc.direction, mip);
  const inten = probe.intensity ?? 1.0;
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const oldSpec = Math.min(Math.max(0, fallbackSpecEnv[c] ?? 0) * fss[c], baseOut[c]);
    const newSpec = Math.max(0, (pCol[c] ?? 0) * inten) * fss[c];
    out[c] = Math.max(0, baseOut[c] - oldSpec * blendW + newSpec * blendW);
  }
  return { applied: true, out, mip, weight: blendW, correctedDir: pc.direction, fssEss: fss };
}

export class LocalProbeCompositePass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.octSize = Math.max(32, (opts.octSize ?? 256) | 0);
    this.octMips = Math.max(1, Math.min((opts.octMips ?? 6) | 0, Math.floor(Math.log2(this.octSize)) + 1));
    this.defaultRoughness = opts.defaultRoughness ?? 0.22;
    this.strength = opts.strength ?? 1.0;
    this.layers = 0;
    this.probeEnvArray = null;
    this.probeEnvView = null;
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.uniBuf = device.createBuffer({ label: 'local-probe-uni', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniF32 = new Float32Array(4);
    this._gbFbTex = null;
    this._gbFbView = null;
    this._bgl = null;
    this._pipe = null;
  }

  getSurfaceEntries(probePool) {
    if (this.disposed || !this.probeEnvView || !probePool?.gpuBuffer) return null;
    return [
      { binding: 12, resource: this.probeEnvView },
      { binding: 13, resource: { buffer: probePool.gpuBuffer } },
    ];
  }

  ensureAtlas(minLayers = 1) {
    const need = Math.max(1, minLayers | 0);
    if (this.probeEnvArray && this.layers >= need) return this.probeEnvArray;
    try { this.probeEnvArray?.destroy(); } catch { /* gone with device */ }
    this.layers = Math.max(need, 2);
    this.probeEnvArray = this.device.createTexture({
      label: `local-probe-oct-atlas-${this.octSize}x${this.layers}`,
      size: [this.octSize, this.octSize, this.layers],
      mipLevelCount: this.octMips,
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.probeEnvView = this.probeEnvArray.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: this.layers,
      baseMipLevel: 0,
      mipLevelCount: this.octMips,
    });
    return this.probeEnvArray;
  }

  _ensurePass() {
    if (this._pipe || this.disposed) return;
    const d = this.device, F = GPUShaderStage.FRAGMENT;
    const rgbMask = (globalThis.GPUColorWrite?.RED ?? 1) | (globalThis.GPUColorWrite?.GREEN ?? 2) | (globalThis.GPUColorWrite?.BLUE ?? 4);
    this._bgl = d.createBindGroupLayout({
      label: 'local-probe-comp-bgl',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 4, visibility: F, sampler: { type: 'filtering' } },
        { binding: 5, visibility: F, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: F, buffer: { type: 'uniform' } },
        { binding: 7, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 8, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 9, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
      ],
    });
    const mod = d.createShaderModule({ label: 'local-probe-comp-wgsl', code: LOCAL_PROBE_COMPOSITE_WGSL });
    this._pipe = d.createRenderPipeline({
      label: 'local-probe-comp-pipe',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
      vertex: { module: mod, entryPoint: 'vs_post' },
      fragment: {
        module: mod,
        entryPoint: 'fs_local_probes',
        targets: [{
          format: 'rgba16float',
          writeMask: rgbMask,
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  encode(encoder, { frameBuf, depthView, opaqueView, targetView, probePool, width, height, drsW = width, drsH = height, rteOrigin = null, gb0View = null, gb1View = null, hdriEnvView = null }) {
    if (this.disposed || !probePool?.count || !this.probeEnvView || !frameBuf || !depthView || !opaqueView || !targetView || opaqueView === targetView) return 0;
    if (probePool.dirty || !probePool.gpuBuffer || (rteOrigin && (rteOrigin[0] || rteOrigin[1] || rteOrigin[2]))) {
      probePool.upload(this.device, rteOrigin);
    }
    this._ensurePass();
    if ((!gb0View || !gb1View || !hdriEnvView) && !this._gbFbTex) {
      this._gbFbTex = this.device.createTexture({ label: 'local-probe-gb-fb', size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.device.queue.writeTexture?.({ texture: this._gbFbTex }, new Uint8Array([0, 0, 0, 0]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      this._gbFbView = this._gbFbTex.createView({ dimension: '2d' });
    }
    this.uniF32[0] = probePool.count;
    this.uniF32[1] = Math.max(0, this.octMips - 1);
    this.uniF32[2] = this.defaultRoughness;
    this.uniF32[3] = this.strength;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniF32);
    const bg = this.device.createBindGroup({
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: frameBuf } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: opaqueView },
        { binding: 3, resource: this.probeEnvView },
        { binding: 4, resource: this.sampler },
        { binding: 5, resource: { buffer: probePool.gpuBuffer } },
        { binding: 6, resource: { buffer: this.uniBuf, offset: 0, size: 16 } },
        { binding: 7, resource: gb0View ?? this._gbFbView },
        { binding: 8, resource: gb1View ?? this._gbFbView },
        { binding: 9, resource: hdriEnvView ?? this._gbFbView },
      ],
    });
    const pass = encoder.beginRenderPass({
      label: 'post-local-reflection-probes',
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(this._pipe);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    return 1;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    try { this.probeEnvArray?.destroy(); } catch { /* gone with device */ }
    try { this.uniBuf?.destroy(); } catch { /* gone with device */ }
    try { this._gbFbTex?.destroy(); } catch { /* gone with device */ }
    this.probeEnvArray = this.probeEnvView = this._gbFbTex = this._gbFbView = null;
  }
}
