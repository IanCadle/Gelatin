// @gelatin/engine/gpu/xegtao — Intel XeGTAO + 32-bit Visibility Bitmask SSGI (SSILVB)
// Strictly WebGPU 1.0 legal:
// - 5-level linear depth + HDR color MIP pyramid uses rgba16float STORAGE_BINDING
// - AO-only mode (aoOnly: true) writes r8unorm via FRAGMENT RENDER_ATTACHMENT (ZERO STORAGE_BINDING on r8unorm!)
// - Full SSILVB mode writes rgba16float (indirect RGB + AO) via STORAGE_BINDING

/** Ground Truth Specular Occlusion (Lagarde / Jimenez / Chan cone intersection approximation). */
export function gtsoSpecularOcclusion(nDotV, ao, roughness) {
  const nv = Math.max(0, Math.min(1, nDotV));
  const occ = Math.max(0, Math.min(1, ao));
  const rg = Math.max(0.02, Math.min(1, roughness));
  const so = Math.pow(nv + occ, Math.pow(2, -16.0 * rg - 1.0)) - 1.0 + occ;
  return Math.max(0.0, Math.min(1.0, so));
}

/**
 * Receiver-tinted SSGI helper (F22): when the lazy 2-target surface G-buffer is active,
 * tint bounced irradiance by the receiving surface's diffuse albedo `baseColor * (1 - metallic)`.
 * When G-buffers are absent (`hasSurfaceGbuf === false`), return the default SSGI untouched.
 */
export function tintSsgiByReceiverAlbedo(giRgb, baseColor, metallic = 0, hasSurfaceGbuf = false) {
  const r = Math.max(0, Number(giRgb?.[0]) || 0);
  const g = Math.max(0, Number(giRgb?.[1]) || 0);
  const b = Math.max(0, Number(giRgb?.[2]) || 0);
  if (!hasSurfaceGbuf) return [r, g, b];
  const diffScale = 1 - Math.max(0, Math.min(1, Number(metallic) || 0));
  const ar = Math.max(0, Math.min(1, Number(baseColor?.[0]) || 0)) * diffScale;
  const ag = Math.max(0, Math.min(1, Number(baseColor?.[1]) || 0)) * diffScale;
  const ab = Math.max(0, Math.min(1, Number(baseColor?.[2]) || 0)) * diffScale;
  return [r * ar, g * ag, b * ab];
}

/** 64x64 spatial Hilbert curve index for XeGTAO spatiotemporal noise. */
export function hilbertIndex(x, y) {
  let px = x & 63;
  let py = y & 63;
  let idx = 0;
  for (let s = 32; s > 0; s >>= 1) {
    const rx = (px & s) > 0 ? 1 : 0;
    const ry = (py & s) > 0 ? 1 : 0;
    idx += s * s * ((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        px = 63 - px;
        py = 63 - py;
      }
      const tmp = px;
      px = py;
      py = tmp;
    }
  }
  return idx;
}

// 5-level linear depth + HDR color MIP pyramid (rgba16float: rgb = HDR radiance, a = linear depth).
export const XEGTAO_PREFILTER_WGSL = `
struct PrefilterParams {
  srcSize: vec2u,
  dstSize: vec2u,
  nearZ: f32,
  farZ: f32,
  mipIndex: u32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> u_pf: PrefilterParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var colorTex: texture_2d<f32>;
@group(0) @binding(3) var dstMip: texture_storage_2d<rgba16float, write>;

fn rzLinPf(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn cs_xegtao_prefilter_mip0(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_pf.dstSize.x || gid.y >= u_pf.dstSize.y) { return; }
  let mx = vec2i(u_pf.srcSize) - vec2i(1);
  let sp = clamp(vec2i(gid.xy), vec2i(0), mx);
  let d = textureLoad(depthTex, sp, 0);
  let zLin = select(u_pf.farZ, rzLinPf(d, u_pf.nearZ, u_pf.farZ), d > 1e-6);
  let col = max(textureLoad(colorTex, sp, 0).rgb, vec3f(0.0));
  textureStore(dstMip, vec2i(gid.xy), vec4f(min(col, vec3f(32.0)), min(zLin, 65000.0)));
}

@compute @workgroup_size(8, 8, 1)
fn cs_xegtao_prefilter_down(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_pf.dstSize.x || gid.y >= u_pf.dstSize.y) { return; }
  let mx = vec2i(u_pf.srcSize) - vec2i(1);
  let base = vec2i(gid.xy) * 2;
  let s0 = textureLoad(colorTex, clamp(base + vec2i(0, 0), vec2i(0), mx), 0);
  let s1 = textureLoad(colorTex, clamp(base + vec2i(1, 0), vec2i(0), mx), 0);
  let s2 = textureLoad(colorTex, clamp(base + vec2i(0, 1), vec2i(0), mx), 0);
  let s3 = textureLoad(colorTex, clamp(base + vec2i(1, 1), vec2i(0), mx), 0);

  // Depth-aware XeGTAO weighted average: preserves foreground silhouette coherence across MIPs.
  let minZ = min(min(s0.a, s1.a), min(s2.a, s3.a));
  let invSpan = 1.0 / max(minZ * 0.15, 0.08);
  let w0 = exp(-abs(s0.a - minZ) * invSpan);
  let w1 = exp(-abs(s1.a - minZ) * invSpan);
  let w2 = exp(-abs(s2.a - minZ) * invSpan);
  let w3 = exp(-abs(s3.a - minZ) * invSpan);
  let wSum = max(w0 + w1 + w2 + w3, 1e-5);
  let avg = (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3) / wSum;
  textureStore(dstMip, vec2i(gid.xy), avg);
}
`;

const XEGTAO_CORE_FN = `
struct XeGtaoUniforms {
  outSize: vec2f,
  invOutSize: vec2f,
  fullSize: vec2f,
  invFullSize: vec2f,
  projScale: vec2f,
  nearZ: f32,
  farZ: f32,
  radius: f32,
  thickness: f32,
  sliceCount: u32,
  stepsPerSlice: u32,
  frameIndex: u32,
  aoOnly: u32,
  giGain: f32,
  backfaceBias: f32,
};

const PI_GT: f32 = 3.14159265;
const HALF_PI_GT: f32 = 1.57079633;

fn hilbert64(pxIn: u32, pyIn: u32) -> u32 {
  var px = pxIn & 63u;
  var py = pyIn & 63u;
  var idx: u32 = 0u;
  var s: u32 = 32u;
  for (var iter: u32 = 0u; iter < 6u; iter++) {
    let rx = select(0u, 1u, (px & s) != 0u);
    let ry = select(0u, 1u, (py & s) != 0u);
    idx += s * s * ((3u * rx) ^ ry);
    if (ry == 0u) {
      if (rx == 1u) {
        px = 63u - px;
        py = 63u - py;
      }
      let tmp = px;
      px = py;
      py = tmp;
    }
    s >>= 1u;
  }
  return idx;
}

fn r2Noise(coord: vec2u, frame: u32) -> vec2f {
  let h = hilbert64(coord.x, coord.y);
  let n = f32((h + frame * 288u) & 4095u);
  return fract(vec2f(n * 0.7548776662, n * 0.5698402909));
}

fn viewPosFromUv(uv: vec2f, linZ: f32, projScale: vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return vec3f(ndc.x * linZ / max(projScale.x, 1e-4), ndc.y * linZ / max(projScale.y, 1e-4), -linZ);
}

fn gtsoSpecularOcclusionWgsl(nDotV: f32, ao: f32, roughness: f32) -> f32 {
  return clamp(pow(clamp(nDotV, 0.0, 1.0) + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

fn sectorMask32(frontAngle: f32, backAngle: f32) -> u32 {
  let a = clamp((frontAngle + HALF_PI_GT) / PI_GT, 0.0, 1.0);
  let b = clamp((backAngle + HALF_PI_GT) / PI_GT, 0.0, 1.0);
  let lo = min(a, b);
  let hi = max(a, b);
  let startBit = min(u32(floor(lo * 32.0)), 31u);
  let endBit = min(u32(ceil(hi * 32.0)), 32u);
  let bitCount = select(0u, endBit - startBit, endBit > startBit);
  if (bitCount == 0u) { return 0u; }
  if (bitCount >= 32u) { return 0xFFFFFFFFu; }
  return ((1u << bitCount) - 1u) << startBit;
}

fn evalXeGtaoCore(
  px: vec2u,
  uv: vec2f,
  u: XeGtaoUniforms,
  pyrTex: texture_2d<f32>,
  linSamp: sampler
) -> vec4f {
  let c0 = textureSampleLevel(pyrTex, linSamp, uv, 0.0);
  let z0 = c0.a;
  if (z0 >= u.farZ * 0.995 || z0 <= 1e-4) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }

  let p0 = viewPosFromUv(uv, z0, u.projScale);
  let du = vec2f(u.invFullSize.x, 0.0);
  let dv = vec2f(0.0, u.invFullSize.y);
  let zL = textureSampleLevel(pyrTex, linSamp, clamp(uv - du, vec2f(0.001), vec2f(0.999)), 0.0).a;
  let zR = textureSampleLevel(pyrTex, linSamp, clamp(uv + du, vec2f(0.001), vec2f(0.999)), 0.0).a;
  let zU = textureSampleLevel(pyrTex, linSamp, clamp(uv - dv, vec2f(0.001), vec2f(0.999)), 0.0).a;
  let zD = textureSampleLevel(pyrTex, linSamp, clamp(uv + dv, vec2f(0.001), vec2f(0.999)), 0.0).a;

  let dx = select(p0 - viewPosFromUv(uv - du, zL, u.projScale), viewPosFromUv(uv + du, zR, u.projScale) - p0, abs(zR - z0) < abs(zL - z0));
  let dy = select(p0 - viewPosFromUv(uv - dv, zU, u.projScale), viewPosFromUv(uv + dv, zD, u.projScale) - p0, abs(zD - z0) < abs(zU - z0));
  let viewV = normalize(-p0);
  var nrm = normalize(cross(dy, dx));
  if (dot(nrm, viewV) < 0.0) { nrm = -nrm; }

  let rnd = r2Noise(px, u.frameIndex);
  let screenRadius = clamp((u.radius / max(z0, 0.1)) * (u.outSize.y * 0.5 * u.projScale.y), 4.0, 96.0);
  let slices = max(u.sliceCount, 1u);
  let steps = max(u.stepsPerSlice, 1u);
  let computeGi = u.aoOnly == 0u && u.giGain > 0.001;

  var visSum: f32 = 0.0;
  var giAcc = vec3f(0.0);

  for (var sl: u32 = 0u; sl < slices; sl++) {
    let phi = ((f32(sl) + rnd.x) / f32(slices)) * PI_GT;
    let omega = vec2f(cos(phi), sin(phi));
    let dirVec = vec3f(omega.x, -omega.y, 0.0);
    let orthoDir = dirVec - dot(dirVec, viewV) * viewV;
    let sliceN = normalize(cross(orthoDir, viewV));
    let projN = nrm - sliceN * dot(nrm, sliceN);
    let projNLen = max(length(projN), 1e-4);
    let cosN = clamp(dot(projN / projNLen, viewV), -1.0, 1.0);
    let signN = select(-1.0, 1.0, dot(orthoDir, projN) >= 0.0);
    let nAngle = signN * acos(cosN);

    var bitmask: u32 = 0u;
    for (var side: i32 = -1; side <= 1; side += 2) {
      let sideF = f32(side);
      for (var st: u32 = 1u; st <= steps; st++) {
        let t = (f32(st) - 0.5 + 0.5 * rnd.y) / f32(steps);
        let rPx = max(1.5, screenRadius * t * t);
        let tapUv = uv + omega * (sideF * rPx * u.invOutSize);
        if (tapUv.x <= 0.001 || tapUv.x >= 0.999 || tapUv.y <= 0.001 || tapUv.y >= 0.999) {
          continue;
        }
        let mip = clamp(floor(log2(max(rPx, 1.0))) - 1.5, 0.0, 4.0);
        let tap = textureSampleLevel(pyrTex, linSamp, tapUv, mip);
        let zS = tap.a;
        if (zS >= u.farZ * 0.995) { continue; }

        let pFront = viewPosFromUv(tapUv, zS, u.projScale);
        let pBack = viewPosFromUv(tapUv, zS + u.thickness * (1.0 + zS * 0.06), u.projScale);
        let dFront = pFront - p0;
        let dist = length(dFront);
        if (dist <= 1e-4 || dist > u.radius * 2.5) { continue; }

        let dirFront = dFront / dist;
        let dirBack = normalize(pBack - p0);
        let frontAng = sideF * acos(clamp(dot(dirFront, viewV), -1.0, 1.0)) - nAngle;
        let backAng = sideF * acos(clamp(dot(dirBack, viewV), -1.0, 1.0)) - nAngle;
        let bits = sectorMask32(frontAng, backAng);
        let newBits = bits & (~bitmask);
        let added = countOneBits(newBits);
        bitmask |= bits;

        if (computeGi && added > 0u) {
          let cosSurf = max(dot(nrm, dirFront), 0.0);
          // Emitter backface rejection: estimate neighbor depth gradient around tap to reject light leaking from backfaces.
          let tapDz = textureSampleLevel(pyrTex, linSamp, clamp(tapUv + omega * u.invOutSize, vec2f(0.001), vec2f(0.999)), mip).a - zS;
          let emitFacing = clamp(dot(-dirFront, viewV) + select(0.0, -abs(tapDz) * u.backfaceBias, tapDz < -u.thickness), 0.0, 1.0);
          let falloff = clamp(1.0 - (dist / (u.radius * 2.5)), 0.0, 1.0);
          let solidFrac = f32(added) / 32.0;
          let rad = min(max(tap.rgb, vec3f(0.0)), vec3f(12.0));
          giAcc += rad * (solidFrac * cosSurf * emitFacing * falloff * projNLen);
        }
      }
    }
    visSum += 1.0 - f32(countOneBits(bitmask)) / 32.0;
  }

  let ao = clamp(visSum / f32(slices), 0.05, 1.0);
  let gi = giAcc * (u.giGain / f32(slices));
  return vec4f(max(gi, vec3f(0.0)), ao);
}
`;

// Main XeGTAO + SSILVB shader:
// - Compute entry cs_xegtao_ssilvb writes rgba16float storage (gi.rgb, ao)
// - Fragment entry fs_xegtao_ao_only writes r8unorm RENDER_ATTACHMENT (ao-only, ZERO STORAGE_BINDING on r8unorm!)
export const XEGTAO_MAIN_WGSL = `
${XEGTAO_CORE_FN}

@group(0) @binding(0) var<uniform> u_gt: XeGtaoUniforms;
@group(0) @binding(1) var pyramidTex: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var dstSsilvb: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_xegtao_ssilvb(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u_gt.outSize.x);
  let h = u32(u_gt.outSize.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let uv = (vec2f(gid.xy) + 0.5) * u_gt.invOutSize;
  let res = evalXeGtaoCore(gid.xy, uv, u_gt, pyramidTex, linSamp);
  textureStore(dstSsilvb, vec2i(gid.xy), res);
}
`;

// Fragment-only AO shader targeting r8unorm RENDER_ATTACHMENT (100% WebGPU 1.0 legal).
export const XEGTAO_AO_ONLY_FRAG_WGSL = `
${XEGTAO_CORE_FN}

@group(0) @binding(0) var<uniform> u_gt: XeGtaoUniforms;
@group(0) @binding(1) var pyramidTex: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;

struct GtVsOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_xegtao_fs(@builtin(vertex_index) v: u32) -> GtVsOut {
  let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
  return GtVsOut(vec4f(p, 0.0, 1.0), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}

@fragment
fn fs_xegtao_ao_only(i: GtVsOut) -> @location(0) f32 {
  let px = vec2u(max(i.clip.xy, vec2f(0.0)));
  return evalXeGtaoCore(px, i.uv, u_gt, pyramidTex, linSamp).a;
}
`;

// Edge-aware bilateral denoise/upsample (both compute rgba16float and fragment r8unorm).
export const XEGTAO_DENOISE_WGSL = `
struct DenoiseParams {
  dstSize: vec2f,
  invDstSize: vec2f,
  srcInvSize: vec2f,
  depthSigma: f32,
  aoOnly: u32,
};

@group(0) @binding(0) var<uniform> u_dn: DenoiseParams;
@group(0) @binding(1) var rawTex: texture_2d<f32>;
@group(0) @binding(2) var pyramidTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var dstTex: texture_storage_2d<rgba16float, write>;

fn bilateralEval(uv: vec2f) -> vec4f {
  let z0 = textureSampleLevel(pyramidTex, linSamp, uv, 0.0).a;
  let invSig = 1.0 / max(z0 * u_dn.depthSigma, 0.01);
  var acc = vec4f(0.0);
  var wSum: f32 = 0.0;
  for (var oy: i32 = -1; oy <= 1; oy++) {
    for (var ox: i32 = -1; ox <= 1; ox++) {
      let off = vec2f(f32(ox), f32(oy)) * u_dn.srcInvSize * 1.25;
      let su = clamp(uv + off, vec2f(0.001), vec2f(0.999));
      let zS = textureSampleLevel(pyramidTex, linSamp, su, 0.0).a;
      let spatial = select(select(0.5, 0.75, ox == 0 || oy == 0), 1.0, ox == 0 && oy == 0);
      let w = spatial * exp(-abs(zS - z0) * invSig);
      acc += textureSampleLevel(rawTex, linSamp, su, 0.0) * w;
      wSum += w;
    }
  }
  return acc / max(wSum, 1e-4);
}

@compute @workgroup_size(8, 8, 1)
fn cs_xegtao_denoise(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u_dn.dstSize.x);
  let h = u32(u_dn.dstSize.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let uv = (vec2f(gid.xy) + 0.5) * u_dn.invDstSize;
  textureStore(dstTex, vec2i(gid.xy), bilateralEval(uv));
}
`;

export const XEGTAO_DENOISE_AO_FRAG_WGSL = `
struct DenoiseParams {
  dstSize: vec2f,
  invDstSize: vec2f,
  srcInvSize: vec2f,
  depthSigma: f32,
  aoOnly: u32,
};

@group(0) @binding(0) var<uniform> u_dn: DenoiseParams;
@group(0) @binding(1) var rawTex: texture_2d<f32>;
@group(0) @binding(2) var pyramidTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;

struct DnVsOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_xegtao_denoise(@builtin(vertex_index) v: u32) -> DnVsOut {
  let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
  return DnVsOut(vec4f(p, 0.0, 1.0), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}

@fragment
fn fs_xegtao_denoise_ao(i: DnVsOut) -> @location(0) f32 {
  let z0 = textureSampleLevel(pyramidTex, linSamp, i.uv, 0.0).a;
  let invSig = 1.0 / max(z0 * u_dn.depthSigma, 0.01);
  var acc: f32 = 0.0;
  var wSum: f32 = 0.0;
  for (var oy: i32 = -1; oy <= 1; oy++) {
    for (var ox: i32 = -1; ox <= 1; ox++) {
      let off = vec2f(f32(ox), f32(oy)) * u_dn.srcInvSize * 1.25;
      let su = clamp(i.uv + off, vec2f(0.001), vec2f(0.999));
      let zS = textureSampleLevel(pyramidTex, linSamp, su, 0.0).a;
      let spatial = select(select(0.5, 0.75, ox == 0 || oy == 0), 1.0, ox == 0 && oy == 0);
      let w = spatial * exp(-abs(zS - z0) * invSig);
      acc += textureSampleLevel(rawTex, linSamp, su, 0.0).r * w;
      wSum += w;
    }
  }
  return clamp(acc / max(wSum, 1e-4), 0.0, 1.0);
}
`;

const PYRAMID_MIPS = 5;
const STRIDE = 256;

export class XeGtaoPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.aoOnly = Boolean(opts.aoOnly);
    this.halfRes = opts.halfRes !== false;
    this.radius = opts.radius ?? 1.25;
    this.thickness = opts.thickness ?? 0.35;
    this.sliceCount = Math.max(1, (opts.sliceCount ?? 3) | 0);
    this.stepsPerSlice = Math.max(1, (opts.stepsPerSlice ?? 4) | 0);
    this.giGain = opts.giGain ?? (this.aoOnly ? 0.0 : 1.0);
    this.backfaceBias = opts.backfaceBias ?? 0.65;
    this.depthSigma = opts.depthSigma ?? 0.035;
    this.frameIndex = 0;

    this.width = Math.max(16, (opts.width ?? 640) | 0);
    this.height = Math.max(16, (opts.height ?? 360) | 0);
    this.traceW = this.halfRes ? Math.max(8, this.width >> 1) : this.width;
    this.traceH = this.halfRes ? Math.max(8, this.height >> 1) : this.height;
    this.mipCount = PYRAMID_MIPS;

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // Uniform slots: 0..4 = 5 prefilter mips, 5 = main XeGTAO/SSILVB, 6 = denoise.
    this.uniBuf = device.createBuffer({
      size: STRIDE * 7,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniData = new ArrayBuffer(STRIDE * 7);

    const C = GPUShaderStage.COMPUTE;
    const F = GPUShaderStage.FRAGMENT;
    const mkBgl = (vis, entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: vis, ...e })) });
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };

    this.bglPf0 = mkBgl(C, [
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      sto2d,
    ]);
    this.bglMainCs = mkBgl(C, [
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);
    this.bglMainFs = mkBgl(F, [
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
    ]);
    this.bglDnCs = mkBgl(C, [
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);
    this.bglDnFs = mkBgl(F, [
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
    ]);

    const pfMod = device.createShaderModule({ code: XEGTAO_PREFILTER_WGSL });
    const pfLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bglPf0] });
    this.pPf0 = device.createComputePipeline({ layout: pfLayout, compute: { module: pfMod, entryPoint: 'cs_xegtao_prefilter_mip0' } });
    this.pPfDown = device.createComputePipeline({ layout: pfLayout, compute: { module: pfMod, entryPoint: 'cs_xegtao_prefilter_down' } });

    if (this.aoOnly) {
      const mainMod = device.createShaderModule({ code: XEGTAO_AO_ONLY_FRAG_WGSL });
      this.pMainFs = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglMainFs] }),
        vertex: { module: mainMod, entryPoint: 'vs_xegtao_fs' },
        fragment: { module: mainMod, entryPoint: 'fs_xegtao_ao_only', targets: [{ format: 'r8unorm' }] },
        primitive: { topology: 'triangle-list' },
      });
      const dnMod = device.createShaderModule({ code: XEGTAO_DENOISE_AO_FRAG_WGSL });
      this.pDnFs = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglDnFs] }),
        vertex: { module: dnMod, entryPoint: 'vs_xegtao_denoise' },
        fragment: { module: dnMod, entryPoint: 'fs_xegtao_denoise_ao', targets: [{ format: 'r8unorm' }] },
        primitive: { topology: 'triangle-list' },
      });
    } else {
      this.pMainCs = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglMainCs] }),
        compute: { module: device.createShaderModule({ code: XEGTAO_MAIN_WGSL }), entryPoint: 'cs_xegtao_ssilvb' },
      });
      this.pDnCs = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglDnCs] }),
        compute: { module: device.createShaderModule({ code: XEGTAO_DENOISE_WGSL }), entryPoint: 'cs_xegtao_denoise' },
      });
    }

    this.pyramidTex = null;
    this.pyramidView = null;
    this.pyramidMipViews = [];
    this.rawTex = null;
    this.rawView = null;
    this.outputTex = null;
    this.outputView = null;
    this.allocateTargets();
  }

  allocateTargets() {
    const kill = (t) => { try { t?.destroy(); } catch { /* gone with device */ } };
    kill(this.pyramidTex);
    kill(this.rawTex);
    kill(this.outputTex);

    this.pyramidTex = this.device.createTexture({
      size: [this.width, this.height, 1],
      mipLevelCount: PYRAMID_MIPS,
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.pyramidView = this.pyramidTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: PYRAMID_MIPS });
    this.pyramidMipViews = Array.from({ length: PYRAMID_MIPS }, (_, m) => this.pyramidTex.createView({
      dimension: '2d',
      baseMipLevel: m,
      mipLevelCount: 1,
    }));

    if (this.aoOnly) {
      // Strictly WebGPU 1.0 legal: r8unorm uses RENDER_ATTACHMENT | TEXTURE_BINDING ONLY (NO STORAGE_BINDING!).
      const FRAG_ONLY = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      this.rawTex = this.device.createTexture({ size: [this.traceW, this.traceH, 1], format: 'r8unorm', usage: FRAG_ONLY });
      this.outputTex = this.device.createTexture({ size: [this.width, this.height, 1], format: 'r8unorm', usage: FRAG_ONLY });
    } else {
      const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
      this.rawTex = this.device.createTexture({ size: [this.traceW, this.traceH, 1], format: 'rgba16float', usage: STO });
      this.outputTex = this.device.createTexture({ size: [this.width, this.height, 1], format: 'rgba16float', usage: STO });
    }
    this.rawView = this.rawTex.createView({ dimension: '2d' });
    this.outputView = this.outputTex.createView({ dimension: '2d' });
  }

  resize(width, height) {
    const w = Math.max(16, width | 0);
    const h = Math.max(16, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.traceW = this.halfRes ? Math.max(8, w >> 1) : w;
    this.traceH = this.halfRes ? Math.max(8, h >> 1) : h;
    this.allocateTargets();
  }

  execute(encoder, inputs) {
    if (this.disposed) return null;
    const nearZ = inputs.near ?? 0.1;
    const farZ = inputs.far ?? 1000.0;
    const fovY = inputs.fovY ?? (Math.PI / 3);
    const projY = inputs.projScaleY ?? (1.0 / Math.tan(fovY * 0.5));
    const projX = inputs.projScaleX ?? (projY / Math.max(this.width / this.height, 0.1));
    const frame = inputs.frameIndex ?? this.frameIndex++;

    for (let m = 0; m < PYRAMID_MIPS; m++) {
      const u32 = new Uint32Array(this.uniData, m * STRIDE, 8);
      const f32 = new Float32Array(this.uniData, m * STRIDE, 8);
      const sw = m === 0 ? this.width : Math.max(1, this.width >> (m - 1));
      const sh = m === 0 ? this.height : Math.max(1, this.height >> (m - 1));
      const dw = Math.max(1, this.width >> m);
      const dh = Math.max(1, this.height >> m);
      u32[0] = sw; u32[1] = sh; u32[2] = dw; u32[3] = dh;
      f32[4] = nearZ; f32[5] = farZ; u32[6] = m; u32[7] = 0;
    }

    const mf = new Float32Array(this.uniData, 5 * STRIDE, 20);
    const mu = new Uint32Array(this.uniData, 5 * STRIDE, 20);
    mf[0] = this.traceW; mf[1] = this.traceH;
    mf[2] = 1.0 / this.traceW; mf[3] = 1.0 / this.traceH;
    mf[4] = this.width; mf[5] = this.height;
    mf[6] = 1.0 / this.width; mf[7] = 1.0 / this.height;
    mf[8] = projX; mf[9] = projY;
    mf[10] = nearZ; mf[11] = farZ;
    mf[12] = inputs.radius ?? this.radius;
    mf[13] = inputs.thickness ?? this.thickness;
    mu[14] = this.sliceCount;
    mu[15] = this.stepsPerSlice;
    mu[16] = frame >>> 0;
    mu[17] = this.aoOnly ? 1 : 0;
    mf[18] = this.aoOnly ? 0.0 : (inputs.giGain ?? this.giGain);
    mf[19] = this.backfaceBias;

    const df = new Float32Array(this.uniData, 6 * STRIDE, 8);
    const du = new Uint32Array(this.uniData, 6 * STRIDE, 8);
    df[0] = this.width; df[1] = this.height;
    df[2] = 1.0 / this.width; df[3] = 1.0 / this.height;
    df[4] = 1.0 / this.traceW; df[5] = 1.0 / this.traceH;
    df[6] = this.depthSigma;
    du[7] = this.aoOnly ? 1 : 0;

    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    // 1. Build 5-level linear depth + HDR color MIP pyramid.
    const tsW = inputs.tsWrites;
    const pfTs = this.aoOnly ? tsW?.prefilter : (tsW?.main ?? tsW?.prefilter);
    const pfPass = encoder.beginComputePass(pfTs ? { label: 'xegtao-prefilter', ...pfTs } : undefined);
    pfPass.setPipeline(this.pPf0);
    pfPass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglPf0,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 32 } },
        { binding: 1, resource: inputs.depthView },
        { binding: 2, resource: inputs.colorView },
        { binding: 3, resource: this.pyramidMipViews[0] },
      ],
    }));
    pfPass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);

    pfPass.setPipeline(this.pPfDown);
    for (let m = 1; m < PYRAMID_MIPS; m++) {
      const dw = Math.max(1, this.width >> m);
      const dh = Math.max(1, this.height >> m);
      pfPass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglPf0,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: m * STRIDE, size: 32 } },
          { binding: 1, resource: inputs.depthView },
          { binding: 2, resource: this.pyramidMipViews[m - 1] },
          { binding: 3, resource: this.pyramidMipViews[m] },
        ],
      }));
      pfPass.dispatchWorkgroups(Math.ceil(dw / 8), Math.ceil(dh / 8), 1);
    }

    if (this.aoOnly) {
      pfPass.end();
      // 2a. AO-only fragment pass targeting r8unorm RENDER_ATTACHMENT.
      const rp1 = encoder.beginRenderPass({
        ...(tsW?.main ? { label: 'xegtao-main', ...tsW.main } : {}),
        colorAttachments: [{ view: this.rawView, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      });
      rp1.setPipeline(this.pMainFs);
      rp1.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglMainFs,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: 5 * STRIDE, size: 80 } },
          { binding: 1, resource: this.pyramidView },
          { binding: 2, resource: this.sampler },
        ],
      }));
      rp1.draw(3);
      rp1.end();

      // 3a. Bilateral denoise + upsample fragment pass targeting r8unorm RENDER_ATTACHMENT.
      const rp2 = encoder.beginRenderPass({
        ...(tsW?.denoise ? { label: 'xegtao-denoise', ...tsW.denoise } : {}),
        colorAttachments: [{ view: this.outputView, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      });
      rp2.setPipeline(this.pDnFs);
      rp2.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglDnFs,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: 6 * STRIDE, size: 32 } },
          { binding: 1, resource: this.rawView },
          { binding: 2, resource: this.pyramidView },
          { binding: 3, resource: this.sampler },
        ],
      }));
      rp2.draw(3);
      rp2.end();
    } else {
      // 2b. Compute SSILVB + XeGTAO pass writing rgba16float storage.
      pfPass.setPipeline(this.pMainCs);
      pfPass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglMainCs,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: 5 * STRIDE, size: 80 } },
          { binding: 1, resource: this.pyramidView },
          { binding: 2, resource: this.sampler },
          { binding: 3, resource: this.rawView },
        ],
      }));
      pfPass.dispatchWorkgroups(Math.ceil(this.traceW / 8), Math.ceil(this.traceH / 8), 1);

      // 3b. Compute bilateral denoise + upsample pass writing rgba16float storage.
      pfPass.setPipeline(this.pDnCs);
      pfPass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglDnCs,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: 6 * STRIDE, size: 32 } },
          { binding: 1, resource: this.rawView },
          { binding: 2, resource: this.pyramidView },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: this.outputView },
        ],
      }));
      pfPass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
      pfPass.end();
    }

    return {
      outputView: this.outputView,
      pyramidView: this.pyramidView,
      format: this.aoOnly ? 'r8unorm' : 'rgba16float',
      aoOnly: this.aoOnly,
      mipCount: PYRAMID_MIPS,
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.pyramidTex, this.rawTex, this.outputTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}
