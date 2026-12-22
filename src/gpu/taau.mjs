// @gelatin/engine/gpu/taau — Unified Analytic FSR 3.1-Class TAAU + SGSR2 Mobile Variant
// Strictly WebGPU 1.0 legal: rgba16float storage outputs; rg16float motion & r8unorm reactive are read-only / fragment render targets.

const SCALE_PRESETS = /* @__PURE__ */ Object.freeze({
  native: 1.0,
  ultraQuality: 0.77,
  'ultra-quality': 0.77,
  quality: 0.67,
  balanced: 0.59,
  performance: 0.5,
  mobile: 0.6,
});

/** Compute internal render scale factor in [0.5, 1.0] for TAAU/SGSR2 presets. */
export function computeTaauScale(preset = 'quality') {
  if (typeof preset === 'number' && Number.isFinite(preset)) {
    return Math.max(0.5, Math.min(1.0, preset));
  }
  const key = String(preset ?? 'quality');
  return SCALE_PRESETS[key] ?? SCALE_PRESETS[key.toLowerCase()] ?? SCALE_PRESETS.quality;
}

function halton(index, base) {
  let f = 1.0;
  let r = 0.0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

/**
 * FSR 3.1-style Halton(2,3) subpixel jitter scaled by upscaling ratio.
 * Returns render-pixel offsets in [-0.5, 0.5] and WebGPU NDC offsets (Y-up).
 */
export function haltonJitter(frame, renderW, renderH, displayW = renderW, displayH = renderH) {
  const rw = Math.max(1, renderW | 0);
  const rh = Math.max(1, renderH | 0);
  const dw = Math.max(rw, displayW | 0);
  const dh = Math.max(rh, displayH | 0);
  const ratio = (dw / rw) * (dh / rh);
  const phaseCount = Math.max(8, Math.min(64, Math.ceil(8 * ratio)));
  const idx = ((frame | 0) % phaseCount + phaseCount) % phaseCount;
  const x = halton(idx + 1, 2) - 0.5;
  const y = halton(idx + 1, 3) - 0.5;
  return {
    x,
    y,
    ndcX: (2.0 * x) / rw,
    ndcY: (-2.0 * y) / rh,
    phaseIndex: idx,
    phaseCount,
  };
}

// FSR 3.1-class Analytic TAAU compute shader:
// - 3x3 reversed-Z closest-depth motion dilation (reads rg16float motion texture read-only)
// - Depth-disocclusion rejection + r8unorm reactive mask read-only attenuation
// - Lanczos2 current-frame upsampling + 5-tap Catmull-Rom bicubic history sampling
// - Salvi YCoCg variance + exact ray-AABB history clipping in Karis-luma tonemapped space
export const TAAU_WGSL = `
struct TaauUniforms {
  renderSize: vec2f,
  invRenderSize: vec2f,
  displaySize: vec2f,
  invDisplaySize: vec2f,
  jitterNdc: vec2f,
  prevJitterNdc: vec2f,
  nearFar: vec2f,
  reactiveScale: f32,
  disocclusionThresh: f32,
  blendMin: f32,
  blendMax: f32,
  sharpness: f32,
  flags: u32,
};

@group(0) @binding(0) var<uniform> u_taau: TaauUniforms;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var historyTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var prevDepthTex: texture_depth_2d;
@group(0) @binding(5) var motionTex: texture_2d<f32>;
@group(0) @binding(6) var reactiveTex: texture_2d<f32>;
@group(0) @binding(7) var linSamp: sampler;
@group(0) @binding(8) var dstTex: texture_storage_2d<rgba16float, write>;

const PI_T: f32 = 3.14159265;

fn rzLinearize(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}

fn lumaRgb(c: vec3f) -> f32 {
  return dot(max(c, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
}

fn karisMap(c: vec3f) -> vec3f {
  let k = max(c, vec3f(0.0));
  return k / (1.0 + lumaRgb(k));
}

fn karisUnmap(c: vec3f) -> vec3f {
  let k = max(c, vec3f(0.0));
  return k / max(1.0 - lumaRgb(k), 0.004);
}

fn toYCoCg(c: vec3f) -> vec3f {
  return vec3f(
    0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
    0.5 * c.r - 0.5 * c.b,
    -0.25 * c.r + 0.5 * c.g - 0.25 * c.b
  );
}

fn fromYCoCg(y: vec3f) -> vec3f {
  return max(vec3f(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z), vec3f(0.0));
}

fn lanczos2(x: f32) -> f32 {
  let ax = abs(x);
  if (ax < 1e-4) { return 1.0; }
  if (ax >= 2.0) { return 0.0; }
  let px = PI_T * ax;
  return (sin(px) / px) * (sin(px * 0.5) / (px * 0.5));
}

fn clipRayAabb(aabbMin: vec3f, aabbMax: vec3f, center: vec3f, hist: vec3f) -> vec3f {
  let cClip = clamp(center, aabbMin, aabbMax);
  let eClip = max((aabbMax - aabbMin) * 0.5, vec3f(1e-5));
  let vClip = hist - cClip;
  let vUnit = vClip / eClip;
  let aUnit = abs(vUnit);
  let maUnit = max(aUnit.x, max(aUnit.y, aUnit.z));
  if (maUnit > 1.0) {
    return cClip + vClip / maUnit;
  }
  return hist;
}

fn fetchCatmullRomHist(uv: vec2f, sz: vec2f, invSz: vec2f) -> vec3f {
  let sp = uv * sz;
  let tc = floor(sp - 0.5) + 0.5;
  let f = sp - tc;
  let f2 = f * f;
  let f3 = f2 * f;
  let w0 = f2 - 0.5 * (f3 + f);
  let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  let w3 = 0.5 * (f3 - f2);
  let w2 = 1.0 - w0 - w1 - w3;
  let w12 = w1 + w2;
  let t0 = clamp((tc - 1.0) * invSz, vec2f(0.0005), vec2f(0.9995));
  let t3 = clamp((tc + 2.0) * invSz, vec2f(0.0005), vec2f(0.9995));
  let t12 = clamp((tc + w2 / max(w12, vec2f(1e-5))) * invSz, vec2f(0.0005), vec2f(0.9995));
  var acc = vec3f(0.0);
  acc += max(textureSampleLevel(historyTex, linSamp, vec2f(t12.x, t0.y), 0.0).rgb, vec3f(0.0)) * (w12.x * w0.y);
  acc += max(textureSampleLevel(historyTex, linSamp, vec2f(t0.x, t12.y), 0.0).rgb, vec3f(0.0)) * (w0.x * w12.y);
  acc += max(textureSampleLevel(historyTex, linSamp, vec2f(t12.x, t12.y), 0.0).rgb, vec3f(0.0)) * (w12.x * w12.y);
  acc += max(textureSampleLevel(historyTex, linSamp, vec2f(t3.x, t12.y), 0.0).rgb, vec3f(0.0)) * (w3.x * w12.y);
  acc += max(textureSampleLevel(historyTex, linSamp, vec2f(t12.x, t3.y), 0.0).rgb, vec3f(0.0)) * (w12.x * w3.y);
  let wNorm = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(acc / max(wNorm, 1e-4), vec3f(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_taau_resolve(@builtin(global_invocation_id) gid: vec3u) {
  let dw = u32(u_taau.displaySize.x);
  let dh = u32(u_taau.displaySize.y);
  if (gid.x >= dw || gid.y >= dh) { return; }

  let dispUv = (vec2f(gid.xy) + 0.5) * u_taau.invDisplaySize;
  let maxLow = vec2i(u_taau.renderSize) - vec2i(1);
  let jitterPx = vec2f(u_taau.jitterNdc.x * 0.5, -u_taau.jitterNdc.y * 0.5) * u_taau.renderSize;
  let lowPos = dispUv * u_taau.renderSize + jitterPx;
  let lowCoord = clamp(vec2i(floor(lowPos)), vec2i(0), maxLow);

  // 3x3 nearest-depth dilation (reversed-Z: max depth is closest surface) + Lanczos2 upsample + YCoCg moments.
  var bestD: f32 = 0.0;
  var bestCoord = lowCoord;
  var lancAcc = vec3f(0.0);
  var lancW: f32 = 0.0;
  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  var nbMin = vec3f(1e9);
  var nbMax = vec3f(-1e9);

  for (var oy: i32 = -1; oy <= 1; oy++) {
    for (var ox: i32 = -1; ox <= 1; ox++) {
      let q = clamp(lowCoord + vec2i(ox, oy), vec2i(0), maxLow);
      let dQ = textureLoad(depthTex, q, 0);
      if (dQ > bestD) {
        bestD = dQ;
        bestCoord = q;
      }
      let cRaw = max(textureLoad(colorTex, q, 0).rgb, vec3f(0.0));
      let mapped = karisMap(cRaw);
      let yc = toYCoCg(mapped);
      m1 += yc;
      m2 += yc * yc;
      nbMin = min(nbMin, yc);
      nbMax = max(nbMax, yc);

      let delta = (vec2f(q) + 0.5) - lowPos;
      let lw = lanczos2(delta.x) * lanczos2(delta.y);
      let kWeight = max(lw, 0.0) / (1.0 + lumaRgb(cRaw));
      lancAcc += cRaw * kWeight;
      lancW += kWeight;
    }
  }

  let centerCol = max(textureLoad(colorTex, lowCoord, 0).rgb, vec3f(0.0));
  let upsampled = select(centerCol, max(lancAcc / max(lancW, 1e-5), vec3f(0.0)), lancW > 1e-5);
  let upsampledAlpha = textureLoad(colorTex, lowCoord, 0).a;

  if ((u_taau.flags & 1u) != 0u) {
    textureStore(dstTex, vec2i(gid.xy), vec4f(upsampled, upsampledAlpha));
    return;
  }

  let mv = textureLoad(motionTex, bestCoord, 0).xy;
  let prevUv = dispUv + mv;
  if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
    textureStore(dstTex, vec2i(gid.xy), vec4f(upsampled, upsampledAlpha));
    return;
  }

  // Depth-disocclusion check in linear depth space (skipped on frame 0 / reset / absent prevDepth via flags bit 1).
  var disocc = 0.0;
  if ((u_taau.flags & 2u) != 0u) {
    let prevLowCoord = clamp(vec2i(prevUv * u_taau.renderSize), vec2i(0), maxLow);
    let prevD = textureLoad(prevDepthTex, prevLowCoord, 0);
    let curLin = rzLinearize(max(bestD, 1e-6), u_taau.nearFar.x, u_taau.nearFar.y);
    let prevLin = rzLinearize(max(prevD, 1e-6), u_taau.nearFar.x, u_taau.nearFar.y);
    let relDepthErr = abs(curLin - prevLin) / max(min(curLin, prevLin), 0.05);
    disocc = smoothstep(u_taau.disocclusionThresh, u_taau.disocclusionThresh * 2.5, relDepthErr);
  }

  // Reactive mask (r8unorm read-only) boosts current-frame weight on water, glass, particles, toon bands.
  let reactive = clamp(textureSampleLevel(reactiveTex, linSamp, dispUv, 0.0).r * u_taau.reactiveScale, 0.0, 1.0);

  let histRaw = fetchCatmullRomHist(prevUv, u_taau.displaySize, u_taau.invDisplaySize);
  let histYc = toYCoCg(karisMap(histRaw));

  let meanYc = m1 * (1.0 / 9.0);
  let stdYc = sqrt(max(m2 * (1.0 / 9.0) - meanYc * meanYc, vec3f(0.0)));
  let gamma = mix(1.35, 0.75, max(reactive, disocc));
  let aabbMin = max(nbMin, meanYc - stdYc * gamma);
  let aabbMax = min(nbMax, meanYc + stdYc * gamma);
  let clippedHistYc = clipRayAabb(aabbMin, aabbMax, meanYc, histYc);

  let curYc = toYCoCg(karisMap(upsampled));
  let motionMag = length(mv * u_taau.displaySize);
  let velFactor = clamp(motionMag * 0.08, 0.0, 0.35);
  let prevDispPx = clamp(vec2i(prevUv * u_taau.displaySize), vec2i(0), max(vec2i(i32(dw) - 1, i32(dh) - 1), vec2i(0)));
  let histA = textureLoad(historyTex, prevDispPx, 0).a;
  let curStrand = upsampledAlpha >= 31.5;
  let histStrand = histA >= 32.5;
  let strandHold = (curStrand || histStrand) && motionMag < 1.5;
  let blendFactor = clamp(max(u_taau.blendMin + velFactor, max(disocc * 0.85, reactive * 0.9)), u_taau.blendMin, u_taau.blendMax);
  let resolvedYc = mix(clippedHistYc, curYc, blendFactor);
  let strandBlend = clamp(u_taau.blendMin + velFactor, 0.06, 0.12);
  let histBil = max(textureSampleLevel(historyTex, linSamp, prevUv, 0.0).rgb, vec3f(0.0));
  let resolvedRgb = select(karisUnmap(fromYCoCg(resolvedYc)), mix(histBil, centerCol, strandBlend), strandHold);
  let outAlpha = select(select(upsampledAlpha, histA - 1.0, histStrand && motionMag < 1.5), 160.0, curStrand);

  textureStore(dstTex, vec2i(gid.xy), vec4f(max(resolvedRgb, vec3f(0.0)), outAlpha));
}
`;

// AMD FidelityFX RCAS (Robust Contrast Adaptive Sharpening) compute shader.
export const RCAS_WGSL = `
struct RcasUniforms {
  displaySize: vec2f,
  invDisplaySize: vec2f,
  sharpness: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> u_rcas: RcasUniforms;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;

fn rcasLuma(c: vec3f) -> f32 {
  return dot(max(c, vec3f(0.0)), vec3f(0.25, 0.5, 0.25));
}

@compute @workgroup_size(8, 8, 1)
fn cs_rcas(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u_rcas.displaySize.x);
  let h = u32(u_rcas.displaySize.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let mx = vec2i(i32(w) - 1, i32(h) - 1);
  let p = vec2i(gid.xy);
  let eRaw = textureLoad(srcTex, p, 0);
  let e = max(eRaw.rgb, vec3f(0.0));
  if (u_rcas.sharpness <= 0.001) {
    textureStore(dstTex, p, vec4f(e, eRaw.a));
    return;
  }

  let b = max(textureLoad(srcTex, clamp(p + vec2i(0, -1), vec2i(0), mx), 0).rgb, vec3f(0.0));
  let d = max(textureLoad(srcTex, clamp(p + vec2i(-1, 0), vec2i(0), mx), 0).rgb, vec3f(0.0));
  let f = max(textureLoad(srcTex, clamp(p + vec2i(1, 0), vec2i(0), mx), 0).rgb, vec3f(0.0));
  let hc = max(textureLoad(srcTex, clamp(p + vec2i(0, 1), vec2i(0), mx), 0).rgb, vec3f(0.0));

  let lb = rcasLuma(b);
  let ld = rcasLuma(d);
  let le = rcasLuma(e);
  let lf = rcasLuma(f);
  let lh = rcasLuma(hc);

  let mn4 = min(min(lb, ld), min(lf, lh));
  let mx4 = max(max(lb, ld), max(lf, lh));
  let hitMin = mn4 / max(4.0 * mx4, 1e-4);
  let hitMax = (1.0 - mx4) / min(4.0 * mn4 - 4.0, -1e-4);
  let lobe = max(-hitMin, hitMax);
  let limit = 0.25 - 1.0 / 16.0;
  let sharpWeight = clamp(u_rcas.sharpness, 0.0, 1.0) * clamp(lobe, -limit, 0.0);

  let num = (b + d + f + hc) * sharpWeight + e;
  let den = 4.0 * sharpWeight + 1.0;
  let mnRgb = min(e, min(min(b, d), min(f, hc)));
  let mxRgb = max(e, max(max(b, d), max(f, hc)));
  let sharpened = clamp(num / max(den, 1e-4), mnRgb, mxRgb);
  textureStore(dstTex, p, vec4f(max(sharpened, vec3f(0.0)), eRaw.a));
}
`;

// Qualcomm SGSR2-class lean 2-pass mobile TBDR upscaler:
// Pass 1 (cs_sgsr2_convert): packs dilated motion + depth disocclusion + reactive confidence into render-res rgba16float.
// Pass 2 (cs_sgsr2_upscale): edge-directed bilinear/4-tap upscale + clipped history blend + integrated light sharpen.
export const SGSR2_WGSL = `
struct SgsrUniforms {
  renderSize: vec2f,
  invRenderSize: vec2f,
  displaySize: vec2f,
  invDisplaySize: vec2f,
  jitterNdc: vec2f,
  prevJitterNdc: vec2f,
  nearFar: vec2f,
  reactiveScale: f32,
  disocclusionThresh: f32,
  blendMin: f32,
  blendMax: f32,
  sharpness: f32,
  flags: u32,
};

@group(0) @binding(0) var<uniform> u_sg: SgsrUniforms;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var prevDepthTex: texture_depth_2d;
@group(0) @binding(4) var motionTex: texture_2d<f32>;
@group(0) @binding(5) var reactiveTex: texture_2d<f32>;
@group(0) @binding(6) var linSamp: sampler;
@group(0) @binding(7) var convertDst: texture_storage_2d<rgba16float, write>;

fn sgLinZ(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn cs_sgsr2_convert(@builtin(global_invocation_id) gid: vec3u) {
  let rw = u32(u_sg.renderSize.x);
  let rh = u32(u_sg.renderSize.y);
  if (gid.x >= rw || gid.y >= rh) { return; }

  let mx = vec2i(i32(rw) - 1, i32(rh) - 1);
  let p = vec2i(gid.xy);
  let dC = textureLoad(depthTex, p, 0);
  let dL = textureLoad(depthTex, clamp(p + vec2i(-1, 0), vec2i(0), mx), 0);
  let dR = textureLoad(depthTex, clamp(p + vec2i(1, 0), vec2i(0), mx), 0);
  let dU = textureLoad(depthTex, clamp(p + vec2i(0, -1), vec2i(0), mx), 0);
  let dD = textureLoad(depthTex, clamp(p + vec2i(0, 1), vec2i(0), mx), 0);

  var bestD = dC;
  var bestP = p;
  if (dL > bestD) { bestD = dL; bestP = clamp(p + vec2i(-1, 0), vec2i(0), mx); }
  if (dR > bestD) { bestD = dR; bestP = clamp(p + vec2i(1, 0), vec2i(0), mx); }
  if (dU > bestD) { bestD = dU; bestP = clamp(p + vec2i(0, -1), vec2i(0), mx); }
  if (dD > bestD) { bestD = dD; bestP = clamp(p + vec2i(0, 1), vec2i(0), mx); }

  let mv = textureLoad(motionTex, bestP, 0).xy;
  let uv = (vec2f(gid.xy) + 0.5) * u_sg.invRenderSize;
  var disocc = 0.0;
  if ((u_sg.flags & 2u) != 0u) {
    let prevCoord = clamp(vec2i((uv + mv) * u_sg.renderSize), vec2i(0), mx);
    let prevD = textureLoad(prevDepthTex, prevCoord, 0);
    let zCur = sgLinZ(max(bestD, 1e-6), u_sg.nearFar.x, u_sg.nearFar.y);
    let zPrev = sgLinZ(max(prevD, 1e-6), u_sg.nearFar.x, u_sg.nearFar.y);
    disocc = smoothstep(u_sg.disocclusionThresh, u_sg.disocclusionThresh * 2.5, abs(zCur - zPrev) / max(min(zCur, zPrev), 0.05));
  }
  let react = clamp(textureSampleLevel(reactiveTex, linSamp, uv, 0.0).r * u_sg.reactiveScale, 0.0, 1.0);
  let colLum = dot(max(textureLoad(colorTex, p, 0).rgb, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
  textureStore(convertDst, p, vec4f(mv.x, mv.y, max(disocc, react), colLum));
}
`;

export const SGSR2_UPSCALE_WGSL = `
struct SgsrUniforms {
  renderSize: vec2f,
  invRenderSize: vec2f,
  displaySize: vec2f,
  invDisplaySize: vec2f,
  jitterNdc: vec2f,
  prevJitterNdc: vec2f,
  nearFar: vec2f,
  reactiveScale: f32,
  disocclusionThresh: f32,
  blendMin: f32,
  blendMax: f32,
  sharpness: f32,
  flags: u32,
};

@group(0) @binding(0) var<uniform> u_sg: SgsrUniforms;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var convertTex: texture_2d<f32>;
@group(0) @binding(3) var historyTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var dstTex: texture_storage_2d<rgba16float, write>;

fn sgLuma(c: vec3f) -> f32 {
  return dot(max(c, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn cs_sgsr2_upscale(@builtin(global_invocation_id) gid: vec3u) {
  let dw = u32(u_sg.displaySize.x);
  let dh = u32(u_sg.displaySize.y);
  if (gid.x >= dw || gid.y >= dh) { return; }

  let dispUv = (vec2f(gid.xy) + 0.5) * u_sg.invDisplaySize;
  let colDim = max(vec2f(textureDimensions(colorTex)), vec2f(1.0));
  let convDim = max(vec2f(textureDimensions(convertTex)), vec2f(1.0));
  let colScale = min(u_sg.renderSize / colDim, vec2f(1.0));
  let convScale = min(u_sg.renderSize / convDim, vec2f(1.0));
  let colStep = 1.0 / colDim;
  let colMax = max(colScale - colStep * 0.5, vec2f(0.0));
  let colUv = min(dispUv * colScale, colMax);
  let convUv = min(dispUv * convScale, max(convScale - 0.5 / convDim, vec2f(0.0)));
  let lowPx = clamp(vec2i(dispUv * u_sg.renderSize), vec2i(0), max(vec2i(u_sg.renderSize) - vec2i(1), vec2i(0)));
  let c0Full = textureLoad(colorTex, lowPx, 0);
  let c0 = max(textureSampleLevel(colorTex, linSamp, colUv, 0.0).rgb, vec3f(0.0));
  let cL = max(textureSampleLevel(colorTex, linSamp, clamp(colUv + vec2f(-colStep.x, 0.0), vec2f(0.0), colMax), 0.0).rgb, vec3f(0.0));
  let cR = max(textureSampleLevel(colorTex, linSamp, clamp(colUv + vec2f(colStep.x, 0.0), vec2f(0.0), colMax), 0.0).rgb, vec3f(0.0));
  let cU = max(textureSampleLevel(colorTex, linSamp, clamp(colUv + vec2f(0.0, -colStep.y), vec2f(0.0), colMax), 0.0).rgb, vec3f(0.0));
  let cD = max(textureSampleLevel(colorTex, linSamp, clamp(colUv + vec2f(0.0, colStep.y), vec2f(0.0), colMax), 0.0).rgb, vec3f(0.0));

  let mn = min(c0, min(min(cL, cR), min(cU, cD)));
  let mx = max(c0, max(max(cL, cR), max(cU, cD)));
  let detail = c0 - (cL + cR + cU + cD) * 0.25;
  let sharpenedCur = clamp(c0 + detail * (u_sg.sharpness * 0.65), mn, mx);

  if ((u_sg.flags & 1u) != 0u) {
    textureStore(dstTex, vec2i(gid.xy), vec4f(sharpenedCur, c0Full.a));
    return;
  }

  let packed = textureSampleLevel(convertTex, linSamp, convUv, 0.0);
  let prevUv = dispUv + packed.xy;
  if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
    textureStore(dstTex, vec2i(gid.xy), vec4f(sharpenedCur, c0Full.a));
    return;
  }

  let prevPx = clamp(vec2i(prevUv * u_sg.displaySize), vec2i(0), max(vec2i(i32(dw) - 1, i32(dh) - 1), vec2i(0)));
  let histA = textureLoad(historyTex, prevPx, 0).a;
  let curStrand = c0Full.a >= 31.5;
  let histStrand = histA >= 32.5;
  let sgMove = length(packed.xy * u_sg.displaySize);
  let strandHold = (curStrand || histStrand) && sgMove < 1.5;
  let hist = max(textureSampleLevel(historyTex, linSamp, prevUv, 0.0).rgb, vec3f(0.0));
  let clippedHist = clamp(hist, mn, mx);
  let alpha = clamp(max(u_sg.blendMin, packed.z * 0.9), u_sg.blendMin, u_sg.blendMax);
  let res = select(mix(clippedHist, sharpenedCur, alpha), mix(hist, max(c0Full.rgb, vec3f(0.0)), clamp(u_sg.blendMin, 0.06, 0.16)), strandHold);
  let clampedLum = min(sgLuma(res), 64.0);
  let lumScale = select(1.0, clampedLum / max(sgLuma(res), 1e-4), sgLuma(res) > 64.0);
  let outA = select(select(c0Full.a, histA - 1.0, histStrand && sgMove < 1.5), 160.0, curStrand);
  textureStore(dstTex, vec2i(gid.xy), vec4f(max(res * lumScale, vec3f(0.0)), outA));
}
`;

const UNIFORM_STRIDE = 256;

export class TaauUpscaler {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.isMobileTbdr = Boolean(opts.isMobileTbdr);
    this.mode = opts.mode ?? (this.isMobileTbdr ? 'sgsr2' : 'taau');
    this.preset = opts.preset ?? (this.isMobileTbdr ? 'mobile' : 'quality');
    this.scale = computeTaauScale(this.preset);
    this.sharpness = opts.sharpness ?? 0.25;
    this.reactiveScale = opts.reactiveScale ?? 1.0;
    this.disocclusionThreshold = opts.disocclusionThreshold ?? 0.1;
    this.blendMin = opts.blendMin ?? 0.06;
    this.blendMax = opts.blendMax ?? 0.92;
    this.historyIndex = 0;
    this.hasHistory = false;
    this.frameIndex = 0;

    this.displayWidth = Math.max(1, (opts.displayWidth ?? 1280) | 0);
    this.displayHeight = Math.max(1, (opts.displayHeight ?? 720) | 0);
    this.renderWidth = Math.max(1, Math.round(this.displayWidth * this.scale));
    this.renderHeight = Math.max(1, Math.round(this.displayHeight * this.scale));

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // Uniform buffer: slot 0 = TAAU/SGSR2 params (80 B), slot 1 = RCAS params (32 B).
    this.uniBuf = device.createBuffer({
      size: UNIFORM_STRIDE * 2,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniScratch = new ArrayBuffer(UNIFORM_STRIDE * 2);

    // WebGPU 1.0 legal fallback textures: ZERO STORAGE_BINDING on rg16float / r8unorm!
    const RO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT;
    this.fallbackMotionTex = device.createTexture({ size: [1, 1, 1], format: 'rg16float', usage: RO });
    this.fallbackMotionView = this.fallbackMotionTex.createView({ dimension: '2d' });
    device.queue.writeTexture({ texture: this.fallbackMotionTex }, new Uint16Array([0, 0]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);

    this.fallbackReactiveTex = device.createTexture({ size: [1, 1, 1], format: 'r8unorm', usage: RO });
    this.fallbackReactiveView = this.fallbackReactiveTex.createView({ dimension: '2d' });
    device.queue.writeTexture({ texture: this.fallbackReactiveTex }, new Uint8Array([0]), { bytesPerRow: 1, rowsPerImage: 1 }, [1, 1, 1]);

    this.fallbackDepthTex = device.createTexture({
      size: [1, 1, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.fallbackDepthView = this.fallbackDepthTex.createView({ dimension: '2d' });

    const C = GPUShaderStage.COMPUTE;
    const mkBgl = (entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })) });
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };

    this.bglTaau = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);
    this.bglRcas = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      sto2d,
    ]);
    this.bglSgsrConvert = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);
    this.bglSgsrUpscale = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { sampler: { type: 'filtering' } },
      sto2d,
    ]);

    const mkPipe = (bgl, code, entryPoint) => device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint },
    });
    this.pTaau = mkPipe(this.bglTaau, TAAU_WGSL, 'cs_taau_resolve');
    this.pRcas = mkPipe(this.bglRcas, RCAS_WGSL, 'cs_rcas');
    this.pSgsrConvert = mkPipe(this.bglSgsrConvert, SGSR2_WGSL, 'cs_sgsr2_convert');
    this.pSgsrUpscale = mkPipe(this.bglSgsrUpscale, SGSR2_UPSCALE_WGSL, 'cs_sgsr2_upscale');

    this.histTex = [null, null];
    this.histView = [null, null];
    this.rcasTex = null;
    this.rcasView = null;
    this.convertTex = null;
    this.convertView = null;
    this.prevDepthTex = null;
    this.prevDepthView = null;
    this.hasPrevDepth = false;
    this._prevDepthRw = 0;
    this._prevDepthRh = 0;
    this.allocateTargets();
  }

  allocateTargets() {
    const kill = (t) => { try { t?.destroy(); } catch { /* gone with device */ } };
    kill(this.histTex[0]);
    kill(this.histTex[1]);
    kill(this.rcasTex);
    kill(this.convertTex);
    kill(this.prevDepthTex);

    const USAGE = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC;
    for (let i = 0; i < 2; i++) {
      this.histTex[i] = this.device.createTexture({
        size: [this.displayWidth, this.displayHeight, 1],
        format: 'rgba16float',
        usage: USAGE,
      });
      this.histView[i] = this.histTex[i].createView({ dimension: '2d' });
    }
    this.rcasTex = this.device.createTexture({
      size: [this.displayWidth, this.displayHeight, 1],
      format: 'rgba16float',
      usage: USAGE,
    });
    this.rcasView = this.rcasTex.createView({ dimension: '2d' });

    this.convertTex = this.device.createTexture({
      size: [this.displayWidth, this.displayHeight, 1],
      format: 'rgba16float',
      usage: USAGE,
    });
    this.convertView = this.convertTex.createView({ dimension: '2d' });

    this.prevDepthTex = this.device.createTexture({
      label: 'taau-prev-depth',
      size: [this.displayWidth, this.displayHeight, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.prevDepthView = this.prevDepthTex.createView({ dimension: '2d' });
    this.hasHistory = false;
    this.hasPrevDepth = false;
    this._prevDepthRw = 0;
    this._prevDepthRh = 0;
  }

  getRenderSize() {
    return { width: this.renderWidth, height: this.renderHeight, scale: this.scale };
  }

  getDisplaySize() {
    return { width: this.displayWidth, height: this.displayHeight };
  }

  getJitter(frame = this.frameIndex, renderW = this.renderWidth, renderH = this.renderHeight) {
    return haltonJitter(frame, renderW, renderH, this.displayWidth, this.displayHeight);
  }

  resetHistory() {
    this.hasHistory = false;
    this.hasPrevDepth = false;
    this._prevDepthRw = 0;
    this._prevDepthRh = 0;
  }

  getPrevDepthView(rw = this.renderWidth, rh = this.renderHeight) {
    return this.hasPrevDepth && this.prevDepthView && this._prevDepthRw === rw && this._prevDepthRh === rh ? this.prevDepthView : null;
  }

  resize(displayWidth, displayHeight, preset = this.preset) {
    const dw = Math.max(1, displayWidth | 0);
    const dh = Math.max(1, displayHeight | 0);
    const nextScale = computeTaauScale(preset);
    const rw = Math.max(1, Math.round(dw * nextScale));
    const rh = Math.max(1, Math.round(dh * nextScale));
    if (dw === this.displayWidth && dh === this.displayHeight && rw === this.renderWidth && rh === this.renderHeight) return;
    this.preset = preset;
    this.scale = nextScale;
    this.displayWidth = dw;
    this.displayHeight = dh;
    this.renderWidth = rw;
    this.renderHeight = rh;
    this.allocateTargets();
  }

  execute(encoder, inputs) {
    if (this.disposed) return null;
    const frame = inputs.frameIndex ?? this.frameIndex;
    const rw = Math.max(1, Math.min(this.displayWidth, (inputs.renderWidth ?? this.renderWidth) | 0));
    const rh = Math.max(1, Math.min(this.displayHeight, (inputs.renderHeight ?? this.renderHeight) | 0));
    const jitter = inputs.jitter ?? this.getJitter(frame, rw, rh);
    const prevJitter = inputs.prevJitter ?? this.getJitter(Math.max(0, frame - 1), rw, rh);
    const reset = Boolean(inputs.reset) || !this.hasHistory;
    const sharp = inputs.sharpness ?? this.sharpness;
    const ownedPrev = this.getPrevDepthView(rw, rh);
    const explicitPrev = inputs.prevDepthView && inputs.prevDepthView !== this.fallbackDepthView ? inputs.prevDepthView : null;
    const prevDepthView = explicitPrev ?? ownedPrev ?? this.fallbackDepthView;
    const hasPrevDepth = !reset && prevDepthView !== this.fallbackDepthView;

    const f0 = new Float32Array(this.uniScratch, 0, 20);
    const u0 = new Uint32Array(this.uniScratch, 0, 20);
    f0[0] = rw;
    f0[1] = rh;
    f0[2] = 1.0 / rw;
    f0[3] = 1.0 / rh;
    f0[4] = this.displayWidth;
    f0[5] = this.displayHeight;
    f0[6] = 1.0 / this.displayWidth;
    f0[7] = 1.0 / this.displayHeight;
    f0[8] = jitter.ndcX ?? 0;
    f0[9] = jitter.ndcY ?? 0;
    f0[10] = prevJitter.ndcX ?? 0;
    f0[11] = prevJitter.ndcY ?? 0;
    f0[12] = inputs.near ?? 0.1;
    f0[13] = inputs.far ?? 1000.0;
    f0[14] = inputs.reactiveScale ?? this.reactiveScale;
    f0[15] = inputs.disocclusionThreshold ?? this.disocclusionThreshold;
    f0[16] = this.blendMin;
    f0[17] = this.blendMax;
    f0[18] = sharp;
    u0[19] = (reset ? 1 : 0) | (hasPrevDepth ? 2 : 0);

    const f1 = new Float32Array(this.uniScratch, UNIFORM_STRIDE, 8);
    f1[0] = this.displayWidth;
    f1[1] = this.displayHeight;
    f1[2] = 1.0 / this.displayWidth;
    f1[3] = 1.0 / this.displayHeight;
    f1[4] = sharp;
    f1[5] = 0; f1[6] = 0; f1[7] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniScratch);

    const prevIdx = this.historyIndex;
    const dstIdx = 1 - prevIdx;
    const motionView = inputs.motionView ?? this.fallbackMotionView;
    const reactiveView = inputs.reactiveView ?? this.fallbackReactiveView;
    this._lastPrevDepthView = prevDepthView;
    this._lastFlags = u0[19];

    // Native temporal upscaler fast-path (Apple MetalFX inline / opt-in DLSS-NGX) when running
    // inside `gelatin-native`: consumes identical HDR, Reversed-Z depth, velocity, and reactive mask.
    const nativeUp = typeof globalThis !== 'undefined' ? globalThis.gelatinNative?.upscaler : null;
    if (nativeUp?.active && typeof nativeUp.execute === 'function' && nativeUp.execute(encoder, {
      colorView: inputs.colorView,
      depthView: inputs.depthView,
      motionView,
      reactiveView,
      outputView: this.histView[dstIdx],
      renderWidth: rw,
      renderHeight: rh,
      displayWidth: this.displayWidth,
      displayHeight: this.displayHeight,
      jitterX: jitter.pxX ?? 0,
      jitterY: jitter.pxY ?? 0,
      reset,
      sharpness: sharp,
    })) {
      this.historyIndex = dstIdx;
      this.hasHistory = true;
      this.frameIndex = frame + 1;
      return {
        outputTex: this.histTex[dstIdx],
        outputView: this.histView[dstIdx],
        historyView: this.histView[dstIdx],
        prevDepthView,
        hasPrevDepth,
        mode: this.mode,
        scale: this.scale,
        renderWidth: this.renderWidth,
        renderHeight: this.renderHeight,
        displayWidth: this.displayWidth,
        displayHeight: this.displayHeight,
        upscaler: nativeUp.active,
      };
    }

    const pass = encoder.beginComputePass({ label: this.mode === 'sgsr2' ? 'post-sgsr2' : 'post-taau' });
    let outputView = this.histView[dstIdx];
    let outputTex = this.histTex[dstIdx];

    if (this.mode === 'sgsr2') {
      const bgConv = this.device.createBindGroup({
        layout: this.bglSgsrConvert,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 80 } },
          { binding: 1, resource: inputs.colorView },
          { binding: 2, resource: inputs.depthView },
          { binding: 3, resource: prevDepthView },
          { binding: 4, resource: motionView },
          { binding: 5, resource: reactiveView },
          { binding: 6, resource: this.sampler },
          { binding: 7, resource: this.convertView },
        ],
      });
      pass.setPipeline(this.pSgsrConvert);
      pass.setBindGroup(0, bgConv);
      pass.dispatchWorkgroups(Math.ceil(rw / 8), Math.ceil(rh / 8), 1);

      const bgUp = this.device.createBindGroup({
        layout: this.bglSgsrUpscale,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 80 } },
          { binding: 1, resource: inputs.colorView },
          { binding: 2, resource: this.convertView },
          { binding: 3, resource: this.histView[prevIdx] },
          { binding: 4, resource: this.sampler },
          { binding: 5, resource: this.histView[dstIdx] },
        ],
      });
      pass.setPipeline(this.pSgsrUpscale);
      pass.setBindGroup(0, bgUp);
      pass.dispatchWorkgroups(Math.ceil(this.displayWidth / 8), Math.ceil(this.displayHeight / 8), 1);
      outputView = this.histView[dstIdx];
      outputTex = this.histTex[dstIdx];
    } else {
      const bgTaau = this.device.createBindGroup({
        layout: this.bglTaau,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 80 } },
          { binding: 1, resource: inputs.colorView },
          { binding: 2, resource: this.histView[prevIdx] },
          { binding: 3, resource: inputs.depthView },
          { binding: 4, resource: prevDepthView },
          { binding: 5, resource: motionView },
          { binding: 6, resource: reactiveView },
          { binding: 7, resource: this.sampler },
          { binding: 8, resource: this.histView[dstIdx] },
        ],
      });
      pass.setPipeline(this.pTaau);
      pass.setBindGroup(0, bgTaau);
      pass.dispatchWorkgroups(Math.ceil(this.displayWidth / 8), Math.ceil(this.displayHeight / 8), 1);

      const bgRcas = this.device.createBindGroup({
        layout: this.bglRcas,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: UNIFORM_STRIDE, size: 32 } },
          { binding: 1, resource: this.histView[dstIdx] },
          { binding: 2, resource: this.rcasView },
        ],
      });
      pass.setPipeline(this.pRcas);
      pass.setBindGroup(0, bgRcas);
      pass.dispatchWorkgroups(Math.ceil(this.displayWidth / 8), Math.ceil(this.displayHeight / 8), 1);
      outputView = this.rcasView;
      outputTex = this.rcasTex;
    }

    pass.end();
    const srcDepth = inputs.depthTex, dstDepth = this.prevDepthTex;
    // WebGPU requires complete depth subresources. DRS changes the viewport
    // inside a full-size attachment, so rw/rh only describe the valid samples.
    if (srcDepth && dstDepth && srcDepth !== dstDepth && srcDepth.format === 'depth32float'
      && srcDepth.width === dstDepth.width && srcDepth.height === dstDepth.height
      && (srcDepth.sampleCount ?? 1) === 1 && (srcDepth.depthOrArrayLayers ?? 1) === 1
      && (srcDepth.usage & GPUTextureUsage.COPY_SRC) && typeof encoder.copyTextureToTexture === 'function') {
      encoder.copyTextureToTexture({ texture: srcDepth }, { texture: dstDepth }, [dstDepth.width, dstDepth.height, 1]);
      this.hasPrevDepth = true;
      this._prevDepthRw = rw;
      this._prevDepthRh = rh;
    } else {
      this.hasPrevDepth = false;
      this._prevDepthRw = this._prevDepthRh = 0;
    }
    this.historyIndex = dstIdx;
    this.hasHistory = true;
    this.frameIndex = frame + 1;

    return {
      outputTex,
      outputView,
      historyView: this.histView[dstIdx],
      prevDepthView,
      hasPrevDepth,
      mode: this.mode,
      scale: this.scale,
      renderWidth: this.renderWidth,
      renderHeight: this.renderHeight,
      displayWidth: this.displayWidth,
      displayHeight: this.displayHeight,
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [
      this.histTex[0],
      this.histTex[1],
      this.rcasTex,
      this.convertTex,
      this.prevDepthTex,
      this.fallbackMotionTex,
      this.fallbackReactiveTex,
      this.fallbackDepthTex,
      this.uniBuf,
    ]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}
