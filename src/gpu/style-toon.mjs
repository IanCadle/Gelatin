// @gelatin/engine/gpu/style-toon — Phase 4A Stylized Toon/Cel Shading & Stabilized Unjittered Display-Res r32uint JFA Outlines
// Strictly WebGPU 1.0 legal:
// - r32uint ping-pong storage textures for JFA (ZERO illegal rg16uint/r8unorm storage!)
// - TAAU reactive mask output uses fragment r8unorm RENDER_ATTACHMENT
// - ZERO Halton jitter crawl: JFA runs at display resolution on unjittered edge seeds.
import { parseColorLinear, warnOnce } from '../core/index.mjs';

export const STYLE_PRESETS = /* @__PURE__ */ Object.freeze({
  pbr: Object.freeze({
    mode: 'pbr',
    modeId: 0,
    celBands: 0,
    bandSoftness: 1.0,
    shadowTint: Object.freeze([1.0, 1.0, 1.0]),
    rimStrength: 0.0,
    rimPower: 3.0,
    rimColor: Object.freeze([1.0, 1.0, 1.0]),
    giFlatten: 0.0,
    proxyNormalBlend: 0.0,
    useFaceSdf: false,
    outlineEnabled: false,
    outlineWidth: 0.0,
    outlineColor: Object.freeze([0.05, 0.05, 0.08]),
    flatNormals: false,
    reactiveMaskValue: 0.0,
  }),
  toon: Object.freeze({
    mode: 'toon',
    modeId: 1,
    celBands: 3,
    bandSoftness: 0.05,
    shadowTint: Object.freeze([0.56, 0.62, 0.84]),
    rimStrength: 0.65,
    rimPower: 3.2,
    rimColor: Object.freeze([1.0, 0.96, 0.9]),
    giFlatten: 0.65,
    proxyNormalBlend: 0.0,
    useFaceSdf: false,
    outlineEnabled: true,
    outlineWidth: 2.0,
    outlineColor: Object.freeze([0.08, 0.07, 0.11]),
    flatNormals: false,
    reactiveMaskValue: 1.0,
  }),
  lowpoly: Object.freeze({
    mode: 'lowpoly',
    modeId: 2,
    celBands: 4,
    bandSoftness: 0.035,
    shadowTint: Object.freeze([0.72, 0.76, 0.88]),
    rimStrength: 0.3,
    rimPower: 4.0,
    rimColor: Object.freeze([0.95, 0.98, 1.0]),
    giFlatten: 0.4,
    proxyNormalBlend: 0.0,
    useFaceSdf: false,
    outlineEnabled: false,
    outlineWidth: 1.0,
    outlineColor: Object.freeze([0.1, 0.1, 0.14]),
    flatNormals: true,
    reactiveMaskValue: 0.85,
  }),
});

/** Resolves `scene.style` string ('pbr' | 'toon' | 'lowpoly') or override object into a normalized config. */
export function resolveStyleConfig(style = 'pbr') {
  if (typeof style === 'string') {
    const key = style.toLowerCase();
    return { ...(STYLE_PRESETS[key] ?? STYLE_PRESETS.pbr) };
  }
  const key = String(style?.mode ?? style?.preset ?? 'pbr').toLowerCase();
  const base = STYLE_PRESETS[key] ?? STYLE_PRESETS.pbr;
  return {
    ...base,
    ...style,
    mode: base.mode,
    modeId: base.modeId,
    celBands: style?.celBands ?? style?.bands ?? base.celBands,
    giFlatten: style?.giFlatten ?? style?.flattenedGi ?? base.giFlatten,
    proxyNormalBlend: style?.proxyNormalBlend ?? style?.normalTransfer ?? base.proxyNormalBlend,
    useFaceSdf: Boolean(style?.useFaceSdf ?? style?.faceShadowMap ?? base.useFaceSdf),
    shadowTint: style?.shadowTint ? [...style.shadowTint] : [...base.shadowTint],
    rimColor: style?.rimColor ? [...style.rimColor] : [...base.rimColor],
    outlineColor: style?.outlineColor ? [...style.outlineColor] : [...base.outlineColor],
  };
}

/** Packs resolved style configuration into a 128-byte (32-float) uniform array for StyleUniforms. */
export function packStyleUniforms(style = 'pbr') {
  const cfg = resolveStyleConfig(style);
  const f32 = new Float32Array(32);
  const u32 = new Uint32Array(f32.buffer);
  u32[0] = cfg.modeId >>> 0;
  f32[1] = Math.max(0, Number(cfg.celBands) || 0);
  f32[2] = Math.max(0.001, Number(cfg.bandSoftness) || 0.05);
  f32[3] = Math.max(0, Math.min(1, Number(cfg.giFlatten) || 0));

  f32[4] = cfg.shadowTint[0]; f32[5] = cfg.shadowTint[1]; f32[6] = cfg.shadowTint[2];
  f32[7] = Math.max(0, Math.min(1, Number(cfg.proxyNormalBlend) || 0));

  f32[8] = cfg.rimColor[0]; f32[9] = cfg.rimColor[1]; f32[10] = cfg.rimColor[2];
  f32[11] = Math.max(0, Number(cfg.rimStrength) || 0);

  f32[12] = Math.max(0.5, Number(cfg.rimPower) || 3.2);
  f32[13] = Math.max(0, Number(cfg.outlineWidth) || 0);
  f32[14] = Math.max(0, Math.min(1, Number(cfg.reactiveMaskValue) || 0));
  u32[15] = (cfg.useFaceSdf ? 1 : 0) | (cfg.flatNormals ? 2 : 0) | (cfg.outlineEnabled ? 4 : 0);

  f32[16] = cfg.outlineColor[0]; f32[17] = cfg.outlineColor[1]; f32[18] = cfg.outlineColor[2]; f32[19] = 1.0;

  const fwd = cfg.headForward ?? [0, 0, 1];
  const right = cfg.headRight ?? [1, 0, 0];
  f32[20] = fwd[0]; f32[21] = fwd[1]; f32[22] = fwd[2]; f32[23] = 0;
  f32[24] = right[0]; f32[25] = right[1]; f32[26] = right[2]; f32[27] = 0;
  return f32;
}

/** CPU reference analytic cel ramp matching TOON_SHADING_WGSL. */
export function evalCelRampCpu(ndotl, shadow = 1.0, bands = 3, softness = 0.05) {
  const lit = Math.max(0, Math.min(1, Math.max(0, ndotl) * Math.max(0, shadow)));
  if (bands <= 1) return lit;
  const scaled = lit * bands;
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  const w = Math.max(softness, 1e-4);
  const t = Math.max(0, Math.min(1, (frac - (0.5 - w)) / (2 * w)));
  const s = t * t * (3 - 2 * t);
  return Math.max(0, Math.min(1, (idx + s) / bands));
}

/** CPU reference SDF anime face-shadow threshold mask using head forward/right vectors. */
export function evalSdfFaceShadowCpu(sdfVal, lightDir, headForward = [0, 0, 1], headRight = [1, 0, 0], softness = 0.04) {
  const lx = lightDir[0], lz = lightDir[2];
  const len = Math.hypot(lx, lz) || 1;
  const nx = lx / len, nz = lz / len;
  const fx = headForward[0], fz = headForward[2];
  const fLen = Math.hypot(fx, fz) || 1;
  const rx = headRight[0], rz = headRight[2];
  const rLen = Math.hypot(rx, rz) || 1;

  const fDot = (nx * fx + nz * fz) / fLen;
  const rDot = (nx * rx + nz * rz) / rLen;
  const flipU = rDot < 0;
  const threshold = 1.0 - (fDot * 0.5 + 0.5);
  const diff = sdfVal - threshold;
  const w = Math.max(softness, 1e-4);
  const t = Math.max(0, Math.min(1, (diff + w) / (2 * w)));
  const factor = t * t * (3 - 2 * t);
  return { factor, flipU, threshold };
}

/** Packs display-res integer coordinates (x, y) into a single r32uint value; sentinel empty = 0xFFFFFFFF. */
export const JFA_EMPTY = 0xFFFFFFFF;
export function packJfaCoord(x, y) {
  return ((x & 0xFFFF) | ((y & 0xFFFF) << 16)) >>> 0;
}
export function unpackJfaCoord(packed) {
  if ((packed >>> 0) === JFA_EMPTY) return null;
  return { x: packed & 0xFFFF, y: (packed >>> 16) & 0xFFFF };
}

/** Computes 1+JFA power-of-two step sequence for a given maximum outline radius in pixels. */
export function computeJfaSteps(maxRadius = 16) {
  const r = Math.max(1, Math.ceil(maxRadius));
  let p = 1;
  while (p < r) p <<= 1;
  const steps = [];
  for (let s = p; s >= 1; s >>= 1) steps.push(s);
  steps.push(1); // 1+JFA stabilization refinement pass
  return steps;
}

// Phase 4A Stylized Toon/Cel Shading WGSL:
// - 1D cel ramp on direct * shadow with fwidth() analytic band-edge AA
// - TAAU reactive mask output (1.0 on stylized edges/bands via fragment MRT r8unorm)
// - Flattened L2 SH probe GI
// - Shadow tint map support
// - Proxy normal transfer blending + lowpoly flat facet normals
// - SDF face-shadow threshold mask (faceShadowMap + head forward/right vectors)
// - Fresnel rim light
export const TOON_SHADING_WGSL = `
struct StyleUniforms {
  modeId: u32,
  celBands: f32,
  bandSoftness: f32,
  giFlatten: f32,
  shadowTintProxy: vec4f,
  rimColorStrength: vec4f,
  rimOutlineReactiveFlags: vec4f,
  outlineColor: vec4f,
  headForward: vec4f,
  headRight: vec4f,
  sunDirPower: vec4f,
  sunColorAmb: vec4f,
};

struct ToonVsOut {
  @builtin(position) clip: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNorm: vec3f,
  @location(2) proxyNorm: vec3f,
  @location(3) uv: vec2f,
  @location(4) baseColor: vec4f,
  @location(5) shadowVis: f32,
};

struct ToonFragOut {
  @location(0) color: vec4f,
  @location(1) reactive: f32,
};

@group(0) @binding(0) var<uniform> u_st: StyleUniforms;
@group(0) @binding(1) var<storage, read> shCoeffs: array<vec4f, 9>;
@group(0) @binding(2) var celRampTex: texture_2d<f32>;
@group(0) @binding(3) var shadowTintTex: texture_2d<f32>;
@group(0) @binding(4) var faceShadowTex: texture_2d<f32>;
@group(0) @binding(5) var linSamp: sampler;

fn safeNormToon(v: vec3f, fb: vec3f) -> vec3f {
  let d = dot(v, v);
  return select(fb, v * inverseSqrt(d), d > 1e-20);
}

// Flattened L2 Spherical Harmonics GI: attenuates L1/L2 directional bands toward L0 ambient for clean toon shading.
fn evalFlattenedL2Sh(n: vec3f, flatten: f32) -> vec3f {
  let dirScale = 1.0 - clamp(flatten, 0.0, 1.0);
  var c = shCoeffs[0].rgb * 0.282095;
  let l1 = (shCoeffs[1].rgb * n.y + shCoeffs[2].rgb * n.z + shCoeffs[3].rgb * n.x) * (0.488603 * 0.666667);
  let l2 = (
    shCoeffs[4].rgb * (1.092548 * n.x * n.y) +
    shCoeffs[5].rgb * (1.092548 * n.y * n.z) +
    shCoeffs[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0)) +
    shCoeffs[7].rgb * (1.092548 * n.x * n.z) +
    shCoeffs[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y))
  ) * 0.25;
  c += (l1 + l2) * dirScale;
  return max(c, vec3f(0.0));
}

// Analytic fwidth-antialiased 1D cel ramp on direct * shadow.
fn evalCelBandAA(litTerm: f32, bands: f32, softness: f32) -> vec2f {
  let x = clamp(litTerm, 0.0, 1.0);
  let fwRaw = fwidth(x);
  if (bands <= 1.0) {
    return vec2f(x, 0.0);
  }
  let fw = max(fwRaw * bands, softness);
  let scaled = x * bands;
  let idx = floor(scaled);
  let frac = scaled - idx;
  let s = smoothstep(0.5 - fw, 0.5 + fw, frac);
  let cel = clamp((idx + s) / bands, 0.0, 1.0);
  let edgeMask = clamp(1.0 - abs(s * 2.0 - 1.0), 0.0, 1.0);
  return vec2f(cel, edgeMask);
}

// SDF face-shadow threshold mask with head forward/right horizontal azimuth projection + horizontal mirror symmetry.
fn evalFaceSdfShadow(uv: vec2f, lightDir: vec3f, headFwd: vec3f, headRight: vec3f, soft: f32) -> vec2f {
  let lH = normalize(vec2f(lightDir.x, lightDir.z) + vec2f(1e-5, 0.0));
  let fH = normalize(vec2f(headFwd.x, headFwd.z) + vec2f(1e-5, 0.0));
  let rH = normalize(vec2f(headRight.x, headRight.z) + vec2f(1e-5, 0.0));
  let fDot = clamp(dot(lH, fH), -1.0, 1.0);
  let rDot = dot(lH, rH);
  let sampleUv = vec2f(select(uv.x, 1.0 - uv.x, rDot < 0.0), uv.y);
  let sdf = textureSampleLevel(faceShadowTex, linSamp, sampleUv, 0.0).r;
  let thresh = 1.0 - (fDot * 0.5 + 0.5);
  let fw = max(fwidth(sdf), soft);
  let lit = smoothstep(thresh - fw, thresh + fw, sdf);
  let edge = clamp(1.0 - abs(lit * 2.0 - 1.0), 0.0, 1.0);
  return vec2f(lit, edge);
}

@fragment
fn fs_toon_shade(i: ToonVsOut) -> ToonFragOut {
  let flags = bitcast<u32>(u_st.rimOutlineReactiveFlags.w);
  let useFaceSdf = (flags & 1u) != 0u;
  let flatNormals = (flags & 2u) != 0u || u_st.modeId == 2u;

  let dpx = dpdx(i.worldPos);
  let dpy = dpdy(i.worldPos);
  var geomN = safeNormToon(i.worldNorm, vec3f(0.0, 1.0, 0.0));
  if (flatNormals) {
    geomN = safeNormToon(cross(dpx, dpy), geomN);
  }
  let proxyN = safeNormToon(i.proxyNorm, geomN);
  let nrm = safeNormToon(mix(geomN, proxyN, clamp(u_st.shadowTintProxy.w, 0.0, 1.0)), geomN);

  let sunDir = safeNormToon(u_st.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7));
  let viewDir = safeNormToon(-i.worldPos, vec3f(0.0, 0.0, 1.0));
  let directTerm = max(dot(nrm, sunDir), 0.0) * clamp(i.shadowVis, 0.0, 1.0);

  var celResult = evalCelBandAA(directTerm, u_st.celBands, u_st.bandSoftness);
  let rampCol = textureSampleLevel(celRampTex, linSamp, vec2f(celResult.x, 0.5), 0.0).rgb;
  var litFactor = celResult.x;
  var edgeActivity = celResult.y;

  if (useFaceSdf) {
    let faceRes = evalFaceSdfShadow(i.uv, sunDir, u_st.headForward.xyz, u_st.headRight.xyz, u_st.bandSoftness);
    litFactor = faceRes.x * clamp(i.shadowVis, 0.0, 1.0);
    edgeActivity = max(edgeActivity, faceRes.y);
  }

  let tintMap = textureSampleLevel(shadowTintTex, linSamp, i.uv, 0.0).rgb;
  let shadowTintCol = u_st.shadowTintProxy.rgb * tintMap;
  let albedo = i.baseColor.rgb;
  let shadedAlbedo = mix(albedo * shadowTintCol, albedo * max(rampCol, vec3f(0.25)), litFactor);

  // Flattened L2 SH GI + direct sun radiance.
  let gi = evalFlattenedL2Sh(nrm, u_st.giFlatten) * max(u_st.sunColorAmb.w, 0.15);
  let directLight = u_st.sunColorAmb.rgb * u_st.sunDirPower.w * (0.25 + 0.75 * litFactor);

  // Stylized Fresnel rim light with fwidth AA.
  let fresRaw = pow(clamp(1.0 - max(dot(nrm, viewDir), 0.0), 0.0, 1.0), max(u_st.rimOutlineReactiveFlags.x, 0.5));
  let rimFw = max(fwidth(fresRaw), 0.04);
  let rimStep = smoothstep(0.45 - rimFw, 0.45 + rimFw, fresRaw) * (0.35 + 0.65 * max(dot(nrm, sunDir), 0.0));
  let rimCol = u_st.rimColorStrength.rgb * (u_st.rimColorStrength.w * rimStep);
  let rimEdge = clamp(1.0 - abs(rimStep * 2.0 - 1.0), 0.0, 1.0);

  let finalRgb = max(shadedAlbedo * (directLight + gi) + rimCol, vec3f(0.0));
  let reactiveBase = u_st.rimOutlineReactiveFlags.z;
  let reactive = select(0.0, clamp(max(edgeActivity, rimEdge) * reactiveBase, 0.0, 1.0), u_st.modeId != 0u);
  return ToonFragOut(vec4f(finalRgb, 1.0), reactive);
}
`;

// Stabilized unjittered display-res r32uint Jump Flooding Algorithm (JFA) Outlines:
// Pass 1 (cs_jfa_seed): extracts object-ID + depth/normal silhouette edges into bit-packed r32uint seed coordinates.
export const JFA_SEED_WGSL = `
struct JfaSeedParams {
  displaySize: vec2u,
  nearZ: f32,
  farZ: f32,
  depthThresh: f32,
  normalThresh: f32,
  useIdTex: u32,
  useNormalTex: u32,
};

@group(0) @binding(0) var<uniform> u_js: JfaSeedParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var normalTex: texture_2d<f32>;
@group(0) @binding(3) var idTex: texture_2d<u32>;
@group(0) @binding(4) var dstSeedTex: texture_storage_2d<r32uint, write>;

const EMPTY_SEED: u32 = 0xFFFFFFFFu;

fn rzLinJfa(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}

fn packCoord(p: vec2u) -> u32 {
  return (p.x & 0xFFFFu) | ((p.y & 0xFFFFu) << 16u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_jfa_seed(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_js.displaySize.x || gid.y >= u_js.displaySize.y) { return; }

  let mx = vec2i(u_js.displaySize) - vec2i(1);
  let p = vec2i(gid.xy);
  let pL = clamp(p + vec2i(-1, 0), vec2i(0), mx);
  let pR = clamp(p + vec2i(1, 0), vec2i(0), mx);
  let pU = clamp(p + vec2i(0, -1), vec2i(0), mx);
  let pD = clamp(p + vec2i(0, 1), vec2i(0), mx);

  var isEdge = false;
  if (u_js.useIdTex != 0u) {
    let idC = textureLoad(idTex, p, 0).r;
    let idL = textureLoad(idTex, pL, 0).r;
    let idR = textureLoad(idTex, pR, 0).r;
    let idU = textureLoad(idTex, pU, 0).r;
    let idD = textureLoad(idTex, pD, 0).r;
    if (idC != idL || idC != idR || idC != idU || idC != idD) {
      isEdge = true;
    }
  }

  let dC = textureLoad(depthTex, p, 0);
  if (!isEdge && dC > 1e-6) {
    let zC = rzLinJfa(dC, u_js.nearZ, u_js.farZ);
    let zL = rzLinJfa(max(textureLoad(depthTex, pL, 0), 1e-6), u_js.nearZ, u_js.farZ);
    let zR = rzLinJfa(max(textureLoad(depthTex, pR, 0), 1e-6), u_js.nearZ, u_js.farZ);
    let zU = rzLinJfa(max(textureLoad(depthTex, pU, 0), 1e-6), u_js.nearZ, u_js.farZ);
    let zD = rzLinJfa(max(textureLoad(depthTex, pD, 0), 1e-6), u_js.nearZ, u_js.farZ);
    let dMax = max(max(abs(zC - zL), abs(zC - zR)), max(abs(zC - zU), abs(zC - zD)));
    if (dMax / max(zC, 0.1) > u_js.depthThresh) {
      isEdge = true;
    }
  }

  if (!isEdge && dC > 1e-6) {
    if (u_js.useNormalTex != 0u) {
      let nC = normalize(textureLoad(normalTex, p, 0).xyz * 2.0 - 1.0);
      let nL = normalize(textureLoad(normalTex, pL, 0).xyz * 2.0 - 1.0);
      let nR = normalize(textureLoad(normalTex, pR, 0).xyz * 2.0 - 1.0);
      let nU = normalize(textureLoad(normalTex, pU, 0).xyz * 2.0 - 1.0);
      let nD = normalize(textureLoad(normalTex, pD, 0).xyz * 2.0 - 1.0);
      let minDot = min(min(dot(nC, nL), dot(nC, nR)), min(dot(nC, nU), dot(nC, nD)));
      if (1.0 - minDot > u_js.normalThresh) {
        isEdge = true;
      }
    } else {
      let zC = rzLinJfa(dC, u_js.nearZ, u_js.farZ);
      let zL = rzLinJfa(max(textureLoad(depthTex, pL, 0), 1e-6), u_js.nearZ, u_js.farZ);
      let zR = rzLinJfa(max(textureLoad(depthTex, pR, 0), 1e-6), u_js.nearZ, u_js.farZ);
      let zU = rzLinJfa(max(textureLoad(depthTex, pU, 0), 1e-6), u_js.nearZ, u_js.farZ);
      let zD = rzLinJfa(max(textureLoad(depthTex, pD, 0), 1e-6), u_js.nearZ, u_js.farZ);
      let lap = abs((zL + zR - 2.0 * zC)) + abs((zU + zD - 2.0 * zC));
      if (lap / max(zC, 0.1) > u_js.normalThresh * 0.25) {
        isEdge = true;
      }
    }
  }

  let outVal = select(EMPTY_SEED, packCoord(gid.xy), isEdge);
  textureStore(dstSeedTex, p, vec4u(outVal, 0u, 0u, 0u));
}
`;

// Pass 2 (cs_jfa_step): r32uint Jump Flooding step across 3x3 stride neighborhood.
export const JFA_STEP_WGSL = `
struct JfaStepParams {
  displaySize: vec2u,
  stepSize: i32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> u_st: JfaStepParams;
@group(0) @binding(1) var srcSeedTex: texture_2d<u32>;
@group(0) @binding(2) var dstSeedTex: texture_storage_2d<r32uint, write>;

const EMPTY_SEED: u32 = 0xFFFFFFFFu;

@compute @workgroup_size(8, 8, 1)
fn cs_jfa_step(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_st.displaySize.x || gid.y >= u_st.displaySize.y) { return; }

  let mx = vec2i(u_st.displaySize) - vec2i(1);
  let p = vec2i(gid.xy);
  let pf = vec2f(gid.xy);
  let stride = max(u_st.stepSize, 1);

  var bestSeed: u32 = EMPTY_SEED;
  var bestDist2: f32 = 1e20;

  for (var oy: i32 = -1; oy <= 1; oy++) {
    for (var ox: i32 = -1; ox <= 1; ox++) {
      let q = clamp(p + vec2i(ox * stride, oy * stride), vec2i(0), mx);
      let s = textureLoad(srcSeedTex, q, 0).r;
      if (s != EMPTY_SEED) {
        let sc = vec2f(f32(s & 0xFFFFu), f32((s >> 16u) & 0xFFFFu));
        let d = pf - sc;
        let d2 = dot(d, d);
        if (d2 < bestDist2) {
          bestDist2 = d2;
          bestSeed = s;
        }
      }
    }
  }

  textureStore(dstSeedTex, p, vec4u(bestSeed, 0u, 0u, 0u));
}
`;

// Pass 3 (cs_jfa_outline): exact Euclidean distance field from r32uint nearest seed -> AA stabilized display-res outline composite.
export const JFA_OUTLINE_WGSL = `
struct JfaOutlineParams {
  displaySize: vec2u,
  outlineWidth: f32,
  aaSoftness: f32,
  outlineColor: vec4f,
  celParams: vec4f, // x=celBands (0=off), y=0, z=0, w=0
};

@group(0) @binding(0) var<uniform> u_ol: JfaOutlineParams;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var seedTex: texture_2d<u32>;
@group(0) @binding(3) var dstColorTex: texture_storage_2d<rgba16float, write>;

const EMPTY_SEED: u32 = 0xFFFFFFFFu;

@compute @workgroup_size(8, 8, 1)
fn cs_jfa_outline(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_ol.displaySize.x || gid.y >= u_ol.displaySize.y) { return; }

  let p = vec2i(gid.xy);
  let base = textureLoad(colorTex, p, 0);
  var rgb = max(base.rgb, vec3f(0.0));
  if (u_ol.celParams.x >= 2.0) {
    let lum = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
    if (lum > 1e-4) {
      let b = u_ol.celParams.x;
      let t = lum / (1.0 + lum);
      let q = (floor(t * b) + smoothstep(0.42, 0.58, fract(t * b))) / b;
      let qLum = q / max(1.0 - q, 0.02);
      rgb *= clamp(qLum / lum, 0.25, 2.0);
    }
  }
  let s = textureLoad(seedTex, p, 0).r;
  if (s == EMPTY_SEED || u_ol.outlineWidth <= 0.001) {
    textureStore(dstColorTex, p, vec4f(rgb, base.a));
    return;
  }

  let sc = vec2f(f32(s & 0xFFFFu), f32((s >> 16u) & 0xFFFFu));
  let dist = length(vec2f(gid.xy) - sc);
  let soft = max(u_ol.aaSoftness, 0.5);
  let cov = (1.0 - smoothstep(u_ol.outlineWidth - soft, u_ol.outlineWidth + soft, dist)) * u_ol.outlineColor.a;
  let finalRgb = mix(rgb, u_ol.outlineColor.rgb, clamp(cov, 0.0, 1.0));
  textureStore(dstColorTex, p, vec4f(max(finalRgb, vec3f(0.0)), base.a));
}
`;

const STRIDE = 256;
const MAX_JFA_STEPS = 8;

function normalizeOutlineRgba(c, fb = [0.08, 0.07, 0.11, 1.0]) {
  if (c == null) return [...fb];
  if (Array.isArray(c) || ArrayBuffer.isView(c)) {
    const rgb = parseColorLinear([c[0], c[1], c[2]], fb.slice(0, 3));
    const a = c.length >= 4 && Number.isFinite(Number(c[3])) ? Number(c[3]) : 1.0;
    return [rgb[0], rgb[1], rgb[2], a];
  }
  const rgb = parseColorLinear(c, fb.slice(0, 3));
  return [rgb[0], rgb[1], rgb[2], 1.0];
}

export class StylizedOutlinePass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.width = Math.max(16, (opts.width ?? 1280) | 0);
    this.height = Math.max(16, (opts.height ?? 720) | 0);
    this.mode = opts.mode ?? 'toon';
    this.outlineWidth = opts.outlineWidth ?? (this.mode === 'lowpoly' ? 0.0 : 2.0);
    this.outlineColor = normalizeOutlineRgba(opts.outlineColor);
    this.aaSoftness = opts.aaSoftness ?? 0.65;
    this.depthThreshold = opts.depthThreshold ?? 0.045;
    this.normalThreshold = opts.normalThreshold ?? 0.35;
    this.maxRadius = Math.max(1, Math.min(64, (opts.maxRadius ?? 16) | 0));
    this.celBands = Number.isFinite(opts.bands ?? opts.celBands) ? Math.max(0, Number(opts.bands ?? opts.celBands)) : (this.mode === 'toon' ? 3 : 0);
    this.unjittered = true;

    // Uniform buffer: slot 0 = seed, slots 1..MAX_JFA_STEPS = step passes, slot MAX_JFA_STEPS+1 = outline composite.
    this.uniSlots = MAX_JFA_STEPS + 2;
    this.uniBuf = device.createBuffer({
      size: STRIDE * this.uniSlots,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniData = new ArrayBuffer(STRIDE * this.uniSlots);

    // Fallback 1x1 r32uint ID texture when caller only provides depth + normal.
    this.fallbackIdTex = device.createTexture({
      size: [1, 1, 1],
      format: 'r32uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.fallbackIdView = this.fallbackIdTex.createView({ dimension: '2d' });
    device.queue.writeTexture({ texture: this.fallbackIdTex }, new Uint32Array([0]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);

    this.fallbackNormalTex = device.createTexture({
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.fallbackNormalView = this.fallbackNormalTex.createView({ dimension: '2d' });
    device.queue.writeTexture({ texture: this.fallbackNormalTex }, new Uint8Array([128, 255, 128, 255]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);

    const C = GPUShaderStage.COMPUTE;
    const mkBgl = (entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })) });
    const stoU32 = { storageTexture: { access: 'write-only', format: 'r32uint', viewDimension: '2d' } };
    const stoF16 = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };

    this.bglSeed = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'uint', viewDimension: '2d' } },
      stoU32,
    ]);
    this.bglStep = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'uint', viewDimension: '2d' } },
      stoU32,
    ]);
    this.bglOutline = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'uint', viewDimension: '2d' } },
      stoF16,
    ]);

    const mkPipe = (bgl, code, entryPoint) => device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint },
    });
    this.pSeed = mkPipe(this.bglSeed, JFA_SEED_WGSL, 'cs_jfa_seed');
    this.pStep = mkPipe(this.bglStep, JFA_STEP_WGSL, 'cs_jfa_step');
    this.pOutline = mkPipe(this.bglOutline, JFA_OUTLINE_WGSL, 'cs_jfa_outline');

    this.jfaTex = [null, null];
    this.jfaView = [null, null];
    this.outTex = null;
    this.outView = null;
    this.allocateTargets();
  }

  allocateTargets() {
    const kill = (t) => { try { t?.destroy(); } catch { /* gone with device */ } };
    kill(this.jfaTex[0]);
    kill(this.jfaTex[1]);
    kill(this.outTex);

    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    for (let i = 0; i < 2; i++) {
      // Strictly WebGPU 1.0 legal r32uint ping-pong storage textures!
      this.jfaTex[i] = this.device.createTexture({
        size: [this.width, this.height, 1],
        format: 'r32uint',
        usage: STO,
      });
      this.jfaView[i] = this.jfaTex[i].createView({ dimension: '2d' });
    }
    this.outTex = this.device.createTexture({
      size: [this.width, this.height, 1],
      format: 'rgba16float',
      usage: STO | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    this.outView = this.outTex.createView({ dimension: '2d' });
  }

  resize(width, height) {
    const w = Math.max(16, width | 0);
    const h = Math.max(16, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.allocateTargets();
  }

  get isNoOp() {
    return this.outlineWidth <= 0.001 && this.celBands < 2;
  }

  execute(encoder, inputs) {
    if (this.disposed) return null;
    const widthPx = inputs.outlineWidth ?? this.outlineWidth;
    const bands = inputs.celBands ?? this.celBands;
    if (widthPx <= 0.001 && bands < 2) return null;
    const steps = computeJfaSteps(Math.max(this.maxRadius, Math.ceil(widthPx * 2))).slice(0, MAX_JFA_STEPS);

    const su = new Uint32Array(this.uniData, 0, 8);
    const sf = new Float32Array(this.uniData, 0, 8);
    su[0] = this.width; su[1] = this.height;
    sf[2] = inputs.near ?? 0.1; sf[3] = inputs.far ?? 1000.0;
    sf[4] = inputs.depthThreshold ?? this.depthThreshold;
    sf[5] = inputs.normalThreshold ?? this.normalThreshold;
    su[6] = inputs.idView ? 1 : 0;
    su[7] = inputs.normalView ? 1 : 0;

    for (let i = 0; i < steps.length; i++) {
      const u32 = new Uint32Array(this.uniData, (1 + i) * STRIDE, 4);
      const i32 = new Int32Array(this.uniData, (1 + i) * STRIDE, 4);
      u32[0] = this.width; u32[1] = this.height; i32[2] = steps[i]; u32[3] = 0;
    }

    const olSlot = MAX_JFA_STEPS + 1;
    const ou = new Uint32Array(this.uniData, olSlot * STRIDE, 12);
    const of32 = new Float32Array(this.uniData, olSlot * STRIDE, 12);
    const col = inputs.outlineColor != null ? normalizeOutlineRgba(inputs.outlineColor, this.outlineColor) : this.outlineColor;
    ou[0] = this.width; ou[1] = this.height;
    of32[2] = widthPx;
    of32[3] = inputs.aaSoftness ?? this.aaSoftness;
    of32[4] = col[0]; of32[5] = col[1]; of32[6] = col[2]; of32[7] = col[3] ?? 1.0;
    of32[8] = inputs.celBands ?? this.celBands; of32[9] = 0; of32[10] = 0; of32[11] = 0;

    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const gx = Math.ceil(this.width / 8);
    const gy = Math.ceil(this.height / 8);
    const pass = encoder.beginComputePass({ label: 'post-style-jfa' });

    // 1. Seed unjittered silhouette edges into jfaTex[0].
    pass.setPipeline(this.pSeed);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglSeed,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 32 } },
        { binding: 1, resource: inputs.depthView },
        { binding: 2, resource: inputs.normalView ?? this.fallbackNormalView },
        { binding: 3, resource: inputs.idView ?? this.fallbackIdView },
        { binding: 4, resource: this.jfaView[0] },
      ],
    }));
    pass.dispatchWorkgroups(gx, gy, 1);

    // 2. Ping-pong r32uint Jump Flooding steps.
    let srcIdx = 0;
    pass.setPipeline(this.pStep);
    for (let i = 0; i < steps.length; i++) {
      const dstIdx = 1 - srcIdx;
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglStep,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: (1 + i) * STRIDE, size: 16 } },
          { binding: 1, resource: this.jfaView[srcIdx] },
          { binding: 2, resource: this.jfaView[dstIdx] },
        ],
      }));
      pass.dispatchWorkgroups(gx, gy, 1);
      srcIdx = dstIdx;
    }

    // 3. Stabilized AA outline composite.
    pass.setPipeline(this.pOutline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglOutline,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: olSlot * STRIDE, size: 48 } },
        { binding: 1, resource: inputs.colorView },
        { binding: 2, resource: this.jfaView[srcIdx] },
        { binding: 3, resource: this.outView },
      ],
    }));
    pass.dispatchWorkgroups(gx, gy, 1);
    pass.end();

    return {
      outputTex: this.outTex,
      outputView: this.outView,
      seedView: this.jfaView[srcIdx],
      steps,
      unjittered: true,
      seedFormat: 'r32uint',
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.jfaTex[0], this.jfaTex[1], this.outTex, this.fallbackIdTex, this.fallbackNormalTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}

// ============================================================================
// Wave 6 B7 — Selection Highlight Pass (Reuses Display-Res r32uint JFA Steps!)
// Zero cost when selection is empty; supports crisp AA outline + X-ray occluded silhouette tint.
// ============================================================================
export const SELECTION_SEED_WGSL = `
struct SelSeedParams {
  displaySize: vec2u,
  pad0: vec2u,
};
@group(0) @binding(0) var<uniform> u_ss: SelSeedParams;
@group(0) @binding(1) var selMaskTex: texture_2d<u32>;
@group(0) @binding(2) var dstSeedTex: texture_storage_2d<r32uint, write>;

const EMPTY_SEED: u32 = 0xFFFFFFFFu;

@compute @workgroup_size(8, 8, 1)
fn cs_sel_seed(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_ss.displaySize.x || gid.y >= u_ss.displaySize.y) { return; }
  let p = vec2i(gid.xy);
  let mx = vec2i(u_ss.displaySize) - vec2i(1);
  let mC = textureLoad(selMaskTex, p, 0).r;
  var isEdge = false;
  if (mC != 0u) {
    let mL = textureLoad(selMaskTex, max(p - vec2i(1, 0), vec2i(0)), 0).r;
    let mR = textureLoad(selMaskTex, min(p + vec2i(1, 0), mx), 0).r;
    let mU = textureLoad(selMaskTex, max(p - vec2i(0, 1), vec2i(0)), 0).r;
    let mD = textureLoad(selMaskTex, min(p + vec2i(0, 1), mx), 0).r;
    isEdge = (mL == 0u || mR == 0u || mU == 0u || mD == 0u || p.x == 0 || p.y == 0 || p.x == mx.x || p.y == mx.y);
  }
  let packed = select(EMPTY_SEED, (gid.x & 0xFFFFu) | ((gid.y & 0xFFFFu) << 16u), isEdge);
  textureStore(dstSeedTex, p, vec4u(packed, 0u, 0u, 0u));
}
`;

export const SELECTION_COMPOSITE_WGSL = `
struct SelCompParams {
  displaySize: vec2u,
  outlineWidth: f32,
  opacity: f32,
  color: vec4f,
  occludedColor: vec4f,
  params: vec4f, // x=occludedOpacity, y=fillOpacity, z=hasSceneDepth, w=aaSoftness
};
@group(0) @binding(0) var<uniform> u_sc: SelCompParams;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var seedTex: texture_2d<u32>;
@group(0) @binding(3) var selMaskTex: texture_2d<u32>;
@group(0) @binding(4) var selDepthTex: texture_depth_2d;
@group(0) @binding(5) var sceneDepthTex: texture_depth_2d;
@group(0) @binding(6) var dstColorTex: texture_storage_2d<rgba16float, write>;

const EMPTY_SEED: u32 = 0xFFFFFFFFu;

@compute @workgroup_size(8, 8, 1)
fn cs_sel_composite(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_sc.displaySize.x || gid.y >= u_sc.displaySize.y) { return; }
  let p = vec2i(gid.xy);
  let base = textureLoad(colorTex, p, 0);
  var rgb = max(base.rgb, vec3f(0.0));
  let mC = textureLoad(selMaskTex, p, 0).r;
  let hasDepth = u_sc.params.z > 0.5;

  if (mC != 0u) {
    let selD = textureLoad(selDepthTex, p, 0);
    let sceneD = textureLoad(sceneDepthTex, p, 0);
    // Reversed-Z: smaller depth value is farther (occluded behind foreground geometry)
    let occluded = hasDepth && (selD + 0.00015 < sceneD);
    if (occluded) {
      rgb = mix(rgb, u_sc.occludedColor.rgb, clamp(u_sc.params.x, 0.0, 1.0));
    } else if (u_sc.params.y > 0.001) {
      rgb = mix(rgb, u_sc.color.rgb, clamp(u_sc.params.y, 0.0, 1.0));
    }
    textureStore(dstColorTex, p, vec4f(max(rgb, vec3f(0.0)), base.a));
    return;
  }

  let s = textureLoad(seedTex, p, 0).r;
  if (s != EMPTY_SEED && u_sc.outlineWidth > 0.001) {
    let sx = i32(s & 0xFFFFu);
    let sy = i32((s >> 16u) & 0xFFFFu);
    let sp = clamp(vec2i(sx, sy), vec2i(0), vec2i(u_sc.displaySize) - vec2i(1));
    let dist = length(vec2f(gid.xy) - vec2f(f32(sx), f32(sy)));
    let soft = max(u_sc.params.w, 0.5);
    let selD = textureLoad(selDepthTex, sp, 0);
    let sceneD = textureLoad(sceneDepthTex, sp, 0);
    let occluded = hasDepth && (selD + 0.00015 < sceneD);
    let olCol = select(u_sc.color.rgb, u_sc.occludedColor.rgb, occluded);
    let olAlpha = select(u_sc.opacity, max(u_sc.params.x, 0.0), occluded);
    let cov = (1.0 - smoothstep(u_sc.outlineWidth - soft, u_sc.outlineWidth + soft, dist)) * olAlpha;
    rgb = mix(rgb, olCol, clamp(cov, 0.0, 1.0));
  }
  textureStore(dstColorTex, p, vec4f(max(rgb, vec3f(0.0)), base.a));
}
`;

function toLinRgb3(c, fallback) {
  if (Array.isArray(c) || ArrayBuffer.isView(c)) return [Number(c[0]) || 0, Number(c[1]) || 0, Number(c[2]) || 0];
  if (typeof c === 'string' || typeof c === 'number' || (c && typeof c === 'object')) {
    const lin = parseColorLinear(c);
    return [lin[0], lin[1], lin[2]];
  }
  return [...fallback];
}

export class SelectionOutlinePass {
  constructor(device, widthOrOpts = 1280, height = 720, maybeOpts = null) {
    const isOptsObj = widthOrOpts && typeof widthOrOpts === 'object';
    const opts = isOptsObj ? widthOrOpts : (maybeOpts ?? {});
    this.device = device;
    this.disposed = false;
    this.width = Math.max(16, (isOptsObj ? (opts.width ?? 1280) : widthOrOpts) | 0);
    this.height = Math.max(16, (isOptsObj ? (opts.height ?? 720) : height) | 0);
    this.ids = new Set();
    this.color = [1.0, 0.42, 0.02]; // '#ffaa22' linear
    this.occludedColor = [...this.color];
    this.outlineWidth = 2.5;
    this.opacity = 1.0;
    this.occludedOpacity = 0.28;
    this.fillOpacity = 0.08;
    this.aaSoftness = 0.65;
    this.configure(opts);

    this.uniSlots = MAX_JFA_STEPS + 2;
    this.uniBuf = device.createBuffer({
      size: STRIDE * this.uniSlots,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniData = new ArrayBuffer(STRIDE * this.uniSlots);

    this.fallbackDepthTex = device.createTexture({
      size: [1, 1, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.fallbackDepthView = this.fallbackDepthTex.createView({ dimension: '2d' });

    const C = GPUShaderStage.COMPUTE;
    const mkBgl = (entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })) });
    const stoU32 = { storageTexture: { access: 'write-only', format: 'r32uint', viewDimension: '2d' } };
    const stoF16 = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };

    this.bglSeed = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'uint', viewDimension: '2d' } },
      stoU32,
    ]);
    this.bglStep = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'uint', viewDimension: '2d' } },
      stoU32,
    ]);
    this.bglComp = mkBgl([
      { buffer: { type: 'uniform' } },
      { texture: { sampleType: 'float', viewDimension: '2d' } },
      { texture: { sampleType: 'uint', viewDimension: '2d' } },
      { texture: { sampleType: 'uint', viewDimension: '2d' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      { texture: { sampleType: 'depth', viewDimension: '2d' } },
      stoF16,
    ]);

    const mkPipe = (bgl, code, entryPoint) => device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint },
    });
    this.pSeed = mkPipe(this.bglSeed, SELECTION_SEED_WGSL, 'cs_sel_seed');
    this.pStep = mkPipe(this.bglStep, JFA_STEP_WGSL, 'cs_jfa_step');
    this.pComp = mkPipe(this.bglComp, SELECTION_COMPOSITE_WGSL, 'cs_sel_composite');

    this.maskTex = null; this.maskView = null;
    this.selDepthTex = null; this.selDepthView = null;
    this.jfaTex = [null, null]; this.jfaView = [null, null];
    this.outTex = null; this.outView = null;
    this.allocateTargets();
  }

  get hasSelection() { return this.ids.size > 0; }

  configure(opts = {}) {
    if (!opts || typeof opts !== 'object') return;
    if (opts.color != null) this.color = toLinRgb3(opts.color, this.color);
    if (opts.occludedColor != null) this.occludedColor = toLinRgb3(opts.occludedColor, this.color);
    else if (opts.color != null) this.occludedColor = [...this.color];
    if (opts.width != null || opts.outlineWidth != null) this.outlineWidth = Math.max(0, Math.min(32, Number(opts.width ?? opts.outlineWidth) || 0));
    if (opts.opacity != null) this.opacity = Math.max(0, Math.min(1, Number(opts.opacity)));
    if (opts.occludedOpacity != null || opts.occludedAlpha != null) this.occludedOpacity = Math.max(0, Math.min(1, Number(opts.occludedOpacity ?? opts.occludedAlpha)));
    if (opts.fillOpacity != null) this.fillOpacity = Math.max(0, Math.min(1, Number(opts.fillOpacity)));
    if (opts.aaSoftness != null) this.aaSoftness = Math.max(0.25, Number(opts.aaSoftness) || 0.65);
  }

  setSelection(ids, opts = null) {
    this.ids.clear();
    if (ids != null) {
      const list = typeof ids === 'string' ? [ids] : [...ids];
      for (const id of list) if (id != null && id !== '') this.ids.add(String(id));
    }
    if (opts) this.configure(opts);
    return this.ids.size;
  }

  allocateTargets() {
    const kill = (t) => { try { t?.destroy(); } catch { /* gone with device */ } };
    kill(this.maskTex); kill(this.selDepthTex);
    kill(this.jfaTex[0]); kill(this.jfaTex[1]); kill(this.outTex);
    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.maskTex = this.device.createTexture({
      label: 'selection-mask-r32uint',
      size: [this.width, this.height, 1],
      format: 'r32uint',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.maskView = this.maskTex.createView({ dimension: '2d' });
    this.selDepthTex = this.device.createTexture({
      label: 'selection-depth',
      size: [this.width, this.height, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.selDepthView = this.selDepthTex.createView({ dimension: '2d' });
    for (let i = 0; i < 2; i++) {
      this.jfaTex[i] = this.device.createTexture({
        label: `selection-jfa-${i}`,
        size: [this.width, this.height, 1],
        format: 'r32uint',
        usage: STO,
      });
      this.jfaView[i] = this.jfaTex[i].createView({ dimension: '2d' });
    }
    this.outTex = this.device.createTexture({
      label: 'selection-out-rgba16f',
      size: [this.width, this.height, 1],
      format: 'rgba16float',
      usage: STO | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    this.outView = this.outTex.createView({ dimension: '2d' });
  }

  resize(width, height) {
    const w = Math.max(16, width | 0);
    const h = Math.max(16, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.allocateTargets();
  }

  execute(encoder, params = {}) {
    if (this.disposed) return null;
    if (params.opts) this.configure(params.opts);
    const activeIds = params.ids ?? this.ids;
    const count = activeIds instanceof Set ? activeIds.size : (Array.isArray(activeIds) ? activeIds.length : 0);
    if (count === 0) return null;

    const w = Math.max(16, (params.width ?? this.width) | 0);
    const h = Math.max(16, (params.height ?? this.height) | 0);
    if (w !== this.width || h !== this.height) this.resize(w, h);
    const activeW = Math.min(this.width, Math.max(1, (params.drsW ?? this.width) | 0));
    const activeH = Math.min(this.height, Math.max(1, (params.drsH ?? this.height) | 0));

    if (typeof params.drawSelected === 'function') {
      params.drawSelected(encoder, this.maskView, this.selDepthView);
    }

    const widthPx = Math.max(0.5, this.outlineWidth);
    const steps = computeJfaSteps(Math.max(2, Math.ceil(widthPx * 2))).slice(0, MAX_JFA_STEPS);

    const su = new Uint32Array(this.uniData, 0, 4);
    su[0] = activeW; su[1] = activeH; su[2] = 0; su[3] = 0;
    for (let i = 0; i < steps.length; i++) {
      const u32 = new Uint32Array(this.uniData, (1 + i) * STRIDE, 4);
      const i32 = new Int32Array(this.uniData, (1 + i) * STRIDE, 4);
      u32[0] = activeW; u32[1] = activeH; i32[2] = steps[i]; u32[3] = 0;
    }
    const compSlot = MAX_JFA_STEPS + 1;
    const cu = new Uint32Array(this.uniData, compSlot * STRIDE, 16);
    const cf = new Float32Array(this.uniData, compSlot * STRIDE, 16);
    cu[0] = activeW; cu[1] = activeH;
    cf[2] = this.outlineWidth; cf[3] = this.opacity;
    cf[4] = this.color[0]; cf[5] = this.color[1]; cf[6] = this.color[2]; cf[7] = 1.0;
    cf[8] = this.occludedColor[0]; cf[9] = this.occludedColor[1]; cf[10] = this.occludedColor[2]; cf[11] = 1.0;
    cf[12] = this.occludedOpacity; cf[13] = this.fillOpacity; cf[14] = params.depthView ? 1.0 : 0.0; cf[15] = this.aaSoftness;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const gx = Math.ceil(activeW / 8);
    const gy = Math.ceil(activeH / 8);
    const pass = encoder.beginComputePass({ label: 'post-selection-jfa' });

    // 1. Seed silhouette edge from selection r32uint mask
    pass.setPipeline(this.pSeed);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglSeed,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 16 } },
        { binding: 1, resource: this.maskView },
        { binding: 2, resource: this.jfaView[0] },
      ],
    }));
    pass.dispatchWorkgroups(gx, gy, 1);

    // 2. Reuse existing r32uint JFA ping-pong steps
    let srcIdx = 0;
    pass.setPipeline(this.pStep);
    for (let i = 0; i < steps.length; i++) {
      const dstIdx = 1 - srcIdx;
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bglStep,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: (1 + i) * STRIDE, size: 16 } },
          { binding: 1, resource: this.jfaView[srcIdx] },
          { binding: 2, resource: this.jfaView[dstIdx] },
        ],
      }));
      pass.dispatchWorkgroups(gx, gy, 1);
      srcIdx = dstIdx;
    }

    // 3. Composite AA selection outline + occluded X-ray tint
    pass.setPipeline(this.pComp);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bglComp,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: compSlot * STRIDE, size: 64 } },
        { binding: 1, resource: params.colorView },
        { binding: 2, resource: this.jfaView[srcIdx] },
        { binding: 3, resource: this.maskView },
        { binding: 4, resource: this.selDepthView },
        { binding: 5, resource: params.depthView ?? this.fallbackDepthView },
        { binding: 6, resource: this.outView },
      ],
    }));
    pass.dispatchWorkgroups(gx, gy, 1);
    pass.end();

    if (params.colorTex && params.colorTex !== this.outTex && typeof encoder.copyTextureToTexture === 'function') {
      encoder.copyTextureToTexture({ texture: this.outTex }, { texture: params.colorTex }, [activeW, activeH, 1]);
    }

    return {
      outputTex: this.outTex,
      outputView: this.outView,
      maskView: this.maskView,
      selDepthView: this.selDepthView,
      seedView: this.jfaView[srcIdx],
      steps,
      seedFormat: 'r32uint',
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    this.ids.clear();
    for (const r of [this.maskTex, this.selDepthTex, this.jfaTex[0], this.jfaTex[1], this.outTex, this.fallbackDepthTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
    this.maskTex = this.maskView = this.selDepthTex = this.selDepthView = this.outTex = this.outView = this.fallbackDepthTex = this.fallbackDepthView = this.uniBuf = null;
    this.jfaTex[0] = this.jfaTex[1] = this.jfaView[0] = this.jfaView[1] = null;
  }
}

export function createSelectionOutlinePass(device, width, height, opts) {
  return new SelectionOutlinePass(device, width, height, opts);
}
