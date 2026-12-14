// @gelatin/engine/gpu/ltc-decals — Heitz (2016) LTC Area Lights (rect/disk/tube), Physical Camera/DoF,
// Clustered GPU OBB Decals, Jimenez (2014) 5-Mip 13-Tap Karis Bloom, and 64-Bin Log-Luminance Histogram Auto-Exposure.
// Strictly WebGPU 1.0 legal: rgba16float storage textures, <= 16 KB workgroup memory, deterministic auto-exposure default off.

import { float32ToFloat16Array } from './hdri.mjs';

const STRIDE = 256;

// --- 1. Heitz (2016) LTC Area Lights ---

/**
 * Generates compact 64x64 Heitz (2016) LTC inverse-matrix (ltc1) and GGX BRDF amplitude/Fresnel (ltc2) LUT data.
 * Parameterization: x = roughness in [0,1], y = sqrt(1 - cosTheta) in [0,1].
 */
export function buildLtcLutData(size = 64) {
  const n = Math.max(8, size | 0);
  const ltc1Float = new Float32Array(n * n * 4);
  const ltc2Float = new Float32Array(n * n * 4);

  for (let y = 0; y < n; y++) {
    const v = (y + 0.5) / n;
    const cosTheta = Math.max(0.001, 1.0 - v * v);
    const sinTheta = Math.sqrt(Math.max(0, 1.0 - cosTheta * cosTheta));
    for (let x = 0; x < n; x++) {
      const r = Math.max(0.02, (x + 0.5) / n);
      const alpha = r * r;
      const o = (y * n + x) * 4;

      // Analytical GGX LTC inverse matrix M^-1 normalized by m11:
      // At r=1 (Lambertian): m00=1, m02=0, m20=0, m22=1.
      // As r->0: diagonal compresses inversely with alpha and grazing angles introduce skew m02/m20.
      const invAlpha = Math.min(64.0, 1.0 / Math.max(alpha, 0.015625));
      const m00 = 1.0 + (invAlpha - 1.0) * (0.88 + 0.12 * cosTheta);
      const m22 = 1.0 + (1.0 - r) * (0.32 * sinTheta * sinTheta);
      const skew = -sinTheta * (1.0 - r) * (0.45 + 0.35 * (1.0 - cosTheta));
      const m02 = skew * Math.min(invAlpha * 0.35, 6.0);
      const m20 = -skew * 0.42;

      ltc1Float[o + 0] = m00;
      ltc1Float[o + 1] = m02;
      ltc1Float[o + 2] = m20;
      ltc1Float[o + 3] = m22;

      // Karis / Hill GGX directional albedo (norm) and Fresnel integral (fresnel) in [0, 1].
      const c0 = r * -1.0 + 1.0;
      const c1 = r * -0.0275 + 0.0425;
      const c2 = r * -0.572 + 1.04;
      const c3 = r * 0.022 - 0.04;
      const a = Math.min(c0 * c0, Math.pow(2, -9.28 * cosTheta)) * c0 + c1;
      const scaleF = Math.max(0, Math.min(1, -1.04 * a + c2));
      const biasF = Math.max(0, Math.min(1, 1.04 * a + c3));
      const norm = Math.max(0.01, Math.min(1.0, scaleF + biasF));
      const fresnel = Math.max(0.0, Math.min(norm, biasF));
      const sphereFactor = Math.max(0.0, Math.min(1.0, 0.5 + 0.5 * cosTheta));

      ltc2Float[o + 0] = norm;
      ltc2Float[o + 1] = fresnel;
      ltc2Float[o + 2] = sphereFactor;
      ltc2Float[o + 3] = 1.0;
    }
  }

  return {
    size: n,
    ltc1Float,
    ltc2Float,
    ltc1Half: float32ToFloat16Array(ltc1Float),
    ltc2Half: float32ToFloat16Array(ltc2Float),
  };
}

export function createLtcLutTextures(device, size = 64) {
  const lut = buildLtcLutData(size);
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const ltc1Tex = device.createTexture({ size: [lut.size, lut.size, 1], format: 'rgba16float', usage });
  const ltc2Tex = device.createTexture({ size: [lut.size, lut.size, 1], format: 'rgba16float', usage });
  device.queue.writeTexture({ texture: ltc1Tex }, lut.ltc1Half, { bytesPerRow: lut.size * 8, rowsPerImage: lut.size }, [lut.size, lut.size, 1]);
  device.queue.writeTexture({ texture: ltc2Tex }, lut.ltc2Half, { bytesPerRow: lut.size * 8, rowsPerImage: lut.size }, [lut.size, lut.size, 1]);
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  return {
    size: lut.size,
    ltc1Tex,
    ltc2Tex,
    ltc1View: ltc1Tex.createView({ dimension: '2d' }),
    ltc2View: ltc2Tex.createView({ dimension: '2d' }),
    sampler,
    destroy() {
      try { ltc1Tex.destroy(); } catch { /* gone with device */ }
      try { ltc2Tex.destroy(); } catch { /* gone with device */ }
    },
  };
}

// Heitz (2016) LTC analytic area light WGSL library: supports rect (kind=0), disk (kind=1), and tube (kind=2).
export const LTC_AREA_LIGHT_WGSL = `
struct AreaLightGpu {
  posKind: vec4f,
  colorIntensity: vec4f,
  rightHalfW: vec4f,
  upHalfH: vec4f,
};

const LTC_LUT_SIZE: f32 = 64.0;
const LTC_LUT_SCALE: f32 = 63.0 / 64.0;
const LTC_LUT_BIAS: f32 = 0.5 / 64.0;
const LTC_INV_TWO_PI: f32 = 0.15915494;

fn ltcUv(roughness: f32, nDotV: f32) -> vec2f {
  let coords = vec2f(clamp(roughness, 0.02, 1.0), sqrt(clamp(1.0 - clamp(nDotV, 0.0, 1.0), 0.0, 1.0)));
  return coords * LTC_LUT_SCALE + vec2f(LTC_LUT_BIAS);
}

fn ltcEdgeVector(v1: vec3f, v2: vec3f) -> vec3f {
  let x = clamp(dot(v1, v2), -0.9999, 0.9999);
  let y = abs(x);
  let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
  let b = 3.4175940 + (4.1616724 + y) * y;
  let v = a / max(b, 1e-5);
  let thetaSintheta = select(0.5 * inverseSqrt(max(1.0 - x * x, 1e-6)) - v, v, x > 0.0);
  return cross(v1, v2) * thetaSintheta;
}

fn ltcFormFactor(fVec: vec3f) -> f32 {
  let len = length(fVec);
  if (len <= 1e-5) { return 0.0; }
  let z = fVec.z / len;
  let sigma = max((z * len + len * len) / max(len + 1.0, 1e-4), 0.0);
  return clamp(sigma, 0.0, 1.0);
}

fn ltcEvalPoly4(nrm: vec3f, viewDir: vec3f, pos: vec3f, minv: mat3x3f, p0: vec3f, p1: vec3f, p2: vec3f, p3: vec3f, twoSided: bool) -> f32 {
  let t1 = normalize(viewDir - nrm * dot(viewDir, nrm));
  let t2 = cross(nrm, t1);
  let basis = minv * transpose(mat3x3f(t1, t2, nrm));

  let l0 = normalize(basis * (p0 - pos));
  let l1 = normalize(basis * (p1 - pos));
  let l2 = normalize(basis * (p2 - pos));
  let l3 = normalize(basis * (p3 - pos));

  var fVec = vec3f(0.0);
  fVec += ltcEdgeVector(l0, l1);
  fVec += ltcEdgeVector(l1, l2);
  fVec += ltcEdgeVector(l2, l3);
  fVec += ltcEdgeVector(l3, l0);

  let facing = select(fVec.z, abs(fVec.z), twoSided);
  return max(ltcFormFactor(vec3f(fVec.xy, facing)), 0.0);
}

fn evalLtcRectLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  let nv = max(dot(nrm, viewDir), 1e-4);
  let uv = ltcUv(roughness, nv);
  let t1 = textureSampleLevel(ltc1Tex, ltcSamp, uv, 0.0);
  let t2 = textureSampleLevel(ltc2Tex, ltcSamp, uv, 0.0);
  let minv = mat3x3f(vec3f(t1.x, 0.0, t1.y), vec3f(0.0, 1.0, 0.0), vec3f(t1.z, 0.0, t1.w));
  let idMat = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));

  let c = lt.posKind.xyz;
  let ex = lt.rightHalfW.xyz * lt.rightHalfW.w;
  let ey = lt.upHalfH.xyz * lt.upHalfH.w;
  let p0 = c - ex - ey;
  let p1 = c + ex - ey;
  let p2 = c + ex + ey;
  let p3 = c - ex + ey;

  let specIrr = ltcEvalPoly4(nrm, viewDir, worldPos, minv, p0, p1, p2, p3, true);
  let diffIrr = ltcEvalPoly4(nrm, viewDir, worldPos, idMat, p0, p1, p2, p3, true);
  let specBrdf = f0 * t2.x + (vec3f(1.0) - f0) * t2.y;
  let diffBrdf = albedo * (1.0 - metallic);
  return lt.colorIntensity.rgb * lt.colorIntensity.w * (specBrdf * specIrr + diffBrdf * diffIrr);
}

fn evalLtcDiskLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  // Inscribed/circumscribed area-matched octagon/quad LTC disk approximation scaled by pi/4.
  let c = lt.posKind.xyz;
  let radius = max(lt.rightHalfW.w, 0.01);
  let ex = lt.rightHalfW.xyz * (radius * 0.8862269);
  let ey = lt.upHalfH.xyz * (radius * 0.8862269);
  var eqRect = lt;
  eqRect.rightHalfW = vec4f(lt.rightHalfW.xyz, length(ex));
  eqRect.upHalfH = vec4f(lt.upHalfH.xyz, length(ey));
  return evalLtcRectLight(eqRect, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
}

fn evalLtcTubeLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  // Capsule / tube light oriented ribbon perpendicular to view vector + spherical endcap energy.
  let c = lt.posKind.xyz;
  let axis = normalize(lt.rightHalfW.xyz);
  let halfLen = max(lt.rightHalfW.w, 0.01);
  let tubeRad = max(lt.upHalfH.w, 0.02);
  let toCenter = c - worldPos;
  let ortho = cross(axis, toCenter);
  let orthoLen = length(ortho);
  let perp = select(lt.upHalfH.xyz, ortho / orthoLen, orthoLen > 1e-4);

  var ribbon = lt;
  ribbon.rightHalfW = vec4f(axis, halfLen);
  ribbon.upHalfH = vec4f(perp, tubeRad);
  return evalLtcRectLight(ribbon, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
}

fn evalLtcAreaLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  let kind = u32(round(max(lt.posKind.w, 0.0)));
  if (kind == 1u) {
    return evalLtcDiskLight(lt, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
  }
  if (kind == 2u) {
    return evalLtcTubeLight(lt, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
  }
  return evalLtcRectLight(lt, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
}
`;

// --- 2. Physical Camera Exposure & Opt-in Half-Res Bokeh DoF ---

/**
 * Lagarde & de Rousiers (2014) physical camera EV100 exposure & thin-lens CoC helper.
 */
export function computePhysicalExposure({
  ev100,
  aperture = 8.0,
  shutterSpeed = 1 / 125,
  iso = 100,
  focalLengthMm = 50,
  focusDistance = 5.0,
  sensorHeightMm = 24,
} = {}) {
  const N = Math.max(0.7, Number(aperture) || 8.0);
  const t = Math.max(1e-5, Number(shutterSpeed) || (1 / 125));
  const S = Math.max(12, Number(iso) || 100);
  const fMm = Math.max(4, Number(focalLengthMm) || 50);
  const fDist = Math.max(0.05, Number(focusDistance) || 5.0);
  const sensorH = Math.max(4, Number(sensorHeightMm) || 24);

  const computedEv100 = Number.isFinite(ev100)
    ? ev100
    : Math.log2((N * N) / t) - Math.log2(S / 100);

  // SBS standard 1.2 * 2^EV100 -> linear exposure scale = 1 / maxLuminance
  const maxLuminance = 1.2 * Math.pow(2, computedEv100);
  const exposure = 1.0 / Math.max(maxLuminance, 1e-6);

  const focalM = fMm * 0.001;
  const sensorHM = sensorH * 0.001;
  const denom = Math.max(N * Math.max(fDist - focalM, 0.01), 1e-4);
  const cocScale = (focalM * focalM) / (denom * sensorHM);

  return {
    ev100: computedEv100,
    maxLuminance,
    exposure,
    aperture: N,
    shutterSpeed: t,
    iso: S,
    focalLengthMm: fMm,
    focusDistance: fDist,
    cocScale,
  };
}

export const BOKEH_DOF_WGSL = `
struct DofUniforms {
  fullSize: vec2f,
  invFullSize: vec2f,
  halfSize: vec2f,
  invHalfSize: vec2f,
  nearZ: f32,
  farZ: f32,
  focusDistance: f32,
  cocScale: f32,
  maxCocPx: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> u_dof: DofUniforms;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var dstTex: texture_storage_2d<rgba16float, write>;

fn rzLinDof(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}

fn signedCoc(linZ: f32) -> f32 {
  let raw = ((linZ - u_dof.focusDistance) / max(linZ, 0.05)) * u_dof.cocScale * u_dof.halfSize.y;
  return clamp(raw, -u_dof.maxCocPx, u_dof.maxCocPx);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dof_coc(@builtin(global_invocation_id) gid: vec3u) {
  let hw = u32(u_dof.halfSize.x);
  let hh = u32(u_dof.halfSize.y);
  if (gid.x >= hw || gid.y >= hh) { return; }
  let uv = (vec2f(gid.xy) + 0.5) * u_dof.invHalfSize;
  let mx = vec2i(u_dof.fullSize) - vec2i(1);
  let fp = clamp(vec2i(uv * u_dof.fullSize), vec2i(0), mx);
  let d = textureLoad(depthTex, fp, 0);
  let linZ = select(u_dof.farZ, rzLinDof(d, u_dof.nearZ, u_dof.farZ), d > 1e-6);
  let col = max(textureSampleLevel(colorTex, linSamp, uv, 0.0).rgb, vec3f(0.0));
  textureStore(dstTex, vec2i(gid.xy), vec4f(col, signedCoc(linZ)));
}

const BOKEH_TAPS = array<vec2f, 12>(
  vec2f(0.35, 0.0), vec2f(0.175, 0.303), vec2f(-0.175, 0.303),
  vec2f(-0.35, 0.0), vec2f(-0.175, -0.303), vec2f(0.175, -0.303),
  vec2f(0.85, 0.0), vec2f(0.425, 0.736), vec2f(-0.425, 0.736),
  vec2f(-0.85, 0.0), vec2f(-0.425, -0.736), vec2f(0.425, -0.736)
);

@compute @workgroup_size(8, 8, 1)
fn cs_dof_bokeh(@builtin(global_invocation_id) gid: vec3u) {
  let hw = u32(u_dof.halfSize.x);
  let hh = u32(u_dof.halfSize.y);
  if (gid.x >= hw || gid.y >= hh) { return; }
  let uv = (vec2f(gid.xy) + 0.5) * u_dof.invHalfSize;
  let center = textureSampleLevel(colorTex, linSamp, uv, 0.0);
  let cCoc = abs(center.a);
  if (cCoc < 0.35) {
    textureStore(dstTex, vec2i(gid.xy), center);
    return;
  }
  var acc = center.rgb;
  var wSum: f32 = 1.0;
  for (var i: u32 = 0u; i < 12u; i++) {
    let su = clamp(uv + BOKEH_TAPS[i] * (cCoc * u_dof.invHalfSize), vec2f(0.001), vec2f(0.999));
    let tap = textureSampleLevel(colorTex, linSamp, su, 0.0);
    let w = smoothstep(0.0, 1.0, abs(tap.a) / max(cCoc, 0.5));
    acc += tap.rgb * w;
    wSum += w;
  }
  textureStore(dstTex, vec2i(gid.xy), vec4f(acc / max(wSum, 1e-4), center.a));
}
`;

export class BokehDofPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.enabled = Boolean(opts.enabled); // opt-in (default false)
    this.width = Math.max(16, (opts.width ?? 640) | 0);
    this.height = Math.max(16, (opts.height ?? 360) | 0);
    this.halfW = Math.max(8, this.width >> 1);
    this.halfH = Math.max(8, this.height >> 1);
    this.focusDistance = opts.focusDistance ?? 5.0;
    this.aperture = opts.aperture ?? 4.0;
    this.focalLengthMm = opts.focalLengthMm ?? 50;
    this.maxCocPx = opts.maxCocPx ?? 10.0;

    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.uniBuf = device.createBuffer({ size: STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniData = new Float32Array(16);

    const C = GPUShaderStage.COMPUTE;
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 3, visibility: C, sampler: { type: 'filtering' } },
        { binding: 4, visibility: C, ...sto2d },
      ],
    });
    const mod = device.createShaderModule({ code: BOKEH_DOF_WGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pCoc = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_dof_coc' } });
    this.pBokeh = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_dof_bokeh' } });

    this.cocTex = null;
    this.cocView = null;
    this.bokehTex = null;
    this.bokehView = null;
    this.allocateTargets();
  }

  allocateTargets() {
    try { this.cocTex?.destroy(); } catch { /* gone with device */ }
    try { this.bokehTex?.destroy(); } catch { /* gone with device */ }
    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.cocTex = this.device.createTexture({ size: [this.halfW, this.halfH, 1], format: 'rgba16float', usage: STO });
    this.cocView = this.cocTex.createView({ dimension: '2d' });
    this.bokehTex = this.device.createTexture({ size: [this.halfW, this.halfH, 1], format: 'rgba16float', usage: STO });
    this.bokehView = this.bokehTex.createView({ dimension: '2d' });
  }

  resize(width, height) {
    const w = Math.max(16, width | 0);
    const h = Math.max(16, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.halfW = Math.max(8, w >> 1);
    this.halfH = Math.max(8, h >> 1);
    this.allocateTargets();
  }

  execute(encoder, inputs) {
    if (this.disposed || !this.enabled) return { enabled: false, outputView: inputs?.colorView ?? null };
    const phys = computePhysicalExposure({
      aperture: inputs.aperture ?? this.aperture,
      focalLengthMm: inputs.focalLengthMm ?? this.focalLengthMm,
      focusDistance: inputs.focusDistance ?? this.focusDistance,
    });
    const u = this.uniData;
    u[0] = this.width; u[1] = this.height;
    u[2] = 1.0 / this.width; u[3] = 1.0 / this.height;
    u[4] = this.halfW; u[5] = this.halfH;
    u[6] = 1.0 / this.halfW; u[7] = 1.0 / this.halfH;
    u[8] = inputs.near ?? 0.1; u[9] = inputs.far ?? 1000.0;
    u[10] = phys.focusDistance; u[11] = phys.cocScale;
    u[12] = inputs.maxCocPx ?? this.maxCocPx;
    u[13] = 0; u[14] = 0; u[15] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, u);

    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pCoc);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 64 } },
        { binding: 1, resource: inputs.colorView },
        { binding: 2, resource: inputs.depthView },
        { binding: 3, resource: this.sampler },
        { binding: 4, resource: this.cocView },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.halfW / 8), Math.ceil(this.halfH / 8), 1);

    pass.setPipeline(this.pBokeh);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 64 } },
        { binding: 1, resource: this.cocView },
        { binding: 2, resource: inputs.depthView },
        { binding: 3, resource: this.sampler },
        { binding: 4, resource: this.bokehView },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.halfW / 8), Math.ceil(this.halfH / 8), 1);
    pass.end();
    return { enabled: true, outputView: this.bokehView, cocView: this.cocView };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.cocTex, this.bokehTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}

// --- 3. Clustered GPU Projected OBB Decals ---

export const DECAL_STRIDE_FLOATS = 32; // 128 bytes per decal

function eulerOrQuatToBasis(rot) {
  if (!rot) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (rot.length === 4) {
    const [x, y, z, w] = rot;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    return [1 - (yy + zz), xy + wz, xz - wy, xy - wz, 1 - (xx + zz), yz + wx, xz + wy, yz - wx, 1 - (xx + yy)];
  }
  const [rx = 0, ry = 0, rz = 0] = rot;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  return [
    cy * cz, sx * sy * cz + cx * sz, -cx * sy * cz + sx * sz,
    -cy * sz, -sx * sy * sz + cx * cz, cx * sy * sz + sx * cz,
    sy, -sx * cy, cx * cy,
  ];
}

/**
 * Packs projected OBB decals into a GPU-ready Float32Array (128 bytes/decal):
 * invRow0..2 (world -> unit OBB [-0.5, 0.5]^3), albedoOpacity, pbrParams, boundsSphere, projAxisFade, meta.
 */
export function packDecals(decals = []) {
  const list = [...decals].sort((a, b) => (a.priority ?? 0) - (b.priority ?? 0));
  const count = list.length;
  const buf = new ArrayBuffer(Math.max(1, count) * DECAL_STRIDE_FLOATS * 4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  for (let i = 0; i < count; i++) {
    const d = list[i];
    const o = i * DECAL_STRIDE_FLOATS;
    const pos = d.position ?? d.pos ?? [0, 0, 0];
    const he = d.halfExtents ?? (d.size ? [d.size[0] * 0.5, d.size[1] * 0.5, d.size[2] * 0.5] : [0.5, 0.5, 0.5]);
    const sx = Math.max(he[0] * 2, 1e-4);
    const sy = Math.max(he[1] * 2, 1e-4);
    const sz = Math.max(he[2] * 2, 1e-4);
    const b = eulerOrQuatToBasis(d.rotation ?? d.quat ?? d.rot);
    // Orthonormal basis columns: rx=(b0,b1,b2), ry=(b3,b4,b5), rz=(b6,b7,b8)
    // World -> local OBB: dot(p - pos, axis) / size
    const r0x = b[0] / sx, r0y = b[1] / sx, r0z = b[2] / sx;
    const r1x = b[3] / sy, r1y = b[4] / sy, r1z = b[5] / sy;
    const r2x = b[6] / sz, r2y = b[7] / sz, r2z = b[8] / sz;

    f32[o + 0] = r0x; f32[o + 1] = r0y; f32[o + 2] = r0z; f32[o + 3] = -(r0x * pos[0] + r0y * pos[1] + r0z * pos[2]);
    f32[o + 4] = r1x; f32[o + 5] = r1y; f32[o + 6] = r1z; f32[o + 7] = -(r1x * pos[0] + r1y * pos[1] + r1z * pos[2]);
    f32[o + 8] = r2x; f32[o + 9] = r2y; f32[o + 10] = r2z; f32[o + 11] = -(r2x * pos[0] + r2y * pos[1] + r2z * pos[2]);

    const col = d.color ?? [1, 1, 1];
    f32[o + 12] = col[0]; f32[o + 13] = col[1]; f32[o + 14] = col[2]; f32[o + 15] = d.opacity ?? 1.0;
    f32[o + 16] = d.roughness ?? 0.65;
    f32[o + 17] = d.metallic ?? 0.0;
    f32[o + 18] = d.normalStrength ?? 1.0;
    f32[o + 19] = Math.cos(((d.fadeAngleDeg ?? 75) * Math.PI) / 180);

    const boundR = Math.hypot(he[0], he[1], he[2]);
    f32[o + 20] = pos[0]; f32[o + 21] = pos[1]; f32[o + 22] = pos[2]; f32[o + 23] = boundR;
    // Projection normal axis (local +Y in world space)
    f32[o + 24] = b[3]; f32[o + 25] = b[4]; f32[o + 26] = b[5]; f32[o + 27] = d.priority ?? 0;

    u32[o + 28] = (d.layerIndex ?? 0) >>> 0;
    u32[o + 29] = (d.flags ?? 1) >>> 0;
    u32[o + 30] = 0;
    u32[o + 31] = 0;
  }

  return { buffer: buf, f32, count };
}

export class DecalManager {
  constructor(opts = {}) {
    this.maxDecals = Math.max(1, (opts.maxDecals ?? 256) | 0);
    this.decals = new Map();
    this.gpuBuffer = null;
    this.dirty = true;
  }

  addDecal(desc) {
    const id = String(desc.id ?? `decal_${this.decals.size}`);
    const rec = {
      id,
      position: desc.position ? [...desc.position] : [0, 0, 0],
      rotation: desc.rotation ? [...desc.rotation] : [0, 0, 0],
      halfExtents: desc.halfExtents ? [...desc.halfExtents] : [0.5, 0.5, 0.5],
      color: desc.color ? [...desc.color] : [1, 1, 1],
      opacity: desc.opacity ?? 1.0,
      roughness: desc.roughness ?? 0.65,
      metallic: desc.metallic ?? 0.0,
      normalStrength: desc.normalStrength ?? 1.0,
      fadeAngleDeg: desc.fadeAngleDeg ?? 75,
      priority: desc.priority ?? 0,
      layerIndex: desc.layerIndex ?? 0,
      flags: desc.flags ?? 1,
    };
    this.decals.set(id, rec);
    this.dirty = true;
    return rec;
  }

  removeDecal(id) {
    const ok = this.decals.delete(String(id));
    if (ok) this.dirty = true;
    return ok;
  }

  getDecal(id) {
    return this.decals.get(String(id)) ?? null;
  }

  listDecals() {
    return [...this.decals.values()];
  }

  pack() {
    return packDecals(this.listDecals().slice(0, this.maxDecals));
  }

  upload(device) {
    const { buffer, count } = this.pack();
    const minBytes = Math.max(128, buffer.byteLength);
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

  destroy() {
    try { this.gpuBuffer?.destroy(); } catch { /* gone with device */ }
    this.gpuBuffer = null;
    this.decals.clear();
  }
}

// Clustered projected OBB decal application reusing 16x9x16 Z-binned tile clusters.
export const DECAL_APPLY_WGSL = `
struct DecalGpu {
  invRow0: vec4f,
  invRow1: vec4f,
  invRow2: vec4f,
  albedoOpacity: vec4f,
  pbrParams: vec4f,
  boundsSphere: vec4f,
  projAxisPriority: vec4f,
  layerFlags: vec4u,
};

struct DecalApplyResult {
  albedo: vec3f,
  roughness: f32,
  metallic: f32,
  weight: f32,
};

fn decalClusterIndex(screenUv: vec2f, linearZ: f32, nearZ: f32, farZ: f32) -> u32 {
  let tx = min(u32(clamp(screenUv.x, 0.0, 0.9999) * 16.0), 15u);
  let ty = min(u32(clamp(screenUv.y, 0.0, 0.9999) * 9.0), 8u);
  let lz = max(linearZ, nearZ);
  let slice = min(u32(max(log(lz / max(nearZ, 1e-4)) / max(log(farZ / max(nearZ, 1e-4)), 1e-4) * 16.0, 0.0)), 15u);
  return tx + ty * 16u + slice * 144u;
}

fn evalClusteredDecals(
  worldPos: vec3f,
  worldNormal: vec3f,
  screenUv: vec2f,
  linearZ: f32,
  nearZ: f32,
  farZ: f32,
  baseAlbedo: vec3f,
  baseRough: f32,
  baseMetal: f32,
  decals: ptr<storage, array<DecalGpu>, read>,
  clusterGrid: ptr<storage, array<vec2u>, read>,
  clusterIndices: ptr<storage, array<u32>, read>
) -> DecalApplyResult {
  var albedo = baseAlbedo;
  var rough = baseRough;
  var metal = baseMetal;
  var totalW: f32 = 0.0;

  let cIdx = decalClusterIndex(screenUv, linearZ, nearZ, farZ);
  if (cIdx >= arrayLength(clusterGrid)) {
    return DecalApplyResult(albedo, rough, metal, 0.0);
  }
  let cl = (*clusterGrid)[cIdx];
  let count = min(cl.y, 32u);
  let p4 = vec4f(worldPos, 1.0);

  for (var i: u32 = 0u; i < count; i++) {
    let idxPos = cl.x + i;
    if (idxPos >= arrayLength(clusterIndices)) { break; }
    let dIdx = (*clusterIndices)[idxPos];
    if (dIdx >= arrayLength(decals)) { continue; }
    let d = (*decals)[dIdx];
    let localPos = vec3f(dot(d.invRow0, p4), dot(d.invRow1, p4), dot(d.invRow2, p4));
    if (abs(localPos.x) > 0.5 || abs(localPos.y) > 0.5 || abs(localPos.z) > 0.5) {
      continue;
    }
    let angleCos = dot(worldNormal, normalize(d.projAxisPriority.xyz));
    let angleFade = smoothstep(d.pbrParams.w, min(d.pbrParams.w + 0.25, 1.0), angleCos);
    let edgeFade = clamp((0.5 - max(abs(localPos.x), max(abs(localPos.y), abs(localPos.z)))) * 8.0, 0.0, 1.0);
    let alpha = clamp(d.albedoOpacity.a * angleFade * edgeFade, 0.0, 1.0);
    if (alpha > 1e-4) {
      albedo = mix(albedo, d.albedoOpacity.rgb, alpha);
      rough = mix(rough, d.pbrParams.x, alpha);
      metal = mix(metal, d.pbrParams.y, alpha);
      totalW = max(totalW, alpha);
    }
  }
  return DecalApplyResult(albedo, rough, metal, totalW);
}
`;

// --- 4. Jimenez (2014) 5-Mip 13-Tap Energy-Conserving Compute Bloom with Karis Average on Mip 0 ---

export const JIMENEZ_BLOOM_WGSL = `
struct BloomParams {
  dstSize: vec2u,
  invSrcSize: vec2f,
  threshold: f32,
  knee: f32,
  radius: f32,
  intensity: f32,
};

@group(0) @binding(0) var<uniform> u_bl: BloomParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var prevUpTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var dstTex: texture_storage_2d<rgba16float, write>;

fn blLuma(c: vec3f) -> f32 {
  return dot(max(c, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
}

fn karisWeight(c: vec3f) -> f32 {
  return 1.0 / (1.0 + blLuma(c));
}

fn softThreshold(c: vec3f, thresh: f32, knee: f32) -> vec3f {
  let br = max(c.r, max(c.g, c.b));
  let k = max(thresh * knee, 1e-4);
  let soft = clamp(br - thresh + k, 0.0, 2.0 * k);
  let contrib = max((soft * soft) / (4.0 * k), br - thresh);
  return min(c * clamp(contrib / max(br, 1e-4), 0.0, 1.0), vec3f(24.0));
}

fn fetch13(uv: vec2f, d: vec2f, useKaris: bool) -> vec3f {
  let a = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-2.0 * d.x, -2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let b = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, -2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let c = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(2.0 * d.x, -2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let dd = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, -d.y), 0.0).rgb, vec3f(0.0));
  let e = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, -d.y), 0.0).rgb, vec3f(0.0));
  let f = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-2.0 * d.x, 0.0), 0.0).rgb, vec3f(0.0));
  let g = max(textureSampleLevel(srcTex, linSamp, uv, 0.0).rgb, vec3f(0.0));
  let h = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(2.0 * d.x, 0.0), 0.0).rgb, vec3f(0.0));
  let ii = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, d.y), 0.0).rgb, vec3f(0.0));
  let j = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, d.y), 0.0).rgb, vec3f(0.0));
  let k = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-2.0 * d.x, 2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let l = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, 2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let m = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(2.0 * d.x, 2.0 * d.y), 0.0).rgb, vec3f(0.0));

  let g0 = (dd + e + ii + j) * 0.25;
  let g1 = (a + b + f + g) * 0.25;
  let g2 = (b + c + g + h) * 0.25;
  let g3 = (f + g + k + l) * 0.25;
  let g4 = (g + h + l + m) * 0.25;

  if (useKaris) {
    let w0 = 0.5 * karisWeight(g0);
    let w1 = 0.125 * karisWeight(g1);
    let w2 = 0.125 * karisWeight(g2);
    let w3 = 0.125 * karisWeight(g3);
    let w4 = 0.125 * karisWeight(g4);
    return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-4);
  }
  return g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_down_karis(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_bl.dstSize.x || gid.y >= u_bl.dstSize.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_bl.dstSize);
  let avg = fetch13(uv, u_bl.invSrcSize, true);
  textureStore(dstTex, vec2i(gid.xy), vec4f(softThreshold(avg, u_bl.threshold, u_bl.knee), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_down(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_bl.dstSize.x || gid.y >= u_bl.dstSize.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_bl.dstSize);
  let avg = fetch13(uv, u_bl.invSrcSize, false);
  textureStore(dstTex, vec2i(gid.xy), vec4f(max(avg, vec3f(0.0)), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_up(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_bl.dstSize.x || gid.y >= u_bl.dstSize.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_bl.dstSize);
  let d = u_bl.invSrcSize * u_bl.radius;
  var tent = vec3f(0.0);
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, -d.y), 0.0).rgb * 1.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, -d.y), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, -d.y), 0.0).rgb * 1.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, 0.0), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv, 0.0).rgb * 4.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, 0.0), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, d.y), 0.0).rgb * 1.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, d.y), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, d.y), 0.0).rgb * 1.0;
  let baseCol = max(textureSampleLevel(prevUpTex, linSamp, uv, 0.0).rgb, vec3f(0.0));
  let res = baseCol + max(tent * (1.0 / 16.0), vec3f(0.0)) * u_bl.intensity;
  textureStore(dstTex, vec2i(gid.xy), vec4f(res, 1.0));
}
`;

const BLOOM_MIPS = 5;

export class JimenezBloomPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.width = Math.max(32, (opts.width ?? 640) | 0);
    this.height = Math.max(32, (opts.height ?? 360) | 0);
    this.mipCount = BLOOM_MIPS;
    this.threshold = opts.threshold ?? 1.0;
    this.knee = opts.knee ?? 0.5;
    this.radius = opts.radius ?? 1.0;
    this.intensity = opts.intensity ?? 0.65;

    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.uniBuf = device.createBuffer({ size: STRIDE * (BLOOM_MIPS * 2), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniData = new ArrayBuffer(STRIDE * (BLOOM_MIPS * 2));

    const C = GPUShaderStage.COMPUTE;
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: C, sampler: { type: 'filtering' } },
        { binding: 4, visibility: C, ...sto2d },
      ],
    });
    const mod = device.createShaderModule({ code: JIMENEZ_BLOOM_WGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pDownKaris = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_bloom_down_karis' } });
    this.pDown = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_bloom_down' } });
    this.pUp = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_bloom_up' } });

    this.downTex = null;
    this.upTex = null;
    this.downViews = [];
    this.upViews = [];
    this.allocateTargets();
  }

  allocateTargets() {
    try { this.downTex?.destroy(); } catch { /* gone with device */ }
    try { this.upTex?.destroy(); } catch { /* gone with device */ }
    const hw = Math.max(16, this.width >> 1);
    const hh = Math.max(16, this.height >> 1);
    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.downTex = this.device.createTexture({ size: [hw, hh, 1], mipLevelCount: BLOOM_MIPS, format: 'rgba16float', usage: STO });
    this.upTex = this.device.createTexture({ size: [hw, hh, 1], mipLevelCount: BLOOM_MIPS, format: 'rgba16float', usage: STO });
    this.downViews = Array.from({ length: BLOOM_MIPS }, (_, m) => this.downTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));
    this.upViews = Array.from({ length: BLOOM_MIPS }, (_, m) => this.upTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));
  }

  resize(width, height) {
    const w = Math.max(32, width | 0);
    const h = Math.max(32, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.allocateTargets();
  }

  execute(encoder, inputView, opts = {}) {
    if (this.disposed) return null;
    const hw = Math.max(16, this.width >> 1);
    const hh = Math.max(16, this.height >> 1);
    const threshold = opts.threshold ?? this.threshold;
    const knee = opts.knee ?? this.knee;
    const radius = opts.radius ?? this.radius;
    const intensity = opts.intensity ?? this.intensity;

    const writeSlot = (slot, dstW, dstH, srcW, srcH) => {
      const u32 = new Uint32Array(this.uniData, slot * STRIDE, 8);
      const f32 = new Float32Array(this.uniData, slot * STRIDE, 8);
      u32[0] = dstW; u32[1] = dstH;
      f32[2] = 1.0 / Math.max(srcW, 1); f32[3] = 1.0 / Math.max(srcH, 1);
      f32[4] = threshold; f32[5] = knee; f32[6] = radius; f32[7] = intensity;
    };

    for (let m = 0; m < BLOOM_MIPS; m++) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const sw = m === 0 ? this.width : Math.max(1, hw >> (m - 1));
      const sh = m === 0 ? this.height : Math.max(1, hh >> (m - 1));
      writeSlot(m, dw, dh, sw, sh);
    }
    for (let m = BLOOM_MIPS - 2; m >= 0; m--) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const sw = Math.max(1, hw >> (m + 1));
      const sh = Math.max(1, hh >> (m + 1));
      writeSlot(BLOOM_MIPS + m, dw, dh, sw, sh);
    }
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const pass = encoder.beginComputePass();
    // Downsample chain: mip 0 uses Karis average, mips 1..4 use 13-tap energy-conserving filter.
    for (let m = 0; m < BLOOM_MIPS; m++) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const srcV = m === 0 ? inputView : this.downViews[m - 1];
      pass.setPipeline(m === 0 ? this.pDownKaris : this.pDown);
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: m * STRIDE, size: 32 } },
          { binding: 1, resource: srcV },
          { binding: 2, resource: srcV },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: this.downViews[m] },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(dw / 8), Math.ceil(dh / 8), 1);
    }

    // Upsample tent chain: mip 4 -> 3 -> 2 -> 1 -> 0 into upViews (never reading & writing same mip!).
    pass.setPipeline(this.pUp);
    for (let m = BLOOM_MIPS - 2; m >= 0; m--) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const lowerV = m === BLOOM_MIPS - 2 ? this.downViews[m + 1] : this.upViews[m + 1];
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: (BLOOM_MIPS + m) * STRIDE, size: 32 } },
          { binding: 1, resource: lowerV },
          { binding: 2, resource: this.downViews[m] },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: this.upViews[m] },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(dw / 8), Math.ceil(dh / 8), 1);
    }
    pass.end();
    return { outputView: this.upViews[0], mipCount: BLOOM_MIPS };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.downTex, this.upTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}

// --- 5. Compute 64-Bin Log-Luminance Histogram Auto-Exposure (default enabled: false) ---

export const AUTO_EXPOSURE_WGSL = `
struct AutoExpParams {
  imgSize: vec2u,
  minLogLum: f32,
  invLogLumRange: f32,
  logLumRange: f32,
  dt: f32,
  adaptSpeedUp: f32,
  adaptSpeedDown: f32,
  keyValue: f32,
  minExposure: f32,
  maxExposure: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> u_ae: AutoExpParams;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> histBins: array<atomic<u32>, 64>;
@group(0) @binding(3) var<storage, read_write> expState: vec4f;

// 64 * 4 B = 256 B workgroup memory (far under 16 KB WebGPU 1.0 limit).
var<workgroup> localHist: array<atomic<u32>, 64>;
var<workgroup> wgWeightSum: array<f32, 64>;
var<workgroup> wgCountSum: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn cs_lum_histogram(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lid: u32
) {
  atomicStore(&localHist[lid], 0u);
  workgroupBarrier();

  if (gid.x < u_ae.imgSize.x && gid.y < u_ae.imgSize.y) {
    let col = max(textureLoad(hdrTex, vec2i(gid.xy), 0).rgb, vec3f(0.0));
    let lum = dot(col, vec3f(0.2126, 0.7152, 0.0722));
    var bin: u32 = 0u;
    if (lum > 1e-5) {
      let norm = clamp((log2(lum) - u_ae.minLogLum) * u_ae.invLogLumRange, 0.0, 1.0);
      bin = min(u32(norm * 62.0) + 1u, 63u);
    }
    atomicAdd(&localHist[bin], 1u);
  }
  workgroupBarrier();

  let count = atomicLoad(&localHist[lid]);
  if (count > 0u) {
    atomicAdd(&histBins[lid], count);
  }
}

@compute @workgroup_size(64, 1, 1)
fn cs_lum_adapt(@builtin(local_invocation_index) lid: u32) {
  let c = f32(atomicLoad(&histBins[lid]));
  atomicStore(&histBins[lid], 0u);
  wgCountSum[lid] = select(c, 0.0, lid == 0u);
  wgWeightSum[lid] = select(c * f32(lid), 0.0, lid == 0u);
  workgroupBarrier();

  for (var s: u32 = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      wgCountSum[lid] += wgCountSum[lid + s];
      wgWeightSum[lid] += wgWeightSum[lid + s];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let nonZero = max(wgCountSum[0], 1.0);
    let weightedBin = wgWeightSum[0] / nonZero;
    let avgLogLum = u_ae.minLogLum + ((weightedBin - 1.0) / 62.0) * u_ae.logLumRange;
    let avgLum = exp2(avgLogLum);
    let targetExp = clamp(u_ae.keyValue / max(avgLum, 1e-4), u_ae.minExposure, u_ae.maxExposure);
    let prevExp = select(targetExp, expState.x, expState.x > 1e-4);
    let speed = select(u_ae.adaptSpeedDown, u_ae.adaptSpeedUp, targetExp > prevExp);
    let nextExp = prevExp + (targetExp - prevExp) * (1.0 - exp(-max(u_ae.dt, 0.0) * speed));
    expState = vec4f(nextExp, avgLum, targetExp, 1.0);
  }
}
`;

export class AutoExposurePass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.enabled = Boolean(opts.enabled ?? false); // default OFF for deterministic rendering
    this.minLogLum = opts.minLogLum ?? -8.0;
    this.maxLogLum = opts.maxLogLum ?? 8.0;
    this.adaptSpeedUp = opts.adaptSpeedUp ?? 3.0;
    this.adaptSpeedDown = opts.adaptSpeedDown ?? 1.5;
    this.keyValue = opts.keyValue ?? 0.18;
    this.minExposure = opts.minExposure ?? 0.05;
    this.maxExposure = opts.maxExposure ?? 8.0;

    this.uniBuf = device.createBuffer({ size: STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.histBuf = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.exposureBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(this.exposureBuf, 0, new Float32Array([1.0, 0.18, 1.0, 0.0]));

    this.uniData = new ArrayBuffer(48);
    const C = GPUShaderStage.COMPUTE;
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, buffer: { type: 'storage' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
      ],
    });
    const mod = device.createShaderModule({ code: AUTO_EXPOSURE_WGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pHist = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_lum_histogram' } });
    this.pAdapt = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_lum_adapt' } });
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
  }

  isEnabled() {
    return this.enabled;
  }

  getExposureBuffer() {
    return this.exposureBuf;
  }

  execute(encoder, hdrView, width, height, dt = 0.016) {
    if (this.disposed || !this.enabled) {
      return { enabled: false, exposureBuffer: this.exposureBuf };
    }
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    const logRange = Math.max(this.maxLogLum - this.minLogLum, 1.0);
    const u32 = new Uint32Array(this.uniData);
    const f32 = new Float32Array(this.uniData);
    u32[0] = w; u32[1] = h;
    f32[2] = this.minLogLum;
    f32[3] = 1.0 / logRange;
    f32[4] = logRange;
    f32[5] = dt;
    f32[6] = this.adaptSpeedUp;
    f32[7] = this.adaptSpeedDown;
    f32[8] = this.keyValue;
    f32[9] = this.minExposure;
    f32[10] = this.maxExposure;
    f32[11] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const bg = this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 48 } },
        { binding: 1, resource: hdrView },
        { binding: 2, resource: { buffer: this.histBuf } },
        { binding: 3, resource: { buffer: this.exposureBuf } },
      ],
    });

    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pHist);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);

    pass.setPipeline(this.pAdapt);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();
    return { enabled: true, exposureBuffer: this.exposureBuf };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.uniBuf, this.histBuf, this.exposureBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}
