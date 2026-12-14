// @gelatin/engine/gpu/ocean-ifft — CPU-Synced JONSWAP/TMA iFFT Ocean Simulation
// Strictly WebGPU 1.0 legal: <= 8 KB workgroup shared memory in Stockham radix-2 FFT, rgba16float storage maps.
// Preserves exact base swell parity with sampleOceanState() in src/gpu/ocean.mjs.

import { OCEAN_WAVES, sampleOceanState } from './ocean.mjs';

const G_ACCEL = 9.81;
const TWO_PI = Math.PI * 2;
const STRIDE = 256;

/**
 * Hasselmann (1973) JONSWAP wave spectrum multiplied by Bouws (1985) TMA finite-depth attenuation factor.
 * Returns spectral energy density S(omega) in m^2 * s / rad.
 */
export function jonswapSpectrum(omega, fetch = 100000, windSpeed = 10, depth = 1000) {
  if (!(omega > 0) || !Number.isFinite(omega)) return 0;
  const U = Math.max(0.5, Number(windSpeed) || 10);
  const F = Math.max(100, Number(fetch) || 100000);
  const h = Math.max(0.5, Number(depth) || 1000);

  const dimFetch = (G_ACCEL * F) / (U * U);
  const alpha = 0.076 * Math.pow(dimFetch, -0.22);
  const omegaP = 22.0 * Math.pow((G_ACCEL * G_ACCEL) / (U * F), 1 / 3);
  const gamma = 3.3;
  const sigma = omega <= omegaP ? 0.07 : 0.09;
  const r = Math.exp(-((omega - omegaP) * (omega - omegaP)) / (2 * sigma * sigma * omegaP * omegaP));
  const pm = (alpha * G_ACCEL * G_ACCEL) / Math.pow(omega, 5) * Math.exp(-1.25 * Math.pow(omegaP / omega, 4));
  const sJonswap = pm * Math.pow(gamma, r);

  // Kitaigorodskii / TMA finite-depth attenuation phi(omega_h).
  const omegaH = omega * Math.sqrt(h / G_ACCEL);
  let phiTma = 1.0;
  if (omegaH <= 1.0) phiTma = 0.5 * omegaH * omegaH;
  else if (omegaH < 2.0) phiTma = 1.0 - 0.5 * (2.0 - omegaH) * (2.0 - omegaH);

  const val = sJonswap * phiTma;
  return Number.isFinite(val) && val > 0 ? val : 0;
}

/**
 * CPU-synced ocean state sampling preserving exact base swell parity with sampleOceanState() in src/gpu/ocean.mjs,
 * augmented with analytical Jacobian folding foam factor (and optional high-frequency spectral ripple when detailWeight > 0).
 */
export function sampleSyncedOceanState(x, z, time = 0, windSpeed = 8, waterLevel = 0, opts = {}) {
  const base = sampleOceanState(x, z, time, windSpeed, waterLevel);
  const ws = Math.max(0.15, Math.min(2.2, windSpeed / 8));
  const as = Math.pow(ws, 0.85);
  const ss = 0.7 + 0.3 * ws;

  // Analytical 2x2 horizontal displacement Jacobian for folding crest foam.
  let dxx = 1, dzz = 1, dxz = 0;
  for (let i = 0; i < OCEAN_WAVES.length; i++) {
    const [wx, wz, a0, wl, st, sm] = OCEAN_WAVES[i];
    const k = TWO_PI / wl;
    const a = a0 * as;
    const ph = k * (wx * x + wz * z) - Math.sqrt(G_ACCEL * k) * sm * ss * time;
    const s = Math.sin(ph);
    const ka = st * a * k * s;
    dxx -= wx * wx * ka;
    dzz -= wz * wz * ka;
    dxz -= wx * wz * ka;
  }
  const jacobian = dxx * dzz - dxz * dxz;
  const foamBias = opts.foamBias ?? 0.22;
  const foam = Math.max(0, Math.min(1, 1.0 - jacobian + foamBias));

  const detailWeight = opts.detailWeight ?? 0;
  if (detailWeight <= 0) {
    return {
      height: base.height,
      displacement: base.displacement,
      normal: base.normal,
      baseHeight: base.height,
      jacobian,
      foam,
    };
  }

  // Optional JONSWAP micro-ripple superposition when requested.
  const specScale = Math.sqrt(Math.max(jonswapSpectrum(2.2, opts.fetch ?? 100000, windSpeed, opts.depth ?? 200), 0)) * detailWeight * 0.08;
  const ripple = Math.sin(x * 1.9 + z * 1.3 - time * 4.2) * specScale;
  return {
    height: base.height + ripple,
    displacement: [base.displacement[0], base.displacement[1] + ripple, base.displacement[2]],
    normal: base.normal,
    baseHeight: base.height,
    jacobian,
    foam,
  };
}

// JONSWAP/TMA initial spectrum h0(k) and time-evolving dispersion spectrum h(k,t), Dx(k,t), Dz(k,t).
export const OCEAN_SPECTRUM_WGSL = `
struct OceanParams {
  gridSize: u32,
  log2Size: u32,
  patchSize: f32,
  windSpeed: f32,
  windDir: vec2f,
  fetch: f32,
  depth: f32,
  time: f32,
  choppiness: f32,
  foamBias: f32,
  stageAxis: u32,
};

@group(0) @binding(0) var<uniform> u_oc: OceanParams;
@group(0) @binding(1) var h0SrcTex: texture_2d<f32>;
@group(0) @binding(2) var dstTexA: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var dstTexB: texture_storage_2d<rgba16float, write>;

const PI_O: f32 = 3.14159265;
const TWO_PI_O: f32 = 6.28318531;
const G_O: f32 = 9.81;

fn hash22(p: vec2u) -> vec2f {
  var q = fract(vec3f(f32(p.x), f32(p.y), f32(p.x ^ p.y)) * vec3f(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yzx + 33.33);
  return clamp(fract((q.xx + q.yz) * q.zy), vec2f(1e-5), vec2f(0.99999));
}

fn gauss2(p: vec2u) -> vec2f {
  let u = hash22(p);
  let r = sqrt(-2.0 * log(u.x));
  let th = TWO_PI_O * u.y;
  return vec2f(r * cos(th), r * sin(th));
}

fn jonswapTmaWgsl(omega: f32, fetch: f32, wind: f32, depth: f32) -> f32 {
  if (omega <= 1e-4) { return 0.0; }
  let u = max(wind, 0.5);
  let f = max(fetch, 100.0);
  let dimF = (G_O * f) / (u * u);
  let alpha = 0.076 * pow(dimF, -0.22);
  let omegaP = 22.0 * pow((G_O * G_O) / (u * f), 0.33333334);
  let sigma = select(0.09, 0.07, omega <= omegaP);
  let d = (omega - omegaP) / max(sigma * omegaP, 1e-4);
  let r = exp(-0.5 * d * d);
  let om4 = pow(omegaP / omega, 4.0);
  let pm = (alpha * G_O * G_O / pow(omega, 5.0)) * exp(-1.25 * om4);
  let sJ = pm * pow(3.3, r);
  let omH = omega * sqrt(max(depth, 0.5) / G_O);
  var phi: f32 = 1.0;
  if (omH <= 1.0) { phi = 0.5 * omH * omH; }
  else if (omH < 2.0) { let q = 2.0 - omH; phi = 1.0 - 0.5 * q * q; }
  return max(sJ * phi, 0.0);
}

fn waveVec(coord: vec2u, n: u32, patchL: f32) -> vec2f {
  let halfN = i32(n / 2u);
  let m = vec2f(f32(i32(coord.x) - halfN), f32(i32(coord.y) - halfN));
  return m * (TWO_PI_O / max(patchL, 1.0));
}

fn dispersionOmega(kLen: f32, depth: f32) -> f32 {
  let kh = clamp(kLen * max(depth, 0.5), 0.001, 20.0);
  return sqrt(G_O * kLen * tanh(kh));
}

fn cMul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ocean_h0(@builtin(global_invocation_id) gid: vec3u) {
  let n = u_oc.gridSize;
  if (gid.x >= n || gid.y >= n) { return; }

  let k = waveVec(gid.xy, n, u_oc.patchSize);
  let kLen = length(k);
  if (kLen < 1e-4) {
    textureStore(dstTexA, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  let omega = dispersionOmega(kLen, u_oc.depth);
  let dk = TWO_PI_O / max(u_oc.patchSize, 1.0);
  let dOmegaDk = max(0.5 * G_O / max(omega, 1e-4), 1e-4);
  let sOmega = jonswapTmaWgsl(omega, u_oc.fetch, u_oc.windSpeed, u_oc.depth);
  let wDir = normalize(u_oc.windDir);
  let cosTheta = dot(k / kLen, wDir);
  let spread = mix(0.15, 1.0, pow(max(cosTheta, 0.0), 2.0));
  let amp = sqrt(max(2.0 * sOmega * dOmegaDk / max(kLen, 1e-4) * dk * dk * spread, 0.0));

  let g1 = gauss2(gid.xy);
  let conjCoord = vec2u((n - gid.x) % n, (n - gid.y) % n);
  let g2 = gauss2(conjCoord + vec2u(17u, 53u));
  let h0 = g1 * (amp * 0.70710678);
  let h0Conj = vec2f(g2.x, -g2.y) * (amp * 0.70710678);
  textureStore(dstTexA, vec2i(gid.xy), vec4f(h0, h0Conj));
}

@compute @workgroup_size(8, 8, 1)
fn cs_ocean_ht(@builtin(global_invocation_id) gid: vec3u) {
  let n = u_oc.gridSize;
  if (gid.x >= n || gid.y >= n) { return; }

  let k = waveVec(gid.xy, n, u_oc.patchSize);
  let kLen = length(k);
  let h0Packed = textureLoad(h0SrcTex, vec2i(gid.xy), 0);
  let h0 = h0Packed.xy;
  let h0Conj = h0Packed.zw;

  let omega = dispersionOmega(max(kLen, 1e-4), u_oc.depth);
  let phase = omega * u_oc.time;
  let ePos = vec2f(cos(phase), sin(phase));
  let eNeg = vec2f(ePos.x, -ePos.y);
  let ht = cMul(h0, ePos) + cMul(h0Conj, eNeg);

  // Horizontal choppy displacement spectra: Dx = -i * (kx/|k|) * ht, Dz = -i * (kz/|k|) * ht
  let invK = select(0.0, 1.0 / kLen, kLen > 1e-4);
  let iHt = vec2f(-ht.y, ht.x);
  let dxSpec = -iHt * (k.x * invK);
  let dzSpec = -iHt * (k.y * invK);

  // dstTexA = (ht.re, ht.im, dx.re, dx.im), dstTexB = (dz.re, dz.im, 0, 0)
  textureStore(dstTexA, vec2i(gid.xy), vec4f(ht, dxSpec));
  textureStore(dstTexB, vec2i(gid.xy), vec4f(dzSpec, vec2f(0.0)));
}
`;

// 2D Stockham radix-2 FFT compute pass in workgroup shared memory (8 KB total <= 16 KB WebGPU 1.0 limit!).
// Processes two complex channels packed in vec4f(c0.re, c0.im, c1.re, c1.im) simultaneously!
export const OCEAN_FFT_WGSL = `
struct FftParams {
  gridSize: u32,
  log2Size: u32,
  axis: u32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> u_fft: FftParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;

// 256 * 16 B * 2 = 8192 B (8 KB <= 16 KB baseline WebGPU 1.0 limit).
var<workgroup> pingBuf: array<vec4f, 256>;
var<workgroup> pongBuf: array<vec4f, 256>;

const TWO_PI_F: f32 = 6.28318531;

fn cMulPair(v: vec4f, tw: vec2f) -> vec4f {
  return vec4f(
    v.x * tw.x - v.y * tw.y,
    v.x * tw.y + v.y * tw.x,
    v.z * tw.x - v.w * tw.y,
    v.z * tw.y + v.w * tw.x
  );
}

@compute @workgroup_size(256, 1, 1)
fn cs_ocean_fft(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let n = min(u_fft.gridSize, 256u);
  let idx = lid.x;
  let line = wid.x;
  let isActive = idx < n;

  if (isActive) {
    let coord = select(vec2i(i32(line), i32(idx)), vec2i(i32(idx), i32(line)), u_fft.axis == 0u);
    pingBuf[idx] = textureLoad(srcTex, coord, 0);
  }
  workgroupBarrier();

  var usePing = true;
  let stages = min(u_fft.log2Size, 8u);
  for (var s: u32 = 0u; s < stages; s++) {
    let halfSpan = 1u << s;
    let span = halfSpan << 1u;
    if (isActive) {
      let k = idx & (halfSpan - 1u);
      let j = (idx - k) >> 1u;
      let i0 = j + k;
      let i1 = i0 + (n >> 1u);
      let a = select(pongBuf[i0], pingBuf[i0], usePing);
      let b = select(pongBuf[i1], pingBuf[i1], usePing);
      let angle = TWO_PI_F * f32(k) / f32(span);
      let tw = vec2f(cos(angle), sin(angle));
      let t = cMulPair(b, tw);
      let isUpper = (idx & halfSpan) != 0u;
      let val = select(a + t, a - t, isUpper);
      if (usePing) {
        pongBuf[idx] = val;
      } else {
        pingBuf[idx] = val;
      }
    }
    workgroupBarrier();
    usePing = !usePing;
  }

  if (isActive) {
    let res = select(pongBuf[idx], pingBuf[idx], usePing);
    let coord = select(vec2i(i32(line), i32(idx)), vec2i(i32(idx), i32(line)), u_fft.axis == 0u);
    textureStore(dstTex, coord, res);
  }
}
`;

// Generates world displacement (Dx, Dy, Dz) + folding Jacobian foam & surface normal maps.
export const OCEAN_DISPLACE_WGSL = `
struct OceanParams {
  gridSize: u32,
  log2Size: u32,
  patchSize: f32,
  windSpeed: f32,
  windDir: vec2f,
  fetch: f32,
  depth: f32,
  time: f32,
  choppiness: f32,
  foamBias: f32,
  stageAxis: u32,
};

@group(0) @binding(0) var<uniform> u_oc: OceanParams;
@group(0) @binding(1) var fftTexA: texture_2d<f32>;
@group(0) @binding(2) var fftTexB: texture_2d<f32>;
@group(0) @binding(3) var dstDispTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var dstNormalFoamTex: texture_storage_2d<rgba16float, write>;

fn dispAt(p: vec2i, n: i32, chop: f32) -> vec3f {
  let w = vec2i((p.x + n) % n, (p.y + n) % n);
  let signFlip = select(-1.0, 1.0, ((w.x + w.y) & 1) == 0);
  let a = textureLoad(fftTexA, w, 0);
  let b = textureLoad(fftTexB, w, 0);
  return vec3f(a.z * chop, a.x, b.x * chop) * signFlip;
}

@compute @workgroup_size(8, 8, 1)
fn cs_ocean_displace(@builtin(global_invocation_id) gid: vec3u) {
  let n = u_oc.gridSize;
  if (gid.x >= n || gid.y >= n) { return; }

  let ni = i32(n);
  let p = vec2i(gid.xy);
  let chop = u_oc.choppiness;
  let cellLen = max(u_oc.patchSize / f32(n), 0.01);
  let inv2Cell = 0.5 / cellLen;

  let c = dispAt(p, ni, chop);
  let dL = dispAt(p - vec2i(1, 0), ni, chop);
  let dR = dispAt(p + vec2i(1, 0), ni, chop);
  let dD = dispAt(p - vec2i(0, 1), ni, chop);
  let dU = dispAt(p + vec2i(0, 1), ni, chop);

  let dDxDx = (dR.x - dL.x) * inv2Cell;
  let dDzDz = (dU.z - dD.z) * inv2Cell;
  let dDxDz = (dU.x - dD.x) * inv2Cell;
  let dDzDx = (dR.z - dL.z) * inv2Cell;
  let jacobian = (1.0 + dDxDx) * (1.0 + dDzDz) - dDxDz * dDzDx;
  let foam = clamp(1.0 - jacobian + u_oc.foamBias, 0.0, 1.0);

  let tangentX = vec3f(2.0 * cellLen + (dR.x - dL.x), dR.y - dL.y, dR.z - dL.z);
  let tangentZ = vec3f(dU.x - dD.x, dU.y - dD.y, 2.0 * cellLen + (dU.z - dD.z));
  let nrm = normalize(cross(tangentZ, tangentX));

  textureStore(dstDispTex, p, vec4f(c, jacobian));
  textureStore(dstNormalFoamTex, p, vec4f(nrm * 0.5 + 0.5, foam));
}
`;

export class OceanIfftSimulation {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    const rawSize = opts.size ?? 128;
    const log2Size = Math.max(5, Math.min(8, Math.round(Math.log2(rawSize))));
    this.size = 1 << log2Size;
    this.log2Size = log2Size;
    this.patchSize = opts.patchSize ?? 100.0;
    this.windSpeed = opts.windSpeed ?? 10.0;
    this.windDir = opts.windDir ? [...opts.windDir] : [0.86, 0.51];
    this.fetch = opts.fetch ?? 100000.0;
    this.depth = opts.depth ?? 200.0;
    this.choppiness = opts.choppiness ?? 1.2;
    this.foamBias = opts.foamBias ?? 0.22;
    this.h0Dirty = true;

    // Uniform slots: 0 = ocean params, 1 = fft horiz, 2 = fft vert.
    this.uniBuf = device.createBuffer({ size: STRIDE * 3, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniData = new ArrayBuffer(STRIDE * 3);

    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    const mk = () => device.createTexture({ size: [this.size, this.size, 1], format: 'rgba16float', usage: STO });
    this.h0Tex = mk();
    this.htTexA = mk();
    this.htTexB = mk();
    this.fftMidA = mk();
    this.fftMidB = mk();
    this.fftOutA = mk();
    this.fftOutB = mk();
    this.dispTex = mk();
    this.normalFoamTex = mk();

    this.h0View = this.h0Tex.createView({ dimension: '2d' });
    this.htViewA = this.htTexA.createView({ dimension: '2d' });
    this.htViewB = this.htTexB.createView({ dimension: '2d' });
    this.fftMidViewA = this.fftMidA.createView({ dimension: '2d' });
    this.fftMidViewB = this.fftMidB.createView({ dimension: '2d' });
    this.fftOutViewA = this.fftOutA.createView({ dimension: '2d' });
    this.fftOutViewB = this.fftOutB.createView({ dimension: '2d' });
    this.dispView = this.dispTex.createView({ dimension: '2d' });
    this.normalFoamView = this.normalFoamTex.createView({ dimension: '2d' });

    const C = GPUShaderStage.COMPUTE;
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
    this.bglSpec = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, ...sto2d },
        { binding: 3, visibility: C, ...sto2d },
      ],
    });
    this.bglFft = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, ...sto2d },
      ],
    });
    this.bglDisp = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: C, ...sto2d },
        { binding: 4, visibility: C, ...sto2d },
      ],
    });

    const specMod = device.createShaderModule({ code: OCEAN_SPECTRUM_WGSL });
    const specLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bglSpec] });
    this.pH0 = device.createComputePipeline({ layout: specLayout, compute: { module: specMod, entryPoint: 'cs_ocean_h0' } });
    this.pHt = device.createComputePipeline({ layout: specLayout, compute: { module: specMod, entryPoint: 'cs_ocean_ht' } });
    this.pFft = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglFft] }),
      compute: { module: device.createShaderModule({ code: OCEAN_FFT_WGSL }), entryPoint: 'cs_ocean_fft' },
    });
    this.pDisp = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglDisp] }),
      compute: { module: device.createShaderModule({ code: OCEAN_DISPLACE_WGSL }), entryPoint: 'cs_ocean_displace' },
    });

    this.bgH0 = device.createBindGroup({
      layout: this.bglSpec,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 48 } },
        { binding: 1, resource: this.htViewA },
        { binding: 2, resource: this.h0View },
        { binding: 3, resource: this.htViewB },
      ],
    });
    this.bgHt = device.createBindGroup({
      layout: this.bglSpec,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 48 } },
        { binding: 1, resource: this.h0View },
        { binding: 2, resource: this.htViewA },
        { binding: 3, resource: this.htViewB },
      ],
    });
    const mkFftBg = (slot, srcV, dstV) => device.createBindGroup({
      layout: this.bglFft,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: slot * STRIDE, size: 16 } },
        { binding: 1, resource: srcV },
        { binding: 2, resource: dstV },
      ],
    });
    this.bgFftHA = mkFftBg(1, this.htViewA, this.fftMidViewA);
    this.bgFftVA = mkFftBg(2, this.fftMidViewA, this.fftOutViewA);
    this.bgFftHB = mkFftBg(1, this.htViewB, this.fftMidViewB);
    this.bgFftVB = mkFftBg(2, this.fftMidViewB, this.fftOutViewB);
    this.bgDisp = device.createBindGroup({
      layout: this.bglDisp,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 48 } },
        { binding: 1, resource: this.fftOutViewA },
        { binding: 2, resource: this.fftOutViewB },
        { binding: 3, resource: this.dispView },
        { binding: 4, resource: this.normalFoamView },
      ],
    });
  }

  invalidateSpectrum() {
    this.h0Dirty = true;
  }

  update(encoder, timeSec = 0) {
    if (this.disposed) return null;
    const u0 = new Uint32Array(this.uniData, 0, 12);
    const f0 = new Float32Array(this.uniData, 0, 12);
    u0[0] = this.size; u0[1] = this.log2Size;
    f0[2] = this.patchSize; f0[3] = this.windSpeed;
    f0[4] = this.windDir[0]; f0[5] = this.windDir[1];
    f0[6] = this.fetch; f0[7] = this.depth;
    f0[8] = timeSec; f0[9] = this.choppiness;
    f0[10] = this.foamBias; u0[11] = 0;

    const uH = new Uint32Array(this.uniData, STRIDE, 4);
    uH[0] = this.size; uH[1] = this.log2Size; uH[2] = 0; uH[3] = 0;
    const uV = new Uint32Array(this.uniData, STRIDE * 2, 4);
    uV[0] = this.size; uV[1] = this.log2Size; uV[2] = 1; uV[3] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const pass = encoder.beginComputePass();
    const g8 = Math.ceil(this.size / 8);
    if (this.h0Dirty) {
      pass.setPipeline(this.pH0);
      pass.setBindGroup(0, this.bgH0);
      pass.dispatchWorkgroups(g8, g8, 1);
      this.h0Dirty = false;
    }

    pass.setPipeline(this.pHt);
    pass.setBindGroup(0, this.bgHt);
    pass.dispatchWorkgroups(g8, g8, 1);

    pass.setPipeline(this.pFft);
    pass.setBindGroup(0, this.bgFftHA);
    pass.dispatchWorkgroups(this.size, 1, 1);
    pass.setBindGroup(0, this.bgFftVA);
    pass.dispatchWorkgroups(this.size, 1, 1);
    pass.setBindGroup(0, this.bgFftHB);
    pass.dispatchWorkgroups(this.size, 1, 1);
    pass.setBindGroup(0, this.bgFftVB);
    pass.dispatchWorkgroups(this.size, 1, 1);

    pass.setPipeline(this.pDisp);
    pass.setBindGroup(0, this.bgDisp);
    pass.dispatchWorkgroups(g8, g8, 1);
    pass.end();

    return {
      displacementView: this.dispView,
      normalFoamView: this.normalFoamView,
      size: this.size,
      patchSize: this.patchSize,
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [
      this.h0Tex, this.htTexA, this.htTexB,
      this.fftMidA, this.fftMidB, this.fftOutA, this.fftOutB,
      this.dispTex, this.normalFoamTex, this.uniBuf,
    ]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}
