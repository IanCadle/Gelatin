// @gelatin/engine/gpu/world-passes — Lazy Huge Worlds v1.4 Subsystem Orchestrator
// Dynamically imports each pillar (`ddgi-cascade`, `vsm`, `rvt`, `planet-atmo`, `scene-buffers`)
// ONLY on explicit opt-in, keeping the minimal 1-ball WebGPU bundle at 0 KB & 0 ms overhead when disabled.
import { COMMON_WGSL } from './pbr-include.mjs';
import { G0_F, POST_VS } from './shaders-core.mjs';
import { VERTEX_STRIDE_BYTES, warnOnce } from '../core/index.mjs';

const VSM_EXPERIMENTAL_WARN = 'shadows: "vsm" / setVsm() is experimental: pages can leave unshadowed gaps and stale shadows on moving objects, skip scattered plants, skinned characters, and streaming terrain casters, darken lamp light, emissives, and haze, use coarse far-level bias, and omit sun shadows in reflections. Use standard sun shadows (shadows: true, with optional shadowBounds) instead.';
const RVT_EXPERIMENTAL_WARN = 'rvt / setRvt() (Runtime Virtual Texturing) is experimental: its screen-space overlay repaints upward-facing surfaces without a per-object mask and wipes out normal sun shadows and lamp lighting. Use standard PBR or defineMaterial() ground materials instead.';

const PLANET_SKY_PASS_ID = '__g4_planet_atmo_sky__';

const MAX_VSM_PAGE_DRAWS = 128;

export const VSM_PAGE_RASTER_WGSL = `
struct VsmPageUni { lightViewProj: mat4x4f, pageScaleBias: vec4f };
struct VsmInst { m0: vec4f, m1: vec4f, m2: vec4f, ids: vec4u };
@group(0) @binding(0) var<uniform> u_vp: VsmPageUni;
@group(0) @binding(1) var<storage, read> insts: array<VsmInst>;
@vertex fn vs_vsm_page(@location(0) pos: vec3f, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let n = insts[ii];
  if ((n.ids.z & 1u) == 0u) { return vec4f(2.0, 2.0, 2.0, 1.0); }
  let q = vec4f(pos, 1.0);
  let wp = vec3f(dot(n.m0, q), dot(n.m1, q), dot(n.m2, q));
  let sc = u_vp.lightViewProj * vec4f(wp, 1.0);
  let sb = u_vp.pageScaleBias;
  return vec4f(sc.x * sb.x + sb.y, sc.y * sb.x + sb.z, sc.z, sc.w);
}
`;

export function buildVsmResolveWgsl(vsmSampleIncludeWgsl) {
  return `${COMMON_WGSL}${G0_F}
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var shadowMap: texture_depth_2d_array;
@group(0) @binding(3) var shadowSampler: sampler_comparison;
${vsmSampleIncludeWgsl}
${POST_VS}
fn unpVsm(uv: vec2f, dz: f32) -> vec3f {
  let h = u_frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, dz, 1.0);
  return h.xyz / max(h.w, 1e-6);
}
@fragment fn fs_vsm_resolve(i: PostOut) -> @location(0) f32 {
  let vp = u_frame.viewport.xy;
  let mx = vec2i(vp) - vec2i(1);
  let fp = clamp(vec2i(i.clip.xy), vec2i(0), mx);
  let d0 = textureLoad(depthTex, fp, 0);
  if (d0 <= 1e-6) { return 1.0; }
  let iv = u_frame.viewport.zw;
  let u0 = (vec2f(fp) + 0.5) * iv;
  let wp = unpVsm(u0, d0);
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
  let dx = select(wp - unpVsm(u0 - vec2f(iv.x, 0.0), dL), unpVsm(u0 + vec2f(iv.x, 0.0), dR) - wp, abs(zR - z0) < abs(zL - z0));
  let dy = select(wp - unpVsm(u0 - vec2f(0.0, iv.y), dU), unpVsm(u0 + vec2f(0.0, iv.y), dD) - wp, abs(zD - z0) < abs(zU - z0));
  let V = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 0.0, 1.0));
  var N = safeNormalize(cross(dy, dx), V);
  if (dot(N, V) < 0.0) { N = -N; }
  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7));
  if (dot(N, sunDir) <= 0.0) { return 1.0; }
  return evalVsmShadow(wp, N, sunDir, i.clip.xy);
}
`;
}

export function buildRvtShadeWgsl(rvtSampleIncludeWgsl) {
  return `${COMMON_WGSL}${G0_F}
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var rvtSampler: sampler;
@group(0) @binding(3) var rvtPageTable: texture_2d_array<u32>;
@group(0) @binding(4) var rvtAtlasArray: texture_2d_array<f32>;
@group(0) @binding(5) var<uniform> u_rvtWorld: RvtWorldUniforms;
@group(0) @binding(6) var<uniform> u_rvtApply: vec4f; // x=blendWeight, y=maxHeight, z=minNormalY, w=0
${rvtSampleIncludeWgsl}
${POST_VS}
fn unpRvt(uv: vec2f, dz: f32) -> vec3f {
  let h = u_frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, dz, 1.0);
  return h.xyz / max(h.w, 1e-6);
}
@fragment fn fs_rvt_shade(i: PostOut) -> @location(0) vec4f {
  let vp = u_frame.viewport.xy;
  let mx = vec2i(vp) - vec2i(1);
  let fp = clamp(vec2i(i.clip.xy), vec2i(0), mx);
  let d0 = textureLoad(depthTex, fp, 0);
  if (d0 <= 1e-6 || u_rvtApply.x <= 0.001) { return vec4f(0.0); }
  let iv = u_frame.viewport.zw;
  let u0 = (vec2f(fp) + 0.5) * iv;
  let wp = unpRvt(u0, d0);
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
  let dx = select(wp - unpRvt(u0 - vec2f(iv.x, 0.0), dL), unpRvt(u0 + vec2f(iv.x, 0.0), dR) - wp, abs(zR - z0) < abs(zL - z0));
  let dy = select(wp - unpRvt(u0 - vec2f(0.0, iv.y), dU), unpRvt(u0 + vec2f(0.0, iv.y), dD) - wp, abs(zD - z0) < abs(zU - z0));
  let V = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 0.0, 1.0));
  var Ng = safeNormalize(cross(dy, dx), V);
  if (dot(Ng, V) < 0.0) { Ng = -Ng; }
  let s = sampleRvt(wp.xz, dx.xz, dy.xz);
  if (Ng.y < u_rvtApply.z || wp.y > u_rvtApply.y) { return vec4f(0.0); }
  let N = safeNormalize(mix(Ng, s.normal, 0.5), Ng);
  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7));
  let ndl = max(dot(N, sunDir), 0.0);
  let H = safeNormalize(V + sunDir, N);
  let ndh = max(dot(N, H), 0.0);
  let rough = clamp(s.roughness, 0.08, 0.98);
  let specPow = mix(64.0, 4.0, rough * rough);
  let dir = (s.albedo * (1.0 - s.metallic) * (1.0 / PI) + vec3f(0.04) * pow(ndh, specPow) * (1.0 - rough * 0.7)) * (u_frame.sunColorAmb.rgb * (u_frame.sunDirPower.w * ndl));
  let amb = s.albedo * (1.0 - s.metallic) * mix(u_frame.groundFog.rgb, u_frame.skyHorizon.rgb, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)) * (max(u_frame.sunColorAmb.w, 0.1) * s.ao);
  let w = clamp(u_rvtApply.x * smoothstep(u_rvtApply.z, min(u_rvtApply.z + 0.25, 1.0), Ng.y), 0.0, 1.0);
  return vec4f(max(dir + amb, vec3f(0.0)), w);
}
`;
}

export function buildPlanetSkyPassWgsl(planetIncludeWgsl) {
  return `${COMMON_WGSL}
${planetIncludeWgsl}
@group(0) @binding(0) var<uniform> u_frame: FrameUniforms;
@group(1) @binding(0) var<uniform> u_atmo: PlanetAtmoUniforms;
@group(1) @binding(1) var skyViewTex: texture_2d<f32>;
@group(1) @binding(2) var lutSamp: sampler;

struct PlanetSkyOut {
  @builtin(position) clipPos: vec4f,
  @location(0) ndc: vec2f,
};

@vertex fn vs_planet_sky(@builtin(vertex_index) vi: u32) -> PlanetSkyOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  let ndc = p * 2.0 - vec2f(1.0);
  return PlanetSkyOut(vec4f(ndc, 0.0, 1.0), ndc);
}

fn evalPlanetSkyColor(ndc: vec2f) -> vec3f {
  let rd = planetSafeNormalize(
    u_atmo.camFwdFov.xyz + ndc.x * u_atmo.camRightNear.xyz + ndc.y * u_atmo.camUpFar.xyz,
    vec3f(0.0, 0.0, -1.0)
  );
  let sunDir = planetSafeNormalize(u_atmo.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let sky = samplePlanetSkyView(skyViewTex, lutSamp, rd, u_atmo);
  let sunDisk = evaluateOrbitalSunDisk(rd, sunDir, sky.a, u_atmo);
  return max(sky.rgb + sunDisk, vec3f(0.0));
}

@fragment fn fs_planet_sky(i: PlanetSkyOut) -> @location(0) vec4f {
  return vec4f(evalPlanetSkyColor(i.ndc), 1.0);
}

@fragment fn fs_planet_sky_direct(i: PlanetSkyOut) -> @location(0) vec4f {
  let col = evalPlanetSkyColor(i.ndc);
  return vec4f(directTm(col, i.clipPos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
}
`;
}

export class HugeWorldPasses {
  constructor(renderer) {
    this.r = renderer;
    this.ddgi = null;
    this.vsm = null;
    this.rvt = null;
    this.planetAtmo = null;
    this.ddgiActive = false;
    this.vsmActive = false;
    this.rvtActive = false;
    this.planetAtmoActive = false;
    this._planetCenter64 = null;
    this._readbackSlot = 0;
    this._depthReq = false;
    this._req = { gi: 0, vsm: 0, rvt: 0, atmo: 0 };
    this._disposed = false;

    // Lazy DDGI CWBVH cache + incremental GPU TLAS refitter (zero BLAS rebuild on transform/RTE changes!)
    this._sceneBufMod = null;
    this._ddgiBvh = null;
    this._ddgiXformKey = '';
    this._ddgiTopoRecs = [];
    this._ddgiObjScratch = [];
    this._ddgiScatterVer = -1;
    this._ddgiScatterCount = 0;
    this._ddgiTexRebuild = -1;
    this._ddgiRteEpoch = -1;
    this._ddgiHasWorldField = false;
    this._ddgiTlasBuilder = null;
    this._ddgiLastHdri = undefined;
    this.ddgiBvhRebuilds = 0;
    this.ddgiTlasRefits = 0;

    // Lazy VSM page rasterizer, screen-space VSM shadow resolver & 2-slot async readback ring (`10.04`, `P0-3`)
    this._vsmPagePipe = null;
    this._vsmPageBgl = null;
    this._vsmPageUniBuf = null;
    this._vsmPageUniData = new Float32Array(MAX_VSM_PAGE_DRAWS * 64);
    this._vsmPageBg = null;
    this._vsmPageBgInstBuf = null;
    this._vsmReadbacks = [null, null];
    this._vsmReading = [false, false];
    this._vsmReadSlot = 0;
    this._vsmPendingReqs = [];
    this._vsmSeeded = false;
    this._vsmSampleWgsl = '';
    this._vsmResolveBgl = null;
    this._vsmResolvePipe = null;
    this._vsmResolveMulPipe = null;
    this.vsmResolveDraws = 0;

    // Lazy RVT non-blocking 2-slot feedback readback, initial tile seeding & live RVT shading pass
    this._rvtReading = [false, false];
    this._rvtCopied = [false, false];
    this._rvtSeededKey = '';
    this._rvtSampleWgsl = '';
    this._rvtShadeBgl = null;
    this._rvtShadePipe = null;
    this._rvtApplyUniBuf = null;
    this._rvtApplyF32 = new Float32Array([0.85, 1e6, 0.35, 0]);
    this.rvtShadeDraws = 0;
  }

  get needsDepth() {
    return Boolean(this.vsmActive || this.rvtActive);
  }

  _syncDepthReq() {
    const want = this.needsDepth;
    if (want !== this._depthReq) {
      this._depthReq = want;
      this.r.requestDepthResolve?.(want);
    }
  }

  _freeDdgiBvh() {
    this._ddgiBvh?.destroy?.();
    this._ddgiBvh = null;
    this._ddgiXformKey = '';
    this._ddgiTopoRecs = [];
    this._ddgiObjScratch = [];
    this._ddgiScatterVer = -1;
    this._ddgiScatterCount = 0;
    this._ddgiTexRebuild = -1;
    this._ddgiRteEpoch = -1;
    this._ddgiHasWorldField = false;
    this._ddgiTlasBuilder?.destroy?.();
    this._ddgiTlasBuilder = null;
    this._ddgiLastHdri = undefined;
  }

  _freeVsmExtras() {
    this._vsmPageUniBuf?.destroy?.();
    for (let i = 0; i < 2; i++) {
      try { this._vsmReadbacks[i]?.destroy?.(); } catch { /* gone */ }
      this._vsmReadbacks[i] = null;
      this._vsmReading[i] = false;
    }
    this._vsmPageUniBuf = null;
    this._vsmPagePipe = null;
    this._vsmPageBgl = null;
    this._vsmPageBg = null;
    this._vsmPageBgInstBuf = null;
    this._vsmResolveBgl = null;
    this._vsmResolvePipe = null;
    this._vsmResolveMulPipe = null;
    this._vsmReadSlot = 0;
    this._vsmPendingReqs = [];
    this._vsmSeeded = false;
  }

  _freeRvtExtras() {
    try { this._rvtApplyUniBuf?.destroy?.(); } catch { /* gone */ }
    this._rvtApplyUniBuf = null;
    this._rvtShadeBgl = null;
    this._rvtShadePipe = null;
  }

  async setGI(mode, opts = {}) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.gi;
    const enable = mode === 'ddgi' || mode === true || (typeof mode === 'object' && mode !== null && mode.mode === 'ddgi');
    if (!enable) {
      if (this.ddgi || this.ddgiActive) {
        this._freeDdgiBvh();
        this.ddgi?.dispose?.();
        this.ddgi = null;
        this.ddgiActive = false;
        r._syncDdgiState?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    const cfg = typeof mode === 'object' && mode !== null ? { ...mode, ...opts } : (opts ?? {});
    const [{ CascadedDdgiSystem, DDGI_SAMPLE_INCLUDE_WGSL }, sceneBufMod] = await Promise.all([
      import('./ddgi-cascade.mjs'),
      this._sceneBufMod ? Promise.resolve(this._sceneBufMod) : import('./scene-buffers.mjs'),
    ]);
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.gi) return null;
    this._sceneBufMod = sceneBufMod;
    this._freeDdgiBvh();
    this.ddgi?.dispose?.();
    this.ddgi = new CascadedDdgiSystem(dev, cfg);
    this.ddgiActive = true;
    const startIdx = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('const DDGI_PI');
    const endIdx = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('@group(0) @binding(23)');
    if (startIdx >= 0 && endIdx > startIdx) {
      r._pipes?.setDdgiWgsl?.(DDGI_SAMPLE_INCLUDE_WGSL.slice(startIdx, endIdx));
    }
    r._syncDdgiState?.();
    return this.ddgi;
  }

  async setVsm(opts = true) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.vsm;
    if (!opts || opts === 'off') {
      if (this.vsm || this.vsmActive) {
        this._freeVsmExtras();
        this.vsm?.dispose?.();
        this.vsm = null;
        this.vsmActive = false;
        this._syncDepthReq();
        r.invalidateSunShadow?.();
        r._ensureOptionalTargets?.();
        r._bind?.();
        r.opts.onNeedsFrame?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    warnOnce(VSM_EXPERIMENTAL_WARN);
    const cfg = typeof opts === 'object' ? opts : {};
    const { VirtualShadowMapSystem, VSM_SAMPLE_INCLUDE_WGSL } = await import('./vsm.mjs');
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.vsm) return null;
    this._freeVsmExtras();
    this.vsm?.dispose?.();
    this.vsm = new VirtualShadowMapSystem(dev, { isMobile: r._isMobileTbdr, ...cfg });
    this._vsmSampleWgsl = VSM_SAMPLE_INCLUDE_WGSL;
    this.vsmActive = true;
    this._syncDepthReq();
    r._ensureOptionalTargets?.(true);
    if (r._hdrReady) await r._hdrReady;
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.vsm) return null;
    r._bind?.();
    r.opts.onNeedsFrame?.();
    return this.vsm;
  }

  async setRvt(opts = true) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.rvt;
    if (!opts || opts === 'off') {
      if (this.rvt || this.rvtActive) {
        this._freeRvtExtras();
        this.rvt?.dispose?.();
        this.rvt = null;
        this.rvtActive = false;
        this._rvtReading = [false, false];
        this._rvtCopied = [false, false];
        this._rvtSeededKey = '';
        this._syncDepthReq();
        r.opts.onNeedsFrame?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    warnOnce(RVT_EXPERIMENTAL_WARN);
    const cfg = typeof opts === 'object' ? opts : {};
    const { RuntimeVirtualTextureSystem, RVT_SAMPLE_INCLUDE_WGSL } = await import('./rvt.mjs');
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.rvt) return null;
    this._freeRvtExtras();
    this.rvt?.dispose?.();
    this.rvt = new RuntimeVirtualTextureSystem(dev, cfg);
    this._rvtSampleWgsl = RVT_SAMPLE_INCLUDE_WGSL;
    this._rvtApplyF32[0] = cfg.blendWeight ?? 0.85;
    this._rvtApplyF32[1] = cfg.maxHeight ?? 1e6;
    this._rvtApplyF32[2] = cfg.minNormalY ?? 0.35;
    this._rvtReading = [false, false];
    this._rvtCopied = [false, false];
    this._rvtSeededKey = '';
    this.rvtActive = true;
    this._syncDepthReq();
    r._ensureOptionalTargets?.(true);
    if (r._hdrReady) await r._hdrReady;
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.rvt) return null;
    r._bind?.();
    r.opts.onNeedsFrame?.();
    return this.rvt;
  }

  async setPlanetAtmosphere(opts = true) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.atmo;
    if (!opts || opts === 'off') {
      if (this.planetAtmo || this.planetAtmoActive) {
        r.removeCustomPass?.(PLANET_SKY_PASS_ID);
        this.planetAtmo?.dispose?.();
        this.planetAtmo = null;
        this.planetAtmoActive = false;
        this._planetCenter64 = null;
        r.opts.onNeedsFrame?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    const cfg = typeof opts === 'object' ? opts : {};
    const { PlanetaryAtmosphereSystem, PLANET_ATMO_SAMPLE_INCLUDE_WGSL } = await import('./planet-atmo.mjs');
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.atmo) return null;
    r.removeCustomPass?.(PLANET_SKY_PASS_ID);
    this.planetAtmo?.dispose?.();
    const atmo = new PlanetaryAtmosphereSystem(dev, cfg);
    this.planetAtmo = atmo;
    this._planetCenter64 = cfg.planetCenter64 ?? null;
    this.planetAtmoActive = true;
    const F = GPUShaderStage.FRAGMENT;
    const skyWgsl = buildPlanetSkyPassWgsl(PLANET_ATMO_SAMPLE_INCLUDE_WGSL);
    r.addRenderPass({
      id: PLANET_SKY_PASS_ID,
      stage: 'postOpaque',
      builtinOpaqueGbuf: true,
      depthWrite: false,
      depthCompare: 'equal',
      includeFrameBindGroup: true,
      wgsl: skyWgsl,
      vertexEntry: 'vs_planet_sky',
      fragmentEntry: 'fs_planet_sky',
      directFragmentEntry: 'fs_planet_sky_direct',
      bindGroupLayoutEntries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: F, sampler: { type: 'filtering' } },
      ],
      createResources({ device, bindGroupLayout }) {
        const bg = device.createBindGroup({
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: atmo.uniformBuf } },
            { binding: 1, resource: atmo.skyViewView },
            { binding: 2, resource: atmo.lutSampler },
          ],
        });
        return { bg };
      },
      draw(pass, { resources }) {
        if (!atmo.disposed && resources?.bg) {
          pass.setBindGroup(1, resources.bg);
          pass.draw(3);
        }
      },
    });
    r.opts.onNeedsFrame?.();
    return this.planetAtmo;
  }

  getDdgiBindings() {
    if (!this.ddgiActive || !this.ddgi || this.ddgi._disposed) return null;
    return {
      irrView: this.ddgi.ddgiIrrView,
      distView: this.ddgi.ddgiDistView,
      uniformBuf: this.ddgi.cascadeUniformBuf,
    };
  }

  _ensureDdgiBvh(rte64, enc = null) {
    const r = this.r, w = r._world;
    if (!w || !this._sceneBufMod?.sceneToBuffers || !r.device) return null;
    if (w._dirtyPosPlans?.size) w.flushPendingPositions();
    const ox = rte64[0] || 0, oy = rte64[1] || 0, oz = rte64[2] || 0;
    const rteEpoch = r._floatingOrigin.epoch;
    const xformKey = `${w.shadowVersion}:${rteEpoch}`;
    const texRebuild = r._textures?.rebuildCount ?? 0;
    const scatterVer = w.scatterVersion ?? 0;
    const list = w.records.list;

    const isValidDdgiMesh = (src) => {
      if (!src) return false;
      const g = typeof src.getBlasProxy === 'function' ? (src.getBlasProxy() ?? src) : src;
      if (!g?.positions || g.positions.length < 9) return false;
      if (g.indices && g.indices.length < 3) return false;
      return true;
    };

    const matSig = (mat) => {
      if (!mat) return '-1:-1:0:0:';
      const lk = mat.look;
      const im = mat.images;
      const fg = lk?.fieldGraph;
      const uStr = fg && lk?.uniforms ? JSON.stringify(lk.uniforms) : '';
      return `${mat.slot ?? -1}:${im?.layer ?? -1}:${im?.flags ?? 0}:${lk?.alphaCutoff ?? 0}:${fg?.hash ?? ''}:${uStr}`;
    };

    // Count visible scatter layers
    const scatterList = w.scatter ?? [];
    let visibleScatterLayers = 0;
    for (let si = 0; si < scatterList.length; si++) {
      const s = scatterList[si];
      if (!s || s.hidden || !(s.count > 0) || !isValidDdgiMesh(s.mesh?.source)) continue;
      visibleScatterLayers++;
    }

    // Fast topology check: same visible records/subRecords, meshes, material slots/textures/fieldGraphs, and scatter version
    let visCount = 0;
    let topoSame = Boolean(
      this._ddgiBvh
      && (this._ddgiTopoRecs.length > 0 || this._ddgiScatterCount > 0)
      && this._ddgiTexRebuild === texRebuild
      && this._ddgiScatterVer === scatterVer
      && this._ddgiScatterCount === visibleScatterLayers
      && !(this._ddgiScatterCount > 0 && this._ddgiRteEpoch !== rteEpoch)
      && !this._ddgiHasWorldField
    );
    for (let i = 0; i < list.length; i++) {
      const rec = list[i];
      if (!rec.visible || !isValidDdgiMesh(rec.mesh?.source)) continue;
      if (rec.subRecords?.length) {
        for (let k = 0; k < rec.subRecords.length; k++) {
          const sub = rec.subRecords[k];
          if (topoSame) {
            const prev = this._ddgiTopoRecs[visCount];
            if (!prev || prev.rec !== rec || prev.mesh !== rec.mesh.source || prev.sliceStart !== sub.sliceStart || prev.sliceCount !== sub.sliceCount || prev.matSig !== matSig(sub.material)) {
              topoSame = false;
            }
          }
          visCount++;
        }
      } else {
        if (topoSame) {
          const prev = this._ddgiTopoRecs[visCount];
          if (!prev || prev.rec !== rec || prev.mesh !== rec.mesh.source || prev.sliceStart !== -1 || prev.matSig !== matSig(rec.material)) {
            topoSame = false;
          }
        }
        visCount++;
      }
    }
    if (visCount === 0 && visibleScatterLayers === 0) { if (this._ddgiBvh) this._freeDdgiBvh(); return null; }
    if (topoSame && visCount !== this._ddgiTopoRecs.length) topoSame = false;

    if (topoSame) {
      if (this._ddgiXformKey === xformKey) return this._ddgiBvh;
      if (this._ddgiScatterCount === 0) {
        for (let i = 0; i < visCount; i++) {
          const rec = this._ddgiTopoRecs[i].rec;
          const m = this._ddgiObjScratch[i].matrix;
          m.set(rec.matrix);
          m[12] = rec.pos64[0] - ox;
          m[13] = rec.pos64[1] - oy;
          m[14] = rec.pos64[2] - oz;
        }
        if (enc && this._sceneBufMod.GpuTlasBuilder && !this._ddgiTlasBuilder) {
          this._ddgiTlasBuilder = new this._sceneBufMod.GpuTlasBuilder(r.device, { initialCapacity: visCount });
        }
        const refitted = this._sceneBufMod.refitPackedSceneTransforms(this._ddgiBvh, this._ddgiObjScratch, {
          device: r.device,
          encoder: enc,
          tlasBuilder: this._ddgiTlasBuilder,
        });
        if (refitted) {
          this._ddgiXformKey = xformKey;
          this._ddgiRteEpoch = rteEpoch;
          this.ddgiTlasRefits++;
          return this._ddgiBvh;
        }
      }
      // Refit returned null or scatter layers require RTE rebase -> fall through to full CWBVH rebuild!
    }

    // Topology / texture / scatter / world-space field changed: full CWBVH BLAS + TLAS build.
    const hadPrevTex = this._ddgiTexRebuild >= 0 && this._ddgiTexRebuild !== texRebuild;
    this._freeDdgiBvh();
    const topoRecs = [];
    const objects = [];
    const materialImages = new Map();
    const normalizedMaterials = new Set();
    const registerGpuMat = (mat) => {
      if (!mat) return undefined;
      const desc = mat.look ?? mat.source ?? {};
      if (mat.look) normalizedMaterials.add(mat.look);
      if (mat.images && !materialImages.has(desc)) materialImages.set(desc, mat.images);
      return desc;
    };
    let hasWorldField = false;
    const checkWorldField = (mat) => {
      const fg = mat?.look?.fieldGraph;
      if (!fg) return;
      const used = fg.usedInputs;
      if (!used || (Array.isArray(used) ? (used.includes('pos') || used.includes('normal')) : (used.has?.('pos') || used.has?.('normal')))) {
        hasWorldField = true;
      }
    };

    for (let i = 0; i < list.length; i++) {
      const rec = list[i];
      if (!rec.visible || !isValidDdgiMesh(rec.mesh?.source)) continue;
      if (rec.subRecords?.length) {
        for (let k = 0; k < rec.subRecords.length; k++) {
          const sub = rec.subRecords[k];
          const m = new Float32Array(rec.matrix);
          m[12] = rec.pos64[0] - ox;
          m[13] = rec.pos64[1] - oy;
          m[14] = rec.pos64[2] - oz;
          checkWorldField(sub.material);
          topoRecs.push({ rec, mesh: rec.mesh.source, sliceStart: sub.sliceStart, sliceCount: sub.sliceCount, matSig: matSig(sub.material) });
          objects.push({
            id: `${rec.id}:g${k}`,
            mesh: rec.mesh.source,
            matrix: m,
            sliceStart: sub.sliceStart,
            sliceCount: sub.sliceCount,
            material: registerGpuMat(sub.material),
          });
        }
      } else {
        const m = new Float32Array(rec.matrix);
        m[12] = rec.pos64[0] - ox;
        m[13] = rec.pos64[1] - oy;
        m[14] = rec.pos64[2] - oz;
        checkWorldField(rec.material);
        topoRecs.push({ rec, mesh: rec.mesh.source, sliceStart: -1, sliceCount: -1, matSig: matSig(rec.material) });
        objects.push({
          id: rec.id,
          mesh: rec.mesh.source,
          matrix: m,
          material: registerGpuMat(rec.material),
        });
      }
    }

    const scatterLayers = [];
    for (let si = 0; si < scatterList.length; si++) {
      const s = scatterList[si];
      if (!s || s.hidden || !(s.count > 0) || !isValidDdgiMesh(s.mesh?.source)) continue;
      const namedMaterials = new Map();
      if (s.named) {
        for (const [idx, mat] of s.named) {
          namedMaterials.set(idx, registerGpuMat(mat));
        }
      }
      scatterLayers.push({
        id: s.id,
        mesh: s.mesh.source,
        material: registerGpuMat(s.material),
        records: s.words,
        castShadow: s.castShadow,
        visible: true,
        _namedMaterials: namedMaterials,
      });
    }

    const packed = this._sceneBufMod.sceneToBuffers(
      { objects, scatterLayers, textures: w.scene?.textures, images: w.scene?.images },
      {
        device: r.device,
        materialImages,
        normalizedMaterials,
        customLayerMap: w.baker?.customLayerMap ?? null,
        rteOrigin: rte64,
      },
    );
    this._ddgiBvh = packed;
    this._ddgiTopoRecs = topoRecs;
    this._ddgiObjScratch = objects;
    this._ddgiXformKey = xformKey;
    this._ddgiScatterVer = scatterVer;
    this._ddgiScatterCount = visibleScatterLayers;
    this._ddgiTexRebuild = texRebuild;
    this._ddgiRteEpoch = rteEpoch;
    this._ddgiHasWorldField = hasWorldField;
    this.ddgiBvhRebuilds++;
    if (hadPrevTex) {
      this.ddgi?.invalidateAllProbes?.();
    }
    return packed;
  }

  _ensureVsmPageRaster() {
    const r = this.r, dev = r.device;
    if (this._vsmPagePipe || !dev) return;
    const V = GPUShaderStage.VERTEX;
    this._vsmPageBgl = dev.createBindGroupLayout({
      label: 'vsm-page-raster-bgl',
      entries: [
        { binding: 0, visibility: V, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
      ],
    });
    const mod = dev.createShaderModule({ label: 'vsm-page-raster', code: VSM_PAGE_RASTER_WGSL });
    this._vsmPagePipe = dev.createRenderPipeline({
      label: 'vsm-page-raster-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._vsmPageBgl] }),
      vertex: {
        module: mod,
        entryPoint: 'vs_vsm_page',
        buffers: [{
          arrayStride: VERTEX_STRIDE_BYTES,
          stepMode: 'vertex',
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 },
    });
    this._vsmPageUniBuf = dev.createBuffer({ label: 'vsm-page-mats', size: MAX_VSM_PAGE_DRAWS * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    for (let i = 0; i < 2; i++) {
      this._vsmReadbacks[i] = dev.createBuffer({ label: `vsm-req-readback-${i}`, size: this.vsm.reqBitmaskBuf.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
  }

  _ensureVsmResolve() {
    const dev = this.r.device;
    if (this._vsmResolvePipe || !dev || !this._vsmSampleWgsl) return;
    const F = GPUShaderStage.FRAGMENT;
    this._vsmResolveBgl = dev.createBindGroupLayout({
      label: 'vsm-resolve-bgl',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 3, visibility: F, sampler: { type: 'comparison' } },
        { binding: 20, visibility: F, texture: { sampleType: 'uint', viewDimension: '2d-array' } },
        { binding: 25, visibility: F, buffer: { type: 'uniform' } },
      ],
    });
    const mod = dev.createShaderModule({ label: 'vsm-resolve-wgsl', code: buildVsmResolveWgsl(this._vsmSampleWgsl) });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [this._vsmResolveBgl] });
    this._vsmResolvePipe = dev.createRenderPipeline({
      label: 'vsm-resolve-pipe',
      layout,
      vertex: { module: mod, entryPoint: 'vs_post' },
      fragment: { module: mod, entryPoint: 'fs_vsm_resolve', targets: [{ format: 'r8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    this._vsmResolveMulPipe = dev.createRenderPipeline({
      label: 'vsm-resolve-mul-pipe',
      layout,
      vertex: { module: mod, entryPoint: 'vs_post' },
      fragment: {
        module: mod,
        entryPoint: 'fs_vsm_resolve',
        targets: [{
          format: 'r8unorm',
          blend: {
            color: { srcFactor: 'zero', dstFactor: 'src', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  encodeVsmShadow(enc, { depthView, targetView, blendMul = false, width, height, drsW = width, drsH = height }) {
    if (this._disposed || !this.vsmActive || !this.vsm || this.vsm._disposed || !depthView || !targetView) return 0;
    const r = this.r, dev = r.device;
    if (!dev || !this.vsm.shadowAtlasView || !this.vsm.pageTableView || !this.vsm.uniformBuf) return 0;
    this._ensureVsmResolve();
    if (!this._vsmResolvePipe) return 0;
    const bg = dev.createBindGroup({
      layout: this._vsmResolveBgl,
      entries: [
        { binding: 0, resource: { buffer: r._frameBuffer } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: this.vsm.shadowAtlasView },
        { binding: 3, resource: r._sCmp },
        { binding: 20, resource: this.vsm.pageTableView },
        { binding: 25, resource: { buffer: this.vsm.uniformBuf } },
      ],
    });
    const pass = enc.beginRenderPass({
      label: 'vsm-shadow-resolve',
      colorAttachments: [{ view: targetView, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: blendMul ? 'load' : 'clear', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(blendMul ? this._vsmResolveMulPipe : this._vsmResolvePipe);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    this.vsmResolveDraws++;
    return 1;
  }

  _ensureRvtShade() {
    const dev = this.r.device;
    if (this._rvtShadePipe || !dev || !this._rvtSampleWgsl) return;
    const F = GPUShaderStage.FRAGMENT;
    this._rvtApplyUniBuf = dev.createBuffer({ label: 'rvt-apply-uni', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._rvtShadeBgl = dev.createBindGroupLayout({
      label: 'rvt-shade-bgl',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, visibility: F, sampler: { type: 'filtering' } },
        { binding: 3, visibility: F, texture: { sampleType: 'uint', viewDimension: '2d-array' } },
        { binding: 4, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 5, visibility: F, buffer: { type: 'uniform' } },
        { binding: 6, visibility: F, buffer: { type: 'uniform' } },
      ],
    });
    const mod = dev.createShaderModule({ label: 'rvt-shade-wgsl', code: buildRvtShadeWgsl(this._rvtSampleWgsl) });
    this._rvtShadePipe = dev.createRenderPipeline({
      label: 'rvt-shade-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._rvtShadeBgl] }),
      vertex: { module: mod, entryPoint: 'vs_post' },
      fragment: {
        module: mod,
        entryPoint: 'fs_rvt_shade',
        targets: [{
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  encodeRvtShade(enc, { depthView, targetView, width, height, drsW = width, drsH = height }) {
    if (this._disposed || !this.rvtActive || !this.rvt || this.rvt._disposed || !this.rvt.gpu || !depthView || !targetView) return 0;
    const r = this.r, dev = r.device, gpu = this.rvt.gpu;
    if (!dev || !gpu.pageTableView || !gpu.atlasView || !gpu.worldUniBuf || !r._sClm) return 0;
    this._ensureRvtShade();
    if (!this._rvtShadePipe) return 0;
    dev.queue.writeBuffer(this._rvtApplyUniBuf, 0, this._rvtApplyF32);
    const bg = dev.createBindGroup({
      layout: this._rvtShadeBgl,
      entries: [
        { binding: 0, resource: { buffer: r._frameBuffer } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: r._sClm },
        { binding: 3, resource: gpu.pageTableView },
        { binding: 4, resource: gpu.atlasView },
        { binding: 5, resource: { buffer: gpu.worldUniBuf } },
        { binding: 6, resource: { buffer: this._rvtApplyUniBuf, offset: 0, size: 16 } },
      ],
    });
    const pass = enc.beginRenderPass({
      label: 'rvt-world-shade',
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(this._rvtShadePipe);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    this.rvtShadeDraws++;
    return 1;
  }

  encodePreOpaque(enc, ctx) {
    if (this._disposed) return;
    const r = this.r;
    const e = r._settings.environment;
    const eye64 = ctx.eye64 ?? r._eye64;
    const rte64 = ctx.rteOrigin64 ?? r._rteOrigin;

    if (this.planetAtmoActive && this.planetAtmo && !this.planetAtmo.disposed) {
      const f = r._fF;
      this.planetAtmo.updatePlanetFrame({
        eye64,
        planetCenter64: this._planetCenter64,
        planetRadiusKm: this.planetAtmo.params.planetRadiusKm,
        atmoTopKm: this.planetAtmo.params.atmoTopKm,
        sunDir: e.sunDir,
        sunColor: e.sunColor,
        sunPower: e.sunIntensity,
        ambientScale: e.ambientIntensity,
        camFwd: [f[60], f[61], f[62]],
        camRightSpan: [f[52], f[53], f[54]],
        camUpSpan: [f[56], f[57], f[58]],
      });
      this.planetAtmo.encodeLutPasses(enc);
    }

    if (this.vsmActive && this.vsm && !this.vsm._disposed) {
      const reqPages = this._vsmPendingReqs.length ? this._vsmPendingReqs.splice(0) : null;
      const seed = !this._vsmSeeded ? [] : null;
      if (seed) {
        this._vsmSeeded = true;
        for (let l = 0; l < Math.min(3, this.vsm.levels); l++) {
          for (let ty = 31; ty <= 32; ty++) for (let tx = 31; tx <= 32; tx++) seed.push({ level: l, tx, ty });
        }
      }
      const combined = reqPages && seed ? [...seed, ...reqPages] : (reqPages ?? seed);
      const upd = this.vsm.update(eye64, e.sunDir, rte64, { width: ctx.width, height: ctx.height, requestedPages: combined ?? undefined });
      const w = r._world;
      if (upd?.pendingOps?.length && w?.vertexBuffer && w?.indexBuffer && w?.instances?.buffer && w.lists?.shadow?.length) {
        this._ensureVsmPageRaster();
        const pps = this.vsm.pool.pagesPerSide;
        const slotMap = new Map();
        let slots = 0;
        for (let i = 0; i < upd.pendingOps.length && slots < MAX_VSM_PAGE_DRAWS; i++) {
          const op = upd.pendingOps[i];
          if (op.op !== 'renderStatic' && op.op !== 'renderDynamic') continue;
          const ld = this.vsm.currentClipmap?.levels?.[op.level];
          if (!ld) continue;
          const base = slots * 64;
          const vpX = (((op.tx - ld.originModX) % pps) + pps) % pps;
          const vpY = (((op.ty - ld.originModY) % pps) + pps) % pps;
          this._vsmPageUniData.set(ld.lightViewProj, base);
          this._vsmPageUniData[base + 16] = pps;
          this._vsmPageUniData[base + 17] = (pps - 1) - 2 * vpX;
          this._vsmPageUniData[base + 18] = 2 * vpY - (pps - 1);
          this._vsmPageUniData[base + 19] = 0;
          slotMap.set(op, slots++);
        }
        if (slots > 0) {
          r.device.queue.writeBuffer(this._vsmPageUniBuf, 0, this._vsmPageUniData.subarray(0, slots * 64));
        }
        if (!this._vsmPageBg || this._vsmPageBgInstBuf !== w.instances.buffer) {
          this._vsmPageBgInstBuf = w.instances.buffer;
          this._vsmPageBg = r.device.createBindGroup({
            layout: this._vsmPageBgl,
            entries: [
              { binding: 0, resource: { buffer: this._vsmPageUniBuf, offset: 0, size: 80 } },
              { binding: 1, resource: { buffer: w.instances.buffer } },
            ],
          });
        }
        const shadowItems = w.lists.shadow;
        this.vsm.encodeShadowPasses(enc, (rp, op) => {
          const slot = slotMap.get(op);
          if (slot === undefined) return;
          rp.setPipeline(this._vsmPagePipe);
          rp.setBindGroup(0, this._vsmPageBg, [slot * 256]);
          rp.setVertexBuffer(0, w.vertexBuffer);
          let curIdxFmt = null;
          for (let i = 0; i < shadowItems.length; i++) {
            const it = shadowItems[i];
            if (!it.n || it.sk) continue;
            const fmt = it.mesh.indexFormat ?? 'uint32';
            if (fmt !== curIdxFmt) { curIdxFmt = fmt; rp.setIndexBuffer(fmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, fmt); }
            rp.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
          }
        });
      } else {
        this.vsm.encodeShadowPasses(enc);
      }
    }

    if (this.rvtActive && this.rvt && !this.rvt._disposed) {
      this.rvt.updateCamera(eye64, rte64);
      const seedKey = `${Math.floor(eye64[0] / this.rvt.baseTileMeters)}:${Math.floor(eye64[2] / this.rvt.baseTileMeters)}`;
      if (seedKey !== this._rvtSeededKey) {
        this._rvtSeededKey = seedKey;
        const n = this.rvt.indirectionSize;
        const c = n >> 1;
        for (let m = 0; m < Math.min(3, this.rvt.mipCount); m++) {
          const ox = this.rvt._windowOriginX[m] + c;
          const oz = this.rvt._windowOriginY[m] + c;
          for (let dy = -1; dy <= 0; dy++) for (let dx = -1; dx <= 0; dx++) this.rvt._enqueueTile(m, ox + dx, oz + dy, 100 - m);
        }
      }
      const jobs = this.rvt.dequeueBakeBatch();
      if (jobs.length > 0) this.rvt.encodeBakePass(enc, jobs, { timeSec: ctx.time });
      if (this.rvt.gpu?.worldUniBuf) {
        r.device.queue.writeBuffer(this.rvt.gpu.worldUniBuf, 0, this.rvt.packWorldUniforms());
      }
      this.rvt.uploadPageTables();
    }

    if (this.ddgiActive && this.ddgi && !this.ddgi._disposed) {
      const bvh = this._ensureDdgiBvh(rte64, enc);
      const hdri = r._hdri?.isActive ? r._hdri : null;
      const skyBaked = !hdri && e.preset !== 'studio' && e.cloudCoverage > 0.01 && Boolean(r._skyBaker);
      const envSrc = hdri ?? (skyBaked ? r._skyBaker : r._hdriFallback);
      if (this._ddgiLastHdri !== undefined && this._ddgiLastHdri !== hdri) {
        this.ddgi.invalidateAllProbes?.();
      }
      this._ddgiLastHdri = hdri;
      this.ddgi.updateOrigin64(eye64, rte64, {
        sunDir: e.sunDir,
        sunColor: e.sunColor,
        sunPower: e.sunIntensity,
        ambStrength: e.ambientIntensity,
        skyZenith: e.skyZenith,
        skyHorizon: e.skyHorizon,
        tlasInstanceCount: bvh?.instanceCount ?? 0,
        hdriIntensity: hdri ? e.hdriIntensity : (skyBaked ? 1.0 : 0),
        hdriRotation: hdri ? e.hdriRotation : 0,
        hdriMaxMip: hdri ? Math.max(0, (hdri.mipCount || 6) - 1) : (skyBaked ? Math.max(0, (r._skyBaker.mipCount || 6) - 1) : 0),
        hdriMode: hdri ? (e.hdriBackground ? 2 : 1) : (skyBaked ? 0.5 : 0),
        packedLights: r._lightData,
        packedLightCount: r._settings.lights.length,
      });
      if (bvh?.gpu) {
        const texViews = r._textures?.views?.();
        const plainAlb = r._plain?.albedo?.view ?? null;
        const matTex = texViews ? {
          albedoView: texViews.main?.albedoView ?? plainAlb,
          extAlbedoView: texViews.ext?.albedoView ?? plainAlb,
          sampler: r._sRep ?? null,
        } : null;
        this.ddgi.encodeTracePass(enc, bvh.gpu, this.vsmActive ? this.vsm : null, envSrc, matTex);
      }
      this.ddgi.encodeUpdatePass(enc);
    }
  }

  encodePostDepth(enc, ctx, depthView, drsW = ctx.width, drsH = ctx.height) {
    if (this._disposed || !depthView) return;
    const r = this.r;
    if (this.vsmActive && this.vsm && !this.vsm._disposed) {
      this._ensureVsmPageRaster();
      this.vsm.encodeMarkPass(enc, depthView, ctx.frameUniformBuffer, ctx.width, ctx.height);
      const slot = (this._vsmReadSlot++) & 1;
      const rb = this._vsmReadbacks[slot];
      if (rb && !this._vsmReading[slot] && (rb.mapState ?? 'unmapped') === 'unmapped' && typeof enc.copyBufferToBuffer === 'function') {
        enc.copyBufferToBuffer(this.vsm.reqBitmaskBuf, 0, rb, 0, this.vsm.reqBitmaskBuf.size);
        this._vsmReading[slot] = true;
        r.device.queue.onSubmittedWorkDone?.().then(() => {
          if (this._disposed || rb.destroyed || (rb.mapState ?? 'unmapped') !== 'unmapped') { this._vsmReading[slot] = false; return; }
          return rb.mapAsync(GPUMapMode.READ).then(() => {
            if (!this._disposed && this.vsm && !this.vsm._disposed) {
              const bits = new Uint32Array(rb.getMappedRange().slice(0));
              const reqs = [];
              for (let w = 0; w < bits.length && reqs.length < 64; w++) {
                let m = bits[w] >>> 0;
                while (m !== 0 && reqs.length < 64) {
                  const lsb = m & -m;
                  const bit = 31 - Math.clz32(lsb);
                  m ^= lsb;
                  const key = (w << 5) | bit;
                  const level = key >>> 12;
                  const ty = (key >>> 6) & 63;
                  const tx = key & 63;
                  if (level < this.vsm.levels) reqs.push({ level, tx, ty });
                }
              }
              if (reqs.length) this._vsmPendingReqs = reqs;
            }
            rb.unmap();
          });
        }).catch(() => { /* device lost or disposed during VSM readback */ }).finally(() => { this._vsmReading[slot] = false; });
      }
    }
    if (this.rvtActive && this.rvt && !this.rvt._disposed) {
      const slot = (this._readbackSlot++) & 1;
      const fbW = Math.max(1, (drsW ?? ctx.width) | 0);
      const fbH = Math.max(1, (drsH ?? ctx.height) | 0);
      this.rvt.encodeFeedbackPass(enc, depthView, r._invViewProj, fbW, fbH, { readbackSlot: slot });
      const snap = this.rvt.getFeedbackSnapshot?.(slot) ?? null;
      const rb = this.rvt.gpu?.feedbackReadback?.[slot];
      if (rb && !this._rvtReading[slot] && (rb.mapState ?? 'unmapped') === 'unmapped') {
        this._rvtReading[slot] = true;
        r.device.queue.onSubmittedWorkDone?.().then(() => {
          if (this._disposed || rb.destroyed || (rb.mapState ?? 'unmapped') !== 'unmapped') { this._rvtReading[slot] = false; return; }
          return rb.mapAsync(GPUMapMode.READ).then(() => {
            if (!this._disposed && this.rvt && !this.rvt._disposed) {
              const keys = new Uint32Array(rb.getMappedRange().slice(0));
              this.rvt.processFeedbackKeys(keys, snap);
            }
            rb.unmap();
          });
        }).catch(() => { /* device lost or disposed during RVT feedback readback */ }).finally(() => { this._rvtReading[slot] = false; });
      }
    }
  }

  getState() {
    return {
      ddgi: this.ddgi,
      vsm: this.vsm,
      rvt: this.rvt,
      planetAtmo: this.planetAtmo,
      ddgiActive: this.ddgiActive,
      vsmActive: this.vsmActive,
      rvtActive: this.rvtActive,
      planetAtmoActive: this.planetAtmoActive,
      ddgiBvhRebuilds: this.ddgiBvhRebuilds,
      ddgiTlasRefits: this.ddgiTlasRefits,
      vsmResolveDraws: this.vsmResolveDraws,
      rvtShadeDraws: this.rvtShadeDraws,
    };
  }

  destroy() {
    if (this._disposed) return;
    this._disposed = true;
    this.r.removeCustomPass?.(PLANET_SKY_PASS_ID);
    this._freeDdgiBvh();
    this._freeVsmExtras();
    this._freeRvtExtras();
    for (const sys of [this.ddgi, this.vsm, this.rvt, this.planetAtmo]) {
      try { sys?.dispose?.(); } catch { /* GPU resources may already be released with device */ }
    }
    this.ddgi = this.vsm = this.rvt = this.planetAtmo = null;
    this.ddgiActive = this.vsmActive = this.rvtActive = this.planetAtmoActive = false;
    this._syncDepthReq();
  }
}
