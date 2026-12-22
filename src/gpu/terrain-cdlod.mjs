// @gelatin/engine/gpu/terrain-cdlod — Lazy WebGPU 1.0 CDLOD Continuous-Morphing Terrain Pass
// Strict WebGPU 1.0 baseline (`r32float` height atlas with manual bilinear + analytic gradients,
// zero T-junctions via Strugar continuous vertex morphing, CSM shadow reception, RVT/VSM depth write,
// and direct-to-swapchain fast path). `0 B` in eager `/gpu` and `/world` bundles.
import { COMMON_WGSL, G0_F, SHD_OPAQUE_COMMON_WGSL } from './pbr-include.mjs';

export const CDLOD_HOLE_SENTINEL = -1e30;
export const CDLOD_PATCH_STRIDE_FLOATS = 12; // 48 bytes (3 x vec4f, 16-byte aligned)
export const CDLOD_PATCH_STRIDE_BYTES = CDLOD_PATCH_STRIDE_FLOATS * 4;
export const CDLOD_UNIFORM_BYTES = 64; // 4 x vec4f
const ZERO_ORIGIN64 = new Float64Array(3);

const TERRAIN_SAMPLE_WGSL = /* wgsl */ `
const CDLOD_HOLE_THRESHOLD: f32 = -1e19;

struct TerrainUniforms {
  gridParams: vec4f,  // (quadsPerSide, invQuads, tileResolution, heightScale)
  biomeLow: vec4f,    // (r, g, b, roughness)
  biomeRock: vec4f,   // (r, g, b, slopeThreshold)
  biomeSnow: vec4f,   // (r, g, b, snowAltitudeRte)
};

struct TerrainPatchGpu {
  originScale: vec4f, // (originX_rte, originZ_rte, patchScale, rteOriginY)
  morphMeta: vec4f,   // (morphStart, morphEnd, tileLayerF32, lodLevelF32)
  tileUvRect: vec4f,  // (uMin, vMin, uSpan, vSpan)
};

@group(1) @binding(0) var<uniform> u_terrain: TerrainUniforms;
@group(1) @binding(1) var<storage, read> patches: array<TerrainPatchGpu>;
@group(1) @binding(2) var heightAtlas: texture_2d_array<f32>;

struct HeightSample {
  h: f32,
  dhdx: f32,
  dhdz: f32,
  hole: f32,
};

fn loadHeightTexel(tc: vec2i, maxIdx: i32, layer: i32) -> f32 {
  let c = clamp(tc, vec2i(0), vec2i(maxIdx));
  return textureLoad(heightAtlas, c, layer, 0).r;
}

fn sampleHeightTile(uv01: vec2f, tileRes: i32, layer: i32, tileWorldSpan: f32) -> HeightSample {
  let maxIdx = max(tileRes - 1, 1);
  let fc = clamp(uv01, vec2f(0.0), vec2f(1.0)) * f32(maxIdx);
  let i0 = clamp(vec2i(floor(fc)), vec2i(0), vec2i(maxIdx));
  let i1 = min(i0 + vec2i(1), vec2i(maxIdx));
  let f = clamp(fc - vec2f(i0), vec2f(0.0), vec2f(1.0));

  let h00 = loadHeightTexel(vec2i(i0.x, i0.y), maxIdx, layer);
  let h10 = loadHeightTexel(vec2i(i1.x, i0.y), maxIdx, layer);
  let h01 = loadHeightTexel(vec2i(i0.x, i1.y), maxIdx, layer);
  let h11 = loadHeightTexel(vec2i(i1.x, i1.y), maxIdx, layer);

  let isH00 = h00 < CDLOD_HOLE_THRESHOLD;
  let isH10 = h10 < CDLOD_HOLE_THRESHOLD;
  let isH01 = h01 < CDLOD_HOLE_THRESHOLD;
  let isH11 = h11 < CDLOD_HOLE_THRESHOLD;
  let anyHole = isH00 || isH10 || isH01 || isH11;

  var fb = 0.0;
  if (!isH00) { fb = h00; }
  else if (!isH10) { fb = h10; }
  else if (!isH01) { fb = h01; }
  else if (!isH11) { fb = h11; }

  let s00 = select(h00, fb, isH00);
  let s10 = select(h10, fb, isH10);
  let s01 = select(h01, fb, isH01);
  let s11 = select(h11, fb, isH11);

  let h = mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);

  let ic = clamp(vec2i(round(fc)), vec2i(0), vec2i(maxIdx));
  let hL0 = loadHeightTexel(vec2i(max(ic.x - 1, 0), ic.y), maxIdx, layer);
  let hR0 = loadHeightTexel(vec2i(min(ic.x + 1, maxIdx), ic.y), maxIdx, layer);
  let hD0 = loadHeightTexel(vec2i(ic.x, max(ic.y - 1, 0)), maxIdx, layer);
  let hU0 = loadHeightTexel(vec2i(ic.x, min(ic.y + 1, maxIdx)), maxIdx, layer);
  let hL = select(hL0, h, hL0 < CDLOD_HOLE_THRESHOLD);
  let hR = select(hR0, h, hR0 < CDLOD_HOLE_THRESHOLD);
  let hD = select(hD0, h, hD0 < CDLOD_HOLE_THRESHOLD);
  let hU = select(hU0, h, hU0 < CDLOD_HOLE_THRESHOLD);
  let texStep = max(tileWorldSpan / f32(maxIdx), 1e-4);
  let spanX = f32(max(min(ic.x + 1, maxIdx) - max(ic.x - 1, 0), 1)) * texStep;
  let spanZ = f32(max(min(ic.y + 1, maxIdx) - max(ic.y - 1, 0), 1)) * texStep;
  return HeightSample(h * u_terrain.gridParams.w, (hR - hL) * u_terrain.gridParams.w / spanX, (hU - hD) * u_terrain.gridParams.w / spanZ, select(0.0, 1.0, anyHole));
}

fn evalTerrainVertex(gridPos: vec2f, tp: TerrainPatchGpu) -> array<vec4f, 3> {
  let invQ = u_terrain.gridParams.y;
  let tileRes = i32(u_terrain.gridParams.z);
  let layer = max(i32(round(tp.morphMeta.z)), 0);
  let uvBase = gridPos * invQ;
  let tileUvBase = tp.tileUvRect.xy + uvBase * tp.tileUvRect.zw;
  let tileSpan = tp.originScale.z / max(tp.tileUvRect.z, 1e-4);

  let hBase = sampleHeightTile(tileUvBase, tileRes, layer, tileSpan);
  let baseWp = vec3f(
    tp.originScale.x + uvBase.x * tp.originScale.z,
    hBase.h - tp.originScale.w,
    tp.originScale.y + uvBase.y * tp.originScale.z,
  );
  let dist = length(baseWp - u_frame.camPosTime.xyz);
  let morph = smoothstep(tp.morphMeta.x, max(tp.morphMeta.y, tp.morphMeta.x + 1e-4), dist);

  // Continuous Strugar CDLOD morph: odd grid coordinates slide smoothly onto parent even grid coordinates.
  let snappedGrid = floor(gridPos * 0.5) * 2.0;
  let morphedGrid = mix(gridPos, snappedGrid, morph);
  let uvMorphed = morphedGrid * invQ;
  let tileUv = tp.tileUvRect.xy + uvMorphed * tp.tileUvRect.zw;
  let hs = sampleHeightTile(tileUv, tileRes, layer, tileSpan);

  let wp = vec3f(
    tp.originScale.x + uvMorphed.x * tp.originScale.z,
    hs.h - tp.originScale.w,
    tp.originScale.y + uvMorphed.y * tp.originScale.z,
  );
  let wn = safeNormalize(vec3f(-hs.dhdx, 1.0, -hs.dhdz), vec3f(0.0, 1.0, 0.0));
  return array<vec4f, 3>(
    vec4f(wp, hs.h),
    vec4f(wn, hs.hole),
    vec4f(uvMorphed, morph, tp.morphMeta.w),
  );
}
`;

export const CDLOD_TERRAIN_WGSL = `${COMMON_WGSL}
${G0_F}
@group(0) @binding(6) var shadowMap: texture_depth_2d_array;
@group(0) @binding(7) var shadowSampler: sampler_comparison;
@group(0) @binding(11) var hdriEnvTex: texture_2d<f32>;
@group(0) @binding(12) var hdriIrrTex: texture_2d<f32>;
@group(0) @binding(13) var hdriSampler: sampler;
${TERRAIN_SAMPLE_WGSL}

struct TerrainVsOut {
  @builtin(position) clip: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNorm: vec3f,
  @location(2) uv: vec2f,
  @location(3) tMeta: vec4f, // (holeMask, morph, absHeight, lod)
};

@vertex fn vs_terrain(@location(0) gridPos: vec2f, @builtin(instance_index) ii: u32) -> TerrainVsOut {
  let tp = patches[ii];
  let ev = evalTerrainVertex(gridPos, tp);
  let wp = ev[0].xyz;
  let wn = ev[1].xyz;
  return TerrainVsOut(
    u_frame.viewProj * vec4f(wp, 1.0),
    wp,
    wn,
    ev[2].xy,
    vec4f(ev[1].w, ev[2].z, ev[0].w, ev[2].w),
  );
}

fn terrainPcfShadow(wp: vec3f, N: vec3f) -> f32 {
  let st = u_frame.shadowParams.w;
  if (!G4_SHADOW || st <= 0.001) { return 1.0; }
  let sd = u_frame.shadowCascade.x;
  let viewDist = dot(wp - u_frame.camPosTime.xyz, u_frame.camFwdFov.xyz);
  let useC1 = sd < 1e8 && viewDist > sd;
  var sv = u_frame.shadowViewProj0;
  if (useC1) { sv = u_frame.shadowViewProj1; }
  let ly = select(0, 1, useC1);
  let nb = select(u_frame.shadowParams.y, u_frame.shadowCascade.y, useC1);
  let db = select(u_frame.shadowParams.z, u_frame.shadowCascade.z, useC1);
  let nl = clamp(dot(N, u_frame.sunDirPower.xyz), 0.0, 1.0);
  let sc = sv * vec4f(wp + N * (nb * (1.0 + 1.5 * (1.0 - nl))), 1.0);
  let sp = sc.xyz / max(sc.w, 1e-6);
  let su = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);
  let mg = min(min(su.x, 1.0 - su.x), min(su.y, 1.0 - su.y));
  if (mg <= 0.004 || sp.z <= 0.0 || sp.z >= 1.0) { return 1.0; }
  let rd = clamp(sp.z - db * (1.0 + 1.2 * (1.0 - nl)), 0.0, 1.0);
  let o = 1.6 / max(u_frame.shadowParams.x, 256.0);
  var vs = 0.0;
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(-o, -o), vec2f(0.001), vec2f(0.999)), ly, rd);
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(o, -o), vec2f(0.001), vec2f(0.999)), ly, rd);
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(-o, o), vec2f(0.001), vec2f(0.999)), ly, rd);
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(o, o), vec2f(0.001), vec2f(0.999)), ly, rd);
  return mix(1.0, vs * 0.25, st * smoothstep(0.004, 0.08, mg));
}

fn evalTerrainColor(i: TerrainVsOut) -> vec4f {
  if (i.tMeta.x > 0.5) { discard; }
  let N = safeNormalize(i.worldNorm, vec3f(0.0, 1.0, 0.0));
  let wp = i.worldPos;
  let slope = clamp(1.0 - N.y, 0.0, 1.0);
  let rockW = smoothstep(u_terrain.biomeRock.w * 0.65, min(u_terrain.biomeRock.w * 1.35 + 0.05, 0.99), slope);
  let snowW = smoothstep(u_terrain.biomeSnow.w - 30.0, u_terrain.biomeSnow.w + 45.0, i.tMeta.z) * (1.0 - rockW * 0.75);
  let detailN = vn2(wp.xz * 0.12) * 0.14 + vn2(wp.xz * 0.65) * 0.06 - 0.10;
  var al = mix(u_terrain.biomeLow.rgb, u_terrain.biomeRock.rgb, rockW);
  al = mix(al, u_terrain.biomeSnow.rgb, clamp(snowW, 0.0, 1.0));
  al = clamp(al * (1.0 + detailN), vec3f(0.01), vec3f(0.98));
  let rg = clamp(mix(u_terrain.biomeLow.w, 0.92, rockW) - snowW * 0.18, 0.08, 0.98);
  let ao = clamp(0.75 + 0.25 * N.y, 0.25, 1.0);

  if (G4_VIEWS && u_frame.modeParams.y != 0u) {
    return evalAov(u_frame.modeParams.y, al, N, rg, 0.0, ao, i.clip.z, 0u, u_frame);
  }

  let V = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 1.0, 0.0));
  let sd = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7));
  let nl = max(dot(N, sd), 0.0);
  let nv = max(dot(N, V), 1e-4);
  let H = safeNormalize(V + sd, N);
  let nh = max(dot(N, H), 0.0);
  let vh = max(dot(V, H), 0.0);
  let sh = select(1.0, terrainPcfShadow(wp, N), nl > 0.0);
  let F0 = vec3f(0.04);
  let F = fSch(vh, F0);
  let a = max(rg * rg, 0.0025);
  let dirRd = ((vec3f(1.0) - F) * al * INV_PI + F * (dGgx(nh, a) * vGgx(nv, max(nl, 1e-4), a))) * (nl * u_frame.sunDirPower.w * sh) * u_frame.sunColorAmb.rgb;

  let hA = u_frame.hdriParams.w > 0.75;
  var di = vec3f(0.0);
  if (hA) {
    di = textureSampleLevel(hdriIrrTex, hdriSampler, hdriUv(N, u_frame.hdriParams.y), 0.0).rgb * u_frame.hdriParams.x;
  } else {
    let su = evalAtmosphereBase(vec3f(N.x * 0.5, max(N.y * 0.7 + 0.3, 0.08), N.z * 0.5), u_frame);
    di = mix(u_frame.groundFog.rgb * (0.28 + 0.35 * max(sd.y, 0.05)), mix(u_frame.skyHorizon.rgb * 0.72, su, 0.55), smoothstep(-0.35, 0.85, N.y));
  }
  let ap = select(max(u_frame.sunColorAmb.w, 0.05), 1.0, hA);
  let indRd = al * di * (ap * ao);
  let rd = applyAerialFog(max(dirRd + indRd, vec3f(0.0)), wp, u_frame);
  return vec4f(max(rd, vec3f(0.0)), 1.0);
}

@fragment fn fs_terrain(i: TerrainVsOut) -> @location(0) vec4f {
  return evalTerrainColor(i);
}

@fragment fn fs_terrain_direct(i: TerrainVsOut) -> @location(0) vec4f {
  let c = evalTerrainColor(i);
  return vec4f(directTm(c.rgb, i.clip.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
}
`;

export const CDLOD_TERRAIN_SHADOW_WGSL = `${SHD_OPAQUE_COMMON_WGSL}
${G0_F}
@group(0) @binding(4) var<uniform> u_cascade: vec4u;
@group(0) @binding(5) var<uniform> localShadowMats: array<mat4x4f, 12>;
${TERRAIN_SAMPLE_WGSL}

@vertex fn vs_terrain_shadow(@location(0) gridPos: vec2f, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let tp = patches[ii];
  let ev = evalTerrainVertex(gridPos, tp);
  if (ev[1].w > 0.5) { return vec4f(2.0, 2.0, 2.0, 1.0); }
  let wp = vec4f(ev[0].xyz, 1.0);
  if (u_cascade.x == 0u) { return u_frame.shadowViewProj0 * wp; }
  if (u_cascade.x == 1u) { return u_frame.shadowViewProj1 * wp; }
  return localShadowMats[min(u_cascade.x - 2u, 11u)] * wp;
}
`;

/**
 * Build the shared unit CDLOD grid vertex (`vec2f(ix, iz)`) & uniform-diagonal index buffer.
 * Uniform diagonal `(v00, v01, v11) + (v00, v11, v10)` guarantees exact crack-free collapse
 * onto parent `lod + 1` edges under `floor(gridPos * 0.5) * 2.0` vertex morphing (zero flips!).
 */
export function buildCdlodGridBuffers(tileResolution = 65) {
  const n = Math.max(5, tileResolution | 0);
  const quads = n - 1;
  const vertices = new Float32Array(n * n * 2);
  let vp = 0;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      vertices[vp++] = ix;
      vertices[vp++] = iz;
    }
  }
  const indexCount = quads * quads * 6;
  const useU16 = n * n <= 65535;
  const indices = useU16 ? new Uint16Array(indexCount) : new Uint32Array(indexCount);
  let ip = 0;
  for (let iz = 0; iz < quads; iz++) {
    for (let ix = 0; ix < quads; ix++) {
      const v00 = iz * n + ix;
      const v10 = v00 + 1;
      const v01 = v00 + n;
      const v11 = v01 + 1;
      indices[ip++] = v00; indices[ip++] = v01; indices[ip++] = v11;
      indices[ip++] = v00; indices[ip++] = v11; indices[ip++] = v10;
    }
  }
  return {
    tileResolution: n,
    quads,
    vertexCount: n * n,
    indexCount,
    indexFormat: useU16 ? 'uint16' : 'uint32',
    vertices,
    indices,
  };
}

/**
 * Lazy WebGPU 1.0 CDLOD terrain pass manager: owns shared `65x65` grid buffers,
 * `r32float` `texture_2d_array` height tile atlas, patch storage buffer, and
 * registers render + shadow passes on `WebGpuCinemaRenderer`.
 */
export class CdlodTerrainGpuPass {
  constructor(renderer, opts = {}) {
    this.renderer = renderer;
    this.device = renderer?.device ?? null;
    this.id = String(opts.id ?? 'cdlod-terrain');
    this.tileResolution = Math.max(5, opts.tileResolution ?? 65);
    this.atlasCapacity = Math.max(1, Math.min(256, opts.atlasCapacity ?? 128));
    this.maxPatches = Math.max(64, opts.maxPatches ?? 512);
    this.castShadow = opts.castShadow !== false;
    this._onBeforeRender = typeof opts.onBeforeRender === 'function' ? opts.onBeforeRender : null;
    this.patchCount = 0;
    this._disposed = false;

    const mat = opts.material ?? {};
    const low = mat.lowColor ?? [0.22, 0.30, 0.16];
    const rock = mat.rockColor ?? [0.36, 0.34, 0.31];
    const snow = mat.snowColor ?? [0.88, 0.90, 0.94];
    this._uniF32 = new Float32Array(16);
    this._uniF32[0] = this.tileResolution - 1;
    this._uniF32[1] = 1 / (this.tileResolution - 1);
    this._uniF32[2] = this.tileResolution;
    this._uniF32[3] = Number(opts.heightScale ?? 1.0);
    this._uniF32[4] = low[0] ?? 0.22; this._uniF32[5] = low[1] ?? 0.30; this._uniF32[6] = low[2] ?? 0.16; this._uniF32[7] = Number(mat.roughness ?? 0.84);
    this._uniF32[8] = rock[0] ?? 0.36; this._uniF32[9] = rock[1] ?? 0.34; this._uniF32[10] = rock[2] ?? 0.31; this._uniF32[11] = Number(mat.slopeThreshold ?? 0.35);
    this._uniF32[12] = snow[0] ?? 0.88; this._uniF32[13] = snow[1] ?? 0.90; this._uniF32[14] = snow[2] ?? 0.94; this._uniF32[15] = Number(mat.snowAltitude ?? 180.0);

    this._grid = buildCdlodGridBuffers(this.tileResolution);
    this._vb = null;
    this._ib = null;
    this._uniBuf = null;
    this._patchBuf = null;
    this._heightAtlas = null;
    this._heightAtlasView = null;
    this._bg = null;
    this._shadowBg = null;
    this._renderPassId = `__g4_${this.id}_render__`;
    this._shadowPassId = `__g4_${this.id}_shadow__`;
    this.uploadCount = 0;

    if (this.device) this._initGpu();
  }

  /** Read the renderer's active RTE origin (`[0, 0, 0]` when RTE is inactive). */
  getActiveOrigin64() {
    const r = this.renderer;
    if (!r) return ZERO_ORIGIN64;
    if ('_rteActive' in r) return r._rteActive ? (r._rteOrigin ?? ZERO_ORIGIN64) : ZERO_ORIGIN64;
    return r.getFloatingOrigin?.()?.rteOrigin64 ?? ZERO_ORIGIN64;
  }

  _initGpu() {
    const d = this.device;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const V = GPUShaderStage.VERTEX;

    this._vb = d.createBuffer({ label: `${this.id}-grid-vb`, size: this._grid.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this._vb, 0, this._grid.vertices);

    const ibSize = Math.ceil(this._grid.indices.byteLength / 4) * 4;
    this._ib = d.createBuffer({ label: `${this.id}-grid-ib`, size: ibSize, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    if (this._grid.indices.byteLength === ibSize) {
      d.queue.writeBuffer(this._ib, 0, this._grid.indices);
    } else {
      const padded = new Uint8Array(ibSize);
      padded.set(new Uint8Array(this._grid.indices.buffer, this._grid.indices.byteOffset, this._grid.indices.byteLength));
      d.queue.writeBuffer(this._ib, 0, padded);
    }

    this._uniBuf = d.createBuffer({ label: `${this.id}-uni`, size: CDLOD_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this._uniBuf, 0, this._uniF32);

    this._patchBuf = d.createBuffer({ label: `${this.id}-patches`, size: this.maxPatches * CDLOD_PATCH_STRIDE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this._heightAtlas = d.createTexture({
      label: `${this.id}-height-atlas`,
      size: [this.tileResolution, this.tileResolution, this.atlasCapacity],
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._heightAtlasView = this._heightAtlas.createView({ dimension: '2d-array' });

    const bglEntries = [
      { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: VF, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
    ];
    const vbLayout = [{
      arrayStride: 8,
      stepMode: 'vertex',
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
    }];

    if (typeof this.renderer?.addRenderPass === 'function') {
      this.renderer.addRenderPass({
        id: this._renderPassId,
        stage: 'postOpaque',
        wgsl: CDLOD_TERRAIN_WGSL,
        vertexEntry: 'vs_terrain',
        fragmentEntry: 'fs_terrain',
        directFragmentEntry: 'fs_terrain_direct',
        includeMainSceneBindGroup: true,
        bindGroupLayoutEntries: bglEntries,
        vertexBuffers: vbLayout,
        cullMode: 'back',
        frontFace: 'ccw',
        depthWrite: true,
        depthCompare: 'greater-equal',
        createResources: ({ device, bindGroupLayout }) => {
          this._bg = device.createBindGroup({
            layout: bindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: this._uniBuf } },
              { binding: 1, resource: { buffer: this._patchBuf } },
              { binding: 2, resource: this._heightAtlasView },
            ],
          });
          return { bindGroup: this._bg };
        },
        updateUniforms: () => {
          this._onBeforeRender?.(this.getActiveOrigin64());
        },
        draw: (pass) => {
          if (this._disposed || this.patchCount <= 0 || !this._bg) return;
          pass.setBindGroup(1, this._bg);
          pass.setVertexBuffer(0, this._vb);
          pass.setIndexBuffer(this._ib, this._grid.indexFormat);
          pass.drawIndexed(this._grid.indexCount, this.patchCount, 0, 0, 0);
        },
      });
    }

    if (this.castShadow && typeof this.renderer?.addShadowPass === 'function') {
      const shBglEntries = [
        { binding: 0, visibility: V, buffer: { type: 'uniform' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      ];
      this.renderer.addShadowPass({
        id: this._shadowPassId,
        wgsl: CDLOD_TERRAIN_SHADOW_WGSL,
        vertexEntry: 'vs_terrain_shadow',
        bindGroupLayoutEntries: shBglEntries,
        vertexBuffers: vbLayout,
        cullMode: 'back',
        frontFace: 'ccw',
        createResources: ({ device, bindGroupLayout }) => {
          this._shadowBg = device.createBindGroup({
            layout: bindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: this._uniBuf } },
              { binding: 1, resource: { buffer: this._patchBuf } },
              { binding: 2, resource: this._heightAtlasView },
            ],
          });
          return { bindGroup: this._shadowBg };
        },
        draw: (pass) => {
          if (this._disposed || this.patchCount <= 0 || !this._shadowBg) return;
          pass.setBindGroup(1, this._shadowBg);
          pass.setVertexBuffer(0, this._vb);
          pass.setIndexBuffer(this._ib, this._grid.indexFormat);
          pass.drawIndexed(this._grid.indexCount, this.patchCount, 0, 0, 0);
        },
      });
    }
  }

  /** Upload a full height tile (`Float32Array(tileRes * tileRes)`) or dirty sub-rect into atlas `layer`. */
  uploadHeightTile(layer, dataF32, rect = null) {
    if (this._disposed || !this.device || !this._heightAtlas) return false;
    if (layer < 0 || layer >= this.atlasCapacity) return false;
    const n = this.tileResolution;
    const x0 = rect ? Math.max(0, Math.min(n - 1, rect.x | 0)) : 0;
    const y0 = rect ? Math.max(0, Math.min(n - 1, rect.y | 0)) : 0;
    const w = rect ? Math.max(1, Math.min(n - x0, rect.width | 0)) : n;
    const h = rect ? Math.max(1, Math.min(n - y0, rect.height | 0)) : n;
    const bytesPerRow = w * 4;
    if (!rect || (x0 === 0 && y0 === 0 && w === n && h === n)) {
      this.device.queue.writeTexture(
        { texture: this._heightAtlas, origin: [0, 0, layer] },
        dataF32,
        { bytesPerRow: n * 4, rowsPerImage: n },
        [n, n, 1],
      );
    } else {
      const sub = new Float32Array(w * h);
      for (let row = 0; row < h; row++) {
        const srcOff = (y0 + row) * n + x0;
        sub.set(dataF32.subarray(srcOff, srcOff + w), row * w);
      }
      this.device.queue.writeTexture(
        { texture: this._heightAtlas, origin: [x0, y0, layer] },
        sub,
        { bytesPerRow, rowsPerImage: h },
        [w, h, 1],
      );
    }
    this.uploadCount++;
    return true;
  }

  /** Upload packed `TerrainPatchGpu` instance records (`patchCount * 12` floats). */
  uploadPatches(patchDataF32, count) {
    if (this._disposed) return 0;
    const n = Math.min(Math.max(0, count | 0), this.maxPatches);
    this.patchCount = n;
    if (this.device && this._patchBuf && n > 0) {
      this.device.queue.writeBuffer(this._patchBuf, 0, patchDataF32.subarray(0, n * CDLOD_PATCH_STRIDE_FLOATS));
    }
    return n;
  }

  /** Update biome shading parameters live. */
  setMaterialParams(patch = {}) {
    if (patch.lowColor) { this._uniF32[4] = patch.lowColor[0]; this._uniF32[5] = patch.lowColor[1]; this._uniF32[6] = patch.lowColor[2]; }
    if (patch.roughness != null) this._uniF32[7] = Number(patch.roughness);
    if (patch.rockColor) { this._uniF32[8] = patch.rockColor[0]; this._uniF32[9] = patch.rockColor[1]; this._uniF32[10] = patch.rockColor[2]; }
    if (patch.slopeThreshold != null) this._uniF32[11] = Number(patch.slopeThreshold);
    if (patch.snowColor) { this._uniF32[12] = patch.snowColor[0]; this._uniF32[13] = patch.snowColor[1]; this._uniF32[14] = patch.snowColor[2]; }
    if (patch.snowAltitude != null) this._uniF32[15] = Number(patch.snowAltitude);
    if (patch.heightScale != null) this._uniF32[3] = Number(patch.heightScale);
    if (this.device && this._uniBuf && !this._disposed) {
      this.device.queue.writeBuffer(this._uniBuf, 0, this._uniF32);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._onBeforeRender = null;
    this.patchCount = 0;
    this.renderer?.removeCustomPass?.(this._renderPassId);
    this.renderer?.removeCustomPass?.(this._shadowPassId);
    for (const r of [this._vb, this._ib, this._uniBuf, this._patchBuf, this._heightAtlas]) {
      try { r?.destroy?.(); } catch { /* GPU resource already destroyed */ }
    }
    this._vb = this._ib = this._uniBuf = this._patchBuf = this._heightAtlas = this._heightAtlasView = this._bg = this._shadowBg = null;
  }
}
