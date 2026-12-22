// @gelatin/engine/gpu/terrain-cdlod — Lazy WebGPU 1.0 CDLOD Continuous-Morphing Terrain Pass
// Strict WebGPU 1.0 baseline (`r32float` 1-texel-bordered height atlas with manual bilinear + seamless gradients,
// Strugar continuous vertex morphing with patch edge skirts, CSM shadow reception, RVT/VSM depth write,
// and direct-to-swapchain fast path). `0 B` in eager `/gpu` and `/world` bundles.
import { warnOnce } from '../core/index.mjs';
import { COMMON_WGSL, G0_F, SHD_OPAQUE_COMMON_WGSL, PBR_GROUP0_BINDINGS_WGSL, traitBits } from './pbr-include.mjs';
import { PBR_FS_CORE } from './shaders-core.mjs';
import { bindPipelineGroups23 } from './pipelines.mjs';
import {
  buildCustomFieldPbrWgsl,
  extractFieldUniforms,
  getFieldGroup2Layout,
  resolveExtTexSpecs,
  withLiveUniforms,
} from './extra-shaders.mjs';

export const CDLOD_HOLE_SENTINEL = -1e30;
export const CDLOD_TILE_BORDER = 1; // 1-texel gutter around each height tile for seamless cross-tile gradients
export const CDLOD_PATCH_STRIDE_FLOATS = 12; // 48 bytes (3 x vec4f, 16-byte aligned)
export const CDLOD_PATCH_STRIDE_BYTES = CDLOD_PATCH_STRIDE_FLOATS * 4;
export const CDLOD_UNIFORM_BYTES = 80; // 5 x vec4f
const ZERO_ORIGIN64 = new Float64Array(3);
const LIGHT_EXT_BIT = /* @__PURE__ */ traitBits({ LIGHT_EXT: true });
const LIGHTMAP_BIT = /* @__PURE__ */ traitBits({ LIGHTMAP: true });
const PICTURES_BIT = /* @__PURE__ */ traitBits({ PICTURES: true });
const BIOME_ONLY_KEYS = /* @__PURE__ */ new Set(['lowColor', 'rockColor', 'snowColor', 'roughness', 'slopeThreshold', 'snowAltitude']);

/** Classify a terrain `material` input as legacy 3-colour `'biome'`, ordinary `'pbr'`, or `defineMaterial()` `'field'`. */
export function classifyTerrainMaterial(mat) {
  if (mat == null) return 'biome';
  if (typeof mat === 'string' || typeof mat === 'number') return 'pbr';
  if (typeof mat !== 'object') return 'biome';
  if (mat.fieldGraph?.wgsl || mat.kind === 'MaterialDesc') return 'field';
  const keys = Object.keys(mat);
  if (keys.length === 0) return 'biome';
  for (let i = 0; i < keys.length; i++) {
    if (!BIOME_ONLY_KEYS.has(keys[i])) return 'pbr';
  }
  return 'biome';
}

const TERRAIN_SAMPLE_WGSL = /* wgsl */ `
const CDLOD_HOLE_THRESHOLD: f32 = -1e19;

struct TerrainUniforms {
  gridParams: vec4f,  // (quadsPerSide, invQuads, tileResolution, heightScale)
  biomeLow: vec4f,    // (r, g, b, roughness)
  biomeRock: vec4f,   // (r, g, b, slopeThreshold)
  biomeSnow: vec4f,   // (r, g, b, snowAltitudeRte)
  worldMat: vec4f,    // (rteOriginX - worldOriginX, rteOriginZ - worldOriginZ, invWorldSize, materialSlotF32)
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

fn loadHeightTexel(tc: vec2i, atlasMax: i32, layer: i32) -> f32 {
  let c = clamp(tc, vec2i(0), vec2i(atlasMax));
  return textureLoad(heightAtlas, c, layer, 0).r;
}

fn sampleHeightTile(uv01: vec2f, tileRes: i32, layer: i32, tileWorldSpan: f32) -> HeightSample {
  let maxIdx = max(tileRes - 1, 1);
  let atlasMax = tileRes + 1;
  let b = vec2i(1);
  let fc = clamp(uv01, vec2f(0.0), vec2f(1.0)) * f32(maxIdx);
  let i0 = clamp(vec2i(floor(fc)), vec2i(0), vec2i(maxIdx));
  let i1 = min(i0 + vec2i(1), vec2i(maxIdx));
  let f = clamp(fc - vec2f(i0), vec2f(0.0), vec2f(1.0));

  // Offset by +1 texel to skip the 1-texel border gutter around each tile.
  let h00 = loadHeightTexel(vec2i(i0.x, i0.y) + b, atlasMax, layer);
  let h10 = loadHeightTexel(vec2i(i1.x, i0.y) + b, atlasMax, layer);
  let h01 = loadHeightTexel(vec2i(i0.x, i1.y) + b, atlasMax, layer);
  let h11 = loadHeightTexel(vec2i(i1.x, i1.y) + b, atlasMax, layer);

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

  // Central difference using the 1-texel border gutter: ac is always in [1..tileRes],
  // so ac +/- 1 stays strictly inside [0..tileRes+1] with identical gradients across tile seams.
  let ac = clamp(vec2i(round(fc)), vec2i(0), vec2i(maxIdx)) + b;
  let hL0 = loadHeightTexel(vec2i(ac.x - 1, ac.y), atlasMax, layer);
  let hR0 = loadHeightTexel(vec2i(ac.x + 1, ac.y), atlasMax, layer);
  let hD0 = loadHeightTexel(vec2i(ac.x, ac.y - 1), atlasMax, layer);
  let hU0 = loadHeightTexel(vec2i(ac.x, ac.y + 1), atlasMax, layer);
  let holeL = hL0 < CDLOD_HOLE_THRESHOLD;
  let holeR = hR0 < CDLOD_HOLE_THRESHOLD;
  let holeD = hD0 < CDLOD_HOLE_THRESHOLD;
  let holeU = hU0 < CDLOD_HOLE_THRESHOLD;
  let hL = select(hL0, h, holeL);
  let hR = select(hR0, h, holeR);
  let hD = select(hD0, h, holeD);
  let hU = select(hU0, h, holeU);
  let texStep = max(tileWorldSpan / f32(maxIdx), 1e-4);
  let spanX = select(2.0, 1.0, holeL != holeR) * texStep;
  let spanZ = select(2.0, 1.0, holeD != holeU) * texStep;
  return HeightSample(h * u_terrain.gridParams.w, (hR - hL) * u_terrain.gridParams.w / spanX, (hU - hD) * u_terrain.gridParams.w / spanZ, select(0.0, 1.0, anyHole));
}

fn evalTerrainVertex(rawGridPos: vec2f, tp: TerrainPatchGpu) -> array<vec4f, 3> {
  let q = u_terrain.gridParams.x;
  let invQ = u_terrain.gridParams.y;
  let tileRes = i32(u_terrain.gridParams.z);
  let layer = max(i32(round(tp.morphMeta.z)), 0);
  // Skirt vertices sit at -1 or q + 1 outside [0..q] and share their border vertex's morph & surface normal.
  let isSkirt = rawGridPos.x < -0.5 || rawGridPos.x > q + 0.5 || rawGridPos.y < -0.5 || rawGridPos.y > q + 0.5;
  let gridPos = clamp(rawGridPos, vec2f(0.0), vec2f(q));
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

  let cellSize = tp.originScale.z * invQ;
  let edgeSlope = min(max(abs(hs.dhdx), abs(hs.dhdz)), 32.0);
  let skirtDrop = select(0.0, max(max(cellSize * 3.0, 0.5), edgeSlope * cellSize * 4.0), isSkirt);
  let wp = vec3f(
    tp.originScale.x + uvMorphed.x * tp.originScale.z,
    hs.h - skirtDrop - tp.originScale.w,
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

fn terrainPcfOne(wp: vec3f, N: vec3f, sv: mat4x4f, ly: i32, nb: f32, db: f32) -> vec2f {
  let nl = clamp(dot(N, u_frame.sunDirPower.xyz), 0.0, 1.0);
  let sc = sv * vec4f(wp + N * (nb * (1.0 + 1.5 * (1.0 - nl))), 1.0);
  let sp = sc.xyz / max(sc.w, 1e-6);
  let su = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);
  let mg = min(min(su.x, 1.0 - su.x), min(su.y, 1.0 - su.y));
  if (mg <= 0.004 || sp.z <= 0.0 || sp.z >= 1.0) { return vec2f(1.0, 0.0); }
  let rd = clamp(sp.z - db * (1.0 + 1.2 * (1.0 - nl)), 0.0, 1.0);
  let o = 1.6 / max(u_frame.shadowParams.x, 256.0);
  var vs = 0.0;
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(-o, -o), vec2f(0.001), vec2f(0.999)), ly, rd);
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(o, -o), vec2f(0.001), vec2f(0.999)), ly, rd);
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(-o, o), vec2f(0.001), vec2f(0.999)), ly, rd);
  vs += textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su + vec2f(o, o), vec2f(0.001), vec2f(0.999)), ly, rd);
  return vec2f(vs * 0.25, smoothstep(0.004, 0.08, mg));
}

fn terrainPcfShadow(wp: vec3f, N: vec3f) -> f32 {
  let st = u_frame.shadowParams.w;
  if (!G4_SHADOW || st <= 0.001) { return 1.0; }
  let sd0 = u_frame.shadowCascade.x;
  let vd = dot(wp - u_frame.camPosTime.xyz, u_frame.camFwdFov.xyz);
  let cw0 = select(1.0 - smoothstep(sd0 - max(u_frame.shadowCascade.w, 0.01), sd0, vd), 1.0, sd0 >= 1e8 || sd0 < 0.0);
  var c0 = vec2f(1.0, 0.0);
  if (cw0 > 0.001) { c0 = terrainPcfOne(wp, N, u_frame.shadowViewProj0, 0, u_frame.shadowParams.y, u_frame.shadowParams.z); }
  if (sd0 >= 1e8 || sd0 < 0.0) { return mix(1.0, mix(1.0, c0.x, c0.y), st); }
  let w0 = c0.y * cw0;
  if (w0 >= 0.999) { return mix(1.0, c0.x, st); }
  let sd1 = u_frame.shadowExtra.x;
  if (sd1 <= 0.0 || sd1 >= 1e8) {
    let c1 = terrainPcfOne(wp, N, u_frame.shadowViewProj1, 1, u_frame.shadowCascade.y, u_frame.shadowCascade.z);
    return mix(1.0, mix(mix(1.0, c1.x, c1.y), c0.x, w0), st);
  }
  let cw1 = 1.0 - smoothstep(sd1 - max(u_frame.shadowExtra.y, 0.01), sd1, vd);
  var c1 = vec2f(1.0, 0.0);
  if (cw1 > 0.001) { c1 = terrainPcfOne(wp, N, u_frame.shadowViewProj1, 1, u_frame.shadowCascade.y, u_frame.shadowCascade.z); }
  let w1 = c1.y * cw1;
  if (w1 >= 0.999) { return mix(1.0, mix(c1.x, c0.x, w0), st); }
  let sd2 = u_frame.shadowExtra.z;
  var farV = 1.0;
  if (sd2 <= 0.0 || sd2 >= 1e8) {
    let c2 = terrainPcfOne(wp, N, u_frame.shadowViewProj2, 2, u_frame.shadowBiasExtra.x, u_frame.shadowBiasExtra.y);
    farV = mix(1.0, c2.x, c2.y);
  } else {
    let cw2 = 1.0 - smoothstep(sd2 - max(u_frame.shadowExtra.w, 0.01), sd2, vd);
    var c2 = vec2f(1.0, 0.0);
    if (cw2 > 0.001) { c2 = terrainPcfOne(wp, N, u_frame.shadowViewProj2, 2, u_frame.shadowBiasExtra.x, u_frame.shadowBiasExtra.y); }
    let w2 = c2.y * cw2;
    farV = c2.x;
    if (w2 < 0.999) {
      let c3 = terrainPcfOne(wp, N, u_frame.shadowViewProj3, 3, u_frame.shadowBiasExtra.z, u_frame.shadowBiasExtra.w);
      farV = mix(mix(1.0, c3.x, c3.y), c2.x, w2);
    }
  }
  return mix(1.0, mix(mix(farV, c1.x, w1), c0.x, w0), st);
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
  return vec4f(max(rd, vec3f(0.0)), select(1.0, 30.0, u_frame.postParams.x > 0.001));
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
  if (u_cascade.x == 2u) { return u_frame.shadowViewProj2 * wp; }
  if (u_cascade.x == 3u) { return u_frame.shadowViewProj3 * wp; }
  return localShadowMats[min(u_cascade.x - 4u, 11u)] * wp;
}
`;

const TERRAIN_PBR_VS_WGSL = /* wgsl */ `
@vertex fn vs_terrain(@location(0) gridPos: vec2f, @builtin(instance_index) ii: u32) -> MeshVsOut {
  let tp = patches[ii];
  let ev = evalTerrainVertex(gridPos, tp);
  let wp = ev[0].xyz;
  let wn = ev[1].xyz;
  let wAbs = wp + u_frame.rteOrigin.xyz;
  let uv1 = (wp.xz + u_terrain.worldMat.xy) * u_terrain.worldMat.z;
  let mid = u32(round(max(u_terrain.worldMat.w, 0.0)));
  let wt = vec4f(safeNormalize(vec3f(wn.y, -wn.x, 0.0), vec3f(1.0, 0.0, 0.0)), -1.0);
  return MeshVsOut(
    u_frame.viewProj * vec4f(wp, 1.0),
    wp,
    wn,
    wAbs.xz,
    vec4f(0.0, 1.0, 0.0, 1.0),
    vec3f(0.0),
    mid,
    0u,
    0.0,
    vec4f(1.0, 1.0, 1.0, 1.0 - ev[1].w),
    uv1,
    wt
  );
}
`;

export const CDLOD_TERRAIN_PBR_WGSL = `${COMMON_WGSL}
${PBR_GROUP0_BINDINGS_WGSL}
${TERRAIN_SAMPLE_WGSL}
${PBR_FS_CORE}
${TERRAIN_PBR_VS_WGSL}
@fragment fn fs_pbr(i: MeshVsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  var j = i;
  j.vCol = vec4f(1.0);
  let r = evalPbrCore(j, ff, false, false);
  if (i.vCol.a < 0.5) { discard; }
  return r;
}
@fragment fn fs_pbr_direct(i: MeshVsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  var j = i;
  j.vCol = vec4f(1.0);
  let r = evalPbrCore(j, ff, false, false);
  if (i.vCol.a < 0.5) { discard; }
  let ul = r.a < -0.5 && r.a > -1.5;
  return vec4f(directTm(r.rgb, i.clip.xy, u_frame.viewport.zw, select(u_frame.renderParams.x, 1.0, ul), select(u_frame.renderParams.w, 0.0, ul), (u_frame.modeParams.w >> 24u) & 3u), 1.0);
}
`;

/** Build a full-lighting WebGPU 1.0 WGSL module for a `defineMaterial()` field shader on CDLOD streaming terrain. */
export function buildCdlodTerrainFieldWgsl(fieldGraphOrMat, opts = {}) {
  const graph = fieldGraphOrMat?.fieldGraph ?? fieldGraphOrMat;
  if (!graph?.wgsl) throw new TypeError('[Gelatin] buildCdlodTerrainFieldWgsl requires a defineMaterial() material or fieldGraph with WGSL.');
  const fields = extractFieldUniforms(graph);
  const liveWgsl = withLiveUniforms(graph.wgsl, fields);
  return buildCustomFieldPbrWgsl(liveWgsl, 'terrain', {
    ast: graph.ast,
    uniforms: graph.uniforms,
    hasAnalyticalHeightGrad: graph.hasAnalyticalHeightGrad,
    heightGradFn: graph.heightGradFn,
    displacementSpace: graph.vertexCompiled?.displacementSpace,
    hasThickness: graph.hasThickness,
    hasClearcoatIor: graph.hasClearcoatIor,
    hasClearcoatNormal: graph.hasClearcoatNormal,
    normalSpace: graph.normalSpace,
    heightUnits: fieldGraphOrMat?.heightUnits ?? graph.heightUnits,
    textures: graph.textures,
    texturesUsed: graph.texturesUsed,
    ...(opts ?? null),
    terrainG1: TERRAIN_SAMPLE_WGSL,
  });
}

/**
 * Build the shared unit CDLOD grid vertex (`vec2f(ix, iz)`) & uniform-diagonal index buffer.
 * Uniform diagonal `(v00, v01, v11) + (v00, v11, v10)` collapses cleanly onto parent `lod + 1`
 * edges under `floor(gridPos * 0.5) * 2.0` vertex morphing (zero flips), and optional outward-facing
 * CCW skirts on all 4 patch borders hide any vertical gaps between adjacent LOD levels.
 */
export function buildCdlodGridBuffers(tileResolution = 65, opts = null) {
  const n = Math.max(5, tileResolution | 0);
  const quads = n - 1;
  const hasSkirts = opts?.skirts !== false;
  const surfaceVertexCount = n * n;
  const skirtVertexCount = hasSkirts ? 4 * n : 0;
  const vertexCount = surfaceVertexCount + skirtVertexCount;
  const vertices = new Float32Array(vertexCount * 2);
  let vp = 0;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      vertices[vp++] = ix;
      vertices[vp++] = iz;
    }
  }
  const baseN = surfaceVertexCount;
  const baseS = baseN + n;
  const baseW = baseS + n;
  const baseE = baseW + n;
  if (hasSkirts) {
    // North (iz = 0 -> -1), South (iz = quads -> quads + 1), West (ix = 0 -> -1), East (ix = quads -> quads + 1)
    for (let ix = 0; ix < n; ix++) { vertices[vp++] = ix; vertices[vp++] = -1; }
    for (let ix = 0; ix < n; ix++) { vertices[vp++] = ix; vertices[vp++] = quads + 1; }
    for (let iz = 0; iz < n; iz++) { vertices[vp++] = -1; vertices[vp++] = iz; }
    for (let iz = 0; iz < n; iz++) { vertices[vp++] = quads + 1; vertices[vp++] = iz; }
  }
  const surfaceIndexCount = quads * quads * 6;
  const skirtIndexCount = hasSkirts ? 4 * quads * 6 : 0;
  const indexCount = surfaceIndexCount + skirtIndexCount;
  const useU16 = vertexCount <= 65535;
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
  if (hasSkirts) {
    // North (-Z outward CCW): (T0, T1, B1), (T0, B1, B0)
    for (let ix = 0; ix < quads; ix++) {
      const t0 = ix, t1 = ix + 1, b0 = baseN + ix, b1 = b0 + 1;
      indices[ip++] = t0; indices[ip++] = t1; indices[ip++] = b1;
      indices[ip++] = t0; indices[ip++] = b1; indices[ip++] = b0;
    }
    // South (+Z outward CCW): (T0, B0, B1), (T0, B1, T1)
    for (let ix = 0; ix < quads; ix++) {
      const t0 = quads * n + ix, t1 = t0 + 1, b0 = baseS + ix, b1 = b0 + 1;
      indices[ip++] = t0; indices[ip++] = b0; indices[ip++] = b1;
      indices[ip++] = t0; indices[ip++] = b1; indices[ip++] = t1;
    }
    // West (-X outward CCW): (T0, B0, B1), (T0, B1, T1)
    for (let iz = 0; iz < quads; iz++) {
      const t0 = iz * n, t1 = t0 + n, b0 = baseW + iz, b1 = b0 + 1;
      indices[ip++] = t0; indices[ip++] = b0; indices[ip++] = b1;
      indices[ip++] = t0; indices[ip++] = b1; indices[ip++] = t1;
    }
    // East (+X outward CCW): (T0, T1, B1), (T0, B1, B0)
    for (let iz = 0; iz < quads; iz++) {
      const t0 = iz * n + quads, t1 = t0 + n, b0 = baseE + iz, b1 = b0 + 1;
      indices[ip++] = t0; indices[ip++] = t1; indices[ip++] = b1;
      indices[ip++] = t0; indices[ip++] = b1; indices[ip++] = b0;
    }
  }
  return {
    tileResolution: n,
    quads,
    hasSkirts,
    surfaceVertexCount,
    skirtVertexCount,
    vertexCount,
    surfaceIndexCount,
    skirtIndexCount,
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
    this.tileBorder = CDLOD_TILE_BORDER;
    this.atlasResolution = this.tileResolution + 2 * this.tileBorder;
    this.atlasCapacity = Math.max(1, Math.min(256, opts.atlasCapacity ?? 128));
    this.maxPatches = Math.max(64, opts.maxPatches ?? 512);
    this.castShadow = opts.castShadow !== false;
    this._onBeforeRender = typeof opts.onBeforeRender === 'function' ? opts.onBeforeRender : null;
    this._worldOriginX = Number(opts.worldOriginX ?? 0);
    this._worldOriginZ = Number(opts.worldOriginZ ?? 0);
    this._worldSize = Math.max(1e-4, Number(opts.worldSize ?? 4096));
    this.patchCount = 0;
    this._disposed = false;

    this._rawMaterial = opts.material ?? {};
    this._materialMode = classifyTerrainMaterial(this._rawMaterial);
    this._materialSource = null;
    this._materialId = null;
    this._boundWorld = null;
    this._worldMat = null;
    this._worldMatOwnedRef = false;
    this._needsGroup2 = false;
    this._registeredMode = null;
    this._registeredGroup2Layout = null;
    this._registeredFieldHash = null;
    this._registeredDoubleSided = false;
    this._syncWait = null;

    this._uniF32 = new Float32Array(20);
    this._uniF32[0] = this.tileResolution - 1;
    this._uniF32[1] = 1 / (this.tileResolution - 1);
    this._uniF32[2] = this.tileResolution;
    this._uniF32[3] = Number(opts.heightScale ?? 1.0);
    this._writeBiomeDefaults(this._materialMode === 'biome' ? this._rawMaterial : {});
    this._uniF32[16] = -this._worldOriginX;
    this._uniF32[17] = -this._worldOriginZ;
    this._uniF32[18] = 1 / this._worldSize;
    this._uniF32[19] = 0;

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

  _writeBiomeDefaults(mat = {}) {
    const low = mat?.lowColor ?? [0.22, 0.30, 0.16];
    const rock = mat?.rockColor ?? [0.36, 0.34, 0.31];
    const snow = mat?.snowColor ?? [0.88, 0.90, 0.94];
    this._uniF32[4] = low[0] ?? 0.22; this._uniF32[5] = low[1] ?? 0.30; this._uniF32[6] = low[2] ?? 0.16; this._uniF32[7] = Number(mat?.roughness ?? 0.84);
    this._uniF32[8] = rock[0] ?? 0.36; this._uniF32[9] = rock[1] ?? 0.34; this._uniF32[10] = rock[2] ?? 0.31; this._uniF32[11] = Number(mat?.slopeThreshold ?? 0.35);
    this._uniF32[12] = snow[0] ?? 0.88; this._uniF32[13] = snow[1] ?? 0.90; this._uniF32[14] = snow[2] ?? 0.94; this._uniF32[15] = Number(mat?.snowAltitude ?? 180.0);
  }

  /** Active terrain material mode (`'biome' | 'pbr' | 'field'`). */
  getMaterialMode() {
    return this._materialMode;
  }

  /** Resolves once initial material sync (e.g. `defineMaterial` uniforms/textures) and trimmed pipelines complete. */
  whenReady() {
    const sync = this._syncWait;
    const pipesIdle = this.renderer?._pipes?.idle?.();
    if (!sync && !pipesIdle) return Promise.resolve(this);
    return Promise.all([sync, pipesIdle]).then(() => this);
  }

  /** Read the renderer's active RTE origin (`[0, 0, 0]` when RTE is inactive). */
  getActiveOrigin64() {
    const r = this.renderer;
    if (!r) return ZERO_ORIGIN64;
    if ('_rteActive' in r) return r._rteActive ? (r._rteOrigin ?? ZERO_ORIGIN64) : ZERO_ORIGIN64;
    return r.getFloatingOrigin?.()?.rteOrigin64 ?? ZERO_ORIGIN64;
  }

  _syncWorldMatUniform(origin64) {
    const rx = (origin64?.[0] ?? 0) - this._worldOriginX;
    const rz = (origin64?.[2] ?? 0) - this._worldOriginZ;
    const invS = 1 / this._worldSize;
    const slot = this._worldMat ? this._worldMat.slot : 0;
    if (this._uniF32[16] !== rx || this._uniF32[17] !== rz || this._uniF32[18] !== invS || this._uniF32[19] !== slot) {
      this._uniF32[16] = rx;
      this._uniF32[17] = rz;
      this._uniF32[18] = invS;
      this._uniF32[19] = slot;
      if (this.device && this._uniBuf && !this._disposed) {
        this.device.queue.writeBuffer(this._uniBuf, 64, this._uniF32, 16, 4);
      }
    }
  }

  _releaseWorldMaterial() {
    const w = this._boundWorld, m = this._worldMat;
    if (w && m && this._worldMatOwnedRef && !w.disposed) {
      m.users = Math.max(0, (m.users | 0) - 1);
      w.freeMaterial?.(m);
    }
    this._boundWorld = null;
    this._worldMat = null;
    this._worldMatOwnedRef = false;
  }

  _getMaterialTraits() {
    const m = this._worldMat;
    if (!m) return 0;
    let bits = m.localTraits ?? 0;
    if (m.textures || m.look?.texture !== null) bits |= PICTURES_BIT;
    if (m.look?.lightmapTexture != null) bits |= LIGHTMAP_BIT;
    return bits;
  }

  _bindMaterialToWorld(explicitWorld = null, flushSync = true) {
    if (this._disposed) return;
    this._releaseWorldMaterial();
    const rawMode = classifyTerrainMaterial(this._rawMaterial);
    if (rawMode === 'biome') {
      this._materialMode = 'biome';
      this._needsGroup2 = false;
      this._materialId = null;
      this._writeBiomeDefaults(this._rawMaterial);
      this._uniF32[19] = 0;
      if (this.device && this._uniBuf) this.device.queue.writeBuffer(this._uniBuf, 0, this._uniF32);
      return;
    }

    const r = this.renderer;
    let w = explicitWorld ?? r?._world ?? null;
    if (!w && typeof r?._ensureWorld === 'function') {
      r._ensureWorld();
      w = r._world;
    }
    if (!w || typeof w.materialOf !== 'function') {
      warnOnce(`CDLOD terrain "${this.id}": full PBR/defineMaterial shading requires a full WebGpuCinemaRenderer scene; falling back to biome mode.`);
      this._materialMode = 'biome';
      this._needsGroup2 = false;
      return;
    }

    this._boundWorld = w;
    let m = null;
    if (typeof this._rawMaterial === 'string' || typeof this._rawMaterial === 'number') {
      this._materialId = this._rawMaterial;
      m = w.findMaterial?.(this._rawMaterial) ?? null;
      if (!m) {
        // Scene material not declared yet (e.g. createCdlodTerrain called before setScene); wait for onSceneChanged.
        this._materialMode = 'pbr';
        this._needsGroup2 = false;
        this._uniF32[19] = 0;
        if (this.device && this._uniBuf) this.device.queue.writeBuffer(this._uniBuf, 64, this._uniF32, 16, 4);
        return;
      }
      m.users++;
      this._worldMatOwnedRef = true;
    } else {
      if (!this._materialSource) {
        this._materialSource = this._rawMaterial.id != null
          ? this._rawMaterial
          : { ...this._rawMaterial, id: `__g4_terrain_mat_${this.id}__` };
      }
      m = w.materialOf(this._materialSource);
      m.users++;
      this._worldMatOwnedRef = true;
      this._materialId = m.id ?? m.label;
    }

    this._worldMat = m;
    const graph = m.look?.fieldGraph?.wgsl ? m.look.fieldGraph : null;
    this._materialMode = graph ? 'field' : 'pbr';
    if (graph) {
      const fields = extractFieldUniforms(graph);
      const extSpecs = resolveExtTexSpecs(w, graph, m.label);
      this._needsGroup2 = fields.length > 0 || extSpecs.length > 0;
    } else {
      this._needsGroup2 = false;
    }

    this._syncWorldMatUniform(this.getActiveOrigin64());
    if (flushSync && typeof r?._sync === 'function') {
      this._syncWait = r._sync();
    }
  }

  _onSceneChanged(world) {
    if (this._disposed || !world) return;
    if (classifyTerrainMaterial(this._rawMaterial) === 'biome') return;
    const prevMode = this._registeredMode;
    const prevHash = this._registeredFieldHash;
    const prevDs = this._registeredDoubleSided;
    const prevG2 = this._registeredGroup2Layout;
    this._bindMaterialToWorld(world, false);
    const curGraph = this._worldMat?.look?.fieldGraph?.wgsl ? this._worldMat.look.fieldGraph : null;
    const curHash = curGraph ? (curGraph.hash ?? curGraph.wgsl) : null;
    const curDs = Boolean(this._worldMat?.look?.doubleSided);
    const curG2 = this._resolveFieldGroup2Layout(world, curGraph);
    if (this._materialMode !== prevMode || curHash !== prevHash || curDs !== prevDs || curG2 !== prevG2) {
      this._registerRenderPass();
    }
  }

  _resolveFieldGroup2Layout(world, graph) {
    if (!graph?.wgsl || !this.device || !this.renderer?._pipes?.layouts) return null;
    const fields = extractFieldUniforms(graph);
    const extSpecs = resolveExtTexSpecs(world ?? this.renderer?._world, graph, this._worldMat?.label ?? this.id);
    if (!fields.length && !extSpecs.length) return null;
    return getFieldGroup2Layout(this.device, this.renderer._pipes.layouts, extSpecs);
  }

  _registerRenderPass() {
    if (this._disposed || !this.device || typeof this.renderer?.addRenderPass !== 'function') return;
    const V = GPUShaderStage.VERTEX;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const vbLayout = [{
      arrayStride: 8,
      stepMode: 'vertex',
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
    }];

    const mode = this._materialMode;
    const r = this.renderer;
    const w = this._boundWorld ?? r?._world ?? null;
    const pipes = r?._pipes ?? null;

    if (mode === 'biome') {
      // heightAtlas is vertex-only (saves 1 FS texture slot: 12/16 total).
      const bglEntries = [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      ];
      this._registeredMode = 'biome';
      this._registeredGroup2Layout = null;
      this._registeredFieldHash = null;
      this._registeredDoubleSided = false;
      r.addRenderPass({
        id: this._renderPassId,
        stage: 'postOpaque',
        builtinOpaqueGbuf: true,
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
        traits: () => 0,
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
        draw: (pass, ctx) => {
          if (this._disposed || this.patchCount <= 0 || !this._bg) return;
          const activePipes = this.renderer?._pipes;
          const activeBg = this.renderer?._bg;
          if (activePipes && ctx?.pipeline) {
            const ok = bindPipelineGroups23(pass, activePipes, ctx.pipeline, null, activeBg?.empty ?? null, (layout) => this.renderer._getGroup3ForLayout(layout));
            if (!ok) return;
          }
          pass.setBindGroup(1, this._bg);
          pass.setVertexBuffer(0, this._vb);
          pass.setIndexBuffer(this._ib, this._grid.indexFormat);
          pass.drawIndexed(this._grid.indexCount, this.patchCount, 0, 0, 0);
        },
      });
      return;
    }

    // Full ordinary PBR or defineMaterial() pass: @group(1) bindings are strictly vertex-only
    // -> 0 extra fragment textures/storage/uniforms (identical 12/5/3 slot budget to ordinary meshes!).
    const fullBglEntries = [
      { binding: 0, visibility: V, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: V, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
    ];
    const doubleSided = Boolean(this._worldMat?.look?.doubleSided);
    let wgsl = CDLOD_TERRAIN_PBR_WGSL;
    let group2Layout = null;
    let fieldHash = null;
    let fieldBroken = false;
    let fieldExtTexCount = 0;

    if (mode === 'field' && this._worldMat?.look?.fieldGraph?.wgsl) {
      const graph = this._worldMat.look.fieldGraph;
      const lightExtActive = Boolean(w?._lightExtActive || (pipes?.traits >= 0 && (pipes.traits & LIGHT_EXT_BIT)));
      const sunVisActive = Boolean(pipes?._sunVisActive);
      const extSpecs = resolveExtTexSpecs(w ?? pipes, graph, this._worldMat.label);
      const ov = extSpecs._overflow;
      if (ov) {
        const sampledDropped = ov.dropped.filter((raw) => {
          const wn = String(raw).replace(/[^A-Za-z0-9_]/g, '_');
          return (Array.isArray(graph.texturesUsed) && graph.texturesUsed.some((u) => u?.texture === wn))
            || new RegExp(`\\b${wn}\\b`).test(graph.wgsl || '');
        });
        if (sampledDropped.length) {
          warnOnce(`CDLOD terrain "${this.id}": defineMaterial external texture(s) [${sampledDropped.join(', ')}] exceed WebGPU 1.0 per-stage limit (${ov.maxTex}); falling back to PBR shading.`);
          fieldBroken = true;
        }
      }
      if (!fieldBroken) {
        group2Layout = this._resolveFieldGroup2Layout(w, graph);
        const hu = this._worldMat.look.heightUnits ?? graph.heightUnits;
        fieldHash = `${graph.hash ?? graph.wgsl}|${hu ?? ''}`;
        fieldExtTexCount = extSpecs.length;
        wgsl = buildCdlodTerrainFieldWgsl(graph, { extTextures: extSpecs, lightExtActive, sunVisActive, heightUnits: hu });
      }
    }

    this._registeredMode = fieldBroken ? 'pbr' : mode;
    this._registeredGroup2Layout = group2Layout;
    this._registeredFieldHash = fieldHash;
    this._registeredDoubleSided = doubleSided;

    r.addRenderPass({
      id: this._renderPassId,
      stage: 'postOpaque',
      builtinOpaqueGbuf: true,
      wgsl,
      vertexEntry: 'vs_terrain',
      fragmentEntry: 'fs_pbr',
      directFragmentEntry: 'fs_pbr_direct',
      includeMainSceneBindGroup: true,
      bindGroupLayoutEntries: fullBglEntries,
      ...(group2Layout ? { extraBindGroupLayouts: [group2Layout] } : null),
      ...(fieldExtTexCount > 0 ? { extTexCount: fieldExtTexCount } : null),
      vertexBuffers: vbLayout,
      cullMode: doubleSided ? 'none' : 'back',
      frontFace: 'ccw',
      depthWrite: true,
      depthCompare: 'greater-equal',
      traits: () => this._getMaterialTraits(),
      onSceneChanged: (newWorld) => this._onSceneChanged(newWorld),
      onDdgiChanged: () => this._registerRenderPass(),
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
        const origin64 = this.getActiveOrigin64();
        this._onBeforeRender?.(origin64);
        if (this.renderer?._world && this._boundWorld !== this.renderer._world) {
          this._onSceneChanged(this.renderer._world);
        }
        this._syncWorldMatUniform(origin64);
      },
      draw: (pass, ctx) => {
        if (this._disposed || this.patchCount <= 0 || !this._bg) return;
        const activePipes = this.renderer?._pipes;
        const activeBg = this.renderer?._bg;
        const g2Bg = this._registeredMode === 'field' ? (this._worldMat?.uniformGroup ?? null) : null;
        if (this._registeredMode === 'field' && this._needsGroup2) {
          if (!g2Bg) return;
          if (this._registeredGroup2Layout && g2Bg.layout && g2Bg.layout !== this._registeredGroup2Layout) {
            this._registerRenderPass();
            this.renderer?.opts?.onNeedsFrame?.();
            return;
          }
        }
        if (activePipes && ctx?.pipeline) {
          const ok = bindPipelineGroups23(
            pass,
            activePipes,
            ctx.pipeline,
            g2Bg,
            activeBg?.empty ?? null,
            (layout) => this.renderer._getGroup3ForLayout(layout),
          );
          if (!ok) return;
        } else if (g2Bg) {
          pass.setBindGroup(2, g2Bg);
        }
        pass.setBindGroup(1, this._bg);
        pass.setVertexBuffer(0, this._vb);
        pass.setIndexBuffer(this._ib, this._grid.indexFormat);
        pass.drawIndexed(this._grid.indexCount, this.patchCount, 0, 0, 0);
      },
    });
  }

  _initGpu() {
    const d = this.device;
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
      size: [this.atlasResolution, this.atlasResolution, this.atlasCapacity],
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._heightAtlasView = this._heightAtlas.createView({ dimension: '2d-array' });

    const vbLayout = [{
      arrayStride: 8,
      stepMode: 'vertex',
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
    }];

    this._bindMaterialToWorld(null, true);
    this._registerRenderPass();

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

  /** Upload a full bordered height tile (`Float32Array((tileRes+2)^2)` or legacy `tileRes^2`) or dirty sub-rect into atlas `layer`. */
  uploadHeightTile(layer, dataF32, rect = null) {
    if (this._disposed || !this.device || !this._heightAtlas) return false;
    if (layer < 0 || layer >= this.atlasCapacity) return false;
    const n = this.tileResolution;
    const a = this.atlasResolution;
    let srcData = dataF32;
    let useRect = rect;
    if (dataF32.length === n * n && a === n + 2) {
      // Pad legacy unbordered N*N callers into (N+2)*(N+2) with hole-safe linear edge extrapolation.
      const padded = new Float32Array(a * a);
      for (let iz = 0; iz < n; iz++) {
        padded.set(dataF32.subarray(iz * n, (iz + 1) * n), (iz + 1) * a + 1);
      }
      const ext = (e, inner) => (e < -1e19 || inner < -1e19 ? e : 2 * e - inner);
      for (let iz = 1; iz <= n; iz++) {
        const row = iz * a;
        padded[row] = ext(padded[row + 1], padded[row + 2]);
        padded[row + n + 1] = ext(padded[row + n], padded[row + n - 1]);
      }
      for (let ax = 0; ax < a; ax++) {
        padded[ax] = ext(padded[a + ax], padded[2 * a + ax]);
        padded[(n + 1) * a + ax] = ext(padded[n * a + ax], padded[(n - 1) * a + ax]);
      }
      srcData = padded;
      useRect = null;
    }
    const x0 = useRect ? Math.max(0, Math.min(a - 1, useRect.x | 0)) : 0;
    const y0 = useRect ? Math.max(0, Math.min(a - 1, useRect.y | 0)) : 0;
    const w = useRect ? Math.max(1, Math.min(a - x0, useRect.width | 0)) : a;
    const h = useRect ? Math.max(1, Math.min(a - y0, useRect.height | 0)) : a;
    const bytesPerRow = w * 4;
    if (!useRect || (x0 === 0 && y0 === 0 && w === a && h === a)) {
      this.device.queue.writeTexture(
        { texture: this._heightAtlas, origin: [0, 0, layer] },
        srcData,
        { bytesPerRow: a * 4, rowsPerImage: a },
        [a, a, 1],
      );
    } else {
      const sub = new Float32Array(w * h);
      for (let row = 0; row < h; row++) {
        const srcOff = (y0 + row) * a + x0;
        sub.set(srcData.subarray(srcOff, srcOff + w), row * w);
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

  /** Swap the terrain material at runtime between legacy biome, ordinary PBR, and `defineMaterial()`. */
  setMaterial(material = {}) {
    if (this._disposed) return false;
    this._rawMaterial = material ?? {};
    this._materialSource = null;
    this._bindMaterialToWorld(null, true);
    this._registerRenderPass();
    this.renderer?.opts?.onNeedsFrame?.();
    return true;
  }

  /** Update properties on the active terrain material live (biome params or PBR material patch). */
  updateMaterial(patch = {}) {
    if (this._disposed || !patch || typeof patch !== 'object') return false;
    if (this._materialMode === 'biome') {
      this.setMaterialParams(patch);
      this.renderer?.opts?.onNeedsFrame?.();
      return true;
    }
    if (this.renderer?._world && this._boundWorld !== this.renderer._world) {
      this._onSceneChanged(this.renderer._world);
    }
    if (this._materialId == null || typeof this.renderer?.updateMaterial !== 'function') return false;
    const prevDs = Boolean(this._worldMat?.look?.doubleSided);
    const ok = this.renderer.updateMaterial(this._materialId, patch);
    if (ok) {
      if (this._worldMat?.source) this._materialSource = this._worldMat.source;
      this.renderer._sync?.();
      if (Boolean(this._worldMat?.look?.doubleSided) !== prevDs) this._registerRenderPass();
      this.renderer.opts?.onNeedsFrame?.();
    }
    return ok;
  }

  /** Update a live `defineMaterial()` uniform on the terrain in O(1). */
  setUniform(name, value) {
    if (this._disposed || this._materialMode !== 'field' || this._materialId == null) return false;
    if (this.renderer?._world && this._boundWorld !== this.renderer._world) {
      this._onSceneChanged(this.renderer._world);
    }
    if (typeof this.renderer?.setUniform !== 'function') return false;
    const ok = this.renderer.setUniform(this._materialId, name, value);
    if (ok) this.renderer.opts?.onNeedsFrame?.();
    return ok;
  }

  /** Bind or hot-swap external 2D/3D/cube `GPUTextureView`s for a `defineMaterial({ textures })` terrain material. */
  setMaterialTextures(viewsMap) {
    if (this._disposed || this._materialMode !== 'field' || this._materialId == null) return false;
    if (this.renderer?._world && this._boundWorld !== this.renderer._world) {
      this._onSceneChanged(this.renderer._world);
    }
    if (typeof this.renderer?.setMaterialTextures !== 'function') return false;
    const ok = this.renderer.setMaterialTextures(this._materialId, viewsMap);
    if (ok) this.renderer.opts?.onNeedsFrame?.();
    return ok;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._onBeforeRender = null;
    this.patchCount = 0;
    this._releaseWorldMaterial();
    this.renderer?.removeCustomPass?.(this._renderPassId);
    this.renderer?.removeCustomPass?.(this._shadowPassId);
    for (const r of [this._vb, this._ib, this._uniBuf, this._patchBuf, this._heightAtlas]) {
      try { r?.destroy?.(); } catch { /* GPU resource already destroyed */ }
    }
    this._vb = this._ib = this._uniBuf = this._patchBuf = this._heightAtlas = this._heightAtlasView = this._bg = this._shadowBg = null;
  }
}
