// @gelatin/engine/meshlet/visbuffer — Lazy code-split Desktop Fragment Depth-Equal / Material-Binned
// `r32uint` Visibility Buffer + Policy R1 `primitive_index` variant + Mobile TBDR 1x Forward auto-selector.
// 100% Baseline WebGPU 1.0 legal: <= 8 total storage buffers/stage (via packed ByteAddressBuffer slabs),
// <= 16 sampled textures/stage, zero illegal STORAGE_BINDING formats (rg16float MVs via RENDER_ATTACHMENT).

import { COMMON_WGSL, PBR_SHADING_INCLUDE_WGSL, SKY_STRUCTS, traitBits, traitConstants, filterStageConstants, rememberShaderCode, injectDdgiWgsl } from '../gpu/pbr-include.mjs';
import { compileMeshletFieldEval } from './stats.mjs';

export const VISBUF_FORMAT = 'r32uint';
export const VISBUF_MOTION_FORMAT = 'rg16float';
export const VISBUF_NORMAL_FORMAT = 'rgba16float';
export const VISBUF_DEFAULT_MIN_CLUSTERS = 256;

/**
 * Policy R1 check: enable indexed vertex-shader reuse via `primitive_index` ONLY when the device
 * reports the feature AND baseline enforcement (`forceBaseline`) is NOT enabled.
 */
export function hasPrimitiveIndexFeature(device, renderer = null) {
  if (renderer?.capabilities?.()?.forceBaseline) return false;
  const feats = device?.features;
  if (!feats || typeof feats.has !== 'function') return false;
  return feats.has('primitive-index') || feats.has('chromium-experimental-primitive-id');
}

export const isVisBufferMaterialEligible = (l) => !l || typeof l !== 'object' || !(l.wireframe || l.stencil || l.polygonOffset || l.billboard || l.depthTest === false || l.depthWrite === false || l.colorWrite === false || (l.alphaCutoff ?? 0) > 0.001 || (l.blending && l.blending !== 'normal') || l.blend || l.clipPlanes?.length);
const okSceneDepth = (t) => (t.msaa ?? 1) <= 1 && (t.depthFormat ?? 'depth32float') === 'depth32float' && Boolean(t.depthView);

/**
 * Automatic Desktop Fragment Depth-Equal VisBuffer vs Mobile TBDR GPU-Culled 1x Forward selector.
 * Mobile TBDR avoids VisBuffer DRAM roundtrips; tiny scenes avoid extra pass overhead.
 */
export function shouldUseVisBuffer(renderer, opts = {}, totalClusters = 0, device = null) {
  if (opts.visBuffer === false) return false;
  if (opts.material && !isVisBufferMaterialEligible(opts.material)) return false;
  if (opts.visBuffer === true) return true;
  const caps = renderer?.capabilities?.() ?? {};
  if (caps.isMobileTbdr === true || caps.isTbdr === true) return false;
  const msaa = renderer?.getFrameGraphTargets?.()?.msaa ?? 1;
  if (msaa > 1) return false;
  const minClusters = opts.visBufferMinClusters ?? VISBUF_DEFAULT_MIN_CLUSTERS;
  if (totalClusters < minClusters) return false;
  // Route TBDR (Apple Silicon / Adreno / Mali / PowerVR) and non-primitive-index Firefox / blank-adapter-info
  // backends to forward-1x (avoids TBDR DRAM tile flush and slow wgpu/Naga non-indexed VisBuffer resolve!).
  const ai = caps.adapterInfo ?? renderer?.adapter?.info ?? null;
  const infoStr = ai ? `${ai.vendor ?? ''} ${ai.architecture ?? ''} ${ai.device ?? ''} ${ai.description ?? ''}`.trim() : null;
  if (infoStr && /apple|mali|adreno|powervr|immortalis/i.test(infoStr)) return false;
  const dev = device ?? renderer?.device ?? null;
  const hasPrim = dev ? hasPrimitiveIndexFeature(dev, renderer) : false;
  const ua = typeof navigator !== 'undefined' ? (navigator.userAgent || '') : '';
  const isFirefox = /Firefox\//i.test(ua);
  if (!hasPrim && (isFirefox || (ai != null && infoStr === ''))) return false;
  return typeof renderer?.registerVisBufferProvider === 'function' || opts.preferVisBuffer === true;
}

// ============================================================================
// Packed 16 B/vert + u8x3 ByteAddressBuffer Slab Unpacking (WGSL 1.0 Legal)
// ============================================================================

const VIS_UNIFORMS_WGSL = `
struct VisUniforms {
  geomOff: vec4u,   // x=qVertWordOff, y=mVertWordOff, z=mTriWordOff, w=descWordOff
  dynOff: vec4u,    // x=instWordOff, y=prevInstWordOff, z=infoWordOff, w=matWordOff
  screen: vec4f,    // x=width, y=height, z=1/width, w=1/height
  cfg: vec4u,       // x=vizMode, y=useOwnMat, z=hasOwnTex, w=targetMatId
  pass2Base: vec4u, // x=clusterBaseOffset (0 for Pass 1, pass1Count for Pass 2)
};
`;

const QUANT_SLAB_FNS_WGSL = `
fn qOctDecode(packed: u32) -> vec3f {
  let e = unpack2x16snorm(packed);
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let sx = select(-1.0, 1.0, v.x >= 0.0);
    let sy = select(-1.0, 1.0, v.y >= 0.0);
    v = vec3f((1.0 - abs(v.y)) * sx, (1.0 - abs(v.x)) * sy, v.z);
  }
  return safeNormalize(v, vec3f(0.0, 1.0, 0.0));
}
struct UnpackedVert {
  pos: vec3f,
  norm: vec3f,
  uv: vec2f,
  attr: vec4f,
};
fn readQuantPos(baseWord: u32, vIdx: u32, bMin: vec3f, bExt: f32) -> vec3f {
  let o = baseWord + vIdx * 4u;
  let w0 = geomSlab[o];
  let w1 = geomSlab[o + 1u];
  let sc = bExt * (1.0 / 65535.0);
  return bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
}
fn readQuantVert(baseWord: u32, vIdx: u32, bMin: vec3f, bExt: f32) -> UnpackedVert {
  let o = baseWord + vIdx * 4u;
  let w0 = geomSlab[o];
  let w1 = geomSlab[o + 1u];
  let w2 = geomSlab[o + 2u];
  let w3 = geomSlab[o + 3u];
  let sc = bExt * (1.0 / 65535.0);
  let pos = bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
  let ex = unpack4x8unorm(w1);
  let norm = qOctDecode(w2);
  let uv = unpack2x16float(w3);
  return UnpackedVert(pos, norm, uv, vec4f(ex.z, ex.w, 0.0, 1.0));
}
fn readMat4x3Pos(baseWord: u32, p: vec3f) -> vec3f {
  let q = vec4f(p, 1.0);
  let r0 = vec4f(bitcast<f32>(dynSlab[baseWord]), bitcast<f32>(dynSlab[baseWord + 1u]), bitcast<f32>(dynSlab[baseWord + 2u]), bitcast<f32>(dynSlab[baseWord + 3u]));
  let r1 = vec4f(bitcast<f32>(dynSlab[baseWord + 4u]), bitcast<f32>(dynSlab[baseWord + 5u]), bitcast<f32>(dynSlab[baseWord + 6u]), bitcast<f32>(dynSlab[baseWord + 7u]));
  let r2 = vec4f(bitcast<f32>(dynSlab[baseWord + 8u]), bitcast<f32>(dynSlab[baseWord + 9u]), bitcast<f32>(dynSlab[baseWord + 10u]), bitcast<f32>(dynSlab[baseWord + 11u]));
  return vec3f(dot(r0, q), dot(r1, q), dot(r2, q));
}
fn readMat4x3Norm(baseWord: u32, n: vec3f) -> vec3f {
  let a = vec3f(bitcast<f32>(dynSlab[baseWord]), bitcast<f32>(dynSlab[baseWord + 1u]), bitcast<f32>(dynSlab[baseWord + 2u]));
  let b = vec3f(bitcast<f32>(dynSlab[baseWord + 4u]), bitcast<f32>(dynSlab[baseWord + 5u]), bitcast<f32>(dynSlab[baseWord + 6u]));
  let c = vec3f(bitcast<f32>(dynSlab[baseWord + 8u]), bitcast<f32>(dynSlab[baseWord + 9u]), bitcast<f32>(dynSlab[baseWord + 10u]));
  let x = cross(b, c);
  let y = cross(c, a);
  let z = cross(a, b);
  return safeNormalize(vec3f(dot(x, n), dot(y, n), dot(z, n)) * select(1.0, -1.0, dot(a, x) < 0.0), vec3f(0.0, 1.0, 0.0));
}
fn readAssetQuantBounds(infoOff: u32, aIdx: u32) -> vec4f {
  let bo = infoOff + aIdx * 48u + 8u;
  return vec4f(bitcast<f32>(dynSlab[bo]), bitcast<f32>(dynSlab[bo + 1u]), bitcast<f32>(dynSlab[bo + 2u]), bitcast<f32>(dynSlab[bo + 3u]));
}
`;

export const QUANT_SLAB_WGSL = `${VIS_UNIFORMS_WGSL}${QUANT_SLAB_FNS_WGSL}`;

// ============================================================================
// 1A. Baseline WebGPU 1.0 Non-Indexed VisBuffer Raster (3 Storage Buffers Total!)
// ============================================================================

// Minimal FrameUniforms + safeNormalize header for raster/classify passes (avoids compiling full PBR/tonemap code)
const VIS_MIN_FRAME_WGSL = SKY_STRUCTS;

const VIS_RASTER_HDR = `${VIS_MIN_FRAME_WGSL}\n${VIS_UNIFORMS_WGSL}
@group(0)@binding(0) var<uniform> u_frame: FrameUniforms;
@group(1)@binding(0) var<uniform> u_vis: VisUniforms;
@group(1)@binding(1) var<storage,read> geomSlab: array<u32>;
@group(1)@binding(2) var<storage,read> dynSlab: array<u32>;
@group(1)@binding(3) var<storage,read> visList: array<vec2u>;
${QUANT_SLAB_FNS_WGSL}`;

const VIS_RASTER_VERT_BODY = `  let slot = u_vis.pass2Base.x + ii;
  let pair = visList[slot];
  let instW = u_vis.dynOff.x + pair.x * 24u;
  let descW = u_vis.geomOff.w + pair.y * 20u;
  let triCnt = (geomSlab[descW + 16u] >> 8u) & 0xffu;
  let triId = vi / 3u;
  if (triId >= triCnt) { o.clip = vec4f(0.0, 0.0, 2.0, 1.0); o.id = 0u; return o; }
  let lane = vi - triId * 3u;
  let wLane = select(lane, select(lane, 3u - lane, lane != 0u), (dynSlab[instW + 22u] & 32u) != 0u);
  let packedTri = geomSlab[u_vis.geomOff.z + geomSlab[descW + 15u] + triId];
  let gv = geomSlab[u_vis.geomOff.y + geomSlab[descW + 14u] + extractBits(packedTri, wLane * 8u, 8u)];
  let qb = readAssetQuantBounds(u_vis.dynOff.z, dynSlab[instW + 23u]);
  let wp = readMat4x3Pos(instW, readQuantPos(u_vis.geomOff.x, gv, qb.xyz, qb.w));
  o.clip = u_frame.viewProj * vec4f(wp, 1.0);`;

export const VISBUF_RASTER_WGSL = `${VIS_RASTER_HDR}
struct VisRasterOut { @builtin(position) clip: vec4f, @location(0) @interpolate(flat) id: u32 };
@vertex fn vs_visbuf_raster(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VisRasterOut {
  var o: VisRasterOut;
${VIS_RASTER_VERT_BODY}
  o.id = ((slot + 1u) << 7u) | (triId & 0x7fu);
  return o;
}
@fragment fn fs_visbuf_raster(i: VisRasterOut) -> @location(0) u32 { return i.id; }
`;

export const VISBUF_RASTER_PRIM_INDEX_WGSL = `enable primitive_index;\n${VIS_RASTER_HDR}
struct VisPrimOut { @builtin(position) clip: vec4f, @location(0) @interpolate(flat) id: u32 };
@vertex fn vs_visbuf_prim(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VisPrimOut {
  var o: VisPrimOut;
${VIS_RASTER_VERT_BODY}
  o.id = slot + 1u;
  return o;
}
@fragment fn fs_visbuf_prim(i: VisPrimOut, @builtin(primitive_index) triId: u32) -> @location(0) u32 { return (i.id << 7u) | (triId & 0x7fu); }
`;

// ============================================================================
// 2. Material-ID Classification Pass (Writes Material Depth Key for Early-Z!)
// ============================================================================

export const VISBUF_CLASSIFY_WGSL = `
${VIS_UNIFORMS_WGSL}
@group(0)@binding(0) var<uniform> u_vis: VisUniforms;
@group(0)@binding(1) var<storage,read> dynSlab: array<u32>;
@group(0)@binding(2) var<storage,read> visList: array<vec2u>;
@group(0)@binding(3) var visTex: texture_2d<u32>;

@vertex fn vs_visbuf_fsq(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let x = f32((vi & 1u) * 4u) - 1.0;
  let y = f32((vi & 2u) * 2u) - 1.0;
  return vec4f(x, y, 0.0, 1.0);
}

@fragment fn fs_visbuf_classify(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
  let vis = textureLoad(visTex, vec2i(pos.xy), 0).x;
  if (vis == 0u) { discard; }
  let cSlot = (vis >> 7u) - 1u;
  let pair = visList[cSlot];
  let instW = u_vis.dynOff.x + pair.x * 24u;
  let matId = dynSlab[instW + 18u];
  return clamp(f32(min(matId, 65533u) + 1u) * (1.0 / 65535.0), 1e-5, 0.9999);
}
`;

// ============================================================================
// 3. Fragment Depth-Equal Material Resolve (<= 8 Storage Buffers, <= 16 Sampled Tex!)
//    Outputs HDR Color + Shading Normal (for XeGTAO) + rg16float Raster Motion Vectors!
// ============================================================================

const VISBUF_RESOLVE_PRE = `${PBR_SHADING_INCLUDE_WGSL}
${VIS_UNIFORMS_WGSL}
@group(1)@binding(0) var<uniform> u_vis: VisUniforms;
@group(1)@binding(1) var<storage,read> geomSlab: array<u32>;
@group(1)@binding(2) var<storage,read> dynSlab: array<u32>;
@group(1)@binding(3) var<storage,read> visList: array<vec2u>;
@group(1)@binding(4) var visTex: texture_2d<u32>;
@group(1)@binding(5) var ownAlbedoTex: texture_2d_array<f32>;
@group(1)@binding(6) var ownNormalTex: texture_2d_array<f32>;
@group(1)@binding(7) var ownOrmTex: texture_2d_array<f32>;
${QUANT_SLAB_FNS_WGSL}

struct VisBary {
  lambda: vec3f,
  ddx: vec3f,
  ddy: vec3f,
  depth: f32,
  ff: bool,
};

// Homogeneous 3x3 cofactor perspective-correct barycentrics + exact analytic d/dx & d/dy
// (near-plane clipping proof — zero 1/w singularities even when a vertex has w <= 0!).
fn computePerspBary(c0: vec4f, c1: vec4f, c2: vec4f, ndcPos: vec2f, invScreen: vec2f) -> VisBary {
  let k0 = cross(c1.xyw, c2.xyw);
  let k1 = cross(c2.xyw, c0.xyw);
  let k2 = cross(c0.xyw, c1.xyw);
  let q = vec3f(ndcPos, 1.0);
  let wL = vec3f(dot(k0, q), dot(k1, q), dot(k2, q));
  let sumW = wL.x + wL.y + wL.z;
  let safeSum = select(sumW, 1e-12, abs(sumW) < 1e-12);
  let invSum = 1.0 / safeSum;
  let lam = wL * invSum;

  let ndcDx = 2.0 * invScreen.x;
  let ndcDy = -2.0 * invScreen.y;
  let dwDx = vec3f(k0.x, k1.x, k2.x) * ndcDx;
  let dwDy = vec3f(k0.y, k1.y, k2.y) * ndcDy;
  let dSumDx = dwDx.x + dwDx.y + dwDx.z;
  let dSumDy = dwDy.x + dwDy.y + dwDy.z;
  let ddx = (dwDx - lam * dSumDx) * invSum;
  let ddy = (dwDy - lam * dSumDy) * invSum;
  let clipZ = lam.x * c0.z + lam.y * c1.z + lam.z * c2.z;
  let clipW = lam.x * c0.w + lam.y * c1.w + lam.z * c2.w;
  let depth = clipZ / select(clipW, 1e-6, abs(clipW) < 1e-6);
  let ff = dot(k0, c0.xyw) >= 0.0;
  return VisBary(lam, ddx, ddy, depth, ff);
}

fn readMaterialPacked(baseWord: u32, idx: u32) -> MaterialGpu {
  let o = baseWord + idx * 40u;
  return MaterialGpu(
    vec4f(bitcast<f32>(dynSlab[o]), bitcast<f32>(dynSlab[o + 1u]), bitcast<f32>(dynSlab[o + 2u]), bitcast<f32>(dynSlab[o + 3u])),
    vec4f(bitcast<f32>(dynSlab[o + 4u]), bitcast<f32>(dynSlab[o + 5u]), bitcast<f32>(dynSlab[o + 6u]), bitcast<f32>(dynSlab[o + 7u])),
    vec4f(bitcast<f32>(dynSlab[o + 8u]), bitcast<f32>(dynSlab[o + 9u]), bitcast<f32>(dynSlab[o + 10u]), bitcast<f32>(dynSlab[o + 11u])),
    vec4f(bitcast<f32>(dynSlab[o + 12u]), bitcast<f32>(dynSlab[o + 13u]), bitcast<f32>(dynSlab[o + 14u]), bitcast<f32>(dynSlab[o + 15u])),
    vec4f(bitcast<f32>(dynSlab[o + 16u]), bitcast<f32>(dynSlab[o + 17u]), bitcast<f32>(dynSlab[o + 18u]), bitcast<f32>(dynSlab[o + 19u])),
    vec4f(bitcast<f32>(dynSlab[o + 20u]), bitcast<f32>(dynSlab[o + 21u]), bitcast<f32>(dynSlab[o + 22u]), bitcast<f32>(dynSlab[o + 23u])),
    vec4f(bitcast<f32>(dynSlab[o + 24u]), bitcast<f32>(dynSlab[o + 25u]), bitcast<f32>(dynSlab[o + 26u]), bitcast<f32>(dynSlab[o + 27u])),
    vec4f(bitcast<f32>(dynSlab[o + 28u]), bitcast<f32>(dynSlab[o + 29u]), bitcast<f32>(dynSlab[o + 30u]), bitcast<f32>(dynSlab[o + 31u])),
    vec4f(bitcast<f32>(dynSlab[o + 32u]), bitcast<f32>(dynSlab[o + 33u]), bitcast<f32>(dynSlab[o + 34u]), bitcast<f32>(dynSlab[o + 35u])),
    vec4f(bitcast<f32>(dynSlab[o + 36u]), bitcast<f32>(dynSlab[o + 37u]), bitcast<f32>(dynSlab[o + 38u]), bitcast<f32>(dynSlab[o + 39u])),
  );
}

fn vPcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn vClusterCol(id: u32) -> vec3f {
  let h = vPcg(id * 2654435761u + 1013904223u);
  let p = abs(fract(vec3f(f32(h & 1023u) / 1024.0) + vec3f(5.0, 3.0, 1.0) / 6.0) * 6.0 - 3.0);
  let c = (0.62 + 0.34 * f32((h >> 18u) & 255u) / 255.0) * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), 0.58 + 0.34 * f32((h >> 10u) & 255u) / 255.0);
  return c * c;
}
fn vAlb(uv: vec2f, ly: u32, gx: vec2f, gy: vec2f, mf: u32) -> vec4f {
  if (u_vis.cfg.z != 0u) { return textureSampleGrad(ownAlbedoTex, texSampler, uv, ly, gx, gy); }
  if ((mf & 16u) != 0u) { return textureSampleGrad(extAlbedoTex, texSampler, uv, ly, gx, gy); }
  return textureSampleGrad(albedoTex, texSampler, uv, ly, gx, gy);
}
fn vNrm(uv: vec2f, ly: u32, gx: vec2f, gy: vec2f, mf: u32) -> vec4f {
  if ((mf & 64u) != 0u) { return vec4f(0.5, 0.5, 1.0, 1.0); }
  if (u_vis.cfg.z != 0u) { return textureSampleGrad(ownNormalTex, texSampler, uv, ly, gx, gy); }
  if ((mf & 16u) != 0u) { return textureSampleGrad(extNormalTex, texSampler, uv, ly, gx, gy); }
  return textureSampleGrad(normalTex, texSampler, uv, ly, gx, gy);
}
fn vOrm(uv: vec2f, ly: u32, gx: vec2f, gy: vec2f, mf: u32) -> vec4f {
  if ((mf & 128u) != 0u) { return vec4f(1.0); }
  if (u_vis.cfg.z != 0u) { return textureSampleGrad(ownOrmTex, texSampler, uv, ly, gx, gy); }
  if ((mf & 16u) != 0u) { return textureSampleGrad(extOrmTex, texSampler, uv, ly, gx, gy); }
  return textureSampleGrad(ormTex, texSampler, uv, ly, gx, gy);
}

@vertex fn vs_visbuf_resolve(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let x = f32((vi & 1u) * 4u) - 1.0;
  let y = f32((vi & 2u) * 2u) - 1.0;
  let zKey = select(clamp(f32(min(u_vis.cfg.w, 65533u) + 1u) * (1.0 / 65535.0), 1e-5, 0.9999), 0.0, u_vis.cfg.w == 0xffffffffu);
  return vec4f(x, y, zKey, 1.0);
}

struct VisResolveMrt {
  @location(0) color: vec4f,
  @location(1) normal: vec4f,
  @location(2) motion: vec2f,
};
`;

const VISBUF_DECODE_TAIL = `
  let safeVis = max(vis, 128u);
  let cSlot = min((safeVis >> 7u) - 1u, max(arrayLength(&visList), 1u) - 1u);
  let triId = safeVis & 0x7fu;
  let pair = visList[cSlot];
  let instW = u_vis.dynOff.x + pair.x * 24u;
  let descW = u_vis.geomOff.w + pair.y * 20u;
  let vOff = geomSlab[descW + 14u];
  let tOff = geomSlab[descW + 15u];
  let packedCnt = geomSlab[descW + 16u];
  let lodLevel = (packedCnt >> 16u) & 0xffu;
  let clusterId = geomSlab[descW + 19u];
  let packedTri = geomSlab[u_vis.geomOff.z + tOff + triId];
  let instFlags = dynSlab[instW + 22u];
  let flipW = (instFlags & 32u) != 0u;
  let lv0 = extractBits(packedTri, 0u, 8u);
  let lv1 = extractBits(packedTri, select(8u, 16u, flipW), 8u);
  let lv2 = extractBits(packedTri, select(16u, 8u, flipW), 8u);
  let gv0 = geomSlab[u_vis.geomOff.y + vOff + lv0];
  let gv1 = geomSlab[u_vis.geomOff.y + vOff + lv1];
  let gv2 = geomSlab[u_vis.geomOff.y + vOff + lv2];
  let aIdx = dynSlab[instW + 23u];
  let qb = readAssetQuantBounds(u_vis.dynOff.z, aIdx);
  let v0 = readQuantVert(u_vis.geomOff.x, gv0, qb.xyz, qb.w);
  let v1 = readQuantVert(u_vis.geomOff.x, gv1, qb.xyz, qb.w);
  let v2 = readQuantVert(u_vis.geomOff.x, gv2, qb.xyz, qb.w);
  let wp0 = readMat4x3Pos(instW, v0.pos);
  let wp1 = readMat4x3Pos(instW, v1.pos);
  let wp2 = readMat4x3Pos(instW, v2.pos);
  let c0 = u_frame.viewProj * vec4f(wp0, 1.0);
  let c1 = u_frame.viewProj * vec4f(wp1, 1.0);
  let c2 = u_frame.viewProj * vec4f(wp2, 1.0);
  let ndc = vec2f(pos.x * u_vis.screen.z * 2.0 - 1.0, 1.0 - pos.y * u_vis.screen.w * 2.0);
  let bary = computePerspBary(c0, c1, c2, ndc, u_vis.screen.zw);
  let wp = wp0 * bary.lambda.x + wp1 * bary.lambda.y + wp2 * bary.lambda.z;
  let dx = wp0 * bary.ddx.x + wp1 * bary.ddx.y + wp2 * bary.ddx.z;
  let dy = wp0 * bary.ddy.x + wp1 * bary.ddy.y + wp2 * bary.ddy.z;
  let ln = safeNormalize(v0.norm * bary.lambda.x + v1.norm * bary.lambda.y + v2.norm * bary.lambda.z, vec3f(0.0, 1.0, 0.0));
  let Ng0 = readMat4x3Norm(instW, ln);
  let uv = v0.uv * bary.lambda.x + v1.uv * bary.lambda.y + v2.uv * bary.lambda.z;
  let ux = v0.uv * bary.ddx.x + v1.uv * bary.ddx.y + v2.uv * bary.ddx.z;
  let uy = v0.uv * bary.ddy.x + v1.uv * bary.ddy.y + v2.uv * bary.ddy.z;
  let attr = v0.attr * bary.lambda.x + v1.attr * bary.lambda.y + v2.attr * bary.lambda.z;
  let matId = dynSlab[instW + 18u];
  let pickId = dynSlab[instW + 19u];
  let ipX = dynSlab[instW + 20u];
  let ipY = dynSlab[instW + 21u];
`;

const VISBUF_MV_TAIL = `
  let prevW = u_vis.dynOff.y + pair.x * 24u;
  let lp = v0.pos * bary.lambda.x + v1.pos * bary.lambda.y + v2.pos * bary.lambda.z;
  let prevWp = readMat4x3Pos(prevW, lp);
  let prevClip = u_frame.prevViewProj * vec4f(prevWp, 1.0);
  let prevUv = vec2f(prevClip.x / max(abs(prevClip.w), 1e-6) * 0.5 + 0.5, 0.5 - prevClip.y / max(abs(prevClip.w), 1e-6) * 0.5);
  let curUv = pos.xy * u_vis.screen.zw;
  let mv = curUv - prevUv;
`;

const VISBUF_DECODE_BODY = `
  let vis = textureLoad(visTex, vec2i(pos.xy), 0).x;
  if (vis == 0u) { discard; }
  ${VISBUF_DECODE_TAIL}
`;

const VISBUF_INLINE_SKY = `
  let vis = textureLoad(visTex, vec2i(pos.xy), 0).x;
  if (vis == 0u) {
    let sAov = u_frame.modeParams.y;
    if (sAov != 0u) {
      if (sAov == 6u) { return vec4f(0.0, 0.0, 0.0, 1.0); }
      if (sAov == 7u) { return vec4f(0.03, 0.04, 0.06, 1.0); }
      return vec4f(0.02, 0.025, 0.035, 1.0);
    }
    let sNdc = vec2f(pos.x * u_vis.screen.z * 2.0 - 1.0, 1.0 - pos.y * u_vis.screen.w * 2.0);
    let sDir = safeNormalize(u_frame.camFwdFov.xyz + sNdc.x * u_frame.camRightNear.xyz + sNdc.y * u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));
    var sRgb = evalSkyRadiance(sDir, u_frame, true);
    if (G4_HDRI && u_frame.hdriParams.w > 1.5) {
      sRgb = max(textureSampleLevel(hdriEnvTex, hdriSampler, hdriUv(sDir, u_frame.hdriParams.y), 0.0).rgb * u_frame.hdriParams.x, vec3f(0.0));
    }
    return vec4f(directTm(sRgb, pos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
  }
  ${VISBUF_DECODE_TAIL}
`;

const visbufShadeBody = (allowDeriv = true) => `
  let vz = u_vis.cfg.x;
  var outCol: vec4f;
  var N = Ng0;
  if (vz != 0u) {
    let Vv = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 0.0, 1.0));
    let sd = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
    var c = vClusterCol(clusterId);
    if (vz == 2u) {
      var pal = array<vec3f, 8>(vec3f(0.03,0.74,0.22), vec3f(0.02,0.56,0.92), vec3f(0.95,0.44,0.02), vec3f(0.82,0.05,0.58), vec3f(0.96,0.84,0.05), vec3f(0.55,0.18,0.95), vec3f(0.95,0.22,0.22), vec3f(0.92,0.92,0.92));
      c = pal[min(lodLevel, 7u)] * (0.9 + 0.2 * f32(vPcg(clusterId) & 255u) / 255.0);
    }
    outCol = vec4f(c * (0.28 + 0.72 * max(dot(Ng0, sd), 0.0) + 0.22 * (Ng0.y * 0.5 + 0.5)) * (0.46 + 0.54 * clamp(attr.y, 0.08, 1.0)) + c * (pow(1.0 - max(dot(Ng0, Vv), 0.0), 3.0) * 0.16), select(1.0, 30.0, u_frame.postParams.x > 0.001));
  } else {
    var m: MaterialGpu;
    if (u_vis.cfg.y != 0u) { m = readMaterialPacked(u_vis.dynOff.w, matId); }
    else { m = materials[min(matId, max(arrayLength(&materials), 1u) - 1u)]; }
    let xF = u32(round(max(m.windFlags.z, 0.0)));
    let Ng = select(Ng0, -Ng0, !bary.ff && (xF & 1u) != 0u);
    N = Ng;
    let mf = u32(round(max(m.windFlags.w, 0.0)));
    let ex = (mf & 1u) != 0u;
    let us = max(m.texMapping.y, 0.001);
    let li = i32(round(m.texMapping.x));
    let ht = G4_PICTURES && ((instFlags & 16u) == 0u) && li >= 0;
    let lu = u32(max(li, 0));
    let ns = m.texMapping.w;
    var ta = vec4f(1.0);
    var to = vec4f(1.0, 1.0, 1.0, 0.5);
    if (ht) {
      let gx = select(matUvD(ux, us, matId), ux * us, u_vis.cfg.y != 0u);
      let gy = select(matUvD(uy, us, matId), uy * us, u_vis.cfg.y != 0u);
      let muv = select(matUv(uv, us, matId, max(max(abs(gx.x), abs(gx.y)), max(abs(gy.x), abs(gy.y)))), uv * us, u_vis.cfg.y != 0u);
      ta = vAlb(muv, lu, gx, gy, mf);
      let tn = recN(vNrm(muv, lu, gx, gy, mf).xy);
      to = vOrm(muv, lu, gx, gy, mf);
      N = safeNormalize(cotF(Ng, dx, dy, gx, gy) * vec3f(tn.xy * ns, max(tn.z, 0.05)), Ng);
      if (G4_COAT && (mf & 4194304u) != 0u) {
        let cn = recN(vNrm(muv, lu + 1u, gx, gy, mf).xy);
        g4_cc = vec4f(safeNormalize(cotF(Ng, dx, dy, gx, gy) * vec3f(cn.xy, max(cn.z, 0.05)), Ng), 0.0);
      }
      if (G4_KHR_EXT && u_vis.cfg.y == 0u) {
        let kb = matId * 16u;
        if (kb + 15u < arrayLength(&matExt)) {
          let kf = u32(round(max(matExt[kb + 15u].x, 0.0)));
          let shO = kf & 3u;
          let irO = (kf >> 2u) & 3u;
          let uExt = (mf & 16u) != 0u;
          if (shO > 0u && lu + shO < select(textureNumLayers(albedoTex), textureNumLayers(extAlbedoTex), uExt)) {
            let s0 = vAlb(muv, lu + shO, gx, gy, mf);
            g4_shMap = vec4f(select(vec3f(1.0), s0.rgb, (kf & 16u) != 0u), select(1.0, s0.a, (kf & 32u) != 0u));
          }
          if (irO > 0u && lu + irO < select(textureNumLayers(ormTex), textureNumLayers(extOrmTex), uExt)) {
            let o0 = vOrm(muv, lu + irO, gx, gy, mf & ~128u);
            g4_irMap = vec2f(select(1.0, o0.r, (kf & 64u) != 0u), select(1.0, o0.g, (kf & 128u) != 0u));
          }
        }
      }
    }
    ${allowDeriv ? 'let dnx = dpdx(N); let dny = dpdy(N); let gAa = select(clamp(0.25 * max(dot(dnx, dnx), dot(dny, dny)), 0.0, 0.18), 0.0, (xF & 16u) != 0u);' : 'let gAa = 0.0;'}
    let icr = unpack4x8unorm(ipX);
    let imt = unpack4x8unorm(ipY);
    var al = select(m.baseColorRough.rgb, icr.rgb, (instFlags & 2u) != 0u) * ta.rgb;
    let rB = select(m.baseColorRough.w, icr.a, (instFlags & 4u) != 0u);
    let mB = select(m.metalClearcoat.x, imt.x, (instFlags & 8u) != 0u);
    var rg = clamp(rB * select(select(1.0, mix(0.65, 1.35, to.g), ht), to.g, ex && ht), 0.03, 0.98);
    var mt = clamp(mB * select(select(1.0, mix(0.88, 1.06, to.b), ht && mB > 0.5), to.b, ex && ht), 0.0, 1.0);
    let cv = clamp(attr.y, 0.05, 1.0);
    let ao = clamp(mix(1.0, to.r, clamp(m.wearCavity.w, 0.0, 1.0)) * mix(1.0, cv, clamp(m.wearCavity.y, 0.0, 1.0)), 0.1, 1.0);
    let em = m.emissiveStrength.rgb * m.emissiveStrength.w;
    let cr0 = clamp(m.metalClearcoat.z, 0.02, 0.95);
    let clipOut = vec4f(pos.xy, bary.depth, 1.0);
    outCol = shadePbrSurface(PbrVsOut(clipOut, wp, Ng, uv, attr, vec3f(0.0), matId, pickId, 0.0), m, Ng, N, dx, dy, ux, uy, al, sqrt(clamp(rg * rg + gAa, 0.0009, 0.9604)), mt, m.metalClearcoat.y, sqrt(clamp(cr0 * cr0 + gAa, 0.0004, 0.9025)), ao, em);
  }
`;
const VISBUF_SHADE_BODY = visbufShadeBody(true);
// VISBUF_INLINE_SKY early-returns on non-uniform vis==0u, so derivatives inside the tail would violate WGSL uniformity.
const VISBUF_SHADE_BODY_NO_DERIV = visbufShadeBody(false);

export const VISBUF_RESOLVE_WGSL = `${VISBUF_RESOLVE_PRE}
@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> VisResolveMrt {
  ${VISBUF_DECODE_BODY}
  ${VISBUF_MV_TAIL}
  ${VISBUF_SHADE_BODY}
  return VisResolveMrt(outCol, vec4f(N * 0.5 + 0.5, 1.0), mv);
}
`;

export const VISBUF_RESOLVE_COLOR_ONLY_WGSL = `${VISBUF_RESOLVE_PRE}
@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  ${VISBUF_DECODE_BODY}
  ${VISBUF_SHADE_BODY}
  return outCol;
}
`;

export const VISBUF_RESOLVE_DIRECT_WGSL = `${VISBUF_RESOLVE_PRE}
@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  ${VISBUF_DECODE_BODY}
  ${VISBUF_SHADE_BODY}
  return vec4f(directTm(outCol.rgb, pos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
}
`;

export const VISBUF_RESOLVE_DIRECT_SKY_WGSL = `${VISBUF_RESOLVE_PRE}
@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  ${VISBUF_INLINE_SKY}
  ${VISBUF_SHADE_BODY_NO_DERIV}
  return vec4f(directTm(outCol.rgb, pos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
}
`;

/**
 * Fragment Depth-Equal VisBuffer resolve shader for custom `defineMaterial()` field graphs.
 * Preserves native hardware `dpdx`/`dpdy` on `fo.height` & field outputs!
 */
export function buildVisBufferFieldResolveWgsl(fieldWgsl, mrt = true, directTonemap = false, opts = {}) {
  const ev = compileMeshletFieldEval(fieldWgsl, opts, { pos: 'wp', ng: 'Ng', uv: 'uv', attr: 'attr', mat: 'm', materialId: 'matId' });
  const retType = mrt ? 'VisResolveMrt' : '@location(0) vec4f';
  const retExpr = mrt
    ? 'return VisResolveMrt(outCol, vec4f(N * 0.5 + 0.5, 1.0), mv);'
    : directTonemap
      ? 'return vec4f(directTm(outCol.rgb, pos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);'
      : 'return outCol;';
  return `${ev.patchPre(VISBUF_RESOLVE_PRE)}\n${ev.src}\n@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> ${retType} {
  ${VISBUF_DECODE_BODY}
  ${mrt ? VISBUF_MV_TAIL : ''}
  var m: MaterialGpu;
  if (u_vis.cfg.y != 0u) { m = readMaterialPacked(u_vis.dynOff.w, matId); }
  else { m = materials[min(matId, max(arrayLength(&materials), 1u) - 1u)]; }
  let Ng = select(Ng0, -Ng0, !bary.ff && (u32(round(max(m.windFlags.z, 0.0))) & 1u) != 0u);
  ${ev.body}
  let clipOut = vec4f(pos.xy, bary.depth, 1.0);
  let outCol = shadePbrSurface(PbrVsOut(clipOut, wp, Ng, uv, ${ev.attrExpr}, vec3f(0.0), matId, pickId, 0.0), m, Ng, N, dx, dy, ux, uy, max(fo.color, vec3f(0.0)), rgOut, clamp(fo.metallic, 0.0, 1.0), ${ev.ccExpr}, crOut, ao, ${ev.emExpr});
  ${retExpr}
}`;
}

// ============================================================================
// Desktop Fragment Depth-Equal VisBuffer Controller (Plugs into WebGpuCinemaRenderer)
// ============================================================================

/**
 * Create a Desktop Fragment Depth-Equal `r32uint` VisBuffer provider implementing the
 * `renderer.registerVisBufferProvider(provider)` contract (with full mock/GPU resource lifecycle).
 */
export function createVisBufferController({
  id,
  device,
  queue,
  renderer,
  fieldWgsl = null,
  fieldOpts = null,
  cullMode = 'back',
  swRaster = false,
  getResources,
  getMaterialBins,
  getDrawParams,
  onAfterPass1Depth = null,
}) {
  const usePrimIndex = hasPrimitiveIndexFeature(device, renderer);
  const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F;

  const rasterLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: V, buffer: { type: 'read-only-storage' } },
    ],
  });

  const classifyLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: F, buffer: { type: 'uniform' } },
      { binding: 1, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: F, texture: { sampleType: 'uint', viewDimension: '2d' } },
    ],
  });

  const resolveLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true } },
      { binding: 1, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: F, texture: { sampleType: 'uint', viewDimension: '2d' } },
      { binding: 5, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 6, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 7, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    ],
  });

  const rasterCode = usePrimIndex ? VISBUF_RASTER_PRIM_INDEX_WGSL : VISBUF_RASTER_WGSL;
  const resolveMrtCode = fieldWgsl ? buildVisBufferFieldResolveWgsl(fieldWgsl, true, false, fieldOpts) : VISBUF_RESOLVE_WGSL;
  const resolveColorCode = fieldWgsl ? buildVisBufferFieldResolveWgsl(fieldWgsl, false, false, fieldOpts) : VISBUF_RESOLVE_COLOR_ONLY_WGSL;
  const resolveDirectCode = fieldWgsl ? buildVisBufferFieldResolveWgsl(fieldWgsl, false, true, fieldOpts) : VISBUF_RESOLVE_DIRECT_WGSL;
  const resolveDirectSkyCode = fieldWgsl ? resolveDirectCode : VISBUF_RESOLVE_DIRECT_SKY_WGSL;

  const MAX_VIS_BINS = 64;
  const PASS2_SLOT = MAX_VIS_BINS;
  const VIS_UNI_BYTES = 80;
  let width = 0, height = 0;
  let visTex = null, visView = null;
  let visDepthTex = null, visDepthView = null;
  let matDepthTex = null, matDepthView = null;
  let normalTex = null, normalView = null;
  let motionTex = null, motionView = null;
  let active = true;
  let disposed = false;

  // Dynamic 256-byte-strided uniform buffer prevents multi-material bin overwrites (+ slot 64 for Pass-2 clusterBaseOffset!).
  const uniformBuf = device.createBuffer({
    size: (MAX_VIS_BINS + 1) * 256,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const uniformU32 = new Uint32Array((MAX_VIS_BINS + 1) * 64);
  const uniformF32 = new Float32Array(uniformU32.buffer);

  const frameLayout = renderer?.getFrameGraphTargets?.()?.mainSceneBindGroupLayout ?? renderer?.getMainSceneBindGroupLayout?.() ?? null;
  const makeRenderPipe = (desc) => (typeof device.createRenderPipeline === 'function' ? device.createRenderPipeline(desc) : { kind: 'render', ...desc });

  let rasterPipe = null, classifyPipe = null;
  let resLayout = null, resMrtMod = null, resColMod = null, resMrtGbMod = null, resColGbMod = null, resDirectMod = null, resDirectSkyMod = null;
  let cachedDdgiWgsl = '';
  let cachedLightmap = false;
  const directPipes = new Map();
  let swRasterizer = null, swLoading = null, swPixelThresholdPx = 0;

  const ensureSwRaster = () => {
    if (!swRaster || disposed || swRasterizer || swLoading) return swLoading ?? Promise.resolve(swRasterizer);
    const swCfg = typeof swRaster === 'object' && swRaster !== null ? swRaster : {};
    swLoading = import('./sw-raster.mjs').then((m) => {
      if (disposed) return null;
      const thresh = m.resolveSwPixelThreshold(renderer, {
        ...swCfg,
        swPixelThresholdPx: swCfg.pixelThreshold ?? swCfg.swPixelThresholdPx,
      });
      swPixelThresholdPx = thresh;
      swRasterizer = new m.SwVisRasterizer(device, {
        width: width > 0 ? width : 0,
        height: height > 0 ? height : 0,
        pixelThresholdPx: thresh,
        doubleSided: cullMode === 'none',
        hwEarlyZ: swCfg.hwEarlyZ !== false,
        hitQueueMultiplier: swCfg.maxHitsMultiplier ?? swCfg.hitQueueMultiplier,
      });
      return swRasterizer;
    }).catch((e) => {
      swLoading = null;
      const msg = `VisBuffer("${id}"): failed to load software micro-triangle rasterizer: ${e?.message ?? e}`;
      if (typeof renderer?.opts?.onWarning === 'function') renderer.opts.onWarning({ code: 'visbuffer-sw-raster-load-failed', message: msg, error: e });
      else console.warn(`[Gelatin] ${msg}`);
      return null;
    });
    return swLoading;
  };
  if (swRaster) ensureSwRaster();

  const injectVisLightmapWgsl = (code) => {
    if (!code || !code.includes('/*G4_LIGHTMAP*/')) return code;
    const body = `if(G4_LIGHTMAP){if(u_vis.cfg.y!=0u){let oc=u_vis.pass2Base.y;if(oc>0u){let lp=readMaterialPacked(u_vis.dynOff.w,oc+i.materialId);let lF=u32(round(max(lp.baseColorRough.z,0.0)));let lO=lF&3u;let lI=lp.baseColorRough.y;let lL=i32(round(m.texMapping.x));if(lO>0u&&lL>=0&&u32(lL)+lO<textureNumLayers(ownAlbedoTex)){let lR=lp.baseColorRough.w;let lS0=lp.metalClearcoat.zw;let lS=select(lS0,vec2f(1.0),dot(lS0,lS0)<1e-8);let lP=i.uv*lS;var lU=lP+lp.metalClearcoat.xy;if(abs(lR)>1e-6){let lc=cos(lR);let ls=sin(lR);lU=vec2f(lP.x*lc+lP.y*ls,lP.y*lc-lP.x*ls)+lp.metalClearcoat.xy;}let lC=textureSampleLevel(ownAlbedoTex,texSampler,lU,u32(lL)+lO,0.0).rgb;let lD=al*(1.0-mt)*lC*(lI*INV_PI);if((lF&8u)!=0u){indRd=lD;}else{indRd+=lD;}}}}else{let lb=i.materialId*16u;if(lb+15u<arrayLength(&matExt)){let lF=u32(round(max(matExt[lb+3u].w,0.0)));let lO=lF&3u;let lI=matExt[lb+3u].z;let lL=i32(round(m.texMapping.x));let lEx=(mf0&16u)!=0u;let lMx=select(textureNumLayers(albedoTex),textureNumLayers(extAlbedoTex),lEx);if(lO>0u&&lL>=0&&u32(lL)+lO<lMx){let lR=matExt[lb+7u].w;let lS0=matExt[lb+11u].zw;let lS=select(lS0,vec2f(1.0),dot(lS0,lS0)<1e-8);let lP=i.uv*lS;var lU=lP+matExt[lb+9u].zw;if(abs(lR)>1e-6){let lc=cos(lR);let ls=sin(lR);lU=vec2f(lP.x*lc+lP.y*ls,lP.y*lc-lP.x*ls)+matExt[lb+9u].zw;}var lC=vec3f(0.0);if(lEx){lC=textureSampleLevel(extAlbedoTex,texSampler,lU,u32(lL)+lO,0.0).rgb;}else{lC=textureSampleLevel(albedoTex,texSampler,lU,u32(lL)+lO,0.0).rgb;}let lD=al*(1.0-mt)*lC*(lI*INV_PI);if((lF&8u)!=0u){indRd=lD;}else{indRd+=lD;}}}}}`;
    return code.replace('/*G4_LIGHTMAP*/', body);
  };
  let cachedDecalsActive = false, cachedDecalState = null, resDecalLayout = null, resDecalG3Layout = null;
  const syncDdgiModuleCache = (wantLm = false) => {
    const dg = renderer?.getDdgiWgsl?.() || '';
    const ds = renderer?.getDecalState?.() ?? null;
    const dcOn = Boolean(ds?.active && ds.inject && ds.group3Layout && ds.group3Bg);
    cachedDecalState = dcOn ? ds : null;
    if (dg !== cachedDdgiWgsl || (wantLm && !cachedLightmap) || dcOn !== cachedDecalsActive) {
      cachedDdgiWgsl = dg;
      if (wantLm) cachedLightmap = true;
      cachedDecalsActive = dcOn;
      resMrtMod = resColMod = resMrtGbMod = resColGbMod = resDirectMod = resDirectSkyMod = null;
      directPipes.clear();
      hdrResolvePipes.clear();
    }
  };
  const activeResLayout = () => {
    if (!cachedDecalsActive || !cachedDecalState || !frameLayout) return resLayout;
    if (!resDecalLayout || resDecalG3Layout !== cachedDecalState.group3Layout) {
      resDecalG3Layout = cachedDecalState.group3Layout;
      resDecalLayout = device.createPipelineLayout({
        bindGroupLayouts: [frameLayout, resolveLayout, cachedDecalState.emptyLayout, cachedDecalState.group3Layout],
      });
    }
    return resDecalLayout;
  };
  const makeResolveMod = (code) => {
    let src = cachedDdgiWgsl ? injectDdgiWgsl(code, cachedDdgiWgsl) : code;
    if (cachedLightmap) src = injectVisLightmapWgsl(src);
    if (cachedDecalsActive && cachedDecalState?.inject) src = cachedDecalState.inject(src);
    return rememberShaderCode(device.createShaderModule({ code: src }), src);
  };

  if (typeof device.createShaderModule === 'function' && typeof device.createPipelineLayout === 'function') {
    const rMod = device.createShaderModule({ code: rasterCode });
    const frameOnlyLayout = frameLayout ?? device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: VF, buffer: { type: 'uniform' } }],
    });
    rasterPipe = makeRenderPipe({
      layout: device.createPipelineLayout({ bindGroupLayouts: [frameOnlyLayout, rasterLayout] }),
      vertex: { module: rMod, entryPoint: usePrimIndex ? 'vs_visbuf_prim' : 'vs_visbuf_raster' },
      fragment: { module: rMod, entryPoint: usePrimIndex ? 'fs_visbuf_prim' : 'fs_visbuf_raster', targets: [{ format: VISBUF_FORMAT }] },
      primitive: { topology: 'triangle-list', cullMode },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
    });
    if (frameLayout) {
      resLayout = device.createPipelineLayout({ bindGroupLayouts: [frameLayout, resolveLayout] });
    }
  }

  // Lazy pipeline builders keep cold boot & direct-swapchain paths lean (only compile what's actually used!)
  const getClassifyPipe = () => {
    if (!classifyPipe && typeof device.createShaderModule === 'function') {
      const cMod = device.createShaderModule({ code: VISBUF_CLASSIFY_WGSL });
      classifyPipe = makeRenderPipe({
        layout: device.createPipelineLayout({ bindGroupLayouts: [classifyLayout] }),
        vertex: { module: cMod, entryPoint: 'vs_visbuf_fsq' },
        fragment: { module: cMod, entryPoint: 'fs_visbuf_classify', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
      });
    }
    return classifyPipe;
  };
  const injectVisGbufWgsl = (code, useMrt) => {
    if (!code || !code.includes('fn shadePbrSurfaceEx(')) return code;
    const decl = `var<private> g4_gb0:vec4f=vec4f(0.0);var<private> g4_gb1:vec4f=vec4f(0.0);
fn g4OctEnc(nIn:vec3f)->vec2f{let n=safeNormalize(nIn,vec3f(0.0,1.0,0.0));let p=n.xy*(1.0/max(abs(n.x)+abs(n.y)+abs(n.z),1e-6));let f=select(p,(vec2f(1.0)-abs(p.yx))*vec2f(select(-1.0,1.0,p.x>=0.0),select(-1.0,1.0,p.y>=0.0)),n.z<0.0);return clamp(f*0.5+0.5,vec2f(0.0),vec2f(1.0));}
${useMrt
      ? 'struct VisResolveMrtGbuf{@location(0)color:vec4f,@location(1)normal:vec4f,@location(2)motion:vec2f,@location(3)gb0:vec4f,@location(4)gb1:vec4f};'
      : 'struct VisResolveGbuf{@location(0)color:vec4f,@location(1)gb0:vec4f,@location(2)gb1:vec4f};'}`;
    let out = code
      .replace('fn shadePbrSurfaceEx(', `${decl}\nfn shadePbrSurfaceEx(`)
      .replace(
        'let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
        'g4_gb0=vec4f(0.0);g4_gb1=vec4f(0.0);let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
      )
      .replace(
        'return vec4f(max(rd,vec3f(0.0)),select(indShare,floor(indShare*15.0+0.5)*2.0+sW,u_frame.postParams.x>0.001));}',
        'g4_gb0=vec4f(clamp(al,vec3f(0.0),vec3f(1.0)),clamp(mt,0.0,1.0));g4_gb1=vec4f(g4OctEnc(N),clamp(rg,0.03,0.98),1.0);return vec4f(max(rd,vec3f(0.0)),select(indShare,floor(indShare*15.0+0.5)*2.0+sW,u_frame.postParams.x>0.001));}',
      );
    if (useMrt) {
      out = out
        .replace('@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> VisResolveMrt {', '@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> VisResolveMrtGbuf {\n  g4_gb0 = vec4f(0.0); g4_gb1 = vec4f(0.0);')
        .replace('return VisResolveMrt(outCol, vec4f(N * 0.5 + 0.5, 1.0), mv);', 'return VisResolveMrtGbuf(outCol, vec4f(N * 0.5 + 0.5, 1.0), mv, g4_gb0, g4_gb1);');
    } else {
      out = out
        .replace('@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {', '@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> VisResolveGbuf {\n  g4_gb0 = vec4f(0.0); g4_gb1 = vec4f(0.0);')
        .replace('return outCol;', 'return VisResolveGbuf(outCol, g4_gb0, g4_gb1);');
    }
    return out;
  };
  const hdrResolvePipes = new Map();
  // depthMode: 0 = no depth attachment, 1 = depth-equal binned material key, 2 = read-only reversed-Z sky Early-Z rejection (0.0 < depth_buf)
  const getHdrResolvePipe = (useMrt, depthMode, useGbuf = false) => {
    if (!resLayout) return null;
    const { bits, constants, hasLightmap } = directConstants();
    syncDdgiModuleCache(hasLightmap);
    const key = `${useMrt ? 1 : 0}:${depthMode}:${useGbuf ? 1 : 0}:${bits}:${cachedDecalsActive ? 1 : 0}`;
    let p = hdrResolvePipes.get(key);
    if (!p) {
      const ds = depthMode === 1
        ? { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' }
        : depthMode === 2
          ? { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' }
          : null;
      const mod = useGbuf
        ? (useMrt
          ? (resMrtGbMod ??= makeResolveMod(injectVisGbufWgsl(resolveMrtCode, true)))
          : (resColGbMod ??= makeResolveMod(injectVisGbufWgsl(resolveColorCode, false))))
        : (useMrt
          ? (resMrtMod ??= makeResolveMod(resolveMrtCode))
          : (resColMod ??= makeResolveMod(resolveColorCode)));
      const baseTargets = useMrt
        ? [{ format: 'rgba16float' }, { format: VISBUF_NORMAL_FORMAT }, { format: VISBUF_MOTION_FORMAT }]
        : [{ format: 'rgba16float' }];
      const targets = useGbuf ? [...baseTargets, { format: 'rgba8unorm' }, { format: 'rgb10a2unorm' }] : baseTargets;
      const stageConsts = filterStageConstants(mod, 'fs_visbuf_resolve', constants);
      p = makeRenderPipe({
        layout: activeResLayout(),
        vertex: { module: mod, entryPoint: 'vs_visbuf_resolve' },
        fragment: { module: mod, entryPoint: 'fs_visbuf_resolve', targets, ...(stageConsts ? { constants: stageConsts } : {}) },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        ...(ds ? { depthStencil: ds } : {}),
      });
      hdrResolvePipes.set(key, p);
    }
    return p;
  };
  const directConstants = () => {
    const env = renderer?.environment, mt = getDrawParams()?.matTraits, isStudio = env ? env.preset === 'studio' : true, hasSky = env ? !isStudio : true;
    const lc = renderer?.lightCount ?? 0, bits = traitBits({
      STUDIO: isStudio, SKY: hasSky, BOXES: env ? isStudio && Boolean(env.softboxes?.some((b) => b.intensity > 0.001)) : true,
      HDRI: env ? Boolean(env.hdri) : true, CLOUDS: env ? hasSky && (env.cloudCoverage ?? 0) > 0.01 : true, FOG: env ? (env.fogDensity ?? 0) > 1e-6 : true,
      SHADOW: (renderer?.shadowsEnabled ?? true) && (env ? (env.shadowStrength ?? 0) > 0.001 : true),
      LAMPS: lc > 0, MANY_LAMPS: lc > 8, LAMP_SHADOWS: (renderer?.localShadowCount ?? 0) > 0,
      PICTURES: mt ? Boolean(mt.hasPictures) : true, COAT: mt ? Boolean(mt.hasCoat) : true, ANISO: mt ? Boolean(mt.hasAniso) : true,
      SSS: mt ? Boolean(mt.hasSss) : true, TRIPLANAR: Boolean(mt?.hasTriplanar), KHR_EXT: Boolean(mt?.hasKhrExt), VIEWS: Boolean(renderer?.aovMode),
      DDGI: Boolean(renderer?.ddgiEnabled), CLIP: Boolean(renderer?.hasClipPlanes), LIGHTMAP: Boolean(mt?.hasLightmap),
    });
    return { bits, constants: traitConstants(bits), hasLightmap: Boolean(mt?.hasLightmap) };
  };
  const getDirectPipe = (format, drawSky) => {
    if (!resLayout) return null;
    const { bits, constants, hasLightmap } = directConstants();
    syncDdgiModuleCache(hasLightmap);
    const key = `${format}:${drawSky ? 1 : 0}:${bits}:${cachedDecalsActive ? 1 : 0}`;
    let p = directPipes.get(key);
    if (!p) {
      const mod = drawSky
        ? (resDirectSkyMod ??= makeResolveMod(resolveDirectSkyCode))
        : (resDirectMod ??= makeResolveMod(resolveDirectCode));
      const stageConsts = filterStageConstants(mod, 'fs_visbuf_resolve', constants);
      p = makeRenderPipe({
        layout: activeResLayout(),
        vertex: { module: mod, entryPoint: 'vs_visbuf_resolve' },
        fragment: { module: mod, entryPoint: 'fs_visbuf_resolve', targets: [{ format }], ...(stageConsts ? { constants: stageConsts } : {}) },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
      directPipes.set(key, p);
    }
    return p;
  };

  // Only allocate/write MRT normal+motion targets when HDR targets actually request them (TAA/SSAO/SSGI/SSR).
  // Never force `requestMotionVectors(true)` on the renderer, which would disable zero-HDR Direct-to-Swapchain!
  const needsMrtAux = (targets = null) => {
    if (targets?.isDirectSwapchain) return false;
    return Boolean(targets?.normalTexture || targets?.motionTexture || targets?.normalView || targets?.motionView);
  };
  // Standard PBR resolves ALL materials in ONE unified fullscreen pass (zero classifyPipe, zero matDepthTex!).
  // Depth-equal multi-pass binning is reserved strictly for custom multi-material `defineMaterial()` WGSL shaders.
  const needsBinnedResolve = (mats) => Boolean(fieldWgsl) && mats.length > 1;

  let cachedRBg = null, cachedRBgPass2 = null, cachedRKey = null;
  let cachedCBg = null, cachedCKey = null;
  let cachedResBg = null, cachedResKey = null;
  let lastActiveVisList = null;
  let lastUniKey = '';
  const resetBindGroupCache = () => {
    cachedRBg = cachedRBgPass2 = cachedRKey = cachedCBg = cachedCKey = cachedResBg = cachedResKey = null;
    lastUniKey = '';
  };

  function ensureTargets(w, h, wantMrt = false, wantMatDepth = false, wantVisDepth = false) {
    const tw = Math.max(1, w | 0), th = Math.max(1, h | 0);
    const R = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    if (tw !== width || th !== height || !visTex) {
      visTex?.destroy?.();
      visDepthTex?.destroy?.();
      matDepthTex?.destroy?.();
      normalTex?.destroy?.();
      motionTex?.destroy?.();
      visTex = visDepthTex = matDepthTex = normalTex = motionTex = null;
      visView = visDepthView = matDepthView = normalView = motionView = null;
      width = tw; height = th;
      visTex = device.createTexture({ size: [tw, th, 1], format: VISBUF_FORMAT, usage: R });
      visView = visTex.createView();
      swRasterizer?.resize?.(tw, th);
      resetBindGroupCache();
    }
    if (wantVisDepth && !visDepthTex) {
      visDepthTex = device.createTexture({ size: [tw, th, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      visDepthView = visDepthTex.createView();
    }
    if (wantMatDepth && !matDepthTex) {
      matDepthTex = device.createTexture({ size: [tw, th, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
      matDepthView = matDepthTex.createView();
    }
    if (wantMrt && !normalTex) {
      normalTex = device.createTexture({ size: [tw, th, 1], format: VISBUF_NORMAL_FORMAT, usage: R });
      normalView = normalTex.createView();
      motionTex = device.createTexture({ size: [tw, th, 1], format: VISBUF_MOTION_FORMAT, usage: R });
      motionView = motionTex.createView();
    }
  }

  function writeVisUniformSlots(res, bins) {
    const p = getDrawParams();
    const n = Math.min(Math.max(1, bins.length), MAX_VIS_BINS);
    const key = `${res.qVertWordOff}:${res.mVertWordOff}:${res.mTriWordOff}:${res.descWordOff}:${res.instWordOff}:${res.prevInstWordOff}:${res.infoWordOff}:${res.matWordOff}:${width}x${height}:${p.vizMode}:${p.useOwnMat ? 1 : 0}:${p.hasOwnTex ? 1 : 0}:${p.ownMatCount ?? 0}:${n}:${bins.slice(0, n).join(',')}`;
    if (key === lastUniKey) return;
    lastUniKey = key;
    for (let i = 0; i < n; i++) {
      const o = i * 64;
      uniformU32[o] = res.qVertWordOff;
      uniformU32[o + 1] = res.mVertWordOff;
      uniformU32[o + 2] = res.mTriWordOff;
      uniformU32[o + 3] = res.descWordOff;
      uniformU32[o + 4] = res.instWordOff;
      uniformU32[o + 5] = res.prevInstWordOff;
      uniformU32[o + 6] = res.infoWordOff;
      uniformU32[o + 7] = res.matWordOff;
      uniformF32[o + 8] = width;
      uniformF32[o + 9] = height;
      uniformF32[o + 10] = 1 / Math.max(1, width);
      uniformF32[o + 11] = 1 / Math.max(1, height);
      uniformU32[o + 12] = p.vizMode >>> 0;
      uniformU32[o + 13] = p.useOwnMat ? 1 : 0;
      uniformU32[o + 14] = p.hasOwnTex ? 1 : 0;
      uniformU32[o + 15] = (bins[i] ?? 0) >>> 0;
      uniformU32[o + 16] = 0; uniformU32[o + 17] = (p.ownMatCount ?? 0) >>> 0; uniformU32[o + 18] = 0; uniformU32[o + 19] = 0;
    }
    queue.writeBuffer(uniformBuf, 0, uniformU32, 0, n * 64);
    // Mirror slot 0 into Pass-2 raster slot (pass2Base.x overwritten via GPU copyBufferToBuffer(drawIndirect, 4)!)
    uniformU32.copyWithin(PASS2_SLOT * 64, 0, 20);
    queue.writeBuffer(uniformBuf, PASS2_SLOT * 256, uniformU32, PASS2_SLOT * 64, 20);
  }

  // Do not force motion-vector / resolved-depth allocations on renderer: renderer enables them on-demand
  // when TAA/SSAO/SSGI/SSR or Hi-Z requests them, keeping VisBuffer eligible for Direct-to-Swapchain!
  const setRendererRequests = () => {};

  const renderVisBuffer = (encoder, ctx = {}) => {
    if (!active || disposed) return false;
    const targets = ctx.targets ?? renderer?.getFrameGraphTargets?.() ?? ctx;
    const tw = targets.width ?? renderer?.width ?? 1280;
    const th = targets.height ?? renderer?.height ?? 720;
    const useSceneDepth = okSceneDepth(targets);
    const mats = getMaterialBins();
    const wantMrt = needsMrtAux(targets);
    const wantOwnMrt = wantMrt && (!targets?.normalTexture || !targets?.motionTexture);
    const wantBinned = needsBinnedResolve(mats);
    ensureTargets(tw, th, wantOwnMrt, wantBinned, !useSceneDepth);
    const res = getResources();
    if (!res?.geomSlab || !res?.dynSlab || !res?.visList || !res?.drawIndirect) return false;
    // Tag slot 0 with 0xffffffffu when non-binned so vs_visbuf_resolve emits z=0.0 for reversed-Z Early-Z sky rejection!
    writeVisUniformSlots(res, wantBinned ? mats : [0xffffffff]);

    const rasterDepthView = useSceneDepth ? targets.depthView : visDepthView;
    const clearDepth = Boolean(!useSceneDepth || targets.clearDepthFirst || ctx.clearDepth);
    const frameBuf = targets.frameUniformBuffer ?? ctx.frameUniformBuffer ?? renderer?.getFrameBuffer?.();
    const maxVisClusters = res.maxVisClusters ?? (res.visList?.size ? (res.visList.size >>> 3) : 65536);

    // Hybrid SW+HW split: partition sub-threshold micro-clusters downward into SW tail of splitVisList!
    let activeVisList = res.visList;
    let activeDrawIndirect = res.drawIndirect;
    let didSplit = false;
    if (swRasterizer && rasterDepthView && frameBuf && !(ctx.swClusterCount > 0)) {
      const split = swRasterizer.encodeSplitPass(encoder, {
        frameBuffer: frameBuf,
        geomSlabBuffer: res.geomSlab,
        dynSlabBuffer: res.dynSlab,
        srcVisListBuffer: res.visList,
        srcDrawIndirectBuffer: res.drawIndirect,
        width: tw,
        height: th,
        geomOff: [res.qVertWordOff, res.mVertWordOff, res.mTriWordOff, res.descWordOff],
        dynOff: [res.instWordOff, res.prevInstWordOff, res.infoWordOff, maxVisClusters],
        maxVisClusters,
        maxInputClusters: res.maxInputClusters ?? maxVisClusters,
      });
      if (split) {
        activeVisList = split.visListBuffer;
        activeDrawIndirect = split.hwDrawIndirectBuffer;
        didSplit = true;
      }
    }
    lastActiveVisList = activeVisList;

    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: visView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      ...(rasterDepthView ? {
        depthStencilAttachment: {
          view: rasterDepthView,
          depthLoadOp: clearDepth ? 'clear' : 'load',
          depthStoreOp: 'store',
          depthClearValue: 0,
        },
      } : {}),
    });
    if (rasterPipe) pass.setPipeline?.(rasterPipe);
    if (!cachedRBg || cachedRKey[0] !== res.geomSlab || cachedRKey[1] !== res.dynSlab || cachedRKey[2] !== activeVisList) {
      cachedRKey = [res.geomSlab, res.dynSlab, activeVisList];
      const mkRBg = (off) => device.createBindGroup({
        layout: rasterLayout,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf, offset: off, size: VIS_UNI_BYTES } },
          { binding: 1, resource: { buffer: res.geomSlab } },
          { binding: 2, resource: { buffer: res.dynSlab } },
          { binding: 3, resource: { buffer: activeVisList } },
        ],
      });
      cachedRBg = mkRBg(0);
      cachedRBgPass2 = mkRBg(PASS2_SLOT * 256);
    }
    const frameBg = targets.mainSceneBindGroup ?? ctx.mainSceneBindGroup ?? ctx.frameBindGroup;
    if (frameBg) pass.setBindGroup?.(0, frameBg);
    pass.setBindGroup?.(1, cachedRBg);
    pass.drawIndirect?.(activeDrawIndirect, 0);
    pass.end?.();

    // Hybrid SW micro-triangle compute rasterizer + 16x16 tile merge for Pass 1 (before Pass-2 HZB!)
    const runSwMerge = (indirectSw) => {
      swRasterizer.encodePasses(encoder, {
        frameBuffer: frameBuf,
        geomSlabBuffer: res.geomSlab,
        dynSlabBuffer: res.dynSlab,
        visListBuffer: activeVisList,
        visTexView: visView,
        visDepthTexView: rasterDepthView,
        width: tw,
        height: th,
        geomOff: [res.qVertWordOff, res.mVertWordOff, res.mTriWordOff, res.descWordOff],
        dynOff: [res.instWordOff, res.prevInstWordOff, res.infoWordOff, maxVisClusters],
        maxVisClusters,
        swClusterCount: ctx.swClusterCount | 0,
        indirectDepthDispatch: indirectSw,
      });
    };
    const didSwPass1 = Boolean(swRasterizer && rasterDepthView && frameBuf && (didSplit || ctx.swClusterCount > 0 || ctx.indirectSwDispatch));
    if (didSwPass1) runSwMerge(Boolean(didSplit || ctx.indirectSwDispatch));

    // True Two-Pass Hi-Z: Pass-1 visible clusters (HW + SW when split) just wrote rasterDepthView ->
    // rebuild HZB -> run Pass-2 cull -> rasterize rescued clusters (both HW and SW when split)!
    if (rasterDepthView && typeof onAfterPass1Depth === 'function' && onAfterPass1Depth(encoder, rasterDepthView, tw, th)) {
      let pass2DrawBuf = res.drawIndirect;
      let pass2DrawOff = 16;
      let didSplitP2 = false;
      if (didSplit && swRasterizer && frameBuf) {
        const split2 = swRasterizer.encodeSplitPass(encoder, {
          pass2: true,
          frameBuffer: frameBuf,
          geomSlabBuffer: res.geomSlab,
          dynSlabBuffer: res.dynSlab,
          srcVisListBuffer: res.visList,
          srcDrawIndirectBuffer: res.drawIndirect,
          pass2BaseUniformBuffer: uniformBuf,
          pass2BaseUniformOffset: PASS2_SLOT * 256 + 64,
          width: tw,
          height: th,
          geomOff: [res.qVertWordOff, res.mVertWordOff, res.mTriWordOff, res.descWordOff],
          dynOff: [res.instWordOff, res.prevInstWordOff, res.infoWordOff, maxVisClusters],
          maxVisClusters,
          maxInputClusters: res.maxInputClusters ?? maxVisClusters,
        });
        if (split2) {
          pass2DrawBuf = split2.hwDrawIndirectBuffer;
          pass2DrawOff = 0;
          didSplitP2 = true;
        }
      } else {
        encoder.copyBufferToBuffer?.(res.drawIndirect, 4, uniformBuf, PASS2_SLOT * 256 + 64, 4);
      }
      const pass2 = encoder.beginRenderPass({
        colorAttachments: [{ view: visView, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: rasterDepthView, depthLoadOp: 'load', depthStoreOp: 'store' },
      });
      if (rasterPipe) pass2.setPipeline?.(rasterPipe);
      if (frameBg) pass2.setBindGroup?.(0, frameBg);
      pass2.setBindGroup?.(1, cachedRBgPass2);
      pass2.drawIndirect?.(pass2DrawBuf, pass2DrawOff);
      pass2.end?.();
      if (didSplitP2) runSwMerge(true);
    }
    return true;
  };

  const resolveShading = (encoder, ctx = {}) => {
    if (!active || disposed || !visView) return false;
    const targets = ctx.targets ?? renderer?.getFrameGraphTargets?.() ?? ctx;
    const res = getResources();
    if (!res?.geomSlab || !res?.dynSlab || !res?.visList) return false;
    const mats = getMaterialBins();
    if (!mats.length) return false;

    const colorView = targets.isDirectSwapchain ? (targets.swapView ?? targets.colorView ?? ctx.colorView) : (targets.colorView ?? ctx.colorView);
    if (!colorView) return true;

    const resolveVisList = lastActiveVisList ?? res.visList;
    if (!cachedResBg || cachedResKey[0] !== visView || cachedResKey[1] !== res.geomSlab || cachedResKey[2] !== res.dynSlab || cachedResKey[3] !== resolveVisList || cachedResKey[4] !== res.ownAlbedoView || cachedResKey[5] !== res.ownNormalView || cachedResKey[6] !== res.ownOrmView) {
      cachedResKey = [visView, res.geomSlab, res.dynSlab, resolveVisList, res.ownAlbedoView, res.ownNormalView, res.ownOrmView];
      cachedResBg = device.createBindGroup({
        layout: resolveLayout,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: VIS_UNI_BYTES } },
          { binding: 1, resource: { buffer: res.geomSlab } },
          { binding: 2, resource: { buffer: res.dynSlab } },
          { binding: 3, resource: { buffer: resolveVisList } },
          { binding: 4, resource: visView },
          { binding: 5, resource: res.ownAlbedoView },
          { binding: 6, resource: res.ownNormalView },
          { binding: 7, resource: res.ownOrmView },
        ],
      });
    }
    const mainBg = targets.mainSceneBindGroup ?? ctx.mainSceneBindGroup ?? renderer?.getMainSceneBindGroup?.();

    // Direct-to-Swapchain fast path (#102 contract): single pass into swapView with inline tonemap (+ inline sky when clearDepthFirst!)
    // Eliminates HDR rgba16float targets (~28 MB VRAM), composite pass, and classify pass -> 3 GPU passes total!
    if (targets.isDirectSwapchain) {
      const swapFmt = targets.swapFormat ?? 'bgra8unorm';
      const drawSky = Boolean(targets.clearDepthFirst) && !fieldWgsl;
      const rPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: colorView,
          loadOp: drawSky ? 'clear' : 'load',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      const pipe = getDirectPipe(swapFmt, drawSky);
      if (pipe) rPass.setPipeline?.(pipe);
      if (mainBg) rPass.setBindGroup?.(0, mainBg);
      rPass.setBindGroup?.(1, cachedResBg, [0]);
      if (cachedDecalsActive && cachedDecalState) {
        if (cachedDecalState.emptyBg) rPass.setBindGroup?.(2, cachedDecalState.emptyBg);
        rPass.setBindGroup?.(3, cachedDecalState.group3Bg);
      }
      rPass.draw?.(3, 1, 0, 0);
      rPass.end?.();
      return true;
    }

    const wantMrt = needsMrtAux(targets);
    const outNormal = wantMrt ? (targets.normalView ?? normalView) : null;
    const outMotion = wantMrt ? (targets.motionView ?? motionView) : null;
    const useMrt = Boolean(outNormal) && Boolean(outMotion);
    const gb0View = targets.gbufAlbedoMetalView ?? null;
    const gb1View = targets.gbufNormalRoughView ?? null;
    const useGbuf = Boolean(gb0View && gb1View);
    const binned = needsBinnedResolve(mats);
    if (binned && !matDepthView) ensureTargets(width, height, wantMrt, true, false);

    const mkAtt = (clearAux) => {
      const base = useMrt
        ? [{ view: colorView, loadOp: 'load', storeOp: 'store' }, { view: outNormal, loadOp: clearAux ? 'clear' : 'load', storeOp: 'store', clearValue: { r: 0.5, g: 0.5, b: 1, a: 1 } }, { view: outMotion, loadOp: clearAux ? 'clear' : 'load', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }]
        : [{ view: colorView, loadOp: 'load', storeOp: 'store' }];
      return useGbuf ? [...base, { view: gb0View, loadOp: 'load', storeOp: 'store' }, { view: gb1View, loadOp: 'load', storeOp: 'store' }] : base;
    };
    // Unified single-pass standard-PBR resolve: handles 1..N standard PBR materials in ONE pass (ZERO classifyPipe / matDepthTex!)
    // Uses read-only scene depthView with depthCompare:'less' against z=0.0 to hardware Early-Z reject 100% of empty sky pixels!
    if (!binned) {
      const skyDepthView = okSceneDepth(targets) ? targets.depthView : null;
      const rPass = encoder.beginRenderPass({ colorAttachments: mkAtt(true), ...(skyDepthView ? { depthStencilAttachment: { view: skyDepthView, depthReadOnly: true } } : {}) });
      const pipe = getHdrResolvePipe(useMrt, skyDepthView ? 2 : 0, useGbuf);
      if (pipe) rPass.setPipeline?.(pipe);
      if (mainBg) rPass.setBindGroup?.(0, mainBg);
      rPass.setBindGroup?.(1, cachedResBg, [0]);
      if (cachedDecalsActive && cachedDecalState) {
        if (cachedDecalState.emptyBg) rPass.setBindGroup?.(2, cachedDecalState.emptyBg);
        rPass.setBindGroup?.(3, cachedDecalState.group3Bg);
      }
      rPass.draw?.(3, 1, 0, 0);
      rPass.end?.();
      return true;
    }

    // Custom `defineMaterial()` multi-material path: 1. Material-ID classification pass -> per-pixel depth key
    const cPass = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: matDepthView, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 },
    });
    const cPipe = getClassifyPipe();
    if (cPipe) cPass.setPipeline?.(cPipe);
    if (!cachedCBg || cachedCKey[0] !== visView || cachedCKey[1] !== res.dynSlab || cachedCKey[2] !== resolveVisList) {
      cachedCKey = [visView, res.dynSlab, resolveVisList];
      cachedCBg = device.createBindGroup({
        layout: classifyLayout,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: VIS_UNI_BYTES } },
          { binding: 1, resource: { buffer: res.dynSlab } },
          { binding: 2, resource: { buffer: resolveVisList } },
          { binding: 3, resource: visView },
        ],
      });
    }
    cPass.setBindGroup?.(0, cachedCBg);
    cPass.draw?.(3, 1, 0, 0);
    cPass.end?.();

    // 2. Fragment Depth-Equal material-binned resolve pass (dynamic 256B uniform slot per bin!)
    const binCount = Math.min(mats.length, MAX_VIS_BINS);
    const pipe = getHdrResolvePipe(useMrt, 1, useGbuf);
    for (let m = 0; m < binCount; m++) {
      const rPass = encoder.beginRenderPass({ colorAttachments: mkAtt(m === 0), depthStencilAttachment: { view: matDepthView, depthLoadOp: 'load', depthStoreOp: 'store' } });
      if (pipe) rPass.setPipeline?.(pipe);
      if (mainBg) rPass.setBindGroup?.(0, mainBg);
      rPass.setBindGroup?.(1, cachedResBg, [m * 256]);
      if (cachedDecalsActive && cachedDecalState) {
        if (cachedDecalState.emptyBg) rPass.setBindGroup?.(2, cachedDecalState.emptyBg);
        rPass.setBindGroup?.(3, cachedDecalState.group3Bg);
      }
      rPass.draw?.(3, 1, 0, 0);
      rPass.end?.();
    }
    return true;
  };

  const destroy = () => {
    if (disposed) return;
    disposed = true;
    active = false;
    setRendererRequests(false);
    resetBindGroupCache();
    directPipes.clear();
    hdrResolvePipes.clear();
    swRasterizer?.dispose?.();
    swRasterizer = null;
    visTex?.destroy?.();
    visDepthTex?.destroy?.();
    matDepthTex?.destroy?.();
    normalTex?.destroy?.();
    motionTex?.destroy?.();
    uniformBuf?.destroy?.();
    visTex = visDepthTex = matDepthTex = normalTex = motionTex = null;
    visView = visDepthView = matDepthView = normalView = motionView = null;
  };

  const provider = {
    id,
    usePrimitiveIndex: usePrimIndex,
    supportsDirectSwapchain: true,
    resolveDrawsSky: !fieldWgsl,
    maxStorageBuffersPerStage: 8,
    get maxSampledTexturesPerStage() { return renderer?.ddgiEnabled ? 16 : 14; },
    get swRasterActive() { return Boolean(swRasterizer && !disposed); },
    get swPixelThresholdPx() { return swPixelThresholdPx; },
    getSwRasterizer() { return swRasterizer; },
    whenSwReady() { return swLoading ?? Promise.resolve(swRasterizer); },
    // WebGpuCinemaRenderer #45 & #102 VisBuffer Provider Contract (+ backward aliases)
    enabled() { return active && !disposed; },
    isActive() { return active && !disposed; },
    setActive(v) {
      active = Boolean(v);
      if (!disposed) setRendererRequests(active);
    },
    prepare(ctx = {}) {
      if (!active || disposed) return;
      const targets = ctx.targets ?? renderer?.getFrameGraphTargets?.() ?? ctx;
      const mats = getMaterialBins();
      const wantMrt = needsMrtAux(targets);
      const wantOwnMrt = wantMrt && (!targets?.normalTexture || !targets?.motionTexture);
      const wantBinned = needsBinnedResolve(mats);
      const useSceneDepth = okSceneDepth(targets);
      ensureTargets(targets.width ?? renderer?.width ?? 1280, targets.height ?? renderer?.height ?? 720, wantOwnMrt, wantBinned, !useSceneDepth);
      const res = getResources();
      if (res) writeVisUniformSlots(res, wantBinned ? mats : [mats[0] ?? 0]);
    },
    renderVisBuffer,
    rasterPass: renderVisBuffer,
    resolveShading,
    resolvePass: resolveShading,
    getVisBufferView() { return visView; },
    getDepthView() { return matDepthView ?? visDepthView ?? renderer?.getFrameGraphTargets?.()?.depthView ?? null; },
    getNormalView() { return normalView; },
    getMotionView() { return motionView; },
    getTargetDimensions() { return { width, height }; },
    destroy,
    dispose: destroy,
  };
  return provider;
}
