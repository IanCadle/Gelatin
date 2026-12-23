// @gelatin/engine/bake/lighting — Static Multi-Bounce Vertex Radiosity Baker (CPU + WebGPU Compute).
// Lazy-loaded only when `bakeLighting()` is called (0 KB cold-boot impact; 100% worker-safe static imports).
// Reuses `4.4`'s unified CWBVH ray scene (`sceneToBuffers` via dynamic import), outputs compact RGB9E5 + SkyVis16
// data unpacked into `0.4g` `vertexIrradiance` attributes (`attr.xyz = E_in`, `attr.w = -(1 + skyVis)`), supports
// separate switchable sun-bounce layers, surface-aware bilateral denoising, `region` AABB, `cloneSharedMeshes`,
// `onProgress`, `AbortSignal`, and strict baseline WebGPU 1.0 limits (<= 8 storage buffers, <= 16 sampled textures).

import {
  clamp,
  computeBounds,
  entryTransform,
  mat4,
  normalizeEnvironment,
  normalizeLight,
  normalizeMaterial,
  parseColorLinear,
  transformBounds,
  warnOnce,
} from '../core/index.mjs';
import {
  applyBakedLightingSync,
  applySurfaceMasksSync,
  BAKED_LIGHTING_FLAG_VERTEX_MASKS,
  cloneMeshForBake,
  computeSunLayerWeights,
  normalizeDir3,
  packRgb9e5,
  packSkyVis16,
  setBakedSunLayerSync,
} from './baked-light-codec.mjs';

const PI = Math.PI;
const INV_PI = 1 / Math.PI;
const TWO_PI = Math.PI * 2;
const MAX_GPU_SUN_LAYERS_PER_PASS = 8;
const MAX_GPU_STATIC_LIGHTS = 32;

/**
 * Explicit baseline WebGPU 1.0 compute-stage slot table for `BAKE_LIGHTING_WGSL`.
 * Uses 1 unified `read_write` `bakeWork` buffer alongside the 7 read-only CWBVH buffers = 8/8 storage buffers!
 */
export const BAKE_LIGHTING_SLOT_TABLE = /* @__PURE__ */ Object.freeze({
  storageBuffers: 8,   // G0 b0..6 CWBVH scene (7) + G1 b1 bakeWork read_write (1)
  sampledTextures: 2,  // G1 b2 sceneAlbedoTex + G1 b3 sceneExtAlbedoTex
  uniformBuffers: 2,   // G1 b0 u_bake + G1 b5 u_bakeLights
  storageTextures: 0,
  samplers: 1,         // G1 b4 sceneTexSampler
  bindGroups: 2,
  workgroupSize: Object.freeze([64, 1, 1]),
  workgroupBytes: 0,
});

/**
 * Validate WebGPU device limits required by `BAKE_LIGHTING_WGSL`.
 * Throws a clear, actionable Error naming every unmet limit.
 */
export function checkGpuBakeLimits(device) {
  if (!device || typeof device !== 'object') {
    throw new Error('bakeLighting(gpu): requires a valid GPUDevice (pass { device } or use backend: "cpu").');
  }
  const lim = device.limits ?? {};
  const checks = [
    ['maxStorageBuffersPerShaderStage', 8],
    ['maxSampledTexturesPerShaderStage', 2],
    ['maxUniformBuffersPerShaderStage', 2],
    ['maxComputeWorkgroupSizeX', 64],
    ['maxComputeInvocationsPerWorkgroup', 64],
  ];
  const failures = [];
  for (let i = 0; i < checks.length; i++) {
    const [key, req] = checks[i];
    const actual = lim[key];
    if (typeof actual === 'number' && actual < req) {
      failures.push(`${key}=${actual} (requires >= ${req})`);
    }
  }
  if (failures.length > 0) {
    throw new Error(
      `bakeLighting(gpu): GPUDevice limits below baseline WebGPU 1.0 requirement: ${failures.join(', ')}. Use backend: "cpu" on this device.`,
    );
  }
}

// ============================================================================
// Self-Contained Baseline WebGPU 1.0 Compute Baker WGSL (CWBVH + Multi-Bounce)
// Strictly <= 8 storage buffers, <= 2 sampled textures, <= 2 uniform buffers, 0 B LDS.
// Matches `src/gpu/scene-buffers.mjs` binary layouts 1:1 without static `src/gpu/` import.
// ============================================================================

export const BAKE_LIGHTING_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const TWO_PI: f32 = 6.28318530718;

struct SceneVertex {
  pos: vec3<f32>,
  u: f32,
  normal: vec3<f32>,
  v: f32,
  matId: u32,
  colorRG: u32,
  colorBA: u32,
  uv1Packed: u32,
};

struct SceneMaterial {
  baseColorRoughness: vec4<f32>,
  emissiveIntensity: vec4<f32>,
  metalIorTransOpacity: vec4<f32>,
  clearcoatFlags: vec4<f32>,
  texParams: vec4<f32>,
  uvTransform: vec4<f32>,
};

struct TlasInstance {
  invRow0: vec4<f32>,
  invRow1: vec4<f32>,
  invRow2: vec4<f32>,
  aabbMin: vec3<f32>,
  blasOffset: u32,
  aabbMax: vec3<f32>,
  materialId: u32,
  metaInfo: vec4<u32>,
};

struct TlasNode {
  aabbMin: vec3<f32>,
  leftChild: u32,
  aabbMax: vec3<f32>,
  rightChild: u32,
  parent: u32,
  count: u32,
  pad0: u32,
  pad1: u32,
};

struct CwbvhRayHit {
  hit: u32,
  t: f32,
  u: f32,
  v: f32,
  triIndex: u32,
  instanceIndex: u32,
  materialId: u32,
  pad0: u32,
};

struct CwbvhSurfaceEval {
  albedo: vec3<f32>,
  roughness: f32,
  emissive: vec3<f32>,
  metallic: f32,
  alpha: f32,
  matFlags: u32,
  uv: vec2<f32>,
};

struct BakeUniforms {
  counts: vec4<u32>,            // x=targetCount, y=instanceCount, z=sampleOffset, w=sampleBatch
  params: vec4<u32>,            // x=totalSamples, y=maxBounces, z=sunLayerCount, w=seed
  strideInfo: vec4<u32>,        // x=workStrideVec4, y=lightCount, z=envMode, w=sunOutOffset
  biasParams: vec4<f32>,        // x=rayBias, y=ambientIntensity, z=sunIntensity, w=0.0
  sunColor: vec4<f32>,          // rgb=sunColor, w=0.0
  skyZenith: vec4<f32>,         // rgb=skyZenith, w=0.0
  skyHorizon: vec4<f32>,        // rgb=skyHorizon, w=0.0
  groundColor: vec4<f32>,       // rgb=groundColor, w=0.0
  sunDirs: array<vec4<f32>, 8>, // xyz=unit sunDir toward sun
};

struct BakeLightGpu {
  posType: vec4<f32>,           // xyz=pos (or -dir for directional), w=type (0=point,1=spot,2=dir)
  colorRange: vec4<f32>,        // rgb=color*intensity, w=range
  dirCos: vec4<f32>,            // xyz=spotDir, w=outerCos (-2 for non-spot)
  extra: vec4<f32>,             // x=innerCos, y=radius, z=0, w=0
};

struct BakeLightsUniform {
  lights: array<BakeLightGpu, 32>,
};

@group(0) @binding(0) var<storage, read> vertices: array<SceneVertex>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> materials: array<SceneMaterial>;
@group(0) @binding(3) var<storage, read> blasNodes: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> blasTriIndices: array<u32>;
@group(0) @binding(5) var<storage, read> tlasNodes: array<TlasNode>;
@group(0) @binding(6) var<storage, read> tlasInstances: array<TlasInstance>;

@group(1) @binding(0) var<uniform> u_bake: BakeUniforms;
@group(1) @binding(1) var<storage, read_write> bakeWork: array<vec4<f32>>;
@group(1) @binding(2) var sceneAlbedoTex: texture_2d_array<f32>;
@group(1) @binding(3) var sceneExtAlbedoTex: texture_2d_array<f32>;
@group(1) @binding(4) var sceneTexSampler: sampler;
@group(1) @binding(5) var<uniform> u_bakeLights: BakeLightsUniform;

fn cwbvh_vertex_color(vx: SceneVertex) -> vec4<f32> {
  let rg = unpack2x16float(vx.colorRG);
  let ba = unpack2x16float(vx.colorBA);
  return vec4<f32>(rg.x, rg.y, ba.x, ba.y);
}

fn cwbvh_wrap_uv1(val: f32, mode: u32) -> f32 {
  if (mode == 1u) { return clamp(val, 0.0005, 0.9995); }
  if (mode == 2u) { return clamp(1.0 - abs(val - 2.0 * floor(val * 0.5) - 1.0), 0.0005, 0.9995); }
  return val;
}

fn cwbvh_mat_uv(uvIn: vec2<f32>, matRec: SceneMaterial) -> vec2<f32> {
  let texFlags = u32(round(max(matRec.texParams.w, 0.0)));
  var p = uvIn * matRec.uvTransform.zw;
  let rCos = matRec.texParams.y;
  let rSin = matRec.texParams.z;
  p = vec2<f32>(p.x * rCos + p.y * rSin, p.y * rCos - p.x * rSin) + matRec.uvTransform.xy;
  let uOut = cwbvh_wrap_uv1(p.x, texFlags & 3u);
  var vOut = cwbvh_wrap_uv1(p.y, (texFlags >> 2u) & 3u);
  if ((texFlags & 128u) != 0u) { vOut = 1.0 - vOut; }
  return vec2<f32>(uOut, vOut);
}

fn cwbvh_sample_albedo(uv0: vec2<f32>, uv1: vec2<f32>, matRec: SceneMaterial) -> vec4<f32> {
  let layerPlus1 = u32(round(max(matRec.texParams.x, 0.0)));
  if (layerPlus1 == 0u) { return vec4<f32>(1.0); }
  let texFlags = u32(round(max(matRec.texParams.w, 0.0)));
  let rawUv = select(uv0, uv1, (texFlags & 16u) != 0u);
  let tuv = cwbvh_mat_uv(rawUv, matRec);
  let lu = layerPlus1 - 1u;
  if ((texFlags & 32u) != 0u) {
    let maxL = max(textureNumLayers(sceneExtAlbedoTex), 1u) - 1u;
    return textureSampleLevel(sceneExtAlbedoTex, sceneTexSampler, tuv, min(lu, maxL), 0.0);
  }
  let maxL = max(textureNumLayers(sceneAlbedoTex), 1u) - 1u;
  return textureSampleLevel(sceneAlbedoTex, sceneTexSampler, tuv, min(lu, maxL), 0.0);
}

fn cwbvh_instance_tint(inst: TlasInstance) -> vec3<f32> {
  if ((inst.metaInfo.y & 16u) == 0u) { return vec3<f32>(1.0); }
  let rg = unpack2x16float(inst.metaInfo.z);
  let ba = unpack2x16float(inst.metaInfo.w);
  return max(vec3<f32>(rg.x, rg.y, ba.x), vec3<f32>(0.0));
}

fn cwbvh_eval_hit_surface(hit: CwbvhRayHit) -> CwbvhSurfaceEval {
  let i0 = indices[hit.triIndex * 3u];
  let i1 = indices[hit.triIndex * 3u + 1u];
  let i2 = indices[hit.triIndex * 3u + 2u];
  let vx0 = vertices[i0];
  let vx1 = vertices[i1];
  let vx2 = vertices[i2];
  let w0 = 1.0 - hit.u - hit.v;
  let uv0 = vec2<f32>(vx0.u * w0 + vx1.u * hit.u + vx2.u * hit.v, vx0.v * w0 + vx1.v * hit.u + vx2.v * hit.v);
  let uv1 = unpack2x16float(vx0.uv1Packed) * w0 + unpack2x16float(vx1.uv1Packed) * hit.u + unpack2x16float(vx2.uv1Packed) * hit.v;
  let vCol = cwbvh_vertex_color(vx0) * w0 + cwbvh_vertex_color(vx1) * hit.u + cwbvh_vertex_color(vx2) * hit.v;

  let matCount = max(arrayLength(&materials), 1u);
  let matRec = materials[min(hit.materialId, matCount - 1u)];
  let matFlags = u32(round(max(matRec.clearcoatFlags.w, 0.0)));
  let texRgba = cwbvh_sample_albedo(uv0, uv1, matRec);

  let instCount = max(arrayLength(&tlasInstances), 1u);
  let inst = tlasInstances[min(hit.instanceIndex, instCount - 1u)];
  let instTint = cwbvh_instance_tint(inst);

  let useBvl = (matFlags & 4u) != 0u;
  let vColMul = select(max(vCol.rgb, vec3<f32>(0.0)), vec3<f32>(1.0), useBvl);
  let albedo = max(matRec.baseColorRoughness.rgb * texRgba.rgb * vColMul * instTint, vec3<f32>(0.0));
  let rough = max(0.04, matRec.baseColorRoughness.w);
  let metallic = clamp(matRec.metalIorTransOpacity.x, 0.0, 1.0);
  var emissive = matRec.emissiveIntensity.rgb * matRec.emissiveIntensity.w;
  if (useBvl) {
    emissive = emissive + albedo * (1.0 - metallic) * max(vCol.rgb, vec3<f32>(0.0)) * INV_PI;
  }
  let alpha = clamp(texRgba.a * matRec.metalIorTransOpacity.w * vCol.a, 0.0, 1.0);
  return CwbvhSurfaceEval(albedo, rough, emissive, metallic, alpha, matFlags, uv0);
}

fn cwbvh_safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
  let eps = 1e-20;
  let ix = select(select(1e20, -1e20, d.x < 0.0), 1.0 / d.x, abs(d.x) > eps);
  let iy = select(select(1e20, -1e20, d.y < 0.0), 1.0 / d.y, abs(d.y) > eps);
  let iz = select(select(1e20, -1e20, d.z < 0.0), 1.0 / d.z, abs(d.z) > eps);
  return vec3<f32>(ix, iy, iz);
}

fn cwbvh_byte_at(w0: u32, w1: u32, slot: u32) -> u32 {
  let w = select(w1, w0, slot < 4u);
  return (w >> ((slot & 3u) * 8u)) & 0xffu;
}

fn cwbvh_aabb_hit(origin: vec3<f32>, invDir: vec3<f32>, bMin: vec3<f32>, bMax: vec3<f32>, tMax: f32) -> vec2<f32> {
  let t0 = (bMin - origin) * invDir;
  let t1 = (bMax - origin) * invDir;
  let tNear = min(t0, t1);
  let tFar = max(t0, t1);
  let tmin = max(0.0, max(tNear.x, max(tNear.y, tNear.z)));
  let tmax = min(tMax, min(tFar.x, min(tFar.y, tFar.z)));
  return vec2<f32>(tmin, tmax);
}

fn cwbvh_get_path_k(pathLo: u32, pathHi: u32, lvl: u32) -> u32 {
  if (lvl < 10u) { return (pathLo >> (lvl * 3u)) & 7u; }
  return (pathHi >> ((lvl - 10u) * 3u)) & 7u;
}

fn cwbvh_set_path_k(pathLo: ptr<function, u32>, pathHi: ptr<function, u32>, lvl: u32, k: u32) {
  if (lvl < 10u) {
    let sh = lvl * 3u;
    *pathLo = (*pathLo & ~(7u << sh)) | ((k & 7u) << sh);
  } else if (lvl < 20u) {
    let sh = (lvl - 10u) * 3u;
    *pathHi = (*pathHi & ~(7u << sh)) | ((k & 7u) << sh);
  }
}

fn cwbvh_child_node(nodeIdx: u32, octSlot: u32) -> u32 {
  let b = nodeIdx * 5u;
  let w1 = blasNodes[b + 1u];
  let cMeta = cwbvh_byte_at(w1.z, w1.w, octSlot);
  return w1.x + ((cMeta & 0x1fu) - 24u);
}

fn cwbvh_trace_blas(
  origin: vec3<f32>,
  dir: vec3<f32>,
  tMaxIn: f32,
  rootNode: u32,
  matId: u32,
  anyHit: bool
) -> CwbvhRayHit {
  let invDir = cwbvh_safe_inv_dir(dir);
  let octMask = select(0u, 1u, dir.x < 0.0) | select(0u, 2u, dir.y < 0.0) | select(0u, 4u, dir.z < 0.0);
  let matCount = max(arrayLength(&materials), 1u);
  let matRec = materials[min(matId, matCount - 1u)];
  let matFlags = u32(round(max(matRec.clearcoatFlags.w, 0.0)));
  let cutThresh = matRec.clearcoatFlags.z;
  let isCutout = (matFlags & 8u) != 0u && cutThresh > 0.001;

  var bestT = tMaxIn;
  var bestTri = 0xffffffffu;
  var bestU = 0.0;
  var bestV = 0.0;

  var stackNode: array<u32, 6>;
  var stackInfo: array<u32, 6>;
  var ringHead: u32 = 0u;
  var ringLen: u32 = 0u;
  var pathLo: u32 = 0u;
  var pathHi: u32 = 0u;
  var pendingMask: u32 = 0u;

  var curNode = rootNode;
  var depth: u32 = 0u;
  var minK: u32 = 0u;

  for (var iter: u32 = 0u; iter < 1024u; iter = iter + 1u) {
    let b = curNode * 5u;
    let w0 = blasNodes[b];
    let w1 = blasNodes[b + 1u];
    let w2 = blasNodes[b + 2u];
    let w3 = blasNodes[b + 3u];
    let w4 = blasNodes[b + 4u];

    let pMin = vec3<f32>(bitcast<f32>(w0.x), bitcast<f32>(w0.y), bitcast<f32>(w0.z));
    let eIm = w0.w;
    let scale = vec3<f32>(
      bitcast<f32>((eIm & 0xffu) << 23u),
      bitcast<f32>(((eIm >> 8u) & 0xffu) << 23u),
      bitcast<f32>(((eIm >> 16u) & 0xffu) << 23u)
    );
    let childBase = w1.x;
    let triBase = w1.y;
    let m0 = w1.z;
    let m1 = w1.w;

    var hitMask: u32 = 0u;

    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      let o = k ^ octMask;
      let cMeta = cwbvh_byte_at(m0, m1, o);
      if (cMeta == 0u) { continue; }
      let isInternal = ((cMeta & 0xe0u) == 0x20u) && ((cMeta & 0x1fu) >= 24u);
      if (isInternal && k < minK) { continue; }
      if (!isInternal && minK > 0u) { continue; }

      let bMin = vec3<f32>(
        pMin.x + f32(cwbvh_byte_at(w2.x, w2.y, o)) * scale.x,
        pMin.y + f32(cwbvh_byte_at(w2.z, w2.w, o)) * scale.y,
        pMin.z + f32(cwbvh_byte_at(w3.x, w3.y, o)) * scale.z
      );
      let bMax = vec3<f32>(
        pMin.x + f32(cwbvh_byte_at(w3.z, w3.w, o)) * scale.x,
        pMin.y + f32(cwbvh_byte_at(w4.x, w4.y, o)) * scale.y,
        pMin.z + f32(cwbvh_byte_at(w4.z, w4.w, o)) * scale.z
      );
      let span = cwbvh_aabb_hit(origin, invDir, bMin, bMax, bestT);
      if (span.x > span.y) { continue; }

      if (isInternal) {
        hitMask = hitMask | (1u << k);
      } else {
        let unary = cMeta >> 5u;
        let tc = countOneBits(unary);
        let rel = cMeta & 0x1fu;
        for (var ti: u32 = 0u; ti < tc; ti = ti + 1u) {
          let tid = blasTriIndices[triBase + rel + ti];
          let vx0 = vertices[indices[tid * 3u]];
          let vx1 = vertices[indices[tid * 3u + 1u]];
          let vx2 = vertices[indices[tid * 3u + 2u]];
          let v0 = vx0.pos;
          let e1 = vx1.pos - v0;
          let e2 = vx2.pos - v0;
          let h = cross(dir, e2);
          let det = dot(e1, h);
          if (abs(det) < 1e-12) { continue; }
          let invDet = 1.0 / det;
          let s = origin - v0;
          let u = dot(s, h) * invDet;
          if (u < 0.0 || u > 1.0) { continue; }
          let q = cross(s, e1);
          let v = dot(dir, q) * invDet;
          if (v < 0.0 || u + v > 1.0) { continue; }
          let t = dot(e2, q) * invDet;
          if (t >= 1e-5 && t < bestT) {
            if (isCutout) {
              let w0c = 1.0 - u - v;
              let vAlpha = unpack2x16float(vx0.colorBA).y * w0c + unpack2x16float(vx1.colorBA).y * u + unpack2x16float(vx2.colorBA).y * v;
              var texA = 1.0;
              if (matRec.texParams.x >= 0.5) {
                let uv0 = vec2<f32>(vx0.u * w0c + vx1.u * u + vx2.u * v, vx0.v * w0c + vx1.v * u + vx2.v * v);
                let uv1 = unpack2x16float(vx0.uv1Packed) * w0c + unpack2x16float(vx1.uv1Packed) * u + unpack2x16float(vx2.uv1Packed) * v;
                texA = cwbvh_sample_albedo(uv0, uv1, matRec).a;
              }
              if (clamp(texA * matRec.metalIorTransOpacity.w * vAlpha, 0.0, 1.0) < cutThresh) {
                continue;
              }
            }
            bestT = t;
            bestTri = tid;
            bestU = u;
            bestV = v;
            if (anyHit) {
              return CwbvhRayHit(1u, bestT, bestU, bestV, bestTri, 0u, matId, 0u);
            }
          }
        }
      }
    }

    if (hitMask != 0u) {
      let nextK = firstTrailingBit(hitMask);
      let remMask = hitMask & ~(1u << nextK);
      cwbvh_set_path_k(&pathLo, &pathHi, depth, nextK);
      if (remMask != 0u) {
        if (depth < 20u) { pendingMask = pendingMask | (1u << depth); }
        let slot = (ringHead + ringLen) % 6u;
        stackNode[slot] = curNode;
        stackInfo[slot] = (remMask & 0xffu) | ((depth & 0xffu) << 8u);
        if (ringLen == 6u) { ringHead = (ringHead + 1u) % 6u; }
        else { ringLen = ringLen + 1u; }
      } else if (depth < 20u) {
        pendingMask = pendingMask & ~(1u << depth);
      }
      let nextSlot = nextK ^ octMask;
      let nextMeta = cwbvh_byte_at(m0, m1, nextSlot);
      curNode = childBase + ((nextMeta & 0x1fu) - 24u);
      depth = depth + 1u;
      minK = 0u;
    } else if (ringLen > 0u) {
      ringLen = ringLen - 1u;
      let slot = (ringHead + ringLen) % 6u;
      let popNode = stackNode[slot];
      let info = stackInfo[slot];
      let popMask = info & 0xffu;
      let popDepth = (info >> 8u) & 0xffu;
      if (popDepth < 19u) { pendingMask = pendingMask & ((1u << (popDepth + 1u)) - 1u); }
      let nextK = firstTrailingBit(popMask);
      let remMask = popMask & ~(1u << nextK);
      cwbvh_set_path_k(&pathLo, &pathHi, popDepth, nextK);
      if (remMask != 0u) {
        stackNode[slot] = popNode;
        stackInfo[slot] = (remMask & 0xffu) | ((popDepth & 0xffu) << 8u);
        ringLen = ringLen + 1u;
      } else if (popDepth < 20u) {
        pendingMask = pendingMask & ~(1u << popDepth);
      }
      curNode = cwbvh_child_node(popNode, nextK ^ octMask);
      depth = popDepth + 1u;
      minK = 0u;
    } else if (pendingMask != 0u) {
      let targetDepth = 31u - countLeadingZeros(pendingMask);
      var walkNode = rootNode;
      for (var lvl: u32 = 0u; lvl < targetDepth; lvl = lvl + 1u) {
        let pk = cwbvh_get_path_k(pathLo, pathHi, lvl);
        walkNode = cwbvh_child_node(walkNode, pk ^ octMask);
      }
      curNode = walkNode;
      depth = targetDepth;
      minK = cwbvh_get_path_k(pathLo, pathHi, targetDepth) + 1u;
      pendingMask = pendingMask & select(0u, (1u << targetDepth) - 1u, targetDepth > 0u);
    } else {
      break;
    }
  }

  return CwbvhRayHit(select(0u, 1u, bestTri != 0xffffffffu), bestT, bestU, bestV, bestTri, 0u, 0u, 0u);
}

fn tlas_trace_scene(
  origin: vec3<f32>,
  dir: vec3<f32>,
  tMaxIn: f32,
  instanceCount: u32,
  anyHit: bool
) -> CwbvhRayHit {
  var best = CwbvhRayHit(0u, tMaxIn, 0.0, 0.0, 0xffffffffu, 0xffffffffu, 0u, 0u);
  if (instanceCount == 0u) { return best; }
  let invDir = cwbvh_safe_inv_dir(dir);

  var stack: array<u32, 6>;
  var ringHead: u32 = 0u;
  var ringLen: u32 = 0u;
  var pathBits: u32 = 0u;
  var pendingBits: u32 = 0u;
  var cur: u32 = 0u;
  var level: u32 = 0u;

  for (var step: u32 = 0u; step < 512u; step = step + 1u) {
    let node = tlasNodes[cur];
    var advance = false;
    if (node.count > 0u) {
      let instIdx = node.leftChild;
      let inst = tlasInstances[instIdx];
      let span = cwbvh_aabb_hit(origin, invDir, inst.aabbMin, inst.aabbMax, best.t);
      if (span.x <= span.y) {
        let lo = vec3<f32>(
          dot(inst.invRow0, vec4<f32>(origin, 1.0)),
          dot(inst.invRow1, vec4<f32>(origin, 1.0)),
          dot(inst.invRow2, vec4<f32>(origin, 1.0))
        );
        let ld = vec3<f32>(
          dot(inst.invRow0.xyz, dir),
          dot(inst.invRow1.xyz, dir),
          dot(inst.invRow2.xyz, dir)
        );
        let h = cwbvh_trace_blas(lo, ld, best.t, inst.blasOffset, inst.materialId, anyHit);
        if (h.hit != 0u && h.t < best.t) {
          best = CwbvhRayHit(1u, h.t, h.u, h.v, h.triIndex, instIdx, inst.materialId, 0u);
          if (anyHit) { return best; }
        }
      }
      advance = true;
    } else {
      let cL = node.leftChild;
      let cR = node.rightChild;
      let nL = tlasNodes[cL];
      let nR = tlasNodes[cR];
      let hL = cwbvh_aabb_hit(origin, invDir, nL.aabbMin, nL.aabbMax, best.t);
      let hR = cwbvh_aabb_hit(origin, invDir, nR.aabbMin, nR.aabbMax, best.t);
      let hitL = hL.x <= hL.y;
      let hitR = hR.x <= hR.y;
      if (hitL && hitR) {
        let rightFirst = hR.x < hL.x;
        let nearChild = select(cL, cR, rightFirst);
        let farChild = select(cR, cL, rightFirst);
        if (level < 31u) {
          pathBits = select(pathBits & ~(1u << level), pathBits | (1u << level), rightFirst);
          pendingBits = pendingBits | (1u << level);
        }
        let slot = (ringHead + ringLen) % 6u;
        stack[slot] = (farChild & 0x00ffffffu) | ((level & 0xffu) << 24u);
        if (ringLen == 6u) { ringHead = (ringHead + 1u) % 6u; }
        else { ringLen = ringLen + 1u; }
        cur = nearChild;
        level = level + 1u;
      } else if (hitL) {
        if (level < 31u) {
          pathBits = pathBits & ~(1u << level);
          pendingBits = pendingBits & ~(1u << level);
        }
        cur = cL;
        level = level + 1u;
      } else if (hitR) {
        if (level < 31u) {
          pathBits = pathBits | (1u << level);
          pendingBits = pendingBits & ~(1u << level);
        }
        cur = cR;
        level = level + 1u;
      } else {
        advance = true;
      }
    }

    if (advance) {
      if (ringLen > 0u) {
        ringLen = ringLen - 1u;
        let slot = (ringHead + ringLen) % 6u;
        let packed = stack[slot];
        let popNode = packed & 0x00ffffffu;
        let popLvl = packed >> 24u;
        pathBits = pathBits ^ (1u << popLvl);
        pendingBits = pendingBits & select(0u, (1u << popLvl) - 1u, popLvl > 0u);
        cur = popNode;
        level = popLvl + 1u;
      } else if (pendingBits != 0u) {
        let targetLvl = 31u - countLeadingZeros(pendingBits);
        var walk: u32 = 0u;
        for (var l: u32 = 0u; l < targetLvl; l = l + 1u) {
          let wn = tlasNodes[walk];
          let goRight = ((pathBits >> l) & 1u) != 0u;
          walk = select(wn.leftChild, wn.rightChild, goRight);
        }
        pathBits = pathBits ^ (1u << targetLvl);
        pendingBits = pendingBits & select(0u, (1u << targetLvl) - 1u, targetLvl > 0u);
        let takeRight = ((pathBits >> targetLvl) & 1u) != 0u;
        cur = select(tlasNodes[walk].leftChild, tlasNodes[walk].rightChild, takeRight);
        level = targetLvl + 1u;
      } else {
        break;
      }
    }
  }
  return best;
}

fn pcg_next(state: ptr<function, u32>) -> f32 {
  let old = *state;
  *state = old * 747796405u + 2891336453u;
  let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
  let res = (word >> 22u) ^ word;
  return f32(res) * (1.0 / 4294967296.0);
}

fn bake_safe_norm(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
  let d = dot(v, v);
  return select(fb, v * inverseSqrt(d), d > 1e-24);
}

fn bake_cosine_hemi(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
  let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
  let t = bake_safe_norm(cross(up, n), vec3<f32>(1.0, 0.0, 0.0));
  let b = cross(n, t);
  let r = sqrt(clamp(u1, 0.0, 1.0));
  let phi = TWO_PI * u2;
  let z = sqrt(max(0.0, 1.0 - clamp(u1, 0.0, 1.0)));
  return bake_safe_norm(t * (r * cos(phi)) + b * (r * sin(phi)) + n * z, n);
}

fn bake_hit_outward_normal(hit: CwbvhRayHit) -> vec3<f32> {
  let i0 = indices[hit.triIndex * 3u];
  let i1 = indices[hit.triIndex * 3u + 1u];
  let i2 = indices[hit.triIndex * 3u + 2u];
  let w0 = 1.0 - hit.u - hit.v;
  let ln = vertices[i0].normal * w0 + vertices[i1].normal * hit.u + vertices[i2].normal * hit.v;
  let inst = tlasInstances[min(hit.instanceIndex, max(arrayLength(&tlasInstances), 1u) - 1u)];
  return bake_safe_norm(inst.invRow0.xyz * ln.x + inst.invRow1.xyz * ln.y + inst.invRow2.xyz * ln.z, vec3<f32>(0.0, 1.0, 0.0));
}

fn bake_hit_world_normal(hit: CwbvhRayHit, rayDir: vec3<f32>) -> vec3<f32> {
  var wn = bake_hit_outward_normal(hit);
  if (dot(wn, rayDir) > 0.0) { wn = -wn; }
  return wn;
}

fn bake_eval_sky(d: vec3<f32>) -> vec3<f32> {
  let amb = max(u_bake.biasParams.y, 0.05);
  if (u_bake.strideInfo.z == 5u) {
    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3<f32>(0.07, 0.08, 0.10), vec3<f32>(0.28, 0.30, 0.34), up) * amb;
  }
  let h = 1.0 - clamp(d.y, 0.0, 1.0);
  let h2 = h * h;
  var sk = mix(u_bake.skyZenith.rgb, u_bake.skyHorizon.rgb, h2 * h * (0.76 + 0.24 * h));
  if (d.y < 0.0) {
    let f = smoothstep(0.0, -0.35, d.y);
    sk = mix(sk, u_bake.groundColor.rgb * max(amb, 0.2), f);
  }
  return max(sk, vec3<f32>(0.0)) * amb;
}

fn bake_eval_static_lights(hitPos: vec3<f32>, hitN: vec3<f32>, bias: f32, instCount: u32) -> vec3<f32> {
  let lc = min(u_bake.strideInfo.y, 32u);
  if (lc == 0u) { return vec3<f32>(0.0); }
  var accum = vec3<f32>(0.0);
  let shOrig = hitPos + hitN * bias;
  for (var li: u32 = 0u; li < lc; li = li + 1u) {
    let lt = u_bakeLights.lights[li];
    let lType = u32(round(lt.posType.w));
    var wi = vec3<f32>(0.0, 1.0, 0.0);
    var dist = 1e18;
    var rad = lt.colorRange.rgb;
    if (lType == 2u) {
      wi = bake_safe_norm(-lt.posType.xyz, vec3<f32>(0.0, 1.0, 0.0));
    } else {
      let toL = lt.posType.xyz - hitPos;
      let d2 = dot(toL, toL);
      let rn = max(lt.colorRange.w, 0.25);
      let rn2 = rn * rn;
      if (d2 >= rn2 || d2 <= 1e-10) { continue; }
      dist = sqrt(d2);
      wi = toL / dist;
      let rr = d2 / rn2;
      let wn = max(1.0 - rr * rr, 0.0);
      var att = (wn * wn) / (d2 + max(lt.extra.y * lt.extra.y, 0.08));
      if (lt.dirCos.w > -1.5) {
        let spotDot = dot(-wi, bake_safe_norm(lt.dirCos.xyz, vec3<f32>(0.0, -1.0, 0.0)));
        att = att * smoothstep(lt.dirCos.w, max(lt.extra.x, lt.dirCos.w + 0.001), spotDot);
      }
      if (att <= 1e-5) { continue; }
      rad = rad * att;
    }
    let ndotl = dot(hitN, wi);
    if (ndotl <= 1e-4) { continue; }
    let maxT = max(dist - bias * 2.0, 1e-4);
    let occ = tlas_trace_scene(shOrig, wi, maxT, instCount, true);
    if (occ.hit == 0u) {
      accum = accum + rad * ndotl;
    }
  }
  return accum;
}

@compute @workgroup_size(64, 1, 1)
fn cs_bake_lighting(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let targetCount = u_bake.counts.x;
  if (idx >= targetCount) { return; }

  let stride = u_bake.strideInfo.x;
  let base = idx * stride;
  let origBias = bakeWork[base];
  let normRec = bakeWork[base + 1u];
  let orig = origBias.xyz;
  let bias = max(origBias.w, u_bake.biasParams.x);
  let N = bake_safe_norm(normRec.xyz, vec3<f32>(0.0, 1.0, 0.0));

  let instCount = u_bake.counts.y;
  let sampleOffset = u_bake.counts.z;
  let sampleBatch = u_bake.counts.w;
  let totalSamples = max(u_bake.params.x, 1u);
  let maxBounces = u_bake.params.y;
  let sunCount = min(u_bake.params.z, 8u);
  let sunOutOff = u_bake.strideInfo.w;
  let seed = u_bake.params.w;

  var rngState: u32 = (idx * 1973u + sampleOffset * 9277u + seed * 26699u + 1u) | 1u;
  let rotU1 = pcg_next(&rngState);
  let rotU2 = pcg_next(&rngState);

  var staticSum = vec3<f32>(0.0);
  var skyVisSum = 0.0;
  var sunSum: array<vec3<f32>, 8>;
  for (var si: u32 = 0u; si < 8u; si = si + 1u) {
    sunSum[si] = vec3<f32>(0.0);
  }
  let sunRad = u_bake.sunColor.rgb * u_bake.biasParams.z;

  for (var s: u32 = 0u; s < sampleBatch; s = s + 1u) {
    let sIdx = sampleOffset + s;
    let u1 = fract((f32(sIdx) + 0.5) / f32(totalSamples) + rotU1);
    let u2 = fract(f32(sIdx) * 0.61803398875 + rotU2);
    var ro = orig;
    var rd = bake_cosine_hemi(N, u1, u2);
    var hit = tlas_trace_scene(ro, rd, 1e18, instCount, false);
    if (hit.hit == 0u) {
      skyVisSum = skyVisSum + 1.0;
      continue;
    }

    var tp = vec3<f32>(1.0);
    for (var depth: u32 = 0u; depth <= maxBounces; depth = depth + 1u) {
      let surf = cwbvh_eval_hit_surface(hit);
      let hitPos = ro + rd * hit.t;
      let hitN = bake_hit_world_normal(hit, rd);

      staticSum = staticSum + tp * surf.emissive;

      let rho = clamp(surf.albedo * (1.0 - surf.metallic), vec3<f32>(0.0), vec3<f32>(0.99));
      let maxRho = max(rho.r, max(rho.g, rho.b));
      if (maxRho <= 1e-4) { break; }

      if (depth < maxBounces) {
        let invPiTpRho = tp * rho * INV_PI;
        if (u_bake.strideInfo.y > 0u) {
          staticSum = staticSum + invPiTpRho * bake_eval_static_lights(hitPos, hitN, bias, instCount);
        }
        if (sunCount > 0u && u_bake.biasParams.z > 1e-5) {
          let shOrig = hitPos + hitN * bias;
          for (var si: u32 = 0u; si < sunCount; si = si + 1u) {
            let sDir = u_bake.sunDirs[si].xyz;
            let ndl = dot(hitN, sDir);
            if (ndl > 1e-4) {
              let occ = tlas_trace_scene(shOrig, sDir, 1e18, instCount, true);
              if (occ.hit == 0u) {
                sunSum[si] = sunSum[si] + invPiTpRho * sunRad * ndl;
              }
            }
          }
        }
      }

      if (depth >= maxBounces) { break; }
      tp = tp * rho;
      let maxTp = max(tp.r, max(tp.g, tp.b));
      if (maxTp < 1e-4) { break; }

      if (depth >= 4u && maxBounces >= 6u) {
        let pSurv = clamp(maxTp, 0.05, 0.96);
        if (pcg_next(&rngState) > pSurv) { break; }
        tp = tp / pSurv;
      }

      let b1 = pcg_next(&rngState);
      let b2 = pcg_next(&rngState);
      ro = hitPos + hitN * bias;
      rd = bake_cosine_hemi(hitN, b1, b2);
      hit = tlas_trace_scene(ro, rd, 1e18, instCount, false);
      if (hit.hit == 0u) {
        staticSum = staticSum + tp * bake_eval_sky(rd);
        break;
      }
    }
  }

  if (sunOutOff == 0u) {
    let prevStatic = bakeWork[base + 2u];
    bakeWork[base + 2u] = vec4<f32>(prevStatic.xyz + staticSum, prevStatic.w + skyVisSum);
  }
  for (var si: u32 = 0u; si < sunCount; si = si + 1u) {
    let slot = base + 3u + sunOutOff + si;
    let prevSun = bakeWork[slot];
    bakeWork[slot] = vec4<f32>(prevSun.xyz + sunSum[si], 0.0);
  }
}

@compute @workgroup_size(64, 1, 1)
fn cs_bake_masks(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let targetCount = u_bake.counts.x;
  if (idx >= targetCount) { return; }

  let stride = u_bake.strideInfo.x;
  let base = idx * stride;
  let orig = bakeWork[base].xyz;
  let N = bake_safe_norm(bakeWork[base + 1u].xyz, vec3<f32>(0.0, 1.0, 0.0));
  let instCount = u_bake.counts.y;
  let aoSamples = max(u_bake.counts.z, 1u);
  let rainSamples = max(u_bake.counts.w, 1u);
  let contactSamples = max(u_bake.params.x, 16u);
  let passFlags = u_bake.params.y;
  let seed = u_bake.params.w;
  let aoRadius = max(u_bake.biasParams.y, 0.05);
  let maxContactDist = max(u_bake.biasParams.z, 0.05);
  let rainCosMax = clamp(u_bake.biasParams.w, 0.05, 1.0);
  let rainDir = bake_safe_norm(u_bake.sunColor.xyz, vec3<f32>(0.0, 1.0, 0.0));

  var rngState: u32 = (idx * 2654435761u + seed * 2246822519u + 1u) | 1u;
  let rotA1 = pcg_next(&rngState);
  let rotA2 = pcg_next(&rngState);
  let rotR1 = pcg_next(&rngState);
  let rotR2 = pcg_next(&rngState);
  let rotC1 = pcg_next(&rngState);
  let rotC2 = pcg_next(&rngState);

  var outVal = bakeWork[base + 2u];

  if ((passFlags & 1u) != 0u) {
    var aoOcc = 0.0;
    let aoFadeStart = aoRadius * 0.6;
    for (var s: u32 = 0u; s < aoSamples; s = s + 1u) {
      let u1 = fract((f32(s) + 0.5) / f32(aoSamples) + rotA1);
      let u2 = fract(f32(s) * 0.61803398875 + rotA2);
      let rd = bake_cosine_hemi(N, u1, u2);
      let hit = tlas_trace_scene(orig, rd, aoRadius, instCount, false);
      if (hit.hit != 0u) {
        aoOcc = aoOcc + (1.0 - smoothstep(aoFadeStart, aoRadius, hit.t));
      }
    }
    outVal.x = clamp(1.0 - aoOcc / f32(aoSamples), 0.0, 1.0);

    let rUp = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(rainDir.y) > 0.92);
    let rT = bake_safe_norm(cross(rUp, rainDir), vec3<f32>(1.0, 0.0, 0.0));
    let rB = cross(rainDir, rT);
    var rainBlocked = 0.0;
    for (var s: u32 = 0u; s < rainSamples; s = s + 1u) {
      let u1 = fract((f32(s) + 0.5) / f32(rainSamples) + rotR1);
      let u2 = fract(f32(s) * 0.61803398875 + rotR2);
      let cosTh = mix(rainCosMax, 1.0, u1);
      let sinTh = sqrt(max(0.0, 1.0 - cosTh * cosTh));
      let phi = TWO_PI * u2;
      let rd = bake_safe_norm(rT * (sinTh * cos(phi)) + rB * (sinTh * sin(phi)) + rainDir * cosTh, rainDir);
      if (dot(rd, N) <= 0.0) {
        rainBlocked = rainBlocked + 1.0;
      } else {
        let occ = tlas_trace_scene(orig, rd, 1e18, instCount, true);
        if (occ.hit != 0u) {
          rainBlocked = rainBlocked + 1.0;
        }
      }
    }
    outVal.z = clamp(rainBlocked / f32(rainSamples), 0.0, 1.0);
  }

  if ((passFlags & 2u) != 0u) {
    let nUp = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(N.y) > 0.92);
    let nT = bake_safe_norm(cross(nUp, N), vec3<f32>(1.0, 0.0, 0.0));
    let nB = cross(N, nT);
    let nRing = max(16u, contactSamples >> 1u);
    let nHemi = select(0u, contactSamples - nRing, contactSamples > nRing);
    var minDist = maxContactDist;
    var backHits: u32 = 0u;
    var totalRays: u32 = 0u;

    for (var s: u32 = 0u; s < nRing; s = s + 1u) {
      let phi = TWO_PI * fract((f32(s) + 0.5) / f32(nRing) + rotC1);
      let sinEl = mix(0.04, 0.16, fract(f32(s) * 0.61803398875 + rotC2));
      let cosEl = sqrt(max(0.0, 1.0 - sinEl * sinEl));
      let rd = bake_safe_norm(nT * (cosEl * cos(phi)) + nB * (cosEl * sin(phi)) + N * sinEl, N);
      let hit = tlas_trace_scene(orig, rd, maxContactDist, instCount, false);
      totalRays = totalRays + 1u;
      if (hit.hit != 0u) {
        if (hit.t < minDist) { minDist = hit.t; }
        let outN = bake_hit_outward_normal(hit);
        if (dot(rd, outN) > 0.0) { backHits = backHits + 1u; }
      }
    }
    for (var s: u32 = 0u; s < nHemi; s = s + 1u) {
      let u1 = fract((f32(s) + 0.5) / f32(max(nHemi, 1u)) + rotC2);
      let u2 = fract(f32(s) * 0.61803398875 + rotC1);
      let cosTh = mix(0.16, 1.0, u1);
      let sinTh = sqrt(max(0.0, 1.0 - cosTh * cosTh));
      let phi = TWO_PI * u2;
      let rd = bake_safe_norm(nT * (sinTh * cos(phi)) + nB * (sinTh * sin(phi)) + N * cosTh, N);
      let hit = tlas_trace_scene(orig, rd, maxContactDist, instCount, false);
      totalRays = totalRays + 1u;
      if (hit.hit != 0u) {
        if (hit.t < minDist) { minDist = hit.t; }
        let outN = bake_hit_outward_normal(hit);
        if (dot(rd, outN) > 0.0) { backHits = backHits + 1u; }
      }
    }
    if (totalRays > 0u && f32(backHits) >= f32(totalRays) * 0.85) {
      minDist = 0.0;
    }
    outVal.y = clamp(minDist / maxContactDist, 0.0, 1.0);
  }

  outVal.w = 1.0;
  bakeWork[base + 2u] = outVal;
}
`;

// ============================================================================
// Helpers: Abort, RNG, Static Filtering, Surface Geometry, Denoiser
// ============================================================================

function checkAborted(signal) {
  if (signal?.aborted) {
    const err = new Error(typeof signal.reason === 'string' ? signal.reason : 'bakeLighting aborted');
    err.name = 'AbortError';
    throw err;
  }
}

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    const old = s;
    s = (Math.imul(old, 747796405) + 2891336453) >>> 0;
    const w = Math.imul(((old >>> ((old >>> 28) + 4)) ^ old) >>> 0, 277803737) >>> 0;
    return (((w >>> 22) ^ w) >>> 0) / 4294967296;
  };
}

function isObjectDynamic(obj) {
  if (!obj || typeof obj !== 'object') return true;
  if (obj.visible === false) return true;
  if (obj.dynamic === true || obj.movable === true || obj.bake === false || obj.bakeLighting === false) return true;
  if (obj.skin != null || obj.skinIndex != null) return true;
  const mesh = obj.mesh;
  if (!mesh || !mesh.positions || mesh.positions.length < 9) return true;
  if (mesh.joints || mesh.skinOffsets) return true;
  return false;
}

function resolveObjRawMaterial(scene, obj) {
  let desc = obj?.material;
  if (Array.isArray(desc)) desc = desc[0];
  if ((!desc || typeof desc !== 'object') && Array.isArray(scene?.materials)) {
    if (typeof obj?.materialIndex === 'number' && scene.materials[obj.materialIndex]) {
      desc = scene.materials[obj.materialIndex];
    } else if (typeof desc === 'string') {
      desc = scene.materials.find((m) => m && (m.id === desc || m.name === desc)) ?? null;
    }
  }
  return desc && typeof desc === 'object' ? desc : null;
}

function resolveObjMaterialLook(scene, obj) {
  let desc = resolveObjRawMaterial(scene, obj);
  if (desc && 'contactOccluder' in desc) {
    const clean = { ...desc };
    delete clean.contactOccluder;
    desc = clean;
  }
  return normalizeMaterial(desc ?? {});
}

function isSolidContactOccluder(scene, obj) {
  if (isObjectDynamic(obj)) return false;
  if (obj.contactOccluder === false || obj.isPlant === true || obj.isFoliage === true) return false;
  if (
    obj.layer === 'water'
    || obj.layer === 'glass'
    || obj.layer === 'blend'
    || obj.layer === 'wboit'
    || obj.layer === 'overlay'
    || obj.layer === 'shadow-catcher'
  ) return false;
  const rawMat = resolveObjRawMaterial(scene, obj);
  if (rawMat?.contactOccluder === false) return false;
  const look = resolveObjMaterialLook(scene, obj);
  if (
    look.unlit
    || look.alphaCutoff > 1e-3
    || look.wind > 1e-3
    || look.leafLighting
    || look.scatterCollapse
    || look.transmission > 0.1
    || look.opacity < 0.99
  ) {
    return false;
  }
  return true;
}

function canReceiveBakedLighting(scene, obj) {
  if (isObjectDynamic(obj)) return false;
  if (obj.layer === 'water' || obj.layer === 'glass' || obj.layer === 'overlay') return false;
  const look = resolveObjMaterialLook(scene, obj);
  if (look.unlit || look.wind > 1e-4 || look.scatterCollapse || look.transmission > 0.1 || look.opacity < 0.99) {
    return false;
  }
  return true;
}

function aabbIntersectsRegion(wb, region) {
  if (!region) return true;
  const rMin = region.min;
  const rMax = region.max;
  if (!Array.isArray(rMin) || !Array.isArray(rMax)) return true;
  return !(
    wb.max[0] < rMin[0] || wb.min[0] > rMax[0]
    || wb.max[1] < rMin[1] || wb.min[1] > rMax[1]
    || wb.max[2] < rMin[2] || wb.min[2] > rMax[2]
  );
}

function defaultLightRange(power) {
  return clamp(Math.sqrt(Math.max(power, 0.1) / 0.002), 45, 5000);
}

function packAreaLightForBake(raw, l, out) {
  const shape = l?.shape ?? raw.shape ?? (raw.type === 'disk' || raw.type === 'tube' ? raw.type : 'rect');
  const intensity = Number(l?.intensity ?? raw.intensity ?? 0);
  if (!(intensity > 1e-5)) return;
  const pos = Array.isArray(l?.pos) ? l.pos : (Array.isArray(raw.pos) ? raw.pos : [0, 2, 0]);
  const col = l?.color ?? parseColorLinear(raw.color, [1, 1, 1], 'areaLight color');
  const dir = normalizeDir3(l?.dir ?? raw.dir ?? raw.direction ?? raw.normal ?? [0, -1, 0], [0, -1, 0]);
  const twoSided = Boolean(l?.twoSided ?? raw.twoSided);

  let area = 1;
  let radius = 0.25;
  if (shape === 'disk') {
    const r = Math.max(Number(l?.radius ?? raw.radius ?? 0.5), 0.05);
    area = PI * r * r;
    radius = r;
  } else if (shape === 'tube') {
    const len = Math.max(Number(l?.length ?? raw.length ?? 1), 0.05);
    const r = Math.max(Number(l?.radius ?? raw.radius ?? 0.15), 0.05);
    area = 2 * len * r;
    radius = 0.25 * len + r;
  } else {
    const w = Math.max(Number(l?.width ?? raw.width ?? 1), 0.05);
    const h = Math.max(Number(l?.height ?? raw.height ?? 1), 0.05);
    area = w * h;
    radius = 0.25 * Math.hypot(w, h);
  }
  // Scale area-light flux by 0.5 * area to match LTC diffuse (1 / PI) radiance when paired with our baker's (rho / PI) BRDF.
  const fluxScale = intensity * 0.5 * area;
  const effPower = Math.max(fluxScale, intensity);
  const rawRange = l?.range ?? raw.range;
  const range = Math.max(rawRange != null ? Number(rawRange) : defaultLightRange(effPower), 0.25);
  const directionalHemi = !twoSided && shape !== 'tube';
  out.push({
    type: directionalHemi ? 1 : 0,
    pos: [Number(pos[0]) || 0, Number(pos[1]) || 0, Number(pos[2]) || 0],
    colorPower: [col[0] * fluxScale, col[1] * fluxScale, col[2] * fluxScale],
    range,
    dir,
    outerCos: directionalHemi ? 0.0 : -2.0,
    innerCos: directionalHemi ? 0.25 : -2.0,
    radius,
  });
}

function extractStaticLights(scene) {
  const out = [];
  const rawLights = Array.isArray(scene?.lights) ? scene.lights : [];
  for (let i = 0; i < rawLights.length; i++) {
    const raw = rawLights[i];
    if (!raw || typeof raw !== 'object') continue;
    if (
      raw.enabled === false
      || raw.visible === false
      || raw.dynamic === true
      || raw.switches === true
      || raw.movable === true
      || raw.bake === false
      || raw.bakeLighting === false
    ) continue;
    // Strip 6.4 local-shadow bias keys before readLight/normalizeLight (matches src/gpu/light-pack.mjs:106-109).
    let cleanRaw = raw;
    if (raw.shadowNormalBias !== undefined || raw.shadowBias !== undefined || raw.shadowNear !== undefined) {
      cleanRaw = { ...raw };
      delete cleanRaw.shadowNormalBias;
      delete cleanRaw.shadowBias;
      delete cleanRaw.shadowNear;
    }
    const l = normalizeLight(cleanRaw, i);
    if (!l || !(l.intensity > 1e-5)) continue;
    if (l.type === 'rect' || l.type === 'disk' || l.type === 'tube' || l.type === 'area') {
      packAreaLightForBake(raw, l, out);
      continue;
    }
    const type = l.type === 'directional' ? 2 : l.type === 'spot' ? 1 : 0;
    const col = [l.color[0] * l.intensity, l.color[1] * l.intensity, l.color[2] * l.intensity];
    const dir = normalizeDir3(l.dir ?? [0, -1, 0], [0, -1, 0]);
    const outerCos = type === 1 ? Math.cos(clamp(l.outerCone ?? l.angle ?? 0.65, 0.02, PI * 0.49)) : -2.0;
    const innerCos = type === 1 ? Math.cos(clamp(l.innerCone ?? (l.angle ?? 0.65) * 0.75, 0.01, PI * 0.48)) : -2.0;
    const range = Math.max(l.range ?? defaultLightRange(l.intensity), 0.25);
    out.push({
      type,
      pos: type === 2 ? dir : [l.pos[0], l.pos[1], l.pos[2]],
      colorPower: col,
      range,
      dir,
      outerCos,
      innerCos: Math.max(innerCos, outerCos + 0.001),
      radius: Math.max(l.radius ?? 0, 0),
    });
  }
  const rawArea = Array.isArray(scene?.areaLights) ? scene.areaLights : [];
  for (let i = 0; i < rawArea.length; i++) {
    const raw = rawArea[i];
    if (!raw || typeof raw !== 'object') continue;
    if (raw.enabled === false || raw.visible === false || raw.dynamic === true || raw.switches === true || raw.movable === true || raw.bake === false || raw.bakeLighting === false) continue;
    packAreaLightForBake(raw, null, out);
  }
  return out;
}

function evalSkyRadianceCpu(dir, env) {
  const amb = Math.max(env.ambientIntensity ?? 0.5, 0.05);
  if (env.preset === 'studio') {
    const up = clamp(dir[1] * 0.5 + 0.5, 0, 1);
    return [(0.07 + 0.21 * up) * amb, (0.08 + 0.22 * up) * amb, (0.10 + 0.24 * up) * amb];
  }
  const h = 1 - clamp(dir[1], 0, 1);
  const h2 = h * h;
  const blend = h2 * h * (0.76 + 0.24 * h);
  const z = env.skyZenith ?? [0.18, 0.42, 0.82];
  const ho = env.skyHorizon ?? [0.68, 0.78, 0.90];
  const gr = env.groundColor ?? [0.22, 0.20, 0.18];
  let r = z[0] + (ho[0] - z[0]) * blend;
  let g = z[1] + (ho[1] - z[1]) * blend;
  let b = z[2] + (ho[2] - z[2]) * blend;
  if (dir[1] < 0) {
    const t = clamp(-dir[1] / 0.35, 0, 1);
    const f = t * t * (3 - 2 * t);
    const gm = Math.max(amb, 0.2);
    r += (gr[0] * gm - r) * f;
    g += (gr[1] * gm - g) * f;
    b += (gr[2] * gm - b) * f;
  }
  return [Math.max(r, 0) * amb, Math.max(g, 0) * amb, Math.max(b, 0) * amb];
}

function cosineHemiDir(nx, ny, nz, u1, u2) {
  const ux = Math.abs(ny) > 0.92 ? 1 : 0;
  const uy = Math.abs(ny) > 0.92 ? 0 : 1;
  let tx = uy * nz - 0 * ny;
  let ty = 0 * nx - ux * nz;
  let tz = ux * ny - uy * nx;
  const tl = Math.hypot(tx, ty, tz) || 1;
  tx /= tl; ty /= tl; tz /= tl;
  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;
  const r = Math.sqrt(clamp(u1, 0, 1));
  const phi = TWO_PI * u2;
  const ca = Math.cos(phi);
  const sa = Math.sin(phi);
  const z = Math.sqrt(Math.max(0, 1 - clamp(u1, 0, 1)));
  let dx = tx * (r * ca) + bx * (r * sa) + nx * z;
  let dy = ty * (r * ca) + by * (r * sa) + ny * z;
  let dz = tz * (r * ca) + bz * (r * sa) + nz * z;
  const dl = Math.hypot(dx, dy, dz) || 1;
  return [dx / dl, dy / dl, dz / dl];
}

/**
 * Compute world-space vertex positions, normals, and inward tangent nudges (eliminating
 * corner/edge seam ray leaks on boundary vertices without moving interior vertices).
 */
function buildTargetVertices(mesh, worldMatrix, invMatrix, rayBias) {
  const pos = mesh.positions;
  const nrm = mesh.normals;
  const idx = mesh.indices;
  const vc = (pos.length / 3) | 0;
  const worldPos = new Float32Array(vc * 3);
  const worldNorm = new Float32Array(vc * 3);
  const rayOrig = new Float32Array(vc * 3);

  for (let v = 0; v < vc; v++) {
    const p3 = v * 3;
    const lx = pos[p3], ly = pos[p3 + 1], lz = pos[p3 + 2];
    worldPos[p3] = worldMatrix[0] * lx + worldMatrix[4] * ly + worldMatrix[8] * lz + worldMatrix[12];
    worldPos[p3 + 1] = worldMatrix[1] * lx + worldMatrix[5] * ly + worldMatrix[9] * lz + worldMatrix[13];
    worldPos[p3 + 2] = worldMatrix[2] * lx + worldMatrix[6] * ly + worldMatrix[10] * lz + worldMatrix[14];

    const lnx = nrm ? nrm[p3] : 0;
    const lny = nrm ? nrm[p3 + 1] : 1;
    const lnz = nrm ? nrm[p3 + 2] : 0;
    let wnx = invMatrix[0] * lnx + invMatrix[1] * lny + invMatrix[2] * lnz;
    let wny = invMatrix[4] * lnx + invMatrix[5] * lny + invMatrix[6] * lnz;
    let wnz = invMatrix[8] * lnx + invMatrix[9] * lny + invMatrix[10] * lnz;
    const nl = Math.hypot(wnx, wny, wnz) || 1;
    worldNorm[p3] = wnx / nl;
    worldNorm[p3 + 1] = wny / nl;
    worldNorm[p3 + 2] = wnz / nl;
  }

  // Accumulate incident-triangle inward vectors so boundary/corner vertices nudge slightly inside their face.
  const inSum = new Float32Array(vc * 3);
  const edgeMin = new Float32Array(vc).fill(1e9);
  const triCount = idx ? ((idx.length / 3) | 0) : ((vc / 3) | 0);
  for (let t = 0; t < triCount; t++) {
    const a = idx ? idx[t * 3] : t * 3;
    const b = idx ? idx[t * 3 + 1] : t * 3 + 1;
    const c = idx ? idx[t * 3 + 2] : t * 3 + 2;
    if (a >= vc || b >= vc || c >= vc) continue;
    const ax = worldPos[a * 3], ay = worldPos[a * 3 + 1], az = worldPos[a * 3 + 2];
    const bx = worldPos[b * 3], by = worldPos[b * 3 + 1], bz = worldPos[b * 3 + 2];
    const cx = worldPos[c * 3], cy = worldPos[c * 3 + 1], cz = worldPos[c * 3 + 2];
    const mx = (ax + bx + cx) / 3;
    const my = (ay + by + cy) / 3;
    const mz = (az + bz + cz) / 3;
    const dab = Math.hypot(bx - ax, by - ay, bz - az);
    const dbc = Math.hypot(cx - bx, cy - by, cz - bz);
    const dca = Math.hypot(ax - cx, ay - cy, az - cz);
    if (dab > 1e-6 && dab < edgeMin[a]) edgeMin[a] = dab;
    if (dca > 1e-6 && dca < edgeMin[a]) edgeMin[a] = dca;
    if (dab > 1e-6 && dab < edgeMin[b]) edgeMin[b] = dab;
    if (dbc > 1e-6 && dbc < edgeMin[b]) edgeMin[b] = dbc;
    if (dbc > 1e-6 && dbc < edgeMin[c]) edgeMin[c] = dbc;
    if (dca > 1e-6 && dca < edgeMin[c]) edgeMin[c] = dca;

    const addInward = (vi, vx, vy, vz) => {
      const dx = mx - vx, dy = my - vy, dz = mz - vz;
      const dl = Math.hypot(dx, dy, dz);
      if (dl > 1e-7) {
        inSum[vi * 3] += dx / dl;
        inSum[vi * 3 + 1] += dy / dl;
        inSum[vi * 3 + 2] += dz / dl;
      }
    };
    addInward(a, ax, ay, az);
    addInward(b, bx, by, bz);
    addInward(c, cx, cy, cz);
  }

  for (let v = 0; v < vc; v++) {
    const p3 = v * 3;
    const nx = worldNorm[p3], ny = worldNorm[p3 + 1], nz = worldNorm[p3 + 2];
    // Project inward vector onto tangent plane so we never push behind the surface normal.
    let ix = inSum[p3], iy = inSum[p3 + 1], iz = inSum[p3 + 2];
    const dn = ix * nx + iy * ny + iz * nz;
    ix -= nx * dn; iy -= ny * dn; iz -= nz * dn;
    const il = Math.hypot(ix, iy, iz);
    const minE = edgeMin[v] < 1e8 ? edgeMin[v] : 1;
    const tNudge = il > 0.25 ? Math.min(rayBias * 2.0, minE * 0.04, 0.008) : 0;
    const scale = il > 1e-6 ? tNudge / il : 0;
    rayOrig[p3] = worldPos[p3] + nx * rayBias + ix * scale;
    rayOrig[p3 + 1] = worldPos[p3 + 1] + ny * rayBias + iy * scale;
    rayOrig[p3 + 2] = worldPos[p3 + 2] + nz * rayBias + iz * scale;
  }

  return { vertexCount: vc, worldPos, worldNorm, rayOrig };
}

/**
 * Surface-aware bilateral vertex denoiser operating over mesh triangle connectivity.
 * Smooths Monte Carlo irradiance noise on flat/curved surfaces while blocking light bleeding
 * across sharp corners (normal dot < 0.90), plane steps, and hard shadow discontinuities.
 */
export function denoiseBakedVertices(positions, normals, indices, irrRgb, skyVis, opts = {}) {
  const vc = Math.floor((positions?.length ?? 0) / 3);
  if (vc <= 1 || !irrRgb) return { irrRgb, skyVis };
  const passes = Math.max(0, (opts.passes ?? 2) | 0);
  if (passes === 0) return { irrRgb, skyVis };

  const normalCosMin = opts.normalCosMin ?? 0.90;
  const sigmaRange = opts.sigmaRange ?? 0.65;
  const sunLayersF32 = Array.isArray(opts.sunLayersF32) ? opts.sunLayersF32 : null;

  // Build unique 1-ring adjacency from mesh connectivity (never connects separate faces across sharp splits).
  const adjSets = Array.from({ length: vc }, () => new Set());
  const triCount = indices ? ((indices.length / 3) | 0) : ((vc / 3) | 0);
  for (let t = 0; t < triCount; t++) {
    const a = indices ? indices[t * 3] : t * 3;
    const b = indices ? indices[t * 3 + 1] : t * 3 + 1;
    const c = indices ? indices[t * 3 + 2] : t * 3 + 2;
    if (a >= vc || b >= vc || c >= vc) continue;
    adjSets[a].add(b); adjSets[a].add(c);
    adjSets[b].add(a); adjSets[b].add(c);
    adjSets[c].add(a); adjSets[c].add(b);
  }
  const adj = adjSets.map((s) => Array.from(s));

  // Precompute local edge length per vertex for scale-invariant spatial + plane weights.
  const avgEdge = new Float32Array(vc);
  for (let i = 0; i < vc; i++) {
    const nbs = adj[i];
    if (nbs.length === 0) { avgEdge[i] = 1; continue; }
    let sum = 0;
    const ix = positions[i * 3], iy = positions[i * 3 + 1], iz = positions[i * 3 + 2];
    for (let k = 0; k < nbs.length; k++) {
      const j = nbs[k];
      sum += Math.hypot(positions[j * 3] - ix, positions[j * 3 + 1] - iy, positions[j * 3 + 2] - iz);
    }
    avgEdge[i] = Math.max(sum / nbs.length, 1e-4);
  }

  let curIrr = new Float32Array(irrRgb);
  let nxtIrr = new Float32Array(vc * 3);
  let curSky = skyVis ? new Float32Array(skyVis) : null;
  let nxtSky = skyVis ? new Float32Array(vc) : null;
  let curSuns = sunLayersF32 ? sunLayersF32.map((a) => new Float32Array(a)) : null;
  let nxtSuns = sunLayersF32 ? sunLayersF32.map(() => new Float32Array(vc * 3)) : null;

  const lum = (arr, i) => 0.2126 * arr[i * 3] + 0.7152 * arr[i * 3 + 1] + 0.0722 * arr[i * 3 + 2];

  for (let p = 0; p < passes; p++) {
    for (let i = 0; i < vc; i++) {
      const nbs = adj[i];
      const i3 = i * 3;
      const px = positions[i3], py = positions[i3 + 1], pz = positions[i3 + 2];
      const nx = normals[i3], ny = normals[i3 + 1], nz = normals[i3 + 2];
      const l0 = lum(curIrr, i);
      const sv0 = curSky ? curSky[i] : 1;
      const sigmaSp = Math.max(avgEdge[i] * 1.15, 1e-4);
      const invSp2 = 1 / (2 * sigmaSp * sigmaSp);
      const sigmaPl = Math.max(avgEdge[i] * 0.08, 0.01);
      const invPl2 = 1 / (sigmaPl * sigmaPl);

      let wSum = 1.0;
      let rSum = curIrr[i3], gSum = curIrr[i3 + 1], bSum = curIrr[i3 + 2];
      let skySum = sv0;

      for (let k = 0; k < nbs.length; k++) {
        const j = nbs[k];
        const j3 = j * 3;
        const nDot = nx * normals[j3] + ny * normals[j3 + 1] + nz * normals[j3 + 2];
        if (nDot < normalCosMin) continue;

        const dx = positions[j3] - px;
        const dy = positions[j3 + 1] - py;
        const dz = positions[j3 + 2] - pz;
        const dist2 = dx * dx + dy * dy + dz * dz;
        const planeD = Math.abs(dx * nx + dy * ny + dz * nz);
        if (planeD > sigmaPl * 3.0) continue;

        const wSpatial = Math.exp(-dist2 * invSp2 - planeD * planeD * invPl2);
        const l1 = lum(curIrr, j);
        const relDiff = Math.abs(l1 - l0) / Math.max(l0, l1, 0.15);
        const wRange = Math.exp(-(relDiff * relDiff) / (sigmaRange * sigmaRange));
        const svDiff = curSky ? Math.abs(curSky[j] - sv0) : 0;
        const wSky = Math.exp(-(svDiff * svDiff) / 0.0625);
        const w = wSpatial * wRange * wSky;
        if (w <= 1e-5) continue;

        wSum += w;
        rSum += curIrr[j3] * w;
        gSum += curIrr[j3 + 1] * w;
        bSum += curIrr[j3 + 2] * w;
        skySum += (curSky ? curSky[j] : 1) * w;
      }

      const invW = 1 / wSum;
      nxtIrr[i3] = rSum * invW;
      nxtIrr[i3 + 1] = gSum * invW;
      nxtIrr[i3 + 2] = bSum * invW;
      if (nxtSky) nxtSky[i] = clamp(skySum * invW, 0, 1);

      if (curSuns && nxtSuns) {
        for (let s = 0; s < curSuns.length; s++) {
          const cs = curSuns[s];
          const ls0 = lum(cs, i);
          let ws = 1.0;
          let sr = cs[i3], sg = cs[i3 + 1], sb = cs[i3 + 2];
          for (let k = 0; k < nbs.length; k++) {
            const j = nbs[k];
            const j3 = j * 3;
            const nDot = nx * normals[j3] + ny * normals[j3 + 1] + nz * normals[j3 + 2];
            if (nDot < normalCosMin) continue;
            const dx = positions[j3] - px, dy = positions[j3 + 1] - py, dz = positions[j3 + 2] - pz;
            const planeD = Math.abs(dx * nx + dy * ny + dz * nz);
            if (planeD > sigmaPl * 3.0) continue;
            const dist2 = dx * dx + dy * dy + dz * dz;
            const wSpatial = Math.exp(-dist2 * invSp2 - planeD * planeD * invPl2);
            const ls1 = lum(cs, j);
            const relDiff = Math.abs(ls1 - ls0) / Math.max(ls0, ls1, 0.15);
            const w = wSpatial * Math.exp(-(relDiff * relDiff) / (sigmaRange * sigmaRange));
            if (w <= 1e-5) continue;
            ws += w;
            sr += cs[j3] * w; sg += cs[j3 + 1] * w; sb += cs[j3 + 2] * w;
          }
          const invWs = 1 / ws;
          nxtSuns[s][i3] = sr * invWs;
          nxtSuns[s][i3 + 1] = sg * invWs;
          nxtSuns[s][i3 + 2] = sb * invWs;
        }
      }
    }

    const tIrr = curIrr; curIrr = nxtIrr; nxtIrr = tIrr;
    if (curSky) { const tSky = curSky; curSky = nxtSky; nxtSky = tSky; }
    if (curSuns) { const tS = curSuns; curSuns = nxtSuns; nxtSuns = tS; }
  }

  return { irrRgb: curIrr, skyVis: curSky, sunLayersF32: curSuns };
}

// ============================================================================
// CPU Multi-Bounce Baker (uses 4.4 CWBVH `traceSceneRayCpu`)
// ============================================================================

function evalStaticLightsCpu(packedScene, traceRay, lights, hitPos, hitN, bias) {
  let ar = 0, ag = 0, ab = 0;
  const shOrig = [hitPos[0] + hitN[0] * bias, hitPos[1] + hitN[1] * bias, hitPos[2] + hitN[2] * bias];
  for (let li = 0; li < lights.length; li++) {
    const lt = lights[li];
    let wx, wy, wz, dist, att = 1;
    if (lt.type === 2) {
      wx = -lt.pos[0]; wy = -lt.pos[1]; wz = -lt.pos[2];
      const wl = Math.hypot(wx, wy, wz) || 1;
      wx /= wl; wy /= wl; wz /= wl;
      dist = 1e18;
    } else {
      const dx = lt.pos[0] - hitPos[0];
      const dy = lt.pos[1] - hitPos[1];
      const dz = lt.pos[2] - hitPos[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      const rn2 = lt.range * lt.range;
      if (d2 >= rn2 || d2 <= 1e-10) continue;
      dist = Math.sqrt(d2);
      wx = dx / dist; wy = dy / dist; wz = dz / dist;
      const rr = d2 / rn2;
      const wn = Math.max(1 - rr * rr, 0);
      att = (wn * wn) / (d2 + Math.max(lt.radius * lt.radius, 0.08));
      if (lt.outerCos > -1.5) {
        const sd = -(wx * lt.dir[0] + wy * lt.dir[1] + wz * lt.dir[2]);
        const t = clamp((sd - lt.outerCos) / Math.max(lt.innerCos - lt.outerCos, 1e-4), 0, 1);
        att *= t * t * (3 - 2 * t);
      }
      if (att <= 1e-5) continue;
    }
    const ndl = hitN[0] * wx + hitN[1] * wy + hitN[2] * wz;
    if (ndl <= 1e-4) continue;
    const occ = traceRay(packedScene, shOrig, [wx, wy, wz], Math.max(dist - bias * 2, 1e-4), true);
    if (!occ.hit) {
      const k = att * ndl;
      ar += lt.colorPower[0] * k;
      ag += lt.colorPower[1] * k;
      ab += lt.colorPower[2] * k;
    }
  }
  return [ar, ag, ab];
}

async function runCpuBake({
  packedScene,
  traceRay,
  targets,
  staticLights,
  sunDirections,
  sunColor,
  sunIntensity,
  env,
  samples,
  bounces,
  rayBias,
  seed,
  onProgress,
  signal,
}) {
  const totalVerts = targets.reduce((acc, t) => acc + t.vertexCount, 0);
  const sunCount = sunDirections.length;
  const sunRad = [sunColor[0] * sunIntensity, sunColor[1] * sunIntensity, sunColor[2] * sunIntensity];
  const scalePi = PI / samples;
  const invSamples = 1 / samples;

  let doneVerts = 0;
  let lastReport = 0;
  const report = (force = false) => {
    if (!onProgress) return;
    if (!force && doneVerts - lastReport < Math.max(16, Math.floor(totalVerts / 16))) return;
    lastReport = doneVerts;
    onProgress({
      phase: 'trace',
      completedVertices: doneVerts,
      totalVertices: totalVerts,
      fraction: totalVerts > 0 ? Math.min(0.95, (doneVerts / totalVerts) * 0.95) : 0.95,
    });
  };
  report(true);

  const rawResults = [];
  for (let ti = 0; ti < targets.length; ti++) {
    const tgt = targets[ti];
    const vc = tgt.vertexCount;
    const irrRgb = new Float32Array(vc * 3);
    const skyVis = new Float32Array(vc);
    const sunLayersF32 = sunCount > 0 ? Array.from({ length: sunCount }, () => new Float32Array(vc * 3)) : null;

    for (let v = 0; v < vc; v++) {
      if ((v & 15) === 0) checkAborted(signal);
      const p3 = v * 3;
      const orig = [tgt.rayOrig[p3], tgt.rayOrig[p3 + 1], tgt.rayOrig[p3 + 2]];
      const nx = tgt.worldNorm[p3], ny = tgt.worldNorm[p3 + 1], nz = tgt.worldNorm[p3 + 2];

      const rng = makeRng(((ti + 1) * 73856093) ^ ((v + 1) * 19349663) ^ (seed * 83492791));
      const rotU1 = rng();
      const rotU2 = rng();

      let sr = 0, sg = 0, sb = 0;
      let skyHits = 0;
      const sunAcc = sunCount > 0 ? new Float64Array(sunCount * 3) : null;

      for (let s = 0; s < samples; s++) {
        const u1 = ((s + 0.5) / samples + rotU1) % 1;
        const u2 = (s * 0.6180339887498949 + rotU2) % 1;
        let ro = orig;
        let rd = cosineHemiDir(nx, ny, nz, u1, u2);
        let hit = traceRay(packedScene, ro, rd, 1e18, false);
        if (!hit.hit) {
          skyHits++;
          continue;
        }

        let tr = 1, tg = 1, tb = 1;
        for (let depth = 0; depth <= bounces; depth++) {
          const hitPos = hit.pos;
          let hnx = hit.normal[0], hny = hit.normal[1], hnz = hit.normal[2];
          if (hnx * rd[0] + hny * rd[1] + hnz * rd[2] > 0) {
            hnx = -hnx; hny = -hny; hnz = -hnz;
          }
          const hitN = [hnx, hny, hnz];

          if (hit.emissive) {
            sr += tr * hit.emissive[0];
            sg += tg * hit.emissive[1];
            sb += tb * hit.emissive[2];
          }

          const diffFactor = 1 - clamp(hit.metallic ?? 0, 0, 1);
          const rhoR = clamp((hit.albedo?.[0] ?? 0.5) * diffFactor, 0, 0.99);
          const rhoG = clamp((hit.albedo?.[1] ?? 0.5) * diffFactor, 0, 0.99);
          const rhoB = clamp((hit.albedo?.[2] ?? 0.5) * diffFactor, 0, 0.99);
          if (Math.max(rhoR, rhoG, rhoB) <= 1e-4) break;

          if (depth < bounces) {
            const kr = tr * rhoR * INV_PI;
            const kg = tg * rhoG * INV_PI;
            const kb = tb * rhoB * INV_PI;

            if (staticLights.length > 0) {
              const lc = evalStaticLightsCpu(packedScene, traceRay, staticLights, hitPos, hitN, rayBias);
              sr += kr * lc[0];
              sg += kg * lc[1];
              sb += kb * lc[2];
            }

            if (sunCount > 0 && sunIntensity > 1e-5) {
              const shOrig = [hitPos[0] + hnx * rayBias, hitPos[1] + hny * rayBias, hitPos[2] + hnz * rayBias];
              for (let si = 0; si < sunCount; si++) {
                const sd = sunDirections[si];
                const ndl = hnx * sd[0] + hny * sd[1] + hnz * sd[2];
                if (ndl <= 1e-4) continue;
                const occ = traceRay(packedScene, shOrig, sd, 1e18, true);
                if (!occ.hit) {
                  const s3 = si * 3;
                  sunAcc[s3] += kr * sunRad[0] * ndl;
                  sunAcc[s3 + 1] += kg * sunRad[1] * ndl;
                  sunAcc[s3 + 2] += kb * sunRad[2] * ndl;
                }
              }
            }
          }

          if (depth >= bounces) break;
          tr *= rhoR; tg *= rhoG; tb *= rhoB;
          const maxTp = Math.max(tr, tg, tb);
          if (maxTp < 1e-4) break;

          if (depth >= 4 && bounces >= 6) {
            const pSurv = clamp(maxTp, 0.05, 0.96);
            if (rng() > pSurv) break;
            const invP = 1 / pSurv;
            tr *= invP; tg *= invP; tb *= invP;
          }

          ro = [hitPos[0] + hnx * rayBias, hitPos[1] + hny * rayBias, hitPos[2] + hnz * rayBias];
          rd = cosineHemiDir(hnx, hny, hnz, rng(), rng());
          hit = traceRay(packedScene, ro, rd, 1e18, false);
          if (!hit.hit) {
            const sky = evalSkyRadianceCpu(rd, env);
            sr += tr * sky[0];
            sg += tg * sky[1];
            sb += tb * sky[2];
            break;
          }
        }
      }

      irrRgb[p3] = Math.max(0, sr * scalePi);
      irrRgb[p3 + 1] = Math.max(0, sg * scalePi);
      irrRgb[p3 + 2] = Math.max(0, sb * scalePi);
      skyVis[v] = clamp(skyHits * invSamples, 0, 1);
      if (sunLayersF32 && sunAcc) {
        for (let si = 0; si < sunCount; si++) {
          const s3 = si * 3;
          sunLayersF32[si][p3] = Math.max(0, sunAcc[s3] * scalePi);
          sunLayersF32[si][p3 + 1] = Math.max(0, sunAcc[s3 + 1] * scalePi);
          sunLayersF32[si][p3 + 2] = Math.max(0, sunAcc[s3 + 2] * scalePi);
        }
      }

      doneVerts++;
      report(false);
    }

    rawResults.push({ tgt, irrRgb, skyVis, sunLayersF32 });
  }

  return rawResults;
}

// ============================================================================
// GPU Compute Multi-Bounce Baker (WebGPU 1.0, <= 8 storage buffers)
// ============================================================================

async function runGpuBake({
  device,
  packedScene,
  targets,
  staticLights,
  sunDirections,
  sunColor,
  sunIntensity,
  env,
  samples,
  bounces,
  rayBias,
  seed,
  onProgress,
  signal,
}) {
  checkGpuBakeLimits(device);
  checkAborted(signal);

  const totalVerts = targets.reduce((acc, t) => acc + t.vertexCount, 0);
  const sunCount = sunDirections.length;
  const workStrideVec4 = 3 + sunCount;
  const workFloats = Math.max(workStrideVec4 * 4, totalVerts * workStrideVec4 * 4);
  const workData = new Float32Array(workFloats);

  let cursor = 0;
  for (let ti = 0; ti < targets.length; ti++) {
    const tgt = targets[ti];
    for (let v = 0; v < tgt.vertexCount; v++) {
      const base = (cursor * workStrideVec4) * 4;
      const p3 = v * 3;
      workData[base] = tgt.rayOrig[p3];
      workData[base + 1] = tgt.rayOrig[p3 + 1];
      workData[base + 2] = tgt.rayOrig[p3 + 2];
      workData[base + 3] = rayBias;
      workData[base + 4] = tgt.worldNorm[p3];
      workData[base + 5] = tgt.worldNorm[p3 + 1];
      workData[base + 6] = tgt.worldNorm[p3 + 2];
      workData[base + 7] = 0;
      cursor++;
    }
  }

  const gpuScene = packedScene.uploadToGpu(device);
  const C = GPUShaderStage.COMPUTE;
  const bgl0 = device.createBindGroupLayout({
    label: 'bake-lighting-scene-bgl',
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
    ],
  });
  const bgl1 = device.createBindGroupLayout({
    label: 'bake-lighting-work-bgl',
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, buffer: { type: 'storage' } },
      { binding: 2, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 3, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 4, visibility: C, sampler: { type: 'filtering' } },
      { binding: 5, visibility: C, buffer: { type: 'uniform' } },
    ],
  });

  const pipe = device.createComputePipeline({
    label: 'bake-lighting-compute',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] }),
    compute: {
      module: device.createShaderModule({ label: 'bake-lighting-wgsl', code: BAKE_LIGHTING_WGSL }),
      entryPoint: 'cs_bake_lighting',
    },
  });

  // Fallback 1x1 white 2d-array texture when scene has no standalone albedo textures
  let dummyTex = null;
  let albedoView = gpuScene.albedoView;
  let extAlbedoView = gpuScene.extAlbedoView ?? albedoView;
  let texSampler = gpuScene.texSampler;
  if (!albedoView) {
    dummyTex = device.createTexture({
      label: 'bake-lighting-dummy-albedo',
      size: [1, 1, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: dummyTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]);
    albedoView = dummyTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1 });
    extAlbedoView = albedoView;
  }
  if (!texSampler) {
    texSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  }

  const workByteSize = Math.max(16, workData.byteLength);
  const workBuf = device.createBuffer({
    label: 'bake-lighting-work',
    size: workByteSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(workBuf, 0, workData);

  const uniBytes = (8 + MAX_GPU_SUN_LAYERS_PER_PASS) * 16; // 256 bytes
  const uniBuf = device.createBuffer({
    label: 'bake-lighting-uniforms',
    size: uniBytes,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const lightsData = new Float32Array(MAX_GPU_STATIC_LIGHTS * 16);
  const lightCount = Math.min(staticLights.length, MAX_GPU_STATIC_LIGHTS);
  for (let i = 0; i < lightCount; i++) {
    const lt = staticLights[i];
    const o = i * 16;
    lightsData[o] = lt.pos[0]; lightsData[o + 1] = lt.pos[1]; lightsData[o + 2] = lt.pos[2]; lightsData[o + 3] = lt.type;
    lightsData[o + 4] = lt.colorPower[0]; lightsData[o + 5] = lt.colorPower[1]; lightsData[o + 6] = lt.colorPower[2]; lightsData[o + 7] = lt.range;
    lightsData[o + 8] = lt.dir[0]; lightsData[o + 9] = lt.dir[1]; lightsData[o + 10] = lt.dir[2]; lightsData[o + 11] = lt.outerCos;
    lightsData[o + 12] = lt.innerCos; lightsData[o + 13] = lt.radius; lightsData[o + 14] = 0; lightsData[o + 15] = 0;
  }
  const lightsBuf = device.createBuffer({
    label: 'bake-lighting-lights',
    size: lightsData.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(lightsBuf, 0, lightsData);

  const bg0 = device.createBindGroup({
    layout: bgl0,
    entries: [
      { binding: 0, resource: { buffer: gpuScene.vertexBuffer } },
      { binding: 1, resource: { buffer: gpuScene.indexBuffer } },
      { binding: 2, resource: { buffer: gpuScene.materialBuffer } },
      { binding: 3, resource: { buffer: gpuScene.blasNodesBuffer } },
      { binding: 4, resource: { buffer: gpuScene.blasTriIndicesBuffer } },
      { binding: 5, resource: { buffer: gpuScene.tlasNodesBuffer } },
      { binding: 6, resource: { buffer: gpuScene.instancesBuffer } },
    ],
  });
  const bg1 = device.createBindGroup({
    layout: bgl1,
    entries: [
      { binding: 0, resource: { buffer: uniBuf } },
      { binding: 1, resource: { buffer: workBuf } },
      { binding: 2, resource: albedoView },
      { binding: 3, resource: extAlbedoView },
      { binding: 4, resource: texSampler },
      { binding: 5, resource: { buffer: lightsBuf } },
    ],
  });

  const readBuf = device.createBuffer({
    label: 'bake-lighting-readback',
    size: workByteSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  const envMode = env.preset === 'studio' ? 5 : (env.preset === 'night' ? 3 : 0);
  const wgCount = Math.max(1, Math.ceil(totalVerts / 64));
  const batchSamples = Math.min(samples, 32);
  const totalBatches = Math.max(1, Math.ceil(samples / batchSamples));

  try {
    onProgress?.({ phase: 'trace', completedVertices: 0, totalVertices: totalVerts, fraction: 0 });
    for (let bi = 0; bi < totalBatches; bi++) {
      checkAborted(signal);
      const sOff = bi * batchSamples;
      const sCnt = Math.min(batchSamples, samples - sOff);
      const sunPassCount = Math.max(1, Math.ceil(sunCount / MAX_GPU_SUN_LAYERS_PER_PASS));
      for (let sp = 0; sp < sunPassCount; sp++) {
        const sunStart = sp * MAX_GPU_SUN_LAYERS_PER_PASS;
        const sunHere = Math.min(MAX_GPU_SUN_LAYERS_PER_PASS, Math.max(0, sunCount - sunStart));
        const uniArr = new ArrayBuffer(uniBytes);
        const u32 = new Uint32Array(uniArr);
        const f32 = new Float32Array(uniArr);
        u32[0] = totalVerts >>> 0;
        u32[1] = packedScene.instanceCount >>> 0;
        u32[2] = sOff >>> 0;
        u32[3] = sCnt >>> 0;
        u32[4] = samples >>> 0;
        u32[5] = bounces >>> 0;
        u32[6] = sunHere >>> 0;
        u32[7] = seed >>> 0;
        u32[8] = workStrideVec4 >>> 0;
        u32[9] = sp === 0 ? (lightCount >>> 0) : 0;
        u32[10] = envMode >>> 0;
        u32[11] = sunStart >>> 0;
        f32[12] = rayBias;
        f32[13] = Math.max(env.ambientIntensity ?? 0.5, 0.05);
        f32[14] = sunIntensity;
        f32[15] = 0;
        f32[16] = sunColor[0]; f32[17] = sunColor[1]; f32[18] = sunColor[2]; f32[19] = 0;
        const sz = env.skyZenith ?? [0.18, 0.42, 0.82];
        const sh = env.skyHorizon ?? [0.68, 0.78, 0.90];
        const gr = env.groundColor ?? [0.22, 0.20, 0.18];
        f32[20] = sz[0]; f32[21] = sz[1]; f32[22] = sz[2]; f32[23] = 0;
        f32[24] = sh[0]; f32[25] = sh[1]; f32[26] = sh[2]; f32[27] = 0;
        f32[28] = gr[0]; f32[29] = gr[1]; f32[30] = gr[2]; f32[31] = 0;
        for (let si = 0; si < sunHere; si++) {
          const sd = sunDirections[sunStart + si];
          const o = 32 + si * 4;
          f32[o] = sd[0]; f32[o + 1] = sd[1]; f32[o + 2] = sd[2]; f32[o + 3] = 0;
        }
        device.queue.writeBuffer(uniBuf, 0, uniArr);

        const enc = device.createCommandEncoder({ label: 'bake-lighting-enc' });
        const pass = enc.beginComputePass({ label: 'bake-lighting-pass' });
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg0);
        pass.setBindGroup(1, bg1);
        pass.dispatchWorkgroups(wgCount, 1, 1);
        pass.end();
        if (bi === totalBatches - 1 && sp === sunPassCount - 1) {
          enc.copyBufferToBuffer(workBuf, 0, readBuf, 0, workByteSize);
        }
        device.queue.submit([enc.finish()]);
      }
      if (typeof device.queue.onSubmittedWorkDone === 'function') {
        await device.queue.onSubmittedWorkDone();
      }
      onProgress?.({
        phase: 'trace',
        completedVertices: Math.round((totalVerts * (bi + 1)) / totalBatches),
        totalVertices: totalVerts,
        fraction: Math.min(0.95, ((bi + 1) / totalBatches) * 0.95),
      });
    }

    checkAborted(signal);
    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    const scalePi = PI / samples;
    const invSamples = 1 / samples;
    const rawResults = [];
    let vCur = 0;
    for (let ti = 0; ti < targets.length; ti++) {
      const tgt = targets[ti];
      const vc = tgt.vertexCount;
      const irrRgb = new Float32Array(vc * 3);
      const skyVis = new Float32Array(vc);
      const sunLayersF32 = sunCount > 0 ? Array.from({ length: sunCount }, () => new Float32Array(vc * 3)) : null;
      for (let v = 0; v < vc; v++) {
        const base = (vCur * workStrideVec4) * 4;
        const p3 = v * 3;
        irrRgb[p3] = Math.max(0, mapped[base + 8] * scalePi);
        irrRgb[p3 + 1] = Math.max(0, mapped[base + 9] * scalePi);
        irrRgb[p3 + 2] = Math.max(0, mapped[base + 10] * scalePi);
        skyVis[v] = clamp(mapped[base + 11] * invSamples, 0, 1);
        if (sunLayersF32) {
          for (let si = 0; si < sunCount; si++) {
            const sBase = base + (3 + si) * 4;
            sunLayersF32[si][p3] = Math.max(0, mapped[sBase] * scalePi);
            sunLayersF32[si][p3 + 1] = Math.max(0, mapped[sBase + 1] * scalePi);
            sunLayersF32[si][p3 + 2] = Math.max(0, mapped[sBase + 2] * scalePi);
          }
        }
        vCur++;
      }
      rawResults.push({ tgt, irrRgb, skyVis, sunLayersF32 });
    }
    return rawResults;
  } finally {
    for (const r of [workBuf, uniBuf, lightsBuf, readBuf, dummyTex]) {
      try { r?.destroy(); } catch { /* temporary GPU resource already released with device */ }
    }
  }
}

// ============================================================================
// Public Orchestrator: `bakeLighting(scene, opts)`
// ============================================================================

/**
 * Bake multi-bounce indirect lighting + direct sky visibility into static scene vertices.
 *
 * Options:
 * - `backend`: `'auto' | 'gpu' | 'cpu'` (default `'auto'`: uses `device` if provided, else `'cpu'`)
 * - `device`: `GPUDevice` for GPU compute baking (enforces WebGPU 1.0 limits cleanly)
 * - `samples`: hemisphere rays per vertex (default `128`)
 * - `bounces`: maximum bounce depth (default `6`)
 * - `denoise`: surface-aware bilateral vertex denoiser (default `true`)
 * - `denoisePasses`: bilateral filter iterations (default `2`)
 * - `sunDirections`: array of `[x, y, z]` unit vectors toward sun for separate switchable bounce layers
 * - `sunIntensity`: override sun intensity used when baking sun layers (default `scene.environment.sunIntensity`)
 * - `sunColor`: override sun RGB color (default `scene.environment.sunColor`)
 * - `region`: `{ min: [x, y, z], max: [x, y, z] }` world AABB restricting which objects receive baked light
 * - `cloneSharedMeshes`: clone meshes shared by multiple objects (`true`, default) or skip with `warnOnce` (`false`)
 * - `seed`: deterministic PRNG seed (default `1337`)
 * - `onProgress`: callback `{ phase, completedVertices, totalVertices, fraction }`
 * - `signal`: `AbortSignal` for clean cancellation without mutating the scene
 * - `apply`: immediately unpack results into `mesh.attributes` & `material.vertexIrradiance` (default `true`)
 */
export async function bakeLighting(scene, opts = {}) {
  const signal = opts.signal ?? null;
  checkAborted(signal);
  if (!scene || typeof scene !== 'object') {
    throw new TypeError('bakeLighting: requires a Gelatin scene.');
  }

  const backendReq = opts.backend ?? 'auto';
  const device = opts.device ?? null;
  if (backendReq === 'gpu') {
    checkGpuBakeLimits(device);
  }
  const useGpu = backendReq === 'gpu' || (backendReq === 'auto' && device != null);
  if (useGpu) checkGpuBakeLimits(device);

  const samples = Math.max(1, Math.min(4096, (opts.samples ?? 128) | 0));
  const bounces = Math.max(0, Math.min(32, (opts.bounces ?? 6) | 0));
  const doDenoise = opts.denoise !== false;
  const denoisePasses = Math.max(0, (opts.denoisePasses ?? 2) | 0);
  const cloneSharedMeshes = opts.cloneSharedMeshes !== false;
  const seed = (opts.seed ?? 1337) >>> 0;
  const region = opts.region ?? null;
  const onProgress = typeof opts.onProgress === 'function' ? opts.onProgress : null;
  const shouldApply = opts.apply !== false;

  const env = normalizeEnvironment(scene.environment);
  const sunIntensity = Number.isFinite(opts.sunIntensity) ? Math.max(0, opts.sunIntensity) : Math.max(0, env.sunIntensity ?? 0);
  const sunColor = Array.isArray(opts.sunColor) ? opts.sunColor : (env.sunColor ?? [1, 1, 1]);

  let sunDirections = [];
  if (Array.isArray(opts.sunDirections) && opts.sunDirections.length > 0) {
    sunDirections = opts.sunDirections.map((d) => normalizeDir3(d));
  } else if (sunIntensity > 1e-5 && Array.isArray(env.sunDir)) {
    sunDirections = [normalizeDir3(env.sunDir)];
  }

  // Count mesh references across ALL scene objects so shared meshes are detected reliably.
  const objects = Array.isArray(scene.objects) ? scene.objects : [];
  const meshRefCounts = new Map();
  for (let i = 0; i < objects.length; i++) {
    const m = objects[i]?.mesh;
    if (m) meshRefCounts.set(m, (meshRefCounts.get(m) ?? 0) + 1);
  }

  // Partition static occluders (all static visible geometry) vs target objects (filtered by region + shared mesh policy).
  const staticSceneObjects = [];
  const targetDescs = [];
  let sMinX = Infinity, sMinY = Infinity, sMinZ = Infinity;
  let sMaxX = -Infinity, sMaxY = -Infinity, sMaxZ = -Infinity;

  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i];
    if (isObjectDynamic(obj)) continue;
    staticSceneObjects.push(obj);

    let wm;
    try {
      wm = entryTransform(obj, `bakeLighting("${obj.id ?? i}")`).matrix;
    } catch {
      /* degenerate object transform falls back to identity */
      wm = mat4.identity();
    }
    const localBounds = obj.mesh.bounds ?? computeBounds(obj.mesh.positions);
    const wb = transformBounds(localBounds, wm);
    if (wb.min[0] < sMinX) sMinX = wb.min[0]; if (wb.min[1] < sMinY) sMinY = wb.min[1]; if (wb.min[2] < sMinZ) sMinZ = wb.min[2];
    if (wb.max[0] > sMaxX) sMaxX = wb.max[0]; if (wb.max[1] > sMaxY) sMaxY = wb.max[1]; if (wb.max[2] > sMaxZ) sMaxZ = wb.max[2];

    if (!canReceiveBakedLighting(scene, obj)) continue;
    if (!aabbIntersectsRegion(wb, region)) continue;

    const shared = (meshRefCounts.get(obj.mesh) ?? 0) > 1;
    if (shared && !cloneSharedMeshes) {
      warnOnce(
        `bakeLighting: skipped object "${obj.id ?? i}" because it uses a shared mesh (pass cloneSharedMeshes: true to clone per object).`,
      );
      continue;
    }
    const invMatrix = mat4.invert(wm);
    targetDescs.push({
      obj,
      objectIndex: i,
      objectId: String(obj.id ?? `obj_${i}`),
      needsMeshClone: shared,
      worldMatrix: wm,
      invMatrix,
    });
  }

  if (targetDescs.length === 0) {
    const empty = {
      version: 1,
      flags: sunDirections.length > 0 ? 1 : 0,
      backend: useGpu ? 'gpu' : 'cpu',
      samples,
      bounces,
      sunIntensity,
      sunDirections,
      activeSunWeights: computeSunLayerWeights(sunDirections, { sunDir: env.sunDir }),
      entries: [],
    };
    onProgress?.({ phase: 'done', completedVertices: 0, totalVertices: 0, fraction: 1 });
    return empty;
  }

  checkAborted(signal);
  const sceneDiag = Number.isFinite(sMinX) ? Math.hypot(sMaxX - sMinX, sMaxY - sMinY, sMaxZ - sMinZ) : 10;
  const rayBias = clamp(sceneDiag * 2e-4, 1e-3, 0.015);

  // Build static-only unified CWBVH ray scene via dynamic import (worker-safe & 0 KB cold boot).
  const sceneBuffersMod = await import('../gpu/scene-buffers.mjs');
  checkAborted(signal);

  const staticSceneView = {
    objects: staticSceneObjects,
    materials: scene.materials ?? [],
    scatterLayers: opts.includeScatter === true ? (scene.scatterLayers ?? []) : [],
    textures: scene.textures,
  };
  const packedScene = sceneBuffersMod.sceneToBuffers(staticSceneView, {
    includeHidden: false,
    includeScatter: opts.includeScatter === true,
  });

  const targets = targetDescs.map((td) => {
    const built = buildTargetVertices(td.obj.mesh, td.worldMatrix, td.invMatrix, rayBias);
    return { ...td, ...built };
  });
  const staticLights = extractStaticLights(scene);

  let rawResults;
  try {
    rawResults = useGpu
      ? await runGpuBake({
        device,
        packedScene,
        targets,
        staticLights,
        sunDirections,
        sunColor,
        sunIntensity,
        env,
        samples,
        bounces,
        rayBias,
        seed,
        onProgress,
        signal,
      })
      : await runCpuBake({
        packedScene,
        traceRay: sceneBuffersMod.traceSceneRayCpu,
        targets,
        staticLights,
        sunDirections,
        sunColor,
        sunIntensity,
        env,
        samples,
        bounces,
        rayBias,
        seed,
        onProgress,
        signal,
      });
  } finally {
    packedScene.destroy();
  }

  checkAborted(signal);

  // Surface-aware bilateral vertex denoising + compact RGB9E5/SkyVis16 packing
  const entries = [];
  const pendingClones = [];
  for (let i = 0; i < rawResults.length; i++) {
    checkAborted(signal);
    const { tgt, irrRgb: rawIrr, skyVis: rawSky, sunLayersF32: rawSuns } = rawResults[i];
    let irrRgb = rawIrr;
    let skyVis = rawSky;
    let sunLayersF32 = rawSuns;

    if (doDenoise && denoisePasses > 0) {
      const den = denoiseBakedVertices(
        tgt.worldPos,
        tgt.worldNorm,
        tgt.obj.mesh.indices,
        rawIrr,
        rawSky,
        { passes: denoisePasses, sunLayersF32: rawSuns },
      );
      irrRgb = den.irrRgb;
      skyVis = den.skyVis;
      sunLayersF32 = den.sunLayersF32;
    }

    const vc = tgt.vertexCount;
    const packedStatic = new Uint32Array(vc);
    const packedSky = new Uint16Array(vc);
    for (let v = 0; v < vc; v++) {
      const p3 = v * 3;
      packedStatic[v] = packRgb9e5(irrRgb[p3], irrRgb[p3 + 1], irrRgb[p3 + 2]);
      packedSky[v] = packSkyVis16(skyVis[v]);
    }
    let packedSuns = null;
    if (sunLayersF32 && sunLayersF32.length > 0) {
      packedSuns = sunLayersF32.map((arr) => {
        const out = new Uint32Array(vc);
        for (let v = 0; v < vc; v++) {
          const p3 = v * 3;
          out[v] = packRgb9e5(arr[p3], arr[p3 + 1], arr[p3 + 2]);
        }
        return out;
      });
    }

    if (tgt.needsMeshClone) pendingClones.push(tgt.obj);
    entries.push({
      objectId: tgt.objectId,
      objectIndex: tgt.objectIndex,
      meshIndex: Number.isInteger(tgt.obj.meshIndex) ? tgt.obj.meshIndex : -1,
      vertexCount: vc,
      staticIrr: packedStatic,
      skyVis: packedSky,
      ...(packedSuns ? { sunLayers: packedSuns } : null),
    });
  }

  // Final abort check before mutating scene atomically!
  checkAborted(signal);

  const activeSunWeights = computeSunLayerWeights(sunDirections, {
    sunDir: env.sunDir,
    sunIndex: opts.sunIndex,
    sunWeights: opts.sunWeights,
  });

  if (shouldApply) {
    for (let i = 0; i < pendingClones.length; i++) {
      const obj = pendingClones[i];
      if (obj?.mesh) obj.mesh = cloneMeshForBake(obj.mesh);
    }
  }

  const result = {
    version: 1,
    flags: (sunDirections.length > 0 ? 1 : 0) | (opts.masks ? BAKED_LIGHTING_FLAG_VERTEX_MASKS : 0),
    backend: useGpu ? 'gpu' : 'cpu',
    samples,
    bounces,
    sunIntensity,
    sunDirections,
    activeSunWeights,
    entries,
  };

  if (opts.masks) {
    const maskOpts = typeof opts.masks === 'object' && opts.masks !== null ? opts.masks : {};
    const maskRes = await bakeSurfaceMasks(scene, {
      ...maskOpts,
      backend: maskOpts.backend ?? backendReq,
      device: maskOpts.device ?? device,
      samples: maskOpts.samples ?? Math.min(samples, 64),
      denoise: maskOpts.denoise ?? doDenoise,
      denoisePasses: maskOpts.denoisePasses ?? denoisePasses,
      region: maskOpts.region ?? region,
      cloneSharedMeshes: false,
      seed: maskOpts.seed ?? seed,
      signal,
      apply: shouldApply,
    });
    const byIdx = new Map();
    for (let i = 0; i < (maskRes?.entries?.length ?? 0); i++) {
      byIdx.set(maskRes.entries[i].objectIndex, maskRes.entries[i].vertexMasks);
    }
    for (let i = 0; i < entries.length; i++) {
      const vm = byIdx.get(entries[i].objectIndex);
      if (vm) entries[i].vertexMasks = vm;
    }
  }

  if (shouldApply) {
    applyBakedLightingSync(scene, result, { sunWeights: activeSunWeights });
  }

  const totalVerts = targets.reduce((acc, t) => acc + t.vertexCount, 0);
  onProgress?.({ phase: 'done', completedVertices: totalVerts, totalVertices: totalVerts, fraction: 1 });
  return result;
}

// ============================================================================
// Surface Masks Baker (`sceneAO`, `contactProximity`, `rainShelter`)
// ============================================================================

function smoothstep01(edge0, edge1, x) {
  const t = clamp((x - edge0) / Math.max(edge1 - edge0, 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

function buildTangentBasis(nx, ny, nz) {
  const ux = Math.abs(ny) > 0.92 ? 1 : 0;
  const uy = Math.abs(ny) > 0.92 ? 0 : 1;
  let tx = uy * nz;
  let ty = -ux * nz;
  let tz = ux * ny - uy * nx;
  const tl = Math.hypot(tx, ty, tz) || 1;
  tx /= tl; ty /= tl; tz /= tl;
  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;
  return [tx, ty, tz, bx, by, bz];
}

/** Surface-aware bilateral denoiser for per-vertex `[sceneAO, contactProximity, rainShelter]` masks. */
export function denoiseSurfaceMasks(positions, normals, indices, masksF32, opts = {}) {
  const vc = Math.floor((positions?.length ?? 0) / 3);
  if (vc <= 1 || !masksF32) return masksF32;
  const passes = Math.max(0, (opts.passes ?? 2) | 0);
  if (passes === 0) return masksF32;

  const normalCosMin = opts.normalCosMin ?? 0.90;
  const denoiseContact = Boolean(opts.denoiseContact);
  const adjSets = Array.from({ length: vc }, () => new Set());
  const triCount = indices ? ((indices.length / 3) | 0) : ((vc / 3) | 0);
  for (let t = 0; t < triCount; t++) {
    const a = indices ? indices[t * 3] : t * 3;
    const b = indices ? indices[t * 3 + 1] : t * 3 + 1;
    const c = indices ? indices[t * 3 + 2] : t * 3 + 2;
    if (a >= vc || b >= vc || c >= vc) continue;
    adjSets[a].add(b); adjSets[a].add(c);
    adjSets[b].add(a); adjSets[b].add(c);
    adjSets[c].add(a); adjSets[c].add(b);
  }
  const adj = adjSets.map((s) => Array.from(s));
  const avgEdge = new Float32Array(vc);
  for (let i = 0; i < vc; i++) {
    const nbs = adj[i];
    if (nbs.length === 0) { avgEdge[i] = 1; continue; }
    let sum = 0;
    const ix = positions[i * 3], iy = positions[i * 3 + 1], iz = positions[i * 3 + 2];
    for (let k = 0; k < nbs.length; k++) {
      const j = nbs[k];
      sum += Math.hypot(positions[j * 3] - ix, positions[j * 3 + 1] - iy, positions[j * 3 + 2] - iz);
    }
    avgEdge[i] = Math.max(sum / nbs.length, 1e-4);
  }

  let cur = new Float32Array(masksF32);
  let nxt = new Float32Array(vc * 3);
  for (let p = 0; p < passes; p++) {
    for (let i = 0; i < vc; i++) {
      const nbs = adj[i], i3 = i * 3;
      const px = positions[i3], py = positions[i3 + 1], pz = positions[i3 + 2];
      const nx = normals[i3], ny = normals[i3 + 1], nz = normals[i3 + 2];
      const ao0 = cur[i3], cp0 = cur[i3 + 1], rs0 = cur[i3 + 2];
      const sigmaSp = Math.max(avgEdge[i] * 1.15, 1e-4);
      const invSp2 = 1 / (2 * sigmaSp * sigmaSp);
      const sigmaPl = Math.max(avgEdge[i] * 0.08, 0.01);
      const invPl2 = 1 / (sigmaPl * sigmaPl);

      let wAoSum = 1, aoSum = ao0;
      let wRsSum = 1, rsSum = rs0;
      let wCpSum = 1, cpSum = cp0;

      for (let k = 0; k < nbs.length; k++) {
        const j = nbs[k], j3 = j * 3;
        const nDot = nx * normals[j3] + ny * normals[j3 + 1] + nz * normals[j3 + 2];
        if (nDot < normalCosMin) continue;
        const dx = positions[j3] - px, dy = positions[j3 + 1] - py, dz = positions[j3 + 2] - pz;
        const dist2 = dx * dx + dy * dy + dz * dz;
        const planeD = Math.abs(dx * nx + dy * ny + dz * nz);
        if (planeD > sigmaPl * 3.0) continue;
        const wSp = Math.exp(-dist2 * invSp2 - planeD * planeD * invPl2);
        if (wSp <= 1e-5) continue;

        const dAo = cur[j3] - ao0;
        const wAo = wSp * Math.exp(-(dAo * dAo) / 0.04);
        wAoSum += wAo; aoSum += cur[j3] * wAo;

        const dRs = cur[j3 + 2] - rs0;
        const wRs = wSp * Math.exp(-(dRs * dRs) / 0.04);
        wRsSum += wRs; rsSum += cur[j3 + 2] * wRs;

        if (denoiseContact) {
          const dCp = cur[j3 + 1] - cp0;
          const wCp = wSp * Math.exp(-(dCp * dCp) / 0.015);
          wCpSum += wCp; cpSum += cur[j3 + 1] * wCp;
        }
      }
      nxt[i3] = clamp(aoSum / wAoSum, 0, 1);
      nxt[i3 + 1] = denoiseContact ? clamp(cpSum / wCpSum, 0, 1) : cp0;
      nxt[i3 + 2] = clamp(rsSum / wRsSum, 0, 1);
    }
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  return cur;
}

async function runCpuMasksBake({
  packedScene,
  contactPackedScene,
  traceRay,
  targets,
  aoSamples,
  rainSamples,
  contactSamples,
  aoRadius,
  maxContactDist,
  rainDir,
  rainCosMax,
  seed,
  onProgress,
  signal,
}) {
  const totalVerts = targets.reduce((acc, t) => acc + t.vertexCount, 0);
  const aoFadeStart = aoRadius * 0.6;
  const [rTx, rTy, rTz, rBx, rBy, rBz] = buildTangentBasis(rainDir[0], rainDir[1], rainDir[2]);
  const nRing = Math.max(16, contactSamples >> 1);
  const nHemi = Math.max(0, contactSamples - nRing);

  let doneVerts = 0;
  let lastReport = 0;
  const report = (force = false) => {
    if (!onProgress) return;
    if (!force && doneVerts - lastReport < Math.max(16, Math.floor(totalVerts / 16))) return;
    lastReport = doneVerts;
    onProgress({
      phase: 'trace',
      completedVertices: doneVerts,
      totalVertices: totalVerts,
      fraction: totalVerts > 0 ? Math.min(0.95, (doneVerts / totalVerts) * 0.95) : 0.95,
    });
  };
  report(true);

  const rawResults = [];
  for (let ti = 0; ti < targets.length; ti++) {
    const tgt = targets[ti];
    const vc = tgt.vertexCount;
    const masksF32 = new Float32Array(vc * 3);

    for (let v = 0; v < vc; v++) {
      if ((v & 15) === 0) checkAborted(signal);
      const p3 = v * 3;
      const orig = [tgt.rayOrig[p3], tgt.rayOrig[p3 + 1], tgt.rayOrig[p3 + 2]];
      const nx = tgt.worldNorm[p3], ny = tgt.worldNorm[p3 + 1], nz = tgt.worldNorm[p3 + 2];

      const rng = makeRng(((ti + 1) * 73856093) ^ ((v + 1) * 19349663) ^ (seed * 83492791));
      const rotA1 = rng(), rotA2 = rng();
      const rotR1 = rng(), rotR2 = rng();
      const rotC1 = rng(), rotC2 = rng();

      // 1. sceneAO: cosine-weighted upper-hemisphere occlusion within aoRadius
      let aoOcc = 0;
      for (let s = 0; s < aoSamples; s++) {
        const u1 = ((s + 0.5) / aoSamples + rotA1) % 1;
        const u2 = (s * 0.6180339887498949 + rotA2) % 1;
        const rd = cosineHemiDir(nx, ny, nz, u1, u2);
        const hit = traceRay(packedScene, orig, rd, aoRadius, false);
        if (hit.hit) aoOcc += 1 - smoothstep01(aoFadeStart, aoRadius, hit.t);
      }
      const sceneAO = clamp(1 - aoOcc / aoSamples, 0, 1);

      // 2. rainShelter: upward cone around rainDir
      let rainBlocked = 0;
      for (let s = 0; s < rainSamples; s++) {
        const u1 = ((s + 0.5) / rainSamples + rotR1) % 1;
        const u2 = (s * 0.6180339887498949 + rotR2) % 1;
        const cosTh = rainCosMax + (1 - rainCosMax) * u1;
        const sinTh = Math.sqrt(Math.max(0, 1 - cosTh * cosTh));
        const phi = TWO_PI * u2;
        const cp = Math.cos(phi), sp = Math.sin(phi);
        let dx = rTx * (sinTh * cp) + rBx * (sinTh * sp) + rainDir[0] * cosTh;
        let dy = rTy * (sinTh * cp) + rBy * (sinTh * sp) + rainDir[1] * cosTh;
        let dz = rTz * (sinTh * cp) + rBz * (sinTh * sp) + rainDir[2] * cosTh;
        const dl = Math.hypot(dx, dy, dz) || 1;
        dx /= dl; dy /= dl; dz /= dl;
        if (dx * nx + dy * ny + dz * nz <= 0) {
          rainBlocked++;
        } else {
          const occ = traceRay(packedScene, orig, [dx, dy, dz], 1e18, true);
          if (occ.hit) rainBlocked++;
        }
      }
      const rainShelter = clamp(rainBlocked / rainSamples, 0, 1);

      // 3. contactProximity: short solid-only rays (low-elevation grazing ring + upper hemisphere)
      let minDist = maxContactDist;
      let backHits = 0;
      let totalRays = 0;
      if (contactPackedScene && contactPackedScene.instanceCount > 0) {
        const [nTx, nTy, nTz, nBx, nBy, nBz] = buildTangentBasis(nx, ny, nz);
        for (let s = 0; s < nRing; s++) {
          const phi = TWO_PI * (((s + 0.5) / nRing + rotC1) % 1);
          const sinEl = 0.04 + 0.12 * ((s * 0.6180339887498949 + rotC2) % 1);
          const cosEl = Math.sqrt(Math.max(0, 1 - sinEl * sinEl));
          const cp = Math.cos(phi), sp = Math.sin(phi);
          let dx = nTx * (cosEl * cp) + nBx * (cosEl * sp) + nx * sinEl;
          let dy = nTy * (cosEl * cp) + nBy * (cosEl * sp) + ny * sinEl;
          let dz = nTz * (cosEl * cp) + nBz * (cosEl * sp) + nz * sinEl;
          const dl = Math.hypot(dx, dy, dz) || 1;
          dx /= dl; dy /= dl; dz /= dl;
          const hit = traceRay(contactPackedScene, orig, [dx, dy, dz], maxContactDist, false);
          totalRays++;
          if (hit.hit) {
            if (hit.t < minDist) minDist = hit.t;
            if (hit.normal[0] * dx + hit.normal[1] * dy + hit.normal[2] * dz > 0) backHits++;
          }
        }
        for (let s = 0; s < nHemi; s++) {
          const u1 = ((s + 0.5) / nHemi + rotC2) % 1;
          const u2 = (s * 0.6180339887498949 + rotC1) % 1;
          const cosTh = 0.16 + 0.84 * u1;
          const sinTh = Math.sqrt(Math.max(0, 1 - cosTh * cosTh));
          const phi = TWO_PI * u2;
          const cp = Math.cos(phi), sp = Math.sin(phi);
          let dx = nTx * (sinTh * cp) + nBx * (sinTh * sp) + nx * cosTh;
          let dy = nTy * (sinTh * cp) + nBy * (sinTh * sp) + ny * cosTh;
          let dz = nTz * (sinTh * cp) + nBz * (sinTh * sp) + nz * cosTh;
          const dl = Math.hypot(dx, dy, dz) || 1;
          dx /= dl; dy /= dl; dz /= dl;
          const hit = traceRay(contactPackedScene, orig, [dx, dy, dz], maxContactDist, false);
          totalRays++;
          if (hit.hit) {
            if (hit.t < minDist) minDist = hit.t;
            if (hit.normal[0] * dx + hit.normal[1] * dy + hit.normal[2] * dz > 0) backHits++;
          }
        }
        if (totalRays > 0 && backHits >= totalRays * 0.85) minDist = 0;
      }
      const contactProximity = clamp(minDist / maxContactDist, 0, 1);

      masksF32[p3] = sceneAO;
      masksF32[p3 + 1] = contactProximity;
      masksF32[p3 + 2] = rainShelter;

      doneVerts++;
      report(false);
    }
    rawResults.push({ tgt, masksF32 });
  }
  return rawResults;
}

async function runGpuMasksBake({
  device,
  packedScene,
  contactPackedScene,
  targets,
  aoSamples,
  rainSamples,
  contactSamples,
  aoRadius,
  maxContactDist,
  rainDir,
  rainCosMax,
  rayBias,
  seed,
  onProgress,
  signal,
}) {
  checkGpuBakeLimits(device);
  checkAborted(signal);

  const totalVerts = targets.reduce((acc, t) => acc + t.vertexCount, 0);
  const workStrideVec4 = 3;
  const workFloats = Math.max(workStrideVec4 * 4, totalVerts * workStrideVec4 * 4);
  const workData = new Float32Array(workFloats);
  let cursor = 0;
  for (let ti = 0; ti < targets.length; ti++) {
    const tgt = targets[ti];
    for (let v = 0; v < tgt.vertexCount; v++) {
      const base = cursor * workStrideVec4 * 4;
      const p3 = v * 3;
      workData[base] = tgt.rayOrig[p3];
      workData[base + 1] = tgt.rayOrig[p3 + 1];
      workData[base + 2] = tgt.rayOrig[p3 + 2];
      workData[base + 3] = rayBias;
      workData[base + 4] = tgt.worldNorm[p3];
      workData[base + 5] = tgt.worldNorm[p3 + 1];
      workData[base + 6] = tgt.worldNorm[p3 + 2];
      workData[base + 7] = 0;
      workData[base + 8] = 1.0;
      workData[base + 9] = 1.0;
      workData[base + 10] = 0.0;
      workData[base + 11] = 1.0;
      cursor++;
    }
  }

  const sameScene = contactPackedScene === packedScene;
  const gpuScene = packedScene.uploadToGpu(device);
  const gpuContact = sameScene ? gpuScene : (contactPackedScene && contactPackedScene.instanceCount > 0 ? contactPackedScene.uploadToGpu(device) : null);

  const C = GPUShaderStage.COMPUTE;
  const bgl0 = device.createBindGroupLayout({
    label: 'bake-masks-scene-bgl',
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
    ],
  });
  const bgl1 = device.createBindGroupLayout({
    label: 'bake-masks-work-bgl',
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, buffer: { type: 'storage' } },
      { binding: 2, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 3, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 4, visibility: C, sampler: { type: 'filtering' } },
      { binding: 5, visibility: C, buffer: { type: 'uniform' } },
    ],
  });

  const pipe = device.createComputePipeline({
    label: 'bake-masks-compute',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] }),
    compute: {
      module: device.createShaderModule({ label: 'bake-masks-wgsl', code: BAKE_LIGHTING_WGSL }),
      entryPoint: 'cs_bake_masks',
    },
  });

  let dummyTex = null;
  let albedoView = gpuScene.albedoView;
  let extAlbedoView = gpuScene.extAlbedoView ?? albedoView;
  let texSampler = gpuScene.texSampler;
  if (!albedoView) {
    dummyTex = device.createTexture({
      label: 'bake-masks-dummy-albedo',
      size: [1, 1, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: dummyTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]);
    albedoView = dummyTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1 });
    extAlbedoView = albedoView;
  }
  if (!texSampler) {
    texSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  }

  const workByteSize = Math.max(16, workData.byteLength);
  const workBuf = device.createBuffer({
    label: 'bake-masks-work',
    size: workByteSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(workBuf, 0, workData);

  const uniBytes = (8 + MAX_GPU_SUN_LAYERS_PER_PASS) * 16;
  const uniBuf = device.createBuffer({
    label: 'bake-masks-uniforms',
    size: uniBytes,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const lightsBuf = device.createBuffer({
    label: 'bake-masks-lights-stub',
    size: MAX_GPU_STATIC_LIGHTS * 16 * 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const readBuf = device.createBuffer({
    label: 'bake-masks-readback',
    size: workByteSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  const makeBg0 = (gs) => device.createBindGroup({
    layout: bgl0,
    entries: [
      { binding: 0, resource: { buffer: gs.vertexBuffer } },
      { binding: 1, resource: { buffer: gs.indexBuffer } },
      { binding: 2, resource: { buffer: gs.materialBuffer } },
      { binding: 3, resource: { buffer: gs.blasNodesBuffer } },
      { binding: 4, resource: { buffer: gs.blasTriIndicesBuffer } },
      { binding: 5, resource: { buffer: gs.tlasNodesBuffer } },
      { binding: 6, resource: { buffer: gs.instancesBuffer } },
    ],
  });
  const bg0Main = makeBg0(gpuScene);
  const bg0Contact = gpuContact ? (sameScene ? bg0Main : makeBg0(gpuContact)) : null;
  const bg1 = device.createBindGroup({
    layout: bgl1,
    entries: [
      { binding: 0, resource: { buffer: uniBuf } },
      { binding: 1, resource: { buffer: workBuf } },
      { binding: 2, resource: albedoView },
      { binding: 3, resource: extAlbedoView },
      { binding: 4, resource: texSampler },
      { binding: 5, resource: { buffer: lightsBuf } },
    ],
  });

  const wgCount = Math.max(1, Math.ceil(totalVerts / 64));
  const dispatchMaskPass = async (bg0, instCount, passFlags, copyOut) => {
    const uniArr = new ArrayBuffer(uniBytes);
    const u32 = new Uint32Array(uniArr);
    const f32 = new Float32Array(uniArr);
    u32[0] = totalVerts >>> 0;
    u32[1] = instCount >>> 0;
    u32[2] = aoSamples >>> 0;
    u32[3] = rainSamples >>> 0;
    u32[4] = contactSamples >>> 0;
    u32[5] = passFlags >>> 0;
    u32[6] = 0;
    u32[7] = seed >>> 0;
    u32[8] = workStrideVec4 >>> 0;
    f32[12] = rayBias;
    f32[13] = aoRadius;
    f32[14] = maxContactDist;
    f32[15] = rainCosMax;
    f32[16] = rainDir[0]; f32[17] = rainDir[1]; f32[18] = rainDir[2]; f32[19] = 0;
    device.queue.writeBuffer(uniBuf, 0, uniArr);

    const enc = device.createCommandEncoder({ label: 'bake-masks-enc' });
    const pass = enc.beginComputePass({ label: 'bake-masks-pass' });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg0);
    pass.setBindGroup(1, bg1);
    pass.dispatchWorkgroups(wgCount, 1, 1);
    pass.end();
    if (copyOut) enc.copyBufferToBuffer(workBuf, 0, readBuf, 0, workByteSize);
    device.queue.submit([enc.finish()]);
    if (typeof device.queue.onSubmittedWorkDone === 'function') {
      await device.queue.onSubmittedWorkDone();
    }
  };

  try {
    onProgress?.({ phase: 'trace', completedVertices: 0, totalVertices: totalVerts, fraction: 0 });
    if (sameScene && bg0Contact) {
      await dispatchMaskPass(bg0Main, packedScene.instanceCount, 3, true);
    } else if (bg0Contact) {
      await dispatchMaskPass(bg0Main, packedScene.instanceCount, 1, false);
      onProgress?.({ phase: 'trace', completedVertices: Math.round(totalVerts * 0.5), totalVertices: totalVerts, fraction: 0.48 });
      checkAborted(signal);
      await dispatchMaskPass(bg0Contact, contactPackedScene.instanceCount, 2, true);
    } else {
      await dispatchMaskPass(bg0Main, packedScene.instanceCount, 1, true);
    }
    onProgress?.({ phase: 'trace', completedVertices: totalVerts, totalVertices: totalVerts, fraction: 0.95 });

    checkAborted(signal);
    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    const rawResults = [];
    let vCur = 0;
    for (let ti = 0; ti < targets.length; ti++) {
      const tgt = targets[ti];
      const vc = tgt.vertexCount;
      const masksF32 = new Float32Array(vc * 3);
      for (let v = 0; v < vc; v++) {
        const base = vCur * workStrideVec4 * 4;
        const p3 = v * 3;
        masksF32[p3] = clamp(mapped[base + 8], 0, 1);
        masksF32[p3 + 1] = clamp(mapped[base + 9], 0, 1);
        masksF32[p3 + 2] = clamp(mapped[base + 10], 0, 1);
        vCur++;
      }
      rawResults.push({ tgt, masksF32 });
    }
    return rawResults;
  } finally {
    for (const r of [workBuf, uniBuf, lightsBuf, readBuf, dummyTex]) {
      try { r?.destroy(); } catch { /* temporary GPU resource already released with device */ }
    }
  }
}

/**
 * Bake per-vertex `sceneAO`, `contactProximity`, and `rainShelter` surface masks into static scene meshes
 * (`mesh.surfaceMasks` as compact `Uint8Array(vc * 4)` — zero collision with `mesh.attributes` / `vertexIrradiance`).
 */
export async function bakeSurfaceMasks(scene, opts = {}) {
  const signal = opts.signal ?? null;
  checkAborted(signal);
  if (!scene || typeof scene !== 'object') {
    throw new TypeError('bakeSurfaceMasks: requires a Gelatin scene.');
  }

  const backendReq = opts.backend ?? 'auto';
  const device = opts.device ?? null;
  if (backendReq === 'gpu') checkGpuBakeLimits(device);
  const useGpu = backendReq === 'gpu' || (backendReq === 'auto' && device != null);
  if (useGpu) checkGpuBakeLimits(device);

  const samples = Math.max(1, Math.min(2048, (opts.samples ?? 64) | 0));
  const aoSamples = Math.max(1, Math.min(2048, (opts.aoSamples ?? samples) | 0));
  const rainSamples = Math.max(1, Math.min(256, (opts.rainSamples ?? Math.min(samples, 32)) | 0));
  const contactSamples = Math.max(16, Math.min(256, (opts.contactSamples ?? Math.max(32, Math.min(samples, 64))) | 0));
  const aoRadius = Number.isFinite(opts.aoRadius) ? Math.max(0.05, opts.aoRadius) : 4.0;
  const maxContactDist = Number.isFinite(opts.maxContactDist) ? Math.max(0.05, opts.maxContactDist) : 1.0;
  const rainDir = normalizeDir3(opts.rainDir ?? [0, 1, 0], [0, 1, 0]);
  const rainAngleDeg = Number.isFinite(opts.rainAngleDeg) ? clamp(opts.rainAngleDeg, 0, 85) : 15;
  const rainCosMax = Math.cos((rainAngleDeg * PI) / 180);
  const doDenoise = opts.denoise !== false;
  const denoisePasses = Math.max(0, (opts.denoisePasses ?? 2) | 0);
  const cloneSharedMeshes = opts.cloneSharedMeshes !== false;
  const seed = (opts.seed ?? 1337) >>> 0;
  const region = opts.region ?? null;
  const onProgress = typeof opts.onProgress === 'function' ? opts.onProgress : null;
  const shouldApply = opts.apply !== false;

  const objects = Array.isArray(scene.objects) ? scene.objects : [];
  const meshRefCounts = new Map();
  for (let i = 0; i < objects.length; i++) {
    const m = objects[i]?.mesh;
    if (m) meshRefCounts.set(m, (meshRefCounts.get(m) ?? 0) + 1);
  }

  const staticSceneObjects = [];
  const solidContactObjects = [];
  const targetDescs = [];
  let sMinX = Infinity, sMinY = Infinity, sMinZ = Infinity;
  let sMaxX = -Infinity, sMaxY = -Infinity, sMaxZ = -Infinity;

  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i];
    if (isObjectDynamic(obj)) continue;
    staticSceneObjects.push(obj);
    if (isSolidContactOccluder(scene, obj)) solidContactObjects.push(obj);

    let wm;
    try {
      wm = entryTransform(obj, `bakeSurfaceMasks("${obj.id ?? i}")`).matrix;
    } catch {
      /* degenerate object transform falls back to identity */
      wm = mat4.identity();
    }
    const localBounds = obj.mesh.bounds ?? computeBounds(obj.mesh.positions);
    const wb = transformBounds(localBounds, wm);
    if (wb.min[0] < sMinX) sMinX = wb.min[0]; if (wb.min[1] < sMinY) sMinY = wb.min[1]; if (wb.min[2] < sMinZ) sMinZ = wb.min[2];
    if (wb.max[0] > sMaxX) sMaxX = wb.max[0]; if (wb.max[1] > sMaxY) sMaxY = wb.max[1]; if (wb.max[2] > sMaxZ) sMaxZ = wb.max[2];

    if (!canReceiveBakedLighting(scene, obj)) continue;
    if (!aabbIntersectsRegion(wb, region)) continue;

    const shared = (meshRefCounts.get(obj.mesh) ?? 0) > 1;
    if (shared && !cloneSharedMeshes) {
      warnOnce(
        `bakeSurfaceMasks: skipped object "${obj.id ?? i}" because it uses a shared mesh (pass cloneSharedMeshes: true to clone per object).`,
      );
      continue;
    }
    targetDescs.push({
      obj,
      objectIndex: i,
      objectId: String(obj.id ?? `obj_${i}`),
      needsMeshClone: shared,
      worldMatrix: wm,
      invMatrix: mat4.invert(wm),
    });
  }

  if (targetDescs.length === 0) {
    const empty = {
      version: 1,
      flags: BAKED_LIGHTING_FLAG_VERTEX_MASKS,
      backend: useGpu ? 'gpu' : 'cpu',
      samples,
      aoRadius,
      maxContactDist,
      rainAngleDeg,
      clonedMeshes: 0,
      entries: [],
    };
    onProgress?.({ phase: 'done', completedVertices: 0, totalVertices: 0, fraction: 1 });
    return empty;
  }

  checkAborted(signal);
  const sceneDiag = Number.isFinite(sMinX) ? Math.hypot(sMaxX - sMinX, sMaxY - sMinY, sMaxZ - sMinZ) : 10;
  const rayBias = clamp(sceneDiag * 2e-4, 1e-3, 0.01);

  const sceneBuffersMod = await import('../gpu/scene-buffers.mjs');
  checkAborted(signal);

  const includeScatterForAo = opts.includeScatter === true;
  const packedScene = sceneBuffersMod.sceneToBuffers({
    objects: staticSceneObjects,
    materials: scene.materials ?? [],
    scatterLayers: includeScatterForAo ? (scene.scatterLayers ?? []) : [],
    textures: scene.textures,
  }, { includeHidden: false, includeScatter: includeScatterForAo });

  // Solid-only contact CWBVH: NEVER includes scatterLayers or cutout/wind/foliage objects!
  const sameContactScene = !includeScatterForAo && solidContactObjects.length === staticSceneObjects.length;
  const contactPackedScene = sameContactScene
    ? packedScene
    : (solidContactObjects.length > 0
      ? sceneBuffersMod.sceneToBuffers({
        objects: solidContactObjects,
        materials: scene.materials ?? [],
        scatterLayers: [],
        textures: scene.textures,
      }, { includeHidden: false, includeScatter: false })
      : null);

  const targets = targetDescs.map((td) => ({
    ...td,
    ...buildTargetVertices(td.obj.mesh, td.worldMatrix, td.invMatrix, rayBias),
  }));

  let rawResults;
  try {
    rawResults = useGpu
      ? await runGpuMasksBake({
        device,
        packedScene,
        contactPackedScene,
        targets,
        aoSamples,
        rainSamples,
        contactSamples,
        aoRadius,
        maxContactDist,
        rainDir,
        rainCosMax,
        rayBias,
        seed,
        onProgress,
        signal,
      })
      : await runCpuMasksBake({
        packedScene,
        contactPackedScene,
        traceRay: sceneBuffersMod.traceSceneRayCpu,
        targets,
        aoSamples,
        rainSamples,
        contactSamples,
        aoRadius,
        maxContactDist,
        rainDir,
        rainCosMax,
        seed,
        onProgress,
        signal,
      });
  } finally {
    if (contactPackedScene && contactPackedScene !== packedScene) contactPackedScene.destroy();
    packedScene.destroy();
  }

  checkAborted(signal);

  const entries = [];
  const pendingClones = [];
  for (let i = 0; i < rawResults.length; i++) {
    checkAborted(signal);
    const { tgt, masksF32: rawMasks } = rawResults[i];
    const masksF32 = doDenoise && denoisePasses > 0
      ? denoiseSurfaceMasks(tgt.worldPos, tgt.worldNorm, tgt.obj.mesh.indices, rawMasks, { passes: denoisePasses, denoiseContact: Boolean(opts.denoiseContact) })
      : rawMasks;

    const vc = tgt.vertexCount;
    const packed = new Uint8Array(vc * 4);
    for (let v = 0; v < vc; v++) {
      const p3 = v * 3, p4 = v * 4;
      packed[p4] = clamp(Math.round(masksF32[p3] * 255), 0, 255);
      packed[p4 + 1] = clamp(Math.round(masksF32[p3 + 1] * 255), 0, 255);
      packed[p4 + 2] = clamp(Math.round(masksF32[p3 + 2] * 255), 0, 255);
      packed[p4 + 3] = 255;
    }

    if (tgt.needsMeshClone) pendingClones.push(tgt.obj);
    entries.push({
      objectId: tgt.objectId,
      objectIndex: tgt.objectIndex,
      meshIndex: Number.isInteger(tgt.obj.meshIndex) ? tgt.obj.meshIndex : -1,
      vertexCount: vc,
      vertexMasks: packed,
    });
  }

  checkAborted(signal);

  let clonedMeshes = 0;
  if (shouldApply) {
    for (let i = 0; i < pendingClones.length; i++) {
      const obj = pendingClones[i];
      if (obj?.mesh) { obj.mesh = cloneMeshForBake(obj.mesh); clonedMeshes++; }
    }
  }

  const result = {
    version: 1,
    flags: BAKED_LIGHTING_FLAG_VERTEX_MASKS,
    backend: useGpu ? 'gpu' : 'cpu',
    samples,
    aoRadius,
    maxContactDist,
    rainAngleDeg,
    clonedMeshes,
    entries,
  };

  if (shouldApply) {
    applySurfaceMasksSync(scene, result);
  }

  const totalVerts = targets.reduce((acc, t) => acc + t.vertexCount, 0);
  onProgress?.({ phase: 'done', completedVertices: totalVerts, totalVertices: totalVerts, fraction: 1 });
  return result;
}

export { applyBakedLightingSync as applyBakedLighting, applySurfaceMasksSync as applySurfaceMasks, setBakedSunLayerSync as setBakedSunLayer };
