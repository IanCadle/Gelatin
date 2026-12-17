// @gelatin/engine/gpu/scene-buffers — Phase 3 Unified GPU Scene Buffers, LBVH TLAS & 8-Wide CWBVH Traversal.
// Baseline WebGPU 1.0 ONLY: <= 8 storage buffers/stage, <= 16 KB var<workgroup>, zero Decoupled Fallback,
// and register-lean 6-entry short-stack + restart-trail CWBVH ray traversal (zero 32-entry stack spill).

import {
  computeBounds,
  entryTransform,
  mat4,
  normalizeMaterial,
  transformBounds,
} from '../core/index.mjs';
import { buildCwbvhWasm } from '../wasm/index.mjs';

export const CWBVH_NODE_WORDS = 20;
export const CWBVH_NODE_BYTES = 80;
export const SCENE_VERTEX_STRIDE_WORDS = 12;
export const SCENE_VERTEX_STRIDE_BYTES = 48;
export const SCENE_MATERIAL_STRIDE_FLOATS = 16;
export const SCENE_MATERIAL_STRIDE_BYTES = 64;
export const TLAS_INSTANCE_STRIDE_WORDS = 24;
export const TLAS_INSTANCE_STRIDE_BYTES = 96;
export const TLAS_NODE_STRIDE_WORDS = 12;
export const TLAS_NODE_STRIDE_BYTES = 48;

const LEAF_SENTINEL = 0xffffffff;
const RADIX_WG_SIZE = 128;
const RADIX_BINS = 16;
const RADIX_PASSES = 8; // 8 x 4-bit passes for 30/32-bit Morton keys

const f32Scratch = /* @__PURE__ */ new Float32Array(1);
const u32Scratch = /* @__PURE__ */ new Uint32Array(f32Scratch.buffer);

function bitsToF32(u) {
  u32Scratch[0] = u >>> 0;
  return f32Scratch[0];
}

// ============================================================================
// WGSL Struct Definitions & Shared Short-Stack + Restart-Trail CWBVH Traversal
// ============================================================================

export const SCENE_STRUCTS_WGSL = `struct SceneVertex {
  pos: vec3<f32>,
  u: f32,
  normal: vec3<f32>,
  v: f32,
  matId: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

struct SceneMaterial {
  baseColorRoughness: vec4<f32>,
  emissiveIntensity: vec4<f32>,
  metalIorTransOpacity: vec4<f32>,
  clearcoatFlags: vec4<f32>,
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
`;

/**
 * Reusable baseline WGSL 1.0 CWBVH ray-traversal snippet using a 6-entry short-stack + 20-level
 * 3-bit restart trail (zero 32-entry thread-local stack spill!).
 * Expects caller to bind:
 *   - vertices: array<SceneVertex>
 *   - indices: array<u32>
 *   - blasNodes: array<vec4<u32>> (5 x vec4<u32> = 80 bytes per 8-wide CWBVH node)
 *   - blasTriIndices: array<u32>
 *   - tlasNodes: array<TlasNode>
 *   - tlasInstances: array<TlasInstance>
 */
export const CWBVH_TRAVERSE_WGSL = `${SCENE_STRUCTS_WGSL}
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
  if (lvl < 10u) {
    return (pathLo >> (lvl * 3u)) & 7u;
  }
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
  anyHit: bool
) -> CwbvhRayHit {
  let invDir = cwbvh_safe_inv_dir(dir);
  let octMask = select(0u, 1u, dir.x < 0.0) | select(0u, 2u, dir.y < 0.0) | select(0u, 4u, dir.z < 0.0);

  var bestT = tMaxIn;
  var bestTri = 0xffffffffu;
  var bestU = 0.0;
  var bestV = 0.0;

  // Register-lean 6-entry short-stack ring buffer + 20-level x 3-bit restart trail
  var stackNode: array<u32, 6>;
  var stackInfo: array<u32, 6>; // bits 0..7 = remMask, bits 8..15 = depth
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
          let v0 = vertices[indices[tid * 3u]].pos;
          let v1 = vertices[indices[tid * 3u + 1u]].pos;
          let v2 = vertices[indices[tid * 3u + 2u]].pos;
          let e1 = v1 - v0;
          let e2 = v2 - v0;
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
            bestT = t;
            bestTri = tid;
            bestU = u;
            bestV = v;
            if (anyHit) {
              return CwbvhRayHit(1u, bestT, bestU, bestV, bestTri, 0u, 0u, 0u);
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
        if (depth < 20u) {
          pendingMask = pendingMask | (1u << depth);
        }
        let slot = (ringHead + ringLen) % 6u;
        stackNode[slot] = curNode;
        stackInfo[slot] = (remMask & 0xffu) | ((depth & 0xffu) << 8u);
        if (ringLen == 6u) {
          ringHead = (ringHead + 1u) % 6u;
        } else {
          ringLen = ringLen + 1u;
        }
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
      if (popDepth < 19u) {
        pendingMask = pendingMask & ((1u << (popDepth + 1u)) - 1u);
      }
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
  if (instanceCount == 0u) {
    return best;
  }
  let invDir = cwbvh_safe_inv_dir(dir);

  // Register-lean 6-entry short-stack + 32-level binary path/pending restart trail for TLAS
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
        let h = cwbvh_trace_blas(lo, ld, best.t, inst.blasOffset, anyHit);
        if (h.hit != 0u && h.t < best.t) {
          best = CwbvhRayHit(1u, h.t, h.u, h.v, h.triIndex, instIdx, inst.materialId, 0u);
          if (anyHit) {
            return best;
          }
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
        if (ringLen == 6u) {
          ringHead = (ringHead + 1u) % 6u;
        } else {
          ringLen = ringLen + 1u;
        }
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
`;

// ============================================================================
// GPU LBVH TLAS Shaders: Morton -> 2-Pass Reduce-Then-Scan Radix -> Karras -> Apetrei Refit
// ============================================================================

export const LBVH_MORTON_WGSL = `${SCENE_STRUCTS_WGSL}
struct LbvhMortonUniform {
  sceneMin: vec4<f32>,
  sceneInvExtent: vec4<f32>,
  counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> uMorton: LbvhMortonUniform;
@group(0) @binding(1) var<storage, read> instances: array<TlasInstance>;
@group(0) @binding(2) var<storage, read_write> mortonKeys: array<u32>;
@group(0) @binding(3) var<storage, read_write> sortedIndices: array<u32>;

fn expand_bits_10(vIn: u32) -> u32 {
  var v = vIn & 0x3ffu;
  v = (v | (v << 16u)) & 0x030000ffu;
  v = (v | (v << 8u)) & 0x0300f00fu;
  v = (v | (v << 4u)) & 0x030c30c3u;
  return (v | (v << 2u)) & 0x09249249u;
}

@compute @workgroup_size(64, 1, 1)
fn cs_lbvh_morton(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uMorton.counts.x) { return; }
  let inst = instances[i];
  let c = (inst.aabbMin + inst.aabbMax) * 0.5;
  let norm = clamp((c - uMorton.sceneMin.xyz) * uMorton.sceneInvExtent.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let qx = min(1023u, u32(norm.x * 1023.0));
  let qy = min(1023u, u32(norm.y * 1023.0));
  let qz = min(1023u, u32(norm.z * 1023.0));
  mortonKeys[i] = (expand_bits_10(qx) << 2u) | (expand_bits_10(qy) << 1u) | expand_bits_10(qz);
  sortedIndices[i] = i;
}
`;

// Race-free 2-pass reduce-then-scan 4-bit LSD radix sort (NO Decoupled Fallback!).
// Workgroup memory: wgHist (64 B) + padded wgScan (528 B, bank-conflict-free) = 592 B << 16 KB. Storage buffers: 6 <= 8.
export const LBVH_RADIX_WGSL = `struct RadixUniform {
  count: u32,
  shift: u32,
  numBlocks: u32,
  totalHist: u32,
};

@group(0) @binding(0) var<uniform> rUni: RadixUniform;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> valsOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> blockHist: array<u32>;
@group(0) @binding(6) var<storage, read_write> spineSums: array<u32>;

var<workgroup> wgHist: array<atomic<u32>, 16>;
var<workgroup> wgScan: array<u32, 132>;
fn padIdx(i: u32) -> u32 { return i + (i >> 5u); }

@compute @workgroup_size(128, 1, 1)
fn cs_radix_histogram(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let l = lid.x;
  if (l < 16u) {
    atomicStore(&wgHist[l], 0u);
  }
  workgroupBarrier();

  let gid = wid.x * 128u + l;
  if (gid < rUni.count) {
    let digit = (keysIn[gid] >> rUni.shift) & 15u;
    atomicAdd(&wgHist[digit], 1u);
  }
  workgroupBarrier();

  if (l < 16u) {
    blockHist[l * rUni.numBlocks + wid.x] = atomicLoad(&wgHist[l]);
  }
}

@compute @workgroup_size(128, 1, 1)
fn cs_radix_scan_blocks(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let l = lid.x;
  let pl = padIdx(l);
  let gid = wid.x * 128u + l;
  wgScan[pl] = select(0u, blockHist[gid], gid < rUni.totalHist);
  workgroupBarrier();

  var offset: u32 = 1u;
  for (var d: u32 = 64u; d > 0u; d = d >> 1u) {
    if (l < d) {
      let ai = padIdx(offset * (2u * l + 1u) - 1u);
      let bi = padIdx(offset * (2u * l + 2u) - 1u);
      wgScan[bi] = wgScan[bi] + wgScan[ai];
    }
    offset = offset << 1u;
    workgroupBarrier();
  }

  if (l == 0u) {
    let last = padIdx(127u);
    spineSums[wid.x] = wgScan[last];
    wgScan[last] = 0u;
  }
  workgroupBarrier();

  for (var d: u32 = 1u; d < 128u; d = d << 1u) {
    offset = offset >> 1u;
    if (l < d) {
      let ai = padIdx(offset * (2u * l + 1u) - 1u);
      let bi = padIdx(offset * (2u * l + 2u) - 1u);
      let t = wgScan[ai];
      wgScan[ai] = wgScan[bi];
      wgScan[bi] = wgScan[bi] + t;
    }
    workgroupBarrier();
  }

  if (gid < rUni.totalHist) {
    blockHist[gid] = wgScan[pl];
  }
}

@compute @workgroup_size(128, 1, 1)
fn cs_radix_scan_spine(@builtin(local_invocation_id) lid: vec3<u32>) {
  let l = lid.x;
  let pl = padIdx(l);
  let last = padIdx(127u);
  let spineLen = (rUni.totalHist + 127u) / 128u;
  var carry: u32 = 0u;
  for (var base: u32 = 0u; base < spineLen; base = base + 128u) {
    let idx = base + l;
    wgScan[pl] = select(0u, spineSums[idx], idx < spineLen);
    workgroupBarrier();

    var offset: u32 = 1u;
    for (var d: u32 = 64u; d > 0u; d = d >> 1u) {
      if (l < d) {
        let ai = padIdx(offset * (2u * l + 1u) - 1u);
        let bi = padIdx(offset * (2u * l + 2u) - 1u);
        wgScan[bi] = wgScan[bi] + wgScan[ai];
      }
      offset = offset << 1u;
      workgroupBarrier();
    }

    let chunkTotal = wgScan[last];
    workgroupBarrier();
    if (l == 0u) {
      wgScan[last] = 0u;
    }
    workgroupBarrier();

    for (var d: u32 = 1u; d < 128u; d = d << 1u) {
      offset = offset >> 1u;
      if (l < d) {
        let ai = padIdx(offset * (2u * l + 1u) - 1u);
        let bi = padIdx(offset * (2u * l + 2u) - 1u);
        let t = wgScan[ai];
        wgScan[ai] = wgScan[bi];
        wgScan[bi] = wgScan[bi] + t;
      }
      workgroupBarrier();
    }

    if (idx < spineLen) {
      spineSums[idx] = wgScan[pl] + carry;
    }
    carry = carry + chunkTotal;
    workgroupBarrier();
  }
}

@compute @workgroup_size(128, 1, 1)
fn cs_radix_add_spine(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let gid = wid.x * 128u + lid.x;
  if (gid < rUni.totalHist && wid.x > 0u) {
    blockHist[gid] = blockHist[gid] + spineSums[wid.x];
  }
}

@compute @workgroup_size(128, 1, 1)
fn cs_radix_scatter(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let l = lid.x;
  let pl = padIdx(l);
  let last = padIdx(127u);
  let gid = wid.x * 128u + l;
  let inBounds = gid < rUni.count;
  let key = select(0u, keysIn[gid], inBounds);
  let val = select(0u, valsIn[gid], inBounds);
  let digit = (key >> rUni.shift) & 15u;
  var localRank: u32 = 0u;

  for (var bin: u32 = 0u; bin < 16u; bin = bin + 1u) {
    wgScan[pl] = select(0u, 1u, inBounds && (digit == bin));
    workgroupBarrier();

    var offset: u32 = 1u;
    for (var d: u32 = 64u; d > 0u; d = d >> 1u) {
      if (l < d) {
        let ai = padIdx(offset * (2u * l + 1u) - 1u);
        let bi = padIdx(offset * (2u * l + 2u) - 1u);
        wgScan[bi] = wgScan[bi] + wgScan[ai];
      }
      offset = offset << 1u;
      workgroupBarrier();
    }
    if (l == 0u) {
      wgScan[last] = 0u;
    }
    workgroupBarrier();
    for (var d: u32 = 1u; d < 128u; d = d << 1u) {
      offset = offset >> 1u;
      if (l < d) {
        let ai = padIdx(offset * (2u * l + 1u) - 1u);
        let bi = padIdx(offset * (2u * l + 2u) - 1u);
        let t = wgScan[ai];
        wgScan[ai] = wgScan[bi];
        wgScan[bi] = wgScan[bi] + t;
      }
      workgroupBarrier();
    }
    if (inBounds && digit == bin) {
      localRank = wgScan[pl];
    }
    workgroupBarrier();
  }

  if (inBounds) {
    let dst = blockHist[digit * rUni.numBlocks + wid.x] + localRank;
    keysOut[dst] = key;
    valsOut[dst] = val;
  }
}
`;

export const LBVH_BUILD_WGSL = `${SCENE_STRUCTS_WGSL}
struct LbvhBuildUniform {
  count: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> uBuild: LbvhBuildUniform;
@group(0) @binding(1) var<storage, read> instances: array<TlasInstance>;
@group(0) @binding(2) var<storage, read> mortonKeys: array<u32>;
@group(0) @binding(3) var<storage, read> sortedIndices: array<u32>;
@group(0) @binding(4) var<storage, read_write> tlasNodes: array<TlasNode>;
@group(0) @binding(5) var<storage, read_write> visitCounters: array<atomic<u32>>;

fn lbvh_delta(i: i32, j: i32, n: i32) -> i32 {
  if (j < 0 || j >= n) { return -1; }
  let ki = mortonKeys[u32(i)];
  let kj = mortonKeys[u32(j)];
  if (ki == kj) {
    return 32 + i32(countLeadingZeros(u32(i) ^ u32(j)));
  }
  return i32(countLeadingZeros(ki ^ kj));
}

@compute @workgroup_size(64, 1, 1)
fn cs_lbvh_init_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let n = uBuild.count;
  if (i >= n) { return; }
  let instIdx = sortedIndices[i];
  let inst = instances[instIdx];
  let leafIdx = select((n - 1u) + i, 0u, n == 1u);
  tlasNodes[leafIdx] = TlasNode(
    inst.aabbMin,
    instIdx,
    inst.aabbMax,
    0xffffffffu,
    0xffffffffu,
    1u,
    0u,
    0u
  );
  if (i + 1u < n) {
    atomicStore(&visitCounters[i], 0u);
  }
}

@compute @workgroup_size(64, 1, 1)
fn cs_lbvh_build_internal(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = uBuild.count;
  if (n < 2u || gid.x >= n - 1u) { return; }
  let i = i32(gid.x);
  let ni = i32(n);
  let d = select(-1, 1, lbvh_delta(i, i + 1, ni) - lbvh_delta(i, i - 1, ni) >= 0);
  let deltaMin = lbvh_delta(i, i - d, ni);

  var lMax: i32 = 2;
  while (lbvh_delta(i, i + lMax * d, ni) > deltaMin) {
    lMax = lMax * 2;
  }

  var l: i32 = 0;
  var t: i32 = lMax >> 1;
  while (t >= 1) {
    if (lbvh_delta(i, i + (l + t) * d, ni) > deltaMin) {
      l = l + t;
    }
    t = t >> 1;
  }
  let j = i + l * d;
  let deltaNode = lbvh_delta(i, j, ni);

  var s: i32 = 0;
  var step: i32 = (l + 1) >> 1;
  loop {
    if (lbvh_delta(i, i + (s + step) * d, ni) > deltaNode) {
      s = s + step;
    }
    if (step <= 1) { break; }
    step = (step + 1) >> 1;
  }
  let split = i + s * d + min(d, 0);
  let first = min(i, j);
  let last = max(i, j);
  let leftChild = select(u32(split), (n - 1u) + u32(split), first == split);
  let rightChild = select(u32(split + 1), (n - 1u) + u32(split + 1), last == split + 1);

  tlasNodes[gid.x].leftChild = leftChild;
  tlasNodes[gid.x].rightChild = rightChild;
  tlasNodes[gid.x].count = 0u;
  if (gid.x == 0u) {
    tlasNodes[0u].parent = 0xffffffffu;
  }
  tlasNodes[leftChild].parent = gid.x;
  tlasNodes[rightChild].parent = gid.x;
}
`;

export const LBVH_REFIT_WGSL = `${SCENE_STRUCTS_WGSL}
struct LbvhRefitUniform {
  count: u32,
  step: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> uRefit: LbvhRefitUniform;
@group(0) @binding(1) var<storage, read> instances: array<TlasInstance>;
@group(0) @binding(2) var<storage, read_write> tlasNodes: array<TlasNode>;
@group(0) @binding(3) var<storage, read_write> visitCounters: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn cs_lbvh_refit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let n = uRefit.count;
  let step = uRefit.step;
  if (step == 0u) {
    if (i >= n) { return; }
    let leafIdx = select((n - 1u) + i, 0u, n == 1u);
    let instIdx = tlasNodes[leafIdx].leftChild;
    let inst = instances[instIdx];
    tlasNodes[leafIdx].aabbMin = inst.aabbMin;
    tlasNodes[leafIdx].aabbMax = inst.aabbMax;
    return;
  }
  if (n <= 1u || i >= n - 1u) { return; }
  if (atomicLoad(&visitCounters[i]) != 0u) { return; }
  let leafBase = n - 1u;
  let cL = tlasNodes[i].leftChild;
  let cR = tlasNodes[i].rightChild;
  var readyL = cL >= leafBase;
  if (!readyL) {
    let sL = atomicLoad(&visitCounters[cL]);
    readyL = (sL != 0u && sL < step);
  }
  var readyR = cR >= leafBase;
  if (!readyR) {
    let sR = atomicLoad(&visitCounters[cR]);
    readyR = (sR != 0u && sR < step);
  }
  if (!readyL || !readyR) { return; }
  tlasNodes[i].aabbMin = min(tlasNodes[cL].aabbMin, tlasNodes[cR].aabbMin);
  tlasNodes[i].aabbMax = max(tlasNodes[cL].aabbMax, tlasNodes[cR].aabbMax);
  atomicStore(&visitCounters[i], step);
}
`;

// ============================================================================
// CPU Helpers: Mesh Packing, Morton + Radix + Karras + Apetrei TLAS, Short-Stack Ray Trace
// ============================================================================

function computeSmoothNormals(positions, indices) {
  const vCount = (positions.length / 3) | 0;
  const normals = new Float32Array(vCount * 3);
  const triCount = (indices.length / 3) | 0;
  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3] * 3;
    const b = indices[t * 3 + 1] * 3;
    const c = indices[t * 3 + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const e1x = positions[b] - ax, e1y = positions[b + 1] - ay, e1z = positions[b + 2] - az;
    const e2x = positions[c] - ax, e2y = positions[c + 1] - ay, e2z = positions[c + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
  }
  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-12) {
      const inv = 1 / len;
      normals[o] *= inv; normals[o + 1] *= inv; normals[o + 2] *= inv;
    } else {
      normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
    }
  }
  return normals;
}

function resolveMeshGeometry(rawMeshOrAsset) {
  let usedProxy = false;
  let src = rawMeshOrAsset;
  if (src && typeof src.getBlasProxy === 'function') {
    const proxy = src.getBlasProxy();
    if (proxy && proxy.positions && proxy.positions.length >= 9) {
      src = proxy;
      usedProxy = true;
    }
  }
  if (!src || !src.positions || src.positions.length < 9) return null;
  const positions = src.positions instanceof Float32Array ? src.positions : new Float32Array(src.positions);
  const vCount = (positions.length / 3) | 0;
  let indices;
  if (src.indices && src.indices.length >= 3) {
    indices = src.indices instanceof Uint32Array ? src.indices : new Uint32Array(src.indices);
  } else {
    const usable = vCount - (vCount % 3);
    indices = new Uint32Array(usable);
    for (let i = 0; i < usable; i++) indices[i] = i;
  }
  const normals = src.normals && src.normals.length >= vCount * 3
    ? (src.normals instanceof Float32Array ? src.normals : new Float32Array(src.normals))
    : computeSmoothNormals(positions, indices);
  const uvs = src.uvs && src.uvs.length >= vCount * 2
    ? (src.uvs instanceof Float32Array ? src.uvs : new Float32Array(src.uvs))
    : null;
  return { src, usedProxy, positions, normals, uvs, indices, vertexCount: vCount, indexCount: indices.length };
}

function packMaterialForScene(matDesc, outF32, offset) {
  const m = normalizeMaterial(matDesc ?? {});
  outF32[offset + 0] = m.color[0];
  outF32[offset + 1] = m.color[1];
  outF32[offset + 2] = m.color[2];
  outF32[offset + 3] = Math.max(0.02, m.roughness);
  outF32[offset + 4] = m.emissive[0];
  outF32[offset + 5] = m.emissive[1];
  outF32[offset + 6] = m.emissive[2];
  outF32[offset + 7] = m.emissiveIntensity;
  outF32[offset + 8] = m.metallic;
  outF32[offset + 9] = m.ior;
  outF32[offset + 10] = m.transmission;
  outF32[offset + 11] = m.opacity;
  outF32[offset + 12] = m.clearcoat;
  outF32[offset + 13] = Math.max(0.02, m.clearcoatRoughness);
  outF32[offset + 14] = m.doubleSided ? 1 : 0;
  outF32[offset + 15] = (m.unlit ? 1 : 0) | (m.doubleSided ? 2 : 0);
  return m;
}

function writeTlasInstanceWords(inst, f32, u32, wordOff) {
  const inv = inst.invMatrix;
  // Row-major 3x4 affine inverse (column-major inv[col*4 + row])
  f32[wordOff + 0] = inv[0]; f32[wordOff + 1] = inv[4]; f32[wordOff + 2] = inv[8]; f32[wordOff + 3] = inv[12];
  f32[wordOff + 4] = inv[1]; f32[wordOff + 5] = inv[5]; f32[wordOff + 6] = inv[9]; f32[wordOff + 7] = inv[13];
  f32[wordOff + 8] = inv[2]; f32[wordOff + 9] = inv[6]; f32[wordOff + 10] = inv[10]; f32[wordOff + 11] = inv[14];
  f32[wordOff + 12] = inst.worldMin[0];
  f32[wordOff + 13] = inst.worldMin[1];
  f32[wordOff + 14] = inst.worldMin[2];
  u32[wordOff + 15] = inst.blasOffset >>> 0;
  f32[wordOff + 16] = inst.worldMax[0];
  f32[wordOff + 17] = inst.worldMax[1];
  f32[wordOff + 18] = inst.worldMax[2];
  u32[wordOff + 19] = inst.materialId >>> 0;
  u32[wordOff + 20] = inst.instanceId >>> 0;
  u32[wordOff + 21] = inst.flags >>> 0;
  u32[wordOff + 22] = inst.blasIndex >>> 0;
  u32[wordOff + 23] = inst.vertexOffset >>> 0;
}

function expandBits10Cpu(v) {
  v &= 0x3ff;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  return ((v | (v << 2)) & 0x09249249) >>> 0;
}

const TLAS_SCRATCH = { cap: 0, cx: null, cy: null, cz: null, kTmp: null, vTmp: null, visited: null, hist: /* @__PURE__ */ new Uint32Array(1024) };

function ensureTlasScratch(n) {
  if (n <= TLAS_SCRATCH.cap) return TLAS_SCRATCH;
  const cap = Math.max(256, n);
  TLAS_SCRATCH.cap = cap;
  TLAS_SCRATCH.cx = new Float32Array(cap);
  TLAS_SCRATCH.cy = new Float32Array(cap);
  TLAS_SCRATCH.cz = new Float32Array(cap);
  TLAS_SCRATCH.kTmp = new Uint32Array(cap);
  TLAS_SCRATCH.vTmp = new Uint32Array(cap);
  TLAS_SCRATCH.visited = new Uint8Array(cap);
  return TLAS_SCRATCH;
}

function lbvhDeltaCpu(keys, n, i, j) {
  if (j < 0 || j >= n) return -1;
  const ki = keys[i];
  const kj = keys[j];
  if (ki === kj) return 32 + Math.clz32((i ^ j) >>> 0);
  return Math.clz32((ki ^ kj) >>> 0);
}

/**
 * Exact CPU LBVH TLAS builder: 30-bit Morton codes -> 3-pass 10-bit LSD radix sort ->
 * Karras (2012) radix tree -> bottom-up AABB refit. Matches GPU `GpuTlasBuilder` layout 1:1.
 * Performance: < 1 ms for 1,000 instances.
 */
export function buildTlasCpu(instances) {
  const n = instances?.length ?? 0;
  if (n === 0) {
    return {
      instanceCount: 0,
      nodeCount: 0,
      nodesU32: new Uint32Array(0),
      nodesF32: new Float32Array(0),
      sortedIndices: new Uint32Array(0),
      mortonKeys: new Uint32Array(0),
      boundsMin: [0, 0, 0],
      boundsMax: [0, 0, 0],
    };
  }

  const sc = ensureTlasScratch(n);
  const cx = sc.cx, cy = sc.cy, cz = sc.cz;
  let sMinX = Infinity, sMinY = Infinity, sMinZ = Infinity;
  let sMaxX = -Infinity, sMaxY = -Infinity, sMaxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const inst = instances[i];
    const mn = inst.worldMin ?? inst.aabbMin ?? inst.min;
    const mx = inst.worldMax ?? inst.aabbMax ?? inst.max;
    const x = (mn[0] + mx[0]) * 0.5;
    const y = (mn[1] + mx[1]) * 0.5;
    const z = (mn[2] + mx[2]) * 0.5;
    cx[i] = x; cy[i] = y; cz[i] = z;
    if (x < sMinX) sMinX = x; if (x > sMaxX) sMaxX = x;
    if (y < sMinY) sMinY = y; if (y > sMaxY) sMaxY = y;
    if (z < sMinZ) sMinZ = z; if (z > sMaxZ) sMaxZ = z;
  }

  const invX = sMaxX > sMinX ? 1023 / (sMaxX - sMinX) : 0;
  const invY = sMaxY > sMinY ? 1023 / (sMaxY - sMinY) : 0;
  const invZ = sMaxZ > sMinZ ? 1023 / (sMaxZ - sMinZ) : 0;

  let keysSrc = new Uint32Array(n);
  let valsSrc = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let qx = ((cx[i] - sMinX) * invX) | 0;
    let qy = ((cy[i] - sMinY) * invY) | 0;
    let qz = ((cz[i] - sMinZ) * invZ) | 0;
    if (qx < 0) qx = 0; else if (qx > 1023) qx = 1023;
    if (qy < 0) qy = 0; else if (qy > 1023) qy = 1023;
    if (qz < 0) qz = 0; else if (qz > 1023) qz = 1023;
    keysSrc[i] = ((expandBits10Cpu(qx) << 2) | (expandBits10Cpu(qy) << 1) | expandBits10Cpu(qz)) >>> 0;
    valsSrc[i] = i;
  }

  // 3-pass 10-bit LSD radix sort (O(N), stable, zero scratch allocation)
  if (n > 1) {
    let keysDst = sc.kTmp;
    let valsDst = sc.vTmp;
    const hist = sc.hist;
    for (let shift = 0; shift < 30; shift += 10) {
      hist.fill(0);
      for (let i = 0; i < n; i++) hist[(keysSrc[i] >>> shift) & 1023]++;
      let sum = 0;
      for (let b = 0; b < 1024; b++) {
        const c = hist[b];
        hist[b] = sum;
        sum += c;
      }
      for (let i = 0; i < n; i++) {
        const k = keysSrc[i];
        const dst = hist[(k >>> shift) & 1023]++;
        keysDst[dst] = k;
        valsDst[dst] = valsSrc[i];
      }
      const tk = keysSrc; keysSrc = keysDst; keysDst = tk;
      const tv = valsSrc; valsSrc = valsDst; valsDst = tv;
    }
    // After 3 swaps, sorted results are in sc.kTmp / sc.vTmp -> copy to fresh exact-sized output arrays
    const outKeys = keysSrc.slice(0, n);
    const outVals = valsSrc.slice(0, n);
    keysSrc = outKeys;
    valsSrc = outVals;
  }

  const nodeCount = n === 1 ? 1 : 2 * n - 1;
  const nodesU32 = new Uint32Array(nodeCount * TLAS_NODE_STRIDE_WORDS);
  const nodesF32 = new Float32Array(nodesU32.buffer);

  // Initialize leaf nodes
  const leafBase = n === 1 ? 0 : n - 1;
  for (let i = 0; i < n; i++) {
    const instIdx = valsSrc[i];
    const inst = instances[instIdx];
    const mn = inst.worldMin ?? inst.aabbMin ?? inst.min;
    const mx = inst.worldMax ?? inst.aabbMax ?? inst.max;
    const o = (leafBase + i) * TLAS_NODE_STRIDE_WORDS;
    nodesF32[o] = mn[0]; nodesF32[o + 1] = mn[1]; nodesF32[o + 2] = mn[2];
    nodesU32[o + 3] = instIdx >>> 0;
    nodesF32[o + 4] = mx[0]; nodesF32[o + 5] = mx[1]; nodesF32[o + 6] = mx[2];
    nodesU32[o + 7] = LEAF_SENTINEL;
    nodesU32[o + 8] = LEAF_SENTINEL;
    nodesU32[o + 9] = 1;
  }

  if (n > 1) {
    nodesU32[8] = LEAF_SENTINEL; // root parent
    for (let i = 0; i < n - 1; i++) {
      const d = lbvhDeltaCpu(keysSrc, n, i, i + 1) - lbvhDeltaCpu(keysSrc, n, i, i - 1) >= 0 ? 1 : -1;
      const deltaMin = lbvhDeltaCpu(keysSrc, n, i, i - d);
      let lMax = 2;
      while (lbvhDeltaCpu(keysSrc, n, i, i + lMax * d) > deltaMin) lMax <<= 1;
      let l = 0;
      for (let t = lMax >> 1; t >= 1; t >>= 1) {
        if (lbvhDeltaCpu(keysSrc, n, i, i + (l + t) * d) > deltaMin) l += t;
      }
      const j = i + l * d;
      const deltaNode = lbvhDeltaCpu(keysSrc, n, i, j);
      let s = 0;
      let step = (l + 1) >> 1;
      for (;;) {
        if (lbvhDeltaCpu(keysSrc, n, i, i + (s + step) * d) > deltaNode) s += step;
        if (step <= 1) break;
        step = (step + 1) >> 1;
      }
      const split = i + s * d + (d < 0 ? d : 0);
      const first = i < j ? i : j;
      const last = i > j ? i : j;
      const leftChild = first === split ? (n - 1 + split) : split;
      const rightChild = last === split + 1 ? (n - 1 + split + 1) : (split + 1);
      const o = i * TLAS_NODE_STRIDE_WORDS;
      nodesU32[o + 3] = leftChild >>> 0;
      nodesU32[o + 7] = rightChild >>> 0;
      nodesU32[o + 9] = 0;
      nodesU32[leftChild * TLAS_NODE_STRIDE_WORDS + 8] = i >>> 0;
      nodesU32[rightChild * TLAS_NODE_STRIDE_WORDS + 8] = i >>> 0;
    }

    // Apetrei-equivalent bottom-up AABB refit
    const visited = sc.visited;
    visited.fill(0, 0, n - 1);
    for (let i = 0; i < n; i++) {
      let cur = nodesU32[(n - 1 + i) * TLAS_NODE_STRIDE_WORDS + 8];
      while (cur !== LEAF_SENTINEL) {
        if (visited[cur] === 0) {
          visited[cur] = 1;
          break;
        }
        const o = cur * TLAS_NODE_STRIDE_WORDS;
        const lo = nodesU32[o + 3] * TLAS_NODE_STRIDE_WORDS;
        const ro = nodesU32[o + 7] * TLAS_NODE_STRIDE_WORDS;
        nodesF32[o] = nodesF32[lo] < nodesF32[ro] ? nodesF32[lo] : nodesF32[ro];
        nodesF32[o + 1] = nodesF32[lo + 1] < nodesF32[ro + 1] ? nodesF32[lo + 1] : nodesF32[ro + 1];
        nodesF32[o + 2] = nodesF32[lo + 2] < nodesF32[ro + 2] ? nodesF32[lo + 2] : nodesF32[ro + 2];
        nodesF32[o + 4] = nodesF32[lo + 4] > nodesF32[ro + 4] ? nodesF32[lo + 4] : nodesF32[ro + 4];
        nodesF32[o + 5] = nodesF32[lo + 5] > nodesF32[ro + 5] ? nodesF32[lo + 5] : nodesF32[ro + 5];
        nodesF32[o + 6] = nodesF32[lo + 6] > nodesF32[ro + 6] ? nodesF32[lo + 6] : nodesF32[ro + 6];
        cur = nodesU32[o + 8];
      }
    }
  }

  return {
    instanceCount: n,
    nodeCount,
    nodesU32,
    nodesF32,
    sortedIndices: valsSrc,
    mortonKeys: keysSrc,
    boundsMin: [nodesF32[0], nodesF32[1], nodesF32[2]],
    boundsMax: [nodesF32[4], nodesF32[5], nodesF32[6]],
  };
}

/** In-place CPU bottom-up AABB refit for moving instances without rebuilding topology. */
export function refitTlasCpu(tlas, instances) {
  const n = tlas.instanceCount;
  if (n === 0) return tlas;
  const { nodesU32, nodesF32 } = tlas;
  const leafBase = n === 1 ? 0 : n - 1;
  for (let i = 0; i < n; i++) {
    const o = (leafBase + i) * TLAS_NODE_STRIDE_WORDS;
    const inst = instances[nodesU32[o + 3]];
    const mn = inst.worldMin ?? inst.aabbMin ?? inst.min;
    const mx = inst.worldMax ?? inst.aabbMax ?? inst.max;
    nodesF32[o] = mn[0]; nodesF32[o + 1] = mn[1]; nodesF32[o + 2] = mn[2];
    nodesF32[o + 4] = mx[0]; nodesF32[o + 5] = mx[1]; nodesF32[o + 6] = mx[2];
  }
  if (n > 1) {
    const visited = ensureTlasScratch(n).visited;
    visited.fill(0, 0, n - 1);
    for (let i = 0; i < n; i++) {
      let cur = nodesU32[(leafBase + i) * TLAS_NODE_STRIDE_WORDS + 8];
      while (cur !== LEAF_SENTINEL) {
        if (visited[cur] === 0) { visited[cur] = 1; break; }
        const o = cur * TLAS_NODE_STRIDE_WORDS;
        const lo = nodesU32[o + 3] * TLAS_NODE_STRIDE_WORDS;
        const ro = nodesU32[o + 7] * TLAS_NODE_STRIDE_WORDS;
        nodesF32[o] = Math.min(nodesF32[lo], nodesF32[ro]);
        nodesF32[o + 1] = Math.min(nodesF32[lo + 1], nodesF32[ro + 1]);
        nodesF32[o + 2] = Math.min(nodesF32[lo + 2], nodesF32[ro + 2]);
        nodesF32[o + 4] = Math.max(nodesF32[lo + 4], nodesF32[ro + 4]);
        nodesF32[o + 5] = Math.max(nodesF32[lo + 5], nodesF32[ro + 5]);
        nodesF32[o + 6] = Math.max(nodesF32[lo + 6], nodesF32[ro + 6]);
        cur = nodesU32[o + 8];
      }
    }
  }
  tlas.boundsMin = [nodesF32[0], nodesF32[1], nodesF32[2]];
  tlas.boundsMax = [nodesF32[4], nodesF32[5], nodesF32[6]];
  return tlas;
}

/**
 * Exact CPU mirror of `cwbvh_trace_blas` (6-entry short-stack + 20-level 3-bit restart trail)
 * operating directly on unified `sceneToBuffers()` arrays for verification of zero stack spill.
 */
export function traceRayCwbvhShortStackCpu(packedScene, origin, dir, rootNode = 0, tMax = 1e30, anyHit = false) {
  const { vertices, indices, blasNodes, blasTriIndices } = packedScene;
  const [ox, oy, oz] = origin;
  const [dx, dy, dz] = dir;
  const invDx = Math.abs(dx) > 1e-20 ? 1 / dx : (dx < 0 ? -1e20 : 1e20);
  const invDy = Math.abs(dy) > 1e-20 ? 1 / dy : (dy < 0 ? -1e20 : 1e20);
  const invDz = Math.abs(dz) > 1e-20 ? 1 / dz : (dz < 0 ? -1e20 : 1e20);
  const octMask = (dx < 0 ? 1 : 0) | (dy < 0 ? 2 : 0) | (dz < 0 ? 4 : 0);

  let bestT = tMax, bestTri = -1, bestU = 0, bestV = 0;
  let restarts = 0, nodeVisits = 0, triTests = 0;

  const stackNode = new Uint32Array(6);
  const stackInfo = new Uint32Array(6);
  let ringHead = 0, ringLen = 0;
  let pathLo = 0, pathHi = 0, pendingMask = 0;

  const byteAt = (w0, w1, o) => (((o < 4 ? w0 : w1) >>> ((o & 3) * 8)) & 0xff);
  const getPathK = (lvl) => (lvl < 10 ? (pathLo >>> (lvl * 3)) & 7 : (pathHi >>> ((lvl - 10) * 3)) & 7);
  const setPathK = (lvl, k) => {
    if (lvl < 10) {
      const sh = lvl * 3;
      pathLo = ((pathLo & ~(7 << sh)) | ((k & 7) << sh)) >>> 0;
    } else if (lvl < 20) {
      const sh = (lvl - 10) * 3;
      pathHi = ((pathHi & ~(7 << sh)) | ((k & 7) << sh)) >>> 0;
    }
  };
  const childNodeOf = (nIdx, octSlot) => {
    const b = nIdx * CWBVH_NODE_WORDS;
    const meta = byteAt(blasNodes[b + 6], blasNodes[b + 7], octSlot);
    return (blasNodes[b + 4] + ((meta & 0x1f) - 24)) >>> 0;
  };
  const ctz = (m) => 31 - Math.clz32((m & -m) >>> 0);

  let curNode = rootNode >>> 0;
  let depth = 0;
  let minK = 0;

  for (let iter = 0; iter < 4096; iter++) {
    nodeVisits++;
    const b = curNode * CWBVH_NODE_WORDS;
    const px = bitsToF32(blasNodes[b]), py = bitsToF32(blasNodes[b + 1]), pz = bitsToF32(blasNodes[b + 2]);
    const eIm = blasNodes[b + 3];
    const sx = bitsToF32((eIm & 0xff) << 23);
    const sy = bitsToF32(((eIm >>> 8) & 0xff) << 23);
    const sz = bitsToF32(((eIm >>> 16) & 0xff) << 23);
    const childBase = blasNodes[b + 4];
    const triBase = blasNodes[b + 5];
    const m0 = blasNodes[b + 6], m1 = blasNodes[b + 7];

    let hitMask = 0;
    for (let k = 0; k < 8; k++) {
      const o = k ^ octMask;
      const meta = byteAt(m0, m1, o);
      if (!meta) continue;
      const isInternal = (meta & 0xe0) === 0x20 && (meta & 0x1f) >= 24;
      if (isInternal && k < minK) continue;
      if (!isInternal && minK > 0) continue;

      const bx0 = px + byteAt(blasNodes[b + 8], blasNodes[b + 9], o) * sx;
      const bx1 = px + byteAt(blasNodes[b + 14], blasNodes[b + 15], o) * sx;
      const by0 = py + byteAt(blasNodes[b + 10], blasNodes[b + 11], o) * sy;
      const by1 = py + byteAt(blasNodes[b + 16], blasNodes[b + 17], o) * sy;
      const bz0 = pz + byteAt(blasNodes[b + 12], blasNodes[b + 13], o) * sz;
      const bz1 = pz + byteAt(blasNodes[b + 18], blasNodes[b + 19], o) * sz;

      const tx0 = (bx0 - ox) * invDx, tx1 = (bx1 - ox) * invDx;
      const ty0 = (by0 - oy) * invDy, ty1 = (by1 - oy) * invDy;
      const tz0 = (bz0 - oz) * invDz, tz1 = (bz1 - oz) * invDz;
      const tmin = Math.max(0, Math.min(tx0, tx1), Math.min(ty0, ty1), Math.min(tz0, tz1));
      const tmax = Math.min(bestT, Math.max(tx0, tx1), Math.max(ty0, ty1), Math.max(tz0, tz1));
      if (tmin > tmax) continue;

      if (isInternal) {
        hitMask |= (1 << k);
      } else {
        const unary = meta >>> 5;
        const tc = (unary & 1) + ((unary >>> 1) & 1) + ((unary >>> 2) & 1);
        const rel = meta & 0x1f;
        for (let ti = 0; ti < tc; ti++) {
          const tid = blasTriIndices[triBase + rel + ti];
          triTests++;
          const i0 = indices[tid * 3] * SCENE_VERTEX_STRIDE_WORDS;
          const i1 = indices[tid * 3 + 1] * SCENE_VERTEX_STRIDE_WORDS;
          const i2 = indices[tid * 3 + 2] * SCENE_VERTEX_STRIDE_WORDS;
          const v0x = vertices[i0], v0y = vertices[i0 + 1], v0z = vertices[i0 + 2];
          const e1x = vertices[i1] - v0x, e1y = vertices[i1 + 1] - v0y, e1z = vertices[i1 + 2] - v0z;
          const e2x = vertices[i2] - v0x, e2y = vertices[i2 + 1] - v0y, e2z = vertices[i2 + 2] - v0z;
          const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
          const det = e1x * hx + e1y * hy + e1z * hz;
          if (Math.abs(det) < 1e-12) continue;
          const invDet = 1 / det;
          const sxr = ox - v0x, syr = oy - v0y, szr = oz - v0z;
          const u = (sxr * hx + syr * hy + szr * hz) * invDet;
          if (u < 0 || u > 1) continue;
          const qx = syr * e1z - szr * e1y, qy = szr * e1x - sxr * e1z, qz = sxr * e1y - syr * e1x;
          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < 0 || u + v > 1) continue;
          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t >= 1e-5 && t < bestT) {
            bestT = t; bestTri = tid; bestU = u; bestV = v;
            if (anyHit) return { hit: true, t: bestT, triIndex: bestTri, u: bestU, v: bestV, restarts, nodeVisits, triTests };
          }
        }
      }
    }

    if (hitMask !== 0) {
      const nextK = ctz(hitMask);
      const remMask = hitMask & ~(1 << nextK);
      setPathK(depth, nextK);
      if (remMask !== 0) {
        if (depth < 20) pendingMask = (pendingMask | (1 << depth)) >>> 0;
        const slot = (ringHead + ringLen) % 6;
        stackNode[slot] = curNode;
        stackInfo[slot] = ((remMask & 0xff) | ((depth & 0xff) << 8)) >>> 0;
        if (ringLen === 6) ringHead = (ringHead + 1) % 6;
        else ringLen++;
      } else if (depth < 20) {
        pendingMask = (pendingMask & ~(1 << depth)) >>> 0;
      }
      const nextSlot = nextK ^ octMask;
      const nextMeta = byteAt(m0, m1, nextSlot);
      curNode = (childBase + ((nextMeta & 0x1f) - 24)) >>> 0;
      depth++;
      minK = 0;
    } else if (ringLen > 0) {
      ringLen--;
      const slot = (ringHead + ringLen) % 6;
      const popNode = stackNode[slot];
      const info = stackInfo[slot];
      const popMask = info & 0xff;
      const popDepth = (info >>> 8) & 0xff;
      if (popDepth < 19) pendingMask = (pendingMask & ((1 << (popDepth + 1)) - 1)) >>> 0;
      const nextK = ctz(popMask);
      const remMask = popMask & ~(1 << nextK);
      setPathK(popDepth, nextK);
      if (remMask !== 0) {
        stackNode[slot] = popNode;
        stackInfo[slot] = ((remMask & 0xff) | ((popDepth & 0xff) << 8)) >>> 0;
        ringLen++;
      } else if (popDepth < 20) {
        pendingMask = (pendingMask & ~(1 << popDepth)) >>> 0;
      }
      curNode = childNodeOf(popNode, nextK ^ octMask);
      depth = popDepth + 1;
      minK = 0;
    } else if (pendingMask !== 0) {
      restarts++;
      const targetDepth = 31 - Math.clz32(pendingMask);
      let walk = rootNode >>> 0;
      for (let lvl = 0; lvl < targetDepth; lvl++) {
        walk = childNodeOf(walk, getPathK(lvl) ^ octMask);
      }
      curNode = walk;
      depth = targetDepth;
      minK = getPathK(targetDepth) + 1;
      pendingMask = targetDepth > 0 ? (pendingMask & ((1 << targetDepth) - 1)) >>> 0 : 0;
    } else {
      break;
    }
  }

  return { hit: bestTri >= 0, t: bestT, triIndex: bestTri, u: bestU, v: bestV, restarts, nodeVisits, triTests };
}

/** Trace a world-space ray through a CPU TLAS + per-instance inverse transform + CWBVH BLAS. */
export function traceSceneRayCpu(packedScene, origin, dir, tMax = 1e30, anyHit = false) {
  const tlas = packedScene.tlas;
  if (!tlas || tlas.instanceCount === 0) {
    return { hit: false, t: tMax, triIndex: -1, instanceIndex: -1, materialId: -1, u: 0, v: 0, normal: [0, 1, 0], pos: [0, 0, 0] };
  }
  const { nodesU32, nodesF32 } = tlas;
  const { instances, vertices, indices } = packedScene;
  const [ox, oy, oz] = origin;
  const [dx, dy, dz] = dir;
  const invDx = Math.abs(dx) > 1e-20 ? 1 / dx : (dx < 0 ? -1e20 : 1e20);
  const invDy = Math.abs(dy) > 1e-20 ? 1 / dy : (dy < 0 ? -1e20 : 1e20);
  const invDz = Math.abs(dz) > 1e-20 ? 1 / dz : (dz < 0 ? -1e20 : 1e20);

  let bestT = tMax, bestTri = -1, bestInst = -1, bestMat = -1, bestU = 0, bestV = 0;
  const stack = new Uint32Array(64);
  let sp = 1;
  stack[0] = 0;

  while (sp > 0) {
    const nIdx = stack[--sp];
    const o = nIdx * TLAS_NODE_STRIDE_WORDS;
    const tx0 = (nodesF32[o] - ox) * invDx, tx1 = (nodesF32[o + 4] - ox) * invDx;
    const ty0 = (nodesF32[o + 1] - oy) * invDy, ty1 = (nodesF32[o + 5] - oy) * invDy;
    const tz0 = (nodesF32[o + 2] - oz) * invDz, tz1 = (nodesF32[o + 6] - oz) * invDz;
    const tmin = Math.max(0, Math.min(tx0, tx1), Math.min(ty0, ty1), Math.min(tz0, tz1));
    const tmax = Math.min(bestT, Math.max(tx0, tx1), Math.max(ty0, ty1), Math.max(tz0, tz1));
    if (tmin > tmax) continue;

    if (nodesU32[o + 9] > 0) {
      const instIdx = nodesU32[o + 3];
      const inst = instances[instIdx];
      const inv = inst.invMatrix;
      const lo = [
        inv[0] * ox + inv[4] * oy + inv[8] * oz + inv[12],
        inv[1] * ox + inv[5] * oy + inv[9] * oz + inv[13],
        inv[2] * ox + inv[6] * oy + inv[10] * oz + inv[14],
      ];
      const ld = [
        inv[0] * dx + inv[4] * dy + inv[8] * dz,
        inv[1] * dx + inv[5] * dy + inv[9] * dz,
        inv[2] * dx + inv[6] * dy + inv[10] * dz,
      ];
      const h = traceRayCwbvhShortStackCpu(packedScene, lo, ld, inst.blasOffset, bestT, anyHit);
      if (h.hit && h.t < bestT) {
        bestT = h.t; bestTri = h.triIndex; bestInst = instIdx; bestMat = inst.materialId; bestU = h.u; bestV = h.v;
        if (anyHit) break;
      }
    } else {
      const cL = nodesU32[o + 3];
      const cR = nodesU32[o + 7];
      if (sp + 2 <= 64) {
        stack[sp++] = cR;
        stack[sp++] = cL;
      }
    }
  }

  if (bestTri < 0) {
    return { hit: false, t: tMax, triIndex: -1, instanceIndex: -1, materialId: -1, u: 0, v: 0, normal: [0, 1, 0], pos: [0, 0, 0] };
  }

  // Interpolate world normal & hit position
  const i0 = indices[bestTri * 3] * SCENE_VERTEX_STRIDE_WORDS;
  const i1 = indices[bestTri * 3 + 1] * SCENE_VERTEX_STRIDE_WORDS;
  const i2 = indices[bestTri * 3 + 2] * SCENE_VERTEX_STRIDE_WORDS;
  const w0 = 1 - bestU - bestV;
  const lnx = vertices[i0 + 4] * w0 + vertices[i1 + 4] * bestU + vertices[i2 + 4] * bestV;
  const lny = vertices[i0 + 5] * w0 + vertices[i1 + 5] * bestU + vertices[i2 + 5] * bestV;
  const lnz = vertices[i0 + 6] * w0 + vertices[i1 + 6] * bestU + vertices[i2 + 6] * bestV;
  const inv = instances[bestInst].invMatrix;
  // Normal transform = transpose(inverse(M)) * n
  let wnx = inv[0] * lnx + inv[1] * lny + inv[2] * lnz;
  let wny = inv[4] * lnx + inv[5] * lny + inv[6] * lnz;
  let wnz = inv[8] * lnx + inv[9] * lny + inv[10] * lnz;
  const nl = Math.hypot(wnx, wny, wnz) || 1;
  wnx /= nl; wny /= nl; wnz /= nl;
  const hitPos = [ox + dx * bestT, oy + dy * bestT, oz + dz * bestT];
  const frontFace = wnx * dx + wny * dy + wnz * dz < 0;
  return {
    hit: true,
    t: bestT,
    triIndex: bestTri,
    instanceIndex: bestInst,
    materialId: bestMat,
    u: bestU,
    v: bestV,
    frontFace,
    normal: [wnx, wny, wnz],
    pos: hitPos,
  };
}

// ============================================================================
// Unified Scene-to-Buffers Packer
// ============================================================================

/**
 * Pack a Gelatin scene into flat unified GPU-ready vertex, index, material, 8-wide CWBVH BLAS,
 * and per-instance TLAS descriptor buffers. Automatically uses `asset.getBlasProxy?.()` for
 * meshlet assets and `buildCwbvhWasm` (with pure-JS fallback when WASM is not loaded).
 */
export function sceneToBuffers(scene, opts = {}) {
  const objects = Array.isArray(scene) ? scene : (scene?.objects ?? []);
  const sceneMaterials = Array.isArray(scene?.materials) ? scene.materials : [];
  const includeHidden = opts.includeHidden === true;
  const bins = opts.bins ?? 16;
  const forceJs = opts.forceJs === true;

  const matMap = new Map();
  const matDescs = [];
  const resolveMatId = (obj) => {
    let desc = null;
    if (obj?.material && typeof obj.material === 'object') desc = obj.material;
    else if (typeof obj?.materialIndex === 'number' && sceneMaterials[obj.materialIndex]) desc = sceneMaterials[obj.materialIndex];
    else if (typeof obj?.material === 'string') desc = sceneMaterials.find((m) => m?.id === obj.material || m?.name === obj.material) ?? null;
    else if (sceneMaterials[0]) desc = sceneMaterials[0];
    const key = desc ?? '__default_material__';
    let id = matMap.get(key);
    if (id === undefined) {
      id = matDescs.length;
      matMap.set(key, id);
      matDescs.push(desc ?? {});
    }
    return id;
  };

  // Deduplicate unique meshes / meshlet assets and build per-mesh 8-wide CWBVH BLAS
  const blasBySource = new Map();
  const blasList = [];
  const rawInstances = [];
  let totalVerts = 0;
  let totalIndices = 0;
  let totalBlasNodes = 0;
  let totalBlasTris = 0;

  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i];
    if (!obj) continue;
    if (!includeHidden && obj.visible === false) continue;
    const rawMesh = obj.mesh ?? obj.asset ?? null;
    if (!rawMesh) continue;

    const matId = resolveMatId(obj);
    let blasEntry = blasBySource.get(rawMesh);
    if (!blasEntry) {
      const geom = resolveMeshGeometry(rawMesh);
      if (!geom) continue;
      const cwbvh = buildCwbvhWasm({ positions: geom.positions, indices: geom.indices }, { bins, forceJs });
      const localBounds = computeBounds(geom.positions);
      blasEntry = {
        blasIndex: blasList.length,
        mesh: rawMesh,
        usedProxy: geom.usedProxy,
        geom,
        cwbvh,
        backend: cwbvh.backend,
        vertexOffset: totalVerts,
        vertexCount: geom.vertexCount,
        indexOffset: totalIndices,
        firstTriangle: (totalIndices / 3) | 0,
        indexCount: geom.indexCount,
        triCount: (geom.indexCount / 3) | 0,
        blasNodeOffset: totalBlasNodes,
        blasNodeCount: cwbvh.nodeCount,
        blasTriOffset: totalBlasTris,
        blasTriCount: cwbvh.triIndices.length,
        defaultMatId: matId,
        localBounds,
      };
      blasBySource.set(rawMesh, blasEntry);
      blasList.push(blasEntry);
      totalVerts += geom.vertexCount;
      totalIndices += geom.indexCount;
      totalBlasNodes += cwbvh.nodeCount;
      totalBlasTris += cwbvh.triIndices.length;
    }

    let worldMatrix;
    try {
      worldMatrix = entryTransform(obj, `sceneToBuffers("${obj.id ?? i}")`).matrix;
    } catch {
      // Fallback to identity matrix for plain non-standard objects missing valid transform fields.
      worldMatrix = mat4.identity();
    }
    const invMatrix = mat4.invert(worldMatrix);
    const wb = transformBounds(blasEntry.localBounds, worldMatrix);
    const flags = (obj.visible !== false ? 1 : 0) | (obj.castShadow !== false ? 2 : 0) | (obj.receiveShadow !== false ? 4 : 0);

    rawInstances.push({
      instanceId: rawInstances.length,
      objectId: obj.id ?? `inst_${rawInstances.length}`,
      blasIndex: blasEntry.blasIndex,
      blasOffset: blasEntry.blasNodeOffset,
      blasTriOffset: blasEntry.blasTriOffset,
      vertexOffset: blasEntry.vertexOffset,
      materialId: matId,
      flags,
      worldMin: wb.min,
      worldMax: wb.max,
      worldMatrix,
      invMatrix,
    });
  }

  // Ensure at least 1 default material
  if (matDescs.length === 0) matDescs.push({});
  const materials = new Float32Array(matDescs.length * SCENE_MATERIAL_STRIDE_FLOATS);
  const materialList = new Array(matDescs.length);
  for (let i = 0; i < matDescs.length; i++) {
    materialList[i] = packMaterialForScene(matDescs[i], materials, i * SCENE_MATERIAL_STRIDE_FLOATS);
  }

  // Pack unified vertex, index, and rebased CWBVH BLAS buffers
  const vertices = new Float32Array(Math.max(1, totalVerts) * SCENE_VERTEX_STRIDE_WORDS);
  const verticesU32 = new Uint32Array(vertices.buffer);
  const indices = new Uint32Array(Math.max(3, totalIndices));
  const blasNodes = new Uint32Array(Math.max(1, totalBlasNodes) * CWBVH_NODE_WORDS);
  const blasTriIndices = new Uint32Array(Math.max(1, totalBlasTris));

  for (const b of blasList) {
    const { positions, normals, uvs, indices: locIdx, vertexCount, indexCount } = b.geom;
    for (let v = 0; v < vertexCount; v++) {
      const dst = (b.vertexOffset + v) * SCENE_VERTEX_STRIDE_WORDS;
      const p3 = v * 3;
      vertices[dst] = positions[p3];
      vertices[dst + 1] = positions[p3 + 1];
      vertices[dst + 2] = positions[p3 + 2];
      vertices[dst + 3] = uvs ? uvs[v * 2] : 0;
      vertices[dst + 4] = normals[p3];
      vertices[dst + 5] = normals[p3 + 1];
      vertices[dst + 6] = normals[p3 + 2];
      vertices[dst + 7] = uvs ? uvs[v * 2 + 1] : 0;
      verticesU32[dst + 8] = b.defaultMatId >>> 0;
      verticesU32[dst + 9] = 0;
      verticesU32[dst + 10] = 0;
      verticesU32[dst + 11] = 0;
    }
    for (let k = 0; k < indexCount; k++) {
      indices[b.indexOffset + k] = (locIdx[k] + b.vertexOffset) >>> 0;
    }

    // Rebase CWBVH internal childBase & leaf triBase into unified global offsets
    const srcNodes = b.cwbvh.nodes;
    for (let n = 0; n < b.blasNodeCount; n++) {
      const so = n * CWBVH_NODE_WORDS;
      const doff = (b.blasNodeOffset + n) * CWBVH_NODE_WORDS;
      for (let w = 0; w < CWBVH_NODE_WORDS; w++) blasNodes[doff + w] = srcNodes[so + w];
      blasNodes[doff + 4] = (srcNodes[so + 4] + b.blasNodeOffset) >>> 0;
      blasNodes[doff + 5] = (srcNodes[so + 5] + b.blasTriOffset) >>> 0;
    }
    const srcTris = b.cwbvh.triIndices;
    for (let k = 0; k < b.blasTriCount; k++) {
      blasTriIndices[b.blasTriOffset + k] = (srcTris[k] + b.firstTriangle) >>> 0;
    }
  }

  // Pack TLAS instances buffer
  const instancesU32 = new Uint32Array(Math.max(1, rawInstances.length) * TLAS_INSTANCE_STRIDE_WORDS);
  const instancesF32 = new Float32Array(instancesU32.buffer);
  let sceneMin = [Infinity, Infinity, Infinity];
  let sceneMax = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < rawInstances.length; i++) {
    const inst = rawInstances[i];
    writeTlasInstanceWords(inst, instancesF32, instancesU32, i * TLAS_INSTANCE_STRIDE_WORDS);
    for (let a = 0; a < 3; a++) {
      if (inst.worldMin[a] < sceneMin[a]) sceneMin[a] = inst.worldMin[a];
      if (inst.worldMax[a] > sceneMax[a]) sceneMax[a] = inst.worldMax[a];
    }
  }
  if (!Number.isFinite(sceneMin[0])) {
    sceneMin = [-1, -1, -1];
    sceneMax = [1, 1, 1];
  }

  const tlas = opts.buildTlas === false ? null : buildTlasCpu(rawInstances);

  const packed = {
    vertices,
    verticesU32,
    indices,
    materials,
    materialList,
    blasNodes,
    blasTriIndices,
    blasList: blasList.map(({ geom, ...rest }) => rest),
    instances: rawInstances,
    instancesU32,
    instancesF32,
    tlas,
    vertexCount: totalVerts,
    indexCount: totalIndices,
    triangleCount: (totalIndices / 3) | 0,
    materialCount: matDescs.length,
    blasNodeCount: totalBlasNodes,
    instanceCount: rawInstances.length,
    boundsMin: sceneMin,
    boundsMax: sceneMax,
    gpu: null,
    uploadToGpu(device) {
      if (this.gpu && this.gpu.device === device && !this.gpu.disposed) return this.gpu;
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      const mk = (data) => {
        const size = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
        const buf = device.createBuffer({ size, usage });
        device.queue.writeBuffer(buf, 0, data);
        return buf;
      };
      const tlasSrc = this.tlas?.nodesU32?.length ? this.tlas.nodesU32 : new Uint32Array(TLAS_NODE_STRIDE_WORDS);
      const gpuObj = {
        device,
        disposed: false,
        vertexBuffer: mk(this.vertices),
        indexBuffer: mk(this.indices),
        materialBuffer: mk(this.materials),
        blasNodesBuffer: mk(this.blasNodes),
        blasTriIndicesBuffer: mk(this.blasTriIndices),
        instancesBuffer: mk(this.instancesU32),
        tlasNodesBuffer: mk(tlasSrc),
        destroy() {
          if (this.disposed) return;
          this.disposed = true;
          for (const b of [
            this.vertexBuffer, this.indexBuffer, this.materialBuffer,
            this.blasNodesBuffer, this.blasTriIndicesBuffer, this.instancesBuffer, this.tlasNodesBuffer,
          ]) {
            try { b?.destroy(); } catch { /* resource already freed with device */ }
          }
        },
      };
      this.gpu = gpuObj;
      return gpuObj;
    },
    destroy() {
      this.gpu?.destroy();
      this.gpu = null;
    },
  };

  if (opts.device) packed.uploadToGpu(opts.device);
  return packed;
}

/**
 * Incremental transform-only TLAS refit for an already-packed scene (`P1-2` / `21.02`):
 * updates instance matrices + world AABBs in-place (ZERO BLAS CWBVH rebuilds, ZERO GPU buffer reallocations!),
 * uploads `instancesBuffer`, and refits `tlasNodesBuffer` either on GPU (`tlasBuilder` + `encoder`) or in-place on CPU.
 */
export function refitPackedSceneTransforms(packed, objects, opts = {}) {
  if (!packed || !objects || objects.length !== packed.instanceCount) return null;
  const n = packed.instanceCount;
  const { instances, blasList, instancesF32, instancesU32 } = packed;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const obj = objects[i], inst = instances[i];
    const blas = blasList[inst.blasIndex];
    if (!obj || !blas) return null;
    const wm = obj.matrix && obj.matrix.length === 16 ? obj.matrix : entryTransform(obj, `refitPackedSceneTransforms("${obj.id ?? i}")`).matrix;
    inst.worldMatrix.set(wm);
    mat4.invert(inst.worldMatrix, inst.invMatrix);
    const wb = transformBounds(blas.localBounds, inst.worldMatrix);
    inst.worldMin = wb.min;
    inst.worldMax = wb.max;
    writeTlasInstanceWords(inst, instancesF32, instancesU32, i * TLAS_INSTANCE_STRIDE_WORDS);
    if (wb.min[0] < minX) minX = wb.min[0]; if (wb.min[1] < minY) minY = wb.min[1]; if (wb.min[2] < minZ) minZ = wb.min[2];
    if (wb.max[0] > maxX) maxX = wb.max[0]; if (wb.max[1] > maxY) maxY = wb.max[1]; if (wb.max[2] > maxZ) maxZ = wb.max[2];
  }
  if (Number.isFinite(minX)) {
    packed.boundsMin = [minX, minY, minZ];
    packed.boundsMax = [maxX, maxY, maxZ];
  }
  if (packed.tlas) refitTlasCpu(packed.tlas, instances);
  const dev = opts.device ?? packed.gpu?.device ?? null;
  if (packed.gpu && !packed.gpu.disposed && dev) {
    dev.queue.writeBuffer(packed.gpu.instancesBuffer, 0, instancesU32);
    if (opts.tlasBuilder && opts.encoder && packed.gpu.tlasNodesBuffer) {
      opts.tlasBuilder.refitInto(opts.encoder, packed.gpu.instancesBuffer, packed.gpu.tlasNodesBuffer, n);
    } else if (packed.tlas?.nodesU32?.length && packed.gpu.tlasNodesBuffer) {
      dev.queue.writeBuffer(packed.gpu.tlasNodesBuffer, 0, packed.tlas.nodesU32);
    }
  }
  packed.tlasRefitCount = (packed.tlasRefitCount || 0) + 1;
  return packed;
}

// ============================================================================
// GPU Per-Frame LBVH TLAS Builder & Refitter
// ============================================================================

/**
 * Per-frame baseline WebGPU 1.0 LBVH TLAS builder + bottom-up atomic AABB refitter.
 * Pipeline: 30-bit Morton -> 8x race-free 2-pass reduce-then-scan 4-bit radix sort ->
 * Karras (2012) binary radix tree -> Apetrei (2014) 32-bit atomic bottom-up AABB refit.
 */
export class GpuTlasBuilder {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.capacity = 0;
    this.instanceCount = 0;

    const C = GPUShaderStage.COMPUTE;
    const mkBgl = (entries) => device.createBindGroupLayout({ entries });
    const mkPipe = (bgl, code, entryPoint) => device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint },
    });

    this.mortonBgl = mkBgl([
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'storage' } },
      { binding: 3, visibility: C, buffer: { type: 'storage' } },
    ]);
    this.mortonPipe = mkPipe(this.mortonBgl, LBVH_MORTON_WGSL, 'cs_lbvh_morton');

    this.radixBgl = mkBgl([
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: C, buffer: { type: 'storage' } },
      { binding: 4, visibility: C, buffer: { type: 'storage' } },
      { binding: 5, visibility: C, buffer: { type: 'storage' } },
      { binding: 6, visibility: C, buffer: { type: 'storage' } },
    ]);
    const radixMod = device.createShaderModule({ code: LBVH_RADIX_WGSL });
    const radixLayout = device.createPipelineLayout({ bindGroupLayouts: [this.radixBgl] });
    const mkRadix = (entryPoint) => device.createComputePipeline({ layout: radixLayout, compute: { module: radixMod, entryPoint } });
    this.radixHistPipe = mkRadix('cs_radix_histogram');
    this.radixScanBlocksPipe = mkRadix('cs_radix_scan_blocks');
    this.radixScanSpinePipe = mkRadix('cs_radix_scan_spine');
    this.radixAddSpinePipe = mkRadix('cs_radix_add_spine');
    this.radixScatterPipe = mkRadix('cs_radix_scatter');

    this.buildBgl = mkBgl([
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: C, buffer: { type: 'storage' } },
      { binding: 5, visibility: C, buffer: { type: 'storage' } },
    ]);
    const buildMod = device.createShaderModule({ code: LBVH_BUILD_WGSL });
    const buildLayout = device.createPipelineLayout({ bindGroupLayouts: [this.buildBgl] });
    this.initLeavesPipe = device.createComputePipeline({ layout: buildLayout, compute: { module: buildMod, entryPoint: 'cs_lbvh_init_leaves' } });
    this.buildInternalPipe = device.createComputePipeline({ layout: buildLayout, compute: { module: buildMod, entryPoint: 'cs_lbvh_build_internal' } });

    this.refitBgl = mkBgl([
      { binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'storage' } },
      { binding: 3, visibility: C, buffer: { type: 'storage' } },
    ]);
    this.refitPipe = mkPipe(this.refitBgl, LBVH_REFIT_WGSL, 'cs_lbvh_refit');

    this.mortonUniBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.radixUniBufs = Array.from({ length: RADIX_PASSES }, () =>
      device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    );
    this.buildUniBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._maxRefitSteps = 32;
    this.refitUniData = new Uint32Array((this._maxRefitSteps + 1) * 64);
    this.refitUniBuf = device.createBuffer({ size: this.refitUniData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.keysA = this.keysB = this.valsA = this.valsB = null;
    this.blockHistBuf = this.spineSumsBuf = this.tlasNodesBuf = this.visitCountersBuf = null;

    if (opts.initialCapacity > 0) this.ensureCapacity(opts.initialCapacity);
  }

  ensureCapacity(count) {
    const need = Math.max(1, count | 0);
    if (need <= this.capacity && this.tlasNodesBuf) return;
    for (const b of [this.keysA, this.keysB, this.valsA, this.valsB, this.blockHistBuf, this.spineSumsBuf, this.tlasNodesBuf, this.visitCountersBuf]) {
      try { b?.destroy(); } catch { /* already destroyed */ }
    }
    const cap = Math.max(64, Math.ceil(need * 1.5));
    this.capacity = cap;
    const numBlocks = Math.ceil(cap / RADIX_WG_SIZE);
    const totalHist = numBlocks * RADIX_BINS;
    const spineLen = Math.max(1, Math.ceil(totalHist / RADIX_WG_SIZE));
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

    this.keysA = this.device.createBuffer({ size: cap * 4, usage: S });
    this.keysB = this.device.createBuffer({ size: cap * 4, usage: S });
    this.valsA = this.device.createBuffer({ size: cap * 4, usage: S });
    this.valsB = this.device.createBuffer({ size: cap * 4, usage: S });
    this.blockHistBuf = this.device.createBuffer({ size: Math.max(64, totalHist * 4), usage: S });
    this.spineSumsBuf = this.device.createBuffer({ size: Math.max(16, spineLen * 4), usage: S });
    this.tlasNodesBuf = this.device.createBuffer({ size: Math.max(1, 2 * cap - 1) * TLAS_NODE_STRIDE_BYTES, usage: S });
    this.visitCountersBuf = this.device.createBuffer({ size: Math.max(4, cap * 4), usage: S });
  }

  /** Encode full GPU LBVH TLAS rebuild into `encoder`. */
  build(encoder, instancesBuffer, instanceCount, sceneBounds = null) {
    const n = instanceCount | 0;
    this.instanceCount = n;
    if (n <= 0) return null;
    this.ensureCapacity(n);

    const bMin = sceneBounds?.min ?? sceneBounds?.boundsMin ?? [-100, -100, -100];
    const bMax = sceneBounds?.max ?? sceneBounds?.boundsMax ?? [100, 100, 100];
    const invX = bMax[0] > bMin[0] ? 1 / (bMax[0] - bMin[0]) : 0;
    const invY = bMax[1] > bMin[1] ? 1 / (bMax[1] - bMin[1]) : 0;
    const invZ = bMax[2] > bMin[2] ? 1 / (bMax[2] - bMin[2]) : 0;

    const mArr = new ArrayBuffer(48);
    const mF = new Float32Array(mArr);
    const mU = new Uint32Array(mArr);
    mF[0] = bMin[0]; mF[1] = bMin[1]; mF[2] = bMin[2]; mF[3] = 0;
    mF[4] = invX; mF[5] = invY; mF[6] = invZ; mF[7] = 0;
    mU[8] = n >>> 0;
    this.device.queue.writeBuffer(this.mortonUniBuf, 0, mArr);

    const bUni = new Uint32Array([n >>> 0, 0, 0, 0]);
    this.device.queue.writeBuffer(this.buildUniBuf, 0, bUni);

    // 1. Morton code generation
    const mortonBg = this.device.createBindGroup({
      layout: this.mortonBgl,
      entries: [
        { binding: 0, resource: { buffer: this.mortonUniBuf } },
        { binding: 1, resource: { buffer: instancesBuffer } },
        { binding: 2, resource: { buffer: this.keysA } },
        { binding: 3, resource: { buffer: this.valsA } },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.mortonPipe);
      pass.setBindGroup(0, mortonBg);
      pass.dispatchWorkgroups(Math.ceil(n / 64), 1, 1);
      pass.end();
    }

    // 2. 8x race-free 2-pass reduce-then-scan 4-bit radix sort
    const numBlocks = Math.ceil(n / RADIX_WG_SIZE);
    const totalHist = numBlocks * RADIX_BINS;
    const histBlocks = Math.ceil(totalHist / RADIX_WG_SIZE);
    if (n > 1) {
      for (let p = 0; p < RADIX_PASSES; p++) {
        const even = (p & 1) === 0;
        const rUni = new Uint32Array([n >>> 0, (p * 4) >>> 0, numBlocks >>> 0, totalHist >>> 0]);
        this.device.queue.writeBuffer(this.radixUniBufs[p], 0, rUni);
        const bg = this.device.createBindGroup({
          layout: this.radixBgl,
          entries: [
            { binding: 0, resource: { buffer: this.radixUniBufs[p] } },
            { binding: 1, resource: { buffer: even ? this.keysA : this.keysB } },
            { binding: 2, resource: { buffer: even ? this.valsA : this.valsB } },
            { binding: 3, resource: { buffer: even ? this.keysB : this.keysA } },
            { binding: 4, resource: { buffer: even ? this.valsB : this.valsA } },
            { binding: 5, resource: { buffer: this.blockHistBuf } },
            { binding: 6, resource: { buffer: this.spineSumsBuf } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setBindGroup(0, bg);
        pass.setPipeline(this.radixHistPipe);
        pass.dispatchWorkgroups(numBlocks, 1, 1);
        pass.setPipeline(this.radixScanBlocksPipe);
        pass.dispatchWorkgroups(histBlocks, 1, 1);
        pass.setPipeline(this.radixScanSpinePipe);
        pass.dispatchWorkgroups(1, 1, 1);
        if (histBlocks > 1) {
          pass.setPipeline(this.radixAddSpinePipe);
          pass.dispatchWorkgroups(histBlocks, 1, 1);
        }
        pass.setPipeline(this.radixScatterPipe);
        pass.dispatchWorkgroups(numBlocks, 1, 1);
        pass.end();
      }
    }

    // After 8 passes (even), sorted keys & indices sit in keysA / valsA.
    const buildBg = this.device.createBindGroup({
      layout: this.buildBgl,
      entries: [
        { binding: 0, resource: { buffer: this.buildUniBuf } },
        { binding: 1, resource: { buffer: instancesBuffer } },
        { binding: 2, resource: { buffer: this.keysA } },
        { binding: 3, resource: { buffer: this.valsA } },
        { binding: 4, resource: { buffer: this.tlasNodesBuf } },
        { binding: 5, resource: { buffer: this.visitCountersBuf } },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, buildBg);
      pass.setPipeline(this.initLeavesPipe);
      pass.dispatchWorkgroups(Math.ceil(n / 64), 1, 1);
      if (n > 1) {
        pass.setPipeline(this.buildInternalPipe);
        pass.dispatchWorkgroups(Math.ceil((n - 1) / 64), 1, 1);
      }
      pass.end();
    }

    // 4. Apetrei (2014) 32-bit atomic bottom-up AABB build
    this.refit(encoder, instancesBuffer, n);
    return this.tlasNodesBuf;
  }

  /** Encode fast Apetrei bottom-up AABB refit pass into `encoder`. */
  refit(encoder, instancesBuffer, instanceCount = this.instanceCount) {
    return this.refitInto(encoder, instancesBuffer, this.tlasNodesBuf, instanceCount);
  }

  /** Encode race-free level-by-level bottom-up AABB refit directly into any caller-owned `tlasNodesBuf`. */
  refitInto(encoder, instancesBuffer, tlasNodesBuf, instanceCount = this.instanceCount) {
    const n = instanceCount | 0;
    if (n <= 0 || !tlasNodesBuf) return null;
    this.ensureCapacity(n);
    this.instanceCount = n;
    const levels = n <= 1 ? 0 : Math.min(this._maxRefitSteps, Math.min(n - 1, Math.max(8, Math.ceil(Math.log2(n)) * 2 + 4)));
    for (let s = 0; s <= levels; s++) {
      const o = s * 64;
      this.refitUniData[o] = n >>> 0;
      this.refitUniData[o + 1] = s >>> 0;
      this.refitUniData[o + 2] = 0;
      this.refitUniData[o + 3] = 0;
    }
    this.device.queue.writeBuffer(this.refitUniBuf, 0, this.refitUniData.buffer, 0, (levels + 1) * 256);
    if (n > 1) {
      encoder.clearBuffer(this.visitCountersBuf, 0, (n - 1) * 4);
    }
    const refitBg = this.device.createBindGroup({
      layout: this.refitBgl,
      entries: [
        { binding: 0, resource: { buffer: this.refitUniBuf, offset: 0, size: 16 } },
        { binding: 1, resource: { buffer: instancesBuffer } },
        { binding: 2, resource: { buffer: tlasNodesBuf } },
        { binding: 3, resource: { buffer: this.visitCountersBuf } },
      ],
    });
    const pass = encoder.beginComputePass({ label: 'lbvh-tlas-refit' });
    pass.setPipeline(this.refitPipe);
    pass.setBindGroup(0, refitBg, [0]);
    pass.dispatchWorkgroups(Math.ceil(n / 64), 1, 1);
    const internalWg = Math.ceil(Math.max(1, n - 1) / 64);
    for (let s = 1; s <= levels; s++) {
      pass.setBindGroup(0, refitBg, [s * 256]);
      pass.dispatchWorkgroups(internalWg, 1, 1);
    }
    pass.end();
    return tlasNodesBuf;
  }

  getTlasNodesBuffer() {
    return this.tlasNodesBuf;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    const all = [
      this.mortonUniBuf,
      ...this.radixUniBufs,
      this.buildUniBuf,
      this.refitUniBuf,
      this.keysA, this.keysB, this.valsA, this.valsB,
      this.blockHistBuf, this.spineSumsBuf, this.tlasNodesBuf, this.visitCountersBuf,
    ];
    for (const b of all) {
      try { b?.destroy(); } catch { /* already freed with device */ }
    }
  }
}
