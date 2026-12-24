// @gelatin/engine/meshlet — Late-2026 Virtual Geometry & Cluster-LOD DAG Runtime:
//   - Real Cluster LOD DAG via `#![no_std]` SIMD128 `crates/gelatin-meshlet` WASM / Blob Worker + JS fallback
//   - Quantised 16 B/vert + u8x3 Multi-Slab GPU Storage Pools (respects mobile 128 MiB limit)
//   - Single-Dispatch `var<workgroup>` 8-Way Group-BVH Traversal + Workgroup-Compacted Atomics (`G4_STATS`)
//   - Two-Pass Auto-Thresholded Hi-Z Occlusion Culling (persistent visibility bitmask + 2-pass `var<workgroup>` HZB)
//   - Lazy Desktop Fragment Depth-Equal `r32uint` VisBuffer (`visbuffer.mjs`) + Mobile TBDR 1x Forward
//   - Lazy Phase 5 Unique-Geometry DAG-Page Streaming (`stream.mjs`)
// 100% Baseline WebGPU 1.0 legal (<= 8 storage buffers/stage, <= 16 sampled textures/stage, <= 16 KB workgroup mem).

import { SKY_STRUCTS, PBR_SHADING_CORE_WGSL, materialTraits, traitBits, injectDdgiWgsl } from '../gpu/pbr-include.mjs';
import { extractReversedZFrustumPlanes } from '../gpu/frustum.mjs';
import { packMaterialGpu } from '../gpu/material-pack.mjs';
import {
  ANYTHING, clamp, mat4, normalizeMaterial, normalizeTransform, numberFrom, oneOf,
  parseColorLinear, readOptions, resolveUniquePickId, TEXTURE_SLOTS, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import {
  MESHLET_DESC_BYTES,
  MESHLET_QVERT_BYTES,
  MESHLET_BVH_BYTES,
  MESHLET_INSTANCE_BYTES,
  ROOT_PARENT_ERROR,
  DEFAULT_MAX_SLAB_BYTES,
  buildClodHierarchy,
  buildMeshletHierarchyAsync as buildClodHierarchyAsync,
  primeMeshletWasm,
  computeSmoothNormals,
  computeMeshContentHash,
  openMeshletCache,
  packMultiSlabAssets,
} from './clod.mjs';

export {
  MESHLET_DESC_BYTES,
  MESHLET_QVERT_BYTES,
  MESHLET_BVH_BYTES,
  MESHLET_INSTANCE_BYTES,
  DEFAULT_MAX_SLAB_BYTES,
  primeMeshletWasm,
  computeMeshContentHash,
  openMeshletCache,
  packMultiSlabAssets,
};

const LIGHTMAP_BIT = /* @__PURE__ */ traitBits({ LIGHTMAP: true });
const MAX_VISIBLE_CLUSTERS = 1 << 20;
const DEFAULT_HIZ_MIN_CLUSTERS = 500;
const DEFAULT_BVH_MIN_CLUSTERS = 128;
const GIANT_SINGLE_INSTANCE_BVH_THRESHOLD = 8192;
const len3 = Math.hypot;

// Lazy dynamic chunk loaders (0 KB in base @gelatin/engine/meshlet bundle; clear promise on rejection so retries succeed `32.09`!)
import { HIZ_WORKGROUP_WGSL, HIZ_WORKGROUP_CHAIN_WGSL, ensureHiZImpl, buildHiZPyramidImpl } from './hiz.mjs';
export { HIZ_WORKGROUP_WGSL, HIZ_WORKGROUP_CHAIN_WGSL };

const makeLazy = (load) => {
  const s = { m: null, p: null };
  const fn = () => (s.m ? Promise.resolve(s.m) : (s.p ??= load().then((x) => (s.m = x), (e) => { s.p = null; throw e; })));
  fn.s = s;
  return fn;
};
const loadStatsMod = makeLazy(() => import('./stats.mjs'));
export const loadVisBufferModule = makeLazy(() => import('./visbuffer.mjs'));
export const loadMeshletStreamingModule = makeLazy(() => import('./stream.mjs'));
export const loadDagStreamerModule = makeLazy(() => import('./dag-streamer.mjs'));

export { buildClodHierarchy as buildMeshletHierarchy, buildClodHierarchyAsync as buildMeshletHierarchyAsync };

// ============================================================================
// Camera, Instances & Batch Bounds
// ============================================================================

function readCamera(camera, width, height) {
  const cam = camera ?? {}, v = cam.view;
  const eye = cam.pos ?? cam.position ?? cam.eye ?? (v ? [0, 4, 8].map((o) => -(v[o] * v[12] + v[o + 1] * v[13] + v[o + 2] * v[14])) : [0, 3, 10]);
  const given = cam.fovY ?? cam.fovDeg ?? cam.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given, near = cam.near ?? 0.05;
  const vp = cam.viewProjReversedZ ?? cam.viewProj ?? mat4.multiply(
    cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, Math.max(1, width) / Math.max(1, height), near, cam.far ?? 1500),
    v ?? mat4.lookAt(eye, cam.target ?? cam.lookAt ?? [0, 0, 0], cam.up ?? [0, 1, 0]),
  );
  const isOrtho = len3(vp[3], vp[7], vp[11]) < 1e-5 && Math.abs(vp[15]) > 1e-5, fy = len3(vp[1], vp[5], vp[9]);
  return { vp, eye, near, isOrtho, projScale: fy > 1e-7 ? (height / 2) * fy : height / (2 * Math.tan(fov / 2)) };
}

const pack4x8Unorm = (a, b, c, d) => [a, b, c, d].reduce((n, v, i) => n | (Math.round(clamp(v, 0, 1) * 255) << (i * 8)), 0) >>> 0;

const INSTANCE_KEYS = 'id assetIndex pos rot quat scale matrix materialIndex materialId color roughness metallic pickId errorScale lodBias disableConeCull'.split(' ');

function packInstancesBatch(assets, assetStarts, list, hasOwnMats = false, runtimeId = 'meshlet') {
  const arr = list ?? [{}];
  const buf = new ArrayBuffer(Math.max(1, arr.length) * MESHLET_INSTANCE_BYTES);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  const pos64 = new Float64Array(Math.max(1, arr.length) * 3);
  const largestLod = assets.map((a) => Math.max(a.stats.lod0Meshlets ?? 0, ...(a.lodRanges ?? []).map((l) => l.count)) || a.stats.totalMeshlets);
  const materials = new Uint32Array(arr.length), picks = new Map(), used = new Set();
  let work = 0, maxWorkTiles = 0, maxVisibleClusters = 0, lod0Tris = 0;

  for (let i = 0; i < arr.length; i++) {
    const inst = arr[i] ?? {}, aIdx = inst.assetIndex ?? 0, where = `meshlet instance ${inst.id ?? i}`;
    if (!assets[aIdx]) throw new RangeError(`Meshlet instance ${i}: bad assetIndex ${aIdx}`);
    warnUnknownKeys(inst, INSTANCE_KEYS, where);
    const a = assets[aIdx], mc = a.stats.totalMeshlets;
    const m = normalizeTransform(inst, null, where).matrix, o = i * 24;
    const [m0, m1, m2, , m4, m5, m6, , m8, m9, m10, , m12, m13, m14] = m;
    const s0 = len3(m0, m1, m2), s1 = len3(m4, m5, m6), s2 = len3(m8, m9, m10);
    const maxS = Math.max(s0, s1, s2, 1e-6), minS = Math.min(s0, s1, s2), aspect = minS > 1e-6 ? maxS / minS : 1e6;
    const isSheared = Math.abs(m0 * m4 + m1 * m5 + m2 * m6) + Math.abs(m0 * m8 + m1 * m9 + m2 * m10) + Math.abs(m4 * m8 + m5 * m9 + m6 * m10) > maxS * maxS * 0.02;
    const det = m0 * (m5 * m10 - m6 * m9) - m4 * (m1 * m10 - m2 * m9) + m8 * (m1 * m6 - m2 * m5);
    const material = inst.materialIndex ?? inst.materialId, col = parseColorLinear(inst.color, null, where);
    const hasR = inst.roughness != null, hasM = inst.metallic != null;
    const flags = ((det < 0 || aspect > 2.5 || isSheared || inst.disableConeCull) ? 1 : 0) | (col ? 2 : 0) | (hasR ? 4 : 0) | (hasM ? 8 : 0)
      | (!hasOwnMats && material == null && (col || hasR || hasM) ? 16 : 0) | (det < 0 ? 32 : 0);
    const id = inst.id != null ? String(inst.id) : `${runtimeId}_${i}`;
    const pickId = resolveUniquePickId(`${runtimeId}:${i}:${id}`, used, inst.pickId ?? null);
    picks.set(pickId, { id, instanceIndex: i });
    if (material != null && !(Number.isInteger(material) && material >= 0)) warnOnce(`${where}: material must be chosen by its place in the list, not by ${JSON.stringify(material)}`);
    materials[i] = material ?? 0;
    const rp = inst.matrix?.length >= 16 ? [m12, m13, m14] : inst.pos;
    pos64.set([Number(rp?.[0] ?? m12 ?? 0), Number(rp?.[1] ?? m13 ?? 0), Number(rp?.[2] ?? m14 ?? 0)], i * 3);
    f32.set([m0, m4, m8, m12, m1, m5, m9, m13, m2, m6, m10, m14, maxS, inst.errorScale ?? 1, inst.lodBias ?? 0, aspect], o);
    u32.set([assetStarts[aIdx], mc, materials[i], pickId, pack4x8Unorm(...(col ?? [1, 1, 1]), hasR ? clamp(Number(inst.roughness), 0.03, 0.98) : 0.42), pack4x8Unorm(hasM ? Number(inst.metallic) : 0, 0, 0, 0), flags, aIdx], o + 16);
    work += mc;
    lod0Tris += a.stats.lod0Tris ?? a.stats.lod0Triangles ?? 0;
    maxWorkTiles += Math.ceil(largestLod[aIdx] / 64);
    maxVisibleClusters += largestLod[aIdx];
  }
  return { buf, f32, u32, pos64, count: arr.length, totalWork: work, maxWorkTiles, maxVisibleClusters, lod0Tris, picks, materials, usedMaterials: [...new Set(materials)] };
}

function computeBatchWorldBounds(assets, batchData) {
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  const f = batchData.f32, u = batchData.u32;
  for (let i = 0; i < batchData.count; i++) {
    const o = i * 24, a = assets[u[o + 23]], bc = a.bounds.center, br = a.bounds.radius * f[o + 12];
    for (let k = 0; k < 3; k++) {
      const r = o + k * 4, w = f[r] * bc[0] + f[r + 1] * bc[1] + f[r + 2] * bc[2] + f[r + 3];
      if (w - br < mn[k]) mn[k] = w - br;
      if (w + br > mx[k]) mx[k] = w + br;
    }
  }
  if (!Number.isFinite(mn[0])) return null;
  const c = [0, 1, 2].map((k) => (mn[k] + mx[k]) * 0.5);
  return { center: c, radius: Math.max(0.05, len3(mx[0] - c[0], mx[1] - c[1], mx[2] - c[2])) };
}

// ============================================================================
// CPU Reference Evaluator (True CLOD DAG 8-Way Group-BVH Cut + S^2 Cone Cull)
// ============================================================================

const CUT_SETTINGS = /* @__PURE__ */ (() => ({
  ...Object.fromEntries('enableConeCull enableFrustumCull enableLodCut'.split(' ').map((k) => [k, ANYTHING])),
  errorThresholdPx: numberFrom(0), forcedLod: numberFrom(-1, 15), maxDrawDist: numberFrom(0), cullMode: oneOf(['none', 'front', 'back']),
}))();

export function evaluateMeshletCutCPU(assetOrAssets, instances = [{}], camera = {}, settings = {}) {
  const opts = readOptions(settings, { ...CUT_SETTINGS, width: numberFrom(1), height: numberFrom(1) }, 'evaluateMeshletCutCPU');
  const assets = Array.isArray(assetOrAssets) ? assetOrAssets : [assetOrAssets];
  const width = camera.width ?? opts.width ?? 1280, height = camera.height ?? opts.height ?? 720;
  const { vp, eye: camPos, isOrtho, projScale } = readCamera(camera, width, height);
  const planes = new Float32Array(24);
  extractReversedZFrustumPlanes(vp, planes);

  const [thresh, cullMode, useFrustum, useLod, forcedLod, maxDrawDist] = [opts.errorThresholdPx ?? 1.5, opts.cullMode ?? 'back', opts.enableFrustumCull !== false, opts.enableLodCut !== false, opts.forcedLod != null ? (opts.forcedLod | 0) : -1, opts.maxDrawDist ?? 0];
  const useCone = opts.enableConeCull !== false && cullMode === 'back' && !isOrtho;
  const assetStarts = new Uint32Array(assets.length);
  let cursorM = 0, maxLods = 1;
  assets.forEach((a, i) => { assetStarts[i] = cursorM; cursorM += a.stats.totalMeshlets; maxLods = Math.max(maxLods, a.stats.lodLevels); });
  const batch = packInstancesBatch(assets, assetStarts, instances), { f32: iF32, u32: iU32 } = batch;
  const visible = [], perLodVisible = new Array(maxLods).fill(0), perLodTriangles = new Array(maxLods).fill(0), stack = new Int32Array(512);
  let visibleTriangles = 0, culledFrustum = 0, culledCone = 0, culledLod = 0, bvhNodesVisited = 0;
  const pErr = (err, x, y, z, r, es) => (err >= ROOT_PARENT_ERROR * 0.5 ? 1e30 : ((err * es) / (isOrtho ? 1 : Math.max(len3(x - camPos[0], y - camPos[1], z - camPos[2]) + r, 0.05))) * projScale);
  const outF = (x, y, z, r) => {
    if (!useFrustum) return false;
    for (let p = 0; p < 24; p += 4) if (planes[p] * x + planes[p + 1] * y + planes[p + 2] * z + planes[p + 3] < -r) return true;
    return false;
  };
  for (let ii = 0; ii < batch.count; ii++) {
    const io = ii * 24, aIdx = iU32[io + 23], asset = assets[aIdx], mF = asset.meshletDescriptors, mU = asset.meshletDescriptorsU32, mc = asset.stats.totalMeshlets;
    const lodS = asset.lodSpheres?.length >= mc * 4 ? asset.lodSpheres : null;
    const lrs = asset.lodRanges ?? [{ start: 0, count: mc, minErr: 0, maxParentErr: ROOT_PARENT_ERROR }];
    const [m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz, bScale, eSc, lodBias] = iF32.subarray(io, io + 15);
    const es = bScale * eSc * (2 ** -lodBias), noCone = (iU32[io + 22] & 1) !== 0;
    const xf = (x, y, z) => [m00 * x + m01 * y + m02 * z + tx, m10 * x + m11 * y + m12 * z + ty, m20 * x + m21 * y + m22 * z + tz];
    const cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const r0 = [m00, m01, m02], cf = [cr([m10, m11, m12], [m20, m21, m22]), cr([m20, m21, m22], r0), cr(r0, [m10, m11, m12])];
    const cfS = (r0[0] * cf[0][0] + r0[1] * cf[0][1] + r0[2] * cf[0][2]) < 0 ? -1 : 1;
    const [owx, owy, owz] = xf(...asset.bounds.center), owr = asset.bounds.radius * bScale;
    const ods = len3(owx - camPos[0], owy - camPos[1], owz - camPos[2]);
    if (outF(owx, owy, owz, owr) || (maxDrawDist > 0 && ods - owr > maxDrawDist) || (useFrustum && (isOrtho ? owr : owr / Math.max(ods, 0.05)) * projScale < 0.45)) { culledFrustum += mc; continue; }
    const testCl = (mi, dag) => {
      const mo = mi * 20, [wx, wy, wz] = xf(mF[mo], mF[mo + 1], mF[mo + 2]), wr = mF[mo + 3] * bScale;
      if (dag) {
        const [px, py, pz] = xf(mF[mo + 4], mF[mo + 5], mF[mo + 6]);
        let lx = wx, ly = wy, lz = wz, lr = wr;
        if (lodS) {
          const lo = mi * 4;
          [lx, ly, lz] = xf(lodS[lo], lodS[lo + 1], lodS[lo + 2]);
          lr = lodS[lo + 3] * bScale;
        }
        if (!(pErr(mF[mo + 12], lx, ly, lz, -lr, es) <= thresh && pErr(mF[mo + 13], px, py, pz, -mF[mo + 7] * bScale, es) > thresh)) { culledLod++; return; }
      }
      const dx = wx - camPos[0], dy = wy - camPos[1], dz = wz - camPos[2], dist = len3(dx, dy, dz);
      if (outF(wx, wy, wz, wr) || (maxDrawDist > 0 && dist - wr > maxDrawDist)) { culledFrustum++; return; }
      const cut = mF[mo + 11];
      if (useCone && !noCone && cut < 1.5) {
        const kp = Math.max(iF32[io + 15] || 1, 1);
        const ec = kp > 1.005 ? (kp * cut) / Math.sqrt(Math.max(1 + (kp * kp - 1) * cut * cut, 1e-6)) : cut;
        if (ec < 0.99) {
          const [wax, way, waz] = cf.map((c) => (c[0] * mF[mo + 8] + c[1] * mF[mo + 9] + c[2] * mF[mo + 10]) * cfS);
          if ((dx * wax + dy * way + dz * waz) / (len3(wax, way, waz) || 1) > ec * dist + wr) { culledCone++; return; }
        }
      }
      const lod = clamp(Math.round(mF[mo + 14]), 0, maxLods - 1), tc = mU[mo + 17];
      visible.push({ instanceIndex: ii, meshletIndex: assetStarts[aIdx] + mi, localMeshletIndex: mi, lodLevel: lod, triCount: tc });
      visibleTriangles += tc; perLodVisible[lod]++; perLodTriangles[lod] += tc;
    };
    if (!useLod || forcedLod >= 0) {
      const lr = lrs[forcedLod >= 0 ? Math.min(forcedLod, Math.max(0, lrs.length - 1)) : 0];
      if (mc > lr.count) culledLod += mc - lr.count;
      for (let mi = lr.start; mi < lr.start + lr.count; mi++) testCl(mi, false);
    } else if (asset.bvhNodes?.length >= 8) {
      const bU = asset.bvhNodes, bF = new Float32Array(bU.buffer, bU.byteOffset, bU.length);
      let sp = 0; stack[sp++] = 0;
      while (sp > 0) {
        const nb = stack[--sp] * 8; bvhNodesVisited++;
        const [nx, ny, nz] = xf(bF[nb], bF[nb + 1], bF[nb + 2]), nr = bF[nb + 3] * bScale;
        if (pErr(bF[nb + 4], nx, ny, nz, nr, es) > thresh || pErr(bF[nb + 5], nx, ny, nz, -nr, es) <= thresh || outF(nx, ny, nz, nr)) continue;
        const tag = bU[nb + 7], start = bU[nb + 6], cnt = tag & 0x7fffffff;
        if (tag & 0x80000000) for (let c = start; c < start + cnt; c++) testCl(c, true);
        else for (let c = cnt - 1; c >= 0; c--) if (sp < 512) stack[sp++] = start + c;
      }
    } else for (let mi = 0; mi < mc; mi++) testCl(mi, true);
  }
  const pct = (n, d) => (d > 0 ? +((n / d) * 100).toFixed(2) : 0);
  return {
    visible, totalClusters: batch.totalWork, visibleClusters: visible.length, visibleTriangles, lod0Triangles: batch.lod0Tris,
    culledFrustum, culledCone, culledLod, bvhNodesVisited,
    cullPercent: pct(batch.totalWork - visible.length, batch.totalWork),
    coneCullPercent: pct(culledCone, Math.max(1, visible.length + culledCone)),
    perLodVisible, perLodTriangles,
  };
}

// ============================================================================
// Baseline WebGPU 1.0 WGSL Shaders:
//   1. 2-Pass `var<workgroup>` HZB Builder (< 16 KB workgroup mem, <= 4 storage tex)
//   2. Single-Dispatch `var<workgroup>` 8-Way Group-BVH Traversal + Workgroup-Compacted Atomics
//      + `override G4_STATS: bool = false` + 2-Pass Hi-Z Persistent Visibility Bitmask
//   3. Quantised 16 B/vert + u8x3 Forward, Shadow & Pick Shaders (<= 8 storage buffers/stage!)
// ============================================================================

const gB = (g, arr, base = 0) => arr.map((d, i) => `@group(${g})@binding(${i + base})${d};`).join('');
const SHARED_WGSL = `struct MD{b:vec4f,pb:vec4f,cn:vec4f,er:vec2f,vo:u32,to:u32,packed:u32,gi:u32,pi:u32,ci:u32};struct MI{m0:vec4f,m1:vec4f,m2:vec4f,p:vec4f,d:vec4u,w:vec4u};struct BN{s:vec4f,mn:f32,mx:f32,c:u32,t:u32};struct AI{b:vec4f,i:vec4u,qb:vec4f,bvhInfo:vec4u,l:array<vec4f,8>};fn mN(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-10);}fn xP(i:MI,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}fn xN(i:MI,n:vec3f)->vec3f{let a=i.m0.xyz;let b=i.m1.xyz;let c=i.m2.xyz;let x=cross(b,c);let y=cross(c,a);let z=cross(a,b);return mN(vec3f(dot(x,n),dot(y,n),dot(z,n))*select(1.0,-1.0,dot(a,x)<0.0),vec3f(0.0,1.0,0.0));}fn oD(p:u32)->vec3f{let e=unpack2x16snorm(p);var v=vec3f(e.x,e.y,1.0-abs(e.x)-abs(e.y));if(v.z<0.0){v=vec3f((1.0-abs(v.y))*select(-1.0,1.0,v.x>=0.0),(1.0-abs(v.x))*select(-1.0,1.0,v.y>=0.0),v.z);}return mN(v,vec3f(0.0,1.0,0.0));}`;

const CULL_HDR = `override G4_STATS:bool=false;${SHARED_WGSL}struct MCU{pl:array<vec4f,6>,cam:vec4f,cp:vec4f,cnt:vec4u,ex:vec4u,pvp:mat4x4f,hz:vec4f};struct MIS{vc:atomic<u32>,ic:atomic<u32>,fv:u32,fi:u32,vc2:atomic<u32>,ic2:atomic<u32>,fv2:u32,fi2:u32,oc:atomic<u32>,pad0:u32,p1:u32,p2:u32,st:array<atomic<u32>,12>};@group(0)@binding(0)var<uniform>uc:MCU;fn mF(c:vec3f,r:f32)->bool{if((uc.cnt.w&1u)!=0u){for(var p=0u;p<6u;p++){let q=uc.pl[p];if(dot(q.xyz,c)+q.w<-r){return true;}}}return false;}fn mPE(e:f32,c:vec3f,r:f32,es:f32,isO:bool)->f32{if(e>=5e8){return 1e30;}return(e*es/select(max(length(c-uc.cam.xyz)+r,0.05),1.0,isO))*uc.cam.w;}`;

const HIZ_TEST_WGSL = `fn isHiZOccluded(c:vec3f,r:f32)->bool{if(uc.hz.w<0.5){return false;}let vp=uc.pvp;let cc=vp*vec4f(c,1.0);let wR=vec3f(vp[0].w,vp[1].w,vp[2].w);let isO=dot(wR,wR)<1e-8;if(!isO&&cc.w-r<=max(uc.cp.w,0.05)*1.15){return false;}let fw=select(mN(wR,vec3f(0.0,0.0,-1.0)),-mN(vec3f(vp[0].z,vp[1].z,vp[2].z),vec3f(0.0,0.0,1.0)),isO);let nc=vp*vec4f(c-fw*r,1.0);if(nc.w<=1e-4||nc.z/nc.w>=1.0){return false;}let nz=nc.z/nc.w;let rx=mN(cross(fw,select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(fw.y)>0.95)),vec3f(1.0,0.0,0.0));let dR=vp*vec4f(rx*r,0.0);let dU=vp*vec4f(cross(rx,fw)*r,0.0);let dF=vp*vec4f(fw*r,0.0);var mn=vec2f(2.0);var mx=vec2f(-1.0);for(var i=0u;i<8u;i++){let p=cc+dR*select(-1.0,1.0,(i&1u)!=0u)+dU*select(-1.0,1.0,(i&2u)!=0u)+dF*select(-1.0,1.0,(i&4u)!=0u);if(p.w<=1e-4){return false;}let nd=p.xy/p.w;let u=vec2f(nd.x*0.5+0.5,0.5-nd.y*0.5);mn=min(mn,u);mx=max(mx,u);}if(mx.x<=0.0||mn.x>=1.0||mx.y<=0.0||mn.y>=1.0){return false;}mn=clamp(mn,vec2f(0.0),vec2f(0.999999));mx=clamp(mx,vec2f(0.0),vec2f(0.999999));let hw=uc.hz.x;let hh=uc.hz.y;let mU=u32(clamp(ceil(log2(max(max((mx.x-mn.x)*hw,(mx.y-mn.y)*hh)*1.001,1.0))),0.0,uc.hz.z));let mI=i32(mU);let mw=max(1,i32(hw)>>mU);let mh=max(1,i32(hh)>>mU);let md=vec2i(mw,mh)-vec2i(1);let mf=vec2f(f32(mw),f32(mh));let a=clamp(vec2i(floor(mn*mf)),vec2i(),md);let b=clamp(vec2i(floor(mx*mf)),vec2i(),md);let hm=min(min(textureLoad(hz,a,mI).x,textureLoad(hz,vec2i(b.x,a.y),mI).x),min(textureLoad(hz,vec2i(a.x,b.y),mI).x,textureLoad(hz,b,mI).x));return nz<hm*0.999-1e-7;}`;

// Legacy single-mip Hi-Z & two-stage cull shaders (exported for compat/tests; @__PURE__ so tree-shaken from @gelatin/engine/meshlet)
const HIZ_HDR = `struct HZ{sw:u32,sh:u32,dw:u32,dh:u32};@group(0)@binding(0)var<uniform>u:HZ;@group(0)@binding(2)var dst:texture_storage_2d<r32float,write>;`;
export const HIZ_COPY_WGSL = /* @__PURE__ */ (() => `${HIZ_HDR}@group(0)@binding(1)var src:texture_depth_2d;@compute @workgroup_size(8,8,1)fn cs_hiz_copy(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let dw=max(u.dw,1u);let dh=max(u.dh,1u);let x0=(g.x*u.sw)/dw;let x1=min(max(x0+1u,((g.x+1u)*u.sw+dw-1u)/dw),u.sw);let y0=(g.y*u.sh)/dh;let y1=min(max(y0+1u,((g.y+1u)*u.sh+dh-1u)/dh),u.sh);var d=1.0;for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d=min(d,textureLoad(src,vec2i(i32(x),i32(y)),0));}}textureStore(dst,vec2i(g.xy),vec4f(d,0.0,0.0,1.0));}`)();
export const HIZ_DOWN_WGSL = /* @__PURE__ */ (() => `${HIZ_HDR}@group(0)@binding(1)var src:texture_2d<f32>;@compute @workgroup_size(8,8,1)fn cs_hiz_down(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let b=vec2i(g.xy)*2;let m=vec2i(max(i32(u.sw)-1,0),max(i32(u.sh)-1,0));textureStore(dst,vec2i(g.xy),vec4f(min(min(textureLoad(src,min(b,m),0).x,textureLoad(src,min(b+vec2i(1,0),m),0).x),min(textureLoad(src,min(b+vec2i(0,1),m),0).x,textureLoad(src,min(b+vec2i(1,1),m),0).x)),0.0,0.0,1.0));}`)();

export const MESHLET_BVH_CULL_WGSL = `${CULL_HDR}${gB(0, ['var<storage,read>ins:array<MI>', 'var<storage,read>ais:array<AI>', 'var<storage,read>bN:array<BN>', 'var<storage,read>ms:array<MD>', 'var<storage,read_write>vl:array<vec2u>', 'var<storage,read_write>oQ:array<vec2u>', 'var<storage,read_write>da:MIS', 'var<storage,read_write>pV:array<atomic<u32>>', 'var hz:texture_2d<f32>'], 1)}${HIZ_TEST_WGSL}var<workgroup>ws:array<u32,1024>;var<workgroup>wn:array<u32,512>;var<workgroup>wh:u32;var<workgroup>wx:u32;var<workgroup>wnh:atomic<u32>;var<workgroup>wvc:atomic<u32>;var<workgroup>wvb:u32;var<workgroup>wvo:u32;var<workgroup>wv:array<vec2u,128>;var<workgroup>woc:atomic<u32>;var<workgroup>wob:u32;var<workgroup>woo:u32;var<workgroup>wo:array<vec2u,64>;var<workgroup>wgMaxT:atomic<u32>;var<workgroup>wst:array<atomic<u32>,12>;var<workgroup>wtx:u32;var<workgroup>wty:u32;fn aS(k:u32,v:u32){if(G4_STATS){atomicAdd(&wst[k],v);}}fn fS(l:u32){if(G4_STATS&&l<10u){let s=atomicLoad(&wst[l]);if(s>0u){atomicAdd(&da.st[l],s);}}}fn iW(l:u32){if(l==0u){wh=0u;wx=0u;wvo=0u;woo=0u;atomicStore(&wnh,0u);atomicStore(&wvc,0u);atomicStore(&woc,0u);atomicStore(&wgMaxT,0u);}if(G4_STATS&&l<10u){atomicStore(&wst[l],0u);}workgroupBarrier();}fn vB(i:u32,m:u32,n:u32)->vec2u{let b=i*1024u+(m&1023u);return vec2u((b>>5u)%max(n,1u),1u<<(b&31u));}fn pOc(it:vec2u){let s=atomicAdd(&woc,1u);if(s<64u){wo[s]=it;}else{let g=atomicAdd(&da.oc,1u);if(g<uc.ex.y){oQ[g]=it;}}}fn aV(n:u32,p2:bool)->u32{if(p2){return min(atomicLoad(&da.ic),uc.cnt.z)+atomicAdd(&da.ic2,n);}return atomicAdd(&da.ic,n);}fn flW(l:u32,p2:bool){let mV=uc.cnt.z;let mO=uc.ex.y;workgroupBarrier();if(l==0u){let vc=min(atomicLoad(&wvc),128u);let oc=select(min(atomicLoad(&woc),64u),0u,p2);let mt=atomicLoad(&wgMaxT);wvo=vc;woo=oc;if(vc>0u){wvb=aV(vc,p2);}if(mt>0u){if(p2){atomicMax(&da.vc2,mt*3u);}else{atomicMax(&da.vc,mt*3u);}atomicStore(&wgMaxT,0u);}if(oc>0u){wob=atomicAdd(&da.oc,oc);}atomicStore(&wvc,0u);if(!p2){atomicStore(&woc,0u);}}workgroupBarrier();let vc=wvo;let oc=woo;for(var k=l;k<vc;k+=64u){let s=wvb+k;if(s<mV){vl[s]=wv[k];}}if(!p2&&l<oc){let s=wob+l;if(s<mO){oQ[s]=wo[l];}}workgroupBarrier();}fn tC(ii:u32,mi:u32,tP:bool,p2:bool){let n=ins[ii];let fl=uc.cnt.w;let isO=(fl&256u)!=0u;let bS=n.p.x;let es=bS*n.p.y*exp2(-n.p.z);let th=uc.cp.x;let mV=uc.cnt.z;let m=ms[mi];if((m.packed>>24u)!=0u){return;}let cP=xP(n,m.b.xyz);let cR=m.b.w*bS;let ld=(m.packed>>16u)&0xffu;if((fl&8u)!=0u){let ml=max(ais[n.w.w].i.x,1u)-1u;if(ld!=min((fl>>4u)&15u,ml)){aS(3u,1u);return;}}else if((fl&4u)!=0u){let am=ais[n.w.w];var lP=cP;var lR=cR;if(am.bvhInfo.z!=0u){let lm=mi-am.i.z;let e=bN[(am.bvhInfo.z-1u)+(lm>>1u)];let ls=select(e.s,vec4f(e.mn,e.mx,bitcast<f32>(e.c),bitcast<f32>(e.t)),(lm&1u)!=0u);lP=xP(n,ls.xyz);lR=ls.w*bS;}if(!(mPE(m.er.x,lP,-lR,es,isO)<=th&&mPE(m.er.y,xP(n,m.pb.xyz),-m.pb.w*bS,es,isO)>th)){aS(3u,1u);return;}}else if(ld!=0u){aS(3u,1u);return;}if(mF(cP,cR)){aS(1u,1u);return;}let toC=cP-uc.cam.xyz;let ds=length(toC);if((fl&512u)==0u&&uc.cp.y>0.0&&ds-cR>uc.cp.y){aS(1u,1u);return;}if((fl&2u)!=0u&&(n.w.z&1u)==0u&&m.cn.w<1.5){let kp=max(n.p.w,1.0);let cw=select(m.cn.w,(kp*m.cn.w)*inverseSqrt(max(1.0+(kp*kp-1.0)*m.cn.w*m.cn.w,1e-6)),kp>1.005);if(cw<0.99&&dot(toC,xN(n,m.cn.xyz))>cw*ds+cR){aS(2u,1u);return;}}if(isHiZOccluded(cP,cR)){if(tP&&!p2){pOc(vec2u(ii,mi));}else{if(p2){let vb=vB(ii,mi,arrayLength(&pV));atomicAnd(&pV[vb.x],~vb.y);}aS(8u,1u);}return;}if(p2){let vb=vB(ii,mi,arrayLength(&pV));atomicOr(&pV[vb.x],vb.y);}let tc=(m.packed>>8u)&0xffu;atomicMax(&wgMaxT,tc);let vs=atomicAdd(&wvc,1u);var kept=true;if(vs<128u){wv[vs]=vec2u(ii,mi);}else{let gV=aV(1u,p2);if(gV<mV){vl[gV]=vec2u(ii,mi);}else{kept=false;}}if(kept){aS(0u,tc);aS(4u+min(ld,3u),1u);}}fn nO(n:MI,nd:BN)->bool{let fl=uc.cnt.w;let bS=n.p.x;let nC=xP(n,nd.s.xyz);let nR=nd.s.w*bS;if(mF(nC,nR)){return false;}if((fl&4u)==0u||(fl&8u)!=0u){return true;}let isO=(fl&256u)!=0u;let es=bS*n.p.y*exp2(-n.p.z);let th=uc.cp.x;return mPE(nd.mn,nC,nR,es,isO)<=th&&mPE(nd.mx,nC,-nR,es,isO)>th;}fn nV(ii:u32,ni:u32,n:MI,nd:BN,tP:bool,p2:bool)->bool{if(!nO(n,nd)){return false;}if(isHiZOccluded(xP(n,nd.s.xyz),nd.s.w*n.p.x)){if(tP&&!p2){pOc(vec2u(ii,0x80000000u|ni));}else{aS(8u,select(1u,nd.t&0x7fffffffu,(nd.t&0x80000000u)!=0u));}return false;}return true;}fn fB(ii:u32,sN:u32,tP:bool,p2:bool){atomicAdd(&da.st[11],1u);let n=ins[ii];var lS:array<u32,64>;var lH=1u;lS[0]=sN;for(var st=0u;st<4096u;st++){if(lH==0u){break;}lH-=1u;let ni=lS[lH];let nd=bN[ni];if(nV(ii,ni,n,nd,tP,p2)){let cnt=nd.t&0x7fffffffu;if((nd.t&0x80000000u)!=0u){for(var c=0u;c<cnt;c++){tC(ii,nd.c+c,tP,p2);}}else{for(var c=0u;c<cnt;c++){if(lH<64u){lS[lH]=nd.c+c;lH+=1u;}else{atomicAdd(&da.st[11],1u);}}}}}}fn tB(ii:u32,tP:bool,p2:bool,l:u32){let n=ins[ii];for(var it=0u;it<2048u;it++){let cC=workgroupUniformLoad(&wh);if(cC==0u){break;}let wC=select(1u,min(cC,64u),cC<=512u);let rem=cC-wC;if(l<wC){let ni=ws[rem+l];let nd=bN[ni];if(nV(ii,ni,n,nd,tP,p2)){let cnt=nd.t&0x7fffffffu;if((nd.t&0x80000000u)==0u){let db=atomicAdd(&wnh,cnt);for(var c=0u;c<cnt;c++){if(db+c<512u){wn[db+c]=nd.c+c;}else{fB(ii,nd.c+c,tP,p2);}}}else{for(var c=0u;c<cnt;c++){tC(ii,nd.c+c,tP,p2);}}}}workgroupBarrier();if(l==0u){wx=min(atomicLoad(&wnh),512u);atomicStore(&wnh,0u);wvo=select(0u,1u,atomicLoad(&wvc)>=64u||(!p2&&atomicLoad(&woc)>=32u));}let nxt=workgroupUniformLoad(&wx);if(workgroupUniformLoad(&wvo)!=0u){flW(l,p2);}for(var k=l;k<nxt;k+=64u){if(rem+k<1024u){ws[rem+k]=wn[k];}else{fB(ii,wn[k],tP,p2);}}if(l==0u){wh=min(rem+nxt,1024u);}}let lH=workgroupUniformLoad(&wh);for(var k=l;k<lH;k+=64u){fB(ii,ws[k],tP,p2);}flW(l,p2);}@compute @workgroup_size(1)fn cs_reset_clod(){atomicStore(&da.vc,3u);atomicStore(&da.ic,0u);da.fv=0u;da.fi=0u;atomicStore(&da.vc2,3u);atomicStore(&da.ic2,0u);da.fv2=0u;da.fi2=0u;atomicStore(&da.oc,0u);da.pad0=0u;da.p1=1u;da.p2=1u;for(var k=0u;k<12u;k++){if(G4_STATS||k>9u){atomicStore(&da.st[k],0u);}}}@compute @workgroup_size(64)fn cs_bvh_traverse_pass1(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lv:vec3u,@builtin(num_workgroups)nwg:vec3u){let ii=wid.y*nwg.x+wid.x;let l=lv.x;if(ii>=uc.cnt.y){return;}iW(l);let n=ins[ii];let am=ais[n.w.w];let fl=uc.cnt.w;let tP=(fl&2048u)!=0u;if(am.bvhInfo.y!=0u){return;}if(l==0u){let wC=xP(n,am.b.xyz);let wR=am.b.w*n.p.x;let ds=length(wC-uc.cam.xyz);let pxR=select((wR/max(ds,0.05))*uc.cam.w,wR*uc.cam.w,(fl&256u)!=0u);if(mF(wC,wR)||((fl&512u)==0u&&((uc.cp.y>0.0&&ds-wR>uc.cp.y)||((fl&1u)!=0u&&pxR<0.45)))){aS(1u,am.i.y);}else if(isHiZOccluded(wC,wR)){if(tP){pOc(vec2u(ii,select(0x40000000u,0x80000000u|am.i.w,am.bvhInfo.x>0u)));}else{aS(8u,am.i.y);}}else if(am.bvhInfo.x>0u){ws[0]=am.i.w;wh=1u;}}tB(ii,tP,false,l);fS(l);}@compute @workgroup_size(64)fn cs_cull_direct(@builtin(global_invocation_id)gid:vec3u,@builtin(local_invocation_id)lv:vec3u){let l=lv.x;iW(l);let wi=gid.x;if(wi<uc.cnt.x){var acc=0u;for(var ii=0u;ii<uc.cnt.y;ii++){let n=ins[ii];let cn=n.d.y;if(wi<acc+cn){tC(ii,n.d.x+(wi-acc),(uc.cnt.w&2048u)!=0u,false);break;}acc+=cn;}}flW(l,false);fS(l);}@compute @workgroup_size(64)fn cs_hiz_retest_pass2(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lv:vec3u,@builtin(num_workgroups)nwg:vec3u){let l=lv.x;let idx=(wid.y*nwg.x+wid.x)*64u+l;iW(l);let ocTot=min(atomicLoad(&da.oc),uc.ex.y);if(idx<ocTot){let p=oQ[idx];if((p.y&0xc0000000u)==0u){tC(p.x,p.y,false,true);}else{let ts=atomicAdd(&woc,1u);if(ts<64u){wo[ts]=p;}}}flW(l,true);if(l==0u){woo=min(atomicLoad(&woc),64u);atomicStore(&woc,0u);}let nT=workgroupUniformLoad(&woo);for(var ti=0u;ti<nT;ti++){workgroupBarrier();if(l==0u){let tk=wo[ti];wtx=tk.x;wty=tk.y;wh=0u;wx=0u;atomicStore(&wnh,0u);}let ii=workgroupUniformLoad(&wtx);let ty=workgroupUniformLoad(&wty);if((ty&0x40000000u)!=0u){let n=ins[ii];for(var k=l;k<n.d.y;k+=64u){tC(ii,n.d.x+k,false,true);}flW(l,true);}else{if(l==0u){ws[0]=ty&0x3fffffffu;wh=1u;}tB(ii,false,true,l);}}fS(l);}@compute @workgroup_size(1)fn cs_clamp_clod(){let oc=min(atomicLoad(&da.oc),uc.ex.y);da.pad0=(oc+63u)>>6u;da.p1=1u;if(da.pad0>65535u){da.p1=(da.pad0+65534u)/65535u;da.pad0=65535u;}da.p2=1u;let r1=atomicLoad(&da.ic);let c1=min(r1,uc.cnt.z);atomicStore(&da.ic,c1);let r2=atomicLoad(&da.ic2);let c2=min(r2,uc.cnt.z-c1);atomicStore(&da.ic2,c2);let ov=(r1-c1)+(r2-c2);if(ov>0u){atomicAdd(&da.st[10],ov);}}`;

export const MESHLET_OBJECT_CULL_WGSL = /* @__PURE__ */ (() => `${CULL_HDR}struct DC{x:u32,y:u32,z:u32,tt:atomic<u32>};@group(0)@binding(1)var<storage,read>ins:array<MI>;@group(0)@binding(2)var<storage,read>ais:array<AI>;@group(0)@binding(3)var<storage,read_write>wq:array<vec4u>;@group(0)@binding(4)var<storage,read_write>cd:DC;@group(0)@binding(5)var<storage,read_write>da:MIS;@group(0)@binding(6)var hz:texture_2d<f32>;${HIZ_TEST_WGSL}@compute @workgroup_size(1)fn cs_reset_meshlets(){atomicStore(&da.vc,max(uc.ex.x,3u));atomicStore(&da.ic,0u);da.fv=0u;da.fi=0u;cd.x=0u;cd.y=1u;cd.z=1u;atomicStore(&cd.tt,0u);if(G4_STATS){for(var k=0u;k<12u;k++){atomicStore(&da.st[k],0u);}}}@compute @workgroup_size(64)fn cs_cull_objects(@builtin(global_invocation_id)id:vec3u,@builtin(num_workgroups)nwg:vec3u){let ii=id.y*(nwg.x*64u)+id.x;if(ii>=uc.cnt.y){return;}let i=ins[ii];let am=ais[i.w.w];let bS=i.p.x;let fl=uc.cnt.w;let isO=(fl&256u)!=0u;let isSh=(fl&512u)!=0u;let wC=xP(i,am.b.xyz);let wR=am.b.w*bS;if(mF(wC,wR)){if(G4_STATS){atomicAdd(&da.st[1],am.i.y);}return;}let ds=length(wC-uc.cam.xyz);let ps=uc.cam.w;let pxR=select((wR/max(ds,0.05))*ps,wR*ps,isO);if(!isSh&&((uc.cp.y>0.0&&ds-wR>uc.cp.y)||((fl&1u)!=0u&&pxR<0.45))){if(G4_STATS){atomicAdd(&da.st[1],am.i.y);}return;}if(isHiZOccluded(wC,wR)){if(G4_STATS){atomicAdd(&da.st[8],am.i.y);}return;}let cn=am.i.y;let qc=uc.ex.y;let nT=(cn+63u)>>6u;let bs=atomicAdd(&cd.tt,nT);let gs=am.i.z;for(var t=0u;t<nT;t++){let sl=bs+t;if(sl<qc){wq[sl]=vec4u(ii,gs+t*64u,min(64u,cn-t*64u),0u);}else if(G4_STATS){atomicAdd(&da.st[9],1u);}}}@compute @workgroup_size(1)fn cs_prep_dispatch(){let tot=min(atomicLoad(&cd.tt),uc.ex.y);cd.z=1u;if(tot<=65535u){cd.x=tot;cd.y=1u;}else{cd.x=65535u;cd.y=(tot+65534u)/65535u;}}`)();

export const MESHLET_CULL_WGSL = /* @__PURE__ */ (() => `${CULL_HDR}fn mXDir(i:MI,v:vec3f)->vec3f{return mN(vec3f(dot(i.m0.xyz,v),dot(i.m1.xyz,v),dot(i.m2.xyz,v)),vec3f(0.0,1.0,0.0));}struct DRO{x:u32,y:u32,z:u32,tt:u32};@group(0)@binding(1)var<storage,read>ms:array<MD>;@group(0)@binding(2)var<storage,read>ins:array<MI>;@group(0)@binding(3)var<storage,read>wq:array<vec4u>;@group(0)@binding(4)var<storage,read>cd:DRO;@group(0)@binding(5)var<storage,read_write>vl:array<vec2u>;@group(0)@binding(6)var<storage,read_write>da:MIS;@group(0)@binding(7)var hz:texture_2d<f32>;${HIZ_TEST_WGSL}var<workgroup>wgC:atomic<u32>;var<workgroup>wgB:u32;var<workgroup>wgV:array<vec2u,64>;@compute @workgroup_size(64)fn cs_cull_meshlets(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lid:vec3u,@builtin(num_workgroups)nwg:vec3u){if(lid.x==0u){atomicStore(&wgC,0u);}workgroupBarrier();let ti=wid.y*nwg.x+wid.x;if(ti<min(cd.tt,uc.ex.y)){let tl=wq[ti];if(lid.x<tl.z){let ii=tl.x;let mi=tl.y+lid.x;let i=ins[ii];let m=ms[mi];let bS=i.p.x;let fl=uc.cnt.w;let isO=(fl&256u)!=0u;let isSh=(fl&512u)!=0u;let es=bS*i.p.y*exp2(-i.p.z);let wC=xP(i,m.b.xyz);let wR=m.b.w*bS;var keep=(m.packed>>24u)==0u;let ld=(m.packed>>16u)&0xffu;if(keep){if((fl&8u)!=0u){keep=(ld==((fl>>4u)&15u));}else if((fl&4u)!=0u){keep=(mPE(m.er.x,wC,-wR,es,isO)<=uc.cp.x&&mPE(m.er.y,xP(i,m.pb.xyz),-m.pb.w*bS,es,isO)>uc.cp.x);}else{keep=(ld==0u);}}if(keep&&mF(wC,wR)){keep=false;}let toC=wC-uc.cam.xyz;let ds=length(toC);if(keep&&!isSh&&uc.cp.y>0.0&&ds-wR>uc.cp.y){keep=false;}if(keep&&(fl&2u)!=0u&&(i.w.z&1u)==0u&&m.cn.w<1.5&&dot(toC,mXDir(i,m.cn.xyz))>m.cn.w*ds+wR){keep=false;}if(keep&&isHiZOccluded(wC,wR)){keep=false;}if(keep){let ls=atomicAdd(&wgC,1u);wgV[ls]=vec2u(ii,mi);}}}workgroupBarrier();let cnt=atomicLoad(&wgC);if(lid.x==0u&&cnt>0u){wgB=atomicAdd(&da.ic,cnt);}workgroupBarrier();if(lid.x<cnt){let sl=wgB+lid.x;if(sl<uc.cnt.z){vl[sl]=wgV[lid.x];}}}@compute @workgroup_size(1)fn cs_clamp_draw(){let c=atomicLoad(&da.ic);if(c>uc.cnt.z){atomicStore(&da.ic,uc.cnt.z);}}`)();

const QPOS = `qb.xyz+vec3f(f32(w0&0xffffu),f32(w0>>16u),f32(w1&0xffffu))*(qb.w*(1.0/65535.0))`;
const QPULL_TYPES = `struct QP{g:vec4u,r:vec4f};struct QV{p:vec3f,n:vec3f,u:vec2f,a:vec4f};`;
const QPULL_POS_FN = `fn qPullPos(qOff:u32,gv:u32,qb:vec4f)->vec3f{let o=qOff+gv*4u;let w0=gs[o];let w1=gs[o+1u];return ${QPOS};}`;
const QPULL_FN = `fn qPV(qOff:u32,gv:u32,qb:vec4f)->QV{let o=qOff+gv*4u;let w0=gs[o];let w1=gs[o+1u];let w2=gs[o+2u];let w3=gs[o+3u];let ex=unpack4x8unorm(w1);return QV(${QPOS},oD(w2),unpack2x16float(w3),vec4f(ex.z,ex.w,0.0,1.0));}`;
const QPULL_PRE = `@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;${gB(1, ['var<uniform>up:QP', 'var<storage,read>vc:array<vec2u>', 'var<storage,read>md:array<MD>', 'var<storage,read>gs:array<u32>', 'var<storage,read>mi:array<MI>', 'var<storage,read>ais:array<AI>'])}`;
const QPULL_STEP = `let v=vc[up.g.w+ii];let n=mi[v.x];let m=md[v.y];let tc=(m.packed>>8u)&0xffu;let tri=vi/3u;if(tri>=tc){return`;
const QPULL_LANE = `let lane=vi-tri*3u;let wL=select(lane,select(lane,3u-lane,lane!=0u),(n.w.z&32u)!=0u);`;
const QPULL_IDX = `${QPULL_LANE}let gv=gs[up.g.y+m.vo+extractBits(gs[up.g.z+m.to+tri],wL*8u,8u)];`;
const QPULL_POS = `${QPULL_IDX}let qp=qPullPos(up.g.x,gv,ais[n.w.w].qb);`;
const QPULL_VERT = `${QPULL_IDX}let qv=qPV(up.g.x,gv,ais[n.w.w].qb);`;

export const MESHLET_SHADOW_WGSL = `${SKY_STRUCTS}${SHARED_WGSL}${QPULL_TYPES}${QPULL_PRE}${QPULL_POS_FN}@group(0)@binding(4)var<uniform>u_cascade:vec4u;@vertex fn vs_meshlet_shadow(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{${QPULL_STEP} vec4f(0.0,0.0,2.0,1.0);}${QPULL_POS}let wp=xP(n,qp);var s=u_frame.shadowViewProj0;if(u_cascade.x==1u){s=u_frame.shadowViewProj1;}else if(u_cascade.x==2u){s=u_frame.shadowViewProj2;}else if(u_cascade.x>=3u){s=u_frame.shadowViewProj3;}return s*vec4f(wp,1.0);}`;

export const MESHLET_PICK_WGSL = `${SKY_STRUCTS}${SHARED_WGSL}${QPULL_TYPES}${QPULL_PRE}${QPULL_POS_FN}struct MPO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32};@vertex fn vs_meshlet_pick(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MPO{var o:MPO;${QPULL_STEP} MPO(vec4f(0.0,0.0,2.0,1.0),0u);}${QPULL_POS}o.clip=u_frame.viewProj*vec4f(xP(n,qp),1.0);o.pid=n.d.w;return o;}@fragment fn fs_meshlet_pick(i:MPO)->@location(0)vec4u{return vec4u(i.pid,0u,0u,1u);}`;

export const MESHLET_VIEW_UNPACK_WGSL = `${SHARED_WGSL}struct G4MeshletVert{valid:bool,worldPos:vec3f,worldNorm:vec3f,localPos:vec3f,localNorm:vec3f,uv:vec2f,attr:vec4f,materialIndex:u32,pickId:u32,clusterId:u32,lodLevel:u32,instanceIndex:u32};${gB(1, ['visibleBuf:array<vec2u>', 'descriptorsBuf:array<MD>', 'instanceBuf:array<MI>', 'quantVertsBuf:array<u32>', 'meshletVertsBuf:array<u32>', 'meshletTrisBuf:array<u32>', 'assetInfoBuf:array<AI>'].map((d) => `var<storage,read>${d}`))}fn g4UnpackMeshletVertex(vi:u32,ii:u32)->G4MeshletVert{let v=visibleBuf[ii];let n=instanceBuf[v.x];let m=descriptorsBuf[v.y];let tc=(m.packed>>8u)&0xffu;let tri=vi/3u;if(tri>=tc){return G4MeshletVert();}${QPULL_LANE}let gv=meshletVertsBuf[m.vo+extractBits(meshletTrisBuf[m.to+tri],wL*8u,8u)];let o=gv*4u;let w0=quantVertsBuf[o];let w1=quantVertsBuf[o+1u];let w2=quantVertsBuf[o+2u];let w3=quantVertsBuf[o+3u];let qb=assetInfoBuf[n.w.w].qb;let lp=${QPOS};let ln=oD(w2);let ex=unpack4x8unorm(w1);return G4MeshletVert(true,xP(n,lp),xN(n,ln),lp,ln,unpack2x16float(w3),vec4f(ex.z,ex.w,0.0,1.0),n.d.z,n.d.w,m.ci,(m.packed>>16u)&0xffu,v.x);}`;

const MESHLET_VIZ = `let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let vz=u32(round(up.r.x));if(vz!=0u){let Nv=select(Ng0,-Ng0,!ff);let Vv=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));var c=mC(i.mdata.z);if(vz==2u){var pal=array<u32,8>(0x38bd08u,0xeb8f05u,0x0570f2u,0x940dd1u,0x0dd6f5u,0xf22e8cu,0x3838f2u,0xebebebu);c=unpack4x8unorm(pal[min(i.mdata.w,7u)]).rgb*(0.9+0.2*f32(mP(i.mdata.z)&255u)/255.0);}return vec4f(c*(0.28+0.72*max(dot(Nv,sd),0.0)+0.22*(Nv.y*0.5+0.5))*(0.46+0.54*clamp(i.attr.y,0.08,1.0))+c*(pow(1.0-max(dot(Nv,Vv),0.0),3.0)*0.16),select(1.0,30.0,u_frame.postParams.x>0.001));}var m:MaterialGpu;if(up.r.y>0.5){let mN=select(max(arrayLength(&meshletMaterials),1u),u32(round(up.r.w)),up.r.w>0.5);m=meshletMaterials[min(i.mdata.x,mN-1u)];}else{m=materials[min(i.mdata.x,max(arrayLength(&materials),1u)-1u)];}let Ng=select(Ng0,-Ng0,!ff&&(u32(round(max(m.windFlags.z,0.0)))&1u)!=0u);`;

const MESHLET_TEX_FNS = [
  ['A', 'A', 'Albedo', 'albedo', ''],
  ['Nrm', 'N', 'Normal', 'normal', 'if((mf&64u)!=0u){return vec4f(0.5,0.5,1.0,1.0);}'],
  ['O', 'O', 'Orm', 'orm', 'if((mf&128u)!=0u){return vec4f(1.0);}'],
].map(([fn, o, up, lo, guard]) => `fn m${fn}(uv:vec2f,l:u32,gx:vec2f,gy:vec2f,mf:u32)->vec4f{${guard}if(up.r.z>0.5){return textureSampleGrad(o${o},texSampler,uv,l,gx,gy);}if((mf&16u)!=0u){return textureSampleGrad(ext${up}Tex,texSampler,uv,l,gx,gy);}return textureSampleGrad(${lo}Tex,texSampler,uv,l,gx,gy);}`).join('');

const MESHLET_RENDER_PRE = `${PBR_SHADING_CORE_WGSL}${SHARED_WGSL}${QPULL_TYPES}${gB(1, ['var<uniform>up:QP', 'var<storage,read>gs:array<u32>', 'var<storage,read>md:array<MD>', 'var<storage,read>vc:array<vec2u>', 'var<storage,read>mi:array<MI>', 'var<storage,read>ais:array<AI>', 'var<storage,read>meshletMaterials:array<MaterialGpu>', 'var oA:texture_2d_array<f32>', 'var oN:texture_2d_array<f32>', 'var oO:texture_2d_array<f32>'])}${QPULL_FN}struct MO{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)mdata:vec4u,@location(6)@interpolate(flat)ip:vec4u};@vertex fn vs_meshlet(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MO{var o:MO;${QPULL_STEP} MO(vec4f(0.0,0.0,2.0,1.0),vec3f(),vec3f(0.0,1.0,0.0),vec2f(),vec4f(),vec3f(),vec4u(),vec4u());}${QPULL_VERT}let lr=qv.p-qv.n*dot(qv.p,qv.n);let wp=xP(n,qv.p);o.clip=u_frame.viewProj*vec4f(wp,1.0);o.worldPos=wp;o.worldNorm=xN(n,qv.n);o.uv=qv.u;o.attr=qv.a;o.worldRad=vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr));o.mdata=vec4u(n.d.z,n.d.w,m.ci,(m.packed>>16u)&0xffu);o.ip=vec4u(n.w.x,n.w.y,n.w.z,v.x);return o;}fn mP(v:u32)->u32{let s=v*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;return(w>>22u)^w;}fn mC(id:u32)->vec3f{let h=mP(id*2654435761u+1013904223u);let p=abs(fract(vec3f(f32(h&1023u)/1024.0)+vec3f(5.0,3.0,1.0)/6.0)*6.0-3.0);let c=(0.62+0.34*f32((h>>18u)&255u)/255.0)*mix(vec3f(1.0),clamp(p-1.0,vec3f(),vec3f(1.0)),0.58+0.34*f32((h>>10u)&255u)/255.0);return c*c;}fn mUD(d:vec2f,us:f32,mid:u32)->vec2f{if(up.r.y>0.5){return d*us;}return matUvD(d,us,mid);}fn mU(uv:vec2f,us:f32,mid:u32,gx:vec2f,gy:vec2f)->vec2f{if(up.r.y>0.5){return uv*us;}return matUv(uv,us,mid,max(max(abs(gx.x),abs(gx.y)),max(abs(gy.x),abs(gy.y))));}fn mT(Ng:vec3f,dx:vec3f,dy:vec3f,gx:vec2f,gy:vec2f,tn:vec3f)->vec3f{return safeNormalize(cotF(Ng,dx,dy,gx,gy)*vec3f(tn.xy,max(tn.z,0.05)),Ng);}${MESHLET_TEX_FNS}`;

const HOLES = 'if(m.optics.w>0.001&&ta.a<m.optics.w){discard;}';
const MESHLET_FS_ENTRIES = `@fragment fn fs_meshlet(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalMeshletShade(i,ff);}@fragment fn fs_meshlet_direct(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{let c=evalMeshletShade(i,ff);return vec4f(directTm(c.rgb,i.clip.xy,u_frame.viewport.zw,u_frame.renderParams.x,u_frame.renderParams.w,(u_frame.modeParams.w>>24u)&3u),1.0);}`;
const MESHLET_TRI_AXES = [
  ['x', 'zy', 'tX.z,tX.y,tX.x'],
  ['y', 'xz', 'tY.x,tY.z,tY.y'],
  ['z', 'xy', 'tZ.xy,tZ.z'],
].map(([ax, sw, re]) => `if(bw.${ax}>0.015){tra+=mA(tp.${sw},lu,px.${sw},py.${sw},mf)*bw.${ax};tro+=mO(tp.${sw},lu,px.${sw},py.${sw},mf)*bw.${ax};let n${ax}=recN(mNrm(tp.${sw},lu,px.${sw},py.${sw},mf).xy);let t${ax.toUpperCase()}=vec3f(n${ax}.xy*ns+Ng.${sw},abs(n${ax}.z)*Ng.${ax});tnS+=vec3f(${re})*bw.${ax};}`).join('');
export const MESHLET_RENDER_WGSL = `${MESHLET_RENDER_PRE}fn evalMeshletShade(i:MO,ff:bool)->vec4f{${MESHLET_VIZ}let ifl=i.ip.z;let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;let us=max(m.texMapping.y,0.001);let li=i32(round(m.texMapping.x));let ht=G4_PICTURES&&((ifl&16u)==0u)&&li>=0;let lu=u32(max(li,0));let tw=clamp(m.texMapping.z,0.0,1.0);let ns=m.texMapping.w;var ta=vec4f(1.0);var to=vec4f(1.0,1.0,1.0,0.5);var N=Ng;var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if(ht){let gx=mUD(ux,us,i.mdata.x);let gy=mUD(uy,us,i.mdata.x);let uv=mU(i.uv,us,i.mdata.x,gx,gy);if(!G4_TRIPLANAR||tw<0.01){ta=mA(uv,lu,gx,gy,mf);let tn=recN(mNrm(uv,lu,gx,gy,mf).xy);to=mO(uv,lu,gx,gy,mf);N=mT(Ng,dx,dy,gx,gy,vec3f(tn.xy*ns,tn.z));}else{let w0=pow(abs(Ng),vec3f(6.0));let bw=w0/max(w0.x+w0.y+w0.z,1e-5);let tp=(i.worldPos+u_frame.rteOrigin.xyz)*us;let px=dx*us;let py=dy*us;var tra=vec4f();var tro=vec4f();var tnS=vec3f();${MESHLET_TRI_AXES}let trN=safeNormalize(tnS,Ng);if(tw>0.99){ta=tra;to=tro;N=trN;}else{let ua=mA(uv,lu,gx,gy,mf);let uo=mO(uv,lu,gx,gy,mf);let un=recN(mNrm(uv,lu,gx,gy,mf).xy);ta=mix(ua,tra,tw);to=mix(uo,tro,tw);N=safeNormalize(mix(mT(Ng,dx,dy,gx,gy,vec3f(un.xy*ns,un.z)),trN,tw),Ng);}}if(G4_COAT&&(mf&4194304u)!=0u){g4_cc=vec4f(mT(Ng,dx,dy,gx,gy,recN(mNrm(uv,lu+1u,gx,gy,mf).xy)),0.0);}if((mf&2u)!=0u){em*=mA(uv,lu+1u,gx,gy,mf).rgb;}if(G4_KHR_EXT&&up.r.y<=0.5){let kb=i.mdata.x*16u;if(kb+15u<arrayLength(&matExt)){let kf=u32(round(max(matExt[kb+15u].x,0.0)));let shO=kf&3u;let irO=(kf>>2u)&3u;let uExt=(mf&16u)!=0u;if(shO>0u&&lu+shO<select(textureNumLayers(albedoTex),textureNumLayers(extAlbedoTex),uExt)){let s0=mA(uv,lu+shO,gx,gy,mf);g4_shMap=vec4f(select(vec3f(1.0),s0.rgb,(kf&16u)!=0u),select(1.0,s0.a,(kf&32u)!=0u));}if(irO>0u&&lu+irO<select(textureNumLayers(ormTex),textureNumLayers(extOrmTex),uExt)){let o0=mO(uv,lu+irO,gx,gy,mf&~128u);g4_irMap=vec2f(select(1.0,o0.r,(kf&64u)!=0u),select(1.0,o0.g,(kf&128u)!=0u));}}}}${HOLES}let xF=u32(round(max(m.windFlags.z,0.0)));let dnx=dpdx(N);let dny=dpdy(N);let gAa=select(clamp(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.0,0.18),0.0,(xF&16u)!=0u);let icr=unpack4x8unorm(i.ip.x);let imt=unpack4x8unorm(i.ip.y);var al=select(m.baseColorRough.rgb,icr.rgb,(ifl&2u)!=0u)*ta.rgb;let rB=select(m.baseColorRough.w,icr.a,(ifl&4u)!=0u);let mB=select(m.metalClearcoat.x,imt.x,(ifl&8u)!=0u);var rg=clamp(rB*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);var mt=clamp(mB*select(select(1.0,mix(0.88,1.06,to.b),ht&&mB>0.5),to.b,ex&&ht),0.0,1.0);let cv=clamp(i.attr.y,0.05,1.0);let ew=clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x;if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));let cr0=clamp(m.metalClearcoat.z,0.02,0.95);return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,al,sqrt(clamp(rg*rg+gAa,0.0009,0.9604)),mt,m.metalClearcoat.y,sqrt(clamp(cr0*cr0+gAa,0.0004,0.9025)),ao,em);}${MESHLET_FS_ENTRIES}`;

// ============================================================================
// GPU Runtime (`attachMeshletRuntime`): Multi-Slab Pools + Single-Dispatch WG BVH
// + 2-Pass Hi-Z + Lazy Desktop VisBuffer / Mobile TBDR 1x Forward + Streaming Hook
// ============================================================================

const VIZ_MODES = ['beauty', 'clusters', 'lod'];
const ATTACH_SETTINGS = /* @__PURE__ */ (() => ({
  ...CUT_SETTINGS,
  ...Object.fromEntries('id assets instances materials useSceneMaterials castShadow occlusionCulling doubleSided visBuffer preferVisBuffer enableStats streamer dagStreamer swRaster selectionOnly'.split(' ').map((k) => [k, ANYTHING])),
  maxVisibleClusters: numberFrom(1), visBufferMinClusters: numberFrom(0), maxSlabBytes: numberFrom(4096),
  hiZMinClusters: numberFrom(0), bvhMinClusters: numberFrom(0),
  vizMode: [(v) => VIZ_MODES.includes(v) || VIZ_MODES[v] !== undefined, `one of ${VIZ_MODES.join(', ')}`, VIZ_MODES],
}))();

let _nextMeshletRuntimeId = 1;

function sharedField(looks, id) {
  let first = null, k0 = '';
  for (const m of looks) {
    const g = m.fieldGraph;
    const k = g?.wgsl ? `${g.wgsl}\0${m.normalSpace ?? g.normalSpace ?? ''}\0${m.heightUnits ?? g.heightUnits ?? ''}\0${m.clearcoatIor ?? 1.5}` : '';
    if (!first) { first = m; k0 = k; } else if (k !== k0) {
      warnOnce(`Meshlet "${id}": mixed defineMaterial() drawn plain.`);
      return null;
    }
  }
  return k0 ? first : null;
}

export function attachMeshletRuntime(renderer, assetOrOpts = {}, maybeOpts = null) {
  const asList = (a) => (Array.isArray(a) ? a : a ? [a] : []);
  const opts = readOptions(
    maybeOpts ? { ...maybeOpts, assets: assetOrOpts } : Array.isArray(assetOrOpts) || assetOrOpts?.isClodDag || assetOrOpts?.vertexData ? { assets: assetOrOpts } : assetOrOpts,
    ATTACH_SETTINGS,
    'attachMeshletRuntime',
    { asset: 'assets' },
  );
  const assets = asList(opts.assets);
  if (!assets.length) throw new Error('attachMeshletRuntime requires opts.assets.');

  const id = String(opts.id ?? `meshlet_${_nextMeshletRuntimeId++}`), pfx = `attachMeshletRuntime("${id}"): `;
  const cullId = `${id}-cull`, drawId = `${id}-draw`, pass2Id = `${id}-pass2`, shadowId = `${id}_shadow`, pickId = `${id}_pick`;
  const multiSlab = packMultiSlabAssets(assets, { maxSlabBytes: opts.maxSlabBytes });
  if (multiSlab.slabs.length > 1) warnOnce(`${pfx}${multiSlab.slabs.length} geometry slabs (>1); drawing slab 0 (slab>=1 culled until v1.2+).`);
  const own = opts.materials?.length
    ? opts.materials.map((source, i) => ({ source, look: normalizeMaterial(source), label: String(source.id ?? source.name ?? `${id}[${i}]`), textures: null, oldTextures: null, images: null }))
    : null;
  const useSceneMaterials = opts.useSceneMaterials ?? !own;
  const pack = (list) => packInstancesBatch(assets, multiSlab.starts, list, !useSceneMaterials, id);
  let batch = pack(opts.instances);

  const hiZThreshold = opts.hiZMinClusters ?? DEFAULT_HIZ_MIN_CLUSTERS;
  const bvhThreshold = opts.bvhMinClusters ?? DEFAULT_BVH_MIN_CLUSTERS;
  const selectionOnly = Boolean(opts.selectionOnly);
  const defaultOccl = selectionOnly ? false : (opts.occlusionCulling !== undefined ? Boolean(opts.occlusionCulling) : (batch.totalWork > hiZThreshold));
  const state = {
    vizMode: 0,
    errorThresholdPx: opts.errorThresholdPx ?? 1.5,
    enableConeCull: opts.enableConeCull !== false,
    enableFrustumCull: opts.enableFrustumCull !== false,
    enableLodCut: opts.enableLodCut !== false,
    forcedLod: opts.forcedLod != null ? (opts.forcedLod | 0) : -1,
    maxDrawDist: opts.maxDrawDist ?? 0,
    castShadow: selectionOnly ? false : opts.castShadow !== false,
    occlusionCulling: defaultOccl,
    useSceneMaterials,
    enableStats: Boolean(opts.enableStats),
    selectionOnly,
    slabCount: multiSlab.slabCount,
    visBufferActive: false,
    renderPath: selectionOnly ? 'selection-only' : 'forward-1x',
  };
  const set = (key, value, where) => {
    const good = readOptions({ [key]: value }, ATTACH_SETTINGS, where)[key];
    if (good !== undefined) state[key] = key === 'vizMode' && typeof good === 'string' ? VIZ_MODES.indexOf(good) : good;
    return state[key];
  };
  set('vizMode', opts.vizMode, 'attachMeshletRuntime');

  let prevBatchBuf = new Uint8Array(batch.buf).slice();
  const rteOrigin = new Float64Array(3);
  let disposed = false, attached = false, reading = false, depthAsked = false, shadowDirty = true, runShadowCull = true, drawPassRegistered = false, visPending = false;
  let cullMode = 'back', holes = false, field = null, drawnUniforms = null, lookPending = false, traits = 0, runHiZ = false, pass2Pending = false, skipMainCull = false, device = null, queue = null;
  let depthTest = true, depthWrite = true, colorWrite = true, depthBias = 0, depthBiasSlopeScale = 0, stencil = null, stencilKey = '', hasLightmap = false, ownHasLm = false, visEligible = true, lastDdgiWgsl = '';
  let batchVer = 1, lastCullKey = '', steadyCullHits = 0, lastPullKey = '';
  let g = {}, textures = null, texturesProm = null, texturesDirty = false, ownMatData = null, lastStats = null;
  let visController = null, vShared = null, vLayout = null, vLayoutDev = null;
  const views = new Set();
  const streamer = opts.streamer ?? null;
  const dagOpt = opts.dagStreamer ?? (typeof streamer?.encodeResetFeedback === 'function' ? streamer : null);
  if (streamer || dagOpt) warnOnce(`${pfx}static slabs used.`);
  let dagStreamer = typeof dagOpt?.beginFrame === 'function' ? dagOpt : null;
  let ownsDagStreamer = false, dagStreamerProm = null;
  const mkPair = (n) => { const f = new Float32Array(n); return [f, new Uint32Array(f.buffer)]; };
  const [cullF32, cullU32] = mkPair(60), [scratchF32, scratchU32] = mkPair(60), [pullF32, pullU32] = mkPair(8);

  const supported = typeof renderer?.addComputePass === 'function' && (renderer.backend ?? 'webgpu') === 'webgpu' && typeof GPUShaderStage !== 'undefined';
  if (renderer && !supported) warnOnce(`${pfx}needs WebGPU (got ${renderer.backend ?? 'unknown'}).`);
  const core = supported ? renderer.renderer ?? renderer : null, host = core ?? renderer;
  const BU = typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage : {}, SS = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage : {};

  const useBvhTraversal = () => batch.totalWork > bvhThreshold && multiSlab.bvhNodeCount > 0 && !(batch.count === 1 && multiSlab.bvhNodeCount > GIANT_SINGLE_INSTANCE_BVH_THRESHOLD);
  const useTwoPassHiZ = () => state.occlusionCulling && (opts.occlusionCulling === true || batch.totalWork > hiZThreshold);

  const bufferLimit = () => Math.min(device.limits?.maxStorageBufferBindingSize ?? DEFAULT_MAX_SLAB_BYTES, device.limits?.maxBufferSize ?? 268435456);
  const makeBuffer = (size, usage, data) => {
    if (size > bufferLimit()) throw new Error(`${pfx}buffer (${size}B) exceeds limit ${bufferLimit()}B`);
    const b = device.createBuffer({ size: Math.max(16, size), usage });
    if (data?.byteLength) queue.writeBuffer(b, 0, data);
    return b;
  };
  const S = BU.STORAGE, CD = BU.COPY_DST, CS = BU.COPY_SRC;
  const mb = (d, u = S | CD) => makeBuffer(d.byteLength, u, d);
  const computePipeline = (layout, module, entryPoint, constants = null) => device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module, entryPoint, ...(constants ? { constants } : {}) },
  });
  const group = (layout, buffers, views = []) => device.createBindGroup({
    layout,
    entries: [...buffers.map((b) => (b.buffer ? b : { buffer: b })), ...views].map((resource, binding) => ({ binding, resource })),
  });
  const bindings = (visibility, kinds) => [...kinds].map((k, binding) => ({
    binding,
    visibility: Array.isArray(visibility) ? visibility[binding] : visibility,
    buffer: { type: { u: 'uniform', s: 'storage', r: 'read-only-storage' }[k] },
  }));

  const warnRt = (code, e) => {
    const m = `${pfx}${code}: ${e?.message ?? e}`;
    if (host?.opts?.onWarning) host.opts.onWarning({ code, message: m, error: e }); else warnOnce(m);
    return null;
  };
  const mkCounts = (flags, maxV = g.visible.size >>> 3) => [batch.totalWork, batch.count, maxV, flags, multiSlab.maxTris * 3, g.occluded.size >>> 3, 0, 0];
  const cullFlags = (isO, fLod = state.forcedLod, extra = 0) => ((state.enableLodCut && fLod < 0 ? 4 : 8 | ((Math.max(0, fLod) & 15) << 4)) | (isO ? 256 : 0) | (streamer ? 1024 : 0) | (state.enableFrustumCull ? 1 : 0) | (state.enableConeCull && cullMode === 'back' && !isO ? 2 : 0) | extra);
  const runCull = (pass, bg) => {
    const useBvh = useBvhTraversal(), [bvhG, dirG] = cullGrids();
    for (const [pipe, ...sz] of [[g.pipes.bvhReset, 1, 1, 1], ...(batch.count ? [useBvh ? [g.pipes.bvhPass1, ...bvhG] : [g.pipes.direct, ...dirG], [g.pipes.bvhClamp, 1, 1, 1]] : [])]) {
      pass.setPipeline?.(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(...sz);
    }
  };
  const cullGrids = () => [
    batch.count <= 65535 ? [batch.count, 1, 1] : [65535, Math.ceil(batch.count / 65535), 1],
    [Math.min(65535, Math.max(1, Math.ceil(batch.totalWork / 64))), 1, 1],
  ];
  const changed = (value) => { core?.opts?.onNeedsFrame?.(); return value; };
  const markShadowDirty = () => { shadowDirty = true; host?.invalidateSunShadow?.(); };
  const askDepth = (on) => { if (on !== depthAsked) { depthAsked = on; renderer.requestDepthResolve(on); } };

  const applyRteToBatch = (b, o) => {
    const f = b.f32, p = b.pos64;
    for (let i = 0; i < b.count; i++) for (let k = 0; k < 3; k++) f[i * 24 + k * 4 + 3] = p[i * 3 + k] - o[k];
  };
  const setRteOrigin = (ox = 0, oy = 0, oz = 0) => {
    const n = [Number(ox) || 0, Number(oy) || 0, Number(oz) || 0];
    if (n[0] === rteOrigin[0] && n[1] === rteOrigin[1] && n[2] === rteOrigin[2]) return false;
    const d = n.map((v, k) => v - rteOrigin[k]);
    rteOrigin.set(n);
    if (prevBatchBuf.byteLength === batch.buf.byteLength) {
      const pf = new Float32Array(prevBatchBuf.buffer, prevBatchBuf.byteOffset, batch.count * 24);
      for (let i = 0; i < batch.count; i++) for (let k = 0; k < 3; k++) pf[i * 24 + k * 4 + 3] -= d[k];
    }
    applyRteToBatch(batch, rteOrigin);
    batchVer++; lastCullKey = ''; steadyCullHits = 0; markShadowDirty();
    if (attached && g.instances) uploadInstances();
    return true;
  };
  const uploadInstances = () => {
    if (batch.count) {
      queue.writeBuffer(g.instances, 0, batch.buf);
      if (g.dynSlab) {
        queue.writeBuffer(g.dynSlab, 0, batch.buf);
        queue.writeBuffer(g.dynSlab, g.dynB[0], prevBatchBuf.byteLength === batch.buf.byteLength ? prevBatchBuf : batch.buf);
        prevBatchBuf = new Uint8Array(batch.buf).slice();
      }
    }
  };

  const fitBuffers = () => {
    const limit = bufferLimit();
    const visible = selectionOnly ? 16 : 8 * clamp(batch.maxVisibleClusters, 256, Math.max(256, Math.min(opts.maxVisibleClusters ?? MAX_VISIBLE_CLUSTERS, Math.floor(limit / 8))));
    const prevVisBytes = selectionOnly ? 16 : Math.max(256, Math.ceil(Math.max(256, batch.count * 1024) / 32) * 4);
    const fit = (name, size, usage) => { if (g[name]?.size >= size) return; g[name]?.destroy(); g[name] = makeBuffer(size, usage); g.groups = null; };
    const instBytes = Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES), infoOff = instBytes * 2, matOff = infoOff + multiSlab.assetInfo.byteLength;
    fit('instances', instBytes, S | CD); fit('visible', visible, S); fit('occluded', visible, S); fit('prevVis', prevVisBytes, S | CD);
    if (!selectionOnly) {
      g.dynB = [instBytes, infoOff, matOff];
      fit('dynSlab', matOff + Math.max((own?.length ?? 1) * 160, ownMatData?.byteLength ?? 0), S | CD);
      queue.writeBuffer(g.dynSlab, infoOff, multiSlab.assetInfo);
      if (ownMatData) queue.writeBuffer(g.dynSlab, matOff, ownMatData);
    }
    const shCap = Math.max(2, Math.min(4, host?.getSunCascades?.() ?? 2));
    if (state.castShadow) for (let k = 0; k < shCap; k++) { fit(`sv${k}`, visible, S); fit(`sd${k}`, 96, S | BU.INDIRECT | CD); }
    uploadInstances();
  };

  const mkBvhBg = (cull, vis, ind, hz) => group(g.bvhLayout, [cull, g.instances, g.info, g.bvh, g.clusters, vis, g.occluded, ind, g.prevVis], hz);
  const groups = () => {
    if (g.groups) return g.groups;
    const hiZ = [state.occlusionCulling && g.hiZ ? g.hiZ.view : g.noHiZ], own3 = textures?.views().main ?? core.pbrBaker, slab0 = g.geomSlabs[0];
    const mkPull = (lay, vis, cut) => group(lay, [{ buffer: g.pullCfg, offset: 0, size: 32 }, vis, g.clusters, slab0, g.instances, g.info, ...(cut ? [g.materials] : [])], cut ? [own3.albedoView] : []);
    const mkDraw = (off) => g.dL ? group(g.dL, [{ buffer: g.pullCfg, offset: off, size: 32 }, slab0, g.clusters, g.visible, g.instances, g.info, g.materials], [own3.albedoView, own3.normalView, own3.ormView]) : null;
    const cutBg = holes && Boolean(loadStatsMod.s.m);
    return (g.groups = {
      bvh: mkBvhBg({ buffer: g.cull, offset: 0, size: 240 }, g.visible, g.draw, hiZ),
      bvhPass2: mkBvhBg({ buffer: g.cull, offset: 256, size: 240 }, g.visible, g.draw, hiZ),
      draw: mkDraw(0), drawPass2: mkDraw(256), pick: mkPull(g.pL, g.visible, cutBg),
      shadows: g.sv0 ? [0, 1, 2, 3].filter((k) => g[`sv${k}`]).map((k) => {
        const visible = g[`sv${k}`], indirect = g[`sd${k}`];
        return { indirect, bvh: mkBvhBg({ buffer: g.sc, offset: k * 256, size: 240 }, visible, indirect, [g.noHiZ]), draw: mkPull(g.sL, visible, cutBg) };
      }) : [],
    });
  };

  const placeMaterials = () => {
    texturesDirty = false;
    if (textures?.place(own).replaced) g.groups = null;
    ownHasLm = own.some((m) => m.look.lightmapTexture != null);
    const data = new Float32Array(own.length * (ownHasLm ? 80 : 40));
    own.forEach((m, i) => {
      packMaterialGpu(m.look, data, i * 40, { images: m.images, customLayerMap: core.pbrBaker.customLayerMap });
      traits |= materialTraits(data, i * 40, Boolean(m.look.fieldGraph));
      if (ownHasLm) {
        const l = m.look, lmT = l.lightmapTexture, lmOff = m.images?.lightmapOffset ?? (lmT ? (l.emissiveTexture ? 2 : 1) : 0);
        if (lmOff > 0) {
          const lmO = l.lightmapUvOffset ?? lmT?.uvOffset, lmS = l.lightmapUvScale ?? lmT?.uvScale, lo = (own.length + i) * 40;
          data[lo] = lmOff;
          data[lo + 1] = Number(l.lightmapIntensity ?? 1) || 0;
          data[lo + 2] = (lmOff & 3) | ((l.lightmapTexCoord ?? lmT?.texCoord) === 0 ? 4 : 0) | (l.lightmapReplacesAmbient ? 8 : 0);
          data[lo + 3] = Number(l.lightmapUvRotation ?? lmT?.uvRotation) || 0;
          data[lo + 4] = lmO?.[0] || 0; data[lo + 5] = lmO?.[1] || 0;
          data[lo + 6] = (typeof lmS === 'number' ? lmS : lmS?.[0]) ?? 1;
          data[lo + 7] = (typeof lmS === 'number' ? lmS : lmS?.[1]) ?? 1;
          traits |= LIGHTMAP_BIT;
        }
      }
    });
    ownMatData = data;
    if (g.materials && g.materials.size < data.byteLength) { g.materials.destroy?.(); g.materials = makeBuffer(data.byteLength, S | CD); g.groups = null; }
    queue.writeBuffer(g.materials, 0, data);
    if (g.dynSlab && g.dynB) {
      if (g.dynSlab.size < g.dynB[2] + data.byteLength) fitBuffers();
      else queue.writeBuffer(g.dynSlab, g.dynB[2], data);
    }
  };

  const syncSceneMaterials = () => {
    const places = batch.usedMaterials.map((i) => {
      const found = core.sceneMaterial(i);
      if (!found && i > 0) warnOnce(`${pfx}no material ${i}.`);
      return found?.slot ?? 0;
    });
    if (batch.places?.every((p, i) => p === places[i])) return;
    batch.places = places;
    const slots = new Map(batch.usedMaterials.map((m, i) => [m, places[i]]));
    batch.materials.forEach((m, i) => { batch.u32[i * 24 + 18] = slots.get(m); });
    uploadInstances();
  };

  const ensureHiZ = (srcW, srcH, depth) => ensureHiZImpl(g, device, (_w, s, u, d) => makeBuffer(s, u, d), computePipeline, group, srcW, srcH, depth);

  const freeAll = () => {
    visPending = false;
    if (visController) {
      host?.unregisterVisBufferProvider?.(id);
      visController.destroy?.();
      visController = null;
      state.visBufferActive = false;
    }
    if (ownsDagStreamer && dagStreamer) {
      dagStreamer.dispose?.();
      dagStreamer = null;
      ownsDagStreamer = false;
    }
    dagStreamerProm = null;
    if (g.geomSlabs) for (const sb of g.geomSlabs) sb?.destroy?.();
    if (vShared) { for (let k = 0; k < 3; k++) vShared[k]?.destroy?.(); vShared = null; }
    for (const [k, made] of Object.entries(g)) {
      if (k !== 'geomSlabs') made?.destroy?.();
    }
    textures?.dispose();
    textures = null;
    texturesProm = null;
    ownMatData = null;
    g = {};
  };

  const createAll = (ctx) => {
    if (disposed) return { destroy() {} };
    device = ctx.device; queue = ctx.queue;
    const U = BU.UNIFORM | CD;
    g.bvhLayout = ctx.bindGroupLayout;
    g.clusters = mb(multiSlab.descriptors);
    g.bvh = mb(multiSlab.bvhLodData ?? multiSlab.bvhNodes);
    g.info = mb(multiSlab.assetInfo);
    if (!selectionOnly) {
      g.geomSlabs = multiSlab.slabs.map((slab) => mb(slab.geomSlab));
      g.draw = makeBuffer(96, BU.INDIRECT | S | CS);
      g.pass2Ind = makeBuffer(16, BU.INDIRECT | CD);
      g.readback = makeBuffer(96, BU.MAP_READ | CD);
      g.cull = makeBuffer(512, U); g.sc = makeBuffer(1024, U); g.pullCfg = makeBuffer(512, U);
    }
    g.nhT = device.createTexture({ size: [1, 1, 1], dimension: '2d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    queue.writeTexture({ texture: g.nhT }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1, 1]);
    g.noHiZ = g.nhT.createView();
    g.materials = makeBuffer((own?.length ?? 1) * 160, S | CD);
    batch.places = null;
    fitBuffers();
    if (own) {
      for (const m of own) m.textures = m.oldTextures = m.images = null;
      placeMaterials();
      const myDev = device;
      texturesProm = loadStatsMod().then((s) => s.loadOwnTexturesImpl(own, device, core, () => !disposed && device === myDev, (t) => (textures = t), placeMaterials, () => { texturesDirty = true; }, changed));
    }
    const statsConst = { G4_STATS: state.enableStats ? 1 : 0 }, bvhMod = device.createShaderModule({ code: MESHLET_BVH_CULL_WGSL });
    g.bvhMod = bvhMod;
    g.pipes = Object.fromEntries([['bvhReset', 'cs_reset_clod'], ['bvhPass1', 'cs_bvh_traverse_pass1'], ['direct', 'cs_cull_direct'], ['bvhPass2', 'cs_hiz_retest_pass2'], ['bvhClamp', 'cs_clamp_clod', 1]].map(([k, ep, noS]) => [k, computePipeline(g.bvhLayout, bvhMod, ep, noS ? null : statsConst)]));
    attached = true;
    if (selectionOnly) return { destroy() { freeAll(); attached = false; } };
    markShadowDirty();

    const caps = host?.capabilities?.() ?? {};
    if (dagOpt && !dagStreamer && !dagStreamerProm) {
      const myDev = device;
      dagStreamerProm = loadStatsMod().then((s) => s.loadDagStreamerImpl(loadDagStreamerModule, dagOpt, device, caps, () => !disposed && device === myDev, (d) => (ownsDagStreamer = true, dagStreamer = d), warnRt)).catch(() => { dagStreamerProm = null; return null; });
    }
    const wantVis = visEligible && (opts.visBuffer === true || (opts.visBuffer !== false && !caps.isMobileTbdr && !caps.isTbdr && (host?.getFrameGraphTargets?.()?.msaa ?? 1) <= 1 && batch.totalWork >= (opts.visBufferMinClusters ?? 256) && typeof host?.registerVisBufferProvider === 'function'));
    const fallFwd = () => { if (!disposed && attached && !state.visBufferActive && !drawPassRegistered) registerForwardDraw(); };
    const mountVis = (visMod, statsMod) => {
      if (disposed || !attached || visController || !visEligible) return;
      noteUniforms();
      visController = statsMod.mountMeshletVisBufferImpl(visMod, id, device, queue, host, opts, () => ({ batch, field, cullMode, g, textures, looks: looks(), ownMatCount: !useSceneMaterials && ownHasLm && own ? own.length : 0 }), multiSlab, core, useSceneMaterials, state, TEXTURE_SLOTS, encodePass2HiZ, dropFwd, changed);
    };
    if (wantVis) {
      if (loadVisBufferModule.s.m && loadStatsMod.s.m) mountVis(loadVisBufferModule.s.m, loadStatsMod.s.m);
      else {
        visPending = true;
        Promise.all([loadVisBufferModule(), loadStatsMod()]).then(([visMod, statsMod]) => {
          visPending = false; mountVis(visMod, statsMod); fallFwd();
        }).catch((e) => {
          visPending = false; warnRt('meshlet-visbuffer-load-failed', e); fallFwd();
        });
      }
    }

    return { destroy() { freeAll(); attached = false; } };
  };

  const writeCull = (buf, off, f, u, vp, eye, near, sc, errPx, maxD, fl, maxV, fr, hzVp) => {
    if (fr) f.set(fr); else if (vp) extractReversedZFrustumPlanes(vp, f); else f.fill(0, 0, 24);
    f[59] = 0;
    if (hzVp && g.hiZ) { f.set(hzVp, 40); f.set([g.hiZ.w, g.hiZ.h, g.hiZ.mips - 1, 1], 56); }
    f.set([...eye, sc, errPx, maxD, 0, near], 24);
    u.set(mkCounts(fl, maxV), 32);
    queue.writeBuffer(buf, off, f);
  };

  const updateUniforms = (ctx) => {
    if (selectionOnly) {
      if (ctx.rteOrigin64) setRteOrigin(ctx.rteOrigin64[0], ctx.rteOrigin64[1], ctx.rteOrigin64[2]);
      return;
    }
    if (texturesDirty) placeMaterials();
    if (useSceneMaterials) syncSceneMaterials();
    const lookCh = readLooks();
    if (lookCh) {
      lookPending = true;
      queueMicrotask(() => { lookPending = false; if (attached && !disposed) { applyLookChange(lookCh); changed(); } });
    }
    if (ctx.rteOrigin64) setRteOrigin(ctx.rteOrigin64[0], ctx.rteOrigin64[1], ctx.rteOrigin64[2]);
    if (dagStreamer) {
      dagStreamer.beginFrame?.();
      dagStreamer.uploadDirtyPageTable?.();
    }
    if (field && drawnUniforms && !lookPending) checkUniforms();
    const { width, height } = ctx;
    const camIn = (ctx.viewProj && ctx.eyeRel && (rteOrigin[0] || rteOrigin[1] || rteOrigin[2]))
      ? { ...ctx.camera, viewProjReversedZ: ctx.viewProj, eye: ctx.eyeRel }
      : ctx.camera;
    const { vp, eye, near, isOrtho, projScale } = readCamera(camIn, width, height);
    const sunDirty = host?.isSunShadowDirty?.();
    runShadowCull = state.castShadow && (shadowDirty || sunDirty !== false);
    const cullKey = [batchVer, host?.opaqueVersion ?? -1, width, height, ...Object.values(state), +isOrtho, projScale.toFixed(2), ...eye.map((v) => v.toFixed(4)), ...[0, 1, 2, 5, 6, 9, 10, 12, 13, 14].map((i) => vp[i].toFixed(5))].join(':');
    // Cache static camera + static instances + static opaque occluders ONLY after 2 settled matched-Hi-Z frames (C1.3).
    if (!streamer && !state.enableStats && cullKey === lastCullKey && steadyCullHits >= 2) {
      skipMainCull = true;
      runHiZ = false;
      pass2Pending = false;
    } else {
      skipMainCull = false;
      runHiZ = false;
      pass2Pending = false;
      let prevVp = null, prevMatch = true;
      if (state.occlusionCulling) {
        const depth = renderer.getResolvedDepthView(), before = renderer.getPrevViewProj();
        if (depth && before && renderer.hasValidPrevDepth()) {
          ensureHiZ(width, height, depth);
          prevVp = before;
          runHiZ = true;
          prevMatch = !before.some((v, k) => v !== Math.fround(vp[k]));
          if (!prevMatch) changed();
        } else {
          prevMatch = false;
        }
      }
      if (cullKey === lastCullKey && prevMatch) steadyCullHits++;
      else { lastCullKey = cullKey; steadyCullHits = 0; }
      const twoPassFlag = (runHiZ && useTwoPassHiZ()) ? 2048 : 0, baseFlags = cullFlags(isOrtho);
      writeCull(g.cull, 0, cullF32, cullU32, vp, eye, near, projScale, state.errorThresholdPx, state.maxDrawDist, baseFlags | twoPassFlag, undefined, ctx.frustumPlanes, prevVp);
      if (twoPassFlag) {
        scratchF32.set(cullF32);
        scratchF32.set(vp, 40);
        scratchU32.set(mkCounts(baseFlags), 32);
        queue.writeBuffer(g.cull, 256, scratchF32);
      }
    }

    if (runShadowCull) {
      const shCap = Math.max(2, Math.min(4, host?.getSunCascades?.() ?? 2));
      if (!g[`sv${shCap - 1}`]) fitBuffers();
      const sh = (ctx.shadowSize ?? renderer.capabilities?.().shadowSize ?? 1536) * 0.5;
      for (let k = 0; k < shCap; k++) {
        const pl = ctx[`shadowFrustumPlanes${k}`], m = ctx[`shadowViewProj${k}`];
        let se = eye, sc = projScale, fl = (cullFlags(isOrtho, state.forcedLod, 512) & ~3) | (pl ? 1 : 0);
        if (m) {
          const sx = len3(m[0], m[4], m[8]), sy = len3(m[1], m[5], m[9]), sz = len3(m[2], m[6], m[10]);
          if (sx > 1e-7 && sy > 1e-7 && sz > 1e-7) {
            const a0 = -m[12] / (sx * sx), a1 = -m[13] / (sy * sy), a2 = (0.5 - m[14]) / (sz * sz);
            se = [0, 4, 8].map((o) => a0 * m[o] + a1 * m[o + 1] + a2 * m[o + 2]);
            sc = sh * Math.max(sx, sy);
            fl |= 256;
          }
        }
        writeCull(g.sc, k * 256, scratchF32, scratchU32, null, se, near, sc, state.errorThresholdPx, 0, fl, undefined, pl, null);
      }
    }

    const slab0 = multiSlab.slabs[0], ownFlag = useSceneMaterials ? 0 : 1, lmCount = ownFlag && ownHasLm && own ? own.length : 0;
    const pKey = `${slab0.qVertWordOff}:${slab0.mVertWordOff}:${slab0.mTriWordOff}:${state.vizMode}:${ownFlag}:${lmCount}`;
    if (pKey !== lastPullKey) {
      lastPullKey = pKey;
      pullU32.set([slab0.qVertWordOff, slab0.mVertWordOff, slab0.mTriWordOff, 0]);
      pullF32.set([state.vizMode, ownFlag, ownFlag, lmCount], 4);
      queue.writeBuffer(g.pullCfg, 0, pullU32);
      queue.writeBuffer(g.pullCfg, 256, pullU32);
    }
  };

  const buildHiZPyramid = (encoder) => buildHiZPyramidImpl(g, encoder);

  // True Two-Pass Hi-Z step 2: called AFTER Pass-1 visible clusters have rasterized to `pass1DepthView`!
  // Rebuilds conservative HZB from Pass-1 depth, then runs bvhPass2 (rescuing occluded instances/BVH nodes/leaves) + clamp.
  const encodePass2HiZ = (encoder, pass1DepthView, w, h) => {
    if (!pass2Pending || !pass1DepthView || !g.draw || !g.pipes?.bvhPass2) return false;
    pass2Pending = false;
    ensureHiZ(w, h, pass1DepthView);
    buildHiZPyramid(encoder);
    if (g.pass2Ind && typeof encoder.copyBufferToBuffer === 'function') {
      encoder.copyBufferToBuffer(g.draw, 36, g.pass2Ind, 0, 12);
    }
    const bg2 = groups().bvhPass2;
    const p2 = encoder.beginComputePass();
    p2.setPipeline?.(g.pipes.bvhPass2);
    p2.setBindGroup(0, bg2);
    if (g.pass2Ind && typeof p2.dispatchWorkgroupsIndirect === 'function') {
      p2.dispatchWorkgroupsIndirect(g.pass2Ind, 0);
    } else {
      p2.dispatchWorkgroups(Math.ceil(Math.min(batch.maxVisibleClusters, 65535) / 64), 1, 1);
    }
    p2.setPipeline?.(g.pipes.bvhClamp);
    p2.setBindGroup(0, bg2);
    p2.dispatchWorkgroups(1, 1, 1);
    p2.end();
    return true;
  };

  // Run previous-frame HZB pyramid in beforeDispatch (writes storage hiZTex before Pass-1 compute reads it).
  const beforeDispatch = ({ encoder }) => {
    if (selectionOnly) return;
    if (dagStreamer) dagStreamer.encodeResetFeedback?.(encoder);
    if (!runHiZ) return;
    buildHiZPyramid(encoder);
  };

  const looks = () => (own && !useSceneMaterials ? own.map((m) => m.look) : batch.usedMaterials.map((i) => core.sceneMaterial(i)?.look).filter(Boolean));
  const readLooks = () => {
    const now = looks();
    const was = [cullMode, holes, field?.fieldGraph?.wgsl, field?.normalSpace, field?.heightUnits ?? field?.fieldGraph?.heightUnits, field?.clearcoatIor, depthTest, depthWrite, colorWrite, depthBias, depthBiasSlopeScale, stencilKey, hasLightmap, visEligible, lastDdgiWgsl];
    cullMode = opts.cullMode ?? (opts.doubleSided || now.some((m) => m.doubleSided) ? 'none' : 'back');
    holes = now.some((m) => m.alphaCutoff > 0.001);
    field = sharedField(now, id);
    if (field) traits |= materialTraits([], 0, true);
    depthTest = !now.some((m) => m.depthTest === false);
    depthWrite = depthTest && !now.some((m) => m.depthWrite === false);
    colorWrite = !now.some((m) => m.colorWrite === false);
    const po = now.find((m) => m.polygonOffset);
    depthBias = po ? -Math.round(po.polygonOffsetUnits || 0) : 0;
    depthBiasSlopeScale = po ? -(po.polygonOffsetFactor || 0) : 0;
    stencil = now.find((m) => m.stencil)?.stencil ?? null;
    stencilKey = stencil ? JSON.stringify(stencil) : '';
    hasLightmap = now.some((m) => m.lightmapTexture != null);
    if (hasLightmap) traits |= LIGHTMAP_BIT;
    visEligible = !holes && now.every((m) => !(m.wireframe || m.stencil || m.polygonOffset || m.billboard || m.depthTest === false || m.depthWrite === false || m.colorWrite === false || (m.blending && m.blending !== 'normal') || m.blend || m.clipPlanes?.length));
    const curDg = host?.getDdgiWgsl?.() || '';
    const structCh = cullMode !== was[0] || holes !== was[1] || field?.fieldGraph?.wgsl !== was[2] || field?.normalSpace !== was[3] || (field?.heightUnits ?? field?.fieldGraph?.heightUnits) !== was[4] || field?.clearcoatIor !== was[5];
    const fwdCh = depthTest !== was[6] || depthWrite !== was[7] || colorWrite !== was[8] || depthBias !== was[9] || depthBiasSlopeScale !== was[10] || stencilKey !== was[11] || hasLightmap !== was[12] || visEligible !== was[13] || curDg !== was[14];
    return structCh ? 2 : (fwdCh ? 1 : 0);
  };
  // A meshlet shader holds the uniforms of defineMaterial() as they were when it was built, those of the first material.
  const noteUniforms = () => {
    if (!field) { drawnUniforms = null; return; }
    const text = loadStatsMod.s.m.uniformAssigner(field.fieldGraph.wgsl, field.fieldGraph);
    drawnUniforms = { text, drawn: text(field.uniforms), checked: new Set([field.uniforms]) };
  };
  const checkUniforms = () => {
    const { text, drawn, checked } = drawnUniforms, now = looks();
    const other = now.find((m) => !checked.has(m.uniforms) && text(m.uniforms) !== drawn);
    drawnUniforms.checked = new Set(now.map((m) => m.uniforms));
    if (!other) return;
    drawnUniforms = null; // said once
    warnOnce(`Meshlet runtime "${id}": material "${other.id ?? other.name ?? 'unnamed'}" has uniform values that its shader does not have, so they are not drawn. Set uniforms before attachMeshletRuntime(), and give materials with other values a runtime of their own.`);
  };
  const applyLookChange = (ch) => {
    if (ch === 2) { attach(); return; }
    if (state.visBufferActive && !visEligible && visController) {
      host?.unregisterVisBufferProvider?.(id);
      visController.destroy?.();
      visController = null;
      state.visBufferActive = false;
      state.renderPath = 'forward-1x';
    }
    if (!state.visBufferActive) registerForwardDraw(true);
  };

  const dropFwd = () => { if (drawPassRegistered) { renderer.removeCustomPass?.(drawId); renderer.removeCustomPass?.(pass2Id); drawPassRegistered = false; } };
  let fieldWgslProm = null;
  const needStats = (cb) => {
    fieldWgslProm ??= loadStatsMod().then(() => { fieldWgslProm = null; if (!disposed) { cb(); changed(); } }).catch((e) => { fieldWgslProm = null; warnRt('meshlet-stats-load', e); });
  };
  const tex2d = (binding) => ({ binding, visibility: SS.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } });
  const fwdLay = () => bindings([SS.VERTEX | SS.FRAGMENT, SS.VERTEX, SS.VERTEX, SS.VERTEX, SS.VERTEX, SS.VERTEX, SS.FRAGMENT], 'urrrrrr');
  const regLay = (k) => ({ bindGroupLayout }) => { g[k] = bindGroupLayout; g.groups = null; return {}; };
  const registerForwardDraw = (force = false) => {
    if (disposed || state.visBufferActive || (!force && drawPassRegistered)) return;
    const needOwnLm = hasLightmap && !useSceneMaterials;
    if ((field || needOwnLm) && !loadStatsMod.s.m) { needStats(() => { if (!state.visBufferActive) registerForwardDraw(true); }); return; }
    const drawable = () => batch.count > 0 && batch.totalWork > 0;
    noteUniforms();
    let wgsl = field ? loadStatsMod.s.m.buildMeshletFieldRenderWgsl(field.fieldGraph.wgsl, MESHLET_RENDER_PRE, MESHLET_VIZ, MESHLET_FS_ENTRIES, field) : holes ? MESHLET_RENDER_WGSL : MESHLET_RENDER_WGSL.replace(HOLES, '');
    if (hasLightmap) {
      if (needOwnLm && loadStatsMod.s.m) wgsl = loadStatsMod.s.m.injectMeshletLightmapWgsl(wgsl);
      else if (host?.getLightmapInjector?.()) wgsl = host.getLightmapInjector()(wgsl);
      else if (loadStatsMod.s.m) wgsl = loadStatsMod.s.m.injectMeshletLightmapWgsl(wgsl);
    }
    const dgWgsl = host?.getDdgiWgsl?.() || '';
    lastDdgiWgsl = dgWgsl;
    if (dgWgsl) wgsl = injectDdgiWgsl(wgsl, dgWgsl);
    const fwdEntry = renderer.addRenderPass({
      id: drawId, stage: 'postOpaque', builtinOpaqueGbuf: true, includeMainSceneBindGroup: true,
      depthWrite, depthCompare: depthTest ? 'greater-equal' : 'always',
      ...(depthBias || depthBiasSlopeScale ? { depthBias, depthBiasSlopeScale } : null),
      ...(colorWrite ? null : { colorWrite: false }),
      ...(stencil ? { stencil } : null),
      cullMode, wgsl,
      vertexEntry: 'vs_meshlet', fragmentEntry: 'fs_meshlet', directFragmentEntry: 'fs_meshlet_direct',
      traits: () => traits | (hasLightmap ? LIGHTMAP_BIT : 0),
      onDdgiChanged: () => { if (!disposed && attached && !state.visBufferActive && (host?.getDdgiWgsl?.() || '') !== lastDdgiWgsl) registerForwardDraw(true); },
      bindGroupLayoutEntries: [...fwdLay(), tex2d(7), tex2d(8), tex2d(9)],
      createResources({ bindGroupLayout, pipeline, directPipeline, described, directDescribed, stencilRef }) { g.dL = bindGroupLayout; g.fwd = pipeline || described ? { pipeline, directPipeline, described, directDescribed, stencilRef } : null; g.lastPipe = null; g.lastGbufPipe = null; g.groups = null; g.p2P = []; g.p2PGb = null; return { get triangles() { return lastStats?.visibleTriangles || batch.lod0Tris; } }; },
      draw(pass, pCtx) {
        const bg = groups().draw;
        if (!drawable() || state.visBufferActive || !bg) return;
        if (pCtx?.pipeline) { if (pCtx.isGbuf) g.lastGbufPipe = pCtx.pipeline; else g.lastPipe = pCtx.pipeline; }
        pass.setBindGroup(1, bg);
        pass.drawIndirect(g.draw, 0);
      },
    });
    renderer.addComputePass({
      id: pass2Id, stage: 'postOpaque', supportsDirect: true, bindGroupLayoutEntries: [], createResources: () => ({}),
      execute(enc, ctx) {
        if (!drawable() || state.visBufferActive || !pass2Pending) return;
        const t = host?.getFrameGraphTargets?.(), dv = ctx.resolvedDepthView ?? t?.resolvedDepthView ?? t?.depthView;
        if (!dv || !encodePass2HiZ(enc, dv, ctx.width, ctx.height)) return;
        const isD = Boolean(t?.isDirectSwapchain), cv = isD ? t?.colorView : (ctx.hdrColorView ?? t?.colorView);
        const isMsaa = (ctx.msaa ?? 1) > 1, dd = isMsaa ? dv : (t?.depthView ?? dv);
        const curFwd = g.fwd ?? fwdEntry;
        const bd = isD ? curFwd?.directDescribed : curFwd?.described;
        const wantGbP2 = !isD && Boolean(t?.gbufAlbedoMetalView && t?.gbufNormalRoughView);
        let pipe = null, useGbP2 = false;
        if (wantGbP2) {
          const gbd = fwdEntry?.gbufDescribed ?? curFwd?.gbufDescribed;
          if (!isMsaa && g.lastGbufPipe) { pipe = g.lastGbufPipe; useGbP2 = true; }
          else if (isMsaa && gbd && device) {
            const ds1 = gbd.depthStencil?.format === 'depth24plus-stencil8'
              ? { format: 'depth32float', depthWriteEnabled: gbd.depthStencil.depthWriteEnabled, depthCompare: gbd.depthStencil.depthCompare, ...(gbd.depthStencil.depthBias ? { depthBias: gbd.depthStencil.depthBias } : null), ...(gbd.depthStencil.depthBiasSlopeScale ? { depthBiasSlopeScale: gbd.depthStencil.depthBiasSlopeScale } : null) }
              : gbd.depthStencil;
            if (!g.p2PGb) {
              g.p2PGb = device.createRenderPipeline({ ...gbd, ...(ds1 ? { depthStencil: ds1 } : null), multisample: { count: 1 } });
              host?.tagPipeline?.(g.p2PGb, gbd.layout);
            }
            pipe = g.p2PGb;
            useGbP2 = Boolean(pipe);
          }
        }
        if (!pipe) {
          pipe = (!isMsaa && g.lastPipe) || (isD ? curFwd?.directPipeline : curFwd?.pipeline);
          if (isMsaa && bd && device) {
            const ds1 = bd.depthStencil?.format === 'depth24plus-stencil8'
              ? { format: 'depth32float', depthWriteEnabled: bd.depthStencil.depthWriteEnabled, depthCompare: bd.depthStencil.depthCompare, ...(bd.depthStencil.depthBias ? { depthBias: bd.depthStencil.depthBias } : null), ...(bd.depthStencil.depthBiasSlopeScale ? { depthBiasSlopeScale: bd.depthStencil.depthBiasSlopeScale } : null) }
              : bd.depthStencil;
            g.p2P ??= [];
            if (!g.p2P[+isD]) {
              g.p2P[+isD] = device.createRenderPipeline({ ...bd, ...(ds1 ? { depthStencil: ds1 } : null), multisample: { count: 1 } });
              host?.tagPipeline?.(g.p2P[+isD], bd.layout);
            }
            pipe = g.p2P[+isD];
          }
        }
        if (!cv || !dd || !pipe) return;
        const ddFmt = dd?.v?.format ?? dd?.format ?? dd?.tex?.format ?? dd?.texture?.format ?? (isMsaa ? 'depth32float' : (t?.depthFormat ?? (host?.stencilActive ? 'depth24plus-stencil8' : 'depth32float')));
        const hasSt = ddFmt === 'depth24plus-stencil8' || ddFmt === 'depth32float-stencil8';
        enc.copyBufferToBuffer?.(g.draw, 4, g.pullCfg, 268, 4);
        const rp = enc.beginRenderPass({
          colorAttachments: useGbP2
            ? [{ view: cv, loadOp: 'load', storeOp: 'store' }, { view: t.gbufAlbedoMetalView, loadOp: 'load', storeOp: 'store' }, { view: t.gbufNormalRoughView, loadOp: 'load', storeOp: 'store' }]
            : [{ view: cv, loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: dd, depthLoadOp: 'load', depthStoreOp: 'store', ...(hasSt ? { stencilLoadOp: 'load', stencilStoreOp: 'store' } : null) },
        });
        rp.setPipeline(pipe);
        if (hasSt && curFwd?.stencilRef != null) rp.setStencilReference?.(curFwd.stencilRef);
        if (host?.bindPassGroups23 && !host.bindPassGroups23(rp, pipe)) { rp.end(); return; }
        rp.setBindGroup(0, ctx.mainSceneBindGroup); rp.setBindGroup(1, groups().drawPass2); rp.drawIndirect(g.draw, 16); rp.end();
      },
    });
    drawPassRegistered = true;
  };

  const attach = () => {
    lastCullKey = '';
    steadyCullHits = 0;
    lastPullKey = '';
    drawnUniforms = null; // until the new shader is there
    if (!selectionOnly) readLooks();
    const V = SS.VERTEX, C = SS.COMPUTE;
    const drawable = () => batch.count > 0 && batch.totalWork > 0;

    renderer.addComputePass({
      id: cullId, wgsl: MESHLET_BVH_CULL_WGSL, entryPoint: 'cs_bvh_traverse_pass1',
      bindGroupLayoutEntries: [...bindings(C, 'urrrrssss'), { binding: 9, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }],
      createResources: createAll, updateUniforms, beforeDispatch,
      shouldDispatch: () => !selectionOnly && (runShadowCull || !skipMainCull),
      dispatch(pass) {
        if (selectionOnly) return;
        if (runShadowCull) {
          const shList = groups().shadows, shCount = Math.min(shList.length, Math.max(1, host?.activeSunCascades ?? shList.length));
          for (let k = 0; k < shCount; k++) runCull(pass, shList[k].bvh);
          shadowDirty = false;
        }
        if (skipMainCull) return;
        runCull(pass, groups().bvh);
        pass2Pending = Boolean(drawable() && runHiZ && useTwoPassHiZ());
      },
    });
    if (selectionOnly) return;

    for (const m of looks()) {
      const say = (text) => warnOnce(`Meshlet runtime "${id}": material "${m.id ?? m.name ?? 'unnamed'}" ${text}`);
      if (m.transmission > 0.05) say('drawn solid.');
      if (TEXTURE_SLOTS.some((k) => m[k]?.texCoord === 1)) say('reads the second UV set (using UV0).');
      if (own && !useSceneMaterials && (m.uvOffset.some(Boolean) || m.uvRotation || m.uvScale[0] !== m.uvScale[1] || m.wrapS || m.wrapT)) {
        say('moves, turns or clamps UVs (use a scene material).');
      }
    }

    if (!state.visBufferActive && !visPending) registerForwardDraw(true);
    else if (state.visBufferActive) dropFwd();
    if (holes && !loadStatsMod.s.m) needStats(() => { if (attached) attach(); });
    const sm = holes ? loadStatsMod.s.m : null;
    const cutLay = sm ? [...fwdLay(), tex2d(7)] : bindings(V, 'urrrrr');
    renderer.addShadowPass({
      id: shadowId, wgsl: sm ? sm.cutoutWgsl(0) : MESHLET_SHADOW_WGSL,
      vertexEntry: 'vs_meshlet_shadow', ...(sm ? { fragmentEntry: 'fs_meshlet_shadow' } : null), cullMode,
      bindGroupLayoutEntries: cutLay, createResources: regLay('sL'),
      draw(pass, { cascadeIndex }) {
        const s = state.castShadow && drawable() && groups().shadows[cascadeIndex];
        if (s) { pass.setBindGroup(1, s.draw); pass.drawIndirect(s.indirect, 0); }
      },
    });
    renderer.addPickPass({
      id: pickId, wgsl: sm ? sm.cutoutWgsl(1) : MESHLET_PICK_WGSL,
      vertexEntry: 'vs_meshlet_pick', fragmentEntry: 'fs_meshlet_pick', ...(sm ? { includeMainSceneBindGroup: true } : null), cullMode,
      bindGroupLayoutEntries: cutLay, createResources: regLay('pL'),
      draw(pass) { if (drawable()) { pass.setBindGroup(1, groups().pick); pass.drawIndirect(g.draw, 0); } },
      resolvePick(pid) {
        const hit = batch.picks.get(pid);
        return hit ? { id: hit.id, objectId: hit.id, name: hit.id, runtimeId: id, instanceIndex: hit.instanceIndex } : null;
      },
    });
    renderer.registerShadowBounds(id, () => (state.castShadow && !disposed ? computeBatchWorldBounds(assets, batch) : null));
    askDepth(state.occlusionCulling);
  };
  if (supported) attach();

  const ensureViewShared = () => {
    if (!device) return;
    if (!vLayout || vLayoutDev !== device) {
      vLayoutDev = device;
      vLayout = device.createBindGroupLayout({ entries: bindings(SS.VERTEX | SS.FRAGMENT, 'rrrrrrr') });
    }
    if (vShared) return;
    const s0 = multiSlab.slabs[0];
    vShared = [mb(s0.quantVerts), mb(s0.meshletVerts), mb(s0.meshletTris), vLayout];
  };

  const createViewSelection = (vOpts = {}) => {
    if (disposed || !attached || !device) throw new Error(`${pfx}not attached`);
    const vId = vOpts.id ?? `${id}:v${views.size}`;
    const maxVisible = clamp((vOpts.maxVisible ?? Math.max(256, batch.maxVisibleClusters)) | 0, 1, Math.min(opts.maxVisibleClusters ?? MAX_VISIBLE_CLUSTERS, Math.floor(bufferLimit() / 8)));
    const indirectBuf = makeBuffer(96, BU.INDIRECT | S | CD | CS);
    const visibleBuf = makeBuffer(maxVisible * 8, S | CS);
    const cullUniformBuf = makeBuffer(256, BU.UNIFORM | CD);
    const [vf, vu] = mkPair(60), same = (a, b) => a && a.every((x, i) => x === b[i]);
    let vDis = false, cBg = null, cD = null, gBg = null, gD = null;
    const getBindings = () => {
      if (vDis || disposed) throw new Error(`${pfx}disposed`);
      ensureViewShared();
      const [quantVertsBuf, meshletVertsBuf, meshletTrisBuf, geometryBindGroupLayout] = vShared;
      const d = [g.clusters, g.instances, quantVertsBuf, meshletVertsBuf, meshletTrisBuf, g.info, geometryBindGroupLayout];
      if (!gBg || !same(gD, d)) { gD = d; gBg = group(geometryBindGroupLayout, [visibleBuf, g.clusters, g.instances, quantVertsBuf, meshletVertsBuf, meshletTrisBuf, g.info]); }
      return { indirectBuf, visibleBuf, cullUniformBuf, quantVertsBuf, meshletVertsBuf, meshletTrisBuf, descriptorsBuf: g.clusters, instanceBuf: g.instances, materialBuf: g.materials, geometryBindGroup: gBg, geometryBindGroupLayout, maxVisible };
    };
    const h = {
      id: vId, maxVisible, indirectBuf, visibleBuf, cullUniformBuf, unpackWgsl: MESHLET_VIEW_UNPACK_WGSL, getBindings,
      encodeSelect(enc, cam = {}, o = {}) {
        if (vDis || disposed || !attached || !g.pipes) return false;
        const { vp, eye: re, near, isOrtho: aO, projScale } = readCamera(cam, o.width ?? cam?.width ?? 1280, o.height ?? cam?.height ?? 720);
        const isO = o.orthographic ?? cam?.orthographic ?? aO, ro = o.rteOrigin;
        const hz = (o.useHiZ ?? !!vOpts.useHiZ) && !!g.hiZ?.view, hzV = hz ? g.hiZ.view : g.noHiZ;
        writeCull(cullUniformBuf, 0, vf, vu, vp, ro ? re.map((v, k) => v - ro[k]) : re, near, projScale, o.errorThresholdPx ?? state.errorThresholdPx, state.maxDrawDist, cullFlags(isO, o.forcedLod ?? state.forcedLod, o.cullPass === 'shadow' ? 512 : 0), maxVisible, o.frustum ?? cam?.frustum ?? cam?.frustumPlanes, hz ? vp : null);
        const d = [g.bvhLayout, g.instances, g.info, g.bvh, g.clusters, g.occluded, g.prevVis, hzV];
        if (!cBg || !same(cD, d)) { cD = d; cBg = mkBvhBg({ buffer: cullUniformBuf, offset: 0, size: 240 }, visibleBuf, indirectBuf, [hzV]); }
        const ownP = typeof enc?.beginComputePass === 'function', cp = ownP ? enc.beginComputePass() : enc;
        runCull(cp, cBg);
        if (ownP) cp.end();
        return true;
      },
      encodeDraw(pass, d = {}) {
        if (vDis || disposed || !attached || !batch.count || !batch.totalWork) return false;
        const b = getBindings();
        if (d.pipeline) pass.setPipeline?.(d.pipeline);
        if (d.bindGroups) for (const [k, bg] of Object.entries(d.bindGroups)) if (bg) pass.setBindGroup(Number(k), bg);
        pass.setBindGroup(d.geometryGroupIndex ?? 1, b.geometryBindGroup);
        pass.drawIndirect(indirectBuf, 0);
        return true;
      },
      dispose() {
        if (vDis) return;
        vDis = true; views.delete(h); cBg = gBg = cD = gD = null;
        for (const b of [indirectBuf, visibleBuf, cullUniformBuf]) b?.destroy?.();
      },
    };
    views.add(h);
    return h;
  };

  const mkFlag = (k) => (v) => { markShadowDirty(); return changed(state[k] = Boolean(v)); };
  return {
    get id() { return id; },
    get attached() { return attached; },
    get supported() { return attached; },
    get totalClusters() { return batch.totalWork; },
    get virtualTriangles() { return batch.lod0Tris; },
    get slabCount() { return multiSlab.slabCount; },
    get visBufferProvider() { return visController; },
    get streamer() { return streamer; },
    get dagStreamer() { return dagStreamer; },
    getDagStreamer() { return dagStreamer; },
    get rteOrigin64() { return rteOrigin; },
    setRteOrigin,
    createViewSelection,
    async whenTexturesReady() {
      for (const p of [fieldWgslProm, visPending && loadVisBufferModule.s.p, dagStreamerProm, visController?.whenSwReady?.(), texturesProm, textures?.ready]) if (p) await p.catch(() => { /* optional async subsystems already report errors via warnRt/getLoadErrors */ });
    },
    getLoadErrors() { return [...(textures?.errors ?? [])]; },
    setVizMode(v) { return changed(set('vizMode', v, 'setVizMode')); },
    setErrorThreshold(v) { markShadowDirty(); return changed(set('errorThresholdPx', v, 'setErrorThreshold')); },
    setConeCull: mkFlag('enableConeCull'),
    setFrustumCull: mkFlag('enableFrustumCull'),
    setLodCut: mkFlag('enableLodCut'),
    setForcedLod(v) { markShadowDirty(); return changed(set('forcedLod', v ?? -1, 'setForcedLod')); },
    setCastShadow(v) { if (selectionOnly) return false; state.castShadow = Boolean(v); markShadowDirty(); if (attached) fitBuffers(); return changed(state.castShadow); },
    setOcclusionCulling(v) { if (selectionOnly) return false; state.occlusionCulling = Boolean(v); g.groups = null; if (attached) askDepth(state.occlusionCulling); return changed(state.occlusionCulling); },
    updateInstances(next) {
      if (disposed) return;
      batch = pack(next);
      if (rteOrigin[0] || rteOrigin[1] || rteOrigin[2]) applyRteToBatch(batch, rteOrigin);
      batchVer++;
      lastCullKey = '';
      steadyCullHits = 0;
      if (!selectionOnly) markShadowDirty();
      const ch = !selectionOnly && (attached || core?.deviceLost) ? readLooks() : 0;
      if (ch === 2) attach();
      else {
        if (attached) fitBuffers();
        if (ch === 1 && attached) applyLookChange(1);
      }
      changed();
    },
    updateMaterial(index, patch) {
      const m = own?.[index];
      if (!m || disposed) return false;
      m.source = { ...m.source, ...patch };
      m.look = normalizeMaterial(m.source);
      if (attached) {
        if (selectionOnly) placeMaterials();
        else {
          const ch = readLooks();
          if (ch) applyLookChange(ch);
          textures?.attach(m, null);
          texturesDirty = true;
        }
      }
      return changed(true);
    },
    getState() {
      return {
        ...state, id, attached, supported: attached,
        instanceCount: batch.count, totalClusters: batch.totalWork, virtualTriangles: batch.lod0Tris,
        useBvhTraversal: useBvhTraversal(), twoPassHiZ: useTwoPassHiZ(),
        swRasterActive: Boolean(visController?.swRasterActive),
        swPixelThresholdPx: visController?.swPixelThresholdPx ?? 0,
        dagStreamerActive: Boolean(dagStreamer),
      };
    },
    async readStats() {
      const mod = await loadStatsMod();
      const now = () => ({ totalClusters: batch.totalWork, virtualTriangles: batch.lod0Tris, ...(lastStats ?? mod.NO_STATS) });
      if (!attached || reading || selectionOnly) return now();
      reading = true;
      try {
        lastStats = await mod.readMeshletStatsImpl(id, device, queue, g, batch, state, cullU32, computePipeline, useBvhTraversal, cullGrids, groups, () => { lastCullKey = ''; steadyCullHits = 0; });
      } catch {
        // Buffer freed while waiting on dispose() or device loss; keep last stats snapshot.
      } finally {
        reading = false;
      }
      return now();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const v of [...views]) v.dispose();
      if (!supported) return;
      askDepth(false);
      if (!attached && core?.deviceLost === false) return;
      attached = false;
      if (!selectionOnly) renderer.unregisterShadowBounds(id);
      for (const pass of (selectionOnly ? [cullId] : [pickId, shadowId, pass2Id, drawId, cullId])) renderer.removeCustomPass(pass);
    },
  };
}

// ============================================================================
// Terrain / Large Mesh Tiling Helper (`splitMeshIntoTiles`, `buildTiledMeshletAssets`)
// ============================================================================

const TILE_SETTINGS = /* @__PURE__ */ (() => ({ tiles: numberFrom(1), tilesX: numberFrom(1), tilesZ: numberFrom(1), lockBorders: [(v) => typeof v === 'boolean', 'true or false'] }))();

export function splitMeshIntoTiles(mesh, settings = {}) {
  const o = readOptions(settings, TILE_SETTINGS, 'splitMeshIntoTiles'), pos = mesh?.positions;
  const txN = (o.tilesX ?? o.tiles ?? 4) | 0, tzN = (o.tilesZ ?? o.tiles ?? 4) | 0, lock = o.lockBorders !== false;
  if (!pos || pos.length < 9) throw new Error('splitMeshIntoTiles requires mesh.positions.');
  const vc = (pos.length / 3) | 0, idx = mesh.indices?.length ? mesh.indices : Uint32Array.from({ length: vc }, (_, i) => i);
  const pick = (a, k) => (a?.length >= vc * k ? a : null), nrm = pick(mesh.normals, 3) ?? computeSmoothNormals(pos, idx, vc), uvs = pick(mesh.uvs, 2), attrs = pick(mesh.attrs ?? mesh.attributes, 4);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let v = 0; v < vc * 3; v += 3) {
    const x = pos[v], y = pos[v + 1], z = pos[v + 2];
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
    if (z < z0) z0 = z; if (z > z1) z1 = z;
  }
  const ix = txN / Math.max(x1 - x0, 1e-6), iz = tzN / Math.max(z1 - z0, 1e-6), bks = Array.from({ length: txN * tzN }, () => []);
  for (let i = 0; i + 2 < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    if (a < vc && b < vc && c < vc) bks[clamp((((pos[a * 3 + 2] + pos[b * 3 + 2] + pos[c * 3 + 2]) / 3 - z0) * iz) | 0, 0, tzN - 1) * txN + clamp((((pos[a * 3] + pos[b * 3] + pos[c * 3]) / 3 - x0) * ix) | 0, 0, txN - 1)].push(a, b, c);
  }
  const nonEmpty = bks.filter((t) => t.length >= 3);
  const vOwner = lock && nonEmpty.length > 1 ? new Int32Array(vc).fill(-1) : null;
  const posOwner = vOwner ? new Map() : null;
  const invExt = 131071 / Math.max(x1 - x0, y1 - y0, z1 - z0, 1e-6);
  const pKey = (ov) => {
    const o3 = ov * 3;
    return (Math.round((pos[o3] - x0) * invExt) * 131072 + Math.round((pos[o3 + 1] - y0) * invExt)) * 131072 + Math.round((pos[o3 + 2] - z0) * invExt);
  };
  if (vOwner) {
    for (let ti = 0; ti < nonEmpty.length; ti++) {
      const tris = nonEmpty[ti];
      for (let k = 0; k < tris.length; k++) {
        const ov = tris[k], cur = vOwner[ov];
        if (cur === -1) vOwner[ov] = ti;
        else if (cur !== ti) vOwner[ov] = -2;
        const pk = pKey(ov), pc = posOwner.get(pk);
        if (pc === undefined) posOwner.set(pk, ti);
        else if (pc !== ti && pc !== -2) posOwner.set(pk, -2);
      }
    }
  }
  return nonEmpty.map((tris) => {
    const rm = new Map(), li = new Uint32Array(tris.length);
    for (let k = 0; k < tris.length; k++) { let l = rm.get(tris[k]); if (l === undefined) rm.set(tris[k], l = rm.size); li[k] = l; }
    const nv = rm.size, cp = (s, st) => { if (!s) return null; const a = new Float32Array(nv * st); for (const [ov, lv] of rm) for (let c = 0; c < st; c++) a[lv * st + c] = s[ov * st + c]; return a; };
    const lp = cp(pos, 3), la = cp(attrs, 4), lockedVerts = vOwner ? new Uint8Array(nv) : null;
    if (lockedVerts) for (const [ov, lv] of rm) if (vOwner[ov] === -2 || posOwner.get(pKey(ov)) === -2) lockedVerts[lv] = 1;
    return { positions: lp, normals: cp(nrm, 3), uvs: cp(uvs, 2), attrs: la, attributes: la, indices: li, lockedVerts, vertexCount: nv, indexCount: li.length };
  });
}

export function buildTiledMeshletAssets(mesh, opts = {}) {
  const { tiles, tilesX, tilesZ, lockBorders, ...buildOpts } = opts ?? {};
  const assets = splitMeshIntoTiles(mesh, { tiles, tilesX, tilesZ, lockBorders }).map((tile) => buildClodHierarchy(tile, buildOpts));
  const instances = assets.map((_, assetIndex) => ({ assetIndex }));
  return { assets, instances, tileCount: assets.length };
}
