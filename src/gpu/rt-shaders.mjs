// @gelatin/engine/gpu/rt-shaders — Canonical Portable `enable wgpu_ray_query;` WGSL Shaders.
//
// ZERO-CHUNK WEB HYGIENE:
// This file is NEVER imported anywhere inside `src/`. Web bundles (Vite/Rollup/esbuild) emit
// +0.00 KB and 0 dead chunks. `gelatin-native/scripts/extract-shaders.mjs` extracts these
// canonical shaders into `gelatin-wgpu-host/generated/wgsl/`, validates every module with
// Naga 31.0.1 (`Capabilities::RAY_QUERY`), and injects them onto `globalThis.gelatinNative.rayQuery.wgsl`.
//
// CROSS-BACKEND PORTABILITY (Vulkan 1.2+ / Metal 2.4+ / DX12 Tier 1.1):
// Uses strictly `enable wgpu_ray_query;` — NEVER `wgpu_ray_query_vertex_return` (Vulkan-only).
// All vertex attributes, normals, UVs, and materials are fetched from Gelatin's existing
// `vertices` (48 B), `indices` (u32), `materials` (64 B), and `tlasInstances` (96 B) slabs via
// `hit.instance_custom_data` (24-bit instance index) + `hit.primitive_index` + `hit.barycentrics`.

const RT_SCENE_HEADER_WGSL = `enable wgpu_ray_query;

const RT_PI: f32 = 3.14159265359;
const RT_INV_PI: f32 = 0.31830988618;
const RT_TWO_PI: f32 = 6.28318530718;

struct RtVertex {
  posU: vec4f,
  nrmV: vec4f,
  tanSign: vec4f,
};

struct RtMaterial {
  baseColorRough: vec4f,
  metalEmit: vec4f,
  emissiveExtra: vec4f,
  flagsPad: vec4f,
};

struct RtTlasInstance {
  invM0: vec4f,
  invM1: vec4f,
  invM2: vec4f,
  m0: vec4f,
  m1: vec4f,
  m2: vec4f,
};

struct RtHitSurface {
  hit: bool,
  t: f32,
  worldPos: vec3f,
  worldNormal: vec3f,
  baseColor: vec3f,
  roughness: f32,
  metallic: f32,
  emissive: vec3f,
  frontFace: bool,
};

fn rtSafeNorm(v: vec3f, fb: vec3f) -> vec3f {
  let d = dot(v, v);
  return select(fb, v * inverseSqrt(d), d > 1e-24);
}

fn rtPcgHash(v: u32) -> u32 {
  var state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rtRand01(seed: ptr<function, u32>) -> f32 {
  *seed = rtPcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

fn rtDirToEquirectUv(d: vec3f) -> vec2f {
  let n = rtSafeNorm(d, vec3f(0.0, 1.0, 0.0));
  var phi = atan2(n.z, n.x);
  if (phi < 0.0) { phi += RT_TWO_PI; }
  let theta = acos(clamp(n.y, -1.0, 1.0));
  return vec2f(phi / RT_TWO_PI, theta * RT_INV_PI);
}

fn rtBuildOnb(n: vec3f) -> mat3x3f {
  let s = select(1.0, -1.0, n.z < 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  let t = vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  let bt = vec3f(b, s + n.y * n.y * a, -n.y);
  return mat3x3f(t, bt, n);
}

fn rtCosineHemisphere(u: vec2f, n: vec3f) -> vec3f {
  let phi = RT_TWO_PI * u.x;
  let cosT = sqrt(max(1.0 - u.y, 0.0));
  let sinT = sqrt(max(u.y, 0.0));
  let localDir = vec3f(cos(phi) * sinT, sin(phi) * sinT, cosT);
  return rtSafeNorm(rtBuildOnb(n) * localDir, n);
}
`;

/**
 * 1. Hardware Ray-Query DDGI Probe Tracer (`cs_ddgi_rt_trace`).
 * Drop-in replacement for software CWBVH `DDGI_TRACE_CASCADE_WGSL`, scaling from
 * 2,560 SW rays/frame to 32,768–131,072 HW rays/frame using the exact same 10 MiB 2-cascade atlas.
 */
export const RT_DDGI_TRACE_WGSL = `${RT_SCENE_HEADER_WGSL}

struct DdgiRtUniforms {
  rayRot0: vec4f,
  rayRot1: vec4f,
  rayRot2: vec4f,
  sunDirPower: vec4f,
  sunColorAmb: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  gridMinSpacing: vec4f, // xyz = gridMin, w = spacing
  gridCountsMax: vec4u,  // xyz = counts (16,8,16), w = raysPerProbe
  dispatchInfo: vec4u,   // x = probeCount, y = frameSeed, z = vertexStrideVerts, w = flags
};

@group(0) @binding(0) var<uniform> u_ddgi: DdgiRtUniforms;
@group(0) @binding(1) var<storage, read> vertices: array<RtVertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(4) var tlas: acceleration_structure;
@group(0) @binding(5) var<storage, read> instMeta: array<vec4u>; // x=firstIndex, y=baseVertex, z=matIdx, w=flags
@group(0) @binding(6) var<storage, read> scheduledProbes: array<vec4f>; // xyz=worldOrigin, w=probePhysIdx
@group(0) @binding(7) var<storage, read_write> outRays: array<vec4f>;

fn rtFibonacciDir(rayIdx: u32, rayCount: u32) -> vec3f {
  let n = max(f32(rayCount), 1.0);
  let i = f32(rayIdx) + 0.5;
  let phi = RT_TWO_PI * fract(i * 0.61803398875);
  let cosT = 1.0 - (2.0 * i) / n;
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let d = vec3f(cos(phi) * sinT, cosT, sin(phi) * sinT);
  return rtSafeNorm(vec3f(
    dot(u_ddgi.rayRot0.xyz, d),
    dot(u_ddgi.rayRot1.xyz, d),
    dot(u_ddgi.rayRot2.xyz, d),
  ), d);
}

fn rtEvalSky(dir: vec3f) -> vec3f {
  let h = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  let base = mix(u_ddgi.skyHorizon.rgb, u_ddgi.skyZenith.rgb, pow(h, 0.75));
  let sunDot = max(dot(dir, rtSafeNorm(u_ddgi.sunDirPower.xyz, vec3f(0.3, 0.8, 0.4))), 0.0);
  return base + u_ddgi.sunColorAmb.rgb * pow(sunDot, 24.0) * 0.35;
}

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_rt_trace(@builtin(global_invocation_id) gid: vec3u) {
  let raysPerProbe = max(u_ddgi.gridCountsMax.w, 1u);
  let totalRays = u_ddgi.dispatchInfo.x * raysPerProbe;
  let idx = gid.x;
  if (idx >= totalRays) { return; }

  let slot = idx / raysPerProbe;
  let rayIdx = idx - slot * raysPerProbe;
  let origin = scheduledProbes[slot].xyz;
  let dir = rtFibonacciDir(rayIdx, raysPerProbe);

  var rq: ray_query;
  rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.002, 500.0, origin, dir));
  rayQueryProceed(&rq);
  let hit = rayQueryGetCommittedIntersection(&rq);

  if (hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
    outRays[idx] = vec4f(rtEvalSky(dir), 500.0);
    return;
  }

  let instIdx = hit.instance_custom_data;
  let imeta = instMeta[instIdx];
  let iBase = imeta.x + hit.primitive_index * 3u;
  let i0 = imeta.y + indices[iBase];
  let i1 = imeta.y + indices[iBase + 1u];
  let i2 = imeta.y + indices[iBase + 2u];

  let b1 = hit.barycentrics.x;
  let b2 = hit.barycentrics.y;
  let b0 = 1.0 - b1 - b2;
  let localN = rtSafeNorm(
    vertices[i0].nrmV.xyz * b0 + vertices[i1].nrmV.xyz * b1 + vertices[i2].nrmV.xyz * b2,
    vec3f(0.0, 1.0, 0.0),
  );
  // Transform normal to world space via hardware intersection object_to_world 4x3 matrix
  let worldN = rtSafeNorm(
    (hit.object_to_world * vec4f(localN, 0.0)).xyz,
    vec3f(0.0, 1.0, 0.0),
  );

  // Backface hit indicates probe inside solid geometry -> negative distance sentinel for DDGI relocation
  if (!hit.front_face && dot(worldN, dir) > 0.0) {
    outRays[idx] = vec4f(0.0, 0.0, 0.0, -hit.t * 0.2);
    return;
  }

  let mat = materials[imeta.z];
  let albedo = mat.baseColorRough.rgb * (1.0 - clamp(mat.metalEmit.x, 0.0, 1.0));
  let emissive = mat.emissiveExtra.rgb * mat.metalEmit.y;
  let hitPos = origin + dir * hit.t;
  let sunDir = rtSafeNorm(u_ddgi.sunDirPower.xyz, vec3f(0.3, 0.8, 0.4));
  let ndl = max(dot(worldN, sunDir), 0.0);

  var sunVis = 0.0;
  if (ndl > 0.001 && u_ddgi.sunDirPower.w > 0.001) {
    var shq: ray_query;
    rayQueryInitialize(
      &shq,
      tlas,
      RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.01, 500.0, hitPos + worldN * 0.015, sunDir),
    );
    rayQueryProceed(&shq);
    if (rayQueryGetCommittedIntersection(&shq).kind == RAY_QUERY_INTERSECTION_NONE) {
      sunVis = 1.0;
    }
  }

  let direct = albedo * RT_INV_PI * (u_ddgi.sunColorAmb.rgb * u_ddgi.sunDirPower.w * ndl * sunVis + u_ddgi.skyHorizon.rgb * u_ddgi.sunColorAmb.w);
  outRays[idx] = vec4f(min(direct + emissive, vec3f(32.0)), hit.t);
}
`;

/**
 * 2. Hardware Ray-Query Hybrid SSR + RT Glossy Reflection Pass (`cs_rt_ssr_hybrid`).
 * Reuses SSR hits where screen-space confidence is high, and seamlessly traces hardware
 * `ray_query` GGX reflections on screen-edge / disoccluded / off-screen misses.
 */
export const RT_SSR_HYBRID_WGSL = `${RT_SCENE_HEADER_WGSL}

struct RtSsrUniforms {
  invViewProj: mat4x4f,
  camPosNear: vec4f,
  sunDirPower: vec4f,
  sunColorAmb: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  viewportSeed: vec4u, // x=width, y=height, z=frameSeed, w=maxDistBits
};

@group(0) @binding(0) var<uniform> u_ssr: RtSsrUniforms;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
@group(0) @binding(2) var ssrTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> vertices: array<RtVertex>;
@group(0) @binding(4) var<storage, read> indices: array<u32>;
@group(0) @binding(5) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(6) var<storage, read> instMeta: array<vec4u>;
@group(0) @binding(7) var tlas: acceleration_structure;
@group(1) @binding(0) var outReflTex: texture_storage_2d<rgba16float, write>;

fn reconstructWorldPos(px: vec2u, depth: f32) -> vec3f {
  let uv = (vec2f(px) + 0.5) / max(vec2f(u_ssr.viewportSeed.xy), vec2f(1.0));
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let wp = u_ssr.invViewProj * ndc;
  return wp.xyz / max(abs(wp.w), 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_ssr_hybrid(@builtin(global_invocation_id) gid: vec3u) {
  let w = u_ssr.viewportSeed.x;
  let h = u_ssr.viewportSeed.y;
  if (gid.x >= w || gid.y >= h) { return; }

  let px = vec2i(gid.xy);
  let ssrSample = textureLoad(ssrTex, px, 0);
  let depth = textureLoad(depthTex, px, 0).r;
  // Reversed-Z sky (depth <= 1e-6) or high-confidence SSR hit keeps existing result
  if (depth <= 1e-6 || ssrSample.a >= 0.98) {
    textureStore(outReflTex, px, ssrSample);
    return;
  }

  let wp = reconstructWorldPos(gid.xy, depth);
  let pxR = vec2u(min(gid.x + 1u, w - 1u), gid.y);
  let pxU = vec2u(gid.x, min(gid.y + 1u, h - 1u));
  let dR = textureLoad(depthTex, vec2i(pxR), 0).r;
  let dU = textureLoad(depthTex, vec2i(pxU), 0).r;
  let wpR = reconstructWorldPos(pxR, select(depth, dR, dR > 1e-6));
  let wpU = reconstructWorldPos(pxU, select(depth, dU, dU > 1e-6));
  var worldN = rtSafeNorm(cross(wpU - wp, wpR - wp), vec3f(0.0, 1.0, 0.0));
  let viewDir = rtSafeNorm(u_ssr.camPosNear.xyz - wp, vec3f(0.0, 0.0, 1.0));
  if (dot(worldN, viewDir) < 0.0) { worldN = -worldN; }

  let reflDir = rtSafeNorm(reflect(-viewDir, worldN), worldN);
  var rq: ray_query;
  rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.015, 250.0, wp + worldN * 0.02, reflDir));
  rayQueryProceed(&rq);
  let hit = rayQueryGetCommittedIntersection(&rq);

  var rtColor: vec3f;
  if (hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
    let imeta = instMeta[hit.instance_custom_data];
    let iBase = imeta.x + hit.primitive_index * 3u;
    let i0 = imeta.y + indices[iBase];
    let i1 = imeta.y + indices[iBase + 1u];
    let i2 = imeta.y + indices[iBase + 2u];
    let b1 = hit.barycentrics.x;
    let b2 = hit.barycentrics.y;
    let b0 = 1.0 - b1 - b2;
    let localN = rtSafeNorm(
      vertices[i0].nrmV.xyz * b0 + vertices[i1].nrmV.xyz * b1 + vertices[i2].nrmV.xyz * b2,
      vec3f(0.0, 1.0, 0.0),
    );
    let hitN = rtSafeNorm((hit.object_to_world * vec4f(localN, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let mat = materials[imeta.z];
    let sunDir = rtSafeNorm(u_ssr.sunDirPower.xyz, vec3f(0.3, 0.8, 0.4));
    let ndl = max(dot(hitN, sunDir), 0.0);
    rtColor = mat.baseColorRough.rgb * RT_INV_PI * (u_ssr.sunColorAmb.rgb * u_ssr.sunDirPower.w * ndl + u_ssr.skyHorizon.rgb * 0.35)
      + mat.emissiveExtra.rgb * mat.metalEmit.y;
  } else {
    let skyT = clamp(reflDir.y * 0.5 + 0.5, 0.0, 1.0);
    rtColor = mix(u_ssr.skyHorizon.rgb, u_ssr.skyZenith.rgb, pow(skyT, 0.75));
  }

  let fused = mix(rtColor, ssrSample.rgb, clamp(ssrSample.a, 0.0, 1.0));
  textureStore(outReflTex, px, vec4f(min(fused, vec3f(32.0)), 1.0));
}
`;

/**
 * 3. Hardware Ray-Query Contact & Soft Directional Shadows (`cs_rt_shadows`).
 * Traces hardware shadow rays with sun angular radius jitter directly into Gelatin's
 * existing `rt.cs` shadow channel (`rgba8unorm` / `r8unorm` compatible storage target).
 */
export const RT_SHADOWS_WGSL = `${RT_SCENE_HEADER_WGSL}

struct RtShadowUniforms {
  invViewProj: mat4x4f,
  sunDirRadius: vec4f, // xyz = unit sunDir, w = tan(sunAngularRadius)
  viewportSeed: vec4u, // x = width, y = height, z = frameSeed, w = samplesPerPixel
};

@group(0) @binding(0) var<uniform> u_sh: RtShadowUniforms;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
@group(0) @binding(2) var tlas: acceleration_structure;
@group(0) @binding(3) var outShadowTex: texture_storage_2d<rgba8unorm, write>;

fn shWorldPos(px: vec2u, depth: f32) -> vec3f {
  let uv = (vec2f(px) + 0.5) / max(vec2f(u_sh.viewportSeed.xy), vec2f(1.0));
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let wp = u_sh.invViewProj * ndc;
  return wp.xyz / max(abs(wp.w), 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_shadows(@builtin(global_invocation_id) gid: vec3u) {
  let w = u_sh.viewportSeed.x;
  let h = u_sh.viewportSeed.y;
  if (gid.x >= w || gid.y >= h) { return; }

  let px = vec2i(gid.xy);
  let depth = textureLoad(depthTex, px, 0).r;
  if (depth <= 1e-6) {
    textureStore(outShadowTex, px, vec4f(1.0, 1.0, 1.0, 1.0));
    return;
  }

  let wp = shWorldPos(gid.xy, depth);
  let sunDir = rtSafeNorm(u_sh.sunDirRadius.xyz, vec3f(0.3, 0.85, 0.4));
  let radius = max(u_sh.sunDirRadius.w, 0.0);
  let onb = rtBuildOnb(sunDir);
  let spp = clamp(u_sh.viewportSeed.w, 1u, 8u);
  var seed = (gid.y * w + gid.x) * 1973u + u_sh.viewportSeed.z * 9277u + 1337u;

  var lit = 0.0;
  for (var s = 0u; s < spp; s++) {
    let r = sqrt(rtRand01(&seed)) * radius;
    let a = RT_TWO_PI * rtRand01(&seed);
    let jitterDir = rtSafeNorm(sunDir + onb[0] * (cos(a) * r) + onb[1] * (sin(a) * r), sunDir);
    var rq: ray_query;
    rayQueryInitialize(
      &rq,
      tlas,
      RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.015, 500.0, wp + sunDir * 0.01, jitterDir),
    );
    rayQueryProceed(&rq);
    if (rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE) {
      lit += 1.0;
    }
  }
  let vis = lit / f32(spp);
  textureStore(outShadowTex, px, vec4f(vis, vis, vis, 1.0));
}
`;

/**
 * 4. Hardware Ray-Query Multi-Bounce Path Tracer (`cs_rt_pathtrace`).
 * Drop-in HW acceleration for `CompactPathTracer` stills & CIEDE2000 ΔE00 oracle references
 * (256–512 spp in < 1 s on native RTX / Apple Silicon GPUs).
 */
export const RT_PATHTRACE_WGSL = `${RT_SCENE_HEADER_WGSL}

struct RtPtUniforms {
  camOriginFov: vec4f,
  camRightAspect: vec4f,
  camUpNear: vec4f,
  camFwdFar: vec4f,
  imgTile: vec4u,    // x=width, y=height, z=tileX, w=tileY
  tileSample: vec4u, // x=tileW, y=tileH, z=sampleIndex, w=maxBounces
  envCounts: vec4u,  // x=instCount, y=hdriW, z=hdriH, w=flags
  envParams: vec4f,  // x=envIntensity, y=rrMinBounce, z=fireflyClamp, w=totalWeight
};

@group(0) @binding(0) var<uniform> u_pt: RtPtUniforms;
@group(0) @binding(1) var<storage, read> vertices: array<RtVertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(4) var<storage, read> instMeta: array<vec4u>;
@group(0) @binding(5) var tlas: acceleration_structure;

@group(1) @binding(0) var hdriTex: texture_2d<f32>;
@group(1) @binding(1) var prevAccum: texture_2d<f32>;
@group(1) @binding(2) var nextAccum: texture_storage_2d<rgba16float, write>;

fn ptSampleHdri(dir: vec3f) -> vec3f {
  let dims = vec2i(max(u_pt.envCounts.yz, vec2u(1u, 1u)));
  let uv = rtDirToEquirectUv(dir);
  let tx = clamp(i32(uv.x * f32(dims.x)), 0, dims.x - 1);
  let ty = clamp(i32(uv.y * f32(dims.y)), 0, dims.y - 1);
  return max(textureLoad(hdriTex, vec2i(tx, ty), 0).rgb, vec3f(0.0)) * u_pt.envParams.x;
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_pathtrace(@builtin(global_invocation_id) gid: vec3u) {
  let px = u_pt.imgTile.z + gid.x;
  let py = u_pt.imgTile.w + gid.y;
  let w = u_pt.imgTile.x;
  let h = u_pt.imgTile.y;
  if (gid.x >= u_pt.tileSample.x || gid.y >= u_pt.tileSample.y || px >= w || py >= h) { return; }

  let sampleIdx = u_pt.tileSample.z;
  let maxBounces = clamp(u_pt.tileSample.w, 1u, 12u);
  var seed = (py * w + px) * 1664525u + (sampleIdx + 1u) * 1013904223u;

  let jx = rtRand01(&seed);
  let jy = rtRand01(&seed);
  let ndcX = ((f32(px) + jx) / f32(w)) * 2.0 - 1.0;
  let ndcY = 1.0 - ((f32(py) + jy) / f32(h)) * 2.0;
  let halfH = tan(u_pt.camOriginFov.w * 0.5);
  let halfW = halfH * u_pt.camRightAspect.w;

  var rayOrigin = u_pt.camOriginFov.xyz;
  var rayDir = rtSafeNorm(
    u_pt.camFwdFar.xyz + u_pt.camRightAspect.xyz * (ndcX * halfW) + u_pt.camUpNear.xyz * (ndcY * halfH),
    u_pt.camFwdFar.xyz,
  );

  var throughput = vec3f(1.0);
  var radiance = vec3f(0.0);

  for (var bounce = 0u; bounce <= maxBounces; bounce++) {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.001, 1000.0, rayOrigin, rayDir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);

    if (hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
      radiance += throughput * ptSampleHdri(rayDir);
      break;
    }

    let imeta = instMeta[hit.instance_custom_data];
    let iBase = imeta.x + hit.primitive_index * 3u;
    let i0 = imeta.y + indices[iBase];
    let i1 = imeta.y + indices[iBase + 1u];
    let i2 = imeta.y + indices[iBase + 2u];
    let b1 = hit.barycentrics.x;
    let b2 = hit.barycentrics.y;
    let b0 = 1.0 - b1 - b2;
    let localN = rtSafeNorm(
      vertices[i0].nrmV.xyz * b0 + vertices[i1].nrmV.xyz * b1 + vertices[i2].nrmV.xyz * b2,
      vec3f(0.0, 1.0, 0.0),
    );
    var n = rtSafeNorm((hit.object_to_world * vec4f(localN, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    if (dot(n, rayDir) > 0.0) { n = -n; }

    let mat = materials[imeta.z];
    let baseCol = clamp(mat.baseColorRough.rgb, vec3f(0.0), vec3f(1.0));
    let rough = clamp(mat.baseColorRough.w, 0.04, 1.0);
    let metal = clamp(mat.metalEmit.x, 0.0, 1.0);
    let emit = mat.emissiveExtra.rgb * mat.metalEmit.y;
    radiance += throughput * emit;

    let hitPos = rayOrigin + rayDir * hit.t;
    let f0 = mix(vec3f(0.04), baseCol, metal);
    let specProb = clamp(max(f0.x, max(f0.y, f0.z)) + (1.0 - rough) * 0.25, 0.05, 0.95);
    let chooseSpec = rtRand01(&seed) < specProb;

    if (chooseSpec) {
      let perfectRefl = reflect(rayDir, n);
      let fuzz = rtCosineHemisphere(vec2f(rtRand01(&seed), rtRand01(&seed)), n);
      rayDir = rtSafeNorm(mix(perfectRefl, fuzz, rough * rough), n);
      if (dot(rayDir, n) <= 0.0) { break; }
      throughput *= f0 / specProb;
    } else {
      rayDir = rtCosineHemisphere(vec2f(rtRand01(&seed), rtRand01(&seed)), n);
      throughput *= (baseCol * (1.0 - metal)) / (1.0 - specProb);
    }

    rayOrigin = hitPos + n * 0.002;
    if (f32(bounce) >= u_pt.envParams.y) {
      let p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
      if (rtRand01(&seed) > p) { break; }
      throughput /= p;
    }
  }

  let clampMax = max(u_pt.envParams.z, 1.0);
  radiance = min(max(radiance, vec3f(0.0)), vec3f(clampMax));

  let prev = textureLoad(prevAccum, vec2i(i32(px), i32(py)), 0).rgb;
  let invN = 1.0 / f32(sampleIdx + 1u);
  let accum = select(mix(prev, radiance, invN), radiance, sampleIdx == 0u);
  textureStore(nextAccum, vec2i(i32(px), i32(py)), vec4f(accum, 1.0));
}
`;
