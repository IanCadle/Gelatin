// @gelatin/engine/bake/impostor — Octahedral Impostor Baker & 2-Tri Barycentric Billboard Shader (`B8.2`)
// Single-pass Wave 5 MRT `renderToTexture` hemisphere/full capture (with deterministic CPU software
// rasterizer fallback for offline baking) -> 3-cell barycentric octahedral billboard shader with
// depth parallax, PBR lighting, and `hashedAlpha` LOD crossfade. Zero impact on `loadSceneSnapshot`.
import { clamp, computeBounds, mat4, vec3 } from '../core/index.mjs';

export const IMPOSTOR_MAGIC = 'G4IMP1';

// Exact FrameUniforms ABI header (matches Gelatin FrameUniforms without pulling pbr-include.mjs into @gelatin/engine/bake).
const IMP_FRAME_HEADER_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265;
const INV_PI: f32 = 0.31830989;
struct PointLightGpu { posRange: vec4f, colorPower: vec4f, dirCos: vec4f, spotExtra: vec4f };
struct FrameUniforms {
  viewProj: mat4x4f, invViewProj: mat4x4f, shadowViewProj: mat4x4f,
  camPosTime: vec4f, camRightNear: vec4f, camUpFar: vec4f, camFwdFov: vec4f, viewport: vec4f,
  sunDirPower: vec4f, sunColorAmb: vec4f, skyZenith: vec4f, skyHorizon: vec4f, groundFog: vec4f,
  waterWind: vec4f, renderParams: vec4f, modeParams: vec4u,
  studioBox0Pos: vec4f, studioBox0Col: vec4f, studioBox1Pos: vec4f, studioBox1Col: vec4f, studioBox2Pos: vec4f, studioBox2Col: vec4f,
  shadowParams: vec4f, lights: array<PointLightGpu, 8>,
  shadowViewProj0: mat4x4f, shadowViewProj1: mat4x4f, shadowCascade: vec4f, ssaoParams: vec4f,
  prevViewProj: mat4x4f, hdriParams: vec4f, postParams: vec4f, timeInfo: vec4f,
  clipMeta: vec4u, clipPlanes: array<vec4f, 6>,
};
@group(0) @binding(0) var<uniform> u_frame: FrameUniforms;

fn safeNormalize(v: vec3f, fb: vec3f) -> vec3f { let d = dot(v, v); return select(fb, v * inverseSqrt(d), d > 1e-30); }
fn fSch(c: f32, F: vec3f) -> vec3f { let x = clamp(1.0 - c, 0.0, 1.0); let x2 = x * x; return F + (vec3f(1.0) - F) * (x2 * x2 * x); }
fn dGgx(nh: f32, a: f32) -> f32 { let a2 = a * a; let d = nh * nh * (a2 - 1.0) + 1.0; return a2 / max(PI * d * d, 1e-7); }
fn vGgx(nv: f32, nl: f32, a: f32) -> f32 { let a2 = a * a; return 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-5); }
fn evalAtmoImp(d: vec3f, sd: vec3f, f: FrameUniforms) -> vec3f {
  let h = 1.0 - max(d.y, 0.0); let h2 = h * h;
  var sk = mix(f.skyZenith.rgb, f.skyHorizon.rgb, h2 * h * (0.76 + 0.24 * h));
  if (d.y < 0.0) { sk = mix(sk, f.groundFog.rgb * max(f.sunColorAmb.w, 0.2), smoothstep(0.0, -0.35, d.y)); }
  return max(sk, vec3f(0.0));
}
fn applyFogImp(c: vec3f, wp: vec3f, f: FrameUniforms) -> vec3f {
  if (f.modeParams.x == 5u || f.skyHorizon.w <= 1e-5) { return c; }
  let tf = wp - f.camPosTime.xyz; let ds = length(tf); let rd = tf / max(ds, 1e-4);
  let hf = exp(-max(wp.y - f.waterWind.x, 0.0) * max(f.groundFog.w, 0.002));
  return mix(c, evalAtmoImp(vec3f(rd.x, max(rd.y, 0.005), rd.z), safeNormalize(f.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7)), f), clamp(1.0 - exp(-ds * f.skyHorizon.w * (0.35 + 0.65 * hf)), 0.0, 0.96));
}
fn agxImp(ci: vec3f) -> vec3f {
  let c = max(ci, vec3f(0.0));
  var v = vec3f(dot(vec3f(0.84248, 0.07843, 0.07922), c), dot(vec3f(0.04233, 0.87847, 0.07917), c), dot(vec3f(0.04238, 0.07843, 0.87914), c));
  v = (clamp(log2(max(v, vec3f(1e-6))), vec3f(-12.47393), vec3f(4.026069)) + 12.47393) / 16.5;
  let v2 = v * v; let v4 = v2 * v2;
  v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  return clamp(vec3f(dot(vec3f(1.19688, -0.09802, -0.09903), v), dot(vec3f(-0.0529, 1.1519, -0.09896), v), dot(vec3f(-0.05297, -0.09804, 1.15107), v)), vec3f(0.0), vec3f(1.0));
}
`;

// ============================================================================
// 1. Exact Hemispherical & Full-Sphere Octahedral Math + 3-Cell Barycentric Lookup
// ============================================================================

/** Map a unit view direction `[x, y, z]` to octahedral atlas UV `[u, v]` in `[0, 1]^2`. */
export function octahedralDirToUv(dir, hemi = true, out = [0, 0]) {
  let x = Number(dir[0]) || 0;
  let y = Number(dir[1]) || 0;
  let z = Number(dir[2]) || 0;
  const len = Math.hypot(x, y, z);
  if (len > 1e-8) { x /= len; y /= len; z /= len; } else { x = 0; y = 1; z = 0; }

  if (hemi) {
    if (y < 0) {
      y = 0;
      const hLen = Math.hypot(x, z);
      if (hLen > 1e-8) { x /= hLen; z /= hLen; } else { x = 0; z = 1; }
    }
    const l1 = Math.abs(x) + y + Math.abs(z) || 1;
    const px = x / l1;
    const pz = z / l1;
    const uOct = px + pz;
    const vOct = px - pz;
    out[0] = clamp(uOct * 0.5 + 0.5, 0, 1);
    out[1] = clamp(vOct * 0.5 + 0.5, 0, 1);
    return out;
  }

  const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
  let ox = x / l1;
  let oz = z / l1;
  if (y < 0) {
    const sx = ox >= 0 ? 1 : -1;
    const sz = oz >= 0 ? 1 : -1;
    const nx = (1 - Math.abs(oz)) * sx;
    const nz = (1 - Math.abs(ox)) * sz;
    ox = nx;
    oz = nz;
  }
  out[0] = clamp(ox * 0.5 + 0.5, 0, 1);
  out[1] = clamp(oz * 0.5 + 0.5, 0, 1);
  return out;
}

/** Inverse of `octahedralDirToUv`: map `[u, v]` in `[0, 1]^2` to unit view direction `[x, y, z]`. */
export function octahedralUvToDir(u, v, hemi = true, out = [0, 1, 0]) {
  const a = clamp(Number(u) || 0, 0, 1) * 2 - 1;
  const b = clamp(Number(v) || 0, 0, 1) * 2 - 1;
  let x, y, z;
  if (hemi) {
    x = (a + b) * 0.5;
    z = (a - b) * 0.5;
    y = Math.max(0, 1 - Math.abs(x) - Math.abs(z));
  } else {
    x = a;
    z = b;
    y = 1 - Math.abs(x) - Math.abs(z);
    if (y < 0) {
      const sx = x >= 0 ? 1 : -1;
      const sz = z >= 0 ? 1 : -1;
      const nx = (1 - Math.abs(z)) * sx;
      const nz = (1 - Math.abs(x)) * sz;
      x = nx;
      z = nz;
    }
  }
  const len = Math.hypot(x, y, z) || 1;
  out[0] = x / len;
  out[1] = y / len;
  out[2] = z / len;
  return out;
}

/** Encode a unit world normal `[x, y, z]` into `[0, 1]^2` full-sphere octahedral UV. */
export function octEncodeNormal(n, out = [0.5, 0.5]) {
  return octahedralDirToUv(n, false, out);
}

/** Decode a `[0, 1]^2` full-sphere octahedral UV back to unit world normal `[x, y, z]`. */
export function octDecodeNormal(u, v, out = [0, 1, 0]) {
  return octahedralUvToDir(u, v, false, out);
}

/**
 * Compute enclosing 3-cell octahedral simplex & exact barycentric weights (`w0 + w1 + w2 === 1`,
 * `w_k >= 0`) for smooth pop-free orbiting across an `grid x grid` octahedral atlas.
 */
export function computeOctahedralBlendWeights(dir, grid = 12, hemi = true) {
  const g = Math.max(2, grid | 0);
  const uv = octahedralDirToUv(dir, hemi, [0, 0]);
  const fx = uv[0] * (g - 1);
  const fy = uv[1] * (g - 1);
  const ix = Math.min(g - 2, Math.max(0, Math.floor(fx)));
  const iy = Math.min(g - 2, Math.max(0, Math.floor(fy)));
  const tx = clamp(fx - ix, 0, 1);
  const ty = clamp(fy - iy, 0, 1);

  let c0, c1, c2, w0, w1, w2;
  if (tx >= ty) {
    c0 = [ix, iy];
    c1 = [ix + 1, iy];
    c2 = [ix + 1, iy + 1];
    w0 = 1 - tx;
    w1 = tx - ty;
    w2 = ty;
  } else {
    c0 = [ix, iy];
    c1 = [ix, iy + 1];
    c2 = [ix + 1, iy + 1];
    w0 = 1 - ty;
    w1 = ty - tx;
    w2 = tx;
  }
  const invG = 1 / (g - 1);
  return {
    uv,
    cells: [c0, c1, c2],
    weights: [w0, w1, w2],
    dirs: [
      octahedralUvToDir(c0[0] * invG, c0[1] * invG, hemi),
      octahedralUvToDir(c1[0] * invG, c1[1] * invG, hemi),
      octahedralUvToDir(c2[0] * invG, c2[1] * invG, hemi),
    ],
  };
}

function safeUpForDir(dir) {
  return Math.abs(dir[1]) > 0.985 ? [0, 0, -1] : [0, 1, 0];
}

function buildViewBasis(dir) {
  const upRef = safeUpForDir(dir);
  const r = vec3.normalize(vec3.cross(upRef, dir));
  const u = vec3.normalize(vec3.cross(dir, r));
  return { right: r, up: u, fwd: dir };
}

// ============================================================================
// 2. WebGPU 1.0 + Naga 31.0.1 Shaders (Cell Packer & 2-Tri Billboard Runtime)
// ============================================================================

/**
 * WebGPU 1.0 compute packer: copies a single MRT-captured octahedral tile (`albedo`, `normal`, optional `depth`)
 * into its `(cellX, cellY)` atlas rect with 1-px alpha border dilation to prevent mip bleed.
 */
export const IMPOSTOR_PACK_CELL_WGSL = /* wgsl */ `
struct PackCellParams {
  cellOrigin: vec2u,    // (gx * tileSize, gy * tileSize)
  tileSize: u32,
  hasDepth: u32,
  depthRange: vec4f,    // (nearDist, farDist, radius, paddingPx)
};

@group(0) @binding(0) var<uniform> u_pack: PackCellParams;
@group(0) @binding(1) var srcAlbedo: texture_2d<f32>;
@group(0) @binding(2) var srcNormal: texture_2d<f32>;
@group(0) @binding(3) var srcDepth: texture_2d<f32>;
@group(0) @binding(4) var dstAlbedoAlpha: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var dstNormalDepth: texture_storage_2d<rgba8unorm, write>;

fn impOctEncode(nIn: vec3f) -> vec2f {
  let n = nIn / max(abs(nIn.x) + abs(nIn.y) + abs(nIn.z), 1e-6);
  var enc = n.xz;
  if (n.y < 0.0) {
    let sx = select(-1.0, 1.0, enc.x >= 0.0);
    let sz = select(-1.0, 1.0, enc.y >= 0.0);
    enc = vec2f((1.0 - abs(enc.y)) * sx, (1.0 - abs(enc.x)) * sz);
  }
  return clamp(enc * 0.5 + vec2f(0.5), vec2f(0.0), vec2f(1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_pack_impostor_cell(@builtin(global_invocation_id) gid: vec3u) {
  let ts = u_pack.tileSize;
  if (gid.x >= ts || gid.y >= ts) { return; }
  let maxC = i32(ts) - 1;
  let c = vec2i(i32(gid.x), i32(gid.y));
  var alb = textureLoad(srcAlbedo, c, 0);
  var nrmR = textureLoad(srcNormal, c, 0);
  var dep = 0.5;
  if (u_pack.hasDepth != 0u) {
    let linD = textureLoad(srcDepth, c, 0).r;
    let span = max(u_pack.depthRange.y - u_pack.depthRange.x, 1e-4);
    dep = clamp((linD - u_pack.depthRange.x) / span, 0.0, 1.0);
  }

  // 1-px alpha edge dilation so bilinear/mip filtering never bleeds black background texels.
  if (alb.a < 0.02 && u_pack.depthRange.w > 0.5) {
    var sumA = vec3f(0.0);
    var sumN = vec4f(0.0);
    var sumD = 0.0;
    var wSum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        if (dx == 0 && dy == 0) { continue; }
        let nc = clamp(c + vec2i(dx, dy), vec2i(0), vec2i(maxC));
        let na = textureLoad(srcAlbedo, nc, 0);
        if (na.a >= 0.02) {
          sumA += na.rgb;
          sumN += textureLoad(srcNormal, nc, 0);
          if (u_pack.hasDepth != 0u) {
            let ld = textureLoad(srcDepth, nc, 0).r;
            sumD += clamp((ld - u_pack.depthRange.x) / max(u_pack.depthRange.y - u_pack.depthRange.x, 1e-4), 0.0, 1.0);
          } else {
            sumD += 0.5;
          }
          wSum += 1.0;
        }
      }
    }
    if (wSum > 0.5) {
      alb = vec4f(sumA / wSum, 0.0);
      nrmR = sumN / wSum;
      dep = sumD / wSum;
    }
  }

  let worldN = normalize(nrmR.rgb * 2.0 - vec3f(1.0));
  let octN = impOctEncode(worldN);
  let dst = vec2i(i32(u_pack.cellOrigin.x + gid.x), i32(u_pack.cellOrigin.y + gid.y));
  textureStore(dstAlbedoAlpha, dst, clamp(alb, vec4f(0.0), vec4f(1.0)));
  textureStore(dstNormalDepth, dst, vec4f(octN, clamp(nrmR.a, 0.04, 1.0), clamp(dep, 0.0, 1.0)));
}
`;

/**
 * WebGPU 1.0 2-triangle instanced octahedral billboard shader:
 * - Expands 2 triangles facing camera per instance
 * - Projects local view vector into 3-cell barycentric octahedral simplex
 * - Applies per-cell depth parallax UV shift (`normalDepthTex.a`)
 * - Blends albedo, octahedral normal, roughness, alpha with zero cell popping
 * - Evaluates PBR sun + sky IBL + aerial fog and supports `hashedAlpha` LOD crossfade
 */
export const IMPOSTOR_BILLBOARD_WGSL = `${IMP_FRAME_HEADER_WGSL}

struct ImpostorUniforms {
  gridParams: vec4f,    // (grid, invGrid, hemiFlag, parallaxStrength)
  lodParams: vec4f,     // (radius, alphaCutoff, hashedAlphaFlag, lodFade)
  centerOffset: vec4f,  // (cx, cy, cz, tileInsetUv)
};

struct ImpostorInstanceGpu {
  posScale: vec4f,      // (x_rte, y_rte, z_rte, scale)
  rotFade: vec4f,       // (yawRad, fade01, tintSeed, flags)
};

@group(1) @binding(0) var<uniform> u_imp: ImpostorUniforms;
@group(1) @binding(1) var<storage, read> impInstances: array<ImpostorInstanceGpu>;
@group(1) @binding(2) var impAlbedoTex: texture_2d<f32>;
@group(1) @binding(3) var impNormalDepthTex: texture_2d<f32>;
@group(1) @binding(4) var impSampler: sampler;

struct ImpVsOut {
  @builtin(position) clip: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) quadUv: vec2f,
  @location(2) localViewDir: vec3f,
  @location(3) @interpolate(flat) instMeta: vec4f, // (yawRad, fade01, tintSeed, scale)
};

const QUAD_CORNERS = array<vec2f, 6>(
  vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
);

fn rotY(v: vec3f, a: f32) -> vec3f {
  let c = cos(a);
  let s = sin(a);
  return vec3f(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn impDirToOctUv(dIn: vec3f, hemi: bool) -> vec2f {
  var d = safeNormalize(dIn, vec3f(0.0, 1.0, 0.0));
  if (hemi) {
    if (d.y < 0.0) {
      d = safeNormalize(vec3f(d.x, 0.0, d.z), vec3f(0.0, 0.0, 1.0));
    }
    let p = d.xz / max(abs(d.x) + d.y + abs(d.z), 1e-6);
    return clamp(vec2f(p.x + p.y, p.x - p.y) * 0.5 + vec2f(0.5), vec2f(0.0), vec2f(1.0));
  }
  var o = d.xz / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
  if (d.y < 0.0) {
    let sx = select(-1.0, 1.0, o.x >= 0.0);
    let sz = select(-1.0, 1.0, o.y >= 0.0);
    o = vec2f((1.0 - abs(o.y)) * sx, (1.0 - abs(o.x)) * sz);
  }
  return clamp(o * 0.5 + vec2f(0.5), vec2f(0.0), vec2f(1.0));
}

fn impOctUvToDir(uv: vec2f, hemi: bool) -> vec3f {
  let e = clamp(uv, vec2f(0.0), vec2f(1.0)) * 2.0 - vec2f(1.0);
  if (hemi) {
    let x = (e.x + e.y) * 0.5;
    let z = (e.x - e.y) * 0.5;
    let y = max(0.0, 1.0 - abs(x) - abs(z));
    return safeNormalize(vec3f(x, y, z), vec3f(0.0, 1.0, 0.0));
  }
  var n = vec3f(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
  if (n.y < 0.0) {
    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let sz = select(-1.0, 1.0, n.z >= 0.0);
    n = vec3f((1.0 - abs(n.z)) * sx, n.y, (1.0 - abs(n.x)) * sz);
  }
  return safeNormalize(n, vec3f(0.0, 1.0, 0.0));
}

fn sampleImpCell(cell: vec2f, quadUv: vec2f, viewDir: vec3f, hemi: bool) -> array<vec4f, 2> {
  let g = max(u_imp.gridParams.x, 2.0);
  let invG = u_imp.gridParams.y;
  let cellDir = impOctUvToDir(cell / max(g - 1.0, 1.0), hemi);
  let upRef = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, -1.0), abs(cellDir.y) > 0.985);
  let cRight = safeNormalize(cross(upRef, cellDir), vec3f(1.0, 0.0, 0.0));
  let cUp = safeNormalize(cross(cellDir, cRight), vec3f(0.0, 1.0, 0.0));

  let inset = u_imp.centerOffset.w;
  let baseUv = (cell + clamp(quadUv, vec2f(inset), vec2f(1.0 - inset))) * invG;
  let nd0 = textureSampleLevel(impNormalDepthTex, impSampler, baseUv, 0.0);

  // Depth-guided parallax offset aligns silhouette & interior features smoothly across neighbor cells.
  let vDelta = viewDir - cellDir;
  let pShift = vec2f(dot(vDelta, cRight), -dot(vDelta, cUp)) * ((nd0.a - 0.5) * u_imp.gridParams.w);
  let shiftedLocal = clamp(quadUv + pShift, vec2f(inset), vec2f(1.0 - inset));
  let uv = (cell + shiftedLocal) * invG;
  let alb = textureSampleLevel(impAlbedoTex, impSampler, uv, 0.0);
  let nd = textureSampleLevel(impNormalDepthTex, impSampler, uv, 0.0);
  return array<vec4f, 2>(alb, nd);
}

@vertex fn vs_impostor(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ImpVsOut {
  let inst = impInstances[ii];
  let corner = QUAD_CORNERS[vi % 6u];
  let scale = max(inst.posScale.w, 1e-4);
  let worldCenter = inst.posScale.xyz + rotY(u_imp.centerOffset.xyz * scale, inst.rotFade.x);
  let toCam = safeNormalize(u_frame.camPosTime.xyz - worldCenter, vec3f(0.0, 0.0, 1.0));
  let upRef = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, -1.0), abs(toCam.y) > 0.985);
  let right = safeNormalize(cross(upRef, toCam), vec3f(1.0, 0.0, 0.0));
  let up = safeNormalize(cross(toCam, right), vec3f(0.0, 1.0, 0.0));
  let halfSize = u_imp.lodParams.x * scale;
  let wp = worldCenter + (right * corner.x + up * corner.y) * halfSize;
  let localView = rotY(toCam, -inst.rotFade.x);
  return ImpVsOut(
    u_frame.viewProj * vec4f(wp, 1.0),
    wp,
    vec2f(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5),
    localView,
    vec4f(inst.rotFade.x, inst.rotFade.y, inst.rotFade.z, scale),
  );
}

fn evalImpostorColor(i: ImpVsOut) -> vec4f {
  let hemi = u_imp.gridParams.z > 0.5;
  let g = max(u_imp.gridParams.x, 2.0);
  let vDir = safeNormalize(i.localViewDir, vec3f(0.0, 1.0, 0.0));
  let octUv = impDirToOctUv(vDir, hemi);
  let fc = octUv * (g - 1.0);
  let baseCell = clamp(floor(fc), vec2f(0.0), vec2f(g - 2.0));
  let t = clamp(fc - baseCell, vec2f(0.0), vec2f(1.0));

  var c0 = baseCell;
  var c1 = baseCell + vec2f(1.0, 0.0);
  var c2 = baseCell + vec2f(1.0, 1.0);
  var w0 = 1.0 - t.x;
  var w1 = t.x - t.y;
  var w2 = t.y;
  if (t.x < t.y) {
    c1 = baseCell + vec2f(0.0, 1.0);
    w0 = 1.0 - t.y;
    w1 = t.y - t.x;
    w2 = t.x;
  }

  let s0 = sampleImpCell(c0, i.quadUv, vDir, hemi);
  let s1 = sampleImpCell(c1, i.quadUv, vDir, hemi);
  let s2 = sampleImpCell(c2, i.quadUv, vDir, hemi);

  let alb = s0[0] * w0 + s1[0] * w1 + s2[0] * w2;
  let n0 = impOctUvToDir(s0[1].rg, false);
  let n1 = impOctUvToDir(s1[1].rg, false);
  let n2 = impOctUvToDir(s2[1].rg, false);
  let localN = safeNormalize(n0 * w0 + n1 * w1 + n2 * w2, vec3f(0.0, 1.0, 0.0));
  let N = safeNormalize(rotY(localN, i.instMeta.x), vec3f(0.0, 1.0, 0.0));
  let rg = clamp(s0[1].b * w0 + s1[1].b * w1 + s2[1].b * w2, 0.08, 0.98);

  let fade = clamp(i.instMeta.y * u_imp.lodParams.w, 0.0, 1.0);
  let alpha = clamp(alb.a * fade, 0.0, 1.0);
  if (u_imp.lodParams.z > 0.5) {
    let hA = fract(52.982919 * fract(dot(i.clip.xy, vec2f(0.06711056, 0.00583715)) + f32(u_frame.modeParams.w & 63u) * 0.618034));
    if (alpha < max(hA, 0.02)) { discard; }
  } else if (alpha < max(u_imp.lodParams.y, 0.01)) {
    discard;
  }

  let V = safeNormalize(u_frame.camPosTime.xyz - i.worldPos, vec3f(0.0, 0.0, 1.0));
  let sd = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7));
  let nl = max(dot(N, sd), 0.0);
  let nv = max(dot(N, V), 1e-4);
  let H = safeNormalize(V + sd, N);
  let nh = max(dot(N, H), 0.0);
  let vh = max(dot(V, H), 0.0);
  let F = fSch(vh, vec3f(0.04));
  let a = max(rg * rg, 0.0025);
  let dirRd = ((vec3f(1.0) - F) * alb.rgb * INV_PI + F * (dGgx(nh, a) * vGgx(nv, max(nl, 1e-4), a))) * (nl * u_frame.sunDirPower.w) * u_frame.sunColorAmb.rgb;
  let su = evalAtmoImp(vec3f(N.x * 0.5, max(N.y * 0.7 + 0.3, 0.08), N.z * 0.5), sd, u_frame);
  let di = mix(u_frame.groundFog.rgb * (0.28 + 0.35 * max(sd.y, 0.05)), mix(u_frame.skyHorizon.rgb * 0.72, su, 0.55), smoothstep(-0.35, 0.85, N.y));
  let indRd = alb.rgb * di * max(u_frame.sunColorAmb.w, 0.08);
  let rd = applyFogImp(max(dirRd + indRd, vec3f(0.0)), i.worldPos, u_frame);
  return vec4f(max(rd, vec3f(0.0)), 1.0);
}

@fragment fn fs_impostor(i: ImpVsOut) -> @location(0) vec4f {
  return evalImpostorColor(i);
}

@fragment fn fs_impostor_direct(i: ImpVsOut) -> @location(0) vec4f {
  let c = evalImpostorColor(i);
  let v = i.clip.xy * u_frame.viewport.zw * 2.0 - 1.0;
  let ex = max(u_frame.renderParams.x, 0.05) * clamp(1.0 - dot(v, v) * u_frame.renderParams.w, 0.72, 1.0);
  return vec4f(agxImp(c.rgb * ex), 1.0);
}
`;

// ============================================================================
// 3. Bounding-Sphere Extraction & Deterministic CPU Orthographic Impostor Rasterizer
// ============================================================================

function parseColorRgb(col, fallback = [0.72, 0.72, 0.72]) {
  if (!col) return fallback;
  if (typeof col === 'string') {
    const hex = col.trim().replace(/^#/, '');
    if (hex.length === 3) {
      const r = parseInt(hex[0] + hex[0], 16) / 255;
      const g = parseInt(hex[1] + hex[1], 16) / 255;
      const b = parseInt(hex[2] + hex[2], 16) / 255;
      return [r, g, b];
    }
    if (hex.length >= 6) {
      const r = parseInt(hex.slice(0, 2), 16) / 255;
      const g = parseInt(hex.slice(2, 4), 16) / 255;
      const b = parseInt(hex.slice(4, 6), 16) / 255;
      return [r, g, b];
    }
    return fallback;
  }
  if (Array.isArray(col) || ArrayBuffer.isView(col)) {
    return [Number(col[0] ?? fallback[0]), Number(col[1] ?? fallback[1]), Number(col[2] ?? fallback[2])];
  }
  return fallback;
}

function collectBakeMeshes(meshOrScene, fallbackMat = null) {
  if (!meshOrScene) return [];
  if (meshOrScene.positions) {
    return [{ mesh: meshOrScene, material: fallbackMat ?? {}, matrix: null }];
  }
  if (meshOrScene.mesh?.positions) {
    return [{ mesh: meshOrScene.mesh, material: meshOrScene.material ?? fallbackMat ?? {}, matrix: meshOrScene.matrix ?? null }];
  }
  if (Array.isArray(meshOrScene.objects)) {
    const out = [];
    for (const o of meshOrScene.objects) {
      if (!o?.mesh?.positions || o.visible === false) continue;
      let mat = o.material;
      if (typeof mat === 'string' && Array.isArray(meshOrScene.materials)) {
        mat = meshOrScene.materials.find((m) => m?.id === mat) ?? {};
      }
      let matrix = o.matrix ?? o.transform?.matrix ?? null;
      if (!matrix && o.transform && (o.transform.pos || o.transform.rot || o.transform.quat || o.transform.scale)) {
        const p = o.transform.pos ?? [0, 0, 0];
        const q = o.transform.quat ?? [0, 0, 0, 1];
        const sc = o.transform.scale;
        const s = sc == null ? [1, 1, 1] : typeof sc === 'number' ? [sc, sc, sc] : sc;
        matrix = mat4.compose(p, q, s, new Float32Array(16));
      }
      out.push({ mesh: o.mesh, material: mat ?? fallbackMat ?? {}, matrix });
    }
    return out;
  }
  return [];
}

function computeBoundingSphere(entries) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let any = false;
  for (const { mesh, matrix } of entries) {
    const pos = mesh.positions;
    if (!pos?.length) continue;
    for (let i = 0; i + 2 < pos.length; i += 3) {
      let x = pos[i], y = pos[i + 1], z = pos[i + 2];
      if (matrix) {
        const nx = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
        const ny = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
        const nz = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
        x = nx; y = ny; z = nz;
      }
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      any = true;
    }
  }
  if (!any) return { center: [0, 0, 0], radius: 1 };
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  let r2 = 0;
  for (const { mesh, matrix } of entries) {
    const pos = mesh.positions;
    for (let i = 0; i + 2 < pos.length; i += 3) {
      let x = pos[i], y = pos[i + 1], z = pos[i + 2];
      if (matrix) {
        const nx = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
        const ny = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
        const nz = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
        x = nx; y = ny; z = nz;
      }
      const dx = x - cx, dy = y - cy, dz = z - cz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > r2) r2 = d2;
    }
  }
  return { center: [cx, cy, cz], radius: Math.max(Math.sqrt(r2), 1e-3) };
}

function dilateTileAlpha1Px(albedo, normalDepth, atlasSize, ox, oy, tileSize) {
  const copyA = new Uint8Array(tileSize * tileSize * 4);
  const copyN = new Uint8Array(tileSize * tileSize * 4);
  for (let y = 0; y < tileSize; y++) {
    const srcOff = ((oy + y) * atlasSize + ox) * 4;
    copyA.set(albedo.subarray(srcOff, srcOff + tileSize * 4), y * tileSize * 4);
    copyN.set(normalDepth.subarray(srcOff, srcOff + tileSize * 4), y * tileSize * 4);
  }
  for (let y = 0; y < tileSize; y++) {
    for (let x = 0; x < tileSize; x++) {
      const idx = (y * tileSize + x) * 4;
      if (copyA[idx + 3] > 2) continue;
      let r = 0, g = 0, b = 0, n0 = 0, n1 = 0, rg = 0, dp = 0, cnt = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= tileSize) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx < 0 || nx >= tileSize) continue;
          const ni = (ny * tileSize + nx) * 4;
          if (copyA[ni + 3] > 2) {
            r += copyA[ni]; g += copyA[ni + 1]; b += copyA[ni + 2];
            n0 += copyN[ni]; n1 += copyN[ni + 1]; rg += copyN[ni + 2]; dp += copyN[ni + 3];
            cnt++;
          }
        }
      }
      if (cnt > 0) {
        const dst = ((oy + y) * atlasSize + (ox + x)) * 4;
        albedo[dst] = Math.round(r / cnt);
        albedo[dst + 1] = Math.round(g / cnt);
        albedo[dst + 2] = Math.round(b / cnt);
        albedo[dst + 3] = 0;
        normalDepth[dst] = Math.round(n0 / cnt);
        normalDepth[dst + 1] = Math.round(n1 / cnt);
        normalDepth[dst + 2] = Math.round(rg / cnt);
        normalDepth[dst + 3] = Math.round(dp / cnt);
      }
    }
  }
}

function bakeOctahedralImpostorCpu(entries, center, radius, { grid, tileSize, hemi, padding }) {
  const atlasSize = grid * tileSize;
  const albedoAlphaData = new Uint8Array(atlasSize * atlasSize * 4);
  const normalDepthData = new Uint8Array(atlasSize * atlasSize * 4);
  const zBuf = new Float32Array(tileSize * tileSize);
  const octTmp = [0.5, 0.5];
  const invG = 1 / Math.max(1, grid - 1);
  const invR = 1 / Math.max(radius, 1e-5);

  // Pre-transform triangles once for fast multi-angle baking
  const prepared = entries.map(({ mesh, material, matrix }) => {
    const srcPos = mesh.positions;
    const vc = Math.floor(srcPos.length / 3);
    const pos = new Float32Array(vc * 3);
    const nrm = new Float32Array(vc * 3);
    const srcNrm = mesh.normals;
    const col = mesh.colors ?? null;
    const colStride = col ? (col.length >= vc * 4 ? 4 : 3) : 0;
    const colScale = col instanceof Uint8Array ? 1 / 255 : 1;
    for (let i = 0; i < vc; i++) {
      let x = srcPos[i * 3], y = srcPos[i * 3 + 1], z = srcPos[i * 3 + 2];
      let nx = srcNrm ? srcNrm[i * 3] : 0, ny = srcNrm ? srcNrm[i * 3 + 1] : 1, nz = srcNrm ? srcNrm[i * 3 + 2] : 0;
      if (matrix) {
        const tx = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
        const ty = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
        const tz = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
        x = tx; y = ty; z = tz;
        const rnx = matrix[0] * nx + matrix[4] * ny + matrix[8] * nz;
        const rny = matrix[1] * nx + matrix[5] * ny + matrix[9] * nz;
        const rnz = matrix[2] * nx + matrix[6] * ny + matrix[10] * nz;
        const nl = Math.hypot(rnx, rny, rnz) || 1;
        nx = rnx / nl; ny = rny / nl; nz = rnz / nl;
      }
      pos[i * 3] = x - center[0];
      pos[i * 3 + 1] = y - center[1];
      pos[i * 3 + 2] = z - center[2];
      nrm[i * 3] = nx; nrm[i * 3 + 1] = ny; nrm[i * 3 + 2] = nz;
    }
    const indices = mesh.indices ?? Uint32Array.from({ length: vc }, (_, i) => i);
    const matRgb = parseColorRgb(material?.color, [0.75, 0.75, 0.75]);
    const rough = clamp(Number(material?.roughness ?? 0.65), 0.04, 1.0);
    return { pos, nrm, col, colStride, colScale, indices, matRgb, rough };
  });

  const dir = [0, 1, 0];
  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      octahedralUvToDir(gx * invG, gy * invG, hemi, dir);
      const { right, up, fwd } = buildViewBasis(dir);
      zBuf.fill(Infinity);
      const ox = gx * tileSize;
      const oy = gy * tileSize;

      for (let ei = 0; ei < prepared.length; ei++) {
        const { pos, nrm, col, colStride, colScale, indices, matRgb, rough } = prepared[ei];
        const rU8 = Math.round(rough * 255);
        for (let t = 0; t + 2 < indices.length; t += 3) {
          const i0 = indices[t], i1 = indices[t + 1], i2 = indices[t + 2];
          const p0x = pos[i0 * 3], p0y = pos[i0 * 3 + 1], p0z = pos[i0 * 3 + 2];
          const p1x = pos[i1 * 3], p1y = pos[i1 * 3 + 1], p1z = pos[i1 * 3 + 2];
          const p2x = pos[i2 * 3], p2y = pos[i2 * 3 + 1], p2z = pos[i2 * 3 + 2];

          // Orthographic projection into pixel coordinates `[0 .. tileSize]`
          const sx0 = ((p0x * right[0] + p0y * right[1] + p0z * right[2]) * invR * 0.5 + 0.5) * tileSize;
          const sy0 = (0.5 - (p0x * up[0] + p0y * up[1] + p0z * up[2]) * invR * 0.5) * tileSize;
          const sz0 = clamp(0.5 - (p0x * fwd[0] + p0y * fwd[1] + p0z * fwd[2]) * invR * 0.5, 0, 1);

          const sx1 = ((p1x * right[0] + p1y * right[1] + p1z * right[2]) * invR * 0.5 + 0.5) * tileSize;
          const sy1 = (0.5 - (p1x * up[0] + p1y * up[1] + p1z * up[2]) * invR * 0.5) * tileSize;
          const sz1 = clamp(0.5 - (p1x * fwd[0] + p1y * fwd[1] + p1z * fwd[2]) * invR * 0.5, 0, 1);

          const sx2 = ((p2x * right[0] + p2y * right[1] + p2z * right[2]) * invR * 0.5 + 0.5) * tileSize;
          const sy2 = (0.5 - (p2x * up[0] + p2y * up[1] + p2z * up[2]) * invR * 0.5) * tileSize;
          const sz2 = clamp(0.5 - (p2x * fwd[0] + p2y * fwd[1] + p2z * fwd[2]) * invR * 0.5, 0, 1);

          const area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
          if (Math.abs(area) < 1e-6) continue;
          const invArea = 1 / area;

          const minPx = Math.max(0, Math.floor(Math.min(sx0, sx1, sx2)));
          const maxPx = Math.min(tileSize - 1, Math.ceil(Math.max(sx0, sx1, sx2)));
          const minPy = Math.max(0, Math.floor(Math.min(sy0, sy1, sy2)));
          const maxPy = Math.min(tileSize - 1, Math.ceil(Math.max(sy0, sy1, sy2)));

          const n0x = nrm[i0 * 3], n0y = nrm[i0 * 3 + 1], n0z = nrm[i0 * 3 + 2];
          const n1x = nrm[i1 * 3], n1y = nrm[i1 * 3 + 1], n1z = nrm[i1 * 3 + 2];
          const n2x = nrm[i2 * 3], n2y = nrm[i2 * 3 + 1], n2z = nrm[i2 * 3 + 2];

          for (let py = minPy; py <= maxPy; py++) {
            const cy = py + 0.5;
            for (let px = minPx; px <= maxPx; px++) {
              const cx = px + 0.5;
              const b0 = ((sx1 - cx) * (sy2 - cy) - (sy1 - cy) * (sx2 - cx)) * invArea;
              const b1 = ((sx2 - cx) * (sy0 - cy) - (sy2 - cy) * (sx0 - cx)) * invArea;
              const b2 = 1 - b0 - b1;
              if (b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4) continue;

              const z = b0 * sz0 + b1 * sz1 + b2 * sz2;
              const zIdx = py * tileSize + px;
              if (z >= zBuf[zIdx]) continue;
              zBuf[zIdx] = z;

              let r = matRgb[0], g = matRgb[1], b = matRgb[2];
              if (col) {
                const c0 = i0 * colStride, c1 = i1 * colStride, c2 = i2 * colStride;
                r *= (b0 * col[c0] + b1 * col[c1] + b2 * col[c2]) * colScale;
                g *= (b0 * col[c0 + 1] + b1 * col[c1 + 1] + b2 * col[c2 + 1]) * colScale;
                b *= (b0 * col[c0 + 2] + b1 * col[c1 + 2] + b2 * col[c2 + 2]) * colScale;
              }
              let nx = b0 * n0x + b1 * n1x + b2 * n2x;
              let ny = b0 * n0y + b1 * n1y + b2 * n2y;
              let nz = b0 * n0z + b1 * n1z + b2 * n2z;
              const nl = Math.hypot(nx, ny, nz) || 1;
              octEncodeNormal([nx / nl, ny / nl, nz / nl], octTmp);

              const dst = ((oy + py) * atlasSize + (ox + px)) * 4;
              albedoAlphaData[dst] = Math.round(clamp(r, 0, 1) * 255);
              albedoAlphaData[dst + 1] = Math.round(clamp(g, 0, 1) * 255);
              albedoAlphaData[dst + 2] = Math.round(clamp(b, 0, 1) * 255);
              albedoAlphaData[dst + 3] = 255;

              normalDepthData[dst] = Math.round(octTmp[0] * 255);
              normalDepthData[dst + 1] = Math.round(octTmp[1] * 255);
              normalDepthData[dst + 2] = rU8;
              normalDepthData[dst + 3] = Math.round(clamp(z, 0, 1) * 255);
            }
          }
        }
      }

      if (padding > 0) {
        dilateTileAlpha1Px(albedoAlphaData, normalDepthData, atlasSize, ox, oy, tileSize);
      }
    }
  }

  return { atlasSize, albedoAlphaData, normalDepthData };
}

function buildOrthoCameraForCell(center, radius, dir) {
  const dist = radius * 2.5;
  const near = radius * 0.5;
  const far = radius * 4.5;
  const eye = [center[0] + dir[0] * dist, center[1] + dir[1] * dist, center[2] + dir[2] * dist];
  const up = safeUpForDir(dir);
  const view = mat4.lookAt(eye, center, up, new Float32Array(16));
  // WebGPU Reversed-Z orthographic projection (`near -> 1`, `far -> 0`)
  const projReversedZ = new Float32Array(16);
  const invR = 1 / Math.max(radius, 1e-5);
  const invSpan = 1 / Math.max(far - near, 1e-4);
  projReversedZ[0] = invR;
  projReversedZ[5] = invR;
  projReversedZ[10] = invSpan;
  projReversedZ[14] = far * invSpan;
  projReversedZ[15] = 1;
  const viewProjReversedZ = mat4.multiply(projReversedZ, view, new Float32Array(16));
  return { eye, pos: eye, target: center, up, near, far, view, projReversedZ, viewProjReversedZ };
}

function unwrapRenderer(rendererOrViewer) {
  if (!rendererOrViewer || typeof rendererOrViewer !== 'object') return null;
  if ('renderer' in rendererOrViewer && rendererOrViewer.renderer) return rendererOrViewer.renderer;
  return rendererOrViewer;
}

const PACK_PIPE_CACHE = /* @__PURE__ */ new WeakMap();
function getPackPipeline(device) {
  let st = PACK_PIPE_CACHE.get(device);
  if (st) return st;
  const C = GPUShaderStage.COMPUTE;
  const bgl = device.createBindGroupLayout({
    label: 'impostor-pack-bgl',
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 3, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
      { binding: 5, visibility: C, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  });
  const pipe = device.createComputePipeline({
    label: 'impostor-pack-cell',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    compute: { module: device.createShaderModule({ label: 'impostor-pack-wgsl', code: IMPOSTOR_PACK_CELL_WGSL }), entryPoint: 'cs_pack_impostor_cell' },
  });
  st = { bgl, pipe };
  PACK_PIPE_CACHE.set(device, st);
  return st;
}

// ============================================================================
// 4. Runtime Helpers: Quad Mesh, Material Descriptor, CPU Reference & Serialization
// ============================================================================

/** Build a centered 2-triangle billboard `MeshData` sized to `2 * asset.radius`. */
export function createImpostorQuadMesh(asset) {
  const r = Math.max(Number(asset?.radius ?? 1), 1e-4);
  const positions = new Float32Array([
    -r, -r, 0,
     r, -r, 0,
     r,  r, 0,
    -r,  r, 0,
  ]);
  const normals = new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]);
  const uvs = new Float32Array([
    0, 1,
    1, 1,
    1, 0,
    0, 0,
  ]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  return {
    positions,
    normals,
    uvs,
    indices,
    bounds: computeBounds(positions),
    vertexCount: 4,
    indexCount: 6,
  };
}

/**
 * Create a Gelatin-compatible runtime impostor material descriptor wired to the baked
 * `albedoAlphaTex` and `normalDepthTex` atlases with 3-cell barycentric blend, parallax, and `hashedAlpha`.
 */
export function createImpostorMaterial(asset, opts = {}) {
  const parallaxStrength = Number(opts.parallaxStrength ?? 0.08);
  const alphaCutoff = Number(opts.alphaCutoff ?? 0.35);
  const hashedAlpha = opts.hashedAlpha !== false;
  const lodFade = clamp(Number(opts.lodFade ?? 1.0), 0, 1);
  return {
    type: 'octahedral-impostor',
    doubleSided: true,
    billboard: true,
    hashedAlpha,
    alphaCutoff,
    lodFade,
    parallaxStrength,
    grid: asset.grid,
    tileSize: asset.tileSize,
    hemi: asset.hemi,
    radius: asset.radius,
    center: [...asset.center],
    wgsl: IMPOSTOR_BILLBOARD_WGSL,
    textures: {
      impAlbedoTex: asset.albedoAlphaTex ?? null,
      impNormalDepthTex: asset.normalDepthTex ?? null,
    },
    uniforms: {
      gridParams: [asset.grid, 1 / asset.grid, asset.hemi ? 1 : 0, parallaxStrength],
      lodParams: [asset.radius, alphaCutoff, hashedAlpha ? 1 : 0, lodFade],
      centerOffset: [asset.center[0], asset.center[1], asset.center[2], 0.5 / Math.max(asset.tileSize, 2)],
    },
    impostorAsset: asset,
  };
}

function sampleRgbaBilinear(data, width, height, u, v) {
  const fx = clamp(u, 0, 1) * (width - 1);
  const fy = clamp(v, 0, 1) * (height - 1);
  const x0 = Math.min(width - 1, Math.max(0, Math.floor(fx)));
  const y0 = Math.min(height - 1, Math.max(0, Math.floor(fy)));
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const tx = fx - x0, ty = fy - y0;
  const i00 = (y0 * width + x0) * 4;
  const i10 = (y0 * width + x1) * 4;
  const i01 = (y1 * width + x0) * 4;
  const i11 = (y1 * width + x1) * 4;
  const out = [0, 0, 0, 0];
  for (let c = 0; c < 4; c++) {
    const top = data[i00 + c] * (1 - tx) + data[i10 + c] * tx;
    const bot = data[i01 + c] * (1 - tx) + data[i11 + c] * tx;
    out[c] = (top * (1 - ty) + bot * ty) / 255;
  }
  return out;
}

/**
 * Exact CPU reference sampler matching `IMPOSTOR_BILLBOARD_WGSL` 3-cell barycentric interpolation
 * + depth-guided parallax shift (for offline verification, PSNR validation, and Software fallback).
 */
export function sampleOctahedralImpostorCpu(asset, viewDir, uvLocal, opts = {}) {
  const { albedoAlphaData, normalDepthData, grid, tileSize, hemi } = asset;
  if (!albedoAlphaData || !normalDepthData) {
    return { albedo: [0, 0, 0], alpha: 0, normal: [0, 1, 0], roughness: 0.7, depth: 0.5 };
  }
  const atlasSize = grid * tileSize;
  const invG = 1 / grid;
  const inset = 0.5 / Math.max(tileSize, 2);
  const parallax = Number(opts.parallaxStrength ?? 0.08);
  const vDir = vec3.normalize(viewDir);
  const bw = computeOctahedralBlendWeights(vDir, grid, hemi);

  let r = 0, g = 0, b = 0, a = 0;
  let nx = 0, ny = 0, nz = 0, rough = 0, depth = 0;
  const tmpN = [0, 1, 0];

  for (let k = 0; k < 3; k++) {
    const w = bw.weights[k];
    if (w <= 1e-6) continue;
    const [cx, cy] = bw.cells[k];
    const cDir = bw.dirs[k];
    const { right, up } = buildViewBasis(cDir);

    const lu0 = clamp(uvLocal[0], inset, 1 - inset);
    const lv0 = clamp(uvLocal[1], inset, 1 - inset);
    const nd0 = sampleRgbaBilinear(normalDepthData, atlasSize, atlasSize, (cx + lu0) * invG, (cy + lv0) * invG);

    const dvx = vDir[0] - cDir[0], dvy = vDir[1] - cDir[1], dvz = vDir[2] - cDir[2];
    const pScale = (nd0[3] - 0.5) * parallax;
    const lu = clamp(uvLocal[0] + (dvx * right[0] + dvy * right[1] + dvz * right[2]) * pScale, inset, 1 - inset);
    const lv = clamp(uvLocal[1] - (dvx * up[0] + dvy * up[1] + dvz * up[2]) * pScale, inset, 1 - inset);
    const au = (cx + lu) * invG;
    const av = (cy + lv) * invG;

    const alb = sampleRgbaBilinear(albedoAlphaData, atlasSize, atlasSize, au, av);
    const nd = sampleRgbaBilinear(normalDepthData, atlasSize, atlasSize, au, av);
    octDecodeNormal(nd[0], nd[1], tmpN);

    r += alb[0] * w; g += alb[1] * w; b += alb[2] * w; a += alb[3] * w;
    nx += tmpN[0] * w; ny += tmpN[1] * w; nz += tmpN[2] * w;
    rough += nd[2] * w;
    depth += nd[3] * w;
  }
  const nLen = Math.hypot(nx, ny, nz) || 1;
  return {
    albedo: [r, g, b],
    alpha: clamp(a, 0, 1),
    normal: [nx / nLen, ny / nLen, nz / nLen],
    roughness: clamp(rough, 0.04, 1),
    depth: clamp(depth, 0, 1),
  };
}

function makeImpostorAsset({
  albedoAlphaTex,
  normalDepthTex,
  albedoAlphaData,
  normalDepthData,
  grid,
  tileSize,
  hemi,
  radius,
  center,
  captureMode,
  mrtCalls,
  format = 'rgba8unorm',
}) {
  let destroyed = false;
  const asset = {
    albedoAlphaTex,
    normalDepthTex,
    albedoAlphaData,
    normalDepthData,
    grid,
    tileSize,
    atlasSize: grid * tileSize,
    hemi,
    radius,
    center: [...center],
    format,
    captureMode,
    mrtCalls,
    createMaterial(matOpts = {}) {
      return createImpostorMaterial(asset, matOpts);
    },
    createQuadMesh() {
      return createImpostorQuadMesh(asset);
    },
    sampleCpu(viewDir, uvLocal, sampleOpts = {}) {
      return sampleOctahedralImpostorCpu(asset, viewDir, uvLocal, sampleOpts);
    },
    serialize() {
      return {
        magic: IMPOSTOR_MAGIC,
        version: 1,
        grid,
        tileSize,
        hemi,
        radius,
        center: [...center],
        format,
        albedoAlphaBytes: albedoAlphaData ? Uint8Array.from(albedoAlphaData) : null,
        normalDepthBytes: normalDepthData ? Uint8Array.from(normalDepthData) : null,
      };
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      try { albedoAlphaTex?.destroy?.(); } catch { /* texture already destroyed */ }
      try { normalDepthTex?.destroy?.(); } catch { /* texture already destroyed */ }
      asset.albedoAlphaTex = null;
      asset.normalDepthTex = null;
    },
  };
  return asset;
}

/** Deserialize a previously serialized `OctahedralImpostorAsset` (optionally uploading to a WebGPU `device`). */
export function deserializeOctahedralImpostor(blob, device = null) {
  if (!blob || blob.magic !== IMPOSTOR_MAGIC) {
    throw new TypeError(`deserializeOctahedralImpostor: expected magic "${IMPOSTOR_MAGIC}"`);
  }
  const rawGrid = Number(blob.grid);
  const rawTile = Number(blob.tileSize);
  if (!Number.isInteger(rawGrid) || rawGrid < 2 || rawGrid > 32) {
    throw new RangeError(`deserializeOctahedralImpostor: grid must be an integer in [2, 32] (got ${blob.grid})`);
  }
  if (!Number.isInteger(rawTile) || rawTile < 8 || rawTile > 512) {
    throw new RangeError(`deserializeOctahedralImpostor: tileSize must be an integer in [8, 512] (got ${blob.tileSize})`);
  }
  const grid = rawGrid;
  const tileSize = rawTile;
  const atlasSize = grid * tileSize;
  const expectedBytes = atlasSize * atlasSize * 4;
  const albedoAlphaData = blob.albedoAlphaBytes != null ? new Uint8Array(blob.albedoAlphaBytes) : null;
  const normalDepthData = blob.normalDepthBytes != null ? new Uint8Array(blob.normalDepthBytes) : null;
  if (!albedoAlphaData || albedoAlphaData.byteLength !== expectedBytes) {
    throw new RangeError(`deserializeOctahedralImpostor: albedoAlphaBytes length ${albedoAlphaData?.byteLength ?? 0} !== expected ${expectedBytes}`);
  }
  if (!normalDepthData || normalDepthData.byteLength !== expectedBytes) {
    throw new RangeError(`deserializeOctahedralImpostor: normalDepthBytes length ${normalDepthData?.byteLength ?? 0} !== expected ${expectedBytes}`);
  }
  const format = blob.format === 'rgba8unorm-srgb' ? 'rgba8unorm-srgb' : 'rgba8unorm';
  let albedoAlphaTex = null;
  let normalDepthTex = null;
  if (device && albedoAlphaData && normalDepthData) {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC;
    albedoAlphaTex = device.createTexture({ label: 'impostor-albedo-alpha', size: [atlasSize, atlasSize, 1], format, usage });
    normalDepthTex = device.createTexture({ label: 'impostor-normal-depth', size: [atlasSize, atlasSize, 1], format: 'rgba8unorm', usage });
    device.queue.writeTexture({ texture: albedoAlphaTex }, albedoAlphaData, { bytesPerRow: atlasSize * 4, rowsPerImage: atlasSize }, [atlasSize, atlasSize, 1]);
    device.queue.writeTexture({ texture: normalDepthTex }, normalDepthData, { bytesPerRow: atlasSize * 4, rowsPerImage: atlasSize }, [atlasSize, atlasSize, 1]);
  }
  return makeImpostorAsset({
    albedoAlphaTex,
    normalDepthTex,
    albedoAlphaData,
    normalDepthData,
    grid,
    tileSize,
    hemi: Boolean(blob.hemi),
    radius: Number(blob.radius) || 1,
    center: blob.center ?? [0, 0, 0],
    format,
    captureMode: 'deserialized',
    mrtCalls: 0,
  });
}

// ============================================================================
// 5. Public Baker: `bakeOctahedralImpostor(renderer, meshOrScene, opts)`
// ============================================================================

/**
 * Bake an octahedral impostor atlas (hemispherical or full-sphere) for a mesh or scene.
 * Uses Wave 5 MRT `renderToTexture` (`albedo` + `normal` + `depth`) when a live WebGPU renderer is
 * supplied for scene capture, and provides a deterministic CPU software rasterizer + GPU texture
 * upload for offline / raw-`MeshData` baking.
 */
export async function bakeOctahedralImpostor(rendererOrViewer, meshOrScene = null, opts = {}) {
  const grid = Math.max(2, Math.min(32, Number(opts.grid ?? 12) | 0));
  const tileSize = Math.max(8, Math.min(512, Number(opts.tileSize ?? 128) | 0));
  const hemi = opts.hemi !== false;
  const padding = Math.max(0, Number(opts.padding ?? 1) | 0);
  const format = opts.format === 'rgba8unorm-srgb' ? 'rgba8unorm-srgb' : 'rgba8unorm';
  const includeDepth = opts.includeDepth !== false;
  const atlasSize = grid * tileSize;

  const renderer = unwrapRenderer(rendererOrViewer);
  const device = renderer?.device ?? null;
  const entries = collectBakeMeshes(meshOrScene, opts.material ?? null);
  const sphere = entries.length > 0
    ? computeBoundingSphere(entries)
    : { center: opts.center ? [...opts.center] : [0, 0, 0], radius: Number(opts.radius ?? 1) };
  const center = opts.center ? [Number(opts.center[0]) || 0, Number(opts.center[1]) || 0, Number(opts.center[2]) || 0] : sphere.center;
  const radius = Math.max(Number(opts.radius ?? sphere.radius) || 1, 1e-4);

  const canUseMrt = Boolean(
    !opts.forceCpu
    && renderer
    && device
    && typeof renderer.renderToTexture === 'function'
    && (opts.useMrt === true || entries.length === 0 || Boolean(meshOrScene?.objects)),
  );

  if (canUseMrt) {
    const atlasUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const albedoAlphaTex = device.createTexture({ label: 'impostor-albedo-alpha', size: [atlasSize, atlasSize, 1], format: 'rgba8unorm', usage: atlasUsage });
    const normalDepthTex = device.createTexture({ label: 'impostor-normal-depth', size: [atlasSize, atlasSize, 1], format: 'rgba8unorm', usage: atlasUsage });
    const albedoView = albedoAlphaTex.createView({ dimension: '2d' });
    const normalView = normalDepthTex.createView({ dimension: '2d' });
    const { bgl, pipe } = getPackPipeline(device);

    const dummyDepth = includeDepth ? null : device.createTexture({
      label: 'impostor-dummy-depth',
      size: [1, 1, 1],
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const dummyDepthView = dummyDepth?.createView({ dimension: '2d' }) ?? null;
    const uniBuf = device.createBuffer({ label: 'impostor-pack-uni', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const uniU32 = new Uint32Array(8);
    const uniF32 = new Float32Array(uniU32.buffer);

    const invG = 1 / Math.max(1, grid - 1);
    const dir = [0, 1, 0];
    let mrtCalls = 0;
    const nearDist = radius * 1.5;
    const farDist = radius * 3.5;

    try {
      for (let gy = 0; gy < grid; gy++) {
        for (let gx = 0; gx < grid; gx++) {
          octahedralUvToDir(gx * invG, gy * invG, hemi, dir);
          const cam = buildOrthoCameraForCell(center, radius, dir);
          const colorAttachments = [
            { aov: 'albedo', format: 'rgba8unorm', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
            { aov: 'normal', format: 'rgba8unorm', clearValue: { r: 0.5, g: 1.0, b: 0.5, a: 0.7 } },
          ];
          if (includeDepth) {
            colorAttachments.push({ aov: 'depth', format: 'r32float', clearValue: { r: farDist, g: 0, b: 0, a: 1 } });
          }
          const mrt = renderer.renderToTexture(cam, 0, {
            width: tileSize,
            height: tileSize,
            colorAttachments,
            excludeIds: opts.excludeIds ?? null,
          });
          mrtCalls++;
          if (mrt?.views?.length >= 2) {
            uniU32[0] = gx * tileSize;
            uniU32[1] = gy * tileSize;
            uniU32[2] = tileSize;
            uniU32[3] = includeDepth && mrt.views[2] ? 1 : 0;
            uniF32[4] = nearDist;
            uniF32[5] = farDist;
            uniF32[6] = radius;
            uniF32[7] = padding;
            device.queue.writeBuffer(uniBuf, 0, uniU32);

            const bg = device.createBindGroup({
              layout: bgl,
              entries: [
                { binding: 0, resource: { buffer: uniBuf } },
                { binding: 1, resource: mrt.views[0] },
                { binding: 2, resource: mrt.views[1] },
                { binding: 3, resource: (includeDepth && mrt.views[2]) ? mrt.views[2] : dummyDepthView },
                { binding: 4, resource: albedoView },
                { binding: 5, resource: normalView },
              ],
            });
            const enc = device.createCommandEncoder({ label: 'impostor-pack-cell-enc' });
            const pass = enc.beginComputePass();
            pass.setPipeline(pipe);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(Math.ceil(tileSize / 8), Math.ceil(tileSize / 8), 1);
            pass.end();
            device.queue.submit([enc.finish()]);
            mrt.destroy?.();
          }
        }
      }
    } finally {
      try { uniBuf.destroy(); } catch { /* already destroyed */ }
      try { dummyDepth?.destroy?.(); } catch { /* already destroyed */ }
    }

    // Also compute CPU mirror if raw mesh entries were provided and caller wants serializable bytes
    const cpuMirror = opts.keepCpuBytes && entries.length > 0
      ? bakeOctahedralImpostorCpu(entries, center, radius, { grid, tileSize, hemi, padding })
      : null;

    return makeImpostorAsset({
      albedoAlphaTex,
      normalDepthTex,
      albedoAlphaData: cpuMirror?.albedoAlphaData ?? null,
      normalDepthData: cpuMirror?.normalDepthData ?? null,
      grid,
      tileSize,
      hemi,
      radius,
      center,
      format,
      captureMode: 'mrt-gpu',
      mrtCalls,
    });
  }

  // Deterministic CPU orthographic rasterizer path (offline baking or direct MeshData bake)
  const cpu = bakeOctahedralImpostorCpu(entries, center, radius, { grid, tileSize, hemi, padding });
  let albedoAlphaTex = null;
  let normalDepthTex = null;
  if (device) {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC;
    albedoAlphaTex = device.createTexture({ label: 'impostor-albedo-alpha', size: [atlasSize, atlasSize, 1], format, usage });
    normalDepthTex = device.createTexture({ label: 'impostor-normal-depth', size: [atlasSize, atlasSize, 1], format: 'rgba8unorm', usage });
    device.queue.writeTexture({ texture: albedoAlphaTex }, cpu.albedoAlphaData, { bytesPerRow: atlasSize * 4, rowsPerImage: atlasSize }, [atlasSize, atlasSize, 1]);
    device.queue.writeTexture({ texture: normalDepthTex }, cpu.normalDepthData, { bytesPerRow: atlasSize * 4, rowsPerImage: atlasSize }, [atlasSize, atlasSize, 1]);
  }

  return makeImpostorAsset({
    albedoAlphaTex,
    normalDepthTex,
    albedoAlphaData: cpu.albedoAlphaData,
    normalDepthData: cpu.normalDepthData,
    grid,
    tileSize,
    hemi,
    radius,
    center,
    format,
    captureMode: device ? 'cpu-uploaded' : 'cpu',
    mrtCalls: 0,
  });
}
