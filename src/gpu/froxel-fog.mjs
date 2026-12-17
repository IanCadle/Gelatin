// @gelatin/engine/gpu/froxel-fog — 160x90x64 3D rgba16float Froxel Volumetric Fog
// Temporal media/light injection + analytical front-to-back exponential transmittance integration.
// Strictly WebGPU 1.0 legal: 0 workgroup shared bytes (<= 16 KB), rgba16float 3D storage textures.

export const FROXEL_GRID = /* @__PURE__ */ Object.freeze({ width: 160, height: 90, depth: 64 });

/** Exponential Z-slice distribution matching Hillaire (2015) Frostbite volumetric fog. */
export function froxelSliceToLinearZ(slice, depthSlices = 64, nearZ = 0.1, maxDistance = 120.0) {
  const n = Math.max(nearZ, 0.01);
  const f = Math.max(maxDistance, n + 1.0);
  const t = Math.max(0, Math.min(1, slice / Math.max(depthSlices, 1)));
  return n * Math.pow(f / n, t);
}

export function froxelLinearZToSlice(linearZ, depthSlices = 64, nearZ = 0.1, maxDistance = 120.0) {
  const n = Math.max(nearZ, 0.01);
  const f = Math.max(maxDistance, n + 1.0);
  const z = Math.max(n, Math.min(f, linearZ));
  return (Math.log(z / n) / Math.log(f / n)) * depthSlices;
}

export const FROXEL_INJECT_WGSL = `
struct FroxelUniforms {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  camPosTime: vec4f,
  sunDirPower: vec4f,
  sunColor: vec4f,
  ambientColor: vec4f,
  fogColorDensity: vec4f,
  gridDims: vec4u,
  nearMaxFalloffG: vec4f,
  blendJitter: vec4f,
};

@group(0) @binding(0) var<uniform> u_fx: FroxelUniforms;
@group(0) @binding(1) var prevMediaTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var dstMediaTex: texture_storage_3d<rgba16float, write>;

const INV_FOUR_PI: f32 = 0.07957747;

fn hgPhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
  return INV_FOUR_PI * (1.0 - g2) / (denom * sqrt(denom));
}

fn sliceToLinZ(s: f32, depthF: f32, n: f32, f: f32) -> f32 {
  return n * pow(f / max(n, 1e-4), clamp(s / max(depthF, 1.0), 0.0, 1.0));
}

fn linZToNormSlice(z: f32, n: f32, f: f32) -> f32 {
  return clamp(log(max(z, n) / max(n, 1e-4)) / max(log(f / max(n, 1e-4)), 1e-4), 0.0, 1.0);
}

fn hash31(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn noise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let n00 = mix(hash31(i + vec3f(0.0, 0.0, 0.0)), hash31(i + vec3f(1.0, 0.0, 0.0)), u.x);
  let n10 = mix(hash31(i + vec3f(0.0, 1.0, 0.0)), hash31(i + vec3f(1.0, 1.0, 0.0)), u.x);
  let n01 = mix(hash31(i + vec3f(0.0, 0.0, 1.0)), hash31(i + vec3f(1.0, 0.0, 1.0)), u.x);
  let n11 = mix(hash31(i + vec3f(0.0, 1.0, 1.0)), hash31(i + vec3f(1.0, 1.0, 1.0)), u.x);
  return mix(mix(n00, n10, u.y), mix(n01, n11, u.y), u.z);
}

fn froxelRayDir(uv: vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let nearH = u_fx.invViewProj * vec4f(ndc, 1.0, 1.0);
  let farH = u_fx.invViewProj * vec4f(ndc, 0.001, 1.0);
  return normalize(farH.xyz / max(farH.w, 1e-6) - nearH.xyz / max(nearH.w, 1e-6));
}

fn froxelCamFwd() -> vec3f {
  let nearH = u_fx.invViewProj * vec4f(0.0, 0.0, 1.0, 1.0);
  let farH = u_fx.invViewProj * vec4f(0.0, 0.0, 0.001, 1.0);
  return normalize(farH.xyz / max(farH.w, 1e-6) - nearH.xyz / max(nearH.w, 1e-6));
}

fn froxelWorldPos(uv: vec2f, linZ: f32, n: f32, f: f32) -> vec3f {
  let rayDir = froxelRayDir(uv);
  let camFwd = froxelCamFwd();
  let cosTheta = max(dot(rayDir, camFwd), 0.15);
  let rayT = linZ / cosTheta;
  return u_fx.camPosTime.xyz + rayDir * clamp(rayT, n, f / cosTheta);
}

@compute @workgroup_size(4, 4, 4)
fn cs_froxel_inject(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_fx.gridDims.x || gid.y >= u_fx.gridDims.y || gid.z >= u_fx.gridDims.z) { return; }

  let dimsF = vec3f(u_fx.gridDims.xyz);
  let zJitter = u_fx.blendJitter.y;
  let uv = (vec2f(gid.xy) + 0.5) / dimsF.xy;
  let n = max(u_fx.nearMaxFalloffG.x, 0.01);
  let maxDist = max(u_fx.nearMaxFalloffG.y, n + 1.0);
  let linZ = sliceToLinZ(f32(gid.z) + 0.5 + zJitter, dimsF.z, n, maxDist);
  let wp = froxelWorldPos(uv, linZ, n, maxDist);

  let baseDensity = max(u_fx.fogColorDensity.w, 0.0);
  let heightFalloff = max(u_fx.nearMaxFalloffG.z, 0.001);
  let heightFactor = exp(-max(wp.y, 0.0) * heightFalloff);
  let wisp = 0.72 + 0.28 * noise3(wp * 0.08 + vec3f(u_fx.camPosTime.w * 0.12, 0.0, u_fx.camPosTime.w * 0.07));
  let sigmaT = baseDensity * heightFactor * wisp;

  let viewDir = normalize(wp - u_fx.camPosTime.xyz);
  let sunDir = normalize(u_fx.sunDirPower.xyz);
  let phase = hgPhase(dot(viewDir, sunDir), clamp(u_fx.nearMaxFalloffG.w, -0.85, 0.85));
  let sunScat = u_fx.sunColor.rgb * (u_fx.sunDirPower.w * phase);
  let ambScat = u_fx.ambientColor.rgb * INV_FOUR_PI;
  let inScat = (sunScat + ambScat) * u_fx.fogColorDensity.rgb * sigmaT;
  var cur = vec4f(max(inScat, vec3f(0.0)), sigmaT);

  // Temporal reprojection into previous 3D froxel volume.
  let tBlend = u_fx.blendJitter.x;
  if (tBlend > 0.001) {
    let prevH = u_fx.prevViewProj * vec4f(wp, 1.0);
    if (prevH.w > 1e-4) {
      let prevNdc = prevH.xyz / prevH.w;
      let prevUv = vec2f(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let prevW = linZToNormSlice(prevH.w, n, maxDist);
      if (prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0 && prevW >= 0.0 && prevW <= 1.0) {
        let prev = textureSampleLevel(prevMediaTex, linSamp, vec3f(prevUv, prevW), 0.0);
        cur = mix(cur, prev, clamp(tBlend, 0.0, 0.95));
      }
    }
  }

  textureStore(dstMediaTex, vec3i(gid), cur);
}
`;

export const FROXEL_INTEGRATE_WGSL = `
struct FroxelUniforms {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  camPosTime: vec4f,
  sunDirPower: vec4f,
  sunColor: vec4f,
  ambientColor: vec4f,
  fogColorDensity: vec4f,
  gridDims: vec4u,
  nearMaxFalloffG: vec4f,
  blendJitter: vec4f,
};

@group(0) @binding(0) var<uniform> u_fx: FroxelUniforms;
@group(0) @binding(1) var mediaTex: texture_3d<f32>;
@group(0) @binding(2) var dstIntegratedTex: texture_storage_3d<rgba16float, write>;

fn sliceEdgeZ(s: u32, depthF: f32, n: f32, f: f32) -> f32 {
  return n * pow(f / max(n, 1e-4), f32(s) / max(depthF, 1.0));
}

fn froxelInvCos(uv: vec2f) -> f32 {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let nH = u_fx.invViewProj * vec4f(ndc, 1.0, 1.0);
  let fH = u_fx.invViewProj * vec4f(ndc, 0.001, 1.0);
  let rayDir = normalize(fH.xyz / max(fH.w, 1e-6) - nH.xyz / max(nH.w, 1e-6));
  let cnH = u_fx.invViewProj * vec4f(0.0, 0.0, 1.0, 1.0);
  let cfH = u_fx.invViewProj * vec4f(0.0, 0.0, 0.001, 1.0);
  let camFwd = normalize(cfH.xyz / max(cfH.w, 1e-6) - cnH.xyz / max(cnH.w, 1e-6));
  return 1.0 / max(dot(rayDir, camFwd), 0.15);
}

@compute @workgroup_size(8, 8, 1)
fn cs_froxel_integrate(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_fx.gridDims.x || gid.y >= u_fx.gridDims.y) { return; }

  let depthN = u_fx.gridDims.z;
  let depthF = f32(depthN);
  let n = max(u_fx.nearMaxFalloffG.x, 0.01);
  let maxDist = max(u_fx.nearMaxFalloffG.y, n + 1.0);
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_fx.gridDims.xy);
  // Physical ray distance per view-Z slice scales by 1/cos(theta) off-axis.
  let invCos = froxelInvCos(uv);

  var accumScat = vec3f(0.0);
  var accumTrans: f32 = 1.0;

  for (var z: u32 = 0u; z < depthN; z++) {
    let media = textureLoad(mediaTex, vec3i(i32(gid.x), i32(gid.y), i32(z)), 0);
    let inScat = max(media.rgb, vec3f(0.0));
    let sigmaT = max(media.a, 0.0);

    let z0 = sliceEdgeZ(z, depthF, n, maxDist);
    let z1 = sliceEdgeZ(z + 1u, depthF, n, maxDist);
    let stepLen = max((z1 - z0) * invCos, 1e-4);

    let sliceTrans = exp(-sigmaT * stepLen);
    let sliceScat = select(inScat * stepLen, (inScat - inScat * sliceTrans) / sigmaT, sigmaT > 1e-5);
    accumScat += accumTrans * sliceScat;
    accumTrans *= sliceTrans;

    textureStore(dstIntegratedTex, vec3i(i32(gid.x), i32(gid.y), i32(z)), vec4f(accumScat, accumTrans));
  }
}
`;

export const FROXEL_SAMPLE_WGSL = `
fn sampleFroxelFog(
  screenUv: vec2f,
  linearZ: f32,
  nearZ: f32,
  maxDist: f32,
  froxelTex: texture_3d<f32>,
  linSamp: sampler
) -> vec4f {
  let n = max(nearZ, 0.01);
  let f = max(maxDist, n + 1.0);
  let w = clamp(log(max(linearZ, n) / n) / max(log(f / n), 1e-4), 0.0, 1.0);
  return textureSampleLevel(froxelTex, linSamp, vec3f(clamp(screenUv, vec2f(0.001), vec2f(0.999)), w), 0.0);
}

fn applyFroxelFog(
  sceneColor: vec3f,
  screenUv: vec2f,
  linearZ: f32,
  nearZ: f32,
  maxDist: f32,
  froxelTex: texture_3d<f32>,
  linSamp: sampler
) -> vec3f {
  let fog = sampleFroxelFog(screenUv, linearZ, nearZ, maxDist, froxelTex, linSamp);
  return max(sceneColor * clamp(fog.a, 0.0, 1.0) + max(fog.rgb, vec3f(0.0)), vec3f(0.0));
}
`;

export const FROXEL_APPLY_WGSL = `
struct FroxelApplyUniforms {
  depthRange: vec4f, // x=nearZ, y=farZ, z=maxDist, w=0
  screenDims: vec4f, // x=fullW, y=fullH, z=drsW, w=drsH
};
struct FroxelVsOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
};
@group(0) @binding(0) var<uniform> u_fa: FroxelApplyUniforms;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var froxelTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
${FROXEL_SAMPLE_WGSL}
fn rzLinFx(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}
@vertex fn vs_froxel_apply(@builtin(vertex_index) v: u32) -> FroxelVsOut {
  let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
  return FroxelVsOut(vec4f(p, 0.0, 1.0), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
@fragment fn fs_froxel_apply(i: FroxelVsOut) -> @location(0) vec4f {
  let mx = vec2i(max(u_fa.screenDims.xy, vec2f(1.0))) - vec2i(1);
  let px = clamp(vec2i(i.clip.xy), vec2i(0), mx);
  let d0 = textureLoad(depthTex, px, 0);
  let n = max(u_fa.depthRange.x, 0.01);
  let f = max(u_fa.depthRange.y, n + 1.0);
  let maxD = max(u_fa.depthRange.z, n + 1.0);
  let linZ = select(maxD, rzLinFx(d0, n, f), d0 > 1e-6);
  let fog = sampleFroxelFog(i.uv, linZ, n, maxD, froxelTex, linSamp);
  return vec4f(max(fog.rgb, vec3f(0.0)), clamp(fog.a, 0.0, 1.0));
}
`;

const UNIFORM_BYTES = 256;

export class FroxelFogPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.width = Math.max(16, (opts.width ?? FROXEL_GRID.width) | 0);
    this.height = Math.max(16, (opts.height ?? FROXEL_GRID.height) | 0);
    this.depth = Math.max(8, (opts.depth ?? FROXEL_GRID.depth) | 0);
    this.maxDistance = opts.maxDistance ?? 120.0;
    this.density = opts.density ?? 0.015;
    this.heightFalloff = opts.heightFalloff ?? 0.08;
    this.anisotropy = opts.anisotropy ?? 0.55;
    this.temporalBlend = opts.temporalBlend ?? 0.88;
    this.historyIdx = 0;
    this.hasHistory = false;
    this.frameIndex = 0;

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this.uniBuf = device.createBuffer({
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniData = new ArrayBuffer(UNIFORM_BYTES);

    const USAGE_3D = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.mediaTex = [
      device.createTexture({ dimension: '3d', size: [this.width, this.height, this.depth], format: 'rgba16float', usage: USAGE_3D }),
      device.createTexture({ dimension: '3d', size: [this.width, this.height, this.depth], format: 'rgba16float', usage: USAGE_3D }),
    ];
    this.mediaView = this.mediaTex.map((t) => t.createView({ dimension: '3d' }));
    this.integratedTex = device.createTexture({
      dimension: '3d',
      size: [this.width, this.height, this.depth],
      format: 'rgba16float',
      usage: USAGE_3D,
    });
    this.integratedView = this.integratedTex.createView({ dimension: '3d' });

    const C = GPUShaderStage.COMPUTE;
    const sto3d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } };
    this.bglInject = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: C, sampler: { type: 'filtering' } },
        { binding: 3, visibility: C, ...sto3d },
      ],
    });
    this.bglIntegrate = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: C, ...sto3d },
      ],
    });

    this.pInject = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglInject] }),
      compute: { module: device.createShaderModule({ code: FROXEL_INJECT_WGSL }), entryPoint: 'cs_froxel_inject' },
    });
    this.pIntegrate = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglIntegrate] }),
      compute: { module: device.createShaderModule({ code: FROXEL_INTEGRATE_WGSL }), entryPoint: 'cs_froxel_integrate' },
    });

    this.bgInject = [0, 1].map((dstIdx) => device.createBindGroup({
      layout: this.bglInject,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 256 } },
        { binding: 1, resource: this.mediaView[1 - dstIdx] },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: this.mediaView[dstIdx] },
      ],
    }));
    this.bgIntegrate = [0, 1].map((srcIdx) => device.createBindGroup({
      layout: this.bglIntegrate,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 256 } },
        { binding: 1, resource: this.mediaView[srcIdx] },
        { binding: 2, resource: this.integratedView },
      ],
    }));
    this.applyUniBuf = null;
    this.applyUniF32 = new Float32Array(8);
    this.bglApply = null;
    this.pApply = null;
  }

  _ensureApplyPass() {
    if (this.pApply || this.disposed) return;
    const d = this.device, F = GPUShaderStage.FRAGMENT;
    this.applyUniBuf = d.createBuffer({ label: 'froxel-apply-uni', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bglApply = d.createBindGroupLayout({
      label: 'froxel-apply-bgl',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 3, visibility: F, sampler: { type: 'filtering' } },
      ],
    });
    const mod = d.createShaderModule({ label: 'froxel-apply-wgsl', code: FROXEL_APPLY_WGSL });
    this.pApply = d.createRenderPipeline({
      label: 'froxel-apply-pipe',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.bglApply] }),
      vertex: { module: mod, entryPoint: 'vs_froxel_apply' },
      fragment: {
        module: mod,
        entryPoint: 'fs_froxel_apply',
        targets: [{
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  executeApply(encoder, { targetView, depthView, width, height, drsW = width, drsH = height, near = 0.1, far = 1000.0, maxDistance = this.maxDistance }) {
    if (this.disposed || !targetView || !depthView) return 0;
    this._ensureApplyPass();
    const u = this.applyUniF32;
    u[0] = near; u[1] = far; u[2] = maxDistance; u[3] = 0;
    u[4] = width; u[5] = height; u[6] = drsW; u[7] = drsH;
    this.device.queue.writeBuffer(this.applyUniBuf, 0, u);
    const bg = this.device.createBindGroup({
      layout: this.bglApply,
      entries: [
        { binding: 0, resource: { buffer: this.applyUniBuf, offset: 0, size: 32 } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: this.integratedView },
        { binding: 3, resource: this.sampler },
      ],
    });
    const pass = encoder.beginRenderPass({
      label: 'post-froxel-apply',
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(this.pApply);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    return 1;
  }

  resetHistory() {
    this.hasHistory = false;
  }

  execute(encoder, params = {}) {
    if (this.disposed) return null;
    const f32 = new Float32Array(this.uniData, 0, 60);
    const u32 = new Uint32Array(this.uniData, 0, 60);
    if (params.invViewProj) f32.set(params.invViewProj, 0);
    if (params.prevViewProj) f32.set(params.prevViewProj, 16);
    const cam = params.camPos ?? [0, 2, 0];
    f32[32] = cam[0]; f32[33] = cam[1]; f32[34] = cam[2]; f32[35] = params.time ?? 0;
    const sunDir = params.sunDir ?? [0.4, 0.6, 0.7];
    f32[36] = sunDir[0]; f32[37] = sunDir[1]; f32[38] = sunDir[2]; f32[39] = params.sunPower ?? 4.0;
    const sunCol = params.sunColor ?? [1.0, 0.94, 0.84];
    f32[40] = sunCol[0]; f32[41] = sunCol[1]; f32[42] = sunCol[2]; f32[43] = 1.0;
    const ambCol = params.ambientColor ?? [0.22, 0.3, 0.45];
    f32[44] = ambCol[0]; f32[45] = ambCol[1]; f32[46] = ambCol[2]; f32[47] = 1.0;
    const fogCol = params.fogColor ?? [0.85, 0.9, 0.96];
    f32[48] = fogCol[0]; f32[49] = fogCol[1]; f32[50] = fogCol[2]; f32[51] = params.density ?? this.density;
    u32[52] = this.width; u32[53] = this.height; u32[54] = this.depth; u32[55] = 0;
    f32[56] = params.near ?? 0.1;
    f32[57] = params.maxDistance ?? this.maxDistance;
    f32[58] = params.heightFalloff ?? this.heightFalloff;
    f32[59] = params.anisotropy ?? this.anisotropy;
    // Note: blendJitter resides at float offset 60..63 (byte 240..255) — wait: FroxelUniforms has 60 floats = 240 bytes, let's check struct size!
    // Struct FroxelUniforms: 2*mat4(32) + 5*vec4f(20) + vec4u(4) + 2*vec4f(8) = 64 floats = 256 bytes!
    const f64 = new Float32Array(this.uniData, 0, 64);
    const frame = params.frameIndex ?? this.frameIndex++;
    const jitter = ((frame * 0.61803399) % 1) - 0.5;
    f64[60] = (this.hasHistory && !params.reset) ? (params.temporalBlend ?? this.temporalBlend) : 0.0;
    f64[61] = jitter * 0.5;
    f64[62] = 0;
    f64[63] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const dstIdx = 1 - this.historyIdx;
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pInject);
    pass.setBindGroup(0, this.bgInject[dstIdx]);
    pass.dispatchWorkgroups(Math.ceil(this.width / 4), Math.ceil(this.height / 4), Math.ceil(this.depth / 4));

    pass.setPipeline(this.pIntegrate);
    pass.setBindGroup(0, this.bgIntegrate[dstIdx]);
    pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
    pass.end();

    this.historyIdx = dstIdx;
    this.hasHistory = true;
    return {
      volumeView: this.integratedView,
      sampler: this.sampler,
      width: this.width,
      height: this.height,
      depth: this.depth,
      maxDistance: params.maxDistance ?? this.maxDistance,
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.mediaTex[0], this.mediaTex[1], this.integratedTex, this.uniBuf, this.applyUniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}
