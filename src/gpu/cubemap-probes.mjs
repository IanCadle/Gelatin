// @gelatin/engine/gpu/cubemap-probes — Lazy Wave 5 MRT `renderToTexture`, Right-Handed 6-Face `renderToCubemap` + FIS PMREM,
// and Live BPCEM Reflection Probe Octahedral Atlas Baker (`0 B` in eager `/gpu` bundle).
import { clamp, mat4 } from '../core/index.mjs';
import { COMMON_WGSL, G1_I, PBR_FS_CORE, PBR_GROUP0_BINDINGS_WGSL, V_COL } from './shaders-core.mjs';
import { prefilterCubemapTexture } from './hdri.mjs';

const YFLIP_CACHE = /* @__PURE__ */ new WeakMap();
const OCT_CACHE = /* @__PURE__ */ new WeakMap();
const MRT_CACHE = /* @__PURE__ */ new WeakMap();

/**
 * Right-handed WebGPU `texture_cube` face cameras (`det = +1`, CCW culling intact!) paired with a post-render Y-flip blit
 * (`srcY = size - 1 - dstY`) so every texel `(u, v)` matches `faceDirCube(face, u, v)` in `hdri.mjs` to `< 1e-6`:
 *   0 (+X): (1, -v, -u)   1 (-X): (-1, -v, +u)
 *   2 (+Y): (+u, 1, +v)   3 (-Y): (+u, -1, -v)
 *   4 (+Z): (+u, -v, 1)   5 (-Z): (-u, -v, -1)
 */
export const CUBEMAP_FACES = /* @__PURE__ */ Object.freeze([
  Object.freeze({ name: '+X', dir: Object.freeze([1, 0, 0]), up: Object.freeze([0, -1, 0]) }),
  Object.freeze({ name: '-X', dir: Object.freeze([-1, 0, 0]), up: Object.freeze([0, -1, 0]) }),
  Object.freeze({ name: '+Y', dir: Object.freeze([0, 1, 0]), up: Object.freeze([0, 0, 1]) }),
  Object.freeze({ name: '-Y', dir: Object.freeze([0, -1, 0]), up: Object.freeze([0, 0, -1]) }),
  Object.freeze({ name: '+Z', dir: Object.freeze([0, 0, 1]), up: Object.freeze([0, -1, 0]) }),
  Object.freeze({ name: '-Z', dir: Object.freeze([0, 0, -1]), up: Object.freeze([0, -1, 0]) }),
]);

/** Fullscreen Y-flip blit matching both `rgba16float` and `rgba8unorm` cubemap targets (100% WebGPU 1.0 legal). */
export const CUBEMAP_YFLIP_WGSL = `@group(0)@binding(0)var srcFace:texture_2d<f32>;
@group(0)@binding(1)var srcSmp:sampler;
struct YfOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_yflip(@builtin(vertex_index)v:u32)->YfOut{
  let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;
  return YfOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}
@fragment fn fs_yflip(i:YfOut)->@location(0)vec4f{
  return textureSampleLevel(srcFace,srcSmp,vec2f(i.uv.x,1.0-i.uv.y),0.0);
}`;

/** Packs a 6-face cubemap mip level into an octahedral `2d-array` layer (exact inverse of `probeOctUv` in `ssr-probes.mjs`). */
export const CUBE_TO_OCT_ARRAY_WGSL = `struct OctPackParams{dstSize:u32,layerIndex:u32,mipLevel:u32,maxSrcMip:u32};
@group(0)@binding(0)var<uniform>u_op:OctPackParams;
@group(0)@binding(1)var srcCube:texture_cube<f32>;
@group(0)@binding(2)var cubeSamp:sampler;
@group(0)@binding(3)var dstOctArr:texture_storage_2d_array<rgba16float,write>;

fn octUvToDir(uv:vec2f)->vec3f{
  let p=uv*2.0-1.0;
  var n=vec3f(p.x,1.0-abs(p.x)-abs(p.y),p.y);
  if(n.y<0.0){
    let sgn=vec2f(select(-1.0,1.0,n.x>=0.0),select(-1.0,1.0,n.z>=0.0));
    let folded=(vec2f(1.0)-abs(n.zx))*sgn;
    n=vec3f(folded.x,n.y,folded.y);
  }
  return normalize(n);
}

@compute @workgroup_size(8,8,1)
fn cs_cube_to_oct_mip(@builtin(global_invocation_id)gid:vec3u){
  if(gid.x>=u_op.dstSize||gid.y>=u_op.dstSize){return;}
  let uv=(vec2f(gid.xy)+0.5)/f32(u_op.dstSize);
  let d=octUvToDir(uv);
  let lod=f32(min(u_op.mipLevel,u_op.maxSrcMip));
  let col=clamp(textureSampleLevel(srcCube,cubeSamp,d,lod).rgb,vec3f(0.0),vec3f(65000.0));
  textureStore(dstOctArr,vec2i(gid.xy),i32(u_op.layerIndex),vec4f(col,1.0));
}`;

/** Bytes per sample per WebGPU 1.0 Table "Color target formats" (`maxColorAttachmentBytesPerSample <= 32`). */
export const MRT_FORMAT_BPP = /* @__PURE__ */ Object.freeze({
  r8unorm: 1, r8uint: 1, r8sint: 1,
  rg8unorm: 2, rg8uint: 2, rg8sint: 2, r16float: 2, r16uint: 2, r16sint: 2,
  rgba8unorm: 8, 'rgba8unorm-srgb': 8, bgra8unorm: 8, 'bgra8unorm-srgb': 8,
  rgba8uint: 4, rgba8sint: 4,
  rgb10a2unorm: 8, rgb10a2uint: 8, rg11b10ufloat: 8,
  rg16float: 4, rg16uint: 4, rg16sint: 4,
  r32float: 4, r32uint: 4, r32sint: 4,
  rgba16float: 8, rgba16uint: 8, rgba16sint: 8, rg32float: 8, rg32uint: 8, rg32sint: 8,
  rgba32float: 16, rgba32uint: 16, rgba32sint: 16,
});

/** Per-format alignment per WebGPU 1.0 Table "Color target formats" (1 for 8-bit, 2 for 16-bit, 4 for 32-bit/packed). */
export const MRT_FORMAT_ALIGN = /* @__PURE__ */ Object.freeze({
  r8unorm: 1, r8uint: 1, r8sint: 1,
  rg8unorm: 1, rg8uint: 1, rg8sint: 1,
  rgba8unorm: 1, 'rgba8unorm-srgb': 1, bgra8unorm: 1, 'bgra8unorm-srgb': 1, rgba8uint: 1, rgba8sint: 1,
  r16float: 2, r16uint: 2, r16sint: 2, rg16float: 2, rg16uint: 2, rg16sint: 2, rgba16float: 2, rgba16uint: 2, rgba16sint: 2,
  rgb10a2unorm: 4, rgb10a2uint: 4, rg11b10ufloat: 4,
  r32float: 4, r32uint: 4, r32sint: 4, rg32float: 4, rg32uint: 4, rg32sint: 4, rgba32float: 4, rgba32uint: 4, rgba32sint: 4,
});

// Default formats for the 6 built-in AOVs fit in exactly 32 B/sample (8 + 4 + 8 + 2 -> align4=24 + 4 + 4 = 32 B).
const AOV_DEFAULTS = /* @__PURE__ */ Object.freeze({
  beauty: 'rgba16float',
  normal: 'rg16float',
  albedo: 'rgba8unorm',
  roughness: 'rg8unorm',
  depth: 'r32float',
  pickId: 'r32uint',
});

/**
 * Validates and normalizes `renderToTexture({ colorAttachments })` specs against WebGPU 1.0 baseline limits
 * (`maxColorAttachments <= 8`, `maxColorAttachmentBytesPerSample <= 32`).
 */
export function validateMrtAttachments(device, specs) {
  if (!Array.isArray(specs) || specs.length === 0) {
    throw new RangeError('[Gelatin] renderToTexture colorAttachments must be a non-empty array.');
  }
  const maxAtt = Math.min(8, device?.limits?.maxColorAttachments ?? 8);
  const maxBps = device?.limits?.maxColorAttachmentBytesPerSample ?? 32;
  if (specs.length > maxAtt) {
    throw new RangeError(`[Gelatin] renderToTexture colorAttachments count (${specs.length}) exceeds device limit (${maxAtt}).`);
  }
  let totalBps = 0;
  const normalized = specs.map((raw, i) => {
    const s = raw && typeof raw === 'object' ? raw : {};
    const aov = s.aov ?? (i === 0 ? 'beauty' : 'normal');
    const format = s.format ?? AOV_DEFAULTS[aov] ?? 'rgba16float';
    const bpp = MRT_FORMAT_BPP[format];
    if (!bpp) throw new RangeError(`[Gelatin] renderToTexture unsupported MRT format "${format}" at attachment ${i}.`);
    // Align attachment stride to its WebGPU 1.0 component alignment (1 for 8-bit, 2 for 16-bit, 4 for 32-bit/packed).
    const align = MRT_FORMAT_ALIGN[format] ?? Math.min(4, bpp);
    totalBps = Math.ceil(totalBps / align) * align + bpp;
    return {
      index: i,
      aov,
      format,
      bpp,
      texture: s.texture ?? null,
      view: s.view ?? null,
      loadOp: s.loadOp ?? 'clear',
      clearValue: s.clearValue ?? (aov === 'pickId' ? { r: 0, g: 0, b: 0, a: 0 } : { r: 0, g: 0, b: 0, a: 0 }),
    };
  });
  if (totalBps > maxBps) {
    throw new RangeError(`[Gelatin] renderToTexture colorAttachments require ${totalBps} B/sample, exceeding device limit (${maxBps} B/sample).`);
  }
  return { attachments: normalized, totalBytesPerSample: totalBps };
}

/**
 * Builds a WebGPU 1.0 Naga-valid multi-attachment AOV WGSL shader matching the exact `attachments` layout
 * (supporting `'beauty'`, `'normal'`, `'albedo'`, `'roughness'`, `'depth'`, `'pickId'` in any slot order).
 */
export function buildMrtAovWgsl(attachments) {
  const fields = [];
  const assigns = [];
  for (let i = 0; i < attachments.length; i++) {
    const { aov, format } = attachments[i];
    const isUint = format.endsWith('uint');
    const isSint = format.endsWith('sint');
    const ty = isUint ? 'vec4u' : isSint ? 'vec4i' : 'vec4f';
    fields.push(`@location(${i}) c${i}: ${ty}`);
    if (aov === 'pickId') {
      assigns.push(isUint
        ? `out.c${i} = vec4u(i.pickId, 0u, 0u, 1u);`
        : isSint
          ? `out.c${i} = vec4i(i32(i.pickId), 0, 0, 1);`
          : `out.c${i} = vec4f(f32(i.pickId), 0.0, 0.0, 1.0);`);
    } else if (aov === 'normal') {
      if (format === 'rg16float' || format === 'rg8unorm') {
        assigns.push(`let _nO = N / max(abs(N.x) + abs(N.y) + abs(N.z), 1e-6); let _nF = select(_nO.xz, (vec2f(1.0) - abs(_nO.zx)) * vec2f(select(-1.0, 1.0, _nO.x >= 0.0), select(-1.0, 1.0, _nO.z >= 0.0)), _nO.y < 0.0); out.c${i} = vec4f(_nF * 0.5 + 0.5, 0.0, 1.0);`);
      } else {
        assigns.push(`out.c${i} = vec4f(N * 0.5 + 0.5, rough);`);
      }
    } else if (aov === 'albedo') {
      assigns.push(`out.c${i} = vec4f(albedo, alpha);`);
    } else if (aov === 'roughness') {
      assigns.push(`out.c${i} = vec4f(rough, metal, ao, 1.0);`);
    } else if (aov === 'depth') {
      assigns.push(`out.c${i} = vec4f(linDepth, i.clip.z, 0.0, 1.0);`);
    } else {
      assigns.push(`out.c${i} = vec4f(beauty.rgb, beauty.a);`);
    }
  }
  return `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_I}${PBR_FS_CORE}
${V_COL}
@vertex fn vs_mrt(v: VertexInCol, @builtin(instance_index) ii: u32) -> MeshVsOut {
  let n = instances[ii];
  if ((n.ids.z & 1u) == 0u) {
    return MeshVsOut(vec4f(2.0, 2.0, 2.0, 1.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec2f(0.0), vec4f(0.0), vec3f(0.0), 0u, 0u, 0.0, vec4f(1.0), vec2f(0.0), vec4f(0.0));
  }
  let m = materials[n.ids.y];
  let wp = wSway(xPos(n, v.position), v.attr.z, m.windFlags.x, m.windFlags.y, f32(n.ids.w & 1023u) * 0.001, u_frame);
  let wn = safeNormalize(xNrm(n, v.normal), vec3f(0.0, 1.0, 0.0));
  let wt = xTan(n, v.tangent);
  return MeshVsOut(u_frame.viewProj * vec4f(wp, 1.0), wp, wn, v.uv, v.attr, wp, n.ids.y, n.ids.x, f32(n.ids.w & 1023u) * 0.001, v.vCol, v.uv1, wt);
}
struct MrtOut { ${fields.join(', ')} };
@fragment fn fs_mrt(i: MeshVsOut, @builtin(front_facing) ff: bool) -> MrtOut {
  let beauty = evalPbrCore(i, ff, true, true);
  let m = materials[i.materialId];
  let N = safeNormalize(i.worldNorm, vec3f(0.0, 1.0, 0.0)) * select(1.0, -1.0, !ff);
  let albedo = m.baseColorRough.rgb * i.vCol.rgb;
  let rough = clamp(m.baseColorRough.a, 0.04, 1.0);
  let metal = clamp(m.metalClearcoat.x, 0.0, 1.0);
  let ao = clamp(i.attr.y, 0.0, 1.0);
  let alpha = beauty.a;
  let nearP = u_frame.camRightNear.w;
  let farP = u_frame.camUpFar.w;
  let wRow = vec3f(u_frame.viewProj[0].w, u_frame.viewProj[1].w, u_frame.viewProj[2].w);
  let isOrtho = dot(wRow, wRow) < 1e-8;
  let perspDepth = (nearP * farP) / max(nearP + i.clip.z * (farP - nearP), 1e-6);
  let orthoDepth = mix(farP, nearP, i.clip.z);
  let linDepth = select(perspDepth, orthoDepth, isOrtho);
  var out: MrtOut;
  ${assigns.join('\n  ')}
  return out;
}`;
}

function getYflipState(device, format) {
  let st = YFLIP_CACHE.get(device);
  if (!st) {
    const mod = device.createShaderModule({ label: 'cubemap-yflip', code: CUBEMAP_YFLIP_WGSL });
    const bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    st = { mod, bgl, layout, sampler, pipes: new Map() };
    YFLIP_CACHE.set(device, st);
  }
  let pipe = st.pipes.get(format);
  if (!pipe) {
    pipe = device.createRenderPipeline({
      label: `cubemap-yflip-${format}`,
      layout: st.layout,
      vertex: { module: st.mod, entryPoint: 'vs_yflip' },
      fragment: { module: st.mod, entryPoint: 'fs_yflip', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    st.pipes.set(format, pipe);
  }
  return { pipe, bgl: st.bgl, sampler: st.sampler };
}

function getOctPackState(device) {
  let st = OCT_CACHE.get(device);
  if (st) return st;
  const C = GPUShaderStage.COMPUTE;
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: 'cube' } },
      { binding: 2, visibility: C, sampler: { type: 'filtering' } },
      { binding: 3, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } },
    ],
  });
  const pipe = device.createComputePipeline({
    label: 'cube-to-oct-mip',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    compute: { module: device.createShaderModule({ label: 'cube-to-oct-wgsl', code: CUBE_TO_OCT_ARRAY_WGSL }), entryPoint: 'cs_cube_to_oct_mip' },
  });
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
  st = { bgl, pipe, sampler };
  OCT_CACHE.set(device, st);
  return st;
}

const MRT_VB_LAYOUT = /* @__PURE__ */ Object.freeze([
  {
    arrayStride: 48,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
      { shaderLocation: 3, offset: 32, format: 'float32x4' },
    ],
  },
  {
    arrayStride: 16,
    attributes: [
      { shaderLocation: 4, offset: 0, format: 'unorm8x4' },
      { shaderLocation: 5, offset: 4, format: 'float32x2' },
      { shaderLocation: 6, offset: 12, format: 'snorm8x4' },
    ],
  },
]);

function getMrtPipeline(r, attachments, depthFormat) {
  const d = r.device;
  let cache = MRT_CACHE.get(d);
  if (!cache) { cache = new Map(); MRT_CACHE.set(d, cache); }
  const key = `${depthFormat}:${attachments.map((a) => `${a.aov}@${a.format}`).join(',')}`;
  let pipe = cache.get(key);
  if (pipe) return pipe;
  const code = buildMrtAovWgsl(attachments);
  const mod = d.createShaderModule({ label: `mrt-${key}`, code });
  const l = r._pipes.layouts;
  pipe = d.createRenderPipeline({
    label: `mrt-pipe-${key}`,
    layout: d.createPipelineLayout({ bindGroupLayouts: [l.mainScene, l.mi] }),
    vertex: { module: mod, entryPoint: 'vs_mrt', buffers: MRT_VB_LAYOUT },
    fragment: {
      module: mod,
      entryPoint: 'fs_mrt',
      targets: attachments.map((a) => ({ format: a.format })),
    },
    primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'greater-equal' },
  });
  cache.set(key, pipe);
  return pipe;
}

function saveAsideState(r, excludeIds) {
  const w = r._world;
  const excludedRecs = [];
  let savedScatter = null;
  if (excludeIds && w) {
    const exSet = excludeIds instanceof Set ? excludeIds : new Set(excludeIds);
    if (exSet.size > 0) {
      for (const id of exSet) {
        const rec = w.records?.find?.(id);
        if (rec && rec.visible && rec.slot >= 0) {
          w.visibilityChanged(rec, false);
          excludedRecs.push(rec);
        }
      }
      if (excludedRecs.length) w.instances.flush();
      if (w.scatter?.some((sc) => exSet.has(sc.id))) {
        savedScatter = w.scatter;
        w.scatter = w.scatter.filter((sc) => !exSet.has(sc.id));
      }
    }
  }
  const snap = {
    main: r._camera,
    savedTime: r._time,
    savedPrevTime: r._prevTime,
    savedPose: r._lastPose,
    savedHasDepth: r._hasDepth,
    savedSunInvalid: r._sunShadowInvalid,
    savedLocalInvalid: r._localShadowInvalid,
    savedStaticSun: r._staticSunCount,
    savedSunDirty: r._sunShadowDirty,
    savedTaaReset: r._taaReset,
    savedTaaIndex: r._taaIndex,
    savedSunMats: r._sunMatrices?.map?.((m) => m.slice()) ?? null,
    savedActiveSun: r._activeSunCascades,
    steady: r._steadyViewProj?.slice?.() ?? null,
    previous: r._prevViewProj?.slice?.() ?? null,
    prev64: r._prevViewProj64?.slice?.() ?? null,
    excludedRecs,
    savedScatter,
    w,
  };
  r._aside = true;
  r._rttClobberedDepth = false;
  return snap;
}

function restoreAsideState(r, snap) {
  r._aside = false;
  r._part = null;
  if (snap.excludedRecs.length && snap.w) {
    for (const rec of snap.excludedRecs) snap.w.visibilityChanged(rec, true);
    snap.w.instances.flush();
  }
  if (snap.savedScatter && snap.w) snap.w.scatter = snap.savedScatter;
  r._camera = snap.main;
  r._time = snap.savedTime;
  r._prevTime = snap.savedPrevTime;
  r._lastPose = snap.savedPose;
  if (snap.steady && r._steadyViewProj?.set) r._steadyViewProj.set(snap.steady);
  r._prevViewProj = snap.previous;
  r._prevViewProj64 = snap.prev64;
  r._hasDepth = r._rttClobberedDepth ? false : snap.savedHasDepth;
  r._rttClobberedDepth = false;
  r._sunShadowInvalid = snap.savedSunInvalid;
  r._localShadowInvalid = snap.savedLocalInvalid;
  r._staticSunCount = snap.savedStaticSun;
  r._sunShadowDirty = snap.savedSunDirty;
  r._taaReset = snap.savedTaaReset;
  r._taaIndex = snap.savedTaaIndex;
  if (snap.savedSunMats && r._sunMatrices) {
    for (let k = 0; k < snap.savedSunMats.length && k < r._sunMatrices.length; k++) r._sunMatrices[k]?.set?.(snap.savedSunMats[k]);
  }
  if (snap.savedActiveSun !== undefined) r._activeSunCascades = snap.savedActiveSun;
}

/**
 * Multi-attachment MRT `renderToTexture` (`1..8` targets, `<= 32` B/sample) with full `_aside` isolation,
 * built-in AOV tuple shading (`beauty`, `normal`, `albedo`, `roughness`, `depth`, `pickId`), optional `depthTexture` / `stencil`,
 * and optional caller `draw({ pass, encoder, views, depthView })` callback.
 */
export function runMrtRtt(r, camera, time, opts = {}) {
  const d = r.device;
  const maxDim = d.limits?.maxTextureDimension2D ?? 8192;
  const width = clamp(Math.round(opts.width ?? 512) || 1, 1, maxDim);
  const height = clamp(Math.round(opts.height ?? 512) || 1, 1, maxDim);
  const { attachments } = validateMrtAttachments(d, opts.colorAttachments);
  const depthFormat = opts.stencil ? 'depth24plus-stencil8' : 'depth32float';
  const wantDepth = Boolean(opts.depthTexture);
  const texUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;

  const ownedTex = [];
  const textures = attachments.map((a) => {
    if (a.texture && a.texture.width === width && a.texture.height === height && a.texture.format === a.format) {
      return a.texture;
    }
    const t = d.createTexture({ label: `mrt-${a.aov}-${a.index}`, size: [width, height, 1], format: a.format, usage: texUsage });
    ownedTex.push(t);
    return t;
  });
  const views = attachments.map((a, i) => a.view ?? textures[i].createView({ dimension: '2d' }));

  let depthTex = null;
  let ownsDepth = false;
  if (opts.depthTexture && typeof opts.depthTexture === 'object' && typeof opts.depthTexture.createView === 'function') {
    depthTex = opts.depthTexture;
  } else {
    const depthUsage = GPUTextureUsage.RENDER_ATTACHMENT | (wantDepth ? (GPUTextureUsage.TEXTURE_BINDING | (depthFormat === 'depth32float' ? GPUTextureUsage.COPY_SRC : 0)) : 0);
    depthTex = d.createTexture({ label: `mrt-depth-${depthFormat}`, size: [width, height, 1], format: depthFormat, usage: depthUsage });
    ownsDepth = true;
  }
  const depthAttachView = depthTex.createView();
  const depthSampleView = depthFormat === 'depth24plus-stencil8' ? depthTex.createView({ aspect: 'depth-only' }) : depthAttachView;

  const snap = saveAsideState(r, opts.excludeIds);
  try {
    r._sync?.();
    r._camera = camera;
    r._writeFrame(camera, time ?? snap.savedTime, [0, 0, width, height]);
    const enc = d.createCommandEncoder({ label: 'gelatin-mrt-rtt' });
    const pass = enc.beginRenderPass({
      label: 'gelatin-mrt-pass',
      colorAttachments: attachments.map((a, i) => ({
        view: views[i],
        loadOp: a.loadOp,
        clearValue: a.clearValue,
        storeOp: 'store',
      })),
      depthStencilAttachment: {
        view: depthAttachView,
        depthClearValue: 0,
        depthLoadOp: 'clear',
        depthStoreOp: wantDepth ? 'store' : 'discard',
        ...(depthFormat === 'depth24plus-stencil8' ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: wantDepth ? 'store' : 'discard' } : {}),
      },
    });
    const w = r._world;
    if (w?.lists?.main?.length && r._bg?.mainScene && r._bg?.mi && !opts.customOnly) {
      const pipe = getMrtPipeline(r, attachments, depthFormat);
      pass.setPipeline(pipe);
      pass.setBindGroup(0, r._bg.mainScene);
      pass.setBindGroup(1, r._bg.mi);
      pass.setVertexBuffer(0, w.vertexBuffer);
      pass.setVertexBuffer(1, w.extraBuffer);
      let boundFmt = null;
      for (const it of w.lists.main) {
        if (!it.n || it.sk || it.mesh?.topology === 'line-list' || it.mesh?.topology === 'line-strip' || it.mesh?.topology === 'point-list') continue;
        const m = it.mesh;
        if (!m?.count) continue;
        const fmt = m.indexFormat === 'uint16' ? 'uint16' : 'uint32';
        if (fmt !== boundFmt) {
          pass.setIndexBuffer(fmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, fmt);
          boundFmt = fmt;
        }
        pass.drawIndexed(m.count, it.n, m.firstIndex, m.baseVertex, it.first);
      }
    }
    if (typeof opts.draw === 'function') {
      opts.draw({ pass, encoder: enc, views, depthView: depthSampleView });
    }
    pass.end();
    d.queue.submit([enc.finish()]);
    if (snap.main) { r._camera = snap.main; r._writeFrame(snap.main, snap.savedTime, null); }
  } finally {
    restoreAsideState(r, snap);
    if (!wantDepth && ownsDepth) {
      d.queue.onSubmittedWorkDone?.().then(() => { try { depthTex?.destroy(); } catch { /* device lost */ } })
        .catch(() => { /* device lost */ });
    }
  }

  const formats = attachments.map((a) => a.format);
  let destroyed = false;
  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    for (const t of ownedTex) { try { t.destroy(); } catch { /* already gone */ } }
    if (wantDepth && ownsDepth) { try { depthTex?.destroy(); } catch { /* already gone */ } }
  };
  return {
    texture: textures[0],
    view: views[0],
    textures,
    views,
    depthTexture: wantDepth ? depthTex : null,
    depthView: wantDepth ? depthSampleView : null,
    width,
    height,
    format: formats[0],
    formats,
    mipLevelCount: 1,
    destroy,
    dispose: destroy,
  };
}

/**
 * Captures a 6-face right-handed cubemap at `position` (`det = +1` + Y-flip blit so CCW culling stays intact
 * across all passes and `texture_cube` orientation matches `faceDirCube` analytically), with optional GPU FIS GGX PMREM & L2 SH.
 */
export function runRenderToCubemapOp(r, position, timeSec = 0, opts = {}) {
  if (!r.initialized || r.disposed || r.deviceLost) return null;
  const d = r.device;
  const maxDim = Math.min(2048, d.limits?.maxTextureDimension2D ?? 2048);
  const size = clamp(Math.round(opts.size ?? 256) || 64, 16, maxDim);
  const near = Math.max(0.001, Number(opts.near) || 0.05);
  const far = Math.max(near + 1, Number(opts.far) || 1000);
  const format = opts.format === 'rgba8unorm' ? 'rgba8unorm' : 'rgba16float';
  const wantPmrem = Boolean(opts.pmrem);
  const wantSh = Boolean(opts.computeSH);
  const wantMips = Boolean(opts.mipmaps || wantPmrem);
  const fullMips = Math.max(1, Math.floor(Math.log2(size)) + 1);
  const rawMips = wantMips && format === 'rgba16float' ? fullMips : 1;

  const pos = Array.isArray(position) || ArrayBuffer.isView(position)
    ? [Number(position[0]) || 0, Number(position[1]) || 0, Number(position[2]) || 0]
    : [Number(position?.x) || 0, Number(position?.y) || 0, Number(position?.z) || 0];

  const reuse = opts.target && opts.target.size === size && opts.target.format === format && opts.target.rawTexture ? opts.target : null;
  const rawUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC
    | (format === 'rgba16float' ? GPUTextureUsage.STORAGE_BINDING : 0);
  const rawCubeTex = reuse?.rawTexture ?? d.createTexture({
    label: `cubemap-raw-${size}`,
    size: [size, size, 6],
    mipLevelCount: rawMips,
    format,
    usage: rawUsage,
  });
  rawCubeTex._mipLevelCount = rawMips;

  const faceViews = reuse?.faceViews ?? Array.from({ length: 6 }, (_, f) => rawCubeTex.createView({
    dimension: '2d',
    baseArrayLayer: f,
    arrayLayerCount: 1,
    baseMipLevel: 0,
    mipLevelCount: 1,
  }));

  const scratch = d.createTexture({
    label: `cubemap-scratch-${size}`,
    size: [size, size, 1],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  });
  const scratchView = scratch.createView({ dimension: '2d' });
  const { pipe: yflipPipe, bgl: yflipBgl, sampler: yflipSmp } = getYflipState(d, format);
  const yflipBg = d.createBindGroup({
    layout: yflipBgl,
    entries: [
      { binding: 0, resource: scratchView },
      { binding: 1, resource: yflipSmp },
    ],
  });

  const proj = mat4.perspectiveReversedZ(Math.PI * 0.5, 1, near, far, new Float32Array(16));
  const savedClipPlanes = opts.clipPlanes !== undefined ? r._clipPlanes : undefined;
  if (opts.clipPlanes !== undefined && typeof r.setClipPlanes === 'function') {
    r.setClipPlanes(opts.clipPlanes);
  }

  const snap = saveAsideState(r, opts.excludeIds);
  try {
    const t = Number.isFinite(timeSec) ? timeSec : snap.savedTime;
    for (let f = 0; f < 6; f++) {
      const face = CUBEMAP_FACES[f];
      const target = [pos[0] + face.dir[0], pos[1] + face.dir[1], pos[2] + face.dir[2]];
      // Pass world pos/target/up + projReversedZ only (no pre-baked RTE view/viewProj) so writeFrameOp builds view for the exact origin it selects.
      const faceCam = {
        eye: pos, pos, target, up: face.up,
        fovY: Math.PI * 0.5, aspect: 1, near, far,
        projReversedZ: proj,
      };
      r.render(faceCam, t, { force: true, viewport: [0, 0, size, size], targetTexture: scratch, targetFormat: format });
      const enc = d.createCommandEncoder({ label: `cubemap-yflip-${f}` });
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: faceViews[f], loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }],
      });
      pass.setPipeline(yflipPipe);
      pass.setBindGroup(0, yflipBg);
      pass.draw(3);
      pass.end();
      d.queue.submit([enc.finish()]);
    }
    if (snap.main) { r._camera = snap.main; r._writeFrame(snap.main, snap.savedTime, null); }
  } finally {
    restoreAsideState(r, snap);
    if (savedClipPlanes !== undefined && typeof r.setClipPlanes === 'function') {
      r.setClipPlanes(savedClipPlanes);
    }
    d.queue.onSubmittedWorkDone?.().then(() => { try { scratch.destroy(); } catch { /* device lost */ } })
      .catch(() => { /* device lost */ });
  }

  let pmremTexture = null;
  let shCoefficients = null;
  let shReady = null;
  let prefilterRes = null;
  let mipLevelCount = rawMips;

  if (wantPmrem || wantSh || (wantMips && format === 'rgba16float')) {
    prefilterRes = prefilterCubemapTexture(d, rawCubeTex, {
      size,
      mipmaps: wantMips,
      pmrem: wantPmrem,
      computeSH: wantSh,
      mipCount: Math.min(6, fullMips),
      pmremTexture: reuse?.pmremTexture ?? null,
    });
    pmremTexture = prefilterRes.pmremTexture;
    shCoefficients = prefilterRes.shCoefficients;
    shReady = prefilterRes.shReady;
    mipLevelCount = prefilterRes.mipLevelCount;
  }

  const primaryTex = pmremTexture ?? rawCubeTex;
  const cubeView = primaryTex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount });

  let destroyed = false;
  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    try { prefilterRes?.destroy?.(); } catch { /* device lost */ }
    try { rawCubeTex.destroy(); } catch { /* device lost */ }
  };

  return {
    texture: primaryTex,
    cubeView,
    rawTexture: rawCubeTex,
    faceViews,
    pmremTexture,
    shCoefficients,
    shReady,
    size,
    format,
    mipLevelCount,
    dimension: 'cube',
    destroy,
    dispose: destroy,
  };
}

/**
 * Packs mip levels `0..octMips-1` of `srcCubeView` into layer `layerIndex` of an octahedral `2d-array` texture
 * (`LocalProbeCompositePass.probeEnvArray`).
 */
export function packCubemapToOctLayer(device, srcCubeView, srcMipCount, dstOctArray, layerIndex, octSize, octMips) {
  const { bgl, pipe, sampler } = getOctPackState(device);
  const mips = Math.max(1, Math.min(octMips, Math.floor(Math.log2(octSize)) + 1));
  const uniData = new ArrayBuffer(mips * 256);
  for (let m = 0; m < mips; m++) {
    const u32 = new Uint32Array(uniData, m * 256, 4);
    u32[0] = Math.max(1, octSize >> m);
    u32[1] = layerIndex >>> 0;
    u32[2] = m >>> 0;
    u32[3] = Math.max(0, (srcMipCount | 0) - 1);
  }
  const uniBuf = device.createBuffer({ size: uniData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uniBuf, 0, uniData);

  const enc = device.createCommandEncoder({ label: `pack-probe-oct-${layerIndex}` });
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  for (let m = 0; m < mips; m++) {
    const sz = Math.max(1, octSize >> m);
    const dstView = dstOctArray.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: dstOctArray.depthOrArrayLayers ?? (layerIndex + 1),
      baseMipLevel: m,
      mipLevelCount: 1,
    });
    pass.setBindGroup(0, device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: uniBuf, offset: m * 256, size: 16 } },
        { binding: 1, resource: srcCubeView },
        { binding: 2, resource: sampler },
        { binding: 3, resource: dstView },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8), 1);
  }
  pass.end();
  device.queue.submit([enc.finish()]);
  device.queue.onSubmittedWorkDone?.().then(() => { try { uniBuf.destroy(); } catch { /* device lost */ } })
    .catch(() => { /* device lost */ });
}

/**
 * Auto-bakes (or re-bakes) matching probes in `probeState` (`{ pool, pass, descs }`) using `runRenderToCubemapOp`
 * and packs all FIS GGX PMREM mip levels into `pass.probeEnvArray`.
 */
export async function bakeReflectionProbesOp(r, probeState, ids = null) {
  if (!r || !r.initialized || r.disposed || r.deviceLost || !probeState?.pool || !probeState?.pass) return 0;
  const filter = ids == null ? null : new Set(Array.isArray(ids) ? ids.map(String) : [String(ids)]);
  const d = r.device;
  const { pool, pass, descs } = probeState;
  const list = pool.listProbes();
  if (!list.length) return 0;
  const prevView = pass.probeEnvView;
  pass.ensureAtlas(Math.max(1, list.length));
  if (pass.probeEnvView !== prevView) r._bg?._g3Map?.clear?.();
  let baked = 0;
  const prevBake = Boolean(r._bakingProbes);
  r._bakingProbes = true;
  try {
    for (let i = 0; i < list.length; i++) {
      const pr = list[i];
      pr.layerIndex = i;
      if (filter && !filter.has(pr.id)) continue;
      const desc = descs.get(pr.id) ?? pr;
      let handle = desc.cubemap && !filter ? desc.cubemap : null;
      let ownsHandle = false;
      if (!handle) {
        handle = runRenderToCubemapOp(r, pr.center, r._time, {
          size: desc.size ?? 128,
          near: desc.near ?? 0.05,
          far: desc.far ?? 1000,
          pmrem: true,
          excludeIds: desc.excludeIds ?? null,
        });
        ownsHandle = true;
      }
      if (!handle?.cubeView) continue;
      packCubemapToOctLayer(d, handle.cubeView, handle.mipLevelCount ?? 1, pass.probeEnvArray, pr.layerIndex, pass.octSize, pass.octMips);
      if (ownsHandle) {
        const hKill = handle;
        d.queue.onSubmittedWorkDone?.().then(() => hKill.destroy()).catch(() => { /* device lost */ });
      }
      baked++;
    }
  } finally {
    r._bakingProbes = prevBake;
  }
  pool.dirty = true;
  pool.upload(d);
  probeState.lastRte = [0, 0, 0];
  r._bg?._g3Map?.clear?.();
  r.opts?.onNeedsFrame?.();
  return baked;
}
