// @gelatin/engine/gpu/hdr-frame — Lazy-loaded HDR cinema frame graph (MSAA resolve, SSAO/SSGI, 1x transparents, SSR, TAA, bloom, AgX composite, G3 staged custom passes)
import { BLOOM_UNIFORM_BYTES, SSAO_BLUR_UNIFORM_BYTES } from './shaders-core.mjs';
import { OCEAN_WAVES } from './ocean.mjs';
import { traitBits } from './pbr-include.mjs';
import { bindPipelineGroups23 } from './pipelines.mjs';
import { applyPendingHistoryResetsOp, loadSsrVndfOp, runPostRenderPasses, runStageComputes, snapshotMotionInstancesOp } from './renderer-ops.mjs';

const ANISO_COAT_BITS = traitBits({ ANISO: true, COAT: true, KHR_EXT: true });

// 13-tap Jimenez Gaussian tent downsample pass generating blurred opaque-scene mips for frosted glass (100% WebGPU 1.0 fragment legal, DRS/mirror sub-rect clamped).
export const GLASS_BLUR_WGSL = `@group(0)@binding(0)var srcTex:texture_2d<f32>;@group(0)@binding(1)var linS:sampler;@group(0)@binding(2)var<uniform>u_blur:vec4f;
struct GbOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_glass_blur(@builtin(vertex_index)v:u32)->GbOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return GbOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}
fn gTap(u:vec2f,lo:vec2f,hi:vec2f)->vec3f{return max(textureSampleLevel(srcTex,linS,clamp(u,lo,hi),0.0).rgb,vec3f(0.0));}
@fragment fn fs_glass_blur(i:GbOut)->@location(0)vec4f{
  let d=u_blur.zw;let lo=d*0.5;let hi=max(u_blur.xy,lo);let u=i.uv;
  let a=gTap(u+vec2f(-2.0,-2.0)*d,lo,hi);let b=gTap(u+vec2f(0.0,-2.0)*d,lo,hi);let c=gTap(u+vec2f(2.0,-2.0)*d,lo,hi);
  let e=gTap(u+vec2f(-1.0,-1.0)*d,lo,hi);let f=gTap(u+vec2f(1.0,-1.0)*d,lo,hi);
  let g=gTap(u+vec2f(-2.0,0.0)*d,lo,hi);let h=gTap(u,lo,hi);let k=gTap(u+vec2f(2.0,0.0)*d,lo,hi);
  let l=gTap(u+vec2f(-1.0,1.0)*d,lo,hi);let m=gTap(u+vec2f(1.0,1.0)*d,lo,hi);
  let n=gTap(u+vec2f(-2.0,2.0)*d,lo,hi);let o=gTap(u+vec2f(0.0,2.0)*d,lo,hi);let q=gTap(u+vec2f(2.0,2.0)*d,lo,hi);
  return vec4f((e+f+l+m)*0.125+h*0.125+(b+g+k+o)*0.0625+(a+c+n+q)*0.03125,1.0);
}`;

const GLASS_BLUR_MAX_STEPS = 5;

function runGlassBlurMipChain(r, enc, width, height, drsW, drsH) {
  const rt = r._rt, mips = rt.ocMips ?? 1, mipV = rt.ocMipV;
  if (!rt.oc || mips <= 1 || !mipV || mipV.length < mips) return 0;
  const d = r.device, steps = Math.min(mips - 1, GLASS_BLUR_MAX_STEPS);
  let st = r._glassBlur;
  if (!st?.pipe || st.device !== d) {
    const F = GPUShaderStage.FRAGMENT;
    const bgl = d.createBindGroupLayout({
      label: 'glass-blur-bgl',
      entries: [
        { binding: 0, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 1, visibility: F, sampler: { type: 'filtering' } },
        { binding: 2, visibility: F, buffer: { type: 'uniform' } },
      ],
    });
    const mod = d.createShaderModule({ label: 'glass-blur-wgsl', code: GLASS_BLUR_WGSL });
    const pipe = d.createRenderPipeline({
      label: 'glass-blur-pipe',
      layout: d.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module: mod, entryPoint: 'vs_glass_blur' },
      fragment: { module: mod, entryPoint: 'fs_glass_blur', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const uniBuf = r._buffer(GLASS_BLUR_MAX_STEPS * 256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, null, 'glass-blur-uni');
    const tmp = new Float32Array(GLASS_BLUR_MAX_STEPS * 64);
    st = r._glassBlur = r._registerCache({
      device: d, bgl, pipe, uniBuf, tmp, oc: null, bgs: null, key: '',
      destroy() { try { this.uniBuf?.destroy(); } catch { /* gone */ } this.uniBuf = this.pipe = this.bgs = this.oc = null; this.key = ''; },
    });
  }
  const key = `${width}:${height}:${drsW}:${drsH}:${steps}`;
  if (st.key !== key) {
    st.key = key;
    for (let m = 1; m <= steps; m++) {
      const sw = Math.max(1, width >> (m - 1)), sh = Math.max(1, height >> (m - 1));
      const aw = Math.min(sw, Math.max(1, Math.ceil(drsW / (1 << (m - 1)))));
      const ah = Math.min(sh, Math.max(1, Math.ceil(drsH / (1 << (m - 1)))));
      const o = (m - 1) * 64;
      st.tmp[o] = (aw - 0.5) / sw;
      st.tmp[o + 1] = (ah - 0.5) / sh;
      st.tmp[o + 2] = 1 / sw;
      st.tmp[o + 3] = 1 / sh;
    }
    d.queue.writeBuffer(st.uniBuf, 0, st.tmp, 0, steps * 64);
  }
  if (st.oc !== rt.oc || !st.bgs || st.bgs.length < steps) {
    st.oc = rt.oc;
    st.bgs = Array.from({ length: steps }, (_, k) => d.createBindGroup({
      layout: st.bgl,
      entries: [
        { binding: 0, resource: mipV[k] },
        { binding: 1, resource: r._sClm },
        { binding: 2, resource: { buffer: st.uniBuf, offset: k * 256, size: 16 } },
      ],
    }));
  }
  for (let m = 1; m <= steps; m++) {
    const p = enc.beginRenderPass({
      label: 'glass-blur',
      colorAttachments: [{ view: mipV[m], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    p.setPipeline(st.pipe);
    p.setBindGroup(0, st.bgs[m - 1]);
    p.draw(3);
    p.end();
  }
  return steps;
}

export const MOTION_AOV_WGSL = `@group(0)@binding(0)var mvTex:texture_2d<f32>;
struct MvAovOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_mv_aov(@builtin(vertex_index)v:u32)->MvAovOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return MvAovOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}
@fragment fn fs_mv_aov(i:MvAovOut)->@location(0)vec4f{
  let sz=vec2i(textureDimensions(mvTex));
  let px=clamp(vec2i(i.uv*vec2f(sz)),vec2i(0),max(sz-vec2i(1),vec2i(0)));
  let mv=textureLoad(mvTex,px,0).xy;
  return vec4f(clamp(mv.x*16.0+0.5,0.0,1.0),clamp(mv.y*16.0+0.5,0.0,1.0),clamp(length(mv)*16.0,0.0,1.0),1.0);
}`;

function runMotionAovPass(r, enc, mvView, targetView, vp, w, h) {
  const d = r.device;
  if (!r._mvAov?.pipe || r._mvAov.device !== d) {
    const bgl = d.createBindGroupLayout({
      label: 'mv-aov-bgl',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } }],
    });
    const mod = d.createShaderModule({ label: 'mv-aov-wgsl', code: MOTION_AOV_WGSL });
    const pipe = d.createRenderPipeline({
      label: 'mv-aov-pipe',
      layout: d.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module: mod, entryPoint: 'vs_mv_aov' },
      fragment: { module: mod, entryPoint: 'fs_mv_aov', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    r._mvAov = r._registerCache({ device: d, bgl, pipe, bg: null, mvView: null, destroy() { this.bg = this.mvView = this.pipe = null; } });
  }
  if (!r._mvAov.bg || r._mvAov.mvView !== mvView) {
    r._mvAov.mvView = mvView;
    r._mvAov.bg = d.createBindGroup({ layout: r._mvAov.bgl, entries: [{ binding: 0, resource: mvView }] });
  }
  const p = enc.beginRenderPass({ label: 'aov-motion', colorAttachments: [{ view: targetView, clearValue: { r: 0.5, g: 0.5, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
  if (vp) { p.setViewport?.(...vp, 0, 1); p.setScissorRect?.(...vp); }
  else if (w && h) { p.setViewport?.(0, 0, w, h, 0, 1); p.setScissorRect?.(0, 0, w, h); }
  p.setPipeline(r._mvAov.pipe);
  p.setBindGroup(0, r._mvAov.bg);
  p.draw(3);
  p.end();
  return 1;
}
const distance2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
const sortedItems = (items, eye, hasOrder = false) => {
  for (const it of items) it.d2 = distance2(it.r.center, eye);
  return items.sort(hasOrder
    ? (a, b) => ((a.renderOrder ?? 0) - (b.renderOrder ?? 0)) || (b.d2 - a.d2) || (a.first - b.first)
    : (a, b) => (b.d2 - a.d2) || (a.first - b.first));
};

export function updateOceanIfft(r, enc, time, dt) {
  const e = r._settings.environment;
  r._oceanIfft.update(enc, time, dt, { sunDir: e.sunDir, waterLevel: e.waterLevel - r._rteOrigin[1], windSpeed: e.windSpeed, windDir: e.windDir, rteOrigin: r._rteOrigin });
}

function itemHasClip(it, hasGlobalClip) {
  if (hasGlobalClip) return true;
  if (it.r?.material?.look?.clipPlanes?.length > 0) return true;
  if (it.n > 1 && it.r?.group?.records?.some((rec) => rec.material?.look?.clipPlanes?.length > 0)) return true;
  return false;
}

function itemHasPom(it) {
  const look = it.r?.material?.look;
  if (look?.relief === 'pom' || look?.fieldGraph?.relief === 'pom') return true;
  if (it.n > 1 && it.r?.group?.records?.some((rec) => rec.material?.look?.relief === 'pom' || rec.material?.look?.fieldGraph?.relief === 'pom')) return true;
  return false;
}

const ZPRE_MAP_HDR = { pO: 'zPreO', pOCW: 'zPreOCW', pD: 'zPreD', pDCW: 'zPreD' };

function zPreKeyFor(it, zpreMap, hasGlobalClip) {
  if (!it.n || it.sk || it.back) return null;
  if (it.uniforms && !it.zPre) return null;
  const look = it.r?.material?.look;
  if (look?.depthWrite === false || look?.depthTest === false || look?.polygonOffset || look?.hashedAlpha || itemHasPom(it)) return null;
  const base = it.zPre || zpreMap[it.pipe];
  if (!base) return null;
  return itemHasClip(it, hasGlobalClip) ? `${base}Clip` : base;
}

export function prepZPrepass(r, lists, maxUniformLights, zpreMap) {
  const s = r._settings, w = r._world, pipes = r._pipes;
  const hasGlobalClip = (r._clipPlanes?.length ?? 0) > 0;
  const contactSun = Boolean(s.contactShadows && s.aov === 0 && !r._aside && s.environment.sunIntensity > 1e-4);
  const want = lists.main.length > 0 && (
    contactSun
    || s.lights.length > maxUniformLights
    || (s.msaa <= 1 && lists.main.length >= 24 && w.triangles >= 40000 && (Boolean(r._shadowArea) || s.lights.length > 0 || (w.traits & ANISO_COAT_BITS) !== 0))
  ) && lists.main.some((it) => Boolean(zPreKeyFor(it, zpreMap, hasGlobalClip)));
  if (want) {
    const zNeed = r._zPreNeed; zNeed.length = 0;
    for (const it of lists.main) {
      const zk = zPreKeyFor(it, zpreMap, hasGlobalClip);
      if (zk && !pipes.ready.has(zk) && !pipes.building.has(zk) && !zNeed.includes(zk)) zNeed.push(zk);
    }
    if (contactSun) {
      if (s.msaa > 1 && !pipes.ready.has('dRes') && !pipes.building.has('dRes')) zNeed.push('dRes');
      else if (s.msaa <= 1 && r._stencilActive && !pipes.ready.has('dCopy1x') && !pipes.building.has('dCopy1x')) zNeed.push('dCopy1x');
    }
    if (zNeed.length) pipes.start(zNeed.slice());
  }
  return want;
}

/** True when all pipelines & single-sample target needed to run the early-depth contact-shadow copy are ready right now. */
export function isContactEarlyDepthReady(r, lists, zpreMap) {
  const s = r._settings, pipes = r._pipes;
  if (!s.contactShadows || s.aov !== 0 || r._aside || s.environment.sunIntensity <= 1e-4 || !pipes || !r._rt?.odv) return false;
  if (s.msaa > 1 && !(pipes.ready.has('dRes') || pipes.described.dRes)) return false;
  if (s.msaa <= 1 && r._stencilActive && !(pipes.ready.has('dCopy1x') || pipes.described.dCopy1x)) return false;
  const hasGlobalClip = (r._clipPlanes?.length ?? 0) > 0;
  for (const it of lists.main) {
    const zk = zPreKeyFor(it, zpreMap, hasGlobalClip);
    if (zk && (pipes.ready.has(zk) || pipes.use(zk))) return true;
  }
  return false;
}

/** Tiny inline 1x1 neutral ocean fallback (< 256 B VRAM) allocated lazily on first HDR bind. */
export function makeInlineOceanFallback(device, anisoSmp) {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const uni = device.createBuffer({ size: 224, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const gerstScratch = new Float32Array(8);
  let lastOx = 0, lastOz = 0;
  const arrZero = new Uint16Array(12);
  const mkArr = () => {
    const t = device.createTexture({ size: [1, 1, 3], format: 'rgba16float', usage });
    device.queue.writeTexture({ texture: t }, arrZero, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 3]);
    return t;
  };
  const dispTex = mkArr(), slopeTex = mkArr();
  const foamTex = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage });
  device.queue.writeTexture({ texture: foamTex }, new Uint8Array([0, 0, 128, 128]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
  const shoreTex = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
  device.queue.writeTexture({ texture: shoreTex }, new Uint16Array([0xd380, 0x63d0, 0, 0]), { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
  const causticTex = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
  device.queue.writeTexture({ texture: causticTex }, new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0]), { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
  const gbZeroTex = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage });
  device.queue.writeTexture({ texture: gbZeroTex }, new Uint8Array([0, 0, 0, 0]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
  const autoExpBuf = device.createBuffer({ label: 'auto-exp-fallback', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(autoExpBuf, 0, new Float32Array([1.0, 0.18, 1.0, 0.0]));
  const linSmp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  return {
    waterUniBuf: uni, autoExpBuf, linSmp, anisoSmp,
    dispView: dispTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    slopeView: slopeTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    foamView: foamTex.createView({ dimension: '2d' }),
    shoreView: shoreTex.createView({ dimension: '2d' }),
    causticView: causticTex.createView({ dimension: '2d' }),
    gbZeroView: gbZeroTex.createView({ dimension: '2d' }),
    syncRte(dev, rteOrigin) {
      const ox = Number(rteOrigin?.[0]) || 0, oz = Number(rteOrigin?.[2]) || 0;
      if (ox === lastOx && oz === lastOz) return false;
      lastOx = ox; lastOz = oz;
      for (let i = 0; i < 6; i++) {
        const [wx, wz, , wl] = OCEAN_WAVES[i];
        const rem = (((wx * ox + wz * oz) % wl) + wl) % wl;
        gerstScratch[i] = (rem * Math.PI * 2) / wl;
      }
      gerstScratch[6] = 0; gerstScratch[7] = 0;
      dev.queue.writeBuffer(uni, 192, gerstScratch);
      return true;
    },
    destroy() {
      for (const r of [uni, autoExpBuf, dispTex, slopeTex, foamTex, shoreTex, causticTex, gbZeroTex]) {
        try { r.destroy(); } catch { /* gone with device */ }
      }
    },
  };
}

export function rebuildForStencil(r, kinds) {
  return r._op?.('rebuildForStencilOp', kinds);
}

function compositePipe(pipes, format) {
  if (!pipes.described.comp) { pipes.start(['comp']); return null; }
  if (!format || format === pipes.swapFormat) return pipes.get('comp');
  let p = pipes.composites.get(format);
  if (!p) {
    const desc = pipes.described.comp();
    p = pipes.device.createRenderPipeline({ ...desc, fragment: { ...desc.fragment, targets: [{ format }] } });
    pipes.composites.set(format, p);
  }
  return p;
}

function fullscreenPass(r, enc, view, pipe, group, loadOp = 'clear', viewport = null, targetW = r.width, targetH = r.height, label = null, tsWrites = null) {
  const made = typeof pipe === 'string' ? (r._pipes.use(pipe) ?? r._pipes.get(pipe)) : pipe;
  if (!made || !group) return 0;
  const tw = typeof tsWrites === 'string' ? r._tsWrites?.(tsWrites) : tsWrites;
  const p = enc.beginRenderPass({ ...(label ? { label } : {}), ...(tw ?? {}), colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
  if (viewport) {
    const tw = Math.max(1, targetW | 0), th = Math.max(1, targetH | 0);
    const sx = Math.min(tw - 1, Math.max(0, Math.floor(viewport[0])));
    const sy = Math.min(th - 1, Math.max(0, Math.floor(viewport[1])));
    const sw = Math.min(tw - sx, Math.max(1, Math.floor(viewport[2])));
    const sh = Math.min(th - sy, Math.max(1, Math.floor(viewport[3])));
    p.setViewport(sx, sy, sw, sh, 0, 1);
    const part = r._part;
    if (part?.out && label === 'post-composite') p.setScissorRect(...part.out);
    else if (part && (part.sw < part.w || part.sh < part.h)) {
      const kx = sw / part.w, ky = sh / part.h, x = Math.floor(part.x * kx), y = Math.floor(part.y * ky);
      p.setScissorRect(x, y, Math.min(sw, Math.ceil((part.x + part.sw) * kx)) - x, Math.min(sh, Math.ceil((part.y + part.sh) * ky)) - y);
    } else p.setScissorRect(sx, sy, sw, sh);
  }
  p.setPipeline(made); p.setBindGroup(0, group); p.draw(3); p.end();
  return 1;
}

export async function runSetPost(r, name) {
  if (r.disposed || r.deviceLost || !r._pipes) return;
  r._syncGbufState?.();
  r._ensureOptionalTargets(true); r._bind();
  const wantVndf = Boolean(name === 'ssr' && r._wantSsrVndf?.());
  const need = name === 'taa' ? ['taa', 'taaComp', 'comp']
    : name === 'ssr' ? (wantVndf ? ['comp'] : ['ssr', 'ssrBlr', 'comp'])
    : (name === 'ssao' || name === 'ssgi') ? (r._settings.ssgi ? ['sGen', 'sBlr', 'comp'] : ['sGenR8', 'sBlrR8', 'comp'])
    : name === 'contactShadows' ? ['comp', ...(r._settings.msaa > 1 ? ['dRes'] : r._stencilActive ? ['dCopy1x'] : [])]
    : [name, 'comp'];
  if (name === 'contactShadows' && r._pipes) {
    const wantCs = Boolean(r._settings.contactShadows && r._settings.aov === 0 && r._settings.environment.sunIntensity > 1e-4);
    r._pipes.setContactShadowActive?.(wantCs);
    if (r._world) r._world._contactShadowActive = wantCs;
  }
  if (r._settings.msaa > 1) {
    need.push('dRes');
    if (r._wantSurfaceGbuf?.()) need.push('gbufRes');
  }
  const trimNeed = r._world ? r._activeTrimPipes() : [];
  const extraNeed = [];
  if (r._world?.lists) {
    for (const it of r._world.lists.main) if (!trimNeed.includes(it.pipe)) extraNeed.push(it.pipe);
    for (const it of r._world.lists.water) if (it.pipe) extraNeed.push(it.pipe);
    for (const it of r._world.lists.glass) { if (it.back) trimNeed.push(it.back); if (it.pipe) trimNeed.push(it.pipe); }
    for (const sc of r._world.scatter) if (sc.pipe) trimNeed.push(sc.pipe);
  }
  await Promise.all([
    r._pipes.ensure([...new Set([...need, ...extraNeed])]),
    trimNeed.length ? r._pipes.ensureTrimmed([...new Set(trimNeed)], r._world.traits) : null,
    wantVndf ? loadSsrVndfOp(r) : null,
  ]);
  r._taaReset = true;
  r._invalidateBundles();
}

export function ensureHdrTargets(r, needTransDepth = false) {
  const rt = r._rt, settings = r._settings, width = r.width, height = r.height, halves = r._halves;
  const lists = r._world?.lists, ext = r._ext, vsmOn = Boolean(r._worldPasses?.vsmActive);
  const needWboit = Boolean(lists?.wboit?.length || r._strands?.hasSoftTips), needMotion = r._motionRequests > 0, needContact = Boolean(vsmOn);
  const needTrBg = Boolean(lists && (lists.water.length > 0 || lists.glass.length > 0));
  const seeThrough = Boolean(lists && (lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) > 0))
    || Boolean(r._strands?.hasSoftTips) || r._working('render').some((c) => c.stage === 'transparent');
  const customNeedsOpq = r._working('compute').some((c) => c.needsOpaqueColor) || r._working('render').some((c) => c.needsOpaqueColor);
  const customNeedsDepth = r._working('compute').some((c) => c.needsDepth) || r._working('render').some((c) => c.needsDepth);
  const target = (nm, tw, th, fmt, u, sm) => r._target(nm, tw, th, fmt, u, sm);
  const e = settings.environment, msaa = settings.msaa;
  const DRAW = GPUTextureUsage.RENDER_ATTACHMENT, READ = GPUTextureUsage.TEXTURE_BINDING, SRC = GPUTextureUsage.COPY_SRC, DST = GPUTextureUsage.COPY_DST;
  const xeActive = Boolean(ext?.xegtaoView);
  const ao = (settings.ssao || settings.ssgi) && !xeActive, bloom = e.bloomStrength > 0.001;
  const wantSsss = Boolean(r._worldHasSsss?.());
  // Lazy `oc` / `od` allocation (`P0-5`, `26.05`): save up to ~95 MiB at 4K when refraction / SSGI / depth-copy are unused!
  const needOc = needTrBg || (settings.ssgi && seeThrough) || customNeedsOpq || Boolean(r._preLightingHook) || Boolean(ext?.needsOpaqueColor);
  const contactSun = Boolean(settings.contactShadows && settings.aov === 0 && e.sunIntensity > 1e-4);
  const needOd = msaa > 1 || needTrBg || ao || xeActive || contactSun || vsmOn || wantSsss || r._visProviders.size > 0 || Boolean(r._preLightingHook) || Boolean(r._worldPasses?.needsDepth) || Boolean(ext?.needsDepth) || customNeedsDepth || r._depthRequests > 0 || (r._stencilActive && (needMotion || settings.ssr || settings.taa));
  let added = false;
  if (msaa > 1 && !rt.hm) { target('hm', width, height, 'rgba16float', DRAW, msaa); added = true; }
  if (!rt.h) { target('h', width, height, 'rgba16float', DRAW | READ | SRC | DST); added = true; }
  if (wantSsss && !rt.ssssDiff) {
    target('ssssDiff', width, height, 'rgba16float', DRAW | READ);
    target('ssssTmp', width, height, 'rgba16float', DRAW | READ);
    added = true;
  } else if (!wantSsss && rt.ssssDiff) {
    rt.ssssDiff.destroy(); rt.ssssTmp?.destroy();
    rt.ssssDiff = rt.ssssDiffv = rt.ssssTmp = rt.ssssTmpv = null;
    added = true;
  }
  const wantOcMips = lists?.glass?.length > 0 ? Math.min(6, Math.floor(Math.log2(Math.max(width, height))) + 1) : 1;
  if (needOc && (!rt.oc || (wantOcMips > 1 && (rt.ocMips ?? 1) < wantOcMips))) {
    rt.oc?.destroy();
    const ocTex = r.device.createTexture({
      label: 'rt:oc', size: [width, height, 1], mipLevelCount: wantOcMips,
      format: 'rgba16float', usage: DRAW | READ | SRC | DST,
    });
    rt.oc = ocTex;
    rt.ocMips = wantOcMips;
    rt.ocv = wantOcMips > 1 ? ocTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: wantOcMips }) : ocTex.createView();
    rt.ocv0 = wantOcMips > 1 ? ocTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 }) : rt.ocv;
    rt.ocMipV = wantOcMips > 1 ? Array.from({ length: wantOcMips }, (_, m) => ocTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 })) : null;
    added = true;
  }
  if (needOd && !rt.od) { target('od', width, height, 'depth32float', DRAW | READ | SRC | DST); added = true; }
  const tdFmt = r._stencilActive ? 'depth24plus-stencil8' : 'depth32float';
  if (msaa > 1 && (needTransDepth || r._stencilActive) && (!rt.td || rt.td.format !== tdFmt)) {
    rt.td?.destroy();
    target('td', width, height, tdFmt, DRAW | DST);
    added = true;
  }
  if (needWboit && !rt.wbA) {
    target('wbA', width, height, 'rgba16float', DRAW | READ);
    target('wbR', width, height, 'r8unorm', DRAW | READ);
    added = true;
  }
  if (needContact && !rt.cs) { target('cs', width, height, 'r8unorm', DRAW | READ); added = true; }
  else if (!needContact && rt.cs) { rt.cs.destroy(); rt.cs = rt.csv = null; added = true; }
  if (needMotion && !rt.mv) { target('mv', width, height, 'rg16float', DRAW | READ); added = true; }
  else if (!needMotion && rt.mv) { rt.mv.destroy(); rt.mv = rt.mvv = null; added = true; }
  // `r8unorm` half-res SSAO when `ssgi === false` (8x smaller VRAM & bandwidth!), `rgba16float` only when `ssgi === true` (`26.05`).
  const wantAoFmt = settings.ssgi ? 'rgba16float' : 'r8unorm';
  if (ao) {
    if (!rt.sA || (rt.sA.width === 1 && halves[0][0] > 1) || rt.sA.format !== wantAoFmt) {
      rt.sA?.destroy(); rt.sB?.destroy();
      target('sA', ...halves[0], wantAoFmt, DRAW | READ | DST);
      target('sB', ...halves[0], wantAoFmt, DRAW | READ | DST);
      added = true;
    }
  } else if (!rt.sA) {
    target('sA', 1, 1, 'r8unorm', DRAW | READ | DST);
    target('sB', 1, 1, 'r8unorm', DRAW | READ | DST);
    added = true;
  }
  const STO = GPUTextureUsage.STORAGE_BINDING;
  if (bloom) {
    if (!rt.b0 || !rt.bOut || (rt.b0.width === 1 && halves[0][0] > 1)) {
      rt.b0?.destroy(); rt.b1?.destroy(); rt.b2?.destroy(); rt.bOut?.destroy();
      halves.forEach((sz, k) => target(`b${k}`, ...sz, 'rgba16float', READ | STO));
      target('bOut', ...halves[1], 'rgba16float', READ | STO);
      added = true;
    }
  } else if (!rt.bOut) {
    target('bOut', 1, 1, 'rgba16float', DRAW | READ);
    added = true;
  }
  const wantGbuf = Boolean(r._wantSurfaceGbuf?.());
  if (r._pipes && r._pipes._gbufActive !== wantGbuf) {
    r._pipes.setGbufActive(wantGbuf);
    r._invalidateBundles();
  }
  if (wantGbuf) {
    if (!rt.gb0) { target('gb0', width, height, 'rgba8unorm', DRAW | READ); added = true; }
    if (!rt.gb1) { target('gb1', width, height, 'rgb10a2unorm', DRAW | READ); added = true; }
    if (msaa > 1) {
      if (!rt.gb0m) { target('gb0m', width, height, 'rgba8unorm', DRAW | READ, msaa); added = true; }
      if (!rt.gb1m) { target('gb1m', width, height, 'rgb10a2unorm', DRAW | READ, msaa); added = true; }
      if (!r._pipes.described.gbufRes && !r._pipes.building.has('gbufRes')) r._pipes.start(['gbufRes']);
    } else if (rt.gb0m || rt.gb1m) {
      rt.gb0m?.destroy(); rt.gb1m?.destroy();
      rt.gb0m = rt.gb0mv = rt.gb1m = rt.gb1mv = null;
      added = true;
    }
  } else if (rt.gb0 || rt.gb1 || rt.gb0m || rt.gb1m) {
    rt.gb0?.destroy(); rt.gb1?.destroy(); rt.gb0m?.destroy(); rt.gb1m?.destroy();
    rt.gb0 = rt.gb0v = rt.gb1 = rt.gb1v = rt.gb0m = rt.gb0mv = rt.gb1m = rt.gb1mv = null;
    added = true;
  }
  const wantVndf = Boolean(r._wantSsrVndf?.());
  const ssrSize = (wantVndf && r._ssrVndfOpt?.halfRes === false) ? [width, height] : halves[0];
  if (settings.ssr) {
    if (!rt.ssr || rt.ssr.width !== ssrSize[0] || rt.ssr.height !== ssrSize[1]) {
      rt.ssr?.destroy();
      target('ssr', ...ssrSize, 'rgba16float', DRAW | READ | DST);
      added = true;
    }
    if (!wantVndf && !rt.ssrB) { target('ssrB', ...ssrSize, 'rgba16float', DRAW | READ); added = true; }
    else if (wantVndf && rt.ssrB) { rt.ssrB.destroy(); rt.ssrB = rt.ssrBv = null; added = true; }
  } else if (rt.ssr || rt.ssrB) {
    rt.ssr?.destroy(); rt.ssrB?.destroy();
    rt.ssr = rt.ssrv = rt.ssrB = rt.ssrBv = null;
    added = true;
  }
  if (settings.taa && !rt.tA) { for (const k of ['tA', 'tB']) target(k, width, height, 'rgba16float', DRAW | READ); added = true; }
  return added;
}

function ensurePostBuffers(r) {
  const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  r._bloomBuffer ??= r._buffer(1280, U, null, 'post-bloom-uni');
  r._blurBuffer ??= r._buffer(512, U, null, 'post-blur-uni');
  r._bloomTmp ??= new Float32Array(320);
  r._blurTmp ??= new Float32Array(128);
}

export function writePostUniforms(r) {
  if (!r._bloomBuffer || !r._blurBuffer) return;
  const [a, b, c] = r._halves;
  r._bloomTmp.set([1 / r.width, 1 / r.height, 0, 0, r._settings.environment.bloomThreshold, 0.55, 1, 0], 0);
  r._bloomTmp.set([1 / a[0], 1 / a[1], 1 / b[0], 1 / b[1], 1 / c[0], 1 / c[1], 0, 0], 64);
  r._blurTmp[0] = 1 / a[0]; r._blurTmp[1] = 0; r._blurTmp[64] = 0; r._blurTmp[65] = 1 / a[1];
  r.device.queue.writeBuffer(r._bloomBuffer, 0, r._bloomTmp);
  r.device.queue.writeBuffer(r._blurBuffer, 0, r._blurTmp);
}

export function bindHdrGroups(r, { g, part, frame, materials, ext, main, xA, xN, xO, lights, matrices, envSrc, sun, local, bg }) {
  ensurePostBuffers(r);
  const rt = r._rt, rep = r._sRep, clm = r._sClm, sCmp = r._sCmp, bloomBuffer = r._bloomBuffer, blurBuffer = r._blurBuffer, msaa = r._settings.msaa;
  r._oceanFallback ??= makeInlineOceanFallback(r.device, rep);
  const oceanSrc = r._oceanIfft ?? r._oceanFallback;
  const shoreView = r._shoreMap?.view ?? r._oceanFallback?.shoreView ?? null;
  const ssr = rt.ssrv ?? rt.sAv;
  const d1xView = rt.dDepthV ?? rt.dv;
  const postDepth = msaa === 1 && d1xView && (!rt.d || (rt.d.sampleCount ?? 1) === 1) ? d1xView : rt.odv;
  const aoDepth = rt.odv ?? postDepth;
  const bloomView = rt.bOutv ?? rt.b0v;
  const blur = (slot, view, depth = aoDepth) => g('sb', frame, view, depth, part(blurBuffer, slot, SSAO_BLUR_UNIFORM_BYTES), clm);
  bg.tr = rt.ocv && aoDepth ? g('tr', frame, materials, rt.ocv, aoDepth, clm, sun, sCmp, envSrc.envView, envSrc.sampler, ...lights, main.albedoView, main.ormView, rep, xA, xO, ext, matrices, local) : null;
  bg.water = oceanSrc ? g('water', { buffer: oceanSrc.waterUniBuf }, oceanSrc.linSmp, oceanSrc.anisoSmp, oceanSrc.dispView, oceanSrc.slopeView, oceanSrc.foamView, shoreView ?? oceanSrc.shoreView, oceanSrc.causticView) : null;
  bg.glass = g('glass', main.normalView, xN ?? r._plain.normal.view);
  bg.occlusion = aoDepth ? { behind: g('sg', frame, aoDepth, rt.ocv ?? rt.hv, clm), all: g('sg', frame, aoDepth, rt.hv, clm) } : null;
  bg.blur = aoDepth ? [blur(0, rt.sAv), blur(1, rt.sBv)] : null;
  // Keep both sets: snapshots can stay allocated across frames that don't populate them.
  bg.directAo = r.opts.gpuCull === 'bounds' && !r._stencilActive && msaa === 1 && d1xView && postDepth === d1xView ? {
    depth: postDepth, color: rt.hv,
    all: aoDepth === postDepth ? bg.occlusion.all : g('sg', frame, postDepth, rt.hv, clm),
    blur: aoDepth === postDepth ? bg.blur : [blur(0, rt.sAv, postDepth), blur(1, rt.sBv, postDepth)],
  } : null;
  const gb0View = rt.gb0v ?? r._oceanFallback.gbZeroView;
  const gb1View = rt.gb1v ?? r._oceanFallback.gbZeroView;
  bg.gbufRes = msaa > 1 && rt.gb0mv && rt.gb1mv ? g('gbRes', rt.gb0mv, rt.gb1mv) : null;
  bg.ssr = rt.ssrv && postDepth ? g('ssr', frame, rt.hv, postDepth, clm, gb0View, gb1View) : null;
  bg.ssrBlur = rt.ssrv && rt.ssrBv && postDepth ? [
    g('sb', frame, rt.ssrv, postDepth, part(blurBuffer, 0, SSAO_BLUR_UNIFORM_BYTES), clm),
    g('sb', frame, rt.ssrBv, postDepth, part(blurBuffer, 1, SSAO_BLUR_UNIFORM_BYTES), clm),
  ] : null;
  const aoView = r._ext?.xegtaoView ?? rt.sAv;
  const autoExpBuf = r._ext?.autoExposureBuffer ?? r._oceanFallback.autoExpBuf;
  bg.taa = rt.tAv && postDepth ? [rt.tAv, rt.tBv].map((history) => g('taa', frame, rt.hv, history, postDepth, ssr, clm, aoView, bloomView, gb0View, gb1View, envSrc.envView, envSrc.sampler)) : null;
  const hasBloomRt = Boolean(rt.b0v && rt.b1v && rt.b2v && rt.bOutv);
  bg.bloomDn = hasBloomRt ? [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('blDn', part(bloomBuffer, 0, BLOOM_UNIFORM_BYTES), v, clm, rt.b0v, rt.b1v, rt.b2v) : null)) : null;
  bg.bloomUp = hasBloomRt ? g('blUp', part(bloomBuffer, 1, BLOOM_UNIFORM_BYTES), rt.b0v, rt.b1v, rt.b2v, clm, rt.bOutv) : null;
  bg.comp = oceanSrc && postDepth
    ? [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('cp', frame, v, bloomView, clm, aoView, ssr, rt.csv ?? bloomView, postDepth, oceanSrc.causticView, { buffer: oceanSrc.waterUniBuf }, { buffer: autoExpBuf }, gb0View, gb1View, envSrc.envView, envSrc.sampler) : null))
    : null;
  bg.wboitRes = rt.wbAv && rt.wbRv ? g('wboitRes', frame, rt.wbAv, rt.wbRv) : null;
  bg.ssContact = rt.csv && aoDepth ? g('cs', frame, aoDepth) : null;
}

export function renderHdrPath(r, c) {
  const { enc, lists, opts, viewport, eye, msaa, seeThrough, smooth, useGpuCull, clearValue, wantZPrepass, drawCulledMain, drawCustom, worldDepth, custom, computes, layerMask = 1 } = c;
  const rt = r._rt, bg = r._bg, pipes = r._pipes, s = r._settings, e = s.environment, width = r.width, height = r.height;
  const hasOrder = Boolean(r._world?.hasRenderOrder), getG3 = (l) => r._getGroup3ForLayout(l);
  const ext = r._ext, vsmOn = Boolean(r._worldPasses?.vsmActive), rvtOn = Boolean(r._worldPasses?.rvtActive);
  const ao = (s.ssao || s.ssgi) && smooth, ssr = r._has('ssr'), taa = r._has('taa') && !viewport, hasCustom = custom.length > 0;
  const customNeedsOpq = computes.some((x) => x.needsOpaqueColor) || custom.some((x) => x.needsOpaqueColor);
  const customNeedsDepth = computes.some((x) => x.needsDepth) || custom.some((x) => x.needsDepth);
  const ssssOn = Boolean(!r._aside && smooth && r._ssss && r._worldHasSsss?.() && rt.ssssDiffv && rt.ssssTmpv && r._stencilActive);
  const contactSun = Boolean(s.contactShadows && smooth && !r._aside && e.sunIntensity > 1e-4);
  const needsDepth = seeThrough || ao || ssr || taa || contactSun || ssssOn || r._depthRequests > 0 || r._motionRequests > 0 || r._visProviders.size > 0 || Boolean(r._preLightingHook) || Boolean(r._oceanIfft) || worldDepth || customNeedsDepth || Boolean(ext?.needsDepth);
  const needTrBg = lists.water.length > 0 || lists.glass.length > 0;
  const part = r._part;
  // AO and its bilateral blur run before blend/WBOIT. Sample the stored opaque
  // attachments directly only when no intervening pass needs the snapshots.
  const directAo = ao && r.opts.gpuCull === 'bounds' && !msaa && !r._stencilActive && !needTrBg
    && !hasCustom && !computes.length && !ext && !r._preLightingHook && !r._visProviders.size
    && !r._oceanIfft && !worldDepth && !vsmOn && !rvtOn && !contactSun && !r._strands?.hasActive
    && !r._depthRequests && !r._motionRequests && !(r._motionPass && rt.mvv) && !r._aside && !viewport && !part
    && bg.directAo && bg.directAo.depth === (rt.dDepthV ?? rt.dv) && bg.directAo.color === rt.hv;
  // Split `needOcCopy` from `needOdCopy`: SSAO-only (`ssgi: false`) with wboit/blend skips `rgba16float` `h -> oc` copy completely (`P0-5`)!
  const captureOpq = Boolean(rt.oc && (needTrBg || (s.ssgi && seeThrough && !directAo) || customNeedsOpq || Boolean(r._preLightingHook) || Boolean(ext?.needsOpaqueColor)));
  const drsActive = Boolean(part) || (!viewport && !r._aside && (r._drsScale ?? 1) < 0.999);
  const drsW = part ? part.w : drsActive ? (width >= 2 ? Math.max(2, Math.round(width * r._drsScale) & ~1) : 1) : width;
  const drsH = part ? part.h : drsActive ? (height >= 2 ? Math.max(2, Math.round(height * r._drsScale) & ~1) : 1) : height;
  const drsVp = drsActive ? [0, 0, drsW, drsH] : null;
  const drsHalfVp = drsActive
    ? [0, 0, Math.max(1, Math.min(r._halves[0][0], Math.round((r._halves[0][0] * drsW) / Math.max(1, width)))),
      Math.max(1, Math.min(r._halves[0][1], Math.round((r._halves[0][1] * drsH) / Math.max(1, height))))]
    : null;
  const applyDrsVp = (pass) => { if (drsActive) { pass.setViewport?.(0, 0, drsW, drsH, 0, 1); pass.setScissorRect?.(part?.x ?? 0, part?.y ?? 0, part?.sw ?? drsW, part?.sh ?? drsH); } };
  const ts = (name) => r._tsWrites?.(name);
  const oceanWl = r._oceanIfft ? (r._oceanIfft.waterLevelOverride != null ? r._oceanIfft.waterLevelOverride - r._rteOrigin[1] : e.waterLevel - r._rteOrigin[1]) : 0;
  const oceanUnderwater = Boolean(r._oceanIfft && eye[1] < oceanWl + 0.15);
  let calls = 0, triangles = 0;

  const activeVis = r._activeVisProviders();
  const visCtx = activeVis.length ? { ...c.ctx, targets: r.getFrameGraphTargets() } : null;
  for (const vp of activeVis) vp.prepare?.(visCtx);
  if (r._strands?.hasActive) {
    if (!r._aside) r._strands.dispatchSurfaceBinding?.(enc, r);
    r._strands.syncUniforms(enc, r);
    if (!r._aside) calls += r._strands.encodeDom(enc, r);
  }

  // Early opaque Z-prepass (for surface contact shadows when sun is up, > 8 clustered lamps, or large non-MSAA scenes).
  const stOn = Boolean(r._stencilActive);
  let prepassRan = false;
  if (wantZPrepass) {
    // Opaque loads this same depth attachment. Its raster bounds must match
    // even when replaying a bundle recorded at another render scale.
    let zCalls = 0;
    const camMask = (layerMask ?? 1) >>> 0;
    const hasGlobalClip = (r._clipPlanes?.length ?? 0) > 0;
    const ex = r._asideExclude;
    const pO = pipes.use('zPreO'), pOCW = pipes.use('zPreOCW'), pD = pipes.use('zPreD');
    const pOClip = pipes.use('zPreOClip'), pOCWClip = pipes.use('zPreOCWClip'), pDClip = pipes.use('zPreDClip');
    const isExcluded = (it) => Boolean(ex && it.r && (ex.has(it.r.id) || (it.r.parent && ex.has(it.r.parent.id)) || (it.n > 1 && it.r.group?.records?.every((x) => x.visible === false || ex.has(x.id) || (x.parent && ex.has(x.parent.id))))));
    const zKey = (it, inBundle = false) => {
      if (!inBundle && it.n === 1 && it.r?.visible === false) return null;
      if ((((it.layerMask ?? 1) >>> 0) & camMask) === 0) return null;
      if (isExcluded(it)) return null;
      return zPreKeyFor(it, ZPRE_MAP_HDR, hasGlobalClip);
    };
    const zEligible = (it, inBundle = false) => Boolean(zKey(it, inBundle));
    const zPipe = (it, inBundle = false) => {
      const k = zKey(it, inBundle);
      if (!k) return null;
      if (k === 'zPreO') return pO;
      if (k === 'zPreOCW') return pOCW;
      if (k === 'zPreD') return pD;
      if (k === 'zPreOClip') return pOClip;
      if (k === 'zPreOCWClip') return pOCWClip;
      if (k === 'zPreDClip') return pDClip;
      return pipes.use(k);
    };
    const zDepthAtt = (loadOp = 'clear') => ({
      view: rt.dv, depthClearValue: 0, depthLoadOp: loadOp, depthStoreOp: 'store',
      ...(stOn ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'discard' } : null),
    });
    if (useGpuCull && r._culler) {
      zCalls = r._culler.drawDepthPrepass(enc, rt.dv, r._world, bg.mainScene, { layerMask: camMask, hasGlobalClip, exclude: ex, applyViewport: applyDrsVp });
      // Also draw non-culled still/displaced defineMaterial casters into the same early depth buffer.
      const culledItems = new Set(r._culler.batches.map((b) => b.item));
      const extraZ = lists.main.filter((it) => !culledItems.has(it) && zPipe(it, false));
      if (extraZ.length) {
        const zp = enc.beginRenderPass({ label: 'hdr-z-prepass', colorAttachments: [], depthStencilAttachment: zDepthAtt(zCalls > 0 ? 'load' : 'clear') });
        applyDrsVp(zp);
        zp.setBindGroup(0, bg.mainScene); zp.setBindGroup(1, bg.mi);
        zp.setVertexBuffer(0, r._world.vertexBuffer); zp.setVertexBuffer(1, r._world.extraBuffer);
        let curP = null, curFmt = null;
        for (const it of extraZ) {
          const dp = zPipe(it, false);
          if (!dp || !bindPipelineGroups23(zp, pipes, dp, it.uniforms, bg.empty, null)) continue;
          const fmt = it.mesh.indexFormat ?? 'uint32';
          if (fmt !== curFmt) { curFmt = fmt; zp.setIndexBuffer(fmt === 'uint16' ? r._world.indexBuffer16 : r._world.indexBuffer, fmt); }
          if (dp !== curP) { curP = dp; zp.setPipeline(dp); }
          zp.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
          zCalls++;
        }
        zp.end();
      }
    } else if (lists.main.some((it) => zPipe(it, false))) {
      const emitZ = (t, inBundle = false) => {
        t.setBindGroup(0, bg.mainScene); t.setBindGroup(1, bg.mi);
        t.setVertexBuffer(0, r._world.vertexBuffer); t.setVertexBuffer(1, r._world.extraBuffer);
        let curP = null, curFmt = null, zc = 0;
        for (const it of lists.main) {
          // Thin detail contributes little to occlusion. Its normal opaque
          // draw still tests and writes depth with the same full mesh.
          if (r.opts.gpuCull === 'bounds' && it.mesh?.source?.depthPrepass === false) continue;
          const dp = zPipe(it, inBundle);
          if (!dp) continue;
          if (!bindPipelineGroups23(t, pipes, dp, it.uniforms, bg.empty, null)) continue;
          const fmt = it.mesh.indexFormat ?? 'uint32';
          if (fmt !== curFmt) { curFmt = fmt; t.setIndexBuffer(fmt === 'uint16' ? r._world.indexBuffer16 : r._world.indexBuffer, fmt); }
          if (dp !== curP) { curP = dp; t.setPipeline(dp); }
          t.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
          zc++;
        }
        return zc;
      };
      const hasPendingPipe = lists.main.some((it) => zEligible(it, true) && !zPipe(it, true));
      if (r.opts.gpuCull !== 'bounds' && typeof r.device.createRenderBundleEncoder === 'function' && pipes.depthOnlyBundles !== false && !ex && !hasPendingPipe) {
        const zBKey = `${camMask}:${hasGlobalClip ? 1 : 0}`;
        let cached = r._bundles.zPre?.get(zBKey);
        if (!cached) {
          const bEnc = r.device.createRenderBundleEncoder({ colorFormats: [], depthStencilFormat: r._depthFormat ?? 'depth32float', sampleCount: s.msaa });
          const zc = emitZ(bEnc, true);
          cached = { bundle: bEnc.finish(), calls: zc };
          (r._bundles.zPre ??= new Map()).set(zBKey, cached);
        }
        zCalls = cached.calls;
        if (zCalls > 0) {
          const zp = enc.beginRenderPass({ label: 'hdr-z-prepass', colorAttachments: [], depthStencilAttachment: zDepthAtt('clear') });
          applyDrsVp(zp);
          zp.executeBundles([cached.bundle]);
          zp.end();
        }
      } else {
        const zp = enc.beginRenderPass({ label: 'hdr-z-prepass', colorAttachments: [], depthStencilAttachment: zDepthAtt('clear') });
        applyDrsVp(zp);
        zCalls = emitZ(zp, false);
        zp.end();
      }
    }
    if (zCalls > 0) { prepassRan = true; calls += zCalls; }
  }

  // Single-sample copy/resolve of early depth into rt.od for direct-sun surface contact shadows (4x MSAA uses dRes; 1x stencil uses dCopy1x; 1x depth32float uses copyTextureToTexture).
  const wantEarlyContactCopy = Boolean(r._contactShadowBitReady && rt.od && rt.odv);
  if (wantEarlyContactCopy) {
    if (prepassRan) {
      if (msaa) {
        const drPipe = pipes.use('dRes') ?? (pipes.described.dRes ? pipes.get('dRes') : null);
        if (drPipe && bg.dRes) {
          const ep = enc.beginRenderPass({ label: 'early-depth-resolve', colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
          applyDrsVp(ep);
          ep.setPipeline(drPipe); ep.setBindGroup(0, bg.dRes); ep.draw(3); calls++;
          ep.end();
        } else {
          pipes.start(['dRes']);
        }
      } else if (stOn) {
        const cpPipe = pipes.use('dCopy1x') ?? (pipes.described.dCopy1x ? pipes.get('dCopy1x') : null);
        if (cpPipe && bg.dCopy1x) {
          const ep = enc.beginRenderPass({ label: 'early-depth-copy', colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
          applyDrsVp(ep);
          ep.setPipeline(cpPipe); ep.setBindGroup(0, bg.dCopy1x); ep.draw(3); calls++;
          ep.end();
        } else {
          pipes.start(['dCopy1x']);
        }
      } else {
        enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, [width, height, 1]);
      }
    } else {
      // No early-depth casters rendered on this frame: clear rt.od so stale prior-frame depth cannot cast ghosts.
      const clr = enc.beginRenderPass({ label: 'early-depth-clear', colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      clr.end();
    }
  }

  const wantCullPass2 = Boolean(useGpuCull && !msaa && r._culler?.hasPass2Pending);
  if (r._aside) r._rttClobberedDepth = true;
  const gbufActive = Boolean(pipes._gbufActive && rt.gb0v && rt.gb1v && (!msaa || (rt.gb0mv && rt.gb1mv)));
  const hasUserPostOpaque = gbufActive && custom.some((x) => x.stage === 'postOpaque' && !x.desc?.builtinOpaqueGbuf);
  const keepStencilAfterP2 = stOn && (msaa || seeThrough || hasCustom || ssssOn);
  const keepStencil = keepStencilAfterP2 || (stOn && (wantCullPass2 || hasUserPostOpaque));
  const gbClear = { r: 0, g: 0, b: 0, a: 0 };
  const mainColorAtt = msaa
    ? (hasUserPostOpaque
      ? { view: rt.hmv, clearValue, loadOp: 'clear', storeOp: 'store' }
      : { view: rt.hmv, resolveTarget: captureOpq ? (rt.ocv0 ?? rt.ocv) : rt.hv, clearValue, loadOp: 'clear', storeOp: 'discard' })
    : { view: rt.hv, clearValue, loadOp: 'clear', storeOp: 'store' };
  const opaqueColorAttachments = gbufActive
    ? [mainColorAtt, { view: msaa ? rt.gb0mv : rt.gb0v, clearValue: gbClear, loadOp: 'clear', storeOp: 'store' }, { view: msaa ? rt.gb1mv : rt.gb1v, clearValue: gbClear, loadOp: 'clear', storeOp: 'store' }]
    : [mainColorAtt];
  // Full HDR cinema path — ALWAYS enforces TBDR storeOp: 'discard' on transient 4x MSAA color (unless split for user custom postOpaque)!
  const solid = enc.beginRenderPass({
    label: 'hdr-opaque',
    ...(ts('opaque') ?? {}),
    colorAttachments: opaqueColorAttachments,
    depthStencilAttachment: {
      view: rt.dv, depthClearValue: 0, depthLoadOp: prepassRan ? 'load' : 'clear', depthStoreOp: needsDepth || activeVis.length || wantCullPass2 || hasUserPostOpaque ? 'store' : 'discard',
      ...(stOn ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: keepStencil ? 'store' : 'discard' } : null),
    },
  });
  applyDrsVp(solid);
  solid.setBindGroup(0, bg.mainScene);
  if (useGpuCull) {
    calls += drawCulledMain(solid, false, !prepassRan);
  } else {
    const bc = !drsActive ? r._tryExecuteBundle(solid, 'main', lists.main, gbufActive ? ['rgba16float', 'rgba8unorm', 'rgb10a2unorm'] : ['rgba16float'], s.msaa, bg.mainScene, false, layerMask) : -1;
    calls += bc >= 0 ? bc : r._draw(solid, lists.main, false, null, Boolean(hasCustom || viewport || drsActive), { layerMask });
  }
  if (lists.lines?.length) { solid.setBindGroup(0, bg.mainScene); calls += r._draw(solid, lists.lines, false, null, false, { layerMask }); }
  if (lists.points?.length) { solid.setBindGroup(0, bg.mainScene); calls += r._draw(solid, lists.points, false, null, false, { layerMask }); }
  solid.setBindGroup(0, bg.mainScene);
  calls += r._drawScatter(solid, (sc) => ((sc.layerMask != null && ((sc.layerMask & layerMask) === 0)) ? null : sc.pipe), (sc, p) => {
    if (!bindPipelineGroups23(solid, pipes, p, sc.uniformGroup, bg.empty, (l) => r._getGroup3ForLayout(l, sc.receiveSkyMap === false ? { scatterSky: false } : null))) return false;
    solid.setBindGroup(1, sc.drawGroup);
    solid.drawIndexedIndirect(sc.draw, 0); triangles += Math.round((sc.mesh.count / 3) * sc.visible);
  });
  calls += drawCustom(solid, 'postOpaque', true, false, gbufActive ? 'builtin' : null);
  const strandAfterSky = Boolean(r._strands?.hasActive && s.msaa <= 1 && !((s.taa && s.aov === 0) || ext?.state?.taau));
  if (r._strands?.hasActive && !strandAfterSky) calls += r._strands.encodeOpaque(solid, r, layerMask);
  const skyP = pipes.use('sky') ?? pipes.get('sky');
  if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, bg.sky); solid.draw(3); calls++; }
  if (strandAfterSky) calls += r._strands.encodeOpaque(solid, r, layerMask);
  calls += drawCustom(solid, 'postOpaque', false, false, gbufActive ? 'builtin' : null);
  solid.end();

  // True two-pass Hi-Z rescue for normal GPU-culled instances: rebuild HZB from Pass-1 depth, rescue disoccluded instances, draw into rt.hv + rt.dv!
  const p2DepthView = rt.dDepthV ?? rt.dv;
  if (wantCullPass2 && p2DepthView) {
    r._culler.dispatchPass2(enc, r._steadyViewProj, p2DepthView, drsW, drsH, r._fF[55], layerMask);
    const p2 = enc.beginRenderPass({
      label: 'hdr-opaque-pass2',
      colorAttachments: gbufActive
        ? [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }, { view: rt.gb0v, loadOp: 'load', storeOp: 'store' }, { view: rt.gb1v, loadOp: 'load', storeOp: 'store' }]
        : [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: {
        view: rt.dv, depthLoadOp: 'load', depthStoreOp: needsDepth || activeVis.length || hasUserPostOpaque ? 'store' : 'discard',
        ...(stOn ? { stencilLoadOp: 'load', stencilStoreOp: keepStencilAfterP2 || hasUserPostOpaque ? 'store' : 'discard' } : null),
      },
    });
    applyDrsVp(p2);
    p2.setBindGroup(0, bg.mainScene);
    calls += drawCulledMain(p2, false, true, true);
    p2.end();
  }

  // Dedicated 1-target pass for user-made `postOpaque` custom render passes when lazy 2-target G-buffers are active.
  if (hasUserPostOpaque) {
    const up = enc.beginRenderPass({
      label: 'hdr-post-opaque-custom',
      colorAttachments: [msaa
        ? { view: rt.hmv, resolveTarget: captureOpq ? (rt.ocv0 ?? rt.ocv) : rt.hv, loadOp: 'load', storeOp: 'discard' }
        : { view: rt.hv, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: {
        view: rt.dv, depthLoadOp: 'load', depthStoreOp: needsDepth || activeVis.length ? 'store' : 'discard',
        ...(stOn ? { stencilLoadOp: 'load', stencilStoreOp: keepStencilAfterP2 ? 'store' : 'discard' } : null),
      },
    });
    applyDrsVp(up);
    calls += drawCustom(up, 'postOpaque', true, false, 'user');
    calls += drawCustom(up, 'postOpaque', false, false, 'user');
    up.end();
  }

  // Single-sample MSAA resolve for surface G-buffers (avoids hardware averaging of octahedral normals & roughness).
  if (gbufActive && msaa && bg.gbufRes) {
    const grPipe = pipes.use('gbufRes') ?? pipes.get('gbufRes');
    if (grPipe) {
      const grp = enc.beginRenderPass({
        label: 'gbuf-resolve',
        colorAttachments: [
          { view: rt.gb0v, loadOp: 'clear', storeOp: 'store', clearValue: gbClear },
          { view: rt.gb1v, loadOp: 'clear', storeOp: 'store', clearValue: gbClear },
        ],
      });
      applyDrsVp(grp);
      grp.setPipeline(grPipe);
      grp.setBindGroup(0, bg.gbufRes);
      grp.draw(3);
      grp.end();
      calls++;
    }
  }

  // VisBuffer provider hooks (rasterPass/renderVisBuffer -> resolvePass/resolveShading for meshlet CLOD/VisBuffer).
  for (const vp of activeVis) {
    (vp.rasterPass ?? vp.renderVisBuffer)?.(enc, visCtx);
    (vp.resolvePass ?? vp.resolveShading)?.(enc, visCtx);
    calls++;
  }

  const size = [drsW, drsH, 1], fullSize = [width, height, 1];
  // When msaa === 1 and only TAA/SSR/postProcess need depth (no water/glass/AO/contact/preLighting/inline depth reads), read rt.dDepthV directly — skip the 8.3 MB depth copy!
  const inlineDepthCustom = r._working('render').some((x) => x.needsDepth && (x.stage === 'postOpaque' || x.stage === 'transparent'));
  const needOdCopy = Boolean(rt.od && needsDepth && (msaa || needTrBg || (ao && !directAo) || ssssOn || Boolean(ext?.xegtaoView) || vsmOn || rvtOn || activeVis.length > 0 || Boolean(r._preLightingHook) || worldDepth || inlineDepthCustom || Boolean(ext?.needsDepth) || (stOn && (r._motionRequests > 0 || ssr || taa))));
  if (needOdCopy) {
    if (msaa) {
      const p = enc.beginRenderPass({ label: 'depth-resolve', colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      applyDrsVp(p);
      const drPipe = pipes.get('dRes');
      if (drPipe) { p.setPipeline(drPipe); p.setBindGroup(0, bg.dRes); p.draw(3); calls++; }
      p.end();
    } else if (stOn) {
      // WebGPU 1.0 forbids copyTextureToTexture on depth24plus-stencil8 -> run 3-vert depth-only pass into depth32float rt.od!
      const p = enc.beginRenderPass({ label: 'depth-copy-1x', colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      applyDrsVp(p);
      const cpPipe = pipes.use('dCopy1x') ?? pipes.get('dCopy1x');
      if (cpPipe && bg.dCopy1x) { p.setPipeline(cpPipe); p.setBindGroup(0, bg.dCopy1x); p.draw(3); calls++; }
      p.end();
    } else enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, fullSize);
    r._depthInDv = false;
    if (!r._aside) { r._hasDepth = !viewport; if (!viewport) { r._lastDepthW = drsW; r._lastDepthH = drsH; } }
  } else if (needsDepth) {
    r._depthInDv = !msaa && Boolean(rt.dDepthV ?? rt.dv);
    if (!r._aside) { r._hasDepth = !viewport; if (!viewport) { r._lastDepthW = drsW; r._lastDepthH = drsH; } }
  }
  const d1xView = rt.dDepthV ?? rt.dv;
  const postDepth = !msaa && d1xView && (!rt.d || (rt.d.sampleCount ?? 1) === 1) ? d1xView : rt.odv;
  const postDepthTex = (needOdCopy && rt.od) ? rt.od : (!msaa && !stOn && rt.d ? rt.d : (rt.od ?? null));
  const aoDepth = directAo ? postDepth : (rt.odv ?? postDepth);
  if (worldDepth) r._worldPasses.encodePostDepth(enc, c.ctx, aoDepth, drsW, drsH);
  if (captureOpq && msaa) enc.copyTextureToTexture({ texture: rt.oc }, { texture: rt.h }, size);
  let tdResolved = false;
  const resolveMsaaStencilToTd = (extraMask = 0) => {
    if (tdResolved || !msaa || !stOn || !rt.td || !rt.tdv || !rt.odv) return;
    tdResolved = true;
    const cp = enc.beginRenderPass({
      label: 'stencil-td-depth-copy', colorAttachments: [],
      depthStencilAttachment: { view: rt.tdv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store', stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'store' },
    });
    applyDrsVp(cp);
    const tdPipe = pipes.use('dCopyToTd') ?? pipes.get('dCopyToTd');
    if (tdPipe && bg.dCopyToTd) { cp.setPipeline(tdPipe); cp.setBindGroup(0, bg.dCopyToTd); cp.draw(3); calls++; }
    cp.end();
    const stMask = (r._opaqueStencilMask | extraMask) & 0xff;
    if (stMask !== 0 && bg.stRes) {
      const sp = enc.beginRenderPass({
        label: 'stencil-bit-resolve', colorAttachments: [],
        depthStencilAttachment: { view: rt.tdv, depthReadOnly: true, stencilLoadOp: 'load', stencilStoreOp: 'store' },
      });
      applyDrsVp(sp);
      sp.setBindGroup(0, bg.stRes);
      for (let b = 0; b < 8; b++) {
        if ((stMask & (1 << b)) === 0) continue;
        const bp = pipes.stencilResolveBit(b);
        if (!bp) continue;
        sp.setPipeline(bp); sp.setStencilReference(1 << b); sp.draw(3); calls++;
      }
      sp.end();
    }
  };
  // Lazy Skin-Only Depth-Equal Jimenez SSSS (`#714` + Wave 1 GE-047/048/049): 0 passes when off; strictly blurs diffuse on stencil == 1 leaving specular crisp & stencil == 0 untouched!
  if (ssssOn && aoDepth) {
    if (msaa && rt.dv) {
      calls += r._ssss.markMsaaStencil(enc, r, { msaaDepthStencilView: rt.dv, width, height, drsW, drsH, msaa: s.msaa, layerMask });
      resolveMsaaStencilToTd(1);
    }
    const ssssStView = msaa ? rt.tdv : rt.dv;
    if (ssssStView) {
      calls += r._ssss.execute(enc, r, {
        colorView: rt.hv, diffView: rt.ssssDiffv, tmpView: rt.ssssTmpv,
        depthView: aoDepth, stencilDepthView: ssssStView,
        width, height, drsW, drsH, msaa: s.msaa, layerMask,
      });
    }
  }
  if (captureOpq && !msaa) enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, size);
  // Live RVT world shading, projected OBB decals & Heitz LTC area lights onto rt.hv (0 passes when disabled!).
  if (rvtOn && !r._aside) calls += r._worldPasses.encodeRvtShade(enc, { depthView: aoDepth, targetView: rt.hv, width, height, drsW, drsH });
  if (ext && !r._aside) calls += ext.encodePostOpaque(enc, r, { depthView: aoDepth, opaqueView: rt.ocv ?? rt.hv, targetView: rt.hv, gb0View: gbufActive ? rt.gb0v : null, gb1View: gbufActive ? rt.gb1v : null, width, height, drsW, drsH });
  // G3 postOpaque compute passes (after opaque + depth resolve + lazy opaqueColor capture, before SSAO/transparents).
  calls += runStageComputes(r, enc, 'postOpaque', c.ctx);
  // Pre-lighting G-Buffer / depth-resolved hook for custom deferred decals or probe overlays.
  if (r._preLightingHook) r._preLightingHook({ encoder: enc, targets: r.getFrameGraphTargets(), frameUniformBuffer: c.ctx.frameUniformBuffer, time: c.ctx.time, camera: c.ctx.camera });
  if (r._motionPass && rt.mvv) {
    const mvDepth = rt.odv ?? (!msaa && rt.dv ? rt.dv : null);
    const mvDepthFmt = mvDepth === rt.dv ? r._depthFormat : 'depth32float';
    const prevInst = r._preSkin?.prevInstanceBuf ?? ext?._prevInstanceBuf ?? r._prevInstanceBuf ?? null;
    applyPendingHistoryResetsOp(r, enc, prevInst);
    const mc = mvDepth ? r._motionPass.encode(enc, {
      frameMatBg: bg.mainScene,
      depthView: mvDepth,
      depthFormat: mvDepthFmt,
      motionView: rt.mvv,
      prevInstanceBuf: prevInst,
      preSkin: r._preSkinActive ? r._preSkin : null,
      world: r._world,
      time: c.ctx.time,
      jitterX: r._taauJitter?.ndcX ?? 0,
      jitterY: r._taauJitter?.ndcY ?? 0,
      width,
      height,
      drsW,
      drsH,
    }) : 0;
    calls += mc;
    if (r._strands?.hasActive && mvDepth) {
      calls += r._strands.encodeMotion(enc, r, { motionView: rt.mvv, depthView: mvDepth, depthFormat: mvDepthFmt, layerMask, width, height, drsW, drsH });
    }
    if (mc > 0 && ext) ext.stats.motion++;
  }
  if (s.aov === 10 && rt.mvv && rt.hv) calls += runMotionAovPass(r, enc, rt.mvv, rt.hv, drsVp, width, height);
  if (vsmOn && rt.csv && !r._aside) {
    calls += r._worldPasses.encodeVsmShadow(enc, { depthView: aoDepth, targetView: rt.csv, blendMul: false, width, height, drsW, drsH });
  }

  if (ext?.xegtaoView && smooth && !r._aside) {
    calls += ext.encodeAo(enc, r, { depthView: aoDepth, colorView: (seeThrough && !ext.state.xegtao.aoOnly && rt.ocv) ? rt.ocv : rt.hv, width, height });
  } else if (ao && bg.occlusion && bg.blur) {
    const aoR8 = !s.ssgi && rt.sA?.format === 'r8unorm';
    const sGenPipe = aoR8 ? 'sGenR8' : 'sGen', sBlrPipe = aoR8 ? 'sBlrR8' : 'sBlr';
    const [hw, hh] = r._halves[0];
    const source = directAo ? bg.directAo.all : (seeThrough && s.ssgi && rt.ocv) ? bg.occlusion.behind : bg.occlusion.all;
    const blur = directAo ? bg.directAo.blur : bg.blur;
    calls += fullscreenPass(r, enc, rt.sAv, sGenPipe, source, 'clear', drsHalfVp, hw, hh, 'ssao-gen', 'aoMain')
      + fullscreenPass(r, enc, rt.sBv, sBlrPipe, blur[0], 'clear', drsHalfVp, hw, hh, 'ssao-blur-0', 'aoPrefilter')
      + fullscreenPass(r, enc, rt.sAv, sBlrPipe, blur[1], 'clear', drsHalfVp, hw, hh, 'ssao-blur-1', 'aoDenoise');
  }
  const hasStrandWboit = Boolean(r._strands?.hasSoftTips);
  const hasWboit = (lists.wboit?.length > 0) || hasStrandWboit;
  if (seeThrough || hasStrandWboit) {
    // Generate blurred opaque-scene mip pyramid only when frosted or roughness-mapped glass is present.
    if (captureOpq && (rt.ocMips ?? 1) > 1 && rt.ocMipV && lists.glass.length > 0) {
      const glassNeedsBlur = lists.glass.some((it) => {
        const l = it.r?.material?.look;
        return !l || l.roughness > 0.005 || Boolean(l.metallicRoughnessTexture || (l.texture && l.texture !== 'none'));
      });
      if (glassNeedsBlur) calls += runGlassBlurMipChain(r, enc, width, height, drsW, drsH);
    }
    // 1x transparent pass over resolved opaque color (rt.hv). Never alias writable depthStencilAttachment with sampled rt.odv:
    const writesDepth = lists.water.length > 0 || Boolean(c.transWritesDepth);
    const keepPostDepth = hasWboit || ssr || taa || oceanUnderwater || (needsDepth && !needOdCopy);
    let transDepth;
    let wboitDepthView;
    const transOpts = { sampleCount: 1, depthFormat: stOn ? 'depth24plus-stencil8' : 'depth32float', isTransparent: true, layerMask };
    if (!msaa) {
      transDepth = {
        view: rt.dv, depthLoadOp: 'load', depthStoreOp: keepPostDepth ? 'store' : 'discard',
        ...(stOn ? { stencilLoadOp: 'load', stencilStoreOp: hasWboit ? 'store' : 'discard' } : null),
      };
      wboitDepthView = rt.dv;
    } else if (stOn && rt.td && rt.tdv && rt.odv) {
      // 4x MSAA + opt-in stencil: copy depth32float rt.od -> 1x depth24plus-stencil8 rt.td, then resolve active opaque stencil bit-planes!
      resolveMsaaStencilToTd(0);
      transDepth = { view: rt.tdv, depthLoadOp: 'load', depthStoreOp: hasWboit ? 'store' : 'discard', stencilLoadOp: 'load', stencilStoreOp: hasWboit ? 'store' : 'discard' };
      wboitDepthView = rt.tdv;
    } else if (writesDepth && rt.td && rt.tdv && rt.od) {
      enc.copyTextureToTexture({ texture: rt.od }, { texture: rt.td }, fullSize);
      transDepth = { view: rt.tdv, depthLoadOp: 'load', depthStoreOp: hasWboit ? 'store' : 'discard' };
      wboitDepthView = rt.tdv;
    } else {
      transDepth = { view: rt.odv ?? rt.dv, depthReadOnly: true };
      wboitDepthView = rt.odv ?? rt.dv;
    }
    const sortEye = r._eye64 ?? eye;
    const hasWater = Boolean(bg.tr && !directAo && lists.water.length && bg.water);
    const hasGlass = Boolean(bg.tr && !directAo && lists.glass.length && bg.glass);
    const hasWaterGlass = hasWater || hasGlass;
    const hasOtherTrans = lists.blend.length > 0 || (lists.overlay?.length ?? 0) > 0 || custom.some((x) => x.stage === 'transparent');
    const splitTransGbuf = gbufActive && hasWaterGlass && hasOtherTrans;
    const wgDepth = splitTransGbuf
      ? {
        ...transDepth,
        ...(!transDepth.depthReadOnly ? { depthStoreOp: 'store' } : null),
        ...(transDepth.stencilStoreOp !== undefined ? { stencilStoreOp: 'store' } : null),
      }
      : transDepth;
    const wgTransOpts = gbufActive && hasWaterGlass ? { ...transOpts, gbufTrans: true } : transOpts;
    const p = enc.beginRenderPass({
      label: 'hdr-transparent',
      ...(ts('transparent') ?? {}),
      colorAttachments: gbufActive && hasWaterGlass
        ? [
          { view: rt.hv, loadOp: 'load', storeOp: 'store' },
          { view: rt.gb0v, loadOp: 'load', storeOp: 'store' },
          { view: rt.gb1v, loadOp: 'load', storeOp: 'store' },
        ]
        : [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: wgDepth,
    });
    applyDrsVp(p);
    if (hasWaterGlass) {
      p.setBindGroup(0, bg.tr);
      if (hasWater) {
        if (!r._oceanIfft && r._oceanFallback) r._oceanFallback.syncRte?.(r.device, r._rteActive ? r._rteOrigin : null);
        p.setBindGroup(2, bg.water);
        calls += r._draw(p, lists.water, false, null, false, wgTransOpts);
      }
      if (hasGlass) {
        p.setBindGroup(2, bg.glass);
        calls += r._draw(p, sortedItems(lists.glass, sortEye, hasOrder), false, null, false, wgTransOpts);
      }
    }
    if (!splitTransGbuf) {
      p.setBindGroup(0, bg.mainScene);
      calls += r._draw(p, sortedItems(lists.blend, sortEye, hasOrder), false, null, false, transOpts) + drawCustom(p, 'transparent');
      if (lists.overlay?.length) {
        p.setBindGroup(0, bg.mainScene);
        calls += r._draw(p, hasOrder ? sortedItems(lists.overlay, sortEye, true) : lists.overlay, false, null, false, transOpts);
      }
    }
    p.end();
    if (splitTransGbuf) {
      const pb = enc.beginRenderPass({
        label: 'hdr-transparent-blend',
        colorAttachments: [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: transDepth,
      });
      applyDrsVp(pb);
      pb.setBindGroup(0, bg.mainScene);
      calls += r._draw(pb, sortedItems(lists.blend, sortEye, hasOrder), false, null, false, transOpts) + drawCustom(pb, 'transparent');
      if (lists.overlay?.length) {
        pb.setBindGroup(0, bg.mainScene);
        calls += r._draw(pb, hasOrder ? sortedItems(lists.overlay, sortEye, true) : lists.overlay, false, null, false, transOpts);
      }
      pb.end();
    }
    // True Weighted Blended OIT MRT (rgba16float accum + r8unorm fragment revealage -> fullscreen resolve).
    if (hasWboit && rt.wbAv && rt.wbRv && bg.wboitRes) {
      const wp = enc.beginRenderPass({
        label: 'hdr-wboit',
        colorAttachments: [
          { view: rt.wbAv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
          { view: rt.wbRv, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: pipes.depthOnlyBundles === false
          ? { view: wboitDepthView, depthLoadOp: 'load', depthStoreOp: directAo ? 'store' : 'discard', ...(stOn ? { stencilLoadOp: 'load', stencilStoreOp: 'discard' } : null) }
          : { view: wboitDepthView, depthReadOnly: true, ...(stOn ? { stencilReadOnly: true } : null) },
      });
      applyDrsVp(wp);
      wp.setBindGroup(0, bg.mainScene);
      calls += r._draw(wp, lists.wboit, false, null, false, transOpts);
      if (hasStrandWboit) calls += r._strands.encodeWboit(wp, r, layerMask, transOpts.depthFormat);
      wp.end();
      calls += fullscreenPass(r, enc, rt.hv, 'wboitRes', bg.wboitRes, 'load', drsVp, width, height);
    }
  }
  if (ssr) {
    const vPass = !r._aside && r._wantSsrVndf?.() ? r._ssrVndfPass : null;
    if (vPass && !vPass.disposed && gbufActive && postDepth && rt.ssr) {
      const vW = Math.max(2, drsW | 0), vH = Math.max(2, drsH | 0);
      if (vPass.width !== vW || vPass.height !== vH) vPass.resize(vW, vH);
      const vRes = vPass.execute(enc, {
        colorView: rt.hv,
        depthView: postDepth,
        normalRoughView: rt.gb1v,
        motionView: rt.mvv ?? null,
        uvScale: drsActive ? [drsW / width, drsH / height] : [1, 1],
        viewProj: r._viewProj,
        invViewProj: r._invViewProj,
        camPos: eye,
        near: r._fF[55] || 0.05,
        far: r._fF[59] || 1500.0,
        time: c.ctx.time,
        frameIndex: r._frame,
        reset: r._taaReset,
        octNormalRough: true,
      });
      if (vRes?.outputTex) {
        enc.copyTextureToTexture(
          { texture: vRes.outputTex },
          { texture: rt.ssr },
          [Math.min(vRes.outputTex.width, rt.ssr.width), Math.min(vRes.outputTex.height, rt.ssr.height), 1],
        );
        calls += 3;
      }
    } else if (bg.ssr) {
      const [hw, hh] = r._halves[0];
      calls += fullscreenPass(r, enc, rt.ssrv, 'ssr', bg.ssr, 'clear', drsHalfVp, hw, hh);
      if (bg.ssrBlur && pipes.use('ssrBlr')) {
        calls += fullscreenPass(r, enc, rt.ssrBv, 'ssrBlr', bg.ssrBlur[0], 'clear', drsHalfVp, hw, hh)
          + fullscreenPass(r, enc, rt.ssrv, 'ssrBlr', bg.ssrBlur[1], 'clear', drsHalfVp, hw, hh);
      }
    }
  }
  if (ext && !r._aside) {
    calls += ext.encodePostProcess(enc, r, { ctx: c.ctx, eye, depthView: postDepth, depthTex: postDepthTex, motionView: rt.mvv ?? null, width, height, drsW, drsH });
  }
  const taauActive = Boolean(ext?.state?.taau && !ext.state.taau.disposed && postDepth && !r._aside);
  // Wave 6 B7: Selection Outline Pass (0 cost when selection is empty!).
  if (r._selectionIds?.size > 0 && r._selectionPass && !r._aside) {
    r._selectionPass.resize?.(width, height);
    const selSet = r._selectionIds;
    const drawSelected = (cmdEnc, maskView, depthView) => {
      const selItems = [];
      for (const it of r._world.lists.pick) {
        if (!it.n) continue;
        if (it.n === 1) {
          if (selSet.has(it.r?.id) || (it.r?.parent && selSet.has(it.r.parent.id))) selItems.push(it);
        } else {
          const recs = it.r?.group?.records;
          if (recs) for (const rec of recs) {
            if (rec.visible && (selSet.has(rec.id) || (rec.parent && selSet.has(rec.parent.id))) && rec.slot >= 0) selItems.push({ ...it, r: rec, first: rec.slot, n: 1 });
          }
        }
      }
      const sp = cmdEnc.beginRenderPass({
        label: 'selection-mask',
        colorAttachments: [{ view: maskView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        ...(depthView ? { depthStencilAttachment: { view: depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } } : null),
      });
      // The outline compute pass consumes a full-sized mask only after TAAU.
      if (!taauActive) applyDrsVp(sp);
      sp.setBindGroup(0, bg.pk);
      const n = r._draw(sp, selItems, false, null, false, { pick: true, pickLayout: pipes.layouts.pk, depthFormat: 'depth32float', sampleCount: 1, layerMask });
      sp.end();
      return n;
    };
    r._selectionPass.execute?.(enc, {
      colorTex: rt.h, colorView: rt.hv, depthView: postDepth, width, height, drsW: taauActive ? width : drsW, drsH: taauActive ? height : drsH,
      ids: selSet, opts: r._selectionOpts, drawSelected,
    });
    calls++;
  }
  // G3 postProcess compute & render passes (after transparents/SSR, before TAA/bloom/AgX composite).
  calls += runStageComputes(r, enc, 'postProcess', c.ctx);
  calls += runPostRenderPasses(r, enc, c.ctx, applyDrsVp);

  const runBloom = (srcIdx) => {
    const pDn = pipes.use('bCsDn') ?? pipes.get('bCsDn');
    const pUp = pipes.use('bCsUp') ?? pipes.get('bCsUp');
    if (pDn && pUp && r._halves && bg.bloomUp && bg.bloomDn?.[srcIdx]) {
      const bp = enc.beginComputePass({ label: 'post-bloom', ...(ts('bloom') ?? {}) });
      bp.setPipeline(pDn); bp.setBindGroup(0, bg.bloomDn[srcIdx]);
      bp.dispatchWorkgroups(Math.ceil(r._halves[0][0] / 16), Math.ceil(r._halves[0][1] / 16), 1);
      bp.setPipeline(pUp); bp.setBindGroup(0, bg.bloomUp);
      bp.dispatchWorkgroups(Math.ceil(r._halves[1][0] / 16), Math.ceil(r._halves[1][1] / 16), 1);
      bp.end();
      return 2;
    }
    return 0;
  };

  let from = 0, composited = false;
  const wantBloom = smooth && e.bloomStrength > 0.001 && Boolean(bg.bloomUp && bg.bloomDn);
  if (taa && !ext?.state?.taau && bg.taa?.[r._taaIndex]) {
    const to = 1 - r._taaIndex, histOut = to ? rt.tBv : rt.tAv;
    // Allow fused 2-target MRT TAA + AO/SSGI + mild bloom + AgX composite (`26.04`)!
    const canFuseTaaComp = smooth && !vsmOn && !ext?.hasPostEffects && !oceanUnderwater && !drsActive
      && opts.targetTexture === undefined && !viewport && opts.clear !== false && (!wantBloom || e.bloomStrength <= 0.45);
    const taaCompPipe = canFuseTaaComp ? pipes.use('taaComp') : null;
    if (taaCompPipe) {
      if (wantBloom) calls += runBloom(0);
      const swapView = r.context.getCurrentTexture().createView();
      const tp = enc.beginRenderPass({
        label: 'post-taa-composite',
        ...(ts('composite') ?? {}),
        colorAttachments: [
          { view: histOut, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          { view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
        ],
      });
      tp.setPipeline(taaCompPipe); tp.setBindGroup(0, bg.taa[r._taaIndex]); tp.draw(3); tp.end();
      calls++; composited = true;
    } else {
      calls += fullscreenPass(r, enc, histOut, 'taa', bg.taa[r._taaIndex], 'clear', drsVp, width, height);
    }
    r._taaIndex = to; r._taaReset = false; from = 1 + to;
  }
  if (!composited && wantBloom) calls += runBloom(from);
  if (!composited && opts.targetTexture !== null && bg.comp?.[from]) {
    const target = opts.targetTexture ?? r.context.getCurrentTexture(), isTexture = typeof target.createView === 'function';
    const format = opts.targetTexture ? (isTexture ? target.format : opts.targetFormat) : undefined;
    const tw = isTexture && target.width > 0 ? target.width : width, th = isTexture && target.height > 0 ? target.height : height;
    const targetView = isTexture ? target.createView((target.mipLevelCount ?? target._mipLevelCount ?? 1) > 1 ? { baseMipLevel: 0, mipLevelCount: 1 } : undefined) : target;
    calls += fullscreenPass(r, enc, targetView, compositePipe(pipes, format), bg.comp[from], opts.clear === false || part?.out ? 'load' : 'clear', viewport, tw, th, 'post-composite', ts('composite'));
  }
  if (r._motionPass && !r._aside && !r._preSkinActive) snapshotMotionInstancesOp(r, enc, r._world);
  const warmGb = Boolean(pipes._gbufActive && pipes._isGbufKey('pO'));
  const warmSv = pipes._sunVisActive, warmCs = pipes._contactShadowActive, warmDc = pipes._decalsActive;
  const warmG3 = (warmSv ? 1 : 0) | (warmCs ? 2 : 0) | (warmDc ? 4 : 0);
  const warmReady = warmGb ? pipes._gbufReady : pipes.ready;
  const warmBk = `pO${warmG3 ? `\0g${warmG3}` : ''}${warmGb ? '\0gb' : ''}`;
  if (!r._fullWarmed && !r._aside && r._frame >= 1 && lists.main.some((it) => it.pipe === 'pO') && !warmReady.has('pO') && !pipes.building.has(warmBk)) {
    r._fullWarmed = true;
    (async () => {
      if (!(await pipes._ensureDescribed('pO'))) return;
      const { _c: compute, ...desc } = pipes._desc(pipes.described.pO, pipes.traits, warmSv, warmCs, warmGb, warmDc);
      const made = await (compute ? pipes.device.createComputePipelineAsync(desc) : pipes.device.createRenderPipelineAsync(desc));
      if (!compute) pipes.tagPipeline(made, desc.layout);
      if (pipes._sunVisActive === warmSv && pipes._contactShadowActive === warmCs && pipes._decalsActive === warmDc) warmReady.set('pO', made);
      pipes.onReady();
    })().catch(() => { /* best-effort background warmup */ });
  }
  return { calls, triangles };
}

export function kickHdr(r, needSeeThrough = false, needTransDepth = false, withTrim = false) {
  if (!r.disposed && !r.deviceLost && r._pipes) {
    r._syncGbufState?.();
    r._ensureOptionalTargets(true, needSeeThrough, needTransDepth);
    r._writePost(); r._bind(); r.opts.onNeedsFrame?.();
  }
  const postNeed = r._settings.msaa > 1 ? (r._wantSurfaceGbuf?.() ? ['comp', 'dRes', 'gbufRes'] : ['comp', 'dRes']) : ['comp'];
  const trimNeed = withTrim && r._world?.lists ? r._activeTrimPipes(true) : [];
  return Promise.all([
    r._pipes?.start(postNeed),
    trimNeed.length ? r._pipes.ensureTrimmed(trimNeed, r._world.traits) : null,
  ]).then(() => undefined);
}
