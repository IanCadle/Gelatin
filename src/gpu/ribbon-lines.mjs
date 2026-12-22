// @gelatin/engine/gpu/ribbon-lines — Upgraded WebGPU 1.0 capsule-SDF wide line renderer (lazy-loaded).
// Features: crack-free capsule-SDF round joins & caps, dynamic doubling paramBuf (fixes 64-slot wraparound with zero in-flight destruction),
// world.extraBuffer per-vertex RGBA color & opacity, screen-px or worldUnits width, dashSize/gapSize, depthTest/depthWrite, blend presets, wireframe support, and r32uint pickAt().
import { COMMON_WGSL, G0_FM } from './pbr-include.mjs';
import { resolveBlendState } from './point-cloud.mjs';

const SLOT_BYTES = 256;
const HAS_CLIP_PLANES = COMMON_WGSL.includes('clipPlanes');
const CLIP_FN_WGSL = HAS_CLIP_PLANES
  ? `fn ribClipDiscard(wp:vec3f,xF:u32)->bool{
  let cnt=min(u_frame.clipMeta.x,6u);
  if(cnt==0u){return false;}
  let mask=u_frame.clipMeta.y|((xF>>16u)&63u);
  if(mask==0u){return false;}
  let inter=(xF&(1u<<22u))!=0u;
  var anyIn=false;
  for(var ci=0u;ci<cnt;ci++){
    if((mask&(1u<<ci))==0u){continue;}
    let pl=u_frame.clipPlanes[ci];
    let sd=dot(pl.xyz,wp)+pl.w;
    if(inter){if(sd>=0.0){anyIn=true;}}
    else if(sd<0.0){return true;}
  }
  return inter&&!anyIn;
}`
  : `fn ribClipDiscard(_wp:vec3f,_xF:u32)->bool{return false;}`;

function buildRibbonWgsl(pick) {
  return `${COMMON_WGSL}
${G0_FM}
${CLIP_FN_WGSL}
struct RibbonParams{hdr:vec4u,style:vec4f};
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>verts:array<f32>;
@group(1)@binding(2)var<storage,read>indices:array<u32>;
@group(1)@binding(3)var<uniform>u_rib:RibbonParams;
@group(1)@binding(4)var<storage,read>extras:array<u32>;

struct RibbonVsOut{
  @builtin(position)clip:vec4f,
  // Perspective-premultiplied (segInfo * clip.w) recovered via (i.segInfo * i.clip.w) for exact screen-space linear
  // interpolation without requiring Capabilities::LINEAR_INTERPOLATION (100% WebGPU 1.0 + Naga 31.0.1 legal!).
  @location(0)segInfo:vec4f,
  @location(1)vCol:vec4f,
  @location(2)worldPos:vec3f,
  @location(3)@interpolate(flat)worldLen:f32,
  @location(4)@interpolate(flat)materialId:u32,
  @location(5)@interpolate(flat)pickId:u32,
};

// 6 vertices per segment quad: (endBit: 0=start, 1=end; side: -1/+1).
const RIB_ENDS=array<f32,6>(0.0,1.0,1.0,0.0,1.0,0.0);
const RIB_SIDES=array<f32,6>(-1.0,-1.0,1.0,-1.0,1.0,1.0);

fn fetchExtraCol(gv:u32)->vec4f{
  let cnt=arrayLength(&extras);
  let idx=gv*4u;
  if(idx>=cnt){return vec4f(1.0);}
  return unpack4x8unorm(extras[idx]);
}

@vertex fn vs_ribbon_line(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->RibbonVsOut{
  let deg=RibbonVsOut(vec4f(2.0,2.0,2.0,1.0),vec4f(0.0),vec4f(1.0),vec3f(0.0),0.0,0u,0u);
  let inst=instances[ii];
  if((inst.ids.z&1u)==0u){return deg;}
  let seg=vi/6u;
  if(seg>=u_rib.hdr.y){return deg;}
  let cid=vi%6u;
  let isStrip=(u_rib.hdr.w&1u)!=0u;
  let idxAt=u_rib.hdr.x+select(seg*2u,seg,isStrip);
  let i0=indices[idxAt];
  let i1=indices[idxAt+1u];
  if(i0==0xffffffffu||i1==0xffffffffu){return deg;}
  let g0=u_rib.hdr.z+i0;
  let g1=u_rib.hdr.z+i1;
  let o0=g0*12u;
  let o1=g1*12u;
  var wp0=xPos(inst,vec3f(verts[o0],verts[o0+1u],verts[o0+2u]));
  var wp1=xPos(inst,vec3f(verts[o1],verts[o1+1u],verts[o1+2u]));
  var vc0=fetchExtraCol(g0);
  var vc1=fetchExtraCol(g1);
  var q0=u_frame.viewProj*vec4f(wp0,1.0);
  var q1=u_frame.viewProj*vec4f(wp1,1.0);
  let wEps=1e-4;
  if(q0.w<=wEps&&q1.w<=wEps){return deg;}
  if(q0.w<wEps){
    let t=clamp((wEps-q0.w)/max(q1.w-q0.w,1e-6),0.0,1.0);
    q0=mix(q0,q1,t);wp0=mix(wp0,wp1,t);vc0=mix(vc0,vc1,t);
  }else if(q1.w<wEps){
    let t=clamp((wEps-q1.w)/max(q0.w-q1.w,1e-6),0.0,1.0);
    q1=mix(q1,q0,t);wp1=mix(wp1,wp0,t);vc1=mix(vc1,vc0,t);
  }
  let vp=u_frame.viewport.xy;
  let s0=(q0.xy/q0.w)*vp*0.5;
  let s1=(q1.xy/q1.w)*vp*0.5;
  let dPx=s1-s0;
  let segLenPx=length(dPx);
  let dir=select(vec2f(1.0,0.0),dPx/max(segLenPx,1e-5),segLenPx>1e-4);
  let perp=vec2f(-dir.y,dir.x);
  let endBit=RIB_ENDS[cid];
  let side=RIB_SIDES[cid];
  let isEnd=endBit>0.5;
  var hwPx=max(u_rib.style.x,0.35);
  if((u_rib.hdr.w&4u)!=0u){
    let camU=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
    let ep=select(wp0,wp1,isEnd);
    let qEp=select(q0,q1,isEnd);
    let qUp=u_frame.viewProj*vec4f(ep+camU*max(u_rib.style.x,1e-5),1.0);
    let dUp=(qUp.xy/max(qUp.w,wEps)-qEp.xy/qEp.w)*vp*0.5;
    hwPx=max(length(dUp),0.4);
  }
  let pad=hwPx+1.0;
  let offPx=dir*select(-pad,pad,isEnd)+perp*(side*pad);
  let offNdc=offPx*(2.0*u_frame.viewport.zw);
  var clip=select(q0,q1,isEnd);
  clip.x+=offNdc.x*clip.w;
  clip.y+=offNdc.y*clip.w;
  let alongPx=select(-pad,segLenPx+pad,isEnd);
  let perpPx=side*pad;
  let wLen=length(wp1-wp0);
  return RibbonVsOut(clip,vec4f(alongPx,perpPx,segLenPx,hwPx)*clip.w,select(vc0,vc1,isEnd),select(wp0,wp1,isEnd),wLen,inst.ids.y,inst.ids.w);
}

fn evalRibbonCov(i:RibbonVsOut)->f32{
  let seg=i.segInfo*i.clip.w;
  let clampedX=clamp(seg.x,0.0,seg.z);
  let dist=length(vec2f(seg.x-clampedX,seg.y));
  let hw=seg.w;
  let aa=0.65;
  var cov=1.0-smoothstep(max(hw-aa,0.0),hw+aa,dist);
  if(hw<0.75){cov*=clamp(hw/0.75,0.25,1.0);}
  if((u_rib.hdr.w&8u)!=0u){
    let dash=max(u_rib.style.y,1e-4);
    let gap=max(u_rib.style.z,0.0);
    let period=dash+gap;
    if(period>1e-4&&gap>0.0){
      let coord=select(clampedX,(clampedX/max(seg.z,1e-4))*i.worldLen,(u_rib.hdr.w&4u)!=0u);
      let phase=coord-floor(coord/period)*period;
      if(phase>dash){return 0.0;}
    }
  }
  return cov;
}

${pick ? `@fragment fn fs_ribbon_pick(i:RibbonVsOut)->@location(0)u32{
  let m=materials[i.materialId];
  let xF=u32(round(max(m.windFlags.z,0.0)));
  if(ribClipDiscard(i.worldPos,xF)){discard;}
  let cov=evalRibbonCov(i);
  if(cov<0.04){discard;}
  return i.pickId;
}` : `fn evalRibbonFrag(i:RibbonVsOut)->vec4f{
  let m=materials[i.materialId];
  let xF=u32(round(max(m.windFlags.z,0.0)));
  if(ribClipDiscard(i.worldPos,xF)){discard;}
  let cov=evalRibbonCov(i);
  let mf=u32(round(max(m.windFlags.w,0.0)));
  let matOp=select(1.0,f32((mf>>8u)&4095u)*(1.0/4095.0),(mf&8u)!=0u);
  let op=select(matOp,u_rib.style.w,u_rib.style.w>=0.0);
  let alpha=clamp(op*i.vCol.a*cov,0.0,1.0);
  if(alpha<0.015){discard;}
  let al=m.baseColorRough.rgb*i.vCol.rgb;
  let col=max(al+m.emissiveStrength.rgb*m.emissiveStrength.w,vec3f(0.0));
  if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,al,vec3f(0.0,1.0,0.0),m.baseColorRough.w,0.0,1.0,i.clip.z,i.pickId,u_frame);}
  if((u_rib.hdr.w&2u)!=0u){
    let ul=(mf&4u)!=0u;
    return vec4f(directTm(col,i.clip.xy,u_frame.viewport.zw,select(u_frame.renderParams.x,1.0,ul),select(u_frame.renderParams.w,0.0,ul),(u_frame.modeParams.w>>24u)&3u),alpha);
  }
  return vec4f(col,alpha);
}
struct RibbonGbufOut{@location(0)c:vec4f,@location(2)gb1:vec4f};
@fragment fn fs_ribbon_line(i:RibbonVsOut)->@location(0)vec4f{return evalRibbonFrag(i);}
@fragment fn fs_ribbon_line_gbuf(i:RibbonVsOut)->RibbonGbufOut{return RibbonGbufOut(evalRibbonFrag(i),vec4f(0.0));}`}`;
}

export const RIBBON_LINE_WGSL = /* @__PURE__ */ buildRibbonWgsl(false);
export const RIBBON_PICK_WGSL = /* @__PURE__ */ buildRibbonWgsl(true);

function buildDepthStencil(depthFormat, depthTest, depthWrite, stencil = null) {
  const ds = {
    format: depthFormat,
    depthWriteEnabled: Boolean(depthTest && depthWrite),
    depthCompare: depthTest ? 'greater-equal' : 'always',
  };
  if (stencil && depthFormat === 'depth24plus-stencil8') {
    const face = (f) => ({
      compare: f?.compare ?? stencil.compare ?? 'always',
      failOp: f?.failOp ?? stencil.failOp ?? 'keep',
      depthFailOp: f?.depthFailOp ?? stencil.depthFailOp ?? 'keep',
      passOp: f?.passOp ?? stencil.passOp ?? 'keep',
    });
    ds.stencilFront = face(stencil.front);
    ds.stencilBack = face(stencil.back);
    ds.stencilReadMask = stencil.readMask ?? 0xff;
    ds.stencilWriteMask = stencil.writeMask ?? 0xff;
  }
  return ds;
}

export class RibbonLineDrawer {
  constructor(device, mainSceneLayout, a = 'rgba16float', b = 1) {
    this.device = device;
    this.mainSceneLayout = mainSceneLayout;
    const isOpts = typeof a === 'object' && a !== null;
    this.defaultFormat = isOpts ? (a.format ?? 'rgba16float') : typeof a === 'string' ? a : typeof b === 'string' ? b : 'rgba16float';
    this.defaultMsaa = isOpts ? (a.msaa ?? 1) : typeof a === 'number' ? a : typeof b === 'number' ? b : 1;
    this.pickLayout = isOpts ? (a.pickLayout ?? null) : null;
    this._mod = device.createShaderModule({ label: 'ribbon-line-shader', code: RIBBON_LINE_WGSL });
    this._pickMod = null;
    this._bgl = device.createBindGroupLayout({
      label: 'ribbon-line-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    this._pl = device.createPipelineLayout({ bindGroupLayouts: [mainSceneLayout, this._bgl] });
    this._pickPl = null;
    this.slots = 64;
    this.paramBuf = device.createBuffer({ label: 'ribbon-params', size: this.slots * SLOT_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._retiredBufs = [];
    this._whiteExtraBuf = null;
    this._paramData = new Uint32Array(8);
    this._paramF32 = new Float32Array(this._paramData.buffer);
    this._pipes = new Map();
    this._bgs = new Map();
    this._bufIds = new WeakMap();
    this._nextBufId = 1;
  }

  setPickLayout(pickLayout) {
    if (pickLayout && pickLayout !== this.pickLayout) {
      this.pickLayout = pickLayout;
      this._pickPl = null;
    }
  }

  _bufId(b) {
    if (!b) return 0;
    let id = this._bufIds.get(b);
    if (!id) { id = this._nextBufId++; this._bufIds.set(b, id); }
    return id;
  }

  _whiteExtra() {
    if (!this._whiteExtraBuf) {
      this._whiteExtraBuf = this.device.createBuffer({ label: 'ribbon-white-extra', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(this._whiteExtraBuf, 0, new Uint32Array([0xffffffff, 0, 0, 0]));
    }
    return this._whiteExtraBuf;
  }

  _flushRetired() {
    for (let i = 0; i < this._retiredBufs.length; i++) {
      try { this._retiredBufs[i].destroy(); } catch { /* gone with device */ }
    }
    this._retiredBufs.length = 0;
  }

  _ensureSlot(slotIndex) {
    if (slotIndex < this.slots) return;
    let next = this.slots;
    while (next <= slotIndex) next *= 2;
    this._retiredBufs.push(this.paramBuf);
    this.slots = next;
    this.paramBuf = this.device.createBuffer({ label: 'ribbon-params', size: next * SLOT_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._bgs.clear();
  }

  beginFrame(minSlots = 0) {
    this._flushRetired();
    if (minSlots > this.slots) this._ensureSlot(minSlots - 1);
  }

  /** Backward-compatible pipeline lookup keyed by `(format, msaa, direct)`. */
  getPipeline(format = this.defaultFormat, msaa = this.defaultMsaa, _direct = false) {
    return this._pipeline(format, msaa, 'depth32float', true, true, 'normal', resolveBlendState('normal', null).blend, false, null, null);
  }

  _pipeline(format, msaa, depthFormat, depthTest, depthWrite, blendKey, blend, pick, pickLayout, stencil, gbuf = false) {
    const gb = !pick && Boolean(gbuf);
    const stKey = stencil && depthFormat === 'depth24plus-stencil8' ? JSON.stringify(stencil) : '';
    const key = `${format}:${msaa}:${depthFormat}:${depthTest ? 1 : 0}:${depthWrite ? 1 : 0}:${pick ? 'pk' : blendKey}:${stKey}:${gb ? 1 : 0}`;
    let p = this._pipes.get(key);
    if (p) return p;
    if (pick) {
      const plLayout = pickLayout ?? this.pickLayout;
      if (!plLayout) return null;
      this._pickMod ??= this.device.createShaderModule({ label: 'ribbon-pick-shader', code: RIBBON_PICK_WGSL });
      const pl = plLayout === this.pickLayout
        ? (this._pickPl ??= this.device.createPipelineLayout({ bindGroupLayouts: [plLayout, this._bgl] }))
        : this.device.createPipelineLayout({ bindGroupLayouts: [plLayout, this._bgl] });
      p = this.device.createRenderPipeline({
        label: `ribbon-pick-${key}`,
        layout: pl,
        vertex: { module: this._pickMod, entryPoint: 'vs_ribbon_line' },
        fragment: { module: this._pickMod, entryPoint: 'fs_ribbon_pick', targets: [{ format: 'r32uint' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: buildDepthStencil(depthFormat, depthTest, depthWrite, stencil),
        multisample: { count: 1 },
      });
    } else {
      const clearGb = Boolean(gb && depthWrite);
      const t0Blend = clearGb && blend
        ? { color: blend.color, alpha: { srcFactor: 'zero', dstFactor: 'zero', operation: 'add' } }
        : blend;
      const targets = gb
        ? [{ format, blend: t0Blend }, { format: 'rgba8unorm', writeMask: 0 }, clearGb ? { format: 'rgb10a2unorm' } : { format: 'rgb10a2unorm', writeMask: 0 }]
        : [{ format, blend }];
      p = this.device.createRenderPipeline({
        label: `ribbon-line-${key}`,
        layout: this._pl,
        vertex: { module: this._mod, entryPoint: 'vs_ribbon_line' },
        fragment: { module: this._mod, entryPoint: clearGb ? 'fs_ribbon_line_gbuf' : 'fs_ribbon_line', targets },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: buildDepthStencil(depthFormat, depthTest, depthWrite, stencil),
        multisample: { count: msaa },
      });
    }
    this._pipes.set(key, p);
    return p;
  }

  _bindGroup(world) {
    const inst = world.instances.buffer, vert = world.vertexBuffer, idx = world.indexBuffer;
    const ext = world.extraBuffer ?? this._whiteExtra();
    const key = `${this._bufId(inst)}:${this._bufId(vert)}:${this._bufId(idx)}:${this._bufId(ext)}:${this._bufId(this.paramBuf)}`;
    let bg = this._bgs.get(key);
    if (!bg) {
      if (this._bgs.size > 16) this._bgs.clear();
      bg = this.device.createBindGroup({
        label: 'ribbon-line-bg',
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: inst } },
          { binding: 1, resource: { buffer: vert } },
          { binding: 2, resource: { buffer: idx } },
          { binding: 3, resource: { buffer: this.paramBuf, offset: 0, size: SLOT_BYTES } },
          { binding: 4, resource: { buffer: ext } },
        ],
      });
      this._bgs.set(key, bg);
    }
    return bg;
  }

  drawItem(pass, item, slotIndex, world, direct = false, widthPx = 1.75, format = this.defaultFormat, msaa = this.defaultMsaa, opts = null) {
    const look = item.r?.material?.look, raw = item.r?.material?.source;
    const isWire = Boolean(item.wireframe || opts?.wireframe || (item.wireCount > 0));
    const isStrip = opts?.isStrip ?? (!isWire && item.pipe === 'pLineStrip');
    const firstIndex = opts?.firstIndex ?? (isWire ? (item.wireFirstIndex ?? item.mesh.wireFirstIndex ?? item.mesh.firstIndex) : item.mesh.firstIndex);
    const count = opts?.count ?? (isWire ? (item.wireCount ?? item.mesh.wireCount ?? 0) : item.mesh.count);
    const segCount = isStrip ? Math.max(0, count - 1) : Math.floor(count / 2);
    if (segCount <= 0 || !item.n) return 0;

    const width = Math.max(0.1, Number(opts?.width ?? (isWire ? (look?.wireframeWidth ?? raw?.wireframeWidth ?? 1.25) : (look?.lineWidth ?? raw?.lineWidth ?? widthPx))) || widthPx);
    const worldUnits = Boolean(opts?.worldUnits ?? look?.lineWorldUnits ?? raw?.lineWorldUnits ?? false);
    const dashCfg = opts?.lineDash ?? look?.lineDash ?? raw?.lineDash ?? null;
    const dashSize = Number(opts?.dashSize ?? dashCfg?.[0] ?? 0) || 0;
    const gapSize = Number(opts?.gapSize ?? dashCfg?.[1] ?? 0) || 0;
    const dashed = dashSize > 0 && gapSize > 0;
    const depthTest = opts?.depthTest ?? ((look?.depthTest ?? raw?.depthTest) !== false);
    const blending = opts?.blending ?? look?.blending ?? raw?.blending ?? 'normal';
    const customBlend = opts?.blend ?? look?.blend ?? raw?.blend ?? null;
    const { blend, key: blendKey } = resolveBlendState(blending, customBlend);
    const opacityRaw = opts?.opacity ?? raw?.opacity;
    const opacity = opacityRaw != null && Number.isFinite(opacityRaw) ? opacityRaw : -1;
    const pick = Boolean(opts?.pick);
    const explicitDw = opts?.depthWrite ?? look?.depthWrite ?? raw?.depthWrite;
    const depthWrite = pick ? depthTest : (explicitDw != null ? Boolean(explicitDw) : (depthTest && blendKey === 'normal' && (opacity < 0 || opacity >= 0.999)));
    const depthFormat = opts?.depthFormat ?? 'depth32float';
    const stencil = opts?.stencil ?? look?.stencil ?? raw?.stencil ?? null;

    const pipe = this._pipeline(format, pick ? 1 : msaa, depthFormat, depthTest, depthWrite, blendKey, blend, pick, opts?.pickLayout ?? null, stencil, Boolean(opts?.gbuf));
    if (!pipe) return 0;

    this._ensureSlot(slotIndex);
    this._paramData[0] = (firstIndex ?? 0) >>> 0;
    this._paramData[1] = segCount >>> 0;
    this._paramData[2] = (item.mesh.baseVertex ?? 0) >>> 0;
    this._paramData[3] = ((isStrip ? 1 : 0) | (direct ? 2 : 0) | (worldUnits ? 4 : 0) | (dashed ? 8 : 0)) >>> 0;
    this._paramF32[4] = width * 0.5;
    this._paramF32[5] = dashSize;
    this._paramF32[6] = gapSize;
    this._paramF32[7] = opacity;
    this.device.queue.writeBuffer(this.paramBuf, slotIndex * SLOT_BYTES, this._paramData);

    pass.setPipeline(pipe);
    if (stencil && depthFormat === 'depth24plus-stencil8' && typeof pass.setStencilReference === 'function') {
      pass.setStencilReference((stencil.reference ?? 0) & 0xff);
    }
    pass.setBindGroup(1, this._bindGroup(world), [slotIndex * SLOT_BYTES]);
    pass.draw(segCount * 6, item.n, 0, item.first);
    return 1;
  }

  destroy() {
    this._flushRetired();
    try { this.paramBuf?.destroy(); } catch { /* gone with device */ }
    try { this._whiteExtraBuf?.destroy(); } catch { /* gone with device */ }
    this.paramBuf = this._whiteExtraBuf = null;
    this._pipes.clear();
    this._bgs.clear();
  }
}
