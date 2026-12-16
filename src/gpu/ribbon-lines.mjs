// @gelatin/engine/gpu/ribbon-lines — Camera-aligned screen-space quad ribbon lines fixing C-02 SwiftShader 1px line-list failure
import { COMMON_WGSL, G0_FM } from './pbr-include.mjs';

export const RIBBON_LINE_WGSL = `${COMMON_WGSL}${G0_FM}
struct RibbonParams{firstIndex:u32,baseVertex:u32,isStrip:u32,widthPx100:u32};
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>verts:array<f32>;
@group(1)@binding(2)var<storage,read>indices:array<u32>;
@group(1)@binding(3)var<uniform>u_rib:RibbonParams;
struct RibOut{@builtin(position)clip:vec4f,@location(0)color:vec3f,@location(1)@interpolate(flat)pickId:u32,@location(2)edge:f32};
fn loadPos(vi:u32)->vec3f{let o=(u_rib.baseVertex+vi)*12u;return vec3f(verts[o],verts[o+1u],verts[o+2u]);}
@vertex fn vs_ribbon_line(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->RibOut{
  let n=instances[ii];
  if((n.ids.z&1u)==0u){return RibOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),0u,0.0);}
  let m=materials[n.ids.y];
  let seg=vi/6u;let corner=vi%6u;
  let i0=indices[u_rib.firstIndex+select(seg*2u,seg,u_rib.isStrip!=0u)];
  let i1=indices[u_rib.firstIndex+select(seg*2u+1u,seg+1u,u_rib.isStrip!=0u)];
  let w0=xPos(n,loadPos(i0));let w1=xPos(n,loadPos(i1));
  var c0=u_frame.viewProj*vec4f(w0,1.0);var c1=u_frame.viewProj*vec4f(w1,1.0);
  let nearEps=0.001;
  if(c0.w<nearEps&&c1.w<nearEps){return RibOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),0u,0.0);}
  if(c0.w<nearEps){let t=(nearEps-c0.w)/max(c1.w-c0.w,1e-5);c0=mix(c0,c1,t);}
  else if(c1.w<nearEps){let t=(nearEps-c1.w)/max(c0.w-c1.w,1e-5);c1=mix(c1,c0,t);}
  let vp=max(u_frame.viewport.xy,vec2f(1.0));
  let s0=(c0.xy/c0.w)*vp*0.5;let s1=(c1.xy/c1.w)*vp*0.5;
  let d=s1-s0;let len=length(d);
  let dir=select(vec2f(1.0,0.0),d/len,len>1e-4);
  let perp=vec2f(-dir.y,dir.x);
  // 2 triangles: (0: a-, 1: b-, 2: a+, 3: a+, 4: b-, 5: b+)
  let isEnd=(corner==1u||corner==4u||corner==5u);
  let side=select(-1.0,1.0,corner==2u||corner==3u||corner==5u);
  let baseC=select(c0,c1,isEnd);
  let halfW=max(f32(u_rib.widthPx100)*0.005,0.75);
  let offNdc=(perp*(side*halfW))*u_frame.viewport.zw*2.0;
  let clip=vec4f(baseC.xy+offNdc*baseC.w,baseC.z,baseC.w);
  let col=m.baseColorRough.rgb+m.emissiveStrength.rgb*m.emissiveStrength.w;
  return RibOut(clip,max(col,vec3f(0.0)),n.ids.w,side);
}
@fragment fn fs_ribbon_line(i:RibOut)->@location(0)vec4f{
  if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,i.color,vec3f(0.0,1.0,0.0),0.5,0.0,1.0,i.clip.z,i.pickId,u_frame);}
  return vec4f(i.color,0.0);
}
@fragment fn fs_ribbon_line_direct(i:RibOut)->@location(0)vec4f{
  return vec4f(agx(i.color*max(u_frame.renderParams.x,0.05)),1.0);
}`;

const _bufIds = new WeakMap();
let _nextBufId = 1;
const bufId = (b) => {
  if (!b || (typeof b !== 'object' && typeof b !== 'function')) return 0;
  let id = _bufIds.get(b);
  if (id === undefined) { id = _nextBufId++; _bufIds.set(b, id); }
  return id;
};

export class RibbonLineDrawer {
  constructor(device, mainSceneLayout, msaa, swapFormat) {
    this.device = device;
    this.disposed = false;
    const V = GPUShaderStage.VERTEX;
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: V, buffer: { type: 'uniform' } },
      ],
    });
    this._mod = device.createShaderModule({ code: RIBBON_LINE_WGSL });
    this._layout = device.createPipelineLayout({ bindGroupLayouts: [mainSceneLayout, this.bgl] });
    this._msaa = msaa;
    this._swapFormat = swapFormat;
    this._pipes = new Map();
    this.pipeHdr = this.getPipeline('rgba16float', msaa, false);
    this.pipeDirect = this.getPipeline(swapFormat, msaa, true);
    this.slots = 64;
    this.paramBuf = device.createBuffer({ size: this.slots * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._paramData = new Uint32Array(this.slots * 64);
    this._bgs = [];
    this._boundKey = '';
  }

  getPipeline(format, msaa, direct = false) {
    const key = `${format}:${msaa}:${direct ? 1 : 0}`;
    let p = this._pipes.get(key);
    if (!p) {
      p = this.device.createRenderPipeline({
        layout: this._layout,
        vertex: { module: this._mod, entryPoint: 'vs_ribbon_line' },
        fragment: { module: this._mod, entryPoint: direct ? 'fs_ribbon_line_direct' : 'fs_ribbon_line', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
        multisample: { count: msaa },
      });
      this._pipes.set(key, p);
    }
    return p;
  }

  /** Draw a line-list or line-strip item as camera-aligned screen-space quad ribbons. */
  drawItem(pass, item, slotIndex, world, direct = false, widthPx = 2.0, format = null, msaa = null) {
    const isStrip = item.pipe === 'pLineStrip';
    const segs = isStrip ? Math.max(0, item.mesh.count - 1) : Math.floor(item.mesh.count / 2);
    if (segs <= 0 || !item.n) return 0;
    const slot = slotIndex % this.slots;
    const o = slot * 64;
    this._paramData[o] = item.mesh.firstIndex;
    this._paramData[o + 1] = item.mesh.baseVertex;
    this._paramData[o + 2] = isStrip ? 1 : 0;
    this._paramData[o + 3] = Math.max(100, Math.round(widthPx * 100));
    this.device.queue.writeBuffer(this.paramBuf, slot * 256, this._paramData, o, 4);

    const key = `${bufId(world.instances.buffer)}|${bufId(world.vertexBuffer)}|${bufId(world.indexBuffer)}`;
    if (key !== this._boundKey) {
      this._boundKey = key;
      this._bgs.length = 0;
    }
    let bg = this._bgs[slot];
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: world.instances.buffer } },
          { binding: 1, resource: { buffer: world.vertexBuffer } },
          { binding: 2, resource: { buffer: world.indexBuffer } },
          { binding: 3, resource: { buffer: this.paramBuf, offset: slot * 256, size: 16 } },
        ],
      });
      this._bgs[slot] = bg;
    }
    const fmt = format ?? (direct ? this._swapFormat : 'rgba16float');
    const sc = msaa ?? this._msaa;
    pass.setPipeline(this.getPipeline(fmt, sc, direct));
    pass.setBindGroup(1, bg);
    pass.draw(segs * 6, item.n, 0, item.first);
    return 1;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    try { this.paramBuf?.destroy(); } catch { /* went with the device */ }
    this._bgs.length = 0;
    this._pipes.clear();
  }
}
