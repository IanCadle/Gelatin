// @gelatin/engine/gpu/cull-instances — Automatic GPU Frustum + Conservative Two-Pass HZB Pyramid Occlusion Culling & drawIndexedIndirect Batching
// Strictly baseline WebGPU 1.0 (<= 6 storage buffers, <= 1 sampled texture, <= 4 r32float storage textures, 1 KB workgroup mem).
import { G0_FM, COMMON_WGSL, SHD_OPAQUE_COMMON_WGSL, PBR_GROUP0_BINDINGS_WGSL, V_COL, MESH_VSOUT, PBR_FS, PBR_FS_DIRECT } from './shaders-core.mjs';
import { EVAL_CLIP_WGSL, filterStageConstants, traitConstants } from './pbr-include.mjs';
import { bindPipelineGroups23 } from './pipelines.mjs';

export const CULL_INST_UNIFORM_BYTES = 192; // 6 planes (96) + viewProj (64) + params vec4u (16) + hiZInfo vec4f (16)

const prevPow2 = (n) => { let p = 1; while ((p << 1) <= n) p <<= 1; return p; };
const clampInt = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/** Compute conservative power-of-two HZB pyramid base dimensions & mip count for source depth `(srcW, srcH)`. */
export function computeHzbDims(srcW, srcH) {
  const w = clampInt(prevPow2(Math.max(1, (srcW | 0) >> 1)), 1, 512);
  const h = clampInt(prevPow2(Math.max(1, (srcH | 0) >> 1)), 1, 256);
  const mips = Math.floor(Math.log2(Math.max(w, h))) + 1;
  return { w, h, mips };
}

/**
 * Pure CPU oracle matching `CULL_HIZ_WG_DEPTH_WGSL` / `CULL_HIZ_WG_CHAIN_WGSL`:
 * builds a conservative Reversed-Z min-depth HZB pyramid from a `Float32Array` depth buffer (`srcW x srcH`).
 */
export function buildHzbPyramidCpu(depthF32, srcW, srcH) {
  const sw = Math.max(1, srcW | 0), sh = Math.max(1, srcH | 0);
  const { w, h, mips } = computeHzbDims(sw, sh);
  const levels = [];
  const lvl0 = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.floor((y * sh) / h);
    const y1 = Math.min(Math.max(y0 + 1, Math.floor(((y + 1) * sh + h - 1) / h)), sh);
    for (let x = 0; x < w; x++) {
      const x0 = Math.floor((x * sw) / w);
      const x1 = Math.min(Math.max(x0 + 1, Math.floor(((x + 1) * sw + w - 1) / w)), sw);
      let d = 1.0;
      for (let sy = y0; sy < y1; sy++) {
        const row = sy * sw;
        for (let sx = x0; sx < x1; sx++) {
          const v = depthF32[row + sx];
          if (v < d) d = v;
        }
      }
      lvl0[y * w + x] = d;
    }
  }
  levels.push({ w, h, data: lvl0 });
  for (let m = 1; m < mips; m++) {
    const prev = levels[m - 1];
    const mw = Math.max(1, prev.w >> 1), mh = Math.max(1, prev.h >> 1);
    const cur = new Float32Array(mw * mh);
    for (let y = 0; y < mh; y++) {
      const sy0 = Math.min(y * 2, prev.h - 1), sy1 = Math.min(y * 2 + 1, prev.h - 1);
      for (let x = 0; x < mw; x++) {
        const sx0 = Math.min(x * 2, prev.w - 1), sx1 = Math.min(x * 2 + 1, prev.w - 1);
        cur[y * mw + x] = Math.min(
          prev.data[sy0 * prev.w + sx0],
          prev.data[sy0 * prev.w + sx1],
          prev.data[sy1 * prev.w + sx0],
          prev.data[sy1 * prev.w + sx1],
        );
      }
    }
    levels.push({ w: mw, h: mh, data: cur });
  }
  return { w, h, mips, levels };
}

/**
 * Pure CPU oracle matching `isInstHiZOccluded()` in `CULL_INSTANCES_WGSL`:
 * projects the tight camera-aligned 8-corner sphere AABB, selects the exact mip covering the projected rect,
 * and returns `{ occluded, mip, nearZ, occMin }`.
 */
export function testSphereHzbCpu(hzb, vp, near, center, radius) {
  const mul4 = (x, y, z, w) => [
    vp[0] * x + vp[4] * y + vp[8] * z + vp[12] * w,
    vp[1] * x + vp[5] * y + vp[9] * z + vp[13] * w,
    vp[2] * x + vp[6] * y + vp[10] * z + vp[14] * w,
    vp[3] * x + vp[7] * y + vp[11] * z + vp[15] * w,
  ];
  const norm3 = (x, y, z, fx, fy, fz) => {
    const l = Math.hypot(x, y, z);
    return l > 1e-5 ? [x / l, y / l, z / l] : [fx, fy, fz];
  };
  const cc = mul4(center[0], center[1], center[2], 1);
  const wR = [vp[3], vp[7], vp[11]];
  const isO = wR[0] * wR[0] + wR[1] * wR[1] + wR[2] * wR[2] < 1e-8;
  if (!isO && cc[3] - radius <= Math.max(near || 0.05, 0.05) * 1.15) return { occluded: false, mip: 0, nearZ: 1, occMin: 0 };
  const zR = [vp[2], vp[6], vp[10]];
  const fw = isO ? norm3(-zR[0], -zR[1], -zR[2], 0, 0, -1) : norm3(wR[0], wR[1], wR[2], 0, 0, -1);
  const nc = mul4(center[0] - fw[0] * radius, center[1] - fw[1] * radius, center[2] - fw[2] * radius, 1);
  if (nc[3] <= 1e-4) return { occluded: false, mip: 0, nearZ: 1, occMin: 0 };
  const nearZ = nc[2] / nc[3];
  if (nearZ >= 1.0) return { occluded: false, mip: 0, nearZ, occMin: 0 };
  const upRef = Math.abs(fw[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
  const rx = norm3(fw[1] * upRef[2] - fw[2] * upRef[1], fw[2] * upRef[0] - fw[0] * upRef[2], fw[0] * upRef[1] - fw[1] * upRef[0], 1, 0, 0);
  const ux = [rx[1] * fw[2] - rx[2] * fw[1], rx[2] * fw[0] - rx[0] * fw[2], rx[0] * fw[1] - rx[1] * fw[0]];
  const dR = mul4(rx[0] * radius, rx[1] * radius, rx[2] * radius, 0);
  const dU = mul4(ux[0] * radius, ux[1] * radius, ux[2] * radius, 0);
  const dF = mul4(fw[0] * radius, fw[1] * radius, fw[2] * radius, 0);
  let mnX = 2, mnY = 2, mxX = -1, mxY = -1;
  for (let i = 0; i < 8; i++) {
    const sR = (i & 1) ? 1 : -1, sU = (i & 2) ? 1 : -1, sF = (i & 4) ? 1 : -1;
    const px = cc[0] + dR[0] * sR + dU[0] * sU + dF[0] * sF;
    const py = cc[1] + dR[1] * sR + dU[1] * sU + dF[1] * sF;
    const pw = cc[3] + dR[3] * sR + dU[3] * sU + dF[3] * sF;
    if (pw <= 1e-4) return { occluded: false, mip: 0, nearZ, occMin: 0 };
    const u = (px / pw) * 0.5 + 0.5, v = 0.5 - (py / pw) * 0.5;
    if (u < mnX) mnX = u; if (v < mnY) mnY = v;
    if (u > mxX) mxX = u; if (v > mxY) mxY = v;
  }
  if (mxX <= 0 || mnX >= 1 || mxY <= 0 || mnY >= 1) return { occluded: false, mip: 0, nearZ, occMin: 0 };
  mnX = Math.min(0.999999, Math.max(0, mnX)); mnY = Math.min(0.999999, Math.max(0, mnY));
  mxX = Math.min(0.999999, Math.max(0, mxX)); mxY = Math.min(0.999999, Math.max(0, mxY));
  const span = Math.max((mxX - mnX) * hzb.w, (mxY - mnY) * hzb.h);
  const mip = clampInt(Math.ceil(Math.log2(Math.max(span * 1.001, 1.0))), 0, hzb.mips - 1);
  const lv = hzb.levels[mip];
  const ax = clampInt(Math.floor(mnX * lv.w), 0, lv.w - 1), ay = clampInt(Math.floor(mnY * lv.h), 0, lv.h - 1);
  const bx = clampInt(Math.floor(mxX * lv.w), 0, lv.w - 1), by = clampInt(Math.floor(mxY * lv.h), 0, lv.h - 1);
  const occMin = Math.min(
    lv.data[ay * lv.w + ax], lv.data[ay * lv.w + bx],
    lv.data[by * lv.w + ax], lv.data[by * lv.w + bx],
  );
  return { occluded: nearZ < occMin * 0.999 - 1e-7, mip, nearZ, occMin };
}

// 2-Pass `var<workgroup>` Conservative Reversed-Z Min-Depth HZB Pyramid Builder (4 mips/dispatch, <= 4 r32float storage tex, 1 KB workgroup mem)
const CULL_HIZ_WG_HDR = `struct HzWgUniform{sw:u32,sh:u32,dw:u32,dh:u32,mipCount:u32,p0:u32,p1:u32,p2:u32};
@group(0)@binding(0)var<uniform>u_hz:HzWgUniform;
@group(0)@binding(2)var dst0:texture_storage_2d<r32float,write>;
@group(0)@binding(3)var dst1:texture_storage_2d<r32float,write>;
@group(0)@binding(4)var dst2:texture_storage_2d<r32float,write>;
@group(0)@binding(5)var dst3:texture_storage_2d<r32float,write>;
var<workgroup>hzTile:array<f32,256>;
fn hzMin4(li:u32,s:u32)->f32{return min(min(hzTile[li],hzTile[li+s]),min(hzTile[li+s*16u],hzTile[li+s*17u]));}
fn hzReduce(lx:u32,ly:u32,gx:u32,gy:u32,d0:f32){
  let li=ly*16u+lx;hzTile[li]=d0;
  if(gx<u_hz.dw&&gy<u_hz.dh){textureStore(dst0,vec2i(i32(gx),i32(gy)),vec4f(d0,0.0,0.0,1.0));}
  workgroupBarrier();
  if(u_hz.mipCount>1u&&(lx&1u)==0u&&(ly&1u)==0u){let d=hzMin4(li,1u);hzTile[li]=d;if((gx>>1u)<max(1u,u_hz.dw>>1u)&&(gy>>1u)<max(1u,u_hz.dh>>1u)){textureStore(dst1,vec2i(i32(gx>>1u),i32(gy>>1u)),vec4f(d,0.0,0.0,1.0));}}
  workgroupBarrier();
  if(u_hz.mipCount>2u&&(lx&3u)==0u&&(ly&3u)==0u){let d=hzMin4(li,2u);hzTile[li]=d;if((gx>>2u)<max(1u,u_hz.dw>>2u)&&(gy>>2u)<max(1u,u_hz.dh>>2u)){textureStore(dst2,vec2i(i32(gx>>2u),i32(gy>>2u)),vec4f(d,0.0,0.0,1.0));}}
  workgroupBarrier();
  if(u_hz.mipCount>3u&&(lx&7u)==0u&&(ly&7u)==0u){let d=hzMin4(li,4u);if((gx>>3u)<max(1u,u_hz.dw>>3u)&&(gy>>3u)<max(1u,u_hz.dh>>3u)){textureStore(dst3,vec2i(i32(gx>>3u),i32(gy>>3u)),vec4f(d,0.0,0.0,1.0));}}
}`;

export const CULL_HIZ_WG_DEPTH_WGSL = `${CULL_HIZ_WG_HDR}
@group(0)@binding(1)var srcDepth:texture_depth_2d;
@compute @workgroup_size(16,16,1)fn cs_cull_hiz_depth(@builtin(global_invocation_id)g:vec3u,@builtin(local_invocation_id)l:vec3u){
  let dw=max(u_hz.dw,1u);let dh=max(u_hz.dh,1u);var d0=1.0;
  if(g.x<dw&&g.y<dh){
    let x0=(g.x*u_hz.sw)/dw;let x1=min(max(x0+1u,((g.x+1u)*u_hz.sw+dw-1u)/dw),u_hz.sw);
    let y0=(g.y*u_hz.sh)/dh;let y1=min(max(y0+1u,((g.y+1u)*u_hz.sh+dh-1u)/dh),u_hz.sh);
    for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d0=min(d0,textureLoad(srcDepth,vec2i(i32(x),i32(y)),0));}}
  }
  hzReduce(l.x,l.y,g.x,g.y,d0);
}`;

export const CULL_HIZ_WG_CHAIN_WGSL = `${CULL_HIZ_WG_HDR}
@group(0)@binding(1)var srcTex:texture_2d<f32>;
@compute @workgroup_size(16,16,1)fn cs_cull_hiz_chain(@builtin(global_invocation_id)g:vec3u,@builtin(local_invocation_id)l:vec3u){
  let dw=max(u_hz.dw,1u);let dh=max(u_hz.dh,1u);var d0=1.0;
  if(g.x<dw&&g.y<dh){
    let b=vec2i(g.xy)*2;let m=vec2i(max(i32(u_hz.sw)-1,0),max(i32(u_hz.sh)-1,0));
    d0=min(min(textureLoad(srcTex,min(b,m),0).x,textureLoad(srcTex,min(b+vec2i(1,0),m),0).x),min(textureLoad(srcTex,min(b+vec2i(0,1),m),0).x,textureLoad(srcTex,min(b+vec2i(1,1),m),0).x));
  }
  hzReduce(l.x,l.y,g.x,g.y,d0);
}`;

export const CULL_INSTANCES_WGSL = `struct RenderInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,ids:vec4u};
struct InstanceCullMeta{sphere:vec4f,info:vec4u};
struct CullUniform{planes:array<vec4f,6>,prevViewProj:mat4x4f,params:vec4u,hiZInfo:vec4f};
@group(0)@binding(0)var<uniform>u:CullUniform;
@group(0)@binding(1)var<storage,read>instances:array<RenderInstanceGpu>;
@group(0)@binding(2)var<storage,read>bounds:array<InstanceCullMeta>;
@group(0)@binding(3)var<storage,read_write>visibleSlots:array<u32>;
@group(0)@binding(4)var<storage,read_write>indirectArgs:array<atomic<u32>>;
@group(0)@binding(5)var<storage,read_write>occlSlots:array<u32>;
@group(0)@binding(6)var<storage,read_write>occlMeta:array<atomic<u32>>;
@group(0)@binding(7)var hiZTex:texture_2d<f32>;
fn cNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-10);}
fn isInstHiZOccluded(c:vec3f,r:f32)->bool{
  if(u.params.y==0u){return false;}
  let vp=u.prevViewProj;
  let cc=vp*vec4f(c,1.0);
  let wR=vec3f(vp[0].w,vp[1].w,vp[2].w);
  let isO=dot(wR,wR)<1e-8;
  if(!isO&&cc.w-r<=max(u.hiZInfo.w,0.05)*1.15){return false;}
  let zR=vec3f(vp[0].z,vp[1].z,vp[2].z);
  let fw=select(cNorm(wR,vec3f(0.0,0.0,-1.0)),-cNorm(zR,vec3f(0.0,0.0,1.0)),isO);
  let nc=vp*vec4f(c-fw*r,1.0);
  if(nc.w<=1e-4){return false;}
  let nearZ=nc.z/nc.w;
  if(nearZ>=1.0){return false;}
  let rx=cNorm(cross(fw,select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(fw.y)>0.95)),vec3f(1.0,0.0,0.0));
  let ux=cross(rx,fw);
  let dR=vp*vec4f(rx*r,0.0);let dU=vp*vec4f(ux*r,0.0);let dF=vp*vec4f(fw*r,0.0);
  var mn=vec2f(2.0);var mx=vec2f(-1.0);
  for(var i=0u;i<8u;i++){
    let p=cc+dR*select(-1.0,1.0,(i&1u)!=0u)+dU*select(-1.0,1.0,(i&2u)!=0u)+dF*select(-1.0,1.0,(i&4u)!=0u);
    if(p.w<=1e-4){return false;}
    let nd=p.xy/p.w;
    let uv=vec2f(nd.x*0.5+0.5,0.5-nd.y*0.5);
    mn=min(mn,uv);mx=max(mx,uv);
  }
  if(mx.x<=0.0||mn.x>=1.0||mx.y<=0.0||mn.y>=1.0){return false;}
  mn=clamp(mn,vec2f(0.0),vec2f(0.999999));mx=clamp(mx,vec2f(0.0),vec2f(0.999999));
  let hw=u.hiZInfo.x;let hh=u.hiZInfo.y;
  let mU=u32(clamp(ceil(log2(max(max((mx.x-mn.x)*hw,(mx.y-mn.y)*hh)*1.001,1.0))),0.0,u.hiZInfo.z));
  let mI=i32(mU);
  let mw=max(1,i32(hw)>>mU);let mh=max(1,i32(hh)>>mU);
  let md=vec2i(mw,mh)-vec2i(1);let mf=vec2f(f32(mw),f32(mh));
  let a=clamp(vec2i(floor(mn*mf)),vec2i(0),md);
  let b=clamp(vec2i(floor(mx*mf)),vec2i(0),md);
  let occMin=min(min(textureLoad(hiZTex,a,mI).x,textureLoad(hiZTex,vec2i(b.x,a.y),mI).x),min(textureLoad(hiZTex,vec2i(a.x,b.y),mI).x,textureLoad(hiZTex,b,mI).x));
  return nearZ<occMin*0.999-1e-7;
}
@compute @workgroup_size(64,1,1)fn cs_cull_instances(@builtin(global_invocation_id)g:vec3u){
  let idx=g.x;if(idx>=u.params.x){return;}
  let bm=bounds[idx];let slot=bm.info.y;
  let inst=instances[slot];
  if((inst.ids.z&1u)==0u||(bm.info.w&u.params.w)==0u){return;}
  let lc=vec4f(bm.sphere.xyz,1.0);
  let wc=vec3f(dot(inst.m0,lc),dot(inst.m1,lc),dot(inst.m2,lc));
  let sx=length(inst.m0.xyz);let sy=length(inst.m1.xyz);let sz=length(inst.m2.xyz);
  let wr=max(bm.sphere.w*max(sx,max(sy,sz)),0.05);
  for(var p=0u;p<6u;p++){if(dot(u.planes[p].xyz,wc)+u.planes[p].w<-wr){return;}}
  if(isInstHiZOccluded(wc,wr)){
    if(u.params.z!=0u){let oi=atomicAdd(&occlMeta[0],1u);if(oi<u.params.x){occlSlots[oi]=idx;}}
    return;
  }
  let batch=bm.info.x;let base=bm.info.z;
  let local=atomicAdd(&indirectArgs[batch*5u+1u],1u);
  visibleSlots[base+local]=slot;
}
@compute @workgroup_size(1,1,1)fn cs_prep_inst_pass2(){
  let cnt=min(atomicLoad(&occlMeta[0]),u.params.x);
  let wg=(cnt+63u)>>6u;
  atomicStore(&occlMeta[1],min(wg,65535u));
  atomicStore(&occlMeta[2],select(1u,(wg+65534u)/65535u,wg>65535u));
  atomicStore(&occlMeta[3],1u);
}
@compute @workgroup_size(64,1,1)fn cs_cull_instances_pass2(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)nwg:vec3u){
  let gi=g.y*(nwg.x*64u)+g.x;
  let cnt=min(atomicLoad(&occlMeta[0]),u.params.x);
  if(gi>=cnt){return;}
  let idx=occlSlots[gi];
  let bm=bounds[idx];let slot=bm.info.y;
  let inst=instances[slot];
  if((inst.ids.z&1u)==0u||(bm.info.w&u.params.w)==0u){return;}
  let lc=vec4f(bm.sphere.xyz,1.0);
  let wc=vec3f(dot(inst.m0,lc),dot(inst.m1,lc),dot(inst.m2,lc));
  let sx=length(inst.m0.xyz);let sy=length(inst.m1.xyz);let sz=length(inst.m2.xyz);
  let wr=max(bm.sphere.w*max(sx,max(sy,sz)),0.05);
  if(isInstHiZOccluded(wc,wr)){return;}
  let batch=bm.info.x;let base=bm.info.z;
  let local=atomicAdd(&indirectArgs[batch*5u+1u],1u);
  visibleSlots[base+local]=slot;
}`;

// Feature-gated `enable subgroups;` compaction fast path (`27.01`): coalesces homogeneous-batch subgroups into ONE global atomicAdd!
const CULL_SG_COMMON = CULL_INSTANCES_WGSL.slice(0, CULL_INSTANCES_WGSL.indexOf('@compute @workgroup_size(64,1,1)fn cs_cull_instances'));
export const CULL_INSTANCES_SUBGROUPS_WGSL = `enable subgroups;
${CULL_SG_COMMON}
@compute @workgroup_size(64,1,1)fn cs_cull_instances(@builtin(global_invocation_id)g:vec3u){
  let idx=g.x;
  var vis=false;var batch=0xfffffffeu;var slot=0u;var base=0u;
  if(idx<u.params.x){
    let bm=bounds[idx];slot=bm.info.y;
    let inst=instances[slot];
    if((inst.ids.z&1u)!=0u&&(bm.info.w&u.params.w)!=0u){
      let lc=vec4f(bm.sphere.xyz,1.0);
      let wc=vec3f(dot(inst.m0,lc),dot(inst.m1,lc),dot(inst.m2,lc));
      let sx=length(inst.m0.xyz);let sy=length(inst.m1.xyz);let sz=length(inst.m2.xyz);
      let wr=max(bm.sphere.w*max(sx,max(sy,sz)),0.05);
      var inside=true;
      for(var p=0u;p<6u;p++){if(dot(u.planes[p].xyz,wc)+u.planes[p].w<-wr){inside=false;}}
      if(inside){
        if(isInstHiZOccluded(wc,wr)){
          if(u.params.z!=0u){let oi=atomicAdd(&occlMeta[0],1u);if(oi<u.params.x){occlSlots[oi]=idx;}}
        }else{
          vis=true;batch=bm.info.x;base=bm.info.z;
        }
      }
    }
  }
  let vU=select(0u,1u,vis);
  let sgSum=subgroupAdd(vU);
  let sgOff=subgroupExclusiveAdd(vU);
  let refBatch=subgroupMin(select(0xfffffffeu,batch,vis));
  let sameBatch=subgroupAll(!vis||batch==refBatch)&&refBatch<0xfffffffeu;
  let isElect=subgroupElect();
  var sgBase=0u;
  if(sameBatch&&sgSum>0u&&isElect){sgBase=atomicAdd(&indirectArgs[refBatch*5u+1u],sgSum);}
  sgBase=subgroupBroadcastFirst(sgBase);
  if(vis){
    var local=sgBase+sgOff;
    if(!sameBatch){local=atomicAdd(&indirectArgs[batch*5u+1u],1u);}
    visibleSlots[base+local]=slot;
  }
}
@compute @workgroup_size(1,1,1)fn cs_prep_inst_pass2(){
  let cnt=min(atomicLoad(&occlMeta[0]),u.params.x);
  let wg=(cnt+63u)>>6u;
  atomicStore(&occlMeta[1],min(wg,65535u));
  atomicStore(&occlMeta[2],select(1u,(wg+65534u)/65535u,wg>65535u));
  atomicStore(&occlMeta[3],1u);
}
@compute @workgroup_size(64,1,1)fn cs_cull_instances_pass2(@builtin(global_invocation_id)g:vec3u,@builtin(num_workgroups)nwg:vec3u){
  let gi=g.y*(nwg.x*64u)+g.x;
  let cnt=min(atomicLoad(&occlMeta[0]),u.params.x);
  var vis=false;var batch=0xfffffffeu;var slot=0u;var base=0u;
  if(gi<cnt){
    let idx=occlSlots[gi];
    let bm=bounds[idx];slot=bm.info.y;
    let inst=instances[slot];
    if((inst.ids.z&1u)!=0u&&(bm.info.w&u.params.w)!=0u){
      let lc=vec4f(bm.sphere.xyz,1.0);
      let wc=vec3f(dot(inst.m0,lc),dot(inst.m1,lc),dot(inst.m2,lc));
      let sx=length(inst.m0.xyz);let sy=length(inst.m1.xyz);let sz=length(inst.m2.xyz);
      let wr=max(bm.sphere.w*max(sx,max(sy,sz)),0.05);
      if(!isInstHiZOccluded(wc,wr)){vis=true;batch=bm.info.x;base=bm.info.z;}
    }
  }
  let vU=select(0u,1u,vis);
  let sgSum=subgroupAdd(vU);
  let sgOff=subgroupExclusiveAdd(vU);
  let refBatch=subgroupMin(select(0xfffffffeu,batch,vis));
  let sameBatch=subgroupAll(!vis||batch==refBatch)&&refBatch<0xfffffffeu;
  let isElect=subgroupElect();
  var sgBase=0u;
  if(sameBatch&&sgSum>0u&&isElect){sgBase=atomicAdd(&indirectArgs[refBatch*5u+1u],sgSum);}
  sgBase=subgroupBroadcastFirst(sgBase);
  if(vis){
    var local=sgBase+sgOff;
    if(!sameBatch){local=atomicAdd(&indirectArgs[batch*5u+1u],1u);}
    visibleSlots[base+local]=slot;
  }
}`;

const G1_CULLED = `@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;@group(1)@binding(1)var<storage,read>visibleSlots:array<u32>;@group(1)@binding(2)var<uniform>u_batch:vec4u;`;
const PBR_CULLED_VS = `${V_COL}@vertex fn vs_pbr_mesh_culled(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{
  let n=instances[visibleSlots[u_batch.x+ii]];
  let m=materials[n.ids.y];
  let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
  let lc=vec3f(-v.position.z,0.0,v.position.x);
  let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);
  return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,xTan(n,v.tangent));
}`;

export const PBR_MESH_CULLED_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_CULLED}${PBR_FS}${PBR_CULLED_VS}`;
export const PBR_MESH_CULLED_DIRECT_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_CULLED}${PBR_FS_DIRECT}${PBR_CULLED_VS}`;
export const DEPTH_PREPASS_CULLED_WGSL = `${SHD_OPAQUE_COMMON_WGSL}${G0_FM}${G1_CULLED}${V_COL}
@vertex fn vs_depth_culled(v:VertexInCol,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{
  let n=instances[visibleSlots[u_batch.x+ii]];
  let m=materials[n.ids.y];
  let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
  return u_frame.viewProj*vec4f(wp,1.0);
}`;

export const DEPTH_PREPASS_CULLED_CLIP_WGSL = `${SHD_OPAQUE_COMMON_WGSL}${EVAL_CLIP_WGSL}${G0_FM}${G1_CULLED}${V_COL}
struct ZpCulledCO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)@interpolate(flat)mid:u32};
@vertex fn vs_depth_culled_clip(v:VertexInCol,@builtin(instance_index)ii:u32)->ZpCulledCO{
  let n=instances[visibleSlots[u_batch.x+ii]];
  let m=materials[n.ids.y];
  let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
  return ZpCulledCO(u_frame.viewProj*vec4f(wp,1.0),wp,n.ids.y);
}
@fragment fn fs_depth_culled_clip(i:ZpCulledCO){let m=materials[i.mid];if(evalClip(i.wp,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}}`;

const CULLED_VB = /* @__PURE__ */ Object.freeze([
  { arrayStride: 48, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' }] },
  { arrayStride: 16, stepMode: 'vertex', attributes: [{ shaderLocation: 4, offset: 0, format: 'unorm8x4' }, { shaderLocation: 5, offset: 4, format: 'float32x2' }, { shaderLocation: 6, offset: 12, format: 'snorm8x4' }] },
]);

/**
 * Manages GPU frustum + Hi-Z culling and `drawIndexedIndirect` command generation for normal static opaque mesh batches.
 */
export class InstanceCuller {
  constructor(device, mainSceneLayout, scLayout, msaa, swapFormat, onReady = null, forceBaseline = false, pipes = null) {
    this.device = device;
    this.disposed = false;
    this._pipes = pipes ?? null;
    this._pipesGen = pipes?._cacheGen ?? 0;
    this._clearGen = 0;
    this.msaa = pipes?.msaa ?? msaa;
    this.swapFormat = pipes?.swapFormat ?? swapFormat;
    this.depthFormat = pipes?.depthFormat ?? 'depth32float';
    this.mainSceneLayout = pipes?.layouts?.mainScene ?? mainSceneLayout;
    this._onReady = onReady;
    const C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX;
    // Dynamic-offset batch base uniform keeps indirect firstInstance === 0 (100% baseline WebGPU 1.0 legal without indirect-first-instance!).
    this.drawBgl = device.createBindGroupLayout({
      label: 'cull-draw-bgl',
      entries: [
        { binding: 0, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });
    this.bgl = device.createBindGroupLayout({
      label: 'cull-compute-bgl',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
        { binding: 4, visibility: C, buffer: { type: 'storage' } },
        { binding: 5, visibility: C, buffer: { type: 'storage' } },
        { binding: 6, visibility: C, buffer: { type: 'storage' } },
        { binding: 7, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      ],
    });
    const cullPl = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    let cullMod = null;
    this.usesSubgroups = false;
    if (!forceBaseline && device.features?.has?.('subgroups')) {
      try {
        cullMod = device.createShaderModule({ label: 'cull-instances-subgroups', code: CULL_INSTANCES_SUBGROUPS_WGSL });
        this.cullPipe = device.createComputePipeline({ label: 'cull-p1-sg', layout: cullPl, compute: { module: cullMod, entryPoint: 'cs_cull_instances' } });
        this.prepPass2Pipe = device.createComputePipeline({ label: 'cull-prep-p2-sg', layout: cullPl, compute: { module: cullMod, entryPoint: 'cs_prep_inst_pass2' } });
        this.cullPass2Pipe = device.createComputePipeline({ label: 'cull-p2-sg', layout: cullPl, compute: { module: cullMod, entryPoint: 'cs_cull_instances_pass2' } });
        this.usesSubgroups = true;
      } catch {
        cullMod = null;
        this.usesSubgroups = false;
      }
    }
    if (!this.usesSubgroups) {
      cullMod = device.createShaderModule({ label: 'cull-instances', code: CULL_INSTANCES_WGSL });
      this.cullPipe = device.createComputePipeline({ label: 'cull-p1', layout: cullPl, compute: { module: cullMod, entryPoint: 'cs_cull_instances' } });
      this.prepPass2Pipe = device.createComputePipeline({ label: 'cull-prep-p2', layout: cullPl, compute: { module: cullMod, entryPoint: 'cs_prep_inst_pass2' } });
      this.cullPass2Pipe = device.createComputePipeline({ label: 'cull-p2', layout: cullPl, compute: { module: cullMod, entryPoint: 'cs_cull_instances_pass2' } });
    }
    this.uniformBuf = device.createBuffer({ label: 'cull-uni-p1', size: CULL_INST_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniformBufPass2 = device.createBuffer({ label: 'cull-uni-p2', size: CULL_INST_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._uniData = new ArrayBuffer(CULL_INST_UNIFORM_BYTES);
    this._uniF = new Float32Array(this._uniData);
    this._uniU = new Uint32Array(this._uniData);
    this._uniData2 = new ArrayBuffer(CULL_INST_UNIFORM_BYTES);
    this._uniF2 = new Float32Array(this._uniData2);
    this._uniU2 = new Uint32Array(this._uniData2);
    this.occlMetaBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.occlResetBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.occlResetBuf, 0, new Uint32Array([0, 0, 1, 1]));
    this.pass2IndBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
    this.fallbackHiZ = device.createTexture({ size: [1, 1, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: this.fallbackHiZ }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1, 1]);
    this.fallbackHiZView = this.fallbackHiZ.createView();
    this._hiZPipes = null;
    this._hiZ = null;
    this._retiredHiZ = [];
    this.hasPass2Pending = false;
    this._lastFrustum = new Float32Array(24);

    this.boundsBuf = this.visibleBuf = this.occlSlotsBuf = this.indirectArgsBuf = this.indirectResetBuf = this.batchOffsetBuf = null;
    this.cullBg = this.cullBgPass2 = this.drawBg = null;
    this._boundInstBuf = null;
    this._boundHiZView = null;
    this.totalInstances = 0;
    this.batches = [];
    this.capInstances = 0;
    this.capBatches = 0;
    this._drawPipes = new Map();
    this._depthPipes = new Map();
    this._pendingDraw = new Map();
    this._pendingDepth = new Map();
    this._drawMod = null;
    this._drawModDirect = null;
    this._depthMod = null;
    this._depthClipMod = null;
    this._drawLayout = null;
    this._pipeG3 = new WeakMap();
    this._seenPipes = new Set();
    this._culledSet = new Set();
    this._nonCulledTmp = [];
  }

  /** Clear cached culled pipelines and shader modules (called when shared `Pipelines` caches clear or attachment state changes). */
  clearPipelines() {
    this._drawPipes.clear();
    this._depthPipes.clear();
    this._pendingDraw.clear();
    this._pendingDepth.clear();
    this._drawMod = null;
    this._drawModDirect = null;
    this._depthMod = null;
    this._depthClipMod = null;
    this._clearGen++;
  }

  _syncPipes(pipes) {
    if (!pipes) return;
    const gen = pipes._cacheGen ?? 0;
    const depthFmt = pipes.depthFormat ?? 'depth32float';
    if (this._pipes !== pipes || this._pipesGen !== gen || this.msaa !== pipes.msaa || this.swapFormat !== pipes.swapFormat || this.depthFormat !== depthFmt) {
      this._pipes = pipes;
      this._pipesGen = gen;
      this.msaa = pipes.msaa;
      this.swapFormat = pipes.swapFormat;
      this.depthFormat = depthFmt;
      if (pipes.layouts?.mainScene && this.mainSceneLayout !== pipes.layouts.mainScene) {
        this.mainSceneLayout = pipes.layouts.mainScene;
        this._drawLayout = null;
      }
      this.clearPipelines();
    }
  }

  _getDrawLayout(pipes = this._pipes) {
    const mainL = pipes?.layouts?.mainScene ?? this.mainSceneLayout;
    if (!this._drawLayout || this.mainSceneLayout !== mainL) {
      this.mainSceneLayout = mainL;
      this._drawLayout = this.device.createPipelineLayout({ bindGroupLayouts: [mainL, this.drawBgl] });
    }
    if (pipes?._plGroups && !pipes._plGroups.has(this._drawLayout)) {
      pipes._plGroups.set(this._drawLayout, [mainL, this.drawBgl]);
    }
    return this._drawLayout;
  }

  /** Lazily compile a depth-prepass pipeline asynchronously (vertex-only, or clip-discarding when `clip` is true). */
  getDepthPipeline(baseKey, clip = false, pipes = this._pipes) {
    this._syncPipes(pipes);
    if (baseKey === 'pC' || baseKey === 'pCCW') return null;
    const key = clip ? `${baseKey}:clip` : baseKey;
    const p = this._depthPipes.get(key);
    if (p) return p;
    if (this._pendingDepth.has(key)) return null;
    const mod = clip
      ? (pipes ? pipes._mod(DEPTH_PREPASS_CULLED_CLIP_WGSL) : (this._depthClipMod ??= this.device.createShaderModule({ code: DEPTH_PREPASS_CULLED_CLIP_WGSL })))
      : (pipes ? pipes._mod(DEPTH_PREPASS_CULLED_WGSL) : (this._depthMod ??= this.device.createShaderModule({ code: DEPTH_PREPASS_CULLED_WGSL })));
    const cw = baseKey.endsWith('CW');
    const twoSided = baseKey === 'pD' || baseKey === 'pDCW';
    const layout = this._getDrawLayout(pipes);
    const desc = {
      layout,
      vertex: { module: mod, entryPoint: clip ? 'vs_depth_culled_clip' : 'vs_depth_culled', buffers: CULLED_VB },
      ...(clip ? { fragment: { module: mod, entryPoint: 'fs_depth_culled_clip', targets: [] } } : null),
      primitive: { topology: 'triangle-list', cullMode: twoSided ? 'none' : 'back', frontFace: cw ? 'cw' : 'ccw' },
      depthStencil: { format: this.depthFormat, depthWriteEnabled: true, depthCompare: 'greater-equal' },
      multisample: { count: this.msaa },
    };
    const clearGen = this._clearGen;
    if (typeof this.device.createRenderPipelineAsync === 'function') {
      const prom = this.device.createRenderPipelineAsync(desc).then((made) => {
        if (!this.disposed && this._clearGen === clearGen) { this._depthPipes.set(key, made); this._onReady?.(); }
      }, () => { /* skipped if shader unavailable */ }).finally(() => {
        if (this._pendingDepth.get(key) === prom) this._pendingDepth.delete(key);
      });
      this._pendingDepth.set(key, prom);
      return null;
    }
    const made = this.device.createRenderPipeline(desc);
    this._depthPipes.set(key, made);
    return made;
  }

  /** Lazily compile a culled draw pipeline via shared `Pipelines._desc()` so clip/lightExt/lightmap/DDGI/sunVis stay in lockstep. */
  getDrawPipeline(baseKey, direct = false, constants = null, traitsKey = -1, depthWrite = true, pipes = this._pipes) {
    this._syncPipes(pipes);
    const cutout = baseKey === 'pC' || baseKey === 'pCCW';
    const dw = depthWrite || cutout;
    const sv = Boolean(pipes?._sunVisActive);
    const cs = !direct && Boolean(pipes?._contactShadowActive);
    const gb = !direct && Boolean(pipes?._gbufActive);
    const dc = Boolean(pipes?._decalsActive);
    const effTraits = traitsKey >= 0 ? (traitsKey & ~8) : -1;
    const effConsts = effTraits >= 0 ? traitConstants(effTraits) : (constants ? { ...constants, G4_HDRI: 0 } : null);
    const k = effTraits >= 0
      ? `${baseKey}:${direct ? 1 : 0}:${dw ? 1 : 0}:${effTraits}:${sv ? 1 : 0}:${cs ? 1 : 0}:${gb ? 1 : 0}:${dc ? 1 : 0}`
      : `${baseKey}:${direct ? 1 : 0}:${dw ? 1 : 0}:${effConsts ? JSON.stringify(effConsts) : ''}:${sv ? 1 : 0}:${cs ? 1 : 0}:${gb ? 1 : 0}:${dc ? 1 : 0}`;
    const p = this._drawPipes.get(k);
    if (p) return p;
    if (this._pendingDraw.has(k)) return null;
    const modCode = direct ? PBR_MESH_CULLED_DIRECT_WGSL : PBR_MESH_CULLED_WGSL;
    const cw = baseKey.endsWith('CW');
    const twoSided = cutout || baseKey === 'pD' || baseKey === 'pDCW';
    const entryPoint = direct
      ? (cutout ? (this.msaa > 1 ? 'fs_pbr_cutout_direct' : 'fs_pbr_cutout_direct1') : 'fs_pbr_direct')
      : (cutout ? (this.msaa === 4 ? 'fs_pbr_cutout4' : 'fs_pbr_cutout') : 'fs_pbr');
    const baseLayout = this._getDrawLayout(pipes);
    const multisample = direct && cutout && this.msaa > 1 ? { count: this.msaa, alphaToCoverageEnabled: true } : { count: this.msaa };
    let desc;
    let hasG3 = false;
    if (pipes) {
      const fn = Object.assign((overrideMod = null) => {
        const m = overrideMod ?? pipes._mod(modCode);
        return {
          layout: baseLayout,
          vertex: { module: m, entryPoint: 'vs_pbr_mesh_culled', buffers: CULLED_VB },
          fragment: { module: m, entryPoint, targets: [{ format: direct ? this.swapFormat : 'rgba16float' }] },
          primitive: { topology: 'triangle-list', cullMode: twoSided ? 'none' : 'back', frontFace: cw ? 'cw' : 'ccw' },
          depthStencil: { format: this.depthFormat, depthWriteEnabled: dw, depthCompare: 'greater-equal' },
          multisample,
        };
      }, { fs: entryPoint, code: modCode });
      const rawDesc = pipes._desc(fn, effTraits, sv, cs, gb, dc);
      const { _code: _ignored, ...baseDesc } = rawDesc;
      hasG3 = baseDesc.layout !== baseLayout;
      const stageConsts = filterStageConstants(baseDesc.fragment.module, entryPoint, effConsts);
      desc = stageConsts ? { ...baseDesc, fragment: { ...baseDesc.fragment, constants: stageConsts } } : baseDesc;
    } else {
      const mod = direct
        ? (this._drawModDirect ??= this.device.createShaderModule({ code: modCode }))
        : (this._drawMod ??= this.device.createShaderModule({ code: modCode }));
      const stageConsts = filterStageConstants(modCode, entryPoint, effConsts);
      desc = {
        layout: baseLayout,
        vertex: { module: mod, entryPoint: 'vs_pbr_mesh_culled', buffers: CULLED_VB },
        fragment: {
          module: mod,
          entryPoint,
          targets: [{ format: direct ? this.swapFormat : 'rgba16float' }],
          ...(stageConsts ? { constants: stageConsts } : {}),
        },
        primitive: { topology: 'triangle-list', cullMode: twoSided ? 'none' : 'back', frontFace: cw ? 'cw' : 'ccw' },
        depthStencil: { format: this.depthFormat, depthWriteEnabled: dw, depthCompare: 'greater-equal' },
        multisample,
      };
    }
    const clearGen = this._clearGen;
    if (typeof this.device.createRenderPipelineAsync === 'function') {
      const prom = this.device.createRenderPipelineAsync(desc).then((made) => {
        if (!this.disposed && this._clearGen === clearGen) {
          pipes?.tagPipeline?.(made, desc.layout);
          this._pipeG3.set(made, hasG3);
          this._drawPipes.set(k, made);
          this._onReady?.();
        }
      }, () => { /* skipped if shader unavailable */ }).finally(() => {
        if (this._pendingDraw.get(k) === prom) this._pendingDraw.delete(k);
      });
      this._pendingDraw.set(k, prom);
      return null;
    }
    const made = this.device.createRenderPipeline(desc);
    pipes?.tagPipeline?.(made, desc.layout);
    this._pipeG3.set(made, hasG3);
    this._drawPipes.set(k, made);
    return made;
  }

  /** Warm active culled pipelines asynchronously and return true only once all needed draw pipelines are compiled. */
  warmAndReady(direct = false, constants = null, traitsKey = -1, depthWrite = true, pipes = this._pipes) {
    this._syncPipes(pipes);
    if (!this.batches.length) return false;
    let allReady = true;
    const seen = this._seenPipes;
    seen.clear();
    for (let i = 0; i < this.batches.length; i++) {
      const pk = this.batches[i].item.pipe;
      if (seen.has(pk)) continue;
      seen.add(pk);
      const p = this.getDrawPipeline(pk, direct, constants, traitsKey, depthWrite, pipes)
        ?? (!depthWrite ? this.getDrawPipeline(pk, direct, constants, traitsKey, true, pipes) : null);
      if (!p) allReady = false;
    }
    return allReady;
  }

  /** Rebuild compact batch & per-instance bounds metadata when scene draw lists change. */
  syncBatches(items, instanceBuffer) {
    const eligible = [];
    this._culledSet.clear();
    let total = 0;
    for (const it of items) {
      if (it.sk || it.uniforms || it.back || it.noBundle || !it.n) continue;
      if (!/^p(O|C|D)(CW)?$/.test(it.pipe)) continue;
      const look = it.r?.material?.look;
      if (look && (look.polygonOffset || look.depthWrite === false || look.colorWrite === false || look.stencil || look.depthTest === false || look.relief === 'pom' || look.fieldGraph?.relief === 'pom' || (look.blending && look.blending !== 'normal') || look.blend)) continue;
      if (it.n > 1 && it.r?.group?.records?.some((rec) => rec.material?.look?.relief === 'pom' || rec.material?.look?.fieldGraph?.relief === 'pom')) continue;
      eligible.push({ item: it, base: total, count: it.n });
      this._culledSet.add(it);
      total += it.n;
    }
    this.batches = eligible;
    this.totalInstances = total;
    if (!total || !eligible.length) return false;

    const d = this.device, { STORAGE, INDIRECT, COPY_DST, COPY_SRC } = GPUBufferUsage;
    let rebind = instanceBuffer !== this._boundInstBuf;
    if (total > this.capInstances) {
      this.boundsBuf?.destroy(); this.visibleBuf?.destroy(); this.occlSlotsBuf?.destroy();
      this.capInstances = Math.max(256, Math.ceil(total * 1.5));
      this.boundsBuf = d.createBuffer({ size: this.capInstances * 32, usage: STORAGE | COPY_DST });
      this.visibleBuf = d.createBuffer({ size: this.capInstances * 4, usage: STORAGE });
      this.occlSlotsBuf = d.createBuffer({ size: this.capInstances * 4, usage: STORAGE });
      rebind = true;
    }
    if (eligible.length > this.capBatches) {
      this.indirectArgsBuf?.destroy(); this.indirectResetBuf?.destroy(); this.batchOffsetBuf?.destroy();
      this.capBatches = Math.max(32, Math.ceil(eligible.length * 1.5));
      this.indirectArgsBuf = d.createBuffer({ size: this.capBatches * 20, usage: INDIRECT | STORAGE | COPY_DST });
      this.indirectResetBuf = d.createBuffer({ size: this.capBatches * 20, usage: COPY_SRC | COPY_DST });
      this.batchOffsetBuf = d.createBuffer({ size: this.capBatches * 256, usage: GPUBufferUsage.UNIFORM | COPY_DST });
      rebind = true;
    }

    const bArr = new ArrayBuffer(total * 32), bF = new Float32Array(bArr), bU = new Uint32Array(bArr);
    const reset = new Uint32Array(eligible.length * 5);
    const batchOff = new Uint32Array(eligible.length * 64);
    let cursor = 0;
    for (let bi = 0; bi < eligible.length; bi++) {
      const { item: it, base, count } = eligible[bi];
      const { center, radius } = it.mesh.bounds;
      reset[bi * 5] = it.mesh.count;
      reset[bi * 5 + 1] = 0; // instanceCount reset to 0 before compute cull
      reset[bi * 5 + 2] = it.mesh.firstIndex;
      reset[bi * 5 + 3] = it.mesh.baseVertex;
      reset[bi * 5 + 4] = 0; // MUST be 0 in baseline WebGPU 1.0 (base passed via dynamic u_batch.x!)
      batchOff[bi * 64] = base;
      for (let k = 0; k < count; k++) {
        const o = cursor * 8;
        bF[o] = center[0]; bF[o + 1] = center[1]; bF[o + 2] = center[2]; bF[o + 3] = radius;
        bU[o + 4] = bi; bU[o + 5] = it.first + k; bU[o + 6] = base; bU[o + 7] = (it.layerMask ?? 1) >>> 0;
        cursor++;
      }
    }
    d.queue.writeBuffer(this.boundsBuf, 0, bArr);
    d.queue.writeBuffer(this.indirectResetBuf, 0, reset);
    d.queue.writeBuffer(this.batchOffsetBuf, 0, batchOff);
    this._boundInstBuf = instanceBuffer;
    if (rebind) {
      this._boundHiZView = null;
      this.cullBg = this.cullBgPass2 = null;
      this.drawBg = d.createBindGroup({
        layout: this.drawBgl,
        entries: [
          { binding: 0, resource: { buffer: instanceBuffer } },
          { binding: 1, resource: { buffer: this.visibleBuf } },
          { binding: 2, resource: { buffer: this.batchOffsetBuf, offset: 0, size: 16 } },
        ],
      });
    }
    return true;
  }

  _ensureHiZ(srcW, srcH, depthView) {
    const d = this.device, C = GPUShaderStage.COMPUTE;
    const { w, h, mips } = computeHzbDims(srcW, srcH);
    if (!this._hiZPipes) {
      const mkPipe = (sampleType, code, entryPoint) => {
        const layout = d.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: C, buffer: { type: 'uniform' } },
            { binding: 1, visibility: C, texture: { sampleType, viewDimension: '2d' } },
            { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
            { binding: 3, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
            { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
            { binding: 5, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
          ],
        });
        const pipeline = d.createComputePipeline({
          layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }),
          compute: { module: d.createShaderModule({ code }), entryPoint },
        });
        return { layout, pipeline };
      };
      this._hiZPipes = {
        wgDepth: mkPipe('depth', CULL_HIZ_WG_DEPTH_WGSL, 'cs_cull_hiz_depth'),
        wgChain: mkPipe('unfilterable-float', CULL_HIZ_WG_CHAIN_WGSL, 'cs_cull_hiz_chain'),
      };
    }
    if (!this._hiZ || this._hiZ.w !== w || this._hiZ.h !== h || this._hiZ.srcW !== srcW || this._hiZ.srcH !== srcH) {
      const oldHiZ = this._hiZ;
      if (oldHiZ) {
        if (typeof d.queue?.onSubmittedWorkDone === 'function') {
          this._retiredHiZ.push(oldHiZ);
          d.queue.onSubmittedWorkDone().then(() => { const idx = this._retiredHiZ.indexOf(oldHiZ); if (idx >= 0) this._retiredHiZ.splice(idx, 1); oldHiZ.destroy(); }, () => oldHiZ.destroy());
        } else oldHiZ.destroy();
      }
      const texture = d.createTexture({
        size: [w, h, 1], mipLevelCount: mips, dimension: '2d', format: 'r32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      const levels = Array.from({ length: mips }, (_, m) => texture.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));
      const passStarts = [];
      for (let m = 0; m < mips; m += 4) passStarts.push(m);
      const data = new Uint32Array(passStarts.length * 64);
      passStarts.forEach((m, pi) => {
        const cnt = Math.min(4, mips - m);
        const sw = m === 0 ? srcW : Math.max(1, w >> (m - 1));
        const sh = m === 0 ? srcH : Math.max(1, h >> (m - 1));
        const dw = Math.max(1, w >> m), dh = Math.max(1, h >> m);
        data.set([sw, sh, dw, dh, cnt, 0, 0, 0], pi * 64);
      });
      const sizes = d.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(sizes, 0, data);
      const dummyTex = [0, 1, 2].map(() => d.createTexture({ size: [1, 1, 1], dimension: '2d', format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING }));
      const dummyViews = dummyTex.map((t) => t.createView());
      const buildBg = (pi, from) => {
        const m = passStarts[pi];
        const pipe = pi === 0 ? this._hiZPipes.wgDepth : this._hiZPipes.wgChain;
        return d.createBindGroup({
          layout: pipe.layout,
          entries: [
            { binding: 0, resource: { buffer: sizes, offset: pi * 256, size: 32 } },
            { binding: 1, resource: from },
            { binding: 2, resource: levels[m] },
            { binding: 3, resource: m + 1 < mips ? levels[m + 1] : dummyViews[0] },
            { binding: 4, resource: m + 2 < mips ? levels[m + 2] : dummyViews[1] },
            { binding: 5, resource: m + 3 < mips ? levels[m + 3] : dummyViews[2] },
          ],
        });
      };
      this._hiZ = {
        w, h, srcW, srcH, mips, passStarts, buildBg,
        steps: passStarts.map((m, pi) => (pi === 0 ? null : buildBg(pi, levels[m - 1]))),
        depth: null,
        view: texture.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: mips }),
        destroy() { texture.destroy(); sizes.destroy(); for (const dt of dummyTex) dt.destroy(); },
      };
      this._boundHiZView = null;
    }
    if (this._hiZ.depth !== depthView) {
      this._hiZ.depth = depthView;
      this._hiZ.steps[0] = this._hiZ.buildBg(0, depthView);
    }
    return this._hiZ;
  }

  _buildHiZ(encoder, depthView, width, height) {
    const hz = this._ensureHiZ(width, height, depthView);
    const hp = encoder.beginComputePass({ label: 'cull-hzb-pyramid' });
    hz.passStarts.forEach((m, pi) => {
      hp.setPipeline(pi === 0 ? this._hiZPipes.wgDepth.pipeline : this._hiZPipes.wgChain.pipeline);
      hp.setBindGroup(0, hz.steps[pi]);
      const dw = Math.max(1, hz.w >> m), dh = Math.max(1, hz.h >> m);
      hp.dispatchWorkgroups(Math.ceil(dw / 16), Math.ceil(dh / 16), 1);
    });
    hp.end();
    return hz;
  }

  _ensureCullBindGroups(hiZView) {
    if (hiZView === this._boundHiZView && this.cullBg && this.cullBgPass2) return;
    this._boundHiZView = hiZView;
    const mk = (uBuf) => this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: this._boundInstBuf } },
        { binding: 2, resource: { buffer: this.boundsBuf } },
        { binding: 3, resource: { buffer: this.visibleBuf } },
        { binding: 4, resource: { buffer: this.indirectArgsBuf } },
        { binding: 5, resource: { buffer: this.occlSlotsBuf } },
        { binding: 6, resource: { buffer: this.occlMetaBuf } },
        { binding: 7, resource: hiZView },
      ],
    });
    this.cullBg = mk(this.uniformBuf);
    this.cullBgPass2 = mk(this.uniformBufPass2);
  }

  /** Encode Pass-1 compute frustum + conservative HZB pyramid cull pass into `encoder`. */
  dispatch(encoder, frustumPlanes, prevViewProj, depthView, hasHiZ, width, height, fovY, near = 0.05, tsWrites = null, camLayerMask = 0xffffffff) {
    this.hasPass2Pending = false;
    if (!this.totalInstances || !this.batches.length) return;
    const useHiZ = Boolean(hasHiZ && depthView);
    const hz = useHiZ ? this._buildHiZ(encoder, depthView, width, height) : null;
    this._ensureCullBindGroups(hz ? hz.view : this.fallbackHiZView);

    this._lastFrustum.set(frustumPlanes);
    this._lastLayerMask = (camLayerMask ?? 0xffffffff) >>> 0;
    this._uniF.set(frustumPlanes, 0);
    this._uniF.set(prevViewProj, 24);
    this._uniU[40] = this.totalInstances;
    this._uniU[41] = useHiZ ? 1 : 0;
    this._uniU[42] = useHiZ ? 1 : 0; // twoPass: queue occluded instances for Pass-2 rescue
    this._uniU[43] = this._lastLayerMask;
    this._uniF[44] = hz ? hz.w : 1;
    this._uniF[45] = hz ? hz.h : 1;
    this._uniF[46] = hz ? (hz.mips - 1) : 0;
    this._uniF[47] = near || 0.05;
    this.device.queue.writeBuffer(this.uniformBuf, 0, this._uniData);

    encoder.copyBufferToBuffer(this.indirectResetBuf, 0, this.indirectArgsBuf, 0, this.batches.length * 20);
    encoder.copyBufferToBuffer(this.occlResetBuf, 0, this.occlMetaBuf, 0, 16);
    const pass = encoder.beginComputePass({ label: 'cull-instances-p1', ...(tsWrites ?? {}) });
    pass.setPipeline(this.cullPipe);
    pass.setBindGroup(0, this.cullBg);
    pass.dispatchWorkgroups(Math.ceil(this.totalInstances / 64), 1, 1);
    if (useHiZ) {
      pass.setPipeline(this.prepPass2Pipe);
      pass.setBindGroup(0, this.cullBg);
      pass.dispatchWorkgroups(1, 1, 1);
    }
    pass.end();
    if (useHiZ) {
      encoder.copyBufferToBuffer(this.occlMetaBuf, 4, this.pass2IndBuf, 0, 12);
      this.hasPass2Pending = true;
    }
  }

  /** Encode Pass-2 HZB rebuild from Pass-1 depth + disoccluded instance rescue into `encoder`. */
  dispatchPass2(encoder, curViewProj, curDepthView, width, height, near = 0.05, camLayerMask = this._lastLayerMask ?? 0xffffffff) {
    this.hasPass2Pending = false;
    if (!this.totalInstances || !this.batches.length || !curDepthView) return false;
    const hz = this._buildHiZ(encoder, curDepthView, width, height);
    this._ensureCullBindGroups(hz.view);

    this._uniF2.set(this._lastFrustum, 0);
    this._uniF2.set(curViewProj, 24);
    this._uniU2[40] = this.totalInstances;
    this._uniU2[41] = 1;
    this._uniU2[42] = 0; // Pass 2 does not re-queue
    this._uniU2[43] = (camLayerMask ?? 0xffffffff) >>> 0;
    this._uniF2[44] = hz.w;
    this._uniF2[45] = hz.h;
    this._uniF2[46] = hz.mips - 1;
    this._uniF2[47] = near || 0.05;
    this.device.queue.writeBuffer(this.uniformBufPass2, 0, this._uniData2);

    encoder.copyBufferToBuffer(this.indirectResetBuf, 0, this.indirectArgsBuf, 0, this.batches.length * 20);
    const pass = encoder.beginComputePass({ label: 'cull-instances-p2' });
    pass.setPipeline(this.cullPass2Pipe);
    pass.setBindGroup(0, this.cullBgPass2);
    if (typeof pass.dispatchWorkgroupsIndirect === 'function') pass.dispatchWorkgroupsIndirect(this.pass2IndBuf, 0);
    else pass.dispatchWorkgroups(Math.ceil(this.totalInstances / 64), 1, 1);
    pass.end();
    return true;
  }

  /** Encode indirect main opaque/cutout draw calls (with front-to-back sort under > 8 lights) plus non-culled items. */
  drawMain(pass, { world, mainList, pipes, isDirect, depthWrite = true, onlyCulled = false, useF2B = false, eye, rteOrigin, order, dists, consts, getGroup3ForLayout = null, g3Bg = null, emptyBg = null, drawFallback }) {
    this._syncPipes(pipes);
    const nonCulled = this._nonCulledTmp;
    nonCulled.length = 0;
    if (!onlyCulled) {
      const culledSet = this._culledSet;
      for (let i = 0; i < mainList.length; i++) {
        const it = mainList[i];
        if (!culledSet.has(it)) nonCulled.push(it);
      }
    }
    pass.setVertexBuffer(0, world.vertexBuffer);
    pass.setVertexBuffer(1, world.extraBuffer);
    const nb = this.batches.length, traitsKey = pipes.traits;
    if (useF2B && nb > 1) {
      const ex = eye[0] + rteOrigin[0], ey = eye[1] + rteOrigin[1], ez = eye[2] + rteOrigin[2];
      order.length = nb; dists.length = nb;
      for (let bi = 0; bi < nb; bi++) {
        order[bi] = bi;
        const it = this.batches[bi].item, recs = it.r?.group?.records;
        let best = 1e9;
        if (recs && recs.length > 0 && recs.length <= 64) {
          for (let k = 0; k < recs.length; k++) {
            const rc = recs[k], c = rc.center;
            const d = Math.hypot(c[0] - ex, c[1] - ey, c[2] - ez) + rc.radius * 0.5;
            if (d < best) best = d;
          }
        } else if (it.r) {
          const c = it.r.center;
          best = Math.hypot(c[0] - ex, c[1] - ey, c[2] - ez) + it.r.radius * 0.5;
        }
        dists[bi] = best;
      }
      order.sort((a, b) => ((this.batches[a].item.renderOrder || 0) - (this.batches[b].item.renderOrder || 0)) || (dists[a] - dists[b]));
    }
    let curPipe = null, curFmt = null, g3Bound = false, n = 0;
    for (let k = 0; k < nb; k++) {
      const bi = useF2B && nb > 1 ? order[k] : k;
      const b = this.batches[bi];
      const p = this.getDrawPipeline(b.item.pipe, isDirect, consts, traitsKey, depthWrite, pipes)
        ?? (!depthWrite ? this.getDrawPipeline(b.item.pipe, isDirect, consts, traitsKey, true, pipes) : null);
      if (!p) continue;
      if (pipes && getGroup3ForLayout) {
        if (!bindPipelineGroups23(pass, pipes, p, null, emptyBg, getGroup3ForLayout)) continue;
      } else if (this._pipeG3.get(p)) {
        if (!g3Bg || !emptyBg) continue;
        if (!g3Bound) { pass.setBindGroup(2, emptyBg); pass.setBindGroup(3, g3Bg); g3Bound = true; }
      }
      const fmt = b.item.mesh.indexFormat ?? 'uint32';
      if (fmt !== curFmt) { curFmt = fmt; pass.setIndexBuffer(fmt === 'uint16' ? world.indexBuffer16 : world.indexBuffer, fmt); }
      if (p !== curPipe) { curPipe = p; pass.setPipeline(p); }
      pass.setBindGroup(1, this.drawBg, [bi * 256]);
      pass.drawIndexedIndirect(this.indirectArgsBuf, bi * 20);
      n++;
    }
    if (nonCulled.length) n += drawFallback(pass, nonCulled, isDirect);
    return n;
  }

  /** Encode indirect opaque depth Z-prepass for culled batches (skipping hidden layers, depthWrite/depthTest:false, and clipping clipped objects). */
  drawDepthPrepass(zEnc, depthView, world, mainSceneGroup, opts = null) {
    const pipes = opts?.pipes ?? this._pipes;
    this._syncPipes(pipes);
    const nb = this.batches.length;
    const applyViewport = typeof opts === 'function' ? opts : (opts?.applyViewport ?? null);
    const camMask = (opts?.layerMask ?? 0xffffffff) >>> 0;
    const hasGlobalClip = Boolean(opts?.hasGlobalClip);
    const ex = opts?.exclude ?? null;
    const pickPipe = (b) => {
      const it = b.item, look = it.r?.material?.look;
      if ((((it.layerMask ?? 1) >>> 0) & camMask) === 0) return null;
      if (look?.depthWrite === false || look?.depthTest === false || look?.relief === 'pom' || look?.fieldGraph?.relief === 'pom' || (it.n > 1 && it.r?.group?.records?.some((rec) => rec.material?.look?.relief === 'pom' || rec.material?.look?.fieldGraph?.relief === 'pom'))) return null;
      if (ex && it.r && (ex.has(it.r.id) || (it.r.parent && ex.has(it.r.parent.id)) || (it.n > 1 && it.r.group?.records?.every((x) => x.visible === false || ex.has(x.id) || (x.parent && ex.has(x.parent.id)))))) return null;
      const clip = hasGlobalClip || Boolean(look?.clipPlanes?.length > 0 || (it.n > 1 && it.r?.group?.records?.some((rec) => rec.material?.look?.clipPlanes?.length > 0)));
      return this.getDepthPipeline(it.pipe, clip, pipes);
    };
    let hasOpaque = false;
    for (let bi = 0; bi < nb; bi++) if (pickPipe(this.batches[bi])) { hasOpaque = true; break; }
    if (!hasOpaque) return 0;
    const zp = zEnc.beginRenderPass({
      label: 'cull-z-prepass',
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store',
        ...(this.depthFormat === 'depth24plus-stencil8' ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'discard' } : null),
      },
    });
    applyViewport?.(zp);
    zp.setBindGroup(0, mainSceneGroup);
    zp.setVertexBuffer(0, world.vertexBuffer);
    zp.setVertexBuffer(1, world.extraBuffer);
    let curP = null, curFmt = null, zc = 0;
    for (let bi = 0; bi < nb; bi++) {
      const dp = pickPipe(this.batches[bi]);
      if (!dp) continue;
      const fmt = this.batches[bi].item.mesh.indexFormat ?? 'uint32';
      if (fmt !== curFmt) { curFmt = fmt; zp.setIndexBuffer(fmt === 'uint16' ? world.indexBuffer16 : world.indexBuffer, fmt); }
      if (dp !== curP) { curP = dp; zp.setPipeline(dp); }
      zp.setBindGroup(1, this.drawBg, [bi * 256]);
      zp.drawIndexedIndirect(this.indirectArgsBuf, bi * 20);
      zc++;
    }
    zp.end();
    return zc;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    this._hiZ?.destroy();
    this._hiZ = null;
    for (const h of this._retiredHiZ.splice(0)) h.destroy();
    for (const r of [this.uniformBuf, this.uniformBufPass2, this.occlMetaBuf, this.occlResetBuf, this.pass2IndBuf, this.boundsBuf, this.visibleBuf, this.occlSlotsBuf, this.indirectArgsBuf, this.indirectResetBuf, this.batchOffsetBuf, this.fallbackHiZ]) {
      try { r?.destroy(); } catch { /* went with the device */ }
    }
    this._drawPipes.clear();
    this._depthPipes.clear();
  }
}
