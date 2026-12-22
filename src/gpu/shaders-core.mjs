// @gelatin/engine/gpu/shaders-core — Lean Baseline WebGPU 1.0 Core Shaders (initial minimal bundle)
export { ENV_MODES, MAX_CLUSTER_LIGHTS, AOV_MODES } from '../core/index.mjs';

export const FRAME_UNIFORM_BYTES = 1664;
export const MATERIAL_GPU_BYTES = 160;
export const CULL_UNIFORM_BYTES = 144;
export const BLOOM_UNIFORM_BYTES = 32;
export const SSAO_BLUR_UNIFORM_BYTES = 16;
export const SKIN_META_BYTES = 80;
export const CLUSTER_Z_SLICES = 32;
export const CLUSTER_COUNT = 4608;
export const CLUSTER_MAX_LIGHTS = 64;
// Reserved 2 MiB sun-tile region immediately after light clusters [0..4607] and Z-bounds meta [4608..4609].
export const CLUSTER_SUN_TILE_START = CLUSTER_COUNT + 2;
export const CLUSTER_SUN_TILE_BYTES = 2 * 1024 * 1024;
export const CLUSTER_SUN_TILE_ENTRIES = CLUSTER_SUN_TILE_BYTES / 8;
export const CLUSTER_DECAL_GRID_OFFSET = CLUSTER_SUN_TILE_START + CLUSTER_SUN_TILE_ENTRIES;
export const CLUSTER_TOTAL_GRID_ENTRIES = CLUSTER_DECAL_GRID_OFFSET + CLUSTER_COUNT;
export const CLUSTER_MAX_DECALS = 16;
export const CLUSTER_DECAL_INDEX_OFFSET = CLUSTER_COUNT * CLUSTER_MAX_LIGHTS;
export const CLUSTER_PICK_MASK_OFFSET = CLUSTER_DECAL_INDEX_OFFSET + CLUSTER_COUNT * CLUSTER_MAX_DECALS;

import { G0_F, G0_FM, COMMON_WGSL, SHD_COMMON_WGSL, SHD_OPAQUE_COMMON_WGSL, SKY_COMMON_WGSL, MAT_UV_WGSL, PBR_HDR, PBR_GROUP0_BINDINGS_WGSL, PBR_SHADING_INCLUDE_WGSL } from './pbr-include.mjs';
export { G0_F, G0_FM, COMMON_WGSL, SHD_OPAQUE_COMMON_WGSL, MAT_UV_WGSL, PBR_HDR, PBR_GROUP0_BINDINGS_WGSL, PBR_SHADING_INCLUDE_WGSL };

export const G1_I = `@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;`;
export const V_COL = `struct VertexInCol{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)vCol:vec4f,@location(5)uv1:vec2f,@location(6)tangent:vec4f};`;
export const MESH_VSOUT = `struct MeshVsOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)materialId:u32,@location(6)@interpolate(flat)pickId:u32,@location(7)@interpolate(flat)instSeed:f32,@location(8)vCol:vec4f,@location(9)uv1:vec2f,@location(10)worldTan:vec4f};`;
export const POST_VS = `struct PostOut{@builtin(position)clip:vec4f,@location(0)uv:vec2f};@vertex fn vs_post(@builtin(vertex_index)v:u32)->PostOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}`;

export const SHD_H = `${SHD_COMMON_WGSL}${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(0)@binding(5)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(6)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(7)var<storage,read>matExt:array<vec4f>;
struct ShO{@builtin(position)clip:vec4f,@location(0)uv:vec2f,@location(1)@interpolate(flat)mid:u32,@location(2)uv1:vec2f};
fn shC(wp:vec3f)->vec4f{if(u_cascade.x==0u){return u_frame.shadowViewProj0*vec4f(wp,1.0);}if(u_cascade.x==1u){return u_frame.shadowViewProj1*vec4f(wp,1.0);}if(u_cascade.x==2u){return u_frame.shadowViewProj2*vec4f(wp,1.0);}if(u_cascade.x==3u){return u_frame.shadowViewProj3*vec4f(wp,1.0);}return localShadowMats[min(u_cascade.x-4u,11u)]*vec4f(wp,1.0);}
${MAT_UV_WGSL}
@fragment fn fs_shadow_cutout(i:ShO){let m=materials[i.mid];let c=m.optics.w;if(c>0.001){let mf=u32(round(max(m.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let l=i32(round(m.texMapping.x));var ta=1.0;if(l>=0){let uv=matUv(slotPick(i.uv,i.uv1,i.mid,0u),max(m.texMapping.y,0.001),i.mid,0.0);if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,uv,l,0.0).a;}else{ta=textureSampleLevel(albedoTex,texSampler,uv,l,0.0).a;}}if(ta*op<c){discard;}}}`;

export const SHADOW_WGSL = `${SHD_H}${G1_I}${V_COL}@vertex fn vs_shadow_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->ShO{let n=instances[ii];if((n.ids.z&1u)==0u){return ShO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1);}let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShO(shC(wp),v.uv,n.ids.y,v.uv1);}`;
// Minimal vertex-only opaque shadow shader (~2.5 KB vs 5.5 KB): skips fs_shadow_cutout, scatter helpers, MAT_UV_WGSL, and texture bindings for faster cold compile (P-16a).
export const SHADOW_OPAQUE_WGSL = `${SHD_OPAQUE_COMMON_WGSL}${G0_FM}@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(0)@binding(5)var<uniform>localShadowMats:array<mat4x4f,12>;${G1_I}${V_COL}
fn shC(wp:vec3f)->vec4f{if(u_cascade.x==0u){return u_frame.shadowViewProj0*vec4f(wp,1.0);}if(u_cascade.x==1u){return u_frame.shadowViewProj1*vec4f(wp,1.0);}if(u_cascade.x==2u){return u_frame.shadowViewProj2*vec4f(wp,1.0);}if(u_cascade.x==3u){return u_frame.shadowViewProj3*vec4f(wp,1.0);}return localShadowMats[min(u_cascade.x-4u,11u)]*vec4f(wp,1.0);}
@vertex fn vs_shadow_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{let n=instances[ii];if((n.ids.z&1u)==0u){return vec4f(2.0,2.0,2.0,1.0);}let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return shC(wp);}`;

export const SKY_WGSL = `${SKY_COMMON_WGSL}${G0_F}@group(0)@binding(1)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(2)var hdriSampler:sampler;struct SkyO{@builtin(position)clip:vec4f,@location(0)ndc:vec2f};
@vertex fn vs_sky(@builtin(vertex_index)vi:u32)->SkyO{let p=vec2f(f32((vi<<1u)&2u),f32(vi&2u))*2.0-1.0;return SkyO(vec4f(p,0.0,1.0),p);}
fn skyCol(i:SkyO)->vec4f{let a=u_frame.modeParams.y;if(a!=0u){if(a==6u){return vec4f(0.0,0.0,0.0,1.0);}if(a==7u){return vec4f(0.03,0.04,0.06,1.0);}return vec4f(0.02,0.025,0.035,1.0);}
let dir=safeNormalize(u_frame.camFwdFov.xyz+i.ndc.x*u_frame.camRightNear.xyz+i.ndc.y*u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
if(u_frame.hdriParams.w>1.5){return vec4f(max(textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(dir,u_frame.hdriParams.y),0.0).rgb*u_frame.hdriParams.x,vec3f(0.0)),0.0);}
if((u_frame.modeParams.w&(1u<<23u))!=0u){return vec4f(select(u_frame.studioBox2Col.rgb,u_frame.skyZenith.rgb,u_frame.modeParams.x==5u),0.0);}
return vec4f(evalSkyRadiance(dir,u_frame,true),0.0);}
@fragment fn fs_sky(i:SkyO)->@location(0)vec4f{return skyCol(i);}
@fragment fn fs_sky_direct(i:SkyO)->@location(0)vec4f{let s=skyCol(i);return vec4f(directTm(s.rgb,i.clip.xy,u_frame.viewport.zw,u_frame.renderParams.x,u_frame.renderParams.w,(u_frame.modeParams.w>>24u)&3u),1.0);}`;

// Normal textures use rg8unorm (2 B/px, WebGPU 1.0 legal) and reconstruct Z analytically via COMMON_WGSL recN().
export const PBR_FS_CORE = `${PBR_HDR}${MESH_VSOUT}
struct TexUv{uv:vec2f,gx:vec2f,gy:vec2f};struct TexNO{o:vec4f,n:vec3f};
fn slotUvAt(i:MeshVsOut,us:f32,d0:vec4f,d1:vec4f,tc:u32,xf:u32)->TexUv{let mid=i.materialId;let gx=matSlotUvD(slotPick(d0.xy,d1.xy,mid,tc),us,mid,xf);let gy=matSlotUvD(slotPick(d0.zw,d1.zw,mid,tc),us,mid,xf);
return TexUv(matSlotUv(slotPick(i.uv,i.uv1,mid,tc),us,mid,xf,max(max(abs(gx.x),abs(gx.y)),max(abs(gy.x),abs(gy.y)))),gx,gy);}
fn slotUv(i:MeshVsOut,us:f32,d0:vec4f,d1:vec4f,slot:u32)->TexUv{return slotUvAt(i,us,d0,d1,slot,slot);}
fn baseUv(i:MeshVsOut,us:f32,d0:vec4f,d1:vec4f)->TexUv{if(G4_KHR_EXT){return slotUv(i,us,d0,d1,0u);}let gx=matUvD(d0.xy,us,i.materialId);let gy=matUvD(d0.zw,us,i.materialId);return TexUv(matUv(i.uv,us,i.materialId,max(max(abs(gx.x),abs(gx.y)),max(abs(gy.x),abs(gy.y)))),gx,gy);}
fn sampA(uExt:bool,lu:u32,b:TexUv)->vec4f{if(uExt){return textureSampleGrad(extAlbedoTex,texSampler,b.uv,lu,b.gx,b.gy);}return textureSampleGrad(albedoTex,texSampler,b.uv,lu,b.gx,b.gy);}
fn sampO(uExt:bool,lu:u32,b:TexUv)->vec4f{if(uExt){return textureSampleGrad(extOrmTex,texSampler,b.uv,lu,b.gx,b.gy);}return textureSampleGrad(ormTex,texSampler,b.uv,lu,b.gx,b.gy);}
fn sampNO(mf:u32,lu:u32,n:TexUv,m:TexUv,o:TexUv)->TexNO{var s=TexNO(vec4f(1.0),vec3f(0.0,0.0,1.0));
if((mf&16u)!=0u){if((mf&64u)==0u){s.n=recN(textureSampleGrad(extNormalTex,texSampler,n.uv,lu,n.gx,n.gy).xy);}if((mf&128u)==0u){s.o=textureSampleGrad(extOrmTex,texSampler,m.uv,lu,m.gx,m.gy);if(G4_KHR_EXT&&any(o.uv!=m.uv)){s.o.r=textureSampleGrad(extOrmTex,texSampler,o.uv,lu,o.gx,o.gy).r;}}}
else{if((mf&64u)==0u){s.n=recN(textureSampleGrad(normalTex,texSampler,n.uv,lu,n.gx,n.gy).xy);}if((mf&128u)==0u){s.o=textureSampleGrad(ormTex,texSampler,m.uv,lu,m.gx,m.gy);if(G4_KHR_EXT&&any(o.uv!=m.uv)){s.o.r=textureSampleGrad(ormTex,texSampler,o.uv,lu,o.gx,o.gy).r;}}}return s;}
fn glowMap(uExt:bool,lu:u32,q:TexUv)->vec3f{if(uExt){return textureSampleGrad(extAlbedoTex,texSampler,q.uv,lu+1u,q.gx,q.gy).rgb;}return textureSampleGrad(albedoTex,texSampler,q.uv,lu+1u,q.gx,q.gy).rgb;}
fn cutKill(holes:bool,xF:u32,cut:f32,alpha:f32,fc:vec2f)->bool{if(!holes){return false;}if((xF&2u)!=0u){return alpha<max(cutIgn(fc),0.01);}if(g4_cutSmooth){return cut>0.001&&alpha<=0.001;}return cut>0.001&&alpha<cut;}
fn evalPbrCore(i:MeshVsOut,ff:bool,isBlend:bool,holes:bool)->vec4f{
g4_cutCov=1.0;
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let d0=vec4f(ux,uy);var d1=d0;if(G4_KHR_EXT){d1=vec4f(dpdx(i.uv1),dpdy(i.uv1));}let m=materials[i.materialId];
let xF=u32(round(max(m.windFlags.z,0.0)));
let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let fs=select(1.0,-1.0,!ff&&(xF&1u)!=0u);let Ng=Ng0*fs;
let us=max(m.texMapping.y,0.001);let li=i32(round(m.texMapping.x));let ht=G4_PICTURES&&li>=0;let lu=u32(max(li,0));let tw=clamp(m.texMapping.z,0.0,1.0);let ns=m.texMapping.w;
let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;let uExt=(mf&16u)!=0u;
let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);
var ta=vec4f(1.0);var to=vec4f(1.0,1.0,1.0,1.0);var N=Ng;var tre=vec3f(0.0);let glows=ht&&(mf&2u)!=0u;
var hasVT=false;var vT=vec3f(1.0,0.0,0.0);var vB=vec3f(0.0,0.0,1.0);var alpha=1.0;
if(!ht||!G4_TRIPLANAR||tw<0.01){
  var tB=TexUv(i.uv,ux,uy);
  if(ht){tB=baseUv(i,us,d0,d1);ta=sampA(uExt,lu,tB);}
  alpha=clamp(ta.a*op*i.vCol.a,0.0,1.0);
  if(cutKill(holes,xF,m.optics.w,alpha,i.clip.xy)){discard;}
  if(G4_KHR_EXT&&dot(i.worldTan.xyz,i.worldTan.xyz)>0.25){hasVT=true;vT=safeNormalize(i.worldTan.xyz-Ng0*dot(i.worldTan.xyz,Ng0),vec3f(1.0,0.0,0.0))*fs;vB=cross(Ng0,vT)*select(1.0,-1.0,i.worldTan.w<0.0);}
  if(ht){
    var no:TexNO;var nGx=tB.gx;var nGy=tB.gy;
    if(G4_KHR_EXT&&uvMask(i.materialId)!=0u){let tN=slotUv(i,us,d0,d1,1u);let tM=slotUv(i,us,d0,d1,2u);let tO=slotUv(i,us,d0,d1,3u);nGx=tN.gx;nGy=tN.gy;no=sampNO(mf,lu,tN,tM,tO);}
    else{no=sampNO(mf,lu,tB,tB,tB);}
    if((mf&1544u)!=0u&&(mf&8u)==0u){
      let dist=distance(u_frame.camPosTime.xyz,i.worldPos);
      if((mf&1024u)!=0u&&dist<184.){
        let layer=textureNumLayers(albedoTex)-1u;
        var tile=vec4f(0.);
        if(dist<46.){tile=textureSampleLevel(albedoTex,texSampler,i.worldPos.xz/128.,layer,0.);}
        if(dist>29.){let broad=textureSampleLevel(albedoTex,texSampler,i.worldPos.xz/512.,layer,1.);tile=mix(tile,broad,smoothstep(29.,46.,dist));}
        let weight=(1.-smoothstep(122.,184.,dist))*tile.a;
        let l=dot(tile.rgb,vec3f(.35,.53,.12));
        ta=vec4f(ta.rgb*clamp(1.+(mix(vec3f(l),tile.rgb,.38)-.214)*weight*1.24,vec3f(.67),vec3f(1.52)),ta.a);
      }
      if((mf&512u)!=0u&&dist<3.8){
        let fade=(1.-smoothstep(1.15,3.8,dist))*(1.-smoothstep(.0015,.006,max(length(tB.gx),length(tB.gy))));
        if(fade>.001){
          let fine=tB.uv*5.13+vec2f(.347,.612);let fx=tB.gx*5.13;let fy=tB.gy*5.13;
          var grain:vec2f;
          if(uExt){grain=textureSampleGrad(extNormalTex,texSampler,fine,lu,fx,fy).xy;}
          else{grain=textureSampleGrad(normalTex,texSampler,fine,lu,fx,fy).xy;}
          let relief=(grain-.5)*fade;
          no.n=normalize(no.n+vec3f(relief*.40,0.));
          no.o.g=clamp(no.o.g+dot(relief,vec2f(.07,-.052)),0.,1.);
        }
      }
    }
    to=no.o;
    if((mf&64u)==0u){var tbn:mat3x3f;if(G4_KHR_EXT&&hasVT){tbn=mat3x3f(vT,vB,Ng);}else{tbn=cotF(Ng,dx,dy,nGx,nGy);}N=safeNormalize(tbn*vec3f(no.n.xy*ns,max(no.n.z,0.05)),Ng);}
  }
}else{
  if(G4_KHR_EXT&&dot(i.worldTan.xyz,i.worldTan.xyz)>0.25){hasVT=true;vT=safeNormalize(i.worldTan.xyz-Ng0*dot(i.worldTan.xyz,Ng0),vec3f(1.0,0.0,0.0))*fs;vB=cross(Ng0,vT)*select(1.0,-1.0,i.worldTan.w<0.0);}
  let w0=pow(abs(Ng),vec3f(6.0));let bw=w0/max(w0.x+w0.y+w0.z,1e-5);let sg=select(vec3f(-1.0),vec3f(1.0),Ng>=vec3f(0.0));
  var tra=vec4f(0.0);var tro=vec4f(0.0);var tnS=vec3f(0.0);
  var rt=array<vec3f,3>(vec3f(0.0,0.0,-sg.x),vec3f(1.0,0.0,0.0),vec3f(sg.z,0.0,0.0));var dn=array<vec3f,3>(vec3f(0.0,-1.0,0.0),vec3f(0.0,0.0,sg.y),vec3f(0.0,-1.0,0.0));
  let twp=i.worldPos+u_frame.rteOrigin.xyz;
  for(var k=0u;k<3u;k++){let w=bw[k];if(w<=0.015){continue;}let R=rt[k];let D=dn[k];let gx=matUvD(vec2f(dot(dx,R),dot(dx,D)),us,i.materialId);let gy=matUvD(vec2f(dot(dy,R),dot(dy,D)),us,i.materialId);
  let q=TexUv(matUv(vec2f(dot(twp,R),dot(twp,D)),us,i.materialId,max(max(abs(gx.x),abs(gx.y)),max(abs(gy.x),abs(gy.y)))),gx,gy);let sa=sampA(uExt,lu,q);let sno=sampNO(mf,lu,q,q,q);tra+=sa*w;tro+=sno.o*w;if(glows){tre+=glowMap(uExt,lu,q)*w;}
  var f=Ng;f[k]*=abs(sno.n.z);tnS+=((R*sno.n.x-D*sno.n.y)*ns+f)*w;}let trN=safeNormalize(tnS,Ng);
  if(tw>0.99){ta=tra;to=tro;N=trN;}else{let tB=baseUv(i,us,d0,d1);var tN=tB;var tM=tB;var tO=tB;if(G4_KHR_EXT&&uvMask(i.materialId)!=0u){tN=slotUv(i,us,d0,d1,1u);tM=slotUv(i,us,d0,d1,2u);tO=slotUv(i,us,d0,d1,3u);}let pa=sampA(uExt,lu,tB);let pno=sampNO(mf,lu,tN,tM,tO);ta=mix(pa,tra,tw);to=mix(pno.o,tro,tw);var pN=Ng;if((mf&64u)==0u){var tbn:mat3x3f;if(G4_KHR_EXT&&hasVT){tbn=mat3x3f(vT,vB,Ng);}else{tbn=cotF(Ng,dx,dy,tN.gx,tN.gy);}pN=safeNormalize(tbn*vec3f(pno.n.xy*ns,max(pno.n.z,0.05)),Ng);}N=safeNormalize(mix(pN,trN,tw),Ng);}
  alpha=clamp(ta.a*op*i.vCol.a,0.0,1.0);
  if(cutKill(holes,xF,m.optics.w,alpha,i.clip.xy)){discard;}
}
let aFw=fwidth(alpha);if(holes&&g4_cutSmooth&&(xF&2u)==0u){g4_cutCov=cutCov(m.optics.w,alpha,aFw);if(g4_cutCov<select(0.125,0.001,u_frame.photoParams.x>0.5)){discard;}}
let dnx=dpdx(N);let dny=dpdy(N);let gAa=select(clamp(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.0,0.18),0.0,(xF&16u)!=0u);
let useBvl=(xF&4u)!=0u;
var al=m.baseColorRough.rgb*ta.rgb*select(i.vCol.rgb,vec3f(1.0),useBvl);
var rg=clamp(m.baseColorRough.w*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);
var mt=clamp(m.metalClearcoat.x*select(select(1.0,mix(0.88,1.06,to.b),ht&&m.metalClearcoat.x>0.5),to.b,ex&&ht),0.0,1.0);
let sdAbs=abs(i.instSeed);if(sdAbs>0.001&&sdAbs<1.5){al*=mix(vec3f(0.86,0.92,0.84),vec3f(1.12,1.06,0.94),sdAbs);}
let baked=(xF&8388608u)!=0u&&i.attr.w< -0.5;
let cv=select(clamp(i.attr.y,0.05,1.0),1.0,baked);let ew=select(clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x,0.0,baked);
if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}
if((mf&8388608u)!=0u&&ht){
let slope=clamp(1.-dot(N,Ng),0.,1.);
let relief=select(0.,2.*ta.a-1.,(mf&264u)==256u);
let pores=max(0.,relief);
let spread=.28-.145*rg;
rg=clamp(rg+spread*relief+.055*slope,.03,.98);
to.r=1.-clamp(.54*pores+.14*slope,0.,.68);}
let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);
al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));
let cc=m.metalClearcoat.y;let cr0=clamp(m.metalClearcoat.z,0.02,0.95);let cr=sqrt(clamp(cr0*cr0+gAa,0.0004,0.9025));
if(G4_COAT&&ht&&(mf&4194304u)!=0u){
  let cs=select(5u,0u,(mf&1048576u)!=0u);let mid=i.materialId;
  let cgx=matSlotUvD(slotPick(d0.xy,d1.xy,mid,8u),us,mid,cs);let cgy=matSlotUvD(slotPick(d0.zw,d1.zw,mid,8u),us,mid,cs);
  let cuv=matSlotUv(slotPick(i.uv,i.uv1,mid,8u),us,mid,cs,max(max(abs(cgx.x),abs(cgx.y)),max(abs(cgy.x),abs(cgy.y))));
  let cn=recN(select(textureSampleGrad(normalTex,texSampler,cuv,lu+1u,cgx,cgy).xy,textureSampleGrad(extNormalTex,texSampler,cuv,lu+1u,cgx,cgy).xy,uExt));
  let cq=(uvMask(mid)>>17u)&127u;let cns=select(1.0,f32(cq-1u)*(2.0/126.0),cq>0u);
  var ctbn=cotF(Ng,dx,dy,cgx,cgy);if(G4_KHR_EXT&&hasVT){ctbn=mat3x3f(vT,vB,Ng);}
  g4_cc=vec4f(safeNormalize(ctbn*vec3f(cn.xy*cns,max(cn.z,0.05)),Ng),0.0);
}
var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if(glows){var tE:TexUv;if(G4_KHR_EXT){tE=slotUv(i,us,d0,d1,4u);}else{tE=baseUv(i,us,d0,d1);}em*=mix(glowMap(uExt,lu,tE),tre,tw);}
if(useBvl){em+=al*(1.0-mt)*i.vCol.rgb*INV_PI;}
if((xF&8u)!=0u&&ht){em+=al*(1.0-mt)*textureSampleLevel(extAlbedoTex,texSampler,i.uv1,lu,0.0).rgb*INV_PI;}
var anMap=vec3f(1.0,0.5,1.0);
if(G4_KHR_EXT&&G4_ANISO&&ht&&(mf&1048576u)!=0u){let tA=slotUv(i,us,d0,d1,6u);if(uExt){anMap=textureSampleGrad(extOrmTex,texSampler,tA.uv,lu+1u,tA.gx,tA.gy).rgb;}else{anMap=textureSampleGrad(ormTex,texSampler,tA.uv,lu+1u,tA.gx,tA.gy).rgb;}}
if(G4_KHR_EXT&&ht){let kb=i.materialId*16u;if(kb+15u<arrayLength(&matExt)){let kf=u32(round(max(matExt[kb+15u].x,0.0)));let shO=kf&3u;let irO=(kf>>2u)&3u;
if(shO>0u){let aMx=select(textureNumLayers(albedoTex),textureNumLayers(extAlbedoTex),uExt);if(lu+shO<aMx){let shS=select(0u,5u,(kf&256u)!=0u);let shT=select(10u,9u,(kf&16u)!=0u);let s0=sampA(uExt,lu+shO,slotUvAt(i,us,d0,d1,shT,shS));var shA=s0.a;if((kf&48u)==48u){let um=uvMask(i.materialId);if(((um>>9u)&1u)!=((um>>10u)&1u)){shA=sampA(uExt,lu+shO,slotUvAt(i,us,d0,d1,10u,shS)).a;}}g4_shMap=vec4f(select(vec3f(1.0),s0.rgb,(kf&16u)!=0u),select(1.0,shA,(kf&32u)!=0u));}}
if(irO>0u){let oMx=select(textureNumLayers(ormTex),textureNumLayers(extOrmTex),uExt);if(lu+irO<oMx){let irS=select(0u,5u,(kf&512u)!=0u);let irT=select(12u,11u,(kf&64u)!=0u);let o0=sampO(uExt,lu+irO,slotUvAt(i,us,d0,d1,irT,irS));var irG=o0.g;if((kf&192u)==192u){let um=uvMask(i.materialId);if(((um>>11u)&1u)!=((um>>12u)&1u)){irG=sampO(uExt,lu+irO,slotUvAt(i,us,d0,d1,12u,irS)).g;}}g4_irMap=vec2f(select(1.0,o0.r,(kf&64u)!=0u),select(1.0,irG,(kf&128u)!=0u));}}}}
let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.materialId,i.pickId,i.instSeed);
let res=shadePbrSurfaceEx(pv,m,Ng,N,dx,dy,ux,uy,al,sqrt(clamp(rg*rg+gAa,0.0009,0.9604)),mt,cc,cr,ao,em,vT,vB,hasVT,anMap);
if(isBlend){return vec4f(select(res.rgb,res.rgb/max(u_frame.renderParams.x,0.05),res.a<-0.5&&res.a>-1.5),select(alpha,1.0,u_frame.modeParams.y!=0u));}
return res;}
`;
export const PBR_FS = `${PBR_FS_CORE}struct G4CutOut{@location(0)c:vec4f,@builtin(sample_mask)mask:u32};
@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,false,false);}
@fragment fn fs_pbr_cutout(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,false,true);}
@fragment fn fs_pbr_cutout4(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4CutOut{g4_cutSmooth=true;let c=evalPbrCore(i,ff,false,true);return G4CutOut(c,cutMask4(g4_cutCov,i.clip.xy));}
@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,true,false);}`;
export const PBR_FS_DIRECT = `${PBR_FS_CORE}@fragment fn fs_pbr_direct(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{let r=evalPbrCore(i,ff,false,false);let ul=r.a<-0.5&&r.a>-1.5;return vec4f(directTm(r.rgb,i.clip.xy,u_frame.viewport.zw,select(u_frame.renderParams.x,1.0,ul),select(u_frame.renderParams.w,0.0,ul),(u_frame.modeParams.w>>24u)&3u),1.0);}
@fragment fn fs_pbr_cutout_direct(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{g4_cutSmooth=true;let r=evalPbrCore(i,ff,false,true);let ul=r.a<-0.5&&r.a>-1.5;return vec4f(directTm(r.rgb,i.clip.xy,u_frame.viewport.zw,select(u_frame.renderParams.x,1.0,ul),select(u_frame.renderParams.w,0.0,ul),(u_frame.modeParams.w>>24u)&3u),g4_cutCov);}
@fragment fn fs_pbr_cutout_direct1(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{let r=evalPbrCore(i,ff,false,true);let ul=r.a<-0.5&&r.a>-1.5;return vec4f(directTm(r.rgb,i.clip.xy,u_frame.viewport.zw,select(u_frame.renderParams.x,1.0,ul),select(u_frame.renderParams.w,0.0,ul),(u_frame.modeParams.w>>24u)&3u),1.0);}`;

export const PBR_M_VS = `${V_COL}@vertex fn vs_pbr_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];if((n.ids.z&1u)==0u){return MeshVsOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.uv,v.attr,vec3f(0.0),0u,0u,0.0,v.vCol,v.uv1,vec4f(0.0));}let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let lc=vec3f(-v.position.z,0.0,v.position.x);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);var wt=vec4f(0.0);if(G4_KHR_EXT){wt=xTan(n,v.tangent);}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,wt);}`;

export const PBR_MESH_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_I}${PBR_FS}${PBR_M_VS}`;
export const PBR_DIRECT_MESH_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_I}${PBR_FS_DIRECT}${PBR_M_VS}`;
