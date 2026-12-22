// @gelatin/engine/gpu/trans-shaders — Lazy-loaded Indoor-Probed Water, Calm Planar Reflection, Glass & True WBOIT Shaders
import { G0_F, G0_FM, COMMON_WGSL, MAT_UV_WGSL, G1_I, V_COL, MESH_VSOUT, POST_VS, PBR_GROUP0_BINDINGS_WGSL, PBR_SHADING_INCLUDE_WGSL, PBR_FS, PBR_M_VS } from './shaders-core.mjs';
import { PBR_MESH_SKINNED_WGSL, SKIN_G1, SKIN_H } from './extra-shaders.mjs';

const TRANS_BGL = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var opqTex:texture_2d<f32>;@group(0)@binding(3)var opqDep:texture_depth_2d;@group(0)@binding(4)var linS:sampler;@group(0)@binding(5)var shadowMap:texture_depth_2d_array;@group(0)@binding(6)var shadowSampler:sampler_comparison;@group(0)@binding(7)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(8)var hdriSampler:sampler;@group(0)@binding(9)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(10)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(11)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(12)var albedoTex:texture_2d_array<f32>;@group(0)@binding(13)var ormTex:texture_2d_array<f32>;@group(0)@binding(14)var texSampler:sampler;@group(0)@binding(15)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;@group(0)@binding(18)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(19)var localShadowMap:texture_depth_2d_array;
// Indoor-probed environment reflection: samples bound local parallax probe / HDRI / baked sky cubemap before analytic fallback.
fn trEnv(d:vec3f,lod:f32)->vec3f{if(u_frame.hdriParams.w>0.25){return textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(d,u_frame.hdriParams.y),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}return evalSkyRadiance(d,u_frame,false);}
fn trEnvZenith(lod:f32)->vec3f{if(u_frame.hdriParams.w>0.25){return textureSampleLevel(hdriEnvTex,hdriSampler,vec2f(0.5,0.02),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}return evalSkyRadiance(vec3f(0.0,1.0,0.0),u_frame,false);}
// Scale normalized viewport UV into the active rendered sub-rect of opqTex (DRS / target-sized RTT captures), clamped to the last rendered texel center.
fn trOpqUv(u:vec2f)->vec2f{let t=u_frame.timeInfo.zw;let d=select(vec2f(1.0),min(t,vec2f(1.0)),t>vec2f(1e-4));return clamp(u*d,vec2f(0.0),max(d-0.5*d*u_frame.viewport.zw,vec2f(0.0)));}
// Calm still-water planar reflection sampling screen-space mirror with floor-depth masking to avoid bleeding below water floor.
fn calmPlanarRefl(uv:vec2f,N:vec3f,sd0:f32,np:f32,fp:f32,mx:vec2i)->vec4f{
  let calm=1.0-smoothstep(0.4,2.2,u_frame.waterWind.y);if(calm<=0.01){return vec4f(0.0);}
  let ruv=vec2f(uv.x+N.x*0.035,clamp(1.0-uv.y+N.z*0.035,0.004,0.996));
  if(ruv.x<=0.004||ruv.x>=0.996){return vec4f(0.0);}
  let rd=textureLoad(opqDep,clamp(vec2i(ruv*u_frame.viewport.xy),vec2i(0),mx),0);
  let rz=select(fp,rzLin(rd,np,fp),rd>1e-6);
  let floorMask=smoothstep(sd0*0.85,sd0*1.05,rz);
  let edge=smoothstep(0.0,0.1,min(min(ruv.x,1.0-ruv.x),min(ruv.y,1.0-ruv.y)));
  return vec4f(textureSampleLevel(opqTex,linS,trOpqUv(ruv),0.0).rgb,calm*edge*floorMask*0.75);
}
// Shared 32-slice tight Z-bounds cluster lookup matching CLUSTER_LIGHTS_WGSL & shadePbrSurface.
fn trCluster(cuv:vec2f,lz:f32,zn:f32,zf:f32)->vec2u{
  let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
  let zBiasRaw=bitcast<f32>(m0.x);let zFarRaw=bitcast<f32>(m0.y);let useM=zFarRaw>zBiasRaw&&zBiasRaw>=0.005;
  let zBias=select(zn,zBiasRaw,useM);let zFar=select(zf,zFarRaw,useM);
  if(useM&&m1.y==0u&&lz>zFar){return vec2u(0u,0u);}
  let zScale=select(31.0/log(max(zFar/max(zBias,0.01),1.001)),bitcast<f32>(m1.x),useM);
  let cz=select(min(1u+u32(max(log(max(lz/max(zBias,0.01),1.0))*zScale,0.0)),31u),0u,lz<zBias);
  return clusterGrid[min(u32(cuv.x*16.0),15u)+min(u32(cuv.y*9.0),8u)*16u+cz*144u];
}
${MAT_UV_WGSL}`;
const TRANS_HDR = `${TRANS_BGL}${G1_I}`;

export const WATER_WGSL = `${TRANS_HDR}
fn fbm2(a:vec2f)->f32{var p=a;var s=0.0;var am=0.5;for(var i=0u;i<5u;i++){s+=vn2(p)*am;p=R2*p*2.04+vec2f(13.7,9.2);am*=0.5;}return s;}
struct WaterUniforms{cascadeLengths:vec4f,waterLevel:vec4f,absorption:vec4f,scatter:vec4f,foamParams:vec4f,foamTint:vec4f,optics:vec4f,shoreBox:vec4f,swellDir:vec4f,flags:vec4u,rteUv01:vec4f,rteUv2C:vec4f,gerstPhase0:vec4f,gerstPhase1:vec4f};
@group(2)@binding(0)var<uniform>u_water:WaterUniforms;
@group(2)@binding(1)var waterLinSmp:sampler;
@group(2)@binding(2)var waterAnisoSmp:sampler;
@group(2)@binding(3)var oceanDispArray:texture_2d_array<f32>;
@group(2)@binding(4)var oceanSlopeArray:texture_2d_array<f32>;
@group(2)@binding(5)var oceanFoamTex:texture_2d<f32>;
@group(2)@binding(6)var oceanShoreTex:texture_2d<f32>;
@group(2)@binding(7)var oceanCausticTex:texture_2d<f32>;
struct WO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)cr:f32,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32,@location(5)xz:vec2f,@location(6)wInfo:vec4f};
var<private>WX=array<f32,6>(0.86,0.34,-0.58,0.96,-0.25,0.707);var<private>WZ=array<f32,6>(0.51,0.94,0.815,-0.28,-0.968,-0.707);
var<private>WA=array<f32,6>(0.22,0.14,0.09,0.055,0.032,0.018);var<private>WL=array<f32,6>(26.0,15.5,9.2,5.4,3.1,1.85);
var<private>WT=array<f32,6>(0.36,0.32,0.26,0.22,0.18,0.14);var<private>WS=array<f32,6>(1.0,1.08,1.15,1.22,1.3,1.4);
fn sstep(e0:f32,e1:f32,x:f32)->f32{let t=clamp((x-e0)/(e1-e0),0.0,1.0);return t*t*(3.0-2.0*t);}
fn wShoreSample(xz:vec2f)->vec4f{if(u_water.shoreBox.w<0.5){return vec4f(-40.0,200.0,0.0,0.0);}
let suv=(xz-u_water.shoreBox.xy)*u_water.shoreBox.z+vec2f(0.5);
if(any(suv<=vec2f(0.0))||any(suv>=vec2f(1.0))){return vec4f(-40.0,200.0,0.0,0.0);}
let raw=textureSampleLevel(oceanShoreTex,waterLinSmp,clamp(suv,vec2f(0.001),vec2f(0.999)),0.0);
let bEdge=smoothstep(0.0,0.06,min(min(suv.x,1.0-suv.x),min(suv.y,1.0-suv.y)));
return vec4f(mix(-40.0,raw.x,bEdge),mix(200.0,raw.y,bEdge),raw.zw*bEdge);}
fn wCascadeDamp(depthBelow:f32)->vec3f{return vec3f(sstep(0.6,14.0,depthBelow),sstep(-0.35,3.2,depthBelow),sstep(-0.2,1.2,depthBelow));}
@vertex fn vs_water(v:VertexIn,@builtin(instance_index)ii:u32)->WO{let n=instances[ii];if((n.ids.z&1u)==0u){return WO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),0.0,0u,0u,vec2f(0.0),vec4f(0.0));}
let base=xPos(n,v.position);
if(u_water.flags.x!=0u){
  let xz=select(base.xz,u_frame.camPosTime.xz+base.xz,u_water.optics.w>0.5);
  let sh=wShoreSample(xz);let depthBelow=-sh.x;let sdfShore=sh.y;
  let damp=wCascadeDamp(depthBelow);
  let distXZ=length(xz-u_frame.camPosTime.xz);
  let cell=max(distXZ*0.025,0.08);
  let L=max(u_water.cascadeLengths.xyz,vec3f(0.5));
  let lods=max(log2(vec3f(cell*u_water.cascadeLengths.w)/L)+vec3f(0.5),vec3f(0.0));
  var d=textureSampleLevel(oceanDispArray,waterLinSmp,xz/L.x+u_water.rteUv01.xy,0,lods.x).xyz*damp.x;
  if(u_water.flags.y>1u){d+=textureSampleLevel(oceanDispArray,waterLinSmp,xz/L.y+u_water.rteUv01.zw,1,lods.y).xyz*damp.y;}
  if(u_water.flags.y>2u){d+=textureSampleLevel(oceanDispArray,waterLinSmp,xz/L.z+u_water.rteUv2C.xy,2,lods.z).xyz*damp.z;}
  // Smooth far-horizon displacement & choppiness attenuation prevents polar clipmap triangle folding at storm wind speeds.
  let farDamp=1.0-0.80*sstep(90.0,950.0,distXZ);
  let chopAtten=1.0/(1.0+distXZ*0.012);
  d=vec3f(d.x*chopAtten*farDamp,clamp(d.y*farDamp,-4.5,4.5),d.z*chopAtten*farDamp);
  if(u_water.shoreBox.w>0.5&&sdfShore>-2.0&&sdfShore<65.0&&u_water.waterLevel.z>0.001){
    let gl=length(sh.zw);let shEnv=sstep(65.0,14.0,sdfShore)*sstep(-1.5,0.6,depthBelow)*sstep(0.25,0.7,gl);
    let swPh=sdfShore*0.42+u_frame.camPosTime.w*2.15*u_water.swellDir.w+vn2(xz*0.04)*3.5;
    let swH=sin(swPh)*u_water.waterLevel.z*shEnv*sstep(0.0,1.6,depthBelow);
    d.y+=swH;let sDir=-sh.zw/max(gl,1e-3);d.x+=sDir.x*swH*0.55;d.z+=sDir.y*swH*0.55;
  }
  let topMip=f32(u_water.flags.z);
  let m0=textureSampleLevel(oceanSlopeArray,waterLinSmp,vec2f(0.5),0,topMip);
  var m1=vec4f(0.0);if(u_water.flags.y>1u){m1=textureSampleLevel(oceanSlopeArray,waterLinSmp,vec2f(0.5),1,topMip);}
  var m2=vec4f(0.0);if(u_water.flags.y>2u){m2=textureSampleLevel(oceanSlopeArray,waterLinSmp,vec2f(0.5),2,topMip);}
  let unresolved=max(0.003+0.0042*u_water.swellDir.z-(m0.z+m0.w+m1.z+m1.w+m2.z+m2.w),0.0);
  var wp=vec3f(xz.x+d.x,u_water.waterLevel.x+d.y,xz.y+d.z);
  if(u_water.shoreBox.w>0.5&&sh.x>0.22){wp.y=min(wp.y,u_water.waterLevel.x-0.08*sstep(0.22,0.95,sh.x));}
  else if(u_water.shoreBox.w>0.5&&wp.y<u_water.waterLevel.x){wp.y=max(wp.y,min(u_water.waterLevel.x+sh.x+0.03,u_water.waterLevel.x));}
  let slick=sstep(0.28,0.72,vn2(xz*0.008+vec2f(u_frame.camPosTime.w*0.012)));
  return WO(u_frame.viewProj*vec4f(wp,1.0),wp,vec3f(0.0,1.0,0.0),max(d.y,0.0),n.ids.y,n.ids.w,xz,vec4f(depthBelow,sdfShore,slick,unresolved));
}
let wp=base;let ws=clamp(u_frame.waterWind.y/8.0,0.15,2.2);let aS=pow(ws,0.85)*(1.0-smoothstep(140.0,420.0,length(wp.xz-u_frame.camPosTime.xz))*0.72);let ss=0.7+0.3*ws;
var dp=vec3f(0.0);var hx=0.0;var hz=0.0;var cr=0.0;
let gPh=array<f32,6>(u_water.gerstPhase0.x,u_water.gerstPhase0.y,u_water.gerstPhase0.z,u_water.gerstPhase0.w,u_water.gerstPhase1.x,u_water.gerstPhase1.y);
for(var i=0u;i<6u;i++){let dx=WX[i];let dz=WZ[i];let k=TWO_PI/WL[i];let a=WA[i]*aS;let ph=k*(dx*wp.x+dz*wp.z)+gPh[i]-sqrt(9.81*k)*WS[i]*ss*u_frame.camPosTime.w;let s=sin(ph);let c=cos(ph);dp+=vec3f(WT[i]*a*dx*c,a*s,WT[i]*a*dz*c);hx+=k*a*dx*c;hz+=k*a*dz*c;cr+=max(s,0.0)*WT[i];}
let fp=wp+dp;return WO(u_frame.viewProj*vec4f(fp,1.0),fp,safeNormalize(vec3f(-hx,1.0,-hz),vec3f(0.0,1.0,0.0)),cr,n.ids.y,n.ids.w,wp.xz,vec4f(60.0,1e4,1.0,0.0));}
fn capN(p:vec2f,t:f32,wd:vec2f,fd:f32)->vec3f{let e=0.06;let p1=p*0.65+wd*(t*0.42);let p2=p*1.45-vec2f(-wd.y,wd.x)*(t*0.68)+vec2f(7.3,11.1);let p3=p*3.2+wd*(t*1.05)+vec2f(-4.2,19.7);
let h0=vn2(p1)*0.5+vn2(p2)*0.32+vn2(p3)*0.18;let hx=vn2(p1+vec2f(e,0.0))*0.5+vn2(p2+vec2f(e*2.2,0.0))*0.32+vn2(p3+vec2f(e*4.5,0.0))*0.18;let hz=vn2(p1+vec2f(0.0,e))*0.5+vn2(p2+vec2f(0.0,e*2.2))*0.32+vn2(p3+vec2f(0.0,e*4.5))*0.18;
let s=0.48*fd/e;return safeNormalize(vec3f(-(hx-h0)*s,1.0,-(hz-h0)*s),vec3f(0.0,1.0,0.0));}
fn wSh(wp:vec3f)->f32{let p=vec4f(wp+vec3f(0.0,0.08,0.0),1.0);let c0=u_frame.shadowViewProj0*p;let s0=c0.xyz/max(c0.w,1e-6);let u0=vec2f(s0.x*0.5+0.5,0.5-s0.y*0.5);let i0=u0.x>0.01&&u0.x<0.99&&u0.y>0.01&&u0.y<0.99&&s0.z>0.0&&s0.z<1.0;
if(i0||u_frame.shadowCascade.x>=1e8){return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u0,vec2f(0.001),vec2f(0.999)),0,clamp(s0.z-0.001,0.0,1.0)),u_frame.shadowParams.w),i0);}
let c1=u_frame.shadowViewProj1*p;let s1=c1.xyz/max(c1.w,1e-6);let u1=vec2f(s1.x*0.5+0.5,0.5-s1.y*0.5);let i1=u1.x>0.005&&u1.x<0.995&&u1.y>0.005&&u1.y<0.995&&s1.z>0.0&&s1.z<1.0;
if(i1||u_frame.shadowExtra.x<=0.0||u_frame.shadowExtra.x>=1e8){return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u1,vec2f(0.001),vec2f(0.999)),1,clamp(s1.z-0.0012,0.0,1.0)),u_frame.shadowParams.w),i1);}
let c2=u_frame.shadowViewProj2*p;let s2=c2.xyz/max(c2.w,1e-6);let u2=vec2f(s2.x*0.5+0.5,0.5-s2.y*0.5);let i2=u2.x>0.005&&u2.x<0.995&&u2.y>0.005&&u2.y<0.995&&s2.z>0.0&&s2.z<1.0;
if(i2||u_frame.shadowExtra.z<=0.0||u_frame.shadowExtra.z>=1e8){return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u2,vec2f(0.001),vec2f(0.999)),2,clamp(s2.z-0.0012,0.0,1.0)),u_frame.shadowParams.w),i2);}
let c3=u_frame.shadowViewProj3*p;let s3=c3.xyz/max(c3.w,1e-6);let u3=vec2f(s3.x*0.5+0.5,0.5-s3.y*0.5);let i3=u3.x>0.005&&u3.x<0.995&&u3.y>0.005&&u3.y<0.995&&s3.z>0.0&&s3.z<1.0;
return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u3,vec2f(0.001),vec2f(0.999)),3,clamp(s3.z-0.0012,0.0,1.0)),u_frame.shadowParams.w),i3);}
fn wSpecLt(lt:PointLightGpu,wp:vec3f,N:vec3f,V:vec3f,a:f32)->vec3f{if(lt.spotExtra.w<0.5){return vec3f(0.0);}
if(lt.spotExtra.w>1.5){let L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));return lt.colorPower.rgb*(dGgx(max(dot(N,safeNormalize(V+L,N)),0.0),a)*0.045*max(dot(N,L),0.0)*lt.colorPower.w);}
let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,1.0);if(d2>=rn*rn){return vec3f(0.0);}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+0.4);
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
return lt.colorPower.rgb*(dGgx(max(dot(N,safeNormalize(V+L,N)),0.0),a)*0.045*max(dot(N,L),0.0)*at);}
fn wCausticRGB(entryXZ:vec2f,subY:f32,sn:vec3f,cd:f32)->vec3f{
let sc=max(u_water.foamTint.w,0.1);let invL2=1.0/(max(u_water.cascadeLengths.z,0.5)*sc);let invL1=1.0/(max(u_water.cascadeLengths.y,1.0)*sc);
let uvF=entryXZ*invL2+u_water.rteUv2C.zw;let uvM=entryXZ*invL1+u_water.gerstPhase1.zw;
let lodF=clamp(log2(max(cd*0.08,1.0))+subY*0.18,0.0,4.0);let lodM=clamp(log2(max(cd*0.025,1.0)),0.0,4.0);
let dOff=normalize(vec2f(sn.x+0.001,sn.z+0.001))*clamp(subY*0.0014,0.0008,0.0055);
let cR=textureSampleLevel(oceanCausticTex,waterLinSmp,uvF+dOff,lodF);
let cG=textureSampleLevel(oceanCausticTex,waterLinSmp,uvF,lodF);
let cB=textureSampleLevel(oceanCausticTex,waterLinSmp,uvF-dOff,lodF);
let cMac=textureSampleLevel(oceanCausticTex,waterLinSmp,uvM,lodM).b;
let tMid=sstep(1.2,4.8,subY);
let rawRgb=vec3f(mix(cR.r,cR.g,tMid),mix(cG.r,cG.g,tMid),mix(cB.r,cB.g,tMid));
let fine=mix(vec3f(rawRgb.g),rawRgb,0.34);
return max(fine*(0.62+0.48*cMac)-vec3f(0.55),vec3f(0.0));}
@fragment fn fs_water(i:WO,@builtin(front_facing)ff:bool)->@location(0)vec4f{
let dXZdx=dpdx(i.xz);let dXZdy=dpdy(i.xz);
let t=u_frame.camPosTime.w;let tf=i.wp-u_frame.camPosTime.xyz;let cd=length(tf);let vd=tf/max(cd,1e-4);let V=-vd;
let uv=i.clip.xy*u_frame.viewport.zw;let mx=vec2i(u_frame.viewport.xy)-vec2i(1);let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
if(u_water.flags.x!=0u){
  var depthBelow=i.wInfo.x;var sdfShore=i.wInfo.y;var shGrad=vec2f(0.0);
  if(u_water.shoreBox.w>0.5){
    let shP=wShoreSample(i.xz);depthBelow=-shP.x;sdfShore=shP.y;shGrad=shP.zw;
  }
  let damp=wCascadeDamp(depthBelow);
  let slick=i.wInfo.z;let unresolved=i.wInfo.w;
  let invL=vec3f(1.0)/max(u_water.cascadeLengths.xyz,vec3f(0.5));
  var s0=vec4f(0.0);var t0=1.0;
  if(damp.x>0.001){let u0=i.xz*invL.x+u_water.rteUv01.xy;s0=textureSampleGrad(oceanSlopeArray,waterLinSmp,u0,0,dXZdx*invL.x,dXZdy*invL.x)*damp.x;s0.z*=damp.x;s0.w*=damp.x;t0=textureSampleGrad(oceanDispArray,waterLinSmp,u0,0,dXZdx*invL.x,dXZdy*invL.x).w;}
  var s1=vec4f(0.0);var t1=1.0;
  if(u_water.flags.y>1u&&damp.y>0.001){let u1=i.xz*invL.y+u_water.rteUv01.zw;s1=textureSampleGrad(oceanSlopeArray,waterLinSmp,u1,1,dXZdx*invL.y,dXZdy*invL.y)*damp.y;s1.z*=damp.y;s1.w*=damp.y;t1=textureSampleGrad(oceanDispArray,waterLinSmp,u1,1,dXZdx*invL.y,dXZdy*invL.y).w;}
  var s2=vec4f(0.0);var t2=1.0;
  let sl2=mix(0.68,1.0,slick);
  let w2=damp.z*sl2*(1.0-smoothstep(95.0,165.0,cd));
  if(u_water.flags.y>2u&&w2>0.004){let u2=i.xz*invL.z+u_water.rteUv2C.xy;s2=textureSampleGrad(oceanSlopeArray,waterAnisoSmp,u2,2,dXZdx*invL.z,dXZdy*invL.z)*w2;s2.z*=w2;s2.w*=w2;t2=textureSampleGrad(oceanDispArray,waterLinSmp,u2,2,dXZdx*invL.z,dXZdy*invL.z).w;}
  var shoreSlope=vec2f(0.0);var shoreSurf=0.0;
  if(u_water.shoreBox.w>0.5&&sdfShore>-2.0&&sdfShore<55.0&&u_water.waterLevel.z>0.001){
    let gl=length(shGrad);let shEnv=sstep(55.0,10.0,sdfShore)*sstep(-1.0,0.4,depthBelow)*sstep(0.25,0.7,gl);
    let swPh=sdfShore*0.42+t*2.15*u_water.swellDir.w+vn2(i.xz*0.04)*3.5;
    let sDir=-shGrad/max(gl,1e-3);
    shoreSlope=sDir*(cos(swPh)*0.42*u_water.waterLevel.z*shEnv*sstep(0.0,1.4,depthBelow));
    let surfD=clamp(0.55+u_water.waterLevel.z*3.2,0.65,2.4);
    shoreSurf=sstep(surfD,0.08,depthBelow)*(0.40+0.60*(sin(swPh*1.45+vn2(i.xz*0.18)*2.8)*0.5+0.5))*sstep(22.0,2.0,sdfShore)*clamp(0.45+u_water.waterLevel.z*1.1,0.45,1.0);
  }
  let slope=s0.xy+s1.xy+s2.xy+shoreSlope;
  let variance=max(s0.zw-s0.xy*s0.xy,vec2f(0.0))+max(s1.zw-s1.xy*s1.xy,vec2f(0.0))+max(s2.zw-s2.xy*s2.xy,vec2f(0.0));
  var N=safeNormalize(vec3f(-slope.x,1.0,-slope.y),vec3f(0.0,1.0,0.0));
  let dndx=dpdx(N);let dndy=dpdy(N);let geoVar=min(0.25*(dot(dndx,dndx)+dot(dndy,dndy)),0.18);
  let alpha2=u_water.optics.x*u_water.optics.x+unresolved*damp.z*damp.z+variance.x+variance.y+geoVar;
  let alpha=sqrt(clamp(alpha2,0.000225,0.85));
  if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,u_water.scatter.rgb,N,alpha,0.0,1.0,i.clip.z,i.pid,u_frame);}
  // Weighted multi-cascade Jacobian + wind-sheared gale wave-crest whitecaps.
  let jac=min(mix(1.0,t0,damp.x),min(mix(1.0,t1,damp.y)*0.84+0.16,mix(1.0,t2,w2)*0.72+0.28));
  let foamDist=1.0-0.60*sstep(75.0,460.0,cd);
  let crestRaw=clamp(i.wp.y-u_water.waterLevel.x,0.0,1.8);
  let galeWind=smoothstep(9.0,18.5,u_water.swellDir.z);
  var galeCrest=0.0;
  if(galeWind>0.01&&crestRaw>0.46){
    let gPat=smoothstep(0.30,0.76,vn2(i.xz*0.24+vec2f(t*0.28,-t*0.22))*0.65+vn2(i.xz*0.62-vec2f(t*0.42,t*0.31))*0.35);
    galeCrest=smoothstep(0.46,1.45,crestRaw)*galeWind*gPat*0.56*foamDist;
  }
  var foamAmt=clamp(max((u_water.foamParams.x-jac)*u_water.foamParams.y*0.62*foamDist,galeCrest),0.0,0.92);
  let sv=wSh(i.wp);
  // Seamless Underwater Wave Underside: 48.6-deg Snell's Window + Crisp Prismatic Rim + Luminous Marine Sapphire TIR!
  if(!ff&&u_frame.camPosTime.y<u_water.waterLevel.x+0.35){
    let Nu=-N;let cosI=max(dot(V,Nu),0.0);let Rd=reflect(-V,Nu);
    let envTop=trEnvZenith(max(u_frame.hdriParams.z-1.0,1.0));
    let tirTint=mix(max(u_water.scatter.rgb*vec3f(0.6,1.35,2.05),vec3f(0.008,0.135,0.265)),vec3f(0.009,0.155,0.295),0.60);
    let deepU=tirTint*(envTop*0.36+u_frame.sunColorAmb.rgb*max(sn.y,0.12)*0.42)*mix(0.42,1.12,clamp(Rd.y*0.5+0.5,0.0,1.0));
    let COS_CRIT=0.6614;let edge=clamp(alpha*1.05,0.012,0.048);
    let winR=sstep(COS_CRIT-edge-0.0055,COS_CRIT+edge-0.0055,cosI);
    let winG=sstep(COS_CRIT-edge,COS_CRIT+edge,cosI);
    let winB=sstep(COS_CRIT-edge+0.0055,COS_CRIT+edge+0.0055,cosI);
    let win=vec3f(winR,winG,winB);
    var colU=deepU;
    if(winR>0.001){
      var Tdir=refract(-V,Nu,1.333);
      if(dot(Tdir,Tdir)<1e-5){Tdir=safeNormalize(-V-Nu*dot(-V,Nu),vec3f(0.0,1.0,0.0));}
      let cosT=max(dot(Tdir,N),0.0);
      let Fu=0.02+0.98*pow(1.0-cosT,5.0);
      let rC=safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0));
      let uC=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
      let nTiltU=vec2f(dot(N,rC),-dot(N,uC));
      let wuv=clamp(uv+nTiltU*0.036,vec2f(0.002),vec2f(0.998));
      let rawDU=textureLoad(opqDep,clamp(vec2i(wuv*u_frame.viewport.xy),vec2i(0),mx),0);
      let uSurfZ=rzLin(i.clip.z,np,fp);
      let uObjZ=select(fp,rzLin(rawDU,np,fp),rawDU>1e-6);
      let aboveSky=select(evalSkyRadiance(vec3f(Tdir.x,max(Tdir.y,0.01),Tdir.z),u_frame,true),trEnv(vec3f(Tdir.x,max(Tdir.y,0.01),Tdir.z),clamp(alpha*u_frame.hdriParams.z*1.1,0.0,u_frame.hdriParams.z)),u_frame.hdriParams.w>1.5);
      let above=select(aboveSky,textureSampleLevel(opqTex,linS,trOpqUv(wuv),0.0).rgb,rawDU>1e-6&&uObjZ>uSurfZ+0.25);
      let aT=max(alpha*1.25,0.028);let mu=max(dot(Tdir,sn),0.0);let dT=mu*mu*(aT*aT-1.0)+1.0;
      let sunLobe=(aT*aT/(PI*max(dT*dT,1e-6)))*0.36*max(u_frame.sunDirPower.w*0.35,0.4)*sv;
      let skyWin=above*1.32+u_frame.sunColorAmb.rgb*sunLobe;
      colU=mix(deepU,mix(skyWin,deepU,Fu*0.76),win);
    }
    colU*=1.0-0.55*max(foamAmt,shoreSurf);
    return vec4f(max(colU,vec3f(0.0)),1.0);
  }
  if(!ff){N=safeNormalize(vec3f(-slope.x*0.45,1.0,-slope.y*0.45),vec3f(0.0,1.0,0.0));}
  // Above-Water Foreground-Guarded Refraction & True Beer-Lambert Optics (early-out skips 7 fetches on opaque deep water!)
  let sd0=rzLin(i.clip.z,np,fp);
  let bd0=textureLoad(opqDep,clamp(vec2i(i.clip.xy),vec2i(0),mx),0);
  let bD=select(fp,rzLin(bd0,np,fp),bd0>1e-6);
  let viewCos=max(dot(-V,safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0))),0.08);
  let rawThick=max(bD-sd0,0.0)/viewCos;
  let rawTrans=exp(-u_water.absorption.rgb*min(rawThick,65.0));
  var optDepth=rawThick;var sb=vec3f(0.0);var trans=rawTrans;
  if(bd0>1e-6&&max(rawTrans.r,max(rawTrans.g,rawTrans.b))>0.012){
    let rCam=safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0));
    let uCam=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
    let nTilt=vec2f(dot(vec3f(N.x,0.0,N.z),rCam),-dot(vec3f(N.x,0.0,N.z),uCam));
    let ruv=clamp(uv+nTilt*(u_water.optics.y*clamp(rawThick*0.28,0.0,1.0)/max(sd0*0.025,1.0)),vec2f(0.002),vec2f(0.998));
    let rdz=textureLoad(opqDep,clamp(vec2i(ruv*u_frame.viewport.xy),vec2i(0),mx),0);
    let rbd=select(fp,rzLin(rdz,np,fp),rdz>1e-6);
    let ok=rdz>1e-6&&(rbd>sd0+0.02);
    let finalUv=select(uv,ruv,ok);let finalRawD=select(bd0,rdz,ok);
    optDepth=select(rawThick,max(rbd-sd0,0.0)/viewCos,ok);
    trans=exp(-u_water.absorption.rgb*min(optDepth,65.0));
    sb=textureSampleLevel(opqTex,linS,trOpqUv(finalUv),0.0).rgb;
    // Refracted Dual-Layer 3D RGB Seabed Caustics (coats terrain + VisBuffer CLOD boulders!)
    if(optDepth>0.015&&optDepth<32.0&&u_water.foamParams.w>0.001){
      let ndcB=vec2f(finalUv.x*2.0-1.0,1.0-finalUv.y*2.0);
      let wpBH=u_frame.invViewProj*vec4f(ndcB,finalRawD,1.0);
      let wpB=wpBH.xyz/max(wpBH.w,1e-6);
      let subY=max(u_water.waterLevel.x-wpB.y,0.0);
      let refrSn=refract(-sn,vec3f(0.0,1.0,0.0),0.75);
      let entryXZ=wpB.xz-refrSn.xz*(subY/max(-refrSn.y,0.15));
      let cRgb=wCausticRGB(entryXZ,subY,sn,cd);
      let cEnv=smoothstep(0.03,0.34,subY)*exp(-subY*0.14)*(1.0-smoothstep(48.0,170.0,cd));
      let cSh=wSh(wpB);
      let cBoost=u_water.foamParams.w*cEnv*cSh*max(sn.y,0.08)*min(max(u_frame.sunDirPower.w*0.32,0.35),2.6);
      sb+=max(sb,vec3f(0.06,0.08,0.09))*cRgb*cBoost;
    }
  }
  let envAmb=trEnvZenith(max(u_frame.hdriParams.z-1.0,1.0));
  let sunLit=u_frame.sunColorAmb.rgb*max(u_frame.sunDirPower.w*0.32,0.28);
  let litTerm=envAmb*0.48+sunLit*(0.30+0.70*sv)*max(sn.y,0.06);
  var inscatter=u_water.scatter.rgb*litTerm;
  if(depthBelow<22.0){
    let clarityW=exp(-u_water.absorption.g*5.2);
    let shallowW=exp(-0.22*max(depthBelow,0.0))*sstep(22.0,2.5,depthBelow)*clarityW;
    inscatter+=vec3f(0.008,0.145,0.160)*shallowW*litTerm;
  }
  // Backlit Sea-Glass Emerald/Turquoise Wave-Crest Subsurface Scattering (SSS)
  let nv=max(dot(N,V),1e-4);let nlRaw=dot(N,sn);let nl=max(nlRaw,0.0);
  let crestH=clamp(i.wp.y-u_water.waterLevel.x,0.0,1.4);
  let sunBack=clamp(dot(sn,-V),0.0,1.0);let sb2=sunBack*sunBack;
  let k1=u_water.scatter.w*crestH*0.95*(sb2*sb2)*pow(max(0.55-0.45*nlRaw,0.0),2.4);
  let k2=u_water.scatter.w*0.20*(nv*nv)*max(crestH+0.10,0.10);
  let sssTint=mix(u_water.scatter.rgb*vec3f(0.45,1.55,1.25),vec3f(0.016,0.185,0.145),0.45);
  let sss=sssTint*sunLit*(k1+k2)*sv;
  let body=sb*trans+(inscatter+sss)*(vec3f(1.0)-trans);
  // Roughness-Aware Fresnel + Sky/HDRI Reflection + LEAN GGX Sun Glints
  let F0=0.02;let F90=max(1.0-0.65*sqrt(alpha),F0);let F=F0+(F90-F0)*pow(1.0-nv,5.0);
  let R=reflect(-V,N);let reflDir=vec3f(R.x,max(R.y,0.012),R.z);
  let reflLod=clamp(alpha*u_frame.hdriParams.z*1.55,0.0,u_frame.hdriParams.z);
  let envRefl=trEnv(reflDir,reflLod);
  let plRefl=calmPlanarRefl(uv,N,sd0,np,fp,mx);
  let reflCol=mix(envRefl,plRefl.rgb,plRefl.a*0.65);
  let H=safeNormalize(V+sn,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);
  let aS=max(alpha,0.014);
  let fSpec=F0+(1.0-F0)*pow(1.0-vh,5.0);
  var spec=u_frame.sunColorAmb.rgb*(dGgx(nh,aS)*vGgx(nv,nl,aS)*fSpec*nl*u_frame.sunDirPower.w*sv*(1.0+u_water.foamParams.z*0.45));
  if(u_water.foamParams.z>0.01&&nl>0.0&&nh>0.84){
    let glintA=max(alpha*0.42,0.008);
    let gNoise=vn2(i.xz*4.5+vec2f(t*0.7,-t*0.5))*vn2(i.xz*11.3-vec2f(t*1.1,t*0.8));
    spec+=u_frame.sunColorAmb.rgb*(dGgx(nh,glintA)*vGgx(nv,nl,glintA)*fSpec*nl*u_frame.sunDirPower.w*sv*u_water.foamParams.z*smoothstep(0.28,0.68,gNoise)*0.55);
  }
  let tl=min(u_frame.modeParams.z,256u);
  if(tl<=8u){for(var li=0u;li<tl;li++){spec+=wSpecLt(u_frame.lights[li],i.wp,N,V,max(aS,0.06));}}
  else{let cl=trCluster(clamp(uv,vec2f(0.0),vec2f(0.999999)),sd0,max(np,0.01),max(fp,max(np,0.01)+1.0));
  let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){spec+=wSpecLt(clusterLights[clusterIndices[cl.x+ci]],i.wp,N,V,max(aS,0.06));}}
  let vth=optDepth*max(V.y,0.05);
  var wc=mix(body,reflCol,F*mix(0.45,1.0,smoothstep(0.05,0.65,vth)))+spec;
  // Vanishing waterline meniscus cleanly blends into wet beach sand/rock
  let edgeFade=smoothstep(0.0,0.11+cd*5e-4,vth);
  wc=mix(sb,wc,select(1.0,edgeFade,bd0>1e-6));
  // Lacy Voronoi Jacobian Whitecaps + Shoreline Surf Rings + Rock Contact Foam
  let contactBand=max(u_water.waterLevel.w,0.2);
  let rockContact=select(0.0,sstep(contactBand,0.02,vth)*smoothstep(0.01,0.12,vth)*(0.52+0.48*vn2(i.xz*1.6+vec2f(t*0.35,-t*0.25)))*clamp(0.46+u_water.waterLevel.z*1.15,0.46,0.95),bd0>1e-6&&vth<contactBand);
  let totalFoam=clamp(max(foamAmt,max(shoreSurf*0.85,rockContact*0.82)),0.0,1.0);
  var cover=0.0;
  if(totalFoam>0.03){
    // Domain-warped + rotated 3-octave frothy sea-foam (macro wind streaks + organic warped lace + fine bubble froth -> zero geometric honeycomb!)
    let fWarp=vec2f(vn2(i.xz*0.24+vec2f(t*0.18,-t*0.14)),vn2(i.xz*0.24+vec2f(17.3-t*0.15,9.1+t*0.19)))-vec2f(0.5);
    let wXZ=i.xz+fWarp*1.55-slope*0.55;
    let r1XZ=vec2f(wXZ.x*0.7986-wXZ.y*0.6018,wXZ.x*0.6018+wXZ.y*0.7986);
    let r2XZ=vec2f(wXZ.x*0.4848+wXZ.y*0.8746,-wXZ.x*0.8746+wXZ.y*0.4848);
    let r1dx=vec2f(dXZdx.x*0.7986-dXZdx.y*0.6018,dXZdx.x*0.6018+dXZdx.y*0.7986);
    let r1dy=vec2f(dXZdy.x*0.7986-dXZdy.y*0.6018,dXZdy.x*0.6018+dXZdy.y*0.7986);
    let r2dx=vec2f(dXZdx.x*0.4848+dXZdx.y*0.8746,-dXZdx.x*0.8746+dXZdx.y*0.4848);
    let r2dy=vec2f(dXZdy.x*0.4848+dXZdy.y*0.8746,-dXZdy.x*0.8746+dXZdy.y*0.4848);
    let f0=textureSampleGrad(oceanFoamTex,waterLinSmp,r1XZ*0.145,r1dx*0.145,r1dy*0.145);
    let f1=textureSampleGrad(oceanFoamTex,waterLinSmp,wXZ*0.041+vec2f(0.37,0.61),dXZdx*0.041,dXZdy*0.041);
    let f2=textureSampleGrad(oceanFoamTex,waterLinSmp,r2XZ*0.43+vec2f(t*0.035,-t*0.028),r2dx*0.43,r2dy*0.43);
    let lace=f0.r*0.56+f1.r*0.44;
    let froth=f2.r*0.52+f2.g*0.48;
    let pat=mix(lace*0.64+froth*0.36,froth*0.58+f0.g*0.42,smoothstep(0.32,0.84,totalFoam));
    let billow=f0.g*0.62+f2.g*0.38;
    cover=sstep(0.98-totalFoam*0.86,1.26-totalFoam*0.86,pat)*sqrt(totalFoam);
    cover=max(cover,rockContact*sstep(0.24,0.64,pat)*0.85);
    cover*=select(1.0,smoothstep(0.0,0.05+cd*3e-4,vth),bd0>1e-6);
    if(cover>0.001){
      let fg=((f0.ba-vec2f(0.5))*0.65+(f2.ba-vec2f(0.5))*0.35)*8.0;
      let fN=safeNormalize(N-vec3f(fg.x,0.0,fg.y)*(0.06+0.12*totalFoam),N);
      let fAo=mix(0.55,1.0,smoothstep(0.15,0.75,billow));
      let solidF=smoothstep(0.25,0.88,totalFoam*(0.55+0.65*billow));
      let fAlb=mix(u_water.foamTint.rgb,vec3f(0.96,0.97,0.98),solidF*0.6);
      var fLit=u_frame.sunColorAmb.rgb*(max(u_frame.sunDirPower.w*0.26,0.22)*(0.18+0.82*clamp(dot(fN,sn)*0.8+0.2,0.0,1.0))*sv)*mix(fAo,1.0,0.4)+envAmb*(0.65*fAo);
      fLit+=sunLit*(sb2*sb2)*0.32*(1.0-solidF)*sv;
      wc=mix(wc,fAlb*fLit,clamp(cover*mix(0.82,1.0,solidF),0.0,0.96));
    }
  }
  // Seamless Physical Rayleigh/Mie Horizon Aerial Perspective out to 8 km (single fused sky evaluation!)
  if(u_frame.modeParams.x!=5u){
    let fogOn=G4_FOG&&u_frame.skyHorizon.w>1e-5;
    let hf=select(0.0,exp(-max(i.wp.y-u_frame.waterWind.x,0.0)*max(u_frame.groundFog.w,0.002)),fogOn);
    let cdE=select(cd,max(cd-u_frame.hazeParams0.x/max(dot(vd,safeNormalize(u_frame.camFwdFov.xyz,vd)),0.15),0.0),u_frame.hazeParams0.x>0.0);
    let fogF=select(0.0,clamp(1.0-exp(-cdE*u_frame.skyHorizon.w*(0.35+0.65*hf)),0.0,0.96),fogOn);
    let hLo=min(fp*0.16,360.0);let hHi=min(fp*0.85,3200.0);
    let hDist=smoothstep(hLo,max(hHi,hLo+200.0),cd);
    let hGraz=pow(smoothstep(0.085,0.0,max(vd.y,0.0)),2.1)*smoothstep(140.0,1600.0,cd)*0.88;
    let hFade=max(hDist,hGraz);
    let totFade=1.0-(1.0-fogF)*(1.0-hFade);
    if(totFade>0.001){
      let hDir=vec3f(vd.x,max(vd.y,0.006),vd.z);
      let skyH=select(evalSkyRadiance(hDir,u_frame,false),trEnv(hDir,0.0),u_frame.hdriParams.w>1.5);
      wc=mix(wc,skyH,totFade);
    }
  }
  let ssrW=clamp(F*(1.0-cover)*(1.0-smoothstep(0.08,0.42,alpha))*0.92,0.0,0.95);
  let outA=select(1.0,floor(0.35*15.0+0.5)*2.0+ssrW,u_frame.postParams.x>0.001);
  return vec4f(max(wc,vec3f(0.0)),outA);
}
// Legacy 6-wave Gerstner fallback (when oceanIfft is OFF — 100% compatible with non-iFFT water scenes!)
let wd=safeNormalize(vec3f(u_frame.waterWind.z,0.0,u_frame.waterWind.w),vec3f(0.85,0.0,0.52)).xz;let cN=capN(i.wp.xz,t,wd,1.0-smoothstep(35.0,240.0,cd)*0.78);
let N=safeNormalize(vec3f(i.wn.x+cN.x*0.55,i.wn.y*cN.y,i.wn.z+cN.z*0.55),vec3f(0.0,1.0,0.0));
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,vec3f(0.03,0.24,0.34),N,0.06,0.0,1.0,i.clip.z,i.pid,u_frame);}
let sd0=rzLin(i.clip.z,np,fp);let bd0=textureLoad(opqDep,clamp(vec2i(i.clip.xy),vec2i(0),mx),0);let bD=select(fp,rzLin(bd0,np,fp),bd0>1e-6);let rw=max(bD-sd0,0.0);
let ru=clamp(uv+N.xz*(clamp(rw*0.22,0.0,0.038)*(1.0-smoothstep(80.0,260.0,cd)*0.6)),vec2f(0.002),vec2f(0.998));
let rdz=textureLoad(opqDep,clamp(vec2i(ru*u_frame.viewport.xy),vec2i(0),mx),0);let rbd=select(fp,rzLin(rdz,np,fp),rdz>1e-6);let ok=rbd>=sd0-0.05;
let wdpt=select(rw,max(rbd-sd0,0.0),ok);var sb=textureSampleLevel(opqTex,linS,trOpqUv(select(uv,ru,ok)),0.0).rgb;
let sv=wSh(i.wp);
let cp=i.wp.xz+N.xz*0.4;let c1=abs(vn2(cp*1.35+vec2f(t*0.35,-t*0.25))*2.0-1.0);let c2=abs(vn2(cp*1.72+vec2f(-t*0.28,t*0.41)+vec2f(11.4,3.7))*2.0-1.0);
sb+=u_frame.sunColorAmb.rgb*(clamp(pow(1.0-min(c1,c2),4.0)*1.65,0.0,2.0)*exp(-wdpt*0.34)*smoothstep(0.02,0.28,wdpt)*max(sn.y,0.1)*sv*0.147*u_frame.sunDirPower.w);
let mt=materials[i.mid];let sa=select(vec3f(0.42,0.135,0.058),mt.absorptionSss.rgb,dot(mt.absorptionSss.rgb,mt.absorptionSss.rgb)>0.001);let tr=exp(-sa*min(wdpt,35.0));
var vc=mix(vec3f(0.022,0.175,0.205)*(0.35+0.65*max(sn.y,0.1)),vec3f(0.008,0.042,0.078)*max(u_frame.sunColorAmb.w*0.7+0.3,0.25),clamp(1.0-exp(-wdpt*0.22),0.0,1.0));
vc+=vec3f(0.04,0.36,0.34)*u_frame.sunColorAmb.rgb*(pow(max(dot(V,-sn+N*0.45),0.0),4.0)*clamp(i.cr*0.9,0.0,1.0)*0.85*sv);
let nv=max(dot(N,V),1e-4);let R=reflect(-V,N);let H=safeNormalize(V+sn,N);let nh=max(dot(N,H),0.0);let nl=max(dot(N,sn),0.0);
var sp=u_frame.sunColorAmb.rgb*((dGgx(nh,0.028)*vGgx(nv,nl,0.028)*0.06+dGgx(nh,0.14)*vGgx(nv,nl,0.14)*0.025)*nl*u_frame.sunDirPower.w*sv);
let tl=min(u_frame.modeParams.z,256u);
if(tl<=8u){for(var li=0u;li<tl;li++){sp+=wSpecLt(u_frame.lights[li],i.wp,N,V,0.085);}}
else{let cl=trCluster(clamp(uv,vec2f(0.0),vec2f(0.999999)),sd0,max(np,0.01),max(fp,max(np,0.01)+1.0));
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){sp+=wSpecLt(clusterLights[clusterIndices[cl.x+ci]],i.wp,N,V,0.085);}}
let envRefl=trEnv(vec3f(R.x,max(R.y,0.015),R.z),0.25);
let plRefl=calmPlanarRefl(uv,N,sd0,np,fp,mx);
let reflCol=mix(envRefl,plRefl.rgb,plRefl.a);
var wc=mix(sb*tr+vc*(vec3f(1.0)-tr),reflCol,fSch(nv,vec3f(0.02)).r)+sp;
let f1=fbm2(i.wp.xz*1.65+wd*(t*0.35));let fm=clamp(max(max(smoothstep(0.18,0.62,(1.0-smoothstep(0.02,0.92,wdpt))*(0.65+0.55*(sin(wdpt*9.5-t*2.8+f1*4.5)*0.5+0.5))*(0.55+0.65*f1)),(1.0-smoothstep(0.0,0.16,wdpt))*(0.6+0.4*vn2(i.wp.xz*4.8-wd*(t*0.6)))),smoothstep(0.74,1.15,i.cr+f1*0.35)*clamp((u_frame.waterWind.y-4.0)*0.08,0.0,0.65)),0.0,0.95);
wc=mix(wc,vec3f(0.92,0.95,0.98)*(u_frame.sunColorAmb.rgb*(max(nl,0.1)*u_frame.sunDirPower.w*0.24*sv)+mix(u_frame.skyHorizon.rgb,u_frame.skyZenith.rgb,0.4)*(0.45*max(u_frame.sunColorAmb.w,0.3))),fm);
wc=applyAerialFog(mix(sb,wc,clamp(max(smoothstep(0.0,0.06,rw),fm),0.0,1.0)),i.wp,u_frame);
if(u_frame.modeParams.x!=5u){let hLo=min(fp*0.42,1800.0);let hHi=min(fp*0.94,7600.0);let dH=smoothstep(hLo,max(hHi,hLo+200.0),cd);if(dH>0.001){wc=mix(wc,evalSkyRadiance(vd,u_frame,false),dH);}}
return vec4f(max(wc,vec3f(0.0)),1.0);}`;

const GLASS_CORE = `@group(2)@binding(0)var normalTex:texture_2d_array<f32>;@group(2)@binding(1)var extNormalTex:texture_2d_array<f32>;
struct GO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)at:vec4f,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32,@location(5)uv:vec2f,@location(6)vCol:vec4f,@location(7)uv1:vec2f,@location(8)@interpolate(flat)wScale:f32,@location(9)wt:vec4f};
fn fDiel(ci:f32,ir:f32)->f32{let c=clamp(ci,0.0,1.0);let g2=ir*ir-1.0+c*c;if(g2<=0.0){return 1.0;}let g=sqrt(g2);let a=(g-c)/(g+c);let b=(c*(g+c)-1.0)/max(c*(g-c)+1.0,1e-5);return clamp(0.5*a*a*(1.0+b*b),0.0,1.0);}
fn gCotF(N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f)->mat3x3f{let p2=cross(dy,N);let p1=cross(N,dx);let T=-(p2*ux.x+p1*uy.x);let B=p2*ux.y+p1*uy.y;let t2=dot(T,T);let b2=dot(B,B);return mat3x3f(select(vec3f(0.0),T*inverseSqrt(max(t2,1e-30)),t2>1e-30),select(vec3f(0.0),B*inverseSqrt(max(b2,1e-30)),b2>1e-30),N);}
fn gPerturbN(Ng:vec3f,wt:vec4f,tn:vec3f,hasN:bool,ns:f32,dx:vec3f,dy:vec3f,nGx:vec2f,nGy:vec2f,flip:f32)->vec3f{let Nf=Ng*flip;if(!hasN){return Nf;}var tbn:mat3x3f;if(dot(wt.xyz,wt.xyz)>0.25){let vT=safeNormalize(wt.xyz-Ng*dot(wt.xyz,Ng),vec3f(1.0,0.0,0.0))*flip;let vB=cross(Ng,vT)*select(1.0,-1.0,wt.w<0.0);tbn=mat3x3f(vT,vB,Nf);}else{tbn=gCotF(Nf,dx,dy,nGx,nGy);}return safeNormalize(tbn*vec3f(tn.xy*ns,max(tn.z,0.05)),Nf);}
struct GTex{c:vec3f,tr:f32,th:f32,rg:f32,n:vec3f,hasN:bool,nGx:vec2f,nGy:vec2f,ir:vec2f};
fn gLt(lt:PointLightGpu,N:vec3f,V:vec3f,nv:f32,a:f32,ir:f32,Fv:vec3f,wp:vec3f)->vec3f{if(lt.spotExtra.w<0.5){return vec3f(0.0);}
if(lt.spotExtra.w>1.5){let L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));let Hl=safeNormalize(V+L,N);let nll=max(dot(N,L),0.0);return lt.colorPower.rgb*(Fv*dGgx(max(dot(N,Hl),0.0),a)*vGgx(nv,nll,a)*nll*lt.colorPower.w);}
let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.5);if(d2>=rn*rn){return vec3f(0.0);}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+0.12);
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
let Hl=safeNormalize(V+L,N);let nll=max(dot(N,L),0.0);return lt.colorPower.rgb*(Fv*dGgx(max(dot(N,Hl),0.0),a)*vGgx(nv,nll,a)*nll*at);}
fn gEnv(N:vec3f,V:vec3f,rg:f32,ir:f32,Fv:vec3f,wp:vec3f,clip:vec4f)->vec3f{let nv=max(dot(N,V),1e-4);let R=reflect(-V,N);var rf=trEnv(R,rg*u_frame.hdriParams.z)*Fv;
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let H=safeNormalize(V+sn,N);let nl=max(dot(N,sn),0.0);let a=max(rg*rg,0.002);
rf+=u_frame.sunColorAmb.rgb*(Fv*dGgx(max(dot(N,H),0.0),a)*vGgx(nv,nl,a)*nl*u_frame.sunDirPower.w);
if(u_frame.modeParams.x==5u&&u_frame.hdriParams.w<=0.75){var bp=array<vec4f,3>(u_frame.studioBox0Pos,u_frame.studioBox1Pos,u_frame.studioBox2Pos);var bc=array<vec4f,3>(u_frame.studioBox0Col,u_frame.studioBox1Col,u_frame.studioBox2Col);
for(var i=0u;i<3u;i++){let L0=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let aw=clamp(bc[i].w,0.06,0.85);let c2r=dot(L0,R)*R-L0;let Lr=safeNormalize(L0+c2r*clamp(aw/max(length(c2r),1e-4),0.0,1.0),L0);let nlr=max(dot(N,Lr),0.0);
if(nlr>0.0){let Hb=safeNormalize(V+Lr,N);let sw=aw*0.45;let a1=min(sqrt(a*a+sw*sw),1.0);let fill=(sw*sw)/max(a1*a1,1e-5);rf+=bc[i].rgb*(Fv*dGgx(max(dot(N,Hb),0.0),a1)*(PI*a1*a1)*clamp(4.0*nv*nlr*vGgx(nv,nlr,a1),0.0,1.0)*fill*pw);}}}
let tl=min(u_frame.modeParams.z,256u);
if(tl<=8u){for(var li=0u;li<tl;li++){rf+=gLt(u_frame.lights[li],N,V,nv,a,ir,Fv,wp);}}
else{let cuv=clamp(clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));let zn=max(u_frame.camRightNear.w,0.01);let zf=max(u_frame.camUpFar.w,zn+1.0);let lz=rzLin(clip.z,zn,zf);
let cl=trCluster(cuv,lz,zn,zf);
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){rf+=gLt(clusterLights[clusterIndices[cl.x+ci]],N,V,nv,a,ir,Fv,wp);}}
return rf;}
fn gSampleTex(m:MaterialGpu,uv:vec2f,uv1:vec2f,d0:vec4f,d1:vec4f,mid:u32)->GTex{let li=i32(round(m.texMapping.x));if(li<0){return GTex(vec3f(1.0),1.0,-1.0,1.0,vec3f(0.0,0.0,1.0),false,d0.xy,d0.zw,vec2f(1.0));}let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;let us=max(m.texMapping.y,0.001);var gx0=matUvD(d0.xy,us,mid);var gy0=matUvD(d0.zw,us,mid);var tu=matUv(uv,us,mid,max(max(abs(gx0.x),abs(gx0.y)),max(abs(gy0.x),abs(gy0.y))));var tN=tu;var nGx=gx0;var nGy=gy0;var tM=tu;var mGx=gx0;var mGy=gy0;var tt=tu;var tGx=gx0;var tGy=gy0;var tTh=tu;var thGx=gx0;var thGy=gy0;
if(G4_KHR_EXT&&uvMask(mid)!=0u){gx0=matSlotUvD(slotPick(d0.xy,d1.xy,mid,0u),us,mid,0u);gy0=matSlotUvD(slotPick(d0.zw,d1.zw,mid,0u),us,mid,0u);tu=matSlotUv(slotPick(uv,uv1,mid,0u),us,mid,0u,max(max(abs(gx0.x),abs(gx0.y)),max(abs(gy0.x),abs(gy0.y))));nGx=matSlotUvD(slotPick(d0.xy,d1.xy,mid,1u),us,mid,1u);nGy=matSlotUvD(slotPick(d0.zw,d1.zw,mid,1u),us,mid,1u);tN=matSlotUv(slotPick(uv,uv1,mid,1u),us,mid,1u,max(max(abs(nGx.x),abs(nGx.y)),max(abs(nGy.x),abs(nGy.y))));mGx=matSlotUvD(slotPick(d0.xy,d1.xy,mid,2u),us,mid,2u);mGy=matSlotUvD(slotPick(d0.zw,d1.zw,mid,2u),us,mid,2u);tM=matSlotUv(slotPick(uv,uv1,mid,2u),us,mid,2u,max(max(abs(mGx.x),abs(mGx.y)),max(abs(mGy.x),abs(mGy.y))));tGx=matSlotUvD(slotPick(d0.xy,d1.xy,mid,5u),us,mid,5u);tGy=matSlotUvD(slotPick(d0.zw,d1.zw,mid,5u),us,mid,5u);tt=matSlotUv(slotPick(uv,uv1,mid,5u),us,mid,5u,max(max(abs(tGx.x),abs(tGx.y)),max(abs(tGy.x),abs(tGy.y))));thGx=matSlotUvD(slotPick(d0.xy,d1.xy,mid,7u),us,mid,5u);thGy=matSlotUvD(slotPick(d0.zw,d1.zw,mid,7u),us,mid,5u);tTh=matSlotUv(slotPick(uv,uv1,mid,7u),us,mid,5u,max(max(abs(thGx.x),abs(thGx.y)),max(abs(thGy.x),abs(thGy.y))));}
var ta=vec4f(1.0);var trm=1.0;var thm=-1.0;var rgm=1.0;var tn=vec3f(0.0,0.0,1.0);var irm=vec2f(1.0);let hasN=(mf&64u)==0u;let hasR=(mf&128u)==0u;let uExt=(mf&16u)!=0u;
if(uExt){ta=textureSampleGrad(extAlbedoTex,texSampler,tu,li,gx0,gy0);if(hasN){tn=recN(textureSampleGrad(extNormalTex,texSampler,tN,li,nGx,nGy).xy);}if(hasR){let o=textureSampleGrad(extOrmTex,texSampler,tM,li,mGx,mGy);rgm=select(mix(0.65,1.35,o.g),o.g,ex);}if((mf&32u)!=0u){trm=textureSampleGrad(extOrmTex,texSampler,tt,li,tGx,tGy).a;}if(G4_KHR_EXT&&(mf&2097152u)!=0u){thm=textureSampleGrad(extOrmTex,texSampler,tTh,li+1,thGx,thGy).a;}}
else{ta=textureSampleGrad(albedoTex,texSampler,tu,li,gx0,gy0);if(hasN){tn=recN(textureSampleGrad(normalTex,texSampler,tN,li,nGx,nGy).xy);}if(hasR){let o=textureSampleGrad(ormTex,texSampler,tM,li,mGx,mGy);rgm=select(mix(0.65,1.35,o.g),o.g,ex);}if((mf&32u)!=0u){trm=textureSampleGrad(ormTex,texSampler,tt,li,tGx,tGy).a;}if(G4_KHR_EXT&&(mf&2097152u)!=0u){thm=textureSampleGrad(ormTex,texSampler,tTh,li+1,thGx,thGy).a;}}
if(G4_KHR_EXT&&mid*16u+15u<arrayLength(&matExt)){let kf=u32(round(max(matExt[mid*16u+15u].x,0.0)));let irO=(kf>>2u)&3u;if(irO>0u&&u32(li)+irO<select(textureNumLayers(ormTex),textureNumLayers(extOrmTex),uExt)){let irS=select(0u,5u,(kf&512u)!=0u);let irT=select(12u,11u,(kf&64u)!=0u);let tIr=matSlotUv(slotPick(uv,uv1,mid,irT),us,mid,irS,0.0);var o0:vec4f;if(uExt){o0=textureSampleLevel(extOrmTex,texSampler,tIr,u32(li)+irO,0.0);}else{o0=textureSampleLevel(ormTex,texSampler,tIr,u32(li)+irO,0.0);}var irG=o0.g;if((kf&192u)==192u){let um=uvMask(mid);if(((um>>11u)&1u)!=((um>>12u)&1u)){let tIr2=matSlotUv(slotPick(uv,uv1,mid,12u),us,mid,irS,0.0);if(uExt){irG=textureSampleLevel(extOrmTex,texSampler,tIr2,u32(li)+irO,0.0).g;}else{irG=textureSampleLevel(ormTex,texSampler,tIr2,u32(li)+irO,0.0).g;}}}irm=vec2f(select(1.0,o0.r,(kf&64u)!=0u),select(1.0,irG,(kf&128u)!=0u));}}
return GTex(ta.rgb,trm,thm,rgm,tn,hasN,nGx,nGy,irm);}
fn gFresnel(m:MaterialGpu,mid:u32,nv:f32,ir:f32,irM:vec2f)->vec3f{var Fv=vec3f(fDiel(nv,ir));let f0s=(ir-1.0)/(ir+1.0);var f0v=vec3f(f0s*f0s);if(G4_KHR_EXT&&mid*16u+15u<arrayLength(&matExt)){let eB=mid*16u;let sp=matExt[eB+14u];let spF=clamp(sp.w,0.0,1.0);let sc=max(sp.rgb,vec3f(0.0));f0v=min(f0v*sc,vec3f(1.0))*spF;if(spF<0.9999||any(abs(sc-vec3f(1.0))>vec3f(1e-4))){let x=clamp(1.0-nv,0.0,1.0);let x2=x*x;Fv=f0v+(vec3f(spF)-f0v)*(x2*x2*x);}let ie=matExt[eB+13u];let irK=ie.x*irM.x;if(irK>0.001){Fv=mix(Fv,evalIrid(1.0,ie.y,nv,mix(ie.z,ie.w,irM.y),f0v),irK);}}return Fv;}
fn gDepOk(u:vec2f,sd0:f32,np:f32,fp:f32,mx:vec2i)->bool{let dz=textureLoad(opqDep,clamp(vec2i(u*u_frame.viewport.xy),vec2i(0),mx),0);return select(fp,rzLin(dz,np,fp),dz>1e-6)>=sd0+0.005;}
@fragment fn fs_glass_back(i:GO)->@location(0)vec4f{let dx=dpdx(i.wp);let dy=dpdy(i.wp);let d0=vec4f(dpdx(i.uv),dpdy(i.uv));var d1=d0;if(G4_KHR_EXT){d1=vec4f(dpdx(i.uv1),dpdy(i.uv1));}if(u_frame.modeParams.y!=0u){discard;return vec4f(0.0);}let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.uv1,d0,d1,i.mid);let tr=clamp(m.optics.x*txS.tr,0.0,1.0);if(tr<0.01){discard;return vec4f(0.0);}let bc=m.baseColorRough.rgb*txS.c*i.vCol.rgb;let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));let Ng=safeNormalize(i.wn,vec3f(0.0,1.0,0.0));let N=gPerturbN(Ng,i.wt,txS.n,txS.hasN,m.texMapping.w,dx,dy,txS.nGx,txS.nGy,-1.0);let nv=max(dot(N,V),1e-4);let ir=max(m.metalClearcoat.w,1.05);let rg=clamp(m.baseColorRough.w*txS.rg,0.02,0.65);let thM=select(max(i.at.w,0.25),txS.th,txS.th>=0.0);let Fv=gFresnel(m,i.mid,nv,ir,txS.ir);return vec4f(trEnv(reflect(-V,N),rg*u_frame.hdriParams.z)*(Fv*0.22*tr)*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*max(m.optics.y*max(i.wScale,1e-4)*thM,0.005))*bc,1.0);}
@fragment fn fs_glass_front(i:GO)->@location(0)vec4f{let dx=dpdx(i.wp);let dy=dpdy(i.wp);let d0=vec4f(dpdx(i.uv),dpdy(i.uv));var d1=d0;if(G4_KHR_EXT){d1=vec4f(dpdx(i.uv1),dpdy(i.uv1));}let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.uv1,d0,d1,i.mid);let bc=m.baseColorRough.rgb*txS.c*i.vCol.rgb;let Ng=safeNormalize(i.wn,vec3f(0.0,1.0,0.0));let N=gPerturbN(Ng,i.wt,txS.n,txS.hasN,m.texMapping.w,dx,dy,txS.nGx,txS.nGy,1.0);let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));let rgRaw=clamp(m.baseColorRough.w*txS.rg,0.0,1.0);
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,bc,N,rgRaw,i.at.x,i.at.y,i.clip.z,i.pid,u_frame);}
let ir=max(m.metalClearcoat.w,1.05);let rg=clamp(rgRaw,0.02,0.85);let tr=clamp(m.optics.x*txS.tr,0.0,1.0);let thM=select(max(i.at.w,0.25),txS.th,txS.th>=0.0);let th=max(m.optics.y*max(i.wScale,1e-4)*thM,0.004);let dp=clamp(m.optics.z,0.0,0.18);
let nv=max(dot(N,V),1e-4);let Fv=gFresnel(m,i.mid,nv,ir,txS.ir);let uv=i.clip.xy*u_frame.viewport.zw;
let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;let sd0=rzLin(i.clip.z,np,fp);let mx=vec2i(u_frame.viewport.xy)-vec2i(1);
let distAtten=clamp(3.0/max(sd0,0.5),0.12,1.0);
let boRaw=vec2f(dot(N,safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0))),-dot(N,safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0))))*((ir-1.0)*clamp(th*0.35+0.025,0.01,0.12)*(1.0-nv*0.55)*distAtten);
let maxLod=max(f32(textureNumLevels(opqTex))-1.0,0.0);
let thScale=clamp(0.72+0.65*sqrt(clamp(th,0.0,2.0)),0.72,1.45);
let blurLod=clamp(rgRaw*thScale*maxLod,0.0,maxLod);
// Guard refracted ray (1/3, 2/3, 1.0) strictly behind glass (sd0+0.005); skip extra depth/chroma taps on sub-pixel offsets.
let boPx=abs(boRaw)*u_frame.viewport.xy;let hasBo=boPx.x>=0.75||boPx.y>=0.75;
var okG=false;var ruG=uv;
if(hasBo){ruG=clamp(uv-boRaw,vec2f(0.002),vec2f(0.998));okG=gDepOk(ruG,sd0,np,fp,mx)&&gDepOk(clamp(uv-boRaw*0.67,vec2f(0.002),vec2f(0.998)),sd0,np,fp,mx)&&gDepOk(clamp(uv-boRaw*0.33,vec2f(0.002),vec2f(0.998)),sd0,np,fp,mx);}
var bg:vec3f;
if(okG&&dp>0.001){
  let ruR=clamp(uv-boRaw*(1.0-dp*1.4),vec2f(0.002),vec2f(0.998));let ruB=clamp(uv-boRaw*(1.0+dp*1.4),vec2f(0.002),vec2f(0.998));
  let okR=gDepOk(ruR,sd0,np,fp,mx);let okB=gDepOk(ruB,sd0,np,fp,mx);
  bg=vec3f(textureSampleLevel(opqTex,linS,trOpqUv(select(uv,ruR,okR)),blurLod).r,textureSampleLevel(opqTex,linS,trOpqUv(ruG),blurLod).g,textureSampleLevel(opqTex,linS,trOpqUv(select(uv,ruB,okB)),blurLod).b);
}else{bg=textureSampleLevel(opqTex,linS,trOpqUv(select(uv,ruG,okG)),blurLod).rgb;}
let ct=sqrt(max(1.0-(1.0-nv*nv)/(ir*ir),0.02));let tx=bg*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*(th/max(ct,0.15)))*mix(vec3f(1.0),bc,0.55)*((vec3f(1.0)-Fv)*tr);
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let opDiff=bc*INV_PI*(max(dot(N,sn),0.0)*u_frame.sunColorAmb.rgb*u_frame.sunDirPower.w+vec3f(max(u_frame.sunColorAmb.w,0.15)*0.8))*((vec3f(1.0)-Fv)*(1.0-tr));
return vec4f(max(applyAerialFog(tx+opDiff+gEnv(N,V,rg,ir,Fv,i.wp,i.clip)+m.emissiveStrength.rgb*m.emissiveStrength.w,i.wp,u_frame),vec3f(0.0)),0.0);}`;

export const GLASS_WGSL = `${TRANS_HDR}${V_COL}${GLASS_CORE}
@vertex fn vs_glass(v:VertexInCol,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];if((n.ids.z&1u)==0u){return GO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.attr,0u,0u,v.uv,v.vCol,v.uv1,1.0,vec4f(0.0));}let wp=xPos(n,v.position);let ws=(length(vec3f(n.m0.x,n.m1.x,n.m2.x))+length(vec3f(n.m0.y,n.m1.y,n.m2.y))+length(vec3f(n.m0.z,n.m1.z,n.m2.z)))*(1.0/3.0);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.attr,n.ids.y,n.ids.w,v.uv,v.vCol,v.uv1,ws,xTan(n,v.tangent));}`;

export const GLASS_SKINNED_WGSL = `${TRANS_BGL}${SKIN_G1}${SKIN_H}${GLASS_CORE}
@vertex fn vs_glass_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];if((n.ids.z&1u)==0u){return GO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.attr,0u,0u,v.uv,v.vCol,v.uv1,1.0,vec4f(0.0));}let sg=evSk(v,vi);let wp=xPos(n,sg.pos);let ws=(length(vec3f(n.m0.x,n.m1.x,n.m2.x))+length(vec3f(n.m0.y,n.m1.y,n.m2.y))+length(vec3f(n.m0.z,n.m1.z,n.m2.z)))*(1.0/3.0);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.attr,n.ids.y,n.ids.w,v.uv,v.vCol,v.uv1,ws,xTan(n,sg.tan));}`;

// True Weighted Blended Order-Independent Transparency (McGuire & Bavoil 2013) — 100% WebGPU 1.0 legal!
// MRT: @location(0) accum rgba16float (ONE, ONE) + @location(1) revealage r8unorm fragment RENDER_ATTACHMENT (ZERO, ONE_MINUS_SRC_COLOR).
const WBOIT_FS_TAIL = `
struct WboitOut{@location(0)accum:vec4f,@location(1)reveal:vec4f};
@fragment fn fs_wboit_accum(i:MeshVsOut,@builtin(front_facing)ff:bool)->WboitOut{
  let r=evalPbrCore(i,ff,true,false);let a=clamp(r.a,0.0,1.0);
  if(a<=0.002){discard;}
  let lz=rzLin(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);
  let w=clamp(pow(a,1.2)*max(1e-2,min(512.0,0.03/(1e-5+pow(lz/200.0,4.0)))),1e-2,512.0);
  return WboitOut(vec4f(r.rgb*a,a)*w,vec4f(a));
}`;
export const WBOIT_ACCUM_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_I}${PBR_FS}${PBR_M_VS}${WBOIT_FS_TAIL}`;
export const WBOIT_SKINNED_WGSL = `${PBR_MESH_SKINNED_WGSL}${WBOIT_FS_TAIL}`;

export const WBOIT_RESOLVE_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var accumTex:texture_2d<f32>;@group(0)@binding(2)var revealTex:texture_2d<f32>;${POST_VS}
@fragment fn fs_wboit_resolve(i:PostOut)->@location(0)vec4f{
  let fp=vec2i(i.clip.xy);let rev=textureLoad(revealTex,fp,0).r;
  if(rev>=0.9999){discard;}
  let ac=textureLoad(accumTex,fp,0);
  let avg=ac.rgb/max(ac.a,1e-4);
  return vec4f(avg,clamp(1.0-rev,0.0,1.0));
}`;

// Transparent shadow-catcher material (G7): evaluates directional sun + local shadows and outputs premultiplied alpha.
export const SHADOW_CATCHER_WGSL = `${PBR_SHADING_INCLUDE_WGSL}${MESH_VSOUT}${G1_I}${PBR_M_VS}
fn scLocVis(lt:PointLightGpu,wp:vec3f,N:vec3f)->f32{
  if(lt.spotExtra.w<0.5||lt.spotExtra.w>1.5||abs(lt.spotExtra.z)<0.5){return 1.0;}
  let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.25);
  if(d2>=rn*rn){return 1.0;}
  let L=tl*inverseSqrt(max(d2,1e-4));
  if(dot(N,L)<=0.0){return 1.0;}
  let rr=d2/(rn*rn);let wn=max(1.0-rr*rr,0.0);
  var w=wn*wn;
  if(lt.dirCos.w>-1.5){w*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
  if(w<=1e-4){return 1.0;}
  return mix(1.0,evLocSh(wp,N,lt.spotExtra.z,lt.posRange.xyz),clamp(w,0.0,1.0));
}
@fragment fn fs_shadow_catcher(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{
  let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);
  let m=materials[i.materialId];
  let xF=u32(round(max(m.windFlags.z,0.0)));
  let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));
  let N=select(Ng0,-Ng0,!ff&&(xF&1u)!=0u);
  let mf=u32(round(max(m.windFlags.w,0.0)));
  let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u)*i.vCol.a;
  let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
  var shadowVis=1.0;
  if(dot(N,sd)>0.0){shadowVis=evSh(i.worldPos,N,i.clip.xy,dx,dy);}
  if(G4_LAMP_SHADOWS&&G4_LAMPS){
    let tl=min(u_frame.modeParams.z,256u);
    if(!G4_MANY_LAMPS||tl<=8u){
      for(var li=0u;li<tl;li++){shadowVis=min(shadowVis,scLocVis(u_frame.lights[li],i.worldPos,N));}
    }else{
      let uv=clamp(i.clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));
      let zn=max(u_frame.camRightNear.w,0.01);let zf=max(u_frame.camUpFar.w,zn+1.0);
      let lz=rzLin(i.clip.z,zn,zf);let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
      let zBiasRaw=bitcast<f32>(m0.x);let zFarRaw=bitcast<f32>(m0.y);let useM=zFarRaw>zBiasRaw&&zBiasRaw>=0.005;
      let zBias=select(zn,zBiasRaw,useM);let zFar=select(zf,zFarRaw,useM);
      let zScale=select(31.0/log(max(zFar/max(zBias,0.01),1.001)),bitcast<f32>(m1.x),useM);
      if(!useM||m1.y!=0u||lz<=zFar){
        let cz=select(min(1u+u32(max(log(max(lz/max(zBias,0.01),1.0))*zScale,0.0)),31u),0u,lz<zBias);
        let cl=clusterGrid[min(u32(uv.x*16.0),15u)+min(u32(uv.y*9.0),8u)*16u+cz*144u];
        let cn=min(cl.y,64u);
        for(var ci=0u;ci<cn;ci++){shadowVis=min(shadowVis,scLocVis(clusterLights[clusterIndices[cl.x+ci]],i.worldPos,N));}
      }
    }
  }
  let a=clamp(op*(1.0-clamp(shadowVis,0.0,1.0)),0.0,1.0);
  if(G4_VIEWS&&u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,vec3f(1.0-a),N,1.0,i.attr.x,shadowVis,i.clip.z,i.pickId,u_frame);}
  if(a<=0.001){discard;}
  return vec4f(0.0,0.0,0.0,a);
}`;
