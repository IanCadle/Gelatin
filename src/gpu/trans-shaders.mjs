// @gelatin/engine/gpu/trans-shaders — Lazy-loaded Indoor-Probed Water, Calm Planar Reflection, Glass & True WBOIT Shaders
import { G0_F, G0_FM, COMMON_WGSL, MAT_UV_WGSL, G1_I, V_COL, POST_VS, PBR_GROUP0_BINDINGS_WGSL, PBR_FS, PBR_M_VS } from './shaders-core.mjs';
import { SKIN_G1, SKIN_H } from './extra-shaders.mjs';

const TRANS_BGL = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var opqTex:texture_2d<f32>;@group(0)@binding(3)var opqDep:texture_depth_2d;@group(0)@binding(4)var linS:sampler;@group(0)@binding(5)var shadowMap:texture_depth_2d_array;@group(0)@binding(6)var shadowSampler:sampler_comparison;@group(0)@binding(7)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(8)var hdriSampler:sampler;@group(0)@binding(9)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(10)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(11)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(12)var albedoTex:texture_2d_array<f32>;@group(0)@binding(13)var ormTex:texture_2d_array<f32>;@group(0)@binding(14)var texSampler:sampler;@group(0)@binding(15)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;@group(0)@binding(18)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(19)var localShadowMap:texture_depth_2d_array;
// Indoor-probed environment reflection: samples bound local parallax probe / HDRI / baked sky cubemap before analytic fallback.
fn trEnv(d:vec3f,lod:f32)->vec3f{if(u_frame.hdriParams.w>0.25){return textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(d,u_frame.hdriParams.y),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}return evalSkyRadiance(d,u_frame,false);}
// Calm still-water planar reflection sampling screen-space mirror with floor-depth masking to avoid bleeding below water floor.
fn calmPlanarRefl(uv:vec2f,N:vec3f,sd0:f32,np:f32,fp:f32,mx:vec2i)->vec4f{
  let calm=1.0-smoothstep(1.5,5.5,u_frame.waterWind.y);if(calm<=0.01){return vec4f(0.0);}
  let ruv=vec2f(uv.x+N.x*0.035,clamp(1.0-uv.y+N.z*0.035,0.004,0.996));
  if(ruv.x<=0.004||ruv.x>=0.996){return vec4f(0.0);}
  let rd=textureLoad(opqDep,clamp(vec2i(ruv*u_frame.viewport.xy),vec2i(0),mx),0);
  let rz=select(fp,rzLin(rd,np,fp),rd>1e-6);
  let floorMask=smoothstep(sd0*0.85,sd0*1.05,rz);
  let edge=smoothstep(0.0,0.1,min(min(ruv.x,1.0-ruv.x),min(ruv.y,1.0-ruv.y)));
  return vec4f(textureSampleLevel(opqTex,linS,ruv,0.0).rgb,calm*edge*floorMask*0.75);
}
${MAT_UV_WGSL}`;
const TRANS_HDR = `${TRANS_BGL}${G1_I}`;

export const WATER_WGSL = `${TRANS_HDR}struct WO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)cr:f32,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32};
var<private>WX=array<f32,6>(0.86,0.34,-0.58,0.96,-0.25,0.707);var<private>WZ=array<f32,6>(0.51,0.94,0.815,-0.28,-0.968,-0.707);
var<private>WA=array<f32,6>(0.22,0.14,0.09,0.055,0.032,0.018);var<private>WL=array<f32,6>(26.0,15.5,9.2,5.4,3.1,1.85);
var<private>WT=array<f32,6>(0.36,0.32,0.26,0.22,0.18,0.14);var<private>WS=array<f32,6>(1.0,1.08,1.15,1.22,1.3,1.4);
@vertex fn vs_water(v:VertexIn,@builtin(instance_index)ii:u32)->WO{let n=instances[ii];if((n.ids.z&1u)==0u){return WO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),0.0,0u,0u);}let wp=xPos(n,v.position);
let ws=clamp(u_frame.waterWind.y/8.0,0.15,2.2);let aS=pow(ws,0.85)*(1.0-smoothstep(140.0,420.0,length(wp.xz-u_frame.camPosTime.xz))*0.72);let ss=0.7+0.3*ws;
var dp=vec3f(0.0);var hx=0.0;var hz=0.0;var cr=0.0;
for(var i=0u;i<6u;i++){let dx=WX[i];let dz=WZ[i];let k=TWO_PI/WL[i];let a=WA[i]*aS;let ph=k*(dx*wp.x+dz*wp.z)-sqrt(9.81*k)*WS[i]*ss*u_frame.camPosTime.w;let s=sin(ph);let c=cos(ph);dp+=vec3f(WT[i]*a*dx*c,a*s,WT[i]*a*dz*c);hx+=k*a*dx*c;hz+=k*a*dz*c;cr+=max(s,0.0)*WT[i];}
let fp=wp+dp;return WO(u_frame.viewProj*vec4f(fp,1.0),fp,safeNormalize(vec3f(-hx,1.0,-hz),vec3f(0.0,1.0,0.0)),cr,n.ids.y,n.ids.w);}
fn capN(p:vec2f,t:f32,wd:vec2f,fd:f32)->vec3f{let e=0.06;let p1=p*0.65+wd*(t*0.42);let p2=p*1.45-vec2f(-wd.y,wd.x)*(t*0.68)+vec2f(7.3,11.1);let p3=p*3.2+wd*(t*1.05)+vec2f(-4.2,19.7);
let h0=vn2(p1)*0.5+vn2(p2)*0.32+vn2(p3)*0.18;let hx=vn2(p1+vec2f(e,0.0))*0.5+vn2(p2+vec2f(e*2.2,0.0))*0.32+vn2(p3+vec2f(e*4.5,0.0))*0.18;let hz=vn2(p1+vec2f(0.0,e))*0.5+vn2(p2+vec2f(0.0,e*2.2))*0.32+vn2(p3+vec2f(0.0,e*4.5))*0.18;
let s=0.48*fd/e;return safeNormalize(vec3f(-(hx-h0)*s,1.0,-(hz-h0)*s),vec3f(0.0,1.0,0.0));}
fn wSh(wp:vec3f)->f32{let p=vec4f(wp+vec3f(0.0,0.08,0.0),1.0);let c0=u_frame.shadowViewProj0*p;let s0=c0.xyz/max(c0.w,1e-6);let u0=vec2f(s0.x*0.5+0.5,0.5-s0.y*0.5);
if(u0.x>0.01&&u0.x<0.99&&u0.y>0.01&&u0.y<0.99&&s0.z>0.0&&s0.z<1.0){return mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,u0,0,clamp(s0.z-0.001,0.0,1.0)),u_frame.shadowParams.w);}
let c1=u_frame.shadowViewProj1*p;let s1=c1.xyz/max(c1.w,1e-6);let u1=vec2f(s1.x*0.5+0.5,0.5-s1.y*0.5);let i1=u1.x>0.005&&u1.x<0.995&&u1.y>0.005&&u1.y<0.995&&s1.z>0.0&&s1.z<1.0;
return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u1,vec2f(0.001),vec2f(0.999)),1,clamp(s1.z-0.0012,0.0,1.0)),u_frame.shadowParams.w),i1);}
fn wSpecLt(lt:PointLightGpu,wp:vec3f,N:vec3f,V:vec3f)->vec3f{if(lt.spotExtra.w<0.5){return vec3f(0.0);}
if(lt.spotExtra.w>1.5){let L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));return lt.colorPower.rgb*(dGgx(max(dot(N,safeNormalize(V+L,N)),0.0),0.085)*0.045*max(dot(N,L),0.0)*lt.colorPower.w);}
let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,1.0);if(d2>=rn*rn){return vec3f(0.0);}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+0.4);
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
return lt.colorPower.rgb*(dGgx(max(dot(N,safeNormalize(V+L,N)),0.0),0.085)*0.045*max(dot(N,L),0.0)*at);}
@fragment fn fs_water(i:WO)->@location(0)vec4f{let t=u_frame.camPosTime.w;let tf=i.wp-u_frame.camPosTime.xyz;let cd=length(tf);let vd=tf/max(cd,1e-4);let V=-vd;
let wd=safeNormalize(vec3f(u_frame.waterWind.z,0.0,u_frame.waterWind.w),vec3f(0.85,0.0,0.52)).xz;let cN=capN(i.wp.xz,t,wd,1.0-smoothstep(35.0,240.0,cd)*0.78);
let N=safeNormalize(vec3f(i.wn.x+cN.x*0.55,i.wn.y*cN.y,i.wn.z+cN.z*0.55),vec3f(0.0,1.0,0.0));
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,vec3f(0.03,0.24,0.34),N,0.06,0.0,1.0,i.clip.z,i.pid,u_frame);}
let uv=i.clip.xy*u_frame.viewport.zw;let mx=vec2i(u_frame.viewport.xy)-vec2i(1);let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;
let sd0=rzLin(i.clip.z,np,fp);let bd0=textureLoad(opqDep,clamp(vec2i(i.clip.xy),vec2i(0),mx),0);let bD=select(fp,rzLin(bd0,np,fp),bd0>1e-6);let rw=max(bD-sd0,0.0);
let ru=clamp(uv+N.xz*(clamp(rw*0.22,0.0,0.038)*(1.0-smoothstep(80.0,260.0,cd)*0.6)),vec2f(0.002),vec2f(0.998));
let rdz=textureLoad(opqDep,clamp(vec2i(ru*u_frame.viewport.xy),vec2i(0),mx),0);let rbd=select(fp,rzLin(rdz,np,fp),rdz>1e-6);let ok=rbd>=sd0-0.05;
let wdpt=select(rw,max(rbd-sd0,0.0),ok);var sb=textureSampleLevel(opqTex,linS,select(uv,ru,ok),0.0).rgb;
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let sv=wSh(i.wp);
let cp=i.wp.xz+N.xz*0.4;let c1=abs(vn2(cp*1.35+vec2f(t*0.35,-t*0.25))*2.0-1.0);let c2=abs(vn2(cp*1.72+vec2f(-t*0.28,t*0.41)+vec2f(11.4,3.7))*2.0-1.0);
sb+=u_frame.sunColorAmb.rgb*(clamp(pow(1.0-min(c1,c2),4.0)*1.65,0.0,2.0)*exp(-wdpt*0.34)*smoothstep(0.02,0.28,wdpt)*max(sn.y,0.1)*sv*0.147*u_frame.sunDirPower.w);
let mt=materials[i.mid];let sa=select(vec3f(0.42,0.135,0.058),mt.absorptionSss.rgb,dot(mt.absorptionSss.rgb,mt.absorptionSss.rgb)>0.001);let tr=exp(-sa*min(wdpt,35.0));
var vc=mix(vec3f(0.022,0.175,0.205)*(0.35+0.65*max(sn.y,0.1)),vec3f(0.008,0.042,0.078)*max(u_frame.sunColorAmb.w*0.7+0.3,0.25),clamp(1.0-exp(-wdpt*0.22),0.0,1.0));
vc+=vec3f(0.04,0.36,0.34)*u_frame.sunColorAmb.rgb*(pow(max(dot(V,-sn+N*0.45),0.0),4.0)*clamp(i.cr*0.9,0.0,1.0)*0.85*sv);
let nv=max(dot(N,V),1e-4);let R=reflect(-V,N);let H=safeNormalize(V+sn,N);let nh=max(dot(N,H),0.0);let nl=max(dot(N,sn),0.0);
var sp=u_frame.sunColorAmb.rgb*((dGgx(nh,0.028)*vGgx(nv,nl,0.028)*0.06+dGgx(nh,0.14)*vGgx(nv,nl,0.14)*0.025)*nl*u_frame.sunDirPower.w*sv);
let tl=min(u_frame.modeParams.z,256u);
if(tl<=8u){for(var li=0u;li<tl;li++){sp+=wSpecLt(u_frame.lights[li],i.wp,N,V);}}
else{let cuv=clamp(uv,vec2f(0.0),vec2f(0.999999));let zn=max(np,0.01);let zf=max(fp,zn+1.0);let cl=clusterGrid[min(u32(cuv.x*16.0),15u)+min(u32(cuv.y*9.0),8u)*16u+min(u32(max(log(max(sd0,zn)/zn)/log(zf/zn)*16.0,0.0)),15u)*144u];
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){sp+=wSpecLt(clusterLights[clusterIndices[cl.x+ci]],i.wp,N,V);}}
let envRefl=trEnv(vec3f(R.x,max(R.y,0.015),R.z),0.25);
let plRefl=calmPlanarRefl(uv,N,sd0,np,fp,mx);
let reflCol=mix(envRefl,plRefl.rgb,plRefl.a);
var wc=mix(sb*tr+vc*(vec3f(1.0)-tr),reflCol,fSch(nv,vec3f(0.02)).r)+sp;
let f1=fbm2(i.wp.xz*1.65+wd*(t*0.35));let fm=clamp(max(max(smoothstep(0.18,0.62,(1.0-smoothstep(0.02,0.92,wdpt))*(0.65+0.55*(sin(wdpt*9.5-t*2.8+f1*4.5)*0.5+0.5))*(0.55+0.65*f1)),(1.0-smoothstep(0.0,0.16,wdpt))*(0.6+0.4*vn2(i.wp.xz*4.8-wd*(t*0.6)))),smoothstep(0.74,1.15,i.cr+f1*0.35)*clamp((u_frame.waterWind.y-4.0)*0.08,0.0,0.65)),0.0,0.95);
wc=mix(wc,vec3f(0.92,0.95,0.98)*(u_frame.sunColorAmb.rgb*(max(nl,0.1)*u_frame.sunDirPower.w*0.24*sv)+mix(u_frame.skyHorizon.rgb,u_frame.skyZenith.rgb,0.4)*(0.45*max(u_frame.sunColorAmb.w,0.3))),fm);
wc=applyAerialFog(mix(sb,wc,clamp(max(smoothstep(0.0,0.06,rw),fm),0.0,1.0)),i.wp,u_frame);
if(u_frame.modeParams.x!=5u){let dH=smoothstep(min(fp*0.11,54.0),min(fp*0.3,118.0),cd);wc=mix(wc,evalSkyRadiance(vd,u_frame,false),clamp(max(dH*dH,(1.0-smoothstep(0.0,0.09,abs(vd.y)))*smoothstep(38.0,96.0,cd)),0.0,1.0));}
return vec4f(max(wc,vec3f(0.0)),1.0);}`;

const GLASS_CORE = `struct GO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)at:vec4f,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32,@location(5)uv:vec2f,@location(6)vCol:vec4f,@location(7)uv1:vec2f};
fn gLt(lt:PointLightGpu,N:vec3f,V:vec3f,nv:f32,a:f32,ir:f32,wp:vec3f)->vec3f{if(lt.spotExtra.w<0.5){return vec3f(0.0);}
if(lt.spotExtra.w>1.5){let L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));let Hl=safeNormalize(V+L,N);let nll=max(dot(N,L),0.0);return lt.colorPower.rgb*(fDiel(max(dot(V,Hl),0.0),ir)*dGgx(max(dot(N,Hl),0.0),a)*vGgx(nv,nll,a)*nll*lt.colorPower.w);}
let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.5);if(d2>=rn*rn){return vec3f(0.0);}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+0.12);
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
let Hl=safeNormalize(V+L,N);let nll=max(dot(N,L),0.0);return lt.colorPower.rgb*(fDiel(max(dot(V,Hl),0.0),ir)*dGgx(max(dot(N,Hl),0.0),a)*vGgx(nv,nll,a)*nll*at);}
fn gEnv(N:vec3f,V:vec3f,rg:f32,ir:f32,wp:vec3f,clip:vec4f)->vec3f{let nv=max(dot(N,V),1e-4);let R=reflect(-V,N);var rf=trEnv(R,rg*u_frame.hdriParams.z)*fDiel(nv,ir);
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let H=safeNormalize(V+sn,N);let nl=max(dot(N,sn),0.0);let a=max(rg*rg,0.002);
rf+=u_frame.sunColorAmb.rgb*(fDiel(max(dot(V,H),0.0),ir)*dGgx(max(dot(N,H),0.0),a)*vGgx(nv,nl,a)*nl*u_frame.sunDirPower.w);
if(u_frame.modeParams.x==5u){var bp=array<vec4f,3>(u_frame.studioBox0Pos,u_frame.studioBox1Pos,u_frame.studioBox2Pos);var bc=array<vec4f,3>(u_frame.studioBox0Col,u_frame.studioBox1Col,u_frame.studioBox2Col);
for(var i=0u;i<3u;i++){let L0=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let aw=clamp(bc[i].w,0.06,0.85);let c2r=dot(L0,R)*R-L0;let Lr=safeNormalize(L0+c2r*clamp(aw/max(length(c2r),1e-4),0.0,1.0),L0);let nlr=max(dot(N,Lr),0.0);
if(nlr>0.0){let Hb=safeNormalize(V+Lr,N);let a1=max(rg*rg+aw*0.14,0.003);rf+=bc[i].rgb*(fDiel(max(dot(V,Hb),0.0),ir)*dGgx(max(dot(N,Hb),0.0),a1)*vGgx(nv,nlr,a1)*nlr*pw*0.9);}}}
let tl=min(u_frame.modeParams.z,256u);
if(tl<=8u){for(var li=0u;li<tl;li++){rf+=gLt(u_frame.lights[li],N,V,nv,a,ir,wp);}}
else{let cuv=clamp(clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));let zn=max(u_frame.camRightNear.w,0.01);let zf=max(u_frame.camUpFar.w,zn+1.0);let lz=rzLin(clip.z,zn,zf);
let cl=clusterGrid[min(u32(cuv.x*16.0),15u)+min(u32(cuv.y*9.0),8u)*16u+min(u32(max(log(max(lz,zn)/zn)/log(zf/zn)*16.0,0.0)),15u)*144u];
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){rf+=gLt(clusterLights[clusterIndices[cl.x+ci]],N,V,nv,a,ir,wp);}}
return rf;}
fn gSampleTex(m:MaterialGpu,uv:vec2f,uv1:vec2f,mid:u32)->vec4f{let li=i32(round(m.texMapping.x));if(li<0){return vec4f(1.0);}let mf=u32(round(max(m.windFlags.w,0.0)));let us=max(m.texMapping.y,0.001);let tu=matUv(slotPick(uv,uv1,mid,0u),us,mid,0.0);let tt=matUv(slotPick(uv,uv1,mid,5u),us,mid,0.0);var ta=vec4f(1.0);var trm=1.0;
if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,tu,li,0.0);if((mf&32u)!=0u){trm=textureSampleLevel(extOrmTex,texSampler,tt,li,0.0).a;}}
else{ta=textureSampleLevel(albedoTex,texSampler,tu,li,0.0);if((mf&32u)!=0u){trm=textureSampleLevel(ormTex,texSampler,tt,li,0.0).a;}}
return vec4f(ta.rgb,trm);}
@fragment fn fs_glass_back(i:GO)->@location(0)vec4f{if(u_frame.modeParams.y!=0u){discard;return vec4f(0.0);}let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.uv1,i.mid);let tr=clamp(m.optics.x*txS.a,0.0,1.0);if(tr<0.01){discard;return vec4f(0.0);}let bc=m.baseColorRough.rgb*txS.rgb*i.vCol.rgb;let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));let N=-safeNormalize(i.wn,vec3f(0.0,1.0,0.0));return vec4f(gEnv(N,V,clamp(m.baseColorRough.w,0.02,0.65),max(m.metalClearcoat.w,1.05),i.wp,i.clip)*0.28*tr*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*max(m.optics.y*max(i.at.w,0.25),0.005))*bc,1.0);}
@fragment fn fs_glass_front(i:GO)->@location(0)vec4f{let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.uv1,i.mid);let bc=m.baseColorRough.rgb*txS.rgb*i.vCol.rgb;let N=safeNormalize(i.wn,vec3f(0.0,1.0,0.0));let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,bc,N,m.baseColorRough.w,i.at.x,i.at.y,i.clip.z,i.pid,u_frame);}
let ir=max(m.metalClearcoat.w,1.05);let rg=clamp(m.baseColorRough.w,0.02,0.85);let tr=clamp(m.optics.x*txS.a,0.0,1.0);let th=max(m.optics.y*max(i.at.w,0.25),0.004);let dp=clamp(m.optics.z,0.0,0.18);
let nv=max(dot(N,V),1e-4);let F=fDiel(nv,ir);let uv=i.clip.xy*u_frame.viewport.zw;let bo=vec2f(dot(N,safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0))),-dot(N,safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0))))*((ir-1.0)*clamp(th*0.35+0.035,0.015,0.16)*(1.0-nv*0.55));
let bg=vec3f(textureSampleLevel(opqTex,linS,clamp(uv-bo*(1.0-dp*1.4),vec2f(0.002),vec2f(0.998)),0.0).r,textureSampleLevel(opqTex,linS,clamp(uv-bo,vec2f(0.002),vec2f(0.998)),0.0).g,textureSampleLevel(opqTex,linS,clamp(uv-bo*(1.0+dp*1.4),vec2f(0.002),vec2f(0.998)),0.0).b);
let ct=sqrt(max(1.0-(1.0-nv*nv)/(ir*ir),0.02));let tx=bg*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*(th/max(ct,0.15)))*mix(vec3f(1.0),bc,0.55)*((1.0-F)*tr);
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let opDiff=bc*INV_PI*(max(dot(N,sn),0.0)*u_frame.sunColorAmb.rgb*u_frame.sunDirPower.w+vec3f(max(u_frame.sunColorAmb.w,0.15)*0.8))*((1.0-F)*(1.0-tr));
let rm=trEnv(reflect(-V,N),rg*u_frame.hdriParams.z)*(pow(1.0-nv,4.0)*(0.18+0.35*clamp(i.at.x,0.0,1.0))*tr);
return vec4f(max(applyAerialFog(tx+opDiff+gEnv(N,V,rg,ir,i.wp,i.clip)+rm+m.emissiveStrength.rgb*m.emissiveStrength.w,i.wp,u_frame),vec3f(0.0)),0.0);}`;

export const GLASS_WGSL = `${TRANS_HDR}${V_COL}${GLASS_CORE}
@vertex fn vs_glass(v:VertexInCol,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];if((n.ids.z&1u)==0u){return GO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.attr,0u,0u,v.uv,v.vCol,v.uv1);}let wp=xPos(n,v.position);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.attr,n.ids.y,n.ids.w,v.uv,v.vCol,v.uv1);}`;

export const GLASS_SKINNED_WGSL = `${TRANS_BGL}${SKIN_G1}${SKIN_H}${GLASS_CORE}
@vertex fn vs_glass_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];if((n.ids.z&1u)==0u){return GO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.attr,0u,0u,v.uv,v.vCol,v.uv1);}let sg=evSk(v,vi);let wp=xPos(n,sg.pos);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.attr,n.ids.y,n.ids.w,v.uv,v.vCol,v.uv1);}`;

// True Weighted Blended Order-Independent Transparency (McGuire & Bavoil 2013) — 100% WebGPU 1.0 legal!
// MRT: @location(0) accum rgba16float (ONE, ONE) + @location(1) revealage r8unorm fragment RENDER_ATTACHMENT (ZERO, ONE_MINUS_SRC_COLOR).
export const WBOIT_ACCUM_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_I}${PBR_FS}${PBR_M_VS}
struct WboitOut{@location(0)accum:vec4f,@location(1)reveal:vec4f};
@fragment fn fs_wboit_accum(i:MeshVsOut,@builtin(front_facing)ff:bool)->WboitOut{
  let r=evalPbrCore(i,ff,true,false);let a=clamp(r.a,0.0,1.0);
  if(a<=0.002){discard;}
  let lz=rzLin(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);
  let w=clamp(pow(a,1.2)*max(1e-2,min(512.0,0.03/(1e-5+pow(lz/200.0,4.0)))),1e-2,512.0);
  return WboitOut(vec4f(r.rgb*a,a)*w,vec4f(a));
}`;

export const WBOIT_RESOLVE_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var accumTex:texture_2d<f32>;@group(0)@binding(2)var revealTex:texture_2d<f32>;${POST_VS}
@fragment fn fs_wboit_resolve(i:PostOut)->@location(0)vec4f{
  let fp=vec2i(i.clip.xy);let rev=textureLoad(revealTex,fp,0).r;
  if(rev>=0.9999){discard;}
  let ac=textureLoad(accumTex,fp,0);
  let avg=ac.rgb/max(ac.a,1e-4);
  return vec4f(avg,clamp(1.0-rev,0.0,1.0));
}`;
