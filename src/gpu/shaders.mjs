// @gelatin/engine/gpu/shaders — 100% Baseline WebGPU 1.0 Cinema WGSL Shader Suite
export const FRAME_UNIFORM_BYTES = 1280;
export const MATERIAL_GPU_BYTES = 160;
export const CULL_UNIFORM_BYTES = 144;
export const BLOOM_UNIFORM_BYTES = 32;
export const SSAO_BLUR_UNIFORM_BYTES = 16;
export const SKIN_META_BYTES = 80;
export const MAX_CLUSTER_LIGHTS = 256;
export const CLUSTER_COUNT = 2304;
export const CLUSTER_MAX_LIGHTS = 64;

export const AOV_MODES = Object.freeze({ beauty: 0, albedo: 1, normal: 2, roughness: 3, curvature: 4, cavity: 5, depth: 6, pickId: 7 });
export const ENV_MODES = Object.freeze({ coastal: 0, dusk: 1, dawn: 2, night: 3, alpine: 4, studio: 5, outdoor: 0, sunset: 1, overcast: 0 });

export const OCEAN_WAVES = Object.freeze([
  [0.86, 0.51, 0.22, 26, 0.36, 1], [0.34, 0.94, 0.14, 15.5, 0.32, 1.08],
  [-0.58, 0.815, 0.09, 9.2, 0.26, 1.15], [0.96, -0.28, 0.055, 5.4, 0.22, 1.22],
  [-0.25, -0.968, 0.032, 3.1, 0.18, 1.3], [0.707, -0.707, 0.018, 1.85, 0.14, 1.4],
].map(Object.freeze));

export function sampleOceanState(x, z, time = 0, windSpeed = 8, waterLevel = 0) {
  const ws = Math.max(0.15, Math.min(2.2, windSpeed / 8)), as = Math.pow(ws, 0.85), ss = 0.7 + 0.3 * ws;
  let dx = 0, dy = 0, dz = 0, hx = 0, hz = 0;
  for (let i = 0; i < 6; i++) {
    const [wx, wz, a0, wl, st, sm] = OCEAN_WAVES[i], k = 6.283185307179586 / wl, a = a0 * as;
    const ph = k * (wx * x + wz * z) - Math.sqrt(9.81 * k) * sm * ss * time, s = Math.sin(ph), c = Math.cos(ph);
    dx += st * a * wx * c; dz += st * a * wz * c; dy += a * s; hx += k * a * wx * c; hz += k * a * wz * c;
  }
  const nL = Math.hypot(-hx, 1, -hz) || 1;
  return { height: waterLevel + dy, displacement: [dx, dy, dz], normal: [-hx / nL, 1 / nL, -hz / nL] };
}
export const sampleOceanHeight = (x, z, t = 0, ws = 8, wl = 0) => sampleOceanState(x, z, t, ws, wl).height;

import { G0_F, G0_FM, COMMON_WGSL, PBR_HDR, PBR_GROUP0_BINDINGS_WGSL, PBR_SHADING_INCLUDE_WGSL } from './pbr-include.mjs';
import { extractFieldUniforms } from './pbr-baker.mjs';
export { COMMON_WGSL, PBR_GROUP0_BINDINGS_WGSL, PBR_SHADING_INCLUDE_WGSL };

const G1_I = `@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;`;
const G1_SC = `@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;@group(1)@binding(1)var<storage,read>visibleIndices:array<u32>;`;

const SKIN_G1 = `${G1_I}@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;`;
const V_COL = `struct VertexInCol{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)vCol:vec4f};`;
const SKIN_BASE = `struct SkinMetaGpu{morphWeights0:vec4f,morphWeights1:vec4f,morphIndices0:vec4u,morphIndices1:vec4u,params:vec4u};struct SkG{pos:vec3f,norm:vec3f};
fn evSkCore(pos:vec3f,nrm:vec3f,jts:vec4u,wts:vec4f,vi:u32)->SkG{var lp=pos;var ln=nrm;let mc=min(u_skinMeta.params.x,8u);
if(mc>0u){let lv=select(0u,vi-u_skinMeta.params.y,vi>=u_skinMeta.params.y);let vs=u_skinMeta.params.z;let mb=u_skinMeta.params.w;
for(var k=0u;k<8u;k++){if(k>=mc){break;}var w=0.0;var t=0u;if(k<4u){w=u_skinMeta.morphWeights0[k];t=u_skinMeta.morphIndices0[k];}else{w=u_skinMeta.morphWeights1[k-4u];t=u_skinMeta.morphIndices1[k-4u];}
if(abs(w)>1e-5){let ix=mb+(t*vs+lv)*2u;lp+=morphDeltas[ix].xyz*w;ln+=morphDeltas[ix+1u].xyz*w;}}}
let ws=wts.x+wts.y+wts.z+wts.w;if(ws>1e-5){let iw=1.0/ws;let mj=max(arrayLength(&jointMatrices),1u)-1u;
let sm=jointMatrices[min(jts.x,mj)]*(wts.x*iw)+jointMatrices[min(jts.y,mj)]*(wts.y*iw)+jointMatrices[min(jts.z,mj)]*(wts.z*iw)+jointMatrices[min(jts.w,mj)]*(wts.w*iw);
lp=(sm*vec4f(lp,1.0)).xyz;let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);ln=safeNormalize((c0*ln.x+c1*ln.y+c2*ln.z)*select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0),ln);}return SkG(lp,ln);}`;
const SKIN_H = `struct VertexInSkinned{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)joints:vec4u,@location(5)weights:vec4f,@location(6)vCol:vec4f};${SKIN_BASE}
fn evSk(v:VertexInSkinned,vi:u32)->SkG{return evSkCore(v.position,v.normal,v.joints,v.weights,vi);}`;
const SKIN_H_NOCOL = `struct VertexInSkinnedNC{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)joints:vec4u,@location(5)weights:vec4f};${SKIN_BASE}
fn evSkNC(v:VertexInSkinnedNC,vi:u32)->SkG{return evSkCore(v.position,v.normal,v.joints,v.weights,vi);}`;

const SHD_H = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(0)@binding(5)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(6)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(7)var<storage,read>matExt:array<vec4f>;
struct ShO{@builtin(position)clip:vec4f,@location(0)uv:vec2f,@location(1)@interpolate(flat)mid:u32};
fn shC(wp:vec3f)->vec4f{if(u_cascade.x==0u){return u_frame.shadowViewProj0*vec4f(wp,1.0);}if(u_cascade.x==1u){return u_frame.shadowViewProj1*vec4f(wp,1.0);}return localShadowMats[min(u_cascade.x-2u,11u)]*vec4f(wp,1.0);}
fn shUv(uv:vec2f,us:f32,mid:u32)->vec2f{let n=arrayLength(&matExt);if(mid*2u+1u>=n){return uv*us;}let e0=matExt[mid*2u];let e1=matExt[mid*2u+1u];let su=uv.x*e0.z;let sv=uv.y*e0.w;let u=su*e1.x+sv*e1.y+e0.x;let v=-su*e1.y+sv*e1.x+e0.y;let wm=u32(round(max(e1.z,0.0)));return vec2f(wrap1(u,wm&3u),wrap1(v,(wm>>2u)&3u));}
@fragment fn fs_shadow_cutout(i:ShO){let m=materials[i.mid];let c=m.optics.w;if(c>0.001){let mf=u32(round(max(m.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let l=i32(round(m.texMapping.x));var ta=1.0;if(l>=0){let uv=shUv(i.uv,max(m.texMapping.y,0.001),i.mid);if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,uv,l,0.0).a;}else{ta=textureSampleLevel(albedoTex,texSampler,uv,l,0.0).a;}}if(ta*op<c){discard;}}}`;

export const SHADOW_WGSL = `${SHD_H}${G1_I}@vertex fn vs_shadow_mesh(v:VertexIn,@builtin(instance_index)ii:u32)->ShO{let n=instances[ii];let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShO(shC(wp),v.uv,n.ids.y);}`;
export const SHADOW_SKINNED_WGSL = `${SHD_H}${SKIN_G1}${SKIN_H_NOCOL}@vertex fn vs_shadow_mesh_skinned(v:VertexInSkinnedNC,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->ShO{let n=instances[ii];let m=materials[n.ids.y];let sg=evSkNC(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShO(shC(wp),v.uv,n.ids.y);}`;
export const SHADOW_SCATTER_WGSL = `${SHD_H}@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;@vertex fn vs_shadow_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->ShO{let r=scatterRecords[ii];let mid=r.packed.z>>16u;let m=materials[mid];return ShO(shC(scWp(r,uScQ(r),v.position,v.attr.z,m,u_frame)),v.uv,mid);}`;

export const SKY_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(2)var hdriSampler:sampler;struct SkyO{@builtin(position)clip:vec4f,@location(0)ndc:vec2f};
@vertex fn vs_sky(@builtin(vertex_index)vi:u32)->SkyO{let p=vec2f(f32((vi<<1u)&2u),f32(vi&2u))*2.0-1.0;return SkyO(vec4f(p,0.0,1.0),p);}
@fragment fn fs_sky(i:SkyO)->@location(0)vec4f{let a=u_frame.modeParams.y;if(a!=0u){if(a==6u){return vec4f(0.0,0.0,0.0,1.0);}if(a==7u){return vec4f(0.03,0.04,0.06,1.0);}return vec4f(0.02,0.025,0.035,1.0);}
let dir=safeNormalize(u_frame.camFwdFov.xyz+i.ndc.x*u_frame.camRightNear.xyz+i.ndc.y*u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
if(u_frame.hdriParams.w>1.5){return vec4f(max(textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(dir,u_frame.hdriParams.y),0.0).rgb*u_frame.hdriParams.x,vec3f(0.0)),0.0);}
return vec4f(evalSkyRadiance(dir,u_frame,true),0.0);}`;

const MESH_VSOUT = `struct MeshVsOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)materialId:u32,@location(6)@interpolate(flat)pickId:u32,@location(7)@interpolate(flat)instSeed:f32,@location(8)vCol:vec4f};`;

const PBR_FS = `${PBR_HDR}${MESH_VSOUT}
fn evalPbrCore(i:MeshVsOut,ff:bool,isBlend:bool)->vec4f{
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let m=materials[i.materialId];
let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let Ng=select(Ng0,-Ng0,!ff&&m.windFlags.z>0.5);
let us=max(m.texMapping.y,0.001);let li=i32(round(m.texMapping.x));let ht=li>=0;let lu=u32(max(li,0));let tw=clamp(m.texMapping.z,0.0,1.0);let ns=m.texMapping.w;
let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;let uExt=(mf&16u)!=0u;
let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);
var ta=vec4f(1.0);var to=vec4f(1.0,1.0,1.0,1.0);var N=Ng;
if(ht){if(tw<0.01){let uv=txUv(i.uv,us,i.materialId);let gx=txUvD(ux,us,i.materialId);let gy=txUvD(uy,us,i.materialId);
var tn=vec3f(0.0,0.0,1.0);
if(uExt){ta=textureSampleGrad(extAlbedoTex,texSampler,uv,lu,gx,gy);tn=textureSampleGrad(extNormalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;to=textureSampleGrad(extOrmTex,texSampler,uv,lu,gx,gy);}
else{ta=textureSampleGrad(albedoTex,texSampler,uv,lu,gx,gy);tn=textureSampleGrad(normalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;to=textureSampleGrad(ormTex,texSampler,uv,lu,gx,gy);}
N=safeNormalize(cotF(Ng,dx,dy,gx,gy)*vec3f(tn.xy*ns,max(tn.z,0.05)),Ng);}
else{let w0=pow(abs(Ng),vec3f(6.0));let bw=w0/max(w0.x+w0.y+w0.z,1e-5);let tp=i.worldPos*us;let px=dx*us;let py=dy*us;
var tra=vec4f(0.0);var tro=vec4f(0.0);var tnS=vec3f(0.0);
if(bw.x>0.015){if(uExt){tra+=textureSampleGrad(extAlbedoTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x;tro+=textureSampleGrad(extOrmTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x;let nX=textureSampleGrad(extNormalTex,texSampler,tp.zy,lu,px.zy,py.zy).xyz*2.0-1.0;let tX=vec3f(nX.xy*ns+Ng.zy,abs(nX.z)*Ng.x);tnS+=vec3f(tX.z,tX.y,tX.x)*bw.x;}else{tra+=textureSampleGrad(albedoTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x;tro+=textureSampleGrad(ormTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x;let nX=textureSampleGrad(normalTex,texSampler,tp.zy,lu,px.zy,py.zy).xyz*2.0-1.0;let tX=vec3f(nX.xy*ns+Ng.zy,abs(nX.z)*Ng.x);tnS+=vec3f(tX.z,tX.y,tX.x)*bw.x;}}
if(bw.y>0.015){if(uExt){tra+=textureSampleGrad(extAlbedoTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y;tro+=textureSampleGrad(extOrmTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y;let nY=textureSampleGrad(extNormalTex,texSampler,tp.xz,lu,px.xz,py.xz).xyz*2.0-1.0;let tY=vec3f(nY.xy*ns+Ng.xz,abs(nY.z)*Ng.y);tnS+=vec3f(tY.x,tY.z,tY.y)*bw.y;}else{tra+=textureSampleGrad(albedoTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y;tro+=textureSampleGrad(ormTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y;let nY=textureSampleGrad(normalTex,texSampler,tp.xz,lu,px.xz,py.xz).xyz*2.0-1.0;let tY=vec3f(nY.xy*ns+Ng.xz,abs(nY.z)*Ng.y);tnS+=vec3f(tY.x,tY.z,tY.y)*bw.y;}}
if(bw.z>0.015){if(uExt){tra+=textureSampleGrad(extAlbedoTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;tro+=textureSampleGrad(extOrmTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;let nZ=textureSampleGrad(extNormalTex,texSampler,tp.xy,lu,px.xy,py.xy).xyz*2.0-1.0;tnS+=vec3f(nZ.xy*ns+Ng.xy,abs(nZ.z)*Ng.z)*bw.z;}else{tra+=textureSampleGrad(albedoTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;tro+=textureSampleGrad(ormTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;let nZ=textureSampleGrad(normalTex,texSampler,tp.xy,lu,px.xy,py.xy).xyz*2.0-1.0;tnS+=vec3f(nZ.xy*ns+Ng.xy,abs(nZ.z)*Ng.z)*bw.z;}}
let trN=safeNormalize(tnS,Ng);
if(tw>0.99){ta=tra;to=tro;N=trN;}else{let uv=txUv(i.uv,us,i.materialId);let gx=txUvD(ux,us,i.materialId);let gy=txUvD(uy,us,i.materialId);var ua=vec4f(1.0);var uo=vec4f(1.0);var un=vec3f(0.0,0.0,1.0);if(uExt){ua=textureSampleGrad(extAlbedoTex,texSampler,uv,lu,gx,gy);uo=textureSampleGrad(extOrmTex,texSampler,uv,lu,gx,gy);un=textureSampleGrad(extNormalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;}else{ua=textureSampleGrad(albedoTex,texSampler,uv,lu,gx,gy);uo=textureSampleGrad(ormTex,texSampler,uv,lu,gx,gy);un=textureSampleGrad(normalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;}ta=mix(ua,tra,tw);to=mix(uo,tro,tw);N=safeNormalize(mix(safeNormalize(cotF(Ng,dx,dy,gx,gy)*vec3f(un.xy*ns,max(un.z,0.05)),Ng),trN,tw),Ng);}}}
let alpha=clamp(ta.a*op*i.vCol.a,0.0,1.0);
if(!isBlend&&m.optics.w>0.001&&alpha<m.optics.w){discard;}
var al=m.baseColorRough.rgb*ta.rgb*i.vCol.rgb;
var rg=clamp(m.baseColorRough.w*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);
var mt=clamp(m.metalClearcoat.x*select(select(1.0,mix(0.88,1.06,to.b),ht&&m.metalClearcoat.x>0.5),to.b,ex&&ht),0.0,1.0);
let sdAbs=abs(i.instSeed);if(sdAbs>0.001&&sdAbs<1.5){al*=mix(vec3f(0.86,0.92,0.84),vec3f(1.12,1.06,0.94),sdAbs);}
let cv=clamp(i.attr.y,0.05,1.0);let ew=clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x;
if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}
let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);
al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));
if(m.anisoParams.w>0.005&&u_frame.modeParams.x!=5u){let mp=fbm2(i.worldPos.xz*0.35+vec2f(4.1,2.7));let mm=clamp(smoothstep(0.56,0.86,N.y)*smoothstep(u_frame.waterWind.x+0.65,u_frame.waterWind.x+2.2,i.worldPos.y)*smoothstep(0.32,0.72,mp)*m.anisoParams.w,0.0,0.85);al=mix(al,mix(vec3f(0.055,0.125,0.042),vec3f(0.135,0.215,0.068),mp),mm);rg=mix(rg,0.86,mm);mt*=(1.0-mm);}
var cc=m.metalClearcoat.y;var cr=clamp(m.metalClearcoat.z,0.03,0.95);
if(m.anisoParams.z>0.005&&u_frame.modeParams.x!=5u){let wb=(1.0-smoothstep(-0.15,0.52,i.worldPos.y-(u_frame.waterWind.x+0.08*sin(u_frame.camPosTime.w*1.4+i.worldPos.x*0.4+i.worldPos.z*0.3))))*m.anisoParams.z;if(wb>0.005){al*=mix(1.0,0.42,wb*(1.0-mt));rg=mix(rg,0.1,wb*0.88);cc=max(cc,wb*0.75);cr=mix(cr,0.06,wb);}}
var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if((mf&2u)!=0u&&ht){let eUv=txUv(i.uv,us,i.materialId);let eGx=txUvD(ux,us,i.materialId);let eGy=txUvD(uy,us,i.materialId);if(uExt){em*=textureSampleGrad(extAlbedoTex,texSampler,eUv,lu+1u,eGx,eGy).rgb;}else{em*=textureSampleGrad(albedoTex,texSampler,eUv,lu+1u,eGx,eGy).rgb;}}
let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.materialId,i.pickId,i.instSeed);
let res=shadePbrSurface(pv,m,Ng,N,dx,dy,ux,uy,al,rg,mt,cc,cr,ao,em);
if(isBlend){return vec4f(res.rgb,select(alpha,1.0,u_frame.modeParams.y!=0u));}
return res;}
@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,false);}
@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,true);}`;

const PBR_M_VS = `${V_COL}@vertex fn vs_pbr_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let ln=safeNormalize(v.normal,vec3f(0.0,1.0,0.0));let lr=v.position-ln*dot(v.position,ln);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.uv,v.attr,vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr)),n.ids.y,n.ids.w,isd,v.vCol);}`;
const PBR_SK_VS = `@vertex fn vs_pbr_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let ln=safeNormalize(sg.norm,vec3f(0.0,1.0,0.0));let lr=sg.pos-ln*dot(sg.pos,ln);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.uv,v.attr,vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr)),n.ids.y,n.ids.w,isd,v.vCol);}`;
const PBR_SC_VS = `@vertex fn vs_pbr_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->MeshVsOut{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];let wp=scWp(r,q,v.position,v.attr.z,m,u_frame);let ln=safeNormalize(v.normal,vec3f(0.0,1.0,0.0));return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0)),v.uv,v.attr,qRot(q,v.position-ln*dot(v.position,ln)),mid,(r.packed.z&65535u)+1048576u+(ri&65535u),max(f32(r.packed.w&65535u)/65535.0,0.01),vec4f(1.0));}`;

export const PBR_MESH_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_I}${PBR_FS}${PBR_M_VS}`;
export const PBR_MESH_SKINNED_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${SKIN_G1}${SKIN_H}${PBR_FS}${PBR_SK_VS}`;
export const PBR_SCATTER_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_SC}${PBR_FS}${PBR_SC_VS}`;

export function buildCustomFieldPbrWgsl(fieldWgsl, mode = 'mesh', opts = {}) {
  const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
  const s = String(fieldWgsl || ''), hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const pre = (!hIn ? 'struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f};\n' : '') +
    (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hCam = !hIn || /\bcameraPos\s*:/.test(s), hU = /\bstruct\s+G4FieldUniforms\b/.test(s), hAo = /\bao\s*:/.test(s), hNo = /\bnormalOffset\s*:/.test(s);
  const hH = !hOut || /\bheight\s*:/.test(s), hEm = !hOut || /\bemissive\s*:/.test(s), hCo = !hOut || /\bclearcoat\s*:/.test(s);
  const g1 = m === 'skinned' ? `${SKIN_G1}${SKIN_H}` : m === 'scatter' ? G1_SC : G1_I;
  const vs = m === 'skinned' ? PBR_SK_VS : m === 'scatter' ? PBR_SC_VS : PBR_M_VS;
  let g2 = '', uniSetup = 'let fo=g4_eval_material(fi);';
  if (hU) {
    const hasDefFn = /\bfn\s+g4_default_uniforms\b/.test(s);
    const fields = extractFieldUniforms({ wgsl: s, uniforms: opts?.uniforms, ast: opts?.ast });
    const baseDecl = hasDefFn ? 'var g4u:G4FieldUniforms=g4_default_uniforms();' : 'var g4u:G4FieldUniforms;';
    if (opts?.useUniformGroup && fields.length > 0) {
      g2 = '@group(2)@binding(0)var<uniform>u_g4f:array<vec4f,16>;\n';
      const unpack = fields.slice(0, 16).map((fl, k) => {
        if (fl.type === 'vec4') return `g4u.${fl.wgslField}=u_g4f[${k}u];`;
        if (fl.type === 'vec3') return `g4u.${fl.wgslField}=u_g4f[${k}u].xyz;`;
        if (fl.type === 'vec2') return `g4u.${fl.wgslField}=u_g4f[${k}u].xy;`;
        if (fl.type === 'bool') return `g4u.${fl.wgslField}=u_g4f[${k}u].x>0.5;`;
        return `g4u.${fl.wgslField}=u_g4f[${k}u].x;`;
      }).join('');
      uniSetup = `${baseDecl}${unpack}let fo=g4_eval_material(fi,g4u);`;
    } else if (hasDefFn) {
      uniSetup = `${baseDecl}let fo=g4_eval_material(fi,g4u);`;
    } else {
      const fNum = (n) => { const x = Number.isFinite(Number(n)) ? Number(n) : 0; const st = String(x); return st.includes('.') || st.includes('e') || st.includes('E') ? st : st + '.0'; };
      const inits = fields.map((fl) => {
        const val = fl.defaultValue;
        if (fl.type === 'bool') return `g4u.${fl.wgslField}=${val ? 'true' : 'false'};`;
        if (fl.type === 'f32') return `g4u.${fl.wgslField}=${fNum(Array.isArray(val) ? val[0] : val)};`;
        const w = fl.type === 'vec4' ? 4 : fl.type === 'vec3' ? 3 : 2;
        const arr = Array.isArray(val) || ArrayBuffer.isView(val) ? val : [0, 0, 0, 0];
        return `g4u.${fl.wgslField}=vec${w}<f32>(${Array.from({ length: w }, (_, j) => fNum(arr[j] ?? 0)).join(',')});`;
      }).join('');
      uniSetup = `${baseDecl}${inits}let fo=g4_eval_material(fi,g4u);`;
    }
  }
  return `${PBR_SHADING_INCLUDE_WGSL}${MESH_VSOUT}${g1}\n${g2}${pre}${s}
fn evalCfCore(i:MeshVsOut,ff:bool,isBlend:bool)->vec4f{
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let mt=materials[i.materialId];
let n0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let Ng=select(n0,-n0,!ff&&mt.windFlags.z>0.5);
let Vf=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
let fi=G4FieldInput(i.worldPos,Ng,i.uv,u_frame.camPosTime.w,i.attr.x,i.attr.y,i.attr.w${hCam ? ',Vf,u_frame.camPosTime.xyz' : ''});
${uniSetup}
var N=Ng;${hH ? 'let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,Ng);let r2=cross(Ng,dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-10)*(mt.texMapping.w*0.35),Ng);' : ''}
${hNo ? 'N=safeNormalize(N+fo.normalOffset,Ng);' : ''}
let ao=clamp(mix(1.0,clamp(i.attr.y,0.05,1.0),clamp(mt.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);
let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.materialId,i.pickId,i.instSeed);
let res=shadePbrSurface(pv,mt,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0))*i.vCol.rgb,clamp(fo.roughness,0.03,0.98),clamp(fo.metallic,0.0,1.0),${hCo ? 'max(mt.metalClearcoat.y,clamp(fo.clearcoat,0.0,1.0))' : 'mt.metalClearcoat.y'},clamp(mt.metalClearcoat.z,0.03,0.95),ao,${hEm ? 'max(fo.emissive,vec3f(0.0))' : '(mt.emissiveStrength.rgb*mt.emissiveStrength.w)'});
if(isBlend){let mf=u32(round(max(mt.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);return vec4f(res.rgb,select(op*i.vCol.a,1.0,u_frame.modeParams.y!=0u));}
return res;}
@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,false);}
@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,true);}${vs}`;
}

const TRANS_BGL = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var opqTex:texture_2d<f32>;@group(0)@binding(3)var opqDep:texture_depth_2d;@group(0)@binding(4)var linS:sampler;@group(0)@binding(5)var shadowMap:texture_depth_2d_array;@group(0)@binding(6)var shadowSampler:sampler_comparison;@group(0)@binding(7)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(8)var hdriSampler:sampler;@group(0)@binding(9)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(10)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(11)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(12)var albedoTex:texture_2d_array<f32>;@group(0)@binding(13)var ormTex:texture_2d_array<f32>;@group(0)@binding(14)var texSampler:sampler;@group(0)@binding(15)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;@group(0)@binding(18)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(19)var localShadowMap:texture_depth_2d_array;
fn trEnv(d:vec3f,lod:f32)->vec3f{if(u_frame.hdriParams.w>0.5){return textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(d,u_frame.hdriParams.y),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}return evalSkyRadiance(d,u_frame,true);}
fn trUv(uv:vec2f,us:f32,mid:u32)->vec2f{let n=arrayLength(&matExt);if(mid*2u+1u>=n){return uv*us;}let e0=matExt[mid*2u];let e1=matExt[mid*2u+1u];let su=uv.x*e0.z;let sv=uv.y*e0.w;let u=su*e1.x+sv*e1.y+e0.x;let v=-su*e1.y+sv*e1.x+e0.y;let wm=u32(round(max(e1.z,0.0)));return vec2f(wrap1(u,wm&3u),wrap1(v,(wm>>2u)&3u));}`;
const TRANS_HDR = `${TRANS_BGL}${G1_I}`;

export const WATER_WGSL = `${TRANS_HDR}struct WO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)cr:f32,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32};
var<private>WX=array<f32,6>(0.86,0.34,-0.58,0.96,-0.25,0.707);var<private>WZ=array<f32,6>(0.51,0.94,0.815,-0.28,-0.968,-0.707);
var<private>WA=array<f32,6>(0.22,0.14,0.09,0.055,0.032,0.018);var<private>WL=array<f32,6>(26.0,15.5,9.2,5.4,3.1,1.85);
var<private>WT=array<f32,6>(0.36,0.32,0.26,0.22,0.18,0.14);var<private>WS=array<f32,6>(1.0,1.08,1.15,1.22,1.3,1.4);
@vertex fn vs_water(v:VertexIn,@builtin(instance_index)ii:u32)->WO{let n=instances[ii];let wp=xPos(n,v.position);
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
var wc=mix(sb*tr+vc*(vec3f(1.0)-tr),trEnv(vec3f(R.x,max(R.y,0.015),R.z),0.25),fSch(nv,vec3f(0.02)).r)+sp;
let f1=fbm2(i.wp.xz*1.65+wd*(t*0.35));let fm=clamp(max(max(smoothstep(0.18,0.62,(1.0-smoothstep(0.02,0.92,wdpt))*(0.65+0.55*(sin(wdpt*9.5-t*2.8+f1*4.5)*0.5+0.5))*(0.55+0.65*f1)),(1.0-smoothstep(0.0,0.16,wdpt))*(0.6+0.4*vn2(i.wp.xz*4.8-wd*(t*0.6)))),smoothstep(0.74,1.15,i.cr+f1*0.35)*clamp((u_frame.waterWind.y-4.0)*0.08,0.0,0.65)),0.0,0.95);
wc=mix(wc,vec3f(0.92,0.95,0.98)*(u_frame.sunColorAmb.rgb*(max(nl,0.1)*u_frame.sunDirPower.w*0.24*sv)+mix(u_frame.skyHorizon.rgb,u_frame.skyZenith.rgb,0.4)*(0.45*max(u_frame.sunColorAmb.w,0.3))),fm);
wc=applyAerialFog(mix(sb,wc,clamp(max(smoothstep(0.0,0.06,rw),fm),0.0,1.0)),i.wp,u_frame);
if(u_frame.modeParams.x!=5u){let dH=smoothstep(min(fp*0.11,54.0),min(fp*0.3,118.0),cd);wc=mix(wc,evalSkyRadiance(vd,u_frame,false),clamp(max(dH*dH,(1.0-smoothstep(0.0,0.09,abs(vd.y)))*smoothstep(38.0,96.0,cd)),0.0,1.0));}
return vec4f(max(wc,vec3f(0.0)),1.0);}`;

const GLASS_CORE = `struct GO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)at:vec4f,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32,@location(5)uv:vec2f,@location(6)vCol:vec4f};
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
fn gSampleTex(m:MaterialGpu,uv:vec2f,mid:u32)->vec4f{let li=i32(round(m.texMapping.x));if(li<0){return vec4f(1.0);}let mf=u32(round(max(m.windFlags.w,0.0)));let tu=trUv(uv,max(m.texMapping.y,0.001),mid);var ta=vec4f(1.0);var trm=1.0;
if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,tu,li,0.0);if((mf&32u)!=0u){trm=textureSampleLevel(extOrmTex,texSampler,tu,li,0.0).a;}}
else{ta=textureSampleLevel(albedoTex,texSampler,tu,li,0.0);if((mf&32u)!=0u){trm=textureSampleLevel(ormTex,texSampler,tu,li,0.0).a;}}
return vec4f(ta.rgb,trm);}
@fragment fn fs_glass_back(i:GO)->@location(0)vec4f{if(u_frame.modeParams.y!=0u){discard;return vec4f(0.0);}let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.mid);let tr=clamp(m.optics.x*txS.a,0.0,1.0);if(tr<0.01){discard;return vec4f(0.0);}let bc=m.baseColorRough.rgb*txS.rgb*i.vCol.rgb;let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));let N=-safeNormalize(i.wn,vec3f(0.0,1.0,0.0));return vec4f(gEnv(N,V,clamp(m.baseColorRough.w,0.02,0.65),max(m.metalClearcoat.w,1.05),i.wp,i.clip)*0.28*tr*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*max(m.optics.y*max(i.at.w,0.25),0.005))*bc,1.0);}
@fragment fn fs_glass_front(i:GO)->@location(0)vec4f{let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.mid);let bc=m.baseColorRough.rgb*txS.rgb*i.vCol.rgb;let N=safeNormalize(i.wn,vec3f(0.0,1.0,0.0));let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,bc,N,m.baseColorRough.w,i.at.x,i.at.y,i.clip.z,i.pid,u_frame);}
let ir=max(m.metalClearcoat.w,1.05);let rg=clamp(m.baseColorRough.w,0.02,0.85);let tr=clamp(m.optics.x*txS.a,0.0,1.0);let th=max(m.optics.y*max(i.at.w,0.25),0.004);let dp=clamp(m.optics.z,0.0,0.18);
let nv=max(dot(N,V),1e-4);let F=fDiel(nv,ir);let uv=i.clip.xy*u_frame.viewport.zw;let bo=vec2f(dot(N,safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0))),-dot(N,safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0))))*((ir-1.0)*clamp(th*0.35+0.035,0.015,0.16)*(1.0-nv*0.55));
let bg=vec3f(textureSampleLevel(opqTex,linS,clamp(uv-bo*(1.0-dp*1.4),vec2f(0.002),vec2f(0.998)),0.0).r,textureSampleLevel(opqTex,linS,clamp(uv-bo,vec2f(0.002),vec2f(0.998)),0.0).g,textureSampleLevel(opqTex,linS,clamp(uv-bo*(1.0+dp*1.4),vec2f(0.002),vec2f(0.998)),0.0).b);
let ct=sqrt(max(1.0-(1.0-nv*nv)/(ir*ir),0.02));let tx=bg*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*(th/max(ct,0.15)))*mix(vec3f(1.0),bc,0.55)*((1.0-F)*tr);
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let opDiff=bc*INV_PI*(max(dot(N,sn),0.0)*u_frame.sunColorAmb.rgb*u_frame.sunDirPower.w+vec3f(max(u_frame.sunColorAmb.w,0.15)*0.8))*((1.0-F)*(1.0-tr));
let rm=trEnv(reflect(-V,N),rg*u_frame.hdriParams.z)*(pow(1.0-nv,4.0)*(0.18+0.35*clamp(i.at.x,0.0,1.0))*tr);
return vec4f(max(applyAerialFog(tx+opDiff+gEnv(N,V,rg,ir,i.wp,i.clip)+rm+m.emissiveStrength.rgb*m.emissiveStrength.w,i.wp,u_frame),vec3f(0.0)),1.0);}`;

export const GLASS_WGSL = `${TRANS_HDR}${V_COL}${GLASS_CORE}
@vertex fn vs_glass(v:VertexInCol,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];let wp=xPos(n,v.position);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.attr,n.ids.y,n.ids.w,v.uv,v.vCol);}`;

export const GLASS_SKINNED_WGSL = `${TRANS_BGL}${SKIN_G1}${SKIN_H}${GLASS_CORE}
@vertex fn vs_glass_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];let sg=evSk(v,vi);let wp=xPos(n,sg.pos);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.attr,n.ids.y,n.ids.w,v.uv,v.vCol);}`;

export const CLUSTER_LIGHTS_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(2)var<storage,read_write>clusterGrid:array<vec2u>;@group(0)@binding(3)var<storage,read_write>clusterIndices:array<u32>;
@compute @workgroup_size(64,1,1)fn cs_cluster_lights(@builtin(global_invocation_id)g:vec3u){let ci=g.x;if(ci>=2304u){return;}
let cx=ci%16u;let cy=(ci/16u)%9u;let cz=ci/144u;let rV=u_frame.camRightNear.xyz;let uV=u_frame.camUpFar.xyz;let rL=max(length(rV),1e-5);let uL=max(length(uV),1e-5);
let rU=rV/rL;let uU=uV/uL;let fU=safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0));let zn=max(u_frame.camRightNear.w,0.01);let zr=max(u_frame.camUpFar.w,zn+1.0)/zn;
let z0=zn*pow(zr,f32(cz)*0.0625);let z1=zn*pow(zr,f32(cz+1u)*0.0625);let x0=(f32(cx)*0.125-1.0)*rL;let x1=(f32(cx+1u)*0.125-1.0)*rL;
let yt=(1.0-f32(cy)*(2.0/9.0))*uL;let yb=(1.0-f32(cy+1u)*(2.0/9.0))*uL;let mn=vec3f(min(x0*z0,x0*z1),min(yb*z0,yb*z1),z0);let mx=vec3f(max(x1*z0,x1*z1),max(yt*z0,yt*z1),z1);
let cc=(mn+mx)*0.5;let tot=min(u_frame.modeParams.z,256u);let bs=ci*64u;
var idxs:array<u32,64>;var scs:array<f32,64>;var cn=0u;var mnI=0u;var mnS=1e30;
for(var i=0u;i<tot;i++){let lt=clusterLights[i];if(lt.spotExtra.w<0.5){continue;}
var score=0.0;var hit=false;
if(lt.spotExtra.w>1.5){hit=true;score=1e9+lt.colorPower.w;}
else{let rn=max(lt.posRange.w,0.25);let rl=lt.posRange.xyz-u_frame.camPosTime.xyz;let lp=vec3f(dot(rl,rU),dot(rl,uU),dot(rl,fU));let d=lp-clamp(lp,mn,mx);
if(dot(d,d)<=rn*rn){hit=true;let dc=lp-cc;score=lt.colorPower.w*max(max(lt.colorPower.r,lt.colorPower.g),max(lt.colorPower.b,0.1))/(dot(dc,dc)+0.25);}}
if(hit){if(cn<64u){idxs[cn]=i;scs[cn]=score;if(score<mnS){mnS=score;mnI=cn;}cn+=1u;}
else if(score>mnS){idxs[mnI]=i;scs[mnI]=score;mnS=scs[0];mnI=0u;for(var k=1u;k<64u;k++){if(scs[k]<mnS){mnS=scs[k];mnI=k;}}}}}
for(var k=0u;k<cn;k++){clusterIndices[bs+k]=idxs[k];}
clusterGrid[ci]=vec2u(bs,cn);}`;

export const CULL_COMPUTE_WGSL = `struct CompactScatterRecord{posScale:vec4f,packed:vec4u};struct CU{planes:array<vec4f,6>,params:vec4u,cam:vec4f,bnd:vec4f};
@group(0)@binding(0)var<uniform>u:CU;@group(0)@binding(1)var<storage,read>sr:array<CompactScatterRecord>;@group(0)@binding(2)var<storage,read_write>vi:array<u32>;@group(0)@binding(3)var<storage,read_write>da:array<atomic<u32>>;
@compute @workgroup_size(64,1,1)fn cs_cull_scatter(@builtin(global_invocation_id)g:vec3u){let ix=g.x;if(ix>=u.params.x){return;}let r=sr[ix];let sc=abs(r.posScale.w);if(sc<=1e-5){return;}
let q0=vec4f(unpack2x16snorm(r.packed.x),unpack2x16snorm(r.packed.y));let ql=dot(q0,q0);let q=select(vec4f(0.0,0.0,0.0,1.0),q0*inverseSqrt(ql),ql>1e-8);
let bv=u.bnd.xyz*sc;let qt=2.0*cross(q.xyz,bv);let wc=r.posScale.xyz+bv+q.w*qt+cross(q.xyz,qt);let wr=max(u.bnd.w*sc,0.25);
if(u.cam.w>0.0){let df=wc-u.cam.xyz;if(dot(df,df)>(u.cam.w+wr)*(u.cam.w+wr)){return;}}
for(var p=0u;p<6u;p++){if(dot(u.planes[p].xyz,wc)+u.planes[p].w<-wr){return;}}vi[atomicAdd(&da[1],1u)]=ix;}`;

export const DEPTH_RESOLVE_WGSL = `@group(0)@binding(0)var dM:texture_depth_multisampled_2d;@vertex fn vs_resolve_depth(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{return vec4f(vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0,0.0,1.0);}@fragment fn fs_resolve_depth(@builtin(position)p:vec4f)->@builtin(frag_depth)f32{return textureLoad(dM,vec2i(p.xy),0);}`;

const POST_VS = `struct PostOut{@builtin(position)clip:vec4f,@location(0)uv:vec2f};@vertex fn vs_post(@builtin(vertex_index)v:u32)->PostOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}`;

// Multi-step horizon-based GTAO with linear-Z normal reconstruction & world-space radius (GPU-22)
export const SSAO_GEN_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var dT:texture_depth_2d;@group(0)@binding(2)var cT:texture_2d<f32>;@group(0)@binding(3)var sL:sampler;${POST_VS}
fn vpZ(uv:vec2f,lz:f32)->vec3f{let nd=vec2f(uv.x*2.0-1.0,1.0-uv.y*2.0);return(u_frame.camFwdFov.xyz+nd.x*u_frame.camRightNear.xyz+nd.y*u_frame.camUpFar.xyz)*lz;}
@fragment fn fs_ssao_gen(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);let d0=textureLoad(dT,fp,0);if(d0<=1e-6){return vec4f(0.0,0.0,0.0,1.0);}
let iv=u_frame.viewport.zw;let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;let u0=(vec2f(fp)+0.5)*iv;let lz=rzLin(d0,np,fpl);let p0=vpZ(u0,lz);
let dL=textureLoad(dT,max(fp-vec2i(1,0),vec2i(0)),0);let dR=textureLoad(dT,min(fp+vec2i(1,0),mx),0);let dU=textureLoad(dT,max(fp-vec2i(0,1),vec2i(0)),0);let dD=textureLoad(dT,min(fp+vec2i(0,1),mx),0);
let zL=select(fpl,rzLin(dL,np,fpl),dL>1e-6);let zR=select(fpl,rzLin(dR,np,fpl),dR>1e-6);let zU=select(fpl,rzLin(dU,np,fpl),dU>1e-6);let zD=select(fpl,rzLin(dD,np,fpl),dD>1e-6);
let dx=select(p0-vpZ(u0-vec2f(iv.x,0.0),zL),vpZ(u0+vec2f(iv.x,0.0),zR)-p0,abs(zR-lz)<abs(zL-lz));
let dy=select(p0-vpZ(u0-vec2f(0.0,iv.y),zU),vpZ(u0+vec2f(0.0,iv.y),zD)-p0,abs(zD-lz)<abs(zU-lz));
var N=safeNormalize(cross(dy,dx),-u_frame.camFwdFov.xyz);if(dot(N,-p0)<0.0){N=-N;}
let wr=clamp(max(u_frame.ssaoParams.w,0.045)*max(lz,0.5)*4.5,0.12,2.2);let invWr=1.0/max(wr,1e-4);
let sr=clamp((wr/max(lz,1e-4))*(vp.y*0.5/max(length(u_frame.camUpFar.xyz),0.1)),8.0,72.0);
let ig=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715))));
let ig2=fract(ig*17.31+0.37);let gi=u_frame.ssaoParams.z>0.001;
var occ=0.0;var bs=vec3f(0.0);
for(var sl=0u;sl<4u;sl++){
  let ag=(f32(sl)+ig)*(PI*0.25);let dir=vec2f(cos(ag),sin(ag));
  for(var sd=0u;sd<2u;sd++){
    let sgn=select(-1.0,1.0,sd==0u);var mxH=0.0;
    for(var st=1u;st<=4u;st++){
      let fr=(f32(st)-0.5+0.45*ig2)*0.25;let rPx=max(1.5,sr*fr);
      let sp=clamp(fp+vec2i(round(dir*(sgn*rPx))),vec2i(0),mx);
      if(sp.x==fp.x&&sp.y==fp.y){continue;}
      let dS=textureLoad(dT,sp,0);if(dS<=1e-6){continue;}
      let su=(vec2f(sp)+0.5)*iv;let v=vpZ(su,rzLin(dS,np,fpl))-p0;let d2=dot(v,v);
      let id=inverseSqrt(max(d2,1e-8));let ds=d2*id;
      if(ds<wr*1.65){
        let sh=dot(v,N)*id;
        let rn=ds*invWr*0.6;let fo=clamp(1.0-rn*rn,0.0,1.0);
        let h=max(sh-0.04,0.0)*fo;
        if(h>mxH){mxH=h;}
        if(gi&&sh>0.1){let ba=smoothstep(wr*0.15,wr*0.45,ds)*fo*(sh-0.08);
          if(ba>1e-4){let rc=max(textureSampleLevel(cT,sL,su,0.0).rgb,vec3f(0.0));bs+=rc/(1.0+dot(rc,vec3f(0.2126,0.7152,0.0722))*1.15)*ba;}}
      }
    }
    occ+=mxH;
  }
}
let ao=clamp(1.0-occ*(1.95/8.0),0.08,1.0);
return vec4f(bs*(0.16/4.0),ao);}`;

export const SSAO_BLUR_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var sT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_depth_2d;@group(0)@binding(3)var<uniform>uB:vec4f;@group(0)@binding(4)var sL:sampler;${POST_VS}
@fragment fn fs_ssao_blur(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;
let d0=textureLoad(dT,clamp(vec2i(i.uv*vp),vec2i(0),mx),0);if(d0<=1e-6){return vec4f(0.0,0.0,0.0,1.0);}let z0=rzLin(d0,np,fp);let iz=1.0/max(z0*0.03,0.005);
var wt=array<f32,9>(0.0285,0.0672,0.124,0.179,0.2026,0.179,0.124,0.0672,0.0285);var sm=vec4f(0.0);var ws=0.0;
for(var k=-4;k<=4;k++){let su=clamp(i.uv+uB.xy*(f32(k)*1.35),vec2f(0.001),vec2f(0.999));let dS=textureLoad(dT,clamp(vec2i(su*vp),vec2i(0),mx),0);
let w=wt[k+4]*exp(-abs(select(fp,rzLin(dS,np,fp),dS>1e-6)-z0)*iz);sm+=textureSampleLevel(sT,sL,su,0.0)*w;ws+=w;}return sm/max(ws,1e-4);}`;

export const BLOOM_WGSL = `struct BU{td:vec4f,pm:vec4f};@group(0)@binding(0)var<uniform>u:BU;@group(0)@binding(1)var sT:texture_2d<f32>;@group(0)@binding(2)var sL:sampler;${POST_VS}
fn lm(c:vec3f)->f32{return dot(c,vec3f(0.2126,0.7152,0.0722));}
@fragment fn fs_bloom_bright(i:PostOut)->@location(0)vec4f{let d=u.td.xy*0.75;
let c0=max(textureSampleLevel(sT,sL,i.uv+vec2f(-d.x,-d.y),0.0).rgb,vec3f(0.0));let c1=max(textureSampleLevel(sT,sL,i.uv+vec2f(d.x,-d.y),0.0).rgb,vec3f(0.0));
let c2=max(textureSampleLevel(sT,sL,i.uv+vec2f(-d.x,d.y),0.0).rgb,vec3f(0.0));let c3=max(textureSampleLevel(sT,sL,i.uv+vec2f(d.x,d.y),0.0).rgb,vec3f(0.0));
let w0=1.0/(1.0+lm(c0));let w1=1.0/(1.0+lm(c1));let w2=1.0/(1.0+lm(c2));let w3=1.0/(1.0+lm(c3));let c=(c0*w0+c1*w1+c2*w2+c3*w3)/max(w0+w1+w2+w3,1e-4);
let br=max(c.r,max(c.g,c.b));let k=max(u.pm.x*u.pm.y,1e-4);let sf=clamp(br-u.pm.x+k,0.0,2.0*k);
return vec4f(min(c*clamp(max((sf*sf)/(4.0*k),br-u.pm.x)/max(br,1e-4),0.0,1.0),vec3f(18.0)),1.0);}
@fragment fn fs_bloom_down(i:PostOut)->@location(0)vec4f{let o=u.td.xy*max(u.pm.z,1.0);let lo=vec2f(0.001);let hi=vec2f(0.999);
let s=textureSampleLevel(sT,sL,i.uv,0.0).rgb*4.0+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(-o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(-o.x,o.y),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(o.x,o.y),lo,hi),0.0).rgb;return vec4f(max(s*0.125,vec3f(0.0)),1.0);}
@fragment fn fs_bloom_up(i:PostOut)->@location(0)vec4f{let o=u.td.xy*max(u.pm.z,0.5);let lo=vec2f(0.001);let hi=vec2f(0.999);
let s=textureSampleLevel(sT,sL,clamp(i.uv+vec2f(-o.x*2.0,0.0),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(o.x*2.0,0.0),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(0.0,-o.y*2.0),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(0.0,o.y*2.0),lo,hi),0.0).rgb+(textureSampleLevel(sT,sL,clamp(i.uv+vec2f(-o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(-o.x,o.y),lo,hi),0.0).rgb+textureSampleLevel(sT,sL,clamp(i.uv+vec2f(o.x,o.y),lo,hi),0.0).rgb)*2.0;return vec4f(max(s*(0.58/12.0),vec3f(0.0)),0.42);}`;

export const SSR_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var cT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_depth_2d;@group(0)@binding(3)var sL:sampler;${POST_VS}
fn unpW(uv:vec2f,dz:f32)->vec3f{let h=u_frame.invViewProj*vec4f(uv.x*2.0-1.0,1.0-uv.y*2.0,dz,1.0);return h.xyz/max(h.w,1e-6);}
fn prjS(wp:vec3f)->vec3f{let h=u_frame.viewProj*vec4f(wp,1.0);let iw=1.0/max(h.w,1e-6);return vec3f(h.x*iw*0.5+0.5,0.5-h.y*iw*0.5,h.z*iw);}
@fragment fn fs_ssr(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);
let d0=textureLoad(dT,fp,0);if(d0<=1e-6){return vec4f(0.0);}
let c0=textureLoad(cT,fp,0);if(c0.a<0.02){return vec4f(0.0);}
let iv=u_frame.viewport.zw;let u0=(vec2f(fp)+0.5)*iv;let wp0=unpW(u0,d0);
let dL=textureLoad(dT,max(fp-vec2i(1,0),vec2i(0)),0);let dR=textureLoad(dT,min(fp+vec2i(1,0),mx),0);let dU=textureLoad(dT,max(fp-vec2i(0,1),vec2i(0)),0);let dD=textureLoad(dT,min(fp+vec2i(0,1),mx),0);
let dx=select(wp0-unpW(u0-vec2f(iv.x,0.0),dL),unpW(u0+vec2f(iv.x,0.0),dR)-wp0,abs(dR-d0)<abs(dL-d0));
let dy=select(wp0-unpW(u0-vec2f(0.0,iv.y),dU),unpW(u0+vec2f(0.0,iv.y),dD)-wp0,abs(dD-d0)<abs(dU-d0));
let V=safeNormalize(u_frame.camPosTime.xyz-wp0,vec3f(0.0,0.0,1.0));var N=safeNormalize(cross(dy,dx),V);if(dot(N,V)<0.0){N=-N;}
let R=reflect(-V,N);let camD=length(u_frame.camPosTime.xyz-wp0);let rLen=clamp(camD*2.2,6.0,64.0);
let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;
let pStart=wp0+N*max(camD*0.008,0.025);
let j0=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715)))+f32(u_frame.modeParams.w&15u)*0.61803399);
var hit=false;var hitUv=vec2f(0.0);var tPrev=0.0;var tCur=0.0;
for(var st=0u;st<24u;st++){let f=(f32(st)+0.35+0.65*j0)/24.0;let t=f*f*rLen;let sp=prjS(pStart+R*t);
if(sp.x<=0.002||sp.x>=0.998||sp.y<=0.002||sp.y>=0.998||sp.z<=1e-5||sp.z>=0.9999){break;}
let sz=textureLoad(dT,clamp(vec2i(sp.xy*vp),vec2i(0),mx),0);
if(sz>1e-6){let rz=rzLin(sp.z,np,fpl);let gz=rzLin(sz,np,fpl);let diff=rz-gz;let thk=max(0.22,gz*0.055+t*0.03);
if(diff>0.0&&diff<thk){tCur=t;hit=true;hitUv=sp.xy;break;}}
tPrev=t;}
if(!hit){return vec4f(0.0);}
var lo=tPrev;var hi=tCur;
for(var bi=0u;bi<5u;bi++){let md=0.5*(lo+hi);let sp=prjS(pStart+R*md);let sz=textureLoad(dT,clamp(vec2i(sp.xy*vp),vec2i(0),mx),0);
let rz=rzLin(sp.z,np,fpl);let gz=select(fpl,rzLin(sz,np,fpl),sz>1e-6);
if(rz>=gz){hi=md;hitUv=sp.xy;}else{lo=md;}}
let edge=smoothstep(0.0,0.12,min(min(hitUv.x,1.0-hitUv.x),min(hitUv.y,1.0-hitUv.y)));
let fres=0.18+0.82*pow(clamp(1.0-max(dot(N,V),0.0),0.0,1.0),4.0);
let col=clamp(textureSampleLevel(cT,sL,hitUv,0.0).rgb,vec3f(0.0),vec3f(14.0));
return vec4f(col,clamp(edge*fres*c0.a,0.0,1.0));}`;

export const TAA_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var curT:texture_2d<f32>;@group(0)@binding(2)var histT:texture_2d<f32>;@group(0)@binding(3)var dT:texture_depth_2d;@group(0)@binding(4)var ssrT:texture_2d<f32>;@group(0)@binding(5)var sL:sampler;${POST_VS}
fn rgbToYCoCg(c:vec3f)->vec3f{return vec3f(0.25*c.r+0.5*c.g+0.25*c.b,0.5*c.r-0.5*c.b,-0.25*c.r+0.5*c.g-0.25*c.b);}
fn yCoCgToRgb(y:vec3f)->vec3f{return max(vec3f(y.x+y.y-y.z,y.x+y.z,y.x-y.y-y.z),vec3f(0.0));}
fn tMap(c:vec3f)->vec3f{return c/(1.0+dot(c,vec3f(0.2126,0.7152,0.0722)));}
fn tInv(c:vec3f)->vec3f{return c/max(1.0-dot(c,vec3f(0.2126,0.7152,0.0722)),0.005);}
fn sampleCatmullRom(uv:vec2f,sz:vec2f,iv:vec2f)->vec3f{
let sp=uv*sz;let tc=floor(sp-0.5)+0.5;let f=sp-tc;let f2=f*f;let f3=f2*f;
let w0=f2-0.5*(f3+f);let w1=1.5*f3-2.5*f2+1.0;let w3=0.5*(f3-f2);let w2=1.0-w0-w1-w3;
let w12=w1+w2;let t0=(tc-1.0)*iv;let t3=(tc+2.0)*iv;let t12=(tc+w2/max(w12,vec2f(1e-5)))*iv;
var o=vec3f(0.0);
o+=textureSampleLevel(histT,sL,vec2f(t12.x,t0.y),0.0).rgb*(w12.x*w0.y);
o+=textureSampleLevel(histT,sL,vec2f(t0.x,t12.y),0.0).rgb*(w0.x*w12.y);
o+=textureSampleLevel(histT,sL,vec2f(t12.x,t12.y),0.0).rgb*(w12.x*w12.y);
o+=textureSampleLevel(histT,sL,vec2f(t3.x,t12.y),0.0).rgb*(w3.x*w12.y);
o+=textureSampleLevel(histT,sL,vec2f(t12.x,t3.y),0.0).rgb*(w12.x*w3.y);
return max(o/max(w12.x*w0.y+w0.x*w12.y+w12.x*w12.y+w3.x*w12.y+w12.x*w3.y,1e-4),vec3f(0.0));}
@fragment fn fs_taa(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let iv=u_frame.viewport.zw;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.clip.xy),vec2i(0),mx);
let cRaw=textureLoad(curT,fp,0);var cur=max(cRaw.rgb,vec3f(0.0));
if(u_frame.postParams.x>0.001){let sr=textureSampleLevel(ssrT,sL,i.uv,0.0);let sw=clamp(sr.a*u_frame.postParams.x,0.0,0.85);cur=mix(cur,cur*0.45+sr.rgb,sw);}
if(u_frame.postParams.y>=0.99||u_frame.modeParams.y!=0u){return vec4f(cur,cRaw.a);}
var bestD=textureLoad(dT,fp,0);var bestP=fp;
for(var oy=-1;oy<=1;oy++){for(var ox=-1;ox<=1;ox++){let q=clamp(fp+vec2i(ox,oy),vec2i(0),mx);let dz=textureLoad(dT,q,0);if(dz>bestD){bestD=dz;bestP=q;}}}
let uCur=(vec2f(fp)+0.5)*iv;let uBest=(vec2f(bestP)+0.5)*iv;
let ndcBest=vec2f(uBest.x*2.0-1.0,1.0-uBest.y*2.0)+u_frame.postParams.zw;
let wpH=u_frame.invViewProj*vec4f(ndcBest,max(bestD,1e-6),1.0);
let prevH=u_frame.prevViewProj*vec4f(wpH.xyz/max(wpH.w,1e-6),1.0);
let pBest=vec2f((prevH.x/max(prevH.w,1e-6))*0.5+0.5,0.5-(prevH.y/max(prevH.w,1e-6))*0.5);
let pUv=uCur+(pBest-uBest);
if(prevH.w<=1e-5||pUv.x<=0.001||pUv.x>=0.999||pUv.y<=0.001||pUv.y>=0.999){return vec4f(cur,cRaw.a);}
var m1=vec3f(0.0);var m2=vec3f(0.0);
for(var oy=-1;oy<=1;oy++){for(var ox=-1;ox<=1;ox++){let q=clamp(fp+vec2i(ox,oy),vec2i(0),mx);var s=max(textureLoad(curT,q,0).rgb,vec3f(0.0));
if(u_frame.postParams.x>0.001){let sr=textureSampleLevel(ssrT,sL,(vec2f(q)+0.5)*iv,0.0);s=mix(s,s*0.45+sr.rgb,clamp(sr.a*u_frame.postParams.x,0.0,0.85));}
let yc=rgbToYCoCg(tMap(s));m1+=yc;m2+=yc*yc;}}
m1*=1.0/9.0;let sig=sqrt(max(m2*(1.0/9.0)-m1*m1,vec3f(0.0)));let mnC=m1-sig*1.25;let mxC=m1+sig*1.25;
let histC=yCoCgToRgb(clamp(rgbToYCoCg(tMap(sampleCatmullRom(pUv,vp,iv))),mnC,mxC));
let curM=tMap(cur);let blended=tInv(mix(histC,curM,clamp(u_frame.postParams.y,0.04,0.5)));
return vec4f(max(blended,vec3f(0.0)),cRaw.a);}`;

// Standard AgX tone mapping (matches WebGL2 & Three.js r187 AgX without extra shadow crush, GPU-32)
export const COMPOSITE_AGX_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var hT:texture_2d<f32>;@group(0)@binding(2)var bT:texture_2d<f32>;@group(0)@binding(3)var sL:sampler;@group(0)@binding(4)var aT:texture_2d<f32>;@group(0)@binding(5)var ssrT:texture_2d<f32>;${POST_VS}
fn lm(c:vec3f)->f32{return dot(c,vec3f(0.2126,0.7152,0.0722));}
fn agx(ci:vec3f)->vec3f{let c=max(ci,vec3f(0.0));var v=vec3f(dot(vec3f(0.84248,0.07843,0.07922),c),dot(vec3f(0.04233,0.87847,0.07917),c),dot(vec3f(0.04238,0.07843,0.87914),c));
v=(clamp(log2(max(v,vec3f(1e-6))),vec3f(-12.47393),vec3f(4.026069))+12.47393)/16.5;let v2=v*v;let v4=v2*v2;v=15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+0.4298*v2+0.1191*v-0.00232;
return clamp(vec3f(dot(vec3f(1.19688,-0.09802,-0.09903),v),dot(vec3f(-0.0529,1.1519,-0.09896),v),dot(vec3f(-0.05297,-0.09804,1.15107),v)),vec3f(0.0),vec3f(1.0));}
@fragment fn fs_composite(i:PostOut)->@location(0)vec4f{var h=max(textureSampleLevel(hT,sL,i.uv,0.0).rgb,vec3f(0.0));let a=u_frame.modeParams.y;
if(a!=0u){let x=clamp(h,vec3f(0.0),vec3f(1.0));return vec4f(select(x,select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308)),a==1u),1.0);}
if(u_frame.ssaoParams.x>0.5){let sa=textureSampleLevel(aT,sL,i.uv,0.0);h*=mix(1.0,clamp(sa.a,0.0,1.0),u_frame.ssaoParams.y*(1.0-smoothstep(0.85,2.6,lm(h))));h+=max(sa.rgb,vec3f(0.0))*u_frame.ssaoParams.z;}
if(u_frame.postParams.x>0.001&&u_frame.postParams.y<=0.001){let sr=textureSampleLevel(ssrT,sL,i.uv,0.0);h=mix(h,h*0.45+sr.rgb,clamp(sr.a*u_frame.postParams.x,0.0,0.85));}
if(u_frame.renderParams.y>0.001){h+=max(textureSampleLevel(bT,sL,i.uv,0.0).rgb,vec3f(0.0))*u_frame.renderParams.y;}
let v=i.uv*2.0-1.0;return vec4f(agx(h*max(u_frame.renderParams.x,0.05)*clamp(1.0-dot(v,v)*u_frame.renderParams.w,0.72,1.0)),1.0);}`;

const PICK_HDR = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(5)var<storage,read>matExt:array<vec4f>;`;
const PICK_TAIL = `struct PO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32,@location(1)uv:vec2f,@location(2)@interpolate(flat)mid:u32,@location(3)vColA:f32};
fn pkUv(uv:vec2f,us:f32,mid:u32)->vec2f{let n=arrayLength(&matExt);if(mid*2u+1u>=n){return uv*us;}let e0=matExt[mid*2u];let e1=matExt[mid*2u+1u];let su=uv.x*e0.z;let sv=uv.y*e0.w;let u=su*e1.x+sv*e1.y+e0.x;let v=-su*e1.y+sv*e1.x+e0.y;let wm=u32(round(max(e1.z,0.0)));return vec2f(wrap1(u,wm&3u),wrap1(v,(wm>>2u)&3u));}
@fragment fn fs_pick(i:PO)->@location(0)vec4u{return vec4u(i.pid,0u,0u,1u);}
@fragment fn fs_pick_cutout(i:PO)->@location(0)vec4u{let m=materials[i.mid];let c=m.optics.w;if(c>0.001){let mf=u32(round(max(m.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let l=i32(round(m.texMapping.x));var ta=1.0;if(l>=0){let uv=pkUv(i.uv,max(m.texMapping.y,0.001),i.mid);if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,uv,l,0.0).a;}else{ta=textureSampleLevel(albedoTex,texSampler,uv,l,0.0).a;}}if(ta*op*i.vColA<c){discard;}}return vec4u(i.pid,0u,0u,1u);}`;
export const PICK_MESH_WGSL = `${PICK_HDR}${G1_I}${V_COL}${PICK_TAIL}@vertex fn vs_pick_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];let m=materials[n.ids.y];return PO(u_frame.viewProj*vec4f(wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame),1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a);}`;
export const PICK_SKINNED_WGSL = `${PICK_HDR}${SKIN_G1}${SKIN_H}${PICK_TAIL}@vertex fn vs_pick_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];let m=materials[n.ids.y];let sg=evSk(v,vi);return PO(u_frame.viewProj*vec4f(wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame),1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a);}`;
export const PICK_SCATTER_WGSL = `${PICK_HDR}${G1_SC}${PICK_TAIL}@vertex fn vs_pick_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->PO{let ri=visibleIndices[ii];let r=scatterRecords[ri];let mid=r.packed.z>>16u;return PO(u_frame.viewProj*vec4f(scWp(r,uScQ(r),v.position,v.attr.z,materials[mid],u_frame),1.0),(r.packed.z&65535u)+1048576u+(ri&65535u),v.uv,mid,1.0);}`;
