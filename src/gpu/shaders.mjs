// @gelatin/engine/gpu/shaders — 100% Baseline WebGPU 1.0 Cinema WGSL Shader Suite
// Zero optional features, strict 16-byte struct alignment, Reversed-Z main pass, 2-cascade forward-Z CSM,
// half-res GTAO SSAO, 3-level Dual-Kawase bloom, GPU LBS skinning + morph targets, and live defineMaterial() PBR.

export const FRAME_UNIFORM_BYTES = 1184;
export const MATERIAL_GPU_BYTES = 160;
export const CULL_UNIFORM_BYTES = 144;
export const BLOOM_UNIFORM_BYTES = 32;
export const SSAO_BLUR_UNIFORM_BYTES = 16;
export const SKIN_META_BYTES = 32;

export const AOV_MODES = Object.freeze({
  beauty: 0,
  albedo: 1,
  normal: 2,
  roughness: 3,
  curvature: 4,
  cavity: 5,
  depth: 6,
  pickId: 7,
});

export const ENV_MODES = Object.freeze({
  coastal: 0,
  dusk: 1,
  dawn: 2,
  night: 3,
  alpine: 4,
  studio: 5,
});

// Shared 6-wave directional Gerstner spectrum (1:1 parity between JS sampleOceanHeight & WATER_WGSL)
export const OCEAN_WAVES = Object.freeze([
  Object.freeze([ 0.860,  0.510, 0.220, 26.00, 0.36, 1.00]),
  Object.freeze([ 0.340,  0.940, 0.140, 15.50, 0.32, 1.08]),
  Object.freeze([-0.580,  0.815, 0.090,  9.20, 0.26, 1.15]),
  Object.freeze([ 0.960, -0.280, 0.055,  5.40, 0.22, 1.22]),
  Object.freeze([-0.250, -0.968, 0.032,  3.10, 0.18, 1.30]),
  Object.freeze([ 0.707, -0.707, 0.018,  1.85, 0.14, 1.40]),
]);

export function sampleOceanHeight(x, z, time = 0, windSpeed = 8.0, waterLevel = 0.0) {
  const windScale = Math.max(0.15, Math.min(2.2, windSpeed / 8.0));
  const ampScale = Math.pow(windScale, 0.85);
  const spdScale = 0.7 + 0.3 * windScale;
  let y = waterLevel;
  for (let i = 0; i < OCEAN_WAVES.length; i++) {
    const wv = OCEAN_WAVES[i];
    const k = 6.283185307179586 / wv[3];
    const omega = Math.sqrt(9.81 * k) * wv[5] * spdScale;
    const phase = k * (wv[0] * x + wv[1] * z) - omega * time;
    y += wv[2] * ampScale * Math.sin(phase);
  }
  return y;
}

export function sampleOceanState(x, z, time = 0, windSpeed = 8.0, waterLevel = 0.0) {
  const windScale = Math.max(0.15, Math.min(2.2, windSpeed / 8.0));
  const ampScale = Math.pow(windScale, 0.85);
  const spdScale = 0.7 + 0.3 * windScale;
  let dispX = 0, dispY = 0, dispZ = 0, dHdx = 0, dHdz = 0;
  for (let i = 0; i < OCEAN_WAVES.length; i++) {
    const [dx, dz, a0, wl, steep, sm] = OCEAN_WAVES[i];
    const k = 6.283185307179586 / wl;
    const a = a0 * ampScale;
    const omega = Math.sqrt(9.81 * k) * sm * spdScale;
    const phase = k * (dx * x + dz * z) - omega * time;
    const s = Math.sin(phase), c = Math.cos(phase);
    dispX += (steep * a) * dx * c;
    dispZ += (steep * a) * dz * c;
    dispY += a * s;
    dHdx += k * a * dx * c;
    dHdz += k * a * dz * c;
  }
  const nLen = Math.hypot(-dHdx, 1.0, -dHdz) || 1.0;
  return {
    height: waterLevel + dispY,
    displacement: [dispX, dispY, dispZ],
    normal: [-dHdx / nLen, 1.0 / nLen, -dHdz / nLen],
  };
}

export const COMMON_WGSL = /* wgsl */ `
const PI:f32=3.14159265359;
const INV_PI:f32=0.31830988618;
const TWO_PI:f32=6.28318530718;
struct PointLightGpu{
posRange:vec4f,
colorPower:vec4f,
dirCos:vec4f,
spotExtra:vec4f,
};
struct FrameUniforms{
viewProj:mat4x4f,
invViewProj:mat4x4f,
shadowViewProj:mat4x4f,
camPosTime:vec4f,
camRightNear:vec4f,
camUpFar:vec4f,
camFwdFov:vec4f,
viewport:vec4f,
sunDirPower:vec4f,
sunColorAmb:vec4f,
skyZenith:vec4f,
skyHorizon:vec4f,
groundFog:vec4f,
waterWind:vec4f,
renderParams:vec4f,
modeParams:vec4u,
studioBox0Pos:vec4f,
studioBox0Col:vec4f,
studioBox1Pos:vec4f,
studioBox1Col:vec4f,
studioBox2Pos:vec4f,
studioBox2Col:vec4f,
shadowParams:vec4f,
lights:array<PointLightGpu,8>,
shadowViewProj0:mat4x4f,
shadowViewProj1:mat4x4f,
shadowCascade:vec4f,
ssaoParams:vec4f,
};
struct RenderInstanceGpu{
m0:vec4f,
m1:vec4f,
m2:vec4f,
ids:vec4u,
};
struct CompactScatterRecord{
posScale:vec4f,
packed:vec4u,
};
struct MaterialGpu{
baseColorRough:vec4f,
metalClearcoat:vec4f,
emissiveStrength:vec4f,
texMapping:vec4f,
wearCavity:vec4f,
wearColorAniso:vec4f,
anisoParams:vec4f,
optics:vec4f,
absorptionSss:vec4f,
windFlags:vec4f,
};
struct VertexIn{
@location(0)position:vec3f,
@location(1)normal:vec3f,
@location(2)uv:vec2f,
@location(3)attr:vec4f,
};
fn safeNormalize(v:vec3f,fallback:vec3f)->vec3f{
let d=dot(v,v);
return select(fallback,v*inverseSqrt(d),d>1e-10);
}
fn quatRotate(q:vec4f,v:vec3f)->vec3f{
let t=2.0*cross(q.xyz,v);
return v+q.w*t+cross(q.xyz,t);
}
fn unpackScatterQuat(rec:CompactScatterRecord)->vec4f{
let qxy=unpack2x16snorm(rec.packed.x);
let qzw=unpack2x16snorm(rec.packed.y);
let q=vec4f(qxy.x,qxy.y,qzw.x,qzw.y);
let l2=dot(q,q);
return select(vec4f(0.0,0.0,0.0,1.0),q*inverseSqrt(l2),l2>1e-8);
}
fn transformInstancePos(inst:RenderInstanceGpu,p:vec3f)->vec3f{
let p4=vec4f(p,1.0);
return vec3f(dot(inst.m0,p4),dot(inst.m1,p4),dot(inst.m2,p4));
}
fn transformInstanceNormal(inst:RenderInstanceGpu,n:vec3f)->vec3f{
let r0=inst.m0.xyz;
let r1=inst.m1.xyz;
let r2=inst.m2.xyz;
let c0=cross(r1,r2);
let c1=cross(r2,r0);
let c2=cross(r0,r1);
let detSign=select(1.0,-1.0,dot(r0,c0)<0.0);
return safeNormalize(vec3f(dot(c0,n),dot(c1,n),dot(c2,n))*detSign,vec3f(0.0,1.0,0.0));
}
fn applyWindSway(worldPos:vec3f,windFactor:f32,amp:f32,freq:f32,seedPhase:f32,frame:FrameUniforms)->vec3f{
let w=windFactor*amp;
if(w<=1e-5){return worldPos;}
let t=frame.camPosTime.w*max(freq,0.4)*(0.65+0.055*frame.waterWind.y);
let dir=safeNormalize(vec3f(frame.waterWind.z,0.0,frame.waterWind.w),vec3f(0.85,0.0,0.52));
let perp=vec3f(-dir.z,0.0,dir.x);
let spatial=dot(worldPos.xz,dir.xz)*0.22+seedPhase*TWO_PI;
let gust=sin(t*1.15+spatial)*0.65+sin(t*2.45+spatial*1.9+worldPos.y*0.5)*0.35;
let flutter=sin(t*5.7+worldPos.x*2.3+worldPos.z*1.7+seedPhase*13.0)*0.18;
let windMag=clamp(frame.waterWind.y*0.11,0.15,2.5);
let disp=(dir*(gust+0.22)+perp*flutter)*(w*windMag);
return worldPos+vec3f(disp.x,-abs(gust)*w*0.12*windMag,disp.z);
}
fn reversedZToLinearDepth(depthRz:f32,nearP:f32,farP:f32)->f32{
return(farP*nearP)/max(nearP+depthRz*(farP-nearP),1e-6);
}
fn hash12(p:vec2f)->f32{
var p3=fract(vec3f(p.xyx)*0.1031);
p3+=dot(p3,p3.yzx+33.33);
return fract((p3.x+p3.y)*p3.z);
}
fn hash13(p3In:vec3f)->f32{
var p3=fract(p3In*0.1031);
p3+=dot(p3,p3.zyx+31.32);
return fract((p3.x+p3.y)*p3.z);
}
fn vnoise2(p:vec2f)->f32{
let i=floor(p);
let f=p-i;
let u=f*f*(3.0-2.0*f);
let a=hash12(i);
let b=hash12(i+vec2f(1.0,0.0));
let c=hash12(i+vec2f(0.0,1.0));
let d=hash12(i+vec2f(1.0,1.0));
return mix(mix(a,b,u.x),mix(c,d,u.x),u.y);
}
fn fbm2(pIn:vec2f)->f32{
var p=pIn;
var sum=0.0;
var amp=0.5;
for(var i=0u;i<5u;i++){
sum+=vnoise2(p)*amp;
p=mat2x2f(0.80,-0.60,0.60,0.80)*p*2.04+vec2f(13.7,9.2);
amp*=0.5;
}
return sum;
}
fn pcgHash(v:u32)->u32{
let state=v*747796405u+2891336453u;
let word=((state>>((state>>28u)+4u))^ state)*277803737u;
return(word>>22u)^ word;
}
fn pickIdToColor(id:u32)->vec3f{
if(id==0u){return vec3f(0.04,0.05,0.07);}
let h=pcgHash(id*2654435761u+17u);
return 0.18+0.82*vec3f(f32(h & 255u),f32((h>>8u)& 255u),f32((h>>16u)& 255u))/255.0;
}
fn evalStudioBackdrop(dir:vec3f,frame:FrameUniforms,includeSoftboxCards:bool)->vec3f{
let y=clamp(dir.y,-1.0,1.0);
var col=mix(vec3f(0.045,0.052,0.068),vec3f(0.018,0.022,0.030),pow(max(y,0.0),0.55));
col=mix(col,vec3f(0.014,0.016,0.021),smoothstep(0.04,-0.35,y));
col+=vec3f(0.028,0.034,0.046)*pow(max(1.0-abs(y-0.06)*2.1,0.0),3.0);
if(includeSoftboxCards){
var boxesPos=array<vec4f,3>(frame.studioBox0Pos,frame.studioBox1Pos,frame.studioBox2Pos);
var boxesCol=array<vec4f,3>(frame.studioBox0Col,frame.studioBox1Col,frame.studioBox2Col);
for(var i=0u;i<3u;i++){
let bDir=safeNormalize(boxesPos[i].xyz,vec3f(0.0,1.0,0.0));
let power=boxesPos[i].w;
if(power<=0.001){continue;}
let upRef=select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(bDir.y)>0.94);
let bx=normalize(cross(upRef,bDir));
let by=cross(bDir,bx);
let cosA=dot(dir,bDir);
if(cosA>0.05){
let proj=dir/max(cosA,0.05)-bDir;
let hw=max(boxesCol[i].w,0.08);
let hh=hw*0.55;
let dx=abs(dot(proj,bx))-hw;
let dy=abs(dot(proj,by))-hh;
let rectEdge=smoothstep(0.06,-0.02,max(dx,dy));
let edgeGrad=1.0-0.25*clamp(length(vec2f(dot(proj,bx)/hw,dot(proj,by)/hh)),0.0,1.0);
col+=boxesCol[i].rgb*(power*0.85*rectEdge*edgeGrad);
}
}
}
return col;
}
fn evalAtmosphereBase(dir:vec3f,frame:FrameUniforms)->vec3f{
let sunDir=safeNormalize(frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let cosTheta=clamp(dot(dir,sunDir),-1.0,1.0);
let y=max(dir.y,0.0);
let sunElev=clamp(sunDir.y,-0.2,1.0);
var sky=mix(frame.skyZenith.rgb,frame.skyHorizon.rgb,pow(1.0-y,3.2));
let lowSun=smoothstep(0.42,-0.05,sunElev);
let horizonGlow=pow(1.0-y,6.0)*pow(max(cosTheta*0.5+0.5,0.0),3.0);
sky+=frame.sunColorAmb.rgb*(0.55*lowSun*horizonGlow+0.14*pow(1.0-y,4.0));
let g=0.78;
let g2=g*g;
let denom=max(1.0+g2-2.0*g*cosTheta,0.008);
let mie=(1.0-g2)/(4.0*PI*denom*sqrt(denom));
let mieWeight=select(0.055,0.015,frame.modeParams.x==3u);
sky+=frame.sunColorAmb.rgb*(mie*mieWeight*max(frame.sunDirPower.w*0.32,0.25));
if(dir.y<0.0){
let downT=smoothstep(0.0,-0.35,dir.y);
sky=mix(sky,frame.groundFog.rgb*max(frame.sunColorAmb.w,0.2),downT);
}
return max(sky,vec3f(0.0));
}
fn evalSkyRadiance(dirIn:vec3f,frame:FrameUniforms,withCloudsAndSun:bool)->vec3f{
let dir=safeNormalize(dirIn,vec3f(0.0,1.0,0.0));
if(frame.modeParams.x==5u){
return evalStudioBackdrop(dir,frame,withCloudsAndSun);
}
var col=evalAtmosphereBase(dir,frame);
let sunDir=safeNormalize(frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let cosTheta=clamp(dot(dir,sunDir),-1.0,1.0);
if(withCloudsAndSun){
if(frame.modeParams.x==3u){
if(dir.y>0.01){
let h=hash13(floor(dir*260.0));
if(h>0.9965){
let twinkle=0.65+0.35*sin(frame.camPosTime.w*2.5+h*400.0);
let starBri=pow((h-0.9965)/0.0035,2.0)*2.6*twinkle*smoothstep(0.02,0.22,dir.y);
col+=mix(vec3f(0.75,0.85,1.0),vec3f(1.0,0.92,0.80),fract(h*97.0))*starBri;
}
}
col+=vec3f(0.78,0.86,1.0)*(smoothstep(0.9991,0.99965,cosTheta)*4.5+pow(max(cosTheta,0.0),48.0)*0.28);
}else{
let sunDisc=smoothstep(0.99935,0.99982,cosTheta);
let sunCorona=pow(max(cosTheta,0.0),220.0)*2.2;
col+=frame.sunColorAmb.rgb*(sunDisc*28.0+sunCorona)*max(frame.sunDirPower.w*0.35,0.4);
}
let coverage=frame.skyZenith.w;
if(coverage>0.01&&dir.y>0.015){
let cloudHeight=1.0/(dir.y+0.14);
let windOff=vec2f(frame.waterWind.z,frame.waterWind.w)*(frame.camPosTime.w*0.014*max(frame.waterWind.y*0.12,0.25));
let cuv=dir.xz*cloudHeight*0.42+windOff;
let baseN=fbm2(cuv);
let detailN=fbm2(cuv*2.6+vec2f(baseN*0.8,-baseN*0.6));
let threshold=mix(0.72,0.30,coverage);
let density=smoothstep(threshold,threshold+0.36,baseN*0.72+detailN*0.28);
if(density>0.001){
let shadowD=smoothstep(threshold,threshold+0.38,fbm2(cuv+sunDir.xz*0.16));
let lit=exp(-shadowD*1.9);
let silver=pow(max(cosTheta,0.0),6.0)*1.35*(1.0-density*0.45);
let cloudSun=frame.sunColorAmb.rgb*(max(frame.sunDirPower.w*0.38,0.18)*(0.45+0.85*lit+silver));
let cloudAmb=mix(frame.skyHorizon.rgb,frame.skyZenith.rgb,0.45)*(0.45+0.35*max(frame.sunColorAmb.w,0.3));
col=mix(col,cloudAmb+cloudSun,density*smoothstep(0.015,0.20,dir.y)*0.86);
}
}
}
return col;
}
fn applyAerialFog(color:vec3f,worldPos:vec3f,frame:FrameUniforms)->vec3f{
if(frame.modeParams.x==5u||frame.skyHorizon.w<=1e-5){return color;}
let toFrag=worldPos-frame.camPosTime.xyz;
let dist=length(toFrag);
let rayDir=toFrag/max(dist,1e-4);
let heightFactor=exp(-max(worldPos.y-frame.waterWind.x,0.0)*max(frame.groundFog.w,0.002));
let fogT=clamp(1.0-exp(-dist*frame.skyHorizon.w*(0.35+0.65*heightFactor)),0.0,0.96);
let fogSky=evalSkyRadiance(vec3f(rayDir.x,max(rayDir.y,0.005),rayDir.z),frame,false);
return mix(color,fogSky,fogT);
}
fn fresnelSchlick(cosTheta:f32,F0:vec3f)->vec3f{
let x=clamp(1.0-cosTheta,0.0,1.0);
let x2=x*x;
return F0+(vec3f(1.0)-F0)*(x2*x2*x);
}
fn fresnelDielectric(cosI:f32,ior:f32)->f32{
let c=clamp(cosI,0.0,1.0);
let g2=ior*ior-1.0+c*c;
if(g2<=0.0){return 1.0;}
let g=sqrt(g2);
let a=(g-c)/(g+c);
let b=(c*(g+c)-1.0)/max(c*(g-c)+1.0,1e-5);
return clamp(0.5*a*a*(1.0+b*b),0.0,1.0);
}
fn D_GGX(NdotH:f32,a:f32)->f32{
let a2=a*a;
let d=NdotH*NdotH*(a2-1.0)+1.0;
return a2/max(PI*d*d,1e-7);
}
fn V_SmithGGX(NdotV:f32,NdotL:f32,a:f32)->f32{
let a2=a*a;
let ggxV=NdotL*sqrt(NdotV*NdotV*(1.0-a2)+a2);
let ggxL=NdotV*sqrt(NdotL*NdotL*(1.0-a2)+a2);
return 0.5/max(ggxV+ggxL,1e-5);
}
fn D_GGX_Aniso(TdotH:f32,BdotH:f32,NdotH:f32,ax:f32,ay:f32)->f32{
let a2=ax*ay;
let v=vec3f(ay*TdotH,ax*BdotH,a2*NdotH);
let w2=a2/max(dot(v,v),1e-7);
return a2*w2*w2*INV_PI;
}
fn V_SmithGGX_Aniso(TdotV:f32,BdotV:f32,NdotV:f32,TdotL:f32,BdotL:f32,NdotL:f32,ax:f32,ay:f32)->f32{
let lambdaV=NdotL*length(vec3f(ax*TdotV,ay*BdotV,NdotV));
let lambdaL=NdotV*length(vec3f(ax*TdotL,ay*BdotL,NdotL));
return 0.5/max(lambdaV+lambdaL,1e-5);
}
fn envBrdfApprox(F0:vec3f,rough:f32,NdotV:f32)->vec3f{
let r=rough*vec4f(-1.0,-0.0275,-0.572,0.022)+vec4f(1.0,0.0425,1.04,-0.04);
let a004=min(r.x*r.x,exp2(-9.28*NdotV))*r.x+r.y;
let AB=vec2f(-1.04,1.04)*a004+r.zw;
return F0*AB.x+vec3f(AB.y);
}
fn evalDirectBRDF(
N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,
albedo:vec3f,rough:f32,metal:f32,
aniso:f32,clearcoat:f32,coatRough:f32,sssWrap:f32
)->vec3f{
let NdotL=max(dot(N,L),0.0);
let NdotV=max(dot(N,V),1e-4);
var out=vec3f(0.0);
if(NdotL>0.0){
let H=safeNormalize(V+L,N);
let NdotH=max(dot(N,H),0.0);
let VdotH=max(dot(V,H),0.0);
let F0=mix(vec3f(0.04),albedo,metal);
let F=fresnelSchlick(VdotH,F0);
let a=max(rough*rough,0.0025);
var spec=vec3f(0.0);
if(abs(aniso)>0.02){
let ax=clamp(a*(1.0+aniso),0.003,1.0);
let ay=clamp(a*(1.0-aniso),0.003,1.0);
spec=F*(D_GGX_Aniso(dot(T,H),dot(B,H),NdotH,ax,ay)*V_SmithGGX_Aniso(dot(T,V),dot(B,V),NdotV,dot(T,L),dot(B,L),NdotL,ax,ay));
}else{
spec=F*(D_GGX(NdotH,a)*V_SmithGGX(NdotV,NdotL,a));
}
let diff=(vec3f(1.0)-F)*(1.0-metal)*albedo*INV_PI;
var layer=(diff+spec)*NdotL;
if(clearcoat>0.005){
let ca=max(coatRough*coatRough,0.0025);
let Fc=fresnelSchlick(VdotH,vec3f(0.04)).r*clearcoat;
layer=layer*(1.0-Fc*0.5)+vec3f(Fc*D_GGX(NdotH,ca)*V_SmithGGX(NdotV,NdotL,ca)*NdotL);
}
out+=layer;
}
if(sssWrap>0.005){
let wrap=max((dot(N,L)+0.55)/1.55,0.0);
let backLit=pow(max(dot(V,-L),0.0),3.0)*0.65;
out+=albedo*(sssWrap*(wrap*0.25+backLit)*INV_PI*(1.0-metal));
}
return out;
}
fn evalStudioSoftboxes(
N:vec3f,T:vec3f,B:vec3f,V:vec3f,
albedo:vec3f,rough:f32,metal:f32,
aniso:f32,clearcoat:f32,coatRough:f32,
frame:FrameUniforms
)->vec3f{
var boxesPos=array<vec4f,3>(frame.studioBox0Pos,frame.studioBox1Pos,frame.studioBox2Pos);
var boxesCol=array<vec4f,3>(frame.studioBox0Col,frame.studioBox1Col,frame.studioBox2Col);
let R=reflect(-V,N);
var sum=vec3f(0.0);
for(var i=0u;i<3u;i++){
let L0=safeNormalize(boxesPos[i].xyz,vec3f(0.0,1.0,0.0));
let power=boxesPos[i].w;
if(power<=0.001){continue;}
let angW=clamp(boxesCol[i].w,0.06,0.85);
let centerToRay=dot(L0,R)*R-L0;
let Lrep=safeNormalize(L0+centerToRay*clamp(angW/max(length(centerToRay),1e-4),0.0,1.0),L0);
let effRough=clamp(sqrt(rough*rough+angW*0.24),0.035,1.0);
let a0=max(rough*rough,0.0025);
let a1=max(effRough*effRough,0.0025);
let normFactor=clamp((a0/a1)*1.15,0.22,1.0);
let F0=mix(vec3f(0.04),albedo,metal);
let diff=(1.0-metal)*albedo*INV_PI*(0.18+0.82*max(dot(N,L0),0.0));
let NdotLr=max(dot(N,Lrep),0.0);
let NdotV=max(dot(N,V),1e-4);
var spec=vec3f(0.0);
if(NdotLr>0.0){
let H=safeNormalize(V+Lrep,N);
let NdotH=max(dot(N,H),0.0);
let VdotH=max(dot(V,H),0.0);
let F=fresnelSchlick(VdotH,F0);
if(abs(aniso)>0.02){
let ax=clamp(a1*(1.0+aniso),0.004,1.0);
let ay=clamp(a1*(1.0-aniso),0.004,1.0);
spec=F*(D_GGX_Aniso(dot(T,H),dot(B,H),NdotH,ax,ay)*V_SmithGGX_Aniso(dot(T,V),dot(B,V),NdotV,dot(T,Lrep),dot(B,Lrep),NdotLr,ax,ay))*NdotLr*normFactor;
}else{
spec=F*(D_GGX(NdotH,a1)*V_SmithGGX(NdotV,NdotLr,a1))*NdotLr*normFactor;
}
if(clearcoat>0.005){
let ca1=max(coatRough*coatRough+angW*0.16,0.004);
let Fc=fresnelSchlick(VdotH,vec3f(0.04)).r*clearcoat;
spec+=vec3f(Fc*D_GGX(NdotH,ca1)*V_SmithGGX(NdotV,NdotLr,ca1)*NdotLr*0.85);
}
}
sum+=(diff+spec)*boxesCol[i].rgb*power;
}
return sum;
}
`;

const SKIN_HELPERS_WGSL = /* wgsl */ `
struct VertexInSkinned{
@location(0)position:vec3f,
@location(1)normal:vec3f,
@location(2)uv:vec2f,
@location(3)attr:vec4f,
@location(4)joints:vec4u,
@location(5)weights:vec4f,
};
struct SkinMetaGpu{
morphWeights:vec4f,
params:vec4u,
};
struct SkinnedGeom{
pos:vec3f,
norm:vec3f,
};
fn evalSkinnedLocal(v:VertexInSkinned,vi:u32)->SkinnedGeom{
var lp=v.position;
var ln=v.normal;
let mCount=min(u_skinMeta.params.x,4u);
if(mCount>0u){
let lv=select(0u,vi-u_skinMeta.params.y,vi>=u_skinMeta.params.y);
let vStride=u_skinMeta.params.z;
let mBase=u_skinMeta.params.w;
let mw=u_skinMeta.morphWeights;
for(var t=0u;t<4u;t++){
if(t>=mCount){break;}
let w=mw[t];
if(abs(w)>1e-5){
let idx=mBase+(t*vStride+lv)*2u;
lp+=morphDeltas[idx].xyz*w;
ln+=morphDeltas[idx+1u].xyz*w;
}
}
}
let wSum=v.weights.x+v.weights.y+v.weights.z+v.weights.w;
if(wSum>1e-5){
let invW=1.0/wSum;
let maxJ=max(arrayLength(&jointMatrices),1u)-1u;
let skinMat=
jointMatrices[min(v.joints.x,maxJ)]*(v.weights.x*invW)+
jointMatrices[min(v.joints.y,maxJ)]*(v.weights.y*invW)+
jointMatrices[min(v.joints.z,maxJ)]*(v.weights.z*invW)+
jointMatrices[min(v.joints.w,maxJ)]*(v.weights.w*invW);
lp=(skinMat*vec4f(lp,1.0)).xyz;
let c0=cross(skinMat[1].xyz,skinMat[2].xyz);
let c1=cross(skinMat[2].xyz,skinMat[0].xyz);
let c2=cross(skinMat[0].xyz,skinMat[1].xyz);
let dSign=select(1.0,-1.0,dot(skinMat[0].xyz,c0)<0.0);
ln=safeNormalize((c0*ln.x+c1*ln.y+c2*ln.z)*dSign,ln);
}
return SkinnedGeom(lp,ln);
}
`;

const SHADOW_HEADER_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;
@group(0)@binding(3)var texSampler:sampler;
@group(0)@binding(4)var<uniform>u_cascade:vec4u;
struct ShadowOut{
@builtin(position)clip:vec4f,
@location(0)uv:vec2f,
@location(1)@interpolate(flat)materialId:u32,
};
fn shadowClipPos(wp:vec3f)->vec4f{
var svp=u_frame.shadowViewProj0;
if(u_cascade.x!=0u){svp=u_frame.shadowViewProj1;}
return svp*vec4f(wp,1.0);
}
@fragment
fn fs_shadow_cutout(i:ShadowOut){
let mat=materials[i.materialId];
let cutoff=mat.optics.w;
if(cutoff>0.001){
let layer=i32(round(mat.texMapping.x));
let alpha=select(1.0,textureSampleLevel(albedoTex,texSampler,i.uv,max(layer,0),0.0).a,layer>=0);
if(alpha<cutoff){discard;}
}
}
`;

export const SHADOW_WGSL = /* wgsl */ `
${SHADOW_HEADER_WGSL}
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@vertex
fn vs_shadow_mesh(v:VertexIn,@builtin(instance_index)ii:u32)->ShadowOut{
let inst=instances[ii];
let matId=inst.ids.y;
let mat=materials[matId];
var wp=transformInstancePos(inst,v.position);
wp=applyWindSway(wp,v.attr.z,mat.windFlags.x,mat.windFlags.y,f32(inst.ids.w & 1023u)*0.001,u_frame);
return ShadowOut(shadowClipPos(wp),v.uv*mat.texMapping.y,matId);
}
`;

export const SHADOW_SKINNED_WGSL = /* wgsl */ `
${SHADOW_HEADER_WGSL}
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;
@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;
@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;
${SKIN_HELPERS_WGSL}
@vertex
fn vs_shadow_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->ShadowOut{
let inst=instances[ii];
let matId=inst.ids.y;
let mat=materials[matId];
let sg=evalSkinnedLocal(v,vi);
var wp=transformInstancePos(inst,sg.pos);
wp=applyWindSway(wp,v.attr.z,mat.windFlags.x,mat.windFlags.y,f32(inst.ids.w & 1023u)*0.001,u_frame);
return ShadowOut(shadowClipPos(wp),v.uv*mat.texMapping.y,matId);
}
`;

export const SHADOW_SCATTER_WGSL = /* wgsl */ `
${SHADOW_HEADER_WGSL}
@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;
@vertex
fn vs_shadow_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->ShadowOut{
let rec=scatterRecords[ii];
let q=unpackScatterQuat(rec);
let matId=rec.packed.z>>16u;
let mat=materials[matId];
let seed=f32(rec.packed.w & 0xffffu)*(1.0/65535.0);
let bend=f32(rec.packed.w>>16u)*(1.0/65535.0);
var wp=rec.posScale.xyz+quatRotate(q,v.position*rec.posScale.w);
let windW=max(v.attr.z,bend*clamp(v.position.y*0.25,0.0,1.0));
wp=applyWindSway(wp,windW,max(mat.windFlags.x,0.14*bend),mat.windFlags.y,seed,u_frame);
return ShadowOut(shadowClipPos(wp),v.uv*mat.texMapping.y,matId);
}
`;

export const SKY_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
struct SkyOut{
@builtin(position)clip:vec4f,
@location(0)ndc:vec2f,
};
@vertex
fn vs_sky(@builtin(vertex_index)vi:u32)->SkyOut{
let p=vec2f(f32((vi<<1u)& 2u),f32(vi & 2u))*2.0-1.0;
return SkyOut(vec4f(p,0.0,1.0),p);
}
@fragment
fn fs_sky(i:SkyOut)->@location(0)vec4f{
let aov=u_frame.modeParams.y;
if(aov!=0u){
if(aov==6u){return vec4f(0.0,0.0,0.0,1.0);}
if(aov==7u){return vec4f(0.03,0.04,0.06,1.0);}
return vec4f(0.02,0.025,0.035,1.0);
}
let dir=safeNormalize(u_frame.camFwdFov.xyz+i.ndc.x*u_frame.camRightNear.xyz+i.ndc.y*u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
return vec4f(evalSkyRadiance(dir,u_frame,true),1.0);
}
`;

const PBR_SHARED_HEADER_WGSL = /* wgsl */ `
struct PbrVsOut{
@builtin(position)clip:vec4f,
@location(0)worldPos:vec3f,
@location(1)worldNorm:vec3f,
@location(2)uv:vec2f,
@location(3)attr:vec4f,
@location(4)worldRad:vec3f,
@location(5)@interpolate(flat)materialId:u32,
@location(6)@interpolate(flat)pickId:u32,
@location(7)@interpolate(flat)instSeed:f32,
};
fn sampleCascadePCF(
worldPos:vec3f,N:vec3f,fragCoord:vec2f,
svp:mat4x4f,layer:i32,normalBias:f32,depthBias:f32,filterScale:f32
)->vec2f{
let invMapSize=1.0/max(u_frame.shadowParams.x,256.0);
let NdotL=clamp(dot(N,u_frame.sunDirPower.xyz),0.0,1.0);
let slopeBias=normalBias*(1.0+1.5*(1.0-NdotL));
let sc=svp*vec4f(worldPos+N*slopeBias,1.0);
let sp=sc.xyz/max(sc.w,1e-6);
let suv=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);
let margin=min(min(suv.x,1.0-suv.x),min(suv.y,1.0-suv.y));
if(margin<=0.004||sp.z<=0.0||sp.z>=1.0){return vec2f(1.0,0.0);}
let refDepth=clamp(sp.z-depthBias*(1.0+1.2*(1.0-NdotL)),0.0,1.0);
let rotAngle=fract(52.9829189*fract(dot(fragCoord,vec2f(0.06711056,0.00583715))))*TWO_PI;
let filterRadius=filterScale*invMapSize;
var vis=0.0;
for(var i=0u;i<16u;i++){
let r=sqrt((f32(i)+0.5)/16.0)*filterRadius;
let theta=f32(i)*2.39996323+rotAngle;
let uvTap=clamp(suv+vec2f(cos(theta),sin(theta))*r,vec2f(0.001),vec2f(0.999));
vis+=textureSampleCompareLevel(shadowMap,shadowSampler,uvTap,layer,refDepth);
}
return vec2f(vis*(1.0/16.0),smoothstep(0.004,0.08,margin));
}
fn evalDirectionalShadow(worldPos:vec3f,N:vec3f,fragCoord:vec2f)->f32{
let strength=u_frame.shadowParams.w;
if(strength<=0.001){return 1.0;}
let viewDist=dot(worldPos-u_frame.camPosTime.xyz,u_frame.camFwdFov.xyz);
let splitD=u_frame.shadowCascade.x;
let blendW=max(u_frame.shadowCascade.w,0.01);
let c0DistW=1.0-smoothstep(splitD-blendW,splitD,viewDist);
var c0=vec2f(1.0,0.0);
if(c0DistW>0.001){
c0=sampleCascadePCF(worldPos,N,fragCoord,u_frame.shadowViewProj0,0,u_frame.shadowParams.y,u_frame.shadowParams.z,2.4);
}
let w0=c0.y*c0DistW;
if(w0>=0.999){
return mix(1.0,c0.x,strength);
}
let c1=sampleCascadePCF(worldPos,N,fragCoord,u_frame.shadowViewProj1,1,u_frame.shadowCascade.y,u_frame.shadowCascade.z,2.6);
let farVis=mix(1.0,c1.x,c1.y);
return mix(1.0,mix(farVis,c0.x,w0),strength);
}
fn cotangentFrame(N:vec3f,dpx:vec3f,dpy:vec3f,duvx:vec2f,duvy:vec2f)->mat3x3f{
let dp2perp=cross(dpy,N);
let dp1perp=cross(N,dpx);
let T=dp2perp*duvx.x+dp1perp*duvy.x;
let B=dp2perp*duvx.y+dp1perp*duvy.y;
let invMax=inverseSqrt(max(max(dot(T,T),dot(B,B)),1e-10));
let Tn=safeNormalize(T*invMax,select(vec3f(1.0,0.0,0.0),vec3f(0.0,0.0,1.0),abs(N.x)>0.9));
let Bn=safeNormalize(cross(N,Tn),vec3f(0.0,1.0,0.0));
return mat3x3f(Tn,Bn,N);
}
fn shadePbrSurface(
i:PbrVsOut,mat:MaterialGpu,Ng:vec3f,N:vec3f,
dpx:vec3f,dpy:vec3f,duvx:vec2f,duvy:vec2f,
albedo:vec3f,rough:f32,metal:f32,clearcoat:f32,coatRough:f32,
combinedAO:f32,emissiveCol:vec3f
)->vec4f{
let curvature=i.attr.x;
let aov=u_frame.modeParams.y;
if(aov!=0u){
if(aov==1u){return vec4f(albedo,1.0);}
if(aov==2u){return vec4f(N*0.5+0.5,1.0);}
if(aov==3u){return vec4f(vec3f(rough),1.0);}
if(aov==4u){
let cPos=clamp(curvature*2.2,0.0,1.0);
let cNeg=clamp(-curvature*2.2,0.0,1.0);
let cVis=mix(vec3f(0.18,0.20,0.24),vec3f(1.0,0.62,0.14),cPos);
return vec4f(mix(cVis,vec3f(0.12,0.48,0.95),cNeg),1.0);
}
if(aov==5u){return vec4f(vec3f(combinedAO),1.0);}
if(aov==6u){
let linD=reversedZToLinearDepth(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);
return vec4f(vec3f(clamp(1.0-log2(1.0+linD*0.18)*0.14,0.0,1.0)),1.0);
}
if(aov==7u){return vec4f(pickIdToColor(i.pickId),1.0);}
}
let aniso=clamp(mat.wearColorAniso.w,-0.95,0.95);
var T=vec3f(1.0,0.0,0.0);
var B=vec3f(0.0,0.0,1.0);
if(abs(aniso)>0.02){
let anisoMode=u32(round(max(mat.anisoParams.x,0.0)));
var rawT=vec3f(1.0,0.0,0.0);
if(anisoMode==1u){
rawT=i.worldRad-N*dot(i.worldRad,N);
}else if(anisoMode==2u){
let upA=select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(N.y)>0.95);
rawT=cross(upA,N);
}else{
rawT=cotangentFrame(Ng,dpx,dpy,duvx,duvy)[0];
}
T=safeNormalize(rawT-N*dot(rawT,N),select(vec3f(1.0,0.0,0.0),vec3f(0.0,0.0,1.0),abs(N.x)>0.9));
B=cross(N,T);
let ang=mat.anisoParams.y;
if(abs(ang)>0.001){
let ca=cos(ang);let sa=sin(ang);
let T2=T*ca+B*sa;
B=-T*sa+B*ca;
T=T2;
}
}
let V=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
let NdotV=max(dot(N,V),1e-4);
let sunDir=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let sssWrap=mat.absorptionSss.w;
let shadowVis=evalDirectionalShadow(i.worldPos,Ng,i.clip.xy);
let contactVis=mix(1.0,smoothstep(0.12,0.68,combinedAO),0.35*(1.0-max(dot(N,sunDir),0.0)));
let sunRad=u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*shadowVis*contactVis);
var radiance=evalDirectBRDF(N,T,B,V,sunDir,albedo,rough,metal,aniso,clearcoat,coatRough,sssWrap)*sunRad;
if(u_frame.modeParams.x==5u){
radiance+=evalStudioSoftboxes(N,T,B,V,albedo,rough,metal,aniso,clearcoat,coatRough,u_frame);
}
let lightCount=min(u_frame.modeParams.z,8u);
for(var li=0u;li<8u;li++){
if(li>=lightCount){break;}
let lt=u_frame.lights[li];
if(lt.spotExtra.w<0.5){continue;}
let toL=lt.posRange.xyz-i.worldPos;
let d2=dot(toL,toL);
let range=max(lt.posRange.w,0.25);
if(d2>=range*range){continue;}
let d=sqrt(max(d2,1e-4));
let L=toL/d;
let rRatio=d2/(range*range);
let win=clamp(1.0-rRatio*rRatio,0.0,1.0);
var att=(lt.colorPower.w*win*win)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
if(lt.dirCos.w>-1.5){
let spotAxis=safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0));
att*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,spotAxis));
}
if(att>1e-4){
radiance+=evalDirectBRDF(N,T,B,V,L,albedo,rough,metal,aniso,clearcoat,coatRough,sssWrap)*(lt.colorPower.rgb*att);
}
}
let ambPower=max(u_frame.sunColorAmb.w,0.05);
let F0=mix(vec3f(0.04),albedo,metal);
var diffIrr=vec3f(0.0);
if(u_frame.modeParams.x==5u){
diffIrr=mix(vec3f(0.07,0.08,0.10),vec3f(0.28,0.30,0.34),clamp(N.y*0.5+0.5,0.0,1.0));
}else{
let skyUp=evalAtmosphereBase(vec3f(N.x*0.5,max(N.y*0.7+0.3,0.08),N.z*0.5),u_frame);
let groundBounce=u_frame.groundFog.rgb*(0.28+0.35*max(sunDir.y,0.05));
diffIrr=mix(groundBounce,mix(u_frame.skyHorizon.rgb*0.72,skyUp,0.55),smoothstep(-0.35,0.85,N.y));
}
let kD=(vec3f(1.0)-fresnelSchlick(NdotV,F0))*(1.0-metal);
radiance+=kD*albedo*diffIrr*(ambPower*combinedAO);
var R=reflect(-V,N);
if(abs(aniso)>0.02){
let bentDir=select(T,B,aniso>0.0);
let bentN=safeNormalize(mix(N,safeNormalize(cross(cross(V,bentDir),bentDir),N),abs(aniso)*0.45),N);
R=reflect(-V,bentN);
}
let sharpEnv=evalSkyRadiance(R,u_frame,true);
let roughEnv=select(
evalAtmosphereBase(vec3f(R.x*0.4,max(R.y*0.4+0.25,0.05),R.z*0.4),u_frame),
vec3f(0.16,0.18,0.22),
u_frame.modeParams.x==5u
);
let specEnv=mix(sharpEnv,roughEnv,clamp(rough*rough*1.15,0.0,1.0));
let specOcclusion=clamp(pow(NdotV+combinedAO,exp2(-16.0*rough-1.0))-1.0+combinedAO,0.05,1.0);
radiance+=specEnv*envBrdfApprox(F0,rough,NdotV)*(ambPower*specOcclusion);
if(clearcoat>0.005){
let coatEnv=mix(evalSkyRadiance(reflect(-V,N),u_frame,true),roughEnv,coatRough*coatRough);
radiance+=coatEnv*envBrdfApprox(vec3f(0.04),coatRough,NdotV)*(clearcoat*ambPower*specOcclusion);
}
radiance+=emissiveCol;
radiance=applyAerialFog(radiance,i.worldPos,u_frame);
if(u_frame.modeParams.x!=5u&&u_frame.skyHorizon.w>1e-5){
let toFrag=i.worldPos-u_frame.camPosTime.xyz;
let dist=length(toFrag);
let farStart=min(u_frame.camUpFar.w*0.32,145.0);
let farEnd=min(u_frame.camUpFar.w*0.80,380.0);
let horizT=smoothstep(farStart,farEnd,dist);
if(horizT>1e-4){
let viewRay=toFrag/max(dist,1e-4);
radiance=mix(radiance,evalSkyRadiance(viewRay,u_frame,false),horizT);
}
}
return vec4f(max(radiance,vec3f(0.0)),1.0);
}
`;

const PBR_CORE_FRAG_WGSL = /* wgsl */ `
${PBR_SHARED_HEADER_WGSL}
@fragment
fn fs_pbr(i:PbrVsOut,@builtin(front_facing)isFront:bool)->@location(0)vec4f{
let dpx=dpdx(i.worldPos);
let dpy=dpdy(i.worldPos);
let duvx=dpdx(i.uv);
let duvy=dpdy(i.uv);
let mat=materials[i.materialId];
let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));
let Ng=select(Ng0,-Ng0,!isFront&&mat.windFlags.z>0.5);
let uvScale=max(mat.texMapping.y,0.001);
let layerI=i32(round(mat.texMapping.x));
let hasTex=layerI>=0;
let layerU=u32(max(layerI,0));
let triW=clamp(mat.texMapping.z,0.0,1.0);
let nrmStr=mat.texMapping.w;
var texAlb=vec4f(1.0);
var texOrm=vec4f(1.0,1.0,1.0,0.5);
var N=Ng;
if(hasTex){
if(triW<0.01){
let uv=i.uv*uvScale;
let gx=duvx*uvScale;
let gy=duvy*uvScale;
texAlb=textureSampleGrad(albedoTex,texSampler,uv,layerU,gx,gy);
let texNrm=textureSampleGrad(normalTex,texSampler,uv,layerU,gx,gy).xyz*2.0-1.0;
texOrm=textureSampleGrad(ormTex,texSampler,uv,layerU,gx,gy);
let tbn=cotangentFrame(Ng,dpx,dpy,duvx,duvy);
N=safeNormalize(tbn*vec3f(texNrm.xy*nrmStr,max(texNrm.z,0.05)),Ng);
}else{
let w0=pow(abs(Ng),vec3f(6.0));
let bw=w0/max(w0.x+w0.y+w0.z,1e-5);
let tp=i.worldPos*uvScale;
let gpx=dpx*uvScale;
let gpy=dpy*uvScale;
let triAlb=textureSampleGrad(albedoTex,texSampler,tp.zy,layerU,gpx.zy,gpy.zy)*bw.x
+textureSampleGrad(albedoTex,texSampler,tp.xz,layerU,gpx.xz,gpy.xz)*bw.y
+textureSampleGrad(albedoTex,texSampler,tp.xy,layerU,gpx.xy,gpy.xy)*bw.z;
let triOrm=textureSampleGrad(ormTex,texSampler,tp.zy,layerU,gpx.zy,gpy.zy)*bw.x
+textureSampleGrad(ormTex,texSampler,tp.xz,layerU,gpx.xz,gpy.xz)*bw.y
+textureSampleGrad(ormTex,texSampler,tp.xy,layerU,gpx.xy,gpy.xy)*bw.z;
let nX=textureSampleGrad(normalTex,texSampler,tp.zy,layerU,gpx.zy,gpy.zy).xyz*2.0-1.0;
let nY=textureSampleGrad(normalTex,texSampler,tp.xz,layerU,gpx.xz,gpy.xz).xyz*2.0-1.0;
let nZ=textureSampleGrad(normalTex,texSampler,tp.xy,layerU,gpx.xy,gpy.xy).xyz*2.0-1.0;
let tnX=vec3f(nX.xy*nrmStr+Ng.zy,abs(nX.z)*Ng.x);
let tnY=vec3f(nY.xy*nrmStr+Ng.xz,abs(nY.z)*Ng.y);
let tnZ=vec3f(nZ.xy*nrmStr+Ng.xy,abs(nZ.z)*Ng.z);
let triN=safeNormalize(vec3f(tnX.z,tnX.y,tnX.x)*bw.x+vec3f(tnY.x,tnY.z,tnY.y)*bw.y+tnZ*bw.z,Ng);
if(triW>0.99){
texAlb=triAlb;texOrm=triOrm;N=triN;
}else{
let uv=i.uv*uvScale;
let uvAlb=textureSampleGrad(albedoTex,texSampler,uv,layerU,duvx*uvScale,duvy*uvScale);
let uvOrm=textureSampleGrad(ormTex,texSampler,uv,layerU,duvx*uvScale,duvy*uvScale);
let uvNrm=textureSampleGrad(normalTex,texSampler,uv,layerU,duvx*uvScale,duvy*uvScale).xyz*2.0-1.0;
let uvN=safeNormalize(cotangentFrame(Ng,dpx,dpy,duvx,duvy)*vec3f(uvNrm.xy*nrmStr,max(uvNrm.z,0.05)),Ng);
texAlb=mix(uvAlb,triAlb,triW);
texOrm=mix(uvOrm,triOrm,triW);
N=safeNormalize(mix(uvN,triN,triW),Ng);
}
}
}
let alphaCutoff=mat.optics.w;
if(alphaCutoff>0.001&&texAlb.a<alphaCutoff){discard;}
var albedo=mat.baseColorRough.rgb*texAlb.rgb;
var rough=clamp(mat.baseColorRough.w*select(1.0,mix(0.65,1.35,texOrm.g),hasTex),0.03,0.98);
var metal=clamp(mat.metalClearcoat.x*select(1.0,mix(0.88,1.06,texOrm.b),hasTex&&mat.metalClearcoat.x>0.5),0.0,1.0);
let texAO=mix(1.0,texOrm.r,clamp(mat.wearCavity.w,0.0,1.0));
if(i.instSeed>0.001){
albedo*=mix(vec3f(0.86,0.92,0.84),vec3f(1.12,1.06,0.94),i.instSeed);
}
let cavityAO=clamp(i.attr.y,0.05,1.0);
let edgeWear=clamp(i.attr.x*1.65,0.0,1.0)*mat.wearCavity.x;
if(edgeWear>0.002){
albedo=mix(albedo,mat.wearColorAniso.rgb,edgeWear*0.72);
rough=clamp(rough+mat.wearCavity.z*edgeWear,0.04,0.98);
}
let combinedAO=clamp(texAO*mix(1.0,cavityAO,clamp(mat.wearCavity.y,0.0,1.0)),0.10,1.0);
albedo*=mix(1.0,0.45+0.55*cavityAO,clamp(mat.wearCavity.y*0.55,0.0,0.85));
let mossAmt=mat.anisoParams.w;
if(mossAmt>0.005&&u_frame.modeParams.x!=5u){
let aboveSplash=smoothstep(u_frame.waterWind.x+0.65,u_frame.waterWind.x+2.2,i.worldPos.y);
let mossPatch=fbm2(i.worldPos.xz*0.35+vec2f(4.1,2.7));
let mMask=clamp(smoothstep(0.56,0.86,N.y)*aboveSplash*smoothstep(0.32,0.72,mossPatch)*mossAmt,0.0,0.85);
albedo=mix(albedo,mix(vec3f(0.055,0.125,0.042),vec3f(0.135,0.215,0.068),mossPatch),mMask);
rough=mix(rough,0.86,mMask);
metal*=(1.0-mMask);
}
var clearcoat=mat.metalClearcoat.y;
var coatRough=clamp(mat.metalClearcoat.z,0.03,0.95);
let wetStrength=mat.anisoParams.z;
if(wetStrength>0.005&&u_frame.modeParams.x!=5u){
let tideRipple=0.08*sin(u_frame.camPosTime.w*1.4+i.worldPos.x*0.4+i.worldPos.z*0.3);
let wetBand=(1.0-smoothstep(-0.15,0.52,i.worldPos.y-(u_frame.waterWind.x+tideRipple)))*wetStrength;
if(wetBand>0.005){
albedo*=mix(1.0,0.42,wetBand*(1.0-metal));
rough=mix(rough,0.10,wetBand*0.88);
clearcoat=max(clearcoat,wetBand*0.75);
coatRough=mix(coatRough,0.06,wetBand);
}
}
return shadePbrSurface(i,mat,Ng,N,dpx,dpy,duvx,duvy,albedo,rough,metal,clearcoat,coatRough,combinedAO,mat.emissiveStrength.rgb*mat.emissiveStrength.w);
}
`;

const PBR_GROUP0_BINDINGS_WGSL = /* wgsl */ `
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;
@group(0)@binding(3)var normalTex:texture_2d_array<f32>;
@group(0)@binding(4)var ormTex:texture_2d_array<f32>;
@group(0)@binding(5)var texSampler:sampler;
@group(0)@binding(6)var shadowMap:texture_depth_2d_array;
@group(0)@binding(7)var shadowSampler:sampler_comparison;
`;

const PBR_MESH_VS_WGSL = /* wgsl */ `
@vertex
fn vs_pbr_mesh(v:VertexIn,@builtin(instance_index)ii:u32)->PbrVsOut{
let inst=instances[ii];
let matId=inst.ids.y;
let mat=materials[matId];
let seed=f32(inst.ids.w & 1023u)*0.0009765625;
var wp=transformInstancePos(inst,v.position);
wp=applyWindSway(wp,v.attr.z,mat.windFlags.x,mat.windFlags.y,seed,u_frame);
let wn=transformInstanceNormal(inst,v.normal);
let ln=safeNormalize(v.normal,vec3f(0.0,1.0,0.0));
let localRad=v.position-ln*dot(v.position,ln);
let wRad=vec3f(dot(inst.m0.xyz,localRad),dot(inst.m1.xyz,localRad),dot(inst.m2.xyz,localRad));
return PbrVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,wRad,matId,inst.ids.w,0.0);
}
`;

const PBR_MESH_SKINNED_VS_WGSL = /* wgsl */ `
@vertex
fn vs_pbr_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PbrVsOut{
let inst=instances[ii];
let matId=inst.ids.y;
let mat=materials[matId];
let seed=f32(inst.ids.w & 1023u)*0.0009765625;
let sg=evalSkinnedLocal(v,vi);
var wp=transformInstancePos(inst,sg.pos);
wp=applyWindSway(wp,v.attr.z,mat.windFlags.x,mat.windFlags.y,seed,u_frame);
let wn=transformInstanceNormal(inst,sg.norm);
let ln=safeNormalize(sg.norm,vec3f(0.0,1.0,0.0));
let localRad=sg.pos-ln*dot(sg.pos,ln);
let wRad=vec3f(dot(inst.m0.xyz,localRad),dot(inst.m1.xyz,localRad),dot(inst.m2.xyz,localRad));
return PbrVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,wRad,matId,inst.ids.w,0.0);
}
`;

export const PBR_MESH_WGSL = /* wgsl */ `
${COMMON_WGSL}
${PBR_GROUP0_BINDINGS_WGSL}
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
${PBR_CORE_FRAG_WGSL}
${PBR_MESH_VS_WGSL}
`;

export const PBR_MESH_SKINNED_WGSL = /* wgsl */ `
${COMMON_WGSL}
${PBR_GROUP0_BINDINGS_WGSL}
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;
@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;
@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;
${SKIN_HELPERS_WGSL}
${PBR_CORE_FRAG_WGSL}
${PBR_MESH_SKINNED_VS_WGSL}
`;

export const PBR_SCATTER_WGSL = /* wgsl */ `
${COMMON_WGSL}
${PBR_GROUP0_BINDINGS_WGSL}
@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;
@group(1)@binding(1)var<storage,read>visibleIndices:array<u32>;
${PBR_CORE_FRAG_WGSL}
@vertex
fn vs_pbr_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->PbrVsOut{
let recIdx=visibleIndices[ii];
let rec=scatterRecords[recIdx];
let q=unpackScatterQuat(rec);
let matId=rec.packed.z>>16u;
let mat=materials[matId];
let seed=f32(rec.packed.w & 0xffffu)*(1.0/65535.0);
let bend=f32(rec.packed.w>>16u)*(1.0/65535.0);
var wp=rec.posScale.xyz+quatRotate(q,v.position*rec.posScale.w);
let windW=max(v.attr.z,bend*clamp(v.position.y*0.25,0.0,1.0));
wp=applyWindSway(wp,windW,max(mat.windFlags.x,0.14*bend),mat.windFlags.y,seed,u_frame);
let wn=safeNormalize(quatRotate(q,v.normal),vec3f(0.0,1.0,0.0));
let ln=safeNormalize(v.normal,vec3f(0.0,1.0,0.0));
let wRad=quatRotate(q,v.position-ln*dot(v.position,ln));
return PbrVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,wRad,matId,(rec.packed.z & 0xffffu)+0x100000u+(recIdx & 0xffffu),max(seed,0.01));
}
`;

/**
 * Builds a complete live PBR WGSL module embedding an authored `defineMaterial()` WGSL graph
 * (`g4_eval_material(inp: G4FieldInput) -> G4MaterialOut`) sharing the exact same bind group layouts,
 * 2-cascade CSM shadows, IBL, lighting, AOVs, and atmospheric horizon blend as built-in PBR!
 */
export function buildCustomFieldPbrWgsl(fieldWgsl, isSkinned = false) {
  const src = String(fieldWgsl || '');
  const hasInStruct = /\bstruct\s+G4FieldInput\b/.test(src);
  const hasOutStruct = /\bstruct\s+G4MaterialOut\b/.test(src);
  const preStructs =
    (!hasInStruct ? 'struct G4FieldInput { pos: vec3f, normal: vec3f, uv: vec2f, time: f32, curvature: f32, cavity: f32, thickness: f32, viewDir: vec3f, cameraPos: vec3f };\n' : '') +
    (!hasOutStruct ? 'struct G4MaterialOut { color: vec3f, roughness: f32, metallic: f32, height: f32, emissive: vec3f, clearcoat: f32 };\n' : '');
  const hasCam = !hasInStruct || /\bcameraPos\s*:/.test(src);
  const hasUni = /\bstruct\s+G4FieldUniforms\b/.test(src);
  const hasAo = /\bao\s*:/.test(src);
  const hasNormalOff = /\bnormalOffset\s*:/.test(src);
  const hasHeight = !hasOutStruct || /\bheight\s*:/.test(src);
  const hasEmissive = !hasOutStruct || /\bemissive\s*:/.test(src);
  const hasClearcoat = !hasOutStruct || /\bclearcoat\s*:/.test(src);

  const inpArgs = hasCam
    ? 'i.worldPos, Ng, i.uv, u_frame.camPosTime.w, i.attr.x, i.attr.y, i.attr.w, V_fg, u_frame.camPosTime.xyz'
    : 'i.worldPos, Ng, i.uv, u_frame.camPosTime.w, i.attr.x, i.attr.y, i.attr.w';
  const uniDecl = hasUni ? '  var g4u : G4FieldUniforms;\n' : '';
  const evalCall = hasUni ? 'g4_eval_material(fgIn, g4u)' : 'g4_eval_material(fgIn)';

  const heightBumpUniform = hasHeight
    ? '  let dhx = dpdx(fgOut.height);\n  let dhy = dpdy(fgOut.height);\n'
    : '';
  const heightBumpApply = hasHeight
    ? `let r1h = cross(dpy, Ng);
let r2h = cross(Ng, dpx);
let detH = dot(dpx, r1h);
let gradH = select(vec3f(0.0), (dhx * r1h + dhy * r2h) / detH, abs(detH) > 1e-10);
N = safeNormalize(N - gradH * (mat.texMapping.w * 0.35), Ng);\n`
    : '';
  const normalOffApply = hasNormalOff ? '  N = safeNormalize(N + fgOut.normalOffset, Ng);\n' : '';
  const aoExpr = hasAo
    ? 'clamp(mix(1.0, cavityAO, clamp(mat.wearCavity.y * 0.45, 0.0, 1.0)) * clamp(fgOut.ao, 0.05, 1.0), 0.08, 1.0)'
    : 'clamp(mix(1.0, cavityAO, clamp(mat.wearCavity.y * 0.45, 0.0, 1.0)), 0.10, 1.0)';
  const clearcoatExpr = hasClearcoat ? 'max(mat.metalClearcoat.y, clamp(fgOut.clearcoat, 0.0, 1.0))' : 'mat.metalClearcoat.y';
  const emissiveExpr = hasEmissive ? 'max(fgOut.emissive, vec3f(0.0))' : '(mat.emissiveStrength.rgb * mat.emissiveStrength.w)';

  const group1 = isSkinned
    ? `@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;
@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;
@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;
${SKIN_HELPERS_WGSL}`
    : `@group(1) @binding(0) var<storage, read> instances : array<RenderInstanceGpu>;`;

  const vsBlock = isSkinned ? PBR_MESH_SKINNED_VS_WGSL : PBR_MESH_VS_WGSL;

  return /* wgsl */ `
${COMMON_WGSL}
${PBR_GROUP0_BINDINGS_WGSL}
${group1}
${PBR_SHARED_HEADER_WGSL}
${preStructs}${src}
@fragment
fn fs_pbr(i:PbrVsOut,@builtin(front_facing)isFront:bool)->@location(0)vec4f{
let dpx=dpdx(i.worldPos);
let dpy=dpdy(i.worldPos);
let duvx=dpdx(i.uv);
let duvy=dpdy(i.uv);
let mat=materials[i.materialId];
let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));
let Ng=select(Ng0,-Ng0,!isFront&&mat.windFlags.z>0.5);
let V_fg=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
let fgIn=G4FieldInput(${inpArgs});
${uniDecl}let fgOut=${evalCall};
${heightBumpUniform}
var N=Ng;
${heightBumpApply}${normalOffApply}
let albedo=max(fgOut.color,vec3f(0.0));
let rough=clamp(fgOut.roughness,0.03,0.98);
let metal=clamp(fgOut.metallic,0.0,1.0);
let cavityAO=clamp(i.attr.y,0.05,1.0);
let combinedAO=${aoExpr};
let clearcoat=${clearcoatExpr};
let coatRough=clamp(mat.metalClearcoat.z,0.03,0.95);
let emissiveCol=${emissiveExpr};
return shadePbrSurface(i,mat,Ng,N,dpx,dpy,duvx,duvy,albedo,rough,metal,clearcoat,coatRough,combinedAO,emissiveCol);
}
${vsBlock}
`;
}

export const WATER_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(0)@binding(2)var opaqueSceneTex:texture_2d<f32>;
@group(0)@binding(3)var opaqueDepthTex:texture_depth_2d;
@group(0)@binding(4)var linearClampSampler:sampler;
@group(0)@binding(5)var shadowMap:texture_depth_2d_array;
@group(0)@binding(6)var shadowSampler:sampler_comparison;
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
struct WaterOut{
@builtin(position)clip:vec4f,
@location(0)worldPos:vec3f,
@location(1)waveNorm:vec3f,
@location(2)waveCrest:f32,
@location(3)@interpolate(flat)materialId:u32,
@location(4)@interpolate(flat)pickId:u32,
};
var<private>W_DIR_X:array<f32,6>=array<f32,6>(0.860,0.340,-0.580,0.960,-0.250,0.707);
var<private>W_DIR_Z:array<f32,6>=array<f32,6>(0.510,0.940,0.815,-0.280,-0.968,-0.707);
var<private>W_AMP:array<f32,6>=array<f32,6>(0.220,0.140,0.090,0.055,0.032,0.018);
var<private>W_LEN:array<f32,6>=array<f32,6>(26.000,15.500,9.200,5.400,3.100,1.850);
var<private>W_STEEP:array<f32,6>=array<f32,6>(0.360,0.320,0.260,0.220,0.180,0.140);
var<private>W_SPEED:array<f32,6>=array<f32,6>(1.000,1.080,1.150,1.220,1.300,1.400);
@vertex
fn vs_water(v:VertexIn,@builtin(instance_index)ii:u32)->WaterOut{
let inst=instances[ii];
var wp=transformInstancePos(inst,v.position);
let time=u_frame.camPosTime.w;
let windScale=clamp(u_frame.waterWind.y/8.0,0.15,2.2);
let ampScale=pow(windScale,0.85);
let spdScale=0.7+0.3*windScale;
let camDist=length(wp.xz-u_frame.camPosTime.xz);
let distAtt=1.0-smoothstep(140.0,420.0,camDist)*0.72;
var disp=vec3f(0.0);
var dHdx=0.0;
var dHdz=0.0;
var crest=0.0;
for(var wi=0u;wi<6u;wi++){
let dx=W_DIR_X[wi];
let dz=W_DIR_Z[wi];
let k=TWO_PI/W_LEN[wi];
let a=W_AMP[wi]*ampScale*distAtt;
let phase=k*(dx*wp.x+dz*wp.z)-sqrt(9.81*k)*W_SPEED[wi]*spdScale*time;
let s=sin(phase);
let c=cos(phase);
disp.x+=(W_STEEP[wi]*a)*dx*c;
disp.z+=(W_STEEP[wi]*a)*dz*c;
disp.y+=a*s;
dHdx+=k*a*dx*c;
dHdz+=k*a*dz*c;
crest+=max(s,0.0)*W_STEEP[wi];
}
let finalPos=wp+disp;
let waveN=safeNormalize(vec3f(-dHdx,1.0,-dHdz),vec3f(0.0,1.0,0.0));
return WaterOut(u_frame.viewProj*vec4f(finalPos,1.0),finalPos,waveN,crest,inst.ids.y,inst.ids.w);
}
fn sampleCapillaryNormal(p:vec2f,time:f32,windDir:vec2f,fade:f32)->vec3f{
let eps=0.06;
let p1=p*0.65+windDir*(time*0.42);
let p2=p*1.45-vec2f(-windDir.y,windDir.x)*(time*0.68)+vec2f(7.3,11.1);
let p3=p*3.20+windDir*(time*1.05)+vec2f(-4.2,19.7);
let h0=vnoise2(p1)*0.50+vnoise2(p2)*0.32+vnoise2(p3)*0.18;
let hx=vnoise2(p1+vec2f(eps,0.0))*0.50+vnoise2(p2+vec2f(eps*2.2,0.0))*0.32+vnoise2(p3+vec2f(eps*4.5,0.0))*0.18;
let hz=vnoise2(p1+vec2f(0.0,eps))*0.50+vnoise2(p2+vec2f(0.0,eps*2.2))*0.32+vnoise2(p3+vec2f(0.0,eps*4.5))*0.18;
let str=0.48*fade;
return safeNormalize(vec3f(-(hx-h0)*str/eps,1.0,-(hz-h0)*str/eps),vec3f(0.0,1.0,0.0));
}
fn evalCaustics(p:vec2f,time:f32)->f32{
let c1=abs(vnoise2(p*1.35+vec2f(time*0.35,-time*0.25))*2.0-1.0);
let c2=abs(vnoise2(p*1.72+vec2f(-time*0.28,time*0.41)+vec2f(11.4,3.7))*2.0-1.0);
return clamp(pow(1.0-min(c1,c2),4.0)*1.65,0.0,2.0);
}
fn evalWaterShadow(worldPos:vec3f)->f32{
let p=vec4f(worldPos+vec3f(0.0,0.08,0.0),1.0);
let sc0=u_frame.shadowViewProj0*p;
let sp0=sc0.xyz/max(sc0.w,1e-6);
let uv0=vec2f(sp0.x*0.5+0.5,0.5-sp0.y*0.5);
let in0=uv0.x>0.01&&uv0.x<0.99&&uv0.y>0.01&&uv0.y<0.99&&sp0.z>0.0&&sp0.z<1.0;
if(in0){
let t0=textureSampleCompareLevel(shadowMap,shadowSampler,uv0,0,clamp(sp0.z-0.001,0.0,1.0));
return mix(1.0,t0,u_frame.shadowParams.w);
}
let sc1=u_frame.shadowViewProj1*p;
let sp1=sc1.xyz/max(sc1.w,1e-6);
let uv1=vec2f(sp1.x*0.5+0.5,0.5-sp1.y*0.5);
let in1=uv1.x>0.005&&uv1.x<0.995&&uv1.y>0.005&&uv1.y<0.995&&sp1.z>0.0&&sp1.z<1.0;
let t1=textureSampleCompareLevel(shadowMap,shadowSampler,clamp(uv1,vec2f(0.001),vec2f(0.999)),1,clamp(sp1.z-0.0012,0.0,1.0));
return select(1.0,mix(1.0,t1,u_frame.shadowParams.w),in1);
}
@fragment
fn fs_water(i:WaterOut)->@location(0)vec4f{
let time=u_frame.camPosTime.w;
let toFrag=i.worldPos-u_frame.camPosTime.xyz;
let camDist=length(toFrag);
let viewDir=toFrag/max(camDist,1e-4);
let V=-viewDir;
let rippleFade=1.0-smoothstep(35.0,240.0,camDist)*0.78;
let windDir=safeNormalize(vec3f(u_frame.waterWind.z,0.0,u_frame.waterWind.w),vec3f(0.85,0.0,0.52)).xz;
let capN=sampleCapillaryNormal(i.worldPos.xz,time,windDir,rippleFade);
let N=safeNormalize(vec3f(i.waveNorm.x+capN.x*0.55,i.waveNorm.y*capN.y,i.waveNorm.z+capN.z*0.55),vec3f(0.0,1.0,0.0));
let aov=u_frame.modeParams.y;
if(aov!=0u){
if(aov==1u){return vec4f(0.03,0.24,0.34,1.0);}
if(aov==2u){return vec4f(N*0.5+0.5,1.0);}
if(aov==3u){return vec4f(vec3f(0.06),1.0);}
if(aov==4u){return vec4f(vec3f(0.18,0.20,0.24),1.0);}
if(aov==5u){return vec4f(vec3f(1.0),1.0);}
if(aov==6u){
let linD=reversedZToLinearDepth(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);
return vec4f(vec3f(clamp(1.0-log2(1.0+linD*0.18)*0.14,0.0,1.0)),1.0);
}
if(aov==7u){return vec4f(pickIdToColor(i.pickId),1.0);}
}
let screenUv=i.clip.xy*u_frame.viewport.zw;
let px=clamp(vec2i(i.clip.xy),vec2i(0),vec2i(u_frame.viewport.xy)-vec2i(1));
let bgDepthRz=textureLoad(opaqueDepthTex,px,0);
let nearP=u_frame.camRightNear.w;
let farP=u_frame.camUpFar.w;
let surfDist=reversedZToLinearDepth(i.clip.z,nearP,farP);
let bedDist=select(farP,reversedZToLinearDepth(bgDepthRz,nearP,farP),bgDepthRz>1e-6);
let rawWaterDepth=max(bedDist-surfDist,0.0);
let refractScale=clamp(rawWaterDepth*0.22,0.0,0.038)*(1.0-smoothstep(80.0,260.0,camDist)*0.6);
let refrUv=clamp(screenUv+N.xz*refractScale,vec2f(0.002),vec2f(0.998));
let refrPx=clamp(vec2i(refrUv*u_frame.viewport.xy),vec2i(0),vec2i(u_frame.viewport.xy)-vec2i(1));
let refrDepthRz=textureLoad(opaqueDepthTex,refrPx,0);
let refrBedDist=select(farP,reversedZToLinearDepth(refrDepthRz,nearP,farP),refrDepthRz>1e-6);
let validRefr=refrBedDist>=surfDist-0.05;
let finalUv=select(screenUv,refrUv,validRefr);
let waterDepth=select(rawWaterDepth,max(refrBedDist-surfDist,0.0),validRefr);
var seabedCol=textureSampleLevel(opaqueSceneTex,linearClampSampler,finalUv,0.0).rgb;
let sunDir=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let shadowVis=evalWaterShadow(i.worldPos);
let shallowMask=exp(-waterDepth*0.34)*smoothstep(0.02,0.28,waterDepth);
let caustics=evalCaustics(i.worldPos.xz+N.xz*0.4,time)*shallowMask*max(sunDir.y,0.1)*shadowVis;
seabedCol+=u_frame.sunColorAmb.rgb*(caustics*0.42*u_frame.sunDirPower.w*0.35);
let mat=materials[i.materialId];
let sigmaA=select(vec3f(0.42,0.135,0.058),mat.absorptionSss.rgb,dot(mat.absorptionSss.rgb,mat.absorptionSss.rgb)>0.001);
let transmittance=exp(-sigmaA*min(waterDepth,35.0));
let deepScatter=vec3f(0.008,0.042,0.078)*max(u_frame.sunColorAmb.w*0.7+0.3,0.25);
let shallowScatter=vec3f(0.022,0.175,0.205)*(0.35+0.65*max(sunDir.y,0.1));
var volumeCol=mix(shallowScatter,deepScatter,clamp(1.0-exp(-waterDepth*0.22),0.0,1.0));
let crestSSS=pow(max(dot(V,-sunDir+N*0.45),0.0),4.0)*clamp(i.waveCrest*0.9,0.0,1.0);
volumeCol+=vec3f(0.04,0.36,0.34)*u_frame.sunColorAmb.rgb*(crestSSS*0.85*shadowVis);
let refracted=seabedCol*transmittance+volumeCol*(vec3f(1.0)-transmittance);
let NdotV=max(dot(N,V),1e-4);
let F=fresnelSchlick(NdotV,vec3f(0.02)).r;
let R=reflect(-V,N);
let skyRefl=evalSkyRadiance(vec3f(R.x,max(R.y,0.015),R.z),u_frame,true);
let H=safeNormalize(V+sunDir,N);
let NdotH=max(dot(N,H),0.0);
let NdotL=max(dot(N,sunDir),0.0);
let sunSpec=(D_GGX(NdotH,0.028)*V_SmithGGX(NdotV,NdotL,0.028)*0.06+D_GGX(NdotH,0.14)*V_SmithGGX(NdotV,NdotL,0.14)*0.025)*NdotL;
var specLight=u_frame.sunColorAmb.rgb*(sunSpec*u_frame.sunDirPower.w*shadowVis);
let lightCount=min(u_frame.modeParams.z,8u);
for(var li=0u;li<8u;li++){
if(li>=lightCount){break;}
let lt=u_frame.lights[li];
if(lt.spotExtra.w<0.5){continue;}
let toL=lt.posRange.xyz-i.worldPos;
let d2=dot(toL,toL);
let rng=max(lt.posRange.w,1.0);
if(d2>=rng*rng){continue;}
let d=sqrt(max(d2,1e-4));
let L=toL/d;
let rr=d2/(rng*rng);
let win=clamp(1.0-rr*rr,0.0,1.0);
var att=(lt.colorPower.w*win*win)/(d2+0.4);
if(lt.dirCos.w>-1.5){
let axis=safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0));
att*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,axis));
}
let Hlt=safeNormalize(V+L,N);
specLight+=lt.colorPower.rgb*(D_GGX(max(dot(N,Hlt),0.0),0.085)*0.045*max(dot(N,L),0.0)*att);
}
var waterCol=mix(refracted,skyRefl,F)+specLight;
let foamN1=fbm2(i.worldPos.xz*1.65+windDir*(time*0.35));
let foamN2=vnoise2(i.worldPos.xz*4.8-windDir*(time*0.6));
let surfWave=sin(waterDepth*9.5-time*2.8+foamN1*4.5)*0.5+0.5;
let shoreBand=1.0-smoothstep(0.02,0.92,waterDepth);
let edgeFoam=smoothstep(0.18,0.62,shoreBand*(0.65+0.55*surfWave)*(0.55+0.65*foamN1));
let innerContact=(1.0-smoothstep(0.0,0.16,waterDepth))*(0.6+0.4*foamN2);
let whitecap=smoothstep(0.74,1.15,i.waveCrest+foamN1*0.35)*clamp((u_frame.waterWind.y-4.0)*0.08,0.0,0.65);
let foamMask=clamp(max(max(edgeFoam,innerContact),whitecap),0.0,0.95);
let foamLit=vec3f(0.92,0.95,0.98)*(
u_frame.sunColorAmb.rgb*(max(dot(N,sunDir),0.1)*u_frame.sunDirPower.w*0.24*shadowVis)+
mix(u_frame.skyHorizon.rgb,u_frame.skyZenith.rgb,0.4)*(0.45*max(u_frame.sunColorAmb.w,0.3))
);
waterCol=mix(waterCol,foamLit,foamMask);
let edgeAlpha=smoothstep(0.0,0.06,rawWaterDepth);
waterCol=mix(seabedCol,waterCol,clamp(max(edgeAlpha,foamMask),0.0,1.0));
waterCol=applyAerialFog(waterCol,i.worldPos,u_frame);
if(u_frame.modeParams.x!=5u){
let skyHoriz=evalSkyRadiance(viewDir,u_frame,false);
let distH=smoothstep(min(farP*0.11,54.0),min(farP*0.30,118.0),camDist);
let grazeH=(1.0-smoothstep(0.0,0.09,abs(viewDir.y)))*smoothstep(38.0,96.0,camDist);
let horizT=clamp(max(distH*distH,grazeH),0.0,1.0);
waterCol=mix(waterCol,skyHoriz,horizT);
}
return vec4f(max(waterCol,vec3f(0.0)),1.0);
}
`;

export const GLASS_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(0)@binding(2)var opaqueSceneTex:texture_2d<f32>;
@group(0)@binding(3)var opaqueDepthTex:texture_depth_2d;
@group(0)@binding(4)var linearClampSampler:sampler;
@group(0)@binding(5)var shadowMap:texture_depth_2d_array;
@group(0)@binding(6)var shadowSampler:sampler_comparison;
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
struct GlassOut{
@builtin(position)clip:vec4f,
@location(0)worldPos:vec3f,
@location(1)worldNorm:vec3f,
@location(2)attr:vec4f,
@location(3)@interpolate(flat)materialId:u32,
@location(4)@interpolate(flat)pickId:u32,
};
@vertex
fn vs_glass(v:VertexIn,@builtin(instance_index)ii:u32)->GlassOut{
let inst=instances[ii];
let wp=transformInstancePos(inst,v.position);
let wn=transformInstanceNormal(inst,v.normal);
return GlassOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.attr,inst.ids.y,inst.ids.w);
}
fn evalGlassEnvAndSpec(N:vec3f,V:vec3f,rough:f32,ior:f32,worldPos:vec3f)->vec3f{
let NdotV=max(dot(N,V),1e-4);
let F=fresnelDielectric(NdotV,ior);
let R=reflect(-V,N);
var refl=evalSkyRadiance(R,u_frame,true)*F;
let sunDir=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let H=safeNormalize(V+sunDir,N);
let NdotL=max(dot(N,sunDir),0.0);
let a=max(rough*rough,0.002);
let specSun=fresnelDielectric(max(dot(V,H),0.0),ior)*D_GGX(max(dot(N,H),0.0),a)*V_SmithGGX(NdotV,NdotL,a)*NdotL;
refl+=u_frame.sunColorAmb.rgb*(specSun*u_frame.sunDirPower.w);
if(u_frame.modeParams.x==5u){
var boxesPos=array<vec4f,3>(u_frame.studioBox0Pos,u_frame.studioBox1Pos,u_frame.studioBox2Pos);
var boxesCol=array<vec4f,3>(u_frame.studioBox0Col,u_frame.studioBox1Col,u_frame.studioBox2Col);
for(var bi=0u;bi<3u;bi++){
let L0=safeNormalize(boxesPos[bi].xyz,vec3f(0.0,1.0,0.0));
let power=boxesPos[bi].w;
if(power<=0.001){continue;}
let angW=clamp(boxesCol[bi].w,0.06,0.85);
let centerToRay=dot(L0,R)*R-L0;
let Lrep=safeNormalize(L0+centerToRay*clamp(angW/max(length(centerToRay),1e-4),0.0,1.0),L0);
let NdotLr=max(dot(N,Lrep),0.0);
if(NdotLr>0.0){
let Hb=safeNormalize(V+Lrep,N);
let a1=max(rough*rough+angW*0.14,0.003);
let sb=fresnelDielectric(max(dot(V,Hb),0.0),ior)*D_GGX(max(dot(N,Hb),0.0),a1)*V_SmithGGX(NdotV,NdotLr,a1)*NdotLr;
refl+=boxesCol[bi].rgb*(sb*power*0.9);
}
}
}
let lightCount=min(u_frame.modeParams.z,8u);
for(var li=0u;li<8u;li++){
if(li>=lightCount){break;}
let lt=u_frame.lights[li];
if(lt.spotExtra.w<0.5){continue;}
let toL=lt.posRange.xyz-worldPos;
let d2=dot(toL,toL);
let rng=max(lt.posRange.w,0.5);
if(d2>=rng*rng){continue;}
let L=toL/sqrt(max(d2,1e-4));
let rr=d2/(rng*rng);
let win=clamp(1.0-rr*rr,0.0,1.0);
let att=(lt.colorPower.w*win*win)/(d2+0.12);
let Hl=safeNormalize(V+L,N);
let nl=max(dot(N,L),0.0);
let sl=fresnelDielectric(max(dot(V,Hl),0.0),ior)*D_GGX(max(dot(N,Hl),0.0),a)*V_SmithGGX(NdotV,nl,a)*nl;
refl+=lt.colorPower.rgb*(sl*att);
}
return refl;
}
@fragment
fn fs_glass_back(i:GlassOut)->@location(0)vec4f{
if(u_frame.modeParams.y!=0u){discard;return vec4f(0.0);}
let mat=materials[i.materialId];
let V=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
let N=-safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));
let internalRefl=evalGlassEnvAndSpec(N,V,clamp(mat.baseColorRough.w,0.02,0.65),max(mat.metalClearcoat.w,1.05),i.worldPos)*0.28;
let thickness=max(mat.optics.y*max(i.attr.w,0.25),0.005);
return vec4f(internalRefl*exp(-max(mat.absorptionSss.rgb,vec3f(0.0))*thickness)*mat.baseColorRough.rgb,1.0);
}
@fragment
fn fs_glass_front(i:GlassOut)->@location(0)vec4f{
let mat=materials[i.materialId];
let N=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));
let V=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
let aov=u_frame.modeParams.y;
if(aov!=0u){
if(aov==1u){return vec4f(mat.baseColorRough.rgb,1.0);}
if(aov==2u){return vec4f(N*0.5+0.5,1.0);}
if(aov==3u){return vec4f(vec3f(mat.baseColorRough.w),1.0);}
if(aov==4u){return vec4f(vec3f(clamp(i.attr.x*2.0,0.0,1.0)),1.0);}
if(aov==5u){return vec4f(vec3f(i.attr.y),1.0);}
if(aov==6u){
let linD=reversedZToLinearDepth(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);
return vec4f(vec3f(clamp(1.0-log2(1.0+linD*0.18)*0.14,0.0,1.0)),1.0);
}
if(aov==7u){return vec4f(pickIdToColor(i.pickId),1.0);}
}
let ior=max(mat.metalClearcoat.w,1.05);
let rough=clamp(mat.baseColorRough.w,0.02,0.85);
let transmission=clamp(mat.optics.x,0.05,1.0);
let thickness=max(mat.optics.y*max(i.attr.w,0.25),0.004);
let dispersion=clamp(mat.optics.z,0.0,0.18);
let NdotV=max(dot(N,V),1e-4);
let F=fresnelDielectric(NdotV,ior);
let camR=safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0));
let camU=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
let screenUv=i.clip.xy*u_frame.viewport.zw;
let baseOff=vec2f(dot(N,camR),-dot(N,camU))*((ior-1.0)*clamp(thickness*0.35+0.035,0.015,0.16)*(1.0-NdotV*0.55));
let bgR=textureSampleLevel(opaqueSceneTex,linearClampSampler,clamp(screenUv-baseOff*(1.0-dispersion*1.4),vec2f(0.002),vec2f(0.998)),0.0).r;
let bgG=textureSampleLevel(opaqueSceneTex,linearClampSampler,clamp(screenUv-baseOff,vec2f(0.002),vec2f(0.998)),0.0).g;
let bgB=textureSampleLevel(opaqueSceneTex,linearClampSampler,clamp(screenUv-baseOff*(1.0+dispersion*1.4),vec2f(0.002),vec2f(0.998)),0.0).b;
let cosT=sqrt(max(1.0-(1.0-NdotV*NdotV)/(ior*ior),0.02));
let beerT=exp(-max(mat.absorptionSss.rgb,vec3f(0.0))*(thickness/max(cosT,0.15)));
let transmitted=vec3f(bgR,bgG,bgB)*beerT*mix(vec3f(1.0),mat.baseColorRough.rgb,0.55)*((1.0-F)*transmission);
let reflected=evalGlassEnvAndSpec(N,V,rough,ior,i.worldPos);
let rimCol=evalSkyRadiance(reflect(-V,N),u_frame,true)*(pow(1.0-NdotV,4.0)*(0.18+0.35*clamp(i.attr.x,0.0,1.0)));
let col=applyAerialFog(transmitted+reflected+rimCol+mat.emissiveStrength.rgb*mat.emissiveStrength.w,i.worldPos,u_frame);
return vec4f(max(col,vec3f(0.0)),1.0);
}
`;

export const CULL_COMPUTE_WGSL = /* wgsl */ `
struct CompactScatterRecord{
posScale:vec4f,
packed:vec4u,
};
struct CullUniforms{
planes:array<vec4f,6>,
params:vec4u,
camDistInfo:vec4f,
boundInfo:vec4f,
};
@group(0)@binding(0)var<uniform>u_cull:CullUniforms;
@group(0)@binding(1)var<storage,read>scatterRecords:array<CompactScatterRecord>;
@group(0)@binding(2)var<storage,read_write>visibleIndices:array<u32>;
@group(0)@binding(3)var<storage,read_write>drawArgs:array<atomic<u32>>;
fn quatRotateCull(q:vec4f,v:vec3f)->vec3f{
let t=2.0*cross(q.xyz,v);
return v+q.w*t+cross(q.xyz,t);
}
@compute @workgroup_size(64,1,1)
fn cs_cull_scatter(@builtin(global_invocation_id)gid:vec3u){
let idx=gid.x;
if(idx>=u_cull.params.x){return;}
let rec=scatterRecords[idx];
let scale=abs(rec.posScale.w);
if(scale<=1e-5){return;}
let qxy=unpack2x16snorm(rec.packed.x);
let qzw=unpack2x16snorm(rec.packed.y);
let qRaw=vec4f(qxy.x,qxy.y,qzw.x,qzw.y);
let qLen2=dot(qRaw,qRaw);
let q=select(vec4f(0.0,0.0,0.0,1.0),qRaw*inverseSqrt(qLen2),qLen2>1e-8);
let worldCenter=rec.posScale.xyz+quatRotateCull(q,u_cull.boundInfo.xyz*scale);
let worldRadius=max(u_cull.boundInfo.w*scale,0.25);
let maxDist=u_cull.camDistInfo.w;
if(maxDist>0.0){
let diff=worldCenter-u_cull.camDistInfo.xyz;
if(dot(diff,diff)>(maxDist+worldRadius)*(maxDist+worldRadius)){return;}
}
for(var p=0u;p<6u;p++){
let pl=u_cull.planes[p];
if(dot(pl.xyz,worldCenter)+pl.w<-worldRadius){return;}
}
let outSlot=atomicAdd(&drawArgs[1],1u);
visibleIndices[outSlot]=idx;
}
`;

export const DEPTH_RESOLVE_WGSL = /* wgsl */ `
@group(0)@binding(0)var depthMs:texture_depth_multisampled_2d;
@vertex
fn vs_resolve_depth(@builtin(vertex_index)vi:u32)->@builtin(position)vec4f{
let p=vec2f(f32((vi<<1u)& 2u),f32(vi & 2u))*2.0-1.0;
return vec4f(p,0.0,1.0);
}
@fragment
fn fs_resolve_depth(@builtin(position)pos:vec4f)->@builtin(frag_depth)f32{
return textureLoad(depthMs,vec2i(pos.xy),0);
}
`;

export const SSAO_GEN_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var depthTex:texture_depth_2d;
@group(0)@binding(2)var colorTex:texture_2d<f32>;
@group(0)@binding(3)var linearClampSampler:sampler;
struct PostOut{
@builtin(position)clip:vec4f,
@location(0)uv:vec2f,
};
@vertex
fn vs_ssao(@builtin(vertex_index)vi:u32)->PostOut{
let p=vec2f(f32((vi<<1u)& 2u),f32(vi & 2u))*2.0-1.0;
return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}
fn viewPosFromDepth(uv:vec2f,depthRz:f32)->vec3f{
let ndc=vec2f(uv.x*2.0-1.0,1.0-uv.y*2.0);
let linZ=reversedZToLinearDepth(depthRz,u_frame.camRightNear.w,u_frame.camUpFar.w);
return(u_frame.camFwdFov.xyz+ndc.x*u_frame.camRightNear.xyz+ndc.y*u_frame.camUpFar.xyz)*linZ;
}
@fragment
fn fs_ssao_gen(i:PostOut)->@location(0)vec4f{
let vp=u_frame.viewport.xy;
let maxPx=vec2i(vp)-vec2i(1);
let fullPx=clamp(vec2i(i.uv*vp),vec2i(0),maxPx);
let d0=textureLoad(depthTex,fullPx,0);
if(d0<=1e-6){return vec4f(0.0,0.0,0.0,1.0);}
let invVp=u_frame.viewport.zw;
let uv0=(vec2f(fullPx)+0.5)*invVp;
let p0=viewPosFromDepth(uv0,d0);
let linZ=reversedZToLinearDepth(d0,u_frame.camRightNear.w,u_frame.camUpFar.w);
let dL=textureLoad(depthTex,max(fullPx-vec2i(1,0),vec2i(0)),0);
let dR=textureLoad(depthTex,min(fullPx+vec2i(1,0),maxPx),0);
let dU=textureLoad(depthTex,max(fullPx-vec2i(0,1),vec2i(0)),0);
let dD=textureLoad(depthTex,min(fullPx+vec2i(0,1),maxPx),0);
let pL=viewPosFromDepth(uv0-vec2f(invVp.x,0.0),dL);
let pR=viewPosFromDepth(uv0+vec2f(invVp.x,0.0),dR);
let pU=viewPosFromDepth(uv0-vec2f(0.0,invVp.y),dU);
let pD=viewPosFromDepth(uv0+vec2f(0.0,invVp.y),dD);
let dx=select(p0-pL,pR-p0,abs(dR-d0)<abs(dL-d0));
let dy=select(p0-pU,pD-p0,abs(dD-d0)<abs(dU-d0));
var N=safeNormalize(cross(dy,dx),-u_frame.camFwdFov.xyz);
if(dot(N,-p0)<0.0){N=-N;}
let worldRadius=clamp(linZ*max(u_frame.ssaoParams.w,0.042),0.006,1.45);
let minBounceD=max(worldRadius*0.20,0.003);
let maxBounceD=min(2.8,max(worldRadius*2.2,0.04));
let projScale=vp.y*0.5/max(length(u_frame.camUpFar.xyz),0.1);
let screenRadPx=clamp((worldRadius/max(linZ,1e-4))*projScale,3.0,18.0);
let ign=fract(52.9829189*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715))));
let rotAngle=ign*TWO_PI;
let wantGi=u_frame.ssaoParams.z>0.001;
var occ=0.0;
var bounceSum=vec3f(0.0);
for(var k=0u;k<8u;k++){
let ang=rotAngle+(f32(k)+0.5)*(TWO_PI*0.125);
let fracR=(f32(k & 3u)+0.45+ign*0.45)*0.25;
let offPx=vec2i(round(vec2f(cos(ang),sin(ang))*(screenRadPx*fracR)));
let sPx=clamp(fullPx+offPx,vec2i(0),maxPx);
let dS=textureLoad(depthTex,sPx,0);
if(dS<=1e-6){continue;}
let sUv=(vec2f(sPx)+0.5)*invVp;
let pS=viewPosFromDepth(sUv,dS);
let v=pS-p0;
let dist2=dot(v,v);
let invD=inverseSqrt(max(dist2,1e-8));
let sinH=dot(v,N)*invD;
let dist=dist2*invD;
let rangeW=smoothstep(worldRadius*2.1,worldRadius*0.25,dist);
occ+=max(sinH-0.14,0.0)*rangeW;
if(wantGi&&sinH>0.08){
let normD=dist/max(worldRadius*1.8,1e-4);
let bounceAtt=smoothstep(minBounceD,minBounceD*2.4,dist)*smoothstep(maxBounceD,maxBounceD*0.25,dist)*(max(sinH-0.08,0.0)/(1.0+normD*normD*3.0));
if(bounceAtt>1e-4){
let rawC=max(textureSampleLevel(colorTex,linearClampSampler,sUv,0.0).rgb,vec3f(0.0));
let sLum=dot(rawC,vec3f(0.2126,0.7152,0.0722));
let sCol=rawC/(1.0+sLum*1.15);
bounceSum+=sCol*bounceAtt;
}
}
}
let ao=clamp(1.0-(occ*0.125)*1.65,0.22,1.0);
return vec4f(bounceSum*(0.125*1.55),ao);
}
`;

export const SSAO_BLUR_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var ssaoSrc:texture_2d<f32>;
@group(0)@binding(2)var depthTex:texture_depth_2d;
@group(0)@binding(3)var<uniform>u_blurDir:vec4f;
@group(0)@binding(4)var linearClampSampler:sampler;
struct PostOut{
@builtin(position)clip:vec4f,
@location(0)uv:vec2f,
};
@vertex
fn vs_ssao_blur(@builtin(vertex_index)vi:u32)->PostOut{
let p=vec2f(f32((vi<<1u)& 2u),f32(vi & 2u))*2.0-1.0;
return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}
@fragment
fn fs_ssao_blur(i:PostOut)->@location(0)vec4f{
let vp=u_frame.viewport.xy;
let maxPx=vec2i(vp)-vec2i(1);
let nearP=u_frame.camRightNear.w;
let farP=u_frame.camUpFar.w;
let cPx=clamp(vec2i(i.uv*vp),vec2i(0),maxPx);
let d0=textureLoad(depthTex,cPx,0);
if(d0<=1e-6){return vec4f(0.0,0.0,0.0,1.0);}
let z0=reversedZToLinearDepth(d0,nearP,farP);
let invSigmaZ=1.0/max(z0*0.04,0.008);
var weights=array<f32,9>(0.0285,0.0672,0.1240,0.1790,0.2026,0.1790,0.1240,0.0672,0.0285);
var sum=vec4f(0.0);
var wSum=0.0;
for(var k=-4;k<=4;k++){
let suv=clamp(i.uv+u_blurDir.xy*(f32(k)*1.35),vec2f(0.001),vec2f(0.999));
let sPx=clamp(vec2i(suv*vp),vec2i(0),maxPx);
let dS=textureLoad(depthTex,sPx,0);
let zS=select(farP,reversedZToLinearDepth(dS,nearP,farP),dS>1e-6);
let w=weights[k+4]*exp(-abs(zS-z0)*invSigmaZ);
sum+=textureSampleLevel(ssaoSrc,linearClampSampler,suv,0.0)*w;
wSum+=w;
}
return sum/max(wSum,1e-4);
}
`;

export const BLOOM_WGSL = /* wgsl */ `
struct BloomUniforms{
texelDir:vec4f,
params:vec4f,
};
@group(0)@binding(0)var<uniform>u_bloom:BloomUniforms;
@group(0)@binding(1)var srcTex:texture_2d<f32>;
@group(0)@binding(2)var linearClampSampler:sampler;
struct PostOut{
@builtin(position)clip:vec4f,
@location(0)uv:vec2f,
};
@vertex
fn vs_post(@builtin(vertex_index)vi:u32)->PostOut{
let p=vec2f(f32((vi<<1u)& 2u),f32(vi & 2u))*2.0-1.0;
return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}
fn luma(c:vec3f)->f32{
return dot(c,vec3f(0.2126,0.7152,0.0722));
}
fn softThreshold(c:vec3f,threshold:f32,knee:f32)->vec3f{
let br=max(c.r,max(c.g,c.b));
let k=max(threshold*knee,1e-4);
let soft=clamp(br-threshold+k,0.0,2.0*k);
let contrib=max((soft*soft)/(4.0*k),br-threshold)/max(br,1e-4);
return c*clamp(contrib,0.0,1.0);
}
@fragment
fn fs_bloom_bright(i:PostOut)->@location(0)vec4f{
let d=u_bloom.texelDir.xy*0.75;
let c0=max(textureSampleLevel(srcTex,linearClampSampler,i.uv+vec2f(-d.x,-d.y),0.0).rgb,vec3f(0.0));
let c1=max(textureSampleLevel(srcTex,linearClampSampler,i.uv+vec2f(d.x,-d.y),0.0).rgb,vec3f(0.0));
let c2=max(textureSampleLevel(srcTex,linearClampSampler,i.uv+vec2f(-d.x,d.y),0.0).rgb,vec3f(0.0));
let c3=max(textureSampleLevel(srcTex,linearClampSampler,i.uv+vec2f(d.x,d.y),0.0).rgb,vec3f(0.0));
let w0=1.0/(1.0+luma(c0));
let w1=1.0/(1.0+luma(c1));
let w2=1.0/(1.0+luma(c2));
let w3=1.0/(1.0+luma(c3));
let avg=(c0*w0+c1*w1+c2*w2+c3*w3)/max(w0+w1+w2+w3,1e-4);
return vec4f(min(softThreshold(avg,u_bloom.params.x,u_bloom.params.y),vec3f(18.0)),1.0);
}
@fragment
fn fs_bloom_down(i:PostOut)->@location(0)vec4f{
let o=u_bloom.texelDir.xy*max(u_bloom.params.z,1.0);
let lo=vec2f(0.001);let hi=vec2f(0.999);
var sum=textureSampleLevel(srcTex,linearClampSampler,i.uv,0.0).rgb*4.0;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(-o.x,-o.y),lo,hi),0.0).rgb;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(o.x,-o.y),lo,hi),0.0).rgb;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(-o.x,o.y),lo,hi),0.0).rgb;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(o.x,o.y),lo,hi),0.0).rgb;
return vec4f(max(sum*0.125,vec3f(0.0)),1.0);
}
@fragment
fn fs_bloom_up(i:PostOut)->@location(0)vec4f{
let o=u_bloom.texelDir.xy*max(u_bloom.params.z,0.5);
let lo=vec2f(0.001);let hi=vec2f(0.999);
var sum=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(-o.x*2.0,0.0),lo,hi),0.0).rgb;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(o.x*2.0,0.0),lo,hi),0.0).rgb;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(0.0,-o.y*2.0),lo,hi),0.0).rgb;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(0.0,o.y*2.0),lo,hi),0.0).rgb;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(-o.x,-o.y),lo,hi),0.0).rgb*2.0;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(o.x,-o.y),lo,hi),0.0).rgb*2.0;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(-o.x,o.y),lo,hi),0.0).rgb*2.0;
sum+=textureSampleLevel(srcTex,linearClampSampler,clamp(i.uv+vec2f(o.x,o.y),lo,hi),0.0).rgb*2.0;
return vec4f(max(sum*(1.0/12.0),vec3f(0.0))*0.58,0.42);
}
`;

export const COMPOSITE_AGX_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var hdrTex:texture_2d<f32>;
@group(0)@binding(2)var bloomTex:texture_2d<f32>;
@group(0)@binding(3)var linearClampSampler:sampler;
@group(0)@binding(4)var ssaoTex:texture_2d<f32>;
struct PostOut{
@builtin(position)clip:vec4f,
@location(0)uv:vec2f,
};
@vertex
fn vs_composite(@builtin(vertex_index)vi:u32)->PostOut{
let p=vec2f(f32((vi<<1u)& 2u),f32(vi & 2u))*2.0-1.0;
return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}
fn calcLuma(c:vec3f)->f32{
return dot(c,vec3f(0.2126,0.7152,0.0722));
}
fn agxDefaultContrastApprox(x:vec3f)->vec3f{
let x2=x*x;
let x4=x2*x2;
return 15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+0.4298*x2+0.1191*x-0.00232;
}
fn tonemapAgxPunchy(colIn:vec3f)->vec3f{
let col=max(colIn,vec3f(0.0));
var val=vec3f(
dot(vec3f(0.842479062253094,0.0784335999999992,0.0792237451477643),col),
dot(vec3f(0.0423282422610123,0.878468636469772,0.0791661274605434),col),
dot(vec3f(0.0423756549057051,0.0784336,0.879142973793104),col)
);
val=(clamp(log2(max(val,vec3f(1e-6))),vec3f(-12.47393),vec3f(4.026069))+12.47393)/16.499999;
val=agxDefaultContrastApprox(val);
val=clamp(vec3f(
dot(vec3f(1.19687900512017,-0.0980208811401368,-0.0990297440797205),val),
dot(vec3f(-0.0528968517574562,1.15190312990417,-0.0989611768448433),val),
dot(vec3f(-0.0529716355144438,-0.0980434501171241,1.15107367264116),val)
),vec3f(0.0),vec3f(1.0));
let l=calcLuma(val);
var punchy=pow(max(val*mix(0.80,1.0,smoothstep(0.0,0.25,l)),vec3f(1e-6)),vec3f(1.18));
let pl=calcLuma(punchy);
punchy=mix(vec3f(pl),punchy,mix(1.16,1.02,smoothstep(0.55,0.95,pl)));
return clamp(punchy,vec3f(0.0),vec3f(1.0));
}
fn linearToSrgb(c:vec3f)->vec3f{
let x=clamp(c,vec3f(0.0),vec3f(1.0));
return select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308));
}
@fragment
fn fs_composite(i:PostOut)->@location(0)vec4f{
let px=clamp(vec2i(i.clip.xy),vec2i(0),vec2i(u_frame.viewport.xy)-vec2i(1));
var hdr=max(textureLoad(hdrTex,px,0).rgb,vec3f(0.0));
let aov=u_frame.modeParams.y;
if(aov!=0u){
return vec4f(select(clamp(hdr,vec3f(0.0),vec3f(1.0)),linearToSrgb(hdr),aov==1u),1.0);
}
if(u_frame.ssaoParams.x>0.5){
let ssgiAo=textureSampleLevel(ssaoTex,linearClampSampler,i.uv,0.0);
let aoProtect=1.0-smoothstep(0.65,2.2,calcLuma(hdr));
hdr*=mix(1.0,clamp(ssgiAo.a,0.0,1.0),u_frame.ssaoParams.y*aoProtect);
hdr+=max(ssgiAo.rgb,vec3f(0.0))*u_frame.ssaoParams.z;
}
let bloom=max(textureSampleLevel(bloomTex,linearClampSampler,i.uv,0.0).rgb,vec3f(0.0));
let vuv=i.uv*2.0-1.0;
let vig=clamp(1.0-dot(vuv,vuv)*u_frame.renderParams.w,0.72,1.0);
let combined=(hdr+bloom*u_frame.renderParams.y)*max(u_frame.renderParams.x,0.05)*vig;
return vec4f(tonemapAgxPunchy(combined),1.0);
}
`;

export const PICK_MESH_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
struct PickOut{
@builtin(position)clip:vec4f,
@location(0)@interpolate(flat)pickId:u32,
};
@vertex
fn vs_pick_mesh(v:VertexIn,@builtin(instance_index)ii:u32)->PickOut{
let inst=instances[ii];
let mat=materials[inst.ids.y];
var wp=transformInstancePos(inst,v.position);
wp=applyWindSway(wp,v.attr.z,mat.windFlags.x,mat.windFlags.y,f32(inst.ids.w & 1023u)*0.0009765625,u_frame);
return PickOut(u_frame.viewProj*vec4f(wp,1.0),inst.ids.w);
}
@fragment
fn fs_pick(i:PickOut)->@location(0)vec4u{return vec4u(i.pickId,0u,0u,1u);}
`;

export const PICK_SKINNED_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;
@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;
@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;
${SKIN_HELPERS_WGSL}
struct PickOut{
@builtin(position)clip:vec4f,
@location(0)@interpolate(flat)pickId:u32,
};
@vertex
fn vs_pick_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PickOut{
let inst=instances[ii];
let mat=materials[inst.ids.y];
let sg=evalSkinnedLocal(v,vi);
var wp=transformInstancePos(inst,sg.pos);
wp=applyWindSway(wp,v.attr.z,mat.windFlags.x,mat.windFlags.y,f32(inst.ids.w & 1023u)*0.0009765625,u_frame);
return PickOut(u_frame.viewProj*vec4f(wp,1.0),inst.ids.w);
}
@fragment
fn fs_pick(i:PickOut)->@location(0)vec4u{return vec4u(i.pickId,0u,0u,1u);}
`;

export const PICK_SCATTER_WGSL = /* wgsl */ `
${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;
@group(1)@binding(1)var<storage,read>visibleIndices:array<u32>;
struct PickOut{
@builtin(position)clip:vec4f,
@location(0)@interpolate(flat)pickId:u32,
};
@vertex
fn vs_pick_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->PickOut{
let recIdx=visibleIndices[ii];
let rec=scatterRecords[recIdx];
let q=unpackScatterQuat(rec);
let mat=materials[rec.packed.z>>16u];
let seed=f32(rec.packed.w & 0xffffu)*(1.0/65535.0);
let bend=f32(rec.packed.w>>16u)*(1.0/65535.0);
var wp=rec.posScale.xyz+quatRotate(q,v.position*rec.posScale.w);
let windW=max(v.attr.z,bend*clamp(v.position.y*0.25,0.0,1.0));
wp=applyWindSway(wp,windW,max(mat.windFlags.x,0.14*bend),mat.windFlags.y,seed,u_frame);
return PickOut(u_frame.viewProj*vec4f(wp,1.0),(rec.packed.z & 0xffffu)+0x100000u+(recIdx & 0xffffu));
}
@fragment
fn fs_pick(i:PickOut)->@location(0)vec4u{return vec4u(i.pickId,0u,0u,1u);}
`;
