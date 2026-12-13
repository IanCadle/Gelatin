// @gelatin/engine/gpu/shaders — 100% Baseline WebGPU 1.0 Cinema WGSL Shader Suite
export const FRAME_UNIFORM_BYTES = 1184;
export const MATERIAL_GPU_BYTES = 160;
export const CULL_UNIFORM_BYTES = 144;
export const BLOOM_UNIFORM_BYTES = 32;
export const SSAO_BLUR_UNIFORM_BYTES = 16;
export const SKIN_META_BYTES = 32;
export const MAX_CLUSTER_LIGHTS = 256;
export const CLUSTER_COUNT = 2304;
export const CLUSTER_MAX_LIGHTS = 64;

export const AOV_MODES = Object.freeze({ beauty: 0, albedo: 1, normal: 2, roughness: 3, curvature: 4, cavity: 5, depth: 6, pickId: 7 });
export const ENV_MODES = Object.freeze({ coastal: 0, dusk: 1, dawn: 2, night: 3, alpine: 4, studio: 5 });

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

const G0_F = `@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;`;
const G0_FM = `${G0_F}@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;`;
const G1_I = `@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;`;
const G1_SC = `@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;@group(1)@binding(1)var<storage,read>visibleIndices:array<u32>;`;

export const COMMON_WGSL = `const PI:f32=3.14159265;const INV_PI:f32=0.31830989;const TWO_PI:f32=6.28318531;
struct PointLightGpu{posRange:vec4f,colorPower:vec4f,dirCos:vec4f,spotExtra:vec4f};
struct FrameUniforms{viewProj:mat4x4f,invViewProj:mat4x4f,shadowViewProj:mat4x4f,camPosTime:vec4f,camRightNear:vec4f,camUpFar:vec4f,camFwdFov:vec4f,viewport:vec4f,sunDirPower:vec4f,sunColorAmb:vec4f,skyZenith:vec4f,skyHorizon:vec4f,groundFog:vec4f,waterWind:vec4f,renderParams:vec4f,modeParams:vec4u,studioBox0Pos:vec4f,studioBox0Col:vec4f,studioBox1Pos:vec4f,studioBox1Col:vec4f,studioBox2Pos:vec4f,studioBox2Col:vec4f,shadowParams:vec4f,lights:array<PointLightGpu,8>,shadowViewProj0:mat4x4f,shadowViewProj1:mat4x4f,shadowCascade:vec4f,ssaoParams:vec4f};
struct RenderInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,ids:vec4u};
struct CompactScatterRecord{posScale:vec4f,packed:vec4u};
struct MaterialGpu{baseColorRough:vec4f,metalClearcoat:vec4f,emissiveStrength:vec4f,texMapping:vec4f,wearCavity:vec4f,wearColorAniso:vec4f,anisoParams:vec4f,optics:vec4f,absorptionSss:vec4f,windFlags:vec4f};
struct VertexIn{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f};
fn safeNormalize(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-10);}
fn qRot(q:vec4f,v:vec3f)->vec3f{let t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
fn uScQ(r:CompactScatterRecord)->vec4f{let a=unpack2x16snorm(r.packed.x);let b=unpack2x16snorm(r.packed.y);let q=vec4f(a,b);let l=dot(q,q);return select(vec4f(0.0,0.0,0.0,1.0),q*inverseSqrt(l),l>1e-8);}
fn xPos(i:RenderInstanceGpu,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}
fn xNrm(i:RenderInstanceGpu,n:vec3f)->vec3f{let r0=i.m0.xyz;let r1=i.m1.xyz;let r2=i.m2.xyz;let c0=cross(r1,r2);let c1=cross(r2,r0);let c2=cross(r0,r1);return safeNormalize(vec3f(dot(c0,n),dot(c1,n),dot(c2,n))*select(1.0,-1.0,dot(r0,c0)<0.0),vec3f(0.0,1.0,0.0));}
fn wSway(p:vec3f,wf:f32,am:f32,fq:f32,sd:f32,f:FrameUniforms)->vec3f{let w=wf*am;if(w<=1e-5){return p;}let t=f.camPosTime.w*max(fq,0.4)*(0.65+0.055*f.waterWind.y);let d=safeNormalize(vec3f(f.waterWind.z,0.0,f.waterWind.w),vec3f(0.85,0.0,0.52));let pr=vec3f(-d.z,0.0,d.x);let sp=dot(p.xz,d.xz)*0.22+sd*TWO_PI;let g=sin(t*1.15+sp)*0.65+sin(t*2.45+sp*1.9+p.y*0.5)*0.35;let fl=sin(t*5.7+p.x*2.3+p.z*1.7+sd*13.0)*0.18;let m=clamp(f.waterWind.y*0.11,0.15,2.5);let dp=(d*(g+0.22)+pr*fl)*(w*m);return p+vec3f(dp.x,-abs(g)*w*0.12*m,dp.z);}
fn scWp(r:CompactScatterRecord,q:vec4f,p:vec3f,az:f32,m:MaterialGpu,f:FrameUniforms)->vec3f{let sd=f32(r.packed.w&65535u)/65535.0;let bd=f32(r.packed.w>>16u)/65535.0;let wp=r.posScale.xyz+qRot(q,p*r.posScale.w);return wSway(wp,max(az,bd*clamp(p.y*0.25,0.0,1.0)),max(m.windFlags.x,0.14*bd),m.windFlags.y,sd,f);}
fn rzLin(d:f32,n:f32,fa:f32)->f32{return(fa*n)/max(n+d*(fa-n),1e-6);}
fn h12(p:vec2f)->f32{var q=fract(vec3f(p.xyx)*0.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
fn h13(a:vec3f)->f32{var q=fract(a*0.1031);q+=dot(q,q.zyx+31.32);return fract((q.x+q.y)*q.z);}
fn vn2(p:vec2f)->f32{let i=floor(p);let f=p-i;let u=f*f*(3.0-2.0*f);return mix(mix(h12(i),h12(i+vec2f(1.0,0.0)),u.x),mix(h12(i+vec2f(0.0,1.0)),h12(i+vec2f(1.0,1.0)),u.x),u.y);}
fn fbm2(a:vec2f)->f32{var p=a;var s=0.0;var am=0.5;for(var i=0u;i<5u;i++){s+=vn2(p)*am;p=mat2x2f(0.8,-0.6,0.6,0.8)*p*2.04+vec2f(13.7,9.2);am*=0.5;}return s;}
fn pidC(id:u32)->vec3f{if(id==0u){return vec3f(0.04,0.05,0.07);}let s=(id*2654435761u+17u)*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;let h=(w>>22u)^w;return 0.18+0.82*vec3f(f32(h&255u),f32((h>>8u)&255u),f32((h>>16u)&255u))/255.0;}
fn evalAov(a:u32,al:vec3f,N:vec3f,rg:f32,cv:f32,ao:f32,cz:f32,pid:u32,f:FrameUniforms)->vec4f{
if(a==1u){return vec4f(al,1.0);}if(a==2u){return vec4f(N*0.5+0.5,1.0);}if(a==3u){return vec4f(vec3f(rg),1.0);}
if(a==4u){return vec4f(mix(mix(vec3f(0.18,0.2,0.24),vec3f(1.0,0.62,0.14),clamp(cv*2.2,0.0,1.0)),vec3f(0.12,0.48,0.95),clamp(-cv*2.2,0.0,1.0)),1.0);}
if(a==5u){return vec4f(vec3f(ao),1.0);}if(a==6u){return vec4f(vec3f(clamp(1.0-log2(1.0+rzLin(cz,f.camRightNear.w,f.camUpFar.w)*0.18)*0.14,0.0,1.0)),1.0);}
return vec4f(pidC(pid),1.0);}
fn evalStudio(d:vec3f,f:FrameUniforms,cards:bool)->vec3f{let y=clamp(d.y,-1.0,1.0);var c=mix(vec3f(0.045,0.052,0.068),vec3f(0.018,0.022,0.03),pow(max(y,0.0),0.55));c=mix(c,vec3f(0.014,0.016,0.021),smoothstep(0.04,-0.35,y))+vec3f(0.028,0.034,0.046)*pow(max(1.0-abs(y-0.06)*2.1,0.0),3.0);
if(cards){var bp=array<vec4f,3>(f.studioBox0Pos,f.studioBox1Pos,f.studioBox2Pos);var bc=array<vec4f,3>(f.studioBox0Col,f.studioBox1Col,f.studioBox2Col);
for(var i=0u;i<3u;i++){let bd=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let bx=normalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(bd.y)>0.94),bd));let by=cross(bd,bx);let ca=dot(d,bd);if(ca>0.05){let pr=d/ca-bd;let hw=max(bc[i].w,0.08);let hh=hw*0.55;let re=smoothstep(0.06,-0.02,max(abs(dot(pr,bx))-hw,abs(dot(pr,by))-hh));c+=bc[i].rgb*(pw*0.85*re*(1.0-0.25*clamp(length(vec2f(dot(pr,bx)/hw,dot(pr,by)/hh)),0.0,1.0)));}}}return c;}
fn evalAtmosphereBase(d:vec3f,f:FrameUniforms)->vec3f{let sd=safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ct=clamp(dot(d,sd),-1.0,1.0);let y=max(d.y,0.0);var sk=mix(f.skyZenith.rgb,f.skyHorizon.rgb,pow(1.0-y,3.2))+f.sunColorAmb.rgb*(0.55*smoothstep(0.42,-0.05,clamp(sd.y,-0.2,1.0))*pow(1.0-y,6.0)*pow(max(ct*0.5+0.5,0.0),3.0)+0.14*pow(1.0-y,4.0));
let dn=max(1.6084-1.56*ct,0.008);sk+=f.sunColorAmb.rgb*((0.3916/(4.0*PI*dn*sqrt(dn)))*select(0.055,0.015,f.modeParams.x==3u)*max(f.sunDirPower.w*0.32,0.25));
if(d.y<0.0){sk=mix(sk,f.groundFog.rgb*max(f.sunColorAmb.w,0.2),smoothstep(0.0,-0.35,d.y));}return max(sk,vec3f(0.0));}
fn evalSkyRadiance(di:vec3f,f:FrameUniforms,cl:bool)->vec3f{let d=safeNormalize(di,vec3f(0.0,1.0,0.0));if(f.modeParams.x==5u){return evalStudio(d,f,cl);}var c=evalAtmosphereBase(d,f);let sd=safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ct=clamp(dot(d,sd),-1.0,1.0);
if(cl){if(f.modeParams.x==3u){if(d.y>0.01){let h=h13(floor(d*260.0));if(h>0.9965){let sb=pow((h-0.9965)/0.0035,2.0)*2.6*(0.65+0.35*sin(f.camPosTime.w*2.5+h*400.0))*smoothstep(0.02,0.22,d.y);c+=mix(vec3f(0.75,0.85,1.0),vec3f(1.0,0.92,0.8),fract(h*97.0))*sb;}}c+=vec3f(0.78,0.86,1.0)*(smoothstep(0.9991,0.99965,ct)*4.5+pow(max(ct,0.0),48.0)*0.28);}
else{c+=f.sunColorAmb.rgb*(smoothstep(0.99935,0.99982,ct)*28.0+pow(max(ct,0.0),220.0)*2.2)*max(f.sunDirPower.w*0.35,0.4);}
let cv=f.skyZenith.w;if(cv>0.01&&d.y>0.015){let uv=d.xz/(d.y+0.14)*0.42+vec2f(f.waterWind.z,f.waterWind.w)*(f.camPosTime.w*0.014*max(f.waterWind.y*0.12,0.25));let bn=fbm2(uv);let th=mix(0.72,0.3,cv);let dn=smoothstep(th,th+0.36,bn*0.72+fbm2(uv*2.6+vec2f(bn*0.8,-bn*0.6))*0.28);
if(dn>0.001){let lt=exp(-smoothstep(th,th+0.38,fbm2(uv+sd.xz*0.16))*1.9);let cs=f.sunColorAmb.rgb*(max(f.sunDirPower.w*0.38,0.18)*(0.45+0.85*lt+pow(max(ct,0.0),6.0)*1.35*(1.0-dn*0.45)));let ca=mix(f.skyHorizon.rgb,f.skyZenith.rgb,0.45)*(0.45+0.35*max(f.sunColorAmb.w,0.3));c=mix(c,ca+cs,dn*smoothstep(0.015,0.2,d.y)*0.86);}}}return c;}
fn applyAerialFog(c:vec3f,wp:vec3f,f:FrameUniforms)->vec3f{if(f.modeParams.x==5u||f.skyHorizon.w<=1e-5){return c;}let tf=wp-f.camPosTime.xyz;let ds=length(tf);let rd=tf/max(ds,1e-4);let hf=exp(-max(wp.y-f.waterWind.x,0.0)*max(f.groundFog.w,0.002));return mix(c,evalSkyRadiance(vec3f(rd.x,max(rd.y,0.005),rd.z),f,false),clamp(1.0-exp(-ds*f.skyHorizon.w*(0.35+0.65*hf)),0.0,0.96));}
fn fSch(c:f32,F:vec3f)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F+(vec3f(1.0)-F)*(x2*x2*x);}
fn fDiel(ci:f32,ir:f32)->f32{let c=clamp(ci,0.0,1.0);let g2=ir*ir-1.0+c*c;if(g2<=0.0){return 1.0;}let g=sqrt(g2);let a=(g-c)/(g+c);let b=(c*(g+c)-1.0)/max(c*(g-c)+1.0,1e-5);return clamp(0.5*a*a*(1.0+b*b),0.0,1.0);}
fn dGgx(nh:f32,a:f32)->f32{let a2=a*a;let d=nh*nh*(a2-1.0)+1.0;return a2/max(PI*d*d,1e-7);}
fn vGgx(nv:f32,nl:f32,a:f32)->f32{let a2=a*a;return 0.5/max(nl*sqrt(nv*nv*(1.0-a2)+a2)+nv*sqrt(nl*nl*(1.0-a2)+a2),1e-5);}
fn dAn(th:f32,bh:f32,nh:f32,ax:f32,ay:f32)->f32{let a2=ax*ay;let v=vec3f(ay*th,ax*bh,a2*nh);let w2=a2/max(dot(v,v),1e-7);return a2*w2*w2*INV_PI;}
fn vAn(tv:f32,bv:f32,nv:f32,tl:f32,bl:f32,nl:f32,ax:f32,ay:f32)->f32{return 0.5/max(nl*length(vec3f(ax*tv,ay*bv,nv))+nv*length(vec3f(ax*tl,ay*bl,nl)),1e-5);}
fn envBrdf(F:vec3f,rg:f32,nv:f32)->vec3f{let r=rg*vec4f(-1.0,-0.0275,-0.572,0.022)+vec4f(1.0,0.0425,1.04,-0.04);let a=min(r.x*r.x,exp2(-9.28*nv))*r.x+r.y;let ab=vec2f(-1.04,1.04)*a+r.zw;return F*ab.x+vec3f(ab.y);}
fn evalDirectBRDF(N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32)->vec3f{
let nl=max(dot(N,L),0.0);let nv=max(dot(N,V),1e-4);var o=vec3f(0.0);
if(nl>0.0){let H=safeNormalize(V+L,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);let F=fSch(vh,mix(vec3f(0.04),al,mt));let a=max(rg*rg,0.0025);var sp=vec3f(0.0);
if(abs(an)>0.02){let ax=clamp(a*(1.0+an),0.003,1.0);let ay=clamp(a*(1.0-an),0.003,1.0);sp=F*(dAn(dot(T,H),dot(B,H),nh,ax,ay)*vAn(dot(T,V),dot(B,V),nv,dot(T,L),dot(B,L),nl,ax,ay));}else{sp=F*(dGgx(nh,a)*vGgx(nv,nl,a));}
var ly=((vec3f(1.0)-F)*(1.0-mt)*al*INV_PI+sp)*nl;
if(cc>0.005){let ca=max(cr*cr,0.0025);let fc=fSch(vh,vec3f(0.04)).r*cc;ly=ly*(1.0-fc*0.5)+vec3f(fc*dGgx(nh,ca)*vGgx(nv,nl,ca)*nl);}o+=ly;}
if(ss>0.005){o+=al*(ss*(max((dot(N,L)+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-mt));}return o;}
fn evalBoxes(N:vec3f,T:vec3f,B:vec3f,V:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,f:FrameUniforms)->vec3f{
var bp=array<vec4f,3>(f.studioBox0Pos,f.studioBox1Pos,f.studioBox2Pos);var bc=array<vec4f,3>(f.studioBox0Col,f.studioBox1Col,f.studioBox2Col);let R=reflect(-V,N);var sm=vec3f(0.0);
for(var i=0u;i<3u;i++){let L0=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let aw=clamp(bc[i].w,0.06,0.85);let c2r=dot(L0,R)*R-L0;let Lr=safeNormalize(L0+c2r*clamp(aw/max(length(c2r),1e-4),0.0,1.0),L0);
let a0=max(rg*rg,0.0025);let a1=max(clamp(rg*rg+aw*0.24,0.001225,1.0),0.0025);let nf=clamp((a0/a1)*1.15,0.22,1.0);let F0=mix(vec3f(0.04),al,mt);let df=(1.0-mt)*al*INV_PI*(0.18+0.82*max(dot(N,L0),0.0));
let nlr=max(dot(N,Lr),0.0);let nv=max(dot(N,V),1e-4);var sp=vec3f(0.0);
if(nlr>0.0){let H=safeNormalize(V+Lr,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);let F=fSch(vh,F0);
if(abs(an)>0.02){let ax=clamp(a1*(1.0+an),0.004,1.0);let ay=clamp(a1*(1.0-an),0.004,1.0);sp=F*(dAn(dot(T,H),dot(B,H),nh,ax,ay)*vAn(dot(T,V),dot(B,V),nv,dot(T,Lr),dot(B,Lr),nlr,ax,ay))*nlr*nf;}else{sp=F*(dGgx(nh,a1)*vGgx(nv,nlr,a1))*nlr*nf;}
if(cc>0.005){let c1=max(cr*cr+aw*0.16,0.004);sp+=vec3f(fSch(vh,vec3f(0.04)).r*cc*dGgx(nh,c1)*vGgx(nv,nlr,c1)*nlr*0.85);}}sm+=(df+sp)*bc[i].rgb*pw;}return sm;}`;

const SKIN_G1 = `${G1_I}@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;`;
const SKIN_H = `struct VertexInSkinned{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)joints:vec4u,@location(5)weights:vec4f};
struct SkinMetaGpu{morphWeights:vec4f,params:vec4u};struct SkG{pos:vec3f,norm:vec3f};
fn evSk(v:VertexInSkinned,vi:u32)->SkG{var lp=v.position;var ln=v.normal;let mc=min(u_skinMeta.params.x,4u);
if(mc>0u){let lv=select(0u,vi-u_skinMeta.params.y,vi>=u_skinMeta.params.y);let vs=u_skinMeta.params.z;let mb=u_skinMeta.params.w;let mw=u_skinMeta.morphWeights;
for(var t=0u;t<4u;t++){if(t>=mc){break;}let w=mw[t];if(abs(w)>1e-5){let ix=mb+(t*vs+lv)*2u;lp+=morphDeltas[ix].xyz*w;ln+=morphDeltas[ix+1u].xyz*w;}}}
let ws=v.weights.x+v.weights.y+v.weights.z+v.weights.w;if(ws>1e-5){let iw=1.0/ws;let mj=max(arrayLength(&jointMatrices),1u)-1u;
let sm=jointMatrices[min(v.joints.x,mj)]*(v.weights.x*iw)+jointMatrices[min(v.joints.y,mj)]*(v.weights.y*iw)+jointMatrices[min(v.joints.z,mj)]*(v.weights.z*iw)+jointMatrices[min(v.joints.w,mj)]*(v.weights.w*iw);
lp=(sm*vec4f(lp,1.0)).xyz;let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);ln=safeNormalize((c0*ln.x+c1*ln.y+c2*ln.z)*select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0),ln);}return SkG(lp,ln);}`;

const SHD_H = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var<uniform>u_cascade:vec4u;
struct ShO{@builtin(position)clip:vec4f,@location(0)uv:vec2f,@location(1)@interpolate(flat)mid:u32};
fn shC(wp:vec3f)->vec4f{var s=u_frame.shadowViewProj0;if(u_cascade.x!=0u){s=u_frame.shadowViewProj1;}return s*vec4f(wp,1.0);}
@fragment fn fs_shadow_cutout(i:ShO){let m=materials[i.mid];let c=m.optics.w;if(c>0.001){let l=i32(round(m.texMapping.x));if(select(1.0,textureSampleLevel(albedoTex,texSampler,i.uv,max(l,0),0.0).a,l>=0)<c){discard;}}}`;

export const SHADOW_WGSL = `${SHD_H}${G1_I}@vertex fn vs_shadow_mesh(v:VertexIn,@builtin(instance_index)ii:u32)->ShO{let n=instances[ii];let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShO(shC(wp),v.uv*m.texMapping.y,n.ids.y);}`;
export const SHADOW_SKINNED_WGSL = `${SHD_H}${SKIN_G1}${SKIN_H}@vertex fn vs_shadow_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->ShO{let n=instances[ii];let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShO(shC(wp),v.uv*m.texMapping.y,n.ids.y);}`;
export const SHADOW_SCATTER_WGSL = `${SHD_H}@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;@vertex fn vs_shadow_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->ShO{let r=scatterRecords[ii];let mid=r.packed.z>>16u;let m=materials[mid];return ShO(shC(scWp(r,uScQ(r),v.position,v.attr.z,m,u_frame)),v.uv*m.texMapping.y,mid);}`;

export const SKY_WGSL = `${COMMON_WGSL}${G0_F}struct SkyO{@builtin(position)clip:vec4f,@location(0)ndc:vec2f};
@vertex fn vs_sky(@builtin(vertex_index)vi:u32)->SkyO{let p=vec2f(f32((vi<<1u)&2u),f32(vi&2u))*2.0-1.0;return SkyO(vec4f(p,0.0,1.0),p);}
@fragment fn fs_sky(i:SkyO)->@location(0)vec4f{let a=u_frame.modeParams.y;if(a!=0u){if(a==6u){return vec4f(0.0,0.0,0.0,1.0);}if(a==7u){return vec4f(0.03,0.04,0.06,1.0);}return vec4f(0.02,0.025,0.035,1.0);}
return vec4f(evalSkyRadiance(safeNormalize(u_frame.camFwdFov.xyz+i.ndc.x*u_frame.camRightNear.xyz+i.ndc.y*u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0)),u_frame,true),1.0);}`;

const PBR_HDR = `struct PbrVsOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)materialId:u32,@location(6)@interpolate(flat)pickId:u32,@location(7)@interpolate(flat)instSeed:f32};
fn sPcf(wp:vec3f,N:vec3f,fc:vec2f,sv:mat4x4f,ly:i32,nb:f32,db:f32,fs:f32)->vec2f{
let nl=clamp(dot(N,u_frame.sunDirPower.xyz),0.0,1.0);let sc=sv*vec4f(wp+N*(nb*(1.0+1.5*(1.0-nl))),1.0);let sp=sc.xyz/max(sc.w,1e-6);let su=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);
let mg=min(min(su.x,1.0-su.x),min(su.y,1.0-su.y));if(mg<=0.004||sp.z<=0.0||sp.z>=1.0){return vec2f(1.0,0.0);}
let rd=clamp(sp.z-db*(1.0+1.2*(1.0-nl)),0.0,1.0);let ra=fract(52.982919*fract(dot(fc,vec2f(0.06711056,0.00583715))))*TWO_PI;let fr=fs/max(u_frame.shadowParams.x,256.0);var vs=0.0;
for(var i=0u;i<16u;i++){let r=sqrt((f32(i)+0.5)/16.0)*fr;let th=f32(i)*2.39996323+ra;vs+=textureSampleCompareLevel(shadowMap,shadowSampler,clamp(su+vec2f(cos(th),sin(th))*r,vec2f(0.001),vec2f(0.999)),ly,rd);}
return vec2f(vs*0.0625,smoothstep(0.004,0.08,mg));}
fn evSh(wp:vec3f,N:vec3f,fc:vec2f)->f32{let st=u_frame.shadowParams.w;if(st<=0.001){return 1.0;}let vd=dot(wp-u_frame.camPosTime.xyz,u_frame.camFwdFov.xyz);let sd=u_frame.shadowCascade.x;let cw=1.0-smoothstep(sd-max(u_frame.shadowCascade.w,0.01),sd,vd);
var c0=vec2f(1.0,0.0);if(cw>0.001){c0=sPcf(wp,N,fc,u_frame.shadowViewProj0,0,u_frame.shadowParams.y,u_frame.shadowParams.z,2.4);}let w0=c0.y*cw;if(w0>=0.999){return mix(1.0,c0.x,st);}
let c1=sPcf(wp,N,fc,u_frame.shadowViewProj1,1,u_frame.shadowCascade.y,u_frame.shadowCascade.z,2.6);return mix(1.0,mix(mix(1.0,c1.x,c1.y),c0.x,w0),st);}
fn cotF(N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f)->mat3x3f{let p2=cross(dy,N);let p1=cross(N,dx);let T=p2*ux.x+p1*uy.x;let B=p2*ux.y+p1*uy.y;let im=inverseSqrt(max(max(dot(T,T),dot(B,B)),1e-10));let Tn=safeNormalize(T*im,select(vec3f(1.0,0.0,0.0),vec3f(0.0,0.0,1.0),abs(N.x)>0.9));return mat3x3f(Tn,safeNormalize(cross(N,Tn),vec3f(0.0,1.0,0.0)),N);}
fn evPt(lt:PointLightGpu,wp:vec3f,N:vec3f,T:vec3f,B:vec3f,V:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32)->vec3f{
if(lt.spotExtra.w<0.5){return vec3f(0.0);}let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.25);if(d2>=rn*rn){return vec3f(0.0);}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
if(at<=1e-4){return vec3f(0.0);}return evalDirectBRDF(N,T,B,V,L,al,rg,mt,an,cc,cr,ss)*(lt.colorPower.rgb*at);}
fn shadePbrSurface(i:PbrVsOut,m:MaterialGpu,Ng:vec3f,N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f,al:vec3f,rg:f32,mt:f32,cc:f32,cr:f32,ao:f32,em:vec3f)->vec4f{
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,al,N,rg,i.attr.x,ao,i.clip.z,i.pickId,u_frame);}
let an=clamp(m.wearColorAniso.w,-0.95,0.95);var T=vec3f(1.0,0.0,0.0);var B=vec3f(0.0,0.0,1.0);
if(abs(an)>0.02){let am=u32(round(max(m.anisoParams.x,0.0)));var rt=vec3f(1.0,0.0,0.0);
if(am==1u){rt=i.worldRad-N*dot(i.worldRad,N);}else if(am==2u){rt=cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(N.y)>0.95),N);}else{rt=cotF(Ng,dx,dy,ux,uy)[0];}
T=safeNormalize(rt-N*dot(rt,N),select(vec3f(1.0,0.0,0.0),vec3f(0.0,0.0,1.0),abs(N.x)>0.9));B=cross(N,T);let ag=m.anisoParams.y;if(abs(ag)>0.001){let ca=cos(ag);let sa=sin(ag);let t2=T*ca+B*sa;B=-T*sa+B*ca;T=t2;}}
let V=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let nv=max(dot(N,V),1e-4);let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ss=m.absorptionSss.w;
let sh=evSh(i.worldPos,Ng,i.clip.xy)*mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-max(dot(N,sd),0.0)));
var rd=evalDirectBRDF(N,T,B,V,sd,al,rg,mt,an,cc,cr,ss)*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh));
if(u_frame.modeParams.x==5u){rd+=evalBoxes(N,T,B,V,al,rg,mt,an,cc,cr,u_frame);}
let tl=min(u_frame.modeParams.z,256u);
if(tl<=8u){for(var li=0u;li<tl;li++){rd+=evPt(u_frame.lights[li],i.worldPos,N,T,B,V,al,rg,mt,an,cc,cr,ss);}}
else{let uv=clamp(i.clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));let zn=max(u_frame.camRightNear.w,0.01);let zf=max(u_frame.camUpFar.w,zn+1.0);
let lz=rzLin(i.clip.z,zn,zf);let cl=clusterGrid[min(u32(uv.x*16.0),15u)+min(u32(uv.y*9.0),8u)*16u+min(u32(max(log(max(lz,zn)/zn)/log(zf/zn)*16.0,0.0)),15u)*144u];
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){rd+=evPt(clusterLights[clusterIndices[cl.x+ci]],i.worldPos,N,T,B,V,al,rg,mt,an,cc,cr,ss);}}
let ap=max(u_frame.sunColorAmb.w,0.05);let F0=mix(vec3f(0.04),al,mt);
var di=vec3f(0.0);if(u_frame.modeParams.x==5u){di=mix(vec3f(0.07,0.08,0.1),vec3f(0.28,0.3,0.34),clamp(N.y*0.5+0.5,0.0,1.0));}
else{let su=evalAtmosphereBase(vec3f(N.x*0.5,max(N.y*0.7+0.3,0.08),N.z*0.5),u_frame);di=mix(u_frame.groundFog.rgb*(0.28+0.35*max(sd.y,0.05)),mix(u_frame.skyHorizon.rgb*0.72,su,0.55),smoothstep(-0.35,0.85,N.y));}
rd+=(vec3f(1.0)-fSch(nv,F0))*(1.0-mt)*al*di*(ap*ao);
var R=reflect(-V,N);if(abs(an)>0.02){let bd=select(T,B,an>0.0);R=reflect(-V,safeNormalize(mix(N,safeNormalize(cross(cross(V,bd),bd),N),abs(an)*0.45),N));}
let re=select(evalAtmosphereBase(vec3f(R.x*0.4,max(R.y*0.4+0.25,0.05),R.z*0.4),u_frame),vec3f(0.16,0.18,0.22),u_frame.modeParams.x==5u);
let so=clamp(pow(nv+ao,exp2(-16.0*rg-1.0))-1.0+ao,0.05,1.0);
rd+=mix(evalSkyRadiance(R,u_frame,true),re,clamp(rg*rg*1.15,0.0,1.0))*envBrdf(F0,rg,nv)*(ap*so);
if(cc>0.005){rd+=mix(evalSkyRadiance(reflect(-V,N),u_frame,true),re,cr*cr)*envBrdf(vec3f(0.04),cr,nv)*(cc*ap*so);}
rd=applyAerialFog(rd+em,i.worldPos,u_frame);
if(u_frame.modeParams.x!=5u&&u_frame.skyHorizon.w>1e-5){let tf=i.worldPos-u_frame.camPosTime.xyz;let ds=length(tf);let ht=smoothstep(min(u_frame.camUpFar.w*0.32,145.0),min(u_frame.camUpFar.w*0.8,380.0),ds);if(ht>1e-4){rd=mix(rd,evalSkyRadiance(tf/max(ds,1e-4),u_frame,false),ht);}}
return vec4f(max(rd,vec3f(0.0)),1.0);}`;

const PBR_FS = `${PBR_HDR}@fragment fn fs_pbr(i:PbrVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let m=materials[i.materialId];
let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let Ng=select(Ng0,-Ng0,!ff&&m.windFlags.z>0.5);
let us=max(m.texMapping.y,0.001);let li=i32(round(m.texMapping.x));let ht=li>=0;let lu=u32(max(li,0));let tw=clamp(m.texMapping.z,0.0,1.0);let ns=m.texMapping.w;
var ta=vec4f(1.0);var to=vec4f(1.0,1.0,1.0,0.5);var N=Ng;
if(ht){if(tw<0.01){let uv=i.uv*us;let gx=ux*us;let gy=uy*us;ta=textureSampleGrad(albedoTex,texSampler,uv,lu,gx,gy);let tn=textureSampleGrad(normalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;to=textureSampleGrad(ormTex,texSampler,uv,lu,gx,gy);N=safeNormalize(cotF(Ng,dx,dy,ux,uy)*vec3f(tn.xy*ns,max(tn.z,0.05)),Ng);}
else{let w0=pow(abs(Ng),vec3f(6.0));let bw=w0/max(w0.x+w0.y+w0.z,1e-5);let tp=i.worldPos*us;let px=dx*us;let py=dy*us;
let tra=textureSampleGrad(albedoTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x+textureSampleGrad(albedoTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y+textureSampleGrad(albedoTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;
let tro=textureSampleGrad(ormTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x+textureSampleGrad(ormTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y+textureSampleGrad(ormTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;
let nX=textureSampleGrad(normalTex,texSampler,tp.zy,lu,px.zy,py.zy).xyz*2.0-1.0;let nY=textureSampleGrad(normalTex,texSampler,tp.xz,lu,px.xz,py.xz).xyz*2.0-1.0;let nZ=textureSampleGrad(normalTex,texSampler,tp.xy,lu,px.xy,py.xy).xyz*2.0-1.0;
let tX=vec3f(nX.xy*ns+Ng.zy,abs(nX.z)*Ng.x);let tY=vec3f(nY.xy*ns+Ng.xz,abs(nY.z)*Ng.y);let tZ=vec3f(nZ.xy*ns+Ng.xy,abs(nZ.z)*Ng.z);
let trN=safeNormalize(vec3f(tX.z,tX.y,tX.x)*bw.x+vec3f(tY.x,tY.z,tY.y)*bw.y+tZ*bw.z,Ng);
if(tw>0.99){ta=tra;to=tro;N=trN;}else{let uv=i.uv*us;let gx=ux*us;let gy=uy*us;let ua=textureSampleGrad(albedoTex,texSampler,uv,lu,gx,gy);let uo=textureSampleGrad(ormTex,texSampler,uv,lu,gx,gy);let un=textureSampleGrad(normalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;ta=mix(ua,tra,tw);to=mix(uo,tro,tw);N=safeNormalize(mix(safeNormalize(cotF(Ng,dx,dy,ux,uy)*vec3f(un.xy*ns,max(un.z,0.05)),Ng),trN,tw),Ng);}}}
if(m.optics.w>0.001&&ta.a<m.optics.w){discard;}
let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;
var al=m.baseColorRough.rgb*ta.rgb;
var rg=clamp(m.baseColorRough.w*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);
var mt=clamp(m.metalClearcoat.x*select(select(1.0,mix(0.88,1.06,to.b),ht&&m.metalClearcoat.x>0.5),to.b,ex&&ht),0.0,1.0);
if(i.instSeed>0.001){al*=mix(vec3f(0.86,0.92,0.84),vec3f(1.12,1.06,0.94),i.instSeed);}
let cv=clamp(i.attr.y,0.05,1.0);let ew=clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x;
if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}
let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);
al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));
if(m.anisoParams.w>0.005&&u_frame.modeParams.x!=5u){let mp=fbm2(i.worldPos.xz*0.35+vec2f(4.1,2.7));let mm=clamp(smoothstep(0.56,0.86,N.y)*smoothstep(u_frame.waterWind.x+0.65,u_frame.waterWind.x+2.2,i.worldPos.y)*smoothstep(0.32,0.72,mp)*m.anisoParams.w,0.0,0.85);al=mix(al,mix(vec3f(0.055,0.125,0.042),vec3f(0.135,0.215,0.068),mp),mm);rg=mix(rg,0.86,mm);mt*=(1.0-mm);}
var cc=m.metalClearcoat.y;var cr=clamp(m.metalClearcoat.z,0.03,0.95);
if(m.anisoParams.z>0.005&&u_frame.modeParams.x!=5u){let wb=(1.0-smoothstep(-0.15,0.52,i.worldPos.y-(u_frame.waterWind.x+0.08*sin(u_frame.camPosTime.w*1.4+i.worldPos.x*0.4+i.worldPos.z*0.3))))*m.anisoParams.z;if(wb>0.005){al*=mix(1.0,0.42,wb*(1.0-mt));rg=mix(rg,0.1,wb*0.88);cc=max(cc,wb*0.75);cr=mix(cr,0.06,wb);}}
var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if((mf&2u)!=0u&&ht){em*=textureSampleGrad(albedoTex,texSampler,i.uv*us,lu+1u,ux*us,uy*us).rgb;}
return shadePbrSurface(i,m,Ng,N,dx,dy,ux,uy,al,rg,mt,cc,cr,ao,em);}`;

export const PBR_GROUP0_BINDINGS_WGSL = `${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var normalTex:texture_2d_array<f32>;@group(0)@binding(4)var ormTex:texture_2d_array<f32>;@group(0)@binding(5)var texSampler:sampler;@group(0)@binding(6)var shadowMap:texture_depth_2d_array;@group(0)@binding(7)var shadowSampler:sampler_comparison;@group(0)@binding(8)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(9)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(10)var<storage,read>clusterIndices:array<u32>;`;
export const PBR_SHADING_INCLUDE_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${PBR_HDR}`;

const PBR_M_VS = `@vertex fn vs_pbr_mesh(v:VertexIn,@builtin(instance_index)ii:u32)->PbrVsOut{let n=instances[ii];let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let ln=safeNormalize(v.normal,vec3f(0.0,1.0,0.0));let lr=v.position-ln*dot(v.position,ln);return PbrVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.uv,v.attr,vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr)),n.ids.y,n.ids.w,0.0);}`;
const PBR_SK_VS = `@vertex fn vs_pbr_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PbrVsOut{let n=instances[ii];let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let ln=safeNormalize(sg.norm,vec3f(0.0,1.0,0.0));let lr=sg.pos-ln*dot(sg.pos,ln);return PbrVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.uv,v.attr,vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr)),n.ids.y,n.ids.w,0.0);}`;
const PBR_SC_VS = `@vertex fn vs_pbr_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->PbrVsOut{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];let wp=scWp(r,q,v.position,v.attr.z,m,u_frame);let ln=safeNormalize(v.normal,vec3f(0.0,1.0,0.0));return PbrVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0)),v.uv,v.attr,qRot(q,v.position-ln*dot(v.position,ln)),mid,(r.packed.z&65535u)+1048576u+(ri&65535u),max(f32(r.packed.w&65535u)/65535.0,0.01));}`;

export const PBR_MESH_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_I}${PBR_FS}${PBR_M_VS}`;
export const PBR_MESH_SKINNED_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${SKIN_G1}${SKIN_H}${PBR_FS}${PBR_SK_VS}`;
export const PBR_SCATTER_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_SC}${PBR_FS}${PBR_SC_VS}`;

export function buildCustomFieldPbrWgsl(fieldWgsl, mode = 'mesh') {
  const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
  const s = String(fieldWgsl || ''), hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const pre = (!hIn ? 'struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f};\n' : '') +
    (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hCam = !hIn || /\bcameraPos\s*:/.test(s), hU = /\bstruct\s+G4FieldUniforms\b/.test(s), hAo = /\bao\s*:/.test(s), hNo = /\bnormalOffset\s*:/.test(s);
  const hH = !hOut || /\bheight\s*:/.test(s), hEm = !hOut || /\bemissive\s*:/.test(s), hCo = !hOut || /\bclearcoat\s*:/.test(s);
  const g1 = m === 'skinned' ? `${SKIN_G1}${SKIN_H}` : m === 'scatter' ? G1_SC : G1_I;
  const vs = m === 'skinned' ? PBR_SK_VS : m === 'scatter' ? PBR_SC_VS : PBR_M_VS;
  return `${PBR_SHADING_INCLUDE_WGSL}${g1}\n${pre}${s}
@fragment fn fs_pbr(i:PbrVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let mt=materials[i.materialId];
let n0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let Ng=select(n0,-n0,!ff&&mt.windFlags.z>0.5);
let Vf=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
let fi=G4FieldInput(i.worldPos,Ng,i.uv,u_frame.camPosTime.w,i.attr.x,i.attr.y,i.attr.w${hCam ? ',Vf,u_frame.camPosTime.xyz' : ''});
${hU ? 'var g4u:G4FieldUniforms;let fo=g4_eval_material(fi,g4u);' : 'let fo=g4_eval_material(fi);'}
var N=Ng;${hH ? 'let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,Ng);let r2=cross(Ng,dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-10)*(mt.texMapping.w*0.35),Ng);' : ''}
${hNo ? 'N=safeNormalize(N+fo.normalOffset,Ng);' : ''}
let ao=clamp(mix(1.0,clamp(i.attr.y,0.05,1.0),clamp(mt.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);
return shadePbrSurface(i,mt,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0)),clamp(fo.roughness,0.03,0.98),clamp(fo.metallic,0.0,1.0),${hCo ? 'max(mt.metalClearcoat.y,clamp(fo.clearcoat,0.0,1.0))' : 'mt.metalClearcoat.y'},clamp(mt.metalClearcoat.z,0.03,0.95),ao,${hEm ? 'max(fo.emissive,vec3f(0.0))' : '(mt.emissiveStrength.rgb*mt.emissiveStrength.w)'});}${vs}`;
}

const TRANS_HDR = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var opqTex:texture_2d<f32>;@group(0)@binding(3)var opqDep:texture_depth_2d;@group(0)@binding(4)var linS:sampler;@group(0)@binding(5)var shadowMap:texture_depth_2d_array;@group(0)@binding(6)var shadowSampler:sampler_comparison;${G1_I}`;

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
let lc=min(u_frame.modeParams.z,8u);for(var li=0u;li<lc;li++){let lt=u_frame.lights[li];if(lt.spotExtra.w<0.5){continue;}let tl=lt.posRange.xyz-i.wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,1.0);if(d2>=rn*rn){continue;}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+0.4);
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
sp+=lt.colorPower.rgb*(dGgx(max(dot(N,safeNormalize(V+L,N)),0.0),0.085)*0.045*max(dot(N,L),0.0)*at);}
var wc=mix(sb*tr+vc*(vec3f(1.0)-tr),evalSkyRadiance(vec3f(R.x,max(R.y,0.015),R.z),u_frame,true),fSch(nv,vec3f(0.02)).r)+sp;
let f1=fbm2(i.wp.xz*1.65+wd*(t*0.35));let fm=clamp(max(max(smoothstep(0.18,0.62,(1.0-smoothstep(0.02,0.92,wdpt))*(0.65+0.55*(sin(wdpt*9.5-t*2.8+f1*4.5)*0.5+0.5))*(0.55+0.65*f1)),(1.0-smoothstep(0.0,0.16,wdpt))*(0.6+0.4*vn2(i.wp.xz*4.8-wd*(t*0.6)))),smoothstep(0.74,1.15,i.cr+f1*0.35)*clamp((u_frame.waterWind.y-4.0)*0.08,0.0,0.65)),0.0,0.95);
wc=mix(wc,vec3f(0.92,0.95,0.98)*(u_frame.sunColorAmb.rgb*(max(nl,0.1)*u_frame.sunDirPower.w*0.24*sv)+mix(u_frame.skyHorizon.rgb,u_frame.skyZenith.rgb,0.4)*(0.45*max(u_frame.sunColorAmb.w,0.3))),fm);
wc=applyAerialFog(mix(sb,wc,clamp(max(smoothstep(0.0,0.06,rw),fm),0.0,1.0)),i.wp,u_frame);
if(u_frame.modeParams.x!=5u){let dH=smoothstep(min(fp*0.11,54.0),min(fp*0.3,118.0),cd);wc=mix(wc,evalSkyRadiance(vd,u_frame,false),clamp(max(dH*dH,(1.0-smoothstep(0.0,0.09,abs(vd.y)))*smoothstep(38.0,96.0,cd)),0.0,1.0));}
return vec4f(max(wc,vec3f(0.0)),1.0);}`;

export const GLASS_WGSL = `${TRANS_HDR}struct GO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)at:vec4f,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32};
@vertex fn vs_glass(v:VertexIn,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];let wp=xPos(n,v.position);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.attr,n.ids.y,n.ids.w);}
fn gEnv(N:vec3f,V:vec3f,rg:f32,ir:f32,wp:vec3f)->vec3f{let nv=max(dot(N,V),1e-4);let R=reflect(-V,N);var rf=evalSkyRadiance(R,u_frame,true)*fDiel(nv,ir);
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let H=safeNormalize(V+sn,N);let nl=max(dot(N,sn),0.0);let a=max(rg*rg,0.002);
rf+=u_frame.sunColorAmb.rgb*(fDiel(max(dot(V,H),0.0),ir)*dGgx(max(dot(N,H),0.0),a)*vGgx(nv,nl,a)*nl*u_frame.sunDirPower.w);
if(u_frame.modeParams.x==5u){var bp=array<vec4f,3>(u_frame.studioBox0Pos,u_frame.studioBox1Pos,u_frame.studioBox2Pos);var bc=array<vec4f,3>(u_frame.studioBox0Col,u_frame.studioBox1Col,u_frame.studioBox2Col);
for(var i=0u;i<3u;i++){let L0=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let aw=clamp(bc[i].w,0.06,0.85);let c2r=dot(L0,R)*R-L0;let Lr=safeNormalize(L0+c2r*clamp(aw/max(length(c2r),1e-4),0.0,1.0),L0);let nlr=max(dot(N,Lr),0.0);
if(nlr>0.0){let Hb=safeNormalize(V+Lr,N);let a1=max(rg*rg+aw*0.14,0.003);rf+=bc[i].rgb*(fDiel(max(dot(V,Hb),0.0),ir)*dGgx(max(dot(N,Hb),0.0),a1)*vGgx(nv,nlr,a1)*nlr*pw*0.9);}}}
let lc=min(u_frame.modeParams.z,8u);for(var li=0u;li<lc;li++){let lt=u_frame.lights[li];if(lt.spotExtra.w<0.5){continue;}let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.5);if(d2>=rn*rn){continue;}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);let Hl=safeNormalize(V+L,N);let nll=max(dot(N,L),0.0);
rf+=lt.colorPower.rgb*(fDiel(max(dot(V,Hl),0.0),ir)*dGgx(max(dot(N,Hl),0.0),a)*vGgx(nv,nll,a)*nll*(lt.colorPower.w*wn*wn)/(d2+0.12));}return rf;}
@fragment fn fs_glass_back(i:GO)->@location(0)vec4f{if(u_frame.modeParams.y!=0u){discard;return vec4f(0.0);}let m=materials[i.mid];let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));let N=-safeNormalize(i.wn,vec3f(0.0,1.0,0.0));return vec4f(gEnv(N,V,clamp(m.baseColorRough.w,0.02,0.65),max(m.metalClearcoat.w,1.05),i.wp)*0.28*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*max(m.optics.y*max(i.at.w,0.25),0.005))*m.baseColorRough.rgb,1.0);}
@fragment fn fs_glass_front(i:GO)->@location(0)vec4f{let m=materials[i.mid];let N=safeNormalize(i.wn,vec3f(0.0,1.0,0.0));let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,m.baseColorRough.rgb,N,m.baseColorRough.w,i.at.x,i.at.y,i.clip.z,i.pid,u_frame);}
let ir=max(m.metalClearcoat.w,1.05);let rg=clamp(m.baseColorRough.w,0.02,0.85);let tr=clamp(m.optics.x,0.05,1.0);let th=max(m.optics.y*max(i.at.w,0.25),0.004);let dp=clamp(m.optics.z,0.0,0.18);
let nv=max(dot(N,V),1e-4);let F=fDiel(nv,ir);let uv=i.clip.xy*u_frame.viewport.zw;let bo=vec2f(dot(N,safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0))),-dot(N,safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0))))*((ir-1.0)*clamp(th*0.35+0.035,0.015,0.16)*(1.0-nv*0.55));
let bg=vec3f(textureSampleLevel(opqTex,linS,clamp(uv-bo*(1.0-dp*1.4),vec2f(0.002),vec2f(0.998)),0.0).r,textureSampleLevel(opqTex,linS,clamp(uv-bo,vec2f(0.002),vec2f(0.998)),0.0).g,textureSampleLevel(opqTex,linS,clamp(uv-bo*(1.0+dp*1.4),vec2f(0.002),vec2f(0.998)),0.0).b);
let ct=sqrt(max(1.0-(1.0-nv*nv)/(ir*ir),0.02));let tx=bg*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*(th/max(ct,0.15)))*mix(vec3f(1.0),m.baseColorRough.rgb,0.55)*((1.0-F)*tr);
let rm=evalSkyRadiance(reflect(-V,N),u_frame,true)*(pow(1.0-nv,4.0)*(0.18+0.35*clamp(i.at.x,0.0,1.0)));
return vec4f(max(applyAerialFog(tx+gEnv(N,V,rg,ir,i.wp)+rm+m.emissiveStrength.rgb*m.emissiveStrength.w,i.wp,u_frame),vec3f(0.0)),1.0);}`;

export const CLUSTER_LIGHTS_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(2)var<storage,read_write>clusterGrid:array<vec2u>;@group(0)@binding(3)var<storage,read_write>clusterIndices:array<u32>;
@compute @workgroup_size(64,1,1)fn cs_cluster_lights(@builtin(global_invocation_id)g:vec3u){let ci=g.x;if(ci>=2304u){return;}
let cx=ci%16u;let cy=(ci/16u)%9u;let cz=ci/144u;let rV=u_frame.camRightNear.xyz;let uV=u_frame.camUpFar.xyz;let rL=max(length(rV),1e-5);let uL=max(length(uV),1e-5);
let rU=rV/rL;let uU=uV/uL;let fU=safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0));let zn=max(u_frame.camRightNear.w,0.01);let zr=max(u_frame.camUpFar.w,zn+1.0)/zn;
let z0=zn*pow(zr,f32(cz)*0.0625);let z1=zn*pow(zr,f32(cz+1u)*0.0625);let x0=(f32(cx)*0.125-1.0)*rL;let x1=(f32(cx+1u)*0.125-1.0)*rL;
let yt=(1.0-f32(cy)*(2.0/9.0))*uL;let yb=(1.0-f32(cy+1u)*(2.0/9.0))*uL;let mn=vec3f(min(x0*z0,x0*z1),min(yb*z0,yb*z1),z0);let mx=vec3f(max(x1*z0,x1*z1),max(yt*z0,yt*z1),z1);
let tot=min(u_frame.modeParams.z,256u);let bs=ci*64u;var cn=0u;
for(var i=0u;i<tot;i++){let lt=clusterLights[i];if(lt.spotExtra.w<0.5){continue;}let rn=max(lt.posRange.w,0.25);let rl=lt.posRange.xyz-u_frame.camPosTime.xyz;let lp=vec3f(dot(rl,rU),dot(rl,uU),dot(rl,fU));let d=lp-clamp(lp,mn,mx);if(dot(d,d)<=rn*rn){clusterIndices[bs+cn]=i;cn+=1u;if(cn>=64u){break;}}}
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

export const SSAO_GEN_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var dT:texture_depth_2d;@group(0)@binding(2)var cT:texture_2d<f32>;@group(0)@binding(3)var sL:sampler;${POST_VS}
fn vpD(uv:vec2f,dz:f32)->vec3f{let nd=vec2f(uv.x*2.0-1.0,1.0-uv.y*2.0);return(u_frame.camFwdFov.xyz+nd.x*u_frame.camRightNear.xyz+nd.y*u_frame.camUpFar.xyz)*rzLin(dz,u_frame.camRightNear.w,u_frame.camUpFar.w);}
@fragment fn fs_ssao_gen(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);let d0=textureLoad(dT,fp,0);if(d0<=1e-6){return vec4f(0.0,0.0,0.0,1.0);}
let iv=u_frame.viewport.zw;let u0=(vec2f(fp)+0.5)*iv;let p0=vpD(u0,d0);let lz=rzLin(d0,u_frame.camRightNear.w,u_frame.camUpFar.w);
let dL=textureLoad(dT,max(fp-vec2i(1,0),vec2i(0)),0);let dR=textureLoad(dT,min(fp+vec2i(1,0),mx),0);let dU=textureLoad(dT,max(fp-vec2i(0,1),vec2i(0)),0);let dD=textureLoad(dT,min(fp+vec2i(0,1),mx),0);
let dx=select(p0-vpD(u0-vec2f(iv.x,0.0),dL),vpD(u0+vec2f(iv.x,0.0),dR)-p0,abs(dR-d0)<abs(dL-d0));let dy=select(p0-vpD(u0-vec2f(0.0,iv.y),dU),vpD(u0+vec2f(0.0,iv.y),dD)-p0,abs(dD-d0)<abs(dU-d0));
var N=safeNormalize(cross(dy,dx),-u_frame.camFwdFov.xyz);if(dot(N,-p0)<0.0){N=-N;}
let wr=clamp(lz*max(u_frame.ssaoParams.w,0.042),0.006,1.45);let mnB=max(wr*0.2,0.003);let mxB=min(2.8,max(wr*2.2,0.04));
let sr=clamp((wr/max(lz,1e-4))*(vp.y*0.5/max(length(u_frame.camUpFar.xyz),0.1)),3.0,18.0);let ig=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715))));
let gi=u_frame.ssaoParams.z>0.001;var oc=0.0;var bs=vec3f(0.0);
for(var k=0u;k<8u;k++){let ag=ig*TWO_PI+(f32(k)+0.5)*(TWO_PI*0.125);let sp=clamp(fp+vec2i(round(vec2f(cos(ag),sin(ag))*(sr*(f32(k&3u)+0.45+ig*0.45)*0.25))),vec2i(0),mx);
let dS=textureLoad(dT,sp,0);if(dS<=1e-6){continue;}let su=(vec2f(sp)+0.5)*iv;let v=vpD(su,dS)-p0;let d2=dot(v,v);let id=inverseSqrt(max(d2,1e-8));let sh=dot(v,N)*id;let ds=d2*id;
oc+=max(sh-0.14,0.0)*smoothstep(wr*2.1,wr*0.25,ds);
if(gi&&sh>0.08){let nd=ds/max(wr*1.8,1e-4);let ba=smoothstep(mnB,mnB*2.4,ds)*smoothstep(mxB,mxB*0.25,ds)*(max(sh-0.08,0.0)/(1.0+nd*nd*3.0));
if(ba>1e-4){let rc=max(textureSampleLevel(cT,sL,su,0.0).rgb,vec3f(0.0));bs+=rc/(1.0+dot(rc,vec3f(0.2126,0.7152,0.0722))*1.15)*ba;}}}
return vec4f(bs*0.19375,clamp(1.0-oc*0.20625,0.22,1.0));}`;

export const SSAO_BLUR_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var sT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_depth_2d;@group(0)@binding(3)var<uniform>uB:vec4f;@group(0)@binding(4)var sL:sampler;${POST_VS}
@fragment fn fs_ssao_blur(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;
let d0=textureLoad(dT,clamp(vec2i(i.uv*vp),vec2i(0),mx),0);if(d0<=1e-6){return vec4f(0.0,0.0,0.0,1.0);}let z0=rzLin(d0,np,fp);let iz=1.0/max(z0*0.04,0.008);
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

export const COMPOSITE_AGX_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var hT:texture_2d<f32>;@group(0)@binding(2)var bT:texture_2d<f32>;@group(0)@binding(3)var sL:sampler;@group(0)@binding(4)var aT:texture_2d<f32>;${POST_VS}
fn lm(c:vec3f)->f32{return dot(c,vec3f(0.2126,0.7152,0.0722));}
fn agx(ci:vec3f)->vec3f{let c=max(ci,vec3f(0.0));var v=vec3f(dot(vec3f(0.84248,0.07843,0.07922),c),dot(vec3f(0.04233,0.87847,0.07917),c),dot(vec3f(0.04238,0.07843,0.87914),c));
v=(clamp(log2(max(v,vec3f(1e-6))),vec3f(-12.47393),vec3f(4.026069))+12.47393)/16.5;let v2=v*v;let v4=v2*v2;v=15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+0.4298*v2+0.1191*v-0.00232;
v=clamp(vec3f(dot(vec3f(1.19688,-0.09802,-0.09903),v),dot(vec3f(-0.0529,1.1519,-0.09896),v),dot(vec3f(-0.05297,-0.09804,1.15107),v)),vec3f(0.0),vec3f(1.0));
var p=pow(max(v*mix(0.8,1.0,smoothstep(0.0,0.25,lm(v))),vec3f(1e-6)),vec3f(1.18));let pl=lm(p);return clamp(mix(vec3f(pl),p,mix(1.16,1.02,smoothstep(0.55,0.95,pl))),vec3f(0.0),vec3f(1.0));}
@fragment fn fs_composite(i:PostOut)->@location(0)vec4f{var h=max(textureLoad(hT,clamp(vec2i(i.clip.xy),vec2i(0),vec2i(u_frame.viewport.xy)-vec2i(1)),0).rgb,vec3f(0.0));let a=u_frame.modeParams.y;
if(a!=0u){let x=clamp(h,vec3f(0.0),vec3f(1.0));return vec4f(select(x,select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308)),a==1u),1.0);}
if(u_frame.ssaoParams.x>0.5){let sa=textureSampleLevel(aT,sL,i.uv,0.0);h*=mix(1.0,clamp(sa.a,0.0,1.0),u_frame.ssaoParams.y*(1.0-smoothstep(0.65,2.2,lm(h))));h+=max(sa.rgb,vec3f(0.0))*u_frame.ssaoParams.z;}
let v=i.uv*2.0-1.0;return vec4f(agx((h+max(textureSampleLevel(bT,sL,i.uv,0.0).rgb,vec3f(0.0))*u_frame.renderParams.y)*max(u_frame.renderParams.x,0.05)*clamp(1.0-dot(v,v)*u_frame.renderParams.w,0.72,1.0)),1.0);}`;

const PICK_HDR = `${COMMON_WGSL}${G0_FM}`;
const PICK_TAIL = `struct PO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32};@fragment fn fs_pick(i:PO)->@location(0)vec4u{return vec4u(i.pid,0u,0u,1u);}`;
export const PICK_MESH_WGSL = `${PICK_HDR}${G1_I}${PICK_TAIL}@vertex fn vs_pick_mesh(v:VertexIn,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];let m=materials[n.ids.y];return PO(u_frame.viewProj*vec4f(wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame),1.0),n.ids.w);}`;
export const PICK_SKINNED_WGSL = `${PICK_HDR}${SKIN_G1}${SKIN_H}${PICK_TAIL}@vertex fn vs_pick_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];let m=materials[n.ids.y];let sg=evSk(v,vi);return PO(u_frame.viewProj*vec4f(wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame),1.0),n.ids.w);}`;
export const PICK_SCATTER_WGSL = `${PICK_HDR}${G1_SC}${PICK_TAIL}@vertex fn vs_pick_scatter(v:VertexIn,@builtin(instance_index)ii:u32)->PO{let ri=visibleIndices[ii];let r=scatterRecords[ri];return PO(u_frame.viewProj*vec4f(scWp(r,uScQ(r),v.position,v.attr.z,materials[r.packed.z>>16u],u_frame),1.0),(r.packed.z&65535u)+1048576u+(ri&65535u));}`;
