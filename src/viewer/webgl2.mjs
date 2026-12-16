// @gelatin/engine/viewer/webgl2: WebGL 2 parity renderer (normal/ORM/AO/emissive maps, 64 forward lights, lazy L2 SH + HDRI IBL,
// auto-instancing, UBOs & WebGLSampler pool, CPU frustum culling, GL state cache, Float64 RTE, multi-view, ortho, O(1) glass AgX).
import { AOV_MODES, applyCameraRoll, clamp, ENV_MODES, frustumFromViewProj, mat4, VERTEX_STRIDE_BYTES, VERTEX_STRIDE_FLOATS, warnOnce, wornMaterial } from '../core/index.mjs';
import { writePose } from '../gpu/live-scene.mjs';
let glPrimMod = null;
const loadGlPrims = () => glPrimMod ? Promise.resolve(glPrimMod) : import('../gpu/point-cloud.mjs').then((m) => (glPrimMod = m));
import { extractFieldUniforms, packUniforms } from '../gpu/field-uniforms.mjs';
import { OCEAN_WAVES } from '../gpu/ocean.mjs';
import { shadowSphere, sunAreas, sunMatrix } from '../gpu/sun-shadow.mjs';
import { describe, FallbackRenderer, indicesOf, isMirrored, isSolid, isTwoSided, normalMatrix, openTexture, readScatter } from './fallback.mjs';

const glf = (n) => (Number.isInteger(n) ? `${n}.` : String(n));
const MAX_LT = 64, RTE_D = 256;
const SLOTS = ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture', 'anisotropyTexture', 'thicknessTexture'];
const SNAMES = ['bt', 'uNormMap', 'uOrmMap', 'uAoMap', 'uEmisMap', 'uAnisoMap', 'uThickMap'];
const UNITS = { bt: 0, sm: 1, jt: 2, bg: 3, uNormMap: 4, uOrmMap: 5, uAoMap: 6, uEmisMap: 7, uHdriMap: 8, uLocSm: 9, uAnisoMap: 10, uThickMap: 11 };
const SUNITS = [0, 4, 5, 6, 7, 10, 11];
const TOPO = { 'point-list': 0, 'line-list': 1, 'line-strip': 3 };

const head = (ubo, lt) => `#version 300 es
precision highp float;precision highp int;precision highp sampler2DShadow;
${ubo ? `layout(std140) uniform FrameBlock{vec4 E[16];vec4 H[10];};${lt ? `layout(std140) uniform LightBlock{vec4 LC;vec4 LT[${MAX_LT * 4}];};` : ''}`
    : `uniform vec4 E[16],H[10];${lt ? `uniform vec4 LC;uniform vec4 LT[${MAX_LT * 4}];` : ''}`}
uniform vec4 M[23];uniform uint pid;
const float PI=3.14159265,TAU=6.28318531;
#define SUN E[1].xyz
#define TIME E[0].w
#define STUDIO (E[3].w==5.)
`;

const TEX = `uniform sampler2D bt,uNormMap,uOrmMap,uAoMap,uEmisMap,uAnisoMap,uThickMap;in vec2 uv0,uv1;
vec2 muvS(int s,bool tc){vec4 a=s==0?M[8]:M[11+s*2];vec2 r=s==0?M[9].xy:M[12+s*2].xy,p=(tc?uv1:uv0)*a.zw;return vec2(p.x*r.x+p.y*r.y,p.y*r.x-p.x*r.y)+a.xy;}
vec2 muv(bool s){return muvS(0,s);}
vec4 tex(){return M[10].x<.5?vec4(1.):texture(bt,muvS(0,M[10].y>.5));}
`;

const SKY = `uniform sampler2D uHdriMap;
const mat3 AGX_A=mat3(.84248,.04233,.04238,.07843,.87847,.07843,.07922,.07917,.87914),AGX_B=mat3(1.19688,-.0529,-.05297,-.09802,1.1519,-.09804,-.09903,-.09896,1.15107);
vec3 agxP(vec3 v){vec3 v2=v*v,v4=v2*v2;return 15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+.4298*v2+.1191*v-.00232;}
vec3 agx(vec3 c){return clamp(AGX_B*agxP((clamp(log2(max(AGX_A*max(c,vec3(0.)),vec3(1e-6))),-12.47393,4.026069)+12.47393)/16.5),0.,1.);}
vec4 show(vec3 c,float a){return vec4(agx(c*max(E[7].z,.05)),a);}
vec3 hSmp(vec3 d,float l){vec3 s=normalize(d);vec4 t=textureLod(uHdriMap,vec2(fract((atan(s.z,s.x)+H[0].y)/TAU+.5),acos(clamp(s.y,-1.,1.))/PI),clamp(l,0.,abs(H[0].z)));return(H[0].z<0.?t.rgb*exp2(t.a*255.-128.):t.rgb)*H[0].x;}
vec3 shIrr(vec3 n){float c=cos(H[0].y),s=sin(H[0].y);vec3 r=vec3(n.x*c-n.z*s,n.y,n.x*s+n.z*c);return max(H[1].rgb+H[2].rgb*r.y+H[3].rgb*r.z+H[4].rgb*r.x+H[5].rgb*(r.x*r.y)+H[6].rgb*(r.y*r.z)+H[7].rgb*(3.*r.z*r.z-1.)+H[8].rgb*(r.x*r.z)+H[9].rgb*(r.x*r.x-r.y*r.y),vec3(0.))*H[0].x;}
vec3 studio(vec3 d,bool cards){float y=clamp(d.y,-1.,1.);vec3 c=mix(vec3(.045,.052,.068),vec3(.018,.022,.03),pow(max(y,0.),.55));c=mix(c,vec3(.014,.016,.021),1.-smoothstep(-.35,.04,y))+vec3(.028,.034,.046)*pow(max(1.-abs(y-.06)*2.1,0.),3.);
if(cards)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;vec3 X=normalize(cross(abs(b.y)>.94?vec3(1.,0.,0.):vec3(0.,1.,0.),b.xyz)),Y=cross(b.xyz,X);float a=dot(d,b.xyz);
if(a>.05){vec3 p=d/a-b.xyz;float w=max(q.w,.08),h=w*.55,u=dot(p,X),v=dot(p,Y);c+=q.rgb*(b.w*.85*(1.-smoothstep(-.02,.06,max(abs(u)-w,abs(v)-h)))*(1.-.25*clamp(length(vec2(u/w,v/h)),0.,1.)));}}return c;}
vec3 atmo(vec3 d){float c=clamp(dot(d,SUN),-1.,1.),y=clamp(d.y,0.,1.),n=max(1.6084-1.56*c,.008);
vec3 k=mix(E[3].rgb,E[4].rgb,pow(1.-y,3.2))+E[2].rgb*(.55*(1.-smoothstep(-.05,.42,clamp(SUN.y,-.2,1.)))*pow(1.-y,6.)*pow(max(c*.5+.5,0.),3.)+.14*pow(1.-y,4.)+(.3916/(4.*PI*n*sqrt(n)))*(E[3].w==3.?.015:.055)*max(E[1].w*.32,.25));
if(d.y<0.)k=mix(k,E[5].rgb*max(E[2].w,.2),1.-smoothstep(-.35,0.,d.y));return max(k,vec3(0.));}
vec3 sky(vec3 v,bool sun){vec3 d=normalize(v);if(STUDIO)return studio(d,sun);vec3 c=atmo(d);float k=clamp(dot(d,SUN),-1.,1.);
if(sun)c+=E[3].w==3.?vec3(.78,.86,1.)*(smoothstep(.9991,.99965,k)*4.5+pow(max(k,0.),48.)*.28):E[2].rgb*(smoothstep(.99935,.99982,k)*28.+pow(max(k,0.),220.)*2.2)*max(E[1].w*.35,.4);return c;}
vec3 envSky(vec3 d,float l){return H[0].w>.5?hSmp(d,l):sky(d,true);}
vec3 fastEnv(vec3 d,bool sun){float y=clamp(d.y,0.,1.),t=1.-y,sd2=clamp(dot(d,SUN)*.5+.5,0.,1.);
vec3 c=mix(E[8].rgb,mix(E[10].rgb,E[9].rgb,sd2*sd2),t*t*t);if(d.y<0.)c=mix(c,E[12].rgb,1.-smoothstep(-.35,0.,d.y));
if(sun){float k=max(dot(d,SUN),0.),k2=k*k,k4=k2*k2,k16=k4*k4*k4*k4;
c+=E[3].w==3.?vec3(.78,.86,1.)*(smoothstep(.9991,.99965,k)*4.5+k16*k16*k16*.28):E[2].rgb*(smoothstep(.99935,.99982,k)*28.+k16*k16*k16*k16*2.2)*max(E[1].w*.35,.4);}return c;}
`;

const LIGHT = `in vec3 wp,wn,wr;in vec4 at,vc,wt;flat in float sd,rs,wSc;out vec4 fc;uniform int A;uniform sampler2DShadow sm;uniform mat4 LM;uniform vec3 ST;
vec3 vDir(vec3 p){return E[14].w>.5?normalize(cross(E[14].xyz,E[15].xyz)):normalize(E[0].xyz-p);}
vec3 air(vec3 c){if(STUDIO||E[4].w<=1e-5)return c;vec3 t=wp-E[0].xyz;float s=length(t);vec3 d=t/max(s,1e-4);float h=exp(-max(wp.y-E[6].x,0.)*max(E[5].w,.002));
return mix(c,fastEnv(normalize(vec3(d.x,max(d.y,.005),d.z)),false),clamp(1.-exp(-s*E[4].w*(.35+.65*h)),0.,.96));}
vec3 horizon(vec3 c){if(STUDIO||E[4].w<=1e-5)return c;vec3 t=wp-E[0].xyz;float s=length(t),h=smoothstep(min(E[7].y*.32,145.),min(E[7].y*.8,380.),s);return h>1e-4?mix(c,fastEnv(t/max(s,1e-4),false),h):c;}
vec3 fS(float c,vec3 F){float x=clamp(1.-c,0.,1.),x2=x*x;return F+(1.-F)*(x2*x2*x);}
float fD(float ci,float ir){float c=clamp(ci,0.,1.),q=ir*ir-1.+c*c;if(q<=0.)return 1.;float g=sqrt(q),a=(g-c)/(g+c),b=(c*(g+c)-1.)/max(c*(g-c)+1.,1e-5);return clamp(.5*a*a*(1.+b*b),0.,1.);}
vec3 evalSens(float opd,vec3 sh){float ph=TAU*opd*1e-9,p2=ph*ph;
vec3 xyz=vec3(5.4856e-13,4.4201e-13,5.2481e-13)*sqrt(TAU*vec3(4.3278e9,9.3046e9,6.6121e9))*cos(vec3(1.681e6,1.7953e6,2.2084e6)*ph+sh)*exp(-p2*vec3(4.3278e9,9.3046e9,6.6121e9));
xyz.x+=9.747e-14*sqrt(TAU*4.5282e9)*cos(2.2399e6*ph+sh.x)*exp(-4.5282e9*p2);xyz/=1.0685e-7;
return mat3(3.2404542,-.969266,.0556434,-1.5371385,1.8760108,-.2040259,-.4985314,.041556,1.0572252)*xyz;}
vec3 evalIrid(float n1,float n2,float c1,float th,vec3 f0){float i2=mix(n1,n2,smoothstep(0.,.03,th));
float s2=(n1/i2)*(n1/i2)*(1.-c1*c1),c2s=1.-s2;if(c2s<0.)return vec3(1.);float c2=sqrt(c2s);
float r0=(i2-n1)/(i2+n1),r12=fS(c1,vec3(r0*r0)).x,t121=1.-r12,p21=PI-(i2<n1?PI:0.);
vec3 sf=sqrt(clamp(f0,0.,.9999)),bI=(1.+sf)/max(1.-sf,1e-4),r1=(bI-i2)/(bI+i2),r23=fS(c2,r1*r1);
vec3 p23=vec3(bI.x<i2?PI:0.,bI.y<i2?PI:0.,bI.z<i2?PI:0.),ph=vec3(p21)+p23;float opd=2.*i2*th*c2;
vec3 r123=clamp(r12*r23,1e-5,.9999),q=sqrt(r123),rS=t121*t121*r23/(1.-r123),I=vec3(r12)+rS,cm=(rS-t121)*q;
I+=cm*2.*evalSens(opd,ph);cm*=q;I+=cm*2.*evalSens(2.*opd,2.*ph);return max(I,vec3(0.));}
float dCh(float r,float nh){float a=max(r*r,.0049),ir=1./a;return (2.+ir)*pow(max(1.-nh*nh,.0078125),ir*.5)/TAU;}
float vSh(float nv,float nl){return 1./max(4.*(nl+nv-nl*nv),1e-4);}
float eSh(float x,float r){return clamp(.157*r+(.92-.5*r)*pow(1.-clamp(x,0.,1.),2.5+2.5*(1.-r)),0.,1.);}
float D(float nh,float a){float q=a*a,d=nh*nh*(q-1.)+1.;return q/max(PI*d*d,1e-7);}
float Vs(float nv,float nl,float a){float q=a*a;return .5/max(nl*sqrt(nv*nv*(1.-q)+q)+nv*sqrt(nl*nl*(1.-q)+q),1e-5);}
float Da(vec3 h,float x,float y){float a=x*y;vec3 v=vec3(y*h.x,x*h.y,a*h.z);float w=a/max(dot(v,v),1e-7);return a*w*w/PI;}
float Va(vec3 v,vec3 l,float x,float y){return .5/max(l.z*length(vec3(x*v.x,y*v.y,v.z))+v.z*length(vec3(x*l.x,y*l.y,l.z)),1e-5);}
float shadow(vec3 G){if(E[7].w<=.001||rs<.5)return 1.;float k=1.-clamp(dot(G,SUN),0.,1.);vec3 s=(LM*vec4(wp+G*(ST.x*(1.+1.5*k)),1.)).xyz*.5+.5;float e=min(min(s.x,1.-s.x),min(s.y,1.-s.y));if(e<=.004||s.z<=0.||s.z>=1.)return 1.;
s.z-=ST.y*(1.+1.2*k);vec2 o1=vec2(.894,.447)*ST.z,o2=vec2(-.447,.894)*ST.z;
float v=.25*(texture(sm,vec3(s.xy+o1,s.z))+texture(sm,vec3(s.xy-o1,s.z))+texture(sm,vec3(s.xy+o2,s.z))+texture(sm,vec3(s.xy-o2,s.z)));return mix(1.,v,smoothstep(.004,.08,e)*E[7].w);}
vec3 idColor(uint p){if(p==0u)return vec3(.04,.05,.07);uint s=(p*2654435761u+17u)*747796405u+2891336453u,w=((s>>((s>>28u)+4u))^s)*277803737u,h=(w>>22u)^w;return .18+.82*vec3(float(h&255u),float((h>>8u)&255u),float((h>>16u)&255u))/255.;}
vec3 aov(vec3 al,vec3 N,float rg,float cv,float ao){
if(A==1){vec3 c=clamp(al,0.,1.);return mix(1.055*pow(max(c,vec3(1e-6)),vec3(1./2.4))-.055,c*12.92,lessThanEqual(c,vec3(.0031308)));}
if(A==2)return N*.5+.5;if(A==3)return vec3(rg);if(A==4)return mix(vec3(.18,.2,.24),vec3(1.,.62,.14),clamp(cv*2.2,0.,1.));
if(A==5)return vec3(ao);if(A==6)return vec3(clamp(1.-log2(1.+.18/max(gl_FragCoord.w,1e-4))*.14,0.,1.));return idColor(pid);}
`;

const SURFACE = `uniform sampler2DShadow uLocSm;uniform mat4 LLM[6];
float locShadow(vec3 G,vec3 lp){if(LC.z<.5||rs<.5)return 1.;int fi=0;
if(LC.z>1.5){vec3 d=wp-lp,a=abs(d);if(a.x>=a.y&&a.x>=a.z)fi=d.x>=0.?0:1;else if(a.y>=a.x&&a.y>=a.z)fi=d.y>=0.?2:3;else fi=d.z>=0.?4:5;}
mat4 lm=fi==0?LLM[0]:fi==1?LLM[1]:fi==2?LLM[2]:fi==3?LLM[3]:fi==4?LLM[4]:LLM[5];
vec4 c=lm*vec4(wp+G*.035,1.);if(c.w<=1e-4)return 1.;vec3 s=(c.xyz/c.w)*.5+.5;
if(s.x<=.003||s.x>=.997||s.y<=.003||s.y>=.997||s.z<=0.||s.z>=1.)return 1.;
float rd=clamp(s.z-.0018,0.,1.),o=LC.w*1.25;
vec2 sc=LC.z>1.5?vec2(1./3.,.5):vec2(1.),tl=LC.z>1.5?vec2(float(fi%3)/3.,float(fi/3)*.5):vec2(0.);
vec2 u0=tl+clamp(s.xy,vec2(.004),vec2(.996))*sc,ox=vec2(o*sc.x,0.),oy=vec2(0.,o*sc.y);
return .25*(texture(uLocSm,vec3(u0-ox-oy,rd))+texture(uLocSm,vec3(u0+ox-oy,rd))+texture(uLocSm,vec3(u0-ox+oy,rd))+texture(uLocSm,vec3(u0+ox+oy,rd)));}
mat3 frame(vec3 N,vec3 dx,vec3 dy,vec2 ux,vec2 uy){vec3 q=cross(dy,N),p=cross(N,dx),T=q*ux.x+p*uy.x,B=-(q*ux.y+p*uy.y);float m=inversesqrt(max(max(dot(T,T),dot(B,B)),1e-30));return mat3(T*m,B*m,N);}
vec3 envB(vec3 F,float r,float nv){vec4 q=r*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04);float a=min(q.x*q.x,exp2(-9.28*nv))*q.x+q.y;return F*(-1.04*a+q.z)+(1.04*a+q.w);}
vec3 mirror(vec3 R,float r,float k){if(STUDIO)return r<.72?mix(studio(R,r<.36),vec3(.16,.18,.22),clamp(k,0.,1.)):vec3(.16,.18,.22);
vec3 e=mix(E[11].rgb,E[8].rgb,clamp(R.y*.4,0.,1.));return r<.72?mix(fastEnv(R,r<.36),e,clamp(k,0.,1.)):e;}
float lobe(mat3 F,vec3 V,vec3 L,vec3 H,float a,float an,float nv,float nl,float nh){if(abs(an)<=.02)return D(nh,a)*Vs(nv,nl,a);vec3 v=V*F,l=L*F,h=H*F;v.z=max(v.z,1e-4);float x=clamp(a*(1.+an),.003,1.),y=clamp(a*(1.-an),.003,1.);return Da(h,x,y)*Va(v,l,x,y);}
vec3 brdf(mat3 F,vec3 N,vec3 V,vec3 L,vec3 al,float mt,float a,float an,float cc,float cr,float ss,vec3 F0,float nv,vec3 mc,vec3 shC,float shR,float shM,float irK,vec3 irF){
float nl=dot(N,L);vec3 r=vec3(0.);
if(nl>0.){vec3 H=normalize(V+L);float nh=max(dot(N,H),0.),vh=max(dot(V,H),0.);
vec3 f=fS(vh,F0);if(irK>.001)f=mix(f,irF,irK);
vec3 y=((1.-f)*(1.-mt)*al/PI+f*mc*lobe(F,V,L,H,a,an,nv,nl,nh))*nl;
if(shM>.001)y=y*(1.-shM*max(eSh(nv,shR),eSh(nl,shR)))+shC*dCh(shR,nh)*vSh(nv,nl)*nl;
if(cc>.005){float ca=max(cr*cr,.0025),k=fS(vh,vec3(.04)).r*cc;y=y*(1.-k*.5)+k*D(nh,ca)*Vs(nv,nl,ca)*nl;}r+=y;}
if(ss>.005)r+=al*(ss*(max((nl+.55)/1.55,0.)*.25+pow(max(dot(V,-L),0.),3.)*.65)/PI*(1.-mt));return r;}
vec3 surface(vec3 G,vec3 N,vec3 al,float rg,float mt,float cc,float ao,vec3 em,vec3 vT,vec3 vB,bool hasVT){
if(M[5].z>.5)return al+em;
uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);
float an=clamp(M[4].w,-.95,.95),cr=clamp(M[1].z,.03,.95),ss=M[7].w;vec3 T=vec3(1.,0.,0.),B=vec3(0.,0.,1.);
vec2 aDir=vec2(cos(M[5].x),sin(M[5].x));
if((tm&32u)!=0u){vec3 am=texture(uAnisoMap,muvS(5,(um&16u)!=0u)).rgb;vec2 ad=am.xy*2.-1.;aDir=vec2(aDir.x*ad.x-aDir.y*ad.y,aDir.y*ad.x+aDir.x*ad.y);an=clamp(an*am.b,-.95,.95);}
if(abs(an)>.02){vec3 t=M[10].w>1.5?cross(abs(N.y)>.95?vec3(1.,0.,0.):vec3(0.,1.,0.),N):M[10].w>.5?wr-N*dot(wr,N):hasVT?vT:frame(G,dFdx(wp),dFdy(wp),dFdx(uv0),dFdy(uv0))[0];
t-=N*dot(t,N);T=dot(t,t)>1e-30?normalize(t):abs(N.x)>.9?vec3(0.,0.,1.):vec3(1.,0.,0.);B=hasVT&&M[10].w<.5?normalize(vB-N*dot(vB,N)):cross(N,T);
vec3 q=T*aDir.x+B*aDir.y;B=cross(N,normalize(q));T=normalize(q);}
mat3 F=mat3(T,B,N);vec3 V=vDir(wp),R=reflect(-V,N),F0=mix(vec3(.04),al,mt);
float nv=max(dot(N,V),1e-4),a=max(rg*rg,.0025),kv=1.-nv,ess=clamp(1.-a*(.285+.3*kv*kv)/(1.+.1*a),.2,1.);vec3 mc=1.+F0*(1./ess-1.);
vec3 shC=M[11].rgb;float shR=clamp(M[11].w,.07,1.),shM=max(shC.r,max(shC.g,shC.b));
float irK=M[12].x,irI=M[12].y,irTh=M[12].w;vec3 irF=irK>.001?evalIrid(1.,irI,nv,irTh,F0):F0;
vec3 o=brdf(F,N,V,SUN,al,mt,a,an,cc,cr,ss,F0,nv,mc,shC,shR,shM,irK,irF)*(E[2].rgb*(E[1].w*shadow(G)*mix(1.,smoothstep(.12,.68,ao),.35*(1.-max(dot(N,SUN),0.)))));
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85),a1=max(clamp(rg*rg+w*.24,.001225,1.),.0025);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);vec3 s=vec3(0.);
if(l>0.){vec3 H=normalize(V+L);float vh=max(dot(V,H),0.),nh=max(dot(N,H),0.);vec3 sf=irK>.001?mix(fS(vh,F0),irF,irK):fS(vh,F0);s=sf*mc*(lobe(F,V,L,H,a1,an,nv,l,nh)*l*clamp(a/a1*1.15,.22,1.));if(cc>.005){float c=max(cr*cr+w*.16,.004);s+=fS(vh,vec3(.04)).r*cc*D(nh,c)*Vs(nv,l,c)*l*.85;}}
vec3 sc=((1.-mt)*al/PI*(.18+.82*max(dot(N,b.xyz),0.))+s);if(shM>.001){float nl0=max(dot(N,b.xyz),0.);vec3 H0=normalize(V+b.xyz);sc=sc*(1.-shM*max(eSh(nv,shR),eSh(nl0,shR)))+shC*dCh(shR,max(dot(N,H0),0.))*vSh(nv,max(nl0,.01))*nl0;}
o+=sc*q.rgb*b.w;}
int nl=int(LC.x+.5),lsI=int(LC.y+.5)-1;
for(int i=0;i<${MAX_LT};i++){if(i>=nl)break;vec4 pR=LT[i*4],cP=LT[i*4+1],dC=LT[i*4+2],sE=LT[i*4+3];if(sE.w<.5)continue;
vec3 L;float atn;if(sE.w>1.5){L=normalize(-dC.xyz);atn=cP.w;}else{vec3 tl=pR.xyz-wp;float d2=dot(tl,tl),rn=max(pR.w,.25);if(d2>=rn*rn)continue;
L=tl/sqrt(max(d2,1e-4));float rr=d2/(rn*rn),wn=clamp(1.-rr*rr,0.,1.);atn=(cP.w*wn*wn)/(d2+max(sE.y*sE.y,.08));
if(dC.w>-1.5)atn*=smoothstep(dC.w,max(sE.x,dC.w+.001),dot(-L,normalize(dC.xyz)));if(atn<=1e-4)continue;if(i==lsI)atn*=locShadow(G,pR.xyz);}
o+=brdf(F,N,V,L,al,mt,a,an,cc,cr,ss,F0,nv,mc,shC,shR,shM,irK,irF)*(cP.rgb*atn);}
bool hAct=H[0].w>.5;
vec3 di=hAct?shIrr(N):STUDIO?mix(vec3(.07,.08,.1),vec3(.28,.3,.34),N.y*.5+.5):mix(E[5].rgb*(.28+.35*max(SUN.y,.05)),mix(E[4].rgb*.72,mix(mix(E[10].rgb,E[9].rgb,clamp(dot(N,SUN)*.5+.5,0.,1.)),E[8].rgb,clamp(N.y*.7+.3,0.,1.)),.55),smoothstep(-.35,.85,N.y));
float ap=hAct?1.:max(E[2].w,.05),so=ao>.995?1.:clamp(pow(nv+ao,exp2(-16.*rg-1.))-1.+ao,.05,1.);
vec3 fNv=irK>.001?mix(fS(nv,F0),irF,irK):fS(nv,F0);
vec3 iblD=(1.-fNv)*(1.-mt)*al*di*(ap*ao);
vec3 K=R;if(abs(an)>.02){vec3 b=an>0.?B:T;K=reflect(-V,normalize(mix(N,normalize(cross(cross(V,b),b)),abs(an)*.45)));}
vec3 spEnv=hAct?hSmp(K,rg*abs(H[0].z)):mirror(K,rg,rg*rg*1.15);
vec3 spBrdf=envB(F0,rg,nv)*mc;if(irK>.001)spBrdf=mix(spBrdf,irF*clamp(1.-.55*rg,.25,1.),irK);
vec3 ibl=iblD+spEnv*spBrdf*(ap*so);
if(shM>.001){float ev=eSh(nv,shR);vec3 shEnv=hAct?hSmp(R,max(shR,.5)*abs(H[0].z)):mirror(R,max(shR,.5),.85);ibl=ibl*(1.-shM*ev)+shC*ev*shEnv*(ap*so);}
o+=ibl;
if(cc>.005)o+=(hAct?hSmp(R,cr*abs(H[0].z)):mirror(R,cr,cr*cr))*envB(vec3(.04),cr,nv)*(cc*ap*so);
return max(horizon(air(o+em)),vec3(0.));}
`;

const FS_PLAIN = `uniform vec4 PT;
void main(){vec3 G0=normalize(wn);float fs=!gl_FrontFacing&&M[5].w>.5?-1.:1.;vec3 G=G0*fs;vec4 t=PT.z>.5&&M[10].x>=.5?texture(bt,gl_PointCoord):tex();float op=clamp(t.a*M[6].z*vc.a,0.,1.);
if(PT.z>.5){float d=length(gl_PointCoord*2.-1.);int sh=int(PT.y+.5);float cov=sh==2?1.:sh==1?pow(clamp(1.-smoothstep(.15,1.,d),0.,1.),2.):sh==3?(1.-smoothstep(.92,1.,d))*smoothstep(.55,.65,d):(1.-smoothstep(.9,1.,d));if(cov<.02)discard;op*=cov;}
if(M[6].w>.001&&op<M[6].w)discard;
uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);vec3 N=G,vT=vec3(1.,0.,0.),vB=vec3(0.,0.,1.);bool hasVT=dot(wt.xyz,wt.xyz)>.25;
if(hasVT){vT=normalize(wt.xyz-G0*dot(wt.xyz,G0))*fs;vB=cross(G0,vT)*(wt.w<0.?-1.:1.);}
if((tm&1u)!=0u){vec2 u=muvS(1,(um&1u)!=0u);vec3 tn=texture(uNormMap,u).xyz*2.-1.;mat3 tbn=hasVT?mat3(vT,vB,G):frame(G,dFdx(wp),dFdy(wp),dFdx(u),dFdy(u));N=normalize(tbn*vec3(tn.xy*M[5].y,max(tn.z,.05)));}
vec3 al=M[0].rgb*t.rgb*vc.rgb;float rg=clamp(M[0].w,.03,.98),mt=M[1].x,cv=clamp(at.y,.05,1.),ew=clamp(at.x*1.65,0.,1.)*M[3].x;
if((tm&2u)!=0u){vec3 orm=texture(uOrmMap,muvS(2,(um&2u)!=0u)).rgb;rg=clamp(rg*orm.g,.03,.98);mt=clamp(mt*orm.b,0.,1.);}
if(sd>.001)al*=mix(vec3(.86,.92,.84),vec3(1.12,1.06,.94),sd);
if(ew>.002){al=mix(al,M[4].rgb,ew*.72);rg=clamp(rg+M[3].z*ew,.04,.98);}
float ao=clamp(mix(1.,cv,M[3].y),.1,1.);if((tm&4u)!=0u)ao=clamp(ao*mix(1.,texture(uAoMap,muvS(3,(um&4u)!=0u)).r,clamp(M[3].w,0.,1.)),.1,1.);
al*=mix(1.,.45+.55*cv,clamp(M[3].y*.55,0.,.85));
vec3 em=M[2].rgb;if((tm&8u)!=0u)em*=texture(uEmisMap,muvS(4,(um&8u)!=0u)).rgb;else if((tm&16u)!=0u)em=vec3(0.);
fc=A!=0?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,mt,M[1].y,ao,em,vT,vB,hasVT),op);}`;

const FS_FIELD = (source, fields) => `uniform vec4 U[${Math.max(1, fields.length)}];
${source}
void main(){vec3 G=normalize(wn);if(!gl_FrontFacing&&M[5].w>.5)G=-G;
G4MaterialOut o=g4_eval_material(G4FieldInput(wp,G,uv0,TIME,at.x,at.y,at.w,vDir(wp),E[0].xyz)${fields.length ? `,G4FieldUniforms(${fields.map((f, i) => `U[${i}]${{ f32: '.x', bool: '.x>.5', vec2: '.xy', vec3: '.xyz' }[f.type] ?? ''}`).join()})` : ''});
vec3 N=G,dx=dFdx(wp),dy=dFdy(wp),r=cross(dy,G),q=cross(G,dx);float d=dot(dx,r);if(abs(d)>1e-30)N=normalize(G-(dFdx(o.height)*r+dFdy(o.height)*q)/d*(M[5].y*.35));
vec3 al=max(o.color,vec3(0.))*vc.rgb;float rg=clamp(o.roughness,.03,.98),ao=clamp(mix(1.,clamp(at.y,.05,1.),clamp(M[3].y*.45,0.,1.)),.08,1.);
fc=A!=0?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,clamp(o.metallic,0.,1.),clamp(o.clearcoat,0.,1.),ao,max(o.emissive,vec3(0.))*M[2].w,vec3(1.,0.,0.),vec3(0.,0.,1.),false),M[6].z*vc.a);}`;

const FS_WATER = `const float DEEP=40.;
float h12(vec2 p){vec3 q=fract(p.xyx*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float vn(vec2 p){vec2 i=floor(p),f=p-i,u=f*f*(3.-2.*f);return mix(mix(h12(i),h12(i+vec2(1.,0.)),u.x),mix(h12(i+vec2(0.,1.)),h12(i+vec2(1.)),u.x),u.y);}
float rip(vec2 p,vec2 e){vec2 w=E[6].zw;float t=TIME;return vn(p*.65+w*(t*.42)+e)*.5+vn(p*1.45-vec2(-w.y,w.x)*(t*.68)+vec2(7.3,11.1)+e*2.2)*.32+vn(p*3.2+w*(t*1.05)+vec2(-4.2,19.7)+e*4.5)*.18;}
void main(){vec3 t=wp-E[0].xyz,V=vDir(wp),d=-V;float s=length(t),h=rip(wp.xz,vec2(0.)),k=.48*(1.-smoothstep(35.,240.,s)*.78)/.06;
vec3 c=normalize(vec3(-(rip(wp.xz,vec2(.06,0.))-h)*k,1.,-(rip(wp.xz,vec2(0.,.06))-h)*k)),N=normalize(vec3(wn.x+c.x*.55,wn.y*c.y,wn.z+c.z*.55));
if(A!=0){fc=vec4(aov(vec3(.03,.24,.34),N,.06,0.,1.),1.);return;}
float sv=shadow(N),nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.);vec3 H=normalize(V+SUN),R=reflect(-V,N);float nh=max(dot(N,H),0.);
vec3 b=mix(vec3(.022,.175,.205)*(.35+.65*max(SUN.y,.1)),vec3(.008,.042,.078)*max(E[2].w*.7+.3,.25),1.-exp(-DEEP*.22))*(1.-exp(-(dot(M[7].rgb,M[7].rgb)>.001?M[7].rgb:vec3(.42,.135,.058))*DEEP));
b+=vec3(.04,.36,.34)*E[2].rgb*(pow(max(dot(V,-SUN+N*.45),0.),4.)*clamp(at.x*.9,0.,1.)*.85*sv);
vec3 o=mix(b,envSky(vec3(R.x,max(R.y,.015),R.z),.25),fS(nv,vec3(.02)).r)+E[2].rgb*((D(nh,.028)*Vs(nv,nl,.028)*.06+D(nh,.14)*Vs(nv,nl,.14)*.025)*nl*E[1].w*sv);
o=air(o);if(!STUDIO){float q=smoothstep(min(E[7].y*.11,54.),min(E[7].y*.3,118.),s);o=mix(o,sky(d,false),clamp(max(q*q,(1.-smoothstep(0.,.09,abs(d.y)))*smoothstep(38.,96.,s)),0.,1.));}fc=show(max(o,vec3(0.)),1.);}`;

// O(1) rational AgX inverse (zero loops, <0.0012 error across [0,1]).
const FS_GLASS = `uniform sampler2D bg;uniform vec2 px;uniform int back;
vec3 undo(vec3 c){vec3 y=clamp(AGX_A*c,0.,1.),s=sqrt(y),v=clamp((-.04537+s*(1.79432+s*(-2.64641+s*1.25252)))/(1.+s*(-.51816-.1177*s)),0.,1.),v2=v*v,v4=v2*v2;
v=clamp(v-(agxP(v)-y)/max(93.*v4*v-200.7*v4+127.84*v2*v-20.604*v2+.8596*v+.1191,vec3(.08)),0.,1.);return max(AGX_B*exp2(v*16.5-12.47393),vec3(0.))/max(E[7].z,.05);}
vec3 envG(vec3 N,vec3 V,float rg,float ir,vec3 Fv){float nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.),a=max(rg*rg,.002);vec3 R=reflect(-V,N),Hv=normalize(V+SUN),o=envSky(R,rg*abs(H[0].z))*Fv+E[2].rgb*(Fv*D(max(dot(N,Hv),0.),a)*Vs(nv,nl,a)*nl*E[1].w);
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);
if(l>0.){vec3 h=normalize(V+L);float c=max(rg*rg+w*.14,.003);o+=q.rgb*(Fv*D(max(dot(N,h),0.),c)*Vs(nv,l,c)*l*b.w*.9);}}return o;}
void main(){vec3 bc=M[0].rgb*tex().rgb*vc.rgb,N=normalize(wn),V=vDir(wp);if(A!=0){fc=vec4(aov(bc,N,M[0].w,at.x,at.y),1.);return;}
uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);
float thM=(tm&64u)!=0u?texture(uThickMap,muvS(5,(um&32u)!=0u)).g:max(at.w,.25);
float ir=max(M[1].w,1.05),tr=M[6].x,q=M[6].y*max(wSc,1e-4)*thM,nv=max(dot(back>0?-N:N,V),1e-4),f0s=(ir-1.)/(ir+1.),Fs=fD(nv,ir);
float irK=M[12].x;vec3 Fv=irK>.001?mix(vec3(Fs),evalIrid(1.,M[12].y,nv,M[12].w,vec3(f0s*f0s)),irK):vec3(Fs);vec2 uv=gl_FragCoord.xy*px;
if(back>0){fc=show(undo(texture(bg,uv).rgb)+envG(-N,V,clamp(M[0].w,.02,.65),ir,Fv)*.28*tr*exp(-M[7].rgb*max(q,.005))*bc,1.);return;}
float rg=clamp(M[0].w,.02,.85),th=max(q,.004),dp=clamp(M[2].w,0.,.18);
vec2 o=vec2(dot(N,E[14].xyz),dot(N,E[15].xyz))*((ir-1.)*clamp(th*.35+.035,.015,.16)*(1.-nv*.55));
vec3 b=undo(vec3(texture(bg,uv-o*(1.-dp*1.4)).r,texture(bg,uv-o).g,texture(bg,uv-o*(1.+dp*1.4)).b));float ct=sqrt(max(1.-(1.-nv*nv)/(ir*ir),.02));
vec3 c=b*exp(-M[7].rgb*(th/max(ct,.15)))*mix(vec3(1.),bc,.55)*((1.-Fv)*tr)+bc/PI*(max(dot(N,SUN),0.)*E[2].rgb*E[1].w+max(E[2].w,.15)*.8)*((1.-Fv)*(1.-tr));
c+=envG(N,V,rg,ir,Fv)+envSky(reflect(-V,N),rg*abs(H[0].z))*(Fv*pow(1.-nv,4.)*(.18+.35*clamp(at.x,0.,1.))*tr)+M[2].rgb;fc=show(max(air(c),vec3(0.)),1.);}`;

const FS_SHADOW = `void main(){if(M[6].w>.001&&tex().a*M[6].z<M[6].w)discard;}`;
const FS_PICK = `layout(location=0)out uvec4 fc;void main(){if(M[6].w>.001&&tex().a*M[6].z<M[6].w)discard;fc=uvec4(pid);}`;
const VS_SKY = `#version 300 es
out vec2 n;void main(){n=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(n,1.,1.);}`;
const FS_SKY = `in vec2 n;out vec4 fc;uniform int A;uniform vec2 px;uniform mat4 LM,IVP;uniform vec3 ST;
void main(){if(A!=0){fc=vec4(A==6?vec3(0.):A==7?vec3(.03,.04,.06):A==1?vec3(.151,.172,.205):vec3(.02,.025,.035),1.);return;}
vec4 q=IVP*vec4(n,0.,1.);
vec3 d=E[14].w>.5?cross(E[15].xyz,E[14].xyz):(q.xyz/max(q.w,1e-12));
fc=show(H[0].w>1.5?max(hSmp(d,0.),vec3(0.)):sky(d,true),1.);}`;

const vsShadow = (mode, ubo) => `${head(ubo, false)}uniform mat4 VP;uniform vec4 far;
layout(location=0)in vec3 ap;layout(location=2)in vec2 au;layout(location=3)in vec4 aa;layout(location=9)in vec2 ab;
${mode === 'scatter' ? 'layout(location=4)in vec4 i0;layout(location=5)in vec4 i1;layout(location=6)in vec4 i2;layout(location=7)in vec2 ix;'
    : mode === 'batch' ? 'layout(location=4)in mat4 iW;'
    : `layout(location=4)in vec4 aj;layout(location=5)in vec4 aw;uniform mat4 W;uniform int joints;uniform sampler2D jt;
mat4 joint(float j){int x=4*clamp(int(j+.5),0,joints-1);return mat4(texelFetch(jt,ivec2(x,0),0),texelFetch(jt,ivec2(x+1,0),0),texelFetch(jt,ivec2(x+2,0),0),texelFetch(jt,ivec2(x+3,0),0));}`}
out vec2 uv0,uv1;
vec3 sway(vec3 p,float w,float fq,float seed){if(w<=1e-5)return p;float t=TIME*max(fq,.4)*(.65+.055*E[6].y);vec3 d=vec3(E[6].z,0.,E[6].w),q=vec3(-d.z,0.,d.x);float s=dot(p.xz,d.xz)*.22+seed*TAU,g=sin(t*1.15+s)*.65+sin(t*2.45+s*1.9+p.y*.5)*.35,m=clamp(E[6].y*.11,.15,2.5);
vec3 o=(d*(g+.22)+q*(sin(t*5.7+p.x*2.3+p.z*1.7+seed*13.)*.18))*(w*m);return p+vec3(o.x,-abs(g)*w*.12*m,o.z);}
void main(){vec3 p=ap;uv0=au;uv1=ab;vec3 wp;
${mode === 'scatter' ? `mat3 m=transpose(mat3(i0.xyz,i1.xyz,i2.xyz));vec3 o=vec3(i0.w,i1.w,i2.w);float s=length(m[0]);wp=sway(m*p+o,max(aa.z,ix.y*clamp(p.y*.25,0.,1.))*max(M[10].z,.14*ix.y),far.w,ix.x);
if(far.x>0.&&distance(o,E[0].xyz)>far.x+max(far.y*s,.25)){gl_Position=vec4(2.,2.,2.,1.);return;}`
    : mode === 'batch' ? `wp=(iW*vec4(p,1.)).xyz;if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,0.);`
    : `if(joints>0){float w=aw.x+aw.y+aw.z+aw.w;if(w>1e-5){mat4 s=(joint(aj.x)*aw.x+joint(aj.y)*aw.y+joint(aj.z)*aw.z+joint(aj.w)*aw.w)/w;p=(s*vec4(p,1.)).xyz;}}
wp=(W*vec4(p,1.)).xyz;if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,float(pid&1023u)/1024.);`}
gl_Position=VP*vec4(wp,1.);}`;

const vs = (mode, water, ubo) => `${head(ubo, false)}uniform mat4 VP;uniform vec4 far;uniform vec4 PT;
layout(location=0)in vec3 ap;layout(location=1)in vec3 an;layout(location=2)in vec2 au;layout(location=3)in vec4 aa;layout(location=8)in vec4 ac;layout(location=9)in vec2 ab;layout(location=10)in vec4 atg;
${mode === 'scatter' ? 'layout(location=4)in vec4 i0;layout(location=5)in vec4 i1;layout(location=6)in vec4 i2;layout(location=7)in vec2 ix;'
    : mode === 'batch' ? 'layout(location=4)in mat4 iW;uniform float shaded;'
    : `layout(location=4)in vec4 aj;layout(location=5)in vec4 aw;uniform mat4 W;uniform mat3 NM;uniform int joints;uniform sampler2D jt;uniform float shaded;
mat4 joint(float j){int x=4*clamp(int(j+.5),0,joints-1);return mat4(texelFetch(jt,ivec2(x,0),0),texelFetch(jt,ivec2(x+1,0),0),texelFetch(jt,ivec2(x+2,0),0),texelFetch(jt,ivec2(x+3,0),0));}`}
out vec3 wp,wn,wr;out vec2 uv0,uv1;out vec4 at,vc,wt;flat out float sd,rs,wSc;
vec3 sway(vec3 p,float w,float fq,float seed){if(w<=1e-5)return p;float t=TIME*max(fq,.4)*(.65+.055*E[6].y);vec3 d=vec3(E[6].z,0.,E[6].w),q=vec3(-d.z,0.,d.x);float s=dot(p.xz,d.xz)*.22+seed*TAU,g=sin(t*1.15+s)*.65+sin(t*2.45+s*1.9+p.y*.5)*.35,m=clamp(E[6].y*.11,.15,2.5);
vec3 o=(d*(g+.22)+q*(sin(t*5.7+p.x*2.3+p.z*1.7+seed*13.)*.18))*(w*m);return p+vec3(o.x,-abs(g)*w*.12*m,o.z);}
void main(){vec3 p=ap,n=an,tg=atg.xyz;at=aa;uv0=au;uv1=ab;gl_PointSize=1.;
${mode === 'scatter' ? `mat3 m=transpose(mat3(i0.xyz,i1.xyz,i2.xyz));vec3 o=vec3(i0.w,i1.w,i2.w);float s=length(m[0]);wp=m*p+o;wn=normalize(m*n);wr=m*(p-n*dot(p,n));vc=vec4(1.);sd=max(ix.x,.01);rs=1.;
wSc=(length(m[0])+length(m[1])+length(m[2]))/3.;vec3 t3=m*tg;wt=vec4(dot(t3,t3)>1e-8?normalize(t3):vec3(0.),atg.w*(dot(m[0],cross(m[1],m[2]))<0.?-1.:1.));
wp=sway(wp,max(aa.z,ix.y*clamp(p.y*.25,0.,1.))*max(M[10].z,.14*ix.y),far.w,ix.x);
if(far.x>0.&&distance(o,E[0].xyz)>far.x+max(far.y*s,.25)){gl_Position=vec4(2.,2.,2.,1.);return;}`
    : mode === 'batch' ? `wp=(iW*vec4(p,1.)).xyz;mat3 m3=mat3(iW);vec3 c0=cross(m3[1],m3[2]),c1=cross(m3[2],m3[0]),c2=cross(m3[0],m3[1]);float ds=dot(m3[0],c0)<0.?-1.:1.;
wn=normalize((c0*n.x+c1*n.y+c2*n.z)*ds);wr=m3*(p-n*dot(p,n));vc=ac;sd=0.;rs=shaded;wSc=(length(m3[0])+length(m3[1])+length(m3[2]))/3.;
vec3 t3=m3*tg;wt=vec4(dot(t3,t3)>1e-8?normalize(t3):vec3(0.),atg.w*ds);if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,0.);`
    : `if(joints>0){float w=aw.x+aw.y+aw.z+aw.w;if(w>1e-5){mat4 s=(joint(aj.x)*aw.x+joint(aj.y)*aw.y+joint(aj.z)*aw.z+joint(aj.w)*aw.w)/w;p=(s*vec4(p,1.)).xyz;n=normalize(mat3(s)*n);tg=mat3(s)*tg;}}
mat3 w3=mat3(W);wp=(W*vec4(p,1.)).xyz;wn=normalize(NM*n);wr=w3*(p-n*dot(p,n));vc=ac;sd=0.;rs=shaded;wSc=(length(w3[0])+length(w3[1])+length(w3[2]))/3.;
vec3 t3=w3*tg;wt=vec4(dot(t3,t3)>1e-8?normalize(t3):vec3(0.),atg.w*(dot(w3[0],cross(w3[1],w3[2]))<0.?-1.:1.));${water ? `
float ws=clamp(E[6].y/8.,.15,2.2),a=pow(ws,.85)*(1.-smoothstep(140.,420.,length(wp.xz-E[0].xz))*.72),c=0.;vec3 q=wp,o=vec3(0.);vec2 h=vec2(0.);
const vec3 wa[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(0, 3).map(glf)})`)});const vec3 wb[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(3).map(glf)})`)});
for(int i=0;i<6;i++){vec2 d=wa[i].xy;float k=TAU/wb[i].x,e=wa[i].z*a,f=k*dot(d,q.xz)-sqrt(9.81*k)*wb[i].z*(.7+.3*ws)*TIME,s=sin(f),g=cos(f);o+=vec3(wb[i].y*e*d.x*g,e*s,wb[i].y*e*d.y*g);h+=k*e*d*g;c+=max(s,0.)*wb[i].y;}
wp+=o;wn=normalize(vec3(-h.x,1.,-h.y));at.x=c;` : 'if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,float(pid&1023u)/1024.);'}`}
gl_Position=VP*vec4(wp,1.);
if(PT.z>.5){float psz=max(PT.x*max(aa.w,0.),1.);gl_PointSize=clamp(PT.z>1.5?psz*PT.w/max(gl_Position.w,.01):psz,1.,256.);}}`;

const FRAGS = { plain: () => TEX + SKY + LIGHT + SURFACE + FS_PLAIN, water: () => TEX + SKY + LIGHT + FS_WATER, glass: () => TEX + SKY + LIGHT + FS_GLASS, shadow: () => TEX + FS_SHADOW, pick: () => TEX + FS_PICK };

const sstep = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
function evalAtmoCpu(env, dx, dy, dz, out, off) {
  const sd = env.sunDir, sc = env.sunColor, sz = env.skyZenith, sh = env.skyHorizon, gc = env.groundColor;
  const c = clamp(dx * sd[0] + dy * sd[1] + dz * sd[2], -1, 1), y = clamp(dy, 0, 1), n = Math.max(1.6084 - 1.56 * c, 0.008);
  const omY = 1 - y, hz = Math.pow(omY, 3.2);
  const sunTerm = 0.55 * (1 - sstep(-0.05, 0.42, clamp(sd[1], -0.2, 1))) * Math.pow(omY, 6) * Math.pow(Math.max(c * 0.5 + 0.5, 0), 3)
    + 0.14 * Math.pow(omY, 4) + (0.3916 / (4 * Math.PI * n * Math.sqrt(n))) * (env.preset === 'night' ? 0.015 : 0.055) * Math.max(env.sunIntensity * 0.32, 0.25);
  let r = sz[0] + (sh[0] - sz[0]) * hz + sc[0] * sunTerm;
  let g = sz[1] + (sh[1] - sz[1]) * hz + sc[1] * sunTerm;
  let b = sz[2] + (sh[2] - sz[2]) * hz + sc[2] * sunTerm;
  if (dy < 0) {
    const gf = 1 - sstep(-0.35, 0, dy), ga = Math.max(env.ambientIntensity, 0.2);
    r += (gc[0] * ga - r) * gf; g += (gc[1] * ga - g) * gf; b += (gc[2] * ga - b) * gf;
  }
  out[off] = Math.max(r, 0); out[off + 1] = Math.max(g, 0); out[off + 2] = Math.max(b, 0); out[off + 3] = 0;
}

function packFrame(env, cam, time, sh, rte, out) {
  const v = cam.view, oy = rte ? rte[1] : 0, sd = env.sunDir, sc = env.sunColor, sz = env.skyZenith, shz = env.skyHorizon, gc = env.groundColor, wd = env.windDir;
  const mode = ENV_MODES[env.preset] ?? 0;
  out[0] = rte ? 0 : cam.eye[0]; out[1] = rte ? 0 : cam.eye[1]; out[2] = rte ? 0 : cam.eye[2]; out[3] = time;
  out[4] = sd[0]; out[5] = sd[1]; out[6] = sd[2]; out[7] = env.sunIntensity;
  out[8] = sc[0]; out[9] = sc[1]; out[10] = sc[2]; out[11] = env.ambientIntensity;
  out[12] = sz[0]; out[13] = sz[1]; out[14] = sz[2]; out[15] = mode;
  out[16] = shz[0]; out[17] = shz[1]; out[18] = shz[2]; out[19] = env.fogDensity;
  out[20] = gc[0]; out[21] = gc[1]; out[22] = gc[2]; out[23] = env.fogHeightFalloff;
  out[24] = env.waterLevel - oy; out[25] = env.windSpeed; out[26] = wd[0]; out[27] = wd[1];
  out[28] = cam.near; out[29] = cam.far; out[30] = env.exposure; out[31] = sh;
  if (mode === 5) {
    const boxes = env.softboxes;
    for (let i = 0; i < 3; i++) {
      const o = 32 + i * 8, b = boxes[i];
      if (b) {
        out[o] = b.dir[0]; out[o + 1] = b.dir[1]; out[o + 2] = b.dir[2]; out[o + 3] = b.intensity;
        out[o + 4] = b.color[0]; out[o + 5] = b.color[1]; out[o + 6] = b.color[2]; out[o + 7] = b.width;
      } else {
        out[o] = 0; out[o + 1] = 1; out[o + 2] = 0; out[o + 3] = 0;
        out[o + 4] = 0; out[o + 5] = 0; out[o + 6] = 0; out[o + 7] = 0;
      }
    }
  } else {
    // Precompute atmospheric sky irradiance lobes into unused softbox UBO slots E[8..12] (zero per-pixel atmo() in FS_PLAIN!).
    const hl = Math.hypot(sd[0], sd[2]);
    const hx = hl > 1e-4 ? sd[0] / hl : 0, hz = hl > 1e-4 ? sd[2] / hl : 1;
    evalAtmoCpu(env, 0, 1, 0, out, 32);
    evalAtmoCpu(env, hx * 0.9998, 0.02, hz * 0.9998, out, 36);
    evalAtmoCpu(env, -hx * 0.9998, 0.02, -hz * 0.9998, out, 40);
    evalAtmoCpu(env, hx * 0.9367, 0.35, hz * 0.9367, out, 44);
    const ga = Math.max(env.ambientIntensity, 0.2);
    out[48] = gc[0] * ga; out[49] = gc[1] * ga; out[50] = gc[2] * ga; out[51] = 0;
    out[52] = out[53] = out[54] = out[55] = 0;
  }
  out[56] = v[0]; out[57] = v[4]; out[58] = v[8]; out[59] = Number(cam.projGL?.[15] === 1 || Boolean(cam.ortho));
  out[60] = v[1]; out[61] = v[5]; out[62] = v[9]; out[63] = 0;
  out.fill(0, 64, 104);
}

function slotUvXf(m, key) {
  const t = m[key];
  if (t && (t.uvOffset != null || t.uvScale != null || t.uvRotation != null)) {
    const off = t.uvOffset ?? [0, 0], sc = typeof t.uvScale === 'number' ? [t.uvScale, t.uvScale] : (t.uvScale ?? [1, 1]), r = t.uvRotation ?? 0;
    return [off[0] || 0, off[1] || 0, sc[0] ?? 1, sc[1] ?? 1, Math.cos(r), Math.sin(r)];
  }
  if (t && t.index !== undefined && (key === 'anisotropyTexture' || key === 'thicknessTexture')) return [0, 0, 1, 1, 1, 0];
  return [m.uvOffset[0], m.uvOffset[1], m.uvScale[0], m.uvScale[1], Math.cos(m.uvRotation), Math.sin(m.uvRotation)];
}

function packMat(m, maps) {
  let tm = m.emissiveTexture ? 16 : 0, um = 0;
  for (let i = 1; i < 7; i++) {
    if (maps[i]) tm |= 1 << (i <= 4 ? i - 1 : i);
    if (m[SLOTS[i]]?.texCoord === 1) um |= 1 << (i - 1);
  }
  const s0 = slotUvXf(m, 'baseColorTexture');
  const s1 = slotUvXf(m, 'normalTexture'), s2 = slotUvXf(m, 'metallicRoughnessTexture'), s3 = slotUvXf(m, 'occlusionTexture'), s4 = slotUvXf(m, 'emissiveTexture');
  const s5 = slotUvXf(m, m.layer === 'glass' ? 'thicknessTexture' : 'anisotropyTexture');
  const shC = m.sheenColor ?? [0, 0, 0], irR = m.iridescenceThicknessRange ?? [100, 400];
  return Float32Array.of(
    ...m.color, m.roughness, m.metallic, m.clearcoat, m.clearcoatRoughness, m.ior,
    ...m.emissive, m.layer === 'glass' ? m.dispersion : m.emissiveIntensity, m.edgeWear, m.cavityDarken, m.edgeWearRoughDelta, m.aoStrength,
    ...m.edgeWearColor, m.anisotropy, m.anisoAngle, m.normalStrength, Number(m.unlit), Number(m.doubleSided),
    m.transmission, m.thickness, m.opacity, m.alphaCutoff, ...m.absorption, m.sss, s0[0], s0[1], s0[2], s0[3],
    s0[4], s0[5], tm, um, Number(Boolean(maps[0])), m.baseColorTexture?.texCoord ?? 0, m.wind, m.anisoMode,
    shC[0], shC[1], shC[2], m.sheenRoughness ?? 0,
    m.iridescence ?? 0, m.iridescenceIor ?? 1.3, irR[0], irR[1],
    s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], 0, 0,
    s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], 0, 0,
    s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], 0, 0,
    s4[0], s4[1], s4[2], s4[3], s4[4], s4[5], 0, 0,
    s5[0], s5[1], s5[2], s5[3], s5[4], s5[5], 0, 0,
  );
}

function packVerts(mesh, out = null, start = 0, count = null) {
  const { positions: p, normals: n, uvs: t, attributes: a, sizes: sz } = mesh;
  const total = mesh.vertexCount ?? Math.floor(p.length / 3);
  const cnt = count ?? (total - start);
  const dst = out ?? new Float32Array(total * VERTEX_STRIDE_FLOATS);
  for (let i = 0; i < cnt; i++) {
    const v = start + i, o = v * VERTEX_STRIDE_FLOATS;
    for (let k = 0; k < 3; k++) { dst[o + k] = p[v * 3 + k]; dst[o + 3 + k] = n ? n[v * 3 + k] : Number(k === 1); }
    for (let k = 0; k < 2; k++) dst[o + 6 + k] = t ? t[v * 2 + k] : 0;
    for (let k = 0; k < 4; k++) dst[o + 8 + k] = a ? a[v * 4 + k] : k % 2;
    if (sz) dst[o + 11] = sz[v] ?? 1;
  }
  return dst;
}

function frustumGl(vp, out) {
  frustumFromViewProj(vp, { reversedZ: false, out });
}

function resolveGlCamera(cam, aspect, B) {
  if (cam.view && cam.projGL && cam.viewProjGL) return cam;
  const eye = cam.eye ?? cam.pos ?? cam.position ?? [0, 3, 10];
  const target = cam.target ?? cam.lookAt ?? [0, 0, 0];
  const rawUp = cam.up ?? [0, 1, 0];
  const roll = Number.isFinite(cam.roll) ? cam.roll : 0;
  const up = roll && !cam.view ? applyCameraRoll(eye, target, rawUp, roll) : rawUp;
  const given = cam.fovY ?? cam.fov ?? 45, fovY = given > 3.2 ? (given * Math.PI) / 180 : given;
  const near = cam.near ?? 0.05, far = cam.far ?? 1000;
  const view = cam.view ?? mat4.lookAt(eye, target, up, B.cv);
  const projGL = cam.projGL ?? mat4.perspectiveGL(fovY, aspect, near, far, B.cp, cam.principalOffset ?? null);
  const viewProjGL = cam.viewProjGL ?? mat4.multiply(projGL, view, B.cvp);
  return { ...cam, eye, target, up, fovY, near, far, view, projGL, viewProjGL };
}

function inFrustum(p, x, y, z, r) {
  for (let i = 0; i < 24; i += 4) if (p[i] * x + p[i + 1] * y + p[i + 2] * z + p[i + 3] < -r) return false;
  return true;
}

function inFrustumAllInside(p, x, y, z, r) {
  for (let i = 0; i < 24; i += 4) if (p[i] * x + p[i + 1] * y + p[i + 2] * z + p[i + 3] < r) return false;
  return true;
}

function rteMat(item, rte, out) {
  const m = item.matrix;
  if (!rte) return m;
  out.set(m);
  const t = item.entry?.transform ?? item.entry, p = item.rec?.pos64 ?? t?.pos ?? (t?.matrix?.length === 16 ? t.matrix.slice(12, 15) : null);
  out[12] = (p ? p[0] : m[12]) - rte[0]; out[13] = (p ? p[1] : m[13]) - rte[1]; out[14] = (p ? p[2] : m[14]) - rte[2];
  return out;
}

// --- GL state cache helpers (module-level so esbuild mangles them) ---

const freshState = () => ({ p: null, v: undefined, c: null, cf: null, ff: null, bl: null, dt: null, dm: null, df: null, u: -1, t: Array(16), s: Array(16) });
const resetState = (st) => {
  st.p = null; st.v = undefined; st.c = null; st.cf = null; st.ff = null; st.bl = null; st.dt = null; st.dm = null; st.df = null; st.u = -1;
  st.t.fill(undefined); st.s.fill(undefined);
  return st;
};
const useProg = (gl, st, id) => { if (st.p !== id) { gl.useProgram(id); st.p = id; } };
const bindVao = (gl, st, v) => { if (st.v !== v) { gl.bindVertexArray(v); st.v = v; } };
const setCull = (gl, st, on, cf, ff) => {
  if (st.c !== on) { gl[on ? 'enable' : 'disable'](gl.CULL_FACE); st.c = on; }
  if (on && st.cf !== cf) { gl.cullFace(cf); st.cf = cf; }
  if (st.ff !== ff) { gl.frontFace(ff); st.ff = ff; }
};
const setBlend = (gl, st, on) => { if (st.bl !== on) { gl[on ? 'enable' : 'disable'](gl.BLEND); st.bl = on; } };
const setDepth = (gl, st, dt, dm, df) => {
  if (st.dt !== dt) { gl[dt ? 'enable' : 'disable'](gl.DEPTH_TEST); st.dt = dt; }
  if (st.dm !== dm) { gl.depthMask(dm); st.dm = dm; }
  if (df !== undefined && st.df !== df) { gl.depthFunc(df); st.df = df; }
};
const bindTex = (gl, st, hasS, u, tex, samp) => {
  if (st.t[u] !== tex) {
    if (st.u !== u) { gl.activeTexture(gl.TEXTURE0 + u); st.u = u; }
    gl.bindTexture(gl.TEXTURE_2D, tex); st.t[u] = tex;
  }
  if (hasS && samp !== undefined && st.s[u] !== samp) { gl.bindSampler(u, samp); st.s[u] = samp; }
};

export class WebGl2FallbackRenderer extends FallbackRenderer {
  constructor(canvas = null, opts = {}) {
    super('webgl2', canvas?.getContext ? opts : canvas ?? opts);
    this.canvas = canvas?.getContext ? canvas : null;
    this.gl = null;
    this.shadowSize = this.opts.shadows === false ? 0 : this.opts.shadowSize ?? 1024;
    this._h = { src: null, opts: {}, seq: 0, ready: Promise.resolve(null), env: null };
    this._b = {
      fr: new Float32Array(24), fb: new Float32Array(104), lb: new Float32Array(4 + MAX_LT * 16),
      rm: new Float32Array(16), rvp: new Float32Array(16), ivp: new Float32Array(16), vr: new Float32Array(16),
      cp: new Float32Array(16), cv: new Float32Array(16), cvp: new Float32Array(16),
      bd: new Float32Array(1024), sbd: new Float32Array(1024), culled: 0,
      lsh: { mode: 0, idx: -1, m: new Float32Array(96), p: new Float32Array(16), v: new Float32Array(16) },
    };
    this._posCache = new WeakMap();
    this._forget();
  }

  _forget() {
    this._s = {
      own: [], planOwn: [], prog: new Map(), mesh: new Map(), tex: [new Map(), new Map()], skin: new Map(), samp: new Map(),
      items: [], load: [], st: freshState(), uid: 0,
      sceneVer: 0, plan: null, planDirty: true, bBufCap: 0, sBufCap: 0, bValid: false, bDirty: true,
      lightsUploaded: false, lastNl: 0, lastRte: false, lastRteX: 0, lastRteY: 0, lastRteZ: 0, lastShOn: false,
      sunKey: null, sunCache: null, sunArea: null,
    };
    this._h.env = null;
  }

  async init(canvas = null, opts = {}) {
    if (canvas?.getContext) this.canvas = canvas;
    Object.assign(this.opts, opts);
    if (!this.canvas) throw new Error('WebGL 2 needs a canvas.');
    const { antialias, preserveDrawingBuffer, powerPreference } = this.opts;
    this.gl = this.canvas.getContext('webgl2', { antialias: antialias !== false, alpha: false, preserveDrawingBuffer: preserveDrawingBuffer === true, powerPreference: powerPreference ?? 'high-performance' });
    if (!this.gl) throw new Error('WebGL 2 is not available.');
    this.resize(this.canvas.width || 300, this.canvas.height || 150);
    this._onLost = (e) => { e.preventDefault(); this.deviceLost = true; this._forget(); this.opts.onDeviceLost?.({ reason: 'unknown', message: e.statusMessage || 'The WebGL 2 context was lost.' }); };
    this._onRestored = () => { this.deviceLost = false; this._boot(); this._upload(); if (this._h.src) this.setHDRI(this._h.src, this._h.opts); this.opts.onDeviceRestored?.(); if (this._camera) this.render(this._camera, this._time); };
    this.canvas.addEventListener?.('webglcontextlost', this._onLost);
    this.canvas.addEventListener?.('webglcontextrestored', this._onRestored);
    this._boot();
    this._prog('plain', false);
    this._upload();
    this.initialized = true;
    await loadGlPrims();
    return this;
  }

  _boot() {
    const gl = this.gl, s = this._s;
    s.st = freshState();
    s.ubo = typeof gl.UNIFORM_BUFFER === 'number' && typeof gl.getUniformBlockIndex === 'function' && typeof gl.uniformBlockBinding === 'function' && typeof gl.bindBufferBase === 'function';
    const ps = typeof gl.createSampler === 'function' && typeof gl.bindSampler === 'function' ? gl.createSampler() : null;
    if (ps) { gl.deleteSampler?.(ps); s.hasS = true; }
    s.inst = typeof gl.drawElementsInstanced === 'function' && typeof gl.vertexAttribDivisor === 'function';
    s.aniso = gl.getExtension?.('EXT_texture_filter_anisotropic') ?? gl.getExtension?.('WEBKIT_EXT_texture_filter_anisotropic') ?? null;
    s.maxA = s.aniso?.MAX_TEXTURE_MAX_ANISOTROPY_EXT ? Math.min(8, gl.getParameter?.(s.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 1) : 1;
    s.blank = this._mk('Texture');
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, s.blank);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    s.st.u = 0; s.st.t[0] = s.blank;
    // 1x1 depth-compare dummy keeps sampler2DShadow units (sm, uLocSm) valid even when shadows are disabled.
    s.dBlank = this._target(1, 1, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (s.ubo) {
      s.fUbo = this._buf(s.own, gl.UNIFORM_BUFFER, this._b.fb.byteLength, gl.DYNAMIC_DRAW);
      s.lUbo = this._buf(s.own, gl.UNIFORM_BUFFER, this._b.lb.byteLength, gl.DYNAMIC_DRAW);
    }
    gl.vertexAttrib4f(8, 1, 1, 1, 1);
    gl.vertexAttrib4f(10, 0, 0, 0, 0);
    this._lightsDirty = true;
  }

  get _live() { return Boolean(this.gl && !this.deviceLost); }
  _mk(kind, owner = this._s.own) { const o = this.gl[`create${kind}`](); owner.push([kind, o]); return o; }
  _free(owner) { if (this._live) for (const [k, o] of owner) this.gl[`delete${k}`]?.(o); owner.length = 0; }

  _samp(ws, wt, mip = true) {
    const s = this._s;
    if (!s.hasS) return null;
    const k = (ws & 3) | ((wt & 3) << 2) | (mip ? 16 : 0);
    let o = s.samp.get(k);
    if (o) return o;
    const gl = this.gl, w = [gl.REPEAT, gl.CLAMP_TO_EDGE, gl.MIRRORED_REPEAT];
    o = this._mk('Sampler');
    gl.samplerParameteri(o, gl.TEXTURE_WRAP_S, w[ws] ?? gl.REPEAT);
    gl.samplerParameteri(o, gl.TEXTURE_WRAP_T, w[wt] ?? gl.REPEAT);
    gl.samplerParameteri(o, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.samplerParameteri(o, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    if (mip && s.aniso?.TEXTURE_MAX_ANISOTROPY_EXT && s.maxA > 1) gl.samplerParameterf?.(o, s.aniso.TEXTURE_MAX_ANISOTROPY_EXT, s.maxA);
    s.samp.set(k, o);
    return o;
  }

  _prog(name, mode, graph = null) {
    const s = this._s, key = `${name}:${mode}:${graph?.hash ?? graph?.glsl ?? ''}`;
    let p = s.prog.get(key);
    if (p !== undefined) return p;
    const gl = this.gl, fields = graph ? extractFieldUniforms(graph) : [], lt = Boolean(graph || name === 'plain');
    const frag = graph ? TEX + SKY + LIGHT + SURFACE + FS_FIELD(graph.glsl, fields) : FRAGS[name]?.() ?? SKY + FS_SKY;
    const id = this._mk('Program'), sh = [[gl.VERTEX_SHADER, name === 'sky' ? VS_SKY : name === 'shadow' ? vsShadow(mode, s.ubo) : vs(mode, name === 'water', s.ubo)], [gl.FRAGMENT_SHADER, head(s.ubo, lt) + frag]].map(([t, src]) => {
      const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o); gl.attachShader(id, o); return o;
    });
    gl.linkProgram(id);
    if (!gl.getProgramParameter(id, gl.LINK_STATUS) && !gl.isContextLost()) {
      const log = sh.map((o) => gl.getShaderInfoLog(o)).join('') || gl.getProgramInfoLog(id);
      if (!graph) throw new Error(`The WebGL 2 "${name}" shader does not compile:\n${log}`);
      warnOnce(`A defineMaterial shader does not compile on WebGL 2, so its plain colour is drawn instead:\n${log}`);
      s.prog.set(key, null); return null;
    }
    for (const o of sh) gl.deleteShader(o);
    p = { id, fields, at: {}, uf: false, ul: false };
    for (let i = gl.getProgramParameter(id, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
      const inf = gl.getActiveUniform(id, i);
      if (inf) { const u = inf.name.replace('[0]', ''); p.at[u] = gl.getUniformLocation(id, u); }
    }
    if (s.ubo) {
      const fb = gl.getUniformBlockIndex?.(id, 'FrameBlock'), lb = gl.getUniformBlockIndex?.(id, 'LightBlock');
      if (typeof fb === 'number' && fb >= 0 && fb !== 0xffffffff) { gl.uniformBlockBinding(id, fb, 0); p.uf = true; }
      if (typeof lb === 'number' && lb >= 0 && lb !== 0xffffffff) { gl.uniformBlockBinding(id, lb, 1); p.ul = true; }
    }
    useProg(gl, s.st, id);
    for (const [u, n] of Object.entries(UNITS)) if (p.at[u]) gl.uniform1i(p.at[u], n);
    s.prog.set(key, p);
    return p;
  }

  setEnvironment(patch) { super.setEnvironment(patch); if (patch && 'hdri' in patch) this.setHDRI(patch.hdri); }
  setHDRI(source, opts = {}) {
    const h = this._h, seq = ++h.seq;
    h.src = source ?? null; h.opts = opts ?? {};
    if (source == null) { h.env?.destroy?.(); h.env = null; return (h.ready = Promise.resolve(null)); }
    if (opts.intensity != null || opts.rotation != null || opts.background != null) {
      this.setEnvironment({ ...(opts.intensity != null && { hdriIntensity: opts.intensity }), ...(opts.rotation != null && { hdriRotation: opts.rotation }), ...(opts.background != null && { hdriBackground: Boolean(opts.background) }) });
    }
    return (h.ready = (async () => {
      if (!this._live) return null;
      const { buildGlHdri } = await import('./gl-ibl.mjs');
      if (!this._live || seq !== h.seq) return null;
      const built = await buildGlHdri(this.gl, source, opts, UNITS.uHdriMap);
      if (!this._live || seq !== h.seq) {
        built.destroy?.();
        if (this._live) { this._s.st.u = UNITS.uHdriMap; this._s.st.t[UNITS.uHdriMap] = null; }
        return null;
      }
      h.env?.destroy?.(); h.env = built;
      this._s.st.u = UNITS.uHdriMap; this._s.st.t[UNITS.uHdriMap] = built.tex;
      this.opts.onNeedsFrame?.();
      return built;
    })().catch((e) => { warnOnce(`HDRI load failed on WebGL 2: ${e?.message ?? String(e)}`); return null; }));
  }
  whenHdriReady() { return this._h.ready; }

  _buf(owner, target, data, usage = this.gl.STATIC_DRAW) { const b = this._mk('Buffer', owner); this.gl.bindBuffer(target, b); this.gl.bufferData(target, data, usage); return b; }
  _attr(loc, sz, buf, str = 0, off = 0, type = this.gl.FLOAT, div = 0) {
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, sz, type, false, str, off);
    if (div) gl.vertexAttribDivisor(loc, div);
  }

  _mesh(mesh) {
    const s = this._s;
    let m = s.mesh.get(mesh);
    if (m) return m;
    const gl = this.gl, own = [], ix = indicesOf(mesh), indices = ix instanceof Uint32Array ? ix : Uint32Array.from(ix);
    bindVao(gl, s.st, null);
    const buf = (d, T = Float32Array) => (d ? this._buf(own, gl.ARRAY_BUFFER, d instanceof T ? d : T.from(d)) : null);
    const vc = mesh.vertexCount ?? Math.floor(mesh.positions.length / 3);
    const vertices = packVerts(mesh), weights = mesh.weights ?? mesh.joints?.map((_, i) => Number(i % 4 === 0));
    const colInfo = mesh.colors ? (glPrimMod ? glPrimMod.normColorFloat(mesh.colors, vc) : { data: mesh.colors instanceof Float32Array ? mesh.colors : Float32Array.from(mesh.colors), stride: mesh.colors.length >= vc * 4 ? 4 : 3 }) : null;
    m = {
      id: ++s.uid, own, source: mesh, vc, vertices, count: mesh.indexCount ?? indices.length, targets: mesh.morphTargets ?? [],
      vbo: buf(vertices), ibo: this._buf(own, gl.ELEMENT_ARRAY_BUFFER, indices), joints: buf(mesh.joints, Uint16Array), weights: buf(mesh.joints && weights),
      colors: colInfo ? this._buf(own, gl.ARRAY_BUFFER, colInfo.data) : null, colorSize: colInfo?.stride ?? 0, uvs1: buf(mesh.uvs1), tangents: buf(mesh.tangents), bVao: null, bBuf: null, bOff: -1,
    };
    m.vao = this._vao(own, m, m.vbo);
    s.mesh.set(mesh, m);
    return m;
  }

  updateMeshVertices(ref, patch, opts = null) { return glPrimMod ? glPrimMod.streamVertices(this._world, ref, patch, opts) : false; }
  drawPoints(a, b = null, c = null) { return glPrimMod ? glPrimMod.runFallbackDrawPoints(this, this._world, a, b, c) : null; }
  addSprite(a, b = null) { return glPrimMod ? glPrimMod.runFallbackAddSprite(this, this._world, a, b) : null; }

  _streamMesh(e, start, count, mask) {
    if (this._live && glPrimMod) glPrimMod.runWebGl2StreamMesh(this.gl, this._s, e, start, count, mask, { bindVao, packVerts, buf: (o, t, d) => this._buf(o, t, d), attr: (l, z, b) => this._attr(l, z, b), place: (it) => this._place(it), morph: (it) => this._morph(it) });
  }

  _vao(owner, m, vbo, inst = null, batch = false) {
    const gl = this.gl, vao = this._mk('VertexArray', owner);
    bindVao(gl, this._s.st, vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
    for (const [l, sz, o] of [[0, 3, 0], [1, 3, 12], [2, 2, 24], [3, 4, 32]]) this._attr(l, sz, vbo, VERTEX_STRIDE_BYTES, o);
    if (m.colors) this._attr(8, m.colorSize, m.colors);
    if (m.uvs1) this._attr(9, 2, m.uvs1);
    if (m.tangents) this._attr(10, 4, m.tangents);
    if (batch && inst) for (let c = 0; c < 4; c++) this._attr(4 + c, 4, inst, 64, c * 16, gl.FLOAT, 1);
    else if (inst) for (let i = 0; i < 4; i++) this._attr(4 + i, i < 3 ? 4 : 2, inst, 56, i * 16, gl.FLOAT, 1);
    else if (m.joints) { this._attr(4, 4, m.joints, 0, 0, gl.UNSIGNED_SHORT); this._attr(5, 4, m.weights); }
    bindVao(gl, this._s.st, null);
    return vao;
  }

  _upload() {
    if (!this._live) return;
    const s = this._s;
    for (const o of [...s.items, ...s.mesh.values()]) this._free(o.own);
    s.items = []; s.mesh.clear();
    for (const r of this._world.records) this._addObj(r);
    for (const sc of this._world.scatter) this._addScat(sc);
    this._dropUnused();
    this._lightsDirty = true;
    this._world.verticesUpdated = (e, start, count, mask) => this._streamMesh(e, start, count, mask);
    this._world.movedFast = (r) => {
      const it = r.item, st = this._s;
      if (!it) return;
      if (st.bValid && it.bSlot >= 0) {
        const bd = this._b.bd, off = it.bSlot, m = r.matrix;
        bd[off + 12] = m[12]; bd[off + 13] = m[13]; bd[off + 14] = m[14];
        st.bDirty = true;
      }
      const bBox = st.plan?.batchBox;
      if (bBox && it.bSlot >= 0) {
        const c = r.center, q = r.radius;
        if (c[0] - q < bBox[0]) bBox[0] = c[0] - q - 0.5;
        if (c[1] - q < bBox[1]) bBox[1] = c[1] - q - 0.5;
        if (c[2] - q < bBox[2]) bBox[2] = c[2] - q - 0.5;
        if (c[0] + q > bBox[3]) bBox[3] = c[0] + q + 0.5;
        if (c[1] + q > bBox[4]) bBox[4] = c[1] + q + 0.5;
        if (c[2] + q > bBox[5]) bBox[5] = c[2] + q + 0.5;
      }
    };
    s.sceneVer++; s.planDirty = true; s.bValid = false; s.bDirty = true; s.sunCache = null; s.lightsUploaded = false;
    if (this.environment.hdri) this.setHDRI(this.environment.hdri);
    else if (this._h.env && !this._h.src) { this._h.env.destroy?.(); this._h.env = null; }
  }

  _addObj(r) {
    const gm = this._mesh(r.mesh.source), item = { ...describe(this.scene, r.obj, 0, 0, true), id: r.id, pickId: r.pickId, rec: r, matrix: r.matrix, receiveShadow: r.receiveShadow, own: [], gm, vao: gm.vao, radius: r.mesh.bounds.radius, mode: TOPO[r.topology] ?? 4, skin: gm.joints ? r.skin : null, bSlot: -1, lc0: 0, lc1: 0, lc2: 0, tPos: null, inView: true, castVis: true };
    r.item = item; this._place(item); this._dress(item);
    if (item.skin && !this._s.skin.has(item.skin)) this._pose(item.skin);
    if (gm.targets.length) this._morph(item);
    this._s.items.push(item);
    this._s.planDirty = true;
  }

  _addScat(sc) {
    for (const g of readScatter(this.scene, sc.obj, 0)) {
      const item = { ...g, id: sc.id, own: [], gm: this._mesh(sc.mesh.source), radius: sc.mesh.bounds.radius, mode: 4, bSlot: -1, inView: true, castVis: true }, d = new Float32Array(g.instances.length * 14);
      g.instances.forEach(({ matrix: m, seed, bend }, i) => {
        for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) d[i * 14 + r * 4 + c] = m[c * 4 + r];
        d[i * 14 + 12] = seed; d[i * 14 + 13] = bend;
      });
      item.count = g.instances.length; item.instances = true;
      bindVao(this.gl, this._s.st, null);
      item.vao = this._vao(item.own, item.gm, item.gm.vbo, this._buf(item.own, this.gl.ARRAY_BUFFER, d));
      this._dress(item); this._s.items.push(item);
      this._s.planDirty = true;
    }
  }

  _place(item) {
    const m = item.matrix, prevMirrored = item.mirrored;
    item.normals = normalMatrix(m);
    item.mirrored = isMirrored(m);
    const c = item.rec?.mesh?.bounds?.center;
    item.lc0 = c ? m[0] * c[0] + m[4] * c[1] + m[8] * c[2] : 0;
    item.lc1 = c ? m[1] * c[0] + m[5] * c[1] + m[9] * c[2] : 0;
    item.lc2 = c ? m[2] * c[0] + m[6] * c[1] + m[10] * c[2] : 0;
    item.tPos = null;
    const s = this._s;
    if (prevMirrored !== undefined && prevMirrored !== item.mirrored) s.planDirty = true;
    if (s.bValid && item.bSlot >= 0) { this._b.bd.set(m, item.bSlot); s.bDirty = true; }
  }

  _movePosFast(r, x, y, z) {
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return this._world.movePosOnly(r, x, y, z);
    const it = r.item, m = r.matrix, p64 = r.pos64;
    p64[0] = x; p64[1] = y; p64[2] = z;
    m[12] = x; m[13] = y; m[14] = z;
    if (r.center !== p64 && it) { const o = r.center; o[0] = it.lc0 + x; o[1] = it.lc1 + y; o[2] = it.lc2 + z; }
    if (it) {
      if (it.tPos) { const tp = it.tPos; tp[0] = x; tp[1] = y; tp[2] = z; }
      else {
        const t = r.obj.transform;
        if (t && typeof t === 'object' && t.length === undefined && t.matrix == null) { t.pos = [x, y, z]; it.tPos = t.pos; }
        else if (t && t.length >= 16) { t[12] = x; t[13] = y; t[14] = z; }
        else r.obj.pos = [x, y, z];
      }
      const s = this._s;
      if (s.bValid && it.bSlot >= 0) {
        const bd = this._b.bd, off = it.bSlot;
        bd[off + 12] = x; bd[off + 13] = y; bd[off + 14] = z;
        s.bDirty = true;
      }
    }
    return true;
  }

  updateTransformXYZ(ref, x, y, z) {
    const w = this._world;
    if (!w) return super.updateTransformXYZ(ref, x, y, z);
    const r = typeof ref === 'string' ? w.records.getById(ref) : this._object(ref, 'updateTransformXYZ');
    if (r === undefined) return super.updateTransformXYZ(ref, x, y, z);
    if (!r.item) return w.movePosOnly(r, x, y, z);
    if (!this._movePosFast(r, x, y, z)) return false;
    if (r.visible && r.castShadow) {
      w.shadowVersion++;
      if (!w.boundsDirty) {
        const box = w.box;
        if (!box || w.records.size < 64) w.boundsDirty = true;
        else {
          const c = r.center, q = r.radius, lo = box.lo, hi = box.hi;
          if (c[0] - q < lo[0]) lo[0] = c[0] - q - 0.5;
          if (c[1] - q < lo[1]) lo[1] = c[1] - q - 0.5;
          if (c[2] - q < lo[2]) lo[2] = c[2] - q - 0.5;
          if (c[0] + q > hi[0]) hi[0] = c[0] + q + 0.5;
          if (c[1] + q > hi[1]) hi[1] = c[1] + q + 0.5;
          if (c[2] + q > hi[2]) hi[2] = c[2] + q + 0.5;
        }
      }
    }
    return true;
  }

  /** Flat-slab WebGL 2 batch position fast path: WeakMap id-list cache, 0 normalMatrix rebuilds, direct instance slab writes. */
  updatePositions(ids, xyz) {
    const w = this._world;
    if (!w || !ids || !xyz) return 0;
    const s = this._s, n = Math.min(ids.length, Math.floor(xyz.length / 3));
    if (n <= 0) return 0;
    let cached = this._posCache.get(ids);
    if (!cached || cached.ver !== s.sceneVer || cached.n !== n) {
      const recs = w.records, byId = recs.byId, outRecs = new Array(n);
      let allLive = true;
      for (let i = 0; i < n; i++) {
        const id = ids[i];
        const r = typeof id === 'string' ? byId.get(id) : this._object(id, 'updatePositions');
        if (r === undefined || !r.item) { allLive = false; outRecs[i] = r ?? null; }
        else outRecs[i] = r;
      }
      cached = { ver: s.sceneVer, n, recs: outRecs, allLive };
      if (allLive) this._posCache.set(ids, cached);
    }
    const recs = cached.recs, bd = this._b.bd, writeSlab = s.bValid, recSize = w.records.size;
    const bBox = s.plan?.batchBox ?? null;
    let moved = 0, anyShadow = false, slabTouched = false;
    let box = w.boundsDirty ? null : w.box;
    let lo = box && recSize >= 64 ? box.lo : null, hi = lo ? box.hi : null;
    for (let i = 0; i < n; i++) {
      const r = recs[i];
      if (!r) continue;
      const i3 = i * 3, x = xyz[i3], y = xyz[i3 + 1], z = xyz[i3 + 2];
      if (!r.item || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        if (w.movePosOnly(r, x, y, z)) moved++;
        continue;
      }
      const it = r.item, m = r.matrix, p64 = r.pos64;
      p64[0] = x; p64[1] = y; p64[2] = z;
      m[12] = x; m[13] = y; m[14] = z;
      if (r.center !== p64) { const o = r.center; o[0] = it.lc0 + x; o[1] = it.lc1 + y; o[2] = it.lc2 + z; }
      if (it.tPos) { const tp = it.tPos; tp[0] = x; tp[1] = y; tp[2] = z; }
      else {
        const t = r.obj.transform;
        if (t && typeof t === 'object' && t.length === undefined && t.matrix == null) { t.pos = [x, y, z]; it.tPos = t.pos; }
        else if (t && t.length >= 16) { t[12] = x; t[13] = y; t[14] = z; }
        else r.obj.pos = [x, y, z];
      }
      if (writeSlab && it.bSlot >= 0) {
        const off = it.bSlot;
        bd[off + 12] = x; bd[off + 13] = y; bd[off + 14] = z;
        slabTouched = true;
      }
      if (bBox && it.bSlot >= 0) {
        const c = r.center, q = r.radius;
        if (c[0] - q < bBox[0]) bBox[0] = c[0] - q - 0.5;
        if (c[1] - q < bBox[1]) bBox[1] = c[1] - q - 0.5;
        if (c[2] - q < bBox[2]) bBox[2] = c[2] - q - 0.5;
        if (c[0] + q > bBox[3]) bBox[3] = c[0] + q + 0.5;
        if (c[1] + q > bBox[4]) bBox[4] = c[1] + q + 0.5;
        if (c[2] + q > bBox[5]) bBox[5] = c[2] + q + 0.5;
      }
      if (r.visible && r.castShadow) {
        anyShadow = true;
        if (lo) {
          const c = r.center, q = r.radius;
          if (c[0] - q < lo[0]) lo[0] = c[0] - q - 0.5;
          if (c[1] - q < lo[1]) lo[1] = c[1] - q - 0.5;
          if (c[2] - q < lo[2]) lo[2] = c[2] - q - 0.5;
          if (c[0] + q > hi[0]) hi[0] = c[0] + q + 0.5;
          if (c[1] + q > hi[1]) hi[1] = c[1] + q + 0.5;
          if (c[2] + q > hi[2]) hi[2] = c[2] + q + 0.5;
        } else if (!w.boundsDirty) {
          w.boundsDirty = true;
        }
      }
      moved++;
    }
    if (slabTouched) s.bDirty = true;
    if (anyShadow) w.shadowVersion++;
    return moved;
  }

  setVisible(ref, visible) {
    const ok = super.setVisible(ref, visible);
    if (ok) this._s.planDirty = true;
    return ok;
  }

  _dress(item) {
    const { raw, material, layer } = describe(this.scene, item.entry, item.index, item.named, true);
    Object.assign(item, { raw, material, layer });
    item.maps = SLOTS.map((slot) => this._tex(item, slot));
    item.image = item.maps[0];
    item.graph = item.material.fieldGraph?.glsl ? item.material.fieldGraph : null;
    item.look = null;
    this._s.planDirty = true;
  }

  _tex(item, slot) {
    const src = openTexture(this.backend, this.scene, item, this._errors, slot);
    if (!src) return null;
    const s = this._s, map = s.tex[src.srgb ? 1 : 0];
    if (map.has(src.key)) return map.get(src.key);
    const gl = this.gl, img = { own: [], ready: false };
    map.set(src.key, img);
    const upload = (px) => {
      if (!this._live || map.get(src.key) !== img) return;
      const fmt = src.srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8;
      img.tex = this._mk('Texture', img.own);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, img.tex); s.st.u = 0; s.st.t[0] = img.tex;
      if (px === src.rgba) gl.texImage2D(gl.TEXTURE_2D, 0, fmt, src.width, src.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
      else gl.texImage2D(gl.TEXTURE_2D, 0, fmt, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      img.ready = true;
      for (const o of s.items) if (o.maps?.includes(img)) o.look = null;
    };
    const ready = src.rgba ?? src.bitmap;
    if (ready) upload(ready);
    else s.load.push(src.load().then(upload).catch((e) => src.fail(e?.message ?? String(e))));
    return img;
  }
  whenTexturesReady() { return Promise.all(this._s.load.splice(0)).then(() => {}); }

  _pose(skin) {
    if (skin.source === this._world.restSkin) return;
    const gl = this.gl, s = this._s, data = writePose(skin, new Float32Array(skin.joints * 16)), known = s.skin.get(skin), own = [], tex = known?.tex ?? this._mk('Texture', own);
    gl.activeTexture(gl.TEXTURE0 + UNITS.jt); gl.bindTexture(gl.TEXTURE_2D, tex); s.st.u = UNITS.jt; s.st.t[UNITS.jt] = tex;
    if (known) { gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, skin.joints * 4, 1, gl.RGBA, gl.FLOAT, data); return; }
    s.skin.set(skin, { own, tex });
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, skin.joints * 4, 1, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }

  _morph(item) {
    const { vertices, targets } = item.gm, w = item.entry.morphWeights ?? item.entry.mesh.morphWeights, out = vertices.slice(), gl = this.gl;
    if (!w) return;
    targets.forEach((tg, t) => {
      if (!w[t]) return;
      for (const [d, at] of [[tg.positions, 0], [tg.normals, 3]]) if (d) for (let i = 0; i < d.length; i++) out[Math.floor(i / 3) * VERTEX_STRIDE_FLOATS + at + (i % 3)] += d[i] * w[t];
    });
    bindVao(gl, this._s.st, null);
    if (item.morphed) { gl.bindBuffer(gl.ARRAY_BUFFER, item.morphed); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out); }
    else { item.morphed = this._buf(item.own, gl.ARRAY_BUFFER, out); item.vao = this._vao(item.own, item.gm, item.morphed); this._s.planDirty = true; }
  }

  _changed(what, x, patch) {
    if (!this._live) return;
    const s = this._s;
    if (what === 'scene') { if (this._h.env && !this.environment.hdri) { this._h.env.destroy?.(); this._h.env = this._h.src = null; } this._upload(); }
    else if (what === 'moved') this._place(x.item);
    else if (what === 'morphed') this._morph(x.item);
    else if (what === 'posed') this._pose(x);
    else if (what === 'dressed') { this._redress(x, patch); s.planDirty = true; }
    else if (what === 'rescattered') { s.items = s.items.filter((i) => !i.instances || this._free(i.own)); for (const sc of this._world.scatter) this._addScat(sc); this._dropUnused(); s.planDirty = true; }
    else if (what === 'closeGeometry') { this._free(s.mesh.get(x.source)?.own ?? []); s.mesh.delete(x.source); s.planDirty = true; }
    else if (what !== 'reworn') {
      if (what !== 'added') s.items = s.items.filter((i) => i !== x.item || this._free(i.own));
      if (what !== 'removed') this._addObj(x);
      this._dropUnused();
      s.sceneVer++; s.planDirty = true;
    }
  }

  _redress(m, patch) {
    const s = this._s;
    for (const slot of SLOTS) {
      if (patch[slot] == null) continue;
      const again = openTexture(this.backend, this.scene, { id: m.id, material: patch }, null, slot), map = again && s.tex[again.srgb ? 1 : 0], old = map?.get(again.key);
      if (old) { this._free(old.own); map.delete(again.key); for (const it of s.items) if (it.maps?.includes(old)) this._dress(it); }
    }
    for (const it of s.items) if ((it.named ? this.scene.materials[it.named] : wornMaterial(this.scene, it.entry)) === m.source) this._dress(it);
    this._dropUnused();
  }

  _dropUnused() {
    const s = this._s, imgs = new Set(s.items.flatMap((i) => i.maps ?? [])), skins = new Set(this._world.skins.values());
    for (const map of s.tex) for (const [k, img] of map) if (!imgs.has(img)) { this._free(img.own); map.delete(k); }
    for (const [sk, { own }] of s.skin) if (!skins.has(sk)) { this._free(own); s.skin.delete(sk); }
  }

  _target(w, h, int, fmt, type, att, params = []) {
    const gl = this.gl, tex = this._mk('Texture'), fbo = this._mk('Framebuffer');
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, int, w, h, 0, fmt, type, null);
    for (const [n, v] of [['MIN_FILTER', gl.NEAREST], ['MAG_FILTER', gl.NEAREST], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE], ...params]) gl.texParameteri(gl.TEXTURE_2D, gl[`TEXTURE_${n}`], v);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, att, gl.TEXTURE_2D, tex, 0);
    gl.bindTexture(gl.TEXTURE_2D, null); this._s.st.u = 0; this._s.st.t[0] = null;
    return { tex, fbo };
  }

  _sunView(cam, rte) {
    const raw = this._world.shadowBox(), s = this._s;
    const ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0;
    const sd = this.environment.sunDir, sr = this.environment.shadowRange;
    const ce = cam.eye, ct = cam.target, lo = raw.lo, hi = raw.hi;
    const k = s.sunKey;
    if (k && s.sunCache
      && k[0] === lo[0] && k[1] === lo[1] && k[2] === lo[2] && k[3] === hi[0] && k[4] === hi[1] && k[5] === hi[2]
      && k[6] === ce[0] && k[7] === ce[1] && k[8] === ce[2] && k[9] === ct[0] && k[10] === ct[1] && k[11] === ct[2]
      && k[12] === sd[0] && k[13] === sd[1] && k[14] === sd[2] && k[15] === sr && k[16] === ox && k[17] === oy && k[18] === oz && k[19] === this.shadowSize) {
      this._shadowArea = s.sunArea;
      return s.sunCache;
    }
    const box = rte ? { lo: [lo[0] - ox, lo[1] - oy, lo[2] - oz], hi: [hi[0] - ox, hi[1] - oy, hi[2] - oz] } : raw;
    const [, area] = sunAreas(shadowSphere(box), rte ? [0, 0, 0] : ce, rte ? [ct[0] - ox, ct[1] - oy, ct[2] - oz] : ct, sr);
    const texel = 2 * area.radius / this.shadowSize;
    this._shadowArea = rte ? { ...area, center: [area.center[0] + ox, area.center[1] + oy, area.center[2] + oz] } : area;
    const out = { matrix: sunMatrix(area, sd, this.shadowSize, mat4.orthoGL), shift: [texel * 1.5, texel * 1.5 / (area.far - area.near), 1 / this.shadowSize] };
    const nk = s.sunKey ?? (s.sunKey = new Float64Array(20));
    nk[0] = lo[0]; nk[1] = lo[1]; nk[2] = lo[2]; nk[3] = hi[0]; nk[4] = hi[1]; nk[5] = hi[2];
    nk[6] = ce[0]; nk[7] = ce[1]; nk[8] = ce[2]; nk[9] = ct[0]; nk[10] = ct[1]; nk[11] = ct[2];
    nk[12] = sd[0]; nk[13] = sd[1]; nk[14] = sd[2]; nk[15] = sr; nk[16] = ox; nk[17] = oy; nk[18] = oz; nk[19] = this.shadowSize;
    s.sunArea = this._shadowArea;
    return (s.sunCache = out);
  }

  _setFrame(p, f) {
    if (p.frame === f) return;
    p.frame = f;
    const gl = this.gl, at = p.at;
    if (at.VP) gl.uniformMatrix4fv(at.VP, false, f.vp);
    if (!p.uf) { if (at.E) gl.uniform4fv(at.E, f.e); if (at.H) gl.uniform4fv(at.H, f.h); }
    if (!p.ul) { if (at.LC) gl.uniform4fv(at.LC, f.lc); if (at.LT) gl.uniform4fv(at.LT, f.lt); }
    if (at.LLM && f.lsh?.mode) gl.uniformMatrix4fv(at.LLM, false, f.lsh.m);
    if (at.A) gl.uniform1i(at.A, f.aov);
    if (at.LM && f.sun) { gl.uniformMatrix4fv(at.LM, false, f.sun.matrix); gl.uniform3fv(at.ST, f.sun.shift); }
    if (at.px) gl.uniform2f(at.px, 1 / this.width, 1 / this.height);
  }

  _mat(item, p, back) {
    const gl = this.gl, s = this._s, at = p.at, m = item.material, im = item.maps;
    if (!item.look) item.look = packMat(m, im ? im.map((x) => (x?.ready ? x : null)) : []);
    gl.uniform4fv(at.M, item.look);
    if (at.far) gl.uniform4f(at.far, item.maxDistance ?? 0, item.radius, 0, m.windFreq);
    if (at.back) gl.uniform1i(at.back, Number(back));
    if (p.fields.length) gl.uniform4fv(at.U, packUniforms(p.fields, m.uniforms));
    let samp = null;
    for (let i = 0; i < SLOTS.length; i++) {
      const u = SUNITS[i], img = im?.[i]?.ready ? im[i] : null;
      if (i > 0 && !at[SNAMES[i]]) continue;
      if (img || i > 0) {
        if (img && !samp) samp = this._samp(m.wrapS, m.wrapT, true);
        bindTex(gl, s.st, s.hasS, u, img ? img.tex : s.blank, img ? samp : null);
        if (img && !s.hasS) {
          const wrap = [gl.REPEAT, gl.CLAMP_TO_EDGE, gl.MIRRORED_REPEAT];
          if (s.st.u !== u) { gl.activeTexture(gl.TEXTURE0 + u); s.st.u = u; }
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap[m.wrapS]); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap[m.wrapT]);
        }
      }
    }
    if (at.uHdriMap) bindTex(gl, s.st, s.hasS, UNITS.uHdriMap, this._h.env?.tex ?? s.blank, this._h.env && !this._h.env.isRgbe ? this._samp(0, 1, true) : null);
  }

  _draw(item, name, f, back = false) {
    const gl = this.gl, s = this._s, mode = item.instances ? 'scatter' : false;
    const p = (name === 'plain' && item.graph && this._prog('field', mode, item.graph)) || this._prog(name, mode), at = p.at;
    useProg(gl, s.st, p.id); this._setFrame(p, f); this._mat(item, p, back);
    if (at.pid) gl.uniform1ui(at.pid, item.pickId);
    if (at.PT && glPrimMod) glPrimMod.setGlPointUniform(gl, at.PT, item, f, this.height);
    if (!item.instances) {
      const j = item.skin && s.skin.get(item.skin), isBb = Boolean(item.material.billboard && glPrimMod);
      const wm = isBb && f.cam ? glPrimMod.buildBillboardMatrix(item, f.cam, f.rte, f.vh || this.height, this._b.rm) : rteMat(item, f.rte, this._b.rm);
      gl.uniformMatrix4fv(at.W, false, wm);
      if (at.NM) gl.uniformMatrix3fv(at.NM, false, isBb ? normalMatrix(wm) : item.normals);
      if (at.joints) gl.uniform1i(at.joints, j ? item.skin.joints : 0);
      if (at.shaded) gl.uniform1f(at.shaded, Number(item.receiveShadow));
      if (j) bindTex(gl, s.st, s.hasS, UNITS.jt, j.tex, null);
    }
    setCull(gl, s.st, name === 'glass' || !isTwoSided(item), back ? gl.FRONT : gl.BACK, item.mirrored ? gl.CW : gl.CCW);
    bindVao(gl, s.st, item.vao);
    if (item.instances) gl.drawElementsInstanced(item.mode, item.gm.count, gl.UNSIGNED_INT, 0, item.count);
    else gl.drawElements(item.mode, item.gm.count, gl.UNSIGNED_INT, 0);
    this._calls++;
  }

  _rebuildPlan() {
    const gl = this.gl, s = this._s, items = s.items;
    this._free(s.planOwn);
    const groups = new Map(), singles = [], batches = [], offs = [], vaos = [];
    const waters = [], glasses = [], wboits = [], overlays = [];
    let total = 0, batchTris = 0, allBatchCast = true, allBatchVisible = true, hasBatchWind = false, anyCaster = false;
    let bx0 = Infinity, by0 = Infinity, bz0 = Infinity, bx1 = -Infinity, by1 = -Infinity, bz1 = -Infinity;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      it.bSlot = -1;
      const m = it.material;
      if (m.depthTest === false) { overlays.push(it); continue; }
      if (m.blending !== 'normal' || m.blend || m.billboard || it.mode === 0) { wboits.push(it); continue; }
      if (!isSolid(it)) {
        if (it.layer === 'water') waters.push(it);
        else if (it.layer === 'glass') glasses.push(it);
        else if (it.layer === 'wboit') wboits.push(it);
        continue;
      }
      if (it.entry.visible !== false && it.castShadow) anyCaster = true;
      if (!s.inst || it.instances || it.skin || it.morphed || it.graph || it.mode !== 4) {
        singles.push(it);
        continue;
      }
      const k = `${it.gm.id}|${it.layer}|${Number(m.doubleSided)}|${Number(m.alphaCutoff > 0)}|${Number(it.mirrored)}|${Number(it.receiveShadow)}`;
      let g = groups.get(k);
      if (!g) groups.set(k, (g = []));
      let hit = null;
      for (let j = 0; j < g.length; j++) if (g[j][0].raw === it.raw) { hit = g[j]; break; }
      if (hit) hit.push(it); else g.push([it]);
    }
    let bb = null;
    for (const g of groups.values()) {
      for (let j = 0; j < g.length; j++) {
        const b = g[j];
        if (b.length < 2) singles.push(b[0]);
        else {
          b.sort((a, c) => a.pickId - c.pickId);
          const byteOff = total * 64;
          offs.push(byteOff);
          if (!bb) bb = (s.bb ??= this._mk('Buffer'));
          const gm = b[0].gm, vao = this._vao(s.planOwn, gm, gm.vbo, bb, true);
          if (byteOff !== 0) {
            bindVao(gl, s.st, vao); gl.bindBuffer(gl.ARRAY_BUFFER, bb);
            for (let c = 0; c < 4; c++) { gl.enableVertexAttribArray(4 + c); gl.vertexAttribPointer(4 + c, 4, gl.FLOAT, false, 64, byteOff + c * 16); gl.vertexAttribDivisor(4 + c, 1); }
            bindVao(gl, s.st, null);
          }
          vaos.push(vao);
          for (let k = 0; k < b.length; k++) {
            const it = b[k];
            it.bSlot = (total + k) * 16;
            if (!it.castShadow) allBatchCast = false;
            if (it.entry.visible === false) allBatchVisible = false;
            if (it.material.wind > 0) hasBatchWind = true;
            if (it.rec) {
              const c = it.rec.center, q = it.rec.radius;
              if (c[0] - q < bx0) bx0 = c[0] - q;
              if (c[1] - q < by0) by0 = c[1] - q;
              if (c[2] - q < bz0) bz0 = c[2] - q;
              if (c[0] + q > bx1) bx1 = c[0] + q;
              if (c[1] + q > by1) by1 = c[1] + q;
              if (c[2] + q > bz1) bz1 = c[2] + q;
            }
          }
          batches.push(b);
          batchTris += (gm.count / 3) * b.length;
          total += b.length;
        }
      }
    }
    if (total > 0 && this._b.bd.length < total * 16) this._b.bd = new Float32Array(total * 16);
    if (total > 0 && this._b.sbd.length < total * 16) this._b.sbd = new Float32Array(total * 16);
    const batchBox = total > 0 && bx0 <= bx1 ? Float64Array.of(bx0, by0, bz0, bx1, by1, bz1) : null;
    s.plan = { singles, batches, offs, vaos, total, batchTris, allBatchCast, allBatchVisible, hasBatchWind, anyCaster, batchBox, waters, glasses, wboits, overlays };
    s.planDirty = false;
    s.bValid = false;
    s.bDirty = true;
    return s.plan;
  }

  _drawSolidPlan(plan, pass, f, batchOk, fullFast, shadowMode) {
    const gl = this.gl, s = this._s, B = this._b;
    const singles = plan.singles, batches = plan.batches;
    for (let i = 0; i < singles.length; i++) {
      const it = singles[i];
      if (shadowMode ? it.castVis : it.inView) this._draw(it, pass, f);
    }
    if (!batches.length) return;
    if (!batchOk || !s.inst) {
      for (let i = 0; i < batches.length; i++) {
        const b = batches[i];
        for (let k = 0; k < b.length; k++) {
          const it = b[k];
          if (shadowMode ? it.castVis : it.inView) this._draw(it, pass, f);
        }
      }
      return;
    }

    let buf, drawList, drawOffs, drawCounts, usePlanVaos = false;
    if (fullFast && !f.rte) {
      const needed = plan.total * 16;
      if (!s.bValid) {
        for (let i = 0; i < batches.length; i++) {
          const b = batches[i];
          for (let k = 0; k < b.length; k++) B.bd.set(b[k].matrix, b[k].bSlot);
        }
        s.bValid = true; s.bDirty = true;
      }
      buf = (s.bb ??= this._mk('Buffer'));
      if (s.bDirty) {
        bindVao(gl, s.st, null); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        const view = B.bd.subarray(0, needed);
        if (s.bBufCap < needed) { gl.bufferData(gl.ARRAY_BUFFER, view, gl.DYNAMIC_DRAW); s.bBufCap = needed; }
        else gl.bufferSubData(gl.ARRAY_BUFFER, 0, view);
        s.bDirty = false;
      }
      drawList = batches; drawOffs = plan.offs; drawCounts = null; usePlanVaos = true;
    } else {
      buf = (s.sb ??= this._mk('Buffer'));
      const sbd = B.sbd;
      drawList = []; drawOffs = []; drawCounts = [];
      let cur = 0;
      for (let i = 0; i < batches.length; i++) {
        const b = batches[i], start = cur;
        let only = null;
        for (let k = 0; k < b.length; k++) {
          const it = b[k];
          if (!(shadowMode ? it.castVis : it.inView)) continue;
          if (cur === start) only = it;
          sbd.set(f.rte ? rteMat(it, f.rte, B.rm) : it.matrix, cur++ * 16);
        }
        const nVis = cur - start;
        if (nVis === 1) { cur = start; this._draw(only, pass, f); }
        else if (nVis > 1) { drawList.push(b); drawOffs.push(start * 64); drawCounts.push(nVis); }
      }
      if (cur === 0) return;
      const needed = cur * 16;
      bindVao(gl, s.st, null); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      const view = sbd.subarray(0, needed);
      if (s.sBufCap < needed) { gl.bufferData(gl.ARRAY_BUFFER, view, gl.DYNAMIC_DRAW); s.sBufCap = needed; }
      else gl.bufferSubData(gl.ARRAY_BUFFER, 0, view);
    }

    const p = this._prog(pass, 'batch'), at = p.at;
    useProg(gl, s.st, p.id); this._setFrame(p, f);
    for (let i = 0; i < drawList.length; i++) {
      const b = drawList[i], rep = b[0], gm = rep.gm, off = drawOffs[i], cnt = drawCounts ? drawCounts[i] : b.length;
      this._mat(rep, p, false);
      if (at.pid) gl.uniform1ui(at.pid, 0);
      if (at.shaded) gl.uniform1f(at.shaded, Number(rep.receiveShadow));
      setCull(gl, s.st, !isTwoSided(rep), gl.BACK, rep.mirrored ? gl.CW : gl.CCW);
      if (usePlanVaos) {
        bindVao(gl, s.st, plan.vaos[i]);
      } else {
        if (!gm.bVao) { gm.bVao = this._vao(gm.own, gm, gm.vbo, buf, true); gm.bBuf = buf; gm.bOff = 0; }
        bindVao(gl, s.st, gm.bVao);
        if (gm.bBuf !== buf || gm.bOff !== off) {
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          for (let c = 0; c < 4; c++) { gl.enableVertexAttribArray(4 + c); gl.vertexAttribPointer(4 + c, 4, gl.FLOAT, false, 64, off + c * 16); gl.vertexAttribDivisor(4 + c, 1); }
          gm.bBuf = buf; gm.bOff = off;
        }
      }
      gl.drawElementsInstanced(4, gm.count, gl.UNSIGNED_INT, 0, cnt);
      this._calls++;
    }
  }

  render(rawCamera, time = 0, opts = {}) {
    if (!this._live) return false;
    const gl = this.gl, s = this._s, B = this._b, started = performance.now(), aov = AOV_MODES[this.aovMode], sh = this.shadowSize > 0 ? this.environment.shadowStrength : 0;
    const box = opts?.viewport?.length >= 4 ? opts.viewport : null;
    const vw0 = box ? Math.max(1, Math.round(box[2])) : this.width, vh0 = box ? Math.max(1, Math.round(box[3])) : this.height;
    const camera = resolveGlCamera(rawCamera, vw0 / Math.max(1, vh0), B);
    this._camera = camera; this._time = time; this._calls = B.culled = 0;
    const plan = s.planDirty || !s.plan ? this._rebuildPlan() : s.plan;
    const eye = camera.eye, rte = Math.hypot(eye[0], eye[1], eye[2]) > RTE_D ? [eye[0], eye[1], eye[2]] : null;
    const vp = rte && camera.projGL ? mat4.viewProjRTE(eye, camera.target, camera.up ?? [0, 1, 0], camera.projGL, B.rvp) : camera.viewProjGL;
    frustumGl(vp, B.fr);
    const shOn = sh > 0 && aov === 0 && plan.anyCaster;
    const sun = shOn ? this._sunView(camera, rte) : null;
    if (!shOn) this._shadowArea = null;
    packFrame(this.environment, camera, time, shOn ? sh : 0, rte, B.fb);
    const hv = B.fb.subarray(64, 104), hd = this._h.env;
    if (hd?.isActive) {
      const mm = Math.max(0, (hd.mipCount || 1) - 1);
      hv[0] = this.environment.hdriIntensity ?? 1; hv[1] = this.environment.hdriRotation ?? 0;
      hv[2] = hd.isRgbe ? -(mm + 0.001) : mm; hv[3] = this.environment.hdriBackground !== false ? 2 : 1;
      if (hd.sh) hv.set(hd.sh, 4);
    }
    const rteOn = Boolean(rte);
    const lightsNeedPack = this._lightsDirty || !s.lightsUploaded || s.lastShOn !== shOn || s.lastRte !== rteOn
      || (rteOn && (s.lastRteX !== rte[0] || s.lastRteY !== rte[1] || s.lastRteZ !== rte[2]));
    let nl = s.lastNl;
    if (lightsNeedPack) {
      nl = glPrimMod ? glPrimMod.packGlLights(this._settings.lights, rte, B.lb, B.lsh, shOn, MAX_LT) : 0;
      this._lightsDirty = false;
      s.lastNl = nl; s.lastShOn = shOn; s.lastRte = rteOn;
      if (rteOn) { s.lastRteX = rte[0]; s.lastRteY = rte[1]; s.lastRteZ = rte[2]; }
    }
    if (s.ubo) {
      gl.bindBuffer(gl.UNIFORM_BUFFER, s.fUbo); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, B.fb); gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, s.fUbo);
      if (lightsNeedPack) {
        gl.bindBuffer(gl.UNIFORM_BUFFER, s.lUbo); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, B.lb.subarray(0, 4 + Math.max(1, nl) * 16));
        s.lightsUploaded = true;
      }
      gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, s.lUbo);
    } else {
      s.lightsUploaded = true;
    }

    const ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0;
    let allBatchesInView = false, totalTris = 0;
    if (plan.batchBox && plan.allBatchVisible && !plan.hasBatchWind) {
      const bb = plan.batchBox;
      const cx = (bb[0] + bb[3]) * 0.5, cy = (bb[1] + bb[4]) * 0.5, cz = (bb[2] + bb[5]) * 0.5;
      const rad = 0.5 * Math.hypot(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]);
      if (inFrustumAllInside(B.fr, cx - ox, cy - oy, cz - oz, rad)) {
        allBatchesInView = true;
        totalTris = plan.batchTris;
      }
    }

    const testItem = (it) => {
      if (it.entry.visible === false) { it.inView = false; it.castVis = false; return; }
      it.castVis = Boolean(it.castShadow);
      if (it.instances || it.layer === 'water' || !it.rec) {
        it.inView = true;
        if (it.mode === 4) totalTris += (it.gm.count / 3) * (it.count ?? 1);
      } else {
        const c = it.rec.center, r = it.rec.radius * (it.skin || it.morphed || it.material.wind > 0 ? 2 : 1) + (it.skin || it.morphed ? 1 : 0);
        if (inFrustum(B.fr, c[0] - ox, c[1] - oy, c[2] - oz, r)) {
          it.inView = true;
          if (it.mode === 4) totalTris += (it.gm.count / 3) * (it.count ?? 1);
        } else {
          it.inView = false;
          B.culled++;
        }
      }
    };

    let allBatchCastVis = plan.batches.length > 0 && plan.allBatchVisible && plan.allBatchCast;
    if (allBatchesInView) {
      for (let i = 0; i < plan.singles.length; i++) testItem(plan.singles[i]);
      for (let i = 0; i < plan.waters.length; i++) testItem(plan.waters[i]);
      for (let i = 0; i < plan.glasses.length; i++) testItem(plan.glasses[i]);
      for (let i = 0; i < plan.wboits.length; i++) testItem(plan.wboits[i]);
      for (let i = 0; i < plan.overlays.length; i++) testItem(plan.overlays[i]);
      if (shOn && !allBatchCastVis) {
        for (let i = 0; i < plan.batches.length; i++) {
          const b = plan.batches[i];
          for (let k = 0; k < b.length; k++) b[k].castVis = b[k].entry.visible !== false && Boolean(b[k].castShadow);
        }
      }
    } else {
      allBatchesInView = plan.batches.length > 0 && plan.allBatchVisible;
      allBatchCastVis = plan.batches.length > 0 && plan.allBatchVisible && plan.allBatchCast;
      const items = s.items;
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        testItem(it);
        if (it.bSlot >= 0) {
          if (!it.inView) allBatchesInView = false;
          if (!it.castVis) allBatchCastVis = false;
        }
      }
    }

    const e = B.fb.subarray(0, 64), lc = B.lb.subarray(0, 4), lt = B.lb.subarray(4, 4 + Math.max(1, nl) * 16);
    setBlend(gl, s.st, false); setDepth(gl, s.st, true, true, gl.LEQUAL);
    if (shOn) {
      const sz = this.shadowSize;
      if (!s.sh) s.sh = this._target(sz, sz, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
      bindTex(gl, s.st, s.hasS, UNITS.sm, null, null);
      gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, s.sh.fbo); gl.viewport(0, 0, sz, sz); gl.clear(gl.DEPTH_BUFFER_BIT);
      this._drawSolidPlan(plan, 'shadow', { vp: sun.matrix, e, h: hv, lc, lt, nl, rte }, true, allBatchCastVis, true);
      bindTex(gl, s.st, s.hasS, UNITS.sm, s.sh.tex, null);
      if (B.lsh.mode === 1) {
        if (!s.lsh1) s.lsh1 = this._target(512, 512, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, null, null);
        gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, s.lsh1.fbo); gl.viewport(0, 0, 512, 512); gl.clear(gl.DEPTH_BUFFER_BIT);
        this._drawSolidPlan(plan, 'shadow', { vp: B.lsh.m.subarray(0, 16), e, h: hv, lc, lt, nl, rte }, true, allBatchCastVis, true);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, s.lsh1.tex, null);
      } else if (B.lsh.mode === 2) {
        if (!s.lsh6) s.lsh6 = this._target(768, 512, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, null, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, s.lsh6.fbo); gl.enable(gl.SCISSOR_TEST);
        for (let fi = 0; fi < 6; fi++) {
          const tx = (fi % 3) * 256, ty = (fi / 3 | 0) * 256;
          gl.viewport(tx, ty, 256, 256); gl.scissor(tx, ty, 256, 256); gl.clear(gl.DEPTH_BUFFER_BIT);
          this._drawSolidPlan(plan, 'shadow', { vp: B.lsh.m.subarray(fi * 16, fi * 16 + 16), e, h: hv, lc, lt, nl, rte }, true, allBatchCastVis, true);
        }
        gl.disable(gl.SCISSOR_TEST);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, s.lsh6.tex, null);
      } else {
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, s.dBlank.tex, null);
      }
    } else {
      bindTex(gl, s.st, s.hasS, UNITS.sm, s.dBlank.tex, null);
      bindTex(gl, s.st, s.hasS, UNITS.uLocSm, s.dBlank.tex, null);
    }
    const vx = box ? Math.round(box[0]) : 0, vw = vw0, vh = vh0, vy = box ? this.height - Math.round(box[1]) - vh : 0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(vx, vy, vw, vh);
    if (box) { gl.enable(gl.SCISSOR_TEST); gl.scissor(vx, vy, vw, vh); } else gl.disable(gl.SCISSOR_TEST);
    gl.clear(opts?.clear !== false ? gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT : gl.DEPTH_BUFFER_BIT);
    const f = { vp, e, h: hv, lc, lt, nl, aov, sun, rte, lsh: B.lsh, cam: camera, vh };
    this._drawSolidPlan(plan, 'plain', f, aov !== AOV_MODES.pickId, allBatchesInView, false);
    this._sky(f, camera, vw / vh);
    if (plan.waters.length) {
      setDepth(gl, s.st, true, true, gl.LEQUAL);
      for (let i = 0; i < plan.waters.length; i++) if (plan.waters[i].inView) this._draw(plan.waters[i], 'water', f);
    }
    const applyBlend = (it) => (glPrimMod ? glPrimMod.applyGlBlend(gl, it.material.blending) : gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA));
    if (plan.glasses.length || plan.wboits.length) {
      const away = (it) => (it.matrix ? (it.matrix[12] - eye[0]) ** 2 + (it.matrix[13] - eye[1]) ** 2 + (it.matrix[14] - eye[2]) ** 2 : 0);
      setDepth(gl, s.st, true, false, gl.LEQUAL);
      if (plan.glasses.length) {
        const glass = plan.glasses.filter((i) => i.inView).sort((a, b) => away(b) - away(a));
        if (glass.length && aov === 0) this._copyBg();
        for (const it of glass) { if (aov === 0) this._draw(it, 'glass', f, true); this._draw(it, 'glass', f); }
      }
      if (plan.wboits.length) {
        const wboit = plan.wboits.filter((i) => i.inView).sort((a, b) => away(b) - away(a));
        if (wboit.length) {
          setBlend(gl, s.st, true);
          for (const it of wboit) {
            setDepth(gl, s.st, true, it.material.depthWrite != null ? Boolean(it.material.depthWrite) : false, gl.LEQUAL);
            applyBlend(it);
            this._draw(it, 'plain', f);
          }
        }
      }
    }
    if (plan.overlays.length) {
      setDepth(gl, s.st, false, false, gl.ALWAYS);
      setBlend(gl, s.st, true);
      for (const it of plan.overlays) if (it.inView) { applyBlend(it); this._draw(it, 'plain', f); }
    }
    if (box) gl.disable(gl.SCISSOR_TEST);
    bindVao(gl, s.st, null);
    this._drawn(started, this._calls, totalTris);
    return true;
  }

  _sky(f, cam, aspect) {
    const gl = this.gl, s = this._s, B = this._b, p = this._prog('sky', false), half = Math.tan(cam.fovY / 2);
    useProg(gl, s.st, p.id);
    if (!p.uf) { if (p.at.E) gl.uniform4fv(p.at.E, f.e); if (p.at.H) gl.uniform4fv(p.at.H, f.h); }
    if (p.at.LM && f.sun) { gl.uniformMatrix4fv(p.at.LM, false, f.sun.matrix); gl.uniform3fv(p.at.ST, f.sun.shift); }
    if (p.at.IVP) {
      const v = cam.view, vr = B.vr;
      vr.set(v); vr[12] = 0; vr[13] = 0; vr[14] = 0; vr[15] = 1;
      mat4.multiply(cam.projGL, vr, B.ivp);
      mat4.invert(B.ivp, B.ivp);
      gl.uniformMatrix4fv(p.at.IVP, false, B.ivp);
    }
    if (p.at.A) gl.uniform1i(p.at.A, f.aov);
    if (p.at.px) gl.uniform2f(p.at.px, half * aspect, half);
    if (p.at.uHdriMap) bindTex(gl, s.st, s.hasS, UNITS.uHdriMap, this._h.env?.tex ?? s.blank, this._h.env && !this._h.env.isRgbe ? this._samp(0, 1, true) : null);
    setDepth(gl, s.st, true, false, gl.LEQUAL);
    setCull(gl, s.st, false, gl.BACK, gl.CCW); bindVao(gl, s.st, null); gl.drawArrays(gl.TRIANGLES, 0, 3); this._calls++;
  }

  _copyBg() {
    const gl = this.gl, s = this._s, b = (s.bg ??= { own: [] });
    const w = Math.max(1, gl.drawingBufferWidth || this.width), h = Math.max(1, gl.drawingBufferHeight || this.height);
    if (b.w !== w || b.h !== h) {
      this._free(b.own);
      Object.assign(b, { tex: this._mk('Texture', b.own), w, h });
      gl.activeTexture(gl.TEXTURE0 + UNITS.bg); s.st.u = UNITS.bg;
      gl.bindTexture(gl.TEXTURE_2D, b.tex); s.st.t[UNITS.bg] = b.tex;
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGB8, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    } else {
      gl.activeTexture(gl.TEXTURE0 + UNITS.bg); s.st.u = UNITS.bg;
      gl.bindTexture(gl.TEXTURE_2D, b.tex); s.st.t[UNITS.bg] = b.tex;
    }
    if (s.hasS && s.st.s[UNITS.bg] !== null) { gl.bindSampler(UNITS.bg, null); s.st.s[UNITS.bg] = null; }
    gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
  }

  getTelemetry() { return Object.defineProperty(super.getTelemetry(), 'culledInstances', { value: this._b.culled, enumerable: false }); }

  async pickAt(x, y, rawCamera = this._camera) {
    const [px, py] = this._pixel(x, y), blocked = this._blocked();
    if (blocked) return this._miss(px, py, blocked);
    const gl = this.gl, s = this._s, B = this._b;
    const camera = resolveGlCamera(rawCamera, this.width / Math.max(1, this.height), B);
    resetState(s.st);
    if (!s.pk) {
      s.pk = this._target(1, 1, gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, gl.COLOR_ATTACHMENT0);
      const d = this._mk('Renderbuffer'); gl.bindRenderbuffer(gl.RENDERBUFFER, d); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, 1, 1); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, d);
    }
    gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, s.pk.fbo); gl.viewport(-px, py + 1 - this.height, this.width, this.height);
    setBlend(gl, s.st, false); setDepth(gl, s.st, true, true, gl.LEQUAL);
    gl.clearBufferuiv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.DEPTH, 0, [1]);
    const eye = camera.eye, rte = Math.hypot(eye[0], eye[1], eye[2]) > RTE_D ? [eye[0], eye[1], eye[2]] : null;
    const vp = rte && camera.projGL ? mat4.viewProjRTE(eye, camera.target, camera.up ?? [0, 1, 0], camera.projGL, B.rvp) : camera.viewProjGL;
    packFrame(this.environment, camera, this._time ?? 0, 0, rte, B.fb);
    if (s.ubo) { gl.bindBuffer(gl.UNIFORM_BUFFER, s.fUbo); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, B.fb); gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, s.fUbo); }
    const f = { vp, e: B.fb.subarray(0, 64), h: B.fb.subarray(64, 104), lc: B.lb.subarray(0, 4), lt: B.lb.subarray(4, 20), nl: 0, rte, cam: camera, vh: this.height }, out = new Uint32Array(4);
    for (const it of s.items) if (it.entry.visible !== false) this._draw(it, 'pick', f);
    gl.readPixels(0, 0, 1, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); bindVao(gl, s.st, null);
    return out[0] ? this._hit(px, py, out[0], this._world.picked(out[0])) : this._miss(px, py);
  }

  dispose() {
    this.disposed = true; this.initialized = false; this._h.seq++;
    if (!this.gl) return;
    this.canvas.removeEventListener?.('webglcontextlost', this._onLost);
    this.canvas.removeEventListener?.('webglcontextrestored', this._onRestored);
    this._h.env?.destroy?.();
    const s = this._s;
    for (const o of [s.own, s.planOwn, ...[...s.items, ...s.mesh.values(), ...s.tex[0].values(), ...s.tex[1].values(), ...s.skin.values(), s.bg].map((x) => x?.own ?? [])]) this._free(o);
    if (this.opts.ownsCanvas !== false) this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    this._forget(); this.gl = this._camera = null;
  }
}
