// @gelatin/engine/viewer/webgl2: WebGL 2 parity renderer (normal/ORM/AO/emissive maps, 64 forward lights, lazy L2 SH + HDRI IBL,
// auto-instancing, UBOs & WebGLSampler pool, CPU frustum culling, GL state cache, Float64 RTE, multi-view, ortho, O(1) glass AgX).
import { AOV_MODES, applyCameraRoll, applyExtractedHdriSun, frustumFromViewProj, mat4, normalizeAnisotropy, VERTEX_STRIDE_BYTES, VERTEX_STRIDE_FLOATS, warnOnce, wornMaterial } from '../core/index.mjs';
let glPrimMod = null, glIoMod = null;
const loadGlPrims = () => glPrimMod ? Promise.resolve(glPrimMod) : import('../gpu/point-cloud.mjs').then((m) => (glPrimMod = m));
const loadGlIo = () => glIoMod ? Promise.resolve(glIoMod) : import('./viewer-io.mjs').then((m) => (glIoMod = m));
import { extractFieldUniforms, packUniforms } from '../gpu/field-uniforms.mjs';
import { normalizeSunCascades, shadowSphere, sunAreas, sunMatrix } from '../gpu/sun-shadow.mjs';
import { describe, FallbackRenderer, indicesOf, isMirrored, isSolid, isTwoSided, normalMatrix, openTexture, readScatter } from './fallback.mjs';

const MAX_LT = 64, RTE_D = 256;
const SLOTS = ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture', 'anisotropyTexture', 'thicknessTexture', 'clearcoatNormalTexture'];
const SNAMES = ['bt', 'uNormMap', 'uOrmMap', 'uAoMap', 'uEmisMap', 'uAnisoMap', 'uThickMap', 'uCcNormMap'];
const UNITS = { bt: 0, sm: 1, jt: 2, bg: 3, uCcNormMap: 3, uNormMap: 4, uOrmMap: 5, uAoMap: 6, uEmisMap: 7, uHdriMap: 8, uLocSm: 9, uAnisoMap: 10, uThickMap: 11 };
const SUNITS = [0, 4, 5, 6, 7, 10, 11, 3];
const TOPO = { 'point-list': 0, 'line-list': 1, 'line-strip': 3 };

// Static draws can omit empty slots. Once a layer streams, its original
// indices must stay addressable even when patches leave holes.
function scatterData(instances, capacity = 0) {
  const d = new Float32Array((capacity || instances.length) * 14);
  instances.forEach(({ matrix: m, seed, bend, tint, slot }, i) => {
    const base = 14 * (capacity ? slot : i);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) d[base + r * 4 + c] = m[c * 4 + r];
    // Negative integers -(1 + rgb555 + bend8 * 32768) hold RGB555 tint + 8-bit bend exactly in float32 (<= 2^23); bend=0 matches -1..-32768.
    d[base + 12] = seed;
    const b8 = bend > 0 ? Math.min(255, Math.round(bend * 255)) : 0;
    d[base + 13] = tint ? -(1 + Math.round((tint[0] * 1024 + tint[1] * 32 + tint[2]) * 31) + b8 * 32768) : bend;
  });
  return d;
}

// A vertex discard still launches every vertex of every remote copy.
// For heavy draws compact only when the eye leaves a guarded region.
// Keep the original order, and leave the exact cuts and fades to GLSL.
function gatherScatter(gl, state, item, eye) {
  const window = item.rangeWindow, { data, pad } = window;
  const dx = eye[0] - window.x, dy = eye[1] - window.y, dz = eye[2] - window.z;
  if (dx * dx + dy * dy + dz * dz < pad * pad) return;
  window.x = eye[0]; window.y = eye[1]; window.z = eye[2];
  const near = Math.max(0, item.minDistance - pad - 0.01), far = item.maxDistance + pad + 0.01;
  if (!state.gathered || state.gathered.length < data.length) state.gathered = new Float32Array(data.length);
  const dst = state.gathered;
  let end = 0;
  for (let k = 0; k < data.length; k += 14) {
    const a = data[k], b = data[k + 4], c = data[k + 8];
    const size2 = a * a + b * b + c * c;
    if (!size2) continue;
    const x = data[k + 3] - window.x, y = data[k + 7] - window.y, z = data[k + 11] - window.z;
    const d2 = x * x + y * y + z * z;
    const edge = item.rangeFromOrigin ? far : far + Math.max(0.25, item.radius * Math.sqrt(size2));
    if (d2 < near * near || d2 > edge * edge) continue;
    for (let j = 0; j < 14; j++) dst[end++] = data[k + j];
  }
  item.count = end / 14;
  if (!end) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, item.instanceBuffer);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, dst.subarray(0, end));
}

const head = (ubo, lt) => `#version 300 es
precision highp float;precision highp int;precision highp sampler2DShadow;precision highp sampler2DArray;precision highp sampler3D;
${ubo ? `layout(std140) uniform FrameBlock{vec4 E[16];vec4 H[10];vec4 RTE;};${lt ? `layout(std140) uniform LightBlock{vec4 LC;vec4 LT[${MAX_LT * 4}];};` : ''}`
    : `uniform vec4 E[16],H[10],RTE;${lt ? `uniform vec4 LC;uniform vec4 LT[${MAX_LT * 4}];` : ''}`}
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
#ifdef G4_SCATTER
in float scFade;
void scClip(float alpha){
if(scFade<=0.)return;
float limit=fract(52.982919*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715))));
if(M[10].x>=.5&&M[6].w>.01){
float density=clamp((alpha-M[6].w)/max(.001,1.-M[6].w),0.,1.);
limit=mix(limit,density,.61);
}
if(limit<=scFade)discard;
}
#else
void scClip(float alpha){}
#endif
`;

const SKY = `uniform sampler2D uHdriMap;
const mat3 AGX_A=mat3(.84248,.04233,.04238,.07843,.87847,.07843,.07922,.07917,.87914),AGX_B=mat3(1.19688,-.0529,-.05297,-.09802,1.1519,-.09804,-.09903,-.09896,1.15107);
vec3 agxP(vec3 v){vec3 v2=v*v,v4=v2*v2;return 15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+.4298*v2+.1191*v-.00232;}
vec3 agx(vec3 c){return clamp(AGX_B*agxP((clamp(log2(max(AGX_A*max(c,vec3(0.)),vec3(1e-6))),-12.47393,4.026069)+12.47393)/16.5),0.,1.);}
vec3 linSrgb(vec3 c){vec3 v=clamp(c,0.,1.);return mix(1.055*pow(max(v,vec3(1e-6)),vec3(1./2.4))-.055,v*12.92,lessThanEqual(v,vec3(.0031308)));}
vec3 pbrN(vec3 ci){vec3 c=max(ci,vec3(0.));float x=min(c.r,min(c.g,c.b)),o=x<.08?x-6.25*x*x:.04;c-=o;float pk=max(c.r,max(c.g,c.b));if(pk<.76)return clamp(c,0.,1.);float d=.24,np=1.-d*d/(pk+d-.76);c*=np/pk;return clamp(mix(c,vec3(np),1.-1./(.15*(pk-np)+1.)),0.,1.);}
vec3 tm(vec3 c){float m=E[15].w;return m>1.5?linSrgb(max(c,vec3(0.))):m>.5?linSrgb(pbrN(c)):agx(c);}
vec4 show(vec3 c,float a){return vec4(tm(c*(M[5].z>.5?1.:max(E[7].z,.05))),a);}
vec4 showSky(vec3 c,float a){return vec4(tm(c*max(E[7].z,.05)),a);}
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

const LIGHT = `in vec3 wp,wn,wr,lpos,sMk;in vec4 at,vc,wt;flat in float sd,rs,wSc;out vec4 fc;uniform int A;uniform sampler2DShadow sm;uniform mat4 LM;uniform vec3 ST;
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
float D(float nh,float a){float k=a/max(1.-nh*nh+(nh*a)*(nh*a),1e-7);return k*k/PI;}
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
if(A==5)return vec3(ao);if(A==6)return vec3(clamp(1.-log2(1.+.18/max(gl_FragCoord.w,1e-4))*.14,0.,1.));if(A==10)return vec3(.5,.5,0.);return idColor(pid);}
`;

const SURFACE = `uniform sampler2DShadow uLocSm;uniform sampler2D uCcNormMap;uniform mat4 LLM[6];uniform vec4 uSpec;
float g4_fCr=-1.,g4_fSp=-1.,g4_fSs=-1.,g4_fShR=.5,g4_fCcIor=-1.,g4_fTh=-1.,g4_pomSh=1.;vec3 g4_fShC=vec3(0.),g4_fCcN=vec3(0.);bool g4_fShOn=false,g4_fCcNOn=false;
vec2 muvCc(bool tc){vec2 p=(tc?uv1:uv0)*M[20].zw,r=M[22].zw;return vec2(p.x*r.x+p.y*r.y,p.y*r.x-p.x*r.y)+M[18].zw;}
float locShadow(vec3 G,vec3 lp){if(LC.z<.5||rs<.5)return 1.;int fi=0;
if(LC.z>1.5){vec3 d=wp-lp,a=abs(d);if(a.x>=a.y&&a.x>=a.z)fi=d.x>=0.?0:1;else if(a.y>=a.x&&a.y>=a.z)fi=d.y>=0.?2:3;else fi=d.z>=0.?4:5;}
mat4 lm=fi==0?LLM[0]:fi==1?LLM[1]:fi==2?LLM[2]:fi==3?LLM[3]:fi==4?LLM[4]:LLM[5];
vec4 c=lm*vec4(wp+G*.035,1.);if(c.w<=1e-4)return 1.;vec3 s=(c.xyz/c.w)*.5+.5;
if(s.x<=.003||s.x>=.997||s.y<=.003||s.y>=.997||s.z<=0.||s.z>=1.)return 1.;
float rd=clamp(s.z-.0018,0.,1.),o=LC.w*1.25;
vec2 sc=LC.z>1.5?vec2(1./3.,.5):vec2(1.),tl=LC.z>1.5?vec2(float(fi%3)/3.,float(fi/3)*.5):vec2(0.);
vec2 u0=tl+clamp(s.xy,vec2(.004),vec2(.996))*sc,ox=vec2(o*sc.x,0.),oy=vec2(0.,o*sc.y);
return .25*(texture(uLocSm,vec3(u0-ox-oy,rd))+texture(uLocSm,vec3(u0+ox-oy,rd))+texture(uLocSm,vec3(u0-ox+oy,rd))+texture(uLocSm,vec3(u0+ox+oy,rd)));}
mat3 frame(vec3 N,vec3 dx,vec3 dy,vec2 ux,vec2 uy){vec3 q=cross(dy,N),p=cross(N,dx),T=q*ux.x+p*uy.x,B=-(q*ux.y+p*uy.y);float t2=dot(T,T),b2=dot(B,B);return mat3(t2>1e-30?T*inversesqrt(t2):vec3(0.),b2>1e-30?B*inversesqrt(b2):vec3(0.),N);}
vec2 envB(float r,float nv){vec4 q=r*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04);float a=min(q.x*q.x,exp2(-9.28*nv))*q.x+q.y;return vec2(-1.04*a+q.z,1.04*a+q.w);}
vec2 ggxAB(float r,float nv){float a=r*r,x=1.-nv,c=x*x,e=clamp(1./(1.+a*a*(.171*nv+1.81*nv*nv)+a*(2.14*nv*x+.128*x)),.15,1.),b=min((c*c*x)/(1.+35.*a*r*c),e);return vec2(e-b,b);}
vec3 fS90(float c,vec3 F,float f90){float x=clamp(1.-c,0.,1.),x2=x*x;return F+(vec3(f90)-F)*(x2*x2*x);}
vec3 ggxE(vec3 F0,float r,float nv){vec2 ab=ggxAB(r,nv);return clamp((F0*ab.x+ab.y)*(1.+F0*(1./max(ab.x+ab.y,.05)-1.)),vec3(0.),vec3(.999));}
vec3 ggxE90(vec3 F0,float f90,float r,float nv){vec2 ab=ggxAB(r,nv);return clamp((F0*ab.x+f90*ab.y)*(1.+F0*(1./max(ab.x+ab.y,.05)-1.)),vec3(0.),vec3(.999));}
float ggxE1(float f0,float r,float nv){vec2 ab=ggxAB(r,nv);return clamp((f0*ab.x+ab.y)*(1.+f0*(1./max(ab.x+ab.y,.05)-1.)),0.,.999);}
vec3 mirror(vec3 R,float r,float k){if(STUDIO)return r<.72?mix(studio(R,r<.36),vec3(.16,.18,.22),clamp(k,0.,1.)):vec3(.16,.18,.22);
vec3 e=mix(E[11].rgb,E[8].rgb,clamp(R.y*.4,0.,1.));return r<.72?mix(fastEnv(R,r<.36),e,clamp(k,0.,1.)):e;}
float lobe(mat3 F,vec3 V,vec3 L,vec3 H,float a,float an,float nv,float nl,float nh){if(abs(an)<=.02)return D(nh,a)*Vs(nv,nl,a);vec3 v=V*F,l=L*F,h=H*F;v.z=max(v.z,1e-4);float x=clamp(a*(1.+an),.003,1.),y=clamp(a*(1.-an),.003,1.);return Da(h,x,y)*Va(v,l,x,y);}
vec3 brdf(mat3 F,vec3 N,vec3 Nc,vec3 V,vec3 L,vec3 al,float mt,float rg,float a,float an,float cc,float cr,float ccF0,float ss,vec3 F0,float f90,float nv,float nvC,vec3 mc,vec3 Ev,vec3 Eavg,float cEv,float cEavg,float cMs,vec3 shC,float shR,float shM,float irK,vec3 irF){
float nl=dot(N,L),nlC=dot(Nc,L);vec3 r=vec3(0.);
if(nl>0.||(cc>.005&&nlC>0.)){vec3 H=normalize(V+L);float vh=max(dot(V,H),0.);vec3 y=vec3(0.);
if(nl>0.){float nh=max(dot(N,H),0.);vec3 f=fS90(vh,F0,f90);if(irK>.001)f=mix(f,irF,irK);
vec3 dw=(1.-Ev)*(1.-ggxE90(F0,f90,rg,nl))/max(1.-Eavg,vec3(1e-3));
y=((A==9?vec3(0.):dw*(1.-mt)*al/PI)+(A==8?vec3(0.):f*mc*lobe(F,V,L,H,a,an,nv,nl,nh)))*nl;
if(shM>.001)y=y*(1.-shM*max(eSh(nv,shR),eSh(nl,shR)))+(A==8?vec3(0.):shC*dCh(shR,nh)*vSh(nv,nl)*nl);}
if(cc>.005){float keep=M[14].z>.5?1.:1.-cc*cEv,cSp=0.;
if(nlC>0.){float ca=max(cr*cr,4e-4),nhC=max(dot(Nc,H),0.),k=fS(vh,vec3(ccF0)).r*cc;
if(M[14].z<=.5)keep=(1.-cc*cEv)*(1.-cc*ggxE1(ccF0,cr,nlC))/max(1.-cc*cEavg,1e-3);
cSp=A==8?0.:k*D(nhC,ca)*Vs(nvC,nlC,ca)*cMs*nlC;}y=y*keep+vec3(cSp);}r+=y;}
if(ss>.005&&A!=9){if(g4_fTh>=0.){vec3 sigT=dot(M[7].rgb,M[7].rgb)>.001?max(M[7].rgb,vec3(.05)):vec3(.55,2.6,4.2),trT=exp(-sigT*max(g4_fTh*2.5,.05));
r+=al*(ss*(max((nl+.55)/1.55,0.)*.25+trT*(pow(max(dot(V,-L),0.),3.)*.85+max(-nl,0.)*.25))/PI*(1.-mt));}
else r+=al*(ss*(max((nl+.55)/1.55,0.)*.25+pow(max(dot(V,-L),0.),3.)*.65)/PI*(1.-mt));}return r;}
bool hasVertexIrradiance(){return (uint(M[9].z+.5)&256u)!=0u&&at.w< -.5;}
vec3 surface(vec3 G,vec3 N,vec3 al,float rg,float mt,float cc,float ao,vec3 em,vec3 vT,vec3 vB,bool hasVT){
if(M[5].z>.5)return A==9?vec3(0.):A==8?al:al+em;
uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);
vec3 dnx=dFdx(N),dny=dFdy(N);float gAa=clamp(.25*max(dot(dnx,dnx),dot(dny,dny)),0.,.18);
rg=sqrt(clamp(rg*rg+gAa,.0009,.9604));
float an=clamp(M[4].w,-.95,.95),cr0=clamp(g4_fCr>=0.?g4_fCr:M[1].z,.02,.95),cr=sqrt(clamp(cr0*cr0+gAa,.0004,.9025)),ss=g4_fSs>=0.?g4_fSs:M[7].w;
if(ss<=.005&&g4_fTh>=0.&&M[16].w>.005)ss=M[16].w;
float ccIor=clamp(g4_fCcIor>=0.?g4_fCcIor:(M[14].w>=1.?M[14].w:1.5),1.,3.),ccR0=(ccIor-1.)/(ccIor+1.),ccF0=ccR0*ccR0;
vec3 Nc=N;
if(g4_fCcNOn)Nc=g4_fCcN;
else if((tm&128u)!=0u){vec2 cu=muvCc((um&64u)!=0u);vec3 ctn=texture(uCcNormMap,cu).xyz*2.-1.;mat3 ctbn=hasVT?mat3(vT,vB,G):frame(G,dFdx(wp),dFdy(wp),dFdx(cu),dFdy(cu));Nc=normalize(ctbn*vec3(ctn.xy*M[16].z,max(ctn.z,.05)));}
vec3 T=vec3(1.,0.,0.),B=vec3(0.,0.,1.);
vec2 aDir=vec2(cos(M[5].x),sin(M[5].x));
if((tm&32u)!=0u){vec3 am=texture(uAnisoMap,muvS(5,(um&16u)!=0u)).rgb;vec2 ad=am.xy*2.-1.;aDir=vec2(aDir.x*ad.x-aDir.y*ad.y,aDir.y*ad.x+aDir.x*ad.y);an=clamp(an*am.b,-.95,.95);}
if(abs(an)>.02){vec3 t=M[10].w>1.5?cross(abs(N.y)>.95?vec3(1.,0.,0.):vec3(0.,1.,0.),N):M[10].w>.5?wr-N*dot(wr,N):hasVT?vT:frame(G,dFdx(wp),dFdy(wp),dFdx(uv0),dFdy(uv0))[0];
t-=N*dot(t,N);T=dot(t,t)>1e-30?normalize(t):abs(N.x)>.9?vec3(0.,0.,1.):vec3(1.,0.,0.);B=hasVT&&M[10].w<.5?normalize(vB-N*dot(vB,N)):cross(N,T);
vec3 q=T*aDir.x+B*aDir.y;B=cross(N,normalize(q));T=normalize(q);}
mat3 F=mat3(T,B,N);vec3 V=vDir(wp),R=reflect(-V,N),Rc=reflect(-V,Nc);
float ior=max(M[1].w,1.),iF=(ior-1.)/(ior+1.),spF=clamp(uSpec.w,0.,1.),f90=g4_fSp>=0.?1.:mix(spF,1.,mt);
vec3 dF0=g4_fSp>=0.?vec3(clamp(.04*g4_fSp,0.,.99)):min(vec3(iF*iF)*max(uSpec.rgb,vec3(0.)),vec3(1.))*spF,F0=mix(dF0,al,mt);
float nv=max(dot(N,V),1e-4),nvC=max(dot(Nc,V),1e-4),a=max(rg*rg,.0025);
vec2 abV=ggxAB(rg,nv);vec3 mc=1.+F0*(1./max(abV.x+abV.y,.05)-1.),Ev=clamp((F0*abV.x+f90*abV.y)*mc,vec3(0.),vec3(.999)),Eavg=.5*(ggxE90(F0,f90,rg,.45970084)+ggxE90(F0,f90,rg,.88807383));
float cMs=1.,cEv=0.,cEavg=0.;
if(cc>.005){vec2 abC=ggxAB(cr,nvC);cMs=1.+ccF0*(1./max(abC.x+abC.y,.05)-1.);cEv=clamp((ccF0*abC.x+abC.y)*cMs,0.,.999);cEavg=.5*(ggxE1(ccF0,cr,.45970084)+ggxE1(ccF0,cr,.88807383));}
vec3 shC=g4_fShOn?g4_fShC:M[11].rgb;float shR=clamp(g4_fShOn?g4_fShR:M[11].w,.07,1.),shM=max(shC.r,max(shC.g,shC.b));
float irK=M[12].x,irI=M[12].y,irTh=M[12].w;vec3 irF=irK>.001?evalIrid(1.,irI,nv,irTh,F0):F0;
vec3 o=brdf(F,N,Nc,V,SUN,al,mt,rg,a,an,cc,cr,ccF0,ss,F0,f90,nv,nvC,mc,Ev,Eavg,cEv,cEavg,cMs,shC,shR,shM,irK,irF)*(E[2].rgb*(E[1].w*shadow(G)*g4_pomSh*mix(1.,smoothstep(.12,.68,ao),.35*(1.-max(dot(N,SUN),0.)))));
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85),a1=max(clamp(rg*rg+w*.24,.001225,1.),.0025);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);vec3 s=vec3(0.);
if(l>0.&&A!=8){vec3 H=normalize(V+L);float vh=max(dot(V,H),0.),nh=max(dot(N,H),0.);vec3 sf=irK>.001?mix(fS90(vh,F0,f90),irF,irK):fS90(vh,F0,f90);s=sf*mc*(lobe(F,V,L,H,a1,an,nv,l,nh)*l*clamp(a/a1*1.15,.22,1.));}
vec3 sc=((A==9?vec3(0.):(1.-Ev)*(1.-mt)*al/PI*(.18+.82*max(dot(N,b.xyz),0.)))+s);if(shM>.001){float nl0=max(dot(N,b.xyz),0.);vec3 H0=normalize(V+b.xyz);sc=sc*(1.-shM*max(eSh(nv,shR),eSh(nl0,shR)))+(A==8?vec3(0.):shC*dCh(shR,max(dot(N,H0),0.))*vSh(nv,max(nl0,.01))*nl0);}
float cSp=0.;if(cc>.005){if(M[14].z<=.5)sc*=1.-cc*cEv;vec3 rc=dot(b.xyz,Rc)*Rc-b.xyz,Lc=normalize(b.xyz+rc*clamp(w/max(length(rc),1e-4),0.,1.));float lC=dot(Nc,Lc);
if(lC>0.&&A!=8){vec3 Hc=normalize(V+Lc);float c=max(max(cr*cr,4e-4)+w*.16,4e-4);cSp=fS(max(dot(V,Hc),0.),vec3(ccF0)).r*cc*D(max(dot(Nc,Hc),0.),c)*Vs(nvC,lC,c)*cMs*lC*.85;}}
o+=(sc+vec3(cSp))*q.rgb*b.w;}
int nl=int(LC.x+.5),lsI=int(LC.y+.5)-1;
for(int i=0;i<${MAX_LT};i++){if(i>=nl)break;vec4 pR=LT[i*4],cP=LT[i*4+1],dC=LT[i*4+2],sE=LT[i*4+3];if(sE.w<.5)continue;
vec3 L;float atn;if(sE.w>1.5){L=normalize(-dC.xyz);atn=cP.w;}else{vec3 tl=pR.xyz-wp;float d2=dot(tl,tl),rn=max(pR.w,.25);if(d2>=rn*rn)continue;
L=tl/sqrt(max(d2,1e-4));float rr=d2/(rn*rn),wn=clamp(1.-rr*rr,0.,1.);atn=(cP.w*wn*wn)/(d2+max(sE.y*sE.y,.08));
if(dC.w>-1.5)atn*=smoothstep(dC.w,max(sE.x,dC.w+.001),dot(-L,normalize(dC.xyz)));if(atn<=1e-4)continue;if(i==lsI)atn*=locShadow(G,pR.xyz);}
o+=brdf(F,N,Nc,V,L,al,mt,rg,a,an,cc,cr,ccF0,ss,F0,f90,nv,nvC,mc,Ev,Eavg,cEv,cEavg,cMs,shC,shR,shM,irK,irF)*(cP.rgb*atn);}
bool hAct=H[0].w>.5;
vec3 di=hAct?shIrr(N):STUDIO?mix(vec3(.07,.08,.1),vec3(.28,.3,.34),N.y*.5+.5):mix(E[5].rgb*(.28+.35*max(SUN.y,.05)),mix(E[4].rgb*.72,mix(mix(E[10].rgb,E[9].rgb,clamp(dot(N,SUN)*.5+.5,0.,1.)),E[8].rgb,clamp(N.y*.7+.3,0.,1.)),.55),smoothstep(-.35,.85,N.y));
float ap=hAct?1.:max(E[2].w,.05),so=ao>.995?1.:clamp(pow(nv+ao,exp2(-16.*rg-1.))-1.+ao,.05,1.);
vec3 room=vec3(0.);float skyVis=1.;
if(hasVertexIrradiance()){skyVis=clamp(-at.w-1.,0.,1.);room=max(at.xyz,vec3(0.))/(PI*ap);di=di*skyVis+room;}
vec2 eAb=envB(rg,nv);vec3 fE=clamp((F0*eAb.x+f90*eAb.y)*mc,vec3(0.),vec3(1.));if(irK>.001)fE=mix(fE,irF*clamp(1.-.55*rg,.25,1.),irK);
vec3 iblD=max(1.-fE,vec3(0.))*(1.-mt)*al*di*(ap*ao);
vec3 K=R;if(abs(an)>.02){vec3 b=an>0.?B:T;K=reflect(-V,normalize(mix(N,normalize(cross(cross(V,b),b)),abs(an)*.45)));}
vec3 spEnv=hAct?hSmp(K,rg*abs(H[0].z)):mirror(K,rg,rg*rg*1.15);
vec3 ibl=(A==9?vec3(0.):iblD)+(A==8?vec3(0.):(spEnv*skyVis+room)*fE*(ap*so));
if(shM>.001){float ev=eSh(nv,shR);vec3 shEnv=hAct?hSmp(R,max(shR,.5)*abs(H[0].z)):mirror(R,max(shR,.5),.85);ibl=ibl*(1.-shM*ev)+(A==8?vec3(0.):shC*ev*(shEnv*skyVis+room)*(ap*so));}
if(cc>.005){if(M[14].z<=.5)ibl*=1.-cc*cEv;
if(A!=8){vec2 cb=envB(cr,nvC);float soC=ao>.995?1.:clamp(pow(nvC+ao,exp2(-16.*cr-1.))-1.+ao,.05,1.);ibl+=((hAct?hSmp(Rc,cr*abs(H[0].z)):mirror(Rc,cr,cr*cr))*skyVis+room)*((ccF0*cb.x+cb.y)*(1.+ccF0*(1./max(cb.x+cb.y,.05)-1.))*cc*ap*soC);}}
o+=ibl;
return max(A==0?horizon(air(o+em)):o,vec3(0.));}
`;

const FS_PLAIN = `uniform vec4 PT;
#ifdef G4_SCATTER
uniform bool leafLighting;
#endif
void main(){vec3 G0=normalize(wn);float fs=!gl_FrontFacing&&M[5].w>.5?-1.:1.;vec3 G=G0*fs;vec4 t=PT.z>.5&&M[10].x>=.5?texture(bt,gl_PointCoord):tex();float op=clamp(t.a*M[6].z*vc.a,0.,1.);
if(PT.z>.5){float d=length(gl_PointCoord*2.-1.);int sh=int(PT.y+.5);float cov=sh==2?1.:sh==1?pow(clamp(1.-smoothstep(.15,1.,d),0.,1.),2.):sh==3?(1.-smoothstep(.92,1.,d))*smoothstep(.55,.65,d):(1.-smoothstep(.9,1.,d));if(cov<.02)discard;op*=cov;}
if(M[6].w>.001&&op<M[6].w)discard;
scClip(t.a);
#ifdef G4_SCATTER
if(leafLighting&&A==0){
float cosine=dot(G0,SUN);
vec3 indirect=mix(E[4].rgb*.60,E[3].rgb,clamp(.46+G0.y*.44,0.,1.))*E[2].w;
vec3 direct=E[2].rgb*(E[1].w/PI*shadow(G0)*(.115+.84*max(0.,cosine)+.29*max(0.,-cosine)));
vec3 lit=vc.rgb*M[0].rgb*t.rgb*(indirect+direct)+M[2].rgb;
fc=show(horizon(air(lit)),op);return;
}
#endif
uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);vec3 N=G,vT=vec3(1.,0.,0.),vB=vec3(0.,0.,1.);bool hasVT=dot(wt.xyz,wt.xyz)>.25;
if(hasVT){vT=normalize(wt.xyz-G0*dot(wt.xyz,G0))*fs;vB=cross(G0,vT)*(wt.w<0.?-1.:1.);}
if((tm&1u)!=0u){vec2 u=muvS(1,(um&1u)!=0u);vec3 tn=texture(uNormMap,u).xyz*2.-1.;mat3 tbn=hasVT?mat3(vT,vB,G):frame(G,dFdx(wp),dFdy(wp),dFdx(u),dFdy(u));N=normalize(tbn*vec3(tn.xy*M[5].y,max(tn.z,.05)));}
vec3 al=M[0].rgb*t.rgb*vc.rgb;float rg=clamp(M[0].w,.03,.98),mt=M[1].x,cv=clamp(at.y,.05,1.),ew=clamp(at.x*1.65,0.,1.)*M[3].x;
if(hasVertexIrradiance()){cv=1.;ew=0.;}
if((tm&2u)!=0u){vec3 orm=texture(uOrmMap,muvS(2,(um&2u)!=0u)).rgb;rg=clamp(rg*orm.g,.03,.98);mt=clamp(mt*orm.b,0.,1.);}
if(sd>.001)al*=mix(vec3(.86,.92,.84),vec3(1.12,1.06,.94),sd);
if(ew>.002){al=mix(al,M[4].rgb,ew*.72);rg=clamp(rg+M[3].z*ew,.04,.98);}
float ao=clamp(mix(1.,cv,M[3].y),.1,1.);if((tm&4u)!=0u)ao=clamp(ao*mix(1.,texture(uAoMap,muvS(3,(um&4u)!=0u)).r,clamp(M[3].w,0.,1.)),.1,1.);
al*=mix(1.,.45+.55*cv,clamp(M[3].y*.55,0.,.85));
vec3 em=M[2].rgb;if((tm&8u)!=0u)em*=texture(uEmisMap,muvS(4,(um&8u)!=0u)).rgb;else if((tm&16u)!=0u)em=vec3(0.);
fc=A!=0&&A!=8&&A!=9?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,mt,M[1].y,ao,em,vT,vB,hasVT),A==0?op:1.);}`;

const SCATTER_TEST = `float a=M[6].w>.001?tex().a:1.;if(M[6].w>.001&&a*M[6].z<M[6].w)discard;scClip(a);`;
const FS_SHADOW = `void main(){${SCATTER_TEST}}`;
const FS_PICK = `layout(location=0)out uvec4 fc;void main(){${SCATTER_TEST}fc=uvec4(pid);}`;
const VS_SKY = `#version 300 es
out vec2 n;void main(){n=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(n,1.,1.);}`;
const FS_SKY = `in vec2 n;out vec4 fc;uniform int A;uniform vec2 px;uniform mat4 LM,IVP;uniform vec3 ST;
void main(){if(A!=0){fc=vec4(A==6||A==8||A==9?vec3(0.):A==10?vec3(.5,.5,0.):A==7?vec3(.03,.04,.06):A==1?vec3(.151,.172,.205):vec3(.02,.025,.035),1.);return;}
vec4 q=IVP*vec4(n,0.,1.);
vec3 d=E[14].w>.5?cross(E[15].xyz,E[14].xyz):(q.xyz/max(q.w,1e-12));
fc=showSky(H[0].w>1.5?max(hSmp(d,0.),vec3(0.)):sky(d,true),1.);}`;

// Same three anchor modes as SCATTER_WGSL. The distance is always to the
// instance origin. Never interpolate a local position toward a marker.
const SCATTER_INPUT = `layout(location=4)in vec4 i0;layout(location=5)in vec4 i1;layout(location=6)in vec4 i2;layout(location=7)in vec2 ix;
uniform bool scatterCollapse;uniform vec3 scatterOrigin;out float scFade;
vec3 scTint(uint word){
vec3 c=vec3(float((word>>10u)&31u),float((word>>5u)&31u),float(word&31u))/31.;
return mix(pow((c+.055)/1.055,vec3(2.4)),c/12.92,lessThanEqual(c,vec3(.04045)));
}`;
const SCATTER_VERTEX = `
mat3 m=transpose(mat3(i0.xyz,i1.xyz,i2.xyz));vec3 o=vec3(i0.w,i1.w,i2.w);float s=length(m[0]);
float reach=distance(o-scatterOrigin,E[0].xyz);scFade=0.;
if(s==0.||reach<far.z||(far.x>0.&&(far.y<0.?reach>=far.x:reach>far.x+max(far.y*s,.25)))){gl_Position=vec4(2.,2.,2.,1.);return;}
bool detail=scatterCollapse&&aa.w<0.;
float windWeight=aa.z;
if(detail){
float endDistance=-aa.w;
if(aa.x< -32000.){
bool grass=aa.x> -32766.5;
scFade=smoothstep((grass?.69:.48)*endDistance,endDistance,reach);
if(grass&&aa.y>0.)scFade=max(scFade,1.-smoothstep(.69*aa.y,max(.001,aa.y),reach));
if(reach>=endDistance)p=vec3(0.);
if(!grass)windWeight=0.;
}else{
p=mix(p,aa.xyz,smoothstep(.48*endDistance,endDistance,reach));
windWeight=0.;
}
}
uint tWord=ix.y<0.?uint(-ix.y-.5):0u;
float bend=ix.y<0.?float((tWord>>15u)&255u)/255.:ix.y;
wp=sway(m*p+o,max(windWeight,bend*clamp(p.y*.25,0.,1.))*max(M[10].z,.14*bend),far.w,ix.x)-scatterOrigin;`;

const vsShadow = (mode, ubo) => `${head(ubo, false)}uniform mat4 VP;uniform vec4 far;
layout(location=0)in vec3 ap;layout(location=2)in vec2 au;layout(location=3)in vec4 aa;layout(location=9)in vec2 ab;
${mode === 'scatter' ? SCATTER_INPUT
    : mode === 'batch' ? 'layout(location=4)in mat4 iW;'
    : `layout(location=4)in vec4 aj;layout(location=5)in vec4 aw;uniform mat4 W;uniform int joints;uniform sampler2D jt;
mat4 joint(float j){int i=clamp(int(j+.5),0,joints-1),x=(i<<2)&1023,y=i>>8;return mat4(texelFetch(jt,ivec2(x,y),0),texelFetch(jt,ivec2(x+1,y),0),texelFetch(jt,ivec2(x+2,y),0),texelFetch(jt,ivec2(x+3,y),0));}`}
out vec2 uv0,uv1;
vec3 sway(vec3 p,float w,float fq,float seed){if(w<=1e-5)return p;float t=TIME*max(fq,.4)*(.65+.055*E[6].y);vec3 d=vec3(E[6].z,0.,E[6].w),q=vec3(-d.z,0.,d.x);float s=dot(p.xz,d.xz)*.22+seed*TAU,g=sin(t*1.15+s)*.65+sin(t*2.45+s*1.9+p.y*.5)*.35,m=clamp(E[6].y*.11,.15,2.5);
vec3 o=(d*(g+.22)+q*(sin(t*5.7+p.x*2.3+p.z*1.7+seed*13.)*.18))*(w*m);return p+vec3(o.x,-abs(g)*w*.12*m,o.z);}
void main(){vec3 p=ap;uv0=au;uv1=ab;vec3 wp;
${mode === 'scatter' ? SCATTER_VERTEX
    : mode === 'batch' ? `wp=(iW*vec4(p,1.)).xyz;if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,0.);`
    : `if(joints>0){float w=aw.x+aw.y+aw.z+aw.w;if(w>1e-5){mat4 s=(joint(aj.x)*aw.x+joint(aj.y)*aw.y+joint(aj.z)*aw.z+joint(aj.w)*aw.w)/w;p=(s*vec4(p,1.)).xyz;}}
wp=(W*vec4(p,1.)).xyz;if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,float(pid&1023u)/1024.);`}
gl_Position=VP*vec4(wp,1.);}`;

const vs = (mode, water, ubo) => `${head(ubo, false)}uniform mat4 VP;uniform vec4 far;uniform vec4 PT;
layout(location=0)in vec3 ap;layout(location=1)in vec3 an;layout(location=2)in vec2 au;layout(location=3)in vec4 aa;layout(location=8)in vec4 ac;layout(location=9)in vec2 ab;layout(location=10)in vec4 atg;layout(location=11)in vec4 asMk;
${mode === 'scatter' ? SCATTER_INPUT
    : mode === 'batch' ? 'layout(location=4)in mat4 iW;uniform float shaded;'
    : `layout(location=4)in vec4 aj;layout(location=5)in vec4 aw;uniform mat4 W;uniform mat3 NM;uniform int joints;uniform sampler2D jt;uniform float shaded;
mat4 joint(float j){int i=clamp(int(j+.5),0,joints-1),x=(i<<2)&1023,y=i>>8;return mat4(texelFetch(jt,ivec2(x,y),0),texelFetch(jt,ivec2(x+1,y),0),texelFetch(jt,ivec2(x+2,y),0),texelFetch(jt,ivec2(x+3,y),0));}`}
out vec3 wp,wn,wr,lpos,sMk;out vec2 uv0,uv1;out vec4 at,vc,wt;flat out float sd,rs,wSc;
vec3 sway(vec3 p,float w,float fq,float seed){if(w<=1e-5)return p;float t=TIME*max(fq,.4)*(.65+.055*E[6].y);vec3 d=vec3(E[6].z,0.,E[6].w),q=vec3(-d.z,0.,d.x);float s=dot(p.xz,d.xz)*.22+seed*TAU,g=sin(t*1.15+s)*.65+sin(t*2.45+s*1.9+p.y*.5)*.35,m=clamp(E[6].y*.11,.15,2.5);
vec3 o=(d*(g+.22)+q*(sin(t*5.7+p.x*2.3+p.z*1.7+seed*13.)*.18))*(w*m);return p+vec3(o.x,-abs(g)*w*.12*m,o.z);}
void main(){vec3 p=ap,n=an,tg=atg.xyz;at=aa;uv0=au;uv1=ab;gl_PointSize=1.;
${mode === 'scatter' ? SCATTER_VERTEX + `
if(detail)at=vec4(0.,1.,0.,1.);
wn=normalize(m*n);wr=m*(p-n*dot(p,n));vc=ac;sd=max(ix.x,.01);rs=1.;
if(ix.y<0.){vc.rgb*=scTint(tWord);sd=0.;}
wSc=(length(m[0])+length(m[1])+length(m[2]))/3.;vec3 t3=m*tg;wt=vec4(dot(t3,t3)>1e-8?normalize(t3):vec3(0.),atg.w*(dot(m[0],cross(m[1],m[2]))<0.?-1.:1.));`
    : mode === 'batch' ? `wp=(iW*vec4(p,1.)).xyz;mat3 m3=mat3(iW);vec3 c0=cross(m3[1],m3[2]),c1=cross(m3[2],m3[0]),c2=cross(m3[0],m3[1]);float ds=dot(m3[0],c0)<0.?-1.:1.;
wn=normalize((c0*n.x+c1*n.y+c2*n.z)*ds);wr=m3*(p-n*dot(p,n));vc=ac;sd=0.;rs=shaded;wSc=(length(m3[0])+length(m3[1])+length(m3[2]))/3.;
vec3 t3=m3*tg;wt=vec4(dot(t3,t3)>1e-8?normalize(t3):vec3(0.),atg.w*ds);if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,0.);`
    : `float sds=1.;if(joints>0){float w=aw.x+aw.y+aw.z+aw.w;if(w>1e-5){mat4 s=(joint(aj.x)*aw.x+joint(aj.y)*aw.y+joint(aj.z)*aw.z+joint(aj.w)*aw.w)/w;p=(s*vec4(p,1.)).xyz;mat3 s3=mat3(s);vec3 sc0=cross(s3[1],s3[2]),sc1=cross(s3[2],s3[0]),sc2=cross(s3[0],s3[1]);sds=dot(s3[0],sc0)<0.?-1.:1.;vec3 sn=(sc0*n.x+sc1*n.y+sc2*n.z)*sds,ln=s3*n;n=dot(sn,sn)>1e-24?normalize(sn):(dot(ln,ln)>1e-12?normalize(ln):n);tg=s3*tg;}}
mat3 w3=mat3(W);wp=(W*vec4(p,1.)).xyz;wn=normalize(NM*n);wr=w3*(p-n*dot(p,n));vc=ac;sd=0.;rs=shaded;wSc=(length(w3[0])+length(w3[1])+length(w3[2]))/3.;
vec3 t3=w3*tg;t3-=wn*dot(t3,wn);wt=vec4(dot(t3,t3)>1e-8?normalize(t3):vec3(0.),atg.w*sds*(dot(w3[0],cross(w3[1],w3[2]))<0.?-1.:1.));${water && glIoMod ? glIoMod.GL_WATER_VS : 'if(M[10].z>1e-5)wp=sway(wp,aa.z*M[10].z,far.w,float(pid&1023u)/1024.);'}`}
lpos=p;sMk=${mode === 'scatter' ? 'vec3(1.,1.,0.)' : 'asMk.xyz'};gl_Position=VP*vec4(wp,1.);
if(PT.z>.5){float psz=max(PT.x*max(aa.w,0.),1.);gl_PointSize=clamp(PT.z>1.5?psz*PT.w/max(gl_Position.w,.01):psz,1.,256.);}}`;

const FRAGS = { plain: () => TEX + SKY + LIGHT + SURFACE + FS_PLAIN, water: () => TEX + SKY + LIGHT + (glIoMod?.GL_WATER_FS ?? SURFACE + FS_PLAIN), glass: () => TEX + SKY + LIGHT + (glIoMod?.GL_GLASS_FS ?? SURFACE + FS_PLAIN), shadow: () => TEX + FS_SHADOW, pick: () => TEX + FS_PICK };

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

const growBox6 = (b, c, q) => {
  if (c[0] - q < b[0]) b[0] = c[0] - q - 0.5;
  if (c[1] - q < b[1]) b[1] = c[1] - q - 0.5;
  if (c[2] - q < b[2]) b[2] = c[2] - q - 0.5;
  if (c[0] + q > b[3]) b[3] = c[0] + q + 0.5;
  if (c[1] + q > b[4]) b[4] = c[1] + q + 0.5;
  if (c[2] + q > b[5]) b[5] = c[2] + q + 0.5;
};
const growLoHi = (lo, hi, c, q) => {
  if (c[0] - q < lo[0]) lo[0] = c[0] - q - 0.5;
  if (c[1] - q < lo[1]) lo[1] = c[1] - q - 0.5;
  if (c[2] - q < lo[2]) lo[2] = c[2] - q - 0.5;
  if (c[0] + q > hi[0]) hi[0] = c[0] + q + 0.5;
  if (c[1] + q > hi[1]) hi[1] = c[1] + q + 0.5;
  if (c[2] + q > hi[2]) hi[2] = c[2] + q + 0.5;
};

// --- GL state cache helpers (module-level so esbuild mangles them) ---

const freshState = (n = 32) => ({ p: null, v: undefined, c: null, cf: null, ff: null, bl: null, dt: null, dm: null, df: null, u: -1, t: Array(n), tg: Array(n), s: Array(n) });
const resetState = (st) => {
  st.p = null; st.v = undefined; st.c = null; st.cf = null; st.ff = null; st.bl = null; st.dt = null; st.dm = null; st.df = null; st.u = -1;
  st.t.fill(undefined); st.tg.fill(undefined); st.s.fill(undefined);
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
const glTargetFor = (gl, dim) => (dim === '2d-array' ? gl.TEXTURE_2D_ARRAY : dim === '3d' ? gl.TEXTURE_3D : dim === 'cube' ? gl.TEXTURE_CUBE_MAP : gl.TEXTURE_2D);
const bindTex = (gl, st, hasS, u, tex, samp, target = gl.TEXTURE_2D) => {
  if (st.t[u] !== tex || st.tg[u] !== target) {
    if (st.u !== u) { gl.activeTexture(gl.TEXTURE0 + u); st.u = u; }
    gl.bindTexture(target, tex); st.t[u] = tex; st.tg[u] = target;
  }
  if (hasS && samp !== undefined && st.s[u] !== samp) { gl.bindSampler(u, samp); st.s[u] = samp; }
};

export class WebGl2FallbackRenderer extends FallbackRenderer {
  constructor(canvas = null, opts = {}) {
    super('webgl2', canvas?.getContext ? opts : canvas ?? opts);
    this.canvas = canvas?.getContext ? canvas : null;
    this.gl = null;
    this.shadowSize = this.opts.shadows === false ? 0 : this.opts.shadowSize ?? 1024;
    this._anisotropy = normalizeAnisotropy(this.opts.anisotropy);
    this._h = { src: null, opts: {}, seq: 0, ready: Promise.resolve(null), env: null };
    this._b = {
      fr: new Float32Array(24), fb: new Float32Array(108), lb: new Float32Array(4 + MAX_LT * 16),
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
      own: [], planOwn: [], prog: new Map(), mesh: new Map(), tex: [new Map(), new Map()], skin: new Map(), samp: new Map(), groupPick: new Map(),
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
    if (opts && typeof opts === 'object') this._warnOptions(opts);
    if (opts.anisotropy !== undefined) this._anisotropy = normalizeAnisotropy(opts.anisotropy);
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
    await Promise.all([loadGlPrims(), loadGlIo()]);
    if (this._live) this._upload();
    this.initialized = true;
    return this;
  }

  _boot() {
    const gl = this.gl, s = this._s;
    s.maxUnits = Math.max(16, Math.min(32, Number(gl.getParameter?.(gl.MAX_TEXTURE_IMAGE_UNITS)) || 16));
    s.st = freshState(s.maxUnits);
    s.blanks = {};
    s.ubo = typeof gl.UNIFORM_BUFFER === 'number' && typeof gl.getUniformBlockIndex === 'function' && typeof gl.uniformBlockBinding === 'function' && typeof gl.bindBufferBase === 'function';
    const ps = typeof gl.createSampler === 'function' && typeof gl.bindSampler === 'function' ? gl.createSampler() : null;
    if (ps) { gl.deleteSampler?.(ps); s.hasS = true; }
    s.inst = typeof gl.drawElementsInstanced === 'function' && typeof gl.vertexAttribDivisor === 'function';
    s.aniso = gl.getExtension?.('EXT_texture_filter_anisotropic') ?? gl.getExtension?.('WEBKIT_EXT_texture_filter_anisotropic') ?? gl.getExtension?.('MOZ_EXT_texture_filter_anisotropic') ?? null;
    s.hwMaxA = s.aniso?.MAX_TEXTURE_MAX_ANISOTROPY_EXT ? Math.max(1, Number(gl.getParameter?.(s.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) || 1) : 1;
    s.maxA = s.aniso ? Math.min(this._anisotropy, s.hwMaxA) : 1;
    if (!s.aniso && this.opts.anisotropy !== undefined) {
      warnOnce(`WebGL 2: EXT_texture_filter_anisotropic is unavailable; anisotropy: ${this._anisotropy} falls back to 1x filtering.`);
    }
    s.blank = this._mk('Texture');
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, s.blank);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    s.st.u = 0; s.st.t[0] = s.blank; s.st.tg[0] = gl.TEXTURE_2D;
    s.blanks['2d'] = s.blank;
    // 1x1 depth-compare dummy keeps sampler2DShadow units (sm, uLocSm) valid even when shadows are disabled.
    s.dBlank = this._depthTarget(1, 1);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (s.ubo) {
      s.fUbo = this._buf(s.own, gl.UNIFORM_BUFFER, this._b.fb.byteLength, gl.DYNAMIC_DRAW);
      s.lUbo = this._buf(s.own, gl.UNIFORM_BUFFER, this._b.lb.byteLength, gl.DYNAMIC_DRAW);
    }
    gl.vertexAttrib4f(8, 1, 1, 1, 1);
    gl.vertexAttrib4f(10, 0, 0, 0, 0);
    gl.vertexAttrib4f(11, 1, 1, 0, 0);
    this._lightsDirty = true;
  }

  get _live() { return Boolean(this.gl && !this.deviceLost); }
  _mk(kind, owner = this._s.own) { const o = this.gl[`create${kind}`](); owner.push([kind, o]); return o; }
  _free(owner) { if (this._live) for (const [k, o] of owner) this.gl[`delete${k}`]?.(o); owner.length = 0; }

  getAnisotropy() { return this._anisotropy; }
  getSunCascades() { return 1; }
  setSunCascades(count) {
    const req = normalizeSunCascades(count);
    if (req > 2) this._warnOptions({ sunCascades: req });
    return 1;
  }

  setAnisotropy(level) {
    const next = normalizeAnisotropy(level);
    this._anisotropy = next;
    this.opts.anisotropy = next;
    const s = this._s;
    if (!this._live || !s) return next;
    if (!s.aniso) {
      warnOnce(`WebGL 2: EXT_texture_filter_anisotropic is unavailable; anisotropy: ${next} falls back to 1x filtering.`);
      s.maxA = 1;
      return next;
    }
    const nextA = Math.min(next, s.hwMaxA ?? 1);
    if (s.maxA !== nextA) {
      s.maxA = nextA;
      if (s.aniso.TEXTURE_MAX_ANISOTROPY_EXT && s.samp?.size) {
        for (const [k, smp] of s.samp) if (k & 16) this.gl.samplerParameterf?.(smp, s.aniso.TEXTURE_MAX_ANISOTROPY_EXT, s.maxA);
      }
      this.opts.onNeedsFrame?.();
    }
    return next;
  }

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

  _prog(name, mode, graph = null, normalSpace = null, heightUnits = null) {
    const ns = normalSpace ?? (graph?.normalSpace === 'world' ? 'world' : 'tangent');
    const hu = heightUnits ?? (graph?.heightUnits === 'metres' ? 'metres' : 'normalized');
    const sk = mode === 'scatter' && Boolean(this._skyM && this._glSky);
    const s = this._s, key = `${name}:${mode}:${+sk}:${ns}:${hu}:${graph?.hash ?? graph?.glsl ?? ''}`;
    let p = s.prog.get(key);
    if (p !== undefined) return p;
    const gl = this.gl, fields = graph ? extractFieldUniforms(graph) : [], lt = Boolean(graph || name === 'plain');
    if (graph && !glIoMod) return null;
    const extList = graph ? [...new Set([...(graph.textures ? Object.keys(graph.textures) : []), ...(graph.texturesUsed?.map((t) => t.texture) ?? [])])] : [];
    const extSpecs = extList.map((nm) => ({ name: nm, dimension: graph.textures?.[nm]?.dimension ?? graph.texturesUsed?.find((t) => t.texture === nm)?.dimension ?? '2d' }));
    const extBudget = Math.max(4, (s.maxUnits ?? 16) - 12);
    if (extSpecs.length > extBudget) {
      warnOnce(`WebGL 2 field material uses ${extSpecs.length} external textures (${extSpecs.slice(extBudget).map((t) => `"${t.name}"`).join(', ')} exceed the ${extBudget} available external texture units); drawing plain colour instead of aliasing texture unit 0.`);
      s.prog.set(key, null); return null;
    }
    let frag = graph ? TEX + SKY + LIGHT + SURFACE + glIoMod.glFieldFs(graph.glsl, fields, extSpecs, { normalSpace: ns, heightUnits: hu }) : FRAGS[name]?.() ?? SKY + FS_SKY;
    if (sk) frag = this._glSky.glsl(frag);
    const id = this._mk('Program'), sh = [[gl.VERTEX_SHADER, name === 'sky' ? VS_SKY : name === 'shadow' ? vsShadow(mode, s.ubo) : vs(mode, name === 'water', s.ubo)], [gl.FRAGMENT_SHADER, head(s.ubo, lt) + (mode === 'scatter' ? '#define G4_SCATTER\n' : '') + frag]].map(([t, src]) => {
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
    if (extSpecs.length) { p.extTex = extSpecs; for (let i = 0; i < p.extTex.length; i++) if (p.at[p.extTex[i].name]) gl.uniform1i(p.at[p.extTex[i].name], 12 + i); }
    s.prog.set(key, p);
    return p;
  }

  setEnvironment(patch) {
    const prevRot = this.environment.hdriRotation, prevInt = this.environment.hdriIntensity;
    super.setEnvironment(patch);
    if (patch && typeof patch === 'object' && 'hdri' in patch) this.setHDRI(patch.hdri);
    else if (this._h?.env?.extractedSun && !this._authorSetSun && (this.environment.hdriRotation !== prevRot || this.environment.hdriIntensity !== prevInt)) {
      this.environment = applyExtractedHdriSun(this.environment, this._h.env.extractedSun);
    }
  }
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
      if (built?.extractedSun && !this._authorSetSun) {
        this.environment = applyExtractedHdriSun(this.environment, built.extractedSun);
      }
      this._s.st.u = UNITS.uHdriMap; this._s.st.t[UNITS.uHdriMap] = built.tex;
      this.opts.onNeedsFrame?.();
      return built;
    })().catch((e) => { warnOnce(`HDRI load failed on WebGL 2: ${e?.message ?? String(e)}`); return null; }));
  }
  whenHdriReady() { return this._h.ready; }

  _buf(owner, target, data, usage = this.gl.STATIC_DRAW) { const b = this._mk('Buffer', owner); this.gl.bindBuffer(target, b); this.gl.bufferData(target, data, usage); return b; }
  _attr(loc, sz, buf, str = 0, off = 0, type = this.gl.FLOAT, div = 0, norm = false) {
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, sz, type, norm, str, off);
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
    let smU8 = null;
    if (mesh.surfaceMasks?.length) {
      const raw = mesh.surfaceMasks, st = raw.length >= vc * 4 ? 4 : 3, isU8 = raw instanceof Uint8Array || raw instanceof Uint8ClampedArray;
      if (isU8 && st === 4 && raw.length >= vc * 4) smU8 = raw;
      else {
        smU8 = new Uint8Array(vc * 4);
        for (let i = 0; i < vc; i++) {
          const k = i * st;
          smU8[i * 4] = isU8 ? raw[k] : clamp(Math.round(raw[k] * 255), 0, 255);
          smU8[i * 4 + 1] = isU8 ? raw[k + 1] : clamp(Math.round(raw[k + 1] * 255), 0, 255);
          smU8[i * 4 + 2] = isU8 ? raw[k + 2] : clamp(Math.round(raw[k + 2] * 255), 0, 255);
          smU8[i * 4 + 3] = st === 4 ? (isU8 ? raw[k + 3] : clamp(Math.round(raw[k + 3] * 255), 0, 255)) : 255;
        }
      }
    }
    m = {
      id: ++s.uid, own, source: mesh, vc, vertices, count: mesh.indexCount ?? indices.length, targets: mesh.morphTargets ?? [],
      hasCsrSkin: Boolean(mesh.skinOffsets && mesh.skinJointIds && mesh.skinJointWeights),
      hasCsrMorph: Boolean(mesh.morphOffsets && mesh.morphTargetIds && mesh.morphPosDeltas),
      vbo: buf(vertices), ibo: this._buf(own, gl.ELEMENT_ARRAY_BUFFER, indices), joints: buf(mesh.joints, Uint16Array), weights: buf(mesh.joints && weights),
      colors: colInfo ? this._buf(own, gl.ARRAY_BUFFER, colInfo.data) : null, colorSize: colInfo?.stride ?? 0, uvs1: buf(mesh.uvs1), tangents: buf(mesh.tangents),
      surfaceMasks: smU8 ? this._buf(own, gl.ARRAY_BUFFER, smU8) : null, bVao: null, bBuf: null, bOff: -1,
    };
    m.vao = this._vao(own, m, m.vbo);
    s.mesh.set(mesh, m);
    return m;
  }

  updateMeshVertices(ref, patch, opts = null) {
    const ok = glPrimMod ? glPrimMod.streamVertices(this._world, ref, patch, opts) : false;
    if (ok && opts?.cpuSkinned !== undefined && this._s) {
      const flag = Boolean(opts.cpuSkinned), rec = (ref != null && typeof ref !== 'object') ? this._world.records.find(ref) : null;
      const meshSrc = ref && typeof ref === 'object' ? (ref.source ?? ref) : rec?.mesh?.source;
      for (const it of this._s.items) {
        if ((rec && it.rec === rec) || (!rec && meshSrc && it.gm?.source === meshSrc)) it.streamCpuSkinned = flag;
      }
    }
    return ok;
  }
  drawPoints(a, b = null, c = null) { return glPrimMod ? glPrimMod.runFallbackDrawPoints(this, this._world, a, b, c) : null; }
  addSprite(a, b = null) { return glPrimMod ? glPrimMod.runFallbackAddSprite(this, this._world, a, b) : null; }

  _streamMesh(e, start, count, mask) {
    if (this._live && glPrimMod) glPrimMod.runWebGl2StreamMesh(this.gl, this._s, e, start, count, mask, { bindVao, packVerts, buf: (o, t, d) => this._buf(o, t, d), attr: (l, z, b, ty = this.gl.FLOAT, nm = false) => this._attr(l, z, b, 0, 0, ty, 0, nm), place: (it) => this._place(it), morph: (it) => this._morph(it) });
  }

  _vao(owner, m, vbo, inst = null, batch = false, tan = m.tangents) {
    const gl = this.gl, vao = this._mk('VertexArray', owner);
    bindVao(gl, this._s.st, vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
    for (const [l, sz, o] of [[0, 3, 0], [1, 3, 12], [2, 2, 24], [3, 4, 32]]) this._attr(l, sz, vbo, VERTEX_STRIDE_BYTES, o);
    if (m.colors) this._attr(8, m.colorSize, m.colors);
    if (m.uvs1) this._attr(9, 2, m.uvs1);
    if (tan) this._attr(10, 4, tan);
    if (m.surfaceMasks) this._attr(11, 4, m.surfaceMasks, 0, 0, gl.UNSIGNED_BYTE, 0, true);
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
    s.items = []; s.mesh.clear(); s.groupPick.clear();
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
      if (bBox && it.bSlot >= 0) growBox6(bBox, r.center, r.radius);
    };
    s.sceneVer++; s.planDirty = true; s.bValid = false; s.bDirty = true; s.sunCache = null; s.lightsUploaded = false;
    if (this.environment.hdri) this.setHDRI(this.environment.hdri);
    else if (this._h.env && !this._h.src) { this._h.env.destroy?.(); this._h.env = null; }
    this._glSky?.sync(this.gl, s, 2, this._skyM, () => this._mk('Texture'));
  }

  _addObj(r) {
    const gm = this._mesh(r.mesh.source), base = { ...describe(this.scene, r.obj, 0, 0, true), id: r.id, pickId: r.pickId, rec: r, matrix: r.matrix, receiveShadow: r.receiveShadow, own: [], gm, vao: gm.vao, radius: r.mesh.bounds.radius, mode: TOPO[r.topology] ?? 4, skin: (gm.joints || gm.hasCsrSkin) ? r.skin : null, bSlot: -1, lc0: 0, lc1: 0, lc2: 0, tPos: null, inView: true, castVis: true, sliceStart: 0, sliceCount: gm.count };
    const items = glIoMod ? glIoMod.expandGlObjectGroups(this.scene, r, gm, base, this._s.groupPick) : [base];
    r.item = items[0] ?? null;
    for (const it of items) { this._place(it); this._dress(it); this._s.items.push(it); }
    if (r.item?.skin && !this._s.skin.has(r.item.skin)) this._pose(r.item.skin);
    if (r.item && (gm.targets.length || gm.hasCsrMorph || gm.hasCsrSkin)) this._morph(r.item);
    this._s.planDirty = true;
  }

  _addScat(sc, streaming = false) {
    const groups = readScatter(this.scene, { ...sc.obj, records: sc.words }, 0);
    sc.glSingle = null;
    sc.glEmpty = !groups.length;
    for (const g of groups) {
      const item = { ...g, entry: sc.obj, id: sc.id, own: [], gm: this._mesh(sc.mesh.source), radius: sc.mesh.bounds.radius, mode: 4, bSlot: -1, inView: true, castVis: true };
      const single = groups.length === 1 && !g.named;
      const capacity = single ? sc.count : g.instances.length;
      const ranged = item.maxDistance > 0 && capacity >= 64 && item.gm.count * capacity >= 65536;
      const indexed = single && (streaming || ranged);
      const d = scatterData(g.instances, indexed ? capacity : 0);
      item.count = indexed ? g.instances.at(-1).slot + 1 : g.instances.length;
      item.instances = true;
      bindVao(this.gl, this._s.st, null);
      // Stagger the camera thresholds to spread updates across frames.
      if (ranged) item.rangeWindow = { data: d, pad: 2.5 + (item.pickId & 15) / 16, x: Infinity, y: 0, z: 0 };
      item.instanceBuffer = this._buf(item.own, this.gl.ARRAY_BUFFER, ranged ? d.byteLength : d,
        streaming || ranged ? this.gl.DYNAMIC_DRAW : this.gl.STATIC_DRAW);
      if (single && (indexed || item.count === sc.count)) sc.glSingle = item;
      item.vao = this._vao(item.own, item.gm, item.gm.vbo, item.instanceBuffer);
      this._dress(item); this._s.items.push(item);
      this._s.planDirty = true;
    }
  }

  updateScatter(id, data, recordOffset = 0) {
    if (!this._live || !this._world) return false;
    const w = this._world, gl = this.gl;
    const sc = typeof id === 'number' ? w.scatter[id] : w.scatter.find((s) => s.id === id || s.name === id);
    const reject = (why) => { warnOnce(`updateScatter("${id}"): ${why}`); return false; };
    if (!sc) return reject('unknown scatter layer.');
    if (!(data instanceof ArrayBuffer || ArrayBuffer.isView(data))) return reject('expected packed ArrayBuffer or TypedArray.');
    const off = Math.max(0, recordOffset | 0), count = Math.floor(data.byteLength / 32);
    if (!count || off + count > sc.count) return reject(`sub-range [${off}, ${off + count}) out of bounds for count ${sc.count}.`);
    const bytes = new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, count * 32);
    const groups = readScatter(this.scene, { ...sc.obj, records: bytes }, 0);
    new Uint8Array(sc.words.buffer).set(bytes, off * 32);
    const f = new Float32Array(sc.words.buffer);
    for (let k = off * 8; k < (off + count) * 8; k += 8) {
      sc.size = Math.max(sc.size, Math.abs(f[k + 3]));
      for (let c = 0; c < 3; c++) {
        sc.low[c] = Math.min(sc.low[c], f[k + c]);
        sc.high[c] = Math.max(sc.high[c], f[k + c]);
      }
    }
    const item = sc.glSingle;
    if (item && groups.every((g) => !g.named)) {
      const patch = scatterData(groups[0]?.instances ?? [], count);
      if (item.rangeWindow) {
        item.rangeWindow.data.set(patch, off * 14);
        item.rangeWindow.x = Infinity;
      } else {
        gl.bindBuffer(gl.ARRAY_BUFFER, item.instanceBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, off * 56, patch);
        item.count = Math.max(item.count, off + count);
        while (item.count && !f[item.count * 8 - 5]) item.count--;
      }
    } else if (!sc.glEmpty || groups.length) {
      // A change of material can split or merge draws. Rebuild only
      // this layer, including the first activation of an empty pool.
      const drop = !sc.glEmpty;
      this._s.items = this._s.items.filter((i) => !i.instances || i.entry !== sc.obj || this._free(i.own));
      this._addScat(sc, true);
      if (drop) this._dropUnused();
      this._s.planDirty = true;
    }
    if (sc.castShadow) { w.boundsDirty = true; w.shadowVersion++; }
    return true;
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
    if (item.siblings) for (let i = 1; i < item.siblings.length; i++) Object.assign(item.siblings[i], { normals: item.normals, mirrored: item.mirrored, lc0: item.lc0, lc1: item.lc1, lc2: item.lc2 });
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
        else growLoHi(box.lo, box.hi, r.center, r.radius);
      }
    }
    return true;
  }

  /** Flat-slab WebGL 2 batch position fast path delegated to lazy `viewer-io.mjs` (0 B in eager WebGL 2 boot). */
  updatePositions(ids, xyz) { return glIoMod ? glIoMod.updateGlPositions(this, ids, xyz, growBox6, growLoHi) : 0; }

  setVisible(ref, visible) {
    const ok = super.setVisible(ref, visible);
    if (ok) this._s.planDirty = true;
    return ok;
  }
  setRenderOrder(ref, o) { const ok = super.setRenderOrder(ref, o); if (ok) this._s.planDirty = true; return ok; }
  setLayerMask(ref, m) { const ok = super.setLayerMask(ref, m); if (ok) this._s.planDirty = true; return ok; }
  setCameraLayerMask(m) { return (this._camMask = m == null ? 1 : (m >>> 0)); }
  getCameraLayerMask() { return this._camMask ?? 1; }
  setSelection(ids, opts = null) { this._sel = ids?.length ? new Set(ids) : null; this._selOpts = opts; return true; }
  updateTexture(target, slot) { return this._live && glIoMod ? glIoMod.updateGlTexture(this.gl, this._s, target, slot, (m, p) => this._redress(m, p)) : false; }
  setMaterialTextures(ref, viewsMap) {
    if (!this._live || !viewsMap || typeof viewsMap !== 'object') return false;
    let hit = false;
    for (const it of this._s.items) {
      if (it.id !== String(ref) && it.rec?.id !== String(ref) && it.raw?.id !== String(ref) && it.raw?.name !== String(ref)) continue;
      it.extMaps ??= {};
      for (const [nm, b] of Object.entries(viewsMap)) {
        const dim = b?.dimension ?? it.graph?.textures?.[nm]?.dimension ?? it.graph?.texturesUsed?.find((t) => t.texture === nm)?.dimension ?? '2d';
        it.extMaps[nm] = b ? this._extTex(it, nm, b.source ?? b, dim) : null;
      }
      hit = true;
    }
    return hit;
  }

  _blankFor(dim) {
    const gl = this.gl, s = this._s, d = dim || '2d';
    if (s.blanks?.[d]) return s.blanks[d];
    const target = glTargetFor(gl, d), tex = this._mk('Texture'), px = new Uint8Array([255, 255, 255, 255]);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(target, tex); s.st.u = 0; s.st.t[0] = tex; s.st.tg[0] = target;
    if (d === 'cube') {
      for (let f = 0; f < 6; f++) gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    } else if (d === '2d-array' || d === '3d') {
      gl.texImage3D?.(target, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    }
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (d === '3d') gl.texParameteri(target, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    return ((s.blanks ??= {})[d] = tex);
  }

  _extTex(item, nm, spec, dim = '2d') {
    if (!spec) return null;
    const src = (spec.rgba || spec.data || spec.faces) ? spec : (spec.source ?? spec);
    const raw = src?.rgba ?? src?.data;
    const isF = raw instanceof Float32Array;
    if (dim === '2d' && !isF) {
      if (raw && ArrayBuffer.isView(raw)) {
        const w = (src.width ?? 0) | 0, h = (src.height ?? 0) | 0, need = w * h * 4;
        if (!(w > 0 && h > 0) || raw.length < need) {
          warnOnce(`WebGL 2 external texture "${nm}" (${w}x${h} 2d): expected at least ${need} bytes, got ${raw.length}; skipped.`);
          return null;
        }
      }
      return this._tex(item, nm, spec);
    }
    const gl = this.gl, s = this._s, target = glTargetFor(gl, dim);
    const w = (src?.width ?? 0) | 0, h = (src?.height ?? 0) | 0;
    if (!(w > 0 && h > 0)) {
      warnOnce(`WebGL 2 external texture "${nm}" (${dim}): invalid dimensions ${w}x${h}; skipped.`);
      return null;
    }
    const bpe = isF ? 4 : 1;
    let depth = 1, faces = null;
    if (dim === '2d') {
      const need = w * h * 4;
      if (!raw || raw.length < need) {
        warnOnce(`WebGL 2 external texture "${nm}" (${w}x${h} 2d): expected at least ${need * bpe} bytes (${need} values), got ${(raw?.length ?? 0) * bpe}; skipped.`);
        return null;
      }
    } else if (dim === 'cube') {
      faces = Array.isArray(src.faces) ? src.faces : null;
      const faceStride = w * h * 4;
      if (faces) {
        if (faces.length < 6) {
          warnOnce(`WebGL 2 external texture "${nm}" (${w}x${h} cube): expected 6 faces, got ${faces.length}; skipped.`);
          return null;
        }
        for (let f = 0; f < 6; f++) {
          const fd = faces[f]?.rgba ?? faces[f]?.data ?? faces[f];
          if (!fd || (ArrayBuffer.isView(fd) && fd.length < faceStride)) {
            warnOnce(`WebGL 2 external texture "${nm}" (${w}x${h} cube face ${f}): expected at least ${faceStride * bpe} bytes, got ${(fd?.length ?? 0) * bpe}; skipped.`);
            return null;
          }
        }
      } else {
        const need = faceStride * 6;
        if (!raw || raw.length < need) {
          warnOnce(`WebGL 2 external texture "${nm}" (${w}x${h} cube): expected at least ${need * bpe} bytes, got ${(raw?.length ?? 0) * bpe}; skipped.`);
          return null;
        }
      }
    } else {
      depth = Math.max(1, (src.depth ?? src.layers ?? src.depthOrArrayLayers ?? (raw ? Math.floor(raw.length / (w * h * 4)) : 1)) | 0);
      const need = w * h * depth * 4;
      if (!raw || raw.length < need) {
        warnOnce(`WebGL 2 external texture "${nm}" (${w}x${h}x${depth} ${dim}): expected at least ${need * bpe} bytes, got ${(raw?.length ?? 0) * bpe}; skipped.`);
        return null;
      }
    }
    const fmt = isF ? gl.RGBA32F : (src.srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8);
    const type = isF ? gl.FLOAT : gl.UNSIGNED_BYTE;
    const img = { own: [], ready: false, dim, target, isF };
    img.tex = this._mk('Texture', img.own);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(target, img.tex); s.st.u = 0; s.st.t[0] = img.tex; s.st.tg[0] = target;
    if (dim === '2d') {
      gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, gl.RGBA, type, raw);
    } else if (dim === 'cube') {
      const faceStride = w * h * 4;
      for (let f = 0; f < 6; f++) {
        const fd = faces ? (faces[f]?.rgba ?? faces[f]?.data ?? faces[f]) : (raw?.subarray ? raw.subarray(f * faceStride, (f + 1) * faceStride) : null);
        if (fd && ArrayBuffer.isView(fd)) gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, fmt, w, h, 0, gl.RGBA, type, fd);
        else if (fd) gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, fmt, gl.RGBA, type, fd);
      }
    } else {
      gl.texImage3D?.(target, 0, fmt, w, h, depth, 0, gl.RGBA, type, raw);
    }
    const mipOk = !isF && (w > 1 || h > 1) && typeof gl.generateMipmap === 'function';
    if (mipOk) gl.generateMipmap(target);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, isF ? gl.NEAREST : (mipOk ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR));
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, isF ? gl.NEAREST : gl.LINEAR);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (dim === '3d') gl.texParameteri(target, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    img.ready = true;
    s.tex[0].set(`ext:${dim}:${++s.uid}`, img);
    return img;
  }

  _dress(item) {
    const { raw, material, layer } = describe(this.scene, item.matEntry ?? item.entry, item.index, item.named, true);
    Object.assign(item, { raw, material, layer });
    if (item.groupPickInfo) item.groupPickInfo.layer = layer;
    item.maps = SLOTS.map((slot) => this._tex(item, slot));
    item.image = item.maps[0];
    item.graph = item.material.fieldGraph?.glsl ? item.material.fieldGraph : null;
    item.extMaps = item.graph?.textures
      ? Object.fromEntries(Object.entries(item.graph.textures).map(([nm, sp]) => [nm, this._extTex(item, nm, sp.source ?? sp, sp.dimension ?? '2d')]))
      : null;
    item.look = null;
    this._s.planDirty = true;
  }

  _tex(item, slot, customSrc = null) {
    const src = openTexture(this.backend, this.scene, customSrc ? { id: item.id, material: { [slot]: customSrc } } : item, this._errors, slot);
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
      if (px !== src.rgba) img.px = px;
      for (const o of s.items) if (o.maps?.includes(img)) o.look = null;
    };
    const ready = src.rgba ?? src.bitmap;
    if (ready) upload(ready);
    else s.load.push(src.load().then(upload).then(() => { if (this._live) this.opts.onNeedsFrame?.(); }).catch((e) => src.fail(e?.message ?? String(e))));
    return img;
  }
  whenTexturesReady() { return Promise.all(this._s.load.splice(0)).then(() => {}); }

  _pose(skin, range = null) { if (skin.source !== this._world.restSkin && glIoMod) glIoMod.uploadGlPose(this.gl, this._s, skin, UNITS.jt, (k, o) => this._mk(k, o), range); }
  _morph(item) { if (glIoMod) glIoMod.applyGlMorph(this.gl, this._s, item, VERTEX_STRIDE_FLOATS, bindVao, (o, t, d) => this._buf(o, t, d), (o, g, b, tb) => this._vao(o, g, b, null, false, tb), this._world.restSkin, this.scene.skins); }

  _changed(what, x, patch) {
    if (!this._live) return;
    const s = this._s;
    if (what === 'scene') { if (this._h.env && !this.environment.hdri) { this._h.env.destroy?.(); this._h.env = this._h.src = null; } this._upload(); }
    else if (what === 'moved') { if (x.item) this._place(x.item); }
    else if (what === 'morphed') { if (x.item) this._morph(x.item); }
    else if (what === 'posed') { this._pose(x); for (const it of s.items) if (!it.groupSibling && it.gm.hasCsrSkin && (it.skin === x || it.skin?.source === x.source)) this._morph(it); }
    else if (what === 'dressed') { this._redress(x, patch); s.planDirty = true; }
    else if (what === 'sky') { this._glSky?.sync(this.gl, s, 2, this._skyM, () => this._mk('Texture')); }
    else if (what === 'rescattered') { s.items = s.items.filter((i) => !i.instances || this._free(i.own)); for (const sc of this._world.scatter) this._addScat(sc); this._dropUnused(); s.planDirty = true; }
    else if (what === 'closeGeometry') { this._free(s.mesh.get(x.source)?.own ?? []); s.mesh.delete(x.source); s.planDirty = true; }
    else if (what !== 'reworn') {
      if (what !== 'added') s.items = s.items.filter((i) => i.rec !== x || (i.groupPickInfo && s.groupPick.delete(i.pickId), this._free(i.own)));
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
    for (const it of s.items) if (it.raw === m.source || (it.named ? this.scene.materials[it.named] : wornMaterial(this.scene, it.matEntry ?? it.entry)) === m.source) this._dress(it);
    this._dropUnused();
  }

  _dropUnused() {
    const s = this._s, imgs = new Set(s.items.flatMap((i) => [...(i.maps ?? []), ...(i.extMaps ? Object.values(i.extMaps) : [])])), skins = new Set(this._world.skins.values());
    for (const map of s.tex) for (const [k, img] of map) if (!imgs.has(img)) { this._free(img.own); map.delete(k); }
    for (const [sk, { own }] of s.skin) if (!skins.has(sk)) { this._free(own); s.skin.delete(sk); }
  }

  _depthTarget(w, h) {
    const gl = this.gl;
    return this._target(w, h, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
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
    if (at.scatterOrigin) gl.uniform3f(at.scatterOrigin, f.rte?.[0] ?? 0, f.rte?.[1] ?? 0, f.rte?.[2] ?? 0);
    if (!p.uf) { if (at.E) gl.uniform4fv(at.E, f.e); if (at.H) gl.uniform4fv(at.H, f.h); if (at.RTE) gl.uniform4fv(at.RTE, f.r); }
    if (!p.ul) { if (at.LC) gl.uniform4fv(at.LC, f.lc); if (at.LT) gl.uniform4fv(at.LT, f.lt); }
    if (at.LLM && f.lsh?.mode) gl.uniformMatrix4fv(at.LLM, false, f.lsh.m);
    if (at.A) gl.uniform1i(at.A, f.aov);
    if (at.LM && f.sun) { gl.uniformMatrix4fv(at.LM, false, f.sun.matrix); gl.uniform3fv(at.ST, f.sun.shift); }
    if (at.px) gl.uniform2f(at.px, 1 / this.width, 1 / this.height);
  }

  _mat(item, p, back) {
    const gl = this.gl, s = this._s, at = p.at, m = item.material, im = item.maps;
    if (!item.look) item.look = glIoMod.packGlMat(m, im ? im.map((x) => (x?.ready ? x : null)) : []);
    gl.uniform4fv(at.M, item.look);
    if (at.uSpec) { const sc = m.specularColor; gl.uniform4f(at.uSpec, sc?.[0] ?? 1, sc?.[1] ?? 1, sc?.[2] ?? 1, m.specularFactor ?? 1); }
    if (at.far) gl.uniform4f(at.far, item.maxDistance ?? 0, item.rangeFromOrigin ? -1 : item.radius, item.minDistance ?? 0, m.windFreq);
    if (at.scatterCollapse) gl.uniform1i(at.scatterCollapse, Number(m.scatterCollapse));
    if (at.leafLighting) gl.uniform1i(at.leafLighting, Number(!!item.entry.leafLighting));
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
    if (p.extTex?.length) {
      for (let i = 0; i < p.extTex.length; i++) {
        const spec = p.extTex[i], dim = spec.dimension || '2d', target = glTargetFor(gl, dim);
        const img = item.extMaps?.[spec.name]?.ready ? item.extMaps[spec.name] : null;
        const useSamp = img && dim === '2d' && !img.isF ? (samp ??= this._samp(m.wrapS, m.wrapT, true)) : null;
        bindTex(gl, s.st, s.hasS, 12 + i, img ? img.tex : this._blankFor(dim), useSamp, target);
      }
    }
    if (at.uHdriMap) bindTex(gl, s.st, s.hasS, UNITS.uHdriMap, this._h.env?.tex ?? s.blank, this._h.env && !this._h.env.isRgbe ? this._samp(0, 1, true) : null);
    if (at.uScSkyP) this._glSky?.bind(gl, at, s, 2, this._skyM, item, bindTex, this._samp(1, 1, false));
  }

  _draw(item, name, f, back = false) {
    const gl = this.gl, s = this._s, mode = item.instances ? 'scatter' : false;
    const ns = item.material?.normalSpace === 'world' || item.raw?.normalSpace === 'world' || item.graph?.normalSpace === 'world' ? 'world' : 'tangent';
    const hu = (item.material?.heightUnits ?? item.raw?.heightUnits ?? item.graph?.heightUnits) === 'metres' ? 'metres' : 'normalized';
    const p = (name === 'plain' && item.graph && this._prog('field', mode, item.graph, ns, hu)) || this._prog(name, mode), at = p.at;
    useProg(gl, s.st, p.id); this._setFrame(p, f); this._mat(item, p, back);
    if (at.pid) gl.uniform1ui(at.pid, item.pickId);
    if (at.PT && glPrimMod) glPrimMod.setGlPointUniform(gl, at.PT, item, f, this.height);
    if (!item.instances) {
      const j = !(item.cpuSkinned || item.streamCpuSkinned) && item.skin && s.skin.get(item.skin), isBb = Boolean(item.material.billboard && glPrimMod);
      const wm = isBb && f.cam ? glPrimMod.buildBillboardMatrix(item, f.cam, f.rte, f.vh || this.height, this._b.rm) : rteMat(item, f.rte, this._b.rm);
      gl.uniformMatrix4fv(at.W, false, wm);
      if (at.NM) gl.uniformMatrix3fv(at.NM, false, isBb ? normalMatrix(wm) : item.normals);
      if (at.joints) gl.uniform1i(at.joints, j ? item.skin.joints : 0);
      if (at.shaded) gl.uniform1f(at.shaded, Number(item.receiveShadow));
      if (j) bindTex(gl, s.st, s.hasS, UNITS.jt, j.tex, null);
    }
    setCull(gl, s.st, name === 'glass' || !isTwoSided(item), back ? gl.FRONT : gl.BACK, item.mirrored ? gl.CW : gl.CCW);
    bindVao(gl, s.st, item.vao);
    const ic = item.sliceCount ?? item.gm.count, io = (item.sliceStart || 0) * 4;
    if (item.instances) gl.drawElementsInstanced(item.mode, ic, gl.UNSIGNED_INT, io, item.count);
    else gl.drawElements(item.mode, ic, gl.UNSIGNED_INT, io);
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
      if (!s.inst || it.instances || it.skin || it.morphed || it.graph || it.mode !== 4 || it.entry.renderOrder || it.isGroupSlice) {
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
            if (it.entry.visible === false || (it.entry.layerMask ?? 1) !== 1) allBatchVisible = false;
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
    const ro = (a, b) => (a.entry.renderOrder || 0) - (b.entry.renderOrder || 0);
    singles.sort(ro); overlays.sort(ro);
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
    if (!this._live || !glIoMod) return false;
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
    glIoMod.packGlFrame(this.environment, camera, time, shOn ? sh : 0, rte, B.fb, this._toneMode ?? 0);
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

    const cm = (opts?.layerMask ?? camera.layerMask ?? this._camMask ?? 1) >>> 0;
    const ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0;
    let allBatchesInView = false, totalTris = 0;
    if (plan.batchBox && plan.allBatchVisible && !plan.hasBatchWind && (cm & 1)) {
      const bb = plan.batchBox;
      const cx = (bb[0] + bb[3]) * 0.5, cy = (bb[1] + bb[4]) * 0.5, cz = (bb[2] + bb[5]) * 0.5;
      const rad = 0.5 * Math.hypot(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]);
      if (inFrustumAllInside(B.fr, cx - ox, cy - oy, cz - oz, rad)) {
        allBatchesInView = true;
        totalTris = plan.batchTris;
      }
    }

    const testItem = (it) => {
      if (it.rangeWindow) gatherScatter(gl, s, it, eye);
      const visible = it.entry.visible !== false && (!it.instances || it.count > 0);
      const mask = it.entry.layerMask ?? 1;
      const shadowMask = it.instances ? it.entry.shadowLayerMask ?? mask : mask;
      it.castVis = visible && Boolean(it.castShadow && (shadowMask & cm));
      if (!visible || !(mask & cm)) { it.inView = false; return; }
      if (it.instances || it.layer === 'water' || !it.rec) {
        it.inView = true;
        if (it.mode === 4) totalTris += ((it.sliceCount ?? it.gm.count) / 3) * (it.count ?? 1);
      } else {
        const c = it.rec.center, r = it.rec.radius * (it.skin || it.morphed || it.material.wind > 0 ? 2 : 1) + (it.skin || it.morphed ? 1 : 0);
        if (inFrustum(B.fr, c[0] - ox, c[1] - oy, c[2] - oz, r)) {
          it.inView = true;
          if (it.mode === 4) totalTris += ((it.sliceCount ?? it.gm.count) / 3) * (it.count ?? 1);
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

    const e = B.fb.subarray(0, 64), r = B.fb.subarray(104, 108), lc = B.lb.subarray(0, 4), lt = B.lb.subarray(4, 4 + Math.max(1, nl) * 16);
    setBlend(gl, s.st, false); setDepth(gl, s.st, true, true, gl.LEQUAL);
    if (shOn) {
      const sz = this.shadowSize;
      if (!s.sh) s.sh = this._depthTarget(sz, sz);
      bindTex(gl, s.st, s.hasS, UNITS.sm, null, null);
      gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, s.sh.fbo); gl.viewport(0, 0, sz, sz); gl.clear(gl.DEPTH_BUFFER_BIT);
      this._drawSolidPlan(plan, 'shadow', { vp: sun.matrix, e, h: hv, r, lc, lt, nl, rte }, true, allBatchCastVis, true);
      bindTex(gl, s.st, s.hasS, UNITS.sm, s.sh.tex, null);
      if (B.lsh.mode === 1) {
        if (!s.lsh1) s.lsh1 = this._depthTarget(512, 512);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, null, null);
        gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, s.lsh1.fbo); gl.viewport(0, 0, 512, 512); gl.clear(gl.DEPTH_BUFFER_BIT);
        this._drawSolidPlan(plan, 'shadow', { vp: B.lsh.m.subarray(0, 16), e, h: hv, r, lc, lt, nl, rte }, true, allBatchCastVis, true);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, s.lsh1.tex, null);
      } else if (B.lsh.mode === 2) {
        if (!s.lsh6) s.lsh6 = this._depthTarget(768, 512);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, null, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, s.lsh6.fbo); gl.enable(gl.SCISSOR_TEST);
        for (let fi = 0; fi < 6; fi++) {
          const tx = (fi % 3) * 256, ty = (fi / 3 | 0) * 256;
          gl.viewport(tx, ty, 256, 256); gl.scissor(tx, ty, 256, 256); gl.clear(gl.DEPTH_BUFFER_BIT);
          this._drawSolidPlan(plan, 'shadow', { vp: B.lsh.m.subarray(fi * 16, fi * 16 + 16), e, h: hv, r, lc, lt, nl, rte }, true, allBatchCastVis, true);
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
    const f = { vp, e, h: hv, r, lc, lt, nl, aov, sun, rte, lsh: B.lsh, cam: camera, vh };
    this._drawSolidPlan(plan, 'plain', f, aov !== AOV_MODES.pickId, allBatchesInView, false);
    this._sky(f, camera, vw / vh);
    if (plan.waters.length) {
      setDepth(gl, s.st, true, true, gl.LEQUAL);
      for (let i = 0; i < plan.waters.length; i++) if (plan.waters[i].inView) this._draw(plan.waters[i], 'water', f);
    }
    const applyBlend = (it) => (glPrimMod ? glPrimMod.applyGlBlend(gl, it.material.blending) : gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA));
    if (plan.glasses.length || plan.wboits.length) {
      const away = (it) => (it.matrix ? (it.matrix[12] - eye[0]) ** 2 + (it.matrix[13] - eye[1]) ** 2 + (it.matrix[14] - eye[2]) ** 2 : 0);
      const ro = (a, b) => (a.entry.renderOrder || 0) - (b.entry.renderOrder || 0) || away(b) - away(a);
      setDepth(gl, s.st, true, false, gl.LEQUAL);
      if (plan.glasses.length) {
        const glass = plan.glasses.filter((i) => i.inView).sort(ro);
        if (glass.length && aov === 0) this._copyBg();
        for (const it of glass) { if (aov === 0) this._draw(it, 'glass', f, true); this._draw(it, 'glass', f); }
      }
      if (plan.wboits.length) {
        const wboit = plan.wboits.filter((i) => i.inView).sort(ro);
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

  _copyBg() { glIoMod?.copyGlBg(this.gl, this._s, this.width, this.height, UNITS.bg, (o) => this._free(o), (k, o) => this._mk(k, o)); }

  getTelemetry() { return Object.defineProperty(super.getTelemetry(), 'culledInstances', { value: this._b.culled, enumerable: false }); }

  async pickAt(x, y, rawCamera = this._camera, opts = null) {
    const [px, py] = this._pixel(x, y), blocked = this._blocked();
    if (blocked || !glIoMod) return this._miss(px, py, blocked || 'not-ready');
    const gl = this.gl, s = this._s, B = this._b, cm = (opts?.layerMask ?? rawCamera?.layerMask ?? this._camMask ?? 1) >>> 0;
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
    glIoMod.packGlFrame(this.environment, camera, this._time ?? 0, 0, rte, B.fb);
    if (s.ubo) { gl.bindBuffer(gl.UNIFORM_BUFFER, s.fUbo); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, B.fb); gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, s.fUbo); }
    const f = { vp, e: B.fb.subarray(0, 64), h: B.fb.subarray(64, 104), r: B.fb.subarray(104, 108), lc: B.lb.subarray(0, 4), lt: B.lb.subarray(4, 20), nl: 0, rte, cam: camera, vh: this.height }, out = new Uint32Array(4);
    for (const it of s.items) if (it.entry.visible !== false && ((it.entry.layerMask ?? 1) & cm)) {
      if (it.rangeWindow) gatherScatter(gl, s, it, eye);
      if (!it.instances || it.count) this._draw(it, 'pick', f);
    }
    gl.readPixels(0, 0, 1, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); bindVao(gl, s.st, null);
    return out[0] ? this._hit(px, py, out[0], s.groupPick.get(out[0]) ?? this._world.picked(out[0])) : this._miss(px, py);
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
