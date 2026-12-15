// @gelatin/engine/viewer/webgl2: WebGL 2 parity renderer (normal/ORM/AO/emissive maps, 64 forward lights, lazy L2 SH + HDRI IBL,
// auto-instancing, UBOs & WebGLSampler pool, CPU frustum culling, GL state cache, Float64 RTE, multi-view, ortho, O(1) glass AgX).
import { AOV_MODES, clamp, ENV_MODES, mat4, normalizeLight, VERTEX_STRIDE_BYTES, VERTEX_STRIDE_FLOATS, warnOnce, wornMaterial } from '../core/index.mjs';
import { writePose } from '../gpu/live-scene.mjs';
import { extractFieldUniforms, packUniforms } from '../gpu/field-uniforms.mjs';
import { OCEAN_WAVES } from '../gpu/ocean.mjs';
import { shadowSphere, sunAreas, sunMatrix } from '../gpu/sun-shadow.mjs';
import { describe, FallbackRenderer, indicesOf, isMirrored, isSolid, isTwoSided, normalMatrix, openTexture, readScatter } from './fallback.mjs';

const glf = (n) => (Number.isInteger(n) ? `${n}.` : String(n));
const MAX_LT = 64, RTE_D = 256;
const SLOTS = ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture'];
const SNAMES = ['bt', 'uNormMap', 'uOrmMap', 'uAoMap', 'uEmisMap'];
const UNITS = { bt: 0, sm: 1, jt: 2, bg: 3, uNormMap: 4, uOrmMap: 5, uAoMap: 6, uEmisMap: 7, uHdriMap: 8, uLocSm: 9 };
const POINT_FACES = [
  [[1, 0, 0], [0, -1, 0]], [[-1, 0, 0], [0, -1, 0]],
  [[0, 1, 0], [0, 0, 1]], [[0, -1, 0], [0, 0, -1]],
  [[0, 0, 1], [0, -1, 0]], [[0, 0, -1], [0, -1, 0]],
];
const SUNITS = [0, 4, 5, 6, 7];
const TOPO = { 'point-list': 0, 'line-list': 1, 'line-strip': 3 };

const head = (ubo, lt) => `#version 300 es
precision highp float;precision highp int;precision highp sampler2DShadow;
${ubo ? `layout(std140) uniform FrameBlock{vec4 E[16];vec4 H[10];};${lt ? `layout(std140) uniform LightBlock{vec4 LC;vec4 LT[${MAX_LT * 4}];};` : ''}`
    : `uniform vec4 E[16],H[10];${lt ? `uniform vec4 LC;uniform vec4 LT[${MAX_LT * 4}];` : ''}`}
uniform vec4 M[11];uniform uint pid;
const float PI=3.14159265,TAU=6.28318531;
#define SUN E[1].xyz
#define TIME E[0].w
#define STUDIO (E[3].w==5.)
`;

const TEX = `uniform sampler2D bt,uNormMap,uOrmMap,uAoMap,uEmisMap;in vec2 uv0,uv1;
vec2 muv(bool s){vec2 p=(s?uv1:uv0)*M[8].zw;return vec2(p.x*M[9].x+p.y*M[9].y,p.y*M[9].x-p.x*M[9].y)+M[8].xy;}
vec4 tex(){return M[10].x<.5?vec4(1.):texture(bt,muv(M[10].y>.5));}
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
`;

const LIGHT = `in vec3 wp,wn,wr;in vec4 at,vc;flat in float sd,rs;out vec4 fc;uniform int A;uniform sampler2DShadow sm;uniform mat4 LM;uniform vec3 ST;
vec3 vDir(vec3 p){return E[14].w>.5?normalize(cross(E[14].xyz,E[15].xyz)):normalize(E[0].xyz-p);}
vec3 air(vec3 c){if(STUDIO||E[4].w<=1e-5)return c;vec3 t=wp-E[0].xyz;float s=length(t);vec3 d=t/max(s,1e-4);float h=exp(-max(wp.y-E[6].x,0.)*max(E[5].w,.002));
return mix(c,sky(vec3(d.x,max(d.y,.005),d.z),false),clamp(1.-exp(-s*E[4].w*(.35+.65*h)),0.,.96));}
vec3 horizon(vec3 c){if(STUDIO||E[4].w<=1e-5)return c;vec3 t=wp-E[0].xyz;float s=length(t),h=smoothstep(min(E[7].y*.32,145.),min(E[7].y*.8,380.),s);return h>1e-4?mix(c,sky(t,false),h):c;}
vec3 fS(float c,vec3 F){return F+(1.-F)*pow(clamp(1.-c,0.,1.),5.);}
float fD(float ci,float ir){float c=clamp(ci,0.,1.),q=ir*ir-1.+c*c;if(q<=0.)return 1.;float g=sqrt(q),a=(g-c)/(g+c),b=(c*(g+c)-1.)/max(c*(g-c)+1.,1e-5);return clamp(.5*a*a*(1.+b*b),0.,1.);}
float D(float nh,float a){float q=a*a,d=nh*nh*(q-1.)+1.;return q/max(PI*d*d,1e-7);}
float Vs(float nv,float nl,float a){float q=a*a;return .5/max(nl*sqrt(nv*nv*(1.-q)+q)+nv*sqrt(nl*nl*(1.-q)+q),1e-5);}
float Da(vec3 h,float x,float y){float a=x*y;vec3 v=vec3(y*h.x,x*h.y,a*h.z);float w=a/max(dot(v,v),1e-7);return a*w*w/PI;}
float Va(vec3 v,vec3 l,float x,float y){return .5/max(l.z*length(vec3(x*v.x,y*v.y,v.z))+v.z*length(vec3(x*l.x,y*l.y,l.z)),1e-5);}
float shadow(vec3 G){if(E[7].w<=.001||rs<.5)return 1.;float k=1.-clamp(dot(G,SUN),0.,1.);vec3 s=(LM*vec4(wp+G*(ST.x*(1.+1.5*k)),1.)).xyz*.5+.5;float e=min(min(s.x,1.-s.x),min(s.y,1.-s.y));if(e<=.004||s.z<=0.||s.z>=1.)return 1.;
s.z-=ST.y*(1.+1.2*k);float v=0.;for(int i=0;i<9;i++)v+=texture(sm,vec3(s.xy+vec2(i%3-1,i/3-1)*ST.z,s.z));return mix(1.,v/9.,smoothstep(.004,.08,e)*E[7].w);}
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
vec3 mirror(vec3 R,float r,float k){vec3 e=STUDIO?vec3(.16,.18,.22):atmo(vec3(R.x*.4,max(R.y*.4+.25,.05),R.z*.4));return r<.72?mix(sky(R,r<.36),e,clamp(k,0.,1.)):e;}
float lobe(mat3 F,vec3 V,vec3 L,vec3 H,float a,float an){vec3 v=V*F,l=L*F,h=H*F;v.z=max(v.z,1e-4);if(abs(an)<=.02)return D(max(h.z,0.),a)*Vs(v.z,l.z,a);float x=clamp(a*(1.+an),.003,1.),y=clamp(a*(1.-an),.003,1.);return Da(h,x,y)*Va(v,l,x,y);}
vec3 brdf(mat3 F,vec3 N,vec3 V,vec3 L,vec3 al,float mt,float a,float an,float cc,float cr,float ss,vec3 F0,float nv,vec3 mc){
float nl=dot(N,L);vec3 r=vec3(0.);
if(nl>0.){vec3 H=normalize(V+L),f=fS(max(dot(V,H),0.),F0),y=((1.-f)*(1.-mt)*al/PI+f*mc*lobe(F,V,L,H,a,an))*nl;
if(cc>.005){float ca=max(cr*cr,.0025),k=fS(max(dot(V,H),0.),vec3(.04)).r*cc;y=y*(1.-k*.5)+k*D(max(dot(N,H),0.),ca)*Vs(nv,nl,ca)*nl;}r+=y;}
if(ss>.005)r+=al*(ss*(max((nl+.55)/1.55,0.)*.25+pow(max(dot(V,-L),0.),3.)*.65)/PI*(1.-mt));return r;}
vec3 surface(vec3 G,vec3 N,vec3 al,float rg,float mt,float cc,float ao,vec3 em){
if(M[5].z>.5)return al+em;
float an=clamp(M[4].w,-.95,.95),cr=clamp(M[1].z,.03,.95),ss=M[7].w;vec3 T=vec3(1.,0.,0.),B=vec3(0.,0.,1.);
if(abs(an)>.02){vec3 t=M[10].w>1.5?cross(abs(N.y)>.95?vec3(1.,0.,0.):vec3(0.,1.,0.),N):M[10].w>.5?wr-N*dot(wr,N):frame(G,dFdx(wp),dFdy(wp),dFdx(uv0),dFdy(uv0))[0];
t-=N*dot(t,N);T=dot(t,t)>1e-30?normalize(t):abs(N.x)>.9?vec3(0.,0.,1.):vec3(1.,0.,0.);B=cross(N,T);float c=cos(M[5].x),s=sin(M[5].x);vec3 q=T*c+B*s;B=-T*s+B*c;T=q;}
mat3 F=mat3(T,B,N);vec3 V=vDir(wp),R=reflect(-V,N),F0=mix(vec3(.04),al,mt);
float nv=max(dot(N,V),1e-4),a=max(rg*rg,.0025),kv=1.-nv,ess=clamp(1.-a*(.285+.3*kv*kv)/(1.+.1*a),.2,1.);vec3 mc=1.+F0*(1./ess-1.);
vec3 o=brdf(F,N,V,SUN,al,mt,a,an,cc,cr,ss,F0,nv,mc)*(E[2].rgb*(E[1].w*shadow(G)*mix(1.,smoothstep(.12,.68,ao),.35*(1.-max(dot(N,SUN),0.)))));
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85),a1=max(clamp(rg*rg+w*.24,.001225,1.),.0025);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);vec3 s=vec3(0.);
if(l>0.){vec3 H=normalize(V+L);float vh=max(dot(V,H),0.);s=fS(vh,F0)*mc*(lobe(F,V,L,H,a1,an)*l*clamp(a/a1*1.15,.22,1.));if(cc>.005){float c=max(cr*cr+w*.16,.004);s+=fS(vh,vec3(.04)).r*cc*D(max(dot(N,H),0.),c)*Vs(nv,l,c)*l*.85;}}
o+=((1.-mt)*al/PI*(.18+.82*max(dot(N,b.xyz),0.))+s)*q.rgb*b.w;}
int nl=int(LC.x+.5),lsI=int(LC.y+.5)-1;
for(int i=0;i<${MAX_LT};i++){if(i>=nl)break;vec4 pR=LT[i*4],cP=LT[i*4+1],dC=LT[i*4+2],sE=LT[i*4+3];if(sE.w<.5)continue;
vec3 L;float atn;if(sE.w>1.5){L=normalize(-dC.xyz);atn=cP.w;}else{vec3 tl=pR.xyz-wp;float d2=dot(tl,tl),rn=max(pR.w,.25);if(d2>=rn*rn)continue;
L=tl/sqrt(max(d2,1e-4));float rr=d2/(rn*rn),wn=clamp(1.-rr*rr,0.,1.);atn=(cP.w*wn*wn)/(d2+max(sE.y*sE.y,.08));
if(dC.w>-1.5)atn*=smoothstep(dC.w,max(sE.x,dC.w+.001),dot(-L,normalize(dC.xyz)));if(atn<=1e-4)continue;if(i==lsI)atn*=locShadow(G,pR.xyz);}
o+=brdf(F,N,V,L,al,mt,a,an,cc,cr,ss,F0,nv,mc)*(cP.rgb*atn);}
bool hAct=H[0].w>.5;
vec3 di=hAct?shIrr(N):STUDIO?mix(vec3(.07,.08,.1),vec3(.28,.3,.34),N.y*.5+.5):mix(E[5].rgb*(.28+.35*max(SUN.y,.05)),mix(E[4].rgb*.72,atmo(vec3(N.x*.5,max(N.y*.7+.3,.08),N.z*.5)),.55),smoothstep(-.35,.85,N.y));
float ap=hAct?1.:max(E[2].w,.05),so=clamp(pow(nv+ao,exp2(-16.*rg-1.))-1.+ao,.05,1.);o+=(1.-fS(nv,F0))*(1.-mt)*al*di*(ap*ao);
vec3 K=R;if(abs(an)>.02){vec3 b=an>0.?B:T;K=reflect(-V,normalize(mix(N,normalize(cross(cross(V,b),b)),abs(an)*.45)));}
o+=(hAct?hSmp(K,rg*abs(H[0].z)):mirror(K,rg,rg*rg*1.15))*envB(F0,rg,nv)*mc*(ap*so);
if(cc>.005)o+=(hAct?hSmp(R,cr*abs(H[0].z)):mirror(R,cr,cr*cr))*envB(vec3(.04),cr,nv)*(cc*ap*so);
return max(horizon(air(o+em)),vec3(0.));}
`;

const FS_PLAIN = `void main(){vec3 G=normalize(wn);if(!gl_FrontFacing&&M[5].w>.5)G=-G;vec4 t=tex();float op=clamp(t.a*M[6].z*vc.a,0.,1.);if(M[6].w>.001&&op<M[6].w)discard;
uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);vec3 N=G;
if((tm&1u)!=0u){vec2 u=muv((um&1u)!=0u);vec3 tn=texture(uNormMap,u).xyz*2.-1.;N=normalize(frame(G,dFdx(wp),dFdy(wp),dFdx(u),dFdy(u))*vec3(tn.xy*M[5].y,max(tn.z,.05)));}
vec3 al=M[0].rgb*t.rgb*vc.rgb;float rg=clamp(M[0].w,.03,.98),mt=M[1].x,cv=clamp(at.y,.05,1.),ew=clamp(at.x*1.65,0.,1.)*M[3].x;
if((tm&2u)!=0u){vec3 orm=texture(uOrmMap,muv((um&2u)!=0u)).rgb;rg=clamp(rg*orm.g,.03,.98);mt=clamp(mt*orm.b,0.,1.);}
if(sd>.001)al*=mix(vec3(.86,.92,.84),vec3(1.12,1.06,.94),sd);
if(ew>.002){al=mix(al,M[4].rgb,ew*.72);rg=clamp(rg+M[3].z*ew,.04,.98);}
float ao=clamp(mix(1.,cv,M[3].y),.1,1.);if((tm&4u)!=0u)ao=clamp(ao*mix(1.,texture(uAoMap,muv((um&4u)!=0u)).r,clamp(M[3].w,0.,1.)),.1,1.);
al*=mix(1.,.45+.55*cv,clamp(M[3].y*.55,0.,.85));
vec3 em=M[2].rgb;if((tm&8u)!=0u)em*=texture(uEmisMap,muv((um&8u)!=0u)).rgb;else if((tm&16u)!=0u)em=vec3(0.);
fc=A!=0?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,mt,M[1].y,ao,em),op);}`;

const FS_FIELD = (source, fields) => `uniform vec4 U[${Math.max(1, fields.length)}];
${source}
void main(){vec3 G=normalize(wn);if(!gl_FrontFacing&&M[5].w>.5)G=-G;
G4MaterialOut o=g4_eval_material(G4FieldInput(wp,G,uv0,TIME,at.x,at.y,at.w,vDir(wp),E[0].xyz)${fields.length ? `,G4FieldUniforms(${fields.map((f, i) => `U[${i}]${{ f32: '.x', bool: '.x>.5', vec2: '.xy', vec3: '.xyz' }[f.type] ?? ''}`).join()})` : ''});
vec3 N=G,dx=dFdx(wp),dy=dFdy(wp),r=cross(dy,G),q=cross(G,dx);float d=dot(dx,r);if(abs(d)>1e-30)N=normalize(G-(dFdx(o.height)*r+dFdy(o.height)*q)/d*(M[5].y*.35));
vec3 al=max(o.color,vec3(0.))*vc.rgb;float rg=clamp(o.roughness,.03,.98),ao=clamp(mix(1.,clamp(at.y,.05,1.),clamp(M[3].y*.45,0.,1.)),.08,1.);
fc=A!=0?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,clamp(o.metallic,0.,1.),clamp(o.clearcoat,0.,1.),ao,max(o.emissive,vec3(0.))*M[2].w),M[6].z*vc.a);}`;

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
vec3 env(vec3 N,vec3 V,float rg,float ir){float nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.),a=max(rg*rg,.002);vec3 R=reflect(-V,N),Hv=normalize(V+SUN),o=envSky(R,rg*abs(H[0].z))*fD(nv,ir)+E[2].rgb*(fD(max(dot(V,Hv),0.),ir)*D(max(dot(N,Hv),0.),a)*Vs(nv,nl,a)*nl*E[1].w);
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);
if(l>0.){vec3 h=normalize(V+L);float c=max(rg*rg+w*.14,.003);o+=q.rgb*(fD(max(dot(V,h),0.),ir)*D(max(dot(N,h),0.),c)*Vs(nv,l,c)*l*b.w*.9);}}return o;}
void main(){vec3 bc=M[0].rgb*tex().rgb*vc.rgb,N=normalize(wn),V=vDir(wp);if(A!=0){fc=vec4(aov(bc,N,M[0].w,at.x,at.y),1.);return;}
float ir=max(M[1].w,1.05),tr=M[6].x,q=M[6].y*max(at.w,.25);vec2 uv=gl_FragCoord.xy*px;
if(back>0){fc=show(undo(texture(bg,uv).rgb)+env(-N,V,clamp(M[0].w,.02,.65),ir)*.28*tr*exp(-M[7].rgb*max(q,.005))*bc,1.);return;}
float rg=clamp(M[0].w,.02,.85),th=max(q,.004),dp=clamp(M[2].w,0.,.18),nv=max(dot(N,V),1e-4),F=fD(nv,ir);
vec2 o=vec2(dot(N,E[14].xyz),dot(N,E[15].xyz))*((ir-1.)*clamp(th*.35+.035,.015,.16)*(1.-nv*.55));
vec3 b=undo(vec3(texture(bg,uv-o*(1.-dp*1.4)).r,texture(bg,uv-o).g,texture(bg,uv-o*(1.+dp*1.4)).b));float ct=sqrt(max(1.-(1.-nv*nv)/(ir*ir),.02));
vec3 c=b*exp(-M[7].rgb*(th/max(ct,.15)))*mix(vec3(1.),bc,.55)*((1.-F)*tr)+bc/PI*(max(dot(N,SUN),0.)*E[2].rgb*E[1].w+max(E[2].w,.15)*.8)*((1.-F)*(1.-tr));
c+=env(N,V,rg,ir)+envSky(reflect(-V,N),rg*abs(H[0].z))*(pow(1.-nv,4.)*(.18+.35*clamp(at.x,0.,1.))*tr)+M[2].rgb;fc=show(max(air(c),vec3(0.)),1.);}`;

const FS_SHADOW = `void main(){if(M[6].w>.001&&tex().a*M[6].z<M[6].w)discard;}`;
const FS_PICK = `layout(location=0)out uvec4 fc;void main(){if(M[6].w>.001&&tex().a*M[6].z<M[6].w)discard;fc=uvec4(pid);}`;
const VS_SKY = `#version 300 es
out vec2 n;void main(){n=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(n,1.,1.);}`;
const FS_SKY = `in vec2 n;out vec4 fc;uniform int A;uniform vec2 px;uniform mat4 LM;uniform vec3 ST;
void main(){if(A!=0){fc=vec4(A==6?vec3(0.):A==7?vec3(.03,.04,.06):A==1?vec3(.151,.172,.205):vec3(.02,.025,.035),1.);return;}
vec3 d=E[14].w>.5?cross(E[15].xyz,E[14].xyz):cross(E[15].xyz,E[14].xyz)+E[14].xyz*(n.x*px.x)+E[15].xyz*(n.y*px.y);
fc=show(H[0].w>1.5?max(hSmp(d,0.),vec3(0.)):sky(d,true),1.);}`;

const vs = (mode, water, ubo) => `${head(ubo, false)}uniform mat4 VP;uniform vec4 far;
layout(location=0)in vec3 ap;layout(location=1)in vec3 an;layout(location=2)in vec2 au;layout(location=3)in vec4 aa;layout(location=8)in vec4 ac;layout(location=9)in vec2 ab;
${mode === 'scatter' ? 'layout(location=4)in vec4 i0;layout(location=5)in vec4 i1;layout(location=6)in vec4 i2;layout(location=7)in vec2 ix;'
    : mode === 'batch' ? 'layout(location=4)in mat4 iW;uniform float shaded;'
    : `layout(location=4)in vec4 aj;layout(location=5)in vec4 aw;uniform mat4 W;uniform mat3 NM;uniform int joints;uniform sampler2D jt;uniform float shaded;
mat4 joint(float j){int x=4*clamp(int(j+.5),0,joints-1);return mat4(texelFetch(jt,ivec2(x,0),0),texelFetch(jt,ivec2(x+1,0),0),texelFetch(jt,ivec2(x+2,0),0),texelFetch(jt,ivec2(x+3,0),0));}`}
out vec3 wp,wn,wr;out vec2 uv0,uv1;out vec4 at,vc;flat out float sd,rs;
vec3 sway(vec3 p,float w,float fq,float seed){if(w<=1e-5)return p;float t=TIME*max(fq,.4)*(.65+.055*E[6].y);vec3 d=vec3(E[6].z,0.,E[6].w),q=vec3(-d.z,0.,d.x);float s=dot(p.xz,d.xz)*.22+seed*TAU,g=sin(t*1.15+s)*.65+sin(t*2.45+s*1.9+p.y*.5)*.35,m=clamp(E[6].y*.11,.15,2.5);
vec3 o=(d*(g+.22)+q*(sin(t*5.7+p.x*2.3+p.z*1.7+seed*13.)*.18))*(w*m);return p+vec3(o.x,-abs(g)*w*.12*m,o.z);}
void main(){vec3 p=ap,n=an;at=aa;uv0=au;uv1=ab;gl_PointSize=1.;
${mode === 'scatter' ? `mat3 m=transpose(mat3(i0.xyz,i1.xyz,i2.xyz));vec3 o=vec3(i0.w,i1.w,i2.w);float s=length(m[0]);wp=m*p+o;wn=normalize(m*n);wr=m*(p-n*dot(p,n));vc=vec4(1.);sd=max(ix.x,.01);rs=1.;
wp=sway(wp,max(aa.z,ix.y*clamp(p.y*.25,0.,1.))*max(M[10].z,.14*ix.y),far.w,ix.x);
if(far.x>0.&&distance(o,E[0].xyz)>far.x+max(far.y*s,.25)){gl_Position=vec4(2.,2.,2.,1.);return;}`
    : mode === 'batch' ? `wp=(iW*vec4(p,1.)).xyz;mat3 m3=mat3(iW);vec3 c0=cross(m3[1],m3[2]),c1=cross(m3[2],m3[0]),c2=cross(m3[0],m3[1]);
wn=normalize((c0*n.x+c1*n.y+c2*n.z)*(dot(m3[0],c0)<0.?-1.:1.));wr=m3*(p-n*dot(p,n));vc=ac;sd=0.;rs=shaded;wp=sway(wp,aa.z*M[10].z,far.w,0.);`
    : `if(joints>0){float w=aw.x+aw.y+aw.z+aw.w;if(w>1e-5){mat4 s=(joint(aj.x)*aw.x+joint(aj.y)*aw.y+joint(aj.z)*aw.z+joint(aj.w)*aw.w)/w;p=(s*vec4(p,1.)).xyz;n=normalize(mat3(s)*n);}}
wp=(W*vec4(p,1.)).xyz;wn=normalize(NM*n);wr=mat3(W)*(p-n*dot(p,n));vc=ac;sd=0.;rs=shaded;${water ? `
float ws=clamp(E[6].y/8.,.15,2.2),a=pow(ws,.85)*(1.-smoothstep(140.,420.,length(wp.xz-E[0].xz))*.72),c=0.;vec3 q=wp,o=vec3(0.);vec2 h=vec2(0.);
const vec3 wa[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(0, 3).map(glf)})`)}),wb[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(3).map(glf)})`)});
for(int i=0;i<6;i++){vec2 d=wa[i].xy;float k=TAU/wb[i].x,e=wa[i].z*a,f=k*dot(d,q.xz)-sqrt(9.81*k)*wb[i].z*(.7+.3*ws)*TIME,s=sin(f),g=cos(f);o+=vec3(wb[i].y*e*d.x*g,e*s,wb[i].y*e*d.y*g);h+=k*e*d*g;c+=max(s,0.)*wb[i].y;}
wp+=o;wn=normalize(vec3(-h.x,1.,-h.y));at.x=c;` : 'wp=sway(wp,aa.z*M[10].z,far.w,float(pid&1023u)/1024.);'}`}
gl_Position=VP*vec4(wp,1.);}`;

const FRAGS = { plain: () => TEX + SKY + LIGHT + SURFACE + FS_PLAIN, water: () => TEX + SKY + LIGHT + FS_WATER, glass: () => TEX + SKY + LIGHT + FS_GLASS, shadow: () => TEX + FS_SHADOW, pick: () => TEX + FS_PICK };

function packFrame(env, cam, time, sh, rte, out) {
  const v = cam.view, oy = rte ? rte[1] : 0, b = (i) => env.softboxes[i];
  out.set([
    rte ? 0 : cam.eye[0], rte ? 0 : cam.eye[1], rte ? 0 : cam.eye[2], time, ...env.sunDir, env.sunIntensity, ...env.sunColor, env.ambientIntensity,
    ...env.skyZenith, ENV_MODES[env.preset] ?? 0, ...env.skyHorizon, env.fogDensity, ...env.groundColor, env.fogHeightFalloff, env.waterLevel - oy, env.windSpeed, ...env.windDir,
    cam.near, cam.far, env.exposure, sh,
    ...[0, 1, 2].flatMap((i) => (b(i) ? [...b(i).dir, b(i).intensity, ...b(i).color, b(i).width] : [0, 1, 0, 0, 0, 0, 0, 0])),
    v[0], v[4], v[8], Number(cam.projGL?.[15] === 1 || Boolean(cam.ortho)), v[1], v[5], v[9], 0,
  ], 0);
  out.fill(0, 64, 104);
}

function packLights(lights, rte, out, lsh, shOn) {
  out.fill(0);
  lsh.mode = 0; lsh.idx = -1;
  const ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0;
  let n = 0;
  for (let i = 0, len = Math.min(lights.length, MAX_LT); i < len; i++) {
    const l = normalizeLight(lights[i], i);
    if (!l) continue;
    const idx = n++, o = 4 + idx * 16, { type, pos, intensity: pw } = l, d = type === 'point' ? [0, -1, 0] : l.dir;
    out.set(l.color, o + 4); out[o + 7] = pw; out.set(d, o + 8); out[o + 11] = out[o + 12] = -2; out[o + 13] = l.radius; out[o + 15] = 1;
    if (type === 'directional') { out[o + 3] = 1e6; out[o + 13] = 0.25; out[o + 15] = 2; }
    else {
      const px = pos[0] - ox, py = pos[1] - oy, pz = pos[2] - oz;
      const rng = l.range ?? clamp(Math.sqrt(Math.max(pw, 0.1) / 0.002), 45, 5000);
      out[o] = px; out[o + 1] = py; out[o + 2] = pz; out[o + 3] = rng;
      if (type === 'spot') { out[o + 11] = Math.cos(l.outerCone); out[o + 12] = Math.cos(l.innerCone); }
      if (shOn && l.castShadow && !lsh.mode) {
        lsh.idx = idx;
        if (type === 'spot') {
          lsh.mode = 1; out[1] = idx + 1; out[2] = 1; out[3] = 1 / 512;
          const up = Math.abs(d[1]) > 0.94 ? [0, 0, 1] : [0, 1, 0];
          mat4.perspectiveGL(clamp(l.outerCone * 2.08, 0.25, Math.PI * 0.92), 1, 0.1, Math.max(rng, 2), lsh.p);
          mat4.lookAt([px, py, pz], [px + d[0], py + d[1], pz + d[2]], up, lsh.v);
          mat4.multiply(lsh.p, lsh.v, lsh.m.subarray(0, 16));
        } else {
          lsh.mode = 2; out[1] = idx + 1; out[2] = 2; out[3] = 1 / 256;
          mat4.perspectiveGL(Math.PI / 2, 1, 0.1, Math.max(rng, 2), lsh.p);
          for (let f = 0; f < 6; f++) {
            const [fd, fu] = POINT_FACES[f];
            mat4.lookAt([px, py, pz], [px + fd[0], py + fd[1], pz + fd[2]], fu, lsh.v);
            mat4.multiply(lsh.p, lsh.v, lsh.m.subarray(f * 16, f * 16 + 16));
          }
        }
      }
    }
  }
  return (out[0] = n);
}

function packMat(m, maps) {
  let tm = m.emissiveTexture ? 16 : 0, um = 0;
  for (let i = 1; i < 5; i++) { if (maps[i]) tm |= 1 << (i - 1); if (m[SLOTS[i]]?.texCoord === 1) um |= 1 << (i - 1); }
  return Float32Array.of(
    ...m.color, m.roughness, m.metallic, m.clearcoat, m.clearcoatRoughness, m.ior,
    ...m.emissive, m.layer === 'glass' ? m.dispersion : m.emissiveIntensity, m.edgeWear, m.cavityDarken, m.edgeWearRoughDelta, m.aoStrength,
    ...m.edgeWearColor, m.anisotropy, m.anisoAngle, m.normalStrength, Number(m.unlit), Number(m.doubleSided),
    m.transmission, m.thickness, m.opacity, m.alphaCutoff, ...m.absorption, m.sss, ...m.uvOffset, ...m.uvScale,
    Math.cos(m.uvRotation), Math.sin(m.uvRotation), tm, um, Number(Boolean(maps[0])), m.baseColorTexture?.texCoord ?? 0, m.wind, m.anisoMode,
  );
}

function packVerts(mesh) {
  const { positions: p, normals: n, uvs: t, attributes: a } = mesh, count = p.length / 3, out = new Float32Array(count * VERTEX_STRIDE_FLOATS);
  for (let v = 0, o = 0; v < count; v++, o += VERTEX_STRIDE_FLOATS) {
    for (let k = 0; k < 3; k++) { out[o + k] = p[v * 3 + k]; out[o + 3 + k] = n ? n[v * 3 + k] : Number(k === 1); }
    for (let k = 0; k < 2; k++) out[o + 6 + k] = t ? t[v * 2 + k] : 0;
    for (let k = 0; k < 4; k++) out[o + 8 + k] = a ? a[v * 4 + k] : k % 2;
  }
  return out;
}

function frustumGl(vp, out) {
  for (let i = 0; i < 6; i++) {
    const r = i >> 1, s = i & 1 ? -1 : 1;
    const a = vp[3] + s * vp[r], b = vp[7] + s * vp[4 + r], c = vp[11] + s * vp[8 + r], d = vp[15] + s * vp[12 + r], l = Math.hypot(a, b, c) || 1;
    out[i * 4] = a / l; out[i * 4 + 1] = b / l; out[i * 4 + 2] = c / l; out[i * 4 + 3] = d / l;
  }
}

function inFrustum(p, x, y, z, r) {
  for (let i = 0; i < 24; i += 4) if (p[i] * x + p[i + 1] * y + p[i + 2] * z + p[i + 3] < -r) return false;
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
      rm: new Float32Array(16), rvp: new Float32Array(16), bd: new Float32Array(1024), culled: 0,
      lsh: { mode: 0, idx: -1, m: new Float32Array(96), p: new Float32Array(16), v: new Float32Array(16) },
    };
    this._forget();
  }

  _forget() {
    this._s = { own: [], prog: new Map(), mesh: new Map(), tex: [new Map(), new Map()], skin: new Map(), samp: new Map(), items: [], load: [], st: freshState(), uid: 0 };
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
    const id = this._mk('Program'), sh = [[gl.VERTEX_SHADER, name === 'sky' ? VS_SKY : vs(mode, name === 'water', s.ubo)], [gl.FRAGMENT_SHADER, head(s.ubo, lt) + frag]].map(([t, src]) => {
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
      if (!this._live || seq !== h.seq) { built.destroy?.(); return null; }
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
    const vertices = packVerts(mesh), weights = mesh.weights ?? mesh.joints?.map((_, i) => Number(i % 4 === 0));
    m = {
      id: ++s.uid, own, vertices, count: mesh.indexCount ?? indices.length, targets: mesh.morphTargets ?? [],
      vbo: buf(vertices), ibo: this._buf(own, gl.ELEMENT_ARRAY_BUFFER, indices), joints: buf(mesh.joints, Uint16Array), weights: buf(mesh.joints && weights),
      colors: buf(mesh.colors), colorSize: mesh.colors ? Math.round(mesh.colors.length / (mesh.positions.length / 3)) : 0, uvs1: buf(mesh.uvs1), bVao: null,
    };
    m.vao = this._vao(own, m, m.vbo);
    s.mesh.set(mesh, m);
    return m;
  }

  _vao(owner, m, vbo, inst = null, batch = false) {
    const gl = this.gl, vao = this._mk('VertexArray', owner);
    bindVao(gl, this._s.st, vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
    for (const [l, sz, o] of [[0, 3, 0], [1, 3, 12], [2, 2, 24], [3, 4, 32]]) this._attr(l, sz, vbo, VERTEX_STRIDE_BYTES, o);
    if (m.colors) this._attr(8, m.colorSize, m.colors);
    if (m.uvs1) this._attr(9, 2, m.uvs1);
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
    if (this.environment.hdri) this.setHDRI(this.environment.hdri);
    else if (this._h.env && !this._h.src) { this._h.env.destroy?.(); this._h.env = null; }
  }

  _addObj(r) {
    const gm = this._mesh(r.mesh.source), item = { ...describe(this.scene, r.obj, 0, 0, true), id: r.id, pickId: r.pickId, rec: r, matrix: r.matrix, receiveShadow: r.receiveShadow, own: [], gm, vao: gm.vao, radius: r.mesh.bounds.radius, mode: TOPO[r.topology] ?? 4, skin: gm.joints ? r.skin : null };
    r.item = item; this._place(item); this._dress(item);
    if (item.skin && !this._s.skin.has(item.skin)) this._pose(item.skin);
    if (gm.targets.length) this._morph(item);
    this._s.items.push(item);
  }

  _addScat(sc) {
    for (const g of readScatter(this.scene, sc.obj, 0)) {
      const item = { ...g, id: sc.id, own: [], gm: this._mesh(sc.mesh.source), radius: sc.mesh.bounds.radius, mode: 4 }, d = new Float32Array(g.instances.length * 14);
      g.instances.forEach(({ matrix: m, seed, bend }, i) => {
        for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) d[i * 14 + r * 4 + c] = m[c * 4 + r];
        d[i * 14 + 12] = seed; d[i * 14 + 13] = bend;
      });
      item.count = g.instances.length; item.instances = true;
      bindVao(this.gl, this._s.st, null);
      item.vao = this._vao(item.own, item.gm, item.gm.vbo, this._buf(item.own, this.gl.ARRAY_BUFFER, d));
      this._dress(item); this._s.items.push(item);
    }
  }

  _place(item) { item.normals = normalMatrix(item.matrix); item.mirrored = isMirrored(item.matrix); }

  _dress(item) {
    const { raw, material, layer } = describe(this.scene, item.entry, item.index, item.named, true);
    Object.assign(item, { raw, material, layer });
    item.maps = SLOTS.map((slot) => this._tex(item, slot));
    item.image = item.maps[0];
    item.graph = item.material.fieldGraph?.glsl ? item.material.fieldGraph : null;
    item.look = null;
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
    else { item.morphed = this._buf(item.own, gl.ARRAY_BUFFER, out); item.vao = this._vao(item.own, item.gm, item.morphed); }
  }

  _changed(what, x, patch) {
    if (!this._live) return;
    const s = this._s;
    if (what === 'scene') { if (this._h.env && !this.environment.hdri) { this._h.env.destroy?.(); this._h.env = this._h.src = null; } this._upload(); }
    else if (what === 'moved') this._place(x.item);
    else if (what === 'morphed') this._morph(x.item);
    else if (what === 'posed') this._pose(x);
    else if (what === 'dressed') this._redress(x, patch);
    else if (what === 'rescattered') { s.items = s.items.filter((i) => !i.instances || this._free(i.own)); for (const sc of this._world.scatter) this._addScat(sc); this._dropUnused(); }
    else if (what === 'closeGeometry') { this._free(s.mesh.get(x.source)?.own ?? []); s.mesh.delete(x.source); }
    else if (what !== 'reworn') { if (what !== 'added') s.items = s.items.filter((i) => i !== x.item || this._free(i.own)); if (what !== 'removed') this._addObj(x); this._dropUnused(); }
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
    const raw = this._world.shadowBox(), ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0;
    const box = rte ? { lo: [raw.lo[0] - ox, raw.lo[1] - oy, raw.lo[2] - oz], hi: [raw.hi[0] - ox, raw.hi[1] - oy, raw.hi[2] - oz] } : raw;
    const [, area] = sunAreas(shadowSphere(box), rte ? [0, 0, 0] : cam.eye, rte ? [cam.target[0] - ox, cam.target[1] - oy, cam.target[2] - oz] : cam.target, this.environment.shadowRange);
    const texel = 2 * area.radius / this.shadowSize;
    this._shadowArea = rte ? { ...area, center: [area.center[0] + ox, area.center[1] + oy, area.center[2] + oz] } : area;
    return { matrix: sunMatrix(area, this.environment.sunDir, this.shadowSize, mat4.orthoGL), shift: [texel * 1.5, texel * 1.5 / (area.far - area.near), 1 / this.shadowSize] };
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
    const gl = this.gl, s = this._s, at = p.at, m = item.material, maps = (item.maps ?? []).map((i) => (i?.ready ? i : null));
    gl.uniform4fv(at.M, (item.look ??= packMat(m, maps)));
    if (at.far) gl.uniform4f(at.far, item.maxDistance ?? 0, item.radius, 0, m.windFreq);
    if (at.back) gl.uniform1i(at.back, Number(back));
    if (p.fields.length) gl.uniform4fv(at.U, packUniforms(p.fields, m.uniforms));
    const wrap = [gl.REPEAT, gl.CLAMP_TO_EDGE, gl.MIRRORED_REPEAT], samp = this._samp(m.wrapS, m.wrapT, true);
    for (let i = 0; i < 5; i++) {
      const u = SUNITS[i], img = maps[i];
      if (i > 0 && !at[SNAMES[i]]) continue;
      if (img || i > 0) {
        bindTex(gl, s.st, s.hasS, u, img ? img.tex : s.blank, img ? samp : null);
        if (img && !s.hasS) {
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
    if (!item.instances) {
      const j = item.skin && s.skin.get(item.skin);
      gl.uniformMatrix4fv(at.W, false, rteMat(item, f.rte, this._b.rm));
      if (at.NM) gl.uniformMatrix3fv(at.NM, false, item.normals);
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

  _solids(list, pass, f, batchOk) {
    const s = this._s;
    if (!batchOk || !s.inst || list.length < 2) { for (const i of list) this._draw(i, pass, f); return; }
    const groups = new Map(), singles = [], batches = [];
    let total = 0;
    for (const it of list) {
      if (it.instances || it.skin || it.morphed || it.graph || it.mode !== 4) { singles.push(it); continue; }
      const m = it.material, k = `${it.gm.id}|${it.layer}|${Number(m.doubleSided)}|${Number(m.alphaCutoff > 0)}|${Number(it.mirrored)}|${Number(it.receiveShadow)}`;
      let g = groups.get(k); if (!g) groups.set(k, (g = []));
      const hit = g.find((b) => b[0].raw === it.raw);
      if (hit) hit.push(it); else g.push([it]);
    }
    for (const g of groups.values()) for (const b of g) if (b.length < 2) singles.push(b[0]); else { b.sort((a, c) => a.pickId - c.pickId); batches.push(b); total += b.length; }
    for (const i of singles) this._draw(i, pass, f);
    if (!batches.length) return;
    const gl = this.gl, B = this._b, sh = pass === 'shadow', bk = sh ? 'sb' : 'bb';
    if (B.bd.length < total * 16) B.bd = new Float32Array(total * 16);
    const buf = (s[bk] ??= this._mk('Buffer')), offs = [];
    let cur = 0;
    for (const b of batches) { offs.push(cur * 64); for (const it of b) B.bd.set(rteMat(it, f.rte, B.rm), cur++ * 16); }
    bindVao(gl, s.st, null); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, B.bd.subarray(0, cur * 16), gl.DYNAMIC_DRAW);
    const p = this._prog(pass, 'batch'), at = p.at;
    useProg(gl, s.st, p.id); this._setFrame(p, f);
    for (let i = 0; i < batches.length; i++) {
      const b = batches[i], rep = b[0], gm = rep.gm, off = offs[i];
      this._mat(rep, p, false);
      if (at.pid) gl.uniform1ui(at.pid, 0);
      if (at.shaded) gl.uniform1f(at.shaded, Number(rep.receiveShadow));
      setCull(gl, s.st, !isTwoSided(rep), gl.BACK, rep.mirrored ? gl.CW : gl.CCW);
      if (!gm.bVao) gm.bVao = this._vao(gm.own, gm, gm.vbo, buf, true);
      bindVao(gl, s.st, gm.bVao); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      for (let c = 0; c < 4; c++) { gl.enableVertexAttribArray(4 + c); gl.vertexAttribPointer(4 + c, 4, gl.FLOAT, false, 64, off + c * 16); gl.vertexAttribDivisor(4 + c, 1); }
      gl.drawElementsInstanced(4, gm.count, gl.UNSIGNED_INT, 0, b.length);
      this._calls++;
    }
  }

  render(camera, time = 0, opts = {}) {
    if (!this._live) return false;
    const gl = this.gl, s = this._s, B = this._b, started = performance.now(), aov = AOV_MODES[this.aovMode], sh = this.shadowSize > 0 ? this.environment.shadowStrength : 0;
    this._camera = camera; this._time = time; this._calls = B.culled = 0; s.st = freshState();
    gl.vertexAttrib4f(8, 1, 1, 1, 1);
    const eye = camera.eye, rte = Math.hypot(eye[0], eye[1], eye[2]) > RTE_D ? [eye[0], eye[1], eye[2]] : null;
    const vp = rte && camera.projGL ? mat4.viewProjRTE(eye, camera.target, camera.up ?? [0, 1, 0], camera.projGL, B.rvp) : camera.viewProjGL;
    frustumGl(vp, B.fr);
    const visible = s.items.filter((i) => i.entry.visible !== false), sun = this._sunView(camera, rte);
    if (!(sh > 0)) this._shadowArea = null;
    packFrame(this.environment, camera, time, sh, rte, B.fb);
    const hv = B.fb.subarray(64, 104), hd = this._h.env;
    if (hd?.isActive) {
      const mm = Math.max(0, (hd.mipCount || 1) - 1);
      hv[0] = this.environment.hdriIntensity ?? 1; hv[1] = this.environment.hdriRotation ?? 0;
      hv[2] = hd.isRgbe ? -(mm + 0.001) : mm; hv[3] = this.environment.hdriBackground !== false ? 2 : 1;
      if (hd.sh) hv.set(hd.sh, 4);
    }
    const nl = packLights(this._settings.lights, rte, B.lb, B.lsh, sh > 0 && aov === 0);
    this._lightsDirty = false;
    if (s.ubo) {
      gl.bindBuffer(gl.UNIFORM_BUFFER, s.fUbo); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, B.fb); gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, s.fUbo);
      gl.bindBuffer(gl.UNIFORM_BUFFER, s.lUbo); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, B.lb.subarray(0, 4 + Math.max(1, nl) * 16)); gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, s.lUbo);
    }
    const e = B.fb.subarray(0, 64), lc = B.lb.subarray(0, 4), lt = B.lb.subarray(4, 4 + Math.max(1, nl) * 16);
    const casters = sh > 0 && aov === 0 ? visible.filter((i) => i.castShadow && isSolid(i)) : null;
    setBlend(gl, s.st, false); setDepth(gl, s.st, true, true, gl.LEQUAL);
    if (casters) {
      const sz = this.shadowSize;
      if (!s.sh) s.sh = this._target(sz, sz, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
      bindTex(gl, s.st, s.hasS, UNITS.sm, null, null);
      gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, s.sh.fbo); gl.viewport(0, 0, sz, sz); gl.clear(gl.DEPTH_BUFFER_BIT);
      this._solids(casters, 'shadow', { vp: sun.matrix, e, h: hv, lc, lt, nl, rte }, true);
      bindTex(gl, s.st, s.hasS, UNITS.sm, s.sh.tex, null);
      if (B.lsh.mode === 1) {
        if (!s.lsh1) s.lsh1 = this._target(512, 512, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, null, null);
        gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, s.lsh1.fbo); gl.viewport(0, 0, 512, 512); gl.clear(gl.DEPTH_BUFFER_BIT);
        this._solids(casters, 'shadow', { vp: B.lsh.m.subarray(0, 16), e, h: hv, lc, lt, nl, rte }, true);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, s.lsh1.tex, null);
      } else if (B.lsh.mode === 2) {
        if (!s.lsh6) s.lsh6 = this._target(768, 512, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT, [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
        bindTex(gl, s.st, s.hasS, UNITS.uLocSm, null, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, s.lsh6.fbo); gl.enable(gl.SCISSOR_TEST);
        for (let fi = 0; fi < 6; fi++) {
          const tx = (fi % 3) * 256, ty = (fi / 3 | 0) * 256;
          gl.viewport(tx, ty, 256, 256); gl.scissor(tx, ty, 256, 256); gl.clear(gl.DEPTH_BUFFER_BIT);
          this._solids(casters, 'shadow', { vp: B.lsh.m.subarray(fi * 16, fi * 16 + 16), e, h: hv, lc, lt, nl, rte }, true);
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
    const box = opts?.viewport?.length >= 4 ? opts.viewport : null;
    const vx = box ? Math.round(box[0]) : 0, vw = box ? Math.max(1, Math.round(box[2])) : this.width, vh = box ? Math.max(1, Math.round(box[3])) : this.height, vy = box ? this.height - Math.round(box[1]) - vh : 0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(vx, vy, vw, vh);
    if (box) { gl.enable(gl.SCISSOR_TEST); gl.scissor(vx, vy, vw, vh); } else gl.disable(gl.SCISSOR_TEST);
    gl.clear(opts?.clear !== false ? gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT : gl.DEPTH_BUFFER_BIT);
    const ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0, inView = [];
    for (const it of visible) {
      if (it.instances || it.layer === 'water' || !it.rec) { inView.push(it); continue; }
      const c = it.rec.center, r = it.rec.radius * (it.skin || it.morphed || it.material.wind > 0 ? 2 : 1) + (it.skin || it.morphed ? 1 : 0);
      if (inFrustum(B.fr, c[0] - ox, c[1] - oy, c[2] - oz, r)) inView.push(it); else B.culled++;
    }
    const f = { vp, e, h: hv, lc, lt, nl, aov, sun, rte, lsh: B.lsh };
    this._solids(inView.filter(isSolid), 'plain', f, aov !== AOV_MODES.pickId);
    this._sky(f, camera, vw / vh);
    for (const it of inView) if (it.layer === 'water') this._draw(it, 'water', f);
    const away = (it) => (it.matrix ? (it.matrix[12] - eye[0]) ** 2 + (it.matrix[13] - eye[1]) ** 2 + (it.matrix[14] - eye[2]) ** 2 : 0);
    const sorted = (ly) => inView.filter((i) => i.layer === ly).sort((a, b) => away(b) - away(a));
    setDepth(gl, s.st, true, false, gl.LEQUAL);
    const glass = sorted('glass');
    if (glass.length && aov === 0) this._copyBg();
    for (const it of glass) { if (aov === 0) this._draw(it, 'glass', f, true); this._draw(it, 'glass', f); }
    setBlend(gl, s.st, true); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    for (const it of sorted('wboit')) this._draw(it, 'plain', f);
    setDepth(gl, s.st, true, true, gl.LEQUAL);
    if (box) gl.disable(gl.SCISSOR_TEST);
    bindVao(gl, s.st, null);
    this._drawn(started, this._calls, inView.reduce((n, { gm, mode, count = 1 }) => n + (mode === 4 ? (gm.count / 3) * count : 0), 0));
    return true;
  }

  _sky(f, cam, aspect) {
    const gl = this.gl, s = this._s, p = this._prog('sky', false), half = Math.tan(cam.fovY / 2);
    useProg(gl, s.st, p.id);
    if (!p.uf) { if (p.at.E) gl.uniform4fv(p.at.E, f.e); if (p.at.H) gl.uniform4fv(p.at.H, f.h); }
    if (p.at.LM && f.sun) { gl.uniformMatrix4fv(p.at.LM, false, f.sun.matrix); gl.uniform3fv(p.at.ST, f.sun.shift); }
    if (p.at.A) gl.uniform1i(p.at.A, f.aov);
    if (p.at.px) gl.uniform2f(p.at.px, half * aspect, half);
    if (p.at.uHdriMap) bindTex(gl, s.st, s.hasS, UNITS.uHdriMap, this._h.env?.tex ?? s.blank, this._h.env && !this._h.env.isRgbe ? this._samp(0, 1, true) : null);
    setCull(gl, s.st, false, gl.BACK, gl.CCW); bindVao(gl, s.st, null); gl.drawArrays(gl.TRIANGLES, 0, 3); this._calls++;
  }

  _copyBg() {
    const gl = this.gl, s = this._s, b = (s.bg ??= { own: [] });
    if (b.w !== this.width || b.h !== this.height) {
      this._free(b.own);
      Object.assign(b, { tex: this._mk('Texture', b.own), w: this.width, h: this.height });
      bindTex(gl, s.st, s.hasS, UNITS.bg, b.tex, null);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGB8, this.width, this.height);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    } else bindTex(gl, s.st, s.hasS, UNITS.bg, b.tex, null);
    gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, this.width, this.height);
  }

  getTelemetry() { return Object.defineProperty(super.getTelemetry(), 'culledInstances', { value: this._b.culled, enumerable: false }); }

  async pickAt(x, y, camera = this._camera) {
    const [px, py] = this._pixel(x, y), blocked = this._blocked();
    if (blocked) return this._miss(px, py, blocked);
    const gl = this.gl, s = this._s, B = this._b;
    s.st = freshState();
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
    const f = { vp, e: B.fb.subarray(0, 64), h: B.fb.subarray(64, 104), lc: B.lb.subarray(0, 4), lt: B.lb.subarray(4, 20), nl: 0, rte }, out = new Uint32Array(4);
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
    for (const o of [s.own, ...[...s.items, ...s.mesh.values(), ...s.tex[0].values(), ...s.tex[1].values(), ...s.skin.values(), s.bg].map((x) => x?.own ?? [])]) this._free(o);
    if (this.opts.ownsCanvas !== false) this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    this._forget(); this.gl = this._camera = null;
  }
}
