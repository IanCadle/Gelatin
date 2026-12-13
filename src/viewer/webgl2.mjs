// @gelatin/engine/viewer/webgl2: stands in for WebGPU with the same surface, sky, water and glass formulas, one sun shadow map and
// no post effects. What it leaves out is listed in BACKEND_SUPPORT.
import { AOV_MODES, clamp, ENV_MODES, mat4, vec3, VERTEX_STRIDE_BYTES, VERTEX_STRIDE_FLOATS, warnOnce } from '../core/index.mjs';
import { extractFieldUniforms } from '../gpu/pbr-baker.mjs';
import { OCEAN_WAVES } from '../gpu/shaders.mjs';
import { resolveBounds } from './camera.mjs';
import { describe, FallbackRenderer, isMirrored, isSolid, isTwoSided, normalMatrix, openTexture, readObject, readScatter } from './fallback.mjs';

export { AOV_MODES as WEBGL2_AOV_MODES };

const glf = (n) => (Number.isInteger(n) ? `${n}.` : String(n));

// E holds the frame (see packFrame), M the material (see packMaterial). Formulas are those of src/gpu/pbr-include.mjs.
const HEAD = `#version 300 es
precision highp float;precision highp int;precision highp sampler2DShadow;
uniform vec4 E[16],M[11];uniform uint pid;
const float PI=3.14159265,TAU=6.28318531;
#define SUN E[1].xyz
#define TIME E[0].w
#define STUDIO (E[3].w==5.)
`;

const TEXTURE = `uniform sampler2D bt;in vec2 uv0,uv1;
vec4 tex(){if(M[10].x<.5)return vec4(1.);vec2 p=(M[10].y>.5?uv1:uv0)*M[8].zw;return texture(bt,vec2(p.x*M[9].x+p.y*M[9].y,p.y*M[9].x-p.x*M[9].y)+M[8].xy);}
`;

const SKY = `vec3 agx(vec3 c){const mat3 a=mat3(.84248,.04233,.04238,.07843,.87847,.07843,.07922,.07917,.87914),b=mat3(1.19688,-.0529,-.05297,-.09802,1.1519,-.09804,-.09903,-.09896,1.15107);
vec3 v=(clamp(log2(max(a*max(c,vec3(0.)),vec3(1e-6))),-12.47393,4.026069)+12.47393)/16.5,v2=v*v,v4=v2*v2;return clamp(b*(15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+.4298*v2+.1191*v-.00232),0.,1.);}
vec4 show(vec3 c,float a){return vec4(agx(c*max(E[7].z,.05)),a);}
vec3 studio(vec3 d,bool cards){float y=clamp(d.y,-1.,1.);vec3 c=mix(vec3(.045,.052,.068),vec3(.018,.022,.03),pow(max(y,0.),.55));c=mix(c,vec3(.014,.016,.021),1.-smoothstep(-.35,.04,y))+vec3(.028,.034,.046)*pow(max(1.-abs(y-.06)*2.1,0.),3.);
if(cards)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;vec3 X=normalize(cross(abs(b.y)>.94?vec3(1.,0.,0.):vec3(0.,1.,0.),b.xyz)),Y=cross(b.xyz,X);float a=dot(d,b.xyz);
if(a>.05){vec3 p=d/a-b.xyz;float w=max(q.w,.08),h=w*.55,u=dot(p,X),v=dot(p,Y);c+=q.rgb*(b.w*.85*(1.-smoothstep(-.02,.06,max(abs(u)-w,abs(v)-h)))*(1.-.25*clamp(length(vec2(u/w,v/h)),0.,1.)));}}return c;}
vec3 atmo(vec3 d){float c=clamp(dot(d,SUN),-1.,1.),y=clamp(d.y,0.,1.),n=max(1.6084-1.56*c,.008);
vec3 k=mix(E[3].rgb,E[4].rgb,pow(1.-y,3.2))+E[2].rgb*(.55*(1.-smoothstep(-.05,.42,clamp(SUN.y,-.2,1.)))*pow(1.-y,6.)*pow(max(c*.5+.5,0.),3.)+.14*pow(1.-y,4.)+(.3916/(4.*PI*n*sqrt(n)))*(E[3].w==3.?.015:.055)*max(E[1].w*.32,.25));
if(d.y<0.)k=mix(k,E[5].rgb*max(E[2].w,.2),1.-smoothstep(-.35,0.,d.y));return max(k,vec3(0.));}
vec3 sky(vec3 v,bool sun){vec3 d=normalize(v);if(STUDIO)return studio(d,sun);vec3 c=atmo(d);float k=clamp(dot(d,SUN),-1.,1.);
if(sun)c+=E[3].w==3.?vec3(.78,.86,1.)*(smoothstep(.9991,.99965,k)*4.5+pow(max(k,0.),48.)*.28):E[2].rgb*(smoothstep(.99935,.99982,k)*28.+pow(max(k,0.),220.)*2.2)*max(E[1].w*.35,.4);return c;}
`;

const LIGHT = `in vec3 wp,wn,wr;in vec4 at,vc;flat in float sd,rs;out vec4 fc;uniform int A;uniform sampler2DShadow sm;uniform mat4 LM;uniform vec3 ST;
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
if(A==5)return vec3(ao);if(A==6)return vec3(clamp(1.-log2(1.+.18/gl_FragCoord.w)*.14,0.,1.));return idColor(pid);}
`;

const SURFACE = `mat3 frame(vec3 N,vec3 dx,vec3 dy,vec2 ux,vec2 uy){vec3 q=cross(dy,N),p=cross(N,dx),T=-(q*ux.x+p*uy.x),B=q*ux.y+p*uy.y;float m=inversesqrt(max(max(dot(T,T),dot(B,B)),1e-30));return mat3(T*m,B*m,N);}
vec3 envB(vec3 F,float r,float nv){vec4 q=r*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04);float a=min(q.x*q.x,exp2(-9.28*nv))*q.x+q.y;return F*(-1.04*a+q.z)+(1.04*a+q.w);}
vec3 mirror(vec3 R,float r,float k){vec3 e=STUDIO?vec3(.16,.18,.22):atmo(vec3(R.x*.4,max(R.y*.4+.25,.05),R.z*.4));return r<.72?mix(sky(R,r<.36),e,clamp(k,0.,1.)):e;}
float lobe(mat3 F,vec3 V,vec3 L,vec3 H,float a,float an){vec3 v=V*F,l=L*F,h=H*F;v.z=max(v.z,1e-4);if(abs(an)<=.02)return D(max(h.z,0.),a)*Vs(v.z,l.z,a);float x=clamp(a*(1.+an),.003,1.),y=clamp(a*(1.-an),.003,1.);return Da(h,x,y)*Va(v,l,x,y);}
vec3 surface(vec3 G,vec3 N,vec3 al,float rg,float mt,float cc,float ao,vec3 em){
if(M[5].z>.5)return al+em;
float an=clamp(M[4].w,-.95,.95),cr=clamp(M[1].z,.03,.95),ss=M[7].w;vec3 T=vec3(1.,0.,0.),B=vec3(0.,0.,1.);
if(abs(an)>.02){vec3 t=M[10].w>1.5?cross(abs(N.y)>.95?vec3(1.,0.,0.):vec3(0.,1.,0.),N):M[10].w>.5?wr-N*dot(wr,N):frame(G,dFdx(wp),dFdy(wp),dFdx(uv0),dFdy(uv0))[0];
t-=N*dot(t,N);T=dot(t,t)>1e-30?normalize(t):abs(N.x)>.9?vec3(0.,0.,1.):vec3(1.,0.,0.);B=cross(N,T);float c=cos(M[5].x),s=sin(M[5].x);vec3 q=T*c+B*s;B=-T*s+B*c;T=q;}
mat3 F=mat3(T,B,N);vec3 V=normalize(E[0].xyz-wp),R=reflect(-V,N),F0=mix(vec3(.04),al,mt),o=vec3(0.),sun=E[2].rgb*(E[1].w*shadow(G)*mix(1.,smoothstep(.12,.68,ao),.35*(1.-max(dot(N,SUN),0.))));
float nv=max(dot(N,V),1e-4),nl=dot(N,SUN),a=max(rg*rg,.0025);
if(nl>0.){vec3 H=normalize(V+SUN),f=fS(max(dot(V,H),0.),F0);vec3 y=((1.-f)*(1.-mt)*al/PI+f*lobe(F,V,SUN,H,a,an))*nl;
if(cc>.005){float ca=max(cr*cr,.0025),k=fS(max(dot(V,H),0.),vec3(.04)).r*cc;y=y*(1.-k*.5)+k*D(max(dot(N,H),0.),ca)*Vs(nv,nl,ca)*nl;}o+=y;}
if(ss>.005)o+=al*(ss*(max((nl+.55)/1.55,0.)*.25+pow(max(dot(V,-SUN),0.),3.)*.65)/PI*(1.-mt));
o*=sun;
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85),a1=max(clamp(rg*rg+w*.24,.001225,1.),.0025);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);vec3 s=vec3(0.);
if(l>0.){vec3 H=normalize(V+L);float vh=max(dot(V,H),0.);s=fS(vh,F0)*(lobe(F,V,L,H,a1,an)*l*clamp(a/a1*1.15,.22,1.));if(cc>.005){float c=max(cr*cr+w*.16,.004);s+=fS(vh,vec3(.04)).r*cc*D(max(dot(N,H),0.),c)*Vs(nv,l,c)*l*.85;}}
o+=((1.-mt)*al/PI*(.18+.82*max(dot(N,b.xyz),0.))+s)*q.rgb*b.w;}
vec3 di=STUDIO?mix(vec3(.07,.08,.1),vec3(.28,.3,.34),N.y*.5+.5):mix(E[5].rgb*(.28+.35*max(SUN.y,.05)),mix(E[4].rgb*.72,atmo(vec3(N.x*.5,max(N.y*.7+.3,.08),N.z*.5)),.55),smoothstep(-.35,.85,N.y));
float ap=max(E[2].w,.05),so=clamp(pow(nv+ao,exp2(-16.*rg-1.))-1.+ao,.05,1.);o+=(1.-fS(nv,F0))*(1.-mt)*al*di*(ap*ao);
vec3 K=R;if(abs(an)>.02){vec3 b=an>0.?B:T;K=reflect(-V,normalize(mix(N,normalize(cross(cross(V,b),b)),abs(an)*.45)));}
o+=mirror(K,rg,rg*rg*1.15)*envB(F0,rg,nv)*(ap*so);if(cc>.005)o+=mirror(R,cr,cr*cr)*envB(vec3(.04),cr,nv)*(cc*ap*so);
return max(horizon(air(o+em)),vec3(0.));}
`;

const FS_PLAIN = `void main(){vec3 G=normalize(wn);if(!gl_FrontFacing&&M[5].w>.5)G=-G;vec4 t=tex();float op=clamp(t.a*M[6].z*vc.a,0.,1.);if(M[6].w>.001&&op<M[6].w)discard;
vec3 al=M[0].rgb*t.rgb*vc.rgb;float rg=clamp(M[0].w,.03,.98),cv=clamp(at.y,.05,1.),ew=clamp(at.x*1.65,0.,1.)*M[3].x;if(sd>.001)al*=mix(vec3(.86,.92,.84),vec3(1.12,1.06,.94),sd);
if(ew>.002){al=mix(al,M[4].rgb,ew*.72);rg=clamp(rg+M[3].z*ew,.04,.98);}float ao=clamp(mix(1.,cv,M[3].y),.1,1.);al*=mix(1.,.45+.55*cv,clamp(M[3].y*.55,0.,.85));
fc=A!=0?vec4(aov(al,G,rg,at.x,ao),1.):show(surface(G,G,al,rg,M[1].x,M[1].y,ao,M[2].rgb),op);}`;

const FS_FIELD = (source, fields) => `uniform vec4 U[${Math.max(1, fields.length)}];
${source}
void main(){vec3 G=normalize(wn);if(!gl_FrontFacing&&M[5].w>.5)G=-G;
G4MaterialOut o=g4_eval_material(G4FieldInput(wp,G,uv0,TIME,at.x,at.y,at.w,normalize(E[0].xyz-wp),E[0].xyz)${fields.length ? `,G4FieldUniforms(${fields.map((f, i) => `U[${i}]${{ f32: '.x', bool: '.x>.5', vec2: '.xy', vec3: '.xyz' }[f.type] ?? ''}`).join()})` : ''});
vec3 N=G,dx=dFdx(wp),dy=dFdy(wp),r=cross(dy,G),q=cross(G,dx);float d=dot(dx,r);if(abs(d)>1e-30)N=normalize(G-(dFdx(o.height)*r+dFdy(o.height)*q)/d*(M[5].y*.35));
vec3 al=max(o.color,vec3(0.))*vc.rgb;float rg=clamp(o.roughness,.03,.98),ao=clamp(mix(1.,clamp(at.y,.05,1.),clamp(M[3].y*.45,0.,1.)),.08,1.);
fc=A!=0?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,clamp(o.metallic,0.,1.),max(M[1].y,clamp(o.clearcoat,0.,1.)),ao,max(o.emissive,vec3(0.))*M[2].w),M[6].z*vc.a);}`;

// The depth under the surface is not known here, so water is drawn as open sea, DEEP metres deep, without foam or a sea bed.
const FS_WATER = `const float DEEP=40.;
float h12(vec2 p){vec3 q=fract(p.xyx*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float vn(vec2 p){vec2 i=floor(p),f=p-i,u=f*f*(3.-2.*f);return mix(mix(h12(i),h12(i+vec2(1.,0.)),u.x),mix(h12(i+vec2(0.,1.)),h12(i+vec2(1.)),u.x),u.y);}
float rip(vec2 p,vec2 e){vec2 w=E[6].zw;float t=TIME;return vn(p*.65+w*(t*.42)+e)*.5+vn(p*1.45-vec2(-w.y,w.x)*(t*.68)+vec2(7.3,11.1)+e*2.2)*.32+vn(p*3.2+w*(t*1.05)+vec2(-4.2,19.7)+e*4.5)*.18;}
void main(){vec3 t=wp-E[0].xyz,d=normalize(t),V=-d;float s=length(t),h=rip(wp.xz,vec2(0.)),k=.48*(1.-smoothstep(35.,240.,s)*.78)/.06;
vec3 c=normalize(vec3(-(rip(wp.xz,vec2(.06,0.))-h)*k,1.,-(rip(wp.xz,vec2(0.,.06))-h)*k)),N=normalize(vec3(wn.x+c.x*.55,wn.y*c.y,wn.z+c.z*.55));
if(A!=0){fc=vec4(aov(vec3(.03,.24,.34),N,.06,0.,1.),1.);return;}
float sv=shadow(N),nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.);vec3 H=normalize(V+SUN),R=reflect(-V,N);float nh=max(dot(N,H),0.);
vec3 b=mix(vec3(.022,.175,.205)*(.35+.65*max(SUN.y,.1)),vec3(.008,.042,.078)*max(E[2].w*.7+.3,.25),1.-exp(-DEEP*.22))*(1.-exp(-(dot(M[7].rgb,M[7].rgb)>.001?M[7].rgb:vec3(.42,.135,.058))*DEEP));
b+=vec3(.04,.36,.34)*E[2].rgb*(pow(max(dot(V,-SUN+N*.45),0.),4.)*clamp(at.x*.9,0.,1.)*.85*sv);
vec3 o=mix(b,sky(vec3(R.x,max(R.y,.015),R.z),true),fS(nv,vec3(.02)).r)+E[2].rgb*((D(nh,.028)*Vs(nv,nl,.028)*.06+D(nh,.14)*Vs(nv,nl,.14)*.025)*nl*E[1].w*sv);
o=air(o);if(!STUDIO){float q=smoothstep(min(E[7].y*.11,54.),min(E[7].y*.3,118.),s);o=mix(o,sky(d,false),clamp(max(q*q,(1.-smoothstep(0.,.09,abs(d.y)))*smoothstep(38.,96.,s)),0.,1.));}fc=show(max(o,vec3(0.)),1.);}`;

// Glass reads the picture drawn so far (bg), which is already tone mapped, so the tone curve is undone first by halving.
const FS_GLASS = `uniform sampler2D bg;uniform vec2 px;uniform int back;
vec3 undo(vec3 c){const mat3 a=mat3(.84248,.04233,.04238,.07843,.87847,.07843,.07922,.07917,.87914),b=mat3(1.19688,-.0529,-.05297,-.09802,1.1519,-.09804,-.09903,-.09896,1.15107);vec3 o=inverse(b)*c,l=vec3(0.),h=vec3(1.);
for(int i=0;i<12;i++){vec3 v=(l+h)*.5,v2=v*v,v4=v2*v2,k=step(15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+.4298*v2+.1191*v-.00232,o);l=mix(l,v,k);h=mix(v,h,k);}return max(inverse(a)*exp2((l+h)*8.25-12.47393),vec3(0.))/max(E[7].z,.05);}
vec3 env(vec3 N,vec3 V,float rg,float ir){float nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.),a=max(rg*rg,.002);vec3 R=reflect(-V,N),H=normalize(V+SUN),o=sky(R,true)*fD(nv,ir)+E[2].rgb*(fD(max(dot(V,H),0.),ir)*D(max(dot(N,H),0.),a)*Vs(nv,nl,a)*nl*E[1].w);
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);
if(l>0.){vec3 h=normalize(V+L);float c=max(rg*rg+w*.14,.003);o+=q.rgb*(fD(max(dot(V,h),0.),ir)*D(max(dot(N,h),0.),c)*Vs(nv,l,c)*l*b.w*.9);}}return o;}
void main(){vec3 bc=M[0].rgb*tex().rgb*vc.rgb,N=normalize(wn),V=normalize(E[0].xyz-wp);if(A!=0){fc=vec4(aov(bc,N,M[0].w,at.x,at.y),1.);return;}
float ir=max(M[1].w,1.05),tr=M[6].x,q=M[6].y*max(at.w,.25);vec2 uv=gl_FragCoord.xy*px;
if(back>0){fc=show(undo(texture(bg,uv).rgb)+env(-N,V,clamp(M[0].w,.02,.65),ir)*.28*tr*exp(-M[7].rgb*max(q,.005))*bc,1.);return;}
float rg=clamp(M[0].w,.02,.85),th=max(q,.004),dp=clamp(M[2].w,0.,.18),nv=max(dot(N,V),1e-4),F=fD(nv,ir);
vec2 o=vec2(dot(N,E[14].xyz),dot(N,E[15].xyz))*((ir-1.)*clamp(th*.35+.035,.015,.16)*(1.-nv*.55));
vec3 b=undo(vec3(texture(bg,uv-o*(1.-dp*1.4)).r,texture(bg,uv-o).g,texture(bg,uv-o*(1.+dp*1.4)).b));float ct=sqrt(max(1.-(1.-nv*nv)/(ir*ir),.02));
vec3 c=b*exp(-M[7].rgb*(th/max(ct,.15)))*mix(vec3(1.),bc,.55)*((1.-F)*tr)+bc/PI*(max(dot(N,SUN),0.)*E[2].rgb*E[1].w+max(E[2].w,.15)*.8)*((1.-F)*(1.-tr));
c+=env(N,V,rg,ir)+sky(reflect(-V,N),true)*(pow(1.-nv,4.)*(.18+.35*clamp(at.x,0.,1.))*tr)+M[2].rgb;fc=show(max(air(c),vec3(0.)),1.);}`;

const FS_SHADOW = `void main(){if(M[6].w>.001&&tex().a*M[6].z<M[6].w)discard;}`;
const FS_PICK = `in vec3 wp;layout(location=0)out uvec4 fc;void main(){if(M[6].w>.001&&tex().a*M[6].z<M[6].w)discard;fc=uvec4(pid,floatBitsToUint(wp));}`;

const VS_SKY = `#version 300 es
out vec2 n;void main(){n=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(n,1.,1.);}`;
const FS_SKY = `in vec2 n;out vec4 fc;uniform int A;uniform vec2 px;void main(){fc=A!=0?vec4(A==6?vec3(0.):A==7?vec3(.03,.04,.06):A==1?vec3(.151,.172,.205):vec3(.02,.025,.035),1.):show(sky(cross(E[15].xyz,E[14].xyz)+E[14].xyz*(n.x*px.x)+E[15].xyz*(n.y*px.y),true),1.);}`;

// Instances carry the rows of their matrix; a skin is a texture with four texels for each joint, so any number of joints fits.
const vertexShader = (instanced, water) => `${HEAD}uniform mat4 VP;uniform vec4 far;
layout(location=0)in vec3 ap;layout(location=1)in vec3 an;layout(location=2)in vec2 au;layout(location=3)in vec4 aa;layout(location=8)in vec4 ac;layout(location=9)in vec2 ab;
${instanced ? 'layout(location=4)in vec4 i0;layout(location=5)in vec4 i1;layout(location=6)in vec4 i2;layout(location=7)in vec2 ix;' : `layout(location=4)in vec4 aj;layout(location=5)in vec4 aw;uniform mat4 W;uniform mat3 NM;uniform int joints;uniform sampler2D jt;uniform float shaded;
mat4 joint(float j){int x=4*clamp(int(j+.5),0,joints-1);return mat4(texelFetch(jt,ivec2(x,0),0),texelFetch(jt,ivec2(x+1,0),0),texelFetch(jt,ivec2(x+2,0),0),texelFetch(jt,ivec2(x+3,0),0));}`}
out vec3 wp,wn,wr;out vec2 uv0,uv1;out vec4 at,vc;flat out float sd,rs;
vec3 sway(vec3 p,float w,float fq,float seed){if(w<=1e-5)return p;float t=TIME*max(fq,.4)*(.65+.055*E[6].y);vec3 d=vec3(E[6].z,0.,E[6].w),q=vec3(-d.z,0.,d.x);float s=dot(p.xz,d.xz)*.22+seed*TAU,g=sin(t*1.15+s)*.65+sin(t*2.45+s*1.9+p.y*.5)*.35,m=clamp(E[6].y*.11,.15,2.5);
vec3 o=(d*(g+.22)+q*(sin(t*5.7+p.x*2.3+p.z*1.7+seed*13.)*.18))*(w*m);return p+vec3(o.x,-abs(g)*w*.12*m,o.z);}
void main(){vec3 p=ap,n=an;at=aa;uv0=au;uv1=ab;gl_PointSize=1.;
${instanced ? `mat3 m=transpose(mat3(i0.xyz,i1.xyz,i2.xyz));vec3 o=vec3(i0.w,i1.w,i2.w);float s=length(m[0]);wp=m*p+o;wn=normalize(m*n);wr=m*(p-n*dot(p,n));vc=vec4(1.);sd=max(ix.x,.01);rs=1.;
wp=sway(wp,max(aa.z,ix.y*clamp(p.y*.25,0.,1.))*max(M[10].z,.14*ix.y),far.w,ix.x);
if(far.x>0.&&distance(o,E[0].xyz)>far.x+max(far.y*s,.25)){gl_Position=vec4(2.,2.,2.,1.);return;}`
    : `if(joints>0){float w=aw.x+aw.y+aw.z+aw.w;if(w>1e-5){mat4 s=(joint(aj.x)*aw.x+joint(aj.y)*aw.y+joint(aj.z)*aw.z+joint(aj.w)*aw.w)/w;p=(s*vec4(p,1.)).xyz;n=normalize(mat3(s)*n);}}
wp=(W*vec4(p,1.)).xyz;wn=normalize(NM*n);wr=mat3(W)*(p-n*dot(p,n));vc=ac;sd=0.;rs=shaded;${water ? `
float ws=clamp(E[6].y/8.,.15,2.2),a=pow(ws,.85)*(1.-smoothstep(140.,420.,length(wp.xz-E[0].xz))*.72),c=0.;vec3 q=wp,o=vec3(0.);vec2 h=vec2(0.);
const vec3 wa[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(0, 3).map(glf)})`)}),wb[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(3).map(glf)})`)});
for(int i=0;i<6;i++){vec2 d=wa[i].xy;float k=TAU/wb[i].x,e=wa[i].z*a,f=k*dot(d,q.xz)-sqrt(9.81*k)*wb[i].z*(.7+.3*ws)*TIME,s=sin(f),g=cos(f);o+=vec3(wb[i].y*e*d.x*g,e*s,wb[i].y*e*d.y*g);h+=k*e*d*g;c+=max(s,0.)*wb[i].y;}
wp+=o;wn=normalize(vec3(-h.x,1.,-h.y));at.x=c;` : 'wp=sway(wp,aa.z*M[10].z,far.w,float(pid&1023u)/1024.);'}`}
gl_Position=VP*vec4(wp,1.);}`;

const FRAGMENTS = {
  plain: () => TEXTURE + SKY + LIGHT + SURFACE + FS_PLAIN,
  water: () => TEXTURE + SKY + LIGHT + FS_WATER,
  glass: () => TEXTURE + SKY + LIGHT + FS_GLASS,
  shadow: () => TEXTURE + FS_SHADOW,
  pick: () => TEXTURE + FS_PICK,
};

function packFrame(env, cam, time, shadowStrength) {
  const v = cam.view, box = (i) => { const b = env.softboxes[i]; return b ? [...b.dir, b.intensity, ...b.color, b.width] : [0, 1, 0, 0, 0, 0, 0, 0]; };
  return Float32Array.of(
    ...cam.eye, time, ...env.sunDir, env.sunIntensity, ...env.sunColor, env.ambientIntensity, ...env.skyZenith, ENV_MODES[env.preset] ?? 0,
    ...env.skyHorizon, env.fogDensity, ...env.groundColor, env.fogHeightFalloff, env.waterLevel, env.windSpeed, ...env.windDir,
    cam.near, cam.far, env.exposure, shadowStrength, ...box(0), ...box(1), ...box(2), v[0], v[4], v[8], 0, v[1], v[5], v[9], 0,
  );
}

function packMaterial(m, image) {
  return Float32Array.of(
    ...m.color, m.roughness, m.metallic, m.clearcoat, m.clearcoatRoughness, m.ior,
    ...m.emissive, m.layer === 'glass' ? m.dispersion : m.emissiveIntensity, m.edgeWear, m.cavityDarken, m.edgeWearRoughDelta, 0,
    ...m.edgeWearColor, m.anisotropy, m.anisoAngle, m.normalStrength, Number(m.unlit), Number(m.doubleSided),
    m.transmission, m.thickness, m.opacity, m.alphaCutoff, ...m.absorption, m.sss, ...m.uvOffset, ...m.uvScale,
    Math.cos(m.uvRotation), Math.sin(m.uvRotation), 0, 0, Number(Boolean(image)), m.baseColorTexture?.texCoord ?? 0, m.wind, m.anisoMode,
  );
}

function packVertices(mesh) {
  const { positions: p, normals: n, uvs: t, attributes: a } = mesh, count = p.length / 3, out = new Float32Array(count * VERTEX_STRIDE_FLOATS);
  for (let v = 0, o = 0; v < count; v++, o += VERTEX_STRIDE_FLOATS) {
    for (let k = 0; k < 3; k++) { out[o + k] = p[v * 3 + k]; out[o + 3 + k] = n ? n[v * 3 + k] : Number(k === 1); }
    for (let k = 0; k < 2; k++) out[o + 6 + k] = t ? t[v * 2 + k] : 0;
    for (let k = 0; k < 4; k++) out[o + 8 + k] = a ? a[v * 4 + k] : k % 2;
  }
  return out;
}

const TOPOLOGY = { 'point-list': 0, 'line-list': 1, 'line-strip': 3 };
const UNITS = { bt: 0, sm: 1, jt: 2, bg: 3 };

export class WebGl2FallbackRenderer extends FallbackRenderer {
  constructor(canvas = null, opts = {}) {
    super('webgl2', canvas?.getContext ? opts : canvas ?? opts);
    this.canvas = canvas?.getContext ? canvas : null;
    this.gl = null;
    this.shadowSize = this.opts.shadows === false ? 0 : this.opts.shadowSize ?? 1024;
    this.contextLost = false;
    this._skinData = new Map();
    this._forget();
  }

  /** Start without any GL objects: at first, and after the context was lost. */
  _forget() {
    this._own = [];            // GL objects that live as long as the context
    this._programs = new Map();
    this._meshes = new Map();  // mesh -> its buffers
    this._textures = new Map(); // image -> { tex, ready }
    this._skins = new Map();   // skin index -> { tex, joints }
    this._items = [];
    this._bounds = this._shadow = this._backdrop = this._pick = null;
    this._loading = [];
  }

  async init(canvas = null, opts = {}) {
    if (canvas?.getContext) this.canvas = canvas;
    Object.assign(this.opts, opts);
    if (!this.canvas) throw new Error('WebGL 2 needs a canvas.');
    const { antialias, preserveDrawingBuffer, powerPreference } = this.opts;
    this.gl = this.canvas.getContext('webgl2', { antialias: antialias !== false, alpha: false, preserveDrawingBuffer: preserveDrawingBuffer === true, powerPreference: powerPreference ?? 'high-performance' });
    if (!this.gl) throw new Error('WebGL 2 is not available.');
    this.resize(this.canvas.width || 300, this.canvas.height || 150);
    this._onLost = (e) => { e.preventDefault(); this.contextLost = true; this._forget(); };
    this._onRestored = () => {
      this.contextLost = false;
      this._upload();
      if (this._camera) this.render(this._camera, this._time);
    };
    this.canvas.addEventListener?.('webglcontextlost', this._onLost);
    this.canvas.addEventListener?.('webglcontextrestored', this._onRestored);
    this._program('plain', false); // a shader that does not compile must fail here, so the viewer can try the next backend
    this._upload();
    return this;
  }

  get _live() { return Boolean(this.gl && !this.contextLost); }

  _make(kind, owner = this._own) {
    const object = this.gl[`create${kind}`]();
    owner.push([kind, object]);
    return object;
  }

  _free(owner) {
    if (this._live) for (const [kind, object] of owner) this.gl[`delete${kind}`](object);
    owner.length = 0;
  }

  // --- programs ---

  _program(name, instanced, fieldGraph = null) {
    const key = `${name}:${instanced}:${fieldGraph?.hash ?? fieldGraph?.glsl ?? ''}`;
    let p = this._programs.get(key);
    if (p !== undefined) return p;
    const gl = this.gl, fields = fieldGraph ? extractFieldUniforms(fieldGraph) : [];
    const fragment = fieldGraph ? TEXTURE + SKY + LIGHT + SURFACE + FS_FIELD(fieldGraph.glsl, fields) : FRAGMENTS[name]?.() ?? SKY + FS_SKY;
    const id = this._make('Program'), shaders = [[gl.VERTEX_SHADER, name === 'sky' ? VS_SKY : vertexShader(instanced, name === 'water')], [gl.FRAGMENT_SHADER, HEAD + fragment]].map(([type, text]) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(id, s);
      return s;
    });
    gl.linkProgram(id);
    if (!gl.getProgramParameter(id, gl.LINK_STATUS) && !gl.isContextLost()) {
      const log = shaders.map((s) => gl.getShaderInfoLog(s)).join('') || gl.getProgramInfoLog(id);
      if (!fieldGraph) throw new Error(`The WebGL 2 "${name}" shader does not compile:\n${log}`);
      warnOnce(`A defineMaterial shader does not compile on WebGL 2, so its plain colour is drawn instead:\n${log}`);
      this._programs.set(key, null);
      return null;
    }
    for (const s of shaders) gl.deleteShader(s);
    p = { id, fields, at: {} };
    for (let i = gl.getProgramParameter(id, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
      const uniform = gl.getActiveUniform(id, i).name.replace('[0]', '');
      p.at[uniform] = gl.getUniformLocation(id, uniform);
    }
    gl.useProgram(id);
    for (const [unit, n] of Object.entries(UNITS)) if (p.at[unit]) gl.uniform1i(p.at[unit], n);
    this._programs.set(key, p);
    return p;
  }

  // --- scene to GL ---

  _buffer(owner, target, data) {
    const b = this._make('Buffer', owner);
    this.gl.bindBuffer(target, b);
    this.gl.bufferData(target, data, this.gl.STATIC_DRAW);
    return b;
  }

  _attribute(location, size, buffer, stride = 0, offset = 0, type = this.gl.FLOAT, divisor = 0) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, type, false, stride, offset);
    if (divisor) gl.vertexAttribDivisor(location, divisor);
  }

  _mesh(mesh) {
    let m = this._meshes.get(mesh);
    if (m) return m;
    const gl = this.gl, own = [], indices = mesh.indices instanceof Uint32Array ? mesh.indices : Uint32Array.from(mesh.indices);
    gl.bindVertexArray(null);
    const buffer = (data, Type = Float32Array) => (data ? this._buffer(own, gl.ARRAY_BUFFER, data instanceof Type ? data : Type.from(data)) : null);
    const vertices = packVertices(mesh), weights = mesh.weights ?? mesh.joints?.map((_, i) => Number(i % 4 === 0));
    m = {
      own, vertices, count: mesh.indexCount ?? indices.length, mode: TOPOLOGY[mesh.topology] ?? 4, targets: mesh.morphTargets ?? mesh.targets ?? [],
      radius: resolveBounds(mesh).radius, vbo: buffer(vertices), ibo: this._buffer(own, gl.ELEMENT_ARRAY_BUFFER, indices),
      joints: buffer(mesh.joints, Uint16Array), weights: buffer(mesh.joints && weights),
      colors: buffer(mesh.colors), colorSize: mesh.colors ? Math.round(mesh.colors.length / (mesh.positions.length / 3)) : 0, uvs1: buffer(mesh.uvs1),
    };
    m.vao = this._vao(own, m, m.vbo);
    this._meshes.set(mesh, m);
    return m;
  }

  _vao(owner, m, vbo, instances = null) {
    const gl = this.gl, vao = this._make('VertexArray', owner);
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
    for (const [location, size, offset] of [[0, 3, 0], [1, 3, 12], [2, 2, 24], [3, 4, 32]]) this._attribute(location, size, vbo, VERTEX_STRIDE_BYTES, offset);
    if (m.colors) this._attribute(8, m.colorSize, m.colors);
    if (m.uvs1) this._attribute(9, 2, m.uvs1);
    if (instances) for (let i = 0; i < 4; i++) this._attribute(4 + i, i < 3 ? 4 : 2, instances, 56, i * 16, gl.FLOAT, 1);
    else if (m.joints) {
      this._attribute(4, 4, m.joints, 0, 0, gl.UNSIGNED_SHORT);
      this._attribute(5, 4, m.weights);
    }
    gl.bindVertexArray(null);
    return vao;
  }

  _upload() {
    if (!this._live) return;
    for (const item of this._items) this._free(item.own);
    for (const m of this._meshes.values()) this._free(m.own);
    this._meshes.clear();
    this._items = [];
    this._bounds = null;
    (this.scene.skins ?? []).forEach((skin, i) => {
      const matrices = ArrayBuffer.isView(skin) ? skin : skin?.jointMatrices;
      if (matrices?.length) this._skinData.set(i, matrices);
    });
    for (const [index, matrices] of this._skinData) this._uploadSkin(index, matrices);
    (this.scene.objects ?? []).forEach((entry, i) => this._addObject(entry, i));
    (this.scene.scatterLayers ?? []).forEach((entry, i) => this._addScatter(entry, i));
    this._dropUnused();
  }

  _addObject(entry, index) {
    if (!entry?.mesh) return;
    const item = { ...readObject(this.scene, entry, index), own: [], gm: this._mesh(entry.mesh) };
    item.vao = item.gm.vao;
    this._place(item);
    this._dress(item);
    if (entry.morphWeights) this._morph(item);
    this._items.push(item);
  }

  _addScatter(entry, index) {
    if (!entry?.mesh) return;
    for (const group of readScatter(this.scene, entry, index)) {
      const item = { ...group, own: [], gm: this._mesh(entry.mesh) }, data = new Float32Array(group.instances.length * 14);
      group.instances.forEach(({ matrix: m, seed, bend }, i) => {
        for (let row = 0; row < 3; row++) for (let col = 0; col < 4; col++) data[i * 14 + row * 4 + col] = m[col * 4 + row];
        data[i * 14 + 12] = seed; data[i * 14 + 13] = bend;
      });
      item.count = group.instances.length;
      item.instances = true;
      this.gl.bindVertexArray(null);
      item.vao = this._vao(item.own, item.gm, item.gm.vbo, this._buffer(item.own, this.gl.ARRAY_BUFFER, data));
      this._dress(item);
      this._items.push(item);
    }
  }

  _place(item) {
    item.normals = normalMatrix(item.matrix);
    item.mirrored = isMirrored(item.matrix);
  }

  /** Read the material again: its numbers, image and shader. */
  _dress(item) {
    Object.assign(item, describe(this.scene, item.entry, item.index, item.recordMaterial));
    item.image = this._texture(item);
    item.graph = item.material.fieldGraph?.glsl ? item.material.fieldGraph : null;
    item.look = null; // packed when drawn, because the image may still be loading
  }

  _texture(item) {
    const source = openTexture(this.backend, this.scene, item);
    if (!source) return null;
    if (this._textures.has(source.key)) return this._textures.get(source.key);
    const gl = this.gl, image = { own: [], ready: false };
    this._textures.set(source.key, image);
    const upload = (pixels) => {
      if (!this._live || this._textures.get(source.key) !== image) return; // dropped while it was loading
      const format = source.srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8;
      image.tex = this._make('Texture', image.own);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, image.tex);
      if (pixels === source.rgba) gl.texImage2D(gl.TEXTURE_2D, 0, format, source.width, source.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      else gl.texImage2D(gl.TEXTURE_2D, 0, format, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      image.ready = true;
      for (const other of this._items) if (other.image === image) other.look = null;
    };
    const ready = source.rgba ?? source.bitmap;
    if (ready) upload(ready);
    else this._loading.push(source.load().then(upload).catch((error) => source.fail(error?.message ?? String(error))));
    return image;
  }

  whenTexturesReady() { return Promise.all(this._loading.splice(0)).then(() => {}); }

  _uploadSkin(index, matrices) {
    const gl = this.gl, joints = Math.floor(matrices.length / 16), data = matrices instanceof Float32Array ? matrices : Float32Array.from(matrices);
    let skin = this._skins.get(index);
    gl.activeTexture(gl.TEXTURE0 + UNITS.jt);
    if (!skin) {
      skin = { tex: this._make('Texture'), joints: 0 };
      this._skins.set(index, skin);
    }
    gl.bindTexture(gl.TEXTURE_2D, skin.tex);
    if (skin.joints === joints) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, joints * 4, 1, gl.RGBA, gl.FLOAT, data);
    else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, joints * 4, 1, 0, gl.RGBA, gl.FLOAT, data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      skin.joints = joints;
    }
  }

  /** `ref` is the index of a skin, or the id of an object that wears one. */
  updateSkinMatrices(ref, matrices) {
    const index = typeof ref === 'number' ? ref : this._find(ref, 'updateSkinMatrices')?.skinIndex ?? null;
    if (index === null || !matrices?.length) return false;
    this._skinData.set(index, matrices);
    if (this._live) this._uploadSkin(index, matrices);
    return true;
  }

  /** Move the vertices of one object towards its targets. The mesh may be shared, so the object gets its own vertex buffer. */
  _morph(item) {
    const { vertices, targets } = item.gm, weights = item.entry.morphWeights, out = vertices.slice(), gl = this.gl;
    targets.forEach((target, t) => {
      const w = weights[t] ?? 0;
      if (w === 0) return;
      for (const [deltas, at] of [[target.positions, 0], [target.normals, 3]]) {
        if (deltas) for (let i = 0; i < deltas.length; i++) out[Math.floor(i / 3) * VERTEX_STRIDE_FLOATS + at + (i % 3)] += deltas[i] * w;
      }
    });
    gl.bindVertexArray(null);
    if (item.morphed) {
      gl.bindBuffer(gl.ARRAY_BUFFER, item.morphed);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, out);
    } else {
      item.morphed = this._buffer(item.own, gl.ARRAY_BUFFER, out);
      item.vao = this._vao(item.own, item.gm, item.morphed);
    }
  }

  _changed(what, target, patch) {
    if (what === 'scene') this._skinData.clear();
    if (what !== 'material' && what !== 'morph') this._bounds = null;
    if (!this._live) return;
    if (what === 'scene') { this._upload(); return; }
    const mine = this._items.filter((item) => item.entry === target);
    if (what === 'transform') {
      for (const item of mine) { item.matrix = Float32Array.from(target.matrix); this._place(item); }
    } else if (what === 'morph') {
      for (const item of mine) this._morph(item);
    } else if (what === 'material') {
      // The same canvas may hold a new picture, so an image that is set again is uploaded again.
      const again = patch?.baseColorTexture == null ? null : openTexture(this.backend, this.scene, { id: target.material.id, material: patch });
      const old = this._textures.get(again?.key);
      if (old) {
        this._free(old.own);
        this._textures.delete(again.key);
        for (const item of this._items) if (item.image === old) { item.image = this._texture(item); item.look = null; }
      }
      if (target.entry?.records) this._redo(target.entry); // its records may name another material now
      for (const item of this._items) if (item.raw === target.material || item.entry === target.entry) this._dress(item);
      this._dropUnused();
    } else if (what !== 'visible') this._redo(target); // mesh, added, removed
  }

  _redo(entry) {
    this._items = this._items.filter((item) => item.entry !== entry || this._free(item.own));
    const at = (this.scene.objects ?? []).indexOf(entry), layer = (this.scene.scatterLayers ?? []).indexOf(entry);
    if (at >= 0) this._addObject(entry, at);
    if (layer >= 0) this._addScatter(entry, layer);
    this._dropUnused();
  }

  _dropUnused() {
    const used = new Set(this._items.flatMap((item) => [item.gm, item.image]));
    for (const cache of [this._meshes, this._textures]) {
      for (const [key, value] of cache) if (!used.has(value)) { this._free(value.own); cache.delete(key); }
    }
  }

  // --- drawing ---

  _target(width, height, internal, format, type, attachment, parameters = []) {
    const gl = this.gl, tex = this._make('Texture'), fbo = this._make('Framebuffer');
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, null);
    for (const [name, value] of [['MIN_FILTER', gl.NEAREST], ['MAG_FILTER', gl.NEAREST], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE], ...parameters]) gl.texParameteri(gl.TEXTURE_2D, gl[`TEXTURE_${name}`], value);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, attachment, gl.TEXTURE_2D, tex, 0);
    gl.bindTexture(gl.TEXTURE_2D, null); // drawing into a texture that is still bound for reading is an error
    return { tex, fbo };
  }

  /** One map over the scene, or over what the camera looks at when the scene is large. shadowRange sets the distance by hand. */
  _sunView(cam) {
    const env = this.environment, b = (this._bounds ??= resolveBounds(this.scene, { excludeWater: true })), sun = env.sunDir;
    let radius = Math.max(b.radius * 1.15, 0.08), center = b.center;
    if (env.shadowRange > 0) radius = Math.max(0.08, env.shadowRange * 1.4);
    else if (b.radius > 120) {
      const reach = vec3.len(vec3.sub(cam.target ?? b.center, cam.eye)), v = cam.view;
      radius = clamp(reach * 1.85, 70, 180);
      center = vec3.add(cam.eye, vec3.scale([-v[2], -v[6], -v[10]], Math.min(reach, radius * 0.65)));
    }
    const far = radius * 6, from = vec3.add(center, vec3.scale(sun, far / 2)), up = Math.abs(sun[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
    const texel = 2 * radius / this.shadowSize;
    return { matrix: mat4.multiply(mat4.orthoGL(-radius, radius, -radius, radius, 0, far), mat4.lookAt(from, center, up)), shift: [texel * 1.5, texel * 1.5 / far, 1 / this.shadowSize] };
  }

  _draw(item, name, frame, back = false) {
    const gl = this.gl, p = (name === 'plain' && item.graph && this._program('field', item.instances, item.graph)) || this._program(name, item.instances), at = p.at, m = item.material;
    gl.useProgram(p.id);
    if (p.frame !== frame) {
      p.frame = frame;
      gl.uniformMatrix4fv(at.VP, false, frame.viewProj);
      gl.uniform4fv(at.E, frame.data);
      if (at.A) gl.uniform1i(at.A, frame.aov);
      if (at.LM) { gl.uniformMatrix4fv(at.LM, false, frame.sun.matrix); gl.uniform3fv(at.ST, frame.sun.shift); }
      if (at.px) gl.uniform2f(at.px, 1 / this.width, 1 / this.height);
    }
    const image = item.image?.ready ? item.image : null;
    gl.uniform4fv(at.M, (item.look ??= packMaterial(m, image)));
    gl.uniform1ui(at.pid, item.pickId);
    gl.uniform4f(at.far, item.maxDistance ?? 0, item.gm.radius, 0, m.windFreq);
    if (at.back) gl.uniform1i(at.back, Number(back));
    if (p.fields.length) {
      const data = new Float32Array(p.fields.length * 4);
      p.fields.forEach((f, i) => { const v = m.uniforms?.[f.name] ?? f.defaultValue ?? 0; data.set(typeof v === 'object' ? v : [Number(v)], i * 4); });
      gl.uniform4fv(at.U, data);
    }
    if (image) {
      const wrap = [gl.REPEAT, gl.CLAMP_TO_EDGE, gl.MIRRORED_REPEAT];
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, image.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap[m.wrapS]);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap[m.wrapT]);
    }
    if (!item.instances) {
      const skin = item.gm.joints ? this._skins.get(item.entry.skinIndex ?? 0) : null;
      gl.uniformMatrix4fv(at.W, false, item.matrix);
      gl.uniformMatrix3fv(at.NM, false, item.normals);
      gl.uniform1i(at.joints, skin?.joints ?? 0);
      gl.uniform1f(at.shaded, Number(item.receiveShadow));
      if (skin) { gl.activeTexture(gl.TEXTURE0 + UNITS.jt); gl.bindTexture(gl.TEXTURE_2D, skin.tex); }
    }
    if (name !== 'glass' && isTwoSided(item)) gl.disable(gl.CULL_FACE); else gl.enable(gl.CULL_FACE);
    gl.cullFace(back ? gl.FRONT : gl.BACK);
    gl.frontFace(item.mirrored ? gl.CW : gl.CCW);
    gl.bindVertexArray(item.vao);
    const instances = item.instances ? item.count : 1;
    if (item.instances) gl.drawElementsInstanced(item.gm.mode, item.gm.count, gl.UNSIGNED_INT, 0, instances);
    else gl.drawElements(item.gm.mode, item.gm.count, gl.UNSIGNED_INT, 0);
    const n = this._counts;
    n.drawCalls++;
    n.triangles += Math.floor(item.gm.count / 3) * instances;
    n.instances += instances;
  }

  render(camera, time = 0) {
    if (!this._live) return false;
    const gl = this.gl, started = performance.now(), aov = AOV_MODES[this.aovMode], strength = this.shadowSize > 0 ? this.environment.shadowStrength : 0;
    this._camera = camera;
    this._time = time;
    this._counts = { drawCalls: 0, triangles: 0, instances: 0 };
    gl.vertexAttrib4f(8, 1, 1, 1, 1); // meshes without vertex colours are white
    const visible = this._items.filter((item) => item.entry.visible !== false), sun = this._sunView(camera);
    const data = packFrame(this.environment, camera, time, strength);
    gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);

    if (strength > 0 && aov === 0) {
      const size = this.shadowSize;
      if (!this._shadow) {
        this._shadow = this._target(size, size, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.DEPTH_ATTACHMENT,
          [['COMPARE_MODE', gl.COMPARE_REF_TO_TEXTURE], ['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR]]);
      }
      gl.activeTexture(gl.TEXTURE0 + UNITS.sm);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._shadow.fbo);
      gl.viewport(0, 0, size, size);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      const frame = { viewProj: sun.matrix, data };
      for (const item of visible) if (item.castShadow && isSolid(item)) this._draw(item, 'shadow', frame);
      gl.activeTexture(gl.TEXTURE0 + UNITS.sm);
      gl.bindTexture(gl.TEXTURE_2D, this._shadow.tex);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const frame = { viewProj: camera.viewProjGL, data, aov, sun };
    for (const item of visible) if (isSolid(item)) this._draw(item, 'plain', frame);
    this._drawSky(frame, camera);
    for (const item of visible) if (item.layer === 'water') this._draw(item, 'water', frame);

    const eye = camera.eye, away = (item) => { const m = item.matrix; return m ? (m[12] - eye[0]) ** 2 + (m[13] - eye[1]) ** 2 + (m[14] - eye[2]) ** 2 : 0; };
    const sorted = (layer) => visible.filter((item) => item.layer === layer).sort((a, b) => away(b) - away(a));
    gl.depthMask(false);
    const glass = sorted('glass');
    if (glass.length && aov === 0) this._copyPicture();
    for (const item of glass) {
      if (aov === 0) this._draw(item, 'glass', frame, true);
      this._draw(item, 'glass', frame);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    for (const item of sorted('wboit')) this._draw(item, 'plain', frame);
    gl.depthMask(true);
    gl.bindVertexArray(null);
    this._frameTimeMs = performance.now() - started;
    return true;
  }

  _drawSky(frame, camera) {
    const gl = this.gl, p = this._program('sky', false), half = Math.tan(camera.fovY / 2);
    gl.useProgram(p.id);
    gl.uniform4fv(p.at.E, frame.data);
    gl.uniform1i(p.at.A, frame.aov);
    gl.uniform2f(p.at.px, half * this.width / this.height, half);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(null);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._counts.drawCalls++;
  }

  _copyPicture() {
    const gl = this.gl;
    this._backdrop ??= { own: [] };
    const b = this._backdrop;
    gl.activeTexture(gl.TEXTURE0 + UNITS.bg);
    if (b.width !== this.width || b.height !== this.height) {
      this._free(b.own);
      Object.assign(b, { tex: this._make('Texture', b.own), width: this.width, height: this.height });
      gl.bindTexture(gl.TEXTURE_2D, b.tex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGB8, this.width, this.height);
      for (const name of ['WRAP_S', 'WRAP_T']) gl.texParameteri(gl.TEXTURE_2D, gl[`TEXTURE_${name}`], gl.CLAMP_TO_EDGE);
    }
    gl.bindTexture(gl.TEXTURE_2D, b.tex);
    gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, this.width, this.height);
  }

  /** Draw one pixel of ids and world positions. */
  async pickAt(x, y, camera = this._camera) {
    const px = clamp(Math.floor(x || 0), 0, this.width - 1), py = clamp(Math.floor(y || 0), 0, this.height - 1);
    if (!this._live || !camera) return this._hit(px, py);
    const gl = this.gl;
    if (!this._pick) {
      this._pick = this._target(1, 1, gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, gl.COLOR_ATTACHMENT0);
      const depth = this._make('Renderbuffer');
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, 1, 1);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    }
    this._counts = { drawCalls: 0, triangles: 0, instances: 0 };
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._pick.fbo);
    gl.viewport(-px, py + 1 - this.height, this.width, this.height);
    gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    gl.clearBufferuiv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);
    const frame = { viewProj: camera.viewProjGL, data: packFrame(this.environment, camera, this._time ?? 0, 0) }, out = new Uint32Array(4);
    for (const item of this._items) if (item.entry.visible !== false) this._draw(item, 'pick', frame);
    gl.readPixels(0, 0, 1, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    return this._hit(px, py, this._items.find((item) => item.pickId === out[0]), { worldPos: Array.from(new Float32Array(out.buffer, 4, 3)) });
  }

  getTelemetry() { return { ...super.getTelemetry(), ...this._counts, contextLost: this.contextLost }; }

  dispose() {
    if (!this.gl) return;
    this.canvas.removeEventListener?.('webglcontextlost', this._onLost);
    this.canvas.removeEventListener?.('webglcontextrestored', this._onRestored);
    for (const owner of [this._own, ...[...this._items, ...this._meshes.values(), ...this._textures.values(), this._backdrop].map((o) => o?.own ?? [])]) this._free(owner);
    // Browsers keep few contexts alive, so give this one back when the canvas goes away with the viewer.
    if (this.opts.ownsCanvas !== false) this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    this._forget();
    this.gl = this._camera = null;
  }
}
