// @gelatin/engine/viewer/webgl2 — Lean WebGL 2 Cinema Compatibility Renderer
import { mat4, stablePickId, VERTEX_STRIDE_FLOATS, VERTEX_STRIDE_BYTES } from '../core/index.mjs';
import { resolveExternalTexSource } from '../gpu/pbr-baker.mjs';
import { resolveBounds } from './camera.mjs';
import { normalizeEnvironment, normalizeMaterial, resolveMaterialForObject, unpackCompactScatter } from './software.mjs';

export const WEBGL2_AOV_MODES = Object.freeze({ beauty: 0, albedo: 1, normal: 2, roughness: 3, curvature: 4, cavity: 5, depth: 6, pickId: 7 });
const AOV_NAMES = ['beauty', 'albedo', 'normal', 'roughness', 'curvature', 'cavity', 'depth', 'pickId'];
const LAYER_CODES = { opaque: 0, cutout: 1, water: 2, glass: 3, wboit: 4 };

const GLSL_SKY = `vec3 agx(vec3 c){
const mat3 m1=mat3(.84248,.04233,.04238,.07843,.87847,.07843,.07922,.07917,.87914),m2=mat3(1.19688,-.0529,-.05297,-.09802,1.1519,-.09804,-.09903,-.09896,1.15107);
vec3 v=clamp((log2(max(m1*max(c,vec3(0.)),vec3(1e-6)))+12.47393)/16.5,0.,1.),v2=v*v,v4=v2*v2;
return clamp(m2*(15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+.4298*v2+.1191*v-.00232),0.,1.);}
vec3 l2s(vec3 c){c=clamp(c,0.,1.);return mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(vec3(.0031308),c));}
vec3 sky(vec3 d,vec3 sd,vec3 sc,float si,vec3 sz,vec3 sh,vec3 gc,float cy){
d=normalize(d);
if(cy>.5){vec3 c=mix(mix(gc,sh,smoothstep(-.38,.72,d.y)),sz,smoothstep(.15,.95,d.y)*.65);return c+vec3(smoothstep(.75,.96,d.y)*.25+smoothstep(.82,.97,dot(d,normalize(sd)))*.35);}
if(d.y>=0.){float s=max(0.,dot(d,normalize(sd)));return mix(sz,sh,pow(1.-clamp(d.y,0.,1.),3.2))+sc*(pow(s,10.)*.42+pow(s,84.)*.95+smoothstep(.9988,.9997,s)*5.)*(si*.32);}
return mix(sh,gc,pow(clamp(-d.y,0.,1.),.55));}`;

const SKY_VS = `#version 300 es\nprecision highp float;out vec2 v_n;void main(){vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);v_n=p;gl_Position=vec4(p,.99999,1.);}`;
const SKY_FS = `#version 300 es\nprecision highp float;precision highp int;in vec2 v_n;out vec4 fc;
uniform mat4 u_ivp;uniform vec3 u_e,u_sd,u_sc,u_sz,u_sh,u_gc;uniform float u_si,u_cy,u_ex;uniform int u_av;
${GLSL_SKY}
void main(){if(u_av!=0){fc=vec4(.055,.062,.085,1.);return;}vec4 f=u_ivp*vec4(v_n,1.,1.);vec3 wf=f.xyz/max(abs(f.w),1e-6)*sign(f.w);fc=vec4(agx(sky(normalize(wf-u_e),u_sd,u_sc,u_si,u_sz,u_sh,u_gc,u_cy)*u_ex),1.);}`;

const G_INST = `layout(location=4)in vec4 i0;layout(location=5)in vec4 i1;layout(location=6)in vec4 i2;layout(location=7)in vec4 im;\n`;
const G_SKIN = `layout(location=4)in vec4 aj;layout(location=5)in vec4 aw;\nuniform int u_sk;uniform mat4 u_j[64];\n`;
const G_SKIN_M = `float ws=aw.x+aw.y+aw.z+aw.w;if(ws>1e-5){float iw=1./ws;mat4 sm=u_j[clamp(int(aj.x+.5),0,63)]*(aw.x*iw)+u_j[clamp(int(aj.y+.5),0,63)]*(aw.y*iw)+u_j[clamp(int(aj.z+.5),0,63)]*(aw.z*iw)+u_j[clamp(int(aj.w+.5),0,63)]*(aw.w*iw);`;
const G_WU = `uniform mat4 u_m;uniform float u_t,u_ws;uniform vec3 u_wd;`;
const G_WA = `if(aa.z>.001&&u_ws>.001){float ph=u_t*2.2+sd*1.73+wp.x*.65+wp.z*.45,dp=(sin(ph)*.7+sin(ph*2.13+.9)*.3)*aa.z*u_ws*bd*.28;wp.xz+=u_wd.xz*dp;`;

const buildMainVS = (inst) => `#version 300 es
precision highp float;precision highp int;
layout(location=0)in vec3 ap;layout(location=1)in vec3 an;layout(location=2)in vec2 au;layout(location=3)in vec4 aa;
${inst ? G_INST : G_SKIN}uniform mat4 u_vp;${G_WU}uniform mat3 u_nm;uniform int u_ly;uniform float u_pid;
out vec3 vp,vn;out vec2 vu;out vec4 va;out float vd,vpid,vtv;
void gerst(inout vec3 p,inout vec3 n,float t){
vec2 xz=p.xz;vec3 dp=vec3(0.),tg=vec3(1.,0.,0.),bn=vec3(0.,0.,1.);
vec4 w[4];w[0]=vec4(.86,.5,.065,1.55);w[1]=vec4(-.42,.9,.045,2.35);w[2]=vec4(.32,-.94,.03,3.6);w[3]=vec4(-.92,-.38,.018,5.4);
for(int i=0;i<4;i++){vec2 dr=normalize(w[i].xy);float st=w[i].z,k=w[i].w,f=k*(dot(dr,xz)-sqrt(9.8/k)*t*.55),a=st/k,sf=sin(f),cf=cos(f);
dp+=vec3(dr.x*a*cf,a*sf,dr.y*a*cf);tg+=vec3(-dr.x*dr.x*st*sf,dr.x*st*cf,-dr.x*dr.y*st*sf);bn+=vec3(-dr.x*dr.y*st*sf,dr.y*st*cf,-dr.y*dr.y*st*sf);}
p+=dp;n=normalize(cross(bn,tg));}
void main(){
vec3 wp,wn;float sd=0.,bd=1.;
${inst ? `vec4 lp=vec4(ap,1.);wp=vec3(dot(i0,lp),dot(i1,lp),dot(i2,lp));mat3 m3=mat3(i0.x,i1.x,i2.x,i0.y,i1.y,i2.y,i0.z,i1.z,i2.z);wn=normalize((abs(determinant(m3))>1e-8?transpose(inverse(m3)):mat3(1.))*an);sd=im.x;bd=im.y;vpid=im.z>.5?im.z:u_pid;vtv=im.w;` : `vec3 lp=ap,ln=an;if(u_sk!=0){${G_SKIN_M}lp=(sm*vec4(lp,1.)).xyz;ln=normalize(mat3(sm)*ln);}}wp=(u_m*vec4(lp,1.)).xyz;wn=normalize(u_nm*ln);vpid=u_pid;vtv=0.;`}
if(u_ly==2){gerst(wp,wn,u_t);}else ${G_WA}wp.y-=abs(dp)*.14;}
vec4 cl=u_vp*vec4(wp,1.);vp=wp;vn=wn;vu=au;va=aa;vd=max(cl.w,1e-4);gl_Position=cl;}`;

function buildMainFS(fieldGlsl = null) {
  const cf = fieldGlsl ? String(fieldGlsl).replace(/^\s*#version[^\n]*\n?/gm, '').replace(/^\s*precision\s+[^;]+;\s*\n?/gm, '') : '';
  const hf = Boolean(cf && /\bg4_eval_material\b/.test(cf));
  let fb = `vec3 tc=u_hb>1.5?texture(u_bt,vu).rgb:(u_hb>.5?pow(max(texture(u_bt,vu).rgb,vec3(0.)),vec3(2.2)):vec3(1.));
vec3 alb=u_al*tc*(1.+vtv*vec3(.12,.16,.06));float ew=clamp(cv*1.35,0.,1.)*u_cw;vec3 bc=mix(alb,u_ec,ew);
float rg=clamp(u_rg-ew*.12,.04,1.),mt=clamp(u_mt,0.,1.),mc=u_cc,ao=1.-(1.-cav)*u_cd*u_ao;vec3 me=u_em;`;
  if (hf) {
    const hCam = /\bcameraPos\s*;/.test(cf), hU = /\bstruct\s+G4FieldUniforms\b/.test(cf), hAo = /\bao\s*;/.test(cf);
    const hNo = /\bnormalOffset\s*;/.test(cf), hH = /\bheight\s*;/.test(cf), hEm = /\bemissive\s*;/.test(cf), hCo = /\bclearcoat\s*;/.test(cf);
    fb = `G4FieldInput fi;fi.pos=vp;fi.normal=N;fi.uv=vu;fi.time=u_t;fi.curvature=cv;fi.cavity=cav;fi.thickness=th;${hCam ? 'fi.viewDir=normalize(u_e-vp);fi.cameraPos=u_e;' : ''}
${hU ? 'G4FieldUniforms g4u;G4MaterialOut fo=g4_eval_material(fi,g4u);' : 'G4MaterialOut fo=g4_eval_material(fi);'}
${hH ? 'vec3 dx=dFdx(vp),dy=dFdy(vp),r1=cross(dy,N),r2=cross(N,dx);float dh=dot(dx,r1);if(abs(dh)>1e-10)N=normalize(N-((dFdx(fo.height)*r1+dFdy(fo.height)*r2)/dh)*.35);' : ''}
${hNo ? 'N=normalize(N+fo.normalOffset);' : ''}
vec3 bc=max(fo.color,vec3(0.));float ew=0.,rg=clamp(fo.roughness,.04,1.),mt=clamp(fo.metallic,0.,1.);
float mc=${hCo ? 'max(u_cc,clamp(fo.clearcoat,0.,1.))' : 'u_cc'};vec3 me=${hEm ? 'max(fo.emissive,vec3(0.))' : 'u_em'};
float ao=clamp((1.-(1.-cav)*u_cd*.45*u_ao)${hAo ? '*clamp(fo.ao,.05,1.)' : ''},.08,1.);`;
  }
  return `#version 300 es
precision highp float;precision highp int;
in vec3 vp,vn;in vec2 vu;in vec4 va;in float vd,vpid,vtv;out vec4 fc;
uniform vec3 u_e,u_sd,u_sc,u_sz,u_sh,u_gc,u_fc,u_al,u_em,u_ec,u_ac;
uniform float u_nr,u_fr,u_t,u_si,u_fd,u_ai,u_ex,u_cy,u_hs,u_hb,u_rg,u_mt,u_ao,u_cw,u_cd,u_an,u_ar,u_cc,u_cr,u_ir,u_tr,u_op,u_th,u_ss;
uniform int u_av,u_ly,u_gp;uniform sampler2D u_sm,u_bt;uniform mat4 u_lvp;uniform vec2 u_sts;
const float PI=3.14159265;${GLSL_SKY}${hf ? `\n${cf}\n` : ''}
float dG(float nh,float r){float a=r*r,a2=a*a,d=nh*nh*(a2-1.)+1.;return a2/max(PI*d*d,1e-6);}
float dGA(vec3 N,vec3 H,vec3 T,vec3 B,float ax,float ay){float th=dot(T,H),bh=dot(B,H),nh=max(dot(N,H),0.),d=(th*th)/(ax*ax)+(bh*bh)/(ay*ay)+nh*nh;return 1./max(PI*ax*ay*d*d,1e-6);}
float gS(float nv,float nl,float r){float k=(r+1.)*(r+1.)*.125;return(nv/max(nv*(1.-k)+k,1e-5))*(nl/max(nl*(1.-k)+k,1e-5));}
vec3 fS(float c,vec3 F){return F+(1.-F)*pow(clamp(1.-c,0.,1.),5.);}
float shd(vec3 p,vec3 N,vec3 L){if(u_hs<.5)return 1.;float b=max(.0025*(1.-max(dot(N,L),0.)),.0008);vec4 lp=u_lvp*vec4(p+N*.015,1.);vec3 pr=(lp.xyz/max(abs(lp.w),1e-6))*.5+.5;
if(pr.x<=.01||pr.x>=.99||pr.y<=.01||pr.y>=.99||pr.z>1.)return 1.;float v=0.;vec2 o[4];o[0]=vec2(-.75,-.75);o[1]=vec2(.75,-.75);o[2]=vec2(-.75,.75);o[3]=vec2(.75,.75);
for(int i=0;i<4;i++)v+=(pr.z-b<=texture(u_sm,pr.xy+o[i]*u_sts).r)?1.:0.;return v*.25;}
vec3 pidC(float f){uint p=uint(max(0.,floor(f+.5)));if(p==0u)return vec3(.05,.06,.08);uint h=(p^2654435769u)*73244475u;return vec3(float(64u+(h&191u)),float(64u+((h>>8u)&191u)),float(64u+((h>>16u)&191u)))/255.;}
void main(){
vec3 N=normalize(vn);if(!gl_FrontFacing)N=-N;
if(u_ly==2){float r1=cos(vp.x*5.2+vp.z*2.9+u_t*2.6)*.032,r2=cos(vp.x*-3.8+vp.z*6.4-u_t*3.1)*.025,r3=sin(vp.x*11.-vp.z*9.5+u_t*4.2)*.012;N=normalize(N+vec3(r1+r2+r3,0.,r1*.7-r2*1.1+r3));}
float cv=clamp(va.x,0.,1.),cav=clamp(va.y,0.,1.),th=max(.05,va.w*u_th);
${fb}
if(u_av==1){fc=vec4(l2s(bc),1.);return;}if(u_av==2){fc=vec4(N*.5+.5,1.);return;}if(u_av==3){fc=vec4(vec3(rg),1.);return;}
if(u_av==4){fc=vec4(vec3(cv),1.);return;}if(u_av==5){fc=vec4(vec3(cav),1.);return;}
if(u_av==6){fc=vec4(vec3(clamp(1.-log(1.+max(0.,vd-u_nr))/log(1.+max(1.,u_fr-u_nr)),0.,1.)),1.);return;}if(u_av==7){fc=vec4(pidC(vpid),1.);return;}
vec3 V=normalize(u_e-vp),L=normalize(u_sd),H=normalize(V+L),R=reflect(-V,N);
float nv=max(dot(N,V),.001),nl=max(dot(N,L),0.),nh=max(dot(N,H),0.),vh=max(dot(V,H),0.);
vec3 eR=sky(R,u_sd,u_sc,u_si,u_sz,u_sh,u_gc,u_cy),hm=mix(u_gc,u_sh,N.y*.5+.5),eS=mix(eR,hm,rg*rg*.82);
float f0=pow((u_ir-1.)/(u_ir+1.),2.);vec3 F0=mix(vec3(f0),bc,mt),F=fS(vh,F0);float D;
if(u_an>.005){vec3 T0=normalize(cross(abs(N.y)<.99?vec3(0.,1.,0.):vec3(1.,0.,0.),N)),B0=cross(N,T0);float ca=cos(u_ar),sa=sin(u_ar),a=rg*rg,as=sqrt(1.-.9*u_an);D=dGA(N,H,T0*ca+B0*sa,-T0*sa+B0*ca,max(.002,a/as),max(.002,a*as));}else D=dG(nh,rg);
vec3 sp=(D*gS(nv,nl,rg)*F)/max(4.*nv*nl,.001),cS=vec3(0.);float cA=1.;
if(mc>.005){float cr=clamp(u_cr,.04,1.),cF=.04+.96*pow(1.-vh,5.);cS=vec3(mc*dG(nh,cr)*gS(nv,nl,cr)*cF/max(4.*nv*nl,.001));cA=1.-mc*(.04+.96*pow(1.-nv,5.));}
float sh=shd(vp,N,L),nf=max(dot(N,normalize(vec3(-L.x,.35,-L.z))),0.);vec3 sR=u_sc*u_si,kD=(vec3(1.)-F)*(1.-mt);
if(u_gp>0){
vec3 ab=exp(-th*(vec3(1.)-u_ac)*1.45);float fr=clamp(f0+(1.-f0)*pow(1.-nv,5.),0.,1.);vec3 gc;float al;
if(u_gp==1){gc=u_ac*eS*.55+sp*sR*.35;al=clamp((1.-u_tr*.72)*.5+fr*.35,.08,.65);}
else{gc=mix(mix(u_ac,vec3(1.),.35)*ab*hm*.45,eR*(.95+.25*mc)+(sp+cS)*sR*nl*1.35,clamp(fr+.14,0.,1.))+vec3(ew*.25);al=clamp(mix(1.-u_tr*.78,.94,fr)+length(sp)*.06,.14,.96);}
if(u_fd>0.)gc=mix(gc,u_fc,1.-exp(-u_fd*vd));fc=vec4(agx(gc*u_ex),al);return;}
vec3 col;
if(u_ly==2){col=mix(mix(bc*vec3(.08,.22,.32),bc*vec3(.45,.85,.92),clamp(nl*.65+.2,0.,1.)),eR,clamp(.02+.98*pow(1.-nv,5.),0.,1.))+sp*sR*nl*(.65+.35*sh)*1.35+vec3(smoothstep(.08,.22,vp.y)*.25);}
else{vec3 eF=F0+(max(vec3(1.-rg),F0)-F0)*pow(clamp(1.-nv,0.,1.),5.);
col=(kD*bc/PI+sp)*sR*nl*sh*cA+cS*sR*nl*sh+(bc/PI)*(1.-mt)*u_sh*.32*nf*ao+(1.-eF)*(1.-mt)*bc*hm*u_ai*ao+eS*eF*(1.-rg*.65)*ao
+(mc>.005?eR*(.04+.96*pow(1.-nv,5.))*mc*(1.-u_cr*.7)*ao:vec3(0.))+(u_ss>.005?bc*sR*u_ss*(pow(clamp(dot(V,-L+N*.35),0.,1.),3.)*.65+.12)*(.4+.6*sh):vec3(0.))
+u_ec*ew*(.12+.3*pow(1.-nv,3.))*ao+me;}
if(u_fd>0.)col=mix(col,u_fc,1.-exp(-u_fd*vd));fc=vec4(agx(col*u_ex),u_op);}`;
}

const MAIN_FS = buildMainFS(null);
const buildShPkVS = (inst, pk) => `#version 300 es
precision highp float;layout(location=0)in vec3 ap;layout(location=3)in vec4 aa;
${inst ? G_INST : G_SKIN}uniform mat4 ${pk ? 'u_vp' : 'u_lvp'};${G_WU}${pk ? 'uniform float u_pid;flat out uint vpid;' : ''}
void main(){vec3 wp;float sd=0.,bd=1.;
${inst ? `vec4 lp=vec4(ap,1.);wp=vec3(dot(i0,lp),dot(i1,lp),dot(i2,lp));sd=im.x;bd=im.y;${pk ? 'vpid=uint(max(0.,floor((im.z>.5?im.z:u_pid)+.5)));' : ''}` : `vec3 lp=ap;if(u_sk!=0){${G_SKIN_M}lp=(sm*vec4(lp,1.)).xyz;}}wp=(u_m*vec4(lp,1.)).xyz;${pk ? 'vpid=uint(max(0.,floor(u_pid+.5)));' : ''}`}
${G_WA}}gl_Position=${pk ? 'u_vp' : 'u_lvp'}*vec4(wp,1.);}`;
const SHD_FS = `#version 300 es\nprecision highp float;\nvoid main(){}`;
const PCK_FS = `#version 300 es\nprecision highp float;flat in uint vpid;out vec4 fc;void main(){fc=vec4(float(vpid&255u),float((vpid>>8u)&255u),float((vpid>>16u)&255u),255.)/255.;}`;

const MAIN_U = 'u_vp u_m u_nm u_t u_ly u_ws u_wd u_pid u_sk u_j u_bt u_hb u_e u_nr u_fr u_av u_gp u_sd u_sc u_si u_sz u_sh u_gc u_fc u_fd u_ai u_ex u_cy u_sm u_lvp u_hs u_sts u_al u_rg u_mt u_em u_ao u_cw u_ec u_cd u_an u_ar u_cc u_cr u_ir u_tr u_op u_th u_ac u_ss'.split(' ');
const SKY_U = 'u_ivp u_e u_sd u_sc u_si u_sz u_sh u_gc u_cy u_ex u_av'.split(' ');
const SHD_U = 'u_lvp u_m u_t u_ws u_wd u_sk u_j'.split(' ');
const PCK_U = 'u_vp u_m u_t u_ws u_wd u_pid u_sk u_j'.split(' ');

function normMat3(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8], a10 = m[1], a11 = m[5], a12 = m[9], a20 = m[2], a21 = m[6], a22 = m[10];
  const c00 = a11 * a22 - a12 * a21, c01 = -(a10 * a22 - a12 * a20), c02 = a10 * a21 - a11 * a20;
  const c10 = -(a01 * a22 - a02 * a21), c11 = a00 * a22 - a02 * a20, c12 = -(a00 * a21 - a01 * a20);
  const c20 = a01 * a12 - a02 * a11, c21 = -(a00 * a12 - a02 * a10), c22 = a00 * a11 - a01 * a10;
  const det = a00 * c00 + a01 * c01 + a02 * c02, iv = Math.abs(det) > 1e-12 ? 1 / det : 1;
  return new Float32Array([c00 * iv, c10 * iv, c20 * iv, c01 * iv, c11 * iv, c21 * iv, c02 * iv, c12 * iv, c22 * iv]);
}

function packMesh(mesh) {
  const pos = mesh.positions, nrm = mesh.normals, uv = mesh.uvs, attr = mesh.attributes;
  const vc = mesh.vertexCount ?? Math.floor(pos.length / 3), verts = new Float32Array(vc * VERTEX_STRIDE_FLOATS);
  for (let v = 0; v < vc; v++) {
    const d = v * VERTEX_STRIDE_FLOATS;
    verts[d] = pos[v * 3]; verts[d + 1] = pos[v * 3 + 1]; verts[d + 2] = pos[v * 3 + 2];
    if (nrm) { verts[d + 3] = nrm[v * 3]; verts[d + 4] = nrm[v * 3 + 1]; verts[d + 5] = nrm[v * 3 + 2]; } else verts[d + 4] = 1;
    if (uv) { verts[d + 6] = uv[v * 2]; verts[d + 7] = uv[v * 2 + 1]; }
    if (attr) { verts[d + 8] = attr[v * 4]; verts[d + 9] = attr[v * 4 + 1]; verts[d + 10] = attr[v * 4 + 2]; verts[d + 11] = attr[v * 4 + 3]; }
    else { verts[d + 9] = 1; verts[d + 11] = 1; }
  }
  const indices = mesh.indices instanceof Uint32Array ? mesh.indices : new Uint32Array(mesh.indices);
  return { vertices: verts, indices, indexCount: mesh.indexCount ?? indices.length };
}

export class WebGl2FallbackRenderer {
  constructor(canvasOrOpts = null, opts = {}) {
    if (canvasOrOpts?.getContext) { this.canvas = canvasOrOpts; this.opts = opts; }
    else { this.canvas = null; this.opts = canvasOrOpts || opts || {}; }
    this.backend = 'webgl2'; this.gl = null; this.width = this.height = this.dpr = 1;
    this.aovMode = 'beauty'; this.aovCode = 0; this.shadowSize = this.opts.shadows === false ? 0 : (this.opts.shadowSize ?? 1024);
    this.environment = normalizeEnvironment(this.opts.environment);
    this._lost = this._dead = false; this._lt = this._pW = this._pH = this._gen = 0;
    this._mc = new Map(); this._objs = []; this._byId = new Map(); this._igrp = []; this._idM = new Map();
    this._bnd = resolveBounds(null);
    this._ps = new Set(); this._bs = new Set(); this._vs = new Set(); this._ts = new Set(); this._fs = new Set(); this._rs = new Set();
    this._sB = []; this._sV = []; this._sT = []; this._sk = []; this._cfp = new Map();
    this._texP = Promise.resolve();
    this._tel = { backend: 'webgl2', width: 1, height: 1, dpr: 1, drawCalls: 0, triangles: 0, instances: 0, frameTimeMs: 0, fps: 0, aovMode: 'beauty', contextLost: false };
  }

  async init(canvas = null, opts = {}) {
    if (canvas?.getContext) this.canvas = canvas;
    this.opts = { ...this.opts, ...opts };
    if (!this.canvas) throw new Error('WebGL2 requires canvas');
    const gl = this.canvas.getContext('webgl2', { antialias: this.opts.antialias !== false, alpha: false, depth: true, stencil: false, preserveDrawingBuffer: this.opts.preserveDrawingBuffer === true, powerPreference: this.opts.powerPreference ?? 'high-performance' });
    if (!gl) throw new Error('WebGL 2 unavailable');
    this.gl = gl; this.width = Math.max(1, this.canvas.width || 300); this.height = Math.max(1, this.canvas.height || 150);
    this._ctxEv(); this._initCore();
    if (this._raw) this._upScene(this._raw);
    return this;
  }

  capabilities() {
    const gl = this.gl;
    return {
      backend: 'webgl2', instancing: true, shadows: Boolean(this._sFbo),
      floatTextures: Boolean(gl?.getExtension('EXT_color_buffer_float')),
      maxTextureSize: gl ? gl.getParameter(gl.MAX_TEXTURE_SIZE) : 0,
      maxVertexAttribs: gl ? gl.getParameter(gl.MAX_VERTEX_ATTRIBS) : 0,
      computePasses: false, skinning: true, externalTextures: true, aovModes: [...AOV_NAMES],
    };
  }

  _ctxEv() {
    if (!this.canvas?.addEventListener) return;
    this._unCtxEv();
    this._onL = (e) => {
      e.preventDefault(); this._lost = this._tel.contextLost = true;
      for (const s of [this._ps, this._bs, this._vs, this._ts, this._fs, this._rs, this._mc, this._cfp]) s.clear();
      this._sB = []; this._sV = []; this._sT = [];
      this._sFbo = this._sTex = this._pFbo = this._pTex = this._pRbo = this._wTex = null; this._pW = this._pH = 0;
    };
    this._onR = () => {
      if (this._dead) return;
      this._lost = this._tel.contextLost = false; this._initCore();
      if (this._raw) this._upScene(this._raw);
      if (this._cam) this.render(this._cam, this._lt);
    };
    this.canvas.addEventListener('webglcontextlost', this._onL, false);
    this.canvas.addEventListener('webglcontextrestored', this._onR, false);
  }

  _unCtxEv() {
    if (!this.canvas?.removeEventListener) return;
    if (this._onL) { this.canvas.removeEventListener('webglcontextlost', this._onL, false); this._onL = null; }
    if (this._onR) { this.canvas.removeEventListener('webglcontextrestored', this._onR, false); this._onR = null; }
  }

  _sh(type, src) {
    const gl = this.gl, s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { const log = gl.getShaderInfoLog(s); gl.deleteShader(s); throw new Error(`WebGL2:\n${log}`); }
    return s;
  }

  _prog(vs, fs, unis) {
    const gl = this.gl, v = this._sh(gl.VERTEX_SHADER, vs), f = this._sh(gl.FRAGMENT_SHADER, fs), p = gl.createProgram();
    gl.attachShader(p, v); gl.attachShader(p, f); gl.linkProgram(p); gl.deleteShader(v); gl.deleteShader(f);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { const log = gl.getProgramInfoLog(p); gl.deleteProgram(p); throw new Error(`WebGL2 link:\n${log}`); }
    this._ps.add(p); const u = {}; for (const n of unis) u[n] = gl.getUniformLocation(p, n);
    return { p, u };
  }

  _mkNear(ifmt, w, h, fmt, type, data = null) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  _initCore() {
    const gl = this.gl; if (!gl) return;
    this._pSky = this._prog(SKY_VS, SKY_FS, SKY_U);
    this._vSky = gl.createVertexArray(); this._vs.add(this._vSky);
    this._pM = this._prog(buildMainVS(false), MAIN_FS, MAIN_U);
    this._pMI = this._pSh = this._pShI = this._pPk = this._pPkI = null;
    this._wTex = this._mkNear(gl.RGBA8, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    gl.bindTexture(gl.TEXTURE_2D, null); this._ts.add(this._wTex);
    if (this.shadowSize > 0) {
      const tex = this._mkNear(gl.DEPTH_COMPONENT24, this.shadowSize, this.shadowSize, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT);
      const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tex, 0);
      gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, null);
      if (ok) { this._sTex = tex; this._sFbo = fbo; this._ts.add(tex); this._fs.add(fbo); }
      else { gl.deleteTexture(tex); gl.deleteFramebuffer(fbo); }
    }
  }

  _getP(k) {
    if (this[k]) return this[k];
    if (k === '_pMI') return (this._pMI = this._prog(buildMainVS(true), MAIN_FS, MAIN_U));
    if (k === '_pSh') return (this._pSh = this._prog(buildShPkVS(false, false), SHD_FS, SHD_U));
    if (k === '_pShI') return (this._pShI = this._prog(buildShPkVS(true, false), SHD_FS, SHD_U));
    if (k === '_pPk') return (this._pPk = this._prog(buildShPkVS(false, true), PCK_FS, PCK_U));
    if (k === '_pPkI') return (this._pPkI = this._prog(buildShPkVS(true, true), PCK_FS, PCK_U));
    return null;
  }

  _pickFbo(w, h) {
    const gl = this.gl; if (!gl) return false;
    if (this._pFbo && this._pW === w && this._pH === h) return true;
    if (this._pFbo) { gl.deleteFramebuffer(this._pFbo); this._fs.delete(this._pFbo); }
    if (this._pTex) { gl.deleteTexture(this._pTex); this._ts.delete(this._pTex); }
    if (this._pRbo) { gl.deleteRenderbuffer(this._pRbo); this._rs.delete(this._pRbo); }
    const tex = this._mkNear(gl.RGBA8, w, h, gl.RGBA, gl.UNSIGNED_BYTE), rbo = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, rbo); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rbo);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindRenderbuffer(gl.RENDERBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, null);
    if (ok) { this._pFbo = fbo; this._pTex = tex; this._pRbo = rbo; this._pW = w; this._pH = h; this._fs.add(fbo); this._ts.add(tex); this._rs.add(rbo); return true; }
    gl.deleteFramebuffer(fbo); gl.deleteTexture(tex); gl.deleteRenderbuffer(rbo);
    this._pFbo = this._pTex = this._pRbo = null; return false;
  }

  _freeSc() {
    const gl = this.gl;
    if (gl && !this._lost) {
      for (const v of this._sV) { gl.deleteVertexArray(v); this._vs.delete(v); }
      for (const b of this._sB) { gl.deleteBuffer(b); this._bs.delete(b); }
      for (const t of this._sT) { gl.deleteTexture(t); this._ts.delete(t); }
    }
    this._sV = []; this._sB = []; this._sT = []; this._sk = [];
    this._mc.clear(); this._cfp.clear(); this._objs = []; this._byId.clear(); this._igrp = []; this._idM.clear();
  }

  _stdAttr(gl) {
    const s = VERTEX_STRIDE_BYTES;
    for (const [l, n, o] of [[0, 3, 0], [1, 3, 12], [2, 2, 24], [3, 4, 32]]) { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, gl.FLOAT, false, s, o); }
  }

  _upMesh(mesh) {
    if (this._mc.has(mesh)) return this._mc.get(mesh);
    const gl = this.gl, { vertices, indices, indexCount } = packMesh(mesh), mt = mesh.morphTargets ?? mesh.targets, hm = Boolean(mt?.length);
    const vbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bufferData(gl.ARRAY_BUFFER, vertices, hm ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
    const ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); this._stdAttr(gl);
    const vc = mesh.vertexCount ?? Math.floor(mesh.positions.length / 3);
    if (mesh.joints) {
      const sb = new ArrayBuffer(vc * 24), su = new Uint16Array(sb), sf = new Float32Array(sb), j = mesh.joints, w = mesh.weights;
      for (let v = 0; v < vc; v++) {
        const uo = v * 12, fo = v * 6, j4 = v * 4;
        su[uo] = j[j4] ?? 0; su[uo + 1] = j[j4 + 1] ?? 0; su[uo + 2] = j[j4 + 2] ?? 0; su[uo + 3] = j[j4 + 3] ?? 0;
        sf[fo + 2] = w ? (w[j4] ?? 0) : 1; sf[fo + 3] = w ? (w[j4 + 1] ?? 0) : 0; sf[fo + 4] = w ? (w[j4 + 2] ?? 0) : 0; sf[fo + 5] = w ? (w[j4 + 3] ?? 0) : 0;
      }
      const sv = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, sv); gl.bufferData(gl.ARRAY_BUFFER, sb, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 4, gl.UNSIGNED_SHORT, false, 24, 0);
      gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 4, gl.FLOAT, false, 24, 8);
      this._bs.add(sv); this._sB.push(sv);
    }
    gl.bindVertexArray(null);
    this._bs.add(vbo); this._bs.add(ibo); this._vs.add(vao); this._sB.push(vbo, ibo); this._sV.push(vao);
    const gm = { vbo, ibo, vao, ic: indexCount, tc: Math.floor(indexCount / 3), bv: hm ? vertices : null, mt: hm ? mt : null, vc };
    this._mc.set(mesh, gm); return gm;
  }

  _fProg(fg, inst = false) {
    if (!this.gl || !fg?.glsl) return null;
    const k = `${inst ? 'i:' : 'm:'}${fg.hash || fg.glsl}`;
    if (this._cfp.has(k)) return this._cfp.get(k);
    try { const p = this._prog(buildMainVS(inst), buildMainFS(fg.glsl), MAIN_U); this._cfp.set(k, p); return p; }
    catch (e) { console.warn('[Gelatin4 WebGL2] defineMaterial failed:', e); this._cfp.set(k, null); return null; }
  }

  _rawMat(o, sm) {
    if (o.material && typeof o.material === 'object') return o.material;
    if (Array.isArray(sm)) {
      const idx = o.materialIndex ?? (typeof o.material === 'number' ? o.material : null);
      if (idx !== null && sm[idx]) return sm[idx];
      if (typeof o.material === 'string' || typeof o.materialId === 'string') { const k = o.material ?? o.materialId; return sm.find((m) => m && (m.id === k || m.name === k)) ?? null; }
    } else if (sm && typeof sm === 'object') { const k = o.material ?? o.materialId ?? o.materialIndex; if (k !== undefined && sm[k]) return sm[k]; }
    return null;
  }

  _upTex(rm, sc, cache, pend, gen) {
    const src = resolveExternalTexSource(rm?.baseColorTexture ?? rm?.albedoTexture, sc);
    if (!src) return null;
    const ck = src.bytes ?? src.rgba ?? src.bitmap ?? src;
    if (cache.has(ck)) return cache.get(ck);
    const gl = this.gl, tex = gl.createTexture(); this._ts.add(tex); this._sT.push(tex);
    const info = { tex, srgb: src.srgb !== false, ready: false }; cache.set(ck, info);
    const fin = () => {
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      gl.bindTexture(gl.TEXTURE_2D, null); info.ready = true;
    };
    const upBm = (bm) => { gl.bindTexture(gl.TEXTURE_2D, tex); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bm); fin(); };
    if (src.rgba && src.width > 0 && src.height > 0) {
      const w = src.width | 0, h = src.height | 0, u8 = ArrayBuffer.isView(src.rgba) ? new Uint8Array(src.rgba.buffer, src.rgba.byteOffset, Math.min(src.rgba.byteLength, w * h * 4)) : new Uint8Array(src.rgba);
      gl.bindTexture(gl.TEXTURE_2D, tex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, u8); fin();
    } else if (src.bitmap) {
      const isI = typeof HTMLImageElement !== 'undefined' && src.bitmap instanceof HTMLImageElement;
      if (!isI || (src.bitmap.complete && src.bitmap.naturalWidth > 0)) upBm(src.bitmap);
      else if (src.bitmap.decode) pend.push(src.bitmap.decode().then(() => { if (!this._dead && !this._lost && gen === this._gen) upBm(src.bitmap); }).catch(() => {}));
    } else if (src.bytes && typeof createImageBitmap === 'function' && typeof Blob !== 'undefined') {
      pend.push(createImageBitmap(new Blob([src.bytes], { type: src.mimeType })).then((bm) => { if (!this._dead && !this._lost && gen === this._gen) upBm(bm); bm.close?.(); }).catch(() => {}));
    }
    return info;
  }

  setScene(sc) { this._raw = sc; if (this.gl && !this._lost) this._upScene(sc); }

  _upScene(sc) {
    const gen = ++this._gen; this._freeSc();
    if (!sc) { this._texP = Promise.resolve(); return; }
    const gl = this.gl; let objs, sm = null, scats = [];
    if (Array.isArray(sc)) objs = sc;
    else if (sc.positions && sc.indices) objs = [{ id: sc.id ?? 'mesh_0', mesh: sc }];
    else {
      objs = sc.objects ?? sc.nodes ?? []; sm = sc.materials ?? null;
      scats = sc.scatterLayers ?? sc.scatter ?? sc.scatters ?? sc.foliage ?? [];
      if (sc.environment || sc.env) this.environment = normalizeEnvironment(sc.environment ?? sc.env);
    }
    this._sk = (sc.skins?.length ? sc.skins : [{}]).map((sk) => {
      const a = new Float32Array(1024); for (let j = 0; j < 64; j++) { const o = j * 16; a[o] = a[o + 5] = a[o + 10] = a[o + 15] = 1; }
      const s = sk?.jointMatrices ?? (ArrayBuffer.isView(sk) ? sk : null);
      if (s?.length) a.set(s.subarray(0, Math.min(s.length, 1024)));
      return a;
    });
    const tCache = new Map(), pTex = []; this._bnd = resolveBounds(sc);

    for (let i = 0; i < objs.length; i++) {
      const o = objs[i]; if (!o?.mesh) continue;
      const id = String(o.id ?? o.name ?? `obj_${i}`), pid = (o.pickId >>> 0) || stablePickId(id);
      const rm = this._rawMat(o, sm), mat = resolveMaterialForObject(o, sm), bt = this._upTex(rm, sc, tCache, pTex, gen);
      if (bt && rm) {
        if (rm.curvatureWear == null && rm.edgeWear == null && rm.edgeWearStrength == null) mat.curvatureWear = 0;
        if (rm.cavityDarkening == null && rm.cavityDarken == null && rm.cavityStrength == null) mat.cavityDarkening = 0;
      }
      const fp = rm?.fieldGraph?.glsl ? this._fProg(rm.fieldGraph, false) : null;
      const ly = o.layer ?? mat.layer ?? (mat.transmission > 0.05 ? 'glass' : 'opaque');
      const mx = o.matrix ? new Float32Array(o.matrix) : mat4.fromTRS(o.transform?.pos, o.transform?.rot, o.transform?.scale, o.transform?.quat);
      const gm = this._upMesh(o.mesh), sk = Boolean(o.mesh.joints);
      const en = {
        id, name: o.name ?? id, pid, ly, lc: LAYER_CODES[ly] ?? 0, mi: o.materialIndex ?? i,
        mid: o.materialId ?? (typeof o.material === 'string' ? o.material : null),
        mat, bt, fp, mx, nm: normMat3(mx), sk, si: sk ? Math.max(0, Math.min(this._sk.length - 1, (o.skinIndex ?? o.skin ?? 0) | 0)) : -1,
        vis: o.visible !== false, cSh: o.castShadow !== false, gm, oi: i,
      };
      this._objs.push(en); this._byId.set(id, en); this._idM.set(pid, { id, name: en.name, layer: ly, objectIndex: i });
      if (o.morphWeights && gm.mt?.length) this.updateMorphWeights(i, o.morphWeights);
    }

    for (let s = 0; s < scats.length; s++) {
      const sc0 = scats[s]; if (!sc0 || sc0.visible === false) continue;
      const id = String(sc0.id ?? sc0.name ?? `scatter_${s}`), pid = (sc0.pickId >>> 0) || stablePickId(id);
      const arch = sc0.archetypes ?? (sc0.mesh ? [sc0.mesh] : []); if (!arch.length) continue;
      let recs = sc0.records;
      const rawC = !Array.isArray(recs) ? (recs ?? sc0.compact32 ?? sc0.buffer ?? sc0.compactBuffer) : null;
      if (rawC && (rawC instanceof ArrayBuffer || ArrayBuffer.isView(rawC))) {
        recs = unpackCompactScatter(rawC instanceof ArrayBuffer ? rawC : rawC.buffer.slice(rawC.byteOffset, rawC.byteOffset + rawC.byteLength));
      }
      const brm0 = this._rawMat(sc0, sm), bMat = resolveMaterialForObject(sc0, sm), ly = sc0.layer ?? bMat.layer ?? 'cutout';
      this._idM.set(pid, { id, name: sc0.name ?? id, layer: ly, objectIndex: -1 - s, isScatter: true });
      const bk = new Map();
      if (Array.isArray(recs) && recs.length) {
        for (const r of recs) {
          const ai = r.archetypeId ?? 0, mi = r.materialId ?? 0, k = `${ai}:${mi}`;
          if (!bk.has(k)) bk.set(k, { ai, mi, list: [] });
          bk.get(k).list.push(r);
        }
      } else if (sc0.matrices?.length >= 16) {
        const n = Math.floor(sc0.matrices.length / 16), list = [];
        for (let r = 0; r < n; r++) list.push({ matrix: new Float32Array(sc0.matrices.buffer, sc0.matrices.byteOffset + r * 64, 16), seed: r, bend: 0.5 });
        bk.set('0:0', { ai: 0, mi: 0, list });
      }
      for (const { ai, mi, list } of bk.values()) {
        const mesh = arch[ai] ?? arch[0]; if (!mesh || !list.length) continue;
        const gm = this._upMesh(mesh), cnt = list.length, idata = new Float32Array(cnt * 16);
        for (let i = 0; i < cnt; i++) {
          const r = list[i], m = r.matrix ?? mat4.fromTRS(r.pos ?? [0, 0, 0], r.rot ?? [0, 0, 0], typeof r.scale === 'number' ? [r.scale, r.scale, r.scale] : (r.scale ?? [1, 1, 1]), r.quat ?? null), o = i * 16;
          idata[o] = m[0]; idata[o + 1] = m[4]; idata[o + 2] = m[8]; idata[o + 3] = m[12];
          idata[o + 4] = m[1]; idata[o + 5] = m[5]; idata[o + 6] = m[9]; idata[o + 7] = m[13];
          idata[o + 8] = m[2]; idata[o + 9] = m[6]; idata[o + 10] = m[10]; idata[o + 11] = m[14];
          const sd = r.seed ?? i; idata[o + 12] = sd; idata[o + 13] = r.bend ?? 0.5; idata[o + 14] = pid; idata[o + 15] = (((sd * 2654435761) >>> 0) / 4294967295) * 2 - 1;
        }
        const iv = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, iv); gl.bufferData(gl.ARRAY_BUFFER, idata, gl.STATIC_DRAW);
        const ia = gl.createVertexArray(); gl.bindVertexArray(ia);
        gl.bindBuffer(gl.ARRAY_BUFFER, gm.vbo); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gm.ibo); this._stdAttr(gl);
        gl.bindBuffer(gl.ARRAY_BUFFER, iv);
        for (let l = 0; l < 4; l++) { gl.enableVertexAttribArray(4 + l); gl.vertexAttribPointer(4 + l, 4, gl.FLOAT, false, 64, l * 16); gl.vertexAttribDivisor(4 + l, 1); }
        gl.bindVertexArray(null);
        this._bs.add(iv); this._vs.add(ia); this._sB.push(iv); this._sV.push(ia);
        const brm = (Array.isArray(sc0.materials) && sc0.materials[mi]) || (mi > 0 && Array.isArray(sm) && sm[mi]) || brm0 || (Array.isArray(sm) && sm[mi]) || null;
        this._igrp.push({
          id, pid, ly, lc: LAYER_CODES[ly] ?? 1, mat: brm ? normalizeMaterial(brm, ly) : bMat,
          bt: this._upTex(brm, sc, tCache, pTex, gen), fp: brm?.fieldGraph?.glsl ? this._fProg(brm.fieldGraph, true) : null,
          gm, vao: ia, cnt, cSh: sc0.castShadow !== false,
        });
      }
    }
    this._texP = pTex.length ? Promise.all(pTex).then(() => {}) : Promise.resolve();
  }

  whenTexturesReady() { return this._texP ?? Promise.resolve(); }
  updateLights() {}
  setLights() {}
  updateObjectTransform(id, m) { return this.updateTransform(id, m); }

  updateSkinMatrices(idx, jm) {
    if (!jm) return false;
    let dst = this._sk[idx];
    if (!dst) { const o = this._objs[idx]; if (o?.sk) dst = this._sk[o.si]; }
    if (!dst) return false;
    const len = Math.min(jm.length, dst.length); for (let i = 0; i < len; i++) dst[i] = jm[i];
    return true;
  }

  updateMorphWeights(idx, wts) {
    if (!this.gl || this._lost || !wts) return false;
    const o = typeof idx === 'number' ? this._objs[idx] : this._byId.get(String(idx)), gm = o?.gm;
    if (!gm?.bv || !gm.mt?.length) return false;
    const out = o._ms ?? (o._ms = new Float32Array(gm.bv.length)); out.set(gm.bv);
    for (let t = 0; t < Math.min(4, gm.mt.length); t++) {
      const w = wts[t] ?? 0; if (Math.abs(w) <= 1e-5) continue;
      const tg = gm.mt[t], dp = tg?.positions ?? tg?.positionDeltas ?? tg, dn = tg?.normals ?? tg?.normalDeltas;
      for (let v = 0; v < gm.vc; v++) {
        const k = v * VERTEX_STRIDE_FLOATS, v3 = v * 3;
        if (dp) { out[k] += (dp[v3] ?? 0) * w; out[k + 1] += (dp[v3 + 1] ?? 0) * w; out[k + 2] += (dp[v3 + 2] ?? 0) * w; }
        if (dn) { out[k + 3] += (dn[v3] ?? 0) * w; out[k + 4] += (dn[v3 + 1] ?? 0) * w; out[k + 5] += (dn[v3 + 2] ?? 0) * w; }
      }
    }
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, gm.vbo); this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, out);
    return true;
  }

  updateMaterial(idOrIdx, patch) {
    if (!patch || typeof patch !== 'object') return false;
    let u = false;
    for (const o of this._objs) if (o.id === idOrIdx || o.name === idOrIdx || o.mid === idOrIdx || o.mi === idOrIdx || o.oi === idOrIdx) {
      o.mat = normalizeMaterial({ ...o.mat, ...patch }, patch.layer ?? o.ly);
      if (patch.layer) { o.ly = patch.layer; o.lc = LAYER_CODES[patch.layer] ?? 0; }
      u = true;
    }
    for (const g of this._igrp) if (g.id === idOrIdx) { g.mat = normalizeMaterial({ ...g.mat, ...patch }, patch.layer ?? g.ly); u = true; }
    return u;
  }

  updateTransform(idOrIdx, tm) {
    const o = typeof idOrIdx === 'number' ? this._objs[idOrIdx] : this._byId.get(String(idOrIdx));
    if (!o || !tm) return false;
    o.mx = (ArrayBuffer.isView(tm) || Array.isArray(tm)) ? new Float32Array(tm) : mat4.fromTRS(tm.pos, tm.rot, tm.scale, tm.quat);
    o.nm = normMat3(o.mx); return true;
  }

  setEnvironment(p) { this.environment = normalizeEnvironment(typeof p === 'string' ? p : { ...this.environment, ...p }); }
  setAOVMode(m) {
    if (typeof m === 'number') { const i = Math.max(0, Math.min(7, m | 0)); this.aovCode = i; this.aovMode = AOV_NAMES[i]; }
    else if (typeof m === 'string' && m in WEBGL2_AOV_MODES) { this.aovMode = m; this.aovCode = WEBGL2_AOV_MODES[m]; }
    this._tel.aovMode = this.aovMode;
  }
  resize(w, h, dpr = 1) {
    this.width = Math.max(1, Math.round(w)); this.height = Math.max(1, Math.round(h)); this.dpr = dpr;
    if (this.canvas) { if (this.canvas.width !== this.width) this.canvas.width = this.width; if (this.canvas.height !== this.height) this.canvas.height = this.height; }
    this._tel.width = this.width; this._tel.height = this.height; this._tel.dpr = dpr;
  }

  _lvp() {
    const b = this._bnd, r = Math.max(b.radius || 5, 2) * 1.4, c = b.center, s = this.environment.sunDirection;
    return mat4.multiply(mat4.orthoGL(-r, r, -r, r, 0.1, r * 6), mat4.lookAt([c[0] + s[0] * r * 2.5, c[1] + s[1] * r * 2.5, c[2] + s[2] * r * 2.5], c, Math.abs(s[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0]));
  }

  _uSky(u, cam) {
    const gl = this.gl, e = this.environment;
    gl.uniform3fv(u.u_e, cam.eye); gl.uniform3fv(u.u_sd, e.sunDirection); gl.uniform3fv(u.u_sc, e.sunColor);
    gl.uniform1f(u.u_si, e.sunIntensity); gl.uniform3fv(u.u_sz, e.skyZenith); gl.uniform3fv(u.u_sh, e.skyHorizon);
    gl.uniform3fv(u.u_gc, e.groundColor); gl.uniform1f(u.u_cy, e.cyclorama ? 1 : 0); gl.uniform1f(u.u_ex, e.exposure); gl.uniform1i(u.u_av, this.aovCode);
  }

  _uCom(pr, cam, lvp, t) {
    const gl = this.gl, u = pr.u, e = this.environment;
    this._uSky(u, cam);
    gl.uniformMatrix4fv(u.u_vp, false, cam.viewProjGL); gl.uniform1f(u.u_nr, cam.near ?? 0.05); gl.uniform1f(u.u_fr, cam.far ?? 1000);
    gl.uniform1f(u.u_t, t); gl.uniform1f(u.u_ws, e.windStrength); gl.uniform3fv(u.u_wd, e.windDir);
    gl.uniform3fv(u.u_fc, e.fogColor); gl.uniform1f(u.u_fd, e.fogDensity); gl.uniform1f(u.u_ai, e.ambientIntensity);
    gl.uniformMatrix4fv(u.u_lvp, false, lvp); gl.uniform1f(u.u_hs, this._sTex ? 1 : 0);
    gl.uniform2f(u.u_sts, 1 / this.shadowSize, 1 / this.shadowSize);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this._sTex); gl.uniform1i(u.u_sm, 0); gl.uniform1i(u.u_bt, 1);
  }

  _uSkin(u, o) {
    const gl = this.gl;
    if (o.sk && this._sk[o.si]) { gl.uniform1i(u.u_sk, 1); gl.uniformMatrix4fv(u.u_j, false, this._sk[o.si]); } else gl.uniform1i(u.u_sk, 0);
  }

  _uMat(u, m, lc, gp, tex = null) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex?.ready ? tex.tex : this._wTex);
    gl.uniform1f(u.u_hb, tex?.ready ? (tex.srgb === false ? 2 : 1) : 0);
    gl.uniform1i(u.u_ly, lc); gl.uniform1i(u.u_gp, gp); gl.uniform3fv(u.u_al, m.albedo);
    gl.uniform1f(u.u_rg, m.roughness); gl.uniform1f(u.u_mt, m.metallic); gl.uniform3fv(u.u_em, m.emissive);
    gl.uniform1f(u.u_ao, m.aoStrength); gl.uniform1f(u.u_cw, m.curvatureWear); gl.uniform3fv(u.u_ec, m.edgeColor);
    gl.uniform1f(u.u_cd, m.cavityDarkening); gl.uniform1f(u.u_an, m.anisotropy); gl.uniform1f(u.u_ar, m.anisotropyRotation);
    gl.uniform1f(u.u_cc, m.clearcoat); gl.uniform1f(u.u_cr, m.clearcoatRoughness); gl.uniform1f(u.u_ir, m.ior);
    gl.uniform1f(u.u_tr, m.transmission); gl.uniform1f(u.u_op, m.opacity); gl.uniform1f(u.u_th, m.thickness);
    gl.uniform3fv(u.u_ac, m.attenuationColor); gl.uniform1f(u.u_ss, m.subsurface);
  }

  render(camera, t = 0) {
    if (this._dead || this._lost || !this.gl) return;
    const t0 = performance.now(), gl = this.gl; this._cam = camera; this._lt = t;
    let dc = 0, tris = 0, insts = 0; const lvp = this._lvp(), e = this.environment;

    if (this._sFbo && this.aovCode === 0) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._sFbo); gl.viewport(0, 0, this.shadowSize, this.shadowSize);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.depthFunc(gl.LEQUAL); gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
      const setS = (pr) => { gl.useProgram(pr.p); const u = pr.u; gl.uniformMatrix4fv(u.u_lvp, false, lvp); gl.uniform1f(u.u_t, t); gl.uniform1f(u.u_ws, e.windStrength); gl.uniform3fv(u.u_wd, e.windDir); return u; };
      const su = setS(this._getP('_pSh'));
      for (const o of this._objs) {
        if (!o.vis || !o.cSh || o.ly === 'water' || o.ly === 'glass') continue;
        gl.uniformMatrix4fv(su.u_m, false, o.mx); this._uSkin(su, o);
        gl.bindVertexArray(o.gm.vao); gl.drawElements(gl.TRIANGLES, o.gm.ic, gl.UNSIGNED_INT, 0); dc++; tris += o.gm.tc;
      }
      if (this._igrp.length) {
        setS(this._getP('_pShI')); gl.disable(gl.CULL_FACE);
        for (const g of this._igrp) { if (!g.cSh) continue; gl.bindVertexArray(g.vao); gl.drawElementsInstanced(gl.TRIANGLES, g.gm.ic, gl.UNSIGNED_INT, 0, g.cnt); dc++; tris += g.gm.tc * g.cnt; }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, this.width, this.height);
    gl.disable(gl.BLEND); gl.depthMask(true); gl.clearDepth(1); gl.clearColor(0.05, 0.06, 0.08, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
    gl.useProgram(this._pSky.p); gl.uniformMatrix4fv(this._pSky.u.u_ivp, false, mat4.invert(camera.viewProjGL));
    this._uSky(this._pSky.u, camera); gl.bindVertexArray(this._vSky); gl.drawArrays(gl.TRIANGLES, 0, 3); dc++;

    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    const glass = [], wboit = []; let act = this._pM, mu = act.u;
    gl.useProgram(act.p); this._uCom(act, camera, lvp, t);
    const cull = (ds) => { if (ds) gl.disable(gl.CULL_FACE); else { gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); } };
    for (const o of this._objs) {
      if (!o.vis) continue;
      if (o.ly === 'glass' || o.mat.transmission > 0.05) { glass.push(o); continue; }
      if (o.ly === 'wboit' || o.mat.opacity < 0.98) { wboit.push(o); continue; }
      const tp = o.fp || this._pM;
      if (tp !== act) { act = tp; gl.useProgram(tp.p); this._uCom(tp, camera, lvp, t); mu = tp.u; }
      cull(o.mat.doubleSided || o.ly === 'cutout' || o.ly === 'water');
      gl.uniformMatrix4fv(mu.u_m, false, o.mx); gl.uniformMatrix3fv(mu.u_nm, false, o.nm); gl.uniform1f(mu.u_pid, o.pid);
      this._uSkin(mu, o); this._uMat(mu, o.mat, o.lc, 0, o.bt);
      gl.bindVertexArray(o.gm.vao); gl.drawElements(gl.TRIANGLES, o.gm.ic, gl.UNSIGNED_INT, 0); dc++; tris += o.gm.tc; insts++;
    }

    if (this._igrp.length) {
      let ip = null, iu = null;
      for (const g of this._igrp) {
        const tp = g.fp || this._getP('_pMI');
        if (tp !== ip) { ip = tp; gl.useProgram(tp.p); this._uCom(tp, camera, lvp, t); iu = tp.u; }
        cull(g.mat.doubleSided || g.ly === 'cutout');
        gl.uniform1f(iu.u_pid, g.pid); this._uMat(iu, g.mat, g.lc, 0, g.bt);
        gl.bindVertexArray(g.vao); gl.drawElementsInstanced(gl.TRIANGLES, g.gm.ic, gl.UNSIGNED_INT, 0, g.cnt); dc++; tris += g.gm.tc * g.cnt; insts += g.cnt;
      }
    }

    if (glass.length || wboit.length) {
      const eye = camera.eye, d2 = (o) => (o.mx[12] - eye[0]) ** 2 + (o.mx[13] - eye[1]) ** 2 + (o.mx[14] - eye[2]) ** 2;
      glass.sort((a, b) => d2(b) - d2(a)); wboit.sort((a, b) => d2(b) - d2(a));
      gl.useProgram(this._pM.p); this._uCom(this._pM, camera, lvp, t); const gu = this._pM.u;
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      for (const o of glass) {
        gl.uniformMatrix4fv(gu.u_m, false, o.mx); gl.uniformMatrix3fv(gu.u_nm, false, o.nm); gl.uniform1f(gu.u_pid, o.pid);
        this._uSkin(gu, o); gl.bindVertexArray(o.gm.vao); gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.FRONT); this._uMat(gu, o.mat, o.lc, this.aovCode === 0 ? 1 : 0, o.bt); gl.drawElements(gl.TRIANGLES, o.gm.ic, gl.UNSIGNED_INT, 0);
        gl.cullFace(gl.BACK); this._uMat(gu, o.mat, o.lc, this.aovCode === 0 ? 2 : 0, o.bt); gl.drawElements(gl.TRIANGLES, o.gm.ic, gl.UNSIGNED_INT, 0);
        dc += 2; tris += o.gm.tc * 2; insts++;
      }
      gl.disable(gl.CULL_FACE);
      for (const o of wboit) {
        gl.uniformMatrix4fv(gu.u_m, false, o.mx); gl.uniformMatrix3fv(gu.u_nm, false, o.nm); gl.uniform1f(gu.u_pid, o.pid);
        this._uSkin(gu, o); this._uMat(gu, o.mat, o.lc, 0, o.bt);
        gl.bindVertexArray(o.gm.vao); gl.drawElements(gl.TRIANGLES, o.gm.ic, gl.UNSIGNED_INT, 0); dc++; tris += o.gm.tc; insts++;
      }
      gl.depthMask(true); gl.disable(gl.BLEND); gl.cullFace(gl.BACK);
    }

    gl.bindVertexArray(null);
    const ms = performance.now() - t0;
    this._tel.drawCalls = dc; this._tel.triangles = tris; this._tel.instances = insts;
    this._tel.frameTimeMs = ms; this._tel.fps = ms > 0 ? Math.min(240, 1000 / Math.max(ms, 1)) : 60;
  }

  async pickAt(x, y, cam = this._cam) {
    if (this._dead || this._lost || !this.gl || !cam || !this._pickFbo(this.width, this.height)) return null;
    const gl = this.gl, px = Math.max(0, Math.min(this.width - 1, Math.floor(x))), py = Math.max(0, Math.min(this.height - 1, Math.floor(y))), glY = this.height - 1 - py;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._pFbo); gl.viewport(0, 0, this.width, this.height);
    gl.enable(gl.SCISSOR_TEST); gl.scissor(px, glY, 1, 1); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.depthFunc(gl.LEQUAL);
    gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const setP = (pr) => { gl.useProgram(pr.p); const u = pr.u; gl.uniformMatrix4fv(u.u_vp, false, cam.viewProjGL); gl.uniform1f(u.u_t, this._lt); gl.uniform1f(u.u_ws, this.environment.windStrength); gl.uniform3fv(u.u_wd, this.environment.windDir); return u; };
    const pu = setP(this._getP('_pPk'));
    for (const o of this._objs) {
      if (!o.vis) continue;
      if (o.mat.doubleSided || o.ly !== 'opaque') gl.disable(gl.CULL_FACE); else { gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); }
      gl.uniformMatrix4fv(pu.u_m, false, o.mx); gl.uniform1f(pu.u_pid, o.pid); this._uSkin(pu, o);
      gl.bindVertexArray(o.gm.vao); gl.drawElements(gl.TRIANGLES, o.gm.ic, gl.UNSIGNED_INT, 0);
    }
    if (this._igrp.length) {
      const iu = setP(this._getP('_pPkI')); gl.disable(gl.CULL_FACE);
      for (const g of this._igrp) { gl.uniform1f(iu.u_pid, g.pid); gl.bindVertexArray(g.vao); gl.drawElementsInstanced(gl.TRIANGLES, g.gm.ic, gl.UNSIGNED_INT, 0, g.cnt); }
    }
    const px4 = new Uint8Array(4); gl.readPixels(px, glY, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px4);
    gl.disable(gl.SCISSOR_TEST); gl.bindVertexArray(null); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const pid = (px4[0] | (px4[1] << 8) | (px4[2] << 16)) >>> 0;
    if (!pid) return null;
    const m = this._idM.get(pid) ?? { id: `pick_${pid}`, name: `pick_${pid}`, layer: 'opaque', objectIndex: -1 };
    return { pickId: pid, id: m.id, name: m.name, layer: m.layer, objectIndex: m.objectIndex, x: px, y: py };
  }

  getTelemetry() { return { ...this._tel, capabilities: this.capabilities() }; }

  dispose() {
    if (this._dead) return;
    this._dead = true; this._unCtxEv();
    const gl = this.gl;
    if (gl && !this._lost) {
      for (const v of this._vs) gl.deleteVertexArray(v);
      for (const b of this._bs) gl.deleteBuffer(b);
      for (const t of this._ts) gl.deleteTexture(t);
      for (const f of this._fs) gl.deleteFramebuffer(f);
      for (const r of this._rs) gl.deleteRenderbuffer(r);
      for (const p of this._ps) gl.deleteProgram(p);
    }
    for (const s of [this._vs, this._bs, this._ts, this._fs, this._rs, this._ps, this._mc, this._cfp, this._byId, this._idM]) s.clear();
    this._sB = []; this._sV = []; this._sT = []; this._sk = []; this._objs = []; this._igrp = []; this._raw = this._cam = this._wTex = this.gl = null;
  }
}
