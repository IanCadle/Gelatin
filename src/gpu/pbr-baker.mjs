// @gelatin/engine/gpu/pbr-baker — WebGPU 1.0-Legal GPU Procedural PBR Texture Array Baker & 2D-Array Atlas
// - Supports up to 2048px (removed 512 clamp)
// - Legal WebGPU 1.0 formats: rgba8unorm + viewFormats:['rgba8unorm-srgb'] (explicit TEXTURE_BINDING on sRGB views) for albedo,
//   rg8unorm via fragment RENDER_ATTACHMENT for normals (ZERO illegal STORAGE_BINDING on rg8unorm!), rgba8unorm for ORM
// - Split 16x16 workgroup 4-mip downsamplers (<= 4 storage textures/stage, <= 16 KB workgroup memory) with Neubelt-Pettineo (2013) vMF normal-variance -> GGX roughness
// - Physical bump height in metres, exact periodic Quilez Voronoi F2-F1, defineMaterial baking (ao/sheen/transmission) & @hoist-candidate baking
// - Policy R1 feature-detected compressed texture upload (BC/ETC2/ASTC) with mandatory baseline rgba8 fallback
import { BUILTIN_TEXTURES, resolveTextureLayer } from '../core/index.mjs';
import { extractFieldUniforms } from './field-uniforms.mjs';
import { pictureSize } from './texture-source.mjs';

export { resolveTextureLayer };
export const PBR_TEX_SIZE = 512;
export const PBR_TEX_MIPS = 10;
export const PBR_MAX_TEX_SIZE = 2048;
export const PBR_BASE_LAYER_COUNT = BUILTIN_TEXTURES.length;

/** Layer number of every built-in texture name. */
export const MATERIAL_TEXTURE_LAYERS = /* @__PURE__ */ Object.freeze(Object.fromEntries(BUILTIN_TEXTURES.flatMap((t, layer) => t.names.map((n) => [n, layer]))));

// Exported periodic tiling WGSL noise + exact two-pass Quilez Voronoi F2-F1 + sRGB IEC 61966-2-1 codecs.
export const TILING_NOISE_WGSL = `fn linearToSrgb(c:vec3f)->vec3f{let x=clamp(c,vec3f(0.0),vec3f(1.0));return select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308));}
fn srgbToLinear(c:vec3f)->vec3f{let x=clamp(c,vec3f(0.0),vec3f(1.0));return select(pow((x+0.055)/1.055,vec3f(2.4)),x/12.92,x<=vec3f(0.04045));}
fn pm2(p:vec2f,r:vec2f)->vec2f{return p-floor(p/r)*r;}
fn pcg3u(vIn:vec3u)->vec3u{var v=vIn*1664525u+1013904223u;v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;v^=v>>vec3u(16u);v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;return v;}
fn h21(a:vec2f,r:vec2f,s:f32)->f32{let p=vec2i(floor(pm2(a,r)));let sd=u32(floor(abs(s)*131.0)+17.0);let h=pcg3u(vec3u(bitcast<u32>(p.x),bitcast<u32>(p.y),sd));return f32(h.x>>8u)*(1.0/16777216.0);}
fn h22(a:vec2f,r:vec2f,s:f32)->vec2f{let p=vec2i(floor(pm2(a,r)));let sd=u32(floor(abs(s)*131.0)+53.0);let h=pcg3u(vec3u(bitcast<u32>(p.x),bitcast<u32>(p.y),sd));return vec2f(f32(h.x>>8u),f32(h.y>>8u))*(1.0/16777216.0);}
fn vnoiseP(u:vec2f,r:vec2f,s:f32)->f32{let p=u*r;let i=floor(p);let f=p-i;let w=f*f*f*(f*(f*6.0-15.0)+10.0);return mix(mix(h21(i,r,s),h21(i+vec2f(1.0,0.0),r,s),w.x),mix(h21(i+vec2f(0.0,1.0),r,s),h21(i+vec2f(1.0,1.0),r,s),w.x),w.y);}
fn fbmP(u:vec2f,bf:vec2f,oc:u32,s:f32)->f32{var sm=0.0;var am=0.5;var fq=bf;var nm=0.0;for(var o=0u;o<oc;o++){sm+=vnoiseP(u,fq,s+f32(o)*19.31)*am;nm+=am;fq*=2.0;am*=0.5;}return sm/max(nm,1e-5);}
fn ridgedP(u:vec2f,bf:vec2f,oc:u32,s:f32)->f32{var sm=0.0;var am=0.5;var fq=bf;var nm=0.0;for(var o=0u;o<oc;o++){let n=1.0-abs(vnoiseP(u,fq,s+f32(o)*23.17)*2.0-1.0);sm+=n*n*am;nm+=am;fq*=2.0;am*=0.5;}return sm/max(nm,1e-5);}
// Exact periodic Quilez two-pass Voronoi: returns vec4f(F1, exactBorderEdgeDist, cellId, F2)
fn voronoiP(u:vec2f,r:vec2f,jt:f32,s:f32)->vec4f{
  let p=u*r;let ip=floor(p);let fp=p-ip;
  var md=8.0;var mr=vec2f(0.0);var mg=vec2i(0);var id=0.0;var d2=8.0;
  for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
    let g=vec2i(x,y);let o=vec2f(f32(x),f32(y));let c=ip+o;
    let v=o+mix(vec2f(0.5),h22(c,r,s),jt)-fp;let d=dot(v,v);
    if(d<md){d2=md;md=d;mr=v;mg=g;id=h21(c,r,s+7.13);}else if(d<d2){d2=d;}
  }}
  var edgeD=8.0;
  for(var y=-2;y<=2;y++){for(var x=-2;x<=2;x++){
    let g=mg+vec2i(x,y);if(g.x==mg.x&&g.y==mg.y){continue;}
    let o=vec2f(f32(g.x),f32(g.y));let c=ip+o;
    let v=o+mix(vec2f(0.5),h22(c,r,s),jt)-fp;
    let diff=v-mr;let l2=dot(diff,diff);
    if(l2>1e-6){edgeD=min(edgeD,dot(0.5*(mr+v),diff*inverseSqrt(l2)));}
  }}
  return vec4f(sqrt(md),max(edgeD,0.0),id,sqrt(d2));
}`;

const NOISE_WGSL = `struct BP{layerId:u32,size:u32,seed:f32,bumpScale:f32};struct BakeSample{albedo:vec3f,height:f32,ao:f32,rough:f32,metal:f32,mask:f32};
@group(0)@binding(0)var<uniform>u_bake:BP;@group(0)@binding(1)var outAlbedo:texture_storage_2d<rgba8unorm,write>;@group(0)@binding(2)var outOrm:texture_storage_2d<rgba8unorm,write>;
${TILING_NOISE_WGSL}`;

const LAYER_SNIPS = [
  `let c=fbmP(u,vec2f(6.0),4u,sd+1.0);let f=fbmP(u,vec2f(32.0),3u,sd+9.0);let h=c*0.45+f*0.35+vnoiseP(fract(u+vec2f(c*0.05,0.0)),vec2f(10.0,4.0),sd+3.0)*0.2;s.height=h;s.albedo=mix(vec3f(0.76,0.75,0.72),vec3f(0.9,0.89,0.86),h);s.ao=mix(0.86,1.0,smoothstep(0.15,0.75,h));s.rough=clamp(0.68+(0.5-f)*0.22,0.42,0.92);return s;`,
  `let w=fract(u+vec2f(fbmP(u,vec2f(4.0),3u,sd+2.0)-0.5,fbmP(u,vec2f(4.0),3u,sd+11.0)-0.5)*0.08);let vb=voronoiP(w,vec2f(5.0),0.85,sd+5.0);let vm=voronoiP(w,vec2f(11.0),0.9,sd+17.0);let st=0.5+0.5*sin((w.y*10.0+fbmP(w,vec2f(4.0,8.0),3u,sd+21.0)*1.4)*6.2831853);let cr=ridgedP(w,vec2f(8.0),4u,sd+31.0);let cv=smoothstep(0.02,0.14,vb.y)*(0.55+0.45*smoothstep(0.015,0.1,vm.y));let h=clamp((0.35*st+0.45*cr+0.2*fbmP(u,vec2f(48.0),3u,sd+43.0))*(0.28+0.72*cv),0.0,1.0);var c=mix(vec3f(0.065,0.072,0.082),vec3f(0.145,0.155,0.168),smoothstep(0.18,0.78,h));c=mix(c,vec3f(0.24,0.23,0.2),smoothstep(0.68,0.96,cr)*0.45+vb.z*0.12);c=mix(c,vec3f(0.1,0.17,0.07),smoothstep(0.56,0.78,fbmP(u,vec2f(9.0),3u,sd+61.0))*smoothstep(0.1,0.45,1.0-cv)*0.55);s.height=h;s.albedo=c;s.ao=clamp(0.28+0.72*cv*(0.7+0.3*cr),0.18,1.0);s.rough=clamp(0.76+(1.0-cv)*0.18-smoothstep(0.7,0.95,cr)*0.15,0.45,0.96);s.mask=cv;return s;`,
  `let py=u.y*6.0;let pi=floor(py);let fy=fract(py);let rs=h21(vec2f(pi,0.0),vec2f(6.0,1.0),sd+3.0);let px=fract(u.x*2.0+rs);let ps=h21(vec2f(pi,floor(u.x*2.0+rs)),vec2f(6.0,2.0),sd+13.0);let sm=smoothstep(0.0,0.032,fy)*smoothstep(0.0,0.032,1.0-fy)*smoothstep(0.0,0.014,px)*smoothstep(0.0,0.014,1.0-px);let eb=1.0-smoothstep(0.02,0.18,min(fy,1.0-fy));let rg=sin((u.y*54.0+fbmP(u,vec2f(4.0,24.0),3u,sd+ps*40.0)*4.5+ps*12.0)*6.2831853)*0.5+0.5;let sk=fbmP(u,vec2f(6.0,64.0),3u,sd+29.0);let kn=smoothstep(0.28,0.06,length((fract(vec2f(u.x*2.0+ps,py))-vec2f(0.55,0.5))*vec2f(1.0,2.8)))*step(0.55,ps);let gh=rg*0.35+sk*0.45+vnoiseP(u,vec2f(16.0,128.0),sd+51.0)*0.2;s.height=clamp((0.35+0.65*gh)*(0.15+0.85*sm)-kn*0.14,0.0,1.0);var c=mix(vec3f(0.18,0.125,0.085),vec3f(0.32,0.24,0.17),gh)*mix(0.84,1.14,ps);c=mix(c,vec3f(0.46,0.44,0.4),eb*0.48+sk*0.18);s.albedo=mix(c,vec3f(0.08,0.055,0.04),kn*0.72)*(0.28+0.72*sm);s.ao=clamp((0.25+0.75*sm)*(0.82+0.18*gh),0.15,1.0);s.rough=clamp(0.7+(1.0-gh)*0.22+eb*0.1,0.48,0.96);s.mask=sm;return s;`,
  `let ry=u.y*8.0;let ri=floor(ry);let fy=fract(ry);let rx=u.x*4.0+select(0.0,0.5,(u32(ri)&1u)!=0u);let fx=fract(rx);let bi=h21(vec2f(floor(rx),ri),vec2f(4.0,8.0),sd+7.0);let jt=(fbmP(u,vec2f(24.0),3u,sd+19.0)-0.5)*0.028;let mk=smoothstep(0.012,0.042,fx+jt)*smoothstep(0.012,0.042,1.0-fx-jt)*smoothstep(0.018,0.068,fy+jt)*smoothstep(0.018,0.068,1.0-fy-jt);let st=fbmP(u,vec2f(12.0),3u,sd+33.0);s.height=clamp(0.22+mk*(0.58+0.14*st+0.08*bi-0.08*ridgedP(u,vec2f(32.0),3u,sd+47.0)),0.0,1.0);var c=mix(vec3f(0.36,0.35,0.33),mix(vec3f(0.76,0.74,0.7),vec3f(0.92,0.9,0.86),0.4+0.45*st+0.15*bi),mk);s.albedo=mix(c,vec3f(0.56,0.55,0.5),smoothstep(0.58,0.85,fbmP(u,vec2f(5.0,10.0),3u,sd+71.0))*0.38);s.ao=clamp(0.42+0.58*mk*(0.85+0.15*st),0.25,1.0);s.rough=clamp(0.74+(1.0-mk)*0.18+(1.0-st)*0.12,0.52,0.97);s.mask=mk;return s;`,
  `let w=fbmP(u,vec2f(4.0),3u,sd+3.0)*0.16;let r1=sin((u.y*12.0+u.x*2.0+w*4.0)*6.2831853)*0.5+0.5;let rp=pow(max(r1,1e-5),1.35)*0.72+(sin((u.y*24.0-u.x*3.0+w*6.0)*6.2831853)*0.5+0.5)*0.28;let sp=step(0.91,vnoiseP(u,vec2f(128.0),sd+53.0));let pb=voronoiP(u,vec2f(18.0),0.92,sd+29.0);let pm=smoothstep(0.24,0.1,pb.x)*step(0.72,pb.z);s.height=clamp(rp*0.55+vnoiseP(u,vec2f(96.0),sd+17.0)*0.16+pm*0.28,0.0,1.0);var c=mix(vec3f(0.44,0.36,0.25),vec3f(0.62,0.53,0.39),smoothstep(0.15,0.85,rp));c=mix(c,c*1.15,sp*0.35);s.albedo=mix(c,mix(vec3f(0.24,0.22,0.2),vec3f(0.52,0.47,0.41),fract(pb.z*7.3)),pm*0.85);s.ao=clamp(0.74+0.26*rp-pm*0.1,0.45,1.0);s.rough=clamp(0.78-sp*0.48-pm*0.25+(1.0-rp)*0.08,0.18,0.94);s.metal=sp*0.25;s.mask=rp;return s;`,
  `let b=fbmP(u,vec2f(4.0,128.0),3u,sd+11.0)*0.55+vnoiseP(u,vec2f(8.0,256.0),sd+37.0)*0.3+vnoiseP(u,vec2f(64.0,256.0),sd+61.0)*0.15;let mv=fbmP(u,vec2f(4.0),3u,sd+83.0);s.height=clamp(0.42+b*0.26+mv*0.06,0.0,1.0);s.albedo=mix(vec3f(0.68,0.7,0.73),vec3f(0.84,0.86,0.89),b*0.75+mv*0.25);s.ao=clamp(0.92+0.08*b,0.85,1.0);s.rough=clamp(0.16+(1.0-b)*0.2+(0.5-mv)*0.04,0.1,0.42);s.metal=0.98;s.mask=b;return s;`,
  `let w=fract(vec2f(u.x+(fbmP(u,vec2f(4.0,8.0),3u,sd+5.0)-0.5)*0.09,u.y));let fs=smoothstep(0.03,0.18,voronoiP(w,vec2f(10.0,4.0),0.88,sd+17.0).y);let rd=ridgedP(w,vec2f(14.0,5.0),4u,sd+29.0);let h=clamp((0.22+0.78*fs)*(0.45+0.55*rd)*(0.8+0.2*fbmP(w,vec2f(28.0,14.0),3u,sd+47.0)),0.0,1.0);var c=mix(vec3f(0.055,0.038,0.028),vec3f(0.18,0.115,0.075),smoothstep(0.15,0.65,h));c=mix(c,vec3f(0.28,0.165,0.105),smoothstep(0.55,0.9,rd)*fs*0.65);let lc=smoothstep(0.7,0.86,fbmP(u,vec2f(16.0),3u,sd+73.0))*fs;s.height=h;s.albedo=mix(c,vec3f(0.42,0.47,0.36),lc*0.65);s.ao=clamp(0.22+0.78*fs*(0.75+0.25*rd),0.15,1.0);s.rough=clamp(0.84+(1.0-fs)*0.12-lc*0.06,0.68,0.98);s.mask=fs;return s;`,
  `let b=fbmP(u,vec2f(4.0,128.0),3u,sd+13.0)*0.62+vnoiseP(u,vec2f(8.0,256.0),sd+41.0)*0.38;let p=fbmP(u,vec2f(6.0),3u,sd+67.0);s.albedo=mix(mix(vec3f(0.76,0.56,0.22),vec3f(0.95,0.77,0.38),0.35+0.5*b+0.15*p),vec3f(0.58,0.42,0.18),smoothstep(0.66,0.9,p)*0.22);s.height=clamp(0.45+b*0.22,0.0,1.0);s.ao=clamp(0.9+0.1*b,0.84,1.0);s.rough=clamp(0.15+(1.0-b)*0.19+smoothstep(0.65,0.92,p)*0.14,0.1,0.46);s.metal=0.96;s.mask=b;return s;`,
  `let nd=max(max(fbmP(u,vec2f(24.0,6.0),3u,sd+9.0),fbmP(fract(u+vec2f(0.37,0.19)),vec2f(6.0,24.0),3u,sd+23.0)),ridgedP(fract(vec2f(u.x+u.y,u.x-u.y)),vec2f(18.0),3u,sd+51.0)*0.85);let cl=voronoiP(u,vec2f(12.0),0.9,sd+77.0);let h=clamp(nd*0.72+(1.0-cl.x)*0.28,0.0,1.0);var c=mix(vec3f(0.035,0.095,0.042),vec3f(0.085,0.195,0.072),smoothstep(0.25,0.7,h));s.height=h;s.albedo=mix(c,vec3f(0.175,0.295,0.095),smoothstep(0.68,0.94,nd)*(0.5+0.5*cl.z));s.ao=clamp(0.35+0.65*smoothstep(0.15,0.85,h),0.22,1.0);s.rough=clamp(0.58+(1.0-nd)*0.26,0.42,0.88);s.mask=smoothstep(0.22,0.52,h);return s;`,
  `let cb=voronoiP(u,vec2f(7.0),0.88,sd+15.0);let st=ridgedP(u,vec2f(12.0,20.0),3u,sd+39.0);let mc=fbmP(u,vec2f(36.0),3u,sd+63.0);let ce=smoothstep(0.025,0.15,cb.y);s.height=clamp((0.2+0.8*ce)*(0.45+0.35*smoothstep(0.75,0.05,cb.x)+0.2*st),0.0,1.0);s.albedo=(mix(vec3f(0.03,0.035,0.042),mix(vec3f(0.08,0.09,0.105),vec3f(0.15,0.16,0.175),cb.z),ce)+vec3f(0.04,0.045,0.05)*smoothstep(0.65,0.95,st)*ce)*(0.85+0.3*mc);s.ao=clamp(0.25+0.75*ce,0.18,1.0);s.rough=clamp(0.22+(1.0-ce)*0.15+mc*0.22,0.12,0.62);s.metal=0.02;s.mask=ce;return s;`,
];

function buildSubsetBakeWgsl(indices) {
  const uniq = [...new Set(indices.filter((i) => i >= 0 && i < LAYER_SNIPS.length))].sort((a, b) => a - b);
  const body = uniq.map((l) => `if(l==${l}u){${LAYER_SNIPS[l]}}`).join('\n');
  return `${NOISE_WGSL}\nfn evM(l:u32,u:vec2f,sd:f32)->BakeSample{var s=BakeSample(vec3f(0.75),0.5,1.0,0.6,0.0,1.0);\n${body}\nreturn s;}\n@compute @workgroup_size(8,8,1)fn cs_bake_material(@builtin(global_invocation_id)g:vec3u){let s=u_bake.size;if(g.x>=s||g.y>=s){return;}let c=evM(u_bake.layerId,(vec2f(g.xy)+0.5)/f32(s),u_bake.seed);let p=vec2i(g.xy);textureStore(outAlbedo,p,vec4f(linearToSrgb(c.albedo),clamp(c.mask,0.0,1.0)));textureStore(outOrm,p,vec4f(clamp(c.ao,0.0,1.0),clamp(c.rough,0.04,1.0),clamp(c.metal,0.0,1.0),clamp(c.height,0.0,1.0)));}`;
}

export const BAKE_BUILTIN_WGSL = buildSubsetBakeWgsl([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

// WebGPU 1.0 legal fragment RENDER_ATTACHMENT pass writing rg8unorm normals (NO illegal STORAGE_BINDING on rg8unorm!).
// Physical bump height in metres (resolution-invariant slope across 128..2048px): slope = (heightMetres * size / tileSizeMetres) / 8.0
const FS_QUAD_VS = `@vertex fn vs_quad(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{return vec4f(vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0,0.0,1.0);}`;

export const BAKE_NORMAL_WGSL = `struct NP{sz:u32,heightM:f32,tileM:f32,p1:u32};@group(0)@binding(0)var<uniform>u:NP;@group(0)@binding(1)var sT:texture_2d<f32>;
${FS_QUAD_VS}
fn sH(p:vec2i,m:i32)->f32{return textureLoad(sT,vec2i(p.x&m,p.y&m),0).a;}
@fragment fn fs_bake_normal(@builtin(position)pos:vec4f)->@location(0)vec4f{
  let m=i32(u.sz-1u);let p=vec2i(pos.xy);
  let tl=sH(p+vec2i(-1,-1),m);let t=sH(p+vec2i(0,-1),m);let tr=sH(p+vec2i(1,-1),m);
  let l=sH(p+vec2i(-1,0),m);let r=sH(p+vec2i(1,0),m);
  let bl=sH(p+vec2i(-1,1),m);let b=sH(p+vec2i(0,1),m);let br=sH(p+vec2i(1,1),m);
  let k=(u.heightM*f32(u.sz)/max(u.tileM,0.01))*0.125;
  let n=normalize(vec3f(-((tr+2.0*r+br)-(tl+2.0*l+bl))*k,((bl+2.0*b+br)-(tl+2.0*t+tr))*k,1.0));
  return vec4f(n.xy*0.5+0.5,0.0,1.0);
}`;

// Fragment RENDER_ATTACHMENT normal mip downsampler for rg8unorm (reconstructs Z, averages, renormalizes).
export const MIP_NORMAL_FRAG_WGSL = `@group(0)@binding(0)var sT:texture_2d<f32>;
${FS_QUAD_VS}
fn decN(p:vec2i)->vec3f{let xy=textureLoad(sT,p,0).xy*2.0-1.0;return vec3f(xy,sqrt(max(1.0-dot(xy,xy),0.0025)));}
@fragment fn fs_mip_normal(@builtin(position)pos:vec4f)->@location(0)vec4f{
  let b=vec2i(pos.xy)*2;
  let n=(decN(b)+decN(b+vec2i(1,0))+decN(b+vec2i(0,1))+decN(b+vec2i(1,1)))*0.25;
  let nn=select(vec3f(0.0,0.0,1.0),normalize(n),dot(n,n)>1e-6);
  return vec4f(nn.xy*0.5+0.5,0.0,1.0);
}`;

// Fragment RENDER_ATTACHMENT pass packing external normal textures into rg8unorm.
export const EXT_NORMAL_FRAG_WGSL = `@group(0)@binding(0)var sT:texture_2d<f32>;@group(0)@binding(1)var sp:sampler;
struct FqOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_ext_norm(@builtin(vertex_index)v:u32)->FqOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return FqOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}
@fragment fn fs_ext_norm(i:FqOut)->@location(0)vec4f{let n=textureSampleLevel(sT,sp,i.uv,0.0);return vec4f(n.xy,0.0,1.0);}`;

// 16x16 workgroup 4-mip Albedo downsampler (<= 4 storage textures, 4 KB var<workgroup> <= 16 KB, linear-space filtering -> sRGB encode,
// plus premultiplied-alpha RGB weighting when u.p0 > 0u; cutout alpha coverage is preserved per mip by MIP_COV_WGSL).
export const MIP_ALBEDO_WG_WGSL = `struct MP{srcW:u32,mips:u32,p0:u32,p1:u32};
@group(0)@binding(0)var<uniform>u:MP;
@group(0)@binding(1)var srcTex:texture_2d<f32>;
@group(0)@binding(2)var dst0:texture_storage_2d<rgba8unorm,write>;
@group(0)@binding(3)var dst1:texture_storage_2d<rgba8unorm,write>;
@group(0)@binding(4)var dst2:texture_storage_2d<rgba8unorm,write>;
@group(0)@binding(5)var dst3:texture_storage_2d<rgba8unorm,write>;
var<workgroup>tile:array<vec4f,256>;
fn lin2srgb(c:vec3f)->vec3f{let x=clamp(c,vec3f(0.0),vec3f(1.0));return select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308));}
fn srgb2lin(c:vec3f)->vec3f{let x=clamp(c,vec3f(0.0),vec3f(1.0));return select(pow((x+0.055)/1.055,vec3f(2.4)),x/12.92,x<=vec3f(0.04045));}
fn loadLin(p:vec2i,mx:vec2i)->vec4f{let s=textureLoad(srcTex,min(p,mx),0);return vec4f(srgb2lin(s.rgb),s.a);}
fn combAlb(a:vec4f,b:vec4f,c:vec4f,d:vec4f)->vec4f{
  if(u.p0==0u){return(a+b+c+d)*0.25;}
  let wa=a.a+b.a+c.a+d.a;
  let rgb=select((a.rgb+b.rgb+c.rgb+d.rgb)*0.25,(a.rgb*a.a+b.rgb*b.a+c.rgb*c.a+d.rgb*d.a)/max(wa,1e-4),wa>1e-4);
  return vec4f(rgb,wa*0.25);
}
@compute @workgroup_size(16,16,1)fn cs_mip_albedo_wg(@builtin(global_invocation_id)gid:vec3u,@builtin(local_invocation_id)lid:vec3u,@builtin(workgroup_id)wid:vec3u){
  let mx=vec2i(i32(max(u.srcW,1u))-1);
  let b=vec2i(gid.xy)*2;
  let avg=combAlb(loadLin(b,mx),loadLin(b+vec2i(1,0),mx),loadLin(b+vec2i(0,1),mx),loadLin(b+vec2i(1,1),mx));
  let idx=lid.y*16u+lid.x;tile[idx]=avg;
  let w0=max(1u,u.srcW>>1u);
  if(gid.x<w0&&gid.y<w0){textureStore(dst0,vec2i(gid.xy),vec4f(lin2srgb(avg.rgb),avg.a));}
  if(u.mips<2u){return;}
  workgroupBarrier();
  if((lid.x&1u)==0u&&(lid.y&1u)==0u){
    let v=combAlb(tile[idx],tile[idx+1u],tile[idx+16u],tile[idx+17u]);tile[idx]=v;
    let p1=vec2u(wid.xy*8u+(lid.xy>>vec2u(1u)));let w1=max(1u,u.srcW>>2u);
    if(p1.x<w1&&p1.y<w1){textureStore(dst1,vec2i(p1),vec4f(lin2srgb(v.rgb),v.a));}
  }
  if(u.mips<3u){return;}
  workgroupBarrier();
  if((lid.x&3u)==0u&&(lid.y&3u)==0u){
    let v=combAlb(tile[idx],tile[idx+2u],tile[idx+32u],tile[idx+34u]);tile[idx]=v;
    let p2=vec2u(wid.xy*4u+(lid.xy>>vec2u(2u)));let w2=max(1u,u.srcW>>3u);
    if(p2.x<w2&&p2.y<w2){textureStore(dst2,vec2i(p2),vec4f(lin2srgb(v.rgb),v.a));}
  }
  if(u.mips<4u){return;}
  workgroupBarrier();
  if((lid.x&7u)==0u&&(lid.y&7u)==0u){
    let v=combAlb(tile[idx],tile[idx+4u],tile[idx+64u],tile[idx+68u]);
    let p3=vec2u(wid.xy*2u+(lid.xy>>vec2u(3u)));let w3=max(1u,u.srcW>>4u);
    if(p3.x<w3&&p3.y<w3){textureStore(dst3,vec2i(p3),vec4f(lin2srgb(v.rgb),v.a));}
  }
}`;

// Per-mip whole-picture alpha-coverage preservation (Castano 2010): counts 4x4 bilinear subsamples passing alphaCutoff
// on mip 0, binary-searches a per-mip alpha scale over [0, 16] to match mip-0 coverage, then rescales that mip's alpha.
const COV_SEARCH_STEPS = 12;
export const MIP_COV_WGSL = `struct CP{w:u32,srcW:u32,cutQ:u32,mode:u32};
@group(0)@binding(0)var<uniform>u:CP;
@group(0)@binding(1)var srcTex:texture_2d<f32>;
@group(0)@binding(2)var<storage,read_write>cov:array<atomic<u32>,4>;
@group(0)@binding(3)var dstTex:texture_storage_2d<rgba8unorm,write>;
var<workgroup>wgSum:atomic<u32>;
@compute @workgroup_size(16,16,1)fn cs_cov_count(@builtin(global_invocation_id)gid:vec3u,@builtin(local_invocation_index)li:u32){
  if(li==0u){atomicStore(&wgSum,0u);}
  workgroupBarrier();
  let w=max(u.w,1u);
  var hits=0u;
  if(gid.x<w&&gid.y<w){
    let cut=f32(u.cutQ)*0.001;
    let sc=select(1.0,0.5*(bitcast<f32>(atomicLoad(&cov[2]))+bitcast<f32>(atomicLoad(&cov[3]))),u.mode!=0u);
    let x0=i32(gid.x);let y0=i32(gid.y);let x1=i32((gid.x+1u)%w);let y1=i32((gid.y+1u)%w);
    let a00=clamp(textureLoad(srcTex,vec2i(x0,y0),0).a*sc,0.0,1.0);
    let a10=clamp(textureLoad(srcTex,vec2i(x1,y0),0).a*sc,0.0,1.0);
    let a01=clamp(textureLoad(srcTex,vec2i(x0,y1),0).a*sc,0.0,1.0);
    let a11=clamp(textureLoad(srcTex,vec2i(x1,y1),0).a*sc,0.0,1.0);
    for(var sy=0u;sy<4u;sy++){
      let fy=(f32(sy)+0.5)*0.25;let r0=mix(a00,a01,fy);let r1=mix(a10,a11,fy);
      for(var sx=0u;sx<4u;sx++){if(mix(r0,r1,(f32(sx)+0.5)*0.25)>=cut){hits+=1u;}}
    }
  }
  if(hits!=0u){atomicAdd(&wgSum,hits);}
  workgroupBarrier();
  if(li==0u){
    let tot=atomicLoad(&wgSum);
    if(tot!=0u){if(u.mode==0u){atomicAdd(&cov[0],tot);}else{atomicAdd(&cov[1],tot);}}
  }
}
@compute @workgroup_size(1,1,1)fn cs_cov_step(){
  if(u.mode==0u){
    atomicStore(&cov[0],0u);atomicStore(&cov[1],0u);
    atomicStore(&cov[2],bitcast<u32>(0.0));atomicStore(&cov[3],bitcast<u32>(16.0));
  }else if(u.mode==1u){
    atomicStore(&cov[1],0u);
    atomicStore(&cov[2],bitcast<u32>(0.0));atomicStore(&cov[3],bitcast<u32>(16.0));
  }else{
    let t0=f32(atomicLoad(&cov[0]))/max(f32(u.srcW)*f32(u.srcW)*16.0,1.0);
    let cm=f32(atomicLoad(&cov[1]))/max(f32(u.w)*f32(u.w)*16.0,1.0);
    let lo=bitcast<f32>(atomicLoad(&cov[2]));let hi=bitcast<f32>(atomicLoad(&cov[3]));
    let mid=0.5*(lo+hi);
    if(cm<t0){atomicStore(&cov[2],bitcast<u32>(mid));}else{atomicStore(&cov[3],bitcast<u32>(mid));}
    atomicStore(&cov[1],0u);
  }
}
@compute @workgroup_size(16,16,1)fn cs_cov_scale(@builtin(global_invocation_id)gid:vec3u){
  let w=max(u.w,1u);
  if(gid.x>=w||gid.y>=w){return;}
  let t0=f32(atomicLoad(&cov[0]))/max(f32(u.srcW)*f32(u.srcW)*16.0,1.0);
  let sc=select(0.5*(bitcast<f32>(atomicLoad(&cov[2]))+bitcast<f32>(atomicLoad(&cov[3]))),1.0,t0<=0.0001||t0>=0.9999);
  let c=textureLoad(srcTex,vec2i(gid.xy),0);
  textureStore(dstTex,vec2i(gid.xy),vec4f(c.rgb,clamp(c.a*sc,0.0,1.0)));
}`;

/** CPU mirror of MIP_COV_WGSL 4x4 clamped-bilinear alpha coverage measurement (0..1). */
export function measureAlphaCoverageCpu(alpha, w, cutoff = 0.5, scale = 1) {
  const n = Math.max(1, w | 0);
  let hits = 0;
  for (let y = 0; y < n; y++) {
    const y1 = (y + 1) % n;
    for (let x = 0; x < n; x++) {
      const x1 = (x + 1) % n;
      const a00 = Math.min(1, Math.max(0, alpha[y * n + x] * scale));
      const a10 = Math.min(1, Math.max(0, alpha[y * n + x1] * scale));
      const a01 = Math.min(1, Math.max(0, alpha[y1 * n + x] * scale));
      const a11 = Math.min(1, Math.max(0, alpha[y1 * n + x1] * scale));
      for (let sy = 0; sy < 4; sy++) {
        const fy = (sy + 0.5) * 0.25;
        const r0 = a00 + (a01 - a00) * fy;
        const r1 = a10 + (a11 - a10) * fy;
        for (let sx = 0; sx < 4; sx++) {
          if (r0 + (r1 - r0) * ((sx + 0.5) * 0.25) >= cutoff) hits++;
        }
      }
    }
  }
  return hits / (n * n * 16);
}

/** CPU mirror of MIP_COV_WGSL binary-search alpha scale solver matching targetCoverage at cutoff. */
export function solveAlphaCoverageScaleCpu(alpha, w, targetCoverage, cutoff = 0.5, steps = COV_SEARCH_STEPS) {
  if (targetCoverage <= 0.0001 || targetCoverage >= 0.9999) return 1;
  let lo = 0, hi = 16;
  for (let i = 0; i < steps; i++) {
    const mid = 0.5 * (lo + hi);
    if (measureAlphaCoverageCpu(alpha, w, cutoff, mid) < targetCoverage) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** CPU mirror of MIP_ORM_VMF_WG_WGSL Neubelt-Pettineo (2013) vMF normal-variance -> GGX roughness. */
export function vmfRoughnessCpu(baseRough, avgN) {
  const nx = avgN[0] ?? 0, ny = avgN[1] ?? 0, nz = avgN[2] ?? 1;
  const r = Math.min(1, Math.max(0.001, Math.hypot(nx, ny, nz)));
  if (r >= 0.9995) return baseRough;
  const kappa = (3 * r - r * r * r) / Math.max(1 - r * r, 1e-4);
  const variance = 0.25 / Math.max(kappa, 1e-4);
  const a = baseRough * baseRough;
  const aFiltered = Math.sqrt(Math.min(1, Math.max(2.56e-6, a * a + 2 * variance)));
  return Math.min(1, Math.max(0.04, Math.sqrt(aFiltered)));
}

// 16x16 workgroup 4-mip ORM downsampler with Neubelt-Pettineo (2013) vMF normal-variance -> GGX roughness filtering!
// Strictly <= 4 storage textures per stage and 8 KB var<workgroup> (<= 16 KB limit).
// Keeps raw unfiltered roughness in ormTile so vmfRough applies once per mip on store without compounding across the 4-mip batch.
export const MIP_ORM_VMF_WG_WGSL = `struct MP{srcW:u32,mips:u32,p0:u32,p1:u32};
@group(0)@binding(0)var<uniform>u:MP;
@group(0)@binding(1)var srcOrm:texture_2d<f32>;
@group(0)@binding(2)var srcNorm:texture_2d<f32>;
@group(0)@binding(3)var dst0:texture_storage_2d<rgba8unorm,write>;
@group(0)@binding(4)var dst1:texture_storage_2d<rgba8unorm,write>;
@group(0)@binding(5)var dst2:texture_storage_2d<rgba8unorm,write>;
@group(0)@binding(6)var dst3:texture_storage_2d<rgba8unorm,write>;
var<workgroup>ormTile:array<vec4f,256>;
var<workgroup>nrmTile:array<vec4f,256>;
fn loadN(p:vec2i,mx:vec2i)->vec4f{let xy=textureLoad(srcNorm,min(p,mx),0).xy*2.0-1.0;return vec4f(xy,sqrt(max(1.0-dot(xy,xy),0.0025)),1.0);}
fn vmfRough(baseRough:f32,avgN:vec3f)->f32{
  let r=clamp(length(avgN),0.001,1.0);
  if(r>=0.9995){return baseRough;}
  let kappa=(3.0*r-r*r*r)/max(1.0-r*r,1e-4);
  let variance=0.25/max(kappa,1e-4);
  let a=baseRough*baseRough;
  let aFiltered=sqrt(clamp(a*a+2.0*variance,2.56e-6,1.0));
  return clamp(sqrt(aFiltered),0.04,1.0);
}
@compute @workgroup_size(16,16,1)fn cs_mip_orm_vmf(@builtin(global_invocation_id)gid:vec3u,@builtin(local_invocation_id)lid:vec3u,@builtin(workgroup_id)wid:vec3u){
  let mx=vec2i(i32(max(u.srcW,1u))-1);let b=vec2i(gid.xy)*2;
  let o=(textureLoad(srcOrm,min(b,mx),0)+textureLoad(srcOrm,min(b+vec2i(1,0),mx),0)+textureLoad(srcOrm,min(b+vec2i(0,1),mx),0)+textureLoad(srcOrm,min(b+vec2i(1,1),mx),0))*0.25;
  let n=(loadN(b,mx)+loadN(b+vec2i(1,0),mx)+loadN(b+vec2i(0,1),mx)+loadN(b+vec2i(1,1),mx))*0.25;
  let idx=lid.y*16u+lid.x;ormTile[idx]=o;nrmTile[idx]=n;
  let w0=max(1u,u.srcW>>1u);
  if(gid.x<w0&&gid.y<w0){textureStore(dst0,vec2i(gid.xy),vec4f(o.r,vmfRough(o.g,n.xyz),o.ba));}
  if(u.mips<2u){return;}
  workgroupBarrier();
  if((lid.x&1u)==0u&&(lid.y&1u)==0u){
    let o1=(ormTile[idx]+ormTile[idx+1u]+ormTile[idx+16u]+ormTile[idx+17u])*0.25;
    let n1=(nrmTile[idx]+nrmTile[idx+1u]+nrmTile[idx+16u]+nrmTile[idx+17u])*0.25;
    ormTile[idx]=o1;nrmTile[idx]=n1;
    let p1=vec2u(wid.xy*8u+(lid.xy>>vec2u(1u)));let w1=max(1u,u.srcW>>2u);
    if(p1.x<w1&&p1.y<w1){textureStore(dst1,vec2i(p1),vec4f(o1.r,vmfRough(o1.g,n1.xyz),o1.ba));}
  }
  if(u.mips<3u){return;}
  workgroupBarrier();
  if((lid.x&3u)==0u&&(lid.y&3u)==0u){
    let o2=(ormTile[idx]+ormTile[idx+2u]+ormTile[idx+32u]+ormTile[idx+34u])*0.25;
    let n2=(nrmTile[idx]+nrmTile[idx+2u]+nrmTile[idx+32u]+nrmTile[idx+34u])*0.25;
    ormTile[idx]=o2;nrmTile[idx]=n2;
    let p2=vec2u(wid.xy*4u+(lid.xy>>vec2u(2u)));let w2=max(1u,u.srcW>>3u);
    if(p2.x<w2&&p2.y<w2){textureStore(dst2,vec2i(p2),vec4f(o2.r,vmfRough(o2.g,n2.xyz),o2.ba));}
  }
  if(u.mips<4u){return;}
  workgroupBarrier();
  if((lid.x&7u)==0u&&(lid.y&7u)==0u){
    let o3=(ormTile[idx]+ormTile[idx+4u]+ormTile[idx+64u]+ormTile[idx+68u])*0.25;
    let n3=(nrmTile[idx]+nrmTile[idx+4u]+nrmTile[idx+64u]+nrmTile[idx+68u])*0.25;
    let p3=vec2u(wid.xy*2u+(lid.xy>>vec2u(3u)));let w3=max(1u,u.srcW>>4u);
    if(p3.x<w3&&p3.y<w3){textureStore(dst3,vec2i(p3),vec4f(o3.r,vmfRough(o3.g,n3.xyz),o3.ba));}
  }
}`;

// External pack compute shader:
// - Does NOT linearize sRGB inputs (albedoArray uses viewFormats:['rgba8unorm-srgb'] hardware sRGB decode -> eliminates dark banding!)
// - flag & 1: input is LINEAR and target is sRGB-viewed albedoArray -> encode linearToSrgb
// - flag & 2: pack ORM (R=occ if flag&4 else 1, G=rough, B=metal, A=trans if flag&16 else 1)
// - flag & 32: pack aux layer (RGB=aniso if flag&64 else (1,0.5,1), A=thick.g if flag&128 else 1)
// - flag & 256: opaque scan, pack signed relief into unused alpha
// - flag & 512: pack sheen slice (RGB=sheenColor [lin2srgb if flag&1], A=sheenRoughness.a linear)
// - flag & 1024: pack iridescence slice (R=irid.r, G=iridThick.g, BA=1.0)
export const EXT_PACK_WGSL = `struct EP{sz:u32,fl:u32,p0:u32,p1:u32};@group(0)@binding(0)var<uniform>u:EP;@group(0)@binding(1)var aT:texture_2d<f32>;@group(0)@binding(2)var bT:texture_2d<f32>;@group(0)@binding(3)var sp:sampler;@group(0)@binding(4)var dT:texture_storage_2d<rgba8unorm,write>;@group(0)@binding(5)var cT:texture_2d<f32>;
fn scanValley(uv:vec2f,stepUv:vec2f)->f32{let u=vec2f(stepUv.x,0.);let v=vec2f(0.,stepUv.y);let x=textureSampleLevel(bT,sp,fract(uv-u),0.).x-textureSampleLevel(bT,sp,fract(uv+u),0.).x;let y=textureSampleLevel(bT,sp,fract(uv+v),0.).y-textureSampleLevel(bT,sp,fract(uv-v),0.).y;return x+y;}
fn scanRelief(uv:vec2f,center:vec3f)->f32{let pitch=vec2f(1.)/vec2f(textureDimensions(bT,0));let cavity=scanValley(uv,1.5*pitch)*.62+scanValley(uv,5.5*pitch)*.38;let d=vec2f(3.5)/vec2f(textureDimensions(aT,0));let e=vec2f(-d.x,d.y);let mean=(textureSampleLevel(aT,sp,fract(uv+d),0.).rgb+textureSampleLevel(aT,sp,fract(uv-d),0.).rgb+textureSampleLevel(aT,sp,fract(uv+e),0.).rgb+textureSampleLevel(aT,sp,fract(uv-e),0.).rgb)*.25;let contrast=dot(mean-center,vec3f(.213,.715,.072));return clamp(.5+.8*cavity+1.5*contrast,0.,1.);}
fn lin2srgb(c:vec3f)->vec3f{let x=clamp(c,vec3f(0.0),vec3f(1.0));return select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308));}
@compute @workgroup_size(8,8,1)fn cs_ext_pack(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.sz||g.y>=u.sz){return;}let uv=(vec2f(g.xy)+0.5)/f32(u.sz);let a=textureSampleLevel(aT,sp,uv,0.0);var o=a;
if((u.fl&1u)!=0u){o=vec4f(lin2srgb(a.rgb),a.a);}
if((u.fl&256u)!=0u){o.a=scanRelief(uv,a.rgb);}
if((u.fl&2u)!=0u){let b=textureSampleLevel(bT,sp,uv,0.0);let tr=select(1.0,textureSampleLevel(cT,sp,uv,0.0).r,(u.fl&16u)!=0u);o=vec4f(select(1.0,b.r,(u.fl&4u)!=0u),a.g,a.b,tr);}
if((u.fl&32u)!=0u){let an=select(vec3f(1.0,0.5,1.0),a.rgb,(u.fl&64u)!=0u);let th=select(1.0,textureSampleLevel(bT,sp,uv,0.0).g,(u.fl&128u)!=0u);o=vec4f(an,th);}
if((u.fl&512u)!=0u){o=vec4f(select(a.rgb,lin2srgb(a.rgb),(u.fl&1u)!=0u),textureSampleLevel(bT,sp,uv,0.0).a);}
if((u.fl&1024u)!=0u){o=vec4f(a.r,textureSampleLevel(bT,sp,uv,0.0).g,1.0,1.0);}textureStore(dT,vec2i(g.xy),o);}`;

// Texture creation helpers enforcing WebGPU 1.0 legality:
// - Albedo: rgba8unorm + viewFormats:['rgba8unorm-srgb'], sampling view specifies usage: GPUTextureUsage.TEXTURE_BINDING
// - Normal: rg8unorm + RENDER_ATTACHMENT (ZERO STORAGE_BINDING!)
// - ORM: rgba8unorm + STORAGE_BINDING
const mkAlbedoArr = (d, s, l, m) => d.createTexture({
  size: [s, s, l], mipLevelCount: m, dimension: '2d', format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'],
  usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
});
const mkNormalArr = (d, s, l, m) => d.createTexture({
  size: [s, s, l], mipLevelCount: m, dimension: '2d', format: 'rg8unorm',
  usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
});
const mkOrmArr = (d, s, l, m) => d.createTexture({
  size: [s, s, l], mipLevelCount: m, dimension: '2d', format: 'rgba8unorm',
  usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
});
const v2d = (t, l, m, extra) => t.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1, ...extra });
const arrV = (t, l, m) => t.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: l, baseMipLevel: 0, mipLevelCount: m });
const srgbArrV = (t, l, m) => t.createView({ dimension: '2d-array', format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING, baseArrayLayer: 0, arrayLayerCount: l, baseMipLevel: 0, mipLevelCount: m });

function buildMipUniBuf(device, size, mips, alphaCutoffQ = 0) {
  const passes = Math.max(1, Math.ceil((mips - 1) / 4));
  const cq = Math.max(0, Math.min(999, alphaCutoffQ | 0));
  const covSlots = cq > 0 && mips > 1 ? 1 + (mips - 1) * 2 : 0;
  const ab = new ArrayBuffer((passes + covSlots) * 256);
  for (let p = 0; p < passes; p++) {
    const startMip = p * 4;
    const count = Math.min(4, mips - 1 - startMip);
    new Uint32Array(ab, p * 256, 4).set([Math.max(1, size >> startMip), count, cq, 0]);
  }
  if (covSlots > 0) {
    new Uint32Array(ab, passes * 256, 4).set([size, size, cq, 0]);
    for (let m = 1; m < mips; m++) {
      const wM = Math.max(1, size >> m);
      const base = (passes + 1 + (m - 1) * 2) * 256;
      new Uint32Array(ab, base, 4).set([wM, size, cq, 1]);
      new Uint32Array(ab, base + 256, 4).set([wM, size, cq, 2]);
    }
  }
  const b = device.createBuffer({ label: 'pbr-mip-uniforms', size: ab.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(b, 0, ab);
  return b;
}

function ensureCovCtx(device, ctx) {
  if (ctx.covCtx) return ctx.covCtx;
  const C = GPUShaderStage.COMPUTE;
  const uni = { buffer: { type: 'uniform' } };
  const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } };
  const sBuf = { buffer: { type: 'storage' } };
  const sto = { storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } };
  const countBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, ...uni }, { binding: 1, visibility: C, ...t2 }, { binding: 2, visibility: C, ...sBuf }] });
  const stepBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, ...uni }, { binding: 2, visibility: C, ...sBuf }] });
  const scaleBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, ...uni }, { binding: 1, visibility: C, ...t2 }, { binding: 2, visibility: C, ...sBuf }, { binding: 3, visibility: C, ...sto }] });
  const mod = device.createShaderModule({ code: MIP_COV_WGSL });
  const countPipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [countBgl] }), compute: { module: mod, entryPoint: 'cs_cov_count' } });
  const stepPipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [stepBgl] }), compute: { module: mod, entryPoint: 'cs_cov_step' } });
  const scalePipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [scaleBgl] }), compute: { module: mod, entryPoint: 'cs_cov_scale' } });
  const covBuf = device.createBuffer({ label: 'pbr-mip-cov-state', size: 16, usage: GPUBufferUsage.STORAGE });
  return (ctx.covCtx = { countBgl, stepBgl, scaleBgl, countPipe, stepPipe, scalePipe, covBuf });
}

/** Run 4-mip workgroup chain for albedo (sRGB-aware + per-mip cutout alpha coverage), 4-mip workgroup vMF chain for ORM, and fragment render passes for rg8unorm normals. */
function runPbrMipChains(device, encoder, ctx, uniBuf, size, mips, { albedoLayers = [], normalLayers = [], ormLayers = [], cutUniBuf = null, normalMipOffset = 0, temps = null }) {
  if (mips <= 1) return;
  // 1. Normal mip chain via fragment RENDER_ATTACHMENT passes (100% WebGPU 1.0 legal for rg8unorm!)
  for (const [tex, layer] of normalLayers) {
    for (let m = 1; m < mips; m++) {
      const rp = encoder.beginRenderPass({ label: 'pbr-mip-normal', colorAttachments: [{ view: v2d(tex, layer, m), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.5, g: 0.5, b: 0, a: 1 } }] });
      rp.setPipeline(ctx.mipNormPipe);
      rp.setBindGroup(0, device.createBindGroup({ layout: ctx.mipNormBgl, entries: [{ binding: 0, resource: v2d(tex, layer, m - 1) }] }));
      rp.draw(3);
      rp.end();
    }
  }
  const passes = Math.ceil((mips - 1) / 4);
  // 2. Albedo 4-mip workgroup downsampler (linear filtering -> sRGB encode; premultiplied RGB for cutouts)
  if (albedoLayers.length) {
    for (let p = 0; p < passes; p++) {
      const startMip = p * 4;
      const srcW = Math.max(1, size >> startMip);
      const wg = Math.ceil(Math.max(1, srcW >> 1) / 16);
      const cp = encoder.beginComputePass({ label: 'pbr-mip-albedo' });
      cp.setPipeline(ctx.mipAlbPipe);
      for (const [tex, layer, isCutout, layerCutUni] of albedoLayers) {
        const cu = isCutout ? (layerCutUni ?? cutUniBuf) : null;
        const dst = (k) => (startMip + 1 + k < mips
          ? v2d(tex, layer, startMip + 1 + k, { format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING })
          : ctx.dummyViews[k - 1]);
        cp.setBindGroup(0, device.createBindGroup({
          layout: ctx.mipAlbBgl,
          entries: [
            { binding: 0, resource: { buffer: cu || uniBuf, offset: p * 256, size: 16 } },
            { binding: 1, resource: v2d(tex, layer, startMip, { format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }) },
            { binding: 2, resource: dst(0) },
            { binding: 3, resource: dst(1) },
            { binding: 4, resource: dst(2) },
            { binding: 5, resource: dst(3) },
          ],
        }));
        cp.dispatchWorkgroups(wg, wg, 1);
      }
      cp.end();
    }
    // 2b. Per-mip alpha-coverage preservation for cutout layers: match mip-0 bilinear coverage at each mip's alphaCutoff.
    const cutoutLayers = albedoLayers.filter((e) => e[2] && (e[3] ?? cutUniBuf));
    if (cutoutLayers.length) {
      const cc = ensureCovCtx(device, ctx);
      const half = Math.max(1, size >> 1);
      const covScratch = device.createTexture({
        label: 'pbr-mip-cov-scratch',
        size: [half, half, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      const covScratchView = covScratch.createView({ format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING });
      if (temps) temps.push(covScratch);
      else device.queue.onSubmittedWorkDone().then(() => { try { covScratch.destroy(); } catch { /* went with the device */ } });
      const covRes = { buffer: cc.covBuf, offset: 0, size: 16 };
      const runStep = (uBuf, off) => {
        const cp = encoder.beginComputePass({ label: 'pbr-mip-cov-step' });
        cp.setPipeline(cc.stepPipe);
        cp.setBindGroup(0, device.createBindGroup({ layout: cc.stepBgl, entries: [{ binding: 0, resource: { buffer: uBuf, offset: off, size: 16 } }, { binding: 2, resource: covRes }] }));
        cp.dispatchWorkgroups(1, 1, 1);
        cp.end();
      };
      const runCount = (uBuf, off, texView, w) => {
        const wg = Math.ceil(Math.max(1, w) / 16);
        const cp = encoder.beginComputePass({ label: 'pbr-mip-cov-count' });
        cp.setPipeline(cc.countPipe);
        cp.setBindGroup(0, device.createBindGroup({ layout: cc.countBgl, entries: [{ binding: 0, resource: { buffer: uBuf, offset: off, size: 16 } }, { binding: 1, resource: texView }, { binding: 2, resource: covRes }] }));
        cp.dispatchWorkgroups(wg, wg, 1);
        cp.end();
      };
      for (const [tex, layer, , layerCutUni] of cutoutLayers) {
        const cu = layerCutUni ?? cutUniBuf;
        const m0Off = passes * 256;
        runStep(cu, m0Off);
        runCount(cu, m0Off, v2d(tex, layer, 0, { format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }), size);
        for (let m = 1; m < mips; m++) {
          const wM = Math.max(1, size >> m);
          const slot1 = (passes + 1 + (m - 1) * 2) * 256;
          const slot2 = slot1 + 256;
          const mipView = v2d(tex, layer, m, { format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
          runStep(cu, slot1);
          for (let it = 0; it < COV_SEARCH_STEPS; it++) {
            runCount(cu, slot1, mipView, wM);
            runStep(cu, slot2);
          }
          const wg = Math.ceil(wM / 16);
          const cp = encoder.beginComputePass({ label: 'pbr-mip-cov-scale' });
          cp.setPipeline(cc.scalePipe);
          cp.setBindGroup(0, device.createBindGroup({
            layout: cc.scaleBgl,
            entries: [
              { binding: 0, resource: { buffer: cu, offset: slot1, size: 16 } },
              { binding: 1, resource: mipView },
              { binding: 2, resource: covRes },
              { binding: 3, resource: covScratchView },
            ],
          }));
          cp.dispatchWorkgroups(wg, wg, 1);
          cp.end();
          encoder.copyTextureToTexture({ texture: covScratch, origin: [0, 0, 0] }, { texture: tex, mipLevel: m, origin: [0, 0, layer] }, [wM, wM, 1]);
        }
      }
    }
  }
  // 3. ORM + Neubelt-Pettineo vMF normal-variance -> GGX roughness 4-mip workgroup downsampler
  if (ormLayers.length) {
    for (let p = 0; p < passes; p++) {
      const startMip = p * 4;
      const srcW = Math.max(1, size >> startMip);
      const wg = Math.ceil(Math.max(1, srcW >> 1) / 16);
      const cp = encoder.beginComputePass({ label: 'pbr-mip-orm-vmf' });
      cp.setPipeline(ctx.mipOrmPipe);
      for (const [ormTex, normTex, layer] of ormLayers) {
        const dst = (k) => (startMip + 1 + k < mips ? v2d(ormTex, layer, startMip + 1 + k) : ctx.dummyViews[k - 1]);
        cp.setBindGroup(0, device.createBindGroup({
          layout: ctx.mipOrmBgl,
          entries: [
            { binding: 0, resource: { buffer: uniBuf, offset: p * 256, size: 16 } },
            { binding: 1, resource: v2d(ormTex, layer, startMip) },
            { binding: 2, resource: v2d(normTex, layer, startMip + normalMipOffset) },
            { binding: 3, resource: dst(0) },
            { binding: 4, resource: dst(1) },
            { binding: 5, resource: dst(2) },
            { binding: 6, resource: dst(3) },
          ],
        }));
        cp.dispatchWorkgroups(wg, wg, 1);
      }
      cp.end();
    }
  }
}

function fmtUniformWgslLiteral(type, val) {
  const f = (n) => { const x = Number.isFinite(Number(n)) ? Number(n) : 0; const s = String(x); return s.includes('.') || s.includes('e') || s.includes('E') ? s : s + '.0'; };
  if (type === 'bool') return val ? 'true' : 'false';
  if (type === 'f32') return f(Array.isArray(val) ? val[0] : val);
  const w = type === 'vec4' ? 4 : type === 'vec3' ? 3 : 2;
  const arr = Array.isArray(val) || ArrayBuffer.isView(val) ? val : [val ?? 0, val ?? 0, val ?? 0, val ?? 0];
  const parts = [];
  for (let i = 0; i < w; i++) parts.push(f(arr[i] ?? 0));
  return `vec${w}<f32>(${parts.join(',')})`;
}

/** Build a WebGPU 1.0 compute bake shader from a defineMaterial() WGSL graph (supports ao, sheen, transmission & sRGB encode). */
export function buildCustomFieldBakeWgsl(customWgsl, ext = null) {
  const s = String(customWgsl || '');
  if (/\bfn\s+g4_eval_material\b/.test(s)) {
    const inBody = /\bstruct\s+G4FieldInput\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
    const bakeMap = {
      pos: 'wp', normal: 'vec3f(0.0,1.0,0.0)', uv: 'uv', time: '0.0', materialId: 'u_bake.layerId', curvature: '0.0', cavity: '1.0', thickness: '1.0',
      viewDir: 'vec3f(0.0,1.0,0.0)', cameraPos: 'vec3f(0.0,2.0,0.0)', tangent: 'vec4f(1.0,0.0,0.0,1.0)', worldTan: 'vec4f(1.0,0.0,0.0,1.0)', uv1: 'uv', localPos: 'wp',
    };
    const bakeArgs = [];
    for (const fm of inBody.matchAll(/([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,;]+)/g)) {
      const fnm = fm[1], ftp = fm[2].trim();
      if (fnm === 'vCol' || fnm === 'vertexColor') bakeArgs.push(ftp.startsWith('vec3') ? 'vec3f(1.0)' : 'vec4f(1.0)');
      else if (fnm in bakeMap) bakeArgs.push(bakeMap[fnm]);
      else bakeArgs.push(ftp.startsWith('vec4') ? 'vec4f(0.0)' : ftp.startsWith('vec3') ? 'vec3f(0.0)' : ftp.startsWith('vec2') ? 'vec2f(0.0)' : ftp === 'u32' ? '0u' : ftp === 'i32' ? '0' : ftp === 'bool' ? 'false' : '0.0');
    }
    const a = bakeArgs.length ? bakeArgs.join(',') : 'wp,vec3f(0.0,1.0,0.0),uv,0.0,0.0,1.0,1.0';
    let uniInit = '';
    if (/\bstruct\s+G4FieldUniforms\b/.test(s)) {
      const hasDefFn = /\bfn\s+g4_default_uniforms\b/.test(s);
      const fields = extractFieldUniforms({ ...(ext?.fieldGraph || {}), wgsl: s });
      const overrides = ext?.uniforms ?? {};
      const inits = fields.map((fl) => {
        const hasOv = overrides[fl.name] !== undefined || overrides[fl.wgslField] !== undefined;
        if (hasDefFn && !hasOv) return '';
        const val = overrides[fl.name] !== undefined ? overrides[fl.name] : (overrides[fl.wgslField] !== undefined ? overrides[fl.wgslField] : fl.defaultValue);
        return `g4u.${fl.wgslField}=${fmtUniformWgslLiteral(fl.type, val)};`;
      }).join('');
      uniInit = hasDefFn ? `var g4u:G4FieldUniforms=g4_default_uniforms();${inits}let m=g4_eval_material(inp,g4u);` : `var g4u:G4FieldUniforms;${inits}let m=g4_eval_material(inp,g4u);`;
    } else {
      uniInit = 'let m=g4_eval_material(inp);';
    }
    const hasAo = /\bao\s*:/.test(s);
    const hasSheen = /\bsheen\s*:/.test(s);
    const hasTrans = /\btransmission\s*:/.test(s);
    const hasHeight = /\bheight\s*:/.test(s);
    // Optional sheen blends softly into diffuse edge albedo at bake time when authored; transmission/height pack into orm.a.
    const albExpr = hasSheen ? 'linearToSrgb(clamp(m.color+vec3f(clamp(m.sheen,0.0,1.0))*0.06,vec3f(0.0),vec3f(1.0)))' : 'linearToSrgb(m.color)';
    const ormA = hasTrans ? 'clamp(m.transmission,0.0,1.0)' : (hasHeight ? 'clamp(m.height*0.5+0.5,0.0,1.0)' : '0.5');
    return `${NOISE_WGSL}\n${s}\n@compute @workgroup_size(8,8,1)fn cs_bake_custom(@builtin(global_invocation_id)g:vec3u){let sz=u_bake.size;if(g.x>=sz||g.y>=sz){return;}let uv=(vec2f(g.xy)+0.5)/f32(sz);let sc=max(u_bake.bumpScale,0.001);let wp=vec3f(uv.x*sc,0.0,uv.y*sc);let inp=G4FieldInput(${a});${uniInit}let p=vec2i(g.xy);textureStore(outAlbedo,p,vec4f(${albExpr},1.0));textureStore(outOrm,p,vec4f(${hasAo ? 'clamp(m.ao,0.0,1.0)' : '1.0'},clamp(m.roughness,0.04,1.0),clamp(m.metallic,0.0,1.0),${ormA}));}`;
  }
  return `${NOISE_WGSL}\n${s}\n@compute @workgroup_size(8,8,1)fn cs_bake_custom(@builtin(global_invocation_id)g:vec3u){let sz=u_bake.size;if(g.x>=sz||g.y>=sz){return;}let c=evalFieldMaterial((vec2f(g.xy)+0.5)/f32(sz),u_bake.seed,u_bake.bumpScale);let p=vec2i(g.xy);textureStore(outAlbedo,p,vec4f(linearToSrgb(c.albedo),clamp(c.mask,0.0,1.0)));textureStore(outOrm,p,vec4f(clamp(c.ao,0.0,1.0),clamp(c.rough,0.04,1.0),clamp(c.metal,0.0,1.0),clamp(c.height,0.0,1.0)));}`;
}

// Physical peak-to-valley bump heights in metres per built-in material (resolution-invariant across 128..2048px).
const BUMP_METRES = [0.006, 0.022, 0.014, 0.015, 0.012, 0.004, 0.024, 0.004, 0.014, 0.018];
const VALID_SIZES = new Set([128, 256, 512, 1024, 2048]);

function clampBakeSize(device, reqSize) {
  const maxDim = Math.min(PBR_MAX_TEX_SIZE, device.limits?.maxTextureDimension2D ?? PBR_MAX_TEX_SIZE);
  const n = Number(reqSize);
  const s = VALID_SIZES.has(n) ? n : PBR_TEX_SIZE;
  return Math.min(s, maxDim);
}

/** Policy R1 compressed format -> optional WebGPU feature name. */
const COMPRESSED_FORMAT_FEATURE = {
  'bc1-rgba-unorm': 'texture-compression-bc',
  'bc1-rgba-unorm-srgb': 'texture-compression-bc',
  'bc2-rgba-unorm': 'texture-compression-bc',
  'bc2-rgba-unorm-srgb': 'texture-compression-bc',
  'bc3-rgba-unorm': 'texture-compression-bc',
  'bc3-rgba-unorm-srgb': 'texture-compression-bc',
  'bc4-r-unorm': 'texture-compression-bc',
  'bc4-r-snorm': 'texture-compression-bc',
  'bc5-rg-unorm': 'texture-compression-bc',
  'bc5-rg-snorm': 'texture-compression-bc',
  'bc6h-rgb-ufloat': 'texture-compression-bc',
  'bc6h-rgb-float': 'texture-compression-bc',
  'bc7-rgba-unorm': 'texture-compression-bc',
  'bc7-rgba-unorm-srgb': 'texture-compression-bc',
  'etc2-rgb8unorm': 'texture-compression-etc2',
  'etc2-rgb8unorm-srgb': 'texture-compression-etc2',
  'etc2-rgba8unorm': 'texture-compression-etc2',
  'etc2-rgba8unorm-srgb': 'texture-compression-etc2',
  'astc-4x4-unorm': 'texture-compression-astc',
  'astc-4x4-unorm-srgb': 'texture-compression-astc',
};

function blockInfo(fmt) {
  const is8 = fmt.startsWith('bc1') || fmt.startsWith('bc4') || fmt.startsWith('etc2-rgb8');
  return { bw: 4, bh: 4, bpb: is8 ? 8 : 16 };
}

function createMipContext(device) {
  const C = GPUShaderStage.COMPUTE, F = GPUShaderStage.FRAGMENT;
  const sto = { storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } };
  const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } };
  const uni = { buffer: { type: 'uniform' } };

  const mipAlbBgl = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: C, ...uni }, { binding: 1, visibility: C, ...t2 }, { binding: 2, visibility: C, ...sto }, { binding: 3, visibility: C, ...sto }, { binding: 4, visibility: C, ...sto }, { binding: 5, visibility: C, ...sto }],
  });
  const mipOrmBgl = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: C, ...uni }, { binding: 1, visibility: C, ...t2 }, { binding: 2, visibility: C, ...t2 }, { binding: 3, visibility: C, ...sto }, { binding: 4, visibility: C, ...sto }, { binding: 5, visibility: C, ...sto }, { binding: 6, visibility: C, ...sto }],
  });
  const mipNormBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: F, ...t2 }] });

  const mipAlbPipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [mipAlbBgl] }), compute: { module: device.createShaderModule({ code: MIP_ALBEDO_WG_WGSL }), entryPoint: 'cs_mip_albedo_wg' } });
  const mipOrmPipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [mipOrmBgl] }), compute: { module: device.createShaderModule({ code: MIP_ORM_VMF_WG_WGSL }), entryPoint: 'cs_mip_orm_vmf' } });
  const mipNormMod = device.createShaderModule({ code: MIP_NORMAL_FRAG_WGSL });
  const mipNormPipe = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [mipNormBgl] }),
    vertex: { module: mipNormMod, entryPoint: 'vs_quad' },
    fragment: { module: mipNormMod, entryPoint: 'fs_mip_normal', targets: [{ format: 'rg8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  // Distinct 1x1 scratch storage textures for unused tail-mip outputs (prevents writable storage subresource aliasing!).
  const dummies = [0, 1, 2].map(() => device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING }));
  const dummyViews = dummies.map((t) => t.createView());
  return { mipAlbBgl, mipAlbPipe, mipOrmBgl, mipOrmPipe, mipNormBgl, mipNormPipe, dummies, dummyViews };
}

export async function bakeProceduralMaterialArrays(device, extraFieldMaterials = [], opts = {}) {
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()), t0 = now();
  const extras = Array.isArray(extraFieldMaterials) ? extraFieldMaterials : [], totalLayers = PBR_BASE_LAYER_COUNT + extras.length;
  const size = clampBakeSize(device, opts?.size);
  const tileSizeMetres = Number(opts?.tileSizeMetres) > 0 ? Number(opts.tileSizeMetres) : 1.0;
  const mipCount = Math.floor(Math.log2(size)) + 1, customLayerMap = new Map();

  const albedoArray = mkAlbedoArr(device, size, totalLayers, mipCount);
  const normalArray = mkNormalArr(device, size, totalLayers, mipCount);
  const ormArray = mkOrmArr(device, size, totalLayers, mipCount);

  const C = GPUShaderStage.COMPUTE, F = GPUShaderStage.FRAGMENT;
  const sto = { storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } };
  const t2d = { texture: { sampleType: 'float', viewDimension: '2d' } };
  const bakeBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: 'uniform' } }, { binding: 1, visibility: C, ...sto }, { binding: 2, visibility: C, ...sto }] });
  const normBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: F, buffer: { type: 'uniform' } }, { binding: 1, visibility: F, ...t2d }] });
  const mkP = (bgl, code, entryPoint) => device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }), compute: { module: device.createShaderModule({ code }), entryPoint } });

  const wantedBase = Array.isArray(opts?.layers)
    ? [...new Set(opts.layers.map((r) => resolveTextureLayer(r)).filter((l) => l >= 0 && l < PBR_BASE_LAYER_COUNT))]
    : [];
  const initialLayers = [...wantedBase, ...extras.map((_, i) => PBR_BASE_LAYER_COUNT + i)];
  const bakedBase = new Set(wantedBase);
  const bakeWgsl = wantedBase.length === PBR_BASE_LAYER_COUNT ? BAKE_BUILTIN_WGSL : buildSubsetBakeWgsl(wantedBase.length ? wantedBase : [0]);

  const normMod = device.createShaderModule({ code: BAKE_NORMAL_WGSL });
  const [bakePipe, normPipe] = await Promise.all([
    wantedBase.length ? mkP(bakeBgl, bakeWgsl, 'cs_bake_material') : Promise.resolve(null),
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [normBgl] }),
      vertex: { module: normMod, entryPoint: 'vs_quad' },
      fragment: { module: normMod, entryPoint: 'fs_bake_normal', targets: [{ format: 'rg8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    }),
  ]);
  const mipCtx = createMipContext(device);

  const customPipes = [];
  for (let i = 0; i < extras.length; i++) {
    const ext = extras[i], layerIdx = PBR_BASE_LAYER_COUNT + i, key = ext.id ?? ext.name ?? `custom_${i}`;
    customLayerMap.set(key, layerIdx);
    try {
      const wgsl = ext?.fieldGraph?.wgsl ?? ext?.wgsl; if (!wgsl) throw 0;
      const bumpM = ext.bumpHeightMetres ?? (ext.bumpScale != null ? ext.bumpScale * 0.004 : 0.012);
      customPipes.push({ pipe: await mkP(bakeBgl, buildCustomFieldBakeWgsl(wgsl, ext), 'cs_bake_custom'), seed: ext.seed ?? (101 + i * 17), scale: ext.scale ?? 1, bumpM });
    } catch (e) { console.warn('[Gelatin] Custom baker failed:', key, e); customPipes.push({ pipe: null, seed: 101 + i * 17, scale: 1, bumpM: 0.008 }); }
  }

  const tD0 = now(), UNIF = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const bakeData = new ArrayBuffer(totalLayers * 256), normData = new ArrayBuffer(totalLayers * 256);
  for (let l = 0; l < totalLayers; l++) {
    const c = l >= PBR_BASE_LAYER_COUNT ? customPipes[l - PBR_BASE_LAYER_COUNT] : null;
    const u32 = new Uint32Array(bakeData, l * 256, 4), f32 = new Float32Array(bakeData, l * 256, 4);
    u32[0] = (c && !c.pipe) ? 0 : l; u32[1] = size; f32[2] = c ? c.seed : (17 + l * 31); f32[3] = c ? c.scale : 1;
    const nu32 = new Uint32Array(normData, l * 256, 4), nf32 = new Float32Array(normData, l * 256, 4);
    nu32[0] = size; nf32[1] = c ? c.bumpM : (BUMP_METRES[l] ?? 0.012); nf32[2] = tileSizeMetres; nu32[3] = 0;
  }
  const mkU = (ab) => { const b = device.createBuffer({ size: ab.byteLength, usage: UNIF }); device.queue.writeBuffer(b, 0, ab); return b; };
  const bakeBuf = mkU(bakeData), normBuf = mkU(normData), mipBuf = buildMipUniBuf(device, size, mipCount);

  const dispatchLayers = (layers, pipe) => {
    if (!layers.length) return;
    const enc = device.createCommandEncoder(), wg0 = Math.ceil(size / 8);
    const pass = enc.beginComputePass();
    for (const l of layers) {
      const c = l >= PBR_BASE_LAYER_COUNT ? customPipes[l - PBR_BASE_LAYER_COUNT] : null;
      const activePipe = c?.pipe || pipe;
      if (!activePipe) continue;
      pass.setPipeline(activePipe);
      pass.setBindGroup(0, device.createBindGroup({
        layout: bakeBgl,
        entries: [
          { binding: 0, resource: { buffer: bakeBuf, offset: l * 256, size: 16 } },
          { binding: 1, resource: v2d(albedoArray, l, 0, { format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING }) },
          { binding: 2, resource: v2d(ormArray, l, 0) },
        ],
      }));
      pass.dispatchWorkgroups(wg0, wg0, 1);
    }
    pass.end();
    // Bake rg8unorm normals via fragment RENDER_ATTACHMENT pass (WebGPU 1.0 legal).
    for (const l of layers) {
      const rp = enc.beginRenderPass({ colorAttachments: [{ view: v2d(normalArray, l, 0), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.5, g: 0.5, b: 0, a: 1 } }] });
      rp.setPipeline(normPipe);
      rp.setBindGroup(0, device.createBindGroup({
        layout: normBgl,
        entries: [{ binding: 0, resource: { buffer: normBuf, offset: l * 256, size: 16 } }, { binding: 1, resource: v2d(ormArray, l, 0) }],
      }));
      rp.draw(3);
      rp.end();
    }
    runPbrMipChains(device, enc, mipCtx, mipBuf, size, mipCount, {
      albedoLayers: layers.map((l) => [albedoArray, l]),
      normalLayers: layers.map((l) => [normalArray, l]),
      ormLayers: layers.map((l) => [ormArray, normalArray, l]),
    });
    device.queue.submit([enc.finish()]);
  };

  if (initialLayers.length) dispatchLayers(initialLayers, bakePipe);
  const tD1 = now();
  let destroyed = false;
  if (bakedBase.size === PBR_BASE_LAYER_COUNT) {
    device.queue.onSubmittedWorkDone().then(() => { if (!destroyed) { try { bakeBuf.destroy(); normBuf.destroy(); } catch { /* went with the device */ } } });
  }

  let ensureChain = Promise.resolve();
  const baker = {
    albedoArray, normalArray, ormArray,
    albedoView: srgbArrV(albedoArray, totalLayers, mipCount), normalView: arrV(normalArray, totalLayers, mipCount), ormView: arrV(ormArray, totalLayers, mipCount),
    layerCount: totalLayers, mipCount, size, customLayerMap,
    _mipCtx: mipCtx, _mipUniformBuf: mipBuf, _extCtx: null,
    bakeTimeMs: tD1 - tD0, totalInitMs: now() - t0,
    ensureLayers(refs) {
      if (destroyed || bakedBase.size >= PBR_BASE_LAYER_COUNT || !refs?.length) return Promise.resolve();
      const missing = [];
      for (const r of refs) {
        const l = resolveTextureLayer(r);
        if (l >= 0 && l < PBR_BASE_LAYER_COUNT && !bakedBase.has(l)) { bakedBase.add(l); missing.push(l); }
      }
      if (!missing.length) return ensureChain;
      ensureChain = ensureChain.then(async () => {
        if (destroyed) return;
        const p = await mkP(bakeBgl, buildSubsetBakeWgsl(missing), 'cs_bake_material');
        if (!destroyed) dispatchLayers(missing, p);
      });
      return ensureChain;
    },
    destroy() {
      destroyed = true;
      const extDummies = baker._extCtx?.mipCtx && baker._extCtx.mipCtx !== mipCtx ? (baker._extCtx.mipCtx.dummies ?? []) : [];
      const extCov = baker._extCtx?.mipCtx && baker._extCtx.mipCtx !== mipCtx ? baker._extCtx.mipCtx.covCtx?.covBuf : null;
      for (const r of [albedoArray, normalArray, ormArray, bakeBuf, normBuf, mipBuf, baker._extCtx?.wTex, baker._extCtx?.nTex, mipCtx.covCtx?.covBuf, extCov, ...(mipCtx.dummies ?? []), ...extDummies]) try { r?.destroy(); } catch { /* went with the device */ }
    },
  };
  return baker;
}

/** Bake a static or @hoist-candidate defineMaterial() graph directly into a standalone single-layer PBR texture set. */
export async function bakeHoistedMaterial(device, fieldGraphOrMat, opts = {}) {
  const mat = fieldGraphOrMat?.fieldGraph ? fieldGraphOrMat : { id: opts.id ?? 'hoisted', fieldGraph: fieldGraphOrMat, uniforms: opts.uniforms };
  return bakeProceduralMaterialArrays(device, [mat], { size: opts.size ?? 512, layers: [], tileSizeMetres: opts.tileSizeMetres ?? 1.0 });
}

// External pack flags: 0 = pass-through sRGB; 1 = linear->sRGB; 2 = ORM; 6 = ORM+occ; 18 = ORM+trans; 22 = ORM+occ+trans; 96 = aniso; 160 = thick; 224 = aniso+thick; 256/257 = scanRelief; 512/513 = sheen; 1024 = iridescence.
const EXT_FLAGS = [0, 1, 2, 6, 18, 22, 96, 160, 224, 256, 257, 512, 513, 1024];

function getExtCtx(device, baker) {
  if (baker._extCtx) return baker._extCtx;
  const C = GPUShaderStage.COMPUTE, F = GPUShaderStage.FRAGMENT, t2 = { texture: { sampleType: 'float', viewDimension: '2d' } };
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, ...t2 },
      { binding: 2, visibility: C, ...t2 },
      { binding: 3, visibility: C, sampler: { type: 'filtering' } },
      { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
      { binding: 5, visibility: C, ...t2 },
    ],
  });
  const pipeline = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }), compute: { module: device.createShaderModule({ code: EXT_PACK_WGSL }), entryPoint: 'cs_ext_pack' } });
  const normBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: F, ...t2 }, { binding: 1, visibility: F, sampler: { type: 'filtering' } }] });
  const normMod = device.createShaderModule({ code: EXT_NORMAL_FRAG_WGSL });
  const normPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [normBgl] }),
    vertex: { module: normMod, entryPoint: 'vs_ext_norm' },
    fragment: { module: normMod, entryPoint: 'fs_ext_norm', targets: [{ format: 'rg8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const mk1 = (c) => { const t = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); device.queue.writeTexture({ texture: t }, new Uint8Array(c), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]); return t; };
  const wTex = mk1([255, 255, 255, 255]), nTex = mk1([128, 128, 255, 255]);
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const mipCtx = baker._mipCtx ?? createMipContext(device);
  return (baker._extCtx = { bgl, pipeline, normBgl, normPipeline, mipCtx, wTex, wV: wTex.createView(), nTex, nV: nTex.createView(), sampler });
}

/** Policy R1 feature-detected upload: uses native BC/ETC2/ASTC when device.features supports it, otherwise baseline rgba8 fallback. */
function upTex2D(device, src, temps, cache) {
  if (!src) return null;
  if (src.gpuTexture) return { view: src.gpuTexture.createView(), hardwareSrgb: String(src.gpuTexture.format || '').endsWith('-srgb') };
  if (src.compressed && src.gpuFormat && src.mipLevels?.length) {
    const feat = COMPRESSED_FORMAT_FEATURE[src.gpuFormat];
    if (feat && device.features?.has?.(feat)) {
      const m0 = src.mipLevels[0], { bw, bh, bpb } = blockInfo(src.gpuFormat);
      const w0 = Math.max(bw, Math.ceil((m0.width ?? src.width) / bw) * bw);
      const h0 = Math.max(bh, Math.ceil((m0.height ?? src.height) / bh) * bh);
      const maxMips = Math.floor(Math.log2(Math.max(w0, h0))) + 1;
      const validMips = [];
      for (let level = 0; level < Math.min(src.mipLevels.length, maxMips); level++) {
        const ml = src.mipLevels[level];
        if (!ml) break;
        const data = ml.data ?? ml;
        const mipW = Math.max(1, ml.width ?? (w0 >> level));
        const mipH = Math.max(1, ml.height ?? (h0 >> level));
        const copyW = Math.max(bw, Math.ceil(mipW / bw) * bw);
        const copyH = Math.max(bh, Math.ceil(mipH / bh) * bh);
        const bytesPerRow = (copyW / bw) * bpb;
        const rowsPerImage = copyH / bh;
        if (!(data?.byteLength >= bytesPerRow * rowsPerImage)) break;
        validMips.push({ level, copyW, copyH, bytesPerRow, rowsPerImage, data });
      }
      if (validMips.length > 0) {
        const t = device.createTexture({
          size: [w0, h0, 1],
          mipLevelCount: validMips.length,
          format: src.gpuFormat,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        for (const m of validMips) {
          device.queue.writeTexture(
            { texture: t, mipLevel: m.level },
            m.data,
            { bytesPerRow: m.bytesPerRow, rowsPerImage: m.rowsPerImage },
            [m.copyW, m.copyH, 1],
          );
        }
        temps.push(t);
        return {
          view: t.createView({ baseMipLevel: 0, mipLevelCount: validMips.length }),
          hardwareSrgb: src.gpuFormat.endsWith('-srgb'),
          mipLevelCount: validMips.length,
        };
      }
    }
  }
  let bm = (cache && src.key != null ? cache.get(src.key) : null) ?? src.bitmap ?? null;
  if (bm && typeof HTMLImageElement !== 'undefined' && bm instanceof HTMLImageElement && (!bm.complete || !bm.naturalWidth)) bm = null;
  if (bm) {
    const [w, h] = pictureSize(bm);
    const t = device.createTexture({ size: [w, h, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    device.queue.copyExternalImageToTexture({ source: bm, flipY: false }, { texture: t }, [w, h]);
    temps.push(t); return { view: t.createView(), hardwareSrgb: false };
  }
  if (src.rgba) {
    const w = src.width, h = src.height;
    const t = device.createTexture({ size: [w, h, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: t }, src.rgba, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
    temps.push(t); return { view: t.createView(), hardwareSrgb: false };
  }
  return null;
}

/** Collect valid compressed block mip descriptors for a native GPU block-compressed texture source. */
function collectCompressedMips(src, maxMips) {
  const { bw, bh, bpb } = blockInfo(src.gpuFormat);
  const w0 = Math.max(bw, Math.ceil(src.width / bw) * bw);
  const h0 = Math.max(bh, Math.ceil(src.height / bh) * bh);
  const validMips = [];
  for (let level = 0; level < Math.min(src.mipLevels.length, maxMips); level++) {
    const ml = src.mipLevels[level];
    if (!ml) break;
    const data = ml.data ?? ml;
    const mipW = Math.max(1, ml.width ?? (w0 >> level));
    const mipH = Math.max(1, ml.height ?? (h0 >> level));
    const copyW = Math.max(bw, Math.ceil(mipW / bw) * bw);
    const copyH = Math.max(bh, Math.ceil(mipH / bh) * bh);
    const bytesPerRow = (copyW / bw) * bpb;
    const rowsPerImage = copyH / bh;
    if (!(data?.byteLength >= bytesPerRow * rowsPerImage)) break;
    validMips.push({ level, copyW, copyH, bytesPerRow, rowsPerImage, data });
  }
  return validMips;
}

/** Check if every spec supplying a channel can stay natively GPU block-compressed in a shared 2D texture array (`18.01–18.08`). */
function detectNativeCompressedArray(device, specs, sourcesFn, size, maxMips) {
  let fmt = null, minMips = maxMips, count = 0;
  for (const s of specs) {
    for (const src of sourcesFn(s)) {
      if (!src) continue;
      if (!src.compressed || !src.gpuFormat || !Array.isArray(src.mipLevels) || !src.mipLevels.length) return null;
      const feat = COMPRESSED_FORMAT_FEATURE[src.gpuFormat];
      if (!feat || !device.features?.has?.(feat)) return null;
      const { bw, bh } = blockInfo(src.gpuFormat);
      const w0 = Math.max(bw, Math.ceil(src.width / bw) * bw);
      const h0 = Math.max(bh, Math.ceil(src.height / bh) * bh);
      if (w0 !== size || h0 !== size) return null;
      const valid = collectCompressedMips(src, maxMips);
      if (!valid.length) return null;
      if (fmt === null) fmt = src.gpuFormat;
      else if (fmt !== src.gpuFormat) return null;
      if (valid.length < minMips) minMips = valid.length;
      count++;
    }
  }
  return count > 0 && fmt ? { format: fmt, mipCount: Math.max(1, minMips) } : null;
}

/** Write compressed block mips directly into layer `layer` of a native compressed 2D array texture (zero staging texture!). */
function writeCompressedArrayLayer(device, arrTex, layer, src, maxMips) {
  if (!src?.compressed || !src.mipLevels?.length) return false;
  const mips = collectCompressedMips(src, maxMips);
  for (const m of mips) {
    device.queue.writeTexture(
      { texture: arrTex, mipLevel: m.level, origin: [0, 0, layer] },
      m.data,
      { bytesPerRow: m.bytesPerRow, rowsPerImage: m.rowsPerImage },
      [m.copyW, m.copyH, 1],
    );
  }
  return mips.length > 0;
}

export function createExternalMaterialArrays(device, baker, extSpecs, opts = {}) {
  const maxDim = Math.min(PBR_MAX_TEX_SIZE, device.limits?.maxTextureDimension2D ?? PBR_MAX_TEX_SIZE);
  const maxLayers = opts.maxLayers ?? device.limits?.maxTextureArrayLayers ?? 256;
  const includeBase = opts.includeBase !== false && baker.layerCount > 0 && Boolean(baker.albedoArray);
  const baseCount = includeBase ? baker.layerCount : 0;
  const cache = opts.decodedCache ?? null;

  const anyComp = extSpecs.some((s) => s && [s.baseColor, s.emissive, s.normal, s.ccNormal, s.mr].some((src) => src?.compressed && src?.gpuFormat));
  const size = Math.max(anyComp ? 4 : 16, Math.min(maxDim, opts.size | 0));
  const mipCount = Math.floor(Math.log2(size)) + 1;

  const neededExt = extSpecs.reduce((a, s) => a + (s.size ?? (s.hasEmissive || s.hasAux ? 2 : 1)), 0);
  const spare = Math.max(0, Math.min(opts.spareLayers ?? 0, maxLayers - (baseCount + neededExt)));
  let totalLayers = Math.max(1, baseCount + neededExt + spare);
  if (totalLayers > maxLayers) {
    console.error(`[Gelatin] External texture layer count (${totalLayers}) exceeds device maxTextureArrayLayers (${maxLayers}); clamping overflow layers.`);
    totalLayers = maxLayers;
  }

  // Native GPU block-compressed 2D texture array fast paths (BC7/BC5/BC3/BC1/ETC2/ASTC) when !includeBase (`P0-1`, `18.01–18.08`).
  const compAlb = !includeBase && extSpecs.every((s) => !s.sheenColor && !s.sheenRough)
    ? detectNativeCompressedArray(device, extSpecs, (s) => [s.baseColor, s.hasEmissive ? s.emissive : null], size, mipCount) : null;
  const compNrm = !includeBase ? detectNativeCompressedArray(device, extSpecs, (s) => [s.normal, s.ccNormal], size, mipCount) : null;
  const compOrm = !includeBase && extSpecs.every((s) => !s.occ && !s.trans && !s.aniso && !s.thick && !s.irid && !s.iridThick)
    ? detectNativeCompressedArray(device, extSpecs, (s) => [s.mr], size, mipCount)
    : null;

  const normalLayers = opts.normalLayers ?? totalLayers;
  const ormLayers = opts.ormLayers ?? totalLayers;
  // A native albedo page has no bearing on scalar-map dimensions. The
  // roughness downsampler does depend on all corresponding normal levels.
  const halfOrm = opts.halfOrm && !includeBase && !compOrm && size === 2048 &&
    (!compNrm || compNrm.mipCount === mipCount) &&
    extSpecs.every((s) => !s.mr?.compressed && !s.occ?.compressed);
  const ormSize = halfOrm ? size / 2 : size, ormMips = halfOrm ? mipCount - 1 : mipCount;
  const ormMipBuf = halfOrm ? buildMipUniBuf(device, ormSize, ormMips) : null;
  const fits = (s) => {
    const end = s.baseLayer + (s.size ?? 1);
    if (s.mr || s.occ || s.trans || s.aniso || s.thick || s.irid || s.iridThick) return end <= ormLayers && end <= normalLayers;
    if (s.normal || s.ccNormal) return end <= normalLayers;
    return true;
  };
  const COMP_USAGE = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const albedoArray = compAlb
    ? device.createTexture({ label: `ext-albedo-array-${compAlb.format}`, size: [size, size, totalLayers], mipLevelCount: compAlb.mipCount, format: compAlb.format, usage: COMP_USAGE })
    : mkAlbedoArr(device, size, totalLayers, mipCount);
  const normalArray = compNrm
    ? device.createTexture({ label: `ext-normal-array-${compNrm.format}`, size: [size, size, totalLayers], mipLevelCount: compNrm.mipCount, format: compNrm.format, usage: COMP_USAGE })
    : mkNormalArr(device, size, normalLayers, mipCount);
  const ormArray = compOrm
    ? device.createTexture({ label: `ext-orm-array-${compOrm.format}`, size: [size, size, totalLayers], mipLevelCount: compOrm.mipCount, format: compOrm.format, usage: COMP_USAGE })
    : mkOrmArr(device, ormSize, ormLayers, ormMips);

  const needUncompCtx = Boolean(!compAlb || !compNrm || !compOrm || includeBase);
  const ctx = needUncompCtx ? getExtCtx(device, baker) : null;
  const wg0 = Math.ceil(size / 8);

  const UNIF = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  let uniBuf = null;
  if (needUncompCtx) {
    const ud = new ArrayBuffer(EXT_FLAGS.length * 256);
    for (let i = 0; i < EXT_FLAGS.length; i++) new Uint32Array(ud, i * 256, 2).set([(EXT_FLAGS[i] & (2 | 32 | 1024)) !== 0 ? ormSize : size, EXT_FLAGS[i]]);
    uniBuf = device.createBuffer({ label: 'ext-pack-uniforms', size: ud.byteLength, usage: UNIF });
    device.queue.writeBuffer(uniBuf, 0, ud);
  }

  let ownMipBuf = null;
  const cutMipBufs = new Map();
  let mipBuf = baker._mipUniformBuf;
  if (needUncompCtx && (!mipBuf || size !== baker.size)) {
    ownMipBuf = buildMipUniBuf(device, size, mipCount);
    mipBuf = ownMipBuf;
  }
  const ensureCutMipBuf = (cutoff) => {
    const cq = Math.round(Math.max(0.05, Math.min(0.95, cutoff || 0.5)) * 1000);
    let b = cutMipBufs.get(cq);
    if (!b) {
      b = buildMipUniBuf(device, size, mipCount, cq);
      cutMipBufs.set(cq, b);
    }
    return b;
  };

  /** Upload one material spec directly (native compressed writeTexture or streamed staging pass that destroys its temps immediately!). */
  const uploadOneSpec = (s) => {
    if (!s || s.baseLayer >= totalLayers) return;
    if (compAlb) {
      if (s.baseColor) writeCompressedArrayLayer(device, albedoArray, s.baseLayer, s.baseColor, compAlb.mipCount);
      if (s.hasEmissive && s.emissive && s.baseLayer + 1 < totalLayers) {
        writeCompressedArrayLayer(device, albedoArray, s.baseLayer + 1, s.emissive, compAlb.mipCount);
      }
    }
    if (compNrm) {
      if (s.normal) writeCompressedArrayLayer(device, normalArray, s.baseLayer, s.normal, compNrm.mipCount);
      if (s.ccNormal && s.baseLayer + 1 < totalLayers) writeCompressedArrayLayer(device, normalArray, s.baseLayer + 1, s.ccNormal, compNrm.mipCount);
    }
    if (compOrm && s.mr) writeCompressedArrayLayer(device, ormArray, s.baseLayer, s.mr, compOrm.mipCount);
    if (compAlb && compNrm && compOrm) return;

    const enc = device.createCommandEncoder({ label: 'ext-mat-upload' });
    const temps = [];
    const albM = [], nrmM = [], ormM = [];
    const normJobs = [];
    const aT = !compAlb ? upTex2D(device, s.baseColor, temps, cache) : null;
    const nT = !compNrm ? upTex2D(device, s.normal, temps, cache) : null;
    const ccNT = (!compNrm && s.ccNormal && s.baseLayer + 1 < totalLayers) ? upTex2D(device, s.ccNormal, temps, cache) : null;
    const mT = !compOrm ? upTex2D(device, s.mr, temps, cache) : null;
    const sharedOrm = mT && s.mr.key != null && s.mr.key === s.occ?.key;
    const oT = sharedOrm ? mT : !compOrm ? upTex2D(device, s.occ, temps, cache) : null;
    const tT = !compOrm ? upTex2D(device, s.trans, temps, cache) : null;
    const eT = (!compAlb && s.hasEmissive && s.baseLayer + 1 < totalLayers) ? upTex2D(device, s.emissive, temps, cache) : null;
    const anT = (!compOrm && (s.aniso || s.thick) && s.baseLayer + 1 < totalLayers) ? upTex2D(device, s.aniso, temps, cache) : null;
    const thT = (!compOrm && (s.aniso || s.thick) && s.baseLayer + 1 < totalLayers) ? upTex2D(device, s.thick, temps, cache) : null;
    const shCT = (!compAlb && s.sheenOffset && s.baseLayer + s.sheenOffset < totalLayers) ? upTex2D(device, s.sheenColor, temps, cache) : null;
    const shRT = (!compAlb && s.sheenOffset && s.baseLayer + s.sheenOffset < totalLayers) ? upTex2D(device, s.sheenRough, temps, cache) : null;
    const irT = (!compOrm && s.iridOffset && s.baseLayer + s.iridOffset < totalLayers) ? upTex2D(device, s.irid, temps, cache) : null;
    const irThT = (!compOrm && s.iridOffset && s.baseLayer + s.iridOffset < totalLayers) ? upTex2D(device, s.iridThick, temps, cache) : null;

    const needCompute = Boolean(!compAlb || (!compOrm && (mT || oT || tT || anT || thT || irT || irThT)));
    if (needCompute) {
      const p = enc.beginComputePass({ label: 'ext-mat-pack' });
      p.setPipeline(ctx.pipeline);
      const pk = (slot, a, b, c, dst, l, isAlbedo) => {
        p.setBindGroup(0, device.createBindGroup({
          layout: ctx.bgl,
          entries: [
            { binding: 0, resource: { buffer: uniBuf, offset: slot * 256, size: 16 } },
            { binding: 1, resource: a },
            { binding: 2, resource: b },
            { binding: 3, resource: ctx.sampler },
            { binding: 4, resource: v2d(dst, l, 0, isAlbedo ? { format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING } : undefined) },
            { binding: 5, resource: c },
          ],
        }));
        const groups = isAlbedo ? wg0 : Math.ceil(ormSize / 8);
        p.dispatchWorkgroups(groups, groups, 1);
      };
      if (!compAlb) {
        const albEncodeLin = Boolean(aT && (s.baseColor?.srgb === false || aT.hardwareSrgb));
        const relief = s.scanRelief && aT && nT;
        pk((relief ? 9 : 0) + Number(albEncodeLin), aT?.view ?? ctx.wV, relief ? nT.view : ctx.wV, ctx.wV, albedoArray, s.baseLayer, true);
        albM.push([albedoArray, s.baseLayer, Boolean(s.isCutout)]);
        if (s.hasEmissive && s.baseLayer + 1 < totalLayers) {
          const emEncodeLin = Boolean(eT && (s.emissive?.srgb === false || eT.hardwareSrgb));
          pk(emEncodeLin ? 1 : 0, eT?.view ?? ctx.wV, ctx.wV, ctx.wV, albedoArray, s.baseLayer + 1, true);
          albM.push([albedoArray, s.baseLayer + 1, false]);
        }
        if (s.sheenOffset && s.baseLayer + s.sheenOffset < totalLayers && (shCT || shRT)) {
          const shEncodeLin = Boolean(shCT && (s.sheenColor?.srgb === false || shCT.hardwareSrgb));
          pk(shEncodeLin ? 12 : 11, shCT?.view ?? ctx.wV, shRT?.view ?? ctx.wV, ctx.wV, albedoArray, s.baseLayer + s.sheenOffset, true);
          albM.push([albedoArray, s.baseLayer + s.sheenOffset, false]);
        }
      }
      if (!compOrm) {
        if (mT || oT || tT) {
          pk(2 + (oT ? 1 : 0) + (tT ? 2 : 0), mT?.view ?? ctx.wV, oT?.view ?? ctx.wV, tT?.view ?? ctx.wV, ormArray, s.baseLayer, false);
          if (!compNrm) { normJobs.push([nT?.view ?? ctx.nV, s.baseLayer]); nrmM.push([normalArray, s.baseLayer]); }
          ormM.push([ormArray, normalArray, s.baseLayer]);
        } else if (!compNrm && nT) {
          normJobs.push([nT.view, s.baseLayer]);
          nrmM.push([normalArray, s.baseLayer]);
        }
        if ((s.aniso || s.thick) && s.baseLayer + 1 < totalLayers) {
          pk(anT && thT ? 8 : thT ? 7 : 6, anT?.view ?? ctx.wV, thT?.view ?? ctx.wV, ctx.wV, ormArray, s.baseLayer + 1, false);
          if (!compNrm && !ccNT) { normJobs.push([ctx.nV, s.baseLayer + 1]); nrmM.push([normalArray, s.baseLayer + 1]); }
          ormM.push([ormArray, normalArray, s.baseLayer + 1]);
        }
        if (s.iridOffset && s.baseLayer + s.iridOffset < totalLayers && (irT || irThT)) {
          pk(13, irT?.view ?? ctx.wV, irThT?.view ?? ctx.wV, ctx.wV, ormArray, s.baseLayer + s.iridOffset, false);
          if (!compNrm) { normJobs.push([ctx.nV, s.baseLayer + s.iridOffset]); nrmM.push([normalArray, s.baseLayer + s.iridOffset]); }
          ormM.push([ormArray, normalArray, s.baseLayer + s.iridOffset]);
        }
      } else if (!compNrm && nT) {
        normJobs.push([nT.view, s.baseLayer]);
        nrmM.push([normalArray, s.baseLayer]);
      }
      p.end();
    } else if (!compNrm && nT) {
      normJobs.push([nT.view, s.baseLayer]);
      nrmM.push([normalArray, s.baseLayer]);
    }
    if (ccNT) { normJobs.push([ccNT.view, s.baseLayer + 1]); nrmM.push([normalArray, s.baseLayer + 1]); }
    for (const [srcView, layer] of normJobs) {
      const rp = enc.beginRenderPass({ label: 'ext-mat-normal', colorAttachments: [{ view: v2d(normalArray, layer, 0), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.5, g: 0.5, b: 0, a: 1 } }] });
      rp.setPipeline(ctx.normPipeline);
      rp.setBindGroup(0, device.createBindGroup({ layout: ctx.normBgl, entries: [{ binding: 0, resource: srcView }, { binding: 1, resource: ctx.sampler }] }));
      rp.draw(3);
      rp.end();
    }
    if (mipCount > 1 && (albM.length || nrmM.length || ormM.length)) {
      const cutUni = s.isCutout ? ensureCutMipBuf(s.alphaCutoff) : null;
      runPbrMipChains(device, enc, ctx.mipCtx, mipBuf, size, mipCount, { albedoLayers: albM, normalLayers: nrmM, ormLayers: halfOrm ? [] : ormM, cutUniBuf: cutUni, temps });
      // Keep the vMF roughness filter aligned with the matching normal mip.
      if (halfOrm && ormM.length) runPbrMipChains(device, enc, ctx.mipCtx, ormMipBuf, ormSize, ormMips, { ormLayers: ormM, normalMipOffset: 1 });
    }
    device.queue.submit([enc.finish()]);
    // Stream layer-by-layer teardown (`18.02`, `33.03`): release staging temps immediately after queue.submit (WebGPU defers free until GPU completes).
    for (const t of temps) try { t.destroy(); } catch { /* went with the device */ }
  };

  if (includeBase && baseCount > 0) {
    const enc = device.createCommandEncoder({ label: 'ext-mat-base-copy' });
    const pairs = [[baker.albedoArray, albedoArray], [baker.normalArray, normalArray], [baker.ormArray, ormArray]];
    if (size === baker.size) {
      for (let m = 0; m < mipCount; m++) {
        const dim = Math.max(1, size >> m);
        for (const [s, d] of pairs) enc.copyTextureToTexture({ texture: s, mipLevel: m }, { texture: d, mipLevel: m }, [dim, dim, baseCount]);
      }
    } else {
      const albM = [], nrmM = [], ormM = [];
      const p = enc.beginComputePass({ label: 'ext-mat-base-rescale' });
      p.setPipeline(ctx.pipeline);
      for (let l = 0; l < baseCount; l++) {
        for (const [s, d, isAlbedo] of [[baker.albedoArray, albedoArray, true], [baker.ormArray, ormArray, false]]) {
          p.setBindGroup(0, device.createBindGroup({
            layout: ctx.bgl,
            entries: [
              { binding: 0, resource: { buffer: uniBuf, offset: 0, size: 16 } },
              { binding: 1, resource: v2d(s, l, 0, isAlbedo ? { format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING } : undefined) },
              { binding: 2, resource: ctx.wV },
              { binding: 3, resource: ctx.sampler },
              { binding: 4, resource: v2d(d, l, 0, isAlbedo ? { format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING } : undefined) },
              { binding: 5, resource: ctx.wV },
            ],
          }));
          p.dispatchWorkgroups(wg0, wg0, 1);
        }
        albM.push([albedoArray, l, false]); nrmM.push([normalArray, l]); ormM.push([ormArray, normalArray, l]);
      }
      p.end();
      for (let l = 0; l < baseCount; l++) {
        const rp = enc.beginRenderPass({ label: 'ext-mat-base-normal', colorAttachments: [{ view: v2d(normalArray, l, 0), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.5, g: 0.5, b: 0, a: 1 } }] });
        rp.setPipeline(ctx.normPipeline);
        rp.setBindGroup(0, device.createBindGroup({ layout: ctx.normBgl, entries: [{ binding: 0, resource: v2d(baker.normalArray, l, 0) }, { binding: 1, resource: ctx.sampler }] }));
        rp.draw(3);
        rp.end();
      }
      if (mipCount > 1) runPbrMipChains(device, enc, ctx.mipCtx, mipBuf, size, mipCount, { albedoLayers: albM, normalLayers: nrmM, ormLayers: ormM });
    }
    device.queue.submit([enc.finish()]);
  }

  for (const s of extSpecs) uploadOneSpec(s);

  const albView = compAlb
    ? arrV(albedoArray, totalLayers, compAlb.mipCount)
    : srgbArrV(albedoArray, totalLayers, mipCount);
  const nrmView = arrV(normalArray, normalLayers, compNrm ? compNrm.mipCount : mipCount);
  const ormView = arrV(ormArray, ormLayers, compOrm ? compOrm.mipCount : ormMips);
  const isCompressed = Boolean(compAlb || compNrm || compOrm);

  let dead = false;
  return {
    albedoArray, normalArray, ormArray,
    albedoView: albView, normalView: nrmView, ormView: ormView,
    albedoFormat: compAlb?.format ?? 'rgba8unorm-srgb',
    normalFormat: compNrm?.format ?? 'rg8unorm',
    ormFormat: compOrm?.format ?? 'rgba8unorm',
    isCompressed,
    layerCount: totalLayers, baseCount, size, mipCount: compAlb ? compAlb.mipCount : mipCount,
    canUpdateSpec(spec) {
      if (!spec) return true;
      if (!fits(spec)) return false;
      const canCompress = (src) => Boolean(!includeBase && src?.compressed && src?.gpuFormat && COMPRESSED_FORMAT_FEATURE[src.gpuFormat] && device.features?.has?.(COMPRESSED_FORMAT_FEATURE[src.gpuFormat]));
      if (compAlb) {
        if (spec.sheenColor || spec.sheenRough || (spec.baseColor && (!spec.baseColor.compressed || spec.baseColor.gpuFormat !== compAlb.format || spec.baseColor.width !== size || spec.baseColor.height !== size))) return false;
      } else if (canCompress(spec.baseColor) && !spec.sheenColor && !spec.sheenRough) return false;
      if (compNrm) {
        if (spec.normal && (!spec.normal.compressed || spec.normal.gpuFormat !== compNrm.format || spec.normal.width !== size || spec.normal.height !== size)) return false;
        if (spec.ccNormal && (!spec.ccNormal.compressed || spec.ccNormal.gpuFormat !== compNrm.format || spec.ccNormal.width !== size || spec.ccNormal.height !== size)) return false;
      } else if (canCompress(spec.normal) || canCompress(spec.ccNormal)) return false;
      if (compOrm) {
        if (spec.occ || spec.trans || spec.aniso || spec.thick || spec.irid || spec.iridThick || (spec.mr && (!spec.mr.compressed || spec.mr.gpuFormat !== compOrm.format || spec.mr.width !== size || spec.mr.height !== size))) return false;
      } else if (canCompress(spec.mr) && !spec.occ && !spec.trans && !spec.aniso && !spec.thick && !spec.irid && !spec.iridThick) return false;
      return true;
    },
    updateSpec(spec) {
      if (dead || !spec || spec.baseLayer >= totalLayers || !fits(spec)) return false;
      uploadOneSpec(spec);
      return true;
    },
    destroy() { dead = true; for (const t of [albedoArray, normalArray, ormArray, uniBuf, ownMipBuf, ...cutMipBufs.values(), ormMipBuf]) try { t?.destroy(); } catch { /* went with the device */ } cutMipBufs.clear(); },
  };
}
