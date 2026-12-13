// @gelatin/engine/gpu/pbr-baker — GPU Compute Procedural PBR Texture Array Baker
export const PBR_TEX_SIZE = 512;
export const PBR_TEX_MIPS = 10;
export const PBR_BASE_LAYER_COUNT = 10;

export const MATERIAL_TEXTURE_LAYERS = Object.freeze({
  plaster: 0, matte: 0, neutral: 0, basalt: 1, cliff: 1, rock: 1,
  timber: 2, wood: 2, planks: 2, masonry: 3, stone: 3, lighthouse: 3,
  sand: 4, beach: 4, pebbles: 4, titanium: 5, steel: 5, brushedMetal: 5, metal: 5,
  bark: 6, pineBark: 6, brass: 7, gold: 7, bronze: 7,
  foliage: 8, pine: 8, needles: 8, leaves: 8, slate: 9, cobbles: 9, wetRock: 9,
});

const _warnedUnknownLayers = new Set();

export function resolveTextureLayer(ref, customMap = null) {
  if (ref == null) return -1;
  if (typeof ref === 'number') return Number.isFinite(ref) ? (ref | 0) : -1;
  const k = String(ref).trim();
  if (!k || k === 'none' || k === 'solid') return -1;
  if (customMap?.has(k)) return customMap.get(k);
  if (Object.hasOwn(MATERIAL_TEXTURE_LAYERS, k)) return MATERIAL_TEXTURE_LAYERS[k];
  const lo = k.toLowerCase();
  for (const [n, v] of Object.entries(MATERIAL_TEXTURE_LAYERS)) if (n.toLowerCase() === lo) return v;
  if (customMap) for (const [n, v] of customMap) if (n.toLowerCase() === lo) return v;
  if (!_warnedUnknownLayers.has(k)) {
    _warnedUnknownLayers.add(k);
    console.warn(`[Gelatin4] Unknown texture layer "${k}" — ignoring (valid built-ins: plaster, basalt, timber, masonry, sand, titanium, bark, brass, foliage, slate).`);
  }
  return -1;
}

const NOISE_WGSL = `struct BP{layerId:u32,size:u32,seed:f32,bumpScale:f32};struct BakeSample{albedo:vec3f,height:f32,ao:f32,rough:f32,metal:f32,mask:f32};
@group(0)@binding(0)var<uniform>u_bake:BP;@group(0)@binding(1)var outAlbedo:texture_storage_2d<rgba8unorm,write>;@group(0)@binding(2)var outOrm:texture_storage_2d<rgba8unorm,write>;
fn pm2(p:vec2f,r:vec2f)->vec2f{return p-floor(p/r)*r;}
fn h21(a:vec2f,r:vec2f,s:f32)->f32{let p=pm2(a,r);var q=fract(vec3f(p.xyx)*vec3f(0.1031,0.103,0.0973)+vec3f(s*0.173));q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
fn h22(a:vec2f,r:vec2f,s:f32)->vec2f{let p=pm2(a,r);var q=fract(vec3f(p.xyx)*vec3f(0.1031,0.103,0.0973)+vec3f(s*0.137));q+=dot(q,q.yzx+33.33);return fract((q.xx+q.yz)*q.zy);}
fn vnoiseP(u:vec2f,r:vec2f,s:f32)->f32{let p=u*r;let i=floor(p);let f=p-i;let w=f*f*(3.0-2.0*f);return mix(mix(h21(i,r,s),h21(i+vec2f(1.0,0.0),r,s),w.x),mix(h21(i+vec2f(0.0,1.0),r,s),h21(i+vec2f(1.0,1.0),r,s),w.x),w.y);}
fn fbmP(u:vec2f,bf:vec2f,oc:u32,s:f32)->f32{var sm=0.0;var am=0.5;var fq=bf;var nm=0.0;for(var o=0u;o<oc;o++){sm+=vnoiseP(u,fq,s+f32(o)*19.31)*am;nm+=am;fq*=2.0;am*=0.5;}return sm/max(nm,1e-5);}
fn ridgedP(u:vec2f,bf:vec2f,oc:u32,s:f32)->f32{var sm=0.0;var am=0.5;var fq=bf;var nm=0.0;for(var o=0u;o<oc;o++){let n=1.0-abs(vnoiseP(u,fq,s+f32(o)*23.17)*2.0-1.0);sm+=n*n*am;nm+=am;fq*=2.0;am*=0.5;}return sm/max(nm,1e-5);}
fn voronoiP(u:vec2f,r:vec2f,jt:f32,s:f32)->vec4f{let p=u*r;let ip=floor(p);let fp=p-ip;var d1=8.0;var d2=8.0;var id=0.0;
for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){let o=vec2f(f32(x),f32(y));let c=ip+o;let v=o+mix(vec2f(0.5),h22(c,r,s),jt)-fp;let d=dot(v,v);if(d<d1){d2=d1;d1=d;id=h21(c,r,s+7.13);}else if(d<d2){d2=d;}}}let a=sqrt(d1);let b=sqrt(d2);return vec4f(a,b-a,id,b);}`;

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
  return `${NOISE_WGSL}\nfn evM(l:u32,u:vec2f,sd:f32)->BakeSample{var s=BakeSample(vec3f(0.75),0.5,1.0,0.6,0.0,1.0);\n${body}\nreturn s;}\n@compute @workgroup_size(8,8,1)fn cs_bake_material(@builtin(global_invocation_id)g:vec3u){let s=u_bake.size;if(g.x>=s||g.y>=s){return;}let c=evM(u_bake.layerId,(vec2f(g.xy)+0.5)/f32(s),u_bake.seed);let p=vec2i(g.xy);textureStore(outAlbedo,p,vec4f(clamp(c.albedo,vec3f(0.0),vec3f(1.0)),clamp(c.mask,0.0,1.0)));textureStore(outOrm,p,vec4f(clamp(c.ao,0.0,1.0),clamp(c.rough,0.04,1.0),clamp(c.metal,0.0,1.0),clamp(c.height,0.0,1.0)));}`;
}

export const BAKE_BUILTIN_WGSL = buildSubsetBakeWgsl([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

// OpenGL / glTF tangent-space normal convention (+X right, +Y up toward -v) matching fixed cotF()
export const BAKE_NORMAL_WGSL = `struct NP{sz:u32,bs:f32,p0:u32,p1:u32};@group(0)@binding(0)var<uniform>u:NP;@group(0)@binding(1)var sT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_storage_2d<rgba8unorm,write>;
fn sH(p:vec2i,m:i32)->f32{return textureLoad(sT,vec2i(p.x&m,p.y&m),0).a;}
@compute @workgroup_size(8,8,1)fn cs_bake_normal(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.sz||g.y>=u.sz){return;}let m=i32(u.sz-1u);let p=vec2i(g.xy);
let tl=sH(p+vec2i(-1,-1),m);let t=sH(p+vec2i(0,-1),m);let tr=sH(p+vec2i(1,-1),m);let l=sH(p+vec2i(-1,0),m);let r=sH(p+vec2i(1,0),m);let bl=sH(p+vec2i(-1,1),m);let b=sH(p+vec2i(0,1),m);let br=sH(p+vec2i(1,1),m);
let k=0.25*u.bs;textureStore(dT,p,vec4f(normalize(vec3f(-((tr+2.0*r+br)-(tl+2.0*l+bl))*k,((bl+2.0*b+br)-(tl+2.0*t+tr))*k,1.0))*0.5+0.5,1.0));}`;

export const MIP_DOWNSAMPLE_WGSL = `struct MP{sz:u32,isN:u32,p0:u32,p1:u32};@group(0)@binding(0)var<uniform>u:MP;@group(0)@binding(1)var sT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_storage_2d<rgba8unorm,write>;
@compute @workgroup_size(8,8,1)fn cs_mip_downsample(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.sz||g.y>=u.sz){return;}let b=vec2i(g.xy)*2;
let a=textureLoad(sT,b,0);let c=textureLoad(sT,b+vec2i(1,0),0);let d=textureLoad(sT,b+vec2i(0,1),0);let e=textureLoad(sT,b+vec2i(1,1),0);var o=(a+c+d+e)*0.25;
if(u.isN!=0u){let n=(a.xyz+c.xyz+d.xyz+e.xyz)*0.5-vec3f(1.0);o=vec4f(select(vec3f(0.0,0.0,1.0),normalize(n),dot(n,n)>1e-6)*0.5+0.5,1.0);}textureStore(dT,vec2i(g.xy),o);}`;

export const EXT_PACK_WGSL = `struct EP{sz:u32,fl:u32,p0:u32,p1:u32};@group(0)@binding(0)var<uniform>u:EP;@group(0)@binding(1)var aT:texture_2d<f32>;@group(0)@binding(2)var bT:texture_2d<f32>;@group(0)@binding(3)var sp:sampler;@group(0)@binding(4)var dT:texture_storage_2d<rgba8unorm,write>;@group(0)@binding(5)var cT:texture_2d<f32>;
@compute @workgroup_size(8,8,1)fn cs_ext_pack(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.sz||g.y>=u.sz){return;}let uv=(vec2f(g.xy)+0.5)/f32(u.sz);let a=textureSampleLevel(aT,sp,uv,0.0);var o=a;
if((u.fl&1u)!=0u){o=vec4f(select(pow((a.rgb+0.055)/1.055,vec3f(2.4)),a.rgb/12.92,a.rgb<=vec3f(0.04045)),a.a);}
if((u.fl&2u)!=0u){let b=textureSampleLevel(bT,sp,uv,0.0);let tr=select(1.0,textureSampleLevel(cT,sp,uv,0.0).r,(u.fl&16u)!=0u);o=vec4f(select(select(1.0,a.r,(u.fl&8u)!=0u),b.r,(u.fl&4u)!=0u),a.g,a.b,tr);}textureStore(dT,vec2i(g.xy),o);}`;

const isDrawable = (v) => (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap) || (typeof HTMLImageElement !== 'undefined' && v instanceof HTMLImageElement) || (typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) || (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas);
const isGpuTex = (v) => Boolean(v && typeof v === 'object' && typeof v.createView === 'function' && typeof v.width === 'number' && typeof v.height === 'number');
const toU8 = (v) => (v instanceof Uint8Array ? v : v instanceof ArrayBuffer ? new Uint8Array(v) : ArrayBuffer.isView(v) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null);

export function sniffImageDimensions(bytes) {
  const u = toU8(bytes);
  if (!u || u.length < 12) return { width: 0, height: 0, isKtx2: false };
  // KTX2 magic: AB 4B 54 58 20 32 30 BB 0D 0A 1A 0A
  if (u[0] === 0xab && u[1] === 0x4b && u[2] === 0x54 && u[3] === 0x58 && u[4] === 0x20 && u[5] === 0x32) {
    const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
    return { width: u.length >= 28 ? dv.getUint32(20, true) : 0, height: u.length >= 28 ? dv.getUint32(24, true) : 0, isKtx2: true };
  }
  // PNG: 89 50 4E 47 0D 0A 1A 0A ... IHDR width @ 16, height @ 20 (big endian)
  if (u[0] === 0x89 && u[1] === 0x50 && u[2] === 0x4e && u[3] === 0x47 && u.length >= 24) {
    const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
    return { width: dv.getUint32(16, false), height: dv.getUint32(20, false), isKtx2: false };
  }
  // JPEG: FF D8
  if (u[0] === 0xff && u[1] === 0xd8) {
    let i = 2;
    while (i + 9 < u.length) {
      if (u[i] !== 0xff) break;
      const m = u[i + 1];
      if (m === 0xd9 || m === 0xda) break;
      const len = (u[i + 2] << 8) | u[i + 3];
      if (len < 2) break;
      if ((m >= 0xc0 && m <= 0xc3) || (m >= 0xc5 && m <= 0xc7) || (m >= 0xc9 && m <= 0xcb)) {
        return { height: (u[i + 5] << 8) | u[i + 6], width: (u[i + 7] << 8) | u[i + 8], isKtx2: false };
      }
      i += 2 + len;
    }
  }
  // WebP: RIFF....WEBP
  if (u[0] === 0x52 && u[1] === 0x49 && u[2] === 0x46 && u[3] === 0x46 && u[8] === 0x57 && u[9] === 0x45 && u[10] === 0x42 && u[11] === 0x50 && u.length >= 30) {
    if (u[12] === 0x56 && u[13] === 0x50 && u[14] === 0x38) {
      if (u[15] === 0x20) return { width: ((u[26] | (u[27] << 8)) & 0x3fff), height: ((u[28] | (u[29] << 8)) & 0x3fff), isKtx2: false };
      if (u[15] === 0x4c) { const b = u[21] | (u[22] << 8) | (u[23] << 16) | (u[24] << 24); return { width: (b & 0x3fff) + 1, height: ((b >> 14) & 0x3fff) + 1, isKtx2: false }; }
      if (u[15] === 0x58) return { width: (u[24] | (u[25] << 8) | (u[26] << 16)) + 1, height: (u[27] | (u[28] << 8) | (u[29] << 16)) + 1, isKtx2: false };
    }
  }
  return { width: 0, height: 0, isKtx2: false };
}

function mergeTexMeta(base, ref) {
  if (!base || !ref || typeof ref !== 'object') return base;
  const out = { ...base };
  if (ref.scale !== undefined) out.scale = ref.scale;
  if (ref.strength !== undefined) out.strength = ref.strength;
  if (ref.srgb !== undefined) out.srgb = ref.srgb;
  if (ref.texCoord !== undefined) out.texCoord = ref.texCoord;
  const xform = ref.uvTransform ?? ref.extensions?.KHR_texture_transform;
  if (xform && !out.uvTransform) out.uvTransform = xform;
  const wS = ref.wrapS ?? ref.sampler?.wrapS;
  const wT = ref.wrapT ?? ref.sampler?.wrapT;
  if (wS !== undefined && out.wrapS === undefined) out.wrapS = wS;
  if (wT !== undefined && out.wrapT === undefined) out.wrapT = wT;
  return out;
}

export function resolveExternalTexSource(ref, scene) {
  if (ref == null) return null;
  if (typeof ref === 'number') { const s = scene?.textures?.[ref] ?? scene?.images?.[ref]; return s ? resolveExternalTexSource(s, scene) : null; }
  if (typeof ref === 'string') {
    const url = ref.trim();
    return url ? { url, bitmap: null, rgba: null, bytes: null, gpuTexture: null, width: 0, height: 0, _key: `url:${url}` } : null;
  }
  if (typeof ref !== 'object') return null;
  if (isDrawable(ref)) {
    const w = (ref.width || ref.naturalWidth || 0) | 0, h = (ref.height || ref.naturalHeight || 0) | 0;
    return { bitmap: ref, rgba: null, bytes: null, gpuTexture: null, url: null, width: w, height: h, _key: ref };
  }
  if (isGpuTex(ref)) {
    return { gpuTexture: ref, bitmap: null, rgba: null, bytes: null, url: null, width: ref.width | 0, height: ref.height | 0, _key: ref };
  }
  if (ref instanceof ArrayBuffer || ArrayBuffer.isView(ref)) {
    const bytes = toU8(ref);
    const sn = sniffImageDimensions(bytes);
    return { bytes, bitmap: null, rgba: null, gpuTexture: null, url: null, mimeType: 'image/png', width: sn.width, height: sn.height, isKtx2: sn.isKtx2, _key: ref };
  }

  if (ref.texture && isGpuTex(ref.texture)) {
    return mergeTexMeta({ gpuTexture: ref.texture, bitmap: null, rgba: null, bytes: null, url: null, width: ref.texture.width | 0, height: ref.texture.height | 0, _key: ref.texture }, ref);
  }

  const raw = ref.rgba || ref.bytes || ref.bitmap || ref.image || ref.data || ref.url || ref.uri;
  if (!raw && typeof ref.index === 'number') {
    const e = scene?.textures?.[ref.index] ?? scene?.images?.[ref.index];
    const r = e && e !== ref ? resolveExternalTexSource(e, scene) : null;
    return r ? mergeTexMeta(r, ref) : null;
  }
  if (!raw && typeof ref.imageIndex === 'number') {
    const im = scene?.images?.[ref.imageIndex];
    const r = im && im !== ref ? resolveExternalTexSource(im, scene) : null;
    return r ? mergeTexMeta(r, ref) : null;
  }
  if (ref.image && !ref.rgba && !ref.bytes && !ref.bitmap) {
    const r = resolveExternalTexSource(ref.image, scene);
    return r ? mergeTexMeta(r, ref) : null;
  }

  const rgba = ref.rgba ?? (ref.data && ref.width > 0 && ref.height > 0 ? ref.data : null);
  const rawBytes = ref.bytes ?? (!rgba && ref.data ? ref.data : null);
  const bytes = rawBytes ? toU8(rawBytes) : null;
  const url = typeof ref.url === 'string' ? ref.url.trim() : (typeof ref.uri === 'string' ? ref.uri.trim() : null);

  if (rgba || bytes || ref.bitmap || url) {
    const sn = bytes && !(ref.width > 0 && ref.height > 0) ? sniffImageDimensions(bytes) : { width: 0, height: 0, isKtx2: false };
    const bm = ref.bitmap ?? null;
    const w = (ref.width || (bm ? (bm.width || bm.naturalWidth || 0) : 0) || sn.width || 0) | 0;
    const h = (ref.height || (bm ? (bm.height || bm.naturalHeight || 0) : 0) || sn.height || 0) | 0;
    const _key = bm ?? rgba ?? rawBytes ?? (url ? `url:${url}` : ref);
    return mergeTexMeta({
      bitmap: bm, rgba, bytes, gpuTexture: null, url: url || null,
      mimeType: ref.mimeType ?? 'image/png', width: w, height: h,
      isKtx2: sn.isKtx2 || ref.mimeType === 'image/ktx2', _key,
    }, ref);
  }
  return null;
}

const mkArrTex = (d, s, l, m) => d.createTexture({ size: [s, s, l], mipLevelCount: m, dimension: '2d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
const v2d = (t, l, m) => t.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1 });
const arrV = (t, l, m) => t.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: l, baseMipLevel: 0, mipLevelCount: m });
const mkBg3 = (d, layout, buf, slot, r1, r2) => d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: buf, offset: slot * 256, size: 16 } }, { binding: 1, resource: r1 }, { binding: 2, resource: r2 }] });

function runMipChain(device, encoder, pipe, bgl, uniBuf, size, mips, targets) {
  for (let m = 1; m < mips; m++) {
    const wg = Math.ceil(Math.max(1, size >> m) / 8), p = encoder.beginComputePass();
    p.setPipeline(pipe);
    for (const [tex, layer, isN] of targets) { p.setBindGroup(0, mkBg3(device, bgl, uniBuf, (m - 1) * 2 + isN, v2d(tex, layer, m - 1), v2d(tex, layer, m))); p.dispatchWorkgroups(wg, wg, 1); }
    p.end();
  }
}

export function extractFieldUniforms(fg) {
  const byName = new Map();
  const explicit = fg?.uniforms ?? fg?.usedUniforms;
  if (Array.isArray(explicit)) {
    for (const u of explicit) if (u?.name) byName.set(u.name, u);
  } else if (explicit && typeof explicit === 'object') {
    for (const [name, u] of Object.entries(explicit)) if (u) byName.set(name, { name, ...u });
  }
  // Walk AST to discover uniform() nodes even if fieldGraph didn't surface .uniforms
  const ast = fg?.ast;
  if (ast) {
    const seen = new Set();
    const stack = Array.isArray(ast) ? [...ast] : (ast.op ? [ast] : Object.values(ast));
    while (stack.length) {
      const n = stack.pop();
      if (!n || typeof n !== 'object' || seen.has(n)) continue;
      seen.add(n);
      if (n.op === 'uniform' && n.value?.name && !byName.has(n.value.name)) {
        byName.set(n.value.name, { name: n.value.name, type: n.type ?? n.value.type ?? 'f32', defaultValue: n.value.defaultValue });
      }
      if (Array.isArray(n.args)) for (const a of n.args) if (a && typeof a === 'object') stack.push(a);
    }
  }
  // Parse struct G4FieldUniforms from WGSL to match exact field names & types in declaration order
  const wgsl = String(fg?.wgsl || '');
  const m = /\bstruct\s+G4FieldUniforms\s*\{([^}]*)\}/.exec(wgsl);
  if (!m) return [];
  // Parse optional g4_default_uniforms() arguments as fallback when AST/uniforms metadata is omitted
  const defArgs = [];
  const dm = /\bfn\s+g4_default_uniforms\s*\([^)]*\)\s*->\s*G4FieldUniforms\s*\{\s*return\s+G4FieldUniforms\s*\(([\s\S]*?)\)\s*;\s*\}/.exec(wgsl);
  if (dm) {
    let depth = 0, cur = '';
    for (const ch of dm[1]) {
      if (ch === '(') depth++;
      else if (ch === ')') depth--;
      if (ch === ',' && depth === 0) { defArgs.push(cur.trim()); cur = ''; }
      else cur += ch;
    }
    if (cur.trim()) defArgs.push(cur.trim());
  }
  const parseDefArg = (raw, type) => {
    if (!raw) return null;
    if (type === 'bool') return raw === 'true';
    if (type === 'f32') { const n = Number(raw); return Number.isFinite(n) ? n : 0; }
    const nums = raw.match(/[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g);
    const w = type === 'vec4' ? 4 : type === 'vec3' ? 3 : 2;
    if (!nums) return new Array(w).fill(0);
    // Skip leading vector width digit from "vec3<f32>(" if matched
    const start = raw.startsWith('vec') ? (raw.includes('<f32>') ? 2 : 1) : 0;
    const vals = nums.slice(start).map(Number);
    if (vals.length === 1) return new Array(w).fill(vals[0]);
    return Array.from({ length: w }, (_, j) => vals[j] ?? 0);
  };
  const fields = [];
  for (const line of m[1].split(/[;\n,]/)) {
    const fm = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_<>]+)\s*$/.exec(line.trim());
    if (!fm) continue;
    const wgslField = fm[1], wgslType = fm[2];
    const cleanName = wgslField.startsWith('u_') && !byName.has(wgslField) && byName.has(wgslField.slice(2)) ? wgslField.slice(2) : (wgslField.startsWith('u_') ? wgslField.slice(2) : wgslField);
    const meta = byName.get(wgslField) ?? byName.get(cleanName) ?? [...byName.values()][fields.length] ?? null;
    const type = wgslType.startsWith('vec4') ? 'vec4' : wgslType.startsWith('vec3') ? 'vec3' : wgslType.startsWith('vec2') ? 'vec2' : wgslType === 'bool' ? 'bool' : 'f32';
    const defVal = meta?.defaultValue !== undefined && meta?.defaultValue !== null ? meta.defaultValue : parseDefArg(defArgs[fields.length], type);
    fields.push({ name: meta?.name ?? cleanName, wgslField, wgslType, type, defaultValue: defVal });
  }
  return fields;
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

function buildCustomFieldBakeWgsl(customWgsl, ext = null) {
  const s = String(customWgsl || '');
  if (/\bfn\s+g4_eval_material\b/.test(s)) {
    const a = /\bcameraPos\s*:/.test(s) ? 'wp,vec3f(0.0,1.0,0.0),uv,0.0,0.0,1.0,1.0,vec3f(0.0,1.0,0.0),vec3f(0.0,2.0,0.0)' : 'wp,vec3f(0.0,1.0,0.0),uv,0.0,0.0,1.0,1.0';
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
    return `${NOISE_WGSL}\n${s}\n@compute @workgroup_size(8,8,1)fn cs_bake_custom(@builtin(global_invocation_id)g:vec3u){let sz=u_bake.size;if(g.x>=sz||g.y>=sz){return;}let uv=(vec2f(g.xy)+0.5)/f32(sz);let sc=max(u_bake.bumpScale,0.001);let wp=vec3f(uv.x*sc,0.0,uv.y*sc);let inp=G4FieldInput(${a});${uniInit}let p=vec2i(g.xy);textureStore(outAlbedo,p,vec4f(clamp(m.color,vec3f(0.0),vec3f(1.0)),1.0));textureStore(outOrm,p,vec4f(${/\bao\s*:/.test(s) ? 'clamp(m.ao,0.0,1.0)' : '1.0'},clamp(m.roughness,0.04,1.0),clamp(m.metallic,0.0,1.0),${/\bheight\s*:/.test(s) ? 'clamp(m.height*0.5+0.5,0.0,1.0)' : '0.5'}));}`;
  }
  return `${NOISE_WGSL}\n${s}\n@compute @workgroup_size(8,8,1)fn cs_bake_custom(@builtin(global_invocation_id)g:vec3u){let sz=u_bake.size;if(g.x>=sz||g.y>=sz){return;}let c=evalFieldMaterial((vec2f(g.xy)+0.5)/f32(sz),u_bake.seed,u_bake.bumpScale);let p=vec2i(g.xy);textureStore(outAlbedo,p,vec4f(clamp(c.albedo,vec3f(0.0),vec3f(1.0)),clamp(c.mask,0.0,1.0)));textureStore(outOrm,p,vec4f(clamp(c.ao,0.0,1.0),clamp(c.rough,0.04,1.0),clamp(c.metal,0.0,1.0),clamp(c.height,0.0,1.0)));}`;
}

const BUMPS = [1.8, 5.2, 3.6, 3.8, 3, 1.3, 5.4, 1.3, 3.4, 4.2];

export async function bakeProceduralMaterialArrays(device, extraFieldMaterials = [], opts = {}) {
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()), t0 = now();
  const extras = Array.isArray(extraFieldMaterials) ? extraFieldMaterials : [], totalLayers = PBR_BASE_LAYER_COUNT + extras.length;
  const reqSize = Number(opts?.size);
  const size = (reqSize === 128 || reqSize === 256 || reqSize === 512) ? reqSize : PBR_TEX_SIZE;
  const mipCount = Math.floor(Math.log2(size)) + 1, customLayerMap = new Map();
  const albedoArray = mkArrTex(device, size, totalLayers, mipCount), normalArray = mkArrTex(device, size, totalLayers, mipCount), ormArray = mkArrTex(device, size, totalLayers, mipCount);
  const C = GPUShaderStage.COMPUTE, sto = { storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } }, t2d = { texture: { sampleType: 'float', viewDimension: '2d' } };
  const bakeBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: 'uniform' } }, { binding: 1, visibility: C, ...sto }, { binding: 2, visibility: C, ...sto }] });
  const texToStoBgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: 'uniform' } }, { binding: 1, visibility: C, ...t2d }, { binding: 2, visibility: C, ...sto }] });
  const mkP = (bgl, code, entryPoint) => device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }), compute: { module: device.createShaderModule({ code }), entryPoint } });

  const wantedBase = Array.isArray(opts?.layers)
    ? [...new Set(opts.layers.map((r) => resolveTextureLayer(r)).filter((l) => l >= 0 && l < PBR_BASE_LAYER_COUNT))]
    : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const initialLayers = [...wantedBase, ...extras.map((_, i) => PBR_BASE_LAYER_COUNT + i)];
  const bakedBase = new Set(wantedBase);
  const bakeWgsl = wantedBase.length === PBR_BASE_LAYER_COUNT ? BAKE_BUILTIN_WGSL : buildSubsetBakeWgsl(wantedBase.length ? wantedBase : [0]);
  const [bakePipe, normPipe, mipPipe] = await Promise.all([
    wantedBase.length ? mkP(bakeBgl, bakeWgsl, 'cs_bake_material') : Promise.resolve(null),
    mkP(texToStoBgl, BAKE_NORMAL_WGSL, 'cs_bake_normal'),
    mkP(texToStoBgl, MIP_DOWNSAMPLE_WGSL, 'cs_mip_downsample'),
  ]);

  const customPipes = [];
  for (let i = 0; i < extras.length; i++) {
    const ext = extras[i], layerIdx = PBR_BASE_LAYER_COUNT + i, key = ext.id ?? ext.name ?? `custom_${i}`;
    customLayerMap.set(key, layerIdx);
    try {
      const wgsl = ext?.fieldGraph?.wgsl ?? ext?.wgsl; if (!wgsl) throw 0;
      customPipes.push({ pipe: await mkP(bakeBgl, buildCustomFieldBakeWgsl(wgsl, ext), 'cs_bake_custom'), seed: ext.seed ?? (101 + i * 17), scale: ext.scale ?? 1, bump: ext.bumpScale ?? 3.2 });
    } catch (e) { console.warn('[Gelatin4] Custom baker failed:', key, e); customPipes.push({ pipe: null, seed: 101 + i * 17, scale: 1, bump: 2 }); }
  }

  const tD0 = now(), UNIF = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const bakeData = new ArrayBuffer(totalLayers * 256), normData = new ArrayBuffer(totalLayers * 256);
  for (let l = 0; l < totalLayers; l++) {
    const c = l >= PBR_BASE_LAYER_COUNT ? customPipes[l - PBR_BASE_LAYER_COUNT] : null;
    const u32 = new Uint32Array(bakeData, l * 256, 4), f32 = new Float32Array(bakeData, l * 256, 4);
    u32[0] = (c && !c.pipe) ? 0 : l; u32[1] = size; f32[2] = c ? c.seed : (17 + l * 31); f32[3] = c ? c.scale : 1;
    new Uint32Array(normData, l * 256, 1)[0] = size; new Float32Array(normData, l * 256 + 4, 1)[0] = c ? c.bump : (BUMPS[l] ?? 3);
  }
  const mipData = new ArrayBuffer((mipCount - 1) * 512);
  for (let m = 1; m < mipCount; m++) for (let n = 0; n < 2; n++) new Uint32Array(mipData, ((m - 1) * 2 + n) * 256, 2).set([Math.max(1, size >> m), n]);
  const mkU = (ab) => { const b = device.createBuffer({ size: ab.byteLength, usage: UNIF }); device.queue.writeBuffer(b, 0, ab); return b; };
  const bakeBuf = mkU(bakeData), normBuf = mkU(normData), mipBuf = mkU(mipData);

  const dispatchLayers = (layers, pipe) => {
    if (!layers.length) return;
    const enc = device.createCommandEncoder(), wg0 = Math.ceil(size / 8);
    let pass = enc.beginComputePass();
    for (const l of layers) {
      const c = l >= PBR_BASE_LAYER_COUNT ? customPipes[l - PBR_BASE_LAYER_COUNT] : null;
      pass.setPipeline(c?.pipe || pipe);
      pass.setBindGroup(0, mkBg3(device, bakeBgl, bakeBuf, l, v2d(albedoArray, l, 0), v2d(ormArray, l, 0)));
      pass.dispatchWorkgroups(wg0, wg0, 1);
    }
    pass.end();
    pass = enc.beginComputePass(); pass.setPipeline(normPipe);
    for (const l of layers) { pass.setBindGroup(0, mkBg3(device, texToStoBgl, normBuf, l, v2d(ormArray, l, 0), v2d(normalArray, l, 0))); pass.dispatchWorkgroups(wg0, wg0, 1); }
    pass.end();
    const mipT = [];
    for (const [tex, isN] of [[albedoArray, 0], [normalArray, 1], [ormArray, 0]]) for (const l of layers) mipT.push([tex, l, isN]);
    runMipChain(device, enc, mipPipe, texToStoBgl, mipBuf, size, mipCount, mipT);
    device.queue.submit([enc.finish()]);
  };

  if (initialLayers.length) dispatchLayers(initialLayers, bakePipe);
  const tD1 = now();
  let destroyed = false;
  if (bakedBase.size === PBR_BASE_LAYER_COUNT) {
    device.queue.onSubmittedWorkDone().then(() => { if (!destroyed) { try { bakeBuf.destroy(); normBuf.destroy(); } catch {} } });
  }

  let ensureChain = Promise.resolve();
  const baker = {
    albedoArray, normalArray, ormArray,
    albedoView: arrV(albedoArray, totalLayers, mipCount), normalView: arrV(normalArray, totalLayers, mipCount), ormView: arrV(ormArray, totalLayers, mipCount),
    layerCount: totalLayers, mipCount, size, customLayerMap,
    _mipPipeline: mipPipe, _texToStoBgl: texToStoBgl, _mipUniformBuf: mipBuf, _extCtx: null,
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
    destroy() { destroyed = true; for (const r of [albedoArray, normalArray, ormArray, bakeBuf, normBuf, mipBuf, baker._extCtx?.wTex, baker._extCtx?.nTex]) try { r?.destroy(); } catch {} },
  };
  return baker;
}

const EXT_FLAGS = [0, 1, 2, 6, 10, 18, 22, 26];

function getExtCtx(device, baker) {
  if (baker._extCtx) return baker._extCtx;
  const C = GPUShaderStage.COMPUTE, t2 = { texture: { sampleType: 'float', viewDimension: '2d' } };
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
  const mk1 = (c) => { const t = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); device.queue.writeTexture({ texture: t }, new Uint8Array(c), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]); return t; };
  const wTex = mk1([255, 255, 255, 255]), nTex = mk1([128, 128, 255, 255]);
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  return (baker._extCtx = { bgl, pipeline, wTex, wV: wTex.createView(), nTex, nV: nTex.createView(), sampler });
}

function upTex2D(device, src, dec, temps, cache) {
  if (!src) return null;
  if (src.gpuTexture) return src.gpuTexture.createView();
  let bm = dec?.get(src) ?? (cache && src._key != null ? cache.get(src._key) : null) ?? src.bitmap ?? null;
  if (bm && typeof HTMLImageElement !== 'undefined' && bm instanceof HTMLImageElement && (!bm.complete || !bm.naturalWidth)) bm = null;
  if (bm) {
    const w = Math.max(1, (bm.width || bm.naturalWidth || 1) | 0), h = Math.max(1, (bm.height || bm.naturalHeight || 1) | 0);
    const t = device.createTexture({ size: [w, h, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    device.queue.copyExternalImageToTexture({ source: bm, flipY: false }, { texture: t }, [w, h]);
    temps.push(t); return t.createView();
  }
  if (src.rgba && src.width > 0 && src.height > 0) {
    const w = Math.max(1, src.width | 0), h = Math.max(1, src.height | 0);
    const u8 = ArrayBuffer.isView(src.rgba) ? new Uint8Array(src.rgba.buffer, src.rgba.byteOffset, Math.min(src.rgba.byteLength, w * h * 4)) : new Uint8Array(src.rgba);
    const t = device.createTexture({ size: [w, h, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: t }, u8, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
    temps.push(t); return t.createView();
  }
  return null;
}

export function createExternalMaterialArrays(device, baker, extSpecs, opts = {}) {
  const maxDim = Math.min(2048, device.limits?.maxTextureDimension2D ?? 2048);
  const maxLayers = opts.maxLayers ?? device.limits?.maxTextureArrayLayers ?? 256;
  const includeBase = opts.includeBase !== false;
  const baseCount = includeBase ? baker.layerCount : 0;
  const cache = opts.decodedCache ?? null;

  let reqSz = Number(opts.size);
  if (!Number.isFinite(reqSz) || reqSz <= 0) {
    let mx = 0;
    for (const s of extSpecs) {
      for (const src of [s.baseColor, s.normal, s.mr, s.occ, s.emissive, s.trans]) {
        if (!src) continue;
        const cb = cache && src._key != null ? cache.get(src._key) : null;
        const w = (cb?.width || src.width || src.bitmap?.width || src.bitmap?.naturalWidth || 0) | 0;
        const h = (cb?.height || src.height || src.bitmap?.height || src.bitmap?.naturalHeight || 0) | 0;
        if (w > mx) mx = w;
        if (h > mx) mx = h;
      }
    }
    if (mx <= 0) reqSz = baker.size;
    else { let p2 = 64; while (p2 < mx && p2 < maxDim) p2 <<= 1; reqSz = Math.min(p2, maxDim); }
  }
  const size = Math.max(64, Math.min(maxDim, reqSz | 0));
  const mipCount = Math.floor(Math.log2(size)) + 1;

  const neededExt = extSpecs.reduce((a, s) => a + (s.hasEmissive ? 2 : 1), 0);
  const spare = Math.max(0, Math.min(opts.spareLayers ?? 0, maxLayers - (baseCount + neededExt)));
  let totalLayers = Math.max(1, baseCount + neededExt + spare);
  if (totalLayers > maxLayers) {
    console.error(`[Gelatin4] External texture layer count (${totalLayers}) exceeds device maxTextureArrayLayers (${maxLayers}); clamping overflow layers.`);
    totalLayers = maxLayers;
  }
  let usedLayers = Math.min(baseCount + neededExt, totalLayers);

  const albedoArray = mkArrTex(device, size, totalLayers, mipCount);
  const normalArray = mkArrTex(device, size, totalLayers, mipCount);
  const ormArray = mkArrTex(device, size, totalLayers, mipCount);
  const ctx = getExtCtx(device, baker), wg0 = Math.ceil(size / 8);

  const UNIF = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const ud = new ArrayBuffer(EXT_FLAGS.length * 256);
  for (let i = 0; i < EXT_FLAGS.length; i++) new Uint32Array(ud, i * 256, 2).set([size, EXT_FLAGS[i]]);
  const uniBuf = device.createBuffer({ size: ud.byteLength, usage: UNIF });
  device.queue.writeBuffer(uniBuf, 0, ud);

  let ownMipBuf = null;
  let mipBuf = baker._mipUniformBuf;
  if (size !== baker.size) {
    const md = new ArrayBuffer(Math.max(1, mipCount - 1) * 512);
    for (let m = 1; m < mipCount; m++) for (let n = 0; n < 2; n++) new Uint32Array(md, ((m - 1) * 2 + n) * 256, 2).set([Math.max(1, size >> m), n]);
    ownMipBuf = device.createBuffer({ size: md.byteLength, usage: UNIF });
    device.queue.writeBuffer(ownMipBuf, 0, md);
    mipBuf = ownMipBuf;
  }

  const runSpecs = (enc, specs, dec, temps) => {
    const mips = [], p = enc.beginComputePass();
    p.setPipeline(ctx.pipeline);
    const pk = (slot, a, b, c, dst, l) => {
      p.setBindGroup(0, device.createBindGroup({
        layout: ctx.bgl,
        entries: [
          { binding: 0, resource: { buffer: uniBuf, offset: slot * 256, size: 16 } },
          { binding: 1, resource: a },
          { binding: 2, resource: b },
          { binding: 3, resource: ctx.sampler },
          { binding: 4, resource: v2d(dst, l, 0) },
          { binding: 5, resource: c },
        ],
      }));
      p.dispatchWorkgroups(wg0, wg0, 1);
    };
    for (const s of specs) {
      if (s.baseLayer >= totalLayers) continue;
      const aV = upTex2D(device, s.baseColor, dec, temps, cache);
      const nV = upTex2D(device, s.normal, dec, temps, cache);
      const mV = upTex2D(device, s.mr, dec, temps, cache);
      const oV = upTex2D(device, s.occ, dec, temps, cache);
      const tV = upTex2D(device, s.trans, dec, temps, cache);
      pk(aV && s.baseColor?.srgb !== false ? 1 : 0, aV ?? ctx.wV, ctx.wV, ctx.wV, albedoArray, s.baseLayer);
      pk(0, nV ?? ctx.nV, ctx.wV, ctx.wV, normalArray, s.baseLayer);
      const ormBaseSlot = oV ? 3 : (s.isOrm && mV ? 4 : 2);
      const ormSlot = tV ? (ormBaseSlot + 3) : ormBaseSlot;
      pk(ormSlot, mV ?? ctx.wV, oV ?? ctx.wV, tV ?? ctx.wV, ormArray, s.baseLayer);
      mips.push([albedoArray, s.baseLayer, 0], [normalArray, s.baseLayer, 1], [ormArray, s.baseLayer, 0]);
      if (s.hasEmissive && s.baseLayer + 1 < totalLayers) {
        const eV = upTex2D(device, s.emissive, dec, temps, cache);
        pk(eV && s.emissive?.srgb !== false ? 1 : 0, eV ?? ctx.wV, ctx.wV, ctx.wV, albedoArray, s.baseLayer + 1);
        mips.push([albedoArray, s.baseLayer + 1, 0]);
      }
    }
    p.end();
    if (mips.length && mipCount > 1) runMipChain(device, enc, baker._mipPipeline, baker._texToStoBgl, mipBuf, size, mipCount, mips);
  };

  const enc = device.createCommandEncoder();
  if (includeBase && baseCount > 0) {
    const pairs = [[baker.albedoArray, albedoArray], [baker.normalArray, normalArray], [baker.ormArray, ormArray]];
    if (size === baker.size) {
      for (let m = 0; m < mipCount; m++) {
        const dim = Math.max(1, size >> m);
        for (const [s, d] of pairs) enc.copyTextureToTexture({ texture: s, mipLevel: m }, { texture: d, mipLevel: m }, [dim, dim, baseCount]);
      }
    } else {
      const mips = [], p = enc.beginComputePass();
      p.setPipeline(ctx.pipeline);
      for (let l = 0; l < baseCount; l++) {
        for (const [s, d, isN] of [[baker.albedoArray, albedoArray, 0], [baker.normalArray, normalArray, 1], [baker.ormArray, ormArray, 0]]) {
          p.setBindGroup(0, device.createBindGroup({
            layout: ctx.bgl,
            entries: [
              { binding: 0, resource: { buffer: uniBuf, offset: 0, size: 16 } },
              { binding: 1, resource: v2d(s, l, 0) },
              { binding: 2, resource: ctx.wV },
              { binding: 3, resource: ctx.sampler },
              { binding: 4, resource: v2d(d, l, 0) },
              { binding: 5, resource: ctx.wV },
            ],
          }));
          p.dispatchWorkgroups(wg0, wg0, 1);
          mips.push([d, l, isN]);
        }
      }
      p.end();
      if (mips.length && mipCount > 1) runMipChain(device, enc, baker._mipPipeline, baker._texToStoBgl, mipBuf, size, mipCount, mips);
    }
  }
  const t0 = []; runSpecs(enc, extSpecs, null, t0); device.queue.submit([enc.finish()]);
  if (t0.length) device.queue.onSubmittedWorkDone().then(() => { for (const t of t0) try { t.destroy(); } catch {} });

  const pendingAsync = [], seen = new Set();
  for (const s of extSpecs) for (const src of [s.baseColor, s.normal, s.mr, s.occ, s.emissive, s.trans]) {
    if (!src || seen.has(src)) continue;
    if (src.gpuTexture) continue;
    if (cache && src._key != null && cache.has(src._key)) continue;
    const needImg = src.bitmap && typeof HTMLImageElement !== 'undefined' && src.bitmap instanceof HTMLImageElement && (!src.bitmap.complete || !src.bitmap.naturalWidth);
    if ((!src.bitmap && !src.rgba && (src.bytes || src.url)) || needImg) { seen.add(src); pendingAsync.push(src); }
  }

  let dead = false;
  return {
    albedoArray, normalArray, ormArray,
    albedoView: arrV(albedoArray, totalLayers, mipCount), normalView: arrV(normalArray, totalLayers, mipCount), ormView: arrV(ormArray, totalLayers, mipCount),
    layerCount: totalLayers, baseCount, size, mipCount, pendingAsync,
    get usedLayers() { return usedLayers; },
    allocateLayers(n = 1) {
      if (usedLayers + n > totalLayers) return -1;
      const base = usedLayers; usedLayers += n; return base;
    },
    updateSpec(spec, dec = null) {
      if (dead || !spec || spec.baseLayer >= totalLayers) return false;
      const e = device.createCommandEncoder(), tp = []; runSpecs(e, [spec], dec, tp); device.queue.submit([e.finish()]);
      if (tp.length) device.queue.onSubmittedWorkDone().then(() => { for (const t of tp) try { t.destroy(); } catch {} });
      return true;
    },
    applyDecoded(dec) {
      if (dead || !dec?.size) return;
      const dirty = extSpecs.filter((s) => [s.baseColor, s.normal, s.mr, s.occ, s.emissive, s.trans].some((x) => x && dec.has(x)));
      if (!dirty.length) return;
      const e = device.createCommandEncoder(), tp = []; runSpecs(e, dirty, dec, tp); device.queue.submit([e.finish()]);
      if (tp.length) device.queue.onSubmittedWorkDone().then(() => { for (const t of tp) try { t.destroy(); } catch {} });
    },
    destroy() { dead = true; for (const t of [albedoArray, normalArray, ormArray, uniBuf, ownMipBuf]) try { t?.destroy(); } catch {} },
  };
}
