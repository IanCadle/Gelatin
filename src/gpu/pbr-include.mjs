// @gelatin/engine/gpu/pbr-include — Shared PBR/CSM/Clustered-Lights/HDRI WGSL include (tree-shakeable for @gelatin/engine/meshlet)
export const G0_F = `@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;`;
export const G0_FM = `${G0_F}@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;`;
/** True when a `defineMaterial()` field graph compiles or defines a vertex displacement stage (`g4_eval_vertex`). */
export const hasFieldVertex = (g) => Boolean(g?.hasVertexStage || (typeof g?.wgsl === 'string' && /\bfn\s+g4_eval_vertex\b/.test(g.wgsl)));
/** Append `Clip` to built-in (`shO`/`shSO`) or displaced field (`<id> shO`) shadow pipeline names when clip planes are active. */
export const clipShadowPipe = (name) => (name && /^(shS?[OCD](CW)?|.+ sh[OCD](CW)?)$/.test(name) ? `${name}Clip` : name);

/**
 * What a scene may use of the surface shader. The shader with all of it is built first and can draw everything; then one with only
 * what the scene does use is built, which has far less to run through (see `Pipelines.trimmed`).
 */
const TRAITS = 'STUDIO SKY BOXES HDRI CLOUDS FOG SHADOW LAMPS MANY_LAMPS LAMP_SHADOWS VIEWS ANISO COAT SSS PICTURES TRIPLANAR KHR_EXT DDGI CLIP LIGHTMAP LIGHT_EXT'.split(' ');
/** Extra lean-shader trait bit (not a WGSL override): set when `shadowBounds` uses `focus` or `landscape`. */
export const FIXED_SUN_BIT = 2097152;
/** Extra lean-shader trait bit (not a WGSL override): set when opt-in `sunCascades > 2` is active on automatic bounds. */
export const MULTI_CASCADE_BIT = 4194304;
/** Extra surface-shader trait bit (not a WGSL override): set when surface LTC area lights are active. */
export const AREA_LIGHTS_BIT = 8388608;
/** Extra surface-shader trait bit (not a WGSL override): set when surface local reflection probes are active. */
export const LOCAL_PROBES_BIT = 16777216;
/** Extra surface-shader trait bit (not a WGSL override): set when a top-down scatter sky-visibility map is bound. */
export const SCATTER_SKY_MAP_BIT = 33554432;
/** The bits of these traits: `traitBits({ FOG: true })`. */
export function traitBits(used) {
  let bits = 0;
  for (const name in used) if (used[name]) bits |= 1 << TRAITS.indexOf(name);
  return bits;
}
/** What the material that packMaterialGpu() wrote at `f[o]` uses. `graph`: its shader is its own, which can give it a coat. */
export const materialTraits = (f, o, graph = false, ext = null, eo = 0) => traitBits({
  ANISO: f[o + 23] !== 0, COAT: graph || f[o + 5] > 0, SSS: f[o + 35] > 0 && ((f[o + 38] | 0) & 64) === 0, PICTURES: f[o + 12] >= 0, TRIPLANAR: f[o + 14] > 0,
  KHR_EXT: f[o + 26] > 0 || f[o + 27] > 0 || ((f[o + 39] | 0) & 7340032) !== 0
    || Boolean(ext && (ext[eo + 7] !== 0 || (ext.length > eo + 60 && (ext[eo + 60] !== 0
      || Math.abs(ext[eo + 59] - 1) > 1e-4 || Math.abs(ext[eo + 56] - 1) > 1e-4 || Math.abs(ext[eo + 57] - 1) > 1e-4 || Math.abs(ext[eo + 58] - 1) > 1e-4)))),
  CLIP: (((f[o + 38] | 0) >> 16) & 63) !== 0,
  LIGHTMAP: Boolean(ext && ((ext[eo + 15] | 0) & 3) !== 0),
});
export const traitConstants = (bits) => Object.fromEntries(TRAITS.map((name, k) => [`G4_${name}`, (bits >> k) & 1]));

let shaderCode, stageOvCache;
/** Associate WGSL source text with a `GPUShaderModule` for per-entry-point override filtering. */
export const rememberShaderCode = (mod, code) => {
  if (mod && typeof code === 'string') (shaderCode ??= new WeakMap()).set(mod, code);
  return mod;
};
function entryOverrides(code, entryPoint) {
  let byEntry = (stageOvCache ??= new Map()).get(code);
  if (!byEntry) {
    byEntry = new Map();
    const clean = code.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, '');
    const ovs = [...clean.matchAll(/\boverride\s+([A-Za-z_]\w*)/g)].map((m) => m[1]);
    if (ovs.length) {
      const fns = new Map(), fnRe = /\bfn\s+([A-Za-z_]\w*)\s*\(/g;
      let m;
      while ((m = fnRe.exec(clean))) {
        let i = fnRe.lastIndex - 1, d = 0;
        for (; i < clean.length; i++) if (clean[i] === '(') d++; else if (clean[i] === ')' && --d === 0) { i++; break; }
        const b = clean.indexOf('{', i);
        if (b < 0) continue;
        let e = b;
        for (d = 0; e < clean.length; e++) if (clean[e] === '{') d++; else if (clean[e] === '}' && --d === 0) { e++; break; }
        fns.set(m[1], clean.slice(b, e));
        fnRe.lastIndex = e;
      }
      const constDeps = [];
      for (const cm of clean.matchAll(/\bconst\s+([A-Za-z_]\w*)[^=]*=([^;]+);/g)) {
        const deps = ovs.filter((ov) => cm[2].includes(ov) && new RegExp(`\\b${ov}\\b`).test(cm[2]));
        if (deps.length) constDeps.push([cm[1], new RegExp(`\\b${cm[1]}\\b`), deps]);
      }
      byEntry.d = [fns, [...fns.keys()].map((n) => [n, new RegExp(`\\b${n}\\s*\\(`)]), ovs.map((ov) => [ov, new RegExp(`\\b${ov}\\b`)]), constDeps];
    }
    if (stageOvCache.size >= 128) stageOvCache.delete(stageOvCache.keys().next().value);
    stageOvCache.set(code, byEntry);
  }
  if (!byEntry.d) return new Set();
  let used = byEntry.get(entryPoint);
  if (used) return used;
  const [fns, fnList, ovList, constDeps] = byEntry.d;
  if (!fns.has(entryPoint)) return null;
  const seen = new Set(), stack = [entryPoint];
  let combined = '';
  while (stack.length) {
    const f = stack.pop();
    if (seen.has(f)) continue;
    seen.add(f);
    const body = fns.get(f);
    combined += `${body}\n`;
    for (const [callee, re] of fnList) if (!seen.has(callee) && body.includes(callee) && re.test(body)) stack.push(callee);
  }
  used = new Set();
  for (const [ov, re] of ovList) if (combined.includes(ov) && re.test(combined)) used.add(ov);
  for (const [cn, re, deps] of constDeps) if (combined.includes(cn) && re.test(combined)) for (const ov of deps) used.add(ov);
  byEntry.set(entryPoint, used);
  return used;
}
/**
 * Filter a pipeline stage `constants` map to only overrides statically referenced by `entryPoint`.
 * WebKit (Safari 26) fails pipeline creation when `constants` includes module overrides unused by that stage.
 */
export function filterStageConstants(codeOrMod, entryPoint, constants) {
  if (!constants || !entryPoint) return constants;
  const src = typeof codeOrMod === 'string' ? codeOrMod : (shaderCode?.get(codeOrMod) ?? codeOrMod?.code);
  const used = typeof src === 'string' ? entryOverrides(src, entryPoint) : null;
  if (!used) return constants;
  let out;
  for (const k in constants) if (used.has(k)) (out ??= {})[k] = constants[k];
  return out;
}
const IN_STUDIO = '(!G4_SKY||(G4_STUDIO&&f.modeParams.x==5u))';

// Shared tone mappers (AgX + Khronos PBR Neutral + None) & triangular-PDF IGN 1-LSB dithering.
const AGX_CORE = `fn agx(ci:vec3f)->vec3f{let c=max(ci,vec3f(0.0));var v=vec3f(dot(vec3f(0.84248,0.07843,0.07922),c),dot(vec3f(0.04233,0.87847,0.07917),c),dot(vec3f(0.04238,0.07843,0.87914),c));
v=(clamp(log2(max(v,vec3f(1e-6))),vec3f(-12.47393),vec3f(4.026069))+12.47393)/16.5;let v2=v*v;let v4=v2*v2;v=15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+0.4298*v2+0.1191*v-0.00232;
return clamp(vec3f(dot(vec3f(1.19688,-0.09802,-0.09903),v),dot(vec3f(-0.0529,1.1519,-0.09896),v),dot(vec3f(-0.05297,-0.09804,1.15107),v)),vec3f(0.0),vec3f(1.0));}
fn ign(p:vec2f)->f32{return fract(52.982919*fract(dot(p,vec2f(0.06711056,0.00583715))));}
fn triDither(fc:vec2f)->f32{return(ign(fc)+ign(fc+vec2f(17.0,31.0))-1.0)*(0.5/255.0);}`;
export const AGX_WGSL = `${AGX_CORE}
fn linToSrgb(c:vec3f)->vec3f{let x=clamp(c,vec3f(0.0),vec3f(1.0));return select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308));}
fn pbrNeutral(ci:vec3f)->vec3f{var c=max(ci,vec3f(0.0));let x=min(c.r,min(c.g,c.b));c-=vec3f(select(0.04,x-6.25*x*x,x<0.08));let pk=max(c.r,max(c.g,c.b));if(pk<0.76){return clamp(c,vec3f(0.0),vec3f(1.0));}let np=1.0-0.0576/(pk-0.52);c*=np/pk;return clamp(mix(c,vec3f(np),1.0-1.0/(0.15*(pk-np)+1.0)),vec3f(0.0),vec3f(1.0));}
fn tonemap(c:vec3f,tm:u32,fc:vec2f)->vec3f{let h=(u_frame.modeParams.w&(1u<<22u))!=0u;var m=c;if(tm==0u){m=agx(c);}else{if(tm==1u){m=pbrNeutral(c);}else if(h){return max(c,vec3f(0.0));}if(!h){m=linToSrgb(m);}}return clamp(m+vec3f(triDither(fc)),vec3f(0.0),vec3f(1.0));}
fn directTm(c:vec3f,fc:vec2f,iv:vec2f,ex:f32,vg:f32,tm:u32)->vec3f{let v=fc*iv*2.0-1.0;return tonemap(c*max(ex,0.05)*clamp(1.0-dot(v,v)*vg,0.72,1.0),tm,fc);}`;

const agxOnlyWgsl = () => `${AGX_CORE}
fn directTm(c:vec3f,fc:vec2f,iv:vec2f,ex:f32,vg:f32,tm:u32)->vec3f{let v=fc*iv*2.0-1.0;return clamp(agx(c*max(ex,0.05)*clamp(1.0-dot(v,v)*vg,0.72,1.0))+vec3f(triDither(fc)),vec3f(0.0),vec3f(1.0));}`;

const LIGHTING_CONSTS = `const PI:f32=3.14159265;const INV_PI:f32=0.31830989;const TWO_PI:f32=6.28318531;`;
const SAFE_NORM_FN = `fn safeNormalize(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}`;
export const SKY_STRUCTS = `${LIGHTING_CONSTS}
struct PointLightGpu{posRange:vec4f,colorPower:vec4f,dirCos:vec4f,spotExtra:vec4f};
struct FrameUniforms{viewProj:mat4x4f,invViewProj:mat4x4f,shadowViewProj:mat4x4f,camPosTime:vec4f,camRightNear:vec4f,camUpFar:vec4f,camFwdFov:vec4f,viewport:vec4f,sunDirPower:vec4f,sunColorAmb:vec4f,skyZenith:vec4f,skyHorizon:vec4f,groundFog:vec4f,waterWind:vec4f,renderParams:vec4f,modeParams:vec4u,studioBox0Pos:vec4f,studioBox0Col:vec4f,studioBox1Pos:vec4f,studioBox1Col:vec4f,studioBox2Pos:vec4f,studioBox2Col:vec4f,shadowParams:vec4f,lights:array<PointLightGpu,8>,shadowViewProj0:mat4x4f,shadowViewProj1:mat4x4f,shadowCascade:vec4f,ssaoParams:vec4f,prevViewProj:mat4x4f,hdriParams:vec4f,postParams:vec4f,timeInfo:vec4f,clipMeta:vec4u,clipPlanes:array<vec4f,6>,rteOrigin:vec4f,shadowViewProj2:mat4x4f,shadowViewProj3:mat4x4f,shadowExtra:vec4f,shadowBiasExtra:vec4f,hazeParams0:vec4f,hazeParams1:vec4f,photoParams:vec4f,reserved0:vec4f,reserved1:vec4f};
${SAFE_NORM_FN}`;
const MESH_STRUCTS = `${SKY_STRUCTS}
struct RenderInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,ids:vec4u};
struct MaterialGpu{baseColorRough:vec4f,metalClearcoat:vec4f,emissiveStrength:vec4f,texMapping:vec4f,wearCavity:vec4f,wearColorAniso:vec4f,anisoParams:vec4f,optics:vec4f,absorptionSss:vec4f,windFlags:vec4f};`;
const BASE_STRUCTS = `${MESH_STRUCTS}
struct VertexIn{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f};`;

const TRAIT_OVERRIDES = TRAITS.map((name, i) => `override G4_${name}:bool=${i < 17};`).join('');
const XFORM_BASE = `fn xPos(i:RenderInstanceGpu,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}
fn xNrm(i:RenderInstanceGpu,n:vec3f)->vec3f{let r0=i.m0.xyz;let r1=i.m1.xyz;let r2=i.m2.xyz;let c0=cross(r1,r2);let c1=cross(r2,r0);let c2=cross(r0,r1);return safeNormalize(vec3f(dot(c0,n),dot(c1,n),dot(c2,n))*select(1.0,-1.0,dot(r0,c0)<0.0),vec3f(0.0,1.0,0.0));}`;
const MESH_SWAY_WGSL = `${XFORM_BASE}
fn xTan(i:RenderInstanceGpu,t:vec4f)->vec4f{let w=vec3f(dot(i.m0.xyz,t.xyz),dot(i.m1.xyz,t.xyz),dot(i.m2.xyz,t.xyz));let l=dot(w,w);let ds=select(1.0,-1.0,dot(i.m0.xyz,cross(i.m1.xyz,i.m2.xyz))<0.0);return vec4f(select(vec3f(0.0),w*inverseSqrt(l),l>1e-8),t.w*ds);}
fn wSway(p:vec3f,wf:f32,am:f32,fq:f32,sd:f32,f:FrameUniforms)->vec3f{let w=wf*am;if(w<=1e-5){return p;}let t=f.camPosTime.w*max(fq,0.4)*(0.65+0.055*f.waterWind.y);let d=safeNormalize(vec3f(f.waterWind.z,0.0,f.waterWind.w),vec3f(0.85,0.0,0.52));let sp=dot(p.xz,d.xz)*0.22+sd*TWO_PI;let g=sin(t*1.15+sp)*0.65+sin(t*2.45+sp*1.9+p.y*0.5)*0.35;let m=clamp(f.waterWind.y*0.11,0.15,2.5);let dp=(d*(g+0.22)+vec3f(-d.z,0.0,d.x)*(sin(t*5.7+p.x*2.3+p.z*1.7+sd*13.0)*0.18))*(w*m);return p+vec3f(dp.x,-abs(g)*w*0.12*m,dp.z);}`;
// Stationary sprays opt in with a reserved x value in the attachment; w is the negative outer range.
export const SCATTER_WGSL = `struct CompactScatterRecord{posScale:vec4f,packed:vec4u};
fn qRot(q:vec4f,v:vec3f)->vec3f{let t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
fn uScQ(r:CompactScatterRecord)->vec4f{let q=vec4f(unpack2x16snorm(r.packed.x),unpack2x16snorm(r.packed.y));let l=dot(q,q);return select(vec4f(0.0,0.0,0.0,1.0),q*inverseSqrt(l),l>1e-8);}
fn scDetail(a:vec4f,m:MaterialGpu)->bool{return a.w<0.0&&(u32(m.windFlags.z)&128u)!=0u;}
fn scSurface(a:vec4f,m:MaterialGpu)->vec4f{return select(a,vec4f(0.0,1.0,0.0,1.0),scDetail(a,m));}
fn scStationary(a:vec4f,m:MaterialGpu)->bool{return scDetail(a,m)&&a.x< -32000.0;}
fn scCoverage(r:CompactScatterRecord,a:vec4f,m:MaterialGpu,eye:vec3f,surface:vec4f)->vec4f{
if(!scStationary(a,m)){return vec4f(surface.xy,max(0.,surface.z),surface.w);}
let d=distance(r.posScale.xyz,eye);
let grass=a.x> -32766.5;
let outer=smoothstep(-select(.48,.69,grass)*a.w,-a.w,d);
let inner=select(0.,1.-smoothstep(.69*a.y,max(.001,a.y),d),grass&&a.y>0.);
return vec4f(surface.xy,-max(inner,outer),surface.w);}
fn scSeed(w:u32)->f32{return select(f32(w&65535u)*(1.0/65535.0),f32(w&255u)*(1.0/255.0),(w&0x80000000u)!=0u);}
fn scBend(w:u32)->f32{return select(f32((w>>16u)&32767u)*(1.0/32767.0),f32((w>>8u)&255u)*(1.0/255.0),(w&0x80000000u)!=0u);}
fn scWp(r:CompactScatterRecord,q:vec4f,localPos:vec3f,a:vec4f,m:MaterialGpu,f:FrameUniforms)->vec3f{
var p=localPos;var az=a.z;
if(scDetail(a,m)){
let endDistance=-a.w;
let d=distance(r.posScale.xyz,f.camPosTime.xyz);
if(scStationary(a,m)){p=select(p,vec3f(0.0),d>=endDistance);}else{p=mix(p,a.xyz,smoothstep(0.48*endDistance,endDistance,d));}
az=select(0.,a.z,scStationary(a,m)&&a.x> -32766.5);}
let sd=scSeed(r.packed.w);let bd=scBend(r.packed.w);return wSway(r.posScale.xyz+qRot(q,p*r.posScale.w),max(az,bd*clamp(p.y*0.25,0.0,1.0)),max(m.windFlags.x,0.14*bd),m.windFlags.y,sd,f);}`;

const boxArrs = (f) => `var sP=array<vec4f,3>(${f}.studioBox0Pos,${f}.studioBox1Pos,${f}.studioBox2Pos);var sC=array<vec4f,3>(${f}.studioBox0Col,${f}.studioBox1Col,${f}.studioBox2Col);`;
const STUDIO_BOX_CARDS = `${boxArrs('f')}for(var i=0u;i<3u;i++){let bd=safeNormalize(sP[i].xyz,vec3f(0.0,1.0,0.0));let pw=sP[i].w;if(pw<=0.001){continue;}let bx=normalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(bd.y)>0.94),bd));let by=cross(bd,bx);let ca=dot(d,bd);if(ca>0.05){let pr=d/ca-bd;let px=dot(pr,bx);let py=dot(pr,by);let hw=max(sC[i].w,0.08);let hh=hw*0.55;let re=smoothstep(0.06,-0.02,max(abs(px)-hw,abs(py)-hh));c+=sC[i].rgb*(pw*0.85*re*(1.0-0.25*clamp(length(vec2f(px/hw,py/hh)),0.0,1.0)));}}`;
const STUDIO_BG = `let y=clamp(d.y,-1.0,1.0);var c=mix(vec3f(0.045,0.052,0.068),vec3f(0.018,0.022,0.03),pow(max(y,0.0),0.55));c=mix(c,vec3f(0.014,0.016,0.021),smoothstep(0.04,-0.35,y))+vec3f(0.028,0.034,0.046)*pow(max(1.0-abs(y-0.06)*2.1,0.0),3.0);if((f.modeParams.w&(1u<<23u))!=0u){c=f.skyZenith.rgb;}`;
const LEAN_ATMO = `fn evalAtmo(d:vec3f,sd:vec3f,f:FrameUniforms)->vec3f{let ct=clamp(dot(d,sd),-1.0,1.0);let h=1.0-max(d.y,0.0);let h2=h*h;let h4=h2*h2;let su=ct*0.5+0.5;var sk=mix(f.skyZenith.rgb,f.skyHorizon.rgb,h2*h*(0.76+0.24*h))+f.sunColorAmb.rgb*(0.55*smoothstep(0.42,-0.05,clamp(sd.y,-0.2,1.0))*h4*h2*su*su*su+0.14*h4);let idn=inverseSqrt(max(1.6084-1.56*ct,0.008));sk+=f.sunColorAmb.rgb*((0.03116254*idn*idn*idn)*select(0.055,0.015,f.modeParams.x==3u)*max(f.sunDirPower.w*0.32,0.25));if(d.y<0.0){sk=mix(sk,f.groundFog.rgb*max(f.sunColorAmb.w,0.2),smoothstep(0.0,-0.35,d.y));}return max(sk,vec3f(0.0));}`;
const BRDF_CORE = `fn fSch(c:f32,F:vec3f)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F+(vec3f(1.0)-F)*(x2*x2*x);}
fn gSqrt(x:f32,a2:f32)->f32{return sqrt(x*x*(1.0-a2)+a2);}
fn dGgx(nh:f32,a:f32)->f32{let k=a/max(1.0-nh*nh+(nh*a)*(nh*a),1e-8);return k*k*INV_PI;}
fn vGgx(nv:f32,nl:f32,a:f32)->f32{let a2=a*a;return 0.5/max(nl*gSqrt(nv,a2)+nv*gSqrt(nl,a2),1e-5);}
fn envBrdfAB(r:f32,nv:f32)->vec2f{let a=r*r;let a2=a*a;let t=a/(nv+a);let x=1.0-nv;let x2=x*x;let E=clamp(1.0-(a2*(0.4*nv+0.2*a)+2.0*t*(1.0-t)*(0.1+a))/(1.0+0.5*a),0.05,1.0);let B=min((x2*x2*x+2.6*a*x2*x)/(1.0+80.0*a2+5.0*t*r),E);return vec2f(E-B,B);}
fn specE(F0:vec3f,ab:vec2f)->vec3f{return clamp((F0*ab.x+vec3f(ab.y))*(vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0)),vec3f(0.0),vec3f(1.0));}
fn boxL(L0:vec3f,R:vec3f,aw:f32)->vec3f{let c=dot(L0,R)*R-L0;return safeNormalize(L0+c*clamp(aw/max(length(c),1e-4),0.0,1.0),L0);}
fn boxSp(nh:f32,nv:f32,nl:f32,a:f32,fl:f32)->f32{return dGgx(nh,a)*(PI*a*a)*clamp(4.0*nv*nl*vGgx(nv,nl,a),0.0,1.0)*fl;}`;
const LEAN_V_COL = `struct VertexInCol{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)vCol:vec4f,@location(5)uv1:vec2f};`;

const SKY_NOISE_WGSL = `fn hdriUv(d:vec3f,rot:f32)->vec2f{let s=safeNormalize(d,vec3f(0.0,1.0,0.0));return vec2f(fract((atan2(s.z,s.x)+rot)*(1.0/TWO_PI)+0.5),acos(clamp(s.y,-1.0,1.0))*INV_PI);}
fn h13(a:vec3f)->f32{var q=fract(a*0.1031);q+=dot(q,q.zyx+31.32);return fract((q.x+q.y)*q.z);}
fn vn2(p:vec2f)->f32{let i=floor(p);let f=p-i;let u=f*f*(3.0-2.0*f);return mix(mix(h13(i.xyx),h13((i+vec2f(1.0,0.0)).xyx),u.x),mix(h13((i+vec2f(0.0,1.0)).xyx),h13((i+vec2f(1.0,1.0)).xyx),u.x),u.y);}
const R2=mat2x2f(0.8,-0.6,0.6,0.8);
fn fbm3c(a:vec2f)->f32{var p=a;var s=vn2(p)*0.54;p=R2*p*2.07+vec2f(13.7,9.2);s+=vn2(p)*0.29;p=R2*p*2.11+vec2f(7.3,19.1);return s+vn2(p)*0.17;}
fn evalStudio(d:vec3f,f:FrameUniforms,cards:bool)->vec3f{${STUDIO_BG}if(G4_BOXES&&cards){${STUDIO_BOX_CARDS}}return c;}
${LEAN_ATMO}
fn evalAtmosphereBase(d:vec3f,f:FrameUniforms)->vec3f{return evalAtmo(d,safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7)),f);}
fn evalSkyRadiance(di:vec3f,f:FrameUniforms,cl:bool)->vec3f{let d=safeNormalize(di,vec3f(0.0,1.0,0.0));if(${IN_STUDIO}){return evalStudio(d,f,cl);}let sd=safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7));var c=evalAtmo(d,sd,f);let ct=clamp(dot(d,sd),-1.0,1.0);
if(cl){if(f.modeParams.x==3u){if(d.y>0.01){let h=h13(floor(d*260.0));if(h>0.9965){c+=mix(vec3f(0.75,0.85,1.0),vec3f(1.0,0.92,0.8),fract(h*97.0))*(pow((h-0.9965)/0.0035,2.0)*2.6*(0.65+0.35*sin(f.camPosTime.w*2.5+h*400.0))*smoothstep(0.02,0.22,d.y));}}c+=vec3f(0.78,0.86,1.0)*(smoothstep(0.9991,0.99965,ct)*4.5+pow(max(ct,0.0),48.0)*0.28);}
else{c+=f.sunColorAmb.rgb*(smoothstep(0.99935,0.99982,ct)*28.0+pow(max(ct,0.0),220.0)*2.2)*max(f.sunDirPower.w*0.35,0.4);}
let cv=f.skyZenith.w;if(G4_CLOUDS&&cv>0.01&&d.y>0.015){let uv=d.xz/(d.y+0.13)*0.44+f.waterWind.zw*(f.camPosTime.w*0.014*max(f.waterWind.y*0.12,0.25));let bn=fbm3c(uv);let th=mix(0.66,0.34,cv);let dn=smoothstep(th,th+0.28,bn*0.78+vn2(uv*4.2+vec2f(bn*1.1,-bn*0.8))*0.22);
if(dn>0.005){let uL=uv+sd.xz*0.14;let lt=exp(-smoothstep(th,th+0.32,vn2(uL)*0.62+vn2(uL*2.15+vec2f(9.1,4.7))*0.38)*2.4);let st=smoothstep(0.55,0.88,cv);let bC=mix(mix(f.skyZenith.rgb*0.55,f.skyHorizon.rgb*0.72,0.5),vec3f(0.09,0.115,0.145),st*0.65);let tC=f.sunColorAmb.rgb*(max(f.sunDirPower.w*0.34,0.16)*(0.3+0.95*lt+pow(max(ct,0.0),6.0)*1.45*(1.0-dn*0.42)));c=mix(c,mix(bC*(0.42+0.58*lt),bC*0.55+tC,mix(0.65,0.32,st)+0.35*lt),dn*smoothstep(0.015,0.19,d.y)*mix(0.86,0.94,st));}}}return c;}`;

// Minimal WGSL headers for cold-compile speed (P-16a): shadow shader avoids BRDF/sky/AgX; sky shader avoids BRDF/skinning/sway!
const cat = (...a) => a.join('\n');
export const SHD_OPAQUE_COMMON_WGSL = /* @__PURE__ */ cat(MESH_STRUCTS, MESH_SWAY_WGSL);
export const SHD_COMMON_WGSL = /* @__PURE__ */ cat(BASE_STRUCTS, MESH_SWAY_WGSL);
export const SKY_COMMON_WGSL = /* @__PURE__ */ cat(TRAIT_OVERRIDES, BASE_STRUCTS, SKY_NOISE_WGSL, AGX_WGSL);

// Pre-strip dead WGSL before createShaderModule for minimal direct-to-swapchain scenes (P-16a cold compile + P-10/P-01/P-12 direct GPU!).
export const LEAN_DIRECT_FORBIDDEN = /* @__PURE__ */ (traitBits({ HDRI: 1, CLOUDS: 1, FOG: 1, LAMPS: 1, MANY_LAMPS: 1, LAMP_SHADOWS: 1, VIEWS: 1, ANISO: 1, COAT: 1, PICTURES: 1, TRIPLANAR: 1, KHR_EXT: 1, DDGI: 1, CLIP: 1, LIGHTMAP: 1, LIGHT_EXT: 1 }) | AREA_LIGHTS_BIT | LOCAL_PROBES_BIT);
export const LEAN_SKY_FORBIDDEN = /* @__PURE__ */ traitBits({ HDRI: 1, CLOUDS: 1, VIEWS: 1 });

export function buildLeanShadowOpaqueWgsl() {
  return `${MESH_STRUCTS}\n${G0_FM}@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@vertex fn vs_shadow_mesh(@location(0)pos:vec3f,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{let n=instances[ii];if((n.ids.z&1u)==0u){return vec4f(2.0,2.0,2.0,1.0);}let q=vec4f(pos,1.0);let wp=vec4f(dot(n.m0,q),dot(n.m1,q),dot(n.m2,q),1.0);if(u_cascade.x==0u){return u_frame.shadowViewProj0*wp;}if(u_cascade.x==1u){return u_frame.shadowViewProj1*wp;}if(u_cascade.x==2u){return u_frame.shadowViewProj2*wp;}return u_frame.shadowViewProj3*wp;}`;
}

export function buildLeanSkyDirectWgsl(traits, agxOnly = false) {
  const hasStudio = Boolean(traits & traitBits({ STUDIO: 1 }));
  const hasSky = Boolean(traits & traitBits({ SKY: 1 })) || !hasStudio;
  const hasBoxes = hasStudio && Boolean(traits & traitBits({ BOXES: 1 }));
  const tmLib = agxOnly ? agxOnlyWgsl() : AGX_WGSL;
  const studioFn = hasStudio ? `fn evalStudio(d:vec3f,f:FrameUniforms)->vec3f{${STUDIO_BG}${hasBoxes ? STUDIO_BOX_CARDS : ''}return c;}` : '';
  const atmoFn = hasSky ? LEAN_ATMO : '';
  const skyEval = 'let sd=safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ct=clamp(dot(dir,sd),-1.0,1.0);sc=evalAtmo(dir,sd,f)+f.sunColorAmb.rgb*(smoothstep(0.99935,0.99982,ct)*28.0+pow(max(ct,0.0),220.0)*2.2)*max(f.sunDirPower.w*0.35,0.4);';
  const evalSky = hasStudio && !hasSky ? 'sc=evalStudio(dir,f);'
    : hasSky && !hasStudio ? skyEval
    : `if(f.modeParams.x==5u){sc=evalStudio(dir,f);}else{${skyEval}}`;
  const skyStructs = SKY_STRUCTS.replace(/,shadowParams:.*?\};/, '};');
  return `${skyStructs}\n${tmLib}\n${G0_F}\n${studioFn}${atmoFn}
struct SkyO{@builtin(position)clip:vec4f,@location(0)ndc:vec2f};
@vertex fn vs_sky(@builtin(vertex_index)vi:u32)->SkyO{let p=vec2f(f32((vi<<1u)&2u),f32(vi&2u))*2.0-1.0;return SkyO(vec4f(p,0.0,1.0),p);}
@fragment fn fs_sky_direct(i:SkyO)->@location(0)vec4f{let f=u_frame;var sc=vec3f(0.0);if((f.modeParams.w&(1u<<23u))!=0u){sc=select(f.studioBox2Col.rgb,f.skyZenith.rgb,f.modeParams.x==5u);}else{let dir=safeNormalize(f.camFwdFov.xyz+i.ndc.x*f.camRightNear.xyz+i.ndc.y*f.camUpFar.xyz,vec3f(0.0,1.0,0.0));${evalSky}}return vec4f(directTm(sc,i.clip.xy,f.viewport.zw,f.renderParams.x,f.renderParams.w,(f.modeParams.w>>24u)&3u),1.0);}`;
}

const DTM_OUT = (expr) => `return vec4f(directTm(max(${expr},vec3f(0.0)),i.clip.xy,u_frame.viewport.zw,u_frame.renderParams.x,u_frame.renderParams.w,(u_frame.modeParams.w>>24u)&3u),1.0);`;
// Signed split and reach encode a radial detail cascade over a world-fixed
// projection. The static map uses a fixed filter in light space so its
// penumbra cannot crawl with the screen-space contact shadow sequence.
const fixedSunWgsl = (lean, allowExtra = !lean) => {
  const dxy = lean ? '' : 'dx,dy,';
  const fs0 = lean ? '2.1' : '2.4';
  const fs1 = lean ? '2.3' : '2.6';
  const extraTail = allowExtra ? `
let sd1=u_frame.shadowExtra.x;
if(sd1>0.&&sd1<1e8){
let cw1=1.-smoothstep(sd1-max(u_frame.shadowExtra.y,.01),sd1,vd);
var c1=vec2f(1.,0.);
if(cw1>.001){c1=sPcf(wp,N,fc,${dxy}u_frame.shadowViewProj1,1,u_frame.shadowCascade.y,u_frame.shadowCascade.z,${fs1});}
let w1=c1.y*cw1;
if(w1>=.999){return mix(1.,mix(c1.x,c0.x,w0),st);}
let sd2=u_frame.shadowExtra.z;
var farV=1.;
if(sd2<=0.||sd2>=1e8){
let c2=sPcf(wp,N,fc,${dxy}u_frame.shadowViewProj2,2,u_frame.shadowBiasExtra.x,u_frame.shadowBiasExtra.y,${fs1});
farV=mix(1.,c2.x,c2.y);
}else{
let cw2=1.-smoothstep(sd2-max(u_frame.shadowExtra.w,.01),sd2,vd);
var c2=vec2f(1.,0.);
if(cw2>.001){c2=sPcf(wp,N,fc,${dxy}u_frame.shadowViewProj2,2,u_frame.shadowBiasExtra.x,u_frame.shadowBiasExtra.y,${fs1});}
let w2=c2.y*cw2;
farV=c2.x;
if(w2<.999){let c3=sPcf(wp,N,fc,${dxy}u_frame.shadowViewProj3,3,u_frame.shadowBiasExtra.z,u_frame.shadowBiasExtra.w,${fs1});farV=mix(mix(1.,c3.x,c3.y),c2.x,w2);}
}
return mix(1.,mix(mix(farV,c1.x,w1),c0.x,w0),st);
}` : '';
  return `
fn landscapeVis(wp:vec3f,N:vec3f,soft:bool)->f32{
let texel=1./max(256.,u_frame.shadowParams.x);
let p=u_frame.shadowViewProj1*vec4f(wp-N*(u_frame.shadowCascade.x*texel*.56),1.);
let uv=p.xy*vec2f(.5,-.5)+.5;
let edge=1.-smoothstep(.84,.992,max(abs(p.x),abs(p.y)));
if(edge<=0.||p.z<=0.||p.z>=1.){return 1.;}
let rd=max(0.,p.z-.82*texel);
if(!soft){return mix(1.,textureSampleCompareLevel(shadowMap,shadowSampler,uv,1,rd),edge);}
let o=vec2f(.64,.34)*texel;
let q=vec2f(-o.y,o.x);
let a=textureSampleCompareLevel(shadowMap,shadowSampler,uv+o,1,rd)+textureSampleCompareLevel(shadowMap,shadowSampler,uv-o,1,rd);
let b=textureSampleCompareLevel(shadowMap,shadowSampler,uv+q,1,rd)+textureSampleCompareLevel(shadowMap,shadowSampler,uv-q,1,rd);
return mix(1.,.25*(a+b),edge);
}
fn evSh(wp:vec3f,N:vec3f,fc:vec2f${lean ? '' : ',dx:vec3f,dy:vec3f'})->f32{
var st=u_frame.shadowParams.w;
let sd=u_frame.shadowCascade.x;
let reach=-u_frame.shadowCascade.w;
let vd=dot(wp-u_frame.camPosTime.xyz,u_frame.camFwdFov.xyz);
var cw=1.;
if(reach>0.){
let off=wp.xz-u_frame.shadowCascade.yz;
let radial=1.-smoothstep(.483*reach*reach,reach*reach,dot(off,off));
if(sd<0.){cw=radial;}else{st*=radial;}
}else if(sd<1e8){
cw=1.-smoothstep(sd-max(u_frame.shadowCascade.w,.01),sd,vd);
}
if(${lean ? '' : '!G4_SHADOW||'}st<=.001){return 1.;}
var c0=vec2f(1.,0.);
if(cw>.001){c0=sPcf(wp,N,fc,${dxy}u_frame.shadowViewProj0,0,u_frame.shadowParams.y,u_frame.shadowParams.z,${fs0});}
if(sd>=1e8){return mix(1.,mix(1.,c0.x,c0.y),st);}
let w0=c0.y*cw;
if(w0>=.999){return mix(1.,c0.x,st);}
if(sd<0.){return mix(1.,mix(landscapeVis(wp,N,true),c0.x,w0),st);}${extraTail}
let c1=sPcf(wp,N,fc,${dxy}u_frame.shadowViewProj1,1,u_frame.shadowCascade.y,u_frame.shadowCascade.z,${fs1});
return mix(1.,mix(mix(1.,c1.x,c1.y),c0.x,w0),st);
}`;
};
export function buildLeanDirectPbrWgsl(traits, isScatter = false, opts = {}) {
  const hasShadow = Boolean(traits & traitBits({ SHADOW: 1 }));
  const hasFixedSun = Boolean(opts.fixedSun ?? (traits & FIXED_SUN_BIT));
  const hasMultiCascade = Boolean(opts.multiCascade ?? (traits & MULTI_CASCADE_BIT));
  const hasStudio = Boolean(traits & traitBits({ STUDIO: 1 }));
  const hasSky = Boolean(traits & traitBits({ SKY: 1 })) || !hasStudio;
  const hasBoxes = hasStudio && Boolean(traits & traitBits({ BOXES: 1 }));
  const hasSss = Boolean(traits & traitBits({ SSS: 1 }));
  const simpleMat = Boolean(opts.simpleMat) && !isScatter;
  const agxOnly = Boolean(opts.agxOnly);
  const tmLib = agxOnly ? agxOnlyWgsl() : AGX_WGSL;
  const shBind = hasShadow ? `@group(0)@binding(6)var shadowMap:texture_depth_2d_array;@group(0)@binding(7)var shadowSampler:sampler_comparison;` : '';
  const shFn = hasShadow ? `const VOGEL4=array<vec2f,4>(vec2f(0.3536,0.0),vec2f(-0.4515,0.4137),vec2f(0.0691,-0.7875),vec2f(0.5691,0.7423));
const ROT4=array<vec2f,4>(vec2f(1.0,0.0),vec2f(0.3827,0.9239),vec2f(-0.7071,0.7071),vec2f(-0.9239,-0.3827));
fn sPcf(wp:vec3f,N:vec3f,fc:vec2f,sv:mat4x4f,ly:i32,nb:f32,db:f32,fs:f32)->vec2f{let nl=clamp(dot(N,u_frame.sunDirPower.xyz),0.0,1.0);let sc=sv*vec4f(wp+N*(nb*(1.0+1.5*(1.0-nl))),1.0);let sp=sc.xyz/max(sc.w,1e-6);let su=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);let mg=min(min(su.x,1.0-su.x),min(su.y,1.0-su.y));if(mg<=0.004||sp.z<=0.0||sp.z>=1.0){return vec2f(1.0,0.0);}let rd=clamp(sp.z-db*(1.0+1.2*(1.0-nl)),0.0,1.0);let rt=${hasFixedSun ? 'select(ROT4[(u32(fc.x)&1u)|((u32(fc.y)&1u)<<1u)],ROT4[0],u_frame.shadowCascade.x<0.)' : 'ROT4[(u32(fc.x)&1u)|((u32(fc.y)&1u)<<1u)]'};let fr=fs/max(u_frame.shadowParams.x,256.0);let ca=rt.x*fr;let sa=rt.y*fr;var vs=0.0;for(var i=0u;i<4u;i++){let o=VOGEL4[i];vs+=textureSampleCompareLevel(shadowMap,shadowSampler,clamp(su+vec2f(o.x*ca-o.y*sa,o.x*sa+o.y*ca),vec2f(0.001),vec2f(0.999)),ly,rd);}return vec2f(vs*0.25,smoothstep(0.004,0.08,mg));}
${hasFixedSun || hasMultiCascade ? fixedSunWgsl(true, hasMultiCascade) : 'fn evSh(wp:vec3f,N:vec3f,fc:vec2f)->f32{let st=u_frame.shadowParams.w;if(st<=0.001){return 1.0;}let sd=u_frame.shadowCascade.x;let cw=select(1.0-smoothstep(sd-max(u_frame.shadowCascade.w,0.01),sd,dot(wp-u_frame.camPosTime.xyz,u_frame.camFwdFov.xyz)),1.0,sd>=1e8);var c0=vec2f(1.0,0.0);if(cw>0.001){c0=sPcf(wp,N,fc,u_frame.shadowViewProj0,0,u_frame.shadowParams.y,u_frame.shadowParams.z,2.1);}if(sd>=1e8){return mix(1.0,mix(1.0,c0.x,c0.y),st);}let w0=c0.y*cw;if(w0>=0.999){return mix(1.0,c0.x,st);}let c1=sPcf(wp,N,fc,u_frame.shadowViewProj1,1,u_frame.shadowCascade.y,u_frame.shadowCascade.z,2.3);return mix(1.0,mix(mix(1.0,c1.x,c1.y),c0.x,w0),st);}'}` : '';
  const atmoFn = hasSky ? LEAN_ATMO : '';
  const studioFn = hasStudio ? `fn evalStudio(d:vec3f,f:FrameUniforms,cards:bool)->vec3f{${STUDIO_BG}${hasBoxes ? `if(cards){${STUDIO_BOX_CARDS}}` : ''}return c;}` : '';
  const boxesFn = hasBoxes ? `fn evalBoxes(N:vec3f,V:vec3f,al:vec3f,rg:f32,mt:f32,F0:vec3f)->vec3f{${boxArrs('u_frame')}let R=reflect(-V,N);var sm=vec3f(0.0);let nv=max(dot(N,V),1e-4);let a0=max(rg*rg,0.0025);for(var i=0u;i<3u;i++){let L0=safeNormalize(sP[i].xyz,vec3f(0.0,1.0,0.0));let pw=sP[i].w;if(pw<=0.001){continue;}let aw=clamp(sC[i].w,0.06,0.85);let Lr=boxL(L0,R,aw);let sw=aw*0.45;let sw2=sw*sw;let a1=min(sqrt(a0*a0+sw2),1.0);let df=(1.0-mt)*al*INV_PI*(0.18+0.82*max(dot(N,L0),0.0));let nlr=max(dot(N,Lr),0.0);var sp=vec3f(0.0);if(nlr>0.0){let H=safeNormalize(V+Lr,N);sp=fSch(max(dot(V,H),0.0),F0)*boxSp(max(dot(N,H),0.0),nv,nlr,a1,sw2/max(a1*a1,1e-5));}sm+=(df+sp)*sC[i].rgb*pw;}return sm;}` : '';
  const studioCheck = hasStudio && !hasSky ? 'true' : (hasSky && !hasStudio ? 'false' : 'u_frame.modeParams.x==5u');
  const skyEnvAssign = `let skyH=1.0-max(N.y*0.7+0.3,0.08);let skyH2=skyH*skyH;let su=mix(u_frame.skyZenith.rgb,u_frame.skyHorizon.rgb,skyH2*skyH*(0.76+0.24*skyH))+u_frame.sunColorAmb.rgb*(0.14*skyH2*skyH2+0.025*max(dot(N,sd)*0.5+0.5,0.0)*max(u_frame.sunDirPower.w*0.32,0.25));di=mix(u_frame.groundFog.rgb*(0.28+0.35*max(sd.y,0.05)),mix(u_frame.skyHorizon.rgb*0.72,su,0.55),smoothstep(-0.35,0.85,N.y));spEnv=mix(u_frame.skyHorizon.rgb*0.72,su,clamp(R.y*0.5+0.45,0.0,1.0));if(rg<0.55||mt>0.1){spEnv=mix(evalAtmo(R,sd,u_frame),spEnv,clamp(rg*rg*1.15,0.0,1.0));}`;
  const diCode = hasStudio && !hasSky
    ? `var di=mix(vec3f(0.07,0.08,0.1),vec3f(0.28,0.3,0.34),clamp(N.y*0.5+0.5,0.0,1.0));var spEnv=vec3f(0.16,0.18,0.22);if(rg<0.72){spEnv=mix(evalStudio(R,u_frame,rg<0.36),spEnv,clamp(rg*rg*1.15,0.0,1.0));}`
    : hasSky && !hasStudio
      ? `var di=vec3f(0.0);var spEnv=vec3f(0.0);${skyEnvAssign}`
      : `let inSt=${studioCheck};var di=vec3f(0.0);var spEnv=vec3f(0.16,0.18,0.22);if(inSt){di=mix(vec3f(0.07,0.08,0.1),vec3f(0.28,0.3,0.34),clamp(N.y*0.5+0.5,0.0,1.0));if(rg<0.72){spEnv=mix(evalStudio(R,u_frame,rg<0.36),spEnv,clamp(rg*rg*1.15,0.0,1.0));}}else{${skyEnvAssign}}`;
  const leanStructs = hasMultiCascade ? MESH_STRUCTS.replace(/,hazeParams0:.*?\};/, '};') : MESH_STRUCTS.replace(/,ssaoParams:.*?\};/, '};');
  const hdrStructs = isScatter ? `${leanStructs}\n${MESH_SWAY_WGSL}\n${SCATTER_WGSL}`
    : simpleMat ? `${leanStructs}\n${XFORM_BASE}` : `${leanStructs}\n${MESH_SWAY_WGSL}`;
  const g1Bind = isScatter
    ? `@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;@group(1)@binding(1)var<storage,read>visibleIndices:array<u32>;`
    : `@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;`;
  const pre = `${hdrStructs}\n${tmLib}\n${G0_FM}${shBind}${g1Bind}\n${BRDF_CORE}\n${atmoFn}${studioFn}${boxesFn}${shFn}\n${LEAN_V_COL}`;
  if (simpleMat) {
    return `${pre}
struct LeanOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)@interpolate(flat)materialId:u32,@location(3)@interpolate(flat)instSeed:f32,@location(4)vCol:vec4f};
@vertex fn vs_pbr_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->LeanOut{let n=instances[ii];if((n.ids.z&1u)==0u){return LeanOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),0u,0.0,v.vCol);}let wp=xPos(n,v.position);return LeanOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),n.ids.y,select(-2.0,0.0,(n.ids.z&4u)!=0u),v.vCol);}
@fragment fn fs_pbr_direct(i:LeanOut)->@location(0)vec4f{
let m=materials[i.materialId];let N=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let dnx=dpdx(N);let dny=dpdy(N);let gAa=min(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.18);
let al=m.baseColorRough.rgb*i.vCol.rgb;let mt=clamp(m.metalClearcoat.x,0.0,1.0);let r0=clamp(m.baseColorRough.w,0.03,0.98);let rg=sqrt(clamp(r0*r0+gAa,0.0009,0.9604));
let F0=mix(vec3f(0.04),al,mt);let V=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let nv=max(dot(N,V),1e-4);let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let nl=max(dot(N,sd),0.0);var sh=1.0;${hasShadow ? `if(i.instSeed>=-0.0005&&nl>0.0){sh=evSh(i.worldPos,N,i.clip.xy);}` : ''}
let ab=envBrdfAB(rg,nv);let ms=vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0);
var dirRd=vec3f(0.0);if(nl>0.0){let H=safeNormalize(V+sd,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);let F=fSch(vh,F0);let a=max(rg*rg,0.0025);let dK=(1.0-mt)*al*INV_PI*(vec3f(1.0)-specE(F0,ab))/max(vec3f(1.0)-specE(F0,vec2f(0.95-0.55*rg*rg,0.04*(1.0-rg))),vec3f(0.001));dirRd=((vec3f(1.0)-specE(F0,envBrdfAB(rg,nl)))*dK+F*(dGgx(nh,a)*vGgx(nv,nl,a))*ms)*(nl*u_frame.sunDirPower.w*sh)*u_frame.sunColorAmb.rgb;}
${hasBoxes ? `if(${studioCheck}){dirRd+=evalBoxes(N,V,al,rg,mt,F0);}` : ''}
let ap=max(u_frame.sunColorAmb.w,0.05);let R=reflect(-V,N);${diCode}
let FssEss=(F0*ab.x+vec3f(ab.y))*ms;let indRd=(max(vec3f(1.0)-FssEss,vec3f(0.0))*(1.0-mt)*al*di+spEnv*FssEss)*ap;
${DTM_OUT('dirRd+indRd')}}`;
  }
  const vsFn = isScatter
    ? `fn scTint(w:u32)->vec3f{if((w&0x80000000u)==0u){return vec3f(1.0);}let c=vec3f(f32((w>>26u)&31u),f32((w>>21u)&31u),f32((w>>16u)&31u))*(1.0/31.0);return select(pow((c+vec3f(0.055))/1.055,vec3f(2.4)),c*(1.0/12.92),c<=vec3f(0.04045));}
@vertex fn vs_pbr_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->LeanOut{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];let wp=scWp(r,q,v.position,v.attr,m,u_frame);let hasT=(r.packed.w&0x80000000u)!=0u;return LeanOut(u_frame.viewProj*vec4f(wp,1.0),wp,safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0)),scSurface(v.attr,m),mid,select(max(scSeed(r.packed.w),0.01),0.0,hasT),vec4f(v.vCol.rgb*scTint(r.packed.w),v.vCol.a));}`
    : `@vertex fn vs_pbr_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->LeanOut{let n=instances[ii];if((n.ids.z&1u)==0u){return LeanOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.attr,0u,0.0,v.vCol);}let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);return LeanOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.attr,n.ids.y,select(-2.0,0.0,(n.ids.z&4u)!=0u),v.vCol);}`;
  const seedTint = isScatter ? `let sdAbs=abs(i.instSeed);if(sdAbs>0.001&&sdAbs<1.5){al*=mix(vec3f(0.86,0.92,0.84),vec3f(1.12,1.06,0.94),sdAbs);}` : '';
  const sssTerm = hasSss ? `let ss=m.absorptionSss.w;if(ss>0.005){dirRd+=al*(ss*(max((dot(N,sd)+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-sd),0.0),3.0)*0.65)*INV_PI*(1.0-mt))*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh));}` : '';
  return `${pre}
struct LeanOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)attr:vec4f,@location(3)@interpolate(flat)materialId:u32,@location(4)@interpolate(flat)instSeed:f32,@location(5)vCol:vec4f};
${vsFn}
@fragment fn fs_pbr_direct(i:LeanOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{
let m=materials[i.materialId];let xF=u32(round(max(m.windFlags.z,0.0)));let mf=u32(round(max(m.windFlags.w,0.0)));
let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let N=select(Ng0,-Ng0,!ff&&(xF&1u)!=0u);let dnx=dpdx(N);let dny=dpdy(N);let gAa=select(min(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.18),0.0,(xF&16u)!=0u);
let useBvl=(xF&4u)!=0u;var al=m.baseColorRough.rgb*select(i.vCol.rgb,vec3f(1.0),useBvl);var rg=clamp(m.baseColorRough.w,0.03,0.98);let mt=clamp(m.metalClearcoat.x,0.0,1.0);${seedTint}
let baked=(xF&8388608u)!=0u&&i.attr.w< -0.5;let cv=select(clamp(i.attr.y,0.05,1.0),1.0,baked);let ew=select(clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x,0.0,baked);if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}
let ao=clamp(mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));
var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if(useBvl){em+=al*(1.0-mt)*i.vCol.rgb*INV_PI;}
if((mf&4u)!=0u){return vec4f(directTm(max(al+em,vec3f(0.0)),i.clip.xy,u_frame.viewport.zw,1.0,0.0,(u_frame.modeParams.w>>24u)&3u),1.0);}
rg=sqrt(clamp(rg*rg+gAa,0.0009,0.9604));
let ior=max(m.metalClearcoat.w,1.0);let iF=(ior-1.0)/(ior+1.0);let F0=mix(vec3f(iF*iF),al,mt);let shn=f32((xF>>8u)&255u)*(1.0/255.0);
let V=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let nv=max(dot(N,V),1e-4);let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let nl=max(dot(N,sd),0.0);var sh=1.0;${hasShadow ? `if(i.instSeed>=-0.0005&&(nl>0.0${hasSss ? '||m.absorptionSss.w>0.005' : ''})){sh=evSh(i.worldPos,N,i.clip.xy);}` : ''}if(ao<0.999){sh*=mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-nl));}
let ab=envBrdfAB(rg,nv);let ms=vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0);
var dirRd=vec3f(0.0);if(nl>0.0){let H=safeNormalize(V+sd,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);let F=fSch(vh,F0);let a=max(rg*rg,0.0025);let dK=(1.0-mt)*al*INV_PI*(vec3f(1.0)-specE(F0,ab))/max(vec3f(1.0)-specE(F0,vec2f(0.95-0.55*rg*rg,0.04*(1.0-rg))),vec3f(0.001));var ly=((vec3f(1.0)-specE(F0,envBrdfAB(rg,nl)))*dK+F*(dGgx(nh,a)*vGgx(nv,nl,a))*ms)*nl;if(shn>0.005){let shF=pow(clamp(1.0-nh,0.0,1.0),3.0)*shn;ly=ly*(1.0-shF*0.35)+vec3f(shF*0.42*nl*INV_PI);}dirRd=ly*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh));}${sssTerm}
${hasBoxes ? `if(${studioCheck}){dirRd+=evalBoxes(N,V,al,rg,mt,F0);}` : ''}
let ap=max(u_frame.sunColorAmb.w,0.05);let R=reflect(-V,N);${diCode}
if(baked){let sv=clamp(-i.attr.w-1.0,0.0,1.0);let rm=max(i.attr.xyz,vec3f(0.0))*(INV_PI/ap);di=di*sv+rm;spEnv=spEnv*sv+rm;}
var so=1.0;if(ao<0.999){so=clamp(pow(nv+ao,exp2(-16.0*rg-1.0))-1.0+ao,0.05,1.0);}
let FssEss=(F0*ab.x+vec3f(ab.y))*ms;let indRd=max(vec3f(1.0)-FssEss,vec3f(0.0))*(1.0-mt)*al*di*(ap*ao)+spEnv*FssEss*(ap*so);
${DTM_OUT('dirRd+indRd+em')}}`;
}

const COMMON_CORE_WGSL = `${TRAIT_OVERRIDES}
${BASE_STRUCTS}
fn rzLin(d:f32,n:f32,fa:f32)->f32{return(fa*n)/max(n+d*(fa-n),1e-6);}
fn recN(xy:vec2f)->vec3f{let n=xy*2.0-1.0;return vec3f(n,sqrt(max(1.0-dot(n,n),0.0025)));}
fn pidC(id:u32)->vec3f{if(id==0u){return vec3f(0.04,0.05,0.07);}let s=(id*2654435761u+17u)*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;let h=(w>>22u)^w;return 0.18+0.82*vec3f(f32(h&255u),f32((h>>8u)&255u),f32((h>>16u)&255u))/255.0;}
fn evalAov(a:u32,al:vec3f,N:vec3f,rg:f32,cv:f32,ao:f32,cz:f32,pid:u32,f:FrameUniforms)->vec4f{
var c=pidC(pid);if(a==1u){c=al;}else if(a==2u){c=N*0.5+0.5;}else if(a==3u){c=vec3f(rg);}
else if(a==4u){c=mix(mix(vec3f(0.18,0.2,0.24),vec3f(1.0,0.62,0.14),clamp(cv*2.2,0.0,1.0)),vec3f(0.12,0.48,0.95),clamp(-cv*2.2,0.0,1.0));}
else if(a==5u){c=vec3f(ao);}else if(a==6u){c=vec3f(clamp(1.0-log2(1.0+rzLin(cz,f.camRightNear.w,f.camUpFar.w)*0.18)*0.14,0.0,1.0));}else if(a==10u){c=vec3f(0.5,0.5,0.0);}return vec4f(c,1.0);}
${SKY_NOISE_WGSL}
fn skyMirror(R:vec3f,rg:f32,blur:f32,f:FrameUniforms)->vec3f{var dim=vec3f(0.16,0.18,0.22);if(!${IN_STUDIO}){dim=evalAtmosphereBase(vec3f(R.x*0.4,max(R.y*0.4+0.25,0.05),R.z*0.4),f);}
if(rg>=0.72){return dim;}let crisp=select(evalAtmosphereBase(R,f),evalStudio(R,f,rg<0.36),${IN_STUDIO});return mix(crisp,dim,blur);}
fn applyAerialFog(c:vec3f,wp:vec3f,f:FrameUniforms)->vec3f{if(!G4_FOG||f.modeParams.x==5u||f.skyHorizon.w<=1e-5){return c;}let tf=wp-f.camPosTime.xyz;let ds=length(tf);let rd=tf/max(ds,1e-4);var dsE=ds;if(f.hazeParams0.x>0.0){let cf=safeNormalize(f.camFwdFov.xyz,rd);dsE=max(ds-f.hazeParams0.x/max(dot(rd,cf),0.15),0.0);if(dsE<=1e-4){return c;}}let hf=exp(-max(wp.y-f.waterWind.x,0.0)*max(f.groundFog.w,0.002));return mix(c,evalSkyRadiance(vec3f(rd.x,max(rd.y,0.005),rd.z),f,false),clamp(1.0-exp(-dsE*f.skyHorizon.w*(0.35+0.65*hf)),0.0,0.96));}
${BRDF_CORE}
fn evalSens(opd:f32,sh:vec3f)->vec3f{let ph=TWO_PI*opd*1e-9;let p2=ph*ph;var x=vec3f(0.84667,1.00022,1.0011)*cos(vec3f(1.681e6,1.795e6,2.208e6)*ph+sh)*exp(-p2*vec3f(4.328e9,9.305e9,6.612e9));x.x+=0.15386*cos(2.24e6*ph+sh.x)*exp(-4.528e9*p2);return mat3x3f(3.2405,-0.9693,0.0556,-1.5371,1.876,-0.204,-0.4985,0.0416,1.0572)*x;}
fn evalIrid(n1:f32,n2:f32,c1:f32,th:f32,f0:vec3f)->vec3f{let o=vec3f(1.0);let z=vec3f(0.0);let i2=mix(n1,n2,smoothstep(0.0,0.03,th));let c2s=1.0-(n1/i2)*(n1/i2)*(1.0-c1*c1);if(c2s<0.0){return o;}let c2=sqrt(c2s);let r0=(i2-n1)/(i2+n1);let r12=fSch(c1,vec3f(r0*r0)).x;let t1=1.0-r12;let sf=sqrt(clamp(f0,z,vec3f(0.9999)));let bI=(o+sf)/max(o-sf,vec3f(1e-4));let v2=vec3f(i2);let r1=(bI-v2)/(bI+v2);let r23=fSch(c2,r1*r1);let ph=vec3f(PI-select(0.0,PI,i2<n1))+select(z,vec3f(PI),bI<v2);let op=2.0*i2*th*c2;let r3=clamp(r12*r23,vec3f(1e-5),vec3f(0.9999));let q=sqrt(r3);let rS=t1*t1*r23/(o-r3);let cm=(rS-vec3f(t1))*q;return max(vec3f(r12)+rS+cm*2.0*evalSens(op,ph)+cm*q*2.0*evalSens(2.0*op,2.0*ph),z);}
fn dCh(r:f32,nh:f32)->f32{let a=max(r*r,0.0049);let ir=1.0/a;return(2.0+ir)*pow(max(1.0-nh*nh,0.0078125),ir*0.5)/TWO_PI;}
fn vSh(nv:f32,nl:f32)->f32{return 1.0/max(4.0*(nl+nv-nl*nv),1e-4);}
fn eSh(x:f32,r:f32)->f32{return clamp(0.157*r+(0.92-0.5*r)*pow(1.0-clamp(x,0.0,1.0),2.5+2.5*(1.0-r)),0.0,1.0);}
fn dAn(th:f32,bh:f32,nh:f32,ax:f32,ay:f32)->f32{let a2=ax*ay;let v=vec3f(ay*th,ax*bh,a2*nh);let w2=a2/max(dot(v,v),1e-7);return a2*w2*w2*INV_PI;}
fn vAn(tv:f32,bv:f32,nv:f32,tl:f32,bl:f32,nl:f32,ax:f32,ay:f32)->f32{return 0.5/max(nl*length(vec3f(ax*tv,ay*bv,nv))+nv*length(vec3f(ax*tl,ay*bl,nl)),1e-5);}
${AGX_WGSL}`;
/** Standalone zero-binding WGSL PBR lighting helpers (`PI`, `INV_PI`, `TWO_PI`, `safeNormalize`, `fSch`, `gSqrt`, `dGgx`, `vGgx`, `envBrdfAB`, `specE`, `boxL`, `boxSp`) with no `u_frame` dependency. */
export const LIGHTING_HELPERS_WGSL = /* @__PURE__ */ cat(LIGHTING_CONSTS, SAFE_NORM_FN, BRDF_CORE);
export const COMMON_WGSL = /* @__PURE__ */ cat(COMMON_CORE_WGSL, MESH_SWAY_WGSL);

/**
 * Per-slot texture transforms (slots 0..5), wrapping, UV set bits, sheen, iridescence & specular (stride 16 vec4f in `matExt`).
 */
export const MAT_UV_WGSL = `fn uvMask(mid:u32)->u32{let b=mid*16u;if(b+15u>=arrayLength(&matExt)){return 0u;}return u32(round(matExt[b+1u].w));}
fn slotPick(uv:vec2f,uv1:vec2f,mid:u32,slot:u32)->vec2f{return select(uv,uv1,((uvMask(mid)>>slot)&1u)!=0u);}
fn matSlotUvD(d:vec2f,us:f32,mid:u32,slot:u32)->vec2f{let b=mid*16u;if(b+15u>=arrayLength(&matExt)){return d*us;}let k=b+min(slot,5u)*2u;let p=d*matExt[k].zw;let r=matExt[k+1u].xy;return vec2f(p.x*r.x+p.y*r.y,p.y*r.x-p.x*r.y);}
fn wrap1(v:f32,md:u32,edge:f32)->f32{let h=clamp(edge,0.001,0.5);if(md==1u){return clamp(v,h,1.0-h);}if(md==2u){return clamp(1.0-abs(v-2.0*floor(v*0.5)-1.0),h,1.0-h);}return v;}
fn matSlotUv(uv:vec2f,us:f32,mid:u32,slot:u32,edge:f32)->vec2f{let p=matSlotUvD(uv,us,mid,slot);let b=mid*16u;if(b+15u>=arrayLength(&matExt)){return p;}let q=p+matExt[b+min(slot,5u)*2u].xy;let wm=u32(round(max(matExt[b+1u].z,0.0)));return vec2f(wrap1(q.x,wm&3u,edge),wrap1(q.y,(wm>>2u)&3u,edge));}
fn matUvD(d:vec2f,us:f32,mid:u32)->vec2f{return matSlotUvD(d,us,mid,0u);}
fn matUv(uv:vec2f,us:f32,mid:u32,edge:f32)->vec2f{return matSlotUv(uv,us,mid,0u,edge);}`;

// Precomputed 8-tap unit Vogel disk + PCSS blocker-aware penumbra + receiver-plane slope depth bias (2 SFU ops/px).
const DDGI_MARK = 'fn ddgiSample2(wp:vec3f,N:vec3f,V:vec3f,fb:vec3f)->vec3f{/*G4_DDGI_FN*/return fb;}';
export const PBR_HDR = `struct PbrVsOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)materialId:u32,@location(6)@interpolate(flat)pickId:u32,@location(7)@interpolate(flat)instSeed:f32};
const VOGEL8=array<vec2f,8>(vec2f(0.25,0.0),vec2f(-0.3193,0.2925),vec2f(0.0489,-0.5569),vec2f(0.4024,0.5249),vec2f(-0.7385,-0.1308),vec2f(0.6996,-0.445),vec2f(-0.2341,0.8705),vec2f(-0.446,-0.8594));
fn cUv(u:vec2f)->vec2f{return clamp(u,vec2f(0.001),vec2f(0.999));}
fn rot2(o:vec2f,c:f32,s:f32)->vec2f{return vec2f(o.x*c-o.y*s,o.x*s+o.y*c);}
fn sPcf4(su:vec2f,ly:i32,rd:f32,c0:f32,s0:f32,fr:f32,mg:f32)->vec2f{let ca=c0*fr;let sa=s0*fr;var vs=0.0;for(var i=0u;i<4u;i++){vs+=textureSampleCompareLevel(shadowMap,shadowSampler,cUv(su+rot2(VOGEL8[i*2u],ca,sa)),ly,rd);}return vec2f(vs*0.25,smoothstep(0.004,0.08,mg));}
fn sPcf(wp:vec3f,N:vec3f,fc:vec2f,dx:vec3f,dy:vec3f,sv:mat4x4f,ly:i32,nb:f32,db:f32,fs:f32)->vec2f{
let nl=clamp(dot(N,u_frame.sunDirPower.xyz),0.0,1.0);let sc=sv*vec4f(wp+N*(nb*(1.0+1.5*(1.0-nl))),1.0);let sp=sc.xyz/max(sc.w,1e-6);let su=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);
let mg=min(min(su.x,1.0-su.x),min(su.y,1.0-su.y));if(mg<=0.004||sp.z<=0.0||sp.z>=1.0){return vec2f(1.0,0.0);}
let sz=max(u_frame.shadowParams.x,256.0);let tx=1.0/sz;let rd=clamp(sp.z-db*(1.0+1.2*(1.0-nl)),0.0,1.0);
let phase=select(0.,u_frame.postParams.z*u_frame.viewport.x*.5,u_frame.postParams.y>0.&&u_frame.postParams.y<=.11&&u_frame.shadowCascade.w<0.);
let localSun=u_frame.shadowCascade.x<0.&&ly==0;
if(localSun&&distance(wp,u_frame.camPosTime.xyz)>18.){return sPcf4(su,ly,rd,.93,.37,1.4*tx,mg);}
let ra=select((ign(fc)+phase)*TWO_PI,.37,localSun);
let c0=cos(ra);let s0=sin(ra);let solarPen=localSun||u_frame.shadowExtra.x>0.;if(ly>0&&!solarPen){return sPcf4(su,ly,rd,c0,s0,fs*tx,mg);}
var blk=0.0;var bC=0.0;let sr=select(fs*1.5,8.,u_frame.shadowExtra.x>0.)*tx;let szi=i32(sz)-1;
for(var b=0u;b<4u;b++){let bu=cUv(su+rot2(VOGEL8[b*2u+1u],c0,s0)*sr);let bd=textureLoad(shadowMap,clamp(vec2i(bu*sz),vec2i(0),vec2i(szi)),ly,0);if(bd<rd){blk+=bd;bC+=1.0;}}
if(!solarPen&&(bC<0.5||bC>3.5)){return sPcf4(su,ly,rd,c0,s0,fs*tx,mg);}
let dsx=(sv*vec4f(dx,0.0)).xyz;let dsy=(sv*vec4f(dy,0.0)).xyz;let det=dsx.x*dsy.y-dsx.y*dsy.x;
var rpB=vec2f(0.0);if(abs(det)>1e-9){rpB=clamp(vec2f(dsy.y*dsx.z-dsx.y*dsy.z,dsx.x*dsy.z-dsy.x*dsx.z)/det,vec2f(-8.0),vec2f(8.0));}
let blocker=blk/max(bC,1.);
let metres=max(0.,rd-blocker)/max(length(vec3f(sv[0].z,sv[1].z,sv[2].z)),1e-6);
let uvPerM=.5*length(vec3f(sv[0].x,sv[1].x,sv[2].x));
let penumbra=select(tx,max(tx,min(select(8.*tx,.16*uvPerM,localSun),.0046513*metres*uvPerM)),bC>.5);
let fr=select(max(tx,fs*clamp(((rd-blocker)/max(blocker,0.02))*18.0,0.65,2.2)*tx),penumbra,solarPen);let ca=c0*fr;let sa=s0*fr;var vs=0.0;
for(var i=0u;i<8u;i++){let d=rot2(VOGEL8[i],ca,sa);vs+=textureSampleCompareLevel(shadowMap,shadowSampler,cUv(su+d),ly,clamp(rd+clamp(dot(d*vec2f(2.0,-2.0),rpB),-0.004,0.004),0.0,1.0));}
return vec2f(vs*0.125,smoothstep(0.004,0.08,mg));}
${fixedSunWgsl(false, true)}
fn evLocSh(wp:vec3f,N:vec3f,shC:f32,lp:vec3f)->f32{
if(abs(shC)<0.5){return 1.0;}
let r=u32(round(abs(shC)));var idx=(r&15u)-1u;
let nb=select(0.004,f32((r>>4u)&511u)*0.0005,r>=16u);let db=select(0.0003,f32((r>>13u)&511u)*0.00004,r>=16u);
if(shC<0.0){let dv=wp-lp;let av=abs(dv);idx+=select(select(select(5u,4u,dv.z>=0.0),select(3u,2u,dv.y>=0.0),av.y>=av.x&&av.y>=av.z),select(1u,0u,dv.x>=0.0),av.x>=av.y&&av.x>=av.z);}idx=min(idx,11u);
let sc=localShadowMats[idx]*vec4f(wp+N*nb,1.0);if(sc.w<=1e-4){return 1.0;}
let sp=sc.xyz/sc.w;let su=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);
if(min(min(su.x,1.0-su.x),min(su.y,1.0-su.y))<=0.002||sp.z<=0.0||sp.z>=1.0){return 1.0;}
let rd=clamp(sp.z-db,0.0,1.0);let o=1.5/512.0;var sm=0.0;for(var k=0u;k<4u;k++){sm+=textureSampleCompareLevel(localShadowMap,shadowSampler,cUv(su+vec2f(select(-o,o,(k&1u)!=0u),select(-o,o,(k&2u)!=0u))),i32(idx),rd);}return sm*0.25;}
fn cotF(N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f)->mat3x3f{let p2=cross(dy,N);let p1=cross(N,dx);let T=-(p2*ux.x+p1*uy.x);let B=p2*ux.y+p1*uy.y;let t2=dot(T,T);let b2=dot(B,B);return mat3x3f(select(vec3f(0.0),T*inverseSqrt(max(t2,1e-30)),t2>1e-30),select(vec3f(0.0),B*inverseSqrt(max(b2,1e-30)),b2>1e-30),N);}
fn fSch90(c:f32,F:vec3f,f90:f32)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F+(vec3f(f90)-F)*(x2*x2*x);}
fn specE90(F0:vec3f,f90:f32,ab:vec2f)->vec3f{return clamp((F0*ab.x+vec3f(f90*ab.y))*(vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0)),vec3f(0.0),vec3f(1.0));}
struct BrdfPrep{al:vec3f,dK:vec3f,F0:vec3f,f90:f32,ms:vec3f,rg:f32,a:f32,a2:f32,nv:f32,nG:f32,ab:vec2f,Nc:vec3f,nvC:f32,ca:f32,ca2:f32,nC:f32,ccF0:f32,cMs:f32,cE:f32,mt:f32,an:f32,cc:f32,ss:f32,shn:f32,shC:vec3f,shR:f32,shM:f32,irK:f32,irF:vec3f};
fn prepBrdf(al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,ss:f32,shn:f32,F0:vec3f,f90:f32,nv:f32,cr:f32,shC:vec3f,shR:f32,shM:f32,irK:f32,irF:vec3f,Nc:vec3f,nvC:f32,ccF0:f32)->BrdfPrep{let a=max(rg*rg,0.0025);let a2=a*a;let ab=envBrdfAB(rg,nv);let ms=vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0);let dK=(1.0-mt)*al*INV_PI*(vec3f(1.0)-specE90(F0,f90,ab))/max(vec3f(1.0)-specE90(F0,f90,vec2f(0.95-0.55*rg*rg,0.04*(1.0-rg))),vec3f(0.001));let ca=max(cr*cr,0.0004);let ca2=ca*ca;let cb=envBrdfAB(cr,nvC);let cMs=1.0+ccF0*(1.0/max(cb.x+cb.y,0.05)-1.0);return BrdfPrep(al,dK,F0,f90,ms,rg,a,a2,nv,gSqrt(nv,a2),ab,Nc,nvC,ca,ca2,gSqrt(nvC,ca2),ccF0,cMs,clamp((ccF0*cb.x+cb.y)*cMs,0.0,1.0)*cc,mt,an,cc,ss,shn,shC,shR,shM,irK,irF);}
fn ggxDV(nh:f32,nl:f32,nv:f32,a:f32,a2:f32,nvG:f32)->f32{return dGgx(nh,a)*0.5/max(nl*nvG+nv*gSqrt(nl,a2),1e-5);}
var<private> g4_m:vec3f=vec3f(1.0);var<private> g4_cc:vec4f=vec4f(0.0);var<private> g4_shMap:vec4f=vec4f(1.0);var<private> g4_irMap:vec2f=vec2f(1.0);
fn evalBoxes(N:vec3f,T:vec3f,B:vec3f,V:vec3f,bp:BrdfPrep)->vec3f{
${boxArrs('u_frame')}let R=reflect(-V,N);let Rc=reflect(-V,bp.Nc);var sm=vec3f(0.0);
for(var i=0u;i<3u;i++){let L0=safeNormalize(sP[i].xyz,vec3f(0.0,1.0,0.0));let pw=sP[i].w;if(pw<=0.001){continue;}let aw=clamp(sC[i].w,0.06,0.85);let Lr=boxL(L0,R,aw);
let sw=aw*0.45;let sw2=sw*sw;let a1=min(sqrt(bp.a2+sw2),1.0);let nl0=max(dot(N,L0),0.0);let df=(vec3f(1.0)-specE90(bp.F0,bp.f90,envBrdfAB(bp.rg,max(nl0,1e-4))))*bp.dK*(0.18+0.82*nl0);
let nlr=max(dot(N,Lr),0.0);var sp=vec3f(0.0);var cSp=0.0;var cAtt=1.0;
if(nlr>0.0){let H=safeNormalize(V+Lr,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);var F=fSch90(vh,bp.F0,bp.f90);if(G4_KHR_EXT&&bp.irK>0.001){F=mix(F,bp.irF,bp.irK);}
if(G4_ANISO&&abs(bp.an)>0.02){let ax=clamp(a1*(1.0+bp.an),0.004,1.0);let ay=clamp(a1*(1.0-bp.an),0.004,1.0);sp=F*(dAn(dot(T,H),dot(B,H),nh,ax,ay)*(PI*ax*ay)*clamp(4.0*bp.nv*nlr*vAn(dot(T,V),dot(B,V),bp.nv,dot(T,Lr),dot(B,Lr),nlr,ax,ay),0.0,1.0)*min(sw2/max(ax*ay,1e-5),1.0));}else{sp=F*boxSp(nh,bp.nv,nlr,a1,sw2/max(a1*a1,1e-5));}}
if(G4_COAT&&bp.cc>0.005){cAtt=1.0-bp.cE*g4_m.x;let Lrc=boxL(L0,Rc,aw);let nlrc=max(dot(bp.Nc,Lrc),0.0);if(nlrc>0.0){let Hc=safeNormalize(V+Lrc,bp.Nc);let c1=min(sqrt(bp.ca2+sw2),1.0);let cFill=sw2/max(c1*c1,1e-5);cSp=fSch(max(dot(V,Hc),0.0),vec3f(bp.ccF0)).r*bp.cc*boxSp(max(dot(bp.Nc,Hc),0.0),bp.nvC,nlrc,c1,cFill)*bp.cMs;}}
var bs=df*g4_m.y+sp*g4_m.z;if(G4_KHR_EXT&&bp.shM>0.001){let H0=safeNormalize(V+L0,N);bs=bs*(1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl0,bp.shR)))+bp.shC*(dCh(bp.shR,max(dot(N,H0),0.0))*vSh(bp.nv,max(nl0,0.01))*nl0*g4_m.z);}
sm+=(bs*cAtt+vec3f(cSp*g4_m.z))*sC[i].rgb*pw;}return sm;}
fn evalBrdfFast(N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,nlRaw:f32,bp:BrdfPrep)->vec3f{
var o=vec3f(0.0);let nl=max(nlRaw,0.0);var ly=vec3f(0.0);
if(nl>0.0){let H=safeNormalize(V+L,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);var F=fSch90(vh,bp.F0,bp.f90);if(G4_KHR_EXT&&bp.irK>0.001){F=mix(F,bp.irF,bp.irK);}var sp:vec3f;
if(G4_ANISO&&abs(bp.an)>0.02){let ax=clamp(bp.a*(1.0+bp.an),0.003,1.0);let ay=clamp(bp.a*(1.0-bp.an),0.003,1.0);sp=F*(dAn(dot(T,H),dot(B,H),nh,ax,ay)*vAn(dot(T,V),dot(B,V),bp.nv,dot(T,L),dot(B,L),nl,ax,ay))*bp.ms;}
else{sp=F*ggxDV(nh,nl,bp.nv,bp.a,bp.a2,bp.nG)*bp.ms;}
ly=((vec3f(1.0)-specE90(bp.F0,bp.f90,envBrdfAB(bp.rg,nl)))*bp.dK*g4_m.y+sp*g4_m.z)*nl;
if(G4_KHR_EXT&&bp.shM>0.001){ly=ly*(1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR)))+bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl*g4_m.z);}
else if(bp.shn>0.005){let shF=pow(1.0-nh,3.0)*bp.shn;ly=ly*(1.0-shF*0.35)+vec3f(shF*0.42*nl*INV_PI*g4_m.z);}}
if(G4_COAT&&bp.cc>0.005){ly*=1.0-bp.cE*g4_m.x;let nlC=max(dot(bp.Nc,L),0.0);if(nlC>0.0){let Hc=safeNormalize(V+L,bp.Nc);ly+=vec3f(fSch(max(dot(V,Hc),0.0),vec3f(bp.ccF0)).r*bp.cc*ggxDV(max(dot(bp.Nc,Hc),0.0),nlC,bp.nvC,bp.ca,bp.ca2,bp.nC)*bp.cMs*nlC*g4_m.z);}}
o+=ly;
if(G4_SSS&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt)*g4_m.y);}return o;}
fn evalDirectBRDFEx(N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32,F0:vec3f,shn:f32)->vec3f{let nv=max(dot(N,V),1e-4);return evalBrdfFast(N,T,B,V,L,dot(N,L),prepBrdf(al,rg,mt,an,cc,ss,shn,F0,1.0,nv,cr,vec3f(0.0),0.5,0.0,0.0,F0,N,nv,0.04));}
fn evalDirectBRDF(N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32)->vec3f{return evalDirectBRDFEx(N,T,B,V,L,al,rg,mt,an,cc,cr,ss,mix(vec3f(0.04),al,mt),0.0);}
fn evPt(lt:PointLightGpu,wp:vec3f,Ng:vec3f,N:vec3f,T:vec3f,B:vec3f,V:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32,recSh:bool,F0:vec3f,shn:f32)->vec3f{
let nv=max(dot(N,V),1e-4);return evPtFast(lt,wp,Ng,N,T,B,V,prepBrdf(al,rg,mt,an,cc,ss,shn,F0,1.0,nv,cr,vec3f(0.0),0.5,0.0,0.0,F0,N,nv,0.04),recSh);}
/*G4_LEXT*/
fn evPtFast(lt:PointLightGpu,wp:vec3f,Ng:vec3f,N:vec3f,T:vec3f,B:vec3f,V:vec3f,bp:BrdfPrep,recSh:bool)->vec3f{
if(lt.spotExtra.w<0.5){return vec3f(0.0);}
var L:vec3f;var at=lt.colorPower.w;
if(lt.spotExtra.w>1.5){L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));}
else{let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.25);let rn2=rn*rn;if(d2>=rn2){return vec3f(0.0);}
L=tl*inverseSqrt(max(d2,1e-4));if(dot(N,L)<=0.0&&!(G4_SSS&&bp.ss>0.005)&&!(G4_COAT&&bp.cc>0.005&&dot(bp.Nc,L)>0.0)){return vec3f(0.0);}
let rr=d2/rn2;let wn=max(1.0-rr*rr,0.0);at=(at*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
if(at<=1e-4){return vec3f(0.0);}
if(G4_LAMP_SHADOWS&&recSh&&abs(lt.spotExtra.z)>0.5){at*=evLocSh(wp,Ng,lt.spotExtra.z,lt.posRange.xyz);}}
return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*at);}
${MAT_UV_WGSL}
${DDGI_MARK}
var<private> g4_room:vec4f=vec4f(0.0,0.0,0.0,1.0);
fn envSp(R:vec3f,rg:f32,bl:f32,uE:bool)->vec3f{
if(g4_room.w<=0.0){return g4_room.xyz;}
var outside:vec3f;
if(uE){let m=u_frame.hdriParams.z;outside=textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(R,u_frame.hdriParams.y),clamp(rg*m,0.0,m)).rgb*u_frame.hdriParams.x;}
else{outside=skyMirror(R,rg,bl,u_frame);}
return g4_room.xyz+outside*g4_room.w;}
var<private> g4_cutSmooth:bool=false;var<private> g4_cutCov:f32=1.0;
fn cutIgn(fc:vec2f)->f32{return fract(52.982919*fract(dot(fc,vec2f(0.06711056,0.00583715))+f32(u_frame.modeParams.w&63u)*0.618034));}
fn cutCov(cut:f32,alpha:f32,fw:f32)->f32{if(cut<=0.001){return 1.0;}let s=clamp(fw,1e-4,max(2.0*min(cut,1.0-cut),1e-4));return clamp((alpha-cut)/s+0.5,0.0,1.0);}
fn cutMask4(cov:f32,fc:vec2f)->u32{var masks=array<u32,5>(0u,1u,9u,13u,15u);if(u_frame.photoParams.x>0.5){let h=cutIgn(fc);let m0=masks[u32(clamp(floor(cov*4.0+h),0.0,4.0))];let r=u32(h*4.0)&3u;return ((m0<<r)|(m0>>(4u-r)))&15u;}return masks[u32(clamp(floor(cov*4.0+0.5),0.0,4.0))];}
/*G4_CLIP_FN*/
fn shadePbrSurfaceEx(i:PbrVsOut,m:MaterialGpu,Ng:vec3f,N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f,alIn:vec3f,rgIn:f32,mt:f32,ccIn:f32,crIn:f32,ao:f32,em:vec3f,vT:vec3f,vB:vec3f,hasVT:bool,anMap:vec3f)->vec4f{
/*G4_CLIP*/
let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;
let wO=(u_frame.modeParams.w&(1u<<27u))!=0u;
if(wO){let rY=wp.y-u_frame.waterWind.x;let sw=max(f32((u_frame.modeParams.w>>28u)&15u)*0.2,0.35)*(0.65+0.35*vn2(wp.xz*0.14)+0.16*sin(u_frame.camPosTime.w*1.15+wp.x*0.11+wp.z*0.08));let wet=1.0-smoothstep(0.02,sw,rY);
if(wet>0.001){let dl=1.0-mt;let sB=smoothstep(0.0,-0.85,rY);al*=mix(vec3f(1.0),mix(vec3f(0.36,0.37,0.39),vec3f(0.55,0.58,0.61),sB),wet*dl);let fm=wet*smoothstep(-0.12,0.06,rY)*dl;rg=mix(rg,min(rg,0.07),fm*0.88);rg=mix(rg,min(rg,0.36),wet*sB*dl*0.45);cc=max(cc,fm*0.65);cr=mix(cr,0.05,fm);}}
if(G4_VIEWS){let a=u_frame.modeParams.y;if(a!=0u&&a!=8u&&a!=9u){return evalAov(a,al,N,rg,i.attr.x,ao,i.clip.z,i.pickId,u_frame);}g4_m=vec3f(1.0,f32(a!=9u),f32(a!=8u));}
let mf0=u32(round(max(m.windFlags.w,0.0)));if((mf0&4u)!=0u){return vec4f(max(al+em,vec3f(0.0)),-1.0);}
let ior=max(m.metalClearcoat.w,1.0);let iF=(ior-1.0)/(ior+1.0);let eB=i.materialId*16u;let hExt=eB+15u<arrayLength(&matExt);var dF0=vec3f(iF*iF);var f90=1.0;if(G4_KHR_EXT&&hExt){let sp=matExt[eB+14u];let spF=clamp(sp.w,0.0,1.0);dF0=min(dF0*max(sp.rgb,vec3f(0.0)),vec3f(1.0))*spF;f90=mix(spF,1.0,mt);}let F0=mix(dF0,al,mt);let xF0=u32(round(max(m.windFlags.z,0.0)));g4_m.x=f32((xF0&32u)==0u);let shn=f32((xF0>>8u)&255u)*(1.0/255.0);
var an=clamp(m.wearColorAniso.w,-0.95,0.95);var T=vec3f(1.0,0.0,0.0);var B=vec3f(0.0,0.0,1.0);
if(G4_ANISO&&abs(an)>0.02){let ag=m.anisoParams.y;var aD=vec2f(cos(ag),sin(ag));
if(G4_KHR_EXT&&(mf0&1048576u)!=0u){let ad=anMap.xy*2.0-1.0;aD=vec2f(aD.x*ad.x-aD.y*ad.y,aD.y*ad.x+aD.x*ad.y);an=clamp(an*anMap.b,-0.95,0.95);}
let am=u32(round(max(m.anisoParams.x,0.0)));var rt=vec3f(1.0,0.0,0.0);
if(am==1u||am==2u){let rc=i.worldRad-N*dot(i.worldRad,N);let px2=max(dot(dx,dx)+dot(dy,dy),1e-10);an*=smoothstep(0.25,4.0,dot(rc,rc)/px2);rt=select(rc,cross(N,rc),am==1u);}
else if(G4_KHR_EXT&&hasVT){rt=vT;}else{rt=cotF(Ng,dx,dy,ux,uy)[0];}
T=safeNormalize(rt-N*dot(rt,N),safeNormalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(N.y)>0.9),N),vec3f(1.0,0.0,0.0)));
B=select(cross(N,T),safeNormalize(vB-N*dot(vB,N),cross(N,T)),G4_KHR_EXT&&hasVT&&am==0u);
let t2=safeNormalize(T*aD.x+B*aD.y,T);B=cross(N,t2);T=t2;}
let V=safeNormalize(u_frame.camPosTime.xyz-wp,vec3f(0.0,0.0,1.0));let nv=max(dot(N,V),1e-4);let Nc=select(N,safeNormalize(g4_cc.xyz,N),dot(g4_cc.xyz,g4_cc.xyz)>0.25);let nvC=max(dot(Nc,V),1e-4);var ccIor=1.5;if(g4_cc.w>0.5){ccIor=clamp(g4_cc.w,1.0,3.0);}else if(G4_COAT&&cc>0.005&&hExt){let cQ=(u32(round(max(matExt[eB+1u].z,0.0)))>>4u)&65535u;if(cQ>0u){ccIor=1.0+f32(cQ-1u)/32767.0;}}g4_cc=vec4f(0.0);let cF=(ccIor-1.0)/(ccIor+1.0);let ccF0=cF*cF;let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ss=m.absorptionSss.w;let s0=select(ss,0.0,(xF0&64u)!=0u);
var shC=vec3f(0.0);var shR=0.5;var shM=0.0;var irK=0.0;var irF=F0;
if(G4_KHR_EXT&&hExt){let se=matExt[eB+12u];shC=se.rgb*g4_shMap.rgb;shR=clamp(se.w*g4_shMap.a,0.07,1.0);shM=max(shC.r,max(shC.g,shC.b));let ie=matExt[eB+13u];irK=ie.x*g4_irMap.x;if(irK>0.001){irF=evalIrid(1.0,ie.y,nv,mix(ie.z,ie.w,g4_irMap.y),F0);}}/*G4_FSH*/g4_shMap=vec4f(1.0);g4_irMap=vec2f(1.0);
let rS=i.instSeed>=-0.0005;var sh=1.0;if(rS&&(dot(N,sd)>0.0||(G4_SSS&&s0>0.005)||(G4_COAT&&cc>0.005&&dot(Nc,sd)>0.0))){sh=evSh(wp,Ng,i.clip.xy,dx,dy);}
sh*=mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-max(dot(N,sd),0.0)));
let bp=prepBrdf(al,rg,mt,an,cc,s0,shn,F0,f90,nv,cr,shC,shR,shM,irK,irF,Nc,nvC,ccF0);
var dR=evalBrdfFast(N,T,B,V,sd,dot(N,sd),bp)*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh));
if(G4_BOXES&&u_frame.modeParams.x==5u&&u_frame.hdriParams.w<=0.75){dR+=evalBoxes(N,T,B,V,bp);}
let tl=min(u_frame.modeParams.z,256u);
if(!G4_LAMPS){}else if(!G4_MANY_LAMPS||tl<=8u){
let lo=u_frame.lights[7].posRange;
if(tl<2u||tl>=8u||lo.w!=-1.0||(all(wp>=lo.xyz)&&all(wp<=u_frame.lights[7].colorPower.xyz))){
for(var li=0u;li<tl;li++){dR+=evPtFast(u_frame.lights[li],wp,Ng,N,T,B,V,bp,rS);}}}
else{let uv=clamp(i.clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));let zn=max(u_frame.camRightNear.w,0.01);let zf0=max(u_frame.camUpFar.w,zn+1.0);let lz=rzLin(i.clip.z,zn,zf0);let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
let z0=bitcast<f32>(m0.x);let z1=bitcast<f32>(m0.y);let uM=z1>z0&&z0>=0.005;let zb=select(zn,z0,uM);let zf=select(zf0,z1,uM);let zs=select(31.0/log(max(zf/max(zb,0.01),1.001)),bitcast<f32>(m1.x),uM);
if(!uM||m1.y!=0u||lz<=zf){let cz=select(min(1u+u32(max(log(max(lz/max(zb,0.01),1.0))*zs,0.0)),31u),0u,lz<zb);let cl=clusterGrid[min(u32(uv.x*16.0),15u)+min(u32(uv.y*9.0),8u)*16u+cz*144u];let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){dR+=evPtFast(clusterLights[clusterIndices[cl.x+ci]],wp,Ng,N,T,B,V,bp,rS);}}}
let ap=max(u_frame.sunColorAmb.w,0.05);let hA=u_frame.hdriParams.w>0.75;let uE=hA||(G4_SKY&&u_frame.hdriParams.w>0.25);
var di=vec3f(0.0);if(uE){di=textureSampleLevel(hdriIrrTex,hdriSampler,hdriUv(N,u_frame.hdriParams.y),0.0).rgb*u_frame.hdriParams.x;}
else if(!G4_SKY||(G4_STUDIO&&u_frame.modeParams.x==5u)){di=mix(vec3f(0.07,0.08,0.1),vec3f(0.28,0.3,0.34),clamp(N.y*0.5+0.5,0.0,1.0));}
else{let su=evalAtmosphereBase(vec3f(N.x*0.5,max(N.y*0.7+0.3,0.08),N.z*0.5),u_frame);di=mix(u_frame.groundFog.rgb*(0.28+0.35*max(sd.y,0.05)),mix(u_frame.skyHorizon.rgb*0.72,su,0.55),smoothstep(-0.35,0.85,N.y));}
let hasVI=(xF0&8388608u)!=0u&&i.attr.w< -0.5;
if(!hasVI&&G4_DDGI&&u_ddgi.globalParams.x>0.5){di=ddgiSample2(wp,N,V,di);}
let aS=select(ap,1.0,hA);let FssEss=(F0*bp.ab.x+vec3f(f90*bp.ab.y))*bp.ms;let fE=select(FssEss,mix(FssEss,irF*clamp(1.0-0.55*rg,0.25,1.0),irK),G4_KHR_EXT&&irK>0.001);
if(hasVI){
let skyVis=clamp(-i.attr.w-1.0,0.0,1.0);
let room=max(i.attr.xyz,vec3f(0.0))*(INV_PI/aS);
di=di*skyVis+room;
g4_room=vec4f(room,skyVis);}else{g4_room=vec4f(0.0,0.0,0.0,1.0);}
var indRd=max(vec3f(1.0)-fE,vec3f(0.0))*(1.0-mt)*al*di*(aS*ao*g4_m.y);
/*G4_LIGHTMAP*/
var R=reflect(-V,N);if(G4_ANISO&&abs(an)>0.02){let bd=select(T,B,an>0.0);R=reflect(-V,safeNormalize(mix(N,safeNormalize(cross(cross(V,bd),bd),N),abs(an)*0.45),N));}
let aSo=aS*clamp(pow(nv+ao,exp2(-16.0*rg-1.0))-1.0+ao,0.05,1.0);
indRd+=envSp(R,rg,clamp(rg*rg*1.15,0.0,1.0),uE)*(fE*aSo*g4_m.z);
if(G4_KHR_EXT&&shM>0.001){let ev=eSh(nv,shR);indRd=indRd*(1.0-shM*ev)+shC*(ev*aSo*g4_m.z)*envSp(R,max(shR,0.5),0.85,uE);}
if(G4_COAT&&cc>0.005){let ccF=bp.cE*g4_m.x;indRd*=(1.0-ccF);indRd+=envSp(reflect(-V,Nc),cr,cr*cr,uE)*(bp.cE*aSo*g4_m.z);}
if(G4_VIEWS&&u_frame.modeParams.y>=8u){return vec4f(max(dR+indRd,vec3f(0.0)),1.0);}
let tp=max(dR+indRd+em,vec3f(0.0));let lm=vec3f(0.2126,0.7152,0.0722);var indShare=clamp(dot(max(indRd,vec3f(0.0)),lm)/max(dot(tp,lm),1e-5),0.0,1.0);if(hasVI&&u_frame.ssaoParams.z>0.001){indShare=select(-0.125-indShare*0.25,-(indShare+2.0),u_frame.postParams.x>0.001);}
var rd=applyAerialFog(tp,wp,u_frame);
if(G4_FOG&&u_frame.modeParams.x!=5u&&u_frame.skyHorizon.w>1e-5){let tf=wp-u_frame.camPosTime.xyz;let ds=length(tf);let rdF=tf/max(ds,1e-4);let fStart=select(0.0,u_frame.hazeParams0.x/max(dot(rdF,safeNormalize(u_frame.camFwdFov.xyz,rdF)),0.15),u_frame.hazeParams0.x>0.0);let dsE=max(ds-fStart,0.0);let hRef=clamp(0.85/max(u_frame.skyHorizon.w,1e-4),180.0,u_frame.camUpFar.w*0.92);let ht=smoothstep(select(min(u_frame.camUpFar.w*0.42,hRef*0.45),min(u_frame.camUpFar.w*0.45,1800.0),wO),select(min(u_frame.camUpFar.w*0.92,hRef),min(u_frame.camUpFar.w*0.92,7600.0),wO),dsE);if(ht>1e-4){rd=mix(rd,evalSkyRadiance(rdF,u_frame,false),ht);}}
let sW=clamp((1.0-smoothstep(0.04,0.48,rg))*max(mix(0.32*f90,1.0,mt),cc*0.85),0.0,1.0);
return vec4f(max(rd,vec3f(0.0)),select(indShare,floor(indShare*15.0+0.5)*2.0+sW,u_frame.postParams.x>0.001));}
fn shadePbrSurface(i:PbrVsOut,m:MaterialGpu,Ng:vec3f,N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f,alIn:vec3f,rgIn:f32,mt:f32,ccIn:f32,crIn:f32,ao:f32,em:vec3f)->vec4f{return shadePbrSurfaceEx(i,m,Ng,N,dx,dy,ux,uy,alIn,rgIn,mt,ccIn,crIn,ao,em,vec3f(1.0,0.0,0.0),vec3f(0.0,0.0,1.0),false,vec3f(1.0,0.5,1.0));}`;

export const EVAL_CLIP_WGSL = `fn evalClip(wp:vec3f,xF:u32,f:FrameUniforms)->bool{if(f.clipMeta.x==0u){return false;}let m=((xF>>16u)&63u)|f.clipMeta.y;if(m==0u){return false;}let t=(xF&4194304u)!=0u;var k=false;for(var i=0u;i<6u;i++){if((m&(1u<<i))!=0u){let o=dot(f.clipPlanes[i].xyz,wp)+f.clipPlanes[i].w>=0.0;if(t){k=k||o;}else if(!o){return true;}}}return t&&!k;}`;
export function injectClipWgsl(code) {
  return code.includes('/*G4_CLIP*/') ? code.replace('/*G4_CLIP_FN*/', EVAL_CLIP_WGSL).replace('/*G4_CLIP*/', 'if(G4_CLIP&&evalClip(i.worldPos,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}') : code;
}

export function injectDdgiWgsl(code, ddgiHelpers) {
  if (!ddgiHelpers || !code.includes(DDGI_MARK)) return code;
  return code.replace(DDGI_MARK, `${ddgiHelpers}\nfn ddgiSample2(wp:vec3f,N:vec3f,V:vec3f,fb:vec3f)->vec3f{return ddgiSampleTwoCascades(ddgiIrrArray,ddgiDistStateArray,hdriSampler,u_ddgi,wp,N,V,fb);}`);
}

export const PBR_GROUP0_BINDINGS_WGSL = `struct DdgiCascadeDesc{anchorSpacing:vec4f,countsReloc:vec4f,scrollFlags:vec4i,biasHystMaxD:vec4f};struct DdgiCascadeUniform{cascades:array<DdgiCascadeDesc,2>,globalParams:vec4f};${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var normalTex:texture_2d_array<f32>;@group(0)@binding(4)var ormTex:texture_2d_array<f32>;@group(0)@binding(5)var texSampler:sampler;@group(0)@binding(6)var shadowMap:texture_depth_2d_array;@group(0)@binding(7)var shadowSampler:sampler_comparison;@group(0)@binding(8)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(9)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(10)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(11)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(12)var hdriIrrTex:texture_2d<f32>;@group(0)@binding(13)var hdriSampler:sampler;@group(0)@binding(14)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(15)var extNormalTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;@group(0)@binding(18)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(19)var localShadowMap:texture_depth_2d_array;@group(0)@binding(23)var ddgiIrrArray:texture_2d_array<f32>;@group(0)@binding(24)var ddgiDistStateArray:texture_2d_array<f32>;@group(0)@binding(25)var<uniform>u_ddgi:DdgiCascadeUniform;`;
export const PBR_SHADING_CORE_WGSL = /* @__PURE__ */ cat(COMMON_CORE_WGSL, PBR_GROUP0_BINDINGS_WGSL, PBR_HDR);
export const PBR_SHADING_INCLUDE_WGSL = /* @__PURE__ */ cat(COMMON_WGSL, PBR_GROUP0_BINDINGS_WGSL, PBR_HDR);
