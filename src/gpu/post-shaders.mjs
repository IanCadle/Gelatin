// @gelatin/engine/gpu/post-shaders — Lazy-loaded Optional Post-Processing Shaders (Depth Resolve, Composite AgX, SSAO/SSGI, SSR, TAA, Bloom)
import { G0_F, COMMON_WGSL, POST_VS } from './shaders-core.mjs';

// Resolves conservative min (farthest in reversed-Z for sound Hi-Z) & max (nearest for silhouette AO/SSR) across all MSAA samples.
export const DEPTH_RESOLVE_WGSL = `@group(0)@binding(0)var dM:texture_depth_multisampled_2d;
struct DMinMax{@builtin(frag_depth)dMin:f32,@location(0)minMax:vec2f};
@vertex fn vs_resolve_depth(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{return vec4f(vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0,0.0,1.0);}
fn resolveMinMax(p:vec4f)->vec2f{let c=vec2i(p.xy);let n=textureNumSamples(dM);var dMin=1.0;var dMax=0.0;for(var s=0u;s<n;s++){let d=textureLoad(dM,c,i32(s));dMin=min(dMin,d);dMax=max(dMax,d);}return vec2f(dMin,dMax);}
@fragment fn fs_resolve_depth(@builtin(position)p:vec4f)->@builtin(frag_depth)f32{return resolveMinMax(p).x;}
@fragment fn fs_resolve_depth_minmax(@builtin(position)p:vec4f)->DMinMax{let mm=resolveMinMax(p);return DMinMax(mm.x,mm);}`;

// Single-sample MSAA resolve for the 2-target surface G-buffer (sample 0 only — zero MSAA averaging of normals/roughness/metalness!).
export const GBUF_RESOLVE_WGSL = `@group(0)@binding(0)var gb0M:texture_multisampled_2d<f32>;@group(0)@binding(1)var gb1M:texture_multisampled_2d<f32>;
struct GbufResOut{@location(0)gb0:vec4f,@location(1)gb1:vec4f};
@vertex fn vs_resolve_gbuf(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{return vec4f(vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0,0.0,1.0);}
@fragment fn fs_resolve_gbuf(@builtin(position)p:vec4f)->GbufResOut{let mx=max(vec2i(textureDimensions(gb0M))-vec2i(1),vec2i(0));let c=clamp(vec2i(p.xy),vec2i(0),mx);return GbufResOut(textureLoad(gb0M,c,0),textureLoad(gb1M,c,0));}`;

const GBUF_OCT_DEC_WGSL = `fn g4OctDec(e:vec2f)->vec3f{let f=e*2.0-1.0;var n=vec3f(f.x,f.y,1.0-abs(f.x)-abs(f.y));let t=max(-n.z,0.0);n.x+=select(t,-t,n.x>=0.0);n.y+=select(t,-t,n.y>=0.0);return safeNormalize(n,vec3f(0.0,1.0,0.0));}`;
const GBUF_SSR_WGSL = `${GBUF_OCT_DEC_WGSL}
fn evalEnvSpecFb(R:vec3f,rg:f32)->vec3f{let hA=u_frame.hdriParams.w>0.75;let uE=hA||u_frame.hdriParams.w>0.25;let aS=select(max(u_frame.sunColorAmb.w,0.05),1.0,hA);var envC:vec3f;if(uE){let m=u_frame.hdriParams.z;envC=textureSampleLevel(hdriEnvT,hdriSmp,hdriUv(R,u_frame.hdriParams.y),clamp(rg*m,0.0,m)).rgb*u_frame.hdriParams.x;}else{envC=skyMirror(R,rg,clamp(rg*rg*1.15,0.0,1.0),u_frame);}return max(envC,vec3f(0.0))*aS;}
fn evalGbufSpecPair(sr:vec4f,gb0:vec4f,gb1:vec4f,d0:f32,uv:vec2f)->array<vec3f,2>{let ndc=vec2f(uv.x*2.0-1.0,1.0-uv.y*2.0);let wpH=u_frame.invViewProj*vec4f(ndc,d0,1.0);let wp=wpH.xyz/max(wpH.w,1e-6);let V=safeNormalize(u_frame.camPosTime.xyz-wp,vec3f(0.0,0.0,1.0));var N=g4OctDec(gb1.rg);if(dot(N,V)<0.0){N=-N;}let nv=max(dot(N,V),1e-4);let rg=clamp(gb1.b,0.03,0.98);let al=clamp(gb0.rgb,vec3f(0.0),vec3f(1.0));let mt=clamp(gb0.a,0.0,1.0);let F0=mix(vec3f(0.04),al,mt);let FssEss=specE(F0,envBrdfAB(rg,nv));let R=reflect(-V,N);return array<vec3f,2>(evalEnvSpecFb(R,rg)*FssEss,max(sr.rgb,vec3f(0.0))*FssEss);}
fn applyGbufSsr(h:vec3f,sr:vec4f,gb0:vec4f,gb1:vec4f,d0:f32,uv:vec2f,ssrStr:f32,ssrW:f32)->vec3f{let conf=clamp(sr.a*clamp(ssrStr,0.0,1.0),0.0,1.0);if(conf<=0.0005){return h;}if(u_frame.reserved0.x>0.5&&gb1.a>0.5&&d0>1e-6){let sp=evalGbufSpecPair(sr,gb0,gb1,d0,uv);let oldSpec=min(sp[0],h);return max(h-oldSpec*conf+sp[1]*conf,vec3f(0.0));}if(ssrW<0.02){return h;}return max(mix(h,max(sr.rgb,vec3f(0.0)),conf),vec3f(0.0));}`;

const GBUF_INJECT_DECL = `struct G4GbufOut{@location(0)c:vec4f,@location(1)gb0:vec4f,@location(2)gb1:vec4f};
var<private> g4_gb0:vec4f=vec4f(0.0);var<private> g4_gb1:vec4f=vec4f(0.0);
fn g4OctEnc(nIn:vec3f)->vec2f{let n=safeNormalize(nIn,vec3f(0.0,1.0,0.0));let p=n.xy*(1.0/max(abs(n.x)+abs(n.y)+abs(n.z),1e-6));let f=select(p,(vec2f(1.0)-abs(p.yx))*vec2f(select(-1.0,1.0,p.x>=0.0),select(-1.0,1.0,p.y>=0.0)),n.z<0.0);return clamp(f*0.5+0.5,vec2f(0.0),vec2f(1.0));}`;

/** Inject lazy 2-target surface G-buffer MRT outputs (`gb0: rgba8unorm`, `gb1: rgb10a2unorm`) into opaque PBR/field shaders. */
export function injectGbufWgsl(code) {
  if (!code || !code.includes('fn shadePbrSurfaceEx(') || code.includes('struct G4GbufOut{')) return code;
  let out = code;
  out = out.replace('fn shadePbrSurfaceEx(', `${GBUF_INJECT_DECL}\nfn shadePbrSurfaceEx(`);
  out = out.replace(
    'let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
    'g4_gb0=vec4f(0.0);g4_gb1=vec4f(0.0);let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
  );
  const gb1Alpha = code.includes('g4_lpApplied') ? 'select(1.0,0.6666667,u_frame.reserved1.x>0.5)' : '1.0';
  out = out.replace(
    'return vec4f(max(rd,vec3f(0.0)),select(indShare,floor(indShare*15.0+0.5)*2.0+sW,u_frame.postParams.x>0.001));}',
    `g4_gb0=vec4f(clamp(al,vec3f(0.0),vec3f(1.0)),clamp(mt,0.0,1.0));g4_gb1=vec4f(g4OctEnc(N),clamp(rg,0.03,0.98),${gb1Alpha});return vec4f(max(rd,vec3f(0.0)),select(indShare,floor(indShare*15.0+0.5)*2.0+sW,u_frame.postParams.x>0.001));}`,
  );
  out = out
    .replace(
      '@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,false,false);}',
      '@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4GbufOut{let c=evalPbrCore(i,ff,false,false);return G4GbufOut(c,g4_gb0,g4_gb1);}',
    )
    .replace(
      '@fragment fn fs_pbr_cutout(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,false,true);}',
      '@fragment fn fs_pbr_cutout(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4GbufOut{let c=evalPbrCore(i,ff,false,true);return G4GbufOut(c,g4_gb0,g4_gb1);}',
    )
    .replace(
      'struct G4CutOut{@location(0)c:vec4f,@builtin(sample_mask)mask:u32};',
      'struct G4CutOut{@location(0)c:vec4f,@builtin(sample_mask)mask:u32};struct G4GbufCutOut{@location(0)c:vec4f,@location(1)gb0:vec4f,@location(2)gb1:vec4f,@builtin(sample_mask)mask:u32};',
    )
    .replace(
      '@fragment fn fs_pbr_cutout4(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4CutOut{g4_cutSmooth=true;let c=evalPbrCore(i,ff,false,true);return G4CutOut(c,cutMask4(g4_cutCov,i.clip.xy));}',
      '@fragment fn fs_pbr_cutout4(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4GbufCutOut{g4_cutSmooth=true;let c=evalPbrCore(i,ff,false,true);return G4GbufCutOut(c,g4_gb0,g4_gb1,cutMask4(g4_cutCov,i.clip.xy));}',
    )
    .replace(
      '@fragment fn fs_pbr_cutout4(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4CutOut{g4_cutSmooth=true;let c=evalCfCore(i,ff,false);return G4CutOut(c,cutMask4(g4_cutCov,i.clip.xy));}',
      '@fragment fn fs_pbr_cutout4(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4GbufCutOut{g4_cutSmooth=true;let c=evalCfCore(i,ff,false);return G4GbufCutOut(c,g4_gb0,g4_gb1,cutMask4(g4_cutCov,i.clip.xy));}',
    )
    .replace(
      '@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,false);}',
      '@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4GbufOut{let c=evalCfCore(i,ff,false);return G4GbufOut(c,g4_gb0,g4_gb1);}',
    )
    .replace(
      '@fragment fn fs_meshlet(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalMeshletShade(i,ff);}',
      '@fragment fn fs_meshlet(i:MO,@builtin(front_facing)ff:bool)->G4GbufOut{g4_gb0=vec4f(0.0);g4_gb1=vec4f(0.0);let c=evalMeshletShade(i,ff);return G4GbufOut(c,g4_gb0,g4_gb1);}',
    )
    .replace(
      /@fragment\s+fn\s+fs_pbr\s*\(((?:[^()]|\([^)]*\))*)\)\s*->\s*@location\(0\)\s*vec4f\s*\{([\s\S]*?)return\s+r\s*;\s*\}/,
      '@fragment fn fs_pbr($1)->G4GbufOut{$2return G4GbufOut(r,g4_gb0,g4_gb1);}',
    );
  return out;
}

/** Wrap a non-PBR fragment entry point so covered pixels clear `@location(2) gb1` to `vec4f(0.0)` (`gb1.a = 0`). */
export function injectGbufClearWgsl(code, entryPoint) {
  if (!code || !entryPoint || code.includes('struct G4GbClrOut{')) return code;
  const re = new RegExp(`@fragment\\s+fn\\s+${entryPoint}\\s*\\(((?:[^()]|\\([^)]*\\))*)\\)\\s*->\\s*@location\\(0\\)\\s*vec4f\\s*\\{`);
  const m = re.exec(code);
  if (!m) return code;
  const rawParams = m[1].trim();
  const parts = rawParams ? rawParams.split(',').map((s) => s.trim()).filter(Boolean) : [];
  const cleanParams = parts.map((p) => p.replace(/@[A-Za-z_]\w*(?:\([^)]*\))?\s*/g, '').trim()).join(',');
  const argNames = parts.map((p) => p.replace(/@[A-Za-z_]\w*(?:\([^)]*\))?\s*/g, '').split(':')[0].trim()).join(',');
  const orig = `g4_orig_${entryPoint}`;
  const out = code.replace(re, `fn ${orig}(${cleanParams})->vec4f{`);
  return `${out}\nstruct G4GbClrOut{@location(0)c:vec4f,@location(2)gb1:vec4f};\n@fragment fn ${entryPoint}(${rawParams})->G4GbClrOut{return G4GbClrOut(${orig}(${argNames}),vec4f(0.0));}`;
}

/** Octahedral normal encoder matching `g4OctEnc` in WGSL (`rgb10a2unorm` `.rg` 10+10-bit packing). */
export function encodeOctNormal10(n) {
  const len = Math.hypot(n[0], n[1], n[2]);
  const nx = len > 1e-15 ? n[0] / len : 0;
  const ny = len > 1e-15 ? n[1] / len : 1;
  const nz = len > 1e-15 ? n[2] / len : 0;
  const invL1 = 1 / Math.max(Math.abs(nx) + Math.abs(ny) + Math.abs(nz), 1e-6);
  let px = nx * invL1;
  let py = ny * invL1;
  if (nz < 0) {
    const ox = px;
    const oy = py;
    px = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    py = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
  }
  return [Math.max(0, Math.min(1, px * 0.5 + 0.5)), Math.max(0, Math.min(1, py * 0.5 + 0.5))];
}

/** Octahedral normal decoder matching `g4OctDec` in WGSL. */
export function decodeOctNormal10(e) {
  let x = e[0] * 2 - 1;
  let y = e[1] * 2 - 1;
  const z = 1 - Math.abs(x) - Math.abs(y);
  const t = Math.max(-z, 0);
  x += x >= 0 ? -t : t;
  y += y >= 0 ? -t : t;
  const len = Math.hypot(x, y, z);
  return len > 1e-15 ? [x / len, y / len, z / len] : [0, 1, 0];
}

function envBrdfAbCpu(r, nv) {
  const a = r * r;
  const a2 = a * a;
  const t = a / (nv + a);
  const x = 1 - nv;
  const x2 = x * x;
  const E = Math.max(0.05, Math.min(1, 1 - (a2 * (0.4 * nv + 0.2 * a) + 2 * t * (1 - t) * (0.1 + a)) / (1 + 0.5 * a)));
  const B = Math.min((x2 * x2 * x + 2.6 * a * x2 * x) / (1 + 80 * a2 + 5 * t * r), E);
  return [E - B, B];
}

/**
 * Pure CPU reference matching `applyGbufSsr` in `COMPOSITE_AGX_WGSL` & `TAA_WGSL` (F20 energy conservation).
 * Replaces fallback specular IBL proportionally to hit confidence without exceeding 100% reflected energy.
 */
export function evaluateEnergyConservingSsr({
  baseColor = [1, 1, 1],
  metallic = 1,
  roughness = 0.03,
  nDotV = 1,
  diffuseIbl = [0, 0, 0],
  fallbackSpecEnv = [0, 0, 0],
  ssrHitRadiance = [0, 0, 0],
  hitConfidence = 1,
  ssrStrength = 1,
} = {}) {
  const nv = Math.max(1e-4, Math.min(1, nDotV));
  const rg = Math.max(0.03, Math.min(0.98, roughness));
  const mt = Math.max(0, Math.min(1, metallic));
  const conf = Math.max(0, Math.min(1, hitConfidence * Math.max(0, Math.min(1, ssrStrength))));
  const [abX, abY] = envBrdfAbCpu(rg, nv);
  const sumAb = Math.max(abX + abY, 0.05);
  const out = [0, 0, 0];
  let skyNum = 0;
  let skyDen = 0;
  for (let c = 0; c < 3; c++) {
    const al = Math.max(0, Math.min(1, baseColor[c] ?? 0));
    const f0 = 0.04 * (1 - mt) + al * mt;
    const ms = 1 + f0 * (1 / sumAb - 1);
    const fssEss = Math.max(0, Math.min(1, (f0 * abX + abY) * ms));
    const diff = Math.max(0, 1 - fssEss) * (1 - mt) * al * Math.max(0, diffuseIbl[c] ?? 0);
    const fbSpec = Math.max(0, fallbackSpecEnv[c] ?? 0) * fssEss;
    const h = diff + fbSpec;
    const oldSpec = Math.min(fbSpec, h);
    const ssrSpec = Math.max(0, ssrHitRadiance[c] ?? 0) * fssEss;
    out[c] = Math.max(0, h - oldSpec * conf + ssrSpec * conf);
    skyNum += Math.max(0, fbSpec - oldSpec * conf);
    skyDen += fbSpec;
  }
  return {
    out,
    confidence: conf,
    oldSkyFraction: skyDen > 1e-8 ? skyNum / skyDen : 0,
  };
}

// Composite with selectable AgX / Khronos PBR Neutral / None tone mapping, triangular-PDF IGN dithering,
// indirect-only SSAO modulation, energy-conserving SSR replacement, and seamless volumetric underwater Beer-Lambert + 8-step Mie god-rays.
export const COMPOSITE_AGX_WGSL = `${COMMON_WGSL}${G0_F}
struct WaterUniforms{cascadeLengths:vec4f,waterLevel:vec4f,absorption:vec4f,scatter:vec4f,foamParams:vec4f,foamTint:vec4f,optics:vec4f,shoreBox:vec4f,swellDir:vec4f,flags:vec4u,rteUv01:vec4f,rteUv2C:vec4f,gerstPhase0:vec4f,gerstPhase1:vec4f};
@group(0)@binding(1)var hT:texture_2d<f32>;@group(0)@binding(2)var bT:texture_2d<f32>;@group(0)@binding(3)var sL:sampler;@group(0)@binding(4)var aT:texture_2d<f32>;@group(0)@binding(5)var ssrT:texture_2d<f32>;@group(0)@binding(6)var csT:texture_2d<f32>;@group(0)@binding(7)var dT:texture_depth_2d;@group(0)@binding(8)var causticT:texture_2d<f32>;@group(0)@binding(9)var<uniform>u_water:WaterUniforms;@group(0)@binding(10)var<storage,read>u_autoExp:vec4f;@group(0)@binding(11)var gb0T:texture_2d<f32>;@group(0)@binding(12)var gb1T:texture_2d<f32>;@group(0)@binding(13)var hdriEnvT:texture_2d<f32>;@group(0)@binding(14)var hdriSmp:sampler;${POST_VS}
${GBUF_SSR_WGSL}
fn edgeLuma(c:vec3f)->f32{
let l=max(dot(c,vec3f(.2126,.7152,.0722)),0.0);
return sqrt(l/(.35+l));
}
fn smoothEdges(uv:vec2f,center:vec3f,limit:vec2f)->vec3f{
let px=1./vec2f(textureDimensions(hT));
let lo=.5*px;let hi=limit-lo;
let x=vec2f(px.x,0.);let y=vec2f(0.,px.y);
let a=textureSampleLevel(hT,sL,clamp(uv-x,lo,hi),0.).rgb;
let b=textureSampleLevel(hT,sL,clamp(uv+x,lo,hi),0.).rgb;
let c=textureSampleLevel(hT,sL,clamp(uv-y,lo,hi),0.).rgb;
let d=textureSampleLevel(hT,sL,clamp(uv+y,lo,hi),0.).rgb;
let l=edgeLuma(center);let w=edgeLuma(a);let e=edgeLuma(b);let n=edgeLuma(c);let s=edgeLuma(d);
let top=max(l,max(max(w,e),max(n,s)));
let span=top-min(l,min(min(w,e),min(n,s)));
if(span<max(.035,.105*top)){return center;}
let tangent=vec2f(n-s,e-w);
let offset=px*tangent*(.82/max(length(tangent),.001));
let along=.5*(textureSampleLevel(hT,sL,clamp(uv-offset,lo,hi),0.).rgb+textureSampleLevel(hT,sL,clamp(uv+offset,lo,hi),0.).rgb);
let residual=abs(l-.25*(w+e+n+s))/span;
let weight=smoothstep(.06,.26,span);
let isolated=smoothstep(.28,.86,residual);
let filtered=mix(mix(center,along,.48),.25*(a+b+c+d),.44*isolated);
return mix(center,min(filtered,center*2.+.15),weight);
}
@fragment fn fs_composite(i:PostOut)->@location(0)vec4f{let taauUp=u_frame.postParams.y<-0.5;let dSc=select(vec2f(1.0),min(u_frame.timeInfo.zw,vec2f(1.0)),u_frame.timeInfo.zw>vec2f(1e-4));let dUv=i.uv*dSc;let hUv=select(dUv,i.uv,taauUp);let raw=textureSampleLevel(hT,sL,hUv,0.0);var h=max(raw.rgb,vec3f(0.0));let a=u_frame.modeParams.y;
if(a!=0u){if(a==8u||a==9u){return vec4f(tonemap(h*max(u_frame.renderParams.x,0.05),(u_frame.modeParams.w>>24u)&3u,i.clip.xy),1.0);}return vec4f(select(clamp(h,vec3f(0.0),vec3f(1.0)),linToSrgb(h),a==1u),1.0);}
if(u_frame.postParams.y==0. && u_frame.postParams.z==1.){h=smoothEdges(hUv,h,dSc);}
let hDim=vec2i(textureDimensions(hT));let hPx=clamp(vec2i(hUv*vec2f(hDim)),vec2i(0),max(hDim-vec2i(1),vec2i(0)));
let codeA=textureLoad(hT,hPx,0).a;
let ssrOn=u_frame.postParams.x>0.001;
let hasGb=u_frame.reserved0.x>0.5;
let gDim=vec2i(textureDimensions(gb0T));let gPx=clamp(vec2i(dUv*vec2f(gDim)),vec2i(0),max(gDim-vec2i(1),vec2i(0)));
let gb0=textureLoad(gb0T,gPx,0);let gb1=textureLoad(gb1T,gPx,0);
let isBakedGi=select(codeA<-0.05&&codeA>-0.5,codeA<=-1.5,ssrOn);
let isUnlit=codeA<-0.5&&!isBakedGi&&!(ssrOn&&hasGb&&gb1.a>0.5);
let isStrand=codeA>=31.5;
let indShare=select(select(select(clamp(codeA,0.0,1.0),clamp((-codeA-0.125)*4.0,0.0,1.0),isBakedGi),select(clamp(floor(codeA*0.5)/15.0,0.0,1.0),clamp((-floor(codeA*0.5)-30.0)/15.0,0.0,1.0),isBakedGi),ssrOn),0.35,isStrand);
if(!isUnlit){
if(!isStrand&&ssrOn&&u_frame.postParams.y<=0.001){let ssrW=clamp(codeA-floor(codeA*0.5)*2.0,0.0,1.0);let dDim=vec2i(textureDimensions(dT));let dPx=clamp(vec2i(dUv*vec2f(dDim)),vec2i(0),max(dDim-vec2i(1),vec2i(0)));let sr=textureSampleLevel(ssrT,sL,dUv,0.0);h=applyGbufSsr(h,sr,gb0,gb1,textureLoad(dT,dPx,0),i.uv,u_frame.postParams.x,ssrW);}
if((u_frame.modeParams.w&(1u<<26u))!=0u){let cs=clamp(textureSampleLevel(csT,sL,dUv,0.0).r,0.0,1.0);h*=mix(cs,1.0,indShare);}
if(u_frame.ssaoParams.x>0.5){let sa=textureSampleLevel(aT,sL,dUv,0.0);let hasGi=u_frame.ssaoParams.z>0.001;let aoF=mix(1.0,clamp(select(sa.r,sa.a,u_frame.ssaoParams.x>1.5),0.0,1.0),u_frame.ssaoParams.y);h*=mix(1.0,aoF,indShare);if(hasGi&&!isBakedGi){let giTint=select(vec3f(1.0),clamp(gb0.rgb,vec3f(0.0),vec3f(1.0))*(1.0-clamp(gb0.a,0.0,1.0)),hasGb&&gb1.a>0.5);h+=max(sa.rgb,vec3f(0.0))*giTint*u_frame.ssaoParams.z;}}
}
if(u_water.flags.x!=0u&&u_frame.camPosTime.y<u_water.waterLevel.x+0.12){
  let camSub=u_water.waterLevel.x-u_frame.camPosTime.y;
  let uwMask=smoothstep(-0.08,0.12,camSub);
  let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);
  let d0=textureLoad(dT,fp,0);let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;
  let ndc=vec2f(i.uv.x*2.0-1.0,1.0-i.uv.y*2.0);
  let rd=safeNormalize(u_frame.camFwdFov.xyz+ndc.x*u_frame.camRightNear.xyz+ndc.y*u_frame.camUpFar.xyz,vec3f(0.0,0.0,1.0));
  let fwd=safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0));
  let sceneZ=select(fpl,rzLin(d0,np,fpl),d0>1e-6);
  var rayDist=sceneZ/max(dot(rd,fwd),0.1);
  if(rd.y>0.004){rayDist=min(rayDist,max(camSub,0.04)/rd.y);}
  rayDist=min(rayDist,95.0);
  let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.6,0.7));
  let refrSn=refract(-sn,vec3f(0.0,1.0,0.0),0.75);
  let cSc=max(u_water.foamTint.w,0.1);let invL2=1.0/(max(u_water.cascadeLengths.z,0.5)*cSc);
  var hBase=h;
  if(d0>1e-6&&rayDist<40.0&&u_water.foamParams.w>0.001){
    let wpH=u_frame.invViewProj*vec4f(ndc,d0,1.0);let wp=wpH.xyz/max(wpH.w,1e-6);
    let subY=u_water.waterLevel.x-wp.y;
    if(subY>0.04){
      let eXZ=wp.xz-refrSn.xz*(subY/max(-refrSn.y,0.15));
      let cu=eXZ*invL2+u_water.rteUv2C.zw;let cLod=clamp(subY*0.16,0.0,4.5);
      let dOff=normalize(vec2f(sn.x+0.001,sn.z+0.001))*clamp(subY*0.0014,0.0008,0.0055);
      let cR=textureSampleLevel(causticT,sL,fract(cu+dOff),cLod);
      let cG=textureSampleLevel(causticT,sL,fract(cu),cLod);
      let cB=textureSampleLevel(causticT,sL,fract(cu-dOff),cLod);
      let tM=smoothstep(1.2,4.8,subY);
      let rawC=vec3f(mix(cR.r,cR.g,tM),mix(cG.r,cG.g,tM),mix(cB.r,cB.g,tM));
      let cRgb=max(mix(vec3f(rawC.g),rawC,0.32)-vec3f(0.54),vec3f(0.0));
      hBase+=max(hBase,vec3f(0.07,0.10,0.11))*(cRgb*u_water.foamParams.w*exp(-subY*0.09)*max(sn.y,0.08)*1.45);
    }
  }
  let sigma=u_water.absorption.rgb*max(u_water.absorption.w,0.12);
  let fogDist=select(rayDist,rayDist*0.38,rd.y>0.25&&d0>1e-6&&rayDist<12.0);
  let T_uw=exp(-sigma*fogDist);
  let depthAtten=exp(-sigma*max(camSub*0.45,0.0));
  let deepMarine=mix(u_water.scatter.rgb*vec3f(0.55,1.25,1.85),vec3f(0.006,0.115,0.245),0.60);
  let sunlitAqua=mix(u_water.scatter.rgb*vec3f(0.65,1.85,2.55),vec3f(0.015,0.265,0.425),0.65);
  let uwBase=mix(deepMarine,sunlitAqua,smoothstep(-0.35,0.45,rd.y));
  let uwFog=uwBase*(0.24+0.55*max(sn.y,0.10))*depthAtten*max(u_frame.sunColorAmb.rgb,vec3f(0.45))*clamp(u_frame.sunDirPower.w*0.24,0.45,1.15);
  var hUw=hBase*T_uw+uwFog*(vec3f(1.0)-T_uw);
  if(u_water.optics.z>0.001&&sn.y>0.04){
    let g=0.76;let g2=g*g;let ct=dot(rd,sn);
    let hg=(1.0-g2)/(4.0*PI*pow(max(1.0+g2-2.0*g*ct,0.04),1.5));
    let phase=mix(0.32,min(hg,3.4),0.76);
    let maxMarch=min(rayDist,26.0);let stepL=maxMarch*(1.0/12.0);
    let jit=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715))+f32(u_frame.modeParams.w&31u)*0.61803399));
    let jitOff=0.35+0.30*jit;
    var shaft=vec3f(0.0);
    for(var st=0u;st<12u;st++){
      let ts=(f32(st)+jitOff)*stepL;
      let sp=u_frame.camPosTime.xyz+rd*ts;
      let dp=max(u_water.waterLevel.x-sp.y,0.02);
      let sXZ=sp.xz-refrSn.xz*(dp/max(-refrSn.y,0.15));
      let cv=textureSampleLevel(causticT,sL,fract(sXZ*invL2+u_water.rteUv2C.zw),clamp(dp*0.26+2.1,2.0,5.2));
      let beam=pow(max(mix(cv.r,cv.g,smoothstep(1.5,5.0,dp))-0.32,0.0),1.3);
      shaft+=exp(-sigma*(ts*0.85+dp*0.75))*(beam*stepL);
    }
    let shaftTint=mix(u_frame.sunColorAmb.rgb,vec3f(0.55,0.95,1.0),0.42);
    hUw+=shaft*shaftTint*(phase*u_water.optics.z*0.095*max(u_frame.sunDirPower.w*0.32,0.40));
  }
  h=mix(h,hUw,uwMask);
}
if(u_frame.renderParams.y>0.001){h+=max(textureSampleLevel(bT,sL,hUv,0.0).rgb,vec3f(0.0))*u_frame.renderParams.y;}
let v=i.uv*2.0-1.0;let tm=(u_frame.modeParams.w>>24u)&3u;let expS=select(select(max(u_frame.renderParams.x,0.05),max(u_autoExp.x,0.05),u_autoExp.w>0.5),1.0,isUnlit);let vg=select(clamp(1.0-dot(v,v)*u_frame.renderParams.w,0.72,1.0),1.0,isUnlit);return vec4f(tonemap(h*expS*vg,tm,i.clip.xy),1.0);}`;

// Screen-space short-ray contact shadow pass along sun direction (fragment r8unorm, strictly WebGPU 1.0 legal).
export const SS_CONTACT_SHADOW_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var dT:texture_depth_2d;${POST_VS}
@fragment fn fs_contact_shadow(i:PostOut)->@location(0)f32{
let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);
let d0=textureLoad(dT,fp,0);if(d0<=1e-6){return 1.0;}
let ndc=vec2f(i.uv.x*2.0-1.0,1.0-i.uv.y*2.0);
let wpH=u_frame.invViewProj*vec4f(ndc,d0,1.0);let wp0=wpH.xyz/max(wpH.w,1e-6);
let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;let z0=rzLin(d0,np,fpl);
let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
let rayLen=clamp(z0*0.035,0.06,0.45);let jit=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715))));
for(var s=1u;s<=8u;s++){
  let t=((f32(s)-0.5+0.5*jit)/8.0)*rayLen;let p=wp0+sd*t;
  let hc=u_frame.viewProj*vec4f(p,1.0);if(hc.w<=1e-5){break;}
  let suv=vec2f((hc.x/hc.w)*0.5+0.5,0.5-(hc.y/hc.w)*0.5);
  if(suv.x<=0.002||suv.x>=0.998||suv.y<=0.002||suv.y>=0.998){break;}
  let sp=clamp(vec2i(suv*vp),vec2i(0),mx);
  if(sp.x==fp.x&&sp.y==fp.y){continue;}
  let ds=textureLoad(dT,sp,0);
  if(ds>1e-6){let rz=rzLin(hc.z/hc.w,np,fpl);let gz=rzLin(ds,np,fpl);let df=rz-gz;
  if(df>max(0.006,z0*0.0025)&&df<max(0.08,z0*0.018)){return 0.15;}}
}
return 1.0;}`;

export const SSAO_GEN_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var dT:texture_depth_2d;@group(0)@binding(2)var cT:texture_2d<f32>;@group(0)@binding(3)var sL:sampler;${POST_VS}
fn vpZ(uv:vec2f,lz:f32)->vec3f{let nd=vec2f(uv.x*2.0-1.0,1.0-uv.y*2.0);return(u_frame.camFwdFov.xyz+nd.x*u_frame.camRightNear.xyz+nd.y*u_frame.camUpFar.xyz)*lz;}
fn evalSsao(i:PostOut,gi:bool)->vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);let d0=textureLoad(dT,fp,0);if(d0<=1e-6){return vec4f(0.0,0.0,0.0,1.0);}
let iv=u_frame.viewport.zw;let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;let u0=(vec2f(fp)+0.5)*iv;let lz=rzLin(d0,np,fpl);let p0=vpZ(u0,lz);
let dL=textureLoad(dT,max(fp-vec2i(1,0),vec2i(0)),0);let dR=textureLoad(dT,min(fp+vec2i(1,0),mx),0);let dU=textureLoad(dT,max(fp-vec2i(0,1),vec2i(0)),0);let dD=textureLoad(dT,min(fp+vec2i(0,1),mx),0);
let zL=select(fpl,rzLin(dL,np,fpl),dL>1e-6);let zR=select(fpl,rzLin(dR,np,fpl),dR>1e-6);let zU=select(fpl,rzLin(dU,np,fpl),dU>1e-6);let zD=select(fpl,rzLin(dD,np,fpl),dD>1e-6);
let dx=select(p0-vpZ(u0-vec2f(iv.x,0.0),zL),vpZ(u0+vec2f(iv.x,0.0),zR)-p0,abs(zR-lz)<abs(zL-lz));
let dy=select(p0-vpZ(u0-vec2f(0.0,iv.y),zU),vpZ(u0+vec2f(0.0,iv.y),zD)-p0,abs(zD-lz)<abs(zU-lz));
var N=safeNormalize(cross(dy,dx),-u_frame.camFwdFov.xyz);if(dot(N,-p0)<0.0){N=-N;}
let wr=clamp(max(u_frame.ssaoParams.w,0.045)*clamp(lz*0.85,0.4,12.0),0.08,0.75);let invWr=1.0/max(wr,1e-4);
let sr=clamp((wr/max(lz,1e-4))*(vp.y*0.5/max(length(u_frame.camUpFar.xyz),0.1)),4.0,28.0);
let ig=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715))));
let ig2=fract(ig*17.31+0.37);let dSc=select(vec2f(1.0),min(u_frame.timeInfo.zw,vec2f(1.0)),u_frame.timeInfo.zw>vec2f(1e-4));
var occ=0.0;var bs=vec3f(0.0);
// Fast 2-slice x 2-dir x 3-step XeGTAO/SSILVB (12 depth + 4 max-horizon color fetches when GI enabled; 0 color fetches in r8unorm AO mode!).
for(var sl=0u;sl<2u;sl++){
  let ag=(f32(sl)+ig)*(PI*0.5);let dir=vec2f(cos(ag),sin(ag));
  for(var sd=0u;sd<2u;sd++){
    let sgn=select(-1.0,1.0,sd==0u);var mxH=0.0;var bSu=u0;var bBa=0.0;
    for(var st=1u;st<=3u;st++){
      let fr=(f32(st)-0.5+0.45*ig2)*(1.0/3.0);let rPx=max(1.5,sr*fr);
      let sp=clamp(fp+vec2i(round(dir*(sgn*rPx))),vec2i(0),mx);
      if(sp.x==fp.x&&sp.y==fp.y){continue;}
      let dS=textureLoad(dT,sp,0);if(dS<=1e-6){continue;}
      let su=(vec2f(sp)+0.5)*iv;let v=vpZ(su,rzLin(dS,np,fpl))-p0;let d2=dot(v,v);
      let id=inverseSqrt(max(d2,1e-8));let ds=d2*id;
      if(ds<wr*1.65){
        let sh=dot(v,N)*id;
        let rn=ds*invWr*0.6;let fo=clamp(1.0-rn*rn,0.0,1.0);
        let h=max(sh,0.0)*fo;
        if(h>mxH){mxH=h;if(gi){bSu=su;bBa=smoothstep(wr*0.15,wr*0.45,ds)*fo*sh;}}
      }
    }
    occ+=mxH;
    if(gi&&bBa>1e-4){let rc=max(textureSampleLevel(cT,sL,bSu*dSc,0.0).rgb,vec3f(0.0));bs+=rc/(1.0+dot(rc,vec3f(0.2126,0.7152,0.0722))*1.15)*bBa;}
  }
}
let ao=clamp(1.0-occ*(1.95/4.0),0.08,1.0);
return vec4f(bs*(0.42/4.0),ao);}
@fragment fn fs_ssao_gen(i:PostOut)->@location(0)vec4f{return evalSsao(i,u_frame.ssaoParams.z>0.001);}
@fragment fn fs_ssao_gen_r8(i:PostOut)->@location(0)f32{return evalSsao(i,false).a;}`;

export const SSAO_BLUR_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var sT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_depth_2d;@group(0)@binding(3)var<uniform>uB:vec4f;@group(0)@binding(4)var sL:sampler;${POST_VS}
fn evalSsaoBlur(i:PostOut,isR8:bool)->vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;let dSc=select(vec2f(1.0),min(u_frame.timeInfo.zw,vec2f(1.0)),u_frame.timeInfo.zw>vec2f(1e-4));
let d0=textureLoad(dT,clamp(vec2i(i.uv*vp),vec2i(0),mx),0);if(d0<=1e-6){return select(vec4f(0.0,0.0,0.0,1.0),vec4f(1.0),isR8);}let z0=rzLin(d0,np,fp);let iz=1.0/max(z0*0.014,0.004);
var wt=array<f32,5>(0.095,0.235,0.34,0.235,0.095);var sm=vec4f(0.0);var ws=0.0;
for(var k=-2;k<=2;k++){let su=clamp(i.uv+(uB.xy/dSc)*(f32(k)*1.6),vec2f(0.001),vec2f(0.999));let dS=textureLoad(dT,clamp(vec2i(su*vp),vec2i(0),mx),0);
let w=wt[k+2]*exp(-abs(select(fp,rzLin(dS,np,fp),dS>1e-6)-z0)*iz);sm+=textureSampleLevel(sT,sL,su*dSc,0.0)*w;ws+=w;}return sm/max(ws,1e-4);}
@fragment fn fs_ssao_blur(i:PostOut)->@location(0)vec4f{return evalSsaoBlur(i,false);}
@fragment fn fs_ssao_blur_r8(i:PostOut)->@location(0)f32{return evalSsaoBlur(i,true).r;}`;

// 1-Compute-Pass 3-Level LDS Karis Bloom (5 render passes -> 1 compute pass, 5 KB SRAM <= 16 KB, 3 write-only rgba16float <= 4 — 100% WebGPU 1.0 legal!)
export const BLOOM_WGSL = `struct BU{td:vec4f,pm:vec4f};
@group(0)@binding(0)var<uniform>u:BU;
@group(0)@binding(1)var sT:texture_2d<f32>;
@group(0)@binding(2)var sL:sampler;
@group(0)@binding(3)var dst0:texture_storage_2d<rgba16float,write>;
@group(0)@binding(4)var dst1:texture_storage_2d<rgba16float,write>;
@group(0)@binding(5)var dst2:texture_storage_2d<rgba16float,write>;
var<workgroup>sh0:array<vec3f,256>;
var<workgroup>sh1:array<vec3f,64>;
fn lm(c:vec3f)->f32{return dot(c,vec3f(0.2126,0.7152,0.0722));}
@compute @workgroup_size(16,16,1)
fn cs_bloom_down(@builtin(local_invocation_id)lid:vec3u,@builtin(workgroup_id)wid:vec3u){
  let d0=textureDimensions(dst0);let coord0=wid.xy*16u+lid.xy;let lx=lid.x;let ly=lid.y;
  var v0=vec3f(0.0);
  if(coord0.x<d0.x&&coord0.y<d0.y){
    let uv=(vec2f(coord0)+vec2f(0.5))/vec2f(d0);let d=u.td.xy*0.75;
    let c0=max(textureSampleLevel(sT,sL,uv+vec2f(-d.x,-d.y),0.0).rgb,vec3f(0.0));
    let c1=max(textureSampleLevel(sT,sL,uv+vec2f(d.x,-d.y),0.0).rgb,vec3f(0.0));
    let c2=max(textureSampleLevel(sT,sL,uv+vec2f(-d.x,d.y),0.0).rgb,vec3f(0.0));
    let c3=max(textureSampleLevel(sT,sL,uv+vec2f(d.x,d.y),0.0).rgb,vec3f(0.0));
    let w0=1.0/(1.0+lm(c0));let w1=1.0/(1.0+lm(c1));let w2=1.0/(1.0+lm(c2));let w3=1.0/(1.0+lm(c3));
    let c=(c0*w0+c1*w1+c2*w2+c3*w3)/max(w0+w1+w2+w3,1e-4);
    let br=max(c.r,max(c.g,c.b));let k=max(u.pm.x*u.pm.y,1e-4);let sf=clamp(br-u.pm.x+k,0.0,2.0*k);
    v0=min(c*clamp(max((sf*sf)/(4.0*k),br-u.pm.x)/max(br,1e-4),0.0,1.0),vec3f(18.0));
    textureStore(dst0,coord0,vec4f(v0,1.0));
  }
  sh0[ly*16u+lx]=v0;workgroupBarrier();
  if(lx<8u&&ly<8u){
    let c1=wid.xy*8u+vec2u(lx,ly);let d1=textureDimensions(dst1);let i0=(ly*2u)*16u+lx*2u;
    let v1=0.25*(sh0[i0]+sh0[i0+1u]+sh0[i0+16u]+sh0[i0+17u]);
    if(c1.x<d1.x&&c1.y<d1.y){textureStore(dst1,c1,vec4f(v1,1.0));}
    sh1[ly*8u+lx]=v1;
  }
  workgroupBarrier();
  if(lx<4u&&ly<4u){
    let c2=wid.xy*4u+vec2u(lx,ly);let d2=textureDimensions(dst2);let i0=(ly*2u)*8u+lx*2u;
    let v2=0.25*(sh1[i0]+sh1[i0+1u]+sh1[i0+8u]+sh1[i0+9u]);
    if(c2.x<d2.x&&c2.y<d2.y){textureStore(dst2,c2,vec4f(v2,1.0));}
  }
}`;
export const BLOOM_UP_WGSL = `struct BU{td:vec4f,pm:vec4f};
@group(0)@binding(0)var<uniform>u:BU;
@group(0)@binding(1)var b0T:texture_2d<f32>;
@group(0)@binding(2)var b1T:texture_2d<f32>;
@group(0)@binding(3)var b2T:texture_2d<f32>;
@group(0)@binding(4)var sLU:sampler;
@group(0)@binding(5)var dstOut:texture_storage_2d<rgba16float,write>;
fn tent5(t:texture_2d<f32>,uv:vec2f,o:vec2f)->vec3f{
  let lo=vec2f(0.001);let hi=vec2f(0.999);
  return(textureSampleLevel(t,sLU,uv,0.0).rgb*4.0+textureSampleLevel(t,sLU,clamp(uv+vec2f(-o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(t,sLU,clamp(uv+vec2f(o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(t,sLU,clamp(uv+vec2f(-o.x,o.y),lo,hi),0.0).rgb+textureSampleLevel(t,sLU,clamp(uv+vec2f(o.x,o.y),lo,hi),0.0).rgb)*0.125;
}
@compute @workgroup_size(16,16,1)
fn cs_bloom_up(@builtin(global_invocation_id)gid:vec3u){
  let dOut=textureDimensions(dstOut);
  if(gid.x>=dOut.x||gid.y>=dOut.y){return;}
  let uv=(vec2f(gid.xy)+vec2f(0.5))/vec2f(dOut);
  let c0=tent5(b0T,uv,u.td.xy*1.25);
  let c1=tent5(b1T,uv,u.td.zw*1.35);
  let c2=tent5(b2T,uv,u.pm.xy*1.45);
  textureStore(dstOut,gid.xy,vec4f(max(c0*0.24+c1*0.42+c2*0.34,vec3f(0.0)),1.0));
}`;

export const SSR_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var cT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_depth_2d;@group(0)@binding(3)var sL:sampler;@group(0)@binding(4)var gb0T:texture_2d<f32>;@group(0)@binding(5)var gb1T:texture_2d<f32>;${POST_VS}
${GBUF_OCT_DEC_WGSL}
fn unpW(uv:vec2f,dz:f32)->vec3f{let h=u_frame.invViewProj*vec4f(uv.x*2.0-1.0,1.0-uv.y*2.0,dz,1.0);return h.xyz/max(h.w,1e-6);}
fn prjS(wp:vec3f)->vec3f{let h=u_frame.viewProj*vec4f(wp,1.0);let iw=1.0/max(h.w,1e-6);return vec3f(h.x*iw*0.5+0.5,0.5-h.y*iw*0.5,h.z*iw);}
@fragment fn fs_ssr(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);
let d0=textureLoad(dT,fp,0);if(d0<=1e-6){return vec4f(0.0);}
let gDim=vec2i(textureDimensions(gb1T));let gPx=clamp(fp,vec2i(0),max(gDim-vec2i(1),vec2i(0)));
let gb1=textureLoad(gb1T,gPx,0);let useGb=u_frame.reserved0.x>0.5&&gb1.a>0.5;
let c0=textureLoad(cT,fp,0);let isUnlitSsr=!useGb&&c0.a<-0.5&&c0.a>-1.5;let ssrW=select(clamp(c0.a-floor(c0.a*0.5)*2.0,0.0,1.0),0.0,isUnlitSsr);
let gbRough=clamp(gb1.b,0.03,0.98);let roughFade=1.0-smoothstep(0.08,0.55,gbRough);
if(useGb){if(roughFade<0.01){return vec4f(0.0);}}else if(ssrW<0.02){return vec4f(0.0);}
let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;let z0=rzLin(d0,np,fpl);
let iv=u_frame.viewport.zw;let u0=(vec2f(fp)+0.5)*iv;let wp0=unpW(u0,d0);
let V=safeNormalize(u_frame.camPosTime.xyz-wp0,vec3f(0.0,0.0,1.0));
var N:vec3f;var edgeGuard=1.0;var curvGuard=1.0;
if(useGb){
  N=g4OctDec(gb1.rg);if(dot(N,V)<0.0){N=-N;}
}else{
  let dL=textureLoad(dT,max(fp-vec2i(1,0),vec2i(0)),0);let dR=textureLoad(dT,min(fp+vec2i(1,0),mx),0);let dU=textureLoad(dT,max(fp-vec2i(0,1),vec2i(0)),0);let dD=textureLoad(dT,min(fp+vec2i(0,1),mx),0);
  let zL=select(fpl,rzLin(dL,np,fpl),dL>1e-6);let zR=select(fpl,rzLin(dR,np,fpl),dR>1e-6);let zU=select(fpl,rzLin(dU,np,fpl),dU>1e-6);let zD=select(fpl,rzLin(dD,np,fpl),dD>1e-6);
  let dZx=min(abs(zR-z0),abs(zL-z0));let dZy=min(abs(zD-z0),abs(zU-z0));
  edgeGuard=1.0-smoothstep(max(z0*0.015,0.012),max(z0*0.055,0.05),max(dZx,dZy));if(edgeGuard<0.02){return vec4f(0.0);}
  let wpL=unpW(u0-vec2f(iv.x,0.0),dL);let wpR=unpW(u0+vec2f(iv.x,0.0),dR);let wpU=unpW(u0-vec2f(0.0,iv.y),dU);let wpD=unpW(u0+vec2f(0.0,iv.y),dD);
  let dx=select(wp0-wpL,wpR-wp0,abs(zR-z0)<abs(zL-z0));
  let dy=select(wp0-wpU,wpD-wp0,abs(zD-z0)<abs(zU-z0));
  N=safeNormalize(cross(dy,dx),V);if(dot(N,V)<0.0){N=-N;}
  let dL3=textureLoad(dT,max(fp-vec2i(3,0),vec2i(0)),0);let dR3=textureLoad(dT,min(fp+vec2i(3,0),mx),0);let dU3=textureLoad(dT,max(fp-vec2i(0,3),vec2i(0)),0);let dD3=textureLoad(dT,min(fp+vec2i(0,3),mx),0);
  let wpL3=unpW(u0-vec2f(iv.x*3.0,0.0),dL3);let wpR3=unpW(u0+vec2f(iv.x*3.0,0.0),dR3);let wpU3=unpW(u0-vec2f(0.0,iv.y*3.0),dU3);let wpD3=unpW(u0+vec2f(0.0,iv.y*3.0),dD3);
  let stepX=max(length(dx),1e-4)*3.0;let stepY=max(length(dy),1e-4)*3.0;
  let devX=min(abs(dot(wpR3-wp0,N)),abs(dot(wpL3-wp0,N)))/stepX;
  let devY=min(abs(dot(wpD3-wp0,N)),abs(dot(wpU3-wp0,N)))/stepY;
  curvGuard=1.0-smoothstep(0.025,0.095,max(devX,devY));if(curvGuard<0.02){return vec4f(0.0);}
}
let R=reflect(-V,N);let awayFade=1.0-smoothstep(0.55,0.92,dot(R,V));if(awayFade<0.02){return vec4f(0.0);}
let camD=length(u_frame.camPosTime.xyz-wp0);let rLen=clamp(camD*2.2,6.0,64.0);
let pStart=wp0+N*max(camD*0.008,0.025);
let tMin=max(camD*0.032,0.14);let rSpan=max(rLen-tMin,1.0);
let tJit=select(0.0,f32(u_frame.modeParams.w&15u)*0.61803399,u_frame.postParams.y>0.001);
let j0=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715)))+tJit);
let jAmp=select(0.28,0.60,u_frame.postParams.y>0.001);
var hit=false;var hitUv=vec2f(0.0);var tPrev=tMin;var tCur=tMin;
for(var st=0u;st<32u;st++){let f=(f32(st)+0.38+jAmp*j0)*(1.0/32.0);let t=tMin+(f*0.35+f*f*0.65)*rSpan;let sp=prjS(pStart+R*t);
if(sp.x<=0.002||sp.x>=0.998||sp.y<=0.002||sp.y>=0.998||sp.z<=1e-5||sp.z>=0.9999){break;}
let sz=textureLoad(dT,clamp(vec2i(sp.xy*vp),vec2i(0),mx),0);
if(sz>1e-6){let rz=rzLin(sp.z,np,fpl);let gz=rzLin(sz,np,fpl);let diff=rz-gz;let thk=max(0.22,gz*0.055+t*0.03);
if(diff>0.0&&diff<thk){tCur=t;hit=true;hitUv=sp.xy;break;}}
tPrev=t;}
if(!hit){return vec4f(0.0);}
var lo=tPrev;var hi=tCur;
for(var bi=0u;bi<5u;bi++){let md=0.5*(lo+hi);let sp=prjS(pStart+R*md);let sz=textureLoad(dT,clamp(vec2i(sp.xy*vp),vec2i(0),mx),0);
let rz=rzLin(sp.z,np,fpl);let gz=select(fpl,rzLin(sz,np,fpl),sz>1e-6);
if(rz>=gz){hi=md;hitUv=sp.xy;}else{lo=md;}}
let edge=smoothstep(0.0,0.12,min(min(hitUv.x,1.0-hitUv.x),min(hitUv.y,1.0-hitUv.y)));
let distFade=1.0-smoothstep(0.75,1.0,tCur/max(rLen,1e-4));
let rawHit=clamp(textureSampleLevel(cT,sL,hitUv*select(vec2f(1.0),min(u_frame.timeInfo.zw,vec2f(1.0)),u_frame.timeInfo.zw>vec2f(1e-4)),0.0).rgb,vec3f(0.0),vec3f(24.0));
if(useGb){return vec4f(rawHit,clamp(edge*distFade*awayFade*roughFade,0.0,1.0));}
let fres=0.18+0.82*pow(clamp(1.0-max(dot(N,V),0.0),0.0,1.0),4.0);
let cPeak=max(c0.r,max(c0.g,c0.b));
let cTint=select(vec3f(1.0),clamp(c0.rgb/max(cPeak,0.05),vec3f(0.32),vec3f(1.0)),cPeak>0.015);
let metalTint=mix(vec3f(1.0),cTint,smoothstep(0.34,0.72,ssrW));
return vec4f(min(rawHit,vec3f(14.0))*metalTint,clamp(edge*distFade*awayFade*edgeGuard*curvGuard*fres*ssrW,0.0,1.0));}`;

// Separable depth-guided confidence-weighted bilateral filter for half-res SSR (silky smooth even with TAA off, 0 silhouette bleed, fast empty-pixel early-out!).
export const SSR_BLUR_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var sT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_depth_2d;@group(0)@binding(3)var<uniform>uB:vec4f;@group(0)@binding(4)var sL:sampler;${POST_VS}
@fragment fn fs_ssr_blur(i:PostOut)->@location(0)vec4f{
// DRS: i.uv spans the active viewport; sample the half-res SSR target inside its DRS sub-rect (su*dSc) with texel-sized taps (uB/dSc).
let dSc=select(vec2f(1.0),min(u_frame.timeInfo.zw,vec2f(1.0)),u_frame.timeInfo.zw>vec2f(1e-4));let oS=uB.xy/dSc;
let s0=textureSampleLevel(sT,sL,i.uv*dSc,0.0);
let sL1=textureSampleLevel(sT,sL,clamp(i.uv-oS*1.35,vec2f(0.001),vec2f(0.999))*dSc,0.0);
let sR1=textureSampleLevel(sT,sL,clamp(i.uv+oS*1.35,vec2f(0.001),vec2f(0.999))*dSc,0.0);
if(s0.a+sL1.a+sR1.a<=0.001){return vec4f(0.0);}
let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;
let d0=textureLoad(dT,clamp(vec2i(i.uv*vp),vec2i(0),mx),0);if(d0<=1e-6){return vec4f(0.0);}
let z0=rzLin(d0,np,fp);let iz=1.0/max(z0*0.022,0.008);
var cSum=s0.rgb*(0.32*s0.a);var cW=0.32*s0.a;var aSum=cW;var wSum=0.32;
let sL2=textureSampleLevel(sT,sL,clamp(i.uv-oS*2.7,vec2f(0.001),vec2f(0.999))*dSc,0.0);
let sR2=textureSampleLevel(sT,sL,clamp(i.uv+oS*2.7,vec2f(0.001),vec2f(0.999))*dSc,0.0);
var taps=array<vec4f,4>(sL2,sL1,sR1,sR2);
var offs=array<f32,4>(-2.7,-1.35,1.35,2.7);
var wts=array<f32,4>(0.10,0.24,0.24,0.10);
for(var t=0u;t<4u;t++){
  let s=taps[t];
  if(s.a<=0.001&&s0.a<=0.001){wSum+=wts[t];continue;}
  let su=clamp(i.uv+oS*offs[t],vec2f(0.001),vec2f(0.999));
  let dS=textureLoad(dT,clamp(vec2i(su*vp),vec2i(0),mx),0);
  let zS=select(fp,rzLin(dS,np,fp),dS>1e-6);
  let w=wts[t]*exp(-abs(zS-z0)*iz);
  let cw=w*s.a;
  cSum+=s.rgb*cw;cW+=cw;aSum+=cw;wSum+=w;
}
return vec4f(select(vec3f(0.0),cSum/max(cW,1e-5),cW>1e-5),clamp(aSum/max(wSum,1e-4),0.0,1.0));}`;

// Fixed TAA: zero double-jitter + single ssrT fetch + fused AO/SSGI/bloom taaComp MRT (`26.04`) + DRS sub-rect support!
export const TAA_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var curT:texture_2d<f32>;@group(0)@binding(2)var histT:texture_2d<f32>;@group(0)@binding(3)var dT:texture_depth_2d;@group(0)@binding(4)var ssrT:texture_2d<f32>;@group(0)@binding(5)var sL:sampler;@group(0)@binding(6)var aT:texture_2d<f32>;@group(0)@binding(7)var bT:texture_2d<f32>;@group(0)@binding(8)var gb0T:texture_2d<f32>;@group(0)@binding(9)var gb1T:texture_2d<f32>;@group(0)@binding(10)var hdriEnvT:texture_2d<f32>;@group(0)@binding(11)var hdriSmp:sampler;${POST_VS}
${GBUF_SSR_WGSL}
fn rgbToYCoCg(c:vec3f)->vec3f{return vec3f(0.25*c.r+0.5*c.g+0.25*c.b,0.5*c.r-0.5*c.b,-0.25*c.r+0.5*c.g-0.25*c.b);}
fn yCoCgToRgb(y:vec3f)->vec3f{return max(vec3f(y.x+y.y-y.z,y.x+y.z,y.x-y.y-y.z),vec3f(0.0));}
fn tMap(c:vec3f)->vec3f{return c/(1.0+dot(c,vec3f(0.2126,0.7152,0.0722)));}
fn tInv(c:vec3f)->vec3f{return c/max(1.0-dot(c,vec3f(0.2126,0.7152,0.0722)),0.005);}
fn sampleCatmullRom(uv:vec2f,sz:vec2f,iv:vec2f)->vec3f{
let sp=uv*sz;let tc=floor(sp-0.5)+0.5;let f=sp-tc;let f2=f*f;let f3=f2*f;
let w0=f2-0.5*(f3+f);let w1=1.5*f3-2.5*f2+1.0;let w3=0.5*(f3-f2);let w2=1.0-w0-w1-w3;
let w12=w1+w2;let t0=(tc-1.0)*iv;let t3=(tc+2.0)*iv;let t12=(tc+w2/max(w12,vec2f(1e-5)))*iv;
var o=vec3f(0.0);
o+=textureSampleLevel(histT,sL,vec2f(t12.x,t0.y),0.0).rgb*(w12.x*w0.y);
o+=textureSampleLevel(histT,sL,vec2f(t0.x,t12.y),0.0).rgb*(w0.x*w12.y);
o+=textureSampleLevel(histT,sL,vec2f(t12.x,t12.y),0.0).rgb*(w12.x*w12.y);
o+=textureSampleLevel(histT,sL,vec2f(t3.x,t12.y),0.0).rgb*(w3.x*w12.y);
o+=textureSampleLevel(histT,sL,vec2f(t12.x,t3.y),0.0).rgb*(w12.x*w3.y);
return max(o/max(w12.x*w0.y+w0.x*w12.y+w12.x*w12.y+w3.x*w12.y+w12.x*w3.y,1e-4),vec3f(0.0));}
fn evalTaa(i:PostOut)->vec4f{let vp=u_frame.viewport.xy;let iv=u_frame.viewport.zw;let dSc=select(vec2f(1.0),min(u_frame.timeInfo.zw,vec2f(1.0)),u_frame.timeInfo.zw>vec2f(1e-4));let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.clip.xy),vec2i(0),mx);
let cRaw=textureLoad(curT,fp,0);var cur=max(cRaw.rgb,vec3f(0.0));
var ssrConf=0.0;var ssrFbSpec=vec3f(0.0);var ssrNewSpec=vec3f(0.0);var ssrUseGb=false;var ssrRawRgb=vec3f(0.0);
let d0C=textureLoad(dT,fp,0);
if(u_frame.postParams.x>0.001&&cRaw.a<31.5){let gDim=vec2i(textureDimensions(gb0T));let gPx=clamp(fp,vec2i(0),max(gDim-vec2i(1),vec2i(0)));let gb0=textureLoad(gb0T,gPx,0);let gb1=textureLoad(gb1T,gPx,0);let hasGbSsr=u_frame.reserved0.x>0.5&&gb1.a>0.5;if(hasGbSsr||cRaw.a>=-0.5||cRaw.a<=-1.5){let ssrW=clamp(cRaw.a-floor(cRaw.a*0.5)*2.0,0.0,1.0);let sr=textureSampleLevel(ssrT,sL,i.uv*dSc,0.0);ssrConf=clamp(sr.a*clamp(u_frame.postParams.x,0.0,1.0),0.0,1.0);ssrRawRgb=max(sr.rgb,vec3f(0.0));cur=applyGbufSsr(cur,sr,gb0,gb1,d0C,(vec2f(fp)+0.5)*iv,u_frame.postParams.x,ssrW);if(ssrConf>0.0005&&hasGbSsr&&d0C>1e-6){let sp=evalGbufSpecPair(sr,gb0,gb1,d0C,(vec2f(fp)+0.5)*iv);ssrFbSpec=sp[0];ssrNewSpec=sp[1];ssrUseGb=true;}else if(ssrW<0.02){ssrConf=0.0;}}}
if(u_frame.postParams.y>=0.99||u_frame.modeParams.y!=0u){return vec4f(cur,cRaw.a);}
var bestD=d0C;var bestP=fp;
let d00=clamp(fp+vec2i(-1,-1),vec2i(0),mx);let z00=textureLoad(dT,d00,0);if(z00>bestD){bestD=z00;bestP=d00;}
let d10=clamp(fp+vec2i(1,-1),vec2i(0),mx);let z10=textureLoad(dT,d10,0);if(z10>bestD){bestD=z10;bestP=d10;}
let d01=clamp(fp+vec2i(-1,1),vec2i(0),mx);let z01=textureLoad(dT,d01,0);if(z01>bestD){bestD=z01;bestP=d01;}
let d11=clamp(fp+vec2i(1,1),vec2i(0),mx);let z11=textureLoad(dT,d11,0);if(z11>bestD){bestD=z11;bestP=d11;}
let uCur=(vec2f(fp)+0.5)*iv;let uBest=(vec2f(bestP)+0.5)*iv;
let ndcBest=vec2f(uBest.x*2.0-1.0,1.0-uBest.y*2.0);
let wpH=u_frame.invViewProj*vec4f(ndcBest,max(bestD,1e-6),1.0);
let prevH=u_frame.prevViewProj*vec4f(wpH.xyz/max(wpH.w,1e-6),1.0);
let pBest=vec2f((prevH.x/max(prevH.w,1e-6))*0.5+0.5,0.5-(prevH.y/max(prevH.w,1e-6))*0.5);
let uBestUnj=uBest-vec2f(u_frame.postParams.z*0.5,-u_frame.postParams.w*0.5);
let pUv=uCur+(pBest-uBestUnj);
if(prevH.w<=1e-5||pUv.x<=0.001||pUv.x>=0.999||pUv.y<=0.001||pUv.y>=0.999){return vec4f(cur,cRaw.a);}
let yc0=rgbToYCoCg(tMap(cur));var m1=yc0;var m2=yc0*yc0;
for(var oy=-1;oy<=1;oy++){for(var ox=-1;ox<=1;ox++){if(ox==0&&oy==0){continue;}let q=clamp(fp+vec2i(ox,oy),vec2i(0),mx);var s=max(textureLoad(curT,q,0).rgb,vec3f(0.0));
if(ssrConf>0.0005){if(ssrUseGb){s=max(s-min(ssrFbSpec,s)*ssrConf+ssrNewSpec*ssrConf,vec3f(0.0));}else{s=max(mix(s,ssrRawRgb,ssrConf),vec3f(0.0));}}
let yc=rgbToYCoCg(tMap(s));m1+=yc;m2+=yc*yc;}}
m1*=1.0/9.0;let sig=sqrt(max(m2*(1.0/9.0)-m1*m1,vec3f(0.0)));let mnC=m1-sig*1.25;let mxC=m1+sig*1.25;
let hDim=vec2f(textureDimensions(histT));
let hPx=clamp(vec2i(pUv*dSc*hDim),vec2i(0),max(vec2i(hDim)-vec2i(1),vec2i(0)));
let histA=textureLoad(histT,hPx,0).a;
let curStrand=cRaw.a>=31.5;let histStrand=histA>=32.5;
let pixMove=length((pUv-uCur)*vp);
let strandHold=(curStrand||histStrand)&&pixMove<1.5;
let histRgb=sampleCatmullRom(pUv*dSc,hDim,1.0/max(hDim,vec2f(1.0)));
let histBil=max(textureSampleLevel(histT,sL,pUv*dSc,0.0).rgb,vec3f(0.0));
let histC=yCoCgToRgb(clamp(rgbToYCoCg(tMap(histRgb)),mnC,mxC));
let curM=tMap(cur);let taaW=clamp(u_frame.postParams.y,0.04,0.5);
let blended=select(tInv(mix(histC,curM,taaW)),mix(histBil,cur,clamp(taaW,0.06,0.12)),strandHold);
let outA=select(select(cRaw.a,histA-1.0,histStrand&&pixMove<1.5),160.0,curStrand);
return vec4f(max(blended,vec3f(0.0)),outA);}
@fragment fn fs_taa(i:PostOut)->@location(0)vec4f{return evalTaa(i);}
struct TaaCompOut{@location(0)hist:vec4f,@location(1)out:vec4f};
@fragment fn fs_taa_composite(i:PostOut)->TaaCompOut{
let h=evalTaa(i);var col=h.rgb;let ssrOn=u_frame.postParams.x>0.001;let hasGb=u_frame.reserved0.x>0.5;
let gDim=vec2i(textureDimensions(gb0T));let gPx=clamp(vec2i(i.clip.xy),vec2i(0),max(gDim-vec2i(1),vec2i(0)));
let gb0=textureLoad(gb0T,gPx,0);let gb1=textureLoad(gb1T,gPx,0);
let isBakedGi=select(h.a<-0.05&&h.a>-0.5,h.a<=-1.5,ssrOn);
let isUnlit=h.a<-0.5&&!isBakedGi&&!(ssrOn&&hasGb&&gb1.a>0.5);let isStrand=h.a>=31.5;
let indShare=select(select(select(clamp(h.a,0.0,1.0),clamp((-h.a-0.125)*4.0,0.0,1.0),isBakedGi),select(clamp(floor(h.a*0.5)/15.0,0.0,1.0),clamp((-floor(h.a*0.5)-30.0)/15.0,0.0,1.0),isBakedGi),ssrOn),0.35,isStrand);
if(!isUnlit&&u_frame.ssaoParams.x>0.5){let sa=textureSampleLevel(aT,sL,i.uv,0.0);let hasGi=u_frame.ssaoParams.z>0.001;let aoF=mix(1.0,clamp(select(sa.r,sa.a,u_frame.ssaoParams.x>1.5),0.0,1.0),u_frame.ssaoParams.y);col*=mix(1.0,aoF,indShare);if(hasGi&&!isBakedGi){let giTint=select(vec3f(1.0),clamp(gb0.rgb,vec3f(0.0),vec3f(1.0))*(1.0-clamp(gb0.a,0.0,1.0)),hasGb&&gb1.a>0.5);col+=max(sa.rgb,vec3f(0.0))*giTint*u_frame.ssaoParams.z;}}
if(u_frame.renderParams.y>0.001){col+=max(textureSampleLevel(bT,sL,i.uv,0.0).rgb,vec3f(0.0))*u_frame.renderParams.y;}
let v=i.uv*2.0-1.0;let vg=select(clamp(1.0-dot(v,v)*u_frame.renderParams.w,0.72,1.0),1.0,isUnlit);let expS=select(max(u_frame.renderParams.x,0.05),1.0,isUnlit);
return TaaCompOut(h,vec4f(tonemap(col*expS*vg,(u_frame.modeParams.w>>24u)&3u,i.clip.xy),1.0));}`;
