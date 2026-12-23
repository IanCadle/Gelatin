// @gelatin/engine/gpu/ssss — Lazy Stencil-Masked Skin-Only Depth-Equal Jimenez (2015) Separable SSS
// Zero bytes in eager @gelatin/engine/gpu boot bundle; zero passes, zero VRAM, & zero opaque-pipeline changes when `ssss` is off!
// Architecture (`#714` + Wave 1 GE-047/048/049):
//   1. `hdr-opaque` runs unchanged (1 color target, intact GPURenderBundles).
//   2. Under MSAA (>1x): Pass 0 (`ssss-msaa-stencil-mark`) writes hardware-exact `depthCompare: 'equal'` `stencil = 1`
//      on visible skin samples directly in the MSAA depth-stencil buffer, then resolves bit 0 into 1x `rt.tdv`,
//      guaranteeing occluded skin behind foreground geometry can never bleed through under MSAA.
//   3. Pass 1 (`ssss-diffuse-prepass`): skin-only pass (`depthCompare: 'equal'` at 1x writing `stencil = 1`, or
//      `stencilCompare: 'equal'` + `depthCompare: 'greater-equal'` at MSAA against the resolved MSAA skin stencil)
//      outputs diffuse irradiance `D = max(total - specular, 0)` into `rt.ssssDiff` (`rgba16float`) and additive
//      thin-tissue backlit transmission (using vertex `thickness` / material `sss` & `absorption`) into `rt.h`.
//      `rt.ssssDiff.a` bit-exact `f16` encoding (`[0..2017] <= 2048`):
//        - `0.0`: non-skin background (`stencil == 0`)
//        - `1.0`: skin pixel with zero scatter (`fo.sss == 0`, `ssssRadius == 0`, or `ssssStrength == 0`; razor-sharp)
//        - `2.0 + rQ * 32.0 + sQ`: `rQ in [0..62]` (6-bit log2 per-material × per-pixel radius in `[0.0005m..0.50m]`),
//          `sQ in [1..31]` (5-bit per-material × per-pixel strength in `[1/31..1.0]`).
//   4. Pass 2 (`ssss-blur-h`): 9-tap Jimenez depth + view-normal bilateral horizontal blur (`stencil == 1`, `rt.ssssDiff -> rt.ssssTmp`).
//   5. Pass 3 (`ssss-blur-v-composite`): 9-tap vertical blur + signed additive delta `(blur(D) - D) * matStrength` onto `rt.h` (`stencil == 1`).
import { traitBits, traitConstants, filterStageConstants } from './pbr-include.mjs';
import { bindPipelineGroups23 } from './pipelines.mjs';
import { patchPreSkinVertexScalarWgsl, VB_PRESKIN, VB_PRESKIN_SCALAR, VB_PRESKIN_MASK } from './pre-skin.mjs';

const KHR_EXT_BIT = traitBits({ KHR_EXT: true });
const TRIM_FS_RE = /^fs_(pbr|sky|meshlet|glass|wboit_accum|shadow_catcher)/;
const SKIN_TO_BASE = { pSO: 'pO', pSOCW: 'pOCW', pSC: 'pC', pSD: 'pD', pSCCW: 'pCCW', pSDCW: 'pDCW' };

const SSSS_DECL = 'struct G4SsssOut{@location(0)diff:vec4f,@location(1)back:vec4f};var<private> g4_spAcc:vec3f;var<private> g4_lastSp:vec3f;var<private> g4_thinBack:vec3f;';

// Shared 9-tap Jimenez (2015) normalized RGB separable skin diffusion kernel with per-material radius/strength decoding
// and depth + reconstructed view-normal bilateral edge stopping (0 extra MRT targets, 100% baseline WebGPU 1.0!).
const SSSS_COMMON_WGSL = `struct SsssParams{
  dirRadius:vec4f,  // xy = blur axis (1,0) or (0,1), z = maxWorldRadius (m), w = maxStrength
  projParams:vec4f, // x = near, y = far, z = invTanHalfFov, w = aspect
  vpParams:vec4f,   // x = drsScaleX, y = drsScaleY, z = depthFalloff, w = 0
};
@group(0)@binding(0)var<uniform>u_ssss:SsssParams;
@group(0)@binding(1)var srcTex:texture_2d<f32>;
@group(0)@binding(2)var origTex:texture_2d<f32>;
@group(0)@binding(3)var depthTex:texture_depth_2d;
@group(0)@binding(4)var ssssSmp:sampler;
struct VsOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_ssss(@builtin(vertex_index)v:u32)->VsOut{
  let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;
  return VsOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}
fn linDepth(z:f32)->f32{
  let n=u_ssss.projParams.x;let fa=u_ssss.projParams.y;
  return (fa*n)/max(n+z*(fa-n),1e-6);
}
fn viewPosAt(uv:vec2f,d:f32)->vec3f{
  let vUv=uv/max(u_ssss.vpParams.xy,vec2f(1e-4));
  let ndc=vec2f(vUv.x*2.0-1.0,1.0-vUv.y*2.0);
  let th=1.0/max(u_ssss.projParams.z,1e-4);
  return vec3f(ndc.x*u_ssss.projParams.w*th*d,ndc.y*th*d,-d);
}
fn orientN(c:vec3f,vC:vec3f)->vec3f{
  let l2=dot(c,c);
  var n=select(vec3f(0.0,0.0,1.0),c*inverseSqrt(max(l2,1e-12)),l2>1e-12);
  if(dot(n,-vC)<0.0){n=-n;}
  return n;
}
fn depthNormalAt(px:vec2i,dim:vec2f)->vec3f{
  let mx=vec2i(dim)-vec2i(1);
  let pC=clamp(px,vec2i(0),mx);
  let pL=clamp(px-vec2i(1,0),vec2i(0),mx);
  let pR=clamp(px+vec2i(1,0),vec2i(0),mx);
  let pU=clamp(px-vec2i(0,1),vec2i(0),mx);
  let pD=clamp(px+vec2i(0,1),vec2i(0),mx);
  let invD=vec2f(1.0)/max(dim,vec2f(1.0));
  let zC=linDepth(textureLoad(depthTex,pC,0));
  let zL=linDepth(textureLoad(depthTex,pL,0));
  let zR=linDepth(textureLoad(depthTex,pR,0));
  let zU=linDepth(textureLoad(depthTex,pU,0));
  let zD=linDepth(textureLoad(depthTex,pD,0));
  let vC=viewPosAt((vec2f(pC)+vec2f(0.5))*invD,zC);
  let dX=select(vC-viewPosAt((vec2f(pL)+vec2f(0.5))*invD,zL),viewPosAt((vec2f(pR)+vec2f(0.5))*invD,zR)-vC,abs(zR-zC)<abs(zL-zC));
  let dY=select(vC-viewPosAt((vec2f(pU)+vec2f(0.5))*invD,zU),viewPosAt((vec2f(pD)+vec2f(0.5))*invD,zD)-vC,abs(zD-zC)<abs(zU-zC));
  return orientN(cross(dY,dX),vC);
}
fn depthCreaseDot(px:vec2i,dim:vec2f,nRef:vec3f)->f32{
  let mx=vec2i(dim)-vec2i(1);
  let pC=clamp(px,vec2i(0),mx);
  let pL=clamp(px-vec2i(1,0),vec2i(0),mx);
  let pR=clamp(px+vec2i(1,0),vec2i(0),mx);
  let pU=clamp(px-vec2i(0,1),vec2i(0),mx);
  let pD=clamp(px+vec2i(0,1),vec2i(0),mx);
  let invD=vec2f(1.0)/max(dim,vec2f(1.0));
  let zC=linDepth(textureLoad(depthTex,pC,0));
  let zL=linDepth(textureLoad(depthTex,pL,0));
  let zR=linDepth(textureLoad(depthTex,pR,0));
  let zU=linDepth(textureLoad(depthTex,pU,0));
  let zD=linDepth(textureLoad(depthTex,pD,0));
  let vC=viewPosAt((vec2f(pC)+vec2f(0.5))*invD,zC);
  let dXL=vC-viewPosAt((vec2f(pL)+vec2f(0.5))*invD,zL);
  let dXR=viewPosAt((vec2f(pR)+vec2f(0.5))*invD,zR)-vC;
  let dYU=vC-viewPosAt((vec2f(pU)+vec2f(0.5))*invD,zU);
  let dYD=viewPosAt((vec2f(pD)+vec2f(0.5))*invD,zD)-vC;
  let dX=select(dXL,dXR,abs(zR-zC)<abs(zL-zC));
  let dY=select(dYU,dYD,abs(zD-zC)<abs(zU-zC));
  let zTol=max(zC*0.08,0.02);
  var md=max(dot(nRef,orientN(cross(dY,dX),vC)),0.0);
  if(textureLoad(srcTex,pL,0).a>=1.5&&abs(zL-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dY,dXL),vC)),0.0));}
  if(textureLoad(srcTex,pR,0).a>=1.5&&abs(zR-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dY,dXR),vC)),0.0));}
  if(textureLoad(srcTex,pU,0).a>=1.5&&abs(zU-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dYU,dX),vC)),0.0));}
  if(textureLoad(srcTex,pD,0).a>=1.5&&abs(zD-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dYD,dX),vC)),0.0));}
  return md;
}
fn decodeSsss(a:f32)->vec2f{
  if(a<1.5){return vec2f(0.0,0.0);}
  let code=u32(round(a))-2u;
  let rQ=min(code>>5u,62u);
  let sQ=code&31u;
  return vec2f(0.0005*exp2(f32(rQ)*0.160738456),f32(sQ)*(1.0/31.0));
}
const OFF4=array<f32,4>(0.12,0.30,0.62,1.00);
const W0=vec3f(0.233,0.455,0.649);
const W4=array<vec3f,4>(
  vec3f(0.052,0.168,0.162),
  vec3f(0.064,0.094,0.012),
  vec3f(0.118,0.008,0.0015),
  vec3f(0.1495,0.0025,0.0),
);
fn evalJimenez(uv:vec2f)->vec4f{
  let dim=vec2f(textureDimensions(depthTex));
  let px0=vec2i(clamp(uv*dim,vec2f(0.0),dim-vec2f(1.0)));
  let d0=linDepth(textureLoad(depthTex,px0,0));
  let vp0=viewPosAt(uv,d0);
  let nRaw=cross(dpdy(vp0),dpdx(vp0));
  let nLen2=dot(nRaw,nRaw);
  let hasN0=nLen2>1e-12;
  let n0=depthNormalAt(px0,dim);
  let c0=textureLoad(srcTex,px0,0);
  if(c0.a<1.5){return c0;}
  let dec=decodeSsss(c0.a);
  let radius=dec.x;
  if(radius<=1e-5||dec.y<=1e-4){return c0;}
  let uvRad=clamp((radius*u_ssss.projParams.z)/max(d0,0.08),0.001,0.055);
  let stepUv=u_ssss.dirRadius.xy*vec2f(uvRad/max(u_ssss.projParams.w,0.1),uvRad)*u_ssss.vpParams.xy;
  let falloff=1.0/max(radius*radius*9.0,1e-4);
  var sum=c0.rgb*W0;
  var wSum=W0;
  let uvMax=u_ssss.vpParams.xy-vec2f(0.5)/max(dim,vec2f(1.0));
  for(var k=0u;k<4u;k=k+1u){
    let o=stepUv*OFF4[k];
    let wk=W4[k];
    for(var s=-1;s<=1;s=s+2){
      let suv=clamp(uv+o*f32(s),vec2f(0.0),uvMax);
      let spx=vec2i(clamp(suv*dim,vec2f(0.0),dim-vec2f(1.0)));
      let sLoad=textureLoad(srcTex,spx,0);
      if(sLoad.a>=1.5){
        let ds=linDepth(textureLoad(depthTex,spx,0));
        let dz=abs(d0-ds);
        let bwD=exp(-dz*dz*falloff);
        let ns=depthNormalAt(spx,dim);
        let mdS=depthCreaseDot(spx,dim,n0);
        let bwN=select(1.0,smoothstep(0.45,0.92,mdS),hasN0);
        let dirPx=vec2i(round(u_ssss.dirRadius.xy));
        let fracAx=dot(suv*dim-(vec2f(spx)+vec2f(0.5)),u_ssss.dirRadius.xy);
        let spx2=clamp(spx+select(-dirPx,dirPx,fracAx>=0.0),vec2i(0),vec2i(dim)-vec2i(1));
        let md2=select(0.0,depthCreaseDot(spx2,dim,n0),mdS>0.90);
        let sLin=textureSampleLevel(srcTex,ssssSmp,suv,0.0);
        let sRgb=select(sLoad.rgb,sLin.rgb,abs(sLin.a-sLoad.a)<1.0&&mdS>0.90&&md2>0.90);
        let vps=viewPosAt(suv,ds);
        let pErr=max(abs(dot(vps-vp0,n0)),abs(dot(vps-vp0,ns)));
        let bwP=exp(-pErr*pErr*(falloff*4.0));
        let midPx=(px0+spx)/vec2i(2);
        let dMid=linDepth(textureLoad(depthTex,midPx,0));
        let cGap=abs(dMid-0.5*(d0+ds));
        let bwC=exp(-cGap*cGap*(falloff*16.0));
        let tw=wk*(bwD*bwN*bwP*bwC);
        sum+=sRgb*tw;
        wSum+=tw;
      }else{
        sum+=c0.rgb*wk;
        wSum+=wk;
      }
    }
  }
  return vec4f(sum/max(wSum,vec3f(1e-5)),c0.a);
}`;

export const SSSS_BLUR_WGSL = `${SSSS_COMMON_WGSL}
@fragment fn fs_ssss_blur_h(i:VsOut)->@location(0)vec4f{
  return evalJimenez(i.uv*u_ssss.vpParams.xy);
}
@fragment fn fs_ssss_blur_v_comp(i:VsOut)->@location(0)vec4f{
  let uv=i.uv*u_ssss.vpParams.xy;
  let blurred=evalJimenez(uv).rgb;
  let dim=vec2f(textureDimensions(depthTex));
  let px0=vec2i(clamp(uv*dim,vec2f(0.0),dim-vec2f(1.0)));
  let orig=textureLoad(origTex,px0,0);
  if(orig.a<1.5){return vec4f(0.0);}
  let dec=decodeSsss(orig.a);
  if(dec.x<=1e-5||dec.y<=1e-4){return vec4f(0.0);}
  return vec4f((blurred-orig.rgb)*dec.y,0.0);
}`;

/**
 * Transform any Gelatin PBR or custom-field WGSL shader into a skin-only diffuse-irradiance prepass shader
 * outputting `vec4f(max(total - specular, 0), 1.0)` at `@location(0)` (strictly energy-conserving!).
 */
export function injectSsssDiffWgsl(code) {
  if (!code || !code.includes('fn evalBrdfFast(')) return code;
  let out = code;
  out = out.replace('fn evalBoxes(', `${SSSS_DECL}\nfn evalBoxes(`);
  out = out.replace(
    'sm+=(bs*cAtt+vec3f(cSp*g4_m.z))*sC[i].rgb*pw;}return sm;}',
    'sm+=(bs*cAtt+vec3f(cSp*g4_m.z))*sC[i].rgb*pw;g4_spAcc+=(sp*cAtt+vec3f(cSp*g4_m.z))*sC[i].rgb*pw;}return sm;}',
  );
  out = out.replace(
    'var o=vec3f(0.0);let nl=max(nlRaw,0.0);var ly=vec3f(0.0);',
    'var o=vec3f(0.0);var oSp=vec3f(0.0);let nl=max(nlRaw,0.0);var ly=vec3f(0.0);var spL=vec3f(0.0);',
  );
  out = out.replace(
    'ly=((vec3f(1.0)-specE90(bp.F0,bp.f90,envBrdfAB(bp.rg,nl)))*bp.dK*g4_m.y+sp*g4_m.z)*nl;',
    'ly=((vec3f(1.0)-specE90(bp.F0,bp.f90,envBrdfAB(bp.rg,nl)))*bp.dK*g4_m.y+sp*g4_m.z)*nl;spL=sp*g4_m.z*nl;',
  );
  out = out.replace(
    'if(G4_KHR_EXT&&bp.shM>0.001){ly=ly*(1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR)))+bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl*g4_m.z);}',
    'if(G4_KHR_EXT&&bp.shM>0.001){let sAtt=1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR));let sTerm=bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl*g4_m.z);ly=ly*sAtt+sTerm;spL=spL*sAtt+sTerm;}',
  );
  out = out.replace(
    'if((G4_KHR_EXT||g4_fShOn)&&bp.shM>0.001){ly=ly*(1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR)))+bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl*g4_m.z);}',
    'if((G4_KHR_EXT||g4_fShOn)&&bp.shM>0.001){let sAtt=1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR));let sTerm=bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl*g4_m.z);ly=ly*sAtt+sTerm;spL=spL*sAtt+sTerm;}',
  );
  out = out.replace(
    'if(G4_COAT&&bp.cc>0.005){ly*=1.0-bp.cE*g4_m.x;let nlC=max(dot(bp.Nc,L),0.0);if(nlC>0.0){let Hc=safeNormalize(V+L,bp.Nc);ly+=vec3f(fSch(max(dot(V,Hc),0.0),vec3f(bp.ccF0)).r*bp.cc*ggxDV(max(dot(bp.Nc,Hc),0.0),nlC,bp.nvC,bp.ca,bp.ca2,bp.nC)*bp.cMs*nlC*g4_m.z);}}',
    'if(G4_COAT&&bp.cc>0.005){let cAt=1.0-bp.cE*g4_m.x;ly*=cAt;spL*=cAt;let nlC=max(dot(bp.Nc,L),0.0);if(nlC>0.0){let Hc=safeNormalize(V+L,bp.Nc);let cTm=vec3f(fSch(max(dot(V,Hc),0.0),vec3f(bp.ccF0)).r*bp.cc*ggxDV(max(dot(bp.Nc,Hc),0.0),nlC,bp.nvC,bp.ca,bp.ca2,bp.nC)*bp.cMs*nlC*g4_m.z);ly+=cTm;spL+=cTm;}}',
  );
  out = out.replace('o+=ly;', 'o+=ly;oSp+=spL;');
  out = out.replace(
    'if(G4_SSS&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt)*g4_m.y);}return o;}',
    'if(G4_SSS&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt)*g4_m.y);}g4_lastSp=oSp;return o;}',
  );
  out = out.replace(
    'if(true&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt)*g4_m.y);}return o;}',
    'if(true&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt)*g4_m.y);}g4_lastSp=oSp;return o;}',
  );
  out = out.replace(
    'return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*at);}',
    'let liIrr=lt.colorPower.rgb*at;let brOut=evalBrdfFast(N,T,B,V,L,dot(N,L),bp);g4_spAcc+=g4_lastSp*liIrr;return brOut*liIrr;}',
  );
  out = out.replace(
    'return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*em.rgb*at);}',
    'let liIrr=lt.colorPower.rgb*em.rgb*at;let brOut=evalBrdfFast(N,T,B,V,L,dot(N,L),bp);g4_spAcc+=g4_lastSp*liIrr;return brOut*liIrr;}',
  );
  out = out.replace(
    'return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*at*cM);}',
    'let liIrr=lt.colorPower.rgb*at*cM;let brOut=evalBrdfFast(N,T,B,V,L,dot(N,L),bp);g4_spAcc+=g4_lastSp*liIrr;return brOut*liIrr;}',
  );
  out = out.replace(
    'let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
    'g4_spAcc=vec3f(0.0);g4_lastSp=vec3f(0.0);g4_thinBack=vec3f(0.0);let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
  );
  out = out.replace(
    'var dR=evalBrdfFast(N,T,B,V,sd,dot(N,sd),bp)*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh));',
    'let sIrr=u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh);var dR=evalBrdfFast(N,T,B,V,sd,dot(N,sd),bp)*sIrr;g4_spAcc+=g4_lastSp*sIrr;',
  );
  out = out.replace(
    'var dR=evalBrdfFast(N,T,B,V,sd,dot(N,sd),bp)*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh*sunEx));',
    'let sIrr=u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh*sunEx);var dR=evalBrdfFast(N,T,B,V,sd,dot(N,sd),bp)*sIrr;g4_spAcc+=g4_lastSp*sIrr;',
  );
  out = out.replace(
    'indRd+=envSp(R,rg,clamp(rg*rg*1.15,0.0,1.0),uE)*(fE*aSo*g4_m.z);',
    'let iSp0=envSp(R,rg,clamp(rg*rg*1.15,0.0,1.0),uE)*(fE*aSo*g4_m.z);indRd+=iSp0;g4_spAcc+=iSp0;',
  );
  out = out.replace(
    'if(G4_KHR_EXT&&shM>0.001){let ev=eSh(nv,shR);indRd=indRd*(1.0-shM*ev)+shC*(ev*aSo*g4_m.z)*envSp(R,max(shR,0.5),0.85,uE);}',
    'if(G4_KHR_EXT&&shM>0.001){let ev=eSh(nv,shR);let iSh=shC*(ev*aSo*g4_m.z)*envSp(R,max(shR,0.5),0.85,uE);indRd=indRd*(1.0-shM*ev)+iSh;g4_spAcc=g4_spAcc*(1.0-shM*ev)+iSh;}',
  );
  out = out.replace(
    'if((G4_KHR_EXT||g4_fShOn)&&shM>0.001){let ev=eSh(nv,shR);indRd=indRd*(1.0-shM*ev)+shC*(ev*aSo*g4_m.z)*envSp(R,max(shR,0.5),0.85,uE);}',
    'if((G4_KHR_EXT||g4_fShOn)&&shM>0.001){let ev=eSh(nv,shR);let iSh=shC*(ev*aSo*g4_m.z)*envSp(R,max(shR,0.5),0.85,uE);indRd=indRd*(1.0-shM*ev)+iSh;g4_spAcc=g4_spAcc*(1.0-shM*ev)+iSh;}',
  );
  out = out.replace(
    'if(G4_COAT&&cc>0.005){let ccF=bp.cE*g4_m.x;indRd*=(1.0-ccF);indRd+=envSp(reflect(-V,Nc),cr,cr*cr,uE)*(bp.cE*aSo*g4_m.z);}',
    'if(G4_COAT&&cc>0.005){let ccF=bp.cE*g4_m.x;indRd*=(1.0-ccF);g4_spAcc*=(1.0-ccF);let iCc=envSp(reflect(-V,Nc),cr,cr*cr,uE)*(bp.cE*aSo*g4_m.z);indRd+=iCc;g4_spAcc+=iCc;}',
  );
  const hasFieldSss = code.includes('fo.sss');
  const hasDom = code.includes('fn evalLightVis(');
  const hasLightExt = code.includes('fn evalLightExtMod(');
  const hasAreaLights = code.includes('g4_alSp');
  const sssScaleExpr = hasFieldSss ? 'clamp(ss,0.0,4.0)' : 'select(1.0,clamp(ss,0.0,4.0),ss>0.001)';
  const sunDomMul = hasDom ? '*evalLightVis(-1,wpBack,-Ng)' : '';
  const sunLexCode = hasLightExt ? 'if(G4_LIGHT_EXT){let sMb=evalLightExtMod(u_frame.modeParams.z,wpBack,sd,g4ObjMask(i.pickId),-sd);sunBackCol*=sMb.rgb*sMb.w;}' : '';
  const locDomMul = hasDom ? 'bAt*=evalLightVis(i32(bli),wpBack,-Ng);' : '';
  const locLexCode = hasLightExt ? 'if(G4_LIGHT_EXT){let bEm=evalLightExtMod(bli,wpBack,bL,g4ObjMask(i.pickId),blt.dirCos.xyz);bCol*=bEm.rgb;bAt*=bEm.w;}' : '';
  const alSpCode = hasAreaLights ? 'g4_spAcc+=g4_alSp;' : '';
  const packAndBack = `let ssssEb=i.materialId*16u;var matSsss=vec2f(0.015,1.0);if(ssssEb+5u<arrayLength(&matExt)){matSsss=matExt[ssssEb+5u].zw;}let sssScale=${sssScaleExpr};let effRad=max(matSsss.x,0.0)*sssScale;let effStr=clamp(matSsss.y,0.0,1.0)*min(sssScale,1.0);var packA=1.0;if(effRad>1e-5&&effStr>1e-4){let rT=clamp(log2(clamp(effRad,0.0005,0.5)*2000.0)*0.10034333,0.0,1.0);packA=2.0+f32(u32(round(rT*62.0))*32u+clamp(u32(round(effStr*31.0)),1u,31u));}let vTh=clamp(i.attr.w,0.02,1.0);let hasThinMat=m.optics.x>0.001&&m.optics.y>0.001;let matTh=select(1.0,clamp(m.optics.y,0.02,1.0),hasThinMat);let effTh=vTh*matTh;let thinMask=select(0.0,clamp((0.95-effTh)*1.4,0.0,1.0),vTh<0.95||hasThinMat);if(thinMask>0.001&&effStr>1e-4){let wpBack=wp-Ng*max(effTh*0.02,0.004);let sigT=select(vec3f(0.55,2.6,4.2),max(m.absorptionSss.rgb,vec3f(0.05)),dot(m.absorptionSss.rgb,m.absorptionSss.rgb)>0.001);let transRgb=exp(-sigT*max(effTh*2.5,0.05));let backL=safeNormalize(sd+N*0.35,sd);let sunPh=pow(clamp(dot(V,-backL),0.0,1.0),3.0)*0.85+max(dot(-N,sd),0.0)*0.25;var sunBackVis=1.0;if(rS&&G4_SHADOW&&sunPh>0.001){sunBackVis=evSh(wpBack,-Ng,i.clip.xy,dx,dy);}sunBackVis=sunBackVis${sunDomMul};var sunBackCol=u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sunBackVis);${sunLexCode}var backIrr=sunBackCol*sunPh;if(G4_LAMPS){let bLim=min(tl,8u);for(var bli=0u;bli<bLim;bli=bli+1u){let blt=u_frame.lights[bli];if(blt.spotExtra.w<0.5){continue;}var bL:vec3f;var bAt=blt.colorPower.w;if(blt.spotExtra.w>1.5){bL=safeNormalize(-blt.dirCos.xyz,vec3f(0.0,1.0,0.0));}else{let bTl=blt.posRange.xyz-wpBack;let bD2=dot(bTl,bTl);let bRn=max(blt.posRange.w,0.25);let bRn2=bRn*bRn;if(bD2>=bRn2){continue;}bL=bTl*inverseSqrt(max(bD2,1e-4));let bRr=bD2/bRn2;let bWn=max(1.0-bRr*bRr,0.0);bAt=(bAt*bWn*bWn)/(bD2+max(blt.spotExtra.y*blt.spotExtra.y,0.08));if(blt.dirCos.w>-1.5){bAt*=smoothstep(blt.dirCos.w,max(blt.spotExtra.x,blt.dirCos.w+0.001),dot(-bL,safeNormalize(blt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}if(bAt<=1e-4){continue;}if(G4_LAMP_SHADOWS&&rS&&abs(blt.spotExtra.z)>0.5){bAt*=evLocSh(wpBack,-Ng,blt.spotExtra.z,blt.posRange.xyz);}}let bPh=pow(clamp(dot(V,-safeNormalize(bL+N*0.35,bL)),0.0,1.0),3.0)*0.85+max(dot(-N,bL),0.0)*0.25;if(bPh>0.001){${locDomMul}var bCol=blt.colorPower.rgb;${locLexCode}backIrr+=bCol*(bAt*bPh);}}}g4_thinBack=al*(1.0-mt)*transRgb*(thinMask*effStr*INV_PI)*backIrr;}${alSpCode}let totOut=max(rd,vec3f(0.0));g4_spAcc=clamp(g4_spAcc,vec3f(0.0),totOut);return vec4f(max(totOut-g4_spAcc,vec3f(0.0)),packA);}`;
  out = out.replace(
    'return vec4f(max(rd,vec3f(0.0)),select(indShare,floor(indShare*15.0+0.5)*2.0+sW,u_frame.postParams.x>0.001));}',
    packAndBack,
  );
  out = out
    .replace('@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,false,false);}', '@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4SsssOut{return G4SsssOut(evalPbrCore(i,ff,false,false),vec4f(g4_thinBack,0.0));}')
    .replace('@fragment fn fs_pbr_cutout(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,false,true);}', '@fragment fn fs_pbr_cutout(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4SsssOut{return G4SsssOut(evalPbrCore(i,ff,false,true),vec4f(g4_thinBack,0.0));}')
    .replace('@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalPbrCore(i,ff,true,false);}', '@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4SsssOut{return G4SsssOut(evalPbrCore(i,ff,true,false),vec4f(g4_thinBack,0.0));}')
    .replace('@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,false);}', '@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4SsssOut{return G4SsssOut(evalCfCore(i,ff,false),vec4f(g4_thinBack,0.0));}')
    .replace('@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,true);}', '@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4SsssOut{return G4SsssOut(evalCfCore(i,ff,true),vec4f(g4_thinBack,0.0));}');
  return out;
}

/**
 * Lazy Skin-Only Depth-Equal Jimenez Separable Subsurface Scattering Pass.
 * Allocates GPU pipelines/buffers ONLY when a scene actually contains an active `ssss: true` material!
 */
export class SsssPass {
  constructor(device) {
    this.device = device;
    const F = GPUShaderStage.FRAGMENT;
    this.blurBgl = device.createBindGroupLayout({
      label: 'ssss-blur-bgl',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 4, visibility: F, sampler: { type: 'filtering' } },
      ],
    });
    const stEq = { compare: 'equal', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' };
    const dsStencil = {
      format: 'depth24plus-stencil8',
      depthWriteEnabled: false,
      depthCompare: 'always',
      stencilFront: stEq,
      stencilBack: stEq,
      stencilReadMask: 1,
      stencilWriteMask: 0,
    };
    const blurMod = device.createShaderModule({ label: 'ssss-blur-wgsl', code: SSSS_BLUR_WGSL });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [this.blurBgl] });
    this.blurHPipe = device.createRenderPipeline({
      label: 'ssss-blur-h-pipe',
      layout: pl,
      vertex: { module: blurMod, entryPoint: 'vs_ssss' },
      fragment: { module: blurMod, entryPoint: 'fs_ssss_blur_h', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: dsStencil,
    });
    this.blurVCompPipe = device.createRenderPipeline({
      label: 'ssss-blur-v-comp-pipe',
      layout: pl,
      vertex: { module: blurMod, entryPoint: 'vs_ssss' },
      fragment: {
        module: blurMod,
        entryPoint: 'fs_ssss_blur_v_comp',
        targets: [{
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: dsStencil,
    });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.uniBufH = device.createBuffer({ label: 'ssss-uni-h', size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniBufV = device.createBuffer({ label: 'ssss-uni-v', size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._fH = new Float32Array(12);
    this._fV = new Float32Array(12);
    this._diffPipes = new Map();
    this._msaaMaskPipes = new Map();
    this._pipesRef = null;
    this.executions = 0;
  }

  _resolveBaseKey(pipes, pipeKey, look, usePreSkin) {
    let baseKey = pipeKey;
    if (usePreSkin) {
      baseKey = SKIN_TO_BASE[pipeKey] ?? null;
      if (!baseKey && pipeKey?.startsWith('skinned:') && look?.fieldGraph?.wgsl) {
        const sp = pipeKey.lastIndexOf(' ');
        const variant = sp > 0 ? pipeKey.slice(sp + 1) : 'opaque';
        const meshOwn = pipes.field(look.fieldGraph, 'mesh', look.name ?? 'ssss-field', () => {});
        if (meshOwn) baseKey = meshOwn.name(variant);
      }
    }
    return baseKey;
  }

  /** Build/cache an MSAA depth-equal (`depthCompare: 'equal'`) stencil-mark pipeline (`targets: []`, zero color writes!). */
  getMsaaMaskPipe(pipes, pipeKey, look, usePreSkin, msaa) {
    if (!pipes) return null;
    if (pipes !== this._pipesRef) { this._pipesRef = pipes; this._diffPipes.clear(); this._msaaMaskPipes.clear(); }
    const baseKey = this._resolveBaseKey(pipes, pipeKey, look, usePreSkin);
    if (!baseKey) return null;
    const fn = pipes.described[baseKey];
    if (!fn) { pipes.start([baseKey]); return null; }
    const eff = pipes._effTraits ? pipes._effTraits(baseKey, pipes.traits) : pipes.traits;
    const key = `${baseKey}:${eff}:${+usePreSkin}:${msaa}:${+Boolean(pipes._sunVisActive)}`;
    let p = this._msaaMaskPipes.get(key);
    if (p) return p;

    const base = pipes._desc ? pipes._desc(fn, eff, pipes._sunVisActive, false, false, false) : fn();
    let ep = base.fragment?.entryPoint;
    const isCutout = ep === 'fs_pbr_cutout' || ep === 'fs_pbr_cutout4';
    if (msaa <= 1 && ep === 'fs_pbr_cutout4') {
      const code = base._code ?? base.fragment?.module?.code ?? fn.code ?? '';
      ep = code.includes('fn fs_pbr_cutout(') ? 'fs_pbr_cutout' : 'fs_pbr';
    }
    const vertConst = /^vs_pbr/.test(base.vertex?.entryPoint) && eff >= 0
      ? filterStageConstants(base.vertex.module, base.vertex.entryPoint, { G4_KHR_EXT: (eff & KHR_EXT_BIT) ? 1 : 0 })
      : undefined;
    const canTrim = isCutout && eff >= 0 && TRIM_FS_RE.test(ep);
    const fragConst = canTrim ? filterStageConstants(base.fragment.module, ep, traitConstants(eff)) : base.fragment?.constants;
    const stWrite = { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'replace' };
    const hasMasks = Boolean((base._code ?? fn.code)?.includes('@location(8)sMask:vec4f') || base.vertex?.buffers?.some((b) => b.arrayStride === 4));
    const desc = {
      ...base,
      label: `ssss-msaa-mask:${baseKey}`,
      vertex: {
        ...base.vertex,
        ...(usePreSkin ? { buffers: hasMasks ? [...VB_PRESKIN, VB_PRESKIN_MASK] : VB_PRESKIN } : null),
        ...(vertConst ? { constants: vertConst } : null),
      },
      depthStencil: {
        format: 'depth24plus-stencil8',
        depthWriteEnabled: false,
        depthCompare: 'equal',
        stencilFront: stWrite,
        stencilBack: stWrite,
        stencilReadMask: 0xff,
        stencilWriteMask: 1,
      },
      multisample: { count: msaa },
    };
    if (isCutout && base.fragment) {
      desc.fragment = { ...base.fragment, entryPoint: ep, targets: [], ...(fragConst ? { constants: fragConst } : null) };
    } else {
      delete desc.fragment;
    }
    p = this.device.createRenderPipeline(desc);
    pipes.tagPipeline?.(p, desc.layout, hasMasks);
    this._msaaMaskPipes.set(key, p);
    return p;
  }

  /** Build/cache a 1x skin-only diffuse-irradiance + thin-tissue backlit pipeline (`depthCompare: equal` at 1x, `stencilCompare: equal` + `greater-equal` at MSAA). */
  getDiffPipe(pipes, pipeKey, look, usePreSkin, depthCmp, stencilTestOnly = false) {
    if (!pipes) return null;
    if (pipes !== this._pipesRef) { this._pipesRef = pipes; this._diffPipes.clear(); this._msaaMaskPipes.clear(); }
    const baseKey = this._resolveBaseKey(pipes, pipeKey, look, usePreSkin);
    if (!baseKey) return null;
    const fn = pipes.described[baseKey];
    if (!fn) { pipes.start([baseKey]); return null; }
    const eff = pipes._effTraits ? pipes._effTraits(baseKey, pipes.traits) : pipes.traits;
    const key = `${baseKey}:${eff}:${+usePreSkin}:${depthCmp}:${+stencilTestOnly}:${+Boolean(pipes._sunVisActive)}:${+Boolean(pipes._contactShadowActive)}:${+Boolean(pipes._decalsActive)}`;
    let p = this._diffPipes.get(key);
    if (p) return p;

    const base = pipes._desc ? pipes._desc(fn, eff, pipes._sunVisActive, pipes._contactShadowActive, false, pipes._decalsActive) : fn();
    const rawCode = base._code ?? base.fragment?.module?.code ?? fn.code;
    if (!rawCode) return null;
    const vsPatched = usePreSkin ? patchPreSkinVertexScalarWgsl(rawCode) : null;
    const diffCode = injectSsssDiffWgsl(vsPatched ?? rawCode);
    const mod = pipes._mod(diffCode);
    let ep = base.fragment?.entryPoint;
    if (ep === 'fs_pbr_cutout4') ep = diffCode.includes('fn fs_pbr_cutout(') ? 'fs_pbr_cutout' : 'fs_pbr';
    const canTrim = eff >= 0 && ep && TRIM_FS_RE.test(ep);
    const vertConst = /^vs_pbr/.test(base.vertex?.entryPoint) && eff >= 0
      ? filterStageConstants(diffCode, base.vertex.entryPoint, { G4_KHR_EXT: (eff & KHR_EXT_BIT) ? 1 : 0 })
      : undefined;
    const fragConst = canTrim ? filterStageConstants(diffCode, ep, traitConstants(eff)) : base.fragment?.constants;
    const stFace = stencilTestOnly
      ? { compare: 'equal', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' }
      : { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'replace' };
    const targets = diffCode.includes('->G4SsssOut{')
      ? [
          { format: 'rgba16float' },
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
            },
          },
        ]
      : [{ format: 'rgba16float' }];
    const hasMasks = Boolean(rawCode.includes('@location(8)sMask:vec4f') || base.vertex?.buffers?.some((b) => b.arrayStride === 4));
    const psDiffBuffers = hasMasks ? [...(vsPatched ? VB_PRESKIN_SCALAR : VB_PRESKIN), VB_PRESKIN_MASK] : (vsPatched ? VB_PRESKIN_SCALAR : VB_PRESKIN);
    p = this.device.createRenderPipeline({
      ...base,
      label: `ssss-diff:${baseKey}`,
      vertex: {
        ...base.vertex,
        module: mod,
        ...(usePreSkin ? { buffers: psDiffBuffers } : null),
        ...(vertConst ? { constants: vertConst } : null),
      },
      fragment: {
        ...base.fragment,
        module: mod,
        entryPoint: ep,
        targets,
        ...(fragConst ? { constants: fragConst } : null),
      },
      depthStencil: {
        format: 'depth24plus-stencil8',
        depthWriteEnabled: false,
        depthCompare: depthCmp,
        stencilFront: stFace,
        stencilBack: stFace,
        stencilReadMask: stencilTestOnly ? 1 : 0xff,
        stencilWriteMask: stencilTestOnly ? 0 : 1,
      },
      multisample: { count: 1 },
    });
    pipes.tagPipeline?.(p, base.layout, hasMasks);
    this._diffPipes.set(key, p);
    return p;
  }

  _collectSkinItems(w, layerMask) {
    const lists = w?.lists, skinItems = [];
    if (!lists?.main?.length) return skinItems;
    const filterL = Boolean(w.hasCustomLayers || layerMask !== 1);
    for (let i = 0; i < lists.main.length; i++) {
      const it = lists.main[i];
      if (!it.n || (filterL && (((it.layerMask ?? 1) & layerMask) === 0))) continue;
      if (it.n === 1 && it.r?.visible === false) continue;
      if (!it.r?.material?.look?.ssss) continue;
      skinItems.push(it);
    }
    return skinItems;
  }

  _drawSkinList(pass, r, skinItems, getPipe) {
    const w = r._world, bg = r._bg, pipes = r._pipes;
    const preSkin = r._preSkinActive ? r._preSkin : null;
    const getG3 = r._getGroup3ForLayout ? (l) => r._getGroup3ForLayout(l) : null;
    pass.setBindGroup(0, bg.mainScene);
    pass.setStencilReference(1);
    let calls = 0;
    for (let i = 0; i < skinItems.length; i++) {
      const it = skinItems[i], look = it.r?.material?.look;
      const usePs = Boolean(preSkin?.outCur && it.sk);
      const pipe = getPipe(it, look, usePs);
      if (!pipe) continue;
      if (!bindPipelineGroups23(pass, pipes, pipe, it.uniforms, bg.empty, getG3)) continue;
      const fmt = it.mesh.indexFormat ?? 'uint32';
      pass.setIndexBuffer(fmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, fmt);
      pass.setPipeline(pipe);
      if (usePs) {
        pass.setBindGroup(1, bg.mi);
        pass.setVertexBuffer(1, w.vertexBuffer, it.mesh.baseVertex * 48);
        pass.setVertexBuffer(2, w.extraBuffer, it.mesh.baseVertex * 16);
        if (pipes.needsSurfaceMasks?.(pipe)) pass.setVertexBuffer(3, w.ensureSurfaceMasksBuffer(), it.mesh.baseVertex * 4);
        const recs = it.r?.group && !it.r.group.single ? it.r.group.records : [it.r];
        for (let k = 0; k < recs.length; k++) {
          const rec = recs[k];
          if (!rec || rec.visible === false || rec.slot < 0) continue;
          const off = rec.preSkinOffset ?? rec.parent?.preSkinOffset;
          if (off == null) continue;
          pass.setVertexBuffer(0, preSkin.outCur, off * 48);
          pass.drawIndexed(it.mesh.count, 1, it.mesh.firstIndex, 0, rec.slot);
          calls++;
        }
      } else {
        pass.setVertexBuffer(0, w.vertexBuffer);
        if (it.sk) {
          pass.setVertexBuffer(1, w.skinBuffer);
          pass.setVertexBuffer(2, w.extraBuffer);
          pass.setBindGroup(1, it.crowdSkin ? w.crowdSkinGroup : it.r.skinGroup);
        } else {
          pass.setVertexBuffer(1, w.extraBuffer);
          pass.setBindGroup(1, bg.mi);
        }
        if (pipes.needsSurfaceMasks?.(pipe)) pass.setVertexBuffer(it.sk ? 3 : 2, w.ensureSurfaceMasksBuffer());
        pass.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
        calls++;
      }
    }
    return calls;
  }

  /** MSAA-only Pass 0: write exact hardware `depthCompare: 'equal'` `stencil = 1` on visible MSAA skin samples before stencil resolve (GE-049). */
  markMsaaStencil(enc, r, { msaaDepthStencilView, width, height, drsW, drsH, msaa = 4, layerMask = 1 }) {
    const w = r._world, pipes = r._pipes;
    if (!msaaDepthStencilView || msaa <= 1 || !w || !pipes) return 0;
    const skinItems = this._collectSkinItems(w, layerMask);
    if (!skinItems.length) return 0;
    const mp = enc.beginRenderPass({
      label: 'ssss-msaa-stencil-mark',
      colorAttachments: [],
      depthStencilAttachment: { view: msaaDepthStencilView, depthReadOnly: true, stencilLoadOp: 'load', stencilStoreOp: 'store' },
    });
    if (drsW < width || drsH < height) { mp.setViewport?.(0, 0, drsW, drsH, 0, 1); mp.setScissorRect?.(0, 0, drsW, drsH); }
    const calls = this._drawSkinList(mp, r, skinItems, (it, look, usePs) => this.getMsaaMaskPipe(pipes, it.pipe, look, usePs, msaa));
    mp.end();
    return calls;
  }

  /** Run skin-only diffuse prepass + additive thin-tissue backlit -> H blur -> V blur + additive delta composite onto `rt.h` (`stencil == 1`). */
  execute(enc, r, { colorView, diffView, tmpView, depthView, stencilDepthView, width, height, drsW, drsH, msaa = 1, layerMask = 1 }) {
    const w = r._world, pipes = r._pipes;
    if (!colorView || !diffView || !tmpView || !depthView || !stencilDepthView || !w || !pipes) return 0;

    const skinItems = this._collectSkinItems(w, layerMask);
    if (!skinItems.length) return 0;
    let radius = 0.015, strength = 0;
    for (let i = 0; i < skinItems.length; i++) {
      const look = skinItems[i].r?.material?.look;
      if (look.ssssRadius > radius) radius = look.ssssRadius;
      if (look.ssssStrength > strength) strength = look.ssssStrength;
    }
    if (strength <= 0) strength = 1.0;

    const near = r._fF[55] || 0.05;
    const far = r._fF[59] || 1500.0;
    const fov = r._fF[63] || ((48 * Math.PI) / 180);
    const invTan = 1 / Math.max(Math.tan(fov * 0.5), 1e-3);
    const aspect = Math.max(1, drsW) / Math.max(1, drsH);
    const sx = drsW / Math.max(1, width), sy = drsH / Math.max(1, height);
    const falloff = 1 / Math.max(radius * radius * 9.0, 1e-4);

    this._fH.set([1, 0, radius, strength, near, far, invTan, aspect, sx, sy, falloff, 0]);
    this._fV.set([0, 1, radius, strength, near, far, invTan, aspect, sx, sy, falloff, 0]);
    this.device.queue.writeBuffer(this.uniBufH, 0, this._fH);
    this.device.queue.writeBuffer(this.uniBufV, 0, this._fV);

    const applyVp = (p) => {
      if (drsW < width || drsH < height) { p.setViewport?.(0, 0, drsW, drsH, 0, 1); p.setScissorRect?.(0, 0, drsW, drsH); }
    };

    // Pass 1: Skin-only diffuse prepass -> rt.ssssDiff + additive thin-tissue backlit -> rt.h
    // At 1x: depthCompare='equal' writes stencil=1 on visible skin. At MSAA: stencilCompare='equal' against resolved MSAA depth-equal skin stencil!
    const isMsaa = msaa > 1;
    const depthCmp = isMsaa ? 'greater-equal' : 'equal';
    const keepUserSt = (r._opaqueStencilMask & ~1) !== 0;
    const dp = enc.beginRenderPass({
      label: 'ssss-diffuse-prepass',
      colorAttachments: [
        { view: diffView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        { view: colorView, loadOp: 'load', storeOp: 'store' },
      ],
      depthStencilAttachment: isMsaa
        ? { view: stencilDepthView, depthReadOnly: true, stencilReadOnly: true }
        : { view: stencilDepthView, depthReadOnly: true, stencilClearValue: 0, stencilLoadOp: keepUserSt ? 'load' : 'clear', stencilStoreOp: 'store' },
    });
    applyVp(dp);
    const calls = this._drawSkinList(dp, r, skinItems, (it, look, usePs) => this.getDiffPipe(pipes, it.pipe, look, usePs, depthCmp, isMsaa));
    dp.end();
    if (!calls) return 0;

    // Pass 2: Horizontal Jimenez bilateral blur (stencil == 1, rt.ssssDiff -> rt.ssssTmp)
    const bgH = this.device.createBindGroup({
      layout: this.blurBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBufH } },
        { binding: 1, resource: diffView },
        { binding: 2, resource: diffView },
        { binding: 3, resource: depthView },
        { binding: 4, resource: this.sampler },
      ],
    });
    const pH = enc.beginRenderPass({
      label: 'ssss-blur-h',
      colorAttachments: [{ view: tmpView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: stencilDepthView, depthReadOnly: true, stencilReadOnly: true },
    });
    applyVp(pH);
    pH.setPipeline(this.blurHPipe);
    pH.setStencilReference(1);
    pH.setBindGroup(0, bgH);
    pH.draw(3);
    pH.end();

    // Pass 3: Vertical Jimenez bilateral blur + signed additive delta (blur(D) - D) * strength onto rt.h (stencil == 1!)
    const bgV = this.device.createBindGroup({
      layout: this.blurBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBufV } },
        { binding: 1, resource: tmpView },
        { binding: 2, resource: diffView },
        { binding: 3, resource: depthView },
        { binding: 4, resource: this.sampler },
      ],
    });
    const pV = enc.beginRenderPass({
      label: 'ssss-blur-v-comp',
      colorAttachments: [{ view: colorView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: stencilDepthView, depthReadOnly: true, stencilReadOnly: true },
    });
    applyVp(pV);
    pV.setPipeline(this.blurVCompPipe);
    pV.setStencilReference(1);
    pV.setBindGroup(0, bgV);
    pV.draw(3);
    pV.end();

    this.executions++;
    return calls + 2;
  }

  destroy() {
    for (const b of [this.uniBufH, this.uniBufV]) {
      try { b?.destroy(); } catch { /* gone */ }
    }
    this._diffPipes.clear();
    this._msaaMaskPipes.clear();
    this.uniBufH = this.uniBufV = null;
  }
}
